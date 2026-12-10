"""Real-to-sim deployment: roll the policy trained on the real demonstrations out in MuJoCo.

The simulated scene is the digital twin of the recording set-up, built from the same calibration the
curation used: the Franka at the registered base pose, the table plane, two 40.7 mm cubes with physics
(free bodies, friction contacts), and a camera with the Magic Leap 2 RGB intrinsics at the headset's
pose. The policy sees what it saw in training: the REAL clean background of that camera with the cubes
(appearance model fitted to the real cubes) and the rendered robot composited on top.

Closed loop at 30 Hz: state -> three tokens + image -> flow-matching sample of the next 50 TCP poses ->
the first --exec-horizon poses are tracked (inverse kinematics, joint position servos, gripper closes
when the predicted grasp exceeds 0.5) -> replan.

    python -m real2sim.rollout_sim --checkpoint checkpoints/<run>/checkpoint_latest.pt --episodes stack_004 stack_008
    python -m real2sim.rollout_sim --replay --episodes stack_004        # demonstrated targets through the physics (no policy)

Initial conditions are taken from real episodes (cube placement and robot start pose), ideally the
held-out ones. Success: the yellow cube rests on the blue cube (centre within 0.6 L horizontally and
3 mm of z_table + 1.5 L) with the gripper open at the end of the rollout.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp

HERE = Path(__file__).resolve().parents[1]
from data_curation import config as C                                   # noqa: E402
from data_curation.dataset import Trial                                 # noqa: E402
from data_curation.stack import common as S                             # noqa: E402
from data_curation.stack.appearance import CubePainter                  # noqa: E402
from data_curation.stack.robot import Franka, HOME, PANDA_XML, TCP_Z    # noqa: E402
from policy.dataset import canonical_cube, tokens               # noqa: E402

RATE = 30
REPLAY_TAIL = 20               # ticks (0.67 s) of settling after a replayed demonstration
SUB = 20                       # physics steps per control tick (timestep 1/600 s)
CUBE_MASS, CUBE_FRICTION = 0.030, (1.2, 0.01, 0.001)
PAD_FRICTION = (3.0, 0.05, 0.001)   # finger pad vs cube: sliding, torsional, rolling
SQUEEZE = 0.003                # m the commanded width is below the cube's, for grip force
JAW_SLEW = 0.25                 # m/s, fastest the commanded jaw width changes
LAG = 0.06                     # s, servo tracking lag compensated by feed-forward


def upright_base(T, z):
    R = T[:3, :3]
    up = int(np.argmax(np.abs(R[2, :])))
    c = R[:, (up + 1) % 3].copy(); c[2] = 0; c /= np.linalg.norm(c)
    out = np.eye(4)
    out[:3, 0], out[:3, 1], out[:3, 2] = c, np.cross([0, 0, 1.0], c), [0, 0, 1.0]
    out[:3, 3] = [T[0, 3], T[1, 3], z]
    return out


def rot6d_to_matrix(r):
    c = np.asarray(r, float).reshape(3, 2)
    a = c[:, 0] / max(np.linalg.norm(c[:, 0]), 1e-8)
    b = c[:, 1] - (a @ c[:, 1]) * a
    b /= max(np.linalg.norm(b), 1e-8)
    return np.column_stack([a, b, np.cross(a, b)])


class Twin:
    """Physics twin of the scene, in the robot base frame (z up)."""

    def __init__(self, z_table, edge):
        spec = mujoco.MjSpec.from_file(str(PANDA_XML))
        spec.option.timestep = 1.0 / (RATE * SUB)
        spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.5, 1.5, 0.01], pos=[0.4, 0.0, z_table],
                                friction=list(CUBE_FRICTION), rgba=[0.1, 0.1, 0.1, 1])
        for nm in ("yellow", "blue"):
            b = spec.worldbody.add_body(name=f"cube_{nm}", pos=[0.4, 0.1 if nm == "yellow" else -0.1, z_table + edge / 2])
            b.add_freejoint()
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[edge / 2] * 3, mass=CUBE_MASS, friction=list(CUBE_FRICTION), condim=4,
                       solref=[0.004, 1.0], solimp=[0.98, 0.995, 0.0005, 0.5, 2.0])      # stiff contact: the pads do not sink into the cube
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        # High friction between the finger pads and the cube (assumed: rubber pads on a foam cube). MuJoCo uses
        # the larger of the two geoms' coefficients, so raising it on the FINGER geoms makes pad-cube contacts
        # grippy while cube-table and cube-cube contacts keep the cube's own friction. condim 4 adds torsional
        # friction, so a held cube does not pivot between the pads.
        for g in range(m.ngeom):
            if m.body(m.geom_bodyid[g]).name in ("left_finger", "right_finger") and m.geom_contype[g] != 0:
                m.geom_friction[g] = PAD_FRICTION
                m.geom_condim[g] = 4
        self.edge, self.zt = edge, z_table
        self.qadr = np.array([m.jnt_qposadr[m.joint(f"joint{i}").id] for i in range(1, 8)])
        self.fadr = np.array([m.jnt_qposadr[m.joint(f"finger_joint{i}").id] for i in (1, 2)])
        self.cadr = {nm: m.jnt_qposadr[m.body(f"cube_{nm}").jntadr[0]] for nm in ("yellow", "blue")}
        self.hand = m.body("hand").id

    def reset(self, q, T_yellow, T_blue):
        d = self.data
        mujoco.mj_resetData(self.model, d)
        d.qpos[self.qadr] = q
        d.qpos[self.fadr] = 0.04
        for nm, T in (("yellow", T_yellow), ("blue", T_blue)):
            a = self.cadr[nm]
            d.qpos[a:a + 3] = T[:3, 3] + [0, 0, 0.0005]
            d.qpos[a + 3:a + 7] = Rot.from_matrix(T[:3, :3]).as_quat()[[3, 0, 1, 2]]
        d.ctrl[:7] = q
        d.ctrl[7] = 255
        self._q_prev = None
        self._w_cmd = 0.08
        mujoco.mj_forward(self.model, d)
        for _ in range(SUB * 10):                      # let the cubes settle
            mujoco.mj_step(self.model, d)

    def step(self, q_des, close):
        """One 30 Hz control tick. The position servos lag a moving target by about LAG seconds; the
        command is advanced by that much along the commanded velocity (feed-forward), which brought the
        TCP tracking error of a replayed demonstration from ~7 mm (median) down (see the write-up)."""
        d = self.data
        prev = getattr(self, "_q_prev", None)
        self._q_prev = np.array(q_des, float)
        if prev is not None:
            q_des = q_des + LAG * RATE * (q_des - prev)
        d.ctrl[:7] = q_des
        # Gripper: a WIDTH target, slewed, not "fully closed". Closing to zero squeezes the cube with the
        # actuator's full force and the soft contact lets the pads sink visibly into it; the target is the
        # demonstrated opening (replay) or the cube width (policy), minus SQUEEZE for a light, firm grip.
        # NOTE (regression fixed): the Menagerie finger actuator is a soft position servo (100 N per metre of
        # tendon error). A target only SQUEEZE below the cube width gives ~0.15 N of grip, and the cube slips
        # out: three demonstrations that had replayed correctly stopped lifting the cube. A firm grip needs the
        # servo's full error, so "hold" commands the fingers fully closed (about 2 N on a 41 mm cube); visible
        # sinking of the pads into the cube is prevented by stiff cube contacts (see Twin), not by a weak grip.
        tgt = float(close) if isinstance(close, (float, np.floating)) and not isinstance(close, bool) else (0.0 if close else 0.08)
        prev_w = getattr(self, "_w_cmd", 0.08)
        self._w_cmd = float(np.clip(tgt, prev_w - JAW_SLEW / RATE, prev_w + JAW_SLEW / RATE))
        d.ctrl[7] = 255.0 * np.clip(self._w_cmd / 0.08, 0.0, 1.0)
        for _ in range(SUB):
            mujoco.mj_step(self.model, d)

    def cube(self, nm):
        a = self.cadr[nm]
        T = np.eye(4)
        T[:3, :3] = Rot.from_quat(self.data.qpos[a + 3:a + 7][[1, 2, 3, 0]]).as_matrix()
        T[:3, 3] = self.data.qpos[a:a + 3]
        return T

    @property
    def q(self):
        return self.data.qpos[self.qadr].copy()

    @property
    def width(self):
        return float(self.data.qpos[self.fadr].sum())

    def hand_pose(self):
        T = np.eye(4)
        T[:3, :3] = self.data.xmat[self.hand].reshape(3, 3)
        T[:3, 3] = self.data.xpos[self.hand]
        return T

    def pad_penetration(self):
        """Deepest finger-cube contact penetration this instant (m, >= 0)."""
        worst = 0.0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            n1, n2 = (self.model.body(self.model.geom_bodyid[g]).name for g in (c.geom1, c.geom2))
            if ("finger" in n1 and n2.startswith("cube")) or ("finger" in n2 and n1.startswith("cube")):
                worst = max(worst, -c.dist)
        return worst

    def penetration(self):
        """Deepest robot-table contact penetration this instant (m, >= 0)."""
        worst = 0.0
        tid = self.model.geom("table").id
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if tid in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == tid else c.geom1
                if self.model.body(self.model.geom_bodyid[other]).name.startswith(("link", "hand", "left_finger", "right_finger")):
                    worst = max(worst, -c.dist)
        return worst


class Policy:
    def __init__(self, ckpt_path, device):
        import torch
        from policy.train import StackConfig
        from policy.humanego.models import create_model
        self.torch = torch
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = {k: v for k, v in ck["config"].items() if k in StackConfig.__dataclass_fields__}
        self.cfg = StackConfig(**cfg)
        self.model = create_model(self.cfg).to(device)
        self.model.load_state_dict(ck["ema"])
        self.model.eval()
        self.device = device
        self.stats = (np.array(ck["metadata"]["position_stats"]["mean"]), np.array(ck["metadata"]["position_stats"]["std"]))
        self.meta = ck["metadata"]
        self.gen = torch.Generator().manual_seed(0)

    def plan(self, image, ict, active=False):
        """Sample the next pred_horizon actions: (H, 10) = normalised position, 6-D rotation, grasp.

        active=True averages only the `active_k` samples that travel farthest instead of all of them. At a
        start the samples split into "wait" and "go" (the demonstrations begin with a pause of varying
        length); their mean moves ~3 mm per executed chunk and the hand stalls. See live_core.STALL_*."""
        t = self.torch
        with t.no_grad():
            x_rgb = (t.as_tensor(image, dtype=t.float32).permute(2, 0, 1)[None] / 255.0).to(self.device) if self.cfg.use_rgb else \
                t.zeros((1, 3, self.cfg.image_height, self.cfg.image_width), device=self.device)
            x_ict = t.as_tensor(ict[None], dtype=t.float32, device=self.device)
            mask = t.ones((1, ict.shape[0]), dtype=t.bool, device=self.device)
            S_ = max(1, int(getattr(self, "samples", 1)))
            # S_ independent flow samples in one batch; their MEAN is executed. One sample of this model
            # scatters by ~15 mm around the mean even on training data (measured), which is too coarse for
            # a 41 mm cube; averaging 8 brought the open-loop error at 0.27 s from 17 mm to 10 mm.
            x = t.randn((S_, self.cfg.pred_horizon, 10), generator=self.gen).to(self.device)
            x_rgb, x_ict, mask = x_rgb.expand(S_, -1, -1, -1), x_ict.expand(S_, -1, -1), mask.expand(S_, -1)
            n = self.cfg.num_inference_steps
            for i in range(n):
                tt = t.full((S_, 1), i / n, device=self.device)
                out = self.model(x_rgb=x_rgb, x_ict=x_ict, ict_mask=mask, x_t=x, t=tt)
                x = x + out["v_pred"] / n
            done = float(t.sigmoid(out["done_logit"])[0, 0])
            k = int(getattr(self, "active_k", 3))
            if active and S_ > k:
                std = t.as_tensor(self.stats[1], dtype=x.dtype, device=x.device)
                travel = ((x[:, -1, :3] - x[:, 0, :3]) * std).norm(dim=1)
                x = x[travel.topk(k).indices]
        return x.mean(0).cpu().numpy(), done


def load_policy(ckpt_path, device, policy_type="flow"):
    """flow: the flow-matching Policy above (default); act / dp: the baselines of policy.baselines (same interface)."""
    if policy_type == "flow":
        return Policy(ckpt_path, device)
    from policy.baselines import BaselinePolicy
    return BaselinePolicy(ckpt_path, device)


def to_policy(img):
    out = np.zeros((192, 320, 3), np.uint8)
    out[6:186] = cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA)
    return out


def run(args):
    proc = C.PROCESSED_DIR
    calib = json.loads((S.SCENE_DIR / "calibration.json").read_text())
    scene = S.load_scene()
    L = calib["cube_edge_m"]
    ren = Franka(cube_edge=L)                       # camera-matched renderer + IK (same code as the curation)
    Twb, Tbw = ren.T_world_base, ren.T_base_world
    zt = float(calib["table"]["offset_m"] - np.array(calib["table"]["normal"]) @ Twb[:3, 3])
    twin = Twin(zt, L)
    painter = CubePainter()
    try:
        from data_curation.stack.shadows import ShadowCaster
        caster = ShadowCaster(ren)
    except Exception as ex:
        print(f"shadows disabled ({ex})"); caster = None
    policy = None if args.replay else load_policy(args.checkpoint, args.device, getattr(args, "policy_type", "flow"))
    if policy is not None:
        policy.samples = args.samples
        if args.inference_steps and hasattr(policy, "cfg") and hasattr(policy.cfg, "num_inference_steps"):
            policy.cfg.num_inference_steps = args.inference_steps
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as iio
    results = []
    off = np.eye(4); off[2, 3] = TCP_Z
    for name in args.episodes:
        ep = dict(np.load(proc / name / "episode.npz"))
        tr = Trial.open(name)
        tcp_w = np.einsum("ij,kjl->kil", Twb, ep["T_base_hand"])[:, :3, 3]
        try:                                            # cube colours measured in the raw recording
            painter.calibrate_episode(tr, ep, L, scene["T_world_rgb"], tcp_w)
        except FileNotFoundError:                       # no raw data: the shipped per-episode colours
            c = json.loads((Path(__file__).resolve().parent / "assets" / f"cube_colours_{S.BATCH}.json").read_text())[name]
            painter.fixed = {k: [(np.array(n), np.array(v)) for n, v in x] for k, x in c["fixed"].items()}
            painter.offset = {k: np.array(v) for k, v in c["offset"].items()}
        A = upright_base(Tbw @ ep["T_world_yellow"][0], zt + L / 2)
        # Single-cube batch (data_curation.stack.common.VIRTUAL_ANCHOR): there is no blue cube. The anchor is the virtual cube
        # under the placement mark (top flush with the table); the twin's blue body is parked out of reach and
        # never drawn, the tokens and the score use the anchor.
        virt = bool(S.VIRTUAL_ANCHOR)
        anchor = upright_base(Tbw @ ep["T_world_blue"][0], zt - L / 2) if virt else None
        Bl = upright_base(np.array([[1, 0, 0, 1.5], [0, 1, 0, 1.5], [0, 0, 1, 0], [0, 0, 0, 1.0]]), zt + L / 2) if virt else upright_base(Tbw @ ep["T_world_blue"][0], zt + L / 2)
        twin.reset(ep["q"][0], A, Bl)
        blue_now = (lambda: anchor) if virt else (lambda: twin.cube("blue"))
        drawn = lambda Yb_, Bb_: [("yellow", Twb @ Yb_)] + ([] if virt else [("blue", Twb @ Bb_)])
        ref = np.eye(4); ref[:3, 3] = blue_now()[:3, 3]
        if getattr(policy, "base_frame", False):
            ref = np.eye(4)
        inv_ref = np.linalg.inv(ref)
        K = len(ep["t"])
        # replay: after the last demonstrated sample the hand holds its pose and the jaws open fully for REPLAY_TAIL
        # ticks, so the cube comes to rest before it is scored (the single-cube recordings stop ~0.4 s after the release)
        steps = K + REPLAY_TAIL if args.replay else args.max_steps * max(1, args.action_repeat)
        rep_left, a = 0, None
        frames, log = [], {"tcp": [], "yellow": [], "grasp": [], "pen": []}
        closing, plan, pi, prev_tgt, done_p = False, None, 0, None, 0.0
        q_cmd = ep["q"][0].copy()
        t0 = time.time()
        for k in range(steps):
            Yb, Bb = twin.cube("yellow"), blue_now()
            rgb, cls = ren.render(twin.q, twin.width, Twb @ Yb, None if virt else Twb @ Bb)
            base = scene["bg"]
            if caster is not None:                              # same cast shadows as in the training images
                base = caster.apply(base, caster.mask([T for _, T in drawn(Yb, Bb)], L, scene["T_world_rgb"], base.shape[:2]))
            img, _ = painter.draw(base, drawn(Yb, Bb), L, scene["T_world_rgb"])
            ar = cv2.resize((cls == 1).astype(np.float32), (S.OUT_W, S.OUT_H), interpolation=cv2.INTER_AREA)[..., None]
            img = (cv2.resize(rgb, (S.OUT_W, S.OUT_H), interpolation=cv2.INTER_AREA) * ar + img * (1 - ar)).astype(np.uint8)
            tcp_b = twin.hand_pose() @ off
            if args.replay:
                kk = min(k, K - 1)
                tgt_hand, close = ep["T_base_hand"][kk], bool(ep["closing"][kk]) and k < K
            else:
                if plan is None or (pi >= args.exec_horizon and rep_left <= 0):
                    st = SimpleNamespace(tcp=[inv_ref @ tcp_b], yellow=[canonical_cube(inv_ref @ Yb)], blue=[canonical_cube(inv_ref @ Bb)], closing=[float(closing)])
                    plan, done_p = policy.plan(to_policy(img), tokens(st, 0, policy.stats))
                    pi = 0
                if rep_left <= 0:
                    a = plan[pi]; pi += 1
                    rep_left = max(1, args.action_repeat)
                rep_left -= 1
                Tt = np.eye(4)
                Tt[:3, 3] = a[:3] * policy.stats[1] + policy.stats[0]
                Tt[:3, :3] = rot6d_to_matrix(a[3:9])
                tgt = ref @ Tt                                   # TCP target in the base frame
                if prev_tgt is not None and not args.no_smoothing:   # upstream-style smoothing and step limit
                    p = 0.5 * prev_tgt[:3, 3] + 0.5 * tgt[:3, 3]
                    dstep = p - prev_tgt[:3, 3]
                    if np.linalg.norm(dstep) > 0.05:
                        p = prev_tgt[:3, 3] + dstep * 0.05 / np.linalg.norm(dstep)
                    Rm = Slerp([0, 1], Rot.from_matrix([prev_tgt[:3, :3], tgt[:3, :3]]))(0.5).as_matrix()
                    tgt = np.eye(4); tgt[:3, :3], tgt[:3, 3] = Rm, p
                prev_tgt = tgt
                tgt_hand, close = tgt @ np.linalg.inv(off), bool(a[9] > 0.5)
            q_cmd, e_p, _ = ren.ik(tgt_hand, q_cmd, null=0.01, settle=0, iters=100)
            closing = close
            if args.replay:      # the demonstrated jaw opening, continuously; a light squeeze while the cube is held
                twin.step(q_cmd, 0.08 if k >= K else (0.0 if ep["held"][k] else float(ep["width_m"][k])))
            else:
                twin.step(q_cmd, bool(close))
            log.setdefault("track_mm", []).append(float(1e3 * np.linalg.norm((twin.hand_pose() @ off)[:3, 3] - (tgt_hand @ off)[:3, 3])))
            log.setdefault("pad", []).append(twin.pad_penetration())
            log["tcp"].append(tcp_b[:3, 3].tolist()); log["yellow"].append(Yb[:3, 3].tolist()); log["grasp"].append(int(close)); log["pen"].append(twin.penetration())
            vis = img.copy()
            cv2.putText(vis, f"{'replay' if args.replay else 'policy'}  t={k / RATE:4.1f}s  grasp={int(close)}" + ("" if args.replay else f"  done={done_p:.2f}"),
                        (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            real = S.rgb_half(tr, int(ep["rgb_index"][min(k, K - 1)])) if args.side_by_side else None
            frames.append(vis if real is None else np.concatenate([real, vis], 1))
        Yb, Bb = twin.cube("yellow"), blue_now()
        dxy = float(np.linalg.norm((Yb - Bb)[:2, 3])); dz = float(Yb[2, 3] - (zt + (0.5 if virt else 1.5) * L))
        demo_end = Tbw @ ep["T_world_yellow"][-1]             # where the demonstration left the cube
        lifted = float(max(p[2] for p in log["yellow"]) - (zt + L / 2))
        res = {"episode": name, "mode": "replay" if args.replay else "policy", "steps": steps, "seconds": steps / RATE,
               "success": bool(dxy < 0.6 * L and abs(dz) < 0.003 and twin.width > 0.9 * L),
               "final_xy_offset_mm": 1e3 * dxy, "task": "place on mark" if virt else "stack on blue", "end_vs_demo_mm": float(1e3 * np.linalg.norm(Yb[:3, 3] - demo_end[:3, 3])), "final_height_error_mm": 1e3 * dz, "yellow_max_lift_mm": 1e3 * lifted,
               "grasp_commands": int(np.sum(np.diff([0] + log["grasp"]) > 0)), "samples_averaged": 1 if args.replay else args.samples, "exec_horizon": args.exec_horizon,
               "inference_steps": args.inference_steps, "action_repeat": args.action_repeat, "smoothing": not args.no_smoothing, "table_penetration_max_mm": 1e3 * max(log["pen"]),
               "blue_moved_mm": 0.0 if virt else float(1e3 * np.linalg.norm(Bb[:3, 3] - Bl[:3, 3])), "pad_penetration_max_mm": 1e3 * max(log["pad"]), "tracking_error_mm_median": float(np.median(log["track_mm"])),
               "tracking_error_mm_p95": float(np.percentile(log["track_mm"], 95)), "wall_s": time.time() - t0}
        results.append(res)
        tag = f"{name}_{res['mode']}"
        if not getattr(args, "no_video", False):
            w = iio.get_writer(str(out_dir / f"{tag}.mp4"), fps=RATE, codec="libx264", quality=7, macro_block_size=2, pixelformat="yuv420p")
            for f in frames:
                w.append_data(f)
            w.close()
        idx = np.linspace(0, len(frames) - 1, 8).astype(int)
        strip = np.concatenate([frames[i][:, -S.OUT_W:] for i in idx], 1)
        cv2.imwrite(str(out_dir / f"{tag}_strip.jpg"), cv2.cvtColor(cv2.resize(strip, None, fx=0.5, fy=0.5), cv2.COLOR_RGB2BGR))
        (out_dir / f"{tag}.json").write_text(json.dumps(res | {"log": log}, indent=1))
        print(f"{name} [{res['mode']}]: success={res['success']}  final offset {res['final_xy_offset_mm']:.1f} mm, height err {res['final_height_error_mm']:.1f} mm, "
              f"max lift {res['yellow_max_lift_mm']:.0f} mm, grasp cmds {res['grasp_commands']}, table penetration {res['table_penetration_max_mm']:.2f} mm, "
              f"pads into cube {res['pad_penetration_max_mm']:.2f} mm, blue moved {res['blue_moved_mm']:.1f} mm, tracking {res['tracking_error_mm_median']:.1f} mm (p95 {res['tracking_error_mm_p95']:.1f})", flush=True)
    n = sum(r["success"] for r in results)
    (out_dir / f"summary_{'replay' if args.replay else 'policy'}.json").write_text(json.dumps(results, indent=1))
    print(f"\n{n}/{len(results)} successful; videos in {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint")
    ap.add_argument("--episodes", nargs="+", required=True, help="real episodes that give the initial conditions")
    ap.add_argument("--replay", action="store_true", help="track the demonstrated targets instead of the policy")
    ap.add_argument("--max-steps", type=int, default=420)
    ap.add_argument("--exec-horizon", type=int, default=8)
    ap.add_argument("--samples", type=int, default=1, help="flow samples averaged per plan")
    ap.add_argument("--inference-steps", type=int, default=0, help="Euler steps of the flow sampler (0 = the checkpoint's value)")
    ap.add_argument("--action-repeat", type=int, default=1, help="control ticks per predicted action (2 = execute at half the demonstrated speed)")
    ap.add_argument("--no-smoothing", action="store_true", help="disable the 0.5 EMA / 5 cm step limit on the TCP target")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--policy-type", choices=("flow", "act", "dp"), default="flow", help="which policy class the checkpoint holds (act / dp: policy.baselines)")
    ap.add_argument("--side-by-side", action="store_true", help="put the real recording next to the simulation")
    ap.add_argument("--no-video", action="store_true", help="skip the mp4 (the result strip and JSON are still written); for sweeps")
    ap.add_argument("--out", default="rollouts")
    args = ap.parse_args()
    if not args.replay and not args.checkpoint:
        ap.error("--checkpoint is required unless --replay")
    run(args)


if __name__ == "__main__":
    main()
