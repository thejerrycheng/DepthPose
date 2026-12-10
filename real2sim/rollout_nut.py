"""Real-to-sim deployment of the NUT ASSEMBLY policy: the digital twin of the nut recording set-up.

Built from the curation's calibration (data_curation.nut): the Franka at the registered base pose, the
table plane, the static peg (base plate + square column, measured), the nut as a free body (four walls + handle, measured)
and the Magic Leap RGB camera. The policy sees what it saw in training: data_curation.nut.render.compose, i.e. the real clean
background (with the real peg) + the nut + the rendered robot.

Closed loop at 30 Hz, as real2sim.rollout_sim: three tokens (gripper, peg, nut) + image -> flow sample of the next
50 TCP poses -> the first --exec-horizon tracked by IK and joint position servos; gripper closes when grasp > 0.5.

Success: the nut is seated on the peg - the column passes through the hole (centre within (hole - column)/2 + 2 mm of
the column axis in the nut frame), the nut is down on the base plate (bottom within 10 mm of the plate top, tilt < 10 deg)
and the fingers have let go, at the end of the rollout.

Disturbances (--disturb):
  shift    once, during the approach (no grasp yet, nut free on the table) when the hand comes within a random 6-15 cm
           of it, the nut is moved 3-6 cm in a random direction and turned by +-15..40 deg on the table (a push);
  drop     once, when the carried nut is first more than 8 cm above the table, the fingers are forced open for
           0.4 s: the nut falls (out of the hand) and the policy has to pick it up again;
  both     shift, then drop.
The rollout runs up to --max-steps; recovery = success after a disturbance.

    python -m real2sim.rollout_nut --replay --episodes nut_001 nut_002
    python -m real2sim.rollout_nut --checkpoint ckpt.pt --episodes nut_015 --samples 8
    python -m real2sim.rollout_nut --checkpoint ckpt.pt --random-starts 30 --seed 1 --disturb drop
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp

os.environ.setdefault("ML2_STACK_BATCH", "nut")
HERE = Path(__file__).resolve().parents[1]
from data_curation import config as C                                       # noqa: E402
from data_curation.nut import geometry as G                                 # noqa: E402
from data_curation.nut.render import NutAppearance, NutFranka, compose, to_policy   # noqa: E402
from data_curation.stack import common as S                                 # noqa: E402
from data_curation.stack.robot import HOME, PANDA_XML, TCP_Z                # noqa: E402
from policy.dataset import canonical_object, tokens          # noqa: E402
from real2sim.rollout_sim import load_policy, rot6d_to_matrix   # noqa: E402

RATE = 30
SUB = 20
NUT_MASS = 0.078
FRICTION = (0.218, 0.0013, 0.0005)    # nut and peg (printed plastic); torsional low: the nut spins as it lands
PAD_FRICTION = (2.82, 0.05, 0.002)
JAW_SLEW = 0.84
LAG = 0.078
REPLAY_TAIL = 20
GRIP_GAIN = 32.2
# Fitted to the 48 demonstrations by replaying them open loop: replayed open loop,
# the twin reproduces the real carried nut (median 11.5 mm), its rest pose (7.6 mm), the time it takes to come to rest after
# the release (0.57 s vs 0.60 s measured in the video) and seats the nut in 47 of 48.
TABLE_FRICTION = 0.558
SOLREF, DAMPRATIO = 0.00218, 0.46      # nut and peg contacts; dampratio < 1: the nut bounces and rocks on the plate like the real one
ARM_GAIN = 1.346                       # Menagerie arm servos x1.35 (damping x sqrt)


class NutTwin:
    def __init__(self, geo, peg, T_base_peg, z_table):
        spec = mujoco.MjSpec.from_file(str(PANDA_XML))
        spec.option.timestep = 1.0 / (RATE * SUB)
        spec.option.impratio = 10
        spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.5, 1.5, 0.01], pos=[0.4, 0.0, z_table],
                                friction=[TABLE_FRICTION, FRICTION[1], FRICTION[2]], rgba=[0.1, 0.1, 0.1, 1])
        q = Rot.from_matrix(T_base_peg[:3, :3]).as_quat()[[3, 0, 1, 2]]
        pb = spec.worldbody.add_body(name="peg", pos=T_base_peg[:3, 3].tolist(), quat=q.tolist())
        for i, (c, h) in enumerate(peg.boxes()):
            pb.add_geom(name=f"peg{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=h.tolist(), pos=c.tolist(), friction=list(FRICTION),
                        solref=[SOLREF, DAMPRATIO], rgba=[0.95, 0.5, 0.1, 1])
        nb = spec.worldbody.add_body(name="nut", pos=[0.4, 0.1, z_table + geo.thick / 2])
        nb.add_freejoint()
        bx = geo.boxes()
        vol = np.array([np.prod(2 * h) for _, h in bx])
        for i, (c, h) in enumerate(bx):
            nb.add_geom(name=f"nut{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=h.tolist(), pos=c.tolist(), mass=float(NUT_MASS * vol[i] / vol.sum()),
                        friction=list(FRICTION), condim=4, solref=[SOLREF, DAMPRATIO], solimp=[0.98, 0.995, 0.0005, 0.5, 2.0], rgba=[0.9, 0.9, 0.9, 1])
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        for g in range(m.ngeom):
            if m.body(m.geom_bodyid[g]).name in ("left_finger", "right_finger") and m.geom_contype[g] != 0:
                m.geom_friction[g] = PAD_FRICTION
                m.geom_condim[g] = 6
        # Grip force. The Menagerie finger actuator is a 100 N/m position servo: fully closed on the 30 mm handle it
        # squeezes with ~1.5 N and the nut (held by its handle, centre of mass 6 cm away) pivots out of level in the
        # fingers. The real Franka Hand grips with up to 70 N continuous; the servo is made 20x stiffer (~30 N on the
        # handle, force range 100 N) with proportionally more damping.
        for i in range(1, 8):
            ai = m.actuator(f"actuator{i}").id
            m.actuator_gainprm[ai, 0] *= ARM_GAIN
            m.actuator_biasprm[ai, 1] *= ARM_GAIN
            m.actuator_biasprm[ai, 2] *= np.sqrt(ARM_GAIN)
        a = m.actuator("actuator8").id
        m.actuator_gainprm[a, 0] *= GRIP_GAIN
        m.actuator_biasprm[a, 1] *= GRIP_GAIN
        m.actuator_biasprm[a, 2] *= np.sqrt(GRIP_GAIN) * 2
        self.geo, self.peg, self.zt, self.T_peg = geo, peg, z_table, T_base_peg
        self.qadr = np.array([m.jnt_qposadr[m.joint(f"joint{i}").id] for i in range(1, 8)])
        self.fadr = np.array([m.jnt_qposadr[m.joint(f"finger_joint{i}").id] for i in (1, 2)])
        self.nadr = m.jnt_qposadr[m.body("nut").jntadr[0]]
        self.ndof = m.jnt_dofadr[m.body("nut").jntadr[0]]
        self.hand = m.body("hand").id
        self.nut_body = m.body("nut").id
        self.force_open = 0

    def reset(self, q, T_nut):
        d = self.data
        mujoco.mj_resetData(self.model, d)
        d.qpos[self.qadr] = q
        d.qpos[self.fadr] = 0.04
        self.set_nut(T_nut)
        d.ctrl[:7] = q
        d.ctrl[7] = 255
        self._q_prev, self._w_cmd, self.force_open = None, 0.08, 0
        mujoco.mj_forward(self.model, d)
        for _ in range(SUB * 10):
            mujoco.mj_step(self.model, d)

    def set_nut(self, T):
        a = self.nadr
        self.data.qpos[a:a + 3] = T[:3, 3] + [0, 0, 0.0005]
        self.data.qpos[a + 3:a + 7] = Rot.from_matrix(T[:3, :3]).as_quat()[[3, 0, 1, 2]]
        self.data.qvel[self.ndof:self.ndof + 6] = 0

    def step(self, q_des, close):
        d = self.data
        prev = self._q_prev
        self._q_prev = np.array(q_des, float)
        if prev is not None:
            q_des = q_des + LAG * RATE * (q_des - prev)
        d.ctrl[:7] = q_des
        if self.force_open > 0:
            self.force_open -= 1
            close = False
        tgt = float(close) if isinstance(close, (float, np.floating)) and not isinstance(close, bool) else (0.0 if close else 0.08)
        self._w_cmd = float(np.clip(tgt, self._w_cmd - JAW_SLEW / RATE, self._w_cmd + JAW_SLEW / RATE)) if self.force_open <= 0 else 0.08
        d.ctrl[7] = 255.0 * np.clip(self._w_cmd / 0.08, 0.0, 1.0)
        for _ in range(SUB):
            mujoco.mj_step(self.model, d)

    def nut(self):
        a = self.nadr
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

    def finger_contact(self):
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            b1, b2 = self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]
            names = {self.model.body(b1).name, self.model.body(b2).name}
            if "nut" in names and names & {"left_finger", "right_finger"}:
                return True
        return False

    def table_penetration(self):
        worst = 0.0
        tid = self.model.geom("table").id
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if tid in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == tid else c.geom1
                if self.model.body(self.model.geom_bodyid[other]).name.startswith(("link", "hand", "left_finger", "right_finger")):
                    worst = max(worst, -c.dist)
        return worst

    def seated(self):
        """(success flag, details) of the nut on the peg."""
        T = self.nut()
        rel = np.linalg.inv(T) @ self.T_peg
        lim = (self.geo.hole - self.peg.col) / 2 + 0.002
        through = bool(np.all(np.abs(rel[:2, 3]) <= lim))
        bottom = T[2, 3] - self.geo.thick / 2 * abs(T[2, 2])
        plate_top = self.zt + self.peg.plate_t
        tilt = float(np.degrees(np.arccos(np.clip(T[2, 2], -1, 1))))
        down = bool(bottom - plate_top < 0.010 and tilt < 10.0)
        free = not self.finger_contact()
        return through and down and free, {"through_hole": through, "on_plate": down, "released": free, "offset_mm": (1e3 * rel[:2, 3]).tolist(),
                                           "height_above_plate_mm": 1e3 * (bottom - plate_top), "tilt_deg": tilt}


def random_start(rng, starts_b, zt, geo):
    """Nut start pose sampled from the region of the demonstrated starts (axis-aligned box of their xy, +-1 cm, and their yaw range)."""
    P = np.array([[T[0, 3], T[1, 3], G.yaw_of(T)] for T in starts_b])
    lo, hi = P.min(0) - [0.01, 0.01, 0.0], P.max(0) + [0.01, 0.01, 0.0]
    ym = np.arctan2(np.sin(P[:, 2]).mean(), np.cos(P[:, 2]).mean())
    dy = np.angle(np.exp(1j * (P[:, 2] - ym)))
    x, y = rng.uniform(lo[0], hi[0]), rng.uniform(lo[1], hi[1])
    yaw = ym + rng.uniform(dy.min(), dy.max())
    return G.yaw_pose(x, y, zt + geo.thick / 2, yaw)


def run(args):
    proc = C.PROCESSED_DIR
    geo, peg, oj = G.load()
    scene = S.load_scene()
    ren = NutFranka()
    app = NutAppearance()
    Twb, Tbw = ren.T_world_base, ren.T_base_world
    zt = oj["z_table_base_m"]
    T_peg = np.array(oj["T_base_peg"])
    twin = NutTwin(geo, peg, T_peg, zt)
    policy = None if args.replay else load_policy(args.checkpoint, args.device, args.policy_type)
    if policy is not None:
        policy.samples = args.samples
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as iio
    rng = np.random.default_rng(args.seed)
    off = np.eye(4); off[2, 3] = TCP_Z
    ref = np.eye(4); ref[:3, 3] = T_peg[:3, 3]
    if getattr(policy, "base_frame", False):
        ref = np.eye(4)
    inv_ref = np.linalg.inv(ref)
    # initial conditions: real episodes, or random starts in the demonstrated region
    cases = []
    for name in args.episodes or []:
        ep = dict(np.load(proc / name / "episode.npz"))
        cases.append((name, ep, Tbw @ ep["T_world_yellow"][0]))
    if args.random_starts:
        pool = [d.name for d in sorted(proc.glob("nut_[0-9][0-9][0-9]")) if (d / "episode.npz").exists()]
        starts = [Tbw @ np.load(proc / n / "episode.npz")["T_world_yellow"][0] for n in pool]
        for i in range(args.random_starts):
            n = pool[rng.integers(len(pool))]
            cases.append((f"rand{i:03d}", dict(np.load(proc / n / "episode.npz")), random_start(rng, starts, zt, geo)))
    results = []
    for name, ep, A in cases:
        A = A.copy(); A[2, 3] = zt + geo.thick / 2
        A[:3, :3] = G.yaw_pose(0, 0, 0, G.yaw_of(A))[:3, :3]
        twin.reset(ep["q"][0], A)
        K = len(ep["t"])
        steps = K + REPLAY_TAIL if args.replay else args.max_steps
        dist = {"mode": args.disturb, "events": []}
        # shift: once, DURING THE APPROACH - no grasp yet, the nut lying free on the table, the hand within a random
        # 6-15 cm of it (horizontally). (v1 drew a time and postponed it while the hand was closed, which moved nuts
        # that were already falling onto or resting on the column after the release; those rollouts were invalid.)
        shift_pending = args.disturb in ("shift", "both")
        shift_r = float(rng.uniform(0.06, 0.15))
        grasped_once = False
        drop_done = args.disturb not in ("drop", "both")
        frames, log = [], {"tcp": [], "nut": [], "grasp": [], "pen": []}
        closing, plan, pi, prev_tgt, done_p, a = False, None, 0, None, 0.0, None
        q_cmd = ep["q"][0].copy()
        succ_t = None
        t0 = time.time()
        for k in range(steps):
            N = twin.nut()
            # ---- disturbances
            tcp_now = (twin.hand_pose() @ off)[:3, 3]
            on_table = abs(N[2, 3] - (zt + geo.thick / 2)) < 0.004 and not twin.finger_contact()
            if shift_pending and not grasped_once and on_table and np.linalg.norm(tcp_now[:2] - N[:2, 3]) < shift_r:
                shift_pending = False
                ang = rng.uniform(0, 2 * np.pi)
                dxy = rng.uniform(0.03, 0.06) * np.array([np.cos(ang), np.sin(ang)])
                dyaw = np.radians(rng.uniform(15, 40)) * rng.choice([-1, 1])
                Nn = G.yaw_pose(N[0, 3] + dxy[0], N[1, 3] + dxy[1], N[2, 3], G.yaw_of(N) + dyaw)
                twin.set_nut(Nn); mujoco.mj_forward(twin.model, twin.data)
                dist["events"].append({"t": k / RATE, "type": "shift", "dxy_mm": (1e3 * dxy).tolist(), "dyaw_deg": float(np.degrees(dyaw))})
                plan = None
                N = twin.nut()
            if not drop_done and N[2, 3] - (zt + geo.thick / 2) > 0.08 and twin.finger_contact():
                twin.force_open = int(0.4 * RATE)
                drop_done = True
                dist["events"].append({"t": k / RATE, "type": "drop", "height_mm": float(1e3 * (N[2, 3] - zt))})
                plan = None
            img = compose(ren, scene["bg"], twin.q, twin.width, Twb @ N, app)
            tcp_b = twin.hand_pose() @ off
            if args.replay:
                kk = min(k, K - 1)
                tgt_hand, close = ep["T_base_hand"][kk], bool(ep["closing"][kk]) and k < K
            else:
                if plan is None or pi >= args.exec_horizon:
                    st = SimpleNamespace(tcp=[inv_ref @ tcp_b], yellow=[canonical_object(inv_ref @ N, "nut")],
                                         blue=[canonical_object(inv_ref @ T_peg, "peg")], closing=[float(closing)])
                    plan, done_p = policy.plan(to_policy(img), tokens(st, 0, policy.stats))
                    pi = 0
                a = plan[pi]; pi += 1
                Tt = np.eye(4)
                Tt[:3, 3] = a[:3] * policy.stats[1] + policy.stats[0]
                Tt[:3, :3] = rot6d_to_matrix(a[3:9])
                tgt = ref @ Tt
                if prev_tgt is not None:
                    p = 0.5 * prev_tgt[:3, 3] + 0.5 * tgt[:3, 3]
                    dstep = p - prev_tgt[:3, 3]
                    if np.linalg.norm(dstep) > 0.05:
                        p = prev_tgt[:3, 3] + dstep * 0.05 / np.linalg.norm(dstep)
                    Rm = Slerp([0, 1], Rot.from_matrix([prev_tgt[:3, :3], tgt[:3, :3]]))(0.5).as_matrix()
                    tgt = np.eye(4); tgt[:3, :3], tgt[:3, 3] = Rm, p
                prev_tgt = tgt
                tgt_hand, close = tgt @ np.linalg.inv(off), bool(a[9] > 0.5)
            q_cmd, _, _ = ren.ik(tgt_hand, q_cmd, null=0.01, settle=0, iters=100)
            closing = close
            grasped_once = grasped_once or bool(close)
            if args.replay:
                twin.step(q_cmd, 0.08 if k >= K else (0.0 if ep["held"][k] else float(ep["width_m"][k])))
            else:
                twin.step(q_cmd, bool(close))
            log["tcp"].append(tcp_b[:3, 3].tolist()); log["nut"].append(N[:3, 3].tolist()); log["grasp"].append(int(close)); log["pen"].append(twin.table_penetration())
            ok_now, _ = twin.seated()
            if ok_now and succ_t is None:
                succ_t = k / RATE
            if not args.no_video:
                vis = img.copy()
                txt = f"{'replay' if args.replay else 'policy'}  t={k / RATE:4.1f}s  grasp={int(close)}"
                cv2.putText(vis, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                for e in dist["events"]:
                    if 0 <= k / RATE - e["t"] < 1.2:
                        cv2.putText(vis, f"DISTURBANCE: {e['type']}", (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 60, 60), 2, cv2.LINE_AA)
                if ok_now:
                    cv2.putText(vis, "nut seated", (8, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 80), 2, cv2.LINE_AA)
                frames.append(vis)
            if args.stop_on_success and succ_t is not None and k / RATE - succ_t > 1.0:
                break
        ok, det = twin.seated()
        res = {"case": name, "mode": "replay" if args.replay else "policy", "success": bool(ok), "first_seated_s": succ_t, "steps": k + 1,
               "disturbance": dist, **det, "nut_max_lift_mm": float(1e3 * (max(p[2] for p in log["nut"]) - zt)),
               "grasp_commands": int(np.sum(np.diff([0] + log["grasp"]) > 0)), "table_penetration_max_mm": 1e3 * max(log["pen"]),
               "samples_averaged": 1 if args.replay else args.samples, "exec_horizon": args.exec_horizon, "wall_s": time.time() - t0}
        results.append(res)
        tag = f"{name}_{res['mode']}" + (f"_{args.disturb}" if args.disturb != "none" else "")
        if frames:
            w = iio.get_writer(str(out_dir / f"{tag}.mp4"), fps=RATE, codec="libx264", quality=7, macro_block_size=2, pixelformat="yuv420p")
            for f in frames:
                w.append_data(f)
            w.close()
        (out_dir / f"{tag}.json").write_text(json.dumps(res | {"log": log}, indent=1))
        print(f"{name} [{res['mode']}{'/' + args.disturb if args.disturb != 'none' else ''}]: success={ok} seated@{succ_t} through={det['through_hole']} "
              f"on_plate={det['on_plate']} released={det['released']} offset {np.round(det['offset_mm'], 1)} mm, height {det['height_above_plate_mm']:.1f} mm, "
              f"lift {res['nut_max_lift_mm']:.0f} mm, grasps {res['grasp_commands']}, events {[e['type'] for e in dist['events']]}, {res['wall_s']:.0f} s", flush=True)
    n = sum(r["success"] for r in results)
    (out_dir / f"summary_{'replay' if args.replay else 'policy'}_{args.disturb}.json").write_text(json.dumps(results, indent=1))
    print(f"\n{n}/{len(results)} successful; results in {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint")
    ap.add_argument("--episodes", nargs="*", default=[])
    ap.add_argument("--random-starts", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--disturb", choices=("none", "shift", "drop", "both"), default="none")
    ap.add_argument("--max-steps", type=int, default=360)
    ap.add_argument("--exec-horizon", type=int, default=8)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--policy-type", choices=("flow", "act", "dp"), default="flow")
    ap.add_argument("--stop-on-success", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--out", default="rollouts/nut")
    args = ap.parse_args()
    if not args.replay and not args.checkpoint:
        ap.error("--checkpoint is required unless --replay")
    run(args)


if __name__ == "__main__":
    main()
