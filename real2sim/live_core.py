"""Core of the live "run the policy yourself" scene: one MuJoCo twin per visitor, one shared policy.

The closed loop is the one of
real2sim.rollout_sim.run() - same twin, same observation (camera-matched robot render + painted cubes +
cast shadows on the clean background), same tokens, same action decoding, target smoothing and IK - with
three differences that an interactive scene needs:

  asynchronous planning   run() stops the simulation while the policy plans. Here the physics keeps
                          stepping at 30 Hz with the plan it has. A plan computed from the state at tick
                          k0 predicts the targets of ticks k0, k0+1, ...; when it arrives at tick k it is
                          entered at index k - k0, so latency drops the stale head of the plan instead of
                          delaying it. The next plan is requested early by the measured latency so that it
                          lands when --exec-horizon actions of the current one have been executed.
  no per-episode colours  run() refines the cube colours on the first frames of the real episode whose
                          start it copies (CubePainter.calibrate_episode). A visitor's placement has no
                          recording, so the cubes are drawn with the global appearance model only.
  external force          a capped spring pulls a grabbed point of a cube towards a target
                          (data.xfrc_applied, held over a control tick; damping on the cube's joint).

Environment: HUMANEGO_PANDA_XML overrides the path of the Menagerie Panda (deployment bundle).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp

import real2sim.rollout_sim as RS
import data_curation.stack.robot as _robot
from policy.dataset import canonical_cube, tokens
from real2sim.rollout_sim import RATE, Twin, rot6d_to_matrix, to_policy
from types import SimpleNamespace

if os.environ.get("HUMANEGO_PANDA_XML"):
    RS.PANDA_XML = _robot.PANDA_XML = Path(os.environ["HUMANEGO_PANDA_XML"])
S, TCP_Z, Franka = RS.S, RS.TCP_Z, RS.Franka

from deployment.paths import task_file
CUBES = ("yellow", "blue")
# Single-cube task (place the yellow cube on the mark): no blue cube exists. "blue" is then the VIRTUAL anchor under the mark
# (data_curation.stack.common.VIRTUAL_ANCHOR): fixed, never drawn, never simulated; the twin's blue body is parked out of reach.
VIRT = bool(S.VIRTUAL_ANCHOR)
PARK_XY = (1.2, 1.2)
MARGIN = 0.02            # m, placement allowed this far outside the extent of the training starts
MIN_GAP = 0.004          # m, smallest gap between the two cubes at placement (corner to corner, any yaw)
FORCE_MAX = 2.0          # N
FORCE_K = 20.0           # N/m   -> saturates 10 cm from the target
FORCE_C = 1.2            # N s/m on the pulled cube's translation (damping ratio 0.77 for the 0.030 kg cube)
TORQUE_C = 2e-4          # N m s/rad on its rotation
FORCE_STALE_S = 1.0      # a force that the client stopped refreshing is released after this
FORCE_BOX = np.array([[-0.3, 0.9], [-0.8, 0.5], [0.0, 0.6]])   # target clamp, base frame (z relative to the table)
MAX_RUN_S = None         # no time limit (user decision 2026-11-24): the policy keeps running until Pause or Reset
# Smoothing of the executed motion (user: "the policy deployed is so jittery"). Three sources of jitter, three fixes:
#   chunk seams      consecutive plans disagree by ~1 cm where one takes over  -> cross-fade old -> new over BLEND_TICKS
#   target noise     per-step noise inside a chunk                              -> low-pass, new-sample weight SMOOTH_ALPHA
#   joint jumps      IK switching branch between two ticks                      -> joint speed limit Q_RATE (rad/s)
# Env overrides exist only so live_experiment can compare settings.
import os
BLEND_TICKS = int(os.environ.get("LIVE_BLEND_TICKS", 6))
SMOOTH_ALPHA = float(os.environ.get("LIVE_SMOOTH_ALPHA", 0.35))
Q_RATE = float(os.environ.get("LIVE_Q_RATE", 2.0))
# Stall breaker. Measured (sweep of 2026-11-25, 36 placements x 11 settings): on 7 placements the hand never
# left its start pose under ANY smoothing setting. There the flow samples are bimodal ("wait" / "go", 13-145 mm
# of travel in one chunk) and their mean moves ~3 mm per executed chunk. AGG selects how samples are combined:
#   mean    mean of all samples (the old behaviour)
#   stall   mean, but after the hand moved < STALL_MM in STALL_S (gripper open, cubes not stacked) the next
#           STALL_HOLD_S of plans average only the ACTIVE_K farthest-travelling samples
#   active  always the ACTIVE_K farthest-travelling samples
AGG = os.environ.get("LIVE_AGG", "stall")
ACTIVE_K = int(os.environ.get("LIVE_ACTIVE_K", 3))
STALL_S = float(os.environ.get("LIVE_STALL_S", 1.5))
STALL_MM = float(os.environ.get("LIVE_STALL_MM", 10.0))
STALL_HOLD_S = float(os.environ.get("LIVE_STALL_HOLD_S", 2.0))
# Tokens from perception only (user requirement 2026-11-25, for the real robot): the cube poses in the tokens come from
# real2sim.perception (the curation's RGB-D cube measurement, online) fed by the simulated camera, the hand pose from the
# joint encoders. 0 = the old privileged tokens (simulator cube poses), kept only to measure what perception costs.
PERCEPTION = os.environ.get("LIVE_PERCEPTION", "1") != "0"
# Deployment camera (real2sim.cameras): "ml2" = the recording camera, "d435" = a RealSense D435 at the same pose.
# The camera's own image and depth feed perception; the policy gets that image rectified to the Magic Leap view.
CAMERA = os.environ.get("LIVE_CAMERA", "ml2")
CAMERA_CHOICES = [c for c in os.environ.get("LIVE_CAMERA_CHOICES", "").split(",") if c]     # further cameras a visitor may pick (the server sets ml2,d435)
Q_OBSERVE_SWING = float(os.environ.get("LIVE_OBSERVE_SWING", 1.6))   # rad added to joint 1 for the initial look
CAM_HZ = 12.0            # live camera view frames per second per session
CAM_JPEG_QUALITY = 78
RESET_XY_JITTER, RESET_YAW_JITTER = 0.008, np.radians(8)   # reset = a real demonstration's start layout + this jitter (1 sigma)
HOLD_TICKS = 15          # success must hold this many ticks (0.5 s)


def clampf(v, lo, hi, default=None):
    """Finite float in [lo, hi]; `default` (or the midpoint) when v is not a finite number."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        v = float("nan")
    if not np.isfinite(v):
        v = (lo + hi) / 2 if default is None else default
    return float(min(max(v, lo), hi))


def upright(x, y, yaw, z):
    T = np.eye(4)
    T[:3, :3] = Rot.from_euler("z", yaw).as_matrix()
    T[:3, 3] = [x, y, z]
    return T


class LiveTwin(Twin):
    """Twin whose control tick can apply an external wrench that is recomputed every physics substep."""

    def __init__(self, z_table, edge):
        super().__init__(z_table, edge)
        self.bid = {nm: self.model.body(f"cube_{nm}").id for nm in CUBES}
        self.dadr = {nm: self.model.jnt_dofadr[self.model.body(f"cube_{nm}").jntadr[0]] for nm in CUBES}

    def set_cube(self, nm, T):
        """Kinematic placement (idle phase only)."""
        d, a, v = self.data, self.cadr[nm], self.dadr[nm]
        d.qpos[a:a + 3] = T[:3, 3]
        d.qpos[a + 3:a + 7] = Rot.from_matrix(T[:3, :3]).as_quat()[[3, 0, 1, 2]]
        d.qvel[v:v + 6] = 0
        mujoco.mj_forward(self.model, d)

    def step(self, q_des, close, pull=None):
        """Twin.step (unchanged, so the gripper and servo behaviour is always rollout_sim's) with an optional
        `pull` = (cube, grab point in the cube frame, target): a spring from the grabbed point to the target,
        capped at FORCE_MAX. The spring force is held over the control tick (zero-order hold; with k = 20 N/m
        and 0.030 kg, omega dt = 0.86 at 30 Hz); the damping is put on the cube's free joint, which MuJoCo
        integrates implicitly, so it is stable at any tick length. Returns the applied force (N)."""
        d, m = self.data, self.model
        d.xfrc_applied[:] = 0
        for nm in CUBES:
            v = self.dadr[nm]
            m.dof_damping[v:v + 3] = FORCE_C if (pull is not None and pull[0] == nm) else 0.0
            m.dof_damping[v + 3:v + 6] = TORQUE_C if (pull is not None and pull[0] == nm) else 0.0
        force = 0.0
        if pull is not None:
            nm, local, target = pull
            b = self.bid[nm]
            r = d.xmat[b].reshape(3, 3) @ local
            F = FORCE_K * (target - (d.xpos[b] + r))
            force = float(np.linalg.norm(F))
            if force > FORCE_MAX:
                F *= FORCE_MAX / force
                force = FORCE_MAX
            d.xfrc_applied[b, :3] = F
            d.xfrc_applied[b, 3:] = np.cross(r, F)
        super().step(q_des, close)
        d.xfrc_applied[:] = 0
        return force


class Shared:
    """Everything loaded once: calibration, policy, the camera-matched renderer (used ONLY from the single
    planning thread: its GL context lives there) and an IK model (used only from the event-loop thread)."""

    def __init__(self, checkpoint, device, samples=8, exec_horizon=8, inference_steps=0, extra=()):
        self.calib = json.loads((S.SCENE_DIR / "calibration.json").read_text())
        self.scene = S.load_scene()
        self.L = float(self.calib["cube_edge_m"])
        self.ik_model = Franka(render=False, cube_edge=self.L)
        self.Twb, self.Tbw = self.ik_model.T_world_base, self.ik_model.T_base_world
        self.zt = float(self.calib["table"]["offset_m"] - np.array(self.calib["table"]["normal"]) @ self.Twb[:3, 3])
        self.defaults = json.loads(task_file(S.BATCH).read_text())
        self.q_start = np.array(self.defaults["q_start"], float)
        self.q_observe = self.q_start.copy(); self.q_observe[0] = np.clip(self.q_start[0] + Q_OBSERVE_SWING, -2.8, 2.8)   # arm swung away from the camera
        self.bounds = {c: {a: [self.defaults["region"][c][a][0] - MARGIN, self.defaults["region"][c][a][1] + MARGIN] for a in "xy"} for c in CUBES}
        self.default_place = {c: dict(self.defaults["starts"][self.defaults["default"]][c]) for c in CUBES}
        self.anchor = upright(self.defaults["anchor"]["x"], self.defaults["anchor"]["y"], 0.0, self.zt - self.L / 2) if VIRT else None
        self.task = "place" if VIRT else "stack"
        self.checkpoint, self.device, self.samples, self.exec_horizon, self.inference_steps = str(checkpoint), device, samples, exec_horizon, inference_steps
        self.off = np.eye(4); self.off[2, 3] = TCP_Z
        self.ren = self.painter = self.caster = self.policy = None
        # visitor-selectable policies: id -> {label, type, checkpoint}; the first is the default. `extra` = [(id, label, type, path)]
        self.specs = {"humanego": {"label": "HumanEgo", "type": "flow", "checkpoint": self.checkpoint}}
        for pid, label, ptype, path in extra:
            self.specs[pid] = {"label": label.replace("_", " "), "type": ptype, "checkpoint": str(path)}
        self.default_policy, self.policies = "humanego", {}
        self.cam_kit = None                                 # second renderer, owned by the camera thread
        self.train_starts = self.defaults.get("train_starts") or [self.default_place]
        self.rng = np.random.default_rng()
        self.plan_ms = []                                   # wall time of every plan (observation + inference)
        from real2sim.cameras import CAMERAS
        self.cam = CAMERAS[CAMERA]
        self.camera_ids = [CAMERA] + [c for c in CAMERA_CHOICES if c != CAMERA and c in CAMERAS]     # visitor-selectable cameras, default first
        self.view_kits = {}
        self.cover_pose = {}                                # camera id -> centre of the camera-pose randomisation
        self.bg_cam = self.cam.from_ml2(self.scene["bg"])     # the recorded background as this camera sees it
        self.stage_ms = {k: [] for k in ("render", "perception", "rectify", "policy")}
        self.percept_ms = []                                # wall time of the cube perception inside it
        self.noise_rng = np.random.default_rng(0)           # simulated depth noise

    def load_in_worker(self):
        """Call once FROM the planning thread (creates the GL context and the model there)."""
        from data_curation.stack.appearance import CubePainter
        from real2sim.cameras import CAMERAS as CAMERAS_
        self.painter = CubePainter()                        # global appearance model, no per-episode refinement
        self.kits = {}                                      # camera id -> renderer etc. of the planning thread
        for cid in self.camera_ids:
            cam = CAMERAS_[cid]
            ren = Franka(cube_edge=self.L, K=cam.K)
            cst = None
            try:
                from data_curation.stack.shadows import ShadowCaster as _SC
                cst = _SC(ren)
            except Exception as ex:
                print(f"shadows disabled ({ex})", flush=True)
            self.kits[cid] = {"cam": cam, "bg": cam.from_ml2(self.scene["bg"]), "ren": ren, "painter": self.painter, "caster": cst}
        self.ren = self.kits[CAMERA]["ren"]
        self.caster = self.kits[CAMERA]["caster"]
        self.policy = RS.load_policy(self.checkpoint, self.device)
        self.policy.samples = self.samples
        self.policy.active_k = ACTIVE_K
        if self.inference_steps:
            self.policy.cfg.num_inference_steps = self.inference_steps
        self.policies = {"humanego": self.policy}
        for pid, sp in list(self.specs.items()):
            if pid == "humanego":
                continue
            try:                                             # baselines run as they were evaluated: one sample, their own sampler
                self.policies[pid] = RS.load_policy(sp["checkpoint"], self.device, sp["type"])
            except Exception as ex:
                print(f"policy {pid} not loaded ({ex!r})", flush=True)
                del self.specs[pid]
        snap = {"q": self.q_start, "width": 0.08, "closing": False, "ref": np.eye(4),
                "Yb": upright(0.33, -0.33, 0, self.zt + self.L / 2), "Bb": upright(0.23, -0.15, 0, self.zt + self.L / 2), "tcp": np.eye(4)}
        snap["ref"][:3, 3] = snap["Bb"][:3, 3]
        for pid in self.policies:                            # warm-up (first call compiles / allocates)
            for _ in range(2):
                self.observe_and_plan(dict(snap, policy=pid))
        self.plan_ms.clear()

    def load_camera_worker(self):
        """Call once FROM the camera thread: its own renderer / painter / shadow caster (own GL context), so the
        live camera view never waits for, or delays, the planning thread."""
        from data_curation.stack.appearance import CubePainter
        from real2sim.cameras import CAMERAS as CAMERAS_
        painter = CubePainter()
        for cid in self.camera_ids:
            cam = CAMERAS_[cid]
            ren = Franka(cube_edge=self.L, K=cam.K)
            caster = None
            try:
                from data_curation.stack.shadows import ShadowCaster
                caster = ShadowCaster(ren)
            except Exception as ex:
                print(f"camera view: shadows disabled ({ex})", flush=True)
            self.view_kits[cid] = {"cam": cam, "bg": cam.from_ml2(self.scene["bg"]), "ren": ren, "painter": painter, "caster": caster}
        self.cam_kit = self.view_kits

    def camera_jpeg(self, snap):
        """Camera-thread job: the image the policy is given for this state (same compositing), JPEG bytes."""
        img = self.image(snap, self.cam_kit)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, CAM_JPEG_QUALITY])
        return buf.tobytes() if ok else None

    def random_place(self):
        """A start layout inside the training distribution: the start of one real demonstration, both cubes
        together (their relative placement is part of the distribution), plus a small jitter; clamped to the
        allowed region and rejected if the cubes would touch."""
        for _ in range(50):
            d = self.train_starts[int(self.rng.integers(len(self.train_starts)))]
            out = {}
            for c in CUBES:
                x, y, yaw = self.clamp_place(c, d[c]["x"] + self.rng.normal(0, RESET_XY_JITTER), d[c]["y"] + self.rng.normal(0, RESET_XY_JITTER),
                                             d[c].get("yaw", 0.0) + self.rng.normal(0, RESET_YAW_JITTER))
                out[c] = {"x": x, "y": y, "yaw": yaw}
            if VIRT:
                out["blue"] = dict(self.default_place["blue"])
                return out
            if not self.overlap((out["yellow"]["x"], out["yellow"]["y"]), (out["blue"]["x"], out["blue"]["y"])):
                return out
        return {c: dict(self.default_place[c]) for c in CUBES}

    def image(self, snap, kit=None, with_cls=False):
        """The deployment camera's colour image for a state snapshot (the compositing of rollout_sim.run(), in
        this camera's intrinsics). The policy is given self.cam.rectify() of it."""
        k = (kit or self.kits)[snap.get("camera", CAMERA)]    # kit: the camera thread's own renderers
        ren, painter, caster = k["ren"], k["painter"], k["caster"]
        scene, L, Twb = self.scene, self.L, self.Twb
        Yb, Bb = snap["Yb"], snap["Bb"]
        Tc = snap.get("T_cam")                               # the visitor's camera pose (None = the recording pose)
        Twr = scene["T_world_rgb"] if Tc is None else Tc
        ren.set_camera(Twr)                                 # renderers are shared between visitors: set the pose every time
        rgb, cls = ren.render(snap["q"], snap["width"], Twb @ Yb, None if VIRT else Twb @ Bb)
        drawn = [("yellow", Twb @ Yb)] + ([] if VIRT else [("blue", Twb @ Bb)])
        base, Ko = (k["bg"] if snap.get("bg") is None else snap["bg"]), k["cam"].K_out
        if caster is not None:
            base = caster.apply(base, caster.mask([T for _, T in drawn], L, Twr, base.shape[:2], K_out=Ko))
        img, _ = painter.draw(base, drawn, L, Twr, K_out=Ko)
        ar = cv2.resize((cls == 1).astype(np.float32), (S.OUT_W, S.OUT_H), interpolation=cv2.INTER_AREA)[..., None]
        out = (cv2.resize(rgb, (S.OUT_W, S.OUT_H), interpolation=cv2.INTER_AREA) * ar + img * (1 - ar)).astype(np.uint8)
        return (out, cls) if with_cls else out

    def observe_and_plan(self, snap):
        """Planning-thread job: observation image + tokens -> (actions (H,10), done probability, seconds)."""
        t0 = time.perf_counter()
        trk = snap.get("tracker")
        if trk is not None:                                  # tokens from perception: camera frame -> cube poses
            from real2sim import perception as P
            kc = self.kits[snap.get("camera", CAMERA)]; cam, ren = kc["cam"], kc["ren"]
            Twr = self.scene["T_world_rgb"] if snap.get("T_cam") is None else snap["T_cam"]
            img, cls = self.image(snap, with_cls=True)
            tp = time.perf_counter()
            if not trk.log:
                # Initial look. At its start pose the arm hides a cube from the camera in ~1 layout of 4 (measured:
                # 15 of 66), and a cube that was never seen cannot be planned for. So the cubes are acquired from
                # frames taken with the arm at Q_OBSERVE, swung out of the camera's view - on the robot: go there,
                # look, go to the start pose. Here the camera frame is rendered with the arm there (the cubes do
                # not move before the run starts).
                look = dict(snap, q=self.q_observe, width=0.08)
                img0, cls0 = self.image(look, with_cls=True)
                far = np.eye(4); far[:3, 3] = 10.0
                for _ in range(P.CONFIRM + 1):
                    trk.update(*P.sim_frame(ren, img0, cls0, Twr, self.noise_rng, cam=cam), far, 0.08, False)
                img, cls = self.image(snap, with_cls=True)   # the renderer is back at the real state
            first = len(trk.log) <= P.CONFIRM + 1
            ta = time.perf_counter()
            xyz, valid, rgb, exclude = P.sim_frame(ren, img, cls, Twr, self.noise_rng, cam=cam)
            frame3d = (xyz, valid)
            tb = time.perf_counter()
            T = trk.update(xyz, valid, rgb, exclude, self.Twb @ snap["tcp"], float(snap["width"]), bool(snap["closing"]))
            if not first:                                     # steady state only (the first plan also takes the initial look)
                # "camera" = what the simulator spends making the colour + depth frame (a real camera delivers it);
                # "perception" = cube estimation on that frame (what the robot computer spends)
                self.stage_ms["render"].append(1e3 * (ta - t0)); self.stage_ms["perception"].append(1e3 * (time.perf_counter() - tb))
                self.stage_ms.setdefault("depth_frame", []).append(1e3 * (tb - ta))
            if T["yellow"] is None or T["blue"] is None:
                # no plan without both cubes (e.g. the arm hides one at the start): a light result, not an
                # exception - an exception keeps this whole camera frame alive through its traceback, and at one
                # retry per tick that exhausted the serving machine's memory (2026-11-25)
                return None, 0.0, time.perf_counter() - t0, img
            Yb, Bb = self.Tbw @ T["yellow"], self.Tbw @ T["blue"]
            if trk.ref is None:                              # reference frame of the run: the perceived blue cube at the first frame
                trk.ref = np.eye(4); trk.ref[:3, 3] = Bb[:3, 3]
            ref = trk.ref
            self.percept_ms.append(1e3 * (time.perf_counter() - tp))
            trk.err.append([1e3 * float(np.linalg.norm(Yb[:3, 3] - snap["Yb"][:3, 3])), 1e3 * float(np.linalg.norm(Bb[:3, 3] - snap["Bb"][:3, 3]))])   # vs the simulator (record only)
        else:
            img = self.image(snap)
            Yb, Bb, ref = snap["Yb"], snap["Bb"], snap["ref"]
        inv_ref = np.linalg.inv(ref)
        st = SimpleNamespace(tcp=[inv_ref @ snap["tcp"]], yellow=[canonical_cube(inv_ref @ Yb)],
                             blue=[canonical_cube(inv_ref @ Bb)], closing=[float(snap["closing"])])
        t1 = time.perf_counter()
        if snap.get("T_cam") is not None and trk is not None:  # camera away from the recording pose: re-project its RGB-D frame to the training view
            from real2sim.cameras import reproject
            pimg = to_policy(reproject(img, frame3d[0], frame3d[1], snap["T_cam"], (self.calib["table"]["normal"], self.calib["table"]["offset_m"]), self.scene["T_world_rgb"], rays_world=snap.get("rays"))[0])
        else:
            pimg = to_policy(self.kits[snap.get("camera", CAMERA)]["cam"].rectify(img))     # same optical centre: an exact homography to the Magic Leap view
        t2 = time.perf_counter()
        pid = snap.get("policy", self.default_policy)
        pol = self.policies.get(pid, self.policy)
        if self.specs.get(pid, {}).get("type", "flow") == "flow":
            plan, done = pol.plan(pimg, tokens(st, 0, pol.stats), active=bool(snap.get("active", False)))
        else:
            plan, done = pol.plan(pimg, tokens(st, 0, pol.stats))
        dt = time.perf_counter() - t0
        self.plan_ms.append(1e3 * dt)
        self.stage_ms["rectify"].append(1e3 * (t2 - t1)); self.stage_ms["policy"].append(1e3 * (time.perf_counter() - t2))
        return plan, done, dt, img

    # --- validation shared by the server and the tests
    def clamp_place(self, cube, x, y, yaw):
        b = self.bounds[cube]
        d = self.default_place[cube]
        return clampf(x, *b["x"], default=d["x"]), clampf(y, *b["y"], default=d["y"]), clampf(yaw, -np.pi, np.pi, default=0.0)

    def overlap(self, a, b):
        """True when two upright cubes at (x, y) could touch at any yaw (centres closer than the diagonal + gap)."""
        return float(np.hypot(a[0] - b[0], a[1] - b[1])) < self.L * np.sqrt(2) + MIN_GAP


class Session:
    """One visitor's simulation. All methods run in the event-loop thread; planning is handed to
    `submit(snapshot) -> concurrent.futures.Future` (the single planning thread)."""

    def __init__(self, shared: Shared, twin: LiveTwin, submit, submit_cam=None):
        self.sh, self.twin, self.submit, self.submit_cam = shared, twin, submit, submit_cam
        self.cam_pending, self.cam_last, self.cam_frame = None, 0.0, None
        self.place = {c: dict(shared.default_place[c]) for c in CUBES}
        self.policy_id = shared.default_policy
        self.camera_id = shared.camera_ids[0]
        self.T_cam, self.bg, self.rays = None, None, None    # camera pose (world) when moved away from the recording pose
        self.reset()

    # --- commands
    def _poses(self):
        z = self.sh.zt + self.sh.L / 2
        P = {c: upright(self.place[c]["x"], self.place[c]["y"], self.place[c]["yaw"], z) for c in CUBES}
        if VIRT:
            P["blue"] = upright(PARK_XY[0], PARK_XY[1], 0.0, z)        # the twin's unused blue body
        return P

    def _restart(self):
        """Robot at the start pose, cubes at self.place, settled; phase idle."""
        P = self._poses()
        self.twin.reset(self.sh.q_start, P["yellow"], P["blue"])
        self.phase, self.result, self.t, self.k = "idle", None, 0.0, 0
        self.q_cmd = self.sh.q_start.copy()
        self.closing, self.plan, self.plan_k0, self.prev_tgt, self.a = False, None, 0, None, None
        self.pending, self.pending_k0, self.done_p = None, 0, 0.0
        self.old_plan, self.old_k0, self.switch_k = None, 0, 0
        self.lat = 0.15                                      # s, running estimate of the plan latency
        self.pull, self.pull_t, self.force = None, 0.0, 0.0
        self.ok_ticks, self.lift = 0, 0.0
        self.hand_hist, self.active_until, self.stall_breaks = [], -1, 0
        self.raw_tgt = None
        self.blind, self.retry_t = 0, 0.0                    # plans refused because a cube was not visible; earliest time of the next request
        self.tracker = None
        self.epoch = getattr(self, "epoch", 0) + 1           # invalidates plans requested before this point

    def reset(self, randomize=False):
        self.place = self.sh.random_place() if randomize else {c: dict(self.sh.default_place[c]) for c in CUBES}
        self._restart()

    def set_policy(self, pid):
        """Switch the policy this visitor runs; the scene restarts (same cube layout) so no plan of the old policy is executed."""
        if pid not in self.sh.policies:
            return "unknown policy"
        if pid != self.policy_id:
            self.policy_id = pid
            self._restart()
        return None

    def move_camera(self, random=True):
        """Put this visitor's camera at a random pose that still sees the whole cube region (random=True), or back
        at the recording pose. The scene restarts with the same cube layout."""
        from real2sim.cameras import covering_pose, covers, jitter_pose, plane_homography
        sh = self.sh
        cam = (sh.kits[self.camera_id]["cam"] if sh.kits else sh.cam)
        if not random:
            self.T_cam = self.bg = self.rays = None
            self._restart()
            return None
        T0, L, z0, ts = np.array(sh.scene["T_world_rgb"], float), sh.L, sh.zt, sh.train_starts
        pad = L / 2 + 0.02
        pts = np.array([[x, y, z] for c in CUBES for x in (min(t[c]["x"] for t in ts) - pad, max(t[c]["x"] for t in ts) + pad)
                        for y in (min(t[c]["y"] for t in ts) - pad, max(t[c]["y"] for t in ts) + pad) for z in (z0, z0 + 2 * L, z0 + 0.12)])
        region = pts @ sh.Twb[:3, :3].T + sh.Twb[:3, 3]
        key = cam.name
        if key not in sh.cover_pose:
            sh.cover_pose[key] = covering_pose(T0, cam.K_out, region)[0]
        for _ in range(500):
            T = jitter_pose(sh.cover_pose[key], sh.rng, 0.04, 4.0)
            if covers(T, cam.K_out, region):
                break
        else:
            return "no camera pose in range sees the whole region"
        self.T_cam = T
        H = plane_homography(S.K_OUT, T0, cam.K_out, T, sh.calib["table"]["normal"], sh.calib["table"]["offset_m"])
        self.bg = cv2.warpPerspective(sh.scene["bg"], H, (S.OUT_W, S.OUT_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        K = cam.K_out
        u, v = np.meshgrid(np.arange(S.OUT_W, dtype=np.float32), np.arange(S.OUT_H, dtype=np.float32))
        self.rays = (np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) @ T[:3, :3].T).astype(np.float32)
        self._restart()
        return None

    def set_camera(self, cid):
        """Switch the deployment camera of this visitor; the scene restarts with the same cube layout."""
        if cid not in self.sh.camera_ids:
            return "unknown camera"
        if cid != self.camera_id:
            self.camera_id = cid
            if self.T_cam is not None:                        # keep "moved": a new pose that suits this camera's field of view
                return self.move_camera(True)
            self._restart()
        return None

    def set_place(self, cube, x, y, yaw=None):
        """Returns None or an error string. Only in idle."""
        if self.phase != "idle":
            return "place is only possible while idle"
        if cube not in CUBES:
            return "unknown cube"
        if VIRT and cube == "blue":
            return "the placement mark is fixed"
        x, y, yaw = self.sh.clamp_place(cube, x, y, self.place[cube]["yaw"] if yaw is None else yaw)
        other = self.place["blue" if cube == "yellow" else "yellow"]
        if not VIRT and self.sh.overlap((x, y), (other["x"], other["y"])):
            return "cubes would overlap"
        self.place[cube] = {"x": x, "y": y, "yaw": yaw}
        self.twin.set_cube(cube, upright(x, y, yaw, self.sh.zt + self.sh.L / 2 + 0.0005))
        return None

    def run(self):
        if self.phase == "paused":
            self.phase = "running"
            return
        if self.phase == "running":
            return
        self._restart()                                       # from idle or done: robot to the start, cubes as placed, settled
        self.ref = np.eye(4); self.ref[:3, 3] = self.blue()[:3, 3]      # privileged mode only; with perception the tracker sets it
        if PERCEPTION:
            from real2sim.perception import CubeTracker, rest_gate
            sh = self.sh
            box = [[min(sh.bounds[c][a][0] for c in CUBES) - 0.10, max(sh.bounds[c][a][1] for c in CUBES) + 0.10] for a in "xy"]
            gate = rest_gate(sh.calib["table"]["normal"], sh.calib["table"]["offset_m"], sh.L, sh.Tbw, box)
            from real2sim.perception import image_visibility
            self.tracker = CubeTracker(sh.L, gate=gate, visible=image_visibility(sh.scene["T_world_rgb"] if self.T_cam is None else self.T_cam, sh.kits[self.camera_id]["cam"].K_out if sh.kits else sh.cam.K_out, S.OUT_W, S.OUT_H),
                                       table=(sh.calib["table"]["normal"], sh.calib["table"]["offset_m"])); self.tracker.err = []
            if VIRT:
                self.tracker.fixed = {"blue": sh.Twb @ sh.anchor}
        self.phase = "running"

    def pause(self):
        if self.phase == "running":
            self.phase = "paused"

    def set_force(self, cube, target, point=None):
        if self.phase not in ("running", "paused"):
            return "force is only possible while running or paused"
        if cube not in CUBES or (VIRT and cube == "blue") or not isinstance(target, (list, tuple)) or len(target) != 3:
            return "bad force"
        tgt = np.array([clampf(target[i], FORCE_BOX[i, 0], FORCE_BOX[i, 1] + (self.sh.zt if i == 2 else 0.0)) for i in range(3)])
        if self.pull is None or self.pull[0] != cube:         # new grab: fix the grabbed point in the cube frame
            T = self.twin.cube(cube)
            local = np.zeros(3)
            if isinstance(point, (list, tuple)) and len(point) == 3:
                p = np.array([clampf(point[i], -2, 2, default=T[i, 3]) for i in range(3)])
                local = np.clip(T[:3, :3].T @ (p - T[:3, 3]), -self.sh.L / 2, self.sh.L / 2)
            self.pull = (cube, local, tgt)
        else:
            self.pull = (cube, self.pull[1], tgt)
        self.pull_t = time.monotonic()
        return None

    def release(self):
        self.pull = None

    # --- the 30 Hz tick
    def blue(self):
        """What the yellow cube is put on: the twin's blue cube, or the fixed virtual anchor under the mark."""
        return self.sh.anchor if VIRT else self.twin.cube("blue")

    def _stacked(self):
        Yb, Bb, L = self.twin.cube("yellow"), self.blue(), self.sh.L
        dxy = float(np.linalg.norm((Yb - Bb)[:2, 3])); dz = float(Yb[2, 3] - (self.sh.zt + (0.5 if VIRT else 1.5) * L))
        return bool(dxy < 0.6 * L and abs(dz) < 0.003 and self.twin.width > 0.9 * L), dxy, dz      # rollout_sim's criterion

    def _seen_stacked(self, truth):
        """"Are the cubes stacked?" for CONTROL decisions (the stall breaker). With perception on, this comes from
        the tracker's cube poses, never from the simulator: yellow within 0.6 edge of blue horizontally and about one
        edge above it. `truth` (the simulator's answer) is used only in the privileged mode."""
        if not PERCEPTION or self.tracker is None:
            return truth
        T = self.tracker.T
        if T["yellow"] is None or T["blue"] is None:
            return False
        d = self.sh.Tbw[:3, :3] @ (T["yellow"][:3, 3] - T["blue"][:3, 3])
        return bool(np.linalg.norm(d[:2]) < 0.6 * self.sh.L and 0.7 * self.sh.L < d[2] < 1.3 * self.sh.L)

    def _snapshot(self):
        tw = self.twin
        return {"q": tw.q, "width": tw.width, "Yb": tw.cube("yellow"), "Bb": self.blue(), "tcp": tw.hand_pose() @ self.sh.off,
                "closing": self.closing, "ref": self.ref.copy(), "tracker": self.tracker if PERCEPTION else None, "policy": self.policy_id, "camera": self.camera_id, "T_cam": self.T_cam, "bg": self.bg, "rays": self.rays, "active": AGG == "active" or (AGG == "stall" and self.k < self.active_until)}

    def tick(self):
        sh, tw = self.sh, self.twin
        if self.pull is not None and time.monotonic() - self.pull_t > FORCE_STALE_S:
            self.pull = None
        self.force = 0.0
        if self.phase == "running":
            # collect a finished plan / request the next one
            if self.pending is not None and self.pending.done():
                fut, self.pending = self.pending, None
                try:
                    plan, done_p, dt, _ = fut.result()
                    if plan is None:                         # perception has no cube pose yet: keep the current motion, look again in 0.5 s
                        self.blind, self.retry_t = self.blind + 1, self.t + 0.5
                    elif fut.epoch == self.epoch:
                        self.old_plan, self.old_k0, self.switch_k = self.plan, self.plan_k0, self.k
                        self.plan, self.plan_k0, self.done_p = plan, self.pending_k0, done_p
                        self.lat = 0.7 * self.lat + 0.3 * dt
                except Exception as ex:                      # a failed plan must not kill the loop
                    print(f"plan failed: {ex!r}", flush=True)
            lead = min(sh.exec_horizon - 1, int(np.ceil(self.lat * RATE)))
            if self.pending is None and self.t >= self.retry_t and (self.plan is None or self.k - self.plan_k0 >= sh.exec_horizon - lead):
                self.pending, self.pending_k0 = self.submit(self._snapshot()), self.k
                self.pending.epoch = self.epoch
            close = self.closing
            if self.plan is not None:
                a = self.plan[min(self.k - self.plan_k0, len(self.plan) - 1)]
                w = (self.k - self.switch_k + 1) / (BLEND_TICKS + 1)
                if self.old_plan is not None and w < 1.0:        # cross-fade across the seam between two chunks
                    b = self.old_plan[min(self.k - self.old_k0, len(self.old_plan) - 1)]
                    a = np.concatenate([(1 - w) * b[:9] + w * a[:9], a[9:]])     # pose blended (6-D rotation is re-orthonormalised below); grasp from the new plan
                Tt = np.eye(4)
                stats = sh.policies.get(self.policy_id, sh.policy).stats
                Tt[:3, 3] = a[:3] * stats[1] + stats[0]
                Tt[:3, :3] = rot6d_to_matrix(a[3:9])
                tgt = (self.tracker.ref if (PERCEPTION and self.tracker is not None and self.tracker.ref is not None) else self.ref) @ Tt
                self.raw_tgt = tgt.copy()                     # the plan's own target, before smoothing
                if self.prev_tgt is not None:                 # rollout_sim's smoothing: 0.5 EMA, 5 cm step limit
                    p = (1 - SMOOTH_ALPHA) * self.prev_tgt[:3, 3] + SMOOTH_ALPHA * tgt[:3, 3]
                    dstep = p - self.prev_tgt[:3, 3]
                    if np.linalg.norm(dstep) > 0.05:
                        p = self.prev_tgt[:3, 3] + dstep * 0.05 / np.linalg.norm(dstep)
                    Rm = Slerp([0, 1], Rot.from_matrix([self.prev_tgt[:3, :3], tgt[:3, :3]]))(SMOOTH_ALPHA).as_matrix()
                    tgt = np.eye(4); tgt[:3, :3], tgt[:3, 3] = Rm, p
                self.prev_tgt = tgt
                close = bool(a[9] > 0.5)
                q_new, _, _ = sh.ik_model.ik(tgt @ np.linalg.inv(sh.off), self.q_cmd, null=0.01, settle=0, iters=100)
                self.q_cmd = self.q_cmd + np.clip(q_new - self.q_cmd, -Q_RATE / RATE, Q_RATE / RATE)
                self.k += 1
            self.closing = close
            self.force = tw.step(self.q_cmd, bool(close), self.pull)
            self.t += 1.0 / RATE
            if PERCEPTION and self.tracker is not None:         # proprioception at the control rate (joint encoders, finger opening)
                self.tracker.note_tool(sh.Twb @ tw.hand_pose() @ sh.off, tw.width, bool(close))
            self.lift = max(self.lift, float(tw.cube("yellow")[2, 3] - (sh.zt + sh.L / 2)))
            ok, _, _ = self._stacked()
            self.ok_ticks = self.ok_ticks + 1 if ok else 0
            if AGG == "stall":                                # stall breaker (see STALL_* above)
                n = int(STALL_S * RATE)
                self.hand_hist = (self.hand_hist + [tw.hand_pose()[:3, 3].copy()])[-n:]
                if (len(self.hand_hist) == n and not close and not self._seen_stacked(ok) and self.k >= self.active_until
                        and max(np.linalg.norm(h - self.hand_hist[0]) for h in self.hand_hist) < 1e-3 * STALL_MM):
                    self.active_until, self.stall_breaks, self.hand_hist = self.k + int(STALL_HOLD_S * RATE), self.stall_breaks + 1, []
            lost = any(abs(tw.cube(c)[2, 3] - sh.zt) > 1.0 or np.linalg.norm(tw.cube(c)[:2, 3]) > 2.0 for c in (("yellow",) if VIRT else CUBES))
            # no time limit and no automatic stop: `result` only reports whether the cubes are stacked right now
            self.result = "stacked" if self.ok_ticks >= HOLD_TICKS else None
            if MAX_RUN_S is not None and self.t >= MAX_RUN_S or lost and MAX_RUN_S is not None:
                self.phase, self.result, self.pull = "done", ("stacked" if self.ok_ticks >= HOLD_TICKS else "missed"), None
        elif self.phase == "paused":                          # physics on, policy halted, robot holds its last command
            self.force = tw.step(self.q_cmd, bool(self.closing), self.pull)
        self._camera()
        return self.state()

    def _camera(self):
        """Keep the live camera view going in every phase (at most one frame in flight per session)."""
        if self.submit_cam is None:
            return
        if self.cam_pending is not None and self.cam_pending.done():
            fut, self.cam_pending = self.cam_pending, None
            try:
                self.cam_frame = fut.result()
            except Exception as ex:
                print(f"camera frame failed: {ex!r}", flush=True)
        now = time.monotonic()
        if self.cam_pending is None and now - self.cam_last >= 1.0 / CAM_HZ:
            tw = self.twin
            snap = {"q": np.array(tw.q, float), "width": float(tw.width), "Yb": np.array(tw.cube("yellow")), "Bb": np.array(self.blue()), "camera": self.camera_id, "T_cam": self.T_cam, "bg": self.bg}
            self.cam_pending, self.cam_last = self.submit_cam(snap), now

    def pop_frame(self):
        f, self.cam_frame = self.cam_frame, None
        return f

    def state(self):
        tw = self.twin
        out = {"type": "state", "t": round(self.t, 3), "q": np.round(tw.q, 4).tolist(), "width": round(tw.width, 4),
               "phase": self.phase, "grasp": int(self.closing), "result": self.result, "force": round(self.force, 2), "policy": self.policy_id,
               "unseen": bool(self.plan is None and self.blind > 0), "camera": self.camera_id, "tokens": "perception" if PERCEPTION else "simulator"}
        for c in CUBES:
            a = tw.cadr[c]
            qw = tw.data.qpos[a + 3:a + 7]
            out[c] = {"pos": np.round(tw.data.qpos[a:a + 3], 4).tolist(), "quat": np.round(qw[[1, 2, 3, 0]], 4).tolist()}   # quat x, y, z, w
        if VIRT:                                              # no blue cube: the page draws the mark from this
            out["blue"] = {"pos": [round(float(self.sh.anchor[0, 3]), 4), round(float(self.sh.anchor[1, 3]), 4), round(float(self.sh.zt), 4)], "quat": [0, 0, 0, 1], "virtual": True}
        out["task"] = self.sh.task
        sh = self.sh                                          # overlays for the page (what the system believes; not used by the policy)
        Tc = sh.Tbw @ (sh.scene["T_world_rgb"] if self.T_cam is None else self.T_cam)
        out["cam_T"], out["cam_moved"] = np.round(Tc[:3], 4).tolist(), self.T_cam is not None
        est = {}
        if PERCEPTION and self.tracker is not None:
            for c in (("yellow",) if VIRT else CUBES):
                T = self.tracker.T.get(c)
                if T is not None:
                    Tb = sh.Tbw @ T
                    est[c] = {"pos": np.round(Tb[:3, 3], 4).tolist(), "quat": np.round(Rot.from_matrix(Tb[:3, :3]).as_quat(), 4).tolist()}
        out["est"] = est
        path = []
        if self.plan is not None and self.phase == "running":
            ref = self.tracker.ref if (PERCEPTION and self.tracker is not None and self.tracker.ref is not None) else getattr(self, "ref", None)
            if ref is not None:
                stats = sh.policies.get(self.policy_id, sh.policy).stats
                i0 = min(self.k - self.plan_k0, len(self.plan) - 1)
                P_ = self.plan[i0:i0 + 30:3, :3] * stats[1] + stats[0]
                path = np.round(P_ @ ref[:3, :3].T + ref[:3, 3], 4).tolist()
        out["path"] = path
        return out

    def summary(self):
        ok, dxy, dz = self._stacked()
        return {"stacked_now": ok, "xy_offset_mm": 1e3 * dxy, "height_error_mm": 1e3 * dz, "yellow_max_lift_mm": 1e3 * self.lift, "seconds": self.t}
