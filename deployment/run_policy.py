#!/usr/bin/env python3
"""Run a policy on the Franka through the safety layer, stop-and-go.

Each cycle: read the robot -> ask the policy for its next joint targets -> safety_layer.vet_chunk() ->
run_segment() (franka_ctl plans the same segment with its own collision filter, then arm_node executes it
while the deadman is held) -> gripper command if the policy changed it -> repeat. The arm is at rest between
cycles, so a refused or shortened action simply leaves it where it is.

    # simulator, scripted targets that try to push the hand into the table (shows the guard working)
    python run_policy.py --source scripted:into_table

    # real server, read-only: vets what the policy WOULD do, never plans or moves
    <python with torch> run_policy.py --live --dry-run --source humanego --checkpoint <ckpt.pt> --camera mod:Class

    # real robot (operator at the E-stop, SPACE held = deadman)
    <python with torch> run_policy.py --live --execute --source humanego --checkpoint <ckpt.pt> --camera mod:Class

Sources
    scripted:<reach|into_table|fold|jump|nan>   test targets, no policy
    humanego                                    this repository deployment.core.Deployment (flow / act / dp).
                                                NOT RUN YET: needs the checkpoint, the stack_scene calibration files
                                                and a camera class (read() -> rgb 360x640, xyz in the world, valid).
"""
import argparse
import importlib
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))        # fixed now: the simulator link changes the working directory
from deployment.safety_layer import FRANKA_CTL, Limits, PolicySafetyLayer, column_obstacle, cube_guard  # noqa: E402
from deployment.robot_link import stream_path, AutoDeadman, KeyDeadman, LocalLink, TestDeadman, WsLink, run_segment, smooth_move  # noqa: E402


PLACE_GAP = 0.001         # m above stacking height where a carried cube's descent over the target cube stops


class ScriptedSource:
    """Joint-target chunks without a policy, including deliberately unsafe ones."""

    def __init__(self, kind, arm):
        self.kind, self.arm, self.n = kind, arm, 0

    def next_chunk(self, q, opening):
        self.n += 1
        T = self.arm.fk(q).copy()
        if self.kind == "reach":                         # small square in the air
            T[:3, 3] += 0.03 * np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]][self.n % 4])
        elif self.kind == "circle":                      # 50 steps toward a point circling in the air (stream tests)
            c0 = getattr(self, "_c0", None)
            if c0 is None:
                self._c0 = c0 = (T[:3, 3].copy(), time.time())
            w = 0.6 * (time.time() - c0[1])
            goal = c0[0] + 0.06 * np.array([np.cos(w) - 1.0, np.sin(w), 0.3 * np.sin(2 * w)])
            out, qq = [], np.array(q, float)
            for k_ in range(50):
                Tk = self.arm.fk(qq).copy()
                Tk[:3, 3] += 0.06 * (goal - Tk[:3, 3])
                qn, ok_ = self.arm.ik(Tk, qq)
                if not ok_:
                    break
                qq = qn
                out.append(qq)
            return np.stack(out), False
        elif self.kind == "into_table":                  # 6 cm down every cycle, for ever
            T[2, 3] -= 0.06
        elif self.kind == "fold":                        # curl the elbow and wrist toward the base
            return np.stack([q + k * np.array([0, 0.05, 0, -0.06, 0, -0.05, 0]) for k in range(1, 9)]), False
        elif self.kind == "jump":
            return np.stack([q + 0.5 * k for k in range(1, 9)]), False
        elif self.kind == "nan":
            return np.full((8, 7), np.nan), False
        q1, _ = self.arm.ik(T, q)
        return np.stack([q + s * (q1 - q) for s in np.linspace(0.125, 1, 8)]), False


class HumanEgoSource:
    """The stack policy (this repository). Perception, tokens, policy, IK are the repository's Deployment class;
    its 30 Hz joint targets for the next `horizon` ticks are handed over as one chunk."""

    def __init__(self, checkpoint, camera="deployment.ml2_policy_camera:ML2PolicyCamera", policy_type="flow", device="cuda", horizon=8, link=None,
                 samples=8, steps=10, fixed_noise=False, fast_view=True, start="mean"):
        self.start = start
        os.environ.setdefault("MUJOCO_GL", "egl")
        from deployment.core import Deployment
        if os.environ.get("ML2_STACK_BATCH", "stack").startswith("nut"):
            # nut assembly: the nut and the peg instead of two cubes (perception, tokens); same interface
            from deployment.nut import NutDeployment as Deployment
        mod, cls = camera.split(":")
        self.cam = getattr(importlib.import_module(mod), cls)()
        import atexit
        atexit.register(self.cam.close)                  # also on sys.exit paths: no stream process may outlive this run
        if link is not None:
            # Hard gate on the SAME camera connection (the headset serves one client per app launch): the camera <->
            # robot registration and the cube perception must pass, read-only, before a policy is even loaded.
            from deployment.check_calibration import run_checks
            if not run_checks(self.cam, link):
                self.cam.close()
                sys.exit("calibration check failed: the policy is not started")
        self.cam.read()                                  # first frame fixes the live -> recording world alignment
        self.dep = Deployment(checkpoint, device, self.cam.cam, policy_type, samples=samples, T_world_cam=self.cam.T_world_cam,
                              inference_steps=steps)
        self.dep.set_camera_pose(self.cam.T_world_cam)
        self.static_cam = getattr(self.cam, "name", "") == "d435"      # a fixed camera: its pose is set once
        self.horizon, self.looked = horizon, False
        self.timing = []
        if policy_type == "flow":
            # Measured on the live scene (measure_policy.py, 2026-11-26): plans from the SAME state differ by 14-22 mm
            # when every plan draws fresh noise (the jitter); with the same noise they are identical. 5 Euler steps give
            # the 10-step plan to 0.5 mm; 32 samples are 7 mm from the 64-sample mean (8 samples: 16 mm).
            import torch
            pol, raw = self.dep.policy, self.dep.policy.plan

            def plan(image, ict, active=False):
                if fixed_noise:
                    pol.gen.manual_seed(0)
                with torch.autocast("cuda", dtype=torch.float16, enabled=str(device).startswith("cuda")):
                    chunk, done = raw(image, ict, active=active)
                return np.asarray(chunk, np.float64), done
            pol.plan = plan
        if fast_view:
            self.dep.policy_view = self._fast_policy_view

    def _fast_policy_view(self, rgb, xyz, valid):
        """Deployment.policy_view at half resolution (the policy image is 320 x 180 anyway): the forward warp and the
        inpainting of the repository's reproject() cost 180-200 ms at 640 x 360."""
        import cv2
        from data_curation.stack import common as S
        from real2sim.cameras import reproject
        dep = self.dep
        if not getattr(dep, "moved", False):
            return dep.cam.rectify(rgb)
        K = S.K_OUT.copy(); K[:2] *= 0.5
        W, H = S.OUT_W, S.OUT_H
        S.OUT_W, S.OUT_H = W // 2, H // 2                 # reproject() sizes its output from these
        try:
            img, cov = reproject(rgb, xyz, valid, dep.T_world_cam, dep.table, dep.T_world_train, K_train=K, rays_world=dep.rays_world)
        finally:
            S.OUT_W, S.OUT_H = W, H
        dep.coverage.append(cov)
        return cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)

    def look(self, q, opening, tries=30):
        """Initial look from the CURRENT pose (before the arm goes to the start pose, where it can hide a cube)."""
        for _ in range(tries):
            rgb, xyz, valid = self.cam.read()
            if not self.static_cam:
                self.dep.set_camera_pose(self.cam.T_world_cam)
            if self.dep.look(rgb, xyz, valid, q, opening):
                self.looked = True
                return {k: np.round(T[:3, 3], 3).tolist() for k, T in self.dep.cubes().items()}
        return None

    @property
    def q_start(self):
        """Where a run begins. "mean": the average joint configuration of the demonstration starts shipped with the
        repository (task_stack.json "starts"; the training set's own start joint angles are not in the repo),
        so the first policy action does not have to jump from one particular demonstration's start."""
        batch = os.environ.get("ML2_STACK_BATCH", "stack")
        if self.start == "mean" and batch != "stack":
            import json
            from deployment.paths import task_file
            f = str(task_file(batch))
            qs = [v["q"] for v in (json.load(open(f)).get("starts") or {}).values() if "q" in v] if os.path.exists(f) else []
            if qs:
                return np.mean(qs, axis=0)
            self.start = "default"
        if self.start == "mean":
            import json
            from deployment.paths import task_file
            d = json.load(open(task_file("stack")))
            return np.mean([v["q"] for v in d["starts"].values()], axis=0)
        return self.dep.q_start

    def commit(self, n):
        """Tell the policy how many steps of the last chunk the arm REALLY executed (the safety layer may have cut it,
        or nothing moved). next_chunk() rolls the controller forward by the whole horizon; without this the target
        smoother, the step counter and the gripper flag run ahead of the arm, the next plan is blended from a point
        the arm never reached, and the policy believes the gripper closed although it did not."""
        snap = getattr(self, "_snap", None)
        if snap is None or n >= self.horizon:
            return
        d = self.dep
        d.k, d.t, d.prev_tgt, d.q_cmd, d.closing, d.hand_hist, d.active_until, d.stall_breaks, q0, op = snap
        d.hand_hist = list(d.hand_hist)
        for _ in range(max(0, int(n))):
            d.control(q0, op)
        self._snap = None

    def cubes(self):
        """Current cube poses in the robot base frame ({'yellow': T, 'blue': T}; None if unseen)."""
        return self.dep.cubes()

    def column_zones(self):
        """Safety zones for a fixed column in the scene (nut assembly: the peg), else []. See safety_layer.column_obstacle."""
        d = getattr(self, "dep", None)
        if d is None or not hasattr(d, "pegg"):
            return []
        P = d.Tbw @ d.tracker.T["peg"]
        return column_obstacle(P, d.tracker.zt, d.pegg.col, d.pegg.col_h, d.pegg.plate_t)

    def freeze_objects(self):
        """--ict-once: the object tokens (ICT) are computed from the cube poses as located NOW and never measured
        again. The hand token still follows the arm; a grasped cube follows the hand; a released one stays put."""
        trk = self.dep.tracker
        if not trk.frozen:
            trk.frozen = True
            for c in trk.trusted:
                trk.trusted[c] = trk.T[c] is not None
            print("ICT once: object poses fixed at " + str({k: np.round(T[:3, 3], 3).tolist() for k, T in self.dep.cubes().items() if T is not None}), flush=True)

    @property
    def edge(self):
        return self.dep.edge

    def next_chunk(self, q, opening):
        t0 = time.perf_counter()
        rgb, xyz, valid = self.cam.read()
        if not self.static_cam:
            self.dep.set_camera_pose(self.cam.T_world_cam)   # the headset may drift a little: follow its tracked pose
        if not self.looked:                              # both cubes must be seen before anything is planned
            self.looked = self.dep.look(rgb, xyz, valid, q, opening)
            if not self.looked:
                return None, False
        if getattr(self, "ict_once", False) and self.looked and not self.dep.tracker.frozen:
            self.freeze_objects()                        # (dry runs, or after a reset: fixed from the first full look)
        # Stop-and-go: the last segment may have been shortened by the safety layer, so the IK always restarts
        # from the MEASURED joints, never from where the policy believed the arm would be.
        self.dep.q_cmd = np.array(q, float)
        chunk, dt = self.dep.plan(rgb, xyz, valid, q, opening)
        self.dep.accept((chunk, dt), self.dep.request())
        if chunk is None:
            return None, self.dep.closing
        d = self.dep                                     # state BEFORE the chunk is rolled out, for commit()
        self._snap = (d.k, d.t, None if d.prev_tgt is None else d.prev_tgt.copy(), None if d.q_cmd is None else d.q_cmd.copy(),
                      d.closing, list(d.hand_hist), d.active_until, d.stall_breaks, np.array(q, float), float(opening))
        Q, closes = [], []
        for _ in range(self.horizon):
            qs, close = self.dep.control(q, opening)
            Q.append(qs)
            closes.append(bool(close))
        self.timing.append({"total_ms": 1e3 * (time.perf_counter() - t0), "plan_ms": 1e3 * dt})
        return np.array(Q), np.array(closes)                 # the gripper command of EVERY step: a cut path uses its own last one


def sim_link(table_z=None):
    """In-process franka_ctl simulator (fake Desk + fake arm_node + fake hand). No hardware.
    table_z overrides the table height of the SIMULATED robot only (the real config is never changed)."""
    import tempfile
    from pathlib import Path
    os.chdir(FRANKA_CTL)
    import yaml
    import server.robot as R
    from server.gripper import FakeHand
    from server.robot import Robot
    from server.sim import FakeArmNode, FakeDesk
    R.BACKUPS = Path(tempfile.mkdtemp())
    cfg = yaml.safe_load(open("config/robots.yaml"))
    fake = FakeArmNode(36555, 36556)
    rc = dict(cfg["robots"]["ada"], arm_node={"host": "127.0.0.1", "cmd_port": 36555, "state_port": 36556})
    if table_z is not None:
        rc["table_z"] = float(table_z)
    r = Robot("ada", rc, dict(cfg["motion"], enabled=True), "u", "p", FakeDesk(fake), None, FakeHand())
    r.desk.take_control(); r.desk.unlock(); r.desk.activate_fci()
    time.sleep(1.0)
    return LocalLink(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="scripted:reach")
    ap.add_argument("--checkpoint")
    ap.add_argument("--camera", default="d435", help="d435 | ml2, or module:Class with .cam and .read() -> rgb, xyz, valid")
    ap.add_argument("--policy-type", default="flow", choices=("flow", "act", "dp"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--live", action="store_true", help="the running franka_ctl server (default: the in-process simulator)")
    ap.add_argument("--execute", action="store_true", help="with --live: actually move the robot (deadman = SPACE held)")
    ap.add_argument("--dry-run", action="store_true", help="vet and print only; nothing is planned on the server or moved")
    ap.add_argument("--robot", default="ada")
    ap.add_argument("--speed", type=float, default=0.5, help="fraction of the FR3 limits (franka_ctl motion.speed_max caps it)")
    ap.add_argument("--approach-rate", type=float, default=0.35, help="rad/s of the fastest joint on the move to the start pose")
    ap.add_argument("--stream", action="store_true", help="CONTINUOUS motion: each new chunk is spliced into the running trajectory (no stop between chunks)")
    ap.add_argument("--no-place-assist", dest="place_assist", action="store_false",
                    help="do not centre the carried cube over the blue cube before the gripper opens (see gripper_step)")
    ap.add_argument("--ict-once", action="store_true",
                    help="compute the object ICT tokens ONCE: go to the home pose first (full view of the cubes), locate them there, "
                         "and keep those poses for the whole run instead of tracking the cubes at every plan")
    ap.add_argument("--exec-seconds", type=float, default=1.5,
                    help="--stream: how long the arm follows ONE predicted chunk before the next plan is spliced in "
                         "(a chunk is 50 steps = 2.5 s at the default speed). 0 = replan as fast as possible "
                         "(the behaviour until 2026-11-28: a new prediction every ~0.3 s)")
    ap.add_argument("--stream-scale", type=float, default=1.5, help="--stream: policy time is stretched by this (1 = demonstration speed). "
                    "It must leave more chunk than one policy cycle takes, or the arm brakes between chunks")
    ap.add_argument("--proven", action="store_true", help="exactly the settings of the two successful stacks (runs 8 and 9); overrides the tuning flags")
    ap.add_argument("--horizon", type=int, default=50, help="policy steps (30 Hz) executed per plan, as ONE smooth trajectory (the policy predicts 50)")
    ap.add_argument("--no-auto-recover", dest="auto_recover", action="store_false", help="stop at the first robot fault instead of clearing it")
    ap.add_argument("--max-recoveries", type=int, default=5, help="faults cleared automatically per run before it stops")
    # Off since 2026-11-28: the arm runs with soft gains, so touching a cube is acceptable, and the
    # guard kept the pick-and-place policy hovering above the cube for ever. --cube-guard switches it back on.
    ap.add_argument("--cube-guard", dest="cube_guard", action="store_true", help="keep the open hand from descending onto a cube it does not straddle")
    ap.add_argument("--no-cube-guard", dest="cube_guard", action="store_false", help="(the default) allow it")
    ap.set_defaults(cube_guard=False)
    ap.add_argument("--finger-gap-mm", type=float, default=2.0,
                    help="cube guard: room each open finger must keep beside the cube before the hand may come down on it. "
                         "Was 7 until 2026-11-28: the pick-and-place policy approaches 20-25 deg off the cube's faces and "
                         "~10 mm off centre, which leaves 2-6 mm, so every descent was refused and the hand hovered for ever.")
    ap.add_argument("--min-steps", type=int, default=8, help="a cut path shorter than this many policy steps is not executed (no hop-pause-hop)")
    ap.add_argument("--no-path", dest="path", action="store_false", help="old behaviour: a straight joint segment per plan")
    ap.add_argument("--time-scale", type=float, default=1.0, help="1.0 = each path takes its demonstration time (steps / 30 s); 0.5 = half speed")
    ap.add_argument("--samples", type=int, default=8, help="flow samples averaged per plan (8: the simulated deployment's and the two successful runs' value)")
    ap.add_argument("--inference-steps", type=int, default=10, help="Euler steps of the flow per plan")
    ap.add_argument("--fixed-noise", action="store_true", help="the same flow noise every plan (deterministic; 2026-11-26: with 32 samples the run oscillated)")
    ap.add_argument("--cycles", type=int, default=0, help="policy cycles to run; 0 = until stopped (ESC, ~/STOP_POLICY, a robot error)")
    ap.add_argument("--autonomous", action="store_true", help="with --live --execute: no SPACE key; stop with ESC, ~/STOP_POLICY or the E-stop")
    ap.add_argument("--operator-at-estop", action="store_true", help="required with --autonomous: an operator is at the E-stop")
    ap.add_argument("--start", choices=("mean", "default"), default="mean", help="start pose: mean of the demonstration starts, or the repo's single default (stack_030)")
    ap.add_argument("--goto-start", action="store_true", help="look at the cubes, then move to the trained start pose before the policy runs")
    ap.add_argument("--cycles-after-release", type=int, default=0, help="policy cycles (the retreat) executed after the cube is released, then the run ends")
    ap.add_argument("--max-refusals", type=int, default=0, help="consecutive refused actions before the run ends; 0 = never (the policy keeps running)")
    a = ap.parse_args()
    if a.proven:
        # The configuration of the two successful stacks (runs 8 and 9, 2026-11-26 ~17:15), restored exactly: a straight
        # 16-step joint segment per plan at 15 % speed, default start pose, 8 samples / 10 flow steps / fresh noise,
        # no cube guard, no stub skipping, no policy-state resync, the gripper command of the chunk's last step, no
        # automatic fault clearing, and the approach in short stop-and-go segments. Compliance is off with it (the
        # server only softens "path" moves).
        given = {x.split("=")[0] for x in sys.argv[1:] if x.startswith("--")}
        for flag, name, val in (("--horizon", "horizon", 16), ("--speed", "speed", 0.15), ("--samples", "samples", 8),
                                ("--inference-steps", "inference_steps", 10), ("--fixed-noise", "fixed_noise", False),
                                ("--cube-guard", "cube_guard", False)):
            if flag not in given:
                setattr(a, name, val)
            else:
                print(f"proven settings, but {flag} = {getattr(a, name)} (given)", flush=True)
        a.path, a.min_steps, a.auto_recover, a.cycles_after_release = False, 0, False, 0
    if a.live and not (a.execute or a.dry_run):
        ap.error("--live needs --dry-run or --execute")
    if a.autonomous and not (a.live and a.execute and a.operator_at_estop):
        ap.error("--autonomous needs --live --execute --operator-at-estop")
    if a.live and a.execute and a.autonomous:
        print("REAL ROBOT, AUTONOMOUS: no hold-to-run key. Stop: hold ESC, `touch ~/STOP_POLICY`, or the E-stop.", flush=True)
    elif a.live and a.execute:
        print("REAL ROBOT. Requirements: you are at the E-stop, the cell is clear, the franka_ctl GUI shows the arm ready.\n"
              "Motion happens only while SPACE is held on this machine's keyboard; releasing it stops the arm.")
        if input("Type RUN to continue: ").strip() != "RUN":
            sys.exit("cancelled")

    # tool-point box: the demonstrated region with margin; y stops 15 cm short of the headset cradle (y = -0.60)
    layer = PolicySafetyLayer.from_franka_ctl(a.robot, Limits(workspace=((0.15, 0.75), (-0.45, 0.35), (0.0, 0.70)),
                                                              **({"path_dev_rad": 0.06} if a.proven else {})))
    link = WsLink(a.robot, name="policy", claim=False) if a.live else sim_link()
    link.stiff = bool(a.proven)                          # the proven runs were made with the robot's stiff controller
    if a.live and a.execute:
        link._call("claim", force=True)                  # take pilot from the GUI; the server stops any running motion first
    deadman = (AutoDeadman() if a.autonomous else KeyDeadman()) if (a.live and a.execute) else TestDeadman(True)
    if a.source.startswith("scripted:"):
        src = ScriptedSource(a.source.split(":", 1)[1], layer.arm)
    else:
        camcls = {"d435": "deployment.d435_policy_camera:D435PolicyCamera", "ml2": "deployment.ml2_policy_camera:ML2PolicyCamera"}.get(a.camera, a.camera)
        src = HumanEgoSource(a.checkpoint, camcls, a.policy_type, a.device,
                             horizon=a.horizon, link=link if a.live else None,
                             samples=a.samples, steps=a.inference_steps, fixed_noise=a.fixed_noise, start=a.start)
    moving = not a.dry_run
    if moving:
        # Straight segments (the approach to the start pose) are time-scaled by this setting alone: above 25 % a 0.35 rad
        # segment is squeezed into 0.5 s and Ada's controller faults (seen twice on 2026-11-26). 25 % is proven on Ada.
        link.set_speed(min(a.speed, 0.25))
    refused, recoveries = 0, 0
    cyclog = None
    if moving or a.dry_run:                              # one JSON line per policy cycle: joints, tool, targets, what was kept
        import json
        os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
        cyclog_path = os.path.join(HERE, "logs", time.strftime("run_%Y%m%d_%H%M%S.jsonl"))
        cyclog = open(cyclog_path, "w")
        print(f"per-cycle log: {cyclog_path}", flush=True)

    G = {"closing": False, "grasp_ref": None, "grasp_off": None, "released_at": None}
    stream_layer = None
    if a.stream:
        import dataclasses, threading
        # Mid-motion the next chunk starts a little off the arm (plan-to-plan spread, tracking lag): the join is
        # blended out by the server, so the start tolerance is wider here; every other limit is unchanged.
        stream_layer = PolicySafetyLayer.from_franka_ctl(a.robot, dataclasses.replace(layer.lim, start_tol_rad=0.10))
        HB = {"on": True}

        def _heartbeat():                                 # the server stops the arm when these stop coming
            while HB["on"]:
                try:
                    if deadman.held():
                        link.hold()
                except Exception:
                    pass
                time.sleep(0.05)
        threading.Thread(target=_heartbeat, daemon=True).start()
        print(f"STREAM mode: continuous motion, policy time x{a.stream_scale}", flush=True)

    def gripper_step(close, c):
        """Send the policy's gripper command when it changes (also on cycles where the arm does not move), then read
        the finger opening: only a cube actually held switches on the carrying and placement floors."""
        if close == G["closing"] or not deadman.held():
            return
        if not close and a.place_assist and G["grasp_off"] is not None and hasattr(src, "cubes"):
            # PLACEMENT ASSIST (deployment-side, not the policy; --no-place-assist switches it off). The policy lets go
            # with the carried cube 15-17 mm off the blue cube's centre (four real trials, 2026-11-28): half of them
            # fell off. Just before the gripper opens over the blue cube, the hand is shifted sideways by that offset,
            # at the height it is at, so the cube is released centred. Only for offsets of 3-35 mm at stacking height.
            try:
                cb_ = src.cubes()
                Y_, B_ = cb_.get("yellow"), cb_.get("blue")
                qn_ = np.array(link.state()["q"], float)
                # Where the carried cube is NOW: it rides in the hand, so its pose is the hand's present pose times the
                # grasp offset the tracker stored. (The tracker's own cube pose is from the last policy tick, before the
                # chunk that just ran: using it shifted the hand a second time and overshot, trial of 22:33.)
                rel_ = getattr(src.dep.tracker, "rel", {}).get("yellow") if hasattr(src, "dep") else None
                if rel_ is not None:
                    Y_ = src.dep.Tbw @ (src.dep.tool(qn_) @ rel_)
                if Y_ is not None and B_ is not None:
                    d_ = (B_[:3, 3] - Y_[:3, 3])[:2]
                    dist_ = float(np.linalg.norm(d_))
                    if 0.003 < dist_ < 0.035 and abs(float(Y_[2, 3] - B_[2, 3]) - src.edge) < 0.02:
                        Tg_ = layer.arm.fk(qn_).copy()
                        Tg_[:2, 3] += d_
                        q2_, ok_ = layer.arm.ik(Tg_, qn_, q_rest=qn_, iters=80, margin=0.1)
                        v_ = layer.vet(qn_, q2_, carrying=True) if ok_ and float(np.max(np.abs(q2_ - qn_))) < 0.2 else None
                        if v_ is not None and v_.ok and v_.fraction > 0.99:
                            r_ = run_segment(link, deadman, v_.path)
                            print(f"      placement assist: hand shifted {1e3 * dist_:.0f} mm to centre the cube over the blue one "
                                  f"({'done' if r_['done'] else r_['why']})", flush=True)
                        else:
                            print(f"      placement assist: {1e3 * dist_:.0f} mm off centre, but the shift is not allowed here; releasing as is", flush=True)
            except Exception as e_:  # noqa: BLE001 - an assist must never stop the run
                print(f"      placement assist skipped: {e_}", flush=True)
        print(f"      gripper: {link.gripper('close' if close else 'open')}", flush=True)
        t = time.time()                                  # the busy flag and the width lag the command: wait at least 1 s
        while time.time() - t < 1.0 or ((link.state().get("gripper") or {}).get("busy") and time.time() - t < 6):
            time.sleep(0.05)
        if G["closing"] and not close:
            G["released_at"] = c
        G["closing"] = close
        gw = float(((link.state().get("gripper") or {}).get("width")) or 0.0)
        holding = bool(close and gw > 0.6 * getattr(src, "edge", 0.04))
        if close:
            print(f"      fingers stopped at {1e3 * gw:.0f} mm: {'holding a cube' if holding else 'closed on NOTHING'}", flush=True)
        G["grasp_off"] = (G["grasp_ref"][0] - G["grasp_ref"][1]) if (holding and G["grasp_ref"] is not None) else None
        if G["grasp_off"] is not None:
            print(f"      grasp: tool {1e3 * G['grasp_ref'][0]:.0f} mm, cube centre {1e3 * G['grasp_ref'][1]:.0f} mm -> placement floor offset {1e3 * G['grasp_off']:.0f} mm", flush=True)
    if moving and a.live:                                # the policy was trained starting with the gripper fully open
        g = link.state().get("gripper") or {}
        if g and float(g.get("width") or 0.0) < 0.070:
            print(f"gripper is at {1e3 * float(g.get('width') or 0):.0f} mm: opening it fully first -> {link.gripper('open')}", flush=True)
            t = time.time()
            while time.time() - t < 8 and ((link.state().get("gripper") or {}).get("busy") or time.time() - t < 1):
                time.sleep(0.1)
    if hasattr(src, "dep"):
        src.ict_once = bool(a.ict_once)
    if a.goto_start and moving and hasattr(src, "look"):
        st = link.state()
        q0 = np.array(st["q"], float)
        if a.ict_once:
            # Locate the objects ONCE, from the home pose: there the arm is up and back, out of the camera's view of
            # the table, so both cubes are seen whole. Their poses (the object ICT tokens) are then kept for the run.
            HOME_LOOK = np.array([0.0, -0.7853981634, 0.0, -2.3561944902, 0.0, 1.5707963268, 0.7853981634])
            if np.max(np.abs(q0 - HOME_LOOK)) > 0.02:
                mv0 = PolicySafetyLayer.from_franka_ctl(a.robot, Limits(workspace=layer.lim.workspace, path_tcp_travel_m=0.9))
                link.set_speed(0.5)
                smh = smooth_move(link, mv0, deadman, HOME_LOOK, rate=a.approach_rate)
                if not smh["done"]:
                    link.stop("move to home interrupted"); link.close()
                    sys.exit(f"ICT once: stopped on the way to the home pose: {smh['why']}")
                print(f"ICT once: at the home pose after {smh['paths']} smooth move(s)", flush=True)
                time.sleep(0.5)
                st = link.state()
                q0 = np.array(st["q"], float)
        seen = src.look(q0, float(((st.get("gripper") or {}).get("width")) or 0.08))
        if seen is None:
            link.close()
            sys.exit("the camera does not see both cubes from the current pose: not starting")
        if a.ict_once:
            for _ in range(12):                              # a few more frames from here: the pose estimate settles
                seen = src.look(q0, float(((st.get("gripper") or {}).get("width")) or 0.08), tries=3) or seen
            src.freeze_objects()
        print(f"cubes seen (base frame, m): {seen}", flush=True)

        def route_clearance(q_from, q_to):
            """Smallest distance (m) between the arm + hand capsules and the cubes (as 28 mm spheres: conservative)
            along the vetted route q_from -> q_to; None if the route is blocked."""
            qq, best = np.array(q_from, float), 9.0
            for _ in range(40):
                if np.max(np.abs(qq - q_to)) < 0.005:
                    return best
                vv = layer.vet(qq, q_to, zones=src.column_zones() if hasattr(src, "column_zones") else None)
                if not vv.ok:
                    return None
                for s_ in np.linspace(0, 1, 30):
                    qi = qq + s_ * (vv.path.q_goal - qq)
                    Pa, Pb = layer.filter._world(qi)[:2]
                    for c_ in seen.values():
                        c_ = np.array([c_[0], c_[1], layer.table_z + 0.0125])
                        ab = Pb - Pa
                        t_ = np.clip(np.einsum("ij,ij->i", c_ - Pa, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0, 1)
                        best = min(best, float((np.linalg.norm(c_ - (Pa + t_[:, None] * ab), axis=1) - layer.filter._r).min()) - 0.028)
                qq = vv.path.q_goal
            return None
        HOME_Q = np.array([0.0, -0.7853981634, 0.0, -2.3561944902, 0.0, 1.5707963268, 0.7853981634])
        via_home = False
        while True:
            q_goal_start = np.array(src.q_start, float)
            clr = route_clearance(q0, q_goal_start)
            print(f"start pose '{src.start}': route clearance to the cubes {'blocked' if clr is None else f'{1e3 * clr:.0f} mm'}", flush=True)
            if (clr is None or clr < 0.018) and src.start != "default":
                src.start = "default"
                q_goal_start = np.array(src.q_start, float)
                clr = route_clearance(q0, q_goal_start)
                print(f"  -> too close to a cube; using the default start pose instead: clearance {'blocked' if clr is None else f'{1e3 * clr:.0f} mm'}", flush=True)
            if clr is None or clr < 0.018:
                c1, c2 = route_clearance(q0, HOME_Q), route_clearance(HOME_Q, q_goal_start)
                print(f"  -> via the home pose: clearance {'blocked' if c1 is None or c2 is None else f'{1e3 * min(c1, c2):.0f} mm'}", flush=True)
                if c1 is not None and c2 is not None and min(c1, c2) >= 0.018:
                    via_home, clr = True, min(c1, c2)
            if clr is not None and clr >= 0.018:
                break
            print("WAITING: no clear route to a start pose. Move the cubes away from the hand's start position, or press Home first "
                  "(x 0.35-0.39, y -0.21 to -0.25); looking again in 3 s", flush=True)
            if not deadman.held():
                link.close()
                sys.exit("stopped while waiting for the cubes to be moved")
            time.sleep(3.0)
            st = link.state()
            q0 = np.array(st["q"], float)
            if hasattr(getattr(src, "dep", None), "reset"):
                src.dep.reset()
            seen = src.look(q0, float(((st.get("gripper") or {}).get("width")) or 0.08)) or seen
            print(f"cubes seen (base frame, m): {seen}", flush=True)
        # To the start pose as long interpolated trajectories (steady, one acceleration and deceleration each).
        mover = PolicySafetyLayer.from_franka_ctl(a.robot, Limits(workspace=layer.lim.workspace, path_tcp_travel_m=0.9))
        link.set_speed(0.5)
        if via_home:
            smh = smooth_move(link, mover, deadman, HOME_Q, rate=a.approach_rate)
            if not smh["done"]:
                link.stop("move to home interrupted"); link.close()
                sys.exit(f"stopped on the way to the home pose: {smh['why']}")
            print(f"at the home pose after {smh['paths']} smooth move(s)", flush=True)
        if False:                                        # 2026-12-08: the proven preset's stop-and-go approach (short vetted
            link.set_speed(0.15)                         # segments at 15 %) is replaced by the smooth move below for every preset
            sm = {"done": False, "why": "start pose not reached", "paths": 0}
            for _ in range(40):
                qn = np.array(link.state()["q"], float)
                if np.max(np.abs(qn - q_goal_start)) < 0.005:
                    sm = {"done": True, "why": "finished", "paths": sm["paths"]}
                    break
                vs = layer.vet(qn, q_goal_start)
                if not vs.ok:
                    sm["why"] = "blocked by the safety layer: " + "; ".join(vs.reasons)
                    break
                rs = run_segment(link, deadman, vs.path)
                sm["paths"] += 1
                if rs["why"] != "finished":
                    sm["why"] = rs["why"]
                    break
        else:
            sm = smooth_move(link, mover, deadman, q_goal_start, rate=a.approach_rate)
        if not sm["done"]:
            link.stop("start move interrupted"); link.close()
            sys.exit(f"stopped on the way to the start pose: {sm['why']}")
        print(f"at the start pose ({src.start}) after {sm['paths']} smooth move(s)", flush=True)
    if moving:
        # Policy paths take their demonstration time (steps / 30 s); this setting only lets the server slow an
        # unusually long one. 50 % bounds their acceleration to half the FR3 limit.
        link.set_speed(min(a.speed, 0.5 if a.path else 0.25))
        if a.proven:
            print(f"PROVEN preset: 16-step straight segments at 15 %, 8 samples, start '{src.start}', no cube guard, no compliance", flush=True)
    try:
        import itertools
        for c in (range(a.cycles) if a.cycles > 0 else itertools.count()):
            if a.cycles_after_release > 0 and G["released_at"] is not None and c - G["released_at"] > a.cycles_after_release:
                print(f"done: the cube was released at cycle {G['released_at']}; ending the run after the retreat", flush=True)
                break
            st = link.state()
            q = np.array(st["q"], float)
            opening = float(((st.get("gripper") or {}).get("width")) or 0.08)
            t0 = time.perf_counter()
            Q, close = src.next_chunk(q, opening)
            t1 = time.perf_counter()
            if Q is None:
                print(f"[{c}] policy has no action (cubes not seen)", flush=True)
                time.sleep(0.3)
                continue
            zones = None
            if hasattr(src, "cubes"):
                cb = src.cubes()
                tool_z = float(layer.arm.fk(q)[2, 3])
                if not G["closing"] and cb.get("yellow") is not None:
                    G["grasp_ref"] = (tool_z, float(cb["yellow"][2, 3]))     # tool height and perceived cube height, latest before a grasp
                if G["closing"] and cb.get("blue") is not None and G["grasp_off"] is not None:
                    # Placement floor: over the blue cube the tool stops PLACE_GAP above stacking height
                    # (blue centre + one edge + the tool's height over the yellow cube's centre at the grasp).
                    zmin = float(cb["blue"][2, 3]) + src.edge + G["grasp_off"] + PLACE_GAP
                    zones = [(float(cb["blue"][0, 3]), float(cb["blue"][1, 3]), 0.055, zmin, "placement height over the blue cube")]
                    # The floor used to CUT the path where it dipped below stacking height - and with it the rest of
                    # the sideways approach: both real trials of 2026-11-28 released the cube 15-19 mm short of the
                    # blue cube's centre, and it fell off. Now those waypoints are LIFTED to the floor instead: the
                    # policy's x, y and orientation are kept, only the height is held at stacking height.
                    lifted = 0
                    Q = np.array(Q, float)
                    for i_, q_ in enumerate(Q):
                        T_ = layer.arm.fk(q_)
                        if (T_[0, 3] - zones[0][0]) ** 2 + (T_[1, 3] - zones[0][1]) ** 2 < 0.055 ** 2 and T_[2, 3] < zmin + 0.0005:
                            Tg_ = T_.copy()
                            Tg_[2, 3] = zmin + 0.001
                            q2_, ok_ = layer.arm.ik(Tg_, q_, q_rest=q_, iters=60, margin=0.1)
                            if ok_ and float(np.max(np.abs(q2_ - q_))) < 0.15:
                                Q[i_], lifted = q2_, lifted + 1
                    if lifted:
                        print(f"      placement: {lifted} of {len(Q)} steps lifted to stacking height ({1e3 * zmin:.0f} mm)", flush=True)
            if hasattr(src, "cubes") and a.cube_guard:
                cb = src.cubes()
                zones = list(zones or [])
                if cb.get("blue") is not None and G["grasp_off"] is None:        # never come down on the cube that is stacked ON
                    zones.append(cube_guard("blue", cb["blue"], src.edge, graspable=False))
                if cb.get("yellow") is not None and not G["closing"]:            # open hand: only a straddling approach may go down
                    zones.append(cube_guard("yellow", cb["yellow"], src.edge, finger_gap=a.finger_gap_mm / 1e3))
            if hasattr(src, "column_zones"):
                cz_ = src.column_zones()
                if cz_:
                    zones = list(zones or []) + cz_
            # THE GRIPPER CHANGES INSIDE A CHUNK. A predicted chunk can hold "go down, close, lift". Executed as one
            # trajectory, the fingers were only told to close when the whole chunk was over - with the hand already
            # lifted again: "closed on NOTHING", every time (2026-11-28). So a chunk is now cut at the step where the
            # gripper command changes: the arm stops THERE, the gripper acts, and the policy plans on from that state.
            cl_all = np.broadcast_to(np.atleast_1d(close), (len(Q),)) if np.size(close) != len(Q) else np.atleast_1d(close)
            flip = None if a.proven else next((i for i, x in enumerate(cl_all) if bool(x) != bool(G["closing"])), None)
            if a.stream:
                # ---- CONTINUOUS MODE. The arm is (usually) moving. The chunk was predicted from the observation at
                # t0; by now `age` has passed, so its first j steps are behind the arm. The rest is vetted from where
                # the arm is NOW and spliced into the running trajectory; a refused or late chunk changes nothing -
                # the trajectory already running was vetted and ends at rest by itself.
                closes = np.broadcast_to(np.atleast_1d(close), (len(Q),)) if np.size(close) != len(Q) else np.atleast_1d(close)
                dt_eff = a.stream_scale / 30.0
                st2 = link.state()
                errs = st2.get("errors") or []
                if errs or str(st2.get("node")) == "FAULT":
                    recoveries += 1
                    if not a.auto_recover or recoveries > a.max_recoveries or not deadman.held():
                        print(f"stopping: robot fault {errs or st2.get('node')} (recoveries used: {recoveries - 1})", flush=True)
                        break
                    print(f"      FAULT ({errs or st2.get('node')}): clearing it, recovery {recoveries} of {a.max_recoveries}", flush=True)
                    try:
                        link.recover()
                    except Exception as e:
                        print(f"      recover failed: {e}", flush=True)
                    time.sleep(1.5)
                    continue
                q_now = np.array(st2["q"], float)
                is_moving = bool(st2.get("moving"))
                at_rest = not is_moving and str(st2.get("node")) not in ("ARMED", "RUNNING")   # (a move that is only just starting is not "at rest")
                age = time.perf_counter() - t0
                j = int(min(max(0, round(age / dt_eff)), max(0, len(Q) - 14))) if is_moving else 0
                if flip is not None and flip - j < 3 and at_rest:
                    # at (within 2 steps of) the pose where the gripper changes, and at rest: act now, then plan again
                    print(f"[{c}] policy {1e3 * (t1 - t0):.0f} ms: gripper {'closes' if cl_all[flip] else 'opens'} here", flush=True)
                    if moving:
                        gripper_step(bool(cl_all[flip]), c)
                    if hasattr(src, "commit"):
                        src.commit(int(min(len(Q), flip + 1)))
                    continue
                Qv = Q[j:] if flip is None or flip < j else Q[j:flip + 1]
                v = stream_layer.vet_path(q_now, Qv, carrying=G["grasp_off"] is not None, zones=zones)
                t2 = time.perf_counter()
                n_ok = (v.path.n_steps or 0) if (v.ok and v.path is not None) else 0
                to_flip = flip is not None and flip >= j and n_ok >= len(Qv)      # this path ends where the gripper changes
                # ... or as near to it as the table allows: the policy aims a little lower than the fingertips may go.
                # Then the grasp happens at the lowest allowed point instead of never (the hand used to hover there).
                # Only when the cut is CLOSE to the grasp point (6 steps): a path cut far from it is just a path.
                near_grasp = (flip is not None and flip >= j and bool(cl_all[flip]) and any("table" in r_ for r_ in v.reasons)
                              and (flip - j + 1) - n_ok <= 6)
                if near_grasp and v.ok and 0 < n_ok < len(Qv):
                    to_flip = True
                msg, sent = "", None
                if not deadman.held():
                    link.stop("stop requested")
                    print("STOP requested (ESC / ~/STOP_POLICY): ending the run", flush=True)
                    break
                if moving and v.ok and n_ok >= (3 if to_flip else max(a.min_steps, 12)):
                    try:
                        sent = stream_path(link, deadman, v.path, max(0.0, (time.perf_counter() - t0) - j * dt_eff) if is_moving else 0.0, a.stream_scale)
                        msg = (("handover %d" % sent["handovers"]) + ("" if sent.get("before_brake") else " (arm had begun braking)")) if sent.get("spliced") else "started"
                        msg += f", {sent['T']:.2f} s, joins within {1e3 * sent['blend_rad']:.0f} mrad"
                    except Exception as e:
                        msg = f"not sent: {e}"
                        mm = re.search(r"time_scale x([0-9.]+)", str(e))
                        if mm:
                            a.stream_scale = min(6.0, a.stream_scale * min(1.5, float(mm.group(1)) * 1.05))
                            msg += f" -> stream scale now {a.stream_scale:.2f}"
                elif moving:
                    msg = "not sent: " + ("; ".join(v.reasons) if not v.ok else f"only {n_ok} steps allowed")
                    if not v.ok:
                        msg = "not sent: " + "; ".join(v.reasons)
                print(f"[{c}] policy {1e3 * (t1 - t0):.0f} ms, safety {1e3 * (t2 - t1):.0f} ms, skipped {j}: {v if not sent else ''} {msg}", flush=True)
                # (2026-11-28, first version: this fired whenever a chunk was not sent, for any reason, and the gripper
                # closed in mid-air. Now: only at rest, only when fewer than 3 steps can still be moved, only near the grasp.)
                if (moving and not sent and at_rest and flip is not None and flip >= j and n_ok < 3
                        and ((to_flip and flip - j < 6) or near_grasp)):
                    # nothing (more) can be moved toward the gripper change from here: the gripper acts where the hand is
                    print(f"      gripper {'closes' if cl_all[flip] else 'opens'} here (the rest of the way is not allowed)", flush=True)
                    gripper_step(bool(cl_all[flip]), c)
                    if hasattr(src, "commit"):
                        src.commit(int(min(len(Q), flip + 1)))
                    continue
                cyc = time.perf_counter() - t0
                if sent and a.exec_seconds > 0:
                    # Let the arm EXECUTE this chunk before the next plan replaces it. Planning again at once (every
                    # ~0.3 s) used only the first ~7 of 50 predicted steps of each chunk; successive chunks differ a
                    # little (the flow starts from fresh noise), so the hand kept changing its mind and oscillated.
                    # The next plan is timed to arrive after `exec_seconds` of this chunk, always before the chunk ends.
                    hold_s = max(0.0, min(a.exec_seconds, (n_ok - 8) * dt_eff) - max(0.25, cyc))
                    if to_flip:                              # run this path to its end: the gripper acts there, at rest
                        hold_s = min(8.0, float(sent.get("T") or n_ok * dt_eff) + 0.4)
                    t_w = time.perf_counter()
                    while time.perf_counter() - t_w < hold_s and deadman.held():
                        k_now = int(round((time.perf_counter() - t0) / dt_eff))
                        if to_flip:
                            if time.perf_counter() - t_w > hold_s - 0.35 and not link.state().get("moving"):
                                gripper_step(bool(cl_all[flip]), c)                  # arrived and at rest: now the gripper
                                break
                        else:
                            gripper_step(bool(closes[min(k_now, len(closes) - 1)]), c)   # the gripper follows the chunk meanwhile
                        if (link.state().get("errors") or []):
                            break
                        time.sleep(0.03)
                    cyc = time.perf_counter() - t0
                if hasattr(src, "commit"):
                    src.commit((int(min(len(Q), flip + 1)) if to_flip else int(min(len(Q), max(1, round(cyc / dt_eff))))) if sent else 0)
                if cyclog is not None:
                    A_ = layer.arm
                    cyclog.write(json.dumps({"c": c, "t": round(time.time(), 3), "q": np.round(q_now, 4).tolist(), "tool": np.round(A_.fk(q_now)[:3, 3], 4).tolist(),
                                             "tgt_last": np.round(A_.fk(Q[-1])[:3, 3], 4).tolist(), "skipped": j, "kept": int(n_ok), "sent": sent,
                                             "msg": msg, "moving": is_moving, "policy_ms": round(1e3 * (t1 - t0)), "safety_ms": round(1e3 * (t2 - t1))}) + "\n")
                    cyclog.flush()
                if moving and flip is None:
                    gripper_step(bool(closes[min(j, len(closes) - 1)]), c)   # the gripper command of the step the arm is at now
                if not sent:
                    time.sleep(0.03)
                continue
            if flip is not None:                         # stop where the gripper changes (see above)
                Q, close = Q[:flip + 1], cl_all[:flip + 1]
            v = (layer.vet_path if a.path else layer.vet_chunk)(q, Q, carrying=G["grasp_off"] is not None, zones=zones)
            closes = np.atleast_1d(close)
            n_ok = (v.path.n_steps or len(closes)) if (v.ok and v.path is not None) else 0
            close = bool(closes[-1]) if a.proven else bool(closes[min(max(n_ok, 1), len(closes)) - 1])   # the command at the last step that will be executed
            close_now = bool(closes[0])                                       # ... and if the arm does not move at all
            # The way down to a grasp cut short by the TABLE margin (the policy aims a little lower than the fingertips
            # may go): close at the lowest allowed point instead of hovering there for ever.
            low = (flip is not None and bool(cl_all[flip]) and any("table" in r_ for r_ in v.reasons)
                   and (flip + 1) - n_ok <= 6)             # ... only when the cut is within 6 steps of the grasp point
            if low:
                close = close_now = True
            t2 = time.perf_counter()
            print(f"[{c}] policy {1e3 * (t1 - t0):.0f} ms, safety {1e3 * (t2 - t1):.0f} ms: {v}", flush=True)
            stub = v.ok and a.path and (v.path.n_steps or 0) < a.min_steps and len(Q) >= a.min_steps
            n_exec = 0 if (not v.ok or stub or not moving) else (v.path.n_steps or 1)
            if hasattr(src, "commit") and not a.proven:
                src.commit(int(flip + 1) if (low and moving) else n_exec)   # the policy's state follows what the arm will really do
            if cyclog is not None:
                A_ = layer.arm
                rec = {"c": c, "t": round(time.time(), 3), "q": np.round(q, 4).tolist(), "tool": np.round(A_.fk(q)[:3, 3], 4).tolist(),
                       "tgt_first": np.round(A_.fk(Q[0])[:3, 3], 4).tolist(), "tgt_last": np.round(A_.fk(Q[-1])[:3, 3], 4).tolist(),
                       "q_last": np.round(Q[-1], 4).tolist(), "steps": len(Q), "kept": int(n_exec), "ok": bool(v.ok),
                       "why": v.reasons, "close": [bool(x) for x in (closes[0], closes[-1])], "width": round(opening, 4),
                       "policy_ms": round(1e3 * (t1 - t0)), "safety_ms": round(1e3 * (t2 - t1))}
                if hasattr(src, "cubes"):
                    rec["cubes"] = {k_: (None if T_ is None else np.round(T_[:3, 3], 4).tolist()) for k_, T_ in src.cubes().items()}
                cyclog.write(json.dumps(rec) + "\n"); cyclog.flush()
            if stub:                                     # a few-step stub of a cut path: moving it is the "jitter" (hop, pause, hop)
                print(f"      not executed: only {v.path.n_steps} of {len(Q)} steps are allowed here (minimum {a.min_steps})", flush=True)
            if moving and (not v.ok or stub):
                gripper_step(close_now, c)               # the policy may still close / open where it stands
            if not v.ok or stub:
                refused += 1
                if a.max_refusals > 0 and refused >= a.max_refusals:
                    print(f"stopping: {refused} consecutive actions refused by the safety layer", flush=True)
                    break
                if not deadman.held():
                    print("STOP requested (ESC / ~/STOP_POLICY): ending the run", flush=True)
                    break
                time.sleep(0.05)                         # at rest, look again: the scene may have changed
                continue
            refused = 0
            if not moving:
                continue
            if not deadman.held() and a.autonomous:
                print("STOP requested (ESC / ~/STOP_POLICY): ending the run", flush=True)
                break
            if a.live and not a.autonomous:              # wait here, at rest, until the operator holds the deadman for 1 s
                deadman.held_for(1.0)
            dur = (v.path.n_steps / 30.0) / a.time_scale if (a.path and v.path.waypoints is not None) else 0.0
            t_exec = time.perf_counter()
            r = run_segment(link, deadman, v.path, duration=dur)
            r["exec_s"] = time.perf_counter() - t_exec
            tz = 1e3 * layer.arm.fk(np.array(link.state()['q'], float))[2, 3]
            print(f"      executed: {r['why']} in {r['exec_s']:.1f} s ({v.path.n_steps or 1} steps, asked {dur:.2f} s); server: {r.get('server')}; tool z now {tz:.0f} mm", flush=True)
            stn = link.state()
            errs = stn.get("errors")
            if errs or stn.get("node") == "FAULT" or r["why"].startswith(("robot fault", "no motion")):
                # The robot's own protection tripped (typically the hand touching a cube). Operator request 2026-11-26:
                # clear it and carry on - a bounded number of times, after lifting the hand clear at 25 % speed.
                recoveries += 1
                if not a.auto_recover or recoveries > a.max_recoveries or not deadman.held():
                    print(f"stopping: {r['why']}; robot errors {errs}, arm_node {stn.get('node')} (recoveries used: {recoveries - 1}). Clear it before another run", flush=True)
                    break
                print(f"      FAULT ({errs or r['why']}): clearing it, recovery {recoveries} of {a.max_recoveries}", flush=True)
                try:
                    link.recover()
                except Exception as e:
                    print(f"stopping: recover failed: {e}", flush=True)
                    break
                time.sleep(2.0)
                stn = link.state()
                if stn.get("errors"):
                    print(f"stopping: the error did not clear: {stn.get('errors')}", flush=True)
                    break
                qn = np.array(stn["q"], float)                # lift 5 cm straight up, vetted like every move
                Tn = layer.arm.fk(qn).copy(); Tn[2, 3] += 0.05
                vu = layer.vet(qn, layer.arm.ik(Tn, qn)[0])
                if vu.ok:
                    link.set_speed(0.25)
                    ru = run_segment(link, deadman, vu.path)
                    link.set_speed(min(a.speed, 0.5 if a.path else 0.25))
                    print(f"      lifted clear: {ru['why']}", flush=True)
                    if link.state().get("errors"):
                        print("stopping: fault again while lifting clear", flush=True)
                        break
                if hasattr(src, "dep"):
                    src.dep.prev_tgt = None                   # restart the target smoothing from the new pose
                continue
            gripper_step(close, c)
    finally:
        if moving:                                       # a read-only run never sends anything, not even stop
            link.stop("run ended")
            link.close()
        print("safety layer:", layer.stats, flush=True)
        if hasattr(src, "cam"):
            src.cam.close()                              # never leave stream processes behind
    os._exit(0)


if __name__ == "__main__":
    main()
