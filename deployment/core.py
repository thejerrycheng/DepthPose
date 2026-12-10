"""The stack policy on a robot: everything between the sensors and the joint command, with NO simulator state.

Inputs (what a real robot has)                         Outputs
  camera   rgb (360,640,3), xyz in the world frame       control()  joint target (7,) for the next tick
           (360,640,3), valid (360,640)                             gripper command (close: bool)
  robot    joint angles q (7,), finger opening (m)
Calibration (files written by the data curation, not by any simulator): camera pose, robot base pose, table
plane, cube edge length (stack_scene/*.json), the policy checkpoint with its position statistics.

Nothing here knows where the cubes are. Their poses come from real2sim.perception on the camera frame; the hand
pose from forward kinematics of q; the robot's pixels from the joint angles (data_curation.stack.robot.Franka.robot_mask,
MuJoCo used as a kinematics / rasteriser library on the arm model only - no physics, no scene).

    dep = Deployment(checkpoint, device="cuda", camera=cameras.D435)
    dep.reset()
    # 1. initial look: arm at dep.q_observe, call dep.look(frame, q, opening) a few times until it returns True
    # 2. arm at dep.q_start, then at 30 Hz:
    #        q_cmd, close = dep.control(q, opening)             # every tick
    #        if dep.wants_plan(): dep.accept(dep.plan(frame, q, opening, closing), k_request)   # ~4 Hz, may run in a thread
See run_sim.py (this class driven by the simulator through sensor-only adapters) and run_real.py.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp

from data_curation.stack import common as S
from data_curation.stack.robot import Franka, TCP_Z, load_base
from real2sim import perception as P
from real2sim.cameras import Camera, ML2
from policy.dataset import canonical_cube, tokens
from deployment.policy import load_policy, rot6d_to_matrix, to_policy

RATE = 30                      # control rate (Hz); the policy's action step
EXEC_HORIZON = 8               # actions executed from each plan before the next takes over
SAMPLES = 8                    # flow samples averaged per plan
BLEND_TICKS, SMOOTH_ALPHA, Q_RATE = 6, 0.35, 2.0     # chunk cross-fade, target low-pass, joint speed limit (rad/s)
STALL_S, STALL_MM, STALL_HOLD_S, ACTIVE_K = 1.5, 10.0, 2.0, 3      # stall breaker (docs/live_scene)
OBSERVE_SWING = 1.6            # rad added to joint 1 for the initial look
WORKSPACE_MARGIN = 0.10        # m around the demonstrated region where a resting cube is accepted


class Deployment:
    def __init__(self, checkpoint, device="cuda", camera: Camera = ML2, policy_type="flow", samples=SAMPLES, exec_horizon=EXEC_HORIZON,
                 inference_steps=0, q_start=None, T_world_cam=None):
        scene = json.loads((S.SCENE_DIR / "scene.json").read_text())
        calib = json.loads((S.SCENE_DIR / "calibration.json").read_text())
        self.cam = camera
        self.T_world_cam = np.array(scene["T_world_rgb"] if T_world_cam is None else T_world_cam, float)
        self.edge = float(calib["cube_edge_m"])
        self.table = (np.array(calib["table"]["normal"], float), float(calib["table"]["offset_m"]))
        self.Twb = load_base(); self.Tbw = np.linalg.inv(self.Twb)
        self.arm = Franka(render=True, cube_edge=self.edge, K=camera.K)        # kinematics (FK, IK) + the arm's pixel mask
        self.off = np.eye(4); self.off[2, 3] = TCP_Z                          # hand flange -> tool point between the jaws
        from deployment.paths import task_file
        d = json.loads(task_file(S.BATCH).read_text())
        # Single-cube task (place the yellow cube on the mark): there is no blue cube. "blue" is then the virtual
        # anchor under the mark, its top flush with the table (the same definition as live_core.py).
        self.anchor = None
        if d.get("anchor"):
            zt = float(self.table[1] - self.table[0] @ self.Twb[:3, 3])          # table height in the robot base frame
            A = np.eye(4); A[:3, 3] = [d["anchor"]["x"], d["anchor"]["y"], zt - self.edge / 2]
            self.anchor = self.Twb @ A
        self.q_start = np.array(d["q_start"] if q_start is None else q_start, float)
        self.q_observe = self.q_start.copy(); self.q_observe[0] = np.clip(self.q_start[0] + OBSERVE_SWING, -2.8, 2.8)
        reg = d["region"]
        box = [[min(reg[c][a][0] for c in reg) - WORKSPACE_MARGIN, max(reg[c][a][1] for c in reg) + WORKSPACE_MARGIN] for a in "xy"]
        self.gate = P.rest_gate(self.table[0], self.table[1], self.edge, self.Tbw, box)
        self.T_world_train = np.array(scene["T_world_rgb"], float)     # where the recording camera stood: the policy's viewpoint
        self.visible = P.image_visibility(self.T_world_cam, camera.K_out, S.OUT_W, S.OUT_H)
        self.policy_type = policy_type
        self.policy = load_policy(checkpoint, device, policy_type)
        self.policy.samples, self.policy.active_k = (samples if policy_type == "flow" else 1), ACTIVE_K
        if inference_steps and policy_type == "flow":
            self.policy.cfg.num_inference_steps = inference_steps
        self.exec_horizon = exec_horizon
        self.ms = {k: [] for k in ("mask", "perception", "tokens", "rectify", "policy", "ik")}
        self.reset()

    def set_camera_pose(self, T_world_cam):
        """The deployment camera's calibrated pose (world frame). Perception works in world coordinates, so it only
        needs this pose; the policy image is re-projected to the training viewpoint when the pose differs from it."""
        self.T_world_cam = np.array(T_world_cam, float)
        self.arm.set_camera(self.T_world_cam)
        self.visible = P.image_visibility(self.T_world_cam, self.cam.K_out, S.OUT_W, S.OUT_H)
        K = self.cam.K_out
        u, v = np.meshgrid(np.arange(S.OUT_W, dtype=np.float32), np.arange(S.OUT_H, dtype=np.float32))
        self.rays_world = (np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) @ self.T_world_cam[:3, :3].T).astype(np.float32)
        self.moved = not np.allclose(self.T_world_cam, self.T_world_train, atol=1e-6)
        self.coverage = []

    def policy_view(self, rgb, xyz, valid):
        """The image the policy is given: the training camera's view of the scene."""
        if not getattr(self, "moved", False):
            return self.cam.rectify(rgb)                      # same optical centre: an exact homography
        from real2sim.cameras import reproject
        img, cov = reproject(rgb, xyz, valid, self.T_world_cam, self.table, self.T_world_train, rays_world=self.rays_world)
        self.coverage.append(cov)
        return img

    # ------------------------------------------------------------------ state
    def reset(self):
        self.visible = P.image_visibility(self.T_world_cam, self.cam.K_out, S.OUT_W, S.OUT_H)
        self.tracker = P.CubeTracker(self.edge, gate=self.gate, visible=self.visible, table=self.table)
        if self.anchor is not None:
            self.tracker.fixed = {"blue": self.anchor}
        self.plan_, self.plan_k0, self.old_plan, self.old_k0, self.switch_k = None, 0, None, 0, 0
        self.k, self.t, self.q_cmd, self.closing, self.prev_tgt = 0, 0.0, None, False, None
        self.lat, self.retry_t, self.blind = 0.15, 0.0, 0
        self.hand_hist, self.active_until, self.stall_breaks = [], -1, 0
        self.pending = False

    def tool(self, q):
        """Tool pose in the world frame from the joint angles (forward kinematics)."""
        return self.Twb @ self.arm.fk(q) @ self.off

    def cubes(self):
        """The tracker's current cube poses in the robot base frame (None until seen)."""
        return {c: (None if T is None else self.Tbw @ T) for c, T in self.tracker.T.items()}

    def seen_stacked(self):
        T = self.tracker.T
        if T["yellow"] is None or T["blue"] is None:
            return False
        dlt = self.Tbw[:3, :3] @ (T["yellow"][:3, 3] - T["blue"][:3, 3])
        return bool(np.linalg.norm(dlt[:2]) < 0.6 * self.edge and 0.7 * self.edge < dlt[2] < 1.3 * self.edge)

    # ------------------------------------------------------------------ perception
    def _perceive(self, rgb, xyz, valid, q, opening, closing):
        t0 = time.perf_counter()
        m = self.arm.robot_mask(q, opening)
        import cv2
        exclude = cv2.dilate(cv2.resize(m.astype(np.uint8), (S.OUT_W, S.OUT_H), interpolation=cv2.INTER_NEAREST), np.ones((5, 5), np.uint8)) > 0
        t1 = time.perf_counter()
        T = self.tracker.update(xyz, valid, rgb, exclude, self.tool(q), float(opening), bool(closing))
        self.ms["mask"].append(1e3 * (t1 - t0)); self.ms["perception"].append(1e3 * (time.perf_counter() - t1))
        return T

    def look(self, rgb, xyz, valid, q, opening):
        """Initial look (arm at q_observe, gripper open, nothing moving). True once both cubes have a pose."""
        T = self._perceive(rgb, xyz, valid, q, opening, False)
        return T["yellow"] is not None and T["blue"] is not None

    # ------------------------------------------------------------------ planning (may run in a worker thread)
    def wants_plan(self):
        lead = min(self.exec_horizon - 1, int(np.ceil(self.lat * RATE)))
        return (not self.pending) and self.t >= self.retry_t and (self.plan_ is None or self.k - self.plan_k0 >= self.exec_horizon - lead)

    def request(self):
        """Mark a plan as requested; returns the tick index to pass to accept()."""
        self.pending = True
        return self.k

    def plan(self, rgb, xyz, valid, q, opening):
        """Camera frame + proprioception -> (action chunk (H,10) or None if a cube has no pose, seconds)."""
        t0 = time.perf_counter()
        T = self._perceive(rgb, xyz, valid, q, opening, self.closing)
        if T["yellow"] is None or T["blue"] is None:
            return None, time.perf_counter() - t0
        t1 = time.perf_counter()
        Yb, Bb, tcp = self.Tbw @ T["yellow"], self.Tbw @ T["blue"], self.arm.fk(q) @ self.off
        if self.tracker.ref is None:                          # reference frame of the run: the blue cube as first seen
            self.tracker.ref = np.eye(4); self.tracker.ref[:3, 3] = Bb[:3, 3]
        inv = np.linalg.inv(self.tracker.ref)
        st = SimpleNamespace(tcp=[inv @ tcp], yellow=[canonical_cube(inv @ Yb)], blue=[canonical_cube(inv @ Bb)], closing=[float(self.closing)])
        ict = tokens(st, 0, self.policy.stats)
        self.ict_last = {"tokens": ict, "tcp": tcp, "yellow": Yb, "blue": Bb, "ref": self.tracker.ref, "closing": bool(self.closing),
                         "frozen": bool(getattr(self.tracker, "frozen", False)), "k": int(self.k)}     # for live display (poses: robot base frame)
        t2 = time.perf_counter()
        pimg = to_policy(self.policy_view(rgb, xyz, valid))   # the policy sees the training camera's view
        t3 = time.perf_counter()
        if self.policy_type == "flow":
            chunk, _ = self.policy.plan(pimg, ict, active=self.k < self.active_until)
        else:
            chunk, _ = self.policy.plan(pimg, ict)
        self.ms["tokens"].append(1e3 * (t2 - t1)); self.ms["rectify"].append(1e3 * (t3 - t2)); self.ms["policy"].append(1e3 * (time.perf_counter() - t3))
        return chunk, time.perf_counter() - t0

    def accept(self, result, k_request):
        chunk, dt = result
        self.pending = False
        if chunk is None:                                     # a cube is not in view: keep the current motion, look again in 0.5 s
            self.blind, self.retry_t = self.blind + 1, self.t + 0.5
            return
        self.old_plan, self.old_k0, self.switch_k = self.plan_, self.plan_k0, self.k
        self.plan_, self.plan_k0 = chunk, k_request
        self.lat = 0.7 * self.lat + 0.3 * dt

    # ------------------------------------------------------------------ control (every tick, 30 Hz)
    def control(self, q, opening):
        """Measured joint angles and finger opening -> (joint target for this tick, gripper close command)."""
        if self.q_cmd is None:
            self.q_cmd = np.array(q, float)
        close = self.closing
        if self.plan_ is not None:
            t0 = time.perf_counter()
            a = self.plan_[min(self.k - self.plan_k0, len(self.plan_) - 1)]
            w = (self.k - self.switch_k + 1) / (BLEND_TICKS + 1)
            if self.old_plan is not None and w < 1.0:        # cross-fade across the seam between two chunks
                b = self.old_plan[min(self.k - self.old_k0, len(self.old_plan) - 1)]
                a = np.concatenate([(1 - w) * b[:9] + w * a[:9], a[9:]])
            Tt = np.eye(4)
            Tt[:3, 3] = a[:3] * self.policy.stats[1] + self.policy.stats[0]
            Tt[:3, :3] = rot6d_to_matrix(a[3:9])
            tgt = self.tracker.ref @ Tt
            if self.prev_tgt is not None:
                p = (1 - SMOOTH_ALPHA) * self.prev_tgt[:3, 3] + SMOOTH_ALPHA * tgt[:3, 3]
                step = p - self.prev_tgt[:3, 3]
                if np.linalg.norm(step) > 0.05:
                    p = self.prev_tgt[:3, 3] + step * 0.05 / np.linalg.norm(step)
                Rm = Slerp([0, 1], Rot.from_matrix([self.prev_tgt[:3, :3], tgt[:3, :3]]))(SMOOTH_ALPHA).as_matrix()
                tgt = np.eye(4); tgt[:3, :3], tgt[:3, 3] = Rm, p
            self.prev_tgt = tgt
            close = bool(a[9] > 0.5)
            q_new, _, _ = self.arm.ik(tgt @ np.linalg.inv(self.off), self.q_cmd, null=0.01, settle=0, iters=100)
            self.q_cmd = self.q_cmd + np.clip(q_new - self.q_cmd, -Q_RATE / RATE, Q_RATE / RATE)
            self.k += 1
            self.ms["ik"].append(1e3 * (time.perf_counter() - t0))
        self.closing = close
        self.t += 1.0 / RATE
        tool = self.tool(q)
        self.tracker.note_tool(tool, float(opening), bool(close))            # proprioception at the control rate
        n = int(STALL_S * RATE)                                              # stall breaker
        self.hand_hist = (self.hand_hist + [tool[:3, 3].copy()])[-n:]
        if (len(self.hand_hist) == n and not close and not self.seen_stacked() and self.k >= self.active_until
                and max(np.linalg.norm(h - self.hand_hist[0]) for h in self.hand_hist) < 1e-3 * STALL_MM):
            self.active_until, self.stall_breaks, self.hand_hist = self.k + int(STALL_HOLD_S * RATE), self.stall_breaks + 1, []
        return self.q_cmd.copy(), bool(close)

    def timing(self):
        return {k: {"median_ms": float(np.median(v)), "p95_ms": float(np.percentile(v, 95)), "n": len(v)} for k, v in self.ms.items() if v}
