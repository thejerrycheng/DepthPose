"""Proof that the deployment (deploy.core.Deployment) needs no simulator state: the SAME class is driven by the
physics twin through an adapter that hands over only what a robot has - a camera frame, joint angles, the finger
opening - and takes back only a joint target and a gripper command. The cube poses stay inside the adapter and are
read here solely to score the run and to report the perception error.

    python -m real2sim.run_sim --camera d435 --random 30 --reset 30 --out rollouts/deploy_sim_d435.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


class SimWorld:
    """Sensors and actuators of the simulated robot cell. Public methods = the robot's interface."""

    def __init__(self, camera, noise_seed=0):
        from real2sim import live_core as LC                 # simulator side only
        from data_curation.stack import common as S
        from data_curation.stack.appearance import CubePainter
        from data_curation.stack.robot import Franka
        self.LC, self.S, self.cam = LC, S, camera
        self.sh = LC.Shared("unused", "cpu")                   # placements, calibration; no policy is loaded here
        sh = self.sh
        self.twin = LC.LiveTwin(sh.zt, sh.L)
        self.ren, self.painter = Franka(cube_edge=sh.L, K=camera.K), CubePainter()
        try:
            from data_curation.stack.shadows import ShadowCaster
            self.caster = ShadowCaster(self.ren)
        except Exception:
            self.caster = None
        self.bg = camera.from_ml2(sh.scene["bg"])
        self.T_cam = np.array(sh.scene["T_world_rgb"], float)
        self.rng = np.random.default_rng(noise_seed)

    def set_camera_pose(self, T_world_cam):
        """Put the simulated camera somewhere else. The recorded background is a photograph from the training pose;
        it is re-drawn for the new pose with the table-plane homography (exact for the table, approximate for
        everything that is not on it). Robot, cubes, shadows and depth are rendered at the new pose."""
        from real2sim.cameras import plane_homography
        sh, S = self.sh, self.S
        self.T_cam = np.array(T_world_cam, float)
        self.ren.set_camera(self.T_cam)
        H = plane_homography(S.K_OUT, sh.scene["T_world_rgb"], self.cam.K_out, self.T_cam, sh.calib["table"]["normal"], sh.calib["table"]["offset_m"])
        self.bg = cv2.warpPerspective(sh.scene["bg"], H, (S.OUT_W, S.OUT_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # --- the robot's interface -------------------------------------------------------------------------------
    def frame(self):
        """Camera: colour image, world points, validity (depth aligned to colour, sensor noise model)."""
        from real2sim import perception as P
        sh, S, tw = self.sh, self.S, self.twin
        Yw, Bw = sh.Twb @ tw.cube("yellow"), sh.Twb @ tw.cube("blue")
        rgb, cls = self.ren.render(np.array(tw.q, float), float(tw.width), Yw, Bw)
        base, Ko = self.bg, self.cam.K_out
        if self.caster is not None:
            base = self.caster.apply(base, self.caster.mask([Yw, Bw], sh.L, self.T_cam, base.shape[:2], K_out=Ko))
        img, _ = self.painter.draw(base, [("yellow", Yw), ("blue", Bw)], sh.L, self.T_cam, K_out=Ko)
        ar = cv2.resize((cls == 1).astype(np.float32), (S.OUT_W, S.OUT_H), interpolation=cv2.INTER_AREA)[..., None]
        img = (cv2.resize(rgb, (S.OUT_W, S.OUT_H), interpolation=cv2.INTER_AREA) * ar + img * (1 - ar)).astype(np.uint8)
        xyz, valid, _, _ = P.sim_frame(self.ren, img, cls, self.T_cam, self.rng, cam=self.cam)     # the mask it returns is NOT passed on
        return img, xyz, valid

    def robot(self):
        """Encoders: joint angles and finger opening."""
        return np.array(self.twin.q, float), float(self.twin.width)

    def command(self, q_cmd, close):
        self.twin.step(q_cmd, bool(close), None)

    def move_arm(self, q):
        """Bring the arm to joint angles q (a motion on the robot; here the arm is set there, the cubes stay)."""
        self.twin.reset(np.array(q, float), self.twin.cube("yellow"), self.twin.cube("blue"))

    # --- experiment set-up and scoring (not available to the deployment) -------------------------------------
    def place(self, place, q):
        sh, LC = self.sh, self.LC
        z = sh.zt + sh.L / 2
        P_ = {c: LC.upright(place[c]["x"], place[c]["y"], place[c].get("yaw", 0.0), z) for c in LC.CUBES}
        self.twin.reset(np.array(q, float), P_["yellow"], P_["blue"])

    def stacked(self):
        Yb, Bb, L = self.twin.cube("yellow"), self.twin.cube("blue"), self.sh.L
        dxy = float(np.linalg.norm((Yb - Bb)[:2, 3])); dz = float(Yb[2, 3] - (self.sh.zt + 1.5 * L))
        return bool(dxy < 0.6 * L and abs(dz) < 0.003 and self.twin.width > 0.9 * L), dxy

    def truth(self):
        return {"yellow": self.twin.cube("yellow"), "blue": self.twin.cube("blue")}


def run_one(dep, world, place, delay, seconds=20.0, hold=15):
    dep.reset()
    dep.policy.gen.manual_seed(0)
    world.place(place, dep.q_observe)                          # 1. initial look, arm swung aside
    seen = False
    for _ in range(4):
        q, w = world.robot()
        seen = dep.look(*world.frame(), q, w)
    world.move_arm(dep.q_start)                                # 2. arm to its start pose
    queue, ok_ticks, err, lift0 = [], 0, [], world.truth()["yellow"][2, 3]
    lift, grasps, prev = 0.0, 0, False
    while dep.t < seconds and ok_ticks < hold:
        q, w = world.robot()
        for it in queue:
            it[0] -= 1
        while queue and queue[0][0] <= 0:
            _, res, k0 = queue.pop(0)
            dep.accept(res, k0)
        if dep.wants_plan():
            k0 = dep.request()
            res = dep.plan(*world.frame(), q, w)
            dep.lat = delay / 30.0                             # the lead follows the emulated latency, not this machine's speed
            queue.append([delay, res, k0])
            est, tr = dep.cubes(), world.truth()
            err.append([1e3 * float(np.linalg.norm(est[c][:3, 3] - tr[c][:3, 3])) if est[c] is not None else None for c in ("yellow", "blue")])
        q_cmd, close = dep.control(q, w)
        world.command(q_cmd, close)
        grasps += int(close and not prev); prev = close
        ok, dxy = world.stacked()
        ok_ticks = ok_ticks + 1 if ok else 0
        lift = max(lift, float(world.truth()["yellow"][2, 3] - lift0))
    E = np.array([[np.nan if v is None else v for v in r] for r in err], float) if err else np.zeros((0, 2))
    return {"result": "stacked" if ok_ticks >= hold else "missed", "seconds": dep.t, "xy_offset_mm": 1e3 * world.stacked()[1], "yellow_max_lift_mm": 1e3 * lift,
            "seen_at_look": bool(seen), "blind_plans": dep.blind, "stall_breaks": dep.stall_breaks, "grasp_commands": grasps,
            "percept_err_mm": {"yellow_median": float(np.nanmedian(E[:, 0])) if np.isfinite(E[:, 0]).any() else None,
                               "blue_median": float(np.nanmedian(E[:, 1])) if np.isfinite(E[:, 1]).any() else None},
            "placed": place}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/final3_ict_image/checkpoint_latest.pt")
    ap.add_argument("--policy-type", default="flow", choices=("flow", "act", "dp"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--camera", default="d435", choices=("ml2", "d435"))
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--inference-steps", type=int, default=0)
    ap.add_argument("--delay", type=int, default=7, help="plan latency emulated, in 30 Hz ticks")
    ap.add_argument("--held-out", type=int, default=6)
    ap.add_argument("--random", type=int, default=30)
    ap.add_argument("--reset", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--camera-jitter", action="store_true", help="a random camera pose per rollout (must see the whole cube region)")
    ap.add_argument("--jitter-pos", type=float, default=0.04, help="m, +- along each camera axis")
    ap.add_argument("--jitter-rot", type=float, default=4.0, help="deg, +- about each camera axis")
    ap.add_argument("--save-views", default=None, help="folder for a few camera / policy-view images")
    ap.add_argument("--out", default="rollouts/deploy_sim.json")
    a = ap.parse_args()
    from real2sim.cameras import CAMERAS
    from deployment.core import Deployment
    dep = Deployment(a.checkpoint, a.device, CAMERAS[a.camera], a.policy_type, a.samples, inference_steps=a.inference_steps)
    world = SimWorld(CAMERAS[a.camera], a.seed)
    sh, LC = world.sh, world.LC
    rows, t0 = [], time.time()

    from real2sim.cameras import covering_pose, covers, jitter_pose, view_margin
    T0 = np.array(sh.scene["T_world_rgb"], float)
    L, z0, ts = sh.L, sh.zt, sh.defaults["train_starts"]
    pad = L / 2 + 0.02                                         # the deployment distribution: where the demonstrations put the cubes,
    pts = np.array([[x, y, z] for c in LC.CUBES                #   a cube's half width + 2 cm around it, table level up to a carried cube
                    for x in (min(t[c]["x"] for t in ts) - pad, max(t[c]["x"] for t in ts) + pad)
                    for y in (min(t[c]["y"] for t in ts) - pad, max(t[c]["y"] for t in ts) + pad) for z in (z0, z0 + 2 * L, z0 + 0.12)])
    region_world = pts @ sh.Twb[:3, :3].T + sh.Twb[:3, 3]
    Kc = CAMERAS[a.camera].K_out
    cam_rng = np.random.default_rng(5000 + a.seed)
    T_nom, nom = T0, None
    if a.camera_jitter:                                        # centre of the randomisation: the nearest pose that sees the whole region
        T_nom, nom = covering_pose(T0, Kc, region_world)
        print(f"recording pose: margin {view_margin(T0, Kc, region_world):.0f} px (negative = region cut off); randomising around {nom}", flush=True)

    def add(kind, name, place):
        cam_info = None
        if a.camera_jitter:                                   # a new camera pose for every rollout, kept only if it sees the whole region
            for tries in range(1, 2001):
                T = jitter_pose(T_nom, cam_rng, a.jitter_pos, a.jitter_rot)
                if covers(T, Kc, region_world):
                    break
            else:
                raise SystemExit("no camera pose in the jitter range sees the whole cube region")
            world.set_camera_pose(T); dep.set_camera_pose(T)
            dlt = np.linalg.inv(T0) @ T
            cam_info = {"shift_mm": (1e3 * dlt[:3, 3]).round(1).tolist(), "turn_deg": float(np.degrees(np.arccos(np.clip((np.trace(dlt[:3, :3]) - 1) / 2, -1, 1)))), "tries": tries}
        r = run_one(dep, world, place, a.delay); r.update(kind=kind, name=name, camera_pose=cam_info)
        if a.camera_jitter and dep.coverage:
            r["policy_view_coverage"] = float(np.mean(dep.coverage))
        rows.append(r)
        pe = r["percept_err_mm"]
        print(f"{kind:8s} {name:10s} {r['result']:8s} xy {r['xy_offset_mm']:6.1f} mm, lift {r['yellow_max_lift_mm']:4.0f} mm, {r['seconds']:4.1f} s, cube err y {pe['yellow_median'] if pe['yellow_median'] is None else round(pe['yellow_median'], 1)} b {pe['blue_median'] if pe['blue_median'] is None else round(pe['blue_median'], 1)} mm", flush=True)
    for name, st in list(sh.defaults["starts"].items())[:a.held_out]:
        add("held-out", name, st)
    rng, n = np.random.default_rng(a.seed), 0
    while n < a.random:
        pl = {c: {"x": float(rng.uniform(*sh.bounds[c]["x"])), "y": float(rng.uniform(*sh.bounds[c]["y"])), "yaw": float(rng.uniform(-np.pi / 4, np.pi / 4))} for c in LC.CUBES}
        if sh.overlap((pl["yellow"]["x"], pl["yellow"]["y"]), (pl["blue"]["x"], pl["blue"]["y"])):
            continue
        add("random", f"r{n:02d}", pl); n += 1
    sh.rng = np.random.default_rng(1000 + a.seed)
    for n in range(a.reset):
        add("reset", f"d{n:02d}", sh.random_place())
    out = {"checkpoint": a.checkpoint, "policy_type": a.policy_type, "camera": a.camera, "camera_fov_deg": CAMERAS[a.camera].fov_deg(), "device": a.device, "samples": a.samples,
           "delay_ticks": a.delay, "seed": a.seed, "camera_jitter": {"pos_m": a.jitter_pos, "rot_deg": a.jitter_rot, "centre": nom} if a.camera_jitter else None, "wall_s": time.time() - t0, "timing": dep.timing(), "runs": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"\nDeployment (no simulator state) with the {a.camera} camera, {a.policy_type} policy:")
    for kind in ("held-out", "random", "reset"):
        g = [r for r in rows if r["kind"] == kind]
        if g:
            print(f"  {kind:9s} stacked {sum(r['result'] == 'stacked' for r in g)}/{len(g)}")
    print("  per call, median ms: " + ", ".join(f"{k} {v['median_ms']:.1f}" for k, v in out["timing"].items()))


if __name__ == "__main__":
    main()
