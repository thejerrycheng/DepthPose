"""The nut deployment (deploy.nut.NutDeployment) driven by the tuned nut twin through sensors only: a camera frame
(the policy-view colour image + rendered depth with the camera's noise model), the joint angles and the finger
opening in; a joint target and a gripper command out. The nut pose stays inside the twin and is read here only to
score the run (rollout_nut's success criterion: seated on the plate around the column, released) and to report the
perception error. Plan latency is emulated as in deploy.run_sim.

    ML2_STACK_BATCH=nut python -m real2sim.run_sim_nut --checkpoint checkpoints/nutaug_flow/checkpoint_latest.pt \
        --held-out --random 20 --disturb none|shift|drop --out rollouts/deploy_sim_nut/flow_none.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("ML2_STACK_BATCH", "nut")
from real2sim import rollout_nut as RN                          # noqa: E402  (the tuned nut twin)
from data_curation import config as C                                       # noqa: E402
from data_curation.nut import geometry as G                                 # noqa: E402
from data_curation.nut.render import NutAppearance, compose                 # noqa: E402
from data_curation.stack import common as S                                 # noqa: E402
from deployment.nut import NutDeployment                   # noqa: E402

HELD = ["nut_015", "nut_016", "nut_023", "nut_027", "nut_037"]


class NutWorld:
    def __init__(self, camera, seed=0):
        self.geo, self.peg, self.oj = G.load()
        self.scene = S.load_scene()
        self.ren = RN.NutFranka()
        self.app = NutAppearance()
        self.Twb = self.ren.T_world_base
        self.zt = self.oj["z_table_base_m"]
        self.T_peg = np.array(self.oj["T_base_peg"])
        self.twin = RN.NutTwin(self.geo, self.peg, self.T_peg, self.zt)
        self.cam, self.rng = camera, np.random.default_rng(seed)
        self.T_cam = np.array(self.scene["T_world_rgb"], float)
        K = S.K_OUT
        u, v = np.meshgrid(np.arange(S.OUT_W, dtype=np.float32), np.arange(S.OUT_H, dtype=np.float32))
        self.rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).astype(np.float32)

    # robot interface
    def frame(self):
        img = compose(self.ren, self.scene["bg"], self.twin.q, self.twin.width, self.Twb @ self.twin.nut(), self.app)
        z = cv2.resize(self.ren.render_depth(), (S.OUT_W, S.OUT_H), interpolation=cv2.INTER_NEAREST)
        valid = z > self.cam.min_depth
        z = z + (self.rng.standard_normal(z.shape).astype(np.float32) * self.cam.depth_sigma(z).astype(np.float32)) * valid
        xyz = (self.rays * z[..., None]) @ self.T_cam[:3, :3].T.astype(np.float32) + self.T_cam[:3, 3].astype(np.float32)
        return img, xyz, valid

    def robot(self):
        return np.array(self.twin.q, float), float(self.twin.width)

    def command(self, q, close):
        self.twin.step(q, bool(close))

    # experiment side
    def place(self, q, T_nut_base):
        A = T_nut_base.copy(); A[2, 3] = self.zt + self.geo.thick / 2
        A[:3, :3] = G.yaw_pose(0, 0, 0, G.yaw_of(A))[:3, :3]
        self.twin.reset(np.array(q, float), A)

    def move_arm(self, q):
        self.twin.reset(np.array(q, float), self.twin.nut())


def run_one(dep, world, q0, A, disturb, rng, delay, seconds):
    import mujoco
    dep.reset()
    dep.policy.gen.manual_seed(0)
    world.place(dep.q_observe, A)
    seen = False
    for _ in range(4):
        q, w = world.robot()
        seen = dep.look(*world.frame(), q, w)
    world.move_arm(q0)
    dep.q_cmd = None
    tw, geo, zt = world.twin, world.geo, world.zt
    off = np.eye(4); off[2, 3] = RN.TCP_Z
    queue, err, events, succ_t, grasps, prev = [], [], [], None, 0, False
    shift_pending, shift_r, grasped_once = disturb in ("shift", "both"), float(rng.uniform(0.06, 0.15)), False
    drop_done = disturb not in ("drop", "both")
    lift = 0.0
    while dep.t < seconds:
        N = tw.nut()
        tcp = (tw.hand_pose() @ off)[:3, 3]
        on_table = abs(N[2, 3] - (zt + geo.thick / 2)) < 0.004 and not tw.finger_contact()
        if shift_pending and not grasped_once and on_table and np.linalg.norm(tcp[:2] - N[:2, 3]) < shift_r:
            shift_pending = False
            ang = rng.uniform(0, 2 * np.pi)
            dxy = rng.uniform(0.03, 0.06) * np.array([np.cos(ang), np.sin(ang)])
            dyaw = np.radians(rng.uniform(15, 40)) * rng.choice([-1, 1])
            tw.set_nut(G.yaw_pose(N[0, 3] + dxy[0], N[1, 3] + dxy[1], N[2, 3], G.yaw_of(N) + dyaw)); mujoco.mj_forward(tw.model, tw.data)
            events.append({"t": dep.t, "type": "shift"})
        if not drop_done and N[2, 3] - (zt + geo.thick / 2) > 0.08 and tw.finger_contact():
            tw.force_open = int(0.4 * RN.RATE); drop_done = True
            events.append({"t": dep.t, "type": "drop"})
        q, w = world.robot()
        for it in queue:
            it[0] -= 1
        while queue and queue[0][0] <= 0:
            _, res, k0 = queue.pop(0)
            dep.accept(res, k0)
        if dep.wants_plan():
            k0 = dep.request()
            res = dep.plan(*world.frame(), q, w)
            dep.lat = delay / 30.0
            queue.append([delay, res, k0])
            est = dep.cubes()["nut"]
            if est is not None:
                err.append(1e3 * float(np.linalg.norm(est[:2, 3] - tw.nut()[:2, 3])))
        q_cmd, close = dep.control(q, w)
        world.command(q_cmd, close)
        grasps += int(close and not prev); prev = close
        grasped_once = grasped_once or bool(close)
        lift = max(lift, float(tw.nut()[2, 3] - zt))
        ok, _ = tw.seated()
        if ok and succ_t is None:
            succ_t = dep.t
        if succ_t is not None and dep.t - succ_t > 1.0:
            break
    ok, det = tw.seated()
    return {"success": bool(ok), "first_seated_s": succ_t, "seconds": dep.t, "seen_at_look": bool(seen), "events": events,
            "nut_err_mm_median": float(np.median(err)) if err else None, "nut_err_mm_p90": float(np.percentile(err, 90)) if err else None,
            "blind_plans": dep.blind, "stall_breaks": dep.stall_breaks, "grasp_commands": grasps, "nut_max_lift_mm": 1e3 * lift,
            "through_hole": det["through_hole"], "on_plate": det["on_plate"], "released": det["released"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--policy-type", default="flow", choices=("flow", "act", "dp"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--camera", default="ml2", choices=("ml2", "d435"))
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--delay", type=int, default=7, help="plan latency emulated, in 30 Hz ticks")
    ap.add_argument("--held-out", action="store_true")
    ap.add_argument("--random", type=int, default=0)
    ap.add_argument("--disturb", default="none", choices=("none", "shift", "drop", "both"))
    ap.add_argument("--seconds", type=float, default=25.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from real2sim.cameras import CAMERAS
    dep = NutDeployment(a.checkpoint, a.device, CAMERAS[a.camera], a.policy_type, a.samples)
    world = NutWorld(CAMERAS[a.camera], a.seed)
    Tbw = np.linalg.inv(world.Twb)
    rng = np.random.default_rng(a.seed)
    cases = []
    if a.held_out:
        for n in HELD:
            ep = np.load(C.PROCESSED_DIR / n / "episode.npz")
            cases.append((n, ep["q"][0], Tbw @ ep["T_world_yellow"][0]))
    pool = [d.name for d in sorted(C.PROCESSED_DIR.glob("nut_[0-9][0-9][0-9]")) if (d / "episode.npz").exists()]
    starts = [Tbw @ np.load(C.PROCESSED_DIR / n / "episode.npz")["T_world_yellow"][0] for n in pool]
    for i in range(a.random):
        n = pool[rng.integers(len(pool))]
        cases.append((f"rand{i:03d}", np.load(C.PROCESSED_DIR / n / "episode.npz")["q"][0], RN.random_start(rng, starts, world.zt, world.geo)))
    rows, t0 = [], time.time()
    for name, q0, A in cases:
        r = run_one(dep, world, q0, A, a.disturb, rng, a.delay, a.seconds)
        r["case"] = name
        rows.append(r)
        print(f"{name:8s} {'OK  ' if r['success'] else 'FAIL'} seated@{r['first_seated_s']} {r['seconds']:.1f}s nut err {r['nut_err_mm_median']} mm "
              f"(p90 {r['nut_err_mm_p90']}), grasps {r['grasp_commands']}, events {[e['type'] for e in r['events']]}, through {r['through_hole']} plate {r['on_plate']}", flush=True)
    out = {"checkpoint": a.checkpoint, "policy_type": a.policy_type, "camera": a.camera, "disturb": a.disturb, "delay_ticks": a.delay,
           "timing": dep.timing(), "wall_s": time.time() - t0, "runs": rows,
           "success": f"{sum(r['success'] for r in rows)}/{len(rows)}"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"\n{out['success']} seated ({a.policy_type}, {a.disturb}); per call median ms: " + ", ".join(f"{k} {v['median_ms']:.1f}" for k, v in out["timing"].items()))


if __name__ == "__main__":
    main()
