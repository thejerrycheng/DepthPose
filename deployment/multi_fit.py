#!/usr/bin/env python3
"""Joint multi-pose registration of the Magic Leap to Ada: one rigid camera correction fitted to the arm at several
poses at once (a single pose leaves the camera free along some directions when little of the arm is in view).
Moves Ada between poses with smooth_q.py (smooth single path, safety layer + franka_ctl QP), reads the headset at
each, then runs the same trimmed ICP as register_camera.py over all poses together. Saves only with --save and only
if every pose fits within --max-median-mm.
    ML2_STACK_BATCH=stack MUJOCO_GL=egl python multi_fit.py --start camera_correction.json [--save]"""
import argparse, json, os, subprocess, sys, time, shutil
os.environ.setdefault("ML2_STACK_BATCH", "stack"); os.environ.setdefault("MUJOCO_GL", "egl")
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np, cv2
from scipy.spatial import cKDTree
import deployment.register_camera as R
from deployment.robot_link import WsLink

POSES = {
    "P1":   [0.208, 0.604, -0.319, -1.933, -0.491, 1.44, 0.362],
    "P2":   [0.234, 0.778, -0.359, -1.88, -0.552, 1.424, 0.309],
    "mid":  [0.156, 0.257, -0.24, -2.039, -0.368, 1.473, 0.468],
    "home": [0.0, -0.7853981634, 0.0, -2.3561944902, 0.0, 1.5707963268, 0.7853981634],
}
ap = argparse.ArgumentParser()
ap.add_argument("--start", required=True); ap.add_argument("--camera", choices=("ml2", "d435"), default="ml2"); ap.add_argument("--save", action="store_true")
ap.add_argument("--poses", default="P1,P2,mid,home"); ap.add_argument("--max-median-mm", type=float, default=8.0)
a = ap.parse_args()
S = R.S
calib = json.loads((S.SCENE_DIR / "calibration.json").read_text())
cam = R.make_camera(a.camera, use_correction=False)
C_init = np.array(json.load(open(a.start))["C_cam"], float)
cam.C, cam.T_rec_live = C_init, None
link = WsLink("ada", claim=False)
data = []
try:
    for name in a.poses.split(","):
        q_goal = POSES[name]
        r = subprocess.run([os.path.expanduser("~/franka_ctl/.venv/bin/python"), os.path.join(HERE, "smooth_q.py"),
                            ",".join(map(str, q_goal))], capture_output=True, text=True)
        print(f"[{name}] " + " | ".join(l for l in r.stdout.splitlines() if "REACHED" in l or "STOPPED" in l or "reject" in l), flush=True)
        for _ in range(40):
            st = link.state()
            if not st.get("moving"):
                break
            time.sleep(0.25)
        time.sleep(1.0)
        q = np.array(st["q"], float); width = float(((st.get("gripper") or {}).get("width")) or 0.08)
        frames = [cam.read() for _ in range(3)]
        data.append(dict(name=name, q=q, width=width, frames=frames, T0=cam.T_world_cam.copy()))
        print(f"[{name}] q = {np.round(q, 3).tolist()}", flush=True)
finally:
    link.close()
cam_K = cam.cam.K; K = cam.cam.K_out
arm = R.Franka(render=True, cube_edge=float(calib["cube_edge_m"]), K=cam_K)
cam.close()

T_corr = np.eye(4); rs = np.random.default_rng(0); before = {}
for outer in range(6):
    sets = []
    for d in data:
        T_cam = T_corr @ d["T0"]; arm.set_camera(T_cam)
        z_r = R.rendered_depth(arm, d["q"], d["width"]); M = R.backproject(z_r, K, T_cam)
        near = cv2.dilate((z_r > 0).astype(np.uint8), np.ones((61, 61) if outer < 2 else (31, 31), np.uint8)) > 0
        L0 = np.concatenate([f[1][f[2] & near] for f in d["frames"]])        # live points (world, uncorrected)
        if len(L0) > 8000: L0 = L0[rs.choice(len(L0), 8000, replace=False)]
        if len(M) > 20000: M = M[rs.choice(len(M), 20000, replace=False)]
        if outer == 0 and len(L0) and len(M):
            before[d["name"]] = float(np.median(R.residual(L0 @ T_corr[:3, :3].T + T_corr[:3, 3], M)))
        sets.append((L0, M, cKDTree(M) if len(M) else None))
    for it in range(30):
        wide = 0.10 if outer == 0 else (0.06 if outer == 1 else 0.04)
        thr = wide if it < 8 else (0.02 if it < 18 else 0.012)
        A, B = [], []
        for L0, M, tree in sets:
            if tree is None or len(L0) == 0: continue
            L = L0 @ T_corr[:3, :3].T + T_corr[:3, 3]
            dd, idx = tree.query(L, distance_upper_bound=0.15, workers=6); idx = np.minimum(idx, len(M) - 1)
            k = dd < thr; A.append(L[k]); B.append(M[idx[k]])
        A, B = np.concatenate(A), np.concatenate(B)
        if len(A) < 500: break
        dT = R.kabsch(A, B); T_corr = dT @ T_corr
        if np.linalg.norm(dT[:3, 3]) < 1e-5: break
after = {}
for d, (L0, M, tree) in zip(data, sets):
    if len(L0) and len(M):
        e = R.residual(L0 @ T_corr[:3, :3].T + T_corr[:3, 3], M)
        after[d["name"]] = (float(np.median(e)), float(np.mean(e < 0.01)))
T0 = data[0]["T0"]
C = C_init @ np.linalg.inv(T0) @ T_corr @ T0
P = S.SCENE_DIR
Twb = np.array(json.loads((P / "robot_base.json").read_text())["T_world_base"]); Trgb = np.array(json.loads((P / "scene.json").read_text())["T_world_rgb"])
Tb = np.linalg.inv(Twb) @ Trgb @ C
t_mm = 1e3 * np.linalg.norm(T_corr[:3, 3]); r_deg = float(np.degrees(np.arccos(np.clip((np.trace(T_corr[:3, :3]) - 1) / 2, -1, 1))))
print(f"joint fit step from start: {t_mm:.1f} mm, {r_deg:.2f} deg; camera in Ada base frame {np.round(Tb[:3, 3], 3).tolist()} looks {np.round(Tb[:3, 2], 2).tolist()}")
for n in before:
    print(f"  {n:5s}: median {1e3 * before[n]:.1f} mm before -> {1e3 * after[n][0]:.1f} mm after, {100 * after[n][1]:.0f}% within 10 mm")
ok = all(v[0] * 1e3 <= a.max_median_mm for v in after.values()) and len(after) == len(data)
if not ok:
    print(f"NOT SAVED: some pose fits worse than {a.max_median_mm} mm median")
elif a.save:
    p = R.correction_path(a.camera)
    if os.path.exists(p): shutil.copy(p, p + ".bak-" + time.strftime("%Y%m%d_%H%M%S"))
    json.dump({"C_cam": C.tolist(), "translation_mm": 1e3 * float(np.linalg.norm(C[:3, 3])),
               "rotation_deg": float(np.degrees(np.arccos(np.clip((np.trace(C[:3, :3]) - 1) / 2, -1, 1)))),
               "per_pose_median_mm": {k: 1e3 * v[0] for k, v in after.items()}, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
               "method": f"joint multi-pose arm fit ({a.poses})"}, open(p, "w"), indent=1)
    print(f"saved {p}")
