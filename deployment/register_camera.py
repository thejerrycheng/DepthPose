#!/usr/bin/env python3
"""Register the Magic Leap to the robot from proprioception (read-only): fit the small camera-pose correction that
makes the arm, rendered from Ada's LIVE joint angles, coincide with the live depth.

Why: ml2_policy_camera assumes the headset sits on its cradle exactly where it did during recording. A few
millimetres / a degree of difference moves every perceived point. The arm is a large, rigid, known 3-D object
whose pose comes from the joint encoders, so it pins the camera pose without any target.

Method: render the arm's depth at the current camera pose -> model points; live depth points on (a margin around)
the arm -> data points; trimmed point-to-point ICP gives a rigid world-frame correction T; re-render at the
corrected pose and repeat until it settles. The correction is stored in the CAMERA frame
(C = inv(T_cam) T T_cam), so it stays valid across headset sessions as long as the headset sits on the cradle
the same way; ml2_policy_camera applies it automatically.

Then, with the corrected pose, the table height (robot base frame) and the cube heights are measured from the
live depth and printed, so the table height can be compared with franka_ctl's table_z and the calibration.

    MUJOCO_GL=egl python register_camera.py          # fit + report, saves nothing
    MUJOCO_GL=egl python register_camera.py --save   # also write camera_correction.json
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("MUJOCO_GL", "egl")
from deployment.policy_cameras import correction_path, make_camera  # noqa: E402
from deployment.robot_link import WsLink  # noqa: E402
from deployment.check_calibration import rendered_depth  # noqa: E402
from data_curation.stack import common as S  # noqa: E402
from data_curation.stack.robot import Franka  # noqa: E402
from real2sim import perception as P  # noqa: E402

MAX_T_MM, MAX_R_DEG = 60.0, 6.0             # limits of the LOCAL refinement step          # refuse corrections larger than this (something else is wrong)


def kabsch(A, B):
    """Rigid T (4x4) minimising |T A - B|."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, cb - R @ ca
    return T


def backproject(z, K, T_world_cam):
    v, u = np.nonzero(z > 0)
    zz = z[v, u]
    p = np.stack([(u - K[0, 2]) / K[0, 0] * zz, (v - K[1, 2]) / K[1, 1] * zz, zz], 1)
    return p @ T_world_cam[:3, :3].T + T_world_cam[:3, 3]


def arm_model_points(arm, q, width, n=25000):
    """Points on the arm's meshes (robot base frame) at joint angles q: the camera-independent model."""
    import mujoco
    m, d = arm.model, arm.data
    d.qpos[arm.qadr] = q
    d.qpos[arm.fadr] = np.clip(width / 2, 0.0, 0.04)
    mujoco.mj_forward(m, d)
    pts = []
    for g in range(m.ngeom):
        if arm.geom_class[g] != 1 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[g]
        V = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        pts.append(V @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    P = np.concatenate(pts)
    return P[np.random.default_rng(0).choice(len(P), min(n, len(P)), replace=False)]


def global_init(Pc, Mb, z_table=-0.016):
    """Camera pose in the robot base frame without a first guess. Pc: live points in the CAMERA frame; Mb: arm
    model points in the base frame. (1) dominant plane = table -> roll, pitch, height; (2) yaw and horizontal
    position by correlating top-down occupancy of the above-table points with the arm model, best candidates
    scored in 3-D; (3) trimmed ICP. Returns T_base_cam, score (mean clipped distance, m)."""
    rng = np.random.default_rng(0)
    P = Pc[rng.choice(len(Pc), min(30000, len(Pc)), replace=False)]
    best = (0, None, None)
    for _ in range(400):                                             # table plane, RANSAC
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-8:
            continue
        n /= np.linalg.norm(n)
        dd = -n @ a
        cnt = int((np.abs(P @ n + dd) < 0.006).sum())
        if cnt > best[0]:
            best = (cnt, n, dd)
    _, n, dd = best
    inl = P[np.abs(P @ n + dd) < 0.008]
    n = np.linalg.svd(inl - inl.mean(0), full_matrices=False)[2][-1]
    dd = -n @ inl.mean(0)
    if dd < 0:                                                       # camera on the positive side
        n, dd = -n, -dd
    x = np.cross([0.0, 0.0, 1.0], n); x /= np.linalg.norm(x)
    R_A = np.stack([x, np.cross(n, x), n])                           # camera -> table-aligned frame A (z = height)
    T_A_cam = np.eye(4); T_A_cam[:3, :3] = R_A; T_A_cam[2, 3] = dd
    PA = Pc @ R_A.T + T_A_cam[:3, 3]
    PA = PA[(PA[:, 2] > 0.04) & (PA[:, 2] < 0.9)]
    PA = PA[rng.choice(len(PA), min(15000, len(PA)), replace=False)]
    M = Mb.copy(); M[:, 2] -= z_table                                # model in "height above the table"
    M = M[M[:, 2] > 0.04]
    res, half = 0.01, 160
    def occ(xy, dil):
        ij = np.round(xy / res).astype(int) + half
        ok = (ij >= 0).all(1) & (ij < 2 * half).all(1)
        g = np.zeros((2 * half, 2 * half), np.float32)
        g[ij[ok, 0], ij[ok, 1]] = 1
        return cv2.dilate(g, np.ones((dil, dil), np.uint8))
    FM = np.conj(np.fft.rfft2(occ(M[:, :2], 5)))
    cands = []
    for yaw in np.radians(np.arange(0, 360, 3)):
        c, s_ = np.cos(yaw), np.sin(yaw)
        xy = PA[:, :2] @ np.array([[c, -s_], [s_, c]]).T
        corr = np.fft.irfft2(np.fft.rfft2(occ(xy, 3)) * FM, s=(2 * half, 2 * half))
        i, j = np.unravel_index(np.argmax(corr), corr.shape)
        sh = -np.array([i if i < half else i - 2 * half, j if j < half else j - 2 * half]) * res
        cands.append((float(corr[i, j]), yaw, sh))
    cands.sort(key=lambda t: -t[0])
    tree = cKDTree(M)
    top = (1e9, None)
    for _, yaw, sh in cands[:12]:
        c, s_ = np.cos(yaw), np.sin(yaw)
        T = np.eye(4); T[:2, :2] = [[c, -s_], [s_, c]]; T[:2, 3] = sh
        L = PA @ T[:3, :3].T + T[:3, 3]
        for it in range(25):                                         # trimmed ICP; clutter above the table is dropped
            d, idx = tree.query(L, distance_upper_bound=0.08 if it < 10 else 0.03, workers=6)
            keep = np.isfinite(d)
            if keep.sum() < 300:
                break
            dT = kabsch(L[keep], M[idx[keep]])
            L = L @ dT[:3, :3].T + dT[:3, 3]
            T = dT @ T
        d, _ = tree.query(L, distance_upper_bound=0.05, workers=6)
        frac = float(np.mean(d < 0.01))
        score = -frac                                                # most live above-table points on the arm surface
        if score < top[0]:
            top = (score, T.copy(), frac)
    _, T, frac = top
    T_base_A = T.copy(); T_base_A[2, 3] += z_table
    return T_base_A @ T_A_cam, frac


def residual(L, M):
    d, _ = cKDTree(M).query(L, distance_upper_bound=0.5, workers=6)
    return np.minimum(d, 0.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--camera", choices=("d435", "ml2"), default="d435")
    ap.add_argument("--global-init", action="store_true", help="no first guess: find the camera from the table plane and the arm")
    ap.add_argument("--save", action="store_true", help="write camera_correction.json (used by ml2_policy_camera)")
    ap.add_argument("--table", action="store_true", help="finish with a joint fit of the arm AND the table plane (when little of the arm is in view)")
    ap.add_argument("--out", default="", help="also write this fit (gate or not) to this file, e.g. a start for multi_fit.py")
    ap.add_argument("--start", default="", help="start the fit from the correction in this file (a camera that was only nudged)")
    a = ap.parse_args()
    calib = json.loads((S.SCENE_DIR / "calibration.json").read_text())
    edge = float(calib["cube_edge_m"])
    table_cal = (np.array(calib["table"]["normal"], float), float(calib["table"]["offset_m"]))

    link = WsLink("ada", claim=False)
    st = link.state()
    q = np.array(st["q"], float)
    width = float(((st.get("gripper") or {}).get("width")) or 0.08)
    print(f"robot (read only): q = {np.round(q, 3).tolist()}, moving={st.get('moving')}", flush=True)
    if st.get("moving"):
        sys.exit("the robot is moving: registration needs it at rest")

    cam = make_camera(a.camera, use_correction=False)
    try:
        K = cam.cam.K_out
        arm = Franka(render=True, cube_edge=edge, K=cam.cam.K)
        frames = [cam.read() for _ in range(a.frames)]
        T_cam0 = cam.T_world_cam.copy()
        C_init = np.eye(4)
        if a.start:                                                  # refine a known calibration instead of searching from nothing
            C_init = np.array(json.load(open(a.start))["C_cam"], float)
            cam.C = C_init
            cam.T_rec_live = None                                    # (the Magic Leap fixes its world on the first frame: do it again with this C)
            frames = [cam.read() for _ in range(a.frames)]
            T_cam0 = cam.T_world_cam.copy()
            print(f"starting from the correction in {a.start}", flush=True)
        if a.global_init:
            Tcw = np.linalg.inv(T_cam0)
            Pc = np.concatenate([f[1][f[2]] for f in frames]) @ Tcw[:3, :3].T + Tcw[:3, 3]
            T_base_cam, frac = global_init(Pc, arm_model_points(arm, q, width))
            T_new = arm.T_world_base @ T_base_cam
            C_init = np.linalg.inv(cam.T_rec_rgb) @ T_new
            print(f"global initialisation: camera in the base frame at {np.round(T_base_cam[:3, 3], 3).tolist()} m; "
                  f"{100 * frac:.0f}% of the above-table points within 10 mm of the arm model", flush=True)
            cam.C = C_init
            frames = [cam.read() for _ in range(a.frames)]
            T_cam0 = cam.T_world_cam.copy()
        live = np.concatenate([f[1][f[2]] for f in frames])          # all live points (world, uncorrected)
        if len(live) > 200000:
            live = live[np.random.default_rng(1).choice(len(live), 200000, replace=False)]

        T_corr = np.eye(4)
        for outer in range(6):                                       # re-render at the corrected pose a few times
            T_cam = T_corr @ T_cam0
            arm.set_camera(T_cam)
            z_r = rendered_depth(arm, q, width)
            M = backproject(z_r, K, T_cam)
            near = cv2.dilate((z_r > 0).astype(np.uint8), np.ones((61, 61) if outer < 2 else (31, 31), np.uint8)) > 0
            L0 = np.concatenate([f[1][f[2] & near] for f in frames])
            rs_ = np.random.default_rng(0)                           # the D435 gives ~10x the points: subsample for speed
            if len(L0) > 12000:
                L0 = L0[rs_.choice(len(L0), 12000, replace=False)]
            if len(M) > 20000:
                M = M[rs_.choice(len(M), 20000, replace=False)]
            if outer == 0:
                before = residual(L0, M)
            L = L0 @ T_corr[:3, :3].T + T_corr[:3, 3]
            tree = cKDTree(M)
            for it in range(30):
                wide = 0.10 if outer == 0 else (0.06 if outer == 1 else 0.04)   # coarse first: the first guess can be cm off
                thr = wide if it < 8 else (0.02 if it < 18 else 0.012)
                d, idx = tree.query(L, distance_upper_bound=0.15, workers=6)
                idx = np.minimum(idx, len(M) - 1)                # no neighbour within the bound: d = inf, dropped by `keep`
                keep = d < thr
                if keep.sum() < 500:
                    break
                dT = kabsch(L[keep], M[idx[keep]])
                L = L @ dT[:3, :3].T + dT[:3, 3]
                T_corr = dT @ T_corr
                if np.linalg.norm(dT[:3, 3]) < 1e-5 and np.arccos(np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1, 1)) < 1e-5:
                    break
        if a.table:
            # ARM + TABLE. The arm alone leaves the camera free to tip a few degrees when little of it is in view
            # (2026-11-28: arm fit 5 mm, far end of the table 3-5 cm off its plane, cubes not found). So the last step
            # fits both: arm points to the arm model (3 equations each) and table points to the calibrated plane
            # (1 equation each), small rigid steps, far-off points trimmed.
            nt, dt_ = table_cal
            rs2 = np.random.default_rng(2)
            cand = live[rs2.choice(len(live), min(len(live), 60000), replace=False)]
            tree = cKDTree(M)
            for it in range(25):
                La = L0 @ T_corr[:3, :3].T + T_corr[:3, 3]
                dd, idx = tree.query(La, distance_upper_bound=0.05, workers=6)
                ka = dd < (0.02 if it < 8 else 0.012)
                idx = np.minimum(idx, len(M) - 1)
                Pt = cand @ T_corr[:3, :3].T + T_corr[:3, 3]
                h = Pt @ nt - dt_
                far_arm = cKDTree(M).query(Pt, distance_upper_bound=0.06, workers=6)[0] > 0.05
                kt = (np.abs(h) < (0.05 if it < 6 else 0.02 if it < 14 else 0.01)) & far_arm & (np.linalg.norm(Pt[:, [0, 2]], axis=1) > 0.15)
                if ka.sum() < 300 or kt.sum() < 2000:
                    break
                pa, ma, pt = La[ka], M[idx[ka]], Pt[kt]
                # residual after a small twist (w, v): p + w x p + v
                def skew_rows(P_):                             # d(w x p)/dw = -[p]x
                    Z = np.zeros(len(P_))
                    return np.stack([np.stack([Z, P_[:, 2], -P_[:, 1]], 1), np.stack([-P_[:, 2], Z, P_[:, 0]], 1), np.stack([P_[:, 1], -P_[:, 0], Z], 1)], 1)
                Ja = np.concatenate([skew_rows(pa), np.tile(np.eye(3), (len(pa), 1, 1))], 2).reshape(-1, 6)
                ra = (ma - pa).reshape(-1)
                wt = np.sqrt(3.0 * len(pa) / len(pt))          # the table as a whole weighs as much as the arm
                Jt = wt * np.concatenate([np.cross(pt, nt), np.tile(nt, (len(pt), 1))], 1)
                rt = wt * (dt_ - pt @ nt)
                xi = np.linalg.lstsq(np.vstack([Ja, Jt]), np.concatenate([ra, rt]), rcond=None)[0]
                dT = np.eye(4); dT[:3, :3] = cv2.Rodrigues(xi[:3])[0]; dT[:3, 3] = xi[3:]
                T_corr = dT @ T_corr
                if np.linalg.norm(xi[3:]) < 2e-5 and np.linalg.norm(xi[:3]) < 2e-5:
                    break
            L = L0 @ T_corr[:3, :3].T + T_corr[:3, 3]
            Pt = cand @ T_corr[:3, :3].T + T_corr[:3, 3]; h = Pt @ nt - dt_
            kt = (np.abs(h) < 0.02) & (np.linalg.norm(Pt[:, [0, 2]], axis=1) > 0.15)
            print(f"arm + table fit: table points now {1e3 * np.median(h[kt]):+.1f} mm from the calibrated plane (spread {1e3 * np.std(h[kt]):.1f} mm, {int(kt.sum())} points)", flush=True)
        after = residual(L, M)
        t_mm = 1e3 * np.linalg.norm(T_corr[:3, 3])
        r_deg = float(np.degrees(np.arccos(np.clip((np.trace(T_corr[:3, :3]) - 1) / 2, -1, 1))))
        T_cam = T_corr @ T_cam0
        C = C_init @ np.linalg.inv(T_cam0) @ T_corr @ T_cam0        # total correction in the camera frame
        print(f"camera correction: {t_mm:.1f} mm, {r_deg:.2f} deg  (camera frame: t = {np.round(1e3 * C[:3, 3], 1).tolist()} mm)", flush=True)
        print(f"arm fit: median distance live->model {1e3 * np.median(before):.1f} mm before, {1e3 * np.median(after):.1f} mm after "
              f"({len(L)} points; within 10 mm: {100 * np.mean(before < 0.01):.0f}% -> {100 * np.mean(after < 0.01):.0f}%)", flush=True)

        # --- table and cubes with the corrected pose (world = robot base turned +y up: height = world y)
        live_c = live @ T_corr[:3, :3].T + T_corr[:3, 3]
        arm_far = np.ones(len(live_c), bool)
        dm, _ = cKDTree(M).query(live_c, distance_upper_bound=0.05, workers=6)
        arm_far = dm > 0.03
        h = live_c[arm_far][:, 1]
        base_xy = np.linalg.norm(live_c[arm_far][:, [0, 2]], axis=1)
        sel = (h > table_cal[1] - 0.06) & (h < table_cal[1] + 0.06) & (base_xy > 0.15)   # away from the base plate
        hist, edges = np.histogram(h[sel], bins=120, range=(table_cal[1] - 0.06, table_cal[1] + 0.06))
        table_live = float(edges[np.argmax(hist)] + 0.0005)
        print(f"table height (base frame): {1e3 * table_live:+.1f} mm measured  | calibration {1e3 * table_cal[1]:+.1f} mm  "
              f"| franka_ctl table_z +0.0 mm   ({int(sel.sum())} points)", flush=True)
        cam.C = C                                                   # perceive the cubes with the corrected pose
        cam.T_rec_live = None
        trk = P.CubeTracker(edge, table=(table_cal[0], table_live), visible=P.image_visibility(T_cam, K, S.OUT_W, S.OUT_H))
        arm.set_camera(T_cam)
        excl = cv2.dilate((rendered_depth(arm, q, width) > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        far = np.eye(4); far[:3, 3] = 10.0
        Tc = None
        for _ in range(P.CONFIRM + 3):
            rgb, xyz, valid = cam.read()
            Tc = trk.update(xyz, valid, rgb, excl, far, width, False)
        for name in ("yellow", "blue"):
            if Tc[name] is None:
                print(f"cube {name}: not found", flush=True)
                continue
            p = Tc[name][:3, 3]
            print(f"cube {name}: base frame ({p[0]:+.3f}, {-p[2]:+.3f}, {p[1]:+.3f}) m, centre {1e3 * (p[1] - table_live):.1f} mm "
                  f"above the measured table (a resting cube: {1e3 * edge / 2:.1f})", flush=True)

        # With --global-init the refinement step starts from a random first guess, so its SIZE says nothing (the same
        # final pose was refused or accepted by chance, 2026-11-28); the fit itself decides there.
        ok = np.median(after) < np.median(before) and \
            ((np.median(after) < 0.012 and np.mean(after < 0.01) > 0.45) if a.global_init else (t_mm <= MAX_T_MM and r_deg <= MAX_R_DEG))
        if a.out:
            json.dump({"C_cam": C.tolist(), "median_after_mm": 1e3 * float(np.median(after)), "within10": float(np.mean(after < 0.01))}, open(a.out, "w"))
            print(f"wrote {a.out}", flush=True)
        if not ok:
            print("NOT SAVED: correction too large or not an improvement; check the headset seating", flush=True)
        elif a.save:
            out = {"C_cam": C.tolist(), "translation_mm": t_mm, "rotation_deg": r_deg,
                   "median_before_mm": 1e3 * float(np.median(before)), "median_after_mm": 1e3 * float(np.median(after)),
                   "table_height_base_m": table_live, "q": q.tolist(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            p = correction_path(a.camera)
            json.dump(out, open(p, "w"), indent=1)
            print(f"saved {p}", flush=True)
        else:
            print("(not saved; rerun with --save to use it)", flush=True)
    finally:
        cam.close()
        link.ws.close()
    os._exit(0)


if __name__ == "__main__":
    main()
