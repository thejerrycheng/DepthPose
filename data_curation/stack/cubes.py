"""6-DoF poses of the yellow (moved) and blue (base) cube in every frame of a stack_* trial.

Measurement (one frame, one cube). The cube's HSV mask on the depth-registered RGB is dilated (the
top face is over-exposed to near-white and fails the colour test), intersected with confident depth
(AB >= AB_MIN, no flying pixels, not on the tracked gripper) and height-gated at the lowest coloured
point; the largest cluster is the cube. Its top face (points within TOP_BAND of the 98th height
percentile) gives the pose: centre and yaw from the minimum-area rectangle in the horizontal plane,
height = top - L/2. The cube is taken upright (rotation about world +y only) whenever it rests.

Episode logic (state machine, no per-frame ICP while the hand occludes the cube):
  rest A     median of the measurements before the gripper comes within FAR of the cube
  carried    from the grasp frame g (jaws closing on the standing cube, gripper still) to the release
             frame r (last frame the jaws still touch the cube): rigidly attached,
             T(t) = T_grip(t) T_grip(g)^-1 A
  rest B     median of the measurements after release once the gripper is FAR again
The blue cube keeps its rest-A pose (it is not handled). Checks written to cubes.json: carried-pose
vs. measured rest-B (independent, tests tracking + rigidity), stack offsets, measurement scatter.

    python -m data_curation.stack.cubes [trials]     # -> data/processed/<trial>/cubes.npz + cubes.json
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from data_curation import config as C
from data_curation.dataset import RAYS, Trial, range_to_z, transform, valid_depth_mask
from data_curation.reconstruct import flying_pixel_mask, register_color
from data_curation.stack import common as S

AB_MIN = 50.0
DILATE = 11            # px on the depth grid around the colour mask
TOP_BAND = 0.006       # m
MIN_PTS = 120
FAR, NEAR = 0.13, 0.07  # m, TCP-to-cube distances
STILL = 0.006          # m, gripper displacement that ends the closing-on-the-cube phase
CONTACT = 4.0          # mm above the closed plateau: the jaws still touch the cube
NAMES = ("yellow", "blue")


def measure(trial, i, name, scene, grip, model):
    """Top-face measurement of one cube in frame i: dict(centre_top(3), yaw, size(2), n, n_top) or None."""
    rng = trial.depth(i)
    z = np.where(valid_depth_mask(rng), range_to_z(rng), 0).astype(np.float32)
    col, inside = register_color(trial, i, z, scene["T_world_depth"])
    strict = S.colour_mask(col, name) & inside & (z > 0)
    if strict.sum() < 60:
        return None
    m = cv2.dilate(strict.astype(np.uint8), np.ones((DILATE, DILATE), np.uint8)) > 0
    m &= (z > 0) & (trial.ab(i) > AB_MIN) & flying_pixel_mask(z, 0.03)
    T = scene["T_world_depth"]
    P = transform(T, RAYS[m] * z[m][:, None])
    if grip["base_ok"][i] and len(P):
        # drop points on the gripper itself: within 8 mm (3D) of its surface model. Only the rigid core
        # (CAD x < 0.115 m) is used: further out the model is the holding hand, which is absent while the
        # gripper is parked, and a 2D mask of it hides a cube that merely stands next to the gripper.
        core = model[model[:, 0] < 0.115]
        dmin, _ = cKDTree(transform(grip["T_world_gripper"][i], core)).query(P, distance_upper_bound=0.008)
        P = P[~np.isfinite(dmin)]
    Ps = transform(T, RAYS[strict & m] * z[strict & m][:, None])
    if len(Ps) < 40:
        return None
    lab = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Ps)).cluster_dbscan(eps=0.012, min_points=8))
    if not (lab >= 0).any():
        return None
    Ps = Ps[lab == np.bincount(lab[lab >= 0]).argmax()]
    c = np.median(Ps, axis=0)
    keep = (np.linalg.norm((P - c)[:, [0, 2]], axis=1) < 0.06) & (P[:, 1] > np.percentile(Ps[:, 1], 3) - 0.003) & (P[:, 1] < c[1] + 0.08)
    P = P[keep]
    if len(P) < MIN_PTS:
        return None
    top = np.percentile(P[:, 1], 98)
    F = P[P[:, 1] > top - TOP_BAND]
    if len(F) < 40:
        return None
    (cx, cz), (w, h), ang = cv2.minAreaRect(F[:, [0, 2]].astype(np.float32))
    # yaw about world +y of the cube x axis, folded to [-45, 45) deg (4-fold symmetry)
    yaw = (np.radians(ang) + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return {"centre_top": np.array([cx, float(np.median(F[:, 1])), cz]), "yaw": -yaw, "size": (min(w, h), max(w, h)),
            "n": len(P), "n_top": len(F), "bottom": float(np.percentile(P[:, 1], 2))}


def pose(centre, yaw):
    """Upright cube pose: rotation about world +y by yaw."""
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    T[:3, 3] = centre
    return T


def circ_median(yaws):
    """Median of 90-degree-periodic angles."""
    a = np.asarray(yaws) * 4
    m = np.arctan2(np.median(np.sin(a)), np.median(np.cos(a))) / 4
    return float(m)


def rest_pose(meas, frames, edge):
    """Median upright pose over `frames` (those with a measurement); returns T, stats."""
    ms = [meas[i] for i in frames if meas[i] is not None and 0.022 < meas[i]["size"][0] and meas[i]["size"][1] < 0.060]   # top face looks like the cube
    if len(ms) < 3:
        return None, {"n": len(ms)}
    ct = np.array([m["centre_top"] for m in ms])
    c = np.median(ct, axis=0)
    yaw = circ_median([m["yaw"] for m in ms])
    T = pose(c - np.array([0, edge / 2, 0]), yaw)
    return T, {"n": len(ms), "centre_scatter_mm": (1e3 * 1.4826 * np.median(np.abs(ct - c), axis=0)).tolist(),
               "top_face_mm": (1e3 * np.median([m["size"] for m in ms], axis=0)).tolist(),
               "top_minus_bottom_mm": float(1e3 * np.median([m["centre_top"][1] - m["bottom"] for m in ms]))}


def jaw_gap_mm(grip):
    """Jaw opening from the finger markers: both jaws slide symmetrically by x_offset from the centre."""
    return 2e3 * grip["finger_x_offset"]


def closed_state(gap, margin=3.0):
    """Jaw 'holding' state: within `margin` mm of the trial's closed plateau (the jaws rest on the cube,
    so the plateau equals the cube width). A halfway threshold fires while the jaws are still closing
    and the gripper is still moving relative to the cube (measured: 6 cm error at release), so contact
    is defined at the plateau instead. Hysteresis of 1 mm."""
    g = np.where(np.isfinite(gap), gap, np.nanmax(gap))
    lo, hi = np.percentile(g, 3), np.percentile(g, 97)
    thr = lo + margin
    closed, s = np.zeros(len(g), bool), False
    for i, v in enumerate(g):
        s = (v < thr + 1.0) if s else (v < thr)
        closed[i] = s
    return closed, float(thr), float(lo), float(hi)


def process(name, edge=None, verbose=True):
    scene = S.load_scene()
    model = S.gripper_model()
    tr = Trial.open(name)
    grip = dict(np.load(C.PROCESSED_DIR / name / "gripper.npz"))
    n = tr.n
    # unique depth frames only (the recorder repeats depth frames to follow the faster RGB stream)
    uniq = np.r_[True, np.diff(tr.depth_t) > 0]
    meas = {c: [None] * n for c in NAMES}
    last = {c: None for c in NAMES}
    for i in range(n):
        for c in NAMES:
            if uniq[i]:
                last[c] = None if (c == "blue" and S.VIRTUAL_ANCHOR) else measure(tr, i, c, scene, grip, model)
            meas[c][i] = last[c]
    tcp = grip["tcp_world"]
    gap = jaw_gap_mm(grip)
    if S.ROBUST_RELEASE and np.isfinite(gap).sum() >= 2:
        # A frame in which the finger markers were not found has no opening. Below, a missing value counts as "fully
        # open", which ended the carry at the first such frame (pp_021: one missing frame 17 frames after the grasp).
        # Short gaps are bridged by linear interpolation (the opening cannot jump within one frame). Applied to the
        # second batch only: the stack batch's curation is frozen.
        ok_ = np.isfinite(gap)
        idx = np.arange(len(gap))
        filled = np.interp(idx, idx[ok_], gap[ok_])
        run_ = np.zeros(len(gap), int)                 # length of the missing run each frame belongs to
        k_ = 0
        while k_ < len(gap):
            if ok_[k_]:
                k_ += 1; continue
            j_ = k_
            while j_ < len(gap) and not ok_[j_]:
                j_ += 1
            run_[k_:j_] = j_ - k_
            k_ = j_
        gap = np.where(ok_ | (run_ <= 12), filled, gap)   # up to 12 frames (~0.3 s)
    closed, thr, g_lo, g_hi = closed_state(gap)
    info = {"frames": n, "unique_depth_frames": int(uniq.sum()), "jaw": {"threshold_mm": thr, "closed_mm": g_lo, "open_mm": g_hi}}
    e = edge or 0.05
    Tg = grip["T_world_gripper"]
    ok = grip["base_ok"].astype(bool)
    # Grasp frame g0. The jaws keep squeezing by a few mm while the cube is already being lifted (compliant
    # fingers), so "gap on its closed plateau" fires late - in 16 of 55 trials after the cube had left the
    # table (v2 of this stage). Instead: t_mid = the jaw gap first drops below the open/closed midpoint
    # for >= 5 frames (the close command), and g0 = the last frame after it at which the gripper is still
    # where it was at t_mid (within STILL): it closes on the standing cube, then lifts.
    mid = 0.5 * (g_lo + g_hi)
    below = np.where(np.isfinite(gap), gap, g_hi) < mid
    run = np.convolve(below.astype(int), np.ones(5, int), "valid") == 5
    if not run.any():
        raise RuntimeError(f"{name}: no grasp found (the jaw never closes)")
    t_mid = int(np.flatnonzero(run)[0])
    g0 = t_mid
    while g0 + 1 < n and below[g0 + 1] and np.isfinite(tcp[g0 + 1, 0]) and np.linalg.norm(tcp[g0 + 1] - tcp[t_mid]) < STILL:
        g0 += 1
    after = np.flatnonzero(~below[g0:])
    r0 = int(g0 + after[0] - 1) if len(after) else n - 1
    # release = the jaws leave the cube (gap more than CONTACT above the closed plateau), NOT the gap passing
    # the open/closed midpoint: a recording that stops while the jaws are still opening (stack_001: gap 62 of
    # 83 mm at the last frame, cube already standing on the blue one) never reaches the midpoint and was
    # wrongly treated as "never released", with an invented end pose.
    gfin0 = np.where(np.isfinite(gap), gap, g_hi)
    hold = g_lo
    if S.ROBUST_RELEASE:
        # Second batch (fast demonstrations, 2-4 s): the grip relaxes while the cube is carried and the measured
        # opening creeps 4-6 mm above its tightest value long before the jaws open (pp_021: 43 mm at the grasp,
        # 47-48 mm for the rest of the carry, then 56-60 mm). Measured from the tightest value, "contact lost"
        # fired 17 frames after the grasp, 76 mm above the table. Contact is therefore referred to the level the
        # opening HELD while the cube was carried (75th percentile between the grasp and the opening motion).
        # The stack batch keeps the original rule (its plateau is flat; its curation is frozen).
        hold = float(np.percentile(gfin0[g0:r0 + 1], 75)) - 2.0
    touch0 = np.flatnonzero(gfin0[g0:r0 + 1] <= hold + CONTACT) + g0
    r_c = int(touch0[-1]) if len(touch0) else r0
    free = np.flatnonzero(gfin0[r_c + 1:] > hold + CONTACT + 6.0) + r_c + 1          # frames with the cube clearly let go
    released = bool(len(free) >= 3)
    if S.ROBUST_RELEASE and not released:
        # Fast batches: many recordings stop with the jaws only part-way open (51-59 mm around a 41.5 mm cube): the cube
        # IS free. 2 mm of clearance beyond the contact level, in two frames, counts as released.
        free = np.flatnonzero(gfin0[r_c + 1:] > hold + CONTACT + 2.0) + r_c + 1
        released = bool(len(free) >= 2)
    Yc = np.array([m["centre_top"] if m is not None else [np.nan] * 3 for m in meas["yellow"]])
    # rest A: the cube must stand where the jaws closed on it. Measurements before the grasp count only
    # if they lie within 6 cm of the nominal grasp point at t_mid (rejects skin / brass false positives and a
    # pre-reset pose) and were taken with the gripper away; the latest 30 are used.
    gp0 = (Tg[t_mid] @ np.r_[0.0, 0.13, 0.05, 1.0])[:3]
    at_grasp = lambda i: np.isfinite(Yc[i, 0]) and np.linalg.norm(Yc[i] - gp0) < 0.06
    pre = [i for i in range(t_mid) if at_grasp(i) and np.isfinite(tcp[i, 0]) and np.linalg.norm(tcp[i] - Yc[i]) > FAR][-30:]
    A, stA = rest_pose(meas["yellow"], pre, e)
    if A is None:                                   # gripper starts close: any consistent measurement before the grasp
        A, stA = rest_pose(meas["yellow"], [i for i in range(max(t_mid - 5, 1)) if at_grasp(i)][-30:], e)
    cal = S.SCENE_DIR / "calibration.json"
    if A is None and cal.exists():
        # cube not visible before the grasp (outside the depth image): place it under the closed jaws, upright on the table
        cj = json.loads(cal.read_text())
        c = (Tg[g0] @ np.r_[cj["grasp_point_cad_m"], 1.0])[:3]
        nrm, offs = np.array(cj["table"]["normal"]), cj["table"]["offset_m"]
        c = c - (c @ nrm - offs - e / 2) * nrm
        A, stA = pose(c, -np.arctan2(Tg[g0][2, 0], Tg[g0][0, 0])), {"n": 0, "inferred": "from the grasp (cube not measurable before it)"}
    if A is None:
        raise RuntimeError(f"{name}: yellow cube not measurable before the grasp")
    start = 0
    Bc = np.array([m["centre_top"] if m is not None else [np.nan] * 3 for m in meas["blue"]])
    bluepre = [i for i in range(start, g0) if np.isfinite(Bc[i, 0]) and np.isfinite(tcp[i, 0]) and np.linalg.norm(tcp[i] - Bc[i]) > NEAR]
    if S.VIRTUAL_ANCHOR:                            # no blue cube: the anchor is the mark on the table (see common.VIRTUAL_ANCHOR)
        ty = float(A[1, 3] - e / 2)                 # table height where the yellow cube stood
        X = S.target_world(ty)
        Bl, stBl = pose(np.array([X[0], ty - e / 2, X[2]]), 0.0), {"n": 0, "virtual": True, "target_px": S.target_pixel().tolist(), "target_world_m": X.tolist()}
    else:
        Bl, stBl = rest_pose(meas["blue"], bluepre[-60:], e)
        if Bl is None:
            Bl, stBl = rest_pose(meas["blue"], [i for i in range(start, g0) if np.isfinite(Bc[i, 0])], e)
        if Bl is None and S.ROBUST_RELEASE:
            # PRIOR: the blue cube never moves during a demonstration. So it does not have to be seen before the grasp:
            # every frame of the episode in which it is measured counts (horizontal position; its height is the table's,
            # because once the yellow cube stands on it the top face measured is the yellow one's).
            anyf = [i for i in range(n) if np.isfinite(Bc[i, 0])]
            if len(anyf) >= 3:
                c = np.median(Bc[anyf], axis=0)
                yaws = [meas["blue"][i]["yaw"] for i in anyf]
                Bl = pose(np.array([c[0], float(A[1, 3]), c[2]]), circ_median(yaws))
                stBl = {"n": len(anyf), "source": "all frames of the episode (static prior); height from the table"}
        if Bl is None:
            raise RuntimeError(f"{name}: blue cube not measurable in any frame")
    # rest B: measured after the jaw has re-opened and the gripper has left
    # after release the cube is measurable as soon as the jaws are open again (the gripper itself is
    # masked by its surface model), not only once the gripper is FAR: many demonstrations end with
    # the open gripper still hovering over the stack
    # ... and, like rest A, only measurements where the cube must be: within 6 cm of where the gripper set it
    # down (rejects skin and gripper pixels that pass the yellow test while the hand hovers over the stack)
    c_rel = (Tg[r_c] @ np.linalg.inv(Tg[g0]) @ A)[:3, 3] + np.array([0, e / 2, 0])
    post = [int(i) for i in free if np.isfinite(tcp[i, 0]) and np.isfinite(Yc[i, 0]) and np.linalg.norm(Yc[i] - c_rel) < 0.06]
    B, stB = rest_pose(meas["yellow"], post, e) if released else (None, {"n": 0})
    # Attachment interval from the jaws alone. g = the last frame at which the gripper is still where it
    # closed (the cube cannot have moved yet). r = the last frame at which the gap is still within CONTACT
    # of the closed plateau, i.e. the jaws still touch the cube; one frame later they have let go.
    # (v3 searched g and r jointly for the pair that maps rest A onto rest B best. With two free instants
    # that fit can be satisfied by a wrong pair: replaying stack_004 in the physics twin showed a release
    # 0.5 s late, the cube following the retreating hand, and the grasp point 3 cm off the cube.)
    # The A -> B consistency is now only REPORTED: it is an independent check again.
    gfin = np.where(np.isfinite(gap), gap, g_hi)
    g = g0
    r = r_c
    search = None
    if B is not None:
        Tcb = Tg[r] @ np.linalg.inv(Tg[g]) @ A
        search = {"g_jaw": g0, "r_jaw": r0, "g": g, "r": r, "residual_pos_mm": float(1e3 * np.linalg.norm(Tcb[:3, 3] - B[:3, 3])),
                  "residual_tilt_deg": float(np.degrees(np.arccos(np.clip(Tcb[1, 1], -1, 1)))), "method": "jaw contact (not fitted)"}
    G = np.linalg.inv(Tg[g]) @ A                   # cube in the gripper CAD frame while held
    Ty = np.repeat(A[None], n, 0)
    for i in range(g, r + 1):
        Ty[i] = Tg[i] @ G if ok[i] else Ty[i - 1]
    carried_end = Ty[r].copy()
    dp_vec, dR = np.zeros(3), np.zeros(3)
    if B is None:
        yaw = np.arctan2(carried_end[0, 2], carried_end[0, 0])
        B, stB = pose(carried_end[:3, 3], yaw), {"n": 0, "fallback": "carried pose at the last held frame"}
    else:
        # spread the small residual over the carry so the trajectory is continuous: exact at g (A) and r (B)
        from scipy.spatial.transform import Rotation as Rot
        Rb = B[:3, :3]
        cand = [Rb @ Rot.from_euler("y", k * 90, degrees=True).as_matrix() for k in range(4)]     # 4-fold symmetry
        Rb = min(cand, key=lambda R: np.arccos(np.clip((np.trace(carried_end[:3, :3].T @ R) - 1) / 2, -1, 1)))
        dR = Rot.from_matrix(Rb @ carried_end[:3, :3].T).as_rotvec()
        dp_vec = B[:3, 3] - carried_end[:3, 3]
        for i in range(g, r + 1):
            a = (i - g) / max(r - g, 1)
            a = a * a * (3 - 2 * a)
            c = Ty[i][:3, 3].copy()
            Ty[i][:3, :3] = Rot.from_rotvec(a * dR).as_matrix() @ Ty[i][:3, :3]
            Ty[i][:3, 3] = c + a * dp_vec
        B = B.copy(); B[:3, :3] = Rb
    Ty[r + 1:] = B
    state = np.zeros(n, np.int8); state[g:r + 1] = 1; state[r + 1:] = 2
    tilt = np.degrees(np.arccos(np.clip(carried_end[1, 1], -1, 1)))
    dB = B[:3, 3] - carried_end[:3, 3]
    off = B[:3, 3] - Bl[:3, 3]
    info |= {"grasp_frame": g, "release_frame": r, "released": released, "complete": bool(released and (stB.get("n", 0) >= 3 or S.ROBUST_RELEASE)),   # single-cube batch: the recordings stop ~0.4 s after the release, too early to measure the cube at rest; the end pose is the carried pose at the release, settled on the table by data_curation.stack.physics
             "rest_B_measured": bool(stB.get("n", 0) >= 3), "attachment_search": search, "t_grasp_s": float(tr.t[g]), "t_release_s": float(tr.t[r]),
             "yellow_rest_A": stA, "yellow_rest_B": stB, "blue_rest": stBl,
             "grasp_point_cad_m": G[:3, 3].tolist(),
             "carried_vs_measured_B_mm": (1e3 * dB).tolist(), "carried_vs_measured_B_norm_mm": float(1e3 * np.linalg.norm(dB)),
             "carried_tilt_at_release_deg": float(tilt),
             "yellow_moved_m": float(np.linalg.norm(B[:3, 3] - A[:3, 3])),
             "stack_offset_mm": {"horizontal": float(1e3 * np.linalg.norm(off[[0, 2]])), "vertical": float(1e3 * off[1])},
             "start_separation_m": float(np.linalg.norm((A[:3, 3] - Bl[:3, 3])[[0, 2]])),
             "table_y_under_yellow_m": float(A[1, 3] - e / 2), "table_y_under_blue_m": float(Bl[1, 3] - e / 2),
             "edge_used_m": e}
    d = C.PROCESSED_DIR / name
    np.savez_compressed(d / "cubes.npz", T_world_yellow=Ty, T_world_blue=np.repeat(Bl[None], n, 0), state=state,
                        gap_mm=gap, closed=closed, edge=e,
                        A=A, B=B, T_blue=Bl, G=G, corr_pos=dp_vec, corr_rotvec=dR, g=g, r=r)
    (d / "cubes.json").write_text(json.dumps(info, indent=1))
    if verbose:
        print(f"{name}: grasp f{g} ({info['t_grasp_s']:.2f}s) release f{r} ({info['t_release_s']:.2f}s) | jaw open {g_hi:.0f} closed {g_lo:.0f} mm | "
              f"top face Y {np.round(stA.get('top_face_mm', [0, 0]), 1)} B {np.round(stBl.get('top_face_mm', [0, 0]), 1)} mm | "
              f"carried->measured {info['carried_vs_measured_B_norm_mm']:.1f} mm, tilt {tilt:.1f} deg | stack offset h {info['stack_offset_mm']['horizontal']:.1f} "
              f"v {info['stack_offset_mm']['vertical']:.1f} mm | grasp pt CAD {np.round(1e3 * G[:3, 3], 1)}", flush=True)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trials", nargs="*")
    ap.add_argument("--edge", type=float, help="cube edge (m); default: scene.json cube_edge_m, else 0.05")
    args = ap.parse_args()
    sc = json.loads((S.SCENE_DIR / "scene.json").read_text())
    edge = args.edge or sc.get("cube_edge_m")
    for name in args.trials or S.stack_trials():
        try:
            process(name, edge)
        except Exception as ex:                      # keep going: a failed trial is reported, not fatal
            print(f"{name}: FAILED {ex}", flush=True)
            (C.PROCESSED_DIR / name / "cubes.json").write_text(json.dumps({"failed": str(ex)}))


if __name__ == "__main__":
    main()
