"""Nut pose in every frame of a nut_* trial: rest before the grasp, carried, dropped over the peg.

  grasp / release  from the jaw opening of the tracked handheld gripper, with the robust rules of the fast batches
                   (data_curation.stack.cubes: bridged marker gaps, contact referred to the opening HELD during the carry).
  rest A           the nut lies flat on the table: (x, y, yaw) fitted to the white mask (static white, gripper model
                   and skin excluded) in up to 12 frames before the grasp, top face at the measured height
                   (data_curation.nut.measure); median position, circular median yaw, IoU kept per frame.
  carried          rigid in the gripper from the grasp to the release: T(t) = T_grip(t) T_grip(g)^-1 A. (Refined
                   against the images by data_curation.nut.physics.)
  rest B           after the release the nut lies on the peg's base plate around the column. Fitted the same way as
                   rest A (top face at plate top + thickness) in frames after the release in which the nut is seen;
                   otherwise the carried pose at the release, set down on the plate. The column must pass through the
                   hole: the centre is clamped to within (hole - column) / 2 of the column axis in the nut frame.
Written in the cube stage's file format (cubes.npz / cubes.json, "yellow" = nut, "blue" = peg) so that
data_curation.stack.episode runs unchanged.

    ML2_STACK_BATCH=nut python -m data_curation.nut.track [trials]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from data_curation import config as C
from data_curation.dataset import Trial
from data_curation.nut import geometry as G
from data_curation.nut.measure import fit_nut_pose, setup, static_white, white_obs
from data_curation.stack import common as S
from data_curation.stack.cubes import closed_state, jaw_gap_mm

STILL = 0.006
CONTACT = 4.0
FAR = 0.10              # m, gripper TCP to nut centre for a clean rest view


def detect(grip, n):
    """Grasp frame g0, release frame r_c, released flag, jaw info (same rules as data_curation.stack.cubes for the fast batches)."""
    tcp = grip["tcp_world"]
    gap = jaw_gap_mm(grip)
    ok_ = np.isfinite(gap)
    if ok_.sum() >= 2:
        idx = np.arange(len(gap))
        filled = np.interp(idx, idx[ok_], gap[ok_])
        run_ = np.zeros(len(gap), int)
        k = 0
        while k < len(gap):
            if ok_[k]:
                k += 1
                continue
            j = k
            while j < len(gap) and not ok_[j]:
                j += 1
            run_[k:j] = j - k
            k = j
        gap = np.where(ok_ | (run_ <= 12), filled, gap)
    closed, thr, g_lo, g_hi = closed_state(gap)
    mid = 0.5 * (g_lo + g_hi)
    below = np.where(np.isfinite(gap), gap, g_hi) < mid
    run = np.convolve(below.astype(int), np.ones(5, int), "valid") == 5
    if not run.any():
        raise RuntimeError("no grasp found (the jaw never closes)")
    t_mid = int(np.flatnonzero(run)[0])
    g0 = t_mid
    while g0 + 1 < n and below[g0 + 1] and np.isfinite(tcp[g0 + 1, 0]) and np.linalg.norm(tcp[g0 + 1] - tcp[t_mid]) < STILL:
        g0 += 1
    after = np.flatnonzero(~below[g0:])
    r0 = int(g0 + after[0] - 1) if len(after) else n - 1
    gfin = np.where(np.isfinite(gap), gap, g_hi)
    hold = float(np.percentile(gfin[g0:r0 + 1], 75)) - 2.0
    touch = np.flatnonzero(gfin[g0:r0 + 1] <= hold + CONTACT) + g0
    r_c = int(touch[-1]) if len(touch) else r0
    free = np.flatnonzero(gfin[r_c + 1:] > hold + CONTACT + 6.0) + r_c + 1
    released = bool(len(free) >= 3)
    if not released:
        free = np.flatnonzero(gfin[r_c + 1:] > hold + CONTACT + 2.0) + r_c + 1
        released = bool(len(free) >= 2)
    jaw = {"threshold_mm": thr, "closed_mm": g_lo, "open_mm": g_hi, "held_mm": hold + 2.0}
    return t_mid, g0, r_c, released, free, gap, closed, jaw


def circ_median(a):
    return float(np.arctan2(np.median(np.sin(a)), np.median(np.cos(a))))


def clamp_on_peg(T, geo, peg, T_peg):
    """Nut pose with the peg column inside the hole: the column axis must be within (hole - col)/2 of the nut centre
    along both nut axes. Returns the clamped pose and the distance moved (m)."""
    rel = np.linalg.inv(T) @ T_peg
    lim = max((geo.hole - peg.col) / 2, 0.0)
    c = np.clip(rel[:2, 3], -lim, lim)
    d = rel[:2, 3] - c
    out = T.copy()
    out[:3, 3] += out[:3, :3] @ np.r_[d, 0.0]
    return out, float(np.linalg.norm(d))


def process(name, ctx, verbose=True):
    sc, Twb, Tbw, Tc = ctx["sc"], ctx["Twb"], ctx["Tbw"], ctx["Tc"]
    geo, peg, oj = ctx["geo"], ctx["peg"], ctx["oj"]
    z_top, zt = oj["nut_top_base_m"], oj["z_table_base_m"]
    T_peg_b = np.array(oj["T_base_peg"])
    tr = Trial.open(name)
    grip = dict(np.load(C.PROCESSED_DIR / name / "gripper.npz"))
    n = tr.n
    t_mid, g0, r_c, released, free, gap, closed, jaw = detect(grip, n)
    Tg = grip["T_world_gripper"]
    tcp_b = (Tbw[:3, :3] @ grip["tcp_world"].T).T + Tbw[:3, 3]
    uniq = np.r_[True, np.diff(tr.depth_t) > 0]
    # ---- rest A
    cand = [i for i in range(0, t_mid) if grip["base_ok"][i]]
    fits, prev = [], None
    for i in cand[:: max(1, len(cand) // 12)][:12]:
        f, w, ex = white_obs(tr, i, sc, grip, ctx["model"], ctx["static"])
        if w.sum() < 400:
            continue
        p, iou = fit_nut_pose(geo, z_top, w, ex, Tc, init=prev)
        if prev is None or iou < 0.9:          # first frame / poor warm start: global search
            p2, iou2 = fit_nut_pose(geo, z_top, w, ex, Tc)
            if iou2 > iou:
                p, iou = p2, iou2
        far = np.linalg.norm(tcp_b[i, :2] - p[:2]) > FAR if np.isfinite(tcp_b[i, 0]) else True
        fits.append((i, p, iou, far))
        prev = p
    good = [x for x in fits if x[2] > 0.85 and x[3]] or [x for x in fits if x[2] > 0.8]
    if not good:
        raise RuntimeError(f"nut not measurable before the grasp ({len(fits)} fits, best IoU {max([x[2] for x in fits], default=0):.2f})")
    P = np.array([x[1] for x in good])
    A_b = G.yaw_pose(np.median(P[:, 0]), np.median(P[:, 1]), z_top - geo.thick / 2, circ_median(P[:, 2]))
    spreadA = 1e3 * 1.4826 * np.median(np.abs(P[:, :2] - np.median(P[:, :2], 0)), 0)
    A = Twb @ A_b
    # ---- carried (rigid from the grasp frame)
    Gc = np.linalg.inv(Tg[g0]) @ A
    Ty = np.repeat(A[None], n, 0)
    ok = grip["base_ok"].astype(bool)
    for i in range(g0, r_c + 1):
        Ty[i] = Tg[i] @ Gc if ok[i] else Ty[i - 1]
    carried_end_b = Tbw @ Ty[r_c]
    # ---- rest B: on the base plate around the column
    plate_top = zt + peg.plate_t
    zB_top = plate_top + geo.thick
    fitsB, prev = [], None
    yaw_c = G.yaw_of(carried_end_b)
    for i in [int(i) for i in free][-12:]:
        if not grip["base_ok"][i]:
            continue
        f, w, ex = white_obs(tr, i, sc, grip, ctx["model"], ctx["static"])
        if w.sum() < 300:
            continue
        p, iou = fit_nut_pose(geo, zB_top, w, ex, Tc, init=prev) if prev is not None else (None, 0.0)
        if iou < 0.9:                          # first frame / poor warm start: global search (the nut turns while it slides down)
            p2, iou2 = fit_nut_pose(geo, zB_top, w, ex, Tc)
            if iou2 > iou:
                p, iou = p2, iou2
        fitsB.append((i, p, iou))
        prev = p
    goodB = [x for x in fitsB if x[2] > 0.8]
    if goodB:
        P = np.array([x[1] for x in goodB])
        B_b = G.yaw_pose(np.median(P[:, 0]), np.median(P[:, 1]), zB_top - geo.thick / 2, circ_median(P[:, 2]))
        srcB = f"fitted in {len(goodB)} frames after the release"
    else:
        B_b = G.yaw_pose(carried_end_b[0, 3], carried_end_b[1, 3], zB_top - geo.thick / 2, yaw_c)
        srcB = "carried pose at the release, set down on the plate"
    B_b, clamp = clamp_on_peg(B_b, geo, peg, T_peg_b)
    B = Twb @ B_b
    dB = B_b[:3, 3] - carried_end_b[:3, 3]
    yaw_err = np.degrees(np.angle(np.exp(1j * (G.yaw_of(B_b) - yaw_c))))
    # NO residual spreading over the carry (unlike the cube stage): the demonstrators let go of the nut with the column
    # already through the hole, up to ~20 cm above the plate, and it slides down. The carry stays rigid; the fall after
    # the release is modelled on the episode grid by data_curation.nut.physics.
    Ty[r_c + 1:] = B
    T_peg = Twb @ T_peg_b
    state = np.zeros(n, np.int8); state[g0:r_c + 1] = 1; state[r_c + 1:] = 2
    rel = np.linalg.inv(B_b) @ T_peg_b
    info = {"frames": n, "unique_depth_frames": int(uniq.sum()), "jaw": jaw, "grasp_frame": g0, "release_frame": r_c, "t_mid": t_mid,
            "released": released, "complete": bool(released), "t_grasp_s": float(tr.t[g0]), "t_release_s": float(tr.t[r_c]),
            "rest_A": {"frames": len(good), "iou_median": float(np.median([x[2] for x in good])), "spread_mm": spreadA.tolist()},
            "rest_B": {"source": srcB, "frames": len(goodB), "iou_median": float(np.median([x[2] for x in goodB])) if goodB else None,
                       "clamped_onto_peg_mm": 1e3 * clamp},
            "carried_vs_B_mm": float(1e3 * np.linalg.norm(dB)), "drop_height_mm": float(1e3 * (carried_end_b[2, 3] - B_b[2, 3])), "carried_vs_B_xy_mm": float(1e3 * np.linalg.norm(dB[:2])), "carried_vs_B_yaw_deg": float(yaw_err),
            "nut_on_peg": {"centre_offset_mm": (1e3 * rel[:2, 3]).tolist(), "limit_mm": 1e3 * (geo.hole - peg.col) / 2},
            "nut_moved_m": float(np.linalg.norm(B[:3, 3] - A[:3, 3])), "edge_used_m": geo.thick}
    d = C.PROCESSED_DIR / name
    np.savez_compressed(d / "cubes.npz", T_world_yellow=Ty, T_world_blue=np.repeat(T_peg[None], n, 0), state=state, gap_mm=gap, closed=closed,
                        edge=geo.thick, A=A, B=B, T_blue=T_peg, G=Gc, corr_pos=np.zeros(3), corr_rotvec=np.zeros(3), g=g0, r=r_c,
                        tcp_base=tcp_b)
    (d / "cubes.json").write_text(json.dumps(info, indent=1))
    if verbose:
        print(f"{name}: grasp f{g0} ({info['t_grasp_s']:.2f}s) release f{r_c} ({info['t_release_s']:.2f}s) of {n} | jaw open {jaw['open_mm']:.0f} "
              f"closed {jaw['closed_mm']:.0f} held {jaw['held_mm']:.0f} mm | rest A {len(good)} fr IoU {info['rest_A']['iou_median']:.3f} spread "
              f"{np.round(spreadA, 1)} mm | B: {srcB}, drop {info['drop_height_mm']:.0f} mm, xy {info['carried_vs_B_xy_mm']:.0f} mm, yaw {yaw_err:.0f} deg, clamp {1e3 * clamp:.0f} mm"
              + ("" if released else "  [NOT RELEASED]"), flush=True)
    return info


def context():
    sc, Twb, Tbw, Tc = setup()
    geo, peg, oj = G.load()
    return dict(sc=sc, Twb=Twb, Tbw=Tbw, Tc=Tc, geo=geo, peg=peg, oj=oj, model=S.gripper_model(), static=static_white(sc))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trials", nargs="*")
    args = ap.parse_args()
    ctx = context()
    for name in args.trials or S.stack_trials():
        try:
            process(name, ctx)
        except Exception as ex:
            import traceback
            print(f"{name}: FAILED {ex}\n{traceback.format_exc()[-400:]}", flush=True)
            (C.PROCESSED_DIR / name / "cubes.json").write_text(json.dumps({"failed": str(ex)}))


if __name__ == "__main__":
    main()
