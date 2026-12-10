"""Nut episode -> physically consistent robot demonstration (counterpart of data_curation.stack.sync + data_curation.stack.physics).

Everything in the ROBOT BASE frame (z = table normal).

Nut
  rest A     flat on the table (data_curation.nut.track), unchanged.
  carried    rigid in the hand: O = T_hand(kg)^-1 A. Checked against the images: the predicted silhouette is shifted
             over the white pixels (gripper model, skin and peg excluded) and the best integer shift (IoU) per carried
             frame is fitted as e(u) = a + b u over the carry (robust); the carried trajectory is moved by that fit
             parallel to the image plane only if it raises the median IoU (it is otherwise only reported).
  fall       the demonstrators let go with the column through the hole, ~20 cm above the plate: after the release the
             nut falls along the column, z(t) = z_r - g t^2 / 2 down to the rest height on the plate, while its
             horizontal position and orientation move (smoothstep) to the fitted rest pose B.
  rest B     on the base plate around the column (data_curation.nut.track; the column is inside the hole in every trial).
Hand
  target     the Franka TCP (between the pads) on the handle centre at the grasp, per episode (median spread across
             episodes 3 mm), the jaw axis across the handle's width.
  width      the measured opening minus the jaw offset, never below what clears the handle when it is between the pads,
             and exactly the handle width while held.
  table      hard constraint: hand, finger and wrist-link collision geometry >= MARGIN above the table (raised and
             re-solved, as data_curation.stack.physics); the carried nut is lifted where a corner would go below the table.

    ML2_STACK_BATCH=nut python -m data_curation.nut.physics [trials]
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp

from data_curation import config as C
from data_curation.dataset import Trial
from data_curation.nut import geometry as G
from data_curation.nut.measure import static_white, white_obs
from data_curation.stack import common as S
from data_curation.stack.physics import envelope
from data_curation.stack.robot import Franka, R_CAD_HAND, TCP_Z

MARGIN = 0.002
MAX_PASSES = 6
GRAV = 9.81
SEARCH = 22


def nut_offset(frame_w, ex, T_world, geo, T_wr, reach=SEARCH):
    """Best integer image shift of the nut silhouette onto the white pixels: (shift (2,), IoU there, IoU at zero) or None."""
    shape = frame_w.shape
    sil = G.silhouette(geo.boxes(), T_world, T_wr, S.K_OUT, shape)
    if sil.sum() < 60:
        return None
    ys, xs = np.nonzero(sil)
    if xs.min() < 2 or ys.min() < 2 or xs.max() > S.OUT_W - 3 or ys.max() > S.OUT_H - 3:
        return None
    P = sil & ~ex
    win = cv2.dilate(sil.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))) > 0
    M = frame_w & win & ~ex
    if P.sum() < 0.3 * sil.sum() or M.sum() < 0.3 * P.sum():
        return None
    x0, x1 = max(xs.min() - 2 * reach, 0), min(xs.max() + 2 * reach, S.OUT_W)
    y0, y1 = max(ys.min() - 2 * reach, 0), min(ys.max() + 2 * reach, S.OUT_H)
    Mc, Pc = M[y0:y1, x0:x1].astype(np.float32), P[y0:y1, x0:x1].astype(np.float32)
    pad = cv2.copyMakeBorder(Mc, reach, reach, reach, reach, cv2.BORDER_CONSTANT, value=0)
    inter = cv2.matchTemplate(pad, Pc, cv2.TM_CCORR)
    iou = inter / (Mc.sum() + Pc.sum() - inter + 1e-6)
    j = np.unravel_index(int(np.argmax(iou)), iou.shape)
    return np.array([j[1] - reach, j[0] - reach], float), float(iou[j]), float(iou[reach, reach])


def shift(Tw, e_px, T_wr):
    Rc, tc = T_wr[:3, :3], T_wr[:3, 3]
    z = (Rc.T @ (Tw[:3, 3] - tc))[2]
    out = Tw.copy()
    out[:3, 3] += Rc @ np.array([z * e_px[0] / S.K_OUT[0, 0], z * e_px[1] / S.K_OUT[1, 1], 0.0])
    return out


def process(name, franka, calib, ctx, verbose=True):
    d = C.PROCESSED_DIR / name
    ep = dict(np.load(d / "episode.npz"))
    cub = dict(np.load(d / "cubes.npz"))
    cj = json.loads((d / "cubes.json").read_text())
    geo, peg, oj, sc = ctx["geo"], ctx["peg"], ctx["oj"], ctx["sc"]
    T_wr = sc["T_world_rgb"]
    Tbw, Twb = franka.T_base_world, franka.T_world_base
    zt = oj["z_table_base_m"]
    T_peg_b = np.array(oj["T_base_peg"])
    K = len(ep["t"])
    held = ep["held"].astype(bool)
    hi = np.flatnonzero(held)
    if not len(hi):
        raise RuntimeError("no held samples")
    kg, kr = int(hi[0]), int(hi[-1])
    tob = lambda T: np.einsum("ij,kjl->kil", Tbw, T)
    tow = lambda T: np.einsum("ij,kjl->kil", Twb, T)
    Tc = tob(ep["T_world_cad"])
    A, B = Tbw @ cub["A"], Tbw @ cub["B"]
    tr = Trial.open(name)
    grip = dict(np.load(d / "gripper.npz"))
    fresh = ep["image_stale_s"] < 0.05
    obs_cache = {}

    def obs(k):
        if k not in obs_cache:
            j = int(ep["rgb_index"][k])
            obs_cache[k] = white_obs(tr, j, sc, grip, ctx["model"], ctx["static"], largest=False)[1:]
        return obs_cache[k]

    # ---- hand targets: TCP on the handle centre at the grasp (per episode)
    hc_nut = np.r_[geo.outer / 2 + geo.handle_l / 2, 0.0, 0.0, 1.0]
    p_star = (np.linalg.inv(Tc[kg]) @ A @ hc_nut)[:3]
    Tgh = np.eye(4)
    Tgh[:3, :3] = R_CAD_HAND
    Tgh[:3, 3] = p_star - TCP_Z * R_CAD_HAND[:, 2]
    hand = Tc @ Tgh
    # ---- carried: rigid in the hand
    O = np.linalg.inv(hand[kg]) @ A
    Y = np.repeat(A[None], K, 0)
    for k in hi:
        Y[k] = hand[k] @ O
    # image check of the carry: e(u) = a + b u
    u = (np.arange(K) - kg) / max(kr - kg, 1)

    def carried_res(Yc):
        E, V, I0 = np.zeros((K, 2)), np.zeros(K, bool), np.full(K, np.nan)
        for k in hi[::2]:
            if not fresh[k]:
                continue
            w, ex = obs(k)
            r = nut_offset(w, ex, Twb @ Yc[k], geo, T_wr)
            if r is not None:
                E[k], V[k], I0[k] = r[0], True, r[2]
        return E, V, I0

    E0, V0, I00 = carried_res(Y)
    fit, applied = np.zeros((2, 2)), False
    if V0.sum() >= 5:
        Am = np.c_[np.ones(V0.sum()), u[V0]]
        w_ = np.ones(V0.sum())
        for _ in range(6):
            coef, *_ = np.linalg.lstsq(Am * w_[:, None], E0[V0] * w_[:, None], rcond=None)
            r = np.linalg.norm(E0[V0] - Am @ coef, axis=1)
            w_ = np.sqrt(np.minimum(1.0, 3.0 / np.maximum(r, 1e-6)))
        if V0.sum() < 12 or np.ptp(u[V0]) < 0.4:
            coef = np.array([np.median(E0[V0], 0), [0.0, 0.0]])
        Y1 = Y.copy()
        for k in hi:
            Y1[k] = Tbw @ shift(Twb @ Y[k], coef[0] + coef[1] * u[k], T_wr)
        E1, V1, I01 = carried_res(Y1)
        if np.nanmedian(I01) > np.nanmedian(I00) + 0.01:
            Y, fit, applied = Y1, coef, True
            E0, V0, I00 = E1, V1, I01
    # ---- release alignment. After the release the nut slides straight down the column and comes to rest centred on it
    # (rest B: column 1.8 mm from the hole centre on average), so at the release the hole WAS over the column. The carried
    # estimate puts it 7 mm (mean, base x) off at the release, consistently: a bias along the camera ray, which one view
    # does not observe. The hand and the nut are moved TOGETHER (so the grip is unchanged) by a horizontal offset that
    # rises smoothly over the carry to B - nut(release) and fades out over 0.5 s after the release.
    corr = B[:2, 3] - Y[kr][:2, 3]
    ramp = np.zeros(K)
    ramp[kg:kr + 1] = [(lambda a: a * a * (3 - 2 * a))((k - kg) / max(kr - kg, 1)) for k in range(kg, kr + 1)]
    fade = int(0.5 * 30)
    for k in range(kr + 1, K):
        a = min((k - kr) / fade, 1.0)
        ramp[k] = 1 - a * a * (3 - 2 * a)
    hand[:, :2, 3] += ramp[:, None] * corr
    Y[hi, :2, 3] += ramp[hi, None] * corr
    # ---- fall along the column after the release
    Rr = Y[kr].copy()
    zB = B[2, 3]
    t_rel = ep["t"][kr]
    t_fall = float(np.sqrt(max(2 * (Rr[2, 3] - zB) / GRAV, 0.0)))
    sl = Slerp([0.0, 1.0], Rot.from_matrix([Rr[:3, :3], B[:3, :3]]))
    fall_k = []
    for k in range(kr + 1, K):
        dt = ep["t"][k] - t_rel
        if dt >= t_fall:
            Y[k] = B
            continue
        a = dt / max(t_fall, 1e-6)
        s = a * a * (3 - 2 * a)
        T = np.eye(4)
        T[:3, :3] = sl(s).as_matrix()
        T[:2, 3] = (1 - s) * Rr[:2, 3] + s * B[:2, 3]
        T[2, 3] = max(Rr[2, 3] - 0.5 * GRAV * dt * dt, zB)
        Y[k] = T
        fall_k.append(k)
    # ---- the carried nut never goes below the table
    raw = np.zeros(K)
    for k in hi:
        zmin = G.corners(geo.boxes(), Y[k])[..., 2].min()
        raw[k] = max(0.0, zt - zmin + 1e-4)
    taper = np.clip(np.minimum(np.arange(K) - kg, kr - np.arange(K)) / 5.0, 0.0, 1.0)
    lift = np.maximum(envelope(raw, sigma=4.0, reach=8) * taper, raw * (taper < 1)) * held
    Y[:, 2, 3] += lift
    hand[:, 2, 3] += lift
    # ---- finger width
    width = ep["width_m"].copy()
    hb = G.NutGeom.boxes(geo)[-1]
    need = np.zeros(K)
    for k in range(K):
        Oh = np.linalg.inv(hand[k]) @ Y[k]
        c = Oh[:3, :3] @ hb[0] + Oh[:3, 3]                     # handle centre in the hand frame
        if abs(c[0]) < 0.035 and abs(c[2] - TCP_Z) < 0.045:
            need[k] = 2 * (abs(c[1]) + np.abs(Oh[1, :3]) @ hb[1])
    need = np.minimum(need, 0.08)
    width = np.maximum(width, need)
    width[held] = np.maximum(need[held], geo.handle_w)
    ker = np.array([1, 2, 3, 2, 1], float) / 9
    width = np.maximum(np.convolve(np.pad(width, 2, mode="edge"), ker, "valid"), np.maximum(need, np.where(held, width, 0.0)))
    # ---- IK with the hard table constraint
    raise_ = np.zeros(K)
    for it in range(MAX_PASSES):
        tgt = hand.copy()
        tgt[:, 2, 3] += raise_
        Q, e_p, e_r = franka.solve(tgt)
        cl = np.array([franka.clearance(Q[k], width[k], zt)[0] for k in range(K)])
        if cl.min() >= MARGIN - 2e-4:
            break
        raise_ = raise_ + envelope(np.maximum(0.0, MARGIN + 3e-4 - cl))
    who = franka.clearance(Q[int(np.argmin(cl))], width[int(np.argmin(cl))], zt)[1]
    mar = np.minimum(Q - franka.lim[:, 0], franka.lim[:, 1] - Q)
    ik = {"pos_err_mm_max": float(1e3 * e_p.max()), "rot_err_deg_max": float(np.degrees(e_r.max())), "min_joint_margin_rad": float(mar.min()),
          "max_joint_step_rad": float(np.abs(np.diff(Q, axis=0)).max()),
          "reach_m": [float(np.linalg.norm(tgt[:, :3, 3], axis=1).min()), float(np.linalg.norm(tgt[:, :3, 3], axis=1).max())],
          "ok": bool(e_p.max() < 2e-3 and e_r.max() < np.radians(1.0))}
    # ---- image residual of the final poses
    e_rest, e_car, i_car = [], [], []
    for k in range(0, K, 3):
        if not fresh[k] or k in fall_k:
            continue
        w, ex = obs(k)
        r = nut_offset(w, ex, Twb @ Y[k], geo, T_wr)
        if r is not None:
            (e_car if held[k] else e_rest).append(np.linalg.norm(r[0]))
            if held[k]:
                i_car.append(r[2])
    rel = np.linalg.inv(B) @ T_peg_b
    info = {"table_z_base_m": zt, "anchor": "peg", "object": "nut",
            "grasp_point_cad_mm": (1e3 * p_star).tolist(),
            "carried": {"samples": int(len(hi)), "image_fit_px": {"a": fit[0].tolist(), "b": fit[1].tolist(), "applied": applied},
                        "nut_lift_mm_max": float(1e3 * lift.max()), "iou_zero_shift_median": float(np.nanmedian(I00)) if np.isfinite(I00).any() else None},
            "fall": {"height_mm": float(1e3 * (Rr[2, 3] - zB)), "duration_s": t_fall, "samples": len(fall_k),
                     "xy_mm": float(1e3 * np.linalg.norm(Rr[:2, 3] - B[:2, 3]))},
            "release_alignment_mm": (1e3 * corr).tolist(),
            "end_offset_from_anchor_mm": float(1e3 * np.linalg.norm(rel[:2, 3])), "end_in_hole_limit_mm": 1e3 * (geo.hole - peg.col) / 2,
            "table": {"clearance_min_mm": float(1e3 * cl.min()), "closest_body": who, "passes": it + 1, "hand_raise_mm_max": float(1e3 * raise_.max()),
                      "samples_raised": int((raise_ > 1e-4).sum()), "ok": bool(cl.min() >= 0.0)},
            "grasp": {"width_held_mm": 1e3 * geo.handle_w, "pad_overlap_mm_max": float(1e3 * np.maximum(need - width, 0).max())},
            "sync_px_640": {"rest_median": float(np.median(e_rest)) if e_rest else None, "carried_median": float(np.median(e_car)) if e_car else None,
                            "carried_p95": float(np.percentile(e_car, 95)) if e_car else None, "carried_iou_median": float(np.median(i_car)) if i_car else None}}
    ep |= dict(T_world_yellow=tow(Y), T_world_blue=np.repeat((Twb @ T_peg_b)[None], K, 0), T_base_hand=tgt, q=Q, ik_pos_err=e_p, ik_rot_err=e_r,
               width_m=width, hand_raise_m=raise_, cube_lift_m=lift, table_clearance_m=cl, grasp_cad=p_star, falling=np.isin(np.arange(K), fall_k))
    np.savez_compressed(d / "episode.npz", **ep)
    ej = json.loads((d / "episode.json").read_text())
    ej["physics"], ej["ik"] = info, ik
    ej["complete"] = bool(cj.get("released", False) and info["end_offset_from_anchor_mm"] <= info["end_in_hole_limit_mm"] + 0.5)
    (d / "episode.json").write_text(json.dumps(ej, indent=1))
    if verbose:
        t, sy, f = info["table"], info["sync_px_640"], info["fall"]
        print(f"{name}: clearance {t['clearance_min_mm']:.1f} mm ({t['closest_body']}, raised <= {t['hand_raise_mm_max']:.1f} mm) | IK {ik['pos_err_mm_max']:.2f} mm "
              f"margin {ik['min_joint_margin_rad']:.2f} | carried sync {sy['carried_median']} px (IoU {sy['carried_iou_median']}), fit applied {applied} | "
              f"fall {f['height_mm']:.0f} mm in {f['duration_s']:.2f} s | end {info['end_offset_from_anchor_mm']:.0f} mm from the column"
              + ("" if t["ok"] and ik["ok"] else "  [NOT USABLE]"), flush=True)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trials", nargs="*")
    args = ap.parse_args()
    calib = json.loads((S.SCENE_DIR / "calibration.json").read_text())
    franka = Franka(render=False)
    geo, peg, oj = G.load()
    sc = S.load_scene()
    ctx = dict(geo=geo, peg=peg, oj=oj, sc=sc, model=S.gripper_model(), static=static_white(sc))
    for name in args.trials or S.stack_trials():
        if not (C.PROCESSED_DIR / name / "episode.npz").exists():
            continue
        try:
            process(name, franka, calib, ctx)
        except Exception as ex:
            import traceback
            print(f"{name}: FAILED {ex}\n{traceback.format_exc()[-600:]}", flush=True)


if __name__ == "__main__":
    main()
