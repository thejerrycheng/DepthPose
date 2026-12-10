"""Measure the nut and the peg, and the table height, from the recordings (-> nut_scene/objects.json).

Heights. The black breadboard returns unreliable depth (docs: tilt / height move with the AB threshold), the white nut
does not. The nut's top face is therefore the height reference: its depth points, frames 1-3 of every third trial
(nut at rest, gripper parked), median height in the robot base frame (base registered by data_curation.nut.base).
Shape. Silhouettes against the colour masks (white for the nut, with the static white of the clean background, the
tracked gripper and skin excluded; orange for the peg on the clean background), projected through the calibrated RGB
camera. Nut: one shared set of dimensions + one (x, y, yaw) per trial, fitted jointly by alternating Nelder-Mead,
with the top face held at the measured height (table = top - thickness). Peg: column side, height and plate fitted on
the clean background with the table at that height.

    ML2_STACK_BATCH=nut python -m data_curation.nut.measure
"""
from __future__ import annotations

import json

import cv2
import numpy as np
from scipy.optimize import minimize

from data_curation import config as C
from data_curation.dataset import RAYS, Trial, range_to_z, transform, valid_depth_mask
from data_curation.nut import geometry as G
from data_curation.reconstruct import flying_pixel_mask, register_color
from data_curation.stack import common as S


def setup():
    sc = S.load_scene()
    Twb = np.array(json.loads((S.SCENE_DIR / "robot_base.json").read_text())["T_world_base"])
    Tbw = np.linalg.inv(Twb)
    return sc, Twb, Tbw, Tbw @ sc["T_world_rgb"]


def static_white(sc):
    return cv2.dilate(S.colour_mask(sc["bg"], "nut", 3).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0


def white_obs(tr, i, sc, grip, model, static, largest=True):
    """Dynamic-white mask (the nut) and the exclusion mask (gripper model + skin) of frame i, 640 x 360."""
    f = S.rgb_half(tr, i)
    w = S.colour_mask(f, "nut", 3) & ~static
    gm = np.zeros(w.shape, bool)
    if grip["base_ok"][i]:
        gm = S.splat_mask(S.project(sc["T_world_rgb"], S.K_OUT, transform(grip["T_world_gripper"][i], model))[0], w.shape, 5)
    ex = gm | (cv2.dilate(S.skin_mask(f, gm).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    # the peg column stands in front of a nut lying around it: its pixels hide the nut, they are not evidence against it.
    # The peg is static: its projected silhouette (data_curation.nut.geometry), not the orange colour test, which skin also passes.
    ex |= peg_mask(sc, w.shape)
    if largest:
        # the nut's own region: the largest white component once the gripper and skin are removed, but BEFORE the peg is cut
        # out (the column crosses a nut lying around it and splits it into pieces)
        wp = w & ~(ex & ~peg_mask(sc, w.shape))
        n, lab, st, _ = cv2.connectedComponentsWithStats(wp.astype(np.uint8))
        w = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))) if n > 1 else wp
    w &= ~ex
    return f, w, ex


_PEG_MASK = {}


def peg_mask(sc, shape):
    if shape not in _PEG_MASK:
        p = S.SCENE_DIR / "objects.json"
        if not p.exists():
            _PEG_MASK[shape] = cv2.dilate(S.colour_mask(sc["bg"], "peg", 3).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        else:
            _, peg, oj = G.load()
            m = G.silhouette(peg.boxes(), np.array(oj["T_world_peg"]), sc["T_world_rgb"], S.K_OUT, shape)
            _PEG_MASK[shape] = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return _PEG_MASK[shape]


def nut_top_height(names, sc, Tbw):
    zs = []
    for n in names:
        tr = Trial.open(n)
        for i in (1, 2, 3):
            rng = tr.depth(i)
            z = np.where(valid_depth_mask(rng), range_to_z(rng), 0).astype(np.float32)
            col, inside = register_color(tr, i, z, sc["T_world_depth"])
            ok = inside & (z > 0) & (tr.ab(i) > 50) & flying_pixel_mask(z, 0.03)
            w = cv2.erode((S.colour_mask(col, "nut", 0) & ok).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            P = transform(Tbw @ sc["T_world_depth"], RAYS[w] * z[w][:, None])
            P = P[(P[:, 2] < 0.08) & (P[:, 2] > -0.02)]
            if len(P) < 30:
                continue
            c = np.median(P[:, :2], 0)
            zs.append(np.median(P[np.linalg.norm(P[:, :2] - c, axis=1) < 0.07, 2]))
    return float(np.median(zs)), float(1.4826 * np.median(np.abs(np.array(zs) - np.median(zs)))), len(zs)


def backproject(Tc, u, v, zp):
    d = Tc[:3, :3] @ np.array([(u - S.K_OUT[0, 2]) / S.K_OUT[0, 0], (v - S.K_OUT[1, 2]) / S.K_OUT[1, 1], 1.0])
    t = (zp - Tc[2, 3]) / d[2]
    return Tc[:3, 3] + t * d


def fit_nut_pose(geo, z_top, w, ex, Tc, init=None, yaws=np.radians(np.arange(0, 360, 30))):
    """(x, y, yaw) of a nut lying flat with its top face at z_top, maximising IoU with the white mask w (outside ex)."""
    shape = w.shape
    zc = z_top - geo.thick / 2

    def loss(p):
        s = G.silhouette(geo.boxes(), G.yaw_pose(p[0], p[1], zc, p[2]), Tc, S.K_OUT, shape)
        return 1 - G.iou(s & ~ex, w)

    if init is not None:
        starts = [init]
    else:
        ys, xs = np.nonzero(w)
        c = backproject(Tc, xs.mean(), ys.mean(), z_top)
        starts = [[c[0], c[1], y0] for y0 in yaws]
    best = None
    for p0 in starts:
        r = minimize(loss, p0, method="Nelder-Mead", options=dict(maxiter=400, xatol=1e-4, fatol=1e-5))
        if best is None or r.fun < best.fun:
            best = r
    return best.x, 1 - best.fun


def main():
    sc, Twb, Tbw, Tc = setup()
    names = S.stack_trials()[::3]
    z_top, z_mad, nz = nut_top_height(names, sc, Tbw)
    static, model = static_white(sc), S.gripper_model()
    obs = []
    for n in names:
        g = dict(np.load(C.PROCESSED_DIR / n / "gripper.npz"))
        obs.append(white_obs(Trial.open(n), 2, sc, g, model, static)[1:])
    geo = G.NutGeom(0.087, 0.047, 0.018, 0.031, 0.036)
    poses = [fit_nut_pose(geo, z_top, w, ex, Tc)[0] for w, ex in obs]
    keys = ("outer", "hole", "thick", "handle_w", "handle_l")
    for rnd in range(3):
        def loss(v):
            g = G.NutGeom(*v)
            if min(v) <= 0.003 or g.hole >= g.outer - 0.006:
                return 1.0
            return float(np.mean([1 - G.iou(G.silhouette(g.boxes(), G.yaw_pose(p[0], p[1], z_top - g.thick / 2, p[2]), Tc, S.K_OUT, w.shape) & ~ex, w)
                                  for p, (w, ex) in zip(poses, obs)]))
        r = minimize(loss, [getattr(geo, k) for k in keys], method="Nelder-Mead", options=dict(maxiter=500))
        geo = G.NutGeom(*r.x)
        poses = [fit_nut_pose(geo, z_top, w, ex, Tc, init=p)[0] for p, (w, ex) in zip(poses, obs)]
        print(f"round {rnd}: nut {np.round(1e3 * r.x, 1)} mm, mean IoU {1 - r.fun:.4f}", flush=True)
    ious = [fit_nut_pose(geo, z_top, w, ex, Tc, init=p)[1] for p, (w, ex) in zip(poses, obs)]
    z_table = z_top - geo.thick
    # peg on the clean background, table fixed
    o = S.colour_mask(sc["bg"], "peg", 3)
    o[:, 560:] = False                       # a yellow sponge at the right image border passes the orange test
    o[:120] = False

    def pl(p):
        x, y, yaw, col, colh, plate, pt = p
        if min(col, colh, plate, pt) <= 0.001:
            return 1.0
        return 1 - G.iou(G.silhouette(G.PegGeom(col, colh, plate, pt).boxes(), G.yaw_pose(x, y, z_table, yaw), Tc, S.K_OUT, o.shape), o)

    best = None
    for y0 in np.radians(np.arange(-45, 45, 10)):
        r = minimize(pl, [0.52, 0.152, y0, 0.024, 0.197, 0.081, 0.006], method="Nelder-Mead", options=dict(maxiter=1500))
        best = r if best is None or r.fun < best.fun else best
    p = best.x
    for _ in range(3):
        r = minimize(pl, p, method="Nelder-Mead", options=dict(maxiter=3000, xatol=1e-5, fatol=1e-6))
        p = r.x
    peg = G.PegGeom(*p[3:])
    T_peg_base = G.yaw_pose(p[0], p[1], z_table, p[2])
    extra = {"z_table_base_m": z_table, "nut_top_base_m": z_top, "nut_top_mad_m": z_mad, "nut_top_frames": nz,
             "nut_fit": {"trials": names, "iou_median": float(np.median(ious)), "iou_min": float(np.min(ious))},
             "peg_fit_iou": float(1 - r.fun), "T_base_peg": T_peg_base.tolist(), "T_world_peg": (Twb @ T_peg_base).tolist(),
             "note": "z_table from the nut: depth of its white top face minus the fitted thickness (the black table's depth is unreliable)"}
    G.save(geo, peg, extra)
    print(json.dumps({k: v for k, v in extra.items() if not k.startswith("T_")} | {"nut_mm": (1e3 * np.array([getattr(geo, k) for k in keys])).round(1).tolist(),
                                                                                  "peg_mm": (1e3 * np.array(p[3:])).round(1).tolist()}, indent=1))


if __name__ == "__main__":
    main()
