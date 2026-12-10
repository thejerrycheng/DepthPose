"""Shared static scene of all stack_* trials: camera pose, table plane, clean background.

The ML2 is fixed, so one scene model serves every trial (no SLAM):
  camera      element-wise median of every frame's depth / RGB pose; spread reported.
  table       RANSAC plane (4 mm) through pooled depth points; normal tilt vs world +y and RMS reported.
  background  per-pixel MASKED luminance quantile (BG_QUANTILE, shadow-rejecting) of the RGB (640 x 360)
              over frames sampled from every trial.
              Pass 1 masks the tracked gripper + holding hand (depth-built surface model, splatted and
              dilated), skin-coloured pixels and both cubes (HSV);
              pass 2 additionally masks every pixel that differs from the pass-1 background
              (arm, sleeve, shadows) and re-estimates. Pixels seen fewer than MIN_SAMPLES times are
              filled with Telea inpainting and counted.
  bg depth    per-pixel masked median of z on the depth grid (gripper hull masked), for occlusion tests.

    python -m data_curation.stack.scene            # -> data/processed/stack_scene/{scene.json,background.png,...}
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
import open3d as o3d

from data_curation import config as C
from data_curation.dataset import RAYS, Trial, range_to_z, transform, valid_depth_mask
from data_curation.stack import common as S

FRAMES_TOTAL = 480        # frames sampled over all trials for the medians
MIN_SAMPLES = 8
DIFF_THR = 28             # max-channel |frame - bg| that marks a pixel dynamic in pass 2
GRIP_DILATE = 12          # px at 640 x 360
BG_QUANTILE = 0.70        # luminance quantile of the background estimate (shadow rejection; 0.5 = median)


def masked_median(stack, mask, q=None):
    """Per-pixel robust background of uint8 `stack` (F,H,W,C) ignoring mask (F,H,W); returns image, count.

    q=None: per-channel median. q in (0,1): the unmasked sample at luminance quantile q (one real RGB
    sample per pixel, so colours stay consistent). A quantile above 0.5 rejects SHADOWS: a shadow only
    ever darkens a pixel, and the parked gripper and the working arm shade parts of the table in more
    than half of the frames, so the median keeps them (measured: a 40 % darker patch at the parking spot)."""
    cnt = (~mask).sum(0)
    out = np.zeros(stack.shape[1:], np.uint8)
    if q is None:
        idx = np.maximum(cnt // 2, 0)[None]
        for c in range(stack.shape[-1]):
            a = stack[..., c].astype(np.int16)
            a[mask] = 32767
            a.sort(axis=0)
            out[..., c] = np.clip(np.take_along_axis(a, idx, 0)[0], 0, 255)
        return out, cnt
    luma = stack.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    luma[mask] = -1.0                                      # masked samples sort first
    order = np.argsort(luma, axis=0)
    F = stack.shape[0]
    rank = np.clip((F - cnt) + np.floor(q * np.maximum(cnt - 1, 0)).astype(int), 0, F - 1)[None]
    pick = np.take_along_axis(order, rank, 0)[0]
    for c in range(stack.shape[-1]):
        out[..., c] = np.take_along_axis(stack[..., c], pick[None], 0)[0]
    return out, cnt


def build_gripper_model(names, voxel=0.006, min_frac=0.15, radius=0.30, ab_min=60.0):
    """Surface of the handheld gripper and the hand holding it, in the tracker CAD frame.

    Confident depth points (AB >= ab_min; the black table returns unreliable depth, the white gripper
    does not) within `radius` of the tracked gripper are expressed in the CAD frame for every 6th frame
    in which the gripper has left its parking spot (> 6 cm); voxels occupied in >= min_frac of those
    frames move rigidly with the gripper and form the model. Used only to mask pixels."""
    cnt, nf = {}, 0
    for n in names:
        tr = Trial.open(n)
        g = np.load(C.PROCESSED_DIR / n / "gripper.npz")
        moved = np.linalg.norm(g["tcp_world"] - g["tcp_world"][0], axis=1) > 0.06
        for i in np.flatnonzero(moved & g["base_ok"])[::6]:
            rng = tr.depth(i)
            ok = valid_depth_mask(rng) & (tr.ab(i) > ab_min)
            p = RAYS[ok] * range_to_z(rng)[ok][:, None]
            Tg = np.linalg.inv(g["T_cam_gripper"][i])
            q = p @ Tg[:3, :3].T + Tg[:3, 3]
            q = q[np.linalg.norm(q, axis=1) < radius]
            for v in set(map(tuple, np.round(q / voxel).astype(int))):
                cnt[v] = cnt.get(v, 0) + 1
            nf += 1
    u, c = np.array(list(cnt)), np.array(list(cnt.values()))
    pts = (u[c >= min_frac * nf] * voxel).astype(np.float32)
    S.SCENE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(S.SCENE_DIR / "gripper_model_points.npy", pts)
    return {"frames": nf, "voxels": int(len(pts)), "voxel_m": voxel, "min_frac": min_frac,
            "extent_m": [[float(a), float(b)] for a, b in zip(pts.min(0), pts.max(0))]}


def build(verbose=True):
    names = S.stack_trials()
    gm_info = build_gripper_model(names)
    per = max(6, FRAMES_TOTAL // len(names))
    Td, Tr, sel = [], [], []
    for n in names:
        tr = Trial.open(n)
        Td.append(tr.T_world_depth); Tr.append(tr.T_world_rgb)
        sel += [(n, int(i)) for i in np.linspace(0, tr.n - 1, per).astype(int)]
    Td, Tr = np.concatenate(Td), np.concatenate(Tr)
    T_wd, T_wr = S.mean_pose(Td), S.mean_pose(Tr)
    ang = lambda A, B: np.degrees(np.arccos(np.clip((np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2, -1, 1)))
    cam = {"frames": int(len(Td)),
           "depth_pos_dev_mm": {"median": float(np.median(np.linalg.norm(Td[:, :3, 3] - T_wd[:3, 3], axis=1)) * 1e3),
                                "max": float(np.linalg.norm(Td[:, :3, 3] - T_wd[:3, 3], axis=1).max() * 1e3)},
           "depth_rot_dev_deg": {"median": float(np.median([ang(T, T_wd) for T in Td])), "max": float(max(ang(T, T_wd) for T in Td))}}

    # ---- pooled frames
    rgb = np.zeros((len(sel), S.OUT_H, S.OUT_W, 3), np.uint8)
    m1 = np.zeros((len(sel), S.OUT_H, S.OUT_W), bool)
    zs = np.zeros((len(sel), C.DEPTH_SIZE[1], C.DEPTH_SIZE[0]), np.float32)
    mz = np.zeros(zs.shape, bool)
    pts = []
    model = S.gripper_model()
    trials, grips = {}, {}
    for k, (n, i) in enumerate(sel):
        tr = trials.setdefault(n, Trial.open(n))
        g = grips.setdefault(n, dict(np.load(C.PROCESSED_DIR / n / "gripper.npz")))
        rgb[k] = S.rgb_half(tr, i)
        if S.NUT:      # nut batch: the moved nut is masked below (dynamic white); the static peg STAYS in the background
            m = np.zeros(rgb[k].shape[:2], bool)
        else:
            m = S.colour_mask(rgb[k], "yellow") | S.colour_mask(rgb[k], "blue")
            m = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        gm = np.zeros(m.shape, bool)
        rng = tr.depth(i)
        z = np.where(valid_depth_mask(rng), range_to_z(rng), 0).astype(np.float32)
        zs[k] = z
        if g["base_ok"][i]:
            mw = transform(g["T_world_gripper"][i], model)
            gm = S.splat_mask(S.project(T_wr, S.K_OUT, mw)[0], m.shape, GRIP_DILATE)
            m |= gm
            mz[k] = S.splat_mask(S.project(T_wd, C.K_DEPTH, mw)[0], z.shape, 10)
        else:
            m[:] = True; mz[k] = True
        m |= cv2.dilate(S.skin_mask(rgb[k], gm).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        m1[k] = m
        mz[k] |= z <= 0
        if k % 8 == 0:
            ok = (z > 0) & ~mz[k]
            pts.append(transform(T_wd, RAYS[ok] * z[ok][:, None])[::7])
    if S.NUT:
        # The nut is white, like the robot base, the gripper and the AprilTag: a white pixel is the nut only where white is
        # NOT the usual state of that pixel. Pixels white in < 50 % of the sampled frames are dynamic; those are masked.
        white = np.stack([S.colour_mask(f, "nut", 3) for f in rgb])
        dyn = white & (white.mean(0) < 0.5)[None]
        for k in range(len(sel)):
            m1[k] |= cv2.dilate(dyn[k].astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    # ---- table plane
    P = np.vstack(pts)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    o3d.utility.random.seed(0)
    pl, inl = pc.segment_plane(0.004, 3, 3000)
    pl = np.array(pl) * np.sign(pl[1])
    A = np.c_[P[inl][:, [0, 2]], np.ones(len(inl))]          # least-squares refit on the inliers: y = a x + b z + c
    coef, *_ = np.linalg.lstsq(A, P[inl][:, 1], rcond=None)
    nrm = np.array([-coef[0], 1.0, -coef[1]]); s = np.linalg.norm(nrm)
    plane = np.r_[nrm / s, -coef[2] / s]                      # n . p + d = 0, n_y > 0
    res = P[inl] @ plane[:3] + plane[3]
    table = {"points": int(len(P)), "inlier_fraction": float(len(inl) / len(P)), "rms_mm": float(np.sqrt(np.mean(res ** 2)) * 1e3),
             "tilt_vs_world_up_deg": float(np.degrees(np.arccos(plane[1]))), "height_at_origin_m": float(-plane[3] / plane[1])}
    # ---- background RGB, two passes
    bg1, c1 = masked_median(rgb, m1, BG_QUANTILE)
    diff = np.abs(rgb.astype(np.int16) - bg1[None].astype(np.int16)).max(-1) > DIFF_THR
    k5 = np.ones((5, 5), np.uint8)
    m2 = np.stack([cv2.dilate(cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), k5, iterations=2) > 0 for d in diff]) | m1
    bg, cnt = masked_median(rgb, m2, BG_QUANTILE)
    bg_med, _ = masked_median(rgb, m2)                    # ablation: plain median (keeps persistent shadows)
    low = cnt < MIN_SAMPLES
    use1 = low & (c1 >= MIN_SAMPLES)
    bg[use1] = bg1[use1]
    hole = low & ~use1
    if hole.any():
        bg = cv2.inpaint(bg, hole.astype(np.uint8), 5, cv2.INPAINT_TELEA)
    # ---- background depth
    a = zs.copy(); a[mz] = np.inf; a.sort(axis=0)
    cz = (~mz).sum(0)
    bgz = np.take_along_axis(a, np.maximum(cz // 2, 0)[None], 0)[0]
    bgz[(cz < 5) | ~np.isfinite(bgz)] = 0
    S.SCENE_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(S.SCENE_DIR / "background.png"), cv2.cvtColor(bg, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(S.SCENE_DIR / "background_pass1.png"), cv2.cvtColor(bg1, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(S.SCENE_DIR / "background_median.png"), cv2.cvtColor(bg_med, cv2.COLOR_RGB2BGR))
    lum = lambda im: im.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    ratio = (lum(bg_med) + 1) / (lum(bg) + 1)
    shadow_ablation = {"pixels_median_darker_than_10pct": float((ratio < 0.9).mean()), "pixels_median_darker_than_25pct": float((ratio < 0.75).mean()),
                       "darkest_ratio_p1": float(np.percentile(ratio, 1)), "median_ratio": float(np.median(ratio))}
    cv2.imwrite(str(S.SCENE_DIR / "coverage.png"), np.clip(cnt * 255.0 / max(cnt.max(), 1), 0, 255).astype(np.uint8))
    np.save(S.SCENE_DIR / "background_z.npy", bgz)
    # noise floor: how well does the background predict unmasked pixels?
    err = np.abs(rgb.astype(np.int16) - bg[None].astype(np.int16)).mean(-1)
    floor = float(np.median(err[~m2]))
    out = {"trials": names, "frames_used": len(sel), "T_world_depth": T_wd.tolist(), "T_world_rgb": T_wr.tolist(),
           "plane_depth_unreliable": plane.tolist(), "camera": cam, "table_from_depth": table, "gripper_model": gm_info,
           "background": {"samples_per_pixel": {"min": int(cnt.min()), "p1": float(np.percentile(cnt, 1)), "median": float(np.median(cnt))},
                          "pixels_from_pass1_frac": float(use1.mean()), "pixels_telea_frac": float(hole.mean()),
                          "unmasked_abs_err_median_grey": floor, "luminance_quantile": BG_QUANTILE, "median_vs_quantile": shadow_ablation, "depth_valid_frac": float((bgz > 0).mean())}}
    (S.SCENE_DIR / "scene.json").write_text(json.dumps(out, indent=1))
    if verbose:
        print(json.dumps({k: out[k] for k in ("camera", "table_from_depth", "gripper_model", "background")}, indent=1))
    return out


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    build()
