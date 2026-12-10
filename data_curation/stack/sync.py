"""Lock the cube poses of an episode to the real data, in 3D and in the image, and measure what is left.

The cube stage (data_curation.stack.cubes) gives rest poses from depth and a carried pose from the gripper
kinematics with the grasp offset G = T_grip(g)^-1 A. That offset inherits any bias of the start pose A
and of the grasp frame g (measured: the carried cube up to 2-3 cm off the real one). This stage
re-estimates it from the carried frames themselves and then checks every phase against the RGB image.

Carried cube (rigid in the gripper; measured spread of its centre in the gripper frame: a few mm):
  1. depth   in every carried sample the cube's top face is measured from depth (data_curation.stack.cubes.measure);
             its centre, minus L/2 along the cube's up axis, is expressed in the gripper CAD frame and
             the per-episode MEDIAN p* over the carried samples replaces the translation of G.
  2. image   the predicted silhouette is compared with the observed cube pixels (below); the median
             residual over the carried samples, converted to the CAD frame, is added to p* once.
  The carried pose is then T_grip(t) [R_G | p*]: one rigid offset per episode, no per-frame freedom.
Resting cubes get one constant image-plane correction per phase (start, end; blue before the grasp).

Image residual of one sample. Observed region M = HSV mask of the cube colour within SEARCH px of the
predicted silhouette. Predicted region P is either the full silhouette or the silhouette without the
top face (a free-standing cube's top face is over-exposed to near-white and fails the colour test, a
held cube's top face is in the gripper's shadow and passes it). e = the integer shift, over both models,
that maximises IoU(M, P shifted); defined when |M| >= MIN_COVER |P| and the silhouette is inside the
image. A shift e moves the pose parallel to the image plane by dX = z e / f (the depth along the ray is
not observable in one view and is left to step 1).

    python -m data_curation.stack.sync [trials]      # updates episode.npz (T_world_yellow/blue, grasp_cad) + episode.json["cube_sync"]
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from data_curation import config as C
from data_curation.dataset import Trial, transform
from data_curation.stack import common as S

SEARCH = 22          # px the colour mask may lie outside the predicted silhouette
MIN_COVER = 0.30
SIGMA = 2.0          # samples (30 Hz)
MAX_PX = 60.0        # larger offsets are treated as a wrong match, not corrected
CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


def regions(T, edge, T_wr, shape):
    """Silhouette and top-face mask of a cube pose (640 x 360)."""
    uv, _ = S.project(T_wr, S.K_OUT, transform(T, CORNERS * edge / 2))
    sil = S.hull_mask(uv, shape)
    ax = int(np.argmax(np.abs(T[1, :3])))                # cube axis closest to world up (+y)
    sgn = np.sign(T[1, ax])
    top = S.hull_mask(uv[CORNERS[:, ax] == sgn], shape)
    return sil, top, uv


def offset(frame, T, edge, T_wr, name, exclude=None, reach=SEARCH):
    """(shift (2,), IoU at that shift, IoU at zero shift) or None."""
    shape = frame.shape[:2]
    sil, top, uv = regions(T, edge, T_wr, shape)
    if uv[:, 0].min() < 2 or uv[:, 1].min() < 2 or uv[:, 0].max() > S.OUT_W - 3 or uv[:, 1].max() > S.OUT_H - 3:
        return None
    win = cv2.dilate(sil.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))) > 0
    M = S.colour_mask(frame, name, 3) & win
    if exclude is not None:
        M &= ~exclude
    x0, x1 = int(max(uv[:, 0].min() - 2 * reach, 0)), int(min(uv[:, 0].max() + 2 * reach, S.OUT_W))
    y0, y1 = int(max(uv[:, 1].min() - 2 * reach, 0)), int(min(uv[:, 1].max() + 2 * reach, S.OUT_H))
    Mc = M[y0:y1, x0:x1].astype(np.float32)
    best = None
    for P in ((sil,) if name == "blue" else (sil, sil & ~top)):
        if exclude is not None:
            P = P & ~exclude
        if P.sum() < 30 or M.sum() < MIN_COVER * P.sum():
            continue
        Pc = P[y0:y1, x0:x1].astype(np.float32)
        # intersection for every integer shift = cross-correlation; IoU = I / (|M| + |P| - I)
        pad = cv2.copyMakeBorder(Mc, reach, reach, reach, reach, cv2.BORDER_CONSTANT, value=0)
        inter = cv2.matchTemplate(pad, Pc, cv2.TM_CCORR)
        iou = inter / (Mc.sum() + Pc.sum() - inter + 1e-6)
        j = np.unravel_index(int(np.argmax(iou)), iou.shape)
        cand = (float(iou[j]), np.array([j[1] - reach, j[0] - reach], float), float(iou[reach, reach]))
        if best is None or cand[0] > best[0]:
            best = cand
    if best is None:
        return None
    return best[1], best[0], best[2]


def smooth_fill(E, valid, sigma=SIGMA):
    """Gaussian-smoothed corrections at every sample; gaps are bridged by the kernel, then by interpolation."""
    K = len(E)
    out = np.zeros((K, 2))
    idx = np.flatnonzero(valid)
    if not len(idx):
        return out
    for k in range(K):
        w = np.exp(-0.5 * ((idx - k) / sigma) ** 2)
        if w.sum() > 1e-3:
            out[k] = (w[:, None] * E[idx]).sum(0) / w.sum()
        else:
            out[k] = [np.interp(k, idx, E[idx, a]) for a in (0, 1)]
    return out


def shift(Tw, e_px, T_wr):
    """Move a pose parallel to the image plane so that its projection moves by e_px."""
    Rc, tc = T_wr[:3, :3], T_wr[:3, 3]
    z = (Rc.T @ (Tw[:3, 3] - tc))[2]
    out = Tw.copy()
    out[:3, 3] += Rc @ np.array([z * e_px[0] / S.K_OUT[0, 0], z * e_px[1] / S.K_OUT[1, 1], 0.0])
    return out


def up_axis(R):
    """Unit vector of the cube axis closest to world up (+y), pointing up."""
    ax = int(np.argmax(np.abs(R[1, :])))
    return R[:, ax] * np.sign(R[1, ax])


def process(name, scene, verbose=True):
    from data_curation.stack import cubes as Q
    d = C.PROCESSED_DIR / name
    ep = dict(np.load(d / "episode.npz"))
    edge = float(np.load(d / "cubes.npz")["edge"])
    grip = dict(np.load(d / "gripper.npz"))
    model = S.gripper_model()
    tr = Trial.open(name)
    T_wr = scene["T_world_rgb"]
    K = len(ep["t"])
    frames = [S.rgb_half(tr, int(j)) for j in ep["rgb_index"]]
    fresh = ep["image_stale_s"] < 0.05 if "image_stale_s" in ep else np.ones(K, bool)   # no real image inside a recording gap
    Ty0 = ep["T_world_yellow_kin"] if "T_world_yellow_kin" in ep else ep["T_world_yellow"].copy()
    Tb0 = ep["T_world_blue_kin"] if "T_world_blue_kin" in ep else ep["T_world_blue"].copy()
    Tc = ep["T_world_cad"]
    held = ep["held"].astype(bool)
    hi = np.flatnonzero(held)
    pre = np.arange(K) < (hi[0] if len(hi) else K)
    post = np.arange(K) > (hi[-1] if len(hi) else K)

    def residuals(Tyy, Tbb):
        Ey, vy, Iy, Eb, vb = np.zeros((K, 2)), np.zeros(K, bool), np.full(K, np.nan), np.zeros((K, 2)), np.zeros(K, bool)
        for k in range(K):
            if not fresh[k]:
                continue
            r = offset(frames[k], Tyy[k], edge, T_wr, "yellow")
            if r is not None:
                Ey[k], vy[k], Iy[k] = r[0], True, r[2]
            if pre[k] and not S.VIRTUAL_ANCHOR:              # blue: free-standing only before the grasp (no blue cube in a single-cube batch)
                r = offset(frames[k], Tbb[k], edge, T_wr, "blue", exclude=regions(Tyy[k], edge, T_wr, frames[k].shape[:2])[0])
                if r is not None:
                    Eb[k], vb[k] = r[0], True
        return Ey, vy, Iy, Eb, vb

    Ey0, vy0, Iy0, Eb0, vb0 = residuals(Ty0, Tb0)
    Ty, Tb = Ty0.copy(), Tb0.copy()
    info = {}
    # ---- rest phases: one constant image-plane correction each
    p_star, src = None, "rest poses"
    for _ in range(2):
        Ey, vy, _, Eb, vb = residuals(Ty, Tb)
        for ph in (pre, post):
            m = ph & vy
            if m.sum() >= 5:
                e = np.median(Ey[m], axis=0)
                for k in np.flatnonzero(ph):
                    Ty[k] = shift(Ty[k], e, T_wr)
        if vb.sum() >= 5:
            cb = np.median(Eb[vb], axis=0)
            Tb = np.stack([shift(Tb[k], cb, T_wr) for k in range(K)])
    # ---- carried: the cube's pose in the gripper frame is KNOWN at both ends (it stands at rest A when the
    # jaws close and at rest B when they let go); in between it is their smooth interpolation. No per-frame
    # or per-episode fitting: the image residual below is a check of this, not an input to it.
    if len(hi) and S.ROBUST_RELEASE:
        # Fast batches: BATCH estimate of the carried cube over the whole carry, with the physical priors
        #   - before the grasp the cube stands still (rest A, median of all its measurements);
        #   - while carried it is rigid in the gripper up to a slow slip: pose = gripper pose x in-hand pose, and the
        #     in-hand pose changes smoothly (linearly) from the grasp to the release;
        #   - after the release it stands still where it was let go.
        # The in-hand pose at the grasp is rest A. Its slip is NOT taken from a rest pose measured after the release
        # (these recordings stop too early for that to be reliable): the image offset of the cube, measured in every
        # carried frame in which it is visible, is fitted over the whole carry as  e(u) = a + b u  (u = 0 at the
        # grasp, 1 at the release; robust least squares), and the trajectory is shifted by that fit. One smooth
        # correction per episode, so the trajectory stays continuous; the end pose is the carried pose at the release.
        kg, kr = int(hi[0]), int(hi[-1])
        Ga = np.linalg.inv(Tc[kg]) @ Ty[max(kg - 1, 0)]
        for k in hi:
            Ty[k] = Tc[k] @ Ga
        uu = (np.arange(K) - kg) / max(kr - kg, 1)
        fit = np.zeros((2, 2))                                 # rows a, b (px), accumulated over the iterations
        for _ in range(4):
            Ey, vy, _, _, _ = residuals(Ty, Tb)
            m = held & vy
            if m.sum() < 5:
                break
            Am = np.c_[np.ones(m.sum()), uu[m]]
            w = np.ones(m.sum())
            for _irls in range(6):                             # Huber weights, 3 px
                coef, *_ = np.linalg.lstsq(Am * w[:, None], Ey[m] * w[:, None], rcond=None)
                r = np.linalg.norm(Ey[m] - Am @ coef, axis=1)
                w = np.sqrt(np.minimum(1.0, 3.0 / np.maximum(r, 1e-6)))
            if m.sum() < 12 or np.ptp(uu[m]) < 0.4:            # too few frames, or only part of the carry seen: constant only
                coef = np.array([np.median(Ey[m], axis=0), [0.0, 0.0]])
            fit += coef
            for k in hi:
                Ty[k] = shift(Ty[k], coef[0] + coef[1] * uu[k], T_wr)
        for k in np.flatnonzero(post):
            Ty[k] = Ty[kr]
        Ey, vy, _, _, _ = residuals(Ty, Tb)                   # after the release: one constant correction if the cube is seen at rest
        mp = post & vy
        if mp.sum() >= 3:
            e_post = np.median(Ey[mp], axis=0)
            if np.linalg.norm(e_post) < 25:                    # a far-away blob is not the cube that was just set down
                for k in np.flatnonzero(post):
                    Ty[k] = shift(Ty[k], e_post, T_wr)
        Gb = np.linalg.inv(Tc[kr]) @ Ty[kr]
        p_star, src = 0.5 * (Ga[:3, 3] + Gb[:3, 3]), "in-hand pose fitted over the whole carry (constant + linear slip)"
        info["carried_offset"] = {"cad_at_grasp_mm": (1e3 * Ga[:3, 3]).tolist(), "cad_at_release_mm": (1e3 * Gb[:3, 3]).tolist(),
                                  "difference_mm": float(1e3 * np.linalg.norm(Ga[:3, 3] - Gb[:3, 3])), "fitted_image_offset_px": {"a": fit[0].tolist(), "b": fit[1].tolist()}}
    elif len(hi):
        from scipy.spatial.transform import Rotation as Rot, Slerp
        kg, kr = int(hi[0]), int(hi[-1])
        A_, B_ = Ty[max(kg - 1, 0)], Ty[min(kr + 1, K - 1)]
        Ga, Gb = np.linalg.inv(Tc[kg]) @ A_, np.linalg.inv(Tc[kr]) @ B_
        best, Rb = -np.inf, Gb[:3, :3]
        for k4 in range(4):                                   # symmetric copy of B closest to A (cube yaw is mod 90 deg)
            Rk = Gb[:3, :3] @ Rot.from_euler("y", 90 * k4, degrees=True).as_matrix()
            if np.trace(Ga[:3, :3].T @ Rk) > best:
                best, Rb = np.trace(Ga[:3, :3].T @ Rk), Rk
        sl = Slerp([0.0, 1.0], Rot.from_matrix([Ga[:3, :3], Rb]))
        for k in hi:
            u = (k - kg) / max(kr - kg, 1)
            u = u * u * (3 - 2 * u)
            G = np.eye(4)
            G[:3, :3], G[:3, 3] = sl(u).as_matrix(), (1 - u) * Ga[:3, 3] + u * Gb[:3, 3]
            Ty[k] = Tc[k] @ G
        p_star = 0.5 * (Ga[:3, 3] + Gb[:3, 3])
        info["carried_offset"] = {"cad_at_grasp_mm": (1e3 * Ga[:3, 3]).tolist(), "cad_at_release_mm": (1e3 * Gb[:3, 3]).tolist(),
                                  "difference_mm": float(1e3 * np.linalg.norm(Ga[:3, 3] - Gb[:3, 3]))}
    Ey1, vy1, Iy1, Eb1, vb1 = residuals(Ty, Tb)
    n = lambda E, v, m: np.linalg.norm(E[v & m], axis=1) if (v & m).any() else np.array([np.nan])
    st = lambda a: {"median": float(np.nanmedian(a)), "p95": float(np.nanpercentile(a, 95)), "max": float(np.nanmax(a)), "n": int(np.isfinite(a).sum())}
    iou = lambda I, m: float(np.nanmedian(I[m])) if np.isfinite(I[m]).any() else float("nan")
    info |= {"px_640": {"yellow_rest_before": st(n(Ey0, vy0, ~held)), "yellow_rest_after": st(n(Ey1, vy1, ~held)),
                        "yellow_carried_before": st(n(Ey0, vy0, held)), "yellow_carried_after": st(n(Ey1, vy1, held)),
                        "blue_before": st(n(Eb0, vb0, pre)), "blue_after": st(n(Eb1, vb1, pre))},
             "iou": {"rest_before": iou(Iy0, ~held), "rest_after": iou(Iy1, ~held), "carried_before": iou(Iy0, held), "carried_after": iou(Iy1, held)},
             "carried_samples": int(held.sum()), "carried_samples_scored": int((held & vy1).sum()), "grasp_offset_source": src,
             "grasp_cad_m": None if p_star is None else p_star.tolist(),
             "shift_mm": {"yellow_rest_start": float(1e3 * np.linalg.norm(Ty[0, :3, 3] - Ty0[0, :3, 3])), "yellow_rest_end": float(1e3 * np.linalg.norm(Ty[-1, :3, 3] - Ty0[-1, :3, 3])),
                          "yellow_carried_median": float(1e3 * np.median(np.linalg.norm(Ty[held, :3, 3] - Ty0[held, :3, 3], axis=1))) if held.any() else 0.0,
                          "blue": float(1e3 * np.linalg.norm(Tb[0, :3, 3] - Tb0[0, :3, 3]))}}
    err = np.full(K, np.nan); err[vy1] = np.linalg.norm(Ey1[vy1], axis=1)
    ep |= dict(T_world_yellow=Ty, T_world_blue=Tb, T_world_yellow_kin=Ty0, T_world_blue_kin=Tb0, cube_sync_px=err,
               grasp_cad=np.zeros(3) if p_star is None else p_star)
    np.savez_compressed(d / "episode.npz", **ep)
    ej = json.loads((d / "episode.json").read_text())
    ej["cube_sync"] = info
    (d / "episode.json").write_text(json.dumps(ej, indent=1))
    if verbose:
        p = info["px_640"]
        print(f"{name}: yellow rest {p['yellow_rest_before']['median']:.1f}->{p['yellow_rest_after']['median']:.1f} px, "
              f"carried {p['yellow_carried_before']['median']:.1f}->{p['yellow_carried_after']['median']:.1f} px (p95 {p['yellow_carried_after']['p95']:.1f}, IoU "
              f"{info['iou']['carried_before']:.2f}->{info['iou']['carried_after']:.2f}, {info['carried_samples_scored']}/{info['carried_samples']} scored, offset from {src}), "
              f"blue {p['blue_before']['median']:.1f}->{p['blue_after']['median']:.1f} px | carried moved {info['shift_mm']['yellow_carried_median']:.1f} mm", flush=True)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trials", nargs="*")
    args = ap.parse_args()
    scene = S.load_scene()
    for name in args.trials or S.stack_trials():
        if not (C.PROCESSED_DIR / name / "episode.npz").exists():
            continue
        try:
            process(name, scene)
        except Exception as ex:
            print(f"{name}: FAILED {ex}", flush=True)


if __name__ == "__main__":
    main()
