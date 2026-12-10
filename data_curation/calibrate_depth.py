"""Self-calibrate the radial distortion of the ML2 depth lens from table flatness.

Model: a ray with ideal normalised coordinates x_u is recorded at x_d = x_u (1 + k1 r^2 + k2 r^4 + k3 r^6).
For each frame the table pixels are found once (RANSAC plane at k = 0, +-15 mm band); for a candidate k
the pixels are re-unprojected with the undistorted rays (range along the ray, Eq. 2 of the doc), a
least-squares plane is fitted and the RMS of residuals within 1 cm is taken. k minimises the mean over
frames (Nelder-Mead). Cross-validation fits on one trial and tests on the other.

    python -m data_curation.calibrate_depth          # writes ml2/depth_distortion.json
"""
from __future__ import annotations

import json

import numpy as np
import open3d as o3d
from scipy.optimize import minimize

from data_curation import config as C
from data_curation.dataset import RAYS, RAY_NORM, Trial, list_trials, valid_depth_mask

OUT = C.ML2_DIR / "depth_distortion.json"


def undistorted_rays(k, iters=8):
    xd, yd = RAYS[..., 0], RAYS[..., 1]
    xu, yu = xd.copy(), yd.copy()
    for _ in range(iters):
        r2 = xu ** 2 + yu ** 2
        f = 1 + k[0] * r2 + k[1] * r2 ** 2 + k[2] * r2 ** 3
        xu, yu = xd / f, yd / f
    return xu, yu


def table_samples(name, frames):
    tr = Trial.open(name)
    out = []
    for i in frames:
        rng = tr.depth(i)
        m = valid_depth_mask(rng)
        p = RAYS[m] * (rng / RAY_NORM)[m][:, None]
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.ascontiguousarray(p)))
        pl, _ = pc.segment_plane(0.008, 3, 3000)
        d = p @ np.array(pl[:3]) + pl[3]
        vu = np.argwhere(m)[np.abs(d) < 0.015]
        out.append((vu, rng[vu[:, 0], vu[:, 1]]))
    return out


def flatness_rms_mm(k, samples):
    xu, yu = undistorted_rays(k)
    tot = []
    for vu, r in samples:
        x, y = xu[vu[:, 0], vu[:, 1]], yu[vu[:, 0], vu[:, 1]]
        z = r / np.sqrt(1 + x * x + y * y)
        P = np.stack([x * z, y * z, z], 1)
        c = P.mean(0)
        _, _, vt = np.linalg.svd(P - c, full_matrices=False)
        d = (P - c) @ vt[2]
        tot.append(np.mean(d[np.abs(d) < 0.01] ** 2))
    return float(np.sqrt(np.mean(tot)) * 1e3)


def fit(samples):
    r = minimize(lambda k: flatness_rms_mm(k, samples), [0.0, 0.0, 0.0], method="Nelder-Mead",
                 options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 400})
    return r.x


def main():
    names = list_trials()
    S = {n: table_samples(n, np.arange(3, Trial.open(n).n, 12)) for n in names}
    cv = {}
    for a in names:
        for b in names:
            if a == b:
                continue
            k = fit(S[a])
            cv[f"fit_{a}_test_{b}"] = {"k": k.tolist(), "train_before": flatness_rms_mm([0, 0, 0], S[a]),
                                       "train_after": flatness_rms_mm(k, S[a]),
                                       "test_before": flatness_rms_mm([0, 0, 0], S[b]), "test_after": flatness_rms_mm(k, S[b])}
            c = cv[f"fit_{a}_test_{b}"]
            print(f"fit {a} -> test {b}: k={np.round(k, 4)}  train {c['train_before']:.2f}->{c['train_after']:.2f} mm, "
                  f"test {c['test_before']:.2f}->{c['test_after']:.2f} mm")
    allS = [s for n in names for s in S[n]]
    k = fit(allS)
    res = {"k": k.tolist(), "rms_before_mm": flatness_rms_mm([0, 0, 0], allS), "rms_after_mm": flatness_rms_mm(k, allS),
           "frames": len(allS), "cross_validation": cv, "method": "table flatness, python -m data_curation.calibrate_depth"}
    print(f"joint: k={np.round(k, 4)}  {res['rms_before_mm']:.2f} -> {res['rms_after_mm']:.2f} mm over {len(allS)} frames")
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
