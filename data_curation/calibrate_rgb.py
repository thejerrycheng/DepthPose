"""Estimate the RGB camera's pinhole intrinsics from the data itself (they are not recorded).

The depth->RGB extrinsic is known from the per-frame poses (rgb_poses vs depth_poses), so
every depth pixel has a 3D point in the RGB camera frame. For a candidate K = (f, cx, cy)
those points are projected into the RGB image, and the mutual information (MI) between the
log active-brightness value of the depth pixel and the blurred RGB grey value is computed;
MI peaks when the two images are registered. Coarse 1-D sweep over f, then coordinate
refinement over (f, cx, cy) with shrinking steps. Square pixels, no distortion.

    python -m data_curation.calibrate_rgb            # writes ml2/rgb_intrinsics.json (+ the sweep for the doc)
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from data_curation import config as C
from data_curation.dataset import Trial, list_trials

OUT = C.ML2_DIR / "rgb_intrinsics.json"


def build_samples(trial, frames, stride=2):
    data = []
    for i in frames:
        p, vu = trial.points_cam(i, stride=stride)
        a = np.log1p(trial.ab(i)[vu[:, 0], vu[:, 1]])
        T = np.linalg.inv(trial.T_world_rgb[i]) @ trial.T_world_depth[i]
        q = p @ T[:3, :3].T + T[:3, 3]
        g = cv2.GaussianBlur(cv2.cvtColor(trial.rgb(i), cv2.COLOR_RGB2GRAY).astype(np.float32), (5, 5), 1.5)
        data.append((q, a, g))
    return data


def mutual_information(data, f, cx, cy, bins=32):
    w, h = C.RGB_SIZE
    total = 0.0
    for q, a, g in data:
        z = q[:, 2]
        u, v = f * q[:, 0] / z + cx, f * q[:, 1] / z + cy
        m = (z > 0) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
        if m.sum() < 1000:
            return -1.0
        hist, _, _ = np.histogram2d(a[m], g[v[m].astype(int), u[m].astype(int)], bins=bins)
        pxy = hist / hist.sum()
        px, py = pxy.sum(1, keepdims=True), pxy.sum(0, keepdims=True)
        nz = pxy > 0
        total += float((pxy[nz] * np.log(pxy[nz] / (px @ py)[nz])).sum())
    return total / len(data)


def calibrate(data, f_grid=np.arange(500, 1500, 10)):
    sweep = np.array([mutual_information(data, f, C.RGB_SIZE[0] / 2, C.RGB_SIZE[1] / 2) for f in f_grid])
    x = np.array([f_grid[int(np.argmax(sweep))], C.RGB_SIZE[0] / 2, C.RGB_SIZE[1] / 2], dtype=float)
    best = mutual_information(data, *x)
    for step in (16.0, 8.0, 4.0, 2.0, 1.0, 0.5):
        improved = True
        while improved:
            improved = False
            for k in range(3):
                for s in (-step, step):
                    y = x.copy()
                    y[k] += s
                    v = mutual_information(data, *y)
                    if v > best + 1e-6:
                        best, x, improved = v, y, True
    return x, best, f_grid, sweep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=int, default=8, help="frames per trial used for MI")
    args = ap.parse_args()
    results = {}
    all_data = []
    for name in list_trials():
        tr = Trial.open(name)
        frames = np.linspace(5, tr.n - 5, args.frames).astype(int)
        data = build_samples(tr, frames)
        all_data += data
        x, mi, f_grid, sweep = calibrate(data)
        results[name] = {"f": x[0], "cx": x[1], "cy": x[2], "mi": mi,
                         "f_grid": f_grid.tolist(), "mi_sweep": sweep.tolist()}
        print(f"{name}: f={x[0]:.1f} cx={x[1]:.1f} cy={x[2]:.1f}  MI={mi:.3f}")
    x, mi, _, _ = calibrate(all_data)
    hfov = float(np.degrees(2 * np.arctan(C.RGB_SIZE[0] / 2 / x[0])))
    print(f"joint: f={x[0]:.1f} cx={x[1]:.1f} cy={x[2]:.1f}  MI={mi:.3f}  hfov={hfov:.1f} deg")
    OUT.write_text(json.dumps({"fx": x[0], "fy": x[0], "cx": x[1], "cy": x[2], "hfov_deg": hfov,
                               "method": "MI(AB, RGB grey) maximisation, python -m data_curation.calibrate_rgb",
                               "per_trial": results}, indent=1))


if __name__ == "__main__":
    main()
