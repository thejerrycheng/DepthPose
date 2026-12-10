"""Robot base registration for the nut batch: 4-DoF ICP (yaw + translation, base z axis = world up).

The free 6-DoF ICP of data_curation.stack.robot converged to an 8.5 deg tilt on this batch (69 % fitness): link0 is only partly in
the depth image and its mounting plate (2-3 cm under link0) falls into the selection band. The table is level (stack
batch: base axis 0.9 deg from the world vertical, free table fit 1.1 deg), so the base z axis is fixed to world +y and
only yaw and translation are fitted, on the points ABOVE the mounting plate, against the link0 surface above its flange.

    ML2_STACK_BATCH=nut python -m data_curation.nut.base      # -> nut_scene/robot_base.json
"""
from __future__ import annotations

import json

import mujoco
import numpy as np
from scipy.spatial import cKDTree

from data_curation.dataset import RAYS, Trial, range_to_z, transform, valid_depth_mask
from data_curation.stack import common as S
from data_curation.stack.robot import PANDA_XML, _body_cloud

A_BASE = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)      # base (z up) -> world (+y up) at yaw 0


def pose(yaw, t):
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = A_BASE @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    T[:3, 3] = t
    return T


def register(trials, y_lo, y_hi, verbose=True):
    import open3d as o3d
    sc = S.load_scene()
    T = sc["T_world_depth"]
    model = mujoco.MjModel.from_xml_path(str(PANDA_XML))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    M = np.asarray(_body_cloud(model, data, ["link0"], 40000).points)
    M = M[M[:, 2] > 0.02]                                          # link0 above its flange
    zs, abs_ = [], []
    for n in trials:
        tr = Trial.open(n)
        for i in range(0, min(tr.n, 40), 8):
            rng = tr.depth(i)
            zs.append(np.where(valid_depth_mask(rng), range_to_z(rng), np.nan))
            abs_.append(tr.ab(i))
    with np.errstate(all="ignore"):
        z = np.nanmedian(zs, 0)
    ok = np.isfinite(z) & (np.median(abs_, 0) > 70)
    P = transform(T, RAYS[ok] * z[ok][:, None])
    u = np.argwhere(ok)[:, 1]
    Q = P[(u < 230) & (P[:, 1] > y_lo) & (P[:, 1] < y_hi)]
    lab = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Q)).cluster_dbscan(0.02, 20))
    Q = Q[lab == np.bincount(lab[lab >= 0]).argmax()]
    Q = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Q)).voxel_down_sample(0.004).points)
    tree = cKDTree(M)
    best = None
    for yaw0 in np.radians(np.arange(0, 360, 15)):
        yaw, t = yaw0, np.array([Q[:, 0].mean(), y_lo - 0.02, Q[:, 2].mean()])
        for it in range(80):
            Tb = pose(yaw, t)
            q = (Q - Tb[:3, 3]) @ Tb[:3, :3]                        # data in the base frame
            d, j = tree.query(q)
            thr = 0.03 if it < 20 else 0.012 if it < 50 else 0.006
            w = d < thr
            if w.sum() < 50:
                break
            a, b = q[w], M[j[w]]                                    # minimise |R(dyaw) a + dt - b| with R about base z
            ca, cb = a.mean(0), b.mean(0)
            H = (a - ca)[:, :2].T @ (b - cb)[:, :2]
            dy = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
            c, s = np.cos(dy), np.sin(dy)
            Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            dt = cb - Rz @ ca
            # update: base' = base * (Rz, dt)^-1 applied to the data, i.e. the model moves by the inverse
            Tn = Tb @ np.linalg.inv(np.r_[np.c_[Rz, dt], [[0, 0, 0, 1]]])
            yaw = np.arctan2(-Tn[0, 1], Tn[0, 0]) if False else yaw - dy
            t = Tn[:3, 3]
        Tb = pose(yaw, t)
        q = (Q - Tb[:3, 3]) @ Tb[:3, :3]
        d, _ = tree.query(q)
        fit, rmse = float((d < 0.006).mean()), float(np.sqrt(np.mean(d[d < 0.006] ** 2))) if (d < 0.006).any() else 1.0
        score = fit - 50 * rmse
        if best is None or score > best[0]:
            best = (score, fit, rmse, Tb, yaw)
    _, fit, rmse, Tb, yaw = best
    out = {"T_world_base": Tb.tolist(), "icp_fitness": fit, "icp_rmse_mm": 1e3 * rmse, "points": int(len(Q)), "dof": "yaw + translation (base z = world +y)",
           "band_world_y_m": [y_lo, y_hi], "base_z_vs_world_up_deg": 0.0, "yaw_deg": float(np.degrees(yaw) % 360)}
    (S.SCENE_DIR / "robot_base.json").write_text(json.dumps(out, indent=1))
    if verbose:
        print(json.dumps({k: v for k, v in out.items() if k != "T_world_base"}, indent=1), "\norigin", np.round(Tb[:3, 3], 4))
    return out


if __name__ == "__main__":
    register(S.stack_trials()[:6], -0.475, -0.30)
