"""Gripper + hand surface model for the nut batch, WITHOUT the nut.

data_curation.stack.scene builds the model from the depth points that move rigidly with the gripper in >= 15 % of the frames.
In this batch the carried nut does exactly that (about a quarter of the frames), so it became part of the "gripper"
and every pixel of a carried nut was excluded as gripper. Rebuilt here from the frames in which the gripper has left
its parking spot but holds nothing (before the grasp, and from 5 frames after the release; data_curation.nut.track).

    ML2_STACK_BATCH=nut python -m data_curation.nut.gripper_model
"""
import json

import numpy as np

from data_curation import config as C
from data_curation.dataset import RAYS, Trial, range_to_z, valid_depth_mask
from data_curation.stack import common as S


def build(voxel=0.006, min_frac=0.15, radius=0.30, ab_min=60.0):
    cnt, nf = {}, 0
    for n in S.stack_trials():
        p = C.PROCESSED_DIR / n / "cubes.json"
        j = json.loads(p.read_text()) if p.exists() else {"failed": 1}
        if "failed" in j:
            continue
        g, r = j["grasp_frame"], j["release_frame"]
        tr = Trial.open(n)
        gr = np.load(C.PROCESSED_DIR / n / "gripper.npz")
        moved = np.linalg.norm(gr["tcp_world"] - gr["tcp_world"][0], axis=1) > 0.06
        empty = (np.arange(tr.n) < g - 2) | (np.arange(tr.n) > r + 5)
        # only frames in which the gripper MOVES (> 2 cm over +-5 frames): a gripper parked away from its first position
        # makes the static scene (table, peg, the nut at rest) rigid with it for many frames
        P = gr["tcp_world"]
        moving = np.array([np.nanmax(np.linalg.norm(P[max(0, i - 5):i + 6] - P[i], axis=1)) > 0.02 if np.isfinite(P[i, 0]) else False for i in range(tr.n)])
        for i in np.flatnonzero(moved & moving & gr["base_ok"] & empty)[::3]:
            rng = tr.depth(i)
            ok = valid_depth_mask(rng) & (tr.ab(i) > ab_min)
            p3 = RAYS[ok] * range_to_z(rng)[ok][:, None]
            Tg = np.linalg.inv(gr["T_cam_gripper"][i])
            q = p3 @ Tg[:3, :3].T + Tg[:3, 3]
            q = q[np.linalg.norm(q, axis=1) < radius]
            for v in set(map(tuple, np.round(q / voxel).astype(int))):
                cnt[v] = cnt.get(v, 0) + 1
            nf += 1
    u, c = np.array(list(cnt)), np.array(list(cnt.values()))
    pts = (u[c >= min_frac * nf] * voxel).astype(np.float64)
    # drop every voxel inside the held nut's volume (+6 mm), at the median in-hand pose: whatever is there while the nut
    # is held IS the nut (the finger tips inside the handle are hidden by it anyway)
    from data_curation.nut import geometry as G
    geo = G.load()[0]
    Gs = [np.load(C.PROCESSED_DIR / n / "cubes.npz")["G"] for n in S.stack_trials() if (C.PROCESSED_DIR / n / "cubes.npz").exists()]
    Gm = S.mean_pose(Gs)
    q = (pts - Gm[:3, 3]) @ Gm[:3, :3]
    inside = np.zeros(len(q), bool)
    for cen, h in geo.boxes():
        inside |= (np.abs(q - cen) <= h + 0.006).all(1)
    pts = pts[~inside].astype(np.float32)
    print("removed", int(inside.sum()), "voxels inside the held nut")
    old = S.SCENE_DIR / "gripper_model_points.npy"
    if old.exists() and not (S.SCENE_DIR / "gripper_model_points_with_nut.npy").exists():
        old.rename(S.SCENE_DIR / "gripper_model_points_with_nut.npy")
    np.save(S.SCENE_DIR / "gripper_model_points.npy", pts)
    print({"frames": nf, "voxels": len(pts), "extent_m": [[float(a), float(b)] for a, b in zip(pts.min(0), pts.max(0))]})


if __name__ == "__main__":
    build()
