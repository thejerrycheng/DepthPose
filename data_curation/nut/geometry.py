"""Geometry of the nut-assembly objects, and their projection into the fixed Magic Leap camera.

Both objects are unions of boxes, in their own frame (metres, z up):

  nut   a square ring (outer side `outer`, square hole `hole`, thickness `thick`) with a rectangular handle tab
        (`handle_w` wide, `handle_l` long) on its +x side. Origin: ring centre, mid-thickness. The handle makes the
        frame unique (no symmetry), so the nut frame is used as it is in the tokens.
  peg   a square column (side `col`, top at `col_h` above the table) standing on a square base plate (side `plate`,
        thickness `plate_t`). Origin: plate centre ON THE TABLE (bottom face). 4-fold symmetric about z.

Dimensions are fitted to the recordings by data_curation.nut.measure (silhouettes against the colour masks, depth for heights)
and stored in nut_scene/objects.json; the defaults below are only the starting point of that fit.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from data_curation.stack import common as S

UNIT = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


@dataclass
class NutGeom:
    outer: float = 0.105
    hole: float = 0.060
    thick: float = 0.014
    handle_w: float = 0.040
    handle_l: float = 0.040

    def boxes(self):
        """(centre (3,), half size (3,)) of every box, in the nut frame."""
        a, h, t = self.outer / 2, self.hole / 2, self.thick / 2
        w = (a - h) / 2                                    # half width of a wall
        m = (a + h) / 2                                    # wall centre line
        out = [(np.array([m, 0, 0]), np.array([w, a, t])), (np.array([-m, 0, 0]), np.array([w, a, t])),
               (np.array([0, m, 0]), np.array([h, w, t])), (np.array([0, -m, 0]), np.array([h, w, t]))]
        out.append((np.array([a + self.handle_l / 2, 0, 0]), np.array([self.handle_l / 2, self.handle_w / 2, t])))
        return out

    @property
    def wall(self):
        return (self.outer - self.hole) / 2


@dataclass
class PegGeom:
    col: float = 0.040
    col_h: float = 0.200
    plate: float = 0.120
    plate_t: float = 0.005

    def boxes(self):
        p, c = self.plate / 2, self.col / 2
        return [(np.array([0, 0, self.plate_t / 2]), np.array([p, p, self.plate_t / 2])),
                (np.array([0, 0, (self.plate_t + self.col_h) / 2]), np.array([c, c, (self.col_h - self.plate_t) / 2]))]


def load(scene_dir=None):
    p = (scene_dir or S.SCENE_DIR) / "objects.json"
    j = json.loads(p.read_text())
    return NutGeom(**j["nut"]), PegGeom(**j["peg"]), j


def save(nut: NutGeom, peg: PegGeom, extra: dict, scene_dir=None):
    p = (scene_dir or S.SCENE_DIR) / "objects.json"
    p.write_text(json.dumps({"nut": asdict(nut), "peg": asdict(peg)} | extra, indent=1))


def corners(boxes, T):
    """World corners (n_boxes, 8, 3) of boxes under pose T (4x4)."""
    out = []
    for c, h in boxes:
        q = c + UNIT * h
        out.append(q @ T[:3, :3].T + T[:3, 3])
    return np.array(out)


def project(T_cam, K, P):
    """Points P (..., 3) in the SAME frame as the OpenCV camera pose T_cam -> pixels (..., 2), depth (...)."""
    Ti = np.linalg.inv(T_cam)
    q = P @ Ti[:3, :3].T + Ti[:3, 3]
    with np.errstate(all="ignore"):
        uv = np.stack([K[0, 0] * q[..., 0] / q[..., 2] + K[0, 2], K[1, 1] * q[..., 1] / q[..., 2] + K[1, 2]], -1)
    return uv, q[..., 2]


def silhouette(boxes, T, T_cam, K, shape, top_only=False):
    """Union of the projected boxes (bool mask). top_only: only the upward faces (z = +h) of each box."""
    m = np.zeros(shape, np.uint8)
    C = corners(boxes, T)
    uv, z = project(T_cam, K, C)
    for k in range(len(C)):
        if (z[k] <= 0).any():
            continue
        q = uv[k][UNIT[:, 2] > 0] if top_only else uv[k]
        cv2.fillConvexPoly(m, cv2.convexHull(np.round(q * 8).astype(np.int32)), 1, cv2.LINE_8, 3)
    return m > 0


def yaw_pose(x, y, z, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = [x, y, z]
    return T


def yaw_of(T):
    return float(np.arctan2(T[1, 0], T[0, 0]))


def iou(a, b):
    i = (a & b).sum()
    return float(i / max((a | b).sum(), 1))
