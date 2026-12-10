"""Shared constants and geometry for the static-camera stack pipeline."""
from __future__ import annotations

import json

import cv2
import numpy as np

from data_curation import config as C
from data_curation.dataset import Trial, list_trials

# Recording batch. Each batch was recorded with the camera (and possibly the robot) in ONE place, so it has its own
# shared scene: camera pose, clean background, table, robot base, appearance. `stack` = the first 57 trials;
# set ML2_STACK_BATCH to process another batch (its trials are <batch>_NNN, its scene <batch>_scene).
import os
BATCH = os.environ.get("ML2_STACK_BATCH", "stack")
PREFIX = BATCH + "_"
OUT_W, OUT_H = 640, 360                       # working RGB resolution (half of 1280 x 720)
SCALE = OUT_W / C.RGB_SIZE[0]
K_OUT = np.array([[C.K_RGB[0, 0] * SCALE, 0, C.K_RGB[0, 2] * SCALE],
                  [0, C.K_RGB[1, 1] * SCALE, C.K_RGB[1, 2] * SCALE], [0, 0, 1.0]])
SCENE_DIR = C.PROCESSED_DIR / (BATCH + "_scene")
# What the yellow cube is put ON. `stack`: the blue cube. Any other batch: a mark on the table (an X on a sheet of
# paper) - no second cube exists. To keep ONE description of the task for both ("put the yellow cube on top of the
# anchor"), the mark is represented as a VIRTUAL anchor cube sunk into the table directly under it, its top face
# flush with the table surface. Everything that would measure, draw or collide with the blue cube skips a virtual one.
VIRTUAL_ANCHOR = BATCH in ("pp",)
# Nut assembly batch (nut_NNN, recorded 2026-12-04): a white square nut with a handle is picked up and dropped over a static
# orange square peg (column on a base plate). The "yellow" slot of every file holds the NUT pose, the "blue" slot the PEG
# pose (static); geometry, measurement and drawing come from ml2.nut instead of the cube code.
NUT = BATCH.startswith("nut")
# Batches recorded after the first one are fast demonstrations (2-5 s): their grasp/release detection uses the robust
# rules (bridged gaps in the jaw-opening signal, contact referred to the opening held during the carry). The first
# batch keeps the original rules: its curation is frozen.
ROBUST_RELEASE = BATCH != "stack"
REAL_CUBES = ("yellow",) if VIRTUAL_ANCHOR else ("yellow", "blue")     # the cubes that physically exist in this batch


# Handheld gripper extent in the tracker's CAD frame (+x jaw axis, +y along the fingers, +z plate
# normal), metres. Generous on purpose: used only to EXCLUDE pixels, never to measure anything.
GRIPPER_BOX = np.array([[-0.11, 0.11], [-0.10, 0.19], [-0.17, 0.09]])

# OpenCV HSV bands (H 0-180) of the two cubes, measured on the recordings (docs Sec. cubes).
HSV = {"yellow": ((14, 45, 120), (40, 255, 255)), "blue": ((98, 110, 40), (132, 255, 255)),
       "nut": ((0, 0, 165), (180, 70, 255)), "peg": ((4, 110, 110), (26, 255, 255))}


def stack_trials():
    """Stack trials on disk; when the download manifest exists, only hash-verified ones (a trial that is
    still downloading has its arrays on disk but incomplete)."""
    names = [t for t in list_trials() if t.startswith(PREFIX)]
    man = C.PROCESSED_DIR / "logs" / (BATCH + "_real_manifest.json")
    if man.exists():
        ok = {k for k, v in json.loads(man.read_text()).items() if v.get("verified")}
        names = [t for t in names if t in ok]
    return names


def rgb_half(trial: Trial, i):
    """Frame i at OUT_W x OUT_H (area-averaged 2x2), RGB uint8."""
    return cv2.resize(trial.rgb(i), (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)


def project(T_world_cam, K, pts_world):
    """World points -> pixel (u, v) and camera z for an OpenCV camera pose T_world_cam."""
    T = np.linalg.inv(T_world_cam)
    q = np.asarray(pts_world, float).reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]
    with np.errstate(all="ignore"):
        uv = np.stack([K[0, 0] * q[:, 0] / q[:, 2] + K[0, 2], K[1, 1] * q[:, 1] / q[:, 2] + K[1, 2]], 1)
    return uv, q[:, 2]


def box_corners(box=GRIPPER_BOX):
    return np.array([[x, y, z] for x in box[0] for y in box[1] for z in box[2]])


def hull_mask(uv, shape, dilate=0):
    m = np.zeros(shape, np.uint8)
    uv = uv[np.isfinite(uv).all(1)]
    if len(uv) >= 3:
        cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
    if dilate:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1)))
    return m > 0


def splat_mask(uv, shape, dilate=0):
    """Mask of the pixels hit by projected points (u, v), dilated by `dilate` px."""
    m = np.zeros(shape, np.uint8)
    uv = np.round(uv[np.isfinite(uv).all(1)]).astype(int)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < shape[0])
    m[uv[ok, 1], uv[ok, 0]] = 1
    if dilate:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1)))
    return m > 0


def skin_mask(img_rgb, near=None):
    """Skin-coloured pixels (YCrCb box), opened to drop speckle. Only components that touch the right
    or bottom image border (where the arm enters) or overlap `near` (the gripper mask: the hand holds
    it) are kept, so skin-coloured static parts (the robot's brass connectors) are not masked."""
    ycc = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)
    m = cv2.inRange(ycc, (60, 138, 85), (255, 180, 130))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab = cv2.connectedComponents(m)
    keep = set(np.unique(lab[:, -3:])) | set(np.unique(lab[-3:, :]))
    if near is not None:
        keep |= set(np.unique(lab[near]))
    keep.discard(0)
    return np.isin(lab, list(keep))


def gripper_model():
    """Surface points of the handheld gripper + holding hand in the tracker CAD frame (data_curation.stack.gripper_model)."""
    return np.load(SCENE_DIR / "gripper_model_points.npy").astype(np.float64)


def colour_mask(img_rgb, name, close=5):
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, *HSV[name])
    if close:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    return m > 0


def mean_pose(Ts):
    """Element-wise median of poses, rotation re-orthonormalised (valid for a tight cluster)."""
    M = np.median(np.asarray(Ts), axis=0)
    U, _, Vt = np.linalg.svd(M[:3, :3])
    out = np.eye(4)
    out[:3, :3] = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    out[:3, 3] = M[:3, 3]
    return out


def load_scene():
    s = json.loads((SCENE_DIR / "scene.json").read_text())
    for k in ("T_world_depth", "T_world_rgb"):
        s[k] = np.array(s[k])
    s["bg"] = cv2.cvtColor(cv2.imread(str(SCENE_DIR / "background.png")), cv2.COLOR_BGR2RGB)
    s["bg_z"] = np.load(SCENE_DIR / "background_z.npy")
    return s


def target_pixel():
    """Pixel (u, v) of the placement mark in the 640 x 360 clean background: the compact dark blob on the white
    sheet (the X), as opposed to the sheet's long fold line. Cached in scene.json["target_px"]."""
    p = SCENE_DIR / "scene.json"
    sc = json.loads(p.read_text())
    if "target_px" in sc:
        return np.array(sc["target_px"], float)
    bg = cv2.cvtColor(cv2.imread(str(SCENE_DIR / "background.png")), cv2.COLOR_BGR2GRAY)
    big = cv2.resize(bg, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    paper = cv2.morphologyEx((big > 150).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(paper, 8)
    sheet = lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    filled = cv2.morphologyEx(sheet.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8)) > 0
    inner = cv2.erode(filled.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    local = cv2.blur(big.astype(np.float32), (41, 41))
    dark = inner & (big < local - 18)
    n, lab, st, cen = cv2.connectedComponentsWithStats(cv2.dilate(dark.astype(np.uint8), np.ones((5, 5), np.uint8)), 8)
    best = None
    for k in range(1, n):
        w, h, a = st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT], st[k, cv2.CC_STAT_AREA]
        if 12 <= w <= 90 and 12 <= h <= 90 and 0.5 < w / h < 2.0 and (best is None or a > best[0]):
            ys, xs = np.where((lab == k) & dark)
            best = (a, float(xs.mean()) / 2, float(ys.mean()) / 2)
    if best is None:
        raise RuntimeError("placement mark not found in the clean background")
    sc["target_px"] = [best[1], best[2]]
    p.write_text(json.dumps(sc, indent=1))
    return np.array(sc["target_px"], float)


def target_world(table_y):
    """World point of the placement mark: its pixel ray intersected with the horizontal table plane y = table_y."""
    sc = json.loads((SCENE_DIR / "scene.json").read_text())
    T = np.array(sc["T_world_rgb"], float)
    u, v = target_pixel()
    ray = T[:3, :3] @ np.array([(u - K_OUT[0, 2]) / K_OUT[0, 0], (v - K_OUT[1, 2]) / K_OUT[1, 1], 1.0])
    t = (table_y - T[1, 3]) / ray[1]
    return T[:3, 3] + t * ray
