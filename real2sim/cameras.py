"""Camera models for deployment. The policy was trained on Magic Leap 2 colour images; a different camera at the
SAME pose is used by (1) rendering / reading its own image and depth, (2) running perception on its native
frame, and (3) rectifying its colour image to the Magic Leap intrinsics for the policy. Step (3) is exact for a
camera at the same optical centre: pixels are related by the homography  H = K_ml2 K_cam^-1  (no depth needed).

    ml2     the recording camera (1280 x 720, fx = fy = 1038.5 px, 63.3 x 38.2 deg)
    d435    Intel RealSense D435 colour stream at 1280 x 720 with depth aligned to colour
            (nominal intrinsics; on the robot they are read from the device)

D435 depth model (librealsense depth-quality notes): RMS error = z^2 * subpixel / (f_depth * baseline) with
subpixel 0.08 px, baseline 50 mm, f_depth = 640 px at 1280 x 720 (0.76 mm at 0.55 m); no depth below 0.28 m.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from data_curation import config as C
from data_curation.stack import common as S


@dataclass
class Camera:
    name: str
    K: np.ndarray                 # colour intrinsics at 1280 x 720
    min_depth: float = 0.0        # m, nearer returns are invalid
    subpixel: float = 0.0         # stereo disparity noise (px); 0 = use sigma_mm instead
    f_depth: float = 640.0        # px, depth imager focal length at 1280 x 720
    baseline: float = 0.050       # m
    sigma_mm: float = 2.0         # constant depth noise when subpixel == 0 (the time-of-flight Magic Leap)

    @property
    def K_out(self):              # intrinsics of the 640 x 360 working image
        K = self.K.copy(); K[:2] *= S.SCALE
        return K

    def depth_sigma(self, z):
        return (z * z * self.subpixel / (self.f_depth * self.baseline)) if self.subpixel > 0 else np.full_like(z, 1e-3 * self.sigma_mm)

    def to_ml2(self):
        """Homography working image (this camera) -> working image (Magic Leap), same pose."""
        return S.K_OUT @ np.linalg.inv(self.K_out)

    def rectify(self, img):
        """This camera's 640 x 360 colour image as the Magic Leap camera would have taken it (the policy's input)."""
        if self.name == "ml2":
            return img
        return cv2.warpPerspective(img, self.to_ml2(), (S.OUT_W, S.OUT_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def from_ml2(self, img):
        """A Magic Leap working image (e.g. the recorded background) seen by this camera; outside the Magic Leap
        field of view the border is replicated (there is no recording of that part of the scene)."""
        if self.name == "ml2":
            return img
        return cv2.warpPerspective(img, np.linalg.inv(self.to_ml2()), (S.OUT_W, S.OUT_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def fov_deg(self):
        return float(np.degrees(2 * np.arctan(640 / self.K[0, 0]))), float(np.degrees(2 * np.arctan(360 / self.K[1, 1])))


ML2 = Camera("ml2", np.array(C.K_RGB, float))
# nominal D435 colour intrinsics at 1280 x 720 (69.4 x 42.5 deg). Unit-to-unit spread is about 1 %: use the device's own.
D435 = Camera("d435", np.array([[924.0, 0, 640.0], [0, 924.0, 360.0], [0, 0, 1.0]]), min_depth=0.28, subpixel=0.08, f_depth=640.0, baseline=0.050)
CAMERAS = {"ml2": ML2, "d435": D435}


# ----------------------------------------------------------------------------- a camera that is NOT at the training pose
def plane_homography(K1, T_world_c1, K2, T_world_c2, n, d):
    """Pixels of camera 1 -> pixels of camera 2 for points on the world plane n.X = d (the table)."""
    T21 = np.linalg.inv(T_world_c2) @ T_world_c1
    n1 = T_world_c1[:3, :3].T @ np.asarray(n, float)
    d1 = float(d - np.asarray(n, float) @ T_world_c1[:3, 3])
    return K2 @ (T21[:3, :3] + np.outer(T21[:3, 3], n1) / d1) @ np.linalg.inv(K1)


def jitter_pose(T_world_cam, rng, pos=0.04, rot_deg=4.0):
    """The camera moved by up to +-pos (m) along each of its axes and turned by up to +-rot_deg about each."""
    from scipy.spatial.transform import Rotation as Rot
    D = np.eye(4)
    D[:3, :3] = Rot.from_euler("xyz", rng.uniform(-rot_deg, rot_deg, 3), degrees=True).as_matrix()
    D[:3, 3] = rng.uniform(-pos, pos, 3)
    return np.asarray(T_world_cam, float) @ D


def covers(T_world_cam, K_out, points_world, margin=8):
    """True if every world point projects inside the 640 x 360 image with `margin` px to spare."""
    uv, z = S.project(T_world_cam, K_out, points_world)
    return bool((z > 0.05).all() and (uv[:, 0] > margin).all() and (uv[:, 0] < S.OUT_W - margin).all() and (uv[:, 1] > margin).all() and (uv[:, 1] < S.OUT_H - margin).all())


def reproject(rgb, xyz, valid, T_world_cam, table, T_world_train, K_train=None, rays_world=None):
    """Colour image of a camera at T_world_cam re-drawn from the TRAINING viewpoint (the policy's input when the
    deployment camera is not where the recording camera was). Every pixel is lifted to 3-D - by its measured depth,
    or, where depth is missing, by intersecting its ray with the table plane - and drawn into the training camera,
    far points first. Pixels nothing lands on (disocclusions, outside the field of view) are inpainted."""
    K = S.K_OUT if K_train is None else K_train
    n, d = np.asarray(table[0], np.float32), float(table[1])
    c = T_world_cam[:3, 3].astype(np.float32)
    ray = rays_world if rays_world is not None else None
    P = xyz.reshape(-1, 3).astype(np.float32).copy()
    ok = valid.reshape(-1).copy()
    if ray is not None:                                       # no depth: the ray's point on the table
        r = ray.reshape(-1, 3)
        den = r @ n
        t = (d - c @ n) / np.where(np.abs(den) > 1e-6, den, 1e-6)
        fill = ~ok & (t > 0.05) & (t < 5.0)
        P[fill] = c + r[fill] * t[fill, None]
        ok |= fill
    Ti = np.linalg.inv(T_world_train).astype(np.float32)
    q = P[ok] @ Ti[:3, :3].T + Ti[:3, 3]
    col = rgb.reshape(-1, 3)[ok]
    front = q[:, 2] > 0.05
    q, col = q[front], col[front]
    u = K[0, 0] * q[:, 0] / q[:, 2] + K[0, 2]
    v = K[1, 1] * q[:, 1] / q[:, 2] + K[1, 2]
    order = np.argsort(-q[:, 2])                              # far first, near points overwrite
    u, v, col = u[order], v[order], col[order]
    out = np.zeros((S.OUT_H, S.OUT_W, 3), np.uint8)
    hit = np.zeros((S.OUT_H, S.OUT_W), bool)
    for du in (0, 1):                                         # 2 x 2 footprint closes the gaps of a forward warp
        for dv in (0, 1):
            ui, vi = np.floor(u).astype(np.int32) + du, np.floor(v).astype(np.int32) + dv
            m = (ui >= 0) & (ui < S.OUT_W) & (vi >= 0) & (vi < S.OUT_H)
            out[vi[m], ui[m]] = col[m]
            hit[vi[m], ui[m]] = True
    holes = (~hit).astype(np.uint8)
    if holes.any():
        out = cv2.inpaint(out, holes, 3, cv2.INPAINT_TELEA) if holes.mean() < 0.35 else out
    return out, float(hit.mean())


def view_margin(T_world_cam, K_out, points_world):
    """Smallest distance (px) of the projected points from the image border; negative = some point is outside."""
    uv, z = S.project(T_world_cam, K_out, points_world)
    if (z <= 0.05).any():
        return -1e9
    return float(min(uv[:, 0].min(), S.OUT_W - uv[:, 0].max(), uv[:, 1].min(), S.OUT_H - uv[:, 1].max()))


def covering_pose(T_world_cam, K_out, points_world, backoff=(0.0, 0.05, 0.10, 0.15), pitch_deg=np.arange(-20, 20.5, 0.5), yaw_deg=np.arange(-8, 8.5, 1.0)):
    """The pose nearest to T_world_cam (least back-off along the optical axis, then the best-centred tilt and pan)
    from which the whole region is in view with at least 30 px to spare. The recording pose itself cuts the region
    off at the bottom of the image, so a camera that must see all of it cannot stay exactly there."""
    from scipy.spatial.transform import Rotation as Rot
    best = None
    for b in backoff:
        for p in pitch_deg:
            for y in yaw_deg:
                D = np.eye(4)
                D[:3, :3] = Rot.from_euler("xy", [p, y], degrees=True).as_matrix()
                D[2, 3] = -b
                T = np.asarray(T_world_cam, float) @ D
                m = view_margin(T, K_out, points_world)
                if best is None or m > best[0]:
                    best = (m, T, {"backoff_m": float(b), "pitch_deg": float(p), "yaw_deg": float(y), "margin_px": m})
        if best[0] >= 30:
            break
    return best[1], best[2]
