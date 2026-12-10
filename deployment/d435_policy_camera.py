"""Intel RealSense D435 as the camera of Deployment (same interface as ML2PolicyCamera):
    .cam            real2sim.cameras.Camera with the DEVICE's colour intrinsics (1280 x 720)
    .read()         -> rgb (360, 640, 3) uint8, xyz (360, 640, 3) world points, valid (360, 640)
    .T_world_cam    colour camera pose in the calibration's world frame (OpenCV axes)

Pose: T_world_cam = T_world_rgb(recording) @ C. The first guess (C = identity) is "the D435 stands where the Magic
Leap stood"; register_camera.py --camera d435 fits C against the arm (pose known from the joint encoders) and the
table, and saves it in camera_correction_d435.json. The camera must not be moved after that.
Depth is aligned to the colour image by librealsense; the policy image is rectified / re-projected to the training
camera by Deployment (real2sim.cameras).
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from real2sim.cameras import D435, Camera  # noqa: E402
from data_curation.stack import common as S  # noqa: E402

SERIAL = os.environ.get("D435_SERIAL", "017322074829")       # the D435 beside Ada (the D435i 215222078673 is Joe's scene camera)
W, H, FPS = 1280, 720, 30
# One correction per recording scene: the D435 stands in one place, but its pose is stored relative to the camera that
# recorded the task's demonstrations (stack: camera_correction_d435.json, another batch: ..._<batch>.json).
CORRECTION = os.path.join(HERE, "calibration", "camera_correction_d435.json" if S.BATCH == "stack" else f"camera_correction_d435_{S.BATCH}.json")


class D435PolicyCamera:
    name = "d435"

    def __init__(self, scene=None, calib=None, use_correction=True, min_depth=0.28, max_depth=1.5):
        import pyrealsense2 as rs
        self.scene = scene or json.loads((S.SCENE_DIR / "scene.json").read_text())
        self.calib = calib or json.loads((S.SCENE_DIR / "calibration.json").read_text())
        self.T_rec_rgb = np.array(self.scene["T_world_rgb"], float)
        self.table_n = np.array(self.calib["table"]["normal"], float)
        self.table_d = float(self.calib["table"]["offset_m"])
        self.C, self.correction, self.T_rec_live = np.eye(4), None, None
        if use_correction and os.path.exists(CORRECTION):
            self.correction = json.load(open(CORRECTION))
            self.C = np.array(self.correction["C_cam"], float)
        # librealsense gives the camera to ONE program. The hub (d435_hub.py) is that program and shares the newest
        # colour + aligned depth pair with every reader, so the GUI's camera tile, a check and a policy run can all
        # read at once. This class never opens the camera itself.
        self.hub, self.pipe, self._n = None, None, None
        if True:
            import data_collection.d435_hub as d435_hub
            self._hub_mod = d435_hub
            self.hub = d435_hub.Reader()
            self.scale = float(self.hub.meta["depth_scale"])
            self.K_full = np.array(self.hub.meta["K"], float)
        self.cam = Camera("d435", self.K_full, min_depth=min_depth, subpixel=D435.subpixel, f_depth=D435.f_depth, baseline=D435.baseline)
        self.min_depth, self.max_depth = min_depth, max_depth
        K = self.cam.K_out
        u, v = np.meshgrid(np.arange(S.OUT_W, dtype=np.float32), np.arange(S.OUT_H, dtype=np.float32))
        self.rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).astype(np.float32)
        if self.pipe is not None:
            for _ in range(20):                               # let auto-exposure settle
                self.pipe.wait_for_frames(3000)
        elif float(self.hub.meta.get("frames", 0)) < 30:     # a hub that has only just opened the camera
            for _ in range(20):
                self._n = self.hub.read(newer_than=self._n, timeout=4.0, depth=False)[0]

    @property
    def T_world_cam(self):
        return self.T_rec_rgb @ self.C

    def read(self):
        if self.pipe is not None:
            fr = self.align.process(self.pipe.wait_for_frames(2000))
            rgb = np.asanyarray(fr.get_color_frame().get_data())
            z = np.asanyarray(fr.get_depth_frame().get_data()).astype(np.float32) * self.scale
        else:
            if not self.hub.fresh():                          # the hub stopped (idle) or restarted: attach again
                self.hub.close()
                self.hub, self._n = self._hub_mod.Reader(), None
            self._n, _, rgb, z16 = self.hub.read(newer_than=self._n, timeout=3.0)   # always a NEW frame, like wait_for_frames
            z = z16.astype(np.float32) * self.scale
        rgb = cv2.resize(rgb, (S.OUT_W, S.OUT_H), interpolation=cv2.INTER_AREA)
        z = cv2.resize(z, (S.OUT_W, S.OUT_H), interpolation=cv2.INTER_NEAREST)      # never average depth across an edge
        valid = (z > self.min_depth) & (z < self.max_depth)
        k = np.ones((3, 3), np.uint8)                          # drop flying pixels at depth edges
        zmax, zmin = cv2.dilate(z, k), cv2.erode(np.where(z > 0, z, 1e3).astype(np.float32), k)
        valid &= (zmax - zmin) < 0.03 * np.maximum(z, 1e-3)
        T = self.T_world_cam
        xyz = (self.rays * z[..., None]) @ T[:3, :3].T.astype(np.float32) + T[:3, 3].astype(np.float32)
        return np.ascontiguousarray(rgb), xyz, valid

    def check_alignment(self, frames=6):
        """Live table plane vs the calibrated one (the D435 measures the black table well). (ok, message)."""
        P = np.concatenate([(lambda f: f[1][f[2]])(self.read()) for _ in range(frames)])
        h = P @ self.table_n - self.table_d
        near = np.abs(h) < 0.08
        if near.sum() < 5000:
            return False, f"too few points near the calibrated table plane ({int(near.sum())})"
        hist, edges = np.histogram(h[near], bins=160, range=(-0.08, 0.08))
        off = float(edges[np.argmax(hist)] + 0.0005)
        sel = P[np.abs(h - off) < 0.008]
        n = np.linalg.svd(sel - sel.mean(0), full_matrices=False)[2][-1]
        ang = float(np.degrees(np.arccos(min(1.0, abs(n @ self.table_n)))))
        return abs(off) < 0.012 and ang < 2.0, f"live table vs calibration: offset {1e3 * off:+.1f} mm, tilt {ang:.1f} deg ({len(sel)} points)"

    def close(self):
        try:
            if self.pipe is not None:
                self.pipe.stop()
            if self.hub is not None:
                self.hub.close()                              # the hub itself keeps serving other readers
        except Exception:
            pass
