"""Magic Leap 2 (MagicLeapExplore app) as the camera of Deployment class.

Deployment expects, per frame, at the 640 x 360 working resolution:
    rgb    (360, 640, 3) uint8, RGB order
    xyz    (360, 640, 3) world points per colour pixel (depth registered onto the colour image)
    valid  (360, 640) bool
and a Camera model (.cam) whose 1280 x 720 intrinsics describe that working image (K_out = K / 2).

World frame. Every calibration Deployment loads (robot base, table plane, the training camera pose) is in the
head-tracking world of the RECORDING session. The live headset has its own world, re-created each session. They
are aligned by assuming the headset sits on its cradle exactly where it was during recording:
    T_rec_live = T_world_rgb(recording) @ inv(T_world_rgb(live, now))
check_alignment() then verifies that assumption against the calibrated table plane, and the deployment refuses
to start if the live table is not where the calibration says (headset moved, re-seated, or the cradle bumped).

Colour: the app streams 640 x 480 (fx 504). It is undistorted and the middle 360 rows are kept; the resulting
pinhole camera is described by .cam, and Deployment rectifies it to the training camera for the policy.
"""
from __future__ import annotations

import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

from real2sim.cameras import Camera  # noqa: E402
from data_curation import config as C  # noqa: E402
from data_curation.dataset import RAY_NORM, RAYS, gl_pose_to_cv  # noqa: E402
from data_curation.stack import common as S  # noqa: E402

# Explore RGB stream, 640 x 480 (ml2ss-ml2ss_updated/rgb_depth_yes_sync.py)
K_STREAM = np.array([[504.1536, 0, 318.4789], [0, 504.0500, 242.5320], [0, 0, 1.0]])
D_STREAM = np.array([0.10244775, -0.36394250, 0.00038877, 0.00057005, 0.38193300])
CROP_TOP = 60                                                      # rows 60..419 of 480 -> 360
AB_MIN = 50.0
TABLE_TOL_M, TABLE_TOL_DEG = 0.012, 3.0                            # alignment check


def _flying(z, rel=0.03):
    k = np.ones((3, 3), np.uint8)
    zmax = cv2.dilate(z, k)
    zmin = cv2.erode(np.where(z > 0, z, 1e3).astype(np.float32), k)
    return (zmax - zmin) < rel * np.maximum(z, 1e-3)


class ML2PolicyCamera:
    def __init__(self, scene=None, calib=None, use_correction=True):
        import json
        self.scene = scene or json.loads((S.SCENE_DIR / "scene.json").read_text())
        self.calib = calib or json.loads((S.SCENE_DIR / "calibration.json").read_text())
        self.T_rec_rgb = np.array(self.scene["T_world_rgb"], float)
        self.table_n = np.array(self.calib["table"]["normal"], float)
        self.table_d = float(self.calib["table"]["offset_m"])
        # undistort + crop -> pinhole working image
        self.K_work = K_STREAM.copy()
        self.K_work[1, 2] -= CROP_TOP
        self.map1, self.map2 = cv2.initUndistortRectifyMap(K_STREAM, D_STREAM, None, K_STREAM, (640, 480), cv2.CV_16SC2)
        K1280 = self.K_work.copy()
        K1280[:2] /= S.SCALE                                       # Camera stores 1280 x 720 intrinsics
        self.cam = Camera("ml2_explore", K1280, sigma_mm=2.0)
        # The headset serves each stream to ONE client. The hub (ml2_hub.py) is that client and shares the newest
        # depth + colour pair with every reader, so the GUI's camera tile can watch while the policy runs.
        from data_collection.ml2_hub import HubStream                               # the hub is the ONLY owner of the headset's streams
        self.stream = HubStream().__enter__()
        self.T_rec_live, self.T_world_cam, self.last_stamp = None, None, None
        # camera-frame extrinsic correction fitted against the robot by register_camera.py (identity if none saved)
        self.C, self.correction = np.eye(4), None
        p = os.path.join(HERE, "calibration", "camera_correction.json")
        pb = os.path.join(HERE, f"camera_correction_{S.BATCH}.json")   # the correction is relative to the camera that RECORDED the task
        if S.BATCH != "stack" and os.path.exists(pb):
            p = pb
        if use_correction and os.path.exists(p):
            self.correction = json.load(open(p))
            self.C = np.array(self.correction["C_cam"], float)

    # ------------------------------------------------------------------ frames
    def _packets(self, timeout=None):
        """Newest depth packet and the colour packet nearest to it in time. The stream needs ~10 s to deliver its
        first frames after connecting, so the first call waits up to 25 s; later calls 3 s."""
        timeout = timeout if timeout is not None else (25.0 if self.last_stamp is None else 3.0)
        t0 = time.time()
        while time.time() - t0 < timeout:
            stamp, d = self.stream.depth.get_most_recent_frame()
            if d is not None and stamp != self.last_stamp:
                _, r = self.stream.rgb.get_nearest(d.timestamp)
                if r is not None:
                    self.last_stamp = stamp
                    return d, r
            time.sleep(0.002)
        raise TimeoutError("no frame from the Magic Leap (is MagicLeapExplore in front and streaming?)")

    def read(self):
        """-> rgb, xyz (recording world), valid at 640 x 360 (the order Deployment.look / plan take)."""
        d, r = self._packets()
        T_live_rgb = gl_pose_to_cv(np.asarray(r.pose))
        T_live_dep = gl_pose_to_cv(np.asarray(d.pose))
        if self.T_rec_live is None:                                # first frame: align live world to the recording world
            self.T_rec_live = self.T_rec_rgb @ self.C @ np.linalg.inv(T_live_rgb)
        T_rgb = self.T_rec_live @ T_live_rgb                       # colour camera in the recording world (OpenCV axes)
        T_dep = self.T_rec_live @ T_live_dep
        self.T_world_cam = T_rgb
        bgr = cv2.remap(np.asarray(r.payload.image), self.map1, self.map2, cv2.INTER_LINEAR)[CROP_TOP:CROP_TOP + S.OUT_H]
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        rng, ab = np.asarray(d.payload.depth, np.float32), np.asarray(d.payload.ab, np.float32)
        z = rng / RAY_NORM
        ok = (rng > C.DEPTH_MIN_M) & (rng < C.DEPTH_MAX_M) & (ab > AB_MIN) & _flying(z.astype(np.float32))
        Pw = (RAYS[ok] * z[ok][:, None]) @ T_dep[:3, :3].T + T_dep[:3, 3]
        xyz, valid = self.register(Pw, T_rgb)
        return rgb, xyz, valid

    def register(self, Pw, T_world_rgb):
        """Depth points (world) -> organised colour-pixel grid with a z-buffer (nearest point wins), 1-px dilation."""
        Tcw = np.linalg.inv(T_world_rgb)
        q = Pw @ Tcw[:3, :3].T + Tcw[:3, 3]
        front = q[:, 2] > 0.05
        q, Pw = q[front], Pw[front]
        u = np.round(self.K_work[0, 0] * q[:, 0] / q[:, 2] + self.K_work[0, 2]).astype(int)
        v = np.round(self.K_work[1, 1] * q[:, 1] / q[:, 2] + self.K_work[1, 2]).astype(int)
        inb = (u >= 0) & (u < S.OUT_W) & (v >= 0) & (v < S.OUT_H)
        u, v, zc, Pw = u[inb], v[inb], q[inb, 2], Pw[inb]
        order = np.argsort(-zc)                                    # far first, near overwrites
        zbuf = np.zeros((S.OUT_H, S.OUT_W), np.float32)
        xyz = np.zeros((S.OUT_H, S.OUT_W, 3), np.float32)
        zbuf[v[order], u[order]] = zc[order]
        xyz[v[order], u[order]] = Pw[order]
        valid = zbuf > 0
        # the depth grid is coarser than the colour grid: fill single-pixel holes from the nearest neighbour
        k = np.ones((3, 3), np.uint8)
        zfill = cv2.erode(np.where(valid, zbuf, 1e3), k)
        hole = ~valid & (zfill < 1e3)
        if hole.any():
            for ch in range(3):
                src = np.where(valid, xyz[..., ch], 0).astype(np.float32)
                cnt = cv2.filter2D(valid.astype(np.float32), -1, k.astype(np.float32))
                avg = cv2.filter2D(src, -1, k.astype(np.float32)) / np.maximum(cnt, 1)
                xyz[..., ch] = np.where(hole, avg, xyz[..., ch])
            valid = valid | hole
        return xyz, valid

    # ------------------------------------------------------------------ calibration check
    def check_alignment(self, frames=10):
        """The live table must lie on the calibrated table plane. Returns (ok, message)."""
        H = []
        for _ in range(frames):
            _, xyz, valid = self.read()
            P = xyz[valid]
            h = P @ self.table_n - self.table_d
            H.append(P[np.abs(h) < 0.05])
        P = np.concatenate(H)
        if len(P) < 2000:
            return False, f"too few points near the calibrated table plane ({len(P)}): headset not where it was during recording?"
        h = P @ self.table_n - self.table_d
        hist, edges = np.histogram(h, bins=100, range=(-0.05, 0.05))
        off = float(edges[np.argmax(hist)] + 0.0005)
        near = P[np.abs(h - off) < 0.01]
        c = near.mean(0)
        n = np.linalg.svd(near - c, full_matrices=False)[2][-1]
        ang = float(np.degrees(np.arccos(min(1.0, abs(n @ self.table_n)))))
        msg = f"live table vs calibration: offset {1e3 * off:+.1f} mm, tilt {ang:.1f} deg ({len(near)} points)"
        return abs(off) < TABLE_TOL_M and ang < TABLE_TOL_DEG, msg

    def close(self):
        """Stop the stream processes. ml2ss's own shutdown can hang, and a process left behind keeps the headset's
        one-client stream busy for whoever comes next, so after 3 s every descendant process is killed."""
        import signal
        import threading

        def descendants(pid):
            out = []
            try:
                kids = open(f"/proc/{pid}/task/{pid}/children").read().split()
            except OSError:
                kids = []
            for k in kids:
                out += descendants(int(k)) + [int(k)]
            return out
        kids = descendants(os.getpid())
        t = threading.Thread(target=lambda: self.stream.__exit__(None, None, None), daemon=True)
        t.start()
        t.join(3.0)
        for k in kids:
            try:
                os.kill(k, signal.SIGKILL)
            except OSError:
                pass
