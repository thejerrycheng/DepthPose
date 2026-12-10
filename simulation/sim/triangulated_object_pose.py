"""HumanEgo-style object poses: keypoints triangulated from a head sweep."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter
import yaml
import cv2
import torch

from cotracker.predictor import CoTrackerPredictor
from huggingface_hub import hf_hub_download
from sim.depth_object_pose import DepthObjectPoseEstimator, _pose

ESTIMATOR_VERSION = "triangulation_head_sweep_v1"
REPO_ROOT = Path(__file__).resolve().parents[1]
KPTS_CFG = REPO_ROOT / "cfg/preprocess/base/KptsSelector.yaml"
TRIANGULATOR_CFG = REPO_ROOT / "cfg/preprocess/base/CamTriangulator.yaml"
COTRACKER_CFG = REPO_ROOT / "cfg/preprocess/base/CoTracker.yaml"
TRACKERS = ("cotracker3", "synthetic")
_COTRACKER = None  


def _load_yaml(path: Path) -> SimpleNamespace:
    return SimpleNamespace(**yaml.safe_load(path.read_text()))


def select_keypoints(mask: np.ndarray) -> list[tuple[int, int]]:
    cfg = _load_yaml(KPTS_CFG)

    def kernel(k):
        k = int(k)
        k = k if k % 2 == 1 else k + 1
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    m = mask.astype(np.uint8) * 255
    if cfg.kpts_patch_close:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel(cfg.kpts_close_kernel))

    if cfg.kpts_patch_erode:
        m = cv2.erode(m, kernel(cfg.kpts_erode_kernel), iterations=int(cfg.kpts_erode_iters))

    if cfg.kpts_use_inner_edge:
        eroded = cv2.erode(m, kernel(cfg.kpts_edge_erode_kernel), iterations=1)
        if np.count_nonzero(eroded) > cfg.kpts_min_edge_pixels:
            m = eroded
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if not contours:
        return []
    c = max(contours, key=cv2.contourArea).squeeze(1)

    if c.ndim < 2 or c.shape[0] < 10:
        return []

    c = np.roll(c, -np.lexsort((c[:, 0], c[:, 1]))[0], axis=0)
    dists = np.append(np.linalg.norm(np.diff(c, axis=0), axis=1), np.linalg.norm(c[-1] - c[0]))
    cum_dists = np.concatenate(([0], np.cumsum(dists)))
    total_len = cum_dists[-1]
    points = []
    for td in np.linspace(0, total_len, int(cfg.kpts_n_bands) * 2, endpoint=False):
        idx = int(np.clip(np.searchsorted(cum_dists, td) - 1, 0, len(c) - 1))

        if idx == len(c) - 1:
            p1, p2, d1, d2 = c[idx], c[0], cum_dists[idx], total_len

        else:
            p1, p2, d1, d2 = c[idx], c[idx + 1], cum_dists[idx], cum_dists[idx + 1]
        pt = p1 if d2 == d1 else p1 + (td - d1) / (d2 - d1) * (p2 - p1)
        points.append((int(round(pt[0])), int(round(pt[1]))))

    return points


def triangulate_dlt(poses, Ks, obs_uv, vis):
    A = []
    for i in range(len(poses)):
        if vis[i] == 0:
            continue
        u, v = obs_uv[i]
        fx, fy = Ks[i][0, 0], Ks[i][1, 1]
        cx, cy = Ks[i][0, 2], Ks[i][1, 2]
        un = (u - cx) / fx
        vn = (v - cy) / fy
        T_w2c = np.linalg.inv(poses[i])
        P = T_w2c[:3, :]
        A.append(un * P[2, :] - P[0, :])
        A.append(vn * P[2, :] - P[1, :])

    if len(A) < 4:
        return np.zeros(3), 0.0

    _, s, vh = np.linalg.svd(np.array(A))
    cond = s[0] / s[-1] if s[-1] != 0 else 0.0
    X = vh[-1]

    return X[:3] / X[3], cond


def ba_refine(p3d, poses, Ks, obs_uv, vis, f_scale):
    def res(x):
        pts = []
        for i in range(len(poses)):
            if vis[i] == 0:
                continue
            T_w2c = np.linalg.inv(poses[i])
            pc = T_w2c[:3, :3] @ x + T_w2c[:3, 3]

            if pc[2] < 1e-4:
                continue

            uv = Ks[i] @ pc
            pts.extend((uv[:2] / uv[2]) - obs_uv[i])

        return np.array(pts)

    return least_squares(res, p3d, loss="huber", f_scale=f_scale, max_nfev=60).x


def triangulate_tracks(tracks, vis, poses, Ks, cfg) -> np.ndarray:
    tracks = np.array(tracks, dtype=np.float64)
    count = tracks.shape[0]
    for n in range(tracks.shape[1]):
        for d in range(2):
            tracks[:, n, d] = savgol_filter(tracks[:, n, d], cfg.smooth_window, cfg.smooth_polyorder)

    indices = sorted(set(range(0, count, cfg.step)) | {count - 1})
    sub_poses, sub_Ks = [poses[i] for i in indices], [Ks[i] for i in indices]
    sub_tracks, sub_vis = tracks[indices], vis[indices]
    points = []

    for n in range(tracks.shape[1]):
        p3d, _ = triangulate_dlt(sub_poses, sub_Ks, sub_tracks[:, n], sub_vis[:, n])
        if np.allclose(p3d, 0.0):
            continue

        p3d = ba_refine(p3d, sub_poses, sub_Ks, sub_tracks[:, n], sub_vis[:, n], cfg.ba_f_scale)

        if not np.allclose(p3d, 0.0):
            points.append(p3d)
    return np.asarray(points)


def intrinsics(width: int, height: int, fovy_deg: float) -> np.ndarray:
    focal = 0.5 * height / np.tan(np.deg2rad(fovy_deg) / 2)
    return np.array([[focal, 0, width / 2 - 0.5], [0, focal, height / 2 - 0.5], [0, 0, 1.0]])


def project(points_world: np.ndarray, c2w: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cam = (points_world - c2w[:3, 3]) @ c2w[:3, :3]
    uv = cam @ K.T
    return uv[:, :2] / uv[:, 2:3], cam[:, 2]


def backproject(uv: np.ndarray, depth: np.ndarray, c2w: np.ndarray, K: np.ndarray) -> np.ndarray:
    rays = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))], axis=1)
    return c2w[:3, 3] + (rays * depth[:, None]) @ c2w[:3, :3].T


def tracker_noise(rng, frames: int, points: int, drift_px: float, jitter_px: float) -> np.ndarray:
    steps = rng.normal(0.0, drift_px, (frames, points, 2))
    steps[0] = 0.0
    noise = np.cumsum(steps, axis=0) + rng.normal(0.0, jitter_px, (frames, points, 2))
    noise[0] = 0.0  # query points are placed exactly
    return noise


class CoTracker3:
    def __init__(self):
        self.torch, self.cfg = torch, _load_yaml(COTRACKER_CFG)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        checkpoint = hf_hub_download(repo_id="facebook/cotracker3", filename="scaled_offline.pth")
        self.model = CoTrackerPredictor(checkpoint=checkpoint).to(self.device)

    def _letterbox(self, rgb):
        h, w = rgb.shape[:2]
        res = self.cfg.cotracker_res
        scale = res / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(rgb, (new_w, new_h))  # frames are already RGB (upstream converts BGR)
        pad_w, pad_h = res - new_w, res - new_h
        pad_l, pad_t = pad_w // 2, pad_h // 2
        square = cv2.copyMakeBorder(resized, pad_t, pad_h - pad_t, pad_l, pad_w - pad_l,
                                    cv2.BORDER_CONSTANT, value=(0, 0, 0))
        return square, scale, pad_l, pad_t

    def _chunk(self, frames_sq, queries):
        torch = self.torch
        video = torch.from_numpy(np.stack(frames_sq).astype(np.uint8)).permute(0, 3, 1, 2)[None]
        video = video.float().to(self.device)
        query = torch.tensor([[[0, x, y] for x, y in queries]], device=self.device).float()
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=self.device == "cuda"):
            tracks, vis = self.model(video, queries=query)
        return tracks[0].float().cpu().numpy(), vis[0].float().cpu().numpy()

    def track(self, frames_rgb: list[np.ndarray], keypoints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(T, N, 2) pixel tracks and (T, N) visibility for keypoints given on frame 0."""
        squares = [self._letterbox(frame) for frame in frames_rgb]
        scale, pad_l, pad_t = squares[0][1:]
        frames_sq = [square[0] for square in squares]
        queries = (keypoints * scale + [pad_l, pad_t]).tolist()
        count, chunk_size = len(frames_sq), self.cfg.cotracker_chunk_size
        tracks_sq = np.zeros((count, len(keypoints), 2), dtype=np.float32)
        vis = np.zeros((count, len(keypoints)), dtype=np.float32)
        for start in range(0, count - 1, chunk_size - 1):
            end = min(start + chunk_size, count)
            chunk_tracks, chunk_vis = self._chunk(frames_sq[start:end], queries)
            tracks_sq[start:end], vis[start:end] = chunk_tracks, chunk_vis
            queries = chunk_tracks[-1].tolist()
        tracks = (tracks_sq - [pad_l, pad_t]) / (scale + 1e-12)

        return tracks, vis


def _cotracker() -> CoTracker3:
    global _COTRACKER
    if _COTRACKER is None:
        _COTRACKER = CoTracker3()
    return _COTRACKER


class TriangulatedObjectPoseEstimator(DepthObjectPoseEstimator):
    def __init__(self, model, data, *, nut_body: int, peg_body: int | None, width: int = 640, height: int = 480,
                 anchor_shape: str = "square_nut", min_component_px: int = 0, latch_signal: str = "opening",
                 head_lookat=(0.06, 0.14, 0.84), head_distance_m: float = 0.65,
                 head_azimuth_deg: float = 180.0, head_elevation_deg: float = -45.0,
                 sweep_frames: int = 45, sweep_pan_m: float = 0.15, tracker: str = "cotracker3",
                 tracker_drift_px: float = 0.16, tracker_jitter_px: float = 0.7, seed: int = 0,
                 min_pixels: int = 50, latch_grasp_threshold: float = 0.5, latch_max_distance_m: float = 0.10):

        super().__init__(model, data, nut_body=nut_body, peg_body=peg_body, camera="agentview",
                         width=width, height=height, min_pixels=min_pixels,
                         latch_grasp_threshold=latch_grasp_threshold,
                         latch_max_distance_m=latch_max_distance_m, nut_tracking="latch",
                         anchor_shape=anchor_shape, min_component_px=min_component_px,
                         latch_signal=latch_signal)
        self.head_lookat = np.asarray(head_lookat, dtype=np.float64)
        self.head_distance_m, self.sweep_frames, self.sweep_pan_m = head_distance_m, sweep_frames, sweep_pan_m
        self.head_azimuth_deg, self.head_elevation_deg = head_azimuth_deg, head_elevation_deg
        if tracker not in TRACKERS:
            raise ValueError(f"tracker must be one of {TRACKERS}")
        self.tracker = tracker
        self.tracker_drift_px, self.tracker_jitter_px, self.seed = tracker_drift_px, tracker_jitter_px, seed
        self.rng = np.random.default_rng(seed)
        self.triangulator_cfg = _load_yaml(TRIANGULATOR_CFG)
        self.last_sweep = None  


    def settings(self) -> dict:
        return {"estimator": ESTIMATOR_VERSION, "width": self.width, "height": self.height,
                "head_lookat": self.head_lookat.tolist(), "head_distance_m": self.head_distance_m,
                "head_azimuth_deg": self.head_azimuth_deg, "head_elevation_deg": self.head_elevation_deg,
                "sweep_frames": self.sweep_frames, "sweep_pan_m": self.sweep_pan_m, "tracker": self.tracker,
                **({"tracker_drift_px": self.tracker_drift_px, "tracker_jitter_px": self.tracker_jitter_px,
                    "seed": self.seed} if self.tracker == "synthetic" else {}),
                "min_pixels": self.min_pixels,
                "latch_grasp_threshold": self.latch_grasp_threshold,
                "latch_max_distance_m": self.latch_max_distance_m, "nut_tracking": "latch",
                "anchor_shape": self.anchor_shape,
                "other_object": "none" if self._peg_bodies is None else "segmented",
                "min_component_px": self.min_component_px, "latch_signal": self.latch_signal}


    # ---------------- Head sweep ----------------
    def sweep_cameras(self):
        """MjvCameras along a sideways head translation, all fixating ``head_lookat``."""
        mujoco = self._mujoco
        az, el = np.deg2rad(self.head_azimuth_deg), np.deg2rad(self.head_elevation_deg)
        forward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        centre = self.head_lookat - self.head_distance_m * forward
        lateral = np.cross(forward, [0.0, 0.0, 1.0])
        lateral /= np.linalg.norm(lateral)
        cameras = []
        for offset in np.linspace(-self.sweep_pan_m, self.sweep_pan_m, self.sweep_frames):
            to_target = self.head_lookat - (centre + offset * lateral)
            camera = mujoco.MjvCamera()
            camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            camera.lookat[:] = self.head_lookat
            camera.distance = float(np.linalg.norm(to_target))
            camera.azimuth = float(np.rad2deg(np.arctan2(to_target[1], to_target[0])))
            camera.elevation = float(np.rad2deg(np.arcsin(to_target[2] / np.linalg.norm(to_target))))
            cameras.append(camera)
        return cameras


    def _render_view(self, camera, segmentation: bool):
        """RGB, depth (and body ids), plus the OpenCV camera-to-world pose of this view."""
        self.renderer.update_scene(self.data, camera=camera)
        rgb = self.renderer.render().copy()
        left, right = self.renderer.scene.camera[0], self.renderer.scene.camera[1]
        forward, up = np.array(left.forward, dtype=np.float64), np.array(left.up, dtype=np.float64)
        c2w = np.eye(4)
        c2w[:3, :3] = np.stack([np.cross(forward, up), -up, forward], axis=1)
        c2w[:3, 3] = 0.5 * (np.array(left.pos) + np.array(right.pos))
        self.renderer.enable_depth_rendering()
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        body = None
        if segmentation:
            self.renderer.enable_segmentation_rendering()
            seg = self.renderer.render().copy()
            self.renderer.disable_segmentation_rendering()
            ids, types = seg[..., 0], seg[..., 1]
            body = np.full(ids.shape, -1)
            is_geom = (types == self._mujoco.mjtObj.mjOBJ_GEOM) & (ids >= 0)
            body[is_geom] = self.model.geom_bodyid[ids[is_geom]]
        return rgb, depth, body, c2w


    def _synthetic_tracks(self, surface, views, K):
        """True projections (occlusion from the depth buffer) plus drift + jitter."""
        tracks, visible = [], []
        for _, depth, _, c2w in views:
            uv, z = project(surface, c2w, K)
            cols, rows = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
            inside = (cols >= 0) & (cols < self.width) & (rows >= 0) & (rows < self.height)
            seen = np.zeros(len(surface), dtype=bool)
            seen[inside] = depth[rows[inside], cols[inside]] >= z[inside] - 0.005  # not occluded
            tracks.append(uv)
            visible.append(seen)
        noise = tracker_noise(self.rng, len(views), len(surface), self.tracker_drift_px, self.tracker_jitter_px)
        return np.asarray(tracks) + noise, np.asarray(visible, dtype=float)


    def _initial_poses(self) -> tuple[np.ndarray, np.ndarray]:
        K = intrinsics(self.width, self.height, float(self.model.vis.global_.fovy))
        views = [self._render_view(camera, segmentation=(index == 0)) for index, camera in enumerate(self.sweep_cameras())]
        _, depth0, body0, c2w0 = views[0]
        selected = {}

        for name, bodies in self._objects():
            mask = self._mask(body0, bodies)
            if mask.sum() < self.min_pixels:
                raise RuntimeError(f"{name} not visible from the head camera at episode start")
            keypoints = np.asarray(select_keypoints(mask), dtype=np.float64).reshape(-1, 2)
            keypoints = keypoints[mask[keypoints[:, 1].astype(int), keypoints[:, 0].astype(int)]]

            if len(keypoints) < 3:  # KptsSelector gives up on slivers too thin to erode
                raise RuntimeError(f"{name}: too few keypoints ({len(keypoints)}) on its visible mask")

            surface = backproject(keypoints, depth0[keypoints[:, 1].astype(int), keypoints[:, 0].astype(int)], c2w0, K)
            selected[name] = (keypoints, surface)

        if self.tracker == "cotracker3":  # all objects' keypoints in one run, as upstream
            all_tracks, all_vis = _cotracker().track([view[0] for view in views],
                                                     np.concatenate([kp for kp, _ in selected.values()]))
            offsets = np.cumsum([0] + [len(kp) for kp, _ in selected.values()])
            tracked = {name: (all_tracks[:, a:b], all_vis[:, a:b])
                       for name, a, b in zip(selected, offsets[:-1], offsets[1:])}

        else:
            tracked = {name: self._synthetic_tracks(surface, views, K) for name, (_, surface) in selected.items()}

        poses, diagnostics = {}, {}

        for name, (keypoints, surface) in selected.items():
            tracks, visible = tracked[name]
            points = triangulate_tracks(tracks, (np.asarray(visible) > 0.5).astype(int), [v[3] for v in views], [K] * len(views), self.triangulator_cfg)
            
            if len(points) < 3:
                raise RuntimeError(f"{name}: fewer than 3 triangulated keypoints")

            poses[name] = _pose(points.mean(axis=0), self._rotation(name, points))
            diagnostics[name] = {"keypoints": keypoints, "surface": surface, "points": points, "tracks": tracks, "visible": visible}

        diagnostics["views"] = {"c2w": [view[3] for view in views], "K": K}
        self.last_sweep = diagnostics
        return poses["nut"], poses.get("peg")


KEYPOINT_DEPTH_VERSION = "keypoint_depth_lifter_v1"


class KeypointDepthObjectPoseEstimator(DepthObjectPoseEstimator):
    def __init__(self, model, data, *, nut_body: int, peg_body: int | None, camera: str = "agentview",
                 width: int = 640, height: int = 480, min_pixels: int = 50,
                 latch_grasp_threshold: float = 0.5, latch_max_distance_m: float = 0.10,
                 min_valid_depth_m: float = 0.1, max_valid_depth_m: float = 3.0, anchor_shape: str = "square_nut",
                 min_component_px: int = 0, latch_signal: str = "opening"):
        super().__init__(model, data, nut_body=nut_body, peg_body=peg_body, camera=camera, width=width,
                         height=height, min_pixels=min_pixels, latch_grasp_threshold=latch_grasp_threshold,
                         latch_max_distance_m=latch_max_distance_m, nut_tracking="latch",
                         anchor_shape=anchor_shape, min_component_px=min_component_px,
                         latch_signal=latch_signal)
        self.min_valid_depth_m, self.max_valid_depth_m = min_valid_depth_m, max_valid_depth_m
        self.last_keypoints = None


    def settings(self) -> dict:
        return {**super().settings(), "estimator": KEYPOINT_DEPTH_VERSION,
                "min_valid_depth_m": self.min_valid_depth_m, "max_valid_depth_m": self.max_valid_depth_m}


    def _initial_poses(self) -> tuple[np.ndarray, np.ndarray]:
        depth, body = self._render()
        poses, keypoints_by_object = {}, {}

        for name, bodies in self._objects():
            mask = self._mask(body, bodies)

            if mask.sum() < self.min_pixels:
                raise RuntimeError(f"{name} not visible from camera {self.camera!r} at episode start")
            keypoints = np.asarray(select_keypoints(mask), dtype=int).reshape(-1, 2)

            if len(keypoints) < 3:
                raise RuntimeError(f"{name}: too few keypoints ({len(keypoints)}) on its visible mask")
            cols, rows = keypoints[:, 0], keypoints[:, 1]
            d = depth[rows, cols]
            valid = mask[rows, cols] & (d >= self.min_valid_depth_m) & (d <= self.max_valid_depth_m)

            if valid.sum() < 3:
                raise RuntimeError(f"{name}: fewer than 3 keypoints with valid depth")

            points = self._backproject(rows[valid], cols[valid], d[valid])
            poses[name] = _pose(points.mean(axis=0), self._rotation(name, points))
            keypoints_by_object[name] = {"keypoints": keypoints[valid], "points": points}

        self.last_keypoints = keypoints_by_object

        return poses["nut"], poses.get("peg")
