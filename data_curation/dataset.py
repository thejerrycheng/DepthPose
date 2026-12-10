"""Loader for one ML2 HumanEgo trial and the geometry helpers every stage shares.

Trial layout (all arrays have the frame index LAST, N = number of frames):

    <trial>/rgb_frames.npy        (720, 1280, 3, N) uint8   RGB order, PV/RGB camera
    <trial>/rgb_poses.npy         (4, 4, N)        float32  T_world_rgbcam (GL camera axes)
    <trial>/rgb_timestamps.npy    (N,)             int64    ns, device clock
    <trial>/depth_frames.npy      (480, 544, N)    float32  ray range in m, 0 = invalid
    <trial>/ab_frames.npy         (480, 544, N)    float32  active brightness (IR), saturates at 2000
    <trial>/depth_poses.npy       (4, 4, N)        float32  T_world_depthcam (GL camera axes)
    <trial>/depth_timestamps.npy  (N,)             int64    ns, device clock
    <trial>/sync_deltas_ns.npy    (N,)             int64    rgb_t - depth_t for each pair

    python -m data_curation.dataset                   # print the format summary of every trial
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from data_curation import config as C

ARRAYS = ("rgb_frames", "rgb_poses", "rgb_timestamps", "depth_frames", "ab_frames",
          "depth_poses", "depth_timestamps", "sync_deltas_ns")


def list_trials(root=C.RAW_DIR):
    return sorted(p.name for p in Path(root).iterdir() if (p / "depth_frames.npy").exists())


def _rays():
    """Unit-z OpenCV rays (x/z, y/z, 1) for every depth pixel, shape (H, W, 3)."""
    w, h = C.DEPTH_SIZE
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    return np.stack([(u - C.DEPTH_CX) / C.DEPTH_FX, (v - C.DEPTH_CY) / C.DEPTH_FY, np.ones_like(u)], -1)


RAYS = _rays()
RAY_NORM = np.linalg.norm(RAYS, axis=-1)


def range_to_z(rng):
    """Ray range (m) -> z-depth (m) on the depth pixel grid."""
    return rng / RAY_NORM if C.DEPTH_IS_RANGE else rng


def valid_depth_mask(rng):
    return (rng > C.DEPTH_MIN_M) & (rng < C.DEPTH_MAX_M)


def gl_pose_to_cv(T_world_gl):
    """T_world_cam with GL camera axes -> T_world_cam with OpenCV camera axes."""
    T = np.array(T_world_gl, dtype=np.float64)
    T[:3, :3] = T[:3, :3] @ C.CV_TO_GL
    return T


def transform(T, pts):
    return pts @ T[:3, :3].T + T[:3, 3]


@dataclass
class Trial:
    path: Path

    @classmethod
    def open(cls, name_or_path):
        p = Path(name_or_path)
        return cls(p if p.exists() else C.RAW_DIR / str(name_or_path))

    @property
    def name(self):
        return self.path.name

    def _load(self, key, mmap=True):
        return np.load(self.path / f"{key}.npy", mmap_mode="r" if mmap else None)

    @cached_property
    def n(self):
        return int(self._load("depth_timestamps").shape[0])

    # --- per-trial small arrays (loaded fully)
    @cached_property
    def depth_t(self):
        return self._load("depth_timestamps", False).astype(np.int64)

    @cached_property
    def rgb_t(self):
        return self._load("rgb_timestamps", False).astype(np.int64)

    @cached_property
    def t(self):
        """Seconds since the first depth frame."""
        return (self.depth_t - self.depth_t[0]) * 1e-9

    @cached_property
    def sync_deltas_ns(self):
        return self._load("sync_deltas_ns", False).astype(np.int64)

    @cached_property
    def T_world_depth_gl(self):
        return np.moveaxis(self._load("depth_poses", False), -1, 0).astype(np.float64)

    @cached_property
    def T_world_rgb_gl(self):
        return np.moveaxis(self._load("rgb_poses", False), -1, 0).astype(np.float64)

    @cached_property
    def T_world_depth(self):
        """(N, 4, 4) depth-camera poses with OpenCV camera axes."""
        return np.stack([gl_pose_to_cv(T) for T in self.T_world_depth_gl])

    @cached_property
    def T_world_rgb(self):
        return np.stack([gl_pose_to_cv(T) for T in self.T_world_rgb_gl])

    # --- per-frame images (memory-mapped)
    def depth(self, i):
        return np.asarray(self._load("depth_frames")[:, :, i], dtype=np.float32)

    def ab(self, i):
        return np.asarray(self._load("ab_frames")[:, :, i], dtype=np.float32)

    def rgb(self, i):
        return np.asarray(self._load("rgb_frames")[:, :, :, i])

    # --- geometry
    def points_cam(self, i, stride=1, mask=None):
        """Valid depth pixels of frame i as OpenCV camera-frame points (M, 3) and their (v, u)."""
        rng = self.depth(i)
        m = valid_depth_mask(rng)
        if mask is not None:
            m &= mask
        if stride > 1:
            sub = np.zeros_like(m)
            sub[::stride, ::stride] = True
            m &= sub
        vu = np.argwhere(m)
        z = range_to_z(rng)[m]
        return RAYS[m] * z[:, None], vu

    def points_world(self, i, stride=1, mask=None, T_world_cam=None):
        p, vu = self.points_cam(i, stride, mask)
        T = self.T_world_depth[i] if T_world_cam is None else T_world_cam
        return transform(T, p), vu

    def summary(self):
        dt = np.diff(self.depth_t) * 1e-6
        head = self.T_world_depth[:, :3, 3]
        rel = np.stack([np.linalg.inv(a) @ b for a, b in zip(self.T_world_depth, self.T_world_rgb)])
        valid = [float(valid_depth_mask(self.depth(i)).mean()) for i in range(0, self.n, max(1, self.n // 20))]
        out = {
            "trial": self.name,
            "frames": self.n,
            "duration_s": float(self.t[-1]),
            "rate_hz": float((self.n - 1) / self.t[-1]),
            "frame_dt_ms": {"mean": float(dt.mean()), "median": float(np.median(dt)),
                            "min": float(dt.min()), "max": float(dt.max()),
                            "duplicates": int((dt == 0).sum()), "gaps_gt_50ms": int((dt > 50).sum())},
            "rgb_minus_depth_ms": {"mean": float(np.mean(self.sync_deltas_ns) * 1e-6),
                                   "abs_max": float(np.abs(self.sync_deltas_ns).max() * 1e-6)},
            "head_path_m": float(np.linalg.norm(np.diff(head, axis=0), axis=1).sum()),
            "head_extent_m": (head.max(0) - head.min(0)).tolist(),
            "depth_to_rgb_translation_m": rel[:, :3, 3].mean(0).tolist(),
            "depth_to_rgb_translation_std_m": rel[:, :3, 3].std(0).tolist(),
            "valid_depth_fraction": float(np.mean(valid)),
            "files": {},
        }
        for k in ARRAYS:
            a = self._load(k)
            out["files"][k] = {"shape": list(a.shape), "dtype": str(a.dtype),
                               "MB": round((self.path / f"{k}.npy").stat().st_size / 1e6, 1)}
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(C.RAW_DIR))
    ap.add_argument("--json", help="also write the summaries to this file")
    args = ap.parse_args()
    summaries = [Trial.open(Path(args.root) / t).summary() for t in list_trials(args.root)]
    for s in summaries:
        print(f"\n== {s['trial']}: {s['frames']} frames, {s['duration_s']:.2f} s, {s['rate_hz']:.1f} Hz")
        for k, f in s["files"].items():
            print(f"   {k:18s} {str(tuple(f['shape'])):22s} {f['dtype']:8s} {f['MB']:8.1f} MB")
        d = s["frame_dt_ms"]
        print(f"   frame dt: median {d['median']:.1f} ms, range [{d['min']:.1f}, {d['max']:.1f}], "
              f"{d['duplicates']} duplicate stamps, {d['gaps_gt_50ms']} gaps > 50 ms")
        print(f"   rgb-depth sync: |max| {s['rgb_minus_depth_ms']['abs_max']:.1f} ms;  "
              f"head path {s['head_path_m']:.3f} m;  valid depth {100 * s['valid_depth_fraction']:.0f} %")
    if args.json:
        Path(args.json).write_text(json.dumps(summaries, indent=1))


if __name__ == "__main__":
    main()
