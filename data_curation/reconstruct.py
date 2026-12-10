"""Dense 3D reconstruction (RGB-D SLAM) of the workspace from one ML2 trial.

Pipeline (each stage is switchable so versions can be compared, see VERSIONS):
  1. depth preprocessing  range -> z, valid band, flying-pixel removal, optional bilateral
  2. dynamic masking      tracked-gripper box + multi-view background model (hand / arm / held object)
  3. colour registration  every depth pixel is projected into the RGB frame (calibrated K_RGB)
  4. poses                ML2 head tracking, optionally refined by frame-to-model point-to-plane ICP
                          (alternating fuse -> track, `icp_rounds` times) with outlier gating
  5. fusion               scalable TSDF (Open3D) -> triangle mesh (marching cubes) and point cloud
  6. evaluation           on HELD-OUT frames (never fused): render the mesh into the depth camera and
                          compare with the measured range on static pixels; table-plane flatness

    python -m data_curation.reconstruct trial_1                 # best version (DEFAULT_VERSION)
    python -m data_curation.reconstruct trial_1 --version v0    # one version
    python -m data_curation.reconstruct --all-versions          # every version on every trial (docs E6)

Outputs data/processed/<trial>/recon/<version>/: mesh.ply, cloud.ply, poses.npy (N,4,4 OpenCV
T_world_depth), metrics.json.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, replace

import cv2
import numpy as np
import open3d as o3d

from data_curation import config as C
from data_curation.dataset import RAYS, RAY_NORM, Trial, list_trials, range_to_z, transform, valid_depth_mask

# Gripper bounding box in the CAD frame (m), generous enough to cover the body, both fingers and a
# held object; derived from the marker model (docs Sec. 3).
GRIPPER_BOX_CAD = (np.array([-0.16, -0.06, -0.10]), np.array([0.16, 0.22, 0.12]))


@dataclass(frozen=True)
class ReconConfig:
    name: str = "v?"
    note: str = ""
    voxel: float = 0.004              # TSDF voxel (m)
    trunc_vox: float = 4.0            # truncation = trunc_vox * voxel
    flying_px: bool = False           # drop pixels at depth discontinuities
    flying_rel: float = 0.03          # |dz| / z threshold over a 3x3 neighbourhood
    bilateral: bool = False
    mask_gripper: bool = False
    mask_background: bool = False     # multi-view background model
    bg_percentile: float = 70.0
    bg_tol: float = 0.015             # m, a pixel this much in front of the background is dynamic
    icp_rounds: int = 0
    icp_dist: tuple = (0.02, 0.01, 0.006)
    icp_max_corr_t: float = 0.03      # reject an ICP update larger than this (m) ...
    icp_max_corr_r: float = 3.0       # ... or this (deg) relative to the ML2 pose
    smooth_sigma: float = 0.0         # temporal Gaussian smoothing of the ICP correction (frames)
    held_out_every: int = 5           # every k-th frame is reserved for evaluation
    color: str = "rgb"                # "rgb" (registered) or "ab"
    distortion: tuple = ()            # radial (k1, k2, k3) of the depth lens; () = pinhole as recorded
    ab_min: float = 0.0               # drop pixels whose IR amplitude is below this (ToF noise ~ 1/amplitude)
    dyn_dilate: int = 7               # dilation (px) of the dynamic mask used for fusion
    clean_min_tris: int = 0           # drop connected mesh components smaller than this (floaters)
    taubin_iters: int = 0             # Taubin (non-shrinking) smoothing iterations on the mesh
    arm_connect: bool = False         # mask everything above the table that is connected to the tracked gripper


VERSIONS = {
    "v0": ReconConfig("v0", "raw depth, ML2 poses, no masking"),
    "v1": ReconConfig("v1", "+ flying-pixel removal", flying_px=True),
    "v2": ReconConfig("v2", "+ gripper mask", flying_px=True, mask_gripper=True),
    "v3": ReconConfig("v3", "+ background model (hand/arm)", flying_px=True, mask_gripper=True, mask_background=True),
    "v4": ReconConfig("v4", "+ frame-to-model ICP (2 rounds)", flying_px=True, mask_gripper=True,
                      mask_background=True, icp_rounds=2),
    "v5": ReconConfig("v5", "+ ICP correction smoothing, 3 mm voxels", flying_px=True, mask_gripper=True,
                      mask_background=True, icp_rounds=2, smooth_sigma=2.0, voxel=0.003),
    "v6": ReconConfig("v6", "+ depth-lens radial distortion (self-calibrated)", flying_px=True, mask_gripper=True,
                      mask_background=True, icp_rounds=2, smooth_sigma=2.0, voxel=0.003,
                      distortion=C.DEPTH_DISTORTION),
    "v7": ReconConfig("v7", "+ IR-confidence filter (AB >= 40), wider dynamic mask", flying_px=True, mask_gripper=True,
                      mask_background=True, icp_rounds=2, smooth_sigma=2.0, voxel=0.003,
                      distortion=C.DEPTH_DISTORTION, ab_min=40.0, dyn_dilate=15),
}
VERSIONS["v8"] = replace(VERSIONS["v7"], name="v8", note="+ mesh clean-up (floaters < 300 tris, Taubin x5)",
                         clean_min_tris=300, taubin_iters=5)
VERSIONS["v9"] = replace(VERSIONS["v8"], name="v9", note="+ joint map of both trials (shared ML2 world frame)")
# v9 is a negative result (objects were moved between trials; docs E6): v10 builds on v8, per trial
VERSIONS["v10"] = replace(VERSIONS["v8"], name="v10", note="v8 + arm mask (connected to gripper above table)", arm_connect=True)
JOINT_VERSIONS = {"v9"}
EVAL_DYN_EXTRA_DILATE = 8      # px added around the dynamic mask for the evaluation set (all versions)
EVAL_AB_CONF = 40.0            # "confident" evaluation subset: IR amplitude >= this
DEFAULT_VERSION = "v10"


# ----------------------------------------------------------------------------- preprocessing
def flying_pixel_mask(z, rel):
    """True where the 3x3 neighbourhood depth spread is below rel * z (keeps smooth surfaces)."""
    k = np.ones((3, 3), np.uint8)
    zmax = cv2.dilate(z, k)
    zmin = cv2.erode(np.where(z > 0, z, 1e3).astype(np.float32), k)
    return (zmax - zmin) < rel * np.maximum(z, 1e-3)


def gripper_mask(rng, i, grip, T_world_cam, table_y=None):
    """Depth pixels whose 3D point lies inside the gripper box (tracked pose of frame i).

    With table_y (world height of the table plane) the box is clipped to points above the table.
    """
    w, h = C.DEPTH_SIZE
    if grip is None or not grip["base_ok"][i]:
        return np.zeros((h, w), bool)
    z = range_to_z(rng)
    p = RAYS * z[..., None]
    T_grip_cam = np.linalg.inv(grip["T_world_gripper"][i]) @ T_world_cam
    q = p.reshape(-1, 3) @ T_grip_cam[:3, :3].T + T_grip_cam[:3, 3]
    lo, hi = GRIPPER_BOX_CAD
    inside = np.all((q > lo) & (q < hi), axis=1).reshape(h, w)
    if table_y is not None:
        y = (p.reshape(-1, 3) @ T_world_cam[1, :3] + T_world_cam[1, 3]).reshape(h, w)
        inside &= y > table_y + 0.005
    return cv2.dilate(inside.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & (z > 0)


def rectify_map(k):
    """cv2.remap maps that resample a recorded depth image onto the ideal pinhole grid.

    Model: a ray with ideal normalised coordinates x_u is recorded at x_d = x_u (1 + k1 r^2 + k2 r^4 + k3 r^6),
    r = |x_u|. Range is measured along the physical ray, so its value is carried over unchanged.
    """
    xu, yu = RAYS[..., 0], RAYS[..., 1]
    r2 = xu ** 2 + yu ** 2
    f = 1.0 + k[0] * r2 + k[1] * r2 ** 2 + k[2] * r2 ** 3
    mx = (C.DEPTH_FX * xu * f + C.DEPTH_CX).astype(np.float32)
    my = (C.DEPTH_FY * yu * f + C.DEPTH_CY).astype(np.float32)
    return mx, my


def arm_mask(rng, T_world_cam, table_y, grip_m, height=0.012):
    """Pixels above the table (by > height) whose 8-connected component touches the gripper mask.

    The hand and forearm are always physically connected to the held gripper, so this removes them
    even where they are present in most frames (where the background model cannot).
    """
    z = range_to_z(rng)
    y = ((RAYS * z[..., None]).reshape(-1, 3) @ T_world_cam[1, :3] + T_world_cam[1, 3]).reshape(z.shape)
    above = ((z > 0) & (y > table_y + height)).astype(np.uint8)
    above = cv2.morphologyEx(above, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, lab = cv2.connectedComponents(above, connectivity=8)
    hit = np.unique(lab[grip_m & (lab > 0)])
    return np.isin(lab, hit[hit > 0])


def estimate_table_y(trial, frames=None):
    """World height of the dominant horizontal plane (median over frames of a RANSAC fit)."""
    ys = []
    for i in (frames if frames is not None else range(0, trial.n, 25)):
        rng = trial.depth(i)
        m = valid_depth_mask(rng)
        pw = transform(trial.T_world_depth[i], RAYS[m] * range_to_z(rng)[m][:, None])
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.ascontiguousarray(pw)))
        pl, _ = pc.segment_plane(0.005, 3, 2000)
        if abs(pl[1]) > 0.95:
            ys.append(-pl[3] / pl[1])
    return float(np.median(ys))


def render_zbuffer(pts_cam, w, h, scale=1.0):
    """Nearest-z splat of OpenCV camera points into a (h, w) depth image (0 = empty).

    `scale` < 1 renders at reduced resolution with correspondingly scaled intrinsics.
    """
    z = pts_cam[:, 2]
    ok = z > 0.05
    u = np.round(scale * (C.DEPTH_FX * pts_cam[ok, 0] / z[ok] + C.DEPTH_CX)).astype(int)
    v = np.round(scale * (C.DEPTH_FY * pts_cam[ok, 1] / z[ok] + C.DEPTH_CY)).astype(int)
    z = z[ok]
    m = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z = u[m], v[m], z[m]
    order = np.argsort(-z)                      # far first, so the nearest point is written last
    img = np.zeros(h * w, np.float32)
    img[(v * w + u)[order]] = z[order]
    return img.reshape(h, w)


BG_SCALE = 0.5   # background model resolution relative to the depth image


def background_depth(world_clouds, T_world_cam, percentile):
    """Per-pixel percentile of the depth rendered from many frames' world points (0 = unknown).

    Moving things (hand, arm, gripper, held object) are in front of the static surface in most
    frames, so a high percentile of the per-frame renderings recovers the static background.
    Computed at BG_SCALE resolution and upsampled (nearest) to the depth grid.
    """
    W, H = C.DEPTH_SIZE
    w, h = int(W * BG_SCALE), int(H * BG_SCALE)
    T_cam_world = np.linalg.inv(T_world_cam)
    stack = np.stack([render_zbuffer(transform(T_cam_world, pw), w, h, BG_SCALE) for pw in world_clouds])
    cnt = (stack > 0).sum(0)
    stack[stack == 0] = np.inf                    # empty renders sort to the end
    stack.sort(axis=0)
    k = np.clip(np.floor(percentile / 100.0 * (cnt - 1)).astype(int), 0, len(stack) - 1)
    bg = np.take_along_axis(stack, k[None], axis=0)[0]
    bg[(cnt < 3) | ~np.isfinite(bg)] = 0
    return cv2.resize(bg.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)


def register_color(trial, i, z, T_world_depth):
    """RGB value for every depth pixel (uint8 HxWx3) and a mask of pixels inside the RGB image."""
    w, h = C.DEPTH_SIZE
    p = (RAYS * z[..., None]).reshape(-1, 3)
    T = np.linalg.inv(trial.T_world_rgb[i]) @ trial.T_world_depth[i]
    q = p @ T[:3, :3].T + T[:3, 3]
    with np.errstate(all="ignore"):
        u = C.K_RGB[0, 0] * q[:, 0] / q[:, 2] + C.K_RGB[0, 2]
        v = C.K_RGB[1, 1] * q[:, 1] / q[:, 2] + C.K_RGB[1, 2]
    W, H = C.RGB_SIZE
    inside = (q[:, 2] > 0) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
    rgb = trial.rgb(i)
    col = np.zeros((h * w, 3), np.uint8)
    col[inside] = rgb[v[inside].astype(int), u[inside].astype(int)]
    return col.reshape(h, w, 3), inside.reshape(h, w)


def ab_color(trial, i):
    g = (np.sqrt(np.clip(trial.ab(i) / C.AB_SATURATION, 0, 1)) * 255).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


# ----------------------------------------------------------------------------- the pipeline
class Reconstructor:
    def __init__(self, trial: Trial, cfg: ReconConfig, grip=None, verbose=True):
        self.trial, self.cfg, self.verbose = trial, cfg, verbose
        self.grip = grip
        self.poses = trial.T_world_depth.copy()
        n = trial.n
        self.eval_frames = np.arange(cfg.held_out_every // 2, n, cfg.held_out_every) if cfg.held_out_every else np.array([], int)
        self.fuse_frames = np.setdiff1d(np.arange(n), self.eval_frames)
        self.masks = {}
        self.timing = {}
        self.rect = rectify_map(cfg.distortion) if cfg.distortion else None
        self.table_y = estimate_table_y(trial) if cfg.arm_connect else None

    def depth(self, i):
        """Recorded range image of frame i, rectified to the pinhole model when cfg.distortion is set."""
        return self.rectify(self.trial.depth(i))

    def rectify(self, img):
        if self.rect is None:
            return img
        return cv2.remap(img, *self.rect, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def log(self, *a):
        if self.verbose:
            print(f"[{self.trial.name}/{self.cfg.name}]", *a, flush=True)

    # --- per-frame static depth (z, metres; 0 = rejected) for the current poses
    def static_z(self, i):
        cfg = self.cfg
        rng = self.depth(i)
        if cfg.bilateral:
            rng = np.where(rng > 0, cv2.bilateralFilter(rng, 5, 0.01, 3), 0)
        z = np.where(valid_depth_mask(rng), range_to_z(rng), 0).astype(np.float32)
        m = z > 0
        if cfg.flying_px:
            m &= flying_pixel_mask(z, cfg.flying_rel)
        if cfg.ab_min > 0:
            m &= self.rectify(self.trial.ab(i)) >= cfg.ab_min
        if cfg.mask_gripper:
            T = self.trial.T_world_depth[i]
            gm = gripper_mask(self.depth(i), i, self.grip, T, self.table_y)
            m &= ~gm
            if cfg.arm_connect and gm.any():
                m &= ~cv2.dilate(arm_mask(self.depth(i), T, self.table_y, gm).astype(np.uint8),
                                 np.ones((5, 5), np.uint8)).astype(bool)
        if cfg.mask_background and i in self.masks:
            m &= ~self.masks[i]
        return np.where(m, z, 0).astype(np.float32)

    def build_background_masks(self):
        cfg, tr = self.cfg, self.trial
        t0 = time.time()
        ref = np.arange(0, tr.n, 4)
        clouds = []
        for j in ref:
            z = self.static_z(j)
            m = z > 0
            m[1::2, :] = False
            m[:, 1::2] = False
            clouds.append(transform(self.poses[j], RAYS[m] * z[m][:, None]))
        for i in range(tr.n):
            bg = background_depth(clouds, self.poses[i], cfg.bg_percentile)
            z = range_to_z(self.depth(i))
            dyn = (z > 0) & (bg > 0) & (z < bg - np.maximum(cfg.bg_tol, 0.02 * bg))
            dyn = cv2.morphologyEx(dyn.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            k = cfg.dyn_dilate
            self.masks[i] = cv2.dilate(dyn, np.ones((k, k), np.uint8)).astype(bool)
        frac = np.mean([m.mean() for m in self.masks.values()])
        self.timing["background_s"] = time.time() - t0
        self.log(f"background model: {100 * frac:.1f} % of pixels dynamic on average ({self.timing['background_s']:.0f} s)")

    def fuse(self, frames=None, vol=None):
        """Integrate frames (default: the non-held-out ones) into vol (default: a new volume)."""
        cfg, tr = self.cfg, self.trial
        vol = new_volume(cfg) if vol is None else vol
        w, h = C.DEPTH_SIZE
        intr = o3d.camera.PinholeCameraIntrinsic(w, h, C.DEPTH_FX, C.DEPTH_FY, C.DEPTH_CX, C.DEPTH_CY)
        for i in (self.fuse_frames if frames is None else frames):
            z = self.static_z(i)
            if cfg.color == "rgb":
                col, inside = register_color(tr, i, z, self.poses[i])
                col = np.where(inside[..., None], col, ab_color(tr, i))
            else:
                col = ab_color(tr, i)
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(np.ascontiguousarray(col)), o3d.geometry.Image(np.ascontiguousarray(z)),
                depth_scale=1.0, depth_trunc=C.DEPTH_MAX_M, convert_rgb_to_intensity=False)
            vol.integrate(rgbd, intr, np.linalg.inv(self.poses[i]))
        return vol

    def track(self, vol):
        """Frame-to-model point-to-plane ICP for every frame (held-out frames too), gated."""
        cfg = self.cfg
        model = vol.extract_point_cloud().voxel_down_sample(cfg.voxel)
        model.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4 * cfg.voxel, max_nn=30))
        ml2 = self.trial.T_world_depth
        new = self.poses.copy()
        stats = {"accepted": 0, "rejected": 0, "fitness": [], "rmse": []}
        for i in range(self.trial.n):
            z = self.static_z(i)
            m = z > 0
            pts = RAYS[m] * z[m][:, None]
            pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.ascontiguousarray(pts)))
            pc = pc.voxel_down_sample(2 * cfg.voxel)
            T = self.poses[i]
            res = None
            for d in cfg.icp_dist:
                res = o3d.pipelines.registration.registration_icp(
                    pc, model, d, T, o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
                T = res.transformation
            D = np.linalg.inv(ml2[i]) @ T
            dt = np.linalg.norm(D[:3, 3])
            dr = np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
            if res.fitness > 0.5 and dt < cfg.icp_max_corr_t and dr < cfg.icp_max_corr_r:
                new[i] = T
                stats["accepted"] += 1
            else:
                stats["rejected"] += 1
            stats["fitness"].append(res.fitness)
            stats["rmse"].append(res.inlier_rmse)
        if cfg.smooth_sigma > 0:
            new = smooth_corrections(ml2, new, cfg.smooth_sigma)
        self.poses = new
        return stats

    def run(self):
        cfg = self.cfg
        t0 = time.time()
        if cfg.mask_background:
            self.build_background_masks()
        vol = self.fuse()
        self.icp_stats = []
        for r in range(cfg.icp_rounds):
            self.icp_round(vol, r)
            if cfg.mask_background:
                self.build_background_masks()
            vol = self.fuse()
        self.timing["total_s"] = time.time() - t0
        self.mesh, self.cloud = extract_surface(vol, cfg)
        return self

    def icp_round(self, vol, r):
        st = self.track(vol)
        self.icp_stats.append({"accepted": st["accepted"], "rejected": st["rejected"],
                               "fitness_median": float(np.median(st["fitness"])),
                               "rmse_median_m": float(np.median(st["rmse"]))})
        self.log(f"ICP round {r + 1}: {st['accepted']} accepted, {st['rejected']} rejected, "
                 f"median fitness {np.median(st['fitness']):.3f}, inlier rmse {1e3 * np.median(st['rmse']):.2f} mm")

    # --- evaluation on held-out frames
    def evaluate(self):
        tr, cfg = self.trial, self.cfg
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(self.mesh))
        dirs_cam = (RAYS / RAY_NORM[..., None]).reshape(-1, 3)
        res_all, cover, hit_all = [], [], []
        # evaluation mask is the SAME for every version (v3-style static mask with ML2 poses) so
        # numbers are comparable: masks built here independently of cfg.
        ev = Reconstructor(tr, replace(VERSIONS["v3"], held_out_every=cfg.held_out_every, arm_connect=True), self.grip, verbose=False)
        ev.masks = EVAL_MASK_CACHE.get(tr.name) or {}
        if not ev.masks:
            ev.build_background_masks()
            k = 2 * EVAL_DYN_EXTRA_DILATE + 1
            ev.masks = {i: cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool) for i, m in ev.masks.items()}
            EVAL_MASK_CACHE[tr.name] = ev.masks
        conf_all = []
        for i in self.eval_frames:
            z = ev.static_z(i)                                   # static mask, recorded pixel grid
            conf = tr.ab(i) >= EVAL_AB_CONF
            if self.rect is not None:                            # same pixels in this version's camera model
                keep = self.rectify((z > 0).astype(np.uint8)) > 0
                z = np.where(keep, range_to_z(self.depth(i)), 0)
                conf = self.rectify(conf.astype(np.uint8)) > 0
            m = (z > 0).reshape(-1)
            T = self.poses[i]
            o = np.broadcast_to(T[:3, 3], (m.sum(), 3))
            d = dirs_cam[m] @ T[:3, :3].T
            rays = o3d.core.Tensor(np.hstack([o, d]).astype(np.float32))
            t_hit = scene.cast_rays(rays)["t_hit"].numpy()
            meas = (z.reshape(-1)[m] * RAY_NORM.reshape(-1)[m])
            ok = np.isfinite(t_hit)
            cover.append(ok.mean())
            r = t_hit[ok] - meas[ok]
            res_all.append(r)
            conf_all.append(conf.reshape(-1)[m][ok])
            hit_all.append(np.abs(r) < 0.01)
        r = np.concatenate(res_all)
        ar = np.abs(r)
        cm = np.concatenate(conf_all)
        rc, arc = r[cm], ar[cm]
        metrics = {
            "version": cfg.name, "note": cfg.note, "config": asdict(cfg),
            "eval_frames": int(len(self.eval_frames)), "fuse_frames": int(len(self.fuse_frames)),
            "depth_residual_mm": {"median_abs": 1e3 * float(np.median(ar)), "mean_abs": 1e3 * float(ar.mean()),
                                  "rmse_trim95": 1e3 * float(np.sqrt(np.mean(np.sort(r ** 2)[: int(0.95 * len(r))]))),
                                  "p90_abs": 1e3 * float(np.percentile(ar, 90))},
            "inlier_1cm": float(np.mean(np.concatenate(hit_all))),
            "confident": {"fraction": float(cm.mean()), "median_abs_mm": 1e3 * float(np.median(arc)),
                          "rmse_trim95_mm": 1e3 * float(np.sqrt(np.mean(np.sort(rc ** 2)[: int(0.95 * len(rc))]))),
                          "inlier_1cm": float(np.mean(arc < 0.01))},
            "coverage": float(np.mean(cover)),
            "mesh": {"vertices": len(self.mesh.vertices), "triangles": len(self.mesh.triangles)},
            "cloud_points": len(self.cloud.points),
            "table": table_flatness(self.cloud),
            "timing_s": self.timing,
            "icp": getattr(self, "icp_stats", []),
            "pose_correction": pose_correction_stats(tr.T_world_depth, self.poses),
        }
        self.metrics = metrics
        return metrics

    def save(self, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        o3d.io.write_triangle_mesh(str(out_dir / "mesh.ply"), self.mesh)
        o3d.io.write_point_cloud(str(out_dir / "cloud.ply"), self.cloud)
        np.save(out_dir / "poses.npy", self.poses)
        (out_dir / "metrics.json").write_text(json.dumps(self.metrics, indent=1))


EVAL_MASK_CACHE: dict = {}


def new_volume(cfg):
    return o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=cfg.voxel, sdf_trunc=cfg.trunc_vox * cfg.voxel,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)


def extract_surface(vol, cfg):
    """Marching-cubes mesh (optionally de-floated and Taubin-smoothed) and the TSDF point cloud."""
    mesh = vol.extract_triangle_mesh()
    if cfg.clean_min_tris:
        ids, counts, _ = mesh.cluster_connected_triangles()
        ids, counts = np.asarray(ids), np.asarray(counts)
        mesh.remove_triangles_by_mask(counts[ids] < cfg.clean_min_tris)
        mesh.remove_unreferenced_vertices()
    if cfg.taubin_iters:
        colors = np.asarray(mesh.vertex_colors).copy()
        mesh = mesh.filter_smooth_taubin(number_of_iterations=cfg.taubin_iters)
        mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    mesh.compute_vertex_normals()
    return mesh, vol.extract_point_cloud()


def run_joint(trials, cfg, verbose=True):
    """Fuse every trial into ONE map (the ML2 world frame is shared across trials, docs E6).

    Each trial keeps its own masks, poses and held-out frames; all fused frames go into one TSDF and
    every frame is ICP-tracked against the joint model. Results are written into each trial's
    recon/<cfg.name>/ (same mesh, per-trial poses and metrics) so downstream tools need no change.
    """
    t0 = time.time()
    recs = [Reconstructor(tr, cfg, load_gripper(tr), verbose) for tr in trials]
    for r in recs:
        r.icp_stats = []
        if cfg.mask_background:
            r.build_background_masks()

    def fuse_all():
        vol = new_volume(cfg)
        for r in recs:
            r.fuse(vol=vol)
        return vol

    vol = fuse_all()
    for k in range(cfg.icp_rounds):
        for r in recs:
            r.icp_round(vol, k)
            if cfg.mask_background:
                r.build_background_masks()
        vol = fuse_all()
    mesh, cloud = extract_surface(vol, cfg)
    for r in recs:
        r.timing["total_s"] = time.time() - t0
        r.mesh, r.cloud = mesh, cloud
        m = r.evaluate()
        m["joint_trials"] = [t.name for t in trials]
        r.save(C.PROCESSED_DIR / r.trial.name / "recon" / cfg.name)
        if verbose:
            report(r.trial.name, cfg.name, m)
    return recs


def report(trial_name, version, m):
    dr = m["depth_residual_mm"]
    print(f"[{trial_name}/{version}] held-out depth residual: median {dr['median_abs']:.2f} mm, "
          f"trimmed RMSE {dr['rmse_trim95']:.2f} mm, inliers<1cm {100 * m['inlier_1cm']:.1f} %, "
          f"coverage {100 * m['coverage']:.1f} %, confident median {m['confident']['median_abs_mm']:.2f} mm / "
          f"<1cm {100 * m['confident']['inlier_1cm']:.1f} %, table RMS {m['table'].get('rms_mm', np.nan):.2f} mm, "
          f"{m['mesh']['triangles']} tris, {m['timing_s']['total_s']:.0f} s", flush=True)


def smooth_corrections(T_ref, T_new, sigma):
    """Gaussian-smooth the correction T_ref^-1 T_new over time (translation + rotation vector)."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation as R
    D = np.stack([np.linalg.inv(a) @ b for a, b in zip(T_ref, T_new)])
    t = gaussian_filter1d(D[:, :3, 3], sigma, axis=0, mode="nearest")
    rv = gaussian_filter1d(R.from_matrix(D[:, :3, :3]).as_rotvec(), sigma, axis=0, mode="nearest")
    D[:, :3, 3] = t
    D[:, :3, :3] = R.from_rotvec(rv).as_matrix()
    return np.stack([a @ d for a, d in zip(T_ref, D)])


def pose_correction_stats(T_ref, T_new):
    D = np.stack([np.linalg.inv(a) @ b for a, b in zip(T_ref, T_new)])
    dt = np.linalg.norm(D[:, :3, 3], axis=1) * 1e3
    dr = np.degrees(np.arccos(np.clip((np.trace(D[:, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1)))
    return {"t_mm_median": float(np.median(dt)), "t_mm_max": float(dt.max()),
            "r_deg_median": float(np.median(dr)), "r_deg_max": float(dr.max())}


def table_flatness(cloud):
    """RANSAC the dominant horizontal plane; RMS / p95 of point distances within 1 cm of it."""
    pts = np.asarray(cloud.points)
    if len(pts) < 1000:
        return {}
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.ascontiguousarray(pts)))
    plane, inl = pc.segment_plane(0.004, 3, 3000)
    n = np.array(plane[:3])
    d = pts @ n + plane[3]
    band = np.abs(d) < 0.01
    tilt = float(np.degrees(np.arccos(abs(n @ C.WORLD_UP))))
    return {"rms_mm": 1e3 * float(np.sqrt(np.mean(d[band] ** 2))), "p95_mm": 1e3 * float(np.percentile(np.abs(d[band]), 95)),
            "inliers_4mm": int(len(inl)), "tilt_from_up_deg": tilt, "height_m": float(-plane[3] / n[1])}


def load_gripper(trial):
    p = C.PROCESSED_DIR / trial.name / "gripper.npz"
    return dict(np.load(p)) if p.exists() else None


def run_version(trial, version, verbose=True):
    if hasattr(o3d.utility, "random"):
        o3d.utility.random.seed(0)
    cfg = VERSIONS[version] if isinstance(version, str) else version
    rec = Reconstructor(trial, cfg, load_gripper(trial), verbose).run()
    m = rec.evaluate()
    rec.save(C.PROCESSED_DIR / trial.name / "recon" / cfg.name)
    if verbose:
        report(trial.name, cfg.name, m)
    return rec


def reevaluate(trial, version, verbose=True):
    """Recompute metrics.json of a saved version (mesh + poses) under the current evaluation protocol."""
    d = C.PROCESSED_DIR / trial.name / "recon" / version
    old = json.loads((d / "metrics.json").read_text())
    rec = Reconstructor(trial, VERSIONS[version], load_gripper(trial), verbose=False)
    rec.poses = np.load(d / "poses.npy")
    rec.mesh = o3d.io.read_triangle_mesh(str(d / "mesh.ply"))
    rec.cloud = o3d.io.read_point_cloud(str(d / "cloud.ply"))
    rec.timing = old.get("timing_s", {})
    rec.icp_stats = old.get("icp", [])
    m = rec.evaluate()
    if "joint_trials" in old:
        m["joint_trials"] = old["joint_trials"]
    (d / "metrics.json").write_text(json.dumps(m, indent=1))
    if verbose:
        report(trial.name, version, m)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trials", nargs="*")
    ap.add_argument("--version", default=DEFAULT_VERSION, choices=list(VERSIONS))
    ap.add_argument("--all-versions", action="store_true")
    ap.add_argument("--reeval", action="store_true", help="re-score saved versions under the current protocol")
    args = ap.parse_args()
    if args.reeval:
        for name in args.trials or list_trials():
            tr = Trial.open(name)
            for d in sorted((C.PROCESSED_DIR / name / "recon").glob("v*"), key=lambda p: int(p.name[1:])):
                if d.name in VERSIONS and (d / "mesh.ply").exists():
                    reevaluate(tr, d.name)
        return
    versions = sorted(VERSIONS, key=lambda v: int(v[1:])) if args.all_versions else [args.version]
    table = []
    names = args.trials or list_trials()
    for v in versions:
        if v in JOINT_VERSIONS:
            for r in run_joint([Trial.open(n) for n in list_trials()], VERSIONS[v]):
                if r.trial.name in names:
                    table.append((r.trial.name, r.metrics))
            continue
        for name in names:
            table.append((name, run_version(Trial.open(name), v).metrics))
    print(f"\n{'trial':8s} {'ver':4s} {'med|r| mm':>9s} {'tRMSE mm':>9s} {'in<1cm':>7s} {'cover':>6s} {'table mm':>9s}  note")
    for name, m in table:
        dr = m["depth_residual_mm"]
        print(f"{name:8s} {m['version']:4s} {dr['median_abs']:9.2f} {dr['rmse_trim95']:9.2f} "
              f"{100 * m['inlier_1cm']:6.1f}% {100 * m['coverage']:5.1f}% {m['table'].get('rms_mm', np.nan):9.2f}  {m['note']}")


if __name__ == "__main__":
    main()
