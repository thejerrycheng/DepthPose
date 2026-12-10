"""Remove the human (both arms/hands) and the handheld UMI gripper from the RGB stream.

Turns the egocentric human demonstration into a clean background video onto which a rendered
robot gripper can be composited ("human video -> robot data"). Works at 640x360.

  1. mask      confident depth pixels in front of the static map (v10 mesh ray-cast into the depth
               camera) or above the table without a static surface, plus the tracked-gripper box and
               the arm component connected to it where depth agrees (ml2.reconstruct), minus the
               green object; splatted into the RGB image, closed, hole-filled, grown into connected
               skin (YCrCb + saturation) to the image border, plus large border-touching skin
               components (the free hand); the object's green pixels are always kept.
  2. fill      every masked pixel gets its 3D point on the static mesh (ray cast from the RGB
               camera); that point is looked up in the K nearest-in-time OTHER frames where it is
               visible (z-test against the mesh), unmasked and not the object (green); the median of
               those samples is used. Where the map has no surface, the table plane is used as
               geometry. Fallbacks: a top-down table texture atlas (median of all real observations,
               never-seen cells completed periodically with the breadboard pitch), the map's vertex
               colour, then OpenCV Telea. A 4 px feathered seam.
  3. evaluate  synthetic hands: the other trial's human masks, shifted 200 px left, are added to
               every frame (so they also occlude the source views, as a real moving hand does);
               the filled pixels are compared with the truly visible ones (PSNR, SSIM, MAE).

    python -m data_curation.inpaint                 # both trials -> data/processed/<trial>/inpaint/
    python -m data_curation.inpaint trial_1 --eval-only

Outputs per trial: rgb_clean.mp4, clean.bin + clean_offsets.json (640x360 JPEGs), mask.bin +
mask_offsets.json (PNG masks), metrics.json; docs/figures/ml2_inpaint_examples.png.
"""
from __future__ import annotations

import argparse
import json
import time

import cv2
import numpy as np
import open3d as o3d

from data_curation import config as C
from data_curation.dataset import RAYS, RAY_NORM, Trial, list_trials, range_to_z, valid_depth_mask
from data_curation.reconstruct import arm_mask, estimate_table_y, flying_pixel_mask, gripper_mask, load_gripper, register_color

OUT_W, OUT_H = 640, 360
SCALE = OUT_W / C.RGB_SIZE[0]
K_OUT = np.array([[C.K_RGB[0, 0] * SCALE, 0, C.K_RGB[0, 2] * SCALE],
                  [0, C.K_RGB[1, 1] * SCALE, C.K_RGB[1, 2] * SCALE], [0, 0, 1.0]])
RECON_VERSION = "v10"
DYN_TOL = 0.02          # m in front of the static surface = dynamic ...
DYN_TOL_REL = 0.03      # ... or this fraction of the range, whichever is larger
GREEN_DILATE = 7        # px (depth grid) around the object excluded from the human mask
AB_MIN = 40.0           # ignore low-amplitude (noisy) depth pixels for the dynamic test
VIS_TOL = 0.015         # m, z-test tolerance when re-projecting into a source view
K_SAMPLES = 3           # nearest-in-time valid source views per pixel (sweep K = 1/3/5/9: flat; 3 flickers least of the sharp ones)
MAX_SOURCES = 10 ** 6   # source views examined per frame (ALL frames, nearest in time first)
NEAR_WINDOW = 40        # frames; beyond this a pixel needs K_FAR samples (median rejects the arm's moving shadow)
K_FAR = 9
FAR_PREFER_ATLAS = True
SHADOW_RATIO = 0.8      # reject table samples darker than this x the shadow-free atlas luminance
BORDER_UNOBSERVED_TELEA = True
SKIN_GROW_PX = 30
FEATHER_PX = 4
PLANE_MAX_RANGE = 1.6   # m, table-plane fallback geometry
USE_ATLAS = True
ATLAS_RES = 0.0015      # m per atlas cell
ATLAS_OVER_MESH = True  # on the table, prefer the atlas (median of real observations) over the blurrier map colour
BORDER_SKIN_MIN_FRAC = 0.0015
GRIPPER_TIGHT_GREEN = True   # gripper/arm term excludes only the object itself (no dilation): removes finger remnants
BORDER_HAND_TEMPORAL = 4     # +-frames unioned for the free hand at the border (0 = off), then convex hull
PAPER_AWARE_ATLAS = True     # complete the atlas per surface class with straight paper edges
SYN_SHIFT_PX = -200     # synthetic-hand shift for the evaluation


def _rays_out():
    u, v = np.meshgrid(np.arange(OUT_W) + 0.5, np.arange(OUT_H) + 0.5)
    d = np.stack([(u - K_OUT[0, 2]) / K_OUT[0, 0], (v - K_OUT[1, 2]) / K_OUT[1, 1], np.ones_like(u)], -1)
    return d


RAYS_OUT = _rays_out()                       # unit-z rays of the output RGB grid


def skin_mask(img, loose=False):
    """Skin: warm chroma (YCrCb) AND saturated, reddish hue (HSV) -- white paper/plastic are unsaturated.

    loose=True (used only to GROW an existing mask) admits shaded, less saturated skin.
    """
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    cr, cb = ycc[..., 1].astype(int), ycc[..., 2].astype(int)
    h, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    if loose:
        return ((cr >= 136) & (cr <= 185) & (cb >= 75) & (cb <= 135) & (cr - cb >= 12)
                & (sat >= 28) & (val >= 40) & ((h <= 28) | (h >= 160)))
    return ((cr >= 140) & (cr <= 180) & (cb >= 80) & (cb <= 130) & (cr - cb >= 20)
            & (sat >= 45) & (val >= 60) & ((h <= 25) | (h >= 165)))


def green_mask(img):
    c = img.astype(int)
    g = ((c[..., 1] > c[..., 0] + 25) & (c[..., 1] > c[..., 2] + 25)).astype(np.uint8)
    return cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0


def fill_holes(m):
    """Fill regions of ~m not connected to the image border."""
    inv = (~m).astype(np.uint8)
    n, lab = cv2.connectedComponents(inv, connectivity=4)
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    holes = ~np.isin(lab, list(border)) & (lab > 0)
    return m | holes


class Inpainter:
    def __init__(self, trial: Trial, verbose=True):
        self.tr, self.verbose = trial, verbose
        d = C.PROCESSED_DIR / trial.name / "recon" / RECON_VERSION
        self.mesh = o3d.io.read_triangle_mesh(str(d / "mesh.ply"))
        self.P = np.load(d / "poses.npy")                                  # refined T_world_depth (CV)
        self.T_rgb = np.stack([P @ np.linalg.inv(Td) @ Tr for P, Td, Tr in
                               zip(self.P, trial.T_world_depth, trial.T_world_rgb)])
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(self.mesh))
        self.vcol = np.asarray(self.mesh.vertex_colors)
        self.tris = np.asarray(self.mesh.triangles)
        self.grip = load_gripper(trial)
        self.table_y = estimate_table_y(trial)
        self.n = trial.n
        self.imgs = np.stack([cv2.resize(trial.rgb(i), (OUT_W, OUT_H), interpolation=cv2.INTER_AREA) for i in range(self.n)])

    def log(self, *a):
        if self.verbose:
            print(f"[inpaint {self.tr.name}]", *a, flush=True)

    # ---------------------------------------------------------------- static renders
    def cast(self, T, dirs_cam):
        d = dirs_cam.reshape(-1, 3)
        d = d / np.linalg.norm(d, axis=1, keepdims=True)
        o = np.broadcast_to(T[:3, 3], d.shape)
        rays = np.ascontiguousarray(np.hstack([o, d @ T[:3, :3].T]).astype(np.float32))
        r = self.scene.cast_rays(o3d.core.Tensor(rays))
        return r["t_hit"].numpy(), r["primitive_ids"].numpy(), r["primitive_uvs"].numpy(), d

    def render_rgb_view(self, i):
        """Static mesh seen from RGB frame i: z-depth, hit mask, world points, mesh colour."""
        T = self.T_rgb[i]
        t, pid, uv, d = self.cast(T, RAYS_OUT)
        hit = np.isfinite(t)
        col = np.zeros((len(t), 3))
        tri = self.tris[pid[hit]]
        w1, w2 = uv[hit, 0:1], uv[hit, 1:2]
        col[hit] = (1 - w1 - w2) * self.vcol[tri[:, 0]] + w1 * self.vcol[tri[:, 1]] + w2 * self.vcol[tri[:, 2]]
        # where the map has no surface (never seen, or dropped as low-confidence), fall back to the table plane
        dw = d @ T[:3, :3].T
        with np.errstate(all="ignore"):
            sp = (self.table_y - T[1, 3]) / dw[:, 1]
        plane = ~hit & np.isfinite(sp) & (sp > 0.05) & (sp < PLANE_MAX_RANGE)
        t = np.where(hit, t, np.where(plane, sp, np.nan))
        src = np.where(hit, 1, np.where(plane, 2, 0)).reshape(OUT_H, OUT_W).astype(np.uint8)
        z = np.where(src.reshape(-1) > 0, t * d[:, 2], 0).reshape(OUT_H, OUT_W).astype(np.float32)
        return z, src, (np.clip(col, 0, 1) * 255).astype(np.uint8).reshape(OUT_H, OUT_W, 3)

    def render_depth_view(self, i):
        t, _, _, _ = self.cast(self.P[i], RAYS)
        return t.reshape(C.DEPTH_SIZE[1], C.DEPTH_SIZE[0])               # range along the ray, inf = miss

    # ---------------------------------------------------------------- masks
    def depth_dynamic(self, i, static_range):
        tr = self.tr
        rng = tr.depth(i)
        valid = valid_depth_mask(rng)
        z = np.where(valid, range_to_z(rng), 0).astype(np.float32)
        T = self.P[i]
        y = ((RAYS * z[..., None]).reshape(-1, 3) @ T[1, :3] + T[1, 3]).reshape(z.shape)
        hit = np.isfinite(static_range)
        conf = tr.ab(i) >= AB_MIN
        tol = np.maximum(DYN_TOL, DYN_TOL_REL * rng)
        front = valid & ((hit & (rng < static_range - tol)) | (~hit & (y > self.table_y + 0.02)))
        dyn = front & conf & flying_pixel_mask(z, 0.03)
        col, inside = register_color(tr, i, z, tr.T_world_depth[i])
        c = col.astype(int)
        green = ((c[..., 1] > c[..., 0] + 25) & (c[..., 1] > c[..., 2] + 25) & inside).astype(np.uint8)
        green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
        green_tight = green > 0
        green = cv2.dilate(green, np.ones((GREEN_DILATE, GREEN_DILATE), np.uint8)) > 0   # shaded faces, edges
        g_grip = green_tight if GRIPPER_TIGHT_GREEN else green
        gm = gripper_mask(rng, i, self.grip, tr.T_world_depth[i], self.table_y)
        am = arm_mask(rng, tr.T_world_depth[i], self.table_y, gm) if gm.any() else np.zeros_like(gm)
        # gripper box / arm component only where depth also says "in front of the map" (or is missing:
        # retro-reflective markers saturate the depth); the box alone also covers the table under it
        dyn = (dyn & ~green) | ((gm | am) & (front | ~valid) & ~g_grip)
        dyn = cv2.morphologyEx(dyn.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        n, lab, st, _ = cv2.connectedComponentsWithStats(dyn.astype(np.uint8), connectivity=8)
        keep = np.zeros(n, bool)
        keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 250
        keep[np.unique(lab[gm | am])] = True
        keep[0] = False
        return keep[lab], z

    def rgb_mask(self, i, static_range):
        dyn, z = self.depth_dynamic(i, static_range)
        p = RAYS[dyn] * z[dyn][:, None]
        T = np.linalg.inv(self.tr.T_world_rgb[i]) @ self.tr.T_world_depth[i]
        q = p @ T[:3, :3].T + T[:3, 3]
        m = np.zeros((OUT_H, OUT_W), np.uint8)
        ok = q[:, 2] > 0.05
        u = (K_OUT[0, 0] * q[ok, 0] / q[ok, 2] + K_OUT[0, 2]).astype(int)
        v = (K_OUT[1, 1] * q[ok, 1] / q[ok, 2] + K_OUT[1, 2]).astype(int)
        inb = (u >= 0) & (u < OUT_W) & (v >= 0) & (v < OUT_H)
        m[v[inb], u[inb]] = 1
        m = cv2.dilate(m, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8)) > 0
        m = fill_holes(m)
        img = self.imgs[i]
        skin = skin_mask(img) & ~green_mask(img)
        # a hand/arm without depth evidence (e.g. the free hand resting at the table edge): large skin
        # components touching the image border
        sk = cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        sk = cv2.morphologyEx(sk, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(sk, connectivity=8)
        seed = np.zeros_like(m)
        free = np.zeros_like(m)
        for k in range(1, n):
            x, y, w, h, a = st[k]
            if a >= BORDER_SKIN_MIN_FRAC * OUT_W * OUT_H and (x == 0 or y == 0 or x + w == OUT_W or y + h == OUT_H):
                comp = lab == k
                seed |= comp
                if not (comp & m).any():          # not the tracked arm (which the depth mask already holds)
                    free |= comp
        self._hand_seed = free
        m |= cv2.dilate(seed.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0   # shaded fingers
        grow = m.copy()
        k = np.ones((3, 3), np.uint8)
        for _ in range(SKIN_GROW_PX):
            nxt = (cv2.dilate(grow.astype(np.uint8), k) > 0) & (skin | grow)
            if (nxt == grow).all():
                break
            grow = nxt
        m = grow & ~green_mask(img)                          # keep the object's real pixels
        m = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0       # safety margin
        return m

    def prepare(self):
        t0 = time.time()
        self.static_z = np.zeros((self.n, OUT_H, OUT_W), np.float32)
        self.static_src = np.zeros((self.n, OUT_H, OUT_W), np.uint8)      # 0 none, 1 mesh, 2 table plane
        self.static_col = np.zeros((self.n, OUT_H, OUT_W, 3), np.uint8)
        self.masks = np.zeros((self.n, OUT_H, OUT_W), bool)
        self.green = np.zeros((self.n, OUT_H, OUT_W), bool)
        seeds = np.zeros((self.n, OUT_H, OUT_W), bool)
        for i in range(self.n):
            self.static_z[i], self.static_src[i], self.static_col[i] = self.render_rgb_view(i)
            self.masks[i] = self.rgb_mask(i, self.render_depth_view(i))
            seeds[i] = self._hand_seed
            self.green[i] = cv2.dilate(green_mask(self.imgs[i]).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        if BORDER_HAND_TEMPORAL:
            self.add_border_hands(seeds)
        self.static_hit = self.static_src > 0
        self.log(f"masks + renders: {time.time() - t0:.0f} s, mean mask coverage {100 * self.masks.mean():.1f} %")
        if USE_ATLAS:
            self.build_atlas()

    def add_border_hands(self, seeds):
        """Free hand at the image border (skin touching the border, not connected to the tracked arm): union
        of its skin over +-k frames (it barely moves), convex hull of each component (covers the shaded gaps
        between fingers and the nails), padded, object kept."""
        k = BORDER_HAND_TEMPORAL
        for i in range(self.n):
            u = seeds[max(0, i - k): i + k + 1].any(0).astype(np.uint8)
            if not u.any():
                continue
            u = cv2.morphologyEx(u, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            hull = np.zeros_like(u)
            cnts, _ = cv2.findContours(u, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                cv2.fillPoly(hull, [cv2.convexHull(c)], 1)
            hull = cv2.dilate(hull, np.ones((15, 15), np.uint8)) > 0
            self.masks[i] |= hull & ~green_mask(self.imgs[i])

    # ---------------------------------------------------------------- table texture atlas
    def build_atlas(self):
        """Top-down colour map of the table plane from all unmasked, non-object observations.

        Cells never observed (always under the arm) are completed periodically: the breadboard repeats
        with pitch p (estimated from the observed texture), so a cell copies the nearest observed cell
        at an offset of whole periods.
        """
        t0 = time.time()
        pts, cols = [], []
        for j in range(0, self.n, 2):
            near = self.static_hit[j] & ~self.masks[j] & ~self.green[j]
            vv, uu = np.nonzero(near)
            X = self.world_points(j, vv, uu)
            onp = np.abs(X[:, 1] - self.table_y) < 0.01
            pts.append(X[onp][:, [0, 2]]); cols.append(self.imgs[j][vv[onp], uu[onp]])
        P, Cc = np.vstack(pts), np.vstack(cols)
        lo, hi = np.percentile(P, 0.5, axis=0) - 0.05, np.percentile(P, 99.5, axis=0) + 0.05
        # cover every plane ray of every frame
        r = ATLAS_RES
        self.atlas_lo = lo
        W, H = int((hi[0] - lo[0]) / r) + 1, int((hi[1] - lo[1]) / r) + 1
        ix = np.clip(((P[:, 0] - lo[0]) / r).astype(int), 0, W - 1)
        iz = np.clip(((P[:, 1] - lo[1]) / r).astype(int), 0, H - 1)
        flat = iz * W + ix
        order = np.argsort(flat, kind="stable")
        flat, Cs = flat[order], Cc[order].astype(np.float32)
        uniq, start, counts = np.unique(flat, return_index=True, return_counts=True)
        atlas = np.zeros((H * W, 3), np.float32)
        seen = np.zeros(H * W, bool)
        # per-cell median via sorting by luminance within each cell (cells are contiguous after the sort)
        lum = Cs @ np.array([0.299, 0.587, 0.114])
        for k0, c in zip(start, counts):
            if c == 1:
                atlas[flat[k0]] = Cs[k0]
            else:
                seg = slice(k0, k0 + c)
                atlas[flat[k0]] = Cs[seg][np.argsort(lum[seg])[c // 2]]
        seen[uniq] = True
        atlas, seen = atlas.reshape(H, W, 3), seen.reshape(H, W)
        pitch = self.estimate_pitch(atlas, seen)
        p = int(round(pitch / r))
        if PAPER_AWARE_ATLAS:
            atlas, filled = self.complete_atlas_by_class(atlas, seen, p)
            self.atlas, self.atlas_seen, self.atlas_filled, self.pitch = atlas, seen, filled, pitch
            self.log(f"table atlas {W}x{H} @ {1e3 * r:.1f} mm, observed {100 * seen.mean():.0f} %, class-aware "
                     f"completion {100 * filled.mean():.0f} %, pitch {1e3 * pitch:.1f} mm ({time.time() - t0:.0f} s)")
            return
        filled = seen.copy()
        offs = sorted([(a, b) for a in range(-12, 13) for b in range(-12, 13) if (a, b) != (0, 0)], key=lambda q: q[0] ** 2 + q[1] ** 2)
        for a, b in offs:
            todo = ~filled
            if not todo.any():
                break
            sh_seen = np.zeros_like(seen)
            sh_col = np.zeros_like(atlas)
            dy, dx = b * p, a * p
            ys, yd = (slice(dy, None), slice(0, H - dy)) if dy >= 0 else (slice(0, H + dy), slice(-dy, None))
            xs, xd = (slice(dx, None), slice(0, W - dx)) if dx >= 0 else (slice(0, W + dx), slice(-dx, None))
            sh_seen[yd, xd] = seen[ys, xs]
            sh_col[yd, xd] = atlas[ys, xs]
            put = todo & sh_seen
            atlas[put] = sh_col[put]
            filled |= put
        self.atlas, self.atlas_seen, self.atlas_filled, self.pitch = atlas, seen, filled, pitch
        self.log(f"table atlas {W}x{H} @ {1e3 * r:.1f} mm, observed {100 * seen.mean():.0f} %, after periodic "
                 f"completion {100 * filled.mean():.0f} %, pitch {1e3 * pitch:.1f} mm ({time.time() - t0:.0f} s)")

    def complete_atlas_by_class(self, atlas, seen, p):
        """Complete never-seen atlas cells per surface class with straight paper edges.

        Observed cells are labelled breadboard (dark), white paper (bright, unsaturated) or blue paper
        (blue hue). Each paper class is modelled as the minimum-area rectangle of its observed cells (paper
        sheets are rectangles, so their edges are extrapolated as straight lines under the arm). Unseen
        cells inside a sheet get a smooth fill from that sheet's observed colours (normalised Gaussian
        convolution, class median as fallback); unseen cells outside all sheets copy breadboard cells only,
        at whole multiples of the hole pitch p.
        """
        from scipy.ndimage import gaussian_filter
        H, W = seen.shape
        a8 = np.clip(atlas, 0, 255).astype(np.uint8)
        hsv = cv2.cvtColor(a8, cv2.COLOR_RGB2HSV)
        h, sat, val = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
        cls_obs = {"blue": seen & (h >= 85) & (h <= 130) & (sat >= 35) & (val >= 110),
                   "white": seen & (sat < 35) & (val >= 140)}
        board_obs = seen & (val < 110)
        rects = {}
        for name, mobs in cls_obs.items():
            mm = cv2.morphologyEx(mobs.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            mm = cv2.morphologyEx(mm, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            n, lab, st, _ = cv2.connectedComponentsWithStats(mm, connectivity=8)
            big = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 3000]
            if not big:
                continue
            ys, xs = np.nonzero(np.isin(lab, big))
            box = cv2.boxPoints(cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32)))
            poly = np.zeros((H, W), np.uint8)
            cv2.fillPoly(poly, [np.round(box).astype(np.int32)], 1)
            rects[name] = poly > 0
        region = {k: v.copy() for k, v in rects.items()}
        if "blue" in region and "white" in region:          # overlap goes to the class observed more there
            ov = region["blue"] & region["white"]
            if ov.any():
                if (cls_obs["blue"] & ov).sum() >= (cls_obs["white"] & ov).sum():
                    region["white"] &= ~ov
                else:
                    region["blue"] &= ~ov
        out = atlas.copy()
        filled = seen.copy()
        for name, reg in region.items():
            src = cls_obs[name] & reg
            todo = reg & ~seen
            if not todo.any() or src.sum() < 100:
                continue
            w = gaussian_filter(src.astype(np.float32), 12)
            for c in range(3):
                num = gaussian_filter(np.where(src, atlas[..., c], 0).astype(np.float32), 12)
                med = np.median(atlas[..., c][src])
                fillc = np.where(w > 1e-3, num / np.maximum(w, 1e-6), med)
                out[..., c][todo] = fillc[todo]
            filled |= todo
        board_reg = ~np.any(np.stack(list(region.values())), 0) if region else np.ones_like(seen)
        bsrc = board_obs & board_reg
        offs = sorted([(a, b) for a in range(-14, 15) for b in range(-14, 15) if (a, b) != (0, 0)], key=lambda q: q[0] ** 2 + q[1] ** 2)
        for a, b in offs:
            todo = board_reg & ~filled
            if not todo.any():
                break
            dy, dx = b * p, a * p
            sh_ok = np.zeros_like(seen)
            sh_col = np.zeros_like(atlas)
            ys, yd = (slice(dy, None), slice(0, H - dy)) if dy >= 0 else (slice(0, H + dy), slice(-dy, None))
            xs, xd = (slice(dx, None), slice(0, W - dx)) if dx >= 0 else (slice(0, W + dx), slice(-dx, None))
            sh_ok[yd, xd] = bsrc[ys, xs]
            sh_col[yd, xd] = atlas[ys, xs]
            put = todo & sh_ok
            out[put] = sh_col[put]
            filled |= put
        rest = ~filled
        if rest.any() and bsrc.any():
            out[rest] = np.median(atlas[bsrc], axis=0)
            filled |= rest
        self.atlas_class = {k: v for k, v in region.items()}
        return out, filled

    def estimate_pitch(self, atlas, seen):
        """Breadboard hole pitch from the autocorrelation of the observed luminance (default 25 mm)."""
        g = atlas @ np.array([0.299, 0.587, 0.114])
        dark = seen & (g < 90)
        if dark.sum() < 2000:
            return 0.025
        x = np.where(dark, g - g[dark].mean(), 0)
        F = np.fft.rfft2(x)
        ac = np.fft.irfft2(F * np.conj(F), s=x.shape)
        lags = np.arange(int(0.015 / ATLAS_RES), int(0.040 / ATLAS_RES))
        prof = ac[0, lags] + ac[lags, 0]
        return float(lags[np.argmax(prof)] * ATLAS_RES)

    def atlas_lookup(self, X, with_seen=False):
        r, lo = ATLAS_RES, self.atlas_lo
        H, W = self.atlas.shape[:2]
        ix = ((X[:, 0] - lo[0]) / r).astype(int)
        iz = ((X[:, 2] - lo[1]) / r).astype(int)
        ok = (ix >= 0) & (ix < W) & (iz >= 0) & (iz < H)
        ix, iz = np.clip(ix, 0, W - 1), np.clip(iz, 0, H - 1)
        ok &= self.atlas_filled[iz, ix]
        if with_seen:
            return self.atlas[iz, ix], ok, ok & self.atlas_seen[iz, ix]
        return self.atlas[iz, ix], ok

    # ---------------------------------------------------------------- fill
    def gains(self, i, j, masks):
        """Per-channel gain mapping frame j colours to frame i (median ratio on shared static pixels)."""
        sel = self.static_hit[i] & ~masks[i]
        vv, uu = np.nonzero(sel)
        if len(vv) < 200:
            return np.ones(3)
        k = np.linspace(0, len(vv) - 1, 1500).astype(int)
        vv, uu = vv[k], uu[k]
        X = self.world_points(i, vv, uu)
        cj, ok = self.sample(j, X, masks)
        if ok.sum() < 100:
            return np.ones(3)
        ci = self.imgs[i][vv[ok], uu[ok]].astype(float) + 1
        return np.clip(np.median(ci / (cj[ok] + 1), axis=0), 0.6, 1.6)

    def world_points(self, i, vv, uu):
        z = self.static_z[i][vv, uu]
        p = RAYS_OUT[vv, uu] * z[:, None]
        T = self.T_rgb[i]
        return p @ T[:3, :3].T + T[:3, 3]

    def sample(self, j, X, masks):
        T = np.linalg.inv(self.T_rgb[j])
        q = X @ T[:3, :3].T + T[:3, 3]
        z = q[:, 2]
        with np.errstate(all="ignore"):
            u = K_OUT[0, 0] * q[:, 0] / z + K_OUT[0, 2] - 0.5
            v = K_OUT[1, 1] * q[:, 1] / z + K_OUT[1, 2] - 0.5
        ok = (z > 0.05) & (u >= 0) & (u < OUT_W - 1) & (v >= 0) & (v < OUT_H - 1)
        ui, vi = np.where(ok, u, 0).astype(int), np.where(ok, v, 0).astype(int)
        ok &= ~masks[j][vi, ui] & ~masks[j][np.minimum(vi + 1, OUT_H - 1), np.minimum(ui + 1, OUT_W - 1)]
        ok &= self.static_hit[j][vi, ui] & (np.abs(self.static_z[j][vi, ui] - z) < VIS_TOL)
        ok &= ~self.green[j][vi, ui]                          # the object moves: never copy it as background
        fu, fv = (u - ui)[:, None], (v - vi)[:, None]
        im = self.imgs[j].astype(np.float32)
        u1, v1 = np.minimum(ui + 1, OUT_W - 1), np.minimum(vi + 1, OUT_H - 1)
        col = (im[vi, ui] * (1 - fu) * (1 - fv) + im[vi, u1] * fu * (1 - fv) +
               im[v1, ui] * (1 - fu) * fv + im[v1, u1] * fu * fv)
        return col, ok

    def fill(self, i, masks, method="multiview", gain=True, atlas_over_mesh=ATLAS_OVER_MESH):
        """Return the filled image for frame i given the per-frame masks (all frames)."""
        img = self.imgs[i].copy()
        m = masks[i]
        band = cv2.dilate(m.astype(np.uint8), np.ones((2 * FEATHER_PX + 1,) * 2, np.uint8)) > 0
        if method == "telea":
            return cv2.inpaint(img, m.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA), np.zeros(4)
        out = img.astype(np.float32)
        hit = band & self.static_hit[i]
        fillc = np.full(img.shape, np.nan, np.float32)
        mc = self.static_col[i].astype(int)
        mesh_green = (mc[..., 1] > mc[..., 0] + 15) & (mc[..., 1] > mc[..., 2] + 15)   # object remnants in the map
        meshp = hit & (self.static_src[i] == 1) & ~mesh_green
        fillc[meshp] = self.static_col[i][meshp]
        if USE_ATLAS and method != "mesh_only":
            vv, uu = np.nonzero(hit & ((self.static_src[i] == 2) | atlas_over_mesh | mesh_green))
            if len(vv):
                X = self.world_points(i, vv, uu)
                onp = np.abs(X[:, 1] - self.table_y) < 0.01
                col, ok = self.atlas_lookup(X)
                ok &= onp
                fillc[vv[ok], uu[ok]] = col[ok]
        stats = np.zeros(4)                                    # multiview, mesh, telea, total (pixels in m)
        if method == "multiview":
            vv, uu = np.nonzero(hit)
            X = self.world_points(i, vv, uu)
            cnt = np.zeros(len(vv), int)
            order = sorted([j for j in range(self.n) if j != i], key=lambda j: abs(j - i))[:MAX_SOURCES]
            buf = np.full((len(vv), max(K_SAMPLES, K_FAR), 3), np.nan, np.float32)
            far_mode = np.zeros(len(vv), bool)                # pixels with no sample inside the near window
            for j in order:
                if abs(j - i) > NEAR_WINDOW:
                    far_mode |= cnt == 0
                need = np.where(far_mode, cnt < K_FAR, cnt < K_SAMPLES)
                if not need.any():
                    break
                idx = np.nonzero(need)[0]
                col, ok = self.sample(j, X[idx], masks)
                if not ok.any():
                    continue
                if gain:
                    col = col * self.gains(i, j, masks)
                w = idx[ok]
                buf[w, cnt[w]] = col[ok]
                cnt[w] += 1
            if USE_ATLAS and SHADOW_RATIO > 0:
                # the arm's shadow moves with it: a sample much darker than the all-time median of that
                # table cell (the observed atlas, shadow-free) is a shadow, not the background
                onp0 = np.abs(X[:, 1] - self.table_y) < 0.01
                acol0, _, aseen0 = self.atlas_lookup(X, with_seen=True)
                ref = acol0 @ np.array([0.299, 0.587, 0.114])
                lum = buf @ np.array([0.299, 0.587, 0.114], np.float32)
                shadow = (onp0 & aseen0)[:, None] & (lum < SHADOW_RATIO * ref[:, None])
                buf[shadow] = np.nan
                cnt = (~np.isnan(buf[..., 0])).sum(1)
            mv = cnt > 0
            if USE_ATLAS and FAR_PREFER_ATLAS:
                # no near sample: on the table, the atlas (median over ALL observations) beats a few distant
                # samples (moving arm shadow, pose drift); distant samples remain for off-table geometry
                onp = np.abs(X[:, 1] - self.table_y) < 0.01
                acol, aok, aseen = self.atlas_lookup(X, with_seen=True)
                use_atlas = far_mode & onp & aseen
                fillc[vv[use_atlas], uu[use_atlas]] = acol[use_atlas]
                mv &= ~use_atlas
            med = np.nanmedian(buf[mv], axis=1)
            fillc[vv[mv], uu[mv]] = med
            stats[0] = (mv & m[vv, uu]).sum()
            if USE_ATLAS and BORDER_UNOBSERVED_TELEA:
                # never observed at any time AND at the image border (e.g. under the resting free hand at the
                # table's front edge): a periodic breadboard copy is a guess; a smooth fill from the
                # surrounding real pixels looks far more plausible there
                _, _, aseen1 = self.atlas_lookup(X, with_seen=True)
                bb = BORDER_BAND_PX
                near_border = (vv < bb) | (vv >= OUT_H - bb) | (uu < bb) | (uu >= OUT_W - bb)
                guess = ~mv & ~aseen1 & near_border & m[vv, uu]
                fillc[vv[guess], uu[guess]] = np.nan
        have = ~np.isnan(fillc[..., 0])
        stats[1] = (have & m).sum() - stats[0]
        out[have] = fillc[have]
        rest = m & ~have
        stats[2] = rest.sum()
        stats[3] = m.sum()
        res = np.clip(out, 0, 255).astype(np.uint8)
        if rest.any():
            res = cv2.inpaint(res, rest.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
        # feather: alpha 1 inside the mask, ramping to 0 over FEATHER_PX outside it
        dist = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3)
        a = np.clip(1 - dist / FEATHER_PX, 0, 1)[..., None]
        a[~band] = 0
        a[m] = 1
        res = (a * res + (1 - a) * img).astype(np.uint8)
        return res, stats


# -------------------------------------------------------------------- metrics
def ssim_map(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma ** 2, blur(b * b) - mb ** 2, blur(a * b) - ma * mb
    return ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))


def score(pred, truth, sel):
    d = pred[sel].astype(float) - truth[sel].astype(float)
    mse = np.mean(d ** 2)
    g = lambda x: cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
    s = ssim_map(g(pred), g(truth))[sel]
    return {"psnr": float(10 * np.log10(255 ** 2 / max(mse, 1e-9))), "ssim": float(np.mean(s)),
            "mae": float(np.mean(np.abs(d)))}


def evaluate(inp: Inpainter, other_masks, frames, versions):
    """Synthetic-hand test: other trial's masks shifted SYN_SHIFT_PX added to every frame."""
    syn = np.zeros_like(inp.masks)
    s = SYN_SHIFT_PX
    n = min(len(other_masks), inp.n)
    syn[:n, :, : OUT_W + s] = other_masks[:n, :, -s:]
    masks = inp.masks | syn
    res = {k: [] for k in versions}
    count = 0
    for i in frames:
        truth = inp.imgs[i]
        own = cv2.dilate(inp.masks[i].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        sel = syn[i] & ~own & inp.static_hit[i] & ~cv2.dilate(green_mask(truth).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        if sel.sum() < 500:
            continue
        count += 1
        for name, (method, gain) in versions.items():
            if method == "mesh":
                pred, _ = inp.fill(i, masks, "mesh")
            elif method == "multiview_atlas":
                pred, _ = inp.fill(i, masks, "multiview", gain, atlas_over_mesh=True)
            else:
                pred, _ = inp.fill(i, masks, method, gain)
            res[name].append(score(pred, truth, sel) | {"pixels": int(sel.sum())})
    out = {}
    for name, rows in res.items():
        if rows:
            w = np.array([r["pixels"] for r in rows], float)
            out[name] = {k: float(np.average([r[k] for r in rows], weights=w)) for k in ("psnr", "ssim", "mae")}
            out[name]["frames"] = len(rows)
            out[name]["pixels"] = int(w.sum())
    return out


BORDER_BAND_PX = 80


def residual_stats(inp: "Inpainter"):
    """Per-frame leftovers of the human/gripper after masking.

    skin_border: strict-skin pixels (3x3 opened, object excluded) NOT in the mask within BORDER_BAND_PX of
    the image border (the free hand / arm entry); skin_all: same over the whole image; gripper: pixels
    inside the projected tracked-gripper box (depth, above the table) that are not masked and not the object.
    """
    band = np.zeros((OUT_H, OUT_W), bool)
    b = BORDER_BAND_PX
    band[:b] = band[-b:] = True
    band[:, :b] = band[:, -b:] = True
    out = {"skin_border": [], "skin_all": [], "gripper": []}
    for i in range(inp.n):
        img = inp.imgs[i]
        sk = skin_mask(img) & ~green_mask(img)
        sk = cv2.morphologyEx(sk.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        res = sk & ~inp.masks[i]
        out["skin_border"].append(int((res & band).sum()))
        out["skin_all"].append(int(res.sum()))
        rng = inp.tr.depth(i)
        gm = gripper_mask(rng, i, inp.grip, inp.tr.T_world_depth[i], inp.table_y + 0.01)
        sr = inp.render_depth_view(i)
        gm &= np.isfinite(sr) & (rng < sr - np.maximum(DYN_TOL, DYN_TOL_REL * rng))   # really in front of the map
        z = range_to_z(rng)
        pts = RAYS[gm] * z[gm][:, None]
        T = np.linalg.inv(inp.tr.T_world_rgb[i]) @ inp.tr.T_world_depth[i]
        q = pts @ T[:3, :3].T + T[:3, 3]
        g = np.zeros((OUT_H, OUT_W), np.uint8)
        ok = q[:, 2] > 0.05
        u = (K_OUT[0, 0] * q[ok, 0] / q[ok, 2] + K_OUT[0, 2]).astype(int)
        v = (K_OUT[1, 1] * q[ok, 1] / q[ok, 2] + K_OUT[1, 2]).astype(int)
        inb = (u >= 0) & (u < OUT_W) & (v >= 0) & (v < OUT_H)
        g[v[inb], u[inb]] = 1
        g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        obj = cv2.dilate(green_mask(img).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        out["gripper"].append(int((g & ~inp.masks[i] & ~obj).sum()))
    summ = {k: {"mean": float(np.mean(v)), "max": int(np.max(v)), "frames_nonzero": int(np.sum(np.array(v) > 0)),
                "frames_gt_50": int(np.sum(np.array(v) > 50))} for k, v in out.items()}
    # masked table pixels never observed unmasked in ANY frame (filled from the atlas, not real views)
    return summ, out


EVAL_VERSIONS = {"A_opencv_telea": ("telea", False), "B_map_colour": ("mesh", False),
                 "C_multiview": ("multiview", False), "D_multiview_gain": ("multiview", True),
                 "E_multiview_atlas": ("multiview_atlas", False)}


# -------------------------------------------------------------------- outputs
def write_outputs(inp: Inpainter, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    clean, offs, moffs = [], [0], [0]
    stats = np.zeros(4)
    fb, mb = open(out_dir / "clean.bin", "wb"), open(out_dir / "mask.bin", "wb")
    t0 = time.time()
    for i in range(inp.n):
        res, st = inp.fill(i, inp.masks, "multiview", False)
        stats += st
        clean.append(res)
        ok, b = cv2.imencode(".jpg", cv2.cvtColor(res, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 75])
        fb.write(b.tobytes()); offs.append(offs[-1] + len(b))
        ok, b = cv2.imencode(".png", inp.masks[i].astype(np.uint8) * 255)
        mb.write(b.tobytes()); moffs.append(moffs[-1] + len(b))
    fb.close(); mb.close()
    (out_dir / "clean_offsets.json").write_text(json.dumps(offs))
    (out_dir / "mask_offsets.json").write_text(json.dumps(moffs))
    fill_s = time.time() - t0
    fl, ref = [], []
    for i in range(1, inp.n):
        d = np.abs(clean[i].astype(np.int16) - clean[i - 1].astype(np.int16))
        both = inp.masks[i] & inp.masks[i - 1]
        stat = ~(inp.masks[i] | inp.masks[i - 1]) & inp.static_hit[i]
        if both.any() and stat.any():
            fl.append(float(d[both].mean())); ref.append(float(d[stat].mean()))
    write_video(out_dir / "rgb_clean.mp4", clean, fps=float((inp.n - 1) / inp.tr.t[-1]))
    tot = stats[3]
    return clean, {"fill_seconds": fill_s,
                   "flicker": {"filled_region_mean_abs_diff": float(np.mean(fl)), "real_static_region_mean_abs_diff": float(np.mean(ref))},
                   "fill_source_fraction": {
        "multiview": float(stats[0] / tot), "map_or_atlas_colour": float(stats[1] / tot), "telea": float(stats[2] / tot)}}


def write_video(path, frames, fps):
    try:
        import imageio.v2 as imageio
        w = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=7, macro_block_size=8)
        for f in frames:
            w.append_data(f)
        w.close()
    except ImportError:
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), fps, (OUT_W, OUT_H))
        for f in frames:
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release()


def contact_sheet(rows, path):
    sheet = []
    for name, i, orig, mask, clean in rows:
        ov = orig.copy()
        ov[mask] = (0.45 * ov[mask] + 0.55 * np.array([230, 60, 40])).astype(np.uint8)
        tile = np.hstack([orig, ov, clean])
        tile = cv2.resize(tile, (tile.shape[1] // 2, tile.shape[0] // 2), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, f"{name} frame {i}: original | human mask | inpainted", (6, 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1, cv2.LINE_AA)
        sheet.append(tile)
    cv2.imwrite(str(path), cv2.cvtColor(np.vstack(sheet), cv2.COLOR_RGB2BGR))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trials", nargs="*")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-frames", type=int, default=12)
    args = ap.parse_args()
    o3d.utility.random.seed(0)                          # RANSAC table fit -> reproducible masks / atlas
    names = args.trials or list_trials()
    all_names = list_trials()
    inps = {}
    for n in sorted(set(names) | set(all_names)):
        inps[n] = Inpainter(Trial.open(n))
        inps[n].prepare()
    sheet = []
    for n in names:
        inp = inps[n]
        other = inps[[m for m in all_names if m != n][0]].masks if len(all_names) > 1 else inp.masks[::-1]
        frames = np.linspace(10, inp.n - 10, args.eval_frames).astype(int)
        t0 = time.time()
        ev = evaluate(inp, other, frames, EVAL_VERSIONS)
        inp.log(f"synthetic-hand evaluation ({time.time() - t0:.0f} s):")
        for k, v in ev.items():
            inp.log(f"  {k:18s} PSNR {v['psnr']:6.2f} dB  SSIM {v['ssim']:.3f}  MAE {v['mae']:5.2f}  ({v['frames']} frames, {v['pixels']} px)")
        rsum, rper = residual_stats(inp)
        inp.log("residuals: " + ", ".join(f"{k} mean {v['mean']:.1f} max {v['max']} (frames>0: {v['frames_nonzero']})" for k, v in rsum.items()))
        cov = inp.masks.mean(axis=(1, 2))
        metrics = {"evaluation": ev, "residuals": rsum, "residuals_per_frame": rper, "mask_coverage": {"mean": float(cov.mean()), "min": float(cov.min()), "max": float(cov.max())},
                   "params": {"dyn_tol_m": DYN_TOL, "vis_tol_m": VIS_TOL, "k_samples": K_SAMPLES, "skin_grow_px": SKIN_GROW_PX,
                              "feather_px": FEATHER_PX, "synthetic_shift_px": SYN_SHIFT_PX, "recon_version": RECON_VERSION}}
        out_dir = C.PROCESSED_DIR / n / "inpaint"
        if not args.eval_only:
            clean, info = write_outputs(inp, out_dir)
            metrics.update(info)
            inp.log(f"wrote {out_dir} ({info['fill_seconds']:.0f} s); fill sources {info['fill_source_fraction']}")
            for i in (int(inp.n * 0.2), int(inp.n * 0.55), int(inp.n * 0.9)):
                sheet.append((n, i, inp.imgs[i], inp.masks[i], clean[i]))
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    if sheet:
        contact_sheet(sheet, C.FIGURE_DIR / "ml2_inpaint_examples.png")
    eval_figure(names)


def eval_figure(names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.1))
    cols = {"trial_1": "#C25B2A", "trial_2": "#3b6ea8"}
    for k, n in enumerate(names):
        p = C.PROCESSED_DIR / n / "inpaint" / "metrics.json"
        if not p.exists():
            continue
        ev = json.loads(p.read_text())["evaluation"]
        vs = list(ev)
        x = np.arange(len(vs)) + (k - 0.5) * 0.38
        for a, key in zip(ax, ("psnr", "ssim", "mae")):
            a.bar(x, [ev[v][key] for v in vs], 0.38, color=cols.get(n, "k"), label=n)
            a.set_xticks(np.arange(len(vs)), [v.split("_")[0] for v in vs])
    ax[0].set(title="(a) PSNR [dB] (higher better)"); ax[1].set(title="(b) SSIM"); ax[2].set(title="(c) MAE [0-255]")
    ax[1].set_ylim(0.6, 1.0)
    ax[0].legend(frameon=False, fontsize=7)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(C.FIGURE_DIR / "ml2_inpaint_eval.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
