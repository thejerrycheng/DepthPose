"""Cube poses for the policy tokens from perception only (no simulator state): the measurement of the data
curation (data_curation.stack.cubes) run online and causally.

One RGB-D frame -> one cube (measure): HSV colour mask on the depth-registered colour image, dilated (the
over-exposed top face fails the colour test), restricted to valid depth and to pixels that are not the robot
(the robot's silhouette from its joint encoders and the camera calibration); the points of the largest
coloured blob give the cube, its top face (points within TOP_BAND of the 98th height percentile) gives the
pose: centre and yaw from the minimum-area rectangle in the horizontal plane, height = top - L/2. The cube
is taken upright. A measurement counts only when the whole top face is seen (rectangle sides within
SIZE_OK of the edge length); otherwise the last accepted pose is kept.

Episode logic (CubeTracker, the curation's state machine made causal):
  resting   the last accepted measurement
  carried   from the moment the jaws have closed on the cube (commanded closed, measured opening about one
            edge length, tool point within NEAR of the cube) until they open: rigidly attached to the tool,
            T(t) = T_tool(t) T_tool(g)^-1 T(g). No measurement while the fingers hide the cube.
  dropped   jaws closed to less than DROP of the edge while "carried": the cube is not there, detach and measure.

Inputs are hardware-independent: an organised frame (xyz in the camera-fixed world, +y up; valid; registered
colour), a robot-pixel mask, the tool pose from forward kinematics, the measured finger opening and the
gripper command. `sim_frame` makes the frame from the simulator's camera (MuJoCo z-buffer + the composited
policy image); on the robot the same arrays come from the ML2 depth image with colour registered onto it
(ml2.reconstruct.register_color), exactly what data_curation.stack.cubes.measure reads.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from data_curation.stack import common as S

DILATE = 11            # px around the colour mask (curation value, on a grid of similar pixel footprint)
TOP_BAND = 0.006       # m
MIN_PTS = 120
SIZE_OK = (0.53, 1.45)  # accepted top-face rectangle sides / edge length (the curation's 22 .. 60 mm for a 41.5 mm cube)
MAX_BLOBS = 3          # coloured blobs examined per cube and frame
ABOVE = 1.3            # points higher than this many edges above the blob's lowest point are not this cube
CONFIRM = 2            # consecutive agreeing frames before a measurement far from the estimate replaces it
SETTLED = 0.0015       # m, jaw opening change between two frames below which the jaws have stopped on the cube
CONTACT = 0.004        # m above the opening at the grasp: the jaws have let go (curation value)
STILL = 0.006          # m, tool displacement since the close command within which the cube has not been moved (curation value)
KF_R_POS, KF_R_YAW = 0.0025, np.radians(3.0)     # measurement noise (1 sigma): position m, yaw rad
KF_Q_POS, KF_Q_YAW = 0.0003, np.radians(0.3)     # process noise per frame of a resting cube
KF_GATE = 16.27                                  # chi-square, 3 dof, 99.9 %
KF_RELEASE_POS = 0.010                           # position prior (1 sigma) right after the jaws let go
PARTIAL_SIGMA = 0.008                            # position uncertainty (1 sigma) given to a partial-view measurement
NEAR = 0.07            # m, tool-to-cube distance for a grasp (curation value)
GRIP_ON = (0.6, 1.3)   # measured finger opening / edge length while the jaws hold the cube
DROP = 0.5             # opening / edge below which a "carried" cube is not between the jaws
MOVED = 0.010          # m, candidates farther apart than this are different hypotheses
NOISE_MM = float(os.environ.get("LIVE_DEPTH_NOISE_MM", 2.0))     # simulated depth noise (1 sigma, per pixel)


def upright(centre, yaw):
    """Upright cube pose in the +y-up world: rotation about +y by yaw (data_curation.stack.cubes.pose)."""
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    T[:3, 3] = centre
    return T


def box_sdf(Pl, h):
    """Signed distance of points (cube frame) to an axis-aligned cube of half edge h."""
    q = np.abs(Pl) - h
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0)


def fit_box(P, x0, edge):
    """Cube-geometry prior: the upright cube of KNOWN edge whose surface passes through the depth points P.
    x = (cx, cy, cz, yaw); robust least squares on the point-to-surface distance (soft-L1, 3 mm). The points
    are on the visible faces (top, and the sides the camera sees), so the fit uses every face, not only the
    top-face outline. Returns x, rms of the inlier residuals (m)."""
    from scipy.optimize import least_squares
    h = edge / 2

    def res(x):
        c, s_ = np.cos(x[3]), np.sin(x[3])
        d = P - x[:3]
        Pl = np.stack([c * d[:, 0] - s_ * d[:, 2], d[:, 1], s_ * d[:, 0] + c * d[:, 2]], 1)      # R_y(yaw)^T d
        return box_sdf(Pl, h)
    r = least_squares(res, x0, loss="soft_l1", f_scale=0.003, max_nfev=25, x_scale=[0.005, 0.005, 0.005, 0.05])
    e = np.abs(r.fun)
    x = r.x.copy()
    x[3] = (x[3] + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return x, float(np.sqrt(np.mean(e[e < 0.006] ** 2))) if (e < 0.006).any() else 1.0


def fit_box_visible(P, x0, edge, visible):
    """Partial view (the cube is cut off by the image border or hidden in part): the upright cube of known edge
    that (a) passes through the visible points and (b) whose top face, WHEREVER the camera could see it
    (`visible(points) -> bool`), is covered by measured points. (a) alone leaves the cube free to slide under
    the points by the unseen amount; (b) pins the edges that are in view. Returns x, rms (m), seen fraction."""
    from scipy.optimize import least_squares
    from scipy.spatial import cKDTree
    h = edge / 2
    top = P[P[:, 1] > np.percentile(P[:, 1], 98) - TOP_BAND]
    tree = cKDTree(top[:, [0, 2]])
    g = np.linspace(-h * 0.92, h * 0.92, 9)
    G = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)

    def parts(x):
        c, s_ = np.cos(x[3]), np.sin(x[3])
        d = P - x[:3]
        Pl = np.stack([c * d[:, 0] - s_ * d[:, 2], d[:, 1], s_ * d[:, 0] + c * d[:, 2]], 1)
        W = np.stack([x[0] + c * G[:, 0] + s_ * G[:, 1], np.full(len(G), x[1] + h), x[2] - s_ * G[:, 0] + c * G[:, 1]], 1)   # top-face samples, world
        vis = visible(W)
        dist, _ = tree.query(W[:, [0, 2]])
        return box_sdf(Pl, h), np.where(vis, np.maximum(dist - 0.003, 0.0), 0.0), vis

    def res(x):
        a, b, _ = parts(x)
        return np.concatenate([a, 2.0 * b])
    best = None
    for dyaw in (0.0, np.radians(22.5), -np.radians(22.5)):   # a clipped top face gives a poor yaw start: try three
        r = least_squares(res, x0 + np.array([0, 0, 0, dyaw]), loss="soft_l1", f_scale=0.003, max_nfev=30, x_scale=[0.005, 0.005, 0.005, 0.05])
        if best is None or r.cost < best.cost:
            best = r
    x = best.x.copy()
    a, b, vis = parts(x)
    x[3] = (x[3] + np.pi / 4) % (np.pi / 2) - np.pi / 4
    e = np.abs(a)
    return x, float(np.sqrt(np.mean(np.r_[e[e < 0.006], b[vis]] ** 2))) if (e < 0.006).any() else 1.0, float(vis.mean())


def measure(xyz, valid, rgb, name, edge, exclude=None, colour_ok=None, near=None, gate=None, refine=True, partial=False, visible=None):
    """Measurements of one cube in one frame: a list of candidates dict(x=(cx,cy,cz,yaw), T, size, n_top, rms), best first.

    valid: confident depth (used for the geometry); colour_ok: where the registered colour may be trusted (default:
    valid; the curation uses every pixel with depth inside the colour image, also low-confidence ones, because the
    cube's sides are dim in the depth camera). One candidate per coloured blob (the MAX_BLOBS largest). Steps:
    top-face rectangle as in the curation (must look like the cube's top face, SIZE_OK) -> `gate(T)` (where a
    resting cube can be: on the table or on the other cube, inside the workspace) -> box fit with the known edge.
    Order: nearest to `near` (a 3-vector) if given, else largest blob.

    partial=True (acquisition only, when nothing is known about the cube yet, e.g. the arm hides most of it at
    the start): a blob that does not show a whole top face still gives a candidate, from the box fit alone
    (flagged "partial", larger uncertainty)."""
    strict = S.colour_mask(rgb, name) & (valid if colour_ok is None else colour_ok)
    if exclude is not None:
        strict &= ~exclude
    if strict.sum() < 60:
        return []
    n, lab, stats, _ = cv2.connectedComponentsWithStats(strict.astype(np.uint8), 8)
    out = []
    for k in (np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:MAX_BLOBS] + 1):
        if stats[k, cv2.CC_STAT_AREA] < 40:
            break
        x0, y0, w0, h0 = stats[k, :4]
        pad = DILATE
        sl = (slice(max(y0 - pad, 0), y0 + h0 + pad), slice(max(x0 - pad, 0), x0 + w0 + pad))     # work on the blob's window only
        core = lab[sl] == k
        Ps = xyz[sl][core]
        m = (cv2.dilate(core.astype(np.uint8), np.ones((DILATE, DILATE), np.uint8)) > 0) & valid[sl]
        if exclude is not None:
            m &= ~exclude[sl]
        P = xyz[sl][m]
        c = np.median(Ps, axis=0)
        P = P[(np.linalg.norm((P - c)[:, [0, 2]], axis=1) < 0.06) & (P[:, 1] > np.percentile(Ps[:, 1], 3) - 0.003) & (P[:, 1] < c[1] + 0.08)]
        if len(P) < MIN_PTS:
            continue
        # one cube is one edge tall: nothing more than ABOVE edges over the lowest point belongs to it (a cube
        # stacked on this one, the fingers). Without this the yellow cube's top face is taken for the blue cube's.
        P = P[P[:, 1] < np.percentile(P[:, 1], 2) + ABOVE * edge]
        if len(P) < (80 if partial else MIN_PTS):
            continue
        top = np.percentile(P[:, 1], 98)
        F = P[P[:, 1] > top - TOP_BAND]
        if len(F) < (10 if partial else 40):
            continue
        (cx, cz), (w, h), ang = cv2.minAreaRect(F[:, [0, 2]].astype(np.float32))
        yaw = -((np.radians(ang) + np.pi / 4) % (np.pi / 2) - np.pi / 4)   # 4-fold symmetry, folded to [-45, 45) deg
        size = (min(w, h) / edge, max(w, h) / edge)
        whole = bool(SIZE_OK[0] <= size[0] and size[1] <= SIZE_OK[1] and len(P) >= MIN_PTS and len(F) >= 40)
        if not whole and not partial:
            continue
        x = np.array([cx, float(np.median(F[:, 1])) - edge / 2, cz, yaw])
        if not whole:                                         # partial view: the known box through the visible points
            x[[0, 2]] = np.median(F[:, [0, 2]], axis=0)
            Q = P[P[:, 1] > x[1] - 0.3 * edge]
            if visible is not None:
                xr, rms, seen = fit_box_visible(Q, x, edge, visible)
                sig = PARTIAL_SIGMA / 2 if seen > 0.3 else PARTIAL_SIGMA
            else:
                (xr, rms), sig = fit_box(Q, x, edge), PARTIAL_SIGMA
            if np.linalg.norm(xr[:3] - x[:3]) > edge or rms > 0.0025 or (gate is not None and not gate(upright(xr[:3], xr[3]))):
                continue
            out.append({"x": xr, "T": upright(xr[:3], xr[3]), "size": size, "n": len(P), "n_top": len(F), "rms": max(rms, sig / 2), "partial": True})
            continue
        if gate is not None and not gate(upright(x[:3], x[3])):
            continue
        rms = 0.0
        if refine:
            Q = P[P[:, 1] > x[1] - 0.3 * edge]                # the cube's upper part: no table points
            xr, rms = fit_box(Q, x, edge)
            if np.linalg.norm(xr[:3] - x[:3]) < 0.5 * edge and rms < 0.004:     # a fit that ran away is not used
                x = xr
        out.append({"x": x, "T": upright(x[:3], x[3]), "size": size, "n": len(P), "n_top": len(F), "rms": rms})
    if near is not None:
        out.sort(key=lambda m: float(np.linalg.norm(m["x"][:3] - near)))
    return out


def measure_tops(xyz, valid, rgb, name, edge, table, exclude=None, near=None, gate=None, partial=False, visible=None):
    """Geometry-first measurement (needs the table plane, table = (n, d) with height = n.p - d).

    The colour mask finds a cube by its SIDES; its top face is over-exposed to near-white. When the cube stands
    at the image border the sides are cut off and only the top face is in view (20 of the 45 real demonstration
    starts) - colour then finds nothing. A cube's top face, however, is the only thing one edge above the
    table (or two, when stacked) that is not the robot. So: pixels at that height -> blobs -> each blob is a
    top face; colour only decides WHICH cube it is (blue pixels in and under the blob, else yellow).
    A whole top face gives the pose as in the curation plus the box fit; a clipped one (partial=True) the
    visibility-aware fit. Same candidate dicts as measure()."""
    n, d = np.asarray(table[0], float), float(table[1])
    hgt = xyz @ n - d
    ok = valid if exclude is None else valid & ~exclude
    # +-12 mm (was 8 until 2026-11-28): with the Magic Leap the far cube reads 5-7 mm low and dropped out of the band.
    band = ok & ((np.abs(hgt - edge - 0.002) < 0.012) | (np.abs(hgt - 2 * edge - 0.002) < 0.012))
    band = cv2.morphologyEx(band.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    num, lab, stats, _ = cv2.connectedComponentsWithStats(band, 8)
    blue_m, yel_m = S.colour_mask(rgb, "blue"), S.colour_mask(rgb, "yellow")
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    pale = (hsv[..., 2] > 170) & (hsv[..., 1] < 110)          # the over-exposed top face of the yellow cube
    out = []
    for k in (np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:2 * MAX_BLOBS] + 1):
        if stats[k, cv2.CC_STAT_AREA] < 60:
            break
        x0, y0, w0, h0 = stats[k, :4]
        pad = DILATE
        sl = (slice(max(y0 - pad, 0), y0 + h0 + pad), slice(max(x0 - pad, 0), x0 + w0 + pad))
        top = lab[sl] == k
        near_ = cv2.dilate(top.astype(np.uint8), np.ones((DILATE, DILATE), np.uint8)) > 0
        fb = float(blue_m[sl][near_].mean())                  # colour decides which cube
        if (name == "blue") != (fb > 0.15):
            continue
        if name == "blue" and float(blue_m[sl][top].mean()) < 0.4:
            continue                                          # not a blue top face
        if name == "yellow" and float((yel_m[sl][top] | pale[sl][top]).mean()) < 0.6:
            continue                                          # neither yellow nor the pale over-exposed top: clutter
        F = xyz[sl][top]
        if gate is not None:                                  # cheap check before any fitting: roughly where a cube can rest
            T0 = upright(np.median(F, axis=0) - np.array([0, edge / 2, 0]), 0.0)
            T1 = T0.copy()
            if not any(gate(Tq) for Tq in (T0, T1)):
                continue
        level = float(np.median(hgt[sl][top]))                # height of this top face above the table
        side = near_ & ok[sl] & (hgt[sl] > level - 0.8 * edge) & (hgt[sl] < level + 0.004)
        P = xyz[sl][side | top]
        (cx, cz), (w, h), ang = cv2.minAreaRect(F[:, [0, 2]].astype(np.float32))
        yaw = -((np.radians(ang) + np.pi / 4) % (np.pi / 2) - np.pi / 4)
        size = (min(w, h) / edge, max(w, h) / edge)
        x = np.array([cx, float(np.median(F[:, 1])) - edge / 2, cz, yaw])
        whole = bool(SIZE_OK[0] <= size[0] and size[1] <= SIZE_OK[1] and len(F) >= 40 and (visible is None or bool(visible(_top_corners(x, edge)).all())))
        if whole:
            if gate is not None and not gate(upright(x[:3], x[3])):
                continue
            xr, rms = fit_box(P, x, edge)
            if np.linalg.norm(xr[:3] - x[:3]) < 0.5 * edge and rms < 0.004:
                x = xr
            out.append({"x": x, "T": upright(x[:3], x[3]), "size": size, "n": len(P), "n_top": len(F), "rms": rms})
        elif partial and visible is not None and len(F) >= 60 and size[1] <= SIZE_OK[1]:
            x[[0, 2]] = np.median(F[:, [0, 2]], axis=0)
            xr, rms, seen = fit_box_visible(P, x, edge, visible)
            if np.linalg.norm(xr[:3] - x[:3]) > edge or rms > 0.003 or seen < 0.15 or (gate is not None and not gate(upright(xr[:3], xr[3]))):
                continue
            sig = PARTIAL_SIGMA / 2 if seen > 0.4 else PARTIAL_SIGMA
            out.append({"x": xr, "T": upright(xr[:3], xr[3]), "size": size, "n": len(P), "n_top": len(F), "rms": max(rms, sig / 2), "partial": True, "seen": seen})
    if near is not None:
        out.sort(key=lambda m: float(np.linalg.norm(m["x"][:3] - near)))
    return out


def _top_corners(x, edge):
    c, s_, h = np.cos(x[3]), np.sin(x[3]), edge / 2
    G = np.array([[-h, -h], [-h, h], [h, -h], [h, h]])
    return np.stack([x[0] + c * G[:, 0] + s_ * G[:, 1], np.full(4, x[1] + h), x[2] - s_ * G[:, 0] + c * G[:, 1]], 1)


def rest_gate(table_n, table_d, edge, T_base_world=None, box=None):
    """Where a RESTING cube can be: centre one half edge above the table plane (n.p - d) or one and a half (on
    the other cube), within tolerances that cover the measured depth bias (+2 .. +6 mm on the real recordings),
    and - if given - inside the workspace box [[x0,x1],[y0,y1]] of the robot base frame."""
    n = np.asarray(table_n, float)

    def ok(T):
        hgt = float(n @ T[:3, 3] - table_d)
        if not any(k * edge - 0.008 < hgt < k * edge + 0.012 for k in (0.5, 1.5)):
            return False
        if box is not None:
            b = T_base_world @ np.r_[T[:3, 3], 1.0]
            if not (box[0][0] < b[0] < box[0][1] and box[1][0] < b[1] < box[1][1]):
                return False
        return True
    return ok


class CubeKF:
    """Kalman filter of one resting cube, state (cx, cy, cz, yaw): random walk with a small process noise (the
    cube does not move by itself), direct measurements. Yaw is 90-degree periodic."""

    def __init__(self, x, sig_pos=KF_R_POS, sig_yaw=KF_R_YAW):
        self.x = np.array(x, float)
        self.P = np.diag([sig_pos ** 2] * 3 + [sig_yaw ** 2])

    def innovation(self, z):
        v = np.asarray(z, float) - self.x
        v[3] = (v[3] + np.pi / 4) % (np.pi / 2) - np.pi / 4
        return v

    def maha(self, z, R):
        v = self.innovation(z)[:3]
        return float(v @ np.linalg.solve(self.P[:3, :3] + R[:3, :3], v))

    def update(self, z, R):
        self.P = self.P + np.diag([KF_Q_POS ** 2] * 3 + [KF_Q_YAW ** 2])
        v = self.innovation(z)
        K = self.P @ np.linalg.inv(self.P + R)
        self.x = self.x + K @ v
        self.x[3] = (self.x[3] + np.pi / 4) % (np.pi / 2) - np.pi / 4
        self.P = (np.eye(4) - K) @ self.P


class CubeTracker:
    """Causal cube poses (world frame) for both cubes; one per run."""

    def __init__(self, edge, gate=None, refine=True, visible=None, table=None):
        self.edge, self.gate, self.refine, self.visible, self.table = edge, gate, refine, visible, table
        self.T = {c: None for c in ("yellow", "blue")}
        self.kf = {c: None for c in ("yellow", "blue")}       # filter of the resting cube
        self.rel = {c: None for c in ("yellow", "blue")}      # tool^-1 cube while carried
        self.ref = None                                       # the run's reference frame (set by the caller at the first frame)
        self.log = []                                         # per update: state per cube, for the experiment record
        self.cand = {c: [] for c in ("yellow", "blue")}       # measurements that disagree with the estimate, awaiting confirmation
        self.trusted = {c: False for c in ("yellow", "blue")}  # the estimate rests on a whole-top-face measurement (not a partial view)
        self.open_prev, self.open_grasp = None, None
        self.was_closing, self.T_close, self.T_still, self.open_hist = False, None, None, []
        self.fixed = {}                                       # cube -> pose that is known, not measured (the placement mark's virtual anchor)
        self.frozen = False                                   # True: resting cubes keep the pose they have (no camera update); a
                                                              # grasped cube still follows the hand, a released one stays where it was let go

    def note_tool(self, T_tool, opening, closing):
        """Call at the CONTROL rate (proprioception only, no camera). Keeps what the grasp needs between camera
        frames: the tool pose while it is still where the close command was given (the jaws close on the standing
        cube, then the hand lifts - the curation's grasp frame g0), and whether the jaws have stopped."""
        if closing and not self.was_closing:
            self.T_close = self.T_still = T_tool.copy()
        elif closing and self.T_close is not None and np.linalg.norm(T_tool[:3, 3] - self.T_close[:3, 3]) < STILL:
            self.T_still = T_tool.copy()
        elif not closing:
            self.T_close = self.T_still = None
        self.was_closing = bool(closing)
        self.open_hist = (self.open_hist + [float(opening)])[-4:]
        for c, rel in self.rel.items():                       # a carried cube follows the tool at the control rate
            if rel is not None:
                self.T[c] = T_tool @ rel

    @staticmethod
    def _R(m):
        s_ = max(KF_R_POS, 2.0 * m.get("rms", 0.0))          # a poor box fit is trusted less
        return np.diag([s_ ** 2] * 3 + [KF_R_YAW ** 2])

    def _rest(self, c, ms):
        """One frame's candidates for a resting cube -> 'measured' / 'held'. A candidate that passes the
        filter's gate (Mahalanobis distance of the position, chi-square 3 dof at 99.9 %) updates it. One
        outside (the cube was moved, or a false detection) replaces the estimate only after CONFIRM consecutive
        frames agree with each other."""
        if not ms:
            self.cand[c] = []
            return "held"
        kf = self.kf[c]
        if kf is not None:
            m = ms[0]                                         # nearest to the estimate
            if kf.maha(m["x"], self._R(m)) < KF_GATE and np.linalg.norm(m["x"][:3] - kf.x[:3]) < 3 * MOVED:
                self.cand[c] = []
                kf.update(m["x"], self._R(m))
                self.T[c] = upright(kf.x[:3], kf.x[3])
                self.trusted[c] = self.trusted[c] or not m.get("partial")
                return "measured"
        m = max(ms, key=lambda q: q["n_top"]) if not self.cand[c] else min(ms, key=lambda q: float(np.linalg.norm(q["x"][:3] - self.cand[c][-1]["x"][:3])))
        if self.cand[c] and np.linalg.norm(m["x"][:3] - self.cand[c][-1]["x"][:3]) > MOVED:
            self.cand[c] = []
        self.cand[c].append(m)
        if len(self.cand[c]) >= CONFIRM:
            kf = CubeKF(self.cand[c][0]["x"], sig_pos=PARTIAL_SIGMA if self.cand[c][0].get("partial") else KF_R_POS)
            for q in self.cand[c][1:]:
                kf.update(q["x"], self._R(q))
            self.trusted[c] = not any(q.get("partial") for q in self.cand[c])
            self.kf[c], self.cand[c] = kf, []
            self.T[c] = upright(kf.x[:3], kf.x[3])
            return "measured"
        return "held"

    def update(self, xyz, valid, rgb, exclude, T_tool, opening, closing, colour_ok=None):
        e, row = self.edge, {}
        settled = self.open_prev is not None and abs(opening - self.open_prev) < SETTLED
        if len(self.open_hist) == 4:                          # control-rate history available: jaws stopped over the last 3 ticks
            settled = max(self.open_hist) - min(self.open_hist) < SETTLED
        self.open_prev = opening
        for c in ("yellow", "blue"):
            if c in self.fixed:                               # not an object the camera can see: its pose comes from the scene calibration
                self.T[c], self.trusted[c] = self.fixed[c], True
                row[c] = "fixed"
                continue
            if self.rel[c] is not None:                       # carried
                self.open_grasp = min(self.open_grasp, opening)
                if opening > self.open_grasp + CONTACT or opening < DROP * e:     # jaws left the cube (or it is not there)
                    self.T[c], self.rel[c] = T_tool @ self.rel[c], None       # the last carried pose, until measured
                    T = self.T[c]                             # the filter restarts there with a wide prior (the cube settles as it is let go)
                    self.kf[c] = CubeKF([T[0, 3], T[1, 3], T[2, 3], np.arctan2(T[0, 2], T[0, 0])], sig_pos=KF_RELEASE_POS, sig_yaw=0.3)
                    self.cand[c] = []
                else:
                    self.T[c] = T_tool @ self.rel[c]
                    row[c] = "carried"
                    continue
            near = None if self.T[c] is None else self.T[c][:3, 3]
            if self.frozen and self.T[c] is not None:         # located once (deployment option): not measured again
                row[c] = "frozen"
                if (closing and settled and GRIP_ON[0] * e < opening < GRIP_ON[1] * e
                        and np.linalg.norm(T_tool[:3, 3] - self.T[c][:3, 3]) < NEAR and all(self.rel[k] is None for k in self.rel)):
                    self.rel[c], self.open_grasp = np.linalg.inv(self.T_still if self.T_still is not None else T_tool) @ self.T[c], opening
                    self.T[c] = T_tool @ self.rel[c]
                    row[c] = "grasped"
                continue
            # 1) the curation's colour measurement (sides coloured, whole top face): the most specific evidence.
            # 2) only while the cube has no trusted track: the geometry-first detector, which also handles a cube
            #    cut off by the image border (top face only, no coloured side in view) through the partial-view fit.
            ms = measure(xyz, valid, rgb, c, e, exclude, colour_ok, near, self.gate, self.refine)
            if not ms and not self.trusted[c] and self.table is not None:
                ms = measure_tops(xyz, valid, rgb, c, e, self.table, exclude, near, self.gate, partial=True, visible=self.visible)
                ms = [m for m in ms if not m.get("partial")] or ms
            row[c] = self._rest(c, ms)
            if (self.T[c] is not None and self.trusted[c] and closing and settled and GRIP_ON[0] * e < opening < GRIP_ON[1] * e
                    and np.linalg.norm(T_tool[:3, 3] - self.T[c][:3, 3]) < NEAR and all(self.rel[k] is None for k in self.rel)):
                self.rel[c], self.open_grasp = np.linalg.inv(self.T_still if self.T_still is not None else T_tool) @ self.T[c], opening
                self.T[c] = T_tool @ self.rel[c]
                row[c] = "grasped"
        # Grasp inference (the curation's fallback for a cube it could not measure before the grasp): the jaws
        # have closed and stopped at one cube width, no trusted cube estimate is near the tool, nothing is
        # attached -> the cube that was never seen properly is the one between the jaws.
        if (closing and settled and GRIP_ON[0] * e < opening < GRIP_ON[1] * e and all(self.rel[k] is None for k in self.rel)
                and not any(self.trusted[k] and self.T[k] is not None and np.linalg.norm(T_tool[:3, 3] - self.T[k][:3, 3]) < NEAR for k in self.rel)):
            for c in ("yellow", "blue"):
                if not self.trusted[c] and c not in self.fixed:
                    T0 = self.T_still if self.T_still is not None else T_tool
                    self.T[c] = upright(T0[:3, 3], -np.arctan2(T0[2, 0], T0[0, 0]))
                    self.rel[c], self.open_grasp = np.linalg.inv(T0) @ self.T[c], opening
                    self.T[c] = T_tool @ self.rel[c]
                    self.trusted[c], row[c] = True, "inferred"
                    break
        # A cube that is not in the hand stands on the table or on the other cube: its height is known exactly. The
        # measured height carries the camera calibration's error (Magic Leap, 2026-11-28: 5 mm low at the far cube, so
        # the carried cube was pressed into it and the robot's contact reflex fired). Snap it; x, y and yaw stay measured.
        if self.table is not None:
            n_, d_ = np.asarray(self.table[0], float), float(self.table[1])
            for c in ("yellow", "blue"):
                if c in self.fixed or self.rel[c] is not None or self.T[c] is None:
                    continue
                h = float(n_ @ self.T[c][:3, 3] - d_)
                for target in (0.5 * e, 1.5 * e):
                    if abs(h - target) < 0.012:
                        self.T[c] = self.T[c].copy()
                        self.T[c][:3, 3] += n_ * (target - h)
                        break
        self.log.append(row)
        return self.T


def image_visibility(T_world_cam, K, width, height, margin=2):
    """`visible` for measure(): world points that project inside a camera image (a point outside cannot be measured)."""
    def vis(W):
        uv, z = S.project(T_world_cam, K, W)
        return (z > 0) & (uv[:, 0] >= margin) & (uv[:, 0] < width - margin) & (uv[:, 1] >= margin) & (uv[:, 1] < height - margin)
    return vis


def sim_frame(ren, policy_rgb, cls, T_world_rgb, rng=None, noise_mm=NOISE_MM, cam=None):
    """The simulator's RGB-D camera as an organised frame at the working resolution (640 x 360).

    ren: data_curation.stack.robot.Franka right after render(); policy_rgb: the camera's composited colour image;
    cls: the renderer's class map (1 = robot); cam: real2sim.cameras.Camera (intrinsics, depth noise model,
    minimum range) - None = the Magic Leap intrinsics with constant noise. Depth is aligned to colour, as the
    D435's align-to-colour stream and the registered Magic Leap frames are.
    Returns xyz (world), valid, rgb, exclude (robot pixels, dilated)."""
    z = cv2.resize(ren.render_depth(), (S.OUT_W, S.OUT_H), interpolation=cv2.INTER_NEAREST)
    robot = cv2.resize((cls == 1).astype(np.uint8), (S.OUT_W, S.OUT_H), interpolation=cv2.INTER_NEAREST)
    valid = z > (cam.min_depth if cam is not None else 0.0)
    rng = rng or np.random.default_rng()
    if cam is not None and cam.subpixel > 0 and noise_mm > 0:
        z = z + (rng.standard_normal(z.shape).astype(np.float32) * cam.depth_sigma(z).astype(np.float32)) * valid
    elif noise_mm > 0:
        z = z + rng.normal(0, 1e-3 * noise_mm, z.shape).astype(np.float32) * valid
    K = S.K_OUT if cam is None else cam.K_out
    key = (K[0, 0], K[0, 2], K[1, 2])
    if _RAYS.get("key") != key:                               # pixel rays are fixed per camera: build once
        u, v = np.meshgrid(np.arange(S.OUT_W, dtype=np.float32), np.arange(S.OUT_H, dtype=np.float32))
        _RAYS.update(key=key, rays=np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).astype(np.float32))
    R = T_world_rgb[:3, :3].astype(np.float32)
    xyz = (_RAYS["rays"] * z[..., None]) @ R.T + T_world_rgb[:3, 3].astype(np.float32)
    exclude = cv2.dilate(robot, np.ones((5, 5), np.uint8)) > 0
    return xyz, valid, policy_rgb, exclude


_RAYS = {}
