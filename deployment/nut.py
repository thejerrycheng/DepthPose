"""The nut-assembly policy on a robot: deploy.core.Deployment with the nut and the peg instead of two cubes.

Same inputs and outputs as Deployment (camera frame rgb / xyz in the world / valid, joint angles, finger opening ->
joint target, gripper command), same control loop, same plan / accept / control calls, so run_policy.py and the
Franka Live runner drive it unchanged. What differs:

  perception  NutTracker, below. The peg (orange, fixed to the table) is fitted from its plate's points; it falls back
              to the curated pose (nut_scene/objects.json) when the plate is not seen. The nut (white) is fitted by
              its top-view footprint (square ring + handle, data_curation.nut.geometry) to the white points between 3 and 45 mm
              above the table, with the arm's pixels and the scene's static white removed. Grasp: the fingers close
              on the handle -> the nut rides in the hand (grasp offset kept); release over the column -> the nut is
              modelled sliding down onto the plate (the column hides it from the camera); otherwise it is measured again.
  tokens      the training's (policy.dataset): reference frame on the peg with the robot base's axes, the nut in its
              own frame (canonical_object 'nut': the handle makes it unique), the peg folded like a cube.
  cubes()     {'nut': T, 'peg': T} in the robot base frame. run_policy.py's cube-only helpers (placement floor and
              placement assist over the blue cube, cube guard) key on 'yellow' / 'blue' and stay off.
  edge        the handle width: what the fingers close on ("holding" = opening > 0.6 edge).

    ML2_STACK_BATCH=nut   (selects nut_scene and task_nut.json)
    dep = NutDeployment(checkpoint, device="cuda", camera=cameras.ML2)
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import cv2
import numpy as np

from data_curation.stack import common as S
from data_curation.nut import geometry as G
from policy.dataset import canonical_object, tokens
from deployment.core import Deployment
from deployment.policy import to_policy

RES = 0.0025                  # m per cell of the top-view grid
BAND = (0.003, 0.045)         # m above the table: white points that can belong to a nut lying flat or seated
PLATE_BAND = (0.001, 0.012)   # m above the table: the peg's plate
MIN_PTS, MIN_SCORE = 60, 0.45
ON_PEG_XY = 0.015             # m: a nut let go with its hole centre this close to the column axis slides down onto the plate
GRASP_NEAR = 0.030            # m: tool point to the handle centre for a grasp to be accepted
CONFIRM = 2                   # agreeing measurements before a jump of > JUMP is accepted
JUMP = 0.030


def _rects(boxes):
    """Top-view rectangles (cx, cy, hx, hy) of boxes in the object frame."""
    return [(float(c[0]), float(c[1]), float(h[0]), float(h[1])) for c, h in boxes]


def _template(rects, yaw, half):
    """Weights on a (2 half + 1)^2 grid centred on the object origin: +1 inside the footprint, -0.6 in the ring of 4
    cells around it (points there argue against this pose), 0 elsewhere (unseen / occluded parts cost nothing)."""
    n = 2 * half + 1
    m = np.zeros((n, n), np.uint8)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    for cx, cy, hx, hy in rects:
        P = np.array([[cx - hx, cy - hy], [cx + hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy]]) @ R.T
        cv2.fillPoly(m, [np.round(P / RES + half).astype(np.int32)], 1)
    ring = cv2.dilate(m, np.ones((9, 9), np.uint8)) - m
    return m.astype(np.float32) - 0.6 * ring.astype(np.float32), m


def fit_footprint(xy, rects, yaws, centre=None, reach=0.05):
    """(x, y, yaw, score) of the footprint best covering the points xy (N, 2), base frame. score = fraction of the
    footprint's cells (as placed) that hold a point, times the fraction of points that fall inside it."""
    extent = max(max(abs(cx) + hx, abs(cy) + hy) for cx, cy, hx, hy in rects)
    half = int(np.ceil((np.hypot(extent, extent) + 0.012) / RES))
    c0 = np.median(xy, 0) if centre is None else np.asarray(centre, float)
    W = half + int(np.ceil(reach / RES))
    ij = np.round((xy - c0) / RES).astype(int) + W
    ok = (ij >= 0).all(1) & (ij < 2 * W + 1).all(1)
    occ = np.zeros((2 * W + 1, 2 * W + 1), np.float32)
    occ[ij[ok, 1], ij[ok, 0]] = 1.0                    # rows = y, columns = x
    best = None
    for yaw in yaws:
        w, m = _template(rects, yaw, half)
        r = cv2.matchTemplate(occ, w, cv2.TM_CCORR)
        _, v, _, loc = cv2.minMaxLoc(r)
        if best is None or v > best[0]:
            best = (v, yaw, loc, m)
    v, yaw, (lx, ly), m = best
    x, y = c0[0] + (lx + half - W) * RES, c0[1] + (ly + half - W) * RES
    win = occ[ly:ly + 2 * half + 1, lx:lx + 2 * half + 1]
    cover = float((win * m).sum() / max(m.sum(), 1))
    inside = float((win * m).sum() / max(occ.sum(), 1))
    return x, y, float(yaw), cover * min(1.0, 1.5 * inside)


class NutTracker:
    """Poses of the nut and the peg in the WORLD frame (like CubeTracker: T, ref, rel, frozen, fixed, log)."""

    def __init__(self, geo, peg, T_world_peg, Twb, z_table_base, static_xyz=None):
        self.geo, self.peg, self.Twb, self.Tbw, self.zt = geo, peg, Twb, np.linalg.inv(Twb), float(z_table_base)
        self.nut_rects = _rects(geo.boxes())
        self.plate_rects = _rects(peg.boxes()[:1])
        self.handle = np.array([geo.outer / 2 + geo.handle_l / 2, 0.0, 0.0, 1.0])          # handle centre, nut frame
        self.T_peg_cal = np.array(T_world_peg, float)
        self.T = {"nut": None, "peg": self.T_peg_cal.copy()}
        self.trusted = {"nut": False, "peg": False}
        self.rel = {"nut": None}
        self.fixed, self.frozen, self.ref, self.log = {}, False, None, []
        self.hist, self.pending, self.peg_hist = [], None, []
        self.static = None
        if static_xyz is not None and len(static_xyz):
            from scipy.spatial import cKDTree
            pb = static_xyz @ self.Tbw[:3, :3].T + self.Tbw[:3, 3]
            pb = pb[(pb[:, 2] > self.zt + BAND[0]) & (pb[:, 2] < self.zt + BAND[1])]
            self.static = cKDTree(pb[:, :2]) if len(pb) else None

    # ---------------------------------------------------------------- helpers (base frame)
    def _nut_b(self):
        return None if self.T["nut"] is None else self.Tbw @ self.T["nut"]

    def _peg_b(self):
        return self.Tbw @ self.T["peg"]

    def _flat(self, x, y, yaw, on_plate=False):
        z = self.zt + (self.peg.plate_t if on_plate else 0.0) + self.geo.thick / 2
        return self.Twb @ G.yaw_pose(x, y, z, yaw)

    def held(self, opening, closing):
        """Fingers commanded closed and stopped on something handle-sized (not closed on nothing, not pried open)."""
        return bool(closing) and 0.5 * self.geo.handle_w < opening < 1.6 * self.geo.handle_w

    # ---------------------------------------------------------------- proprioception (control rate)
    def note_tool(self, T_tool, opening, closing):
        self.hist = (self.hist + [(np.array(T_tool, float), float(opening), bool(closing))])[-8:]
        if self.rel["nut"] is not None:
            if self.held(opening, closing):
                self.T["nut"] = T_tool @ self.rel["nut"]
            elif not closing:
                self._release(T_tool)
            else:
                # closed on nothing / forced open while the command is still "close": the nut slipped out of the hand.
                # Where it fell is not known: measure it again from the camera.
                self.rel["nut"], self.trusted["nut"] = None, False
                self.log.append({"nut": "lost from the hand"})

    def _release(self, T_tool):
        Nb = self.Tbw @ (T_tool @ self.rel["nut"])
        self.rel["nut"] = None
        P = self._peg_b()
        d = float(np.linalg.norm(Nb[:2, 3] - P[:2, 3]))
        if d < ON_PEG_XY and Nb[2, 3] > self.zt + self.peg.plate_t:
            # let go with the hole over the column: it slides down to the plate (hidden by the column from the camera)
            self.T["nut"] = self._flat(P[0, 3], P[1, 3], G.yaw_of(Nb), on_plate=True)
            self.trusted["nut"], why = True, "released onto the peg"
        else:
            self.T["nut"] = self._flat(Nb[0, 3], Nb[1, 3], G.yaw_of(Nb))
            self.trusted["nut"], why = False, f"released {1e3 * d:.0f} mm off the column"
        self.log.append({"nut": why})

    def _try_grasp(self, T_tool, opening, closing):
        if self.T["nut"] is None or self.rel["nut"] is not None or not self.held(opening, closing):
            return False
        ops = [h[1] for h in self.hist[-5:]]
        if len(ops) < 3 or max(ops) - min(ops) > 0.002 or opening > 1.6 * self.geo.handle_w:
            return False                                   # fingers still moving, or closed on nothing
        h = (self.T["nut"] @ self.handle)[:3]
        if np.linalg.norm(T_tool[:3, 3] - h) > GRASP_NEAR:
            return False
        self.rel["nut"] = np.linalg.inv(T_tool) @ self.T["nut"]
        return True

    # ---------------------------------------------------------------- measurement
    def _points(self, xyz, valid, rgb, exclude, colour, band):
        m = valid & S.colour_mask(rgb, colour, 3) & ~exclude
        if m.sum() < MIN_PTS:
            return None
        pb = xyz[m] @ self.Tbw[:3, :3].T + self.Tbw[:3, 3]
        h = pb[:, 2] - self.zt
        pb = pb[(h > band[0]) & (h < band[1])]
        return pb if len(pb) >= MIN_PTS else None

    def _measure_peg(self, xyz, valid, rgb, exclude):
        pb = self._points(xyz, valid, rgb, exclude, "peg", PLATE_BAND)
        P = self.Tbw @ self.T_peg_cal
        if pb is None:
            return None
        pb = pb[np.linalg.norm(pb[:, :2] - P[:2, 3], axis=1) < 0.15]
        if len(pb) < MIN_PTS:
            return None
        y0 = G.yaw_of(P)
        x, y, yaw, sc = fit_footprint(pb[:, :2], self.plate_rects, y0 + np.radians(np.arange(-12, 13, 3)), centre=P[:2, 3], reach=0.06)
        return (x, y, yaw, sc) if sc > MIN_SCORE else None

    def _measure_nut(self, xyz, valid, rgb, exclude):
        pb = self._points(xyz, valid, rgb, exclude, "nut", BAND)
        if pb is None:
            return None
        if self.static is not None:
            d, _ = self.static.query(pb[:, :2], distance_upper_bound=0.008)
            pb = pb[~np.isfinite(d)]
        P = self._peg_b()
        col = np.abs(pb[:, :2] - P[:2, 3]).max(1) < self.peg.col / 2 + 0.004
        pb = pb[~col]
        if len(pb) < MIN_PTS:
            return None
        # the largest cluster on the grid (a stray white thing elsewhere on the table must not pull the fit)
        ij = np.round(pb[:, :2] / 0.01).astype(int)
        ij -= ij.min(0)
        g = np.zeros(ij.max(0) + 1, np.uint8)
        g[ij[:, 0], ij[:, 1]] = 1
        n, lab = cv2.connectedComponents(cv2.dilate(g, np.ones((3, 3), np.uint8)))
        if n > 2:
            L = lab[ij[:, 0], ij[:, 1]]
            pb = pb[L == np.bincount(L)[1:].argmax() + 1]
        Nb = self._nut_b()
        full = Nb is None or not self.trusted["nut"]
        if not full:
            # tracking: a narrow yaw search around the trusted pose. If that fits badly or lands away from the trusted
            # position, the nut was moved (pushed, dropped, turned): search all yaws (a push turns it by up to 40 deg)
            x, y, yaw, sc = fit_footprint(pb[:, :2], self.nut_rects, G.yaw_of(Nb) + np.radians(np.arange(-15, 16, 3)))
            full = sc < 0.6 or np.hypot(x - Nb[0, 3], y - Nb[1, 3]) > 0.01
        if full:
            x, y, yaw, sc = fit_footprint(pb[:, :2], self.nut_rects, np.radians(np.arange(0, 360, 5)))
            x, y, yaw, sc = fit_footprint(pb[:, :2], self.nut_rects, yaw + np.radians(np.arange(-4, 5, 1)), centre=(x, y), reach=0.02)
        if sc < MIN_SCORE:
            return None
        on_plate = np.linalg.norm([x - P[0, 3], y - P[1, 3]]) < ON_PEG_XY + 0.01
        return x, y, yaw, sc, on_plate

    def update(self, xyz, valid, rgb, exclude, T_tool, opening, closing, *_):
        row = {}
        pm = None if self.frozen or "peg" in self.fixed else self._measure_peg(xyz, valid, rgb, exclude)
        if pm is not None:
            self.peg_hist = (self.peg_hist + [pm[:3]])[-5:]
            x, y, yaw = np.median(np.array(self.peg_hist), 0)
            P = self.Tbw @ self.T["peg"]
            self.T["peg"] = self.Twb @ G.yaw_pose(x, y, P[2, 3], yaw)
            self.trusted["peg"], row["peg"] = True, f"measured {pm[3]:.2f}"
        else:
            row["peg"] = "calibrated" if not self.trusted["peg"] else "kept"
        if self.rel["nut"] is not None:
            row["nut"] = "carried"
        elif self._try_grasp(T_tool, opening, closing):
            row["nut"] = "grasped"
        elif self.frozen and self.T["nut"] is not None:
            row["nut"] = "frozen"
        else:
            m = self._measure_nut(xyz, valid, rgb, exclude)
            if m is None:
                row["nut"] = "not seen" if self.T["nut"] is None else "kept"
            else:
                x, y, yaw, sc, on_plate = m
                Tn = self._flat(x, y, yaw, on_plate)
                Nb = self._nut_b()
                jump = Nb is None or np.linalg.norm(Nb[:2, 3] - [x, y]) > JUMP
                if jump and self.trusted["nut"]:
                    # a big jump from a trusted pose must be seen twice (within 15 mm) before it replaces it; after three
                    # measurements away from the trusted pose the newest is taken whatever they say (the nut did move)
                    if self.pending is not None and (np.linalg.norm(self.pending[:2] - [x, y]) < 0.015 or self.pending[2] >= 2):
                        self.pending = None
                    else:
                        self.pending = np.array([x, y, 0 if self.pending is None else self.pending[2] + 1])
                        row["nut"] = f"jump pending {sc:.2f}"
                        self.log.append(row)
                        return self.T
                self.T["nut"], self.trusted["nut"], self.pending = Tn, True, None
                row["nut"] = f"measured {sc:.2f}"
        self.log.append(row)
        return self.T


def _static_white_points():
    """World points of the white things that never move (in the background of every recording): never the nut."""
    sc = json.loads((S.SCENE_DIR / "scene.json").read_text())
    p = S.SCENE_DIR / "background.png"
    zp = S.SCENE_DIR / "background_z.npy"
    if not (p.exists() and zp.exists()):
        return None
    bg = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    z = np.load(zp).astype(np.float32)
    if z.shape[:2] != bg.shape[:2]:
        z = cv2.resize(z, (bg.shape[1], bg.shape[0]), interpolation=cv2.INTER_NEAREST)
    m = (cv2.dilate(S.colour_mask(bg, "nut", 3).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (z > 0)
    v, u = np.nonzero(m)
    K = S.K_OUT * (bg.shape[1] / S.OUT_W)
    K[2, 2] = 1.0
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1) * z[v, u, None]
    T = np.array(sc["T_world_rgb"], float)
    return d @ T[:3, :3].T + T[:3, 3]


class NutDeployment(Deployment):
    def __init__(self, checkpoint, *a, **k):
        self.geo, self.pegg, self.oj = G.load()
        self.static_xyz = _static_white_points()
        super().__init__(checkpoint, *a, **k)
        self.edge = float(self.geo.handle_w)                   # what the fingers close on (run_policy: holding = opening > 0.6 edge)
        self.ict_last = None

    def reset(self):
        super().reset()
        self.tracker = NutTracker(self.geo, self.pegg, self.oj["T_world_peg"], self.Twb, self.oj["z_table_base_m"], self.static_xyz)

    def cubes(self):
        """{'nut': T, 'peg': T} in the robot base frame (None until seen)."""
        return {c: (None if T is None else self.Tbw @ T) for c, T in self.tracker.T.items()}

    def seen_stacked(self):
        """The nut seated: on the plate around the column."""
        N = self.tracker.T["nut"]
        if N is None or self.tracker.rel["nut"] is not None:
            return False
        Nb, Pb = self.Tbw @ N, self.Tbw @ self.tracker.T["peg"]
        return bool(np.linalg.norm(Nb[:2, 3] - Pb[:2, 3]) < ON_PEG_XY + 0.005 and Nb[2, 3] < self.tracker.zt + self.pegg.plate_t + self.geo.thick)

    def look(self, rgb, xyz, valid, q, opening):
        T = self._perceive(rgb, xyz, valid, q, opening, False)
        return T["nut"] is not None and self.tracker.trusted["nut"]

    def plan(self, rgb, xyz, valid, q, opening):
        t0 = time.perf_counter()
        T = self._perceive(rgb, xyz, valid, q, opening, self.closing)
        if T["nut"] is None:
            return None, time.perf_counter() - t0
        t1 = time.perf_counter()
        Nb, Pb, tcp = self.Tbw @ T["nut"], self.Tbw @ T["peg"], self.arm.fk(q) @ self.off
        if self.tracker.ref is None:                           # reference frame of the run: the peg, robot base axes (as in training)
            self.tracker.ref = np.eye(4); self.tracker.ref[:3, 3] = Pb[:3, 3]
            # A deployment scene whose robot base is not the training base (nutreal_scene: the real base, 2026-12-08) names
            # the training base axes in policy_frame.json: the reference frame takes them, so tokens and actions keep the
            # convention the checkpoint was trained with.
            pf = S.SCENE_DIR / "policy_frame.json"
            if pf.exists():
                self.tracker.ref[:3, :3] = np.array(json.loads(pf.read_text())["R_base_policy"], float)
        inv = np.linalg.inv(self.tracker.ref)
        st = SimpleNamespace(tcp=[inv @ tcp], yellow=[canonical_object(inv @ Nb, "nut")], blue=[canonical_object(inv @ Pb, "peg")],
                             closing=[float(self.closing)])
        ict = tokens(st, 0, self.policy.stats)
        self.ict_last = {"tokens": ict, "tcp": tcp, "yellow": Nb, "blue": Pb, "ref": self.tracker.ref, "closing": bool(self.closing),
                         "frozen": bool(self.tracker.frozen), "k": int(self.k)}
        t2 = time.perf_counter()
        pimg = to_policy(self.policy_view(rgb, xyz, valid))
        t3 = time.perf_counter()
        if self.policy_type == "flow":
            chunk, _ = self.policy.plan(pimg, ict, active=self.k < self.active_until)
        else:
            chunk, _ = self.policy.plan(pimg, ict)
        self.ms["tokens"].append(1e3 * (t2 - t1)); self.ms["rectify"].append(1e3 * (t3 - t2)); self.ms["policy"].append(1e3 * (time.perf_counter() - t3))
        return chunk, time.perf_counter() - t0

    def obstacle_points(self):
        """Points (base frame) along the peg column, for a start-route clearance check (the column is 200 mm tall)."""
        P = self.Tbw @ self.tracker.T["peg"]
        return [np.array([P[0, 3], P[1, 3], self.tracker.zt + h]) for h in np.linspace(0.01, self.pegg.col_h, 9)]


def make_deployment(*a, **k):
    """Deployment for the task selected by ML2_STACK_BATCH."""
    return NutDeployment(*a, **k) if S.NUT else Deployment(*a, **k)
