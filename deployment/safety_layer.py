"""Safety layer between a policy and the robot. Every motion the policy asks for goes through vet() first;
the executor (robot_link.run_segment) only accepts the sealed SafePath objects this module produces.

What is executed is a straight joint-space segment from the measured joints to a goal. vet() walks that exact
segment in small steps and cuts it at the first step that would violate ANY of:

  * self-collision or table collision of the arm + Franka Hand capsule model (franka_ctl's SafetyFilter model:
    38 capsule pairs, table half-space), with `extra_clearance_m` on top of its safety distances
  * tool point below `tcp_min_z_m` above the table (raised while a cube is carried), or outside the workspace box
  * tool tilted more than `max_tilt_deg` from pointing straight down (past horizontal = fingers pointing up)
  * joint limits (with margin)
  * optional zones (x, y, radius, min z, name): e.g. while a cube is carried, the tool may not go below stacking
    height over the cube it is being placed on, so the arm never presses the two cubes together

and refuses outright: non-finite numbers, a start that is not where the robot is, a goal further than
`max_segment_rad`, policy targets that jump more than `max_step_rad` between consecutive steps.

It only ever SHORTENS or REFUSES a motion; it never invents one. The franka_ctl server then applies its own
collision QP and limit checks to the same segment, and arm_node re-simulates it at 1 kHz: three independent layers.

Not covered (same as franka_ctl): the cubes themselves, objects held in the gripper beyond the raised tool-point
floor, cables, cameras, people. The E-stop and the enabling device come first.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import numpy as np

FRANKA_CTL = os.environ.get("FRANKA_CTL", os.path.expanduser("~/franka_ctl"))   # robot server: kinematics + collision model
if FRANKA_CTL not in sys.path:
    sys.path.insert(0, FRANKA_CTL)
from server.kin import Arm  # noqa: E402
from server.safety import SafetyFilter, franka_hand_capsules, seg_seg_batch  # noqa: E402

_SEAL = object()
TCP_Z = 0.1034                      # flange -> tool point between the fingertip pads (Franka Hand)


@dataclass(frozen=True)
class Limits:
    start_tol_rad: float = 0.03      # the segment must start at the measured joints
    max_step_rad: float = 0.07       # between consecutive policy targets (2 rad/s at 30 Hz)
    max_segment_rad: float = 0.35    # largest joint travel of one executed segment
    max_tcp_travel_m: float = 0.12   # largest tool-point travel of one executed segment
    path_dev_rad: float = 0.10       # policy targets may leave the straight segment by at most this
    path_span_rad: float = 1.2       # vet_path: largest joint excursion from the start over one path
    path_tcp_travel_m: float = 0.40  # vet_path: largest tool-point distance from the start over one path
    scan_step_rad: float = 0.004     # resolution of the check along the segment
    joint_margin_rad: float = 0.1
    extra_clearance_m: float = 0.001  # beyond the collision model's own safety distances (table: 5 mm above the base plane,
                                      # itself ~7 mm above the measured table; arm-to-arm pairs have self_clearance_m)
    self_clearance_m: float = 0.022   # arm-to-arm pairs: Franka's own self-collision avoidance tripped at ~15 mm (2026-11-26).
                                      # Was 40 until 2026-11-28 (a cube 30 cm from the base could not be reached: the arm folds to 40-41 mm there),
                                      # then 30; 22 the same day. Below ~15 the robot stops itself with an error.
    tcp_min_z_m: float = 0.018       # tool point above the table (fingertips are 9.5 mm below it)
    carry_min_z_m: float = 0.028     # ... while a cube is held (it hangs below the fingertips)
    workspace: tuple = ((0.15, 0.75), (-0.50, 0.50), (0.0, 0.70))   # tool point, robot base frame [m]
    max_tilt_deg: float = 100.0      # the stacking task grasps with the hand HORIZONTAL (demonstrated starts: 91 deg)


@dataclass
class SafePath:
    q_start: np.ndarray
    q_goal: np.ndarray
    carrying: bool
    _seal: object = field(default=None, repr=False)
    waypoints: np.ndarray | None = None      # set by vet_path: the joint waypoints of one smooth trajectory (ends at q_goal)
    n_steps: int = 0                         # policy steps (30 Hz) the path covers

    @property
    def sealed(self) -> bool:
        return self._seal is _SEAL


@dataclass
class Verdict:
    ok: bool                         # something safe to execute exists
    path: SafePath | None
    fraction: float                  # of the requested segment that is kept
    reasons: list
    clearance_mm: float = float("nan")   # smallest collision clearance along the kept part
    nearest: str = ""
    tcp_min_z_mm: float = float("nan")

    def __str__(self):
        head = "OK" if self.ok and self.fraction >= 0.999 else ("SHORTENED" if self.ok else "REFUSED")
        return (f"{head} {100 * self.fraction:.0f}%  clearance {self.clearance_mm:.0f} mm ({self.nearest})  "
                f"tool z min {self.tcp_min_z_mm:.0f} mm" + ("  | " + "; ".join(self.reasons) if self.reasons else ""))


FINGERTIP_BELOW_TCP = 0.0095        # m: the fingertips reach this far past the tool point
_FINGER_AXIS = np.array([np.sin(np.pi / 4), np.cos(np.pi / 4), 0.0])   # finger opening axis in the flange frame (hand y, hand = flange turned -45 deg)


def cube_guard(name, T_base_cube, edge, graspable=True, radius=0.07, margin=0.010, open_half=0.040, finger_gap=0.007):
    """Zone rule that keeps the open hand from coming down ON a cube (the cubes are not in the collision model).
    Within `radius` of the cube, the tool point may go below (cube top + fingertip length + margin) only if the
    fingers will straddle it: the cube's width along the finger opening axis (which grows as the cube is turned
    relative to the fingers) must fit between the open fingers with `finger_gap` to spare on each side.
    graspable=False (the cube that is stacked ON): never.
    Returns a callable(T_base_tool) -> reason or None. Moving up out of the zone is always allowed by vet()."""
    c = np.asarray(T_base_cube, float)[:3, 3]
    yaw = float(np.arctan2(T_base_cube[1, 0], T_base_cube[0, 0]))
    zlim = c[2] + edge / 2 + FINGERTIP_BELOW_TCP + margin

    def rule(T):
        p = T[:3, 3]
        d = p[:2] - c[:2]
        if d @ d > radius * radius or p[2] >= zlim:
            return None
        if not graspable:
            return f"tool point would land on the {name} cube"
        f = (T[:3, :3] @ _FINGER_AXIS)[:2]
        n = float(np.linalg.norm(f))
        if n < 0.5:                                          # finger axis nearly vertical: no straddling grasp from here
            return f"tool point would land on the {name} cube (fingers not level)"
        f /= n
        along = abs(float(d @ f))
        mis = abs((np.degrees(np.arctan2(f[1], f[0]) - yaw) + 45.0) % 90.0 - 45.0)
        # The fingers (80 mm apart when open) straddle the cube if its extent along the finger axis fits between them
        # with `finger_gap` to spare on each side: a square of edge e turned by `mis` is e (|cos| + |sin|) wide.
        half = 0.5 * edge * (abs(np.cos(np.radians(mis))) + abs(np.sin(np.radians(mis))))
        if open_half - along - half < finger_gap:
            return (f"tool point would land on the {name} cube (fingers {1e3 * along:.0f} mm off centre, {mis:.0f} deg off its faces: "
                    f"{1e3 * (open_half - along - half):.0f} mm to spare, need {1e3 * finger_gap:.0f})")
        return None
    return rule


def column_obstacle(T_base_peg, z_table, col, col_h, plate_t, name="peg column"):
    """Zones for a fixed vertical column (the nut-assembly peg: col x col, col_h tall, on a plate_t plate), from the
    50 nut demonstrations replayed through this capsule model (2026-12-07):
      * arm links: no contact with the column's circumscribed capsule (demos: 2.7 mm closest, median 86 mm);
      * hand: its capsules may not reach more than 15 mm into the column's sides (the hand-body capsule is ~12 mm
        thicker than the real hand; 3 of 50 demos come to 13 mm, the median keeps 34 mm);
      * tool point: not within 35 mm of the column axis below 20 mm above its top (demos: 51 mm closest), so the
        fingers never come down on the column.
    Returns two zones for vet()/pose_violation()."""
    c = np.asarray(T_base_peg, float)[:3, 3]
    r_out, r_in = float(np.hypot(col, col)) / 2, col / 2
    top = z_table + col_h
    cap = {"capsule": ([c[0], c[1], z_table + plate_t + r_out], [c[0], c[1], top - r_out]), "r_arm": r_out, "r_hand": r_in,
           "hand_slack": 0.015, "arm_clearance": 0.0, "name": name}
    return [cap, (float(c[0]), float(c[1]), 0.035, top + 0.020, f"top of the {name}")]


class PolicySafetyLayer:
    def __init__(self, table_z: float = 0.0, safety_cfg: dict | None = None, limits: Limits = Limits()):
        self.lim, self.table_z = limits, float(table_z)
        self.arm = Arm()
        F = np.eye(4)
        F[2, 3] = TCP_Z
        self.arm.F_T_EE = F
        self.filter = SafetyFilter(self.arm, dict(safety_cfg or {}, joint_margin_rad=limits.joint_margin_rad), table_z)
        self.filter.set_tool("Franka Hand", franka_hand_capsules())
        self.stats = {"vetted": 0, "ok": 0, "shortened": 0, "refused": 0}

    @classmethod
    def from_franka_ctl(cls, robot: str = "ada", limits: Limits = Limits()):
        import yaml
        cfg = yaml.safe_load(open(os.path.join(FRANKA_CTL, "config", "robots.yaml")))
        return cls(cfg["robots"][robot].get("table_z", 0.0), cfg["motion"].get("safety"), limits)

    # ------------------------------------------------------------------ single pose
    def pose_violation(self, q, carrying=False, zones=None, floor=None):
        """None if the pose is acceptable, else (reason, clearance, label, tcp_z).
        floor: for a move that STARTS a little inside the collision margin (see _escape_floor): the clearance it
        must not go below, instead of the normal margin."""
        L = self.lim
        n = self.filter.nearest(q)
        T = self.arm.fk(q)
        p, z = T[:3, 3], T[2, 3] - self.table_z
        info = (n["clearance"], n.get("label", ""), z)
        if np.any(q < self.arm.q_min + L.joint_margin_rad - 1e-9) or np.any(q > self.arm.q_max - L.joint_margin_rad + 1e-9):
            return ("joint limit margin",) + info
        if n["clearance"] < (L.extra_clearance_m if floor is None else min(L.extra_clearance_m, floor)):
            return (f"collision margin: {n.get('label', '?')}",) + info
        ds = self.filter._raw(q)[0]                      # arm-to-arm capsule distances
        if len(ds) and float(ds.min()) - self.filter.self_safe < L.self_clearance_m:
            i, j = self.filter.pairs[int(np.argmin(ds))]
            return (f"self-collision margin: {self.filter.caps[i][4]} ↔ {self.filter.caps[j][4]}",) + info
        if z < (L.carry_min_z_m if carrying else L.tcp_min_z_m):
            return (f"tool point {1e3 * z:.0f} mm above the table",) + info
        for a, (lo, hi) in zip("xyz", L.workspace):
            v = p["xyz".index(a)] - (self.table_z if a == "z" else 0.0)
            if not lo <= v <= hi:
                return (f"tool point outside the workspace ({a} = {v:.3f} m)",) + info
        for zone in (zones or ()):                          # e.g. the placement floor over the cube being stacked on
            if isinstance(zone, dict) and "capsule" in zone:   # a fixed obstacle (column_obstacle): arm and hand capsules vs it
                why = self._obstacle(q, zone)
                if why:
                    return (why,) + info
                continue
            if callable(zone):                              # a rule on the tool pose (cube_guard)
                why = zone(T)
                if why:
                    return (why,) + info
                continue
            zx, zy, zr, zmin, what = zone
            if (p[0] - zx) ** 2 + (p[1] - zy) ** 2 < zr * zr and p[2] < zmin:
                return (f"tool point below the {what} ({1e3 * p[2]:.0f} < {1e3 * zmin:.0f} mm)",) + info
        tilt = np.degrees(np.arccos(np.clip(-T[2, 2], -1.0, 1.0)))
        if tilt > L.max_tilt_deg:
            return (f"tool tilted {tilt:.0f} deg from straight down",) + info
        return None

    def _obstacle(self, q, zone):
        """Reason if the arm or hand capsules come too close to a capsule obstacle, else None."""
        p0, p1 = (np.asarray(v, float) for v in zone["capsule"])
        A, B, _ = self.filter._world(q)
        n = len(A)
        pa, pb = seg_seg_batch(A, B, np.repeat(p0[None], n, 0), np.repeat(p1[None], n, 0))
        d = np.linalg.norm(pa - pb, axis=1) - self.filter._r
        hand = np.array([c[0] == 8 for c in self.filter.caps])
        da = d - zone["r_arm"]                               # arm links: the obstacle's full (circumscribed) radius, no contact
        dh = d - zone["r_hand"]                              # hand: the obstacle's side half width, minus the hand capsules' excess
        if (~hand).any() and da[~hand].min() < zone.get("arm_clearance", 0.0):
            i = int(np.flatnonzero(~hand)[np.argmin(da[~hand])])
            return f"{self.filter.caps[i][4]} would touch the {zone['name']} ({1e3 * da[i]:.0f} mm)"
        if hand.any() and dh[hand].min() < -zone.get("hand_slack", 0.0):
            i = int(np.flatnonzero(hand)[np.argmin(dh[hand])])
            return f"{self.filter.caps[i][4]} would hit the {zone['name']} ({1e3 * dh[i]:.0f} mm)"
        return None

    def _escape_floor(self, q_now, bad):
        """A move is allowed to go up to the collision margin, and the arm then settles a millimetre past it (it is
        position-controlled with soft gains). Refusing everything from there left the run stuck for ever with the
        open hand around the cube (2026-11-28). So when the measured pose is at most 4 mm inside the margin, the
        move may start, but it may never get closer than the arm is now: along or away only.
        Returns (floor or None, refuse?)."""
        if bad is None or not bad[0].startswith(("collision", "joint")):
            return None, False
        if bad[0].startswith("collision") and bad[1] > -0.004:
            return float(bad[1]) - 1e-4, False
        return None, True

    # ------------------------------------------------------------------ segment
    def vet(self, q_now, q_goal, carrying: bool = False, zones=None) -> Verdict:
        """Straight joint segment from the measured joints q_now to q_goal."""
        L = self.lim
        self.stats["vetted"] += 1
        q_now, q_goal = np.asarray(q_now, float).reshape(-1), np.asarray(q_goal, float).reshape(-1)

        def refuse(why):
            self.stats["refused"] += 1
            return Verdict(False, None, 0.0, [why])
        if q_now.shape != (7,) or q_goal.shape != (7,) or not (np.isfinite(q_now).all() and np.isfinite(q_goal).all()):
            return refuse("joint vectors must be 7 finite numbers")
        bad = self.pose_violation(q_now, carrying)
        floor, no = self._escape_floor(q_now, bad)         # (a self-margin breach may still move: only outward steps pass)
        if no:
            return refuse(f"the robot's CURRENT pose is already inside a safety margin ({bad[0]}); move it away by hand / jog")
        reasons, frac_cap = [], 1.0
        travel = float(np.max(np.abs(q_goal - q_now)))
        if travel < 1e-4:
            return refuse("nothing to do: goal equals the current joints")
        if travel > L.max_segment_rad:
            frac_cap = L.max_segment_rad / travel
            reasons.append(f"joint travel {travel:.2f} rad capped to {L.max_segment_rad} rad")
        n = int(np.ceil(travel * frac_cap / L.scan_step_rad)) + 1
        p0 = self.arm.fk(q_now)[:3, 3]
        good, clear, label, zmin = 0.0, float("inf"), "", float("inf")
        self_d = lambda qq: float(self.filter._raw(qq)[0].min())     # smallest arm-to-arm capsule distance
        d_prev = self_d(q_now)
        z_prev = self.arm.fk(q_now)[2, 3]
        z_start = z_prev                                 # already below a floor: any move that does not go LOWER than the start is allowed
        for s in np.linspace(0.0, frac_cap, n + 1)[1:]:
            q = q_now + s * (q_goal - q_now)
            bad = self.pose_violation(q, carrying, zones, floor=floor)
            if bad is not None and bad[0].startswith("self-collision margin"):
                # Already inside the (wide) arm-to-arm margin: a step that OPENS the gap is how the arm gets out.
                d_now = self_d(q)
                if d_now >= d_prev - 1e-6 and d_now - self.filter.self_safe >= L.extra_clearance_m:
                    bad = None
                d_prev = max(d_prev, d_now)
            if bad is not None and bad[0].startswith("tool point") and "workspace" not in bad[0]:
                # Below the tool-point floor already (e.g. the gripper has just closed on a cube at grasp height and
                # the higher carrying floor now applies): moving UP is how it gets back above the floor.
                z_now = self.arm.fk(q)[2, 3]
                if z_now >= z_start - 0.002 and self.filter.nearest(q)["clearance"] >= L.extra_clearance_m:
                    bad = None
            z_prev = max(z_prev, self.arm.fk(q)[2, 3])
            if bad is None and np.linalg.norm(self.arm.fk(q)[:3, 3] - p0) > L.max_tcp_travel_m:
                bad = (f"tool travel capped to {1e3 * L.max_tcp_travel_m:.0f} mm",)
            if bad is not None:
                reasons.append(bad[0])
                break
            nn = self.filter.nearest(q)
            if nn["clearance"] < clear:
                clear, label = nn["clearance"], nn.get("label", "")
            zmin = min(zmin, self.arm.fk(q)[2, 3] - self.table_z)
            good = float(s)
        if good <= 0.0 or good * travel < 1e-3:
            self.stats["refused"] += 1
            return Verdict(False, None, 0.0, reasons or ["blocked at the first step"])
        self.stats["ok" if good >= 0.999 else "shortened"] += 1
        path = SafePath(q_now.copy(), q_now + good * (q_goal - q_now), bool(carrying), _SEAL)
        return Verdict(True, path, good, reasons, 1e3 * clear, label, 1e3 * zmin)

    # ------------------------------------------------------------------ policy path (one smooth trajectory)
    def vet_path(self, q_now, Q, carrying: bool = False, zones=None) -> Verdict:
        """The policy's consecutive joint targets (H, 7) as ONE trajectory through all of them. The polyline
        q_now -> Q[0] -> Q[1] ... is walked in scan_step_rad steps with every check of vet(); it is cut at the first
        violation, implausible jump, or when it leaves the span / tool-travel caps. What is kept is executed as a
        single smooth move (the server re-checks the smoothed path with its own collision filter)."""
        L = self.lim
        self.stats["vetted"] += 1
        q_now = np.asarray(q_now, float).reshape(-1)
        Q = np.asarray(Q, float)

        def refuse(why):
            self.stats["refused"] += 1
            return Verdict(False, None, 0.0, [why] if isinstance(why, str) else why)
        if q_now.shape != (7,) or Q.ndim != 2 or Q.shape[1] != 7 or len(Q) == 0 or not (np.isfinite(Q).all() and np.isfinite(q_now).all()):
            return refuse("policy output is not a finite (H, 7) joint array")
        bad = self.pose_violation(q_now, carrying)
        floor, no = self._escape_floor(q_now, bad)
        if no:
            return refuse(f"the robot's CURRENT pose is already inside a safety margin ({bad[0]})")
        self_d = lambda qq: float(self.filter._raw(qq)[0].min())
        p0, d_prev, z_prev = self.arm.fk(q_now)[:3, 3], self_d(q_now), self.arm.fk(q_now)[2, 3]
        z_start = z_prev
        kept, reasons, prev, clear, label, zmin, q_last, stop = [], [], q_now, float("inf"), "", float("inf"), q_now, False
        for k, q_t in enumerate(Q):
            step = float(np.max(np.abs(q_t - prev)))
            if step > L.max_step_rad + (L.start_tol_rad if k == 0 else 0.0):
                reasons.append(f"target {k} jumps {step:.2f} rad (limit {L.max_step_rad}); path cut there")
                break
            n = max(1, int(np.ceil(step / (2 * L.scan_step_rad))))        # 8 mrad: under 0.5 deg per check
            for s_ in np.linspace(0.0, 1.0, n + 1)[1:]:
                q = prev + s_ * (q_t - prev)
                bad = self.pose_violation(q, carrying, zones, floor=floor)
                if bad is not None and bad[0].startswith("self-collision margin"):
                    d_now = self_d(q)
                    if d_now >= d_prev - 1e-6 and d_now - self.filter.self_safe >= L.extra_clearance_m:
                        bad = None
                    d_prev = max(d_prev, d_now)
                T = self.arm.fk(q)
                if bad is not None and bad[0].startswith("tool point") and "workspace" not in bad[0]:
                    if T[2, 3] >= z_start - 0.002 and self.filter.nearest(q)["clearance"] >= L.extra_clearance_m:
                        bad = None
                z_prev = max(z_prev, T[2, 3])
                if bad is None and float(np.max(np.abs(q - q_now))) > L.path_span_rad:
                    bad = (f"joint excursion capped to {L.path_span_rad} rad",)
                if bad is None and float(np.linalg.norm(T[:3, 3] - p0)) > L.path_tcp_travel_m:
                    bad = (f"tool travel capped to {1e3 * L.path_tcp_travel_m:.0f} mm",)
                if bad is not None:
                    reasons.append(bad[0])
                    stop = True
                    break
                nn = self.filter.nearest(q)
                if nn["clearance"] < clear:
                    clear, label = nn["clearance"], nn.get("label", "")
                zmin, q_last = min(zmin, T[2, 3] - self.table_z), q
            if stop:
                if float(np.max(np.abs(q_last - prev))) > 2e-3:
                    kept.append(q_last.copy())          # the partial step up to the limit
                break
            kept.append(q_t.copy())
            prev = q_t
        if not kept or float(np.max(np.abs(np.array(kept) - q_now))) < 1e-3:
            self.stats["refused"] += 1
            return Verdict(False, None, 0.0, reasons or ["blocked at the first step"])
        W = np.array(kept)
        frac = len(W) / len(Q)
        self.stats["ok" if (frac >= 0.999 and not reasons) else "shortened"] += 1
        path = SafePath(q_now.copy(), W[-1].copy(), bool(carrying), _SEAL, waypoints=W, n_steps=len(W))
        return Verdict(True, path, frac, reasons, 1e3 * clear, label, 1e3 * zmin)

    # ------------------------------------------------------------------ policy chunk
    def vet_chunk(self, q_now, Q, carrying: bool = False, zones=None) -> Verdict:
        """Consecutive joint targets from the policy (H, 7), first one for the next control step. The chunk is cut
        at the first implausible target, the remaining targets must stay close to the straight segment to the
        last one, and that segment is vetted."""
        L = self.lim
        q_now = np.asarray(q_now, float).reshape(-1)
        Q = np.asarray(Q, float)
        if Q.ndim != 2 or Q.shape[1] != 7 or len(Q) == 0 or not np.isfinite(Q).all():
            self.stats["vetted"] += 1
            self.stats["refused"] += 1
            return Verdict(False, None, 0.0, ["policy output is not a finite (H, 7) joint array"])
        prev, keep, reasons = q_now, 0, []
        for k, q in enumerate(Q):
            step = float(np.max(np.abs(q - prev)))
            if step > L.max_step_rad + (L.start_tol_rad if k == 0 else 0.0):
                reasons.append(f"target {k} jumps {step:.2f} rad (limit {L.max_step_rad}); chunk cut there")
                break
            prev, keep = q, k + 1
        while keep > 1:                                   # targets must be represented by the straight segment
            d = Q[keep - 1] - q_now
            t = np.clip((Q[:keep] - q_now) @ d / max(d @ d, 1e-12), 0, 1)
            dev = float(np.max(np.abs(Q[:keep] - (q_now + t[:, None] * d))))
            if dev <= L.path_dev_rad:
                break
            keep -= 1
            if not reasons or not reasons[-1].startswith("curved"):
                reasons.append("curved chunk shortened to a straight piece")
        if keep == 0:
            self.stats["vetted"] += 1
            self.stats["refused"] += 1
            return Verdict(False, None, 0.0, reasons)
        v = self.vet(q_now, Q[keep - 1], carrying, zones)
        v.reasons = reasons + v.reasons
        v.fraction *= keep / len(Q)
        return v
