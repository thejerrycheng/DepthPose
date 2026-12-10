"""Make an episode physically consistent, then retarget it to the Franka: no penetration, cube in the fingers.

Input: the 30 Hz episode (data_curation.stack.episode) with image-locked cube poses (data_curation.stack.sync). Everything
below is done in the ROBOT BASE frame, whose z axis is the table normal (the base is bolted to the table).

Cubes
  rest      a resting cube is upright and in contact: the blue cube and the yellow cube before the grasp
            stand ON the table (centre at z_table + L/2), the yellow cube after the release stands ON the
            blue cube (z_table + 3L/2). Horizontal position and yaw are kept from the measurement.
  carried   attached to the hand: its pose in the hand frame is fixed by the rest pose at the grasp and by
            the rest pose at the release and interpolated smoothly in between, so the trajectory is
            continuous with both rest poses by construction (no jump at grasp or release). Lifted (with
            the hand) wherever a corner would be below the table or inside the blue cube.
Hand
  target    T_base_hand = T_base_gripper [R_gh | p* - TCP_Z R_gh e_z]: the Franka TCP (between the pads)
            is on the centre of the held cube, per episode (the grasp depth along the fingers varies by
            ~1.5 cm between demonstrations; one global offset left the cube beside the fingers).
  width     follows the measured jaw gap but never below the cube edge while the cube is between the pads,
            and exactly the cube edge while it is held.
  table     HARD constraint: after inverse kinematics the lowest point of the hand, finger and wrist-link
            collision geometry must be at least MARGIN above the table. Where it is not, the hand target
            is raised by the deficit (smooth upper envelope) and the IK is solved again, up to MAX_PASSES.
            An episode that still touches the table is marked unusable.
Reported per episode: every amount by which a pose was changed, the final clearance, and the image
residual of the final cube poses (so the cost of the constraints in sync is visible).

    python -m data_curation.stack.physics [trials]     # updates episode.npz / episode.json ("physics", "ik")
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation as Rot, Slerp

from data_curation import config as C
from data_curation.dataset import Trial
from data_curation.stack import common as S
from data_curation.stack.robot import Franka, R_CAD_HAND, TCP_Z

MARGIN = 0.002        # m, required clearance of the robot above the table
MAX_PASSES = 6
BLEND = 6             # samples
CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


def upright(T, z):
    """Yaw-only pose at height z with the horizontal position and heading of T (cube symmetry: any axis may be 'up')."""
    R = T[:3, :3]
    up = int(np.argmax(np.abs(R[2, :])))
    c = R[:, (up + 1) % 3].copy()
    c[2] = 0
    c /= np.linalg.norm(c)
    out = np.eye(4)
    out[:3, 0], out[:3, 1], out[:3, 2] = c, np.cross([0, 0, 1.0], c), [0, 0, 1.0]
    out[:3, 3] = [T[0, 3], T[1, 3], z]
    return out


def nearest_symmetric(M):
    """Closest signed permutation matrix with det +1 (one of the cube's 24 rotations) to the rotation M."""
    r, c = linear_sum_assignment(-np.abs(M))
    P = np.zeros((3, 3))
    P[r, c] = np.sign(M[r, c])
    if np.linalg.det(P) < 0:
        k = int(np.argmin(np.abs(M[r, c])))
        P[r[k], c[k]] *= -1
    return P


def interp(Ta, Tb, s):
    out = np.eye(4)
    out[:3, 3] = (1 - s) * Ta[:3, 3] + s * Tb[:3, 3]
    # choose the symmetric copy of Tb closest to Ta, so the blend never spins the cube by ~90 deg
    Rb = Tb[:3, :3] @ nearest_symmetric(Tb[:3, :3].T @ Ta[:3, :3])
    out[:3, :3] = Slerp([0, 1], Rot.from_matrix([Ta[:3, :3], Rb]))(s).as_matrix()
    return out


def envelope(x, sigma=2.0, reach=4):
    """Smooth curve that is everywhere >= x (running max, Gaussian, then max with x)."""
    K = len(x)
    m = np.array([x[max(0, k - reach):k + reach + 1].max() for k in range(K)])
    t = np.arange(-3 * int(sigma) - 1, 3 * int(sigma) + 2)
    w = np.exp(-0.5 * (t / sigma) ** 2); w /= w.sum()
    return np.maximum(np.convolve(np.pad(m, len(t) // 2, mode="edge"), w, "valid"), x)


def process(name, franka, calib, scene, verbose=True):
    from data_curation.stack import sync as Ysync
    d = C.PROCESSED_DIR / name
    ep = dict(np.load(d / "episode.npz"))
    L = float(np.load(d / "cubes.npz")["edge"])
    Tbw, Twb = franka.T_base_world, franka.T_world_base
    nrm = np.array(calib["table"]["normal"])
    zt = float(calib["table"]["offset_m"] - nrm @ Twb[:3, 3])                 # table height in the base frame
    K = len(ep["t"])
    held = ep["held"].astype(bool)
    hi = np.flatnonzero(held)
    tob = lambda T: np.einsum("ij,kjl->kil", Tbw, T)
    Tc, Ys, Bs = tob(ep["T_world_cad"]), tob(ep["T_world_yellow"]), tob(ep["T_world_blue"])
    info = {"table_z_base_m": zt}
    # ---- rest poses in contact
    blue = upright(Bs[0], zt + (-0.5 if S.VIRTUAL_ANCHOR else 0.5) * L)     # virtual anchor: sunk under the mark, top flush with the table
    kg, kr = (int(hi[0]), int(hi[-1])) if len(hi) else (K, K)
    A = upright(Ys[max(kg - 1, 0)], zt + L / 2)
    Bm = Ys[min(kr + 1, K - 1)]
    on_blue = (not S.VIRTUAL_ANCHOR) and np.linalg.norm(Bm[:2, 3] - blue[:2, 3]) < 0.75 * L
    B = upright(Bm, zt + (1.5 if on_blue else 0.5) * L)
    frames_cache = {}

    def frame(k):
        if k not in frames_cache:
            frames_cache[k] = S.rgb_half(Trial.open(name), int(ep["rgb_index"][k]))
        return frames_cache[k]

    def relock(Tb_pose, ks, colour, exclude_pose=None):
        """Place an upright cube ON its support plane where the image says it is.

        A cube known to rest on a plane and seen at a pixel has ONE position (ray-plane intersection), so
        the horizontal position is taken from the image, not from depth: the pose is slid on the plane
        until the IoU residual of its silhouette against the cube-coloured pixels is zero. The first pass
        searches +-90 px, so a bad starting pose (e.g. a blue cube measured while the yellow one still stood
        on it, stack_007) is recovered instead of locking onto the wrong pixels. Returns the pose, the
        distance moved, and the final residual (px) and IoU as an independent acceptance check."""
        T = Tb_pose.copy()
        ks = [k for k in ks if not ("image_stale_s" in ep and ep["image_stale_s"][k] > 0.05)]
        ks = ks[:: max(1, len(ks) // 20)][:25]
        moved, ex = 0.0, None
        if exclude_pose is not None:
            ex = Ysync.regions(Twb @ exclude_pose, L, scene["T_world_rgb"], (S.OUT_H, S.OUT_W))[0]

        def residual(reach):
            R_ = [Ysync.offset(frame(k), Twb @ T, L, scene["T_world_rgb"], colour, exclude=ex, reach=reach) for k in ks]
            R_ = [r for r in R_ if r is not None]
            return (np.median([r[0] for r in R_], axis=0), float(np.median([r[2] for r in R_])), len(R_)) if len(R_) >= 3 else (None, float("nan"), len(R_))

        for it in range(5):
            e, _, _ = residual(90 if it == 0 else 22)
            if e is None or np.linalg.norm(e) < 0.5:
                break
            uv0 = S.project(scene["T_world_rgb"], S.K_OUT, (Twb @ np.r_[T[:3, 3], 1.0])[:3])[0][0]
            Jm = np.stack([S.project(scene["T_world_rgb"], S.K_OUT, (Twb @ np.r_[T[:3, 3] + dv, 1.0])[:3])[0][0] - uv0
                           for dv in (np.array([1e-3, 0, 0]), np.array([0, 1e-3, 0]))], axis=1) / 1e-3      # d(pixel)/d(base x, y)
            dxy = np.linalg.solve(Jm, e)
            T[:2, 3] += dxy
            moved += float(np.linalg.norm(dxy))
        e, iou, nfr = residual(22)
        return T, moved, {"px": None if e is None else float(np.linalg.norm(e)), "iou": iou, "frames": nfr}

    pre_k, post_k = list(range(0, max(kg - 5, 1))), list(range(min(kr + 3, K - 1), K))
    A, mv_a, chk_a = relock(A, pre_k, "yellow")
    blue, mv_blue, chk_b = (blue, 0.0, {"px": None, "iou": None, "frames": 0, "virtual": True}) if S.VIRTUAL_ANCHOR else relock(blue, pre_k, "blue", exclude_pose=A)
    if S.ROBUST_RELEASE and not S.VIRTUAL_ANCHOR:
        # decide "ends on the blue cube" against the RE-LOCATED blue cube: where the first estimate of the blue cube was
        # off by more than its own width (stackb_004), the yellow cube was set on the table height 12 mm from the
        # blue cube's centre, i.e. inside it
        on_blue = bool(np.linalg.norm(Bm[:2, 3] - blue[:2, 3]) < 0.75 * L)
        B = upright(Bm, zt + (1.5 if on_blue else 0.5) * L)
    if on_blue:                                      # the stacked cube rides on the (re-located) blue cube's height
        B[2, 3] = zt + 1.5 * L
    _cjp = json.loads((d / "cubes.json").read_text())
    if S.ROBUST_RELEASE:      # the end pose comes from the batch fit of data_curation.stack.sync (carried pose at the release + what is seen at rest)
        # Fast batches whose rest pose after the release was not measured: after the release the open jaws are still around the cube and the recording stops, so the
        # image search that re-locates a resting cube has nothing reliable to lock onto (it moved the end pose by
        # 60..120 mm in four trials and dragged the carried cube with it). The end pose is the pose the cube was
        # carried to at the release (data_curation.stack.sync), set down on the table; it is not re-located.
        mv_b, chk_e = 0.0, {"px": None, "iou": None, "frames": 0, "not_relocated": True}
    else:
        B, mv_b, chk_e = relock(B, post_k, "yellow")
    info["rest_relock_mm"] = {"blue": 1e3 * mv_blue, "yellow_start": 1e3 * mv_a, "yellow_end": 1e3 * mv_b}
    info["rest_check"] = {"blue": chk_b, "yellow_start": chk_a, "yellow_end": chk_e}
    info["end_offset_from_anchor_mm"] = float(1e3 * np.linalg.norm(B[:2, 3] - blue[:2, 3]))      # where the cube ends, horizontally, relative to what it is put on
    info["anchor"] = "mark" if S.VIRTUAL_ANCHOR else "blue cube"
    info["rest_snap_mm"] = {"blue_dz": float(1e3 * (blue[2, 3] - Bs[0][2, 3])), "yellow_start_dz": float(1e3 * (A[2, 3] - Ys[max(kg - 1, 0)][2, 3])),
                            "yellow_end_dz": float(1e3 * (B[2, 3] - Bm[2, 3])), "yellow_end_on_blue": bool(on_blue),
                            "tilt_removed_deg": [float(np.degrees(np.arccos(np.clip(np.abs(T[2, :3]).max(), -1, 1)))) for T in (Bs[0], Ys[max(kg - 1, 0)], Bm)]}
    # ---- hand targets: TCP on the held cube centre (per-episode grasp offset)
    # where the cube centre is in the handheld gripper's frame: known exactly at the grasp (cube = rest A) and
    # at the release (cube = rest B); their mean is the grasp point, their difference the measured slip
    if len(hi):
        pa = Tc[kg][:3, :3].T @ (A[:3, 3] - Tc[kg][:3, 3])
        pb = Tc[kr][:3, :3].T @ (B[:3, 3] - Tc[kr][:3, 3])
        p_star = 0.5 * (pa + pb)
        info["grasp_point"] = {"cad_at_grasp_mm": (1e3 * pa).tolist(), "cad_at_release_mm": (1e3 * pb).tolist(), "difference_mm": float(1e3 * np.linalg.norm(pa - pb))}
    else:
        p_star = np.array(calib["grasp_point_cad_m"])
    Tgh = np.eye(4)
    Tgh[:3, :3] = R_CAD_HAND
    Tgh[:3, 3] = p_star - TCP_Z * R_CAD_HAND[:, 2]
    hand = Tc @ Tgh
    tcp = hand[:, :3, 3] + TCP_Z * hand[:, :3, 2]
    # ---- carried cube: attached to the hand from the instant it stands at A to the instant it stands at B.
    # Its pose in the HAND frame is O_a = T_hand(kg)^-1 A at the grasp and O_b = T_hand(kr)^-1 B at the
    # release; in between it is the smooth interpolation of the two (smoothstep over the whole carry).
    # The trajectory is therefore continuous with both rest poses BY CONSTRUCTION (no blend window, no
    # jump), the cube moves exactly with the hand, and the small O_a -> O_b drift (measured, reported) is
    # the slip of the cube in the fingers plus estimation error.
    Y = np.repeat(A[None], K, 0)
    Y[kr + 1:] = B
    lift = np.zeros(K)
    carried = {"samples": int(len(hi)), "grasp_cad_mm": (1e3 * np.asarray(p_star)).tolist()}
    need_w = np.zeros(K)
    released = bool(json.loads((d / "cubes.json").read_text()).get("released", True))
    carried["released_in_recording"] = released
    if len(hi):
        if not released:
            # the recording stops while the cube is still in the hand: there is no rest pose after the
            # release to anchor to, so nothing is invented - the cube simply stays rigid in the fingers
            # to the last sample (v1 snapped a made-up end pose onto the table, straight through the blue cube)
            B = hand[kr] @ (np.linalg.inv(hand[kg]) @ A)
        Oa, Ob = np.linalg.inv(hand[kg]) @ A, np.linalg.inv(hand[kr]) @ B
        Ob[:3, :3] = Ob[:3, :3] @ nearest_symmetric(Ob[:3, :3].T @ Oa[:3, :3])        # same symmetric copy of the cube
        sl = Slerp([0.0, 1.0], Rot.from_matrix([Oa[:3, :3], Ob[:3, :3]]))
        for k in hi:
            u = (k - kg) / max(kr - kg, 1)
            u = u * u * (3 - 2 * u)
            O = np.eye(4)
            O[:3, :3], O[:3, 3] = sl(u).as_matrix(), (1 - u) * Oa[:3, 3] + u * Ob[:3, 3]
            Y[k] = hand[k] @ O
            need_w[k] = 2 * (abs(O[1, 3]) + 0.5 * L * np.abs(O[1, :3]).sum())           # jaw opening that clears the cube
        raw = np.zeros(K)
        for k in hi:                                                           # no corner below the table / inside the blue cube
            zmin = (Y[k][:3, :3] @ (CORNERS * L / 2).T)[2].min() + Y[k][2, 3]
            floor = zt + (L if (not S.VIRTUAL_ANCHOR and np.abs(blue[:3, :3].T @ (Y[k][:3, 3] - blue[:3, 3]))[:2].max() < L) else 0.0)
            raw[k] = max(0.0, floor - zmin - 1e-4)
        taper = np.clip(np.minimum(np.arange(K) - kg, kr - np.arange(K)) / 5.0, 0.0, 1.0)
        lift = np.maximum(envelope(raw, sigma=4.0, reach=8) * taper, raw * (taper < 1)) * held     # wide, smooth envelope (never below the violation)
        Y[:, 2, 3] += lift
        off = lambda O: O[:3, 3] - np.array([0, 0, TCP_Z])
        carried |= {"cube_from_tcp_at_grasp_mm": (1e3 * off(Oa)).tolist(), "cube_from_tcp_at_release_mm": (1e3 * off(Ob)).tolist(),
                    "cube_from_tcp_norm_mm": [float(1e3 * np.linalg.norm(off(Oa))), float(1e3 * np.linalg.norm(off(Ob)))],
                    "slip_in_hand_mm": float(1e3 * np.linalg.norm(Ob[:3, 3] - Oa[:3, 3])),
                    "slip_in_hand_deg": float(np.degrees(np.linalg.norm(Rot.from_matrix(Oa[:3, :3].T @ Ob[:3, :3]).as_rotvec()))),
                    "jaw_needed_mm_max": float(1e3 * need_w[held].max())}
    carried["cube_lift_mm_max"] = float(1e3 * lift.max())
    d1 = np.linalg.norm(np.diff(Y[:, :3, 3], axis=0), axis=1)
    carried["cube_step_mm_max"] = float(1e3 * d1.max())
    carried["cube_step_change_mm_max"] = float(1e3 * np.abs(np.diff(d1)).max())      # per-sample change of the step = jerkiness
    info["carried"] = carried
    hand[:, 2, 3] += lift
    # ---- finger width. It follows the demonstrator's measured jaw opening continuously (data_curation.stack.episode),
    # with one constraint: the pads never overlap the cube. For every sample the cube is expressed in the
    # hand frame; whenever it lies in the pad zone the opening must be at least the cube's extent along the
    # jaw axis plus twice its sideways offset (a cube that is off-centre or turned a few degrees needs more
    # room than its edge). While held the pads sit exactly on that surface. Earlier versions only required
    # "at least the cube edge" during the approach, which let a pad sink into an off-centre cube.
    width = ep["width_m"].copy()
    need = np.zeros(K)
    for k in range(K):
        O = np.linalg.inv(hand[k]) @ Y[k]
        if abs(O[0, 3]) < 0.035 and abs(O[2, 3] - TCP_Z) < 0.045:
            need[k] = 2 * (abs(O[1, 3]) + 0.5 * L * np.abs(O[1, :3]).sum())
    need = np.minimum(need, 0.08)
    width = np.maximum(width, need)
    width[held] = np.maximum(need[held], L)
    ker = np.array([1, 2, 3, 2, 1], float) / 9                                      # smooth, but never below the constraint
    width = np.maximum(np.convolve(np.pad(width, 2, mode="edge"), ker, "valid"), np.maximum(need, np.where(held, width, 0.0)))
    carried["pad_overlap_mm_max"] = float(1e3 * np.maximum(need - width, 0).max())
    carried["jaw_step_mm_max"] = float(1e3 * np.abs(np.diff(width)).max())
    # ---- IK with the hard table constraint
    raise_ = np.zeros(K)
    for it in range(MAX_PASSES):
        tgt = hand.copy()
        tgt[:, 2, 3] += raise_
        Q, e_p, e_r = franka.solve(tgt)
        cl = np.array([franka.clearance(Q[k], width[k], zt)[0] for k in range(K)])
        if cl.min() >= MARGIN - 2e-4:
            break
        raise_ = raise_ + envelope(np.maximum(0.0, MARGIN + 3e-4 - cl))
    who = franka.clearance(Q[int(np.argmin(cl))], width[int(np.argmin(cl))], zt)[1]
    mar = np.minimum(Q - franka.lim[:, 0], franka.lim[:, 1] - Q)
    ik = {"pos_err_mm_max": float(1e3 * e_p.max()), "rot_err_deg_max": float(np.degrees(e_r.max())), "min_joint_margin_rad": float(mar.min()),
          "max_joint_step_rad": float(np.abs(np.diff(Q, axis=0)).max()),
          "reach_m": [float(np.linalg.norm(tgt[:, :3, 3], axis=1).min()), float(np.linalg.norm(tgt[:, :3, 3], axis=1).max())],
          "ok": bool(e_p.max() < 2e-3 and e_r.max() < np.radians(1.0))}
    tcp_f = tgt[:, :3, 3] + TCP_Z * tgt[:, :3, 2]
    info["table"] = {"clearance_min_mm": float(1e3 * cl.min()), "closest_body": who, "passes": it + 1, "hand_raise_mm_max": float(1e3 * raise_.max()),
                     "samples_raised": int((raise_ > 1e-4).sum()), "ok": bool(cl.min() >= 0.0),
                     "tcp_above_cube_centre_mm_at_grasp": float(1e3 * (tcp_f[kg][2] - Y[kg][2, 3])) if len(hi) else 0.0}
    info["grasp"] = {"tcp_to_cube_mm_held_max": float(1e3 * np.linalg.norm(tcp_f[held] - Y[held, :3, 3], axis=1).max()) if len(hi) else 0.0,
                     "width_held_mm": 1e3 * L}
    # ---- image residual of the final poses (what the constraints cost in sync)
    tow = lambda T: np.einsum("ij,kjl->kil", Twb, T)
    Yw, Bw = tow(Y), tow(np.repeat(blue[None], K, 0))
    tr = Trial.open(name)
    e_rest, e_car = [], []
    for k in range(0, K, 3):
        if "image_stale_s" in ep and ep["image_stale_s"][k] > 0.05:
            continue
        fr = S.rgb_half(tr, int(ep["rgb_index"][k]))
        r = Ysync.offset(fr, Yw[k], L, scene["T_world_rgb"], "yellow")
        if r is not None:
            (e_car if held[k] else e_rest).append(np.linalg.norm(r[0]))
    info["sync_px_640"] = {"rest_median": float(np.median(e_rest)) if e_rest else None, "carried_median": float(np.median(e_car)) if e_car else None,
                           "carried_p95": float(np.percentile(e_car, 95)) if e_car else None}
    ep |= dict(T_world_yellow=Yw, T_world_blue=Bw, T_base_hand=tgt, q=Q, ik_pos_err=e_p, ik_rot_err=e_r, width_m=width,
               hand_raise_m=raise_, cube_lift_m=lift, table_clearance_m=cl)
    np.savez_compressed(d / "episode.npz", **ep)
    ej = json.loads((d / "episode.json").read_text())
    ej["physics"], ej["ik"] = info, ik
    (d / "episode.json").write_text(json.dumps(ej, indent=1))
    if verbose:
        t, sy = info["table"], info["sync_px_640"]
        c = info["carried"]
        print(f"{name}: clearance {t['clearance_min_mm']:.1f} mm ({t['closest_body']}, {t['passes']} pass, hand raised <= {t['hand_raise_mm_max']:.1f} mm on {t['samples_raised']} samples) | "
              f"cube lift <= {c['cube_lift_mm_max']:.1f} mm, cube-TCP {c.get('cube_from_tcp_norm_mm', [0, 0])[0]:.0f}/{c.get('cube_from_tcp_norm_mm', [0, 0])[1]:.0f} mm, slip {c.get('slip_in_hand_mm', 0):.1f} mm, "
              f"step change <= {c['cube_step_change_mm_max']:.1f} mm | rest snap dz "
              f"{info['rest_snap_mm']['yellow_start_dz']:.1f}/{info['rest_snap_mm']['yellow_end_dz']:.1f}/{info['rest_snap_mm']['blue_dz']:.1f} mm | "
              f"IK {ik['pos_err_mm_max']:.2f} mm, margin {ik['min_joint_margin_rad']:.2f} | sync rest {sy['rest_median']} carried {sy['carried_median']} px"
              + ("" if t["ok"] and ik["ok"] else "  [NOT USABLE]"), flush=True)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trials", nargs="*")
    args = ap.parse_args()
    calib = json.loads((S.SCENE_DIR / "calibration.json").read_text())
    franka, scene = Franka(render=False), S.load_scene()
    for name in args.trials or S.stack_trials():
        if not (C.PROCESSED_DIR / name / "episode.npz").exists():
            continue
        try:
            process(name, franka, calib, scene)
        except Exception as ex:
            import traceback
            print(f"{name}: FAILED {ex}\n{traceback.format_exc()[-600:]}", flush=True)


if __name__ == "__main__":
    main()
