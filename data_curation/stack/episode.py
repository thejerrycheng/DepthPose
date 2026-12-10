"""Uniform 30 Hz episode (states + actions) of one stack_* trial, in the robot base frame.

Time base. The recorder stores one row per RGB frame (~44 Hz, unique stamps) and repeats depth/IR
frames (30 Hz) to fill the rows, so gripper measurements exist only at the UNIQUE depth stamps. The
episode is sampled on a uniform grid of RATE_HZ; every signal is evaluated AT the grid time (smoothed /
interpolated from the measurements) and sample k is paired with the RGB frame j_k nearest in time. The
recorder drops frames in bursts (up to 1.2 s); inside such a hole poses are interpolated and the image is
stale, so an episode whose pose measurements have a hole longer than MAX_POSE_GAP_S is flagged unusable.

Signals at tau:
  gripper pose   Gaussian-in-time smoothing (SIGMA_S) of the tracked CAD pose over the unique, tracked
                 depth frames (positions: weighted mean; rotations: weighted quaternion mean). Samples
                 whose nearest measurement is > GAP_S away are flagged `interpolated`.
  jaw gap        same kernel on 2 * finger_x_offset; `closing` = gap below the open/closed midpoint
                 (hysteresis 2 mm) = the demonstrator's close command; Franka width = gap - jaw offset.
  cubes          yellow: rest A before the grasp, rigidly carried (smoothed gripper pose . G, with the
                 blended residual of data_curation.stack.cubes) until release, rest B after; blue: static.
  robot          hand-frame target for the Franka (data_curation.stack.robot.hand_targets) and its IK solution.

    python -m data_curation.stack.episode [trials]     # -> data/processed/<trial>/episode.npz + episode.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from data_curation import config as C
from data_curation.dataset import Trial
from data_curation.stack import common as S

RATE_HZ = 30.0
SIGMA_S = 0.040
GAP_S = 0.10
REST_M = 0.004      # gripper counts as resting when it stays within this of itself for 0.5 s
LEAD_S = 1.0
MAX_POSE_GAP_S = 0.40   # an episode with a longer hole in the pose measurements (dropped frames) is not used; shorter holes are bridged by interpolation (user decision 2026-11-24: 0.33 s gaps are acceptable)


def smooth_pose(ts, Ts, tq, sigma=SIGMA_S):
    """Gaussian-in-time SE(3) smoothing/resampling. ts (M,), Ts (M,4,4) -> (K,4,4), distance to nearest stamp (K,)."""
    q = Rot.from_matrix(Ts[:, :3, :3]).as_quat()
    for i in range(1, len(q)):                       # sign continuity
        if q[i] @ q[i - 1] < 0:
            q[i] = -q[i]
    out = np.repeat(np.eye(4)[None], len(tq), 0)
    near = np.zeros(len(tq))
    for k, t in enumerate(tq):
        d = ts - t
        near[k] = np.abs(d).min()
        w = np.exp(-0.5 * (d / sigma) ** 2)
        if w.sum() < 1e-6:                           # inside a long gap: linear interpolation of the neighbours
            w = np.zeros(len(ts))
            i1 = int(np.clip(np.searchsorted(ts, t), 1, len(ts) - 1))
            a = (t - ts[i1 - 1]) / (ts[i1] - ts[i1 - 1])
            w[i1 - 1], w[i1] = 1 - a, a
        w /= w.sum()
        out[k, :3, 3] = w @ Ts[:, :3, 3]
        qm = w @ q
        out[k, :3, :3] = Rot.from_quat(qm / np.linalg.norm(qm)).as_matrix()
    return out, near


def smooth_scalar(ts, x, tq, sigma=SIGMA_S):
    out = np.zeros(len(tq))
    for k, t in enumerate(tq):
        w = np.exp(-0.5 * ((ts - t) / sigma) ** 2)
        out[k] = (w @ x) / w.sum() if w.sum() > 1e-6 else np.interp(t, ts, x)
    return out


def hysteresis(x, thr, h):
    out, s = np.zeros(len(x), bool), False
    for i, v in enumerate(x):
        s = (v < thr + h) if s else (v < thr - h)
        out[i] = s
    return out


def build(name, calib, franka=None, verbose=True):
    tr = Trial.open(name)
    d = C.PROCESSED_DIR / name
    grip = dict(np.load(d / "gripper.npz"))
    cub = dict(np.load(d / "cubes.npz"))
    cj = json.loads((d / "cubes.json").read_text())
    t0 = tr.depth_t[0]
    td = (tr.depth_t - t0) * 1e-9
    trgb = (tr.rgb_t - t0) * 1e-9
    uniq = np.r_[True, np.diff(tr.depth_t) > 0] & grip["base_ok"].astype(bool) & np.isfinite(grip["finger_x_offset"])
    ts, Ts, gs = td[uniq], grip["T_world_gripper"][uniq], 2e3 * grip["finger_x_offset"][uniq]
    # Episode extent from the gripper's own motion: it rests on its stand before and after the task.
    # Start LEAD_S before it last leaves rest ahead of the grasp, end LEAD_S after it first comes to rest
    # after the release. This removes idle time of arbitrary length and a manual scene reset at the
    # start of some recordings (done by hand while the gripper is still parked).
    P = Ts[:, :3, 3]
    still = np.array([np.linalg.norm(P[np.abs(ts - t) < 0.25] - p, axis=1).max() < REST_M for t, p in zip(ts, P)])
    g_t0, r_t0 = td[int(cub["g"])], td[int(cub["r"])]
    before = ts[still & (ts < g_t0)]
    after = ts[still & (ts > r_t0)]
    t_start = max(ts[0], before[-1] - LEAD_S) if len(before) else ts[0]
    t_end = min(ts[-1], after[0] + LEAD_S) if len(after) else ts[-1]
    grid = np.arange(t_start, t_end + 1e-9, 1.0 / RATE_HZ)
    j = np.array([int(np.argmin(np.abs(trgb - t))) for t in grid])
    tau = grid.copy()                               # states on the uniform grid; image = nearest RGB frame
    stale = np.abs(trgb[j] - grid)                  # how old that image is (large only inside a recording gap)
    Tc, near = smooth_pose(ts, Ts, tau)
    gap = smooth_scalar(ts, gs, tau)
    K = len(tau)
    # raw (unsmoothed, nearest-measurement) pose for the jitter comparison
    Traw = Ts[[int(np.argmin(np.abs(ts - t))) for t in tau]]
    lo, hi = cj["jaw"]["closed_mm"], cj["jaw"]["open_mm"]
    closing = hysteresis(gap, 0.5 * (lo + hi), 2.0)
    width = np.clip(gap - calib["jaw_offset_mm"], 0.0, 80.0) * 1e-3
    # cubes
    g_t, r_t = td[int(cub["g"])], td[int(cub["r"])]
    A, B, G = cub["A"], cub["B"], cub["G"]
    Ty = np.repeat(A[None], K, 0)
    held = (tau >= g_t) & (tau <= r_t)
    dR, dp = cub["corr_rotvec"], cub["corr_pos"]
    for k in np.flatnonzero(held):
        a = (tau[k] - g_t) / max(r_t - g_t, 1e-6)
        a = a * a * (3 - 2 * a)
        T = Tc[k] @ G
        c = T[:3, 3].copy()
        T[:3, :3] = Rot.from_rotvec(a * dR).as_matrix() @ T[:3, :3]
        T[:3, 3] = c + a * dp
        Ty[k] = T
    Ty[tau > r_t] = B
    Tb = np.repeat(cub["T_blue"][None], K, 0)
    # Close command for the robot: on from the demonstrator's close command (gap below the midpoint) and
    # OFF at the instant the jaws let go of the cube (end of `held`), not when the opening jaws pass the
    # midpoint a few frames later. Replaying the demonstrations in the physics twin showed why: by then
    # the hand is already retreating, so a robot that opens at the midpoint drops the cube from ~1 cm.
    closing = (closing | held) & (tau <= r_t)
    out = dict(t=tau, grid_t=grid, rgb_index=j, T_world_cad=Tc, gap_mm=gap, closing=closing, width_m=width,
               T_world_yellow=Ty, T_world_blue=Tb, held=held, interpolated=near > GAP_S, nearest_meas_s=near, image_stale_s=stale)
    acc = lambda P: np.linalg.norm(np.diff(P, 2, axis=0), axis=1) * RATE_HZ ** 2
    info = {"samples": K, "duration_s": float(tau[-1] - tau[0]), "rate_hz": RATE_HZ,
            "image_stale_ms": {"median": float(1e3 * np.median(stale)), "max": float(1e3 * stale.max())},
            "interpolated_samples": int((near > GAP_S).sum()), "largest_measurement_gap_s": float(np.diff(ts).max()),
            "pose_gap_in_episode_s": float(2 * near.max()), "gap_ok": bool(2 * near.max() <= MAX_POSE_GAP_S),
            "tracked_unique_depth_frames": int(uniq.sum()),
            "smoothing": {"sigma_s": SIGMA_S, "tcp_shift_rms_mm": float(1e3 * np.sqrt(np.mean(np.sum((Tc[:, :3, 3] - Traw[:, :3, 3]) ** 2, 1)))),
                          "accel_median_raw_m_s2": float(np.median(acc(Traw[:, :3, 3]))), "accel_median_smooth_m_s2": float(np.median(acc(Tc[:, :3, 3])))},
            "complete": bool(cj.get("complete", False)), "t_start_s": float(t_start), "t_end_s": float(t_end), "recording_s": float(ts[-1] - ts[0]), "came_to_rest_after_release": bool(len(after)), "t_grasp_s": float(g_t), "t_release_s": float(r_t)}
    if franka is not None:
        tg = franka.hand_targets(Tc, calib["grasp_point_cad_m"], flip=calib.get("flip", False))
        Q, ep, er = franka.solve(tg)
        mar = np.minimum(Q - franka.lim[:, 0], franka.lim[:, 1] - Q)
        out |= dict(T_base_hand=tg, q=Q, ik_pos_err=ep, ik_rot_err=er)
        info["ik"] = {"pos_err_mm_max": float(1e3 * ep.max()), "rot_err_deg_max": float(np.degrees(er.max())),
                      "min_joint_margin_rad": float(mar.min()), "max_joint_step_rad": float(np.abs(np.diff(Q, axis=0)).max()),
                      "reach_m": [float(np.linalg.norm(tg[:, :3, 3], axis=1).min()), float(np.linalg.norm(tg[:, :3, 3], axis=1).max())],
                      "ok": bool(ep.max() < 2e-3 and er.max() < np.radians(1.0))}
    np.savez_compressed(d / "episode.npz", **out)
    (d / "episode.json").write_text(json.dumps(info, indent=1))
    if verbose:
        ik = info.get("ik", {})
        print(f"{name}: {K} samples, {info['duration_s']:.1f} s, interp {info['interpolated_samples']}, max gap {info['largest_measurement_gap_s'] * 1e3:.0f} ms, "
              f"smooth shift {info['smoothing']['tcp_shift_rms_mm']:.2f} mm, accel {info['smoothing']['accel_median_raw_m_s2']:.2f}->{info['smoothing']['accel_median_smooth_m_s2']:.2f} m/s2"
              + (f", IK max {ik['pos_err_mm_max']:.2f} mm / {ik['rot_err_deg_max']:.2f} deg, margin {ik['min_joint_margin_rad']:.2f} rad" if ik else "")
              + ("" if info["complete"] else "  [INCOMPLETE]") + ("" if info["gap_ok"] else "  [POSE GAP]"), flush=True)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trials", nargs="*")
    ap.add_argument("--no-ik", action="store_true")
    args = ap.parse_args()
    calib = json.loads((S.SCENE_DIR / "calibration.json").read_text())
    franka = None
    if not args.no_ik:
        from data_curation.stack.robot import Franka
        franka = Franka(render=False)
    for name in args.trials or S.stack_trials():
        if not (C.PROCESSED_DIR / name / "cubes.npz").exists():
            print(f"{name}: no cubes.npz (cube stage failed); skipped", flush=True)
            continue
        try:
            build(name, calib, franka)
        except Exception as ex:
            print(f"{name}: FAILED {ex}", flush=True)


if __name__ == "__main__":
    main()
