"""Offline UMI pseudo-gripper tracking on recorded ML2 trials.

Runs the vendored live tracker (ml2/tracking/solvepnp_tracking_pseudo_gripper_v4.py,
unmodified) frame by frame on ab_frames + depth_poses, exactly as run_live() does on the
stream, and stores the result in the world frame.

    python -m data_curation.track_gripper                    # every trial in data/raw
    python -m data_curation.track_gripper trial_1 --white-point 17000

Output data/processed/<trial>/gripper.npz (N = frames, NaN where not tracked):
    t                  (N,)       s since first depth frame
    base_ok, finger_ok (N,)       bool
    n_blobs            (N,)       detected marker blobs
    base_err_px, base_err_max_px, finger_err_px, finger_err_max_px, n_base_markers
    finger_x_offset    (N,)       m, finger slide along the gripper x axis (opposing = -x)
    T_world_gripper    (N, 4, 4)  gripper CAD frame (canonical marker coordinates) in the ML2 world
    tcp_world          (N, 3)     midpoint of the two finger marker centroids
    markers_world      (N, 9, 3)  5 base, 2 tracked-finger, 2 opposing-finger marker centres
    T_unity_base/finger/opposing (N, 4, 4)  the transforms the live tracker sends to Unity
    T_cam_gripper      (N, 4, 4)  gripper CAD frame in the OpenCV depth-camera frame
    blobs_px           (N, 12, 2) detected blob centres (NaN padded)
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys

import cv2
import numpy as np

from data_curation import config as C
from data_curation.dataset import Trial, list_trials

MAX_BLOBS = 12


def load_tracker(white_point=C.AB_WHITE_POINT):
    """Import the vendored tracker, falling back to the offline ml2ss stub."""
    import ml2ss.ml2ss_3dcv as cv3d
    if hasattr(cv3d, "AB_SATURATION") and white_point is not None:   # stub only: set the white point
        cv3d.rm_ab_normalize = lambda ab, w=float(white_point): (
            np.clip(np.asarray(ab, np.float32) / w, 0.0, 1.0) * 255.0).astype(np.uint8)
    return importlib.import_module(C.TRACKER_MODULE)


def _hom(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t).reshape(3)
    return T


def gripper_model(trk):
    """Marker geometry in the tracker's object frame plus the object->CAD-frame transform."""
    R_u = trk.unity_transform_rotation(trk.UNITY_BASE_MARKER_EULER_DEGREES)
    T_obj_cad = _hom(R_u, trk.UNITY_BASE_MARKER_POSITION)        # object_points = T_obj_cad * canonical
    return T_obj_cad


def mirror_across_jaw_plane(trk, pts):
    """Reflect object-frame points across the plane through the base origin normal to the slide axis.

    The Unity rig places the opposing finger at the mirror image of the tracked finger about the
    base (z = +0.036 / -0.047 around -0.007 along the slide axis); its slide offset is mirrored too.
    """
    d = trk.finger_offset_vector(1.0)
    d = d / np.linalg.norm(d)
    p0 = np.asarray(trk.UNITY_BASE_MARKER_POSITION, dtype=np.float64)
    return pts - 2.0 * ((pts - p0) @ d)[:, None] * d


def track_trial(trial: Trial, white_point=C.AB_WHITE_POINT, verbose=True):
    trk = load_tracker(white_point)
    T_obj_cad = gripper_model(trk)
    n = trial.n
    nan44 = np.full((n, 4, 4), np.nan)
    out = {
        "t": trial.t, "base_ok": np.zeros(n, bool), "finger_ok": np.zeros(n, bool),
        "n_blobs": np.zeros(n, int), "n_base_markers": np.zeros(n, int),
        "base_err_px": np.full(n, np.nan), "base_err_max_px": np.full(n, np.nan),
        "finger_err_px": np.full(n, np.nan), "finger_err_max_px": np.full(n, np.nan),
        "finger_x_offset": np.full(n, np.nan),
        "T_world_gripper": nan44.copy(), "T_cam_gripper": nan44.copy(),
        "T_unity_base": nan44.copy(), "T_unity_finger": nan44.copy(), "T_unity_opposing": nan44.copy(),
        "tcp_world": np.full((n, 3), np.nan), "markers_world": np.full((n, 9, 3), np.nan),
        "blobs_px": np.full((n, MAX_BLOBS, 2), np.nan),
    }
    state = trk.TrackerState()
    for i in range(n):
        res = trk.process_frame(trial.ab(i), trial.T_world_depth_gl[i], state, track_finger=True)
        nb = len(res.detected_points)
        out["n_blobs"][i] = nb
        if nb:
            out["blobs_px"][i, :min(nb, MAX_BLOBS)] = res.detected_points[:MAX_BLOBS]
        if res.T_base is None:
            continue
        b = res.base
        R_co, _ = cv2.Rodrigues(b.rvec)
        T_cam_obj = _hom(R_co, b.tvec)
        T_world_obj = trial.T_world_depth[i] @ T_cam_obj
        out["base_ok"][i] = True
        out["n_base_markers"][i] = len(b.object_indices)
        out["base_err_px"][i], out["base_err_max_px"][i] = b.mean_error_px, b.max_error_px
        out["T_cam_gripper"][i] = T_cam_obj @ T_obj_cad
        out["T_world_gripper"][i] = T_world_obj @ T_obj_cad
        out["T_unity_base"][i] = res.T_base
        pts_obj = [trk.object_points_3d]
        if res.T_finger is not None:
            f = res.finger
            out["finger_ok"][i] = True
            out["finger_err_px"][i], out["finger_err_max_px"][i] = f.mean_error_px, f.max_error_px
            out["finger_x_offset"][i] = f.x_offset
            out["T_unity_finger"][i] = res.T_finger
            out["T_unity_opposing"][i] = res.T_opposing_finger
            finger = trk.finger_points_with_offset(f.x_offset)
            opposing = mirror_across_jaw_plane(trk, finger)
            pts_obj += [finger, opposing]
            mw = (T_world_obj[:3, :3] @ np.vstack(pts_obj).T).T + T_world_obj[:3, 3]
            out["markers_world"][i] = mw
            out["tcp_world"][i] = 0.5 * (mw[5:7].mean(0) + mw[7:9].mean(0))
        else:
            mw = (T_world_obj[:3, :3] @ trk.object_points_3d.T).T + T_world_obj[:3, 3]
            out["markers_world"][i, :5] = mw
    if verbose:
        print(stats_line(trial.name, out))
    return out


def summarize(out):
    n = len(out["t"])
    s = {"frames": n, "base_tracked": int(out["base_ok"].sum()), "finger_tracked": int(out["finger_ok"].sum()),
         "blob_hist": {int(k): int(v) for k, v in enumerate(np.bincount(out["n_blobs"])) if v},
         "four_marker_frames": int((out["n_base_markers"] == 4).sum())}
    for k in ("base_err_px", "base_err_max_px", "finger_err_px", "finger_err_max_px"):
        v = out[k][np.isfinite(out[k])]
        if v.size:
            s[k] = {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}
    x = out["finger_x_offset"][np.isfinite(out["finger_x_offset"])]
    if x.size:
        s["finger_x_offset_m"] = {"min": float(x.min()), "max": float(x.max()), "median": float(np.median(x))}
    p = out["T_world_gripper"][out["base_ok"], :3, 3]
    if len(p) > 1:
        s["gripper_path_m"] = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        s["gripper_extent_m"] = (p.max(0) - p.min(0)).tolist()
    return s


def stats_line(name, out):
    s = summarize(out)
    e = s.get("base_err_px", {})
    f = s.get("finger_err_px", {})
    return (f"{name}: base {s['base_tracked']}/{s['frames']} (err median {e.get('median', np.nan):.2f} px, "
            f"p95 {e.get('p95', np.nan):.2f}), finger {s['finger_tracked']}/{s['frames']} "
            f"(err median {f.get('median', np.nan):.2f} px), blobs {s['blob_hist']}, "
            f"path {s.get('gripper_path_m', 0):.3f} m")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trials", nargs="*")
    ap.add_argument("--white-point", type=float, default=C.AB_WHITE_POINT)
    args = ap.parse_args()
    for name in args.trials or list_trials():
        trial = Trial.open(name)
        out = track_trial(trial, args.white_point)
        d = C.PROCESSED_DIR / trial.name
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "gripper.npz", **out)
        (d / "gripper_summary.json").write_text(json.dumps(summarize(out), indent=1))


if __name__ == "__main__":
    main()
