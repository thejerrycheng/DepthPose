"""Dataset-level constants of the stack_* recordings, estimated from the per-trial cube results.

  cube edge        median vertical offset of the stacked yellow cube over the blue one (= yellow edge);
                   cross-checked with the top-face rectangles and the jaw's closed plateau.
  table            the black breadboard returns unusable depth (docs: tilt changes by 20 deg with the
                   amplitude threshold), so the table is taken from the cubes: plane through the
                   (x, z, top - edge) points of every resting cube; residual and tilt vs world +y reported.
  grasp point      median position of the held cube centre in the gripper CAD frame = functional TCP.
  jaw offset       closed-plateau gap minus the cube edge (finger pad / marker offset); Franka width =
                   gap - offset, so that holding the cube commands exactly the cube width.

    python -m data_curation.stack.calibrate      # -> stack_scene/calibration.json
"""
from __future__ import annotations

import json

import numpy as np

from data_curation import config as C
from data_curation.stack import common as S


def main():
    rows = []
    for n in S.stack_trials():
        p = C.PROCESSED_DIR / n / "cubes.json"
        if p.exists():
            j = json.loads(p.read_text())
            if "failed" not in j:
                rows.append((n, j, dict(np.load(C.PROCESSED_DIR / n / "cubes.npz"))))
    comp = [(n, j, c) for n, j, c in rows if j.get("complete") and "A" in c]
    e_used = float(comp[0][2]["edge"])
    vert = np.array([j["stack_offset_mm"]["vertical"] for _, j, _ in comp])
    top = np.array([j["yellow_rest_A"]["top_face_mm"] for _, j, _ in comp if "top_face_mm" in j["yellow_rest_A"]])
    jaw = np.array([j["jaw"]["closed_mm"] for _, j, _ in comp])
    edge = float(np.median(vert)) * 1e-3
    # table points: cube centre minus half the edge used in the cube stage
    P = np.array([c[k][:3, 3] - [0, e_used / 2, 0] for _, _, c in comp for k in ("A", "T_blue")])
    edge_source = "median height of the stacked yellow cube over the blue one"
    measured_edge = edge
    if S.ROBUST_RELEASE and not S.VIRTUAL_ANCHOR:
        # Fast stacking batch: few trials have a measured rest pose on the blue cube (8 of 19), so the stack height
        # is a noisy edge estimate (38.3 mm, IQR 37.1..39.2). Same physical cubes as the first batch: its edge is used.
        edge = float(json.loads((C.PROCESSED_DIR / "stack_scene" / "calibration.json").read_text())["cube_edge_m"])
        edge_source = "stack batch calibration (same cube); this batch's own stack height is recorded as a check"
    if S.VIRTUAL_ANCHOR:
        # Single-cube batch: nothing is stacked, so the edge cannot be measured this way. It is the SAME physical
        # cube as in the stack batch: take that batch's calibrated edge. Table points: the yellow cube where it
        # stood before the grasp, and where it was measured at rest after the release (when it was).
        edge = float(json.loads((C.PROCESSED_DIR / "stack_scene" / "calibration.json").read_text())["cube_edge_m"])
        edge_source = "stack batch calibration (same cube)"
        P = np.array([c["A"][:3, 3] - [0, e_used / 2, 0] for _, _, c in comp]
                     + [c["B"][:3, 3] - [0, e_used / 2, 0] for _, j, c in comp if j.get("rest_B_measured")])
    # Table normal: the robot is bolted to the table, so its base z axis (ICP of link0, data_curation.stack.robot)
    # IS the table normal. A free plane fit through the cube contact points is reported for reference
    # only: the cubes cover a small patch of the table, so its tilt is ill-conditioned.
    A = np.c_[P[:, [0, 2]], np.ones(len(P))]
    coef, *_ = np.linalg.lstsq(A, P[:, 1], rcond=None)
    free = np.array([-coef[0], 1.0, -coef[1]]); free /= np.linalg.norm(free)
    bp = S.SCENE_DIR / "robot_base.json"
    nrm = np.array(json.loads(bp.read_text())["T_world_base"])[:3, 2] if bp.exists() else np.array([0.0, 1.0, 0.0])
    hgt = P @ nrm
    res = hgt - np.median(hgt)
    gp = np.array([j["grasp_point_cad_m"] for _, j, _ in comp])
    out = {"trials_used": len(comp), "trials_with_cubes": len(rows),
           "cube_edge_m": edge, "cube_edge_measured_here_m": measured_edge, "cube_edge_source": edge_source, "anchor": "virtual cube under the placement mark" if S.VIRTUAL_ANCHOR else "blue cube", "cube_edge_checks_mm": {"stack_vertical_median": float(np.median(vert)), "stack_vertical_iqr": np.percentile(vert, [25, 75]).tolist(),
                                                         "top_face_median": np.median(top, 0).tolist(), "jaw_closed_plateau_median": float(np.median(jaw))},
           "table": {"normal": nrm.tolist(), "offset_m": float(np.median(hgt)), "normal_source": "robot base z axis" if bp.exists() else "world +y",
                     "tilt_vs_world_up_deg": float(np.degrees(np.arccos(nrm[1]))),
                     "free_fit_tilt_deg": float(np.degrees(np.arccos(free[1]))), "contact_points_extent_m": np.ptp(P[:, [0, 2]], axis=0).tolist(),
                     "residual_rms_mm": float(1e3 * np.sqrt(np.mean(res ** 2))), "residual_max_mm": float(1e3 * np.abs(res).max()), "points": int(len(P)),
                     "y_median_m": float(np.median(P[:, 1]))},
           "grasp_point_cad_m": np.median(gp, 0).tolist(), "grasp_point_mad_mm": (1e3 * 1.4826 * np.median(np.abs(gp - np.median(gp, 0)), 0)).tolist(),
           "jaw_offset_mm": float(np.median(jaw) - 1e3 * edge), "flip": False}
    (S.SCENE_DIR / "calibration.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
