"""Single source of constants for the Magic Leap 2 (ML2) HumanEgo recordings.

A trial is a folder of .npy arrays written by the ML2 recorder (see ml2/dataset.py for the
exact layout). Everything that interprets those arrays — the gripper tracker, the SLAM /
reconstruction, the web exporter, the experiment harness — reads its conventions from here.
Derivations and validation of every convention: docs/ml2_dataset.tex.
"""
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------- paths
ML2_DIR = Path(__file__).resolve().parent
REPO_DIR = ML2_DIR.parent
RAW_DIR = REPO_DIR / "data" / "raw"            # data/raw/<trial>/*.npy (git-ignored)
PROCESSED_DIR = REPO_DIR / "data" / "processed"  # tracker / reconstruction outputs
SITE_DIR = REPO_DIR / "data" / "site"            # built web viewer (python -m data_curation.export_web)
VIEWER_SRC_DIR = ML2_DIR / "viewer"                      # viewer html/js/css sources
FIGURE_DIR = REPO_DIR / "docs" / "figures"
STUB_DIR = ML2_DIR / "ml2ss_stub"                        # offline stand-in for the ml2ss package

# ----------------------------------------------------------------------------- sensors
# ML2 depth camera (short-range profile), 544 x 480, same pixel grid for depth and active
# brightness (AB). Pinhole intrinsics as used by the tracker; the lens is treated as
# distortion-free (see Limitations in the doc).
DEPTH_SIZE = (544, 480)                                   # (width, height)
DEPTH_FX = DEPTH_FY = 366.1335
DEPTH_CX, DEPTH_CY = 265.6063, 237.7474
K_DEPTH = np.array([[DEPTH_FX, 0.0, DEPTH_CX], [0.0, DEPTH_FY, DEPTH_CY], [0.0, 0.0, 1.0]])

# depth_frames hold the RANGE along the pixel ray in metres (not z-depth); 0 = invalid.
# Validated by table-plane fitting (docs E2): range->z makes the table normal parallel to
# world +y, z-interpretation tilts it by ~9 deg.
DEPTH_IS_RANGE = True
DEPTH_MIN_M = 0.10
DEPTH_MAX_M = 0.899                                       # short-range profile saturates at 0.9 m

# Active brightness saturates at this value in the recordings; retro-reflective markers
# are the only saturated pixels.
AB_SATURATION = 2000.0
# White point of the reconstructed ml2ss_3dcv.rm_ab_normalize (uint8 = AB / white * 255).
# With the tracker's BLOB_THRESHOLD = 24 this thresholds AB at 24/255*17000 = 1600 counts.
# Any w in [8000, 20000] tracks all frames (docs E3); w > 20400 maps saturated markers (2000) to 24,
# which fails the tracker's strict "> 24" threshold. 17000 keeps a margin to that cliff.
AB_WHITE_POINT = 17000.0

def _depth_distortion():
    """Radial (k1, k2, k3) of the depth lens, self-calibrated by python -m data_curation.calibrate_depth (docs Sec. 3.3)."""
    import json
    p = ML2_DIR / "depth_distortion.json"
    return tuple(json.loads(p.read_text())["k"]) if p.exists() else (-0.1575, -0.0247, 0.0621)


DEPTH_DISTORTION = _depth_distortion()   # used only by reconstruction versions that enable it (v6)

RGB_SIZE = (1280, 720)                                    # (width, height), stored RGB order


def _rgb_intrinsics():
    """RGB intrinsics are not recorded; estimated by python -m data_curation.calibrate_rgb (docs E4)."""
    import json
    p = ML2_DIR / "rgb_intrinsics.json"
    k = json.loads(p.read_text()) if p.exists() else {"fx": 1038.5, "fy": 1038.5, "cx": 634.0, "cy": 364.5}
    return np.array([[k["fx"], 0.0, k["cx"]], [0.0, k["fy"], k["cy"]], [0.0, 0.0, 1.0]])


K_RGB = _rgb_intrinsics()

# ----------------------------------------------------------------------------- frames
# depth_poses / rgb_poses: (4, 4, N), column layout, camera-to-world (T_world_cam).
# Camera axes in the pose: OpenGL-style (x right, y up, z backward). Pixel / OpenCV
# camera axes (x right, y down, z forward) map to it with CV_TO_GL.
# World: ML2 head-tracking frame, right-handed, metres, +y up (gravity along -y).
CV_TO_GL = np.diag([1.0, -1.0, -1.0])
WORLD_UP = np.array([0.0, 1.0, 0.0])

# ----------------------------------------------------------------------------- tracker
# The tracker reports the finger as a slide x_offset (m) along the base marker-model x axis
# relative to the CAD finger position; the opposing finger is mirrored (-x_offset). The jaw
# gap therefore changes by 2 * delta(x_offset); its absolute value needs the CAD zero gap.
TRACKER_MODULE = "data_curation.tracking.solvepnp_tracking_pseudo_gripper_v4"
