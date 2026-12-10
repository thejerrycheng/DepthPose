import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import cv2
import numpy as np
import itertools

try:
    import ml2ss.ml2ss as ml2ss
    import ml2ss.ml2ss_lnm as ml2ss_lnm
    import ml2ss.ml2ss_3dcv as ml2ss_3dcv
except ImportError:
    import franka_env.spacemouse.ml2ss.ml2ss as ml2ss
    import franka_env.spacemouse.ml2ss.ml2ss_lnm as ml2ss_lnm
    import franka_env.spacemouse.ml2ss.ml2ss_3dcv as ml2ss_3dcv

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:
    linear_sum_assignment = None

ML2_IP = "192.168.42.129"  # <-- change this to your Magic Leap 2's IP
ML2_PORT = 50000      # <-- must match the port in your C++ server
UMQ_PORT = 50_002

COMMAND_PRINT_TRANSFORM = 0x00000000
COMMAND_UPDATE_GRIPPER_TRANSFORMS = 0x00000003
COMMAND_UPDATE_ALL_GRIPPER_TRANSFORMS = 0x00000004

# python .\solvepnp_tracking_pseudo_gripper_v3.py --send-both-transforms
# python .\solvepnp_tracking_pseudo_gripper_v3.py --send-all-gripper-transforms

class command_buffer(ml2ss.umq_command_buffer):
    def send_transform(self, transform):
        self.add(COMMAND_PRINT_TRANSFORM, transform.tobytes())

    def send_transform_pair(self, base_transform, finger_transform):
        transforms = np.concatenate((
            base_transform.flatten(),
            finger_transform.flatten(),
        )).astype(np.float32)
        self.add(COMMAND_UPDATE_GRIPPER_TRANSFORMS, transforms.tobytes())

    def send_transform_triple(self, base_transform, finger_transform, opposing_finger_transform):
        transforms = np.concatenate((
            base_transform.flatten(),
            finger_transform.flatten(),
            opposing_finger_transform.flatten(),
        )).astype(np.float32)
        self.add(COMMAND_UPDATE_ALL_GRIPPER_TRANSFORMS, transforms.tobytes())

POSE_DTYPE = np.float64
POSE_SIZE_BYTES = 7 * 8


def distance_matrix(A, B):
    """
    A: (N,2)
    B: (M,2)
    returns: (N,M) Euclidean distances
    """
    A = A[:, None, :]      # (N,1,2)
    B = B[None, :, :]      # (1,M,2)
    return np.linalg.norm(A - B, axis=2)


def apply_pose(points, rotation, translation):
    return (rotation @ points.T).T + translation.reshape(1, 3)


def rotation_matrix_x(angle_radians):
    c = np.cos(angle_radians)
    s = np.sin(angle_radians)
    return np.array([
        [1.0, 0.0, 0.0],
        [0.0, c, -s],
        [0.0, s, c],
    ], dtype=np.float64)


def rotation_matrix_y(angle_radians):
    c = np.cos(angle_radians)
    s = np.sin(angle_radians)
    return np.array([
        [c, 0.0, s],
        [0.0, 1.0, 0.0],
        [-s, 0.0, c],
    ], dtype=np.float64)


def rotation_matrix_z(angle_radians):
    c = np.cos(angle_radians)
    s = np.sin(angle_radians)
    return np.array([
        [c, -s, 0.0],
        [s, c, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def unity_euler_zxy_rotation(euler_degrees):
    x, y, z = np.deg2rad(np.asarray(euler_degrees, dtype=np.float64))
    return rotation_matrix_y(y) @ rotation_matrix_x(x) @ rotation_matrix_z(z)

def rotation_matrix_to_quaternion(R):
    q = np.empty(4)

    trace = np.trace(R)

    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        q[3] = 0.25 / s
        q[0] = (R[2,1] - R[1,2]) * s
        q[1] = (R[0,2] - R[2,0]) * s
        q[2] = (R[1,0] - R[0,1]) * s
    else:
        i = np.argmax(np.diag(R))
        if i == 0:
            s = 2.0 * np.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2])
            q[3] = (R[2,1] - R[1,2]) / s
            q[0] = 0.25 * s
            q[1] = (R[0,1] + R[1,0]) / s
            q[2] = (R[0,2] + R[2,0]) / s
        elif i == 1:
            s = 2.0 * np.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2])
            q[3] = (R[0,2] - R[2,0]) / s
            q[0] = (R[0,1] + R[1,0]) / s
            q[1] = 0.25 * s
            q[2] = (R[1,2] + R[2,1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1])
            q[3] = (R[1,0] - R[0,1]) / s
            q[0] = (R[0,2] + R[2,0]) / s
            q[1] = (R[1,2] + R[2,1]) / s
            q[2] = 0.25 * s

    return q

# Settings --------------------------------------------------------------------

# Operating mode
# 0: video
# 1: video + rig pose
# 2: query calibration (single transfer)
mode = ml2ss.StreamMode.MODE_1

profile = ml2ss.DepthProfile.ZDEPTH

USE_DEPTH_CAMERA_POSE = True

# Matches the working hand_tracking_transmission.py path.
DEPTH_TO_POSE_CAMERA_ROTATION = np.diag([1.0, -1.0, -1.0])
DEPTH_TO_POSE_CAMERA_TRANSLATION = np.zeros(3, dtype=np.float64)

POSE_LAYOUT = "column"  # "column", "row", or "auto"
POSE_DIRECTION = "camera_to_world"  # "camera_to_world" or "world_to_camera"

WORLD_TO_UNITY_ROTATION = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, -1.0],
], dtype=np.float64)


def apply_lut(points, lut):
    corrected = []
    h, w, _ = lut.shape

    for x, y in points:
        xi = int(round(x))
        yi = int(round(y))

        if 0 <= xi < w and 0 <= yi < h:
            corrected.append(lut[yi, xi])
        else:
            raise ValueError("Point outside LUT bounds")

    return np.array(corrected, dtype=np.float32)


def is_valid_pose(pose):
    pose = np.asarray(pose)
    return pose.shape == (4, 4) and np.isfinite(pose).all() and abs(pose[3, 3]) > 1e-8


def pose_to_column_transform(pose):
    if not is_valid_pose(pose):
        return None

    pose = np.asarray(pose, dtype=np.float64)

    layout = POSE_LAYOUT
    if layout == "auto":
        row_translation_norm = np.linalg.norm(pose[3, :3])
        column_translation_norm = np.linalg.norm(pose[:3, 3])
        layout = "row" if row_translation_norm >= column_translation_norm else "column"

    if layout == "row":
        transform = pose.T
    elif layout == "column":
        transform = pose
    else:
        raise ValueError(f"Unknown POSE_LAYOUT: {POSE_LAYOUT}")

    if POSE_DIRECTION == "camera_to_world":
        return transform
    if POSE_DIRECTION == "world_to_camera":
        return np.linalg.inv(transform)

    raise ValueError(f"Unknown POSE_DIRECTION: {POSE_DIRECTION}")


def transform_points(points, transform4x4):
    points_h = np.hstack((points, np.ones((points.shape[0], 1), dtype=points.dtype)))
    return (transform4x4 @ points_h.T).T[:, :3]


def depth_points_to_pose_camera_frame(points_depth):
    return (DEPTH_TO_POSE_CAMERA_ROTATION @ points_depth.T).T + DEPTH_TO_POSE_CAMERA_TRANSLATION


def world_points_to_unity_points(points_world):
    return (WORLD_TO_UNITY_ROTATION @ points_world.T).T


def find_detected_pose(reference_points, detected_points):
    assert reference_points.shape == detected_points.shape

    centroid_reference = np.mean(reference_points, axis=0)
    centroid_detected = np.mean(detected_points, axis=0)
    reference_centered = reference_points - centroid_reference
    detected_centered = detected_points - centroid_detected

    H = reference_centered.T @ detected_centered
    U, _, Vt = np.linalg.svd(H)
    rotation = Vt.T @ U.T

    if np.linalg.det(rotation) < 0:
        Vt[-1, :] *= -1
        rotation = Vt.T @ U.T

    translation = centroid_detected - rotation @ centroid_reference
    return rotation, translation


# Canonical 3D blob positions before any Unity-side rigid transform.
canonical_object_points_3d = np.array([
    [-0.045,  0.0051,  0.0274],
    [ 0.035,  0.0051,  0.0274],
    [-0.015,  0.0351,  0.0274],
    [-0.055,  0.0551,  0.0274],
    [ 0.050,  0.0551,  0.0274],
], dtype=np.float64)

canonical_finger_points_3d = np.array([
    [0.064561, 0.122039, 0.005206],
    [0.076385, 0.086808, 0.005218],
], dtype=np.float64)

# Enter the Unity Transforms applied to the marker positions here.
# These values map canonical marker coordinates to Unity-adjusted marker coordinates.
UNITY_BASE_MARKER_POSITION = np.array([-0.1314, 1.1196, -0.007], dtype=np.float64)
UNITY_BASE_MARKER_EULER_DEGREES = np.array([2.995, -90, -180.0], dtype=np.float64)

UNITY_FINGER_MARKER_POSITION = np.array([-0.1314, 1.1196, 0.0361], dtype=np.float64)
UNITY_FINGER_MARKER_EULER_DEGREES = np.array([2.995, -90, -180.0], dtype=np.float64)

UNITY_OPPOSING_FINGER_POSITION = np.array([-0.1314, 1.1196, -0.0469], dtype=np.float64)
UNITY_OPPOSING_FINGER_EULER_DEGREES = np.array([2.995, -90, -180.0], dtype=np.float64)
OPPOSING_FINGER_X_OFFSET_SIGN = -1.0


def unity_transform_rotation(euler_degrees):
    return unity_euler_zxy_rotation(euler_degrees)


def apply_unity_transform(points, position, euler_degrees):
    return apply_pose(
        np.asarray(points, dtype=np.float64),
        unity_transform_rotation(euler_degrees),
        np.asarray(position, dtype=np.float64),
    )


def base_marker_model_vector(vector):
    return (
        unity_transform_rotation(UNITY_BASE_MARKER_EULER_DEGREES)
        @ np.asarray(vector, dtype=np.float64)
    )


def unity_transform_matrix(position, euler_degrees):
    transform = np.identity(4, dtype=np.float64)
    transform[:3, :3] = unity_transform_rotation(euler_degrees)
    transform[:3, 3] = np.asarray(position, dtype=np.float64)
    return transform


object_points_3d = apply_unity_transform(
    canonical_object_points_3d,
    UNITY_BASE_MARKER_POSITION,
    UNITY_BASE_MARKER_EULER_DEGREES,
)
finger_points_3d = apply_unity_transform(
    canonical_finger_points_3d,
    UNITY_FINGER_MARKER_POSITION,
    UNITY_FINGER_MARKER_EULER_DEGREES,
)
# -----------------------------
# CAMERA PARAMETERS (YOUR VALUES)
# -----------------------------

fx = 366.1335
fy = 366.1335
cx = 265.6063
cy = 237.7474

camera_matrix = np.array([
    [fx, 0.0, cx],
    [0.0, fy, cy],
    [0.0, 0.0, 1.0]
], dtype=np.float32)

# Assuming no lens distortion
dist_coeffs = np.zeros((4, 1), dtype=np.float32)

BASE_MARKER_COUNT = len(object_points_3d)
MIN_TRACKED_BASE_MARKERS = 4

BLOB_THRESHOLD = 24
MIN_BLOB_MOMENT_AREA = 10
MAX_CIRCULARITY_ERROR = 0.4

BASE_TRACK_GATE_PX = 30.0
BASE_REPROJECT_MEAN_LOCK_PX = 4.0
BASE_REPROJECT_MAX_LOCK_PX = 10.0

FINGER_X_OFFSET_MIN = -0.20
FINGER_X_OFFSET_MAX = 0.20
FINGER_TRACK_HALF_WINDOW = 0.025
FINGER_SEARCH_STEPS = 161
FINGER_REPROJECT_MEAN_LOCK_PX = 6.0
FINGER_REPROJECT_MAX_LOCK_PX = 12.0
FINGER_REFLECT_ACROSS_BASE_PLANE = True

@dataclass
class BasePoseEstimate:
    rvec: np.ndarray
    tvec: np.ndarray
    object_indices: tuple
    detection_indices: tuple
    reproj_points: np.ndarray
    mean_error_px: float
    max_error_px: float
    mode: str


@dataclass
class FingerPoseEstimate:
    rvec: np.ndarray
    tvec: np.ndarray
    x_offset: float
    detection_indices: tuple
    reproj_points: np.ndarray
    mean_error_px: float
    max_error_px: float


@dataclass
class TrackerState:
    prev_rvec: Optional[np.ndarray] = None
    prev_tvec: Optional[np.ndarray] = None
    prev_finger_x_offset: Optional[float] = None


@dataclass
class FrameTrackingResult:
    detected_points: np.ndarray
    binary: np.ndarray
    base: Optional[BasePoseEstimate] = None
    finger: Optional[FingerPoseEstimate] = None
    T_base: Optional[np.ndarray] = None
    T_finger: Optional[np.ndarray] = None
    T_opposing_finger: Optional[np.ndarray] = None


def is_base_estimate_acceptable(estimate):
    return (
        estimate is not None
        and estimate.mean_error_px <= BASE_REPROJECT_MEAN_LOCK_PX
        and estimate.max_error_px <= BASE_REPROJECT_MAX_LOCK_PX
    )


def is_finger_estimate_acceptable(estimate):
    return (
        estimate is not None
        and estimate.mean_error_px <= FINGER_REPROJECT_MEAN_LOCK_PX
        and estimate.max_error_px <= FINGER_REPROJECT_MAX_LOCK_PX
    )


def project_image_points(points_3d, rvec, tvec):
    projected, _ = cv2.projectPoints(
        points_3d.astype(np.float32),
        rvec,
        tvec,
        camera_matrix,
        dist_coeffs,
    )
    return projected.reshape(-1, 2)


def reprojection_error(points_3d, image_points, rvec, tvec):
    reproj_points = project_image_points(points_3d, rvec, tvec)
    errors = np.linalg.norm(image_points - reproj_points, axis=1)
    return float(np.mean(errors)), float(np.max(errors)), reproj_points


def solve_pnp_pose(points_3d, image_points, prev_rvec=None, prev_tvec=None):
    points_3d = points_3d.astype(np.float32)
    image_points = image_points.astype(np.float32)

    if prev_rvec is not None and prev_tvec is not None:
        success, rvec, tvec = cv2.solvePnP(
            points_3d,
            image_points,
            camera_matrix,
            dist_coeffs,
            prev_rvec.copy(),
            prev_tvec.copy(),
            True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if success:
            return rvec, tvec

    success, rvec, tvec = cv2.solvePnP(
        points_3d,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_IPPE,
    )
    if not success:
        return None

    return rvec, tvec


def detect_marker_centers(ab):
    img = ml2ss_3dcv.rm_ab_normalize(ab)

    _, binary = cv2.threshold(img, BLOB_THRESHOLD, 100000, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    confirmed_image_points_2d = []

    for cnt in contours:
        M = cv2.moments(cnt)
        if M["m00"] <= MIN_BLOB_MOMENT_AREA:
            continue

        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue

        circularity = (4 * np.pi * area) / (perimeter**2)
        if np.abs(circularity - 1) > MAX_CIRCULARITY_ERROR:
            continue

        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
        confirmed_image_points_2d.append([cx, cy])

    return np.array(confirmed_image_points_2d, dtype=np.float32), binary


def acquire_base_pose(detected_points):
    if len(detected_points) < BASE_MARKER_COUNT:
        return None

    best_estimate = None
    best_score = np.inf

    for detection_subset in itertools.combinations(range(len(detected_points)), BASE_MARKER_COUNT):
        for detection_order in itertools.permutations(detection_subset):
            image_points = detected_points[list(detection_order)]
            solution = solve_pnp_pose(object_points_3d, image_points)
            if solution is None:
                continue

            rvec, tvec = solution
            mean_error, max_error, reproj_points = reprojection_error(
                object_points_3d,
                image_points,
                rvec,
                tvec,
            )
            score = mean_error + (0.15 * max_error)

            if score < best_score:
                best_score = score
                best_estimate = BasePoseEstimate(
                    rvec=rvec.copy(),
                    tvec=tvec.copy(),
                    object_indices=tuple(range(BASE_MARKER_COUNT)),
                    detection_indices=tuple(detection_order),
                    reproj_points=reproj_points.copy(),
                    mean_error_px=mean_error,
                    max_error_px=max_error,
                    mode="acquire",
                )

    return best_estimate


def base_candidate_detection_indices(detected_points, predicted_points):
    if len(detected_points) == 0:
        return tuple()

    D = distance_matrix(detected_points, predicted_points)
    candidate_indices = np.flatnonzero(np.min(D, axis=1) <= BASE_TRACK_GATE_PX)
    if len(candidate_indices) >= MIN_TRACKED_BASE_MARKERS:
        return tuple(candidate_indices.tolist())

    return tuple(range(len(detected_points)))


def min_cost_assignment(cost_matrix):
    if linear_sum_assignment is not None:
        row_indices, col_indices = linear_sum_assignment(cost_matrix)
        return row_indices, col_indices

    row_count, col_count = cost_matrix.shape
    best_cols = None
    best_cost = np.inf

    for cols in itertools.permutations(range(col_count), row_count):
        cost = float(np.sum(cost_matrix[np.arange(row_count), cols]))
        if cost < best_cost:
            best_cost = cost
            best_cols = cols

    if best_cols is None:
        return np.array([], dtype=np.int32), np.array([], dtype=np.int32)

    return np.arange(row_count, dtype=np.int32), np.array(best_cols, dtype=np.int32)


def hungarian_base_candidate(
    detected_points,
    predicted_points,
    candidate_detection_indices,
    object_indices,
    prev_rvec,
    prev_tvec,
):
    if len(candidate_detection_indices) < len(object_indices):
        return None

    predicted_subset = predicted_points[list(object_indices)]
    candidate_points = detected_points[list(candidate_detection_indices)]
    costs = distance_matrix(predicted_subset, candidate_points)
    row_indices, col_indices = min_cost_assignment(costs)

    if len(row_indices) != len(object_indices):
        return None

    ordered_cols = col_indices[np.argsort(row_indices)]
    detection_indices = tuple(
        candidate_detection_indices[int(col)]
        for col in ordered_cols
    )
    image_points = detected_points[list(detection_indices)]
    predicted_errors = np.linalg.norm(image_points - predicted_subset, axis=1)
    if float(np.max(predicted_errors)) > BASE_TRACK_GATE_PX:
        return None

    tracked_object_points = object_points_3d[list(object_indices)]
    solution = solve_pnp_pose(
        tracked_object_points,
        image_points,
        prev_rvec=prev_rvec,
        prev_tvec=prev_tvec,
    )
    if solution is None:
        return None

    rvec, tvec = solution
    mean_error, max_error, _ = reprojection_error(
        tracked_object_points,
        image_points,
        rvec,
        tvec,
    )
    pose_jump = np.linalg.norm(tvec.reshape(3) - prev_tvec.reshape(3))
    score = (
        mean_error
        + (0.15 * max_error)
        + (0.02 * float(np.mean(predicted_errors)))
        + (5.0 * pose_jump)
    )

    return score, BasePoseEstimate(
        rvec=rvec.copy(),
        tvec=tvec.copy(),
        object_indices=tuple(object_indices),
        detection_indices=detection_indices,
        reproj_points=project_image_points(object_points_3d, rvec, tvec),
        mean_error_px=mean_error,
        max_error_px=max_error,
        mode=f"hungarian-{len(object_indices)}",
    )


def track_base_pose(detected_points, prev_rvec, prev_tvec):
    if len(detected_points) < MIN_TRACKED_BASE_MARKERS:
        return None

    predicted_points = project_image_points(object_points_3d, prev_rvec, prev_tvec)
    candidate_detection_indices = base_candidate_detection_indices(
        detected_points,
        predicted_points,
    )

    for marker_count in range(BASE_MARKER_COUNT, MIN_TRACKED_BASE_MARKERS - 1, -1):
        if len(candidate_detection_indices) < marker_count:
            continue

        best_estimate = None
        best_score = np.inf

        for object_indices in itertools.combinations(range(BASE_MARKER_COUNT), marker_count):
            object_indices = tuple(object_indices)
            candidate = hungarian_base_candidate(
                detected_points,
                predicted_points,
                candidate_detection_indices,
                object_indices,
                prev_rvec,
                prev_tvec,
            )
            if candidate is None:
                continue

            score, estimate = candidate
            if score < best_score:
                best_score = score
                best_estimate = estimate

        if is_base_estimate_acceptable(best_estimate):
            return best_estimate

    return None


def _build_finger_points_for_pnp_projection():
    points = finger_points_3d.astype(np.float32).copy()
    if FINGER_REFLECT_ACROSS_BASE_PLANE:
        base_plane_point = np.mean(object_points_3d, axis=0)
        _, _, vh = np.linalg.svd(object_points_3d - base_plane_point)
        base_plane_normal = vh[-1]
        signed_distances = (points - base_plane_point) @ base_plane_normal
        points = points - (2.0 * signed_distances[:, None] * base_plane_normal)
    return points


_FINGER_POINTS_FOR_PNP_PROJECTION = _build_finger_points_for_pnp_projection()


def finger_points_for_pnp_projection():
    return _FINGER_POINTS_FOR_PNP_PROJECTION.copy()


def finger_offset_vector(x_offset):
    return base_marker_model_vector([x_offset, 0.0, 0.0])


def finger_points_with_offset(x_offset):
    shifted_points = finger_points_for_pnp_projection()
    shifted_points += finger_offset_vector(x_offset)
    return shifted_points


def score_finger_offset(image_points, base_rvec, base_tvec, x_offset):
    shifted_points = finger_points_with_offset(x_offset)
    reproj_points = project_image_points(shifted_points, base_rvec, base_tvec)
    errors = np.linalg.norm(image_points - reproj_points, axis=1)
    return float(np.mean(errors)), float(np.max(errors)), reproj_points


def score_finger_offsets(image_points, base_rvec, base_tvec, x_offsets):
    """Score a set of finger offsets with one batched OpenCV projection."""
    x_offsets = np.asarray(x_offsets, dtype=np.float64).reshape(-1)
    offset_direction = finger_offset_vector(1.0)
    shifted_points = (
        _FINGER_POINTS_FOR_PNP_PROJECTION.astype(np.float64)[None, :, :]
        + x_offsets[:, None, None] * offset_direction[None, None, :]
    ).astype(np.float32)
    reproj_points = project_image_points(
        shifted_points.reshape(-1, 3),
        base_rvec,
        base_tvec,
    ).reshape(len(x_offsets), len(finger_points_3d), 2)
    errors = np.linalg.norm(image_points[None, :, :] - reproj_points, axis=2)
    return np.mean(errors, axis=1), np.max(errors, axis=1), reproj_points


def search_finger_offset(image_points, base_rvec, base_tvec, low, high, prev_x_offset):
    coarse_offsets = np.linspace(low, high, FINGER_SEARCH_STEPS)
    mean_errors, max_errors, reproj_points = score_finger_offsets(
        image_points,
        base_rvec,
        base_tvec,
        coarse_offsets,
    )
    scores = mean_errors + (0.20 * max_errors)
    if prev_x_offset is not None:
        scores += 10.0 * np.abs(coarse_offsets - prev_x_offset)
    finite_scores = np.isfinite(scores)
    if not np.any(finite_scores):
        return None
    scores = np.where(finite_scores, scores, np.inf)

    best_index = int(np.argmin(scores))
    best_score = float(scores[best_index])
    best_dx = float(coarse_offsets[best_index])
    best_mean_error = float(mean_errors[best_index])
    best_max_error = float(max_errors[best_index])
    best_reproj_points = reproj_points[best_index].copy()

    step = (high - low) / max(FINGER_SEARCH_STEPS - 1, 1)
    refine_low = max(low, best_dx - (2.0 * step))
    refine_high = min(high, best_dx + (2.0 * step))

    refine_offsets = np.linspace(refine_low, refine_high, 41)
    mean_errors, max_errors, reproj_points = score_finger_offsets(
        image_points,
        base_rvec,
        base_tvec,
        refine_offsets,
    )
    scores = mean_errors + (0.20 * max_errors)
    if prev_x_offset is not None:
        scores += 10.0 * np.abs(refine_offsets - prev_x_offset)
    scores = np.where(np.isfinite(scores), scores, np.inf)

    refine_index = int(np.argmin(scores))
    if float(scores[refine_index]) < best_score:
        best_dx = float(refine_offsets[refine_index])
        best_mean_error = float(mean_errors[refine_index])
        best_max_error = float(max_errors[refine_index])
        best_reproj_points = reproj_points[refine_index].copy()

    return best_dx, best_mean_error, best_max_error, best_reproj_points


def estimate_finger_pose(detected_points, base_detection_indices, base_rvec, base_tvec, prev_x_offset):
    remaining_indices = [
        i for i in range(len(detected_points))
        if i not in set(base_detection_indices)
    ]
    if len(remaining_indices) < len(finger_points_3d):
        return None

    if prev_x_offset is None:
        low = FINGER_X_OFFSET_MIN
        high = FINGER_X_OFFSET_MAX
    else:
        low = max(FINGER_X_OFFSET_MIN, prev_x_offset - FINGER_TRACK_HALF_WINDOW)
        high = min(FINGER_X_OFFSET_MAX, prev_x_offset + FINGER_TRACK_HALF_WINDOW)

    best_estimate = None
    best_score = np.inf

    for detection_order in itertools.permutations(remaining_indices, len(finger_points_3d)):
        image_points = detected_points[list(detection_order)]
        search_result = search_finger_offset(
            image_points,
            base_rvec,
            base_tvec,
            low,
            high,
            prev_x_offset,
        )
        if search_result is None:
            continue

        x_offset, mean_error, max_error, reproj_points = search_result
        score = mean_error + (0.20 * max_error)
        if prev_x_offset is not None:
            score += 10.0 * abs(x_offset - prev_x_offset)

        if score < best_score:
            R_base, _ = cv2.Rodrigues(base_rvec)
            finger_tvec = base_tvec.reshape(3) + (R_base @ finger_offset_vector(x_offset))
            best_score = score
            best_estimate = FingerPoseEstimate(
                rvec=base_rvec.copy(),
                tvec=finger_tvec.reshape(3, 1),
                x_offset=x_offset,
                detection_indices=tuple(detection_order),
                reproj_points=reproj_points.copy(),
                mean_error_px=mean_error,
                max_error_px=max_error,
            )

    return best_estimate


def marker_pose_to_output_pose(reference_points, rvec, tvec, magic_leap_pose):
    R_depth_object, _ = cv2.Rodrigues(rvec)
    detected_points = apply_pose(
        reference_points.astype(np.float64),
        R_depth_object,
        tvec.reshape(3),
    )

    if USE_DEPTH_CAMERA_POSE:
        T_world_depth = pose_to_column_transform(magic_leap_pose)
        if T_world_depth is None:
            return None

        detected_points_world = transform_points(
            depth_points_to_pose_camera_frame(detected_points),
            T_world_depth,
        )
        detected_points = world_points_to_unity_points(detected_points_world)

    return find_detected_pose(
        reference_points.astype(np.float64),
        detected_points,
    )


def finger_transform_from_base_transform(base_transform, x_offset):
    transform = base_transform.copy()
    transform[:3, 3] = (
        base_transform[:3, 3]
        + base_transform[:3, :3] @ finger_offset_vector(x_offset)
    )
    return transform


def opposing_finger_transform_from_base_transform(base_transform, tracked_finger_x_offset):
    transform = base_transform.copy()
    transform[:3, 3] = (
        base_transform[:3, 3]
        + base_transform[:3, :3] @ finger_offset_vector(
            OPPOSING_FINGER_X_OFFSET_SIGN * tracked_finger_x_offset
        )
    )
    return transform


def make_transform(rotation, translation):
    transform = np.identity(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def process_frame(ab, magic_leap_pose, state, track_finger=True):
    detected_points, binary = detect_marker_centers(ab)
    result = FrameTrackingResult(detected_points=detected_points, binary=binary)

    base_estimate = None
    if state.prev_rvec is not None and state.prev_tvec is not None:
        base_estimate = track_base_pose(
            detected_points,
            state.prev_rvec,
            state.prev_tvec,
        )

    if base_estimate is None and len(detected_points) >= BASE_MARKER_COUNT:
        base_estimate = acquire_base_pose(detected_points)

    if not is_base_estimate_acceptable(base_estimate):
        return result

    state.prev_rvec = base_estimate.rvec.copy()
    state.prev_tvec = base_estimate.tvec.copy()
    result.base = base_estimate

    output_pose = marker_pose_to_output_pose(
        object_points_3d,
        base_estimate.rvec,
        base_estimate.tvec,
        magic_leap_pose,
    )
    if output_pose is None:
        return result

    R_base_output, t_base_output = output_pose
    result.T_base = make_transform(R_base_output, t_base_output)

    if not track_finger:
        state.prev_finger_x_offset = None
        return result

    finger_estimate = estimate_finger_pose(
        detected_points,
        base_estimate.detection_indices,
        base_estimate.rvec,
        base_estimate.tvec,
        state.prev_finger_x_offset,
    )
    if is_finger_estimate_acceptable(finger_estimate):
        state.prev_finger_x_offset = finger_estimate.x_offset
        result.finger = finger_estimate
        result.T_finger = finger_transform_from_base_transform(
            result.T_base,
            finger_estimate.x_offset,
        )
        result.T_opposing_finger = opposing_finger_transform_from_base_transform(
            result.T_base,
            finger_estimate.x_offset,
        )
    else:
        state.prev_finger_x_offset = None

    return result


def draw_tracking_result(result):
    vis = cv2.cvtColor(result.binary, cv2.COLOR_GRAY2BGR)

    for pt in result.detected_points:
        cv2.circle(vis, tuple(pt.astype(int)), 3, (160, 160, 160), 1)

    if result.base is not None:
        for detection_index in result.base.detection_indices:
            pt = result.detected_points[detection_index]
            cv2.circle(vis, tuple(pt.astype(int)), 6, (0, 255, 0), 1)
        for pt in result.base.reproj_points:
            cv2.circle(vis, tuple(pt.astype(int)), 4, (0, 0, 255), -1)

    if result.finger is not None:
        for detection_index in result.finger.detection_indices:
            pt = result.detected_points[detection_index]
            cv2.circle(vis, tuple(pt.astype(int)), 7, (255, 255, 0), 1)
        for pt in result.finger.reproj_points:
            cv2.circle(vis, tuple(pt.astype(int)), 4, (255, 0, 255), -1)

    return vis


def run_live(
    display=True,
    track_finger=True,
    send_both_transforms=False,
    send_all_gripper_transforms=False,
):

    prev_rvec = None
    prev_tvec = None

    print(f"Connecting to Magic Leap 2 at {ML2_IP}:{ML2_PORT} ...")

    client = ml2ss_lnm.ml_rx_rm_depth_sr(ML2_IP, ML2_PORT, mode=mode, profile=profile)
    client.open()
    client_umq = ml2ss_lnm.ipc_umq(ML2_IP, UMQ_PORT)
    client_umq.open()
    state = TrackerState(prev_rvec=prev_rvec, prev_tvec=prev_tvec)

    while True:
        data = client.get_next_packet()

        ab = data.payload.ab
        magic_leap_pose = data.pose

        result = process_frame(ab, magic_leap_pose, state, track_finger=track_finger)
        if result.T_base is None:
            continue

        finger_msg = "finger=disabled" if not track_finger else "finger=not visible"
        if result.T_finger is not None and result.finger is not None:
            finger_msg = (
                f"finger center={np.round(result.T_finger[:3, 3], 4)} "
                f"x_offset={result.finger.x_offset:.5f} "
                f"err={result.finger.mean_error_px:.2f}px"
            )

        if send_all_gripper_transforms:
            needs_finger_payload = (
                result.T_finger is None
                or result.T_opposing_finger is None
            )
        else:
            needs_finger_payload = send_both_transforms and result.T_finger is None

        if needs_finger_payload:
            print(
                f"base center={np.round(result.T_base[:3, 3], 4)} "
                f"err={result.base.mean_error_px:.2f}px "
                f"markers={len(result.base.object_indices)} "
                f"{finger_msg} payload=not sent"
            )
            if display:
                cv2.imshow("Reprojection Check", draw_tracking_result(result))
                cv2.waitKey(10)
            continue

        buffer = command_buffer()
        if send_all_gripper_transforms:
            buffer.send_transform_triple(
                result.T_base,
                result.T_finger,
                result.T_opposing_finger,
            )
            payload_msg = "payload=base+finger+opposing_finger"
        elif send_both_transforms:
            buffer.send_transform_pair(result.T_base, result.T_finger)
            payload_msg = "payload=base+finger"
        else:
            buffer.send_transform(result.T_base.flatten().astype(np.float32))
            payload_msg = "payload=base"

        client_umq.push(buffer)
        # response = client_umq.pull(buffer)
        # print(
        #     f"base center={np.round(result.T_base[:3, 3], 4)} "
        #     f"err={result.base.mean_error_px:.2f}px "
        #     f"markers={len(result.base.object_indices)} "
        #     f"{finger_msg} {payload_msg} response={response}"
        # )

        if display:
            cv2.imshow("Reprojection Check", draw_tracking_result(result))
            cv2.waitKey(10)


def load_demo_frame(frames, index):
    if frames.ndim == 3 and frames.shape[2] > index:
        return np.asarray(frames[:, :, index])
    if frames.ndim == 3 and frames.shape[0] > index:
        return np.asarray(frames[index])
    raise ValueError(f"Unsupported depth frame array shape: {frames.shape}")


def load_demo_pose(poses, index):
    if poses.ndim == 3 and poses.shape[2] > index:
        return np.asarray(poses[:, :, index])
    if poses.ndim == 3 and poses.shape[0] > index:
        return np.asarray(poses[index])
    raise ValueError(f"Unsupported pose array shape: {poses.shape}")


def demo_frame_count(frames, poses):
    frame_count = frames.shape[2] if frames.ndim == 3 and frames.shape[2] <= 10000 else frames.shape[0]
    pose_count = poses.shape[2] if poses.ndim == 3 and poses.shape[2] <= 10000 else poses.shape[0]
    return min(frame_count, pose_count)


def ab_frame_count(frames):
    return frames.shape[2] if frames.ndim == 3 and frames.shape[2] <= 10000 else frames.shape[0]


def process_reprojection_frame(ab, state, track_finger=True):
    detected_points, binary = detect_marker_centers(ab)
    result = FrameTrackingResult(detected_points=detected_points, binary=binary)

    base_estimate = None
    if state.prev_rvec is not None and state.prev_tvec is not None:
        base_estimate = track_base_pose(
            detected_points,
            state.prev_rvec,
            state.prev_tvec,
        )

    if base_estimate is None and len(detected_points) >= BASE_MARKER_COUNT:
        base_estimate = acquire_base_pose(detected_points)

    if not is_base_estimate_acceptable(base_estimate):
        state.prev_finger_x_offset = None
        return result

    state.prev_rvec = base_estimate.rvec.copy()
    state.prev_tvec = base_estimate.tvec.copy()
    result.base = base_estimate

    if not track_finger:
        state.prev_finger_x_offset = None
        return result

    finger_estimate = estimate_finger_pose(
        detected_points,
        base_estimate.detection_indices,
        base_estimate.rvec,
        base_estimate.tvec,
        state.prev_finger_x_offset,
    )
    if is_finger_estimate_acceptable(finger_estimate):
        state.prev_finger_x_offset = finger_estimate.x_offset
        result.finger = finger_estimate
    else:
        state.prev_finger_x_offset = None

    return result


def run_ab_frames(ab_frames_path, max_frames=None, display=False, track_finger=True):
    frames = np.load(ab_frames_path, mmap_mode="r")
    n_frames = ab_frame_count(frames)
    if max_frames is not None:
        n_frames = min(n_frames, max_frames)

    state = TrackerState()
    base_solved = 0
    base_four_marker_updates = 0
    finger_candidate_frames = 0
    finger_solved = 0
    base_errors = []
    base_max_errors = []
    finger_errors = []
    finger_max_errors = []
    finger_offsets = []
    detected_counts = {}

    for frame_index in range(n_frames):
        ab = load_demo_frame(frames, frame_index)
        result = process_reprojection_frame(ab, state, track_finger=track_finger)

        detected_counts[len(result.detected_points)] = detected_counts.get(
            len(result.detected_points),
            0,
        ) + 1

        if result.base is not None:
            base_solved += 1
            base_errors.append(result.base.mean_error_px)
            base_max_errors.append(result.base.max_error_px)
            if len(result.base.object_indices) == MIN_TRACKED_BASE_MARKERS:
                base_four_marker_updates += 1

        if len(result.detected_points) >= BASE_MARKER_COUNT + len(finger_points_3d):
            finger_candidate_frames += 1

        if result.finger is not None:
            finger_solved += 1
            finger_errors.append(result.finger.mean_error_px)
            finger_max_errors.append(result.finger.max_error_px)
            finger_offsets.append(result.finger.x_offset)

        if display:
            cv2.imshow("Pseudo Gripper AB Frames", draw_tracking_result(result))
            cv2.waitKey(10)

    print(f"processed_frames={n_frames}")
    print(f"detected_blob_counts={dict(sorted(detected_counts.items()))}")
    print(f"base_solved={base_solved}/{n_frames}")
    if base_errors:
        print(
            "base_error_px="
            f"median_mean:{np.median(base_errors):.3f} "
            f"max_mean:{np.max(base_errors):.3f} "
            f"median_max:{np.median(base_max_errors):.3f} "
            f"max_max:{np.max(base_max_errors):.3f}"
        )
    print(f"base_four_marker_updates={base_four_marker_updates}")
    if not track_finger:
        print("finger_tracking=disabled")
    else:
        print(f"finger_candidate_frames={finger_candidate_frames}")
        print(f"finger_solved={finger_solved}/{finger_candidate_frames}")
    if track_finger and finger_errors:
        print(
            "finger_error_px="
            f"median_mean:{np.median(finger_errors):.3f} "
            f"max_mean:{np.max(finger_errors):.3f} "
            f"median_max:{np.median(finger_max_errors):.3f} "
            f"max_max:{np.max(finger_max_errors):.3f}"
        )
        print(
            "finger_x_offset_m="
            f"median:{np.median(finger_offsets):.6f} "
            f"min:{np.min(finger_offsets):.6f} "
            f"max:{np.max(finger_offsets):.6f}"
        )


def run_demo(demo_dir, max_frames=None, display=False, track_finger=True):
    demo_dir = Path(demo_dir)
    frames = np.load(demo_dir / "depth_frames.npy", mmap_mode="r")
    poses = np.load(demo_dir / "depth_poses.npy", mmap_mode="r")
    n_frames = demo_frame_count(frames, poses)
    if max_frames is not None:
        n_frames = min(n_frames, max_frames)

    state = TrackerState()
    base_solved = 0
    base_four_marker_updates = 0
    finger_solved = 0
    base_errors = []
    base_max_errors = []
    finger_errors = []
    finger_max_errors = []
    finger_offsets = []
    detected_counts = {}

    for frame_index in range(n_frames):
        ab = load_demo_frame(frames, frame_index)
        pose = load_demo_pose(poses, frame_index)
        result = process_frame(ab, pose, state, track_finger=track_finger)

        detected_counts[len(result.detected_points)] = detected_counts.get(
            len(result.detected_points),
            0,
        ) + 1

        if result.base is not None:
            base_solved += 1
            base_errors.append(result.base.mean_error_px)
            base_max_errors.append(result.base.max_error_px)
            if len(result.base.object_indices) == MIN_TRACKED_BASE_MARKERS:
                base_four_marker_updates += 1

        if result.finger is not None:
            finger_solved += 1
            finger_errors.append(result.finger.mean_error_px)
            finger_max_errors.append(result.finger.max_error_px)
            finger_offsets.append(result.finger.x_offset)

        if display:
            cv2.imshow("Pseudo Gripper Demo", draw_tracking_result(result))
            cv2.waitKey(10)

    print(f"processed_frames={n_frames}")
    print(f"detected_blob_counts={dict(sorted(detected_counts.items()))}")
    print(f"base_solved={base_solved}/{n_frames}")
    if base_errors:
        print(
            "base_error_px="
            f"median_mean:{np.median(base_errors):.3f} "
            f"max_mean:{np.max(base_errors):.3f} "
            f"median_max:{np.median(base_max_errors):.3f} "
            f"max_max:{np.max(base_max_errors):.3f}"
        )
    print(f"base_four_marker_updates={base_four_marker_updates}")
    if not track_finger:
        print("finger_tracking=disabled")
    else:
        print(f"finger_solved={finger_solved}/{n_frames}")
    if track_finger and finger_errors:
        print(
            "finger_error_px="
            f"median_mean:{np.median(finger_errors):.3f} "
            f"max_mean:{np.max(finger_errors):.3f} "
            f"median_max:{np.median(finger_max_errors):.3f} "
            f"max_max:{np.max(finger_max_errors):.3f}"
        )
        print(
            "finger_x_offset_m="
            f"median:{np.median(finger_offsets):.6f} "
            f"min:{np.min(finger_offsets):.6f} "
            f"max:{np.max(finger_offsets):.6f}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--demo",
        default=None,
        help="Path to a folder containing depth_frames.npy and depth_poses.npy.",
    )
    parser.add_argument(
        "--ab-frames",
        default=None,
        help="Path to an ab_frames.npy reflectivity recording for reprojection validation.",
    )
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument(
        "--base-only",
        action="store_true",
        help="Track and send only the gripper base; skip finger marker tracking.",
    )
    parser.add_argument(
        "--send-both-transforms",
        action="store_true",
        help=(
            "Send one command payload containing the flattened base transform "
            "followed by the flattened finger transform."
        ),
    )
    parser.add_argument(
        "--send-all-gripper-transforms",
        action="store_true",
        help=(
            "Send one command payload containing the flattened base transform, "
            "tracked finger transform, and opposing finger transform."
        ),
    )
    args = parser.parse_args()

    if args.base_only and (args.send_both_transforms or args.send_all_gripper_transforms):
        parser.error("finger transform send options cannot be used with --base-only")

    if args.send_both_transforms and args.send_all_gripper_transforms:
        parser.error(
            "--send-both-transforms and --send-all-gripper-transforms cannot be used together"
        )

    if args.demo is not None and args.ab_frames is not None:
        parser.error("--demo and --ab-frames cannot be used together")

    if args.demo is not None:
        run_demo(
            args.demo,
            max_frames=args.max_frames,
            display=args.display,
            track_finger=not args.base_only,
        )
        return

    if args.ab_frames is not None:
        run_ab_frames(
            args.ab_frames,
            max_frames=args.max_frames,
            display=args.display,
            track_finger=not args.base_only,
        )
        return

    run_live(
        display=not args.no_display,
        track_finger=not args.base_only,
        send_both_transforms=args.send_both_transforms,
        send_all_gripper_transforms=args.send_all_gripper_transforms,
    )


if __name__ == "__main__":
    main()
