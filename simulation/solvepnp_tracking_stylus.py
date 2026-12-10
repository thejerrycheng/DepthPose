import ml2ss.ml2ss as ml2ss
import ml2ss.ml2ss_lnm as ml2ss_lnm
import struct
import ml2ss.ml2ss_3dcv as ml2ss_3dcv
import cv2
import numpy as np
import itertools

ML2_IP = "192.168.42.129"  # <-- change this to your Magic Leap 2's IP
ML2_PORT = 50000      # <-- must match the port in your C++ server
UMQ_PORT = 50_002


class command_buffer(ml2ss.umq_command_buffer):
    def send_transform(self, transform):
        self.add(0x00000000, transform.tobytes())

import socket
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

profile = ml2ss.DepthProfile.SEMI_RAW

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

# -----------------------------
# USER INPUTS
# -----------------------------

"""
      O (0)
                      O (1)
           O (2)
   O (3)

         O (4)
"""
# Known 3D blob positions (object frame)
# Replace these with your real blob coordinates - THESE ARE NOT FOR TRACKING STYLUS!!!
object_points_3d = np.array([
    [-0.050000, -0.017600,  0.030000],
    [-0.035643, -0.017600, -0.030000],
    [ 0.011128, -0.017600, -0.011511],
    [ 0.036273, -0.017600, -0.030000],
    [ 0.050000, -0.017600,  0.030000],
])
object_points_3d *= -1
# object_points_3d -= object_points_3d.mean(axis=0)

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

def main():

    prev_rvec = None
    prev_tvec = None

    print(f"Connecting to Magic Leap 2 at {ML2_IP}:{ML2_PORT} ...")

    client = ml2ss_lnm.ml_rx_rm_depth_sr(ML2_IP, ML2_PORT, mode=mode, profile=profile)
    client.open()
    client_umq = ml2ss_lnm.ipc_umq(ML2_IP, UMQ_PORT)
    client_umq.open()
    data = None
    T = np.identity(4, dtype=np.float64)

    while True:
        data = client.get_next_packet()

        ab = data.payload.ab
        magic_leap_pose = data.pose

        img = ml2ss_3dcv.rm_ab_normalize(ab)

        # Ensure binary
        _, binary = cv2.threshold(img, 24, 100000, cv2.THRESH_BINARY)


        # Find contours (blobs)
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        confirmed_image_points_2d = []
        confirmed_countors = []

        for cnt in contours:
            M = cv2.moments(cnt)
            if M["m00"] <= 40:
                continue
            
            area = cv2.contourArea(cnt)
            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0:
                continue

            circularity = (4 * np.pi * area) / (perimeter**2)
            if np.abs(circularity-1) > 0.2:
                continue

            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            confirmed_image_points_2d.append([cx, cy])
            confirmed_countors.append(cnt)

        if len(confirmed_image_points_2d) != 5:
            continue

        confirmed_image_points_2d = np.array(confirmed_image_points_2d, dtype=np.float32)

        # -----------------------------
        # POSE ESTIMATION
        # -----------------------------

        total_corresp_dist = np.inf
        final_reproj_points = None
        best_rvec = None
        best_tvec = None

        for perm in itertools.permutations(range(5)):
            perm = np.array(perm, dtype=np.int32)
            image_pts = confirmed_image_points_2d[perm]
            if prev_rvec is not None and prev_tvec is not None:
                success, rvec, tvec = cv2.solvePnP(
                    object_points_3d,
                    image_pts,
                    camera_matrix,
                    dist_coeffs,
                    rvec=prev_rvec,
                    tvec=prev_tvec,
                    flags=cv2.SOLVEPNP_IPPE
                )
            else:
                success, rvec, tvec = cv2.solvePnP(
                    object_points_3d,
                    image_pts,
                    camera_matrix,
                    dist_coeffs,
                    flags=cv2.SOLVEPNP_IPPE
                )
            if not success:
                continue
            reproj_points, _ = cv2.projectPoints(
                object_points_3d,
                rvec,
                tvec,
                camera_matrix,
                dist_coeffs
            )
            reproj_points = reproj_points.reshape(-1, 2)
            D = distance_matrix(image_pts,reproj_points)
            new_total_corresp_dist = np.sum(np.sort(D.flatten())[:5])
            if new_total_corresp_dist < total_corresp_dist:
                total_corresp_dist = new_total_corresp_dist
                final_reproj_points = reproj_points.copy()
                best_rvec = rvec.copy()
                best_tvec = tvec.copy()

        if best_rvec is None or best_tvec is None:
            continue

        prev_tvec = best_tvec.copy()
        prev_rvec = best_rvec.copy()

        R_depth_tool, _ = cv2.Rodrigues(best_rvec)
        detected_tool_points = apply_pose(
            object_points_3d.astype(np.float64),
            R_depth_tool,
            best_tvec.reshape(3),
        )

        if USE_DEPTH_CAMERA_POSE:
            T_world_depth = pose_to_column_transform(magic_leap_pose)
            if T_world_depth is None:
                continue

            detected_tool_points_world = transform_points(
                depth_points_to_pose_camera_frame(detected_tool_points),
                T_world_depth,
            )
            detected_tool_points = world_points_to_unity_points(
                detected_tool_points_world,
            )

        R_tool_unity, t_tool_unity = find_detected_pose(
            object_points_3d.astype(np.float64),
            detected_tool_points,
        )

        T[:3, :3] = R_tool_unity
        T[:3, 3] = t_tool_unity

        buffer = command_buffer()
        buffer.send_transform(T.flatten().astype(np.float32))
        client_umq.push(buffer)
        response = client_umq.pull(buffer)
        print(f"tool center={np.round(t_tool_unity, 4)} response={response}")
        
        vis = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
        for pt in final_reproj_points:
            cv2.circle(vis, tuple(pt.astype(int)), 5, (0, 0, 255), -1)

        cv2.imshow("Reprojection Check", vis)
        cv2.waitKey(10)


if __name__ == "__main__":
    main()
