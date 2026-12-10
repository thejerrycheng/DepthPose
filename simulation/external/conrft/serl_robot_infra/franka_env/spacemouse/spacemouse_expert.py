import threading
import itertools
import numpy as np
from franka_env.spacemouse import pyspacemouse
from typing import Tuple

import franka_env.spacemouse.ml2ss.ml2ss as ml2ss
import franka_env.spacemouse.ml2ss.ml2ss_lnm as ml2ss_lnm
import franka_env.spacemouse.ml2ss.ml2ss_3dcv as ml2ss_3dcv
from franka_env.spacemouse.unity_umq import get_shared_unity_umq
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils
from mediapipe.tasks.python.vision import drawing_styles
import json
import math
import time
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

try:
    import solvepnp_tracking_pseudo_gripper_v3 as pseudo_gripper_tracking
except ImportError:
    pseudo_gripper_tracking = None

# python -m sim_env.collect_data.record_demos_octo --exp_name=lift --successes_needed=1 --env_seed=500 --stream_body_poses_to_ml2 --ml2_host=192.168.42.129 --ml2_umq_port=50002 --ml2_wait_for_response=True --ml2_stream_every_n_steps=1
POSE_LAYOUT = "auto"  # "column", "row", or "auto"
POSE_DIRECTION = "camera_to_world"  # "camera_to_world" or "world_to_camera"
DEPTH_TO_POSE_CAMERA_ROTATION = np.diag([1.0, -1.0, -1.0])
DEPTH_TO_POSE_CAMERA_TRANSLATION = np.zeros(3, dtype=np.float64)
MIN_DEPTH_M = 0.05
MAX_DEPTH_M = 2.0
DEPTH_SAMPLE_RADIUS = 2
UNITY_UMQ_PORT = 50002
UNITY_GMQ_PORT = 50003
UNITY_STYLUS_TRANSFORM_COMMAND_ID = 0x00000000
UNITY_STYLUS_POSE_STREAM_HZ = 30.0
UNITY_STYLUS_POSE_WAIT_FOR_RESPONSE = True
UNITY_STYLUS_POSE_RETRY_SECONDS = 2.0
UNITY_SCENE_ROOT_TRANSFORM_COMMAND_ID = 0x00000004
UNITY_SCENE_ROOT_TRANSFORM_FLOAT_COUNT = 16
UNITY_HAND_KEYPOINT_COMMAND_ID = 0x00000002
UNITY_HAND_KEYPOINT_STREAM_HZ = 15.0
UNITY_HAND_KEYPOINT_WAIT_FOR_RESPONSE = False
UNITY_HAND_KEYPOINT_RETRY_SECONDS = 2.0
UNITY_PSEUDO_GRIPPER_TRANSFORM_COMMAND_ID = 0x00000003
UNITY_PSEUDO_GRIPPER_ALL_TRANSFORMS_COMMAND_ID = 0x00000004
UNITY_PSEUDO_GRIPPER_STREAM_HZ = 30.0
UNITY_PSEUDO_GRIPPER_WAIT_FOR_RESPONSE = True
UNITY_PSEUDO_GRIPPER_RETRY_SECONDS = 2.0
UNITY_PSEUDO_GRIPPER_STATUS_LOG_SECONDS = 2.0
WORLD_TO_UNITY_ROTATION = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, -1.0],
], dtype=np.float64)

MUJOCO_TO_UNITY_ROTATION = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
], dtype=np.float64)
UNITY_TO_MUJOCO_ROTATION = MUJOCO_TO_UNITY_ROTATION.T
DEFAULT_SCENE_ROOT_OFFSET_UNITY = np.array([0.0, -1.2, 0.75], dtype=np.float64)

STYLUS_TARGET_POINT_INDEX = 2
STYLUS_OBJECT_POINTS_3D = np.array([ # for umi gripper
    [-0.045,  0.0274, -0.0051],
    [ 0.035,  0.0274, -0.0051],
    [-0.015,  0.0274, -0.0351],
    [-0.055,  0.0274, -0.0551],
    [ 0.050,  0.0274, -0.0551]
], dtype=np.float64)

STYLUS_CAMERA_MATRIX = np.array([
    [366.1335, 0.0, 265.6063],
    [0.0, 366.1335, 237.7474],
    [0.0, 0.0, 1.0],
], dtype=np.float32)
STYLUS_DIST_COEFFS = np.zeros((4, 1), dtype=np.float32)
STYLUS_THRESHOLD_VALUE = 24
STYLUS_MIN_CONTOUR_MOMENT = 40
STYLUS_MAX_CIRCULARITY_ERROR = 0.2

# Code-tweakable calibration for PseudoGripperSpaceMouseExpert.
# solvepnp_tracking_pseudo_gripper_v3.py can pre-transform the canonical marker
# coordinates into the Unity pose where the printed gripper is visually
# superimposed on the MuJoCo gripper. In that mode, the returned SolvePnP
# transform is interpreted as a live motion from that reference pose, and this
# expert applies the motion to the MuJoCo gripper pose captured after reset.
PSEUDO_GRIPPER_TRACKER_OUTPUT_IS_REFERENCE_DELTA = True

# Optional local tweak from the captured MuJoCo gripper reference frame to the
# target frame to control. Leave identity when the adjusted marker model already
# overlays the MuJoCo gripper frame you want to follow.
PSEUDO_GRIPPER_BASE_TO_PANDA_HAND_POSITION_OFFSET_M = np.array([0.0, 0.0, 0.0], dtype=np.float64)
PSEUDO_GRIPPER_BASE_TO_PANDA_HAND_ROTATION_OFFSET_XYZ_RAD = np.array([0.0, 0.0, 0.0], dtype=np.float64)

# The tracker estimates the moving finger as an x-offset in the printed casing
# frame. Tweak these two values after measuring closed/open poses.
PSEUDO_GRIPPER_FINGER_CONTROL_MODE = "continuous"  # "continuous" or "discrete"
PSEUDO_GRIPPER_FINGER_X_OFFSET_CLOSED_M = 0.0
PSEUDO_GRIPPER_FINGER_X_OFFSET_OPEN_M = 0.04
PANDA_GRIPPER_MAX_FINGER_Q_M = 0.04
PSEUDO_GRIPPER_FINGER_Q_SMOOTHING_ALPHA = 1.0  # 1.0 disables smoothing.
PSEUDO_GRIPPER_FINGER_Q_DEADBAND_M = 0.0
PSEUDO_GRIPPER_FINGER_HOLD_LAST_SECONDS = 0.25
PSEUDO_GRIPPER_FINGER_DISCRETE_OPEN_ALPHA = 0.65
PSEUDO_GRIPPER_FINGER_DISCRETE_CLOSE_ALPHA = 0.35
PSEUDO_GRIPPER_FINGER_DISCRETE_INITIAL_OPEN = False


class SpaceMouseExpert:
    
    # This class provides an interface to the SpaceMouse.
    # It continuously reads the SpaceMouse state and provides
    # a "get_action" method to get the latest action and button state.

    def __init__(self, stream_unity_hand_keypoints=False):
        # pyspacemouse.open()
        print("SPACEMOUSE OPENED")

        self.ml2_ip = "192.168.42.129"  # <-- change this to your Magic Leap 2's IP
        ML2_PORT = 50000      # <-- must match the port in your C++ server
        mode = ml2ss.StreamMode.MODE_1
        profile = ml2ss.DepthProfile.RAW

        self.kps = {
            "wrist" : None,
            "thumb_base": None,
            "index_base": None,
            "middle_base" : None,
            "ring_base" : None,
            "pinky_base" : None
        }

        self.T = np.identity(4)
        self.has_pose = False
        self.lowpass_factor_trans = 0.7
        self.lowpass_factor_rot = 0.7
        self.stream_unity_hand_keypoints = stream_unity_hand_keypoints
        self.unity_umq = (
            get_shared_unity_umq(self.ml2_ip, UNITY_UMQ_PORT)
            if self.stream_unity_hand_keypoints
            else None
        )
        self.unity_umq_port = UNITY_UMQ_PORT
        self.next_unity_umq_retry_time = 0.0
        self.last_unity_keypoint_stream_time = 0.0

        avg_joint_positions = None
        with open('external/conrft/serl_robot_infra/franka_env/spacemouse/final_keypoints.json', 'r') as json_file:
            avg_joint_positions = json.load(json_file)

        self.np_avg_joint_positions = np.asarray(list(avg_joint_positions.values()))
        self.lut = np.load("external/conrft/serl_robot_infra/franka_env/spacemouse/proj_table.npy")

        print(f"Connecting to Magic Leap 2 at {self.ml2_ip}:{ML2_PORT} ...")

        self.client = ml2ss_lnm.ml_rx_rm_depth_sr(
            self.ml2_ip,
            ML2_PORT,
            mode=mode,
            profile=profile
        )
        self.client.open()

        # Use a thread for the background reader. This keeps the implementation
        # simple and avoids Windows process-pickling issues.
        self.latest_data = {}
        self.latest_data["action"] = [0.0] * 6  # Using lists for compatibility
        self.latest_data["buttons"] = [0, 0]

        self._closed = False
        self.thread = threading.Thread(target=self._read_spacemouse, daemon=True)
        self.thread.start()

    def is_valid_pose(self, pose):
        pose = np.asarray(pose)
        return pose.shape == (4, 4) and np.isfinite(pose).all() and abs(pose[3, 3]) > 1e-8

    def pose_to_column_transform(self, pose):
        """
        Return a column-vector camera/reference-to-world transform from the ML2
        packet pose. This compensates for Magic Leap headset motion before
        hand-pose deltas are computed.
        """
        if not self.is_valid_pose(pose):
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

    def transform_points(self, points, transform4x4):
        points_h = np.hstack((points, np.ones((points.shape[0], 1), dtype=points.dtype)))
        return (transform4x4 @ points_h.T).T[:, :3]

    def depth_points_to_pose_camera_frame(self, points_depth):
        return (DEPTH_TO_POSE_CAMERA_ROTATION @ points_depth.T).T + DEPTH_TO_POSE_CAMERA_TRANSLATION

    def sample_depth(self, depth, x_px, y_px):
        h, w = depth.shape
        x0 = max(0, x_px - DEPTH_SAMPLE_RADIUS)
        x1 = min(w, x_px + DEPTH_SAMPLE_RADIUS + 1)
        y0 = max(0, y_px - DEPTH_SAMPLE_RADIUS)
        y1 = min(h, y_px + DEPTH_SAMPLE_RADIUS + 1)

        window = np.asarray(depth[y0:y1, x0:x1], dtype=np.float32)
        valid = np.isfinite(window) & (window > MIN_DEPTH_M) & (window < MAX_DEPTH_M)
        if not np.any(valid):
            return None

        return float(np.median(window[valid]))

    def landmark_to_depth_camera_point(self, landmark, depth):
        if not (0.0 <= landmark.x <= 1.0 and 0.0 <= landmark.y <= 1.0):
            return None

        h, w = depth.shape
        x_px = min(math.floor(landmark.x * w), w - 1)
        y_px = min(math.floor(landmark.y * h), h - 1)
        depth_m = self.sample_depth(depth, x_px, y_px)
        if depth_m is None:
            return None

        return self.lut[y_px, x_px, :] * depth_m

    def open_unity_keypoint_stream(self):
        if self.unity_umq is None:
            return False

        now = time.time()
        if now < self.next_unity_umq_retry_time:
            return False

        try:
            self.unity_umq.open()
            print(f"Connected to Unity UMQ at {self.ml2_ip}:{self.unity_umq_port}")
            return True
        except Exception as exc:
            print(f"Unity UMQ keypoint stream unavailable: {exc}")
            self.next_unity_umq_retry_time = now + UNITY_HAND_KEYPOINT_RETRY_SECONDS
            return False

    def send_unity_hand_keypoints(self, keypoint_names, points_world):
        now = time.time()
        min_period = 1.0 / UNITY_HAND_KEYPOINT_STREAM_HZ
        if now - self.last_unity_keypoint_stream_time < min_period:
            return

        if not self.open_unity_keypoint_stream():
            return

        centroid = np.mean(points_world, axis=0)
        payload = {
            "space": "ml2_world",
            "units": "meters",
            "keypoints": [
                {
                    "name": name,
                    "position": np.asarray(point, dtype=np.float64).tolist(),
                }
                for name, point in zip(keypoint_names, points_world)
            ],
            "centroid": centroid.astype(np.float64).tolist(),
        }

        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")

        try:
            self.unity_umq.send(
                UNITY_HAND_KEYPOINT_COMMAND_ID,
                data,
                wait_for_response=UNITY_HAND_KEYPOINT_WAIT_FOR_RESPONSE,
            )
            self.last_unity_keypoint_stream_time = now
        except Exception as exc:
            print(f"Failed to stream hand keypoints to Unity UMQ: {exc}")
            self.next_unity_umq_retry_time = now + UNITY_HAND_KEYPOINT_RETRY_SECONDS

    def find_detected_pose(self,detected_joint_positions):
        A = self.np_avg_joint_positions
        B = detected_joint_positions

        assert A.shape == B.shape

        # Subtract centroids
        centroid_A = np.mean(A, axis=0)
        centroid_B = np.mean(B, axis=0)
        AA = A - centroid_A
        BB = B - centroid_B

        # Compute covariance matrix
        H = AA.T @ BB

        # SVD
        U, S, Vt = np.linalg.svd(H)
        R_opt = Vt.T @ U.T

        # Handle reflection case
        if np.linalg.det(R_opt) < 0:
            Vt[-1, :] *= -1
            R_opt = Vt.T @ U.T

        # Compute translation
        # t_opt = centroid_B - R_opt @ centroid_A
        # return R_opt,t_opt

        return R_opt, centroid_B - centroid_A

    def _read_spacemouse(self):
        BaseOptions = python.BaseOptions
        HandLandmarker = vision.HandLandmarker
        HandLandmarkerOptions = vision.HandLandmarkerOptions
        VisionRunningMode = vision.RunningMode

        # Initialize the hand detector
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path="external/conrft/serl_robot_infra/franka_env/spacemouse/hand_landmarker.task"),
            running_mode=VisionRunningMode.IMAGE,
            num_hands=2
        )
        self.detector = HandLandmarker.create_from_options(options)

        while not self._closed:
            # state = pyspacemouse.read_all()

            data = self.client.get_next_packet()

            ab = data.payload.ab
            depth = data.payload.depth
            T_world_depth = self.pose_to_column_transform(data.pose)
            if T_world_depth is None:
                continue

            gray = np.power(ab,1/1.2).astype(np.uint8)

            rgb = np.stack([gray, gray, gray], axis=-1)  # (H, W, 3)

            img = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            detection_result = self.detector.detect(img)


            if detection_result.hand_landmarks is None or len(detection_result.hand_landmarks) == 0:
                continue

            if detection_result.hand_landmarks[0] is None or len(detection_result.hand_landmarks[0]) == 0:
                continue

            self.kps["wrist"] = detection_result.hand_landmarks[0][0]
            self.kps["thumb_base"] = detection_result.hand_landmarks[0][1]
            self.kps["index_base"] = detection_result.hand_landmarks[0][5]
            self.kps["middle_base"] = detection_result.hand_landmarks[0][9]
            self.kps["ring_base"] = detection_result.hand_landmarks[0][13]
            self.kps["pinky_base"] = detection_result.hand_landmarks[0][17]

            thumb_nail_kp = detection_result.hand_landmarks[0][4]
            index_pip_joint_kp = detection_result.hand_landmarks[0][6]

            np_kps_arr = np.zeros((6,3))

            i = 0
            for kp_name,kp in self.kps.items():
                kp_3d = self.landmark_to_depth_camera_point(kp, depth)
                if kp_3d is None:
                    continue
                np_kps_arr[i,:] = kp_3d
                i += 1

            if i != len(self.kps):
                continue

            #get distance between thumb_nail and index_pip_join 
            thumb_nail_3d_pt = self.landmark_to_depth_camera_point(thumb_nail_kp, depth)
            index_pip_joint_3d_pt = self.landmark_to_depth_camera_point(index_pip_joint_kp, depth)
            if thumb_nail_3d_pt is None or index_pip_joint_3d_pt is None:
                continue

            pseudo_gripper_dist = np.linalg.norm(thumb_nail_3d_pt-index_pip_joint_3d_pt)

            np_kps_pose_camera = self.depth_points_to_pose_camera_frame(np_kps_arr)
            np_kps_world = self.transform_points(np_kps_pose_camera, T_world_depth)
            if self.stream_unity_hand_keypoints:
                self.send_unity_hand_keypoints(list(self.kps.keys()), np_kps_world)

            R1,t = self.find_detected_pose(np_kps_world)

            if not self.has_pose:
                self.T[:3, :3] = R1
                self.T[:3, 3] = t
                self.has_pose = True
                self.latest_data["action"] = [0.0] * 6
                self.latest_data["buttons"] = [True,False] if pseudo_gripper_dist < 0.05 else [False,True]
                continue

            times = [0, 1]
            rots = R.from_matrix([self.T[:3, :3], R1])
            slerp = Slerp(times, rots)
            R1 = slerp(self.lowpass_factor_rot).as_matrix()
            final_t = t * self.lowpass_factor_trans + self.T[:3, 3] * (1-self.lowpass_factor_trans)

            # print(R1)
            # print(t)
            # print(pseudo_gripper_dist)

            delta_euler_angles = (R.from_matrix(R1) * R.from_matrix(self.T[:3, :3]).inv()).as_euler('ZYX')
            delta_t = final_t - self.T[:3, 3]
            
            self.T[:3, :3] = R1
            self.T[:3, 3] = final_t

        


            action = [0.0] * 6
            buttons = [0, 0]
            # print(len(state))

            # x,y,z
            # roll,pitch,yaw

            #-5y,-5x,-5z

            #LIFT
            #-5*delta_t[1], -5*delta_t[0], -5*delta_t[2],
            #0*delta_euler_angles[2], 0*delta_euler_angles[1], -5*delta_euler_angles[0]

            #DOOR
            #-45*delta_t[1], -45*delta_t[0], -45*delta_t[2],
            #0*delta_euler_angles[2], 0*delta_euler_angles[1], -25*delta_euler_angles[0]
            
            #door
            action = [
                -10*delta_t[2], -10*delta_t[0], 10*delta_t[1],
                0*delta_euler_angles[2], 0*delta_euler_angles[1], -5*delta_euler_angles[0]
            ]
            buttons = [True,False] if pseudo_gripper_dist < 0.05 else [False,True] 
                # print(buttons)

            # Update the shared state
            self.latest_data["action"] = action
            self.latest_data["buttons"] = buttons


    def get_action(self) -> Tuple[np.ndarray, list]:
        #Returns the latest action and button state of the SpaceMouse.
        action = self.latest_data["action"]
        buttons = self.latest_data["buttons"]
        return np.array(action), buttons
    
    def close(self):
        self._closed = True
        if hasattr(self, "client"):
            self.client.close()
        if getattr(self, "unity_umq", None) is not None:
            self.unity_umq.close()


class StylusSpaceMouseExpert:
    """
    SolvePnP-based stylus expert.

    This drives the adapter body origin toward the selected stylus sphere while
    leaving orientation unchanged.
    """

    always_intervene = True

    def __init__(
        self,
        ml2_ip="192.168.42.129",
        ml2_port=50000,
        target_point_index=STYLUS_TARGET_POINT_INDEX,
        scene_root_transform_unity=None,
        stream_unity_stylus_pose=True,
        unity_umq_port=UNITY_UMQ_PORT,
        listen_unity_scene_root_transform=True,
        unity_gmq_port=UNITY_GMQ_PORT,
        action_position_scale=0.05,
        position_gain=1.0,
        alignment_deadband_m=0.003,
        max_translation_action=1.0,
    ):
        self.ml2_ip = ml2_ip
        self.ml2_port = ml2_port
        self.target_point_index = target_point_index
        self.action_position_scale = float(action_position_scale)
        self.position_gain = float(position_gain)
        self.alignment_deadband_m = float(alignment_deadband_m)
        self.max_translation_action = float(max_translation_action)
        self.stream_unity_stylus_pose = stream_unity_stylus_pose
        self.unity_umq_port = unity_umq_port
        self.listen_unity_scene_root_transform = listen_unity_scene_root_transform
        self.unity_gmq_port = unity_gmq_port
        self.unity_umq = (
            get_shared_unity_umq(self.ml2_ip, self.unity_umq_port)
            if self.stream_unity_stylus_pose
            else None
        )
        self.unity_gmq = None
        self.next_unity_stylus_pose_send_time = 0.0
        self.next_unity_stylus_pose_retry_time = 0.0
        self.mujoco_world_to_action_frame_transform = np.eye(4, dtype=np.float64)
        self.scene_root_transform_unity = None
        self.inverse_scene_root_transform_unity = None
        self.prev_rvec = None
        self.prev_tvec = None
        self.latest_data = {
            "action": [0.0] * 6,
            "buttons": [False, False],
        }
        self.debug_data = {
            "adapter_origin_mujoco": None,
            "stylus_target_unity_world": None,
            "stylus_target_mujoco": None,
            "alignment_error_mujoco": None,
        }
        self.lock = threading.Lock()
        self._closed = False

        if scene_root_transform_unity is None:
            scene_root_transform_unity = self._scene_root_transform_from_unity_pose(
                DEFAULT_SCENE_ROOT_OFFSET_UNITY,
                [0.0, 0.0, 0.0, 1.0],
            )
        self.update_scene_root_transform_unity(scene_root_transform_unity)

        print(f"Connecting stylus tracker to Magic Leap 2 at {self.ml2_ip}:{self.ml2_port} ...")
        self.client = ml2ss_lnm.ml_rx_rm_depth_sr(
            self.ml2_ip,
            self.ml2_port,
            mode=ml2ss.StreamMode.MODE_1,
            profile=ml2ss.DepthProfile.SEMI_RAW,
        )
        self.client.open()

        self.thread = threading.Thread(target=self._read_stylus, daemon=True)
        self.thread.start()
        self.unity_gmq_thread = None
        if self.listen_unity_scene_root_transform:
            self.open_unity_scene_root_stream()

    def open_unity_scene_root_stream(self):
        try:
            self.unity_gmq = ml2ss_lnm.ipc_gmq(self.ml2_ip, self.unity_gmq_port)
            self.unity_gmq.open()
        except Exception as exc:
            print(f"Failed to open Unity GMQ scene-root stream: {exc}")
            self.unity_gmq = None
            return False

        self.unity_gmq_thread = threading.Thread(
            target=self._read_unity_scene_root_stream,
            daemon=True,
        )
        self.unity_gmq_thread.start()
        print(f"Listening for Unity scene-root transforms at {self.ml2_ip}:{self.unity_gmq_port}")
        return True

    def update_adapter_body_origin_mujoco(self, position):
        position = self._sanitize_point(position)
        with self.lock:
            self.debug_data["adapter_origin_mujoco"] = position
            self._update_alignment_error_locked()

    def update_mujoco_world_to_action_frame_transform(self, transform):
        transform = np.asarray(transform, dtype=np.float64)
        if transform.size == 16:
            transform = transform.reshape(4, 4)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError("mujoco world-to-action-frame transform must be a finite 4x4 matrix")

        with self.lock:
            self.mujoco_world_to_action_frame_transform = transform

    def update_action_position_scale(self, action_position_scale):
        scale = np.asarray(action_position_scale, dtype=np.float64).reshape(-1)[0]
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("action_position_scale must be a positive finite scalar")

        with self.lock:
            self.action_position_scale = float(scale)

    def update_scene_root_transform_unity(self, transform):
        transform = np.asarray(transform, dtype=np.float64)
        if transform.size == 16:
            transform = transform.reshape(4, 4)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError("scene_root_transform_unity must be a finite 4x4 matrix")

        with self.lock:
            self.scene_root_transform_unity = transform
            self.inverse_scene_root_transform_unity = np.linalg.inv(transform)

    def update_scene_root_pose_unity(self, position, quaternion_xyzw):
        transform = self._scene_root_transform_from_unity_pose(position, quaternion_xyzw)
        self.update_scene_root_transform_unity(transform)

    def get_debug_points_mujoco(self):
        with self.lock:
            return {
                key: None if value is None else np.asarray(value, dtype=np.float64).copy()
                for key, value in self.debug_data.items()
            }

    def get_action(self, adapter_body_origin_mujoco=None) -> Tuple[np.ndarray, list]:
        if adapter_body_origin_mujoco is not None:
            self.update_adapter_body_origin_mujoco(adapter_body_origin_mujoco)

        with self.lock:
            action = self._compute_alignment_action_locked()
            self.latest_data["action"] = action.tolist()
            buttons = list(self.latest_data["buttons"])

        return action, buttons

    def close(self):
        self._closed = True
        if hasattr(self, "client"):
            self.client.close()
        if getattr(self, "unity_umq", None) is not None:
            self.unity_umq.close()
        if getattr(self, "unity_gmq", None) is not None:
            self.unity_gmq.close()

    def _read_unity_scene_root_stream(self):
        while not self._closed and self.unity_gmq is not None:
            try:
                message = self.unity_gmq.pull()
            except Exception as exc:
                print(f"Unity GMQ scene-root stream stopped: {exc}")
                return

            result = 0
            if message is not None:
                result = self._process_unity_scene_root_message(message)

            try:
                self.unity_gmq.push(result)
            except Exception as exc:
                print(f"Failed to acknowledge Unity GMQ scene-root message: {exc}")
                return

    def _process_unity_scene_root_message(self, message):
        if message.id != UNITY_SCENE_ROOT_TRANSFORM_COMMAND_ID:
            return 0

        expected_bytes = UNITY_SCENE_ROOT_TRANSFORM_FLOAT_COUNT * np.dtype("<f4").itemsize
        if len(message.data) != expected_bytes:
            print(
                "Ignoring Unity scene-root transform with unexpected payload size "
                f"{len(message.data)} bytes; expected {expected_bytes}."
            )
            return 0

        transform = np.frombuffer(message.data, dtype="<f4").astype(np.float64).reshape(4, 4)
        try:
            self.update_scene_root_transform_unity(transform)
        except ValueError as exc:
            print(f"Ignoring invalid Unity scene-root transform: {exc}")
            return 0

        return 1

    def _read_stylus(self):
        while not self._closed:
            data = self.client.get_next_packet()
            stylus_pose = self._stylus_pose_from_packet(data)
            if stylus_pose is None:
                continue

            target_unity_world = stylus_pose["target_unity_world"]
            target_mujoco = self._unity_world_point_to_mujoco(target_unity_world)
            with self.lock:
                self.debug_data["stylus_target_unity_world"] = target_unity_world
                self.debug_data["stylus_target_mujoco"] = target_mujoco
                self._update_alignment_error_locked()

            if self.stream_unity_stylus_pose:
                self._send_unity_stylus_pose(stylus_pose["transform_unity_world"])

    def _target_point_from_packet(self, data):
        stylus_pose = self._stylus_pose_from_packet(data)
        if stylus_pose is None:
            return None
        return stylus_pose["target_unity_world"]

    def _stylus_pose_from_packet(self, data):
        image_points = self._detect_stylus_image_points(data.payload.ab)
        if image_points is None:
            return None

        rvec, tvec = self._solve_stylus_pose(image_points)
        if rvec is None or tvec is None:
            return None

        self.prev_rvec = rvec.copy()
        self.prev_tvec = tvec.copy()

        rotation_depth_tool, _ = cv2.Rodrigues(rvec)
        tool_points_depth = self._apply_pose(
            STYLUS_OBJECT_POINTS_3D,
            rotation_depth_tool,
            tvec.reshape(3),
        )

        T_world_depth = self._pose_to_column_transform(data.pose)
        if T_world_depth is None:
            return None

        tool_points_world = self._transform_points(
            self._depth_points_to_pose_camera_frame(tool_points_depth),
            T_world_depth,
        )
        tool_points_unity_world = self._world_points_to_unity_points(tool_points_world)
        rotation_tool_unity, translation_tool_unity = self._find_detected_pose(
            STYLUS_OBJECT_POINTS_3D.astype(np.float64),
            tool_points_unity_world,
        )

        transform_unity_world = np.eye(4, dtype=np.float64)
        transform_unity_world[:3, :3] = rotation_tool_unity
        transform_unity_world[:3, 3] = translation_tool_unity

        return {
            "target_unity_world": tool_points_unity_world[self.target_point_index],
            "transform_unity_world": transform_unity_world,
        }

    def _send_unity_stylus_pose(self, transform_unity_world):
        if self.unity_umq is None:
            return

        now = time.monotonic()
        if now < self.next_unity_stylus_pose_send_time or now < self.next_unity_stylus_pose_retry_time:
            return

        self.next_unity_stylus_pose_send_time = now + (1.0 / UNITY_STYLUS_POSE_STREAM_HZ)
        try:
            payload = np.asarray(transform_unity_world, dtype=np.float32).flatten().tobytes()
            self.unity_umq.send(
                UNITY_STYLUS_TRANSFORM_COMMAND_ID,
                payload,
                wait_for_response=UNITY_STYLUS_POSE_WAIT_FOR_RESPONSE,
            )
        except Exception as exc:
            print(f"Failed to stream stylus pose to Unity: {exc}")
            self.next_unity_stylus_pose_retry_time = now + UNITY_STYLUS_POSE_RETRY_SECONDS

    def _detect_stylus_image_points(self, ab):
        img = ml2ss_3dcv.rm_ab_normalize(ab)
        _, binary = cv2.threshold(
            img,
            STYLUS_THRESHOLD_VALUE,
            100000,
            cv2.THRESH_BINARY,
        )

        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        image_points = []
        for contour in contours:
            moments = cv2.moments(contour)
            if moments["m00"] <= STYLUS_MIN_CONTOUR_MOMENT:
                continue

            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue

            circularity = (4 * np.pi * area) / (perimeter**2)
            if abs(circularity - 1.0) > STYLUS_MAX_CIRCULARITY_ERROR:
                continue

            x = moments["m10"] / moments["m00"]
            y = moments["m01"] / moments["m00"]
            image_points.append([x, y])

        if len(image_points) != len(STYLUS_OBJECT_POINTS_3D):
            return None

        return np.asarray(image_points, dtype=np.float32)

    def _solve_stylus_pose(self, confirmed_image_points_2d):
        total_correspondence_dist = np.inf
        best_rvec = None
        best_tvec = None

        for perm in itertools.permutations(range(len(STYLUS_OBJECT_POINTS_3D))):
            perm = np.asarray(perm, dtype=np.int32)
            image_points = confirmed_image_points_2d[perm]
            kwargs = {}
            if self.prev_rvec is not None and self.prev_tvec is not None:
                kwargs["rvec"] = self.prev_rvec
                kwargs["tvec"] = self.prev_tvec

            success, rvec, tvec = cv2.solvePnP(
                STYLUS_OBJECT_POINTS_3D.astype(np.float64),
                image_points,
                STYLUS_CAMERA_MATRIX,
                STYLUS_DIST_COEFFS,
                flags=cv2.SOLVEPNP_IPPE,
                **kwargs,
            )
            if not success:
                continue

            reproj_points, _ = cv2.projectPoints(
                STYLUS_OBJECT_POINTS_3D,
                rvec,
                tvec,
                STYLUS_CAMERA_MATRIX,
                STYLUS_DIST_COEFFS,
            )
            reproj_points = reproj_points.reshape(-1, 2)
            correspondence_dist = np.sum(
                np.sort(self._distance_matrix(image_points, reproj_points).flatten())[:len(STYLUS_OBJECT_POINTS_3D)]
            )
            if correspondence_dist < total_correspondence_dist:
                total_correspondence_dist = correspondence_dist
                best_rvec = rvec.copy()
                best_tvec = tvec.copy()

        return best_rvec, best_tvec

    @staticmethod
    def _find_detected_pose(reference_points, detected_points):
        if reference_points.shape != detected_points.shape:
            raise ValueError("reference_points and detected_points must have the same shape")

        centroid_reference = np.mean(reference_points, axis=0)
        centroid_detected = np.mean(detected_points, axis=0)
        reference_centered = reference_points - centroid_reference
        detected_centered = detected_points - centroid_detected

        U, _, Vt = np.linalg.svd(reference_centered.T @ detected_centered)
        rotation = Vt.T @ U.T

        if np.linalg.det(rotation) < 0:
            Vt[-1, :] *= -1
            rotation = Vt.T @ U.T

        translation = centroid_detected - rotation @ centroid_reference
        return rotation, translation

    def _unity_world_point_to_mujoco(self, point_unity_world):
        with self.lock:
            inverse_root = self.inverse_scene_root_transform_unity
        if inverse_root is None:
            return None

        point_h = np.ones(4, dtype=np.float64)
        point_h[:3] = point_unity_world
        point_unity_scene = (inverse_root @ point_h)[:3]
        return UNITY_TO_MUJOCO_ROTATION @ point_unity_scene

    def _update_alignment_error_locked(self):
        adapter_origin = self.debug_data["adapter_origin_mujoco"]
        stylus_target = self.debug_data["stylus_target_mujoco"]
        if adapter_origin is None or stylus_target is None:
            self.debug_data["alignment_error_mujoco"] = None
            return

        self.debug_data["alignment_error_mujoco"] = stylus_target - adapter_origin

    def _compute_alignment_action_locked(self):
        action = np.zeros(6, dtype=np.float32)
        alignment_error = self.debug_data["alignment_error_mujoco"]
        if alignment_error is None:
            return action

        error_mujoco_world = np.asarray(alignment_error, dtype=np.float64)
        if not np.isfinite(error_mujoco_world).all():
            return action

        rotation_action_from_world = self.mujoco_world_to_action_frame_transform[:3, :3]
        error_action_frame = rotation_action_from_world @ error_mujoco_world
        if np.linalg.norm(error_action_frame) <= self.alignment_deadband_m:
            return action

        translation_action = (
            self.position_gain
            * error_action_frame
            / max(self.action_position_scale, 1e-8)
        )
        action[:3] = np.clip(
            translation_action,
            -self.max_translation_action,
            self.max_translation_action,
        ).astype(np.float32)
        return action

    @staticmethod
    def _sanitize_point(position):
        position = np.asarray(position, dtype=np.float64).reshape(3)
        if not np.isfinite(position).all():
            raise ValueError("point must contain finite xyz values")
        return position

    @staticmethod
    def _scene_root_transform_from_unity_pose(position, quaternion_xyzw):
        position = StylusSpaceMouseExpert._sanitize_point(position)
        quaternion_xyzw = np.asarray(quaternion_xyzw, dtype=np.float64).reshape(4)
        if not np.isfinite(quaternion_xyzw).all():
            raise ValueError("scene root quaternion must contain finite xyzw values")

        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = R.from_quat(quaternion_xyzw).as_matrix()
        transform[:3, 3] = position
        return transform

    @staticmethod
    def _is_valid_pose(pose):
        pose = np.asarray(pose)
        return pose.shape == (4, 4) and np.isfinite(pose).all() and abs(pose[3, 3]) > 1e-8

    def _pose_to_column_transform(self, pose):
        if not self._is_valid_pose(pose):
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

    @staticmethod
    def _transform_points(points, transform4x4):
        points_h = np.hstack((points, np.ones((points.shape[0], 1), dtype=points.dtype)))
        return (transform4x4 @ points_h.T).T[:, :3]

    @staticmethod
    def _depth_points_to_pose_camera_frame(points_depth):
        return (DEPTH_TO_POSE_CAMERA_ROTATION @ points_depth.T).T + DEPTH_TO_POSE_CAMERA_TRANSLATION

    @staticmethod
    def _world_points_to_unity_points(points_world):
        return (WORLD_TO_UNITY_ROTATION @ points_world.T).T

    @staticmethod
    def _apply_pose(points, rotation, translation):
        return (rotation @ points.T).T + translation.reshape(1, 3)

    @staticmethod
    def _distance_matrix(A, B):
        A = A[:, None, :]
        B = B[None, :, :]
        return np.linalg.norm(A - B, axis=2)


class PseudoGripperSpaceMouseExpert:
    """
    SolvePnP-based expert for a tracked 3D-printed pseudo gripper.

    The tracked casing controls the Panda hand body pose. The tracked moving
    finger is interpreted as finger1 and drives both Panda fingers symmetrically.
    """

    always_intervene = True

    def __init__(
        self,
        ml2_ip="192.168.42.129",
        ml2_port=50000,
        scene_root_transform_unity=None,
        stream_unity_pseudo_gripper_pose=True,
        stream_unity_all_pseudo_gripper_transforms=True,
        unity_umq_port=UNITY_UMQ_PORT,
        listen_unity_scene_root_transform=True,
        unity_gmq_port=UNITY_GMQ_PORT,
        action_position_scale=0.05,
        action_rotation_scale=0.06,
        position_gain=1.0,
        rotation_gain=1.0,
        alignment_deadband_m=0.003,
        rotation_deadband_rad=0.03,
        max_translation_action=1.0,
        max_rotation_action=0.5,
        base_to_hand_position_offset_m=PSEUDO_GRIPPER_BASE_TO_PANDA_HAND_POSITION_OFFSET_M,
        base_to_hand_rotation_offset_xyz_rad=PSEUDO_GRIPPER_BASE_TO_PANDA_HAND_ROTATION_OFFSET_XYZ_RAD,
        finger_x_offset_closed_m=PSEUDO_GRIPPER_FINGER_X_OFFSET_CLOSED_M,
        finger_x_offset_open_m=PSEUDO_GRIPPER_FINGER_X_OFFSET_OPEN_M,
        panda_gripper_max_q_m=PANDA_GRIPPER_MAX_FINGER_Q_M,
        finger_control_mode=PSEUDO_GRIPPER_FINGER_CONTROL_MODE,
        finger_q_smoothing_alpha=PSEUDO_GRIPPER_FINGER_Q_SMOOTHING_ALPHA,
        finger_q_deadband_m=PSEUDO_GRIPPER_FINGER_Q_DEADBAND_M,
        finger_hold_last_seconds=PSEUDO_GRIPPER_FINGER_HOLD_LAST_SECONDS,
        finger_discrete_open_alpha=PSEUDO_GRIPPER_FINGER_DISCRETE_OPEN_ALPHA,
        finger_discrete_close_alpha=PSEUDO_GRIPPER_FINGER_DISCRETE_CLOSE_ALPHA,
        finger_discrete_initial_open=PSEUDO_GRIPPER_FINGER_DISCRETE_INITIAL_OPEN,
        tracker_output_is_reference_delta=PSEUDO_GRIPPER_TRACKER_OUTPUT_IS_REFERENCE_DELTA,
    ):
        if pseudo_gripper_tracking is None:
            raise ImportError(
                "solvepnp_tracking_pseudo_gripper_v3.py could not be imported. "
                "Run from the repository root or make that module importable."
            )

        self.ml2_ip = ml2_ip
        self.ml2_port = ml2_port
        self.stream_unity_pseudo_gripper_pose = stream_unity_pseudo_gripper_pose
        self.stream_unity_all_pseudo_gripper_transforms = bool(
            stream_unity_all_pseudo_gripper_transforms
        )
        self.unity_umq_port = unity_umq_port
        self.listen_unity_scene_root_transform = listen_unity_scene_root_transform
        self.unity_gmq_port = unity_gmq_port
        self.action_position_scale = float(action_position_scale)
        self.action_rotation_scale = float(action_rotation_scale)
        self.position_gain = float(position_gain)
        self.rotation_gain = float(rotation_gain)
        self.alignment_deadband_m = float(alignment_deadband_m)
        self.rotation_deadband_rad = float(rotation_deadband_rad)
        self.max_translation_action = float(max_translation_action)
        self.max_rotation_action = float(max_rotation_action)
        self.finger_x_offset_closed_m = float(finger_x_offset_closed_m)
        self.finger_x_offset_open_m = float(finger_x_offset_open_m)
        self.panda_gripper_max_q_m = float(panda_gripper_max_q_m)
        self.finger_control_mode = self._validate_finger_control_mode(finger_control_mode)
        self.finger_q_smoothing_alpha = self._validate_unit_interval(
            finger_q_smoothing_alpha,
            "finger_q_smoothing_alpha",
        )
        self.finger_q_deadband_m = self._validate_nonnegative_float(
            finger_q_deadband_m,
            "finger_q_deadband_m",
        )
        self.finger_hold_last_seconds = self._validate_nonnegative_float(
            finger_hold_last_seconds,
            "finger_hold_last_seconds",
        )
        self.finger_discrete_open_alpha = self._validate_unit_interval(
            finger_discrete_open_alpha,
            "finger_discrete_open_alpha",
        )
        self.finger_discrete_close_alpha = self._validate_unit_interval(
            finger_discrete_close_alpha,
            "finger_discrete_close_alpha",
        )
        if self.finger_discrete_close_alpha > self.finger_discrete_open_alpha:
            raise ValueError("finger_discrete_close_alpha must be <= finger_discrete_open_alpha")
        self.finger_discrete_initial_open = bool(finger_discrete_initial_open)
        self.discrete_finger_is_open = self.finger_discrete_initial_open
        self.last_raw_panda_gripper_target_q = None
        self.last_panda_gripper_target_q = None
        self.last_panda_gripper_target_q_time = None
        self.tracker_output_is_reference_delta = bool(tracker_output_is_reference_delta)
        self.base_to_hand_transform_mujoco = self._make_transform(
            R.from_euler("xyz", base_to_hand_rotation_offset_xyz_rad).as_matrix(),
            base_to_hand_position_offset_m,
        )

        self.unity_umq = (
            get_shared_unity_umq(self.ml2_ip, self.unity_umq_port)
            if self.stream_unity_pseudo_gripper_pose
            else None
        )
        self.unity_gmq = None
        self.next_unity_pose_send_time = 0.0
        self.next_unity_pose_retry_time = 0.0
        self.next_tracking_status_log_time = 0.0
        self.mujoco_world_to_action_frame_transform = np.eye(4, dtype=np.float64)
        self.scene_root_transform_unity = None
        self.inverse_scene_root_transform_unity = None
        self.reference_gripper_pose_mujoco = None
        self.tracker_state = pseudo_gripper_tracking.TrackerState()
        self.last_finger_transform_unity_world = None
        self.last_opposing_finger_transform_unity_world = None
        self.latest_data = {
            "action": [0.0] * 6,
            "buttons": [False, False],
            "panda_gripper_target_q": None,
        }
        self.debug_data = {
            "adapter_origin_mujoco": None,
            "adapter_pose_mujoco": None,
            "pseudo_base_transform_unity_world": None,
            "pseudo_finger_transform_unity_world": None,
            "pseudo_opposing_finger_transform_unity_world": None,
            "tracked_gripper_motion_mujoco": None,
            "reference_gripper_pose_mujoco": None,
            "target_hand_pose_mujoco": None,
            "alignment_error_mujoco": None,
            "rotation_error_mujoco": None,
            "finger_x_offset_m": None,
            "finger_control_mode": self.finger_control_mode,
            "finger_opening_alpha": None,
            "raw_panda_gripper_target_q": None,
            "finger_tracking_held": False,
            "panda_gripper_target_q": None,
        }
        self.lock = threading.Lock()
        self._closed = False

        if scene_root_transform_unity is None:
            scene_root_transform_unity = StylusSpaceMouseExpert._scene_root_transform_from_unity_pose(
                DEFAULT_SCENE_ROOT_OFFSET_UNITY,
                [0.0, 0.0, 0.0, 1.0],
            )
        self.update_scene_root_transform_unity(scene_root_transform_unity)

        print(f"Connecting pseudo-gripper tracker to Magic Leap 2 at {self.ml2_ip}:{self.ml2_port} ...")
        self.client = ml2ss_lnm.ml_rx_rm_depth_sr(
            self.ml2_ip,
            self.ml2_port,
            mode=ml2ss.StreamMode.MODE_1,
            profile=ml2ss.DepthProfile.SEMI_RAW,
        )
        self.client.open()

        self.thread = threading.Thread(target=self._read_pseudo_gripper, daemon=True)
        self.thread.start()
        self.unity_gmq_thread = None
        if self.listen_unity_scene_root_transform:
            self.open_unity_scene_root_stream()

    def open_unity_scene_root_stream(self):
        try:
            self.unity_gmq = ml2ss_lnm.ipc_gmq(self.ml2_ip, self.unity_gmq_port)
            self.unity_gmq.open()
        except Exception as exc:
            print(f"Failed to open Unity GMQ scene-root stream: {exc}")
            self.unity_gmq = None
            return False

        self.unity_gmq_thread = threading.Thread(
            target=self._read_unity_scene_root_stream,
            daemon=True,
        )
        self.unity_gmq_thread.start()
        print(f"Listening for Unity scene-root transforms at {self.ml2_ip}:{self.unity_gmq_port}")
        return True

    def update_adapter_body_origin_mujoco(self, position):
        position = StylusSpaceMouseExpert._sanitize_point(position)
        with self.lock:
            self.debug_data["adapter_origin_mujoco"] = position
            if self.debug_data["adapter_pose_mujoco"] is None:
                pose = np.eye(4, dtype=np.float64)
                pose[:3, 3] = position
                self.debug_data["adapter_pose_mujoco"] = pose
            self._update_alignment_error_locked()

    def update_adapter_body_pose_mujoco(self, transform):
        transform = np.asarray(transform, dtype=np.float64)
        if transform.size == 16:
            transform = transform.reshape(4, 4)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError("adapter body pose must be a finite 4x4 matrix")

        with self.lock:
            self.debug_data["adapter_pose_mujoco"] = transform
            self.debug_data["adapter_origin_mujoco"] = transform[:3, 3].copy()
            self._capture_reference_gripper_pose_if_needed_locked(transform)
            self._update_alignment_error_locked()

    def update_mujoco_world_to_action_frame_transform(self, transform):
        transform = np.asarray(transform, dtype=np.float64)
        if transform.size == 16:
            transform = transform.reshape(4, 4)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError("mujoco world-to-action-frame transform must be a finite 4x4 matrix")

        with self.lock:
            self.mujoco_world_to_action_frame_transform = transform

    def update_action_position_scale(self, action_position_scale):
        scale = np.asarray(action_position_scale, dtype=np.float64).reshape(-1)[0]
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("action_position_scale must be a positive finite scalar")

        with self.lock:
            self.action_position_scale = float(scale)

    def update_action_scale(self, action_scale):
        action_scale = np.asarray(action_scale, dtype=np.float64).reshape(-1)
        if action_scale.size > 0:
            self.update_action_position_scale(action_scale[0])
        if action_scale.size > 1 and np.isfinite(action_scale[1]) and action_scale[1] > 0:
            with self.lock:
                self.action_rotation_scale = float(action_scale[1])

    def update_scene_root_transform_unity(self, transform):
        transform = np.asarray(transform, dtype=np.float64)
        if transform.size == 16:
            transform = transform.reshape(4, 4)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError("scene_root_transform_unity must be a finite 4x4 matrix")

        with self.lock:
            self.scene_root_transform_unity = transform
            self.inverse_scene_root_transform_unity = np.linalg.inv(transform)

    def update_scene_root_pose_unity(self, position, quaternion_xyzw):
        transform = StylusSpaceMouseExpert._scene_root_transform_from_unity_pose(position, quaternion_xyzw)
        self.update_scene_root_transform_unity(transform)

    def get_debug_points_mujoco(self):
        with self.lock:
            return {
                "adapter_origin_mujoco": self._copy_array_or_none(self.debug_data["adapter_origin_mujoco"]),
                "stylus_target_mujoco": self._copy_array_or_none(
                    None
                    if self.debug_data["target_hand_pose_mujoco"] is None
                    else self.debug_data["target_hand_pose_mujoco"][:3, 3]
                ),
                "target_hand_pose_mujoco": self._copy_array_or_none(self.debug_data["target_hand_pose_mujoco"]),
                "reference_gripper_pose_mujoco": self._copy_array_or_none(
                    self.debug_data["reference_gripper_pose_mujoco"]
                ),
                "finger_x_offset_m": self.debug_data["finger_x_offset_m"],
                "finger_control_mode": self.debug_data["finger_control_mode"],
                "finger_opening_alpha": self.debug_data["finger_opening_alpha"],
                "raw_panda_gripper_target_q": self.debug_data["raw_panda_gripper_target_q"],
                "finger_tracking_held": self.debug_data["finger_tracking_held"],
                "panda_gripper_target_q": self.debug_data["panda_gripper_target_q"],
            }

    def get_panda_gripper_target_q(self):
        with self.lock:
            target_q = self.latest_data["panda_gripper_target_q"]
        if target_q is None:
            return None
        return float(target_q)

    def get_action_and_gripper_target(self):
        """Return one lock-consistent arm action, button state, and finger target."""
        with self.lock:
            action = self._compute_alignment_action_locked()
            self.latest_data["action"] = action.tolist()
            buttons = list(self.latest_data["buttons"])
            target_q = self.latest_data["panda_gripper_target_q"]
        if target_q is not None:
            target_q = float(target_q)
        return action, buttons, target_q

    def get_action(self, adapter_body_pose_mujoco=None, adapter_body_origin_mujoco=None) -> Tuple[np.ndarray, list]:
        if adapter_body_pose_mujoco is not None:
            self.update_adapter_body_pose_mujoco(adapter_body_pose_mujoco)
        elif adapter_body_origin_mujoco is not None:
            self.update_adapter_body_origin_mujoco(adapter_body_origin_mujoco)

        with self.lock:
            action = self._compute_alignment_action_locked()
            self.latest_data["action"] = action.tolist()
            buttons = list(self.latest_data["buttons"])

        return action, buttons

    def reset_gripper_alignment_reference(self):
        with self.lock:
            self.reference_gripper_pose_mujoco = None
            self.debug_data["reference_gripper_pose_mujoco"] = None
            self.debug_data["tracked_gripper_motion_mujoco"] = None
            self.debug_data["target_hand_pose_mujoco"] = None
            self.debug_data["alignment_error_mujoco"] = None
            self.debug_data["rotation_error_mujoco"] = None
            self.debug_data["finger_opening_alpha"] = None
            self.debug_data["raw_panda_gripper_target_q"] = None
            self.debug_data["finger_tracking_held"] = False
            self.debug_data["panda_gripper_target_q"] = None
            self.latest_data["action"] = [0.0] * 6
            self.latest_data["panda_gripper_target_q"] = None
            self.discrete_finger_is_open = self.finger_discrete_initial_open
            self.last_raw_panda_gripper_target_q = None
            self.last_panda_gripper_target_q = None
            self.last_panda_gripper_target_q_time = None

    def set_gripper_alignment_reference_pose_mujoco(self, transform):
        transform = np.asarray(transform, dtype=np.float64)
        if transform.size == 16:
            transform = transform.reshape(4, 4)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError("reference gripper pose must be a finite 4x4 matrix")

        with self.lock:
            self.reference_gripper_pose_mujoco = transform.copy()
            self.debug_data["reference_gripper_pose_mujoco"] = transform.copy()
            self._update_alignment_error_locked()

    def close(self):
        self._closed = True
        if hasattr(self, "client"):
            self.client.close()
        if getattr(self, "unity_umq", None) is not None:
            self.unity_umq.close()
        if getattr(self, "unity_gmq", None) is not None:
            self.unity_gmq.close()

    def _read_unity_scene_root_stream(self):
        while not self._closed and self.unity_gmq is not None:
            try:
                message = self.unity_gmq.pull()
            except Exception as exc:
                print(f"Unity GMQ scene-root stream stopped: {exc}")
                return

            result = 0
            if message is not None:
                result = self._process_unity_scene_root_message(message)

            try:
                self.unity_gmq.push(result)
            except Exception as exc:
                print(f"Failed to acknowledge Unity GMQ scene-root message: {exc}")
                return

    def _process_unity_scene_root_message(self, message):
        if message.id != UNITY_SCENE_ROOT_TRANSFORM_COMMAND_ID:
            return 0

        expected_bytes = UNITY_SCENE_ROOT_TRANSFORM_FLOAT_COUNT * np.dtype("<f4").itemsize
        if len(message.data) != expected_bytes:
            print(
                "Ignoring Unity scene-root transform with unexpected payload size "
                f"{len(message.data)} bytes; expected {expected_bytes}."
            )
            return 0

        transform = np.frombuffer(message.data, dtype="<f4").astype(np.float64).reshape(4, 4)
        try:
            self.update_scene_root_transform_unity(transform)
        except ValueError as exc:
            print(f"Ignoring invalid Unity scene-root transform: {exc}")
            return 0

        return 1

    def _read_pseudo_gripper(self):
        while not self._closed:
            data = self.client.get_next_packet()
            result = pseudo_gripper_tracking.process_frame(
                data.payload.ab,
                data.pose,
                self.tracker_state,
                track_finger=True,
            )
            if result.T_base is None:
                self._log_tracking_status("base not tracked")
                continue

            tracked_gripper_motion_mujoco = self._unity_world_transform_to_mujoco(result.T_base)
            target_hand_pose = self._tracked_motion_to_target_hand_pose_mujoco(
                tracked_gripper_motion_mujoco
            )
            now = time.monotonic()
            finger_x_offset = None
            if result.finger is not None:
                finger_x_offset = float(result.finger.x_offset)
                self.last_finger_transform_unity_world = result.T_finger.copy()
                self.last_opposing_finger_transform_unity_world = (
                    result.T_opposing_finger.copy()
                )

            if result.T_finger is not None:
                finger_transform_to_send = result.T_finger
            elif self.last_finger_transform_unity_world is not None:
                finger_transform_to_send = self.last_finger_transform_unity_world
            else:
                finger_transform_to_send = pseudo_gripper_tracking.finger_transform_from_base_transform(
                    result.T_base,
                    self.finger_x_offset_closed_m,
                )

            if result.T_opposing_finger is not None:
                opposing_finger_transform_to_send = result.T_opposing_finger
            elif self.last_opposing_finger_transform_unity_world is not None:
                opposing_finger_transform_to_send = (
                    self.last_opposing_finger_transform_unity_world
                )
            else:
                opposing_finger_transform_to_send = (
                    pseudo_gripper_tracking.opposing_finger_transform_from_base_transform(
                        result.T_base,
                        self.finger_x_offset_closed_m,
                    )
                )

            with self.lock:
                self.debug_data["pseudo_base_transform_unity_world"] = result.T_base.copy()
                self.debug_data["pseudo_finger_transform_unity_world"] = (
                    None if finger_transform_to_send is None else finger_transform_to_send.copy()
                )
                self.debug_data["pseudo_opposing_finger_transform_unity_world"] = (
                    opposing_finger_transform_to_send.copy()
                )
                self.debug_data["tracked_gripper_motion_mujoco"] = tracked_gripper_motion_mujoco
                self.debug_data["target_hand_pose_mujoco"] = target_hand_pose
                self.debug_data["finger_x_offset_m"] = finger_x_offset
                if finger_x_offset is None:
                    target_q = self._held_panda_gripper_target_q_locked(now)
                    self.debug_data["finger_tracking_held"] = target_q is not None
                else:
                    target_q = self._finger_x_offset_to_panda_q_locked(finger_x_offset, now)
                    self.debug_data["finger_tracking_held"] = False
                self.debug_data["panda_gripper_target_q"] = target_q
                self.latest_data["panda_gripper_target_q"] = target_q
                self._update_alignment_error_locked()

            self._log_tracking_status(
                "base tracked, finger tracked"
                if result.T_finger is not None
                else "base tracked, finger fallback"
            )
            if self.stream_unity_pseudo_gripper_pose:
                self._send_unity_pseudo_gripper_pose(
                    result.T_base,
                    finger_transform_to_send,
                    opposing_finger_transform_to_send,
                )

    def _log_tracking_status(self, message):
        now = time.monotonic()
        if now < self.next_tracking_status_log_time:
            return

        self.next_tracking_status_log_time = now + UNITY_PSEUDO_GRIPPER_STATUS_LOG_SECONDS
        print(f"[PseudoGripperTracking] {message}")

    def _send_unity_pseudo_gripper_pose(
        self,
        base_transform_unity_world,
        finger_transform_unity_world,
        opposing_finger_transform_unity_world,
    ):
        if self.unity_umq is None:
            return

        now = time.monotonic()
        if now < self.next_unity_pose_send_time or now < self.next_unity_pose_retry_time:
            return

        self.next_unity_pose_send_time = now + (1.0 / UNITY_PSEUDO_GRIPPER_STREAM_HZ)
        try:
            transforms = [
                np.asarray(base_transform_unity_world, dtype=np.float32).flatten(),
                np.asarray(finger_transform_unity_world, dtype=np.float32).flatten(),
            ]
            command_id = UNITY_PSEUDO_GRIPPER_TRANSFORM_COMMAND_ID
            if self.stream_unity_all_pseudo_gripper_transforms:
                transforms.append(
                    np.asarray(
                        opposing_finger_transform_unity_world,
                        dtype=np.float32,
                    ).flatten()
                )
                command_id = UNITY_PSEUDO_GRIPPER_ALL_TRANSFORMS_COMMAND_ID

            payload = np.concatenate(transforms).tobytes()
            self.unity_umq.send(
                command_id,
                payload,
                wait_for_response=UNITY_PSEUDO_GRIPPER_WAIT_FOR_RESPONSE,
            )
        except Exception as exc:
            print(f"Failed to stream pseudo-gripper pose to Unity: {exc}")
            self.next_unity_pose_retry_time = now + UNITY_PSEUDO_GRIPPER_RETRY_SECONDS

    def _tracked_base_to_target_hand_pose_mujoco(self, base_transform_unity_world):
        base_transform_mujoco = self._unity_world_transform_to_mujoco(base_transform_unity_world)
        return self._tracked_motion_to_target_hand_pose_mujoco(base_transform_mujoco)

    def _tracked_motion_to_target_hand_pose_mujoco(self, base_transform_mujoco):
        if base_transform_mujoco is None:
            return None

        if not self.tracker_output_is_reference_delta:
            return base_transform_mujoco @ self.base_to_hand_transform_mujoco

        with self.lock:
            reference_pose = self.reference_gripper_pose_mujoco
        if reference_pose is None:
            return None

        return base_transform_mujoco @ reference_pose @ self.base_to_hand_transform_mujoco

    def _unity_world_transform_to_mujoco(self, transform_unity_world):
        with self.lock:
            inverse_root = self.inverse_scene_root_transform_unity
        if inverse_root is None:
            return None

        transform_unity_world = np.asarray(transform_unity_world, dtype=np.float64)
        if transform_unity_world.shape != (4, 4) or not np.isfinite(transform_unity_world).all():
            return None

        basis = np.eye(4, dtype=np.float64)
        basis[:3, :3] = UNITY_TO_MUJOCO_ROTATION
        transform_unity_scene = inverse_root @ transform_unity_world
        return basis @ transform_unity_scene @ basis

    def set_finger_control_mode(self, mode):
        mode = self._validate_finger_control_mode(mode)
        with self.lock:
            self.finger_control_mode = mode
            self.debug_data["finger_control_mode"] = mode
            self.discrete_finger_is_open = self.finger_discrete_initial_open
            self.last_raw_panda_gripper_target_q = None
            self.last_panda_gripper_target_q = None
            self.last_panda_gripper_target_q_time = None
            self.latest_data["panda_gripper_target_q"] = None
            self.debug_data["panda_gripper_target_q"] = None
            self.debug_data["raw_panda_gripper_target_q"] = None
            self.debug_data["finger_opening_alpha"] = None
            self.debug_data["finger_tracking_held"] = False

    def _finger_x_offset_to_opening_alpha(self, finger_x_offset):
        denom = self.finger_x_offset_open_m - self.finger_x_offset_closed_m
        if abs(denom) < 1e-8:
            return 0.0

        alpha = (float(finger_x_offset) - self.finger_x_offset_closed_m) / denom
        return float(np.clip(alpha, 0.0, 1.0))

    def _finger_x_offset_to_panda_q(self, finger_x_offset):
        return float(self._finger_x_offset_to_opening_alpha(finger_x_offset) * self.panda_gripper_max_q_m)

    def _finger_x_offset_to_panda_q_locked(self, finger_x_offset, now):
        opening_alpha = self._finger_x_offset_to_opening_alpha(finger_x_offset)
        raw_q = float(opening_alpha * self.panda_gripper_max_q_m)

        if self.finger_control_mode == "continuous":
            target_q = raw_q
            if self.last_panda_gripper_target_q is not None:
                if abs(raw_q - self.last_panda_gripper_target_q) <= self.finger_q_deadband_m:
                    target_q = self.last_panda_gripper_target_q
                else:
                    smooth_alpha = self.finger_q_smoothing_alpha
                    target_q = (
                        smooth_alpha * raw_q
                        + (1.0 - smooth_alpha) * self.last_panda_gripper_target_q
                    )
        elif self.finger_control_mode == "discrete":
            if self.discrete_finger_is_open:
                if opening_alpha <= self.finger_discrete_close_alpha:
                    self.discrete_finger_is_open = False
            elif opening_alpha >= self.finger_discrete_open_alpha:
                self.discrete_finger_is_open = True

            target_q = self.panda_gripper_max_q_m if self.discrete_finger_is_open else 0.0
        else:
            raise ValueError(f"Unknown finger_control_mode: {self.finger_control_mode}")

        target_q = float(np.clip(target_q, 0.0, self.panda_gripper_max_q_m))
        self.last_raw_panda_gripper_target_q = raw_q
        self.last_panda_gripper_target_q = target_q
        self.last_panda_gripper_target_q_time = now
        self.debug_data["finger_control_mode"] = self.finger_control_mode
        self.debug_data["finger_opening_alpha"] = opening_alpha
        self.debug_data["raw_panda_gripper_target_q"] = raw_q
        return target_q

    def _held_panda_gripper_target_q_locked(self, now):
        if self.last_panda_gripper_target_q is None or self.last_panda_gripper_target_q_time is None:
            self.debug_data["finger_opening_alpha"] = None
            self.debug_data["raw_panda_gripper_target_q"] = None
            return None

        age = now - self.last_panda_gripper_target_q_time
        if age <= self.finger_hold_last_seconds:
            return self.last_panda_gripper_target_q

        self.debug_data["finger_opening_alpha"] = None
        self.debug_data["raw_panda_gripper_target_q"] = None
        return None

    def _update_alignment_error_locked(self):
        adapter_pose = self.debug_data["adapter_pose_mujoco"]
        target_pose = self.debug_data["target_hand_pose_mujoco"]
        if adapter_pose is None or target_pose is None:
            self.debug_data["alignment_error_mujoco"] = None
            self.debug_data["rotation_error_mujoco"] = None
            return

        self.debug_data["alignment_error_mujoco"] = target_pose[:3, 3] - adapter_pose[:3, 3]
        rotation_error = target_pose[:3, :3] @ adapter_pose[:3, :3].T
        self.debug_data["rotation_error_mujoco"] = R.from_matrix(rotation_error).as_rotvec()

    def _capture_reference_gripper_pose_if_needed_locked(self, transform):
        if self.reference_gripper_pose_mujoco is not None:
            return

        self.reference_gripper_pose_mujoco = transform.copy()
        self.debug_data["reference_gripper_pose_mujoco"] = transform.copy()

    @staticmethod
    def _validate_finger_control_mode(mode):
        mode = str(mode).strip().lower()
        if mode not in ("continuous", "discrete"):
            raise ValueError("finger_control_mode must be 'continuous' or 'discrete'")
        return mode

    @staticmethod
    def _validate_unit_interval(value, name):
        value = float(value)
        if not np.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError(f"{name} must be finite and in [0, 1]")
        return value

    @staticmethod
    def _validate_nonnegative_float(value, name):
        value = float(value)
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be a nonnegative finite scalar")
        return value

    def _compute_alignment_action_locked(self):
        action = np.zeros(6, dtype=np.float32)
        alignment_error = self.debug_data["alignment_error_mujoco"]
        rotation_error = self.debug_data["rotation_error_mujoco"]
        rotation_action_from_world = self.mujoco_world_to_action_frame_transform[:3, :3]

        if alignment_error is not None and np.isfinite(alignment_error).all():
            error_action_frame = rotation_action_from_world @ np.asarray(alignment_error, dtype=np.float64)
            if np.linalg.norm(error_action_frame) > self.alignment_deadband_m:
                translation_action = (
                    self.position_gain
                    * error_action_frame
                    / max(self.action_position_scale, 1e-8)
                )
                action[:3] = np.clip(
                    translation_action,
                    -self.max_translation_action,
                    self.max_translation_action,
                ).astype(np.float32)

        if rotation_error is not None and np.isfinite(rotation_error).all():
            rotation_error_action_frame = rotation_action_from_world @ np.asarray(rotation_error, dtype=np.float64)
            if np.linalg.norm(rotation_error_action_frame) > self.rotation_deadband_rad:
                rotation_action = (
                    self.rotation_gain
                    * rotation_error_action_frame
                    / max(self.action_rotation_scale, 1e-8)
                )
                action[3:6] = np.clip(
                    rotation_action,
                    -self.max_rotation_action,
                    self.max_rotation_action,
                ).astype(np.float32)

        return action

    @staticmethod
    def _make_transform(rotation, translation):
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
        transform[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
        return transform

    @staticmethod
    def _copy_array_or_none(value):
        if value is None:
            return None
        return np.asarray(value, dtype=np.float64).copy()


class SpaceMouseExpertOriginal:
    """
    This class provides an interface to the SpaceMouse.
    It continuously reads the SpaceMouse state and provides
    a "get_action" method to get the latest action and button state.
    """

    def __init__(self):
        pyspacemouse.open()

        # Use a thread on Windows so the pyspacemouse device objects do not need
        # to be pickled for Windows process spawn.
        self.latest_data = {}
        self.latest_data["action"] = [0.0] * 6  # Using lists for compatibility
        self.latest_data["buttons"] = [0, 0, 0, 0]

        # Start a background reader for the SpaceMouse state.
        self._closed = False
        self.thread = threading.Thread(target=self._read_spacemouse, daemon=True)
        self.thread.start()

    def _read_spacemouse(self):
        while not self._closed:
            state = pyspacemouse.read_all()
            if state is None:
                continue
            action = [0.0] * 6
            buttons = [0, 0, 0, 0]

            if len(state) == 2:
                action = [
                    -state[0].y, state[0].x, state[0].z,
                    -state[0].roll, -state[0].pitch, -state[0].yaw,
                    -state[1].y, state[1].x, state[1].z,
                    -state[1].roll, -state[1].pitch, -state[1].yaw
                ]
                buttons = state[0].buttons + state[1].buttons
            elif len(state) == 1:
                action = [
                    -state[0].y, state[0].x, state[0].z,
                    -state[0].roll, -state[0].pitch, -state[0].yaw
                ]
                buttons = state[0].buttons

            # Update the shared state
            self.latest_data["action"] = action
            self.latest_data["buttons"] = buttons

    def get_action(self) -> Tuple[np.ndarray, list]:
        """Returns the latest action and button state of the SpaceMouse."""
        action = self.latest_data["action"]
        buttons = self.latest_data["buttons"]
        return np.array(action), buttons
    
    def close(self):
        self._closed = True
        pyspacemouse.close()
