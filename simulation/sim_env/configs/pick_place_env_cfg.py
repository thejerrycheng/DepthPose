import numpy as np

from sim_env.configs.default_robosuite_cfg import DefaultRobosuiteConfig


class PickPlaceEnvConfig(DefaultRobosuiteConfig):

    ENV_NAME: str = "PickPlace"
    # One object, randomly placed in bin 1, to be placed in its compartment of bin 2.
    SINGLE_OBJECT_MODE: int = 2
    OBJECT_TYPE: str = "bread"  # "milk", "bread", "cereal", or "can"

    # Static RGB camera for HumanEgo (same key, camera, and size as Lift).
    HUMAN_EGO_IMAGE_KEY = "humanego_static"
    HUMAN_EGO_CAMERA_NAME = "agentview"
    REALSENSE_CAMERAS = [*DefaultRobosuiteConfig.REALSENSE_CAMERAS, HUMAN_EGO_IMAGE_KEY]
    CAMERA_NAME_MAP = {
        **DefaultRobosuiteConfig.CAMERA_NAME_MAP,
        HUMAN_EGO_IMAGE_KEY: HUMAN_EGO_CAMERA_NAME,
    }
    CAMERA_SIZE_MAP = {
        **DefaultRobosuiteConfig.CAMERA_SIZE_MAP,
        HUMAN_EGO_IMAGE_KEY: (240, 320),
    }
    DEFER_CAMERA_ACQUISITION: bool = True
    REDUCED_POLICY_CAMERA_RENDERING: bool = True
    POLICY_CAMERA_RENDER_SIZE_MAP = {
        "wrist_1": (160, 120),
        "side_policy_256": (320, 240),
        HUMAN_EGO_IMAGE_KEY: (320, 240),
    }
    IMAGE_CROP = {
        "wrist_1": lambda image: image,
        "side_policy_256": lambda image: image,
        HUMAN_EGO_IMAGE_KEY: lambda image: image,
    }

    ROBOT_INITIALIZATION_NOISE = "default"
    LOCK_FIRST_RESET_ROBOT_JOINTS: bool = False
    ROBOT_INITIAL_QPOS = None

    GRIPPER: str = "PandaGripper"
    INITIAL_GRIPPER_OPEN: bool = True
    CONTINUOUS_GRIPPER_ACTION: bool = True
    ACTION_SCALE = np.array([1, 1, 1])
    MAX_EPISODE_LENGTH: int = 600  # 20 s at 30 Hz
    SUCCESS_HOLD_STEPS: int = 15

    # PickPlace geometry (world frame): robot base at (-0.5, -0.1, 0.912), bin 1 centred
    # at (0.1, -0.25, 0.8), bin 2 at (0.1, 0.28, 0.8). Safety box is in the robot base frame.
    BINS_CENTER_X = 0.6        # bin x centre in base frame (0.1 world + 0.5)
    BINS_CENTER_Y = 0.115      # midway between bins in base frame (0.015 world + 0.1)
    Z_OFFSET = 0.912           # robot base z in world frame
    TABLE_HEIGHT = 0.8         # bin floor height in world frame

    XY_RANGE = 1.0
    RX_RY_RANGE = 1.5

    ABS_POSE_LIMIT_LOW = np.array([
        BINS_CENTER_X - XY_RANGE,
        BINS_CENTER_Y - XY_RANGE,
        TABLE_HEIGHT + 0.015 - Z_OFFSET,  # just above the bin floor
        np.pi - RX_RY_RANGE,
        -RX_RY_RANGE,
        -np.pi,
    ])
    ABS_POSE_LIMIT_HIGH = np.array([
        BINS_CENTER_X + XY_RANGE,
        BINS_CENTER_Y + XY_RANGE,
        TABLE_HEIGHT + 0.5 - Z_OFFSET,
        np.pi + RX_RY_RANGE,
        RX_RY_RANGE,
        np.pi,
    ])
