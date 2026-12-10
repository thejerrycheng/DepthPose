import numpy as np

from sim_env.configs.default_robosuite_cfg import DefaultRobosuiteConfig


class NutAssemblyEnvConfig(DefaultRobosuiteConfig):

    ENV_NAME: str = "NutAssembly"
    SINGLE_OBJECT_MODE: int = 2
    NUT_TYPE: str = "square"  # "square" (goes on peg1) or "round" (goes on peg2)
    OBJECT_PLACEMENT_MODE: str = "robosuite_default"
    SQUARE_NUT_PLACEMENT: dict | None = None  # {"x_range_m", "y_range_m", "yaw_range_rad"}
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

    TABLE_X = 0.56             
    TABLE_Y = 0.0
    Z_OFFSET = 0.912           
    TABLE_HEIGHT = 0.82       

    XY_RANGE = 1.0
    RX_RY_RANGE = 1.5

    ABS_POSE_LIMIT_LOW = np.array([
        TABLE_X - XY_RANGE,
        TABLE_Y - XY_RANGE,
        TABLE_HEIGHT + 0.005 - Z_OFFSET,  # just above the table
        np.pi - RX_RY_RANGE,
        -RX_RY_RANGE,
        -np.pi,
    ])
    ABS_POSE_LIMIT_HIGH = np.array([
        TABLE_X + XY_RANGE,
        TABLE_Y + XY_RANGE,
        TABLE_HEIGHT + 0.5 - Z_OFFSET,
        np.pi + RX_RY_RANGE,
        RX_RY_RANGE,
        np.pi,
    ])
