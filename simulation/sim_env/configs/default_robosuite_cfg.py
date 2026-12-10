import numpy as np
from sim_env.configs.default_env_cfg import DefaultEnvConfig

class DefaultRobosuiteConfig(DefaultEnvConfig):
    MAX_EPISODE_LENGTH: int = 150
    IMAGE_OBS: bool = True
    DEFER_CAMERA_ACQUISITION: bool = False
    SEED: int = 0

    ENV_NAME: str = None
    ROBOT: str = "Panda"
    # Preserve robosuite's task default unless a task explicitly overrides it.
    ROBOT_INITIALIZATION_NOISE = "default"
    # When enabled, the first user-visible reset samples the configured noise
    # once and reuses that exact joint vector on all later resets.
    LOCK_FIRST_RESET_ROBOT_JOINTS: bool = False
    GRIPPER: str = "Robotiq85Gripper"
    GRIPPER_IS_ACTIVE: bool = True
    INITIAL_GRIPPER_OPEN: bool = True
    # If true, action[6] is an absolute finger target: -1 closed, +1 open.
    # The default remains binary so existing non-Lift tasks do not change.
    CONTINUOUS_GRIPPER_ACTION: bool = False
    CONTROLLER: str = "BASIC"
    CONTROL_FREQ: int = 30 #10
    RENDER_CAMERA: list[str] = ["robot0_robotview", "robot0_eye_in_hand"]
    DESKTOP_RENDER_CAMERA: str = "frontview"
    DESKTOP_RENDER_SIZE: tuple[int, int] = (640, 480)
    RENDER_CAMERA_SIZE: tuple[int, int] = (640, 480)
    # Optional per-policy-camera source render sizes in (width, height) order.
    # Cameras not listed here continue to use RENDER_CAMERA_SIZE.
    REDUCED_POLICY_CAMERA_RENDERING: bool = False
    POLICY_CAMERA_RENDER_SIZE_MAP: dict[str, tuple[int, int]] = {}
    RENDERER: str = "mujoco"

    REWARD_SHAPING: bool = False
    reward_pos: float = 10.0
    reward_neg: float = -0.05

    REALSENSE_CAMERAS = ["wrist_1", "side_policy_256"]
    CAMERA_NAME_MAP = {
        "wrist_1": "robot0_eye_in_hand",
        "side_policy_256": "robot0_robotview",
    }
    CAMERA_SIZE_MAP = {
        "wrist_1": (128, 128),
        "side_policy_256": (256, 256),
    }

    # we will try without cropping first (can maximum crop a bit of white table on the bottom of side camera)
    IMAGE_CROP = {
        "wrist_1": lambda image: image,
        "side_policy_256": lambda image: image
    }

    ACTION_SCALE = np.array([0.05, 0.06, 1])
    ABS_POSE_LIMIT_LOW = -np.inf * np.ones((6,))
    ABS_POSE_LIMIT_HIGH = np.inf * np.ones((6,))
    COMPLIANCE_PARAM = {}
    SLEEP: bool = True
