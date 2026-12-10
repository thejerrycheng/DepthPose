"""Stack as used for the UMI / HumanEgo demos (``stack_umi`` recordings)."""

from sim_env.configs.lift_env_cfg import LiftEnvConfig
from sim_env.configs.stack_env_cfg import StackEnvConfig


class StackUmiEnvConfig(StackEnvConfig):

    ACTION_SCALE = LiftEnvConfig.ACTION_SCALE.copy()
    ABS_POSE_LIMIT_HIGH = StackEnvConfig.ABS_POSE_LIMIT_HIGH.copy()
    ABS_POSE_LIMIT_HIGH[2] = StackEnvConfig.TABLE_HEIGHT + 0.5 - StackEnvConfig.Z_OFFSET
    GRIPPER = "PandaGripper"
    INITIAL_GRIPPER_OPEN = True
    CONTINUOUS_GRIPPER_ACTION = True
    ROBOT_INITIALIZATION_NOISE = "default"
    LOCK_FIRST_RESET_ROBOT_JOINTS = False
    ROBOT_INITIAL_QPOS = None
    MAX_EPISODE_LENGTH = 500
    SUCCESS_HOLD_STEPS: int = 15

    DEFER_CAMERA_ACQUISITION = True
    REDUCED_POLICY_CAMERA_RENDERING = True
    POLICY_CAMERA_RENDER_SIZE_MAP = {
        "wrist_1": (160, 120),
        "side_policy_256": (320, 240),
        "humanego_static": (320, 240),
    }
    HUMAN_EGO_IMAGE_KEY = "humanego_static"
    HUMAN_EGO_CAMERA_NAME = "agentview"
    REALSENSE_CAMERAS = [*StackEnvConfig.REALSENSE_CAMERAS, HUMAN_EGO_IMAGE_KEY]
    CAMERA_NAME_MAP = {
        **StackEnvConfig.CAMERA_NAME_MAP,
        HUMAN_EGO_IMAGE_KEY: HUMAN_EGO_CAMERA_NAME,
    }
    CAMERA_SIZE_MAP = {
        **StackEnvConfig.CAMERA_SIZE_MAP,
        HUMAN_EGO_IMAGE_KEY: (240, 320),
    }
    IMAGE_CROP = {
        **StackEnvConfig.IMAGE_CROP,
        HUMAN_EGO_IMAGE_KEY: lambda image: image,
    }
