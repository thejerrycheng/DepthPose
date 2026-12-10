import numpy as np

from sim_env.configs.default_robosuite_cfg import DefaultRobosuiteConfig


def _crop_side_policy_image(image):
    """Preserve the original 640x480 crop as proportions of the source image."""
    height, width = image.shape[:2]
    crop_bottom = round(height * 280 / 480)
    crop_left = round(width * 170 / 640)
    crop_right = round(width * 560 / 640)
    return image[:crop_bottom, crop_left:crop_right, :]


def lift_cube_placement_spec(config):
    """Return fixed/jitter sampler arguments, or None for legacy random Lift."""
    mode = config.CUBE_PLACEMENT_MODE
    if mode not in ("fixed", "jitter", "random"):
        raise ValueError(f"Unknown Lift cube placement mode: {mode!r}")
    if mode == "random":
        return None

    center = np.asarray(config.CUBE_PLACEMENT_XY_M, dtype=np.float64)
    yaw = float(config.CUBE_PLACEMENT_YAW_RAD)
    xy_jitter = float(config.CUBE_JITTER_XY_M) if mode == "jitter" else 0.0
    yaw_jitter = float(config.CUBE_JITTER_YAW_RAD) if mode == "jitter" else 0.0
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("CUBE_PLACEMENT_XY_M must be two finite table-relative coordinates")
    if not np.isfinite([yaw, xy_jitter, yaw_jitter]).all() or xy_jitter < 0 or yaw_jitter < 0:
        raise ValueError("Lift cube yaw and jitter widths must be finite and nonnegative")
    if np.any(np.abs(center) + xy_jitter > 0.35):
        raise ValueError("Lift cube placement must stay within 0.35 m of the table center")

    return {
        "x_range": (center[0] - xy_jitter, center[0] + xy_jitter),
        "y_range": (center[1] - xy_jitter, center[1] + xy_jitter),
        "rotation": yaw if mode == "fixed" else (yaw - yaw_jitter, yaw + yaw_jitter),
        "ensure_object_boundary_in_range": False,
        "ensure_valid_placement": True,
        "reference_pos": (0.0, 0.0, float(config.TABLE_HEIGHT)),
        "z_offset": 0.01,
    }


class LiftEnvConfig(DefaultRobosuiteConfig):
    ENV_NAME: str = "Lift"
    # The HumanEgo image stream is a separate, world-fixed MuJoCo camera. Keep
    # the existing robotview / wrist streams intact for current BC workflows.
    # Camera_SIZE_MAP is (height, width); renderer sizes are (width, height).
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
    # Sample robosuite's seeded joint epsilon on the first reset, then keep that
    # exact Panda configuration for every later demonstration / rollout.
    # ROBOT_INITIALIZATION_NOISE = "default"

    #added to match the training data
    ROBOT_INITIALIZATION_NOISE = {                                                          
       "magnitude": 0.05,                                                                  
       "type": "uniform",                                                                  
    }      
    ROBOT_INITIAL_QPOS_CENTER = (                                                           
        0.00456088003679982,                                                                
        0.19007934019471648,                                                                
        -0.0142259582322931,                                                                
        -2.6649205325500893,                                                                
        0.014327757530639949,                                                               
        2.926789036800131,                                                                  
        0.7810716705174943,                                                                 
    )                        
    
    LOCK_FIRST_RESET_ROBOT_JOINTS: bool = True
    # The base Lift environment retains robosuite's random placement by default.
    # HumanEgo demonstration collection overrides this to "fixed" unless asked
    # for a varied placement; rollout restores the setting from demo metadata.
    CUBE_PLACEMENT_MODE: str = "random"  # fixed, jitter, or random
    CUBE_PLACEMENT_XY_M: tuple[float, float] = (0.0, 0.0)
    CUBE_PLACEMENT_YAW_RAD: float = 0.0
    CUBE_JITTER_XY_M: float = 0.005
    CUBE_JITTER_YAW_RAD: float = np.deg2rad(10.0)
    ROBOT_INITIAL_QPOS = None  # Optional exact 7-joint start from demo metadata.
    DEFER_CAMERA_ACQUISITION: bool = True
    REDUCED_POLICY_CAMERA_RENDERING: bool = True
    POLICY_CAMERA_RENDER_SIZE_MAP = {
        "wrist_1": (160, 120),
        "side_policy_256": (320, 240),
        HUMAN_EGO_IMAGE_KEY: (320, 240),
    }
    GRIPPER: str = "PandaGripper"
    MAX_EPISODE_LENGTH: int = 500
    # Absolute world-space cube-center height; success uses a strict > comparison.
    LIFT_SUCCESS_HEIGHT_M: float = 1.0
    INITIAL_GRIPPER_OPEN: bool = True
    CONTINUOUS_GRIPPER_ACTION: bool = True
    ACTION_SCALE = np.array([1, 1, 1])

    # ABS_POSE_LIMIT numbers are in base frame
    TABLE_X = 0.56 #in base frame
    Z_OFFSET = 0.912 # robot base z position in world frame 
    TABLE_HEIGHT = 0.8 #table is located at [0.0, 0.0, 0.8] in world frame
    
    XY_RANGE = 1.0
    RX_RY_RANGE = 1.5

    ABS_POSE_LIMIT_LOW = np.array([
        TABLE_X - XY_RANGE,    # x
        -XY_RANGE,    # y  
        TABLE_HEIGHT + 0.015 - Z_OFFSET,  # z (just above table)
        np.pi-RX_RY_RANGE,     # rx (roll)
        -RX_RY_RANGE,     # ry (pitch)
        -np.pi,   # rz (yaw - allow full rotation)
    ])
    
    ABS_POSE_LIMIT_HIGH = np.array([
        TABLE_X + XY_RANGE,
        XY_RANGE,
        TABLE_HEIGHT + 0.5 - Z_OFFSET,
        np.pi+RX_RY_RANGE,
        RX_RY_RANGE,
        np.pi,
    ])

    IMAGE_CROP = {
        "wrist_1": lambda image: image,
        "side_policy_256": _crop_side_policy_image,
        HUMAN_EGO_IMAGE_KEY: lambda image: image,
    }


