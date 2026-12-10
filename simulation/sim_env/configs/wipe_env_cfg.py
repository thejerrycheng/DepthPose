import numpy as np

from sim_env.configs.default_robosuite_cfg import DefaultRobosuiteConfig

class WipeEnvConfig(DefaultRobosuiteConfig):
    MAX_EPISODE_LENGTH: int = 1000
    ENV_NAME: str = "Wipe"
    ACTION_SCALE = np.array([0.05, 0.1, 1])
    GRIPPER: str = "WipingGripper"
    GRIPPER_IS_ACTIVE: bool = False

    RX_RY_RANGE = 0.05

    ABS_POSE_LIMIT_LOW = np.array([
        -np.inf,    # x
        -np.inf,    # y  
        -np.inf,  # z (just above table)
        np.pi-RX_RY_RANGE,     # rx (roll)
        -RX_RY_RANGE,     # ry (pitch)
        -np.pi,   # rz (yaw - allow full rotation)
    ])
    
    ABS_POSE_LIMIT_HIGH = np.array([
        np.inf,
        np.inf,
        np.inf,
        np.pi+RX_RY_RANGE,     # rx (roll)
        RX_RY_RANGE,     # ry (pitch)
        np.pi,   # rz (yaw - allow full rotation)
    ])
