import numpy as np

from sim_env.configs.default_robosuite_cfg import DefaultRobosuiteConfig


class StackEnvConfig(DefaultRobosuiteConfig):
    ENV_NAME: str = "Stack"
    MAX_EPISODE_LENGTH: int = 150

    # ABS_POSE_LIMIT numbers are in base frame
    TABLE_X = 0.56 #in base frame
    Z_OFFSET = 0.912 # robot base z position in world frame 
    TABLE_HEIGHT = 0.8 #table is located at [0.0, 0.0, 0.8] in world frame
    
    XY_RANGE = 0.1
    RX_RY_RANGE = 0.2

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
        TABLE_HEIGHT + 0.2 - Z_OFFSET, #TABLE_HEIGHT + 0.25 - Z_OFFSET, #then 0.2
        np.pi+RX_RY_RANGE,
        RX_RY_RANGE,
        np.pi,
    ])

    IMAGE_CROP = {
        "wrist_1": lambda image: image,
        "side_policy_256": lambda image: image[:-200, 170:-80, :]
    }

