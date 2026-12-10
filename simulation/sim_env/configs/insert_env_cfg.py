import numpy as np
from sim_env.configs.default_env_cfg import DefaultEnvConfig

class InsertPegEnvConfig(DefaultEnvConfig):
    """Set the configuration for FrankaEnv."""
    MAX_EPISODE_LENGTH: int = 100 #100
    IMAGE_OBS: bool = True
    # IMAGE_CROP = {}
    REALSENSE_CAMERAS = ["wrist_1", "side_policy_256"]
    IMAGE_CROP = {"wrist_1": lambda image: image[140:, 150:-150, :],
                  "side_policy_256": lambda image: image[40:-250, 300:-150, :]} #TODO: change crop
                  # "wrist1": lambda image: image[:-10, 50:, :],
                  # "wrist2": lambda image: image[10:, :-50, :]}
                  # "front": lambda image: image[70:-10, 45:-45, :]}
    SEED: int = 0
    CONTROLS_DT: float = 0.1 #0.02
    PHYSICS_DT: float = 0.001 #0.002
    TARGET_POSE_PEG = np.array([
            0.5,
            0,
            # 0.09,
            0.100,
            np.pi,
            0,
            0
    ])

    TARGET_POSE = np.array(
        [
            0.5,
            0,
            # 0.09 + 0.025,
            0.100 + 0.015,
            np.pi,
            0,
            0,
        ]
    )
    RESET_POSE = TARGET_POSE + np.array([0.0, 0.0, 0.1, 0.0, 0.0, 0.0])
    REWARD_THRESHOLD = np.array([0.01, 0.01, 0.01, 0.2, 0.2, 0.2]) #TODO
    ACTION_SCALE = np.array([0.02, 0.1, 1])  #peg_env/config: 0.02, 0.1, 1; pcb_env/config: 0.02, 0.2, 1
                                             #ram_insertion: 0.01, 0.06, 1
    RANDOM_RESET: bool = True
    RANDOM_XY_RANGE: float = 0.05 #0.05
    RANDOM_RZ_RANGE: float = np.pi / 6
    ABS_POSE_LIMIT_LOW = np.array(
        [
            TARGET_POSE[0] - RANDOM_XY_RANGE,
            TARGET_POSE[1] - RANDOM_XY_RANGE,
            TARGET_POSE[2],  #TODO
            TARGET_POSE[3] - 0.01,
            TARGET_POSE[4] - 0.01,
            TARGET_POSE[5] - RANDOM_RZ_RANGE,
        ]
    )
    ABS_POSE_LIMIT_HIGH = np.array(
        [
            TARGET_POSE[0] + RANDOM_XY_RANGE,
            TARGET_POSE[1] + RANDOM_XY_RANGE,
            TARGET_POSE[2] + 0.1,
            TARGET_POSE[3] + 0.01,
            TARGET_POSE[4] + 0.01,
            TARGET_POSE[5] + RANDOM_RZ_RANGE,
        ]
    )

    COMPLIANCE_PARAM = {
        "translational_stiffness": 2000, #2000
        "translational_damping": 89, #89, #89 # 2 * sqrt(translational_damping)
        "rotational_stiffness": 150, #150
        "rotational_damping": 7,
        "translational_Ki": 0,
        "translational_clip_x": 0.0075, #0.0075, #TODO, maybe play with this value later
        "translational_clip_y": 0.0075, #0.0016,
        "translational_clip_z": 0.01, #0.0055,
        "translational_clip_neg_x": 0.0075, #0.002,
        "translational_clip_neg_y": 0.0075, #0.0016,
        "translational_clip_neg_z": 0.01, #0.005,
        "rotational_clip_x": 0.02, #0.01, #need to be increased if we increase bounds
        "rotational_clip_y": 0.02, #0.025, #need to be increased if we increase bounds
        "rotational_clip_z": 0.04, #0.005,
        "rotational_clip_neg_x": 0.02, #0.01, #need to be increased if we increase bounds
        "rotational_clip_neg_y": 0.02, #0.025, #need to be increased if we increase bounds
        "rotational_clip_neg_z": 0.04, #0.005,
        "rotational_Ki": 0,
    }

    CONTROLLER_TYPE: str = "impedance" # impedance, inv_dyn_pd
    CLIP_ERR: bool = True #only for impedance controller 

    SLEEP: bool = True

    # IK parameters
    SOLVER: str = "quadprog"
    POS_THRESHOLD: float = 1e-4
    ORI_THRESHOLD: float = 1e-4
    MAX_ITERS: int = 200

