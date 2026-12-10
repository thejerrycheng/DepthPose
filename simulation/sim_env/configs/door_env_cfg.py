import numpy as np

from sim_env.configs.default_robosuite_cfg import DefaultRobosuiteConfig

class DoorEnvConfig(DefaultRobosuiteConfig): #this one is super hard to control with the space mouse
    MAX_EPISODE_LENGTH: int = 500
    ENV_NAME: str = "Door"
    ACTION_SCALE = np.array([0.05, 0.1, 1])

