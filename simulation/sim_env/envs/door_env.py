from __future__ import annotations

from typing import Literal

from sim_env.configs.door_env_cfg import DoorEnvConfig
from sim_env.envs.robosuite_base_env import RobosuiteBaseEnv
import numpy as np

class PandaDoorGymEnv(RobosuiteBaseEnv):
    def __init__(
        self,
        config: DoorEnvConfig = DoorEnvConfig,
        fake_env: bool = False,
        render_mode: Literal["rgb_array", "human"] = "rgb_array",
        save_video: bool = False,
        video_path: str = "./videos",
    ):
        super().__init__(config, fake_env, render_mode, save_video, video_path)


class PandaDoorGymEnvRG(PandaDoorGymEnv):
    def step(self, action_dict: dict):
        return super().step(action_dict["action"])