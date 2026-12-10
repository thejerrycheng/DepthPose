from __future__ import annotations

from typing import Literal

from sim_env.configs.wipe_env_cfg import WipeEnvConfig
from sim_env.envs.robosuite_base_env import RobosuiteBaseEnv
import numpy as np

class PandaWipeGymEnv(RobosuiteBaseEnv):
    def __init__(
        self,
        config: WipeEnvConfig = WipeEnvConfig,
        fake_env: bool = False,
        render_mode: Literal["rgb_array", "human"] = "rgb_array",
        save_video: bool = False,
        video_path: str = "./videos",
    ):
        super().__init__(config, fake_env, render_mode, save_video, video_path)


class PandaWipeGymEnvRG(PandaWipeGymEnv):
    def step(self, action_dict: dict):
        return super().step(action_dict["action"])