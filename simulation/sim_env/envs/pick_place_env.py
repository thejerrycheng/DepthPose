from __future__ import annotations

from typing import Literal

import numpy as np

from sim_env.configs.pick_place_env_cfg import PickPlaceEnvConfig
from sim_env.envs.robosuite_base_env import RobosuiteBaseEnv


class PandaPickPlaceGymEnv(RobosuiteBaseEnv):
    """Single-object PickPlace: move OBJECT_TYPE from bin 1 into its compartment of bin 2."""

    def __init__(
        self,
        config: PickPlaceEnvConfig = PickPlaceEnvConfig,
        fake_env: bool = False,
        render_mode: Literal["rgb_array", "human"] = "rgb_array",
        save_video: bool = False,
        video_path: str = "./videos",
    ):
        self._success_streak = 0
        self._in_bin = False
        super().__init__(config, fake_env, render_mode, save_video, video_path,
                        single_object_mode=config.SINGLE_OBJECT_MODE,
                        object_type=config.OBJECT_TYPE,
        )

    # ---------------- Task object and target ----------------
    @property
    def object_name(self) -> str:
        """robosuite name of the active object, e.g. "Bread"."""
        return self._env.objects[self._env.object_id].name

    @property
    def object_body_id(self) -> int:
        return int(self._env.obj_body_id[self.object_name])

    def get_object_position_world(self) -> np.ndarray:
        return np.asarray(self._env.sim.data.body_xpos[self.object_body_id], dtype=np.float64).copy()

    def get_target_pose_world(self) -> np.ndarray:
        """Pose [x, y, z, qx, qy, qz, qw] of robosuite's visual target marker for the object
        (e.g. "VisualBread"): the object's resting pose in its bin-2 compartment."""
        body_id = self._env.obj_body_id["Visual" + self.object_name]
        data = self._env.sim.data
        quat_wxyz = np.asarray(data.body_xquat[body_id], dtype=np.float64)
        return np.concatenate([
            np.asarray(data.body_xpos[body_id], dtype=np.float64),
            quat_wxyz[[1, 2, 3, 0]],
        ])

    def get_target_position_world(self) -> np.ndarray:
        return self.get_target_pose_world()[:3]

    # ---------------- Success ----------------
    def _check_success(self, info) -> bool:
        """robosuite's PickPlace criterion, checked every step: the object centre is inside its
        bin-2 compartment, less than 10 cm above the bin floor, and the gripper has released it
        (end effector more than ~7 cm from the object centre). The episode only ends once this
        has held for SUCCESS_HOLD_STEPS + 1 consecutive steps (see step())."""
        self._in_bin = bool(self._env._check_success())
        self._success_streak = self._success_streak + 1 if self._in_bin else 0
        return self._in_bin

    def step(self, action):
        obs, reward, _done, truncated, info = super().step(action)
        info["pick_place_in_bin_succeed"] = int(self._in_bin)
        info["pick_place_success_streak"] = int(self._success_streak)
        done = bool(
            self.curr_path_length >= self.config.MAX_EPISODE_LENGTH
            or self._success_streak >= self.config.SUCCESS_HOLD_STEPS + 1
        )
        return obs, reward, done, truncated, info

    # ---------------- Reset ----------------
    def _reset_env(self):
        self._success_streak = 0
        self._in_bin = False
        self._env.reset()
        while self._get_tcp_pose(frame="base")[2] > self.config.ABS_POSE_LIMIT_HIGH[2]:
            self._env.reset()


class PandaPickPlaceGymEnvRG(PandaPickPlaceGymEnv):
    def step(self, action_dict: dict):
        # Keep the teleop gripper target (continuous Panda gripper), as in the Lift env.
        if "panda_gripper_target_q" in action_dict:
            return super().step(action_dict)
        return super().step(action_dict["action"])
