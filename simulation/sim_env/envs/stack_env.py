from __future__ import annotations

from typing import Literal

from sim_env.configs.stack_env_cfg import StackEnvConfig
from sim_env.envs.robosuite_base_env import RobosuiteBaseEnv
import numpy as np

import robosuite.utils.transform_utils as T
from sim_env.configs.stack_umi_env_cfg import StackUmiEnvConfig
from franka_env.envs.wrappers import Quat2EulerWrapper
from serl_launcher.wrappers.chunking import ChunkingWrapper
from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper
from sim_env.envs.modified_wrappers import KeyboardInterventionRG, RelativeFrameRG

class PandaStackGymEnv(RobosuiteBaseEnv):
    def __init__(
        self,
        config: StackEnvConfig = StackEnvConfig,
        fake_env: bool = False,
        render_mode: Literal["rgb_array", "human"] = "rgb_array",
        save_video: bool = False,
        video_path: str = "./videos",
    ):
        super().__init__(config, fake_env, render_mode, save_video, video_path)
    
    def _change_camera_pose(self):
        cam_name = "robot0_robotview"
        cam_id = self._env.sim.model.camera_name2id(cam_name)

        self._env.sim.model.cam_pos[cam_id] = [0.0, 0.3, 0.25]
        euler_angles = [-0.6108652382, -0.872664626, -2.25551553]

        rot_mat = T.euler2mat(euler_angles)
        quat_xyzw = T.mat2quat(rot_mat)
        quat_wxyz = T.convert_quat(quat_xyzw, to="wxyz")
        self._env.sim.model.cam_quat[cam_id] = quat_wxyz
    
    def _reset_env(self):
        self._env.reset()
        while self._get_tcp_pose(frame="base")[2] > self.config.ABS_POSE_LIMIT_HIGH[2]:
            self._env.reset()


class PandaStackUmiGymEnv(RobosuiteBaseEnv):
    def __init__(
        self,
        config=None,
        fake_env: bool = False,
        render_mode: Literal["rgb_array", "human"] = "rgb_array",
        save_video: bool = False,
        video_path: str = "./videos",
    ):

        self._success_streak = 0
        self._stacked = False
        super().__init__(config or StackUmiEnvConfig, fake_env, render_mode, save_video, video_path)

    # ---------------- Task objects ----------------
    @property
    def object_body_id(self) -> int:
        """Cube A, the cube that is picked up and stacked (HumanEgo anchor object)."""
        return int(self._env.cubeA_body_id)

    @property
    def target_body_id(self) -> int:
        """Cube B, the cube it is stacked on (HumanEgo other object)."""
        return int(self._env.cubeB_body_id)

    def get_object_position_world(self) -> np.ndarray:
        return np.asarray(self._env.sim.data.body_xpos[self.object_body_id], dtype=np.float64).copy()

    def get_target_pose_world(self) -> np.ndarray:
        """Cube B pose [x, y, z, qx, qy, qz, qw] in the world frame."""
        data = self._env.sim.data
        quat_wxyz = np.asarray(data.body_xquat[self.target_body_id], dtype=np.float64)
        return np.concatenate([
            np.asarray(data.body_xpos[self.target_body_id], dtype=np.float64),
            quat_wxyz[[1, 2, 3, 0]],
        ])

    def get_target_position_world(self) -> np.ndarray:
        return self.get_target_pose_world()[:3]

    # ---------------- Success ----------------
    def _check_success(self, info) -> bool:
        self._stacked = bool(self._env._check_success())
        self._success_streak = self._success_streak + 1 if self._stacked else 0
        return self._stacked

    def step(self, action):
        obs, reward, _done, truncated, info = super().step(action)
        info["stack_succeed"] = int(self._stacked)
        info["stack_success_streak"] = int(self._success_streak)
        done = bool(
            self.curr_path_length >= self.config.MAX_EPISODE_LENGTH
            or self._success_streak >= self.config.SUCCESS_HOLD_STEPS + 1
        )
        return obs, reward, done, truncated, info

    # ---------------- Reset ----------------
    def _reset_env(self):
        self._success_streak = 0
        self._stacked = False
        self._env.reset()
        while self._get_tcp_pose(frame="base")[2] > self.config.ABS_POSE_LIMIT_HIGH[2]:
            self._env.reset()


class PandaStackGymEnvRG(PandaStackGymEnv):
    def step(self, action_dict: dict):
        return super().step(action_dict["action"])


if __name__ == "__main__":
    env = PandaStackGymEnvRG(config=StackEnvConfig, render_mode="human")
    env = KeyboardInterventionRG(env)
    env = RelativeFrameRG(env)
    env = Quat2EulerWrapper(env)
    env = SERLObsWrapper(env, proprio_keys=["tcp_pose", "tcp_vel", "gripper_pose", "wrist_force", "wrist_torque"])
    env = ChunkingWrapper(env, obs_horizon=1, act_exec_horizon=None)

    env.reset()
    for _ in range(10000):
        action = np.zeros(7, dtype=np.float32)
        action_dict = {"action": action, "expert_acts": True}
        env.step(action_dict)