from __future__ import annotations

from typing import Literal

from sim_env.configs.lift_env_cfg import LiftEnvConfig, lift_cube_placement_spec
from sim_env.envs.robosuite_base_env import RobosuiteBaseEnv
import numpy as np
import robosuite.utils.transform_utils as T
from robosuite.utils.placement_samplers import UniformRandomSampler


def make_lift_placement_sampler(config):
    """Build an opt-in fixed or locally jittered cube placement sampler."""
    spec = lift_cube_placement_spec(config)
    if spec is None:
        return None  # Preserve robosuite Lift's default placement distribution.

    return UniformRandomSampler(
        name="LiftCubePlacement",
        rng=np.random.default_rng(config.SEED),
        **spec,
    )


class PandaLiftGymEnv(RobosuiteBaseEnv):
    def __init__(
        self,
        config: LiftEnvConfig = LiftEnvConfig,
        fake_env: bool = False,
        render_mode: Literal["rgb_array", "human"] = "rgb_array",
        save_video: bool = False,
        video_path: str = "./videos",
    ):
        super().__init__(
            config, fake_env, render_mode, save_video, video_path,
            placement_initializer=make_lift_placement_sampler(config),
        )
    
    def _check_success(self, info) -> bool:
        """Use the Lift task's height criterion, not robosuite's lower default."""
        cube_z = float(
            self._env.sim.data.body_xpos[self._env.cube_body_id][2]
        )
        return cube_z > self.config.LIFT_SUCCESS_HEIGHT_M

    def _change_camera_pose(self):
        cam_name = "robot0_robotview"
        cam_id = self._env.sim.model.camera_name2id(cam_name)

        self._env.sim.model.cam_pos[cam_id] = [0.0, 0.3, 0.25]
        euler_angles = [-0.6108652382, -0.872664626, -2.25551553]
        # [:-200, 170:-80, :] 

        rot_mat = T.euler2mat(euler_angles)
        quat_xyzw = T.mat2quat(rot_mat)
        quat_wxyz = T.convert_quat(quat_xyzw, to="wxyz")
        self._env.sim.model.cam_quat[cam_id] = quat_wxyz
    
    def _reset_env(self):
        self._env.reset()
        while self._get_tcp_pose(frame="base")[2] > self.config.ABS_POSE_LIMIT_HIGH[2]:
            self._env.reset()


class PandaLiftGymEnvRG(PandaLiftGymEnv):
    def step(self, action_dict: dict):
        if "panda_gripper_target_q" in action_dict:
            return super().step(action_dict)
        return super().step(action_dict["action"])


if __name__ == "__main__":
    from franka_env.envs.wrappers import Quat2EulerWrapper
    from serl_launcher.wrappers.chunking import ChunkingWrapper
    from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper

    from sim_env.envs.modified_wrappers import KeyboardInterventionRG, RelativeFrameRG

    env = PandaLiftGymEnvRG(config=LiftEnvConfig, render_mode="human")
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
