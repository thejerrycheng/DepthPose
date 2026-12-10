from __future__ import annotations

from typing import Literal

import numpy as np
from robosuite.utils.placement_samplers import SequentialCompositeSampler, UniformRandomSampler

from sim_env.configs.nut_assembly_env_cfg import NutAssemblyEnvConfig
from sim_env.envs.robosuite_base_env import RobosuiteBaseEnv


def make_nut_placement_sampler(config):
    """Nut start sampler for OBJECT_PLACEMENT_MODE; None keeps robosuite's default. """

    mode = getattr(config, "OBJECT_PLACEMENT_MODE", "robosuite_default")
    if mode == "robosuite_default":
        return None
    if mode != "umi_reduced":
        raise ValueError(f"Unknown NutAssembly OBJECT_PLACEMENT_MODE {mode!r}")
    if config.NUT_TYPE != "square":
        raise ValueError("umi_reduced placement is defined for the square nut only")

    placement = config.SQUARE_NUT_PLACEMENT

    if not placement or any(k not in placement for k in ("x_range_m", "y_range_m", "yaw_range_rad")):
        raise ValueError("umi_reduced placement requires SQUARE_NUT_PLACEMENT x/y/yaw ranges")

    reference = (0.0, 0.0, float(config.TABLE_HEIGHT))  # robosuite NutAssembly table_offset
    sampler = SequentialCompositeSampler(name="ObjectSampler")

    for name, x_range, y_range, rotation in (
        ("SquareNutSampler", placement["x_range_m"], placement["y_range_m"],
         tuple(float(v) for v in placement["yaw_range_rad"])),
        ("RoundNutSampler", [-0.115, -0.11], [-0.225, -0.11], None),  # robosuite default; removed in single-object mode
    ):
        sampler.append_sampler(UniformRandomSampler(
            name=name, x_range=list(x_range), y_range=list(y_range), rotation=rotation,
            rotation_axis="z", ensure_object_boundary_in_range=False, ensure_valid_placement=True,
            reference_pos=reference, z_offset=0.02, rng=np.random.default_rng(config.SEED),
        ))
    return sampler


class PandaNutAssemblyGymEnv(RobosuiteBaseEnv):
    """Single-nut NutAssembly: put the NUT_TYPE nut on its peg (square -> peg1)."""

    def __init__(
        self,
        config: NutAssemblyEnvConfig = NutAssemblyEnvConfig,
        fake_env: bool = False,
        render_mode: Literal["rgb_array", "human"] = "rgb_array",
        save_video: bool = False,
        video_path: str = "./videos",
    ):
        self._success_streak = 0
        self._on_peg = False
        placement = make_nut_placement_sampler(config)
        extra = {} if placement is None else {"placement_initializer": placement}
        super().__init__(config, fake_env, render_mode, save_video, video_path,
                         single_object_mode=config.SINGLE_OBJECT_MODE,
                         nut_type=config.NUT_TYPE,
                         **extra,
        )
        if placement is not None and hasattr(self, "_env"):
            for sub in placement.samplers.values():
                sub.rng = self._env.rng

    # ---------------- Task object and target ----------------
    @property
    def object_name(self) -> str:
        """robosuite name of the active nut, e.g. "SquareNut"."""
        return self._env.nuts[self._env.nut_id].name

    @property
    def object_body_id(self) -> int:
        return int(self._env.obj_body_id[self.object_name])

    @property
    def target_body_id(self) -> int:
        """The nut's peg: peg1 for the square nut, peg2 for the round nut."""
        return int(self._env.peg1_body_id if self._env.nut_id == 0 else self._env.peg2_body_id)

    def get_object_position_world(self) -> np.ndarray:
        return np.asarray(self._env.sim.data.body_xpos[self.object_body_id], dtype=np.float64).copy()

    def get_target_pose_world(self) -> np.ndarray:
        """Pose [x, y, z, qx, qy, qz, qw] of the nut's peg body."""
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
        """robosuite's NutAssembly criterion"""
        self._on_peg = bool(self._env._check_success())
        self._success_streak = self._success_streak + 1 if self._on_peg else 0
        return self._on_peg

    def step(self, action):
        obs, reward, _done, truncated, info = super().step(action)
        prefix = f"{self.config.NUT_TYPE}_nut_on_peg_succeed"
        info[prefix] = int(self._on_peg)
        info["nut_assembly_success_streak"] = int(self._success_streak)
        done = bool(
            self.curr_path_length >= self.config.MAX_EPISODE_LENGTH
            or self._success_streak >= self.config.SUCCESS_HOLD_STEPS + 1
        )
        return obs, reward, done, truncated, info

    # ---------------- Reset ----------------
    def _reset_env(self):
        self._success_streak = 0
        self._on_peg = False
        self._env.reset()
        while self._get_tcp_pose(frame="base")[2] > self.config.ABS_POSE_LIMIT_HIGH[2]:
            self._env.reset()


class PandaNutAssemblyGymEnvRG(PandaNutAssemblyGymEnv):
    def step(self, action_dict: dict):
        if "panda_gripper_target_q" in action_dict:
            return super().step(action_dict)
        return super().step(action_dict["action"])
