"""Privileged PickPlace observations shared by demo collection and policy rollouts.

Field names and conventions match the existing ``pick_place_umi`` demos
(transition schema ``humanego_pick_place_umi_privileged_v1``):

- ``anchor``: the object being moved (HumanEgo anchor object, ICT type 3).
- ``other``:  its target, robosuite's visual marker for the object in bin 2 (ICT type 4).
- Poses are world-frame ``[x, y, z, qx, qy, qz, qw]`` (scalar-last); ``grasp`` is 0 open,
  1 closed; camera UVs are normalized to [0, 1].
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from sim_env.gripper_action import PANDA_GRIPPER_MAX_FINGER_Q_M
from sim_env.utils.humanego_lift import (
    STATIC_CAMERA_KEY,
    TCP_SITE_NAME,
    _camera_parameters,
    _project_point,
    _robosuite_base_env,
    get_static_camera_metadata,
)

__all__ = [
    "PRIVILEGED_OBSERVATION_FIELDS",
    "STATIC_CAMERA_KEY",
    "TASK_NAME",
    "TRANSITION_SCHEMA",
    "get_privileged_state",
    "get_static_camera_metadata",
]

TASK_NAME = "pick_place_umi"
TRANSITION_SCHEMA = "humanego_pick_place_umi_privileged_v1"
PRIVILEGED_OBSERVATION_FIELDS = [
    "task",
    "tcp_pose_world",
    "anchor_pose_world",
    "other_pose_world",
    "robot_joint_qpos",
    "gripper_open_fraction",
    "grasp",
    "camera_uv",
    "camera_uv_valid",
]


def get_privileged_state(env: Any) -> dict[str, Any]:
    """Capture hand, anchor (object), and other (target) state plus camera projections.

    Args:
        env: a PandaPickPlaceGymEnv or any wrapper around one.
    """
    base_env = _robosuite_base_env(env)
    robosuite_env = base_env._env
    data = robosuite_env.sim.data
    model = robosuite_env.sim.model

    tcp_site_id = model.site_name2id(TCP_SITE_NAME)
    tcp_position = np.asarray(data.site_xpos[tcp_site_id], dtype=np.float64).copy()
    tcp_rotation = np.asarray(data.site_xmat[tcp_site_id], dtype=np.float64).reshape(3, 3)
    tcp_pose = np.concatenate([tcp_position, Rotation.from_matrix(tcp_rotation).as_quat()])

    anchor_body_id = base_env.object_body_id
    anchor_position = np.asarray(data.body_xpos[anchor_body_id], dtype=np.float64).copy()
    anchor_quat_wxyz = np.asarray(data.body_xquat[anchor_body_id], dtype=np.float64)
    anchor_pose = np.concatenate([anchor_position, anchor_quat_wxyz[[1, 2, 3, 0]]])

    other_pose = base_env.get_target_pose_world()

    robot = robosuite_env.robots[0]
    joint_qpos = np.asarray(data.qpos[robot._ref_joint_pos_indexes], dtype=np.float64)

    finger_q = base_env.get_panda_gripper_symmetric_q()
    if finger_q is None or not np.isfinite(finger_q):
        gripper_open_fraction = float(np.clip(base_env.gripper_position_normalized, 0.0, 1.0))
    else:
        gripper_open_fraction = float(np.clip(finger_q / float(PANDA_GRIPPER_MAX_FINGER_Q_M), 0.0, 1.0))

    camera = _camera_parameters(base_env)
    hand_uv, hand_valid = _project_point(tcp_position, camera)
    anchor_uv, anchor_valid = _project_point(anchor_position, camera)
    other_uv, other_valid = _project_point(other_pose[:3], camera)
    return {
        "task": TASK_NAME,
        "tcp_pose_world": tcp_pose.astype(np.float32).tolist(),
        "anchor_pose_world": anchor_pose.astype(np.float32).tolist(),
        "other_pose_world": other_pose.astype(np.float32).tolist(),
        "robot_joint_qpos": joint_qpos.tolist(),
        "gripper_open_fraction": gripper_open_fraction,
        "grasp": float(1.0 - gripper_open_fraction),
        "camera_uv": {"hand": hand_uv, "anchor": anchor_uv, "other": other_uv},
        "camera_uv_valid": {"hand": hand_valid, "anchor": anchor_valid, "other": other_valid},
    }
