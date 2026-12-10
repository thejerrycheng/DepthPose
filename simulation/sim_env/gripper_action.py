"""Shared continuous gripper action contract for collection and rollout."""

from __future__ import annotations

import numpy as np

PANDA_GRIPPER_MAX_FINGER_Q_M = 0.04
ABSOLUTE_GRIPPER_ACTION_SCHEMA = (
    "cartesian_delta_xyz_rotvec_plus_absolute_gripper_v1"
)


def panda_q_to_normalized_action(
    target_q_m: float, max_q_m: float = PANDA_GRIPPER_MAX_FINGER_Q_M
) -> float:
    """Convert a finger-joint target in metres to -1=closed, +1=open."""
    max_q_m = float(max_q_m)
    if not np.isfinite(max_q_m) or max_q_m <= 0:
        raise ValueError("max_q_m must be positive and finite")
    target_q_m = float(np.clip(target_q_m, 0.0, max_q_m))
    return (2.0 * target_q_m / max_q_m) - 1.0


def normalized_action_to_panda_q(
    action: float, max_q_m: float = PANDA_GRIPPER_MAX_FINGER_Q_M
) -> float:
    """Convert -1=closed, +1=open to a finger-joint target in metres."""
    max_q_m = float(max_q_m)
    if not np.isfinite(max_q_m) or max_q_m <= 0:
        raise ValueError("max_q_m must be positive and finite")
    action = float(np.clip(action, -1.0, 1.0))
    return 0.5 * (action + 1.0) * max_q_m

