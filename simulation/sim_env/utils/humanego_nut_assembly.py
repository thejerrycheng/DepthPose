"""Privileged NutAssembly observations shared by demo collection and policy rollouts.

Field names and conventions match the existing ``nut_assembly_umi`` demos
(transition schema ``humanego_nut_assembly_umi_privileged_v1``):

- ``anchor``: the nut being moved (HumanEgo anchor object, ICT type 3).
- ``other``:  its peg (ICT type 4).
- Poses are world-frame ``[x, y, z, qx, qy, qz, qw]`` (scalar-last); ``grasp`` is 0 open,
  1 closed; camera UVs are normalized to [0, 1].

The state layout is identical to PickPlace, so the PickPlace reader is reused; it only
needs ``object_body_id`` and ``get_target_pose_world()`` from the env.
"""

from __future__ import annotations

from typing import Any

from sim_env.utils import humanego_pick_place
from sim_env.utils.humanego_lift import STATIC_CAMERA_KEY, get_static_camera_metadata

__all__ = [
    "PRIVILEGED_OBSERVATION_FIELDS",
    "STATIC_CAMERA_KEY",
    "TASK_NAME",
    "TRANSITION_SCHEMA",
    "get_privileged_state",
    "get_static_camera_metadata",
]

TASK_NAME = "nut_assembly_umi"
TRANSITION_SCHEMA = "humanego_nut_assembly_umi_privileged_v1"
PRIVILEGED_OBSERVATION_FIELDS = list(humanego_pick_place.PRIVILEGED_OBSERVATION_FIELDS)


def get_privileged_state(env: Any) -> dict[str, Any]:
    """Capture hand, anchor (nut), and other (peg) state plus camera projections.

    Args:
        env: a PandaNutAssemblyGymEnv or any wrapper around one.
    """
    state = humanego_pick_place.get_privileged_state(env)
    state["task"] = TASK_NAME
    return state
