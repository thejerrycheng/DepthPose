"""Adapt MuJoCo Stack transitions to HumanEgo's single-hand tensor contract. """

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from sim.humanego_pick_place.dataset import (
    WindowedDemos,
    build_windows,
    fit_position_stats,
    load_demo_episodes,
    make_pick_place_icts as make_stack_icts,
    resolve_demo_control_frequency,
    split_window_indices,
)

__all__ = [
    "WindowedDemos",
    "build_windows",
    "fit_position_stats",
    "load_demo_episodes",
    "make_stack_icts",
    "resolve_demo_control_frequency",
    "resolve_demo_stack_setup",
    "split_window_indices",
]

TRANSITION_SCHEMA = "humanego_stack_umi_privileged_v1"


def resolve_demo_stack_setup(paths: Sequence[str]) -> dict[str, Any]:
    """Read the Stack setup from each demo sidecar and require it to be identical."""
    resolved = None

    for path in paths:
        sidecar = Path(path).with_suffix(".metadata.json")
        metadata = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}

        if metadata.get("transition_schema", TRANSITION_SCHEMA) != TRANSITION_SCHEMA:
            raise ValueError(f"{sidecar} is not a Stack recording ({metadata.get('transition_schema')})")
            
        recorded = metadata.get("stack_umi_setup", {})
        setup = {
            "robot_start_mode": recorded.get("robot_start_mode", "robosuite_default"),
            "robot_initialization_noise": recorded.get("robot_initialization_noise", "default"),
            "object_placement_mode": recorded.get("object_placement_mode", "robosuite_default"),
            "fixed_cube_starts": recorded.get("fixed_cube_starts", False),
            "initial_gripper_open": recorded.get("initial_gripper_open", True),
            "post_success_hold_steps": recorded.get("post_success_hold_steps", 15),
            "action_scale": recorded.get("action_scale", [1.0, 1.0, 1.0]),
        }

        if resolved is None:
            resolved = setup

        elif setup != resolved:
            differing = {k: (resolved[k], setup[k]) for k in setup if setup[k] != resolved[k]}
            raise ValueError(f"Demo Stack setup differs in {sidecar}: {differing}")

    if resolved is None:
        raise ValueError("No demo paths were supplied")

    if resolved["object_placement_mode"] != "robosuite_default" or resolved["fixed_cube_starts"]:
        raise ValueError(f"Stack rollouts implement robosuite's default cube placement only: {resolved}")
    return resolved
