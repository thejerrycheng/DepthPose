"""Adapt MuJoCo NutAssembly transitions to HumanEgo's single-hand tensor contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from sim.object_pose_tasks import apply_object_poses
from sim.humanego_pick_place.dataset import (
    WindowedDemos,
    build_windows,
    fit_position_stats,
    load_demo_episodes,
    make_pick_place_icts as make_nut_assembly_icts,
    resolve_demo_control_frequency,
    split_window_indices,
)

__all__ = [
    "WindowedDemos",
    "apply_depth_object_poses",
    "build_windows",
    "fit_position_stats",
    "load_demo_episodes",
    "make_nut_assembly_icts",
    "resolve_demo_control_frequency",
    "resolve_demo_nut_assembly_setup",
    "split_window_indices",
]


def resolve_demo_nut_assembly_setup(paths: Sequence[str]) -> dict[str, Any]:
    """Read the NutAssembly setup from each demo sidecar and require it to be identical."""
    resolved = None

    for path in paths:
        sidecar = Path(path).with_suffix(".metadata.json")
        recorded = {}

        if sidecar.exists():
            recorded = json.loads(sidecar.read_text(encoding="utf-8")).get("nut_assembly_umi_setup", {})
            
        setup = {
            "nut_type": recorded.get("nut_type", "square"),
            "robot_start_mode": recorded.get("robot_start_mode", "robosuite_default"),
            "robot_initialization_noise": recorded.get("robot_initialization_noise", "default"),
            "object_placement_mode": recorded.get("object_placement_mode", "robosuite_default"),
            "square_nut_placement": recorded.get("square_nut_placement"),
            "initial_gripper_open": recorded.get("initial_gripper_open", True),
            "post_success_hold_steps": recorded.get("post_success_hold_steps", 15),
            "action_scale": recorded.get("action_scale", [1.0, 1.0, 1.0]),
        }
        if resolved is None:
            resolved = setup

        elif setup != resolved:
            differing = {k: (resolved[k], setup[k]) for k in setup if setup[k] != resolved[k]}
            raise ValueError(f"Demo NutAssembly setup differs in {sidecar}: {differing}")

    if resolved is None:
        raise ValueError("No demo paths were supplied")
    return resolved


def apply_depth_object_poses(episodes: list[list[dict]], paths: Sequence[str], camera: str,
                             nut_tracking: str = "latch", estimator: str = "depth",
                             tracker: str = "cotracker3") -> dict[str, Any]:
    """NutAssembly wrapper of ``sim.object_pose_tasks.apply_object_poses``."""

    return apply_object_poses(episodes, paths, "nut_assembly", camera, nut_tracking, estimator, tracker)
