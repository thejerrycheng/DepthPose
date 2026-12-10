"""Adapt MuJoCo PickPlace transitions to HumanEgo's single-hand tensor contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from sim.humanego_lift.dataset import (
    WindowedDemos,
    latest_rgb_image,
    load_demo_episodes,
    matrix_to_pose9,
    pose_to_matrix,
    resolve_demo_control_frequency,
    split_window_indices,
)

from .config import HumanEgoPickPlaceConfig
from sim.commanded_targets import commanded_pose

__all__ = [
    "WindowedDemos",
    "build_windows",
    "fit_position_stats",
    "load_demo_episodes",
    "make_pick_place_icts",
    "resolve_demo_control_frequency",
    "resolve_demo_pick_place_setup",
    "split_window_indices",
]

TYPE_HAND_R = 2.0
TYPE_OBJ_ANCHOR = 3.0
TYPE_OBJ_OTHER = 4.0
ACTION_SCHEMA = "cartesian_delta_xyz_rotvec_plus_absolute_gripper_v1"


def make_pick_place_icts(
    hand_pose_world: Sequence[float],
    anchor_pose_world: Sequence[float],
    other_pose_world: Sequence[float],
    reference_pose_world: Sequence[float],
    pos_mean: Sequence[float],
    pos_std: Sequence[float],
    *,
    grasp: float,
    continuous_grasp: bool = False,
) -> np.ndarray:
    """Return upstream 20D tokens: right hand, anchor object, then target."""
    hand_world = pose_to_matrix(hand_pose_world)
    anchor_world = pose_to_matrix(anchor_pose_world)
    other_world = pose_to_matrix(other_pose_world)
    world_to_ref = np.linalg.inv(pose_to_matrix(reference_pose_world))

    if not np.isfinite(grasp) or not 0.0 <= grasp <= 1.0:
        raise ValueError("grasp must be finite and in [0, 1]")
    grasp_feature = float(grasp) if continuous_grasp else (1.0 if grasp > 0.5 else 0.0)

    def pose9(matrix):
        return matrix_to_pose9(matrix, pos_mean, pos_std)

    hand_token = np.concatenate([
        [TYPE_HAND_R], pose9(world_to_ref @ hand_world), pose9(np.eye(4)), [grasp_feature],
    ])
    anchor_token = np.concatenate([
        [TYPE_OBJ_ANCHOR], pose9(world_to_ref @ anchor_world),
        pose9(np.linalg.inv(anchor_world) @ hand_world), [-1.0],
    ])
    other_token = np.concatenate([
        [TYPE_OBJ_OTHER], pose9(world_to_ref @ other_world),
        pose9(np.linalg.inv(other_world) @ hand_world), [-1.0],
    ])
    return np.stack([hand_token, anchor_token, other_token]).astype(np.float32)


def fit_position_stats(
    episodes: Sequence[Sequence[dict]], episode_ids: Sequence[int] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Per-axis mean/std of hand positions in each episode's initial-object frame."""
    chosen = set(episode_ids) if episode_ids is not None else set(range(len(episodes)))
    positions = []

    for episode_id, episode in enumerate(episodes):
        if episode_id not in chosen or not episode:
            continue

        world_to_ref = np.linalg.inv(pose_to_matrix(episode[0]["humanego_observation"]["anchor_pose_world"]))

        for transition in episode:
            hand = pose_to_matrix(transition["humanego_observation"]["tcp_pose_world"])
            positions.append((world_to_ref @ hand)[:3, 3])

    if not positions:
        raise ValueError("No hand positions available for HumanEgo normalization")

    values = np.stack(positions)
    return values.mean(axis=0).astype(np.float32), np.maximum(values.std(axis=0), 1e-4).astype(np.float32)


def resolve_demo_pick_place_setup(paths: Sequence[str]) -> dict[str, Any]:
    """Read the PickPlace setup from each demo sidecar and require it to be identical."""
    resolved = None

    for path in paths:
        sidecar = Path(path).with_suffix(".metadata.json")
        recorded = {}

        if sidecar.exists():
            recorded = json.loads(sidecar.read_text(encoding="utf-8")).get("pick_place_umi_setup", {})

        setup = {
            "object_type": recorded.get("object_type", "bread"),
            "robot_start_mode": recorded.get("robot_start_mode", "robosuite_default"),
            "robot_initialization_noise": recorded.get("robot_initialization_noise", "default"),
            "object_placement_mode": recorded.get("object_placement_mode", "robosuite_default"),
            "initial_gripper_open": recorded.get("initial_gripper_open", True),
            "post_success_hold_steps": recorded.get("post_success_hold_steps", 15),
            "action_scale": recorded.get("action_scale", [1.0, 1.0, 1.0]),
        }
        if resolved is None:
            resolved = setup

        elif setup != resolved:
            differing = {k: (resolved[k], setup[k]) for k in setup if setup[k] != resolved[k]}
            raise ValueError(f"Demo PickPlace setup differs in {sidecar}: {differing}")

    if resolved is None:
        raise ValueError("No demo paths were supplied")
    return resolved


def _future_targets(future: dict, reference_pose_world, pos_mean, pos_std, *, gripper_command: float,
                    tcp_pose_world=None):
    world_to_ref = np.linalg.inv(pose_to_matrix(reference_pose_world))
    hand_target = world_to_ref @ pose_to_matrix(
        future["tcp_pose_world"] if tcp_pose_world is None else tcp_pose_world)
    anchor_target = world_to_ref @ pose_to_matrix(future["anchor_pose_world"])

    if not np.isfinite(gripper_command) or not -1.0 <= gripper_command <= 1.0:
        raise ValueError("Expected a finite gripper command in [-1, 1]")
        
    grasp = 1.0 if gripper_command < 0.0 else 0.0  # recorded -1 = closed, +1 = open
    action = np.concatenate([matrix_to_pose9(hand_target, pos_mean, pos_std), [grasp]])
    return action.astype(np.float32), matrix_to_pose9(anchor_target, pos_mean, pos_std)


def _icts(state: dict, reference_pose_world, pos_mean, pos_std, config) -> np.ndarray:
    return make_pick_place_icts(
        state["tcp_pose_world"], state["anchor_pose_world"], state["other_pose_world"],
        reference_pose_world, pos_mean, pos_std,
        grasp=state["grasp"], continuous_grasp=config.continuous_grasp_input,
    )


def build_windows(
    patterns: str | Sequence[str],
    config: HumanEgoPickPlaceConfig,
    *,
    image_key: str | None = None,
    require_success: bool = True,
    position_stats: tuple[Sequence[float], Sequence[float]] | None = None,
    loaded: tuple[list[list[dict]], list[str]] | None = None,
) -> WindowedDemos:
    """Build prediction windows (optionally padded at the end by holding the last target)."""
    
    config.validate()
    image_key = image_key or config.image_name

    if loaded is None:
        loaded = load_demo_episodes(patterns, keep_image_keys=(image_key,) if config.use_rgb else ())
    episodes, paths = loaded


    def successful(episode):
        return bool(episode[-1].get("infos", {}).get("succeed", False))

    if position_stats is None:
        eligible = [i for i, ep in enumerate(episodes) if not require_success or successful(ep)]
        pos_mean, pos_std = fit_position_stats(episodes, eligible)

    else:
        pos_mean, pos_std = (np.asarray(part, dtype=np.float32) for part in position_stats)

    buckets: dict[str, list[np.ndarray]] = {
        "icts": [], "ict_mask": [], "actions": [], "objects": [],
        "future_icts": [], "future_ict_mask": [], "done": [], "images": [], "foresight": [],
    }

    window_episode_ids: list[int] = []
    accepted = skipped_short = skipped_unsuccessful = 0
    horizon = config.pred_horizon

    for episode_id, episode in enumerate(episodes):
        if require_success and not successful(episode):
            skipped_unsuccessful += 1
            continue

        if any("humanego_observation" not in t or "next_humanego_observation" not in t for t in episode):
            raise ValueError(f"Episode {episode_id} lacks privileged HumanEgo PickPlace state")

        accepted += 1

        if not config.terminal_hold_padding and len(episode) < horizon:
            skipped_short += 1
            continue

        reference = episode[0]["humanego_observation"]["anchor_pose_world"]
        num_starts = len(episode) if config.terminal_hold_padding else len(episode) - horizon + 1
        command_poses = None

        if getattr(config, "tcp_target", "observed") == "commanded":
            command_poses = [commanded_pose(t, config.command_contract) for t in episode]

        for start in range(num_starts):
            first = episode[start]
            actions, objects, foresight = [], [], []
            for offset in range(horizon):
                target_index = min(start + offset, len(episode) - 1)
                transition = episode[target_index]

                if transition.get("action_schema") != ACTION_SCHEMA:
                    raise ValueError(f"Expected action schema {ACTION_SCHEMA!r}")

                future = transition["next_humanego_observation"]
                action, anchor_target = _future_targets(
                    future, reference, pos_mean, pos_std,
                    gripper_command=float(np.asarray(transition["actions"])[-1]),
                    tcp_pose_world=None if command_poses is None else command_poses[target_index],
                )
                actions.append(action)
                objects.append(anchor_target)

                if config.use_aux_visual_foresight:
                    points = [future["camera_uv"]["hand"]]

                    if config.use_aux_obj_dynamics:
                        points.append(future["camera_uv"]["anchor"])
                    foresight.append(np.asarray(points, dtype=np.float32))

            end = min(start + horizon - 1, len(episode) - 1)
            buckets["icts"].append(_icts(first["humanego_observation"], reference, pos_mean, pos_std, config))
            buckets["ict_mask"].append(np.ones((config.max_ict,), dtype=np.bool_))
            buckets["actions"].append(np.stack(actions))
            buckets["objects"].append(np.stack(objects))
            buckets["future_icts"].append(
                _icts(episode[end]["next_humanego_observation"], reference, pos_mean, pos_std, config)
            )
            buckets["future_ict_mask"].append(np.ones((config.max_ict,), dtype=np.bool_))
            buckets["done"].append(np.asarray([float(episode[end].get("dones", False))], dtype=np.float32))

            if config.use_aux_visual_foresight:
                buckets["foresight"].append(np.stack(foresight))

            if config.use_rgb:
                buckets["images"].append(latest_rgb_image(first["observations"], image_key))
                first["observations"].pop(image_key, None)
            window_episode_ids.append(episode_id)

    if skipped_unsuccessful:
        print(f"Skipped {skipped_unsuccessful} episode(s) not marked successful.")
    if skipped_short:
        print(f"Skipped {skipped_short} episode(s) shorter than the {horizon}-step prediction horizon.")
    if not buckets["actions"]:
        raise ValueError("No training windows were created; check demo success flags and lengths.")

    images = buckets.pop("images")
    arrays = {
        name: np.stack(values).astype(np.bool_ if "mask" in name else np.float32)
        for name, values in buckets.items() if values
    }

    if images: 
        arrays["images"] = np.empty((len(images),) + np.shape(images[0]), dtype=np.uint8)

        for index in range(len(images)):
            arrays["images"][index] = images[index]
            images[index] = None
             
    return WindowedDemos(
        arrays=arrays,
        episode_ids=np.asarray(window_episode_ids, dtype=np.int64),
        source_paths=paths,
        episode_count=accepted,
        window_count=len(window_episode_ids),
        pos_mean=pos_mean,
        pos_std=pos_std,
    )
