"""Adapt MuJoCo Lift transitions to HumanEgo's single-hand tensor contract."""

from __future__ import annotations

import glob
import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from .config import HumanEgoLiftConfig


def pose_to_matrix(pose: Sequence[float]) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError(f"Expected finite [x,y,z,qx,qy,qz,qw] pose, got {pose.shape}.")
    norm = np.linalg.norm(pose[3:])
    if norm < 1e-8:
        raise ValueError("Pose quaternion has near-zero norm.")
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = Rotation.from_quat(pose[3:] / norm).as_matrix()
    result[:3, 3] = pose[:3]
    return result


def matrix_to_pose9(matrix: np.ndarray, pos_mean: Sequence[float], pos_std: Sequence[float]) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    mean = np.asarray(pos_mean, dtype=np.float64)
    std = np.asarray(pos_std, dtype=np.float64)
    if mean.shape != (3,) or std.shape != (3,) or np.any(std <= 0):
        raise ValueError("HumanEgo position mean/std must be finite 3-vectors with positive std")
    position = (matrix[:3, 3] - mean) / (std + 1e-8)
    # Match HumanEgo utils_math.rotmat_to_o6d: row-major 3x2 flattening.
    rotation6d = matrix[:3, :2].reshape(6)
    return np.concatenate([position, rotation6d]).astype(np.float32)


def make_lift_icts(
    hand_pose_world: Sequence[float],
    cube_pose_world: Sequence[float],
    anchor_pose_world: Sequence[float],
    pos_mean: Sequence[float],
    pos_std: Sequence[float],
    *,
    grasp: float,
    continuous_grasp: bool = False,
) -> np.ndarray:
    """Return upstream 20D tokens: right hand then anchor cube.

    The reference is the cube pose at episode start, never the moving cube.
    Each entity relation is *hand-in-entity*, including identity for the hand.

    ``grasp`` is ``1 - gripper_open_fraction`` (1 = fully closed). With
    ``continuous_grasp`` it is passed through unrounded, because fingers holding
    the cube stop near 0.45 and a 0.5 threshold would report them as open.
    """
    hand_world = pose_to_matrix(hand_pose_world)
    cube_world = pose_to_matrix(cube_pose_world)
    anchor_world = pose_to_matrix(anchor_pose_world)
    world_to_ref = np.linalg.inv(anchor_world)
    hand_in_ref = world_to_ref @ hand_world
    cube_in_ref = world_to_ref @ cube_world
    hand_in_cube = np.linalg.inv(cube_world) @ hand_world
    identity = np.eye(4, dtype=np.float64)
    if not np.isfinite(grasp) or not 0.0 <= grasp <= 1.0:
        raise ValueError("grasp must be finite and in [0, 1]")
    grasp_feature = float(grasp) if continuous_grasp else (1.0 if grasp > 0.5 else 0.0)

    hand_token = np.concatenate([
        np.asarray([2.0], dtype=np.float32),
        matrix_to_pose9(hand_in_ref, pos_mean, pos_std),
        matrix_to_pose9(identity, pos_mean, pos_std),
        np.asarray([grasp_feature], dtype=np.float32),
    ])
    cube_token = np.concatenate([
        np.asarray([3.0], dtype=np.float32),
        matrix_to_pose9(cube_in_ref, pos_mean, pos_std),
        matrix_to_pose9(hand_in_cube, pos_mean, pos_std),
        np.asarray([-1.0], dtype=np.float32),
    ])
    return np.stack([hand_token, cube_token], axis=0)


def fit_position_stats(episodes: Sequence[Sequence[dict]], episode_ids: Sequence[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Fit upstream-style axis-wise stats to physical hand positions in REF."""
    chosen = set(episode_ids) if episode_ids is not None else set(range(len(episodes)))
    positions: list[np.ndarray] = []
    for episode_id, episode in enumerate(episodes):
        if episode_id not in chosen or not episode:
            continue
        anchor = pose_to_matrix(episode[0]["humanego_observation"]["cube_pose_world"])
        world_to_ref = np.linalg.inv(anchor)
        for transition in episode:
            hand = pose_to_matrix(transition["humanego_observation"]["tcp_pose_world"])
            positions.append((world_to_ref @ hand)[:3, 3])
    if not positions:
        raise ValueError("No hand positions available for HumanEgo normalization")
    values = np.stack(positions)
    return values.mean(axis=0).astype(np.float32), np.maximum(values.std(axis=0), 1e-4).astype(np.float32)


def resolve_demo_control_frequency(paths: Sequence[str], requested_hz: int | None = None) -> int:
    """Check demo sidecars and use 30 Hz for pre-frequency-metadata recordings."""
    if requested_hz is not None and (isinstance(requested_hz, bool) or requested_hz < 1):
        raise ValueError("Requested control frequency must be a positive integer")
    frequencies: dict[str, int] = {}
    for path in paths:
        sidecar = Path(path).with_suffix(".metadata.json")
        if sidecar.exists():
            with sidecar.open("r", encoding="utf-8") as file:
                metadata = json.load(file)
            frequency = metadata.get("control_frequency_hz", 30)
        else:
            frequency = 30
        if isinstance(frequency, bool) or not isinstance(frequency, int) or frequency < 1:
            raise ValueError(f"Invalid control_frequency_hz in {sidecar}: {frequency!r}")
        frequencies[str(path)] = frequency
    unique = set(frequencies.values())
    if len(unique) != 1:
        raise ValueError(f"Demo files have mixed control frequencies: {frequencies}")
    frequency = unique.pop()
    if requested_hz is not None and requested_hz != frequency:
        raise ValueError(
            f"Requested {requested_hz} Hz but demo metadata indicates {frequency} Hz; "
            "collect matching data or use its recorded frequency."
        )
    return frequency


def resolve_demo_lift_setup(paths: Sequence[str]) -> dict[str, Any]:
    """Require one placement and robot-start contract across demo files."""
    resolved = None
    for path in paths:
        sidecar = Path(path).with_suffix(".metadata.json")
        metadata = {}
        if sidecar.exists():
            with sidecar.open("r", encoding="utf-8") as file:
                metadata = json.load(file)
        recorded = metadata.get("lift_setup", {})
        robot = metadata.get("robot_initialization", {})
        start_mode = recorded.get(
            "robot_start_mode",
            "fixed" if robot.get("lock_first_reset_joints", True) else "random",
        )
        qpos_list = robot.get("locked_qpos") or []
        qpos = qpos_list[0] if start_mode == "fixed" and qpos_list else None
        if recorded and start_mode == "fixed" and qpos is None:
            raise ValueError(f"Fixed Lift setup in {sidecar} has no recorded Panda initial qpos")
        setup = {
            "cube_placement_mode": recorded.get("cube_placement_mode", "random"),
            "cube_placement_xy_m": recorded.get("cube_placement_xy_m", [0.0, 0.0]),
            "cube_placement_yaw_rad": recorded.get("cube_placement_yaw_rad", 0.0),
            "cube_jitter_xy_m": recorded.get("cube_jitter_xy_m", 0.005),
            "cube_jitter_yaw_rad": recorded.get("cube_jitter_yaw_rad", float(np.deg2rad(10.0))),
            "robot_start_mode": start_mode,
            "robot_initial_qpos": qpos,
            "initial_gripper_open": recorded.get("initial_gripper_open", True),
        }
        if setup["cube_placement_mode"] not in ("fixed", "jitter", "random"):
            raise ValueError(f"Invalid cube placement mode in {sidecar}")
        if start_mode not in ("fixed", "random", "robosuite_default"):
            raise ValueError(f"Invalid robot start mode in {sidecar}")
        if qpos is not None and (np.asarray(qpos).shape != (7,) or not np.isfinite(qpos).all()):
            raise ValueError(f"Invalid locked Panda joint start in {sidecar}")
        if resolved is not None:
            for key in setup:
                old, new = resolved[key], setup[key]
                if old is None or new is None:
                    same = old is None and new is None
                elif isinstance(old, (list, tuple)):
                    same = np.asarray(old).shape == np.asarray(new).shape and np.allclose(old, new, atol=1e-4, rtol=0)
                elif isinstance(old, (float, int)) and not isinstance(old, bool):
                    same = bool(np.isclose(old, new, atol=1e-8, rtol=0))
                else:
                    same = old == new
                if not same:
                    raise ValueError(f"Demo Lift setup differs for {key!r} in {sidecar}: {old!r} versus {new!r}")
        else:
            resolved = setup
    if resolved is None:
        raise ValueError("No demo paths were supplied")
    return resolved


def _resolve_paths(patterns: str | Sequence[str]) -> list[str]:
    if isinstance(patterns, str):
        patterns = [patterns]
    paths: list[str] = []
    for pattern in patterns:
        matches = sorted(glob.glob(os.path.expanduser(pattern)))
        if not matches and os.path.isfile(pattern):
            matches = [pattern]
        for path in matches:
            path = os.path.abspath(path)
            if path not in paths:
                paths.append(path)
    if not paths:
        raise FileNotFoundError("No demo file matched: " + ", ".join(map(str, patterns)))
    return paths


def _strip_images(transition: dict, keep_image_keys: Sequence[str]) -> None:
    """Drop camera frames training will not read; keep low-dimensional entries."""
    for obs_key in ("observations", "next_observations"):
        observation = transition.get(obs_key)
        if not isinstance(observation, dict):
            continue
        transition[obs_key] = {
            key: value for key, value in observation.items()
            if key in keep_image_keys
            or not (isinstance(value, np.ndarray) and value.ndim >= 3)
        }


def load_demo_episodes(
    patterns: str | Sequence[str],
    *,
    keep_image_keys: Sequence[str] | None = None,
) -> tuple[list[list[dict]], list[str]]:
    """Load complete episodes; ``keep_image_keys`` drops all other camera frames per file."""
    episodes: list[list[dict]] = []
    paths = _resolve_paths(patterns)
    for path in paths:
        with open(path, "rb") as file:
            payload = pickle.load(file)
        if isinstance(payload, dict):
            payload = payload.get("transitions", payload)
        if not isinstance(payload, list):
            raise TypeError(f"{path} should contain a list of transitions")
        current: list[dict] = []
        for transition in payload:
            if keep_image_keys is not None:
                _strip_images(transition, keep_image_keys)
            current.append(transition)
            if bool(transition.get("dones", False)):
                episodes.append(current)
                current = []
        if current:
            raise ValueError(f"{path} ends with a partial (non-terminal) episode")
    if not episodes:
        raise ValueError("Demo files contained no complete episodes")
    return episodes, paths


def latest_rgb_image(observation: dict[str, Any], image_key: str) -> np.ndarray:
    """Extract one RGB image from a raw or two-frame-stacked collector observation."""
    if image_key in observation:
        image = np.asarray(observation[image_key])
    elif "images" in observation and image_key in observation["images"]:
        image = np.asarray(observation["images"][image_key])
    else:
        raise KeyError(f"RGB observation has no camera key {image_key!r}")
    if image.ndim == 4:
        image = image[-1]
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"Expected one HxWx3 RGB frame, got shape {image.shape}")
    if not np.isfinite(image).all():
        raise ValueError("RGB input contains non-finite values")
    return np.asarray(image, dtype=np.uint8)


def _future_target(
    future_state: dict,
    anchor_pose_world: Sequence[float],
    pos_mean: Sequence[float],
    pos_std: Sequence[float],
    *,
    gripper_command: float,
) -> tuple[np.ndarray, np.ndarray]:
    world_to_ref = np.linalg.inv(pose_to_matrix(anchor_pose_world))
    hand_target = world_to_ref @ pose_to_matrix(future_state["tcp_pose_world"])
    cube_target = world_to_ref @ pose_to_matrix(future_state["cube_pose_world"])
    # grasp = 1.0 if float(future_state["grasp"]) > 0.5 else 0.0
    #fix grasp derived from gripper command
    if not np.isfinite(gripper_command) or not -1.0 <= gripper_command <= 1.0:     
       raise ValueError("Expected a finite gripper command in [-1, 1]") 
    # Recorded absolute command: -1 = closed, +1 = open.                           
    # Policy binary target:       1 = closed,  0 = open.                           
    grasp = 1.0 if gripper_command < 0.0 else 0.0 
    action_target = np.concatenate([
        matrix_to_pose9(hand_target, pos_mean, pos_std),
        np.asarray([grasp], dtype=np.float32),
    ])
    cube_target9 = matrix_to_pose9(cube_target, pos_mean, pos_std)
    return action_target.astype(np.float32), cube_target9


@dataclass
class WindowedDemos:
    arrays: dict[str, np.ndarray]
    episode_ids: np.ndarray
    source_paths: list[str]
    episode_count: int
    window_count: int
    pos_mean: np.ndarray
    pos_std: np.ndarray


def build_windows(
    patterns: str | Sequence[str],
    config: HumanEgoLiftConfig,
    *,
    image_key: str | None = None,
    require_success: bool = True,
    position_stats: tuple[Sequence[float], Sequence[float]] | None = None,
    loaded: tuple[list[list[dict]], list[str]] | None = None,
) -> WindowedDemos:
    config.validate()
    image_key = image_key or config.image_name
    if loaded is None:
        loaded = load_demo_episodes(
            patterns, keep_image_keys=(image_key,) if config.use_rgb else ()
        )
    episodes, paths = loaded
    if position_stats is None:
        eligible = [i for i, episode in enumerate(episodes) if not require_success or bool(episode[-1].get("infos", {}).get("succeed", False))]
        pos_mean, pos_std = fit_position_stats(episodes, eligible)
    else:
        pos_mean, pos_std = (np.asarray(part, dtype=np.float32) for part in position_stats)
        if pos_mean.shape != (3,) or pos_std.shape != (3,) or not np.isfinite(pos_mean).all() or not np.isfinite(pos_std).all() or np.any(pos_std <= 0):
            raise ValueError("Position statistics must be finite 3-vectors with positive std")
    buckets: dict[str, list[np.ndarray]] = {
        "icts": [], "ict_mask": [], "actions": [], "objects": [],
        "future_icts": [], "future_ict_mask": [], "done": [],
        "images": [], "foresight": [],
    }
    window_episode_ids: list[int] = []
    accepted_episode_count = 0
    skipped_short = 0
    skipped_unsuccessful = 0

    for episode_id, episode in enumerate(episodes):
        if require_success and not bool(episode[-1].get("infos", {}).get("succeed", False)):
            skipped_unsuccessful += 1
            continue
        missing = [
            step for step, transition in enumerate(episode)
            if "humanego_observation" not in transition
            or "next_humanego_observation" not in transition
        ]
        if missing:
            raise ValueError(
                f"Episode {episode_id} lacks privileged HumanEgo state at step {missing[0]}; "
                "collect new demos with record_demos_octo after this update."
            )
        accepted_episode_count += 1
        if not config.terminal_hold_padding and len(episode) < config.pred_horizon:
            skipped_short += 1
            continue
        anchor_pose_world = episode[0]["humanego_observation"]["cube_pose_world"]

        if config.terminal_hold_padding:
            if not (episode[-1].get("dones", False) and episode[-1].get("infos", {}).get("succeed", False)):
                raise ValueError("Terminal-hold padding requires a successful terminal episode")

        num_starts = (len(episode) if config.terminal_hold_padding else len(episode) - config.pred_horizon + 1)
        # for start in range(len(episode) - config.pred_horizon + 1):
        for start in range(num_starts):
            first = episode[start]
            current = first["humanego_observation"]
            ict = make_lift_icts(
                current["tcp_pose_world"],
                current["cube_pose_world"],
                anchor_pose_world,
                pos_mean,
                pos_std,
                grasp=current["grasp"],
                continuous_grasp=config.continuous_grasp_input,
            )
            action_targets: list[np.ndarray] = []
            object_targets: list[np.ndarray] = []
            foresight_targets: list[np.ndarray] = []
            for offset in range(config.pred_horizon):
                # transition = episode[start + offset]

                target_index = min(start + offset, len(episode) - 1)
                transition = episode[target_index]
                future = transition["next_humanego_observation"]
                #  cube_target = _future_target(
                #     future,
                #     anchor_pose_world,
                #     posaction_target,_mean,
                #     pos_std,
                # )

                if transition.get("action_schema") != ("cartesian_delta_xyz_rotvec_plus_absolute_gripper_v1"):                                                                             
                    raise ValueError("Expected the absolute continuous gripper action schema") 
                                                                                  
                recorded_action = np.asarray(transition["actions"], dtype=np.float32)          
                if recorded_action.shape != (7,):                                              
                    raise ValueError("Expected a 7D recorded robot action")                    
                                                                                                
                action_target, cube_target = _future_target(                                   
                    future,                                                                    
                    anchor_pose_world,                                                         
                    pos_mean,                                                                  
                    pos_std,                                                                   
                    gripper_command=float(recorded_action[-1]),                                
                )
                action_targets.append(action_target)
                object_targets.append(cube_target)
                if config.use_aux_visual_foresight:
                    uv = future.get("camera_uv")
                    if uv is None:
                        raise ValueError(f"Episode {episode_id} lacks projected points needed for visual foresight")
                    points = [uv["hand"]]
                    if config.use_aux_obj_dynamics:
                        points.append(uv["cube"])
                    foresight_targets.append(np.asarray(points, dtype=np.float32))

            buckets["icts"].append(ict)
            buckets["ict_mask"].append(np.ones((2,), dtype=np.bool_))
            buckets["actions"].append(np.stack(action_targets))
            buckets["objects"].append(np.stack(object_targets))
            # future_state = episode[start + config.pred_horizon - 1]["next_humanego_observation"]

            end_index = min(start + config.pred_horizon - 1, len(episode) -1)
            future_state = episode[end_index]["next_humanego_observation"]
            buckets["future_icts"].append(make_lift_icts(
                future_state["tcp_pose_world"], future_state["cube_pose_world"],
                anchor_pose_world, pos_mean, pos_std, grasp=future_state["grasp"],
                continuous_grasp=config.continuous_grasp_input,
            ))
            buckets["future_ict_mask"].append(np.ones((2,), dtype=np.bool_))
            # buckets["done"].append(np.asarray([float(episode[start + config.pred_horizon - 1].get("dones", False))], dtype=np.float32))
            
            buckets["done"].append(np.asarray([float(episode[end_index].get("dones", False))], dtype=np.float32))
            if config.use_aux_visual_foresight:
                buckets["foresight"].append(np.stack(foresight_targets))
            window_episode_ids.append(episode_id)
            if config.use_rgb:
                buckets["images"].append(latest_rgb_image(first["observations"], image_key))

    if skipped_unsuccessful:
        print(f"Skipped {skipped_unsuccessful} episode(s) not marked successful.")
    if skipped_short:
        print(
            f"Skipped {skipped_short} successful episode(s) shorter than the full "
            f"{config.pred_horizon}-step prediction horizon."
        )
    if not buckets["actions"]:
        raise ValueError(
            "No full-horizon windows were created. Check the successful demo count, "
            "episode lengths, --pred-horizon, and privileged-state fields."
        )

    arrays = {
        name: np.stack(values).astype(np.uint8 if name == "images" else np.bool_ if "mask" in name else np.float32)
        for name, values in buckets.items()
        if values
    }
    if config.use_rgb:
        expected = (config.image_height, config.image_width, 3)
        if tuple(arrays["images"].shape[1:]) != expected:
            raise ValueError(
                f"Stored {image_key!r} frame has shape {arrays['images'].shape[1:]}; "
                f"expected HxWxC={expected}. Confirm static-camera render/crop sizes."
            )
    return WindowedDemos(
        arrays=arrays,
        episode_ids=np.asarray(window_episode_ids, dtype=np.int64),
        source_paths=paths,
        episode_count=accepted_episode_count,
        window_count=len(window_episode_ids),
        pos_mean=pos_mean,
        pos_std=pos_std,
    )


def split_window_indices(
    episode_ids: np.ndarray,
    validation_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    unique_episodes = np.unique(episode_ids)
    if len(unique_episodes) < 2 or validation_fraction <= 0:
        all_indices = np.arange(len(episode_ids), dtype=np.int64)
        return all_indices, np.empty((0,), dtype=np.int64)
    rng = np.random.default_rng(seed)
    shuffled = unique_episodes.copy()
    rng.shuffle(shuffled)
    n_validation = min(len(shuffled) - 1, max(1, int(round(len(shuffled) * validation_fraction))))
    validation_episode_ids = set(shuffled[:n_validation].tolist())
    validation_mask = np.asarray([episode_id in validation_episode_ids for episode_id in episode_ids])
    return np.flatnonzero(~validation_mask), np.flatnonzero(validation_mask)
