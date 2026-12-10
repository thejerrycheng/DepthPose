"""Loading, splitting, and validating demonstration transition files."""

from __future__ import annotations

import glob
import os
import pickle
from dataclasses import dataclass
from typing import Iterable, Sequence

import gymnasium as gym
import numpy as np

from sim_env.gripper_action import ABSOLUTE_GRIPPER_ACTION_SCHEMA

LIFT_ACTION_SCHEMA = ABSOLUTE_GRIPPER_ACTION_SCHEMA


@dataclass(frozen=True)
class DemoSummary:
    paths: tuple[str, ...]
    episodes: int
    transitions: int
    successful_episodes: int
    action_min: np.ndarray
    action_max: np.ndarray
    gripper_action_std: float
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    def raise_for_errors(self) -> None:
        if self.errors:
            raise ValueError("Invalid demonstration dataset:\n- " + "\n- ".join(self.errors))


def expand_demo_paths(path_patterns: Sequence[str]) -> list[str]:
    resolved: list[str] = []
    for pattern in path_patterns:
        matches = sorted(glob.glob(os.path.expanduser(pattern)))
        if not matches and os.path.isfile(pattern):
            matches = [pattern]
        if not matches:
            raise FileNotFoundError(f"No demonstration file matched: {pattern}")
        for path in matches:
            absolute = os.path.abspath(path)
            if absolute not in resolved:
                resolved.append(absolute)
    return resolved


def _load_transition_list(path: str) -> list[dict]:
    with open(path, "rb") as file:
        payload = pickle.load(file)
    if isinstance(payload, dict) and "transitions" in payload:
        payload = payload["transitions"]
    if not isinstance(payload, list):
        raise TypeError(f"{path} must contain a list of transitions")
    return payload


def split_episodes(transitions: Iterable[dict], source: str) -> list[list[dict]]:
    episodes: list[list[dict]] = []
    current: list[dict] = []
    for transition in transitions:
        current.append(transition)
        if bool(transition.get("dones", False)):
            episodes.append(current)
            current = []
    if current:
        raise ValueError(
            f"{source} ends with {len(current)} non-terminal transitions; "
            "partial episodes are not accepted for offline training"
        )
    return episodes


def load_demo_episodes(path_patterns: Sequence[str]) -> tuple[list[list[dict]], list[str]]:
    paths = expand_demo_paths(path_patterns)
    episodes: list[list[dict]] = []
    for path in paths:
        episodes.extend(split_episodes(_load_transition_list(path), path))
    return episodes, paths


def flatten_episodes(episodes: Iterable[Iterable[dict]]) -> list[dict]:
    return [transition for episode in episodes for transition in episode]


def split_train_validation_episodes(
    episodes: Sequence[list[dict]], validation_fraction: float, seed: int
) -> tuple[list[list[dict]], list[list[dict]]]:
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in [0, 1)")
    if not episodes:
        raise ValueError("No complete demonstration episodes were loaded")

    indices = np.arange(len(episodes))
    np.random.default_rng(seed).shuffle(indices)
    validation_count = 0
    if validation_fraction > 0 and len(episodes) > 1:
        validation_count = max(1, int(round(len(episodes) * validation_fraction)))
        validation_count = min(validation_count, len(episodes) - 1)
    validation_indices = set(indices[:validation_count].tolist())
    train = [episode for idx, episode in enumerate(episodes) if idx not in validation_indices]
    validation = [episode for idx, episode in enumerate(episodes) if idx in validation_indices]
    return train, validation


def _validate_observation(
    observation: dict,
    observation_space: gym.Space,
    label: str,
    errors: list[str],
) -> None:
    if not isinstance(observation, dict):
        errors.append(f"{label} is not a dictionary")
        return
    if not isinstance(observation_space, gym.spaces.Dict):
        return
    for key, subspace in observation_space.spaces.items():
        if key not in observation:
            errors.append(f"{label} is missing key '{key}'")
            continue
        value = np.asarray(observation[key])
        if value.shape != subspace.shape:
            errors.append(
                f"{label}['{key}'] has shape {value.shape}; expected {subspace.shape}"
            )
        if not np.issubdtype(value.dtype, np.number):
            errors.append(f"{label}['{key}'] is not numeric")
        elif not np.isfinite(value).all():
            errors.append(f"{label}['{key}'] contains non-finite values")


def validate_demo_episodes(
    episodes: Sequence[list[dict]],
    paths: Sequence[str],
    observation_space: gym.Space,
    action_space: gym.Space,
    require_success: bool = True,
    require_gripper_variation: bool = True,
    expected_action_schema: str | None = None,
) -> DemoSummary:
    errors: list[str] = []
    warnings: list[str] = []
    actions: list[np.ndarray] = []
    successful_episodes = 0
    action_schema_mismatch_reported = False
    required_keys = {
        "observations",
        "actions",
        "next_observations",
        "rewards",
        "masks",
        "dones",
    }

    for episode_idx, episode in enumerate(episodes):
        if not episode:
            errors.append(f"Episode {episode_idx} is empty")
            continue
        if not bool(episode[-1].get("dones", False)):
            errors.append(f"Episode {episode_idx} has no terminal transition")
        success = bool(episode[-1].get("infos", {}).get("succeed", False))
        successful_episodes += int(success)
        if require_success and not success:
            errors.append(f"Episode {episode_idx} is not marked successful")

        for step_idx, transition in enumerate(episode):
            missing = required_keys.difference(transition)
            if missing:
                errors.append(
                    f"Episode {episode_idx}, step {step_idx} is missing {sorted(missing)}"
                )
                continue
            if (
                expected_action_schema is not None
                and transition.get("action_schema") != expected_action_schema
                and not action_schema_mismatch_reported
            ):
                errors.append(
                    f"Episode {episode_idx}, step {step_idx} action schema is "
                    f"{transition.get('action_schema')!r}; expected "
                    f"{expected_action_schema!r}"
                )
                action_schema_mismatch_reported = True
            action = np.asarray(transition["actions"], dtype=np.float32)
            if action.shape != action_space.shape:
                errors.append(
                    f"Episode {episode_idx}, step {step_idx} action shape is "
                    f"{action.shape}; expected {action_space.shape}"
                )
            elif not np.isfinite(action).all():
                errors.append(
                    f"Episode {episode_idx}, step {step_idx} action is non-finite"
                )
            else:
                if np.any(action < action_space.low - 1e-5) or np.any(
                    action > action_space.high + 1e-5
                ):
                    errors.append(
                        f"Episode {episode_idx}, step {step_idx} action is outside "
                        "the environment action space"
                    )
                actions.append(action)
            if len(errors) < 50:
                _validate_observation(
                    transition["observations"],
                    observation_space,
                    f"Episode {episode_idx}, step {step_idx} observations",
                    errors,
                )
                _validate_observation(
                    transition["next_observations"],
                    observation_space,
                    f"Episode {episode_idx}, step {step_idx} next_observations",
                    errors,
                )

    if actions:
        action_array = np.stack(actions)
        action_min = action_array.min(axis=0)
        action_max = action_array.max(axis=0)
        gripper_std = float(action_array[:, -1].std())
        if require_gripper_variation and gripper_std < 1e-3:
            errors.append(
                "Gripper actions do not vary. The continuous finger target was "
                "probably not recorded into actions[6]."
            )
    else:
        action_min = np.full(action_space.shape, np.nan, dtype=np.float32)
        action_max = np.full(action_space.shape, np.nan, dtype=np.float32)
        gripper_std = float("nan")
        errors.append("No valid actions were found")

    if len(episodes) < 20:
        warnings.append(
            f"Only {len(episodes)} complete episodes were loaded; this is suitable "
            "for a pipeline test but may be too small for generalization."
        )

    return DemoSummary(
        paths=tuple(paths),
        episodes=len(episodes),
        transitions=sum(len(episode) for episode in episodes),
        successful_episodes=successful_episodes,
        action_min=action_min,
        action_max=action_max,
        gripper_action_std=gripper_std,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )
