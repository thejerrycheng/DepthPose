#!/usr/bin/env python3
"""Offline behavior cloning and policy-only evaluation for simulation demos."""

from __future__ import annotations

import json
import os
import re
import time

import jax
import numpy as np
import tqdm
from absl import app, flags
from flax.training import checkpoints
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics

from sim_env.collect_data.demo_dataset import (
    LIFT_ACTION_SCHEMA,
    flatten_episodes,
    load_demo_episodes,
    split_train_validation_episodes,
    validate_demo_episodes,
)
from train.bc.bc import BCAgent
from train.bc.bc_agent import make_bc_agent
from train.data.data_store import MemoryEfficientReplayBufferDataStore
from train.mappings import CONFIG_MAPPING


FLAGS = flags.FLAGS
flags.DEFINE_string("exp_name", None, "Name of the configured training task.")
flags.DEFINE_string("bc_checkpoint_path", None, "Directory for BC checkpoints.")
flags.DEFINE_multi_string("demo_path", None, "Demo pickle path or glob; repeatable.")
flags.DEFINE_integer("train_steps", 20_000, "Total number of BC gradient updates.")
flags.DEFINE_integer("checkpoint_period", 1_000, "Updates between checkpoints.")
flags.DEFINE_integer(
    "batch_size", 0, "Training batch size; zero uses the task configuration."
)
flags.DEFINE_integer("train_seed", 42, "Policy, data split, and sampling seed.")
flags.DEFINE_integer("env_seed", 42, "Environment seed used for policy rollout.")
flags.DEFINE_integer("obs_horizon", 2, "Observation history length.")
flags.DEFINE_float(
    "validation_fraction", 0.2, "Fraction of complete episodes held out."
)
flags.DEFINE_integer("eval_n_trajs", 0, "Policy-only rollout episodes; zero trains.")
flags.DEFINE_integer(
    "eval_max_steps",
    0,
    "Optional per-episode evaluation cap; zero uses the environment horizon.",
)
flags.DEFINE_integer(
    "eval_checkpoint_step", -1, "Checkpoint step to evaluate; -1 selects latest."
)
flags.DEFINE_bool("eval_argmax", True, "Use the deterministic policy mode.")
flags.DEFINE_bool("eval_fast", False, "Disable real-time sleeping during evaluation.")
flags.DEFINE_bool("save_video", False, "Save policy rollout videos.")
flags.DEFINE_string("video_path", "./videos", "Evaluation video directory.")
flags.DEFINE_string("render_mode", "rgb_array", "MuJoCo render mode.")
flags.DEFINE_bool(
    "reduced_policy_camera_rendering",
    True,
    "Use the same reduced policy-camera source resolutions as demo collection.",
)
flags.DEFINE_bool("debug", False, "Disable Weights & Biases logging.")


devices = None
num_devices = None
sharding = None


def _make_wandb_logger(project: str, description: str, debug: bool):
    if debug:
        return None
    from serl_launcher.common.wandb import WandBLogger

    config = WandBLogger.get_default_config()
    config.update(
        {"project": project, "exp_descriptor": description, "tag": description}
    )
    return WandBLogger(wandb_config=config, variant={}, debug=debug)


def _latest_checkpoint_step(path: str) -> int:
    latest = checkpoints.latest_checkpoint(path)
    if latest is None:
        return 0
    match = re.search(r"checkpoint_(\d+)$", latest)
    if match is None:
        raise ValueError(f"Could not parse checkpoint step from {latest}")
    return int(match.group(1))


def _make_agent(config, env) -> BCAgent:
    agent = make_bc_agent(
        seed=FLAGS.train_seed,
        sample_obs=env.observation_space.sample(),
        sample_action=env.action_space.sample(),
        image_keys=config.image_keys,
        encoder_type=config.encoder_type,
    )
    return jax.device_put(jax.tree_map(np.asarray, agent), sharding.replicate())


def _make_replay_buffer(env, config, episodes):
    transitions = flatten_episodes(episodes)
    capacity = max(
        config.batch_size * 2,
        len(transitions) + (FLAGS.obs_horizon * len(episodes)) + FLAGS.obs_horizon + 8,
    )
    buffer = MemoryEfficientReplayBufferDataStore(
        env.observation_space,
        env.action_space,
        capacity=capacity,
        image_keys=config.image_keys,
    )
    for transition in transitions:
        buffer.insert(transition)
    return buffer


def _scalar_metrics(metrics):
    return {
        key: float(np.asarray(jax.device_get(value)).mean())
        for key, value in metrics.items()
    }


def _write_training_manifest(summary, train_episodes, validation_episodes):
    manifest = {
        "experiment": FLAGS.exp_name,
        "demo_paths": list(summary.paths),
        "episodes": summary.episodes,
        "successful_episodes": summary.successful_episodes,
        "transitions": summary.transitions,
        "train_episodes": len(train_episodes),
        "validation_episodes": len(validation_episodes),
        "observation_horizon": FLAGS.obs_horizon,
        "train_seed": FLAGS.train_seed,
        "environment_seed": FLAGS.env_seed,
        "action_min": summary.action_min.tolist(),
        "action_max": summary.action_max.tolist(),
        "gripper_action_std": summary.gripper_action_std,
        "reduced_policy_camera_rendering": FLAGS.reduced_policy_camera_rendering,
    }
    path = os.path.join(FLAGS.bc_checkpoint_path, "training_manifest.json")
    with open(path, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
    print(f"Wrote training manifest: {path}")


def train(config, env, agent: BCAgent):
    if not FLAGS.demo_path:
        raise ValueError("Training requires at least one --demo_path")

    episodes, paths = load_demo_episodes(FLAGS.demo_path)
    summary = validate_demo_episodes(
        episodes,
        paths,
        env.observation_space,
        env.action_space,
        require_success=True,
        require_gripper_variation=(FLAGS.exp_name == "lift"),
        expected_action_schema=(
            LIFT_ACTION_SCHEMA if FLAGS.exp_name == "lift" else None
        ),
    )
    for warning in summary.warnings:
        print(f"WARNING: {warning}")
    summary.raise_for_errors()

    train_episodes, validation_episodes = split_train_validation_episodes(
        episodes, FLAGS.validation_fraction, FLAGS.train_seed
    )
    print(
        f"Loaded {summary.transitions} transitions from {summary.episodes} episodes: "
        f"{len(train_episodes)} train, {len(validation_episodes)} validation."
    )
    print(
        f"Gripper action range: [{summary.action_min[-1]:.3f}, "
        f"{summary.action_max[-1]:.3f}], std={summary.gripper_action_std:.3f}"
    )

    os.makedirs(FLAGS.bc_checkpoint_path, exist_ok=True)
    _write_training_manifest(summary, train_episodes, validation_episodes)

    train_buffer = _make_replay_buffer(env, config, train_episodes)
    train_iterator = train_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size,
            "pack_obs_and_next_obs": False,
        },
        device=sharding.replicate(),
    )
    validation_iterator = None
    if validation_episodes:
        validation_buffer = _make_replay_buffer(env, config, validation_episodes)
        validation_iterator = validation_buffer.get_iterator(
            sample_args={
                "batch_size": config.batch_size,
                "pack_obs_and_next_obs": False,
            },
            device=sharding.replicate(),
        )

    wandb_logger = _make_wandb_logger(
        project="lift-bc" if FLAGS.exp_name == "lift" else "sim-bc",
        description=FLAGS.exp_name,
        debug=FLAGS.debug,
    )

    start_step = _latest_checkpoint_step(FLAGS.bc_checkpoint_path)
    if start_step:
        restored_state = checkpoints.restore_checkpoint(
            FLAGS.bc_checkpoint_path, agent.state, step=start_step
        )
        agent = agent.replace(state=restored_state)
        print(f"Resuming from checkpoint {start_step}.")
    if start_step >= FLAGS.train_steps:
        print(
            f"Checkpoint {start_step} already meets --train_steps={FLAGS.train_steps}; "
            "no updates were run."
        )
        return

    progress = tqdm.tqdm(
        range(start_step, FLAGS.train_steps),
        initial=start_step,
        total=FLAGS.train_steps,
        dynamic_ncols=True,
        desc="bc_training",
    )
    for zero_based_step in progress:
        update_step = zero_based_step + 1
        batch = next(train_iterator)
        agent, update_info = agent.update(batch)

        if update_step % config.log_period == 0:
            metrics = {f"train/{k}": v for k, v in _scalar_metrics(update_info).items()}
            if validation_iterator is not None:
                validation_metrics = agent.get_debug_metrics(next(validation_iterator))
                metrics["validation/mse"] = float(
                    np.asarray(jax.device_get(validation_metrics["mse"])).mean()
                )
            progress.set_postfix({k: f"{v:.4f}" for k, v in metrics.items()})
            if wandb_logger is not None:
                wandb_logger.log(metrics, step=update_step)

        if (
            FLAGS.checkpoint_period > 0
            and update_step % FLAGS.checkpoint_period == 0
        ):
            checkpoints.save_checkpoint(
                os.path.abspath(FLAGS.bc_checkpoint_path),
                agent.state,
                step=update_step,
                keep=20,
            )

    if FLAGS.checkpoint_period == 0 or FLAGS.train_steps % FLAGS.checkpoint_period != 0:
        checkpoints.save_checkpoint(
            os.path.abspath(FLAGS.bc_checkpoint_path),
            agent.state,
            step=FLAGS.train_steps,
            keep=20,
        )
    print(f"BC training complete. Final checkpoint step: {FLAGS.train_steps}")


def _cube_center_height(env):
    base_env = env.unwrapped
    raw_env = getattr(base_env, "_env", None)
    if raw_env is None or not hasattr(raw_env, "cube_body_id"):
        return None
    return float(raw_env.sim.data.body_xpos[raw_env.cube_body_id][2])


def evaluate(env, agent: BCAgent):
    checkpoint_step = None if FLAGS.eval_checkpoint_step < 0 else FLAGS.eval_checkpoint_step
    restored_state = checkpoints.restore_checkpoint(
        os.path.abspath(FLAGS.bc_checkpoint_path),
        agent.state,
        step=checkpoint_step,
    )
    agent = agent.replace(state=restored_state)
    actual_step = (
        _latest_checkpoint_step(FLAGS.bc_checkpoint_path)
        if checkpoint_step is None
        else checkpoint_step
    )
    print(f"Evaluating checkpoint {actual_step} without interventions.")

    sampling_rng = jax.random.PRNGKey(FLAGS.train_seed + 1)
    episode_results = []
    for episode_idx in range(FLAGS.eval_n_trajs):
        obs, _ = env.reset()
        done = False
        truncated = False
        start_time = time.time()
        steps = 0
        maximum_cube_height = _cube_center_height(env)
        info = {"succeed": 0}
        while not (done or truncated):
            sampling_rng, key = jax.random.split(sampling_rng)
            actions = agent.sample_actions(
                observations=obs,
                seed=key,
                argmax=FLAGS.eval_argmax,
            )
            actions = np.clip(
                np.asarray(jax.device_get(actions), dtype=np.float32), -1.0, 1.0
            )
            obs, _reward, done, truncated, info = env.step(actions)
            steps += 1
            if FLAGS.eval_max_steps > 0 and steps >= FLAGS.eval_max_steps:
                truncated = True
            cube_height = _cube_center_height(env)
            if cube_height is not None:
                maximum_cube_height = (
                    cube_height
                    if maximum_cube_height is None
                    else max(maximum_cube_height, cube_height)
                )

        result = {
            "episode": episode_idx,
            "success": bool(info.get("succeed", False)),
            "steps": steps,
            "elapsed_seconds": time.time() - start_time,
            "maximum_cube_center_height_m": maximum_cube_height,
        }
        episode_results.append(result)
        print(
            f"Episode {episode_idx + 1}/{FLAGS.eval_n_trajs}: "
            f"success={result['success']}, steps={steps}, "
            f"max_cube_z={maximum_cube_height}"
        )

    successes = sum(result["success"] for result in episode_results)
    summary = {
        "checkpoint_step": actual_step,
        "environment_seed": FLAGS.env_seed,
        "episodes": FLAGS.eval_n_trajs,
        "successes": successes,
        "success_rate": successes / FLAGS.eval_n_trajs,
        "interventions_enabled": False,
        "results": episode_results,
    }
    os.makedirs(FLAGS.bc_checkpoint_path, exist_ok=True)
    output_path = os.path.join(
        FLAGS.bc_checkpoint_path,
        f"policy_only_eval_checkpoint_{actual_step}_seed_{FLAGS.env_seed}.json",
    )
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(f"Success rate: {summary['success_rate']:.3f}")
    print(f"Wrote evaluation results: {output_path}")


def main(_):
    global devices, num_devices, sharding

    if FLAGS.exp_name not in CONFIG_MAPPING:
        raise ValueError(f"Unknown experiment: {FLAGS.exp_name}")
    if not FLAGS.bc_checkpoint_path:
        raise ValueError("--bc_checkpoint_path is required")
    if FLAGS.obs_horizon <= 0:
        raise ValueError("--obs_horizon must be positive")
    if FLAGS.checkpoint_period < 0:
        raise ValueError("--checkpoint_period cannot be negative")
    if FLAGS.batch_size < 0:
        raise ValueError("--batch_size cannot be negative")
    if FLAGS.eval_n_trajs < 0:
        raise ValueError("--eval_n_trajs cannot be negative")
    if FLAGS.eval_max_steps < 0:
        raise ValueError("--eval_max_steps cannot be negative")

    config = CONFIG_MAPPING[FLAGS.exp_name]()
    if FLAGS.batch_size:
        config.batch_size = FLAGS.batch_size
    devices = jax.local_devices()
    num_devices = len(devices)
    sharding = jax.sharding.PositionalSharding(devices)
    if config.batch_size % num_devices != 0:
        raise ValueError("Batch size must be divisible by the JAX device count")

    evaluation_mode = FLAGS.eval_n_trajs > 0
    env = config.get_environment(
        fake_env=not evaluation_mode,
        save_video=FLAGS.save_video and evaluation_mode,
        video_path=FLAGS.video_path,
        classifier=True,
        render_mode=FLAGS.render_mode,
        eval_env=evaluation_mode,
        env_seed=FLAGS.env_seed,
        init_rg_heuristic=False,
        obs_horizon=FLAGS.obs_horizon,
        reduced_policy_camera_rendering=FLAGS.reduced_policy_camera_rendering,
    )
    env = RecordEpisodeStatistics(env)
    if evaluation_mode and FLAGS.eval_fast:
        env.unwrapped.config.SLEEP = False

    try:
        agent = _make_agent(config, env)
        if evaluation_mode:
            evaluate(env, agent)
        else:
            train(config, env, agent)
    finally:
        env.close()


if __name__ == "__main__":
    app.run(main)
