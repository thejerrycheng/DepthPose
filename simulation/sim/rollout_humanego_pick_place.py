"""Run a trained HumanEgo PickPlace policy in MuJoCo"""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch


from sim.humanego_lift.models import create_model, model_source_sha256
from sim.commanded_targets import check_rollout_matches_contract
from sim.object_pose_tasks import RolloutObjectPoses, add_rollout_args
from sim.humanego_pick_place.config import HumanEgoPickPlaceConfig
from sim.humanego_pick_place.dataset import make_pick_place_icts
from sim.rollout_humanego_lift import (
    _TrajectorySmoother,
    _draw_noise,
    _policy_action_to_env_action,
    _resolve_device,
    _rgb_tensor,
)
from sim_env.utils.humanego_pick_place import get_privileged_state
from sim.commanded_targets import contract_sha256
from sim_env.configs.pick_place_env_cfg import PickPlaceEnvConfig
from sim_env.envs.pick_place_env import PandaPickPlaceGymEnv


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--env-seed", type=int, default=0)
    parser.add_argument("--policy-seed", type=int, default=None, help="Defaults to --env-seed.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--noise-scale", type=float, default=1.0)
    parser.add_argument("--resample-noise", action="store_true", help="Draw fresh flow noise at every replan.")
    parser.add_argument("--exec-horizon", type=int, default=8)
    parser.add_argument("--policy-done-threshold", type=float, default=0.5)
    parser.add_argument("--ignore-policy-done", action="store_true")
    parser.add_argument("--grasp-threshold", type=float, default=0.5)
    parser.add_argument("--target-position-ema", type=float, default=0.5)
    parser.add_argument("--target-rotation-ema", type=float, default=0.5)
    parser.add_argument("--max-target-position-step-m", type=float, default=0.05)
    parser.add_argument("--disable-target-smoothing", action="store_true")
    parser.add_argument("--show-mujoco-viewer", action="store_true")
    parser.add_argument("--no-realtime", action="store_true")
    parser.add_argument("--output-json", default=None)
    add_rollout_args(parser)  
    return parser.parse_args()


def _load_checkpoint(torch, path: Path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    allowed = {field.name for field in fields(HumanEgoPickPlaceConfig)}
    config = HumanEgoPickPlaceConfig(**{k: v for k, v in checkpoint["config"].items() if k in allowed})
    config.validate()
    metadata = checkpoint.get("metadata", {})

    if config.tcp_target == "commanded":
        if (metadata.get("tcp_target") != "commanded"
                or metadata.get("command_contract_sha256") != contract_sha256(config.command_contract)):
            raise ValueError("Commanded-target checkpoint metadata/contract mismatch")

    if metadata.get("humanego_model_sha256") != model_source_sha256():
        raise ValueError("HumanEgo FlowMatchingModel.py differs from the source used for training")

    if metadata.get("task") != "pick_place":
        raise ValueError("Checkpoint was not trained with the PickPlace trainer")
    return checkpoint, config


def _env_setup(checkpoint: dict) -> dict:
    """PickPlace env settings recorded with the training demos."""
    recorded = checkpoint["metadata"].get("pick_place_setup", {})
    start_mode = recorded.get("robot_start_mode", "robosuite_default")
    return {
        "OBJECT_TYPE": recorded.get("object_type", "bread"),
        "INITIAL_GRIPPER_OPEN": recorded.get("initial_gripper_open", True),
        "SUCCESS_HOLD_STEPS": int(recorded.get("post_success_hold_steps", 15)),
        "ROBOT_INITIALIZATION_NOISE": (
            "default" if start_mode == "robosuite_default"
            else recorded.get("robot_initialization_noise", "default")
        ),
        "LOCK_FIRST_RESET_ROBOT_JOINTS": False,
        "ROBOT_INITIAL_QPOS": None,
    }


def main() -> None:
    args = _args()
    device = _resolve_device(torch, args.device)
    checkpoint_path = Path(args.checkpoint)
    checkpoint, config = _load_checkpoint(torch, checkpoint_path, device)
    stats = checkpoint["metadata"]["position_stats"]
    pos_mean = np.asarray(stats["mean"], dtype=np.float64)
    pos_std = np.asarray(stats["std"], dtype=np.float64)

    model = create_model(config).to(device)
    model.load_state_dict(checkpoint.get("ema_model") or checkpoint["model"])
    model.eval()
    policy_seed = args.env_seed if args.policy_seed is None else args.policy_seed
    sampler_generator = torch.Generator(device=device)
    sampler_generator.manual_seed(policy_seed)
    noise_shape = (1, config.pred_horizon, model.action_dim)
    fixed_noise = _draw_noise(torch, sampler_generator, noise_shape, device, args.noise_scale)

    setup = _env_setup(checkpoint)
    env_config = type("HumanEgoPickPlaceRolloutConfig", (PickPlaceEnvConfig,), {
        "SEED": args.env_seed,
        "IMAGE_OBS": config.use_rgb,
        "SLEEP": not args.no_realtime,
        "MAX_EPISODE_LENGTH": args.max_steps,
        "CONTROL_FREQ": config.control_frequency_hz,
        **setup,
    })
    env = PandaPickPlaceGymEnv(config=env_config, render_mode="human" if args.show_mujoco_viewer else "rgb_array")
    success_streak_needed = env_config.SUCCESS_HOLD_STEPS + 1
    poses = RolloutObjectPoses(args, config, env, "pick_place", get_privileged_state)
    summaries: list[dict] = []
    try:
        if config.tcp_target == "commanded":
            check_rollout_matches_contract(env, config)

        for episode_idx in range(args.episodes):
            observation, _ = env.reset()
            initial, initial_true = poses.start_episode()
            current = (initial, initial_true)
            reference_pose_world = initial["anchor_pose_world"]  # fixed anchor frame
            smoother = None if args.disable_target_smoothing else _TrajectorySmoother(
                args.target_position_ema, args.target_rotation_ema, args.max_target_position_step_m,
            )
            max_object_z = float(initial_true["anchor_pose_world"][2])
            ever_in_bin = False
            best_streak = 0
            executed_steps = 0
            predicted_done = False

            while executed_steps < args.max_steps:
                state, _ = current
                ict = make_pick_place_icts(
                    state["tcp_pose_world"], state["anchor_pose_world"], state["other_pose_world"],
                    reference_pose_world, pos_mean, pos_std,
                    grasp=state["grasp"], continuous_grasp=config.continuous_grasp_input,
                )
                ict_tensor = torch.as_tensor(ict, dtype=torch.float32, device=device)[None]
                ict_mask = torch.ones((1, config.max_ict), dtype=torch.bool, device=device)
                image_tensor = _rgb_tensor(torch, observation, config.image_name, device, config)
                flow_sample = (
                    _draw_noise(torch, sampler_generator, noise_shape, device, args.noise_scale)
                    if args.resample_noise else fixed_noise.clone()
                )
                with torch.no_grad():
                    for ode_step in range(config.num_inference_steps):
                        t = torch.full((1, 1), ode_step / config.num_inference_steps, device=device)
                        output = model(x_rgb=image_tensor, x_ict=ict_tensor, ict_mask=ict_mask, x_t=flow_sample, t=t)
                        flow_sample = flow_sample + output["v_pred"] / config.num_inference_steps
                    predicted_done = bool(torch.sigmoid(output["done_logit"])[0, 0].item() > args.policy_done_threshold)
                trajectory = flow_sample[0].cpu().numpy()

                terminal = False

                for chunk_step in range(min(args.exec_horizon, config.pred_horizon, args.max_steps - executed_steps)):
                    action = _policy_action_to_env_action(
                        env, trajectory[chunk_step], reference_pose_world, pos_mean, pos_std,
                        smoother=smoother, grasp_threshold=args.grasp_threshold,
                    )
                    observation, _reward, done, truncated, info = env.step(action)
                    executed_steps += 1
                    current = poses.after_step(gripper_command=float(action[6]))  # estimates updated every step, as in training
                    max_object_z = max(max_object_z, float(env.get_object_position_world()[2]))
                    ever_in_bin = ever_in_bin or bool(info.get("pick_place_in_bin_succeed", 0))
                    best_streak = max(best_streak, int(info.get("pick_place_success_streak", 0)))
                    if done or truncated:
                        terminal = True
                        break
                        
                if terminal or (predicted_done and not args.ignore_policy_done):
                    break

            final_object = env.get_object_position_world()
            target = env.get_target_position_world()
            summaries.append({
                "episode": episode_idx,
                "env_seed": args.env_seed,
                "policy_seed": policy_seed,
                "steps": executed_steps,
                "success": best_streak >= success_streak_needed,
                "ever_in_bin": ever_in_bin,
                "best_success_streak": best_streak,
                "success_streak_needed": success_streak_needed,
                "policy_done": predicted_done,
                "max_object_center_world_z_m": max_object_z,
                "final_object_to_target_xy_m": float(np.linalg.norm(final_object[:2] - target[:2])),
                "initial_object_pose_world": initial_true["anchor_pose_world"],
                "initial_object_pose_used": initial["anchor_pose_world"],
                "object_pose_error_m": poses.episode_errors(),
                "initial_tcp_pose_world": initial["tcp_pose_world"],
                "object_type": setup["OBJECT_TYPE"],
                "mode": config.mode,
                "resample_noise": bool(args.resample_noise),
            })
            print(json.dumps(summaries[-1]))
    finally:
        poses.close()
        env.close()

    result = {
        "task": "pick_place",
        **poses.result_fields(),
        "env_seed": args.env_seed,
        "policy_seed": policy_seed,
        "checkpoint": str(checkpoint_path.resolve()),
        "policy_mode": config.mode,
        "tcp_target": config.tcp_target,
        "controller_kp": np.asarray(env._env.robots[0].part_controllers["right"].kp).tolist(),
        "episodes": summaries,
        "success_rate": float(np.mean([s["success"] for s in summaries])),
        "resample_noise": bool(args.resample_noise),
    }
    if args.output_json:
        output = Path(args.output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Wrote rollout summary to {output}")
    print(f"Closed-loop success: {sum(s['success'] for s in summaries)}/{len(summaries)} "
          f"({result['success_rate']:.1%}); checkpoint mode={config.mode}.")


if __name__ == "__main__":
    main()
