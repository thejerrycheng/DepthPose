"""Run a trained HumanEgo Lift policy in MuJoCo, optionally streaming to ML2."""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path
import torch

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from sim_env.gripper_action import (
    PANDA_GRIPPER_MAX_FINGER_Q_M,
    panda_q_to_normalized_action,
)
from sim_env.utils.humanego_lift import get_privileged_state
from sim.humanego_lift.config import HumanEgoLiftConfig
from sim.humanego_lift.dataset import make_lift_icts, pose_to_matrix
from sim.humanego_lift.models import create_model, model_source_sha256
from sim_env.configs.lift_env_cfg import LiftEnvConfig
from sim_env.envs.lift_env import PandaLiftGymEnv
from sim.object_pose_tasks import RolloutObjectPoses
from sim.commanded_targets import contract_sha256


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="checkpoint_latest.pt or a numbered checkpoint")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--env-seed", "--seed", dest="env_seed", type=int, default=0, help="Environment seed (--seed is a legacy alias); also the policy seed unless --policy-seed is supplied.")
    parser.add_argument("--policy-seed", type=int, default=None, help="Seed for the fixed flow-sampling noise tensor, independent of environment resets. Defaults to --env-seed.")
    parser.add_argument("--control-freq", type=int, default=None, help="Optional control rate in Hz; must match the checkpoint training rate.")
    parser.add_argument("--cube-placement-mode", choices=("fixed", "jitter", "random"), default=None,
                        help="Override checkpoint cube placement for a variation test.")
    parser.add_argument("--cube-x-m", type=float, default=None, help="Override cube table-relative x center.")
    parser.add_argument("--cube-y-m", type=float, default=None, help="Override cube table-relative y center.")
    parser.add_argument("--cube-yaw-deg", type=float, default=None, help="Override cube yaw center in degrees.")
    parser.add_argument("--cube-jitter-xy-m", type=float, default=None, help="Override cube x/y jitter half-width.")
    parser.add_argument("--cube-jitter-yaw-deg", type=float, default=None, help="Override cube yaw jitter half-width.")
    parser.add_argument("--vary-robot-start", action="store_true", help="Disable the checkpoint's fixed Panda joint start.")
    parser.add_argument("--initial-gripper-closed", action="store_true", help="Override the demonstrated open-finger reset.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--noise-scale", type=float, default=1.0)
    parser.add_argument("--resample-noise", action="store_true", help="Draw fresh flow noise at every replan")
    parser.add_argument("--exec-horizon", type=int, default=8, help="Number of predicted control steps to execute before replanning.")
    parser.add_argument("--policy-done-threshold", type=float, default=0.5, help="Stop after a chunk when the upstream done head exceeds this probability.")
    parser.add_argument("--grasp-threshold", type=float, default=0.5)
    parser.add_argument("--target-position-ema", type=float, default=0.5, help="Upstream controller's previous-command weight.")
    parser.add_argument("--target-rotation-ema", type=float, default=0.5, help="Upstream controller's previous-command weight.")
    parser.add_argument("--max-target-position-step-m", type=float, default=0.05)
    parser.add_argument("--disable-target-smoothing", action="store_true", help="Disable upstream-style target EMA/Slerp and safety cage for responsiveness tests.")
    parser.add_argument("--show-mujoco-viewer", action="store_true")
    parser.add_argument("--viewer-width", type=int, default=1024)
    parser.add_argument("--viewer-height", type=int, default=768)
    parser.add_argument("--no-realtime", action="store_true", help="Do not pace simulation at its configured control period")
    parser.add_argument("--stream-to-ml2", action="store_true")
    parser.add_argument("--ml2-host", default="192.168.42.129")
    parser.add_argument("--ml2-port", type=int, default=50002)
    parser.add_argument("--ml2-every-n-steps", type=int, default=1)
    parser.add_argument("--ml2-wait-for-response", action="store_true")
    parser.add_argument("--output-json", default=None)
    from sim.object_pose_tasks import add_rollout_args

    add_rollout_args(parser)  # --object-pose-source, --depth-pose-camera, --depth-object-tracking
    parser.add_argument("--ignore-policy-done", action="store_true", help="Ignore the policy done prediction, stop on environment termination or step limit.")
    return parser.parse_args()


def _load_checkpoint(torch, path: Path, device):
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:  
        checkpoint = torch.load(path, map_location=device)
    allowed = {field.name for field in fields(HumanEgoLiftConfig)}
    config = HumanEgoLiftConfig(**{
        key: value for key, value in checkpoint["config"].items() if key in allowed
    })
    config.validate()
    if config.tcp_target == "commanded":
        metadata = checkpoint.get("metadata", {})

        if (metadata.get("tcp_target") != "commanded"
                or metadata.get("command_contract_sha256") != contract_sha256(config.command_contract)):
            raise ValueError("Commanded-target checkpoint metadata/contract mismatch")
    return checkpoint, config


def _resolve_device(torch, requested: str):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _rollout_lift_setup(checkpoint: dict, args: argparse.Namespace) -> dict:
    recorded = checkpoint.get("metadata", {}).get("lift_setup", {})
    center = recorded.get("cube_placement_xy_m", [0.0, 0.0])
    if len(center) != 2:
        raise ValueError("Checkpoint cube placement center must have two coordinates")
        
    qpos = recorded.get("robot_initial_qpos")
    start_mode = recorded.get("robot_start_mode", "fixed")
    robot_fixed = start_mode == "fixed" and not args.vary_robot_start
    setup = {
        "CUBE_PLACEMENT_MODE": args.cube_placement_mode or recorded.get("cube_placement_mode", "random"),
        "CUBE_PLACEMENT_XY_M": (
            center[0] if args.cube_x_m is None else args.cube_x_m,
            center[1] if args.cube_y_m is None else args.cube_y_m,
        ),
        "CUBE_PLACEMENT_YAW_RAD": (
            recorded.get("cube_placement_yaw_rad", 0.0)
            if args.cube_yaw_deg is None else float(np.deg2rad(args.cube_yaw_deg))
        ),
        "CUBE_JITTER_XY_M": (
            recorded.get("cube_jitter_xy_m", 0.005)
            if args.cube_jitter_xy_m is None else args.cube_jitter_xy_m
        ),
        "CUBE_JITTER_YAW_RAD": (
            recorded.get("cube_jitter_yaw_rad", float(np.deg2rad(10.0)))
            if args.cube_jitter_yaw_deg is None else float(np.deg2rad(args.cube_jitter_yaw_deg))
        ),
        "LOCK_FIRST_RESET_ROBOT_JOINTS": robot_fixed,
        "ROBOT_INITIAL_QPOS": qpos if robot_fixed else None,
        "INITIAL_GRIPPER_OPEN": (
            False if args.initial_gripper_closed else recorded.get("initial_gripper_open", True)
        ),
    }
    if start_mode == "robosuite_default":
        setup["ROBOT_INITIALIZATION_NOISE"] = "default"
        setup["ROBOT_INITIAL_QPOS_CENTER"] = None
    return setup


def _matrix_to_action_target(flow_action: np.ndarray, anchor_pose_world, pos_mean, pos_std):
    relative = np.eye(4, dtype=np.float64)
    relative[:3, 3] = np.asarray(flow_action[:3], dtype=np.float64) * np.asarray(pos_std) + np.asarray(pos_mean)
    relative[:3, :3] = _rotation6d_numpy_to_matrix(flow_action[3:9])
    return pose_to_matrix(anchor_pose_world) @ relative


def _rotation6d_numpy_to_matrix(rotation6d: np.ndarray) -> np.ndarray:
    columns = np.asarray(rotation6d, dtype=np.float64).reshape(3, 2)
    first, second = columns[:, 0], columns[:, 1]
    first_norm = np.linalg.norm(first)

    if first_norm < 1e-8:
        first = np.array([1.0, 0.0, 0.0])

    else:
        first = first / first_norm
    second = second - np.dot(first, second) * first
    second_norm = np.linalg.norm(second)

    if second_norm < 1e-8:
        basis = np.eye(3)[np.argmin(np.abs(first))]
        second = basis - np.dot(first, basis) * first
        second_norm = np.linalg.norm(second)

    second = second / second_norm
    third = np.cross(first, second)
    return np.column_stack([first, second, third])


class _TrajectorySmoother:
    """MuJoCo-side equivalent of HumanEgo's per-arm target smoothing."""

    def __init__(self, alpha_pos: float, alpha_rot: float, max_pos_step: float):
        self.alpha_pos = alpha_pos
        self.alpha_rot = alpha_rot
        self.max_pos_step = max_pos_step
        self.previous: np.ndarray | None = None

    def smooth(self, target: np.ndarray) -> np.ndarray:
        if self.previous is None:
            result = target.copy()
        else:
            result = np.eye(4, dtype=np.float64)
            result[:3, 3] = self.alpha_pos * self.previous[:3, 3] + (1.0 - self.alpha_pos) * target[:3, 3]
            step = result[:3, 3] - self.previous[:3, 3]
            distance = float(np.linalg.norm(step))

            if distance > self.max_pos_step:
                result[:3, 3] = self.previous[:3, 3] + step * (self.max_pos_step / distance)
            keyframes = Rotation.from_matrix(np.stack([self.previous[:3, :3], target[:3, :3]]))
            result[:3, :3] = Slerp([0.0, 1.0], keyframes)([1.0 - self.alpha_rot]).as_matrix()[0]
        self.previous = result
        return result  


def _policy_action_to_env_action(base_env, flow_action, anchor_pose_world, pos_mean, pos_std, *, smoother=None, grasp_threshold=0.5):
    target_world = _matrix_to_action_target(
        flow_action,
        anchor_pose_world,
        pos_mean,
        pos_std,
    )
    if smoother is not None:
        target_world = smoother.smooth(target_world)

    target_base = base_env.get_world_to_base_transformation_matrix() @ target_world
    current_base_pose = base_env._get_tcp_pose(frame="base")
    current_rotation = Rotation.from_quat(current_base_pose[3:])
    target_rotation = Rotation.from_matrix(target_base[:3, :3])
    rotation_delta = (target_rotation * current_rotation.inv()).as_euler("xyz")
    translation_scale = float(base_env.config.ACTION_SCALE[0])
    rotation_scale = float(base_env.config.ACTION_SCALE[1])

    if translation_scale == 0.0 or rotation_scale == 0.0:
        raise ValueError("Lift action scaling cannot be zero")

    grasp_value = float(flow_action[9])
    finger_q = (                                                                   
       0.0                                                                        
       if grasp_value > grasp_threshold                                           
       else PANDA_GRIPPER_MAX_FINGER_Q_M                                          
    )

    gripper_action = panda_q_to_normalized_action(finger_q)
    action = np.concatenate([
        (target_base[:3, 3] - current_base_pose[:3]) / translation_scale,
        rotation_delta / rotation_scale,
        [gripper_action],
    ]).astype(np.float32)
    return np.clip(action, base_env.action_space.low, base_env.action_space.high)


def _rgb_tensor(torch, observation, image_key, device, config):
    if not config.use_rgb:
        return torch.zeros(
            (1, 3, config.image_height, config.image_width),
            dtype=torch.float32, device=device,
        )
    images = observation.get("images", {})
    if image_key not in images:
        raise KeyError(f"Environment observation is missing required camera {image_key!r}")
    image = np.asarray(images[image_key])

    if image.shape != (config.image_height, config.image_width, 3):
        raise ValueError(
            f"Camera {image_key!r} produced {image.shape}; expected "
            f"{(config.image_height, config.image_width, 3)}"
        )
    return torch.as_tensor(image, device=device, dtype=torch.float32).permute(2, 0, 1)[None] / 255.0


def _draw_noise(torch, generator, shape, device, scale):
    return torch.randn(shape, dtype=torch.float32, device=device, generator=generator) * float(scale)


def main() -> None:
    args = _args()
    if args.episodes < 1 or args.max_steps < 1:
        raise ValueError("episodes and max-steps must be positive")
    if args.ml2_every_n_steps < 1:
        raise ValueError("ml2-every-n-steps must be at least 1")
    if args.viewer_width < 1 or args.viewer_height < 1:
        raise ValueError("viewer dimensions must be positive")
    if args.exec_horizon < 1 or not 0.0 < args.policy_done_threshold < 1.0:
        raise ValueError("exec-horizon must be positive and policy-done-threshold must be in (0, 1)")
    if not 0.0 < args.grasp_threshold < 1.0 or not 0.0 <= args.target_position_ema < 1.0 or not 0.0 <= args.target_rotation_ema < 1.0 or args.max_target_position_step_m <= 0:
        raise ValueError("Grasp/EMA thresholds must be in range and target max step must be positive")

    checkpoint_path = Path(args.checkpoint)
    device = _resolve_device(torch, args.device)
    checkpoint, config = _load_checkpoint(torch, checkpoint_path, device)
    expected_source_hash = checkpoint.get("metadata", {}).get("humanego_model_sha256")

    if not expected_source_hash:
        raise ValueError("Checkpoint predates the upstream HumanEgo integration; retrain with the current trainer")
    actual_source_hash = model_source_sha256()

    if actual_source_hash != expected_source_hash:
        raise ValueError("HumanEgo FlowMatchingModel.py differs from the source used for training")
    stats = checkpoint.get("metadata", {}).get("position_stats")

    if not stats or set(stats) != {"mean", "std"}:
        raise ValueError("Checkpoint has no HumanEgo position normalization statistics")
    pos_mean = np.asarray(stats["mean"], dtype=np.float64)
    pos_std = np.asarray(stats["std"], dtype=np.float64)

    if pos_mean.shape != (3,) or pos_std.shape != (3,) or not np.isfinite(pos_mean).all() or not np.isfinite(pos_std).all() or np.any(pos_std <= 0):
        raise ValueError("Checkpoint position normalization statistics are invalid")
    lift_setup = _rollout_lift_setup(checkpoint, args)

    if args.control_freq is not None and args.control_freq != config.control_frequency_hz:
        raise ValueError(
            f"Rollout requested {args.control_freq} Hz but checkpoint was trained on "
            f"{config.control_frequency_hz} Hz demonstrations. Use a matching checkpoint."
        )

    model = create_model(config).to(device)
    model.load_state_dict(checkpoint.get("ema_model") or checkpoint["model"])
    model.eval()
    sampler_generator = torch.Generator(device=device)
    policy_seed = args.env_seed if args.policy_seed is None else args.policy_seed
    sampler_generator.manual_seed(policy_seed)

    noise_shape = (1, config.pred_horizon, model.action_dim)
    fixed_noise = _draw_noise(torch, sampler_generator, noise_shape, device, args.noise_scale)

    env_config = type(
        "HumanEgoLiftRolloutConfig",
        (LiftEnvConfig,),
        {
            "SEED": args.env_seed,
            "IMAGE_OBS": config.use_rgb,
            "SLEEP": not args.no_realtime,
            "MAX_EPISODE_LENGTH": args.max_steps,
            "CONTROL_FREQ": config.control_frequency_hz,
            "LIFT_SUCCESS_HEIGHT_M": config.lift_success_height_m,
            "DESKTOP_RENDER_SIZE": (args.viewer_width, args.viewer_height),
            **lift_setup,
        },
    )
    render_mode = "human" if args.show_mujoco_viewer else "rgb_array"
    env = PandaLiftGymEnv(config=env_config, render_mode=render_mode)
    poses = RolloutObjectPoses(args, config, env, "lift", get_privileged_state)
    streamer = None
    summaries: list[dict] = []

    try:
        if config.tcp_target == "commanded":
            from sim.commanded_targets import check_rollout_matches_contract
            check_rollout_matches_contract(env, config)
        if args.stream_to_ml2:
            from sim_env.utils.ml2_scene_stream import MujocoSceneStreamer

            streamer = MujocoSceneStreamer(
                host=args.ml2_host,
                port=args.ml2_port,
                wait_for_response=args.ml2_wait_for_response,
                every_n_steps=args.ml2_every_n_steps,
            )
            streamer.attach(env)

        for episode_idx in range(args.episodes):
            observation, _info = env.reset()
            robot = env._env.robots[0]                                                     
            initial_robot_qpos = [                                                         
                env._env.sim.data.qpos[robot._ref_joint_pos_indexes].copy().tolist()       
            ] 
            smoother = None if args.disable_target_smoothing else _TrajectorySmoother(
                args.target_position_ema, args.target_rotation_ema,
                args.max_target_position_step_m,
            )
            initial_used, initial_privileged = poses.start_episode()
            current = (initial_used, initial_privileged)
            anchor_pose_world = initial_used["cube_pose_world"]

            if streamer is not None:
                streamer.send(env)

            max_cube_z = float(env._env.sim.data.body_xpos[env._env.cube_body_id][2])
            succeeded = False
            last_info: dict = {}

            executed_steps = 0
            predicted_done = False

            while executed_steps < args.max_steps:
                privileged, _ = current  
                ict = make_lift_icts(
                    privileged["tcp_pose_world"],
                    privileged["cube_pose_world"],
                    anchor_pose_world,
                    pos_mean,
                    pos_std,
                    grasp=privileged["grasp"],
                    continuous_grasp=config.continuous_grasp_input,
                )
                ict_tensor = torch.as_tensor(ict, dtype=torch.float32, device=device)[None]
                ict_mask = torch.ones((1, config.max_ict), dtype=torch.bool, device=device)
                image_tensor = _rgb_tensor(
                    torch, observation, config.image_name, device, config
                )
                flow_sample = (
                    _draw_noise(torch, sampler_generator, noise_shape, device, args.noise_scale)
                    if args.resample_noise else fixed_noise.clone()
                )

                with torch.no_grad():
                    for ode_step in range(config.num_inference_steps):
                        time = torch.full(
                            (1, 1), ode_step / config.num_inference_steps,
                            dtype=torch.float32, device=device,
                        )
                        output = model(
                            x_rgb=image_tensor, x_ict=ict_tensor, ict_mask=ict_mask,
                            x_t=flow_sample, t=time,
                        )
                        flow_sample = flow_sample + output["v_pred"] / config.num_inference_steps
                    predicted_done = bool(torch.sigmoid(output["done_logit"])[0, 0].item() > args.policy_done_threshold)
                trajectory = flow_sample[0].detach().cpu().numpy()

                grasp_plan = trajectory[:, 9]                                                  
                close_indices = np.flatnonzero(grasp_plan > args.grasp_threshold)              
                                                                                                
                print(                                                                         
                    f"replan_at={executed_steps} "                                             
                    f"grasp_range=[{grasp_plan.min():.3f}, {grasp_plan.max():.3f}] "           
                    f"first_close_offset="                                                     
                    f"{int(close_indices[0]) if close_indices.size else 'none'}",              
                    flush=True,                                                                
                )       

                terminal = False
                for chunk_step in range(min(args.exec_horizon, config.pred_horizon, args.max_steps - executed_steps)):
                    action = _policy_action_to_env_action(
                        env, trajectory[chunk_step], anchor_pose_world, pos_mean, pos_std,
                        smoother=smoother, grasp_threshold=args.grasp_threshold,
                    )
                    observation, _reward, done, truncated, last_info = env.step(action)
                    executed_steps += 1
                    current = poses.after_step(gripper_command=float(action[6])) 
                    cube_z = float(env._env.sim.data.body_xpos[env._env.cube_body_id][2])
                    max_cube_z = max(max_cube_z, cube_z)
                    succeeded = succeeded or bool(last_info.get("succeed", False))

                    if done or truncated:
                        terminal = True
                        break
               
                if terminal or (predicted_done and not args.ignore_policy_done):
                    break

            summaries.append({
                "episode": episode_idx,
                "env_seed": args.env_seed,
                "policy_seed": policy_seed,
                "steps": executed_steps,
                "success": bool(succeeded),
                "policy_done": predicted_done,
                "max_cube_center_world_z_m": max_cube_z,
                "success_threshold_world_z_m": config.lift_success_height_m,
                "control_frequency_hz": config.control_frequency_hz,
                "cube_placement_mode": env_config.CUBE_PLACEMENT_MODE,
                "initial_cube_pose_world": initial_privileged["cube_pose_world"],
                "initial_cube_pose_used": initial_used["cube_pose_world"],
                "object_pose_error_m": poses.episode_errors(),
                "initial_tcp_pose_world": initial_privileged["tcp_pose_world"],
                "initial_robot_qpos": initial_robot_qpos,
                "mode": config.mode,
                "resample_noise": bool(args.resample_noise),
            })
            print(json.dumps(summaries[-1]))

    finally:
        if streamer is not None:
            streamer.close()
        poses.close()
        env.close()

    result = {
        "env_seed": args.env_seed,
        "policy_seed": policy_seed,
        "checkpoint": str(checkpoint_path.resolve()),
        "tcp_target": config.tcp_target,
        **poses.result_fields(),
        "policy_mode": config.mode,
        "episodes": summaries,
        "success_rate": float(np.mean([item["success"] for item in summaries])),
        "resample_noise": bool(args.resample_noise),
    }

    if args.output_json:
        output = Path(args.output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Wrote rollout summary to {output}")

    print(
        f"Closed-loop success: {sum(x['success'] for x in summaries)}/{len(summaries)} "
        f"({result['success_rate']:.1%}); checkpoint mode={config.mode}."
    )


if __name__ == "__main__":
    main()
