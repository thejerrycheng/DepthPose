"""Train the upstream HumanEgo flow policy on MuJoCo NutAssembly ICTs and optional RGB."""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from sim.humanego_lift.models import create_model, model_source_path, model_source_sha256
from sim.humanego_nut_assembly.config import HumanEgoNutAssemblyConfig
from sim.humanego_nut_assembly.dataset import (
    build_windows,
    fit_position_stats,
    load_demo_episodes,
    resolve_demo_control_frequency,
    resolve_demo_nut_assembly_setup,
    split_window_indices,
)
from sim.object_pose_tasks import add_training_args, apply_training_poses
from sim.paper_recipe import IMAGE_AUG, add_paper_args, describe, finalize_paper_args, total_steps, train
from sim.train_humanego_lift import _resolve_device
from sim.commanded_targets import load_contract, check_demo_contract, contract_sha256


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo-glob", nargs="+", required=True, help="Demo pickle path(s) or glob(s).")
    parser.add_argument("--mode", choices=("ict", "ict_image"), default="ict")
    parser.add_argument("--tcp-target", choices=("observed", "commanded"), default="observed")
    parser.add_argument("--command-contract", help="Required JSON reconstruction contract for commanded targets")
    parser.add_argument("--image-name", default="humanego_static")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--pred-horizon", type=int, default=25)
    parser.add_argument("--vision-embed-dim", type=int, default=384)
    parser.add_argument("--num-decoder-layers", type=int, default=6)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=25000)
    parser.add_argument("--use-aux-obj-dynamics", action="store_true")
    parser.add_argument("--use-aux-visual-foresight", action="store_true")
    parser.add_argument("--use-aux-temporal-contrastive", action="store_true")
    parser.add_argument("--terminal-hold-padding", action="store_true",
                        help="Include late-episode windows by repeating the final target.")
    parser.add_argument("--continuous-grasp-input", action="store_true",
                        help="Feed gripper closure unrounded instead of thresholded at 0.5.")

    add_training_args(parser) 
    add_paper_args(parser)
    args = parser.parse_args()
    finalize_paper_args(args)
    return args


def main() -> None:
    args = _parse_args()

    config = HumanEgoNutAssemblyConfig(
        tcp_target=args.tcp_target,
        command_contract=load_contract(args.command_contract) if args.command_contract else None,
        mode=args.mode,
        image_name=args.image_name,
        pred_horizon=args.pred_horizon,
        vision_embed_dim=args.vision_embed_dim,
        num_decoder_layers=args.num_decoder_layers,
        num_heads=args.num_heads,
        num_inference_steps=args.num_inference_steps,
        use_aux_obj_dynamics=args.use_aux_obj_dynamics,
        use_aux_visual_foresight=args.use_aux_visual_foresight,
        use_aux_temporal_contrastive=args.use_aux_temporal_contrastive,
        terminal_hold_padding=args.terminal_hold_padding,
        continuous_grasp_input=args.continuous_grasp_input,
        use_pre_norm=args.use_pre_norm,
        use_ctx_norm=args.use_ctx_norm,
        loss_weights=None if args.loss_weights is None else dict(
            zip(("w_pos", "w_rot", "w_g", "w_done", "w_flow"), args.loss_weights)),
    )
    config.validate()
    episodes, source_paths = load_demo_episodes(
        args.demo_glob, keep_image_keys=(args.image_name,) if config.use_rgb else ()
    )

    if config.tcp_target == "commanded":
        check_demo_contract(source_paths, config.command_contract)
        
    apply_training_poses(args, config, episodes, source_paths, "nut_assembly")
    successful_ids = np.asarray([
        i for i, episode in enumerate(episodes)
        if bool(episode[-1].get("infos", {}).get("succeed", False))
        and (config.terminal_hold_padding or len(episode) >= config.pred_horizon)
    ], dtype=np.int64)

    if not len(successful_ids):
        raise ValueError("No successful NutAssembly episode is long enough for the prediction horizon")

    stats_train_ids, _ = split_window_indices(successful_ids, args.validation_fraction, args.seed)
    position_stats = fit_position_stats(episodes, successful_ids[stats_train_ids])
    windows = build_windows(
        source_paths, config, image_key=args.image_name, position_stats=position_stats,
        loaded=(episodes, source_paths),
    )
    del episodes  
    config.control_frequency_hz = resolve_demo_control_frequency(windows.source_paths)
    nut_assembly_setup = resolve_demo_nut_assembly_setup(windows.source_paths)
    config.success_hold_steps = int(nut_assembly_setup["post_success_hold_steps"])
    config.validate()
    train_indices, validation_indices = split_window_indices(
        windows.episode_ids, args.validation_fraction, args.seed
    )
    _, batches_per_epoch = total_steps(args, train_indices.size)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = _resolve_device(torch, args.device)
    model = create_model(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    ema_state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir or f"checkpoints/humanego_nut_assembly/{args.mode}_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "task": "nut_assembly",
        "tcp_target": config.tcp_target,
        "command_contract": config.command_contract,
        "command_contract_sha256": contract_sha256(config.command_contract) if config.command_contract else None,
        "target_schema": "humanego_commanded_tcp_v1" if config.tcp_target == "commanded" else "observed_next_tcp_v1",
        "position_stats_source": "observed training-episode TCP positions (unchanged between target modes)",
        "source_paths": windows.source_paths,
        "successful_episode_count": windows.episode_count,
        "window_count": windows.window_count,
        "training_window_count": int(train_indices.size),
        "validation_window_count": int(validation_indices.size),
        "object_pose_source": config.object_pose_source,
        "depth_pose_settings": config.depth_pose_settings,
        "policy_input": {"privileged": "privileged MuJoCo ICTs (hand, nut, peg)",
                         "depth": "ICTs with depth-camera nut/peg poses (hand from robot state)",
                         "triangulation": "ICTs with head-sweep triangulated nut/peg poses (hand from robot state)",
                         }[config.object_pose_source]
                        + (" plus fixed agentview RGB" if config.use_rgb else " only"),
        "static_image_key": args.image_name if config.use_rgb else None,
        "image_augmentation": IMAGE_AUG if args.image_augmentation else None,
        "action_frame": "fixed initial-object anchor; absolute future TCP target",
        "position_stats": {"mean": windows.pos_mean.tolist(), "std": windows.pos_std.tolist()},
        "humanego_model_source": str(model_source_path()),
        "humanego_model_sha256": model_source_sha256(),
        "upstream_model_class": "FlowMatchingModel",
        "control_frequency_hz": config.control_frequency_hz,
        "prediction_horizon_seconds": config.pred_horizon / config.control_frequency_hz,
        "nut_assembly_setup": nut_assembly_setup,
    }
    (output_dir / "config.json").write_text(
        json.dumps({"policy": config.to_dict(), "training": vars(args), "data": metadata}, indent=2),
        encoding="utf-8",
    )
    print(f"Loaded {windows.episode_count} successful episode(s), {windows.window_count} windows; "
          f"training on {train_indices.size}, validation on {validation_indices.size}.")
    print(f"TCP targets={config.tcp_target}; binary gripper targets unchanged.")
    print(f"Device={device}; control rate={config.control_frequency_hz} Hz; "
          f"prediction horizon={config.pred_horizon / config.control_frequency_hz:.2f} s; "
          f"checkpoint directory: {output_dir}")

    print(describe(config, args, batches_per_epoch))
    train(torch, model, optimizer, ema_state, config, windows, train_indices, validation_indices,
          args, device, output_dir, metadata)


if __name__ == "__main__":
    main()
