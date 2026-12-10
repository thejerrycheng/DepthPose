"""Train the upstream HumanEgo flow policy on MuJoCo Lift ICTs and optional RGB."""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from sim.humanego_lift.config import HumanEgoLiftConfig
from sim.humanego_lift.dataset import (
    build_windows,
    fit_position_stats,
    load_demo_episodes,
    resolve_demo_control_frequency,
    resolve_demo_lift_setup,
    split_window_indices,
)
from sim.humanego_lift.models import create_model, model_source_path, model_source_sha256
from sim.object_pose_tasks import add_training_args
from sim.paper_recipe import add_paper_args, finalize_paper_args 
from sim.commanded_targets import check_demo_contract, contract_sha256, load_contract
from sim.paper_recipe import IMAGE_AUG, describe, total_steps, train
from sim.object_pose_tasks import apply_training_poses


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo-glob", nargs="+", required=True, help="Demo pickle path(s) or glob(s).")
    parser.add_argument("--mode", choices=("ict", "ict_image"), default="ict")
    parser.add_argument("--tcp-target", choices=("observed", "commanded"), default="observed")
    parser.add_argument("--command-contract", help="Required JSON reconstruction contract for commanded targets "
                                                   "(cfg/training/lift_commanded_v1.json)")
    parser.add_argument("--image-name", default="humanego_static")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--pred-horizon", type=int, default=50)
    parser.add_argument("--vision-embed-dim", type=int, default=384)
    parser.add_argument("--num-decoder-layers", type=int, default=6)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--control-freq", type=int, default=None, help="Expected demonstration control rate in Hz; otherwise read demo metadata (legacy default: 30).")
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--overfit", action="store_true", help="Disable episode validation; useful for a pipeline overfit check.")
    parser.add_argument("--overfit-episodes", type=int, default=0, help="When >0, train only on the first N episodes; requires --overfit.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a torch device name.")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--use-aux-obj-dynamics", action="store_true")
    parser.add_argument("--use-aux-visual-foresight", action="store_true")
    parser.add_argument("--use-aux-temporal-contrastive", action="store_true")
    parser.add_argument("--terminal-hold-padding", action="store_true", help="Include late-epsode windows by repeatijng the final successful target.")
    parser.add_argument("--continuous-grasp-input", action="store_true", help="Feed the gripper closure (1 - open fraction) to the policy unrounded instead of thresholded at 0.5.")

    add_training_args(parser)
    add_paper_args(parser)
    args = parser.parse_args()
    finalize_paper_args(args)
    return args


def _resolve_device(torch, requested: str):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _index_arrays(arrays: dict[str, np.ndarray], indices: np.ndarray) -> dict[str, np.ndarray]:
    return {key: value[indices] for key, value in arrays.items()}


def _batch(torch, arrays: dict[str, np.ndarray], indices: np.ndarray, device, config):
    result = {
        "x_ict": torch.as_tensor(arrays["icts"][indices], dtype=torch.float32, device=device),
        "ict_mask": torch.as_tensor(arrays["ict_mask"][indices], dtype=torch.bool, device=device),
        "actions": torch.as_tensor(arrays["actions"][indices], dtype=torch.float32, device=device),
        "objects": torch.as_tensor(arrays["objects"][indices], dtype=torch.float32, device=device),
        "future_icts": torch.as_tensor(arrays["future_icts"][indices], dtype=torch.float32, device=device),
        "future_ict_mask": torch.as_tensor(arrays["future_ict_mask"][indices], dtype=torch.bool, device=device),
        "done": torch.as_tensor(arrays["done"][indices], dtype=torch.float32, device=device),
    }
    if "images" in arrays:
        images = torch.as_tensor(arrays["images"][indices], dtype=torch.float32, device=device)
        result["x_rgb"] = images.permute(0, 3, 1, 2).contiguous() / 255.0

    else:
        result["x_rgb"] = torch.zeros(
            (len(indices), 3, config.image_height, config.image_width),
            dtype=torch.float32, device=device,
        )

    if "foresight" in arrays:
        result["foresight"] = torch.as_tensor(arrays["foresight"][indices], dtype=torch.float32, device=device)
    return result


DEFAULT_LOSS_WEIGHTS = {"w_pos": 2.0, "w_rot": 1.0, "w_g": 10.0, "w_done": 5.0, "w_flow": 3.0}
PAPER_LOSS_WEIGHTS = {"w_pos": 5.0, "w_rot": 1.0, "w_g": 10.0, "w_done": 0.2, "w_flow": 1.0}


def _compute_loss(torch, model, config, batch, *, generator=None):
    actions = batch["actions"]
    target_flow = actions
    if config.use_aux_obj_dynamics:
        target_flow = torch.cat([target_flow, batch["objects"]], dim=-1)

    noise = torch.randn(
        target_flow.shape,
        dtype=target_flow.dtype,
        device=target_flow.device,
        generator=generator,
    )

    time = torch.rand(
        (target_flow.shape[0], 1),
        dtype=target_flow.dtype,
        device=target_flow.device,
        generator=generator,
    )

    blend = time[:, :, None]
    noisy_target = noise + blend * (target_flow - noise)
    target_velocity = target_flow - noise
    output = model(
        x_rgb=batch["x_rgb"], x_ict=batch["x_ict"], ict_mask=batch["ict_mask"],
        x_t=noisy_target, t=time,
    )
    targets = {"v_target": target_velocity, "y_done": batch["done"]}

    if config.use_aux_visual_foresight:
        targets["y_2d_trace"] = batch["foresight"]

    if config.use_aux_temporal_contrastive:
        targets["x_ict_future"] = batch["future_icts"]
        targets["ict_mask_future"] = batch["future_ict_mask"]

    losses = model.compute_loss(
        output, targets,
        weights=dict(getattr(config, "loss_weights", None) or DEFAULT_LOSS_WEIGHTS),
        loss_lambdas={"lambda_foresight": config.visual_foresight_loss_weight,
                      "lambda_contrastive": config.temporal_aux_loss_weight},
    )
    return losses["loss"], {key: value.detach() for key, value in losses.items()}


def _evaluate(torch, model, config, arrays, indices, batch_size, device, seed):
    if not len(indices):
        return {}

    model.eval()
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    totals: dict[str, float] = {}
    batch_count = 0

    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            selected = indices[start : start + batch_size]
            batch = _batch(torch, arrays, selected, device, config)
            _loss, metrics = _compute_loss(torch, model, config, batch, generator=generator)

            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + float(value.cpu())
            batch_count += 1
    model.train()
    return {f"validation_{key}": value / batch_count for key, value in totals.items()}


def _checkpoint_payload(model, optimizer, ema_state, config, step, metadata):
    return {
        "model": model.state_dict(),
        "ema_model": ema_state,
        "optimizer": optimizer.state_dict(),
        "config": config.to_dict(),
        "step": int(step),
        "metadata": metadata,
    }


def _save_checkpoint(torch, path: Path, model, optimizer, ema_state, config, step, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(_checkpoint_payload(model, optimizer, ema_state, config, step, metadata), path)


def main() -> None:
    args = _parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.log_every < 1 or args.save_every < 1:
        raise ValueError("steps, batch-size, log-every, and save-every must be positive")
    if not 0.0 <= args.validation_fraction < 1.0:
        raise ValueError("validation-fraction must be in [0, 1)")
    if args.overfit_episodes < 0:
        raise ValueError("overfit-episodes cannot be negative")
    if args.overfit_episodes and not args.overfit:
        raise ValueError("--overfit-episodes requires --overfit")
    if args.overfit and args.overfit_episodes == 0:
        pass

    config = HumanEgoLiftConfig(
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
    # Strip camera frames while loading: ict mode reads none, ict_image only one.
    episodes, source_paths = load_demo_episodes(
        args.demo_glob, keep_image_keys=(args.image_name,) if config.use_rgb else ()
    )
    if config.tcp_target == "commanded":
        check_demo_contract(source_paths, config.command_contract)

    apply_training_poses(args, config, episodes, source_paths, "lift")
    successful_ids = np.asarray([                                               
       i for i, episode in enumerate(episodes)                                 
       if bool(episode[-1].get("infos", {}).get("succeed", False))             
       and (config.terminal_hold_padding or len(episode) >= config.pred_horizon)                                                                       
    ], dtype=np.int64)  

    if not len(successful_ids):
        raise ValueError(
            "No successful Lift episode is long enough for the full prediction horizon"
        )

    selected_ids = successful_ids[: args.overfit_episodes] if args.overfit_episodes else successful_ids
    stats_train_ids, _ = split_window_indices(
        selected_ids, 0.0 if args.overfit else args.validation_fraction, args.seed
    )
    train_episode_ids = selected_ids[stats_train_ids]
    position_stats = fit_position_stats(episodes, train_episode_ids)
    windows = build_windows(
        source_paths, config, image_key=args.image_name, position_stats=position_stats,
        loaded=(episodes, source_paths),
    )
    del episodes  
    config.control_frequency_hz = resolve_demo_control_frequency(
        windows.source_paths, requested_hz=args.control_freq
    )
    lift_setup = resolve_demo_lift_setup(windows.source_paths)
    config.validate()
    train_indices, validation_indices = split_window_indices(
        windows.episode_ids,
        0.0 if args.overfit else args.validation_fraction,
        args.seed,
    )

    if args.overfit_episodes:
        eligible_ids = set(np.unique(windows.episode_ids).tolist()[: args.overfit_episodes])
        train_indices = np.asarray([i for i in train_indices if windows.episode_ids[i] in eligible_ids], dtype=np.int64)
        validation_indices = np.empty((0,), dtype=np.int64)

        if train_indices.size == 0:
            raise ValueError("--overfit-episodes selected no available windows")
    _, batches_per_epoch = total_steps(args, train_indices.size)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = _resolve_device(torch, args.device)
    model = create_model(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    ema_state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir or f"checkpoints/humanego_lift/{args.mode}_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "task": "lift",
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
        "overfit_mode": bool(args.overfit),
        "object_pose_source": config.object_pose_source,
        "depth_pose_settings": config.depth_pose_settings,
        "policy_input": ("ICTs with estimated object poses (" + config.object_pose_source + "); " if config.object_pose_source != "privileged" else "") + "privileged MuJoCo ICTs" + (" plus fixed agentview RGB" if config.use_rgb else " only"),
        "static_image_key": args.image_name if config.use_rgb else None,
        "image_augmentation": IMAGE_AUG if args.image_augmentation else None,
        "action_frame": "fixed initial-cube anchor; absolute future TCP target",
        "target_quaternion_order": "xyzw in source poses; rotations use upstream row-major first-two-columns 6D",
        "position_stats": {"mean": windows.pos_mean.tolist(), "std": windows.pos_std.tolist()},
        "humanego_model_source": str(model_source_path()),
        "humanego_model_sha256": model_source_sha256(),
        "upstream_model_class": "FlowMatchingModel",
        "rgb_always_collected": True,
        "control_frequency_hz": config.control_frequency_hz,
        "prediction_horizon_seconds": config.pred_horizon / config.control_frequency_hz,
        "lift_setup": lift_setup,
    }
    (output_dir / "config.json").write_text(
        json.dumps({"policy": config.to_dict(), "training": vars(args), "data": metadata}, indent=2),
        encoding="utf-8",
    )
    print(
        f"Loaded {windows.episode_count} successful episode(s), {windows.window_count} "
        f"full windows; training on {train_indices.size}, validation on {validation_indices.size}."
    )
    print(f"Mode={config.mode}, objectives={{object:{config.use_aux_obj_dynamics}, "
          f"visual:{config.use_aux_visual_foresight}, temporal:{config.use_aux_temporal_contrastive}}}")
    print(f"Device={device}; control rate={config.control_frequency_hz} Hz; "
          f"prediction horizon={config.pred_horizon / config.control_frequency_hz:.2f} s; "
          f"checkpoint directory: {output_dir}")

    print(f"TCP targets={config.tcp_target}; binary gripper targets unchanged.")
    print(describe(config, args, batches_per_epoch))
    train(torch, model, optimizer, ema_state, config, windows, train_indices, validation_indices,
          args, device, output_dir, metadata)
          
    if args.overfit:
        print("Overfit mode trained and reported loss on the selected training windows only; "
              "use rollout_humanego_lift to verify closed-loop MuJoCo lift success.")


if __name__ == "__main__":
    main()
