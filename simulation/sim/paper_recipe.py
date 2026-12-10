"""HumanEgo paper training recipe shared by the task trainers (Lift, PickPlace, NutAssembly, Stack)."""

from __future__ import annotations

import json
import math

import numpy as np
import cv2

from utils.utils_math import apply_photometric_aug, apply_random_erasing, get_rrc_params
# The training helpers from sim.train_humanego_lift are imported inside finalize_paper_args() and
# train(): that module imports this one at load time, so a top-level import here would be circular.


TARGET_JITTER_POS_M = 0.001
TARGET_JITTER_ROT = 0.5 / 180.0  
INTERPOLATION_PROB = 0.5
IMAGE_AUG = {
    "rrc_prob": 0.5, "rrc_scale": (0.7, 1.0), "rrc_ratio": (0.9, 1.1),
    "cutout_prob": 0.5, "cutout_holes": (3, 8), "cutout_size": (0.05, 0.2),
    "photometric": {"AUG_IMG_PROB": 0.8, "AUG_BRIGHTNESS_DELTA": 0.20, "AUG_CONTRAST_DELTA": 0.20,
                    "AUG_GAMMA_DELTA": 0.15, "AUG_NOISE_STD": 0.02, "AUG_BLUR_PROB": 0.15,
                    "AUG_BLUR_KSIZE": 3, "AUG_GRAY_PROB": 0.10, "AUG_HUE_DELTA": 10,
                    "AUG_SAT_RANGE": (0.6, 1.4)},
}


def add_paper_args(parser) -> None:
    paper = parser.add_argument_group(
        "HumanEgo paper settings",
        "Options matching cfg/training/serve_bread/HumanEgo.yaml. --paper-hparams turns all of "
        "them on (overriding the individual flags below); without it the legacy behaviour is kept.",
    )
    paper.add_argument("--paper-hparams", action="store_true",
                       help="Loss weights 5/1/10/0.2/1, pre-norm + ctx-norm, 20 sampling steps, cosine LR "
                            "(warmup 200, floor 5%%), target jitter, input interpolation, AMP, epoch-shuffled "
                            "batches. Combine with --epochs 400 to match the paper's training length.")
    paper.add_argument("--loss-weights", type=float, nargs=5, metavar=("W_POS", "W_ROT", "W_G", "W_DONE", "W_FLOW"),
                       default=None, help="Override the loss weights (legacy default: 2 1 10 5 3).")
    paper.add_argument("--use-pre-norm", action="store_true")
    paper.add_argument("--use-ctx-norm", action="store_true")
    paper.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    paper.add_argument("--warmup-steps", type=int, default=200)
    paper.add_argument("--min-lr-ratio", type=float, default=0.05)
    paper.add_argument("--target-jitter", action="store_true",
                       help="Add N(0, 1 mm) position and N(0, 0.5/180) 6D-rotation noise to training targets.")
    paper.add_argument("--input-interpolation", action="store_true",
                       help="With probability 0.5, blend a window's input ICTs with the next frame's.")
    paper.add_argument("--use-amp", action="store_true", help="Mixed-precision training (bf16 if supported).")
    paper.add_argument("--image-augmentation", action="store_true",
                       help="Upstream RGB augmentations (random resized crop, cutout, photometric); "
                            "mode ict_image only.")
    paper.add_argument("--epochs", type=int, default=None,
                       help="Train for this many passes over the training windows (shuffled, no "
                            "replacement) instead of --steps random batches.")


def finalize_paper_args(args):
    """Apply --paper-hparams (overriding the individual flags) and check combinations."""
    from sim.train_humanego_lift import PAPER_LOSS_WEIGHTS

    if args.paper_hparams:
        args.loss_weights = [PAPER_LOSS_WEIGHTS[k] for k in ("w_pos", "w_rot", "w_g", "w_done", "w_flow")]
        args.use_pre_norm = args.use_ctx_norm = True
        args.num_inference_steps = 20
        args.lr_schedule = "cosine"
        args.warmup_steps, args.min_lr_ratio = 200, 0.05
        args.target_jitter = args.input_interpolation = args.use_amp = True
        args.image_augmentation = args.mode == "ict_image"  # no images to augment in mode ict

    if args.image_augmentation and args.mode != "ict_image":
        raise SystemExit("--image-augmentation requires --mode ict_image")
    return args


def augment_image(image_u8: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """One RGB uint8 HxWx3 frame -> augmented float32 [0, 1], in upstream order:
    random resized crop (resized back to the input size), cutout, photometric."""

    height, width = image_u8.shape[:2]
    rgb = image_u8

    if rng.rand() < IMAGE_AUG["rrc_prob"]:
        y, x, h, w = get_rrc_params(height, width, IMAGE_AUG["rrc_scale"], IMAGE_AUG["rrc_ratio"], rng)
        rgb = rgb[y:y + h, x:x + w]
    rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0

    if rng.rand() < IMAGE_AUG["cutout_prob"]: 
        rgb = apply_random_erasing(rgb, rng, IMAGE_AUG["cutout_prob"], IMAGE_AUG["cutout_holes"], IMAGE_AUG["cutout_size"])

    return apply_photometric_aug(rgb, rng, **IMAGE_AUG["photometric"])


def _lr_at(step: int, args) -> float:
    """Upstream get_lr_cosine_with_warmup (training/FlowMatchingTrainer.py); step is 0-based."""
    base = args.learning_rate

    if args.lr_schedule == "constant":
        return base

    if args.warmup_steps > 0 and step < args.warmup_steps:
        return base * (step + 1) / args.warmup_steps

    t = min(max((step - args.warmup_steps) / max(1, args.total_steps - args.warmup_steps), 0.0), 1.0)
    low = base * args.min_lr_ratio

    return low + 0.5 * (base - low) * (1.0 + math.cos(math.pi * t))


def _augment_batch(torch, batch, batch_indices, arrays, next_index, pos_std_t, args, device):
    image_indices = np.asarray(batch_indices).copy()  # frame whose image each sample uses

    if args.input_interpolation:
        nxt = next_index[batch_indices]
        chosen = (nxt >= 0) & (np.random.rand(len(batch_indices)) < INTERPOLATION_PROB)

        if chosen.any():
            alpha = torch.as_tensor(np.random.rand(int(chosen.sum())), dtype=torch.float32, device=device)
            ict0 = batch["x_ict"][torch.as_tensor(chosen, device=device)]
            ict1 = torch.as_tensor(arrays["icts"][nxt[chosen]], dtype=torch.float32, device=device)
            blended = ict0 + (ict1 - ict0) * alpha[:, None, None]
            blended[:, :, 0] = ict0[:, :, 0]  
            batch["x_ict"][torch.as_tensor(chosen, device=device)] = blended
            closer_next = np.flatnonzero(chosen)[alpha.cpu().numpy() > 0.5]
            image_indices[closer_next] = nxt[closer_next]

    if "images" in arrays and (args.image_augmentation or np.any(image_indices != batch_indices)):
        images = arrays["images"][image_indices]

        if args.image_augmentation:
            rng = np.random.RandomState(np.random.randint(2**31 - 1))  # fresh draw every time
            images = np.stack([augment_image(image, rng) for image in images])

        else:
            images = images.astype(np.float32) / 255.0
        batch["x_rgb"] = torch.as_tensor(images, device=device).permute(0, 3, 1, 2).contiguous()

    if args.target_jitter:
        actions = batch["actions"].clone()
        actions[..., 0:3] += torch.randn_like(actions[..., 0:3]) * TARGET_JITTER_POS_M / pos_std_t
        actions[..., 3:9] += torch.randn_like(actions[..., 3:9]) * TARGET_JITTER_ROT
        batch["actions"] = actions

    return batch


def next_window_index(episode_ids: np.ndarray) -> np.ndarray:
    same_episode = np.zeros(len(episode_ids), dtype=bool)
    same_episode[:-1] = episode_ids[1:] == episode_ids[:-1]
    return np.where(same_episode, np.arange(len(episode_ids)) + 1, -1)


def total_steps(args, train_count: int) -> tuple[int, int]:
    batches_per_epoch = math.ceil(train_count / args.batch_size)
    args.total_steps = args.epochs * batches_per_epoch if args.epochs else args.steps
    return args.total_steps, batches_per_epoch


def describe(config, args, batches_per_epoch: int) -> str:
    return (f"Loss weights={config.loss_weights or 'legacy defaults'}; pre_norm={config.use_pre_norm} "
            f"ctx_norm={config.use_ctx_norm}; sampling steps={config.num_inference_steps}; "
            f"lr schedule={args.lr_schedule}; target jitter={args.target_jitter}; "
            f"input interpolation={args.input_interpolation}; image augmentation={args.image_augmentation}; "
            f"amp={args.use_amp}; "
            f"{args.total_steps} steps" + (f" ({args.epochs} epochs x {batches_per_epoch})" if args.epochs else ""))


def train(torch, model, optimizer, ema_state, config, windows, train_indices, validation_indices,
          args, device, output_dir, metadata) -> None:
    from sim.train_humanego_lift import _batch, _compute_loss, _evaluate, _save_checkpoint

    next_index = next_window_index(windows.episode_ids)
    use_amp = args.use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pos_std_t = torch.as_tensor(windows.pos_std, dtype=torch.float32, device=device)
    epoch_order: list[int] = []

    history: list[dict[str, float]] = []
    model.train()
    for step in range(1, args.total_steps + 1):

        if args.epochs:

            if not epoch_order:  # upstream DataLoader(shuffle=True): each window once per epoch
                epoch_order = np.random.permutation(train_indices).tolist()
            batch_indices = np.asarray(epoch_order[:args.batch_size])
            del epoch_order[:args.batch_size]

        else:
            batch_indices = np.random.choice(train_indices, size=args.batch_size, replace=True)
        batch = _batch(torch, windows.arrays, batch_indices, device, config)
        batch = _augment_batch(torch, batch, batch_indices, windows.arrays, next_index, pos_std_t, args, device)

        for group in optimizer.param_groups:
            group["lr"] = _lr_at(step - 1, args)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            loss, metrics = _compute_loss(torch, model, config, batch)

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at step {step}")

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            for key, value in model.state_dict().items():

                if torch.is_floating_point(value):
                    ema_state[key].mul_(config.ema_decay).add_(value, alpha=1.0 - config.ema_decay)

                else:
                    ema_state[key].copy_(value)

        if step == 1 or step % args.log_every == 0 or step == args.total_steps:
            row = {key: float(value.cpu()) for key, value in metrics.items()}
            row["step"] = float(step)
            row["lr"] = float(optimizer.param_groups[0]["lr"])
            row.update(_evaluate(torch, model, config, windows.arrays, validation_indices,
                                 args.batch_size, device, args.seed + step))
            history.append(row)
            print(f"step={step} total={row['loss']:.6f} flow={row['loss_flow']:.6f}"
                  + "".join(f" {k}={v:.6f}" for k, v in row.items() if k not in ("step", "loss", "loss_flow")))

        if step % args.save_every == 0 or step == args.total_steps:
            _save_checkpoint(torch, output_dir / f"checkpoint_{step:07d}.pt",
                             model, optimizer, ema_state, config, step, metadata)

    _save_checkpoint(torch, output_dir / "checkpoint_latest.pt", model, optimizer, ema_state, config, args.total_steps, metadata)
    (output_dir / "training_metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Training finished. Latest checkpoint: {output_dir / 'checkpoint_latest.pt'}")

