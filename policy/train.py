"""Train the upstream HumanEgo FlowMatchingModel on the curated real stack episodes.

    python -m policy.train --processed data/processed --mode ict_image --steps 2000

Model, loss weights, EMA and the flow-matching objective are the ones of sim/train_humanego_lift.py
(imported, not copied); only the data adapter differs (three tokens, real composited images).
Writes config.json, training_metrics.json, loss_curve.pdf and checkpoints to --output-dir.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from policy.dataset import build_windows, find_trials, fit_position_stats, load_episode
from policy.humanego.config import HumanEgoLiftConfig
from policy.humanego.models import create_model, model_source_sha256
from policy.humanego.trainer import _batch, _compute_loss, _evaluate, _resolve_device


@dataclass
class StackConfig(HumanEgoLiftConfig):
    """Lift config with three tokens and the real policy image; everything else validated upstream."""
    max_ict: int = 3
    image_height: int = 192
    image_width: int = 320

    def validate(self) -> None:
        keep = self.max_ict
        self.max_ict = 2
        try:
            super().validate()
        finally:
            self.max_ict = keep
        if self.max_ict != 3:
            raise ValueError("The stack adapter encodes exactly three ICTs: gripper, blue cube, yellow cube.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", required=True, help="ml2 processed directory (contains stack_NNN/ and stack_scene/)")
    ap.add_argument("--mode", choices=("ict", "ict_image"), default="ict_image")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--pred-horizon", type=int, default=50)
    ap.add_argument("--vision-embed-dim", type=int, default=384)
    ap.add_argument("--num-decoder-layers", type=int, default=6)
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--validation-episodes", type=int, default=1)
    ap.add_argument("--validation-names", nargs="*", default=None, help="hold out exactly these episodes (overrides --validation-episodes)")
    ap.add_argument("--batches", nargs="*", default=None, help="recording batches to train on, e.g. stack stackb (one TASK per policy: never mix stacking and pick-and-place)")
    ap.add_argument("--max-episodes", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=250, help="write a resumable checkpoint every N steps")
    ap.add_argument("--resume", action="store_true", help="continue from <output-dir>/checkpoint_resume.pt if it exists")
    ap.add_argument("--use-aux-visual-foresight", action="store_true")
    ap.add_argument("--use-aux-temporal-contrastive", action="store_true")
    args = ap.parse_args()
    import torch
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    cfg = StackConfig(mode=args.mode, pred_horizon=args.pred_horizon, vision_embed_dim=args.vision_embed_dim,
                      num_decoder_layers=args.num_decoder_layers, num_heads=args.num_heads,
                      use_aux_visual_foresight=args.use_aux_visual_foresight,
                      use_aux_temporal_contrastive=args.use_aux_temporal_contrastive, terminal_hold_padding=True)
    cfg.validate()
    proc = Path(args.processed).expanduser().resolve()
    sdir = proc / f"{(args.batches or ['stack'])[0]}_scene"          # per-batch scene (load_episode re-reads each trial's own)
    scene = json.loads((sdir / "scene.json").read_text())
    T_world_base = np.array(json.loads((sdir / "robot_base.json").read_text())["T_world_base"])
    K = np.array(json.loads((Path(__file__).resolve().parents[1] / "data_curation" / "rgb_intrinsics.json").read_text()).values() if False else [0])
    kj = json.loads((Path(__file__).resolve().parents[1] / "data_curation" / "rgb_intrinsics.json").read_text())
    K = np.array([[kj["fx"], 0, kj["cx"]], [0, kj["fy"], kj["cy"]], [0, 0, 1.0]])
    trials = find_trials(proc, batches=args.batches)
    if args.max_episodes:
        trials = trials[:args.max_episodes]
    # Resuming: the run keeps the episode list and split it started with, even if episodes became usable since
    # (a restart must never silently change the data, nor fail because the curation moved on).
    pinned = None
    _rp = Path(args.output_dir) / "checkpoint_resume.pt"
    if args.resume and _rp.exists():
        pinned = torch.load(_rp, map_location="cpu", weights_only=False)["metadata"]
        by_name = {Path(str(d)).name: d for d in trials}
        missing = [n for n in pinned["episodes"] if Path(str(n)).name not in by_name]
        if missing:
            raise SystemExit(f"resume: episodes of the checkpoint are no longer usable: {missing}")
        extra = sorted(set(by_name) - {Path(str(n)).name for n in pinned["episodes"]})
        if extra:
            print(f"resume: not used (became usable after this run started): {extra}", flush=True)
        trials = [by_name[Path(str(n)).name] for n in pinned["episodes"]]
    if len(trials) < 2:
        raise SystemExit(f"need at least 2 curated episodes, found {len(trials)}")
    eps = [load_episode(d, T_world_base, K, np.array(scene["T_world_rgb"]), (cfg.image_height, cfg.image_width)) for d in trials]
    order = np.random.default_rng(args.seed).permutation(len(eps))
    val_ids = set(order[:args.validation_episodes].tolist())
    if pinned is not None:
        names = [Path(str(d)).name for d in trials]
        val_ids = {names.index(Path(str(n)).name) for n in pinned["validation_episodes"]}
    if args.validation_names and pinned is None:
        _n = [e.name for e in eps]
        val_ids = {_n.index(v) for v in args.validation_names}
    stats = fit_position_stats([e for i, e in enumerate(eps) if i not in val_ids])
    arrays, ep_ids = build_windows(eps, cfg.pred_horizon, stats, use_rgb=cfg.use_rgb)
    is_val = np.isin(ep_ids, list(val_ids))
    tr_idx, va_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    device = _resolve_device(torch, args.device)
    if args.device == "auto" and device.type == "cpu" and torch.backends.mps.is_available():
        device = torch.device("mps")
    model = create_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    out = Path(args.output_dir or f"checkpoints/{args.mode}_{time.strftime('%Y%m%d_%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    meta = {"episodes": [e.name for e in eps], "validation_episodes": [eps[i].name for i in sorted(val_ids)],
            "windows": {"train": int(len(tr_idx)), "validation": int(len(va_idx))},
            "position_stats": {"mean": stats[0].tolist(), "std": stats[1].tolist()},
            "reference_frame": "origin at the blue cube, axes of the robot base", "control_frequency_hz": 30,
            "parameters": int(sum(p.numel() for p in model.parameters())), "humanego_model_sha256": model_source_sha256(), "device": str(device)}
    (out / "config.json").write_text(json.dumps({"policy": cfg.to_dict(), "training": vars(args), "data": meta}, indent=2))
    print(f"{len(eps)} episodes ({len(val_ids)} validation: {meta['validation_episodes']}); windows train {len(tr_idx)} / val {len(va_idx)}; "
          f"{meta['parameters'] / 1e6:.1f} M parameters; device {device}; mode {cfg.mode}", flush=True)
    hist, t0 = [], time.time()
    run = {}
    first = 1
    rp = out / "checkpoint_resume.pt"
    if args.resume and rp.exists():
        ck = torch.load(rp, map_location=device, weights_only=False)
        if ck["metadata"]["episodes"] != meta["episodes"] or ck["metadata"]["validation_episodes"] != meta["validation_episodes"]:
            raise SystemExit("resume checkpoint was trained on a different episode set; use a new --output-dir")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        ema = {k: v.to(device) for k, v in ck["ema"].items()}
        hist, first = ck["history"], ck["step"] + 1
        t0 = time.time() - ck["seconds"]
        np.random.seed(args.seed + ck["step"]); torch.manual_seed(args.seed + ck["step"])
        print(f"resumed from step {ck['step']} ({ck['seconds'] / 60:.1f} min of training so far)", flush=True)

    def save(path, step):
        tmp = path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "ema": ema, "optimizer": opt.state_dict(), "config": cfg.to_dict(), "metadata": meta,
                    "step": step, "history": hist, "seconds": time.time() - t0}, tmp)
        tmp.replace(path)                      # atomic: a crash or power loss never leaves a half-written file

    model.train()
    for step in range(first, args.steps + 1):
        bi = np.random.choice(tr_idx, size=args.batch_size, replace=True)
        batch = _batch(torch, arrays, bi, device, cfg)
        opt.zero_grad(set_to_none=True)
        loss, metrics = _compute_loss(torch, model, cfg, batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if torch.is_floating_point(v):
                    ema[k].mul_(cfg.ema_decay).add_(v, alpha=1 - cfg.ema_decay)
                else:
                    ema[k].copy_(v)
        for k, v in metrics.items():
            run.setdefault(k, []).append(float(v.cpu()))
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            row = {"step": step, "seconds": time.time() - t0} | {f"train_{k}": float(np.mean(v)) for k, v in run.items()}
            run = {}
            # validation with a fixed noise seed, so the curve is comparable between steps
            gen_dev = device if device.type != "mps" else torch.device("cpu")
            row |= _evaluate(torch, model, cfg, arrays, va_idx, args.batch_size, device, args.seed) if device.type != "mps" else _eval_mps(torch, model, cfg, arrays, va_idx, args.batch_size, device, args.seed)
            hist.append(row)
            print(f"step {step:5d}  train loss {row['train_loss']:.4f} (flow {row['train_loss_flow']:.4f})  "
                  f"val loss {row.get('validation_loss', float('nan')):.4f}  [{row['seconds']:.0f} s]", flush=True)
            (out / "training_metrics.json").write_text(json.dumps(hist, indent=2))
        if step % args.save_every == 0:
            save(rp, step)
    save(out / "checkpoint_latest.pt", args.steps)
    (out / "training_metrics.json").write_text(json.dumps(hist, indent=2))
    plot(hist, out / "loss_curve.pdf")
    print(f"done: {out}", flush=True)


def _eval_mps(torch, model, cfg, arrays, idx, bs, device, seed):
    """_evaluate with CPU-generated noise (MPS generators are not supported by every torch build)."""
    if not len(idx):
        return {}
    model.eval()
    g = torch.Generator().manual_seed(seed)
    tot, n = {}, 0
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            batch = _batch(torch, arrays, idx[s:s + bs], device, cfg)
            a = batch["actions"]
            noise = torch.randn(a.shape, generator=g).to(device)
            t = torch.rand((a.shape[0], 1), generator=g).to(device)
            x_t = noise + t[:, :, None] * (a - noise)
            o = model(x_rgb=batch["x_rgb"], x_ict=batch["x_ict"], ict_mask=batch["ict_mask"], x_t=x_t, t=t)
            targets = {"v_target": a - noise, "y_done": batch["done"]}
            if cfg.use_aux_visual_foresight:
                targets["y_2d_trace"] = batch["foresight"][:, :, :1]
            if cfg.use_aux_temporal_contrastive:
                targets |= {"x_ict_future": batch["future_icts"], "ict_mask_future": batch["future_ict_mask"]}
            L = model.compute_loss(o, targets, weights={"w_pos": 2.0, "w_rot": 1.0, "w_g": 10.0, "w_done": 5.0, "w_flow": 3.0},
                                   loss_lambdas={"lambda_foresight": cfg.visual_foresight_loss_weight, "lambda_contrastive": cfg.temporal_aux_loss_weight})
            for k, v in L.items():
                tot[k] = tot.get(k, 0.0) + float(v.cpu())
            n += 1
    model.train()
    return {f"validation_{k}": v / n for k, v in tot.items()}


def plot(hist, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = [h["step"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(s, [h["train_loss"] for h in hist], label="train (mean since last log)")
    if "validation_loss" in hist[0]:
        ax[0].plot(s, [h["validation_loss"] for h in hist], label="validation (held-out episode, fixed noise)")
    ax[0].set(xlabel="optimiser step", ylabel="total loss", yscale="log"); ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
    for k in ("loss_pos", "loss_rot", "loss_g", "loss_done"):
        if f"train_{k}" in hist[0]:
            ax[1].plot(s, [h[f"train_{k}"] for h in hist], label=k.replace("loss_", ""))
    ax[1].set(xlabel="optimiser step", ylabel="train loss term", yscale="log"); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


if __name__ == "__main__":
    main()
