"""Train the ACT or Diffusion Policy baseline (policy.baselines) on the curated real stack episodes.

    python -m policy.train_baseline --policy act --processed data/processed \
        --steps 30000 --output-dir checkpoints/act_final --resume

Data, windows, position statistics and the episode-level validation split are those of policy.train
(same find_trials list, same seeded permutation), so the held-out episodes match the flow-matching run.
With --match-config the split is additionally checked against that run's config.json.
Checkpoint: {"model", "ema" (the weights to deploy: EMA for DP, final weights for ACT), "optimizer",
"config", "metadata" (position_stats, episodes, validation_episodes), "step", "history", "seconds"}.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from policy.dataset import build_windows, find_trials, fit_position_stats, load_episode

H, W = 192, 320


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", choices=("act", "dp"), required=True)
    ap.add_argument("--processed", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--pred-horizon", type=int, default=50)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--backbone-lr", type=float, default=None, help="default: 1e-5 for ACT (as in the paper), the main rate for DP")
    ap.add_argument("--weight-decay", type=float, default=None, help="default: 1e-4 for ACT, 1e-6 for DP (the papers' values)")
    ap.add_argument("--validation-episodes", type=int, default=6)
    ap.add_argument("--validation-names", nargs="*", default=None, help="hold out exactly these episodes (overrides --validation-episodes)")
    ap.add_argument("--batches", nargs="*", default=None, help="recording batches to train on, e.g. stack stackb (one TASK per policy: never mix stacking and pick-and-place)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=1000, help="held-out loss and open-loop error every N steps")
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="random-initialise the ResNet-18")
    ap.add_argument("--dropout", type=float, default=None, help="ACT transformer dropout (default 0.1; 0 to overfit)")
    ap.add_argument("--kl-weight", type=float, default=None, help="ACT KL weight (default 10)")
    ap.add_argument("--constant-lr", action="store_true", help="DP: keep the rate constant after the warm-up (needed for early stopping)")
    ap.add_argument("--train-eval-windows", type=int, default=320, help="fixed, evenly spaced TRAINING windows for the open-loop error")
    ap.add_argument("--target-train-mm", type=float, default=0.0, help="stop once the training open-loop error at 8 steps is below this (0 = off)")
    ap.add_argument("--patience-evals", type=int, default=0, help="stop if that error has not improved by 3 %% over this many evaluations (0 = off)")
    ap.add_argument("--min-steps", type=int, default=4000, help="no early stop before this step")
    ap.add_argument("--state", choices=("ict", "proprio"), default="ict", help="ict: image + all three ICTs (60-D); proprio: end-to-end visuomotor, image + gripper pose (robot base frame) and grasp only (10-D), actions in the base frame")
    ap.add_argument("--match-config", default=None, help="config.json of a policy.train run whose split must be reproduced")
    args = ap.parse_args()
    import torch
    from policy import baselines as B
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if args.backbone_lr is None:
        args.backbone_lr = 1e-5 if args.policy == "act" else args.learning_rate
    if args.weight_decay is None:
        args.weight_decay = 1e-4 if args.policy == "act" else 1e-6

    proc = Path(args.processed).expanduser().resolve()
    sdir = proc / f"{(args.batches or ['stack'])[0]}_scene"          # per-batch scene (load_episode re-reads each trial's own)
    scene = json.loads((sdir / "scene.json").read_text())
    T_world_base = np.array(json.loads((sdir / "robot_base.json").read_text())["T_world_base"])
    kj = json.loads((Path(__file__).resolve().parents[1] / "data_curation" / "rgb_intrinsics.json").read_text())
    K = np.array([[kj["fx"], 0, kj["cx"]], [0, kj["fy"], kj["cy"]], [0, 0, 1.0]])
    trials = find_trials(proc, batches=args.batches)
    if args.match_config and Path(args.match_config).exists():                 # episodes that became usable after that run are left out
        ref_eps = json.loads(Path(args.match_config).read_text())["data"]["episodes"]
        extra = [d.name for d in trials if d.name not in ref_eps]
        trials = [d for d in trials if d.name in ref_eps]
        if extra:
            print(f"not used (absent from {args.match_config}): {extra}", flush=True)
    eps = [load_episode(d, T_world_base, K, np.array(scene["T_world_rgb"]), (H, W), base_frame=args.state == "proprio") for d in trials]
    order = np.random.default_rng(args.seed).permutation(len(eps))            # identical to policy.train
    val_ids = set(order[:args.validation_episodes].tolist())
    if args.validation_names:
        val_ids = {[e.name for e in eps].index(v) for v in args.validation_names}
    names, val_names = [e.name for e in eps], [eps[i].name for i in sorted(val_ids)]
    if args.match_config and Path(args.match_config).exists():
        ref = json.loads(Path(args.match_config).read_text())["data"]
        if ref["episodes"] != names or ref["validation_episodes"] != val_names:
            raise SystemExit(f"split differs from {args.match_config}: {val_names} vs {ref['validation_episodes']}")
        print(f"split verified against {args.match_config}", flush=True)
    stats = fit_position_stats([e for i, e in enumerate(eps) if i not in val_ids])
    arrays, ep_ids = build_windows(eps, args.pred_horizon, stats, use_rgb=True)
    is_val = np.isin(ep_ids, list(val_ids))
    tr_idx, va_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    state = arrays["icts"].reshape(len(ep_ids), -1)                            # (N,60)
    if args.state == "proprio":                                               # gripper token only: pose9 + grasp, no object or target
        state = np.ascontiguousarray(np.concatenate([arrays["icts"][:, 0, 1:10], arrays["icts"][:, 0, 19:20]], 1))   # (N,10)

    device = torch.device(args.device if args.device != "auto" else "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    config = {"policy_type": args.policy, "pred_horizon": args.pred_horizon, "state_dim": int(state.shape[1]), "state": args.state, "action_dim": 10,
              "image_height": H, "image_width": W, "model": dict(B.DEFAULTS[args.policy]) | {"pretrained_backbone": not args.no_pretrained}}
    if args.policy == "act":
        if args.dropout is not None:
            config["model"]["dropout"] = args.dropout
        if args.kl_weight is not None:
            config["model"]["kl_weight"] = args.kl_weight
    model = B.build_model(config)
    config["model"]["pretrained_backbone"] = bool(model.backbone.pretrained)   # what actually happened (cache present or not)
    if args.policy == "dp":
        model.set_action_range(arrays["actions"][tr_idx])
    model.to(device)
    bb = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": rest, "lr": args.learning_rate}, {"params": bb, "lr": args.backbone_lr}], weight_decay=args.weight_decay)
    base_lrs = [args.learning_rate, args.backbone_lr]
    ema_model = copy.deepcopy(model).eval() if args.policy == "dp" else None   # ACT (paper): no weight averaging

    def lr_scale(step):                                                         # DP: 500-step warm-up + cosine; ACT: constant
        if args.policy == "act":
            return 1.0
        if step < 500:
            return step / 500
        if args.constant_lr:
            return 1.0
        return 0.5 * (1 + math.cos(math.pi * (step - 500) / max(1, args.steps - 500)))

    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    meta = {"episodes": names, "validation_episodes": val_names, "windows": {"train": int(len(tr_idx)), "validation": int(len(va_idx))},
            "position_stats": {"mean": stats[0].tolist(), "std": stats[1].tolist()},
            "reference_frame": "origin at the blue cube, axes of the robot base", "control_frequency_hz": 30,
            "parameters": int(sum(p.numel() for p in model.parameters())),
            "parameters_inference": int(sum(p.numel() for n, p in model.named_parameters() if not n.startswith(("style_encoder", "sty_", "cls", "to_latent")))),
            "device": str(device)}
    (out / "config.json").write_text(json.dumps({"policy": config, "training": vars(args), "data": meta}, indent=2))
    print(f"{args.policy}: {len(eps)} episodes ({len(val_ids)} validation: {val_names}); windows train {len(tr_idx)} / val {len(va_idx)}; "
          f"{meta['parameters'] / 1e6:.1f} M parameters; pretrained backbone {config['model']['pretrained_backbone']}; device {device}", flush=True)

    def batch(idx):
        img = torch.as_tensor(arrays["images"][idx], device=device).permute(0, 3, 1, 2).float() / 255.0
        return img, torch.as_tensor(state[idx], device=device), torch.as_tensor(arrays["actions"][idx], device=device)

    std_t = torch.as_tensor(stats[1], device=device)
    tr_sub = tr_idx[np.linspace(0, len(tr_idx) - 1, min(args.train_eval_windows, len(tr_idx))).astype(int)]   # fixed training windows

    def evaluate():
        """Held-out loss (fixed noise) and open-loop TCP error of the deployable weights on every 5th held-out window."""
        net = ema_model if ema_model is not None else model
        net.eval()
        g = torch.Generator().manual_seed(args.seed)
        tot, n, errs = 0.0, 0, []
        with torch.no_grad():
            for s in range(0, len(va_idx), args.batch_size):
                img, st, act = batch(va_idx[s:s + args.batch_size])
                if args.policy == "dp":
                    noise = torch.randn(act.shape, generator=g).to(device)
                    t = torch.randint(0, net.train_steps, (act.shape[0],), generator=g).to(device)
                    tot += float(net.compute_loss(img, st, act, noise=noise, t=t)[0].cpu())
                else:
                    tot += float((net.predict(img, st) - act).abs().mean().cpu())      # L1 with z = 0, as deployed
                n += 1
            res = {"validation_loss": tot / n}
            for tag, sub in (("validation", va_idx[::5]), ("trainset", tr_sub)):
                errs = []
                for s in range(0, len(sub), args.batch_size):
                    img, st, act = batch(sub[s:s + args.batch_size])
                    errs.append(((net.predict(img, st, generator=g) - act)[:, :, :3] * std_t).norm(dim=-1).cpu().numpy() * 1e3)
                E = np.concatenate(errs)
                res |= {f"{tag}_pos_mm_{h}": float(np.median(E[:, h - 1])) for h in (8, 25, 50)}
        model.train()
        return res

    hist, t0, first, run = [], time.time(), 1, {}
    rp = out / "checkpoint_resume.pt"
    if args.resume and rp.exists():
        ck = torch.load(rp, map_location=device, weights_only=False)
        if ck["metadata"]["episodes"] != meta["episodes"] or ck["metadata"]["validation_episodes"] != meta["validation_episodes"]:
            raise SystemExit("resume checkpoint was trained on a different episode set; use a new --output-dir")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        if ema_model is not None:
            ema_model.load_state_dict(ck["ema"])
        hist, first = ck["history"], ck["step"] + 1
        t0 = time.time() - ck["seconds"]
        np.random.seed(args.seed + ck["step"]); torch.manual_seed(args.seed + ck["step"])
        print(f"resumed from step {ck['step']} ({ck['seconds'] / 60:.1f} min of training so far)", flush=True)

    def save(path, step):
        tmp = path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "ema": (model if ema_model is None else ema_model).state_dict(), "optimizer": opt.state_dict(), "config": config,
                    "metadata": meta, "step": step, "history": hist, "seconds": time.time() - t0}, tmp)
        tmp.replace(path)

    model.train()
    final_step = args.steps
    for step in range(first, args.steps + 1):
        for gI, g in enumerate(opt.param_groups):
            g["lr"] = base_lrs[gI] * lr_scale(step)
        img, st, act = batch(np.random.choice(tr_idx, size=args.batch_size, replace=True))
        opt.zero_grad(set_to_none=True)
        loss, metrics = model.compute_loss(img, st, act)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        loss.backward()
        opt.step()
        if ema_model is not None:                                              # DP: EMA with the paper's power warm-up
            d = min(0.9999, 1 - (1 + step) ** -0.75)
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(d).add_(pm.detach(), alpha=1 - d)
        run.setdefault("loss", []).append(float(loss.detach().cpu()))
        for k, v in metrics.items():
            run.setdefault(k, []).append(float(v.cpu()))
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            row = {"step": step, "seconds": time.time() - t0} | {f"train_{k}": float(np.mean(v)) for k, v in run.items()}
            run = {}
            if step == 1 or step % args.eval_every == 0 or step == args.steps:
                row |= evaluate()
            hist.append(row)
            print(f"step {step:5d}  train loss {row['train_loss']:.4f}  " + (f"val loss {row['validation_loss']:.4f}  open-loop mm @8/25/50 "
                  f"held-out {row['validation_pos_mm_8']:.1f}/{row['validation_pos_mm_25']:.1f}/{row['validation_pos_mm_50']:.1f} "
                  f"train {row['trainset_pos_mm_8']:.1f}/{row['trainset_pos_mm_25']:.1f}/{row['trainset_pos_mm_50']:.1f}  " if "validation_loss" in row else "")
                  + f"[{row['seconds']:.0f} s]", flush=True)
            (out / "training_metrics.json").write_text(json.dumps(hist, indent=2))
        if step % args.save_every == 0:
            save(rp, step)
        ev = [h["trainset_pos_mm_8"] for h in hist if "trainset_pos_mm_8" in h]
        if ev and hist[-1]["step"] == step and "trainset_pos_mm_8" in hist[-1] and step >= args.min_steps and step < args.steps:
            P = args.patience_evals
            if (args.target_train_mm and ev[-1] <= args.target_train_mm) or (P and len(ev) > P and min(ev[-P:]) > 0.97 * min(ev[:-P])):
                print(f"early stop at step {step}: training open-loop error at 8 steps {ev[-1]:.2f} mm (best {min(ev):.2f})", flush=True)
                final_step = step
                break
    save(out / "checkpoint_latest.pt", final_step)
    (out / "training_metrics.json").write_text(json.dumps(hist, indent=2))
    plot(hist, out / "loss_curve.pdf", args.policy)
    print(f"done: {out}", flush=True)


def plot(hist, path, policy):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ev = [h for h in hist if "validation_loss" in h]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot([h["step"] for h in hist], [h["train_loss"] for h in hist], lw=0.8, label="train total (mean since last log)")
    key = "train_loss_l1" if policy == "act" else "train_loss_eps"
    if policy == "act":
        ax[0].plot([h["step"] for h in hist], [h[key] for h in hist], lw=0.8, label="train L1 (posterior z)")
    ax[0].plot([h["step"] for h in ev], [h["validation_loss"] for h in ev], "o-", ms=2.5, lw=0.8,
               label="held-out " + ("L1 (z = 0)" if policy == "act" else "noise MSE (fixed noise, EMA)"))
    ax[0].set(xlabel="optimiser step", ylabel="loss", yscale="log"); ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
    for h_ in (8, 25, 50):
        ax[1].plot([h["step"] for h in ev], [h[f"validation_pos_mm_{h_}"] for h in ev], "o-", ms=2.5, lw=0.8, label=f"{h_} steps ahead")
    if ev and "trainset_pos_mm_8" in ev[-1]:
        ax[1].set_prop_cycle(None)
        e2 = [h for h in ev if "trainset_pos_mm_8" in h]
        for h_ in (8, 25, 50):
            ax[1].plot([h["step"] for h in e2], [h[f"trainset_pos_mm_{h_}"] for h in e2], "s--", ms=2.5, lw=0.8, label=f"{h_} steps, training windows")
    ax[1].set(xlabel="optimiser step", ylabel="open-loop TCP error, median (mm); solid: held-out", yscale="log"); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


if __name__ == "__main__":
    main()
