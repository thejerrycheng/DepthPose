"""Open-loop accuracy of a trained policy on held-out real episodes, in physical units.

For every 5th sample of each held-out episode the policy plans from the RECORDED state and image (no
compounding error, no simulator) and the plan is compared with what the demonstrator did next:
TCP position error (mm) and rotation error (deg) at 8, 25 and 50 steps ahead (0.27, 0.83, 1.67 s) and
the accuracy of the close command. Separates "the policy cannot predict the motion" from "the policy
predicts it but fails in closed loop".

    python -m policy.eval_openloop --checkpoint checkpoints/<run>/checkpoint_latest.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
from policy.dataset import build_windows, load_episode          # noqa: E402
from real2sim.rollout_sim import Policy, load_policy, rot6d_to_matrix          # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--processed", default=str(C.PROCESSED_DIR))
    ap.add_argument("--device", default="mps")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--policy-type", choices=("flow", "act", "dp"), default="flow")
    ap.add_argument("--samples", type=int, default=1, help="samples averaged per plan (flow / dp)")
    ap.add_argument("--out-name", default="openloop_eval.json", help="file written next to the checkpoint")
    args = ap.parse_args()
    pol = load_policy(args.checkpoint, args.device, args.policy_type)
    pol.samples = args.samples
    proc = Path(args.processed)
    scene = json.loads((proc / "stack_scene" / "scene.json").read_text())
    Twb = np.array(json.loads((proc / "stack_scene" / "robot_base.json").read_text())["T_world_base"])
    kj = json.loads((proc.parents[2] / "ml2" / "rgb_intrinsics.json").read_text())
    K = np.array([[kj["fx"], 0, kj["cx"]], [0, kj["fy"], kj["cy"]], [0, 0, 1.0]])
    names = pol.meta["validation_episodes"]
    eps = [load_episode(proc / n, Twb, K, np.array(scene["T_world_rgb"]), (pol.cfg.image_height, pol.cfg.image_width)) for n in names]
    arrays, ids = build_windows(eps, pol.cfg.pred_horizon, pol.stats, use_rgb=True)
    mean, std = pol.stats
    rows = []
    for i in range(0, len(ids), args.stride):
        plan, _ = pol.plan(arrays["images"][i], arrays["icts"][i])
        gt = arrays["actions"][i]
        pe = np.linalg.norm((plan[:, :3] - gt[:, :3]) * std, axis=1) * 1e3
        re = np.array([np.degrees(np.arccos(np.clip((np.trace(rot6d_to_matrix(plan[h, 3:9]).T @ rot6d_to_matrix(gt[h, 3:9])) - 1) / 2, -1, 1))) for h in (7, 24, 49)])
        rows.append((ids[i], pe[7], pe[24], pe[49], re[0], re[1], re[2], np.mean((plan[:8, 9] > 0.5) == (gt[:8, 9] > 0.5)), np.mean((plan[:, 9] > 0.5) == (gt[:, 9] > 0.5)),
                     float(np.abs(plan[:8, 9] - 0.5).min())))
    R = np.array(rows)
    out = {"checkpoint": args.checkpoint, "policy_type": args.policy_type, "samples_averaged": args.samples, "episodes": names, "windows": int(len(R)),
           "position_error_mm": {f"{h}_steps": {"median": float(np.median(R[:, c])), "p90": float(np.percentile(R[:, c], 90))} for h, c in ((8, 1), (25, 2), (50, 3))},
           "rotation_error_deg": {f"{h}_steps": {"median": float(np.median(R[:, c])), "p90": float(np.percentile(R[:, c], 90))} for h, c in ((8, 4), (25, 5), (50, 6))},
           "grasp_command_accuracy": {"first_8_steps": float(R[:, 7].mean()), "all_50_steps": float(R[:, 8].mean())},
           "grasp_value_within_0p1_of_threshold_frac": float(np.mean(R[:, 9] < 0.1))}
    Path(args.checkpoint).with_name(args.out_name).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
