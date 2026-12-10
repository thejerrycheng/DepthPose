#!/usr/bin/env bash
# Template: train one HumanEgo policy with the paper recipe (commanded TCP targets, HumanEgo
# paper hyperparameters, 400 epochs, prediction horizon 50, 10% validation episodes).
#
# Other tasks: use sim.train_humanego_{pick_place,nut_assembly,stack}, that task's demos and
# cfg/training/<task>_commanded_v1.json (drop --validation-fraction; 0.1 is their default).
# Pose settings (extra arguments are passed through to the trainer):
#   True Pose (default):      no extra flags
#   Depth Pose Static:        --object-pose-source depth --depth-object-tracking latch
#   Depth Pose Re-Estimated:  --object-pose-source depth --depth-object-tracking depth
#   HumanEgo:                 --object-pose-source triangulation
#   + Vision:                 add --mode ict_image
# Depth and HumanEgo poses must first be precomputed with sim.precompute_depth_object_poses.
#
# OUTPUT_DIR=checkpoints/humanego_lift/paper_depth_latch_400ep_seed0 \
# bash scripts/train_lift_paper.sh --object-pose-source depth --depth-object-tracking latch

set -euo pipefail
cd "$(dirname "$0")/.."
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/humanego_lift/paper_commanded_400ep_seed0}"
python -m sim.train_humanego_lift \
  --demo-glob "demo_data/lift_200_demos/*.pkl" \
  --tcp-target commanded \
  --command-contract cfg/training/lift_commanded_v1.json \
  --pred-horizon 50 \
  --terminal-hold-padding \
  --paper-hparams \
  --epochs 400 \
  --validation-fraction 0.1 \
  --output-dir "$OUTPUT_DIR" \
  "$@"
