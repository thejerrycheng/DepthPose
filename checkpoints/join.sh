#!/usr/bin/env bash
# GitHub stores files up to 100 MB: the larger checkpoints are split into parts. Run once after cloning.
cd "$(dirname "$0")"
for first in */*.pt.part-aa; do
  f="${first%.part-aa}"
  [ -f "$f" ] || cat "$f".part-* > "$f"
done
echo "checkpoints ready"
