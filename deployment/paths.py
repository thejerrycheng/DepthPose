"""Files the deployment reads: per-scene camera corrections, per-task defaults, checkpoints."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
CALIBRATION = HERE / "calibration"          # camera_correction[_d435][_<batch>].json, written by register_camera / multi_fit
TASKS = HERE / "tasks"                      # task_<batch>.json: start poses, object regions, the pick-and-place mark
CHECKPOINTS = REPO / "checkpoints"
FRANKA_CTL = Path(os.environ.get("FRANKA_CTL", "~/franka_ctl")).expanduser()   # robot server (separate repository)


def task_file(batch=None):
    return TASKS / f"task_{batch or os.environ.get('ML2_STACK_BATCH', 'stack')}.json"
