"""One command for the static-camera stack pipeline, raw trials -> training data + studio.

    python -m data_curation.stack.pipeline                # every verified stack_* trial, only what is missing
    python -m data_curation.stack.pipeline --force        # recompute everything (after a code or calibration change)
    python -m data_curation.stack.pipeline --from episode # resume at a stage

Stages
    track      gripper pose from the IR markers                      ml2.track_gripper        (per trial)
    scene      camera, clean background, gripper surface model       data_curation.stack.scene          (shared)
    cubes      yellow / blue cube poses, grasp and release           data_curation.stack.cubes          (per trial)
    calibrate  cube edge, table, grasp point, jaw offset             data_curation.stack.calibrate      (shared)
    base       robot base pose from depth                            data_curation.stack.robot          (shared)
    cubes2     cube poses again with the calibrated edge             data_curation.stack.cubes          (per trial)
    episode    30 Hz states and actions                              data_curation.stack.episode        (per trial)
    sync       cube poses locked to the real pixels, residual        data_curation.stack.sync           (per trial)
    physics    contact, cube in the fingers, table clearance, IK     data_curation.stack.physics        (per trial)
    appearance cube colour model fitted to the real cubes            data_curation.stack.appearance     (shared)
    composite  human removed, cubes + Franka drawn, policy images    data_curation.stack.composite      (per trial)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

from data_curation import config as C
from data_curation.stack import common as S

STAGES = ["track", "scene", "cubes", "calibrate", "base", "cubes2", "episode", "sync", "physics", "appearance", "composite"]


JOBS = 1


def run(*args):
    t0 = time.time()
    print(f"\n$ python -m {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, "-m", *args], cwd=C.REPO_DIR, check=False)
    return time.time() - t0


def run_trials(module, names, *extra):
    """Per-trial stage over `names`, split over JOBS parallel processes (trials are independent)."""
    if not names:
        return 0
    t0 = time.time()
    chunks = [names[i::JOBS] for i in range(min(JOBS, len(names)))]
    print(f"\n$ python -m {module} <{len(names)} trials, {len(chunks)} processes> {' '.join(extra)}", flush=True)
    procs = [subprocess.Popen([sys.executable, "-m", module, *c, *extra], cwd=C.REPO_DIR) for c in chunks]
    for p in procs:
        p.wait()
    return time.time() - t0


def sync_scene():
    """Copy the calibrated constants into scene.json (read by the per-trial stages)."""
    p = S.SCENE_DIR / "scene.json"
    s, c = json.loads(p.read_text()), json.loads((S.SCENE_DIR / "calibration.json").read_text())
    s["cube_edge_m"], s["table_y_m"] = c["cube_edge_m"], c["table"]["y_median_m"]
    p.write_text(json.dumps(s, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--from", dest="start", choices=STAGES, default="track")
    ap.add_argument("--only", nargs="*", choices=STAGES)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    global JOBS
    JOBS = max(1, args.jobs)
    stages = args.only or STAGES[STAGES.index(args.start):]
    names = S.stack_trials()
    d = lambda n: C.PROCESSED_DIR / n
    need = lambda rel: names if args.force else [n for n in names if not (d(n) / rel).exists()]
    timing = {}
    for st in stages:
        if st == "track":
            todo = [n for n in names if not (d(n) / "gripper.npz").exists()]
            timing[st] = run("data_curation.track_gripper", *todo) if todo else 0
        elif st == "scene":
            timing[st] = run("data_curation.stack.scene")
        elif st in ("cubes", "cubes2"):
            todo = names if (st == "cubes2" or args.force) else need("cubes.json")
            cal = S.SCENE_DIR / "calibration.json"       # first ever pass: nominal 40 mm; afterwards the calibrated edge
            edge = json.loads(cal.read_text())["cube_edge_m"] if cal.exists() else 0.04
            timing[st] = run_trials("data_curation.stack.cubes", todo, "--edge", f"{edge:.5f}")
        elif st == "calibrate":
            timing[st] = run("data_curation.stack.calibrate")
            sync_scene()
        elif st == "base":
            from data_curation.stack.robot import register_base
            t0 = time.time()
            register_base(json.loads((S.SCENE_DIR / "calibration.json").read_text())["table"]["y_median_m"], names[:6])
            timing[st] = time.time() - t0
            timing[st] += run("data_curation.stack.calibrate")     # table normal now from the registered base
            sync_scene()
        elif st == "episode":
            todo = need("episode.npz") if not ("cubes2" in stages) else names
            timing[st] = run_trials("data_curation.stack.episode", todo, "--no-ik")
        elif st == "sync":
            timing[st] = run_trials("data_curation.stack.sync", names)
        elif st == "physics":
            timing[st] = run_trials("data_curation.stack.physics", names)
        elif st == "appearance":
            timing[st] = run("data_curation.stack.appearance")
        elif st == "composite":
            todo = need("composite/metrics.json") if not ("episode" in stages) else names
            timing[st] = run_trials("data_curation.stack.composite", todo)
    print("\n" + "  ".join(f"{k} {v:.0f}s" for k, v in timing.items()), flush=True)


if __name__ == "__main__":
    main()
