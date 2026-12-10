"""Precompute depth-camera for demos where it was ommited."""

from __future__ import annotations

import argparse
import glob
import json
import pickle
from pathlib import Path
import numpy as np

from sim.depth_object_pose import NUT_TRACKING_MODES, set_scene_from_state

ESTIMATORS = ("depth", "triangulation")


def sidecar_path(demo_path: str | Path, camera: str, nut_tracking: str = "latch", estimator: str = "depth",
                 tracker: str = "cotracker3", latch_signal: str = "opening") -> Path:
    """``_cmd`` marks estimates latched on the gripper command (HumanEgo); folders without it
    hold the earlier measured-opening estimates (used by the trained NutAssembly models)."""
    demo_path = Path(demo_path)
    latch = "_cmd" if latch_signal == "command" else ""
    if estimator == "triangulation":  # HumanEgo-style head sweep; camera/tracking do not apply
        return demo_path.parent / f"object_poses_triangulation_{tracker}{latch}" / f"{demo_path.stem}.npz"
    suffix = "" if nut_tracking == "latch" else "_track"
    return demo_path.parent / f"depth_poses_{camera}{suffix}{latch}" / f"{demo_path.stem}.npz"


def _args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=("nut_assembly", "pick_place", "lift", "stack"), default="nut_assembly")
    parser.add_argument("--demo-glob", nargs="+", required=True)
    parser.add_argument("--camera", default="agentview")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--estimator", choices=ESTIMATORS, default="depth",
                        help="depth: one depth frame from --camera (Magic Leap / proposal). triangulation: "
                             "HumanEgo-style keypoints triangulated from a head sweep "
                             "(sim.triangulated_object_pose); always latches the nut.")
    parser.add_argument("--tracker", choices=("cotracker3", "synthetic"), default="cotracker3",
                        help="Triangulation keypoint tracker: CoTracker3 on the rendered sweep (as HumanEgo), "
                             "or synthetic (true projections + noise).")
    parser.add_argument("--seed", type=int, default=0, help="Tracker-noise seed (synthetic tracker).")
    parser.add_argument("--nut-tracking", choices=NUT_TRACKING_MODES, default="latch",
                        help="latch: estimate the nut once, then carry it with the gripper (HumanEgo). "
                             "depth: re-estimate the nut from depth every step.")
    parser.add_argument("--latch-signal", choices=("command", "opening"), default="command",
                        help="Latch on the gripper close command (HumanEgo) or measured finger closure > 0.5.")
    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()
    if args.estimator == "triangulation" and args.nut_tracking != "latch":
        parser.error("--estimator triangulation estimates the nut once and latches it (HumanEgo)")
    return args


def _episodes(transitions: list[dict]) -> list[list[int]]:
    groups: list[list[int]] = []
    for index, transition in enumerate(transitions):
        episode_id = transition.get("demo_episode_id")
        if not groups or transitions[groups[-1][-1]].get("demo_episode_id") != episode_id:
            groups.append([])
        groups[-1].append(index)
    return groups


def make_task_env(task: str):
    if task == "nut_assembly":
        from sim_env.configs.nut_assembly_env_cfg import NutAssemblyEnvConfig as Config
        from sim_env.envs.nut_assembly_env import PandaNutAssemblyGymEnv as Env
    elif task == "pick_place":
        from sim_env.configs.pick_place_env_cfg import PickPlaceEnvConfig as Config
        from sim_env.envs.pick_place_env import PandaPickPlaceGymEnv as Env
    elif task == "lift":
        from sim_env.configs.lift_env_cfg import LiftEnvConfig as Config
        from sim_env.envs.lift_env import PandaLiftGymEnv as Env
    elif task == "stack":
        from sim_env.configs.stack_umi_env_cfg import StackUmiEnvConfig as Config
        from sim_env.envs.stack_env import PandaStackUmiGymEnv as Env
    else:
        raise ValueError(f"Unknown task {task!r}")
    config = type("DepthPoseConfig", (Config,), {"SEED": 0, "IMAGE_OBS": False, "SLEEP": False})
    return Env(config=config, render_mode="rgb_array")


def main() -> None:
    from sim.object_pose_tasks import TASKS, make_estimator

    args = _args()
    paths = sorted({p for pattern in args.demo_glob for p in glob.glob(pattern)})
    if not paths:
        raise SystemExit("No demo files matched")

    spec = TASKS[args.task]
    env = make_task_env(args.task)
    env.reset()

    if args.estimator == "triangulation":
        settings = {"width": args.width, "height": args.height, "tracker": args.tracker, "seed": args.seed,
                    "latch_signal": args.latch_signal}

    else:
        settings = {"camera": args.camera, "width": args.width, "height": args.height,
                    "nut_tracking": args.nut_tracking, "latch_signal": args.latch_signal}

    estimator = make_estimator(args.estimator, env, args.task, settings)
    keys = ("anchor_pose_world", "next_anchor_pose_world") + (
        ("other_pose_world", "next_other_pose_world") if spec.other_key else ())
    totals = {"states": 0, "tcp_err": [], "nut_xy_err": [], "nut_xy_err_free": [], "peg_err": [], "hidden": 0}

    try:
        for path in paths:
            out = sidecar_path(path, args.camera, args.nut_tracking, args.estimator, args.tracker, args.latch_signal)

            if out.exists() and not args.overwrite:
                print(f"skip (exists) {out}")
                continue

            with open(path, "rb") as handle:
                transitions = pickle.load(handle)
            n = len(transitions)
            arrays = {key: np.full((n, 7), np.nan) for key in keys}
            tcp_errors = []

            for indices in _episodes(transitions):
                estimator.reset_state()
                states = [("", indices[0], transitions[indices[0]]["humanego_observation"], None)]
                states += [("next_", i, transitions[i]["next_humanego_observation"],
                            float(np.asarray(transitions[i]["actions"])[-1])) for i in indices]

                for prefix, index, state, command in states:
                    tcp_errors.append(set_scene_from_state(env, state))
                    nut, peg = estimator.update(state["tcp_pose_world"], state["grasp"], gripper_command=command)
                    arrays[f"{prefix}anchor_pose_world"][index] = nut

                    if spec.other_key:  # not estimated: the second object stays at its known pose
                        arrays[f"{prefix}other_pose_world"][index] = peg if peg is not None else state[spec.other_key]
                    true_nut = np.asarray(state[spec.anchor_key])
                    error = float(np.linalg.norm(nut[:2] - true_nut[:2]))
                    totals["nut_xy_err"].append(error)
                    totals["hidden"] += args.nut_tracking == "depth" and not estimator.nut_visible

                    if estimator._latch_offset is None:
                        totals["nut_xy_err_free"].append(error)

                    if peg is not None:
                        totals["peg_err"].append(float(np.linalg.norm(peg[:3] - np.asarray(state[spec.other_key][:3]))))
                
                for prev, cur in zip(indices[:-1], indices[1:]):
                    arrays["anchor_pose_world"][cur] = arrays["next_anchor_pose_world"][prev]

                    if spec.other_key:
                        arrays["other_pose_world"][cur] = arrays["next_other_pose_world"][prev]

            if any(np.isnan(a).any() for a in arrays.values()):
                raise RuntimeError(f"Missing estimates for {path}")

            if max(tcp_errors) > 3e-3: 
                raise RuntimeError(f"Scene rebuild mismatch in {path}: TCP error {max(tcp_errors) * 1000:.2f} mm")
                
            totals["states"] += len(tcp_errors)
            totals["tcp_err"] += tcp_errors
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, **arrays, settings=json.dumps(estimator.settings()),
                                source=str(Path(path).resolve()), transitions=n)
            print(f"wrote {out} ({n} transitions)")

    finally:
        estimator.close()
        env.close()

    if totals["states"]:
        mm = lambda v: np.asarray(v) * 1000  # noqa: E731
        print(f"\n{totals['states']} states; max scene-rebuild TCP error {mm(totals['tcp_err']).max():.3f} mm")

        if args.nut_tracking == "depth":
            print(f"nut hidden from the camera (pose carried/held instead): {totals['hidden']} states")

        for key, label in (("nut_xy_err_free", "object xy error (not grasped)"),
                           ("nut_xy_err", "object xy error (all states incl. latched)"),
                           ("peg_err", "second-object 3D error")):

            if not totals[key]:
                continue

            values = mm(totals[key])
            print(f"{label}: median {np.median(values):.1f} mm, p90 {np.percentile(values, 90):.1f} mm, "
                  f"max {values.max():.1f} mm")


if __name__ == "__main__":
    main()
