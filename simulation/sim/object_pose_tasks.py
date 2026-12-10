"""Sets each task's pose-estimation settings and picks the estimator (true pose, depth, or HumanEgo) for training and evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from sim.depth_object_pose import DepthObjectPoseEstimator
from sim.triangulated_object_pose import KeypointDepthObjectPoseEstimator
from sim.triangulated_object_pose import TriangulatedObjectPoseEstimator
from sim.depth_object_pose import normalize_settings
from sim.precompute_depth_object_poses import sidecar_path

SOURCES = ("privileged", "depth", "triangulation")
ROLLOUT_SOURCES = ("checkpoint", "privileged", "depth", "triangulation", "keypoint_depth")


@dataclass(frozen=True)
class TaskSpec:
    anchor_key: str  # state key of the grasped object's world pose
    other_key: str | None  # state key of the second object (None: task has none)
    anchor_shape: str  # orientation rule, sim.depth_object_pose.rotation_from_points
    other_estimated: bool  # False: second object kept at its known (fixed) pose
    head_lookat: tuple[float, float, float]  # where the HumanEgo head sweep fixates
    head_elevation_deg: float = -45.0
    min_component_px: int = 30
    latch_signal: str = "command"
    latch_max_distance_m: float = 0.20
    min_pixels: int = 50


TASKS = {
    "nut_assembly": TaskSpec("anchor_pose_world", "other_pose_world", "square_nut", True, (0.06, 0.14, 0.84),
                             min_component_px=0),
    "pick_place": TaskSpec("anchor_pose_world", "other_pose_world", "box", False, (0.1, -0.25, 0.84),
                           head_elevation_deg=-60.0),  # steeper, to see into the bin
    "lift": TaskSpec("cube_pose_world", None, "box", False, (0.0, 0.0, 0.83)),
    "stack": TaskSpec("anchor_pose_world", "other_pose_world", "box", True, (0.0, 0.0, 0.83)),
}


def env_bodies(env, task: str) -> tuple[int, int | None]:
    """(grasped object body, estimated second-object body or None) in a task env."""
    if task == "nut_assembly":
        return env.object_body_id, env.target_body_id
    if task == "pick_place":
        return env.object_body_id, None
    if task == "lift":
        return env._env.cube_body_id, None
    if task == "stack":
        return env.object_body_id, env.target_body_id
    raise ValueError(f"Unknown task {task!r}")


def make_estimator(source: str, env, task: str, settings: dict | None = None):
    """Estimator for ``source`` in ``env``; ``settings`` (from training, minus bookkeeping keys)
    reproduce the training-time estimator, otherwise the task defaults are used."""
    spec = TASKS[task]
    sim = env._env.sim
    anchor, other = env_bodies(env, task)
    kwargs = dict(settings or {})
    for key in ("estimator", "other_object"):
        kwargs.pop(key, None)
    kwargs.setdefault("anchor_shape", spec.anchor_shape)
    kwargs.setdefault("min_component_px", spec.min_component_px)
    kwargs.setdefault("min_pixels", spec.min_pixels)
    kwargs.setdefault("latch_signal", spec.latch_signal)

    if kwargs["latch_signal"] == "command":
        kwargs.setdefault("latch_max_distance_m", spec.latch_max_distance_m)
    common = dict(nut_body=anchor, peg_body=other)

    if source == "depth":
        return DepthObjectPoseEstimator(sim.model._model, sim.data._data, **common, **kwargs)

    if source == "keypoint_depth":
        kwargs.pop("nut_tracking", None)
        return KeypointDepthObjectPoseEstimator(sim.model._model, sim.data._data, **common, **kwargs)

    if source == "triangulation":
        kwargs.pop("nut_tracking", None)
        kwargs.setdefault("head_lookat", spec.head_lookat)
        kwargs.setdefault("head_elevation_deg", spec.head_elevation_deg)
        return TriangulatedObjectPoseEstimator(sim.model._model, sim.data._data, **common, **kwargs)
    raise ValueError(f"Unknown object pose source {source!r}")


# ---------------- Training: replace recorded poses with precomputed estimates ----------------
def add_training_args(parser) -> None:
    parser.add_argument("--object-pose-source", choices=SOURCES, default="privileged",
                        help="Object poses in the training data: simulator truth, a fixed depth camera "
                             "(depth), or HumanEgo-style head-sweep triangulation; precompute the estimates "
                             "with sim.precompute_depth_object_poses --task ... first.")
    parser.add_argument("--depth-pose-camera", default="agentview")
    parser.add_argument("--depth-object-tracking", "--depth-nut-tracking", dest="depth_object_tracking",
                        choices=("latch", "depth"), default="latch",
                        help="With --object-pose-source depth: latch = grasped object estimated once then "
                             "carried with the gripper (HumanEgo); depth = its position re-estimated every step.")
    parser.add_argument("--triangulation-tracker", choices=("cotracker3", "synthetic"), default="cotracker3",
                        help="With --object-pose-source triangulation: which precomputed tracker estimates to use.")
    parser.add_argument("--latch-signal", choices=("command", "opening"), default="command",
                        help="What latched the object in the precomputed estimates: the gripper close command "
                             "(HumanEgo, default) or measured finger closure > 0.5 (the earlier NutAssembly rule).")


def apply_training_poses(args, config, episodes, source_paths, task: str) -> None:
    """Before statistics and windows (the anchor frame becomes the estimated initial pose)."""
    if args.object_pose_source == "privileged":
        return

    if args.object_pose_source == "triangulation" and args.depth_object_tracking != "latch":
        raise SystemExit("--object-pose-source triangulation always latches the grasped object")

    config.object_pose_source = args.object_pose_source
    config.depth_pose_settings = apply_object_poses(
        episodes, source_paths, task, args.depth_pose_camera, args.depth_object_tracking,
        args.object_pose_source, args.triangulation_tracker, args.latch_signal)
    config.validate()

    print(f"Object poses from {args.object_pose_source}: {config.depth_pose_settings}")


def apply_object_poses(episodes: list[list[dict]], paths: Sequence[str], task: str, camera: str,
                       nut_tracking: str = "latch", estimator: str = "depth",
                       tracker: str = "cotracker3", latch_signal: str = "opening") -> dict[str, Any]:
    spec = TASKS[task]
    settings = None
    cursor = 0
    for path in paths:
        sidecar = sidecar_path(path, camera, nut_tracking, estimator, tracker, latch_signal)

        if not sidecar.exists():
            raise FileNotFoundError(
                f"Missing {sidecar}; run: MUJOCO_GL=egl python -m sim.precompute_depth_object_poses "
                f"--task {task} --demo-glob '{path}' --estimator {estimator} --tracker {tracker} "
                f"--camera {camera} --nut-tracking {nut_tracking} --latch-signal {latch_signal}")

        data = np.load(sidecar)
        file_settings = normalize_settings(json.loads(str(data["settings"])))

        if file_settings.get("estimator", "depth").startswith("triangulation") != (estimator == "triangulation"):
            raise ValueError(f"{sidecar} was made by {file_settings.get('estimator')}, expected {estimator}")

        if estimator == "triangulation" and file_settings.get("tracker", "synthetic") != tracker:
            raise ValueError(f"{sidecar} used tracker {file_settings.get('tracker', 'synthetic')}, expected {tracker}")

        if file_settings["nut_tracking"] != nut_tracking:
            raise ValueError(f"{sidecar} uses nut_tracking={file_settings['nut_tracking']}, expected {nut_tracking}")

        if file_settings["latch_signal"] != latch_signal:
            raise ValueError(f"{sidecar} latched on {file_settings['latch_signal']}, expected {latch_signal}")

        if file_settings["anchor_shape"] != spec.anchor_shape:
            raise ValueError(f"{sidecar} was made for anchor shape {file_settings['anchor_shape']}, not {task}")

        if settings is None:
            settings = file_settings

        elif file_settings != settings:
            raise ValueError(f"Depth-pose settings differ in {sidecar}")
        has_other = spec.other_key is not None and "other_pose_world" in data.files
        total, index = int(data["transitions"]), 0

        while index < total:
            if cursor >= len(episodes):
                raise ValueError(f"{sidecar} has more transitions than the loaded episodes")

            for transition in episodes[cursor]:
                for key, prefix in (("humanego_observation", ""), ("next_humanego_observation", "next_")):
                    state = dict(transition[key])
                    state[spec.anchor_key] = data[f"{prefix}anchor_pose_world"][index].tolist()

                    if has_other:
                        state[spec.other_key] = data[f"{prefix}other_pose_world"][index].tolist()
                    transition[key] = state
                index += 1
            cursor += 1

        if index != total:
            raise ValueError(f"{sidecar} transition count does not line up with episode boundaries")

    if cursor != len(episodes):
        raise ValueError("Some loaded episodes have no depth-pose sidecar entries")
    return settings


# ---------------- Rollout: policy-facing object poses ----------------
def add_rollout_args(parser) -> None:
    parser.add_argument("--object-pose-source", choices=ROLLOUT_SOURCES, default="checkpoint",
                        help="Object poses fed to the policy: as trained (default), simulator truth, a fixed "
                             "depth camera (depth), HumanEgo-style head-sweep triangulation, or keypoint_depth "
                             "(HumanEgo's robot-side DepthLifter). A triangulation-trained policy deployed as "
                             "HumanEgo deploys: --object-pose-source keypoint_depth.")
    parser.add_argument("--depth-pose-camera", default=None,
                        help="Camera for depth estimates; defaults to the checkpoint's, else agentview.")
    parser.add_argument("--depth-object-tracking", "--depth-nut-tracking", dest="depth_object_tracking",
                        choices=("latch", "depth"), default=None,
                        help="Grasped-object tracking for depth estimates; defaults to the checkpoint's, else latch.")


class RolloutObjectPoses:
    def __init__(self, args, config, env, task: str, get_state):
        self.env, self.task, self.spec, self.get_state = env, task, TASKS[task], get_state
        self.trained_source = getattr(config, "object_pose_source", "privileged")
        source = self.trained_source if args.object_pose_source == "checkpoint" else args.object_pose_source
        self.source = source
        trained = normalize_settings(config.depth_pose_settings) if source == self.trained_source else None
        trained_any = normalize_settings(config.depth_pose_settings)
        latch_rule = {k: trained_any[k] for k in ("latch_signal", "latch_grasp_threshold", "latch_max_distance_m")
                      if k in trained_any} if trained_any else {}
        self.estimator = None
        if source == "keypoint_depth":
            self.estimator = make_estimator(source, env, task,
                                            {"camera": args.depth_pose_camera or "agentview", **latch_rule})
        elif source == "triangulation":
            settings = {k: v for k, v in (trained or latch_rule).items() if k != "nut_tracking"}

            if trained and "tracker" not in trained:
                settings["tracker"] = "synthetic"  # estimates made before the tracker was selectable
            settings["seed"] = args.env_seed  # fresh tracker noise per evaluation seed, same distribution
            self.estimator = make_estimator(source, env, task, settings)

            if trained:
                actual = normalize_settings(self.estimator.settings())
                differing = {k for k in trained if k != "seed" and actual.get(k) != trained[k]}
                if differing:
                    raise ValueError(f"Triangulation settings differ from training: {sorted(differing)}")

        elif source == "depth":
            settings = dict(trained or latch_rule)
            if args.depth_pose_camera:
                settings["camera"] = args.depth_pose_camera
            overridden = (args.depth_object_tracking is not None and trained is not None
                          and args.depth_object_tracking != trained["nut_tracking"])

            if args.depth_object_tracking:
                settings["nut_tracking"] = args.depth_object_tracking
            self.estimator = make_estimator(source, env, task, settings)

            if overridden:
                print(f"NOTE: policy trained with object tracking={trained['nut_tracking']}, "
                      f"rolled out with {args.depth_object_tracking}.")

            elif trained and normalize_settings(self.estimator.settings()) != trained:
                raise ValueError(f"Depth estimator differs from training: {self.estimator.settings()} vs {trained}")

        if source != self.trained_source:
            print(f"NOTE: policy trained on {self.trained_source} object poses, rolled out with {source}.")


    def _observe(self, reset: bool = False, gripper_command: float | None = None) -> tuple[dict, dict]:
        true_state = self.get_state(self.env)
        if self.estimator is None:
            return true_state, true_state

        if reset:
            self.estimator.reset_state()
        anchor, other = self.estimator.update(true_state["tcp_pose_world"], true_state["grasp"], gripper_command=gripper_command)
        state = {**true_state, self.spec.anchor_key: anchor.tolist()}

        if other is not None:
            state[self.spec.other_key] = other.tolist()

        return state, true_state


    def _error(self, state, true_state) -> float:
        key = self.spec.anchor_key
        return float(np.linalg.norm(np.asarray(state[key][:3]) - np.asarray(true_state[key][:3])))


    def start_episode(self) -> tuple[dict, dict]:
        state, true_state = self._observe(reset=True)
        self._errors = [self._error(state, true_state)]
        self._carry = [] 
        self._carry_height = float(true_state[self.spec.anchor_key][2]) + 0.03
        return state, true_state


    def after_step(self, gripper_command: float | None = None) -> tuple[dict, dict]:
        state, true_state = self._observe(gripper_command=gripper_command)
        self._errors.append(self._error(state, true_state))

        if true_state["grasp"] > 0.5 and true_state[self.spec.anchor_key][2] > self._carry_height:
            self._carry.append(self._errors[-1])

        return state, true_state


    def episode_errors(self) -> dict:
        carry = self._carry
        return {"initial": self._errors[0], "mean": float(np.mean(self._errors)), "max": float(np.max(self._errors)),
                "carry_median": float(np.median(carry)) if carry else None,  # None if never carried
                "carry_max": float(np.max(carry)) if carry else None,
                "carry_last": carry[-1] if carry else None}


    def result_fields(self) -> dict:
        return {"trained_object_pose_source": self.trained_source, "object_pose_source": self.source,
                "depth_pose_settings": None if self.estimator is None else self.estimator.settings()}


    def close(self) -> None:
        if self.estimator is not None:
            self.estimator.close()
