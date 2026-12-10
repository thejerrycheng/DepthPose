# based on external/hil-serl/examples/record_demos.py
import os
from tqdm import tqdm
import numpy as np
import copy
import pickle as pkl
import datetime
import json
from pathlib import Path
from absl import app, flags
import time

from sim_env.collect_data.demo_dataset import LIFT_ACTION_SCHEMA
from sim_env.utils import humanego_lift, humanego_nut_assembly, humanego_pick_place
from sim_env.utils.humanego_lift import get_static_camera_metadata

# Experiments that record HumanEgo privileged state each step, and the function that reads it.
HUMANEGO_STATE_FNS = {
    "lift": humanego_lift.get_privileged_state,
    "pick_place": humanego_pick_place.get_privileged_state,
    "nut_assembly": humanego_nut_assembly.get_privileged_state,
}


def _humanego_state(base_env):
    state_fn = HUMANEGO_STATE_FNS.get(FLAGS.exp_name)
    return state_fn(base_env) if state_fn is not None else None


LEGACY_ACTION_SCHEMA = "cartesian_delta_xyz_rotvec_plus_binary_gripper_legacy"

# from external.conrft.examples.data_util import add_mc_returns_to_trajectory, add_embeddings_to_trajectory, add_next_embeddings_to_trajectory
# from octo.model.octo_model import OctoModel

FLAGS = flags.FLAGS
flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("successes_needed", 20, "Number of successful demos to collect.")
flags.DEFINE_float("reward_scale", 1.0, "reward_scale ")
flags.DEFINE_float("reward_bias", 0.0, "reward_bias")
flags.DEFINE_integer("env_seed", 0, "Number of successful demos to collect.")
flags.DEFINE_integer(
    "control_freq",
    None,
    "Optional MuJoCo control frequency in Hz (default: task config, 30 Hz for Lift).",
)
flags.DEFINE_enum(
    "lift_cube_placement_mode", "fixed", ["fixed", "jitter", "random"],
    "Lift cube reset placement: fixed for smallest-data checks, local jitter, or robosuite random.",
)
flags.DEFINE_float("lift_cube_x_m", 0.0, "Cube x offset from Lift table center in fixed/jitter modes.")
flags.DEFINE_float("lift_cube_y_m", 0.0, "Cube y offset from Lift table center in fixed/jitter modes.")
flags.DEFINE_float("lift_cube_yaw_deg", 0.0, "Cube yaw in degrees in fixed/jitter modes.")
flags.DEFINE_float("lift_cube_jitter_xy_m", 0.005, "Symmetric x/y half-width in jitter mode.")
flags.DEFINE_float("lift_cube_jitter_yaw_deg", 10.0, "Symmetric yaw half-width in jitter mode.")
flags.DEFINE_enum(
    "lift_robot_start_mode", "fixed", ["fixed", "random"],
    "Reuse the first sampled robot joint start, or randomize robot joints per reset.",
)
flags.DEFINE_string(
    "lift_robot_initial_qpos", None,
    "Optional comma-separated Panda joint start copied from demo metadata; requires fixed robot mode.",
)
flags.DEFINE_bool("lift_initial_gripper_open", True, "Start each Lift demo with open fingers.")
flags.DEFINE_integer(
    "export_body_pose_samples",
    0,
    "Number of rendered post-reset MuJoCo world body pose JSON snapshots to export.",
)
flags.DEFINE_string(
    "body_pose_export_dir",
    None,
    "Directory for exported body pose JSON snapshots. Defaults to a timestamped folder under exported_scenes.",
)
flags.DEFINE_bool(
    "export_body_poses_only",
    False,
    "Export body pose snapshots and exit without collecting demos.",
)
flags.DEFINE_bool(
    "stream_body_poses_to_ml2",
    False,
    "Send MuJoCo world body pose JSON snapshots to Magic Leap 2 after each rendered update.",
)
flags.DEFINE_string(
    "ml2_host",
    "192.168.42.129",
    "Magic Leap 2 IP address for scene JSON streaming.",
)
flags.DEFINE_integer(
    "ml2_umq_port",
    50002,
    "Magic Leap 2 UMQ port for scene JSON streaming.",
)
flags.DEFINE_bool(
    "ml2_wait_for_response",
    True,
    "Block after each streamed scene JSON until Unity returns the UMQ response.",
)
flags.DEFINE_bool(
    "ml2_log_responses",
    False,
    "Print each Unity UMQ response received while streaming scene JSON.",
)
flags.DEFINE_integer(
    "ml2_stream_every_n_steps",
    1,
    "Stream one body pose snapshot every N env.step calls. Resets are always streamed.",
)
flags.DEFINE_bool(
    "reduced_policy_camera_rendering",
    True,
    "Render policy cameras near their final observation sizes instead of 640x480.",
)
flags.DEFINE_bool(
    "show_mujoco_viewer",
    False,
    "Open the desktop MuJoCo scene viewer; policy cameras remain offscreen.",
)
flags.DEFINE_integer(
    "mujoco_viewer_width",
    640,
    "Desktop MuJoCo viewer width in pixels.",
)
flags.DEFINE_integer(
    "mujoco_viewer_height",
    480,
    "Desktop MuJoCo viewer height in pixels.",
)
flags.DEFINE_float(
    "min_gripper_action_std",
    0.01,
    "Reject a successful trajectory if actions[6] varies by less than this amount.",
)

allow_retry_from_same_state = True
save_video = False


def _unwrap_to_robosuite_base(env):
    cur = env
    for _ in range(64):
        if hasattr(cur, "_env") and hasattr(cur._env, "sim"):
            return cur
        if hasattr(cur, "env"):
            cur = cur.env
            continue
        break
    raise RuntimeError("Could not find wrapped RobosuiteBaseEnv with a robosuite _env.")


def _to_jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _validate_rgb_observation(observation, camera_keys, label):
    """Ensure each collected policy camera is stored as a stacked RGB frame."""
    if not isinstance(observation, dict):
        raise TypeError(f"{label} must be a dictionary to contain RGB observations")

    shapes = {}
    for camera_key in camera_keys:
        if camera_key not in observation:
            raise ValueError(
                f"{label} is missing required RGB camera observation "
                f"'{camera_key}'. Demo collection always captures RGB frames."
            )
        frames = np.asarray(observation[camera_key])
        if frames.dtype != np.uint8:
            raise TypeError(
                f"{label}['{camera_key}'] has dtype {frames.dtype}; expected uint8 RGB"
            )
        if frames.ndim != 4 or frames.shape[0] != 2 or frames.shape[-1] != 3:
            raise ValueError(
                f"{label}['{camera_key}'] has shape {frames.shape}; expected "
                "(2, height, width, 3) for two stacked RGB frames"
            )
        shapes[camera_key] = list(frames.shape)
    return shapes


def _lift_setup_overrides():
    if FLAGS.exp_name != "lift":
        return None
    values = np.asarray(
        [FLAGS.lift_cube_x_m, FLAGS.lift_cube_y_m, FLAGS.lift_cube_yaw_deg,
         FLAGS.lift_cube_jitter_xy_m, FLAGS.lift_cube_jitter_yaw_deg],
        dtype=np.float64,
    )
    if not np.isfinite(values).all() or np.any(values[3:] < 0):
        raise ValueError("Lift cube position/yaw must be finite and jitter widths nonnegative")
    if FLAGS.lift_cube_placement_mode != "random" and np.any(np.abs(values[:2]) + values[3] > 0.35):
        raise ValueError("Lift cube x/y plus jitter must stay within 0.35 m of table center")
    qpos = None
    if FLAGS.lift_robot_initial_qpos is not None:
        if FLAGS.lift_robot_start_mode != "fixed":
            raise ValueError("--lift_robot_initial_qpos requires --lift_robot_start_mode=fixed")
        try:
            qpos = tuple(float(value.strip()) for value in FLAGS.lift_robot_initial_qpos.split(","))
        except ValueError as exc:
            raise ValueError("--lift_robot_initial_qpos must contain seven comma-separated numbers") from exc
        if len(qpos) != 7 or not np.isfinite(qpos).all():
            raise ValueError("--lift_robot_initial_qpos must contain seven finite joint values")
    return {
        "CUBE_PLACEMENT_MODE": FLAGS.lift_cube_placement_mode,
        "CUBE_PLACEMENT_XY_M": (float(values[0]), float(values[1])),
        "CUBE_PLACEMENT_YAW_RAD": float(np.deg2rad(values[2])),
        "CUBE_JITTER_XY_M": float(values[3]),
        "CUBE_JITTER_YAW_RAD": float(np.deg2rad(values[4])),
        "LOCK_FIRST_RESET_ROBOT_JOINTS": FLAGS.lift_robot_start_mode == "fixed",
        "ROBOT_INITIAL_QPOS": qpos,
        "INITIAL_GRIPPER_OPEN": bool(FLAGS.lift_initial_gripper_open),
    }


def _model_names(model, attr_name, count_name, id2name_name):
    names = getattr(model, attr_name, None)
    if names is not None:
        return list(names)
    id2name = getattr(model, id2name_name, None)
    if id2name is not None:
        return [id2name(i) for i in range(int(getattr(model, count_name)))]
    return [None] * int(getattr(model, count_name))


def _body_pose_snapshot(robosuite_env):
    sim = robosuite_env.sim
    model = sim.model
    data = sim.data

    names = _model_names(model, "body_names", "nbody", "body_id2name")
    snapshot = {}
    for i, name in enumerate(names):
        if name is None:
            continue
        snapshot[name] = {
            "pos": _to_jsonable(data.body_xpos[i].copy()),
            "quat_wxyz": _to_jsonable(data.body_xquat[i].copy()),
        }
    return snapshot


def _body_pose_export_dir():
    sample_count = FLAGS.export_body_pose_samples
    if sample_count <= 0:
        return None

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = (
        Path(FLAGS.body_pose_export_dir)
        if FLAGS.body_pose_export_dir
        else Path("exported_scenes") / f"{FLAGS.exp_name}_body_pose_samples_{timestamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _capture_body_pose_sample(env, sample_idx):
    snapshot = _current_body_pose_snapshot(env)
    print(f"Captured rendered body pose sample {sample_idx + 1}/{FLAGS.export_body_pose_samples}")
    return snapshot


def _current_body_pose_snapshot(env):
    robosuite_env = _unwrap_to_robosuite_base(env)._env
    return _body_pose_snapshot(robosuite_env)


def _open_scene_transmitter():
    if not FLAGS.stream_body_poses_to_ml2:
        return None
    from test_scene_transmission import SceneJsonTransmitter

    transmitter = SceneJsonTransmitter(
        host=FLAGS.ml2_host,
        port=FLAGS.ml2_umq_port,
        wait_for_response=FLAGS.ml2_wait_for_response,
    )
    transmitter.open()
    print(f"Streaming body pose JSON snapshots to Magic Leap 2 at {FLAGS.ml2_host}:{FLAGS.ml2_umq_port}")
    return transmitter


def _close_scene_transmitter(transmitter):
    if transmitter is not None:
        transmitter.close()


def _close_env_and_scene_transmitter(env, transmitter):
    _set_post_physics_scene_stream(env, None)
    _close_scene_transmitter(transmitter)
    if hasattr(env, "close"):
        env.close()


def _stream_current_body_pose(transmitter, env, label):
    if transmitter is None:
        return
    response = transmitter.send(_current_body_pose_snapshot(env))
    if FLAGS.ml2_log_responses and response is not None:
        print(f"ML2 scene stream response ({label}): {response}")


def _set_post_physics_scene_stream(env, transmitter):
    """Publish completed MuJoCo state before optional policy-camera rendering."""
    base_env = _unwrap_to_robosuite_base(env)
    if transmitter is None:
        base_env.set_post_physics_callback(None)
        return

    stream_state = {"step": 0}

    def publish(robosuite_env):
        stream_state["step"] += 1
        if stream_state["step"] % max(1, FLAGS.ml2_stream_every_n_steps) != 0:
            return
        response = transmitter.send(_body_pose_snapshot(robosuite_env))
        if FLAGS.ml2_log_responses and response is not None:
            print(
                f"ML2 scene stream response (step {stream_state['step']}): "
                f"{response}"
            )

    base_env.set_post_physics_callback(publish)


def _write_body_pose_samples(samples, output_dir):
    for sample_idx, snapshot in enumerate(samples):
        file_path = output_dir / f"{FLAGS.exp_name}_body_poses_after_reset_{sample_idx:03d}.json"
        file_path.write_text(
            json.dumps(snapshot, separators=(",", ":")),
            encoding="utf-8",
        )
    print(f"Exported {len(samples)} rendered body pose samples to: {output_dir}")


def _write_body_pose_manifest(output_dir, sample_count):
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "exp_name": FLAGS.exp_name,
                "env_seed": FLAGS.env_seed,
                "requested_sample_count": FLAGS.export_body_pose_samples,
                "sample_count": sample_count,
                "capture_timing": "single rendered run: initial env.reset(), then subsequent env.step() calls before the next reset",
                "format": {
                    "frame": "mujoco_world",
                    "quat_order": "wxyz",
                    "structure": {"body_name": {"pos": "[x, y, z]", "quat_wxyz": "[w, x, y, z]"}},
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Exported body pose sample manifest: {manifest_path}")


def _write_body_pose_export(samples, output_dir):
    if not samples:
        return
    _write_body_pose_samples(samples, output_dir)
    _write_body_pose_manifest(output_dir, len(samples))


def _write_demo_metadata(file_name, transitions, success_count, env):
    base_env = _unwrap_to_robosuite_base(env)
    env_config = base_env.config
    first_obs = transitions[0]["observations"] if transitions else {}
    continuous_gripper = bool(
        getattr(env_config, "CONTINUOUS_GRIPPER_ACTION", False)
    )
    action_schema = LIFT_ACTION_SCHEMA if continuous_gripper else LEGACY_ACTION_SCHEMA
    metadata = {
        "schema_version": 2,
        "action_schema": action_schema,
        "gripper_action": {
            "type": (
                "absolute_continuous_target"
                if continuous_gripper
                else "legacy_binary_command"
            ),
            **(
                {
                    "closed": -1.0,
                    "open": 1.0,
                    "panda_finger_q_range_m": [0.0, 0.04],
                }
                if continuous_gripper
                else {}
            ),
        },
        "experiment": FLAGS.exp_name,
        "environment_seed": FLAGS.env_seed,
        "control_frequency_hz": int(env_config.CONTROL_FREQ),
        "successes": success_count,
        "transitions": len(transitions),
        "observation_horizon": 2,
        "observation_shapes": {
            key: list(np.asarray(value).shape) for key, value in first_obs.items()
        },
        "reduced_policy_camera_rendering": FLAGS.reduced_policy_camera_rendering,
        "rgb_observations": {
            "saved_in_transition_pickle": True,
            "color_space": "RGB",
            "dtype": "uint8",
            "camera_keys": list(getattr(env_config, "REALSENSE_CAMERAS", [])),
            "observation_shapes": {
                key: list(np.asarray(first_obs[key]).shape)
                for key in getattr(env_config, "REALSENSE_CAMERAS", [])
                if key in first_obs
            },
        },
    }
    if FLAGS.exp_name == "lift":
        metadata["transition_schema"] = "humanego_lift_privileged_v1"
        metadata["privileged_observation_fields"] = [
            "tcp_pose_world",
            "cube_pose_world",
            "gripper_open_fraction",
            "grasp",
            "camera_uv",
            "camera_uv_valid",
        ]
        metadata["humanego_static_camera"] = get_static_camera_metadata(base_env)
        locked_qpos = base_env.locked_robot_initial_qpos or []
        sampled_epsilon = base_env.locked_robot_initial_qpos_epsilon or []
        metadata["robot_initialization"] = {
            "noise": env_config.ROBOT_INITIALIZATION_NOISE,
            "lock_first_reset_joints": bool(
                env_config.LOCK_FIRST_RESET_ROBOT_JOINTS
            ),
            "locked_qpos": [qpos.tolist() for qpos in locked_qpos],
            "sampled_epsilon": [epsilon.tolist() for epsilon in sampled_epsilon],
        }
        metadata["lift_setup"] = {
            "cube_placement_mode": env_config.CUBE_PLACEMENT_MODE,
            "cube_placement_xy_m": list(env_config.CUBE_PLACEMENT_XY_M),
            "cube_placement_yaw_rad": float(env_config.CUBE_PLACEMENT_YAW_RAD),
            "cube_jitter_xy_m": float(env_config.CUBE_JITTER_XY_M),
            "cube_jitter_yaw_rad": float(env_config.CUBE_JITTER_YAW_RAD),
            "robot_start_mode": (
                "fixed" if env_config.LOCK_FIRST_RESET_ROBOT_JOINTS else "random"
            ),
            "initial_gripper_open": bool(env_config.INITIAL_GRIPPER_OPEN),
            "initial_cube_poses_world": [
                transition["humanego_observation"]["cube_pose_world"]
                for transition in transitions
                if transition.get("step_in_episode") == 0
            ],
            "initial_tcp_poses_world": [
                transition["humanego_observation"]["tcp_pose_world"]
                for transition in transitions
                if transition.get("step_in_episode") == 0
            ],
        }
        metadata["lift_success"] = {
            "quantity": "cube_body_center_world_z_m",
            "comparison": ">",
            "threshold_m": 1.0,
            "table_height_m": 0.8,
            "height_above_table_m": 0.2,
        }
    if FLAGS.exp_name == "pick_place":
        # Same layout as the existing pick_place_umi demos (minus the UMI/Unity
        # registration and start-gate fields, which this collector does not produce).
        if env_config.LOCK_FIRST_RESET_ROBOT_JOINTS:
            robot_start_mode = "fixed"
        elif env_config.ROBOT_INITIALIZATION_NOISE == "default":
            robot_start_mode = "robosuite_default"
        else:
            robot_start_mode = "random"
        metadata["transition_schema"] = humanego_pick_place.TRANSITION_SCHEMA
        metadata["privileged_observation_fields"] = list(
            humanego_pick_place.PRIVILEGED_OBSERVATION_FIELDS
        )
        metadata["pick_place_umi_setup"] = {
            "action_scale": [float(x) for x in env_config.ACTION_SCALE],
            "object_type": env_config.OBJECT_TYPE,
            "robot_initialization_noise": env_config.ROBOT_INITIALIZATION_NOISE,
            "robot_start_mode": robot_start_mode,
            "object_placement_mode": "robosuite_default",
            "initial_gripper_open": bool(env_config.INITIAL_GRIPPER_OPEN),
            "fixed_bread_start": False,
            "post_success_hold_steps": int(env_config.SUCCESS_HOLD_STEPS),
        }
        metadata["humanego_static_camera"] = get_static_camera_metadata(base_env)
    if FLAGS.exp_name == "nut_assembly":
        # Same layout as the existing nut_assembly_umi demos (minus the UMI/Unity
        # registration and start-gate fields, which this collector does not produce).
        if env_config.LOCK_FIRST_RESET_ROBOT_JOINTS:
            robot_start_mode = "fixed"
        elif env_config.ROBOT_INITIALIZATION_NOISE == "default":
            robot_start_mode = "robosuite_default"
        else:
            robot_start_mode = "random"
        metadata["transition_schema"] = humanego_nut_assembly.TRANSITION_SCHEMA
        metadata["privileged_observation_fields"] = list(
            humanego_nut_assembly.PRIVILEGED_OBSERVATION_FIELDS
        )
        metadata["nut_assembly_umi_setup"] = {
            "action_scale": [float(x) for x in env_config.ACTION_SCALE],
            "nut_type": env_config.NUT_TYPE,
            "robot_initialization_noise": env_config.ROBOT_INITIALIZATION_NOISE,
            "robot_start_mode": robot_start_mode,
            "object_placement_mode": "robosuite_default",
            "initial_gripper_open": bool(env_config.INITIAL_GRIPPER_OPEN),
            "fixed_square_nut_start": False,
            "post_success_hold_steps": int(env_config.SUCCESS_HOLD_STEPS),
        }
        metadata["humanego_static_camera"] = get_static_camera_metadata(base_env)
    metadata_path = str(Path(file_name).with_suffix(".metadata.json"))
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    print(f"saved demo metadata to {metadata_path}")


def main(_):
    from train.mappings import CONFIG_MAPPING

    assert FLAGS.exp_name in CONFIG_MAPPING, 'Experiment folder not found.'
    if FLAGS.control_freq is not None and FLAGS.control_freq < 1:
        raise ValueError("--control_freq must be a positive integer in Hz")
    lift_setup_overrides = _lift_setup_overrides()
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    render_mode = "human" if FLAGS.show_mujoco_viewer else "rgb_array"
    # config.SEED = FLAGS.env_seed

    try:
        # for robosuite envs
        env = config.get_environment(fake_env=False, save_video=save_video,
                                    classifier=True, render_mode=render_mode,
                                    env_seed=FLAGS.env_seed,
                                    init_rg_heuristic=True, #TODO
                                    with_gripper_close_env=False,
                                    obs_horizon=2,
                                    reward_pos=10,
                                    reward_neg=-0.05,
                                    reduced_policy_camera_rendering=FLAGS.reduced_policy_camera_rendering,
                                    mujoco_viewer_width=FLAGS.mujoco_viewer_width,
                                    mujoco_viewer_height=FLAGS.mujoco_viewer_height,
                                    allow_retry_from_same_state=allow_retry_from_same_state,
                                     force_rgb_obs=True,
                                     control_freq=FLAGS.control_freq,
                                     env_config_overrides=lift_setup_overrides,
                                    )
    except:
        env = config.get_environment(fake_env=False, save_video=save_video,
                                    classifier=True, render_mode=render_mode,
                                    env_seed=FLAGS.env_seed,
                                    init_rg_heuristic=True, #TODO
                                    with_gripper_close_env=False,
                                    obs_horizon=2,
                                    reward_pos=10,
                                    reward_neg=-0.05,
                                    reduced_policy_camera_rendering=FLAGS.reduced_policy_camera_rendering,
                                    mujoco_viewer_width=FLAGS.mujoco_viewer_width,
                                    mujoco_viewer_height=FLAGS.mujoco_viewer_height,
                                     force_rgb_obs=True,
                                     control_freq=FLAGS.control_freq,
                                     env_config_overrides=lift_setup_overrides,
                                    )

    env_config = _unwrap_to_robosuite_base(env).config
    continuous_gripper = bool(
        getattr(env_config, "CONTINUOUS_GRIPPER_ACTION", False)
    )
    action_schema = LIFT_ACTION_SCHEMA if continuous_gripper else LEGACY_ACTION_SCHEMA

    body_pose_output_dir = _body_pose_export_dir()
    body_pose_samples = []
    body_pose_export_written = False
    body_pose_capture_active = body_pose_output_dir is not None
    scene_transmitter = _open_scene_transmitter()
    _set_post_physics_scene_stream(env, scene_transmitter)

    # model = OctoModel.load_pretrained(config.octo_path)
    # tasks = model.create_tasks(texts=[config.task_desc])

    obs, info = env.reset()
    base_env = _unwrap_to_robosuite_base(env)
    image_camera_keys = list(getattr(env_config, "REALSENSE_CAMERAS", []))
    if not image_camera_keys:
        raise RuntimeError(
            "RGB collection was requested, but the environment has no configured cameras."
        )
    expected_rgb_shapes = _validate_rgb_observation(
        obs, image_camera_keys, "reset observation"
    )
    _stream_current_body_pose(scene_transmitter, env, "reset")
    if body_pose_output_dir is not None:
        body_pose_samples.append(_capture_body_pose_sample(env, len(body_pose_samples)))
        if len(body_pose_samples) >= FLAGS.export_body_pose_samples:
            _write_body_pose_export(body_pose_samples, body_pose_output_dir)
            body_pose_export_written = True
            body_pose_capture_active = False
            if FLAGS.export_body_poses_only:
                _close_env_and_scene_transmitter(env, scene_transmitter)
                return

    # for _ in range(21): #this was used to calculate extra 10 trajectories with the same seed
    #     obs, info = env.reset()
    #     print(env.last_reset_pose)
    #     print()
    last_reset_pose = env.last_reset_pose
    print("Reset done")
    transitions = []
    success_count = 0
    success_needed = FLAGS.successes_needed
    pbar = tqdm(total=success_needed)
    trajectory = []
    returns = 0

    while success_count < success_needed:
        print("STEP:", len(trajectory))
        current_rgb_shapes = _validate_rgb_observation(
            obs, image_camera_keys, "current observation"
        )
        if current_rgb_shapes != expected_rgb_shapes:
            raise ValueError(
                "Policy camera RGB observation shapes changed during collection: "
                f"{expected_rgb_shapes} -> {current_rgb_shapes}"
            )
        humanego_observation = _humanego_state(base_env)
        actions = np.zeros(env.action_space.sample().shape)
        action_dict = {"expert_acts": True,
                     "action": actions}
        next_obs, rew, done, truncated, info = env.step(action_dict)
        next_humanego_observation = _humanego_state(base_env)
        next_rgb_shapes = _validate_rgb_observation(
            next_obs, image_camera_keys, "next observation"
        )
        if next_rgb_shapes != expected_rgb_shapes:
            raise ValueError(
                "Policy camera RGB observation shapes changed during collection: "
                f"{expected_rgb_shapes} -> {next_rgb_shapes}"
            )
        returns += rew
        if "intervene_action" in info:
            actions = info["intervene_action"]
            print("INTERVENTION")
        else:
            print("NO INTERVENTION")

        if (
            body_pose_capture_active
            and len(body_pose_samples) < FLAGS.export_body_pose_samples
        ):
            body_pose_samples.append(_capture_body_pose_sample(env, len(body_pose_samples)))
            if len(body_pose_samples) >= FLAGS.export_body_pose_samples:
                _write_body_pose_export(body_pose_samples, body_pose_output_dir)
                body_pose_export_written = True
                body_pose_capture_active = False
                if FLAGS.export_body_poses_only:
                    _close_env_and_scene_transmitter(env, scene_transmitter)
                    return
        
    
        # Zero-motion and hold actions are valid demonstrations. Saving every
        # step also preserves stacked-frame continuity and terminal transitions.
        transition_data = dict(
            observations=obs,
            actions=np.asarray(actions, dtype=np.float32),
            next_observations=next_obs,
            rewards=rew,
            masks=1.0 - done,
            dones=done,
            infos=info,
            reset_pose=last_reset_pose,
        )
        if FLAGS.exp_name in HUMANEGO_STATE_FNS:
            transition_data["humanego_observation"] = humanego_observation
            transition_data["next_humanego_observation"] = next_humanego_observation
        transition = copy.deepcopy(transition_data)
        trajectory.append(transition)

        pbar.set_description(f"Return: {returns}")

        obs = next_obs
        if done:
            if body_pose_capture_active:
                print(
                    "Body pose capture stopped because the first rendered run ended "
                    f"after {len(body_pose_samples)} samples."
                )
                _write_body_pose_export(body_pose_samples, body_pose_output_dir)
                body_pose_export_written = True
                body_pose_capture_active = False
                if FLAGS.export_body_poses_only:
                    _close_env_and_scene_transmitter(env, scene_transmitter)
                    return

            if info["succeed"]:
                # trajectory = add_mc_returns_to_trajectory(
                #     trajectory, config.discount, FLAGS.reward_scale, FLAGS.reward_bias, reward_neg=-0.05, is_sparse_reward=True)
                # trajectory = add_embeddings_to_trajectory(
                #     trajectory, model, tasks=tasks)
                # trajectory = add_next_embeddings_to_trajectory(trajectory)
                #
                gripper_std = None
                if continuous_gripper and config.GRIPPER_IS_ACTIVE:
                    gripper_actions = np.asarray(
                        [transition["actions"][-1] for transition in trajectory],
                        dtype=np.float32,
                    )
                    gripper_std = float(gripper_actions.std())
                if (
                    gripper_std is not None
                    and gripper_std < FLAGS.min_gripper_action_std
                ):
                    print(
                        "REJECTED SUCCESS: gripper actions did not vary enough "
                        f"(std={gripper_std:.6f}). Check finger tracking."
                    )
                else:
                    print("SUCCESS")
                    print("LENGTH IS ", len(trajectory))
                    for step_in_episode, transition in enumerate(trajectory):
                        transition["demo_episode_id"] = success_count
                        transition["step_in_episode"] = step_in_episode
                        transition["action_schema"] = action_schema
                        transitions.append(copy.deepcopy(transition))
                    success_count += 1
                    pbar.update(1)
            else:
                print("FAILURE")
                print("LENGTH IS ", len(trajectory))
            trajectory = []
            returns = 0
            if info["succeed"]:
                obs, info = env.reset()
            else:
                obs, info = env.reset(options={"reset_pose": last_reset_pose, "retry_from_same_state": True})
            _stream_current_body_pose(scene_transmitter, env, "reset")
            last_reset_pose = env.last_reset_pose
            print("DONE")
            time.sleep(3)
            print("CONTINUE")
            print("RESET POSE IS:", last_reset_pose)

    if not os.path.exists("./demo_data"):
        os.makedirs("./demo_data")
    if body_pose_output_dir is not None and body_pose_samples and not body_pose_export_written:
        _write_body_pose_export(body_pose_samples, body_pose_output_dir)
    uuid = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    file_name = f"./demo_data/{FLAGS.exp_name}_{success_needed}_demos_{uuid}.pkl"
    with open(file_name, "wb") as f:
        pkl.dump(transitions, f)
        print(f"saved {success_needed} demos to {file_name}")
    _write_demo_metadata(file_name, transitions, success_count, env)
    _set_post_physics_scene_stream(env, None)
    _close_scene_transmitter(scene_transmitter)



if __name__ == "__main__":
    app.run(main)
