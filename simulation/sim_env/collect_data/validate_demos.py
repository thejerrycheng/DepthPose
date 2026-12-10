"""Validate demonstration files against the policy observation/action contract."""

from absl import app, flags

from sim_env.collect_data.demo_dataset import (
    LIFT_ACTION_SCHEMA,
    load_demo_episodes,
    validate_demo_episodes,
)
from train.mappings import CONFIG_MAPPING


FLAGS = flags.FLAGS
flags.DEFINE_string("exp_name", "lift", "Training environment name.")
flags.DEFINE_multi_string("demo_path", None, "Demo pickle path or glob; repeatable.")
flags.DEFINE_integer("obs_horizon", 2, "Observation history used during collection.")
flags.DEFINE_bool(
    "allow_failed_episodes", False, "Allow terminal episodes not marked successful."
)
flags.DEFINE_bool(
    "allow_constant_gripper", False, "Allow datasets with no gripper-action variation."
)


def main(_):
    if FLAGS.exp_name not in CONFIG_MAPPING:
        raise ValueError(f"Unknown experiment: {FLAGS.exp_name}")
    if not FLAGS.demo_path:
        raise ValueError("At least one --demo_path is required")

    episodes, paths = load_demo_episodes(FLAGS.demo_path)
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    env = config.get_environment(
        fake_env=True,
        save_video=False,
        classifier=True,
        render_mode="rgb_array",
        init_rg_heuristic=False,
        obs_horizon=FLAGS.obs_horizon,
    )
    try:
        summary = validate_demo_episodes(
            episodes,
            paths,
            env.observation_space,
            env.action_space,
            require_success=not FLAGS.allow_failed_episodes,
            require_gripper_variation=not FLAGS.allow_constant_gripper,
            expected_action_schema=(
                LIFT_ACTION_SCHEMA if FLAGS.exp_name == "lift" else None
            ),
        )
        print(f"Files: {len(summary.paths)}")
        print(f"Episodes: {summary.episodes}")
        print(f"Successful episodes: {summary.successful_episodes}")
        print(f"Transitions: {summary.transitions}")
        print(f"Action minimum: {summary.action_min}")
        print(f"Action maximum: {summary.action_max}")
        print(f"Gripper action std: {summary.gripper_action_std:.6f}")
        for warning in summary.warnings:
            print(f"WARNING: {warning}")
        summary.raise_for_errors()
        print("Demonstration validation passed.")
    finally:
        env.close()


if __name__ == "__main__":
    app.run(main)
