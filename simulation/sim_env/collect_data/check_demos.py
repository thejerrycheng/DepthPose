import pickle as pkl
from absl import app, flags

from train.mappings import CONFIG_MAPPING

FLAGS = flags.FLAGS
flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_string("demos_path", "", "")

def main(_):
    assert FLAGS.exp_name in CONFIG_MAPPING, 'Experiment folder not found.'
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    env = config.get_environment(fake_env=False, save_video=False,
                                 classifier=True, render_mode="human",
                                 init_rg_heuristic=False, #TODO
                                 with_gripper_close_env=False,
                                 obs_horizon=2,
                                 reward_pos=10,
                                 reward_neg=-0.05,
                                 )

    with open(FLAGS.demos_path, 'rb') as f:
        data = pkl.load(f)

    reset_pose = data[0]["reset_pose"] #TODO
    obs, info = env.reset(options={"reset_pose": reset_pose})
    success_count = 0
    returns = 0

    for i, d in enumerate(data):
        action = d["actions"]
        next_obs, rew, done, truncated, info = env.step(action)

        returns += rew

        if done:
            if info["succeed"]:
                success_count += 1
            returns = 0
            if i+1 < len(data):
                reset_pose = data[i+1]["reset_pose"]  # TODO
                obs, info = env.reset(options={"reset_pose": reset_pose})
            print("DONE")
            print("SUCCESSES", success_count)


if __name__ == "__main__":
    app.run(main)
