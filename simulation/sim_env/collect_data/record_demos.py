# based on external/hil-serl/examples/record_demos.py
import os
from tqdm import tqdm
import numpy as np
import copy
import pickle as pkl
import datetime
from absl import app, flags
import time

from train.mappings import CONFIG_MAPPING

FLAGS = flags.FLAGS
flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("successes_needed", 20, "Number of successful demos to collect.")
flags.DEFINE_integer("env_seed", 0, "Number of successful demos to collect.")

def main(_):
    assert FLAGS.exp_name in CONFIG_MAPPING, 'Experiment folder not found.'
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    # config.SEED = FLAGS.env_seed
    env = config.get_environment(fake_env=False, save_video=False,
                                 classifier=True, render_mode="human",
                                 env_seed=FLAGS.env_seed,
                                 init_rg_heuristic=True)

    obs, info = env.reset()
    last_reset_pose = env.last_reset_pose
    print("Reset done")
    transitions = []
    success_count = 0
    success_needed = FLAGS.successes_needed
    pbar = tqdm(total=success_needed)
    trajectory = []
    returns = 0

    while success_count < success_needed:
        actions = np.zeros(env.action_space.sample().shape)
        action_dict = {"expert_acts": True,
                       "action": actions}
        next_obs, rew, done, truncated, info = env.step(action_dict)
        returns += rew
        if "intervene_action" in info:
            actions = info["intervene_action"]
        if np.all(actions == 0):
            print("OOPS")
            continue
        transition = copy.deepcopy(
            dict(
                observations=obs,
                actions=actions,
                next_observations=next_obs,
                rewards=rew,
                masks=1.0 - done,
                dones=done,
                infos=info,
                reset_pose=last_reset_pose,
            )
        )
        trajectory.append(transition)

        pbar.set_description(f"Return: {returns}")

        obs = next_obs
        if done:
            if info["succeed"] or True: #TODO
                print("LENGTH IS ", len(trajectory))
                for transition in trajectory:
                    transitions.append(copy.deepcopy(transition))
                success_count += 1
                pbar.update(1)
            trajectory = []
            returns = 0
            obs, info = env.reset()
            last_reset_pose = env.last_reset_pose
            print("DONE")
            time.sleep(3)
            print("CONTINUE")

    if not os.path.exists("./demo_data"):
        os.makedirs("./demo_data")
    uuid = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    file_name = f"./demo_data/{FLAGS.exp_name}_{success_needed}_demos_{uuid}.pkl"
    with open(file_name, "wb") as f:
        pkl.dump(transitions, f)
        print(f"saved {success_needed} demos to {file_name}")


if __name__ == "__main__":
    app.run(main)