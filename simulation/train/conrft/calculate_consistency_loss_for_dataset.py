import pickle as pkl

#from serl_launcher.agents.continuous.conrft_single_octo_cp import ConrftCPOctoAgentSingleArm
from train.conrft.conrft import ConrftCPOctoAgentSingleArm, ConrftCPOctoAgentSingleArmDAgger
from train.conrft.conrft_pixel_agent import make_conrft_octo_cp_pixel_agent_single_arm
from octo.model.octo_model import OctoModel

from train.mappings import CONFIG_MAPPING
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics
import jax
from flax.training import checkpoints
import os
import time

import jax.numpy as jnp

from absl import app, flags
FLAGS = flags.FLAGS
flags.DEFINE_integer("critic_ensemble_size", 2, "")
flags.DEFINE_integer("critic_subsample_size", None, "")
flags.DEFINE_string("checkpoint_path", "", "")
flags.DEFINE_integer("train_seed", 42, "")
flags.DEFINE_boolean("include_q_values", False, "")
flags.DEFINE_integer("num_trajectories", 20, "")
flags.DEFINE_string("exp_name", "insert", "") #insert or stack

#config = CONFIG_MAPPING["insert"]()
config = CONFIG_MAPPING["stack"]()

# demo_path_arr = ["/home/karyna/active-rl-for-assembly/demos/insert_20_demos_2025-11-10_16-44-18_wrist_and_side.pkl",
#                     "/home/karyna/active-rl-for-assembly/demos/insert_10_demos_2025-12-15_17-49-25_wrist_and_side.pkl"]

from scipy.interpolate import interp1d
import numpy as np

devices = jax.local_devices()
print(devices)

class CDF:
    def __init__(self, data):
        self.data = data
        self.sorted_data = np.sort(self.data)
        self.cdf = np.arange(1, len(self.sorted_data) + 1) / len(self.sorted_data)
        self.cdf_func = self.create_cdf_function(self.sorted_data, self.cdf)
        self.max_value = max(self.data)

    def create_cdf_function(self, data, cdf):
        return interp1d(
            data, cdf, kind="nearest", fill_value=(0, 1), bounds_error=False
        )

    def __call__(self, value):
        return self.cdf_func(value)

    def get_quantile(self, q):
        """
        Get the quantile value for a given probability q using the sorted data.

        :param q: A float between 0 and 1 representing the desired quantile.
        :return: The value from the original data corresponding to the given quantile.
        """
        if not 0 <= q <= 1:
            raise ValueError("Quantile must be between 0 and 1.")

        index = int(len(self.sorted_data) * q)
        return self.sorted_data[index]


def main(_):
    print("TRAIN SEED IS", FLAGS.train_seed)

    rng = jax.random.PRNGKey(FLAGS.train_seed)

    env = config.get_environment(
        fake_env=True,
        save_video=False,
        classifier=True,
        render_mode="rgb_array",
        env_seed=0,
        init_rg_heuristic=False,
        with_gripper_close_env=False,
        obs_horizon=2,
        reward_pos=10,
        reward_neg=-0.05
    )
    env = RecordEpisodeStatistics(env)

    octo_model = OctoModel.load_pretrained(config.octo_path)
    tasks = octo_model.create_tasks(texts=[config.task_desc])
    
    print("critic_ensemble_size", FLAGS.critic_ensemble_size)
    print("critic_subsample_size", FLAGS.critic_subsample_size)

    if config.setup_mode == 'single-arm-fixed-gripper':
        agent: ConrftCPOctoAgentSingleArmDAgger = make_conrft_octo_cp_pixel_agent_single_arm(
            seed=FLAGS.train_seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            sample_tasks=tasks,
            octo_model=octo_model,
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
            fix_gripper=True,
            q_weight=None,
            bc_weight=None,
            critic_ensemble_size=FLAGS.critic_ensemble_size,
            critic_subsample_size=FLAGS.critic_subsample_size,
            cql_alpha=None,
            dagger=True
        )
    elif config.setup_mode == 'single-arm-learned-gripper':
        agent: ConrftCPOctoAgentSingleArmDAgger = make_conrft_octo_cp_pixel_agent_single_arm(
            seed=FLAGS.train_seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            sample_tasks=tasks,
            octo_model=octo_model,
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
            fix_gripper=False,
            q_weight=None,
            bc_weight=None,
            critic_ensemble_size=FLAGS.critic_ensemble_size,
            critic_subsample_size=FLAGS.critic_subsample_size,
            cql_alpha=None,
            dagger=True
        )

    if FLAGS.exp_name == "insert":
        if FLAGS.num_trajectories == 20:
            demo_path_arr = ["/home/karyna/active-rl-for-assembly/demos/insert_20_demos_2025-11-10_16-44-18_wrist_and_side.pkl"]
        elif FLAGS.num_trajectories == 30:
            demo_path_arr = ["/home/karyna/active-rl-for-assembly/demos/insert_20_demos_2025-11-10_16-44-18_wrist_and_side.pkl",
                "/home/karyna/active-rl-for-assembly/demos/insert_10_demos_2025-12-15_17-49-25_wrist_and_side.pkl"]
        elif FLAGS.num_trajectories == 10:
            demo_path_arr = ["/home/karyna/active-rl-for-assembly/demos/insert_10_demos_2025-12-15_17-49-25_wrist_and_side.pkl"]
    else:
        demo_path_arr = ["/home/karyna/active-rl-for-assembly/demos/stack_20_demos_2026-02-18_19-59-38.pkl"]
        print("DEMO_PATH_ARR:", demo_path_arr)

    transitions = []
    for demo_path in demo_path_arr:
        with open(demo_path, "rb") as f:
            transitions.extend(pkl.load(f))
    
    print("Total number of transitions loaded:", len(transitions))

    for transition in transitions:
        if 'infos' in transition and 'grasp_penalty' in transition['infos']:
            transition['grasp_penalty'] = transition['infos']['grasp_penalty']

    for transition in transitions:
        observations = transition['observations']
        observations["state"] = jnp.expand_dims(observations["state"], 0)
        observations["wrist_1"] = jnp.expand_dims(observations["wrist_1"], 0)
        observations["side_policy_256"] = jnp.expand_dims(observations["side_policy_256"], 0)

        if config.setup_mode == 'single-arm-fixed-gripper':
            transition["actions"] = transition["actions"][..., :-1]
        transition["actions"] = jnp.expand_dims(transition["actions"], 0)

        transition["observations"] = jax.device_put(transition["observations"])
        transition["embeddings"] = jax.device_put(transition["embeddings"])
        transition["actions"] = jax.device_put(transition["actions"])

    tasks = jax.device_put(tasks)

    # for i in [14000]:
    for i in [30000]:
        dict_to_save = dict()
        dict_to_save["checkpoint"] = i
        dict_to_save["critic_ensemble_size"] = FLAGS.critic_ensemble_size
        dict_to_save["critic_subsample_size"] = FLAGS.critic_subsample_size
        dict_to_save["checkpoint_path"] = FLAGS.checkpoint_path
        dict_to_save["demo_path"] = demo_path_arr
        dict_to_save["num_iters"] = 16
        print("CHECKPOINT:", i)
        ckpt = checkpoints.restore_checkpoint(
                    os.path.abspath(FLAGS.checkpoint_path),
                    agent.state,
                    step=i
                )
        agent = agent.replace(state=ckpt)
        weighted_avg_consistency_loss_arr = []
        avg_consistency_loss_arr = []
        if FLAGS.include_q_values:
            q_values_arr = []
        #num_iters = 16
        for n in range(dict_to_save["num_iters"]):
            print("ITERATION", n)
            for transition in transitions:
                rng, dagger_rng = jax.random.split(rng)
                weighted_avg_consistency_loss, avg_consistency_loss = (
                    agent.get_avg_consistency_loss(tasks,
                                                   transition['observations'],
                                                   transition['embeddings'],
                                                   transition['actions'], 
                                                   dagger_rng))

                weighted_avg_consistency_loss_arr.append(jax.device_get(weighted_avg_consistency_loss))
                avg_consistency_loss_arr.append(jax.device_get(avg_consistency_loss))

                if FLAGS.include_q_values:
                    # critics disagreement dagger
                    q_values = agent.eval_critics_disagreement(transition['observations'], 
                                                                transition['embeddings'], 
                                                                transition['actions'], 
                                                                dagger_rng)
                    q_values_arr.append(jax.device_get(q_values))

                #print(avg_consistency_loss)
                #print("TYPE 1:", type(avg_consistency_loss))
                #print("TYPE 2:", type(jax.device_get(avg_consistency_loss)), jax.device_get(avg_consistency_loss).dtype)
                #print("TYPE 3:", type(float(jax.device_get(avg_consistency_loss))), type(jax.device_get(avg_consistency_loss).item()))
                #print()
                #weighted_avg_consistency_loss_arr.append(float(jax.device_get(weighted_avg_consistency_loss)))
                #avg_consistency_loss_arr.append(float(jax.device_get(avg_consistency_loss)))
                #print(avg_consistency_loss_arr[-1])
                #print(np.array(avg_consistency_loss_arr[-1]))
                #print()
                #weighted_avg_consistency_loss_arr.append(jax.device_get(weighted_avg_consistency_loss))
                #avg_consistency_loss_arr.append(jax.device_get(avg_consistency_loss))

        dict_to_save["weighted_avg_consistency_loss_arr"] = weighted_avg_consistency_loss_arr
        dict_to_save["avg_consistency_loss_arr"] = avg_consistency_loss_arr
        if FLAGS.include_q_values:
            dict_to_save["q_values_arr"] = q_values_arr

        with open(f"./consistency_losses_for_dataset/{FLAGS.checkpoint_path.split('/')[-1]}_checkpoint_{i}_evaluated_on_{FLAGS.num_trajectories}_demos.pkl", "wb") as f:
            pkl.dump(dict_to_save, f)

        for alpha in [0.99]:
            print("LENGTHS ARE", len(weighted_avg_consistency_loss_arr), len(avg_consistency_loss_arr))
            print("ALPHA =", alpha)
            start = time.time()
            weighted_avg_consistency_loss_cdf = CDF(weighted_avg_consistency_loss_arr)
            weighted_avg_consistency_loss_threshold = weighted_avg_consistency_loss_cdf.get_quantile(alpha)
            #print("WACL time is", time.time() - start)
            #print("weighted_avg_consistency_loss_cdf is", weighted_avg_consistency_loss_cdf)
            print("weighted_avg_consistency_loss_threshold is", weighted_avg_consistency_loss_threshold)

            start = time.time()
            avg_consistency_loss_cdf = CDF(avg_consistency_loss_arr)
            avg_consistency_loss_threshold = avg_consistency_loss_cdf.get_quantile(alpha)
            #print("ACL time is", time.time() - start)
            #print("avg_consistency_loss_cdf is", avg_consistency_loss_cdf)
            print("avg_consistency_loss_threshold is", avg_consistency_loss_threshold)
            print()
            print()

if __name__ == "__main__":
    app.run(main)
