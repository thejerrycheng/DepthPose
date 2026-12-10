#!/usr/bin/env python3

import glob
import time
import jax
import jax.numpy as jnp
import numpy as np
import tqdm
from absl import app, flags
from flax.training import checkpoints
from flax.core import frozen_dict
import os
import copy
import pickle as pkl
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics
from natsort import natsorted

from serl_launcher.agents.continuous.conrft_single_octo_cp import ConrftCPOctoAgentSingleArm
from serl_launcher.utils.timer_utils import Timer
from serl_launcher.utils.train_utils import concat_batches

from agentlace.trainer import TrainerServer, TrainerClient
from agentlace.data.data_store import QueuedDataStore

from external.conrft.examples.data_util import add_mc_returns_to_trajectory, add_next_embeddings_to_trajectory

from serl_launcher.utils.launcher import (
    # make_conrft_octo_cp_pixel_agent_single_arm,
    make_trainer_config,
    make_wandb_logger,
)
from train.conrft.conrft_pixel_agent import make_conrft_octo_cp_pixel_agent_single_arm
from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore

from train.mappings import CONFIG_MAPPING
from train.configs.utils import save_configs

from octo.model.octo_model import OctoModel

from train.robot_gated_heurisitcs.heuristics import RandomRobotGatedHeuristic, HumanGatedHeuristicFinishAfterStart

import threading
lock = threading.Lock()

FLAGS = flags.FLAGS
#TODO: FLAGS
#ADD: pretrain
#REMOVE: gamma
#lock: maybe remove it? if we will see episode step in any case
# make publish network as it was?

#TODO: CHECK
# if action_embeddings are ever not Nones;
# it seems that action_embeddings are more observation
# embeddings (the output of octo encoder); it may be calculated
# on the place if it is None, or used from a previous calculation
# are usually calculated when the action is sampled by the actor
# (TODO: check for data collection)

#changes compared to cql:
# alpha is fixed and relatively small,
# importance sampling is not used,
# cta_ratio is 2 (as when online),
# optimized params are not kept, only params and target params,
# add_mc_returns_to_trajectory is slightly different,
# no temperature is needed as it is not a regular SAC
# no grasp critic is used, the gripper action is added as a 7-th element of the array;
# two observations are used instead of one (prev and curr) to get their embeddings
# but then only one embedding (curr) is used as an input to a consistency model

flags.DEFINE_string(
    "exp_name", None, "Name of experiment corresponding to folder.")
# flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_boolean("learner", False, "Whether this is a learner.")
flags.DEFINE_boolean("actor", False, "Whether this is an actor.")
flags.DEFINE_string("ip", "localhost", "IP address of the learner.")
flags.DEFINE_multi_string("demo_path", None, "Path to the demo data.")
flags.DEFINE_string("checkpoint_path", None, "Path to save checkpoints.")
# flags.DEFINE_integer("eval_checkpoint_step", 0,
#                      "Step to evaluate the checkpoint.")
# flags.DEFINE_integer("eval_n_trajs", 20, "Number of trajectories to evaluate.")

# flags.DEFINE_float("gamma", 0.95, "return discount")
# flags.DEFINE_float("reward_neg", 0.0, "reward_neg for sparse reward envs")
flags.DEFINE_float("reward_scale", 1.0, "reward_scale ")
flags.DEFINE_float("reward_bias", 0.0, "reward_bias")
flags.DEFINE_float("q_weight", 0.1, "q_weight ")
flags.DEFINE_float("bc_weight", 1.0, "bc_weight")

flags.DEFINE_integer("pretrain_steps", 2000, "Number of pretrain steps.")

flags.DEFINE_boolean(
    "debug", False, "Debug mode."
)  # debug mode will disable wandb logging

#NEW
# now it is only set in make_sac_pixel_agent, make_cql_pixel_agent
flags.DEFINE_integer("critic_ensemble_size", 2, "")
flags.DEFINE_integer("critic_subsample_size", None, "")
flags.DEFINE_float("policy_lr", 3e-4, "")
flags.DEFINE_float("temperature_lr", 3e-4, "")
#

# flags.DEFINE_string("model_type", "sac", "can be sac or cql")
flags.DEFINE_string("render_mode", "human", "If we want to render the environment.")
flags.DEFINE_boolean("verbose", False, "If we want to print robot/expert switches.")
# flags.DEFINE_boolean("reinit_temperature", False, "If we want to reinit temperature.")

flags.DEFINE_integer("port_number", 5588, "")
flags.DEFINE_integer("broadcast_port", 5589, "")

#this is for cql model only
# flags.DEFINE_boolean("cql_autotune_alpha", False, "")
# flags.DEFINE_float("cql_target_action_gap", None, "")
flags.DEFINE_float("cql_alpha", None, "")
# flags.DEFINE_boolean("cql_importance_sample", False, "")
#

flags.DEFINE_integer("train_seed", 42, "")
flags.DEFINE_integer("env_seed", 42, "Random seed.")
flags.DEFINE_integer("intervention_seed", 42, "")
flags.DEFINE_boolean("keep_demo_data", False, "")
flags.DEFINE_integer("training_starts", 100, "")
flags.DEFINE_integer("expert_seed", 42, "")
flags.DEFINE_boolean("expert_argmax", False, "")

flags.DEFINE_boolean("robot_gated_interventions_when_warmup", False, "")
flags.DEFINE_boolean("robot_gated_interventions", False, "")

flags.DEFINE_integer("cta_ratio", 2, "")
flags.DEFINE_integer("max_steps_actor", 30001, "")
flags.DEFINE_integer("max_steps_learner", 150000, "")

flags.DEFINE_boolean("save_video", False, "")
flags.DEFINE_string("video_path", "./videos", "")

flags.DEFINE_integer("obs_horizon", 1, "")
flags.DEFINE_float("reward_pos", None, "")
flags.DEFINE_float("reward_neg", None, "")

flags.DEFINE_boolean("log_dagger", False, "")

devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)


def print_green(x):
    return print("\033[92m {}\033[00m".format(x))


##############################################################################


def actor(tasks, agent, data_store, intvn_data_store, env, sampling_rng,
          rg_heuristic, expert, expert_sampling_rng):
    """
    This is the actor loop, which runs when "--actor" is set to True.
    """
    # if FLAGS.eval_checkpoint_step:
    #     success_counter = 0
    #     time_list = []
    #     episode_length_list = []
    #
    #     ckpt = checkpoints.restore_checkpoint(
    #         FLAGS.checkpoint_path,
    #         agent.state,
    #         step=FLAGS.eval_checkpoint_step,
    #     )
    #     agent = agent.replace(state=ckpt)
    #
    #     for episode in range(FLAGS.eval_n_trajs):
    #         obs, _ = env.reset()
    #         done = False
    #         start_time = time.time()
    #         while not done:
    #             sampling_rng, key = jax.random.split(sampling_rng)
    #             actions, _ = agent.sample_actions(
    #                 observations=jax.device_put(obs),
    #                 tasks=jax.device_put(tasks),
    #                 argmax=False,
    #                 seed=key
    #             )
    #             actions = np.asarray(jax.device_get(actions))
    #
    #             next_obs, reward, done, truncated, info = env.step(actions)
    #             obs = next_obs
    #
    #             if done:
    #                 if reward > 0:
    #                     dt = time.time() - start_time
    #                     time_list.append(dt)
    #                     episode_length_list.append(info["episode"]["l"])
    #                     print(dt)
    #                     print(info["episode"]["l"])
    #
    #                 success_counter += 1 if reward > 0 else 0
    #                 print(reward)
    #                 print(f"{success_counter}/{episode + 1}")
    #
    #     print(f"success rate: {success_counter / FLAGS.eval_n_trajs}")
    #     print(f"average episode length: {np.mean(episode_length_list)}")
    #     print(f"average time: {np.mean(time_list)}")
    #     return  # after done eval, return and exit

    checkpoint_step = 0

    start_step = (
        int(os.path.basename(natsorted(glob.glob(os.path.join(
            FLAGS.checkpoint_path, "buffer/*.pkl")))[-1])[12:-4]) + 1
        if FLAGS.checkpoint_path and os.path.exists(os.path.join(FLAGS.checkpoint_path, "buffer"))
        else 0
    )

    datastore_dict = {
        f"actor_env_{FLAGS.port_number}": data_store,
        f"actor_env_intvn_{FLAGS.port_number}": intvn_data_store,
    }

    client = TrainerClient(
        f"actor_env_{FLAGS.port_number}",
        FLAGS.ip,
        make_trainer_config(port_number=FLAGS.port_number, broadcast_port=FLAGS.broadcast_port),
        data_stores=datastore_dict,
        wait_for_server=True,
        timeout_ms=3000,
    )

    # Function to update the agent with new params
    def update_params(params):
        nonlocal agent, checkpoint_step
        with lock:
            checkpoint_step = params["checkpoint_step"]
            params = params["params"]
            agent = agent.replace(state=agent.state.replace(params=params))

    client.recv_network_callback(update_params)

    transitions = []
    demo_transitions = []

    obs, _ = env.reset()
    # done = False

    # training loop
    timer = Timer()
    running_return = 0.0
    already_intervened = False
    intervention_count = 0
    intervention_steps = 0
    trajectory = []

    if FLAGS.log_dagger:
        dagger_stats = dict()
        episode_idx = 0

        dagger_stats[episode_idx] = {"successful": False,
                                    "episode_len": 0,
                                    "weighted_avg_consistency_loss": [],
                                    "avg_consistency_loss": [],
                                    "q_values": [],
                                    "weighted_avg_consistency_loss_expert": [],
                                    "avg_consistency_loss_expert": [],
                                    "q_values_expert": []}

    pbar = tqdm.tqdm(range(start_step, FLAGS.max_steps_actor), dynamic_ncols=True)
    prev_step = -1
    for step in pbar:
        timer.tick("total")

        with timer.context("sample_actions"):
            if step < config.random_steps:
                actions = env.action_space.sample()
            else:
                sampling_rng, key = jax.random.split(sampling_rng)
                if FLAGS.log_dagger:
                    actions, action_embeddings, dagger_dict = agent.sample_actions(
                        observations=jax.device_put(obs),
                        tasks=jax.device_put(tasks),
                        seed=key,
                        argmax=False,
                    )
                    weighted_avg_consistency_loss = jax.device_get(dagger_dict["weighted_avg_consistency_loss"])
                    avg_consistency_loss = jax.device_get(dagger_dict["avg_consistency_loss"])
                    q_values = jax.device_get(dagger_dict["q_values"])

                    dagger_stats[episode_idx]["weighted_avg_consistency_loss"].append(weighted_avg_consistency_loss)
                    dagger_stats[episode_idx]["avg_consistency_loss"].append(avg_consistency_loss)
                    dagger_stats[episode_idx]["q_values"].append(q_values)

                    dagger_rng = dagger_dict["dagger_rng"]

                else:
                    actions, action_embeddings = agent.sample_actions(
                        observations=jax.device_put(obs),
                        tasks=jax.device_put(tasks),
                        seed=key,
                        argmax=False,
                    )
                actions = np.asarray(jax.device_get(actions))

        # Step environment
        with timer.context("step_env"):
            if rg_heuristic is not None:
                # print("RG HEURISTIC IS NOT NONE")
                if (step <= FLAGS.training_starts and FLAGS.robot_gated_interventions_when_warmup) or (step > FLAGS.training_starts and FLAGS.robot_gated_interventions):
                    # print("HEURISTIC IS USED")
                    prev_state = rg_heuristic.expert_acts
                    rg_heuristic.evaluate_state()
                    if rg_heuristic.expert_acts:
                        if prev_state != rg_heuristic.expert_acts and FLAGS.verbose:
                            print("EXPERT")
                        if expert is not None:
                            expert_sampling_rng, expert_key = jax.random.split(expert_sampling_rng)
                            actions = expert.sample_actions( #TODO: here the expert may be different (with tasks argument)
                                observations=jax.device_put(obs),
                                argmax=FLAGS.expert_argmax,
                                seed=expert_key
                            )
                            actions = np.asarray(jax.device_get(actions))
                    else:
                        if prev_state != rg_heuristic.expert_acts and FLAGS.verbose:
                            print("ROBOT")
                    action_dict = {"action": actions,
                                   "expert_acts": rg_heuristic.expert_acts}
                else:
                    # print("HEURISTIC IS NOT USED")
                    action_dict = {"action": actions,
                                   "expert_acts": False}
                next_obs, reward, done, truncated, info = env.step(action_dict)
            else:
                # print("RG HEURISTIC IS NONE")
                next_obs, reward, done, truncated, info = env.step(actions)

            # next_obs, reward, done, truncated, info = env.step(actions)
            if "left" in info:
                info.pop("left")
            if "right" in info:
                info.pop("right")

            # override the action with the intervention action
            if "intervene_action" in info:
                actions = info.pop("intervene_action")
                intervention_steps += 1
                if not already_intervened:
                    intervention_count += 1
                already_intervened = True

                # this is for metrics logging for human intervention data 
                if FLAGS.log_dagger:
                    # for human action, we don't need any sampling
                    # just calculate metrics
                    # we can reuse action_embeddings calculated before
                    # because it is processing of observations, not actions
                    observations = jax.device_put(obs) #this is called twice but may be okay just for initial tests
                    obs_keys = ["state", "wrist_1", "side_policy_256"]
                    for k in obs_keys:
                        observations[k] = jnp.expand_dims(observations[k], 0)

                    expert_actions = jnp.expand_dims(jax.device_put(actions[:-1]), 0)
                    # consistency loss dagger
                    weighted_avg_consistency_loss_expert, avg_consistency_loss_expert = agent.get_avg_consistency_loss(jax.device_put(tasks), observations,
                                                                action_embeddings, expert_actions, dagger_rng)
                    # critics disagreement dagger
                    q_values_expert = agent.eval_critics_disagreement(observations, action_embeddings, expert_actions, dagger_rng)

                    weighted_avg_consistency_loss_expert = jax.device_get(weighted_avg_consistency_loss_expert)
                    avg_consistency_loss_expert = jax.device_get(avg_consistency_loss_expert)
                    q_values_expert = jax.device_get(q_values_expert)

                    dagger_stats[episode_idx]["weighted_avg_consistency_loss_expert"].append(weighted_avg_consistency_loss_expert)
                    dagger_stats[episode_idx]["avg_consistency_loss_expert"].append(avg_consistency_loss_expert)
                    dagger_stats[episode_idx]["q_values_expert"].append(q_values_expert)

                    # this is because first human intervention happened already
                    #TODO: need to check if it works correctly
                    if isinstance(rg_heuristic, HumanGatedHeuristicFinishAfterStart):
                        rg_heuristic.start_human_intervention()

            else:
                already_intervened = False
                if FLAGS.log_dagger:
                    dagger_stats[episode_idx]["weighted_avg_consistency_loss_expert"].append(None)
                    dagger_stats[episode_idx]["avg_consistency_loss_expert"].append(None)
                    dagger_stats[episode_idx]["q_values_expert"].append(None)


            running_return += reward
            # this is because conrft expects 7-dimensional actions in training data
            # if actions.shape[0] == 6:
            #     actions = np.append(actions, 0)
            transition = dict(
                observations=obs,
                actions=actions,
                next_observations=next_obs,
                rewards=reward,
                masks=1.0 - done,
                dones=done,
                intervened=already_intervened,
                embeddings=action_embeddings,
            )
            if 'grasp_penalty' in info:
                transition['grasp_penalty'] = info['grasp_penalty']

            trajectory.append(transition)

            obs = next_obs
            if done or truncated:
                if FLAGS.verbose:
                    if reward > 0:
                        print("SUCCESS", step - prev_step)
                    else:
                        print("FAILURE", step - prev_step)
                    prev_step = step
                
                if FLAGS.log_dagger:
                    dagger_stats[episode_idx]["successful"] = info['succeed']
                    dagger_stats[episode_idx]["episode_len"] = info["episode"]["l"]

                    episode_idx += 1
                    dagger_stats[episode_idx] = {"successful": False,
                                                "episode_len": 0,
                                                "weighted_avg_consistency_loss": [],
                                                "avg_consistency_loss": [],
                                                "q_values": [],
                                                "weighted_avg_consistency_loss_expert": [],
                                                "avg_consistency_loss_expert": [],
                                                "q_values_expert": []}


                # trajectory = add_mc_returns_to_trajectory(trajectory, FLAGS.gamma,
                #                                           FLAGS.reward_scale, FLAGS.reward_bias, FLAGS.reward_neg, is_sparse_reward=False
                #                                           )
                trajectory = add_mc_returns_to_trajectory(trajectory, config.discount,
                                                          FLAGS.reward_scale, FLAGS.reward_bias,
                                                          env.config.reward_neg, is_sparse_reward=False
                                                          )
                trajectory = add_next_embeddings_to_trajectory(trajectory)
                for transition in trajectory:
                    data_store.insert(transition)
                    transitions.append(copy.deepcopy(transition))
                    if transition['intervened']:
                        intvn_data_store.insert(transition)
                        demo_transitions.append(copy.deepcopy(transition))

                info["episode"]["intervention_count"] = intervention_count
                info["episode"]["intervention_steps"] = intervention_steps
                info["episode"]["succeed"] = int(info['succeed'])
                info["episode"]["total_steps"] = step
                # send stats to the learner to log
                stats = {"environment": info}
                client.request("send-stats", stats)
                pbar.set_description(f"last return: {running_return}")
                running_return = 0.0
                intervention_count = 0
                intervention_steps = 0
                already_intervened = False
                client.update()
                trajectory = []
                obs, _ = env.reset()
                if rg_heuristic is not None:
                    rg_heuristic.reset()
                    if FLAGS.verbose:
                        if (step <= FLAGS.training_starts and FLAGS.robot_gated_interventions_when_warmup) or (
                                step > FLAGS.training_starts and FLAGS.robot_gated_interventions):
                            print("ROBOT")

        if step > 0 and config.buffer_period > 0 and step % config.buffer_period == 0:
            # dump to pickle file
            buffer_path = os.path.join(FLAGS.checkpoint_path, "buffer")
            demo_buffer_path = os.path.join(
                FLAGS.checkpoint_path, "demo_buffer")
            if not os.path.exists(buffer_path):
                os.makedirs(buffer_path)
            if not os.path.exists(demo_buffer_path):
                os.makedirs(demo_buffer_path)
            with open(os.path.join(buffer_path, f"transitions_{step}.pkl"), "wb") as f:
                pkl.dump(transitions, f)
                transitions = []
            with open(
                os.path.join(demo_buffer_path, f"transitions_{step}.pkl"), "wb"
            ) as f:
                pkl.dump(demo_transitions, f)
                demo_transitions = []

        #TODO: total steps
        # save checkpoints that correspond to specific number of RL transitions
        if (step > FLAGS.training_starts and config.synchronized_checkpoint_period > 0
                and step % config.synchronized_checkpoint_period == 0):

            synchronized_checkpoints_path = os.path.abspath(os.path.join(FLAGS.checkpoint_path,
                                                                         "synchronized_checkpoints/"))
            #TODO: make only params saving and with a pointer (no device put under the lock)
            with lock:
                ckpt_step = checkpoint_step
                state_to_save = jax.device_get(agent.state)
                # assert_snapshot_copied(agent.state, state_to_save, copied_numpy_leaves=True)

            # print(state_to_save.params["modules_temperature"])

            checkpoints.save_checkpoint(
                synchronized_checkpoints_path,
                state_to_save, step=ckpt_step, keep=200
            )

            correspondences_path = os.path.join(synchronized_checkpoints_path, "correspondences.txt")
            if not os.path.exists(correspondences_path):
                with open(correspondences_path, "w") as f:
                    f.write("RL step,Checkpoint step\n")

            with open(os.path.join(synchronized_checkpoints_path, "correspondences.txt"), "a") as f:
                f.write(f"{step},{ckpt_step}\n")

        timer.tock("total")

        if step % config.log_period == 0:
            stats = {"timer": timer.get_average_times()}
            client.request("send-stats", stats)
        
        if FLAGS.log_dagger and step % 1000 == 0:
            with open(os.path.join(FLAGS.video_path, "dagger_stats_finetuning.pkl"), "wb") as f:
                pkl.dump(dagger_stats, f)

    client.request("send-stats", {"stop_training": True})
    client.stop()


##############################################################################


def learner(rng, tasks, agent, replay_buffer, demo_buffer, wandb_logger=None, restored_checkpoint=False):
    """
    The learner loop, which runs when "--learner" is set to True.
    """
    start_step = (
        int(os.path.basename(checkpoints.latest_checkpoint(
            FLAGS.checkpoint_path))[11:]) + 1
        # if FLAGS.checkpoint_path and os.path.exists(FLAGS.checkpoint_path)
        if restored_checkpoint
        else 0
    )
    step = start_step
    stop_training = False
    online_start_step = start_step

    def stats_callback(type: str, payload: dict) -> dict:
        """Callback for when server receives stats request."""
        assert type == "send-stats", f"Invalid request type: {type}"
        if "stop_training" in payload:
            print("STOP TRAINING REQUEST RECEIVED")
            nonlocal stop_training
            stop_training = True
        if wandb_logger is not None:
            wandb_logger.log(payload, step=step)
        return {}  # not expecting a response

    # Create server
    server = TrainerServer(make_trainer_config(port_number=FLAGS.port_number,
                                               broadcast_port=FLAGS.broadcast_port),
                            request_callback=stats_callback)
    server.register_data_store(f"actor_env_{FLAGS.port_number}", replay_buffer)
    server.register_data_store(f"actor_env_intvn_{FLAGS.port_number}", demo_buffer)
    server.start(threaded=True)

    train_critic_networks_to_update = frozenset({"critic"})
    train_actor_networks_to_update = frozenset({"actor"})
    train_networks_to_update = frozenset({"critic", "actor"})

    def create_batch_tasks(data_dict, batch_size):
        batch_dict = {}
        for key, value in data_dict.items():
            if isinstance(value, dict):  # Handling nested dictionary (e.g., language_instruction)
                batch_dict[key] = {k: np.tile(
                    v, (batch_size, *([1] * (v.ndim - 1)))) for k, v in value.items()}
            else:
                # For non-dictionary values, repeat along batch dimension (axis=0)
                batch_dict[key] = np.tile(
                    value, (batch_size, *([1] * (value.ndim - 1))))  # Repeat along axis 0

        return batch_dict

    # Pretrain the model with the demo data
    if step < FLAGS.pretrain_steps:
        print_green("Pretraining the model with demo data")
        for step in tqdm.tqdm(range(start_step, FLAGS.pretrain_steps + 1), desc="pretraining"):
            for _ in range(FLAGS.cta_ratio - 1):
                batch = next(demo_buffer.get_iterator(
                    sample_args={"batch_size": config.batch_size,
                                 "pack_obs": True, }, #TODO: seems that it does not matter
                    device=sharding.replicate(),
                ))

                batch = {
                    **batch,
                    "tasks": create_batch_tasks(tasks, config.batch_size),
                }
                batch = frozen_dict.freeze(batch)
                agent, critics_info = agent.update_calql(
                    batch, networks_to_update=train_critic_networks_to_update,)

            batch = next(demo_buffer.get_iterator(
                sample_args={"batch_size": config.batch_size,
                             "pack_obs": True, },
                device=sharding.replicate(),
            ))

            batch = {
                **batch,
                "tasks": create_batch_tasks(tasks, config.batch_size),
            }
            batch = frozen_dict.freeze(batch)

            agent, update_info = agent.update_calql(
                batch, networks_to_update=train_networks_to_update,)

            if step % config.log_period == 0 and wandb_logger:
                wandb_logger.log(update_info, step=step)
            #TODO
            if (step > 0 and config.checkpoint_period and step % config.checkpoint_period == 0): #or (step > 0 and step <= 5000 and step % 500 == 0):
                checkpoints.save_checkpoint(
                    os.path.abspath(FLAGS.checkpoint_path), agent.state, step=step, keep=100)

        print_green("Pretraining done")
        return  # after pretraining, return and exit
    else:
        print_green(
            "Existing pretrained checkpoint model found. Skipping pretraining")

    agent = jax.block_until_ready(agent)
    # server.publish_network(agent.state.params)
    server.publish_network({"params": agent.state.params,
                            "checkpoint_step": None})

    # Loop to wait until replay_buffer is filled
    pbar = tqdm.tqdm(
        total=FLAGS.training_starts,
        initial=len(replay_buffer),
        desc="Filling up replay buffer",
        position=0,
        leave=True,
    )
    while len(replay_buffer) < FLAGS.training_starts:
        pbar.update(len(replay_buffer) - pbar.n)  # Update progress bar
        time.sleep(1)
    pbar.update(len(replay_buffer) - pbar.n)  # Update progress bar
    pbar.close()

    # send the initial network to the actor
    # server.publish_network(agent.state.params)
    server.publish_network({"params": agent.state.params,
                            "checkpoint_step": None})
    print_green("sent initial network to actor")

    # 50/50 sampling from RLPD, half from demo and half from online experience
    replay_iterator = replay_buffer.get_iterator(
        sample_args={"batch_size": config.batch_size // 2, "pack_obs": True, },
        device=sharding.replicate(),
    )
    demo_iterator = demo_buffer.get_iterator(
        sample_args={"batch_size": config.batch_size // 2, "pack_obs": True, },
        device=sharding.replicate(),
    )

    # wait till the replay buffer is filled with enough data
    timer = Timer()

    # Start online training after offline pretraining
    online_start_step = FLAGS.pretrain_steps + \
        1 if online_start_step < FLAGS.pretrain_steps else online_start_step
    for step in tqdm.tqdm(range(online_start_step, FLAGS.max_steps_learner), dynamic_ncols=True, desc="learner"):
        if stop_training:
            return
        # run n-1 critic updates and 1 critic + actor update.
        # This makes training on GPU faster by reducing the large batch transfer time from CPU to GPU
        for critic_step in range(FLAGS.cta_ratio - 1):
            with timer.context("sample_replay_buffer"):
                batch = next(replay_iterator)
                if not FLAGS.keep_demo_data:
                    if len(demo_buffer) > 100: #in case interventions were added
                        demo_batch = next(demo_iterator)
                        # print_green("USE DEMO DATA 1")
                    else:
                        demo_batch = next(replay_iterator)
                        # print_green("USE REPLAY DATA 1")
                else:
                    demo_batch = next(demo_iterator)
                batch = concat_batches(batch, demo_batch, axis=0)

                batch = {
                    **batch,
                    "tasks": create_batch_tasks(tasks, config.batch_size),
                }
            batch = frozen_dict.freeze(batch)

            with timer.context("train_critics"):
                agent, critics_info = agent.update_ql(
                    batch, networks_to_update=train_critic_networks_to_update,)

        with timer.context("train"):
            batch = next(replay_iterator)
            if not FLAGS.keep_demo_data:
                if len(demo_buffer) > 100:
                    demo_batch = next(demo_iterator)  # in case interventions were added
                    # print_green("USE DEMO DATA 2")
                else:
                    demo_batch = next(replay_iterator)
                    # print_green("USE REPLAY DATA 2")
            else:
                demo_batch = next(demo_iterator)
            batch = concat_batches(batch, demo_batch, axis=0)
            batch = {
                **batch,
                "tasks": create_batch_tasks(tasks, config.batch_size),
            }
            batch = frozen_dict.freeze(batch)
            agent, update_info = agent.update_ql(
                batch, networks_to_update=train_networks_to_update,)
        # publish the updated network
        if step > 0 and step % (config.steps_per_update) == 0:
            agent = jax.block_until_ready(agent)
            # server.publish_network(agent.state.params)
            server.publish_network({"params": agent.state.params,
                                    "checkpoint_step": step})

        if step % config.log_period == 0 and wandb_logger:
            wandb_logger.log(update_info, step=step)
            wandb_logger.log({"timer": timer.get_average_times()}, step=step)

        if (step > 0 and config.checkpoint_period and step % config.checkpoint_period == 0):
            checkpoints.save_checkpoint(
                os.path.abspath(FLAGS.checkpoint_path), agent.state, step=step, keep=100)


##############################################################################


def main(_):
    global config
    config = CONFIG_MAPPING[FLAGS.exp_name]()

    assert config.batch_size % num_devices == 0
    print("CHECKPOINT PATH ", FLAGS.checkpoint_path)
    print("BATCH SIZE IS ", config.batch_size)
    print("TRAIN SEED IS ", FLAGS.train_seed)
    # seed
    rng = jax.random.PRNGKey(FLAGS.train_seed)
    rng, sampling_rng = jax.random.split(rng)

    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    env = config.get_environment(
        fake_env=FLAGS.learner,
        save_video=FLAGS.save_video,
        video_path=FLAGS.video_path,
        classifier=True,
        render_mode=FLAGS.render_mode,
        # stack_obs_num=2, #added this to config
        env_seed=FLAGS.env_seed,
        init_rg_heuristic=(FLAGS.robot_gated_interventions or FLAGS.robot_gated_interventions_when_warmup),
        with_gripper_close_env=False,
        obs_horizon=FLAGS.obs_horizon,
        reward_pos=FLAGS.reward_pos,
        reward_neg=FLAGS.reward_neg
    )
    env = RecordEpisodeStatistics(env)

    # FLAGS.reward_neg = config.reward_neg

    rng, sampling_rng = jax.random.split(rng)

    octo_model = OctoModel.load_pretrained(config.octo_path)
    tasks = octo_model.create_tasks(texts=[config.task_desc])

    if config.setup_mode == 'single-arm-fixed-gripper':
        agent: ConrftCPOctoAgentSingleArm = make_conrft_octo_cp_pixel_agent_single_arm(
            seed=FLAGS.train_seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            sample_tasks=tasks,
            octo_model=octo_model,
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
            fix_gripper=True,
            q_weight=FLAGS.q_weight,
            bc_weight=FLAGS.bc_weight,
            critic_ensemble_size=FLAGS.critic_ensemble_size,
            critic_subsample_size=FLAGS.critic_subsample_size,
            cql_alpha=FLAGS.cql_alpha,
            dagger=FLAGS.log_dagger
        )
        include_grasp_penalty = False
        include_octo_embeddings = True
        include_mc_returns = True
    elif config.setup_mode == 'single-arm-learned-gripper':
        agent: ConrftCPOctoAgentSingleArm = make_conrft_octo_cp_pixel_agent_single_arm(
            seed=FLAGS.train_seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            sample_tasks=tasks,
            octo_model=octo_model,
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
            q_weight=FLAGS.q_weight,
            bc_weight=FLAGS.bc_weight,
            cql_alpha=FLAGS.cql_alpha,
            dagger=FLAGS.log_dagger
        )
        include_grasp_penalty = True
        include_octo_embeddings = True
        include_mc_returns = True
    else:
        raise NotImplementedError(f"Unknown setup mode: {config.setup_mode}")

    if FLAGS.actor:
        expert = None
        if FLAGS.robot_gated_interventions or FLAGS.robot_gated_interventions_when_warmup:
            print("ROBOT GATED INTERVENTIONS")
            if config.intervention_heuristic is RandomRobotGatedHeuristic:
                rg_heuristic = config.intervention_heuristic(config, FLAGS.intervention_seed)
            else:
                rg_heuristic = config.intervention_heuristic()
            if config.RL_expert:
                rng = jax.random.PRNGKey(FLAGS.expert_seed)
                expert_rng, expert_sampling_rng = jax.random.split(rng)
                print("EXPERT SEED IS ", FLAGS.expert_seed)
                #load expert
                raise ValueError("EXPERT IMPLEMENTATION WILL BE LATER")
                # expert: SACAgent = make_sac_pixel_agent( #TODO
                #     seed=FLAGS.expert_seed,
                #     sample_obs=env.observation_space.sample(),
                #     sample_action=env.action_space.sample(),
                #     image_keys=config.image_keys,
                #     encoder_type=config.encoder_type,
                #     discount=config.discount,
                #     critic_ensemble_size=config.expert_critic_ensemble_size,
                #     critic_subsample_size=config.expert_critic_subsample_size,
                # )
                # expert = jax.device_put(
                #     jax.tree_map(jnp.array, expert), sharding.replicate()
                # )
                #
                # ckpt = checkpoints.restore_checkpoint(
                #     os.path.abspath(config.RL_expert_checkpoint),
                #     expert.state,
                #     config.expert_eval_checkpoint_step
                # )
                # expert = expert.replace(state=ckpt)
                # ckpt_number = os.path.basename(
                #     checkpoints.latest_checkpoint(os.path.abspath(config.RL_expert_checkpoint))
                # )[11:]
                # print_green(f"Loaded checkpoint at step {ckpt_number} for the expert RL.")

        else:
            rg_heuristic = None

    # replicate agent across devices
    # need the jnp.array to avoid a bug where device_put doesn't recognize primitives
    agent = jax.device_put(jax.tree_map(
        jnp.array, agent), sharding.replicate())

    # if FLAGS.checkpoint_path is not None and os.path.exists(FLAGS.checkpoint_path):
    #     if not FLAGS.learner:
    #         input("Checkpoint path already exists. Press Enter to resume training.")
    restored_checkpoint = False
    if FLAGS.checkpoint_path is not None and os.path.exists(FLAGS.checkpoint_path):
        folders = [f for f in os.listdir(FLAGS.checkpoint_path) if os.path.isdir(os.path.join(FLAGS.checkpoint_path, f))]
        if len(folders) != 0:
            ckpt = checkpoints.restore_checkpoint(
                FLAGS.checkpoint_path, agent.state,)
            # agent = agent.replace(state=ckpt)

            # Update params only, ignore the optimizer states
            new_params = ckpt.params
            new_target_params = ckpt.target_params

            agent = agent.replace(state=agent.state.replace(
                params=new_params, target_params=new_target_params))

            ckpt_number = os.path.basename(
                checkpoints.latest_checkpoint(FLAGS.checkpoint_path))[11:]
            print_green(f"Loaded previous checkpoint at step {ckpt_number}.")
            restored_checkpoint = True

    def create_replay_buffer_and_wandb_logger():
        replay_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_grasp_penalty=include_grasp_penalty,
            include_octo_embeddings=include_octo_embeddings,
            include_mc_returns=include_mc_returns,
        )
        # set up wandb and logging

        wandb_logger = make_wandb_logger(
            project="conrft",
            description=FLAGS.exp_name,
            debug=FLAGS.debug,
        )

        return replay_buffer, wandb_logger

    if FLAGS.learner:
        sampling_rng = jax.device_put(
            sampling_rng, device=sharding.replicate())
        replay_buffer, wandb_logger = create_replay_buffer_and_wandb_logger()
        demo_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_grasp_penalty=include_grasp_penalty,
            include_octo_embeddings=include_octo_embeddings,
            include_mc_returns=include_mc_returns,
        )
        if FLAGS.keep_demo_data:
            assert FLAGS.demo_path is not None
            for path in FLAGS.demo_path:
                with open(path, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        if 'infos' in transition and 'grasp_penalty' in transition['infos']:
                            transition['grasp_penalty'] = transition['infos']['grasp_penalty']
                        demo_buffer.insert(transition)
        print_green(f"demo buffer size: {len(demo_buffer)}")
        print_green(f"online buffer size: {len(replay_buffer)}")

        if FLAGS.checkpoint_path is not None and os.path.exists(os.path.join(FLAGS.checkpoint_path, "buffer")):
            for file in glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl")):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        replay_buffer.insert(transition)
            print_green(
                f"Loaded previous buffer data. Replay buffer size: {len(replay_buffer)}")

        if FLAGS.checkpoint_path is not None and os.path.exists(
            os.path.join(FLAGS.checkpoint_path, "demo_buffer")
        ):
            for file in glob.glob(
                os.path.join(FLAGS.checkpoint_path, "demo_buffer/*.pkl")
            ):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        demo_buffer.insert(transition)
            print_green(
                f"Loaded previous demo buffer data. Demo buffer size: {len(demo_buffer)}")

        # learner loop
        step = (
            int(os.path.basename(checkpoints.latest_checkpoint(
                FLAGS.checkpoint_path))[11:]) + 1
            if restored_checkpoint
            else 0
        )
        if step < FLAGS.pretrain_steps:
            print_green("starting pretrain loop")
            process_name = "pretrain"
        else:
            print_green("starting learner loop")
            process_name = "learner"
        save_configs(process_name=process_name,
                     config=config,
                     flags=FLAGS,
                     config_mapping=CONFIG_MAPPING,
                     wandb_logger=wandb_logger)
        learner(sampling_rng,
                tasks,
                agent,
                replay_buffer,
                demo_buffer=demo_buffer,
                wandb_logger=wandb_logger,
                restored_checkpoint=restored_checkpoint,
                )

    elif FLAGS.actor:
        sampling_rng = jax.device_put(sampling_rng, sharding.replicate())
        if ((FLAGS.robot_gated_interventions or FLAGS.robot_gated_interventions_when_warmup)
                and config.RL_expert):
            expert_sampling_rng = jax.device_put(expert_sampling_rng, sharding.replicate())
        else:
            expert_sampling_rng = None
        data_store = QueuedDataStore(50000)  # the queue size on the actor
        intvn_data_store = QueuedDataStore(50000)

        # actor loop
        print_green("starting actor loop")
        save_configs(process_name="actor",
                     config=config,
                     flags=FLAGS,
                     config_mapping=CONFIG_MAPPING)
        actor(tasks,
              agent,
              data_store,
              intvn_data_store,
              env,
              sampling_rng,
              rg_heuristic,
              expert,
              expert_sampling_rng
              )

    else:
        raise NotImplementedError("Must be either a learner or an actor")


if __name__ == "__main__":
    app.run(main)
