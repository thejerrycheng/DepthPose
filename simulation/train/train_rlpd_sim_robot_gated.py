#!/usr/bin/env python3

import glob
import time
import jax
import jax.numpy as jnp
import numpy as np
import tqdm
from absl import app, flags
from flax.training import checkpoints
import os
import copy
import pickle as pkl

from flax.training.checkpoints import restore_checkpoint
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics
from natsort import natsorted

# from serl_launcher.agents.continuous.sac import SACAgent
from serl_launcher.agents.continuous.sac_hybrid_single import SACAgentHybridSingleArm
from serl_launcher.agents.continuous.sac_hybrid_dual import SACAgentHybridDualArm
from serl_launcher.utils.timer_utils import Timer
from serl_launcher.utils.train_utils import concat_batches

from agentlace.trainer import TrainerServer, TrainerClient
from agentlace.data.data_store import QueuedDataStore

from serl_launcher.utils.launcher import (
    # make_sac_pixel_agent,
    make_sac_pixel_agent_hybrid_single_arm,
    make_sac_pixel_agent_hybrid_dual_arm,
    make_trainer_config,
    make_wandb_logger,
)

from train.data.data_store import MemoryEfficientReplayBufferDataStore

from train.mappings import CONFIG_MAPPING
from train.configs.utils import save_configs

# for my own changes
from train.sac.sac import SACAgent
from train.sac.sac_pixel_agent import make_sac_pixel_agent
from train.sac.cql import CQLAgent
from train.sac.cql_pixel_agent import make_cql_pixel_agent

import threading
lock = threading.Lock()

FLAGS = flags.FLAGS

flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_boolean("learner", False, "Whether this is a learner.")
flags.DEFINE_boolean("actor", False, "Whether this is an actor.")
flags.DEFINE_boolean("pretrain", False, "Whether this is a pretrain.")
flags.DEFINE_string("ip", "localhost", "IP address of the learner.")
flags.DEFINE_multi_string("demo_path", None, "Path to the demo data.")
flags.DEFINE_string("checkpoint_path", None, "Path to save checkpoints.")
flags.DEFINE_boolean("save_video", False, "Save video.")

# now it is only set in make_sac_pixel_agent, make_cql_pixel_agent
flags.DEFINE_integer("critic_ensemble_size", 2, "")
flags.DEFINE_integer("critic_subsample_size", None, "")
flags.DEFINE_float("policy_lr", 3e-4, "")
flags.DEFINE_float("temperature_lr", 3e-4, "")
#

flags.DEFINE_string("model_type", "sac", "can be sac or cql")
flags.DEFINE_string("render_mode", "human", "If we want to render the environment.")
flags.DEFINE_boolean("verbose", False, "If we want to print robot/expert switches.")
# flags.DEFINE_boolean("reinit_temperature", False, "If we want to reinit temperature.")

flags.DEFINE_integer("port_number", 5588, "")
flags.DEFINE_integer("broadcast_port", 5589, "")

#this is for cql model only
flags.DEFINE_boolean("cql_autotune_alpha", False, "")
flags.DEFINE_float("cql_target_action_gap", None, "")
flags.DEFINE_float("cql_alpha", None, "")
flags.DEFINE_boolean("cql_importance_sample", False, "")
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

flags.DEFINE_integer("cta_ratio", 1, "")
flags.DEFINE_integer("max_steps_actor", 30001, "")
flags.DEFINE_integer("max_steps_learner", 150000, "")


flags.DEFINE_boolean("debug", False, "Debug mode.")  # debug mode will disable wandb logging
flags.DEFINE_boolean("with_gripper_close_env", True, "")
flags.DEFINE_boolean("adapt_to_new_data", True, "")

flags.DEFINE_string("video_path", "./videos", "")

flags.DEFINE_integer("obs_horizon", 1, "")
flags.DEFINE_float("reward_pos", None, "")
flags.DEFINE_float("reward_neg", None, "")

devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)

def print_green(x):
    return print("\033[92m {}\033[00m".format(x))


##############################################################################


from jax import tree_util as tu

def assert_snapshot_copied(orig, snap, copied_numpy_leaves=True):
    # 1) Same tree topology
    assert tu.tree_structure(orig) == tu.tree_structure(snap), "Structure mismatch"

    def check(o, s):
        # JAX array leaves must become host NumPy arrays
        if isinstance(o, jnp.ndarray):
            assert isinstance(s, np.ndarray), "JAX array not converted to NumPy"
            # different object by definition; device vs host
            print_green("CORRECT 1")
            return

        # NumPy leaves: either we copied them or passed through intentionally
        if isinstance(o, np.ndarray):
            assert isinstance(s, np.ndarray), "NumPy leaf changed type"
            if copied_numpy_leaves:
                # Must not share memory with original
                assert not np.shares_memory(o, s), "Snapshot shares memory with original NumPy leaf"
                print_green("CORRECT 2")
            return

        # Everything else (ints, tuples, FrozenDicts, dataclass nodes):
        # Nothing to enforce here; PyTreeNode static fields are allowed to pass through.
        return

    tu.tree_map(check, orig, snap)


def actor(agent, data_store, intvn_data_store, env, sampling_rng,
          rg_heuristic, expert, expert_sampling_rng):
    """
    This is the actor loop, which runs when "--actor" is set to True.
    """
    checkpoint_step = 0

    start_step = (
        int(os.path.basename(natsorted(glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl")))[-1])[12:-4]) + 1
        if FLAGS.checkpoint_path and os.path.exists(os.path.join(FLAGS.checkpoint_path, "buffer/"))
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

    # training loop
    timer = Timer()
    running_return = 0.0
    already_intervened = False
    intervention_count = 0
    intervention_steps = 0

    pbar = tqdm.tqdm(range(start_step, FLAGS.max_steps_actor), dynamic_ncols=True)
    prev_step = -1
    for step in pbar:
        timer.tick("total")

        with timer.context("sample_actions"):
            if step < config.random_steps:
                actions = env.action_space.sample()
            else: #TODO: here the uncertainty will be evaluated? maybe
                sampling_rng, key = jax.random.split(sampling_rng)
                actions = agent.sample_actions(
                    observations=jax.device_put(obs),
                    seed=key,
                    argmax=False,
                )
                actions = np.asarray(jax.device_get(actions))
                #TODO: get additional data needed for uncertainty evaluation from the agent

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
                            actions = expert.sample_actions(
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
            else:
                already_intervened = False

            running_return += reward
            transition = dict(
                observations=obs,
                actions=actions,
                next_observations=next_obs,
                rewards=reward,
                masks=1.0 - done,
                dones=done,
            )
            if 'grasp_penalty' in info:
                transition['grasp_penalty'] = info['grasp_penalty']
            data_store.insert(transition)
            transitions.append(copy.deepcopy(transition))
            if already_intervened:
                intvn_data_store.insert(transition)
                demo_transitions.append(copy.deepcopy(transition))

            obs = next_obs
            if done or truncated:
                if FLAGS.verbose:
                    if reward > 0:
                        print("SUCCESS", step - prev_step)
                    else:
                        print("FAILURE", step - prev_step)
                    prev_step = step
                info["episode"]["intervention_count"] = intervention_count
                info["episode"]["intervention_steps"] = intervention_steps
                info["episode"]["total_steps"] = step
                stats = {"environment": info}  # send stats to the learner to log
                client.request("send-stats", stats)
                pbar.set_description(f"last return: {running_return}")
                running_return = 0.0
                intervention_count = 0
                intervention_steps = 0
                already_intervened = False
                client.update()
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
            demo_buffer_path = os.path.join(FLAGS.checkpoint_path, "demo_buffer")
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

    client.request("send-stats", {"stop_training": True})
    client.stop()


##############################################################################


def learner(rng, agent, replay_buffer, demo_buffer, wandb_logger=None, restored_checkpoint=False):
    """
    The learner loop, which runs when "--learner" is set to True.
    """
    start_step = (
        int(os.path.basename(checkpoints.latest_checkpoint(os.path.abspath(FLAGS.checkpoint_path)))[11:])
        + 1
        # if FLAGS.checkpoint_path and os.path.exists(FLAGS.checkpoint_path)
        if restored_checkpoint
        else 0
    )

    step = start_step
    stop_training = False

    def stats_callback(type: str, payload: dict) -> dict:
        """Callback for when server receives stats request."""
        assert type == "send-stats", f"Invalid request type: {type}"
        if "stop_training" in payload:
            print("STOP TRAINING REQUEST RECEIVED")
            nonlocal stop_training
            stop_training = True
        elif wandb_logger is not None:
            wandb_logger.log(payload, step=step)
        return {}  # not expecting a response

    # Create server
    server = TrainerServer(make_trainer_config(port_number=FLAGS.port_number,
                                               broadcast_port=FLAGS.broadcast_port), request_callback=stats_callback)
    server.register_data_store(f"actor_env_{FLAGS.port_number}", replay_buffer)
    server.register_data_store(f"actor_env_intvn_{FLAGS.port_number}", demo_buffer)
    server.start(threaded=True)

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
        sample_args={
            "batch_size": config.batch_size // 2,
            "pack_obs_and_next_obs": True,
        },
        device=sharding.replicate(),
    )
    demo_iterator = demo_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size // 2,
            "pack_obs_and_next_obs": True,
        },
        device=sharding.replicate(),
    )

    # wait till the replay buffer is filled with enough data
    timer = Timer()

    if isinstance(agent, CQLAgent):
        train_critic_networks_to_update = set({"critic"})
        train_networks_to_update = set({"critic", "actor", "temperature"})
    elif isinstance(agent, SACAgent):
        train_critic_networks_to_update = frozenset({"critic"})
        train_networks_to_update = frozenset({"critic", "actor", "temperature"})
    else:
        train_critic_networks_to_update = frozenset({"critic", "grasp_critic"})
        train_networks_to_update = frozenset({"critic", "grasp_critic", "actor", "temperature"})

    for step in tqdm.tqdm(
            range(start_step, FLAGS.max_steps_learner), dynamic_ncols=True, desc="learner"
    ):
        if stop_training:
            return
        # run n-1 critic updates and 1 critic + actor update.
        # This makes training on GPU faster by reducing the large batch transfer time from CPU to GPU
        for critic_step in range(FLAGS.cta_ratio - 1):
            # print("UPDATE CRITIC ONLY")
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

            with timer.context("train_critics"):
                agent, critics_info = agent.update(
                    batch,
                    networks_to_update=train_critic_networks_to_update,
                )

        # print("UPDATE ACTOR AND CRITIC")
        with timer.context("train"):
            batch = next(replay_iterator)
            if not FLAGS.keep_demo_data:
                if len(demo_buffer) > 100:
                    demo_batch = next(demo_iterator) #in case interventions were added
                    # print_green("USE DEMO DATA 2")
                else:
                    demo_batch = next(replay_iterator)
                    # print_green("USE REPLAY DATA 2")
            else:
                demo_batch = next(demo_iterator)
            batch = concat_batches(batch, demo_batch, axis=0)
            agent, update_info = agent.update(
                batch,
                networks_to_update=train_networks_to_update,
            )
        # publish the updated network
        if step > 0 and step % (config.steps_per_update) == 0:
            agent = jax.block_until_ready(agent)
            server.publish_network({"params": agent.state.params,
                                    "checkpoint_step": step})

        if step % config.log_period == 0 and wandb_logger:
            wandb_logger.log(update_info, step=step)
            wandb_logger.log({"timer": timer.get_average_times()}, step=step)

        if (
                step > 0
                and config.checkpoint_period
                and step % config.checkpoint_period == 0
        ):
            checkpoints.save_checkpoint(
                os.path.abspath(FLAGS.checkpoint_path), agent.state, step=step, keep=200
            )


def pretrain(rng, agent, demo_buffer, wandb_logger=None, restored_checkpoint=False):
    """
    The pretrain loop, which runs when "--pretrain" is set to True.
    """
    start_step = (
        int(os.path.basename(checkpoints.latest_checkpoint(os.path.abspath(FLAGS.checkpoint_path)))[11:])
        + 1
        #if FLAGS.checkpoint_path and os.path.exists(FLAGS.checkpoint_path)
        if restored_checkpoint
        else 0
    )

    demo_iterator = demo_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size,
            "pack_obs_and_next_obs": True,
        },
        device=sharding.replicate(),
    )

    timer = Timer()

    if isinstance(agent, CQLAgent):
        train_critic_networks_to_update = set({"critic"})
        train_networks_to_update = set({"critic", "actor", "temperature"})
    elif isinstance(agent, SACAgent):
        train_critic_networks_to_update = frozenset({"critic"})
        train_networks_to_update = frozenset({"critic", "actor", "temperature"})
    else:
        train_critic_networks_to_update = frozenset({"critic", "grasp_critic"})
        train_networks_to_update = frozenset({"critic", "grasp_critic", "actor", "temperature"})

    for step in tqdm.tqdm(
            range(start_step, FLAGS.max_steps_learner), dynamic_ncols=True, desc="pretrain"
    ):
        # run n-1 critic updates and 1 critic + actor update.
        # This makes training on GPU faster by reducing the large batch transfer time from CPU to GPU
        for critic_step in range(FLAGS.cta_ratio - 1):
            # print("UPDATE CRITIC ONLY")
            with timer.context("sample_replay_buffer"):
                batch = next(demo_iterator)

            with timer.context("train_critics"):
                agent, critics_info = agent.update(
                    batch,
                    networks_to_update=train_critic_networks_to_update,
                )

        # print("UPDATE ACTOR AND CRITIC")
        with timer.context("train"):
            batch = next(demo_iterator)
            agent, update_info = agent.update(
                batch,
                networks_to_update=train_networks_to_update,
            )

        if step % config.log_period == 0 and wandb_logger:
            wandb_logger.log(update_info, step=step)
            wandb_logger.log({"timer": timer.get_average_times()}, step=step)

        if (
                step > 0
                and config.checkpoint_period
                and step % config.checkpoint_period == 0
        ) or (step > 0 and step <= 5000 and step % 500 == 0):
            checkpoints.save_checkpoint(
                os.path.abspath(FLAGS.checkpoint_path), agent.state, step=step, keep=200
            )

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
        env_seed=FLAGS.env_seed,
        init_rg_heuristic=(FLAGS.robot_gated_interventions or FLAGS.robot_gated_interventions_when_warmup),
        with_gripper_close_env=FLAGS.with_gripper_close_env,
        obs_horizon=FLAGS.obs_horizon,
        reward_pos=FLAGS.reward_pos,
        reward_neg=FLAGS.reward_neg
    )
    env = RecordEpisodeStatistics(env)

    if config.setup_mode == 'single-arm-fixed-gripper' or config.setup_mode == 'dual-arm-fixed-gripper':
        if FLAGS.model_type == "sac":
            print("THE AGENT IS SAC")
            agent: SACAgent = make_sac_pixel_agent(
                seed=FLAGS.train_seed,
                sample_obs=env.observation_space.sample(),
                sample_action=env.action_space.sample(),
                image_keys=config.image_keys,
                encoder_type=config.encoder_type,
                discount=config.discount,
                critic_ensemble_size=FLAGS.critic_ensemble_size,
                critic_subsample_size=FLAGS.critic_subsample_size,
                policy_lr=FLAGS.policy_lr,
                temperature_lr=FLAGS.temperature_lr
            )
            include_mc_returns = False
        elif FLAGS.model_type == "cql":
            print("THE AGENT IS CQL")
            agent: CQLAgent = make_cql_pixel_agent(
                seed=FLAGS.train_seed,
                sample_obs=env.observation_space.sample(),
                sample_action=env.action_space.sample(),
                image_keys=config.image_keys,
                encoder_type=config.encoder_type,
                discount=config.discount,
                critic_ensemble_size=FLAGS.critic_ensemble_size,
                critic_subsample_size=FLAGS.critic_subsample_size,
                cql_autotune_alpha=FLAGS.cql_autotune_alpha,
                cql_target_action_gap=FLAGS.cql_target_action_gap,
                cql_alpha=FLAGS.cql_alpha,
                cql_importance_sample=FLAGS.cql_importance_sample,
                policy_lr=FLAGS.policy_lr,
                temperature_lr=FLAGS.temperature_lr
            )
            include_mc_returns = True
        else:
            raise NotImplementedError(f"Unknown model type: {FLAGS.model_type}")
        include_grasp_penalty = False
    elif config.setup_mode == 'single-arm-learned-gripper':
        agent: SACAgentHybridSingleArm = make_sac_pixel_agent_hybrid_single_arm(
            seed=FLAGS.train_seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = True
        include_mc_returns = False
    elif config.setup_mode == 'dual-arm-learned-gripper':
        agent: SACAgentHybridDualArm = make_sac_pixel_agent_hybrid_dual_arm(
            seed=FLAGS.train_seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = True
        include_mc_returns = False
    else:
        raise NotImplementedError(f"Unknown setup mode: {config.setup_mode}")
    #print("CONFIGS CHECK", config.reward_pos, env.config.reward_pos, config.reward_neg, env.config.reward_neg)
    if FLAGS.actor:
        expert = None
        if FLAGS.robot_gated_interventions or FLAGS.robot_gated_interventions_when_warmup:
            print("ROBOT GATED INTERVENTIONS")
            rg_heuristic = config.intervention_heuristic(config, FLAGS.intervention_seed)
            if config.RL_expert:
                rng = jax.random.PRNGKey(FLAGS.expert_seed)
                expert_rng, expert_sampling_rng = jax.random.split(rng)
                print("EXPERT SEED IS ", FLAGS.expert_seed)
                #load expert
                expert: SACAgent = make_sac_pixel_agent(
                    seed=FLAGS.expert_seed,
                    sample_obs=env.observation_space.sample(),
                    sample_action=env.action_space.sample(),
                    image_keys=config.image_keys,
                    encoder_type=config.encoder_type,
                    discount=config.discount,
                    critic_ensemble_size=config.expert_critic_ensemble_size,
                    critic_subsample_size=config.expert_critic_subsample_size,
                )
                expert = jax.device_put(
                    jax.tree_map(jnp.array, expert), sharding.replicate()
                )

                ckpt = checkpoints.restore_checkpoint(
                    os.path.abspath(config.RL_expert_checkpoint),
                    expert.state,
                    config.expert_eval_checkpoint_step
                )
                expert = expert.replace(state=ckpt)
                ckpt_number = os.path.basename(
                    checkpoints.latest_checkpoint(os.path.abspath(config.RL_expert_checkpoint))
                )[11:]
                print_green(f"Loaded checkpoint at step {ckpt_number} for the expert RL.")

        else:
            rg_heuristic = None

    # replicate agent across devices
    # need the jnp.array to avoid a bug where device_put doesn't recognize primitives
    agent = jax.device_put(
        jax.tree_map(jnp.array, agent), sharding.replicate()
    )

    restored_checkpoint = False
    if FLAGS.checkpoint_path is not None and os.path.exists(FLAGS.checkpoint_path):
        folders = [f for f in os.listdir(FLAGS.checkpoint_path) if os.path.isdir(os.path.join(FLAGS.checkpoint_path, f))]
        if len(folders) != 0:
            # input("Checkpoint path already exists. Press Enter to resume training.")
            ckpt = checkpoints.restore_checkpoint(
                os.path.abspath(FLAGS.checkpoint_path),
                agent.state,
            )
            agent = agent.replace(state=ckpt)

            ckpt_number = os.path.basename(
                checkpoints.latest_checkpoint(os.path.abspath(FLAGS.checkpoint_path))
            )[11:]
            print_green(f"Loaded previous checkpoint at step {ckpt_number}.")
            restored_checkpoint = True


    def create_replay_buffer_and_wandb_logger():
        replay_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_grasp_penalty=include_grasp_penalty,
            include_mc_returns=include_mc_returns,
        )
        # set up wandb and logging
        wandb_logger = make_wandb_logger(
            project="hil-serl",
            description=FLAGS.exp_name,
            debug=FLAGS.debug,
        )
        return replay_buffer, wandb_logger

    def create_wandb_logger():
        return make_wandb_logger(
            project="hil-serl",
            description=FLAGS.exp_name,
            debug=FLAGS.debug,
        )

    if FLAGS.learner:
        sampling_rng = jax.device_put(sampling_rng, device=sharding.replicate())
        replay_buffer, wandb_logger = create_replay_buffer_and_wandb_logger()
        demo_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_grasp_penalty=include_grasp_penalty,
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
                        if FLAGS.adapt_to_new_data:
                            #print("ACTION TEST", len(transition["actions"]))
                            #print("OBS TEST", transition["observations"]["state"].shape, transition["observations"]["state"].shape[0] > 0)
                            if len(transition["actions"]) == 7: #TODO
                                transition["actions"] = transition["actions"][:-1]
                            if transition["observations"]["state"].shape[0] > 0:
                                for k in transition["observations"].keys():
                                    transition["observations"][k] = transition["observations"][k][-1:, ...]
                                    transition["next_observations"][k] = transition["next_observations"][k][-1:, ...]
                            #print("OBS TEST AFTER", transition["observations"]["state"].shape, transition["next_observations"]["state"].shape)
                            #print("ACTION TEST AFTER", len(transition["actions"]))
                        demo_buffer.insert(transition)
                        #print(transition["rewards"], transition["mc_returns"])
        print_green(f"demo buffer size: {len(demo_buffer)}")
        print_green(f"online buffer size: {len(replay_buffer)}")

        if FLAGS.checkpoint_path is not None and os.path.exists(
                os.path.join(FLAGS.checkpoint_path, "buffer")
        ):
            for file in glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl")):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        replay_buffer.insert(transition)
            print_green(
                f"Loaded previous buffer data. Replay buffer size: {len(replay_buffer)}"
            )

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
                f"Loaded previous demo buffer data. Demo buffer size: {len(demo_buffer)}"
            )

        # learner loop
        print_green("starting learner loop")
        save_configs(process_name="learner",
                     config=config,
                     flags=FLAGS,
                     config_mapping=CONFIG_MAPPING,
                     wandb_logger=wandb_logger)
        learner(
            sampling_rng,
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
        actor(
            agent,
            data_store,
            intvn_data_store,
            env,
            sampling_rng,
            rg_heuristic,
            expert,
            expert_sampling_rng
        )
        env.close()
    elif FLAGS.pretrain:
        sampling_rng = jax.device_put(sampling_rng, device=sharding.replicate())
        wandb_logger = create_wandb_logger()
        demo_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_grasp_penalty=include_grasp_penalty,
            include_mc_returns=include_mc_returns,
        )

        # process monte carlo (check if there is no bugs)
        # based on https://github.com/zhouzypaul/wsrl/blob/62805f98ebde7df0bff32e96fef2bec64b4c2cbc/wsrl/envs/env_common.py#L160
        # assert FLAGS.demo_path is not None
        # for path in FLAGS.demo_path:
        #     with open(path, "rb") as f:
        #         transitions = pkl.load(f)
        #     # get start and end idxs for each trajectory
        #     traj_idxs = []
        #     start_idx = 0
        #     for idx, transition in enumerate(transitions):
        #         #if transition['rewards'] == 1:
        #         if transition['rewards'] > 0: #TODO
        #             traj_idxs.append((start_idx, idx))
        #             start_idx = idx + 1
        #
        #     for ti in traj_idxs:
        #         traj = transitions[ti[0]:ti[1] + 1]
        #         rewards = [transition["rewards"] for transition in traj]
        #         masks = [transition["masks"] for transition in traj]
        #         return_to_go = [0] * len(rewards)
        #         prev_return = float(rewards[-1] / (1 - config.discount))
        #
        #         for i in range(len(rewards)):
        #             return_to_go[-i - 1] = rewards[-i - 1] + config.discount * prev_return * (
        #                 masks[-i - 1]
        #             )
        #             prev_return = return_to_go[-i - 1]
        #
        #         for i, transition in enumerate(traj):
        #             if 'infos' in transition and 'grasp_penalty' in transition['infos']:
        #                 transition['grasp_penalty'] = transition['infos']['grasp_penalty']
        #             transition["mc_returns"] = return_to_go[i]
        #             demo_buffer.insert(transition)
        # print_green(f"demo buffer size: {len(demo_buffer)}")
        assert FLAGS.demo_path is not None
        for path in FLAGS.demo_path:
            with open(path, "rb") as f:
                transitions = pkl.load(f)
                for transition in transitions:
                    if 'infos' in transition and 'grasp_penalty' in transition['infos']:
                        transition['grasp_penalty'] = transition['infos']['grasp_penalty']
                    if FLAGS.adapt_to_new_data:
                        #print("ACTION TEST", len(transition["actions"]))
                        #print("OBS TEST", transition["observations"]["state"].shape, transition["observations"]["state"].shape[0] > 0)
                        if len(transition["actions"]) == 7: #TODO
                            transition["actions"] = transition["actions"][:-1]
                        if transition["observations"]["state"].shape[0] > 0:
                            for k in transition["observations"].keys():
                                transition["observations"][k] = transition["observations"][k][-1:, ...]
                                transition["next_observations"][k] = transition["next_observations"][k][-1:, ...]
                        #print("OBS TEST AFTER", transition["observations"]["state"].shape, transition["next_observations"]["state"].shape)
                        #print("ACTION TEST AFTER", len(transition["actions"]))
                    demo_buffer.insert(transition)
                    #print(transition["rewards"], transition["mc_returns"])

        print_green(f"demo buffer size: {len(demo_buffer)}")

        print_green("starting pretrain loop")
        save_configs(process_name="pretrain",
                     config=config,
                     flags=FLAGS,
                     config_mapping=CONFIG_MAPPING,
                     wandb_logger=wandb_logger)
        pretrain(
            sampling_rng,
            agent,
            demo_buffer=demo_buffer,
            wandb_logger=wandb_logger,
            restored_checkpoint=restored_checkpoint,
        )

    else:
        raise NotImplementedError("Must be either a learner or an actor")


if __name__ == "__main__":
    app.run(main)
