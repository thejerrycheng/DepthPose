from sim_env.envs.modified_wrappers import RLExpertInterventionRG
from serl_launcher.wrappers.chunking import ChunkingWrapper
from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper
from franka_env.envs.relative_env import RelativeFrame
from franka_env.envs.wrappers import GripperCloseEnv, Quat2EulerWrapper
from franka_env.envs.wrappers import SpacemouseIntervention

from train.configs.default_train_cfg import DefaultTrainingConfig
from sim_env.configs.insert_env_cfg import  InsertPegEnvConfig
from sim_env.envs.insert_env import PandaInsertPegGymImpedanceEnv, PandaInsertPegGymInvDynEnv

from train.robot_gated_heurisitcs.heuristics import RandomRobotGatedHeuristic, HumanGatedHeuristicFinishAfterStart

#TODO: if the gripper is fixed, do we need it as observation?
class TrainConfig(DefaultTrainingConfig):
    max_traj_length = InsertPegEnvConfig.MAX_EPISODE_LENGTH
    discount = 0.97 #tasks with gripper had 0.98
    checkpoint_period = 0 #2000 #1000
    buffer_period = 0 #1000

    synchronized_checkpoint_period = 0

    # training_starts: int = 5000

    # image_keys = ["wrist1", "wrist2"] #["front", "wrist1", "wrist2"]
    image_keys = ["wrist_1", "side_policy_256"]
    proprio_keys = ["tcp_pose", "tcp_vel", "gripper_pose", "wrist_force", "wrist_torque"]
    encoder_type = "resnet-pretrained"
    setup_mode = "single-arm-fixed-gripper"
    #obs_horizon = 2 #has to be one for hil-serl and 2 for conrft
    #reward_pos = 10 #10 #TODO
    #reward_neg = -0.05 #-0.05
    task_desc = "Insert the purple cube into the hole with blue borders."
    octo_path = "hf://rail-berkeley/octo-small-1.5" #"/root/online_rl/octo_model/octo-small" #TODO
    #model_type = "cql" # "cql", "sac"
    #if model_type == "cql":
        #cql_autotune_alpha = True
        #cql_target_action_gap = 1.0 #is used only if cql_autotune_alpha is True
        #cql_alpha = None
        #cql_importance_sample = True
        #policy_lr = 1e-4
        #temperature_lr = 1e-4

    batch_size = 256 #128 #256 #64
    #cql_alpha = 0.01

    # train_seed = 42
    # max_steps_actor = 2001 #10000
    # max_steps_learner = 10000

    # robot_gated_interventions = True #TODO
    # if robot_gated_interventions:
    #intervention_heuristic = RandomRobotGatedHeuristic
    #intervention_heuristic = None
    intervention_heuristic = HumanGatedHeuristicFinishAfterStart
    if intervention_heuristic == RandomRobotGatedHeuristic:
        # for human expert (or average RL expert), we had 0.04 and 0.02
        # for top RL expert, we had 0.04 and 0.1
        prob_from_robot_to_expert = 0.04 #0.04 #0.04
        prob_from_expert_to_robot = 0.02 #0.1 #0.02
        # intervention_seed = 123

    RL_expert = True
    RL_expert = False
    if RL_expert:
        RL_expert_checkpoint = "/home/karyna/Documents/MSc_thesis/active-rl-for-assembly/new_experts/average_expert"
        expert_critic_ensemble_size = 10
        expert_critic_subsample_size = 2
        expert_eval_checkpoint_step = 31000
        # expert_seed = 123
        # expert_argmax = True

    def get_environment(self, fake_env=False,
                              save_video=False,
                              classifier=False,
                              render_mode="human",
                              eval_env=False,
                              env_seed=None,
                              init_rg_heuristic=False,
                              with_gripper_close_env=False,
                              video_path="./videos",
                              obs_horizon=None,
                              reward_pos=None,
                              reward_neg=None):
        if env_seed is not None:
            InsertPegEnvConfig.SEED = env_seed
        InsertPegEnvConfig.reward_pos = reward_pos
        InsertPegEnvConfig.reward_neg = reward_neg
        # if self.robot_gated_interventions:
        if init_rg_heuristic:
            from sim_env.envs.insert_env import PandaInsertPegGymImpedanceEnvRG, PandaInsertPegGymInvDynEnvRG
            from sim_env.envs.modified_wrappers import GripperCloseEnvRG, SpacemouseInterventionRG, RelativeFrameRG, SpacemouseInterventionHGFinishAfterStart

            env = PandaInsertPegGymImpedanceEnvRG(config=InsertPegEnvConfig,
                                                  fake_env=fake_env,
                                                  render_mode=render_mode,
                                                  save_video=save_video,
                                                  video_path=video_path)
            if with_gripper_close_env:
                env = GripperCloseEnvRG(env)
            if not fake_env and not eval_env:
                if self.RL_expert:
                    env = RLExpertInterventionRG(env)
                else:
                    print("CORRECT ENV")
                    #env = SpacemouseInterventionRG(env)
                    env = SpacemouseInterventionHGFinishAfterStart(env)
            env = RelativeFrameRG(env)
            env = Quat2EulerWrapper(env)
            env = SERLObsWrapper(env, proprio_keys=self.proprio_keys)
            print("NOW 1, OBSERVATION HORIZON IS:", obs_horizon)
            env = ChunkingWrapper(env, obs_horizon=obs_horizon, act_exec_horizon=None)
            return env

        # human gated interventions
        #TODO: fake_env and save_video??
        env = PandaInsertPegGymImpedanceEnv(config=InsertPegEnvConfig,
                                            fake_env=fake_env,
                                            render_mode=render_mode,
                                            save_video=save_video,
                                            video_path=video_path)
        # env = PandaInsertPegGymInvDynEnv(config=InsertPegEnvConfig,
        #                                  fake_env=fake_env,
        #                                  render_mode=render_mode)
        if with_gripper_close_env:
            env = GripperCloseEnv(env)
        # if not fake_env and not eval_env: #TODO
            # env = SpacemouseIntervention(env)
        env = RelativeFrame(env)
        env = Quat2EulerWrapper(env)
        env = SERLObsWrapper(env, proprio_keys=self.proprio_keys)
        print("NOW 2, OBSERVATION HORIZON IS:", obs_horizon)
        env = ChunkingWrapper(env, obs_horizon=obs_horizon, act_exec_horizon=None)
        return env
