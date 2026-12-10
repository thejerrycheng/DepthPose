from sim_env.envs.modified_wrappers import (
    RLExpertInterventionRG,
    KeyboardInterventionRG,
    KeyboardInterventionHGFinishAfterStart,
    GripperCloseEnvRG,
    RelativeFrameRG,
    SpacemouseInterventionHGFinishAfterStart,
    StylusSpacemouseInterventionHGFinishAfterStart,
    PseudoGripperSpacemouseInterventionHGFinishAfterStart,
    GripperPenaltyWrapper,
    GripperPenaltyWrapperRG
)
from serl_launcher.wrappers.chunking import ChunkingWrapper
from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper
from franka_env.envs.relative_env import RelativeFrame
from franka_env.envs.wrappers import GripperCloseEnv, Quat2EulerWrapper

from train.configs.default_train_cfg import DefaultTrainingConfig
from sim_env.configs.default_robosuite_cfg import DefaultRobosuiteConfig
from sim_env.envs.robosuite_base_env import RobosuiteBaseEnv

from train.robot_gated_heurisitcs.heuristics import (
    RandomRobotGatedHeuristic,
    HumanGatedHeuristicFinishAfterStart,
)


class DefaultRobosuiteTrainConfig(DefaultTrainingConfig):
    max_traj_length = 100
    discount = 0.97
    checkpoint_period = 5000
    buffer_period = 0
    synchronized_checkpoint_period = 0

    image_keys = ["wrist_1", "side_policy_256"]
    proprio_keys = ["tcp_pose", "tcp_vel", "gripper_pose", "wrist_force", "wrist_torque"]
    encoder_type = "resnet-pretrained"
    setup_mode = "single-arm-learned-gripper"
    task_desc = ""
    octo_path = "hf://rail-berkeley/octo-small-1.5"

    batch_size = 256

    intervention_heuristic = HumanGatedHeuristicFinishAfterStart
    if intervention_heuristic == RandomRobotGatedHeuristic:
        prob_from_robot_to_expert = 0.04
        prob_from_expert_to_robot = 0.02

    RL_expert = False
    if RL_expert:
        RL_expert_checkpoint = "/home/karyna/Documents/MSc_thesis/active-rl-for-assembly/new_experts/average_expert"
        expert_critic_ensemble_size = 10
        expert_critic_subsample_size = 2
        expert_eval_checkpoint_step = 31000

    def get_environment(
        self,
        fake_env=False,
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
        reward_neg=None,
        reduced_policy_camera_rendering=None,
        mujoco_viewer_width=None,
        mujoco_viewer_height=None,
        allow_retry_from_same_state=False,
        force_rgb_obs=False,
        control_freq=None,
        env_config_overrides=None,
        env_config: DefaultRobosuiteConfig = DefaultRobosuiteConfig,
        env_class: RobosuiteBaseEnv = RobosuiteBaseEnv,
        env_rg_class: RobosuiteBaseEnv = RobosuiteBaseEnv,
    ):
        # Demonstration collection can require camera frames even when the
        # downstream policy will use only state/ICT observations. Use a local
        # config subclass so this does not mutate the shared task config class.
        overrides = {}
        if force_rgb_obs and not bool(getattr(env_config, "IMAGE_OBS", False)):
            overrides["IMAGE_OBS"] = True
        if control_freq is not None:
            if isinstance(control_freq, bool) or not isinstance(control_freq, int) or control_freq < 1:
                raise ValueError("control_freq must be a positive integer in Hz")
            overrides["CONTROL_FREQ"] = control_freq
        if env_config_overrides:
            unknown = set(env_config_overrides) - set(dir(env_config))
            if unknown:
                raise ValueError(f"Unknown environment config overrides: {sorted(unknown)}")
            overrides.update(env_config_overrides)
        if overrides:
            env_config = type(
                f"{env_config.__name__}CollectionConfig",
                (env_config,),
                overrides,
            )

        if env_seed is not None:
            env_config.SEED = env_seed
        if reward_pos is not None:
            env_config.reward_pos = reward_pos
        if reward_neg is not None:
            env_config.reward_neg = reward_neg
        if reduced_policy_camera_rendering is not None:
            env_config.REDUCED_POLICY_CAMERA_RENDERING = bool(
                reduced_policy_camera_rendering
            )
        if mujoco_viewer_width is not None or mujoco_viewer_height is not None:
            current_width, current_height = env_config.DESKTOP_RENDER_SIZE
            viewer_width = (
                current_width if mujoco_viewer_width is None else int(mujoco_viewer_width)
            )
            viewer_height = (
                current_height if mujoco_viewer_height is None else int(mujoco_viewer_height)
            )
            if viewer_width <= 0 or viewer_height <= 0:
                raise ValueError("MuJoCo viewer width and height must be positive")
            env_config.DESKTOP_RENDER_SIZE = (viewer_width, viewer_height)
        
        intervention_heuristic = HumanGatedHeuristicFinishAfterStart
        if intervention_heuristic == RandomRobotGatedHeuristic:
            # for human expert (or average RL expert), we had 0.04 and 0.02
            # for top RL expert, we had 0.04 and 0.1
            prob_from_robot_to_expert = 0.04 #0.04
            prob_from_expert_to_robot = 0.1 #0.02

        if init_rg_heuristic:
            env = env_rg_class(
                config=env_config,
                fake_env=fake_env,
                render_mode=render_mode,
                save_video=save_video,
                video_path=video_path,
            )
            if allow_retry_from_same_state:
                env.allow_retry_from_same_state()
            if with_gripper_close_env:
                env = GripperCloseEnvRG(env)
            if not fake_env and not eval_env:
                if self.RL_expert:
                    env = RLExpertInterventionRG(env)
                else:
                    # Use non-blocking keyboard intervention for sim demo collection.
                    # env = KeyboardInterventionRG(env)
                    # env = StylusSpacemouseInterventionHGFinishAfterStart(env)
                    env = PseudoGripperSpacemouseInterventionHGFinishAfterStart(env)
                    # env = KeyboardInterventionHGFinishAfterStart(env)

            env = RelativeFrameRG(env)
            env = Quat2EulerWrapper(env)
            env = SERLObsWrapper(env, proprio_keys=self.proprio_keys)
            env = ChunkingWrapper(env, obs_horizon=obs_horizon, act_exec_horizon=None)
            if env_config.GRIPPER_IS_ACTIVE:
                env = GripperPenaltyWrapperRG(env, penalty=-0.2) #will impact only HIL-SERL, not ConRFT
            return env

        env = env_class(
            config=env_config,
            fake_env=fake_env,
            render_mode=render_mode,
            save_video=save_video,
            video_path=video_path,
        )
        if allow_retry_from_same_state:
            env.allow_retry_from_same_state()
        if with_gripper_close_env:
            env = GripperCloseEnv(env)
        #if not fake_env and not eval_env:
            #env = KeyboardInterventionRG(env)
        env = RelativeFrame(env)
        env = Quat2EulerWrapper(env)
        env = SERLObsWrapper(env, proprio_keys=self.proprio_keys)
        env = ChunkingWrapper(env, obs_horizon=obs_horizon, act_exec_horizon=None)
        if env_config.GRIPPER_IS_ACTIVE:
            env = GripperPenaltyWrapper(env, penalty=-0.2) #will impact only HIL-SERL, not ConRFT
        return env
