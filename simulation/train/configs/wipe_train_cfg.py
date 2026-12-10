from train.configs.default_robosuite_train_cfg import DefaultRobosuiteTrainConfig
from sim_env.configs.wipe_env_cfg import WipeEnvConfig
from sim_env.envs.wipe_env import PandaWipeGymEnv, PandaWipeGymEnvRG

class TrainConfig(DefaultRobosuiteTrainConfig):
    max_traj_length = WipeEnvConfig.MAX_EPISODE_LENGTH
    discount = 0.97
    checkpoint_period = 5000
    buffer_period = 0
    synchronized_checkpoint_period = 0

    proprio_keys = ["tcp_pose", "tcp_vel", "wrist_force", "wrist_torque"]
    setup_mode = "single-arm-fixed-gripper"

    def get_environment(self, **kwargs):
        return super().get_environment(**kwargs,
            env_config=WipeEnvConfig,
            env_class=PandaWipeGymEnv,
            env_rg_class=PandaWipeGymEnvRG)