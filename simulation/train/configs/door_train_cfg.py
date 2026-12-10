from train.configs.default_robosuite_train_cfg import DefaultRobosuiteTrainConfig
from sim_env.configs.door_env_cfg import DoorEnvConfig
from sim_env.envs.door_env import PandaDoorGymEnv, PandaDoorGymEnvRG

class TrainConfig(DefaultRobosuiteTrainConfig):
    max_traj_length = DoorEnvConfig.MAX_EPISODE_LENGTH
    discount = 0.98
    checkpoint_period = 5000
    buffer_period = 0
    synchronized_checkpoint_period = 0

    def get_environment(self, **kwargs):
        return super().get_environment(**kwargs,
            env_config=DoorEnvConfig,
            env_class=PandaDoorGymEnv,
            env_rg_class=PandaDoorGymEnvRG)