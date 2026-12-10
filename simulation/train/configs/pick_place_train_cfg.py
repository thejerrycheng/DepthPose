from train.configs.default_robosuite_train_cfg import DefaultRobosuiteTrainConfig
from sim_env.configs.pick_place_env_cfg import PickPlaceEnvConfig
from sim_env.envs.pick_place_env import PandaPickPlaceGymEnv, PandaPickPlaceGymEnvRG

class TrainConfig(DefaultRobosuiteTrainConfig):
    max_traj_length = PickPlaceEnvConfig.MAX_EPISODE_LENGTH
    discount = 0.98
    checkpoint_period = 5000
    buffer_period = 0
    synchronized_checkpoint_period = 0

    def get_environment(self, **kwargs):
        return super().get_environment(**kwargs,
            env_config=PickPlaceEnvConfig,
            env_class=PandaPickPlaceGymEnv,
            env_rg_class=PandaPickPlaceGymEnvRG)