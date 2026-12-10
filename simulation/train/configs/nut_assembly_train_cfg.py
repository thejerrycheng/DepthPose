from train.configs.default_robosuite_train_cfg import DefaultRobosuiteTrainConfig
from sim_env.configs.nut_assembly_env_cfg import NutAssemblyEnvConfig
from sim_env.envs.nut_assembly_env import PandaNutAssemblyGymEnv, PandaNutAssemblyGymEnvRG

class TrainConfig(DefaultRobosuiteTrainConfig):
    max_traj_length = NutAssemblyEnvConfig.MAX_EPISODE_LENGTH
    discount = 0.98
    checkpoint_period = 5000
    buffer_period = 0
    synchronized_checkpoint_period = 0

    def get_environment(self, **kwargs):
        return super().get_environment(**kwargs,
            env_config=NutAssemblyEnvConfig,
            env_class=PandaNutAssemblyGymEnv,
            env_rg_class=PandaNutAssemblyGymEnvRG)