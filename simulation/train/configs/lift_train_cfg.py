from train.configs.default_robosuite_train_cfg import DefaultRobosuiteTrainConfig
from sim_env.configs.lift_env_cfg import LiftEnvConfig
from sim_env.envs.lift_env import PandaLiftGymEnv, PandaLiftGymEnvRG

class TrainConfig(DefaultRobosuiteTrainConfig):
    max_traj_length = LiftEnvConfig.MAX_EPISODE_LENGTH
    discount = 0.98
    checkpoint_period = 5000
    buffer_period = 0
    synchronized_checkpoint_period = 0
    task_desc = "pick up the red block"
    octo_path = "hf://rail-berkeley/octo-small-1.5" #TODO: test two octo models
                                                    # "hf://rail-berkeley/octo-small"
                                                    # "hf://rail-berkeley/octo-small-1.5"

    def get_environment(self, **kwargs):
        return super().get_environment(**kwargs,
            env_config=LiftEnvConfig,
            env_class=PandaLiftGymEnv,
            env_rg_class=PandaLiftGymEnvRG)