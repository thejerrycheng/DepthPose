from train.configs.default_robosuite_train_cfg import DefaultRobosuiteTrainConfig
from sim_env.configs.stack_env_cfg import StackEnvConfig
from sim_env.envs.stack_env import PandaStackGymEnv, PandaStackGymEnvRG

class TrainConfig(DefaultRobosuiteTrainConfig):
    max_traj_length = StackEnvConfig.MAX_EPISODE_LENGTH
    discount = 0.98
    checkpoint_period = 5000
    buffer_period = 0
    synchronized_checkpoint_period = 0
    task_desc = "place the red block on top of the green block" #TODO: test two task descriptions
    # task_desc = "pick up the red block and place it on top of the green block"
    octo_path = "hf://rail-berkeley/octo-small-1.5" #TODO: test two octo models
                                                    # "hf://rail-berkeley/octo-small"
                                                    # "hf://rail-berkeley/octo-small-1.5"

# stack the red block on top of the green block #TODO: already grasped?
# place the red block on top of the green block #TODO: already grasped?
# pick up the red block and stack it on top of the green block 
# pick up the red block and place it on top of the green block

    def get_environment(self, **kwargs):
        return super().get_environment(**kwargs,
            env_config=StackEnvConfig,
            env_class=PandaStackGymEnv,
            env_rg_class=PandaStackGymEnvRG)


