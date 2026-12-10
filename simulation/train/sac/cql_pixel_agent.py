from train.sac.cql import CQLAgent
from serl_launcher.utils.launcher import make_batch_augmentation_func

import jax
from jax import nn
import numpy as np

# from external/hil-serl/serl_launcher/serl_launcher/utils/launcher.py
def make_cql_pixel_agent(
    seed,
    sample_obs,
    sample_action,
    image_keys=("image",),
    encoder_type="resnet-pretrained",
    reward_bias=0.0,
    target_entropy=None,
    discount=0.97,
    critic_ensemble_size=2, #TOCHANGE
    critic_subsample_size=None,
    cql_autotune_alpha=False,
    cql_target_action_gap=1.0,
    cql_alpha=5.0,
    cql_importance_sample=True,
    policy_lr=1e-4,
    temperature_lr=1e-4,
):
    agent = CQLAgent.create_pixels(
        jax.random.PRNGKey(seed),
        sample_obs,
        sample_action,
        encoder_type=encoder_type,
        use_proprio=True,
        image_keys=image_keys,
        policy_kwargs={
            "tanh_squash_distribution": True,
            "std_parameterization": "exp",
            "std_min": 1e-5,
            "std_max": 5,
        },
        critic_network_kwargs={
            "activations": nn.tanh,
            "use_layer_norm": True,
            "hidden_dims": [256, 256],
        },
        policy_network_kwargs={
            "activations": nn.tanh,
            "use_layer_norm": True,
            "hidden_dims": [256, 256],
        },
        temperature_init=1e-2,
        discount=discount,
        # backup_entropy=False,
        critic_ensemble_size=critic_ensemble_size,
        critic_subsample_size=critic_subsample_size,
        reward_bias=reward_bias,
        target_entropy=target_entropy,
        augmentation_function=make_batch_augmentation_func(image_keys),
        #NEW
        cql_action_sample_method="uniform",
        cql_n_actions=10,
        use_calql=True,
        calql_bound_random_actions=False,
        cql_temp=1.0,
        cql_backup_entropy=False,
        cql_max_target_backup=True,
        use_td_loss=True,
        use_cql_loss=True,
        cql_autotune_alpha=cql_autotune_alpha, #was True only for AntMaze
        cql_target_action_gap=cql_target_action_gap, #was 0.8 for AntMaze
        cql_alpha_lagrange_otpimizer_kwargs={
            "learning_rate": 3e-4,
        },
        #add params to config
        cql_alpha=cql_alpha, #TODO #kitchen 5.0, adroit 1.0, locomotion 5.0 #can make it different when online
        cql_clip_diff_min=-np.inf,
        cql_clip_diff_max=np.inf,
        cql_importance_sample=cql_importance_sample, #TODO
        actor_optimizer_kwargs={
            "learning_rate": policy_lr,
        },
        temperature_optimizer_kwargs={
            "learning_rate": temperature_lr,
        },

    )
    print("critic_ensemble_size is {}".format(critic_ensemble_size))
    print("critic_subsample_size is {}".format(critic_subsample_size))

    print("cql_autotune_alpha is {}".format(cql_autotune_alpha))
    print("cql_target_action_gap is {}".format(cql_target_action_gap))
    print("cql_alpha is {}".format(cql_alpha))
    print("cql_importance_sample is {}".format(cql_importance_sample))

    return agent