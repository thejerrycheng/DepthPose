from train.sac.sac import SACAgent
from serl_launcher.utils.launcher import make_batch_augmentation_func

import jax
from jax import nn

# from external/hil-serl/serl_launcher/serl_launcher/utils/launcher.py
def make_sac_pixel_agent(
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
    policy_lr=3e-4,
    temperature_lr=3e-4
):
    agent = SACAgent.create_pixels(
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
        backup_entropy=False,
        critic_ensemble_size=critic_ensemble_size,
        critic_subsample_size=critic_subsample_size,
        reward_bias=reward_bias,
        target_entropy=target_entropy,
        augmentation_function=make_batch_augmentation_func(image_keys),
        #NEW
        max_target_backup=False, #TODO
        n_actions = None,
        actor_optimizer_kwargs={
            "learning_rate": policy_lr,
        },
        temperature_optimizer_kwargs={
            "learning_rate": temperature_lr,
        },
    )
    print("critic_ensemble_size is {}".format(critic_ensemble_size))
    print("critic_subsample_size is {}".format(critic_subsample_size))
    return agent