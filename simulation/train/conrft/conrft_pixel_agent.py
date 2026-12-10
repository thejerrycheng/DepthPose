# !/usr/bin/env python3

import jax
from jax import nn

#from serl_launcher.agents.continuous.conrft_single_octo_cp import ConrftCPOctoAgentSingleArm
from train.conrft.conrft import ConrftCPOctoAgentSingleArm, ConrftCPOctoAgentSingleArmDAgger
from serl_launcher.utils.launcher import make_batch_augmentation_func

def make_conrft_octo_cp_pixel_agent_single_arm(
    seed,
    sample_obs,
    sample_action,
    sample_tasks,
    octo_model,
    encoder_type="resnet-pretrained",
    image_keys=("image",),
    reward_bias=0.0,
    target_entropy=None,
    discount=0.97,
    num_scales=40,
    sigma_data: float = 0.5,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    rho: float = 7.0,
    fix_gripper: bool = False,
    q_weight: float = 0.1,
    bc_weight: float = 1.0,
    critic_ensemble_size: int = 2,
    critic_subsample_size: int = None,
    cql_alpha: float = 0.01,
    dagger: bool = False,
):
    if dagger:
        agent_class = ConrftCPOctoAgentSingleArmDAgger
    else:
        agent_class = ConrftCPOctoAgentSingleArm

    agent = agent_class.create_pixels(
        jax.random.PRNGKey(seed),
        sample_obs,
        sample_action,
        sample_tasks,
        encoder_type=encoder_type,
        use_proprio=True,
        octo_model=octo_model,
        image_keys=image_keys,
        fix_gripper=fix_gripper,
        policy_kwargs={
            "sigma_data": sigma_data,
            "sigma_max": sigma_max,
            "sigma_min": sigma_min,
            "rho": rho,
            "steps": num_scales,
            "clip_denoised": True,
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
        policy_t_network_kwargs={
            "t_dim": 16,
            "activations": nn.tanh,
        },
        num_scales=num_scales,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        sigma_data=sigma_data,
        rho=rho,
        discount=discount,
        reward_bias=reward_bias,
        target_entropy=target_entropy,
        critic_ensemble_size=critic_ensemble_size,
        critic_subsample_size=critic_subsample_size,
        augmentation_function=make_batch_augmentation_func(image_keys),
        q_weight=q_weight,
        bc_weight=bc_weight,
        cql_alpha=cql_alpha
    )
    return agent
