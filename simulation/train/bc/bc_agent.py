from train.bc.bc import BCAgent
from serl_launcher.vision.data_augmentations import batched_random_crop

import jax
from jax import nn


def make_batch_augmentation_func(image_keys):
    """Random-crop image observations without importing the Octo launcher."""

    def augment_observations(rng, observations):
        for image_key in image_keys:
            observations = observations.copy(
                add_or_replace={
                    image_key: batched_random_crop(
                        observations[image_key], rng, padding=4, num_batch_dims=2
                    )
                }
            )
        return observations

    def augment_batch(batch, rng):
        _, observation_rng, next_observation_rng = jax.random.split(rng, 3)
        return batch.copy(
            add_or_replace={
                "observations": augment_observations(
                    observation_rng, batch["observations"]
                ),
                "next_observations": augment_observations(
                    next_observation_rng, batch["next_observations"]
                ),
            }
        )

    return augment_batch

def make_bc_agent(
    seed,
    sample_obs,
    sample_action,
    image_keys=("image",),
    encoder_type="resnet-pretrained"
):
    return BCAgent.create(
        jax.random.PRNGKey(seed),
        sample_obs,
        sample_action,
        network_kwargs={
            "activations": nn.tanh,
            "use_layer_norm": True,
            "hidden_dims": [512, 512, 512],
            "dropout_rate": 0.25,
        },
        policy_kwargs={
            "tanh_squash_distribution": False,
            "std_parameterization": "exp",
            "std_min": 1e-5,
            "std_max": 5,
        },
        use_proprio=True,
        encoder_type=encoder_type,
        image_keys=image_keys,
        augmentation_function=make_batch_augmentation_func(image_keys),
    )
