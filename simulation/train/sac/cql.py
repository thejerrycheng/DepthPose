"""
Implementation of CQL in continuous action spaces.
"""
# import copy
from functools import partial
from typing import Optional, Tuple

import chex
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from cffi.cffi_opcode import PRIM_LONG
from ml_collections import ConfigDict
from overrides import overrides


from serl_launcher.common.common import JaxRLTrainState, ModuleDict, nonpytree_field
from serl_launcher.common.encoding import EncodingWrapper
from serl_launcher.common.optimizers import make_optimizer
from serl_launcher.common.typing import Batch, Data, Params, PRNGKey
from serl_launcher.networks.actor_critic_nets import Critic, Policy, ensemblize
from serl_launcher.networks.lagrange import GeqLagrangeMultiplier, LeqLagrangeMultiplier
from serl_launcher.networks.mlp import MLP
from serl_launcher.utils.train_utils import _unpack


#
# from wsrl.agents.sac import SACAgent
# from wsrl.common.common import JaxRLTrainState, ModuleDict
# from wsrl.common.optimizers import make_optimizer
# from wsrl.common.typing import *
# from wsrl.networks.actor_critic_nets import Critic, Policy, ensemblize
# from wsrl.networks.lagrange import GeqLagrangeMultiplier, LeqLagrangeMultiplier
# from wsrl.networks.mlp import MLP

from train.sac.sac import SACAgent
from typing import Iterable, Optional, Tuple, FrozenSet, Union


class CQLAgent(SACAgent):
    def forward_cql_alpha_lagrange(self, *, grad_params: Optional[Params] = None):
        """
        Forward pass for the CQL alpha Lagrange multiplier
        Pass grad_params to use non-default parameters (e.g. for gradients).
        """
        return self.state.apply_fn(
            {"params": grad_params or self.state.params},
            name="cql_alpha_lagrange",
        )

    # def forward_policy_and_sample(
    #     self,
    #     obs: Data,
    #     rng: PRNGKey,
    #     *,
    #     grad_params: Optional[Params] = None,
    #     repeat=None,
    # ):
    #     rng, sample_rng = jax.random.split(rng)
    #     action_dist = self.forward_policy(obs, rng, grad_params=grad_params)
    #     if repeat:
    #         new_actions, log_pi = action_dist.sample_and_log_prob(
    #             seed=sample_rng, sample_shape=repeat
    #         )
    #         new_actions = jnp.transpose(
    #             new_actions, (1, 0, 2)
    #         )  # (batch, repeat, action_dim)
    #         log_pi = jnp.transpose(log_pi, (1, 0))  # (batch, repeat)
    #     else:
    #         new_actions, log_pi = action_dist.sample_and_log_prob(seed=sample_rng)
    #     return new_actions, log_pi

    def _get_cql_q_diff(
        self, batch, rng: PRNGKey, grad_params: Optional[Params] = None
    ):
        """
        most of the CQL loss logic is here
        It is needed for both critic_loss_fn and cql_alpha_loss_fn
        """
        batch_size = batch["rewards"].shape[0]
        q_pred = self.forward_critic(
            batch["observations"],
            batch["actions"],
            rng,
            grad_params=grad_params,
        )
        chex.assert_shape(q_pred, (self.config["critic_ensemble_size"], batch_size))

        """sample random actions"""
        action_dim = batch["actions"].shape[-1]
        rng, action_rng = jax.random.split(rng)
        if self.config["cql_action_sample_method"] == "uniform":
            cql_random_actions = jax.random.uniform(
                action_rng,
                shape=(batch_size, self.config["cql_n_actions"], action_dim),
                minval=-1.0,
                maxval=1.0,
            )
        elif self.config["cql_action_sample_method"] == "normal":
            cql_random_actions = jax.random.normal(
                action_rng,
                shape=(batch_size, self.config["cql_n_actions"], action_dim),
            )
        else:
            raise NotImplementedError

        rng, current_a_rng, next_a_rng = jax.random.split(rng, 3)
        cql_current_actions, cql_current_log_pis = self.forward_policy_and_sample(
            batch["observations"],
            current_a_rng,
            repeat=self.config["cql_n_actions"],
        )
        chex.assert_shape(
            cql_current_log_pis, (batch_size, self.config["cql_n_actions"])
        )

        cql_next_actions, cql_next_log_pis = self.forward_policy_and_sample(
            batch["next_observations"],
            next_a_rng,
            repeat=self.config["cql_n_actions"],
        )

        all_sampled_actions = jnp.concatenate(
            [
                cql_random_actions,
                cql_current_actions,
                cql_next_actions,
            ],
            axis=1,
        )

        """q values of randomly sampled actions"""
        rng, q_rng = jax.random.split(rng)
        cql_q_samples = self.forward_critic(
            batch["observations"],
            all_sampled_actions,  # this is being vmapped over in sac.py
            q_rng,
            grad_params=grad_params,
            train=True,
        )
        chex.assert_shape(
            cql_q_samples,
            (
                self.config["critic_ensemble_size"],
                batch_size,
                self.config["cql_n_actions"] * 3,
            ),
        )

        if self.config["critic_subsample_size"] is not None:
            rng, subsample_key = jax.random.split(rng)
            subsample_idcs = jax.random.randint(
                subsample_key,
                (self.config["critic_subsample_size"],),
                0,
                self.config["critic_ensemble_size"],
            )
            cql_q_samples = cql_q_samples[subsample_idcs]
            q_pred = q_pred[subsample_idcs]
            critic_size = self.config["critic_subsample_size"]
        else:
            critic_size = self.config["critic_ensemble_size"]
        """Cal-QL"""
        if self.config["use_calql"]:
            if self.config["calql_bound_random_actions"]:
                mc_lower_bound = jnp.repeat(
                    batch["mc_returns"].reshape(-1, 1),
                    self.config["cql_n_actions"] * 3,
                    axis=1,
                )
            else:
                fake_lower_bound = jnp.repeat(
                    jnp.ones_like(batch["mc_returns"].reshape(-1, 1)) * (-jnp.inf),
                    self.config["cql_n_actions"],
                    axis=1,
                )
                mc_lower_bound = jnp.repeat(
                    batch["mc_returns"].reshape(-1, 1),
                    self.config["cql_n_actions"] * 2,
                    axis=1,
                )
                mc_lower_bound = jnp.concatenate(
                    [fake_lower_bound, mc_lower_bound], axis=1
                )
            chex.assert_shape(
                mc_lower_bound, (batch_size, self.config["cql_n_actions"] * 3)
            )

            num_vals = jnp.size(cql_q_samples)
            calql_bound_rate = jnp.sum(cql_q_samples < mc_lower_bound) / num_vals
            cql_q_samples = jnp.maximum(cql_q_samples, mc_lower_bound)

        if self.config["cql_importance_sample"]: #If True, CQL(H) is used;
                                                 # else CQL(rho) is used
            #IDEA: sample from the "wrong" distribution that contains important samples:
            # 1. actions for current state is used to decrease the Q-value overestimation for current OOD actions
            # (policy actions, not actions from the data)
            # 2. next state is used to do the same for the future as next state's Q-values are
            # used in bootstrapping
            # also actions are sampled from the uniform distribution
            # and they all of them are reweighted so if these actions were from the uniform distribution

            #https://www.youtube.com/watch?v=C3p2wI4RAi8
            random_density = jnp.log(0.5**action_dim)

            importance_prob = jnp.concatenate(
                [
                    jnp.broadcast_to(
                        random_density, (batch_size, self.config["cql_n_actions"])
                    ),
                    cql_current_log_pis,
                    cql_next_log_pis,  # this order matters, should match all_sampled_actions
                ],
                axis=1,
            )
            cql_q_samples = cql_q_samples - importance_prob  # broadcast over dim 0
        else:
            cql_q_samples = jnp.concatenate(
                [
                    cql_q_samples,
                    jnp.expand_dims(q_pred, -1),
                ],
                axis=-1,
            )
            cql_q_samples -= jnp.log(cql_q_samples.shape[-1]) * self.config["cql_temp"]
            chex.assert_shape(
                cql_q_samples,
                (
                    critic_size,
                    batch_size,
                    3 * self.config["cql_n_actions"] + 1,
                ),
            )

        """log sum exp of the ood actions"""
        cql_ood_values = (
            jax.scipy.special.logsumexp(
                cql_q_samples / self.config["cql_temp"], axis=-1
            )
            * self.config["cql_temp"]
        )
        chex.assert_shape(cql_ood_values, (critic_size, batch_size))

        cql_q_diff = cql_ood_values - q_pred
        info = {
            "cql_ood_values": cql_ood_values.mean(),
        }
        if self.config["use_calql"]:
            info["calql_bound_rate"] = calql_bound_rate

        return cql_q_diff, info

    @overrides(check_signature=False)
    def _compute_next_actions(self, batch, rng):
        """
        compute the next actions but with repeat cql_n_actions times
        this should only be used when calculating critic loss using
        cql_max_target_backup
        """
        # jax.debug.print("CQL _compute_next_actions")
        return super()._compute_next_actions(batch, rng,
                                             n_actions_key="cql_n_actions",
                                             max_target_backup_key="cql_max_target_backup")

    @overrides(check_signature=False)
    def _process_target_next_qs(self, target_next_qs, next_actions_log_probs):
        # print("CQL _process_target_next_qs")
        return super()._process_target_next_qs(target_next_qs, next_actions_log_probs,
                                            backup_entropy_key = "cql_backup_entropy",
                                            max_target_backup_key = "cql_max_target_backup")

    @overrides
    def critic_loss_fn(self, batch, params: Params, rng: PRNGKey):
        """add CQL loss on top of SAC loss"""
        # print("CQL critic_loss_fn")
        if self.config["use_td_loss"]:
            td_loss, td_loss_info = super().critic_loss_fn(batch, params, rng)
        else:
            td_loss, td_loss_info = 0.0, {}

        if self.config["use_cql_loss"]:

            cql_q_diff, cql_intermediate_results = self._get_cql_q_diff(
                batch, rng, params
            )

            """auto tune cql alpha"""
            if self.config["cql_autotune_alpha"]:
                #no clip to autotune alpha correctly
                alpha = self.forward_cql_alpha_lagrange()
                cql_loss = (cql_q_diff - self.config["cql_target_action_gap"]).mean()
            else:
                alpha = self.config["cql_alpha"]
                cql_loss = jnp.clip(
                    cql_q_diff,
                    self.config["cql_clip_diff_min"],
                    self.config["cql_clip_diff_max"],
                ).mean()

            critic_loss = td_loss + alpha * cql_loss
            cql_loss_info = {
                "cql_loss": cql_loss,
                "cql_alpha": alpha,
                "cql_diff": cql_q_diff.mean(),
                **cql_intermediate_results,
            }
        else:
            critic_loss = td_loss
            cql_loss_info = {}

        info = {
            **td_loss_info,
            **cql_loss_info,
            "critic_loss": critic_loss,
            "td_loss": td_loss,
        }

        return critic_loss, info

    def cql_alpha_lagrange_penalty(
        self, qvals_diff, *, grad_params: Optional[Params] = None
    ):
        return self.state.apply_fn(
            {"params": grad_params or self.state.params},
            lhs=qvals_diff,
            rhs=self.config["cql_target_action_gap"],
            name="cql_alpha_lagrange",
        )

    def cql_alpha_loss_fn(self, batch, params: Params, rng: PRNGKey):
        """recompute cql_q_diff without gradients (not optimal for runtime)"""
        cql_q_diff, _ = self._get_cql_q_diff(batch, rng)

        cql_alpha_loss = self.cql_alpha_lagrange_penalty(
            qvals_diff=cql_q_diff.mean(),
            grad_params=params,
        )
        lmbda = self.forward_cql_alpha_lagrange()

        return cql_alpha_loss, {
            "cql_alpha_loss": cql_alpha_loss,
            "cql_alpha_lagrange_multiplier": lmbda,
        }

    @overrides
    def loss_fns(self, batch):
        # print("CQL loss_fns")
        # print("CONFIG")
        # print(self.config)
        losses = super().loss_fns(batch)
        if self.config["cql_autotune_alpha"]:
            losses["cql_alpha_lagrange"] = partial(self.cql_alpha_loss_fn, batch)

        return losses


    @overrides(check_signature=False)
    def update(
            self,
            batch: Batch,
            *,
            pmap_axis: Optional[str] = None,
            networks_to_update: set = set({"actor", "critic", "temperature"}),
            **kwargs
    ) -> Tuple["SACAgent", dict]:
        """update super() to perhaps include updating CQL lagrange multiplier"""
        if not isinstance(networks_to_update, frozenset):
            if self.config["cql_autotune_alpha"]:
                networks_to_update.add("cql_alpha_lagrange")

        return super().update(
            batch,
            pmap_axis=pmap_axis,
            networks_to_update=frozenset(networks_to_update),
        )


    @classmethod
    @overrides
    def create(
            cls,
            rng: PRNGKey,
            observations: Data,
            actions: jnp.ndarray,
            # Models
            actor_def: nn.Module,
            critic_def: nn.Module,
            temperature_def: nn.Module,
            # Optimizer
            actor_optimizer_kwargs={
                "learning_rate": 3e-4,
            },
            critic_optimizer_kwargs={
                "learning_rate": 3e-4,
            },
            temperature_optimizer_kwargs={
                "learning_rate": 3e-4,
            },
            # Algorithm config
            discount: float = 0.95,
            soft_target_update_rate: float = 0.005,
            target_entropy: Optional[float] = None,
            entropy_per_dim: bool = False,
            backup_entropy: bool = False,
            critic_ensemble_size: int = 2,
            critic_subsample_size: Optional[int] = None,
            image_keys: Iterable[str] = None,
            augmentation_function: Optional[callable] = None,
            reward_bias: float = 0.0,
            cql_autotune_alpha: bool = False,
            cql_alpha_lagrange_init: float = 1.0,
            cql_alpha_lagrange_otpimizer_kwargs={
                "learning_rate": 3e-4,
            },
            cql_alpha=5.0,
            cql_clip_diff_min=-np.inf,
            cql_clip_diff_max=np.inf,
            **kwargs,
    ):
        print("policy_lr is {}".format(actor_optimizer_kwargs["learning_rate"]))
        print("temperature_lr is {}".format(temperature_optimizer_kwargs["learning_rate"]))
        # print("CQL create")
        networks = {
            "actor": actor_def,
            "critic": critic_def,
            "temperature": temperature_def,
        }

        if cql_autotune_alpha:
            cql_alpha_lagrange_def = LeqLagrangeMultiplier(
                init_value=cql_alpha_lagrange_init,
                constraint_shape=(),
                name="cql_alpha_lagrange",
            )
            networks["cql_alpha_lagrange"] = cql_alpha_lagrange_def


        model_def = ModuleDict(networks)

        # Define optimizers
        txs = {
            "actor": make_optimizer(**actor_optimizer_kwargs),
            "critic": make_optimizer(**critic_optimizer_kwargs),
            "temperature": make_optimizer(**temperature_optimizer_kwargs),
        }

        if cql_autotune_alpha:
            txs["cql_alpha_lagrange"] = make_optimizer(**cql_alpha_lagrange_otpimizer_kwargs)

        rng, init_rng = jax.random.split(rng)

        extra_kwargs = {}
        if cql_autotune_alpha:
            extra_kwargs["cql_alpha_lagrange"] = []
        params = model_def.init(
            init_rng,
            actor=[observations],
            critic=[observations, actions],
            temperature=[],
            **extra_kwargs,
        )["params"]

        rng, create_rng = jax.random.split(rng)
        state = JaxRLTrainState.create(
            apply_fn=model_def.apply,
            params=params,
            txs=txs,
            target_params=params,
            rng=create_rng,
        )

        # Config
        assert not entropy_per_dim, "Not implemented"
        if target_entropy is None:
            target_entropy = -actions.shape[-1] / 2

        return cls(
            state=state,
            config=dict(
                critic_ensemble_size=critic_ensemble_size,
                critic_subsample_size=critic_subsample_size,
                discount=discount,
                soft_target_update_rate=soft_target_update_rate,
                target_entropy=target_entropy,
                backup_entropy=backup_entropy,
                image_keys=image_keys,
                reward_bias=reward_bias,
                augmentation_function=augmentation_function,
                cql_autotune_alpha=cql_autotune_alpha,
                cql_alpha_lagrange_init=cql_alpha_lagrange_init,
                cql_alpha_lagrange_otpimizer_kwargs=cql_alpha_lagrange_otpimizer_kwargs,
                cql_alpha=cql_alpha,
                cql_clip_diff_min=cql_clip_diff_min,
                cql_clip_diff_max=cql_clip_diff_max,
                **kwargs,
            ),
        )
