# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.optim as optim
from itertools import chain
from tensordict import TensorDict

from rsl_rl.algorithms import partner as _partner
from rsl_rl.env import VecEnv
from rsl_rl.extensions import RandomNetworkDistillation, resolve_rnd_config, resolve_symmetry_config
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_callable, resolve_obs_groups, resolve_optimizer


class PPO:
    """Proximal Policy Optimization algorithm.

    Reference:
        - Schulman et al. "Proximal policy optimization algorithms." arXiv preprint arXiv:1707.06347 (2017).
    """

    actor: MLPModel
    """The actor model."""

    critic: MLPModel
    """The critic model."""

    def __init__(
        self,
        actor: MLPModel,
        critic: MLPModel,
        storage: RolloutStorage,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.01,
        bound_loss_coef: float = 0,
        residual_loss_coef: float = 0.0,
        residual_loss_joint_only: bool = True,
        learning_rate: float = 0.001,
        max_grad_norm: float = 1.0,
        optimizer: str = "adam",
        use_clipped_value_loss: bool = True,
        schedule: str = "adaptive",
        desired_kl: float = 0.01,
        normalize_advantage_per_mini_batch: bool = False,
        device: str = "cpu",
        # RND parameters
        rnd_cfg: dict | None = None,
        # Symmetry parameters
        symmetry_cfg: dict | None = None,
        # Distributed training parameters
        multi_gpu_cfg: dict | None = None,
    ) -> None:
        """Initialize the algorithm with models, storage, and optimization settings."""
        # Device-related parameters
        self.device = device
        self.is_multi_gpu = multi_gpu_cfg is not None

        # Multi-GPU parameters
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        # RND components
        if rnd_cfg:
            # Extract parameters used in ppo
            rnd_lr = rnd_cfg.pop("learning_rate", 1e-3)
            # Create RND module
            self.rnd = RandomNetworkDistillation(device=self.device, **rnd_cfg)
            # Create RND optimizer
            params = self.rnd.predictor.parameters()
            self.rnd_optimizer = optim.Adam(params, lr=rnd_lr)
        else:
            self.rnd = None
            self.rnd_optimizer = None

        # Symmetry components
        if symmetry_cfg is not None:
            # Check if symmetry is enabled
            use_symmetry = symmetry_cfg["use_data_augmentation"] or symmetry_cfg["use_mirror_loss"]
            # Print that we are not using symmetry
            if not use_symmetry:
                print("Symmetry not used for learning. We will use it for logging instead.")
            # Resolve the data augmentation function (supports string names or direct callables)
            symmetry_cfg["data_augmentation_func"] = resolve_callable(symmetry_cfg["data_augmentation_func"])
            # Check valid configuration
            if not callable(symmetry_cfg["data_augmentation_func"]):
                raise ValueError(
                    f"Symmetry configuration exists but the function is not callable: "
                    f"{symmetry_cfg['data_augmentation_func']}"
                )
            # Check if the policy is compatible with symmetry
            if actor.is_recurrent or critic.is_recurrent:
                raise ValueError("Symmetry augmentation is not supported for recurrent policies.")
            # Store symmetry configuration
            self.symmetry = symmetry_cfg
        else:
            self.symmetry = None

        # PPO components
        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device)

        # Create the optimizer
        self.optimizer = resolve_optimizer(optimizer)(
            chain(self.actor.parameters(), self.critic.parameters()), lr=learning_rate
        )  # type: ignore

        # Add storage
        self.storage = storage
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.bound_loss_coef = bound_loss_coef
        self.residual_loss_coef = residual_loss_coef
        self.residual_loss_joint_only = residual_loss_joint_only
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch

    def act(self, obs: TensorDict) -> torch.Tensor:
        """Sample actions and store transition data."""
        # Record the hidden states for recurrent policies
        self.transition.hidden_states = (self.actor.get_hidden_state(), self.critic.get_hidden_state())
        # Compute the actions and values
        self.transition.actions = self.actor(obs, stochastic_output=True).detach()
        self.transition.values = self.critic(obs).detach()
        self.transition.actions_log_prob = self.actor.get_output_log_prob(self.transition.actions).detach()  # type: ignore
        self.transition.distribution_params = tuple(p.detach() for p in self.actor.output_distribution_params)
        # Record observations before env.step()
        self.transition.observations = obs
        if _partner.PATH:
            # ADAPT_RALLY_PARTNER (partner.py): the frozen partner plays the other stroke's balls. The
            # transition keeps this policy's own sample (its log-prob stays finite); the step gets no
            # advantage in compute_returns.
            if getattr(self, "_partner", None) is None:
                self._partner = _partner.Partner(_partner.PATH, self.device)
                self._partner_masks = []
            m = _partner.Partner.partner_rows(obs)
            self._partner_now = m
            self._partner_masks.append(m.clone())
            return torch.where(m.unsqueeze(-1), self._partner(obs), self.transition.actions)  # type: ignore
        return self.transition.actions  # type: ignore

    @staticmethod
    def _gamma_discount_integral(gamma: float, dt: torch.Tensor) -> torch.Tensor:
        """``∫_0^dt γ^x dx``; equals ``dt`` when ``γ==1``."""
        if gamma >= 1.0 - 1e-8:
            return dt
        ln_g = math.log(gamma)
        return (torch.pow(gamma, dt) - 1.0) / ln_g

    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> None:
        """Record one environment step and update the normalizers."""
        # Update the normalizers. ADAPT_RALLY_FREEZE_ACTOR_NORM=1 keeps the actor's as loaded: a
        # distilled student was fit on its init's statistics, and refitting them moves its inputs
        # (a backhand-only init has the stroke column at mean 1, std 0; refit on the mixed rally
        # it went to std 0.14 and the student's forehand went from 96% touched to 0).
        if os.environ.get("ADAPT_RALLY_FREEZE_ACTOR_NORM", "0") != "1":
            if _partner.PATH:
                # Fit on this policy's own rows only: its stroke column was fit at 1 (std 0) on
                # backhands alone, and the partner's rows would move it under the backhands.
                own = ~_partner.Partner.partner_rows(obs)
                if bool(own.any()):
                    self.actor.update_normalization(obs[own])
            else:
                self.actor.update_normalization(obs)
        self.critic.update_normalization(obs)
        if self.rnd:
            self.rnd.update_normalization(obs)

        # Record the rewards and dones
        # Note: We clone here because later on we bootstrap the rewards based on timeouts
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones

        if "gae_step_scale" in extras:
            self.transition.gae_step_scale = extras["gae_step_scale"].to(self.device)
            #print(self.transition.gae_step_scale)
        else:
            self.transition.gae_step_scale = None

        # Compute the intrinsic rewards and add to extrinsic rewards
        if self.rnd:
            # Compute the intrinsic rewards
            self.intrinsic_rewards = self.rnd.get_intrinsic_reward(obs)
            # Add intrinsic rewards to extrinsic rewards
            self.transition.rewards += self.intrinsic_rewards

        # Bootstrapping on time outs
        if "time_outs" in extras:
            to = extras["time_outs"].unsqueeze(1).to(self.device)  # type: ignore[union-attr]
            if self.transition.gae_step_scale is not None:
                g = self.gamma ** self.transition.gae_step_scale
                self.transition.rewards += torch.squeeze(
                    g * self.transition.values * to,  # type: ignore[operator]
                    1,
                )
            else:
                self.transition.rewards += self.gamma * torch.squeeze(
                    self.transition.values * to,  # type: ignore[operator]
                    1,
                )

        # Record the transition
        self.storage.add_transition(self.transition)
        self.transition.clear()
        self.actor.reset(dones)
        self.critic.reset(dones)

    def compute_returns(self, obs: TensorDict) -> None:
        """Compute return and advantage targets from stored transitions."""
        st = self.storage
        # Compute value for the last step
        last_values = self.critic(obs).detach()
        # Parametric GAE when motion timeline step varies (``gae_step_scale`` ≠ 1).
        use_parametric = bool(torch.any(torch.abs(st.gae_step_scale - 1.0) > 1e-5).item())
        advantage = 0
        for step in reversed(range(st.num_transitions_per_env)):
            # If we are at the last step, bootstrap the return value
            next_values = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
            # 1 if we are not in a terminal state, 0 otherwise
            next_is_not_terminal = 1.0 - st.dones[step].float()
            if use_parametric:
                # ``gae_step_scale`` == normalized_timestep Δ; δ = (∫_0^Δ γ^x dx) r + γ^Δ V' - V
                s = st.gae_step_scale[step]
                
                reward_coef = self._gamma_discount_integral(self.gamma, s)
                #print(s[0],reward_coef[0])
                gamma_s = self.gamma**s
                lam_s = self.lam**s
            else:
                reward_coef = 1.0
                gamma_s = self.gamma
                lam_s = self.lam
            delta = (
                reward_coef * st.rewards[step]
                + next_is_not_terminal * gamma_s * next_values
                - st.values[step]
            )
            advantage = delta + next_is_not_terminal * gamma_s * lam_s * advantage
            # Return: R_t = A(s_t, a_t) + V(s_t)
            st.returns[step] = advantage + st.values[step]
        # Compute the advantages
        st.advantages = st.returns - st.values
        # Normalize the advantages if per minibatch normalization is not used
        if _partner.PATH and getattr(self, "_partner_masks", None):
            # The partner's steps (partner.py): no advantage, and out of the normalization.
            pm = torch.stack(self._partner_masks[-st.num_transitions_per_env:]).unsqueeze(-1).to(st.advantages.device)
            self._partner_masks = []
            self.partner_share = float(pm.float().mean().item())
            own = ~pm
            if not self.normalize_advantage_per_mini_batch and bool(own.any()):
                a_own = st.advantages[own]
                st.advantages = (st.advantages - a_own.mean()) / (a_own.std() + 1e-3)
            st.advantages = torch.where(pm, torch.zeros_like(st.advantages), st.advantages)
        elif not self.normalize_advantage_per_mini_batch:
            st.advantages = (st.advantages - st.advantages.mean()) / (st.advantages.std() + 1e-3)

    def update(self) -> dict[str, float]:
        """Run optimization epochs over stored batches and return mean losses."""
        def _grad_norm(parameters) -> float:
            total = 0.0
            for p in parameters:
                if p.grad is None:
                    continue
                g = p.grad.detach()
                total += float(torch.sum(g * g).item())
            return total ** 0.5

        def _log_nonfinite_obs_indices(obs: TensorDict | torch.Tensor, mb_idx: int) -> None:
            found_nonfinite = False

            def _check_tensor(name: str, t: torch.Tensor) -> None:
                nonlocal found_nonfinite
                if t.numel() == 0:
                    return
                mask_all = ~torch.isfinite(t)
                if not torch.any(mask_all):
                    return
                found_nonfinite = True
                if t.ndim == 0:
                    print(f"[PPO-DBG] mb={mb_idx} non-finite obs in '{name}': scalar")
                    return
                flat = mask_all.reshape(t.shape[0], -1)
                bad_idx = torch.nonzero(flat.any(dim=1), as_tuple=False).squeeze(-1)
                if bad_idx.numel() > 0:
                    show = bad_idx[:32].detach().cpu().tolist()
                    print(
                        f"[PPO-DBG] mb={mb_idx} non-finite obs in '{name}', "
                        f"indices={show}, count={int(bad_idx.numel())}"
                    )

            def _walk(prefix: str, obj) -> None:
                if isinstance(obj, torch.Tensor):
                    _check_tensor(prefix, obj)
                    return
                if isinstance(obj, TensorDict):
                    for k, v in obj.items():
                        key = f"{prefix}.{k}" if prefix else str(k)
                        _walk(key, v)
                    return
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        key = f"{prefix}.{k}" if prefix else str(k)
                        _walk(key, v)

            _walk("obs", obs)
            if not found_nonfinite:
                print(f"[PPO-DBG] mb={mb_idx} obs all finite")

        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        mini_batch_idx = 0
        # ADAPT_RALLY_LR_MIN: the adaptive schedule's floor (default 1e-5). A distilled student fine-tuned at
        # 1e-5 had a mean KL above twice the target on every minibatch from the first unfrozen update on
        # (fb_ft_a / fb_ft_nodt_a: the rate sat at the floor for 500+ iterations, the surrogate went
        # positive and the backhand fell from 33% to 7% landed within ~12 updates): the floor, not the
        # target, set the step.
        lr_min = float(os.environ.get("ADAPT_RALLY_LR_MIN", "1e-5"))
        kl_sum, kl_n = 0.0, 0
        # RND loss
        mean_rnd_loss = 0 if self.rnd else None
        # Symmetry loss
        mean_symmetry_loss = 0 if self.symmetry else None
        # Bound loss
        mean_bound_loss = 0 if self.bound_loss_coef > 0 else None
        # Residual loss (uses residual cached in actor ``forward``, no extra forward pass)
        _use_residual_loss = self.residual_loss_coef > 0 and callable(
            getattr(self.actor, "consume_last_residual_action", None)
        )
        if self.residual_loss_coef > 0 and not _use_residual_loss:
            print(
                "[PPO] residual_loss_coef > 0 but actor has no consume_last_residual_action; "
                "residual loss disabled."
            )
        mean_residual_loss = 0 if _use_residual_loss else None

        # Get mini batch generator
        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        # Iterate over batches
        for batch in generator:
            mini_batch_idx += 1
            original_batch_size = batch.observations.batch_size[0]
            if self.gpu_global_rank == 0:
                _log_nonfinite_obs_indices(batch.observations, mini_batch_idx)

            # Check if we should normalize advantages per mini batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-3)  # type: ignore

            # Perform symmetric augmentation
            if self.symmetry and self.symmetry["use_data_augmentation"]:
                # Augmentation using symmetry
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                # Returned shape: [batch_size * num_aug, ...]
                batch.observations, batch.actions = data_augmentation_func(
                    env=self.symmetry["_env"],
                    obs=batch.observations,
                    actions=batch.actions,
                )
                # Compute number of augmentations per sample
                num_aug = int(batch.observations.batch_size[0] / original_batch_size)
                # Repeat the rest of the batch
                batch.old_actions_log_prob = batch.old_actions_log_prob.repeat(num_aug, 1)
                batch.values = batch.values.repeat(num_aug, 1)
                batch.advantages = batch.advantages.repeat(num_aug, 1)
                batch.returns = batch.returns.repeat(num_aug, 1)

            # Recompute actions log prob and entropy for current batch of transitions
            # Note: We need to do this because we updated the policy with the new parameters
            self.actor(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[0],
                stochastic_output=True,
            )
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)  # type: ignore
            if _use_residual_loss:
                cached_residual = self.actor.consume_last_residual_action(  # type: ignore[attr-defined]
                    joint_only=self.residual_loss_joint_only,
                )
            else:
                cached_residual = None
            values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
            # Note: We only keep the distribution parameters and entropy of the first augmentation (the original one)
            distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
            entropy = self.actor.output_entropy[:original_batch_size]

            # Compute KL divergence and adapt the learning rate
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)  # type: ignore
                    kl_mean = torch.mean(kl)

                    # Reduce the KL divergence across all GPUs
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    # Update the learning rate only on the main process
                    if self.gpu_global_rank == 0:
                        kl_sum += float(kl_mean); kl_n += 1
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(lr_min, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    # Update the learning rate for all GPUs
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    # Update the learning rate for all parameter groups
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # Surrogate loss
            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))  # type: ignore
            surrogate = -torch.squeeze(batch.advantages) * ratio  # type: ignore
            surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(  # type: ignore
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
            # surrogate_loss = surrogate_clipped.mean()
            # Rally runner (ADAPT_RALLY_RUNNER, mjlab/tasks/rally/runner.py): where the goal policy
            # drove the step the action taken was not this policy's, so it is left out.
            own = None
            if "runner_on" in batch.observations.keys():
                own = 1.0 - batch.observations["runner_on"][:original_batch_size].reshape(-1)
                own = own.repeat(surrogate.numel() // own.numel())
                surrogate_loss = (torch.max(surrogate, surrogate_clipped).reshape(-1) * own).sum() / own.sum().clamp(min=1.0)
            gate_mask = None
            if own is not None and os.environ.get("ADAPT_RALLY_RUNNER_GATE"):
                # The runner's gate (last action, runner.py): on the runner's steps that was the one action
                # of this policy's that counted, elsewhere all but it. Per action, from the stored means/stds.
                o = own[:original_batch_size].view(-1, 1)
                acts = batch.actions[:original_batch_size]
                gate_mask = torch.cat([o.expand(-1, acts.shape[-1] - 1), 1.0 - o], dim=-1)
                old_dist = torch.distributions.Normal(*(p[:original_batch_size] for p in batch.old_distribution_params))
                new_dist = torch.distributions.Normal(*distribution_params)
                ratio = torch.exp(((new_dist.log_prob(acts) - old_dist.log_prob(acts)) * gate_mask).sum(-1))
                adv = torch.squeeze(batch.advantages)[:original_batch_size]
                surrogate_loss = torch.max(-adv * ratio, -adv * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)).mean()

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            if gate_mask is not None:
                ent = (entropy * gate_mask).sum() / gate_mask.sum().clamp(min=1.0)
            elif own is None:
                ent = entropy.mean()
            else:
                o = own[:entropy.shape[0]].view(-1, *([1] * (entropy.dim() - 1)))
                ent = (entropy * o).sum() / (o.sum() * entropy[0].numel()).clamp(min=1.0)
            dual = getattr(self, "_dual_teacher", None)
            if dual is not None and dual.updates < dual.n_fixed:
                # Imitation only while the dual teacher's fixed-rate phase lasts (dual_teacher.py):
                # PPO on the inherited critic's advantages wrecked the run at 3e-4 (v51a, falls
                # 0.2 -> 22 an iteration in one update); the critic learns meanwhile.
                surrogate_loss, ent = surrogate_loss * 0.0, ent * 0.0
            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * ent

            # Bound loss
            if self.bound_loss_coef > 0:
                soft_bound = 1
                mu_batch = self.actor.output_mean
                mu_loss_high = torch.clamp_min(mu_batch - soft_bound, 0.0) ** 2
                mu_loss_low = torch.clamp_max(mu_batch + soft_bound, 0.0) ** 2
                # import ipdb; ipdb.set_trace()
                bound_loss = (mu_loss_high + mu_loss_low).sum(axis=-1).mean() * self.bound_loss_coef
                loss += bound_loss

            # Teacher regularisation (ADAPT_RALLY_TEACHER_REG, teacher_reg.py), if set up.
            treg = getattr(self, "_teacher_reg", None)
            if treg is not None:
                obs_flat = torch.cat([batch.observations[g] for g in self.actor.obs_groups], dim=-1)[:original_batch_size]
                loss = loss + treg.loss(obs_flat, self.actor.output_mean[:original_batch_size])

            # Leg teacher (ADAPT_RALLY_LEG_TEACHER, mjlab/tasks/rally/leg_teacher.py): the env puts
            # [target, weight] over the action vector in the "leg_teacher" group; mean squared error
            # of the actor's mean on the weighted (leg, running) outputs.
            lt_lam = getattr(self, "_leg_teacher_lam", 0.0)
            if lt_lam > 0.0 and "leg_teacher" in batch.observations.keys():
                lt = batch.observations["leg_teacher"][:original_batch_size]
                na = lt.shape[-1] // 2
                lt_w = lt[:, na:]
                lt_err = (lt_w * (self.actor.output_mean[:original_batch_size] - lt[:, :na]).pow(2)).sum() / lt_w.sum().clamp(min=1.0)
                loss = loss + lt_lam * lt_err
                self._leg_teacher_stats = (lt_err.item(), (lt_w.sum(-1) > 0).float().mean().item())

            # Dual teacher (ADAPT_RALLY_DUAL_TEACHER, dual_teacher.py): the goal policy while running,
            # the rally policy elsewhere.
            dual = getattr(self, "_dual_teacher", None)
            if dual is not None:
                loss = loss + dual.loss(batch.observations, self.actor.output_mean[:original_batch_size])

            # Residual loss: penalize raw residual head toward zero (from forward cache).
            if cached_residual is not None:
                residual_loss = cached_residual.pow(2).mean() * self.residual_loss_coef
                loss += residual_loss

            # Symmetry loss
            if self.symmetry:
                # Obtain the symmetric actions
                # Note: If we did augmentation before then we don't need to augment again
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    batch.observations, _ = data_augmentation_func(
                        obs=batch.observations, actions=None, env=self.symmetry["_env"]
                    )

                # Actions predicted by the actor for symmetrically-augmented observations
                mean_actions = self.actor(batch.observations.detach().clone())

                # Compute the symmetrically augmented actions
                # Note: We are assuming the first augmentation is the original one. We do not use the batch.actions from
                # earlier since that action was sampled from the distribution. However, the symmetry loss is computed
                # using the mean of the distribution.
                action_mean_orig = mean_actions[:original_batch_size]
                _, actions_mean_symm = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"]
                )

                # Compute the loss
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions[original_batch_size:], actions_mean_symm.detach()[original_batch_size:]
                )
                # Add the loss to the total loss
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            # RND loss
            if self.rnd:
                # Extract the rnd_state
                with torch.no_grad():
                    rnd_state = self.rnd.get_rnd_state(batch.observations[:original_batch_size])  # type: ignore
                    rnd_state = self.rnd.state_normalizer(rnd_state)
                # Predict the embedding and the target
                predicted_embedding = self.rnd.predictor(rnd_state)
                target_embedding = self.rnd.target(rnd_state).detach()
                # Compute the loss as the mean squared error
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)

            # Compute the gradients for PPO
            self.optimizer.zero_grad()
            loss.backward()
            # Compute the gradients for RND
            if self.rnd:
                self.rnd_optimizer.zero_grad()
                rnd_loss.backward()

            # # High-frequency debug logs: every mini-batch.
            # if self.gpu_global_rank == 0:
            #     ratio_det = ratio.detach()
            #     adv_det = torch.squeeze(batch.advantages).detach()  # type: ignore[arg-type]
            #     actor_gn = _grad_norm(self.actor.parameters())
            #     critic_gn = _grad_norm(self.critic.parameters())
            #     rnd_gn = _grad_norm(self.rnd.predictor.parameters()) if self.rnd else 0.0
            #     print(
            #         "[PPO-DBG] "
            #         f"mb={mini_batch_idx} "
            #         f"loss={float(loss.detach().cpu().item()):.6f} "
            #         f"sur={float(surrogate_loss.detach().cpu().item()):.6f} "
            #         f"val={float(value_loss.detach().cpu().item()):.6f} "
            #         f"ent={float(entropy.mean().detach().cpu().item()):.6f} "
            #         f"ratio[min,max]=({float(ratio_det.min().cpu().item()):.6f},{float(ratio_det.max().cpu().item()):.6f}) "
            #         f"adv[min,max]=({float(adv_det.min().cpu().item()):.6f},{float(adv_det.max().cpu().item()):.6f}) "
            #         f"grad(actor,critic,rnd)=({actor_gn:.6f},{critic_gn:.6f},{rnd_gn:.6f})"
            #     )

            # Collect gradients from all GPUs
            if self.is_multi_gpu:
                self.reduce_parameters()

            # Apply the gradients for PPO
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            # Apply the gradients for RND
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            # Store the losses
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            # RND loss
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            # Symmetry loss
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()
            if mean_bound_loss is not None:
                mean_bound_loss += bound_loss.item()
            if mean_residual_loss is not None and cached_residual is not None:
                mean_residual_loss += residual_loss.item()

        # Divide the losses by the number of updates
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates
        if mean_bound_loss is not None:
            mean_bound_loss /= num_updates
        if mean_residual_loss is not None:
            mean_residual_loss /= num_updates

        # Clear the storage
        self.storage.clear()

        # Construct the loss dictionary
        loss_dict = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
        }
        if kl_n:
            loss_dict["kl"] = kl_sum / kl_n
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss
        if self.bound_loss_coef > 0:
            loss_dict['bound'] = mean_bound_loss
        if mean_residual_loss is not None:
            loss_dict['residual'] = mean_residual_loss

        return loss_dict

    def train_mode(self) -> None:
        """Set train mode for learnable models."""
        self.actor.train()
        self.critic.train()
        if self.rnd:
            self.rnd.train()

    def eval_mode(self) -> None:
        """Set evaluation mode for learnable models."""
        self.actor.eval()
        self.critic.eval()
        if self.rnd:
            self.rnd.eval()

    def save(self) -> dict:
        """Return a dict of all models for saving."""
        saved_dict = {
            "actor_state_dict": self.actor.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }
        if self.rnd:
            saved_dict["rnd_state_dict"] = self.rnd.state_dict()
            saved_dict["rnd_optimizer_state_dict"] = self.rnd_optimizer.state_dict()
        return saved_dict

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        """Load specified models from a saved dict."""
        # If no load_cfg is provided, load all models and states
        if load_cfg is None:
            load_cfg = {
                "actor": True,
                "critic": True,
                "optimizer": True,
                "iteration": True,
                "rnd": True,
            }

        # Load the specified models
        if load_cfg.get("actor"):
            self.actor.load_state_dict(loaded_dict["actor_state_dict"], strict=strict)
        if load_cfg.get("critic"):
            self.critic.load_state_dict(loaded_dict["critic_state_dict"], strict=strict)
        if load_cfg.get("optimizer"):
            # A checkpoint may legitimately arrive without one: widening a
            # policy to a larger action space leaves the old optimizer moments
            # the wrong shape, and they are cheaper to rebuild over a few
            # hundred iterations than to migrate. Carry on with fresh moments
            # rather than refusing to load the weights.
            if "optimizer_state_dict" in loaded_dict:
                self.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
            else:
                print("[INFO] checkpoint has no optimizer state; starting fresh")
        if load_cfg.get("rnd") and self.rnd:
            self.rnd.load_state_dict(loaded_dict["rnd_state_dict"], strict=strict)
            self.rnd_optimizer.load_state_dict(loaded_dict["rnd_optimizer_state_dict"])
        return load_cfg.get("iteration", False)

    def get_policy(self) -> MLPModel:
        """Get the policy model."""
        return self.actor

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> PPO:
        """Construct the PPO algorithm."""
        # Resolve class callables
        alg_class: type[PPO] = resolve_callable(cfg["algorithm"].pop("class_name"))  # type: ignore
        actor_cfg = dict(cfg["actor"])
        critic_cfg = dict(cfg["critic"])
        actor_class: type[MLPModel] = resolve_callable(actor_cfg.pop("class_name"))  # type: ignore
        critic_class: type[MLPModel] = resolve_callable(critic_cfg.pop("class_name"))  # type: ignore
        actor_custom_cfg = actor_cfg.pop("custom_cfg", {}) or {}
        critic_custom_cfg = critic_cfg.pop("custom_cfg", {}) or {}

        # Resolve observation groups
        default_sets = ["actor", "critic"]
        if "rnd_cfg" in cfg["algorithm"] and cfg["algorithm"]["rnd_cfg"] is not None:
            default_sets.append("rnd_state")
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], default_sets)

        # Resolve RND config if used
        cfg["algorithm"] = resolve_rnd_config(cfg["algorithm"], obs, cfg["obs_groups"], env)

        # Resolve symmetry config if used
        cfg["algorithm"] = resolve_symmetry_config(cfg["algorithm"], env)

        # Initialize the policy
        actor: MLPModel = actor_class(
            obs,
            cfg["obs_groups"],
            "actor",
            env.num_actions,
            **actor_cfg,
            **actor_custom_cfg,
        ).to(device)
        print(f"Actor Model: {actor}")
        if cfg["algorithm"].pop("share_cnn_encoders", None):  # Share CNN encoders between actor and critic
            critic_cfg["cnns"] = actor.cnns  # type: ignore
        critic: MLPModel = critic_class(
            obs,
            cfg["obs_groups"],
            "critic",
            1,
            **critic_cfg,
            **critic_custom_cfg,
        ).to(device)
        print(f"Critic Model: {critic}")

        # Initialize the storage
        storage = RolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], device)

        # Remove AMP-only fields: they live in the shared PPO cfg dataclass, and plain PPO
        # rejects keyword arguments it does not know. By prefix rather than by list - a
        # list here went stale when three amp_ fields were added, and every non-AMP run,
        # the Stage 1 tracker and the rally task among them, failed to start.
        for k in [k for k in cfg["algorithm"] if k.startswith("amp_")]:
            cfg["algorithm"].pop(k)

        # Initialize the algorithm
        alg: PPO = alg_class(actor, critic, storage, device=device, **cfg["algorithm"], multi_gpu_cfg=cfg["multi_gpu"])

        return alg

    def broadcast_parameters(self) -> None:
        """Broadcast model parameters to all GPUs."""
        # Obtain the model parameters on current GPU
        model_params = [self.actor.state_dict(), self.critic.state_dict()]
        if self.rnd:
            model_params.append(self.rnd.predictor.state_dict())
        # Broadcast the model parameters
        torch.distributed.broadcast_object_list(model_params, src=0)
        # Load the model parameters on all GPUs from source GPU
        self.actor.load_state_dict(model_params[0])
        self.critic.load_state_dict(model_params[1])
        if self.rnd:
            self.rnd.predictor.load_state_dict(model_params[2])

    def reduce_parameters(self) -> None:
        """Collect gradients from all GPUs and average them.

        This function is called after the backward pass to synchronize the gradients across all GPUs.
        """
        # Create a tensor to store the gradients
        all_params = chain(self.actor.parameters(), self.critic.parameters())
        if self.rnd:
            all_params = chain(all_params, self.rnd.parameters())
        all_params = list(all_params)
        grads = [param.grad.view(-1) for param in all_params if param.grad is not None]
        all_grads = torch.cat(grads)
        # Average the gradients across all GPUs
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size
        # Update the gradients for all parameters with the reduced gradients
        offset = 0
        for param in all_params:
            if param.grad is not None:
                numel = param.numel()
                # Copy data back from shared buffer
                param.grad.data.copy_(all_grads[offset : offset + numel].view_as(param.grad.data))
                # Update the offset for the next parameter
                offset += numel
