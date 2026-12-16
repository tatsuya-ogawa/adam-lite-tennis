from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.optim as optim
from tensordict import TensorDict

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.env import VecEnv
from rsl_rl.extensions import resolve_rnd_config, resolve_symmetry_config
from rsl_rl.models import MLPModel
from rsl_rl.modules import Discriminator
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_callable, resolve_obs_groups, resolve_optimizer


class _AmpChannel:
    """A second discriminator with its own observation group, history, replay buffer, expert
    sampler and optimiser; the frame count, gate, penalties and rates are the first one's.
    Added to the reward next to the first, never blended with it."""

    def __init__(self, disc: Discriminator, obs_group: str, coef: float, num_frames: int, buffer_size: int,
                 batch_size: int, grad_pen: float, loss_coef: float, lr: float, lr_ratio: float, interval: int,
                 updates: int, prefix: str = "amp_legs") -> None:
        self.disc, self.obs_group, self.coef = disc, obs_group, float(coef)
        self.prefix = prefix
        self.num_frames, self.buffer_size, self.batch_size = num_frames, int(buffer_size), int(batch_size)
        self.grad_pen, self.loss_coef, self.lr_ratio = float(grad_pen), float(loss_coef), float(lr_ratio)
        self.interval, self.updates = max(1, int(interval)), int(updates)
        self.opt = optim.Adam(
            [{"params": disc.trunk.parameters(), "weight_decay": 1.0e-3},
             {"params": disc.amp_linear.parameters(), "weight_decay": 1.0e-2}], lr=lr)
        self.hist: torch.Tensor | None = None
        self.filled = 0
        self.rb: torch.Tensor | None = None
        self.rb_step = 0
        self.rb_n = 0
        self.sampler: Callable[[int], torch.Tensor | None] | None = None
        self.count = 0
        self.last = {f"{prefix}_{k}": 0.0 for k in ("loss", "grad_pen", "policy_pred", "expert_pred")}
        self.r_sum = 0.0
        self.r_n = 0

    def step(self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, gate: torch.Tensor | None,
             scale: torch.Tensor | None = None) -> torch.Tensor:
        if self.obs_group not in obs.keys():
            return rewards
        x = obs[self.obs_group]
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if self.hist is None or self.hist.shape[1] != x.shape[0] or self.hist.shape[2] != x.shape[1]:
            self.hist = x.detach().clone().unsqueeze(0).repeat(self.num_frames, 1, 1)
            self.filled = 1
        else:
            self.hist[:-1] = self.hist[1:].clone()
            self.hist[-1] = x.detach()
            self.filled = min(self.filled + 1, self.num_frames)
        if self.filled >= self.num_frames:
            seq = self.hist.permute(1, 0, 2).reshape(x.shape[0], -1)
            r, _ = self.disc.predict_amp_reward(seq, rewards)
            self.r_sum += float(r.mean().item())
            self.r_n += 1
            g = torch.ones_like(r) if gate is None else gate
            rewards = rewards + self.coef * g * (r if scale is None else r * scale)
            keep = g > 0.5
            if bool(keep.any()):
                self._insert(seq.detach()[keep])
        if dones.numel() > 0:
            m = dones.view(-1).to(dtype=torch.bool)
            if torch.any(m):
                self.hist[:, m] = x.detach()[m].unsqueeze(0).repeat(self.num_frames, 1, 1)
        return rewards

    def _insert(self, seqs: torch.Tensor) -> None:
        n = int(seqs.shape[0])
        if self.rb is None:
            self.rb = torch.zeros(self.buffer_size, seqs.shape[-1], device=seqs.device, dtype=seqs.dtype)
        idx = (self.rb_step + torch.arange(n, device=seqs.device)) % self.buffer_size
        self.rb[idx] = seqs
        self.rb_n = min(self.buffer_size, self.rb_n + n)
        self.rb_step = (self.rb_step + n) % self.buffer_size

    def update(self, policy_lr: float) -> dict[str, float]:
        self.count += 1
        if self.updates <= 0 or (self.count - 1) % self.interval != 0:
            return dict(self.last)
        tot = {k: 0.0 for k in self.last}
        num = 0
        for _ in range(self.updates):
            if self.rb is None or self.rb_n == 0 or self.sampler is None:
                break
            pol = self.rb[torch.randint(0, self.rb_n, (min(self.batch_size, self.rb_n),), device=self.rb.device)]
            exp = self.sampler(self.batch_size)
            if exp is None:
                break
            pd, ed = self.disc(pol), self.disc(exp)
            amp_loss = 0.5 * (torch.nn.functional.mse_loss(ed, torch.ones_like(ed))
                              + torch.nn.functional.mse_loss(pd, -torch.ones_like(pd)))
            gp = self.disc.compute_grad_pen(exp, lambda_=self.grad_pen)
            if self.lr_ratio > 0.0:
                for g in self.opt.param_groups:
                    g["lr"] = self.lr_ratio * policy_lr
            self.opt.zero_grad()
            (self.loss_coef * (amp_loss + gp)).backward()
            self.opt.step()
            p_ = self.prefix
            tot[f"{p_}_loss"] += float(amp_loss.item()); tot[f"{p_}_grad_pen"] += float(gp.item())
            tot[f"{p_}_policy_pred"] += float(pd.mean().item()); tot[f"{p_}_expert_pred"] += float(ed.mean().item())
            num += 1
        if num:
            self.last = {k: v / num for k, v in tot.items()}
        return dict(self.last)

    def pop_reward(self) -> float:
        r = self.r_sum / self.r_n if self.r_n else 0.0
        self.r_sum, self.r_n = 0.0, 0
        return r


class AMPPPO(PPO):
    """PPO + AMP reward/discriminator (adapted to current rsl_rl framework)."""

    def __init__(
        self,
        actor: MLPModel,
        critic: MLPModel,
        storage: RolloutStorage,
        discriminator: Discriminator,
        amp_reward_coef: float = 1.0,
        amp_loss_coef: float = 1.0,
        amp_grad_pen_coef: float = 10.0,
        amp_obs_group: str = "amp",
        amp_buffer_size: int = 100000,
        amp_discriminator_batch_size: int = 4096,
        amp_discriminator_updates: int = 1,
        amp_task_reward_lerp: float = 0.0,
        amp_num_frames: int = 1,
        amp_learning_rate: float = 0.0,
        amp_discriminator_interval: int = 1,
        amp_lr_ratio: float = 0.0,
        amp_legs_obs_group: str = "",
        amp_legs_reward_coef: float = 0.0,
        amp_legs_hidden_dims=None,
        legs_discriminator: Discriminator | None = None,
        ready_discriminator: Discriminator | None = None,
        **kwargs,
    ) -> None:
        super().__init__(actor=actor, critic=critic, storage=storage, **kwargs)
        self.discriminator = discriminator.to(self.device)
        self.amp_reward_coef = float(amp_reward_coef)
        self.amp_loss_coef = float(amp_loss_coef)
        self.amp_grad_pen_coef = float(amp_grad_pen_coef)
        self.amp_obs_group = amp_obs_group
        self.amp_discriminator_batch_size = int(amp_discriminator_batch_size)
        self.amp_discriminator_updates = int(amp_discriminator_updates)
        self.amp_task_reward_lerp = float(amp_task_reward_lerp)
        self.amp_num_frames = max(1, int(amp_num_frames))
        # Zero means follow PPO's. PPO's is on an adaptive KL schedule, which is
        # tuned for the policy and has no reason to suit the discriminator.
        self.amp_learning_rate = float(amp_learning_rate)
        # How many policy updates pass between discriminator updates. Lowering
        # the rate was not enough - 5e-4, 1e-4 and 5e-5 all ended with the
        # discriminator ahead and the style reward falling through training,
        # because the policy was chasing a target that moved every iteration.
        # Freezing a trained discriminator entirely let the policy climb from
        # 0.37 to 0.55 and close half the elbow gap in 400 iterations, which
        # says the mechanics are sound and only the race was lost. An interval
        # keeps the discriminator current while holding the reward still long
        # enough for PPO to act on it.
        # A fraction of whatever the policy's rate currently is, rather than a
        # number of its own. The policy's rate is on an adaptive schedule and
        # had fallen from 5e-4 to 1e-5 - its floor - over 36000 iterations,
        # which meant every fixed discriminator rate tried so far was faster
        # than the policy: 5e-4 by fifty times, 1e-4 by ten, 5e-5 by five. The
        # ratio holds the relationship the diagnosis actually named.
        self.amp_lr_ratio = float(amp_lr_ratio)
        self.amp_discriminator_interval = max(1, int(amp_discriminator_interval))
        self._amp_update_count = 0
        self._amp_last_disc_stats = {
            "amp_loss": 0.0, "amp_grad_pen": 0.0,
            "amp_policy_pred": 0.0, "amp_expert_pred": 0.0,
        }
        self._amp_obs_history: torch.Tensor | None = None
        self._amp_history_filled = 0
        self.amp_rewards: torch.Tensor | None = None
        self._amp_reward_running_sum = 0.0
        self._amp_reward_running_count = 0
        self._amp_buffer_size = int(amp_buffer_size)
        self._amp_rb_sequences: torch.Tensor | None = None
        self._amp_rb_step = 0
        self._amp_rb_num_samples = 0
        self._amp_expert_sampler: Callable[[int], torch.Tensor | None] | None = None
        self._disc_optimizer = optim.Adam(
            [
                {"params": self.discriminator.trunk.parameters(), "weight_decay": 1.0e-3},
                {"params": self.discriminator.amp_linear.parameters(), "weight_decay": 1.0e-2},
            ],
            lr=(self.amp_learning_rate if self.amp_learning_rate > 0.0 else self.learning_rate),
        )
        self.legs: _AmpChannel | None = None
        if legs_discriminator is not None and amp_legs_obs_group:
            self.legs = _AmpChannel(
                legs_discriminator.to(self.device), amp_legs_obs_group, amp_legs_reward_coef, self.amp_num_frames,
                amp_buffer_size, amp_discriminator_batch_size, amp_grad_pen_coef, amp_loss_coef,
                (self.amp_learning_rate if self.amp_learning_rate > 0.0 else self.learning_rate),
                amp_lr_ratio, amp_discriminator_interval, amp_discriminator_updates)
        # The third (ADAPT_RALLY_AMP_READY_MOTIONS, rally_env_cfg amp_ready_obs): the upper body between
        # strokes against the players' ready position, on its own gate (amp_ready_gate).
        self.ready: _AmpChannel | None = None
        if ready_discriminator is not None:
            import os as _os_r
            self.ready = _AmpChannel(
                ready_discriminator.to(self.device), "amp_ready_obs",
                float(_os_r.environ.get("ADAPT_RALLY_AMP_READY_COEF", "0.05")), self.amp_num_frames,
                amp_buffer_size, amp_discriminator_batch_size, amp_grad_pen_coef, amp_loss_coef,
                (self.amp_learning_rate if self.amp_learning_rate > 0.0 else self.learning_rate),
                amp_lr_ratio, amp_discriminator_interval, amp_discriminator_updates, prefix="amp_ready")

    def _get_amp_obs(self, obs: TensorDict) -> torch.Tensor | None:
        if self.amp_obs_group in obs.keys():
            amp_obs = obs[self.amp_obs_group]
            if amp_obs.ndim == 1:
                amp_obs = amp_obs.unsqueeze(0)
            return amp_obs
        return None

    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> None:
        amp_obs = self._get_amp_obs(obs)
        if amp_obs is not None:
            if (
                self._amp_obs_history is None
                or self._amp_obs_history.shape[1] != amp_obs.shape[0]
                or self._amp_obs_history.shape[2] != amp_obs.shape[1]
            ):
                self._amp_obs_history = amp_obs.detach().clone().unsqueeze(0).repeat(self.amp_num_frames, 1, 1)
                self._amp_history_filled = 1
            else:
                self._amp_obs_history[:-1] = self._amp_obs_history[1:].clone()
                self._amp_obs_history[-1] = amp_obs.detach()
                self._amp_history_filled = min(self._amp_history_filled + 1, self.amp_num_frames)

            if self._amp_history_filled >= self.amp_num_frames:
                amp_sequence = self._amp_obs_history.permute(1, 0, 2).reshape(amp_obs.shape[0], -1)
                amp_reward, _ = self.discriminator.predict_amp_reward(amp_sequence, rewards)
                self.amp_rewards = amp_reward.detach()
                # Handed back to the task, if it asks: the rally scales its landing payment by
                # the stroke's mean style (mdp.rally_reward, style_gate).
                sink = extras.get("amp_style_sink") if isinstance(extras, dict) else None
                if sink is not None:
                    sink.copy_(amp_reward.detach().reshape(-1).to(sink.dtype))
                self._amp_reward_running_sum += float(torch.mean(amp_reward).item())
                self._amp_reward_running_count += 1
                # A per-environment gate, if the task supplies one. Where it is
                # zero the blend collapses to the untouched task reward, so AMP
                # costs nothing in the phases it cannot score.
                gate = extras.get("amp_gate") if isinstance(extras, dict) else None
                if gate is None:
                    gate = torch.ones_like(amp_reward)
                else:
                    gate = gate.to(amp_reward.device).reshape(-1).float().clamp(0.0, 1.0)
                # Added, not blended. A blend takes the style reward's share out
                # of the task reward, and in a task whose reward is sparse and
                # concentrated - contact 2.5, landing 8.0, everything else
                # small - the share it takes is the contact itself. Gating it
                # to the swing made that worse, not better: it taxed the one
                # moment the task pays for. Over 800 iterations the task reward
                # fell 0.79 -> 0.27 and the style reward fell with it, so the
                # policy simply stopped swinging.
                #
                # Addition cannot do that. The style reward can only ever add,
                # so "swing" never becomes the cheaper option, and a zero gate
                # means no bonus rather than a discount.
                # A per-environment multiple of the coefficient, if the task supplies one
                # (ADAPT_RALLY_AMP_ADAPT: each stroke's weight following its landed rate).
                # It scales the reward only: which frames feed the discriminator stays the gate's.
                scale = extras.get("amp_scale") if isinstance(extras, dict) else None
                pm = getattr(self, "_partner_now", None)
                if pm is not None:
                    # ADAPT_RALLY_PARTNER (partner.py): the partner's strokes are neither paid nor fed.
                    gate = gate * (~pm).to(gate.device).float()
                pay = gate if scale is None else gate * scale.to(amp_reward.device).reshape(-1).float().clamp(min=0.0)
                rewards = rewards + self.amp_reward_coef * pay * amp_reward
                # The discriminator is fed the same slice it is paid on. Feeding
                # it the ungated stream would hand it the positioning frames,
                # where we lose on speed alone and it wins for free - and a
                # discriminator that wins everywhere returns a flat zero reward
                # with no gradient left in the phase we care about.
                keep = gate > 0.5
                if bool(keep.any()):
                    self._insert_amp_sequences(amp_sequence.detach()[keep])

            if self._amp_obs_history is not None and dones.numel() > 0:
                done_mask = dones.view(-1).to(dtype=torch.bool)
                if torch.any(done_mask):
                    done_obs = amp_obs.detach()[done_mask].unsqueeze(0).repeat(self.amp_num_frames, 1, 1)
                    self._amp_obs_history[:, done_mask] = done_obs
        sl = extras.get("stroke_landed") if isinstance(extras, dict) else None
        if sl is not None:
            self._stroke_landed_now = sl.detach().float().cpu().tolist()
        if self.legs is not None:
            # Its own gate when the task gives one (the whole approach), else the first's.
            g = (extras.get("amp_legs_gate", extras.get("amp_gate")) if isinstance(extras, dict) else None)
            if g is not None:
                g = g.to(rewards.device).reshape(-1).float().clamp(0.0, 1.0)
            pm = getattr(self, "_partner_now", None)
            if pm is not None:
                g = (torch.ones_like(rewards) if g is None else g) * (~pm).to(rewards.device).float()
            ls = extras.get("amp_legs_scale") if isinstance(extras, dict) else None
            rewards = self.legs.step(obs, rewards, dones, g, None if ls is None else ls.to(rewards.device).reshape(-1).float())
        if self.ready is not None:
            g = extras.get("amp_ready_gate") if isinstance(extras, dict) else None
            g = (torch.zeros_like(rewards) if g is None else g.to(rewards.device).reshape(-1).float().clamp(0.0, 1.0))
            pm = getattr(self, "_partner_now", None)
            if pm is not None:
                g = g * (~pm).to(rewards.device).float()
            rewards = self.ready.step(obs, rewards, dones, g)
        super().process_env_step(obs, rewards, dones, extras)

    def _insert_amp_sequences(self, sequences: torch.Tensor) -> None:
        num_rows = int(sequences.shape[0])
        if num_rows == 0:
            return
        if self._amp_rb_sequences is None:
            seq_dim = int(sequences.shape[-1])
            self._amp_rb_sequences = torch.zeros(
                self._amp_buffer_size, seq_dim, device=sequences.device, dtype=sequences.dtype
            )

        start_idx = self._amp_rb_step
        end_idx = start_idx + num_rows
        if end_idx > self._amp_buffer_size:
            first_len = self._amp_buffer_size - start_idx
            self._amp_rb_sequences[start_idx:self._amp_buffer_size] = sequences[:first_len]
            remain = end_idx - self._amp_buffer_size
            self._amp_rb_sequences[:remain] = sequences[first_len:]
        else:
            self._amp_rb_sequences[start_idx:end_idx] = sequences

        self._amp_rb_num_samples = min(self._amp_buffer_size, max(end_idx, self._amp_rb_num_samples))
        self._amp_rb_step = (self._amp_rb_step + num_rows) % self._amp_buffer_size

    def _sample_amp_sequences(self, batch_size: int) -> torch.Tensor | None:
        if self._amp_rb_sequences is None or int(self._amp_rb_num_samples) <= 0:
            return None
        n = int(self._amp_rb_num_samples)
        if n == 0:
            return None
        bs = min(int(batch_size), n)
        idx = torch.randint(0, n, (bs,), device=self._amp_rb_sequences.device)
        return self._amp_rb_sequences[idx]

    def set_amp_legs_expert_sampler(self, sampler: Callable[[int], torch.Tensor | None] | None) -> None:
        if self.legs is not None:
            self.legs.sampler = sampler

    def set_amp_expert_sampler(self, sampler: Callable[[int], torch.Tensor | None] | None) -> None:
        """Register expert sampler: batch_size -> (B, amp_dim * num_frames) or None."""
        self._amp_expert_sampler = sampler

    def _update_discriminator(self) -> dict[str, float]:
        if self.amp_discriminator_updates <= 0:
            return {"amp_loss": 0.0, "amp_grad_pen": 0.0, "amp_policy_pred": 0.0, "amp_expert_pred": 0.0}
        mean_amp_loss = 0.0
        mean_grad_pen = 0.0
        mean_policy_pred = 0.0
        mean_expert_pred = 0.0
        num = 0
        self._amp_update_count += 1
        if (self._amp_update_count - 1) % self.amp_discriminator_interval != 0:
            # The last measured values, not zeros. Zeros here read as "the
            # discriminator sees nothing" and hid the one diagnostic that says
            # whether it is winning.
            return dict(self._amp_last_disc_stats)
        for _ in range(self.amp_discriminator_updates):
            sample_policy = self._sample_amp_sequences(self.amp_discriminator_batch_size)
            if sample_policy is None or self._amp_expert_sampler is None:
                continue
            sample_expert = self._amp_expert_sampler(self.amp_discriminator_batch_size)
            if sample_expert is None:
                continue
            policy_d = self.discriminator(sample_policy)
            expert_d = self.discriminator(sample_expert)
            expert_loss = torch.nn.functional.mse_loss(expert_d, torch.ones_like(expert_d))
            policy_loss = torch.nn.functional.mse_loss(policy_d, -torch.ones_like(policy_d))
            amp_loss = 0.5 * (expert_loss + policy_loss)
            grad_pen = self.discriminator.compute_grad_pen(sample_expert, lambda_=self.amp_grad_pen_coef)
            loss = self.amp_loss_coef * (amp_loss + grad_pen)
            if self.amp_lr_ratio > 0.0:
                for g in self._disc_optimizer.param_groups:
                    g["lr"] = self.amp_lr_ratio * self.learning_rate
            self._disc_optimizer.zero_grad()
            loss.backward()
            self._disc_optimizer.step()
            mean_amp_loss += float(amp_loss.item())
            mean_grad_pen += float(grad_pen.item())
            mean_policy_pred += float(policy_d.mean().item())
            mean_expert_pred += float(expert_d.mean().item())
            num += 1
        if num == 0:
            return {"amp_loss": 0.0, "amp_grad_pen": 0.0, "amp_policy_pred": 0.0, "amp_expert_pred": 0.0}
        self._amp_last_disc_stats = {
            "amp_loss": mean_amp_loss / num,
            "amp_grad_pen": mean_grad_pen / num,
            "amp_policy_pred": mean_policy_pred / num,
            "amp_expert_pred": mean_expert_pred / num,
        }
        return dict(self._amp_last_disc_stats)

    def update(self) -> dict[str, float]:
        # ADAPT_RALLY_FREEZE_ACTOR: the first this many updates fit the critic only. A policy
        # distilled from teachers comes with a critic that knows none of it (it is one teacher's),
        # and PPO on that critic's advantages would move the student before the values make sense.
        import os as _os
        freeze = int(_os.environ.get("ADAPT_RALLY_FREEZE_ACTOR", "0"))
        self._n_updates = getattr(self, "_n_updates", 0) + 1
        lr0 = _os.environ.get("ADAPT_RALLY_LR_START")
        if lr0 is not None and self._n_updates == 1:
            # The rate the first updates start at (the adaptive schedule moves it from there). The
            # config's 5e-4 is what a run from scratch starts at; a fine-tune at it took one update
            # with a surrogate loss of 0.21 right after the frozen phase and halved the forehand of
            # a distilled student within ~7 updates (v24a at 1101-1108), with the AMP still at ~1%.
            self.learning_rate = float(lr0)
            for g in self.optimizer.param_groups:
                g["lr"] = self.learning_rate
        frozen = self._n_updates <= freeze
        lr_unf = _os.environ.get("ADAPT_RALLY_LR_UNFREEZE")
        if lr_unf is not None and freeze > 0 and self._n_updates == freeze + 1:
            # The rate the first unfrozen update starts at (the adaptive schedule raises it from there while
            # the KL is small). The actor's Adam moments are fresh at that update: its first steps move every
            # weight by about the rate whatever its gradient. From 5e-5 that was a KL of 26 in one update
            # and the distilled backhand gone (fb_ft_lrmin_a at 1600); the critic keeps the rate it warmed at.
            self.learning_rate = float(lr_unf)
            for g in self.optimizer.param_groups:
                g["lr"] = self.learning_rate
        if frozen:
            for p_ in self.actor.parameters():
                p_.requires_grad_(False)
            # Held: the adaptive schedule raises the rate whenever the policy's KL is small, and
            # with the actor frozen it is zero - 100 frozen updates took the rate to its ceiling,
            # and the first unfrozen step at it wrecked the distilled student (v16a at 1100:
            # episode length 244 -> 33 steps, falls 3.5 -> 33 an iteration).
            lr_hold = self.learning_rate
        tr_spec = _os.environ.get("ADAPT_RALLY_TEACHER_REG")
        if tr_spec and getattr(self, "_teacher_reg", None) is None:
            from rsl_rl.algorithms.teacher_reg import TeacherReg
            self._teacher_reg = TeacherReg(tr_spec, self.device)
        if getattr(self, "_teacher_reg", None) is not None:
            self._teacher_reg.landed = getattr(self, "_stroke_landed_now", None)
        dt_spec = _os.environ.get("ADAPT_RALLY_DUAL_TEACHER")
        if dt_spec and getattr(self, "_dual_teacher", None) is None:
            from rsl_rl.algorithms.dual_teacher import DualTeacher
            self._dual_teacher = DualTeacher(dt_spec, self.device)
        dual = getattr(self, "_dual_teacher", None)
        if dual is not None and dual.lr_fixed > 0.0:
            # While imitating (imitation only, ppo.py), a fixed rate: the adaptive one sat at its floor (1e-5) as the teachers
            # moved the policy by several std (v51a: rally error 3.0 -> 2.6 in 40 updates). Then
            # back to adaptive from ADAPT_RALLY_LR_START.
            if dual.updates < dual.n_fixed:
                self.schedule = "fixed"; self.learning_rate = dual.lr_fixed
            elif dual.updates == dual.n_fixed:
                self.schedule = "adaptive"; self.learning_rate = float(_os.environ.get("ADAPT_RALLY_LR_START", "5e-5"))
            for g in self.optimizer.param_groups:
                g["lr"] = self.learning_rate
        lt_spec = _os.environ.get("ADAPT_RALLY_LEG_TEACHER")
        self._leg_teacher_lam = float(lt_spec.split(",")[1]) if lt_spec else 0.0
        self._leg_teacher_stats = None
        loss_dict = super().update()
        if getattr(self, "_teacher_reg", None) is not None:
            loss_dict.update(self._teacher_reg.last)
        if getattr(self, "_dual_teacher", None) is not None:
            loss_dict.update(self._dual_teacher.last)
            self._dual_teacher.updates += 1
        if self._leg_teacher_stats is not None:
            loss_dict["leg_teacher_err"], loss_dict["leg_teacher_share"] = self._leg_teacher_stats
        if frozen:
            for p_ in self.actor.parameters():
                p_.requires_grad_(True)
            self.learning_rate = lr_hold
            for g in self.optimizer.param_groups:
                g["lr"] = lr_hold
            loss_dict["actor_frozen"] = 1.0
        disc_dict = self._update_discriminator()
        loss_dict.update(disc_dict)
        if self._amp_reward_running_count > 0:
            loss_dict["amp_reward"] = self._amp_reward_running_sum / float(self._amp_reward_running_count)
        else:
            loss_dict["amp_reward"] = 0.0
        self._amp_reward_running_sum = 0.0
        self._amp_reward_running_count = 0
        if self.legs is not None:
            loss_dict.update(self.legs.update(self.learning_rate))
            loss_dict["amp_legs_reward"] = self.legs.pop_reward()
        if self.ready is not None:
            loss_dict.update(self.ready.update(self.learning_rate))
            loss_dict["amp_ready_reward"] = self.ready.pop_reward()
        return loss_dict

    def train_mode(self) -> None:
        super().train_mode()
        self.discriminator.train()
        if self.legs is not None:
            self.legs.disc.train()
        if getattr(self, "ready", None) is not None:
            self.ready.disc.train()

    def eval_mode(self) -> None:
        super().eval_mode()
        self.discriminator.eval()
        if self.legs is not None:
            self.legs.disc.eval()
        if getattr(self, "ready", None) is not None:
            self.ready.disc.eval()

    def save(self) -> dict:
        saved = super().save()
        saved["discriminator_state_dict"] = self.discriminator.state_dict()
        saved["discriminator_optimizer_state_dict"] = self._disc_optimizer.state_dict()
        if self.legs is not None:
            saved["legs_discriminator_state_dict"] = self.legs.disc.state_dict()
            saved["legs_discriminator_optimizer_state_dict"] = self.legs.opt.state_dict()
        if self.ready is not None:
            saved["ready_discriminator_state_dict"] = self.ready.disc.state_dict()
            saved["ready_discriminator_optimizer_state_dict"] = self.ready.opt.state_dict()
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        # A checkpoint whose AMP input had a different size (a feature added or dropped): the
        # discriminator starts fresh, the policy carries on.
        sd = loaded_dict.get("discriminator_state_dict")
        cur = self.discriminator.state_dict()
        same = sd is not None and all(k in cur and cur[k].shape == v.shape for k, v in sd.items())
        if sd is not None and same:
            self.discriminator.load_state_dict(sd, strict=strict)
            if "discriminator_optimizer_state_dict" in loaded_dict and load_cfg and load_cfg.get("optimizer", True):
                self._disc_optimizer.load_state_dict(loaded_dict["discriminator_optimizer_state_dict"])
        elif sd is not None:
            print("[AMPPPO] discriminator input changed; starting it fresh")
        # A checkpoint from before the legs discriminator has none: it starts fresh.
        # So does one whose legs input had a different size (a feature added or dropped).
        if self.legs is not None and "legs_discriminator_state_dict" in loaded_dict:
            sd = loaded_dict["legs_discriminator_state_dict"]
            w0 = next((v for k, v in sd.items() if k.endswith("weight")), None)
            if w0 is not None and int(w0.shape[1]) == self.legs.disc.input_dim:
                self.legs.disc.load_state_dict(sd, strict=strict)
                if "legs_discriminator_optimizer_state_dict" in loaded_dict and load_cfg and load_cfg.get("optimizer", True):
                    self.legs.opt.load_state_dict(loaded_dict["legs_discriminator_optimizer_state_dict"])
            else:
                print(f"[AMPPPO] legs discriminator input changed ({None if w0 is None else int(w0.shape[1])} -> "
                      f"{self.legs.disc.input_dim}); starting it fresh")
        # The ready discriminator likewise: absent from older checkpoints, it starts fresh.
        if getattr(self, "ready", None) is not None and "ready_discriminator_state_dict" in loaded_dict:
            sd = loaded_dict["ready_discriminator_state_dict"]
            w0 = next((v for k, v in sd.items() if k.endswith("weight")), None)
            if w0 is not None and int(w0.shape[1]) == self.ready.disc.input_dim:
                self.ready.disc.load_state_dict(sd, strict=strict)
                if "ready_discriminator_optimizer_state_dict" in loaded_dict and load_cfg and load_cfg.get("optimizer", True):
                    self.ready.opt.load_state_dict(loaded_dict["ready_discriminator_optimizer_state_dict"])
            elif w0 is not None and __import__("os").environ.get("ADAPT_RALLY_AMP_READY_PAD", "0") == "1":
                # A feature appended to every frame (AMP_READY_TILT): keep the trained weights on the old
                # columns, zeros on the new ones, so the ready channel does not start over (a fresh one was
                # still catching up after 2000 iterations while the posture it held drifted). Fresh optimizer.
                nf = int(self.amp_num_frames)
                old_in, new_in = int(w0.shape[1]), int(self.ready.disc.input_dim)
                assert old_in % nf == 0 and new_in % nf == 0 and new_in > old_in, (old_in, new_in, nf)
                fo, fn = old_in // nf, new_in // nf
                sd = dict(sd)
                k0 = next(k for k, v in sd.items() if k.endswith("weight"))
                w = torch.zeros(w0.shape[0], new_in, dtype=w0.dtype, device=w0.device)
                for f in range(nf):
                    w[:, f * fn:f * fn + fo] = w0[:, f * fo:(f + 1) * fo]
                sd[k0] = w
                self.ready.disc.load_state_dict(sd, strict=strict)
                print(f"[AMPPPO] ready discriminator padded {old_in} -> {new_in} ({nf} frames x {fo} -> {fn}), new columns zero")
        return load_iteration

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> "AMPPPO":
        alg_class: type[AMPPPO] = resolve_callable(cfg["algorithm"].pop("class_name"))  # type: ignore
        actor_cfg = dict(cfg["actor"])
        critic_cfg = dict(cfg["critic"])
        actor_class: type[MLPModel] = resolve_callable(actor_cfg.pop("class_name"))  # type: ignore
        critic_class: type[MLPModel] = resolve_callable(critic_cfg.pop("class_name"))  # type: ignore
        actor_custom_cfg = actor_cfg.pop("custom_cfg", {}) or {}
        critic_custom_cfg = critic_cfg.pop("custom_cfg", {}) or {}
        # Remove cfg fields that are valid at config level but unsupported by MLPModel ctor.
        for k in ("cnn_cfg", "rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
            actor_cfg.pop(k, None)
            critic_cfg.pop(k, None)

        # "amp" is an observation set name; amp_obs_group is the concrete TensorDict key (e.g. "amp_obs").
        default_sets = ["actor", "critic", "amp"]
        if "rnd_cfg" in cfg["algorithm"] and cfg["algorithm"]["rnd_cfg"] is not None:
            default_sets.append("rnd_state")
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], default_sets)
        cfg["algorithm"] = resolve_rnd_config(cfg["algorithm"], obs, cfg["obs_groups"], env)
        cfg["algorithm"] = resolve_symmetry_config(cfg["algorithm"], env)

        actor: MLPModel = actor_class(obs, cfg["obs_groups"], "actor", env.num_actions, **actor_cfg, **actor_custom_cfg).to(device)
        if cfg["algorithm"].pop("share_cnn_encoders", None):
            critic_cfg["cnns"] = actor.cnns  # type: ignore
        critic: MLPModel = critic_class(obs, cfg["obs_groups"], "critic", 1, **critic_cfg, **critic_custom_cfg).to(device)
        storage = RolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], device)

        amp_group = cfg["algorithm"].get("amp_obs_group", "amp_obs")
        if amp_group not in obs.keys():
            raise KeyError(f"AMP obs group '{amp_group}' not found in observations.")
        amp_dim = int(obs[amp_group].shape[-1])
        amp_num_frames = max(1, int(cfg["algorithm"].get("amp_num_frames", 1)))
        disc_hidden = cfg["algorithm"].pop("amp_discriminator_hidden_dims", [512, 256])
        disc = Discriminator(
            input_dim=amp_dim * amp_num_frames,
            hidden_layer_sizes=list(disc_hidden),
            device=device,
            task_reward_lerp=float(cfg["algorithm"].get("amp_task_reward_lerp", 0.0)),
        ).to(device)

        legs_group = cfg["algorithm"].get("amp_legs_obs_group", "")
        legs_disc = None
        if legs_group:
            if legs_group not in obs.keys():
                raise KeyError(f"AMP legs obs group '{legs_group}' not found in observations.")
            legs_disc = Discriminator(
                input_dim=int(obs[legs_group].shape[-1]) * amp_num_frames,
                hidden_layer_sizes=list(cfg["algorithm"].get("amp_legs_hidden_dims", [128, 64])),
                device=device,
            ).to(device)

        ready_disc = None
        if "amp_ready_obs" in obs.keys():
            ready_disc = Discriminator(
                input_dim=int(obs["amp_ready_obs"].shape[-1]) * amp_num_frames,
                hidden_layer_sizes=list(cfg["algorithm"].get("amp_legs_hidden_dims", [128, 64])),
                device=device,
            ).to(device)

        return alg_class(
            actor=actor,
            critic=critic,
            storage=storage,
            discriminator=disc,
            legs_discriminator=legs_disc,
            ready_discriminator=ready_disc,
            device=device,
            **cfg["algorithm"],
            multi_gpu_cfg=cfg["multi_gpu"],
        )
