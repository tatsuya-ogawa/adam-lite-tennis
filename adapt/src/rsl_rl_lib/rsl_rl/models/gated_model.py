"""Two expert actors behind a hard gate on the stroke input (ADAPT_RALLY_GATED).

Instead of distilling a forehand expert and a backhand expert into one network, both are kept as
they are and the policy picks one per step by the stroke flag in the observation (its last
column: 0 forehand, 1 backhand). Trained together with PPO under one critic, each expert is updated
only on its own samples while the returns it learns from carry the rest of the rally - the balls
the other expert plays next - so how a stroke ends (where it leaves the robot for the next ball)
is paid for by what follows.

Each expert is the experts' own network (input normaliser kept fixed, 256-128 ELU, linear head) and
its own Gaussian (std parameter and floor as in the config). The forehand expert may take one input
fewer than the observation (trained without the stroke flag): it is fed the leading columns.

The experts' weights come from a combined checkpoint (tools/make_gated_ckpt.py): actor_state_dict
holds "fore.*" and "back.*".
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.modules import GaussianDistribution


class _Expert(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: tuple[int, ...], dist_cfg: dict):
        super().__init__()
        self.in_dim = in_dim
        self.register_buffer("mean", torch.zeros(1, in_dim))
        self.register_buffer("std", torch.ones(1, in_dim))
        dims = [in_dim, *hidden]
        layers: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ELU()]
        layers.append(nn.Linear(dims[-1], out_dim))
        self.mlp = nn.Sequential(*layers)
        cfg = dict(dist_cfg)
        cfg.pop("class_name", None)
        self.distribution = GaussianDistribution(out_dim, **cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = ((x[:, :self.in_dim] - self.mean) / (self.std + 1e-2)).clamp(-20, 20)
        return self.mlp(x)


class GatedExpertsModel(nn.Module):
    is_recurrent = False

    def __init__(self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str, output_dim: int,
                 hidden_dims=(256, 128), activation: str = "elu", obs_normalization: bool = True,
                 distribution_cfg: dict | None = None, **kwargs):
        super().__init__()
        self.obs_groups = list(obs_groups[obs_set])
        self.obs_dim = sum(int(obs[g].shape[-1]) for g in self.obs_groups)
        fore_in, back_in = (int(v) for v in os.environ.get("ADAPT_RALLY_GATED_INDIMS", f"{self.obs_dim - 1},{self.obs_dim}").split(","))
        dist_cfg = distribution_cfg or {"init_std": 1.0, "std_type": "scalar"}
        self.fore = _Expert(fore_in, output_dim, tuple(hidden_dims), dist_cfg)
        self.back = _Expert(back_in, output_dim, tuple(hidden_dims), dist_cfg)
        self._dist: torch.distributions.Normal | None = None
        self._mean: torch.Tensor | None = None

    def _flat(self, obs: TensorDict) -> torch.Tensor:
        return torch.cat([obs[g] for g in self.obs_groups], dim=-1)

    def forward(self, obs: TensorDict, masks=None, hidden_state=None, stochastic_output: bool = False) -> torch.Tensor:
        x = self._flat(obs)
        bh = x[:, -1:] > 0.5
        mf, mb = self.fore(x), self.back(x)
        self.fore.distribution.update(mf)
        self.back.distribution.update(mb)
        mean = torch.where(bh, mb, mf)
        std = torch.where(bh, self.back.distribution.std, self.fore.distribution.std)
        self._dist = torch.distributions.Normal(mean, std)
        self._mean = mean
        return self._dist.sample() if stochastic_output else mean

    # -- the interface PPO uses ---------------------------------------------------------------------
    def update_normalization(self, obs: TensorDict) -> None:
        pass  # the experts' normalisers stay as they were trained

    def reset(self, dones=None, hidden_state=None) -> None:
        pass

    def get_hidden_state(self):
        return None

    def detach_hidden_state(self, dones=None) -> None:
        pass

    @property
    def output_mean(self) -> torch.Tensor:
        return self._dist.mean

    @property
    def output_std(self) -> torch.Tensor:
        return self._dist.stddev

    @property
    def output_entropy(self) -> torch.Tensor:
        return self._dist.entropy()

    @property
    def output_distribution_params(self) -> tuple[torch.Tensor, ...]:
        return (self._dist.mean, self._dist.stddev)

    def get_output_log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        return self._dist.log_prob(outputs).sum(dim=-1)

    def get_kl_divergence(self, old_params, new_params) -> torch.Tensor:
        old = torch.distributions.Normal(*old_params)
        new = torch.distributions.Normal(*new_params)
        return torch.distributions.kl_divergence(old, new).sum(dim=-1)

    def as_jit(self) -> nn.Module:
        raise NotImplementedError("export the two experts separately")

    def as_onnx(self, verbose: bool) -> nn.Module:
        raise NotImplementedError("export the two experts separately")
