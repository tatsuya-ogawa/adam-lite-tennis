"""A frozen partner policy that plays the other stroke's balls (ADAPT_RALLY_PARTNER).

    ADAPT_RALLY_PARTNER = <forehand model.pt>

Dual stroke policies (LATENT docs/adam_lite_log.md): the forehand policy is finished and frozen, the
backhand policy learns in a rally whose balls are both strokes. On the forehand balls (the stroke flag,
the last column of "actor", below 0.5) the env takes the partner's action; PPO stores its own sample
there and gives those steps no advantage (ppo.py), the actor's normalizer is fit on the backhand rows
only, and the discriminators are not fed or paid there (amp_ppo.py). The rewards stay, so a backhand
that leaves the body ready for the next forehand is credited for it.

The partner reads what it was trained on: "goal_obs" (ADAPT_RALLY_GOAL_BASE, which rl_cfg.py then does
not apply to the learner) followed by "actor" without the stroke flag. It is rebuilt from its checkpoint
(normalizer + ELU MLP) and acts on its mean.

ADAPT_RALLY_PARTNER_SIDE = fh (default) | bh: which stroke the partner plays. bh is the reverse, for the
forehand mixed rally: the backhand policy is frozen and plays the backhand balls, reading "actor" with the
stroke flag (what it was trained on), and the forehand learner keeps its goal observation (rl_cfg.py).
"""
from __future__ import annotations

import os

import torch

PATH = os.environ.get("ADAPT_RALLY_PARTNER", "")
SIDE = os.environ.get("ADAPT_RALLY_PARTNER_SIDE", "fh")
assert SIDE in ("fh", "bh"), SIDE


def trailing_extra() -> int:
    """Columns after the stroke flag that the partner and the teachers were trained without: the racket's
    mass (ADAPT_RALLY_RACKET_MASS_OBS) and the asked pace (ADAPT_RALLY_PACE with ADAPT_RALLY_PACE_LAST)."""
    e = 1 if os.environ.get("ADAPT_RALLY_RACKET_MASS_OBS", "0") == "1" else 0
    if os.environ.get("ADAPT_RALLY_PACE") and os.environ.get("ADAPT_RALLY_PACE_LAST", "0") == "1":
        e += 1
    return e


class Partner(torch.nn.Module):
    def __init__(self, path: str, device: str):
        super().__init__()
        sd = torch.load(path, map_location=device, weights_only=False)["actor_state_dict"]
        ws = sorted(int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight"))
        layers: list[torch.nn.Module] = []
        for i, j in enumerate(ws):
            w = sd[f"mlp.{j}.weight"]
            lin = torch.nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data.copy_(w)
            lin.bias.data.copy_(sd[f"mlp.{j}.bias"])
            layers.append(lin)
            if i < len(ws) - 1:
                layers.append(torch.nn.ELU())
        self.mlp = torch.nn.Sequential(*layers).to(device)
        self.mean = sd["obs_normalizer._mean"].to(device)
        self.std = sd["obs_normalizer._std"].to(device)
        self.n_in = sd[f"mlp.{ws[0]}.weight"].shape[1]
        for p in self.parameters():
            p.requires_grad_(False)

    @staticmethod
    def actor_obs(obs) -> torch.Tensor:
        """The actor observation up to the stroke flag (ADAPT_RALLY_RACKET_MASS_OBS appends the racket's
        mass after it, racket_mix.py; the partner was trained without)."""
        e = trailing_extra()
        return obs["actor"][:, :obs["actor"].shape[1] - e]

    @staticmethod
    def forehand_rows(obs) -> torch.Tensor:
        return Partner.actor_obs(obs)[:, -1] < 0.5

    @staticmethod
    def partner_rows(obs) -> torch.Tensor:
        """The rows the partner plays (its stroke's balls)."""
        fh = Partner.actor_obs(obs)[:, -1] < 0.5
        return fh if SIDE == "fh" else ~fh

    @torch.no_grad()
    def forward(self, obs) -> torch.Tensor:
        if SIDE == "bh":
            x = Partner.actor_obs(obs)
        else:
            x = torch.cat([obs["goal_obs"], Partner.actor_obs(obs)[:, :-1]], -1)
        assert x.shape[1] == self.n_in, (x.shape, self.n_in)
        return self.mlp(((x - self.mean) / (self.std + 1e-2)).clamp(-20, 20))
