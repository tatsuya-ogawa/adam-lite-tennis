"""Teacher regularisation for fine-tuning a distilled student with RL (ADAPT_RALLY_TEACHER_REG).

PPO on the student's own advantages moved it away from what the teachers did: after distillation
the forehand fell behind the backhand and the adaptive stroke share sat at its 0.75 cap for the
forehand. Here the actor's loss gets an imitation term toward the right teacher's action for each
sample (forehand teacher where the stroke input is 0, backhand where it is 1):

    lambda_s * mean_j (mu_j - a_teacher_j)^2,   lambda_s = lam * clamp(1 - landed_s / landed_ref, 0, 1)

with landed_s the stroke's landing rate (the per-stroke averages the adaptive share uses, passed in
the extras as "stroke_landed"). The pull is strongest while a stroke lands little and fades out as
it reaches landed_ref, so RL owns a stroke once it is good and the teacher holds it while it is not.

    ADAPT_RALLY_TEACHER_REG = "fore.pt,back.pt,lam,landed_ref"
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _Net(nn.Module):
    def __init__(self, sd: dict):
        super().__init__()
        self.register_buffer("mean", sd["obs_normalizer._mean"].clone())
        self.register_buffer("std", sd["obs_normalizer._std"].clone())
        self.l0 = nn.Linear(*sd["mlp.0.weight"].shape[::-1])
        self.l2 = nn.Linear(*sd["mlp.2.weight"].shape[::-1])
        self.l4 = nn.Linear(*sd["mlp.4.weight"].shape[::-1])
        for i, l in ((0, self.l0), (2, self.l2), (4, self.l4)):
            l.weight.data.copy_(sd[f"mlp.{i}.weight"]); l.bias.data.copy_(sd[f"mlp.{i}.bias"])
        self.in_dim = sd["mlp.0.weight"].shape[1]
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = ((x[:, :self.in_dim] - self.mean) / (self.std + 1e-2)).clamp(-20, 20)
        return self.l4(nn.functional.elu(self.l2(nn.functional.elu(self.l0(x)))))


class TeacherReg:
    def __init__(self, spec: str, device):
        fore, back, lam, lref = spec.split(",")
        load = lambda p: torch.load(p, map_location="cpu", weights_only=False)["actor_state_dict"]
        with torch.inference_mode(False):
            self.fore = _Net(load(fore)).to(device).eval()
            self.back = _Net(load(back)).to(device).eval()
        self.lam, self.lref = float(lam), float(lref)
        self.landed = None  # (2,) forehand, backhand
        self.last = {"teacher_loss": 0.0, "teacher_lam_fh": 0.0, "teacher_lam_bh": 0.0}

    def weights(self) -> tuple[float, float]:
        if self.landed is None:
            return self.lam, self.lam
        f = [self.lam * max(0.0, min(1.0, 1.0 - float(v) / max(self.lref, 1e-6))) for v in self.landed]
        return f[0], f[1]

    def loss(self, obs_flat: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        lf, lb = self.weights()
        if lf <= 0.0 and lb <= 0.0:
            self.last = {"teacher_loss": 0.0, "teacher_lam_fh": lf, "teacher_lam_bh": lb}
            return mu.sum() * 0.0
        with torch.no_grad():
            bh = obs_flat[:, -1:] > 0.5
            target = torch.where(bh, self.back(obs_flat), self.fore(obs_flat))
            w = torch.where(bh, torch.full_like(bh, lb, dtype=mu.dtype), torch.full_like(bh, lf, dtype=mu.dtype))
        per = (mu - target).pow(2).mean(dim=-1, keepdim=True)
        out = (w * per).mean()
        self.last = {"teacher_loss": float(per.mean()), "teacher_lam_fh": lf, "teacher_lam_bh": lb}
        return out
