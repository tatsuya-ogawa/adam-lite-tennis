"""Two teachers for a rally policy grown from a goal policy (ADAPT_RALLY_GOAL_BASE, mjlab/tasks/rally/goal_base.py).

    ADAPT_RALLY_DUAL_TEACHER = "rally.pt,goal.pt,map.pt,lam0,lam1,n[,lr,n_fixed[,lam_run_min]]"

Where the observation "teacher_phase" is 1 (running to a far stance) the actor's mean is pulled to
the goal policy's action on "goal_obs", mapped into the rally's action units (map.pt: per rally
action, the goal output it comes from and a scale and offset; LATENT tools/make_goal_base_ckpt.py);
elsewhere to the rally policy's (gated forehand/backhand experts) on "actor". Mean squared error over
all actions, weight lam going from lam0 to lam1 over n updates: on its own states, as DAgger.
lam_run_min keeps the run phase's weight at least that (G1 v51a: with lam 0.1 there RL turned the
forward run into side shuffling). The rally teacher is gated experts (fore./back.) or one MLP (Adam).

ADAPT_RALLY_DUAL_TEACHER_FH_ONLY=1: forehand balls only (the stroke flag, last in "actor", at 0). For a
student distilled from a forehand policy grown this way and a separate backhand policy, fine-tuned on
both strokes: both teachers here are forehand ones, so a backhand ball (its run too) is left to RL.
=runbh: only the run phase, only on backhand balls (the backhand mixed rally's policy).
=stroke: only the stroke phase is forehand-only; the run phase (running to a far stance, the goal
policy) is pulled on backhand balls too - the run does not depend on the stroke, and the backhand
teacher, trained on near balls only, moved its feet ~60% as much as the forehand before contact.

ADAPT_RALLY_DUAL_TEACHER_BH = "back.pt,lam": on backhand balls (stroke flag 1), the whole ball, run included,
pulled to the backhand teacher's action on "actor" with weight lam (the student's own states, as DAgger).
For that student: the backhand teacher played its balls from the run on, so it is the one to keep close
to while RL works (without any teacher, fb_ft_nodt_a's backhand fell from 39/28/24% to 12/5/6% landed
in 500 iterations while its forehand held).
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn


class _MLP(nn.Module):
    def __init__(self, sd: dict, prefix: str, mean_key: str, std_key: str):
        super().__init__()
        self.register_buffer("mean", sd[mean_key].reshape(1, -1).clone())
        self.register_buffer("std", sd[std_key].reshape(1, -1).clone())
        idx = sorted(int(k[len(prefix):].split(".")[1]) for k in sd
                     if k.startswith(prefix + "mlp.") and k.endswith(".weight"))
        self.layers = nn.ModuleList()
        for i in idx:
            w = sd[f"{prefix}mlp.{i}.weight"]
            lin = nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data.copy_(w); lin.bias.data.copy_(sd[f"{prefix}mlp.{i}.bias"])
            self.layers.append(lin)
        self.in_dim = self.mean.shape[1]
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = ((x[:, :self.in_dim] - self.mean) / (self.std + 1e-2)).clamp(-20, 20)
        for k, lin in enumerate(self.layers):
            x = lin(x)
            if k < len(self.layers) - 1:
                x = nn.functional.elu(x)
        return x


class DualTeacher:
    def __init__(self, spec: str, device):
        p = spec.split(",")
        load = lambda f: torch.load(f, map_location="cpu", weights_only=False)
        rs = load(p[0])["actor_state_dict"]
        if "fore.mean" in rs:
            self.fore = _MLP(rs, "fore.", "fore.mean", "fore.std").to(device).eval()
            self.back = _MLP(rs, "back.", "back.mean", "back.std").to(device).eval()
            self.rally = None
        else:
            self.rally = _MLP(rs, "", "obs_normalizer._mean", "obs_normalizer._std").to(device).eval()
        gs = load(p[1])["actor_state_dict"]
        self.goal = _MLP(gs, "", "obs_normalizer._mean", "obs_normalizer._std").to(device).eval()
        m = load(p[2])
        self.idx = m["idx"].to(device); self.mul = m["mul"].to(device); self.add = m["add"].to(device)
        self.lam0, self.lam1, self.n = float(p[3]), float(p[4]), float(p[5])
        # Optional: a fixed learning rate for the first n_fixed updates (amp_ppo.py).
        self.lr_fixed = float(p[6]) if len(p) > 6 else 0.0
        self.n_fixed = int(p[7]) if len(p) > 7 else 0
        self.lam_run_min = float(p[8]) if len(p) > 8 else 0.0
        fo = os.environ.get("ADAPT_RALLY_DUAL_TEACHER_FH_ONLY", "0")
        self.fh_only = fo in ("1", "stroke")
        self.fh_only_stroke = fo == "stroke"
        # =runbh: the run teacher only, on backhand balls only - for the backhand mixed rally (ADAPT_RALLY_PARTNER
        # plays the forehands), whose backhand policy gave up the far balls: on its misses 1.5 m+ away
        # (70% of them) the pelvis peaked at 0.69 m/s in the whole ball against 1.77 for the forehand (2026-11-26).
        self.run_bh_only = fo == "runbh"
        bh_spec = os.environ.get("ADAPT_RALLY_DUAL_TEACHER_BH")
        self.bh_teacher = None
        if bh_spec:
            bp, bl = bh_spec.split(",")
            bs = load(bp)["actor_state_dict"]
            self.bh_teacher = _MLP(bs, "", "obs_normalizer._mean", "obs_normalizer._std").to(device).eval()
            self.lam_bh = float(bl)
        self.updates = 0
        self.last: dict = {}

    def lam(self) -> float:
        return self.lam0 + (self.lam1 - self.lam0) * min(1.0, self.updates / max(self.n, 1.0))

    def loss(self, obs, mean: torch.Tensor) -> torch.Tensor:
        n = mean.shape[0]
        x = obs["actor"][:n]
        from rsl_rl.algorithms.partner import trailing_extra
        e = trailing_extra()
        if e:
            x = x[:, :-e]  # the racket's mass / asked pace after the stroke flag; the teachers had none
        with torch.no_grad():
            if self.rally is None:
                bh = x[:, -1:] > 0.5
                t_r = torch.where(bh, self.back(x), self.fore(x))
            else:
                t_r = self.rally(x)
            g = self.goal(obs["goal_obs"][:n])
            t_g = g[:, self.idx] * self.mul + self.add
            run = obs["teacher_phase"][:n] > 0.5
            tgt = torch.where(run, t_g, t_r)
        err = (mean - tgt).pow(2).mean(-1)
        r = run.squeeze(-1).float()
        lam = self.lam()
        w = lam + (max(lam, self.lam_run_min) - lam) * r
        m = (x[:, -1] <= 0.5).float() if self.fh_only else torch.ones_like(r)
        if self.fh_only_stroke:
            m = torch.maximum(m, r)  # the run teacher on every ball, the stroke teacher on forehands
        if self.run_bh_only:
            m = r * (x[:, -1] > 0.5).float()
        w = w * m; r = r * m
        self.last = {
            "dual_teacher_err_run": float((err * r).sum() / r.sum().clamp(min=1.0)),
            "dual_teacher_err_rally": float((err * (m - r)).sum() / (m - r).sum().clamp(min=1.0)),
            "dual_teacher_run_share": float(r.mean()),
            "dual_teacher_lam": lam,
        }
        out = (w * err).mean()
        if self.bh_teacher is not None:
            bh = (x[:, -1] > 0.5).float()
            with torch.no_grad():
                t_b = self.bh_teacher(x)
            err_b = (mean - t_b).pow(2).mean(-1)
            self.last["dual_teacher_err_bh"] = float((err_b * bh).sum() / bh.sum().clamp(min=1.0))
            out = out + (self.lam_bh * bh * err_b).mean()
        return out
