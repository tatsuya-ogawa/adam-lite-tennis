"""Success-guided sampling of reset configurations (Zhang et al., "A Balanced Data Diet",
CoRL 2026, arXiv 2610.12465).

Plain PPO with a small outer loop: a fixed set of reset configurations, each with the outcomes
of its last ``history`` episodes, and resets drawn by a kernel of each one's success rate that
is low while unsolved, highest while partly solved and low again once mastered:

    w_i = (p_i + eps)^(kappa t) (1 - p_i + eps)^(kappa (1 - t))
    l_i = log(max(w_i, eps) + eps),   P(i) = softmax(l_i / T)

Defaults are the paper's manipulation setting (t 0.5, kappa 1, eps 1e-4, T 2), not its
locomotion one (t 0.66, kappa 5, eps 1e-8). Here a configuration is a preparation clip and a
ball-speed band - a few hundred of them, against the paper's 10^4-10^5 - and with the
locomotion setting an unsolved one gets e^-7.5 of the weight of a half-solved one, so a
handful of clips that happen to work would take every reset. With these it gets 0.14 of it.
Before anything succeeds every weight is equal and this is the uniform draw it replaces.
"""

from __future__ import annotations

import os
import time

import torch


class SuccessGuidedSampler:
  def __init__(self, num_configs: int, device, history: int = 100, target: float = 0.5,
               kappa: float = 1.0, temperature: float = 2.0, eps: float = 1e-4,
               log_path: str | None = None):
    self.n = int(num_configs)
    self.h = int(history)
    self.t, self.kappa, self.temp, self.eps = target, kappa, max(temperature, 1.0), eps
    self.outcomes = torch.zeros(self.n, self.h, device=device)
    self.count = torch.zeros(self.n, dtype=torch.long, device=device)
    self.head = torch.zeros(self.n, dtype=torch.long, device=device)
    self.log_path = log_path
    self._records = 0
    self._last_log = 0.0

  def success_rate(self) -> torch.Tensor:
    return self.outcomes.sum(1) / self.count.clamp(min=1).clamp(max=self.h).float()

  def probabilities(self) -> torch.Tensor:
    p = self.success_rate()
    w = (p + self.eps).pow(self.kappa * self.t) * (1 - p + self.eps).pow(self.kappa * (1 - self.t))
    logit = torch.log(w.clamp(min=self.eps) + self.eps)
    return torch.softmax(logit / self.temp, dim=0)

  def sample(self, n: int, lo: int = 0, hi: int | None = None) -> torch.Tensor:
    """Draw n configurations from [lo, hi) only, by the kernel restricted to that range - for a
    set split into groups whose shares are decided elsewhere (direct and bounced balls)."""
    p = self.probabilities()[lo:hi]
    return torch.multinomial(p, n, replacement=True) + lo

  def record(self, ids: torch.Tensor, success: torch.Tensor) -> None:
    if ids.numel() == 0:
      return
    # Several episodes of one configuration can end on the same step; write them one slot
    # apart rather than over each other.
    order = torch.argsort(ids, stable=True)
    ids, success = ids[order], success[order].float()
    first = torch.ones_like(ids, dtype=torch.bool)
    first[1:] = ids[1:] != ids[:-1]
    start = torch.cummax(torch.where(first, torch.arange(len(ids), device=ids.device), 0), 0).values
    rank = torch.arange(len(ids), device=ids.device) - start
    slot = (self.head[ids] + rank) % self.h
    self.outcomes[ids, slot] = success
    added = torch.bincount(ids, minlength=self.n)
    self.head = (self.head + added) % self.h
    self.count += added
    self._records += 1
    self._maybe_log()

  def _maybe_log(self) -> None:
    if not self.log_path or time.time() - self._last_log < 60.0:
      return
    self._last_log = time.time()
    p = self.success_rate()
    seen = self.count > 0
    prob = self.probabilities()
    eff = float(torch.exp(-(prob * prob.clamp(min=1e-12).log()).sum()))
    groups = ""
    if getattr(self, "group_size", 0):
      g = self.group_size
      for name, sl in (("direct", slice(0, g)), ("bounced", slice(g, 2 * g))):
        sg = seen[sl]
        groups += f" | {name}: success {float(p[sl][sg].mean()) if sg.any() else 0:.3f}, >0 {int((p[sl] > 0).sum())}"
    line = (f"{time.strftime('%H:%M:%S')} episodes {int(self.count.sum())} seen {int(seen.sum())}/{self.n} "
            f"success mean {float(p[seen].mean()) if seen.any() else 0:.3f} "
            f"solved>0 {int((p > 0).sum())} >0.5 {int((p > 0.5).sum())} effective configs {eff:.0f}{groups}")
    with open(self.log_path, "a") as f:
      f.write(line + "\n")


def from_env(num_configs: int, device) -> SuccessGuidedSampler:
  g = os.environ.get
  return SuccessGuidedSampler(
    num_configs, device,
    history=int(g("ADAPT_RALLY_SGS_HISTORY", "100")),
    target=float(g("ADAPT_RALLY_SGS_TARGET", "0.5")),
    kappa=float(g("ADAPT_RALLY_SGS_KAPPA", "1.0")),
    temperature=float(g("ADAPT_RALLY_SGS_TEMP", "2.0")),
    eps=float(g("ADAPT_RALLY_SGS_EPS", "1e-4")),
    log_path=g("ADAPT_RALLY_SGS_LOG"),
  )


def episode_success(st) -> torch.Tensor:
  """What counts as success. ``forward``: the ball left the racket going toward the net.
  ``contact``: the ball was met with the racket moving toward the net. ``landed``: it came down
  in the far court."""
  mode = os.environ.get("ADAPT_RALLY_SGS_SUCCESS", "forward")
  if mode == "landed":
    return st.landed
  if mode == "contact":
    # Met the ball with the racket already going toward the net. Once the phase-conditioned
    # AMP had the stroke on time, this was the frontier: the swing was right and the ball was
    # missed, while "forward" stayed at zero everywhere and left the draw uniform.
    v = float(os.environ.get("ADAPT_RALLY_SGS_CONTACT_VX", "1.0"))
    return (st.hits >= 1) & (st.hit_racket_vx > v)
  return st.went_forward

