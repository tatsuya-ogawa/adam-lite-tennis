"""Frontier feeds: balls moved off the clips' contact points, toward where the policy is about
half successful, by a learnt success predictor (an automatic curriculum in the spirit of goal
generation for RL: train on goals of intermediate difficulty).

Every timed ball comes with a swing row (time to contact, contact point, pelvis travel, kind) from
a clip. A share of the balls (``share``) is moved by an offset delta = (forward, lateral, height,
time) drawn in a box of half-width ``radius`` x ``rmax``; the stance target moves with the contact
point, so the robot's pose is the clip's and only the ball differs. Of ``cands`` such offsets
(each with its own speed draw and ball type) the one taken is drawn by the success-guided kernel
of its predicted success p (sgs.py's, at temperature 1):

    w = p^t (1 - p)^(1 - t),   P(candidate) = w / sum(w)

so the ball goes where the policy is unsure, and rarely where it cannot or always does play.

The predictor is a small MLP from the ball (stroke, contact forward / lateral toward the stroke's
side / height, time to contact, speed draw, bounced) to P(landed), fit online with cross entropy
on the last ``buffer`` points, every ball counted, the clip balls (delta 0) included. The box
starts at ``r0`` of rmax and grows by ``step`` whenever, on the box's outer shell, the predicted
success averages at least ``grow_at``: the edge is partly playable, so there is more to find
past it.
"""

from __future__ import annotations

import os
import time

import torch
import torch.nn as nn

# Feature order: kind, forward, lateral (toward the stroke's side), height, time, speed draw, bounced.
_SCALE = torch.tensor([1.0, 1.0, 2.0, 0.4, 0.4, 0.5, 1.0])
_SHIFT = torch.tensor([0.5, 0.0, 1.0, 0.8, 1.0, 0.5, 0.5])


class FrontierSampler:
  def __init__(self, device, share: float = 0.5, rmax=(1.0, 1.5, 0.5, 0.5), r0: float = 0.1,
               step: float = 0.05, grow_at: float = 0.3, cands: int = 8, target: float = 0.5,
               buffer: int = 262144, log_path: str | None = None):
    self.dev = device
    self.share, self.cands, self.t = share, cands, target
    self.radius, self.step, self.grow_at = r0, step, grow_at
    # Built (and later fit) outside inference mode: the env steps under it during rollouts, and
    # tensors made there cannot take part in autograd.
    with torch.inference_mode(False):
      self.rmax = torch.tensor(rmax, device=device, dtype=torch.float)
      self.net = nn.Sequential(nn.Linear(7, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(), nn.Linear(64, 1)).to(device)
      self.opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
      self.scale, self.shift = _SCALE.to(device), _SHIFT.to(device)
      self.bx = torch.zeros(buffer, 7, device=device)
      self.by = torch.zeros(buffer, device=device)
      self.bf = torch.zeros(buffer, dtype=torch.bool, device=device)  # moved (frontier) ball?
    self.n_buf, self.head, self.total, self.new = buffer, 0, 0, 0
    self.loss = float("nan")
    self.edge_p = float("nan")
    self.last_grow = 0
    self.log_path = log_path
    self._last_log = 0.0

  def predict(self, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
      return torch.sigmoid(self.net((x - self.shift) / self.scale)).squeeze(-1)

  @staticmethod
  def features(rows: torch.Tensor, speed_u: torch.Tensor, bounced: torch.Tensor) -> torch.Tensor:
    side = torch.where(rows[:, 6] > 0.5, 1.0, -1.0)
    return torch.stack([rows[:, 6], rows[:, 1], side * rows[:, 2], rows[:, 3], rows[:, 0], speed_u, bounced.float()], -1)

  @staticmethod
  def apply(rows: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """The rows moved by d = (forward, lateral toward the stroke's side, height, time), kept
    playable: on the stroke's own side, off the floor, not instant; the stance moves along."""
    side = torch.where(rows[:, 6] > 0.5, 1.0, -1.0)
    out = rows.clone()
    out[:, 1] = (rows[:, 1] + d[:, 0]).clamp(-2.5, 2.5)
    out[:, 2] = side * (side * rows[:, 2] + d[:, 1]).clamp(0.15, 4.0)
    out[:, 3] = (rows[:, 3] + d[:, 2]).clamp(0.25, 1.6)
    out[:, 0] = (rows[:, 0] + d[:, 3]).clamp(0.4, 1.9)
    out[:, 4:6] += out[:, 1:3] - rows[:, 1:3]
    return out

  def pick(self, rows: torch.Tensor, bounce_share: float):
    """For each swing row: the row to feed, its speed draw, its ball type, its features, and
    whether it was moved."""
    n, m = rows.shape[0], self.cands
    moved = torch.rand(n, device=self.dev) < self.share
    speed_u = torch.rand(n, device=self.dev)
    bounced = torch.rand(n, device=self.dev) < bounce_share
    out = rows.clone()
    idx = torch.nonzero(moved).flatten()
    if len(idx):
      k = len(idx)
      r = rows[idx].repeat_interleave(m, 0)
      d = (torch.rand(k * m, 4, device=self.dev) * 2 - 1) * self.radius * self.rmax
      cand = self.apply(r, d)
      su = torch.rand(k * m, device=self.dev)
      bo = torch.rand(k * m, device=self.dev) < bounce_share
      p = self.predict(self.features(cand, su, bo)).view(k, m)
      eps = 1e-3
      w = (p + eps).pow(self.t) * (1 - p + eps).pow(1 - self.t)
      j = torch.multinomial(w, 1).squeeze(1)
      sel = torch.arange(k, device=self.dev) * m + j
      out[idx], speed_u[idx], bounced[idx] = cand[sel], su[sel], bo[sel]
    return out, speed_u, bounced, self.features(out, speed_u, bounced), moved

  def record(self, x: torch.Tensor, success: torch.Tensor, moved: torch.Tensor) -> None:
    k = x.shape[0]
    if k == 0:
      return
    i = (self.head + torch.arange(k, device=self.dev)) % self.n_buf
    self.bx[i], self.by[i], self.bf[i] = x, success.float(), moved
    self.head = (self.head + k) % self.n_buf
    self.total += k
    self.new += k
    if self.new >= 4096:
      self.new = 0
      self._fit()
    if self.total - self.last_grow >= 20000 and self.total >= 50000:
      self.last_grow = self.total
      self._maybe_grow()
    self._maybe_log()

  def _fit(self, steps: int = 16, batch: int = 4096) -> None:
    n = min(self.total, self.n_buf)
    with torch.inference_mode(False), torch.enable_grad():
      for _ in range(steps):
        j = torch.randint(0, n, (batch,), device=self.dev)
        x, y = self.bx[j].clone(), self.by[j].clone()
        logit = self.net((x - self.shift) / self.scale).squeeze(-1)
        loss = nn.functional.binary_cross_entropy_with_logits(logit, y)
        self.opt.zero_grad(); loss.backward(); self.opt.step()
    self.loss = float(loss)

  def _maybe_grow(self) -> None:
    """Grow the box while its outer shell is still partly playable (predicted success)."""
    n = min(self.total, self.n_buf)
    j = torch.randint(0, n, (4096,), device=self.dev)
    x = self.bx[j].clone()
    # Clip balls from the buffer (their own contact), pushed to the shell along one random axis.
    base = x[~self.bf[j]]
    if len(base) == 0:
      return
    d = (torch.rand(len(base), 4, device=self.dev) * 2 - 1)
    ax = torch.randint(0, 4, (len(base),), device=self.dev)
    d[torch.arange(len(base)), ax] = torch.where(torch.rand(len(base), device=self.dev) < 0.5, -1.0, 1.0)
    d = d * self.radius * self.rmax
    side = torch.where(base[:, 0] > 0.5, 1.0, -1.0)
    rows = torch.stack([base[:, 4], base[:, 1], side * base[:, 2], base[:, 3],
                        torch.zeros_like(side), torch.zeros_like(side), base[:, 0]], 1)
    rows = self.apply(rows, d)
    self.edge_p = float(self.predict(self.features(rows, base[:, 5], base[:, 6] > 0.5)).mean())
    if self.edge_p >= self.grow_at and self.radius < 1.0:
      self.radius = min(1.0, self.radius + self.step)

  def rates(self) -> tuple[float, float]:
    """Landed rate over the buffer: the moved balls, and the clip balls."""
    n = min(self.total, self.n_buf)
    f, y = self.bf[:n], self.by[:n]
    fr = float(y[f].mean()) if bool(f.any()) else float("nan")
    base = float(y[~f].mean()) if bool((~f).any()) else float("nan")
    return fr, base

  def _maybe_log(self) -> None:
    if not self.log_path or time.time() - self._last_log < 60.0:
      return
    self._last_log = time.time()
    fr, base = self.rates()
    with open(self.log_path, "a") as f:
      f.write(f"{time.strftime('%H:%M:%S')} points {self.total} radius {self.radius:.2f} loss {self.loss:.3f} "
              f"edge p {self.edge_p:.2f} landed: moved {fr:.3f} clip {base:.3f}\n")


def from_env(device) -> FrontierSampler:
  g = os.environ.get
  return FrontierSampler(
    device,
    share=float(g("ADAPT_RALLY_FRONTIER_SHARE", "0.5")),
    rmax=tuple(float(v) for v in g("ADAPT_RALLY_FRONTIER_RMAX", "1.0,1.5,0.5,0.5").split(",")),
    r0=float(g("ADAPT_RALLY_FRONTIER_R0", "0.1")),
    step=float(g("ADAPT_RALLY_FRONTIER_STEP", "0.05")),
    grow_at=float(g("ADAPT_RALLY_FRONTIER_GROW_AT", "0.3")),
    cands=int(g("ADAPT_RALLY_FRONTIER_CANDS", "8")),
    log_path=g("ADAPT_RALLY_FRONTIER_LOG"),
  )
