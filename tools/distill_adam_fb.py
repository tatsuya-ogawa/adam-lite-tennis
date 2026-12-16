"""Distil the Adam's forehand policy (with its run) and backhand policy into one network (DAgger).

The dual setup plays two networks, switching at each ball: the forehand mix_r (512-256, reads "goal_obs"
then "actor", no stroke flag; it carries the run distilled in from the goal policy) and a backhand
(256-128, reads "actor" with the stroke flag last). Here one student takes the forehand's network with
one more input, the stroke flag (its weights zero, normaliser mean 0.5 std 0.5), so at the start it IS the
forehand policy; it is regressed onto the right teacher's mean action for the ball in flight, on the
states it reaches itself (the teacher's action is executed with a probability falling from 1 to 0 over
--beta-iters, the student's otherwise). Its normaliser stays fixed.

Run it in the dual probe's environment (the forehand config + stroke flag + forehand/backhand prep poses
+ the backhand's ranges, ADAPT_RALLY_FH_RANGE giving the forehand balls their own), without
ADAPT_RALLY_PARTNER. The checkpoint written is the forehand teacher's with the student's actor (stroke
column added); critic and discriminators need refitting before RL (they are the forehand's).

    cd adapt && env $(cat <mix_r config>.env | tr '\\n' ' ') <overrides> ADAPT_RALLY_SGS=0 uv run python \\
      ../tools/distill_adam_fb.py --fore <mix_r 24999> --back <bh f 5997> --out <dir>
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch
import torch.nn as nn

TASK = "Mjlab-Rally-Flat-Unitree-G1"


class Net(nn.Module):
  """rsl_rl MLPModel actor: normaliser, ELU MLP of any depth, linear head (the action mean)."""

  def __init__(self, sd: dict, add_flag: bool = False):
    super().__init__()
    mean, std = sd["obs_normalizer._mean"].clone(), sd["obs_normalizer._std"].clone()
    ws = sorted(int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight"))
    self.idx = ws
    self.layers = nn.ModuleList()
    for j in ws:
      w, b = sd[f"mlp.{j}.weight"].clone(), sd[f"mlp.{j}.bias"].clone()
      if add_flag and j == ws[0]:
        w = torch.cat([w, torch.zeros(w.shape[0], 1)], 1)
      lin = nn.Linear(w.shape[1], w.shape[0]); lin.weight.data.copy_(w); lin.bias.data.copy_(b)
      self.layers.append(lin)
    if add_flag:
      mean = torch.cat([mean, torch.full((1, 1), 0.5)], 1); std = torch.cat([std, torch.full((1, 1), 0.5)], 1)
    self.register_buffer("mean", mean); self.register_buffer("std", std)
    self.in_dim = self.layers[0].weight.shape[1]

  def widen(self, dims: list[int]) -> None:
    """Hidden layers widened to `dims`, the network's function unchanged: each added unit gets fresh incoming
    weights (default init) and zero outgoing weights."""
    hid = len(self.layers) - 1
    assert len(dims) == hid, (dims, hid)
    for k, d in enumerate(dims):
      a_, b_ = self.layers[k], self.layers[k + 1]
      n0 = a_.weight.shape[0]
      if d <= n0:
        continue
      new_in = nn.Linear(a_.weight.shape[1], d); new_in = new_in.to(a_.weight.device)
      new_in.weight.data[:n0] = a_.weight.data; new_in.bias.data[:n0] = a_.bias.data; new_in.bias.data[n0:] = 0
      new_out = nn.Linear(d, b_.weight.shape[0]).to(b_.weight.device)
      new_out.weight.data.zero_(); new_out.weight.data[:, :n0] = b_.weight.data; new_out.bias.data = b_.bias.data.clone()
      self.layers[k], self.layers[k + 1] = new_in, new_out

  def deepen(self, after: int) -> None:
    """One more hidden layer after hidden layer `after` (0 = the first), the function unchanged: the new layer is
    the identity plus 1 (an ELU output is above -1, so the shifted value passes the next ELU unchanged) and the
    layer after it takes the 1 back off its bias."""
    prev, nxt = self.layers[after], self.layers[after + 1]
    d = prev.weight.shape[0]
    new = nn.Linear(d, d).to(prev.weight.device)
    new.weight.data = torch.eye(d, device=prev.weight.device); new.bias.data.fill_(1.0)
    nxt.bias.data -= nxt.weight.data.sum(1)
    self.layers.insert(after + 1, new)
    self.idx = [2 * k for k in range(len(self.layers))]

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    assert x.shape[1] == self.in_dim, (x.shape, self.in_dim)
    x = ((x - self.mean) / (self.std + 1e-2)).clamp(-20, 20)
    for k, lin in enumerate(self.layers):
      x = lin(x)
      if k < len(self.layers) - 1:
        x = nn.functional.elu(x)
    return x

  def state_into(self, sd: dict) -> dict:
    out = dict(sd)
    for j, lin in zip(self.idx, self.layers):
      out[f"mlp.{j}.weight"] = lin.weight.data.detach().cpu().clone()
      out[f"mlp.{j}.bias"] = lin.bias.data.detach().cpu().clone()
    out["obs_normalizer._mean"] = self.mean.detach().cpu().clone()
    out["obs_normalizer._std"] = self.std.detach().cpu().clone()
    out["obs_normalizer._var"] = (self.std.detach().cpu() ** 2).clone()
    return out


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--fore", required=True)
  ap.add_argument("--back", required=True)
  ap.add_argument("--out", required=True, help="run directory to write model_<iter>.pt into")
  ap.add_argument("--iters", type=int, default=1500)
  ap.add_argument("--steps", type=int, default=24)
  ap.add_argument("--num-envs", type=int, default=2048)
  ap.add_argument("--beta-iters", type=int, default=300)
  ap.add_argument("--lr", type=float, default=3e-4)
  ap.add_argument("--epochs", type=int, default=3)
  ap.add_argument("--save-every", type=int, default=250)
  ap.add_argument("--deepen", type=int, default=-1, help="add a hidden layer after this one (0 = the first; after --hidden)")
  ap.add_argument("--hidden", default="", help="widen the student's hidden layers to these sizes (e.g. 1024,512)")
  ap.add_argument("--resume", default="", help="a model_<N>.pt this script wrote: continue from N+1 with its student "
                  "(Adam's moments start afresh; past --beta-iters the teachers no longer act, so nothing else is carried)")
  ap.add_argument("--wandb-name", default="", help="log Distill/* to wandb (project adam-lite-tennis) under this name")
  a = ap.parse_args()
  wb = None
  if a.wandb_name:
    import wandb as wb
    wb.init(project="adam-lite-tennis", name=a.wandb_name, job_type="distill")

  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.rally.mdp import RallyState
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

  dev = "cuda:0"
  cfg = load_env_cfg(TASK, play=False); ag = load_rl_cfg(TASK); cfg.scene.num_envs = a.num_envs
  env = ManagerBasedRlEnv(cfg=cfg, device=dev); w = RslRlVecEnvWrapper(env, clip_actions=ag.clip_actions)
  if os.environ.get("PROBE_STEP"):
    env.common_step_counter = int(float(os.environ["PROBE_STEP"]))
  ck_f = torch.load(a.fore, map_location="cpu", weights_only=False)
  ck_b = torch.load(a.back, map_location="cpu", weights_only=False)
  fore = Net(ck_f["actor_state_dict"]).to(dev).eval()
  back = Net(ck_b["actor_state_dict"]).to(dev).eval()
  o = w.get_observations()
  n_s = o["goal_obs"].shape[1] + o["actor"].shape[1]
  # A forehand trained in the forehand mixed rally (make_fh_mixrally_ckpt.py) reads the stroke flag already.
  fore_flag = fore.in_dim == n_s
  student = Net(ck_f["actor_state_dict"], add_flag=not fore_flag).to(dev)
  if fore_flag:
    # Its flag column was 0 on every row it trained on: weight still ~0, normaliser fit at mean 0 std ~0,
    # which would put the backhand rows at the clamp (20). Set as add_flag does (0.5, 0.5); the function stays.
    print(f"forehand reads the flag: its column's weight max |w| {student.layers[0].weight[:, -1].abs().max():.1e}", flush=True)
    student.mean[0, -1] = 0.5; student.std[0, -1] = 0.5
  if a.hidden:
    student.widen([int(v) for v in a.hidden.split(",")])
  if a.deepen >= 0:
    student.deepen(a.deepen)
  start = 1
  if a.resume:
    student = Net(torch.load(a.resume, map_location="cpu", weights_only=False)["actor_state_dict"]).to(dev)
    start = int(os.path.basename(a.resume).split("_")[1].split(".")[0]) + 1
    print(f"resumed {a.resume}: from iteration {start}", flush=True)
  opt = torch.optim.Adam(student.layers.parameters(), lr=a.lr)
  cmd = env.command_manager.get_term("rally")

  def inputs(o):
    g, x = o["goal_obs"], o["actor"]
    return torch.cat([g, x if fore_flag else x[:, :-1]], -1), x, torch.cat([g, x], -1)  # fore, back, student

  xf, xb, xs = inputs(o)
  print(f"teachers: fore in {fore.in_dim} ({xf.shape[1]}), back in {back.in_dim} ({xb.shape[1]}); student in {student.in_dim} ({xs.shape[1]})", flush=True)
  with torch.no_grad():
    d0 = (student(xs) - fore(xf)).abs().max().item()
  print(f"student - forehand teacher at the start: max |diff| {d0:.2e}", flush=True)

  stats = {0: [], 1: []}
  orig = RallyState.reset
  def reset(self, env_ids):
    ids = torch.as_tensor(env_ids, device=dev) if env_ids is not None else torch.arange(env.num_envs, device=dev)
    for i, h, l in zip(ids.tolist(), (self.hits[ids] > 0).tolist(), self.landed[ids].tolist()):
      stats[int(cmd.stroke_backhand[i] > 0.5)].append((h, l))
    return orig(self, env_ids)
  RallyState.reset = reset

  os.makedirs(a.out, exist_ok=True)
  for it in range(start, a.iters + 1):
    beta = max(0.0, 1.0 - it / max(a.beta_iters, 1))
    X, Y = [], []
    for _ in range(a.steps):
      with torch.no_grad():
        bh = (cmd.stroke_backhand > 0.5).unsqueeze(-1)
        t_act = torch.where(bh, back(xb), fore(xf))
        s_act = student(xs)
        use_t = (torch.rand(env.num_envs, 1, device=dev) < beta)
        act = torch.where(use_t, t_act, s_act)
      X.append(xs.clone()); Y.append(t_act)
      o, _, _, _ = w.step(act)
      xf, xb, xs = inputs(o)
    X, Y = torch.cat(X), torch.cat(Y)
    for _ in range(a.epochs):
      perm = torch.randperm(len(X), device=dev)
      for j in range(0, len(X), 8192):
        idx = perm[j:j + 8192]
        loss = (student(X[idx]) - Y[idx]).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    if it % 25 == 0:
      line = f"it {it} beta {beta:.2f} loss {loss.item():.4f}"
      d = {"Distill/beta": beta, "Distill/loss": loss.item()}
      for k, nm in ((0, "fore"), (1, "back")):
        r = np.array(stats[k][-2000:], dtype=float) if stats[k] else np.zeros((0, 2))
        if len(r):
          line += f" | {nm} touched {r[:, 0].mean():.0%} landed {r[:, 1].mean():.0%} (n {len(r)})"
          d[f"Distill/{nm}_touched"] = r[:, 0].mean(); d[f"Distill/{nm}_landed"] = r[:, 1].mean()
      print(line, flush=True)
      if wb is not None:
        wb.log(d, step=it)
    if it % a.save_every == 0 or it == a.iters:
      out = dict(ck_f); out["actor_state_dict"] = student.state_into(ck_f["actor_state_dict"]); out["iter"] = it
      out.pop("optimizer_state_dict", None)
      torch.save(out, os.path.join(a.out, f"model_{it}.pt"))


if __name__ == "__main__":
  main()
