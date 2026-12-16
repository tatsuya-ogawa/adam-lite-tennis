"""Which stroke for the balls near the middle? Data for a learned stroke chooser (same environment as probe_dual_stroke.py).

From the second ball of a point on, a backhand ball whose contact is less than PROBE_CHOICE_Y m to the left of the
robot is played, at random (half each), as a backhand or as a run-around forehand (reset.runaround_rows). At that
moment (the previous ball just ended: the decision time) it records what the robot knows, and when the ball ends,
whether it was touched and landed. The first ball of a point is left alone (no run-around).

Rows saved to <out>.npz: features (see FEAT), run-around (1) or backhand (0), touched, landed.

    cd adapt && env <probe_student.sh's environment> uv run python ../tools/probe_stroke_choice.py \\
      <first model.pt> <second model.pt> <steps> <mode: dual|student> <out>
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_dual_stroke import Actor, range_switch  # noqa: E402
from stroke_chooser import FEAT, features, hook  # noqa: E402

Y = float(os.environ.get("PROBE_CHOICE_Y", "1.0"))


def main():
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.rally.mdp import RallyState
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
  T = "Mjlab-Rally-Flat-Unitree-G1"; dev = "cuda:0"
  steps = int(sys.argv[3]); mode = sys.argv[4]; out = sys.argv[5]
  os.environ.pop("ADAPT_RALLY_RUNAROUND_Y", None)
  cfg = load_env_cfg(T, play=False); ag = load_rl_cfg(T); cfg.scene.num_envs = 512
  cfg.observations["actor"].enable_corruption = False
  env = ManagerBasedRlEnv(cfg=cfg, device=dev); w = RslRlVecEnvWrapper(env, clip_actions=ag.clip_actions)
  fh, bh = Actor(sys.argv[1], dev), Actor(sys.argv[2], dev)
  if os.environ.get("PROBE_STEP"):
    env.common_step_counter = int(float(os.environ["PROBE_STEP"]))
  cmd = env.command_manager.get_term("rally"); set_range = range_switch(env, dev)
  n = env.num_envs
  pending_new: dict = {}   # env -> (features, run-around) for the ball being fed now
  pending: dict = {}       # env -> (features, run-around) for the ball in play
  rows = []

  def decide(ids, rws, cand):  # half each, at random; remember what the robot knew
    f = features(env, cmd, ids, rws, cand)
    ra = torch.rand(len(f), device=rws.device) < 0.5
    for k, e in enumerate(ids[cand].tolist()):
      pending_new[e] = (f[k].cpu().numpy(), float(ra[k]))
    return ra
  hook(env, decide, Y)

  orig = RallyState.reset

  def reset(self, env_ids):
    ids = torch.as_tensor(env_ids, device=dev) if env_ids is not None else torch.arange(n, device=dev)
    for e in ids.tolist():
      if e in pending:
        f, ra = pending.pop(e)
        rows.append(np.concatenate([f, [ra, float(self.hits[e] > 0), float(self.landed[e])]]))
      if e in pending_new:
        pending[e] = pending_new.pop(e)
    return orig(self, env_ids)
  RallyState.reset = reset

  obs = w.get_observations()
  for it in range(steps):
    if mode == "student":
      act = fh(torch.cat([obs["goal_obs"], obs["actor"]], -1))
    else:
      use_bh = (cmd.stroke_backhand > 0.5).unsqueeze(-1)
      # the forehand reads the stroke flag too when it was trained with it (as probe_dual_stroke.py)
      fa_ = obs["actor"] if fh.n_in == obs["goal_obs"].shape[1] + obs["actor"].shape[1] else obs["actor"][:, :-1]
      act = torch.where(use_bh, bh(obs["actor"]), fh(torch.cat([obs["goal_obs"], fa_], -1)))
    set_range(cmd.stroke_backhand > 0.5)
    obs, _, _, _ = w.step(act)
    if (it + 1) % 2000 == 0:
      np.savez(out, rows=np.array(rows), feat=np.array(FEAT))
      print(f"step {it + 1}: {len(rows)} choices", flush=True)
  a = np.array(rows)
  np.savez(out, rows=a, feat=np.array(FEAT))
  print(f"mode {mode}; {len(a)} choices (contact < {Y} m left, from the second ball)")
  for lo, hi in ((-9.0, 0.3), (0.3, 0.6), (0.6, Y)):
    for pv, pn in ((0.0, "after FH"), (1.0, "after BH")):
      x = a[(a[:, 2] >= lo) & (a[:, 2] < hi) & (a[:, 6] == pv)]
      r, b = x[x[:, 12] > 0.5], x[x[:, 12] < 0.5]
      if len(r) < 5 or len(b) < 5:
        continue
      print(f"  contact {lo}-{hi} m {pn}: run-around forehand {len(r)} landed {r[:, 14].mean():.0%} | "
            f"backhand {len(b)} landed {b[:, 14].mean():.0%}")


if __name__ == "__main__":
  main()
