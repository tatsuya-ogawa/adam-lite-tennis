"""Footwork before the contact, forehand against backhand (same environment as probe_dual_stroke.py).

For each ball touched, from the moment the ball is put in play to the first contact: how far the pelvis
moved (net), how many touchdowns the feet made (an ankle rising more than LIFT above its standing height
and coming down), and how far the feet travelled on the ground in total (both feet, horizontal). Split by
stroke and by how far the pelvis had to move (near balls: footwork without a run), with the last 0.6 s
before contact on its own (the adjusting steps).

    cd adapt && env <probe_student.sh's environment> uv run python ../tools/probe_stroke_feet.py \\
      <first model.pt> <second model.pt> [steps] [mode: dual|student]
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_dual_stroke import Actor, range_switch  # noqa: E402

LIFT = 0.03          # m above the standing ankle height that counts as a foot in the air
LAST = 0.6           # s before contact for the "adjusting" window
BINS = ((0.0, 0.3), (0.3, 0.8), (0.8, 9.0))


def main():
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.rally.mdp import RallyState
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
  T = "Mjlab-Rally-Flat-Unitree-G1"; dev = "cuda:0"
  mode = sys.argv[4] if len(sys.argv) > 4 else "dual"
  cfg = load_env_cfg(T, play=False); ag = load_rl_cfg(T); cfg.scene.num_envs = 512
  cfg.observations["actor"].enable_corruption = False
  env = ManagerBasedRlEnv(cfg=cfg, device=dev); w = RslRlVecEnvWrapper(env, clip_actions=ag.clip_actions)
  fh, bh = Actor(sys.argv[1], dev), Actor(sys.argv[2], dev)
  if os.environ.get("PROBE_STEP"):
    env.common_step_counter = int(float(os.environ["PROBE_STEP"]))
  cmd = env.command_manager.get_term("rally"); set_range = range_switch(env, dev)
  robot = env.scene["robot"]; names = list(robot.body_names)
  ip = names.index("pelvis"); ia = [names.index("left_ankle_roll_link"), names.index("right_ankle_roll_link")]
  dt = env.step_dt; n = env.num_envs; H = int(round(10.0 / dt)); nl = int(round(LAST / dt))

  obs = w.get_observations()
  z0 = float(robot.data.body_link_pos_w[:, ia, 2].median())
  # per-env rolling history since the ball was put in play
  hist_p = torch.zeros(H, n, 2, device=dev); hist_f = torch.zeros(H, n, 2, 3, device=dev)
  t_in = torch.zeros(n, dtype=torch.long, device=dev)
  last_balls = cmd._balls_done.clone()
  hit_before = torch.zeros(n, dtype=torch.bool, device=dev)
  rows = []  # (backhand, pelvis net move, duration s, touchdowns, foot travel, td last, travel last, landed later -1)
  steps = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
  for _ in range(steps):
    if mode == "student":
      act = fh(torch.cat([obs["goal_obs"], obs["actor"]], -1))
    else:
      use_bh = (cmd.stroke_backhand > 0.5).unsqueeze(-1)
      act = torch.where(use_bh, bh(obs["actor"]), fh(torch.cat([obs["goal_obs"], obs["actor"][:, :-1]], -1)))
    set_range(cmd.stroke_backhand > 0.5)
    obs, _, dones, _ = w.step(act)
    st = RallyState.get(env)
    pos = robot.data.body_link_pos_w
    new_ball = (cmd._balls_done != last_balls) | dones.bool()
    t_in = torch.where(new_ball, torch.zeros_like(t_in), t_in + 1)
    hit_before = hit_before & ~new_ball
    k = (t_in % H)
    hist_p[k, torch.arange(n, device=dev)] = pos[:, ip, :2]
    hist_f[k, torch.arange(n, device=dev)] = pos[:, ia, :]
    first_hit = (st.hits > 0) & ~hit_before & ~new_ball & (t_in > 5) & (t_in < H)
    for e in torch.nonzero(first_hit).flatten().tolist():
      L = int(t_in[e]) + 1
      idx = (torch.arange(L, device=dev) + (int(t_in[e]) - L + 1)) % H
      p = hist_p[idx, e].cpu().numpy(); f = hist_f[idx, e].cpu().numpy()  # (L, 2), (L, 2, 3)
      air = f[:, :, 2] > z0 + LIFT
      td = (air[:-1] & ~air[1:])  # (L-1, 2) touchdowns
      step_xy = np.linalg.norm(np.diff(f[:, :, :2], axis=0), axis=-1)  # (L-1, 2)
      j = max(0, L - 1 - nl)
      rows.append((float(cmd.stroke_backhand[e] > 0.5), float(np.linalg.norm(p[-1] - p[0])), L * dt,
                   float(td.sum()), float(step_xy.sum()), float(td[j:].sum()), float(step_xy[j:].sum()),
                   float(np.linalg.norm(p[-1] - p[max(0, L - 1 - nl)]))))
    hit_before = hit_before | (st.hits > 0)
    last_balls = cmd._balls_done.clone()

  a = np.array(rows)
  print(f"mode {mode}; contacts {len(a)}; standing ankle height {z0:.3f} m, lift {LIFT} m; last window {LAST} s")
  for nm, s in (("forehand", a[a[:, 0] < 0.5]), ("backhand", a[a[:, 0] > 0.5])):
    print(f" {nm}: {len(s)} contacts")
    for lo, hi in BINS:
      m = (s[:, 1] >= lo) & (s[:, 1] < hi)
      if m.sum() < 5:
        continue
      x = s[m]
      print(f"   pelvis moved {lo}-{hi} m ({m.sum()}): to contact {x[:, 2].mean():.2f} s, touchdowns {x[:, 3].mean():.1f} "
            f"({x[:, 3].sum() / x[:, 2].sum():.1f}/s), feet travel {x[:, 4].mean():.2f} m | last {LAST} s: "
            f"touchdowns {x[:, 5].mean():.2f}, feet travel {x[:, 6].mean():.2f} m, pelvis {x[:, 7].mean():.2f} m, "
            f"no touchdown {np.mean(x[:, 5] == 0):.0%}")


if __name__ == "__main__":
  main()
