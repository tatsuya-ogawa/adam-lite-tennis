"""Stroke choice for the balls near the middle: backhand or run-around forehand, decided per ball.

The decision is taken when the next ball is fed (commands._refeed -> reset.runaround_rows), for backhand balls whose
contact is less than Y m to the left of the robot, from the second ball of a point on (the first ball is left alone).
`features` is what the robot knows then (FEAT); `convert` turns the chosen rows into run-around forehands as
reset.runaround_rows does (the nearest forehand clip, moved to the ball's contact).

install(env, chooser_pt) plugs a chooser fitted by fit_stroke_choice.py into the environment: run-around where the
network rates the run-around forehand's landing higher than the backhand's.
"""
import os

import numpy as np
import torch

FEAT = ["t_contact", "cx", "cy", "cz", "stance_dx", "stance_dy", "prev_bh", "pelvis_x", "pelvis_y", "vx", "vy",
        "heading"]


def features(env, cmd, ids, rws, cand):
  """Decision-time features (FEAT) of the candidate rows: the ball's contact rows, the previous stroke, the pelvis."""
  robot = env.scene["robot"]; ip = list(robot.body_names).index("pelvis")
  e_c = ids[cand]
  p = robot.data.body_link_pos_w[e_c, ip, :2] - env.scene.env_origins[e_c, :2]
  v = robot.data.body_link_lin_vel_w[e_c, ip, :2]
  q = robot.data.body_link_quat_w[e_c, ip]
  hd = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
  return torch.cat([rws[cand, 0:6], (cmd.stroke_backhand[e_c] > 0.5).float().unsqueeze(1), p, v, hd.unsqueeze(1)], 1)


def convert(swing, rws, ra):
  """reset.runaround_rows' return for the rows `ra`: the nearest forehand clip, moved to the ball's contact."""
  fhi = torch.nonzero(swing[:, 6] < 0.5).flatten()
  key = lambda r: torch.cat([r[:, 1:4], 0.5 * r[:, 0:1]], 1)
  j = fhi[torch.cdist(key(rws[ra]), key(swing[fhi])).argmin(1)]
  new = swing[j].clone()
  new[:, 4:6] += rws[ra, 1:3] - new[:, 1:3]
  new[:, 1:4] = rws[ra, 1:4]
  return ra, j, new


def hook(env, decide, y=1.0):
  """Route the run-around choice through decide(ids, rws, cand) -> bool rows (run-around) for the candidates."""
  from mjlab.tasks.rally import reset as rreset
  cmd = env.command_manager.get_term("rally"); dev = env.device
  cur = {"ids": None}

  def chooser(swing, rws):
    ids = cur["ids"]
    if ids is None or swing is None or swing.shape[1] <= 6:
      return None
    cand = (rws[:, 6] > 0.5) & (rws[:, 2] < y)
    if not bool(cand.any()):
      return None
    ra = torch.zeros_like(cand)
    ra[cand] = decide(ids, rws, cand)
    if not bool(ra.any()):
      return None
    return convert(swing, rws, ra)
  rreset.runaround_rows = chooser
  os.environ["ADAPT_RALLY_RUNAROUND_Y"] = str(y)  # only gates the call sites; the chooser decides

  orig_refeed = type(cmd)._refeed

  def refeed(self, env_ids):
    cur["ids"] = torch.as_tensor(env_ids, device=dev, dtype=torch.long)
    try:
      return orig_refeed(self, env_ids)
    finally:
      cur["ids"] = None
  type(cmd)._refeed = refeed


def load(path, dev):
  d = torch.load(path, weights_only=False)
  net = torch.nn.Sequential(torch.nn.Linear(len(d["feat"]) + 1, 32), torch.nn.ELU(), torch.nn.Linear(32, 32),
                            torch.nn.ELU(), torch.nn.Linear(32, 1)).to(dev)
  net.load_state_dict(d["net"]); net.eval()
  mu = torch.tensor(np.asarray(d["mu"]), dtype=torch.float32, device=dev)
  sd = torch.tensor(np.asarray(d["sd"]), dtype=torch.float32, device=dev)
  return net, mu, sd


def install(env, path, y=1.0):
  cmd = env.command_manager.get_term("rally")
  net, mu, sd = load(path, env.device)
  stats = {"cand": 0, "ra": 0}

  def decide(ids, rws, cand):
    xs = (features(env, cmd, ids, rws, cand) - mu) / sd
    with torch.no_grad():
      z = torch.zeros(len(xs), 1, device=xs.device)
      ra = net(torch.cat([xs, z + 1], 1)).squeeze(-1) > net(torch.cat([xs, z], 1)).squeeze(-1)
    stats["cand"] += len(ra); stats["ra"] += int(ra.sum())
    return ra
  hook(env, decide, y)
  return stats
