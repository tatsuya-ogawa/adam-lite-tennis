"""Dash drills: a share of the first balls start with a run the robot is taught how to do.

ADAPT_RALLY_DASH = "share,ramp_steps[,skip_s,setup_s,max_tilt_deg,max_ball_s]" with ADAPT_RALLY_DASH_CLIPS = a
directory of dash clips (tools: MotionBricks turn -> run -> turn back, simulated by SONIC so the
motion is one a G1 can do; keys phase50 0 idle / 1 run / 2 stop / 3 idle). In a drill the robot
starts facing the net where the clip starts, the forehand ball is moved so its stance is where the
clip ends, and it arrives when the clip has come to rest plus setup_s (clips that would make that
later than max_ball_s, default 3.5 s, are left out: the bounced feed integrates drag backward from
the bounce, which blows up past ~1/(k|v|), and feeds due after ~4 s came out NaN). The clips start
idling for 1.0 s, so skip_s defaults to that. While the clip runs, the
reward term dash_track scores how closely the pelvis travel, its velocity and heading, the leg
joints and the feet (relative to the pelvis) follow it, each through a 0-1 kernel; it fades out
over 0.4 s once the clip is at rest, so the swing is left to the rally's own rewards. Its weight
ramps in over ramp_steps env steps. The clip is never in the actor's observation (the actor sees
the stance and time as for any ball); the critic sees it through dash_obs.

The turned spawns taught where to go, not how: under domain randomisation the policy ran far
balls diagonally (forward share of fast frames 6-13%), slower forward than sideways (p99 2.07 m/s
forward), where the SONIC-simulated dashes run 2.4-2.8 m/s at 0.6-0.7 m a step.
"""
from __future__ import annotations

import glob
import math
import os

import numpy as np
import torch

LEGS = [f"{s}_{j}_joint" for s in ("left", "right") for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
FADE = 20  # frames (0.4 s at 50 Hz)


def _yaw(q):
  w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
  return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _wrap(a):
  return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def cfg():
  s = os.environ.get("ADAPT_RALLY_DASH")
  if not s:
    return None
  v = [float(x) for x in s.split(",")]
  return {"share": v[0], "ramp": v[1], "skip": v[2] if len(v) > 2 else 1.0,
          "setup": v[3] if len(v) > 3 else 0.3, "max_tilt": v[4] if len(v) > 4 else 35.0,
          "max_ball": v[5] if len(v) > 5 else 3.5}


class DashLib:
  """The clips as padded tensors, frame-indexed at 50 Hz, in the frame the clip starts in."""

  def __init__(self, directory: str, device, skip_s: float, max_tilt_deg: float, max_stop_s: float = 1e9):
    files = sorted(glob.glob(os.path.join(directory, "*.npz")))
    disp, vel, yaw, legs, feet, n, stop = [], [], [], [], [], [], []
    skip = int(round(skip_s * 50))
    for f in files:
      d = np.load(f, allow_pickle=True)
      bn = [str(b) for b in d["body_names"]]; jn = [str(j) for j in d["joint_names"]]
      P = d["body_pos_w"][skip:].astype(np.float32); Q = d["body_quat_w"][skip:].astype(np.float32)
      w, x, y, z = Q[:, 0].T
      up_z = 1 - 2 * (x * x + y * y)
      if np.degrees(np.arccos(np.clip(up_z, -1, 1))).max() > max_tilt_deg:
        continue
      ph = d["phase50"][skip:]
      at_rest = np.nonzero(ph >= 3)[0]
      if not len(at_rest) or at_rest[0] * 0.02 > max_stop_s:
        continue
      py = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
      c, s_ = np.cos(py), np.sin(py)
      rel = []
      for b in FEET:
        r = P[:, bn.index(b)] - P[:, 0]
        rel.append(np.stack([c * r[:, 0] + s_ * r[:, 1], -s_ * r[:, 0] + c * r[:, 1], r[:, 2]], -1))
      disp.append(P[:, 0, :2] - P[0, 0, :2]); vel.append(np.gradient(P[:, 0, :2], 0.02, axis=0))
      yaw.append(py); legs.append(d["joint_pos"][skip:, [jn.index(j) for j in LEGS]]); feet.append(np.stack(rel, 1))
      n.append(len(P)); stop.append(int(at_rest[0]))
    if not n:
      raise ValueError(f"no usable dash clips in {directory}")
    T = max(n)
    def pad(a):
      out = np.zeros((len(a), T) + a[0].shape[1:], np.float32)
      for i, x in enumerate(a):
        out[i, :len(x)] = x; out[i, len(x):] = x[-1]
      return torch.tensor(out, device=device)
    self.disp, self.vel, self.yaw, self.legs, self.feet = pad(disp), pad(vel), pad(yaw), pad(legs), pad(feet)
    self.n = torch.tensor(n, device=device); self.stop = torch.tensor(stop, device=device)
    self.end = torch.stack([self.disp[i, s] for i, s in enumerate(stop)])
    self.T = T
    print(f"[INFO] dash drills: {len(n)} clips of {len(files)} (tilt <= {max_tilt_deg} deg, at rest by {max_stop_s:.2f} s), {T} frames max")


def lib(env):
  c = cfg()
  if c is None:
    return None
  L = getattr(env, "_dash_lib", None)
  if L is None:
    L = DashLib(os.environ["ADAPT_RALLY_DASH_CLIPS"], env.device, c["skip"], c["max_tilt"], c["max_ball"] - c["setup"])
    env._dash_lib = L
    env._dash_k = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
    env._dash_xy0 = torch.zeros(env.num_envs, 2, device=env.device)
  return L


def setup(env, env_ids, root, sw, cand):
  """At reset: turn a share of the candidate first balls into drills. root (n,7) world, sw (n,·) the
  swing rows (contact and travel relative to root); both are edited in place. Returns the drill mask
  and, for those, the clip's starting heading (the caller sets the body to it)."""
  L = lib(env)
  n = len(env_ids)
  m = torch.zeros(n, dtype=torch.bool, device=env.device)
  if L is None:
    return m, None
  env._dash_k[env_ids] = -1
  c = cfg()
  m = cand & (torch.rand(n, device=env.device) < c["share"])
  if not bool(m.any()):
    return m, None
  k = int(m.sum())
  kk = torch.randint(0, len(L.n), (k,), device=env.device)
  end = L.end[kk]
  old = root[m, :2].clone()
  stance = old + sw[m, 4:6]
  new = stance - end
  root[m, 0] = new[:, 0]; root[m, 1] = new[:, 1]
  sw[m, 1:3] += old - new
  sw[m, 4:6] = end
  t_ball = L.stop[kk].float() * 0.02 + c["setup"]
  sw[m, 0] = torch.maximum(sw[m, 0], t_ball)
  yaw0 = L.yaw[kk, 0]
  ids = env_ids[m]
  env._dash_k[ids] = kk
  env._dash_xy0[ids] = new - env.scene.env_origins[ids, :2]
  if getattr(env, "_sgs_cfg", None) is not None:
    env._sgs_cfg[ids] = -1
    env._sgs_speed_u[ids] = torch.rand(k, device=env.device)
  return m, yaw0


def _state(env):
  """Per env: clip index (or -1), frame, and the active weight (fade x ramp)."""
  L = getattr(env, "_dash_lib", None)
  if L is None:
    return None
  k = env._dash_k
  on = k >= 0
  kc = k.clamp(min=0)
  f = env.episode_length_buf.long().clamp(max=L.T - 1)
  stop = L.stop[kc]
  fade = (1.0 - (f - stop).clamp(min=0).float() / FADE).clamp(min=0.0)
  ramp = min(1.0, float(env.common_step_counter) / max(cfg()["ramp"], 1.0))
  return L, on, kc, f, fade * on.float() * ramp


def sigma():
  """Kernel widths (travel m, velocity m/s, heading rad, leg joints rad, feet m), from
  ADAPT_RALLY_DASH_SIGMA. The first widths sat in the kernels' flat tails where the policy was
  (heading 62 deg off -> 0.01, legs 0.11, feet 0.05), so drills changed nothing in 1300 its."""
  s = os.environ.get("ADAPT_RALLY_DASH_SIGMA")
  return tuple(float(x) for x in s.split(",")) if s else (0.4, 0.8, 0.5, 0.3, 0.15)


def kernels(env, L, kc, f) -> torch.Tensor:
  """(num_envs, 5): travel, velocity, heading, legs, feet, each 0-1, against frame f of clip kc."""
  robot = env.scene["robot"]
  xy = robot.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
  disp = xy - env._dash_xy0
  v = robot.data.root_link_lin_vel_w[:, :2]
  yaw = _yaw(robot.data.root_link_quat_w)
  ids = getattr(env, "_dash_leg_ids", None)
  if ids is None:
    ids = torch.tensor([robot.joint_names.index(j) for j in LEGS], device=env.device)
    env._dash_leg_ids = ids
    env._dash_feet_ids = [robot.body_names.index(b) for b in FEET]
  s1, s2, s3, s4, s5 = sigma()
  k1 = torch.exp(-((disp - L.disp[kc, f]).norm(dim=-1) / s1) ** 2)
  k2 = torch.exp(-((v - L.vel[kc, f]).norm(dim=-1) / s2) ** 2)
  k3 = torch.exp(-(_wrap(yaw - L.yaw[kc, f]) / s3) ** 2)
  k4 = torch.exp(-((robot.data.joint_pos[:, ids] - L.legs[kc, f]) ** 2).mean(-1) / s4 ** 2)
  P = robot.data.body_link_pos_w[:, env._dash_feet_ids] - robot.data.root_link_pos_w[:, None]
  c, s_ = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
  rel = torch.stack([c * P[..., 0] + s_ * P[..., 1], -s_ * P[..., 0] + c * P[..., 1], P[..., 2]], -1)
  k5 = torch.exp(-((rel - L.feet[kc, f]).norm(dim=-1).mean(-1) / s5) ** 2)
  return torch.stack([k1, k2, k3, k4, k5], -1)


def dash_track(env) -> torch.Tensor:
  s = _state(env)
  if s is None:
    return torch.zeros(env.num_envs, device=env.device)
  L, on, kc, f, wgt = s
  r = kernels(env, L, kc, f).mean(-1)
  if not hasattr(env, "_dash_log"):
    env._dash_log = [0.0, 0]
  if bool((wgt > 0).any()):
    env._dash_log[0] += float(r[wgt > 0].mean()); env._dash_log[1] += 1
  return r * wgt


def dash_obs(env) -> torch.Tensor:
  """Critic only: drill flag, the clip's progress, its pelvis velocity (robot heading frame), its
  heading against the robot's (sin, cos), the travel still to match (heading frame) and its leg
  joints minus the robot's; zeros outside drills."""
  out = torch.zeros(env.num_envs, 20, device=env.device)
  s = _state(env)
  if s is None:
    return out
  L, on, kc, f, wgt = s
  if not bool(on.any()):
    return out
  robot = env.scene["robot"]
  xy = robot.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
  yaw = _yaw(robot.data.root_link_quat_w)
  c, s_ = torch.cos(yaw), torch.sin(yaw)
  def head(a):
    return torch.stack([c * a[:, 0] + s_ * a[:, 1], -s_ * a[:, 0] + c * a[:, 1]], -1)
  ids = getattr(env, "_dash_leg_ids", None)
  if ids is None:
    ids = torch.tensor([robot.joint_names.index(j) for j in LEGS], device=env.device)
    env._dash_leg_ids = ids
    env._dash_feet_ids = [robot.body_names.index(b) for b in FEET]
  dy = _wrap(L.yaw[kc, f] - yaw)
  o = torch.cat([on.float()[:, None], (f.float() / L.stop[kc].float().clamp(min=1)).clamp(max=2.0)[:, None],
                 head(L.vel[kc, f]), torch.sin(dy)[:, None], torch.cos(dy)[:, None],
                 head(L.disp[kc, f] - (xy - env._dash_xy0)), L.legs[kc, f] - robot.data.joint_pos[:, ids]], -1)
  return torch.where(on[:, None], o, out)


def turn_cfg():
  """ADAPT_RALLY_DASH_TURN = "weight,t_end_s[,v_ref]": turn drills. In a drill, for its first t_end_s the
  reward turn_drill pays for the pelvis facing the drill's travel (start -> stance, fixed) and for speed
  along it, and the episode is then cut (a time-out, so the value is bootstrapped and nothing tells the
  policy the ball stopped mattering). The drill teaches the start of a far run only: turning round and
  setting off, which the tracking kernels did not move (heading 62 deg off in every drill)."""
  s = os.environ.get("ADAPT_RALLY_DASH_TURN")
  if not s:
    return None
  v = [float(x) for x in s.split(",")]
  return {"weight": v[0], "t_end": v[1], "v_ref": v[2] if len(v) > 2 else 2.5}


def turn_drill(env) -> torch.Tensor:
  """0.5 max(0, cos(pelvis yaw - travel direction)) + 0.5 clip(speed along it / v_ref, 0, 1), in a drill
  before t_end, ramped in like dash_track."""
  s = _state(env)
  c = turn_cfg()
  if s is None or c is None:
    return torch.zeros(env.num_envs, device=env.device)
  L, on, kc, f, _ = s
  act = on & (f < int(round(c["t_end"] * 50)))
  robot = env.scene["robot"]
  d = L.end[kc]
  d = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-3)
  yaw = _yaw(robot.data.root_link_quat_w)
  head = torch.cos(yaw - torch.atan2(d[:, 1], d[:, 0])).clamp(min=0.0)
  spd = ((robot.data.root_link_lin_vel_w[:, :2] * d).sum(-1) / c["v_ref"]).clamp(0.0, 1.0)
  ramp = min(1.0, float(env.common_step_counter) / max(cfg()["ramp"], 1.0))
  if not hasattr(env, "_turn_log"):
    env._turn_log = [0.0, 0.0, 0]
  if bool(act.any()):
    env._turn_log[0] += float(head[act].mean()); env._turn_log[1] += float(spd[act].mean()); env._turn_log[2] += 1
  return (0.5 * head + 0.5 * spd) * act.float() * ramp


def turn_drill_end(env) -> torch.Tensor:
  """The turn drill's cut, t_end into the drill."""
  s = _state(env)
  c = turn_cfg()
  if s is None or c is None:
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  L, on, kc, f, _ = s
  return on & (f >= int(round(c["t_end"] * 50)))
