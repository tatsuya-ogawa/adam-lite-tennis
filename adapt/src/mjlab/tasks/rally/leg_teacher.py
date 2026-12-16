"""A goal policy (Mjlab-GoalAMP-Flat-Unitree-G1) as the rally policy's leg teacher while it runs.

    ADAPT_RALLY_LEG_TEACHER = "goal_model.pt,lam[,d_min=0.5,t_min=0.6]"

The rally policies stamp at ~9-10 steps/s with 0.24 m steps and run 60 deg off their travel at
speed, and no reward or AMP change moved that (v42c-v46e). The goal policy (v8a) runs 5 steps/s,
0.30 m, forward 62% of the time above 1 m/s. Here it is run inside the rally env on the rally's
own state, asked to get to the stance target by the time the ball is due, and its leg joint
targets become a regression target for the rally actor's leg outputs (PPO loss += lam * mean
squared error, in ppo.py), only while running: an incoming ball, more than d_min from the stance,
more than t_min s before contact. The swing and everything near the stance stay the rally's own.

The teacher sees what it saw in training: the point and the time left, a goal heading (the
direction to the point while running, as ADAPT_GOAL_YAW_SWITCH showed it), and the tracking
proprioception with the joint targets actually applied as its last action. Needs the legs driven
directly (ADAPT_RALLY_LEG_DIRECT_SCHEDULE=1,1,1), so a leg output is a joint target.

The observation group "leg_teacher" holds [target, weight] over the whole action vector, the
weight being 1 on the leg outputs while running and 0 elsewhere.
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn as nn

SPEC = os.environ.get("ADAPT_RALLY_LEG_TEACHER", "")


class _Actor(nn.Module):
  def __init__(self, sd: dict):
    super().__init__()
    self.register_buffer("mean", sd["obs_normalizer._mean"].clone())
    self.register_buffer("std", sd["obs_normalizer._std"].clone())
    idx = sorted(int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight"))
    self.layers = nn.ModuleList()
    for i in idx:
      w = sd[f"mlp.{i}.weight"]
      lin = nn.Linear(w.shape[1], w.shape[0])
      lin.weight.data.copy_(w); lin.bias.data.copy_(sd[f"mlp.{i}.bias"])
      self.layers.append(lin)
    for p in self.parameters():
      p.requires_grad_(False)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = ((x - self.mean) / (self.std + 1e-2)).clamp(-20, 20)
    for k, lin in enumerate(self.layers):
      x = lin(x)
      if k < len(self.layers) - 1:
        x = nn.functional.elu(x)
    return x


def _wrap(a: torch.Tensor) -> torch.Tensor:
  return torch.atan2(torch.sin(a), torch.cos(a))


class _State:
  def __init__(self, env, term):
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_ACTION_SCALE
    from mjlab.utils.lab_api.string import resolve_matching_names_values

    parts = SPEC.split(",")
    self.lam = float(parts[1])
    self.d_min = float(parts[2]) if len(parts) > 2 else 0.5
    self.t_min = float(parts[3]) if len(parts) > 3 else 0.6
    # ADAPT_RALLY_LEG_TEACHER_COOP = "min_level,v_ok": teach only in rally mode (the episode's ADAPT_RALLY_COOP
    # level >= min_level) and only runs the teacher makes at v_ok m/s (d / v_ok + t_min < time left), so the
    # calm run is asked only where it costs no reach (v47: taught on every run, it stopped reaching far balls).
    cs = os.environ.get("ADAPT_RALLY_LEG_TEACHER_COOP")
    self.coop = [float(v) for v in cs.split(",")] if cs else None
    assert term.cfg.leg_direct_schedule is not None and term.cfg.leg_direct_schedule[1] >= 1.0, \
      "ADAPT_RALLY_LEG_TEACHER needs ADAPT_RALLY_LEG_DIRECT_SCHEDULE=1,1,1"
    dev = env.device
    with torch.inference_mode(False):
      sd = torch.load(parts[0], map_location="cpu", weights_only=False)["actor_state_dict"]
      self.actor = _Actor(sd).to(dev).eval()
    robot = env.scene["robot"]
    jn = list(robot.joint_names)
    ids, _, vals = resolve_matching_names_values(G1_ACTION_SCALE, jn)
    self.t_scale = torch.ones(len(jn), device=dev)
    self.t_scale[ids] = torch.tensor(vals, device=dev)
    # The rally action's joints (its target order) in the robot's joint order.
    names = list(term._target_names)
    self.r2j = torch.tensor([jn.index(n) for n in names], device=dev)
    body = term._body_ids.tolist()
    keep = term._res_keep.tolist() if term._res_keep is not None else [True] * len(body)
    res_body = [b for b, k in zip(body, keep) if k]
    off0 = term._latent_dim + int(term._wrist_ids.numel()) + int(term._extra_ids.numel())
    leg = [(off0 + r, i) for r, i in enumerate(res_body) if any(k in names[i] for k in ("hip", "knee", "ankle"))]
    self.a_idx = torch.tensor([a for a, _ in leg], device=dev)  # positions in the action vector
    self.t_idx = torch.tensor([i for _, i in leg], device=dev)  # positions in the rally target order
    self.action_dim = env.action_manager.total_action_dim
    assert len(leg) == 12, f"expected 12 leg outputs, got {len(leg)}"


def leg_teacher_obs(env, command_name: str = "rally", action_name: str = "latent") -> torch.Tensor:
  term = env.action_manager.get_term(action_name)
  st = getattr(env, "_leg_teacher_state", None)
  if st is None:
    st = env._leg_teacher_state = _State(env, term)
  cmd = env.command_manager.get_term(command_name)
  robot = env.scene["robot"]
  n = env.num_envs
  root = robot.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
  q = robot.data.root_link_quat_w
  w_, x_, y_, z_ = q.unbind(-1)
  yaw = torch.atan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_))
  to = cmd.target_stance[:, :2] - root
  c, s = torch.cos(yaw), torch.sin(yaw)
  dx, dy = c * to[:, 0] + s * to[:, 1], -s * to[:, 0] + c * to[:, 1]
  d = to.norm(dim=-1)
  t = cmd.time_to_contact
  incoming = t < cmd.cfg.max_time_to_contact - 1e-3
  run = incoming & (d > st.d_min) & (t > st.t_min)
  if st.coop is not None:
    lvl = getattr(cmd, "coop_level", None)
    lvl = lvl if lvl is not None else torch.zeros_like(t)
    run = run & (lvl >= st.coop[0]) & (t > st.t_min + d / st.coop[1])
  shown = torch.where(run, torch.atan2(to[:, 1], to[:, 0]), torch.zeros_like(yaw))
  dyaw = _wrap(shown - yaw)
  # The joint targets actually applied, in the teacher's action units.
  scale = term._scale if torch.is_tensor(term._scale) else torch.full((n, st.r2j.numel()), float(term._scale), device=env.device)
  offset = term._offset if torch.is_tensor(term._offset) else torch.full((n, st.r2j.numel()), float(term._offset), device=env.device)
  default = robot.data.default_joint_pos.expand(n, -1)
  q_applied = default.clone()
  q_applied[:, st.r2j] = term._processed_actions
  last = (q_applied - default) / st.t_scale
  if st.actor.layers[0].in_features == 117:
    # A planner-preview goal policy (ADAPT_GOAL_PLAN, v13+): its own observation as the rally's
    # runner rebuilds it (IMU velocities, biased joints, the plan; v47's teacher here saw root
    # velocities): the stance, facing the net, due t_min s before contact (the runner's hand-off),
    # acceleration 5.0 and the turn over the last 1 s as v14b+ trained.
    from mjlab.tasks.rally.runner import goal_actor_obs
    obs = goal_actor_obs(env, cmd.target_stance[:, :2] + env.scene.env_origins[:, :2], torch.zeros_like(t),
                         t - st.t_min, last, 5.0, 1.0)
  else:
    obs = torch.cat([
      torch.stack([dx, dy, torch.sin(dyaw), torch.cos(dyaw), t.clamp(-1.0, 4.0)], dim=-1),
      robot.data.projected_gravity_b,
      robot.data.root_link_lin_vel_b,
      robot.data.root_link_ang_vel_b,
      robot.data.joint_pos - default,
      robot.data.joint_vel - robot.data.default_joint_vel.expand(n, -1),
      last,
    ], dim=-1)
  with torch.no_grad():
    a_t = st.actor(obs)
  q_t = default + st.t_scale * a_t
  tgt = torch.zeros(n, st.action_dim, device=env.device)
  wgt = torch.zeros_like(tgt)
  rj = st.r2j[st.t_idx]
  tgt[:, st.a_idx] = (q_t[:, rj] - offset[:, st.t_idx]) / scale[:, st.t_idx]
  wgt[:, st.a_idx] = run.float().unsqueeze(-1)
  return torch.cat([tgt, wgt], dim=-1)
