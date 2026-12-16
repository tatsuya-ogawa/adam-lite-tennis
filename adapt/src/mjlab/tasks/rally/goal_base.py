"""A rally policy grown from a goal policy (Mjlab-GoalAMP-Flat-Unitree-G1, ADAPT_GOAL_PLAN): one network
that runs as the goal policy does and plays the stroke as the rally policy does, with no hand-off.

    ADAPT_RALLY_GOAL_BASE = "t_ho,d_min"

The actor sees the goal policy's own observation first ("goal_obs": the stance, facing the net, due
t_ho s before contact, the plan, IMU velocities, gravity, joints and its last action as it would
have given it) and then the rally's ("actor", the stroke flag last for the gated experts). Built by
LATENT tools/make_goal_base_ckpt.py: each expert is the goal policy's network, its first layer
widened with zero columns for the rally's inputs and its head mapped into the rally's action units,
so it starts as the goal policy exactly.

"teacher_phase" is 1 where the run is the goal policy's (an incoming ball, the stance more than
d_min m away, more than t_ho s before contact) and 0 where it is the rally's: the dual teacher in
ppo.py (ADAPT_RALLY_DUAL_TEACHER) imitates the goal policy there and the rally policy elsewhere.
"""
from __future__ import annotations

import os

import torch

SPEC = os.environ.get("ADAPT_RALLY_GOAL_BASE", "")


def _spec() -> tuple[float, float]:
  p = SPEC.split(",")
  return float(p[0]), float(p[1])


def _scale(env) -> torch.Tensor:
  sc = getattr(env, "_goal_base_scale", None)
  if sc is None:
    if os.environ.get("ADAPT_RALLY_ROBOT", "g1") == "adam":
      from mjlab.asset_zoo.robots.pnd_adam.adam_constants import ADAM_ACTION_SCALE as G1_ACTION_SCALE
    else:
      from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_ACTION_SCALE
    from mjlab.utils.lab_api.string import resolve_matching_names_values
    jn = list(env.scene["robot"].joint_names)
    ids, _, vals = resolve_matching_names_values(G1_ACTION_SCALE, jn)
    sc = torch.ones(len(jn), device=env.device)
    sc[ids] = torch.tensor(vals, device=env.device)
    env._goal_base_scale = sc
  return sc


def goal_obs(env, command_name: str = "rally", action_name: str = "latent") -> torch.Tensor:
  from mjlab.tasks.rally.runner import goal_actor_obs
  t_ho, _ = _spec()
  cmd = env.command_manager.get_term(command_name)
  term = env.action_manager.get_term(action_name)
  robot = env.scene["robot"]
  jn = list(robot.joint_names)
  r2j = getattr(env, "_goal_base_r2j", None)
  if r2j is None:
    r2j = env._goal_base_r2j = torch.tensor([jn.index(nm) for nm in term._target_names], device=env.device)
  # Its last action: the joint targets applied, in the goal policy's units.
  q = robot.data.default_joint_pos.clone()
  q[:, r2j] = term._processed_actions
  last = (q - robot.data.default_joint_pos) / _scale(env)
  t = cmd.time_to_contact
  return goal_actor_obs(env, cmd.target_stance[:, :2] + env.scene.env_origins[:, :2], torch.zeros_like(t),
                        t - t_ho, last, 5.0, 1.0)


def teacher_phase(env, command_name: str = "rally") -> torch.Tensor:
  t_ho, d_min = _spec()
  # ADAPT_RALLY_TEACHER_PHASE_T: the run hands over this many s before contact instead of t_ho (the goal
  # observation's deadline stays t_ho). Falls after the run come within 0.8 s of contact, the body still at the
  # run's speed (LATENT tools/probe_dual_stroke.py run phase); an earlier hand-over leaves the braking to the rally.
  t_ho = float(os.environ.get("ADAPT_RALLY_TEACHER_PHASE_T") or t_ho)
  cmd = env.command_manager.get_term(command_name)
  robot = env.scene["robot"]
  t = cmd.time_to_contact
  incoming = t < cmd.cfg.max_time_to_contact - 1e-3
  d = (cmd.target_stance[:, :2] + env.scene.env_origins[:, :2] - robot.data.root_link_pos_w[:, :2]).norm(dim=-1)
  return (incoming & (d > d_min) & (t > t_ho)).float().unsqueeze(-1)
