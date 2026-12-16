"""A goal policy (Mjlab-GoalAMP-Flat-Unitree-G1, ADAPT_GOAL_PLAN) runs the robot to far stances in the rally.

    ADAPT_RALLY_RUNNER = "goal_model.pt,d_min,t_ho,margin[,acc=5.0,yaw_switch=1.0,first=0]"

A later ball (a first one too with first=1) whose stance is more than d_min m from the pelvis when it is
fed is run to by the goal policy: its point is the stance, faced at the net (heading 0), due margin s
before the hand-off; at the hand-off (the ball t_ho s from contact) the rally policy takes over for the
footwork and the stroke. The rally ran from goal v14b's deadline states 0.5 s late much better than at the
deadline (ball 1 landed 61% vs 50%: at the deadline 39% of the runs were still turning 45 deg or more),
hence the margin. While it runs the joint targets are the goal policy's (latent_action.py calls
``override`` after the rally's own); env._runner_on marks those steps.

The goal policy sees what it saw in training (goal_actor_obs, checked against the goal env's own
observation by LATENT tools/check_runner_obs.py): the point and heading in its frame, the time left, the
plan's velocity and heading 0.25-1 s ahead, IMU velocities, gravity, joints and its own last action.

    ADAPT_RALLY_RUNNER_GATE = "scale,floor"

The rally policy decides when it takes over: one more action (the "gate" term, last) moves the hand-off
to t_ho + scale * gate s before contact (no earlier than floor; gate large hands over at once). It is
read one step late, so who drives a step is known when that step's observation is made: the gate of
step k decides step k+1. One way per ball: once the rally has it, it keeps it. PPO counts the gate's
log-probability on the runner's steps and the joints' on the rest.
"""
from __future__ import annotations

import os

import torch

SPEC = os.environ.get("ADAPT_RALLY_RUNNER", "")
GATE = os.environ.get("ADAPT_RALLY_RUNNER_GATE", "")
PLAN_TAUS = (0.25, 0.5, 0.75, 1.0)
HOLD = 1.0  # goal_amp.HOLD: the time left is shown clamped to (-HOLD, 4)


def _yaw(q: torch.Tensor) -> torch.Tensor:
  w, x, y, z = q.unbind(-1)
  return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _wrap(a: torch.Tensor) -> torch.Tensor:
  return torch.atan2(torch.sin(a), torch.cos(a))


def goal_actor_obs(env, target_xy_w, target_yaw, t_left, last_action, acc: float, yaw_switch: float) -> torch.Tensor:
  """The goal policy's actor observation (goal_amp with ADAPT_GOAL_PLAN=1, no noise) for a point
  target_xy_w (world), heading target_yaw, t_left s to its deadline."""
  from mjlab.envs.mdp.observations import builtin_sensor
  from mjlab.tasks.tracking.goal_amp import plan_preview
  robot = env.scene["robot"]
  to = target_xy_w - robot.data.root_link_pos_w[:, :2]
  py = _yaw(robot.data.root_link_quat_w)
  c, s = torch.cos(py), torch.sin(py)
  vel, yaw = plan_preview(to, robot.data.root_link_lin_vel_w[:, :2], t_left, target_yaw, PLAN_TAUS, acc, yaw_switch)
  shown = plan_preview(to, robot.data.root_link_lin_vel_w[:, :2], t_left, target_yaw, (0.0,), acc, yaw_switch)[1][:, 0]
  dx, dy = c * to[:, 0] + s * to[:, 1], -s * to[:, 0] + c * to[:, 1]
  dyaw = _wrap(shown - py)
  goal = torch.stack([dx, dy, torch.sin(dyaw), torch.cos(dyaw), t_left.clamp(-HOLD, 4.0)], dim=-1)
  c1, s1 = c.unsqueeze(-1), s.unsqueeze(-1)
  pvx, pvy = c1 * vel[..., 0] + s1 * vel[..., 1], -s1 * vel[..., 0] + c1 * vel[..., 1]
  pdy = _wrap(yaw - py.unsqueeze(-1))
  plan = torch.stack([pvx, pvy, torch.sin(pdy), torch.cos(pdy)], dim=-1).flatten(1)
  default = robot.data.default_joint_pos
  return torch.cat([
    goal, plan,
    robot.data.projected_gravity_b,
    builtin_sensor(env, "robot/imu_lin_vel"),
    builtin_sensor(env, "robot/imu_ang_vel"),
    robot.data.joint_pos_biased - default,
    robot.data.joint_vel - robot.data.default_joint_vel,
    last_action,
  ], dim=-1)


class _Runner:
  def __init__(self, env, term):
    if os.environ.get("ADAPT_RALLY_ROBOT", "g1") == "adam":
      # The goal policy's own action scale (goal_amp ADAPT_GOAL_ROBOT=adam); the ankle roll part follows
      # ADAPT_ADAM_ANKLE_ROLL_SCALE_EFFORT, so goal and rally must share it (25 for both today).
      from mjlab.asset_zoo.robots.pnd_adam.adam_constants import ADAM_ACTION_SCALE as G1_ACTION_SCALE
    else:
      from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_ACTION_SCALE
    from mjlab.tasks.rally.leg_teacher import _Actor
    from mjlab.utils.lab_api.string import resolve_matching_names_values
    p = SPEC.split(",")
    self.d_min, self.t_ho, self.margin = float(p[1]), float(p[2]), float(p[3])
    self.acc = float(p[4]) if len(p) > 4 else 5.0
    self.yaw_switch = float(p[5]) if len(p) > 5 else 1.0
    self.first = len(p) > 6 and p[6] == "1"
    dev = env.device; n = env.num_envs
    with torch.inference_mode(False):
      sd = torch.load(p[0], map_location="cpu", weights_only=False)["actor_state_dict"]
      self.actor = _Actor(sd).to(dev).eval()
    robot = env.scene["robot"]
    jn = list(robot.joint_names)
    ids, _, vals = resolve_matching_names_values(G1_ACTION_SCALE, jn)
    self.scale = torch.ones(len(jn), device=dev)
    self.scale[ids] = torch.tensor(vals, device=dev)
    self.r2j = torch.tensor([jn.index(nm) for nm in term._target_names], device=dev)
    self.last = torch.zeros(n, len(jn), device=dev)  # the goal policy's own last action
    self.far = torch.zeros(n, dtype=torch.bool, device=dev)  # this ball is run to
    self.was_in = torch.zeros(n, dtype=torch.bool, device=dev)
    self.on = torch.zeros(n, dtype=torch.bool, device=dev)
    self.handed = torch.zeros(n, dtype=torch.bool, device=dev)  # gate: the rally took this ball over
    self.gate_scale, self.gate_floor = (float(x) for x in GATE.split(",")) if GATE else (0.0, 0.0)
    env._runner_on = self.on


def _decide(env, st, gate=None):
  """Who drives the next action: (far, was_in, on, handed) for the state as it is now, without changing
  st. The rally's observation "runner_on" (PPO leaves those steps out of its policy loss) and override
  agree, as nothing moves between that observation and the next action (gate: the rally's last gate
  action, the same in both)."""
  from mjlab.tasks.rally.mdp import RallyState
  cmd = env.command_manager.get_term("rally")
  robot = env.scene["robot"]
  t = cmd.time_to_contact
  incoming = t < cmd.cfg.max_time_to_contact - 1e-3
  struck = RallyState.get(env).hits > 0
  later = cmd._balls_done >= 1
  tgt = cmd.target_stance[:, :2] + env.scene.env_origins[:, :2]
  d = (tgt - robot.data.root_link_pos_w[:, :2]).norm(dim=-1)
  fed = incoming & ~st.was_in
  far = (d > st.d_min) & (later | st.first)
  slack = os.environ.get("ADAPT_RALLY_RUNNER_SLACK")
  if slack is not None:
    # Only where the run fits: the plan's shortest time to the stance (from the speed toward it) no
    # more than slack s past its deadline. Otherwise the rally runs on its own.
    from mjlab.tasks.tracking.goal_amp import PLAN_V_MAX
    u = (tgt - robot.data.root_link_pos_w[:, :2]) / d.clamp(min=1e-6).unsqueeze(-1)
    v0 = (robot.data.root_link_lin_vel_w[:, :2] * u).sum(-1).clamp(min=0.0); a_ = st.acc
    vpc = (a_ * d + 0.5 * v0 * v0).sqrt().clamp(max=PLAN_V_MAX)
    t_min = (vpc - v0).abs() / a_ + vpc / a_ + ((d - (2 * vpc * vpc - v0 * v0) / (2 * a_)) / PLAN_V_MAX).clamp(min=0.0)
    far = far & (t_min <= t - st.t_ho - st.margin + float(slack))
  far = torch.where(fed, far, st.far & incoming)
  if not GATE:
    return far, incoming, far & incoming & ~struck & (t > st.t_ho), st.handed
  t_ho = (st.t_ho + st.gate_scale * gate).clamp(min=st.gate_floor)
  handed = ~fed & (st.handed | (st.on & (t < t_ho)))
  return far, incoming, far & incoming & ~struck & (t > st.gate_floor) & ~handed, handed


def _state(env, term=None):
  st = getattr(env, "_runner", None)
  if st is None:
    st = env._runner = _Runner(env, term if term is not None else env.action_manager.get_term("latent"))
  return st


def runner_on_obs(env) -> torch.Tensor:
  """1 where the goal policy drives the next action (observation group "runner_on")."""
  gate = env.action_manager.action[:, -1] if GATE else None
  return _decide(env, _state(env), gate)[2].float().unsqueeze(-1)


CLAMP = os.environ.get("ADAPT_RALLY_RUNNER_CLAMP", "0") == "1"
BLEND = float(os.environ.get("ADAPT_RALLY_RUNNER_BLEND", "0") or 0.0)


def rally_bounds(term, q: torch.Tensor):
  """(lo, hi) the rally's own action term can command for joint targets q (its target order): the
  players' joint ranges (and the core range where it is on) and the upper body's residual limit
  (offset +- residual_limit) on the joints it does not drive directly. LATENT tools/check_runner_clamp.py
  found the goal policy's upper body outside these on nearly every running step (Adam)."""
  n = q.shape[1]; names = list(term._target_names)
  lo = torch.full_like(q, -float("inf")); hi = torch.full_like(q, float("inf"))
  if getattr(term, "_range_lo", None) is not None:
    lo = term._range_lo.expand_as(q).clone(); hi = term._range_hi.expand_as(q).clone()
    if getattr(term, "_core_on", None) is not None:
      lo = torch.where(term._core_on, term._core_lo, lo); hi = torch.where(term._core_on, term._core_hi, hi)
  if term.cfg.residual_limit > 0.0:
    lim = term._residual_lim()[0]
    sc = term._scale
    sc = sc.reshape(-1)[-n:] if torch.is_tensor(sc) else torch.full((n,), float(sc), device=q.device)
    off = term._offset
    off = off.reshape(-1)[-n:] if torch.is_tensor(off) else torch.full((n,), float(off), device=q.device)
    bid = term._body_ids
    leg = torch.tensor([any(k in names[int(i)] for k in ("hip", "knee", "ankle")) for i in bid.tolist()], device=q.device)
    keep = term._res_keep if term._res_keep is not None else torch.ones_like(leg)
    use = keep & ~(leg & (term.cfg.leg_direct_schedule is not None))
    jb = bid[use]
    lo[:, jb] = torch.maximum(lo[:, jb], off[jb] - lim[use] * sc[jb])
    hi[:, jb] = torch.minimum(hi[:, jb], off[jb] + lim[use] * sc[jb])
  return lo, hi


def override(env, term) -> None:
  """Replace the rally's joint targets with the goal policy's where it runs (after process_actions)."""
  st = _state(env, term)
  cmd = env.command_manager.get_term("rally")
  robot = env.scene["robot"]
  t = cmd.time_to_contact
  tgt = cmd.target_stance[:, :2] + env.scene.env_origins[:, :2]
  # The action manager has already taken this step's action: the gate the observation saw is prev_action's.
  gate = env.action_manager.prev_action[:, -1] if GATE else None
  st.far, st.was_in, on, st.handed = _decide(env, st, gate)
  was_on = st.on.clone()
  force = getattr(env, "_runner_force", None)
  if force is not None:
    # A test (LATENT tools/check_runner_rally.py) sends every env to force["target"] (world xy),
    # force["t_left"] s to its deadline, heading 0.
    on = torch.ones_like(on)
  st.on[:] = on
  if BLEND > 0.0:
    # ADAPT_RALLY_RUNNER_BLEND = s: after the goal policy stops, its last joint targets fade into the
    # rally's over s seconds instead of switching in one step.
    if getattr(st, "q_last", None) is None:
      st.q_last = term._processed_actions.clone(); st.since = torch.full_like(t, 1e3)
    st.since = torch.where(was_on & ~on, torch.zeros_like(t), st.since + env.step_dt)
    st.since = torch.where(on | (env.episode_length_buf <= 1), torch.full_like(t, 1e3), st.since)
    k = (1.0 - st.since / BLEND).clamp(0.0, 1.0).unsqueeze(-1)
    term._processed_actions = torch.where(~on.unsqueeze(-1), term._processed_actions + k * (st.q_last - term._processed_actions),
                                          term._processed_actions)
  if not bool(on.any()):
    return
  # Starting: its last action is what the rally's targets were, in its own units.
  start = on & ~was_on
  if bool(start.any()):
    q_prev = robot.data.default_joint_pos.clone()
    q_prev[:, st.r2j] = term._processed_actions
    st.last[start] = ((q_prev - robot.data.default_joint_pos) / st.scale)[start]
  t_left = t - st.t_ho - st.margin
  if force is not None:
    tgt, t_left = force["target"], force["t_left"]
  obs = goal_actor_obs(env, tgt, torch.zeros_like(t), t_left, st.last, st.acc, st.yaw_switch)
  with torch.no_grad():
    a = st.actor(obs)
  st.last = torch.where(on.unsqueeze(-1), a, st.last)
  q = robot.data.default_joint_pos + st.scale * a
  q = q[:, st.r2j]
  if CLAMP:
    # ADAPT_RALLY_RUNNER_CLAMP = 1: the goal policy's targets held to what the rally can command.
    lo, hi = rally_bounds(term, q)
    q = torch.maximum(torch.minimum(q, hi), lo)
  term._processed_actions = torch.where(on.unsqueeze(-1), q, term._processed_actions)
  if BLEND > 0.0:
    st.q_last = torch.where(on.unsqueeze(-1), q, st.q_last)


def gate_action_cfg():
  """The rally's hand-off gate (ADAPT_RALLY_RUNNER_GATE): one action, last, read by _decide from the
  action manager's history; nothing is applied."""
  from dataclasses import dataclass

  from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

  class _Gate(ActionTerm):
    def __init__(self, cfg, env):
      super().__init__(cfg, env)
      self._raw = torch.zeros(env.num_envs, 1, device=env.device)

    @property
    def action_dim(self) -> int:
      return 1

    @property
    def raw_action(self) -> torch.Tensor:
      return self._raw

    def process_actions(self, actions: torch.Tensor) -> None:
      self._raw[:] = actions

    def apply_actions(self) -> None:
      pass

  @dataclass(kw_only=True)
  class _GateCfg(ActionTermCfg):
    def build(self, env):
      return _Gate(self, env)

  return _GateCfg(entity_name="robot")
