"""Run to a point and stand there by a deadline, styled by AMP on the run clips.

The goal actor that tracked the clips (ADAPT_TRACK_GOAL) plateaued at 33% cut on dashes and
50%+ on shuttles: it saw where the clip ends but was scored on being where the clip is at
every instant, which it cannot see. Here nothing is tracked. A target point, the heading to
face there and the time left are the command; the task reward pays for being on the point
facing that way once the time is up (and holding it), and the discriminator (AMP, the rally
runner and algorithm) pays for moving like the clips. Speed is whatever the deadline needs,
so it is not capped by the clips' speed; the discriminator sees poses and joint speeds
relative to the pelvis, never the pelvis's travel.

Each goal: distance 0-GOAL_D_MAX m in any direction from where the robot stands, heading
+x (the net) +-0.3 rad, deadline d / v + 0.6 s with v in GOAL_V (clipped to 0.8-4 s), then
HOLD s on the point before the next goal, from wherever the robot is.
"""

from __future__ import annotations
from mjlab.tennis_paths import DATA

import math
import os
from dataclasses import dataclass

import torch

from mjlab.envs import mdp as base_mdp
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg

GOAL_D_MAX = float(os.environ.get("ADAPT_GOAL_D_MAX", "6.0"))
GOAL_V = tuple(float(x) for x in os.environ.get("ADAPT_GOAL_V", "1.0,4.0").split(","))
GOAL_V_RAMP = int(os.environ.get("ADAPT_GOAL_V_RAMP", "0"))
GOAL_V_START = float(os.environ.get("ADAPT_GOAL_V_START", "1.0"))
AMP_ADAPT = os.environ.get("ADAPT_GOAL_AMP_ADAPT", "0") == "1"
PEN = tuple(float(x) for x in os.environ.get("ADAPT_GOAL_PEN", "-0.2,-10,-10").split(","))
YAW_SWITCH = float(os.environ.get("ADAPT_GOAL_YAW_SWITCH", "0"))
HOLD = 1.0
# ADAPT_GOAL_HOLD="lo,hi": the time on the point before the next goal, drawn per goal (default 1 s).
# v10b turned to the net but 18% fell standing there within 10 s: training never stood more than 1 s.
HOLD_RANGE = tuple(float(x) for x in os.environ.get("ADAPT_GOAL_HOLD", "1.0,1.0").split(","))
# ADAPT_GOAL_RALLY="share,d_lo,d_hi,t_lo,t_hi": that share of the goals are the rally runner's (runner.py):
# d_lo-d_hi m away, deadline t_lo-t_hi s (the ball's time to contact at the feed less the hand-off,
# 1.4-2.0 s less 0.8). v16b, trained on d / (0.5-4 m/s) + 0.6 s (0.8-4 s), handed the rally over still
# 1.4 m off, 60 deg from the net at 1.5 m/s.
GOAL_RALLY = tuple(float(x) for x in os.environ.get("ADAPT_GOAL_RALLY", "0,0,0,0,0").split(","))
LATE = 0.2  # the point is scored from this long before the deadline
# ADAPT_GOAL_YAW_RANGE: the target heading is drawn in +-this (rad) around +x (0.3 by default).
YAW_RANGE = float(os.environ.get("ADAPT_GOAL_YAW_RANGE", "0.3"))
# ADAPT_GOAL_PLAN=1: a planner, re-run every step from where the robot is, lays out the run to the
# point: speed up at PLAN_ACC from the current speed along the line, cruise, slow down at PLAN_ACC to
# stop at the deadline, turning from the travel direction to the target heading over the last
# YAW_SWITCH s. The policy sees its velocity and heading at PLAN_TAUS s ahead ("plan" observation),
# track_vel and heading reward following it now. One plan both here and, later, in the rally env.
PLAN = os.environ.get("ADAPT_GOAL_PLAN", "0") == "1"
PLAN_ACC = float(os.environ.get("ADAPT_GOAL_PLAN_ACC", "3.5"))
PLAN_V_MAX = 4.5
PLAN_TAUS = (0.25, 0.5, 0.75, 1.0)
# track_vel asks for the plan's velocity this far ahead. The plan restarts from the robot's own speed
# every step, so asking for the next step only lets a lagging robot drag the plan down with it: a
# follower with a 0.2 s lag ended 4.4 m short of a 6 m point at the deadline; 0.2 s ahead, 0.01 m.
PLAN_LEAD = float(os.environ.get("ADAPT_GOAL_PLAN_LEAD", "0.2"))


def _yaw(q: torch.Tensor) -> torch.Tensor:
  w, x, y, z = q.unbind(-1)
  return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _wrap(a: torch.Tensor) -> torch.Tensor:
  return torch.atan2(torch.sin(a), torch.cos(a))


def plan_preview(to_target: torch.Tensor, vel_w: torch.Tensor, t_left: torch.Tensor, target_yaw: torch.Tensor,
               taus, a: float, yaw_switch: float) -> tuple[torch.Tensor, torch.Tensor]:
  """The planner (ADAPT_GOAL_PLAN): (N, K, 2) world velocity and (N, K) heading asked for taus s from now,
  for a robot to_target (world xy) from its point moving at vel_w, with t_left s to the deadline - speed up
  at a along the line, cruise, slow down to stop at the point, turning to target_yaw over the last
  yaw_switch s. Shared with the rally's runner (rally/runner.py)."""
  tau = torch.as_tensor(taus, device=to_target.device, dtype=torch.float32).unsqueeze(0)
  d = to_target.norm(dim=-1); u = to_target / d.clamp(min=1e-6).unsqueeze(-1)
  v0 = (vel_w * u).sum(-1).clamp(min=0.0)
  # Behind schedule (or past the deadline) the plan stops at the point as soon as it can rather
  # than at the deadline: v13a, planned to stop at the deadline wherever it was, stood 1.5 m short
  # at 3.5 m/s asked and never got there (within 0.5 m in 10 s: 15%).
  vp = (a * d + 0.5 * v0 * v0).sqrt()
  vpc = vp.clamp(max=PLAN_V_MAX)
  cruise = ((d - (2 * vpc * vpc - v0 * v0) / (2 * a)) / PLAN_V_MAX).clamp(min=0.0)
  t_min = (vpc - v0).abs() / a + vpc / a + cruise
  T = torch.maximum(t_left, t_min)
  # Cruise speed vc: (vc^2 - v0^2)/2a speeding up + vc^2/2a slowing down + vc * the rest = d.
  b = a * T + v0
  disc = b * b - 4.0 * (a * d + 0.5 * v0 * v0)
  vc = torch.where(disc > 0, 0.5 * (b - disc.clamp(min=0).sqrt()), 0.5 * b).clamp(0.0, PLAN_V_MAX)
  t_acc = ((vc - v0).abs() / a).unsqueeze(-1)
  vc_, v0_, T_ = vc.unsqueeze(-1), v0.unsqueeze(-1), T.unsqueeze(-1)
  ramp = v0_ + torch.sign(vc_ - v0_) * a * tau
  spd = torch.where(tau < t_acc, ramp, vc_)
  spd = torch.minimum(spd, (a * (T_ - tau)).clamp(min=0.0))  # stop by the deadline
  spd = spd * (d > 0.05).float().unsqueeze(-1)
  vel = spd.unsqueeze(-1) * u.unsqueeze(1)
  travel = torch.atan2(u[:, 1], u[:, 0]).unsqueeze(-1)
  sw = max(yaw_switch, 1e-3)
  frac = ((tau - (T_ - sw)) / sw).clamp(0.0, 1.0)
  frac = torch.where((d < 0.5).unsqueeze(-1), torch.ones_like(frac), frac)
  yaw = travel + frac * _wrap(target_yaw.unsqueeze(-1) - travel)
  return vel, yaw


class GoalCommand(CommandTerm):
  cfg: GoalCommandCfg

  def __init__(self, cfg: GoalCommandCfg, env):
    super().__init__(cfg, env)
    self.robot = env.scene[cfg.entity_name]
    n = self.num_envs
    self.target_xy = torch.zeros(n, 2, device=self.device)
    self.target_yaw = torch.zeros(n, device=self.device)
    self.deadline = torch.ones(n, device=self.device)
    self.elapsed = torch.zeros(n, device=self.device)
    self.metrics["dist_at_deadline"] = torch.zeros(n, device=self.device)
    self.metrics["goal_dist"] = torch.zeros(n, device=self.device)

  @property
  def pelvis_xy(self) -> torch.Tensor:
    return self.robot.data.root_link_pos_w[:, :2]

  @property
  def pelvis_yaw(self) -> torch.Tensor:
    return _yaw(self.robot.data.root_link_quat_w)

  @property
  def to_target_w(self) -> torch.Tensor:
    return self.target_xy - self.pelvis_xy

  @property
  def dist(self) -> torch.Tensor:
    return self.to_target_w.norm(dim=-1)

  @property
  def t_left(self) -> torch.Tensor:
    return self.deadline - self.elapsed

  def plan(self, taus) -> tuple[torch.Tensor, torch.Tensor]:
    """(N, K, 2) world velocity and (N, K) heading the plan asks for taus s from now."""
    return plan_preview(self.to_target_w, self.robot.data.root_link_lin_vel_w[:, :2], self.t_left, self.target_yaw,
                        taus, PLAN_ACC, YAW_SWITCH)

  @property
  def plan_obs(self) -> torch.Tensor:
    vel, yaw = self.plan(PLAN_TAUS)
    py = self.pelvis_yaw.unsqueeze(-1)
    c, s = torch.cos(py), torch.sin(py)
    vx, vy = c * vel[..., 0] + s * vel[..., 1], -s * vel[..., 0] + c * vel[..., 1]
    dy = _wrap(yaw - py)
    return torch.stack([vx, vy, torch.sin(dy), torch.cos(dy)], dim=-1).flatten(1)

  @property
  def shown_yaw(self) -> torch.Tensor:
    """The heading the policy is shown. With ADAPT_GOAL_YAW_SWITCH > 0 it is the direction to the
    point until that long before the deadline (or within 0.5 m), then the target heading: v5c/v6b,
    shown the net heading all the way, ran sideways or backward to arrive already facing it."""
    if PLAN:
      return self.plan((0.0,))[1][:, 0]
    if YAW_SWITCH <= 0:
      return self.target_yaw
    d = self.to_target_w
    run = (self.t_left > YAW_SWITCH) & (self.dist > 0.5)
    return torch.where(run, torch.atan2(d[:, 1], d[:, 0]), self.target_yaw)

  @property
  def command(self) -> torch.Tensor:
    yaw = self.pelvis_yaw
    c, s = torch.cos(yaw), torch.sin(yaw)
    d = self.to_target_w
    dx, dy = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
    dyaw = _wrap(self.shown_yaw - yaw)
    return torch.stack([dx, dy, torch.sin(dyaw), torch.cos(dyaw), self.t_left.clamp(-HOLD, 4.0)], dim=-1)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    k = len(env_ids)
    u = lambda lo, hi: torch.empty(k, device=self.device).uniform_(lo, hi)
    d = u(0.0, GOAL_D_MAX)
    th = u(-math.pi, math.pi)
    self.target_xy[env_ids] = self.pelvis_xy[env_ids] + torch.stack([d * torch.cos(th), d * torch.sin(th)], -1)
    self.target_yaw[env_ids] = u(-YAW_RANGE, YAW_RANGE)
    # ADAPT_GOAL_V_RAMP (env steps): the top speed grows from GOAL_V_START to GOAL_V[1] over that
    # many steps. v3 (top speed 4 from the start) stood still: at most targets the speed asked
    # for was 1-4 m/s, which a robot that cannot walk yet gets nothing for.
    v_hi = GOAL_V[1]
    if GOAL_V_RAMP > 0:
      f = min(1.0, self._env.common_step_counter / GOAL_V_RAMP)
      v_hi = GOAL_V_START + f * (GOAL_V[1] - GOAL_V_START)
    v_lo = min(GOAL_V[0], v_hi)
    self.deadline[env_ids] = (d / u(v_lo, v_hi) + 0.6).clamp(0.8, 4.0)
    if GOAL_RALLY[0] > 0:
      sh, d_lo, d_hi, t_lo, t_hi = GOAL_RALLY
      r = torch.rand(k, device=self.device) < sh
      d_r = u(d_lo, d_hi)
      self.target_xy[env_ids] = torch.where(
        r.unsqueeze(-1), self.pelvis_xy[env_ids] + torch.stack([d_r * torch.cos(th), d_r * torch.sin(th)], -1),
        self.target_xy[env_ids])
      self.deadline[env_ids] = torch.where(r, u(t_lo, t_hi), self.deadline[env_ids])
      self.target_yaw[env_ids] = torch.where(r, torch.zeros_like(th), self.target_yaw[env_ids])  # the net
    self.elapsed[env_ids] = 0.0
    self.time_left[env_ids] = self.deadline[env_ids] + u(*HOLD_RANGE)

  def _update_command(self) -> None:
    self.elapsed += self._env.step_dt

  def _update_metrics(self) -> None:
    due = (self.t_left > 0) & (self.t_left <= self._env.step_dt)
    self.metrics["dist_at_deadline"] = torch.where(due, self.dist, self.metrics["dist_at_deadline"])
    self.metrics["goal_dist"] = self.dist


@dataclass(kw_only=True)
class GoalCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

  def build(self, env) -> GoalCommand:
    return GoalCommand(self, env)


def goal_obs(env, command_name: str = "goal") -> torch.Tensor:
  return env.command_manager.get_term(command_name).command


def plan_obs(env, command_name: str = "goal") -> torch.Tensor:
  return env.command_manager.get_term(command_name).plan_obs


def on_point(env, std: float, command_name: str = "goal") -> torch.Tensor:
  """1 / (1 + (d / std)^2) once the deadline is LATE s away or past, else 0."""
  g = env.command_manager.get_term(command_name)
  return (g.t_left <= LATE).float() / (1.0 + (g.dist / std) ** 2)


def facing(env, std: float, command_name: str = "goal") -> torch.Tensor:
  """Facing the target heading, when on_point is live and within 0.5 m. With std 0.5 rad it pays
  nothing at 80 deg off (exp(-7.8)), where v6b..v8a stood 1 s past the deadline: no slope to turn on."""
  g = env.command_manager.get_term(command_name)
  live = ((g.t_left <= LATE) & (g.dist < 0.5)).float()
  return live * torch.exp(-(_wrap(g.target_yaw - g.pelvis_yaw) / std) ** 2)


def heading(env, std: float, command_name: str = "goal") -> torch.Tensor:
  """Facing the heading the policy is shown, all the time: the direction to the point while
  running (ADAPT_GOAL_YAW_SWITCH), the target heading from the switch on. v9b (facing std 1.5,
  weight 3, paid only from LATE s before the deadline within 0.5 m) still stood 61 deg off the
  net 1 s past the deadline, facing the way it had come in; the clips turn back to the net."""
  g = env.command_manager.get_term(command_name)
  return torch.exp(-(_wrap(g.shown_yaw - g.pelvis_yaw) / std) ** 2)


def progress(env, v_max: float, command_name: str = "goal") -> torch.Tensor:
  """Pelvis speed toward the point (clipped to [-1, v_max]) while it is more than 0.3 m away
  and the deadline has not passed: exploration, so the first runs happen at all."""
  g = env.command_manager.get_term(command_name)
  v = g.robot.data.root_link_lin_vel_w[:, :2]
  toward = (v * g.to_target_w).sum(-1) / g.dist.clamp(min=1e-3)
  return ((g.dist > 0.3) & (g.t_left > 0)).float() * toward.clamp(-1.0, v_max)


def track_vel(env, std: float, v_max: float, command_name: str = "goal") -> torch.Tensor:
  """exp(-|v - v_req|^2 / std^2) on the pelvis's horizontal velocity, v_req being the velocity
  that reaches the point exactly at the deadline (to_target / time left, norm clipped to v_max;
  zero once the deadline has passed). v1 (on_point + progress only) learnt to stand still: the
  point paid nothing until the deadline and standing is in the clips, so the discriminator paid
  for it. This is the dense signal velocity-tracking locomotion learns from."""
  g = env.command_manager.get_term(command_name)
  t = g.t_left
  v_req = g.to_target_w / t.clamp(min=0.3).unsqueeze(-1)
  n = v_req.norm(dim=-1, keepdim=True)
  v_req = torch.where(n > v_max, v_req * v_max / n.clamp(min=1e-6), v_req) * (t > 0).float().unsqueeze(-1)
  if PLAN:
    v_req = g.plan((PLAN_LEAD,))[0][:, 0]
  v = g.robot.data.root_link_lin_vel_w[:, :2]
  k = torch.exp(-((v - v_req) ** 2).sum(-1) / std**2)
  if AMP_ADAPT:
    # The style reward is paid in proportion to this: standing still where a run is asked for
    # earns no style either (v1/v3/v4a stood, paid by the clips' idle frames).
    env.extras["amp_scale"] = k
  return k


def forward_travel(env, v_min: float, command_name: str = "goal") -> torch.Tensor:
  """cos(pelvis heading - travel direction) while faster than v_min: +1 running forward, -1 backward.
  v5c ran with the pelvis 45-135 deg off its travel 87% of the time and backward 13% (never
  forward); the clips run forward 78-93% and never backward."""
  g = env.command_manager.get_term(command_name)
  v = g.robot.data.root_link_lin_vel_w[:, :2]
  s = v.norm(dim=-1)
  c = (torch.cos(g.pelvis_yaw) * v[:, 0] + torch.sin(g.pelvis_yaw) * v[:, 1]) / s.clamp(min=1e-3)
  return (s > v_min).float() * c


_BANK: dict[str, dict[str, torch.Tensor]] = {}


def reset_from_bank(env, env_ids: torch.Tensor, path: str, share: float) -> None:
  """A share of the episodes start in a state from a bank (LATENT tools/collect_postswing.py: a rally
  policy some time after a contact), court frame kept (+x the net, as the goal headings are): height,
  orientation, velocity and joints. The run that follows a stroke starts from a swing's end, not a stance."""
  robot = env.scene["robot"]
  key = f"{path}|{','.join(robot.joint_names)}"
  if key not in _BANK:
    import numpy as np
    d = np.load(path, allow_pickle=True)
    idx = [[str(x) for x in d["joint_names"]].index(nm) for nm in robot.joint_names]
    b = {k: torch.tensor(np.asarray(d[k], dtype=np.float32), device=env.device) for k in ("height", "quat", "lin_vel", "ang_vel")}
    b["joint_pos"] = torch.tensor(np.asarray(d["joint_pos"], dtype=np.float32)[:, idx], device=env.device)
    b["joint_vel"] = torch.tensor(np.asarray(d["joint_vel"], dtype=np.float32)[:, idx], device=env.device)
    _BANK[key] = b
  b = _BANK[key]
  ids = env_ids[torch.rand(len(env_ids), device=env.device) < share]
  if not len(ids):
    return
  r = torch.randint(0, b["height"].shape[0], (len(ids),), device=env.device)
  # On its own origin, as reset_base puts it (reading the pose back here would see the last episode's).
  root = torch.zeros(len(ids), 7, device=env.device)
  root[:, :3] = env.scene.env_origins[ids]
  root[:, 2] += b["height"][r]
  root[:, 3:] = b["quat"][r]
  robot.write_root_link_pose_to_sim(root, env_ids=ids)
  robot.write_root_link_velocity_to_sim(torch.cat([b["lin_vel"][r], b["ang_vel"][r]], -1), env_ids=ids)
  robot.write_joint_state_to_sim(b["joint_pos"][r], b["joint_vel"][r], env_ids=ids)


def make_goal_amp_env_cfg(play: bool = False):
  from mjlab.tasks.rally import amp_obs as rally_amp
  from mjlab.tasks.rally.amp_command import PassiveMotionCommandCfg
  from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg

  cfg = unitree_g1_flat_tracking_env_cfg(play=play)
  if os.environ.get("ADAPT_GOAL_ROBOT", "g1") == "adam":
    # ADAPT_GOAL_ROBOT=adam: the PNDbotics Adam Lite (G1 names, racket in the right hand), its own
    # action scale (ADAPT_ADAM_ANKLE_ROLL_EFFORT / _SCALE_EFFORT apply); run clips retargeted from the
    # G1's (LATENT tools/retarget_g1_to_robot.py), passed with ADAPT_GOAL_AMP_MOTIONS.
    from mjlab.asset_zoo.robots.pnd_adam.adam_constants import ADAM_ACTION_SCALE, get_adam_robot_cfg
    cfg.scene.entities = {**cfg.scene.entities, "robot": get_adam_robot_cfg()}
    cfg.actions["joint_pos"].scale = ADAM_ACTION_SCALE
  motion = PassiveMotionCommandCfg(
    entity_name="robot",
    resampling_time_range=(1.0e9, 1.0e9),
    debug_vis=False,
    motion_directory=os.environ.get("ADAPT_GOAL_AMP_MOTIONS", str(DATA / "amp_runs_v1")),
    anchor_body_name="pelvis",
    body_names=(
      "pelvis", "left_knee_link", "left_ankle_roll_link", "right_knee_link", "right_ankle_roll_link",
      "torso_link", "left_elbow_link", "left_wrist_yaw_link", "right_elbow_link", "right_wrist_yaw_link",
    ),
  )
  cfg.commands = {"goal": GoalCommandCfg(), "motion": motion}

  actor = {k: v for k, v in cfg.observations["actor"].terms.items()
           if k not in ("command", "motion_anchor_pos_b", "motion_anchor_ori_b", "goal")}
  critic = {k: ObservationTermCfg(func=v.func, params=v.params) for k, v in actor.items()}
  g = {"goal": ObservationTermCfg(func=goal_obs)}
  if PLAN:
    g["plan"] = ObservationTermCfg(func=plan_obs)
  cfg.observations = {
    "actor": ObservationGroupCfg(terms={**g, **actor}, concatenate_terms=True, enable_corruption=not play),
    "critic": ObservationGroupCfg(terms={**g, **critic}, concatenate_terms=True, enable_corruption=False),
    # Poses and joint speeds relative to the pelvis: no travel speed, so the discriminator
    # cannot hold the robot to the clips' pace.
    "amp_obs": ObservationGroupCfg(terms={
      "body_pos_b": ObservationTermCfg(func=rally_amp.body_pos_b),
      "body_ori_b": ObservationTermCfg(func=rally_amp.body_ori_b),
      "joint_pos": ObservationTermCfg(func=rally_amp.joint_pos),
      "joint_vel": ObservationTermCfg(func=rally_amp.joint_vel),
      # ADAPT_GOAL_AMP_DIR: which way the pelvis travels in its heading frame (unit vector above
      # 1 m/s, so no speed). Without it v5a/v5c ran 60 deg off their travel (within 30: 1-6%):
      # leg poses relative to the pelvis did not tell a crab run from the clips' forward run.
      **({"travel_dir_h": ObservationTermCfg(func=rally_amp.travel_dir_h)} if os.environ.get("ADAPT_GOAL_AMP_DIR", "0") == "1" else {}),
      # ADAPT_GOAL_AMP_TILT: gravity in the pelvis frame, so the lean of the whole body shows.
      **({"pelvis_tilt": ObservationTermCfg(func=rally_amp.pelvis_tilt)} if os.environ.get("ADAPT_GOAL_AMP_TILT", "0") == "1" else {}),
    }, concatenate_terms=True, enable_corruption=False),
  }

  cfg.events["reset_base"] = EventTermCfg(
    func=base_mdp.reset_root_state_uniform, mode="reset",
    params={"pose_range": {"yaw": (-0.4, 0.4)}, "velocity_range": {}})
  cfg.events["reset_joints"] = EventTermCfg(
    func=base_mdp.reset_joints_by_offset, mode="reset",
    params={"position_range": (-0.1, 0.1), "velocity_range": (0.0, 0.0)})
  if os.environ.get("ADAPT_GOAL_RACKET_GROUND"):
    # ADAPT_GOAL_RACKET_GROUND = min_force (N): the episode ends when the floor pushes on the racket,
    # as in the rally (ADAPT_RALLY_RACKET_GROUND). Run inside the rally, goal v15a ended 50 of 64 forced
    # runs this way (4 real falls): it had learnt to run with the racket dragging on the floor.
    from mjlab.tasks.adapt_tennis.config.g1.env_cfgs import _racket_ground_contact_sensor_cfg
    cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + (_racket_ground_contact_sensor_cfg(),)
  if os.environ.get("ADAPT_GOAL_DR"):
    # ADAPT_GOAL_DR = "lag_ms,fric_lo,fric_hi,gain_lo,gain_hi": the rally's domain randomisation
    # (ADAPT_RALLY_DR, rally_env_cfg.py) - motor command lag, sole friction and PD gain scale per env.
    # Run inside the rally (rally/runner.py), the goal policy trained without it fell in 27% of its runs.
    import dataclasses as _dc
    from mjlab.envs.mdp import dr
    from mjlab.managers import SceneEntityCfg
    lag_, f0_, f1_, g0_, g1_ = (float(x) for x in os.environ["ADAPT_GOAL_DR"].split(","))
    rc = cfg.scene.entities["robot"]; art = rc.articulation
    cfg.scene.entities["robot"] = _dc.replace(rc, articulation=_dc.replace(art, actuators=tuple(
      _dc.replace(x, delay_min_lag=0, delay_max_lag=int(lag_), delay_update_period=20) for x in art.actuators)))
    cfg.events["foot_friction"] = EventTermCfg(
      mode="startup", func=dr.geom_friction,
      params={"asset_cfg": SceneEntityCfg("robot", geom_names=(r"^(left|right)_foot[1-7]_collision$",)),
              "operation": "abs", "ranges": (f0_, f1_), "shared_random": True})
    cfg.events["pd_gains"] = EventTermCfg(
      mode="startup", func=dr.pd_gains,
      params={"asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)),
              "kp_range": (g0_, g1_), "kd_range": (g0_, g1_), "operation": "scale"})
  if os.environ.get("ADAPT_GOAL_SPAWN_BANK"):
    # ADAPT_GOAL_SPAWN_BANK = "bank.npz,share" (reset_from_bank).
    bp, bs = os.environ["ADAPT_GOAL_SPAWN_BANK"].rsplit(",", 1)
    cfg.events["reset_bank"] = EventTermCfg(func=reset_from_bank, mode="reset", params={"path": bp, "share": float(bs)})

  cfg.rewards = {
    "on_point": RewardTermCfg(func=on_point, weight=3.0, params={"std": 0.5}),
    "facing": RewardTermCfg(func=facing, weight=float(os.environ.get("ADAPT_GOAL_FACING", "1.0")), params={"std": float(os.environ.get("ADAPT_GOAL_FACING_STD", "0.5"))}),
    "progress": RewardTermCfg(func=progress, weight=float(os.environ.get("ADAPT_GOAL_PROGRESS", "0.5")), params={"v_max": 5.0}),
    "track_vel": RewardTermCfg(func=track_vel, weight=float(os.environ.get("ADAPT_GOAL_TRACK_VEL", "0")), params={"std": float(os.environ.get("ADAPT_GOAL_TRACK_VEL_STD", "0.5")), "v_max": 4.5}),
    "heading": RewardTermCfg(func=heading, weight=float(os.environ.get("ADAPT_GOAL_HEADING", "0")), params={"std": float(os.environ.get("ADAPT_GOAL_HEADING_STD", "1.0"))}),
    "forward_travel": RewardTermCfg(func=forward_travel, weight=float(os.environ.get("ADAPT_GOAL_FWD", "0")), params={"v_min": 1.0}),
    "action_rate_l2": cfg.rewards["action_rate_l2"],
    "joint_limit": cfg.rewards["joint_limit"],
    "self_collisions": cfg.rewards["self_collisions"],
  }
  # ADAPT_GOAL_PEN = action_rate,joint_limit,self_collisions weights (the tracker's -0.2,-10,-10 by
  # default). Without AMP, v4b learnt to fall within 0.14 s: at the start the penalties outweigh
  # everything it can earn. The velocity task (mjlab) uses -0.1 and -1.
  for name, w in zip(("action_rate_l2", "joint_limit", "self_collisions"), PEN):
    cfg.rewards[name].weight = w
  if float(os.environ.get("ADAPT_GOAL_TORSO_POSTURE", "0")) != 0.0:
    # The rally's torso band (mdp.torso_posture): 1 while the torso's lean is inside the clips' 5-95th
    # percentile, exp(-degrees outside / 15) beyond. Every AMP feature is relative to the anchor, so the
    # whole body's lean is unseen: goal_adam_v1 ran with the torso 10-20 deg behind its clips.
    from mjlab.tasks.rally import mdp as rally_mdp
    cfg.rewards["torso_posture"] = RewardTermCfg(
      func=rally_mdp.torso_posture, weight=float(os.environ["ADAPT_GOAL_TORSO_POSTURE"]),
      params={"ref": os.environ.get("ADAPT_GOAL_TORSO_REF",
                                    str(DATA / "swings/torso_lean_ref_runs_adam_v1.json"))})
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=base_mdp.time_out, time_out=True),
    "low": TerminationTermCfg(func=base_mdp.root_height_below_minimum, params={"minimum_height": 0.4}),
    "tilt": TerminationTermCfg(func=base_mdp.bad_orientation, params={"limit_angle": 1.0}),
  }
  if os.environ.get("ADAPT_GOAL_RACKET_GROUND"):
    from mjlab.tasks.rally import mdp as rally_mdp
    cfg.terminations["racket_ground"] = TerminationTermCfg(
      func=rally_mdp.racket_ground_force, params={"min_force": float(os.environ["ADAPT_GOAL_RACKET_GROUND"])})
  if play:
    cfg.episode_length_s = int(1e9)
  else:
    cfg.episode_length_s = 12.0
  return cfg


def goal_amp_runner_cfg():
  from mjlab.tasks.rally.rl_cfg import _enable_amp
  from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg

  cfg = unitree_g1_tracking_ppo_runner_cfg()
  _enable_amp(cfg.algorithm)
  cfg.algorithm.amp_reward_coef = float(os.environ.get("ADAPT_GOAL_AMP_COEF", "0.5"))
  cfg.algorithm.entropy_coef = float(os.environ.get("ADAPT_GOAL_ENTROPY", "0.005"))
  cfg.obs_groups = dict(cfg.obs_groups)
  cfg.obs_groups["amp"] = ("amp_obs",)
  cfg.experiment_name = "g1_goal_amp"
  return cfg
