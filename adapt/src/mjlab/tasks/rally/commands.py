"""The ball that comes at the robot, and where it is supposed to go back to.

Three things are sampled per episode and one is derived every step:

* the incoming ball, launched from the far court so that it lands in the
  robot's half, which the robot sees but does not choose;
* the target the return has to land in, in the far court;
* and, each step, where the robot ought to be standing, which follows from the
  ball rather than from a label.

Launching is solved from where the ball should land rather than by sampling a
velocity, so the distribution of what the robot faces stays under control.
Drag makes that solve wrong - a ball thrown on the ballistic solution arrives at
76% of the intended range, falling to 70% at twenty metres - so the solve aims
long by the measured factor. It is a correction, not a model: what the robot
reacts to is the ball it can see, and the aim point only has to spread the
practice around the court.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import math
import os

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.tasks.rally.scene import (
  BALL_RADIUS,
  DOUBLES_HALF_WIDTH,
  HALF_LENGTH,
  SINGLES_HALF_WIDTH,
)

GRAVITY = 9.81
# Measured on this ball: a ballistic solve lands short by this much, a little
# more over longer flights. A single factor is within 5% over the range used.
DRAG_RANGE_FACTOR = 0.76


def _launch_velocity_with_drag(launch: torch.Tensor, aim: torch.Tensor, t: torch.Tensor,
                               k: float, iters: int = 8, steps: int = 60,
                               extra_down: float = 0.0) -> torch.Tensor:
  """Initial velocity that carries the ball from launch to aim in exactly t seconds, under
  gravity and quadratic drag (a = -g z - k|v|v). Shooting: integrate, see where it ends up,
  correct by the miss over the flight time, repeat. Used for timed feeds, where arriving on
  time and at the right height matters more than the range factor a full-court feed uses."""
  g = torch.tensor([0.0, 0.0, -(GRAVITY + extra_down)], device=launch.device)
  v = (aim - launch) / t.unsqueeze(1)
  v[:, 2] += 0.5 * (GRAVITY + extra_down) * t
  h = (t / steps).unsqueeze(1)
  for _ in range(iters):
    p, u = launch.clone(), v.clone()
    for _ in range(steps):
      a = g - k * u.norm(dim=1, keepdim=True) * u
      u = u + a * h
      p = p + u * h
    v = v + (aim - p) / t.unsqueeze(1)
  return v


def _integrate_drag(p: torch.Tensor, v: torch.Tensor, t: torch.Tensor, k: float,
                    steps: int = 120) -> tuple[torch.Tensor, torch.Tensor]:
  """Gravity and quadratic drag over t (negative t runs time backward), midpoint rule."""
  g = torch.tensor([0.0, 0.0, -GRAVITY], device=p.device)
  h = (t / steps).unsqueeze(1)
  p, v = p.clone(), v.clone()
  acc = lambda u: g - k * u.norm(dim=1, keepdim=True) * u
  for _ in range(steps):
    vm = v + 0.5 * h * acc(v)
    p = p + h * vm
    v = v + h * acc(vm)
  return p, v


# Magnus acceleration per (w x v). MuJoCo's ellipsoid fluid model gives C_M rho V / m with C_M 1
# and air at 1.204 kg/m^3; the simulated ball behaves as half that (traced through a bounce:
# at x0.5 it arrives within 3 cm and 1 cm of the contact point on time, at x1 it is 17 cm high).
MAGNUS_PER_MASS = 0.5 * 1.204 * (4.0 / 3.0 * 3.141592653589793 * BALL_RADIUS ** 3) / 0.057


def _bounce_spin(v_up: torch.Tensor, keep: float) -> torch.Tensor:
  """Spin the court gives a ball that leaves it at v_up having lost 1 - keep of its horizontal
  speed: the friction impulse m dv acting at the radius, on a solid sphere (I = 0.4 m r^2).
  Measured on the simulated ball: 68 rad/s where this gives 71."""
  vh = v_up.clone(); vh[:, 2] = 0.0
  dv = vh.norm(dim=1, keepdim=True) * (1.0 / keep - 1.0)
  axis = torch.stack([-vh[:, 1], vh[:, 0], torch.zeros_like(vh[:, 0])], 1)  # z x v_h
  axis = axis / axis.norm(dim=1, keepdim=True).clamp(min=1e-6)
  return axis * dv / (0.4 * BALL_RADIUS)


def _rise_velocity(bounce: torch.Tensor, aim: torch.Tensor, t: torch.Tensor, k: float,
                   keep: float, iters: int = int(os.environ.get("ADAPT_RALLY_RISE_ITERS", "5")),
                   steps: int = int(os.environ.get("ADAPT_RALLY_RISE_STEPS", "30"))) -> torch.Tensor:
  """Velocity leaving the bounce that reaches aim in t, under gravity, drag and the Magnus
  force of the spin that bounce gives (which depends on the velocity being solved for)."""
  g = torch.tensor([0.0, 0.0, -GRAVITY], device=bounce.device)
  v = (aim - bounce) / t.unsqueeze(1)
  v[:, 2] += 0.5 * GRAVITY * t
  h = (t / steps).unsqueeze(1)
  acc = lambda u, w: g - k * u.norm(dim=1, keepdim=True) * u + MAGNUS_PER_MASS * torch.linalg.cross(w, u)
  for _ in range(iters):
    w = _bounce_spin(v, keep)
    p, u = bounce.clone(), v.clone()
    for _ in range(steps):
      # Midpoint, not Euler: a high bounce rises for most of a second, and at 30 Euler steps
      # it arrived 0.34 m high.
      um = u + 0.5 * h * acc(u, w)
      p = p + h * um
      u = u + h * acc(um, w)
    v = v + (aim - p) / t.unsqueeze(1)
  return v


def _bounced_timed_feed(aim: torch.Tensor, t_total: torch.Tensor, speed: torch.Tensor,
                        launch_z: torch.Tensor, k: float, e: float, keep: float,
                        plan_drop: float = 6.0, contact_vz: float | torch.Tensor = 0.3):
  """Launch state for a ball that bounces once and meets the contact point just past the top
  of its rise, exactly t_total after launch.

  The direct timed feed came down onto the racket at 6 m/s, 45 degrees: 12 cm of height per
  20 ms control step, and the policy's misses were 15-36 cm high. Taken near the apex the
  ball moves about a centimetre a step. So: choose the bounce so the rise peaks at the
  contact height, solve the rise under drag (shooting from the bounce point), turn it into the
  incoming velocity with the court's restitution and horizontal loss (tools/probe_ball_bounce.py),
  and integrate that backward to the launch. The bounce leaves the ball with topspin, and the
  simulator's Magnus lift then pulls it down faster than gravity; the rise solve models that,
  and drag, exactly. ``plan_drop`` only shapes the drag-free plan that picks the bounce - the
  extra deceleration it assumes for the rise decides where the solved arc peaks, and 6 m/s^2
  puts the peak just before the contact (traced: 4 arrives descending at 0.9 m/s, 7 at +0.1). ``speed`` is the horizontal speed toward the
  robot after the bounce; ``launch_z`` sets how high the pre-bounce arc starts.
  """
  g = GRAVITY
  hc = (aim[:, 2] - BALL_RADIUS).clamp(min=0.2)
  apex_vz = contact_vz
  gu = torch.full_like(hc, g + plan_drop)

  def plan(z_launch: torch.Tensor):
    # Drag-free: aim the top of the rise at the contact height (descending at most apex_vz
    # there) and let the launch height follow; where the time is too long for that - the arc
    # would start below the court - raise the bounce instead so the launch is z_launch high.
    vz_in = torch.full_like(hc, 5.0)
    for _ in range(8):
      vz_up = (e * vz_in).clamp(min=(2 * gu * hc + apex_vz ** 2).sqrt())
      vz_c = (vz_up.square() - 2 * gu * hc).clamp(min=0.0).sqrt()
      t_rise = (vz_up + vz_c) / gu
      t_in = (t_total - t_rise).clamp(min=0.25)
      floor = (z_launch + 0.5 * g * t_in.square()) / t_in
      vz_in = torch.maximum(floor, (2 * gu * hc + apex_vz ** 2).sqrt() / e)
    return t_rise, t_in

  # The drag-free plan is only a plan: integrated with drag the launch came out 0.4 m lower
  # than asked (5% below the court, where the ball sticks, and low ones into the net). So
  # correct the height the plan asks for by what the integration delivers, a few times.
  # Python loops of small kernels, so the cost is the step count: 2 passes of a 5 x 30 rise solve
  # and a 40-step backward integration (from 3 x 10 x 60 and 120, which took 264 ms a reset).
  z_ask = launch_z.clone()
  for _ in range(2):
    t_rise, t_in = plan(z_ask)
    bounce = aim.clone()
    bounce[:, 0] = aim[:, 0] + speed * t_rise
    bounce[:, 2] = BALL_RADIUS
    v_up = _rise_velocity(bounce, aim, t_rise, k, keep)
    v_in = v_up.clone()
    v_in[:, :2] = v_up[:, :2] / keep
    v_in[:, 2] = -v_up[:, 2] / e
    launch, v0 = _integrate_drag(bounce, v_in, -t_in, k, steps=40)
    z_ask = (z_ask + (launch_z - launch[:, 2])).clamp(0.2, 3.0)

  return launch, v0, t_rise + t_in


def _predict_contact_numeric(pos: torch.Tensor, vel: torch.Tensor, hit_height: torch.Tensor,
                             already_bounced: torch.Tensor, root_x: torch.Tensor, k: float,
                             e: float, keep: float, horizon: float = 1.6, dt: float = 0.04,
                             volley_margin: float = 0.5, apex_margin: float = 0.3,
                             spin: torch.Tensor | None = None, return_velocity: bool = False,
                             plane_x: torch.Tensor | None = None):
  """Where and when the ball should be met, by integrating the dynamics the bounced feed is
  solved with - gravity, drag, one bounce (restitution e, horizontal speed kept), and the
  Magnus force of the spin that bounce gives - instead of the closed form, whose drag-free
  vertical and missing spin put bounced contacts 0.45 m and up to 2 s off.

  The contact on that path follows a player's rule: a ball that would land at the robot's feet
  or behind it is taken in the air, where it comes down through hitting height; otherwise after
  the bounce, at the peak if the peak is within apex_margin of hitting height (asking where it
  comes back down through that height is ill-conditioned there), else where it comes down
  through it. A ball already past the moment is due now.
  """
  n = pos.shape[0]; dev = pos.device
  # Built on the device: a host copy or a scalar item write cannot be graph-captured.
  g = torch.where(torch.arange(3, device=dev) == 2, -GRAVITY, 0.0)
  steps = int(round(horizon / dt))
  p, v = pos.clone(), vel.clone()
  # The spin a bounced ball carries: as measured at its bounce when given (the speed it lost
  # there, which a ball tracker sees), else estimated from its present speed - which, after
  # drag, gave 53 rad/s against the 64-68 the simulator had and so too little Magnus pull.
  w0 = spin if spin is not None else _bounce_spin(v, keep)
  w = torch.where(already_bounced.unsqueeze(1), w0, torch.zeros_like(v))
  bounced = already_bounced.clone()
  landed_x = torch.full((n,), float("nan"), device=dev)
  t_hit = torch.full((n,), float("nan"), device=dev)
  p_hit = pos.clone()
  v_hit = vel.clone()
  h = hit_height
  acc = lambda u, w: g - k * u.norm(dim=1, keepdim=True) * u + MAGNUS_PER_MASS * torch.linalg.cross(w, u)
  tv_keep = torch.full((n,), float("nan"), device=dev)
  pv_keep = pos.clone()
  vv_keep = vel.clone()
  # Already past its peak below the margin: now.
  now = already_bounced & (v[:, 2] <= 0.0) & (p[:, 2] < h + apex_margin)
  if plane_x is not None:
    # With a plane: already past it is "now"; short of it, not yet.
    now = torch.where(torch.isnan(plane_x), now, pos[:, 0] < plane_x)
  t_hit = torch.where(now, torch.zeros_like(t_hit), t_hit)
  for i in range(steps):
    p0, v0 = p, v
    vm = v + 0.5 * dt * acc(v, w)
    p = p + dt * vm
    v = v + dt * acc(vm, w)
    t1 = (i + 1) * dt
    open_ = torch.isnan(t_hit)
    # The bounce.
    down = ~bounced & (p[:, 2] < BALL_RADIUS) & (v[:, 2] < 0)
    landed_x = torch.where(down & torch.isnan(landed_x), p[:, 0], landed_x)
    vb = v.clone(); vb[:, :2] = v[:, :2] * keep; vb[:, 2] = -e * v[:, 2]
    v = torch.where(down.unsqueeze(1), vb, v)
    p = torch.where(down.unsqueeze(1), torch.cat([p[:, :2], torch.full_like(p[:, 2:], BALL_RADIUS)], 1), p)
    w = torch.where(down.unsqueeze(1), _bounce_spin(v, keep), w)
    bounced = bounced | down
    volley = ~already_bounced & ~bounced  # still before its bounce
    cross = open_ & (p0[:, 2] >= h) & (p[:, 2] < h) & (v[:, 2] < 0)
    peak = open_ & bounced & (v0[:, 2] > 0) & (v[:, 2] <= 0) & (p[:, 2] < h + apex_margin)
    take = (cross & bounced) | peak
    if plane_x is not None:
      # Where a hitting plane is known (a timed ball: the swing's contact x), the ball is met
      # where it first crosses it, wherever it is in its arc. A height rule is ill-conditioned
      # at a bounce's peak: a peak 2 cm under hitting height turned "comes down through it"
      # into "the peak", a metre early, and the robot was told the ball had arrived 0.27 s
      # before it had (1.6 m away at the median), so it swung early and was never paid.
      plane = ~torch.isnan(plane_x)
      cross_plane = open_ & plane & (p0[:, 0] >= plane_x) & (p[:, 0] < plane_x)
      fpl = ((p0[:, 0] - plane_x) / (p0[:, 0] - p[:, 0]).clamp(min=1e-6)).clamp(0, 1)
      take = torch.where(plane, cross_plane, take)
      peak = peak & ~plane
      frac_plane = fpl
    frac = torch.where(peak, (v0[:, 2] / (v0[:, 2] - v[:, 2]).clamp(min=1e-6)),
                       ((p0[:, 2] - h) / (p0[:, 2] - p[:, 2]).clamp(min=1e-6))).clamp(0, 1)
    if plane_x is not None:
      frac = torch.where(plane, frac_plane, frac)
    pt = p0 + (p - p0) * frac.unsqueeze(1)
    t_hit = torch.where(take, torch.full_like(t_hit, t1 - dt) + frac * dt, t_hit)
    p_hit = torch.where(take.unsqueeze(1), pt, p_hit)
    vt = v0 + (v - v0) * frac.unsqueeze(1)
    v_hit = torch.where(take.unsqueeze(1), vt, v_hit)
    # A volley needs the landing at the robot's feet or behind it, which is only known once
    # the flight is finished: keep the first pre-bounce crossing and decide at the end.
    first = cross & volley & torch.isnan(tv_keep)
    tv_keep = torch.where(first, torch.full_like(t_hit, t1 - dt) + frac * dt, tv_keep)
    pv_keep = torch.where(first.unsqueeze(1), pt, pv_keep)
    vv_keep = torch.where(first.unsqueeze(1), vt, vv_keep)
  behind = ~torch.isnan(landed_x) & (landed_x < root_x + volley_margin) & ~torch.isnan(tv_keep)
  if plane_x is not None:
    behind = behind & torch.isnan(plane_x)
  t_hit = torch.where(behind, tv_keep, t_hit)
  p_hit = torch.where(behind.unsqueeze(1), pv_keep, p_hit)
  v_hit = torch.where(behind.unsqueeze(1), vv_keep, v_hit)
  p_hit = torch.where((t_hit == 0).unsqueeze(1), pos, p_hit)
  v_hit = torch.where((t_hit == 0).unsqueeze(1), vel, v_hit)
  missing = torch.isnan(t_hit)
  t_hit = torch.where(missing, torch.full_like(t_hit, horizon), t_hit)
  p_hit = torch.where(missing.unsqueeze(1), p, p_hit)
  v_hit = torch.where(missing.unsqueeze(1), v, v_hit)
  if return_velocity:
    return p_hit, t_hit, v_hit
  return p_hit, t_hit


class _GraphedPredictor:
  """_predict_contact_numeric captured once as a CUDA graph and replayed every step.

  It is ~40 integration steps of small kernels for every env, every control step - launch
  overhead, not arithmetic - and has fixed shapes and no host synchronisation, so a graph runs
  it as one launch. Falls back to calling it directly if capture fails."""

  def __init__(self, **const):
    self.const = const
    self.graph = None
    self.failed = False
    self.calls = 0

  def __call__(self, pos, vel, hit_height, bounced, ref_x, spin, plane_x):
    args = (pos, vel, hit_height, bounced, ref_x, spin, plane_x)
    if self.failed or not pos.is_cuda:
      return _predict_contact_numeric(*args[:5], **self.const, spin=spin, return_velocity=True, plane_x=plane_x)
    self.calls += 1
    if self.graph is None and self.calls > 3:  # after warm-up
      try:
        self.inputs = [a.clone() for a in args]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
          for _ in range(2):
            _predict_contact_numeric(*self.inputs[:5], **self.const, spin=self.inputs[5], return_velocity=True,
                                     plane_x=self.inputs[6])
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
          self.outputs = _predict_contact_numeric(*self.inputs[:5], **self.const, spin=self.inputs[5],
                                                  return_velocity=True, plane_x=self.inputs[6])
      except Exception as exc:  # noqa: BLE001
        print(f"[GraphedPredictor] capture failed, running it directly: {exc}")
        self.failed = True
        self.graph = None
    if self.graph is None:
      return _predict_contact_numeric(*args[:5], **self.const, spin=spin, return_velocity=True, plane_x=plane_x)
    for dst, src in zip(self.inputs, args):
      dst.copy_(src)
    self.graph.replay()
    return tuple(o.clone() for o in self.outputs)


@dataclass(kw_only=True)
class RallyCommandCfg(CommandTermCfg):
  ball_name: str = "ball"
  robot_name: str = "robot"
  resampling_time_range: tuple[float, float] = (1e9, 1e9)
  """Never resample mid-episode; a rally is one ball."""

  incoming_x: tuple[float, float] = (-9.5, -3.0)
  """Where the incoming ball should first bounce, in the robot's half."""
  incoming_y: tuple[float, float] = (-SINGLES_HALF_WIDTH, SINGLES_HALF_WIDTH)
  flight_time: tuple[float, float] = (0.85, 1.35)
  launch_x: tuple[float, float] = (8.0, 11.0)
  launch_y: tuple[float, float] = (-3.0, 3.0)
  launch_z: tuple[float, float] = (0.9, 1.9)

  target_x: tuple[float, float] = (2.0, 10.0)
  """Where the robot's return should land."""
  target_y: tuple[float, float] = (-3.6, 3.6)

  forehand_only: bool = False
  """Every ball to the forehand side: aimed beside the robot's right hip rather than at
  wherever the racket happens to be, and the stance rule keeps the ball on the right. The
  feed otherwise follows the racket, and at reset the racket is on the right only 41% of the
  time (the reset poses are drawn from whole clips, backhands and follow-throughs included),
  so most easy balls asked for a backhand."""
  swing_timed: bool = False
  """With forehand_only and a reset from swing-preparation clips: send the ball to where that
  swing met it, when it met it (plus timing_noise), and set the stance target to where the
  pelvis was at that moment. The robot is then asked to turn, step and hit as the player did."""
  timing_noise: float = 0.1
  time_scale: float = 1.0
  bh_speed_boost: tuple[float, float, int] | None = None
  """(start, end, env steps): extra incoming speed (m/s) for backhand balls, moving from start to
  end. A blocked ball comes back at ~0.88 of its incoming speed: at 6-9 m/s a backhand block (v15a-c
  met them at 0.5-1 m/s) returned ~5 m/s, into the net every time; at 14-17 m/s a block can land,
  which teaches the face and the aim, and taking the boost away then asks for the speed from a swing."""
  rally_balls: int = 1
  """Balls per episode. Above 1, a point that ends with balls left does not end the episode:
  the next ball is fed, timed from a swing drawn at random from the reset clips and placed
  relative to where the robot now stands. What the robot does after a stroke then decides
  how ready it is for the next - with one ball nothing asked for it, and the arm stayed
  where the follow-through left it (2.4 rad from any pre-stroke pose, the players' 0.7)."""
  time_scale_range: tuple[float, float] | None = None
  """Each timed ball's own time_scale in this range (overrides time_scale): balls that leave
  time to spare, to be waited for in the ready position. The ball's speed is drawn apart
  (incoming_speed) and the launch point moves back to keep the time."""
  time_scale_power: float = 1.0
  """time_scale = lo + (hi - lo) * u**power, u uniform: above 1 the draw leans to the
  on-time end, so the late balls stay the exception and the policy is not trained into
  expecting time it will not have (power 2 over 1.0-1.6: median 1.15, 29% at 1.3 or later)."""
  """The timed ball arrives after time_scale x the swing's own time to contact. The player had
  0.6-1.0 s from these preparation frames; the G1 took back at about 1.5 m/s against the
  players' 2.0 and was still taking back at the contact (-1.5 m/s toward the net, where the
  players were swinging through at +11.8), so it is given more time."""
  incoming_speed: tuple[float, float] = (0.0, 0.0)
  """If set, the timed ball is launched from as far away as this speed covers in its flight,
  instead of 0.5-6 m off - a ball that comes from over there rather than appearing in front."""
  launch_height: tuple[float, float] = (1.0, 1.4)
  drag_k: float = 0.03
  """Quadratic drag coefficient (1/m) for the timed-feed solve, calibrated against the
  simulated ball with tools/probe_swing_reset.py."""
  bounce_timed: bool = False
  """The timed ball bounces once and is met just past the top of its rise (see
  _bounced_timed_feed); incoming_speed is then its horizontal speed after the bounce."""
  bounce_prob: tuple[float, float, int] = (1.0, 1.0, 0)
  """With bounce_timed: the share of timed balls that bounce, from the first value to the
  second over that many env steps (0: the second value throughout)."""
  bounce_incoming_speed: tuple[float, float] = (5.0, 7.0)
  """Horizontal speed after the bounce for a bounced ball; 6-9 put its launch past the net."""
  bounce_drag_k: float = 0.038
  """Drag coefficient for the bounced solve and the numerical predictor, traced on the
  simulated ball through a bounce (0.034 fits the direct feed's shorter flights)."""
  analytic_ball: bool = False
  """The ball's strikes on the racket, court and net computed after each physics step
  (ball_physics.AnalyticBall) instead of by the contact solver."""
  racket_tangential_keep: float = 5.0 / 7.0
  """Tangential speed a ball keeps off the strings: a solid sphere brought to rolling."""
  numeric_predictor: bool = False
  """Use the numerical contact predictor for every ball (bounce_timed implies it)."""
  bounce_horizontal_keep: float = 0.90
  """Horizontal speed the court leaves a ball with, measured (tools/probe_ball_bounce.py)."""
  phase_from_prediction: bool = False
  """swing_phase (the clock the discriminator, its gate and the one-shot aim reward run on) from
  the predicted time to contact the policy observes, then the time since the contact - instead
  of from when the feed knows its ball is due, which nothing on a real robot can know. Keeps
  the reward, the observation and the discriminator on one clock."""
  contact_plane: bool = False
  """For a timed ball, predict the contact where the ball crosses the swing's contact x (a
  plane across the court) instead of by height. See _predict_contact_numeric."""
  contact_apex_margin: float = 0.3
  """For the bounced feed's predictor: a bounce peaking within this of hitting height is met at
  its peak. 0 meets it where it comes down through the swing's hitting height, which is where
  the bounced feed delivers it (about 0.1 s after the peak)."""
  bounce_contact_vz: float = 0.3
  """How fast (m/s, downward) a bounced ball is planned to be falling at the contact: 0.3 is just
  past the top of its bounce; ~5 is a high bounce coming down through the contact as steeply
  as a direct ball does (-6 m/s, 45 degrees)."""
  bounce_contact_vz_schedule: tuple[float, float, float, int] | None = None
  """(lower start, lower end, upper, env steps): each bounced ball's planned descent speed at
  contact is drawn from [lower, upper], the lower bound moving from start to end."""
  bounce_plan_drop: float = 6.0
  """Deceleration the bounced feed's drag-free plan assumes for the rise; it decides where the
  solved arc peaks relative to the contact (see _bounced_timed_feed)."""
  bounce_spin_drop: float = 0.0
  """Extra downward acceleration (m/s^2) the contact predictor assumes after a bounce, for the
  topspin the bounce gives (Magnus) and the drag on the rise."""
  forehand_point: tuple[float, float, float] = (0.35, -0.55, 0.85)
  """Where a forehand meets the ball, from the root: ahead, lateral (- = right), height."""
  stance_offset: float = 0.55
  """How far to the side of the ball's line the robot should stand.

  It was 1.0, which is this robot's entire reach. Measured on the retargeted
  references the racket gets 0.58 m from the pelvis at the median, 0.92 at the
  p99 and 1.07 at the very most; the trained policy manages 0.48, 0.77 and
  0.92. So the command asked for a fully extended arm on every ball, with no
  margin, on top of a stance error of 0.80 m - and the racket ended up 2.09 m
  from the predicted contact point with a tenth of a second to go.

  0.55 asks for the reach the references use without reaching: 0.58 at the
  median. The offset still has to exist, or the ball arrives at the robot's
  chest rather than beside it - ``ball_hits_body`` fires within 0.15 m of any
  link - but it does not have to be the whole arm.
  """
  stance_x: float = -HALF_LENGTH + 0.6
  """The deepest the robot is asked to stand; it may come forward of this."""
  max_advance: float = 6.0
  hit_height: float = 0.9
  max_time_to_contact: float = 3.0
  restitution: float = 0.74
  contact_practice: bool = False
  """Launch a slow ball through the reset racket area for contact learning."""
  contact_launch_x: tuple[float, float] = (-9.8, -9.2)
  contact_launch_y: tuple[float, float] = (0.35, 0.75)
  contact_launch_z: tuple[float, float] = (0.8, 0.95)
  contact_vx: tuple[float, float] = (-3.2, -2.6)
  contact_vy: tuple[float, float] = (-0.1, 0.1)
  contact_vz: tuple[float, float] = (2.4, 2.8)
  racket_relative_practice: bool = False
  difficulty: tuple[float, float] = (-1.0, -1.0)
  """Range of ball difficulty to sample, 0 easiest to 1 hardest. Off at -1.

  Mixing the practice feed with the real one in fixed proportions does not
  work, and the measurement is unambiguous: at 6000 iterations the policy had
  80.5% contact and 28.5% of balls landing in on the practice feed, and 0.2%
  contact on the real one - forty times worse than a run that saw only real
  balls. The two feeds share no part of the observation (0.79 m at 2.01 m/s
  against 20.27 m at 19.12), so the network can and does learn them
  separately, and puts its capacity where the reward is.

  A difficulty instead of a mixture. 0 is a ball dropped half a metre in front
  of the racket, 1 is one struck from the far baseline that bounces before it
  arrives, and every value in between exists: the launch distance, the height,
  the lateral spread, the flight time and the aim all interpolate together.
  There is no gap for the policy to specialise across.
  """
  difficulty_anneal_steps: int = 0
  """Raise the top of the difficulty range over this many environment steps.

  A fixed distribution over difficulty does not work either, and for a reason
  the exponent cannot fix: whatever share the easy balls get, the easy balls
  get worse. At 31% of the draw the policy reached 49% contact, 8.7 m/s and
  0.4% landing on a ball placed on its racket, where a feed of nothing else
  had reached 80%, 12.4 m/s and 28.5%. The stroke needs most of the data while
  it is being built.

  So the continuity belongs in time, not in the sample. Start the range at the
  easy end, finish it at the hard end, and the policy carries the stroke up
  with it. The jump that failed earlier was from a feed of all easy balls to a
  fixed half-and-half mixture, which is this with the middle taken out.
  """
  bounce_by: float = 0.3
  """Difficulty by which the ball is aimed at the ground rather than the racket.

  The bounce is the one thing in this feed that cannot be faded in - the ball
  either reaches the ground first or it does not - and tying it to the overall
  difficulty put it in the wrong place. Measured over 9216 points: a ball that
  arrives on the fly is struck 49.9% of the time and one that has bounced
  1.0%, and the share that bounce rises from 15.6% at difficulty 0.3-0.4 to
  55.6% at 0.6-0.7, which is exactly where contact falls from 60% to 3%.
  The policy never met a bounced ball anywhere it could learn about one.

  So the bounce gets its own, earlier ramp. By 0.3 every ball is aimed at the
  ground, while distance, speed and spread go on climbing to 1.0 - the robot
  learns to play a bounce from four metres before it has to play one from
  nineteen. Every real ball bounces, so this is not an extra difficulty; it is
  the one that was arriving last.
  """
  difficulty_anneal_done: int = 0
  """Steps of the anneal already served, for picking it up after a resume.

  ``common_step_counter`` starts again at zero in a new run, so without this a
  resumed run walks the curriculum from the beginning and throws away the part
  it has already climbed.
  """
  difficulty_exponent: float = 1.0
  """Shape of the difficulty draw: u = lo + (hi - lo) * rand ** exponent.

  1.0 is uniform, which gives the easy balls only a tenth of the data - and the
  easy balls are where the stroke is learnt. It showed: the outgoing speed at
  difficulty 0 went 6.44, 7.55, 7.89 m/s over three thousand iterations and the
  ball carried 7 m of the 11 it needs, where a feed of nothing but easy balls
  had reached 12.4 m/s and put 46% of them over the net.

  Above 1.0 the draw bends toward the easy end - at 2.0 the mean difficulty is
  a third rather than a half, and a quarter of the balls fall below 0.25 -
  without ever dropping the hard ones, which is what keeps the two ends joined.
  """
  practice_fraction: float = 1.0
  """Share of points that use the racket-relative practice feed.

  The practice feed launches the ball 0.40 to 0.55 m in front of the racket,
  within 4 cm either side, at 2 m/s. It exists because the stroke cannot be
  found on the real feed - contact there runs at 3 to 8%, so the reward for
  what happens after contact almost never fires - and on the practice feed it
  is found in 500 iterations.

  But a ball aimed at the racket asks for no footwork at all, so a policy
  trained only on it learns to swing at a ball in front of its chest and
  nothing else, and the interception it had is trained away. Below 1.0 the
  rest of the points come from the ordinary feed, so the stroke is learnt on
  the easy balls while the footwork keeps being exercised on the real ones,
  in the same run. That is cheaper than teaching it twice.
  """
  """Place the serve near this reset pose's racket, across varied tennis poses."""
  relative_x: tuple[float, float] = (0.40, 0.55)
  relative_y: tuple[float, float] = (-0.04, 0.04)
  relative_z: tuple[float, float] = (-0.04, 0.04)
  relative_vx: tuple[float, float] = (-2.2, -1.8)
  intercept_practice: bool = False
  """Move to a nearby predicted contact point before striking."""
  intercept_time: tuple[float, float] = (0.25, 0.6)
  intercept_dx: tuple[float, float] = (-0.2, 0.4)
  intercept_dy: tuple[float, float] = (-0.3, 0.3)
  intercept_speed: tuple[float, float] = (3.5, 4.5)

  def build(self, env) -> "RallyCommand":
    return RallyCommand(self, env)


def _predict_contact(
  pos: torch.Tensor,
  vel: torch.Tensor,
  hit_height: float | torch.Tensor,
  restitution: float,
  already_bounced: torch.Tensor,
  root_x: torch.Tensor | None = None,
  volley_margin: float = 0.5,
  drag_k: float | None = None,
  bounce_keep: float = 1.0,
  spin_drop: float = 0.0,
  apex_margin: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Where *and when* the ball next passes through a reachable height.

  The time was always computed here and thrown away, and throwing it away is
  why the robot misses. Told only where to stand, it goes there at whatever pace
  it likes: measured against the ball it is early 45% of the time and late 46%,
  with the closest approach 1.43 m apart in space-time but 0.53 m apart if the
  two were allowed to happen at different moments. It visits the right place.
  It is not there when the ball is.

  Gravity and one bounce, no drag: the arc is a little long for the same reason
  everything here is, but it has to rank places on the court, not predict them,
  and it has to do it for four thousand environments every step.
  """
  g = GRAVITY
  z, vz = pos[:, 2], vel[:, 2]
  hit_height = torch.as_tensor(hit_height, dtype=z.dtype, device=z.device).expand_as(z)
  # Horizontal travel in time t. With drag_k, quadratic drag on the horizontal speed alone,
  # which integrates exactly to ln(1 + k v t) / k (and runs on through a bounce unchanged).
  # The fixed range factor it replaces was fitted to long baseline flights; on the timed
  # feed's 1-1.5 s balls it put the contact 0.25-0.64 m too far toward the net.
  vh = vel[:, :2].norm(dim=-1).clamp(min=1e-6)
  def travel(t: torch.Tensor) -> torch.Tensor:
    if drag_k is None:
      return vel[:, :2] * (t * DRAG_RANGE_FACTOR).unsqueeze(-1)
    return vel[:, :2] / vh.unsqueeze(-1) * (torch.log1p(drag_k * vh * t) / drag_k).unsqueeze(-1)
  # A ball that has bounced is on the rise the bounce gave it, which the topspin and the drag
  # decelerate faster than gravity alone (spin_drop).
  gz = torch.where(already_bounced, torch.full_like(z, g + spin_drop), torch.full_like(z, g))
  # Time to the ground from here.
  disc = (vz * vz + 2 * gz * z).clamp(min=0.0)
  t_ground = (vz + disc.sqrt()) / gz
  # A ball that has not bounced yet will be met after it bounces, not on the way
  # down to it. Taking the pre-bounce crossing of hitting height put the stance
  # three and a half metres too far forward - a real place the ball passes
  # through, but a half-volley at the feet rather than the stroke we want.
  disc_h_raw = vz * vz - 2 * gz * (hit_height - z)
  reaches = disc_h_raw >= 0.0
  t_direct = (vz + disc_h_raw.clamp(min=0.0).sqrt()) / gz
  # ...unless it would land at the robot's feet or behind it, which is a ball to be taken in
  # the air - the rule a player uses. Without it every unbounced ball was predicted after a
  # bounce: the timed feed, aimed straight at the contact point, was reported to the policy
  # as arriving 1.07 s later than it did, at a point several metres behind the robot, and the
  # schedule reward pulled the racket that way (it met the ball 0.17 m short of it).
  lands_behind = torch.zeros_like(already_bounced)
  if root_x is not None:
    x_land = pos[:, 0] + travel(t_ground)[:, 0]
    lands_behind = x_land < root_x + volley_margin
  # Met on its way down through hitting height - including a bounced ball still rising
  # toward it, which the old "z > hit_height" test sent to a second bounce: on the bounced
  # timed feed that put the contact 4.4 m behind the ball and up to 2 s late once it had
  # bounced. A bounced ball whose rise stops short of hitting height is met at its apex.
  reaches_direct = (
    (already_bounced | lands_behind) & reaches & (t_direct > 0.0) & (t_direct < t_ground)
  )
  t_apex = vz / gz
  z_apex = z + vz * vz / (2 * gz)
  # A bounce that peaks near hitting height is met at its peak, the way a player takes it.
  # Asking instead where it comes back down through hitting height is ill-conditioned there:
  # 5 cm of error in the peak moves that crossing by 0.1 s, 0.7 m along the court.
  apex_case = already_bounced & (vz > 0.0) & (~reaches | (z_apex < hit_height + apex_margin))
  reaches_direct = reaches_direct & ~apex_case
  # Past its peak and already below hitting height: the moment to meet it is now, not after a
  # second bounce (which put 14% of the bounced feed's predictions 2 s late).
  now_case = already_bounced & (vz <= 0.0) & (z < hit_height + apex_margin) & ~reaches_direct
  if apex_margin > 0.0:
    apex_case = apex_case | now_case
    t_apex = torch.where(now_case, torch.zeros_like(t_apex), t_apex)
    z_apex = torch.where(now_case, z, z_apex)

  vz_up = -restitution * (vz - gz * t_ground)
  gu = g + spin_drop
  apex_height = vz_up.square() / (2 * gu)
  # Low bounces cannot pass through hit_height. Aim just below their real apex
  # instead of clamping a negative discriminant and labeling it as a crossing
  # at a height the ball never reaches.
  bounced_hit_height = torch.minimum(hit_height, 0.9 * apex_height)
  disc_b = (vz_up.square() - 2 * gu * bounced_hit_height).clamp(min=0.0)
  t_after = t_ground + (vz_up + disc_b.sqrt()) / gu
  # The same rule for the bounce still to come: a peak near hitting height is met at the peak.
  at_peak = apex_height < hit_height + apex_margin
  bounced_hit_height = torch.where(at_peak, apex_height, bounced_hit_height)
  t_after = torch.where(at_peak, t_ground + vz_up / gu, t_after)

  t = torch.where(reaches_direct, t_direct, torch.where(apex_case, t_apex, t_after)).clamp(0.0, 3.0)
  out = pos.clone()
  # The same drag that costs the launch a quarter of its range costs this arc
  # the same quarter. Ignoring it put the predicted contact past the baseline,
  # where the stance clamp pinned it two and a half metres behind the ball.
  if drag_k is not None and bounce_keep != 1.0:
    # The court takes a tenth of the horizontal speed at the bounce (probe_ball_bounce.py).
    after = ~reaches_direct & (t > t_ground)
    v1 = bounce_keep * vh / (1.0 + drag_k * vh * t_ground)
    s1 = torch.log1p(drag_k * vh * t_ground) / drag_k
    s2 = torch.log1p(drag_k * v1 * (t - t_ground).clamp(min=0.0)) / drag_k
    s_all = torch.where(after, s1 + s2, torch.log1p(drag_k * vh * t) / drag_k)
    out[:, :2] = pos[:, :2] + vel[:, :2] / vh.unsqueeze(-1) * s_all.unsqueeze(-1)
  else:
    out[:, :2] = pos[:, :2] + travel(t)
  out[:, 2] = torch.where(reaches_direct, hit_height, torch.where(apex_case, z_apex, bounced_hit_height))
  return out, t


class RallyCommand(CommandTerm):
  cfg: RallyCommandCfg

  def __init__(self, cfg: RallyCommandCfg, env):
    super().__init__(cfg, env)
    self.ball = env.scene[cfg.ball_name]
    self.robot = env.scene[cfg.robot_name]
    n, dev = self.num_envs, self.device
    self.target_land = torch.zeros(n, 3, device=dev)
    self._balls_done = torch.zeros(n, dtype=torch.long, device=dev)
    # Finished points of the episode, for the metrics (mdp._log_episode_terms): columns are
    # [points, touched, landed, crossed] for forehand balls then the same for backhand balls.
    self._pts = torch.zeros(n, 8, device=dev)
    # Frontier feeds (frontier.py): the features of the ball in play, whether it was moved off
    # its clip, and whether it is still to be scored.
    self._fr_x = torch.zeros(n, 7, device=dev)
    self._fr_moved = torch.zeros(n, dtype=torch.bool, device=dev)
    self._fr_on = torch.zeros(n, dtype=torch.bool, device=dev)
    self._ball_switch = torch.zeros(n, dtype=torch.bool, device=dev)
    self._ball_refeed = torch.zeros(n, dtype=torch.bool, device=dev)
    # Frames of the episode with the pelvis over 1.5 m/s, and of those the ones travelling within
    # 30 degrees of its heading (the players: 56-94%).
    self._run_fast = torch.zeros(n, device=dev)
    self._run_fwd = torch.zeros(n, device=dev)
    # The ball's stroke: 0 forehand, 1 backhand (the swing record it was timed from).
    self.stroke_backhand = torch.zeros(n, device=dev)
    self._refeed_pending = torch.zeros(n, dtype=torch.bool, device=dev)
    self.target_stance = torch.zeros(n, 3, device=dev)
    self.time_to_contact = torch.full((n,), 3.0, device=dev)
    self._intercept_stance = torch.zeros(n, 3, device=dev)
    self._is_practice = torch.zeros(n, dtype=torch.bool, device=dev)
    self._practice_stance = torch.zeros(n, 3, device=dev)
    self._u = torch.zeros(n, device=dev)
    self._swing_stance = torch.zeros(n, 2, device=dev)
    self._swing_stance_on = torch.zeros(n, dtype=torch.bool, device=dev)
    # When the timed ball is due at the contact point, in seconds from the start of the
    # episode (the feed is only drawn at reset). NaN for a ball that is not timed.
    self.swing_t_arrive = torch.full((n,), float("nan"), device=dev)
    # The height the contact is predicted at: the swing's own for a timed ball, else hit_height.
    self.hit_height_env = torch.full((n,), cfg.hit_height, device=dev)
    # Where a timed ball is to be met along the court (its swing's contact x); NaN otherwise.
    self.hit_plane_x = torch.full((n,), float("nan"), device=dev)
    self.predicted_contact = torch.zeros(n, 3, device=dev)
    self.predicted_contact_vel = torch.zeros(n, 3, device=dev)
    self.ball_bounce_feed = torch.zeros(n, dtype=torch.bool, device=dev)
    # Predicted-clock bookkeeping: the episode time the predicted contact (or the contact
    # itself) came, NaN before; and the phase computed from it at the last update.
    self._phase_zero_t = torch.full((n,), float("nan"), device=dev)
    self._prev_ball_v = torch.zeros(n, 3, device=dev)
    self._ball_spin = torch.zeros(n, 3, device=dev)
    self._pred_phase = torch.full((n,), float("nan"), device=dev)
    self._hold_stance = torch.zeros(n, 3, device=dev)
    self.metrics["stance_error"] = torch.zeros(n, device=dev)
    self._bounced = torch.zeros(n, dtype=torch.bool, device=dev)
    self._prev_vz = torch.zeros(n, device=dev)

  @property
  def command(self) -> torch.Tensor:
    """What the policy is told to achieve: the return's target landing point."""
    return self.target_land

  def _uniform(self, env_ids, lo: float, hi: float) -> torch.Tensor:
    return torch.rand(len(env_ids), device=self.device) * (hi - lo) + lo

  def _practice_feed(self, env_ids: torch.Tensor):
    """A ball put where the racket already is, to teach the stroke."""
    cfg = self.cfg
    # Reset events have written joint state, but derived site positions are
    # still from the previous episode until forward() runs. A single forward
    # here lets the launcher follow the actual sampled racket pose.
    self._env.scene.write_data_to_sim()
    self._env.sim.forward()
    racket_id = self.robot.site_names.index("racket_point")
    center = (self.robot.data.site_pos_w[env_ids, racket_id]
              - self._env.scene.env_origins[env_ids])
    launch = center + torch.stack(
      [self._uniform(env_ids, *cfg.relative_x),
       self._uniform(env_ids, *cfg.relative_y),
       self._uniform(env_ids, *cfg.relative_z)],
      dim=1,
    )
    vel = torch.zeros_like(launch)
    vel[:, 0] = self._uniform(env_ids, *cfg.relative_vx)
    return launch, vel

  def _continuum_feed(self, env_ids: torch.Tensor):
    """One feed from a ball on the racket to one struck from the far baseline.

    At u=0 the ball appears half a metre in front of the racket at 2 m/s, which
    is the practice feed and is where the stroke can be found. At u=1 it is
    launched from 19 m at 1.7 m, aimed three metres short of the robot so it
    bounces on the way, with a metre and a half of lateral spread - the real
    feed. Everything between is a real ball, just a nearer and slower one.
    """
    cfg = self.cfg
    self._swing_stance_on[env_ids] = False
    self.swing_t_arrive[env_ids] = float("nan")
    self.hit_height_env[env_ids] = cfg.hit_height
    self.hit_plane_x[env_ids] = float("nan")
    self._phase_zero_t[env_ids] = float("nan")
    self._pred_phase[env_ids] = float("nan")
    lo, hi = cfg.difficulty
    if cfg.difficulty_anneal_steps > 0:
      done = min(1.0, (float(self._env.common_step_counter)
                       + cfg.difficulty_anneal_done)
                 / cfg.difficulty_anneal_steps)
      hi = lo + (hi - lo) * done
    self._env.scene.write_data_to_sim()
    self._env.sim.forward()
    root = (self.robot.data.root_link_pos_w[env_ids]
            - self._env.scene.env_origins[env_ids])
    rid = self.robot.site_names.index("racket_point")
    racket = (self.robot.data.site_pos_w[env_ids, rid]
              - self._env.scene.env_origins[env_ids])
    n = len(env_ids)
    u = lo + (hi - lo) * torch.rand(n, device=self.device).pow(
      cfg.difficulty_exponent
    )
    self._u[env_ids] = u

    def lerp(a: float, b: float) -> torch.Tensor:
      return a + (b - a) * u

    # Where it comes from, and where it is going.
    dist = lerp(0.5, 19.0)
    height = lerp(0.9, 1.7)
    spread = lerp(0.04, 1.5)
    # How far in front the ball first lands. On the bounce's ramp, not the
    # overall one, so that the landing point and the aim height arrive
    # together instead of the ball being aimed at the floor underneath itself.
    short = 3.0 * (u / max(cfg.bounce_by, 1e-6)).clamp(max=1.0)
    flight = lerp(0.25, 1.25)
    flight_override = None

    # Aim beside the robot, by the same offset the stance rule uses, not at the
    # racket. Aiming at the racket makes the ball's arrival depend on where the
    # robot is, which the stance rule assumes it does not - so the rule told
    # the robot to step away from a ball already on its strings. Offsetting the
    # aim instead means "stay where you are" is what the rule returns at u=0,
    # and it keeps meaning the right thing all the way to u=1.
    # On the side the racket is on. The robot has one arm holding it, so a ball
    # put on the other side has to be reached across for, and at u=0 there are
    # only 0.25 s to do it in - half the easy balls were unplayable by
    # construction.
    side = cfg.stance_offset * torch.sign(racket[:, 1] - root[:, 1])
    wander = (torch.rand(n, device=self.device) * 2 - 1) * spread
    if cfg.forehand_only:
      # The forehand point stands in for the racket: the ball goes to the right of the
      # robot whatever pose it was reset into. World y is the robot's lateral axis because
      # the robot starts facing the net (+x), within +-11 degrees.
      fx, fy, fz = cfg.forehand_point
      racket = torch.stack([root[:, 0] + fx, root[:, 1] + fy, torch.full_like(root[:, 0], fz)], 1)
      side = torch.full_like(side, fy)
      sw = getattr(self._env, "_swing_reset", None)
      if cfg.swing_timed and sw is not None and not torch.isnan(sw[env_ids, 0]).any():
        sw = sw[env_ids]
        # Where the swing is placed: around the robot, or (ADAPT_RALLY_COURT_FEED=1, for the
        # rally's later balls) around its home on the court - where it was spawned - so a ball
        # comes to a place on the court whatever the robot did last, and getting back toward the
        # middle after a wide ball pays, as in a real rally. The first ball is the same either way.
        home = getattr(self._env, "_home_xy", None)
        if home is not None and getattr(self, "_in_refeed", False) and os.environ.get("ADAPT_RALLY_COURT_FEED", "0") == "1":
          base = home[env_ids]
          cx = (base[:, 0] + sw[:, 1]).clamp(-HALF_LENGTH - 3.0, -2.0)
          cy = (base[:, 1] + sw[:, 2]).clamp(-5.0, 5.0)
        else:
          cx, cy = root[:, 0] + sw[:, 1], root[:, 1] + sw[:, 2]
        racket = torch.stack([cx, cy, sw[:, 3]], 1)
        self.stroke_backhand[env_ids] = sw[:, 6] if sw.shape[1] > 6 else 0.0
        if getattr(self, "_bf_gap_next", None) is not None:
          if getattr(self, "ball_first_gap", None) is None:
            self.ball_first_gap = torch.full((self._env.num_envs,), float("nan"), device=self.device)
          self.ball_first_gap[env_ids] = torch.where(self._bf_gap_next[env_ids] > 0, self._bf_gap_next[env_ids], float("nan"))
          self._bf_gap_next[env_ids] = 0.0
        side = torch.zeros_like(side)
        noise = (torch.rand(n, device=self.device) * 2 - 1) * cfg.timing_noise
        ts = cfg.time_scale
        if cfg.time_scale_range is not None:
          lo_t, hi_t = cfg.time_scale_range
          ts = lo_t + (hi_t - lo_t) * torch.rand(n, device=self.device).pow(cfg.time_scale_power)
        flight_override = (sw[:, 0] * ts + noise).clamp(min=0.3)
        spd_s = os.environ.get("ADAPT_RALLY_COURT_FEED_SPEED")
        if spd_s and getattr(self, "_in_refeed", False) and os.environ.get("ADAPT_RALLY_COURT_FEED", "0") == "1":
          # Time to get there: placed around the robot's home, a rally ball can be several metres
          # from where the robot is, while its time is the clip's own (1.0-1.5 s, for a player
          # who started next to it). At least the distance to the stance at this speed plus a
          # moment to set up. Without it, v23c's falls were almost all on balls 2-3 (268 of 277),
          # 97% before reaching the ball, pelvis at a median 1.6 m/s.
          v_, t_ = (float(x) for x in spd_s.split(",")) if "," in spd_s else (float(spd_s), 0.4)
          stance_xy = racket[:, :2] - sw[:, 1:3] + sw[:, 4:6]
          # ADAPT_RALLY_COURT_FEED_FROM=home: the distance from home, not from where the robot is.
          # Measured from the robot, a robot that stayed where it struck was given the time to
          # come from there, so staying cost nothing: v36h 9246 came back a median -0.05..+0.04 m
          # between its contact and the next feed. From home, the time is the same wherever the
          # robot stands, as an opponent's ball's would be.
          src_xy = root[:, :2]
          if os.environ.get("ADAPT_RALLY_COURT_FEED_FROM", "robot") == "home" and home is not None:
            src_xy = home[env_ids]
          need = (stance_xy - src_xy).norm(dim=-1) / max(v_, 0.1) + t_
          flight_override = torch.maximum(flight_override, need)
          if os.environ.get("ADAPT_RALLY_NAN_DEBUG") == "1" and bool((flight_override > 3.0).any()):
            j_ = torch.nonzero(flight_override > 3.0).flatten()[:4]
            fe_ = getattr(self, "_feint_now", None)
            print("[LONG_FEED] feint", fe_[env_ids[j_]].tolist() if fe_ is not None else None,
                  "flight", flight_override[j_].tolist(), "stance", stance_xy[j_].tolist(),
                  "home", src_xy[j_].tolist(), "row", sw[j_, :7].tolist(), flush=True)
        self.swing_t_arrive[env_ids] = flight_override
        self.hit_height_env[env_ids] = sw[:, 3]
        self.hit_plane_x[env_ids] = racket[:, 0]
        self._swing_stance[env_ids] = racket[:, :2] - sw[:, 1:3] + sw[:, 4:6]
        self._swing_stance_on[env_ids] = True
    # Aim at the racket where it actually is when the ball is easy, and at a
    # point on the court when it is hard. The racket is not in a fixed place
    # at launch - the reset pose comes from the motion clips, so its height
    # runs 0.46 to 1.19 m and it can sit a third of a metre behind the root -
    # and a fixed aim point therefore missed it by 0.24 m with the robot
    # standing still. That is why difficulty 0 managed 13.5% contact where the
    # feed that launched relative to the racket managed 60.8%.
    aim_y = racket[:, 1] + u * (root[:, 1] + side + wander - racket[:, 1])
    if flight_override is not None:
      # A timed ball goes where this swing met it; the pull toward "beside the robot" that
      # the difficulty applies would move it 0.1 m off. Only the wander stays, as noise.
      aim_y = racket[:, 1] + u * wander
    b = (u / max(cfg.bounce_by, 1e-6)).clamp(max=1.0)
    aim_z = racket[:, 2] + b * (0.06 - racket[:, 2])
    launch = torch.stack(
      [racket[:, 0] + dist,
       aim_y + (torch.rand(n, device=self.device) * 2 - 1) * 0.1 * spread,
       racket[:, 2] + u * (height - racket[:, 2])],
      dim=1,
    )
    aim = torch.stack([racket[:, 0] + short, aim_y, aim_z], dim=1)
    boost = None
    if flight_override is not None and cfg.incoming_speed[1] > 0:
      lo_s, hi_s = cfg.incoming_speed
      su = getattr(self._env, "_sgs_speed_u", None)
      # Success-guided sampling picks the speed band along with the clip (reset.py).
      su = su[env_ids] if su is not None else torch.rand(n, device=self.device)
      speed = lo_s + (hi_s - lo_s) * su
      if cfg.bh_speed_boost is not None:
        b0, b1, n_b = cfg.bh_speed_boost
        bf = min(1.0, float(self._env.common_step_counter) / max(n_b, 1))
        boost = (b0 + (b1 - b0) * bf) * self.stroke_backhand[env_ids]
        speed = speed + boost
      launch = launch.clone()
      launch[:, 0] = aim[:, 0] + speed * flight_override
      launch[:, 1] = aim[:, 1]
      h0, h1 = cfg.launch_height
      launch[:, 2] = h0 + (h1 - h0) * torch.rand(n, device=self.device)
    # Aim long, so that drag brings it back to where it was wanted.
    aim_corrected = launch + (aim - launch) / DRAG_RANGE_FACTOR
    aim_corrected[:, 2] = aim[:, 2]
    if flight_override is not None:
      flight = flight_override
    t = flight.unsqueeze(1)
    vel = (aim_corrected - launch) / t
    vel[:, 2] += 0.5 * GRAVITY * flight
    if flight_override is not None:
      # A timed ball has to arrive at the contact on time and at its height. The range
      # factor made these short, slow feeds 0.15 s early and 0.4 m high; dropping it made
      # them 0.07 s late and 0.33 m low. Solve the drag properly instead.
      vel = _launch_velocity_with_drag(launch, aim, flight, cfg.drag_k)
      self.ball_bounce_feed[env_ids] = False
      if cfg.bounce_timed and cfg.incoming_speed[1] > 0:
        # Which balls bounce: all of them, or a share that grows over training (bounce_prob),
        # so a policy that hits the direct ball keeps doing so while it learns the bounced one.
        p0, p1, ramp = cfg.bounce_prob
        done_frac = min(1.0, float(self._env.common_step_counter) / ramp) if ramp > 0 else 1.0
        share = p0 + (p1 - p0) * done_frac
        sgs_b = getattr(self._env, "_sgs_bounce", None)
        # Success-guided sampling decides the type with the clip (reset.py), when it is on.
        b = sgs_b[env_ids] if sgs_b is not None else torch.rand(n, device=self.device) < share
        bt_s = os.environ.get("ADAPT_RALLY_BOUNCE_T_MAX")
        if bt_s:
          # ADAPT_RALLY_BOUNCE_T_MAX = "s": a ball with longer than this to arrive comes direct (a lob),
          # not bounced. The bounced solve runs the pre-bounce arc backward under drag, which has
          # no solution once the arc would come down near terminal speed: from ~3.7 s the launch
          # came out at hundreds of m/s from below the court, from ~4.5 s NaN (court feeds give
          # rally balls up to 4.3 s: |stance - home| / 1.2 + 0.8; a feint's stance behind the run
          # more).
          b = b & (flight_override <= float(bt_s))
        if b.any():
          bi = torch.nonzero(b).flatten()
          h0, h1 = cfg.launch_height
          lz = h0 + (h1 - h0) * torch.rand(len(bi), device=self.device)
          target = aim[bi].clone(); target[:, 2] = racket[bi, 2]
          su_b = su[bi] if cfg.incoming_speed[1] > 0 else torch.rand(len(bi), device=self.device)
          lo_b, hi_b = cfg.bounce_incoming_speed
          speed_b = lo_b + (hi_b - lo_b) * su_b
          if boost is not None:
            speed_b = speed_b + boost[bi]
          cvz = cfg.bounce_contact_vz
          if cfg.bounce_contact_vz_schedule is not None:
            # Each bounced ball its own steepness, between a lower bound that falls over
            # training and a fixed upper one: steep (a high bounce, coming down like a direct
            # ball) first, flat later. With only flat ones the policy touched none of them,
            # while at 42 degrees the same policy touched 24%.
            lo0, lo1, hi, ramp_vz = cfg.bounce_contact_vz_schedule
            f = min(1.0, float(self._env.common_step_counter) / ramp_vz) if ramp_vz > 0 else 1.0
            lo = lo0 + (lo1 - lo0) * f
            cvz = lo + (hi - lo) * torch.rand(len(bi), device=self.device)
          l_b, v_b, total = _bounced_timed_feed(target, flight[bi], speed_b, lz, cfg.bounce_drag_k,
                                                cfg.restitution, cfg.bounce_horizontal_keep,
                                                cfg.bounce_plan_drop, cvz)
          launch = launch.clone(); vel = vel.clone()
          launch[bi] = l_b; vel[bi] = v_b
          # Where the drag-free plan could not fit the bounce in, the ball is due later.
          self.swing_t_arrive[env_ids[bi]] = total
          self.ball_bounce_feed[env_ids[bi]] = True
    return launch, vel

  def compute_substep(self, dt: float) -> None:
    if not self.cfg.analytic_ball:
      return
    if getattr(self, "_ball_phys", None) is None:
      from mjlab.tasks.rally.ball_physics import AnalyticBall
      from mjlab.tasks.rally.mdp import BALL_RACKET_RESTITUTION
      self._ball_phys = AnalyticBall(self._env, BALL_RACKET_RESTITUTION, self.cfg.racket_tangential_keep,
                                     self.cfg.restitution, self.cfg.bounce_horizontal_keep)
    self._ball_phys.substep(dt)

  @property
  def swing_phase_due(self) -> torch.Tensor:
    """Seconds since the timed ball was due at the contact point: -1.0 is a second before it,
    0 the contact. NaN where the ball is not timed. The same clock as a reference swing's time
    from its hand-speed peak, which is where the players met the ball."""
    return self._env.episode_length_buf.float() * self._env.step_dt - self.swing_t_arrive

  @property
  def swing_phase(self) -> torch.Tensor:
    """The swing clock the training uses: swing_phase_due, or with phase_from_prediction the
    predicted one (see _update_command)."""
    if self.cfg.phase_from_prediction:
      return self._pred_phase
    return self.swing_phase_due

  def _ordinary_feed(self, env_ids: torch.Tensor):
    """A ball hit from the far baseline, which has to be gone and met."""
    cfg = self.cfg
    launch = torch.stack(
      [
        self._uniform(env_ids, *cfg.launch_x),
        self._uniform(env_ids, *cfg.launch_y),
        self._uniform(env_ids, *cfg.launch_z),
      ],
      dim=1,
    )
    aim = torch.stack(
      [
        self._uniform(env_ids, *cfg.incoming_x),
        self._uniform(env_ids, *cfg.incoming_y),
        torch.full((len(env_ids),), 0.06, device=self.device),
      ],
      dim=1,
    )
    # Aim long, so that drag brings it back to where it was wanted.
    aim_corrected = launch + (aim - launch) / DRAG_RANGE_FACTOR
    aim_corrected[:, 2] = aim[:, 2]

    t = self._uniform(env_ids, *cfg.flight_time).unsqueeze(1)
    vel = (aim_corrected - launch) / t
    vel[:, 2] += 0.5 * GRAVITY * t.squeeze(1)
    return launch, vel

  def _refeed(self, env_ids: torch.Tensor) -> None:
    """The rally's next ball, for envs whose point just ended with balls left."""
    from mjlab.tasks.rally.mdp import RallyState

    from mjlab.tasks.rally.mdp import RallyState as _RS
    fe_ = getattr(self, "_feint_now", None)
    ids_all_ = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
    fe_ids = fe_[ids_all_] if fe_ is not None else torch.zeros(len(ids_all_), dtype=torch.bool, device=self.device)
    if not bool(fe_ids.all()):
      self._switch_record(ids_all_[~fe_ids], _RS.get(self._env).landed[ids_all_[~fe_ids]])
    prev_bh_all = (self.stroke_backhand[torch.as_tensor(env_ids, device=self.device, dtype=torch.long)] > 0.5).clone()
    pool = getattr(self._env, "_swing_pool", None)
    sw = getattr(self._env, "_swing_reset", None)
    if pool is not None and sw is not None:
      env = self._env
      force = None
      if os.environ.get("ADAPT_RALLY_SGS_REFEED", "0") == "1" and getattr(env, "_sgs", None) is not None \
          and getattr(env, "_clip_of", None) is not None:
        # Each ball of the rally through success-guided sampling, scored on its own: the point
        # that just ended goes to its own configuration, and the next ball draws a clip, speed
        # band and ball type afresh (otherwise the later balls were uniform frames that kept the
        # first ball's speed band and type, and the episode's last point was scored against the
        # first ball's configuration).
        from mjlab.tasks.rally.mdp import RallyState
        from mjlab.tasks.rally.reset import _sgs_pick
        from mjlab.tasks.rally.sgs import episode_success
        st0 = RallyState.get(env)
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        cfg_ids = env._sgs_cfg[ids]
        ran = cfg_ids >= 0
        env._sgs.record(cfg_ids[ran], episode_success(st0)[ids][ran])
        force = None
        sw_s = os.environ.get("ADAPT_RALLY_SWITCH_SHARE")
        if sw_s:
          # ADAPT_RALLY_SWITCH_SHARE = "auto[,gain,lo,hi]" or a fixed share: how often the next ball
          # is the other stroke than the one just played (forehand -> backhand or back). auto: more
          # switches while switched balls land less than repeated ones, measured on the evaluation
          # stream (ADAPT_RALLY_EVAL_SHARE): p = 0.5 + gain * (same - switch) within [lo, hi]. A fall
          # in the v28a video came turning from a forehand's follow-through into a backhand set-up.
          if sw_s.startswith("auto"):
            parts = sw_s.split(",")
            g_, lo_, hi_ = (float(parts[1]), float(parts[2]), float(parts[3])) if len(parts) == 4 else (2.0, 0.3, 0.8)
            r_ = getattr(env, "_switch_rate", None)
            p_sw = 0.5 if r_ is None else max(lo_, min(hi_, 0.5 + g_ * float(r_[0] - r_[1])))
          else:
            p_sw = float(sw_s)
          env._switch_p_now = p_sw
          prev_bh = self.stroke_backhand[ids] > 0.5
          force = torch.where(torch.rand(len(ids), device=self.device) < p_sw, ~prev_bh, prev_bh)
        pick = _sgs_pick(env, ids, env._clip_of, force)
      else:
        pick = torch.randint(0, pool.shape[0], (len(env_ids),), device=self.device)
      ev_ = getattr(env, "_eval_ep", None)
      if ev_ is not None and getattr(env, "_swing_kind_all", None) is not None:
        from mjlab.tasks.rally.reset import _uniform_stroke_pick
        e_ = ev_[torch.as_tensor(env_ids, device=self.device, dtype=torch.long)]
        if bool(e_.any()):
          pick = pick.clone()
          pick[e_] = _uniform_stroke_pick(env, int(e_.sum()))
          if getattr(env, "_sgs_cfg", None) is not None:
            ii_ = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)[e_]
            env._sgs_cfg[ii_] = -1
            env._sgs_speed_u[ii_] = torch.rand(len(ii_), device=self.device)
      sw[env_ids] = pool[pick]
      turn_s = os.environ.get("ADAPT_RALLY_REFEED_TURN_MAX")
      home = getattr(env, "_home_xy", None)
      open_s = os.environ.get("ADAPT_RALLY_OPEN_COURT")
      cross_s = os.environ.get("ADAPT_RALLY_REFEED_CROSS")
      if (turn_s or open_s or cross_s or bool(fe_ids.any())) and home is not None and os.environ.get("ADAPT_RALLY_COURT_FEED", "0") == "1":
        # ADAPT_RALLY_REFEED_TURN_MAX = "deg0,deg1,env_steps": the next ball is redrawn (up to 8
        # times) while running to its stance would need the robot to turn more than this from its
        # heading, the limit going from deg0 to deg1; stances within 0.5 m don't count. 57% of
        # v23e's rally balls asked for a turn of 90 degrees or more (32% over 135), and its falls
        # came 0.4-1.2 s after such a ball was fed, at ~1.7 m/s.
        a0, a1, ns = (float(v) for v in turn_s.split(",")) if turn_s else (180.0, 180.0, 1.0)
        lim = math.radians(a0 + (a1 - a0) * min(1.0, float(env.common_step_counter) / max(ns, 1.0)))
        ids_ = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        rob_ = self.robot.data
        root_ = rob_.root_link_pos_w[ids_, :2] - env.scene.env_origins[ids_, :2]
        q_ = rob_.root_link_quat_w[ids_]
        yaw_ = torch.atan2(2 * (q_[:, 0] * q_[:, 3] + q_[:, 1] * q_[:, 2]), 1 - 2 * (q_[:, 2] ** 2 + q_[:, 3] ** 2))
        # ADAPT_RALLY_OPEN_COURT = "p": on this share of balls the opponent plays to the open court:
        # with the robot 0.5 m or more from home, a ball whose stance lies on the robot's side of
        # home is redrawn, as a player hits away from an opponent who has not recovered. At home it
        # changes nothing.
        off_ = root_ - home[ids_]
        open_on = (torch.rand(len(ids_), device=self.device) < float(open_s or 0.0)) & (off_.norm(dim=-1) >= 0.5)
        # ADAPT_RALLY_REFEED_CROSS = "p[,d_min]": on this share of later balls the stance is redrawn
        # until it lies d_min (1.5 m) or more away across the body (forehand: to the robot's left,
        # backhand: to its right, 45-135 deg off the heading) or behind (over 135 deg). At equal
        # required speed these were touched 34-56% vs 91% forward, and they are 2-5% of balls.
        cr_p, cr_d = ((float(v) for v in (cross_s + ",1.5").split(",")[:2]) if cross_s else (0.0, 1.5))
        cross_on = torch.rand(len(ids_), device=self.device) < cr_p
        for _ in range(24 if (bool(fe_ids.any()) or bool(cross_on.any())) else 8):
          rows_ = sw[ids_]
          dv = home[ids_] + rows_[:, 4:6] - root_
          ang = torch.abs(torch.remainder(torch.atan2(dv[:, 1], dv[:, 0]) - yaw_ + math.pi, 2 * math.pi) - math.pi)
          bad = (ang > lim) & (dv.norm(dim=-1) >= 0.5)
          bad = bad | (open_on & ((rows_[:, 4:6] * off_).sum(-1) > 0))
          if bool(cross_on.any()):
            rel = torch.remainder(torch.atan2(dv[:, 1], dv[:, 0]) - yaw_ + math.pi, 2 * math.pi) - math.pi
            bh_ = rows_[:, 6] > 0.5
            side = torch.where(bh_, rel < -math.pi / 4, rel > math.pi / 4) | (rel.abs() > 3 * math.pi / 4)
            bad = bad | (cross_on & ~(side & (dv.norm(dim=-1) >= cr_d)))
          if bool(fe_ids.any()):
            # A called-off ball (ADAPT_RALLY_FEINT): the next stance lies behind the run.
            d_fe = float(os.environ["ADAPT_RALLY_FEINT"].split(",")[4]) if len(os.environ["ADAPT_RALLY_FEINT"].split(",")) > 4 else 1.0
            vel_ = rob_.root_link_lin_vel_w[ids_, :2]
            bad = bad | (fe_ids & (((dv * vel_).sum(-1) > 0) | (dv.norm(dim=-1) < d_fe)))
            if os.environ.get("ADAPT_RALLY_STROKE_CHOOSER"):
              # Backhands the chooser may turn into run-around forehands (contact < 1 m to the left)
              # move their stance after this draw; not those.
              bad = bad | (fe_ids & (rows_[:, 6] > 0.5) & (rows_[:, 2] < 1.0))
          if not bool(bad.any()):
            break
          sub = ids_[bad]
          if os.environ.get("ADAPT_RALLY_SGS_REFEED", "0") == "1" and getattr(env, "_sgs", None) is not None \
              and getattr(env, "_clip_of", None) is not None:
            from mjlab.tasks.rally.reset import _sgs_pick
            f_sub = None
            if force is not None:
              f_sub = force[bad]
            pk = _sgs_pick(env, sub, env._clip_of, f_sub)
          else:
            pk = torch.randint(0, pool.shape[0], (len(sub),), device=self.device)
          ev2 = getattr(env, "_eval_ep", None)
          if ev2 is not None and bool(ev2[sub].any()):
            from mjlab.tasks.rally.reset import _uniform_stroke_pick
            pk = pk.clone(); e2 = ev2[sub]
            pk[e2] = _uniform_stroke_pick(env, int(e2.sum()))
          sw[sub] = pool[pk]
      # ADAPT_RALLY_RUNAROUND_Y: backhands near the middle played as run-around forehands.
      # ADAPT_RALLY_STROKE_CHOOSER: a learned choice instead (reset.chooser_rows).
      from mjlab.tasks.rally.reset import chooser_rows, runaround_rows
      ids_r = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
      if os.environ.get("ADAPT_RALLY_STROKE_CHOOSER"):
        ra = chooser_rows(env, self, ids_r, pool, sw[ids_r])
      else:
        ra = runaround_rows(pool, sw[ids_r])
      if ra is not None:
        sw[ids_r[ra[0]]] = ra[2]
        if getattr(env, "_sgs_cfg", None) is not None:
          env._sgs_cfg[ids_r[ra[0]]] = -1
    bf_s = os.environ.get("ADAPT_RALLY_BALL_FIRST")
    if bf_s and pool is not None and sw is not None and getattr(self._env, "_home_xy", None) is not None:
      # ADAPT_RALLY_BALL_FIRST = "x0,x1,y0,y1,z0,z1": the ball first - its contact point drawn
      # uniformly in this box (metres from home, z the height) - and the swing then picked from
      # it alone: the pool row whose contact is nearest (a stand-in for a stroke selector that
      # sees only the ball). The row's stroke and time are kept; its contact becomes the drawn
      # one and its stance moves with it, so the contact sits where the clip had it from the
      # stance. The distance to that row reaches cmd.ball_first_gap at the placement.
      # A seventh value is the share of the later balls fed this way (default all); those leave
      # success-guided sampling out, as the evaluation stream does.
      bf_v = [float(v) for v in bf_s.split(",")]
      x0, x1, y0, y1, z0, z1 = bf_v[:6]
      ids_b = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
      if len(bf_v) > 6:
        ids_b = ids_b[torch.rand(len(ids_b), device=self.device) < bf_v[6]]
      if getattr(self._env, "_sgs_cfg", None) is not None:
        self._env._sgs_cfg[ids_b] = -1
        self._env._sgs_speed_u[ids_b] = torch.rand(len(ids_b), device=self.device)
      lo_ = torch.tensor([x0, y0, z0], device=self.device)
      hi_ = torch.tensor([x1, y1, z1], device=self.device)
      p_ = lo_ + (hi_ - lo_) * torch.rand(len(ids_b), 3, device=self.device)
      d_ = torch.cdist(p_, pool[:, 1:4])
      j_ = d_.argmin(dim=1)
      row_ = pool[j_].clone()
      row_[:, 4:6] += p_[:, :2] - row_[:, 1:3]
      row_[:, 1:4] = p_
      sw[ids_b] = row_
      if getattr(self, "_bf_gap_next", None) is None:
        self._bf_gap_next = torch.zeros(self._env.num_envs, device=self.device)
      self._bf_gap_next[ids_b] = d_.gather(1, j_[:, None])[:, 0]
    if sw is not None:
      ids_f = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
      self._ball_switch[ids_f] = (sw[ids_f, 6] > 0.5) != prev_bh_all
      self._ball_refeed[ids_f] = True
    st_ = RallyState.get(self._env)
    bh_ = (self.stroke_backhand[env_ids] > 0.5).float().unsqueeze(1)
    row = torch.stack([torch.ones_like(st_.landed[env_ids], dtype=torch.float), (st_.hits[env_ids] > 0).float(),
                       st_.landed[env_ids].float(), st_.crossed[env_ids].float()], 1)
    keep_ = (~fe_ids).float().unsqueeze(1)
    self._pts[env_ids] += torch.cat([row * (1 - bh_), row * bh_], 1) * keep_
    if not bool(fe_ids.all()):
      self._frontier_record(ids_all_[~fe_ids], st_.landed[ids_all_[~fe_ids]])
    st_.reset(env_ids)
    self._in_refeed = True
    try:
      self._resample_command(env_ids)
    finally:
      self._in_refeed = False
    self._balls_done[env_ids] += 1

  def _switch_record(self, env_ids, landed: torch.Tensor) -> None:
    """Landing rate of the rally's later balls by whether their stroke switched (evaluation
    stream only), for the adaptive switch share."""
    if not os.environ.get("ADAPT_RALLY_SWITCH_SHARE"):
      return
    env = self._env
    ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
    ok = self._ball_refeed[ids]
    ev = getattr(env, "_eval_ep", None)
    if ev is not None:
      ok = ok & ev[ids]
    if getattr(env, "_switch_rate", None) is None:
      env._switch_rate = torch.full((2,), 0.5, device=self.device)
    swf = self._ball_switch[ids]
    for k, m in ((0, ok & ~swf), (1, ok & swf)):
      if bool(m.any()):
        env._switch_rate[k] = 0.99 * env._switch_rate[k] + 0.01 * landed[m].float().mean()
    self._ball_refeed[ids] = False

  def _frontier_record(self, env_ids: torch.Tensor, landed: torch.Tensor) -> None:
    """Score the balls of these envs that ended, for the frontier predictor."""
    fr = getattr(self._env, "_frontier", None)
    if fr is None or len(env_ids) == 0:
      return
    ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
    on = self._fr_on[ids]
    fr.record(self._fr_x[ids[on]], landed[on], self._fr_moved[ids[on]])
    self._fr_on[ids] = False

  def _frontier_feed(self, env_ids: torch.Tensor) -> None:
    """Move a share of the timed balls off their clip's contact point (frontier.py)."""
    if os.environ.get("ADAPT_RALLY_FRONTIER", "0") != "1" or not self.cfg.swing_timed:
      return
    sw = getattr(self._env, "_swing_reset", None)
    if sw is None or torch.isnan(sw[env_ids, 0]).any():
      return
    env = self._env
    if getattr(env, "_frontier", None) is None:
      from mjlab.tasks.rally.frontier import from_env
      env._frontier = from_env(self.device)
    if getattr(env, "_sgs_speed_u", None) is None:
      env._sgs_speed_u = torch.rand(env.num_envs, device=self.device)
    if getattr(env, "_sgs_bounce", None) is None:
      env._sgs_bounce = torch.zeros(env.num_envs, dtype=torch.bool, device=self.device)
    share = 0.0
    if self.cfg.bounce_timed:
      p0, p1, ramp = self.cfg.bounce_prob
      share = p0 + (p1 - p0) * (min(1.0, float(env.common_step_counter) / ramp) if ramp > 0 else 1.0)
    rows, su, bo, x, moved = env._frontier.pick(sw[env_ids], share)
    ev3 = getattr(env, "_eval_ep", None)
    if ev3 is not None:
      e3 = ev3[torch.as_tensor(env_ids, device=self.device, dtype=torch.long)]
      if bool(e3.any()):
        rows = torch.where(e3.unsqueeze(1), sw[env_ids], rows)
        moved = moved & ~e3
        x = env._frontier.features(rows, su, bo)
    sw[env_ids] = rows
    env._sgs_speed_u[env_ids] = su
    env._sgs_bounce[env_ids] = bo
    self._fr_x[env_ids], self._fr_moved[env_ids], self._fr_on[env_ids] = x, moved, True

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    if not getattr(self, "_in_refeed", False):
      coop_s = os.environ.get("ADAPT_RALLY_COOP")
      if coop_s:
        # Rally level (ADAPT_RALLY_COOP, _replay_feed), drawn per episode: uniform in lo-hi, lo moving to
        # lo_end over ramp env steps (1 = rally, 0 = match).
        cv = [float(x) for x in coop_s.split(",")]
        lo, hi = cv[0], cv[1]
        if len(cv) > 5 and cv[5] > 0:
          lo = lo + (cv[4] - lo) * min(1.0, float(self._env.common_step_counter) / cv[5])
        if getattr(self, "coop_level", None) is None:
          self.coop_level = torch.zeros(self._env.num_envs, device=self.device)
        self.coop_level[env_ids] = lo + (hi - lo) * torch.rand(len(env_ids), device=self.device)
        self.coop = self.coop_level > 0.0
      self._balls_done[env_ids] = 0
      self._refeed_pending[env_ids] = False
      self._pts[env_ids] = 0.0
      self._run_fast[env_ids] = 0.0
      self._run_fwd[env_ids] = 0.0
    self._bounced[env_ids] = False
    self._prev_vz[env_ids] = 0.0
    self._ball_spin[env_ids] = 0.0
    self._prev_ball_v[env_ids] = 0.0
    cfg = self.cfg
    self._frontier_feed(env_ids)
    if cfg.intercept_practice:
      self._env.scene.write_data_to_sim()
      self._env.sim.forward()
      racket_id = self.robot.site_names.index("racket_point")
      center = self.robot.data.site_pos_w[env_ids, racket_id] - self._env.scene.env_origins[env_ids]
      root = self.robot.data.root_link_pos_w[env_ids] - self._env.scene.env_origins[env_ids]
      t = self._uniform(env_ids, *cfg.intercept_time)
      dx = self._uniform(env_ids, *cfg.intercept_dx)
      dy = self._uniform(env_ids, *cfg.intercept_dy)
      speed = self._uniform(env_ids, *cfg.intercept_speed)
      launch = center.clone()
      launch[:, 0] += dx + speed * t * DRAG_RANGE_FACTOR
      launch[:, 1] += dy
      vel = torch.zeros_like(launch)
      vel[:, 0] = -speed
      # Rise and fall back to the racket height at the predicted meeting time.
      vel[:, 2] = 0.5 * GRAVITY * t
      self._intercept_stance[env_ids] = root
      self._intercept_stance[env_ids, 0] += dx
      self._intercept_stance[env_ids, 1] += dy
      self._intercept_stance[env_ids, 2] = 0.75
    elif cfg.difficulty[0] >= 0.0:
      launch, vel = self._continuum_feed(env_ids)
      self._is_practice[env_ids] = False
      hold = (self.robot.data.root_link_pos_w[env_ids]
              - self._env.scene.env_origins[env_ids])
      self._hold_stance[env_ids] = hold
      self._hold_stance[env_ids, 2] = 0.75
    elif cfg.racket_relative_practice:
      launch, vel = self._practice_feed(env_ids)
      easy = torch.ones(len(env_ids), dtype=torch.bool, device=self.device)
      if cfg.practice_fraction < 1.0:
        far_launch, far_vel = self._ordinary_feed(env_ids)
        easy = (torch.rand(len(env_ids), device=self.device)
                < cfg.practice_fraction)
        launch = torch.where(easy.unsqueeze(1), launch, far_launch)
        vel = torch.where(easy.unsqueeze(1), vel, far_vel)
      # Where to stand, for a ball that is already coming to the racket: here.
      #
      # The ordinary rule - stand ``stance_offset`` to the side of the
      # predicted contact point - assumes the ball's arrival point does not
      # depend on where the robot is. The practice feed breaks that by
      # construction: it aims at the racket. So the rule told the robot to
      # step 0.33 m away from a ball already on its strings, and it did. The
      # points it missed travelled 0.55 m at the median against 0.45 m for the
      # ones it hit - it moved more and hit less, which is the command's fault
      # and not the policy's.
      self._is_practice[env_ids] = easy
      root = (self.robot.data.root_link_pos_w[env_ids]
              - self._env.scene.env_origins[env_ids])
      self._practice_stance[env_ids] = root
      self._practice_stance[env_ids, 2] = 0.75
    elif cfg.contact_practice:
      launch = torch.stack(
        [self._uniform(env_ids, *cfg.contact_launch_x),
         self._uniform(env_ids, *cfg.contact_launch_y),
         self._uniform(env_ids, *cfg.contact_launch_z)],
        dim=1,
      )
      vel = torch.stack(
        [self._uniform(env_ids, *cfg.contact_vx),
         self._uniform(env_ids, *cfg.contact_vy),
         self._uniform(env_ids, *cfg.contact_vz)],
        dim=1,
      )
    else:
      launch, vel = self._ordinary_feed(env_ids)
    rp_s = os.environ.get("ADAPT_RALLY_REPLAY_BANK")
    if rp_s and getattr(self, "_in_refeed", False):
      launch, vel = self._replay_feed(env_ids, launch, vel, rp_s)

    origins = self._env.scene.env_origins[env_ids]
    quat = torch.zeros(len(env_ids), 4, device=self.device)
    quat[:, 0] = 1.0
    state = torch.cat(
      [launch + origins, quat, vel, torch.zeros(len(env_ids), 3, device=self.device)],
      dim=1,
    )
    self.ball.write_root_state_to_sim(state, env_ids=env_ids)

    self.target_land[env_ids] = torch.stack(
      [
        self._uniform(env_ids, *cfg.target_x),
        self._uniform(env_ids, *cfg.target_y),
        torch.zeros(len(env_ids), device=self.device),
      ],
      dim=1,
    )
    pace_s = os.environ.get("ADAPT_RALLY_PACE")
    if pace_s:
      # ADAPT_RALLY_PACE (mdp.rally_reward): the return's flight time to its landing asked for, per ball.
      lo, hi = (float(x) for x in pace_s.split(",")[:2])
      if getattr(self, "target_pace", None) is None:
        self.target_pace = torch.full((self._env.num_envs,), 0.5 * (lo + hi), device=self.device)
      self.target_pace[env_ids] = self._uniform(env_ids, lo, hi)

  def _replay_feed(self, env_ids, launch, vel, spec: str):
    """ADAPT_RALLY_REPLAY_BANK = "bank.npz[,share]": the rally's later balls are the robot's own
    returns (tools/record_shot_bank.py; those that landed in), mirrored through the court's
    centre as an opponent's shots, on this share of them (default all). Nothing about the ball
    is planned, so the swing is chosen from its path alone: for each hitting height, where the
    predictor says it is met; of those, the one nearest a swing in the pool that the robot can
    reach in time, and that swing's stroke, stance and timing are the command's. The distance
    to that swing goes to cmd.ball_first_gap, as for ADAPT_RALLY_BALL_FIRST."""
    import numpy as np
    parts = spec.split(",")
    pool = getattr(self._env, "_swing_pool", None)
    home = getattr(self._env, "_home_xy", None)
    sw = getattr(self._env, "_swing_reset", None)
    if pool is None or home is None or sw is None:
      return launch, vel
    if getattr(self, "_replay_bank", None) is None:
      d = np.load(parts[0])
      keep = np.asarray(d["landed"], bool)
      flip = torch.tensor([-1.0, -1.0, 1.0], device=self.device)
      self._replay_bank = (torch.tensor(d["pos"][keep], dtype=torch.float32, device=self.device) * flip,
                           torch.tensor(d["vel"][keep], dtype=torch.float32, device=self.device) * flip)
      if os.environ.get("ADAPT_RALLY_COOP"):
        self._replay_slow = self._replay_slowed(*self._replay_bank)
    ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
    on = torch.rand(len(ids), device=self.device) < (float(parts[1]) if len(parts) > 1 else 1.0)
    if not bool(on.any()):
      return launch, vel
    sel = ids[on]; m = len(sel); cfg = self.cfg
    if getattr(self._env, "_sgs_cfg", None) is not None:
      self._env._sgs_cfg[sel] = -1
    bp, bv = self._replay_bank
    root = self.robot.data.root_link_pos_w[sel, :2] - self._env.scene.env_origins[sel, :2]
    wd_s = os.environ.get("ADAPT_RALLY_REPLAY_WIDTH")
    if wd_s:
      # "w0,w1,env_steps": only shots that cross the robot's line within w of where it stands,
      # w growing from w0 to w1 over training - a cooperative opponent turning into a real one.
      # A fourth value keeps only those at least that far out (the frontier). Of 16 drawn, the
      # first inside, else the nearest to the band.
      if getattr(self, "_replay_ycross", None) is None:
        self._replay_ycross = self._replay_line_y(bp, bv)
      wv = [float(x) for x in wd_s.split(",")]
      w0, w1, ramp = wv[:3]; wmin = wv[3] if len(wv) > 3 else 0.0
      f = min(1.0, float(self._env.common_step_counter) / ramp) if ramp > 0 else 1.0
      wd = w0 + (w1 - w0) * f
      cand = torch.randint(0, bp.shape[0], (m, 16), device=self.device)
      off = (self._replay_ycross[cand] - root[:, 1:2]).abs()
      out = (wmin - off).clamp(min=0.0) + (off - wd).clamp(min=0.0)
      inside = out <= 0.0
      pick = torch.where(inside.any(1), inside.float().argmax(1), out.argmin(1))
      k_ = cand[torch.arange(m, device=self.device), pick]
    else:
      k_ = torch.randint(0, bp.shape[0], (m,), device=self.device)
    lp, lv = bp[k_], bv[k_]
    hs = torch.linspace(0.6, 1.4, 9, device=self.device)
    nh = len(hs)
    coop_s = os.environ.get("ADAPT_RALLY_COOP")
    coop = getattr(self, "coop", None)
    ne = 1
    if coop_s and coop is not None and bool(coop[sel].any()):
      # Rally mode: the bank shot and its slower, higher variants (same bounce point), all predicted at once.
      lv_all = self._replay_slow[k_]  # (m, E, 3); [:, 0] is the shot as played
      ne = lv_all.shape[1]
    else:
      lv_all = lv.unsqueeze(1)
    nc = ne * nh
    # All heights in one call: one per height made training 2.4x slower (36 s/it against 15).
    c, t = _predict_contact_numeric(lp.repeat_interleave(nc, 0), lv_all.repeat_interleave(nh, 1).reshape(-1, 3),
                                    hs.repeat(m * ne),
                                    torch.zeros(m * nc, dtype=torch.bool, device=self.device),
                                    home[sel, 0].repeat_interleave(nc), k=cfg.bounce_drag_k, e=cfg.restitution,
                                    keep=cfg.bounce_horizontal_keep, horizon=3.0, apex_margin=cfg.contact_apex_margin)
    C = c.reshape(m, nc, 3); T = t.reshape(m, nc)
    rel = C.clone(); rel[..., :2] -= home[sel].unsqueeze(1)
    gap, j = torch.cdist(rel.reshape(-1, 3), pool[:, 1:4]).reshape(m, nc, -1).min(-1)
    row = pool[j]
    stance = home[sel].unsqueeze(1) + rel[..., :2] - row[..., 1:3] + row[..., 4:6]
    spd_s = os.environ.get("ADAPT_RALLY_COURT_FEED_SPEED", "2.0,0.4")
    v_, t_ = (float(x) for x in spd_s.split(",")) if "," in spd_s else (float(spd_s), 0.4)
    dist = (stance - root.unsqueeze(1)).norm(dim=-1)
    ok = (T < 2.99) & (T >= dist / max(v_, 0.1) + t_) & (C[..., 2] > 0.3)
    ar = torch.arange(m, device=self.device)
    if ne > 1:
      # ADAPT_RALLY_COOP = "lo,hi,v,t0[,lo_end,ramp]": at rally level L (per episode, 0-1) the shot is
      # slowed (fewest steps) until a height is met with L times the time the robot needs at v m/s plus
      # t0 s - L 1 the rally, L 0 the shot as played (match), between in between; where none is, the
      # slowest still met within 2.6 s (slower ones came out at the 3 s the contact is predicted over,
      # and v49a met 12% of them).
      cv = [float(x) for x in coop_s.split(",")]
      vc, tc = cv[2], cv[3]
      lvl = self.coop_level[sel].unsqueeze(1)
      valid = ((T < 2.6) & (C[..., 2] > 0.3)).reshape(m, ne, nh).any(-1)
      okc = (T < 2.6) & (T >= lvl * (dist / vc + tc)) & (C[..., 2] > 0.3)
      any_e = okc.reshape(m, ne, nh).any(-1)
      last_valid = (valid.float() * torch.arange(1, ne + 1, device=self.device)).argmax(1)
      e_c = torch.where(any_e.any(1), any_e.float().argmax(1), last_valid)
      e_ = torch.where(coop[sel], e_c, torch.zeros_like(e_c))
      in_e = (torch.arange(nc, device=self.device) // nh).unsqueeze(0) == e_.unsqueeze(1)
      ok = torch.where((e_ > 0).unsqueeze(1), okc, ok) & in_e  # not slowed: the height chosen as in a match
      gap = gap + 100.0 * (~in_e).float()
      lv = lv_all[ar, e_]
      if getattr(self, "replay_slow", None) is None:
        self.replay_slow = torch.zeros(self._env.num_envs, device=self.device)
      self.replay_slow[sel] = e_.float()
    elif getattr(self, "replay_slow", None) is not None:
      self.replay_slow[sel] = 0.0
    b = (gap + 10.0 * (~ok).float()).argmin(1)
    r = row[ar, b].clone(); p_ = rel[ar, b]; c_ = C[ar, b]
    r[:, 4:6] += p_[:, :2] - r[:, 1:3]
    r[:, 1:4] = p_
    r[:, 0] = T[ar, b]
    sw[sel] = r
    self.stroke_backhand[sel] = r[:, 6]
    self.hit_height_env[sel] = c_[:, 2]
    self.hit_plane_x[sel] = c_[:, 0]
    self._swing_stance[sel] = home[sel] + r[:, 4:6]
    self._swing_stance_on[sel] = True
    self.swing_t_arrive[sel] = T[ar, b]
    self.ball_bounce_feed[sel] = True
    if getattr(self, "ball_first_gap", None) is None:
      self.ball_first_gap = torch.full((self._env.num_envs,), float("nan"), device=self.device)
    self.ball_first_gap[sel] = gap[ar, b] + 10.0 * (~ok[ar, b]).float()
    # For probes: how far the ball is met to the side of the robot, how far it has to go, how long it has.
    if getattr(self, "replay_lat", None) is None:
      self.replay_lat = torch.full((self._env.num_envs,), float("nan"), device=self.device)
      self.replay_move = torch.full_like(self.replay_lat, float("nan"))
      self.replay_t = torch.full_like(self.replay_lat, float("nan"))
    self.replay_lat[sel] = (c_[:, 1] - root[:, 1]).abs()
    self.replay_move[sel] = (self._swing_stance[sel] - root).norm(dim=-1)
    self.replay_t[sel] = T[ar, b]
    launch = launch.clone(); vel = vel.clone()
    launch[on] = lp; vel[on] = lv
    return launch, vel

  def _replay_slowed(self, bp, bv, extras=(0.15, 0.3, 0.45, 0.6), t_max: float = 1.8):
    """(N, 1 + len(extras), 3) launch velocities: each bank shot as played, then flown to the same
    bounce point that much longer (a higher, slower arc; at most t_max s to the bounce, so the
    apex stays under the 6 m the point is dead at)."""
    cfg = self.cfg; dt = 0.005
    p, v = bp.clone(), bv.clone()
    land = torch.full_like(p, float("nan")); tb = torch.full((p.shape[0],), float("nan"), device=self.device)
    g = torch.tensor([0.0, 0.0, -GRAVITY], device=self.device)
    for i in range(int(3.0 / dt)):
      v = v + dt * (g - cfg.bounce_drag_k * v.norm(dim=-1, keepdim=True) * v)
      p = p + dt * v
      hit = (p[:, 2] < BALL_RADIUS) & torch.isnan(tb)
      land[hit] = p[hit]; tb[hit] = (i + 1) * dt
    ok = ~torch.isnan(tb)
    land = torch.where(ok.unsqueeze(-1), land, bp); tb = torch.nan_to_num(tb, nan=1.0)
    land[:, 2] = BALL_RADIUS
    out = [bv]
    for x in extras:
      t = (tb + x).clamp(max=t_max)
      vs = _launch_velocity_with_drag(bp, land, t, cfg.bounce_drag_k)
      out.append(torch.where((ok & (tb + x <= t_max + 1e-6)).unsqueeze(-1), vs, out[-1]))
    return torch.stack(out, 1)

  def _replay_line_y(self, bp, bv):
    """Where each bank shot crosses the robot's line (x where the robot met the original, the
    bank's starting x mirrored): its path flown with drag and one bounce, as the bounced feed."""
    cfg = self.cfg; dt = 0.005
    x_line = -float(bp[:, 0].mean())
    p, v = bp.clone(), bv.clone()
    y = torch.full((p.shape[0],), float("nan"), device=self.device)
    bounced = torch.zeros(p.shape[0], dtype=torch.bool, device=self.device)
    g = torch.tensor([0.0, 0.0, -GRAVITY], device=self.device)
    for _ in range(int(3.0 / dt)):
      v = v + dt * (g - cfg.bounce_drag_k * v.norm(dim=-1, keepdim=True) * v)
      p = p + dt * v
      hit = (p[:, 2] < 0.033) & (v[:, 2] < 0) & ~bounced
      v[hit, 2] = -cfg.restitution * v[hit, 2]; v[hit, :2] *= cfg.bounce_horizontal_keep
      bounced |= hit
      cross = (p[:, 0] <= x_line) & torch.isnan(y)
      y[cross] = p[cross, 1]
    return torch.nan_to_num(y, nan=99.0)

  def _ramp_racket_mass(self) -> None:
    """ADAPT_RALLY_RACKET_MASS_RAMP = "frac0,env_steps": the racket's mass (ADAPT_RALLY_RACKET_MASS)
    and its inertia start at frac0 of their value and reach it over env_steps, for every env at
    once. A backhand learnt with a massless racket, given the full 0.3 kg at once (v32b from
    bhexp_a_turn 1000), slowed its swing at the contact 1.08 -> 0.80 m/s and swung at fewer balls
    (49% -> 41%) in 150 iterations: its wrist flick no longer moved the racket. The derived
    constants (constraint inverse weights) are not recomputed - mjwarp's set_const would use the
    running data as its workspace; the mass matrix reads body_mass and body_inertia each step."""
    spec = os.environ.get("ADAPT_RALLY_RACKET_MASS_RAMP")
    if not spec:
      return
    env = self._env
    step = int(env.common_step_counter)
    if getattr(self, "_mass_ramp_last", None) is not None and step - self._mass_ramp_last < 500:
      return
    f0, n_ = (float(v) for v in spec.split(","))
    frac = f0 + (1.0 - f0) * min(1.0, step / max(n_, 1.0))
    if getattr(self, "_mass_ramp_bid", None) is None:
      import mujoco as _mj
      m = env.sim.mj_model
      self._mass_ramp_bid = next(i for i in range(m.nbody) if (_mj.mj_id2name(m, _mj.mjtObj.mjOBJ_BODY, i) or "").endswith("racket_mass"))
      self._mass_ramp_m = env.sim.get_default_field("body_mass")[..., self._mass_ramp_bid].clone()
      self._mass_ramp_i = env.sim.get_default_field("body_inertia")[..., self._mass_ramp_bid, :].clone()
    b = self._mass_ramp_bid
    env.sim.model.body_mass[..., b] = self._mass_ramp_m * frac
    env.sim.model.body_inertia[..., b, :] = self._mass_ramp_i * frac
    self._mass_ramp_last = step
    self._mass_ramp_frac = frac

  def _feint_step(self, spec: str) -> None:
    """ADAPT_RALLY_FEINT = "share,t_lo,t_hi,v_min[,d_min]": on this share of training episodes one
    ball (any but the last) is called off while the robot runs to it - t ~ U(t_lo, t_hi) s before it
    is due, once the pelvis moves at v_min m/s or more - and the next ball is fed at once with its
    stance behind the run (against the pelvis velocity, d_min m or more away), so the robot stops
    and runs back without a stroke between. Nothing is paid or charged for the called-off ball;
    it is left out of the point counts and success-guided sampling. The falls come on the rally's
    later balls (5 / 57 / 39 per 1000 points for balls 1 / 2 / 3, fh 26998 + bh far7c), when
    the robot turns from one ball to the next."""
    env = self._env
    v = [float(x) for x in spec.split(",")]
    share, t_lo, t_hi, v_min = v[:4]
    n = env.num_envs
    if getattr(self, "_feint_arm", None) is None:
      self._feint_arm = torch.zeros(n, dtype=torch.bool, device=self.device)
      self._feint_t = torch.zeros(n, device=self.device)
      self._feint_now = torch.zeros(n, dtype=torch.bool, device=self.device)
      self._feint_count = 0
    new = env.episode_length_buf <= 1
    if bool(new.any()):
      ids = torch.nonzero(new).flatten()
      arm = torch.rand(len(ids), device=self.device) < share
      ev = getattr(env, "_eval_ep", None)
      if ev is not None:
        arm = arm & ~ev[ids]
      self._feint_arm[ids] = arm
      self._feint_t[ids] = t_lo + (t_hi - t_lo) * torch.rand(len(ids), device=self.device)
    from mjlab.tasks.rally.mdp import RallyState
    st = RallyState.get(env)
    ph = self.swing_phase_due
    spd = self.robot.data.root_link_lin_vel_w[:, :2].norm(dim=-1)
    n_balls = int(getattr(self.cfg, "rally_balls", 1))
    live = self._feint_arm & (self._balls_done < n_balls - 1) & (st.hits == 0) & ~self._refeed_pending
    fire = live & (ph >= -self._feint_t) & (spd >= v_min)
    # Too close to the stroke to call it off as a run: this ball is played, the next may still be.
    self._feint_arm &= ~(live & (ph > -0.3) & ~fire)
    if not bool(fire.any()):
      return
    ids = torch.nonzero(fire).flatten()
    self._feint_arm[ids] = False
    if getattr(env, "_sgs_cfg", None) is not None:
      env._sgs_cfg[ids] = -1
    self._feint_now[ids] = True
    try:
      self._refeed(ids)
    finally:
      self._feint_now[ids] = False
    self._feint_count += len(ids)
    if os.environ.get("ADAPT_RALLY_FEINT_DEBUG") == "1":
      vel_ = self.robot.data.root_link_lin_vel_w[ids, :2]
      root_ = self.robot.data.root_link_pos_w[ids, :2] - env.scene.env_origins[ids, :2]
      home = getattr(env, "_home_xy", None)
      sw = getattr(env, "_swing_reset", None)
      if home is not None and sw is not None:
        dv = home[ids] + sw[ids, 4:6] - root_
        cos = (dv * vel_).sum(-1) / (dv.norm(dim=-1) * vel_.norm(dim=-1)).clamp(min=1e-6)
        print(f"[feint] n={len(ids)} total={self._feint_count} speed p50 {float(vel_.norm(dim=-1).median()):.2f} "
              f"next stance dist p50 {float(dv.norm(dim=-1).median()):.2f} cos(vel, to stance) p50 {float(cos.median()):+.2f} "
              f"behind {float((cos < 0).float().mean()):.2f}", flush=True)

  def _update_command(self) -> None:
    self._ramp_racket_mass()
    pend = getattr(self, "_refeed_pending", None)
    if pend is not None and bool(pend.any()):
      ids = torch.nonzero(pend).flatten()
      pend[ids] = False
      self._refeed(ids)
    fe_s = os.environ.get("ADAPT_RALLY_FEINT")
    if fe_s:
      self._feint_step(fe_s)
    v = self.robot.data.root_link_lin_vel_w[:, :2]
    q = self.robot.data.root_link_quat_w
    h = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    off = torch.remainder(torch.atan2(v[:, 1], v[:, 0]) - h + torch.pi, 2 * torch.pi) - torch.pi
    fast = (v.norm(dim=-1) > 1.5).float()
    self._run_fast += fast
    self._run_fwd += fast * (off.abs() < 0.5236).float()
    self._update_command_inner()

  def _update_command_inner(self) -> None:
    """Where the robot should stand: at the ball's contact point, not the baseline.

    The first version put the stance on the baseline and moved only its y. That
    is a place the ball reaches at ankle height, because it bounces four to
    eight metres short and peaks two or three metres later - so a policy that
    followed the stance perfectly was standing where the ball could not be hit,
    and it did: ten thousand iterations brought the stance error to 0.96 m and
    the racket no closer than 6.5 m, because position paid and reach never did.

    So predict the ball forward - gravity, one bounce, and the restitution the
    contact solver was tuned to - and stand where it next comes through hitting
    height, a metre to one side. Which side depends on which side the robot is
    already on, and that is the whole of the forehand/backhand decision.
    """
    cfg = self.cfg
    if cfg.intercept_practice:
      self.target_stance[:] = self._intercept_stance
      return
    origins = self._env.scene.env_origins
    ball_p = self.ball.data.root_link_pos_w - origins
    ball_v = self.ball.data.root_link_lin_vel_w
    root_p = self.robot.data.root_link_pos_w - origins

    # Remember whether this ball has bounced; the two cases predict differently.
    new_bounce = ~self._bounced & (self._prev_vz < 0) & (ball_v[:, 2] > 0) & (ball_p[:, 2] < 0.25)
    self._bounced |= new_bounce
    if cfg.bounce_timed or cfg.numeric_predictor:
      # The spin the bounce gave, from the horizontal speed it took away (solid sphere).
      vh0 = self._prev_ball_v[:, :2].norm(dim=-1); vh1 = ball_v[:, :2].norm(dim=-1)
      axis = torch.stack([-ball_v[:, 1], ball_v[:, 0], torch.zeros_like(vh1)], 1)
      axis = axis / axis.norm(dim=1, keepdim=True).clamp(min=1e-6)
      w = axis * ((vh0 - vh1).clamp(min=0.0) / (0.4 * BALL_RADIUS)).unsqueeze(1)
      self._ball_spin = torch.where(new_bounce.unsqueeze(1), w, self._ball_spin)
      self._prev_ball_v = ball_v.clone()
    self._prev_vz = ball_v[:, 2].clone()
    if cfg.bounce_timed or cfg.numeric_predictor:
      # Volley or bounce is decided against where the robot will hit from - for a timed ball
      # the swing's own stance, which it may still be a metre from early on (judged against
      # where it stood, 10% of a direct feed's predictions were a bounce, a second late).
      ref_x = torch.where(self._swing_stance_on, self._swing_stance[:, 0], root_p[:, 0])
      if getattr(self, "_predictor", None) is None:
        self._predictor = _GraphedPredictor(
          k=cfg.bounce_drag_k, e=cfg.restitution, keep=cfg.bounce_horizontal_keep,
          apex_margin=cfg.contact_apex_margin)
      contact, contact_t, contact_v = self._predictor(
        ball_p, ball_v, self.hit_height_env, self._bounced, ref_x, self._ball_spin,
        self.hit_plane_x if cfg.contact_plane else torch.full_like(ref_x, float("nan")))
      self.predicted_contact_vel = contact_v
    else:
      contact, contact_t = _predict_contact(
        ball_p, ball_v, self.hit_height_env, cfg.restitution, self._bounced, root_p[:, 0],
        drag_k=cfg.drag_k,
      )
    if os.environ.get("ADAPT_RALLY_NAN_DEBUG") == "1":
      bad_ = ~torch.isfinite(contact).all(1)
      if getattr(self, "predicted_contact_vel", None) is not None:
        bad_ |= ~torch.isfinite(self.predicted_contact_vel).all(1)
      if bool(bad_.any()):
        i_ = torch.nonzero(bad_).flatten()[:4]
        print("[NAN_DEBUG] env", i_.tolist(), "ball_p", ball_p[i_].tolist(), "ball_v", ball_v[i_].tolist(),
              "bounced", self._bounced[i_].tolist(), "spin", getattr(self, "_ball_spin", ball_v)[i_].tolist(),
              "ref_x", ref_x[i_].tolist() if cfg.bounce_timed or cfg.numeric_predictor else None,
              "hit_h", self.hit_height_env[i_].tolist(), "plane", self.hit_plane_x[i_].tolist() if cfg.contact_plane else None,
              "contact", contact[i_].tolist(), "balls_done", self._balls_done[i_].tolist(),
              "ep_len", self._env.episode_length_buf[i_].tolist(),
              "feint_arm", getattr(self, "_feint_arm", self._bounced)[i_].tolist(), flush=True)
        # Keep training: a non-finite prediction falls back to the ball where it is now.
        contact = torch.where(bad_.unsqueeze(1), ball_p, contact)
        contact_t = torch.where(bad_ | ~torch.isfinite(contact_t), torch.full_like(contact_t, 1.6), contact_t)
        if getattr(self, "predicted_contact_vel", None) is not None:
          self.predicted_contact_vel = torch.where(bad_.unsqueeze(1), ball_v, self.predicted_contact_vel)
    self.predicted_contact = contact
    # Only chase a ball that is coming; while it is still going away, hold
    # station in the middle of the baseline.
    incoming = ball_v[:, 0] < -0.1
    home_x = torch.full_like(contact[:, 0], cfg.stance_x)
    home_y = torch.zeros_like(contact[:, 1])
    tx = torch.where(incoming, contact[:, 0], home_x)
    ty = torch.where(incoming, contact[:, 1], home_y)

    side = torch.where(root_p[:, 1] < ty, -cfg.stance_offset, cfg.stance_offset)
    if cfg.forehand_only:
      # Stand where a forehand stands relative to the contact: the judged swings meet the
      # ball 0.68 m ahead of the pelvis and 0.52 m to its right (forehand_point). The
      # ordinary rule puts the pelvis level with the contact (x = tx), which for a forehand
      # is 0.68 m too far forward - its stance term then paid 0.25 for standing correctly.
      side = torch.full_like(side, -cfg.forehand_point[1])
      tx = tx - cfg.forehand_point[0]
    self.target_stance[:, 0] = tx.clamp(cfg.stance_x, cfg.stance_x + cfg.max_advance)
    self.target_stance[:, 1] = (ty + side).clamp(
      -DOUBLES_HALF_WIDTH, DOUBLES_HALF_WIDTH
    )
    self.target_stance[:, 2] = 0.75
    # A practice ball is aimed at the racket, so the place to be is the place
    # it already is. Only those points are overridden; the real balls in the
    # same batch keep the ordinary rule, which is the whole point of mixing.
    if cfg.racket_relative_practice:
      self.target_stance = torch.where(
        self._is_practice.unsqueeze(1), self._practice_stance, self.target_stance
      )
    if cfg.difficulty[0] >= 0.0:
      # The stance has to interpolate with the feed. At u=0 the ball is put on
      # the racket, so the place to be is where it already is; at u=1 the ball
      # goes where it goes and the robot has to meet it. Blending the two is
      # what keeps "should I move" meaningful at every difficulty instead of
      # flipping between two answers.
      w = self._u.unsqueeze(1)
      self.target_stance = self._hold_stance * (1.0 - w) + self.target_stance * w
    if cfg.swing_timed:
      # Last, so neither the practice override nor the difficulty blend (which pulls the
      # target back to where the robot stands when the ball is easy) undoes it: the place to
      # be is where this swing's player was when they hit it.
      on = self._swing_stance_on
      self.target_stance[on, :2] = self._swing_stance[on]
      gap_s = os.environ.get("ADAPT_RALLY_GAP_STANCE")
      home = getattr(self._env, "_home_xy", None)
      if gap_s and home is not None:
        # ADAPT_RALLY_GAP_STANCE = "delay_s": from this long after the ball is struck until the
        # next one is fed (the opponent's stroke), the place to be is home - where the episode
        # started, around which the court feed places the rally's balls. Before, the target stayed
        # on the stance just played, the robot was never told where home was, and it stayed put.
        from mjlab.tasks.rally.mdp import RallyState
        struck = RallyState.get(self._env).hits > 0
        if getattr(self, "_gap_n", None) is None:
          self._gap_n = torch.zeros(self._env.num_envs, dtype=torch.long, device=self.device)
        self._gap_n = torch.where(struck, self._gap_n + 1, torch.zeros_like(self._gap_n))
        gap = struck & (self._gap_n.float() * self._env.step_dt >= float(gap_s))
        self.target_stance[gap, :2] = home[gap]
    # How long the robot has. Held at the cap while the ball is going away, so
    # that "no ball to meet" and "meet it right now" do not look alike.
    self.time_to_contact = torch.where(
      incoming, contact_t, torch.full_like(contact_t, cfg.max_time_to_contact)
    ).clamp(0.0, cfg.max_time_to_contact)
    if cfg.phase_from_prediction:
      # Minus the predicted time to contact until the contact comes - the first touch, or the
      # predicted moment arriving - and the time since it after that.
      from mjlab.tasks.rally.mdp import RallyState
      st = RallyState.get(self._env)
      tau = self._env.episode_length_buf.float() * self._env.step_dt
      # Within a step of the predicted moment, fix it there: waiting for the prediction to
      # reach zero missed it whenever a step jumped past it (a missed ball's next "contact" is
      # after its bounce, 0.9 s on), and the clock fell a second behind on 14% of steps.
      hit = st.hits > 0
      arrived = torch.isnan(self._phase_zero_t) & (
        hit | (incoming & (self.time_to_contact <= self._env.step_dt)))
      self._phase_zero_t = torch.where(
        arrived, torch.where(hit, tau, tau + self.time_to_contact), self._phase_zero_t)
      ph = torch.where(torch.isnan(self._phase_zero_t), -self.time_to_contact, tau - self._phase_zero_t)
      self._pred_phase = torch.where(torch.isnan(self.swing_t_arrive), torch.full_like(ph, float("nan")), ph)

  def _update_metrics(self) -> None:
    origins = self._env.scene.env_origins
    root_p = self.robot.data.root_link_pos_w - origins
    self.metrics["stance_error"] = (
      root_p[:, :2] - self.target_stance[:, :2]
    ).norm(dim=-1)
