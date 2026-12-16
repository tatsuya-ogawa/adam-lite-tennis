"""Observations, rewards and terminations for the return task.

Everything the policy sees is in the robot's heading frame, so that the same
ball arriving from the same relative direction looks the same wherever on the
court it happens and whichever way the robot is facing. Fifteen numbers: where
the ball is and where it is going, where the robot should be standing, where its
racket is, and where the return has to land.

The reward multiplies rather than adds. Before contact it is "racket near the
ball" times "body in the right place", so a policy cannot earn by flailing at
the ball out of position, nor by standing correctly and ignoring it - either
factor at zero pays nothing. After contact the ball's predicted landing point is
rewarded immediately rather than two seconds later when it actually lands, which
is the difference between a credit assignment the policy can follow and one it
cannot.

Contact comes from a contact sensor. It was geometric - racket centre within
20 cm and the ball's x-velocity reversed - on the argument that a sensor would
miss a fast ball on a thin face. The argument was never measured and was wrong
by two orders of magnitude: the geometry found 4 contacts where the physics
produced 352, because at a 20 ms control step the ball is inside the strikeable
5.4 cm for 1.3 steps and because a returning player sends the ball sideways and
upward far more often than straight back.
"""

from __future__ import annotations
from mjlab.tennis_paths import DATA

import os

import torch

from mjlab.tasks.rally.commands import DRAG_RANGE_FACTOR, RallyCommand, _predict_contact
from mjlab.tasks.rally.scene import DOUBLES_HALF_WIDTH, HALF_LENGTH, SINGLES_HALF_WIDTH
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat


LAST_TERMS: dict[str, torch.Tensor] = {}


def _heading_frame(env):
  robot = env.scene["robot"]
  origins = env.scene.env_origins
  root_p = robot.data.root_link_pos_w - origins
  return root_p, yaw_quat(robot.data.root_link_quat_w)


def _to_heading(vec_w: torch.Tensor, heading_q: torch.Tensor) -> torch.Tensor:
  return quat_apply_inverse(heading_q, vec_w)


def racket_pos(env) -> torch.Tensor:
  """The racket face centre, in world coordinates relative to the env origin."""
  robot = env.scene["robot"]
  idx = robot.site_names.index("racket_point")
  return robot.data.site_pos_w[:, idx] - env.scene.env_origins


def ball_state(env) -> tuple[torch.Tensor, torch.Tensor]:
  ball = env.scene["ball"]
  return (
    ball.data.root_link_pos_w - env.scene.env_origins,
    ball.data.root_link_lin_vel_w,
  )


# --- observations -----------------------------------------------------------


def rally_obs(env, command_name: str = "rally") -> torch.Tensor:
  """Sixteen numbers: fifteen in the robot's heading frame, and how long it has.

  The time was the missing one. Ball velocity carries it implicitly, but the
  policy has to integrate an arc and a bounce out of it to find when the ball
  arrives, and it did not: it reaches the right place early as often as late.""" 
  cmd = env.command_manager.get_term(command_name)
  assert isinstance(cmd, RallyCommand)
  root_p, q = _heading_frame(env)
  ball_p, ball_v = ball_state(env)
  return torch.cat(
    [
      _to_heading(ball_p - root_p, q),
      _to_heading(ball_v, q),
      _to_heading(cmd.target_stance - root_p, q),
      _to_heading(racket_pos(env) - root_p, q),
      _to_heading(cmd.target_land - root_p, q),
      cmd.time_to_contact.unsqueeze(-1),
    ],
    dim=-1,
  )


def rally_stroke_obs(env, command_name: str = "rally") -> torch.Tensor:
  """The stroke the ball in flight calls for: 0 forehand, 1 backhand."""
  return env.command_manager.get_term(command_name).stroke_backhand.unsqueeze(-1)


def rally_contact_obs(env, command_name: str = "rally") -> torch.Tensor:
  """Six numbers: where the ball will be met, from the racket, and how it will be moving then,
  both in the robot's heading frame - from the contact predictor the reward uses. The ball's
  state alone does not say it plainly: a policy trained on direct balls swung 0.24 s early at
  bounced ones and put the racket 0.28 m inside them, keyed, it seems, to how far off the ball
  was rather than to when and where it would arrive. Zero while no ball is coming."""
  cmd = env.command_manager.get_term(command_name)
  root_p, q = _heading_frame(env)
  rel = _to_heading(cmd.predicted_contact - racket_pos(env), q)
  vel = _to_heading(cmd.predicted_contact_vel, q)
  coming = (cmd.time_to_contact < cmd.cfg.max_time_to_contact).float().unsqueeze(-1)
  return torch.cat([rel, vel], dim=-1) * coming


# --- the state a rally needs to remember ------------------------------------


# Ball against racket, measured in scene.py's calibration: 0.86 to 0.90 at every closing speed
# from 5 to 30 m/s.
BALL_RACKET_RESTITUTION = 0.88


class RallyState:
  """Per-env bookkeeping that both rewards and terminations read.

  Kept on the env rather than in either manager because both need it and
  neither owns it; it is updated once per step, by whichever asks first.
  """

  KEY = "_rally_state"

  def __init__(self, env):
    n, dev = env.num_envs, env.device
    self.hits = torch.zeros(n, dtype=torch.long, device=dev)
    self.prev_vx = torch.zeros(n, device=dev)
    self.touching = torch.zeros(n, dtype=torch.bool, device=dev)
    self.bounces_own = torch.zeros(n, dtype=torch.long, device=dev)
    self.faulted = torch.zeros(n, dtype=torch.bool, device=dev)
    self.landed = torch.zeros(n, dtype=torch.bool, device=dev)
    self.land_point = torch.zeros(n, 3, device=dev)
    self.prev_vz = torch.zeros(n, device=dev)
    # The racket's velocity, by finite difference, and its speed toward the net (+x) at the
    # moment of the first contact - what separates a stroke from a racket held in the way.
    self.racket_prev = torch.full((n, 3), float("nan"), device=dev)
    self.racket_vel = torch.zeros(n, 3, device=dev)
    self.new_hit = torch.zeros(n, dtype=torch.bool, device=dev)
    self.hit_racket_vx = torch.zeros(n, device=dev)
    # The ball left the racket going toward the net (faster than 1 m/s) at some point.
    self.went_forward = torch.zeros(n, dtype=torch.bool, device=dev)
    # The first contact of the point was on the stroke's side (see rally_reward, bh_side_min).
    self.side_ok = torch.ones(n, dtype=torch.bool, device=dev)
    # ADAPT_RALLY_STANCE_AT_HIT: the stance factor at the first contact, held for the rest of the point.
    self.stance_hit = torch.ones(n, device=dev)
    # ADAPT_RALLY_READY: steps since the first contact (-1 before it), the upper body's distance
    # to the players' ready poses at the measuring step (NaN until then), and whether it was paid.
    self.rdy_n = torch.full((n,), -1, dtype=torch.long, device=dev)
    self.rdy_d = torch.full((n,), float("nan"), device=dev)
    self.rdy_paid = torch.zeros(n, dtype=torch.bool, device=dev)
    # ADAPT_RALLY_HOME: the pelvis's distance to the episode's spawn spot at its measuring step.
    self.home_d = torch.full((n,), float("nan"), device=dev)
    self.home_hit = torch.full((n,), float("nan"), device=dev)  # the same at the first contact
    self.home_paid = torch.zeros(n, dtype=torch.bool, device=dev)
    # For the stroke metrics (Metrics/rally/out_hit_*): at the first contact, the ball's side of the
    # pelvis (left +, pelvis heading frame); the ball's speed toward the net when the contact ends;
    # whether the ball has crossed the net since.
    self.hit_left = torch.zeros(n, device=dev)
    self.hit_out_vx = torch.zeros(n, device=dev)
    self.crossed = torch.zeros(n, dtype=torch.bool, device=dev)
    # Form over the stroke (see rally_reward's form gate): summed excess and step count.
    self.form_sum = torch.zeros(n, device=dev)
    self.form_n = torch.zeros(n, device=dev)
    self.form_speed = torch.zeros(n, device=dev)
    self.style_sum = torch.zeros(n, device=dev)
    self.style_n = torch.zeros(n, device=dev)
    self.new_land = torch.zeros(n, dtype=torch.bool, device=dev)
    # aim_once with a late window: paid yet, and the closest the racket came to the ball so far.
    self.aim_paid = torch.zeros(n, dtype=torch.bool, device=dev)
    self.aim_min_d = torch.full((n,), 1e3, device=dev)
    # The racket's speed toward the net over the last few control steps, newest last.
    self.racket_vx_hist = torch.zeros(n, 15, device=dev)
    # The first contact, judged by what it did to the ball: its x-velocity just before, and,
    # on the step the contact ends, the racket speed toward the net that the change implies
    # (hit_v_eff, see update). new_impulse marks that step.
    self.hit_ball_vx_in = torch.zeros(n, device=dev)
    self.impulse_paid = torch.zeros(n, dtype=torch.bool, device=dev)
    self.new_impulse = torch.zeros(n, dtype=torch.bool, device=dev)
    self.hit_v_eff = torch.zeros(n, device=dev)
    self._step = -1

  @classmethod
  def get(cls, env) -> "RallyState":
    st = getattr(env, cls.KEY, None)
    if st is None:
      st = cls(env)
      setattr(env, cls.KEY, st)
    st.update(env)
    return st

  def update(self, env) -> None:
    if self._step == int(env.common_step_counter):
      return
    self._step = int(env.common_step_counter)
    ball_p, ball_v = ball_state(env)
    rk = racket_pos(env)

    # Ask the simulator. The geometric test - racket centre within 20 cm and
    # the ball's x-velocity reversed - counted 4 contacts where the physics
    # produced 152. At a 20 ms control step the ball crosses the 5.4 cm it can
    # be struck in inside 1.3 steps, so a test that has to see both conditions
    # on one step mostly does not; and demanding the x-velocity reverse throws
    # away every ball struck sideways or upward, which a returning player does
    # most of the time. The reward reads this too, so the policy was being told
    # it had never touched the ball while it was touching it in 15% of points.
    phys = getattr(env.command_manager.get_term("rally"), "_ball_phys", None)
    if phys is not None:
      struck = phys.hit.clone()  # computed strikes (ball_physics.py)
    else:
      struck = env.scene["racket_ball_contact"].data.found
      struck = (struck.squeeze(-1) if struck.dim() > 1 else struck) > 0
    rk = racket_pos(env)
    vel = (rk - self.racket_prev) / env.step_dt
    self.racket_vel = torch.where(torch.isnan(vel), torch.zeros_like(vel), vel)
    self.racket_prev = rk.clone()
    self.racket_vx_hist = torch.cat([self.racket_vx_hist[:, 1:], self.racket_vel[:, :1]], dim=1)
    first = struck & ~self.touching & (self.hits == 0)
    self.new_hit = first
    self.hit_racket_vx = torch.where(first, self.racket_vel[:, 0], self.hit_racket_vx)
    robot_m = env.scene["robot"]
    q_m = robot_m.data.root_link_quat_w
    yaw_m = torch.atan2(2 * (q_m[:, 0] * q_m[:, 3] + q_m[:, 1] * q_m[:, 2]), 1 - 2 * (q_m[:, 2] ** 2 + q_m[:, 3] ** 2))
    d_m = ball_p[:, :2] - (robot_m.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2])
    self.hit_left = torch.where(first, -torch.sin(yaw_m) * d_m[:, 0] + torch.cos(yaw_m) * d_m[:, 1], self.hit_left)
    self.hit_ball_vx_in = torch.where(first, self.prev_vx, self.hit_ball_vx_in)
    was_touching = self.touching
    self.hits = self.hits + (struck & ~self.touching).long()
    self.touching = struck
    # A racket at rest returns the ball with dvx = (1 + e) |vx_in|; one moving at v toward the
    # net adds (1 + e) v. So dvx / (1 + e) - |vx_in| is the racket speed the ball actually
    # received, along the net direction and through the face as it was angled - zero for a
    # block, 11.8 m/s for the references' stroke. Read when the contact ends, so the whole
    # impulse is in it.
    ended = was_touching & ~struck & (self.hits == 1) & ~self.impulse_paid
    # With the computed strike the racket has finite mass and the ball gets its share of the
    # exchange (ball_physics.AnalyticBall.share); the solver's racket was taken as immovable.
    share = phys.share if phys is not None else 1.0
    v_eff = (ball_v[:, 0] - self.hit_ball_vx_in) / ((1.0 + BALL_RACKET_RESTITUTION) * share) + self.hit_ball_vx_in
    self.new_impulse = ended
    self.hit_v_eff = torch.where(ended, v_eff, self.hit_v_eff)
    self.hit_out_vx = torch.where(ended, ball_v[:, 0], self.hit_out_vx)
    self.crossed = self.crossed | ((self.hits > 0) & (ball_p[:, 0] > 0))
    self.impulse_paid = self.impulse_paid | ended

    # A bounce is the ball's vertical velocity changing sign near the ground.
    # Testing height alone counts one impact twice: at 50 Hz the ball spends two
    # control steps inside any sensible height band on the way back up, and the
    # second count ended every episode on its first bounce.
    bounced = (self.prev_vz < 0) & (ball_v[:, 2] > 0) & (ball_p[:, 2] < 0.25)
    own_half = ball_p[:, 0] < 0
    self.bounces_own = self.bounces_own + (bounced & own_half).long()
    # A struck ball that comes down on our own side is a fault, not a return.
    # Without this the post-contact reward recomputes the predicted landing
    # every step, so a ball driven into the floor at the robot's feet bounces,
    # sets off up the court, and starts earning the progress term it did not
    # deserve. Measured: the policy was hitting down at -42 degrees from a
    # contact height of 0.53 m, carrying 0.55 m before the first bounce, and
    # being paid as though it had carried eight.
    self.faulted = self.faulted | (bounced & own_half & (self.hits > 0))
    first_far = bounced & ~own_half & ~self.landed & (self.hits > 0)
    self.land_point = torch.where(first_far.unsqueeze(1), ball_p, self.land_point)
    self.landed = self.landed | first_far
    self.new_land = first_far

    self.went_forward = self.went_forward | ((self.hits >= 1) & (ball_v[:, 0] > 1.0))

    self.prev_vx = ball_v[:, 0]
    self.prev_vz = ball_v[:, 2]

  @classmethod
  def reset_event(cls, env, env_ids) -> None:
    """Clear the rally bookkeeping, as a reset-mode event.

    Nothing clears it otherwise: the state is created lazily and lives on the
    env, so without this the bounce count accumulates across episodes and
    ``ball_dead`` stays true for ever once a ball has bounced twice.
    """
    st = cls.get(env)
    # The episode that just ended, scored for success-guided sampling (sgs.py) before its
    # bookkeeping is cleared. Only episodes that ran: the first reset has no outcome.
    sgs, cfg_ids = getattr(env, "_sgs", None), getattr(env, "_sgs_cfg", None)
    if sgs is not None and cfg_ids is not None:
      from mjlab.tasks.rally.sgs import episode_success
      ids = torch.as_tensor(env_ids, device=cfg_ids.device, dtype=torch.long)
      ran = (cfg_ids[ids] >= 0) & (env.episode_length_buf[ids] > 0)
      sgs.record(cfg_ids[ids][ran], episode_success(st)[ids][ran])
    try:
      cmd_s = env.command_manager.get_term("rally")
      ids_s = torch.as_tensor(env_ids, device=st.landed.device, dtype=torch.long)
      run_s = env.episode_length_buf[ids_s] > 0
      cmd_s._switch_record(ids_s[run_s], st.landed[ids_s[run_s]])
      cmd_s._ball_refeed[ids_s] = False
    except Exception:
      pass
    if getattr(env, "_frontier", None) is not None:
      # The ball in play when the episode ended; not one cut off by the time limit before it
      # was decided (its outcome is unknown, and counting it a miss would bias the predictor).
      cmd = env.command_manager.get_term("rally")
      ids = torch.as_tensor(env_ids, device=st.landed.device, dtype=torch.long)
      keep = (env.episode_length_buf[ids] > 0) & ~(env.termination_manager.time_outs[ids] & ~st.landed[ids])
      cmd._frontier_record(ids[keep], st.landed[ids[keep]])
    # Per-stroke landed rate of the episodes that ran (exponential average), for the adaptive
    # stroke share (reset._sgs_pick, ADAPT_RALLY_SGS_FH_SHARE=auto).
    try:
      cmd = env.command_manager.get_term("rally")
      ids = torch.as_tensor(env_ids, device=st.landed.device, dtype=torch.long)
      ran = env.episode_length_buf[ids] > 0
      if float(os.environ.get("ADAPT_RALLY_EVAL_SHARE", "0")) > 0.0 and getattr(env, "_eval_ep", None) is not None:
        ran = ran & env._eval_ep[ids]
      if bool(ran.any()) and hasattr(cmd, "stroke_backhand"):
        bh = cmd.stroke_backhand[ids][ran] > 0.5
        lr = getattr(env, "_stroke_landed", None)
        if lr is None:
          lr = env._stroke_landed = torch.zeros(2, device=st.landed.device)
        pts = getattr(cmd, "_pts", None)
        if pts is not None:
          # Every point of the episode (the finished ones accumulated at each refeed, plus the
          # one in play), not only the ball in play when it ended: in a rally that one is
          # disproportionately a failure (the episode ends on falls), which biased the rates.
          ii = ids[ran]
          cur = torch.stack([torch.ones_like(st.landed[ii], dtype=torch.float), st.landed[ii].float()], 1)
          tot = pts[ii][:, [0, 2, 4, 6]].clone()
          tot[:, 0:2] += cur * (~bh).float().unsqueeze(1)
          tot[:, 2:4] += cur * bh.float().unsqueeze(1)
          for k, (pn, ln) in ((0, (0, 1)), (1, (2, 3))):
            n_ = float(tot[:, pn].sum())
            if n_ > 0:
              lr[k] = 0.99 * lr[k] + 0.01 * float(tot[:, ln].sum()) / n_
        else:
          for k, m in ((0, ~bh), (1, bh)):
            if bool(m.any()):
              lr[k] = 0.99 * lr[k] + 0.01 * st.landed[ids][ran][m].float().mean()
    except Exception:
      pass
    st.reset(env_ids)

  def reset(self, env_ids) -> None:
    for t in (self.hits, self.bounces_own):
      t[env_ids] = 0
    self.faulted[env_ids] = False
    self.landed[env_ids] = False
    self.prev_vx[env_ids] = 0.0
    self.touching[env_ids] = False
    self.prev_vz[env_ids] = 0.0
    self.land_point[env_ids] = 0.0
    self.racket_prev[env_ids] = float("nan")
    self.racket_vel[env_ids] = 0.0
    self.new_hit[env_ids] = False
    self.hit_racket_vx[env_ids] = 0.0
    self.went_forward[env_ids] = False
    self.side_ok[env_ids] = True
    self.stance_hit[env_ids] = 1.0
    self.rdy_n[env_ids] = -1
    self.rdy_d[env_ids] = float("nan")
    self.rdy_paid[env_ids] = False
    self.home_d[env_ids] = float("nan")
    self.home_hit[env_ids] = float("nan")
    self.home_paid[env_ids] = False
    self.hit_left[env_ids] = 0.0
    self.hit_out_vx[env_ids] = 0.0
    self.crossed[env_ids] = False
    self.racket_vx_hist[env_ids] = 0.0
    self.form_sum[env_ids] = 0.0
    self.form_n[env_ids] = 0.0
    self.form_speed[env_ids] = 0.0
    self.style_sum[env_ids] = 0.0
    self.style_n[env_ids] = 0.0
    self.new_land[env_ids] = False
    self.aim_paid[env_ids] = False
    self.aim_min_d[env_ids] = 1e3
    self.hit_ball_vx_in[env_ids] = 0.0
    self.impulse_paid[env_ids] = False
    self.new_impulse[env_ids] = False
    self.hit_v_eff[env_ids] = 0.0


def predicted_landing(ball_p: torch.Tensor, ball_v: torch.Tensor) -> torch.Tensor:
  """Where the ball would land on a drag-free arc, for immediate credit.

  Waiting for the real landing costs one to two seconds of credit assignment.
  The arc is wrong by the same 24% drag takes off everything, but it is wrong
  consistently, so it still ranks one shot above another - which is all a
  reward has to do.
  """
  g = 9.81
  vz = ball_v[:, 2]
  z = ball_p[:, 2].clamp(min=0.0)
  t = (vz + (vz.pow(2) + 2 * g * z).clamp(min=0.0).sqrt()) / g
  out = ball_p.clone()
  out[:, 0] = ball_p[:, 0] + ball_v[:, 0] * t
  out[:, 1] = ball_p[:, 1] + ball_v[:, 1] * t
  out[:, 2] = 0.0
  return out


# --- rewards ----------------------------------------------------------------


def racket_face_offset(env) -> tuple[torch.Tensor, torch.Tensor]:
  """How far the ball sits across the racket face, and through it.

  The reward had only the distance to the racket centre, and a racket is not a
  sphere: its face is 15 cm across and 2 cm thick, so 20 cm from the centre is
  not a hit, and the policy learnt to arrive near the ball without ever putting
  the face in its way. Measured on the trained policy, the face misses by 17 cm
  across and 17 cm through, where contact needs 6 cm through; the policy that
  does make contact is at 4 and 3.5 cm.

  Splitting the two lets the normal direction be judged on its own terms,
  which is the one that is not improving.

  Measured in the ``racket_face`` frame, not ``racket_point``. The two sit at
  the same place but ``racket_point`` carries no quaternion, so it inherits the
  wrist frame, and the collision cylinder is turned 90 degrees out of it: its
  axis - the face normal - is the wrist frame's -y. This function used to call
  the wrist frame's z the normal, which is a direction lying *in* the face. So
  the tight tolerance was being applied to a direction with 18 cm of room and
  the real normal, which has 5.4 cm, was averaged into the loose in-plane term.
  Every face number reported before 2026-10-05 measured the wrong two axes.
  """
  robot = env.scene["robot"]
  sid = robot.site_names.index("racket_face")
  ball_p, _ = ball_state(env)
  local = quat_apply_inverse(
    robot.data.site_quat_w[:, sid], ball_p - racket_pos(env)
  )
  return local[:, :2].norm(dim=-1), local[:, 2].abs()


def racket_swing_and_aim(
  env, command_name: str = "rally"
) -> tuple[torch.Tensor, torch.Tensor]:
  """Is the racket travelling toward the target, and is its face pointing there?

  Measured over 243 contacts at 2000 iterations, and over the 5.9% of steps
  where the ball is inside the stroke gate: the racket travels toward the
  target at -1.03 m/s (p10 -3.25, p90 +0.58) and is moving forward at all in
  21% of contacts. The ball leaves at -1.8 m/s because nothing hit it; it was
  brushed past by a racket going the other way.

  The aim is already most of the way there - the face normal has a median dot
  product of 0.84 with the target direction - so it is kept at a small weight
  to hold what the policy has rather than to teach it something new. The swing
  is the part that is missing.

  The reach term is why. It pays for a small distance to the ball, and the
  cheapest way to hold a small distance to a ball arriving at 7 m/s is to
  retreat with it. A stroke does the opposite - it accelerates into the ball -
  and gives up reach reward on the way. So the two things that make a stroke a
  stroke were both unpaid, and one of them was priced negative.

  Both are measured against the direction the ball has to go, not against +x,
  so aiming is the same skill as hitting. The face normal is taken absolute:
  a racket has two faces and either may do the work.
  """
  cmd = env.command_manager.get_term(command_name)
  robot = env.scene["robot"]
  sid = robot.site_names.index("racket_face")
  racket_p = racket_pos(env)
  to_target = cmd.target_land - racket_p
  to_target[:, 2] = 0.0
  to_target = to_target / to_target.norm(dim=-1, keepdim=True).clamp(min=1e-6)
  # Relative to the base, not to the world. A stroke is the racket moving
  # through the ball, and the robot's own travel is not part of it - but the
  # world-frame speed counts it, so the term paid for running at the net.
  # Measured: with the world-frame version the stance error climbed from 0.59
  # at 750 iterations to 1.10 at 2000 in one run and 1.19 in another, while
  # the run without the term held 0.52 to 0.69. Stance carries a weight of
  # 0.1 and swing 1.2, so there was never a contest.
  racket_v = robot.data.site_lin_vel_w[:, sid] - robot.data.root_link_lin_vel_w
  swing = (racket_v * to_target).sum(-1)
  normal = quat_apply(
    robot.data.site_quat_w[:, sid],
    torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(env.num_envs, 3),
  )
  aim = (normal * to_target).sum(-1).abs()
  return swing, aim


def rally_reward(
  env,
  command_name: str = "rally",
  stance_std: float = 0.3,
  stance_weight: float = 0.1,
  reach_far: float = 0.11,
  reach_mid: float = 2.0,
  reach_near: float = 11.0,
  reach_far_weight: float = 0.5,
  reach_mid_weight: float = 0.0,
  reach_near_weight: float = 0.5,
  target_std: float = 1.0,
  predictive_reach_weight: float = 0.0,
  predictive_reach_std: float = 1.0,
  schedule_weight: float = 0.0,
  schedule_speed: float = 2.0,
  schedule_std: float = 1.0,
  schedule_floor: float = 0.15,
  face_weight: float = 0.0,
  face_in_plane_std: float = 0.60,
  face_normal_std: float = 0.25,
  face_gate_m: float = 1.0,
  swing_weight: float = 0.0,
  swing_speed: float = 4.0,
  aim_weight: float = 0.0,
  stroke_gate_m: float = 0.6,
  contact_weight: float = 3.0,
  aim_reward_weight: float = 2.0,
  forward_speed_ref: float = 10.0,
  close_enough: float = 1.0,
  land_sigma_schedule: tuple[float, float, int] | None = None,
  land_mix: tuple[float, float] | None = None,
  stance_tolerance: float = 0.0,
  contact_once_weight: float = 0.0,
  contact_speed_ref: float = 4.0,
  reach_needs_swing: bool = False,
  reach_swing_ref: float | None = None,
  contact_impulse: bool = False,
  impulse_speed_ref: float = 10.0,
  aim_once_weight: float = 0.0,
  aim_once_std: float = 0.3,
  aim_once_miss_scale: float = 1.0,
  aim_once_hit_scale: float = 1.0,
  aim_once_miss_speed: float | None = None,
  aim_once_miss_std: float | None = None,
  aim_once_miss_swung_steps: int = 0,
  aim_once_miss_std_schedule: tuple[float, float, int] | None = None,
  aim_once_wrist_ref: float | None = None,
  aim_once_late: float = 0.0,
  aim_once_ball_ref: float | None = None,
  progress_in_court: bool = False,
  turn_once_weight: float = 0.0,
  turn_once_ref: float = 3.0,
  turn_once_racket_ref: float | None = None,
  landing_scale: float = 1.0,
  form_gate: bool = False,
  form_k: float = 1.0,
  form_window: tuple[float, float] = (-0.5, 0.2),
  form_accel_ref: str = str(DATA / "swings/joint_accel_ref_v1.json"),
  form_load_free: float = 0.8,
  form_speed_ref: float | None = None,
  form_speed_k: float = 5.6,
  style_gate: float = 0.0,
  reach_until_due: bool = False,
  stance_after_contact: bool = False,
  stance_early_scale: float = 1.0,
  run_only: bool = False,
  bh_side_min: float | None = None,
  net_aware: bool = False,
  net_floor: float = 0.0,
  stance_due_bonus: float = 0.0,
  run_arrive_bonus: float = 200.0,
  run_weight: float = 10.0,
  stance_early_until: float = -0.3,
) -> torch.Tensor:
  cmd = env.command_manager.get_term(command_name)
  assert isinstance(cmd, RallyCommand)
  st = RallyState.get(env)
  ball_p, ball_v = ball_state(env)
  root_p = env.scene["robot"].data.root_link_pos_w - env.scene.env_origins

  # Within stance_tolerance of the target the stance is simply right. Without a band the
  # term keeps pulling at every centimetre, and since it also scales the contact and landing
  # reward (after * (stance + 0.1)), a robot standing where a good forehand stands was paid
  # less for the same return - an incentive to stand on the target and fix the difference
  # with the wrist.
  stance_err = (root_p[:, :2] - cmd.target_stance[:, :2]).norm(dim=-1)
  stance = torch.exp(-stance_std * (stance_err - stance_tolerance).clamp(min=0.0).pow(2))
  # Three widths when the approach experiment is enabled: the old wide term
  # still pays at several metres and the narrow term pays for contact, while
  # the middle term supplies a useful slope around the observed 0.8 m miss.
  racket_p = racket_pos(env)
  d2 = (ball_p - racket_p).pow(2).sum(-1)
  reach = (
    reach_far_weight * torch.exp(-reach_far * d2)
    + reach_mid_weight * torch.exp(-reach_mid * d2)
    + reach_near_weight * torch.exp(-reach_near * d2)
  )

  # A small additive term for standing in the right place, because the product
  # alone is flat for most of a point: with the ball ten metres away the reach
  # factor is 1e-5 whatever the stance, and only 7% of steps earned anything at
  # all. The product still decides the outcome - a struck ball pays up to 3,
  # thirty times what position alone can - but there is now a gradient to follow
  # while the ball is on its way.
  # The current ball position gives useful reach reward only shortly before
  # impact. Predict its post-bounce meeting point to reward moving the racket
  # there while the ball is still in flight.
  predictive_reach = torch.zeros_like(stance)
  contact_dist = None
  if predictive_reach_weight > 0 or schedule_weight > 0:
    if cmd.cfg.bounce_timed or cmd.cfg.numeric_predictor:
      # The command's numerical prediction, from this step's update (commands._predict_contact_numeric).
      contact = cmd.predicted_contact
    else:
      contact, _ = _predict_contact(
        ball_p, ball_v, cmd.hit_height_env, cmd.cfg.restitution, cmd._bounced, root_p[:, 0],
        drag_k=cmd.cfg.drag_k)
    contact_dist = (contact - racket_p).norm(dim=-1)
  if predictive_reach_weight > 0:
    predictive_reach = torch.exp(
      -predictive_reach_std * contact_dist.pow(2)
    ) * (ball_v[:, 0] < -0.1).float()
  # Being at the contact point is worth nothing an instant too early or too
  # late, so judge the distance against the time left rather than against a
  # fixed width. A metre away with a second to go is on schedule; a metre away
  # with a tenth of a second to go is a miss. ``closing_speed`` is how fast the
  # robot would have to travel to still make it, and the reward is high only
  # while that stays feasible.
  if schedule_weight > 0:
    t_left = cmd.time_to_contact.clamp(min=schedule_floor)
    needed = contact_dist / t_left
    on_schedule = torch.exp(-schedule_std * (needed / schedule_speed).pow(2))
    on_schedule = on_schedule * (ball_v[:, 0] < -0.1).float()
  else:
    on_schedule = torch.zeros_like(stance)

  # Line the face up, but only once the ball is close enough for the face to
  # mean anything: in flight it sits metres off to the side, where any width
  # narrow enough to discriminate is flat at zero.
  if face_weight > 0:
    in_plane, normal = racket_face_offset(env)
    face = torch.exp(
      -((in_plane / face_in_plane_std).pow(2) + (normal / face_normal_std).pow(2))
    )
    face = face * ((ball_p - racket_p).norm(dim=-1) < face_gate_m).float()
  else:
    face = torch.zeros_like(stance)

  # The stroke itself: moving into the ball, with the face turned to where the
  # ball has to go. Gated to the last half metre, which the ball crosses in
  # three control steps, so the term cannot be farmed by waving the racket
  # about - it is only payable in the window where a stroke happens.
  if swing_weight > 0 or aim_weight > 0:
    swing_speed_t, aim = racket_swing_and_aim(env, command_name)
    near = ((ball_p - racket_p).norm(dim=-1) < stroke_gate_m).float()
    approaching = (ball_v[:, 0] < -0.1).float()
    gate = near * approaching
    # Sigmoid, not a clamp. The policy currently swings at -0.81 m/s, which a
    # clamp at zero maps to zero with zero gradient - the term would be flat
    # exactly where the policy stands and could never pull it off the floor.
    # This is the saturation that cost stage 1 ten thousand iterations.
    swing = torch.sigmoid(2.0 * swing_speed_t / swing_speed) * gate
    aim = aim * gate
    # Inside the gate, stop paying for closeness. The reach term and the swing
    # term want opposite things there: reach pays for a small distance to the
    # ball, and a stroke moves the racket away from where the ball is now.
    # Priced out, at the distances the policy visits, swinging from 1 to 3 m/s
    # earns 0.12 and costs 0.26 of reach - so the stroke was vetoed by a term
    # that has already done its job by the time the ball is half a metre away.
    reach = reach * (1.0 - gate)
  else:
    swing = torch.zeros_like(stance)
    aim = torch.zeros_like(stance)

  if reach_until_due and getattr(cmd, "swing_phase", None) is not None:
    # Once the moment has passed, a ball going by is not one to be near: paid on, a miss earned
    # more reach and face than a hit (2.8 and 0.45 per episode against 1.2 and 0.19).
    not_past = ~(cmd.swing_phase > env.step_dt)
    reach = reach * not_past.float()
    face = face * not_past.float()
  if reach_needs_swing:
    # Being on the ball pays only while the racket is going toward the net. With it paid
    # regardless, the cheapest way to collect it was to finish the stroke early and bring the
    # racket back to rest on the ball's path - which the timed run did, meeting the ball at
    # -1.7 m/s. A real stroke reaches the ball moving forward at 11.8 m/s.
    # Full pay at reach_swing_ref. At 4 m/s (contact_speed_ref) a racket brought to the ball
    # at 2 m/s earned half and one swung through at 4 earned it all, and the policy settled
    # for meeting the ball: 3.1 -> 2.0 m/s at contact while the touch rate rose 1% -> 6%.
    fwd = (st.racket_vel[:, 0] / (reach_swing_ref or contact_speed_ref)).clamp(0.0, 1.0)
    reach = reach * fwd
    face = face * fwd

  # Standing in the right place is worth the same after the contact as before it. Paid only
  # before, a contact ended it - 5.1 of an episode's stance for a hit against 7.9 for a miss.
  stance_always = stance_weight * stance if stance_after_contact else torch.zeros_like(stance)
  if stance_after_contact and stance_early_scale != 1.0:
    # Arrive by the stroke, not at once: until stance_early_until (s, from the due moment) the
    # standing term pays stance_early_scale of itself. Paid in full from the first step, it
    # asked for the position immediately and for ever, and the legs corrected it in steps of
    # centimetres (7 steps where the body moved under 0.3 m).
    ph_s = getattr(cmd, "swing_phase", None)
    if ph_s is not None:
      early = (ph_s < stance_early_until).float()
      stance_always = stance_always * (1.0 - early * (1.0 - stance_early_scale))
  before = stance_always + (st.hits == 0).float() * (
    (0.0 if stance_after_contact else stance_weight) * stance + reach * stance + face_weight * face
    + predictive_reach_weight * predictive_reach
    + schedule_weight * on_schedule
    + swing_weight * swing + aim_weight * aim
  )

  # Where the shot is aimed, scored only once it can be aimed.
  #
  # Measured on the policy under the corrected actuator: the predicted landing
  # sits 8.5 m from the target at the median, and exp(-1.0 * 8.5^2) is zero to
  # every decimal that matters. The term carried a weight of 2.0 and had never
  # been paid. Worse, demanding accuracy the body cannot deliver is a reason to
  # distort the body - the only shots that could satisfy it were the ones that
  # wrung speed out of a wrist turning past its rating.
  #
  # So it is switched off while the stroke is being rebuilt and annealed back
  # in once the ball is leaving fast enough for a target to mean something.
  # "Hit it forward hard" first, "hit it there" second.
  pred = predicted_landing(ball_p, ball_v)
  in_court = torch.ones_like(stance, dtype=torch.bool)
  if progress_in_court:
    # With drag, and nothing for a ball going out. The drag-free arc puts a ball 24% further
    # than it lands, and progress was clamped at the target, so a ball struck long collected
    # full progress all the way out: v7f's balls left at 27 m/s and landings fell 56% -> 42%.
    pred = pred.clone()
    pred[:, :2] = ball_p[:, :2] + (pred[:, :2] - ball_p[:, :2]) * DRAG_RANGE_FACTOR
    in_court = (pred[:, 0] <= HALF_LENGTH) & (pred[:, 1].abs() <= SINGLES_HALF_WIDTH)
  clears = torch.ones_like(stance, dtype=torch.bool)
  if net_aware:
    # A ball on our side going toward the net counts as going in only if its arc clears the net:
    # the height where it crosses x = 0, drag-free (drag brings it lower, so this errs toward
    # "clears"), against the net there plus the ball's radius. predicted_landing knows no net, so a
    # shot struck too flat was paid progress, closeness and speed every step until it hit it - at
    # v16a 1500, 26-27% of touched points ended in the net, launched 5-6 degrees lower than those
    # that landed, at nearly their speed.
    # With quadratic drag (k 0.038, the feed's model of MuJoCo's fluid drag), integrated in 30 ms
    # steps up to 1.5 s: drag-free, half the balls that went into the net were judged to clear it.
    from mjlab.tasks.rally.scene import BALL_RADIUS, NET_HEIGHT_CENTRE
    toward = (ball_p[:, 0] < 0) & (ball_v[:, 0] > 0.1)
    gv = torch.tensor([0.0, 0.0, -9.81], device=ball_p.device)
    acc = lambda u: gv - 0.038 * u.norm(dim=1, keepdim=True) * u
    p_i, v_i, hh = ball_p.clone(), ball_v.clone(), 0.03
    done = ~toward
    clears = ~toward
    for _ in range(50):
      vm = v_i + 0.5 * hh * acc(v_i)
      p_n = p_i + hh * vm
      v_i = v_i + hh * acc(vm)
      cross = ~done & (p_n[:, 0] >= 0)
      fr = (-p_i[:, 0] / (p_n[:, 0] - p_i[:, 0]).clamp(min=1e-6)).clamp(0.0, 1.0)
      zc = p_i[:, 2] + fr * (p_n[:, 2] - p_i[:, 2])
      yc = p_i[:, 1] + fr * (p_n[:, 1] - p_i[:, 1])
      hc = torch.where(yc.abs() <= 2.0, torch.full_like(zc, NET_HEIGHT_CENTRE), torch.full_like(zc, 1.02))
      clears = clears | (cross & (zc > hc + BALL_RADIUS))
      done = done | cross | (p_n[:, 2] < 0)
      p_i = p_n
      if bool(done.all()):
        break
    global LAST_NET_CLEARS
    LAST_NET_CLEARS = clears
  # What a ball that will not clear the net keeps of the in-flight terms: 0 cuts it off; above 0
  # leaves partial credit, so the weak low first contacts of early training still point toward
  # hitting harder at the court (at 0 from scratch, rew_after was 10-50x lower by iteration 250).
  net_f = clears.float() + net_floor * (~clears).float()
  pred_r = torch.exp(-target_std * (pred[:, :2] - cmd.target_land[:, :2]).pow(2).sum(-1))
  if land_sigma_schedule is not None:
    # The target's closeness as exp(-(d / sigma)^2), sigma narrowing over training. At
    # exp(-d^2) (sigma 1 m) a landing 2 m off was paid 0.02 and one 4 m off nothing: v9d's
    # landings sat a median 4.4 m from the target, as far as from a random one (4.6 m), and
    # followed it with a slope of 0.06 in depth and 0.27 across.
    s0, s1, n_s = land_sigma_schedule
    sig = s0 + (s1 - s0) * min(1.0, float(env.common_step_counter) / max(n_s, 1))
    pred_r = torch.exp(-((pred[:, :2] - cmd.target_land[:, :2]).pow(2).sum(-1)) / (sig * sig))
  pred_r = pred_r * net_f
  land_err = (st.land_point[:, :2] - cmd.target_land[:, :2]).norm(dim=-1)
  land_r = torch.exp(-target_std * land_err.pow(2))
  if land_sigma_schedule is not None:
    land_r = torch.exp(-land_err.pow(2) / (sig * sig))

  hit = (st.hits >= 1).float()
  # A weak first contact typically lands around x=-8 while the target is
  # x=2..10. exp(-distance²) is effectively zero there, so the old post-hit
  # reward gave identical credit to a 2 m and an 8 m return. Give continuous
  # credit for forward ball speed and predicted court progress until the
  # landing prediction enters the useful range of the narrow target reward.
  progress = ((pred[:, 0] + HALF_LENGTH) /
              (cmd.target_land[:, 0] + HALF_LENGTH)).clamp(0.0, 1.0) * in_court.float() * net_f
  # 12 m/s was the ceiling when the wrist could turn at twice its no-load
  # speed. With the torque-speed curve in place the ball leaves at 5.6 to 9.2
  # m/s, so a reference of 12 pays 0.62 at the median and can never be reached;
  # 10 pays 0.75 and still has somewhere to climb.
  forward_speed = (ball_v[:, 0] / forward_speed_ref).clamp(0.0, 1.0) * net_f
  # Touching the ball must never cost. ``before`` pays up to 2.0 for standing
  # in the right place with the racket on the ball and arriving on schedule;
  # the shot a first-contact policy actually produces is a graze that leaves
  # the ball going backwards at 5.4 m/s, which the terms below score at 0.06.
  # So the step that makes contact loses 1.94 and every step after it loses
  # the same again. The geometric hit test had hidden this - it fired on 1 in
  # 90 real contacts, so the cliff was never paid - and the moment the contact
  # sensor replaced it the policy learnt the only lesson on offer: contact
  # rate fell 16.0% -> 1.9% and the closest approach doubled, 0.39 -> 0.77 m.
  # ``contact_weight`` clears the approach ceiling, so the shot-quality terms
  # shape a touch the policy is already willing to make.
  #
  # The weights above were set to clear the pre-contact ceiling, and they did -
  # but then they flattened everything above it. Priced on the shots the policy
  # actually makes: one more contact is worth 4.5, while the whole difference
  # between a 6 m shot and a 3.6 m one is 0.26. So it traded the shot for the
  # contact, exactly as asked: between 500 and 1000 iterations contact went
  # 28.7% -> 29.7% and the outgoing ball went 5.27 -> 3.82 m/s.
  #
  # Cheapest way to maximise each of these, written down before using them:
  #   contact_weight  - touch the ball. Wanted, and still above the 2.0 ceiling.
  #   forward_speed   - hit it hard and forward. Wanted.
  #   progress        - put the predicted landing up the court. Wanted; the
  #                     alternative route is to loft it so it flies further,
  #                     which is a lob, bounded by the ball_z < 3 gate and by
  #                     the clamp at the target.
  #   pred_r          - aim at the target. Wanted.
  #   the landed term - land it in, near the target. Worth at least as much as
  #                     the best airborne step, so there is no reason to keep
  #                     the ball in the air collecting per-step reward.
  # Form, judged only on a ball that went in: the landing's payment is scaled by 1 - P, P the
  # stroke's mean excess over a player's angular acceleration and over 80% of each joint's
  # rating (0.5 s before the contact to 0.2 s after), as 1 - exp(-excess / form_k). Charged as
  # costs on every step, from scratch, they paid twice and half of what the task did and taught
  # the policy to keep still (v8: touches 4.1% -> 0.3%). Here a ball not yet put in costs
  # nothing however it was struck, and no form can make missing better than landing: the
  # landing's payment only shrinks toward zero. Only the landing is scaled - scaling the whole
  # post-hit reward would pay a ball struck out, which still earns its forward speed, to avoid
  # the charge.
  form_keep = torch.ones_like(stance)
  if form_gate:
    ph = getattr(cmd, "swing_phase", None)
    if ph is not None:
      inside = (ph >= form_window[0]) & (ph <= form_window[1])
      ex = joint_accel_excess(env, form_accel_ref) + upper_body_load(env, free=form_load_free)
      st.form_sum = st.form_sum + ex * inside.float()
      st.form_n = st.form_n + inside.float()
    mean_ex = st.form_sum / st.form_n.clamp(min=1.0)
    keep_log = -mean_ex / form_k
    if form_speed_ref is not None:
      # The racket's speed at the first contact beyond the players' (p90 14.7 m/s), as a
      # further factor exp(-excess / form_speed_k). v8e went past them to 18.6 m/s at model_2000
      # (ball 33.6 m/s), the shoulder giving 63% of it against the players' 34%, while the
      # landings fell from 83% and the AMP reward drifted down; the acceleration and load in
      # the form gate did not hold it back.
      st.form_speed = torch.where(st.new_hit, st.racket_vel.norm(dim=-1), st.form_speed)
      keep_log = keep_log - (st.form_speed - form_speed_ref).clamp(min=0.0) / form_speed_k
    form_pen = 1.0 - torch.exp(keep_log)
    form_keep = 1.0 - form_pen
  arm_s = os.environ.get("ADAPT_RALLY_BH_ARM_FORM")
  if arm_s and hasattr(cmd, "stroke_backhand"):
    # ADAPT_RALLY_BH_ARM_FORM = "d0,k": a backhand's landing payment scaled by
    # exp(-max(0, d - d0) / k), d the right arm's distance (7 joints, rad) at the first contact
    # to the nearest player's at theirs (the backhand clips, ADAPT_RALLY_BH_ARM_REFS). Clean
    # backhands sat at 0.97-1.03, the wrist-roll habit at 1.2-1.5 (tools/probe_arm_form.py).
    # On the landing only, as the form gate above: missing never becomes the better choice.
    d0, kk = (float(v) for v in arm_s.split(","))
    refs, aidx = _bh_arm_refs(env)
    q = env.scene["robot"].data.joint_pos[:, aidx]
    d = (q.unsqueeze(1) - refs.unsqueeze(0)).norm(dim=-1).min(dim=1).values
    if getattr(env, "_bh_arm_d", None) is None:
      env._bh_arm_d = torch.zeros(env.num_envs, device=env.device)
    env._bh_arm_d = torch.where(st.new_hit, d, env._bh_arm_d)
    bh_ = cmd.stroke_backhand > 0.5
    arm_keep = torch.where(bh_, torch.exp(-(env._bh_arm_d - d0).clamp(min=0.0) / max(kk, 1e-6)), torch.ones_like(d))
    env._bh_arm_keep_now = arm_keep
    form_keep = form_keep * arm_keep
  fin_s = os.environ.get("ADAPT_RALLY_BH_FINISH")
  if fin_s and hasattr(cmd, "stroke_backhand"):
    # ADAPT_RALLY_BH_FINISH = "d0,k": the backhand's finish, as BH_ARM_FORM does its contact. The
    # right wrist relative to the pelvis (up, forward, left in its heading frame; m) 0.3 and 0.6 s
    # after the first contact, against the nearest player's at the same offset (the backhand
    # clips); d the mean of the two, the landing's payment scaled by exp(-max(0, d - d0) / k).
    # The players finish with the wrist out to the right (-0.26 m left at +0.3 s); with only the
    # contact judged, the policy swung up across its face instead (v29f 1500: 0.13 / 0.31 m from
    # the nearest player at +0.3 / +0.6 s; v16f, whose finish looked right, 0.03 / 0.07; players
    # among themselves 0.02). Joint angles do not tell these apart (1.4-1.5 rad for all at +0.3 s).
    f0_, fk_ = (float(v) for v in fin_s.split(","))
    refs3, refs6 = _bh_finish_refs(env)
    if getattr(env, "_fin_n", None) is None:
      env._fin_n = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
      env._fin_d = torch.full((env.num_envs, 2), float("nan"), device=env.device)
    env._fin_n = torch.where(st.new_hit, torch.zeros_like(env._fin_n), torch.where(env._fin_n >= 0, env._fin_n + 1, env._fin_n))
    env._fin_d = torch.where(st.new_hit.unsqueeze(-1), torch.full_like(env._fin_d, float("nan")), env._fin_d)
    for j_, (n_, refs_) in enumerate(((15, refs3), (30, refs6))):
      due_f = env._fin_n == n_
      if bool(due_f.any()):
        rob_f = env.scene["robot"]
        bidx = _finish_body_idx(env)
        pel_f = rob_f.data.body_link_pos_w[:, bidx[0]]; wr_f = rob_f.data.body_link_pos_w[:, bidx[1]]
        q_f = rob_f.data.root_link_quat_w
        yaw_f = torch.atan2(2 * (q_f[:, 0] * q_f[:, 3] + q_f[:, 1] * q_f[:, 2]), 1 - 2 * (q_f[:, 2] ** 2 + q_f[:, 3] ** 2))
        dd = wr_f - pel_f; c_, s_ = torch.cos(yaw_f), torch.sin(yaw_f)
        feat = torch.stack([dd[:, 2], c_ * dd[:, 0] + s_ * dd[:, 1], -s_ * dd[:, 0] + c_ * dd[:, 1]], -1)
        dist_f = (feat.unsqueeze(1) - refs_.unsqueeze(0)).norm(dim=-1).min(dim=1).values
        env._fin_d[:, j_] = torch.where(due_f, dist_f, env._fin_d[:, j_])
    meas_f = ~torch.isnan(env._fin_d)
    d_fin = torch.nan_to_num(env._fin_d, nan=0.0).sum(-1) / meas_f.sum(-1).clamp(min=1)
    fin_keep = torch.where((cmd.stroke_backhand > 0.5) & meas_f.any(-1),
                           torch.exp(-(d_fin - f0_).clamp(min=0.0) / max(fk_, 1e-6)), torch.ones_like(d_fin))
    env._bh_fin_keep_now = fin_keep
    form_keep = form_keep * fin_keep
  fol_s = os.environ.get("ADAPT_RALLY_FOLLOW")
  if fol_s:
    # ADAPT_RALLY_FOLLOW = "t0,t1,v_fore,v_back,k": both strokes, swinging through. The right wrist's
    # velocity toward the net (+x), averaged from t0 to t1 s after the first contact; the landing's
    # payment scaled by exp(-max(0, v_ref - v) / k), v_ref by stroke. The players' wrist keeps going
    # forward after the contact and stops by +0.2 s (+3.7 / +2.4 m/s at +0.04 s, +1.5 / +0.5 at
    # +0.12 s, forehand / backhand); v30b snapped the racket back instead - +11-12 m/s at the
    # contact, the wrist reversing by +0.08 s and the face at -2.4 to -4.6 m/s - which looked like
    # the racket being knocked back by the ball, though the ball pushed nothing then.
    f_t0, f_t1, f_vf, f_vb, f_k = (float(v) for v in fol_s.split(","))
    n0_, n1_ = int(round(f_t0 / env.step_dt)), int(round(f_t1 / env.step_dt))
    if getattr(env, "_fol_n", None) is None:
      env._fol_n = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
      env._fol_sum = torch.zeros(env.num_envs, device=env.device)
      env._fol_cnt = torch.zeros(env.num_envs, device=env.device)
      env._fol_wid = env.scene["robot"].body_names.index("right_wrist_yaw_link")
    env._fol_n = torch.where(st.new_hit, torch.zeros_like(env._fol_n), torch.where(env._fol_n >= 0, env._fol_n + 1, env._fol_n))
    env._fol_sum = torch.where(st.new_hit, torch.zeros_like(env._fol_sum), env._fol_sum)
    env._fol_cnt = torch.where(st.new_hit, torch.zeros_like(env._fol_cnt), env._fol_cnt)
    in_w = (env._fol_n >= n0_) & (env._fol_n <= n1_)
    vx_w = torch.nan_to_num(env.scene["robot"].data.body_link_lin_vel_w[:, env._fol_wid, 0], nan=0.0, posinf=0.0, neginf=0.0)
    env._fol_sum = env._fol_sum + vx_w * in_w.float()
    env._fol_cnt = env._fol_cnt + in_w.float()
    v_ref = torch.where(cmd.stroke_backhand > 0.5, torch.full_like(vx_w, f_vb), torch.full_like(vx_w, f_vf)) \
      if hasattr(cmd, "stroke_backhand") else torch.full_like(vx_w, f_vf)
    v_mean = env._fol_sum / env._fol_cnt.clamp(min=1.0)
    fol_keep = torch.where(env._fol_cnt > 0, torch.exp(-(v_ref - v_mean).clamp(min=0.0) / max(f_k, 1e-6)), torch.ones_like(v_mean))
    env._fol_keep_now = fol_keep
    form_keep = form_keep * fol_keep
  face_s = os.environ.get("ADAPT_RALLY_FACE_NET")
  if face_s:
    # ADAPT_RALLY_FACE_NET = "t_s,y0_deg,k_deg": both strokes, facing the net again after the stroke.
    # t_s after the first contact, the pelvis's heading from +x (toward the net), |yaw| in degrees;
    # the landing's payment scaled by exp(-max(0, |yaw| - y0) / k). The players turn side-on for
    # the contact (62-65 deg) and are back to 10-14 deg by +0.6 s, none beyond 90. With the
    # ready-pose and back-home bonuses (v29e/f), the robot kept turning after the stroke and
    # had its back to the net at +0.6 s in every stroke (forehand 137 deg, backhand 135; v17a's
    # forehands stayed at 57; the backhand base without them 108).
    ft_, fy0_, fyk_ = (float(v) for v in face_s.split(","))
    if getattr(env, "_face_n", None) is None:
      env._face_n = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
      env._face_yaw = torch.full((env.num_envs,), float("nan"), device=env.device)
    env._face_n = torch.where(st.new_hit, torch.zeros_like(env._face_n), torch.where(env._face_n >= 0, env._face_n + 1, env._face_n))
    env._face_yaw = torch.where(st.new_hit, torch.full_like(env._face_yaw, float("nan")), env._face_yaw)
    due_y = env._face_n == int(round(ft_ / env.step_dt))
    if bool(due_y.any()):
      q_y = env.scene["robot"].data.root_link_quat_w
      yaw_y = torch.rad2deg(torch.atan2(2 * (q_y[:, 0] * q_y[:, 3] + q_y[:, 1] * q_y[:, 2]), 1 - 2 * (q_y[:, 2] ** 2 + q_y[:, 3] ** 2))).abs()
      env._face_yaw = torch.where(due_y, yaw_y, env._face_yaw)
    face_keep = torch.where(torch.isnan(env._face_yaw), torch.ones_like(env._face_yaw),
                            torch.exp(-(torch.nan_to_num(env._face_yaw, nan=0.0) - fy0_).clamp(min=0.0) / max(fyk_, 1e-6)))
    env._face_keep_now = face_keep
    form_keep = form_keep * face_keep
  form_only = form_keep
  style_keep = torch.ones_like(stance)
  if style_gate > 0.0:
    # The landing's payment scaled up by how human the stroke looked to the AMP discriminator:
    # 1 + style_gate * s, s the AMP reward averaged over the form window. A bonus, not a
    # discount: 1 - style_gate * (1 - s) pays the same for style (the slope is style_gate times
    # the landing either way) but can take the landing to zero, below a ball struck out that
    # still earns its forward speed in the air - and only the bonus lets style_gate grow. The algorithm
    # writes each step's AMP reward into env._amp_style (through extras["amp_style_sink"])
    # after the env has stepped, so this reads the previous transition's - one step late.
    # Style is then paid where the task is done: a stroke that lands is worth more the more it
    # looks like a player's, while one that does not land is free to look like anything.
    sty = getattr(env, "_amp_style", None)
    if sty is None or sty.shape[0] != env.num_envs:
      sty = torch.zeros(env.num_envs, device=env.device)
      env._amp_style = sty
    env.extras["amp_style_sink"] = sty
    ph = getattr(cmd, "swing_phase", None)
    if ph is not None:
      inside = ((ph >= form_window[0]) & (ph <= form_window[1])).float()
      st.style_sum = st.style_sum + sty * inside
      st.style_n = st.style_n + inside
    s_mean = torch.where(st.style_n > 0, st.style_sum / st.style_n.clamp(min=1.0), torch.zeros_like(stance))
    style_keep = 1.0 + style_gate * s_mean.clamp(min=0.0)
    form_keep = form_keep * style_keep
  pace_s = os.environ.get("ADAPT_RALLY_PACE")
  pace_bonus, pace_keep, air_k = None, 1.0, 1.0
  if pace_s:
    # ADAPT_RALLY_PACE = "lo,hi,std,bonus": the return's flight time from the contact to its landing,
    # asked per ball (cmd.target_pace, lo-hi s, an observation), paid on the landing:
    # bonus x exp(-((t - target) / std)^2). v41a's returns all flew 1.0-1.3 s (apex 2.0-2.9 m):
    # one drive. A slower, higher one gives the robot time for the next ball (fed when it lands).
    pv = [float(v) for v in pace_s.split(",")]
    n_p = getattr(st, "pace_n", None)
    if n_p is None:
      n_p = torch.full_like(st.hits, -1)
    st.pace_n = torch.where(st.new_hit, torch.zeros_like(n_p), torch.where(n_p >= 0, n_p + 1, n_p))
    t_fl = st.pace_n.float() * env.step_dt
    landed_p = st.new_land & (st.pace_n >= 0)
    st.flight_t = torch.where(landed_p, t_fl, getattr(st, "flight_t", torch.full_like(t_fl, float("nan"))))
    pay_p, val_p = landed_p, t_fl
    if os.environ.get("ADAPT_RALLY_PACE_SPEED"):
      # ADAPT_RALLY_PACE_SPEED=1: the asked value is the ball's speed toward the net as the contact ends
      # (m/s), judged then - on the step the stroke made it, not ~1.3 s later at the landing. With the
      # landing still paid near its target, a slower ball asked for has to go up to get there.
      pay_p, val_p = st.new_impulse, st.hit_out_vx
    if os.environ.get("ADAPT_RALLY_PACE_NETCLEAR"):
      # ADAPT_RALLY_PACE_NETCLEAR=1: the asked value is how high above the net the return passes (m, the
      # ball's centre over the net top where it crosses x = 0), judged as it crosses. With the landing
      # target asked too, the two fix the speed and the angle, and no pair of them is out of reach - a
      # speed asked alongside the depth was (fast to a short target: net 6.9% vs 1.1% deep, rm03pace).
      # A ball into the net never crosses and is not paid.
      from mjlab.tasks.rally.scene import NET_HEIGHT_CENTRE
      pp = getattr(st, "nc_prev_p", None)
      if pp is None:
        pp = ball_p.clone()
      cross = (st.hits > 0) & (pp[:, 0] < 0) & (ball_p[:, 0] >= 0) & ((ball_p[:, 0] - pp[:, 0]) < 1.0)
      fr = (-pp[:, 0] / (ball_p[:, 0] - pp[:, 0]).clamp(min=1e-6)).clamp(0.0, 1.0)
      zc = pp[:, 2] + fr * (ball_p[:, 2] - pp[:, 2])
      yc = pp[:, 1] + fr * (ball_p[:, 1] - pp[:, 1])
      net_hc = torch.where(yc.abs() <= 2.0, torch.full_like(zc, NET_HEIGHT_CENTRE), torch.full_like(zc, 1.02))
      st.nc_prev_p = ball_p.clone()
      st.net_clear = torch.where(cross, zc - net_hc, getattr(st, "net_clear", torch.full_like(zc, float("nan"))))
      pay_p, val_p = cross, zc - net_hc
    tgt_p = getattr(cmd, "target_pace", None)
    if tgt_p is not None:
      pace_r = torch.exp(-((val_p - tgt_p) / pv[2]).pow(2))
      pace_bonus = pv[3] * pay_p.float() * pace_r
      st.pace_err = torch.where(pay_p, val_p - tgt_p, getattr(st, "pace_err", torch.full_like(t_fl, float("nan"))))
      # ADAPT_RALLY_PACE_LAND = w: the landing pay keeps 1 - w + w x pace_r of the landing that set it.
      # As a bonus beside it (v54a 60, v54b 120) the pace was ignored: fast and slow asked both flew
      # 1.35 s, the safe drive's 120-180 for landing outweighing it.
      w_l = float(os.environ.get("ADAPT_RALLY_PACE_LAND", "0"))
      if w_l > 0:
        keep = getattr(st, "pace_keep", None)
        keep = torch.ones_like(t_fl) if keep is None else keep
        keep = torch.where(st.new_hit, torch.ones_like(keep), keep)
        st.pace_keep = torch.where(pay_p, 1.0 - w_l + w_l * pace_r, keep)
        pace_keep = st.pace_keep
      # ADAPT_RALLY_PACE_AIR = ref: the in-flight terms scaled by ref / asked, so a ball's flight pays
      # about the same whatever pace it was asked for (paid per step, a lob would earn more by flying longer).
      air_s = os.environ.get("ADAPT_RALLY_PACE_AIR")
      if air_s:
        air_k = float(air_s) / tgt_p.clamp(min=0.1)
      # ADAPT_RALLY_PACE_AIR_T = t: the in-flight terms paid only for the first t s after the contact, so
      # flying longer earns nothing more. Scaled by ref / asked instead (PACE_AIR), every extra step paid
      # most when asked fast: v54d flew 1.62 s asked 1.0 and 1.54 s asked 1.7.
      air_t = os.environ.get("ADAPT_RALLY_PACE_AIR_T")
      if air_t:
        air_k = air_k * ((st.pace_n >= 0) & (t_fl < float(air_t))).float()
  after = hit * (
    contact_weight
    + air_k * (~st.landed).float() *
    (2.0 * forward_speed + 6.0 * progress + aim_reward_weight * pred_r)
    + st.landed.float() * landing_scale * form_keep * pace_keep *
    ((8.0 + 4.0 * land_r) if land_mix is None else (land_mix[0] + land_mix[1] * land_r))
    + 2.0 * (land_err < close_enough).float()
  )
  # Hitting the ball twice voids the shot, and so does launching it out of
  # reach of any rally. ADAPT_RALLY_GATE_Z moves that ceiling (3 m): a return asked to fly 1.7 s
  # peaks near 4 m, and under 3 m lost ~0.9 s of the in-flight pay - v54a/v54b drifted to 1.35 s,
  # the longest flight that stays under it, and ignored the pace.
  gate_z = float(os.environ.get("ADAPT_RALLY_GATE_Z", "3.0"))
  gate = ((st.hits <= 1).float() * (ball_p[:, 2] < gate_z).float()
          * (~st.faulted).float())
  # Kept for measurement. Reasoning about a term's ceiling is not the same as
  # knowing what it pays, and twice now a term has been rewritten on the
  # strength of an argument that the numbers did not support.
  pre = (st.hits == 0).float()
  LAST_TERMS.clear()
  LAST_TERMS.update(
    stance=stance_weight * stance * pre,
    reach=reach * stance * pre,
    face=face_weight * face * pre,
    schedule=schedule_weight * on_schedule * pre,
    swing=swing_weight * swing * pre,
    aim=aim_weight * aim * pre,
    after=after * gate * (stance + 0.1),
    stance_error=(root_p[:, :2] - cmd.target_stance[:, :2]).norm(dim=-1),
  )
  if form_gate or style_gate > 0.0:
    # Set after the clear above, or it never reaches the episode log.
    LAST_TERMS["form_penalty"] = 1.0 - form_only
  if style_gate > 0.0:
    LAST_TERMS["style_keep"] = style_keep
  if _AMP_ON:
    env.extras["amp_gate"] = amp_gate_value(ball_p, racket_pos(env), getattr(cmd, "swing_phase", None))
    if _AMP_READY_AFTER is not None:
      # The ready channel's gate (rally_env_cfg, amp_ready_obs): past the swing's window after the contact,
      # until the next ball is fed and its clock restarts below zero. NaN (no timed ball) stays shut.
      ph_r = getattr(cmd, "swing_phase", None)
      env.extras["amp_ready_gate"] = (torch.zeros_like(ball_p[:, 0]) if ph_r is None
                                      else (ph_r > _AMP_READY_AFTER).float())
    amp_scale_now = None
    amp_adapt = os.environ.get("ADAPT_RALLY_AMP_ADAPT")
    if amp_adapt and hasattr(cmd, "stroke_backhand"):
      # ADAPT_RALLY_AMP_ADAPT = "cmin,cmax,landed_ref": each stroke's upper-body style weight rises
      # with its own landed rate (the per-stroke averages the adaptive share uses), from cmin while
      # it lands nothing to cmax once it lands landed_ref. A strong weight from the start
      # (0.2) kept the arm human but the backhand never learnt to land; a weak one (0.1) let it
      # learn, with a +50-75 degree wrist roll that set in as the landings came and did not leave.
      # Passed to the algorithm as a per-env multiple of ADAPT_RALLY_AMP_COEF.
      c0, c1, lref = (float(v) for v in amp_adapt.split(","))
      lr = getattr(env, "_stroke_landed", None)
      base = float(os.environ.get("ADAPT_RALLY_AMP_COEF", "0.3"))
      cs = []
      for k in (0, 1):
        f = 0.0 if lr is None else min(1.0, max(0.0, float(lr[k]) / max(lref, 1e-6)))
        cs.append(c0 + (c1 - c0) * f)
      env._amp_coef_now = cs
      bh = (cmd.stroke_backhand > 0.5).float()
      amp_scale_now = (cs[0] * (1.0 - bh) + cs[1] * bh) / max(base, 1e-6)
      env.extras["amp_scale"] = amp_scale_now
    stroke_s = os.environ.get("ADAPT_RALLY_AMP_STROKE_SCALE")
    if stroke_s and hasattr(cmd, "stroke_backhand"):
      # ADAPT_RALLY_AMP_STROKE_SCALE = "fh,bh": the upper-body style weight per stroke, as a multiple
      # of ADAPT_RALLY_AMP_COEF. The distilled student's forehand (from a teacher already shaped by
      # a forehand-only discriminator) lost its landings as the mixed discriminator's weight rose
      # (v23a first ball 88% at ramp 0.3 -> 60% at 0.8) while the backhand held.
      f_, b_ = (float(v) for v in stroke_s.split(","))
      bh2 = (cmd.stroke_backhand > 0.5).float()
      ss = f_ * (1.0 - bh2) + b_ * bh2
      amp_scale_now = ss if amp_scale_now is None else amp_scale_now * ss
      env.extras["amp_scale"] = amp_scale_now
    if getattr(env, "_stroke_landed", None) is not None:
      env.extras["stroke_landed"] = env._stroke_landed
    ramp_s = os.environ.get("ADAPT_RALLY_AMP_RAMP")
    if ramp_s:
      # ADAPT_RALLY_AMP_RAMP = "delay_steps,ramp_steps": both style rewards (upper and legs) paid at
      # 0 until delay, then rising linearly to full; the discriminators keep training on the same
      # frames throughout. A student distilled from two teachers met a discriminator that had
      # never seen its forehand: with any style weight (0.1 or 0.2) the forehand was gone within
      # ~10 updates of the actor being unfrozen, and with none it held (AMP ablation, v19).
      d0, d1 = (float(v) for v in ramp_s.split(","))
      r_ = min(1.0, max(0.0, (float(env.common_step_counter) - d0) / max(d1, 1.0)))
      env._amp_ramp_now = r_
      one = torch.ones_like(ball_p[:, 0])
      env.extras["amp_scale"] = (one if amp_scale_now is None else amp_scale_now) * r_
      legs_s = os.environ.get("ADAPT_RALLY_AMP_LEGS_STROKE_SCALE")
      if legs_s and hasattr(cmd, "stroke_backhand"):
        # The legs' style weight per stroke ("fh,bh"), as ADAPT_RALLY_AMP_STROKE_SCALE for the upper.
        lf, lb = (float(v) for v in legs_s.split(","))
        bh3 = (cmd.stroke_backhand > 0.5).float()
        env.extras["amp_legs_scale"] = (lf * (1.0 - bh3) + lb * bh3) * r_
      else:
        env.extras["amp_legs_scale"] = one * r_
    if _AMP_LEGS_GATE_HI is not None:
      # The legs' discriminator watches the whole approach, from the episode's start to this
      # long after the contact: a quarter of v9f's running came before the swing's window opened.
      ph_l = getattr(cmd, "swing_phase", None)
      env.extras["amp_legs_gate"] = (torch.ones_like(ball_p[:, 0]) if ph_l is None
                                     else (torch.nan_to_num(ph_l, nan=-10.0) <= _AMP_LEGS_GATE_HI).float())
      if os.environ.get("ADAPT_RALLY_GOAL_BASE") and os.environ.get("ADAPT_RALLY_GOAL_BASE_LEGS_AMP", "1") == "0":
        # A rally grown from a goal policy (goal_base.py): the legs' discriminator (rally footwork)
        # does not judge the goal policy's run, which the dual teacher keeps instead.
        from mjlab.tasks.rally.goal_base import teacher_phase
        env.extras["amp_legs_gate"] = env.extras["amp_legs_gate"] * (1.0 - teacher_phase(env).squeeze(-1))
  # The contact itself, paid once and by how the racket met the ball. contact_weight is paid
  # on every step after the first touch for as long as the point lasts, so a ball met with
  # the racket drawn back and left to dribble earned it longest - which is what the policy
  # learnt: racket at 2.6 m/s against the references' 11.8 at contact, moving away from the
  # net, the ball going forward 1% of the time. Run with contact_weight 0 and this instead.
  once = contact_once_weight * st.new_hit.float() * (st.hit_racket_vx / contact_speed_ref).clamp(0.0, 1.0)
  if contact_impulse:
    # Judged by the ball instead of the racket, and up to 10 m/s instead of 4: at 4 a tap was
    # paid as much as the references' 11.8 m/s stroke. A block earns nothing here; it is still
    # paid for the ball it returns by the terms after the contact.
    once = contact_once_weight * st.new_impulse.float() * (st.hit_v_eff / impulse_speed_ref).clamp(0.0, 1.0)
  LAST_TERMS["contact_once"] = once
  # On time and on target, paid once: at the first contact if it comes before the ball is due,
  # else on the step the ball is due - by how close the racket is to the ball then and how fast
  # it is going toward the net. A miss is told by how much, which nothing else said (the contact
  # terms pay nothing until the ball is touched), and a racket parked on the ball's path earns
  # only the closeness half. It replaces schedule, which paid every step for having the racket
  # at the predicted contact: 27-30 of an episode's ~40, falling with racket speed (r -0.34), and
  # stopping at the contact - so a miss out-earned a hit (0.79 against 0.68 at model_2750).
  aim_once = torch.zeros_like(once)
  if aim_once_weight > 0 and getattr(cmd, "swing_phase", None) is not None:
    phase = cmd.swing_phase
    dt = env.step_dt
    hit_event = st.new_hit & (phase < dt)
    miss_event = (phase >= 0) & (phase < dt) & (st.hits == 0)
    d = (ball_p - racket_p).norm(dim=-1)
    fwd_now = (st.racket_vel[:, 0] / impulse_speed_ref).clamp(0.0, 1.0)
    if aim_once_wrist_ref is not None:
      # The arm's own speed, up to the wrist, not the racket's: turning the wrist adds nothing
      # here. At v7c the racket met the ball at 12.5 m/s (references 11.8) with the wrist's
      # centre moving at 1.7 m/s against the references' 4.2 - the speed was the wrist's.
      robot = env.scene["robot"]
      wb = robot.body_names.index("right_wrist_roll_link")
      fwd_now = (robot.data.body_link_lin_vel_w[:, wb, 0] / aim_once_wrist_ref).clamp(0.0, 1.0)
    if aim_once_ball_ref is not None:
      # The ball's speed toward the net as it leaves the racket - the stroke's result, which no
      # turn of the body or the wrist can fake. With the arm driven directly, the wrist's
      # centre still went backward at the contact in swings (v8c/v8d), so a swing was paid the
      # floor like a block (1.02 against 0.91 an episode) and lost to the AMP reward's
      # preference for the still arm. Blocks send the ball at ~3 m/s.
      fwd_now = (ball_v[:, 0] / aim_once_ball_ref).clamp(0.0, 1.0)
    # A hit is worth more than a near miss: at equal pay a fast swing 10 cm from the ball earned
    # 89% of a hit, missing carries none of a touch's risks, and v4b drifted from 35% of balls
    # touched to 19% (going forward 32% -> 5%) while aim_once rose 4.4 -> 5.8. Scaling the hit
    # up (aim_once_hit_scale) rather than the miss down (aim_once_miss_scale) keeps the miss's
    # signal whole - where hits are 1% of episodes it is most of what there is to learn from,
    # and with misses at a quarter the bounced run's swings went quiet.
    scale = aim_once_hit_scale * hit_event.float() + aim_once_miss_scale * miss_event.float()
    # A miss's swing counts only up to aim_once_miss_speed: past that, a faster swing is paid
    # only if it hits. Scaled to 10 m/s for misses too, v4b and v4c traded hits for faster
    # misses - aim_once 8.4 -> 11.4 while touches fell 26% -> 16% and forward balls 12% -> 2.5%.
    if aim_once_miss_speed is not None:
      if aim_once_miss_speed <= 0.0:
        # Distance alone, swing or no swing. Every other signal about the ball - reach, face,
        # this payment - needed a swing, so a policy that had stopped swinging at a kind of
        # ball (v6c, at bounced balls: 1.75 m/s at most in the last 0.3 s, the racket 1.2 m
        # off) was told nothing about it by anything; the hit's fourfold scale keeps meeting
        # the ball without a stroke the poorer choice.
        fwd_miss = torch.ones_like(d)
      elif aim_once_miss_swung_steps > 0:
        # Paid on distance alone, if the racket swung (toward the net at aim_once_miss_speed)
        # in the last few steps. Read at the instant, a swing that came early had slowed or
        # turned back by the time the ball was due and was paid ~0 however close it went:
        # bounced balls, missed by 0.57 m 0.14 s late, earned 0.19 an episode against the
        # direct balls' 15.6, and nothing about which way to go.
        recent = st.racket_vx_hist[:, -aim_once_miss_swung_steps:].max(dim=1).values
        fwd_miss = (recent >= aim_once_miss_speed).float()
      else:
        fwd_miss = (st.racket_vel[:, 0] / aim_once_miss_speed).clamp(0.0, 1.0)
      fwd_now = torch.where(miss_event, fwd_miss, fwd_now)
    # A miss is judged on a wider scale than a touch: at 0.3 m the bounced balls, missed by
    # 0.57 m at the median, were paid exp(-3.6) = 0.03 of it and told nothing about which way.
    miss_std = aim_once_miss_std or aim_once_std
    if aim_once_miss_std_schedule is not None:
      # Wide while the racket is still a metre from the ball, narrowing as it learns to get
      # there: at 0.3 m a from-scratch policy (racket 0.85-1.06 m off when the ball was due)
      # was paid exp(-8) of a miss and learnt to stand still instead; at 0.3 m in the end, a
      # near miss is judged as finely as before.
      s0, s1, n_steps = aim_once_miss_std_schedule
      frac = min(1.0, float(env.common_step_counter) / max(n_steps, 1))
      miss_std = s0 + (s1 - s0) * frac
    if aim_once_late > 0.0:
      # A contact up to aim_once_late after the due moment is a hit, judged by the arm's speed
      # at that contact; a miss is paid at the window's end on the closest the racket came.
      # Judged at the due step alone, v8b met 99% of balls 74 ms late (p10 53 ms): the miss
      # payment came first (28 of the 40 a contact, on distance with no swing asked), the ball
      # was then blocked with the racket going backward at 0.84 m/s, and nothing paid a swing -
      # touched 97%, swinging 36% -> 2%, nothing landed. A hit is never paid less than the
      # best miss (hit floor miss_scale / hit_scale of the speed factor), so reaching the ball
      # never loses to stopping short of it.
      near = phase >= -aim_once_late
      st.aim_min_d = torch.where(near, torch.minimum(st.aim_min_d, d), st.aim_min_d)
      hit_event = st.new_hit & (phase < aim_once_late) & ~st.aim_paid
      miss_event = (phase >= aim_once_late) & (phase < aim_once_late + dt) & (st.hits == 0) & ~st.aim_paid
      st.aim_paid = st.aim_paid | hit_event | miss_event
      floor = aim_once_miss_scale / max(aim_once_hit_scale, 1e-6)
      fwd_hit = torch.where(hit_event, fwd_now.clamp(min=floor), fwd_now)
      if aim_once_miss_speed is not None and aim_once_miss_speed > 0.0 and aim_once_miss_swung_steps > 0:
        # A miss at the window's end paid on distance only if the racket swung toward the net at
        # aim_once_miss_speed in the last aim_once_miss_swung_steps: without this, the late
        # window's miss read the ball's own speed (toward the robot, clamped to 0) and paid nothing.
        recent_late = st.racket_vx_hist[:, -aim_once_miss_swung_steps:].max(dim=1).values
        fwd_late_miss = (recent_late >= aim_once_miss_speed).float()
        # ADAPT_RALLY_AIM_ONCE_MISS_NOSWING = share a miss without that swing still gets (0: none).
        # With none, a from-scratch backhand (v32d) had nothing pulling the racket toward the ball
        # and never touched it; with all of it, a racket parked on the ball's path is paid the same
        # as one swung past it, and backhands settled on blocking.
        noswing = float(os.environ.get("ADAPT_RALLY_AIM_ONCE_MISS_NOSWING", "0"))
        fwd_late_miss = noswing + (1.0 - noswing) * fwd_late_miss
      else:
        fwd_late_miss = torch.ones_like(d) if aim_once_miss_speed is not None and aim_once_miss_speed <= 0.0 else fwd_now
      fwd_now = torch.where(miss_event, fwd_late_miss, fwd_hit)
      d = torch.where(miss_event, st.aim_min_d, d)
      scale = aim_once_hit_scale * hit_event.float() + aim_once_miss_scale * miss_event.float()
    std = torch.where(miss_event, torch.full_like(d, miss_std), torch.full_like(d, aim_once_std))
    aim_once = aim_once_weight * scale * torch.exp(-(d / std).pow(2)) * fwd_now
  LAST_TERMS["aim_once"] = aim_once
  # The pelvis's own turn at the contact, paid once. The references unwind it at 3.0 rad/s at
  # the hand's peak (p10 1.4, p90 4.5); v7g met the ball turning at 1.34 and took the speed
  # from the arm instead - the pelvis's turn gave it 2% of the racket's speed against the
  # players' 19%. The wrist's angular speed about that axis does not separate the two (9.7
  # against 10.6 rad/s): a turning arm makes it as well as a turning body.
  turn_once = torch.zeros_like(once)
  if turn_once_weight > 0:
    yaw_rate = env.scene["robot"].data.root_link_ang_vel_w[:, 2]
    # A backhand unwinds the other way: the pelvis turns clockwise into it.
    bh = getattr(cmd, "stroke_backhand", None)
    if bh is not None:
      yaw_rate = yaw_rate * (1.0 - 2.0 * bh)
    turn_once = turn_once_weight * st.new_hit.float() * (yaw_rate / turn_once_ref).clamp(0.0, 1.0)
    if turn_once_racket_ref is not None:
      # Paid only as far as the racket goes toward the net. With the arm driven directly, v8c
      # turned the pelvis forward at the contact (-0.99 -> +0.48 rad/s, iterations 750 -> 1000)
      # while the arm turned the racket back against it (+0.79 -> -1.62 m/s toward the net;
      # corr -0.31) - a block that collected the turn, swinging contacts 32% -> 1%.
      turn_once = turn_once * (st.racket_vel[:, 0] / turn_once_racket_ref).clamp(0.0, 1.0)
  LAST_TERMS["turn_once"] = turn_once
  if stance_after_contact:
    LAST_TERMS["stance"] = stance_always
  if bh_side_min is not None:
    # A backhand met on the wrong side pays nothing for the stroke: at the first contact, the
    # ball must be at least bh_side_min to the left of the pelvis (its heading frame; the
    # players' backhands: +0.33 m at the median, p10 -0.10). v14a stood 1 m left of the stance
    # target, took backhand balls on its forehand side and touched 55-63% of them - 99% into
    # the net - paid for each touch.
    bh_s = getattr(cmd, "stroke_backhand", None)
    if bh_s is not None:
      robot_s = env.scene["robot"]
      q_s = robot_s.data.root_link_quat_w
      yaw_s = torch.atan2(2 * (q_s[:, 0] * q_s[:, 3] + q_s[:, 1] * q_s[:, 2]), 1 - 2 * (q_s[:, 2] ** 2 + q_s[:, 3] ** 2))
      d_s = ball_p[:, :2] - root_p[:, :2]
      left_s = -torch.sin(yaw_s) * d_s[:, 0] + torch.cos(yaw_s) * d_s[:, 1]
      wrong = st.new_hit & (bh_s > 0.5) & (left_s < bh_side_min)
      st.side_ok = st.side_ok & ~wrong
      ok_s = st.side_ok.float()
      after = after * ok_s
      once = once * ok_s
      aim_once = aim_once * ok_s
      turn_once = turn_once * ok_s
  early_s = os.environ.get("ADAPT_RALLY_EARLY_ARRIVE")
  if early_s:
    # ADAPT_RALLY_EARLY_ARRIVE = "bonus,ref_s,tol_m": once per ball, when the robot first comes
    # within tol_m of the stance before the ball is due: bonus x min(1, time to spare / ref_s).
    # With a generous time budget (ADAPT_RALLY_COURT_FEED_SPEED) there is no need to sprint, and
    # this still makes setting up early worth more than arriving at the last moment - but no more
    # than ref_s early, so sprinting earns nothing. v23e's falls were runs to the next ball at a
    # median 1.7 m/s, and simply giving more time (v23f) did not slow them down.
    eb, eref, etol = (float(v) for v in early_s.split(","))
    ph_e = getattr(cmd, "swing_phase", None)
    if ph_e is not None:
      if getattr(env, "_arr_done", None) is None:
        env._arr_done = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env._arr_key = torch.full((env.num_envs,), float("nan"), device=env.device)
      key = cmd.swing_t_arrive
      newball = ~torch.isclose(torch.nan_to_num(key, nan=-1.0), torch.nan_to_num(env._arr_key, nan=-2.0))
      env._arr_done = env._arr_done & ~newball
      env._arr_key = key.clone()
      spare = (-torch.nan_to_num(ph_e, nan=1.0)).clamp(min=0.0)
      hit_now = (stance_err < etol) & (spare > 0) & ~env._arr_done & (st.hits == 0)
      before = before + eb * hit_now.float() * (spare / max(eref, 1e-6)).clamp(max=1.0)
      env._arr_done = env._arr_done | hit_now
  ready_pay = torch.zeros_like(stance)
  ready_s = os.environ.get("ADAPT_RALLY_READY")
  if ready_s:
    # ADAPT_RALLY_READY = "bonus,t_s,d0,k": back to a ready pose after the stroke. t_s after the
    # first contact, the upper body (both arms and the waist, 17 joints) is compared with the
    # players' 1.0 s before their contact - where forehands and backhands share one pose (mean
    # gap 0.43 rad against a spread of 0.64-0.68 within each; by the contact 1.45), hands
    # together on the racket, pelvis 0.69 m. Once the ball has landed and the pose was measured:
    # bonus x exp(-max(0, d - d0) / k), d the distance (rad) to the nearest player's. The players
    # come back toward it by +0.8 s (gap 0.77). v28b finished its backhands upright with the
    # arm over the face and fell at the switches (fore->back 6.2%, back->fore 6.9% before the
    # next contact, back->back 1.6%). On the landing only: missing never becomes the better choice.
    rb_, rt_, rd0_, rk_ = (float(v) for v in ready_s.split(","))
    refs_r, ridx_r = _ready_refs(env)
    st.rdy_n = torch.where(st.new_hit, torch.zeros_like(st.rdy_n), torch.where(st.rdy_n >= 0, st.rdy_n + 1, st.rdy_n))
    due_r = st.rdy_n == int(round(rt_ / env.step_dt))
    if bool(due_r.any()):
      q_r = env.scene["robot"].data.joint_pos[:, ridx_r]
      d_r = (q_r.unsqueeze(1) - refs_r.unsqueeze(0)).norm(dim=-1).min(dim=1).values
      st.rdy_d = torch.where(due_r, d_r, st.rdy_d)
    pay_r = st.landed & ~torch.isnan(st.rdy_d) & ~st.rdy_paid
    ready_pay = rb_ * pay_r.float() * torch.exp(-(torch.nan_to_num(st.rdy_d, nan=0.0) - rd0_).clamp(min=0.0) / max(rk_, 1e-6))
    st.rdy_paid = st.rdy_paid | pay_r
  home_s = os.environ.get("ADAPT_RALLY_HOME")
  if home_s:
    # ADAPT_RALLY_HOME = "bonus,t_s,r0,k": back toward where the episode started (env._home_xy, the
    # spawn spot near the baseline, around which the court feed places the later balls) t_s after
    # the first contact - by when, in a rally, the next ball is about to be struck back (the
    # point ends 1.0-1.4 s after the contact). Once the ball has landed and the position was
    # measured: bonus x exp(-max(0, d - r0) / k), d the pelvis's distance (m). On the landing
    # only, as ADAPT_RALLY_READY, whose step counter it shares (rdy_n).
    # With a fifth value R ("bonus,t_s,r0,k,R") it is judged by how far the robot came back from
    # where it struck the ball instead: the target is max(r0, d at the contact - R), so a ball
    # taken 2 m out pays in full for coming back R, as one taken at the spawn spot does for
    # staying there. Judged by the distance alone, v29a (1999) earned it by striking near the
    # spawn spot - it came back -0.05 to -0.31 m on average, drifting further - and landed 60%
    # of its first balls against v17a's 81% at the same point.
    hv_ = [float(v) for v in home_s.split(",")]
    hb_, ht_, hr0_, hk_ = hv_[:4]
    hR_ = hv_[4] if len(hv_) > 4 else None
    if not ready_s:
      st.rdy_n = torch.where(st.new_hit, torch.zeros_like(st.rdy_n), torch.where(st.rdy_n >= 0, st.rdy_n + 1, st.rdy_n))
    home_xy = getattr(env, "_home_xy", None)
    if home_xy is not None:
      due_h = st.rdy_n == int(round(ht_ / env.step_dt))
      pel = env.scene["robot"].data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
      dist_h = (pel - home_xy).norm(dim=-1)
      st.home_hit = torch.where(st.new_hit, dist_h, st.home_hit)
      st.home_d = torch.where(due_h, dist_h, st.home_d)
      pay_h = st.landed & ~torch.isnan(st.home_d) & ~st.home_paid
      target_h = torch.full_like(dist_h, hr0_)
      if hR_ is not None:
        target_h = torch.maximum(target_h, torch.nan_to_num(st.home_hit, nan=0.0) - hR_)
      ready_pay = ready_pay + hb_ * pay_h.float() * torch.exp(-(torch.nan_to_num(st.home_d, nan=0.0) - target_h).clamp(min=0.0) / max(hk_, 1e-6))
      st.home_paid = st.home_paid | pay_h
  if stance_due_bonus > 0.0:
    # Being where the player stood, at the moment the ball is due: once per ball, at a 0.3 m
    # scale. Both strokes; for the backhand the target is what puts the ball on the left.
    ph_d = getattr(cmd, "swing_phase", None)
    if ph_d is not None:
      due_d = ((ph_d >= 0) & (ph_d < env.step_dt)).float()
      before = before + stance_due_bonus * due_d * torch.exp(-(stance_err / 0.3).pow(2))
  _log_episode_terms(cmd, st, gate * (stance + 0.1))
  if run_only:
    # Stage 1 of the footwork (run there first, hit later): only getting to where the player
    # stood for the stroke, on time, counts. The ball is still fed - it sets the clock and the
    # discriminators' gates - but nothing pays for meeting it. The standing term at run_weight
    # (a fifth of it until stance_early_until, if so set), and once, at the due moment,
    # run_arrive_bonus x closeness at a 0.3 m scale. Both before the 0.02 s step scaling the
    # manager applies and the AMP rewards do not get: at 10 and 200 an episode's task comes to
    # ~20, beside ~24 of AMP (0.1 upper, 0.3 legs at ~0.6 a step). Learnt with the hitting at once and from
    # scratch (v10a), the legs looked like a player's but never went to the ball (stance error
    # ~0.95 m over 6000 iterations); learnt after the hitting (v9f-h), they kept a 60 cm stance.
    ph_r = getattr(cmd, "swing_phase", None)
    run = run_weight * stance
    if ph_r is not None:
      early_r = (ph_r < stance_early_until).float() * (1.0 - stance_early_scale)
      run = run * (1.0 - early_r)
      due_r = (ph_r >= 0) & (ph_r < env.step_dt)
      run = run + run_arrive_bonus * due_r.float() * torch.exp(-(stance_err / 0.3).pow(2))
    return run
  post_stance = stance
  if os.environ.get("ADAPT_RALLY_STANCE_AT_HIT", "0") == "1":
    # The contact and everything after it scaled by where the robot stood when it struck, not by
    # where it stands on each step after. Scaled every step, the landing's payment - most of an
    # episode's reward - fell to 65% for half a metre moved after the stroke and to 17% for a
    # metre, until the point ended: the robots did not step back toward the middle (-0.02 to
    # -0.31 m), a back-home bonus could not move them, and the massless racket was swung back
    # against the body's momentum to stay put.
    st.stance_hit = torch.where(st.new_hit, stance, st.stance_hit)
    post_stance = torch.where(st.hits > 0, st.stance_hit, stance)
  if pace_bonus is not None:
    ready_pay = ready_pay + pace_bonus
  return before + (after + once + aim_once + turn_once) * gate * (post_stance + 0.1) + ready_pay * gate


def rally_pace_obs(env, command_name: str = "rally") -> torch.Tensor:
  """The return's flight time asked for (ADAPT_RALLY_PACE), s."""
  cmd = env.command_manager.get_term(command_name)
  tp = getattr(cmd, "target_pace", None)
  if tp is None:
    lo, hi = (float(x) for x in os.environ["ADAPT_RALLY_PACE"].split(",")[:2])
    return torch.full((env.num_envs, 1), 0.5 * (lo + hi), device=env.device)
  return tp.unsqueeze(-1)


def _log_episode_terms(cmd, st, post_scale: torch.Tensor) -> None:
  """Per-episode sums of every rally reward term, and how the first contact went, as command
  metrics: the command manager logs each metric's mean over the episodes that end and zeroes
  it, so these reach the logger as Metrics/rally/rew_* and Metrics/rally/out_* without the
  single "rally" total hiding which term is paying."""
  m = cmd.metrics
  for k in ("stance", "reach", "face", "schedule", "after", "contact_once", "aim_once", "turn_once"):
    v = LAST_TERMS.get(k)
    if v is None:
      continue
    if k in ("contact_once", "aim_once", "turn_once"):
      v = v * post_scale  # as they enter the reward
    key = f"rew_{k}"
    if key not in m:
      m[key] = torch.zeros_like(v)
    m[key] += v
  outcomes = {
    "out_touched": (st.hits > 0).float(),
    "out_touched_swinging": ((st.hits > 0) & (st.hit_racket_vx > 1.0)).float(),
    "out_ball_forward": st.went_forward.float(),
    "out_landed_in": st.landed.float(),
    # ADAPT_RALLY_PACE: |flight time - asked| on the landings (0 elsewhere): divide by out_landed_in.
    "out_pace_err": (torch.nan_to_num(getattr(st, "pace_err", torch.zeros_like(st.landed, dtype=torch.float)), nan=0.0).abs()
                     * st.landed.float()),
    # The bounced share, and how the bounced balls went (divide by the share for the rate).
    "out_bounce_share": cmd.ball_bounce_feed.float(),
    "out_touched_swinging_bounced": ((st.hits > 0) & (st.hit_racket_vx > 1.0) & cmd.ball_bounce_feed).float(),
    # Per contact, divide by out_touched: the racket's speed toward the net, the ball's side of the
    # pelvis (left +), and the ball's speed toward the net as it leaves; and the share that crossed.
    "out_hit_racket_vx": st.hit_racket_vx * (st.hits > 0).float(),
    "out_hit_left": st.hit_left * (st.hits > 0).float(),
    "out_hit_ball_vx": st.hit_out_vx * (st.hits > 0).float(),
    "out_crossed_net": st.crossed.float(),
  }
  if getattr(cmd, "_run_fast", None) is not None:
    # Frames over 1.5 m/s, and of those running forward (within 30 degrees of the heading):
    # out_run_fast_fwd / out_run_fast is the forward share (the players 56-94%).
    outcomes["out_run_fast"] = cmd._run_fast.clone()
    outcomes["out_run_fast_fwd"] = cmd._run_fwd.clone()
  if getattr(cmd._env, "_switch_p_now", None) is not None:
    one_s = torch.ones_like(st.landed, dtype=torch.float)
    outcomes["switch_p"] = one_s * cmd._env._switch_p_now
    sr = getattr(cmd._env, "_switch_rate", None)
    if sr is not None:
      outcomes["landed_same_stroke"] = one_s * float(sr[0])
      outcomes["landed_switched_stroke"] = one_s * float(sr[1])
  if getattr(cmd._env, "_amp_ramp_now", None) is not None:
    outcomes["amp_ramp"] = torch.ones_like(st.landed, dtype=torch.float) * cmd._env._amp_ramp_now
  if getattr(cmd._env, "_amp_coef_now", None) is not None:
    one = torch.ones_like(st.landed, dtype=torch.float)
    outcomes["amp_coef_fh"] = one * cmd._env._amp_coef_now[0]
    outcomes["amp_coef_bh"] = one * cmd._env._amp_coef_now[1]
  if getattr(cmd._env, "_fh_share_now", None) is not None:
    outcomes["fh_share"] = torch.ones_like(st.landed, dtype=torch.float) * cmd._env._fh_share_now
  fr = getattr(cmd._env, "_frontier", None)
  if fr is not None:
    one = torch.ones_like(st.landed, dtype=torch.float)
    moved, clip = fr.rates()
    outcomes["fr_radius"] = one * fr.radius
    outcomes["fr_edge_p"] = one * (0.0 if fr.edge_p != fr.edge_p else fr.edge_p)
    outcomes["fr_landed_moved"] = one * (0.0 if moved != moved else moved)
    outcomes["fr_landed_clip"] = one * (0.0 if clip != clip else clip)
    outcomes["fr_loss"] = one * (0.0 if fr.loss != fr.loss else fr.loss)
  pts = getattr(cmd, "_pts", None)
  if pts is not None:
    # Over every point of the episode, not just the one in play when it ends (a rally's earlier
    # points are cleared from the state as the next ball comes): the finished points plus this one.
    bh = (getattr(cmd, "stroke_backhand", torch.zeros_like(st.landed, dtype=torch.float)) > 0.5).float().unsqueeze(1)
    cur = torch.stack([torch.ones_like(st.landed, dtype=torch.float), (st.hits > 0).float(), st.landed.float(), st.crossed.float()], 1)
    tot = pts + torch.cat([cur * (1 - bh), cur * bh], 1)
    allp = tot[:, :4] + tot[:, 4:]
    outcomes["out_pt_touched"] = allp[:, 1] / allp[:, 0]
    outcomes["out_pt_landed"] = allp[:, 2] / allp[:, 0]
    outcomes["out_pt_crossed"] = allp[:, 3] / allp[:, 0]
    # Counts per episode, by stroke: divide landed (or touched) by points for the stroke's rate.
    for j, nm in enumerate(("points", "touched", "landed")):
      outcomes[f"out_fh_{nm}"] = tot[:, j]
      outcomes[f"out_bh_{nm}"] = tot[:, 4 + j]
  fp = LAST_TERMS.get("form_penalty")
  if fp is not None:
    # The stroke's form penalty, recorded on the episodes that landed (0 elsewhere): divide by
    # out_landed_in for its mean over landings.
    outcomes["out_form_penalty_landed"] = fp * st.landed.float()
  ak = getattr(cmd._env, "_bh_arm_keep_now", None)
  if ak is not None:
    # The backhand arm factor on the landings (0 elsewhere): divide by out_landed_in.
    outcomes["out_bh_arm_keep_landed"] = ak * st.landed.float()
  flk = getattr(cmd._env, "_fol_keep_now", None)
  if flk is not None:
    # The follow-through factor on the landings (0 elsewhere): divide by out_landed_in.
    outcomes["out_follow_keep_landed"] = flk * st.landed.float()
  fck = getattr(cmd._env, "_face_keep_now", None)
  if fck is not None:
    # The facing factor on the landings (0 elsewhere): divide by out_landed_in.
    outcomes["out_face_keep_landed"] = fck * st.landed.float()
  fk = getattr(cmd._env, "_bh_fin_keep_now", None)
  if fk is not None:
    # The backhand finish factor on the landings (0 elsewhere): divide by out_landed_in.
    outcomes["out_bh_fin_keep_landed"] = fk * st.landed.float()
  sk = LAST_TERMS.get("style_keep")
  if sk is not None:
    # The style bonus factor (1 + gate * s) on the landings (0 elsewhere): divide by out_landed_in.
    outcomes["out_style_keep_landed"] = sk * st.landed.float()
  if os.environ.get("ADAPT_RALLY_READY"):
    # The ready-pose distance (rad) of the point in play when measured (0 elsewhere): divide by
    # out_ready_measured for its mean.
    meas = ~torch.isnan(st.rdy_d)
    outcomes["out_ready_measured"] = meas.float()
    outcomes["out_ready_d"] = torch.nan_to_num(st.rdy_d, nan=0.0)
  if os.environ.get("ADAPT_RALLY_HOME"):
    # The distance to the spawn spot when measured (0 elsewhere): divide by out_home_measured.
    outcomes["out_home_measured"] = (~torch.isnan(st.home_d)).float()
    outcomes["out_home_d"] = torch.nan_to_num(st.home_d, nan=0.0)
    # How far it came back from where it struck the ball (m; 0 where not measured).
    outcomes["out_home_back"] = torch.nan_to_num(st.home_hit - st.home_d, nan=0.0)
  for k, v in outcomes.items():
    m[k] = v


ARM_POSE_JOINTS = ("waist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
                   "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
                   "right_wrist_pitch_joint", "right_wrist_yaw_joint")


def arm_pose_prior(env, refs: str, scale: float = 1.5, window: tuple[float, float] = (-1.0, 0.8),
                   command_name: str = "rally") -> torch.Tensor:
  """How close the swinging arm and the trunk's turn are to some player's, at the same moment.

  The right arm's joints and the waist's yaw, against the judged reference swings at the same
  time from contact (swing_phase), as a whole: exp(-d / scale^2), d the squared distance (rad^2)
  to the nearest reference. A combination, not joint by joint - v7f held the shoulder rotated
  ~70 degrees the other way and undid it with the forearm (wrist roll ~60 degrees opposite),
  each joint at the edge of its human range and the racket face where a player's is, the elbow
  pointing the wrong way. Nearest, not mean, so any player's way of swinging counts. Zero outside
  the window around the contact.
  """
  key = "_arm_pose_table"
  tab = getattr(env, key, None)
  dt = env.step_dt
  lo, hi = window
  if tab is None:
    import glob as _glob
    import numpy as _np
    robot = env.scene["robot"]
    ids = [robot.joint_names.index(j) for j in ARM_POSE_JOINTS]
    n_bins = int(round((hi - lo) / dt)) + 1
    files = sorted(_glob.glob(refs + "/*.npz"))
    table = _np.full((n_bins, len(files), len(ARM_POSE_JOINTS)), _np.nan, dtype=_np.float32)
    for r, f in enumerate(files):
      z = _np.load(f); k = int(z["peak_index"]); fps = float(z["fps"]); jn = [str(x) for x in z["joint_names"]]
      cols = [jn.index(j) for j in ARM_POSE_JOINTS]
      for b in range(n_bins):
        frame = k + int(round((lo + b * dt) * fps))
        if 0 <= frame < len(z["joint_pos"]):
          table[b, r] = z["joint_pos"][frame, cols]
    tab = (torch.tensor(table, device=env.device), torch.tensor(ids, device=env.device))
    setattr(env, key, tab)
  table, ids = tab
  phase = env.command_manager.get_term(command_name).swing_phase
  inside = (phase >= lo) & (phase <= hi)
  b = ((torch.nan_to_num(phase, nan=lo) - lo) / dt).round().long().clamp(0, table.shape[0] - 1)
  q = env.scene["robot"].data.joint_pos[:, ids]
  ref = table[b]                                        # (n, refs, joints)
  d = (ref - q.unsqueeze(1)).pow(2).sum(-1)             # (n, refs)
  d = torch.where(torch.isnan(d), torch.full_like(d, 1e6), d).min(dim=1).values
  return torch.exp(-d / scale ** 2) * inside.float()


def _ramp(env, ramp: tuple[int, int] | None) -> float:
  """0 before ramp[0] env steps, 1 after ramp[1], linear between: for a cost that must not
  speak before there is a stroke to shape. From scratch the task pays almost nothing for its
  first thousand iterations, and v8's acceleration and load costs, at twice and half of it,
  taught the policy to keep still (touches 4.1% -> 0.3% by iteration 400)."""
  if ramp is None:
    return 1.0
  a, b = ramp
  return min(1.0, max(0.0, (float(env.common_step_counter) - a) / max(b - a, 1)))


def foot_rhythm(env, ref: str, phase_window: tuple[float, float] = (-1.0, 0.0),
                command_name: str = "rally", still_energy: float | None = None) -> torch.Tensor:
  """How close the feet's rhythm over the last second is to the players': 1 - TV distance.

  Both feet's (ankle-roll bodies') linear velocity over the last 50 control steps, 6 channels,
  each detrended, Hann-windowed and Fourier-transformed; the power summed over channels into
  the bands of ``ref`` (tools/build_foot_rhythm_ref.py, which does the same on the reference
  swings), turned into shares, and compared with the players' mean shares. A player scores
  0.91 at the median. v9b's feet put 83% of their power above 3 Hz (5-8 Hz the most, in
  place) against the players' 16% - small fast steps where the players took one slow one.
  Shares, not amounts: how far to move is the stance and the ball's business, this only asks
  that a move be made at the players' pace. Paid inside phase_window (s from the due moment)
  once the episode has run a whole window.

  still_energy (E0): the score is judged in proportion to how much the feet moved, as
  1 - w * (1 - score) with w = E / (E + E0), E the window's total power (normalised as in
  tools/build_foot_rhythm_ref.py). Feet at rest have no rhythm to judge - their shares are
  whatever the smallest tremor makes them - and with balls that leave time to wait, judging
  them would pay for adding slow motion to a still stance. The players' feet, on moves under
  0.4 m, carry E = 12.
  """
  import json
  cache = getattr(env, "_rhythm", None)
  if cache is None:
    d = json.load(open(ref))
    robot = env.scene["robot"]
    ids = [robot.body_names.index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
    n_w = int(d["window"])
    f = torch.fft.rfftfreq(n_w, d=1.0 / float(d["fps"])).to(env.device)
    bands = torch.stack([((f >= lo) & (f < hi)).float() for lo, hi in d["bands_hz"]], 1)  # (F, B)
    cache = {
      "ids": ids, "n": n_w, "bands": bands,
      "share": torch.tensor(d["share"], device=env.device),
      "hann": torch.hann_window(n_w, periodic=False, device=env.device).view(1, -1, 1),
      "hann_sq": float(torch.hann_window(n_w, periodic=False).pow(2).sum()),
      "buf": torch.zeros(env.num_envs, n_w, 6, device=env.device),
    }
    env._rhythm = cache
  v = env.scene["robot"].data.body_link_lin_vel_w[:, cache["ids"]].reshape(env.num_envs, 6)
  buf = torch.cat([cache["buf"][:, 1:], v.unsqueeze(1)], dim=1)
  cache["buf"] = buf
  x = buf - buf.mean(dim=1, keepdim=True)
  p = torch.fft.rfft(x * cache["hann"], dim=1).abs().pow(2).sum(-1)  # (N, F)
  b = p @ cache["bands"]
  share = b / b.sum(-1, keepdim=True).clamp(min=1e-9)
  score = 1.0 - 0.5 * (share - cache["share"]).abs().sum(-1)
  if still_energy is not None:
    e = b.sum(-1) / cache["hann_sq"]
    w_e = e / (e + still_energy)
    score = 1.0 - w_e * (1.0 - score)
  ph = getattr(env.command_manager.get_term(command_name), "swing_phase", None)
  on = env.episode_length_buf >= cache["n"]
  if ph is not None:
    on = on & (ph >= phase_window[0]) & (ph <= phase_window[1])
  return torch.where(on, score, torch.zeros_like(score))


_BH_ARM_CACHE: dict = {}


def _bh_arm_refs(env):
  """The players' right arm (7 joints) at each backhand clip's contact frame, and those joints'
  indices in the robot. From ADAPT_RALLY_BH_ARM_REFS (default the backhand AMP windows)."""
  import glob as _glob
  import numpy as _np
  d = os.environ.get("ADAPT_RALLY_BH_ARM_REFS", str(DATA / "amp_swings_bh_v1"))
  if d in _BH_ARM_CACHE:
    return _BH_ARM_CACHE[d]
  js = [f"right_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
  rows = []
  for p in sorted(_glob.glob(d + "/*.npz")):
    z = _np.load(p, allow_pickle=True)
    if "swing_kind" in z.files and float(z["swing_kind"]) < 0.5:
      continue
    names = [str(x) for x in z["joint_names"]]
    rows.append(z["joint_pos"][int(z["peak_index"]), [names.index(j) for j in js]])
  rob = env.scene["robot"]
  out = (torch.tensor(_np.array(rows), dtype=torch.float32, device=env.device), [rob.joint_names.index(j) for j in js])
  _BH_ARM_CACHE[d] = out
  return out


_FINISH_CACHE: dict = {}


def _finish_body_idx(env):
  rob = env.scene["robot"]
  return [rob.body_names.index("pelvis"), rob.body_names.index("right_wrist_yaw_link")]


def _bh_finish_refs(env):
  """The players' right wrist relative to the pelvis (up, forward, left in its heading frame) 0.3
  and 0.6 s after each backhand clip's contact frame (ADAPT_RALLY_BH_ARM_REFS, default the
  backhand AMP windows)."""
  import glob as _glob
  import numpy as _np
  d = os.environ.get("ADAPT_RALLY_BH_ARM_REFS", str(DATA / "amp_swings_bh_v1"))
  if d in _FINISH_CACHE:
    return _FINISH_CACHE[d]
  rows = {15: [], 30: []}
  for p in sorted(_glob.glob(d + "/*.npz")):
    z = _np.load(p, allow_pickle=True)
    if "swing_kind" in z.files and float(z["swing_kind"]) < 0.5:
      continue
    b = [str(x) for x in z["body_names"]]; k = int(z["peak_index"])
    for o in rows:
      if k + o < len(z["body_pos_w"]):
        P = z["body_pos_w"][k + o]; q = z["body_quat_w"][k + o, b.index("pelvis")]
        yaw = _np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        dd = P[b.index("right_wrist_yaw_link")] - P[b.index("pelvis")]
        rows[o].append([dd[2], _np.cos(yaw) * dd[0] + _np.sin(yaw) * dd[1], -_np.sin(yaw) * dd[0] + _np.cos(yaw) * dd[1]])
  out = tuple(torch.tensor(_np.array(rows[o]), dtype=torch.float32, device=env.device) for o in (15, 30))
  _FINISH_CACHE[d] = out
  return out


_READY_CACHE: dict = {}
READY_JOINTS = [f"{s_}_{j}_joint" for s_ in ("left", "right") for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")] \
  + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]


def _ready_refs(env):
  """The players' upper body (READY_JOINTS) ADAPT_RALLY_READY_OFFSET_S (default -1.0) s from each
  clip's contact frame, both strokes, and those joints' indices in the robot. From
  ADAPT_RALLY_READY_REFS (default the forehand+backhand AMP windows)."""
  import glob as _glob
  import numpy as _np
  d = os.environ.get("ADAPT_RALLY_READY_REFS", str(DATA / "amp_swings_fb_v1"))
  off = float(os.environ.get("ADAPT_RALLY_READY_OFFSET_S", "-1.0"))
  if (d, off) in _READY_CACHE:
    return _READY_CACHE[(d, off)]
  rows = []
  for p in sorted(_glob.glob(d + "/*.npz")):
    z = _np.load(p, allow_pickle=True)
    names = [str(x) for x in z["joint_names"]]
    k = int(z["peak_index"]) + int(round(off * float(z["fps"])))
    if 0 <= k < len(z["joint_pos"]):
      rows.append(z["joint_pos"][k, [names.index(j) for j in READY_JOINTS]])
  rob = env.scene["robot"]
  out = (torch.tensor(_np.array(rows), dtype=torch.float32, device=env.device), [rob.joint_names.index(j) for j in READY_JOINTS])
  _READY_CACHE[(d, off)] = out
  return out


def backhand_crouch(env, command_name: str = "rally", hi: float = 0.66, lo: float = 0.56) -> torch.Tensor:
  """Paid once, when a backhand lands in: how low the pelvis was at its first contact, 0 at `hi`
  m and above, 1 at `lo` and below (no more for going lower). The clean backhands met the ball
  crouched (pelvis 0.56-0.59 m: v16f, bhexp_a_basic, v22a); every one struck at 0.62 m or higher
  had turned the wrist 50-75 degrees to open the face and lift the ball instead (bhexp_a_turn,
  v21a). Paid on the landing, not the contact: paid at the contact it was learnt as "crouch and
  block" (1000 its: pelvis 0.54 m, 5% swinging contacts, ball launched 37 degrees down, nothing
  landed). Weight it per landing through the reward weight (env rewards are scaled by dt)."""
  cmd = env.command_manager.get_term(command_name)
  st = RallyState.get(env)
  z = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  low = ((hi - z) / max(hi - lo, 1e-6)).clamp(0.0, 1.0)
  bh = (cmd.stroke_backhand > 0.5) if hasattr(cmd, "stroke_backhand") else torch.zeros_like(st.new_hit)
  if getattr(env, "_bh_low_at_hit", None) is None:
    env._bh_low_at_hit = torch.zeros(env.num_envs, device=env.device)
    env._bh_prev_landed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  env._bh_low_at_hit = torch.where(st.new_hit & bh, low, env._bh_low_at_hit)
  newly = st.landed & ~env._bh_prev_landed
  env._bh_prev_landed = st.landed.clone()
  return env._bh_low_at_hit * (newly & bh).float()


def gait_short_steps(env, t0: float) -> torch.Tensor:
  """At each foot's touchdown, minus how much shorter than t0 seconds its time in the air was
  (feet_ground sensor), divided by the step so that each touchdown costs that many seconds after
  the reward manager's dt. Standing still costs nothing; tapping costs the most."""
  s = env.scene["feet_ground"]
  first = s.compute_first_contact(env.step_dt)
  short = (t0 - s.data.last_air_time).clamp(min=0.0)
  return -(short * first.float()).sum(dim=-1) / env.step_dt


def gait_wide_feet(env, w0: float) -> torch.Tensor:
  """Minus the ankles' horizontal distance beyond w0, per 10 cm."""
  robot = env.scene["robot"]
  ids = getattr(env, "_gait_ankle_ids", None)
  if ids is None:
    ids = [robot.body_names.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    env._gait_ankle_ids = ids
  p = robot.data.body_link_pos_w[:, ids, :2]
  return -((p[:, 0] - p[:, 1]).norm(dim=-1) - w0).clamp(min=0.0) / 0.1


def torso_posture(env, ref: str, scale_deg: float = 15.0, after_max_deg: float | None = None,
                  after_window: tuple[float, float] = (0.15, 0.8)) -> torch.Tensor:
  """1 while the torso's forward lean and sideways tilt (in its own heading frame) are inside the
  players' 5th-95th percentile band (tools/build_torso_lean_ref.py: pitch +2..+36, roll -6..+19
  degrees), exp(-(degrees outside) / scale_deg) beyond. Running to the stance with nothing to
  hit, v11b-c leant back 27 degrees and 27 to the side; the legs' discriminator, shown the
  torso's up axis as 9 of its 135 inputs, did not move it in 500 iterations.
  """
  import json
  band = getattr(env, "_torso_band", None)
  if band is None:
    d = json.load(open(ref))
    band = (d["pitch_deg"], d["roll_deg"])
    env._torso_band = band
  robot = env.scene["robot"]
  ti = getattr(env, "_torso_idx", None)
  if ti is None:
    ti = robot.body_names.index("torso_link")
    env._torso_idx = ti
  w, x, y, z = robot.data.body_link_quat_w[:, ti].unbind(-1)
  ux, uy, uz = 2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)
  yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
  c, s_ = torch.cos(yaw), torch.sin(yaw)
  fx, fy = c * ux + s_ * uy, -s_ * ux + c * uy
  pitch = torch.rad2deg(torch.atan2(fx, uz))
  roll = torch.rad2deg(torch.atan2(-fy, uz))
  (p0, p1), (r0, r1) = band
  p1 = torch.full_like(pitch, p1)
  if after_max_deg is not None:
    # After the hit the players come up: their lean is 4-7 degrees at +0.2..+0.4 s (p90 22), where
    # v34i stayed at 16-22 and v34l at 44-48 with waist pitch on its 30-degree limit. Inside
    # after_window (seconds from contact) the band's top drops to after_max_deg.
    ph = getattr(env.command_manager.get_term("rally"), "swing_phase", None)
    if ph is not None:
      a0, a1 = after_window
      ph = torch.nan_to_num(ph, nan=-9.0)
      p1 = torch.where((ph >= a0) & (ph <= a1), torch.full_like(p1, after_max_deg), p1)
  out = (p0 - pitch).clamp(min=0) + (pitch - p1).clamp(min=0) + (r0 - roll).clamp(min=0) + (roll - r1).clamp(min=0)
  return torch.exp(-out / scale_deg)


def forward_run_bonus(env, command_name: str = "rally", speed_lo: float = 1.0, speed_hi: float = 2.0,
                      anneal_steps: int = 0, hold_steps: int = 0) -> torch.Tensor:
  """Temporary shaping toward running forward: while the ball is not yet hit, the pelvis moving
  toward the stance target faster than speed_lo (full at speed_hi, no more above it, so going
  faster pays nothing) earns cos^4 of the angle between its travel and its heading (1 straight
  ahead, 0.56 at 30 degrees, 0.06 at 60). Full for hold_steps env steps, then fades linearly to 0
  over anneal_steps (0: no fade), so whether forward running stays is left to the task and the legs' discriminator.
  The policy ran diagonally at speed (forward share ~20%, the players 56-94%), and from turned
  spawns it turned back to that before running."""
  if anneal_steps > 0:
    # Full for hold_steps, then down to 0 over anneal_steps.
    fade = max(0.0, 1.0 - max(0.0, float(env.common_step_counter) - hold_steps) / anneal_steps)
    if fade == 0.0:
      return torch.zeros(env.num_envs, device=env.device)
  else:
    fade = 1.0
  cmd = env.command_manager.get_term(command_name)
  robot = env.scene["robot"]
  v = robot.data.root_link_lin_vel_w[:, :2]
  sp = v.norm(dim=-1)
  q = robot.data.root_link_quat_w
  h = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
  align = ((v[:, 0] * torch.cos(h) + v[:, 1] * torch.sin(h)) / sp.clamp(min=1e-6)).clamp(min=0.0).pow(4)
  root_p = robot.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
  toward = ((cmd.target_stance[:, :2] - root_p) * v).sum(-1) > 0
  gate = ((sp - speed_lo) / max(speed_hi - speed_lo, 1e-6)).clamp(0.0, 1.0)
  st = RallyState.get(env)
  return fade * gate * align * (toward & (st.hits == 0)).float()


def leg_target_rate(env, action_name: str = "latent") -> torch.Tensor:
  """Squared change of the 12 leg joints' position targets from the last control step (rad^2).

  The legs' targets are the decoder's plus a residual the policy sets afresh every step; the
  generic action_rate sees the raw 35-number action, not the targets, and at -0.0005 it did
  not stop v8e stomping (5 steps in the second before the contact, landing at 2.4 m/s,
  against the players' 1 at 0.34). Zero on the first steps of an episode, where the previous
  target belongs to the last one.
  """
  term = env.action_manager.get_term(action_name)
  tgt = term._processed_actions
  ids = getattr(env, "_leg_rate_ids", None)
  if ids is None:
    names = list(term._target_names)
    ids = torch.tensor([i for i, nm in enumerate(names) if any(k in nm for k in ("hip", "knee", "ankle"))],
                       device=tgt.device)
    env._leg_rate_ids = ids
  leg = tgt[:, ids]
  prev = getattr(env, "_leg_rate_prev", None)
  if prev is None or prev.shape != leg.shape:
    prev = leg.clone()
  d = (leg - prev).pow(2).sum(dim=-1)
  env._leg_rate_prev = leg.clone()
  return torch.where(env.episode_length_buf > 1, d, torch.zeros_like(d))


def wrist_overshoot(env, action_name: str = "latent", cap: float = 1.0) -> torch.Tensor:
  """How far the right wrist's three targets the policy asked for lie past the range they were
  clamped to (rad, each capped at `cap`, summed; weight negative). A clamp alone costs nothing to
  push against - v32g 1750 asked 1.5-3.4 rad past it most of the time - so the policy never
  learns where the range is; with WRIST_RUN_FREE narrowing it before the stroke, this is what
  makes bringing the wrist back in time the policy's own job rather than the clamp's.
  """
  term = env.action_manager.get_term(action_name)
  pre = getattr(term, "_pre_clamp", None)
  if pre is None:
    return torch.zeros(env.num_envs, device=env.device)
  cols = getattr(env, "_wrist_over_cols", None)
  if cols is None:
    names = list(term._target_names)
    cols = torch.tensor([names.index(j) for j in ("right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint")
                         if j in names], device=pre.device)
    env._wrist_over_cols = cols
  ex = (pre[:, cols] - term._processed_actions[:, cols]).abs().clamp(max=cap)
  return ex.sum(dim=-1)


def joint_accel_excess(env, ref: str, window_steps: int = 4,
                       ramp: tuple[int, int] | None = None) -> torch.Tensor:
  """Angular acceleration beyond a player's, summed over the swinging arm and the waist's yaw.

  Per joint: the acceleration over the last window_steps control steps (80 ms, comparable to
  the references smoothed over 5 frames), its excess over the players' p95 around the stroke
  (tools/probe_joint_accel.py), as a share of that p95, squared. A stroke a player could make
  costs nothing; a snap faster than any player's does, and the cheapest speed under it is a
  long lever turning slowly - the trunk and the shoulder - rather than the elbow and the wrist
  turning fast (v7h: elbow p95 151 rad/s^2 against the players' 50, waist 142 against 32).
  """
  key = "_accel_cost_state"
  stt = getattr(env, key, None)
  robot = env.scene["robot"]
  if stt is None:
    import json as _json
    p95 = _json.load(open(ref))["p95"]
    ids = torch.tensor([robot.joint_names.index(j) for j in p95], device=env.device)
    lim = torch.tensor([float(v) for v in p95.values()], device=env.device)
    hist = robot.data.joint_vel[:, ids].unsqueeze(0).repeat(window_steps + 1, 1, 1).clone()
    stt = {"ids": ids, "lim": lim, "hist": hist}
    setattr(env, key, stt)
  v = robot.data.joint_vel[:, stt["ids"]]
  stt["hist"] = torch.cat([stt["hist"][1:], v.unsqueeze(0)], 0)
  acc = (stt["hist"][-1] - stt["hist"][0]) / (window_steps * env.step_dt)
  excess = ((acc.abs() - stt["lim"]).clamp(min=0.0) / stt["lim"]).pow(2).sum(-1)
  # The history spans a reset for the first few steps of an episode: no charge there.
  return excess * (env.episode_length_buf > window_steps).float() * _ramp(env, ramp)


def upper_body_load(env, free: float = 0.0, ramp: tuple[int, int] | None = None) -> torch.Tensor:
  """Torque in the upper body, as a fraction of what each joint is rated for.

  Normalised, not absolute. A kinetic chain does not use less torque in total -
  the shoulder has the whole arm to move - it uses less of the weakest joint,
  and the weakest joint here is the wrist at 5 Nm against 25 for the shoulder
  and 50 for the waist. Measured at contact, the right wrist yaw sits at 1.00
  of its rating while the shoulder joints sit at 0.20 to 0.28: all the load on
  the part least able to carry it, and plenty of headroom where the strength
  is. Dividing by the rating is what lets the reward say that.

  It is also the quantity hardware cares about. Peak torque as a fraction of
  rating is thermal load, and a joint held at 1.00 through every contact is
  one that will derate or fail on a real robot long before the simulation
  notices.

  The maximum, not the sum. A sum is cheapest to reduce by moving everything
  less, which is the opposite of what this term is for - it would price the
  shoulder's share of a healthy swing exactly as it prices the wrist's
  overload. The maximum prices only the single worst-loaded joint, so moving
  work off the wrist and onto the shoulder costs nothing, while leaving it on
  the wrist costs the same as before. That is the gradient we want.

  Kept thin. The cheapest way to satisfy this term is still to stop moving,
  which is the trap the fall penalty fell into twice; what stops it here is
  that the curriculum makes standing still fail the task outright.
  """
  robot = env.scene["robot"]
  key = "_upper_body_ids"
  ids = getattr(env, key, None)
  if ids is None:
    ids = torch.tensor(
      [i for i, n in enumerate(robot.joint_names)
       if any(k in n for k in ("shoulder", "elbow", "wrist", "waist"))],
      device=env.device,
    )
    setattr(env, key, ids)
    # The rating comes from the compiled model's actuator force range; the
    # entity does not expose it, and reading it once at first use keeps this
    # off the per-step path.
    frc = env.sim.mj_model.jnt_actfrcrange
    rating = torch.tensor(
      [float(abs(frc[robot.indexing.joints[int(i)].id]).max()) for i in ids],
      device=env.device,
    )
    setattr(env, "_upper_body_rating", rating.clamp(min=1e-3))
  rating = getattr(env, "_upper_body_rating")
  ratio = (robot.data.qfrc_actuator[:, ids] / rating).abs()
  if free > 0.0:
    # Nothing below `free` of the rating; above it, the excess as a share of what is left.
    # Charged on every bit of load, the term was cheapest to satisfy by swinging less, and
    # a policy whose speed came from the wrist did just that.
    return ((ratio - free).clamp(min=0.0) / (1.0 - free)).pow(2).amax(-1) * _ramp(env, ramp)
  return ratio.pow(2).amax(-1) * _ramp(env, ramp)


# --- AMP gate ---------------------------------------------------------------

# AMP's style reward is a blend, not an addition:
#
#   rewards = (1 - c) * r_task + c * r_amp
#
# so wherever the policy cannot earn r_amp, the task reward is simply
# discounted by c. During positioning it cannot earn it: stage 1 runs at
# 42-53% of the reference's speed, so the discriminator calls our footwork
# fake on speed alone whatever the policy does. The effect is not a penalty on
# moving - it is a uniform haircut on the phase where moving happens, which
# shifts value toward the swing. Gating removes the haircut instead of hiding
# it: where the gate is zero the reward is the untouched task reward.
#
# Distance to the ball, not a signed time, so this does not depend on which
# way the feed points. It opens through the approach, covers the contact and
# closes over the follow-through as the ball leaves.
_AMP_ON = os.environ.get("ADAPT_RALLY_AMP", "0") == "1"
_AMP_GATE_FAR = float(os.environ.get("ADAPT_RALLY_AMP_GATE_FAR", "2.0"))
_AMP_GATE_NEAR = float(os.environ.get("ADAPT_RALLY_AMP_GATE_NEAR", "0.8"))
# For the ablation that asks what the style reward can do on its own: with the
# task switched off there is no phase to protect, and a dense signal is what
# the question needs.
_AMP_GATE_OFF = os.environ.get("ADAPT_RALLY_AMP_GATE_OFF", "0") == "1"
# "lo,hi": open the gate by the timed ball's clock instead, from lo to hi seconds about when
# it is due - the span the reference windows cover (1.0 s before the peak to 0.8 s after).
# The distance gate opened only about 0.3 s before the contact at these ball speeds, so the
# stroke itself, half a second earlier, was never shown to the discriminator; and it paid
# more the closer the racket came to the ball, which is a reward for meeting it rather than
# hitting it. The robot cannot move this boundary, so it needs no ramp.
_AMP_GATE_TIME = tuple(float(x) for x in os.environ["ADAPT_RALLY_AMP_GATE_TIME"].split(",")) \
  if os.environ.get("ADAPT_RALLY_AMP_GATE_TIME") else None
_AMP_LEGS_GATE_HI = float(os.environ["ADAPT_RALLY_AMP_LEGS_GATE_HI"]) \
  if os.environ.get("ADAPT_RALLY_AMP_LEGS_GATE_HI") else None
_AMP_READY_AFTER = float(os.environ.get("ADAPT_RALLY_AMP_READY_AFTER", "0.8")) \
  if os.environ.get("ADAPT_RALLY_AMP_READY_MOTIONS") else None


def amp_gate_value(ball_p: torch.Tensor, racket_p: torch.Tensor,
                   phase: torch.Tensor | None = None) -> torch.Tensor:
  """1 near the ball, 0 far from it, with a ramp in between.

  The ramp matters. A step here would drop the reward at the boundary, which
  is the shape that cost us the contact reward once already (16.0% -> 1.9%).
  """
  d = (ball_p - racket_p).norm(dim=-1)
  if _AMP_GATE_OFF:
    return torch.ones_like(d)
  if _AMP_GATE_TIME is not None and phase is not None:
    lo, hi = _AMP_GATE_TIME
    return ((phase >= lo) & (phase <= hi)).float()  # NaN (untimed ball) compares false
  span = max(_AMP_GATE_FAR - _AMP_GATE_NEAR, 1e-6)
  return ((_AMP_GATE_FAR - d) / span).clamp(0.0, 1.0)


def fall_penalty(env) -> torch.Tensor:
  """Mark the fall transition explicitly; the termination alone has no cost.

  ADAPT_RALLY_FALL_PENALTY_TERMS: the terminations it charges, comma-separated (default fell_over).
  With the heavy racket most ends are too_low (v36b 5000: 81 of 137 falls, all on the way to the
  next ball), so that one is charged too when listed.
  """
  import os
  tm = env.termination_manager
  out = torch.zeros(env.num_envs, device=env.device)
  for name in os.environ.get("ADAPT_RALLY_FALL_PENALTY_TERMS", "fell_over").split(","):
    if name in tm.active_terms:
      out = torch.maximum(out, tm.get_term(name).float())
  # ADAPT_RALLY_FALL_PENALTY_SKIP_RUN=s: not charged for a fall on the goal policy's run (goal_base.teacher_phase)
  # at any step of the last s seconds, so that going for a far ball keeps its full worth.
  skip_s = float(os.environ.get("ADAPT_RALLY_FALL_PENALTY_SKIP_RUN", "0") or 0)
  if skip_s > 0:
    from mjlab.tasks.rally.goal_base import teacher_phase
    ph = teacher_phase(env).squeeze(-1)
    n = max(int(round(skip_s / env.step_dt)), 1)
    left = getattr(env, "_run_phase_left", None)
    if left is None:
      left = env._run_phase_left = torch.zeros(env.num_envs, device=env.device)
    left = torch.where(ph > 0.5, torch.full_like(left, float(n)), (left - 1).clamp(min=0))
    left = torch.where(env.episode_length_buf <= 1, torch.zeros_like(left), left)
    env._run_phase_left = left
    out = torch.where(left > 0, torch.zeros_like(out), out)
  return out


def fall_band(env, z_soft: float, z_hard: float, deg_soft: float, deg_hard: float) -> torch.Tensor:
  """How deep the pelvis is into the band before the (moved-out) fall ends: 0 at the soft edge, 1 at
  the hard one, the larger of its height and its tilt. With the ends further out the policy meets
  the near-falls it used to be cut off at, and this keeps the band from being free to stay in."""
  robot = env.scene["robot"]
  z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  tilt = torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)))
  dz = ((z_soft - z) / max(z_soft - z_hard, 1e-6)).clamp(0.0, 1.0)
  dt_ = ((tilt - deg_soft) / max(deg_hard - deg_soft, 1e-6)).clamp(0.0, 1.0)
  return torch.maximum(dz, dt_)


# --- terminations -----------------------------------------------------------


def ball_dead(env, command_name: str = "rally", body_ends_point: bool = False) -> torch.Tensor:
  """The point is over: twice on our side, out of play, or gone."""
  st = RallyState.get(env)
  ball_p, _ = ball_state(env)
  out_long = ball_p[:, 0] > HALF_LENGTH + 1.0
  out_wide = ball_p[:, 1].abs() > DOUBLES_HALF_WIDTH + 1.5
  too_high = ball_p[:, 2] > 6.0
  behind = ball_p[:, 0] < -HALF_LENGTH - 2.0
  if os.environ.get("ADAPT_RALLY_FEED_LONG_OK", "0") == "1":
    # Out long / too high only once the robot has touched the ball. A timed feed given a long
    # flight (far spawns: ADAPT_RALLY_TURN_SPAWN_FAR's time d / speed + setup, 2.2-3.1 s for
    # 3-4.5 m) is launched beyond the far baseline and arcs over 6 m, and was declared dead at
    # 0.4 s: f_far's 3 m+ far balls were all lost so (probe_approach, 2026-11-19).
    out_long = out_long & (st.hits > 0)
    too_high = too_high & (st.hits > 0)
  dead = ((st.bounces_own >= 2) | st.faulted | st.landed
          | out_long | out_wide | too_high | behind)
  if body_ends_point:
    # The ball striking the body ends the point, not the episode (hit_by_ball is then removed):
    # with the episode's other balls lost to it, v14a-b kept out of the backhand ball's path -
    # 15% of v14a's episodes ended so - rather than stand where the player stood.
    dead = dead | ball_hits_body(env)
  cmd = env.command_manager.get_term(command_name)
  n_balls = int(getattr(cmd.cfg, "rally_balls", 1))
  if n_balls > 1:
    # A rally: the point is over but the episode is not while balls are left; the command
    # feeds the next one at its update, after this step's reward has paid for this point.
    more = dead & (cmd._balls_done < n_balls - 1)
    cmd._refeed_pending |= more
    dead = dead & ~more
  return dead


def racket_head_low(env) -> torch.Tensor:
  """The lowest point of the racket head above the floor (m): the collision cylinder (radius
  0.15, half-thickness 0.02) around racket_face, whose local z is the cylinder's axis."""
  robot = env.scene["robot"]
  sid = getattr(env, "_racket_face_sid", None)
  if sid is None:
    sid = robot.site_names.index("racket_face")
    env._racket_face_sid = sid
  c = robot.data.site_pos_w[:, sid] - env.scene.env_origins
  w, x, y, z = robot.data.site_quat_w[:, sid].unbind(-1)
  az = (1 - 2 * (x * x + y * y)).abs().clamp(max=1.0)  # |z component of the local z axis|
  return c[:, 2] - 0.15 * (1 - az * az).clamp(min=0).sqrt() - 0.02 * az


def racket_on_floor(env, height: float = 0.02) -> torch.Tensor:
  """The racket head is on the floor. v13a learnt to plant it after the stroke and lean on it
  to keep its balance; a player's racket never touches the court."""
  return racket_head_low(env) < height


def racket_ground_force(env, min_force: float = 1.0) -> torch.Tensor:
  """The floor pushes on the racket head (racket_ground_collision sensor, above min_force N):
  the robot is leaning on it. v13a 6000 was in contact on 25% of steps, at a median 14 N."""
  f = env.scene["racket_ground_collision"].data.force
  return f.reshape(f.shape[0], -1, 3).norm(dim=-1).max(dim=-1).values > min_force


def racket_body_force(env, min_force: float = 1.0) -> torch.Tensor:
  """The racket presses on the robot's own head, trunk or free arm (racket_body_collision sensor,
  above min_force N). Mounted ~80 deg off the forearm as LATENT's G1 is, the players' wrist angles put
  it through the head in two of three judged swings, mostly in the follow-through."""
  f = env.scene["racket_body_collision"].data.force
  return f.reshape(f.shape[0], -1, 3).norm(dim=-1).max(dim=-1).values > min_force


def state_diverged(env, max_height: float = 10.0,
                   max_ball_speed: float = 200.0) -> torch.Tensor:
  """One environment has blown up; end the point rather than the run.

  Training died after five hours with a non-finite observation in one
  environment out of 4096. The contact the ball needs is stiff - 800000 N/m,
  so that it does not pass through a 4 cm racket - and a stiff contact caught
  in a degenerate configuration will occasionally diverge. The run cannot
  afford to stop for it: the wrapper raises on any non-finite observation, so
  a single environment in ten million steps takes down the whole job.

  Catching the divergence as a termination lets the reset write a clean state
  before the observation is computed. The magnitude tests fire first, on the
  step before the arithmetic actually overflows, which is where the signal is
  cleanest; the isfinite tests are there for the cases that skip straight to
  NaN.
  """
  robot = env.scene["robot"]
  ball_p, ball_v = ball_state(env)
  root = robot.data.root_link_pos_w
  bad = ~torch.isfinite(root).all(dim=-1)
  bad |= ~torch.isfinite(robot.data.joint_pos).all(dim=-1)
  bad |= ~torch.isfinite(robot.data.joint_vel).all(dim=-1)
  bad |= ~torch.isfinite(ball_p).all(dim=-1)
  bad |= ~torch.isfinite(ball_v).all(dim=-1)
  origins = env.scene.env_origins
  bad |= (root[:, 2] - origins[:, 2]).abs() > max_height
  bad |= ball_v.norm(dim=-1) > max_ball_speed
  return bad


def ball_hits_body(env, min_dist: float = 0.15) -> torch.Tensor:
  """The ball struck the robot somewhere that is not the racket."""
  robot = env.scene["robot"]
  ball_p, _ = ball_state(env)
  bodies = robot.data.body_link_pos_w - env.scene.env_origins.unsqueeze(1)
  d = (bodies - ball_p.unsqueeze(1)).norm(dim=-1)
  wrist = [i for i, n in enumerate(robot.body_names) if "right_wrist" in n]
  if wrist:
    d[:, wrist] = 1e3
  return d.min(dim=1).values < min_dist


def ankle_roll_stop(env, margin: float = 0.05) -> torch.Tensor:
  """How deep the two ankle roll joints sit in the last `margin` rad before either end of their
  range (0 clear of it, 1 on the stop; summed over both feet; weight negative). v59b had its
  ankle roll on a stop 10-36% of the steps, 92-100% of that the inversion stop (the sole on its
  outer edge), with the actuator at its 50 Nm limit pushing the target past the range: the stop
  takes the load for free and the shank levers over the edge. The run-only goal teacher never
  touches it. ADAPT_RALLY_ANKLE_STOP = "weight[,margin]".
  """
  robot = env.scene["robot"]
  st = getattr(env, "_ankle_stop_state", None)
  if st is None:
    names = list(robot.joint_names)
    ids = [names.index(n) for n in ("left_ankle_roll_joint", "right_ankle_roll_joint")]
    rng = robot.data.joint_pos_limits[0, ids]  # (2, 2) lo, hi
    st = env._ankle_stop_state = (torch.tensor(ids, device=env.device), rng[:, 0].clone(), rng[:, 1].clone())
  ids, lo, hi = st
  q = robot.data.joint_pos[:, ids]
  d = torch.minimum(q - lo, hi - q)
  return ((margin - d) / margin).clamp(0.0, 1.0).sum(dim=-1)


def gait_long_strides(env, l0: float = 0.25, l_cap: float = 0.6, min_air: float = 0.04, v_min: float = 1.0,
                      command_name: str = "rally") -> torch.Tensor:
  """While running (pelvis over v_min m/s on the ground, not inside the 0.3 s before an incoming ball's contact), at each
  real touchdown (feet_ground sensor, after at least min_air s in the air) plus how far the foot's step was beyond l0 m
  (ankle, horizontal, from where it last stood; capped at l_cap). Divided by the step so each touchdown pays weight x
  metres. Only pays, never charges: sole chatter (air < min_air) and short steps get nothing, so a run in n real steps
  over distance D earns about D - n*l0 - fewer, longer steps pay more for the same ground. The goal teacher runs
  ~5 steps/s of 0.30 m at 1.3-1.8 m/s; v66a ~9 of 0.17-0.23 m (probe_gait)."""
  robot = env.scene["robot"]; s = env.scene["feet_ground"]
  st = getattr(env, "_stride_state", None)
  if st is None:
    fb = [robot.body_names.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    st = env._stride_state = {"fb": fb, "pos": robot.data.body_link_pos_w[:, fb, :2].clone()}
  p = robot.data.body_link_pos_w[:, st["fb"], :2]
  first = s.compute_first_contact(env.step_dt) & (s.data.last_air_time >= min_air)
  step = (p - st["pos"]).norm(dim=-1)
  ok = step < 1.5  # a reset teleports the feet
  v = robot.data.root_link_lin_vel_w[:, :2].norm(dim=-1)
  run = v > v_min
  try:
    cmd = env.command_manager.get_term(command_name)
    t = cmd.time_to_contact
    run = run & ~((t < cmd.cfg.max_time_to_contact - 1e-3) & (t <= 0.3))
  except Exception:
    pass
  pay = (step.clamp(max=l_cap) - l0).clamp(min=0.0) * (first & ok).float()
  down = s.data.current_contact_time > 0.0
  st["pos"] = torch.where(down[..., None], p, st["pos"])
  return pay.sum(dim=-1) * run.float() / env.step_dt


def gait_foot_slip(env, v0: float = 0.0, v_min: float = -1.0) -> torch.Tensor:
  """Minus the sole's sliding speed while the foot is down, m/s summed over both feet (weight > 0 charges it).
  Per foot, the lowest of its 7 sole capsules stands in for the contact point; its centre's horizontal speed beyond v0
  counts while the feet_ground sensor has that foot on the floor. Rolling over the sole edge moves the capsule centre
  by only its radius, so this is slip, not the ankle swinging over a planted foot. v_min >= 0 charges only while the
  pelvis travels faster than v_min. Adam j_ext ran with a foot loaded on 77% of foot-steps (G1 v66a 46%) and 27.5
  touchdowns/s (17.8): it drags the feet instead of stepping."""
  robot = env.scene["robot"]; s = env.scene["feet_ground"]
  g = getattr(env, "_slip_geoms", None)
  if g is None:
    gn = list(robot.geom_names)
    g = env._slip_geoms = torch.tensor([[gn.index(f"{sd}_foot{i}_collision") for i in range(1, 8)]
                                        for sd in ("left", "right")], device=env.device)
  pos = robot.data.geom_pos_w[:, g]  # (N, 2, 7, 3)
  vel = robot.data.geom_lin_vel_w[:, g]
  low = pos[..., 2].argmin(dim=-1)  # (N, 2)
  v = vel.gather(2, low[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)[..., :2].norm(dim=-1)
  down = s.data.current_contact_time > 0.0
  cost = (v - v0).clamp(min=0.0) * down.float()
  if v_min >= 0.0:
    cost = cost * (robot.data.root_link_lin_vel_w[:, :2].norm(dim=-1) > v_min).float()[:, None]
  return -cost.sum(dim=-1)


def gait_knock_knee(env, margin: float = 0.05, v_min: float = -1.0, command_name: str = "rally") -> torch.Tensor:
  """Minus how far the ankles stand wider than the knees beyond margin, side to side in the pelvis frame, per 10 cm.
  Fore-aft strides do not count (only the pelvis-lateral components). With the ankle roll's 15 deg stop, ankles 0.63 m apart
  with straight toes force the knees ~0.2 m inside and the soles onto their outer edge (probe_gait knee-ankle -0.20..-0.23 since
  v36h; the goal teacher -0.05). v_min >= 0: only while running (pelvis over v_min m/s, not within 0.3 s of an incoming
  ball's contact); otherwise always."""
  robot = env.scene["robot"]
  ids = getattr(env, "_knock_ids", None)
  if ids is None:
    bn = robot.body_names
    ids = env._knock_ids = [bn.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link", "left_knee_link", "right_knee_link")]
  p = robot.data.body_link_pos_w[:, ids, :2]
  q = robot.data.root_link_quat_w; w_, x_, y_, z_ = q.unbind(-1)
  yaw = torch.atan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_))
  lat = torch.stack((-torch.sin(yaw), torch.cos(yaw)), dim=-1)  # pelvis left axis on the ground
  y = (p * lat[:, None]).sum(-1)
  gap = (y[:, 0] - y[:, 1]).abs() - (y[:, 2] - y[:, 3]).abs()
  cost = -(gap - margin).clamp(min=0.0) / 0.1
  if v_min >= 0.0:
    run = robot.data.root_link_lin_vel_w[:, :2].norm(dim=-1) > v_min
    try:
      cmd = env.command_manager.get_term(command_name); t = cmd.time_to_contact
      run = run & ~((t < cmd.cfg.max_time_to_contact - 1e-3) & (t <= 0.3))
    except Exception:
      pass
    cost = cost * run.float()
  return cost


def gait_toe_out(env, w_lo: float = 0.35, w_hi: float = 0.63, deg_hi: float = 25.0, command_name: str = "rally") -> torch.Tensor:
  """Toe-out the stance width asks for: minus each foot's toe-out shortfall, per 10 deg, averaged over the feet.

  The G1 ankle has pitch and roll only, so a foot points where its knee points (with the ankle roll near 0): the
  hip yaw that turns the toes out turns the knee out with them. Wide ankles with the toes straight put the ankle roll
  on its stop and the knees inside (v66a: ankles 0.63 m, toe-out -2..-7 deg, knees 0.2 m in). The target toe-out
  goes from 0 at an ankle width (side to side in the pelvis frame) of w_lo to deg_hi at w_hi, linear between and
  clamped; toe-out is each ankle roll link's yaw from the pelvis's, outward positive. Returns a negative cost.
  """
  robot = env.scene["robot"]
  ids = getattr(env, "_toe_ids", None)
  if ids is None:
    bn = robot.body_names
    ids = env._toe_ids = [bn.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]

  def _yaw(q):
    w_, x_, y_, z_ = q.unbind(-1)
    return torch.atan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_))

  py = _yaw(robot.data.root_link_quat_w)
  fy = _yaw(robot.data.body_link_quat_w[:, ids])
  d = torch.atan2(torch.sin(fy - py[:, None]), torch.cos(fy - py[:, None]))
  out = torch.rad2deg(torch.stack((d[:, 0], -d[:, 1]), dim=-1))
  lat = torch.stack((-torch.sin(py), torch.cos(py)), dim=-1)
  y = (robot.data.body_link_pos_w[:, ids, :2] * lat[:, None]).sum(-1)
  width = (y[:, 0] - y[:, 1]).abs()
  target = ((width - w_lo) / (w_hi - w_lo)).clamp(0.0, 1.0) * deg_hi
  return -(target[:, None] - out).clamp(min=0.0).mean(-1) / 10.0
