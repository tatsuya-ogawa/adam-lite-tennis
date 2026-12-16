"""The ball's collisions, computed instead of left to the contact solver.

The solver needs a 1 ms step to resolve a ball against a racket face 4 cm thick - at 5 ms the
ball moved 3.5 cm a step against 5.4 cm of depth it can be struck in and went through - and the
whole robot pays for it: 20 physics steps a control step, 73% of training time. Here the ball
collides with nothing in MuJoCo (scene.ball_spec) and keeps only its air forces (drag and
Magnus, from the fluid model); after every physics step this checks the racket, the court and
the net, and changes the ball's state where it struck one. Swept, so a fast ball cannot pass
between steps, and exact, so the feed's solve and the contact predictor use the same numbers as
the ball does. Physics can then run at 5 ms, the step the footwork model was trained at.

Timing. After sim.step the derived poses (xpos, site_xpos, cvel) are those at the start of the
step; qpos/qvel are at its end. So the ball is read from its free joint (start = last call's
end), and the racket face's start is its derived pose, its end extrapolated one step from the
last two. Writes go to qpos/qvel, with torch.where, for every env at once.

The racket is not infinitely heavy: at the strike point it moves like a mass of about 0.3 kg
(a racket's swingweight), so the ball gets M / (M + m) of the impulse a rigid wall would give -
0.84. The robot does not feel the push back unless ADAPT_RALLY_RACKET_PUSHBACK is set (a scale,
1 for the full reaction): the opposite of the ball's impulse is then applied to the racket's body
at the strike point, spread over the next physics step. Not modelled: the ball against the
robot's body (an episode ends on that anyway, ball_hits_body).

Measured against the solver it replaces, on one policy (v4b model_3250, direct balls): the
solver's contact sent the ball off at 3.3 m/s, 41% of it toward the net, none over it - the
racket's 2.5 m/s barely registering - where momentum says a 4.4 m/s racket into a 6 m/s ball
returns it near 13 m/s. Its calibration had been against a racket fixed in space; on the robot
the wrist gives way, and the 1 ms soft contact lost the rest.
"""

from __future__ import annotations

import torch

from mjlab.tasks.rally.scene import BALL_MASS, BALL_RADIUS, DOUBLES_HALF_WIDTH, NET_HEIGHT_CENTRE
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_inv, quat_mul

FACE_RADIUS = 0.15        # tennis_racket_collision: cylinder 0.15 m radius
FACE_HALF_THICKNESS = 0.02  # ... and 0.02 m half-height, along racket_face's z
NET_HEIGHT_SIDES = 1.02


class AnalyticBall:
  def __init__(self, env, e_racket: float, keep_racket: float, e_ground: float, keep_ground: float,
               racket_mass: float = 0.3):
    self.env = env
    self.share = racket_mass / (racket_mass + BALL_MASS)
    self.e_r, self.keep_r, self.e_g, self.keep_g = e_racket, keep_racket, e_ground, keep_ground
    n, dev = env.num_envs, env.device
    self.hit = torch.zeros(n, dtype=torch.bool, device=dev)
    # For measurement: at the last strike, the face's speed along its normal into the ball, over
    # the one physics step, and the ball's normal speed toward it.
    self.hit_face_speed = torch.zeros(n, device=dev)
    self.hit_approach = torch.zeros(n, device=dev)
    self._seen_step = -1
    self._prev_ball = None
    self._prev_face = None
    self.ez = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 3)
    import os
    self.pushback = float(os.environ.get("ADAPT_RALLY_RACKET_PUSHBACK", "0"))
    self._push_body = None  # the racket's body (global id), found on first use
    self._push_wrench = None  # what was added to xfrc_applied for the step now running

  def substep(self, dt: float) -> None:
    env = self.env
    if env.common_step_counter != self._seen_step:
      self.hit[:] = False  # strikes are reported per control step
      self._seen_step = env.common_step_counter
    ball, robot = env.scene["ball"], env.scene["robot"]
    org = env.scene.env_origins
    sim = ball.data.data
    if self._push_wrench is not None:
      # The reaction lasts one physics step. Cleared, not subtracted: a reset in between zeroes
      # xfrc_applied for its envs, and subtracting then left the opposite wrench on the hand for
      # good (diverged endings 0.04 -> 4-10 a log interval within 10 iterations). Nothing else
      # writes this body's wrench.
      robot.data.data.xfrc_applied[:, self._push_body] = 0.0
      self._push_wrench = None
    qa, va = ball.indexing.free_joint_q_adr, ball.indexing.free_joint_v_adr
    qpos, qvel = sim.qpos[:, qa], sim.qvel[:, va]
    p1 = qpos[:, :3] - org
    q_ball = qpos[:, 3:7]
    v = qvel[:, :3].clone()
    w = quat_apply(q_ball, qvel[:, 3:6])
    sid = robot.site_names.index("racket_face")
    c0 = robot.data.site_pos_w[:, sid] - org
    q0 = robot.data.site_quat_w[:, sid]
    if self._prev_ball is None or self._prev_face is None:
      self._prev_ball, self._prev_face = p1.clone(), (c0.clone(), q0.clone())
      return
    p0 = self._prev_ball
    cp, qp = self._prev_face
    c1 = c0 + (c0 - cp)
    q1 = quat_mul(quat_mul(q0, quat_inv(qp)), q0)
    # A reset teleports the ball and the robot; nothing between the two states is a path.
    valid = ((p1 - p0).norm(dim=-1) < 0.5) & ((c0 - cp).norm(dim=-1) < 0.5)
    p = p1

    # --- the racket face: a disc, swept over the step.
    n1, n0 = quat_apply(q1, self.ez), quat_apply(q0, self.ez)
    d1 = ((p1 - c1) * n1).sum(-1)
    d0 = ((p0 - c0) * n0).sum(-1)
    reach = BALL_RADIUS + FACE_HALF_THICKNESS
    side = torch.where(d0 >= 0, 1.0, -1.0)
    crossing = (d0 * d1 < 0) | (d1.abs() < reach)
    off = (p1 - c1) - d1.unsqueeze(-1) * n1
    on_face = off.norm(dim=-1) < FACE_RADIUS
    xc = c1 + off
    # The face point under the ball, and where that same point of the racket was at the start
    # of the step: its velocity includes the racket's turning, most of a swing's speed there.
    xc0 = c0 + quat_apply(q0, quat_apply_inverse(q1, xc - c1))
    v_face = (xc - xc0) / dt
    nn = n1 * side.unsqueeze(-1)
    u = v - v_face
    un = (u * nn).sum(-1)
    hit = valid & crossing & on_face & (un < 0)
    ut = u - un.unsqueeze(-1) * nn
    # The ball's share of the exchange: (1 + e) of the approach along the normal, and the
    # tangential loss, scaled by M / (M + m) for a racket of finite mass.
    dvn = -(1.0 + self.e_r) * self.share * un.unsqueeze(-1) * nn
    dvt = (self.keep_r - 1.0) * self.share * ut
    u_new = u + dvn + dvt
    v_hit = v_face + u_new
    # Friction at the contact point (-R nn from the centre) on a solid sphere.
    w_hit = w - torch.linalg.cross(nn, dvt) / (0.4 * BALL_RADIUS)
    p_hit = xc + nn * (reach + 0.002)
    hm = hit.unsqueeze(-1)
    p, v, w = torch.where(hm, p_hit, p), torch.where(hm, v_hit, v), torch.where(hm, w_hit, w)
    if self.pushback > 0 and bool(hit.any()):
      # The ball's impulse, m dv, taken back from the racket at the strike point over the next step.
      if self._push_body is None:
        gsite = int(robot.indexing.site_ids[sid])
        self._push_body = int(env.sim.mj_model.site_bodyid[gsite])
      # Selected, not multiplied by the hit mask: an env that has just diverged keeps a NaN
      # _prev_ball/_prev_face, NaN * 0 is NaN, and that env got a NaN wrench on every step any other
      # env struck - diverging again after each reset (v36a: 20-110 diverged endings a step, ~1000x
      # v30a, which had no push back).
      force = torch.where(hm, -self.pushback * BALL_MASS * (dvn + dvt) / dt, 0.0)
      com = robot.data.data.xipos[:, self._push_body] - org
      torque = torch.linalg.cross(xc - com, force)
      wrench = torch.where(hm, torch.cat([force, torque], dim=-1), 0.0)
      robot.data.data.xfrc_applied[:, self._push_body] = wrench
      self._push_wrench = wrench
      self.last_push = torch.where(hit, (BALL_MASS * (dvn + dvt)).norm(dim=-1), getattr(self, "last_push", torch.zeros_like(un)))

    # --- the court.
    ground = valid & ~hit & (p[:, 2] < BALL_RADIUS) & (v[:, 2] < 0)
    vg = v.clone()
    vg[:, 2] = -self.e_g * v[:, 2]
    vg[:, :2] = v[:, :2] * self.keep_g
    pg = p.clone()
    pg[:, 2] = BALL_RADIUS + self.e_g * (BALL_RADIUS - p[:, 2])
    from mjlab.tasks.rally.commands import _bounce_spin
    wg = _bounce_spin(vg, self.keep_g)
    gm = ground.unsqueeze(-1)
    p, v, w = torch.where(gm, pg, p), torch.where(gm, vg, v), torch.where(gm, wg, w)

    # --- the net absorbs: a ball into it drops dead on the side it came from.
    net_h = torch.where(p[:, 1].abs() < 2.0, NET_HEIGHT_CENTRE, NET_HEIGHT_SIDES)
    into_net = valid & (p0[:, 0] * p[:, 0] < 0) & (p[:, 1].abs() < DOUBLES_HALF_WIDTH) & (p[:, 2] < net_h)
    pn = p.clone()
    pn[:, 0] = torch.sign(p0[:, 0]) * (BALL_RADIUS + 0.01)
    vn = torch.zeros_like(v)
    vn[:, 2] = v[:, 2].clamp(max=0.0)
    nm = into_net.unsqueeze(-1)
    p, v, w = torch.where(nm, pn, p), torch.where(nm, vn, v), torch.where(nm, torch.zeros_like(w), w)

    changed = (hit | ground | into_net).unsqueeze(-1)
    new_q = torch.cat([p + org, q_ball], dim=-1)
    new_v = torch.cat([v, quat_apply_inverse(q_ball, w)], dim=-1)
    sim.qpos[:, qa] = torch.where(changed, new_q, qpos)
    sim.qvel[:, va] = torch.where(changed, new_v, qvel)
    self.hit |= hit
    self.hit_face_speed = torch.where(hit, -(v_face * nn).sum(-1), self.hit_face_speed)
    self.hit_approach = torch.where(hit, -un, self.hit_approach)
    self._prev_ball = p.clone()
    self._prev_face = (c0.clone(), q0.clone())
