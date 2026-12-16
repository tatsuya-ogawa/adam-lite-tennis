"""The ball, and the court it has to land in.

AdaPT's public release has no ball - both of its tasks are motion mimicry with
the comment "no ball / gripper" - so the rally scene is built here. Everything
is a MjSpec rather than an XML file, because the court is a handful of boxes and
lines whose dimensions we want to state once, in metres, next to the rules they
come from.
"""

from __future__ import annotations

from dataclasses import dataclass

import os

import mujoco

from mjlab.entity import EntityCfg

# ITF singles court. The origin sits at the centre of the net, x along the
# court's length, y across it, so "the robot's half" is x < 0 throughout.
HALF_LENGTH = 11.885
SINGLES_HALF_WIDTH = 4.115
DOUBLES_HALF_WIDTH = 5.485
SERVICE_LINE = 6.40
NET_HEIGHT_CENTRE = 0.914
NET_HEIGHT_POST = 1.07

# A regulation ball: 6.7 cm across, 57 g.
BALL_RADIUS = 0.0335
BALL_MASS = 0.057
# Calibrated against two things, not one. The ITF drop decides the energy the
# contact gives back; the racket decides whether there is a contact at all. A
# plane is a half-space, so the ball may sink 5 cm into the floor and still be
# pushed out, and -8000/-13 does exactly that - which is why it passed the drop
# test. The racket is 4 cm thick: at -8000 the ball sank 5.3 cm into it, the
# nearest-surface normal flipped, and the ball was pushed out the far side
# having lost a fifth of its speed. Measured restitution against the racket was
# -0.69. Nothing the policy could have done would have returned a ball.
BALL_SOLREF = [-800000.0, -120.0]


def ball_spec() -> mujoco.MjSpec:
  """A free-flying ball.

  Drag and Magnus lift come from MuJoCo's own ellipsoid fluid model rather than
  from forces applied by hand each step: the numbers below are air, and the
  solver already knows what to do with them. SMPLOlympics applies drag and lift
  itself, but then zeroes the launch spin, so nothing it computes for Magnus
  ever takes effect.
  """
  spec = mujoco.MjSpec()
  spec.option.density = 1.204  # air at 20 C, kg/m^3
  spec.option.viscosity = 1.8e-5
  body = spec.worldbody.add_body(name="ball", pos=[0.0, 0.0, 1.0])
  body.add_freejoint(name="ball_free")
  geom = body.add_geom(
    name="ball",
    type=mujoco.mjtGeom.mjGEOM_SPHERE,
    size=[BALL_RADIUS, 0, 0],
    mass=BALL_MASS,
    rgba=[0.85, 0.94, 0.20, 1.0],
  )
  geom.fluid_ellipsoid = 1  # let MuJoCo do drag and Magnus
  if os.environ.get("ADAPT_RALLY_ANALYTIC_BALL", "0") == "1":
    # The ball collides with nothing here: ball_physics.AnalyticBall computes its strikes on
    # the racket, the court and the net, which lets physics run at 5 ms.
    geom.contype = 0
    geom.conaffinity = 0
  geom.condim = 3
  geom.friction = [0.6, 0.005, 0.0001]
  # The ITF drops a ball from 254 cm and requires it back between 135 and 147.
  # MuJoCo has no restitution to set, so it comes out of the contact solver, and
  # the usual route - a damping ratio below one in the (timeconst, dampratio)
  # form - injects energy here: at a 2 ms step the ball came back from 254 cm at
  # 3433. Giving stiffness and damping directly instead behaves. -300000/-140
  # -800000/-120 drops to 140 cm, mid-band, and gives a restitution of 0.86 to
  # 0.90 against the racket at every closing speed from 5 to 30 m/s.
  #
  # That flatness is the test that matters, not the drop height. A contact the
  # solver cannot resolve still reports a plausible-looking number at one
  # speed; what gives it away is that the number moves. -8000/-13 passed the
  # drop test and had a restitution of -0.69 against the racket, which is to
  # say the ball went through. The floor hid it: a plane is a half-space, so
  # the ball may sink 5 cm in and still be pushed back out, while the racket is
  # 4 cm thick and 5 cm in means out the other side.
  geom.solref = BALL_SOLREF
  geom.solimp = [0.9, 0.95, 0.001, 0.5, 2.0]
  return spec


def court_spec() -> mujoco.MjSpec:
  """The net, and the lines - visual apart from the net, which balls hit."""
  spec = mujoco.MjSpec()
  world = spec.worldbody

  net = world.add_body(name="net", pos=[0.0, 0.0, 0.0])
  # The net sags: centre 0.914 m, posts 1.07 m. Three boxes are enough for a
  # ball to be stopped by, and the shape matters because clearing the middle is
  # easier than clearing the edge, which is the whole point of aiming there.
  for i, (y0, y1, h) in enumerate(
    [(-DOUBLES_HALF_WIDTH, -2.0, 1.02), (-2.0, 2.0, NET_HEIGHT_CENTRE), (2.0, DOUBLES_HALF_WIDTH, 1.02)]
  ):
    net.add_geom(
      name=f"net{i}",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, (y0 + y1) / 2, h / 2],
      size=[0.01, (y1 - y0) / 2, h / 2],
      rgba=[0.15, 0.15, 0.15, 0.6],
      condim=3,
      friction=[0.8, 0.005, 0.0001],
      # The net absorbs; a ball into it drops dead. It did not: at -3000/-60 a
      # ball at 12 m/s went through at 9.1 and the point was scored as a
      # return. -20000/-600 leaves it at 0.4 m/s on the near side at every
      # speed up to 35. ``priority`` is what keeps it soft: solref mixing takes
      # the element-wise minimum when either side is negative, so the stiffened
      # ball would otherwise turn the net into a wall and bounce off it.
      solref=[-20000.0, -600.0],
      solimp=[0.9, 0.95, 0.001, 0.5, 2.0],
      priority=1,
    )
  for sign in (-1, 1):
    net.add_geom(
      name=f"post{'lr'[(sign + 1) // 2]}",
      type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      fromto=[0.0, sign * DOUBLES_HALF_WIDTH, 0.0, 0.0, sign * DOUBLES_HALF_WIDTH, NET_HEIGHT_POST],
      size=[0.04, 0, 0],
      rgba=[0.2, 0.2, 0.2, 1.0],
    )

  lines = world.add_body(name="court_lines", pos=[0.0, 0.0, 0.0])
  def line(name, x0, y0, x1, y1):
    lines.add_geom(
      name=name, type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[(x0 + x1) / 2, (y0 + y1) / 2, 0.001],
      size=[max(abs(x1 - x0) / 2, 0.025), max(abs(y1 - y0) / 2, 0.025), 0.001],
      rgba=[1.0, 1.0, 1.0, 1.0], contype=0, conaffinity=0,
    )
  for sign in (-1, 1):
    line(f"baseline{sign}", sign * HALF_LENGTH, -DOUBLES_HALF_WIDTH, sign * HALF_LENGTH, DOUBLES_HALF_WIDTH)
    line(f"service{sign}", sign * SERVICE_LINE, -SINGLES_HALF_WIDTH, sign * SERVICE_LINE, SINGLES_HALF_WIDTH)
    line(f"sideline{sign}", -HALF_LENGTH, sign * SINGLES_HALF_WIDTH, HALF_LENGTH, sign * SINGLES_HALF_WIDTH)
    line(f"doubles{sign}", -HALF_LENGTH, sign * DOUBLES_HALF_WIDTH, HALF_LENGTH, sign * DOUBLES_HALF_WIDTH)
  line("centre", -SERVICE_LINE, 0.0, SERVICE_LINE, 0.0)
  return spec


@dataclass
class RallySceneCfg:
  ball: EntityCfg = None  # type: ignore[assignment]
  court: EntityCfg = None  # type: ignore[assignment]

  def __post_init__(self):
    if self.ball is None:
      self.ball = EntityCfg(
        spec_fn=ball_spec,
        init_state=EntityCfg.InitialStateCfg(pos=(6.0, 0.0, 1.0), joint_pos={}),
      )
    if self.court is None:
      self.court = EntityCfg(spec_fn=court_spec, init_state=EntityCfg.InitialStateCfg(joint_pos={}))
