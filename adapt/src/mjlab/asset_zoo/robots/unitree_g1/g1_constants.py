"""Unitree G1 constants."""

import os
from pathlib import Path
from typing import Literal

import mujoco
import numpy as np

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.actuator.dc_actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.actuator import (
  ElectricActuator,
  reflected_inertia_from_two_stage_planetary,
)
from mjlab.utils.spec_config import CollisionCfg

RacketHand = Literal["left", "right"]

##
# MJCF and assets.
##

G1_LEFT_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "unitree_g1" / "xmls" / "g1_leftracket.xml"
)
G1_RIGHT_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "unitree_g1" / "xmls" / "g1_rightracket.xml"
)
assert G1_LEFT_XML.exists()
assert G1_RIGHT_XML.exists()


def get_spec(racket_hand: RacketHand = "right") -> mujoco.MjSpec:
  xml = G1_LEFT_XML if racket_hand == "left" else G1_RIGHT_XML
  spec = mujoco.MjSpec.from_file(str(xml))
  rm = os.environ.get("ADAPT_RALLY_RACKET_MASS")
  if rm and racket_hand == "right":
    # ADAPT_RALLY_RACKET_MASS = "mass,x,y,z,ixx,iyy,izz,qw,qx,qy,qz": give the racket its mass. The racket's
    # geoms are visual and collision only and the wrist link's inertial is the bare hand's
    # (0.40 kg, 0.0006 kg m^2), so the racket weighed nothing: the wrist's 5 Nm flicked its face to
    # 12 m/s, and its push-back at the strike (ball_physics) spun the hand at ~80 rad/s and blew
    # the simulation up. A welded child body carries the racket's mass at its centre (x, y, z in
    # the wrist link's frame) with its principal inertia about it, the axes turned by q.
    m_, x_, y_, z_, ixx, iyy, izz, qw, qx, qy, qz = (float(v) for v in rm.split(","))
    wrist = spec.body("right_wrist_yaw_link")
    b = wrist.add_body(name="racket_mass", pos=[x_, y_, z_])
    b.mass = m_
    b.inertia = [ixx, iyy, izz]
    b.ipos = [0.0, 0.0, 0.0]
    b.iquat = [qw, qx, qy, qz]
    b.explicitinertial = True
  ext = float(os.environ.get("ADAPT_RALLY_RACKET_EXTEND", "0"))
  if ext and racket_hand == "right":
    # ADAPT_RALLY_RACKET_EXTEND = metres: lengthen the racket along its shaft, butt fixed. The mesh
    # spans 0.612 m (0.019..0.631 along its long axis in the wrist link's frame) with an adult-sized
    # head, so a 27-inch adult racket (0.686 m) is +0.074: the head, its collision cylinder and the
    # face sites move out; the visual mesh moves with them (a gap shows at the grip, renders only).
    u = (0.9334, 0.0018, 0.3588)  # the mesh's principal axis, grip -> tip
    for el in (spec.geom("racket_geom"), spec.geom("tennis_racket_collision"),
               spec.site("racket_point"), spec.site("racket_face")):
      el.pos = [p + ext * a for p, a in zip(el.pos, u)]
  tilt = float(os.environ.get("ADAPT_RALLY_RACKET_TILT_DEG", "0"))
  if tilt and racket_hand == "right":
    # ADAPT_RALLY_RACKET_TILT_DEG = degrees: turn the whole racket (visual, collision, face sites and
    # mass) about the wrist link's y axis, at the grip, toward the hand's +z. The mesh leaves the
    # forearm at ~21 deg, nearly in line with it, so swinging it falls to wrist yaw/pitch (5 Nm), which
    # sat at its limit through the stroke with an adult racket (v34e 4000: 35-57% of steps). LATENT's
    # G1 model mounts it at ~81 deg (face centre at 0.10, 0.40 in this frame): +60 matches it, and the
    # forearm's roll (25 Nm) then swings the racket.
    pivot = np.array([0.0415, -0.003, 0.0])  # the mesh's origin, where LATENT's racket also sits
    h = np.radians(-tilt) / 2  # x toward +z is a negative turn about y
    qr = np.array([np.cos(h), 0.0, np.sin(h), 0.0])
    rot = np.zeros(9); mujoco.mju_quat2Mat(rot, qr); rot = rot.reshape(3, 3)

    def turn(el, has_quat=True):
      el.pos = list(pivot + rot @ (np.asarray(el.pos) - pivot))
      if has_quat:
        q = np.zeros(4); mujoco.mju_mulQuat(q, qr, np.asarray(el.quat, dtype=float)); el.quat = list(q)

    for el in (spec.geom("racket_geom"), spec.geom("tennis_racket_collision"),
               spec.site("racket_point"), spec.site("racket_face")):
      turn(el)
    mb = spec.body("racket_mass")
    if mb is not None:
      turn(mb)
  ys = os.environ.get("ADAPT_RALLY_WRIST_YAW_STOP")
  if ys and racket_hand == "right":
    # ADAPT_RALLY_WRIST_YAW_STOP = "lo,hi" rad: a mechanical stop on the racket wrist's yaw. Its 5 Nm
    # cannot hold an adult racket through the swing (v34i: 0.7-0.9 rad behind its target, 67-81% of
    # steps at the limit around contact), and the joint runs to +-1.61 with nothing to catch it. A
    # player's wrist rests on the end of its range in the lag instead; the stop (the players' core
    # range, -0.74..0.20) does the same, and 5 Nm brings the hand back off it in under 0.1 s.
    lo, hi = (float(v) for v in ys.split(","))
    spec.joint("right_wrist_yaw_joint").range = [lo, hi]
  if os.environ.get("ADAPT_RALLY_HEAD_REAL", "0") == "1":
    # ADAPT_RALLY_HEAD_REAL: the head's collision as big as the head. The XML has a 6 cm sphere at
    # z 0.43; the head mesh spans 0.14 x 0.16 x 0.21 m around (0.008, 0, 0.384) in the torso frame, so
    # a racket could pass through most of it unnoticed - and a racket mounted ~80 deg off the forearm
    # goes through it in the players' follow-throughs.
    h = spec.geom("head_collision")
    h.type = mujoco.mjtGeom.mjGEOM_CAPSULE  # vertical: a capsule's axis is its local z
    h.pos = [0.008, 0.0, 0.38]
    h.size = [0.078, 0.05, 0.0]
  ar = os.environ.get("ADAPT_RALLY_ANKLE_ROLL")
  if ar:
    # ADAPT_RALLY_ANKLE_ROLL = "deg[,solref0,solref1[,dmin,dmax]]": the ankle roll joints' range (+-deg; G1 is 15) and,
    # optionally, how hard their limit is (MuJoCo's solreflimit / solimplimit, default 0.02,1 / 0.9,0.95). With the
    # default soft limit the running stance foot sat 4-7 deg past the 15 deg stop (v66a: inversion p50 19, p90 22
    # deg). A negative solref is a direct stiffness, damping, which the 2 x timestep floor on the time constant
    # does not clamp.
    v = [float(x) for x in ar.split(",")]
    for side in ("left", "right"):
      j = spec.joint(f"{side}_ankle_roll_joint")
      j.range = [-np.radians(v[0]), np.radians(v[0])]
      if len(v) >= 3:
        j.solref_limit = [v[1], v[2]]
      if len(v) >= 5:
        j.solimp_limit = [v[3], v[4], 0.001, 0.5, 2.0]
  return spec


##
# Actuator config.
#
# Effort / armature follow the G1 MJCF defaults (g1_{left,right}racket.xml):
#   hip_pitch / hip_roll / knee: 139 Nm, armature 0.025101925  (7520-22)
#   hip_yaw / waist_yaw:         88 Nm,  armature 0.01017752004 (7520-14)
#   ankle pitch/roll:            50 Nm,  armature 0.00721945    (2x 5020)
#   arm 5020 joints:             25 Nm,  armature 0.003609725
#   wrist pitch/yaw:              5 Nm,  armature 0.00425       (4010)
# Kp/Kd are derived from the same reflected inertia so they stay consistent
# with the XML armature (``k = I * ω_n^2``, ``d = 2 ζ I ω_n``).
##

ROTOR_INERTIAS_5020 = (
  0.139e-4,
  0.017e-4,
  0.169e-4,
)
GEARS_5020 = (
  1,
  1 + (46 / 18),
  1 + (56 / 16),
)
ARMATURE_5020 = reflected_inertia_from_two_stage_planetary(
  ROTOR_INERTIAS_5020, GEARS_5020
)

ROTOR_INERTIAS_7520_14 = (
  0.489e-4,
  0.098e-4,
  0.533e-4,
)
GEARS_7520_14 = (
  1,
  4.5,
  1 + (48 / 22),
)
ARMATURE_7520_14 = reflected_inertia_from_two_stage_planetary(
  ROTOR_INERTIAS_7520_14, GEARS_7520_14
)

ROTOR_INERTIAS_7520_22 = (
  0.489e-4,
  0.109e-4,
  0.738e-4,
)
GEARS_7520_22 = (
  1,
  4.5,
  5,
)
ARMATURE_7520_22 = reflected_inertia_from_two_stage_planetary(
  ROTOR_INERTIAS_7520_22, GEARS_7520_22
)

ROTOR_INERTIAS_4010 = (
  0.068e-4,
  0.0,
  0.0,
)
GEARS_4010 = (
  1,
  5,
  5,
)
ARMATURE_4010 = reflected_inertia_from_two_stage_planetary(
  ROTOR_INERTIAS_4010, GEARS_4010
)

ACTUATOR_5020 = ElectricActuator(
  reflected_inertia=ARMATURE_5020,
  velocity_limit=37.0,
  effort_limit=25.0,
)
ACTUATOR_7520_14 = ElectricActuator(
  reflected_inertia=ARMATURE_7520_14,
  velocity_limit=32.0,
  effort_limit=88.0,
)
ACTUATOR_7520_22 = ElectricActuator(
  reflected_inertia=ARMATURE_7520_22,
  velocity_limit=20.0,
  effort_limit=139.0,
)
ACTUATOR_4010 = ElectricActuator(
  reflected_inertia=ARMATURE_4010,
  velocity_limit=22.0,
  effort_limit=5.0,
)

NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10Hz
DAMPING_RATIO = 2.0

STIFFNESS_5020 = ARMATURE_5020 * NATURAL_FREQ**2
STIFFNESS_7520_14 = ARMATURE_7520_14 * NATURAL_FREQ**2
STIFFNESS_7520_22 = ARMATURE_7520_22 * NATURAL_FREQ**2
STIFFNESS_4010 = ARMATURE_4010 * NATURAL_FREQ**2

DAMPING_5020 = 2.0 * DAMPING_RATIO * ARMATURE_5020 * NATURAL_FREQ
DAMPING_7520_14 = 2.0 * DAMPING_RATIO * ARMATURE_7520_14 * NATURAL_FREQ
DAMPING_7520_22 = 2.0 * DAMPING_RATIO * ARMATURE_7520_22 * NATURAL_FREQ
DAMPING_4010 = 2.0 * DAMPING_RATIO * ARMATURE_4010 * NATURAL_FREQ

G1_ACTUATOR_5020 = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_elbow_joint",
    ".*_shoulder_pitch_joint",
    ".*_shoulder_roll_joint",
    ".*_shoulder_yaw_joint",
    "left_wrist_roll_joint",
  ),
  stiffness=STIFFNESS_5020,
  damping=DAMPING_5020,
  effort_limit=ACTUATOR_5020.effort_limit,
  armature=ACTUATOR_5020.reflected_inertia,
)
G1_ACTUATOR_7520_14 = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_yaw_joint", "waist_yaw_joint"),
  stiffness=STIFFNESS_7520_14,
  damping=DAMPING_7520_14,
  effort_limit=ACTUATOR_7520_14.effort_limit,
  armature=ACTUATOR_7520_14.reflected_inertia,
)
G1_ACTUATOR_7520_22 = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_pitch_joint", ".*_hip_roll_joint", ".*_knee_joint"),
  stiffness=STIFFNESS_7520_22,
  damping=DAMPING_7520_22,
  effort_limit=ACTUATOR_7520_22.effort_limit,
  armature=ACTUATOR_7520_22.reflected_inertia,
)
G1_ACTUATOR_4010 = BuiltinPositionActuatorCfg(
  target_names_expr=("left_wrist_pitch_joint", "left_wrist_yaw_joint"),
  stiffness=STIFFNESS_4010,
  damping=DAMPING_4010,
  effort_limit=ACTUATOR_4010.effort_limit,
  armature=ACTUATOR_4010.reflected_inertia,
)

# Waist pitch/roll and ankles are 4-bar linkages with 2 5020 actuators.
# Due to the parallel linkage, the effective armature at the ankle and waist joints
# is configuration dependent. Since the exact geometry of the linkage is unknown, we
# assume a nominal 1:1 gear ratio. Under this assumption, the joint armature in the
# nominal configuration is approximated as the sum of the 2 actuators' armatures.
# The racket XMLs carry all three waist hinges, so this group is active.
# The hitting wrist, with a torque-speed curve instead of a flat clamp.
#
# The flat clamp is why the policy learnt to return the ball with a wrist flick
# from a standing start. Measured on it: the racket reaches 6.54 m/s while the
# shoulder moves at 0.45, 85% of the racket's speed is added past the wrist
# link, the yaw joint sits at its 5 Nm limit for 91.8% of contacts, and the
# roll joint turns at 77.4 rad/s at the 99th percentile - twice its 37 rad/s
# no-load speed, at full torque. A real motor produces nothing there.
#
# ElectricActuator carries velocity_limit for every joint on this robot and
# nothing consumed it: BuiltinPositionActuatorCfg applies MuJoCo's position
# actuator with actuatorfrcrange, which is a constant. So the limit existed in
# the constants and not in the physics.
#
# Only the right wrist, for two reasons. It is the one that hits, and it is
# outside the stage-2 decoder - the policy commands those three joints
# directly - so changing them leaves every joint the teachers were distilled
# on exactly as it was.
#
# Stall torque is assumed at 1.5x the continuous rating. The constants carry
# the rating and the no-load speed and not the stall figure, so this is a
# choice, and a conservative one: at 2.0x the curve cuts 48.8% of the contacts
# the policy currently makes and at 1.5x it cuts 65.7%. Replace it when the
# datasheet value is known.
WRIST_STALL_FACTOR = 1.5

G1_ACTUATOR_HIT_WRIST_ROLL = DcMotorActuatorCfg(
  target_names_expr=("right_wrist_roll_joint",),
  stiffness=STIFFNESS_5020,
  damping=DAMPING_5020,
  effort_limit=ACTUATOR_5020.effort_limit,
  armature=ACTUATOR_5020.reflected_inertia,
  saturation_effort=ACTUATOR_5020.effort_limit * WRIST_STALL_FACTOR,
  velocity_limit=ACTUATOR_5020.velocity_limit,
)
G1_ACTUATOR_HIT_WRIST = DcMotorActuatorCfg(
  target_names_expr=("right_wrist_pitch_joint", "right_wrist_yaw_joint"),
  stiffness=STIFFNESS_4010,
  damping=DAMPING_4010,
  effort_limit=ACTUATOR_4010.effort_limit,
  armature=ACTUATOR_4010.reflected_inertia,
  saturation_effort=ACTUATOR_4010.effort_limit * WRIST_STALL_FACTOR,
  velocity_limit=ACTUATOR_4010.velocity_limit,
)

G1_ACTUATOR_WAIST = BuiltinPositionActuatorCfg(
  target_names_expr=("waist_pitch_joint", "waist_roll_joint"),
  stiffness=STIFFNESS_5020 * 2,
  damping=DAMPING_5020 * 2,
  effort_limit=ACTUATOR_5020.effort_limit * 2,
  armature=ACTUATOR_5020.reflected_inertia * 2,
)
G1_ACTUATOR_ANKLE = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_ankle_pitch_joint", ".*_ankle_roll_joint"),
  stiffness=STIFFNESS_5020 * 2,
  damping=DAMPING_5020 * 2,
  effort_limit=ACTUATOR_5020.effort_limit * 2,
  armature=ACTUATOR_5020.reflected_inertia * 2,
)

##
# Keyframe config.
##

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0, 0, 0.783675),
  joint_pos={
    ".*_hip_pitch_joint": -0.1,
    ".*_knee_joint": 0.3,
    ".*_ankle_pitch_joint": -0.2,
    ".*_shoulder_pitch_joint": 0.2,
    ".*_elbow_joint": 1.28,
    "left_shoulder_roll_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
  },
  joint_vel={".*": 0.0},
)

KNEES_BENT_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0, 0, 0.76),
  joint_pos={
    ".*_hip_pitch_joint": -0.312,
    ".*_knee_joint": 0.669,
    ".*_ankle_pitch_joint": -0.363,
    ".*_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_pitch_joint": 0.2,
  },
  joint_vel={".*": 0.0},
)

##
# Collision config.
##

# MuJoCo contype/conaffinity bit masks (pair collides iff either bitwise AND is nonzero).
# - 1: default robot / ground contacts
# - 2: racket proxy layer (excludes ball below)
# - 4: tennis ball (does not pair with racket layer)
_COLLISION_MASK_DEFAULT = 1
_COLLISION_MASK_RACKET = 2
RACKET_COLLISION_CONTYPE = _COLLISION_MASK_RACKET
RACKET_COLLISION_CONAFFINITY = _COLLISION_MASK_DEFAULT | _COLLISION_MASK_RACKET

# This enables all collisions, including self collisions.
# Self-collisions are given condim=1 while foot collisions
# are given condim=3.
# ``tennis_racket_collision`` uses a separate layer so it still hits ground/body but not
# ``tennis_ball_geom`` (ball must use contype=4 conaffinity=1 in tennis_ball.xml).
FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype={
    r"^tennis_racket_collision$": RACKET_COLLISION_CONTYPE,
    ".*_collision": _COLLISION_MASK_DEFAULT,
  },
  conaffinity={
    r"^tennis_racket_collision$": RACKET_COLLISION_CONAFFINITY,
    ".*_collision": _COLLISION_MASK_DEFAULT,
  },
  condim={
    r"^(left|right)_foot[1-7]_collision$": 3,
    ".*_collision": 1,
  },
  priority={r"^(left|right)_foot[1-7]_collision$": 1},
  friction={
    r"^(left|right)_foot[1-7]_collision$": (0.6,),
  },
)

FULL_COLLISION_WITHOUT_SELF = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=0,
  conaffinity=1,
  condim={r"^(left|right)_foot[1-7]_collision$": 3, ".*_collision": 1},
  priority={r"^(left|right)_foot[1-7]_collision$": 1},
  friction={r"^(left|right)_foot[1-7]_collision$": (0.6,)},
)

# This disables all collisions except the feet.
# Feet get condim=3, all other geoms are disabled.
FEET_ONLY_COLLISION = CollisionCfg(
  geom_names_expr=(r"^(left|right)_foot[1-7]_collision$",),
  contype=0,
  conaffinity=1,
  condim=3,
  priority=1,
  friction=(0.6,),
)

##
# Final config.
##

G1_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    G1_ACTUATOR_5020,
    G1_ACTUATOR_7520_14,
    G1_ACTUATOR_7520_22,
    G1_ACTUATOR_4010,
    G1_ACTUATOR_HIT_WRIST_ROLL,
    G1_ACTUATOR_HIT_WRIST,
    G1_ACTUATOR_WAIST,
    G1_ACTUATOR_ANKLE,
  ),
  soft_joint_pos_limit_factor=0.9,
)


def _action_scale_for_articulation(
  articulation: EntityArticulationInfoCfg,
) -> dict[str, float]:
  """Compute ``0.25 * effort_limit / stiffness`` for builtin position actuators."""
  scale: dict[str, float] = {}
  for actuator in articulation.actuators:
    # Both kinds carry stiffness and effort_limit; the DC motor adds a
    # torque-speed curve on top, which does not change the action scale.
    s = actuator.stiffness
    e = actuator.effort_limit
    assert e is not None
    for name in actuator.target_names_expr:
      scale[name] = 0.25 * e / s
  return scale


def _effort_limit_dict_for_articulation(
  articulation: EntityArticulationInfoCfg,
) -> dict[str, float]:
  """Map joint name patterns to constant effort limits (Nm) from builtin actuator cfg."""
  limits: dict[str, float] = {}
  for actuator in articulation.actuators:
    e = actuator.effort_limit
    assert e is not None
    for name in actuator.target_names_expr:
      limits[name] = float(e)
  return limits


def g1_builtin_effort_limits_for_joint_names(joint_names: list[str]) -> list[float]:
  """Per-joint builtin effort limits (Nm) in ``joint_names`` order (for deploy / export)."""
  from mjlab.utils.lab_api.string import resolve_matching_names_values

  _, _, values = resolve_matching_names_values(
    _effort_limit_dict_for_articulation(G1_ARTICULATION), joint_names
  )
  return [float(v) for v in values]


def get_g1_robot_cfg(*, racket_hand: RacketHand = "right") -> EntityCfg:
  """Get a fresh G1 robot configuration instance.

  ``racket_hand`` selects ``G1_LEFT_XML`` or ``G1_RIGHT_XML``.
  """
  hand = racket_hand
  return EntityCfg(
    init_state=KNEES_BENT_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=lambda: get_spec(hand),
    articulation=G1_ARTICULATION,
  )


G1_ACTION_SCALE: dict[str, float] = _action_scale_for_articulation(G1_ARTICULATION)


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_g1_robot_cfg())

  viewer.launch(robot.spec.compile())
