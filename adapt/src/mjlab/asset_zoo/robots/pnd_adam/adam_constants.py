"""PNDbotics Adam Lite constants (racket in the right hand), laid out like h2_constants.py.

The MJCF (xmls/adam_rightracket.xml) is built from the mujoco_menagerie Adam Lite model (via GMR's copy) by
LATENT_mjlab tools/build_adam_mjcf.py: the G1's body / joint / collision / site names, the Adam's one wrist joint (a
twist about the forearm) as <side>_wrist_roll_joint, and the G1's wrist pitch / yaw as dummy joints locked to
+-0.02 rad so the tasks keep their 29 joints. Effort limits are the model's (actuatorfrcrange).

Estimated here: armatures, scaled from the G1's by the effort rating (as h2_constants.py). The ankle roll is 12 Nm
on the real robot - weak for 58 kg (the G1 has 50 Nm); ADAPT_ADAM_ANKLE_ROLL_EFFORT overrides it for the study.
Gains follow the G1's rule: kp = armature * (10 Hz * 2 pi)^2, kd = 2 * 2.0 * armature * omega.
"""

import os
from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

ADAM_RIGHT_XML: Path = MJLAB_SRC_PATH / "asset_zoo" / "robots" / "pnd_adam" / "xmls" / "adam_rightracket.xml"
assert ADAM_RIGHT_XML.exists()


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(ADAM_RIGHT_XML))
  rm = os.environ.get("ADAPT_RALLY_RACKET_MASS")
  if rm:
    # ADAPT_RALLY_RACKET_MASS = "mass,x,y,z,ixx,iyy,izz,qw,qx,qy,qz", as g1_constants.py: the racket's geoms carry
    # no mass (density 0 / the wrist yaw link is a 0.02 kg dummy), so the racket weighed nothing. A welded child
    # body of the wrist yaw link carries its mass at (x, y, z) with its principal inertia, axes turned by q.
    # Adult racket here: 0.30 kg, centre 0.24 m from the hand along grip -> face centre (0.145, -0.003, -0.387),
    # i.e. 0.30,0.084,-0.003,-0.225,0.0015,0.0175,0.0175,0.822,0,0.569,0 (x axis = the shaft).
    m_, x_, y_, z_, ixx, iyy, izz, qw, qx, qy, qz = (float(v) for v in rm.split(","))
    b = spec.body("right_wrist_yaw_link").add_body(name="racket_mass", pos=[x_, y_, z_])
    b.mass = m_
    b.inertia = [ixx, iyy, izz]
    b.ipos = [0.0, 0.0, 0.0]
    b.iquat = [qw, qx, qy, qz]
    b.explicitinertial = True
  return spec


NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10 Hz, as the G1
DAMPING_RATIO = 2.0
ANKLE_ROLL_EFFORT = float(os.environ.get("ADAPT_ADAM_ANKLE_ROLL_EFFORT", "12.0"))
# ADAPT_ADAM_ANKLE_PITCH_EFFORT: overrides the ankle pitch limit (MJCF 40 Nm; the G1 has 50) for the study. The
# action scale keeps 40 Nm, so a 40 Nm policy fine-tunes with the same action meaning.
ANKLE_PITCH_EFFORT = float(os.environ.get("ADAPT_ADAM_ANKLE_PITCH_EFFORT", "40.0"))
# ADAPT_ADAM_WAIST_KP_SCALE: multiplies the waist joints' stiffness and damping (default 1: kp 79 Nm/rad). The
# action scale keeps the unscaled stiffness, so a policy trained at 1 means the same targets.
WAIST_KP_SCALE = float(os.environ.get("ADAPT_ADAM_WAIST_KP_SCALE", "1.0"))

# (joint names, effort limit Nm, armature estimate kg m^2). G1 reference: 139 Nm <-> 0.0251, 88 <-> 0.0102,
# 25 <-> 0.0036, 5 <-> 0.0043.
_GROUPS = (
  ((".*_hip_pitch_joint", ".*_knee_joint"), 230.0, 0.04),
  ((".*_hip_roll_joint",), 160.0, 0.028),
  ((".*_hip_yaw_joint",), 105.0, 0.015),
  ((".*_ankle_pitch_joint",), ANKLE_PITCH_EFFORT, 0.012),
  ((".*_ankle_roll_joint",), ANKLE_ROLL_EFFORT, 0.008),
  (("waist_roll_joint", "waist_pitch_joint", "waist_yaw_joint"), 110.0, 0.02),
  ((".*_shoulder_pitch_joint", ".*_shoulder_roll_joint", ".*_shoulder_yaw_joint"), 65.0, 0.01),
  ((".*_elbow_joint",), 30.0, 0.005),
  ((".*_wrist_roll_joint", ".*_wrist_pitch_joint", ".*_wrist_yaw_joint"), 6.4, 0.003),
)

def _kp_scale(names) -> float:
  return WAIST_KP_SCALE if names[0].startswith("waist") else 1.0


ADAM_ACTUATORS = tuple(
  BuiltinPositionActuatorCfg(
    target_names_expr=names,
    stiffness=arm * NATURAL_FREQ**2 * _kp_scale(names),
    damping=2.0 * DAMPING_RATIO * arm * NATURAL_FREQ * _kp_scale(names),
    effort_limit=effort,
    armature=arm,
  )
  for names, effort, arm in _GROUPS
)

ADAM_ARTICULATION = EntityArticulationInfoCfg(actuators=ADAM_ACTUATORS, soft_joint_pos_limit_factor=0.9)

# Knees bent; the pelvis height puts the soles on the floor (build_adam_mjcf.py geometry: 0.896 m). The Adam's elbow
# bends negative (range -2..0).
KNEES_BENT_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0, 0, 0.90),
  joint_pos={
    ".*_hip_pitch_joint": -0.3,
    ".*_knee_joint": 0.6,
    ".*_ankle_pitch_joint": -0.3,
    ".*_elbow_joint": -1.0,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_pitch_joint": 0.2,
  },
  joint_vel={".*": 0.0},
)

# Same masks as the G1 (g1_constants.py): racket on its own layer so it meets the ground and body, not the ball.
_COLLISION_MASK_DEFAULT = 1
_COLLISION_MASK_RACKET = 2
FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype={r"^tennis_racket_collision$": _COLLISION_MASK_RACKET, ".*_collision": _COLLISION_MASK_DEFAULT},
  conaffinity={r"^tennis_racket_collision$": _COLLISION_MASK_DEFAULT | _COLLISION_MASK_RACKET,
               ".*_collision": _COLLISION_MASK_DEFAULT},
  condim={r"^(left|right)_foot[1-7]_collision$": 3, ".*_collision": 1},
  priority={r"^(left|right)_foot[1-7]_collision$": 1},
  friction={r"^(left|right)_foot[1-7]_collision$": (0.6,)},
)


def get_adam_robot_cfg() -> EntityCfg:
  """A fresh Adam Lite configuration (racket in the right hand)."""
  return EntityCfg(
    init_state=KNEES_BENT_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=ADAM_ARTICULATION,
  )


# ADAPT_ADAM_ANKLE_ROLL_SCALE_EFFORT: the ankle roll effort used for its action scale only (default: the effort
# limit). Set it to 12 to fine-tune a 12 Nm policy at a higher limit without rescaling its ankle roll actions.
_ANKLE_ROLL_SCALE_EFFORT = float(os.environ.get("ADAPT_ADAM_ANKLE_ROLL_SCALE_EFFORT", str(ANKLE_ROLL_EFFORT)))
ADAM_ACTION_SCALE: dict[str, float] = {
  n: 0.25 * (_ANKLE_ROLL_SCALE_EFFORT if "ankle_roll" in n else 40.0 if "ankle_pitch" in n else a.effort_limit)
  / (a.stiffness / _kp_scale(a.target_names_expr))
  for a in ADAM_ACTUATORS for n in a.target_names_expr
}
