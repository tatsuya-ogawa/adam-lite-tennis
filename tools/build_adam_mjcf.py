"""Build the PNDbotics Adam Lite MJCF for the tennis tasks, laid out like g1_rightracket.xml / h2_rightracket.xml.

The source is GMR's assets/pnd_adam_lite/adam_lite.xml (the mujoco_menagerie model, MIT). What it does, so the code
finds the names it knows from the G1:
  - bodies and joints renamed to the G1's (hipPitch_Left -> left_hip_pitch_joint, thighLeft -> left_hip_yaw_link,
    toeLeft -> left_ankle_roll_link, torso -> torso_link, ...); the free joint is floating_base_joint
  - the Adam's only wrist joint (wristYaw, a twist about the forearm) becomes <side>_wrist_roll_joint on
    <side>_wrist_roll_link, given the G1's range (+-1.972; the source leaves it unlimited)
  - the G1's wrist pitch / yaw are added as two dummy joints locked to +-0.02 rad on light links 0.25 m down the
    forearm (the hand end), <side>_wrist_pitch_link / <side>_wrist_yaw_link, so the tasks keep their 29 joint
    names and right_wrist_yaw_link (an end-effector body of the tracker) exists; the Adam's wrist is in effect the
    twist only
  - every mesh kept as a visual geom (no contacts); the source's primitive collision geoms dropped; collision
    capsules named as on the G1 fitted to the meshes (as build_h2_mjcf.py); seven sole capsules per foot
  - the G1's racket on right_wrist_yaw_link: the G1's hand-frame placement turned +90 deg about y (the G1's
    forearm is the wrist frame's +x, the Adam's its -z; both elbows hinge about y), grip at the hand end
  - the G1's sites and sensors

    python3 tools/build_adam_mjcf.py <adam_lite.xml> <out dir: .../asset_zoo/robots/pnd_adam/xmls>
"""
from _paths import ADAPT
import re, shutil, sys
from pathlib import Path

import mujoco
import numpy as np

SRC = Path(sys.argv[1]).resolve(); OUT = Path(sys.argv[2]).resolve()
G1_ASSETS = Path(str(ADAPT / "src/mjlab/asset_zoo/robots/unitree_g1/xmls/assets"))
(OUT / "assets").mkdir(parents=True, exist_ok=True)
for f in (SRC.parent / "assets").iterdir():
  shutil.copy(f, OUT / "assets" / f.name)
shutil.copy(G1_ASSETS / "23_25deg.stl", OUT / "assets" / "23_25deg.stl")

spec = mujoco.MjSpec.from_file(str(SRC))
spec.modelname = "adam_rightracket"
spec.compiler.meshdir = str(OUT / "assets"); spec.compiler.texturedir = str(OUT / "assets")
for k in list(spec.keys) + list(spec.actuators) + list(spec.sensors) + list(spec.excludes) + list(spec.pairs):
  spec.delete(k)

BODY = {"pelvis": "pelvis", "waistRoll": "waist_roll_link", "waistPitch": "waist_pitch_link", "torso": "torso_link"}
JOINT = {"waistRoll": "waist_roll_joint", "waistPitch": "waist_pitch_joint", "waistYaw": "waist_yaw_joint"}
for S, s in (("Left", "left"), ("Right", "right")):
  BODY.update({f"hipPitch{S}": f"{s}_hip_pitch_link", f"hipRoll{S}": f"{s}_hip_roll_link", f"thigh{S}": f"{s}_hip_yaw_link",
               f"shin{S}": f"{s}_knee_link", f"anklePitch{S}": f"{s}_ankle_pitch_link", f"toe{S}": f"{s}_ankle_roll_link",
               f"shoulderPitch{S}": f"{s}_shoulder_pitch_link", f"shoulderRoll{S}": f"{s}_shoulder_roll_link",
               f"shoulderYaw{S}": f"{s}_shoulder_yaw_link", f"elbow{S}": f"{s}_elbow_link", f"wristYaw{S}": f"{s}_wrist_roll_link"})
  JOINT.update({f"hipPitch_{S}": f"{s}_hip_pitch_joint", f"hipRoll_{S}": f"{s}_hip_roll_joint", f"hipYaw_{S}": f"{s}_hip_yaw_joint",
                f"kneePitch_{S}": f"{s}_knee_joint", f"anklePitch_{S}": f"{s}_ankle_pitch_joint", f"ankleRoll_{S}": f"{s}_ankle_roll_joint",
                f"shoulderPitch_{S}": f"{s}_shoulder_pitch_joint", f"shoulderRoll_{S}": f"{s}_shoulder_roll_joint",
                f"shoulderYaw_{S}": f"{s}_shoulder_yaw_joint", f"elbow_{S}": f"{s}_elbow_joint", f"wristYaw_{S}": f"{s}_wrist_roll_joint"})
for b in spec.bodies:
  if b.name in BODY:
    b.name = BODY[b.name]
for j in spec.joints:
  if j.name in JOINT:
    j.name = JOINT[j.name]
for s in spec.sites:
  spec.delete(s)

# meshes by body -> vertices (for fitting), from the renamed source
m0 = spec.copy().compile()

def verts(body, zmax=None):
  b = m0.body(body).id; out = []
  for g in range(m0.ngeom):
    if m0.geom_bodyid[g] == b and m0.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
      mid = m0.geom_dataid[g]; v = m0.mesh_vert[m0.mesh_vertadr[mid]:m0.mesh_vertadr[mid] + m0.mesh_vertnum[mid]]
      R = np.zeros(9); mujoco.mju_quat2Mat(R, m0.geom_quat[g]); out.append(v @ R.reshape(3, 3).T + m0.geom_pos[g])
  return np.concatenate(out)

# geoms: meshes -> visual, primitives dropped
for b in spec.bodies:
  for g in list(b.geoms):
    if g.type != mujoco.mjtGeom.mjGEOM_MESH:
      spec.delete(g); continue
    g.contype = 0; g.conaffinity = 0; g.group = 2; g.density = 0; g.name = ""

pel = spec.body("pelvis")
for j in list(pel.joints):
  spec.delete(j)
pel.add_freejoint(name="floating_base_joint")

for j in spec.joints:
  if j.type == mujoco.mjtJoint.mjJNT_HINGE:
    j.damping = [0.05, 0, 0]; j.frictionloss = 0.2; j.actfrclimited = 0
    if j.name.endswith("wrist_roll_joint"):
      j.limited = 1; j.range = [-1.972222054, 1.972222054]

# dummy wrist pitch / yaw at the hand end (0.25 m down the forearm), locked to +-0.02 rad
HAND_Z = -0.25
for s in ("left", "right"):
  wp = spec.body(f"{s}_wrist_roll_link").add_body(name=f"{s}_wrist_pitch_link", pos=[0, 0, HAND_Z], mass=0.02,
                                                   inertia=[1e-5, 1e-5, 1e-5], explicitinertial=1)
  wp.add_joint(name=f"{s}_wrist_pitch_joint", axis=[0, 1, 0], range=[-0.02, 0.02], limited=1, damping=[0.05, 0, 0], frictionloss=0.2)
  wy = wp.add_body(name=f"{s}_wrist_yaw_link", mass=0.02, inertia=[1e-5, 1e-5, 1e-5], explicitinertial=1)
  wy.add_joint(name=f"{s}_wrist_yaw_joint", axis=[1, 0, 0], range=[-0.02, 0.02], limited=1, damping=[0.05, 0, 0], frictionloss=0.2)

def capsule(body, name, rq=80, v=None):
  v = verts(body) if v is None else v; c = v.mean(0); u, s_, vt = np.linalg.svd(v - c, full_matrices=False); ax = vt[0]
  t = (v - c) @ ax; lo, hi = np.percentile(t, [5, 95])
  d = np.linalg.norm((v - c) - np.outer(t, ax), axis=1); r = float(np.percentile(d, rq))
  a = c + ax * (lo + r * 0.5); b_ = c + ax * (hi - r * 0.5)
  spec.body(body).add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[r, 0, 0], fromto=np.r_[a, b_],
                           group=3, rgba=[0.2, 0.6, 0.2, 0.3], contype=1, conaffinity=1, condim=1)

capsule("pelvis", "pelvis_collision")
capsule("torso_link", "torso_collision", rq=70)
for s in ("left", "right"):
  capsule(f"{s}_hip_roll_link", f"{s}_hip_collision")
  capsule(f"{s}_hip_yaw_link", f"{s}_thigh_collision")
  capsule(f"{s}_knee_link", f"{s}_shin_collision", rq=70)
  capsule(f"{s}_shoulder_yaw_link", f"{s}_shoulder_yaw_collision")
  capsule(f"{s}_elbow_link", f"{s}_elbow_yaw_collision")
  capsule(f"{s}_wrist_roll_link", f"{s}_wrist_collision")
  # sole: seven capsules over the footprint of the foot link's lowest 1.5 cm (its frame is level at zero pose)
  fv = verts(f"{s}_ankle_roll_link"); zmin = fv[:, 2].min(); sole = fv[fv[:, 2] < zmin + 0.015]
  x0, x1 = np.percentile(sole[:, 0], [1, 99]); y0, y1 = np.percentile(sole[:, 1], [2, 98]); r = 0.01; z = zmin + r
  fb = spec.body(f"{s}_ankle_roll_link")
  for k, (yy, xa, xb) in enumerate(((y0, x1 - 0.05, x1), (y0 + 0.25 * (y1 - y0), x0, x1), (y0 + 0.4 * (y1 - y0), x0, x1),
                                    (0.5 * (y0 + y1), x0, x1), (y0 + 0.6 * (y1 - y0), x0, x1), (y0 + 0.75 * (y1 - y0), x0, x1),
                                    (y1, x1 - 0.05, x1)), 1):
    fb.add_geom(name=f"{s}_foot{k}_collision", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[r, 0, 0],
                fromto=[xa + r, yy, z, xb - r, yy, z], group=3, rgba=[0.2, 0.6, 0.2, 0.3], contype=1, conaffinity=1, condim=1)
  fb.add_site(name=f"{s}_foot", pos=[0.5 * (x0 + x1), 0.5 * (y0 + y1), zmin])
  print(f"{s} sole: x {x0:+.3f}..{x1:+.3f} y {y0:+.3f}..{y1:+.3f} z {zmin:+.3f} (below ankle_roll_link)")

# racket: the G1's wrist_yaw_link placement (forearm +x, palm 0.08 out) turned into the Adam's hand frame (forearm -z),
# palm 0.03 below the dummy links (the hand cap's centre, 0.28 down the forearm)
Q = np.array([np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0])  # +90 deg about y: x -> -z
RQ = np.zeros(9); mujoco.mju_quat2Mat(RQ, Q); RQ = RQ.reshape(3, 3)
PALM_G1, PALM = np.array([0.08, 0, 0]), np.array([0, 0, -0.03])
def P(p): return RQ @ (np.asarray(p, float) - PALM_G1) + PALM
def Qm(q): o = np.zeros(4); mujoco.mju_mulQuat(o, Q, np.asarray(q, float)); return o
w = spec.body("right_wrist_yaw_link")
spec.add_mesh(name="23_25deg", file="23_25deg.stl")
HEAD = [0.4367835, -0.003, 0.145]; FACE_Q = [0, 0, -0.7071068, 0.7071068]
w.add_geom(name="racket_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="23_25deg", pos=P([0.0415, -0.003, 0]), quat=Q,
           contype=0, conaffinity=0, group=2, density=0, rgba=[0.8, 0.8, 0.8, 1])
w.add_geom(name="tennis_racket_collision", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.15, 0.02, 0], pos=P(HEAD), quat=Qm(FACE_Q),
           group=3, rgba=[0.2, 0.6, 0.2, 0.3], contype=1, conaffinity=1, condim=1)
w.add_site(name="racket_point", pos=P(HEAD), size=[0.005, 0, 0])
w.add_site(name="racket_face", pos=P(HEAD), quat=Qm(FACE_Q), size=[0.005, 0, 0])
w.add_site(name="right_palm", pos=PALM, size=[0.01, 0, 0])
pel.add_site(name="imu_in_pelvis", pos=[0.0, 0, -0.05], size=[0.01, 0, 0])
spec.body("torso_link").add_site(name="imu_in_torso", pos=[0.0, 0, 0.15], size=[0.01, 0, 0])

for b1, b2 in (("pelvis", "left_hip_roll_link"), ("pelvis", "right_hip_roll_link"), ("pelvis", "left_hip_yaw_link"),
               ("pelvis", "right_hip_yaw_link"), ("left_elbow_link", "left_wrist_roll_link"),
               ("right_elbow_link", "right_wrist_roll_link"), ("torso_link", "pelvis"), ("waist_pitch_link", "pelvis"),
               ("torso_link", "left_shoulder_yaw_link"), ("torso_link", "right_shoulder_yaw_link")):
  spec.add_exclude(bodyname1=b1, bodyname2=b2)
spec.add_sensor(name="imu_ang_vel", type=mujoco.mjtSensor.mjSENS_GYRO, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu_in_pelvis")
spec.add_sensor(name="imu_lin_vel", type=mujoco.mjtSensor.mjSENS_VELOCIMETER, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu_in_pelvis")
spec.add_sensor(name="imu_lin_acc", type=mujoco.mjtSensor.mjSENS_ACCELEROMETER, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu_in_pelvis")
spec.add_sensor(name="root_angmom", type=mujoco.mjtSensor.mjSENS_SUBTREEANGMOM, objtype=mujoco.mjtObj.mjOBJ_BODY, objname="pelvis")

xml = OUT / "adam_rightracket.xml"
txt = spec.to_xml()
txt = re.sub(r'meshdir="[^"]*"', 'meshdir="assets"', txt, count=1); txt = re.sub(r'texturedir="[^"]*"', 'texturedir="assets"', txt, count=1)
xml.write_text(txt)
m = mujoco.MjModel.from_xml_path(str(xml))
hinges = [m.joint(i).name for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
print(f"wrote {xml}: {len(hinges)} hinge joints, mass {m.body_subtreemass[1]:.1f} kg, "
      f"{sum(1 for g in range(m.ngeom) if m.geom_contype[g])} collision geoms")
print(hinges)
