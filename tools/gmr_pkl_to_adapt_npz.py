"""Convert GMR-style retargeted pickles into AdaPT / mjlab tracking ``.npz`` clips.

Run with AdaPT's interpreter so that ``mjlab`` is importable:

    adapt/.venv/bin/python tools/gmr_pkl_to_adapt_npz.py \
        --src data/tennis_mocap_g1 --dst adapt/dataset/tennis_mocap

The heavy lifting is AdaPT's own ``convert_gmr_pkl_to_mjlab_npz_arrays``; this
script only supplies the two things it cannot infer: which bodies the tracking
command follows, and which ``dof_pos`` column each of the robot's 27 replay
joints lives in.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from mjlab.tasks.adapt_tennis.motionio import (
  convert_gmr_pkl_to_mjlab_npz_arrays,
  load_gmr_pkl_dict,
)
from mjlab.tasks.adapt_tennis.replay_joint_names import G1_REPLAY_JOINT_NAMES_29

# Column order of ``dof_pos`` as produced by GMR's ``unitree_g1`` model
# (assets/unitree_g1/g1_mocap_29dof.xml), i.e. Unitree's stock 29-DoF ordering.
GMR_G1_DOF_NAMES: tuple[str, ...] = (
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
)

# GMR's ``unitree_h2`` model (assets/unitree_h2/h2_rightracket.xml, LATENT tools/build_h2_mjcf.py): the same 29
# names, but the H2's ankle is roll then pitch, so the two ankle columns swap.
GMR_H2_DOF_NAMES: tuple[str, ...] = tuple(
  n.replace("ankle_pitch", "ANKLE_X").replace("ankle_roll", "ankle_pitch").replace("ANKLE_X", "ankle_roll")
  for n in GMR_G1_DOF_NAMES
)

# ``motion_cmd.body_names`` from mjlab.tasks.adapt_tennis.config.g1.env_cfgs.
ADAPT_BODY_NAMES: tuple[str, ...] = (
  "pelvis",
  "left_hip_roll_link",
  "left_knee_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_link",
  "right_ankle_roll_link",
  "torso_link",
  "left_shoulder_roll_link",
  "left_elbow_link",
  "left_wrist_yaw_link",
  "right_shoulder_roll_link",
  "right_elbow_link",
  "right_wrist_yaw_link",
)


# GMR's ``pnd_adam_tennis`` model (assets/pnd_adam_tennis/adam_rightracket.xml, LATENT tools/build_adam_mjcf.py): the
# 29 names (wrist pitch / yaw are dummies locked at 0), legs as the G1, waist roll-pitch-yaw.
GMR_ADAM_DOF_NAMES: tuple[str, ...] = (
  GMR_G1_DOF_NAMES[:12] + ("waist_roll_joint", "waist_pitch_joint", "waist_yaw_joint") + GMR_G1_DOF_NAMES[15:]
)

# The H2's sole hangs from ankle_pitch_link (one link below ankle_roll_link): both are kept.
H2_BODY_NAMES: tuple[str, ...] = ADAPT_BODY_NAMES + ("left_ankle_pitch_link", "right_ankle_pitch_link")
ROBOT = "g1"


def robot_model():
  if ROBOT == "h2":
    from mjlab.asset_zoo.robots.unitree_h2.h2_constants import get_spec as h2_spec
    return h2_spec().compile()
  if ROBOT == "adam":
    from mjlab.asset_zoo.robots.pnd_adam.adam_constants import get_spec as adam_spec
    return adam_spec().compile()
  from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec
  return get_spec(racket_hand="right").compile()


def quats_wxyz(
  data: dict, body_names: tuple[str, ...], n_frames: int
) -> np.ndarray:
  """Tracked bodies' world orientations, taken verbatim as wxyz."""
  link_names = [str(x) for x in data["link_body_list"]]
  ori = np.asarray(data["link_orientation"], dtype=np.float32)
  if ori.shape[-1] != 4:
    raise ValueError(f"link_orientation must be quaternions, got {ori.shape}")
  idx = [link_names.index(b) for b in body_names]
  return ori[:n_frames, idx, :]


def check_self_consistent(arrays: dict, tol_pos: float = 1e-3, tol_rad: float = 1e-2) -> None:
  """Fail loudly if the joint targets and the body targets disagree.

  A clip is only trainable if driving AdaPT's own G1 with ``joint_pos`` (and the
  anchor body's pose) reproduces ``body_pos_w`` / ``body_quat_w``. When they
  disagree the two sets of tracking targets contradict each other, the policy
  settles for a compromise, and the tracking errors sit flat at a large value
  for the whole run - which is exactly how a silently permuted quaternion
  presented itself here.
  """
  import mujoco

  model = robot_model()
  data = mujoco.MjData(model)
  joint_names = [
    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)
  ]
  qadr = {n: int(model.jnt_qposadr[i]) for i, n in enumerate(joint_names) if n}
  body_names = [str(b) for b in arrays["body_names"]]
  body_id = {b: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in body_names}

  joint_pos, pos, quat = arrays["joint_pos"], arrays["body_pos_w"], arrays["body_quat_w"]
  worst_pos = worst_rot = 0.0
  for t in range(0, joint_pos.shape[0], max(1, joint_pos.shape[0] // 8)):
    data.qpos[:] = 0.0
    data.qpos[0:3] = pos[t, 0]
    data.qpos[3:7] = quat[t, 0]
    for col, name in enumerate(G1_REPLAY_JOINT_NAMES_29):
      data.qpos[qadr[name]] = joint_pos[t, col]
    mujoco.mj_forward(model, data)
    for i, b in enumerate(body_names):
      worst_pos = max(worst_pos, float(np.linalg.norm(data.xpos[body_id[b]] - pos[t, i])))
      dot = abs(float(data.xquat[body_id[b]] @ quat[t, i]))
      worst_rot = max(worst_rot, 2.0 * float(np.arccos(min(1.0, dot))))
  if worst_pos > tol_pos or worst_rot > tol_rad:
    raise ValueError(
      f"Clip is not self-consistent under AdaPT's {ROBOT.upper()}: body position off by "
      f"{worst_pos:.4f} m, orientation by {np.degrees(worst_rot):.2f} deg."
    )


def joint_dof_indices() -> tuple[int, ...]:
  order = {"h2": GMR_H2_DOF_NAMES, "adam": GMR_ADAM_DOF_NAMES}.get(ROBOT, GMR_G1_DOF_NAMES)
  missing = [n for n in G1_REPLAY_JOINT_NAMES_29 if n not in order]
  if missing:
    raise KeyError(f"Replay joints absent from the GMR dof order: {missing}")
  return tuple(order.index(n) for n in G1_REPLAY_JOINT_NAMES_29)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--src", required=True, help="Directory of GMR .pkl clips")
  parser.add_argument("--dst", required=True, help="Output directory for .npz clips")
  parser.add_argument(
    "--min-frames",
    type=int,
    default=50,
    help="Skip clips shorter than this many frames",
  )
  parser.add_argument(
    "--no-verify",
    action="store_true",
    help="Skip the forward-kinematics self-consistency check on each clip",
  )
  parser.add_argument("--robot", default="g1", choices=("g1", "h2", "adam"),
                      help="h2: GMR's unitree_h2 pickles (ankle columns swapped, ankle_pitch_link bodies added); "
                           "adam: GMR's pnd_adam_tennis pickles")
  parser.add_argument("--skip-head", type=int, default=0,
                      help="drop this many frames at the start (GMR's IK walks in from the origin; v2_trim dropped 3)")
  parser.add_argument("--sole-z", type=float, default=None,
                      help="re-ground: shift each clip so the lower ankle_pitch_link's 1st percentile height is this "
                           "(H2: 0.054, the sole's depth below the link; GMR grounds ankle_roll_link at 0); Adam: 0.0636 on ankle_roll_link")
  args = parser.parse_args()
  global ROBOT
  ROBOT = args.robot
  bodies = H2_BODY_NAMES if ROBOT == "h2" else ADAPT_BODY_NAMES

  src = Path(args.src)
  dst = Path(args.dst)
  dst.mkdir(parents=True, exist_ok=True)
  cols = joint_dof_indices()

  pkls = sorted(src.glob("*.pkl"))
  if not pkls:
    raise SystemExit(f"No .pkl files under {src}")

  total_frames = 0
  written = 0
  for pkl in pkls:
    data = load_gmr_pkl_dict(pkl)
    arrays = convert_gmr_pkl_to_mjlab_npz_arrays(
      data,
      body_names=bodies,
      joint_dof_indices=cols,
      fps_override=float(data.get("fps", 50.0)),
    )
    n = int(arrays["joint_pos"].shape[0])
    if n < args.min_frames:
      print(f"  skip {pkl.name}: only {n} frames")
      continue
    # AdaPT's converter guesses whether link_orientation is wxyz or xyzw from
    # which component has the largest mean magnitude over the clip. Tennis swings
    # rotate the body far enough that w stops dominating, and the guess then
    # permutes a perfectly good wxyz quaternion - it misfired on 60% of the
    # (body, clip) pairs here. Our pickles are always wxyz, so take them straight.
    arrays["body_quat_w"] = quats_wxyz(data, bodies, arrays["joint_pos"].shape[0])
    if args.skip_head:
      arrays = {k: (v[args.skip_head:] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n else v)
                for k, v in arrays.items()}
      n = int(arrays["joint_pos"].shape[0])
    if args.sole_z is not None and ROBOT in ("h2", "adam"):
      foot = "ankle_pitch_link" if ROBOT == "h2" else "ankle_roll_link"
      feet = [bodies.index(f"left_{foot}"), bodies.index(f"right_{foot}")]
      dz = args.sole_z - float(np.percentile(arrays["body_pos_w"][:, feet, 2].min(1), 1.0))
      arrays["body_pos_w"] = arrays["body_pos_w"].copy(); arrays["body_pos_w"][..., 2] += dz

    # Name the columns so MotionLoader can match by name instead of by index,
    # which keeps the clip valid if the robot XML's ordering ever changes.
    arrays["body_names"] = np.array(bodies)
    arrays["joint_names"] = np.array(G1_REPLAY_JOINT_NAMES_29)
    if not args.no_verify:
      check_self_consistent(arrays)
    out = dst / (pkl.stem + ".npz")
    np.savez(out, **arrays)
    total_frames += n
    written += 1

  fps = 50.0
  print(
    f"Wrote {written} clips to {dst} "
    f"({total_frames} frames = {total_frames / fps / 60:.1f} min at {fps:.0f} Hz)"
  )


if __name__ == "__main__":
  main()
