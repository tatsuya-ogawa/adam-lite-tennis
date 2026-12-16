"""Retarget Tennis-MoCap BVH clips onto the Unitree G1 and emit GMR-style pickles.

Run with GMR's interpreter, e.g.

    $GMR_ROOT/.venv/bin/python tools/retarget_tennis_mocap.py \
        --src <Tennis-MoCap checkout>/data --dst data/tennis_mocap_g1

GMR's own ``bvh_to_robot.py`` stores only ``root_pos`` / ``root_rot`` / ``dof_pos``
and leaves ``link_body_list`` as ``None``. mjlab's motion loader needs per-body
world poses, so this script additionally runs MuJoCo forward kinematics on the
retargeted ``qpos`` and finite-differences the result.
"""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting.params import ROBOT_XML_DICT
from general_motion_retargeting.utils.lafan1 import load_bvh_file


def body_states_from_qpos(
  model: mujoco.MjModel, qpos: np.ndarray, fps: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
  """Forward-kinematics every frame, then difference for velocities."""
  data = mujoco.MjData(model)
  n_frames = qpos.shape[0]
  n_bodies = model.nbody
  pos = np.zeros((n_frames, n_bodies, 3), dtype=np.float32)
  quat = np.zeros((n_frames, n_bodies, 4), dtype=np.float32)  # wxyz

  for t in range(n_frames):
    data.qpos[:] = qpos[t]
    mujoco.mj_forward(model, data)
    pos[t] = data.xpos
    quat[t] = data.xquat

  lin_vel = (np.gradient(pos, axis=0) * fps).astype(np.float32)

  # Angular velocity in the world frame from successive orientations.
  ang_vel = np.zeros_like(lin_vel)
  rot = Rotation.from_quat(quat.reshape(-1, 4)[:, [1, 2, 3, 0]]).as_matrix()
  rot = rot.reshape(n_frames, n_bodies, 3, 3)
  if n_frames > 1:
    rel = np.einsum("tbij,tbkj->tbik", rot[1:], rot[:-1])
    rotvec = Rotation.from_matrix(rel.reshape(-1, 3, 3)).as_rotvec()
    rotvec = rotvec.reshape(n_frames - 1, n_bodies, 3) * fps
    ang_vel[:-1] = rotvec
    ang_vel[1:-1] = 0.5 * (rotvec[:-1] + rotvec[1:])
    ang_vel[-1] = rotvec[-1]

  names = [
    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or f"body_{i}"
    for i in range(n_bodies)
  ]
  return pos, quat, lin_vel, ang_vel, names


def retarget_one(
  bvh_path: Path,
  out_path: Path,
  robot: str,
  target_fps: float,
  model: mujoco.MjModel,
) -> dict:
  frames, human_height = load_bvh_file(str(bvh_path), format="tennismocap")
  retargeter = GMR(
    src_human="bvh_tennismocap",
    tgt_robot=robot,
    actual_human_height=human_height,
  )

  qpos = np.stack([retargeter.retarget(frame) for frame in frames])

  # The BVH files are 100 Hz; mjlab tracking clips are consumed at the control
  # rate, so decimate by an integer factor after solving every source frame.
  src_fps = 100.0
  step = max(1, int(round(src_fps / target_fps)))
  qpos = qpos[::step]
  fps = src_fps / step

  pos, quat, lin_vel, ang_vel, names = body_states_from_qpos(model, qpos, fps)

  motion = {
    "fps": fps,
    "root_pos": qpos[:, :3].astype(np.float32),
    "root_rot": qpos[:, 3:7][:, [1, 2, 3, 0]].astype(np.float32),  # wxyz -> xyzw
    "dof_pos": qpos[:, 7:].astype(np.float32),
    "link_position": pos,
    "link_orientation": quat,
    "link_velocity": lin_vel,
    "link_angular_velocity": ang_vel,
    "link_body_list": names,
    "source_bvh": bvh_path.name,
  }
  out_path.parent.mkdir(parents=True, exist_ok=True)
  with out_path.open("wb") as f:
    pickle.dump(motion, f)
  return motion


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--src", required=True, help="BVH file or directory of BVH files")
  parser.add_argument("--dst", required=True, help="Output directory for .pkl clips")
  parser.add_argument("--robot", default="unitree_g1")
  parser.add_argument("--target-fps", type=float, default=50.0)
  parser.add_argument("--limit", type=int, default=0, help="Stop after N clips (0 = all)")
  parser.add_argument(
    "--skip-existing",
    action="store_true",
    help="Leave clips whose .pkl is already present, so a batch can be resumed",
  )
  parser.add_argument(
    "--shard",
    default="0/1",
    help="'i/N': take every Nth clip starting at i, so N workers can run side by side",
  )
  parser.add_argument(
    "--ik-config",
    default="",
    help="IK config to use instead of the registered bvh_tennismocap one (e.g. the v2 with a mirrored left arm)",
  )
  args = parser.parse_args()
  if args.ik_config:
    # GMR resolves its config through the registry; point it at the one asked for.
    from general_motion_retargeting.params import IK_CONFIG_DICT
    IK_CONFIG_DICT["bvh_tennismocap"][args.robot] = Path(args.ik_config)

  shard_index, shard_count = (int(x) for x in args.shard.split("/"))
  if not 0 <= shard_index < shard_count:
    raise SystemExit(f"--shard must be 'i/N' with 0 <= i < N, got {args.shard}")

  src = Path(args.src)
  bvh_files = sorted(src.glob("*.bvh")) if src.is_dir() else [src]
  if args.limit:
    bvh_files = bvh_files[: args.limit]
  bvh_files = bvh_files[shard_index::shard_count]
  if not bvh_files:
    raise SystemExit(f"No .bvh files under {src}")

  model = mujoco.MjModel.from_xml_path(str(ROBOT_XML_DICT[args.robot]))
  dst = Path(args.dst)

  for i, bvh in enumerate(bvh_files, 1):
    out = dst / (bvh.stem.replace(" ", "_") + ".pkl")
    if args.skip_existing and out.exists():
      print(f"[{i}/{len(bvh_files)}] {bvh.name}: already retargeted", flush=True)
      continue
    t0 = time.time()
    motion = retarget_one(bvh, out, args.robot, args.target_fps, model)
    n = motion["dof_pos"].shape[0]
    print(
      f"[{i}/{len(bvh_files)}] {bvh.name} -> {out.name}: "
      f"{n} frames @ {motion['fps']:.0f} Hz ({n / motion['fps']:.1f} s) "
      f"in {time.time() - t0:.1f} s",
      flush=True,
    )


if __name__ == "__main__":
  main()
