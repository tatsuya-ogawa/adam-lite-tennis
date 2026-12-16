"""Retarget SMPL/SMPL-X motion onto the Unitree G1, emitting the same GMR-style
pickles as ``retarget_tennis_mocap.py``.

Handles two inputs:

* a SMPLOlympics clip bundle (``joblib`` dict of clips with ``pose_aa`` etc.), and
* AMASS-style ``.npz`` files (``poses`` / ``trans`` / ``betas``).

SMPL's 24-joint axis-angle pose maps onto SMPL-X without loss for the body:
index 0 is the root and 1..21 are exactly SMPL-X's ``body_pose`` joints, while
SMPL's last two entries are the hands, which SMPL-X models separately.

    $GMR_ROOT/.venv/bin/python tools/retarget_smpl_clips.py \
        --src /path/to/smplolympics_tennis --dst data/smplolympics_tennis_g1
"""

from __future__ import annotations
from _paths import GMR_ROOT

import argparse
import pickle
from pathlib import Path

import mujoco
import numpy as np
import smplx
import torch
from scipy.spatial.transform import Rotation, Slerp

from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting.params import ROBOT_XML_DICT
from general_motion_retargeting.utils.smpl import get_smplx_data_offline_fast

from retarget_tennis_mocap import body_states_from_qpos

SMPLX_FOLDER = Path(str(GMR_ROOT / "assets/body_models"))


def smpl_clip_to_smplx_data(clip: dict) -> tuple[dict, str]:
  """SMPLOlympics clip -> the dict GMR's SMPL-X helpers expect."""
  pose_aa = np.asarray(clip["pose_aa"], dtype=np.float32)
  if pose_aa.shape[1] < 66:
    raise ValueError(f"pose_aa must have >= 66 columns, got {pose_aa.shape}")
  betas = np.asarray(clip["beta"], dtype=np.float32).reshape(-1)
  if betas.shape[0] < 16:
    betas = np.pad(betas, (0, 16 - betas.shape[0]))
  gender = str(clip.get("gender", "neutral"))
  if gender not in ("neutral", "male", "female"):
    gender = "neutral"
  data = {
    "root_orient": pose_aa[:, 0:3],
    "pose_body": pose_aa[:, 3:66],
    "trans": np.asarray(clip["root_trans_offset"], dtype=np.float32),
    "betas": betas[:16],
    "mocap_frame_rate": torch.tensor(int(clip.get("fps", 30))),
  }
  return data, gender


def amass_npz_to_smplx_data(path: Path) -> tuple[dict, str]:
  raw = np.load(path, allow_pickle=True)
  if "pose_body" in raw:  # already SMPL-X (AMASS "stageii")
    data = {
      "root_orient": np.asarray(raw["root_orient"], dtype=np.float32),
      "pose_body": np.asarray(raw["pose_body"], dtype=np.float32),
      "trans": np.asarray(raw["trans"], dtype=np.float32),
      "betas": np.asarray(raw["betas"], dtype=np.float32).reshape(-1)[:16],
      "mocap_frame_rate": torch.tensor(int(raw.get("mocap_frame_rate", 30))),
    }
    gender = str(raw["gender"]) if "gender" in raw else "neutral"
    return data, gender
  poses = np.asarray(raw["poses"], dtype=np.float32)
  clip = {
    "pose_aa": poses,
    "root_trans_offset": raw["trans"],
    "beta": raw["betas"],
    "gender": str(raw["gender"]) if "gender" in raw else "neutral",
    "fps": int(raw["mocap_framerate"]) if "mocap_framerate" in raw else 30,
  }
  return smpl_clip_to_smplx_data(clip)


def run_body_model(data: dict, gender: str):
  body_model = smplx.create(
    str(SMPLX_FOLDER), "smplx", gender=gender, use_pca=False
  )
  n = data["pose_body"].shape[0]
  output = body_model(
    betas=torch.tensor(data["betas"]).float().view(1, -1),
    global_orient=torch.tensor(data["root_orient"]).float(),
    body_pose=torch.tensor(data["pose_body"]).float(),
    transl=torch.tensor(data["trans"]).float(),
    left_hand_pose=torch.zeros(n, 45).float(),
    right_hand_pose=torch.zeros(n, 45).float(),
    jaw_pose=torch.zeros(n, 3).float(),
    leye_pose=torch.zeros(n, 3).float(),
    reye_pose=torch.zeros(n, 3).float(),
    return_full_pose=True,
  )
  return body_model, output


def resample_qpos(qpos: np.ndarray, src_fps: float, tgt_fps: float) -> np.ndarray:
  """Resample a ``[root_pos, root_quat_wxyz, dof]`` trajectory onto a new rate.

  ``get_smplx_data_offline_fast`` only interpolates when the target rate is
  *lower* than the source; asked to go 30 Hz -> 50 Hz it silently keeps the
  frames and relabels the rate, which plays the clip 1.67x too fast. Resampling
  the retargeted ``qpos`` instead keeps the solve at the source rate and makes
  the timing explicit.
  """
  if abs(src_fps - tgt_fps) < 1e-6 or qpos.shape[0] < 2:
    return qpos
  n_src = qpos.shape[0]
  duration = (n_src - 1) / src_fps
  n_tgt = int(round(duration * tgt_fps)) + 1
  src_t = np.arange(n_src) / src_fps
  tgt_t = np.linspace(0.0, duration, n_tgt)

  out = np.zeros((n_tgt, qpos.shape[1]), dtype=qpos.dtype)
  linear_cols = list(range(0, 3)) + list(range(7, qpos.shape[1]))
  for c in linear_cols:
    out[:, c] = np.interp(tgt_t, src_t, qpos[:, c])

  key_rots = Rotation.from_quat(qpos[:, 3:7][:, [1, 2, 3, 0]])  # wxyz -> xyzw
  slerped = Slerp(src_t, key_rots)(tgt_t).as_quat()  # xyzw
  out[:, 3:7] = slerped[:, [3, 0, 1, 2]]
  return out


def ground_qpos(model: mujoco.MjModel, qpos: np.ndarray, clearance: float = 0.0) -> float:
  """Drop the trajectory so the lowest foot rests on z=0, and return the shift.

  A monocular reconstruction is only defined up to where the camera thinks the
  world origin is: GVHMR's global frame has gravity pointing the right way but
  puts the floor wherever it likes, which for our tennis clip was a metre above
  the robot's feet. The tracker resets the robot onto the reference pose, so a
  buried reference means the very first physics step pushes it out of the ground
  and every env terminates. The frame is gravity-aligned, so one constant offset
  is the whole correction.

  The 1st percentile rather than the minimum absorbs the occasional frame where
  IK drives a foot through the floor without dragging the entire clip up with it.
  """
  data = mujoco.MjData(model)
  feet = [
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b)
    for b in ("left_ankle_roll_link", "right_ankle_roll_link")
  ]
  heights = np.empty(qpos.shape[0], dtype=np.float64)
  for t in range(qpos.shape[0]):
    data.qpos[:] = qpos[t]
    mujoco.mj_forward(model, data)
    heights[t] = min(data.xpos[f][2] for f in feet)
  shift = float(np.percentile(heights, 1.0)) - clearance
  qpos[:, 2] -= shift
  return shift


def retarget_clip(
  name: str,
  data: dict,
  gender: str,
  out_path: Path,
  robot: str,
  target_fps: float,
  model: mujoco.MjModel,
  ground: bool,
) -> dict:
  body_model, output = run_body_model(data, gender)
  human_height = float(1.66 + 0.1 * data["betas"][0])

  src_fps = float(int(data["mocap_frame_rate"]))
  # Solve at the source rate, then resample the robot trajectory ourselves.
  frames, _ = get_smplx_data_offline_fast(
    data, body_model, output, tgt_fps=int(src_fps)
  )
  retargeter = GMR(
    actual_human_height=human_height, src_human="smplx", tgt_robot=robot
  )
  qpos = np.stack([retargeter.retarget(frame) for frame in frames])
  qpos = resample_qpos(qpos, src_fps, target_fps)
  fps = target_fps
  ground_shift = ground_qpos(model, qpos) if ground else 0.0

  pos, quat, lin_vel, ang_vel, names = body_states_from_qpos(model, qpos, fps)
  motion = {
    "fps": fps,
    "root_pos": qpos[:, :3].astype(np.float32),
    "root_rot": qpos[:, 3:7][:, [1, 2, 3, 0]].astype(np.float32),
    "dof_pos": qpos[:, 7:].astype(np.float32),
    "link_position": pos,
    "link_orientation": quat,
    "link_velocity": lin_vel,
    "link_angular_velocity": ang_vel,
    "link_body_list": names,
    "source_clip": name,
    "human_height": human_height,
    "ground_shift": ground_shift,
  }
  out_path.parent.mkdir(parents=True, exist_ok=True)
  with out_path.open("wb") as f:
    pickle.dump(motion, f)
  return motion


def load_clips(src: Path) -> list[tuple[str, dict, str]]:
  """Yield (name, smplx_data, gender) for every clip under ``src``."""
  if src.is_dir():
    return [
      (p.stem, *amass_npz_to_smplx_data(p)) for p in sorted(src.glob("*.npz"))
    ]
  import joblib

  bundle = joblib.load(src)
  if not isinstance(bundle, dict):
    raise TypeError(f"Expected a dict of clips in {src}, got {type(bundle)}")
  clips = []
  for key, clip in bundle.items():
    data, gender = smpl_clip_to_smplx_data(clip)
    clips.append((str(key), data, gender))
  return clips


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--src", required=True, help="SMPLOlympics bundle or AMASS dir")
  parser.add_argument("--dst", required=True)
  parser.add_argument("--robot", default="unitree_g1")
  parser.add_argument("--target-fps", type=float, default=50.0)
  parser.add_argument("--prefix", default="", help="Prepended to each output name")
  parser.add_argument(
    "--no-ground",
    action="store_true",
    help="Keep the source's vertical origin instead of resting the feet on z=0",
  )
  args = parser.parse_args()

  clips = load_clips(Path(args.src))
  if not clips:
    raise SystemExit(f"No clips found in {args.src}")

  model = mujoco.MjModel.from_xml_path(str(ROBOT_XML_DICT[args.robot]))
  dst = Path(args.dst)

  for i, (name, data, gender) in enumerate(clips, 1):
    out = dst / f"{args.prefix}{name}.pkl"
    motion = retarget_clip(
      name, data, gender, out, args.robot, args.target_fps, model, not args.no_ground
    )
    n = motion["dof_pos"].shape[0]
    print(
      f"[{i}/{len(clips)}] {name} ({gender}, h={motion['human_height']:.2f} m) -> "
      f"{out.name}: {n} frames @ {motion['fps']:.0f} Hz ({n / motion['fps']:.1f} s), "
      f"grounded by {motion['ground_shift']:+.3f} m",
      flush=True,
    )


if __name__ == "__main__":
  main()
