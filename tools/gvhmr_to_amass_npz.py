"""Convert a GVHMR ``hmr4d_results.pt`` into the AMASS-style ``.npz``
``retarget_smpl_clips.py`` already reads.

GVHMR regresses SMPL, not SMPL-X, but the two agree on the body: ``global_orient``
(3) followed by ``body_pose`` (63 = 21 joints) is exactly the 66-column prefix of
SMPL's axis-angle pose, which is what ``smpl_clip_to_smplx_data`` slices. The
hands GVHMR does not predict are left at zero, as they already are for every
other source here.

We take ``smpl_params_global``: those are expressed in GVHMR's gravity-aligned
world frame, so the feet stay on a level floor, which is what the retargeter and
the tracker both assume. ``smpl_params_incam`` is camera-relative and would tilt
with the camera.

That world frame is **Y-up**, while GMR, MuJoCo and every other clip here are
Z-up. Skipping the conversion does not look like an error: the clip retargets,
the joint limits stay clean, and only the fact that the "height" of both feet
wandered over a metre gave it away - we had been reading the player's run up and
down the court as vertical motion. So rotate +90 deg about X on the way in.

    python tools/gvhmr_to_amass_npz.py \
        --src $GVHMR_ROOT/outputs/demo/tennis/hmr4d_results.pt \
        --dst data/video_smpl/tennis.npz --fps 30
"""

from __future__ import annotations
from _paths import GMR_ROOT

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

# GVHMR's world is Y-up; ours is Z-up. y -> z, z -> -y.
Y_UP_TO_Z_UP = Rotation.from_euler("x", 90, degrees=True)


def rotate_world(
  global_orient: np.ndarray, transl: np.ndarray, betas: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
  """Re-express a SMPL trajectory in a world frame rotated by ``Y_UP_TO_Z_UP``.

  SMPL places a vertex at ``R_root (x - J0) + J0 + t``, where ``J0`` is the rest
  pelvis and belongs to the body model, not to the world. Rotating the world by
  ``R`` therefore is not just ``t -> R t``: the pivot has to be rotated too, so
  ``t -> R (J0 + t) - J0`` while ``R_root -> R R_root``.
  """
  import smplx

  bm = smplx.create(str(SMPLX_FOLDER), "smplx", gender="neutral", use_pca=False)
  j0 = (
    bm(betas=torch.tensor(betas).float().view(1, -1))
    .joints.detach()
    .numpy()[0, 0]
  )
  root = Rotation.from_rotvec(global_orient)
  return (
    (Y_UP_TO_Z_UP * root).as_rotvec().astype(np.float32),
    (Y_UP_TO_Z_UP.apply(j0 + transl) - j0).astype(np.float32),
  )


SMPLX_FOLDER = str(GMR_ROOT / "assets/body_models")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--src", required=True, help="GVHMR hmr4d_results.pt")
  parser.add_argument("--dst", required=True, help="Output .npz")
  parser.add_argument("--fps", type=float, required=True, help="Source video fps")
  parser.add_argument("--gender", default="neutral")
  args = parser.parse_args()

  res = torch.load(args.src, map_location="cpu")["smpl_params_global"]
  body_pose = res["body_pose"].numpy().astype(np.float32)      # (T, 63)
  global_orient = res["global_orient"].numpy().astype(np.float32)  # (T, 3)
  transl = res["transl"].numpy().astype(np.float32)            # (T, 3)
  # betas are regressed per frame but describe one body; average them so the
  # retargeter's height estimate does not jitter frame to frame.
  betas = res["betas"].numpy().astype(np.float32).mean(axis=0)

  betas = np.pad(betas, (0, max(0, 16 - betas.shape[0])))[:16]
  global_orient, transl = rotate_world(global_orient, transl, betas)

  poses = np.concatenate([global_orient, body_pose], axis=1)   # (T, 66)
  out = Path(args.dst)
  out.parent.mkdir(parents=True, exist_ok=True)
  np.savez(
    out,
    poses=poses,
    trans=transl,
    betas=betas,
    gender=args.gender,
    mocap_framerate=np.float32(args.fps),
  )
  print(f"Wrote {out}: {poses.shape[0]} frames at {args.fps} fps "
        f"({poses.shape[0] / args.fps:.1f} s)")


if __name__ == "__main__":
  main()
