"""Score a monocular reconstruction against a second calibrated view.

CalTennis ships no pose labels, only synchronized video and full camera
calibration, and is meant to be evaluated "label-free via multi-view
consistency". That works here without writing a triangulator: run GVHMR
separately on two views of the same moment, push each camera-frame SMPL result
out to the shared world frame with that camera's own extrinsics, and see whether
the two agree. Disagreement is error, because both are estimates of one body.

The comparison is on camera-frame (``smpl_params_incam``) output, not GVHMR's
own world frame, which it fixes up to an arbitrary yaw and origin per video and
which would therefore need aligning first.

    python tools/check_multiview_consistency.py \
        --a outputs/demo/cal_E/hmr4d_results.pt --a-calib .../E/calib.json \
        --b outputs/demo/cal_W/hmr4d_results.pt --b-calib .../W/calib.json
"""

from __future__ import annotations
from _paths import GMR_ROOT

import argparse
import json

import numpy as np
import torch

SMPLX_FOLDER = str(GMR_ROOT / "assets/body_models")
# SMPL-X joint indices, and the names for the per-joint report.
JOINTS = {
  "pelvis": 0, "L_knee": 4, "R_knee": 5, "L_ankle": 7, "R_ankle": 8,
  "L_shoulder": 16, "R_shoulder": 17, "L_elbow": 18, "R_elbow": 19,
  "L_wrist": 20, "R_wrist": 21,
}


def world_joints(result_path: str, calib_path: str) -> tuple[np.ndarray, np.ndarray]:
  """SMPL-X joints of one view, expressed in the shared world frame."""
  import smplx

  res = torch.load(result_path, map_location="cpu")
  p = res["smpl_params_incam"]
  bm = smplx.create(SMPLX_FOLDER, "smplx", gender="neutral", use_pca=False)
  n = p["body_pose"].shape[0]
  out = bm(
    betas=p["betas"].mean(dim=0, keepdim=True).expand(n, -1),
    global_orient=p["global_orient"],
    body_pose=p["body_pose"],
    transl=p["transl"],
    left_hand_pose=torch.zeros(n, 45), right_hand_pose=torch.zeros(n, 45),
    jaw_pose=torch.zeros(n, 3), leye_pose=torch.zeros(n, 3),
    reye_pose=torch.zeros(n, 3), expression=torch.zeros(n, 10),
  )
  j_cam = out.joints.detach().numpy()[:, : max(JOINTS.values()) + 1]

  calib = json.load(open(calib_path))
  r_c2w = np.asarray(calib["R_c2w"])
  t_c2w = np.asarray(calib["t_c2w"])
  j_world = j_cam @ r_c2w.T + t_c2w
  return j_world, np.asarray(res["K_fullimg"][0])


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--a", required=True); ap.add_argument("--a-calib", required=True)
  ap.add_argument("--b", required=True); ap.add_argument("--b-calib", required=True)
  ap.add_argument("--max-shift", type=int, default=240,
                  help="Frames of sync slack to search over, either direction")
  args = ap.parse_args()

  ja, ka = world_joints(args.a, args.a_calib)
  jb, kb = world_joints(args.b, args.b_calib)
  for tag, k, path in (("A", ka, args.a_calib), ("B", kb, args.b_calib)):
    true_f = json.load(open(path))["K"][0][0]
    print(f"  view {tag}: GVHMR assumed f={k[0][0]:7.1f} px, calibration says "
          f"f={true_f:7.1f} px  ({k[0][0] / true_f:.2f}x)")

  # The two recordings start at slightly different instants; find the shift that
  # agrees best rather than trusting the filenames to the frame.
  best = None
  for s in range(-args.max_shift, args.max_shift + 1):
    a = ja[max(0, s):] if s >= 0 else ja[: s]
    b = jb[: len(a)] if s >= 0 else jb[-s:][: len(a)]
    n = min(len(a), len(b))
    if n < 30:
      continue
    d = np.linalg.norm(a[:n] - b[:n], axis=-1).mean()
    if best is None or d < best[0]:
      best = (d, s, a[:n], b[:n])

  err, shift, a, b = best
  print(f"\n  best sync shift: {shift:+d} frames ({shift / 60 * 1000:+.0f} ms), "
        f"{len(a)} frames compared")
  print(f"  mean joint disagreement between the two views: {err * 100:.1f} cm")
  root = np.linalg.norm(a[:, 0] - b[:, 0], axis=-1)
  print(f"  pelvis position disagreement: {root.mean() * 100:.1f} cm "
        f"(median {np.median(root) * 100:.1f})")

  # Root-relative, which separates "the body is in the wrong place" from
  # "the body is in the wrong pose".
  ar = a - a[:, :1]
  br = b - b[:, :1]
  print("\n  per-joint, root-relative (pose error alone):")
  for name, idx in JOINTS.items():
    d = np.linalg.norm(ar[:, idx] - br[:, idx], axis=-1)
    print(f"    {name:12s} {d.mean() * 100:5.1f} cm")


if __name__ == "__main__":
  main()
