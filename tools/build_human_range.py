"""The players' joint ranges for the upper body, as the clamp on the policy's targets.

Over every frame of the reference swing windows: each listed joint's p0.5..p99.5 widened by a
margin, elbows capped at straight (81.98 deg) so they cannot bend backwards. human_range_v1.json
was the forehands alone; with backhands the right arm crosses the body, which those limits forbade
(right shoulder roll stopped at +0.12 rad).

    cd adapt && uv run python ../tools/build_human_range.py --refs <dir> --out <json>
    then: tools/build_core_range.py --refs <dir> --wide <json> --out <core json>
"""
from _paths import DATA
import argparse, glob, json
import numpy as np

JOINTS = ["waist_yaw_joint",
          "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
          "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
          "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
          "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"]
ELBOW_MAX = 1.4308209207849514

ap = argparse.ArgumentParser()
ap.add_argument("--refs", default=str(DATA / "amp_swings_fb_v1"))
ap.add_argument("--margin-deg", type=float, default=5.0)
ap.add_argument("--out", default=str(DATA / "swings/human_range_fb_v1.json"))
ap.add_argument("--elbow-max", type=float, default=ELBOW_MAX,
                help="the straight-arm cap; G1 1.4308. H2: 1.491 (its straightest elbow is 1.383 by the shoulder-elbow-"
                     "wrist points, plus the G1's 6 deg between that and its cap)")
a = ap.parse_args()
fs = sorted(glob.glob(a.refs + "/*.npz"))
q = []
for f in fs:
  z = np.load(f); n = [str(x) for x in z["joint_names"]]
  q.append(z["joint_pos"][:, [n.index(j) for j in JOINTS]])
q = np.concatenate(q); m = np.radians(a.margin_deg)
lim = {}
for k, j in enumerate(JOINTS):
  lo, hi = np.percentile(q[:, k], 0.5) - m, np.percentile(q[:, k], 99.5) + m
  if "elbow" in j:
    hi = min(hi, a.elbow_max)
  lim[j] = [float(lo), float(hi)]
json.dump({"source": f"{a.refs} ({len(fs)} windows), p0.5..p99.5 + {a.margin_deg:g} deg; elbows capped at straight", "limits": lim},
          open(a.out, "w"), indent=1)
old = json.load(open(str(DATA / "swings/human_range_v1.json")))["limits"]
print(f"{len(fs)} windows, {len(q)} frames -> {a.out}")
for j in JOINTS:
  if "right" in j or "waist" in j:
    print(f"  {j:28s} forehands {np.degrees(old[j][0]):+5.0f}..{np.degrees(old[j][1]):+5.0f} deg   now {np.degrees(lim[j][0]):+5.0f}..{np.degrees(lim[j][1]):+5.0f}")
