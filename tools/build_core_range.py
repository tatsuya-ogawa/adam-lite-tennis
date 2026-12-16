"""The core of the players' joint range over their judged swings, for narrowing the policy's.

For each of the swinging arm's joints and the waist's yaw: the p_lo..p_hi percentiles of the
angle over every frame of the judged swing windows (preparation, stroke and follow-through),
widened by a margin. Written beside human_range_v1.json (p0.5..p99.5 + 5 deg), which stays the
outer limit; the training narrows a joint to this core with a probability that grows.

    cd adapt && uv run python ../tools/build_core_range.py
"""
from _paths import DATA
import argparse, glob, json, math
import numpy as np

JOINTS = ["waist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
          "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"]
ap = argparse.ArgumentParser()
ap.add_argument("--refs", default=str(DATA / "amp_swings_v2"))
ap.add_argument("--lo", type=float, default=10.0)
ap.add_argument("--hi", type=float, default=90.0)
ap.add_argument("--margin-deg", type=float, default=5.0)
ap.add_argument("--wide", default=str(DATA / "swings/human_range_v1.json"))
ap.add_argument("--out", default=str(DATA / "swings/human_range_core_v1.json"))
a = ap.parse_args()
rows = []
for f in sorted(glob.glob(a.refs + "/*.npz")):
  z = np.load(f); jn = [str(x) for x in z["joint_names"]]
  rows.append(z["joint_pos"][:, [jn.index(j) for j in JOINTS]])
X = np.concatenate(rows)
wide = json.load(open(a.wide))["limits"]
m = math.radians(a.margin_deg)
lim = {}
for i, j in enumerate(JOINTS):
  lo, hi = np.percentile(X[:, i], [a.lo, a.hi])
  lo, hi = lo - m, hi + m
  if j in wide:  # never wider than the outer limit
    lo, hi = max(lo, wide[j][0]), min(hi, wide[j][1])
  lim[j] = [float(lo), float(hi)]
  print(f"{j:28s} core {math.degrees(lo):6.0f} .. {math.degrees(hi):5.0f}   outer {math.degrees(wide[j][0]):6.0f} .. {math.degrees(wide[j][1]):5.0f}")
json.dump({"source": f"{a.refs} all frames, p{a.lo:g}..p{a.hi:g} + {a.margin_deg:g} deg, inside {a.wide}", "limits": lim}, open(a.out, "w"), indent=1)
print(f"{len(X)} frames -> {a.out}")
