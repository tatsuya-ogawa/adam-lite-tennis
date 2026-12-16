"""Cut the judged swings out of their clips, one short clip per swing, for AMP to learn from.

Each window is the span the scorer judged: from 1.0 s before the hand's speed peak to 0.8 s
after it. Only swings answered YES are used; a YES tagged backhand, ground or turn would be
left out too (there were none). The windows are written as clips in the motion format, so
the expert sampler draws from them unchanged - and, since each is the same length, every
swing counts the same. Each also records ``peak_index``, the frame of the hand's speed peak
within the window, so the discriminator can be told where in the stroke a frame is.

    cd adapt && uv run python ../tools/build_swing_windows.py
"""
from _paths import ADAPT, ANNOTATIONS, DATA
import argparse, json, os
from pathlib import Path
import numpy as np

ANN = ANNOTATIONS
SRC = str(ADAPT / "dataset/caltennis_v2_trim")
KEYS = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(DATA / "amp_swings_v2"))
ap.add_argument("--before", type=float, default=1.0)
ap.add_argument("--after", type=float, default=0.8)
ap.add_argument("--exclude-tags", default="backhand,ground,turn")
ap.add_argument("--ground-z", type=float, default=0.0,
                help="shift each window up/down so the lower foot's median height is this (m); 0 leaves it. Some "
                     "reconstructions float: their shadows sit apart from the feet (lower foot 0.18 m at p90 vs 0.08)")
ap.add_argument("--min-speed", type=float, default=0.0,
                help="drop windows whose hand speed (relative to the pelvis) peaks below this, m/s: slow swings "
                     "pull a stroke that already stops at the ball toward stopping")
ap.add_argument("--max-ankle-pitch", type=float, default=0.0,
                help="drop windows where either ankle pitches toe-down past this (rad; G1 limit 0.52): tiptoe "
                     "finishes, which the scorer flagged as likely to topple the G1 - for the legs' references")
ap.add_argument("--kind", default="forehand", choices=("forehand", "backhand", "all"),
                help="the detector's call (swing_candidates.json); backhands drop the 'forehand' tag, not 'backhand'")
ap.add_argument("--src-map", default="",
                help="read the clips from other copies of the labelled datasets, 'old=new,...' (e.g. the H2 retargets: "
                     "caltennis_v2_trim=caltennis_h2_v2_trim); the frame indices must match (same fps, same head trim)")
a = ap.parse_args()
if a.kind == "backhand" and a.exclude_tags == "backhand,ground,turn":
  a.exclude_tags = "forehand,ground,turn"
L = json.loads((ANN / "swing_labels.json").read_text())["labels"]
CJ = json.loads((ANN / "swing_candidates.json").read_text()); C = CJ["clips"]
SRCS = [x for x in CJ.get("sources", [SRC]) if x]  # later candidates came from more datasets than the first
for kv in filter(None, a.src_map.split(",")):
  old, new = kv.split("=")
  SRCS = [x.replace(old, new) for x in SRCS]
print("sources:", SRCS)
bad = set(a.exclude_tags.split(",")) if a.exclude_tags else set()
os.makedirs(a.out, exist_ok=True)
def lift(z, lo, hi):
  if not a.ground_z:
    return {}
  bn = [str(x) for x in z["body_names"]]
  fz = z["body_pos_w"][lo:hi][:, [bn.index("left_ankle_roll_link"), bn.index("right_ankle_roll_link")], 2]
  p = z["body_pos_w"][lo:hi].copy(); p[..., 2] += a.ground_z - float(np.median(fz.min(1)))
  return {"body_pos_w": p}


n = frames = 0
for clip, ss in C.items():
  z = None
  for s in ss:
    sid = f"{clip}_{s['frame']:05d}"
    rec = L.get(sid, {})
    if a.kind != "all" and s.get("kind", "forehand") != a.kind:
      continue
    # A YES confirmed on a second look stands even with a tag that would drop it.
    if rec.get("label") != "yes" or (set(rec.get("tags", [])) & bad and not rec.get("rechecked")):
      continue
    if z is None:
      z = np.load(next(f"{d}/{clip}.npz" for d in SRCS if os.path.exists(f"{d}/{clip}.npz")))
    fps = float(z["fps"]); T = len(z["joint_pos"])
    lo = max(0, s["frame"] - int(a.before * fps)); hi = min(T, s["frame"] + int(a.after * fps) + 1)
    bn = [str(x) for x in z["body_names"]]; jn = [str(x) for x in z["joint_names"]]
    if a.min_speed:
      rel = z["body_pos_w"][:, bn.index("right_wrist_yaw_link")] - z["body_pos_w"][:, bn.index("pelvis")]
      v = np.linalg.norm(np.gradient(rel, 1 / fps, axis=0), axis=1)
      if v[max(0, s["frame"] - 3):s["frame"] + 4].max() < a.min_speed:
        continue
    if a.max_ankle_pitch:
      ap_ = z["joint_pos"][lo:hi][:, [jn.index("left_ankle_pitch_joint"), jn.index("right_ankle_pitch_joint")]]
      if ap_.max() > a.max_ankle_pitch:
        continue
    np.savez(f"{a.out}/{sid}.npz", fps=z["fps"], body_names=z["body_names"], joint_names=z["joint_names"],
             peak_index=np.int64(s["frame"] - lo), swing_kind=np.int64(s.get("kind", "forehand") == "backhand"),
             **{**{k: z[k][lo:hi] for k in KEYS}, **lift(z, lo, hi)})
    n += 1; frames += hi - lo
print(f"{n} swing windows, {frames} frames ({frames / 50:.0f} s) -> {a.out}")
