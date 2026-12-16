"""Find the swings in the reference clips, and tell forehand from backhand.

A swing is a peak in the racket hand's speed relative to the pelvis - the pelvis's own travel
is subtracted, so running does not count, while the trunk's turn, which is part of the
stroke, does. At the peak the hand's sideways direction, in the pelvis's heading frame, says
which stroke it is for a right-hander: moving right-to-left across the body is a forehand,
left-to-right a backhand. Direction is used rather than where the hand is, because at the
fastest point of a stroke the hand can be on either side of the body.

The scorer counted the returns in every clip, by kind; --validate compares against those
counts and sweeps the speed threshold. Counts are of returns, not swings, so a missed or
shadow swing makes the detector look worse than it is - the notes record several.

    cd adapt && uv run python ../tools/detect_swings.py --validate
"""
from __future__ import annotations
from _paths import ADAPT, ANNOTATIONS, DATA

import argparse
import glob
import json
import os

import numpy as np
from scipy.signal import find_peaks

SRC = str(ADAPT / "dataset/caltennis_v2_trim")
SCORES = str(ANNOTATIONS / "reference_clips.json")


def yaw_frame(q: np.ndarray) -> np.ndarray:
  """Rotation taking world vectors into the pelvis's heading frame (yaw only). q is (T, 4) wxyz."""
  w, x, y, z = q.T
  yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
  c, s = np.cos(yaw), np.sin(yaw)
  R = np.zeros((len(q), 3, 3)); R[:, 0, 0] = c; R[:, 0, 1] = s; R[:, 1, 0] = -s; R[:, 1, 1] = c; R[:, 2, 2] = 1
  return R


def swings(path: str, height: float, smooth: int = 3) -> list[dict]:
  z = np.load(path); bn = [str(x) for x in z["body_names"]]; fps = float(z["fps"])
  pel = z["body_pos_w"][:, bn.index("pelvis")]; hand = z["body_pos_w"][:, bn.index("right_wrist_yaw_link")]
  rel = hand - pel
  if smooth > 1:
    k = np.ones(smooth) / smooth
    rel = np.stack([np.convolve(rel[:, i], k, mode="same") for i in range(3)], 1)
  v = np.gradient(rel, 1 / fps, axis=0)
  speed = np.linalg.norm(v, axis=1)
  peaks, _ = find_peaks(speed, height=height, distance=int(0.8 * fps))
  R = yaw_frame(z["body_quat_w"][:, bn.index("pelvis")])
  out = []
  for p in peaks:
    vl = R[p] @ v[p]          # x forward, y left
    out.append({"frame": int(p), "time": round(p / fps, 2), "speed": round(float(speed[p]), 2),
                "kind": "forehand" if vl[1] > 0 else "backhand", "lateral_speed": round(float(vl[1]), 2)})
  return out


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--validate", action="store_true")
  ap.add_argument("--height", type=float, default=0.0, help="speed threshold, m/s (0: pick the best from validation)")
  ap.add_argument("--out", default=str(DATA / "swings/candidates.json"))
  ap.add_argument("--src", default="",
                  help="comma-separated dataset dirs to detect in, every clip, at --height (no scored clips to validate against)")
  args = ap.parse_args()
  if args.src:
    if not args.height:
      raise SystemExit("--src needs --height: new clips have no counts to pick a threshold from")
    det = {}
    for src in args.src.split(","):
      for f in sorted(glob.glob(src + "/*.npz")):
        det[os.path.basename(f)[:-4]] = swings(f, args.height)
    n_f = sum(s["kind"] == "forehand" for v in det.values() for s in v)
    n = sum(len(v) for v in det.values())
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"threshold": args.height, "sources": args.src.split(","), "clips": det}, open(args.out, "w"), indent=1)
    print(f"wrote {args.out}: {n} candidates ({n_f} forehand, {n - n_f} backhand) from {len(det)} clips")
    return
  A = json.load(open(SCORES))["clips"]
  clips = sorted(os.path.basename(f)[:-4] for f in glob.glob(SRC + "/*.npz")
                 if (A.get(os.path.basename(f)[:-4], {}).get("rating") or 0) >= 4)
  counted = {c: (A[c].get("hits_standard") or 0, A[c].get("hits_backhand") or 0) for c in clips}
  tot_f, tot_b = sum(v[0] for v in counted.values()), sum(v[1] for v in counted.values())

  best = None
  for h in ([args.height] if args.height else [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]):
    det = {c: swings(f"{SRC}/{c}.npz", h) for c in clips}
    df = {c: sum(s["kind"] == "forehand" for s in det[c]) for c in clips}
    db = {c: sum(s["kind"] == "backhand" for s in det[c]) for c in clips}
    err = sum(abs(df[c] - counted[c][0]) + abs(db[c] - counted[c][1]) for c in clips)
    exact = sum(df[c] == counted[c][0] and db[c] == counted[c][1] for c in clips)
    within1 = sum(abs(df[c] - counted[c][0]) <= 1 and abs(db[c] - counted[c][1]) <= 1 for c in clips)
    if args.validate:
      print(f"threshold {h:.1f} m/s: detected forehand {sum(df.values()):4d} (counted {tot_f}), backhand {sum(db.values()):4d} (counted {tot_b})"
            f"   per-clip |error| sum {err:4d}   exact {exact:2d}/{len(clips)}   within 1 each {within1:2d}/{len(clips)}")
    if best is None or err < best[0]:
      best = (err, h, det, df, db)
  err, h, det, df, db = best
  if args.validate:
    print(f"\nbest threshold {h:.1f} m/s. Clips where the detector and the count disagree most:")
    worst = sorted(clips, key=lambda c: -(abs(df[c] - counted[c][0]) + abs(db[c] - counted[c][1])))[:8]
    for c in worst:
      note = (A[c].get("note") or "").strip()[:40]
      print(f"  {c[-24:]}  detected F{df[c]} B{db[c]}  counted F{counted[c][0]} B{counted[c][1]}   {note}")
  os.makedirs(os.path.dirname(args.out), exist_ok=True)
  json.dump({"threshold": h, "source": SRC, "clips": det}, open(args.out, "w"), indent=1)
  print(f"wrote {args.out}: {sum(len(v) for v in det.values())} candidates "
        f"({sum(df.values())} forehand, {sum(db.values())} backhand) from {len(clips)} clips")


if __name__ == "__main__":
  main()
