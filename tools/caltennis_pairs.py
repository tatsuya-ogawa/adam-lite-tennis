"""Which cameras of a session actually look at the same thing.

Sessions carry cameras aimed at different halves of the court - on 02_26 two
cover the low-x half and two the high-x half - so a pair chosen by position
alone can be two cameras looking past each other down opposite ends. That pair
reconstructs two different players, no time shift reconciles them, and every
chunk is rejected.

What matters is where each camera points, not where it stands. Follow the
optical axis to hip height and pair the cameras whose aim points nearly
coincide; among those, prefer the pair that sees the subject from the widest
angle, because that is what fixes the depth a single view cannot.

    python tools/caltennis_pairs.py --calib-dir $CALTENNIS_ROOT/camera_calibration/02_26_...
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

HIP_HEIGHT = 1.0


def aim_point(calib: dict) -> tuple[np.ndarray, np.ndarray]:
  """Camera centre, and where its optical axis crosses hip height."""
  centre = np.asarray(calib["C"])
  forward = np.asarray(calib["R_c2w"]) @ np.array([0.0, 0.0, 1.0])
  if abs(forward[2]) < 1e-6:
    t = 15.0
  else:
    t = (HIP_HEIGHT - centre[2]) / forward[2]
    if not 2.0 < t < 60.0:  # a near-level camera; fall back to a typical range
      t = 15.0
  return centre, centre + t * forward


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--calib-dir", required=True)
  ap.add_argument("--max-aim-apart", type=float, default=6.0,
                  help="Metres the two cameras' aim points may differ by")
  ap.add_argument("--min-angle", type=float, default=35.0)
  ap.add_argument("--max-angle", type=float, default=145.0)
  args = ap.parse_args()

  cams = {}
  for p in sorted(Path(args.calib_dir).glob("*/calib.json")):
    cams[p.parent.name] = aim_point(json.load(p.open()))
  if len(cams) < 2:
    raise SystemExit(f"Need at least two calibrated cameras under {args.calib_dir}")

  print(f"{'camera':40s} {'stands at':>16s} {'aims at':>16s}")
  for k, (c, a) in cams.items():
    print(f"{k[:40]:40s} ({c[0]:6.1f},{c[1]:6.1f}) ({a[0]:6.1f},{a[1]:6.1f})")

  rows = []
  for x, y in itertools.combinations(cams, 2):
    (cx, ax), (cy, ay) = cams[x], cams[y]
    mid = (ax + ay) / 2
    vx, vy = cx - mid, cy - mid
    vx /= np.linalg.norm(vx)
    vy /= np.linalg.norm(vy)
    angle = float(np.degrees(np.arccos(np.clip(vx @ vy, -1, 1))))
    apart = float(np.linalg.norm(ax[:2] - ay[:2]))
    good = apart <= args.max_aim_apart and args.min_angle <= angle <= args.max_angle
    rows.append((good, -angle if good else 0.0, apart, angle, x, y))

  rows.sort(key=lambda r: (not r[0], r[2]))
  print(f"\n{'pair':>5s}  {'aim apart':>10s} {'angle':>7s}")
  for good, _, apart, angle, x, y in rows:
    mark = "  <- usable" if good else ""
    print(f"  {x.split('_18_')[0][-6:]:>8s}+{y.split('_18_')[0][-6:]:<8s} "
          f"{apart:7.1f} m {angle:6.1f} deg{mark}")
  usable = [r for r in rows if r[0]]
  if usable:
    _, _, _, angle, x, y = usable[0]
    print(f"\nbest pair ({angle:.0f} deg apart, aiming together):\n  --views \"{x[:32]},{y[:32]}\"")
  else:
    print("\nNo two cameras in this session look at the same place.")


if __name__ == "__main__":
  main()
