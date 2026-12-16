"""Touched rate by the direction the pelvis had to move and the speed it needed (rows saved by probe_miss_swing.py, PROBE_MISS_SAVE)."""
import numpy as np, sys
a = np.load(sys.argv[1]); print(len(a), "balls")
ang = np.degrees(np.arctan2(a[:, 20], a[:, 19])); spd = a[:, 3] / np.maximum(a[:, 13], 0.3)
dirs = (("forward", -45, 45), ("left", 45, 135), ("back", 135, 225), ("right", -135, -45))
for nm, ms in (("FH", a[:, 0] < 0.5), ("BH", a[:, 0] > 0.5)):
  print(nm, "touched % by required speed (distance / time to the closest approach), n in ()")
  bins = ((0, 0.8), (0.8, 1.2), (1.2, 1.6), (1.6, 2.0), (2.0, 9))
  print("   " + "".join(f"{f'{lo}-{hi} m/s':>16s}" for lo, hi in bins))
  for dn, alo, ahi in dirs:
    am = ((ang >= alo) & (ang < ahi)) | ((ang + 360 >= alo) & (ang + 360 < ahi))
    cells = []
    for lo, hi in bins:
      x = a[ms & am & (spd >= lo) & (spd < hi) & (a[:, 3] >= 0.8)]
      cells.append(f"{np.mean(x[:, 1] > 0.5):.0%} ({len(x)})" if len(x) >= 15 else f"- ({len(x)})")
    print(f"   {dn:8s}" + "".join(f"{c:>16s}" for c in cells))
