"""Does the return go where it was told, and does the body turn for it? Reads a PROBE_AIM npz of probe_dual_stroke.py.

    python tools/aim_analysis.py aim.npz

Per stroke (and near / far balls, by the pelvis's needed move): for touched points, the target's lateral spread vs
the landing's (slope of landing y on target y: 1 = follows the target, 0 = ignores it), the landing error, the landed
share by target side; and whether the pelvis / torso yaw at contact and 0.3 s before follow the target direction
(the angle from the contact position to the target), as a slope in deg per deg.
"""
import sys

import numpy as np


def wrap(a):
  return (a + np.pi) % (2 * np.pi) - np.pi


def slope(x, y):
  ok = ~(np.isnan(x) | np.isnan(y))
  x, y = x[ok], y[ok]
  if len(x) < 20 or np.std(x) < 1e-6:
    return float("nan"), float("nan"), len(x)
  b = np.cov(x, y)[0, 1] / np.var(x, ddof=1)
  return b, np.corrcoef(x, y)[0, 1], len(x)


def main() -> None:
  z = np.load(sys.argv[1]); R = z["rows"]; C = {c: i for i, c in enumerate(z["cols"])}
  g = lambda n: R[:, C[n]]
  touched = (g("touched") > 0.5) & ~np.isnan(g("tx"))
  landed = g("landed") > 0.5
  ang_t = np.arctan2(g("ty") - g("py"), g("tx") - g("px"))  # the target direction from where it was struck
  ang_l = np.arctan2(g("ly") - g("py"), g("lx") - g("px"))
  print(f"{len(R)} points, touched with a snapshot {touched.sum()}, landed {landed.sum()}")
  print(f"target x {np.nanpercentile(g('tx'), 5):.1f}..{np.nanpercentile(g('tx'), 95):.1f}, "
        f"y {np.nanpercentile(g('ty'), 5):.1f}..{np.nanpercentile(g('ty'), 95):.1f}")
  for nm, ms in (("forehand", g("backhand") < 0.5), ("backhand", g("backhand") > 0.5)):
    for rn, mr in (("all", np.ones(len(R), bool)), ("near (<1.5 m)", g("need") < 1.5), ("far (>=1.5 m)", g("need") >= 1.5)):
      m = touched & ms & mr
      ml = m & landed
      if ml.sum() < 30:
        continue
      by, ry, n = slope(g("ty")[ml], g("ly")[ml])
      bx, rx, _ = slope(g("tx")[ml], g("lx")[ml])
      ba, ra, _ = slope(np.degrees(ang_t[ml]), np.degrees(ang_l[ml]))
      err = np.hypot(g("lx")[ml] - g("tx")[ml], g("ly")[ml] - g("ty")[ml])
      ey = np.abs(g("ly")[ml] - g("ty")[ml])
      print(f"{nm} {rn}: touched {m.sum()}, landed {ml.sum() / m.sum():.0%}")
      print(f"   landing on target: y slope {by:.2f} (r {ry:.2f}), x slope {bx:.2f} (r {rx:.2f}), direction slope {ba:.2f} "
            f"(r {ra:.2f}); error p50/p90 {np.median(err):.1f}/{np.percentile(err, 90):.1f} m (lateral {np.median(ey):.1f} m)")
      print(f"   landing y p10/p50/p90 {' / '.join(f'{np.percentile(g('ly')[ml], q):+.1f}' for q in (10, 50, 90))} "
            f"(target y {' / '.join(f'{np.percentile(g('ty')[ml], q):+.1f}' for q in (10, 50, 90))})")
      # landed share by the target's direction (tercile of the target angle)
      a_ = np.degrees(ang_t[m]); cut = np.percentile(a_, [33.3, 66.7])
      parts = []
      for lo, hi, lab in ((-1e9, cut[0], "left"), (cut[0], cut[1], "mid"), (cut[1], 1e9, "right")):
        mm = (a_ >= lo) & (a_ < hi)
        parts.append(f"{lab} ({np.median(a_[mm]):+.0f} deg) {landed[m][mm].mean():.0%}")
      print("   landed by target direction: " + ", ".join(parts))
      # does the body turn with the target? yaw relative to the incoming ball's reverse direction removes the
      # ball-dependent part; then the slope on the target angle (also relative to it)
      ref = np.arctan2(-g("bvy"), -g("bvx"))
      tgt = np.degrees(wrap(ang_t - ref))
      for yn in ("yaw_p05", "yaw_t05", "yaw_p03", "yaw_t03", "yaw_p0", "yaw_t0"):
        yy = np.degrees(wrap(g(yn) - ref))
        b, r, k = slope(tgt[m], yy[m])
        print(f"   {yn}: slope on target {b:+.2f} deg/deg (r {r:+.2f}, n {k})")
      tw0 = np.degrees(wrap(g("yaw_t0") - g("yaw_p0"))); tw3 = np.degrees(wrap(g("yaw_t03") - g("yaw_p03")))
      b0, r0, _ = slope(tgt[m], tw0[m]); b3, r3, _ = slope(tgt[m], tw3[m])
      print(f"   torso-pelvis twist: slope on target 0.3 s before {b3:+.2f} (r {r3:+.2f}), at contact {b0:+.2f} (r {r0:+.2f})")


if __name__ == "__main__":
  main()
