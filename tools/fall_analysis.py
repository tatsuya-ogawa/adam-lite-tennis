"""What the body was doing before a fall. Reads the npz written by probe_dual_stroke.py with PROBE_FALL_DETAIL.

    python tools/fall_analysis.py <detail.npz>

Per point: per = (ball, touched, landed, backhand, previous stroke, move needed (m), fell); ring = the last K steps
of features (see probe_dual_stroke.py), age = the steps the point lasted. Compares the points that ended in a fall
with the rest: fall rate by the move needed / stroke / stroke switch / point length, and the body's state some time
before the end (CoM height, speed, CoM and capture point off the line between the ankles, stance width).
"""
import sys

import numpy as np

FEAT = ("com_z", "pelvis_z", "pelvis_v", "tilt_deg", "stance_w", "com_off", "cp_off", "foot_z_min", "com_v", "back_lean")


def rate(m, fell):
  return f"{int(m.sum()):5d} pts, falls {1000 * fell[m].mean():4.0f}/1000" if m.sum() else "    0 pts"


def main() -> None:
  z = np.load(sys.argv[1])
  a, ring, age, dt = z["per"], z["ring"], z["age"], float(z["dt"])
  K = ring.shape[1]
  fell = a[:, 6] > 0.5
  print(f"{len(a)} points, {fell.sum()} falls ({1000 * fell.mean():.0f}/1000), dt {dt:.3f} s, window {K * dt:.1f} s")

  print("\nby the move needed (pelvis to the clip's stance at contact):")
  for lo, hi in ((0, .3), (.3, .8), (.8, 1.5), (1.5, 2.5), (2.5, 9)):
    m = (a[:, 5] >= lo) & (a[:, 5] < hi)
    print(f"  {lo:3.1f}-{hi:3.1f} m: {rate(m, fell)}")
  print("  no stance:", rate(~np.isfinite(a[:, 5]), fell))
  print("\nby stroke / switch (later balls):")
  for nm, m in (("forehand", a[:, 3] < .5), ("backhand", a[:, 3] > .5),
                ("same as previous", (a[:, 4] >= 0) & ((a[:, 4] > .5) == (a[:, 3] > .5))),
                ("switched", (a[:, 4] >= 0) & ((a[:, 4] > .5) != (a[:, 3] > .5))),
                ("FH->BH", (a[:, 4] == 0) & (a[:, 3] > .5)), ("BH->FH", (a[:, 4] == 1) & (a[:, 3] < .5))):
    print(f"  {nm:17s}: {rate(m, fell)}")
  print("\nwhen in the point the fall came (s from the ball's start):")
  t = age * dt
  h = np.histogram(t[fell], bins=[0, .5, 1, 1.5, 2, 2.5, 3, 4, 99])[0]
  print("  " + "  ".join(f"{b}" for b in h), "  (bins 0,.5,1,1.5,2,2.5,3,4,+)")

  # state some time before the end; only steps inside the point (age >= offset)
  print("\nstate before the end, falls vs the rest (median [25%, 75%]):")
  for off_s in (0.9, 0.6, 0.3, 0.1):
    j = K - 1 - int(round(off_s / dt))
    ok = age >= (K - 1 - j) + 1
    print(f"  {off_s:.1f} s before ({ok[fell].sum()} falls, {ok[~fell].sum()} others):")
    for f, nm in enumerate(FEAT):
      x = ring[:, j, f]
      q1 = np.percentile(x[ok & fell], [50, 25, 75]); q0 = np.percentile(x[ok & ~fell], [50, 25, 75])
      print(f"    {nm:10s} fall {q1[0]:6.2f} [{q1[1]:6.2f},{q1[2]:6.2f}]   rest {q0[0]:6.2f} [{q0[1]:6.2f},{q0[2]:6.2f}]")

  # at equal times from the ball's start (the "early" buffer), within the move needed: the points that will fall
  # (only states >= 0.3 s before their fall) against the rest; and the fall rate by quartile of each feature
  if "early" not in z:
    return
  ea = z["early"]
  for t_s in (0.3, 0.5, 0.7):
    ti = int(round(t_s / dt))
    for lo, hi in ((0.8, 1.5), (1.5, 2.5), (2.5, 9)):
      mv = (a[:, 5] >= lo) & (a[:, 5] < hi) & np.isfinite(ea[:, ti, 0])
      will = mv & fell & (age - ti >= int(round(0.3 / dt))); rest = mv & ~fell
      if will.sum() < 15:
        continue
      print(f"\n{t_s:.1f} s after the ball's start, move {lo}-{hi} m: {will.sum()} that fall >= 0.3 s later vs {rest.sum()} that do not")
      fo = fell[mv]
      for f, nm in enumerate(FEAT):
        q1 = np.percentile(ea[will, ti, f], [50, 25, 75]); q0 = np.percentile(ea[rest, ti, f], [50, 25, 75])
        x = ea[mv, ti, f]; qs = np.percentile(x, [25, 50, 75])
        cells = " ".join(f"{1000 * fo[(x >= l_) & (x < h_)].mean():4.0f}" for l_, h_ in zip([-99, *qs], [*qs, 99]))
        print(f"  {nm:10s} fall {q1[0]:6.2f} [{q1[1]:6.2f},{q1[2]:6.2f}]  rest {q0[0]:6.2f} [{q0[1]:6.2f},{q0[2]:6.2f}]"
              f"  | falls/1000 by quartile (cuts {qs[0]:.2f}/{qs[1]:.2f}/{qs[2]:.2f}): {cells}")

if __name__ == "__main__":
  main()
