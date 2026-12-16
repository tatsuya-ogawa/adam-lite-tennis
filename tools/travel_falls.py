"""Which way the body moves before a rally fall, from a PROBE_FALL_DETAIL npz of probe_dual_stroke.py (features 13 =
torso lean into the pelvis's travel, deg, + = toward where it moves; 14 = angle between the travel and the pelvis's
facing, deg, > 90 = moving backward; both nan under 0.3 m/s).

    python tools/travel_falls.py a.npz

Falls: the last 1 s before the fall, leaving out its last 0.3 s. Touched points without a fall: the ball's first
1.5 s while the contact is more than 0.2 s away (the approach). Per point: the median travel-facing angle while moving,
the largest lean into the travel, and that lean while moving backward (> 90 deg).
"""
import sys

import numpy as np


def summary(name: str, lean: np.ndarray, ang: np.ndarray) -> None:
  mv = ~np.isnan(ang)
  keep = mv.sum(1) >= 5
  lean, ang, mv = lean[keep], ang[keep], mv[keep]
  if not len(lean):
    print(f"  {name}: none"); return
  med_ang = np.array([np.median(a[m]) for a, m in zip(ang, mv)])
  mx = np.array([np.max(l[m]) for l, m in zip(lean, mv)])
  bk = ang > 90
  mx_bk = np.array([np.max(l[b]) if b.any() else np.nan for l, b in zip(lean, bk)])
  share_bk = np.array([b[m].mean() for b, m in zip(bk, mv)])
  print(f"  {name} {len(lean)}: travel vs facing p25/p50/p75 "
        f"{' / '.join(f'{np.percentile(med_ang, q):.0f}' for q in (25, 50, 75))} deg, over 90 / 120 deg "
        f"{np.mean(med_ang > 90):.0%} / {np.mean(med_ang > 120):.0%}; points with any backward step {np.mean(bk.any(1)):.0%}"
        f" (median share of moving steps {np.median(share_bk):.0%})")
  print(f"      max lean into travel p50/p75 {np.median(mx):+.0f} / {np.percentile(mx, 75):+.0f} deg, over 15 / 25 deg "
        f"{np.mean(mx > 15):.0%} / {np.mean(mx > 25):.0%}")
  ok = ~np.isnan(mx_bk)
  if ok.any():
    print(f"      while moving backward ({ok.sum()} points): max lean into travel p50/p75 {np.median(mx_bk[ok]):+.0f} / "
          f"{np.percentile(mx_bk[ok], 75):+.0f}, over 15 / 25 deg {np.mean(mx_bk[ok] > 15):.0%} / {np.mean(mx_bk[ok] > 25):.0%}"
          f" (of all points: over 15 deg {np.sum(mx_bk[ok] > 15) / len(mx_bk):.0%})")


def main() -> None:
  z = np.load(sys.argv[1]); a, ring, early, age, dt = z["per"], z["ring"], z["early"], z["age"], float(z["dt"])
  assert ring.shape[2] >= 15, "recorded before the travel features were added"
  K = ring.shape[1]; cut = K - int(round(0.3 / dt))
  fell = (a[:, 6] > 0.5) & (age >= K)
  ok = (a[:, 1] > 0.5) & (a[:, 6] < 0.5)
  for nm, m in (("forehand", a[:, 3] < 0.5), ("backhand", a[:, 3] > 0.5)):
    print(f"{nm}:")
    summary("fell", ring[fell & m, :cut, 13], ring[fell & m, :cut, 14])
    e = early[ok & m]; app = ~(e[:, :, 11] > 0.2)
    lean = np.where(app, np.nan, e[:, :, 13]); ang = np.where(app, np.nan, e[:, :, 14])
    summary("touched, no fall (approach)", lean, ang)


if __name__ == "__main__":
  main()
