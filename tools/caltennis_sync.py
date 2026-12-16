"""Measure the clock offset between two views of a CalTennis session from the footage.

``caltennis_infer.py`` lines views up by the start time in each filename and lets
the per-chunk match absorb up to ``--match-shift`` seconds of error. On 02_18 and
03_11 that was not enough: almost no chunk found a person both views agreed on,
and the few that did sat 1.5-2.5 m apart, which is what two clocks a long way out
of step look like. This finds the real offset over a much wider sweep, cheaply:
people only (YOLO at a low frame rate, no reconstruction), their feet projected
onto the court through the calibration, and for each candidate offset the median
distance from each person in one view to the nearest person in the other.

    python tools/caltennis_sync.py --session $CALTENNIS_ROOT/02_18_2026_16_30_court1 \
        --calib-root $CALTENNIS_ROOT/camera_calibration --views A,B --at 60,300,500
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import caltennis_people as people
from caltennis_infer import start_time


def court_points(video: Path, calib: dict, t0: float, dur: float, fps: float, tmp: Path):
  """Per sampled frame, the court positions of everyone seen."""
  clip = tmp / f"{video.stem[:32]}_{int(t0)}.mp4"
  subprocess.run(
    ["ffmpeg", "-v", "error", "-ss", f"{max(t0, 0):.3f}", "-t", f"{dur}", "-i", str(video),
     "-vf", f"crop=1920:1080:0:0,fps={fps}", "-c:v", "libx264", "-crf", "23", "-y", str(clip)],
    check=True,
  )
  tracks = people.track_people(clip)
  per_frame: dict[int, list[np.ndarray]] = {}
  for f, b in tracks.values():
    xy = people.court_xy(calib, b)
    for k, p in zip(f, xy):
      # Only the court and its surrounds; far-off rays land kilometres away.
      if np.all(np.abs(p) < 30):
        per_frame.setdefault(int(k), []).append(p)
  m = max(per_frame) + 1 if per_frame else 0
  return [np.array(per_frame.get(i, np.zeros((0, 2)))) for i in range(m)]


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--session", required=True)
  ap.add_argument("--calib-root", required=True)
  ap.add_argument("--views", required=True, help="Two comma-separated substrings")
  ap.add_argument("--at", default="60", help="Session-clock seconds to test at, comma-separated")
  ap.add_argument("--sweep", type=float, default=90.0, help="Search +/- this many seconds")
  ap.add_argument("--span", type=float, default=40.0, help="Seconds of the reference view compared")
  ap.add_argument("--fps", type=float, default=5.0)
  args = ap.parse_args()

  session = Path(args.session)
  wanted = [w.strip() for w in args.views.split(",")]
  videos = [next(v for v in sorted(session.glob("*.mp4")) if w in v.name) for w in wanted]
  calibs = [people.load_calib(Path(args.calib_root) / session.name / v.stem / "calib.json")
            for v in videos]
  session_start = max(start_time(v) for v in videos)
  offs = [(session_start - start_time(v)).total_seconds() for v in videos]

  with tempfile.TemporaryDirectory() as tmpd:
    tmp = Path(tmpd)
    for at in (float(x) for x in args.at.split(",")):
      a = court_points(videos[0], calibs[0], at + offs[0], args.span, args.fps, tmp)
      b = court_points(videos[1], calibs[1], at + offs[1] - args.sweep,
                       args.span + 2 * args.sweep, args.fps, tmp)
      res = []
      for s in range(int(-args.sweep * args.fps), int(args.sweep * args.fps) + 1):
        d = []
        for i, pa in enumerate(a):
          j = i + s + int(args.sweep * args.fps)
          if len(pa) == 0 or j < 0 or j >= len(b) or len(b[j]) == 0:
            continue
          dist = np.linalg.norm(pa[:, None] - b[j][None], axis=-1)
          d.extend(dist.min(axis=1))
        if len(d) >= 0.3 * len(a):
          res.append((float(np.median(d)), s / args.fps, len(d)))
      res.sort()
      top = ", ".join(f"{s:+.1f}s:{m:.2f}m" for m, s, _ in res[:4])
      print(f"t={at:6.0f}s  frames {len(a)} vs {len(b)}  best offsets (view2 later by): {top}",
            flush=True)


if __name__ == "__main__":
  main()
