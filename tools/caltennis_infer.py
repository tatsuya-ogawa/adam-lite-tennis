"""Run GVHMR over a CalTennis session, one calibrated view at a time.

CalTennis gives 80-minute recordings; GVHMR wants a clip. This cuts the session
into overlapping chunks, hands each one the camera's true focal length, and
leaves the results for ``caltennis_fuse.py`` to cross-check between views.

Two details the videos force on us:

* the files are 1920x1088 because the encoder pads to a multiple of 16, while
  the calibration describes the 1920x1080 image, so crop the padding off the
  bottom before anything looks at a pixel coordinate;
* GVHMR's motion prior is trained at 30 fps and it simply assumes its input is
  30 fps - a 12 s clip at 60 Hz is reported as 24 s long - so decimate.

Views are synchronised through the start time in each filename, not through the
``_timestamps.npy`` files, which each restart at zero.

    python tools/caltennis_infer.py --session $CALTENNIS_ROOT/01_23_2026_17_00_court2 \
        --calib-root $CALTENNIS_ROOT/camera_calibration --start 600 --duration 600
"""

from __future__ import annotations
from _paths import GVHMR_ROOT, WORK

import argparse
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

GVHMR = GVHMR_ROOT
DIAG_FULLFRAME = (24**2 + 36**2) ** 0.5


def start_time(video: Path) -> datetime:
  """The wall-clock instant the recording began, from the filename.

  Most files are named to the millisecond. Four sessions also carry an overhead
  camera named only to the minute (``09_18_2025_16_15_court5_overhead.mp4``);
  read what it gives and let the per-chunk sync search absorb the rest, which it
  does anyway - the cameras are not genlocked and drift by more than a minute's
  worth of frames across a session regardless.
  """
  m = re.match(r"(\d\d)_(\d\d)_(\d{4})_(\d\d)_(\d\d)_(\d\d)_(\d{3})_", video.name)
  if m:
    mo, d, y, hh, mm, ss, ms = (int(x) for x in m.groups())
    return datetime(y, mo, d, hh, mm, ss, ms * 1000)
  # Some files put the camera index where the milliseconds go
  # (..._17_35_09_1_000_E_03_...), so fall back to whole seconds, then to whole
  # minutes for the overhead cameras that carry nothing finer.
  m = re.match(r"(\d\d)_(\d\d)_(\d{4})_(\d\d)_(\d\d)_(\d\d)(?:_|$)", video.name)
  if m:
    mo, d, y, hh, mm, ss = (int(x) for x in m.groups())
    return datetime(y, mo, d, hh, mm, ss)
  m = re.match(r"(\d\d)_(\d\d)_(\d{4})_(\d\d)_(\d\d)(?:_|$)", video.name)
  if m:
    mo, d, y, hh, mm = (int(x) for x in m.groups())
    return datetime(y, mo, d, hh, mm)
  raise ValueError(f"Cannot read a start time out of {video.name}")


def n_video_frames(video: Path) -> int:
  out = subprocess.run(
    ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
     "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(video)],
    capture_output=True, text=True,
  ).stdout.strip()
  return int(out)


def focal_mm(calib: Path, width: int, height: int) -> float:
  """GVHMR takes a full-frame equivalent focal length; convert the real one."""
  f_px = json.load(calib.open())["K"][0][0]
  return f_px * DIAG_FULLFRAME / (width**2 + height**2) ** 0.5


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--session", required=True)
  ap.add_argument("--calib-root", required=True)
  ap.add_argument("--start", type=float, default=0.0,
                  help="Seconds into the session, measured on the wall clock")
  ap.add_argument("--duration", type=float, required=True)
  ap.add_argument("--chunk", type=float, default=20.0)
  ap.add_argument("--overlap", type=float, default=2.0)
  ap.add_argument("--fps", type=float, default=30.0)
  ap.add_argument("--width", type=int, default=1920)
  ap.add_argument("--height", type=int, default=1080)
  ap.add_argument("--work", default=str(WORK))
  ap.add_argument("--skip-existing", action="store_true")
  ap.add_argument("--views", default="",
                  help="Comma-separated substrings selecting which cameras to run. "
                       "Two cameras on the same side of the court subtend 4 degrees "
                       "at the player and triangulate to nothing, so the pair matters "
                       "more than the count.")
  ap.add_argument("--match-shift", type=float, default=8.0,
                  help="Seconds of sync slack allowed when matching people across views")
  ap.add_argument("--windows", default="",
                  help="JSON from caltennis_scout.py; only chunks it covers are run")
  args = ap.parse_args()

  session = Path(args.session)
  videos = sorted(session.glob("*.mp4"))
  if args.views:
    wanted = [w.strip() for w in args.views.split(",") if w.strip()]
    videos = [v for v in videos if any(w in v.name for w in wanted)]
  if len(videos) < 2:
    raise SystemExit(f"Need at least two views in {session}, found {len(videos)}")
  # The session starts when its last camera does, so every chunk exists in all views.
  session_start = max(start_time(v) for v in videos)
  work = Path(args.work) / session.name
  work.mkdir(parents=True, exist_ok=True)

  plan = []
  for v in videos:
    calib = Path(args.calib_root) / session.name / v.stem / "calib.json"
    if not calib.exists():
      raise SystemExit(f"No calibration for {v.name}")
    offset = (session_start - start_time(v)).total_seconds()
    plan.append((v, calib, offset, focal_mm(calib, args.width, args.height)))
    print(f"  {v.stem[:44]:46s} starts {offset:+6.1f} s before the session, "
          f"f={plan[-1][3]:.3f} mm")

  keep = None
  if args.windows:
    keep = json.loads(Path(args.windows).read_text())["windows"]
    covered = sum(b - a for a, b in keep)
    print(f"\nscout kept {len(keep)} windows, {covered / 60:.1f} min\n")

  step = args.chunk - args.overlap
  n_chunks = max(1, int(args.duration // step))
  print(f"\n{n_chunks} chunks x {len(plan)} views, {args.chunk:.0f} s each "
        f"at {args.fps:.0f} fps\n")

  import caltennis_people as people

  skipped = 0
  for i in range(n_chunks):
    t = args.start + i * step
    # A chunk is run if any of it falls inside a window the scout kept.
    if keep is not None and not any(a < t + args.chunk and b > t for a, b in keep):
      skipped += 1
      continue

    # Keep enough of the stem to reach the camera's own label: the leading
    # timestamp alone is not unique when two cameras start in the same second.
    tags = [f"{v.stem[:32]}_{int(t):06d}" for v, _, _, _ in plan]
    outs = [GVHMR / "outputs/demo" / tag / "hmr4d_results.pt" for tag in tags]
    if args.skip_existing and all(o.exists() for o in outs):
      continue

    clips = []
    for (v, _calib, offset, _f), tag in zip(plan, tags):
      clip = work / f"{tag}.mp4"
      subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{t + offset:.3f}", "-t", f"{args.chunk}",
         "-i", str(v), "-vf",
         f"crop={args.width}:{args.height}:0:0,fps={args.fps}",
         "-c:v", "libx264", "-crf", "18", "-y", str(clip)],
        check=True,
      )
      clips.append(clip)

    # Every view has to reconstruct the same person. GVHMR picks the longest
    # track, which is arbitrary once more than one player is on court, and on a
    # four-camera session it put the two cameras either side of the net onto two
    # different players. Match them on the court instead: feet are on the ground,
    # so the ray through the bottom of a box meets z=0 at a position in metres,
    # and tracks that coincide there are the same person. Writing the chosen
    # track to preprocess/bbx.pt is enough - GVHMR reuses that file when it is
    # already there.
    per_view = [people.track_people(c) for c in clips]
    # Ask the clips how long they are; ffmpeg's fps filter does not always land
    # on exactly chunk*fps, and a frame index past the end is a hard error.
    n_frames = [n_video_frames(c) for c in clips]
    calibs = [people.load_calib(c) for _, c, _, _ in plan]
    chosen, shifts, score = people.match_views(
      per_view, calibs, n_frames, max_shift=int(args.match_shift * args.fps)
    )
    if sum(c is not None for c in chosen) < 2:
      print(f"  [{i + 1}/{n_chunks}] t={int(t):6d}s: no person that two views agree on",
            flush=True)
      for c in clips:
        c.unlink(missing_ok=True)
      continue
    for tag, tracks, tid, n in zip(tags, per_view, chosen, n_frames):
      if tid is None:
        continue
      people.write_bbx(GVHMR / "outputs/demo" / tag / "preprocess", *tracks[tid], n)

    done = []
    for (v, _calib, _offset, f_mm), tag, clip, tid, out in zip(
      plan, tags, clips, chosen, outs
    ):
      if tid is None or (args.skip_existing and out.exists()):
        clip.unlink(missing_ok=True)
        continue
      r = subprocess.run(
        [str(GVHMR / ".venv/bin/python"), "tools/demo/demo.py",
         f"--video={clip}", "-s", "--no_render", "--f_mm", f"{f_mm:.4f}"],
        cwd=GVHMR, capture_output=True, text=True,
      )
      ok = out.exists()
      done.append(ok)
      if not ok:
        print(r.stderr[-400:])
      clip.unlink(missing_ok=True)
      if ok:
        # A whole session leaves hundreds of these behind. Fusion needs only the
        # reconstruction and the boxes; the copied clip and the ViT features are
        # tens of megabytes each and are never read again.
        (out.parent / "0_input_video.mp4").unlink(missing_ok=True)
        (out.parent / "preprocess" / "vit_features.pt").unlink(missing_ok=True)
    print(f"  [{i + 1}/{n_chunks}] t={int(t):6d}s: {sum(done)}/{len(done)} views, "
          f"the matched person's court positions agree to {score:.2f} m", flush=True)

  if keep is not None:
    print(f"\nscout skipped {skipped} of {n_chunks} chunks "
          f"({skipped / n_chunks * 100:.0f}% of the work)")


if __name__ == "__main__":
  main()