"""Decide which person each view should reconstruct, using the court itself.

GVHMR reconstructs one person per video and picks the longest track, which is
arbitrary the moment more than one person is on court. On a four-camera session
that put the two cameras on opposite sides of the net onto two different players
- the pelvis trajectories sat 20 m apart in world coordinates, and no time shift
could reconcile them because there was nothing to reconcile.

The calibration solves this without any reconstruction. A person's feet are on
the ground, so the ray through the bottom of their box meets z=0 at their
position on the court, in metres. Two tracks in two views are the same person
when those positions coincide, and the shift at which they coincide best is also
the views' sync offset - so matching and synchronising are one problem here, and
both are settled on 2-D trajectories before anything expensive runs.

GVHMR reuses ``preprocess/bbx.pt`` when it already exists, so the choice is made
by writing that file rather than by patching its selection logic.
"""

from __future__ import annotations
from _paths import GVHMR_ROOT

import json
import sys
from pathlib import Path

import numpy as np
import torch

GVHMR = GVHMR_ROOT
sys.path.insert(0, str(GVHMR))


_TRACKER = None


def _tracker():
  """One YOLO, reused. A session is hundreds of chunks times several views."""
  global _TRACKER
  if _TRACKER is None:
    from hmr4d.utils.preproc.tracker import Tracker

    _TRACKER = Tracker()
  return _TRACKER


def track_people(video: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
  """Every person track in a video: {id: (frame_ids, xyxy)}."""
  history = _tracker().track(str(video))
  frames: dict[int, list[int]] = {}
  boxes: dict[int, list[np.ndarray]] = {}
  for f, dets in enumerate(history):
    for d in dets:
      frames.setdefault(d["id"], []).append(f)
      boxes.setdefault(d["id"], []).append(d["bbx_xyxy"])
  return {k: (np.array(frames[k]), np.stack(boxes[k])) for k in frames}


def court_xy(calib: dict, xyxy: np.ndarray) -> np.ndarray:
  """Where the bottom of each box meets the ground plane, in court metres."""
  k_inv = np.linalg.inv(np.asarray(calib["K"]))
  r_c2w = np.asarray(calib["R_c2w"])
  centre = np.asarray(calib["C"])
  foot = np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3], np.ones(len(xyxy))], axis=1)
  d = (r_c2w @ (k_inv @ foot.T)).T
  # A ray that does not descend never reaches the ground; park it far away so it
  # cannot match anything.
  down = d[:, 2] < -1e-6
  t = np.where(down, -centre[2] / np.where(down, d[:, 2], -1.0), 1e6)
  return centre[None, :2] + t[:, None] * d[:, :2]


def _series(frames: np.ndarray, xy: np.ndarray, n: int) -> np.ndarray:
  """A track's court position per frame, NaN where it was not seen."""
  out = np.full((n, 2), np.nan)
  out[frames] = xy
  return out


def match_views(
  per_view: list[dict[int, tuple[np.ndarray, np.ndarray]]],
  calibs: list[dict],
  lengths: list[int],
  max_shift: int,
  max_dist: float = 2.5,
  min_overlap: int = 60,
):
  """Pick one person, and the shift that lines each view up with the first.

  Returns ``(chosen, shifts, score)``: the track id per view, the offset per view
  against view 0, and how far apart the matched trajectories sit on the court.
  ``chosen[i]`` is None where a view has nobody that matches.
  """
  # ffmpeg's fps filter does not always give every view the same frame count, and
  # the trajectories are compared elementwise, so lay them all on the longest.
  n_max = max(lengths)
  series = []
  for tracks, calib in zip(per_view, calibs):
    series.append({tid: _series(f, court_xy(calib, b), n_max) for tid, (f, b) in tracks.items()})

  # Rank view 0's candidates by how long they are; the player we want is on court
  # for most of a chunk, while passers-by and mis-detections are brief.
  ref = series[0]
  order = sorted(ref, key=lambda t: -int(np.isfinite(ref[t][:, 0]).sum()))
  best_overall = None
  for tid in order[:4]:
    a = ref[tid]
    chosen: list[int | None] = [tid]
    shifts: list[int] = [0]
    scores: list[float] = []
    for other in series[1:]:
      best = None
      for cand, b in other.items():
        for s in range(-max_shift, max_shift + 1, 2):
          bb = np.roll(b, -s, axis=0)
          if s > 0:
            bb[-s:] = np.nan
          elif s < 0:
            bb[:-s] = np.nan
          m = np.isfinite(a[:, 0]) & np.isfinite(bb[:, 0])
          if m.sum() < min_overlap:
            continue
          d = float(np.median(np.linalg.norm(a[m] - bb[m], axis=1)))
          if best is None or d < best[0]:
            best = (d, cand, s)
      if best is None or best[0] > max_dist:
        chosen.append(None)
        shifts.append(0)
      else:
        chosen.append(best[1])
        shifts.append(best[2])
        scores.append(best[0])
    n_matched = sum(c is not None for c in chosen)
    score = float(np.mean(scores)) if scores else np.inf
    # Prefer the person the most views agree on, then the tightest agreement.
    key = (-n_matched, score)
    if best_overall is None or key < best_overall[0]:
      best_overall = (key, chosen, shifts, score)
  if best_overall is None:
    return [None] * len(per_view), [0] * len(per_view), np.inf
  _, chosen, shifts, score = best_overall
  return chosen, shifts, score


def write_bbx(out_dir: Path, frames: np.ndarray, xyxy: np.ndarray, n: int) -> None:
  """Write the box file GVHMR would have written, for the person we chose."""
  from hmr4d.utils.net_utils import moving_average_smooth
  from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
  from hmr4d.utils.seq_utils import (
    frame_id_to_mask,
    get_frame_id_list_from_mask,
    linear_interpolate_frame_ids,
    rearrange_by_mask,
  )

  ids = torch.tensor(frames)
  box = torch.tensor(np.asarray(xyxy, dtype=np.float32))
  mask = frame_id_to_mask(ids, n)
  full = rearrange_by_mask(box, mask)
  full = linear_interpolate_frame_ids(full, get_frame_id_list_from_mask(~mask))
  full = moving_average_smooth(full, window_size=5, dim=0)
  full = moving_average_smooth(full, window_size=5, dim=0)
  bbx_xys = get_bbx_xys_from_xyxy(full, base_enlarge=1.2).float()
  out_dir.mkdir(parents=True, exist_ok=True)
  torch.save({"bbx_xyxy": full.float(), "bbx_xys": bbx_xys}, out_dir / "bbx.pt")


def load_calib(path: Path) -> dict:
  return json.load(path.open())
