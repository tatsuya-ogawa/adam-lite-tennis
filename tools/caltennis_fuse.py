"""Combine two calibrated views of a CalTennis chunk into one usable clip.

The measurement in PROGRESS.md 7 is what this is built on: two independent GVHMR
runs on the same moment agree on *pose* to 4-8 cm root-relative, and disagree on
*where the body is* by about 44 cm. So keep one view's pose and rebuild the
translation from both views at once.

Only the direction from a camera to the subject is well determined monocularly;
the distance along it is the part that is guessed. Each view therefore
contributes a ray, and the root goes at the midpoint of their common
perpendicular. SMPL makes substituting it trivial: with a ``transl`` the pelvis
joint sits at exactly ``J0(betas) + transl``, so a new root position is a new
``transl`` and nothing else changes.

How far apart the two rays pass is also the quality signal. Nothing here is
labelled, but the two views are estimating one body, so their disagreement is
error - and it catches the failure that matters most, which is a view quietly
tracking the wrong thing or a subject walking out of frame.

    python tools/caltennis_fuse.py --session 01_23_2026_17_00_court2 \
        --calib-root $CALTENNIS_ROOT/camera_calibration --dst data/caltennis_smpl
"""

from __future__ import annotations
from _paths import GMR_ROOT, GVHMR_ROOT

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

GVHMR_OUT = (GVHMR_ROOT / "outputs/demo")
SMPLX_FOLDER = str(GMR_ROOT / "assets/body_models")


def rest_pelvis(betas: np.ndarray) -> np.ndarray:
  import smplx

  bm = smplx.create(SMPLX_FOLDER, "smplx", gender="neutral", use_pca=False)
  return bm(betas=torch.tensor(betas).float().view(1, -1)).joints.detach().numpy()[0, 0]


def wrist_speed(v: dict, idx: np.ndarray, fps: float) -> np.ndarray:
  """Racket-hand speed relative to the pelvis, which is what marks a swing.

  CalTennis records unscripted practice, so most of it is a player standing,
  walking, or picking balls out of a basket. Keeping all of it would bury the
  strokes we actually want under idle footage. Pelvis-relative rather than world
  speed, so running across the court does not read as a swing.
  """
  import smplx

  bm = smplx.create(SMPLX_FOLDER, "smplx", gender="neutral", use_pca=False)
  n = len(idx)
  out = bm(
    betas=torch.tensor(v["betas"]).float().view(1, -1),
    global_orient=torch.tensor(v["global_orient"][idx]).float(),
    body_pose=torch.tensor(v["body_pose"][idx]).float(),
    left_hand_pose=torch.zeros(n, 45), right_hand_pose=torch.zeros(n, 45),
    jaw_pose=torch.zeros(n, 3), leye_pose=torch.zeros(n, 3),
    reye_pose=torch.zeros(n, 3), expression=torch.zeros(n, 10),
  )
  j = out.joints.detach().numpy()
  rel = j[:, [20, 21]] - j[:, :1]
  speed = np.linalg.norm(np.diff(rel, axis=0), axis=-1).max(axis=-1) * fps
  return np.concatenate([speed[:1], speed])


def bbox_ok(tag: str, n: int, width: int = 1920, height: int = 1080) -> np.ndarray:
  """Frames where the detection sits wholly inside the image and is not tiny.

  A subject leaving the frame does not make GVHMR stop: the box pins itself to
  the border and shrinks, and the reconstruction drifts tens of metres while
  looking perfectly smooth. Dropping those frames up front is cheaper than
  trying to recognise the damage afterwards.
  """
  p = GVHMR_OUT / tag / "preprocess" / "bbx.pt"
  if not p.exists():
    return np.zeros(n, dtype=bool)
  x = torch.load(p)["bbx_xys"].numpy()[:n]
  half = 0.6 * x[:, 2]
  ok = (
    (x[:, 0] - half > 4) & (x[:, 0] + half < width - 4)
    & (x[:, 1] - half > 4) & (x[:, 1] + half < height - 4)
    & (x[:, 2] > 100)
  )
  return np.pad(ok, (0, n - len(ok)), constant_values=False)


def view_world(tag: str, calib_path: Path):
  """One view's pelvis ray and world-frame root rotation, per frame."""
  res = torch.load(GVHMR_OUT / tag / "hmr4d_results.pt", map_location="cpu")
  p = res["smpl_params_incam"]
  betas = p["betas"].numpy().mean(axis=0)
  j0 = rest_pelvis(betas)
  # pelvis_cam = J0 + transl, exactly, whatever the pose is
  pelvis_cam = j0[None] + p["transl"].numpy()

  calib = json.load(calib_path.open())
  r_c2w = np.asarray(calib["R_c2w"])
  centre = np.asarray(calib["C"])
  pelvis_w = pelvis_cam @ r_c2w.T + np.asarray(calib["t_c2w"])
  d = pelvis_w - centre
  d /= np.linalg.norm(d, axis=-1, keepdims=True)
  return {
    "origin": centre, "dir": d, "pelvis_w": pelvis_w, "R_c2w": r_c2w,
    "body_pose": p["body_pose"].numpy(), "global_orient": p["global_orient"].numpy(),
    "betas": betas, "j0": j0, "n": len(d),
  }


def triangulate(o1, d1, o2, d2):
  """Midpoint of the shortest segment between two rays, and its length."""
  w = o1 - o2  # both are camera centres, so this is one vector, not one per frame
  b = np.einsum("ij,ij->i", d1, d2)
  d = d1 @ w
  e = d2 @ w
  denom = 1.0 - b * b  # the directions are unit, so d1.d1 = d2.d2 = 1
  denom = np.where(np.abs(denom) < 1e-8, 1e-8, denom)
  s = (b * e - d) / denom
  t = (e - b * d) / denom
  p1 = o1 + s[:, None] * d1
  p2 = o2 + t[:, None] * d2
  in_front = (s > 0) & (t > 0)
  return 0.5 * (p1 + p2), np.linalg.norm(p1 - p2, axis=-1), in_front


def triangulate_many(origins, dirs, valid):
  """Least-squares meeting point of however many rays are valid, per frame.

  Most sessions carry four or five cameras, not two, and which of them can see
  the player changes through the session: at two views a subject stepping out of
  either one costs the frame, while at five there is almost always another pair.
  So solve with every ray that is valid rather than a chosen pair.

  Each ray contributes the projector ``I - dd^T`` that measures distance
  perpendicular to it, and the point minimising the summed squared distance is
  the solution of ``(sum P_i) x = sum P_i o_i``. The residual per ray is then that
  ray's perpendicular miss, which is the same quantity the two-view case reports
  and carries the same meaning: the views are estimating one body, so how far
  apart they put it is error.

  ``origins`` is (V, 3), ``dirs`` (V, T, 3), ``valid`` (V, T).
  """
  v_count = valid.sum(axis=0)
  eye = np.eye(3)
  proj = eye - dirs[..., :, None] * dirs[..., None, :]  # (V, T, 3, 3)
  w = valid[..., None, None]
  a = (proj * w).sum(axis=0)  # (T, 3, 3)
  b = np.einsum("vtij,vj->vti", proj, origins)
  b = (b * w[..., 0]).sum(axis=0)  # (T, 3)

  # A frame with fewer than two rays has no intersection to speak of; keep the
  # solve well posed and drop those frames afterwards.
  enough = v_count >= 2
  a = np.where(enough[:, None, None], a, eye)
  b = np.where(enough[:, None], b, 0.0)
  x = np.linalg.solve(a, b)

  rel = x[None] - origins[:, None, :]  # (V, T, 3)
  along = np.einsum("vti,vti->vt", rel, dirs)
  perp = np.linalg.norm(rel - along[..., None] * dirs, axis=-1)
  miss = np.where(valid, perp, np.nan)
  with np.errstate(invalid="ignore"):
    worst = np.nanmax(miss, axis=0)
  in_front = np.where(valid, along > 0, True).all(axis=0) & enough
  return x, np.nan_to_num(worst, nan=np.inf), in_front, v_count


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--session", required=True)
  ap.add_argument("--calib-root", required=True)
  ap.add_argument("--dst", required=True)
  ap.add_argument("--fps", type=float, default=30.0)
  ap.add_argument("--max-miss", type=float, default=0.25,
                  help="Metres any one pelvis ray may miss the solution by")
  ap.add_argument("--min-seconds", type=float, default=2.0)
  ap.add_argument("--stroke-speed", type=float, default=2.5,
                  help="Pelvis-relative hand speed (m/s) that counts as a swing; 0 keeps everything")
  ap.add_argument("--move-speed", type=float, default=0.5,
                  help="Root ground speed (m/s) that counts as active; 0 keeps swings only")
  ap.add_argument("--stroke-pad", type=float, default=1.0,
                  help="Seconds of run-up and follow-through kept around each swing")
  ap.add_argument("--max-shift", type=int, default=250,
                  help="Sync slack, in frames, searched for every chunk")
  ap.add_argument("--max-median-miss", type=float, default=0.05,
                  help="Reject a chunk whose best alignment still misses by this much (m)")
  args = ap.parse_args()

  calib_dir = Path(args.calib_root) / args.session
  calib_of = {p.parent.name: p for p in calib_dir.glob("*/calib.json")}
  if not calib_of:
    raise SystemExit(f"No calibration under {calib_dir}")

  # Every session's chunks land in one output directory and every session numbers
  # its chunks from zero, so grouping on the chunk time alone would put two
  # sessions' views in the same frame of reference. Take only the directories
  # whose camera belongs to the session asked for.
  chunks = defaultdict(list)
  for d in sorted(GVHMR_OUT.iterdir()):
    m = re.match(r"(.+)_(\d{6})$", d.name)
    if not (m and (d / "hmr4d_results.pt").exists()):
      continue
    if any(k.startswith(m.group(1)) for k in calib_of):
      chunks[int(m.group(2))].append((m.group(1), d.name))
  if not chunks:
    raise SystemExit(f"No reconstructions for {args.session} under {GVHMR_OUT}")

  dst = Path(args.dst)
  dst.mkdir(parents=True, exist_ok=True)
  written = kept_frames = seen_frames = 0

  for t in sorted(chunks):
    loaded = []
    for stub, tag in chunks[t]:
      full = next((k for k in calib_of if k.startswith(stub)), None)
      if full is None:
        continue
      v = view_world(tag, calib_of[full])
      v["ok"] = bbox_ok(tag, v["n"])
      loaded.append(v)
    if len(loaded) < 2:
      continue
    seen_frames += max(v["n"] for v in loaded)

    # Align every view to a reference, which is the one that saw the subject most
    # often. Each offset is found on its own against the reference, pairwise,
    # because the cameras do not drift together: they are not genlocked and the
    # recordings drop frames, so a chunk's offsets are whatever they are.
    #
    # The sweep covers the whole plausible range rather than predicting from the
    # previous chunk. Between these two cameras the offset walks -0.025 frames/s
    # for the first half hour and then -0.073, so a line fitted to earlier chunks
    # predicted -72 where the answer was -157 and the search never reached it. A
    # blind sweep is safe because the true minimum is sharp: under 3 cm where an
    # alignment exists, tens of centimetres everywhere else.
    ref = max(range(len(loaded)), key=lambda i: int(loaded[i]["ok"].sum()))
    n_ref = loaded[ref]["n"]
    shifts = [0] * len(loaded)
    for j, v in enumerate(loaded):
      if j == ref:
        continue
      best = None
      for sh in range(-args.max_shift, args.max_shift + 1):
        ia = np.arange(max(0, -sh), min(n_ref, v["n"] - sh))
        if len(ia) < 10:
          continue
        m = loaded[ref]["ok"][ia] & v["ok"][ia + sh]
        if m.sum() < 10:
          continue
        _, miss, _ = triangulate(
          loaded[ref]["origin"], loaded[ref]["dir"][ia[m]], v["origin"], v["dir"][ia[m] + sh]
        )
        score = float(np.median(miss))
        if best is None or score < best[0]:
          best = (score, sh)
      # A view that will not line up against the reference is dropped rather than
      # allowed to pull the solution around; with four or five cameras there is
      # usually another one that does.
      shifts[j] = None if best is None or best[0] > args.max_median_miss else best[1]

    usable = [j for j in range(len(loaded)) if shifts[j] is not None]
    if len(usable) < 2:
      print(f"  t={t:6d}s  rejected, only {len(usable)} of {len(loaded)} views align",
            flush=True)
      continue

    # A frame index in the reference's timeline maps into each view by its shift.
    lo_i = max(0, max(-shifts[j] for j in usable))
    hi_i = min(n_ref, min(loaded[j]["n"] - shifts[j] for j in usable))
    if hi_i - lo_i < args.min_seconds * args.fps:
      continue
    idx_ref = np.arange(lo_i, hi_i)
    idx = {j: idx_ref + shifts[j] for j in usable}

    origins = np.stack([loaded[j]["origin"] for j in usable])
    dirs = np.stack([loaded[j]["dir"][idx[j]] for j in usable])
    valid = np.stack([loaded[j]["ok"][idx[j]] for j in usable])

    root, miss, in_front, n_rays = triangulate_many(origins, dirs, valid)
    good = in_front & (miss < args.max_miss)

    # Keep the player doing something, and count moving as something. Cutting to
    # swings alone threw away half of what survives here, and what it threw away
    # was the footwork - which is exactly what Tennis-MoCap does not have and what
    # a return policy needs. Only 11% of the agreeing footage is genuinely still.
    if (args.stroke_speed > 0 or args.move_speed > 0) and good.any():
      near_cam = min(usable, key=lambda j: np.linalg.norm(root - loaded[j]["origin"], axis=-1).mean())
      active = np.zeros(len(idx_ref), dtype=bool)
      if args.stroke_speed > 0:
        active |= wrist_speed(loaded[near_cam], idx[near_cam], args.fps) > args.stroke_speed
      if args.move_speed > 0:
        step = np.linalg.norm(np.diff(root[:, :2], axis=0), axis=1) * args.fps
        active |= np.concatenate([[0.0], step]) > args.move_speed
      pad = int(args.stroke_pad * args.fps)
      good &= np.convolve(active, np.ones(2 * pad + 1), mode="same") > 0

    # Emit each run of consecutive good frames as its own clip.
    edges = np.flatnonzero(np.diff(good.astype(np.int8)))
    bounds = np.concatenate([[0], edges + 1, [len(good)]])
    for lo, hi in zip(bounds[:-1], bounds[1:]):
      if not good[lo] or (hi - lo) < args.min_seconds * args.fps:
        continue
      sel = slice(lo, hi)
      # Every view sees the same body, so take the pose from the camera that was
      # closest and could actually see it: at these ranges the subject is only
      # ~200 px tall and every metre of standoff costs resolution on exactly the
      # joints we care about.
      seen_here = [j for j in usable if loaded[j]["ok"][idx[j][sel]].all()] or usable
      j = min(seen_here, key=lambda j: np.linalg.norm(root[sel] - loaded[j]["origin"], axis=-1).mean())
      src, ids = loaded[j], idx[j][sel]

      orient_w = (
        Rotation.from_matrix(src["R_c2w"]) * Rotation.from_rotvec(src["global_orient"][ids])
      ).as_rotvec()
      poses = np.concatenate([orient_w, src["body_pose"][ids]], axis=1).astype(np.float32)
      transl = (root[sel] - src["j0"]).astype(np.float32)
      name = f"{args.session}_{t:06d}_{lo:04d}"
      np.savez(
        dst / f"{name}.npz",
        poses=poses, trans=transl,
        betas=np.pad(src["betas"], (0, max(0, 16 - len(src["betas"]))))[:16],
        gender="neutral", mocap_framerate=np.float32(args.fps),
        ray_miss_m=miss[sel].astype(np.float32),
        n_rays=n_rays[sel].astype(np.int8),
      )
      written += 1
      kept_frames += hi - lo
    sh = " ".join(f"{shifts[j]:+d}" for j in usable)
    print(f"  t={t:6d}s {len(usable)}/{len(loaded)} views, shifts {sh}  "
          f"kept {good.sum():4d}/{len(good):4d}  median ray miss "
          f"{np.median(miss[good]) * 100 if good.any() else float('nan'):5.1f} cm", flush=True)

  print(f"\nWrote {written} clips to {dst}: {kept_frames} frames "
        f"({kept_frames / args.fps / 60:.1f} min) from {seen_frames / args.fps / 60:.1f} min seen "
        f"({kept_frames / max(seen_frames, 1) * 100:.0f}% kept)")


if __name__ == "__main__":
  main()
