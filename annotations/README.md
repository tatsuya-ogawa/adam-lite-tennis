# Clip annotations and manifest

The expert motion itself is **not** included (it is derived from CalTennis videos).
What is included here is enough to cut the **same moments** out of the CalTennis videos again:
which clips and swings were kept, the judgments behind that, and where each training clip sits in time.

Only the fields the tools read are kept; free-text notes, timestamps and tags no tool uses were removed.

| File | What it is |
|---|---|
| `clip_manifest.csv` | Every clip in the motion sets the released policies were trained on, with its CalTennis session and time span (613 rows: forehand swings 129, backhand swings 108, preparation poses 263, footwork 113) |
| `swing_labels.json` | 562 swings judged by eye: `label` (`yes` / `near` / `no`), `tags` where they matter (`backhand`, `forehand`, `ground`, `turn`), `rechecked` (a tagged swing confirmed on a second look) |
| `swing_candidates.json` | Swings found by the hand-speed detector (`tools/detect_swings.py`) in 441 clips: `frame` (50 fps) and `kind` (forehand / backhand). Thresholds were 2.5 m/s for session 01_23 and 2.0 m/s for 02_25 and 02_26 |
| `reference_clips.json` | 113 clips of session `01_23_2026_17_00_court2`: `rating` 1–5 and counted forehand / backhand hits, used to pick the detector's threshold |

The labels come from the private annotation history at commit 36579a6 (2026-10-28).

Selection rule (checked: it gives exactly the released sets' clips):

- AMP swings (`build_swing_windows.py`): `label == "yes"`, detector `kind` matches the stroke, and no tag among
  `{opposite stroke, ground, turn}` unless `rechecked`. Session 01_23 only. Forehand 129, backhand 108.
- Preparation poses (`build_swing_prep.py`): `label == "yes"`, matching `kind`, no opposite-stroke tag, all three
  sessions, then its own filters (enough frames before the swing).

## Names and time

A clip name looks like `ct2_01_23_2026_17_00_court2_000058_0430_00100`:

| Part | Meaning |
|---|---|
| `ct2_` / `ct_02_25_` / `ct1_` | which batch of processing it came from (no meaning for the time) |
| `01_23_2026_17_00_court2` | the CalTennis session folder |
| `000058` | **chunk start**, seconds after the session start |
| `0430` | first frame of the clip inside that chunk, at **30 fps** (the rate GVHMR was run at) |
| `00100` | (swings only) frame of the hand-speed peak inside the robot clip, at **50 fps** |

Prefixes in the motion sets: `swing_prep_adam_v3__` =
forehand preparation pose, `fast1_` … `fast3_` = the same footwork clip listed again to weight fast footwork.

**Session start** is the start time of the camera that started last, read from the video file names
(`tools/caltennis_infer.py`). For one camera's video, add `(session start − that camera's start)`.

The robot clips are 50 fps from the clip's first frame, with the first `head_trim_frames_50fps` (3) frames dropped
after retargeting. So, in seconds after the session start:

```
clip_start_s = chunk_start_s + clip_first_frame_30fps / 30
peak_s       = clip_start_s + (head_trim_frames_50fps + peak_frame_50fps) / 50
window       = [window_start_s, window_end_s]   # the frames actually used
```

Windows used: swings for AMP 1.0 s before to 0.8 s after the peak; preparation poses 1.5 to 1.0 s before the peak;
footwork whole clips.

## Making the clips again

1. Download the sessions from CalTennis (the tools' examples call that folder `$CALTENNIS_ROOT`; GMR and GVHMR
   are looked for next to this repository or at `$GMR_ROOT` / `$GVHMR_ROOT`) (`01_23_2026_17_00_court2`, `02_25_2026_16_30_court1`, `02_26_2026_16_30_court1`).
2. `tools/caltennis_infer.py` (GVHMR on each view, 20 s chunks by default, at 30 fps) → `tools/caltennis_fuse.py` (two views → one
   body, one clip per run of good frames) → `tools/retarget_smpl_clips.py` (GMR, SMPL-X → G1) →
   `tools/gmr_pkl_to_adapt_npz.py` → `tools/retarget_g1_to_robot.py` (G1 → Adam).
3. `tools/build_swing_windows.py` and `tools/build_swing_prep.py` cut the swings and preparation poses using
   `swing_candidates.json` and `swing_labels.json`.

GVHMR is not bit-exact between runs, so regenerated clips will differ slightly; the names and times above identify
the same moments. The pipeline has not been re-run from this folder.

License: CC BY-NC 4.0, like the checkpoints ([`LICENSE-DATA.md`](../LICENSE-DATA.md)).
