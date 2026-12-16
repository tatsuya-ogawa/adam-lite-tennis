"""Paths the tools use, relative to the release root (the folder holding tools/ and adapt/).

data/        expert motion and references, regenerated from CalTennis with these tools (not shipped)
annotations/ the swing judgments and clip list (shipped)
adapt/       the training code; its dataset/ holds the robot clips the tools write

External checkouts are looked for next to the release root unless these are set:
GMR_ROOT (GMR, with assets/body_models for SMPL-X), GVHMR_ROOT (GVHMR), TENNIS_WORK (scratch space for
the video chunks, default <root>/work).
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ADAPT = ROOT / "adapt"
ANNOTATIONS = ROOT / "annotations"
GMR_ROOT = Path(os.environ.get("GMR_ROOT", ROOT.parent / "GMR"))
GVHMR_ROOT = Path(os.environ.get("GVHMR_ROOT", ROOT.parent / "GVHMR"))
WORK = Path(os.environ.get("TENNIS_WORK", ROOT / "work"))
