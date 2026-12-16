"""Where the tennis release keeps what this package does not ship.

The release root is the folder that holds adapt/ (this package lives in adapt/src/mjlab/), with data/
(the expert motion, regenerated from CalTennis with tools/), tools/ and checkpoints/ next to adapt/.
Set TENNIS_ROOT to point elsewhere, e.g. for a non-editable install.
"""

import os
from pathlib import Path

ROOT = Path(os.environ.get("TENNIS_ROOT") or Path(__file__).resolve().parents[3])
DATA = ROOT / "data"
TOOLS = ROOT / "tools"
