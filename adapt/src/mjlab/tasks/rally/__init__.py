"""Stage 3: returning a ball, through the latent action space from stage 2."""

from mjlab.tasks.rally.rally_env_cfg import make_rally_env_cfg
from mjlab.tasks.rally import config_g1  # noqa: F401  (registers the task)

__all__ = ["make_rally_env_cfg"]
