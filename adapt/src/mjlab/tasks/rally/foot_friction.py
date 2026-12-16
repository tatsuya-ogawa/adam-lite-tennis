"""Sole friction drawn per capsule at every touchdown (ADAPT_RALLY_FOOT_FRIC_STEP = "lo,hi").

Each sole is 7 capsules. While a foot is in the air its 7 capsules get fresh friction coefficients, each its own
uniform draw in [lo, hi]; while it is down they stay as they landed, so a stance sees one patch of floor and the
next stance another. A flat foot averages its 7 draws (the grip it gets is close to the mean every time); a foot
rolled onto its edge stands on one or two of them and gets the spread. The question is whether that variance
alone teaches the policy to land flat: v59b rides the inversion stop of its ankle roll (the sole on its outer edge)
92-100% of the time the joint is on a stop, while the run-only goal teacher never does.

Runs as a "step" event (every control step). It replaces the startup draw (ADAPT_RALLY_DR's friction range), which
fixed one coefficient per env, shared by all 14 capsules, for the whole of training.
"""
from __future__ import annotations

import torch

from mjlab.managers.event_manager import requires_model_fields

# The capsules sit 0.025 m below the ankle roll link with a 0.01 m radius: the link is ~0.035 m up with the sole flat.
_FLAT_Z = 0.035


@requires_model_fields("geom_friction")
def foot_friction_per_touchdown(env, env_ids, lo: float, hi: float, lift: float = 0.02) -> None:
  robot = env.scene["robot"]
  st = getattr(env, "_foot_fric_state", None)
  if st is None:
    names = list(robot.geom_names); bn = list(robot.body_names)
    loc = [names.index(f"{s}_foot{i}_collision") for s in ("left", "right") for i in range(1, 8)]
    gids = robot.indexing.geom_ids[torch.tensor(loc, device=robot.indexing.geom_ids.device)].to(env.device).long()
    fb = torch.tensor([bn.index("left_ankle_roll_link"), bn.index("right_ankle_roll_link")], device=env.device)
    st = env._foot_fric_state = (gids, fb)
    up = torch.ones(env.num_envs, 2, dtype=torch.bool, device=env.device)
  else:
    gids, fb = st
    up = robot.data.body_link_pos_w[:, fb, 2] > _FLAT_Z + lift
  n = env.num_envs
  cur = env.sim.model.geom_friction[:, gids, 0].view(n, 2, 7)
  new = lo + (hi - lo) * torch.rand(n, 2, 7, device=env.device)
  env.sim.model.geom_friction[:, gids, 0] = torch.where(up[..., None], new, cur).view(n, 14)
