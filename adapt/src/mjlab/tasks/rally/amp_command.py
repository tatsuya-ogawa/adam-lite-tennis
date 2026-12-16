"""The reference clips as data, and only as data.

``MotionCommand`` exists for motion *tracking*, so on every reset it writes the
clip's root pose and joint state into the simulation - the robot is teleported
onto the reference. That is right for a tracker and wrong here. This task
places the robot itself, on its own side of the court, facing the net, through
the ``ready_stance`` event; letting the clip overwrite that put the robot
somewhere else entirely and the stance error went from 0.6 to 10.7.

AMP needs the clips for one thing only: expert frames to show the
discriminator. The bookkeeping that picks a clip and advances through it has to
keep working, because the expert sampler reads ``motion_ids`` and
``time_steps``. Only the write into the simulation has to go.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import numpy as np

from mjlab.tasks.adapt_tennis.mdp.commands import (
  MotionCommand,
  MotionCommandCfg,
  _resolve_motion_paths,
)


class PassiveMotionCommand(MotionCommand):
  """A motion command that never moves the robot."""

  def _write_reference_state_to_sim(self, *args, **kwargs) -> None:
    return None

  @property
  def amp_joint_subset(self) -> torch.Tensor | None:
    """Indices, in the motion's joint order, of the joints the discriminator may see.

    None means all of them. Both halves of the AMP pair read this one property - the
    policy side in amp_obs.py and the expert side in the runner - so they cannot
    disagree about which joints are in.
    """
    names = tuple(self.cfg.amp_joint_names)
    if not names:
      return None
    cached = getattr(self, "_amp_joint_subset", None)
    if cached is None:
      robot_names = self.robot.joint_names
      order = [robot_names[int(i)] for i in self._motion_to_robot_joint_ids.tolist()]
      missing = [n for n in names if n not in order]
      if missing:
        raise KeyError(f"amp_joint_names not in the motion: {missing}")
      cached = torch.tensor([order.index(n) for n in names], dtype=torch.long, device=self.device)
      self._amp_joint_subset = cached
    return cached

  @property
  def amp_peak_frames(self) -> torch.Tensor:
    """Per clip, the frame of the swing's hand-speed peak (``peak_index``, written by
    tools/build_swing_windows.py), in the loader's clip order. The expert side of the
    ``swing_phase`` AMP term is (frame - peak) / fps; the policy side is the time since the
    timed ball was due, so both read "seconds from the contact"."""
    cached = getattr(self, "_amp_peak_frames", None)
    if cached is None:
      peaks = []
      for p in _resolve_motion_paths(self.cfg):
        d = np.load(p, allow_pickle=True)
        if "peak_index" not in d.files:
          raise KeyError(f"{p} has no peak_index; rebuild the windows with build_swing_windows.py")
        peaks.append(int(d["peak_index"]))
      if len(peaks) != self.motion.num_motions:
        raise ValueError(f"{len(peaks)} peak indices for {self.motion.num_motions} clips")
      cached = torch.tensor(peaks, dtype=torch.long, device=self.device)
      self._amp_peak_frames = cached
    return cached


  @property
  def amp_stroke_kind(self) -> torch.Tensor:
    """Per clip, its swing_kind (1 backhand, 0 forehand or absent), in the loader's clip order."""
    cached = getattr(self, "_amp_stroke_kind", None)
    if cached is None:
      kinds = []
      for p in _resolve_motion_paths(self.cfg):
        d = np.load(p, allow_pickle=True)
        kinds.append(float(d["swing_kind"]) if "swing_kind" in d.files else 0.0)
      cached = torch.tensor(kinds, dtype=torch.float32, device=self.device)
      self._amp_stroke_kind = cached
    return cached


@dataclass(kw_only=True)
class PassiveMotionCommandCfg(MotionCommandCfg):
  amp_joint_names: tuple[str, ...] = ()
  """Joints the discriminator sees, in this order. Empty means every joint the motion carries."""

  def build(self, env) -> PassiveMotionCommand:
    return PassiveMotionCommand(self, env)
