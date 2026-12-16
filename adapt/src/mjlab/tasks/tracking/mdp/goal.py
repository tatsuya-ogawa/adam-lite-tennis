"""Goal (waypoint) observations for a target-point actor on the tracking task (ADAPT_TRACK_GOAL).

The actor sees where to go instead of the clip frame by frame: the clip's pelvis pose at its next key frame
and at its last, relative to the robot's pelvis, with the time left to each. Key frames per clip: a run
that goes out and comes back (a shuttle) turns at the frame furthest out along its first metre of travel;
every clip ends at its last frame. The rewards still track the clip, so the actor learns the clip's way of
getting there from the goal alone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import torch

from .commands import MotionCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

T_MAX = 3.0  # time to go is clipped here (s)


def _yaw(q: torch.Tensor) -> torch.Tensor:
  return torch.atan2(2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]), 1 - 2 * (q[..., 2] ** 2 + q[..., 3] ** 2))


def key_frames(cmd: MotionCommand) -> torch.Tensor:
  """(num_motions, 2): the turn frame (the last frame when there is no turn) and the last frame."""
  if getattr(cmd, "_goal_keys", None) is None:
    P = cmd.motion._stacked["body_pos_w"][:, :, cmd.motion_anchor_body_index, :2].cpu().numpy()
    keys = []
    for i, L in enumerate(cmd.motion.lengths.cpu().numpy()):
      p = P[i, :L]; r = np.linalg.norm(p - p[0], axis=-1); last = int(L) - 1; k = last
      if (r > 1.0).any():
        u = p[np.argmax(r > 1.0)] - p[0]; s = (p - p[0]) @ (u / np.linalg.norm(u)); j = int(np.argmax(s))
        if s[j] - s[last] > 0.5:
          k = j
      keys.append((k, last))
    cmd._goal_keys = torch.tensor(keys, dtype=torch.long, device=cmd.device)
  return cmd._goal_keys


def _rel(cmd: MotionCommand, frame: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
  st = cmd.motion._stacked
  pos = st["body_pos_w"][cmd.motion_ids, frame, cmd.motion_anchor_body_index]
  quat = st["body_quat_w"][cmd.motion_ids, frame, cmd.motion_anchor_body_index]
  d = (pos + cmd._env.scene.env_origins)[:, :2] - cmd.robot_anchor_pos_w[:, :2]
  ry = _yaw(cmd.robot_anchor_quat_w); c, s = torch.cos(ry), torch.sin(ry)
  dy = _yaw(quat) - ry
  ttg = ((frame - t).float() * cmd._env.step_dt).clamp(0.0, T_MAX)
  return torch.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], torch.sin(dy), torch.cos(dy), ttg], -1)


def goal_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """(num_envs, 10): next key frame then the last: pelvis xy in the robot's heading frame, sin/cos of the
  heading change, time to go (s)."""
  cmd = cast(MotionCommand, env.command_manager.get_term(command_name))
  k = key_frames(cmd)[cmd.motion_ids]; t = cmd.time_steps
  nxt = torch.where(t < k[:, 0], k[:, 0], k[:, 1])
  return torch.cat([_rel(cmd, nxt, t), _rel(cmd, k[:, 1], t)], -1)
