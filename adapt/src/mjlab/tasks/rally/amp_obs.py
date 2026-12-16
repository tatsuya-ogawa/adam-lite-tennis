"""The robot's side of the AMP observation.

The discriminator is shown two streams and asked to tell them apart: frames
from the reference clips, and frames the policy produced. The runner builds the
reference side itself, from the motion command, and this builds the policy
side. The two have to be computed the same way down to the convention - the
anchor body, which frame the velocities are expressed in, whether the joint
angles are relative to the default pose - because any systematic difference is
a free feature for the discriminator, and it will use that instead of anything
about the motion.

So these read their index maps from the motion command rather than keeping
their own, and mirror ``_build_amp_obs_from_motion`` term by term.
"""

from __future__ import annotations

import os as _os_mod

import torch

from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply_inverse,
  subtract_frame_transforms,
)


# One-handed backhands (ADAPT_RALLY_BH_FREE_LEFT): 88% of the players' backhands are two-handed
# (wrists 14 cm apart at the hit; forehands 51 cm), and the G1 holds the racket in its right hand
# only - replayed on it, the left hand runs into the right wrist in 56% of them. So on a backhand
# the discriminator is not shown the left arm, on either side of the pair.
LEFT_ARM = ("left_shoulder", "left_elbow", "left_wrist")


def left_arm_mask(names, per: int, backhand: torch.Tensor, phase: torch.Tensor | None = None) -> torch.Tensor | None:
  """(N, len(names) * per) multiplier zeroing the left arm's entries where backhand is 1, or None
  when the switch is off or no name is a left-arm one. Shared with the expert side (runner).

  ADAPT_RALLY_BH_LEFT_UNTIL (seconds from the contact, e.g. -0.3): the left arm stays shown on a
  backhand until then and is hidden only after it. In the take-back a one-handed player's left
  hand cradles the racket's throat, where the two-handed players' left hand is too, so the 108
  backhand clips can teach it; it lets go just before the hit, and from there it is free. Without
  it the left arm of a one-handed backhand had no signal at all and sat at its default pose.
  phase: seconds from the contact (NaN read as early)."""
  m = None
  idx = [i for i, n in enumerate(names) if str(n).startswith(LEFT_ARM)]
  if _os_mod.environ.get("ADAPT_RALLY_BH_FREE_LEFT", "0") == "1" and idx:
    hide = backhand.float()
    until = _os_mod.environ.get("ADAPT_RALLY_BH_LEFT_UNTIL")
    if until is not None and phase is not None:
      late = (torch.nan_to_num(phase.float(), nan=-10.0) > float(until)).float()
      hide = hide * late
    m = torch.ones(backhand.shape[0], len(names), per, device=backhand.device)
    m[:, idx, :] = (1.0 - hide).view(-1, 1, 1)
  # ADAPT_RALLY_AMP_NO_WRIST_PY: the racket wrist's pitch and yaw (angles, speeds) and its hand's
  # orientation zeroed on both sides of the pair - zeroed rather than dropped, so the input keeps its
  # size and a run can resume. The players' wrist pitch/yaw were measured with no racket and no grip,
  # so with the racket turned on its mount they say nothing about where the racket points; the policy
  # held pitch on the players' bound throughout (v34i/k). Roll, the forearm's turn, stays shown.
  hidden = ("right_wrist_pitch_joint", "right_wrist_yaw_joint") if per == 1 else ("right_wrist_yaw_link",) if per == 6 else ()
  hand = [i for i, n in enumerate(names) if str(n) in hidden]
  if hand and _os_mod.environ.get("ADAPT_RALLY_AMP_NO_WRIST_PY", "0") == "1":
    if m is None:
      m = torch.ones(backhand.shape[0], len(names), per, device=backhand.device)
    m[:, hand, :] = 0.0
  # ADAPT_RALLY_AMP_WAIST_W: the waist joints' angles and speeds multiplied by this on both sides of the pair. The
  # discriminator has no input normalisation and a gradient penalty, so a feature scaled by k is told apart with a
  # k times gentler slope: its weight goes up. Upper-body AMP is anchored at the torso, so the chest's turn over the
  # pelvis shows only as waist_yaw, one of 15 joints; the backhand policy held it at +0.5 to +0.7 at the contact
  # where the players coil to -0.67 and come back to -0.03.
  ww = _os_mod.environ.get("ADAPT_RALLY_AMP_WAIST_W")
  waist = [i for i, n in enumerate(names) if str(n).startswith("waist")] if per == 1 else []
  if ww and waist:
    if m is None:
      m = torch.ones(backhand.shape[0], len(names), per, device=backhand.device)
    m[:, waist, :] = m[:, waist, :] * float(ww)
  return None if m is None else m.reshape(backhand.shape[0], -1)


def _bh(env) -> torch.Tensor | None:
  try:
    return env.command_manager.get_term("rally").stroke_backhand
  except Exception:
    return None


def _masked(env, out: torch.Tensor, names, per: int) -> torch.Tensor:
  bh = _bh(env)
  if bh is None:
    return out
  try:
    ph = env.command_manager.get_term("rally").swing_phase
  except Exception:
    ph = None
  m = left_arm_mask(names, per, bh, ph)
  return out if m is None else out * m


def _cmd(env, command_name: str = "motion"):
  return env.command_manager.get_term(command_name)


def _anchored(env, command_name: str):
  """Body poses in the anchor body's frame, as the expert side computes them."""
  c = _cmd(env, command_name)
  pos_w = c.robot_body_pos_w
  quat_w = c.robot_body_quat_w
  n = pos_w.shape[1]
  a = int(c.motion_anchor_body_index)
  anchor_pos = pos_w[:, a].unsqueeze(1).repeat(1, n, 1)
  anchor_quat = quat_w[:, a].unsqueeze(1).repeat(1, n, 1)
  return subtract_frame_transforms(anchor_pos, anchor_quat, pos_w, quat_w)


def body_pos_b(env, command_name: str = "motion") -> torch.Tensor:
  pos_b, _ = _anchored(env, command_name)
  return _masked(env, pos_b.reshape(pos_b.shape[0], -1), _cmd(env, command_name).cfg.body_names, 3)


def body_ori_b(env, command_name: str = "motion") -> torch.Tensor:
  # Two columns of the rotation matrix, which is the usual six-dimensional
  # rotation representation; the third is implied and adding it would let the
  # discriminator see a redundancy rather than a pose.
  _, quat_b = _anchored(env, command_name)
  return _masked(env, matrix_from_quat(quat_b)[..., :2].reshape(quat_b.shape[0], -1), _cmd(env, command_name).cfg.body_names, 6)


def body_lin_vel_b(env, command_name: str = "motion") -> torch.Tensor:
  # In each body's own frame, not the anchor's - this mirrors the expert side,
  # which rotates by body_quat_w rather than by the anchor's.
  c = _cmd(env, command_name)
  quat_w = c.robot_body_quat_w
  vel_w = c.robot_body_lin_vel_w
  n = quat_w.shape[1]
  out = quat_apply_inverse(quat_w.reshape(-1, 4), vel_w.reshape(-1, 3))
  return out.reshape(quat_w.shape[0], n * 3)


def body_ang_vel_b(env, command_name: str = "motion") -> torch.Tensor:
  c = _cmd(env, command_name)
  quat_w = c.robot_body_quat_w
  vel_w = c.robot_body_ang_vel_w
  n = quat_w.shape[1]
  out = quat_apply_inverse(quat_w.reshape(-1, 4), vel_w.reshape(-1, 3))
  return out.reshape(quat_w.shape[0], n * 3)


def _amp_joint_ids(c) -> torch.Tensor:
  """Robot joint ids the discriminator sees: the motion's joints, or the configured subset of them."""
  ids = c._motion_to_robot_joint_ids
  sub = getattr(c, "amp_joint_subset", None)
  return ids if sub is None else ids[sub]


def joint_pos(env, command_name: str = "motion") -> torch.Tensor:
  """Relative to the default pose, over the joints the discriminator sees."""
  c = _cmd(env, command_name)
  ids = _amp_joint_ids(c)
  out = c.robot.data.joint_pos[:, ids] - c.robot.data.default_joint_pos[:, ids]
  return _masked(env, out, c.cfg.amp_joint_names, 1) if c.cfg.amp_joint_names else out


def joint_vel(env, command_name: str = "motion") -> torch.Tensor:
  c = _cmd(env, command_name)
  out = c.robot.data.joint_vel[:, _amp_joint_ids(c)]
  return _masked(env, out, c.cfg.amp_joint_names, 1) if c.cfg.amp_joint_names else out


# Seconds from the contact, clipped to the reference windows' span (1.0 s before the peak to
# 0.8 s after) with a margin. Without it the discriminator sees 60 ms of motion and cannot
# tell a forward stroke at the contact from the same stroke half a second early, which is
# what the policy did: it swung on the reference's tempo, before the ball, and then brought
# the racket back to meet it.
# ADAPT_RALLY_AMP_PHASE_HI raises the upper end with longer reference windows (amp_swings_v3 runs
# to 1.5 s after the peak): episodes last a median 1.36 s past the contact.
import os as _os
PHASE_LO, PHASE_HI = -1.5, float(_os.environ.get("ADAPT_RALLY_AMP_PHASE_HI", "1.0"))


def swing_phase(env, command_name: str = "motion", rally_command_name: str = "rally") -> torch.Tensor:
  ph = env.command_manager.get_term(rally_command_name).swing_phase
  return torch.nan_to_num(ph, nan=PHASE_LO).clamp(PHASE_LO, PHASE_HI).unsqueeze(-1)


# The legs and pelvis, for the second discriminator (rally_env_cfg, ADAPT_RALLY_AMP_LEGS). In a
# frame that turns with the pelvis's heading but not with its tilt: the references lean the
# trunk forward by an amount a G1 foot cannot carry (+4 to +26 degrees, docs/adp_stage1_design.md),
# and the pelvis's own frame would carry that lean into where the knees and feet sit.
def _yaw_of(quat_wxyz: torch.Tensor) -> torch.Tensor:
  w, x, y, z = quat_wxyz.unbind(-1)
  return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _to_heading(v: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
  """Rotate world vectors (..., 3) by -yaw (yaw broadcast over the leading dims)."""
  c, s = torch.cos(yaw), torch.sin(yaw)
  x, y = v[..., 0], v[..., 1]
  return torch.stack([c * x + s * y, -s * x + c * y, v[..., 2]], dim=-1)


def legs_pos_from(pos_w: torch.Tensor, quat_w: torch.Tensor, anchor: int) -> torch.Tensor:
  """(N, B, 3) body positions -> (N, (B-1)*3): every body but the anchor, relative to the
  anchor (the pelvis), in its heading frame. Shared with the expert side."""
  yaw = _yaw_of(quat_w[:, anchor]).unsqueeze(1)
  rel = _to_heading(pos_w - pos_w[:, anchor:anchor + 1], yaw)
  keep = [i for i in range(pos_w.shape[1]) if i != anchor]
  return rel[:, keep].reshape(pos_w.shape[0], -1)


def travel_dir_from(lin_w: torch.Tensor, quat_w: torch.Tensor, anchor: int) -> torch.Tensor:
  """(N, B, 3) body velocities -> (N, 2): which way the anchor (pelvis) travels in its heading frame,
  v / max(|v|, 1 m/s): a unit vector at 1 m/s and above, so the direction (forward, sideways,
  backward) shows and the speed does not. Shared with the expert side."""
  v = _to_heading(lin_w[:, anchor], _yaw_of(quat_w[:, anchor]))[:, :2]
  return v / v.norm(dim=-1, keepdim=True).clamp(min=1.0)


def travel_dir_h(env, command_name: str = "motion") -> torch.Tensor:
  c = _cmd(env, command_name)
  return travel_dir_from(c.robot_body_lin_vel_w, c.robot_body_quat_w, int(c.motion_anchor_body_index))


def tilt_from(quat_w: torch.Tensor, anchor: int) -> torch.Tensor:
  """(N, B, 4) body quats -> (N, 2): gravity's x and y in the anchor (pelvis) frame, i.e. how far it
  leans forward / sideways. Every other feature is relative to the pelvis, so the whole body leaning
  back was invisible: goal v10b ran with the torso 17 deg back at 2.5 m/s where the clips lean 26
  deg forward. Shared with the expert side."""
  q = quat_w[:, anchor]
  g = torch.zeros(q.shape[0], 3, device=q.device, dtype=q.dtype); g[:, 2] = -1.0
  return quat_apply_inverse(q, g)[:, :2]


def pelvis_tilt(env, command_name: str = "motion") -> torch.Tensor:
  c = _cmd(env, command_name)
  return tilt_from(c.robot_body_quat_w, int(c.motion_anchor_body_index))


def pelvis_vel_from(lin_w: torch.Tensor, ang_w: torch.Tensor, quat_w: torch.Tensor, anchor: int) -> torch.Tensor:
  """(N, B, 3) body velocities -> (N, 3): the anchor's horizontal velocity in its heading
  frame, and its yaw rate. Shared with the expert side."""
  yaw = _yaw_of(quat_w[:, anchor])
  v = _to_heading(lin_w[:, anchor], yaw)
  return torch.cat([v[:, :2], ang_w[:, anchor, 2:3]], dim=-1)


def feet_ground_from(pos_w: torch.Tensor, lin_w: torch.Tensor, quat_w: torch.Tensor, anchor: int,
                     feet: list[int]) -> torch.Tensor:
  """(N, B, 3) body positions and velocities -> (N, 6): per foot (ankle link) its height above the floor (world z)
  and its horizontal velocity in the anchor's heading frame. legs_pos_h only has the feet relative to the pelvis, so
  a foot dragged along the floor and one swung just above it look alike; with the height and the ground speed side
  by side a sliding planted foot is visible in a single frame. Shared with the expert side."""
  yaw = _yaw_of(quat_w[:, anchor]).unsqueeze(1)
  v = _to_heading(lin_w[:, feet], yaw)[..., :2]
  z = pos_w[:, feet, 2:3]
  return torch.cat([z, v], dim=-1).reshape(pos_w.shape[0], -1)


def feet_ground_h(env, command_name: str = "motion_legs") -> torch.Tensor:
  c = _cmd(env, command_name)
  bn = list(c.cfg.body_names)
  return feet_ground_from(c.robot_body_pos_w, c.robot_body_lin_vel_w, c.robot_body_quat_w,
                          int(c.motion_anchor_body_index),
                          [bn.index("left_ankle_roll_link"), bn.index("right_ankle_roll_link")])


def legs_pos_h(env, command_name: str = "motion_legs") -> torch.Tensor:
  c = _cmd(env, command_name)
  return legs_pos_from(c.robot_body_pos_w, c.robot_body_quat_w, int(c.motion_anchor_body_index))


def pelvis_vel_h(env, command_name: str = "motion_legs") -> torch.Tensor:
  c = _cmd(env, command_name)
  return pelvis_vel_from(c.robot_body_lin_vel_w, c.robot_body_ang_vel_w, c.robot_body_quat_w,
                         int(c.motion_anchor_body_index))


def torso_up_from(quat_w: torch.Tensor, anchor: int, torso: int) -> torch.Tensor:
  """(N, B, 4) body quaternions -> (N, 3): the torso's up axis in the anchor's (pelvis's) heading
  frame - its forward or backward lean and its sideways tilt. Shared with the expert side."""
  w, x, y, z = quat_w[:, torso].unbind(-1)
  up = torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], dim=-1)
  return _to_heading(up, _yaw_of(quat_w[:, anchor]))


def torso_up_h(env, command_name: str = "motion_legs") -> torch.Tensor:
  c = _cmd(env, command_name)
  return torso_up_from(c.robot_body_quat_w, int(c.motion_anchor_body_index), list(c.cfg.body_names).index("torso_link"))


def stroke(env, rally_command_name: str = "rally") -> torch.Tensor:
  """The ball's stroke, 0 forehand, 1 backhand (the expert side reads each window's swing_kind)."""
  return env.command_manager.get_term(rally_command_name).stroke_backhand.unsqueeze(-1)
