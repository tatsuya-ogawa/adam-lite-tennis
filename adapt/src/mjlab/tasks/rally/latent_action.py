"""Drive the robot through the distilled latent space instead of its joints.

Stage 3's policy does not command 29 joint targets. It commands a point in the
32-dim space distilled in stage 2, plus the three racket-wrist joints that were
deliberately left out of that space, and the frozen decoder turns the pair into
joint targets:

    z      = mu_p(s) + lam * sigma_p(s) * tanh(a_latent)
    a_full = [ D(s, z) , a_wrist ]

The tanh barrier is what makes the space safe to search. It keeps the latent
within lam prior standard deviations of where the prior expects to be, so a
planner cannot ask for a code the decoder never saw and get an arbitrary pile of
joint targets back. lam is the planner's licence to deviate, measured in the
prior's own units of uncertainty rather than in raw latent distance, which is
what makes one value of lam mean the same thing in every state.

The proprioceptive vector is rebuilt here from the robot rather than sliced out
of the observation. The decoder was trained against the tracking task's
observation layout, and stage 3's observation is a different vector entirely -
balls and targets where the motion command used to be - so reading it by index
would silently feed the decoder the wrong numbers.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch

from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg


def _load_modules(path: str, device: str):
  import sys

  from mjlab.tennis_paths import TOOLS

  sys.path.insert(0, str(TOOLS))
  from train_latent_distill import Gaussian, mlp

  ck = torch.load(path, map_location=device)
  d, a = ck["dims"], ck["args"]
  hidden = tuple(a["hidden"])
  prior = Gaussian(d["state"], a["latent_dim"], hidden).to(device)
  decoder = mlp((d["state"] + a["latent_dim"], *hidden), len(d["body"])).to(device)
  prior.load_state_dict(ck["prior"])
  decoder.load_state_dict(ck["decoder"])
  for m in (prior, decoder):
    m.eval()
    for p in m.parameters():
      p.requires_grad_(False)
  return prior, decoder, d


@dataclass(kw_only=True)
class LatentJointActionCfg(JointPositionActionCfg):
  """Joint position control, reached through the stage-2 decoder."""

  latent_checkpoint: str = ""
  barrier: float = 1.0
  residual_limit: float = 0.0
  leg_residual_limit: float | None = None
  """A tighter residual for the 12 leg joints (hip, knee, ankle), in radians; None keeps
  residual_limit. At +-0.5 rad, unfiltered, the legs stomped: v8e took 5 steps of 0.11 m in the
  second before the contact, landing at 2.4 m/s, against the players' 1 of 0.54 m at 0.34."""
  leg_direct_schedule: tuple[float, float, int] | None = None
  """(start, end, env steps): the share alpha of the 12 leg joints' targets that the policy
  sets directly, the rest the decoder's (plus its residual): leg = (1 - alpha) * (decoder +
  residual) + alpha * action, the action the residual's own numbers, in action units (target =
  default + scale * action). The decoder, distilled from players' footwork, steps on its own:
  with every action at zero its feet put 49% of their power at 3-5 Hz and moved as much as
  the policy's (players: 84% under 3 Hz), and the policy's latent reaches only ~3% of its
  output - no reward on the feet moved v9c's rhythm. Handing the legs over gradually keeps
  the balance the decoder gives while the policy learns to take it."""
  leg_residual_schedule: tuple[float, float, int] | None = None
  """(start, end, env steps): the leg residual's bound moving from start to end. Cut at once
  from 0.5 to 0.15 rad, v8e's legs (residual median 0.36 rad, 77% of it past 0.15) lost their
  balance: falls 25% and landings 77% -> 17% within four iterations."""
  """How far, in radians, the policy may push the decoder's joint targets.

  The prior in this architecture is not a reward term that can be weighted
  down - it is the shape of the action space. Freezing the decoder means the
  policy can only reach targets inside the image of D(s, .), and measurement
  says that image is narrow: sweeping the latent across the barrier moves the
  output by 0.064 rad at lambda=1 against 2.09 rad of variation driven by the
  state alone. 3%. At lambda=8 it is still 23%, and by then the decoder is
  being handed inputs it never saw. There is no setting of lambda that hands
  the task reward the authority an annealed imitation weight would.

  This adds that authority as a bounded correction, so the motion prior
  becomes a starting reference rather than a permanent frame:

      targets = D(s, z) + clamp(a_residual, -limit, +limit)

  At 0.0 it is exactly the architecture without it, which is what lets a
  policy trained before it carry straight over. A limit rather than a
  multiplier because radians can be read: "the policy may leave the prior by
  six degrees" is a sentence about the robot, and a scale factor is not.
  """
  wrist_spans_range: bool = True
  joint_target_range: dict[str, tuple[float, float]] | None = None
  direct_joint_names: tuple[str, ...] = ()
  """Joints the policy drives directly, as it does the wrist (an action of +-1 spans the joint's
  range), instead of through the decoder plus a residual. The decoder learnt the arms from
  whole tennis clips: it holds the swinging shoulder's yaw at +30 degrees at the median (players
  at a forehand: -18), and a 0.5 rad residual cannot reach it - so the policy squared the face
  by turning the shoulder further and the forearm to its limit, from its first thousand
  iterations on."""
  joint_target_range_core: dict[str, tuple[float, float]] | None = None
  """Narrower limits (the players' core range) that each of these joints is held to, in an
  episode, with a probability set by core_prob - independently per joint, like dropout."""
  core_prob: tuple[float, float, int] = (0.0, 0.0, 0)
  """(start, end, env steps): the chance a joint is narrowed to its core range in an episode."""
  """Absolute target limits, by joint name, applied to the decoded targets. For keeping the
  arms inside the range a person actually uses: the G1's wrist bends past 90 degrees and its
  elbow 38 degrees backwards, and a policy left free to use that found its return there - the
  wrist yaw and pitch outside the judged swings' range 89-91% of the time near the ball. A
  limit on what can be commanded leaves no such route, which a penalty would only price."""
  """Scale the three directly-commanded wrist actions so +-1 reaches the joint
  limit.

  Without it they carry the same gain as the decoder's output, which is wrong
  for them: the decoder emits joint targets the tracker's affine was fitted to,
  while these three are raw. At scale 0.5 the wrist limits sit at actions of
  +-3.9, +-3.2 and +-3.2, and a converged policy explores +-0.48 - six percent
  of the range. Searching the action space for a stroke confirms what that
  costs: noise on the wrist returns the ball at up to 13 m/s, but only at a
  width of 4 to 8, while noise on the 32 latent dimensions returns nothing at
  any width. The stroke exists, in the dimensions LATENT deliberately left
  outside the latent space, eight standard deviations from where the policy
  looks.
  """
  """lam: how many prior standard deviations the planner may move the latent."""

  def build(self, env) -> "LatentJointAction":
    return LatentJointAction(self, env)


class LatentJointAction(JointPositionAction):
  def __init__(self, cfg: LatentJointActionCfg, env):
    # The base class asks for ``action_dim`` while it is still initialising, and
    # that answer comes out of the checkpoint, so load it first.
    # ADAPT_RALLY_NO_DECODER=1: no latent at all. The decoder's joints start from the default pose
    # and every one of them has to be driven directly (DIRECT_JOINTS, or the legs through
    # LEG_DIRECT_SCHEDULE=1): PPO on joint targets with AMP for the style. v32g drove 19 of the 29
    # joints directly already, the decoder only the waist and the left arm.
    self._no_decoder = os.environ.get("ADAPT_RALLY_NO_DECODER", "0") == "1"
    have_ckpt = bool(cfg.latent_checkpoint) and Path(cfg.latent_checkpoint).exists()
    if have_ckpt:
      # With a checkpoint, which joints are whose comes from it (also under NO_DECODER).
      self._prior, self._decoder, dims = _load_modules(cfg.latent_checkpoint, str(env.device))
      self._latent_dim = int(self._prior.latent)
    elif self._no_decoder:
      # Without one (NO_DECODER only): the split the stage-2 checkpoints used - the right wrist's
      # joints are the policy's own ("wrist" block), every other actuated joint is a "body" joint.
      # For the G1 and the Adam Lite (29 joints, right wrist roll/pitch/yaw last) this is the
      # checkpoint's own split, body = joints 0-25, wrist = 26-28.
      _, names = env.scene[cfg.entity_name].find_joints_by_actuator_names(cfg.actuator_names)
      wrist = [i for i, nm in enumerate(names) if nm.startswith("right_wrist_")]
      if not wrist:
        raise ValueError("ADAPT_RALLY_NO_DECODER=1 without a stage-2 checkpoint needs right_wrist_* joints")
      self._prior = self._decoder = None
      dims = {"action": len(names), "body": [i for i in range(len(names)) if i not in wrist], "state": -1}
    else:
      raise FileNotFoundError(
        f"LatentJointActionCfg needs a stage-2 checkpoint (or ADAPT_RALLY_NO_DECODER=1); "
        f"got {cfg.latent_checkpoint!r}"
      )
    if self._no_decoder:
      self._latent_dim = 0
    self._body_ids = torch.tensor(dims["body"], device=env.device)
    self._wrist_gain = 1.0
    self._wrist_ids = torch.tensor(
      [i for i in range(dims["action"]) if i not in dims["body"]], device=env.device
    )
    self._n_joints = int(dims["action"])
    self._state_dim = int(dims["state"])
    # The decoder was trained on an observation whose last block is the previous
    # action, so it has to be fed the same thing.
    self._barrier = float(cfg.barrier)
    super().__init__(cfg=cfg, env=env)
    self._prev_action = torch.zeros(env.num_envs, self._n_joints, device=env.device)
    if cfg.wrist_spans_range:
      # Pick the gain that puts an action of +-1 exactly at the nearer joint
      # limit, so the planner's natural unit is "all the way" rather than six
      # percent of the way. Derived from the model, not written down, because a
      # constant here would go stale the moment the wrist is re-limited.
      lim = self._entity.data.joint_pos_limits[0][self._wrist_ids]
      off = self._entity.data.default_joint_pos[0][self._wrist_ids]
      half = torch.minimum(lim[:, 1] - off, off - lim[:, 0]).clamp(min=1e-6)
      self._wrist_gain = (half / self._scale).view(1, -1)
    n_extra = len(cfg.direct_joint_names)
    self._extra_ids = torch.zeros(0, dtype=torch.long, device=env.device)
    self._res_keep = None
    if n_extra:
      names = list(self._target_names)
      extra = [names.index(nm) for nm in cfg.direct_joint_names]
      body_list = self._body_ids.tolist()
      missing = [nm for nm, i in zip(cfg.direct_joint_names, extra) if i not in body_list]
      if missing:
        raise KeyError(f"direct_joint_names must be decoder joints; not: {missing}")
      self._extra_ids = torch.tensor(extra, device=env.device)
      self._res_keep = torch.tensor([i not in extra for i in body_list], device=env.device)
      # An action of +-1 spans the joint's range - the clamp's (the players' outer range) when
      # there is one, else the model's, else +-90 degrees - and 0 is its centre. Not "the nearer
      # limit from the default", as for the wrist: the right shoulder's roll has no model limit,
      # which made that gain infinite, every target infinity x 0, and the simulation blow up -
      # the pelvis tipped 50 degrees in one control step and every episode ended in three.
      lim = self._entity.data.joint_pos_limits[0][self._extra_ids].clone()
      off = self._entity.data.default_joint_pos[0][self._extra_ids]
      rng = cfg.joint_target_range or {}
      for k, nm in enumerate(cfg.direct_joint_names):
        if nm in rng:
          lim[k, 0], lim[k, 1] = float(rng[nm][0]), float(rng[nm][1])
      bad = ~torch.isfinite(lim).all(dim=1)
      lim[bad, 0] = off[bad] - 1.5708; lim[bad, 1] = off[bad] + 1.5708
      centre, half = (lim[:, 0] + lim[:, 1]) / 2, ((lim[:, 1] - lim[:, 0]) / 2).clamp(min=1e-3)
      self._extra_gain = (half / self._scale).view(1, -1)
      self._extra_bias = ((centre - off) / self._scale).view(1, -1)

  @property
  def action_dim(self) -> int:
    n_extra = len(self.cfg.direct_joint_names)
    n = self._latent_dim + int(self._wrist_ids.numel()) + n_extra
    if self.cfg.residual_limit > 0.0:
      n -= n_extra
      n += int(self._body_ids.numel())
    return n

  def _proprioception(self) -> torch.Tensor:
    data = self._entity.data
    assert data.default_joint_pos is not None and data.default_joint_vel is not None
    # The tracker read its angular velocity from the robot's own IMU, not from
    # the simulator's root state; a deployed G1 has the former and not the
    # latter, and the two differ by where the sensor sits.
    parts = [
      data.projected_gravity_b,
      self._env.scene["robot/imu_ang_vel"].data,
      data.joint_pos - data.default_joint_pos,
      data.joint_vel - data.default_joint_vel,
      self._prev_action,
    ]
    s = torch.cat(parts, dim=-1)
    if s.shape[1] != self._state_dim:
      raise ValueError(
        f"The decoder expects {self._state_dim} proprioceptive inputs but this robot "
        f"gives {s.shape[1]}; the stage-2 checkpoint was trained on a different body."
      )
    return s

  def _residual_lim(self) -> torch.Tensor:
    """(1, n_body) residual bound per decoder joint, in action units."""
    leg = self.cfg.leg_residual_limit
    sched = self.cfg.leg_residual_schedule
    if sched is not None:
      a0, a1, n = sched
      f = min(1.0, float(self._env.common_step_counter) / max(n, 1))
      leg = round(a0 + (a1 - a0) * f, 3)
    lim = getattr(self, "_res_lim", None)
    if lim is None or getattr(self, "_res_lim_leg", None) != leg:
      self._res_lim_leg = leg
      names = list(self._target_names)
      body_names = [names[i] for i in self._body_ids.tolist()]
      vals = [
        (leg if leg is not None and any(k in nm for k in ("hip", "knee", "ankle")) else self.cfg.residual_limit)
        for nm in body_names
      ]
      # ADAPT_RALLY_LEFT_ARM_RESIDUAL (rad): the left arm's residual bound, in place of the body's
      # (+-0.5 rad about the default pose). A one-handed backhand's left arm swings out and back as
      # a counterweight (players at the contact: shoulder roll +0.72, elbow -0.87), more than the
      # body's bound lets it. The joint ranges still apply.
      la = os.environ.get("ADAPT_RALLY_LEFT_ARM_RESIDUAL")
      if la:
        vals = [float(la) if nm.startswith(("left_shoulder", "left_elbow")) else v for nm, v in zip(body_names, vals)]
      lim = torch.tensor(vals, device=self._body_ids.device).view(1, -1) / float(self._scale)
      self._res_lim = lim
      # ADAPT_RALLY_WAIST_RESIDUAL (rad): on backhand balls only, the waist joints' residual bound in place of the
      # body's +-0.5 (the forehand partner keeps its own). At a backhand contact the policy's waist yaw +0.54 and
      # pitch +0.79 sit past +0.5; the players coil the yaw to -0.67 (p10). The joint ranges still apply.
      wr = os.environ.get("ADAPT_RALLY_WAIST_RESIDUAL")
      self._res_lim_bh = None
      if wr:
        vals_bh = [float(wr) if nm.startswith("waist") else v for nm, v in zip(body_names, vals)]
        self._res_lim_bh = torch.tensor(vals_bh, device=self._body_ids.device).view(1, -1) / float(self._scale)
    if getattr(self, "_res_lim_bh", None) is not None:
      bh = (self._env.command_manager.get_term("rally").stroke_backhand > 0.5).view(-1, 1)
      return torch.where(bh, self._res_lim_bh, lim)
    return lim

  def process_actions(self, actions: torch.Tensor) -> None:
    n_wrist = int(self._wrist_ids.numel())
    n_extra = int(self._extra_ids.numel())
    a_latent = actions[:, : self._latent_dim]
    a_wrist = actions[:, self._latent_dim : self._latent_dim + n_wrist]
    a_extra = actions[:, self._latent_dim + n_wrist : self._latent_dim + n_wrist + n_extra]
    a_res = actions[:, self._latent_dim + n_wrist + n_extra :]
    with torch.no_grad():
      joints = torch.zeros(actions.shape[0], self._n_joints, device=actions.device)
      if self._no_decoder:
        body = torch.zeros(actions.shape[0], int(self._body_ids.numel()), device=actions.device)
      else:
        s = self._proprioception()
        mu, std = self._prior(s)
        z = mu + self._barrier * std * torch.tanh(a_latent)
        body = self._decoder(torch.cat([s, z], dim=-1))
      if self.cfg.residual_limit > 0.0 and a_res.shape[1] == body.shape[1]:
        lim = self._residual_lim()
        body = body + torch.maximum(torch.minimum(a_res, lim), -lim)
      elif self.cfg.residual_limit > 0.0 and self._res_keep is not None and a_res.shape[1] == int(self._res_keep.sum()):
        lim = self._residual_lim()[:, self._res_keep]
        body = body.clone()
        body[:, self._res_keep] = body[:, self._res_keep] + torch.maximum(torch.minimum(a_res, lim), -lim)
      if self.cfg.leg_direct_schedule is not None and self.cfg.residual_limit > 0.0:
        a0, a1, n_s = self.cfg.leg_direct_schedule
        alpha = a0 + (a1 - a0) * min(1.0, float(self._env.common_step_counter) / max(n_s, 1))
        self.leg_alpha = alpha
        if alpha > 0.0:
          mask = getattr(self, "_leg_mask", None)
          if mask is None:
            names = list(self._target_names)
            mask = torch.tensor([any(k in names[i] for k in ("hip", "knee", "ankle")) for i in self._body_ids.tolist()],
                                device=body.device)
            self._leg_mask = mask
          direct = torch.zeros_like(body)
          if a_res.shape[1] == body.shape[1]:
            direct = a_res
          else:
            direct[:, self._res_keep] = a_res
          body = torch.where(mask.view(1, -1), (1.0 - alpha) * body + alpha * direct, body)
      joints[:, self._body_ids] = body
      joints[:, self._wrist_ids] = a_wrist * self._wrist_gain
      if n_extra:
        joints[:, self._extra_ids] = a_extra * self._extra_gain + self._extra_bias
    self._prev_action = joints
    # The raw action stays the planner's 35 numbers, so ``last_action`` shows the
    # policy what it actually chose and the action-rate penalty lands on latent
    # jitter rather than on joints nobody commanded. Only the decoded targets go
    # through the affine the tracker was trained with.
    self._raw_actions[:] = actions
    self._processed_actions = joints * self._scale + self._offset
    if self.cfg.joint_target_range:
      if getattr(self, "_range_lo", None) is None:
        lo = torch.full((self._n_joints,), -float("inf"), device=actions.device)
        hi = torch.full((self._n_joints,), float("inf"), device=actions.device)
        names = list(self._target_names)
        for name, (a, b) in self.cfg.joint_target_range.items():
          if name not in names:
            raise KeyError(f"joint_target_range names {name!r}, which this action does not drive")
          lo[names.index(name)], hi[names.index(name)] = float(a), float(b)
        self._range_lo, self._range_hi = lo, hi
      lo_b, hi_b = self._range_lo, self._range_hi
      if self.cfg.joint_target_range_core:
        self._ensure_core(actions.device)
        core_now = self._core_on
        cu_s = os.environ.get("ADAPT_RALLY_CORE_UNTIL")
        if cu_s:
          # ADAPT_RALLY_CORE_UNTIL = t (s from the contact): the core range holds only until then, the
          # outer range (the players' p0.5-p99.5) after it. A third of the players' own backhand
          # follow-through (+0.15-0.4 s) lies outside the core (p10-p90), and the policy's wrist went a
          # third as far across as theirs at +0.3 s. The frozen forehand partner's rows (FH_RANGE
          # below) keep the core they were trained in.
          ph_c = getattr(self._env.command_manager.get_term("rally"), "swing_phase", None)
          if ph_c is not None:
            core_now = core_now & ~(ph_c > float(cu_s)).unsqueeze(-1)
        lo_b = torch.where(core_now, self._core_lo, lo_b)
        hi_b = torch.where(core_now, self._core_hi, hi_b)
      fh_s = os.environ.get("ADAPT_RALLY_FH_RANGE")
      if fh_s:
        # ADAPT_RALLY_FH_RANGE = "range.json[,core.json]": the forehand balls' joint ranges, for a
        # frozen forehand partner (ADAPT_RALLY_PARTNER) trained inside them; the configured ranges
        # stay the backhand's. With the forehand+backhand ranges on its balls, the forehand policy
        # mix_r 24999 landed 56% of its first balls instead of 84%.
        if getattr(self, "_fh_range", None) is None:
          import json
          names = list(self._target_names)
          lo_f = torch.full((self._n_joints,), -float("inf"), device=actions.device)
          hi_f = torch.full((self._n_joints,), float("inf"), device=actions.device)
          paths = fh_s.split(",")
          for k_, (a_, b_) in json.load(open(paths[0]))["limits"].items():
            lo_f[names.index(k_)], hi_f[names.index(k_)] = float(a_), float(b_)
          clo, chi = lo_f.clone(), hi_f.clone()
          if len(paths) > 1:
            for k_, (a_, b_) in json.load(open(paths[1]))["limits"].items():
              clo[names.index(k_)], chi[names.index(k_)] = float(a_), float(b_)
          self._fh_range = (lo_f, hi_f, clo, chi)
        lo_f, hi_f, clo, chi = self._fh_range
        core_on = getattr(self, "_core_on", None)
        if core_on is not None:
          lo_f = torch.where(core_on, clo, lo_f); hi_f = torch.where(core_on, chi, hi_f)
        fh_rows = (self._env.command_manager.get_term("rally").stroke_backhand < 0.5).unsqueeze(-1)
        lo_b = torch.where(fh_rows, lo_f, lo_b); hi_b = torch.where(fh_rows, hi_f, hi_b)
      wf = os.environ.get("ADAPT_RALLY_WRIST_FREE")
      if wf:
        # ADAPT_RALLY_WRIST_FREE = "lo_s,hi_s,extra[,bh_only]": from lo_s to hi_s about when the
        # ball is due, the right wrist's three joints may go `extra` rad past their limits on
        # either side. At the backhand contact v29h held the wrist's pitch and yaw targets at the
        # players' range 99-100% of the time (+0.25 and -1.02 rad), leaning 13 deg against the
        # players' 7 - a wrist allowed to finish the job in the last instant may let the body
        # stop making up for it.
        wv = wf.split(",")
        w_lo, w_hi, w_ex = float(wv[0]), float(wv[1]), float(wv[2])
        cmd_w = self._env.command_manager.get_term("rally")
        ph_w = getattr(cmd_w, "swing_phase", None)
        if ph_w is not None:
          on_w = (ph_w >= w_lo) & (ph_w <= w_hi)
          if len(wv) > 3 and wv[3] == "1" and hasattr(cmd_w, "stroke_backhand"):
            on_w = on_w & (cmd_w.stroke_backhand > 0.5)
          if getattr(self, "_wrist_cols", None) is None:
            names_w = list(self._target_names)
            self._wrist_cols = torch.tensor([names_w.index(j) for j in ("right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint") if j in names_w],
                                            dtype=torch.long, device=actions.device)
          widen = torch.zeros(self._n_joints, device=actions.device)
          widen[self._wrist_cols] = w_ex
          ex_w = on_w.float().unsqueeze(-1) * widen.unsqueeze(0)
          lo_b = lo_b - ex_w; hi_b = hi_b + ex_w
      wr = os.environ.get("ADAPT_RALLY_WRIST_RUN_FREE")
      if wr:
        # ADAPT_RALLY_WRIST_RUN_FREE = "lo_s,hi_s,taper_s": the players' range holds the right
        # wrist only from lo_s to hi_s about when the ball is due; outside it (running to the ball,
        # after the stroke, no ball) the wrist may use the joint's full travel, blended in over
        # taper_s so the target is not cut off in one step at the window's edge. v32g 1750 held
        # all three wrist targets pinned at a corner of the range 84-98% of the running steps.
        wv = wr.split(",")
        r_lo, r_hi, r_tp = float(wv[0]), float(wv[1]), max(float(wv[2]), 1e-3)
        ph_r = getattr(self._env.command_manager.get_term("rally"), "swing_phase", None)
        if ph_r is not None:
          if getattr(self, "_wrist_hw", None) is None:
            names_r = list(self._target_names)
            hw = {"right_wrist_roll_joint": 1.97, "right_wrist_pitch_joint": 1.61, "right_wrist_yaw_joint": 1.61}
            hw_lo = torch.full((self._n_joints,), float("nan"), device=actions.device); hw_hi = hw_lo.clone()
            for j, v in hw.items():
              if j in names_r:
                hw_lo[names_r.index(j)], hw_hi[names_r.index(j)] = -v, v
            self._wrist_hw = (hw_lo, hw_hi)
          hw_lo, hw_hi = self._wrist_hw
          out = torch.clamp(torch.maximum(r_lo - ph_r, ph_r - r_hi) / r_tp, 0.0, 1.0)
          f = torch.nan_to_num(out, nan=1.0).unsqueeze(-1)  # no ball due: free
          lo_b = torch.where(torch.isnan(hw_lo), lo_b, lo_b + f * (hw_lo - lo_b))
          hi_b = torch.where(torch.isnan(hw_hi), hi_b, hi_b + f * (hw_hi - hi_b))
      rf = os.environ.get("ADAPT_RALLY_RUN_FREE")
      if rf:
        # ADAPT_RALLY_RUN_FREE = "taper_s[,fh|bh]": on the goal policy's run (goal_base.teacher_phase: an incoming ball, the
        # stance more than d_min away, more than t_ho before contact) the upper body is not held to the players' range
        # (measured from swings, not from running), so it may swing its arms as the run teacher does. Leaving the run,
        # the range comes back over taper_s so the targets are not cut off in one step.
        from mjlab.tasks.rally.goal_base import teacher_phase
        if getattr(self, "_run_free_up", None) is None:
          names_f = list(self._target_names)
          self._run_free_up = torch.tensor([not any(t in n for t in ("hip", "knee", "ankle")) for n in names_f],
                                           device=actions.device)
          self._run_free_f = torch.zeros(self.num_envs, device=actions.device)
        rfv = rf.split(",")
        step_f = self._env.step_dt / max(float(rfv[0]), 1e-3)
        ph_f = teacher_phase(self._env).squeeze(-1) > 0.5
        if len(rfv) > 1 and rfv[1] in ("fh", "bh"):  # ",fh" / ",bh": that stroke's balls only (a frozen partner
          # plays the other's, trained with the range on)
          bh_f = self._env.command_manager.get_term("rally").stroke_backhand > 0.5
          ph_f = ph_f & (bh_f if rfv[1] == "bh" else ~bh_f)
        self._run_free_f = torch.where(ph_f, torch.ones_like(self._run_free_f), (self._run_free_f - step_f).clamp(min=0.0))
        self._run_free_f = torch.where(self._env.episode_length_buf <= 1, ph_f.float(), self._run_free_f)
        f_ = self._run_free_f.unsqueeze(-1) * self._run_free_up.unsqueeze(0).float()
        pre_ = self._processed_actions
        lo_e = lo_b.expand_as(pre_); hi_e = hi_b.expand_as(pre_)  # -inf / inf where a joint has no range: kept
        lo_b = torch.where((f_ > 0) & torch.isfinite(lo_e), torch.minimum(lo_e, lo_e + f_ * (pre_ - lo_e)), lo_e)
        hi_b = torch.where((f_ > 0) & torch.isfinite(hi_e), torch.maximum(hi_e, hi_e + f_ * (pre_ - hi_e)), hi_e)
      self._pre_clamp = self._processed_actions  # what the policy asked for (wrist_overshoot)
      self._processed_actions = torch.maximum(torch.minimum(self._processed_actions, hi_b), lo_b)
    if self.cfg.clip is not None:
      self._processed_actions = torch.clamp(
        self._processed_actions, min=self._clip[:, :, 0], max=self._clip[:, :, 1]
      )
    mr_s = os.environ.get("ADAPT_RALLY_CLAMP_MODEL_RANGE")
    if mr_s:
      # Targets of the joints whose names contain one of these substrings stay inside the model's joint range
      # (+ a margin in rad after ':'): a target past the stop holds the motor at its torque limit against the
      # stop (the BH swing's ankle roll: at the limit 36% of the steps, all on the stop) without moving the joint.
      if getattr(self, "_mr_lo", None) is None:
        keys, _, mg = mr_s.partition(":"); mg = float(mg or 0.0)
        jn = list(self._entity.joint_names); names = list(self._target_names)
        lim_all = self._entity.data.joint_pos_limits[0]
        lo = torch.full((len(names),), -float("inf"), device=actions.device); hi = -lo.clone()
        hit = []
        for i, nm in enumerate(names):
          if any(k and k in nm for k in keys.split(",")):
            lo[i], hi[i] = lim_all[jn.index(nm), 0] - mg, lim_all[jn.index(nm), 1] + mg; hit.append(nm)
        assert hit, f"ADAPT_RALLY_CLAMP_MODEL_RANGE={mr_s!r} matches no target"
        print(f"[latent_action] targets clamped to the model range (+{mg} rad): {hit}")
        self._mr_lo, self._mr_hi = lo, hi
      self._processed_actions = torch.maximum(torch.minimum(self._processed_actions, self._mr_hi), self._mr_lo)
    if os.environ.get("ADAPT_RALLY_RUNNER"):
      # A goal policy runs the robot to far stances (runner.py): its joint targets replace these.
      from mjlab.tasks.rally import runner as _runner
      _runner.override(self._env, self)

  def _ensure_core(self, device) -> None:
    if getattr(self, "_core_on", None) is not None:
      return
    n = self.num_envs
    names = list(self._target_names)
    lo = self._range_lo.clone(); hi = self._range_hi.clone()
    has = torch.zeros(self._n_joints, dtype=torch.bool, device=device)
    for name, (a, b) in self.cfg.joint_target_range_core.items():
      if name not in names:
        raise KeyError(f"joint_target_range_core names {name!r}, which this action does not drive")
      k = names.index(name)
      lo[k], hi[k] = float(a), float(b); has[k] = True
    self._core_lo, self._core_hi, self._core_has = lo, hi, has
    self._core_on = torch.zeros(n, self._n_joints, dtype=torch.bool, device=device)
    self._resample_core(None)  # the episodes already running draw too

  def _resample_core(self, env_ids) -> None:
    """Draw which joints this episode holds to their core range. The policy is not told: to hit
    whichever of them is narrowed, it has to hit inside the players' range - the arm v7h held
    (shoulder turned ~60 degrees out, the forearm turned back to square the face) sits in the
    corners of the outer limits and is cut off joint by joint, not by a rule written for it."""
    p0, p1, ramp = self.cfg.core_prob
    f = min(1.0, float(self._env.common_step_counter) / ramp) if ramp > 0 else 1.0
    prob = p0 + (p1 - p0) * f
    ids = torch.arange(self.num_envs, device=self._core_on.device) if env_ids is None else env_ids
    draw = torch.rand(len(ids), self._n_joints, device=self._core_on.device) < prob
    self._core_on[ids] = draw & self._core_has

  def reset(self, env_ids=None) -> dict[str, float]:
    if self.cfg.joint_target_range_core and getattr(self, "_range_lo", None) is not None:
      self._ensure_core(self._range_lo.device)
      self._resample_core(env_ids)
    if env_ids is None:
      self._prev_action.zero_()
    else:
      self._prev_action[env_ids] = 0.0
    return super().reset(env_ids)
