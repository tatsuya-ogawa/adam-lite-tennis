"""Start the robot in a pose the latent space knows.

Resetting to the model's default joint angles puts the robot somewhere the
stage-2 decoder never saw: the latent space was distilled from tennis, and a
humanoid standing perfectly still is not in it. Driven from the prior's mean the
robot then falls within a second and a half, and a policy cannot learn to hit a
ball it never survives long enough to reach.

So reset onto a frame of the motion data instead - a real stance, with the joint
velocities that went with it - and let the planner take over from there. The
court position is ours to choose; only the pose has to come from the data.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from mjlab.managers import SceneEntityCfg

_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _retain_yaw(desired: torch.Tensor, clip: torch.Tensor) -> torch.Tensor:
  """The clip's roll and pitch, about the yaw we want to face."""
  from mjlab.utils.lab_api.math import quat_mul, yaw_quat

  # Strip the clip's own yaw, then re-apply the facing chosen for the court.
  clip_yaw = yaw_quat(clip)
  tilt = quat_mul(quat_conjugate(clip_yaw), clip)
  return quat_mul(yaw_quat(desired), tilt)


def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
  out = q.clone()
  out[:, 1:] *= -1.0
  return out


def _load_poses(directory: str, joint_names: list[str], device: str):
  """Every frame of every clip, as (joint_pos, joint_vel) in this robot's order."""
  key = f"{directory}|{','.join(joint_names)}"
  if key in _CACHE:
    return _CACHE[key]
  pos_all, vel_all, root_all = [], [], []
  # Optional, per frame: when and where the swing this frame belongs to met the ball
  # (tools/build_swing_prep.py). Absent from ordinary clips.
  swing_all: list[np.ndarray] = []
  clip_all: list[np.ndarray] = []
  for npz in sorted(Path(directory).glob("*.npz")):
    d = np.load(npz, allow_pickle=True)
    names = [str(x) for x in d["joint_names"]]
    idx = [names.index(n) for n in joint_names if n in names]
    if len(idx) != len(joint_names):
      missing = [n for n in joint_names if n not in names]
      raise KeyError(f"{npz.name} has no column for {missing[:3]}")
    pos_all.append(np.asarray(d["joint_pos"], dtype=np.float32)[:, idx])
    clip_all.append(np.full(len(d["joint_pos"]), len(clip_all), dtype=np.int64))
    vel_all.append(np.asarray(d["joint_vel"], dtype=np.float32)[:, idx])
    # The pelvis height and tilt that went with the pose. A crouch held at a
    # standing height starts the episode airborne, which is how a reset that
    # kept only the joint angles put the robot on the floor in five steps.
    if "swing_ttc" in d.files:
      kind = d["swing_kind"] if "swing_kind" in d.files else np.zeros(len(d["swing_ttc"]), np.float32)
      swing_all.append(np.concatenate([d["swing_ttc"][:, None], d["swing_contact"], d["swing_pelvis_disp"],
                                       np.asarray(kind, np.float32)[:, None]], 1).astype(np.float32))
    root_all.append(
      np.concatenate(
        [np.asarray(d["body_pos_w"], dtype=np.float32)[:, 0, 2:3],
         np.asarray(d["body_quat_w"], dtype=np.float32)[:, 0]],
        axis=1,
      )
    )
  if not pos_all:
    raise FileNotFoundError(f"No .npz clips under {directory}")
  if swing_all and len(swing_all) != len(pos_all):
    raise ValueError(f"{directory}: some clips carry swing timing and some do not")
  out = (
    torch.tensor(np.concatenate(pos_all), device=device),
    torch.tensor(np.concatenate(vel_all), device=device),
    torch.tensor(np.concatenate(root_all), device=device),
    torch.tensor(np.concatenate(swing_all), device=device) if swing_all else None,
    torch.tensor(np.concatenate(clip_all), device=device),
  )
  _CACHE[key] = out
  return out


def _sgs_pick(env, env_ids: torch.Tensor, clip_of: torch.Tensor, force_bh: torch.Tensor | None = None) -> torch.Tensor:
  """A frame drawn by success-guided sampling (sgs.py). A configuration is a clip and a band
  of incoming ball speed; the frame within the clip is uniform, and the band is handed to
  the feed as ``env._sgs_speed_u``, a draw in [0, 1) inside it.

  With a bounced feed the ball type is part of the configuration too, each with its own
  success record: the type is decided here by the bounced share (and handed to the feed as
  ``env._sgs_bounce``), then the clip and band within it by success. Pooled, the direct balls'
  63% success made the draw uniform and the bounced ones, hit 0-0.1% of the time, got nothing
  from it."""
  from mjlab.tasks.rally.sgs import from_env

  bands = int(os.environ.get("ADAPT_RALLY_SGS_SPEED_BANDS", "3"))
  n_clips = int(clip_of.max()) + 1
  per_type = n_clips * bands
  rally = env.command_manager.get_term("rally")
  typed = bool(getattr(rally.cfg, "bounce_timed", False))
  if getattr(env, "_sgs", None) is None:
    env._sgs = from_env(per_type * (2 if typed else 1), env.device)
    env._sgs.group_size = per_type if typed else 0
    env._sgs_cfg = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
    env._sgs_speed_u = torch.full((env.num_envs,), float("nan"), device=env.device)
    env._sgs_bounce = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device) if typed else None
    counts = torch.bincount(clip_of, minlength=n_clips)
    env._sgs_clip_start = torch.cumsum(counts, 0) - counts
    env._sgs_clip_len = counts
  n = len(env_ids)
  if typed:
    p0, p1, ramp = rally.cfg.bounce_prob
    done = min(1.0, float(env.common_step_counter) / ramp) if ramp > 0 else 1.0
    bounced = torch.rand(n, device=env.device) < (p0 + (p1 - p0) * done)
    cfg = torch.where(bounced, env._sgs.sample(n, per_type, 2 * per_type), env._sgs.sample(n, 0, per_type))
    env._sgs_bounce[env_ids] = bounced
  else:
    cfg = env._sgs.sample(n)
  fh_share = os.environ.get("ADAPT_RALLY_SGS_FH_SHARE")
  kind_all = getattr(env, "_swing_kind_all", None)
  start = float(os.environ.get("ADAPT_RALLY_SGS_FH_SHARE_START", "0"))
  lr_now = getattr(env, "_stroke_landed", None)
  if start > 0.0 and (lr_now is None or float(lr_now.max()) < start):
    # ADAPT_RALLY_SGS_FH_SHARE_START: pooled sampling until one stroke lands this often. Balanced
    # from the first iteration, three runs (v20g-i) learnt to touch both strokes ~80% and swing
    # neither (racket ~0-0.7 m/s at contact, nothing landed by 2000); pooled at first, the
    # sampler crowded onto one stroke, which learnt a real swing, and balancing afterwards
    # brought the other along (v20e/v20f: both landing by 2999).
    fh_share = None
  if fh_share is not None and kind_all is not None:
    # The stroke chosen first, at this share of forehands, then the clip, band (and type) by
    # success within that stroke. Pooled, the stroke learnt first took the draw: v20c's backhand
    # reached ~50% success at 700 iterations and the forehand's share of episodes fell 0.26 ->
    # 0.13 while it was still at 14% touched (the kernel gives an unsolved clip 0.1 of the weight
    # of a half-solved one).
    clip_bh = kind_all[env._sgs_clip_start] > 0.5
    cfg_bh = clip_bh[(torch.arange(env._sgs.n, device=env.device) % per_type) // bands]
    prob = env._sgs.probabilities()
    if fh_share.startswith("auto"):
      # "auto[,gain,lo,hi]": more of the stroke that lands less. share = 0.5 + gain * (backhand
      # landed - forehand landed), within [lo, hi]; both rates are exponential averages over the
      # episodes that ended (mdp.RallyState.reset_event). One run learnt to land the backhand
      # and only touch the forehand, its twin the opposite (v20e / v20f).
      parts = fh_share.split(",")
      gain, lo, hi = (float(parts[1]), float(parts[2]), float(parts[3])) if len(parts) == 4 else (2.0, 0.25, 0.75)
      lr = getattr(env, "_stroke_landed", None)
      share = 0.5 if lr is None else max(lo, min(hi, 0.5 + gain * float(lr[1] - lr[0])))
      env._fh_share_now = share
    else:
      share = float(fh_share)
    want_bh = torch.rand(n, device=env.device) >= share
    if force_bh is not None:
      want_bh = force_bh
    typ = (cfg >= per_type) if typed else torch.zeros(n, dtype=torch.bool, device=env.device)
    is_typed_cfg = (torch.arange(env._sgs.n, device=env.device) >= per_type)
    for wb in (False, True):
      for ty in ((False, True) if typed else (False,)):
        m = (want_bh == wb) & (typ == ty)
        k = int(m.sum())
        if k == 0:
          continue
        w = prob * ((cfg_bh == wb) & (is_typed_cfg == ty)).float()
        if float(w.sum()) <= 0:
          continue
        cfg[m] = torch.multinomial(w, k, replacement=True)
  local = cfg % per_type
  clip, band = local // bands, local % bands
  env._sgs_cfg[env_ids] = cfg
  env._sgs_speed_u[env_ids] = (band.float() + torch.rand(n, device=env.device)) / bands
  off = (torch.rand(n, device=env.device) * env._sgs_clip_len[clip]).long()
  return env._sgs_clip_start[clip] + off


def runaround_rows(swing: torch.Tensor | None, rows: torch.Tensor):
  """ADAPT_RALLY_RUNAROUND_Y = y: a backhand ball whose contact is less than y m to the left of the
  robot (swing column 2; + is left, the backhand side) is played as a run-around forehand. Of the
  forehand frames, the one whose contact (and time to contact) is nearest is taken and shifted so
  its contact is the backhand's: the same ball, the stance moved by the shift, the forehand frame's
  own time to contact (it goes with its pose). Returns (mask over rows, forehand frame index and new
  row for the masked rows) or None. In the players' clips (swing_prep_fb_adam_v1), backhands within
  0.3 m of the middle needed no more travel as a forehand (0.79 m either way), 0.3-0.6 m 1.37 m
  (backhand 0.39 m), wider ones 1.7-2.9 m in ~1.25 s."""
  y_s = os.environ.get("ADAPT_RALLY_RUNAROUND_Y")
  if not y_s or swing is None or swing.shape[1] <= 6:
    return None
  m = (rows[:, 6] > 0.5) & (rows[:, 2] < float(y_s))
  if not bool(m.any()):
    return None
  fh = torch.nonzero(swing[:, 6] < 0.5).flatten()
  key = lambda r: torch.cat([r[:, 1:4], 0.5 * r[:, 0:1]], 1)
  j = fh[torch.cdist(key(rows[m]), key(swing[fh])).argmin(1)]
  new = swing[j].clone()
  new[:, 4:6] += rows[m, 1:3] - new[:, 1:3]
  new[:, 1:4] = rows[m, 1:4]
  return m, j, new


_CHOOSER: dict = {}


def chooser_rows(env, cmd, ids: torch.Tensor, swing: torch.Tensor | None, rows: torch.Tensor):
  """ADAPT_RALLY_STROKE_CHOOSER = "<chooser.pt>[,y]" (LATENT_mjlab tools/fit_stroke_choice.py): a backhand
  ball whose contact is less than y m (default 1.0) to the left of the robot is played as a run-around
  forehand when the network rates that forehand's landing above the backhand's. It decides from what the
  robot knows when the ball is fed (the ball's contact row, the previous ball's stroke, the pelvis'
  position, velocity and heading), on the later balls of a point (the first ball keeps
  ADAPT_RALLY_RUNAROUND_Y). The rows it turns are made as runaround_rows does."""
  s = os.environ.get("ADAPT_RALLY_STROKE_CHOOSER")
  if not s or swing is None or swing.shape[1] <= 6:
    return None
  path, y = (s.split(",") + ["1.0"])[:2]
  if _CHOOSER.get("path") != path:
    d = torch.load(path, weights_only=False, map_location=env.device)
    net = torch.nn.Sequential(torch.nn.Linear(len(d["feat"]) + 1, 32), torch.nn.ELU(), torch.nn.Linear(32, 32),
                              torch.nn.ELU(), torch.nn.Linear(32, 1)).to(env.device)
    net.load_state_dict(d["net"]); net.eval()
    t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=env.device)
    _CHOOSER.update(path=path, net=net, mu=t(d["mu"]), sd=t(d["sd"]))
  m = (rows[:, 6] > 0.5) & (rows[:, 2] < float(y))
  if not bool(m.any()):
    return None
  robot = env.scene["robot"]
  ip = list(robot.body_names).index("pelvis")
  e = ids[m]
  p = robot.data.body_link_pos_w[e, ip, :2] - env.scene.env_origins[e, :2]
  v = robot.data.body_link_lin_vel_w[e, ip, :2]
  q = robot.data.body_link_quat_w[e, ip]
  hd = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
  f = torch.cat([rows[m, 0:6], (cmd.stroke_backhand[e] > 0.5).float().unsqueeze(1), p, v, hd.unsqueeze(1)], 1)
  xs = (f - _CHOOSER["mu"]) / _CHOOSER["sd"]
  with torch.no_grad():
    z = torch.zeros(len(xs), 1, device=xs.device)
    pick = _CHOOSER["net"](torch.cat([xs, z + 1], 1)).squeeze(-1) > _CHOOSER["net"](torch.cat([xs, z], 1)).squeeze(-1)
  ra = torch.zeros_like(m)
  ra[m] = pick
  if not bool(ra.any()):
    return None
  fh = torch.nonzero(swing[:, 6] < 0.5).flatten()
  key = lambda r: torch.cat([r[:, 1:4], 0.5 * r[:, 0:1]], 1)
  j = fh[torch.cdist(key(rows[ra]), key(swing[fh])).argmin(1)]
  new = swing[j].clone()
  new[:, 4:6] += rows[ra, 1:3] - new[:, 1:3]
  new[:, 1:4] = rows[ra, 1:4]
  return ra, j, new


def _uniform_stroke_pick(env, n: int) -> torch.Tensor:
  """n frames drawn uniformly, half from forehand clips and half from backhand ones (the
  evaluation stream: ADAPT_RALLY_EVAL_SHARE)."""
  kind = env._swing_kind_all
  if getattr(env, "_eval_idx", None) is None:
    env._eval_idx = (torch.nonzero(kind <= 0.5).flatten(), torch.nonzero(kind > 0.5).flatten())
  fh, bh = env._eval_idx
  want_bh = torch.rand(n, device=kind.device) < 0.5
  out = fh[torch.randint(0, fh.numel(), (n,), device=kind.device)]
  if bh.numel():
    out = torch.where(want_bh, bh[torch.randint(0, bh.numel(), (n,), device=kind.device)], out)
  return out


def _load_handoff(path: str, joint_names: list[str], device: str) -> dict[str, torch.Tensor]:
  """A hand-off bank (LATENT tools/collect_handoff.py), joints in this robot's order."""
  key = f"handoff|{path}|{','.join(joint_names)}"
  if key not in _CACHE:
    d = np.load(path, allow_pickle=True)
    names = [str(x) for x in d["joint_names"]]
    idx = [names.index(nm) for nm in joint_names]
    out = {k: torch.tensor(np.asarray(d[k], dtype=np.float32), device=device)
           for k in ("offset", "height", "quat", "lin_vel", "ang_vel")}
    out["joint_pos"] = torch.tensor(np.asarray(d["joint_pos"], dtype=np.float32)[:, idx], device=device)
    out["joint_vel"] = torch.tensor(np.asarray(d["joint_vel"], dtype=np.float32)[:, idx], device=device)
    _CACHE[key] = out
  return _CACHE[key]


def _load_hard(path: str, joint_names: list[str], device: str) -> dict[str, torch.Tensor]:
  """A hard-start bank (LATENT tools/probe_dual_stroke.py PROBE_HARD_BANK), joints in this robot's order."""
  key = f"hard|{path}|{','.join(joint_names)}"
  if key not in _CACHE:
    d = np.load(path, allow_pickle=True)
    names = [str(x) for x in d["joint_names"]]
    idx = [names.index(nm) for nm in joint_names]
    out = {k: torch.tensor(np.asarray(d[k], dtype=np.float32), device=device)
           for k in ("tc", "travel", "height", "quat", "lin_vel", "ang_vel")}
    out["joint_pos"] = torch.tensor(np.asarray(d["joint_pos"], dtype=np.float32)[:, idx], device=device)
    out["joint_vel"] = torch.tensor(np.asarray(d["joint_vel"], dtype=np.float32)[:, idx], device=device)
    bh = np.asarray(d["backhand"]) > 0.5
    out["rows_fh"] = torch.tensor(np.nonzero(~bh)[0], dtype=torch.long, device=device)
    out["rows_bh"] = torch.tensor(np.nonzero(bh)[0], dtype=torch.long, device=device)
    _CACHE[key] = out
  return _CACHE[key]


def reset_from_motion(
  env,
  env_ids: torch.Tensor,
  motion_directory: str,
  pose_range: dict[str, tuple[float, float]],
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
  lift: float = 0.02,
  vel_scale: float = 0.5,
  keep_clip_yaw: bool = False,
) -> None:
  """Place the robot on the court, in a stance sampled from the motion data.

  Court position and pose are set together rather than by two events, because
  reading back what another reset event just wrote does not see it: splitting
  them put the robot at the world origin instead of its own, and every episode
  began 15 m from its court.
  """
  asset = env.scene[asset_cfg.name]
  pos, vel, root_zq, swing, clip_of = _load_poses(
    motion_directory, list(asset.joint_names), str(env.device)
  )
  n = len(env_ids)
  pick = torch.randint(0, pos.shape[0], (n,), device=env.device)
  if os.environ.get("ADAPT_RALLY_SGS", "0") == "1":
    if swing is not None and swing.shape[1] > 6:
      env._swing_kind_all = swing[:, 6]
    pick = _sgs_pick(env, env_ids, clip_of)
  if swing is not None and swing.shape[1] > 6:
    env._swing_kind_all = swing[:, 6]
  ev_share = float(os.environ.get("ADAPT_RALLY_EVAL_SHARE", "0"))
  if getattr(env, "_eval_ep", None) is None:
    env._eval_ep = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  ev = torch.zeros(n, dtype=torch.bool, device=env.device)
  if ev_share > 0.0 and swing is not None and swing.shape[1] > 6:
    # ADAPT_RALLY_EVAL_SHARE: this share of the episodes is an evaluation stream - every ball drawn
    # uniformly, half forehands and half backhands, with no turned spawn, no frontier move and no
    # success-guided choice - and the per-stroke landing rates behind the adaptive stroke share and
    # the teacher regularisation are measured on it alone. Measured on the training draws, the
    # forehand looked 20 points behind (36% vs 57% landed per point) while a uniform probe had the
    # two strokes level (70% vs 68%): the sampler and the forehand-only turned spawns gave the
    # strokes different difficulties.
    ev = torch.rand(n, device=env.device) < ev_share
  env._eval_ep[env_ids] = ev
  bh_share = float(os.environ.get("ADAPT_RALLY_BACKHAND_SHARE", "0"))
  if bh_share > 0.0 and swing is not None and swing.shape[1] > 6:
    # A share of the episodes drawn from the backhand swings, uniformly, outside success-guided
    # sampling: a policy that has never hit one succeeds at none, and the sampler, which seeks
    # the 50% configurations, would leave them nearly unvisited.
    bh = torch.nonzero(swing[:, 6] > 0.5).flatten()
    if bh.numel():
      m = torch.rand(n, device=env.device) < bh_share
      k = int(m.sum())
      if k:
        pick = pick.clone()
        pick[m] = bh[torch.randint(0, bh.numel(), (k,), device=env.device)]
        if getattr(env, "_sgs_cfg", None) is not None:
          env._sgs_cfg[env_ids[m]] = -1
          env._sgs_speed_u[env_ids[m]] = torch.rand(k, device=env.device)
  far_share = float(os.environ.get("ADAPT_RALLY_FAR_SHARE", "0"))
  if far_share > 0.0 and swing is not None:
    # A share of the episodes drawn from the frames whose swing is far away (pelvis travel to
    # the contact over ADAPT_RALLY_FAR_MIN m), uniformly: running to the ball is where the
    # legs' form is worst (v9f: feet 60 cm apart at a run against the players' 24-33 cm), and
    # success-guided sampling, which seeks the 50% clips, does not favour it. Taken out of
    # the sampler's record (config -1), with a speed band and ball type of their own.
    far_min = float(os.environ.get("ADAPT_RALLY_FAR_MIN", "0.8"))
    far = torch.nonzero(swing[:, 4:6].norm(dim=-1) > far_min).flatten()
    if far.numel():
      m = torch.rand(n, device=env.device) < far_share
      k = int(m.sum())
      if k:
        pick = pick.clone()
        pick[m] = far[torch.randint(0, far.numel(), (k,), device=env.device)]
        if getattr(env, "_sgs_cfg", None) is not None:
          env._sgs_cfg[env_ids[m]] = -1
          env._sgs_speed_u[env_ids[m]] = torch.rand(k, device=env.device)
  if bool(ev.any()):
    pick = pick.clone()
    pick[ev] = _uniform_stroke_pick(env, int(ev.sum()))
    if getattr(env, "_sgs_cfg", None) is not None:
      env._sgs_cfg[env_ids[ev]] = -1
      env._sgs_speed_u[env_ids[ev]] = torch.rand(int(ev.sum()), device=env.device)
  ra = runaround_rows(swing, swing[pick]) if swing is not None else None
  if ra is not None:
    # A run-around first ball: the forehand frame's pose, the backhand's ball.
    pick = pick.clone(); pick[ra[0]] = ra[1]
    if getattr(env, "_sgs_cfg", None) is not None:
      env._sgs_cfg[env_ids[ra[0]]] = -1
      env._sgs_speed_u[env_ids[ra[0]]] = torch.rand(int(ra[0].sum()), device=env.device)
  q0, v0 = pos[pick], vel[pick] * vel_scale
  rz = root_zq[pick]
  ttc_from_pose = torch.full((n,), float("nan"), device=env.device)
  bh_pose = (swing[pick, 6] > 0.5) if swing is not None and swing.shape[1] > 6 else torch.zeros(n, dtype=torch.bool, device=env.device)
  keep_s = os.environ.get("ADAPT_RALLY_BH_SPAWN_KEEP")
  if keep_s and bool(bh_pose.any()):
    # ADAPT_RALLY_BH_SPAWN_KEEP = "p0,p1,env_steps": the share of the backhand balls that start in
    # their own (backhand) preparation pose, going from p0 to p1 (above 1 counts as 1, so "2,0,N"
    # keeps them all for the first half of N and then phases them out). The rest start in a forehand
    # clip's pose (from ADAPT_RALLY_BH_SPAWN_POSE_DIR if set, for backhand-only data) while the
    # ball and its timing stay the backhand swing's, as the rally's later balls already do. The
    # backhand preparation poses are two-handed players' - the right wrist rolled for a two-hand
    # grip - and a backhand learnt from them kept that roll (+50-75 degrees off the players).
    p0, p1, ns = (float(v) for v in keep_s.split(","))
    frac = min(1.0, float(env.common_step_counter) / ns) if ns > 0 else 1.0
    keep = p0 + (p1 - p0) * frac
    repl = bh_pose & (torch.rand(n, device=env.device) >= keep)
    if bool(repl.any()):
      pdir = os.environ.get("ADAPT_RALLY_BH_SPAWN_POSE_DIR")
      if pdir:
        p_pos, p_vel, p_rz, p_sw, _ = _load_poses(pdir, list(asset.joint_names), str(env.device))
      else:
        p_pos, p_vel, p_rz, p_sw = pos, vel, root_zq, swing
      cand = (torch.nonzero(p_sw[:, 6] <= 0.5).flatten() if p_sw is not None and p_sw.shape[1] > 6
              else torch.arange(p_pos.shape[0], device=env.device))
      k = int(repl.sum())
      pp = cand[torch.randint(0, cand.numel(), (k,), device=env.device)]
      q0, v0, rz = q0.clone(), v0.clone(), rz.clone()
      q0[repl], v0[repl], rz[repl] = p_pos[pp], p_vel[pp] * vel_scale, p_rz[pp]
      bh_pose = bh_pose & ~repl
      # The time the ball takes: the backhand frame's own time to contact was what was left for
      # a player already in that backhand pose; from a forehand pose the turn to the backhand has
      # to fit in too, so at least the forehand frame's own time (its clips start >= 1 s out).
      if p_sw is not None:
        ttc_from_pose[repl] = p_sw[pp, 0]
  cross_s = os.environ.get("ADAPT_RALLY_FH_SPAWN_CROSS")
  fh_ball = (swing[pick, 6] <= 0.5) if swing is not None and swing.shape[1] > 6 else torch.zeros(n, dtype=torch.bool, device=env.device)
  if cross_s and bool(fh_ball.any()):
    # ADAPT_RALLY_FH_SPAWN_CROSS = "p0,p1,env_steps": the share of the forehand balls that start in
    # a backhand clip's pose (same data), with at least that frame's time to contact - with
    # BH_SPAWN_KEEP below 1 the start pose no longer tells which side the ball will come to, as
    # in a rally. Below 0 counts as 0, so "-2,0.5,N" starts it at 4/5 of N.
    c0, c1, ns = (float(v) for v in cross_s.split(","))
    frac = min(1.0, float(env.common_step_counter) / ns) if ns > 0 else 1.0
    cross = c0 + (c1 - c0) * frac
    cm = fh_ball & (torch.rand(n, device=env.device) < cross)
    cand = torch.nonzero(swing[:, 6] > 0.5).flatten()
    if bool(cm.any()) and cand.numel():
      k = int(cm.sum())
      pp = cand[torch.randint(0, cand.numel(), (k,), device=env.device)]
      q0, v0, rz = q0.clone(), v0.clone(), rz.clone()
      q0[cm], v0[cm], rz[cm] = pos[pp], vel[pp] * vel_scale, root_zq[pp]
      ttc_from_pose[cm] = swing[pp, 0]
      bh_pose = bh_pose | cm
  if os.environ.get("ADAPT_RALLY_BH_FREE_LEFT", "0") == "1" and swing is not None and swing.shape[1] > 6:
    # One-handed backhands: the clips are two-handed, and their left hand sits on the G1's right
    # wrist; start the left arm at the default pose instead.
    bhm = bh_pose
    if bool(bhm.any()):
      la = [i for i, nm in enumerate(asset.joint_names) if nm.startswith(("left_shoulder", "left_elbow", "left_wrist"))]
      q0, v0 = q0.clone(), v0.clone()
      dflt = asset.data.default_joint_pos[env_ids][:, la]
      q0[bhm.nonzero().flatten().unsqueeze(1), torch.tensor(la, device=env.device)] = dflt[bhm]
      v0[bhm.nonzero().flatten().unsqueeze(1), torch.tensor(la, device=env.device)] = 0.0
  crouch_s = os.environ.get("ADAPT_RALLY_SPAWN_CROUCH")
  crouched = None
  if crouch_s:
    # ADAPT_RALLY_SPAWN_CROUCH = "share,amin,amax": a share of the episodes start deeper in the
    # legs - both hips pitched by -a, knees +2a, ankles -a (pelvis and feet keep their angles),
    # a ~ U(amin, amax) rad - and the root is lowered to keep the feet on the floor (below).
    # Nothing pays for it: starting low, the policy can find that a low, upward swing is the
    # easy one. The clean backhands met the ball crouched (pelvis 0.56-0.59 m); the ones struck
    # at 0.62 m or higher opened the face with a 50-75 degree wrist roll.
    sh, a0, a1 = (float(v) for v in crouch_s.split(","))
    crouched = torch.rand(n, device=env.device) < sh
    max_travel = os.environ.get("ADAPT_RALLY_SPAWN_CROUCH_MAX_TRAVEL")
    if max_travel is not None and swing is not None:
      # Only where the ball is met nearly where the robot starts: a deep knee bend makes the
      # first steps of a run harder, and the low swing is to be found on the near balls.
      crouched = crouched & (swing[pick, 4:6].norm(dim=-1) < float(max_travel))
    if bool(crouched.any()):
      jn = list(asset.joint_names)
      amt = a0 + (a1 - a0) * torch.rand(n, device=env.device)
      amt = amt * crouched.float()
      q0 = q0.clone()
      for side in ("left", "right"):
        q0[:, jn.index(f"{side}_hip_pitch_joint")] -= amt
        q0[:, jn.index(f"{side}_knee_joint")] += 2 * amt
        q0[:, jn.index(f"{side}_ankle_pitch_joint")] -= amt
  ho_s = os.environ.get("ADAPT_RALLY_HANDOFF_BANK")
  hm = torch.zeros(n, dtype=torch.bool, device=env.device)
  if ho_s and swing is not None:
    # ADAPT_RALLY_HANDOFF_BANK = "bank.npz,share": a share of the first balls (outside evaluation)
    # start where a goal policy left the robot at its deadline (LATENT tools/collect_handoff.py):
    # its joints, height, tilt and velocity, and its offset and heading error from the point it
    # was sent to - here the clip frame's pelvis position and heading. The hand-off: a run policy
    # is sent to the stance the clip had this long before contact, and the rally takes over there.
    path, sh = ho_s.rsplit(",", 1)
    hb = _load_handoff(path, list(asset.joint_names), str(env.device))
    hm = (torch.rand(n, device=env.device) < float(sh)) & ~ev
    if crouched is not None:
      crouched = crouched & ~hm
    if bool(hm.any()):
      k = int(hm.sum())
      hr = torch.randint(0, hb["joint_pos"].shape[0], (k,), device=env.device)
      ho_row = hr
      q0, v0 = q0.clone(), v0.clone()
      q0[hm], v0[hm] = hb["joint_pos"][hr], hb["joint_vel"][hr]
      if getattr(env, "_sgs_cfg", None) is not None:
        env._sgs_cfg[env_ids[hm]] = -1
        env._sgs_speed_u[env_ids[hm]] = torch.rand(k, device=env.device)
  hard_s = os.environ.get("ADAPT_RALLY_HARD_BANK")
  hk = torch.zeros(n, dtype=torch.bool, device=env.device)
  if hard_s and swing is not None and swing.shape[1] > 6:
    # ADAPT_RALLY_HARD_BANK = "bank.npz,share": a share of the first balls (outside evaluation) start in
    # a state the rally policy itself was in shortly before contact of a ball it went on to miss or fall on
    # (LATENT tools/probe_dual_stroke.py PROBE_HARD_BANK): its joints, height, orientation and velocity, the
    # way to the stance and the time left. The court position and the stroke's contact point relative to
    # the stance come from the clip drawn as usual (a row of the clip's stroke). Hard starts with the ball
    # close, instead of waiting for the run to put the robot there.
    path_h, sh_h = hard_s.rsplit(",", 1)
    hbk = _load_hard(path_h, list(asset.joint_names), str(env.device))
    hk = (torch.rand(n, device=env.device) < float(sh_h)) & ~ev & ~hm
    if crouched is not None:
      crouched = crouched & ~hk
    if bool(hk.any()):
      bh_k = swing[pick, 6] > 0.5
      hrow = torch.zeros(n, dtype=torch.long, device=env.device)
      for want_bh, rows_ in ((False, hbk["rows_fh"]), (True, hbk["rows_bh"])):
        m_ = hk & (bh_k == want_bh)
        if bool(m_.any()) and rows_.numel() > 0:
          hrow[m_] = rows_[torch.randint(0, rows_.numel(), (int(m_.sum()),), device=env.device)]
        elif bool(m_.any()):
          hk = hk & ~m_
      q0, v0 = q0.clone(), v0.clone()
      q0[hk], v0[hk] = hbk["joint_pos"][hrow[hk]], hbk["joint_vel"][hrow[hk]]
      if getattr(env, "_sgs_cfg", None) is not None:
        env._sgs_cfg[env_ids[hk]] = -1
        env._sgs_speed_u[env_ids[hk]] = torch.rand(int(hk.sum()), device=env.device)
  if getattr(env, "_hard_ep", None) is None:
    env._hard_ep = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  env._hard_ep[env_ids] = hk
  if getattr(env, "_handoff_ep", None) is None:
    env._handoff_ep = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  env._handoff_ep[env_ids] = hm
  asset.write_joint_state_to_sim(q0, v0, env_ids=env_ids)

  def _u(key: str, default: tuple[float, float]) -> torch.Tensor:
    lo, hi = pose_range.get(key, default)
    return torch.rand(n, device=env.device) * (hi - lo) + lo

  origins = env.scene.env_origins[env_ids]
  root = torch.zeros(n, 7, device=env.device)
  root[:, 0] = origins[:, 0] + _u("x", (0.0, 0.0))
  root[:, 1] = origins[:, 1] + _u("y", (0.0, 0.0))
  # The height and tilt come from the clip: holding a crouch at a standing
  # height starts the episode airborne.
  root[:, 2] = origins[:, 2] + rz[:, 0] + lift
  facing = torch.zeros(n, 4, device=env.device)
  yaw = _u("yaw", (0.0, 0.0))
  facing[:, 0] = torch.cos(yaw / 2)
  facing[:, 3] = torch.sin(yaw / 2)
  if keep_clip_yaw:
    # Keep the heading the clip had (the preparation clips are rotated so that the swing's
    # front is +x, the net), plus the yaw range as noise: a forehand's preparation is turned
    # right of the net, and overwriting that undid the turn the stroke unwinds.
    from mjlab.utils.lab_api.math import quat_mul
    root[:, 3:] = quat_mul(facing, rz[:, 1:])
  else:
    root[:, 3:] = _retain_yaw(facing, rz[:, 1:])
  if swing is not None:
    # The swing this pose came from: time to contact, contact point and the pelvis's travel,
    # turned by the same yaw noise as the body so they stay where they were relative to it.
    sw = swing[pick].clone()
    if ra is not None:
      sw[ra[0]] = ra[2]
    sw[:, 0] =torch.where(torch.isnan(ttc_from_pose), sw[:, 0], torch.maximum(sw[:, 0], torch.nan_to_num(ttc_from_pose)))
    c, sn = torch.cos(yaw), torch.sin(yaw)
    for i in (1, 4):
      x, y = sw[:, i].clone(), sw[:, i + 1].clone()
      sw[:, i], sw[:, i + 1] = c * x - sn * y, sn * x + c * y
    buf = getattr(env, "_swing_reset", None)
    if buf is None:
      buf = torch.full((env.num_envs, swing.shape[1]), float("nan"), device=env.device)
      env._swing_reset = buf
    buf[env_ids] = sw
    # Every frame's swing, for the rally's next balls (commands.RallyCommand._refeed).
    env._swing_pool = swing
    env._clip_of = clip_of
    # The robot's home on the court (where it was spawned), for court-based later balls.
    if getattr(env, "_home_xy", None) is None:
      env._home_xy = torch.zeros(env.num_envs, 2, device=env.device)
    env._home_xy[env_ids] = root[:, :2] - env.scene.env_origins[env_ids, :2]
    turn_share = float(os.environ.get("ADAPT_RALLY_TURN_SPAWN", "0"))
    if turn_share > 0.0:
      # A share of the episodes with a long way to go start with the body (not the ball) facing
      # the way the player travelled to it (the swing's pelvis travel), +-noise, ready to run
      # straight there. The players run facing the way they go (56-94% of the frames over
      # 1.5 m/s); the policy ran diagonally (60-69%), and turning first is a state it never
      # found by itself. The heading is set, not added to: the preparation clips are already
      # turned up to ~110 degrees, and adding 90 to that faced some of them backwards.
      noise = float(os.environ.get("ADAPT_RALLY_TURN_SPAWN_NOISE_DEG", "15"))
      min_travel = float(os.environ.get("ADAPT_RALLY_TURN_SPAWN_MIN_TRAVEL", "1.0"))
      far_t = torch.zeros(n, dtype=torch.bool, device=env.device)
      far_m = torch.zeros(n, dtype=torch.bool, device=env.device)
      far_s = os.environ.get("ADAPT_RALLY_TURN_SPAWN_FAR")
      if far_s:
        # ADAPT_RALLY_TURN_SPAWN_FAR = "share,d0,d1[,speed,setup,turned]": a share of the forehand
        # first balls start far from their stance - d ~ U(d0, d1) m along the clip's travel (a
        # random side when the clip barely moves) - and (a `turned` share, default all) facing
        # the run. The ball is where the clip had it from home; only the robot starts away, with
        # at least d / speed + setup s to get there. The far balls come later in the rally, from
        # a robot facing the net, and under domain randomisation its share of fast frames running
        # forward fell from 14% to 6% while the 3-4 m balls stalled (v44a): the turned spawns
        # taught running straight only on the clips' short first-ball runs.
        fv = [float(v) for v in far_s.split(",")]
        f_sh, d0, d1 = fv[:3]
        f_v = fv[3] if len(fv) > 3 else 1.8
        f_set = fv[4] if len(fv) > 4 else 0.6
        f_turn = fv[5] if len(fv) > 5 else 1.0
        mf = (torch.rand(n, device=env.device) < f_sh) & ~ev & ~hm
        # ADAPT_RALLY_TURN_SPAWN_FAR_STROKE = fh (default) | bh | all: which first balls start far.
        # bh is for the backhand mixed rally (its forehand balls are the frozen partner's), whose
        # teacher f_waistres 5997 met 4% of the backhands 1.5 m+ away (2026-11-25).
        f_st = os.environ.get("ADAPT_RALLY_TURN_SPAWN_FAR_STROKE", "fh")
        if sw.shape[1] > 6 and f_st != "all":
          mf = mf & ((sw[:, 6] > 0.5) if f_st == "bh" else (sw[:, 6] <= 0.5))
        if bool(mf.any()):
          k = int(mf.sum())
          t = sw[mf, 4:6]
          tn = t.norm(dim=-1, keepdim=True)
          side = torch.where(torch.rand(k, 1, device=env.device) < 0.5, -1.0, 1.0)
          u = torch.where(tn >= 0.3, t / tn.clamp(min=1e-6), torch.cat([torch.zeros_like(side), side], 1))
          d = d0 + (d1 - d0) * torch.rand(k, 1, device=env.device)
          s = u * (d - tn).clamp(min=0.0)
          root[mf, :2] -= s
          sw[mf, 1:3] += s
          sw[mf, 4:6] += s
          v_hi = os.environ.get("ADAPT_RALLY_TURN_SPAWN_FAR_SPEED_HI")
          if v_hi:
            # Each far ball its own budget speed ~ U(speed, SPEED_HI): one fixed speed set one
            # pace (g_fast at 2.4 ran no faster than f_far at 1.8 under the same test), while the
            # policy's speed does follow the time it is given (h_fix: peak 2.3 -> 2.9 m/s from
            # budget speed 1.8 to 3.5, with falls 9 -> 22%).
            fv_t = f_v + (float(v_hi) - f_v) * torch.rand(k, 1, device=env.device)
          else:
            fv_t = torch.full((k, 1), max(f_v, 0.1), device=env.device)
          sw[mf, 0] = torch.maximum(sw[mf, 0], d[:, 0] / fv_t[:, 0] + f_set)
          buf[env_ids] = sw
          if getattr(env, "_sgs_cfg", None) is not None:
            env._sgs_cfg[env_ids[mf]] = -1
            env._sgs_speed_u[env_ids[mf]] = torch.rand(k, device=env.device)
          far_t[mf] = torch.rand(k, device=env.device) < f_turn
          far_m = mf
      # Dash drills (dash.py): forehand first balls not already moved far, outside evaluation.
      from mjlab.tasks.rally import dash as _dash
      cand = ~ev & ~far_m & ~hm & torch.isfinite(sw[:, :6]).all(-1)
      if sw.shape[1] > 6:
        cand = cand & (sw[:, 6] <= 0.5)
      dm, dyaw = _dash.setup(env, env_ids, root, sw, cand)
      if dyaw is not None:
        buf[env_ids] = sw
        want = torch.zeros(int(dm.sum()), 4, device=env.device)
        want[:, 0], want[:, 3] = torch.cos(dyaw / 2), torch.sin(dyaw / 2)
        root[dm, 3:] = _retain_yaw(want, root[dm, 3:])
      m = (torch.rand(n, device=env.device) < turn_share) & (sw[:, 4:6].norm(dim=-1) >= min_travel)
      m = (m & ~ev & ~far_m & ~dm & ~hm) | far_t
      if os.environ.get("ADAPT_RALLY_TURN_SPAWN_FH_ONLY", "0") == "1" and sw.shape[1] > 6:
        # Forehand balls only. A backhand preparation pose turned toward the run keeps its
        # two-handed arms: with turned spawns the backhand learnt a +50-75 degree wrist roll
        # (bhexp_a_turn, v20e), without them the same setup did not (bhexp_a_basic).
        m = m & (sw[:, 6] <= 0.5)
      if bool(m.any()):
        k = int(m.sum())
        d = torch.atan2(sw[m, 5], sw[m, 4]) + torch.deg2rad((torch.rand(k, device=env.device) * 2 - 1) * noise)
        want = torch.zeros(k, 4, device=env.device)
        want[:, 0], want[:, 3] = torch.cos(d / 2), torch.sin(d / 2)
        root[m, 3:] = _retain_yaw(want, root[m, 3:])
  root_vel = torch.zeros(n, 6, device=env.device)
  if bool(hm.any()):
    from mjlab.utils.lab_api.math import quat_apply, quat_mul
    q = root[hm, 3:]
    cy = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    yq = torch.zeros(int(hm.sum()), 4, device=env.device)
    yq[:, 0], yq[:, 3] = torch.cos(cy / 2), torch.sin(cy / 2)
    off = torch.cat([hb["offset"][ho_row], torch.zeros_like(cy)[:, None]], -1)
    shift = quat_apply(yq, off)[:, :2]
    root[hm, :2] += shift
    # The ball and the stance stay where the clip had them: the swing is relative to the robot.
    sw[hm, 1:3] -= shift
    sw[hm, 4:6] -= shift
    env._swing_reset[env_ids] = sw
    root[hm, 2] = env.scene.env_origins[env_ids[hm], 2] + hb["height"][ho_row]
    root[hm, 3:] = quat_mul(yq, hb["quat"][ho_row])
    root_vel[hm, :3] = quat_apply(yq, hb["lin_vel"][ho_row])
    root_vel[hm, 3:] = quat_apply(yq, hb["ang_vel"][ho_row])
  if bool(hk.any()):
    # World-frame (the net is +x on every court): the robot's orientation and velocity as they were, the
    # stance that far away, the contact point where the clip had it from its stance, the time left.
    r_ = hrow[hk]
    root[hk, 2] = env.scene.env_origins[env_ids[hk], 2] + hbk["height"][r_]
    root[hk, 3:] = hbk["quat"][r_]
    root_vel[hk, :3] = hbk["lin_vel"][r_]
    root_vel[hk, 3:] = hbk["ang_vel"][r_]
    sw[hk, 1:3] = hbk["travel"][r_] + (sw[hk, 1:3] - sw[hk, 4:6])
    sw[hk, 4:6] = hbk["travel"][r_]
    sw[hk, 0] = hbk["tc"][r_]
    env._swing_reset[env_ids] = sw
  asset.write_root_link_pose_to_sim(root, env_ids=env_ids)
  asset.write_root_link_velocity_to_sim(root_vel, env_ids=env_ids)
  if crouched is not None and bool(crouched.any()):
    # Lower the crouched ones so their lower foot sits where a foot does standing on the floor.
    env.scene.write_data_to_sim()
    env.sim.forward()
    feet = [asset.body_names.index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
    fz = asset.data.body_link_pos_w[env_ids][:, feet, 2].min(dim=1).values - env.scene.env_origins[env_ids, 2]
    ref = float(os.environ.get("ADAPT_RALLY_FOOT_Z", "0.035"))
    drop = torch.where(crouched, (fz - ref - lift).clamp(min=0.0), torch.zeros_like(fz))
    root2 = root.clone()
    root2[:, 2] -= drop
    asset.write_root_link_pose_to_sim(root2, env_ids=env_ids)
