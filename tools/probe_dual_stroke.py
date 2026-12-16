"""Two stroke policies in one rally: the forehand policy plays the forehand balls, the backhand
policy the backhand ones, switching at each new ball (zero-shot dual). Per ball (1st, 2nd, 3rd)
and stroke: touched / landed, and for the later balls whether the stroke changed from the last.

    cd adapt && env $(cat <forehand config>.env | tr "\\n" " ") ADAPT_RALLY_STROKE_OBS=1 \
      ADAPT_RALLY_RESET_MOTIONS=<forehand+backhand prep dir> ADAPT_RALLY_BH_FREE_LEFT=1 \
      ADAPT_RALLY_SGS=0 PROBE_STEP=1e7 MUJOCO_GL=egl uv run python ../tools/probe_dual_stroke.py \
      <forehand model.pt> <backhand model.pt> [steps] [mode: dual|fh|bh|student]

mode student: the first checkpoint is one network for both strokes (tools/distill_adam_fb.py), reading
"goal_obs" then "actor" with the flag; the second is ignored. Ranges switch per ball as in dual.

The forehand policy is read as trained without the stroke flag (ADAPT_RALLY_GOAL_BASE: "goal_obs"
then "actor"), so the flag, appended last to "actor", is dropped for it; the backhand policy reads
"actor" with the flag. Each policy is rebuilt from its checkpoint (normalizer + ELU MLP, the mean
action), so the two can differ in width and inputs.
"""
import os
import sys

import numpy as np
import torch


class Actor(torch.nn.Module):
  def __init__(self, path: str, device: str):
    super().__init__()
    sd = torch.load(path, map_location=device, weights_only=False)["actor_state_dict"]
    ws = sorted(int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight"))
    layers = []
    for i, j in enumerate(ws):
      w = sd[f"mlp.{j}.weight"]
      lin = torch.nn.Linear(w.shape[1], w.shape[0])
      lin.weight.data.copy_(w); lin.bias.data.copy_(sd[f"mlp.{j}.bias"])
      layers.append(lin)
      if i < len(ws) - 1:
        layers.append(torch.nn.ELU())
    self.mlp = torch.nn.Sequential(*layers).to(device)
    self.mean = sd["obs_normalizer._mean"].to(device)
    self.std = sd["obs_normalizer._std"].to(device)
    self.n_in = ws and sd[f"mlp.{ws[0]}.weight"].shape[1]

  @torch.no_grad()
  def forward(self, x):
    if self.n_in and x.shape[1] == self.n_in - 1:
      # Trained with the racket's mass appended last (AdaPT racket_mix.py, ADAPT_RALLY_RACKET_MASS_OBS): the fixed
      # mass of this run, as the fraction of a configured ADAPT_RALLY_RACKET_MASS (1) or none (0).
      x = torch.cat([x, torch.full_like(x[:, :1], 1.0 if os.environ.get("ADAPT_RALLY_RACKET_MASS") else 0.0)], -1)
    return self.mlp(((x - self.mean) / (self.std + 1e-2)).clamp(-20, 20))


def range_switch(env, dev):
  """PROBE_FH_RANGE[_CORE]: the forehand policy's own joint ranges (json, as ADAPT_RALLY_JOINT_RANGE),
  held per env while it plays; the env's ranges (the backhand's) elsewhere. With the forehand+
  backhand ranges on its balls, mix_r 24999's first ball landed 56% instead of 84%.
  Returns set_range(use_bh_rows), to call before each step."""
  import os
  term = env.action_manager.get_term("latent")
  per_env_range = None
  if os.environ.get("PROBE_FH_RANGE"):
    import json
    names = list(term._target_names); nj = len(names)

    def vecs(rng_path, core_path):
      lo = torch.full((nj,), -float("inf"), device=dev); hi = torch.full((nj,), float("inf"), device=dev)
      for k_, (a_, b_) in json.load(open(rng_path))["limits"].items():
        lo[names.index(k_)], hi[names.index(k_)] = a_, b_
      clo, chi = lo.clone(), hi.clone(); has = torch.zeros(nj, dtype=torch.bool, device=dev)
      if core_path:
        for k_, (a_, b_) in json.load(open(core_path))["limits"].items():
          i_ = names.index(k_); clo[i_], chi[i_] = a_, b_; has[i_] = True
      return lo, hi, clo, chi, has
    f_ = vecs(os.environ["PROBE_FH_RANGE"], os.environ.get("PROBE_FH_RANGE_CORE"))
    b_ = vecs(os.environ["ADAPT_RALLY_JOINT_RANGE"], os.environ.get("ADAPT_RALLY_JOINT_RANGE_CORE"))
    term._core_has = f_[4] | b_[4]
    term._core_on = torch.zeros(env.num_envs, nj, dtype=torch.bool, device=dev)
    term._resample_core(None)
    per_env_range = (f_, b_)

  def set_range(use_bh_rows):
    if per_env_range is None:
      return
    f_, b_ = per_env_range; m_ = use_bh_rows.view(-1, 1)
    term._range_lo = torch.where(m_, b_[0], f_[0]); term._range_hi = torch.where(m_, b_[1], f_[1])
    term._core_lo = torch.where(m_, b_[2], f_[2]); term._core_hi = torch.where(m_, b_[3], f_[3])
  return set_range


def main():
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.rally.mdp import RallyState
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
  T = "Mjlab-Rally-Flat-Unitree-G1"
  dev = "cuda:0"
  mode = sys.argv[4] if len(sys.argv) > 4 else "dual"
  cfg = load_env_cfg(T, play=False); ag = load_rl_cfg(T); cfg.scene.num_envs = 512
  cfg.observations["actor"].enable_corruption = False
  env = ManagerBasedRlEnv(cfg=cfg, device=dev); w = RslRlVecEnvWrapper(env, clip_actions=ag.clip_actions)
  fh, bh = Actor(sys.argv[1], dev), Actor(sys.argv[2], dev)
  import os
  if os.environ.get("PROBE_STEP"):  # the curricula's training step (as probe_rally_balls.py); 1e7 = their end
    env.common_step_counter = int(float(os.environ["PROBE_STEP"]))
  cmd = env.command_manager.get_term("rally")
  chooser = None
  if os.environ.get("PROBE_CHOOSER"):  # stroke chooser (stroke_chooser.py) for the balls near the middle
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from stroke_chooser import install
    chooser = install(env, os.environ["PROBE_CHOOSER"], float(os.environ.get("PROBE_CHOOSER_Y", "1.0")))

  obs = w.get_observations()
  n_act, n_goal = obs["actor"].shape[1], obs["goal_obs"].shape[1]
  if mode == "student":  # one network for both strokes (distill_adam_fb.py): "goal_obs" then "actor" with the flag
    assert fh.n_in == n_goal + n_act, (fh.n_in, n_goal, n_act)
  else:  # the forehand reads the stroke flag too when trained in the forehand mixed rally (make_fh_mixrally_ckpt.py)
    assert fh.n_in in (n_goal + n_act - 1, n_goal + n_act, n_goal + n_act + 1), (fh.n_in, n_goal, n_act)
    assert bh.n_in in (n_act, n_act + 1), (bh.n_in, n_act)

  # per point: (ball index, touched, landed, backhand, previous ball's stroke or -1)
  per = []
  # how far the pelvis had to move for each ball: from the pelvis at the ball's start to the stance the
  # human clip took at contact (cmd._swing_stance); NaN when the ball has no stance
  robot = env.scene["robot"]; ip = list(robot.body_names).index("pelvis")

  def need_move():
    d_ = (cmd._swing_stance - (robot.data.body_link_pos_w[:, ip, :2] - env.scene.env_origins[:, :2])).norm(dim=-1)
    return torch.where(cmd._swing_stance_on, d_, torch.full_like(d_, float("nan")))
  need = need_move()
  prev_stroke = torch.full((env.num_envs,), -1.0, device=dev)
  # PROBE_REACH=1: per ball, the time the ball gives (time to contact when it first comes in), the pelvis's top
  # horizontal speed before contact, the distance still to the stance (cmd.target_stance) at the contact time (or the
  # first touch), and the share of its steps the run policy (ADAPT_RALLY_RUNNER) drove. Columns 7-10 of the rows.
  reach = os.environ.get("PROBE_REACH") == "1"
  r_bud = torch.full((env.num_envs,), float("nan"), device=dev); r_peak = torch.zeros(env.num_envs, device=dev)
  r_left = torch.full((env.num_envs,), float("nan"), device=dev); r_run = torch.zeros(env.num_envs, device=dev)
  r_n = torch.zeros(env.num_envs, device=dev); r_vc = torch.full((env.num_envs,), float("nan"), device=dev)
  r_go = torch.full((env.num_envs,), float("nan"), device=dev)  # time after the ball came in until the pelvis first ran > 0.8 m/s
  # PROBE_MISS=1 (with PROBE_REACH): per ball until its first touch, the closest the racket point came to the ball, the
  # ball minus racket at that moment in the heading frame (x net, y left, z up) and the swing phase then (s; 0 = due)
  miss_on = os.environ.get("PROBE_MISS") == "1"
  m_d = torch.full((env.num_envs,), float("nan"), device=dev); m_off = torch.full((env.num_envs, 3), float("nan"), device=dev)
  m_ph = torch.full((env.num_envs,), float("nan"), device=dev)
  if miss_on:
    from mjlab.tasks.rally.mdp import _heading_frame, _to_heading, ball_state, racket_pos

  m_prev = torch.full((env.num_envs, 3), float("nan"), device=dev)
  m_hz = torch.full((env.num_envs,), float("nan"), device=dev); m_bz = torch.full((env.num_envs,), float("nan"), device=dev)
  # the upper body's twist against the pelvis (torso yaw - pelvis yaw, deg, wrapped; + = chest turned left) and the torso's
  # lean behind its own facing (deg) at the closest moment, and the largest |twist| over the ball's last second
  m_tw = torch.full((env.num_envs,), float("nan"), device=dev); m_ln = torch.full((env.num_envs,), float("nan"), device=dev)
  m_twp = torch.full((env.num_envs,), float("nan"), device=dev)
  _bn = list(robot.body_names); i_tor = _bn.index("torso_link") if "torso_link" in _bn else ip

  def _yaw(qq):
    w_, x_, y_, z_ = qq.unbind(-1)
    return torch.atan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_))

  def twist_lean():
    qt = robot.data.body_link_quat_w[:, i_tor]; qp = robot.data.body_link_quat_w[:, ip]
    tw = torch.rad2deg(torch.remainder(_yaw(qt) - _yaw(qp) + torch.pi, 2 * torch.pi) - torch.pi)
    w_, x_, y_, z_ = qt.unbind(-1)
    fwd = torch.stack([1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ + w_ * z_)], -1)
    fwd = fwd / fwd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    up = torch.stack([2 * (x_ * z_ + w_ * y_), 2 * (y_ * z_ - w_ * x_)], -1)
    return tw, -torch.rad2deg(torch.asin((up * fwd).sum(-1).clamp(-1, 1)))

  def miss_update(fresh):
    # time base: the time to contact (swing_phase_due is the episode clock and only right for the first ball);
    # closest approach of the ball to the racket point between this step and the last (the ball moves 0.2-0.3 m a step)
    m_d[fresh] = float("nan"); m_off[fresh] = float("nan"); m_ph[fresh] = float("nan"); m_prev[fresh] = float("nan")
    m_hz[fresh] = float("nan"); m_bz[fresh] = float("nan")
    m_tw[fresh] = float("nan"); m_ln[fresh] = float("nan"); m_twp[fresh] = float("nan")
    bp, _ = ball_state(env); r = racket_pos(env); _, q = _heading_frame(env)
    tc = cmd.time_to_contact
    live = (tc < 1.0) & (tc > -0.5) & (env._rally_state.hits == 0)
    rel = bp - r; p0 = torch.where(torch.isnan(m_prev), rel, m_prev); dv = rel - p0
    u = (-(p0 * dv).sum(-1) / (dv * dv).sum(-1).clamp(min=1e-9)).clamp(0, 1)
    rc = p0 + u.unsqueeze(-1) * dv; dd = rc.norm(dim=-1)
    upd = live & (torch.isnan(m_d) | (dd < m_d))
    m_d.copy_(torch.where(upd, dd, m_d)); m_ph.copy_(torch.where(upd, -tc, m_ph))
    m_off.copy_(torch.where(upd.unsqueeze(1), _to_heading(rc, q), m_off))
    m_bz.copy_(torch.where(upd, r[:, 2] + rc[:, 2], m_bz))  # the ball's height at the closest moment
    m_hz.copy_(torch.where(upd, robot.data.body_link_pos_w[:, ip, 2] - env.scene.env_origins[:, 2], m_hz))  # pelvis height then
    tw_, ln_ = twist_lean()
    m_tw.copy_(torch.where(upd, tw_, m_tw)); m_ln.copy_(torch.where(upd, ln_, m_ln))
    m_twp.copy_(torch.where(live & (torch.isnan(m_twp) | (tw_.abs() > m_twp)), tw_.abs(), m_twp))
    m_prev.copy_(torch.where(live.unsqueeze(1), rel, torch.full_like(rel, float("nan"))))

  def reach_update(fresh):
    for t_ in (r_bud, r_left, r_vc, r_go):
      t_[fresh] = float("nan")
    for t_ in (r_peak, r_run, r_n):
      t_[fresh] = 0.0
    tc = cmd.time_to_contact; inc = tc < cmd.cfg.max_time_to_contact - 1e-3
    hits_ = getattr(env, "_rally_state").hits
    before = inc & (hits_ == 0) & (tc > -1e-3)
    r_bud.copy_(torch.where(inc & torch.isnan(r_bud), tc, r_bud))
    sp = robot.data.body_link_lin_vel_w[:, ip, :2].norm(dim=-1)
    r_peak.copy_(torch.where(before, torch.maximum(r_peak, sp), r_peak))
    dl = (cmd.target_stance[:, :2] + env.scene.env_origins[:, :2] - robot.data.body_link_pos_w[:, ip, :2]).norm(dim=-1)
    r_left.copy_(torch.where(before, dl, r_left))
    r_vc.copy_(torch.where(before, sp, r_vc))  # the pelvis's speed at contact (or the first touch)
    r_go.copy_(torch.where(before & (sp > 0.8) & torch.isnan(r_go), r_bud - tc, r_go))
    ro = getattr(env, "_runner_on", None)
    if ro is not None:
      r_run.add_(torch.where(before, ro.float().view(-1), torch.zeros_like(r_run))); r_n.add_(before.float())
  # PROBE_HARD_BANK=<out.npz>: per ball whose stance was >= PROBE_HARD_MIN (1.0) m away at the start, the robot's
  # state at a time to contact drawn per ball from U(0.35, 0.9) s (before any touch): joints, root height,
  # orientation and velocities (world frame), the way still to the stance and the time left - and how the ball
  # ended. Saved as <out>_all.npz (every row) and <out>.npz (the missed and fallen ones that a 3 m/s run could
  # still reach), for the rally's hard starts (AdaPT reset.py ADAPT_RALLY_HARD_BANK).
  hard_out = os.environ.get("PROBE_HARD_BANK")
  hard_min = float(os.environ.get("PROBE_HARD_MIN", "1.0"))
  hb_rows = []
  if hard_out:
    nE = env.num_envs; nJ = robot.data.joint_pos.shape[1]
    hT = 0.35 + 0.55 * torch.rand(nE, device=dev); hHave = torch.zeros(nE, dtype=torch.bool, device=dev)
    hS = torch.zeros(nE, 1 + 2 + 1 + 4 + 3 + 3 + 2 * nJ + 2, device=dev)

  def hard_step(fresh):
    hT[fresh] = 0.35 + 0.55 * torch.rand(int(fresh.sum()), device=dev); hHave[fresh] = False
    tc = cmd.time_to_contact; inc = tc < cmd.cfg.max_time_to_contact - 1e-3
    take = inc & (env._rally_state.hits == 0) & (tc > 0) & (tc <= hT) & ~hHave & (need >= hard_min)
    if take.any():
      org = env.scene.env_origins
      rp_ = robot.data.root_link_pos_w
      tr = cmd._swing_stance - (rp_[:, :2] - org[:, :2])
      sp_ = robot.data.body_link_lin_vel_w[:, ip, :2].norm(dim=-1)
      row = torch.cat([tc[:, None], tr, (rp_[:, 2] - org[:, 2])[:, None], robot.data.root_link_quat_w,
                       robot.data.root_link_lin_vel_w, robot.data.root_link_ang_vel_w, robot.data.joint_pos,
                       robot.data.joint_vel, need[:, None], sp_[:, None]], -1)
      hS[take] = row[take]; hHave[take] = True

  def hard_flush(ids, h, l, f, b):
    hv = hHave[ids].cpu().numpy()
    if hv.any():
      st_ = hS[ids].cpu().numpy()
      for i_ in np.nonzero(hv)[0]:
        hb_rows.append(np.concatenate([st_[i_], [b[i_], h[i_], l[i_], f[i_]]]))
    hHave[ids] = False
  orig = RallyState.reset

  # PROBE_AIM=<out.npz>: does the return go where it was told? At the first racket contact: the target landing point
  # (cmd.target_land, the policy's command), the pelvis position, the incoming ball's velocity (0.1 s before),
  # pelvis and torso yaw at contact and 0.3 / 0.5 s before; at the point's end: where the ball first bounced on the
  # far side (RallyState.land_point; NaN if it did not land). Rows: ball, touched, landed, backhand, need, then these.
  aim_out = os.environ.get("PROBE_AIM")
  if aim_out:
    KA = 30; aring = torch.zeros(KA, env.num_envs, 4, device=dev); ap = [0]  # pelvis yaw, torso yaw, ball vx, vy
    a_snap = torch.full((env.num_envs, 13), float("nan"), device=dev); a_rows = []
    a_prev_hits = [torch.zeros(env.num_envs, dtype=torch.long, device=dev)]
    n03, n05 = int(round(0.3 / env.step_dt)), int(round(0.5 / env.step_dt))

  # PROBE_BALLOUT=<out.npz>: the return as it leaves the racket. At the end of the control step of the first racket
  # contact: ball position (from the env origin), velocity, angular velocity (world), the target landing point; at the
  # point's end the far-side landing point (NaN if none). Rows: ball, touched, landed, backhand, need, then these.
  bo_out = os.environ.get("PROBE_BALLOUT")
  if bo_out:
    bo_snap = torch.full((env.num_envs, 11), float("nan"), device=dev); bo_rows = []
    bo_prev = [torch.zeros(env.num_envs, dtype=torch.long, device=dev)]

  # PROBE_RACKET=<out.npz>: the racket head after the stroke. From the first racket contact for 1.5 s (or until the next
  # ball comes in): the head's lowest point above the floor (racket_head_low) at contact, its minimum and when, at +0.25 /
  # 0.5 / 0.75 / 1.0 s, the floor's largest push on it (N) and the steps it pushed > 1 N. Rows: ball, touched, landed,
  # backhand, need, fell, then these. Does the forehand put the racket down to hold its balance, or only pass near the floor?
  # Also the torso's lean behind its own facing (deg, + = chest back; as PROBE_FALL_DETAIL's back_lean) at contact, its
  # largest value in the window and when, and at +0.5 s: does the backhand lean back after the hit? And its split: the
  # pelvis's own lean (same measure) and the waist pitch joint (deg) at contact and at the torso's largest lean.
  rk_out = os.environ.get("PROBE_RACKET")
  if rk_out:
    from mjlab.tasks.rally import mdp as _rk_mdp
    nR = int(round(1.5 / env.step_dt)); nq = [int(round(t_ / env.step_dt)) for t_ in (0.25, 0.5, 0.75, 1.0)]
    rk_age = torch.full((env.num_envs,), -1, dtype=torch.long, device=dev)
    rk_snap = torch.full((env.num_envs, 18), float("nan"), device=dev); rk_rows = []
    _rk_bn = list(robot.body_names); rk_tor = _rk_bn.index("torso_link") if "torso_link" in _rk_bn else ip
    rk_wp = list(robot.joint_names).index("waist_pitch_joint")
    def rk_lean(bi=None):
      w_, x_, y_, z_ = robot.data.body_link_quat_w[:, rk_tor if bi is None else bi].unbind(-1)
      fwd = torch.stack([1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ + w_ * z_)], -1)
      fwd = fwd / fwd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
      up = torch.stack([2 * (x_ * z_ + w_ * y_), 2 * (y_ * z_ - w_ * x_)], -1)
      return -torch.rad2deg(torch.asin((up * fwd).sum(-1).clamp(-1, 1)))
    rk_prev = torch.zeros(env.num_envs, dtype=torch.long, device=dev)
  # PROBE_FALL_DETAIL=<out.npz>: the body's state over the last K steps of each point, saved with the per-point rows
  # (tools/fall_analysis.py reads it). Features: whole-body CoM height, pelvis height, pelvis horizontal speed, tilt
  # (deg), ankles' horizontal distance, CoM and capture point (CoM + v / sqrt(g / z)) horizontal distance to the
  # segment between the ankles, lower ankle's height, CoM horizontal speed.
  detail = os.environ.get("PROBE_FALL_DETAIL")
  K = 50
  if detail:
    names = list(robot.body_names)
    feet = []
    for side in ("left", "right"):
      c = [i for i, n in enumerate(names) if n.startswith(side) and any(t in n for t in ("ankle_roll", "foot", "toe"))]
      feet.append(min(c, key=lambda i: float(robot.data.body_link_pos_w[0, i, 2])))
    rid = robot.data.indexing.root_body_id
    itor = names.index("torso_link") if "torso_link" in names else ip
    print("fall detail: feet", names[feet[0]], names[feet[1]], "; root", names[rid])
    ring = torch.zeros(K, env.num_envs, 15, device=dev); rp = [0]
    age = torch.zeros(env.num_envs, device=dev); snaps, snap_age, snap_early = [], [], []
    E = 75  # also the first E steps from each ball's start (NaN after the point ended), to compare at equal times
    early = torch.full((env.num_envs, E, 15), float("nan"), device=dev)
    # the body at the point's first racket contact and 0.2 s before it (NaN when the ball was not touched)
    atc = torch.full((env.num_envs, 2, 15), float("nan"), device=dev); snap_atc = []
    prev_hits = torch.zeros(env.num_envs, dtype=torch.long, device=dev)
    # how close the leg motors are to their effort limits (max |force| / limit over both sides), per group
    SAT = ("knee", "hip_pitch", "hip_roll", "ankle_pitch", "ankle_roll")
    an = list(robot.actuator_names); cid = robot.data.indexing.ctrl_ids.cpu().numpy()
    lim = torch.as_tensor(env.sim.mj_model.actuator_forcerange[cid, 1], device=dev, dtype=torch.float32)
    sat_cols = [[i for i, n in enumerate(an) if g + "_joint" in n] for g in SAT]
    print("effort limits:", {g: float(lim[c[0]]) for g, c in zip(SAT, sat_cols)})
    # + the planted sole's slip (horizontal speed of a foot below 7 cm, max over feet; 0 when both are up) and the leg
    # commands' jitter (mean |action change| per step over the hip / knee / ankle joints)
    SAT = SAT + ("sole_slip", "leg_jitter", "upper_excess", "upper_pinned")
    # + how far the upper body's asked-for joint targets sit outside the rally's range (the players' range clamp,
    # LatentJointAction._pre_clamp): the summed excess (rad) and the share of upper-body joints cut by > 0.05 rad
    aterm = env.action_manager.get_term(env.action_manager.active_terms[0])
    up_cols = [i for i, n in enumerate(aterm._target_names) if not any(t in n for t in ("hip", "knee", "ankle"))]
    legs = [i for i, n in enumerate(an) if any(t in n for t in ("hip", "knee", "ankle"))]
    sring = torch.zeros(K, env.num_envs, len(SAT), device=dev); snap_sat = []
    early_s = torch.full((env.num_envs, E, len(SAT)), float("nan"), device=dev); snap_early_s = []
    last_act = [None]

    def sat(act_):
      r_ = robot.data.actuator_force.abs() / lim.clamp(min=1e-3)
      cols = [r_[:, c].max(-1).values for c in sat_cols]
      fp = robot.data.body_link_pos_w[:, feet]; fv = robot.data.body_link_lin_vel_w[:, feet, :2].norm(dim=-1)
      cols.append(torch.where(fp[..., 2] < 0.07, fv, torch.zeros_like(fv)).max(-1).values)
      jit = torch.zeros(env.num_envs, device=dev) if last_act[0] is None else (act_[:, legs] - last_act[0][:, legs]).abs().mean(-1)
      last_act[0] = act_.clone(); cols.append(jit)
      pre_ = getattr(aterm, "_pre_clamp", None)
      if pre_ is None:
        cols += [torch.zeros(env.num_envs, device=dev)] * 2
      else:
        ex_ = (pre_[:, up_cols] - aterm._processed_actions[:, up_cols]).abs()
        cols += [ex_.sum(-1), (ex_ > 0.05).float().mean(-1)]
      return torch.stack(cols, -1)
    prev_com = [robot.data.data.subtree_com[:, rid].clone()]

    def seg_dist(p_, a_, b_):
      ab = b_ - a_; t = ((p_ - a_) * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-6)
      return (p_ - (a_ + t.clamp(0, 1).unsqueeze(-1) * ab)).norm(dim=-1)

    def back_lean():  # torso's lean behind its own facing (deg; + = chest back, - = bent forward)
      w_, x_, y_, z_ = robot.data.body_link_quat_w[:, itor].unbind(-1)
      fwd = torch.stack([1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ + w_ * z_)], -1)
      fwd = fwd / fwd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
      up = torch.stack([2 * (x_ * z_ + w_ * y_), 2 * (y_ * z_ - w_ * x_)], -1)
      return -torch.rad2deg(torch.asin((up * fwd).sum(-1).clamp(-1, 1)))

    def travel_lean():  # torso's lean into the pelvis's horizontal travel (deg, + = toward where it moves) and the
      # angle between that travel and the pelvis's facing (deg, 0-180; > 90 = moving backward); nan under 0.3 m/s
      v_ = robot.data.root_link_lin_vel_w[:, :2]; sp_ = v_.norm(dim=-1); u_ = v_ / sp_.unsqueeze(-1).clamp(min=1e-6)
      w_, x_, y_, z_ = robot.data.body_link_quat_w[:, itor].unbind(-1)
      up = torch.stack([2 * (x_ * z_ + w_ * y_), 2 * (y_ * z_ - w_ * x_)], -1)
      lean = torch.rad2deg(torch.asin((up * u_).sum(-1).clamp(-1, 1)))
      w_, x_, y_, z_ = robot.data.body_link_quat_w[:, ip].unbind(-1)
      h_ = torch.stack([1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ + w_ * z_)], -1)
      h_ = h_ / h_.norm(dim=-1, keepdim=True).clamp(min=1e-6)
      ang = torch.rad2deg(torch.acos((h_ * u_).sum(-1).clamp(-1, 1)))
      nan_ = torch.full_like(sp_, float("nan")); slow = sp_ < 0.3
      return torch.where(slow, nan_, lean), torch.where(slow, nan_, ang)

    gb_ = [float(x) for x in (os.environ.get("ADAPT_RALLY_GOAL_BASE") or "0.8,1.5").split(",")]

    def run_phase():  # the goal policy's run (goal_base.teacher_phase: incoming, stance > d_min away, > t_ho before
      # contact) as 0/1, the time to contact (s) and the stance distance (m)
      t_ = cmd.time_to_contact
      d_ = (cmd.target_stance[:, :2] + env.scene.env_origins[:, :2] - robot.data.root_link_pos_w[:, :2]).norm(dim=-1)
      ph = ((t_ < cmd.cfg.max_time_to_contact - 1e-3) & (d_ > gb_[1]) & (t_ > gb_[0])).float()
      return ph, t_, d_

    def feat():
      com = robot.data.data.subtree_com[:, rid].clone()
      vcom = (com - prev_com[0]) / env.step_dt; prev_com[0] = com
      pel = robot.data.body_link_pos_w[:, ip]; fl = robot.data.body_link_pos_w[:, feet[0]]
      fr = robot.data.body_link_pos_w[:, feet[1]]
      cp = com[:, :2] + vcom[:, :2] / torch.sqrt(9.81 / com[:, 2].clamp(min=0.1)).unsqueeze(-1)
      tilt = torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1)))
      return torch.stack([com[:, 2], pel[:, 2], robot.data.root_link_lin_vel_w[:, :2].norm(dim=-1), tilt,
                          (fl[:, :2] - fr[:, :2]).norm(dim=-1), seg_dist(com[:, :2], fl[:, :2], fr[:, :2]),
                          seg_dist(cp, fl[:, :2], fr[:, :2]), torch.minimum(fl[:, 2], fr[:, 2]),
                          vcom[:, :2].norm(dim=-1), back_lean(), *run_phase(), *travel_lean()], -1)

  def reset(self, env_ids):
    ids = torch.as_tensor(env_ids, device=dev) if env_ids is not None else torch.arange(env.num_envs, device=dev)
    k = cmd._balls_done[ids].cpu().numpy(); h = (self.hits[ids] > 0).cpu().numpy(); l = self.landed[ids].cpu().numpy()
    b = cmd.stroke_backhand[ids].cpu().numpy(); p = prev_stroke[ids].cpu().numpy(); q = need[ids].cpu().numpy()
    if aim_out:
      lp_ = torch.where(self.landed[ids].unsqueeze(-1), self.land_point[ids, :2], torch.full_like(self.land_point[ids, :2], float("nan")))
      a_rows.append(np.concatenate([np.stack([k, h, l, b, q], -1), a_snap[ids].cpu().numpy(), lp_.cpu().numpy()], -1))
      a_snap[ids] = float("nan")
    if bo_out:
      lpb = torch.where(self.landed[ids].unsqueeze(-1), self.land_point[ids, :2], torch.full_like(self.land_point[ids, :2], float("nan")))
      bo_rows.append(np.concatenate([np.stack([k, h, l, b, q], -1), bo_snap[ids].cpu().numpy(), lpb.cpu().numpy()], -1))
      bo_snap[ids] = float("nan")
    tm = env.termination_manager; fl = torch.zeros(len(ids), dtype=torch.bool, device=dev)
    for nm_ in ("fell_over", "too_low"):  # the point ended in a fall (the episode's end, at this step)
      if nm_ in tm.active_terms:
        fl |= tm.get_term(nm_)[ids].bool()
    f = fl.cpu().numpy()
    if rk_out:
      rk_rows.append(np.concatenate([np.stack([k, h, l, b, q, f], -1), rk_snap[ids].cpu().numpy()], -1))
      rk_snap[ids] = float("nan"); rk_age[ids] = -1
    rx = [t_[ids].cpu().numpy() for t_ in (r_bud, r_peak, r_left)] + [(r_run[ids] / r_n[ids].clamp(min=1)).cpu().numpy()]
    rx.append(r_vc[ids].cpu().numpy()); rx.append(r_go[ids].cpu().numpy())
    rx.append(m_d[ids].cpu().numpy()); rx += [m_off[ids, j].cpu().numpy() for j in range(3)]; rx.append(m_ph[ids].cpu().numpy())
    rx.append(m_bz[ids].cpu().numpy()); rx.append(m_hz[ids].cpu().numpy())
    rx += [t_[ids].cpu().numpy() for t_ in (m_tw, m_ln, m_twp)]
    for row in zip(k, h, l, b, p, q, f, *rx):
      per.append(tuple(float(x) for x in row))
    if detail:
      order = [(rp[0] - K + j) % K for j in range(K)]
      snaps.append(ring[order][:, ids].permute(1, 0, 2).cpu().numpy()); snap_age.append(age[ids].cpu().numpy())
      snap_early.append(early[ids].cpu().numpy()); early[ids] = float("nan")
      snap_early_s.append(early_s[ids].cpu().numpy()); early_s[ids] = float("nan")
      snap_atc.append(atc[ids].cpu().numpy()); atc[ids] = float("nan")
      snap_sat.append(sring[order][:, ids].permute(1, 0, 2).cpu().numpy())
    if hard_out:
      hard_flush(ids, h, l, f, b)
    return orig(self, env_ids)
  RallyState.reset = reset

  # PROBE_FALL_CLIPS=<out.mp4>[,n]: the last 2 s before each fall (whole-scene qpos), the first n (12) played back to
  # back from a camera that follows the pelvis
  clips_arg = os.environ.get("PROBE_FALL_CLIPS")
  clips, clip_info = [], []
  if clips_arg:
    KQ = 100
    qring = torch.zeros(KQ, env.num_envs, env.sim.data.qpos.shape[1], device=dev); qp = [0]
    n_clips = int(clips_arg.split(",")[1]) if "," in clips_arg else 12
    orig_reset2 = RallyState.reset

    def reset_clip(self, env_ids):
      ids = torch.as_tensor(env_ids, device=dev) if env_ids is not None else torch.arange(env.num_envs, device=dev)
      tm = env.termination_manager; fl = torch.zeros(len(ids), dtype=torch.bool, device=dev)
      for nm_ in ("fell_over", "too_low"):
        if nm_ in tm.active_terms:
          fl |= tm.get_term(nm_)[ids].bool()
      if len(clips) < n_clips and qp[0] >= KQ:
        order = [(qp[0] - KQ + j) % KQ for j in range(KQ)]
        for i_ in ids[fl].tolist()[: n_clips - len(clips)]:
          q_ = qring[order][:, i_].cpu().numpy().copy(); o_ = env.scene.env_origins[i_].cpu().numpy()
          clips.append((q_, o_))
          clip_info.append((int(cmd._balls_done[i_]), int(cmd.stroke_backhand[i_] > 0.5), int(self.hits[i_] > 0)))
      return orig_reset2(self, env_ids)
    RallyState.reset = reset_clip

  set_range = range_switch(env, dev)

  steps = int(sys.argv[3]) if len(sys.argv) > 3 else 600
  falls = 0; ends = 0
  last_balls = cmd._balls_done.clone()
  cur_stroke = cmd.stroke_backhand.clone()
  for _ in range(steps):
    if mode == "student":
      a_fh = a_bh = fh(torch.cat([obs["goal_obs"], obs["actor"]], -1))
    else:
      a_fh = fh(torch.cat([obs["goal_obs"], obs["actor"] if fh.n_in >= n_goal + n_act else obs["actor"][:, :-1]], -1))
      a_bh = bh(obs["actor"])
    if mode == "fh":
      act = a_fh
    elif mode == "bh":
      act = a_bh
    else:
      use_bh = (cmd.stroke_backhand > 0.5).unsqueeze(-1)
      act = torch.where(use_bh, a_bh, a_fh)
    set_range(torch.full((env.num_envs,), mode == "bh", device=dev) if mode != "dual" else cmd.stroke_backhand > 0.5)
    obs, _, dones, extras = w.step(act)
    d = dones.bool()
    ends += int(d.sum())
    to = extras.get("time_outs")
    if to is not None:
      falls += int((d & ~to.bool()).sum())
    # the stroke of the ball that was just played, for the next ball's "switched" record
    nb = cmd._balls_done != last_balls
    need = torch.where(nb | d, need_move(), need)
    if reach:
      reach_update(nb | d)
    if miss_on:
      miss_update(nb | d)
    if hard_out:
      hard_step(nb | d)
    prev_stroke = torch.where(nb, cur_stroke, prev_stroke)
    prev_stroke = torch.where(d, torch.full_like(prev_stroke, -1.0), prev_stroke)
    last_balls = cmd._balls_done.clone()
    cur_stroke = cmd.stroke_backhand.clone()
    if clips_arg:
      qring[qp[0] % KQ] = env.sim.data.qpos; qp[0] += 1
    if aim_out:
      _, bv_ = (env.scene["ball"].data.root_link_pos_w, env.scene["ball"].data.root_link_lin_vel_w)
      aring[ap[0] % KA] = torch.stack([_yaw(robot.data.body_link_quat_w[:, ip]), _yaw(robot.data.body_link_quat_w[:, i_tor]),
                                       bv_[:, 0], bv_[:, 1]], -1); ap[0] += 1
      hits_a = getattr(env, "_rally_state").hits
      fa = (hits_a > 0) & (a_prev_hits[0] == 0) & ~d
      if fa.any():
        now_ = aring[(ap[0] - 1) % KA]; b03 = aring[(ap[0] - 1 - n03) % KA]; b05 = aring[(ap[0] - 1 - n05) % KA]
        bin_ = aring[(ap[0] - 1 - 5) % KA]
        pel_ = robot.data.body_link_pos_w[:, ip, :2] - env.scene.env_origins[:, :2]
        row_ = torch.cat([cmd.target_land[:, :2], pel_, bin_[:, 2:4], now_[:, :2], b03[:, :2], b05[:, :2],
                          torch.full_like(pel_[:, :1], float("nan"))], -1)
        a_snap[fa] = row_[fa]
      a_prev_hits[0] = hits_a.clone()
    if bo_out:
      hb_ = env._rally_state.hits
      fb_ = (hb_ > 0) & (bo_prev[0] == 0) & ~d
      if fb_.any():
        bd_ = env.scene["ball"].data
        row_ = torch.cat([bd_.root_link_pos_w - env.scene.env_origins, bd_.root_link_lin_vel_w, bd_.root_link_ang_vel_w,
                          cmd.target_land[:, :2]], -1)
        bo_snap[fb_] = row_[fb_]
      bo_prev[0] = hb_.clone()
    if rk_out:
      hz_ = _rk_mdp.racket_head_low(env)
      fz_ = env.scene["racket_ground_collision"].data.force
      fz_ = fz_.reshape(fz_.shape[0], -1, 3).norm(dim=-1).max(dim=-1).values
      hr_ = env._rally_state.hits
      fr_ = (hr_ > 0) & (rk_prev == 0) & ~d
      bz_ = env.scene["ball"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
      rk_age.copy_(torch.where((rk_age >= 0) & ~fr_, rk_age + 1, rk_age)); rk_age[fr_] = 0
      ln_ = rk_lean(); lp_ = rk_lean(ip); wp_ = torch.rad2deg(robot.data.joint_pos[:, rk_wp])
      if fr_.any():
        rk_snap[fr_] = torch.stack([hz_, bz_, hz_, torch.zeros_like(hz_)] + [torch.full_like(hz_, float("nan"))] * 4
                                   + [torch.zeros_like(hz_)] * 2 + [ln_, ln_, torch.zeros_like(hz_),
                                   torch.full_like(hz_, float("nan")), lp_, wp_, lp_, wp_], -1)[fr_]
      win_ = (rk_age >= 0) & (rk_age <= nR)
      lo_ = win_ & (hz_ < rk_snap[:, 2])
      rk_snap[lo_, 2] = hz_[lo_]; rk_snap[lo_, 3] = rk_age[lo_].float() * env.step_dt
      for j_, n_ in enumerate(nq):
        m_ = rk_age == n_
        rk_snap[m_, 4 + j_] = hz_[m_]
      rk_snap[win_, 8] = torch.maximum(rk_snap[win_, 8], fz_[win_])
      rk_snap[win_, 9] += (fz_[win_] > 1.0).float()
      hi_ = win_ & (ln_ > rk_snap[:, 11])
      rk_snap[hi_, 11] = ln_[hi_]; rk_snap[hi_, 12] = rk_age[hi_].float() * env.step_dt
      rk_snap[hi_, 16] = lp_[hi_]; rk_snap[hi_, 17] = wp_[hi_]
      m_ = rk_age == nq[1]
      rk_snap[m_, 13] = ln_[m_]
      rk_prev.copy_(hr_)
    if detail:
      x_ = feat(); s_ = sat(act); ring[rp[0] % K] = x_; sring[rp[0] % K] = s_; rp[0] += 1
      age = torch.where(nb | d, torch.zeros_like(age), age + 1)
      ai = age.long(); w_ = ai < E
      early[w_.nonzero().squeeze(-1), ai[w_]] = x_[w_]; early_s[w_.nonzero().squeeze(-1), ai[w_]] = s_[w_]
      hits_ = getattr(env, "_rally_state").hits
      first = (hits_ > 0) & (prev_hits == 0) & ~d
      if first.any():
        atc[first, 0] = x_[first]; atc[first, 1] = ring[(rp[0] - 1 - 10) % K][first]
      prev_hits = hits_.clone()

  if hard_out and hb_rows:
    H_ = np.array(hb_rows, dtype=np.float32); nJ_ = robot.data.joint_pos.shape[1]
    cols = {"tc": H_[:, 0], "travel": H_[:, 1:3], "height": H_[:, 3], "quat": H_[:, 4:8], "lin_vel": H_[:, 8:11],
            "ang_vel": H_[:, 11:14], "joint_pos": H_[:, 14:14 + nJ_], "joint_vel": H_[:, 14 + nJ_:14 + 2 * nJ_],
            "need": H_[:, 14 + 2 * nJ_], "speed": H_[:, 15 + 2 * nJ_], "backhand": H_[:, 16 + 2 * nJ_],
            "touched": H_[:, 17 + 2 * nJ_], "landed": H_[:, 18 + 2 * nJ_], "fell": H_[:, 19 + 2 * nJ_]}
    jn_ = np.array(list(robot.joint_names))
    base_ = hard_out[:-4] if hard_out.endswith(".npz") else hard_out
    np.savez(base_ + "_all.npz", joint_names=jn_, **cols)
    keep = (cols["landed"] < 0.5) & (np.linalg.norm(cols["travel"], axis=1) / np.clip(cols["tc"], 0.1, None) <= 3.0)
    np.savez(base_ + ".npz", joint_names=jn_, **{k: v[keep] for k, v in cols.items()})
    print(f"hard bank: {len(H_)} rows, kept {int(keep.sum())} (missed or fell, reachable at 3 m/s): "
          f"fh {int((keep & (cols['backhand'] < 0.5)).sum())}, bh {int((keep & (cols['backhand'] > 0.5)).sum())}, "
          f"fell {int((keep & (cols['fell'] > 0.5)).sum())}")
  a = np.array(per, dtype=float)
  if clips_arg and clips:  # saved for tools/render_fall_clips.py: the model (.mjb) and the clips (.npz)
    import mujoco
    out_ = os.path.splitext(clips_arg.split(",")[0])[0]
    mujoco.mj_saveModel(env.sim.mj_model, out_ + ".mjb", None)
    np.savez_compressed(out_ + ".npz", qpos=np.stack([c[0] for c in clips]), origin=np.stack([c[1] for c in clips]),
                        info=np.array(clip_info), dt=env.step_dt)
    print(f"fall clips: {len(clips)} -> {out_}.npz / .mjb")
  if rk_out and rk_rows:
    np.savez(rk_out, rows=np.concatenate(rk_rows).astype(np.float32),
             cols=np.array(["ball", "touched", "landed", "backhand", "need", "fell", "z0", "bz0", "zmin", "tmin",
                            "z25", "z50", "z75", "z100", "fmax", "nground", "lean0", "leanmax", "tleanmax", "lean50",
                            "plean0", "wpitch0", "pleanmax", "wpitchmax"]))
    print("racket rows saved:", rk_out)
  if bo_out and bo_rows:
    np.savez(bo_out, rows=np.concatenate(bo_rows).astype(np.float32),
             cols=np.array(["ball", "touched", "landed", "backhand", "need", "px", "py", "pz", "vx", "vy", "vz",
                            "wx", "wy", "wz", "tx", "ty", "lx", "ly"]))
    print("ball-out rows saved:", bo_out)
  if aim_out and a_rows:
    np.savez(aim_out, rows=np.concatenate(a_rows).astype(np.float32),
             cols=np.array(["ball", "touched", "landed", "backhand", "need", "tx", "ty", "px", "py", "bvx", "bvy",
                            "yaw_p0", "yaw_t0", "yaw_p03", "yaw_t03", "yaw_p05", "yaw_t05", "unused", "lx", "ly"]))
    print("aim rows saved:", aim_out)
  if detail:
    np.savez_compressed(detail, per=a, ring=np.concatenate(snaps), age=np.concatenate(snap_age),
                        early=np.concatenate(snap_early), early_sat=np.concatenate(snap_early_s), atc=np.concatenate(snap_atc),
                        sat=np.concatenate(snap_sat), sat_names=np.array(SAT), dt=env.step_dt)
    print("fall detail saved:", detail)
  print(f"mode {mode}; points {len(a)}; episodes ended {ends}, of them not by time-out {falls} ({falls / max(ends, 1):.0%})")
  if chooser is not None:
    print(f"  stroke chooser: {chooser['cand']} balls near the middle, run-around on {chooser['ra'] / max(chooser['cand'], 1):.0%}")
  for k in sorted(set(a[:, 0].astype(int))):
    s = a[a[:, 0] == k]
    line = f"  ball {k + 1}: {len(s)} points; touched {s[:, 1].mean():.0%}, landed {s[:, 2].mean():.0%}"
    for nm, m in (("forehand", s[:, 3] < 0.5), ("backhand", s[:, 3] > 0.5)):
      if m.sum():
        line += f" | {nm} {int(m.sum())}: touched {s[m, 1].mean():.0%}, landed {s[m, 2].mean():.0%}"
    print(line)
  later = a[(a[:, 0] > 0) & (a[:, 4] >= 0)]
  if len(later):
    print("  later balls by the previous ball's stroke:")
    for nm, prev, cur in (("FH->FH", 0, 0), ("FH->BH", 0, 1), ("BH->FH", 1, 0), ("BH->BH", 1, 1)):
      m = ((later[:, 4] > 0.5) == bool(prev)) & ((later[:, 3] > 0.5) == bool(cur))
      if m.sum():
        print(f"    {nm} {int(m.sum())}: touched {later[m, 1].mean():.0%}, landed {later[m, 2].mean():.0%}")
  if os.environ.get("PROBE_FALLS"):  # where the falls are: by ball, before or after touching it
    print("  falls (fell_over / too_low) per 1000 points, by ball, untouched / after touching:")
    for k in range(int(a[:, 0].max()) + 1):
      s = a[a[:, 0] == k]
      if len(s):
        print(f"    ball {k + 1}: {1000 * s[:, 6].mean():.0f} | untouched {1000 * (s[:, 6] * (1 - s[:, 1])).mean():.0f}"
              f", after touching {1000 * (s[:, 6] * s[:, 1]).mean():.0f}")
  if os.environ.get("PROBE_MOVE_BINS"):
    print("  all balls by how far the pelvis had to move (start to the clip's stance at contact):"
          f" {np.isfinite(a[:, 5]).mean():.0%} with a stance, median {np.nanmedian(a[:, 5]) if np.isfinite(a[:, 5]).any() else float('nan'):.2f} m")
    for nm, m0 in (("forehand", a[:, 3] < 0.5), ("backhand", a[:, 3] > 0.5)):
      for lo, hi in ((0.0, 0.3), (0.3, 0.8), (0.8, 1.5), (1.5, 9.0)):
        m = m0 & (a[:, 5] >= lo) & (a[:, 5] < hi)
        if m.sum() >= 5:
          print(f"    {nm} {lo}-{hi} m {int(m.sum())}: touched {a[m, 1].mean():.0%}, landed {a[m, 2].mean():.0%}")
  if reach:  # how far balls are reached: by stroke and how far the pelvis had to move
    print("  reach (arrived = stance within 0.5 m at contact; need = distance / time given; run = share driven by the runner):")
    for nm, m0 in (("forehand", a[:, 3] < 0.5), ("backhand", a[:, 3] > 0.5)):
      for lo, hi in ((0.0, 0.8), (0.8, 1.5), (1.5, 2.5), (2.5, 9.0)):
        m = m0 & (a[:, 5] >= lo) & (a[:, 5] < hi) & np.isfinite(a[:, 9])
        if m.sum() < 5:
          continue
        s = a[m]; arr = s[:, 9] < 0.5; need_v = s[:, 5] / np.clip(s[:, 7], 0.1, None)
        la = s[arr, 2].mean() if arr.any() else float("nan"); ln = s[~arr, 2].mean() if (~arr).any() else float("nan")
        print(f"    {nm} {lo}-{hi} m {int(m.sum())}: landed {s[:, 2].mean():.0%}; time p50 {np.nanmedian(s[:, 7]):.2f} s, need p50 "
              f"{np.nanmedian(need_v):.2f} m/s, peak p50/p90 {np.median(s[:, 8]):.2f}/{np.percentile(s[:, 8], 90):.2f} m/s, "
              f"left p50/p90 {np.median(s[:, 9]):.2f}/{np.percentile(s[:, 9], 90):.2f} m; arrived {arr.mean():.0%} -> landed {la:.0%}, "
              f"not -> {ln:.0%}; fell {s[:, 6].mean():.0%}; run {s[:, 10].mean():.0%}")
        if arr.sum() >= 20:  # the arrived ones: still moving at contact? landed / missed (touched or not) / fell
          sa = s[arr]; vc = sa[:, 11]
          for nm2, mm in (("landed", sa[:, 2] > 0.5), ("touched, out", (sa[:, 1] > 0.5) & (sa[:, 2] < 0.5)),
                          ("untouched", sa[:, 1] < 0.5), ("fell", sa[:, 6] > 0.5)):
            if mm.sum() >= 5:
              print(f"      arrived, {nm2} {int(mm.sum())}: pelvis speed at contact p50/p90 {np.nanmedian(vc[mm]):.2f}/"
                    f"{np.nanpercentile(vc[mm], 90):.2f} m/s, left p50 {np.median(sa[mm, 9]):.2f} m, peak p50 {np.median(sa[mm, 8]):.2f} m/s")
        if (~arr).sum() >= 20:  # the not-arrived ones: how short (left / distance), how fast, when they set off
          sn = s[~arr]; fr = sn[:, 9] / np.clip(sn[:, 5], 0.1, None); go = sn[:, 12]
          for nm2, mm in (("short < 25%", (fr < 0.25) & (sn[:, 6] < 0.5)), ("short 25-60%", (fr >= 0.25) & (fr < 0.6) & (sn[:, 6] < 0.5)),
                          ("short > 60%", (fr >= 0.6) & (sn[:, 6] < 0.5)), ("fell", sn[:, 6] > 0.5)):
            if mm.sum() >= 5:
              print(f"      not arrived, {nm2} {int(mm.sum())} ({mm.mean():.0%}): landed {sn[mm, 2].mean():.0%}, peak p50 {np.median(sn[mm, 8]):.2f} m/s, "
                    f"set off (>0.8 m/s) p50 {np.nanmedian(go[mm]):.2f} s after the ball came in (never {np.isnan(go[mm]).mean():.0%}), "
                    f"time p50 {np.nanmedian(sn[mm, 7]):.2f} s")
          ga = s[arr, 12]
          if arr.sum() >= 20:
            print(f"      arrived: set off p50 {np.nanmedian(ga):.2f} s after the ball came in, peak p50 {np.median(s[arr, 8]):.2f} m/s")
        if miss_on and arr.sum() >= 20:  # the arrived ones: how near the racket got, and which way it was off
          sa = s[arr]
          for nm2, mm in (("landed", sa[:, 2] > 0.5), ("touched, out", (sa[:, 1] > 0.5) & (sa[:, 2] < 0.5)),
                          ("untouched", (sa[:, 1] < 0.5) & (sa[:, 6] < 0.5))):
            if mm.sum() >= 5:
              q_ = sa[mm]
              print(f"      arrived, {nm2} {int(mm.sum())}: racket-ball closest p50/p90 {np.nanmedian(q_[:, 13]):.2f}/{np.nanpercentile(q_[:, 13], 90):.2f} m"
                    f" (< 0.15 m {np.nanmean(q_[:, 13] < 0.15):.0%}); ball - racket x/y/z p50 {np.nanmedian(q_[:, 14]):+.2f}/{np.nanmedian(q_[:, 15]):+.2f}/"
                    f"{np.nanmedian(q_[:, 16]):+.2f} m, |x|/|y|/|z| p50 {np.nanmedian(np.abs(q_[:, 14])):.2f}/{np.nanmedian(np.abs(q_[:, 15])):.2f}/"
                    f"{np.nanmedian(np.abs(q_[:, 16])):.2f}; phase p50 {np.nanmedian(q_[:, 17]):+.2f} s; ball z p25/50/75 "
                    f"{np.nanpercentile(q_[:, 18], 25):.2f}/{np.nanmedian(q_[:, 18]):.2f}/{np.nanpercentile(q_[:, 18], 75):.2f} m, pelvis z p50 {np.nanmedian(q_[:, 19]):.2f} m")
              print(f"        twist (torso - pelvis yaw) at closest p25/50/75 {np.nanpercentile(q_[:, 20], 25):+.0f}/{np.nanmedian(q_[:, 20]):+.0f}/"
                    f"{np.nanpercentile(q_[:, 20], 75):+.0f} deg, peak |twist| p50 {np.nanmedian(q_[:, 22]):.0f} deg; back lean at closest p50 "
                    f"{np.nanmedian(q_[:, 21]):+.0f} deg")


if __name__ == "__main__":
  main()
