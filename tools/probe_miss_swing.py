"""On the balls not touched, did the robot try to swing? (same environment as probe_dual_stroke.py)

Per ball, from its start to its end: the racket's closest approach to the ball (miss distance), the racket
speed's peak within +-0.25 s of that moment (swing), and how far the pelvis had to move (start to the clip's
stance at contact) and still had to go at the closest approach. Split by stroke, touched / not touched, and for
the misses by the miss distance. A swing is a racket peak above SWING m/s (the touched balls' racket peaks
are reported for scale).

    cd adapt && env <probe_student.sh's environment> uv run python ../tools/probe_miss_swing.py \\
      <first model.pt> <second model.pt> [steps] [mode: dual|student]
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_dual_stroke import Actor, range_switch  # noqa: E402

WIN = 0.25   # s around the closest approach for the racket's peak speed
SWING = float(os.environ.get("PROBE_SWING_MS", "6.0"))


def main():
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.rally.mdp import RallyState, ball_state, racket_pos
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
  T = "Mjlab-Rally-Flat-Unitree-G1"; dev = "cuda:0"
  mode = sys.argv[4] if len(sys.argv) > 4 else "dual"
  cfg = load_env_cfg(T, play=False); ag = load_rl_cfg(T); cfg.scene.num_envs = 512
  cfg.observations["actor"].enable_corruption = False
  env = ManagerBasedRlEnv(cfg=cfg, device=dev); w = RslRlVecEnvWrapper(env, clip_actions=ag.clip_actions)
  fh, bh = Actor(sys.argv[1], dev), Actor(sys.argv[2], dev)
  if os.environ.get("PROBE_STEP"):
    env.common_step_counter = int(float(os.environ["PROBE_STEP"]))
  cmd = env.command_manager.get_term("rally"); set_range = range_switch(env, dev)
  if os.environ.get("PROBE_CHOOSER"):  # the stroke chooser, as probe_dual_stroke.py (the rally score's setting)
    from stroke_chooser import install
    install(env, os.environ["PROBE_CHOOSER"], float(os.environ.get("PROBE_CHOOSER_Y", "1.0")))
  robot = env.scene["robot"]; ip = list(robot.body_names).index("pelvis")
  dt = env.step_dt; n = env.num_envs; H = int(round(12.0 / dt)); nw = int(round(WIN / dt))
  ar = torch.arange(n, device=dev)

  def pelvis():
    return robot.data.body_link_pos_w[:, ip, :2] - env.scene.env_origins[:, :2]

  def stance_d():
    d_ = (cmd._swing_stance - pelvis()).norm(dim=-1)
    return torch.where(cmd._swing_stance_on, d_, torch.full_like(d_, float("nan")))

  hist_d = torch.full((H, n), float("inf"), device=dev)   # racket-ball distance
  hist_v = torch.zeros(H, n, device=dev)                   # racket speed
  hist_s = torch.zeros(H, n, device=dev)                   # pelvis distance to the stance
  hist_p = torch.zeros(H, n, device=dev)                   # pelvis horizontal speed
  hist_a = torch.full((H, n), float("nan"), device=dev)    # pelvis heading against its velocity (deg), NaN under 1 m/s
  hist_o = torch.zeros(H, n, 3, device=dev)                # racket minus ball (world x toward the net, y left, z up)
  t_in = torch.zeros(n, dtype=torch.long, device=dev)
  prev_st = torch.full((n,), -1.0, device=dev)   # previous ball's stroke (1 backhand, 0 forehand, -1 first ball)
  cy = torch.full((n,), float('nan'), device=dev)   # the ball's contact, m left of the robot (swing row column 2)
  last_st = cmd.stroke_backhand.clone().float()
  need = stance_d(); last_r = racket_pos(env).clone(); last_p = pelvis().clone()
  mv = torch.full((n, 2), float('nan'), device=dev)  # stance minus pelvis at the ball's start, in the pelvis heading frame (fwd, left)
  # (backhand, touched, landed, need, miss d, swing peak, stance left at the closest approach,
  #  pelvis speed over the 0.25 s before the closest approach, pelvis peak speed in the ball)
  rows = []
  # PROBE_CROSS_CLIPS=<base>: whole-scene qpos of far cross-body balls (FH moving left / BH moving right, >= 1.5 m,
  # needing 1.2-2.0 m/s) from the ball's start, CLIP_S long; <base>_missed and <base>_touched for render_fall_clips.py
  cross_arg = os.environ.get("PROBE_CROSS_CLIPS"); CLIP_S = 2.6
  cross = {"missed": [], "touched": []}; n_cross = {"missed": 10, "touched": 6}
  if cross_arg:
    KQ = int(round(3.2 / dt)); NC = int(round(CLIP_S / dt))
    qring = torch.zeros(KQ, n, env.sim.data.qpos.shape[1], device=dev); gstep = [0]
  orig = RallyState.reset

  def reset(self, env_ids):
    ids = torch.as_tensor(env_ids, device=dev) if env_ids is not None else ar
    for e in ids.tolist():
      L = int(min(int(t_in[e]) + 1, H))
      if L < 5:
        continue
      idx = (torch.arange(L, device=dev) + (int(t_in[e]) - L + 1)) % H
      d = hist_d[idx, e]; o = hist_o[idx, e]; v = hist_v[idx, e]; s = hist_s[idx, e]; pv = hist_p[idx, e]; ang = hist_a[idx, e]
      k = int(torch.argmin(d))
      lo, hi = max(0, k - nw), min(L, k + nw + 1)
      rows.append((float(cmd.stroke_backhand[e] > 0.5), float(self.hits[e] > 0), float(self.landed[e]),
                   float(need[e]), float(d[k]), float(v[lo:hi].max()), float(s[k]),
                   float(pv[max(0, k - nw):k + 1].mean()), float(pv.max()),
                   float((ang[:k + 1] < 45).sum()), float(((ang[:k + 1] >= 45) & (ang[:k + 1] <= 135)).sum()),
                   float((ang[:k + 1] > 135).sum()), float(prev_st[e]), k * dt,
                   float(((pv[:k + 1] > 0.5).nonzero()[:1].sum() * dt) if bool((pv[:k + 1] > 0.5).any()) else float('nan')),
                   float(cy[e]), float(o[k, 0]), float(o[k, 1]), float(o[k, 2]), float(mv[e, 0]), float(mv[e, 1])))
      if cross_arg:
        r_ = rows[-1]; ang_ = np.degrees(np.arctan2(r_[20], r_[19])); sp_ = r_[3] / max(r_[13], 0.3)
        is_cross = (45 <= ang_ < 135) if r_[0] < 0.5 else (-135 <= ang_ < -45)
        kind = "touched" if r_[1] > 0.5 else "missed"
        if is_cross and r_[3] >= 1.5 and 1.2 <= sp_ < 2.0 and len(cross[kind]) < n_cross[kind] and int(t_in[e]) < KQ:
          s0 = gstep[0] - int(t_in[e]) - 1
          fr = [(s0 + j) % KQ for j in range(min(NC, int(t_in[e]) + 1))]
          q_ = qring[fr][:, e].cpu().numpy()
          q_ = np.concatenate([q_, np.repeat(q_[-1:], NC - len(q_), 0)]) if len(q_) < NC else q_
          cross[kind].append((q_, env.scene.env_origins[e].cpu().numpy(), (0, int(r_[0] > 0.5), int(r_[1] > 0.5))))
    return orig(self, env_ids)
  RallyState.reset = reset

  obs = w.get_observations()
  last_balls = cmd._balls_done.clone()
  steps = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
  for _ in range(steps):
    if mode == "student":
      act = fh(torch.cat([obs["goal_obs"], obs["actor"]], -1))
    else:
      use_bh = (cmd.stroke_backhand > 0.5).unsqueeze(-1)
      fa = obs["actor"] if fh.n_in == obs["goal_obs"].shape[1] + obs["actor"].shape[1] else obs["actor"][:, :-1]  # FH reads the stroke flag
      act = torch.where(use_bh, bh(obs["actor"]), fh(torch.cat([obs["goal_obs"], fa], -1)))
    set_range(cmd.stroke_backhand > 0.5)
    if cross_arg:
      qring[gstep[0] % KQ] = env.sim.data.qpos; gstep[0] += 1
    obs, _, dones, _ = w.step(act)
    nb = (cmd._balls_done != last_balls) | dones.bool()
    prev_st = torch.where(dones.bool(), torch.full_like(prev_st, -1.0), torch.where(nb, last_st, prev_st))
    t_in = torch.where(nb, torch.zeros_like(t_in), t_in + 1)
    need = torch.where(nb, stance_d(), need)
    q0 = robot.data.body_link_quat_w[:, ip]
    h0 = torch.atan2(2 * (q0[:, 0] * q0[:, 3] + q0[:, 1] * q0[:, 2]), 1 - 2 * (q0[:, 2] ** 2 + q0[:, 3] ** 2))
    dv = cmd._swing_stance - pelvis()
    mv0 = torch.stack([torch.cos(h0) * dv[:, 0] + torch.sin(h0) * dv[:, 1], -torch.sin(h0) * dv[:, 0] + torch.cos(h0) * dv[:, 1]], -1)
    mv0 = torch.where(cmd._swing_stance_on.unsqueeze(-1), mv0, torch.full_like(mv0, float('nan')))
    mv = torch.where(nb.unsqueeze(-1), mv0, mv)
    sr = getattr(env, '_swing_reset', None)
    if sr is not None and sr.shape[1] > 2:
      cy = torch.where(nb, sr[:, 2].float(), cy)
    rp = racket_pos(env); bp, _ = ball_state(env)
    v = torch.where(nb, torch.zeros(n, device=dev), (rp - last_r).norm(dim=-1) / dt)
    k = t_in % H
    pp = pelvis()
    hist_d[k, ar] = (rp - bp).norm(dim=-1); hist_o[k, ar] = rp - bp; hist_v[k, ar] = v; hist_s[k, ar] = stance_d()
    vel = (pp - last_p) / dt; spd = vel.norm(dim=-1)
    hist_p[k, ar] = torch.where(nb, torch.zeros(n, device=dev), spd)
    q = robot.data.body_link_quat_w[:, ip]  # w x y z
    hd = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    da = torch.rad2deg(torch.remainder(torch.atan2(vel[:, 1], vel[:, 0]) - hd + torch.pi, 2 * torch.pi) - torch.pi).abs()
    hist_a[k, ar] = torch.where(nb | (spd < 1.0), torch.full_like(da, float("nan")), da)
    last_r = rp.clone(); last_p = pp.clone(); last_balls = cmd._balls_done.clone()
    last_st = cmd.stroke_backhand.clone().float()

  a = np.array(rows)
  if cross_arg:
    import mujoco
    mujoco.mj_saveModel(env.sim.mj_model, cross_arg + ".mjb", None)
    for kind, cl in cross.items():
      if cl:
        np.savez_compressed(f"{cross_arg}_{kind}.npz", qpos=np.stack([c[0] for c in cl]), origin=np.stack([c[1] for c in cl]),
                            info=np.array([c[2] for c in cl]), dt=dt)
        print(f"cross clips {kind}: {len(cl)} -> {cross_arg}_{kind}.npz")
  if os.environ.get("PROBE_MISS_SAVE"):  # the per-ball rows, for re-binning without a rerun
    np.save(os.environ["PROBE_MISS_SAVE"], a)
  print(f"mode {mode}; balls {len(a)}; swing = racket peak > {SWING} m/s within {WIN} s of the closest approach")
  for nm, ms in (("forehand", a[:, 0] < 0.5), ("backhand", a[:, 0] > 0.5)):
    t = a[ms & (a[:, 1] > 0.5)]; m = a[ms & (a[:, 1] < 0.5)]
    print(f" {nm}: {int(ms.sum())} balls; touched {len(t)}: racket peak median {np.median(t[:, 5]):.1f} m/s, "
          f"swing {np.mean(t[:, 5] > SWING):.0%} | not touched {len(m)}: swing {np.mean(m[:, 5] > SWING):.0%}, "
          f"racket peak median {np.median(m[:, 5]):.1f} m/s")
    for lo, hi in ((0.0, 0.3), (0.3, 0.7), (0.7, 1.5), (1.5, 99.0)):
      x = m[(m[:, 4] >= lo) & (m[:, 4] < hi)]
      if len(x) < 5:
        continue
      print(f"   missed by {lo}-{hi} m ({len(x)}, {len(x) / len(m):.0%}): swing {np.mean(x[:, 5] > SWING):.0%}, "
            f"racket peak median {np.median(x[:, 5]):.1f} m/s, had to move {np.nanmedian(x[:, 3]):.2f} m, "
            f"still to go at the closest approach {np.nanmedian(x[:, 6]):.2f} m, pelvis speed there "
            f"{np.median(x[:, 7]):.2f} m/s (peak in the ball {np.median(x[:, 8]):.2f})")

  print(" far balls (had to move >= 1.5 m), missed: arrived (stance left < 0.5 m at the closest approach) or not; miss bins;"
        " racket minus ball at the closest approach (x toward the net, y left, z up; medians):")
  for nm, ms in (("forehand", a[:, 0] < 0.5), ("backhand", a[:, 0] > 0.5)):
    f = a[ms & (a[:, 3] >= 1.5)]; m = f[f[:, 1] < 0.5]
    if len(m) < 10:
      continue
    print(f"   {nm}: far {len(f)}, touched {np.mean(f[:, 1] > 0.5):.0%}, landed {np.mean(f[:, 2] > 0.5):.0%}, missed {len(m)}")
    for an, ma in (("arrived", m[:, 6] < 0.5), ("not arrived", ~(m[:, 6] < 0.5))):
      x = m[ma]
      if len(x) < 5:
        continue
      print(f"     {an} {len(x)} ({len(x) / len(m):.0%}): miss p50 {np.median(x[:, 4]):.2f} m, swing {np.mean(x[:, 5] > SWING):.0%}, "
            f"pelvis speed there {np.median(x[:, 7]):.2f} m/s, closest at {np.median(x[:, 13]):.2f} s, "
            f"offset x/y/z {np.median(x[:, 16]):+.2f}/{np.median(x[:, 17]):+.2f}/{np.median(x[:, 18]):+.2f} m")
      for lo, hi in ((0.0, 0.3), (0.3, 0.7), (0.7, 99.0)):
        y = x[(x[:, 4] >= lo) & (x[:, 4] < hi)]
        if len(y) < 5:
          continue
        print(f"       miss {lo}-{hi} m {len(y)}: swing {np.mean(y[:, 5] > SWING):.0%}, pelvis {np.median(y[:, 7]):.2f} m/s, "
              f"offset x/y/z {np.median(y[:, 16]):+.2f}/{np.median(y[:, 17]):+.2f}/{np.median(y[:, 18]):+.2f}, "
              f"|z| > |y| {np.mean(np.abs(y[:, 18]) > np.abs(y[:, 17])):.0%}")
    t = f[f[:, 1] > 0.5]
    print(f"     touched {len(t)}: pelvis speed at the closest approach {np.median(t[:, 7]):.2f} m/s, closest at {np.median(t[:, 13]):.2f} s")

  print(" by the direction the pelvis had to move (pelvis heading frame at the ball's start; angle 0 = forward, +90 = left)"
        " and distance: balls, touched, landed, missed not arrived, time to the closest approach p50:")
  for nm, ms in (("forehand", a[:, 0] < 0.5), ("backhand", a[:, 0] > 0.5)):
    ang = np.degrees(np.arctan2(a[:, 20], a[:, 19]))
    for an, alo, ahi in (("forward", -45, 45), ("left", 45, 135), ("back", 135, 225), ("right", -135, -45)):
      am = ((ang >= alo) & (ang < ahi)) | ((ang + 360 >= alo) & (ang + 360 < ahi))
      for lo, hi in ((0.0, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 99.0)):
        x = a[ms & am & (a[:, 3] >= lo) & (a[:, 3] < hi)]
        if len(x) < 20:
          continue
        print(f"   {nm} {an:7s} {lo}-{hi} m ({len(x)}): touched {np.mean(x[:, 1] > 0.5):.0%}, landed {np.mean(x[:, 2] > 0.5):.0%}, "
              f"missed not arrived {np.mean((x[:, 1] < 0.5) & ~(x[:, 6] < 0.5)):.0%}, closest at {np.median(x[:, 13]):.2f} s")

  print(" how the pelvis moved before the closest approach, frames over 1 m/s (heading against travel: forward < 45 deg,"
        " sideways 45-135, backward > 135), by how far it had to move:")
  for nm, ms in (("forehand", a[:, 0] < 0.5), ("backhand", a[:, 0] > 0.5)):
    for lo, hi in ((0.0, 1.0), (1.0, 2.0), (2.0, 99.0)):
      for tn, mt in (("touched", a[:, 1] > 0.5), ("missed", a[:, 1] < 0.5)):
        x = a[ms & mt & (a[:, 3] >= lo) & (a[:, 3] < hi)]
        if len(x) < 5:
          continue
        c = x[:, 9:12].sum(0); t_ = max(c.sum(), 1.0)
        print(f"   {nm} {lo}-{hi} m {tn} ({len(x)}): {c.sum() / len(x) * dt:.2f} s over 1 m/s per ball; "
              f"forward {c[0] / t_:.0%}, sideways {c[1] / t_:.0%}, backward {c[2] / t_:.0%}")

  print(" backhand balls by how far it had to move and the previous ball (first / after forehand / after backhand): landed,"
        " and on the missed ones: pelvis peak, share that never went over 0.5 m/s, first time over 0.5 m/s, time to the"
        " closest approach, still to go there:")
  b = a[a[:, 0] > 0.5]
  for lo, hi in ((0.0, 0.8), (0.8, 1.5), (1.5, 2.5), (2.5, 99.0)):
    for pn, pv_ in (("first", -1.0), ("after FH", 0.0), ("after BH", 1.0)):
      x = b[(b[:, 3] >= lo) & (b[:, 3] < hi) & (b[:, 12] == pv_)]
      m = x[x[:, 1] < 0.5]
      if len(x) < 5 or len(m) < 3:
        continue
      print(f"   {lo}-{hi} m {pn} ({len(x)}): landed {np.mean(x[:, 2] > 0.5):.0%}, missed {len(m)}: pelvis peak "
            f"{np.median(m[:, 8]):.2f} m/s, never over 0.5 m/s {np.mean(m[:, 8] < 0.5):.0%}, first over 0.5 m/s "
            f"{np.nanmedian(m[:, 14]):.2f} s, closest approach at {np.median(m[:, 13]):.2f} s, still to go "
            f"{np.nanmedian(m[:, 6]):.2f} m")

  print(" by the contact's side (m left of the robot, + the backhand side; run-around forehands are forehands on the"
        " backhand side): balls, touched, landed, had to move, and on the missed ones the miss distance and swing:")
  for nm, ms in (("forehand", a[:, 0] < 0.5), ("backhand", a[:, 0] > 0.5)):
    for lo, hi in ((-99.0, -0.3), (-0.3, 0.0), (0.0, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 99.0)):
      x = a[ms & (a[:, 15] >= lo) & (a[:, 15] < hi)]
      if len(x) < 10:
        continue
      m = x[x[:, 1] < 0.5]
      print(f"   {nm} {lo}-{hi} m ({len(x)}): touched {np.mean(x[:, 1] > 0.5):.0%}, landed {np.mean(x[:, 2] > 0.5):.0%}, "
            f"had to move {np.nanmedian(x[:, 3]):.2f} m; missed {len(m)}: miss {np.median(m[:, 4]) if len(m) else float('nan'):.2f} m, "
            f"swing {np.mean(m[:, 5] > SWING) if len(m) else float('nan'):.0%}")


if __name__ == "__main__":
  main()
