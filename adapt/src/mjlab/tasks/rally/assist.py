"""A helping hand on the pelvis, taken away over training (as Yu, Turk & Liu 2018's virtual assistance).

    ADAPT_RALLY_ASSIST_BRAKE = "k,window_s,radius_m,hold_steps,fade_steps[,fh|bh]"

Brake: in the last window_s before contact of a ball not yet touched, with the pelvis within radius_m of the
stance (cmd.target_stance), a horizontal force on the pelvis: mass * (k^2 / 4 * (stance - pelvis) - k * v_xy), a
critically damped spring to the stance (k in 1/s: k = 3 takes 3 m/s^2 off a 1 m/s run). The far forehands reached but missed were still moving ~1 m/s at contact, the landed ones 0.45 m/s
(LATENT tools/probe_dual_stroke.py PROBE_REACH); the human clips stop from 2.5 m/s within 0.5 s. The help shows the
policy points where it stopped in time. Full for hold_steps env steps from the first step it runs (a resumed run's
counter does not matter), then linearly to 0 over fade_steps; 0 after. fh / bh: that stroke's balls only.

    ADAPT_RALLY_ASSIST_SPOT = "alpha,cp_on,cp_full,z_on,z_full,hold_steps,fade_steps"

Spot: a spotter's lift - gravity eased by up to alpha for a body about to go over, and only then. About to go over:
the capture point (CoM + v_CoM / sqrt(g / z_CoM)) more than cp_on m outside the segment between the feet (full at
cp_full), or the pelvis below z_on m (full at z_full) - whichever is more. Then an upward force on the pelvis of
w * alpha * mass * g. Tilt does not tell it: the best pair's pelvis leans past 29 deg on 19% of the steps it does not
fall on (and a lift there cost the untrained backhands 7 points at 1.5-2.5 m), while 0.45/0.8 m and 0.70/0.62 m fire
on 1.1% of those steps and on 87% of the falls 0.2 s before (falls_detail_runphase, 357 falls). The policy seldom
lives through the states just short of a fall, so it does not learn to save them. Same fade as the brake.
Both assists may be set; the forces add (one write per step).
"""
from __future__ import annotations

import os

import torch

SPEC = os.environ.get("ADAPT_RALLY_ASSIST_BRAKE", "")
SPOT = os.environ.get("ADAPT_RALLY_ASSIST_SPOT", "")


def _faded(v0, hold, fade, t):
  return v0 if t < hold else v0 * max(0.0, 1.0 - (t - hold) / max(fade, 1.0))


def brake_assist(env, env_ids) -> None:
  robot = env.scene["robot"]
  st = getattr(env, "_assist_state", None)
  if st is None:
    bn = list(robot.body_names); ip = bn.index("pelvis")
    ids = robot.indexing.body_ids.cpu().numpy()
    mass = float(env.sim.mj_model.body_mass[ids].sum())
    st = env._assist_state = (ip, mass, int(env.common_step_counter))
  ip, mass, s0 = st
  t = float(env.common_step_counter - s0)
  f = torch.zeros(env.num_envs, 1, 3, device=env.device)
  if SPOT:
    a0, c_on, c_full, z_on, z_full, hold_s, fade_s = (float(x) for x in SPOT.split(",")[:7])
    al = _faded(a0, hold_s, fade_s, t); env._assist_spot = al
    if al > 0:
      sp = getattr(env, "_spot_state", None)
      if sp is None:
        bn = list(robot.body_names); feet = []
        for side in ("left", "right"):
          c = [i for i, nm in enumerate(bn) if nm.startswith(side) and any(k in nm for k in ("ankle_roll", "foot", "toe"))]
          feet.append(min(c, key=lambda i: float(robot.data.body_link_pos_w[0, i, 2])))
        sp = env._spot_state = [feet, robot.data.indexing.root_body_id, robot.data.data.subtree_com[:, robot.data.indexing.root_body_id].clone()]
      feet, rid, prev = sp
      com = robot.data.data.subtree_com[:, rid].clone()
      vc = (com - prev) / env.step_dt; sp[2] = com
      vc = torch.where(vc.norm(dim=-1, keepdim=True) > 6.0, torch.zeros_like(vc), vc)  # a reset's jump
      cp = com[:, :2] + vc[:, :2] / torch.sqrt(9.81 / com[:, 2].clamp(min=0.1)).unsqueeze(-1)
      fa = robot.data.body_link_pos_w[:, feet[0], :2]; fb = robot.data.body_link_pos_w[:, feet[1], :2]
      ab = fb - fa; u = (((cp - fa) * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-6)).clamp(0, 1)
      cp_out = (cp - (fa + u.unsqueeze(-1) * ab)).norm(dim=-1)
      pz = robot.data.body_link_pos_w[:, ip, 2] - env.scene.env_origins[:, 2]
      w = torch.maximum(((cp_out - c_on) / max(c_full - c_on, 1e-3)).clamp(0.0, 1.0),
                        ((z_on - pz) / max(z_on - z_full, 1e-3)).clamp(0.0, 1.0))
      f[:, 0, 2] = al * mass * 9.81 * w
      env._assist_spot_on = w > 0
  if not SPEC:
    robot.write_external_wrench_to_sim(f, torch.zeros_like(f), body_ids=[ip])
    return
  p = SPEC.split(",")
  k0, win, rad, hold, fade = (float(x) for x in p[:5])
  only = p[5] if len(p) > 5 else ""
  scale = _faded(k0, hold, fade, t)
  env._assist_k = scale
  if scale > 0:
    cmd = env.command_manager.get_term("rally")
    tc = cmd.time_to_contact
    on = (tc < cmd.cfg.max_time_to_contact - 1e-3) & (tc > 0) & (tc < win)
    rs = getattr(env, "_rally_state", None)
    if rs is not None:
      on = on & (rs.hits == 0)
    if only and hasattr(cmd, "stroke_backhand"):
      bh = cmd.stroke_backhand > 0.5
      on = on & (bh if only == "bh" else ~bh)
    pel = robot.data.body_link_pos_w[:, ip, :2] - env.scene.env_origins[:, :2]
    on = on & ((cmd.target_stance[:, :2] - pel).norm(dim=-1) < rad)
    v = robot.data.body_link_lin_vel_w[:, ip, :2]
    # critically damped toward the stance: a brake that also carries the last bit in, not one that stops it short
    # (a plain -k v brake left the untrained forehand 0.44 m short instead of 0.30 and landed 51% vs 72% at 1.5-2.5 m)
    acc = 0.25 * scale * scale * (cmd.target_stance[:, :2] - pel) - scale * v
    f[:, 0, :2] = torch.where(on.unsqueeze(-1), mass * acc, torch.zeros_like(v))
    env._assist_on = on
  robot.write_external_wrench_to_sim(f, torch.zeros_like(f), body_ids=[ip])
