"""How the body brakes on a far ball: per time-to-contact bin, the pelvis speed, the deceleration along
the travel, and the lean of the pelvis and torso (deg, + = tilted into the travel direction, - = leaning
back against it; also against the pelvis heading), split by approaches that reach the contact and those
that fall first. Only approaches whose pelvis peaks over 1.2 m/s count (a real run).

    cd adapt && env $(cat <config> | tr "\\n" " ") ADAPT_RALLY_SGS=0 ADAPT_RALLY_FEED_LONG_OK=1 \\
      ADAPT_RALLY_TURN_SPAWN_FAR=1.0,2.0,4.5,2.4 MUJOCO_GL=egl uv run python probe_brake.py <model.pt> [envs] [steps]
"""
import os, sys
from dataclasses import asdict
import numpy as np, torch

BINS = ((1.4, 1.2), (1.2, 1.0), (1.0, 0.8), (0.8, 0.6), (0.6, 0.4), (0.4, 0.2), (0.2, 0.0))


def tilt(q, u):
  """Body z axis (wxyz quats, (..., 4)) tilt toward the horizontal unit vector u (..., 2), deg."""
  w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
  zx = 2 * (x * z + w * y); zy = 2 * (y * z - w * x); zz = 1 - 2 * (x * x + y * y)
  return np.degrees(np.arctan2(zx * u[..., 0] + zy * u[..., 1], zz))


def heading(q):
  w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
  hx = 1 - 2 * (y * y + z * z); hy = 2 * (x * y + w * z); n = np.sqrt(hx * hx + hy * hy) + 1e-9
  return np.stack([hx / n, hy / n], -1)


def main():
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  T = "Mjlab-Rally-Flat-Unitree-G1"
  cfg = load_env_cfg(T, play=False); ag = load_rl_cfg(T)
  cfg.scene.num_envs = int(sys.argv[2]) if len(sys.argv) > 2 else 512; cfg.observations["actor"].enable_corruption = False
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0"); w = RslRlVecEnvWrapper(env, clip_actions=ag.clip_actions)
  r = load_runner_cls(T)(w, asdict(ag), log_dir=None, device="cuda:0"); r.load(sys.argv[1], map_location="cuda:0"); pol = r.get_inference_policy(device="cuda:0")
  env.common_step_counter = int(float(os.environ.get("PROBE_STEP", "1e7")))
  robot = env.scene["robot"]; names = list(robot.body_names); ip = names.index("pelvis"); it = names.index("torso_link")
  cmd = env.command_manager.get_term("rally")
  TT, V, QP, QT, D, Z = [], [], [], [], [], []
  obs = w.get_observations()
  for _ in range(int(sys.argv[3]) if len(sys.argv) > 3 else 900):
    with torch.no_grad():
      obs, _, dones, _ = w.step(pol(obs))
    TT.append(cmd.time_to_contact.cpu().numpy().copy()); V.append(robot.data.root_link_lin_vel_w[:, :2].cpu().numpy().copy())
    QP.append(robot.data.body_link_quat_w[:, ip].cpu().numpy().copy()); QT.append(robot.data.body_link_quat_w[:, it].cpu().numpy().copy())
    D.append(dones.cpu().numpy().astype(bool)); Z.append(robot.data.body_link_pos_w[:, ip, 2].cpu().numpy().copy())
  TT, V, QP, QT, D, Z = map(np.stack, (TT, V, QP, QT, D, Z)); dt = env.step_dt
  sp = np.linalg.norm(V, axis=-1)
  # Travel direction: the velocity smoothed over 0.2 s (held when slow).
  k = max(1, int(round(0.1 / dt))); Vs = np.copy(V)
  for s in range(1, k + 1):
    Vs[s:] += V[:-s]; Vs[:-s] += V[s:]
  u = Vs / (np.linalg.norm(Vs, axis=-1, keepdims=True) + 1e-6)
  acc = (np.gradient(V, dt, axis=0) * u).sum(-1)
  lp, lt = tilt(QP, u), tilt(QT, u)
  hp, ht = tilt(QP, heading(QP)), tilt(QT, heading(QP))
  print(f"pelvis height p50 {np.median(Z):.2f} m")
  segs = {"contact": [], "fell": []}
  for e in range(TT.shape[1]):
    start = None
    for s in range(1, TT.shape[0]):
      if start is None and TT[s, e] > 1.4 and TT[s, e] < 3.0 and not D[s, e]:
        start = s
      if start is None or s == start:
        continue
      if D[s, e]:
        # A fall: the pelvis was low or the torso tipped over 45 deg on the step before the reset.
        if TT[s - 1, e] > 0.02 and (Z[s - 1, e] < 0.55 or abs(lt[s - 1, e]) > 45 or abs(ht[s - 1, e]) > 45):
          segs["fell"].append((e, start, s))
        start = None; continue
      if TT[s, e] < 0.02 or TT[s, e] > TT[s - 1, e] + 0.1:
        segs["contact"].append((e, start, s)); start = None
  print(f"policy {sys.argv[1].split('/')[-2][-30:]}/{sys.argv[1].split('/')[-1]}")
  for tag, ss in segs.items():
    ss = [x for x in ss if sp[x[1]:x[2], x[0]].max() > 1.2]
    if len(ss) < 5:
      print(f"  {tag}: {len(ss)} runs"); continue
    print(f"  {tag}: {len(ss)} runs (peak speed p50 {np.median([sp[a:b, e].max() for e, a, b in ss]):.2f} m/s)")
    for hi, lo in BINS:
      rows = [(e, s) for e, a, b in ss for s in range(a, b) if lo <= TT[s, e] < hi]
      if len(rows) < 20:
        continue
      E = np.array(rows).T; m = lambda X: np.median(X[E[1], E[0]])
      print(f"   ttc {hi:.1f}-{lo:.1f}: speed {m(sp):4.2f} m/s, accel {m(acc):+5.1f} m/s2 | lean into travel: pelvis {m(lp):+5.1f} torso {m(lt):+5.1f}"
            f" | lean fwd of heading: pelvis {m(hp):+5.1f} torso {m(ht):+5.1f}")
    if os.environ.get("PROBE_BRAKE_DIST"):
      # Per run: the largest torso lean into the travel while moving (pelvis > 0.5 m/s), leaving out the last 0.3 s
      # (the fall itself, or the swing); the angle between the travel and the pelvis heading; the lean at fixed
      # times before the end.
      n3 = int(round(0.3 / dt)); mx, ang = [], []
      for e, a, b in ss:
        r = [s for s in range(a, max(a, b - n3)) if sp[s, e] > 0.5]
        if r:
          mx.append(lt[r, e].max())
          h_ = heading(QP[r, e]); u_ = u[r, e]
          ang.append(np.degrees(np.median(np.abs(np.arctan2(h_[:, 0] * u_[:, 1] - h_[:, 1] * u_[:, 0], (h_ * u_).sum(-1))))))
      mx, ang = np.array(mx), np.array(ang)
      print(f"   max torso lean into travel (moving, before the last 0.3 s): p25/p50/p75/p90 "
            f"{' / '.join(f'{np.percentile(mx, q):+.0f}' for q in (25, 50, 75, 90))} deg; over 10/15/20/25 deg "
            f"{' / '.join(f'{(mx > t).mean() * 100:.0f}%' for t in (10, 15, 20, 25))}")
      print(f"   travel vs heading (median per run): p25/p50/p75 {' / '.join(f'{np.percentile(ang, q):.0f}' for q in (25, 50, 75))} deg;"
            f" over 60 deg {(ang > 60).mean() * 100:.0f}%, over 120 deg {(ang > 120).mean() * 100:.0f}%")
      for tb in (1.0, 0.6, 0.3):
        k = int(round(tb / dt)); v_ = [lt[b - k, e] for e, a, b in ss if b - k >= a]
        if len(v_) >= 5:
          print(f"   torso lean into travel {tb:.1f} s before the end: p50 {np.median(v_):+.0f}, p75 {np.percentile(v_, 75):+.0f} ({len(v_)})")
    # The fallers' last 0.3 s.
    if tag == "fell":
      n = int(round(0.3 / dt)); rows = [(e, s) for e, a, b in ss for s in range(max(a, b - n), b)]
      E = np.array(rows).T; m = lambda X: np.median(X[E[1], E[0]])
      print(f"   last 0.3 s before the fall: speed {m(sp):4.2f}, accel {m(acc):+5.1f} | lean into travel: pelvis {m(lp):+5.1f} torso {m(lt):+5.1f}"
            f" | fwd of heading: pelvis {m(hp):+5.1f} torso {m(ht):+5.1f}")


if __name__ == "__main__":
  main()
