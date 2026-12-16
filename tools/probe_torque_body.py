"""Whole-body motor load by swing phase: how hard does each joint group work against its torque limit?
Per joint group (legs: both sides pooled; arms: right = racket arm and left kept apart), per phase:
  brake  torque against the joint's motion (tau * qd < 0: reverse torque that stops a swing): p99 of |tau|/limit on
         those steps (others count 0) and the mean absorbed power (W, group sum), next to the mean driving power
  lim%   share of steps at the limit (|tau| >= 95% of the force range); "on stop" = of those, the joint within
         0.03 rad of its range end (the target pushed past the range, not the motion itself)
  p99    p99 of |tau| / limit
  rms    root mean square of tau / limit (a heat proxy: copper loss goes with tau^2)
and per phase the summed mechanical power sum_j |tau_j * qd_j| (p50 / p95, W) and the load index
sum_j (tau_j / limit_j)^2 (mean). Phases use the rally swing clock (time since the planned contact, negative before):
  prep    -1.0 .. -0.3 s
  swing   -0.3 .. 0 s
  follow  0 .. +0.3 s
  after   +0.3 .. +1.0 s
  run     the rest with the pelvis over 1.2 m/s
  other   the rest
Frames within 5 steps of a reset are dropped. The sim's position actuator clamps the torque only (no torque-speed
curve), so a real motor would reach its limit sooner at high joint speed: qd p99 is printed per group for that.

    cd adapt && env $(cat <config>.env | tr "\\n" " ") ADAPT_RALLY_SGS=0 PROBE_STEP=1e7 MUJOCO_GL=egl \\
      uv run python ../tools/probe_torque_body.py <model.pt> [steps] [out.npz]
"""
import os, sys
from dataclasses import asdict

import numpy as np
import torch

GROUPS = (("hip_pitch", ("hip_pitch",), None), ("hip_roll", ("hip_roll",), None), ("hip_yaw", ("hip_yaw",), None),
          ("knee", ("knee",), None), ("ankle_pitch", ("ankle_pitch",), None), ("ankle_roll", ("ankle_roll",), None),
          ("waist", ("waist",), None),
          ("R shoulder", ("shoulder",), "right"), ("R elbow", ("elbow",), "right"), ("R wrist", ("wrist",), "right"),
          ("L shoulder", ("shoulder",), "left"), ("L elbow", ("elbow",), "left"), ("L wrist", ("wrist",), "left"))
PHASES = ("prep", "swing", "follow", "after", "run", "other")


def main():
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  T = os.environ.get("PROBE_TASK", "Mjlab-Rally-Flat-Unitree-G1"); dev = "cuda:0"
  cfg = load_env_cfg(T, play=False); ag = load_rl_cfg(T)
  cfg.scene.num_envs = int(os.environ.get("PROBE_ENVS", "256")); cfg.observations["actor"].enable_corruption = False
  env = ManagerBasedRlEnv(cfg=cfg, device=dev); w = RslRlVecEnvWrapper(env, clip_actions=ag.clip_actions)
  r = load_runner_cls(T)(w, asdict(ag), log_dir=None, device=dev); r.load(sys.argv[1], map_location=dev)
  pol = r.get_inference_policy(device=dev)
  if os.environ.get("PROBE_STEP"):
    env.common_step_counter = int(float(os.environ["PROBE_STEP"]))
  robot = env.scene["robot"]; N = env.num_envs
  cmd = env.command_manager.get_term("rally")
  names = list(robot.actuator_names)
  ctrl = robot.indexing.ctrl_ids.cpu().numpy()
  lim = np.abs(env.sim.mj_model.actuator_forcerange[ctrl]).max(-1)
  gi = {g: [i for i, n in enumerate(names) if any(k in n for k in ks) and (side is None or n.startswith(side))]
        for g, ks, side in GROUPS}
  jn = list(robot.joint_names); jix_t = torch.tensor([jn.index(n) for n in names], device=dev)
  lim_t = torch.tensor(lim, device=dev, dtype=torch.float32).clamp(min=1e-3)
  # Torque at the limit while the joint sits on its stop is the target pushed past the range, not the motion itself.
  rng = np.stack([env.sim.mj_model.jnt_range[robot.indexing.joints[jn.index(n)].id] for n in names])
  lo_t = torch.tensor(rng[:, 0], device=dev, dtype=torch.float32); hi_t = torch.tensor(rng[:, 1], device=dev, dtype=torch.float32)
  R, QD, P, PH, OK, ST, PW = [], [], [], [], [], [], []
  since = np.zeros(N, int)
  obs = w.get_observations()
  for _ in range(int(sys.argv[2]) if len(sys.argv) > 2 else 1500):
    with torch.no_grad():
      obs, _, dones, _ = w.step(pol(obs))
    d = dones.bool().cpu().numpy(); since = np.where(d, 0, since + 1)
    tau = robot.data.actuator_force; qd = robot.data.joint_vel[:, jix_t]; q = robot.data.joint_pos[:, jix_t]
    ST.append(((q < lo_t + 0.03) | (q > hi_t - 0.03)).cpu().numpy())
    sp = robot.data.root_link_lin_vel_w[:, :2].norm(dim=-1)
    ph_s = cmd.swing_phase
    ph = torch.full_like(sp, 5, dtype=torch.long)
    ph[sp > 1.2] = 4
    for k, (a, b) in enumerate(((-1.0, -0.3), (-0.3, 0.0), (0.0, 0.3), (0.3, 1.0))):
      ph[(ph_s > a) & (ph_s <= b)] = k
    R.append((tau / lim_t).cpu().numpy().astype(np.float32)); QD.append(qd.abs().cpu().numpy().astype(np.float32))
    PW.append((tau * qd).cpu().numpy().astype(np.float32)); P.append((tau * qd).abs().sum(-1).cpu().numpy()); PH.append(ph.cpu().numpy()); OK.append(since > 5)
  PW = np.stack(PW); ST = np.stack(ST); R = np.stack(R); QD = np.stack(QD); P = np.stack(P); PH = np.stack(PH); OK = np.stack(OK)
  A = np.abs(R)
  print(f"policy {sys.argv[1].split('/')[-2][-40:]}/{sys.argv[1].split('/')[-1]}")
  print("limits (Nm): " + ", ".join(f"{g} {lim[ix[0]]:.1f}" for g, ix in gi.items() if ix))
  m_all = OK
  print(f"  all ({m_all.sum()} steps): power p50/p95 {np.percentile(P[m_all], 50):.0f}/{np.percentile(P[m_all], 95):.0f} W,"
        f" load index {np.mean((R[m_all] ** 2).sum(-1)):.2f}")
  out = {}
  for p, pn in enumerate(PHASES):
    m = OK & (PH == p)
    if m.sum() < 50:
      continue
    print(f"  {pn:6s} ({m.sum() / OK.sum():4.0%} of steps): power p50/p95 {np.percentile(P[m], 50):.0f}/"
          f"{np.percentile(P[m], 95):.0f} W, load index {np.mean((R[m] ** 2).sum(-1)):.2f}")
    for g, ix in gi.items():
      if not ix:
        continue
      x = A[m][:, ix].ravel(); q = QD[m][:, ix].ravel(); st = ST[m][:, ix].ravel(); a = x >= 0.95
      rms = np.sqrt(np.mean(x ** 2))
      pw = PW[m][:, ix]; neg = pw < 0
      # Braking: the torque opposes the joint's motion (tau * qd < 0, the motor absorbs energy - reverse torque to
      # stop the swing). brk p99 = p99 of |tau|/limit counting only braking steps (others 0); W = group sum per step.
      xb = np.where(neg, A[m][:, ix], 0.0).ravel()
      print(f"      {g:11s} lim% {a.mean():6.1%} (on stop {st[a].mean() if a.any() else 0:4.0%})  p99 {np.percentile(x, 99):.2f}  rms {rms:.2f}"
            f"  qd p99 {np.percentile(q, 99):5.1f} rad/s  brake: p99 {np.percentile(xb, 99):.2f}, {np.mean(np.where(neg, -pw, 0).sum(-1)):5.1f} W"
            f" (drive {np.mean(np.where(neg, 0, pw).sum(-1)):5.1f} W)")
      out[f"{pn}/{g}"] = np.array([np.mean(x >= 0.95), np.percentile(x, 99), rms, np.percentile(q, 99)])
  if len(sys.argv) > 3:
    np.savez(sys.argv[3], keys=np.array(list(out)), vals=np.stack(list(out.values())),
             power=P[OK], load=(R[OK] ** 2).sum(-1))


if __name__ == "__main__":
  main()
