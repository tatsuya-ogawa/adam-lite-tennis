"""Is the backhand arm held by the joint ranges, and where does the racket speed come from?

For each backhand contact (the first touch of a point) over the last 0.3 s before it:
  - per right-arm / waist joint: how often its target sits on the range bound the action clamps to
    (core where the core range is on), which side, and the joint's value at the contact;
  - at the contact, the racket point's velocity toward the net (+x) split by joint group with the
    site Jacobian (J_dof * qvel_dof): base (free joint: the pelvis moving and turning), legs,
    waist, right shoulder, right elbow, right wrist, left arm.
The players' backhand windows (--windows) give the same joints at their contact, and how often
they sit outside the robot's ranges.

    cd adapt && env $(cat <config>.env | tr '\\n' ' ') ADAPT_RALLY_SGS=0 PROBE_STEP=1e7 MUJOCO_GL=egl \\
      uv run python ../tools/probe_bh_arm_limits.py <model.pt> [--windows <dir>]
PROBE_SIDE=fh takes the forehand contacts instead (racket speed split; the joint table then reads the forehand).
"""
from _paths import DATA
import argparse, glob, json, os
from dataclasses import asdict

import mujoco
import numpy as np
import torch

JOINTS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
          "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
          "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"]
WIN = 15  # control steps before the contact (0.3 s at 50 Hz)


def group(name):
  if name.startswith("waist"): return "waist"
  if name.startswith("right_shoulder"): return "R shoulder"
  if name.startswith("right_elbow"): return "R elbow"
  if name.startswith("right_wrist"): return "R wrist"
  if name.startswith("left_") and any(s in name for s in ("shoulder", "elbow", "wrist")): return "L arm"
  return "legs"


def players(dirn, rng, core):
  vals = []
  for p in sorted(glob.glob(dirn + "/*.npz")):
    d = np.load(p, allow_pickle=True); jn = [str(x) for x in d["joint_names"]]; k = int(d["peak_index"])
    vals.append([d["joint_pos"][k, jn.index(j)] if j in jn else np.nan for j in JOINTS])
  V = np.array(vals)
  print(f"players' backhand contacts: {len(V)} windows")
  print(f"  {'joint':28s} {'p10':>6s} {'med':>6s} {'p90':>6s} | range lo..hi   | core lo..hi    | outside range / core")
  for i, j in enumerate(JOINTS):
    v = V[:, i]
    if np.isnan(v).all(): continue
    lo, hi = rng.get(j, (-np.inf, np.inf)); clo, chi = core.get(j, (lo, hi))
    print(f"  {j:28s} {np.nanpercentile(v,10):+6.2f} {np.nanmedian(v):+6.2f} {np.nanpercentile(v,90):+6.2f} | {lo:+5.2f}..{hi:+5.2f} | {clo:+5.2f}..{chi:+5.2f} |"
          f" {np.mean((v < lo) | (v > hi)):4.0%} / {np.mean((v < clo) | (v > chi)):4.0%}")


def main():
  ap = argparse.ArgumentParser(); ap.add_argument("model")
  ap.add_argument("--windows", default=str(DATA / "amp_swings_bh_adam_v1"))
  ap.add_argument("--steps", type=int, default=600); a = ap.parse_args()
  rng = json.load(open(os.environ["ADAPT_RALLY_JOINT_RANGE"]))["limits"]
  core = json.load(open(os.environ["ADAPT_RALLY_JOINT_RANGE_CORE"]))["limits"] if os.environ.get("ADAPT_RALLY_JOINT_RANGE_CORE") else {}
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.rally.mdp import RallyState
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  T = "Mjlab-Rally-Flat-Unitree-G1"; dev = "cuda:0"
  cfg = load_env_cfg(T, play=False); ag = load_rl_cfg(T); cfg.scene.num_envs = 512; cfg.observations["actor"].enable_corruption = False
  env = ManagerBasedRlEnv(cfg=cfg, device=dev); w = RslRlVecEnvWrapper(env, clip_actions=ag.clip_actions)
  r = load_runner_cls(T)(w, asdict(ag), log_dir=None, device=dev); r.load(a.model, map_location=dev); pol = r.get_inference_policy(device=dev)
  if os.environ.get("PROBE_STEP"):
    env.common_step_counter = int(float(os.environ["PROBE_STEP"]))
  term = env.action_manager.get_term("latent"); cmd = env.command_manager.get_term("rally")
  names = list(term._target_names); cols = [names.index(j) for j in JOINTS if j in names]; jn = [names[c] for c in cols]

  m = env.sim.mj_model; md = mujoco.MjData(m)
  site = [i for i in range(m.nsite) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, i).endswith("racket_point")][0]
  dof_group = []
  for dof in range(m.nv):
    jid = m.dof_jntid[dof]; nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
    nm = nm.split("/")[-1]
    if m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
      dof_group.append("pelvis move" if dof - m.jnt_dofadr[jid] < 3 else "pelvis turn")
    else:
      dof_group.append(group(nm))
  # only the robot's dofs (the ball has its own free joint): the robot's free joint comes first
  rob_dofs = [d for d in range(m.nv) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, m.dof_jntid[d]) or "").startswith("robot")
              or m.body_rootid[m.jnt_bodyid[m.dof_jntid[d]]] == m.body_rootid[m.site_bodyid[site]]]
  G = ["pelvis move", "pelvis turn", "legs", "waist", "R shoulder", "R elbow", "R wrist", "L arm"]
  players(a.windows, rng, core)
  # the players' racket vx at their contact, split the same way (finite-difference qvel, robot model)
  free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and m.body_rootid[m.jnt_bodyid[j]] == m.body_rootid[m.site_bodyid[site]]][0]
  jadr = {}
  for j in range(m.njnt):
    nm = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "").split("/")[-1]
    jadr[nm] = m.jnt_qposadr[j]
  pc = []
  for p in sorted(glob.glob(a.windows + "/*.npz")):
    z = np.load(p, allow_pickle=True); zn = [str(x) for x in z["joint_names"]]; k = int(z["peak_index"]); fps = float(z["fps"])
    qs = []
    for kk in (k - 1, k + 1):
      q = m.qpos0.copy(); q[m.jnt_qposadr[free]:m.jnt_qposadr[free] + 3] = z["body_pos_w"][kk, 0]
      q[m.jnt_qposadr[free] + 3:m.jnt_qposadr[free] + 7] = z["body_quat_w"][kk, 0]
      for i, n in enumerate(zn):
        if n in jadr: q[jadr[n]] = z["joint_pos"][kk, i]
      qs.append(q)
    v = np.zeros(m.nv); mujoco.mj_differentiatePos(m, v, 2.0 / fps, qs[0], qs[1])
    q = 0.5 * (qs[0] + qs[1]); q[m.jnt_qposadr[free] + 3:m.jnt_qposadr[free] + 7] = qs[1][m.jnt_qposadr[free] + 3:m.jnt_qposadr[free] + 7]
    md.qpos[:] = q; md.qvel[:] = v; mujoco.mj_kinematics(m, md); mujoco.mj_comPos(m, md)
    jac = np.zeros((3, m.nv)); mujoco.mj_jacSite(m, md, jac, None, site)
    c = {g: 0.0 for g in G}
    for d in rob_dofs:
      c[dof_group[d]] += jac[0, d] * v[d]
    pc.append([c[g] for g in G])
  pc = np.array(pc); pt = pc.sum(1)
  print(f"  players' racket vx at contact (robot's racket): median {np.median(pt):+.2f} m/s; by group (median, mean share):")
  for k_, g in enumerate(G):
    print(f"    {g:11s} {np.median(pc[:, k_]):+6.2f} m/s  {np.mean(pc[:, k_]) / np.mean(pt):5.0%}")

  hist = []  # per step: (clamped at lo, clamped at hi, joint value) for cols
  pinned = []; at_contact = []; contrib = []; tgt_contact = []
  prev_hits = torch.zeros(env.num_envs, device=dev); obs = w.get_observations()
  for t in range(a.steps):
    with torch.no_grad(): obs, _, dones, _ = w.step(pol(obs))
    tgt = term._processed_actions[:, cols]
    lo_b = term._range_lo; hi_b = term._range_hi
    if getattr(term, "_core_on", None) is not None:
      lo_b = torch.where(term._core_on, term._core_lo, lo_b); hi_b = torch.where(term._core_on, term._core_hi, hi_b)
    lo_b = lo_b.expand(env.num_envs, -1)[:, cols] if lo_b.dim() == 1 else lo_b[:, cols]
    hi_b = hi_b.expand(env.num_envs, -1)[:, cols] if hi_b.dim() == 1 else hi_b[:, cols]
    at_lo = (tgt <= lo_b + 1e-3); at_hi = (tgt >= hi_b - 1e-3)
    hist.append((at_lo.cpu().numpy(), at_hi.cpu().numpy()))
    hist = hist[-WIN:]
    hits = RallyState.get(env).hits.float()
    new = (((prev_hits == 0) & (hits >= 1)) & ((cmd.stroke_backhand > 0.5) if os.environ.get("PROBE_SIDE", "bh") == "bh" else (cmd.stroke_backhand < 0.5))).nonzero().flatten().tolist()
    if new:
      L = np.stack([h[0] for h in hist]); H = np.stack([h[1] for h in hist])  # (win, envs, joints)
      qpos = env.sim.data.qpos.cpu().numpy(); qvel = env.sim.data.qvel.cpu().numpy()
      jp = env.scene["robot"].data.joint_pos.cpu().numpy(); jnames = list(env.scene["robot"].joint_names)
      for e in new:
        pinned.append(np.stack([L[:, e].mean(0), H[:, e].mean(0)]))
        at_contact.append([jp[e, jnames.index(j)] for j in jn])
        tgt_contact.append(tgt[e].cpu().numpy())
        md.qpos[:] = qpos[e]; md.qvel[:] = qvel[e]; mujoco.mj_kinematics(m, md); mujoco.mj_comPos(m, md)
        jac = np.zeros((3, m.nv)); mujoco.mj_jacSite(m, md, jac, None, site)
        c = {g: 0.0 for g in G}
        for d in rob_dofs:
          c[dof_group[d]] += jac[0, d] * qvel[e, d]
        contrib.append([c[g] for g in G])
    prev_hits = hits
  P = np.array(pinned); A = np.array(at_contact); Cc = np.array(contrib); T_ = np.array(tgt_contact)
  print(f"\npolicy {'forehand' if os.environ.get('PROBE_SIDE', 'bh') == 'fh' else 'backhand'} contacts: {len(P)}")
  print(f"  {'joint':28s} target on the bound in the last 0.3 s (lo / hi) | value at contact p10 med p90 | target at contact med")
  for i, j in enumerate(jn):
    print(f"  {j:28s} {P[:, 0, i].mean():4.0%} / {P[:, 1, i].mean():4.0%}"
          f"   | {np.percentile(A[:, i],10):+5.2f} {np.median(A[:, i]):+5.2f} {np.percentile(A[:, i],90):+5.2f} | {np.median(T_[:, i]):+5.2f}")
  tot = Cc.sum(1)
  print(f"\n  racket vx at contact from the Jacobian: median {np.median(tot):+.2f} m/s; by group (median, mean share of the total):")
  for k, g in enumerate(G):
    print(f"    {g:11s} {np.median(Cc[:, k]):+6.2f} m/s  {np.mean(Cc[:, k]) / np.mean(tot):5.0%}")


if __name__ == "__main__":
  main()
