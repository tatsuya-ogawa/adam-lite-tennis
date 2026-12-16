"""How do the pelvis and the chest lean in the world at a backhand contact (players vs policy)?

The waist joint angles alone do not say how the body looks: a waist bent forward on a pelvis tipped back leaves the
chest upright. Per body (pelvis, torso_link), at the contact: forward lean and side lean of the body's up axis in the
pelvis-heading frame (deg, forward +, toward the robot's left +), and the chest's heading relative to the pelvis (deg).

    cd adapt && env $(cat <config>.env | tr '\\n' ' ') ADAPT_RALLY_SGS=0 PROBE_STEP=1e7 MUJOCO_GL=egl \\
      uv run python ../tools/probe_bh_torso.py <model.pt> [--windows <dir>]
"""
from _paths import DATA
import argparse, glob, os
from dataclasses import asdict

import numpy as np
import torch


def rot(q):  # wxyz -> 3x3, batched (..., 4)
  w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
  return np.stack([
    np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
    np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
    np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def leans(qp, qt):
  """(n,4) pelvis quats, (n,4) torso quats -> dict of (n,) degrees."""
  Rp, Rt = rot(qp), rot(qt)
  hx = Rp[:, :, 0].copy(); hx[:, 2] = 0; hx /= np.linalg.norm(hx, axis=1, keepdims=True)
  hy = np.stack([-hx[:, 1], hx[:, 0], np.zeros(len(hx))], 1)
  out = {}
  for nm, R in (("pelvis", Rp), ("chest", Rt)):
    up = R[:, :, 2]
    out[nm + " fwd"] = np.degrees(np.arcsin(np.clip((up * hx).sum(1), -1, 1)))
    out[nm + " left"] = np.degrees(np.arcsin(np.clip((up * hy).sum(1), -1, 1)))
  tx = Rt[:, :, 0]
  out["chest turn"] = np.degrees(np.arctan2((tx * hy).sum(1), (tx * hx).sum(1)))
  return out


def show(tag, d):
  print(f"{tag}: n {len(next(iter(d.values())))}")
  for k, v in d.items():
    print(f"  {k:12s} p10 {np.percentile(v, 10):+6.1f}  med {np.median(v):+6.1f}  p90 {np.percentile(v, 90):+6.1f} deg")


def main():
  ap = argparse.ArgumentParser(); ap.add_argument("model")
  ap.add_argument("--windows", default=str(DATA / "amp_swings_bh_adam_v1"))
  ap.add_argument("--steps", type=int, default=300); a = ap.parse_args()
  qp, qt = [], []
  for p in sorted(glob.glob(a.windows + "/*.npz")):
    z = np.load(p, allow_pickle=True); bn = [str(x) for x in z["body_names"]]; k = int(z["peak_index"])
    qp.append(z["body_quat_w"][k, bn.index("pelvis")]); qt.append(z["body_quat_w"][k, bn.index("torso_link")])
  show("players at the backhand contact", leans(np.array(qp), np.array(qt)))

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
  cmd = env.command_manager.get_term("rally"); rob = env.scene["robot"]; bn = list(rob.body_names)
  ip, it = bn.index("pelvis"), bn.index("torso_link")
  prev = torch.zeros(env.num_envs, device=dev); obs = w.get_observations(); P, Tq, QP = [], [], []
  jn = list(rob.joint_names)
  for _ in range(a.steps):
    with torch.no_grad(): obs, _, _, _ = w.step(pol(obs))
    hits = RallyState.get(env).hits.float()
    new = (((prev == 0) & (hits >= 1)) & (cmd.stroke_backhand > 0.5)).nonzero().flatten()
    if len(new):
      q = rob.data.body_link_quat_w[new].cpu().numpy(); P.append(q[:, ip]); Tq.append(q[:, it])
      QP.append(np.concatenate([rob.data.root_link_quat_w[new].cpu().numpy(), rob.data.joint_pos[new].cpu().numpy()], 1))
    prev = hits
  show("policy at the backhand contact", leans(np.concatenate(P), np.concatenate(Tq)))
  if os.environ.get("PROBE_SAVE"):  # root quat + joint positions per contact, for render_waist_poses.py
    np.savez(os.environ["PROBE_SAVE"], pose=np.concatenate(QP), joint_names=np.array(jn))


if __name__ == "__main__":
  main()
