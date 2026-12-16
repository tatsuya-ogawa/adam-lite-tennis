"""Gait of the policy against the leg references (AMP legs motions): by pelvis speed, the knees' width
against the ankles' (knock-knee shows as knees much narrower), the feet's toe-out from the pelvis heading,
the step rate (touchdowns per second), the step length, and how far the pelvis faces off the direction
it travels (0 deg running forward, 90 sideways; the G1 makes 0.78 m a contact forward and 0.42 m sideways).

    cd adapt && env $(cat <config>.env | tr "\\n" " ") ADAPT_RALLY_SGS=0 PROBE_STEP=1e7 MUJOCO_GL=egl \\
      uv run python probe_gait.py <model.pt> [steps] [refs_dir,...]
PROBE_TASK=Mjlab-GoalAMP-Flat-Unitree-G1 (with ADAPT_GOAL_AMP_DIR=1 for v6+) probes a goal policy instead.
"""
from _paths import DATA
import sys, glob
from dataclasses import asdict
import numpy as np, torch
BINS = ((0.0, 0.3), (0.3, 0.8), (0.8, 1.3), (1.3, 1.8), (1.8, 9))
def yaw(q):  # wxyz
  w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
  return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
def wrap(a):
  return (a + np.pi) % (2 * np.pi) - np.pi
def lean(q):  # wxyz -> forward lean (deg) of the body's z axis along its own heading
  w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
  zx = 2 * (x * z + w * y); zy = 2 * (y * z - w * x); zz = 1 - 2 * (x * x + y * y)
  hx = 1 - 2 * (y * y + z * z); hy = 2 * (x * y + w * z); n = np.sqrt(hx * hx + hy * hy) + 1e-9
  return np.degrees(np.arctan2((zx * hx + zy * hy) / n, zz))
def stats(pos, quat, dt, names):
  """pos (T, N, B, 3), quat (T, N, B, 4) -> per-frame speed, knee width, ankle width, toe-out, touchdown flags."""
  ix = {n: names.index(n) for n in ("pelvis", "left_knee_link", "right_knee_link", "left_ankle_roll_link", "right_ankle_roll_link")}
  p = pos[:, :, ix["pelvis"], :2]
  sp = np.linalg.norm(np.gradient(p, dt, axis=0), axis=-1)
  kw = np.linalg.norm(pos[:, :, ix["left_knee_link"], :2] - pos[:, :, ix["right_knee_link"], :2], axis=-1)
  aw = np.linalg.norm(pos[:, :, ix["left_ankle_roll_link"], :2] - pos[:, :, ix["right_ankle_roll_link"], :2], axis=-1)
  py = yaw(quat[:, :, ix["pelvis"]])
  toe = 0.5 * (wrap(yaw(quat[:, :, ix["left_ankle_roll_link"]]) - py) - wrap(yaw(quat[:, :, ix["right_ankle_roll_link"]]) - py))
  td = np.zeros_like(sp, dtype=bool)
  for a in ("left_ankle_roll_link", "right_ankle_roll_link"):
    z = pos[:, :, ix[a], 2]; ground = z < np.percentile(z, 5, axis=0, keepdims=True) + 0.03
    td[1:] |= ground[1:] & ~ground[:-1]
  vel = np.gradient(p, dt, axis=0)
  off = np.degrees(np.abs(wrap(np.arctan2(vel[..., 1], vel[..., 0]) - py)))
  off = np.minimum(off, 180 - off)  # backward counts as facing the travel line
  # Lean (+ forward) of the pelvis and the torso, and the acceleration along the travel (to split speeding up / braking).
  pl = lean(quat[:, :, ix["pelvis"]]); tl = lean(quat[:, :, names.index("torso_link")])
  u = vel / (np.linalg.norm(vel, axis=-1, keepdims=True) + 1e-6)
  acc = (np.gradient(vel, dt, axis=0) * u).sum(-1)
  global LEAN; LEAN = (pl, tl, acc)
  return sp, kw, aw, np.degrees(toe), td, off
LEAN = None
def report_lean(sp, pl, tl, acc):
  for lo, hi in BINS[1:]:
    m = (sp >= lo) & (sp < hi)
    if m.sum() < 50:
      continue
    a, b = m & (acc > 1.0), m & (acc < -1.0)
    f = lambda x, k: f"{np.median(x[k]):+5.1f}" if k.sum() > 20 else "  -  "
    print(f"   lean (+fwd, deg) speed {lo}-{hi}: pelvis {f(pl, m)} torso {f(tl, m)} | speeding up: pelvis {f(pl, a)} torso {f(tl, a)}"
          f" | braking: pelvis {f(pl, b)} torso {f(tl, b)}")
def report(tag, sp, kw, aw, toe, td, off, dt):
  line = f"{tag}:"
  for lo, hi in BINS:
    m = (sp >= lo) & (sp < hi)
    if m.sum() < 50:
      continue
    rate = td[m].sum() / (m.sum() * dt)
    line += (f"\n   speed {lo}-{hi} m/s ({m.mean():.0%} of time): knee width {np.median(kw[m]):.2f} / ankle {np.median(aw[m]):.2f} m"
             f" (knee-ankle {np.median(kw[m] - aw[m]):+.2f}), toe-out {np.median(toe[m]):+.0f} deg, steps {rate:.1f}/s,"
             f" step length {np.median(sp[m]) / max(rate, 1e-3):.2f} m, pelvis off travel {np.median(off[m]):.0f} deg"
             f" (within 30: {(off[m] < 30).mean():.0%})")
  print(line)
def main():
  refs = sys.argv[3].split(",") if len(sys.argv) > 3 else [str(DATA / "latent_footwork_v1_mixed")]
  for rd in refs:
    acc = [[], [], [], [], [], []]; LEANS = [[], [], []]
    for f in sorted(glob.glob(rd + "/*.npz")):
      d = np.load(f); names = [str(n) for n in d["body_names"]]; dt = 1.0 / float(np.asarray(d["fps"]).reshape(-1)[0])
      for a, x in zip(acc, stats(d["body_pos_w"][:, None], d["body_quat_w"][:, None], dt, names)):
        a.append(x.ravel())
      for a, x in zip(LEANS, LEAN):
        a.append(x.ravel())
    if not acc[0]:
      continue
    report(f"reference {rd.split('/')[-1]}", *[np.concatenate(a) for a in acc], dt)
    report_lean(np.concatenate(acc[0]), *[np.concatenate(x) for x in LEANS])
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  import os
  T = os.environ.get("PROBE_TASK", "Mjlab-Rally-Flat-Unitree-G1")
  cfg = load_env_cfg(T, play=False); ag = load_rl_cfg(T); cfg.scene.num_envs = 256; cfg.observations["actor"].enable_corruption = False
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0"); w = RslRlVecEnvWrapper(env, clip_actions=ag.clip_actions)
  r = load_runner_cls(T)(w, asdict(ag), log_dir=None, device="cuda:0"); r.load(sys.argv[1], map_location="cuda:0"); pol = r.get_inference_policy(device="cuda:0")
  if os.environ.get("PROBE_STEP"):
    env.common_step_counter = int(float(os.environ["PROBE_STEP"]))
  robot = env.scene["robot"]; names = list(robot.body_names)
  P, Q = [], []
  obs = w.get_observations()
  for _ in range(int(sys.argv[2]) if len(sys.argv) > 2 else 600):
    with torch.no_grad(): obs, _, dones, _ = w.step(pol(obs))
    P.append(robot.data.body_link_pos_w.cpu().numpy()); Q.append(robot.data.body_link_quat_w.cpu().numpy())
  P = np.stack(P); Q = np.stack(Q); dt = env.step_dt
  # Drop the frames around resets (teleports): a pelvis jump over 0.2 m in one step.
  sp, kw, aw, toe, td, off = stats(P, Q, dt, names)
  jump = np.zeros_like(sp, dtype=bool); jump[1:] = np.linalg.norm(P[1:, :, 0, :2] - P[:-1, :, 0, :2], axis=-1) > 0.2
  bad = jump.copy()
  for s in range(1, 6): bad[s:] |= jump[:-s]; bad[:-s] |= jump[s:]
  keep = ~bad
  report(f"policy {sys.argv[1].split('/')[-2][-30:]}/{sys.argv[1].split('/')[-1]}", sp[keep], kw[keep], aw[keep], toe[keep], td[keep], off[keep], dt)
  pl, tl, acc = LEAN; report_lean(sp[keep], pl[keep], tl[keep], acc[keep])
if __name__ == "__main__":
  main()
