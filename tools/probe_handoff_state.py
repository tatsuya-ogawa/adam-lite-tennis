"""The body at the runner's hand-off (runner.py on -> off) and where it is at the contact, against the
rally alone at the same moments (PROBE_ALONE=1: the runner decides as usual but its targets are not
applied). World frame, x toward the net. Per event: pelvis speed / yaw, feet (width across the
pelvis heading, split along it, how many on the ground), pelvis height, the offset from the target
stance (target - pelvis) at the hand-off, 0.3 s later and at the contact, and falls.

    cd adapt && env $(cat <rally+runner config> | tr "\\n" " ") ADAPT_RALLY_SGS=0 PROBE_STEP=1e7 MUJOCO_GL=egl \\
      [PROBE_ALONE=1] uv run python probe_handoff_state.py <rally model.pt> [steps]
"""
import os, sys
from dataclasses import asdict
import numpy as np, torch


def yaw(q):
  w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
  return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def main():
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  from mjlab.tasks.rally import runner as R
  T = "Mjlab-Rally-Flat-Unitree-G1"
  cfg = load_env_cfg(T, play=False); ag = load_rl_cfg(T); cfg.scene.num_envs = 1024; cfg.observations["actor"].enable_corruption = False
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0"); w = RslRlVecEnvWrapper(env, clip_actions=ag.clip_actions)
  r = load_runner_cls(T)(w, asdict(ag), log_dir=None, device="cuda:0"); r.load(sys.argv[1], map_location="cuda:0"); pol = r.get_inference_policy(device="cuda:0")
  env.common_step_counter = int(float(os.environ.get("PROBE_STEP", "1e7")))
  alone = os.environ.get("PROBE_ALONE", "0") == "1"
  if alone:
    orig = R.override
    def patched(env_, term_):
      keep = term_._processed_actions.clone(); orig(env_, term_); term_._processed_actions = keep
    R.override = patched
  robot = env.scene["robot"]; names = list(robot.body_names)
  ip = names.index("pelvis"); il = names.index("left_ankle_roll_link"); ir = names.index("right_ankle_roll_link")
  cmd = env.command_manager.get_term("rally")
  N = env.num_envs; dev = env.device
  was = torch.zeros(N, dtype=torch.bool, device=dev)
  ev = {}  # env -> dict
  out = []
  obs = w.get_observations()
  z_ground = None
  for step in range(int(sys.argv[2]) if len(sys.argv) > 2 else 900):
    with torch.no_grad():
      obs, _, dones, _ = w.step(pol(obs))
    st = getattr(env, "_runner", None)
    if st is None:
      continue
    on = st.on.clone()
    P = robot.data.body_link_pos_w; Q = robot.data.body_link_quat_w
    pel = P[:, ip, :2]; v = robot.data.root_link_lin_vel_w[:, :2]
    tgt = cmd.target_stance[:, :2] + env.scene.env_origins[:, :2]
    off = (tgt - pel)
    t = cmd.time_to_contact
    py = yaw(Q[:, ip])
    hx, hy = torch.cos(py), torch.sin(py)
    d = P[:, il, :2] - P[:, ir, :2]
    width = (-d[:, 0] * hy + d[:, 1] * hx).abs(); split = (d[:, 0] * hx + d[:, 1] * hy).abs()
    fz = torch.stack([P[:, il, 2], P[:, ir, 2]], -1)
    if z_ground is None:
      z_ground = float(fz.min()) + 0.03
    nground = (fz < z_ground + 0.02).sum(-1)
    h = P[:, ip, 2]
    handoff = was & ~on & ~dones.bool()
    for e in torch.nonzero(handoff).flatten().tolist():
      ev[e] = dict(step=step, speed=float(v[e].norm()), yaw=float(np.degrees(py[e].item())), width=float(width[e]), split=float(split[e]),
                   ground=int(nground[e]), h=float(h[e]), off0=off[e].tolist(), ttc=float(t[e]))
    for e, d_ in list(ev.items()):
      if bool(dones[e]):
        d_["fell"] = 1; d_.setdefault("off3", [np.nan, np.nan]); d_.setdefault("offc", [np.nan, np.nan]); out.append(d_); del ev[e]; continue
      if step - d_["step"] == int(round(0.3 / env.step_dt)):
        d_["off3"] = off[e].tolist(); d_["sp3"] = float(v[e].norm())
      if float(t[e]) < 0.02 or (float(t[e]) > d_["ttc"] + 0.1):
        d_["fell"] = 0; d_["offc"] = off[e].tolist(); d_.setdefault("off3", [np.nan, np.nan]); out.append(d_); del ev[e]
    was = on
  if not out:
    print("no hand-offs"); return
  A = lambda k: np.array([o[k] for o in out], dtype=float)
  fell = A("fell"); o0 = np.array([o["off0"] for o in out]); o3 = np.array([o["off3"] for o in out]); oc = np.array([o["offc"] for o in out])
  print(f"{'alone' if alone else 'runner'} {sys.argv[1].split('/')[-2][-28:]}/{sys.argv[1].split('/')[-1]}: hand-offs {len(out)}, fell before contact {fell.mean():.0%}, ttc p50 {np.median(A('ttc')):.2f}")
  for tag, m in (("all", np.ones_like(fell, bool)), ("fell", fell > 0), ("stood", fell == 0)):
    if m.sum() < 5:
      continue
    print(f"  {tag:5s} n {m.sum():4d} | speed {np.median(A('speed')[m]):.2f} m/s, pelvis yaw p50 {np.median(A('yaw')[m]):+.0f} |yaw| {np.median(np.abs(A('yaw')[m])):.0f} deg,"
          f" feet width {np.median(A('width')[m]):.2f} split {np.median(A('split')[m]):.2f} m, on ground 0/1/2 {[(A('ground')[m] == k).mean().round(2) for k in (0, 1, 2)]},"
          f" pelvis h {np.median(A('h')[m]):.3f}")
    print(f"        target - pelvis (x fwd, y left) at hand-off p50 ({np.median(o0[m, 0]):+.2f}, {np.median(o0[m, 1]):+.2f}) |{np.median(np.linalg.norm(o0[m], axis=1)):.2f}|"
          f", +0.3 s ({np.nanmedian(o3[m, 0]):+.2f}, {np.nanmedian(o3[m, 1]):+.2f}) |{np.nanmedian(np.linalg.norm(o3[m], axis=1)):.2f}|"
          f", contact ({np.nanmedian(oc[m, 0]):+.2f}, {np.nanmedian(oc[m, 1]):+.2f}) |{np.nanmedian(np.linalg.norm(oc[m], axis=1)):.2f}|")


if __name__ == "__main__":
  main()
