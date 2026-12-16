"""Foot slip while down: per foot and control step, the lowest sole capsule's horizontal speed (≈ contact point; the
term ADAPT_RALLY_FOOT_SLIP charges) while that foot carries over 10% of body weight, by phase (run: pelvis > 1.2 m/s
and not within 0.3 s of contact; swing: within 0.3 s; other). Also the share of time with both feet loaded.

    cd adapt && env $(cat <config>.env | tr "\\n" " ") ADAPT_RALLY_SGS=0 PROBE_STEP=1e7 MUJOCO_GL=egl \\
      uv run python probe_slip.py <model.pt> [steps]
"""
import os, sys
from dataclasses import asdict
import numpy as np, torch


def main():
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.sensor import ContactMatch, ContactSensorCfg
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  T = os.environ.get("PROBE_TASK", "Mjlab-Rally-Flat-Unitree-G1"); dev = "cuda:0"
  cfg = load_env_cfg(T, play=False); ag = load_rl_cfg(T); cfg.scene.num_envs = 256; cfg.observations["actor"].enable_corruption = False
  cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + (ContactSensorCfg(
    name="probe_feet", primary=ContactMatch(mode="subtree", pattern=r"^(left|right)_ankle_roll_link$", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"), fields=("found", "force"), reduce="netforce", num_slots=1),)
  env = ManagerBasedRlEnv(cfg=cfg, device=dev); w = RslRlVecEnvWrapper(env, clip_actions=ag.clip_actions)
  r = load_runner_cls(T)(w, asdict(ag), log_dir=None, device=dev); r.load(sys.argv[1], map_location=dev); pol = r.get_inference_policy(device=dev)
  if os.environ.get("PROBE_STEP"):
    env.common_step_counter = int(float(os.environ["PROBE_STEP"]))
  robot = env.scene["robot"]; sens = env.scene["probe_feet"]; N = env.num_envs
  cmd = env.command_manager.get_term("rally")
  m = env.sim.mj_model; mg = float(m.body_mass[robot.indexing.body_ids.cpu().numpy()].sum()) * 9.81
  gn = list(robot.geom_names)
  g = torch.tensor([[gn.index(f"{sd}_foot{i}_collision") for i in range(1, 8)] for sd in ("left", "right")], device=dev)
  V, L, PH, OK = [], [], [], []; since = np.zeros(N, int)
  obs = w.get_observations()
  for _ in range(int(sys.argv[2]) if len(sys.argv) > 2 else 900):
    with torch.no_grad():
      obs, _, dones, _ = w.step(pol(obs))
    d = dones.bool().cpu().numpy(); since = np.where(d, 0, since + 1)
    pos = robot.data.geom_pos_w[:, g]; vel = robot.data.geom_lin_vel_w[:, g]; low = pos[..., 2].argmin(-1)
    v = vel.gather(2, low[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)[..., :2].norm(dim=-1)
    fn = sens.data.force.view(N, 2, 3)[..., 2].abs() / mg
    sp = robot.data.root_link_lin_vel_w[:, :2].norm(dim=-1); t = cmd.time_to_contact
    swing = (t < cmd.cfg.max_time_to_contact - 1e-3) & (t <= 0.3); run = ~swing & (sp > 1.2)
    ph = torch.full_like(sp, 2, dtype=torch.long); ph[run] = 0; ph[swing] = 1
    V.append(v.cpu().numpy()); L.append((fn > 0.1).cpu().numpy()); PH.append(ph.cpu().numpy()); OK.append(since > 5)
  V, L, PH, OK = (np.stack(x) for x in (V, L, PH, OK))
  print(f"policy {sys.argv[1].split('/')[-2][-34:]}/{sys.argv[1].split('/')[-1]}  body weight {mg:.0f} N")
  for k, nm in enumerate(("run", "swing", "other")):
    sel = (PH == k) & OK
    if sel.sum() == 0: continue
    lv = V[sel][L[sel]]; both = L[sel].all(-1).mean(); cost = (V[sel] * L[sel]).sum(-1).mean()
    print(f"  {nm:5s} ({sel.mean()*100:.0f}% of steps): a foot loaded {L[sel].mean()*100:.0f}% of foot-steps, both loaded {both*100:.0f}% | "
          f"loaded sole slip p50/p75/p90 {np.percentile(lv,50):.2f}/{np.percentile(lv,75):.2f}/{np.percentile(lv,90):.2f} m/s, "
          f">0.3 m/s {(lv>0.3).mean()*100:.0f}% | slip sum (term cost) {cost:.2f} m/s")


if __name__ == "__main__":
  main()
