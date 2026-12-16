"""First ball from far spawns (pelvis travel >= 1 m): how it went, falls, and run direction vs heading.
Run with ADAPT_RALLY_TURN_SPAWN=0 and =1 and compare."""
import sys
from dataclasses import asdict
import numpy as np, torch
def main():
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.rally.mdp import RallyState
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  T = "Mjlab-Rally-Flat-Unitree-G1"; dev = "cuda:0"
  cfg = load_env_cfg(T, play=False); ag = load_rl_cfg(T); cfg.scene.num_envs = 512; cfg.observations["actor"].enable_corruption = False
  env = ManagerBasedRlEnv(cfg=cfg, device=dev); w = RslRlVecEnvWrapper(env, clip_actions=ag.clip_actions)
  r = load_runner_cls(T)(w, asdict(ag), log_dir=None, device=dev); r.load(sys.argv[1], map_location=dev); pol = r.get_inference_policy(device=dev)
  cmd = env.command_manager.get_term("rally"); rob = env.scene["robot"]
  env.reset(); obs = w.get_observations()
  far = (env._swing_reset[:, 4:6].norm(dim=-1) >= 1.0)
  q = rob.data.root_link_quat_w
  h0 = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
  tr = env._swing_reset[:, 4:6]; off0 = torch.rad2deg(torch.abs((h0 - torch.atan2(tr[:, 1], tr[:, 0]) + np.pi) % (2 * np.pi) - np.pi))
  live = torch.ones(env.num_envs, dtype=torch.bool, device=dev)  # still in the first point of the first episode
  res = torch.full((env.num_envs, 3), -1.0, device=dev)  # touched, landed, fell
  orig = RallyState.reset
  def reset(self, env_ids):
    ids = torch.as_tensor(env_ids, device=dev, dtype=torch.long) if env_ids is not None else torch.arange(env.num_envs, device=dev)
    m = live[ids]; i = ids[m]
    res[i, 0] = (self.hits[i] > 0).float(); res[i, 1] = self.landed[i].float()
    live[i] = False
    return orig(self, env_ids)
  RallyState.reset = reset
  rows = []
  for _ in range(250):
    with torch.no_grad(): obs, _, dones, _ = w.step(pol(obs))
    d = dones.bool()
    term = d & ~env.termination_manager.time_outs
    res[:, 2] = torch.where(term & (res[:, 2] < 0) & (res[:, 0] >= 0) & (cmd._balls_done == 0), 1.0, res[:, 2])
    v = rob.data.root_link_lin_vel_w[:, :2]; q = rob.data.root_link_quat_w
    h = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    ang = torch.rad2deg(torch.abs((torch.atan2(v[:, 1], v[:, 0]) - h + np.pi) % (2 * np.pi) - np.pi))
    m = far & live
    rows.append(torch.stack([v.norm(dim=1)[m], ang[m]], 1).cpu().numpy())
  a = np.concatenate(rows); R = res[far].cpu().numpy(); o = off0[far].cpu().numpy()
  done = R[:, 0] >= 0
  print(f"far spawns {int(far.sum())}; start heading off the travel direction: median {np.median(o):.0f} deg")
  print(f"  first ball: touched {R[done,0].mean():.0%} landed {R[done,1].mean():.0%}; episode ended by a termination during it {np.mean(R[:,2] > 0):.0%}")
  for lo, hi in ((1.0, 1.5), (1.5, 2.5), (2.5, 9)):
    mm = (a[:, 0] >= lo) & (a[:, 0] < hi)
    if mm.sum() == 0: continue
    g = a[mm, 1]
    print(f"  speed {lo}-{hi}: {mm.mean():5.1%} of frames | forward<30 {np.mean(g<30):4.0%} diag {np.mean((g>=30)&(g<60)):4.0%} side {np.mean((g>=60)&(g<120)):4.0%} back {np.mean(g>=120):4.0%}")
if __name__ == "__main__":
  main()
