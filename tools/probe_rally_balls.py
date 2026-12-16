"""Rally: balls per episode, and per ball (1st, 2nd, 3rd) how many were touched / landed, by stroke.

    cd adapt && env $(cat <config>.env | tr "\\n" " ") ADAPT_RALLY_SGS=0 MUJOCO_GL=egl uv run python probe_rally_balls.py <model.pt> [steps]
"""
import sys
from dataclasses import asdict
import numpy as np, torch
def main():
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.rally.mdp import RallyState
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  T = "Mjlab-Rally-Flat-Unitree-G1"
  cfg = load_env_cfg(T, play=False); ag = load_rl_cfg(T); cfg.scene.num_envs = 512; cfg.observations["actor"].enable_corruption = False
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0"); w = RslRlVecEnvWrapper(env, clip_actions=ag.clip_actions)
  r = load_runner_cls(T)(w, asdict(ag), log_dir=None, device="cuda:0"); r.load(sys.argv[1], map_location="cuda:0"); pol = r.get_inference_policy(device="cuda:0")
  import os
  if os.environ.get("PROBE_STEP"):  # the curricula's training step (CORE_PROB, bounce vz ...); 0 = their start
    env.common_step_counter = int(float(os.environ["PROBE_STEP"]))
  cmd = env.command_manager.get_term("rally"); per = {}
  orig = RallyState.reset
  def reset(self, env_ids):
    ids = torch.as_tensor(env_ids, device="cuda:0") if env_ids is not None else torch.arange(env.num_envs, device="cuda:0")
    k = cmd._balls_done[ids].cpu().numpy(); h = (self.hits[ids] > 0).cpu().numpy(); l = self.landed[ids].cpu().numpy()
    b = cmd.stroke_backhand[ids].cpu().numpy() if hasattr(cmd, "stroke_backhand") else np.zeros(len(k))
    for kk, hh, ll, bb in zip(k, h, l, b):
      per.setdefault(int(kk), []).append((hh, ll, bb))
    return orig(self, env_ids)
  RallyState.reset = reset
  ends = []
  obs = w.get_observations()
  for _ in range(int(sys.argv[2]) if len(sys.argv) > 2 else 600):
    with torch.no_grad(): obs, _, dones, _ = w.step(pol(obs))
    d = dones.bool(); ends += (cmd._balls_done[d] + 1).cpu().tolist()
  print(f"episodes ended {len(ends)}; balls fed per episode: {dict(zip(*np.unique(ends, return_counts=True)))}")
  for k in sorted(per):
    a = np.array(per[k], dtype=float)
    line = f"  ball {k + 1}: {len(a)} points; touched {a[:,0].mean():.0%}, landed {a[:,1].mean():.0%}"
    for nm, m in (("forehand", a[:, 2] < 0.5), ("backhand", a[:, 2] > 0.5)):
      if m.sum(): line += f" | {nm} {int(m.sum())}: touched {a[m,0].mean():.0%}, landed {a[m,1].mean():.0%}"
    print(line)
if __name__ == "__main__":
  main()
