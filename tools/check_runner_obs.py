"""Check rally/runner.py's goal_actor_obs against the goal env's own actor observation (play mode, no noise):
run a goal policy for a while and print the largest difference per block.

    cd adapt && env $(cat goal_amp_v1.env | tr "\\n" " ") ADAPT_GOAL_PLAN=1 ADAPT_GOAL_PLAN_ACC=5.0 ADAPT_GOAL_AMP_DIR=1 \\
      ADAPT_GOAL_YAW_SWITCH=1.0 MUJOCO_GL=egl uv run python check_runner_obs.py <goal model.pt>
"""
import sys
from dataclasses import asdict

import torch


def main():
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.rally.runner import goal_actor_obs
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  T = "Mjlab-GoalAMP-Flat-Unitree-G1"
  cfg = load_env_cfg(T, play=True); ag = load_rl_cfg(T); cfg.scene.num_envs = 64
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0"); w = RslRlVecEnvWrapper(env, clip_actions=ag.clip_actions)
  r = load_runner_cls(T)(w, asdict(ag), log_dir=None, device="cuda:0"); r.load(sys.argv[1], map_location="cuda:0")
  pol = r.get_inference_policy(device="cuda:0")
  g = env.command_manager.get_term("goal")
  blocks = [("goal", 5), ("plan", 16), ("gravity", 3), ("lin_vel", 3), ("ang_vel", 3), ("joint_pos", 29), ("joint_vel", 29), ("action", 29)]
  worst = {b: 0.0 for b, _ in blocks}
  obs = w.get_observations()
  for t in range(300):
    with torch.no_grad():
      obs, _, _, _ = w.step(pol(obs))
    ref = env.observation_manager.compute_group("actor")
    mine = goal_actor_obs(env, g.target_xy, g.target_yaw, g.t_left, env.action_manager.action, float(__import__("os").environ.get("ADAPT_GOAL_PLAN_ACC", "3.5")),
                          float(__import__("os").environ.get("ADAPT_GOAL_YAW_SWITCH", "0")))
    assert ref.shape == mine.shape, (ref.shape, mine.shape)
    i = 0
    for b, k in blocks:
      worst[b] = max(worst[b], float((ref[:, i:i + k] - mine[:, i:i + k]).abs().max()))
      i += k
  print({b: round(v, 6) for b, v in worst.items()})


if __name__ == "__main__":
  main()
