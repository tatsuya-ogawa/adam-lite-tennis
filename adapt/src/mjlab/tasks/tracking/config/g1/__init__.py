from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

from .env_cfgs import unitree_g1_flat_tracking_env_cfg
from .rl_cfg import unitree_g1_tracking_ppo_runner_cfg

register_mjlab_task(
  task_id="Mjlab-Tracking-Flat-Unitree-G1",
  env_cfg=unitree_g1_flat_tracking_env_cfg(),
  play_env_cfg=unitree_g1_flat_tracking_env_cfg(play=True),
  rl_cfg=unitree_g1_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Tracking-Flat-Unitree-G1-No-State-Estimation",
  env_cfg=unitree_g1_flat_tracking_env_cfg(has_state_estimation=False),
  play_env_cfg=unitree_g1_flat_tracking_env_cfg(has_state_estimation=False, play=True),
  rl_cfg=unitree_g1_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)


def _goal_amp():
  from rsl_rl.runners.amp_on_policy_runner import AmpOnPolicyRunner

  from mjlab.tasks.tracking.goal_amp import goal_amp_runner_cfg, make_goal_amp_env_cfg

  register_mjlab_task(
    task_id="Mjlab-GoalAMP-Flat-Unitree-G1",
    env_cfg=make_goal_amp_env_cfg(),
    play_env_cfg=make_goal_amp_env_cfg(play=True),
    rl_cfg=goal_amp_runner_cfg(),
    runner_cls=AmpOnPolicyRunner,
  )


_goal_amp()
