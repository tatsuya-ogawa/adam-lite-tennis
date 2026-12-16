"""Video of the dual policies (tools/probe_dual_stroke.py): the forehand policy on the forehand balls,
the backhand policy on the backhand ones. record-play-video with its policy swapped.
DUAL_MODE=student: DUAL_FH is one network for both strokes (distill_adam_fb.py). PROBE_CHOOSER=<chooser.pt>: the
stroke chooser (stroke_chooser.py) picks backhand or run-around forehand for the balls near the middle.

    cd adapt && env $(cat <forehand config>.env | tr "\\n" " ") <the probe's overrides> \
      DUAL_FH=<forehand model.pt> DUAL_BH=<backhand model.pt> MUJOCO_GL=egl uv run python \
      ../tools/render_dual.py --task-id Mjlab-Rally-Flat-Unitree-G1 --checkpoint-file <either .pt> \
      --motion-file <any clip.npz> --duration-s 30 --output <out.mp4>
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_dual_stroke import Actor, range_switch  # noqa: E402

import mjlab.scripts.play as play  # noqa: E402

_orig_rec = play._run_headless_video_recording


def _rec(env, policy, length):
  u = env.unwrapped; dev = u.device
  if os.environ.get("PROBE_STEP"):
    u.common_step_counter = int(float(os.environ["PROBE_STEP"]))
  fh, bh = Actor(os.environ["DUAL_FH"], dev), Actor(os.environ["DUAL_BH"], dev)
  cmd = u.command_manager.get_term("rally")
  set_range = range_switch(u, dev)
  if os.environ.get("PROBE_CHOOSER"):  # stroke chooser (stroke_chooser.py) for the balls near the middle
    from stroke_chooser import install
    install(u, os.environ["PROBE_CHOOSER"], float(os.environ.get("PROBE_CHOOSER_Y", "1.0")))
  student = os.environ.get("DUAL_MODE") == "student"

  def dual(obs):
    if student:  # one network for both strokes (as probe_dual_stroke.py's mode student)
      set_range(torch.zeros_like(cmd.stroke_backhand, dtype=torch.bool))
      return fh(torch.cat([obs["goal_obs"], obs["actor"]], -1))
    m = cmd.stroke_backhand > 0.5
    xa = obs["actor"] if fh.n_in >= obs["goal_obs"].shape[1] + obs["actor"].shape[1] else obs["actor"][:, :-1]
    a = torch.where(m.unsqueeze(-1), bh(obs["actor"]), fh(torch.cat([obs["goal_obs"], xa], -1)))
    set_range(m)
    return a
  return _orig_rec(env, dual, length)


play._run_headless_video_recording = _rec
_orig_cls = play.load_runner_cls


def _cls(task_id):
  base = _orig_cls(task_id) or play.MjlabOnPolicyRunner

  class _NoLoad(base):
    def load(self, *a, **k):  # the two actors are read by _rec
      return None
  return _NoLoad


play.load_runner_cls = _cls

if __name__ == "__main__":
  from mjlab.scripts.record_play_video import main
  main()
