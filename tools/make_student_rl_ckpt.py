"""Turn a distilled forehand+backhand student (tools/distill_adam_fb.py) into a checkpoint RL can resume.

The student's checkpoint is the forehand teacher's (mix_r) with the student's actor: its critic and
upper-body discriminator have no stroke input, and the fine-tune runs with ADAPT_RALLY_STROKE_OBS=1
(one more critic input, one more AMP input per frame). Here:

- critic: the forehand teacher's, first layer widened by a zero column for the stroke flag (normaliser
  mean 0.5, std 0.5), so it values every state as before until training moves it;
- upper discriminator: the backhand teacher's (trained with the stroke input), as it is;
- legs discriminator: the forehand teacher's (no stroke input);
- infos.env_state.common_step_counter = --step, so with ADAPT_RALLY_KEEP_SCHEDULE=1 the schedules
  start where the probes measure (PROBE_STEP=1e7), not from their easy ends.

    cd adapt && uv run python ../tools/make_student_rl_ckpt.py --student <distill>/model_1500.pt \\
      --back <bh>/model_6996.pt --out <dir>/model_1500.pt
"""
import argparse
import os

import torch


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--student", required=True)
  ap.add_argument("--back", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--step", type=float, default=1e7)
  ap.add_argument("--std-max", action="store_true",
                  help="exploration noise per action: the larger of the student's (the forehand teacher's) and the "
                       "backhand teacher's (the student inherits the forehand's, down to 0.013, and smaller than the "
                       "backhand's on 13 of the Adam's 29 actions)")
  a = ap.parse_args()
  ld = lambda p: torch.load(p, map_location="cpu", weights_only=False)
  s, b = ld(a.student), ld(a.back)
  out = dict(s)
  c = dict(s["critic_state_dict"])
  n_old = c["mlp.0.weight"].shape[1]
  assert b["critic_state_dict"]["mlp.0.weight"].shape[1] == n_old + 1, "backhand critic should have one more input"
  c["mlp.0.weight"] = torch.cat([c["mlp.0.weight"], torch.zeros(c["mlp.0.weight"].shape[0], 1)], 1)
  for k, v in (("_mean", 0.5), ("_std", 0.5), ("_var", 0.25)):
    c["obs_normalizer." + k] = torch.cat([c["obs_normalizer." + k], torch.full((1, 1), v)], 1)
  out["critic_state_dict"] = c
  if a.std_max:
    act = dict(s["actor_state_dict"]); k = "distribution.std_param"
    act[k] = torch.maximum(act[k], b["actor_state_dict"][k]); out["actor_state_dict"] = act
    print(f"std: median {s['actor_state_dict'][k].median():.3f} -> {act[k].median():.3f}")
  out["discriminator_state_dict"] = b["discriminator_state_dict"]
  for k in ("optimizer_state_dict", "discriminator_optimizer_state_dict", "legs_discriminator_optimizer_state_dict"):
    out.pop(k, None)
  out["infos"] = {"env_state": {"common_step_counter": int(a.step)}}
  out["iter"] = int(s.get("iter", 0)) or 1
  os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
  torch.save(out, a.out)
  print(f"critic {n_old} -> {n_old + 1}; upper disc {tuple(b['discriminator_state_dict']['trunk.0.weight'].shape)} "
        f"(backhand's); legs disc forehand's; step {int(a.step)}; iter {out['iter']} -> {a.out}")


if __name__ == "__main__":
  main()
