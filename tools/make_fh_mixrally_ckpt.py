"""Turn the forehand policy (mix_r, trained without the stroke input) into a checkpoint for the forehand mixed
rally (ADAPT_RALLY_PARTNER=<backhand policy>, ADAPT_RALLY_PARTNER_SIDE=bh, ADAPT_RALLY_STROKE_OBS=1).

With the stroke input each observation gets one more column, last: the actor's ("goal_obs" then "actor"), the
critic's, and the upper-body discriminator's per frame. Each is widened by zero weights there, so the policy, the
values and the style scores stay what they were (the learner only plays forehands, flag 0, and the reference clips
are forehands). Normalisers: actor mean 0 std 1, critic mean 0.5 std 0.5. The legs discriminator has no stroke
input and is kept. Optimiser states are dropped (their shapes changed); infos (the schedules' step) are kept.

    cd adapt && uv run python ../tools/make_fh_mixrally_ckpt.py <mix_r>/model_24999.pt <out>/model_24999.pt
"""
import os
import sys

import torch


def widen_first(sd: dict, w_key: str, cols: list[int]) -> None:
  """Insert zero input columns at the positions `cols` (in the new layout) of the layer w_key."""
  w = sd[w_key]
  n_new = w.shape[1] + len(cols)
  keep = [i for i in range(n_new) if i not in cols]
  out = torch.zeros(w.shape[0], n_new, dtype=w.dtype)
  out[:, keep] = w
  sd[w_key] = out


def widen_norm(sd: dict, mean: float, std: float) -> None:
  for k, v in (("_mean", mean), ("_std", std), ("_var", std * std)):
    sd["obs_normalizer." + k] = torch.cat([sd["obs_normalizer." + k], torch.full((1, 1), v)], 1)


def main() -> None:
  src, dst = sys.argv[1], sys.argv[2]
  ck = torch.load(src, map_location="cpu", weights_only=False)
  a = dict(ck["actor_state_dict"]); n_a = a["mlp.0.weight"].shape[1]
  widen_first(a, "mlp.0.weight", [n_a]); widen_norm(a, 0.0, 1.0)
  c = dict(ck["critic_state_dict"]); n_c = c["mlp.0.weight"].shape[1]
  widen_first(c, "mlp.0.weight", [n_c]); widen_norm(c, 0.5, 0.5)
  d = dict(ck["discriminator_state_dict"]); n_d = d["trunk.0.weight"].shape[1]
  frames = int(os.environ.get("ADAPT_RALLY_AMP_FRAMES", "3"))
  assert n_d % frames == 0, (n_d, frames)
  per = n_d // frames
  widen_first(d, "trunk.0.weight", [(per + 1) * k + per for k in range(frames)])
  out = dict(ck)
  out["actor_state_dict"], out["critic_state_dict"], out["discriminator_state_dict"] = a, c, d
  for k in ("optimizer_state_dict", "discriminator_optimizer_state_dict", "legs_discriminator_optimizer_state_dict"):
    out.pop(k, None)
  os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
  torch.save(out, dst)
  print(f"actor {n_a} -> {n_a + 1}; critic {n_c} -> {n_c + 1}; upper disc {n_d} -> {n_d + frames} ({frames} frames of "
        f"{per} + stroke); iter {out.get('iter')}; infos {out.get('infos')} -> {dst}")


if __name__ == "__main__":
  main()
