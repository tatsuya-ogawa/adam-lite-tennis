"""Grow a one-network run+stroke checkpoint from the rally policy instead of the goal policy (the
reverse of make_goal_base_ckpt.py; ADAPT_RALLY_GOAL_BASE, AdaPT rally/goal_base.py, Adam one-MLP actor).

The rally MLP gets zero columns for the goal policy's observation ("goal_obs", read first) and its
hidden layers widened to the given sizes: new units take random inputs and give zero outputs, so it
starts as the rally policy exactly and the dual teacher (ADAPT_RALLY_DUAL_TEACHER) teaches the run.

    uv run python make_rally_base_ckpt.py <rally.pt> <goal.pt> <out.pt> 512,256
"""
import sys

import torch


def main():
  rally_pt, goal_pt, out_pt = sys.argv[1:4]
  hid = [int(x) for x in sys.argv[4].split(",")]
  load = lambda p: torch.load(p, map_location="cpu", weights_only=False)
  rally, goal = load(rally_pt), load(goal_pt)
  rs, gs = rally["actor_state_dict"], goal["actor_state_dict"]
  lin = sorted(int(k.split(".")[1]) for k in rs if k.startswith("mlp.") and k.endswith(".weight"))
  assert len(lin) == len(hid) + 1, (lin, hid)
  g_in = gs["obs_normalizer._mean"].reshape(1, -1).shape[1]
  torch.manual_seed(0)
  actor = {}
  actor["obs_normalizer._mean"] = torch.cat([gs["obs_normalizer._mean"].reshape(1, -1), rs["obs_normalizer._mean"].reshape(1, -1)], -1)
  actor["obs_normalizer._std"] = torch.cat([gs["obs_normalizer._std"].reshape(1, -1), rs["obs_normalizer._std"].reshape(1, -1)], -1)
  actor["obs_normalizer._var"] = actor["obs_normalizer._std"] ** 2
  actor["obs_normalizer.count"] = rs["obs_normalizer.count"].clone()
  prev_old, prev_new = None, None
  for n_, i in enumerate(lin):
    w, b = rs[f"mlp.{i}.weight"], rs[f"mlp.{i}.bias"]
    o_old, i_old = w.shape
    o_new = hid[n_] if n_ < len(hid) else o_old
    i_new = i_old + g_in if n_ == 0 else prev_new
    W = torch.zeros(o_new, i_new); B = torch.zeros(o_new)
    # Old units: old inputs as before (after the goal block for the first layer), zero from new inputs.
    c0 = g_in if n_ == 0 else 0
    W[:o_old, c0:c0 + i_old] = w; B[:o_old] = b
    # New units: random inputs from everything (their outputs are zeroed in the next layer).
    if o_new > o_old:
      W[o_old:] = torch.randn(o_new - o_old, i_new) / i_new ** 0.5
    actor[f"mlp.{i}.weight"], actor[f"mlp.{i}.bias"] = W, B
    prev_new = o_new
  actor["distribution.std_param"] = rs["distribution.std_param"].clone()
  # Check: same output as the rally net on random rally inputs, whatever the goal inputs.
  def run(sd, x, pre):
    x = ((x - sd["obs_normalizer._mean"]) / (sd["obs_normalizer._std"] + 1e-2)).clamp(-20, 20)
    for n_, i in enumerate(lin):
      x = x @ sd[f"mlp.{i}.weight"].T + sd[f"mlp.{i}.bias"]
      if n_ < len(lin) - 1:
        x = torch.nn.functional.elu(x)
    return x
  xr = torch.randn(64, rs["obs_normalizer._mean"].shape[-1]); xg = torch.randn(64, g_in)
  print("check max diff", float((run(actor, torch.cat([xg, xr], -1), 0) - run(rs, xr, 0)).abs().max()))
  out = {k: v for k, v in rally.items() if k not in ("actor_state_dict", "optimizer_state_dict")}
  out["actor_state_dict"] = actor
  torch.save(out, out_pt)
  print("saved", out_pt, {k: tuple(v.shape) for k, v in actor.items() if k.endswith("weight")})


if __name__ == "__main__":
  main()
