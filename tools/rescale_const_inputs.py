"""Rescale observation columns that a checkpoint's normaliser saw as constant, keeping the network's
function. A student initialised from a backhand-only teacher has the stroke column at mean 1,
std 0: backhands read 0 and forehands read the clamp, -20. Every actor update then moves the
forehand's first-layer input 20x more than a unit input would (Adam steps are per parameter),
and the mixed rally lost the forehand within ~10 updates of the actor being unfrozen.

For each such column (std < 1e-3) in the actor's and the critic's normaliser: mean and std are set
to --mean / --std, and the first layer's weights and bias are changed so that the inputs the
column takes (--values, default 0 and 1) give the same pre-activations as before.

    uv run python rescale_const_inputs.py <in.pt> <out.pt> [--mean 0.5 --std 0.5]
"""
import argparse

import torch

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("out")
ap.add_argument("--mean", type=float, default=0.5); ap.add_argument("--std", type=float, default=0.5)
ap.add_argument("--values", default="0,1"); ap.add_argument("--eps", type=float, default=1e-2)
a = ap.parse_args()
v0, v1 = (float(x) for x in a.values.split(","))
ck = torch.load(a.src, map_location="cpu", weights_only=False)
for part in ("actor_state_dict", "critic_state_dict"):
  sd = ck[part]
  m, s = sd["obs_normalizer._mean"], sd["obs_normalizer._std"]
  W, b = sd["mlp.0.weight"], sd["mlp.0.bias"]
  cols = torch.nonzero(s.flatten() < 1e-3).flatten().tolist()
  for c in cols:
    mo, so = float(m.flatten()[c]), float(s.flatten()[c])
    old = [max(-20.0, min(20.0, (v - mo) / (so + a.eps))) for v in (v0, v1)]
    new = [(v - a.mean) / (a.std + a.eps) for v in (v0, v1)]
    k = (old[1] - old[0]) / (new[1] - new[0]); c0 = old[0] - k * new[0]
    w = W[:, c].clone()
    W[:, c] = k * w; b += w * c0
    m.view(-1)[c] = a.mean; s.view(-1)[c] = a.std
    print(f"{part} column {c}: mean {mo:.3f} std {so:.3f} -> {a.mean} {a.std}; inputs {old} -> {[round(x, 3) for x in new]}")
torch.save(ck, a.out)
