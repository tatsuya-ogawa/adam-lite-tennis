"""Fit a small stroke chooser on probe_stroke_choice.py's data and score choosing rules off-policy.

Each ball near the middle was played as a backhand or a run-around forehand at random (half each), so a rule's
landed rate is estimated without bias by the balls where the random choice agreed with the rule:
mean(landed * [choice == rule] / 0.5). Rules: always backhand, always run-around, run-around under a fixed contact
side (0.3 / 0.6 m), and a small MLP (features + choice -> landed) choosing the stroke it rates higher, scored with
5-fold cross-validation (fitted on 4/5, scored on the rest).

    cd adapt && uv run python ../tools/fit_stroke_choice.py <choice.npz> [out model.pt]
"""
import sys

import numpy as np
import torch


def fit(x, a, y, epochs=300, seed=0):
  torch.manual_seed(seed)
  mu, sd = x.mean(0), x.std(0) + 1e-6
  net = torch.nn.Sequential(torch.nn.Linear(x.shape[1] + 1, 32), torch.nn.ELU(), torch.nn.Linear(32, 32),
                            torch.nn.ELU(), torch.nn.Linear(32, 1))
  opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-3)
  X = torch.tensor(np.concatenate([(x - mu) / sd, a[:, None]], 1), dtype=torch.float32)
  Y = torch.tensor(y, dtype=torch.float32)
  for _ in range(epochs):
    opt.zero_grad()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(net(X).squeeze(-1), Y)
    loss.backward(); opt.step()
  return net, mu, sd


def choose(model, x):
  net, mu, sd = model
  xs = torch.tensor((x - mu) / sd, dtype=torch.float32)
  with torch.no_grad():
    p0 = net(torch.cat([xs, torch.zeros(len(x), 1)], 1)).squeeze(-1)
    p1 = net(torch.cat([xs, torch.ones(len(x), 1)], 1)).squeeze(-1)
  return (p1 > p0).float().numpy()


def value(rule, a, y):
  return float(np.mean(y * (a == rule) / 0.5)), float(np.std(y * (a == rule) / 0.5) / np.sqrt(len(y)))


def main():
  d = np.load(sys.argv[1]); r = d["rows"]
  x, a, y = r[:, :12], r[:, 12], r[:, 14]
  print(f"{len(r)} balls near the middle; run-around share {a.mean():.0%}")
  rules = {"always backhand": np.zeros(len(r)), "always run-around": np.ones(len(r)),
           "run-around under 0.3 m": (x[:, 2] < 0.3).astype(float),
           "run-around under 0.6 m": (x[:, 2] < 0.6).astype(float)}
  rng = np.random.default_rng(0); fold = rng.integers(0, 5, len(r)); mlp = np.zeros(len(r))
  for k in range(5):
    tr, te = fold != k, fold == k
    mlp[te] = choose(fit(x[tr], a[tr], y[tr]), x[te])
  rules["MLP (5-fold)"] = mlp
  for nm, ru in rules.items():
    v, se = value(ru, a, y)
    print(f"  {nm}: landed {v:.1%} +- {se:.1%} (run-around on {ru.mean():.0%})")
  if len(sys.argv) > 2:
    net, mu, sd = fit(x, a, y)
    torch.save({"net": net.state_dict(), "mu": mu, "sd": sd, "feat": list(d["feat"])}, sys.argv[2])
    print(f"saved {sys.argv[2]}")


if __name__ == "__main__":
  main()
