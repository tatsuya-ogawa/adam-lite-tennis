"""Grow a rally checkpoint from a goal policy (ADAPT_RALLY_GOAL_BASE, AdaPT rally/goal_base.py).

Each of the gated experts (forehand, backhand) becomes the goal policy's network: its first layer
widened with zero columns for the rally's own inputs (normalised by the rally expert's statistics),
its head mapped into the rally's action units, so it starts as the goal policy exactly. The map
(per rally action: the goal output it comes from, a scale and an offset) is measured on the rally's
action term in the env (two actions per output, its affine read off) and saved for the dual teacher
(ADAPT_RALLY_DUAL_TEACHER). The actions' std, the critic and the discriminators come from the rally
checkpoint; no optimizer state.

    cd adapt && env $(cat <v51 config>.env | tr "\\n" " ") MUJOCO_GL=egl uv run python make_goal_base_ckpt.py \\
      <rally.pt> <goal.pt> <out.pt> <map.pt>
"""
import os
import sys

import torch


def main():
  if os.environ.get("ADAPT_RALLY_ROBOT", "g1") == "adam":
    from mjlab.asset_zoo.robots.pnd_adam.adam_constants import ADAM_ACTION_SCALE as G1_ACTION_SCALE
  else:
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_ACTION_SCALE
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg
  from mjlab.utils.lab_api.string import resolve_matching_names_values
  rally_pt, goal_pt, out_pt, map_pt = sys.argv[1:5]
  dev = "cuda:0"
  cfg = load_env_cfg("Mjlab-Rally-Flat-Unitree-G1", play=False); cfg.scene.num_envs = 2
  env = ManagerBasedRlEnv(cfg=cfg, device=dev)
  env.common_step_counter = 10 ** 7
  term = env.action_manager.get_term("latent"); robot = env.scene["robot"]
  jn = list(robot.joint_names); names = list(term._target_names); na = env.action_manager.total_action_dim
  ids, _, vals = resolve_matching_names_values(G1_ACTION_SCALE, jn)
  S = torch.ones(len(jn), device=dev); S[ids] = torch.tensor(vals, device=dev)
  default = robot.data.default_joint_pos[0]

  def processed(a):
    term.process_actions(a.view(1, -1).expand(env.num_envs, -1).contiguous())
    return term._processed_actions[0].clone()

  p0 = processed(torch.zeros(na, device=dev)); h = 0.1
  idx = torch.zeros(na, dtype=torch.long); mul = torch.zeros(na); add = torch.zeros(na)
  for i in range(na):
    e = torch.zeros(na, device=dev); e[i] = h
    s = (processed(e) - p0) / h
    k = int(s.abs().argmax()); others = s.abs().clone(); others[k] = 0
    assert float(s[k].abs()) > 1e-6 and float(others.max()) < 1e-6 * max(1.0, float(s[k].abs())), (i, s)
    j = jn.index(names[k])
    idx[i] = j; mul[i] = float(S[j] / s[k]); add[i] = float((default[j] - p0[k]) / s[k])
  # Check: goal outputs g mapped into rally actions give the goal policy's joint targets.
  g = 0.1 * torch.randn(len(jn), device=dev)
  a = g[idx.to(dev)] * mul.to(dev) + add.to(dev)
  q = processed(a); want = (default + S * g)[[jn.index(nm) for nm in names]]
  err = (q - want).abs()
  print("map check: max |rally target - goal target|", float(err.max()), "rad; off:", {names[k]: (round(float(q[k]), 3), round(float(want[k]), 3)) for k in range(len(names)) if float(err[k]) > 1e-4})
  torch.save({"idx": idx, "mul": mul, "add": add}, map_pt)

  load = lambda p: torch.load(p, map_location="cpu", weights_only=False)
  rally, goal = load(rally_pt), load(goal_pt)
  gs, rs = goal["actor_state_dict"], rally["actor_state_dict"]
  lin = sorted(int(k.split(".")[1]) for k in gs if k.startswith("mlp.") and k.endswith(".weight"))
  actor = {}
  if "fore.mean" not in rs:
    # One MLP rally actor (Adam): its normaliser is [goal | rally], the rest the goal network.
    r_mean, r_std = rs["obs_normalizer._mean"].reshape(1, -1), rs["obs_normalizer._std"].reshape(1, -1)
    actor["obs_normalizer._mean"] = torch.cat([gs["obs_normalizer._mean"].reshape(1, -1), r_mean], -1)
    actor["obs_normalizer._std"] = torch.cat([gs["obs_normalizer._std"].reshape(1, -1), r_std], -1)
    actor["obs_normalizer._var"] = actor["obs_normalizer._std"] ** 2
    actor["obs_normalizer.count"] = rs["obs_normalizer.count"].clone()
    for n_, i in enumerate(lin):
      w, b = gs[f"mlp.{i}.weight"].clone(), gs[f"mlp.{i}.bias"].clone()
      if n_ == 0:
        w = torch.cat([w, torch.zeros(w.shape[0], r_mean.shape[1])], -1)
      if n_ == len(lin) - 1:
        w, b = w[idx] * mul.unsqueeze(-1), b[idx] * mul + add
      actor[f"mlp.{i}.weight"], actor[f"mlp.{i}.bias"] = w, b
    actor["distribution.std_param"] = rs["distribution.std_param"].clone()
    print("mlp in", actor["mlp.0.weight"].shape[1], "(goal", gs["mlp.0.weight"].shape[1], "+ rally", r_mean.shape[1], ")")
  for tag in (("fore", "back") if "fore.mean" in rs else ()):
    r_mean, r_std = rs[f"{tag}.mean"].reshape(1, -1), rs[f"{tag}.std"].reshape(1, -1)
    actor[f"{tag}.mean"] = torch.cat([gs["obs_normalizer._mean"].reshape(1, -1), r_mean], -1)
    actor[f"{tag}.std"] = torch.cat([gs["obs_normalizer._std"].reshape(1, -1), r_std], -1)
    for n_, i in enumerate(lin):
      w, b = gs[f"mlp.{i}.weight"].clone(), gs[f"mlp.{i}.bias"].clone()
      if n_ == 0:
        w = torch.cat([w, torch.zeros(w.shape[0], r_mean.shape[1])], -1)
      if n_ == len(lin) - 1:
        w, b = w[idx] * mul.unsqueeze(-1), b[idx] * mul + add
      actor[f"{tag}.mlp.{i}.weight"], actor[f"{tag}.mlp.{i}.bias"] = w, b
    for k, v in rs.items():
      if k.startswith(f"{tag}.distribution."):
        actor[k] = v.clone()
    print(tag, "in", actor[f"{tag}.mlp.0.weight"].shape[1], "(goal", gs["mlp.0.weight"].shape[1], "+ rally", r_mean.shape[1], ")")
  out = {k: v for k, v in rally.items() if k not in ("actor_state_dict", "optimizer_state_dict")}
  out["actor_state_dict"] = actor
  torch.save(out, out_pt)
  print("saved", out_pt, map_pt, "iter", out.get("iter"))


if __name__ == "__main__":
  main()
