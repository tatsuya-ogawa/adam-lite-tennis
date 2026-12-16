"""How far the goal policy's joint targets (runner.py, while it drives in the rally) lie outside what the
rally's own action term can command: the players' joint ranges (ADAPT_RALLY_JOINT_RANGE, and the core
range where it is on) and the upper body's residual limit (offset +- ADAPT_RALLY_RESIDUAL_LIMIT).
A one-network run+stroke policy (goal_base.py) cannot reproduce the run past these; a dual hand-off
jumps by them. Per joint: share of runner steps outside, median and p90 excess (rad) where outside.

    cd adapt && env $(cat <rally+runner config> | tr "\\n" " ") ADAPT_RALLY_SGS=0 PROBE_STEP=1e7 MUJOCO_GL=egl \\
      uv run python check_runner_clamp.py <rally model.pt> [steps]
"""
import os, sys
from dataclasses import asdict
import numpy as np, torch


def main():
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  from mjlab.tasks.rally import runner as R
  T = "Mjlab-Rally-Flat-Unitree-G1"
  cfg = load_env_cfg(T, play=False); ag = load_rl_cfg(T); cfg.scene.num_envs = 512; cfg.observations["actor"].enable_corruption = False
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0"); w = RslRlVecEnvWrapper(env, clip_actions=ag.clip_actions)
  r = load_runner_cls(T)(w, asdict(ag), log_dir=None, device="cuda:0"); r.load(sys.argv[1], map_location="cuda:0"); pol = r.get_inference_policy(device="cuda:0")
  env.common_step_counter = int(float(os.environ.get("PROBE_STEP", "1e7")))
  term = env.action_manager.get_term("latent")
  names = list(term._target_names)
  rec = []
  orig = R.override

  def patched(env_, term_):
    orig(env_, term_)
    st = env_._runner
    on = st.on
    if not bool(on.any()):
      return
    q = term_._processed_actions
    n = q.shape[1]
    lo = torch.full_like(q, -float("inf")); hi = torch.full_like(q, float("inf"))
    if getattr(term_, "_range_lo", None) is not None:
      lo = term_._range_lo.expand_as(q).clone(); hi = term_._range_hi.expand_as(q).clone()
      if getattr(term_, "_core_on", None) is not None:
        lo = torch.where(term_._core_on, term_._core_lo, lo); hi = torch.where(term_._core_on, term_._core_hi, hi)
    if term_.cfg.residual_limit > 0.0:
      lim = term_._residual_lim()[0]  # action units, per body joint
      sc = term_._scale; off = term_._offset
      sc = sc if torch.is_tensor(sc) else torch.full((n,), float(sc), device=q.device)
      sc = sc.reshape(-1)[-n:] if sc.numel() >= n else sc.expand(n)
      off = off.reshape(-1)[-n:] if torch.is_tensor(off) and off.numel() >= n else torch.as_tensor(off, device=q.device).expand(n)
      bid = term_._body_ids
      leg = torch.tensor([any(k in names[int(i)] for k in ("hip", "knee", "ankle")) for i in bid.tolist()], device=q.device)
      keep = term_._res_keep if term_._res_keep is not None else torch.ones_like(leg)
      direct = leg & (term_.cfg.leg_direct_schedule is not None)
      use = keep & ~direct
      jb = bid[use]
      rlo = off[jb] - lim[use] * sc[jb]; rhi = off[jb] + lim[use] * sc[jb]
      lo[:, jb] = torch.maximum(lo[:, jb], rlo); hi[:, jb] = torch.minimum(hi[:, jb], rhi)
    ex = torch.maximum(lo - q, q - hi).clamp(min=0.0)
    rec.append(ex[on].cpu().numpy())

  R.override = patched
  obs = w.get_observations()
  for _ in range(int(sys.argv[2]) if len(sys.argv) > 2 else 600):
    with torch.no_grad():
      obs, _, _, _ = w.step(pol(obs))
  E = np.concatenate(rec)
  print(f"runner steps {len(E)}; any joint outside {np.mean((E > 1e-4).any(1)):.0%}, outside by > 0.2 rad {np.mean((E > 0.2).any(1)):.0%}")
  for j in np.argsort(-(E > 1e-4).mean(0)):
    o = E[:, j] > 1e-4
    if o.mean() < 0.01:
      continue
    print(f"  {names[j]:28s} outside {o.mean():4.0%}  excess p50 {np.median(E[o, j]):.2f} p90 {np.percentile(E[o, j], 90):.2f} rad")


if __name__ == "__main__":
  main()
