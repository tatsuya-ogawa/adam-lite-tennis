"""The racket's mass drawn per episode, and told to the policy.

ADAPT_RALLY_RACKET_MASS_MIX = "f1,f2,...": at each episode's reset every env draws one of these
fractions of the racket's mass (ADAPT_RALLY_RACKET_MASS, whose inertia scales with it), uniformly
from the list - a value listed twice is drawn twice as often. "0,0.33,0.67,1,1,1" plays the
weightless racket, 0.1, 0.2 and 0.3 kg on 1/6, 1/6, 1/6, 1/2 of the episodes.

ADAPT_RALLY_RACKET_MASS_OBS = 1: the fraction drawn (1 = the full ADAPT_RALLY_RACKET_MASS, 1 too
without the mix) is appended last to the actor and critic observations, after the stroke flag.
The frozen partner and the dual teacher read the stroke flag one column earlier and are given the
observations without it (partner.py, dual_teacher.py). LATENT tools/expand_policy_inputs.py widens
a trained policy with a zero-weight column for it.

A forehand trained up to 0.3 kg in steps (fh rm01..rm03) swung 16% slower at the contact, and back
on the weightless racket it lost its timing (83.3 vs 88.0): it fits one swing to the mass it feels.
With the mass as an input and some weightless episodes kept, one policy can hold both swings.
"""
from __future__ import annotations

import os

import torch

from mjlab.managers.event_manager import requires_model_fields


def mass_obs_on() -> bool:
  return os.environ.get("ADAPT_RALLY_RACKET_MASS_OBS", "0") == "1"


def extra_cols() -> int:
  """Columns appended after the stroke flag in the actor observation."""
  return 1 if mass_obs_on() else 0


def _racket_body(env) -> int:
  st = getattr(env, "_racket_mix_bid", None)
  if st is None:
    import mujoco as _mj
    m = env.sim.mj_model
    st = env._racket_mix_bid = next(
      i for i in range(m.nbody) if (_mj.mj_id2name(m, _mj.mjtObj.mjOBJ_BODY, i) or "").endswith("racket_mass"))
  return st


def racket_frac(env) -> torch.Tensor:
  f = getattr(env, "_racket_frac", None)
  if f is None:
    full = 1.0 if os.environ.get("ADAPT_RALLY_RACKET_MASS") else 0.0
    f = env._racket_frac = torch.full((env.num_envs,), full, device=env.device)
  return f


@requires_model_fields("body_mass", "body_inertia")
def racket_mass_mix(env, env_ids, fracs: tuple[float, ...]) -> None:
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  if len(env_ids) == 0:
    return
  b = _racket_body(env)
  m0 = env.sim.get_default_field("body_mass").reshape(-1, env.sim.mj_model.nbody)[0, b]
  i0 = env.sim.get_default_field("body_inertia").reshape(-1, env.sim.mj_model.nbody, 3)[0, b]
  ft = torch.tensor(fracs, device=env.device, dtype=torch.float32)
  # A racket of exactly zero mass and inertia makes the step diverge at once (the 'diverged' termination on every
  # step): the fh rmmix runs of 2026-12-14 never played their "0" episodes - each ended at its first step and drew
  # again, so they trained on 0.1 / 0.2 / 0.3 kg only. 2% (6 g at 0.3 kg) steps fine and is weightless for the arm.
  f = ft[torch.randint(len(fracs), (len(env_ids),), device=env.device)].clamp(min=0.02)
  env.sim.model.body_mass[env_ids, b] = m0.to(env.device) * f
  env.sim.model.body_inertia[env_ids, b, :] = i0.to(env.device) * f.unsqueeze(-1)
  racket_frac(env)[env_ids] = f


def racket_mass_obs(env) -> torch.Tensor:
  return racket_frac(env).unsqueeze(-1)
