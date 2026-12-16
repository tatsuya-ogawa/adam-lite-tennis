"""Stage 2: distil the motion tracker into a latent action space (LATENT 3.2.2).

The tracker from stage 1 can only follow a reference. To play tennis the robot
needs a space of *plausible* actions that a high-level policy can search, rather
than a reference to copy. So compress the tracker into one: an encoder that sees
where the motion should go next, a decoder that turns a latent code into joint
actions, and - the part that makes the space usable later - a learnable prior
over latents that sees only the robot's own state.

    E(z | s, s_next) = N(mu_e, sigma_e)        posterior: knows the target
    P(z | s)         = N(mu_p(s), sigma_p(s))  prior: knows only the state
    D(a_body | s, z)                           decoder
    L = l1 * ||D(s, z) - a_teacher||^2 + l2 * KL(E || P)

The prior is what the high-level policy will steer, through the Latent Action
Barrier: ``z = mu_p(s) + lam * sigma_p(s) * tanh(a)`` keeps it inside the region
the decoder was trained on, in units of how uncertain the prior itself is, so a
planner cannot ask for a latent that decodes to nonsense.

The racket wrist is deliberately left out. LATENT removes the right wrist from
the tracker's control and perturbs it at random during distillation, so the
decoder learns to hold the rest of the body together whatever the wrist is
doing; the high-level policy then commands that wrist directly, alongside the
latent. Our own measurements say the same thing from the other side - the wrists
are the worst-tracked bodies by a wide margin, 27-37 degrees against the pelvis
at 6 - so handing them to the planner rather than the tracker costs little.

Data comes from DAgger: the student drives, the teacher labels what it would
have done, and the mix moves from teacher to student over the first iterations,
because a student that cannot stand up yet only ever visits the floor.

    adapt/.venv/bin/python tools/train_latent_distill.py \
        --teacher logs/.../model_9000.pt \
        --motion-directory dataset/caltennis_v2_refined \
        --out logs/latent/caltennis
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn

TASK = "Mjlab-ServeTracking-Flat-Unitree-G1-Stage1-RandomDt"

# With ADAPT_GLOBAL_FOOTWORK=1, the actor observation additionally ends in the
# reference anchor displacement in the robot frame (3). With
# ADAPT_FOOTWORK_VELOCITY=1, the target block also contains reference velocity
# (3), while measured base velocity stays on the proprioception side. The
# reference block is a target: the prior and decoder must not see it directly.
# Everything the reference tells the robot about the future has to sit on the
# target side, or the prior would be able to see it and there would be nothing
# for the planner to supply.
CMD_DIM = 29
DT_DIM = 1
GLOBAL_POS_DIM = 3 if os.environ.get("ADAPT_GLOBAL_FOOTWORK") == "1" else 0
GLOBAL_VEL_DIM = 3 if GLOBAL_POS_DIM and os.environ.get("ADAPT_FOOTWORK_VELOCITY") == "1" else 0
RIGHT_WRIST_ACTIONS = (26, 27, 28)


def split_obs(obs) -> tuple[torch.Tensor, torch.Tensor]:
  """(proprioceptive state, motion target) out of the actor's observation.

  The wrapper hands back a TensorDict of observation groups; the actor's is the
  one the tracker was trained on and the only one a deployed robot would have.
  """
  a = obs["actor"] if not torch.is_tensor(obs) else obs
  target_start = a.shape[1] - DT_DIM - GLOBAL_POS_DIM - GLOBAL_VEL_DIM
  state = a[:, CMD_DIM:target_start]
  target = torch.cat([a[:, :CMD_DIM], a[:, target_start:]], dim=1)
  return state, target


def mlp(sizes: tuple[int, ...], out_dim: int) -> nn.Sequential:
  layers: list[nn.Module] = []
  for a, b in zip(sizes[:-1], sizes[1:]):
    layers += [nn.Linear(a, b), nn.ELU()]
  layers.append(nn.Linear(sizes[-1], out_dim))
  return nn.Sequential(*layers)


class Gaussian(nn.Module):
  """An MLP that emits a diagonal Gaussian."""

  def __init__(self, in_dim: int, latent: int, hidden: tuple[int, ...],
               min_std: float = 1e-3, max_std: float = 2.0):
    super().__init__()
    self.net = mlp((in_dim, *hidden), 2 * latent)
    self.latent = latent
    self.min_std, self.max_std = min_std, max_std

  def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mu, log_std = self.net(x).chunk(2, dim=-1)
    std = log_std.clamp(-8.0, 2.0).exp().clamp(self.min_std, self.max_std)
    return mu, std


def kl_normal(mu_q, std_q, mu_p, std_p) -> torch.Tensor:
  var_q, var_p = std_q.pow(2), std_p.pow(2)
  return (
    (std_p / std_q).log() + (var_q + (mu_q - mu_p).pow(2)) / (2 * var_p) - 0.5
  ).sum(-1)


class SmoothNoise:
  """Low-pass filtered noise, as a stand-in for an unknown wrist command.

  White noise on a joint target is not a motion, it is a buzz, and a decoder
  trained against it learns to ignore a disturbance no planner would ever
  produce. Filtering gives something with the timescale of a real wrist turn.
  """

  def __init__(self, shape, device, scale: float, tau: float = 0.15, dt: float = 0.02):
    self.x = torch.zeros(shape, device=device)
    self.alpha = float(dt / max(tau, dt))
    self.scale = scale

  def step(self) -> torch.Tensor:
    self.x += self.alpha * (torch.randn_like(self.x) * self.scale - self.x)
    return self.x

  def reset(self, mask: torch.Tensor) -> None:
    self.x[mask] = 0.0


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--teacher", required=True)
  ap.add_argument("--motion-directory", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--racket-hand", default="right", choices=("left", "right"))
  ap.add_argument("--num-envs", type=int, default=2048)
  ap.add_argument("--latent-dim", type=int, default=32)
  ap.add_argument("--hidden", type=int, nargs="+", default=[512, 256])
  ap.add_argument("--iterations", type=int, default=3000)
  ap.add_argument("--horizon", type=int, default=24, help="Env steps per iteration")
  ap.add_argument("--epochs", type=int, default=4)
  ap.add_argument("--minibatch", type=int, default=16384)
  ap.add_argument("--lr", type=float, default=1e-3)
  ap.add_argument("--kl-weight", type=float, default=1e-2)
  ap.add_argument("--beta-iters", type=int, default=300,
                  help="Iterations over which control passes from teacher to student")
  ap.add_argument("--wrist-noise", type=float, default=0.3,
                  help="Scale of the random racket-wrist command; 0 keeps the teacher's")
  ap.add_argument("--save-interval", type=int, default=200)
  ap.add_argument("--wandb-project", default="", help="Log distillation metrics to W&B")
  ap.add_argument("--wandb-run-name", default="")
  args = ap.parse_args()
  args.global_footwork = GLOBAL_POS_DIM > 0
  args.footwork_velocity = GLOBAL_VEL_DIM > 0

  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.adapt_tennis.config.g1.env_cfgs import apply_racket_hand
  from mjlab.tasks.adapt_tennis.mdp.commands import MotionCommandCfg
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  from mjlab.utils.torch import configure_torch_backends

  configure_torch_backends()
  device = "cuda:0" if torch.cuda.is_available() else "cpu"

  cfg = load_env_cfg(TASK, play=False)
  agent_cfg = load_rl_cfg(TASK)
  apply_racket_hand(cfg, args.racket_hand)
  motion = cfg.commands["motion"]
  assert isinstance(motion, MotionCommandCfg)
  motion.motion_directory = args.motion_directory
  motion.motion_file = ""
  motion.align_heading_to_frame = "first"
  cfg.scene.num_envs = args.num_envs

  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(TASK) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent_cfg), log_dir=None, device=device)
  runner.load(args.teacher, map_location=device)
  teacher = runner.get_inference_policy(device=device)

  obs = wrapped.get_observations()
  state, target = split_obs(obs)
  s_dim, t_dim = state.shape[1], target.shape[1]
  a_dim = env.action_manager.total_action_dim
  body = [i for i in range(a_dim) if i not in RIGHT_WRIST_ACTIONS]
  hidden = tuple(args.hidden)
  print(f"state {s_dim}  target {t_dim}  action {a_dim}  "
        f"latent {args.latent_dim}  decoder outputs {len(body)}")

  prior = Gaussian(s_dim, args.latent_dim, hidden).to(device)
  encoder = Gaussian(s_dim + t_dim, args.latent_dim, hidden).to(device)
  decoder = mlp((s_dim + args.latent_dim, *hidden), len(body)).to(device)
  params = list(prior.parameters()) + list(encoder.parameters()) + list(decoder.parameters())
  opt = torch.optim.AdamW(params, lr=args.lr)

  noise = SmoothNoise((args.num_envs, len(RIGHT_WRIST_ACTIONS)), device,
                      args.wrist_noise, dt=env.step_dt)
  out_dir = Path(args.out)
  out_dir.mkdir(parents=True, exist_ok=True)
  (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
  wandb_run = None
  if args.wandb_project:
    import wandb
    wandb_run = wandb.init(
      project=args.wandb_project,
      name=args.wandb_run_name or out_dir.name,
      config=vars(args),
    )

  wrist_idx = torch.tensor(RIGHT_WRIST_ACTIONS, device=device)
  body_idx = torch.tensor(body, device=device)
  t0 = time.time()

  for it in range(args.iterations):
    # DAgger: hand control over to the student gradually. A student that cannot
    # stand yet would otherwise spend every rollout on the floor, and the teacher
    # would only ever be asked what to do from there.
    beta = max(0.0, 1.0 - it / max(args.beta_iters, 1))
    buf_s, buf_t, buf_a = [], [], []
    for _ in range(args.horizon):
      s, tg = split_obs(obs)
      with torch.no_grad():
        a_teacher = teacher(obs)
        mu_e, std_e = encoder(torch.cat([s, tg], dim=1))
        z = mu_e + std_e * torch.randn_like(std_e)
        a_student = torch.zeros_like(a_teacher)
        a_student[:, body_idx] = decoder(torch.cat([s, z], dim=1))
        a_student[:, wrist_idx] = a_teacher[:, wrist_idx]
      buf_s.append(s)
      buf_t.append(tg)
      buf_a.append(a_teacher)

      use_teacher = (torch.rand(a_teacher.shape[0], 1, device=device) < beta).float()
      act = use_teacher * a_teacher + (1.0 - use_teacher) * a_student
      if args.wrist_noise > 0:
        act = act.clone()
        act[:, wrist_idx] = act[:, wrist_idx] + noise.step()
      obs, _, dones, _ = wrapped.step(act)
      noise.reset(dones.bool())

    s_all = torch.cat(buf_s)
    t_all = torch.cat(buf_t)
    a_all = torch.cat(buf_a)[:, body_idx]
    n = s_all.shape[0]
    stats = torch.zeros(3, device=device)
    for _ in range(args.epochs):
      perm = torch.randperm(n, device=device)
      for k in range(0, n, args.minibatch):
        idx = perm[k : k + args.minibatch]
        s, tg, a = s_all[idx], t_all[idx], a_all[idx]
        mu_e, std_e = encoder(torch.cat([s, tg], dim=1))
        mu_p, std_p = prior(s)
        z = mu_e + std_e * torch.randn_like(std_e)
        pred = decoder(torch.cat([s, z], dim=1))
        l_act = (pred - a).pow(2).mean()
        l_kl = kl_normal(mu_e, std_e, mu_p, std_p).mean()
        loss = l_act + args.kl_weight * l_kl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        stats += torch.stack([l_act.detach(), l_kl.detach(), torch.tensor(1.0, device=device)])

    if it % 10 == 0 or it == args.iterations - 1:
      c = stats[2].clamp(min=1)
      print(f"  it {it:5d}  beta {beta:.2f}  action {stats[0] / c:.5f}  "
            f"KL {stats[1] / c:8.3f}  prior std {std_p.mean().item():.3f}  "
            f"{time.time() - t0:6.0f}s", flush=True)
      if wandb_run is not None:
        wandb_run.log({
          "distill/action_mse": (stats[0] / c).item(),
          "distill/kl": (stats[1] / c).item(),
          "distill/prior_std": std_p.mean().item(),
          "distill/teacher_mix": beta,
          "distill/elapsed_s": time.time() - t0,
        }, step=it + 1)
    if (it + 1) % args.save_interval == 0 or it == args.iterations - 1:
      torch.save(
        {"prior": prior.state_dict(), "encoder": encoder.state_dict(),
         "decoder": decoder.state_dict(), "args": vars(args),
         "dims": {"state": s_dim, "target": t_dim, "action": a_dim, "body": body}},
        out_dir / f"latent_{it + 1}.pt",
      )
  print(f"\nWrote {out_dir}")
  if wandb_run is not None:
    wandb_run.finish()


if __name__ == "__main__":
  main()
