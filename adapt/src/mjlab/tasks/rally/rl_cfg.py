"""PPO for the return task.

The policy acts in a 32-dim latent plus three wrist joints, not in 29 joints, so
it is choosing *what to do* rather than how to move. That shifts the settings:
a smaller network is enough, and the discount has to span a point rather than a
control step - the ball takes about a second to arrive and another second and a
half to land, and a reward for where it lands has to reach back to the swing
that sent it there.
"""

import os


def _n_direct() -> int:
  """Decoder joints the policy drives directly (ADAPT_RALLY_DIRECT_JOINTS), which come out of
  the residual block and into their own."""
  v = os.environ.get("ADAPT_RALLY_DIRECT_JOINTS", "")
  return len([x for x in v.split(",") if x])

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


def rally_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        # The barrier already bounds what a latent can mean, so the policy can
        # start by exploring the whole of it.
        "init_std": 1.0,
        "std_type": "scalar",
        # A floor on the three wrist dimensions, and only on those.
        #
        # They are the ones that swing the racket, and the policy stops
        # exploring them. Measured on the learnt std: the 32 latent dimensions
        # hold 0.47 to 0.58, while the wrist falls to 0.056/0.051/0.066 in one
        # run, 0.014/0.018/0.018 in another and 0.002/0.002/0.003 in a third.
        # At 0.002 the wrist is deterministic and a stroke can never be
        # sampled, let alone learnt.
        #
        # It collapses for a good local reason: moving the wrist takes the
        # racket off the ball and costs the reach and face terms, while a
        # single step of noise almost never produces a return, so shrinking
        # the std is the best available move. Searching the action space says
        # what that forecloses - noise on these three dimensions returns the
        # ball at up to 13 m/s, and noise on the other 32 returns nothing.
        #
        # Off, after measuring what it buys. A floor of 0.35 on the wrist held
        # the exploration open and contact fell from 3.6% to 1.5% with the
        # stance error climbing to 1.70: the racket is noisier for the whole
        # point, and a stroke still does not appear, because per-step
        # independent noise is a poor way to search for a timed sequence. Even
        # the deliberate search found a return in only 4.5% of the contacts it
        # made at its widest setting. The exploration problem is real - the
        # measurements above stand - but the answer to it is a curriculum that
        # makes the stroke easy to stumble into, not louder noise.
        # A floor on the three wrist dimensions, set from a run that worked
        # rather than from a guess.
        #
        # The std on those three collapses whenever most swings miss: 0.077 at
        # 1000 iterations of the continuum, 0.016 at 3500, 0.003 at 4500 -
        # which is no exploration at all, and the outgoing ball speed stopped
        # at 8.1 m/s with the reward flat for a thousand iterations. The run
        # that reached 12.4 m/s and put 46% of its balls over the net held
        # 0.076/0.082/0.063 on the same three, because there contact ran at
        # 80% and wrist variance was nearly always realised rather than
        # wasted on a miss.
        #
        # 0.08 is that run's own value. An earlier attempt used 0.35, which is
        # four times larger, applied before any stroke existed, and it bought
        # a policy that stopped swinging. The number and the moment both
        # matter.
        # 32 latent, 3 wrist, and the 26 residual dimensions when they exist.
        # The length has to track the action, or the distribution refuses to
        # build - which is the right failure, but it has to be fed.
        # ADAPT_RALLY_DIRECT_MIN_STD floors the direct and residual joint dimensions. A forehand whose
        # std had shrunk to 0.01 on some joints sat still for 2000 updates: the KL that sets the
        # adaptive LR grows as 1/std^2, so those few dimensions held the whole network's LR down.
        "min_std": (
          [0.0] * (0 if os.environ.get("ADAPT_RALLY_NO_DECODER", "0") == "1" else 32)
          + [float(os.environ.get("ADAPT_RALLY_WRIST_MIN_STD", "0.0"))] * 3
          + [float(os.environ.get("ADAPT_RALLY_DIRECT_MIN_STD", "0.0"))] * _n_direct()
          + ([float(os.environ.get("ADAPT_RALLY_DIRECT_MIN_STD", "0.0"))] * (26 - _n_direct()) if os.environ.get("ADAPT_RALLY_RESIDUAL_LIMIT") else [])
          + ([0.0] if os.environ.get("ADAPT_RALLY_RUNNER_GATE") else [])
        ),
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(256, 128), activation="elu", obs_normalization=True
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      bound_loss_coef=0,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=5.0e-4,
      schedule="adaptive",
      # A point lasts about 2.5 s, which is 125 steps at 50 Hz; 0.99 gives the
      # landing reward a half-life of 69 steps, enough to reach the swing.
      gamma=float(os.environ.get("ADAPT_RALLY_GAMMA", "0.99")),
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="g1_rally",
    save_interval=500,
    num_steps_per_env=32,
    max_iterations=10_000,
  )
  if os.environ.get("ADAPT_RALLY_AMP", "0") == "1":
    _enable_amp(cfg.algorithm)
    # "amp" is the observation *set* the algorithm asks for; "amp_obs" is the
    # group the environment publishes. Without this the runner cannot find it.
    cfg.obs_groups = dict(cfg.obs_groups)
    cfg.obs_groups["amp"] = ("amp_obs",)
  if os.environ.get("ADAPT_RALLY_GATED", "0") == "1":
    # Two expert actors behind a hard gate on the stroke input (rsl_rl/models/gated_model.py).
    cfg.actor.class_name = "rsl_rl.models.gated_model:GatedExpertsModel"
  if os.environ.get("ADAPT_RALLY_GOAL_BASE") and (not os.environ.get("ADAPT_RALLY_PARTNER")
                                                  or os.environ.get("ADAPT_RALLY_PARTNER_SIDE", "fh") == "bh"):
    # (With ADAPT_RALLY_PARTNER the goal observation is the frozen forehand partner's, not the learner's;
    # with ADAPT_RALLY_PARTNER_SIDE=bh the learner is the forehand policy, grown from the goal policy.)
    # A rally policy grown from a goal policy (rally/goal_base.py): its observation first, then
    # the rally's (the stroke flag stays last for the gate); the goal policy's hidden layers.
    cfg.obs_groups = dict(cfg.obs_groups)
    cfg.obs_groups["actor"] = ("goal_obs", *cfg.obs_groups.get("actor", ("actor",)))
    cfg.actor.hidden_dims = tuple(int(x) for x in os.environ.get("ADAPT_RALLY_ACTOR_HIDDEN", "512,256,128").split(","))
  return cfg


def _enable_amp(alg) -> None:
  """Adversarial motion priors, as a diff against the settings above.

  The reference clips are the ones stage 2 distilled from, and they are clean:
  watched on their own they look like tennis, while the latent policy running
  alone does not - it moves at 1.9x the reference's joint speed. A pose-only
  prior cannot express that difference, which is why the discriminator reads a
  window of consecutive frames rather than a single one.

  The one failure mode worth watching is the discriminator winning. If
  ``amp_policy_pred`` sits at -1 the style reward is a flat zero and there is
  no gradient left; the answer is a smaller discriminator or a lower learning
  rate, not a larger coefficient.
  """
  alg.class_name = "AMPPPO"
  alg.amp_obs_group = "amp_obs"
  # An added bonus, not a fraction, so this is a weight in the same units as
  # the reward terms. It belongs with the small shaping terms rather than with
  # the contact and landing bonuses - the style reward is worth at most 1.0 per
  # step and applies on every step of the swing, while contact pays 2.5 once.
  alg.amp_reward_coef = float(os.environ.get("ADAPT_RALLY_AMP_COEF", "0.3"))
  # Three frames at 50 Hz is 60 ms - enough for speed and jitter to show.
  alg.amp_num_frames = int(os.environ.get("ADAPT_RALLY_AMP_FRAMES", "3"))
  # Both of these hold the discriminator back, and it needs holding back. At
  # 512x256 with a gradient penalty of 10 it went from -0.85 to -0.92 on the
  # policy in 120 iterations while the style reward fell 0.42 -> 0.26. The
  # reward floors at d = -1 and is flat beyond it, so a discriminator that
  # wins leaves the policy with no gradient at all - the failure mode is not
  # a weak signal, it is no signal.
  #
  # It wins easily because the tell is blatant: the distilled latent runs at
  # 1.9x the reference's joint speed, so jitter alone separates the two sets
  # long before the policy can do anything about it.
  alg.amp_grad_pen_coef = float(os.environ.get("ADAPT_RALLY_AMP_GRAD_PEN", "30.0"))
  # The discriminator had been sharing the policy's learning rate, which is
  # itself on an adaptive KL schedule - a rate chosen for the policy, moving
  # for reasons that have nothing to do with the discriminator. A fifth of it,
  # fixed. Shrinking the network bought 300 iterations rather than a halt
  # (-0.79 -> -0.85 instead of -0.85 -> -0.92 in 120), which says the problem
  # is how fast it learns, not how much it can represent.
  alg.amp_learning_rate = float(os.environ.get("ADAPT_RALLY_AMP_LR", "5.0e-5"))
  alg.amp_discriminator_interval = int(
    os.environ.get("ADAPT_RALLY_AMP_INTERVAL", "1")
  )
  alg.amp_lr_ratio = float(os.environ.get("ADAPT_RALLY_AMP_LR_RATIO", "0.1"))
  alg.amp_discriminator_updates = int(os.environ.get("ADAPT_RALLY_AMP_UPDATES", "1"))
  alg.amp_discriminator_batch_size = 4096
  alg.amp_discriminator_hidden_dims = tuple(
    int(x) for x in os.environ.get("ADAPT_RALLY_AMP_DISC_DIMS", "128,64").split(",")
  )
  # Zero: the task reward already reaches the blend. Mixing it in here too
  # would count it twice.
  alg.amp_task_reward_lerp = 0.0
  if os.environ.get("ADAPT_RALLY_AMP_LEGS", "0") == "1":
    # The second discriminator: legs and pelvis (rally_env_cfg, amp_legs_obs).
    alg.amp_legs_obs_group = "amp_legs_obs"
    alg.amp_legs_reward_coef = float(os.environ.get("ADAPT_RALLY_AMP_LEGS_COEF", "0.1"))
    alg.amp_legs_hidden_dims = tuple(
      int(x) for x in os.environ.get("ADAPT_RALLY_AMP_LEGS_DISC_DIMS", "128,64").split(",")
    )
