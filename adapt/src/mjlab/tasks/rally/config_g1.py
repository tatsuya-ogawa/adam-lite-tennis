"""Register the return task."""

import os

from mjlab.managers import RewardTermCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.rally import mdp as rally_mdp
from mjlab.tasks.rally.rally_env_cfg import make_rally_env_cfg
from mjlab.tasks.rally.rl_cfg import rally_ppo_runner_cfg

# Stage 2's decoder and the clips it was distilled from. Both are chosen by the
# caller in practice; these are the defaults that match what stage 2 produced.
LATENT_CHECKPOINT = os.getenv("ADAPT_RALLY_LATENT_CHECKPOINT", "logs/latent/caltennis/latent_3000.pt")
MOTION_DIRECTORY = "dataset/caltennis_v2_refined"

def _env_cfg():
  cfg = make_rally_env_cfg(LATENT_CHECKPOINT, MOTION_DIRECTORY)
  if os.getenv("ADAPT_RALLY_CONTACT_PRACTICE", "0") == "1":
    cfg.commands["rally"].contact_practice = True
  if os.getenv("ADAPT_RALLY_RESIDUAL_LIMIT"):
    cfg.actions["latent"].residual_limit = float(
      os.environ["ADAPT_RALLY_RESIDUAL_LIMIT"]
    )
  if os.getenv("ADAPT_RALLY_LEG_RESIDUAL"):
    cfg.actions["latent"].leg_residual_limit = float(os.environ["ADAPT_RALLY_LEG_RESIDUAL"])
  if os.getenv("ADAPT_RALLY_LEG_DIRECT_SCHEDULE"):
    # "start,end,steps": the share of the leg targets the policy sets directly.
    a_, b_, n_ = os.environ["ADAPT_RALLY_LEG_DIRECT_SCHEDULE"].split(",")
    cfg.actions["latent"].leg_direct_schedule = (float(a_), float(b_), int(n_))
  if os.getenv("ADAPT_RALLY_LEG_RESIDUAL_SCHEDULE"):
    a_, b_, n_ = os.environ["ADAPT_RALLY_LEG_RESIDUAL_SCHEDULE"].split(",")
    cfg.actions["latent"].leg_residual_schedule = (float(a_), float(b_), int(n_))
  if os.getenv("ADAPT_RALLY_STANCE_EARLY"):
    # "scale,until": the standing term's share before `until` seconds from the due moment.
    a_, b_ = os.environ["ADAPT_RALLY_STANCE_EARLY"].split(",")
    cfg.rewards["rally"].params["stance_early_scale"] = float(a_)
    cfg.rewards["rally"].params["stance_early_until"] = float(b_)
  if os.getenv("ADAPT_RALLY_DIFFICULTY"):
    lo, _, hi = os.environ["ADAPT_RALLY_DIFFICULTY"].partition(":")
    cfg.commands["rally"].difficulty = (float(lo), float(hi or lo))
    cfg.commands["rally"].bounce_by = float(
      os.getenv("ADAPT_RALLY_BOUNCE_BY", "0.3")
    )
    cfg.commands["rally"].difficulty_anneal_done = int(
      os.getenv("ADAPT_RALLY_DIFFICULTY_ANNEAL_DONE", "0")
    )
    cfg.commands["rally"].difficulty_anneal_steps = int(
      os.getenv("ADAPT_RALLY_DIFFICULTY_ANNEAL", "0")
    )
    cfg.commands["rally"].difficulty_exponent = float(
      os.getenv("ADAPT_RALLY_DIFFICULTY_EXPONENT", "1.0")
    )
  if os.getenv("ADAPT_RALLY_RACKET_RELATIVE_PRACTICE", "0") == "1":
    cfg.commands["rally"].racket_relative_practice = True
    # How many of the points are the easy ones. 1.0 is practice only, which
    # finds the stroke but asks for no footwork and trains away the
    # interception the policy had.
    cfg.commands["rally"].practice_fraction = float(
      os.getenv("ADAPT_RALLY_PRACTICE_FRACTION", "1.0")
    )
  if os.getenv("ADAPT_RALLY_INTERCEPT_PRACTICE", "0") == "1":
    cfg.commands["rally"].intercept_practice = True
  if os.getenv("ADAPT_RALLY_FEASIBLE_FEED", "0") == "1":
    command = cfg.commands["rally"]
    command.incoming_x = (-9.5, -7.0)
    command.incoming_y = (-1.5, 1.5)
    command.launch_z = (1.5, 1.9)
    command.flight_time = (1.1, 1.4)
  if os.getenv("ADAPT_RALLY_PREDICTIVE_REACH", "0") == "1":
    cfg.rewards["rally"].params.update(
      predictive_reach_weight=0.5, predictive_reach_std=1.0
    )
  if os.getenv("ADAPT_RALLY_APPROACH_V2", "0") == "1":
    cfg.rewards["rally"].params.update(
      reach_far_weight=0.3, reach_mid_weight=0.4, reach_near_weight=0.3
    )
  if os.getenv("ADAPT_RALLY_RESET_YAW"):
    # "lo,hi" in radians; 0 faces the net (+x). Lets the old sideways start be reproduced.
    lo, hi = (float(x) for x in os.environ["ADAPT_RALLY_RESET_YAW"].split(","))
    cfg.events["ready_stance"].params["pose_range"]["yaw"] = (lo, hi)
  if os.getenv("ADAPT_RALLY_FOREHAND", "0") == "1":
    cfg.commands["rally"].forehand_only = True
  if os.getenv("ADAPT_RALLY_FOREHAND_POINT"):
    cfg.commands["rally"].forehand_point = tuple(float(x) for x in os.environ["ADAPT_RALLY_FOREHAND_POINT"].split(","))
  if os.getenv("ADAPT_RALLY_RESET_KEEP_YAW", "0") == "1":
    cfg.events["ready_stance"].params["keep_clip_yaw"] = True
  if os.getenv("ADAPT_RALLY_SWING_TIMED", "0") == "1":
    cfg.commands["rally"].swing_timed = True
  if os.getenv("ADAPT_RALLY_TIME_SCALE"):
    cfg.commands["rally"].time_scale = float(os.environ["ADAPT_RALLY_TIME_SCALE"])
  if os.getenv("ADAPT_RALLY_TIME_SCALE_RANGE"):
    # "lo,hi[,power]": power > 1 leans the draw to lo.
    parts = os.environ["ADAPT_RALLY_TIME_SCALE_RANGE"].split(",")
    cfg.commands["rally"].time_scale_range = (float(parts[0]), float(parts[1]))
    if len(parts) > 2:
      cfg.commands["rally"].time_scale_power = float(parts[2])
  if os.getenv("ADAPT_RALLY_LAND_SIGMA_SCHEDULE"):
    # "start,end,steps" (m): the width of the target-closeness term, narrowing.
    a_, b_, n_ = os.environ["ADAPT_RALLY_LAND_SIGMA_SCHEDULE"].split(",")
    cfg.rewards["rally"].params["land_sigma_schedule"] = (float(a_), float(b_), int(n_))
  if os.getenv("ADAPT_RALLY_LAND_MIX"):
    # "base,accuracy": the landing pays base + accuracy * closeness (default 8 + 4 * closeness).
    a_, b_ = os.environ["ADAPT_RALLY_LAND_MIX"].split(",")
    cfg.rewards["rally"].params["land_mix"] = (float(a_), float(b_))
  if os.getenv("ADAPT_RALLY_INCOMING_SPEED"):
    cfg.commands["rally"].incoming_speed = tuple(float(x) for x in os.environ["ADAPT_RALLY_INCOMING_SPEED"].split(","))
  if os.getenv("ADAPT_RALLY_ANALYTIC_BALL", "0") == "1":
    cfg.commands["rally"].analytic_ball = True
  if os.getenv("ADAPT_RALLY_BOUNCE_TIMED", "0") == "1":
    cfg.commands["rally"].bounce_timed = True
  if os.getenv("ADAPT_RALLY_BOUNCE_PROB"):
    # "start,end,env_steps": the bounced share of timed balls, ramped.
    a, b, c = os.environ["ADAPT_RALLY_BOUNCE_PROB"].split(",")
    cfg.commands["rally"].bounce_prob = (float(a), float(b), int(c))
  if os.getenv("ADAPT_RALLY_BOUNCE_SPEED"):
    cfg.commands["rally"].bounce_incoming_speed = tuple(float(x) for x in os.environ["ADAPT_RALLY_BOUNCE_SPEED"].split(","))
  if os.getenv("ADAPT_RALLY_BOUNCE_DRAG_K"):
    cfg.commands["rally"].bounce_drag_k = float(os.environ["ADAPT_RALLY_BOUNCE_DRAG_K"])
  if os.getenv("ADAPT_RALLY_NUMERIC_PREDICTOR", "0") == "1" or os.getenv("ADAPT_RALLY_OBS_CONTACT", "0") == "1":
    cfg.commands["rally"].numeric_predictor = True
  if os.getenv("ADAPT_RALLY_PHASE_FROM_PREDICTION", "0") == "1":
    cfg.commands["rally"].phase_from_prediction = True
  if os.getenv("ADAPT_RALLY_CONTACT_PLANE", "0") == "1":
    cfg.commands["rally"].contact_plane = True
  if os.getenv("ADAPT_RALLY_CONTACT_APEX_MARGIN"):
    cfg.commands["rally"].contact_apex_margin = float(os.environ["ADAPT_RALLY_CONTACT_APEX_MARGIN"])
  if os.getenv("ADAPT_RALLY_BOUNCE_CONTACT_VZ_SCHEDULE"):
    a, b, c, d = os.environ["ADAPT_RALLY_BOUNCE_CONTACT_VZ_SCHEDULE"].split(",")
    cfg.commands["rally"].bounce_contact_vz_schedule = (float(a), float(b), float(c), int(d))
  if os.getenv("ADAPT_RALLY_BOUNCE_CONTACT_VZ"):
    cfg.commands["rally"].bounce_contact_vz = float(os.environ["ADAPT_RALLY_BOUNCE_CONTACT_VZ"])
  if os.getenv("ADAPT_RALLY_BOUNCE_PLAN_DROP"):
    cfg.commands["rally"].bounce_plan_drop = float(os.environ["ADAPT_RALLY_BOUNCE_PLAN_DROP"])
  if os.getenv("ADAPT_RALLY_BOUNCE_SPIN_DROP"):
    cfg.commands["rally"].bounce_spin_drop = float(os.environ["ADAPT_RALLY_BOUNCE_SPIN_DROP"])
  if os.getenv("ADAPT_RALLY_RESTITUTION"):
    # Court restitution for the feed and the contact predictor; measured 0.81 at the
    # physics rate (tools/probe_ball_bounce.py) against the 0.74 the default assumes.
    cfg.commands["rally"].restitution = float(os.environ["ADAPT_RALLY_RESTITUTION"])
  if os.getenv("ADAPT_RALLY_DRAG_K"):
    cfg.commands["rally"].drag_k = float(os.environ["ADAPT_RALLY_DRAG_K"])
  if os.getenv("ADAPT_RALLY_STANCE_TOL"):
    cfg.rewards["rally"].params["stance_tolerance"] = float(os.environ["ADAPT_RALLY_STANCE_TOL"])
  if os.getenv("ADAPT_RALLY_STANCE_AFTER_CONTACT", "0") == "1":
    cfg.rewards["rally"].params["stance_after_contact"] = True
  if os.getenv("ADAPT_RALLY_SCHEDULE_WEIGHT"):
    cfg.rewards["rally"].params["schedule_weight"] = float(os.environ["ADAPT_RALLY_SCHEDULE_WEIGHT"])
  if os.getenv("ADAPT_RALLY_AIM_ONCE"):
    # One payment on time and on target (mdp.rally_reward, aim_once).
    cfg.rewards["rally"].params["aim_once_weight"] = float(os.environ["ADAPT_RALLY_AIM_ONCE"])
  if os.getenv("ADAPT_RALLY_AIM_ONCE_MISS_SWUNG"):
    # Seconds: a miss is paid on distance if the racket swung within this long before.
    secs = float(os.environ["ADAPT_RALLY_AIM_ONCE_MISS_SWUNG"])
    cfg.rewards["rally"].params["aim_once_miss_swung_steps"] = max(1, min(15, round(secs / 0.02)))
  if os.getenv("ADAPT_RALLY_AIM_ONCE_BALL_REF"):
    cfg.rewards["rally"].params["aim_once_ball_ref"] = float(os.environ["ADAPT_RALLY_AIM_ONCE_BALL_REF"])
  if os.getenv("ADAPT_RALLY_AIM_ONCE_LATE"):
    cfg.rewards["rally"].params["aim_once_late"] = float(os.environ["ADAPT_RALLY_AIM_ONCE_LATE"])
  if os.getenv("ADAPT_RALLY_FORM_SPEED_REF"):
    # Racket speed at the contact past this (m/s) shrinks the landing's payment too.
    cfg.rewards["rally"].params["form_speed_ref"] = float(os.environ["ADAPT_RALLY_FORM_SPEED_REF"])
    cfg.rewards["rally"].params["form_speed_k"] = float(os.environ.get("ADAPT_RALLY_FORM_SPEED_K", "5.6"))
  if os.getenv("ADAPT_RALLY_STYLE_GATE"):
    # The landing's payment times 1 + STYLE_GATE * mean AMP reward over the stroke.
    cfg.rewards["rally"].params["style_gate"] = float(os.environ["ADAPT_RALLY_STYLE_GATE"])
  if os.getenv("ADAPT_RALLY_MIN_PELVIS"):
    # End the episode when the pelvis sinks below this height (m). fell_over waits for 57
    # degrees of tilt; v11a learnt to sit down at 44 and slide to the stance target, its pelvis
    # at 0.22 m at the due moment (standing ~0.75, the players' lowest 0.53).
    from mjlab.envs import mdp as _base_mdp
    from mjlab.managers import TerminationTermCfg as _TT
    cfg.terminations["too_low"] = _TT(func=_base_mdp.root_height_below_minimum,
                                      params={"minimum_height": float(os.environ["ADAPT_RALLY_MIN_PELVIS"])})
  if os.getenv("ADAPT_RALLY_RACKET_FLOOR"):
    # End the episode when the racket head comes within this height (m) of the floor: v13a
    # propped itself on the racket after the stroke. Ends it as a fall does.
    from mjlab.managers import TerminationTermCfg as _TT2
    from mjlab.tasks.rally import mdp as _rmdp
    cfg.terminations["racket_on_floor"] = _TT2(func=_rmdp.racket_on_floor,
                                               params={"height": float(os.environ["ADAPT_RALLY_RACKET_FLOOR"])})
  if os.getenv("ADAPT_RALLY_RACKET_GROUND"):
    # End the episode when the floor pushes on the racket head with more than this force (N):
    # only leaning on it is forbidden, not passing close to the floor.
    from mjlab.managers import TerminationTermCfg as _TT3
    from mjlab.tasks.rally import mdp as _rmdp3
    cfg.terminations["racket_ground"] = _TT3(func=_rmdp3.racket_ground_force,
                                             params={"min_force": float(os.environ["ADAPT_RALLY_RACKET_GROUND"])})
  if os.getenv("ADAPT_RALLY_RACKET_BODY"):
    # End the episode when the racket presses on the robot's head / trunk / free arm with more than
    # this force (N), as RACKET_GROUND does for the floor: on the hardware it would strike itself.
    from mjlab.managers import TerminationTermCfg as _TT4
    from mjlab.tasks.rally import mdp as _rmdp4
    cfg.terminations["racket_body"] = _TT4(func=_rmdp4.racket_body_force,
                                           params={"min_force": float(os.environ["ADAPT_RALLY_RACKET_BODY"])})
  if os.getenv("ADAPT_RALLY_BH_SIDE_MIN"):
    # A backhand contact further right of the pelvis than this (m, left +) is not paid.
    cfg.rewards["rally"].params["bh_side_min"] = float(os.environ["ADAPT_RALLY_BH_SIDE_MIN"])
  if os.getenv("ADAPT_RALLY_STANCE_DUE"):
    # A bonus at the due moment for standing where the player stood (0.3 m scale).
    cfg.rewards["rally"].params["stance_due_bonus"] = float(os.environ["ADAPT_RALLY_STANCE_DUE"])
  if os.getenv("ADAPT_RALLY_HIT_BODY_POINT", "0") == "1":
    cfg.terminations.pop("hit_by_ball", None)
    cfg.terminations["ball_dead"].params["body_ends_point"] = True
  if os.getenv("ADAPT_RALLY_BH_SPEED_BOOST"):
    # "start,end,steps": extra incoming speed for backhand balls (m/s), fading.
    a_, b_, n_ = os.environ["ADAPT_RALLY_BH_SPEED_BOOST"].split(",")
    cfg.commands["rally"].bh_speed_boost = (float(a_), float(b_), int(n_))
  if os.getenv("ADAPT_RALLY_NET_AWARE", "0") == "1":
    # A ball whose arc will not clear the net earns nothing in flight.
    cfg.rewards["rally"].params["net_aware"] = True
    # ADAPT_RALLY_NET_AWARE_FLOOR: the share it keeps instead (0 = nothing).
    cfg.rewards["rally"].params["net_floor"] = float(os.environ.get("ADAPT_RALLY_NET_AWARE_FLOOR", "0"))
  if os.getenv("ADAPT_RALLY_BALLS"):
    # A rally: balls per episode (commands.RallyCommandCfg.rally_balls).
    cfg.commands["rally"].rally_balls = int(os.environ["ADAPT_RALLY_BALLS"])
  if os.getenv("ADAPT_RALLY_EPISODE_S"):
    cfg.episode_length_s = float(os.environ["ADAPT_RALLY_EPISODE_S"])
  if os.getenv("ADAPT_RALLY_RUN_ONLY", "0") == "1":
    # Stage 1 of the footwork: run to the stroke's stance on time, no hitting paid; the ball
    # flies past without ending the episode.
    cfg.rewards["rally"].params["run_only"] = True
    cfg.rewards["rally"].params["run_arrive_bonus"] = float(os.environ.get("ADAPT_RALLY_RUN_ARRIVE", "200"))
    cfg.rewards["rally"].params["run_weight"] = float(os.environ.get("ADAPT_RALLY_RUN_WEIGHT", "10"))
    cfg.terminations.pop("hit_by_ball", None)
  if os.getenv("ADAPT_RALLY_LAND_SCALE"):
    cfg.rewards["rally"].params["landing_scale"] = float(os.environ["ADAPT_RALLY_LAND_SCALE"])
  if os.getenv("ADAPT_RALLY_FORM_K"):
    # Form judged on landings only (rally_reward): the landing's payment x exp(-excess / FORM_K).
    cfg.rewards["rally"].params["form_gate"] = True
    cfg.rewards["rally"].params["form_k"] = float(os.environ["ADAPT_RALLY_FORM_K"])
  if os.getenv("ADAPT_RALLY_FORM_WINDOW"):
    # "a,b" s of the swing clock the form gate averages over (default -0.5,0.2). A later end charges
    # the sudden stop after the contact too (joint acceleration beyond the players', upper-body
    # torque beyond 80% of the rating); the landing (>= ~1 s after the contact) still pays it.
    a, b = (float(x) for x in os.environ["ADAPT_RALLY_FORM_WINDOW"].split(","))
    cfg.rewards["rally"].params["form_window"] = (a, b)
  if os.getenv("ADAPT_RALLY_COST_RAMP"):
    # "start,end" env steps: the acceleration and load costs phase in over this span.
    a, b = (int(x) for x in os.environ["ADAPT_RALLY_COST_RAMP"].split(","))
    for name in ("joint_accel", "upper_body_load"):
      if name in cfg.rewards:
        cfg.rewards[name].params["ramp"] = (a, b)
  if os.getenv("ADAPT_RALLY_LOAD_FREE") and "upper_body_load" in cfg.rewards:
    # The share of each joint's rating that the load cost leaves uncharged.
    cfg.rewards["upper_body_load"].params["free"] = float(os.environ["ADAPT_RALLY_LOAD_FREE"])
  if os.getenv("ADAPT_RALLY_TURN_ONCE"):
    # The pelvis's yaw rate at the first contact, paid once: weight, full at TURN_ONCE_REF rad/s.
    cfg.rewards["rally"].params["turn_once_weight"] = float(os.environ["ADAPT_RALLY_TURN_ONCE"])
    cfg.rewards["rally"].params["turn_once_ref"] = float(os.environ.get("ADAPT_RALLY_TURN_ONCE_REF", "3.0"))
    if os.getenv("ADAPT_RALLY_TURN_ONCE_RACKET_REF"):
      cfg.rewards["rally"].params["turn_once_racket_ref"] = float(os.environ["ADAPT_RALLY_TURN_ONCE_RACKET_REF"])
  if os.getenv("ADAPT_RALLY_PROGRESS_IN_COURT", "0") == "1":
    cfg.rewards["rally"].params["progress_in_court"] = True
  if os.getenv("ADAPT_RALLY_AIM_ONCE_WRIST_REF"):
    # aim_once's speed from the wrist's centre toward the net, full at this (m/s).
    cfg.rewards["rally"].params["aim_once_wrist_ref"] = float(os.environ["ADAPT_RALLY_AIM_ONCE_WRIST_REF"])
  if os.getenv("ADAPT_RALLY_AIM_ONCE_MISS_STD_SCHEDULE"):
    # "start,end,env_steps": the scale a miss is judged on, narrowed over training.
    a, b, c = os.environ["ADAPT_RALLY_AIM_ONCE_MISS_STD_SCHEDULE"].split(",")
    cfg.rewards["rally"].params["aim_once_miss_std_schedule"] = (float(a), float(b), int(c))
  if os.getenv("ADAPT_RALLY_AIM_ONCE_MISS_STD"):
    cfg.rewards["rally"].params["aim_once_miss_std"] = float(os.environ["ADAPT_RALLY_AIM_ONCE_MISS_STD"])
  if os.getenv("ADAPT_RALLY_AIM_ONCE_MISS_SPEED"):
    cfg.rewards["rally"].params["aim_once_miss_speed"] = float(os.environ["ADAPT_RALLY_AIM_ONCE_MISS_SPEED"])
  if os.getenv("ADAPT_RALLY_AIM_ONCE_HIT"):
    cfg.rewards["rally"].params["aim_once_hit_scale"] = float(os.environ["ADAPT_RALLY_AIM_ONCE_HIT"])
  if os.getenv("ADAPT_RALLY_AIM_ONCE_MISS"):
    cfg.rewards["rally"].params["aim_once_miss_scale"] = float(os.environ["ADAPT_RALLY_AIM_ONCE_MISS"])
  if os.getenv("ADAPT_RALLY_REACH_UNTIL_DUE", "0") == "1":
    cfg.rewards["rally"].params["reach_until_due"] = True
  if os.getenv("ADAPT_RALLY_AIM_ONCE_STD"):
    cfg.rewards["rally"].params["aim_once_std"] = float(os.environ["ADAPT_RALLY_AIM_ONCE_STD"])
  if os.getenv("ADAPT_RALLY_REACH_SWING_REF"):
    cfg.rewards["rally"].params["reach_swing_ref"] = float(os.environ["ADAPT_RALLY_REACH_SWING_REF"])
  if os.getenv("ADAPT_RALLY_CONTACT_IMPULSE", "0") == "1":
    # The one-shot contact reward from the ball's change of velocity (mdp.RallyState.update).
    cfg.rewards["rally"].params["contact_impulse"] = True
  if os.getenv("ADAPT_RALLY_IMPULSE_SPEED_REF"):
    cfg.rewards["rally"].params["impulse_speed_ref"] = float(os.environ["ADAPT_RALLY_IMPULSE_SPEED_REF"])
  if os.getenv("ADAPT_RALLY_REACH_NEEDS_SWING", "0") == "1":
    # Racket-on-the-ball terms pay only while it moves toward the net (mdp.rally_reward).
    cfg.rewards["rally"].params["reach_needs_swing"] = True
  if os.getenv("ADAPT_RALLY_CONTACT_ONCE"):
    # Pay the contact once, by the racket's speed toward the net, instead of every step after it.
    cfg.rewards["rally"].params["contact_once_weight"] = float(os.environ["ADAPT_RALLY_CONTACT_ONCE"])
    cfg.rewards["rally"].params["contact_weight"] = 0.0
  if os.getenv("ADAPT_RALLY_JOINT_RANGE"):
    import json
    rng = json.loads(open(os.environ["ADAPT_RALLY_JOINT_RANGE"]).read())
    cfg.actions["latent"].joint_target_range = {k: tuple(v) for k, v in rng["limits"].items()}
  if os.getenv("ADAPT_RALLY_DIRECT_JOINTS"):
    cfg.actions["latent"].direct_joint_names = tuple(x for x in os.environ["ADAPT_RALLY_DIRECT_JOINTS"].split(",") if x)
  if os.getenv("ADAPT_RALLY_JOINT_RANGE_CORE"):
    import json
    core = json.loads(open(os.environ["ADAPT_RALLY_JOINT_RANGE_CORE"]).read())
    cfg.actions["latent"].joint_target_range_core = {k: tuple(v) for k, v in core["limits"].items()}
    a, b, c = os.environ.get("ADAPT_RALLY_CORE_PROB", "0,1,64000").split(",")
    cfg.actions["latent"].core_prob = (float(a), float(b), int(c))
  if os.getenv("ADAPT_RALLY_RESET_MOTIONS"):
    # Reset poses from these clips instead (e.g. the preparation of the judged forehands).
    cfg.events["ready_stance"].params["motion_directory"] = os.environ["ADAPT_RALLY_RESET_MOTIONS"]
  if os.getenv("ADAPT_RALLY_TASK_WEIGHT"):
    # Zero asks what the style reward can build with nothing else pulling.
    cfg.rewards["rally"].weight = float(os.environ["ADAPT_RALLY_TASK_WEIGHT"])
  return cfg


def _runner_cls():
  """AMP needs its own runner: it is what samples the expert windows."""
  if os.getenv("ADAPT_RALLY_AMP", "0") != "1":
    return None
  from rsl_rl.runners.amp_on_policy_runner import AmpOnPolicyRunner

  class RallyAmpRunner(AmpOnPolicyRunner):
    """Keeps the env step counter (which the step-ramped schedules - core_prob, the bounce steepness, the aim miss
    std - read) in the checkpoint. Without it every resume restarted them from their first value.
    ADAPT_RALLY_KEEP_SCHEDULE=1 restores it on load: the saved counter, or for older checkpoints
    iteration x num_steps_per_env. Off by default, so probes and earlier recipes behave as before."""

    def save(self, path, infos=None):
      infos = {**(infos or {}), "env_state": {"common_step_counter": int(self.env.unwrapped.common_step_counter)}}
      if self.cfg.get("upload_model", False):
        super().save(path, infos)
        return
      # OnPolicyRunner.save uploads every checkpoint to the logger (W&B) whatever --agent.upload-model says; mjlab's
      # own runner gates it, this one inherited the ungated save. Keep the file local only.
      upload = self.logger.save_model
      self.logger.save_model = lambda *a, **k: None
      try:
        super().save(path, infos)
      finally:
        self.logger.save_model = upload

    def load(self, path, load_cfg=None, strict=True, map_location=None):
      infos = super().load(path, load_cfg, strict, map_location)
      if os.getenv("ADAPT_RALLY_KEEP_SCHEDULE") == "1" and self.current_learning_iteration > 0:
        st = (infos or {}).get("env_state", {}).get("common_step_counter")
        if st is None:
          st = int(self.current_learning_iteration) * int(self.cfg["num_steps_per_env"])
        self.env.unwrapped.common_step_counter = st
        print(f"[RallyAmpRunner] common_step_counter restored to {st}")
      return infos

  return RallyAmpRunner


register_mjlab_task(
  task_id="Mjlab-Rally-Flat-Unitree-G1",
  env_cfg=_env_cfg(),
  play_env_cfg=_env_cfg(),
  rl_cfg=rally_ppo_runner_cfg(),
  runner_cls=_runner_cls(),
)
