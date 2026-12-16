"""The return task: a ball comes over the net and the robot has to put it back.

The policy does not command joints. It commands a point in the latent space
distilled in stage 2 plus the three racket-wrist joints that were deliberately
left out of it, and the frozen decoder turns that into joint targets. So what is
being learnt here is tennis, on top of a movement vocabulary that already knows
how to stand up and swing.

Episodes are one ball: it arrives in about 1.2 s, the return flies for another
1.5, and five seconds covers both with room for the robot to recover its stance
first.
"""

from __future__ import annotations
from mjlab.tennis_paths import DATA

import os

import torch

from dataclasses import dataclass

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as base_mdp
from mjlab.envs.mdp import dr
from mjlab.managers import (
  ActionTermCfg,
  CommandTermCfg,
  EventTermCfg,
  ObservationGroupCfg,
  ObservationTermCfg,
  RewardTermCfg,
  SceneEntityCfg,
  TerminationTermCfg,
)
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_g1_robot_cfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.adapt_tennis.config.g1.env_cfgs import (
  _racket_ground_contact_sensor_cfg,
  _self_collision_sensor_cfg,
)
from mjlab.tasks.rally import amp_obs as rally_amp
from mjlab.tasks.rally import mdp as rally_mdp
from mjlab.tasks.rally.amp_command import (
  PassiveMotionCommandCfg as AmpMotionCommandCfg,
)
from mjlab.tasks.rally.commands import RallyCommandCfg
from mjlab.tasks.rally.latent_action import LatentJointActionCfg
from mjlab.tasks.rally import leg_teacher as _leg_teacher
from mjlab.tasks.rally import runner as _runner
from mjlab.tasks.rally import goal_base as _goal_base
from mjlab.tasks.rally.reset import reset_from_motion
from mjlab.tasks.rally.scene import HALF_LENGTH, RallySceneCfg


def make_rally_env_cfg(
  latent_checkpoint: str,
  motion_directory: str,
  barrier: float = 1.0,
  racket_hand: str = "right",
) -> ManagerBasedRlEnvCfg:
  rally_scene = RallySceneCfg()

  actor_terms = {
    "rally": ObservationTermCfg(
      func=rally_mdp.rally_obs, params={"command_name": "rally"}
    ),
    "projected_gravity": ObservationTermCfg(
      func=base_mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05)
    ),
    "base_ang_vel": ObservationTermCfg(
      func=base_mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
      noise=Unoise(n_min=-0.2, n_max=0.2),
    ),
    "joint_pos": ObservationTermCfg(
      func=base_mdp.joint_pos_rel,
      noise=Unoise(n_min=-0.01, n_max=0.01),
      params={"biased": True},
    ),
    "joint_vel": ObservationTermCfg(
      func=base_mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5)
    ),
    # With the runner's gate (runner.py) the last action shown is the rally's joints only, as before.
    "actions": ObservationTermCfg(func=base_mdp.last_action,
                                  params={"action_name": "latent"} if _runner.GATE else {}),
  }
  # The critic may see what a deployed robot could not: the ball's true state is
  # already in the actor's observation, but its own velocity is not.
  critic_terms = dict(actor_terms)
  critic_terms["base_lin_vel"] = ObservationTermCfg(
    func=base_mdp.builtin_sensor, params={"sensor_name": "robot/imu_lin_vel"}
  )
  for k in ("projected_gravity", "base_ang_vel", "joint_pos", "joint_vel"):
    critic_terms[k] = ObservationTermCfg(
      func=actor_terms[k].func, params=actor_terms[k].params
    )
  if os.environ.get("ADAPT_RALLY_OBS_CONTACT", "0") == "1":
    # Appended last to both groups, so a trained policy's first layer can take them as new
    # zero-weight columns (tools/expand_policy_inputs.py).
    contact_term = ObservationTermCfg(func=rally_mdp.rally_contact_obs, params={"command_name": "rally"})
    actor_terms["contact"] = contact_term
    critic_terms["contact"] = contact_term
  if os.environ.get("ADAPT_RALLY_PACE") and os.environ.get("ADAPT_RALLY_PACE_LAST", "0") != "1":
    # The return's flight time asked for (mdp.rally_pace_obs), before the stroke flag, which the gated
    # experts read last (LATENT tools/make_pace_ckpt.py widens a trained policy).
    pace_term = ObservationTermCfg(func=rally_mdp.rally_pace_obs, params={"command_name": "rally"})
    actor_terms["pace"] = pace_term
    critic_terms["pace"] = pace_term
  if os.environ.get("ADAPT_RALLY_STROKE_OBS", "0") == "1":
    # Forehand or backhand, appended last (tools/expand_policy_inputs.py widens a trained policy).
    stroke_term = ObservationTermCfg(func=rally_mdp.rally_stroke_obs, params={"command_name": "rally"})
    actor_terms["stroke"] = stroke_term
    critic_terms["stroke"] = stroke_term
  if os.environ.get("ADAPT_RALLY_DASH"):
    # Dash drills (dash.py): the clip, for the critic only, appended last
    # (tools/expand_policy_inputs.py widens a trained critic).
    from mjlab.tasks.rally import dash as rally_dash
    critic_terms["dash"] = ObservationTermCfg(func=rally_dash.dash_obs)
  if os.environ.get("ADAPT_RALLY_RACKET_MASS_OBS", "0") == "1":
    # The racket's mass as a fraction of ADAPT_RALLY_RACKET_MASS (racket_mix.py), appended after the stroke flag.
    from mjlab.tasks.rally import racket_mix as _rmix
    actor_terms["racket_mass"] = ObservationTermCfg(func=_rmix.racket_mass_obs)
    critic_terms["racket_mass"] = ObservationTermCfg(func=_rmix.racket_mass_obs)
  if os.environ.get("ADAPT_RALLY_PACE") and os.environ.get("ADAPT_RALLY_PACE_LAST", "0") == "1":
    # ADAPT_RALLY_PACE_LAST=1: the asked pace appended last instead (after the stroke flag and the racket's
    # mass), so a trained policy widens by a trailing column and the partner / teachers drop it like the mass.
    pace_term = ObservationTermCfg(func=rally_mdp.rally_pace_obs, params={"command_name": "rally"})
    actor_terms["pace"] = pace_term
    critic_terms["pace"] = pace_term

  actions: dict[str, ActionTermCfg] = {
    "latent": LatentJointActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=0.5,
      use_default_offset=True,
      latent_checkpoint=latent_checkpoint,
      barrier=barrier,
    )
  }
  if _runner.GATE:
    # ADAPT_RALLY_RUNNER_GATE (runner.py): one more action, last, for when the rally takes over.
    actions["gate"] = _runner.gate_action_cfg()

  # A motion command carried only so the discriminator has reference frames to
  # draw from. Nothing in the task reads it: the rally command still says where
  # to stand and where to hit, and this supplies the expert half of the AMP
  # pair. The clips are the ones stage 2 was distilled over, which is the point
  # - the data is good, and the measurement that sent us here is that the
  # distilled latent moves at 1.9 times the reference's joint speed while
  # reaching only 9% of what a control step can change.
  amp_motion_cfg = AmpMotionCommandCfg(
    entity_name="robot",
    resampling_time_range=(1.0e9, 1.0e9),
    debug_vis=False,
    motion_directory=os.environ.get(
      "ADAPT_RALLY_AMP_MOTIONS",
      str(DATA / "latent_footwork_v1_mixed"),
    ),
    anchor_body_name="pelvis",
    body_names=(
      "pelvis",
      "left_hip_roll_link",
      "left_knee_link",
      "left_ankle_roll_link",
      "right_hip_roll_link",
      "right_knee_link",
      "right_ankle_roll_link",
      "torso_link",
      "left_shoulder_roll_link",
      "left_elbow_link",
      "left_wrist_yaw_link",
      "right_shoulder_roll_link",
      "right_elbow_link",
      "right_wrist_yaw_link",
    ),
  )

  rally_cmd = RallyCommandCfg(debug_vis=True)
  if os.environ.get("ADAPT_RALLY_FEASIBLE_FEED") == "1":
    # The ball the robot can actually get to: landing deep but not at its feet,
    # and within the width it starts in. tools/eval_rally.py --feasible-feed
    # scores this distribution, and until now nothing trained on it - the
    # earlier "feasible" runs set it only at evaluation, so the policy had
    # never seen the balls it was judged on.
    rally_cmd.incoming_x = (-9.5, -7.0)
    rally_cmd.incoming_y = (-1.5, 1.5)
    rally_cmd.launch_z = (1.5, 1.9)
    rally_cmd.flight_time = (1.1, 1.4)
  commands: dict[str, CommandTermCfg] = {"rally": rally_cmd}
  amp_terms: dict[str, ObservationTermCfg] = {}
  if os.environ.get("ADAPT_RALLY_AMP", "0") == "1":
    commands["motion"] = amp_motion_cfg
    # The terms, and their order, have to match what the runner builds for the
    # expert side; it looks them up by name from this group.
    amp_terms = {
      "body_pos_b": ObservationTermCfg(func=rally_amp.body_pos_b),
      "body_ori_b": ObservationTermCfg(func=rally_amp.body_ori_b),
      "body_lin_vel_b": ObservationTermCfg(func=rally_amp.body_lin_vel_b),
      "body_ang_vel_b": ObservationTermCfg(func=rally_amp.body_ang_vel_b),
      "joint_pos": ObservationTermCfg(func=rally_amp.joint_pos),
      "joint_vel": ObservationTermCfg(func=rally_amp.joint_vel),
    }
    if os.environ.get("ADAPT_RALLY_AMP_PARTS", "full") == "upper":
      # The arms and the trunk's turn only. Measured on the references: put back onto the
      # robot's own legs, the swing keeps the motion supportable (4.8% of frames unsupported
      # against 1.8% for motion the robot executed) and the trunk's forward lean breaks it
      # (32.9%) - the references hold +4 to +26 degrees that a G1 foot cannot carry. So the
      # discriminator is not shown the legs or the trunk's pitch and roll at all.
      #
      # Everything is relative to the torso, so the arms carry no trace of how the trunk is
      # leaning. The body velocity terms are dropped: they are each body's world velocity,
      # which carries the running speed of the reference's footwork straight back in. Over a
      # three-frame window the joint velocities and the change in pose show the swing.
      amp_motion_cfg.anchor_body_name = "torso_link"
      amp_motion_cfg.body_names = (
        "torso_link",
        "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
        "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
      )
      amp_motion_cfg.amp_joint_names = (
        "waist_yaw_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
        "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
        "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
      )
      amp_terms = {k: v for k, v in amp_terms.items() if k in ("body_pos_b", "body_ori_b", "joint_pos", "joint_vel")}
    if os.environ.get("ADAPT_RALLY_AMP_PHASE", "0") == "1":
      # Where in the stroke each frame is, in seconds from the contact, on both sides of the
      # pair (the reference windows carry peak_index; the timed feed knows when its ball is
      # due). Lets the discriminator call a stroke half a second early what it is.
      amp_terms["swing_phase"] = ObservationTermCfg(func=rally_amp.swing_phase)
    if os.environ.get("ADAPT_RALLY_STROKE_OBS", "0") == "1":
      # The stroke too, so a backhand is judged against the players' backhands (each reference
      # window carries swing_kind; the policy side reads the ball's).
      amp_terms["stroke"] = ObservationTermCfg(func=rally_amp.stroke)
  amp_legs_terms: dict[str, ObservationTermCfg] = {}
  if os.environ.get("ADAPT_RALLY_AMP", "0") == "1" and os.environ.get("ADAPT_RALLY_AMP_LEGS", "0") == "1":
    # A second discriminator, for the legs and the pelvis, over the same clips (the players'
    # approach steps are in them: pelvis travel 0.66 m at the median in the second before the
    # contact). Kept apart from the upper body's so that legs it can tell from the players' -
    # v9e: feet 61 cm apart with the knees at 37 (players 34 and 36), steps of 0.12 m against
    # 0.54 - do not drag down the score of an arm it cannot. Shown: knees and ankles relative
    # to the pelvis in its heading frame (no lean), the leg joints, the pelvis's horizontal
    # velocity and turn, and the stroke's phase. Not shown: the trunk's lean, or the feet's
    # height above the floor (the retargeted feet sit 1-7 cm off it, differently per clip).
    # ADAPT_RALLY_AMP_LEGS_MOTIONS: comma-separated directories, every .npz in them. The tennis
    # footwork clips (latent_footwork_v1_mixed) hold 367 s of running at 1.5 m/s or more
    # against the swing windows' 25 s; v9f ran with its feet 60 cm apart (players 24-33).
    import glob as _glob
    legs_dirs = [d for d in os.environ.get("ADAPT_RALLY_AMP_LEGS_MOTIONS", "").split(",") if d]
    legs_files = tuple(sorted(f for d in legs_dirs for f in _glob.glob(os.path.join(d, "*.npz"))))
    commands["motion_legs"] = AmpMotionCommandCfg(
      entity_name="robot",
      resampling_time_range=(1.0e9, 1.0e9),
      debug_vis=False,
      motion_directory=amp_motion_cfg.motion_directory,
      motion_files=legs_files,
      anchor_body_name="pelvis",
      body_names=("pelvis", "left_knee_link", "right_knee_link", "left_ankle_roll_link", "right_ankle_roll_link")
      + (("torso_link",) if os.environ.get("ADAPT_RALLY_AMP_LEGS_TORSO", "0") == "1" else ()),
      amp_joint_names=(
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
        "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
        "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
      ),
    )
    lc = {"command_name": "motion_legs"}
    amp_legs_terms = {
      "legs_pos_h": ObservationTermCfg(func=rally_amp.legs_pos_h, params=lc),
      "pelvis_vel_h": ObservationTermCfg(func=rally_amp.pelvis_vel_h, params=lc),
      "joint_pos": ObservationTermCfg(func=rally_amp.joint_pos, params=lc),
      "joint_vel": ObservationTermCfg(func=rally_amp.joint_vel, params=lc),
      "swing_phase": ObservationTermCfg(func=rally_amp.swing_phase),
    }
    if os.environ.get("ADAPT_RALLY_AMP_LEGS_TORSO", "0") == "1":
      # The trunk too: its lean (up axis in the pelvis's heading frame) and, through legs_pos_h,
      # where it sits over the pelvis. Running only, with nothing judging it, v11b leant back
      # 25 degrees where the players lean forward 19-26; hitting, v9h leant forward 44.
      amp_legs_terms["torso_up_h"] = ObservationTermCfg(func=rally_amp.torso_up_h, params=lc)
    if os.environ.get("ADAPT_RALLY_AMP_LEGS_GROUND", "0") == "1":
      # The feet against the floor: each ankle's height and horizontal ground velocity (amp_obs.feet_ground_from), so
      # the discriminator can tell a planted foot from one dragged along the floor (pair with footlock references).
      amp_legs_terms["feet_ground_h"] = ObservationTermCfg(func=rally_amp.feet_ground_h, params=lc)
    if os.environ.get("ADAPT_RALLY_AMP_LEGS_PHASE", "1") == "0":
      # Footwork clips have no contact to count from: the legs are judged as a player's
      # legs, whenever they move.
      del amp_legs_terms["swing_phase"]

  amp_ready_terms: dict[str, ObservationTermCfg] = {}
  if os.environ.get("ADAPT_RALLY_AMP", "0") == "1" and os.environ.get("ADAPT_RALLY_AMP_READY_MOTIONS"):
    # A third discriminator, for the upper body between strokes (amp_ppo.py, the "ready" channel): from
    # ADAPT_RALLY_AMP_READY_AFTER s (0.8) after the contact until the next ball is fed, where the swing
    # discriminator's gate is shut and nothing judged the arms. Left to itself the forehand brought the
    # racket down there, its head 0.06-0.12 m off the floor at the median 1.1 s after the contact (LATENT
    # docs/adam_lite_log.md), where the players hold it up in front at the hand's 0.9-1.1 m. References:
    # the players' poses 1.5-1.0 s before their contact (swing_prep_*: the ready position, before the
    # take-back), the same bodies and joints as the upper-body discriminator, without the phase.
    assert os.environ.get("ADAPT_RALLY_AMP_PARTS") == "upper", "the ready channel is the upper body's"
    import glob as _glob_r
    ready_dirs = [d for d in os.environ["ADAPT_RALLY_AMP_READY_MOTIONS"].split(",") if d]
    ready_files = tuple(sorted(f for d in ready_dirs for f in _glob_r.glob(os.path.join(d, "*.npz"))))
    commands["motion_ready"] = AmpMotionCommandCfg(
      entity_name="robot",
      resampling_time_range=(1.0e9, 1.0e9),
      debug_vis=False,
      motion_directory=amp_motion_cfg.motion_directory,
      motion_files=ready_files,
      anchor_body_name=amp_motion_cfg.anchor_body_name,
      body_names=amp_motion_cfg.body_names,
      # ADAPT_RALLY_AMP_READY_WAIST=1: the waist's pitch and roll too. Everything else here is relative to the
      # torso, so how the trunk bends over the pelvis was judged by nothing: the backhand far7fl bent its waist
      # 22 degrees back about 1 s after the contact (the players 11 forward; LATENT docs/adam_lite_log.md).
      amp_joint_names=tuple(amp_motion_cfg.amp_joint_names)
      + (("waist_roll_joint", "waist_pitch_joint") if os.environ.get("ADAPT_RALLY_AMP_READY_WAIST", "0") == "1" else ()),
    )
    rc = {"command_name": "motion_ready"}
    amp_ready_terms = {
      "body_pos_b": ObservationTermCfg(func=rally_amp.body_pos_b, params=rc),
      "body_ori_b": ObservationTermCfg(func=rally_amp.body_ori_b, params=rc),
      "joint_pos": ObservationTermCfg(func=rally_amp.joint_pos, params=rc),
      "joint_vel": ObservationTermCfg(func=rally_amp.joint_vel, params=rc),
    }
    if os.environ.get("ADAPT_RALLY_AMP_READY_TILT", "0") == "1":
      # ADAPT_RALLY_AMP_READY_TILT=1: gravity in the torso's frame too - how far the whole trunk leans. The
      # rest is relative to the torso, so the trunk leaning back over the pelvis was judged by nothing: the
      # backhand keep went 20 deg back (p50, 47% past 20) about 1 s after the contact, on easy balls as on far
      # ones (correlation with the distance moved +0.06; LATENT docs/adam_lite_log.md).
      amp_ready_terms["tilt"] = ObservationTermCfg(func=rally_amp.pelvis_tilt, params=rc)

  rewards: dict[str, RewardTermCfg] = {
    "rally": RewardTermCfg(
      func=rally_mdp.rally_reward,
      weight=1.0,
      params={
        "command_name": "rally",
        # Being at the contact point is worth nothing an instant too early or
        # too late. Judge the distance against the time left: the policy was
        # early 45% of the time and late 46%, and its closest approach was
        # 1.43 m apart in space-time against 0.53 m if the two were allowed to
        # happen at different moments. It was visiting the right place.
        #
        # The width is read off the states actually visited. The speed the
        # robot would need to still make it has a median of 2.83 m/s and a p10
        # of 1.52, and 2.41 m/s sustained is already on record in the refined
        # clips. At speed=2.0/std=1.0 the p10 state earns 0.001 - the same
        # saturation that cost stage 1 ten thousand iterations - and at
        # speed=4.0 even a hopeless 5 m/s still earns 0.44. At 3.0/0.5 the
        # median earns 0.64, the p10 state 0.23, and what cannot be reached
        # falls below 0.1.
        # The face, judged separately across and through. 17 cm through is a
        # certain miss where contact needs 6, and the policy that does make
        # contact sits at 3.5. Widths are read off the states visited within a
        # metre of the ball (in-plane median 0.48, normal 0.39): at 0.30/0.12
        # the median earns 0.000, which is the saturation that cost stage 1 ten
        # thousand iterations, and at 0.60/0.25 it earns 0.034, the p90 state
        # 0.50, and the alignment that hits 0.98. The 2.4x ratio between the
        # two widths is the ratio of the contact geometry itself, 0.15 to 0.06.
        # Set from the visited distribution, not from the contact geometry.
        # Fixing the axes was right; re-deriving the widths from the tolerances
        # they imply was not. Inside the 1 m gate the ball sits 0.598 m across
        # the face and 0.386 m through it at the median, so 0.25/0.08 pays
        # 0.000 at p10, p50 and p90 alike - mean 0.0034, which came to 0.2% of
        # the policy's reward. The term that most directly measures whether a
        # contact will happen was switched off. At 0.60/0.35 it pays
        # 0.006/0.064/0.453.
        # Tightened from the default 0.3 against the errors the policy actually
        # sits at. At difficulty 1 it ends 0.75 m from the commanded stance,
        # and at 0.3 that still pays 0.84 of the maximum - 0.98 at 0.25 m, 0.74
        # at a full metre. The term was flat across the entire range that
        # matters, so a 0.75 m error was free and the policy took it: it moves
        # in the right direction and overshoots by about 0.4 m in each axis,
        # travelling at 1.32 m/s where 0.27 would do. At 1.5 the same 0.75 m
        # pays 0.43 and a quarter-metre error pays 0.91.
        #
        # The same mistake as the face term, pointing the other way: that one
        # was too narrow to pay anything, this one too wide to mean anything.
        # Widths follow the policy, not the other way round. 0.3 was flat at
        # the errors it made then; 1.5 fitted those, and once it improved to
        # 0.22 m at the median, 1.5 pays 0.93 - flat again. At 3.0 the same
        # distribution pays 0.50/0.87/0.98. This wants re-measuring whenever
        # the policy moves, which is the third time it has.
        "stance_std": 3.0,
        "face_weight": 0.4,
        "face_in_plane_std": 0.60,
        "face_normal_std": 0.35,
        "schedule_weight": 0.5,
        "schedule_speed": 3.0,
        "schedule_std": 0.5,
        # Hitting, as opposed to being in the way of the ball. Inside the
        # stroke gate the racket travels toward the target at -1.03 m/s, and
        # is moving forward at all in 21% of contacts. Measured on visited
        # states the sigmoid pays 0.17/0.37/0.57 of its range at p10/p50/p90,
        # so there is slope where the policy stands rather than a floor.
        #
        # Aim is kept small on purpose: the face normal already has a median
        # dot product of 0.84 with the target direction, so weight here would
        # mostly raise the pre-contact ceiling for behaviour already in hand,
        # and the ceiling is what contact has to beat.
        # Both off. They are implemented and measured, and both runs that
        # carried them regressed - contact 7.9% -> 2.8%, stance error 0.69 ->
        # 1.83 - while the run without them is still the best. The wrist gain
        # is a different kind of change: the action-space search showed the
        # stroke sits eight standard deviations away without it, which no
        # shaping can reach. Put the stroke within reach first, with the reward
        # that was working, and only then ask whether it needs shaping.
        "swing_weight": 0.0,
        "swing_speed": 4.0,
        "aim_weight": 0.0,
        "stroke_gate_m": 0.6,
        # Has to clear the pre-contact ceiling, or making contact is a pay cut
        # and the policy declines it (it did: 16.0% -> 1.9%). The ceiling is
        # The pre-contact ceiling is 2.0 (stance 0.1, reach 1.0, face 0.4,
        # schedule 0.5), so 2.5 still makes a touch worth having. It was 4.5,
        # which cleared the ceiling and then swamped everything above it: a
        # graze paid 6.2 and a return that lands in paid 8.0, so the shot was
        # worth a quarter of what one more contact was. With the shot terms
        # raised, a graze pays 2.6 and a return that lands in pays 16.5.
        "contact_weight": 2.5,
        # Off while the stroke is rebuilt, annealed back in by the training
        # script once the ball leaves fast enough for a target to mean
        # anything. Measured at 8.5 m of error, it paid zero everywhere.
        "aim_reward_weight": float(
          os.environ.get("ADAPT_RALLY_AIM_WEIGHT", "0.0")
        ),
        "forward_speed_ref": 10.0,
      },
    ),
    # The latent space already encodes what a plausible motion looks like, so
    # the only regularisation left is on how fast the planner may change its
    # mind - a latent that jumps every step decodes to a twitch. It has to stay
    # small: over 35 action dimensions at unit exploration noise this term is
    # large by construction, and at -0.02 it came out twenty times the task
    # reward, which pays the policy to freeze rather than to play.
    # ADAPT_RALLY_ACTION_RATE overrides the weight (a trained policy's noise is far smaller).
    "action_rate": RewardTermCfg(func=base_mdp.action_rate_l2,
                                 weight=float(os.environ.get("ADAPT_RALLY_ACTION_RATE", "-0.0005"))),
    # Falling has never cost anything. It was wired in behind an environment
    # variable that none of these runs set, and it did not show while the
    # policy had no reason to over-reach: falls sat at 0.3 to 1.8%. The moment
    # the shot started paying, the policy began buying it with its balance -
    # falls went 1.6% -> 11.6% in training and 19.2% in evaluation while the
    # reward climbed 0.21 -> 0.89. It was trading exactly what it was allowed
    # to trade.
    #
    # Sized from the trade the policy actually faces, after -150 bought a
    # policy that stopped playing: falls 0.0%, but the ball left the racket at
    # -0.45 m/s and nothing crossed the net in 6000 iterations. That is the
    # cheap way to satisfy this term, written down before the run and then
    # observed.
    #
    # The trade, measured: swinging takes the landing rate from 0.0% to 8.4%
    # and the fall rate from 0.0% to 19.2%, and a point that ends in the far
    # court is worth about 7.3. So a fall is worth exactly 7.3 * 0.084 / 0.192
    # = 3.19 at indifference. Rewards are scaled by the 0.02 s control step,
    # so -150 put it at 3.00 - a 6% margin, which is no margin at all once the
    # local gradient near the safe policy is taken into account.
    #
    # -50 is 1.00 once, leaving aggression worth +0.42 against standing still.
    #
    # It collapsed anyway, exactly as -150 had: contact 34%, the ball leaving
    # at -0.66 m/s, nothing over the net. So the arithmetic above answers the
    # wrong question. The size is not what matters; when the term applies is.
    #
    # The run without it learnt in this order - 7.0% contact at 500 iterations
    # and 5.95 m/s, 7.9% and 9.02 at 1000, 40.6% and 9.06 at 1500, 55.1% and
    # 10.05 at 2000. The swing comes first and the accuracy follows it. With a
    # penalty live from the start, the early attempts at swinging are punished
    # for falling before they are ever paid for returning, so the policy does
    # not enter that region, and no constant fixes an ordering problem.
    #
    # So this term wants two stages: train it off until the stroke exists, then
    # resume with it on. That is a training recipe, not a config value:
    #
    #   uv run train ... --agent.run_name <second stage> --agent.resume True \
    #     --agent.load-run <first stage> --agent.load-checkpoint model_2500.pt
    #
    # Watch both numbers: a fall rate that stays high means raise it, a ball
    # that stops crossing the net means it is too high again.
    #
    # Once the second stage is running, cross-tabulating the two settles how
    # hard to push. Measured on the resumed policy at 3500 iterations, over
    # 1636 points: of the 204 it returned into the court, none fell over; of
    # the 749 where it never touched the ball at all, 38.2% did. 91.4% of the
    # falls are on points it never reached. The fall is not part of the shot -
    # it is the robot committing to a ball it cannot get to - so suppressing
    # it is close to free in returns, and the second stage can carry a much
    # larger weight than the first could.
    "fall_penalty": RewardTermCfg(
      func=rally_mdp.fall_penalty,
      weight=float(os.environ.get("ADAPT_RALLY_FALL_PENALTY", "0.0")),
    ),
    # A thin charge for working the upper body hard, counted as a fraction of
    # what each joint is rated for rather than in newton-metres. At contact the
    # right wrist yaw sits at 1.00 of its rating while the shoulders sit at
    # 0.20 to 0.28 - the load is on the weakest joint and the strength is idle,
    # and normalising is what lets the reward say so.
    #
    # Sized from what it costs rather than chosen: the sum runs 1.58 per step
    # against a task reward of 2.27, so -0.05 takes 3.5%. Thin on purpose. The
    # cheapest way to satisfy it is to stop moving, which is the trap the fall
    # penalty fell into twice; what stops it here is the curriculum, where
    # standing still fails the task outright.
    "upper_body_load": RewardTermCfg(
      func=rally_mdp.upper_body_load,
      weight=float(os.environ.get("ADAPT_RALLY_LOAD_PENALTY", "0.0")),
    ),
  }
  if float(os.environ.get("ADAPT_RALLY_ACCEL_COST", "0")) != 0.0:
    # Angular acceleration beyond a player's (weight negative).
    rewards["joint_accel"] = RewardTermCfg(
      func=rally_mdp.joint_accel_excess,
      weight=float(os.environ["ADAPT_RALLY_ACCEL_COST"]),
      params={"ref": os.environ.get("ADAPT_RALLY_ACCEL_REF",
                                    str(DATA / "swings/joint_accel_ref_v1.json"))},
    )
  if float(os.environ.get("ADAPT_RALLY_RUN_FWD", "0")) != 0.0:
    # Temporary shaping toward running forward on the way to the ball: full for
    # ADAPT_RALLY_RUN_FWD_HOLD env steps, then fading out over ADAPT_RALLY_RUN_FWD_ANNEAL (24 per iteration).
    rewards["run_forward"] = RewardTermCfg(
      func=rally_mdp.forward_run_bonus, weight=float(os.environ["ADAPT_RALLY_RUN_FWD"]),
      params={"anneal_steps": int(os.environ.get("ADAPT_RALLY_RUN_FWD_ANNEAL", "0")),
              "hold_steps": int(os.environ.get("ADAPT_RALLY_RUN_FWD_HOLD", "0"))})
  if float(os.environ.get("ADAPT_RALLY_BH_CROUCH", "0")) != 0.0:
    # A bonus at each backhand contact for meeting it crouched (pelvis 0.66 -> 0.56 m).
    rewards["bh_crouch"] = RewardTermCfg(func=rally_mdp.backhand_crouch, weight=float(os.environ["ADAPT_RALLY_BH_CROUCH"]))
  if float(os.environ.get("ADAPT_RALLY_TORSO_POSTURE", "0")) != 0.0:
    # The torso's lean kept inside the players' band (weight positive).
    rewards["torso_posture"] = RewardTermCfg(
      func=rally_mdp.torso_posture, weight=float(os.environ["ADAPT_RALLY_TORSO_POSTURE"]),
      params={"ref": os.environ.get("ADAPT_RALLY_TORSO_REF",
                                    str(DATA / "swings/torso_lean_ref_v1.json")),
              # ADAPT_RALLY_TORSO_AFTER_MAX = degrees: the lean's ceiling from +0.15 to +0.8 s after contact.
              "after_max_deg": (float(os.environ["ADAPT_RALLY_TORSO_AFTER_MAX"])
                                if os.getenv("ADAPT_RALLY_TORSO_AFTER_MAX") else None)})
  gait_sensors = ()
  if os.getenv("ADAPT_RALLY_GAIT_AIR"):
    # ADAPT_RALLY_GAIT_AIR = "t0,weight": at each foot's touchdown, minus (t0 - the air time it just
    # had) when shorter, in seconds. v41a went 10.7 steps a second at 1.3-1.8 m/s, 0.14 m each
    # (players 2.4-3.3 and 0.45-0.62; tools/probe_gait.py), and the legs' discriminator at 0.2
    # instead of 0.05 moved that to 9.7 in 1000 iterations. Not used yet: the sensor sees v41a's
    # feet touch down 16.6 times a second with 15 ms in the air at the median - the soles chatter -
    # so as it stands it would mostly pay for the chatter and reward sliding the feet.
    t0_, w_ = (float(x) for x in os.environ["ADAPT_RALLY_GAIT_AIR"].split(","))
    gait_sensors = (ContactSensorCfg(
      name="feet_ground",
      primary=ContactMatch(mode="subtree", pattern=r"^(left|right)_ankle_roll_link$", entity="robot"),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found",), reduce="none", num_slots=1, track_air_time=True),)
    rewards["gait_air"] = RewardTermCfg(func=rally_mdp.gait_short_steps, weight=w_, params={"t0": t0_})
  if os.environ.get("ADAPT_RALLY_DASH"):
    # ADAPT_RALLY_DASH_WEIGHT: dash_track's weight (scaled by dt; 5.0 is up to 0.1 a step, about the
    # legs AMP reward's size at coefficient 0.2).
    from mjlab.tasks.rally import dash as rally_dash
    rewards["dash_track"] = RewardTermCfg(func=rally_dash.dash_track,
                                          weight=float(os.environ.get("ADAPT_RALLY_DASH_WEIGHT", "5.0")))
    if rally_dash.turn_cfg() is not None:
      rewards["turn_drill"] = RewardTermCfg(func=rally_dash.turn_drill, weight=rally_dash.turn_cfg()["weight"])
  if os.getenv("ADAPT_RALLY_STRIDE"):
    # ADAPT_RALLY_STRIDE = "weight[,l0,l_cap,min_air,v_min]": while running, each real touchdown pays weight x (step - l0) m
    # (mdp.gait_long_strides; pay only, chatter ignored). Shares the feet_ground sensor with GAIT_AIR.
    sv = [float(x) for x in os.environ["ADAPT_RALLY_STRIDE"].split(",")]
    sk = dict(zip(("l0", "l_cap", "min_air", "v_min"), sv[1:]))
    if not gait_sensors:
      gait_sensors = (ContactSensorCfg(
        name="feet_ground",
        primary=ContactMatch(mode="subtree", pattern=r"^(left|right)_ankle_roll_link$", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",), reduce="none", num_slots=1, track_air_time=True),)
    rewards["stride"] = RewardTermCfg(func=rally_mdp.gait_long_strides, weight=sv[0], params=sk)
  if os.getenv("ADAPT_RALLY_FOOT_SLIP"):
    # ADAPT_RALLY_FOOT_SLIP = "weight[,v0,v_min]": minus the down foot's sole sliding speed (m/s beyond v0, both feet
    # summed; mdp.gait_foot_slip returns the cost as a negative number, so weight > 0). Shares the feet_ground sensor.
    fv = [float(x) for x in os.environ["ADAPT_RALLY_FOOT_SLIP"].split(",")]
    if not gait_sensors:
      gait_sensors = (ContactSensorCfg(
        name="feet_ground",
        primary=ContactMatch(mode="subtree", pattern=r"^(left|right)_ankle_roll_link$", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",), reduce="none", num_slots=1, track_air_time=True),)
    rewards["foot_slip"] = RewardTermCfg(func=rally_mdp.gait_foot_slip, weight=fv[0],
                                         params=dict(zip(("v0", "v_min"), fv[1:])))
  if os.getenv("ADAPT_RALLY_LEG_ACTION_RATE"):
    # ADAPT_RALLY_LEG_ACTION_RATE = weight: minus the squared step-to-step change of the hip / knee / ankle actions
    # (on top of "action_rate" over all of them). Before a fall the legs' commands jump 1.7x as much as on the other
    # points 0.9-0.5 s ahead (0.81 vs 0.49 peak mean |change|, LATENT tools/fall_torque.py) - the "knee gives way"
    # and the slipping sole the falls show.
    def _leg_action_rate(env):
      # on the joint position targets the action term sends (latent decoder + residuals), hip / knee / ankle only
      term_ = env.action_manager.get_term(env.action_manager.active_terms[0])
      cols_ = getattr(env, "_leg_target_cols", None)
      if cols_ is None:
        cols_ = [i for i, n in enumerate(term_._target_names) if any(t in n for t in ("hip", "knee", "ankle"))]
        env._leg_target_cols = cols_
      q_ = term_._processed_actions[:, cols_].clone()
      prev_ = getattr(env, "_leg_target_prev", None)
      env._leg_target_prev = q_
      if prev_ is None:
        return torch.zeros(env.num_envs, device=env.device)
      d_ = torch.sum(torch.square(q_ - prev_), dim=1)
      return torch.where(env.episode_length_buf > 1, d_, torch.zeros_like(d_))

    rewards["leg_action_rate"] = RewardTermCfg(func=_leg_action_rate, weight=-float(os.environ["ADAPT_RALLY_LEG_ACTION_RATE"]))
  if os.getenv("ADAPT_RALLY_BRAKE_WIDE"):
    # ADAPT_RALLY_BRAKE_WIDE = "weight,t_hi,w0,w1": in the last t_hi s before an incoming ball's contact, paid for the
    # ankles' horizontal distance (0 at w0, 1 at w1 and beyond, per step). FH 26998's rally falls (LATENT
    # tools/travel_falls.py) stand 0.52-0.64 m apart in their last 0.9 s with the capture point 0.2-0.8 m outside
    # the feet, while the points it reaches stand 0.98 m apart 0.2 s before contact: a reason to set the feet wide
    # before the stroke, not only at it.
    bw_ = [float(x) for x in os.environ["ADAPT_RALLY_BRAKE_WIDE"].split(",")]

    def _brake_wide(env, t_hi: float = 0.6, w0: float = 0.6, w1: float = 0.9):
      robot_ = env.scene["robot"]
      ids_ = getattr(env, "_brake_wide_ids", None)
      if ids_ is None:
        bn_ = robot_.body_names
        ids_ = env._brake_wide_ids = [bn_.index("left_ankle_roll_link"), bn_.index("right_ankle_roll_link")]
      p_ = robot_.data.body_link_pos_w[:, ids_, :2]
      d_ = (p_[:, 0] - p_[:, 1]).norm(dim=-1)
      cmd_ = env.command_manager.get_term("rally"); t_ = cmd_.time_to_contact
      on_ = (t_ < cmd_.cfg.max_time_to_contact - 1e-3) & (t_ <= t_hi)
      return ((d_ - w0) / (w1 - w0)).clamp(0.0, 1.0) * on_.float()

    rewards["brake_wide"] = RewardTermCfg(func=_brake_wide, weight=bw_[0],
                                          params=dict(zip(("t_hi", "w0", "w1"), bw_[1:])))
  if os.getenv("ADAPT_RALLY_KNOCK_KNEE"):
    # ADAPT_RALLY_KNOCK_KNEE = "weight[,margin,v_min]": minus the ankles' side-to-side spread beyond the knees' + margin, per
    # 10 cm (pelvis frame; mdp.gait_knock_knee returns the cost as a negative number, so weight > 0). v_min >= 0 charges
    # only while running; default always.
    kv = [float(x) for x in os.environ["ADAPT_RALLY_KNOCK_KNEE"].split(",")]
    rewards["knock_knee"] = RewardTermCfg(func=rally_mdp.gait_knock_knee, weight=kv[0],
                                          params=dict(zip(("margin", "v_min"), kv[1:])))
  if os.getenv("ADAPT_RALLY_TOE_OUT"):
    # ADAPT_RALLY_TOE_OUT = "weight[,w_lo,w_hi,deg_hi]": minus each foot's toe-out shortfall against a target that grows
    # with the ankles' side-to-side width (0 deg at w_lo, deg_hi at w_hi), per 10 deg (mdp.gait_toe_out returns the cost
    # as a negative number, so weight > 0). The G1 has no ankle yaw: toes out turn the knees out with them.
    kv = [float(x) for x in os.environ["ADAPT_RALLY_TOE_OUT"].split(",")]
    rewards["toe_out"] = RewardTermCfg(func=rally_mdp.gait_toe_out, weight=kv[0],
                                       params=dict(zip(("w_lo", "w_hi", "deg_hi"), kv[1:])))
  if os.getenv("ADAPT_RALLY_GAIT_WIDTH"):
    # ADAPT_RALLY_GAIT_WIDTH = "w0,weight": minus the ankles' horizontal distance beyond w0, per 10
    # cm. v41a's were 0.63 m apart with the knees at 0.41 (players 0.39-0.48 and 5 cm in from them).
    w0_, w_ = (float(x) for x in os.environ["ADAPT_RALLY_GAIT_WIDTH"].split(","))
    rewards["gait_width"] = RewardTermCfg(func=rally_mdp.gait_wide_feet, weight=w_, params={"w0": w0_})
  if os.getenv("ADAPT_RALLY_FALL_BAND"):
    # ADAPT_RALLY_FALL_BAND = "z_soft,z_hard,deg_soft,deg_hard,weight": with the ends moved out to
    # z_hard / deg_hard (MIN_PELVIS, FELL_ANGLE), a charge per second for how deep the pelvis is
    # into the band between them (0 at soft, 1 at hard; the larger of height and tilt; weight < 0).
    zs, zh, ds, dh, wb = (float(v) for v in os.environ["ADAPT_RALLY_FALL_BAND"].split(","))
    rewards["fall_band"] = RewardTermCfg(func=rally_mdp.fall_band, weight=wb,
                                         params={"z_soft": zs, "z_hard": zh, "deg_soft": ds, "deg_hard": dh})
  if float(os.environ.get("ADAPT_RALLY_FOOT_RHYTHM", "0")) != 0.0:
    # The feet's rhythm over the last second against the players' (1 - TV distance of the
    # frequency-band shares), paid in the second before the contact.
    rewards["foot_rhythm"] = RewardTermCfg(
      func=rally_mdp.foot_rhythm, weight=float(os.environ["ADAPT_RALLY_FOOT_RHYTHM"]),
      params={"ref": os.environ.get("ADAPT_RALLY_FOOT_RHYTHM_REF",
                                    str(DATA / "swings/foot_rhythm_ref_v1.json")),
              "still_energy": (float(os.environ["ADAPT_RALLY_FOOT_RHYTHM_STILL"])
                               if os.getenv("ADAPT_RALLY_FOOT_RHYTHM_STILL") else None)})
  if os.getenv("ADAPT_RALLY_ANKLE_STOP"):
    # ADAPT_RALLY_ANKLE_STOP = "weight[,margin]": the ankle roll joints' depth into the last margin rad
    # before their stops (mdp.ankle_roll_stop; weight negative).
    as_ = [float(x) for x in os.environ["ADAPT_RALLY_ANKLE_STOP"].split(",")]
    rewards["ankle_stop"] = RewardTermCfg(func=rally_mdp.ankle_roll_stop, weight=as_[0],
                                          params={"margin": as_[1] if len(as_) > 1 else 0.05})
  if float(os.environ.get("ADAPT_RALLY_LEG_RATE", "0")) != 0.0:
    # Squared change of the leg joints' targets per control step (weight negative).
    rewards["leg_rate"] = RewardTermCfg(func=rally_mdp.leg_target_rate,
                                        weight=float(os.environ["ADAPT_RALLY_LEG_RATE"]))
  if float(os.environ.get("ADAPT_RALLY_WRIST_OVERSHOOT", "0")) != 0.0:
    # Wrist targets asked for past their clamped range (rad, weight negative).
    rewards["wrist_overshoot"] = RewardTermCfg(func=rally_mdp.wrist_overshoot,
                                               weight=float(os.environ["ADAPT_RALLY_WRIST_OVERSHOOT"]))
  if float(os.environ.get("ADAPT_RALLY_ARM_POSE", "0")) != 0.0:
    # Closeness of the arm and the trunk's turn to the nearest player's, at the same moment.
    rewards["arm_pose"] = RewardTermCfg(
      func=rally_mdp.arm_pose_prior,
      weight=float(os.environ["ADAPT_RALLY_ARM_POSE"]),
      # ADAPT_RALLY_ARM_POSE_REFS: a directory of its own, e.g. one swing to track as HITTER does.
      params={"refs": os.environ.get("ADAPT_RALLY_ARM_POSE_REFS", os.environ.get("ADAPT_RALLY_AMP_MOTIONS", "")),
              "scale": float(os.environ.get("ADAPT_RALLY_ARM_POSE_SCALE", "1.5"))},
    )
  # Off unless asked for. At weight 0 a term still runs every step and logs a column of zeros:
  # falling already ends the episode (fell_over), and the joint range clamp now keeps the wrist
  # within a human's, which is what the load charge was for. Kept for hardware, where the
  # load on the weakest joint will matter again.
  for name in ("fall_penalty", "upper_body_load"):
    if rewards[name].weight == 0.0:
      del rewards[name]

  terminations: dict[str, TerminationTermCfg] = {
    "time_out": TerminationTermCfg(func=base_mdp.time_out, time_out=True),
    "ball_dead": TerminationTermCfg(
      func=rally_mdp.ball_dead, time_out=True, params={"command_name": "rally"}
    ),
    "hit_by_ball": TerminationTermCfg(func=rally_mdp.ball_hits_body),
    # Not a rule of the game - a guard, so that one diverging environment in
    # four thousand does not end a run that has been going for five hours.
    # time_out, so it is treated as a cut episode rather than a failure the
    # policy is answerable for.
    "diverged": TerminationTermCfg(func=rally_mdp.state_diverged, time_out=True),
    "fell_over": TerminationTermCfg(
      func=base_mdp.bad_orientation,
      # ADAPT_RALLY_FELL_ANGLE (rad): the tilt that ends it, 1.0 (57 deg) unless set.
      params={"asset_cfg": SceneEntityCfg("robot"),
              "limit_angle": float(os.environ.get("ADAPT_RALLY_FELL_ANGLE", "1.0"))},
    ),
  }
  if os.environ.get("ADAPT_RALLY_DASH_TURN"):
    # A turn drill is cut once its run has started (dash.py), as a time-out.
    from mjlab.tasks.rally import dash as rally_dash
    terminations["turn_drill_end"] = TerminationTermCfg(func=rally_dash.turn_drill_end, time_out=True)

  events: dict[str, EventTermCfg] = {
    "reset": EventTermCfg(func=base_mdp.reset_scene_to_default, mode="reset"),
    "rally_state": EventTermCfg(func=rally_mdp.RallyState.reset_event, mode="reset"),
    # Court position and stance in one event: a second event cannot read back
    # what this one wrote.
    "ready_stance": EventTermCfg(
      func=reset_from_motion,
      mode="reset",
      params={
        "motion_directory": motion_directory,
        "pose_range": {
          "x": (-HALF_LENGTH + 0.2, -HALF_LENGTH + 1.4),
          "y": (-1.5, 1.5),
          # Facing the net, +x, +-11 degrees. It was (1.37, 1.77), which the comment
          # called "facing across the net" but is 90 degrees to the left of it: the net on
          # the robot's right and every ball arriving from its right side, which for a
          # right-hander is a backhand stance. The feed and the stance rule both assume
          # the robot faces +x (world y is their lateral axis), so only the reset was wrong.
          # Measured with tools/probe_court_orientation.py: front vs net +89 deg before,
          # -0.7 deg after; ball from -89 deg (right) before, +0.7 deg (ahead) after.
          "yaw": (-0.2, 0.2),
        },
      },
    ),
  }

  if os.environ.get("ADAPT_RALLY_ROBOT", "g1") == "h2":
    # The Unitree H2 model is not part of this release.
    raise ValueError("ADAPT_RALLY_ROBOT=h2: the Unitree H2 model is not included in this release")
  elif os.environ.get("ADAPT_RALLY_ROBOT", "g1") == "adam":
    # ADAPT_RALLY_ROBOT=adam: the PNDbotics Adam Lite (asset_zoo/robots/pnd_adam), built the same way as the H2
    # (G1 names, dummy wrist pitch/yaw); references are the Adam retargets (LATENT data/*_adam_*).
    from mjlab.asset_zoo.robots.pnd_adam.adam_constants import get_adam_robot_cfg
    assert racket_hand == "right", "the Adam model carries the racket in the right hand only"
    robot_cfg = get_adam_robot_cfg()
  else:
    robot_cfg = get_g1_robot_cfg(racket_hand=racket_hand)
  if os.getenv("ADAPT_RALLY_DR"):
    # ADAPT_RALLY_DR = "lag_ms,fric_lo,fric_hi,gain_lo,gain_hi": what a real G1 has and the
    # simulator does not. Commands reach the motors 0..lag_ms late (resampled every control
    # step), the soles' friction is drawn per env, and the PD gains are scaled per env. With
    # none of it, v41a moved on soles that touched down 16.6 times a second for 15 ms - a
    # chatter that needs exact, instant torques and the same friction every time.
    import dataclasses as _dc
    lag_, f0_, f1_, g0_, g1_ = (float(x) for x in os.environ["ADAPT_RALLY_DR"].split(","))
    art = robot_cfg.articulation
    robot_cfg.articulation = _dc.replace(art, actuators=tuple(
      _dc.replace(a, delay_min_lag=0, delay_max_lag=int(lag_), delay_update_period=20) for a in art.actuators))
    events["foot_friction"] = EventTermCfg(
      mode="startup", func=dr.geom_friction,
      params={"asset_cfg": SceneEntityCfg("robot", geom_names=(r"^(left|right)_foot[1-7]_collision$",)),
              "operation": "abs", "ranges": (f0_, f1_), "shared_random": True})
    events["pd_gains"] = EventTermCfg(
      mode="startup", func=dr.pd_gains,
      params={"asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)),
              "kp_range": (g0_, g1_), "kd_range": (g0_, g1_), "operation": "scale"})
  if os.getenv("ADAPT_RALLY_PUSH"):
    # ADAPT_RALLY_PUSH = "t_lo,t_hi,v_xy": every t_lo..t_hi s (per env) the pelvis gets a horizontal velocity kick,
    # x and y each uniform in -v_xy..v_xy (m/s), at whatever moment it lands: standing, running or swinging. Most
    # falls come mid-run when the capture point leaves the line between the ankles and no step catches it
    # (LATENT tools/fall_analysis.py); kicks ask for that catching step. Also a robustness probe.
    p0_, p1_, pv_ = (float(x) for x in os.environ["ADAPT_RALLY_PUSH"].split(","))
    events["push"] = EventTermCfg(
      mode="interval", func=base_mdp.push_by_setting_velocity, interval_range_s=(p0_, p1_),
      params={"velocity_range": {"x": (-pv_, pv_), "y": (-pv_, pv_)}})
    if os.getenv("ADAPT_RALLY_PUSH_QUIET"):
      # ADAPT_RALLY_PUSH_QUIET = s: no kick once the ball is within s seconds of contact, nor after the robot touched
      # it until the point ends - kicks only on the way to the ball. Kicks at any moment taught the backhand to brace
      # by leaning back through the stroke (peak back lean 24 -> 46 deg, tools/lean_compare.py).
      quiet_ = float(os.environ["ADAPT_RALLY_PUSH_QUIET"])

      def _push_on_the_way(env, env_ids, velocity_range, quiet_s):
        cmd_ = env.command_manager.get_term("rally"); st_ = getattr(env, "_rally_state", None)
        ok_ = cmd_.time_to_contact[env_ids] > quiet_s
        if st_ is not None:
          ok_ = ok_ & (st_.hits[env_ids] == 0)
        if ok_.any():
          base_mdp.push_by_setting_velocity(env, env_ids[ok_], velocity_range)

      events["push"] = EventTermCfg(
        mode="interval", func=_push_on_the_way, interval_range_s=(p0_, p1_),
        params={"velocity_range": {"x": (-pv_, pv_), "y": (-pv_, pv_)}, "quiet_s": quiet_})
  if os.getenv("ADAPT_RALLY_ASSIST_BRAKE") or os.getenv("ADAPT_RALLY_ASSIST_SPOT"):
    # A brake on the pelvis near the stance just before contact and / or a spotter's lift when about to fall,
    # faded out over training (assist.py).
    from mjlab.tasks.rally import assist as _assist
    events["assist_brake"] = EventTermCfg(mode="step", func=_assist.brake_assist, params={})
  if os.getenv("ADAPT_RALLY_FOOT_FRIC_STEP"):
    # ADAPT_RALLY_FOOT_FRIC_STEP = "lo,hi": each sole capsule's friction drawn anew at every touchdown
    # (foot_friction.py), in place of ADAPT_RALLY_DR's one coefficient per env for all of training.
    from mjlab.tasks.rally import foot_friction as _ff
    ff0_, ff1_ = (float(x) for x in os.environ["ADAPT_RALLY_FOOT_FRIC_STEP"].split(","))
    events.pop("foot_friction", None)
    events["foot_friction_step"] = EventTermCfg(
      mode="step", func=_ff.foot_friction_per_touchdown, params={"lo": ff0_, "hi": ff1_})
  if os.getenv("ADAPT_RALLY_RACKET_MASS_MIX"):
    # The racket's mass drawn per episode from a list of fractions (racket_mix.py).
    from mjlab.tasks.rally import racket_mix as _rmix
    events["racket_mass_mix"] = EventTermCfg(
      mode="reset", func=_rmix.racket_mass_mix,
      params={"fracs": tuple(float(x) for x in os.environ["ADAPT_RALLY_RACKET_MASS_MIX"].split(","))})

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={
        "robot": robot_cfg,
        "ball": rally_scene.ball,
        "court": rally_scene.court,
      },
      sensors=gait_sensors + (
        _self_collision_sensor_cfg(),
        _racket_ground_contact_sensor_cfg(),
        # The racket against the robot's own head, trunk or free arm (racket_body_force).
        ContactSensorCfg(
          name="racket_body_collision",
          primary=ContactMatch(mode="geom", pattern="tennis_racket_collision", entity="robot"),
          secondary=ContactMatch(
            mode="geom", pattern=r"(head|torso|pelvis|left_.*)_collision", entity="robot"
          ),
          fields=("found", "force"),
          reduce="none",
          num_slots=1,
        ),
        # Ask the simulator whether the racket hit the ball, rather than
        # inferring it. The geometric test missed 148 contacts out of 152: at a
        # 20 ms control step the ball crosses the 5.4 cm it can be struck in
        # inside 1.3 steps, and the test also demanded the ball's x-velocity
        # reverse, which throws away everything struck sideways or upward.
        ContactSensorCfg(
          name="racket_ball_contact",
          primary=ContactMatch(
            mode="geom", pattern="tennis_racket_collision", entity="robot"
          ),
          secondary=ContactMatch(mode="geom", pattern="ball", entity="ball"),
          fields=("found", "force"),
          reduce="none",
          num_slots=1,
        ),
      ),
      num_envs=1,
      env_spacing=30.0,
    ),
    observations={
      "actor": ObservationGroupCfg(
        terms=actor_terms, concatenate_terms=True, enable_corruption=True
      ),
      "critic": ObservationGroupCfg(
        terms=critic_terms, concatenate_terms=True, enable_corruption=False
      ),
      **(
        {
          "amp_obs": ObservationGroupCfg(
            terms=amp_terms, concatenate_terms=True, enable_corruption=False
          )
        }
        if amp_terms
        else {}
      ),
      **(
        {
          "amp_legs_obs": ObservationGroupCfg(
            terms=amp_legs_terms, concatenate_terms=True, enable_corruption=False
          )
        }
        if amp_legs_terms
        else {}
      ),
      **(
        {
          "amp_ready_obs": ObservationGroupCfg(
            terms=amp_ready_terms, concatenate_terms=True, enable_corruption=False
          )
        }
        if amp_ready_terms
        else {}
      ),
      # ADAPT_RALLY_LEG_TEACHER (leg_teacher.py): the goal policy's leg targets while running.
      **(
        {
          "leg_teacher": ObservationGroupCfg(
            terms={"leg_teacher": ObservationTermCfg(func=_leg_teacher.leg_teacher_obs)},
            concatenate_terms=True, enable_corruption=False,
          )
        }
        if _leg_teacher.SPEC
        else {}
      ),
      # ADAPT_RALLY_RUNNER (runner.py): 1 where the goal policy drives the next action; PPO leaves
      # those steps out of its policy loss.
      **(
        {
          "runner_on": ObservationGroupCfg(
            terms={"runner_on": ObservationTermCfg(func=_runner.runner_on_obs)},
            concatenate_terms=True, enable_corruption=False,
          )
        }
        if _runner.SPEC
        else {}
      ),
      # ADAPT_RALLY_GOAL_BASE (goal_base.py): the goal policy's observation, read by the actor
      # before its own, and the dual teacher's phase (1: the goal policy's run).
      **(
        {
          "goal_obs": ObservationGroupCfg(
            terms={"goal_obs": ObservationTermCfg(func=_goal_base.goal_obs)},
            concatenate_terms=True, enable_corruption=False,
          ),
          "teacher_phase": ObservationGroupCfg(
            terms={"teacher_phase": ObservationTermCfg(func=_goal_base.teacher_phase)},
            concatenate_terms=True, enable_corruption=False,
          ),
        }
        if _goal_base.SPEC
        else {}
      ),
    },
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      # The offscreen renderer needs a body to track; the live viewer tolerated
      # an empty name and recording did not.
      body_name="pelvis",
      distance=6.0,
      fovy=60.0,
      elevation=-12.0,
      azimuth=150.0,
    ),
    sim=SimulationCfg(
      nconmax=80,
      njmax=400,
      mujoco=MujocoCfg(
        # 1 ms, not 5. A racket strike lasts about 5 ms; at a 5 ms step the ball
        # moves 3.5 cm in one go against the 5.4 cm of depth it can be struck
        # inside, so the solver sees the contact once or not at all and the ball
        # passes through. Measured restitution against the racket went from
        # -0.69 at 5 ms to +0.64..0.73, flat in speed, at 1 ms. It costs 2.4x,
        # not 5x: 8000 iterations go from 2.5 h to 6.0 h.
        # With ADAPT_RALLY_ANALYTIC_BALL the ball's collisions are computed (ball_physics.py)
        # and nothing needs the 1 ms step: 5 ms, the footwork model's own.
        timestep=0.005 if os.environ.get("ADAPT_RALLY_ANALYTIC_BALL", "0") == "1" else 0.001,
        iterations=10,
        ls_iterations=20,
        # Without this the ball flies in a vacuum: mjlab compiles one model for
        # the whole scene and the density an entity sets on its own spec does
        # not survive. A tennis ball loses about a quarter of its range to drag,
        # which is the difference between a shot that lands in and one that does
        # not, so it has to be here rather than on the ball.
        density=1.204,
        viscosity=1.8e-5,
      ),
    ),
    decimation=4 if os.environ.get("ADAPT_RALLY_ANALYTIC_BALL", "0") == "1" else 20,  # control stays at 50 Hz
    episode_length_s=5.0,
  )
