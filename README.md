# Adam Lite Tennis Rally (simulation)

A simulated PNDbotics **Adam Lite** humanoid learns to return tennis balls with **both a forehand
and a backhand**, holding a **0.3 kg racket**, and plays **3-ball rallies** against a ball feeder.
For every ball it is told **how high over the net** to send the return (0.3–1.8 m) and where to land
it. A small network picks the stroke for balls near the middle. In the current evaluation about
**89% of fed balls land in the opponent's court** (14 s test, three balls per episode, heights asked
at random).

This is a personal research project, run **in simulation only** (MuJoCo Warp through
[mjlab](https://github.com/mujocolab/mjlab)). It has not been tried on a real robot.

日本語の要約は[下](#日本語の要約)にあります。

---

## Why Adam Lite

The project started on the Unitree G1 (about 1.3 m tall). The recipe from that stage, for a policy
that plays both strokes and runs to the ball, is kept in [`docs/base_recipe.md`](docs/base_recipe.md)
(in Japanese); the G1 checkpoints and the G1-era logs are not part of this release.

On the G1, getting to balls far from the robot in time was the hardest part (much of the later G1
work went into far balls and running speed), so we looked for a larger humanoid that could reach
further:

- **A bigger body mainly buys reach, not speed.** Running speed grows only roughly with the square
  root of leg length (a rough estimate of about +15% for the Unitree H2 over the G1), but the arm and
  racket cover more court. The Adam Lite's pelvis is at 0.93 m (G1 about 0.7 m), its legs are 1.14
  times as long, and it weighs 58 kg.
- **Two candidates were tried with the same pipeline, the Unitree H2 and the Adam Lite.** The Adam
  did better at every stage compared:

  | | Tracking error, position | Tracking error, body | Episode length | First ball landed (rally, 4250 iterations) |
  |---|---:|---:|---:|---:|
  | Adam Lite | 0.559 | 0.155 | 157 | 45% |
  | Unitree H2 | 0.70–0.74 | 0.17–0.18 | 133–144 | 33% |
  | G1 (reference) | 0.48 | 0.118 | 224 | |

  (Tracking of the expert tennis motion after 6000 iterations; lower error and longer episodes are
  better. The G1 still tracks the motion more closely.)
- **Its model can be shared.** The Adam Lite MJCF is MIT-licensed (MuJoCo Menagerie / GMR). The H2
  model's license could not be confirmed, so it is not included.

As on the G1, the gain on the Adam showed up as a wider range of balls it can still hit after a long
run, rather than as faster running (`docs/adam_lite_log.md`).

---

## Results

**Score** is the share of fed balls that the robot returned into the opponent's court, averaged
over ball 1, 2 and 3 of each episode. Balls the robot never touched count as misses.

### Released pair: forehand rm03nc2 46987 + backhand rm03nc2 57970 (0.3 kg racket)

| Height over the net asked | Score (14 s) | Returns into the net | Height actually passed (median) |
|---|---:|---:|---|
| random, 0.3–1.8 m per ball | **89.3** | | |
| 0.4 m | 87.0 | 3.3% | 0.6–0.7 m |
| 1.4 m | 90.7 | 0.9% | 1.4–1.5 m |

- High asks are met almost exactly; low asks keep 0.2–0.3 m of margin. Height is set mostly by the
  launch angle, not the speed, so low returns land shorter and high ones deeper.
- Ball speed toward the net after the hit: forehand about 19.5 m/s, backhand about 23 m/s.

Videos of the released pair (30 s each, 3-ball rallies; click a picture to open the video):

| Asking 0.4 m over the net | Asking 1.4 m over the net |
|---|---|
| [![rally, 0.4 m asked](media/rally_ask_0.4m.jpg)](media/rally_ask_0.4m.mp4) | [![rally, 1.4 m asked](media/rally_ask_1.4m.jpg)](media/rally_ask_1.4m.mp4) |

### How the score developed (14 s test)

| Forehand | Backhand | Racket | Score | What changed |
|---|---|---|---:|---|
| floor2 32995 | far7g 37981 | none | 88.7 / 88.3 | baseline when the test moved from 10 s to 14 s |
| floor2 32995 | **far7fl 39980** | none | 88.7 | backhand std floor 0.12: backhand balls ≥ 1.5 m away 78 → 82% |
| **rg 34994** | far7fl 39980 | none | 89.3 | forehand episode ends when the racket presses the floor: hits that strike the floor 23 → 0% |
| **ready2 38992** | **ready 41979** | none | 90.7 | "ready" AMP after the hit: racket kept off the floor while waiting |
| **readyw 38992** | ready 41979 | none | 91.0 | ready AMP also sees the waist: forehand lean-back after the hit 14° → 9° |
| readyw 38992 | **readyl12b 49975** | none | 92.3 | backhand ready AMP starts 1.2 s after contact instead of 0.8 s: lean-back > 20° after the hit 64% → 7% (later runs of this line scored 91.3–91.7, so part of 92.3 was luck) |
| readyw 38992 | readyl12b 49975 | 0.3 kg, no retraining | 54.0 | the same pair with a racket mass added |
| **rm02 40990** | **rm02 51973** | 0.2 kg | 90.0 | retrained in steps: 0.1 kg (+1000), 0.2 kg (+1000) |
| **rm03 42989** | **rm03 53972** | 0.3 kg | 90.0 | 0.3 kg (+2000) |
| **rm03nc 44988** | **rm03nc 55971** | 0.3 kg | 88.7 (random ask) | height over the net asked per ball (+2000) |
| **rm03nc2 46987** | **rm03nc2 57970** | 0.3 kg | **89.3** (random ask) | +2000, same setup; returns into the net on low asks 4.5 → 3.3% |

Bold names are the checkpoints adopted at that step. Scores in different rows are measured under
different conditions (no racket mass vs 0.3 kg; no height asked vs asked), so they show each step's
effect rather than one series. Asking for the speed instead of the height (rm03pace) separated speeds
by 3–4 m/s but put more returns into the net and lost about 3 points; it was not kept.

### Progress at the older 10 s test

The 10 s test ended the episode before ball 3 had landed, so it understated the score by about
3 points. The 14 s and 10 s scores cannot be compared with each other.

| Date (2026) | Pair | 10 s score |
|---|---|---:|
| 11-28 | two stroke experts + stroke chooser | 70.7 |
| 11-28–29 | forehand trained further in the mixed rally | 72.0 |
| 12-03 | backhand trained with far first balls (far7c) | 80.0 |
| 12-05 | wider forehand exploration (bhstd) + far7g | 83.3 |
| 12-06 | forehand std floor (floor2) + far7g | 85.3 |

### How it was measured

- Tool: `tools/probe_dual_stroke.py`. The forehand policy plays forehand balls, the backhand policy
  plays backhand balls, and `checkpoints/chooser_l2.pt` decides balls near the middle.
- 512 parallel environments, policy mean action (no exploration noise), ball feeding at its
  end-of-curriculum settings (`PROBE_STEP=1e7`), episodes of 14 s
  (`ADAPT_RALLY_EPISODE_S=14`) with 3 balls each, 6000 steps. All settings: `configs/eval_rally.env`.
- **Noise:** about **±0.4 points** between repeated runs. Differences smaller than that were not
  treated as improvements on their own; such changes were adopted only when a side measure improved
  (far balls, racket height, posture).

---

## How it works

### Robot

- PNDbotics Adam Lite MJCF (MIT) from GMR's `assets/pnd_adam_lite`, converted by
  `tools/build_adam_mjcf.py`: joints and links renamed to the Unitree G1's names so the G1 rewards,
  observations and probes run unchanged; a racket attached to the right hand.
- **Racket mass:** the converted racket weighed almost nothing. A 0.3 kg body is welded to the right
  wrist, its centre of mass about 0.24 m from the hand along the grip
  (`ADAPT_RALLY_RACKET_MASS`). Without retraining the score fell from 92.3 to 54.0; retraining in steps
  (0.1 → 0.2 → 0.3 kg) brought it back to 90.0.
- The Adam has one wrist joint (forearm twist). The G1's wrist pitch and yaw are added as dummy
  joints locked at ±0.02 rad to keep 29 joints.
- **Ankle roll limit raised from 12 Nm (the MJCF value) to 50 Nm** (action scale of 25 Nm). With
  12 Nm the policy learned a foot-dragging gait that later training could not remove.

### Expert motion

Tennis motion from the [CalTennis](https://huggingface.co/datasets/demalenk/caltennis)
multi-view videos (CC BY-NC 4.0): GVHMR on each calibrated view → SMPL-X → GMR retargeting to the
G1 → G1 links retargeted to the Adam (`tools/retarget_g1_to_robot.py`). Used as:

- forehand swings (129 clips) and backhand swings (108 clips) for the upper-body AMP,
- ready poses taken 1.5–1.0 s before the players' strokes (263 clips) for start poses and the
  "ready" AMP,
- footwork clips for the legs AMP.

The motion is not redistributed; `annotations/` says which moments of which CalTennis sessions were
used.

### Two stroke policies and a stroke chooser

- **Forehand** (MLP 512-256) and **backhand** (MLP 256-128) are separate PPO policies. Each is
  trained in a **mixed rally**: the balls of its own stroke are its to learn; the other stroke's
  balls are played by a **frozen copy of an earlier policy of the other stroke**, and those steps are
  left out of the PPO update. So each policy learns to start its stroke from where the other one
  finished.
- **Stroke chooser** (`checkpoints/chooser_l2.pt`, a small MLP on 12 features: time to contact,
  contact point, stance offset, previous stroke, pelvis position, velocity and heading). For balls 2
  and 3 whose contact point is less than 1.0 m to the left, it chooses between a backhand and a
  run-around forehand. It was fitted off-policy from rallies in which that choice was made at random.
  Measured gain: about +2 points on balls 2 and 3.

### Commands

Each ball comes with a **landing target** in the opponent's court (2–10 m deep, ±3.6 m across) and,
in the released pair, a **height over the net** (0.3–1.8 m, drawn per ball; the last observation
column, `ADAPT_RALLY_PACE=0.3,1.8,0.6,240` with `ADAPT_RALLY_PACE_NETCLEAR=1`). The height is paid as
the ball crosses the net. Together the two fix the return's speed and angle, and no combination is out
of reach (asking for a speed and a depth separately produced "short and fast" asks that went into the
net).

### Main ingredients

- **AMP (adversarial motion priors), three discriminators:**
  - upper body during the swing, from 1.0 s before to 0.8 s after contact, against the players'
    swings (coefficient 0.1);
  - legs, against swings and footwork (0.05);
  - **"ready" AMP** (0.05): after the hit until the next ball, the upper body (for the forehand also
    the waist) is compared with the players' ready poses. It stopped the forehand from dropping the racket to the floor while
    waiting. It starts 0.8 s after contact for the forehand and 1.2 s for the backhand: starting it
    at 0.8 s made the backhand arch back after the hit.
- **Racket on the floor ends the episode** (forehand): if the floor pushes the racket with more than
  1 N, the episode ends (`ADAPT_RALLY_RACKET_GROUND=1.0`). Hits that struck the floor went from 23%
  to 0% with no loss in score. Not used for the backhand, which never lowered the racket.
- **Floor on the action std** of the directly controlled arm joints (forehand 0.07, backhand 0.12,
  `ADAPT_RALLY_DIRECT_MIN_STD`). Exploration noise kept shrinking during long training and the
  policies stopped improving; with the floor they improved again.
- Others: a running teacher policy and a swing teacher during approach runs, stance reward fixed at
  the moment of contact, foot-slip penalty, pushes on the pelvis during the backhand's training,
  start poses turned away from the ball and far from it.

The full history (what was tried, what was rejected and why, with numbers) is in
[`docs/adam_lite_log.md`](docs/adam_lite_log.md) (Japanese).

---

## Limitations

- **Simulation only.** Nothing has been run on a real Adam Lite. The ankle roll torque (50 Nm) is
  4× the value in the published MJCF; the real actuator limit is unknown.
- **No opponent player.** Balls come from a **scripted ball feeder** (speed 6–9 m/s, half of them
  bouncing first; balls 2 and 3 are fed relative to a home position on the court). During training
  the strokes not being learned are played by a **frozen, previously trained policy**, not by an
  opponent.
- **Simplified ball contact and air.** The ball's collisions with the racket, court and net are
  computed analytically, the racket acting like a 0.3 kg mass at the strike point; the robot does not
  feel the ball's impulse. Air drag in the simulation is about 1.8× that of a real tennis ball.
- **Returns are sliced, and slower than they could be.** The returns carry backspin (nothing in the
  reward asks for topspin), and their speed was about 60% of the fastest ball that would still clear
  the net and land on target from the same contact (measured before the height command, which made
  the returns about 2 m/s faster).
- **Landing accuracy.** The landing point misses its target by about 3 m on average; depth was
  followed much less than direction before the height command was added.
- **The 0.3 kg racket slows the forehand.** Racket speed at contact fell from 11.7 to 9.8 m/s when
  it was added (rm03; backhand about the same). After the hit the forehand's knee reaches its torque limit in about 5% of
  the steps.
- Each number comes from one training run (one seed). The lineage is long (about 47,000 forehand and
  58,000 backhand iterations, with many manual adopt/reject decisions), so it is not a one-command
  reproduction. Training of the same setup is still continuing; a later stage may replace the released
  pair.

---

## Repository layout

```
adapt/        snapshot of the AdaPT fork (mjlab + rsl_rl), with the rally task, AMP and the Adam model
tools/        probes, data-building and checkpoint tools used in the log
configs/      training settings of the released checkpoints and eval_rally.env (paths relative to adapt/)
checkpoints/  forehand rm03nc2 46987, backhand rm03nc2 57970, stroke chooser chooser_l2
docs/         adam_lite_log.md (full experiment log), base_recipe.md (the G1 recipe it started from)
annotations/  which CalTennis moments the expert clips were cut from, and the judgments behind the choice
media/        videos of the released pair
```

## Usage

```bash
cd adapt && uv sync
```

Simulator versions: the policies were trained on the nightly build mujoco 3.12.0.dev966657100, which
is no longer downloadable. `adapt/pyproject.toml` therefore pins the stable mujoco 3.12.0 from PyPI,
with mujoco-warp 3.11.0 and warp-lang 1.16.0 (torch 2.9 with CUDA 12.8), and `adapt/uv.lock` locks
that stack. On it the evaluation below gives 89.3 (logged 89.3). Do not upgrade to mujoco 4.x: mujoco-warp 3.11.0 fails on it
(`MjModel` has no attribute `nflexevpair`).

### Evaluate the released pair (tested from this folder)

Rally test, 14 s episodes, 3 balls, net-clearance heights asked at random (0.3-1.8 m):

```bash
cd adapt && env -u ADAPT_RALLY_RUNAROUND_Y $(grep -v '^#' ../configs/eval_rally.env) MUJOCO_GL=egl \
  uv run python ../tools/probe_dual_stroke.py \
  ../checkpoints/fh_rm03nc2_46987.pt ../checkpoints/bh_rm03nc2_57970.pt 6000 dual
```

This reproduces the logged landing rate of 89.3 (mean over balls 1-3, run-to-run noise about +-0.4).
From a fresh copy of this folder, with plain `uv sync` on the locked stack and only the three released
checkpoints present, it gave 89.3 (88 / 89 / 91); two earlier runs gave 89.0 (87 / 90 / 90 on the
training machine's mujoco build, 88 / 89 / 90 on stable mujoco 3.12.0). `configs/eval_rally.env` holds
every setting of that test, so nothing else needs to be set. It needs these files besides the code and `checkpoints/`
(no latent-decoder checkpoint: with `ADAPT_RALLY_NO_DECODER=1` the code needs none):

- `data/amp_swings_adam_v2`, `data/latent_footwork_adam_v1_mixed`, `data/swing_prep_fb_adam_v1` (expert
  motion; not redistributed, see below)
- `data/swings/human_range_{,core_}{,fb_}adam_v1.json`, `data/swings/joint_accel_ref_adam_v1.json`
  (joint ranges and acceleration reference measured from the same motion)

To ask one height for every ball, put the range after the env file with a single value, for example
`ADAPT_RALLY_PACE=0.4,0.4,0.6,240`.

`configs/fh_rm03nc2.env` and `configs/bh_rm03nc2.env` are the training settings of the two policies
(they also name the teacher and partner checkpoints used while training). They are not the evaluation
settings: running the test with `fh_rm03nc2.env` instead gave 88.0.

Paths: commands run from `adapt/`, and `configs/*.env` point to `../data/` and `../checkpoints/`. The
code finds `data/` and `tools/` next to `adapt/` (`adapt/src/mjlab/tennis_paths.py`; set `TENNIS_ROOT`
if the package is installed elsewhere). The data-building tools look for the GMR and GVHMR checkouts
next to this repository, or where `GMR_ROOT` / `GVHMR_ROOT` say (`tools/_paths.py`).

The environment also needs the expert motion under `data/` and a few auxiliary checkpoints named in
`configs/*.env`. The expert motion is not redistributed (it is derived from CalTennis videos). Instead,
`annotations/` lists every clip the policies were trained on with its CalTennis session and time span,
plus the swing judgments used to choose them, so the clips can be cut again with the tools in `tools/`
(see `annotations/README.md`).

## License

- **Code:** Apache License 2.0 (`LICENSE`), the same as AdaPT and mjlab. `adapt/src/rsl_rl_lib/` keeps
  its BSD 3-Clause license.
- **Checkpoints, annotations and videos:** CC BY-NC 4.0 (`LICENSE-DATA.md`); the checkpoints are derived from
  CalTennis (CC BY-NC 4.0).
- Third-party notices: `NOTICE`.

## Acknowledgements

- [AdaPT](https://github.com/noitom-robotics/AdaPT) and [mjlab](https://github.com/mujocolab/mjlab):
  the simulation and training code this work extends.
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl): PPO implementation.
- [GMR](https://github.com/YanjieZe/GMR): motion retargeting and the Adam Lite model (PNDbotics, MIT).
- [CalTennis](https://huggingface.co/datasets/demalenk/caltennis): the tennis videos.
- [GVHMR](https://github.com/zju3dv/GVHMR) and [SMPL-X](https://smpl-x.is.tue.mpg.de): human motion
  from video.
- [NVIDIA GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl) (MotionBricks):
  running clips for the running teacher.
- The LATENT paper (arXiv 2603.12686) and [SMPLOlympics](https://github.com/SMPLOlympics/SMPLOlympics)
  for design ideas. No code from either is included.

The human motion was estimated with the SMPL-X body model; its license asks publications that use it
to cite:

```
@inproceedings{SMPL-X:2019,
  title = {Expressive Body Capture: 3D Hands, Face, and Body from a Single Image},
  author = {Pavlakos, Georgios and Choutas, Vasileios and Ghorbani, Nima and Bolkart, Timo and Osman, Ahmed A. A. and Tzionas, Dimitrios and Black, Michael J.},
  booktitle = {Proceedings IEEE Conf. on Computer Vision and Pattern Recognition (CVPR)},
  year = {2019}
}
```

If you use AdaPT, please cite:

```
@article{huang2026adapt,
  title={Towards Professional Tennis Styles for Humanoid Robots with Adaptive Motion Planning and Tracking},
  author={Tao Huang and others},
  journal={arXiv preprint arXiv:2608.20087},
  year={2026}
}
```

---

## 日本語の要約

シミュレーション上の人型ロボット PNDbotics Adam Lite に、0.3 kg のラケットを持たせて、テニスの
フォアハンドとバックハンドを強化学習で覚えさせ、球出しを相手に 3 球のラリーをさせた個人研究です。
1 球ごとに「ネットの上をどの高さで通すか（0.3〜1.8 m）」と着地点を指示します。

- **結果:** 公開するのはフォア rm03nc2 46987 + バック rm03nc2 57970 の組です。14 秒テスト（1 エピソード 3 球）で、
  出た球のうち相手コートに入った割合は、高さをランダムに頼んで 89.3%、0.4 m を頼んで 87.0%（ネット 3.3%）、
  1.4 m を頼んで 90.7%。実際に通った高さは 0.6〜0.7 m と 1.4〜1.5 m。測定の揺れは ±0.4 点ほど。
  動画は `media/` にあります（0.4 m と 1.4 m を頼んだ 3 球ラリー、各 30 秒）。
- **仕組み:** フォアとバックは別々の方策で、相手の打ち方の球は凍結した前の方策が打つ「混合ラリー」で
  学習しました。真ん中付近の球は小さな打ち分け器（MLP）がどちらで打つかを決めます。お手本の動きは
  CalTennis の動画から推定・リターゲットしたもので、AMP の判別器を 3 つ（スイング中の上半身、脚、
  打った後の待ち姿勢）使っています。フォアはラケットが床を押したらエピソード終了、行動の std には
  下限を設けました。ラケットの重さは 0.1 → 0.2 → 0.3 kg と段階的に学び直しました（学び直さないと 54.0）。
- **限界:** シミュレーションのみで、実機では検証していません。相手の選手はおらず、球出しと、学習中は
  凍結した方策が相手役です。球とラケットの接触は解析的に計算し、ロボットは球の反動を受けません。
  空気抵抗は実際の球の約 1.8 倍、打球は逆回転で、速さは届く上限の 6 割ほどです。
  足首ロールのトルクは公開 MJCF の 12 Nm に対し 50 Nm を使っています。同じ設定の学習は続いていて、
  後の段のほうが良ければ差し替えることがあります。
- **なぜ Adam Lite か:** 最初は Unitree G1 で始めました（その時期の手順は `docs/base_recipe.md`。G1 のチェックポイントと記録本体は
  含めていません）。G1 では遠い球に間に合わせるのが一番の難所で（後半の作業の多くが遠い球と走る速さ）、もっと届く大きい人型を探しました。体を大きくしても走る速さは
  脚の長さの平方根ほどしか伸びず、得られるのは主に届く範囲です。候補の Unitree H2 と Adam Lite を同じ手順で試し、
  お手本の追従（位置誤差 0.559 対 0.70〜0.74）でもラリー初期の 1 球目の成功（45% 対 33%）でも Adam が上でした。
  Adam のモデルは MIT ライセンスで公開できます（H2 のモデルはライセンスが確かめられず外しました）。
- 詳しい経緯は [`docs/adam_lite_log.md`](docs/adam_lite_log.md) にあります。
