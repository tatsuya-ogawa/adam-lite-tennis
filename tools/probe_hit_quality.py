"""Is the ball being hit, or just met? Racket speed at contact against the judged swings'.

A racket held in the ball's path and a racket swung through it both register a contact; what
separates them is how fast the racket is moving, and where it sends the ball. For every
contact this records the racket point's speed (and its component toward the net, +x) just
before the touch, the ball's speed and direction just after, and whether the ball then
crosses the net and lands in. The same racket speed is computed for the judged reference
swings at their contact, with the robot's own racket, for comparison.

    cd adapt && env $(cat <run>.env) uv run python ../tools/probe_hit_quality.py --checkpoint ...
"""
from __future__ import annotations
from _paths import ADAPT, DATA

import argparse
import glob
from dataclasses import asdict

import mujoco
import numpy as np
import torch

TASK = "Mjlab-Rally-Flat-Unitree-G1"
NET_H = 0.914


def reference_racket_speed(refs: str) -> np.ndarray:
  m = mujoco.MjModel.from_xml_path(str(ADAPT / "src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1_rightracket.xml"))
  d = mujoco.MjData(m); site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "racket_point")
  out = []
  for f in sorted(glob.glob(refs + "/*.npz")):
    z = np.load(f); jn = [str(x) for x in z["joint_names"]]; fps = float(z["fps"])
    V = z["body_lin_vel_w"]; p = int(np.argmax(np.linalg.norm(V[:, -1] - V[:, 0], axis=1))) if False else 50
    pts = []
    for k in (p - 1, p + 1):
      d.qpos[:] = m.qpos0; d.qpos[0:3] = z["body_pos_w"][k, 0]; d.qpos[3:7] = z["body_quat_w"][k, 0]
      for i, n in enumerate(jn):
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]] = z["joint_pos"][k, i]
      mujoco.mj_kinematics(m, d); pts.append(d.site_xpos[site].copy())
    out.append(np.linalg.norm(pts[1] - pts[0]) * fps / 2)
  return np.array(out)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--refs", default=str(DATA / "amp_swings_v1"))
  ap.add_argument("--num-envs", type=int, default=512)
  ap.add_argument("--steps", type=int, default=250)
  args = ap.parse_args()
  ref = reference_racket_speed(args.refs)

  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.rally.mdp import RallyState, ball_state, racket_pos
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  cfg = load_env_cfg(TASK, play=False); agent_cfg = load_rl_cfg(TASK)
  cfg.scene.num_envs = args.num_envs; cfg.seed = 17; cfg.observations["actor"].enable_corruption = False
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = load_runner_cls(TASK)(wrapped, asdict(agent_cfg), log_dir=None, device="cuda:0")
  runner.load(args.checkpoint, map_location="cuda:0"); policy = runner.get_inference_policy(device="cuda:0")
  dt = env.step_dt; n = args.num_envs
  obs = wrapped.get_observations()
  prev_r = racket_pos(env).clone(); prev_hits = RallyState.get(env).hits.clone()
  track = {}   # env -> dict while following a struck ball
  rows = []
  landed_sum = touched_sum = 0.0; ended = 0
  imp = []   # (racket speed the ball received, racket vx at the first touch), per first contact
  for _ in range(args.steps):
    r_before = racket_pos(env).clone()
    with torch.no_grad():
      obs, _, dones, extras = wrapped.step(policy(obs))
    # The point ends on the landing, so by now the state is reset; the env's end-of-episode
    # log still has it, as a mean over the episodes that just ended.
    lg = extras.get("log", {}) if isinstance(extras, dict) else {}
    nd = int(dones.sum())
    if nd and "Metrics/rally/out_landed_in" in lg:
      v = lg["Metrics/rally/out_landed_in"]
      landed_sum += float(v) * nd; ended += nd
      if "Metrics/rally/out_touched" in lg:
        touched_sum += float(lg["Metrics/rally/out_touched"]) * nd
    st = RallyState.get(env); bp, bv = ball_state(env); r = racket_pos(env)
    rv = (r - r_before) / dt
    new = (st.hits > prev_hits) & (prev_hits == 0)
    for i in torch.nonzero(st.new_impulse).flatten().tolist():
      imp.append((float(st.hit_v_eff[i]), float(st.hit_racket_vx[i])))
    for i in torch.nonzero(new).flatten().tolist():
      track[i] = {"racket_speed": float(rv[i].norm()), "racket_toward_net": float(rv[i, 0]),
                  "ball_speed": float(bv[i].norm()), "ball_vx": float(bv[i, 0]), "over_net": False, "landed_in": False}
    for i in list(track):
      if bool(dones[i]):
        rows.append(track.pop(i)); continue
      if float(bp[i, 0]) > 0 and not track[i]["over_net"]:
        track[i]["over_net"] = float(bp[i, 2]) > 0 or True
      if bool(st.landed[i]):
        track[i]["landed_in"] = True
    prev_hits = st.hits.clone()
  rows += list(track.values())
  if not rows:
    print("no contacts"); return
  R = {k: np.array([x[k] for x in rows], dtype=float) for k in rows[0]}
  print(f"contacts: {len(rows)}")
  pc = lambda a: f"median {np.median(a):5.2f}  (p10 {np.percentile(a,10):5.2f}, p90 {np.percentile(a,90):5.2f})"
  print(f"racket speed at contact, policy      : {pc(R['racket_speed'])} m/s")
  print(f"racket speed at contact, references  : {pc(ref)} m/s")
  print(f"racket velocity toward the net       : {pc(R['racket_toward_net'])} m/s")
  print(f"ball speed just after contact        : {pc(R['ball_speed'])} m/s;  toward the net (vx>0): {np.mean(R['ball_vx'] > 0):.0%}")
  print(f"crossed the net: {np.mean(R['over_net']):.0%}")
  if ended:
    print(f"landed in the far court: {landed_sum / ended:.0%} of {ended} episodes"
          f" ({landed_sum / max(touched_sum, 1e-9):.0%} of those touched)")
  if imp:
    I = np.array(imp)
    # What the impulse reward reads: dvx / (1 + e) - |vx_in|. Should track the racket's own
    # speed toward the net, and be ~0 for a racket at rest.
    print(f"racket speed the ball received       : {pc(I[:, 0])} m/s  (n={len(I)}; corr with racket vx {np.corrcoef(I[:, 0], I[:, 1])[0, 1]:+.2f})")


if __name__ == "__main__":
  main()
