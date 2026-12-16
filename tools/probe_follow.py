"""Backhand follow-through against the players': at 0, +0.3 and +0.6 s from the contact, the pelvis
height (and its rise since the contact), the right wrist relative to the pelvis in the heading
frame (up / forward / left), the lowest ankle and the tilt; plus how many backhand contacts are
followed by a fall (fell_over / too_low) within 1.5 s. Then, for every contact (either stroke),
what came next: a fall before the next contact, the next contact, or neither (the point ended
otherwise) - by this stroke -> the next one, and for backhands by the finish's shape at +0.6 s.

    cd adapt && env $(cat <config>.env | tr '\\n' ' ') ADAPT_RALLY_SGS=0 ADAPT_RALLY_EVAL_SHARE=0 MUJOCO_GL=egl \\
      uv run python ../tools/probe_follow.py <model.pt> [--windows <amp window dir>]
"""
from _paths import DATA
import argparse, glob
from dataclasses import asdict
import numpy as np, torch

OFFS = (0, 15, 30)  # control steps at 50 Hz
BODIES = ("pelvis", "right_wrist_yaw_link", "left_ankle_roll_link", "right_ankle_roll_link")
KEYS = ("pelvis z", "pelvis rise", "wrist up", "wrist fwd", "wrist left", "ankle min z", "tilt")


def feats(p, yaw, z0, tilt):
  """p: (n, 4, 3) positions of BODIES; yaw: (n,) pelvis heading; z0: (n,) pelvis z at the contact."""
  d = p[:, 1] - p[:, 0]; c, s = np.cos(yaw), np.sin(yaw)
  fwd, left = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
  return np.stack([p[:, 0, 2], p[:, 0, 2] - z0, d[:, 2], fwd, left, p[:, 2:, 2].min(1), tilt], 1)


def yaw_tilt(q):
  w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
  yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
  up_z = 1 - 2 * (x * x + y * y)  # body z axis' world z component
  return yaw, np.degrees(np.arccos(np.clip(up_z, -1, 1)))


def human(dirn):
  out = {o: [] for o in OFFS}
  for p in sorted(glob.glob(dirn + "/*.npz")):
    d = np.load(p, allow_pickle=True); b = [str(x) for x in d["body_names"]]; k = int(d["peak_index"])
    P = d["body_pos_w"][:, [b.index(n) for n in BODIES]]; Q = d["body_quat_w"][:, b.index("pelvis")]
    for o in OFFS:
      if k + o < len(P):
        yaw, tilt = yaw_tilt(Q[k + o])
        out[o].append(feats(P[k + o][None], np.array([yaw]), np.array([P[k, 0, 2]]), np.array([tilt]))[0])
  return {o: np.array(v) for o, v in out.items()}


def main():
  ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--windows", default=str(DATA / "amp_swings_bh_v1"))
  ap.add_argument("--steps", type=int, default=600); a = ap.parse_args()
  H = human(a.windows)
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.rally.mdp import RallyState
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  T = "Mjlab-Rally-Flat-Unitree-G1"; dev = "cuda:0"
  cfg = load_env_cfg(T, play=False); ag = load_rl_cfg(T); cfg.scene.num_envs = 512; cfg.observations["actor"].enable_corruption = False
  env = ManagerBasedRlEnv(cfg=cfg, device=dev); w = RslRlVecEnvWrapper(env, clip_actions=ag.clip_actions)
  r = load_runner_cls(T)(w, asdict(ag), log_dir=None, device=dev); r.load(a.model, map_location=dev); pol = r.get_inference_policy(device=dev)
  rob = env.scene["robot"]; cmd = env.command_manager.get_term("rally"); tm = env.termination_manager
  bi = [rob.body_names.index(n) for n in BODIES]
  prev_hits = torch.zeros(env.num_envs, device=dev)
  pending = []  # [env, contact t, pelvis z at contact]
  got = {o: [] for o in OFFS}; fell = 0; n_contacts = 0; fell_when = []
  watch = {}  # env -> contact t, for falls within 1.5 s
  nxt = {}  # env -> [stroke, finish feats at +0.6 s or None]; resolved by a fall or the next contact
  rows = []  # (stroke, next stroke, outcome, feats)
  obs = w.get_observations(); t = 0
  prev_sb = (cmd.stroke_backhand > 0.5).cpu().numpy()
  for _ in range(a.steps):
    with torch.no_grad(): obs, _, dones, _ = w.step(pol(obs))
    falls = (tm.get_term("fell_over") | tm.get_term("too_low")).cpu().numpy()
    ends = dones.bool().cpu().numpy() & ~falls  # any other episode end
    sb = (cmd.stroke_backhand > 0.5).cpu().numpy()
    for e in list(nxt):
      if falls[e]: rows.append((nxt[e][0], int(prev_sb[e]), "fell", nxt[e][1])); del nxt[e]  # the ball it fell on
      elif ends[e]: rows.append((nxt[e][0], -1, "ended", nxt[e][1])); del nxt[e]
    for e in list(watch):
      if falls[e]: fell += 1; fell_when.append((t - watch[e]) / 50); del watch[e]
      elif t - watch[e] > 75: del watch[e]
    P = rob.data.body_link_pos_w[:, bi].cpu().numpy(); Q = rob.data.root_link_quat_w.cpu().numpy()
    yaw, tilt = yaw_tilt(Q)
    st = RallyState.get(env); hits = st.hits.float()
    anyc = ((prev_hits == 0) & (hits >= 1)).nonzero().flatten().tolist()
    for e in anyc:
      if e in nxt: rows.append((nxt[e][0], int(sb[e]), "hit", nxt[e][1]))
      nxt[e] = [int(sb[e]), None, t]
    new = [e for e in anyc if sb[e]]
    for e in new:
      n_contacts += 1; watch[e] = t; pending.append([e, t, P[e, 0, 2]])
    keep = []
    for e, t0, z0 in pending:
      o = t - t0
      if o in OFFS and not falls[e]:
        f = feats(P[e][None], yaw[e:e + 1], np.array([z0]), tilt[e:e + 1])[0]
        got[o].append(f)
        if o == OFFS[-1] and e in nxt and nxt[e][2] == t0: nxt[e][1] = f
      if o < OFFS[-1] and not falls[e]: keep.append([e, t0, z0])
    pending = keep; prev_hits = hits; prev_sb = sb; t += 1
  print(f"backhand contacts {n_contacts}; followed by a fall within 1.5 s: {fell} ({fell / max(n_contacts, 1):.0%})"
        + (f", median {np.median(fell_when):.2f} s after" if fell_when else ""))
  print("medians (players | policy)   " + " | ".join(f"{k}" for k in KEYS))
  for o in OFFS:
    Pm = np.median(np.array(got[o]), 0) if got[o] else np.full(len(KEYS), np.nan); Hm = np.median(H[o], 0)
    print(f"  t +{o / 50:.1f}s (n {len(got[o])}): " + "  ".join(f"{k} {h:+.2f}|{p:+.2f}" for k, h, p in zip(KEYS, Hm, Pm)))
  # The wrist (up, fwd, left; m) against the nearest player's at the same offset (players: to
  # the other players), what ADAPT_RALLY_BH_FINISH compares.
  for o in OFFS[1:]:
    Hw = H[o][:, 2:5]; Dh = np.sqrt(((Hw[:, None] - Hw[None]) ** 2).sum(-1)); np.fill_diagonal(Dh, np.inf)
    P_ = np.array(got[o])
    if len(P_):
      dp = np.sqrt(((P_[:, None, 2:5] - Hw[None]) ** 2).sum(-1)).min(1)
      print(f"  wrist to the nearest player at +{o / 50:.1f}s: policy median {np.median(dp):.2f} m [p25 {np.percentile(dp, 25):.2f}, p75 {np.percentile(dp, 75):.2f}]"
            f" | players among themselves {np.median(Dh.min(1)):.2f} [p90 {np.percentile(Dh.min(1), 90):.2f}]")
  A = np.array(got[OFFS[-1]])
  if len(A):
    high = (A[:, 2] > np.percentile(H[OFFS[-1]][:, 2], 90))
    print(f"  at +0.6s: wrist above the players' p90 height in {high.mean():.0%}; pelvis rise > +0.05 m in {(A[:, 1] > 0.05).mean():.0%}"
          f" (players {(H[OFFS[-1]][:, 1] > 0.05).mean():.0%})")

  print("after a contact: fell before the next contact / next contact / point ended otherwise")
  name = {0: "fore", 1: "back", -1: "-"}
  for a_ in (0, 1):
    R = [r for r in rows if r[0] == a_]
    if not R: continue
    for b_ in (0, 1):
      Rb = [r for r in R if r[1] == b_]
      print(f"  {name[a_]} -> {name[b_]}: n {len(Rb)}, fell {sum(r[2] == 'fell' for r in Rb)}, hit {sum(r[2] == 'hit' for r in Rb)}")
    print(f"  {name[a_]} -> point ended otherwise: {sum(r[2] == 'ended' for r in R)}")
  B = [r for r in rows if r[0] == 1 and r[3] is not None and r[2] != "ended"]
  if B:
    F = np.array([r[3] for r in B]); fell = np.array([r[2] == "fell" for r in B])
    for lab, m in (("wrist centred and high (left > -0.1 m, up > 0.25 m)", (F[:, 4] > -0.1) & (F[:, 2] > 0.25)),
                   ("pelvis rose > 0.05 m", F[:, 1] > 0.05)):
      print(f"  backhand finish {lab}: {m.mean():.0%} of {len(B)}; fell before the next contact {fell[m].mean() if m.any() else float('nan'):.1%} vs {fell[~m].mean() if (~m).any() else float('nan'):.1%} otherwise")


if __name__ == "__main__":
  main()
