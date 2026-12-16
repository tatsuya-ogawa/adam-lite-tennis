"""Reset poses that keep the turn of a forehand's preparation, and where its ball should go.

A forehand starts facing the net, turns about 75 degrees to the right on the feet, and unwinds
into the ball (measured on the judged swings: pelvis +56 deg at 2 s before the peak, -17 at
0.4 s before, +68 at 0.5 s after, relative to its heading at the peak). The first reset took
the preparation pose and overwrote its heading with "facing the net", so the robot began
with turned-away arms on a forward-facing pelvis and had no turn to unwind.

Here each preparation clip (1.0 to 0.6 s before the peak) is rotated about z so that the
swing's own "front" - the mean of its heading 2 s before and 0.5 s after the peak - points at
+x, the net. The reset then keeps the clip's heading (keep_clip_yaw), so the robot starts as
the player did: turned right of the net by the same amount. Right-handed forehand, so that
turn is clockwise seen from above - a negative yaw, the left shoulder toward the net.

It also reports where the racket met the ball relative to the pelvis at the reset frames, in
the same front frame; that is where the in-place feed should send the ball. Measuring both
against the same "front" means an error in estimating it moves both together.

    cd adapt && uv run python ../tools/build_swing_prep.py

--start/--end choose the preparation span (seconds before the peak) and --max-travel keeps only
swings whose pelvis moved at most that far from the middle reset frame to the contact. v2 was
1.0 to 0.6 s; it gave the robot too little time, and stretching the ball's flight to make up
for it left the policy swinging on the reference's tempo half a second before the ball came.
"""
from _paths import ADAPT, ANNOTATIONS, DATA
import argparse, json, os
from pathlib import Path
import numpy as np, mujoco

ANN = ANNOTATIONS
SRC = str(ADAPT / "dataset/caltennis_v2_trim")
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(DATA / "swing_prep_v2"))
ap.add_argument("--start", type=float, default=1.0, help="seconds before the peak")
ap.add_argument("--end", type=float, default=0.6, help="seconds before the peak")
ap.add_argument("--max-travel", type=float, default=0.0, help="0 keeps every swing")
ap.add_argument("--kind", default="forehand", choices=("forehand", "backhand"),
                help="the detector's call; a backhand tagged 'forehand' (or a forehand tagged 'backhand') is left out")
ap.add_argument("--src", default=SRC, help="the labelled clips (an H2 copy: AdaPT dataset/caltennis_h2_v2_trim)")
ap.add_argument("--robot-xml", default=str(ADAPT / "src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1_rightracket.xml"),
                help="the model whose racket_point gives the contact (H2: .../unitree_h2/xmls/h2_rightracket.xml)")
ap.add_argument("--floor-zero", action="store_true",
                help="take the floor at z = 0 (clips re-grounded by their soles, as the H2 copies) instead of "
                     "0.78 m below the pelvis (the G1's standing height; its clips rest the ankle link at 0)")
A = ap.parse_args()
OUT = A.out
SRC = A.src
ROBOT = A.robot_xml


def yaw(q):
  w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
  return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def qmul(a, b):
  aw, ax, ay, az = np.moveaxis(a, -1, 0); bw, bx, by, bz = np.moveaxis(b, -1, 0)
  return np.stack([aw*bw - ax*bx - ay*by - az*bz, aw*bx + ax*bw + ay*bz - az*by,
                   aw*by - ax*bz + ay*bw + az*bx, aw*bz + ax*by - ay*bx + az*bw], -1)


def main():
  L = json.loads((ANN / "swing_labels.json").read_text())["labels"]
  C = json.loads((ANN / "swing_candidates.json").read_text())["clips"]
  m = mujoco.MjModel.from_xml_path(ROBOT); d = mujoco.MjData(m)
  site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "racket_point")
  os.makedirs(OUT, exist_ok=True)
  offsets, contact_rel, kept, disp_all = [], [], 0, []
  for clip, ss in C.items():
    z = None
    if not os.path.exists(f"{SRC}/{clip}.npz"):  # the candidates also list other sessions' clips
      continue
    for s in ss:
      rec = L.get(f"{clip}_{s['frame']:05d}") or {}
      if rec.get("label") != "yes" or s.get("kind", "forehand") != A.kind:
        continue
      if ("forehand" if A.kind == "backhand" else "backhand") in rec.get("tags", []):
        continue
      if z is None:
        z = np.load(f"{SRC}/{clip}.npz"); bn = [str(x) for x in z["body_names"]]; jn = [str(x) for x in z["joint_names"]]
        Y = np.unwrap(yaw(z["body_quat_w"][:, 0])); T = len(Y)
      fps = float(z["fps"]); p = s["frame"]; a, b = p - int(round(A.start * fps)), p - int(round(A.end * fps))
      if a < 0:
        continue
      hs = [Y[k] for k in (p - int(2 * fps), p + int(0.5 * fps)) if 0 <= k < T]
      front = float(np.angle(np.mean(np.exp(1j * np.array(hs)))))
      c, sn = np.cos(-front), np.sin(-front)
      R = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])
      qz = np.array([np.cos(-front / 2), 0, 0, np.sin(-front / 2)])
      seg = {k: z[k][a:b] for k in ("joint_pos", "joint_vel")}
      seg["body_pos_w"] = z["body_pos_w"][a:b] @ R.T
      seg["body_lin_vel_w"] = z["body_lin_vel_w"][a:b] @ R.T
      seg["body_ang_vel_w"] = z["body_ang_vel_w"][a:b] @ R.T
      seg["body_quat_w"] = qmul(np.broadcast_to(qz, z["body_quat_w"][a:b].shape), z["body_quat_w"][a:b]).astype(np.float32)
      # Where and when this swing met the ball, from each preparation frame, in the net frame:
      # the in-place feed sends the ball there at that time, and the stance target is where
      # the pelvis was at that moment - so the robot is asked to move as the player moved.
      d.qpos[:] = m.qpos0; d.qpos[0:3] = z["body_pos_w"][p, 0]; d.qpos[3:7] = z["body_quat_w"][p, 0]
      for i, n in enumerate(jn):
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]] = z["joint_pos"][p, i]
      mujoco.mj_kinematics(m, d)
      racket_w = d.site_xpos[site].copy()
      floor = 0.0 if A.floor_zero else z["body_pos_w"][p, 0, 2] - 0.78
      seg["swing_ttc"] = ((p - np.arange(a, b)) / float(z["fps"])).astype(np.float32)
      seg["swing_contact"] = np.stack([np.r_[(R @ (racket_w - z["body_pos_w"][k, 0]))[:2], racket_w[2] - floor]
                                       for k in range(a, b)]).astype(np.float32)
      seg["swing_pelvis_disp"] = np.stack([(R @ (z["body_pos_w"][p, 0] - z["body_pos_w"][k, 0]))[:2]
                                           for k in range(a, b)]).astype(np.float32)
      travel = float(np.linalg.norm(seg["swing_pelvis_disp"][len(seg["swing_pelvis_disp"]) // 2]))
      disp_all.append(travel)
      if A.max_travel > 0 and travel > A.max_travel:
        continue
      seg["swing_kind"] = np.full(b - a, float(A.kind == "backhand"), dtype=np.float32)  # 1 = backhand
      np.savez(f"{OUT}/{clip}_{p:05d}.npz", fps=z["fps"], body_names=z["body_names"], joint_names=z["joint_names"], **seg)
      offsets += list(np.degrees(yaw(seg["body_quat_w"][:, 0])))
      # contact: the racket point at the peak, relative to the pelvis at the middle reset frame, front frame
      d.qpos[:] = m.qpos0; d.qpos[0:3] = z["body_pos_w"][p, 0]; d.qpos[3:7] = z["body_quat_w"][p, 0]
      for i, n in enumerate(jn):
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]] = z["joint_pos"][p, i]
      mujoco.mj_kinematics(m, d)
      mid = (a + b) // 2
      rel = R @ (d.site_xpos[site] - z["body_pos_w"][mid, 0])
      contact_rel.append([rel[0], rel[1], d.site_xpos[site][2] - (0.0 if A.floor_zero else z["body_pos_w"][mid, 0, 2] - 0.78)])
      kept += 1
  o = np.array(offsets); cr = np.array(contact_rel)
  print(f"{kept} preparation clips -> {OUT}")
  print(f"reset heading (yaw, 0 = facing the net): median {np.median(o):+.0f} deg, p10 {np.percentile(o,10):+.0f}, p90 {np.percentile(o,90):+.0f}"
        f"   [{'clockwise / right turn' if np.median(o) < 0 else 'counter-clockwise / left turn'}: "
        f"{'as expected' if (np.median(o) < 0) == (A.kind == 'forehand') else 'UNEXPECTED'} for a right-handed {A.kind}]")
  fp = np.median(cr, 0)
  print(f"contact from the reset pelvis, net frame: ahead {fp[0]:+.2f} m (p10 {np.percentile(cr[:,0],10):+.2f}, p90 {np.percentile(cr[:,0],90):+.2f}), "
        f"left {fp[1]:+.2f} m (p10 {np.percentile(cr[:,1],10):+.2f}, p90 {np.percentile(cr[:,1],90):+.2f}), height {fp[2]:.2f} m")
  json.dump({"forehand_point": [round(float(v), 3) for v in fp]}, open(f"{OUT}/forehand_point.json", "w"))
  da = np.array(disp_all)
  print(f"pelvis travel from the preparation to the contact: median {np.median(da):.2f} m, p25 {np.percentile(da,25):.2f}, p75 {np.percentile(da,75):.2f}, p90 {np.percentile(da,90):.2f}")
  for lim in (0.4, 0.6, 0.8, 1.0):
    print(f"   swings with at most {lim:.1f} m of travel: {int(np.sum(da <= lim))}/{len(da)}")


if __name__ == "__main__":
  main()
