"""Retarget G1 clips (AdaPT npz: body_pos_w / body_quat_w of the G1's links) onto another G1-named robot
with GMR, emitting GMR-style pickles for gmr_pkl_to_adapt_npz.py.

The G1's own links stand in for the "human": positions are scaled about the pelvis by the robots'
leg-length ratio (so the stride, the root path and the speed scale with the legs), legs / pelvis /
torso follow the G1 links' orientations through offsets taken at both robots' zero pose (both stand
straight-legged there), and the arms follow elbow and wrist positions only (zero poses differ there).

    $GMR_ROOT/.venv/bin/python tools/retarget_g1_to_robot.py \
        --src data/amp_runs_v1 --dst data/runs_adam_v1_pkl --robot pnd_adam_tennis
"""

from __future__ import annotations
from _paths import ADAPT

import argparse
import json
import pickle
import tempfile
from pathlib import Path

import mujoco
import numpy as np

from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting import params as gmr_params
from general_motion_retargeting.params import ROBOT_XML_DICT
from retarget_tennis_mocap import body_states_from_qpos
from retarget_smpl_clips import ground_qpos

G1_XML = str(ADAPT / "src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1_rightracket.xml")
LEGS = ("hip_roll_link", "knee_link", "ankle_roll_link")
ROT_BODIES = ["pelvis", "torso_link"] + [f"{s}_{b}" for s in ("left", "right") for b in LEGS]
POS_BODIES = {"pelvis": 100, "left_ankle_roll_link": 100, "right_ankle_roll_link": 100,
              "left_elbow_link": 20, "right_elbow_link": 20, "left_wrist_yaw_link": 20, "right_wrist_yaw_link": 20}


def zero_pose(xml: str) -> dict:
  m = mujoco.MjModel.from_xml_path(xml); d = mujoco.MjData(m)
  d.qpos[:] = 0.0; d.qpos[3] = 1.0; mujoco.mj_forward(m, d)
  return {m.body(i).name: (d.xpos[i].copy(), d.xquat[i].copy()) for i in range(m.nbody)}


def quat_mul(a, b):
  w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
  return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                   w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


def quat_conj(q):
  return np.array([q[0], -q[1], -q[2], -q[3]])


def leg_length(z: dict) -> float:
  return float(np.mean([z["pelvis"][0][2] - z[f"{s}_ankle_roll_link"][0][2] for s in ("left", "right")]))


def build_ik_config(robot_xml: str) -> tuple[str, float]:
  zg, zr = zero_pose(G1_XML), zero_pose(robot_xml)
  ratio = leg_length(zr) / leg_length(zg)
  table = {}
  for b in sorted(set(ROT_BODIES) | set(POS_BODIES)):
    rw = 10 if b in ROT_BODIES else 0
    off = quat_mul(quat_conj(zg[b][1]), zr[b][1]) if b in ROT_BODIES else np.array([1.0, 0, 0, 0])
    table[b] = [b, POS_BODIES.get(b, 0), rw, [0.0, 0.0, 0.0], [float(x) for x in off]]
  cfg = {"robot_root_name": "pelvis", "human_root_name": "pelvis", "ground_height": 0.0,
         "human_height_assumption": 1.0, "use_ik_match_table1": True, "use_ik_match_table2": False,
         "human_scale_table": {b: ratio for b in table}, "ik_match_table1": table, "ik_match_table2": {}}
  path = Path(tempfile.gettempdir()) / f"g1_to_robot_{Path(robot_xml).stem}.json"
  path.write_text(json.dumps(cfg, indent=1))
  return str(path), ratio


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--src", required=True); ap.add_argument("--dst", required=True)
  ap.add_argument("--robot", default="pnd_adam_tennis"); ap.add_argument("--limit", type=int, default=0)
  ap.add_argument("--shard", default="0/1", help="i/n: every n-th clip from the i-th")
  a = ap.parse_args()
  robot_xml = str(ROBOT_XML_DICT[a.robot])
  cfg_path, ratio = build_ik_config(robot_xml)
  gmr_params.IK_CONFIG_DICT.setdefault("g1", {})[a.robot] = cfg_path
  print(f"leg-length ratio {a.robot}/G1 = {ratio:.3f}; IK config {cfg_path}")
  model = mujoco.MjModel.from_xml_path(robot_xml)
  dst = Path(a.dst); dst.mkdir(parents=True, exist_ok=True)
  si, sn = (int(x) for x in a.shard.split("/"))
  files = sorted(Path(a.src).glob("*.npz"))[: a.limit or None][si::sn]
  for f in files:
    d = np.load(f); names = [str(x) for x in d["body_names"]]; fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    idx = {b: names.index(b) for b in set(ROT_BODIES) | set(POS_BODIES)}
    rt = GMR(actual_human_height=1.0, src_human="g1", tgt_robot=a.robot)
    qpos = []
    for t in range(d["body_pos_w"].shape[0]):
      frame = {b: (d["body_pos_w"][t, i].astype(np.float64), d["body_quat_w"][t, i].astype(np.float64)) for b, i in idx.items()}
      qpos.append(rt.retarget(frame))
    qpos = np.stack(qpos)
    shift = ground_qpos(model, qpos)
    pos, quat, lin_vel, ang_vel, bnames = body_states_from_qpos(model, qpos, fps)
    motion = {"fps": fps, "root_pos": qpos[:, :3].astype(np.float32), "root_rot": qpos[:, 3:7][:, [1, 2, 3, 0]].astype(np.float32),
              "dof_pos": qpos[:, 7:].astype(np.float32), "link_position": pos, "link_orientation": quat,
              "link_velocity": lin_vel, "link_angular_velocity": ang_vel, "link_body_list": bnames,
              "source_clip": f.stem, "human_height": ratio, "ground_shift": shift}
    with (dst / f"{f.stem}.pkl").open("wb") as fh:
      pickle.dump(motion, fh)
    v = np.linalg.norm(np.diff(qpos[:, :2], axis=0), axis=-1) * fps
    print(f"{f.stem}: {len(qpos)} frames, root speed p50/max {np.median(v):.2f}/{v.max():.2f} m/s, ground shift {shift:+.3f}", flush=True)


if __name__ == "__main__":
  main()
