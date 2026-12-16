"""Side-by-side video of a G1 source clip (AdaPT npz) and its retarget onto another robot (GMR pkl),
both kinematic, same camera distance (so the size difference shows), side-on to the clip's travel.

    MUJOCO_GL=egl $GMR_ROOT/.venv/bin/python tools/render_retarget_compare.py \
        --src data/amp_runs_v1 --dst data/runs_adam_v1_pkl --out videos/references/runs_adam_v1.mp4 \
        dash_p090_D3.0_v3.0_s0_x1.00 shuttle_p090_D2.5-5.5_v3.5_s0_x1.00
"""

from __future__ import annotations
from _paths import ADAPT

import argparse
import pickle
from pathlib import Path

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

from general_motion_retargeting.params import ROBOT_XML_DICT

G1_XML = str(ADAPT / "src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1_rightracket.xml")


def load_scene(xml: str) -> mujoco.MjModel:
  spec = mujoco.MjSpec.from_file(xml)
  tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                         rgb1=[0.32, 0.36, 0.40], rgb2=[0.42, 0.46, 0.50], width=256, height=256)
  mat = spec.add_material(name="grid")
  mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
  mat.texrepeat = [50, 50]
  spec.worldbody.add_geom(name="floor_vis", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[50, 50, 0.1],
                          material="grid", contype=0, conaffinity=0)
  spec.worldbody.add_light(pos=[0, 0, 6], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.7, 0.7, 0.7])
  spec.visual.global_.offwidth = 1280; spec.visual.global_.offheight = 720
  return spec.compile()


def g1_qpos(model: mujoco.MjModel, d) -> np.ndarray:
  bn = [str(x) for x in d["body_names"]]; jn = [str(x) for x in d["joint_names"]]
  p = bn.index("pelvis"); T = d["joint_pos"].shape[0]
  q = np.zeros((T, model.nq)); q[:, 3] = 1.0
  q[:, :3] = d["body_pos_w"][:, p]; q[:, 3:7] = d["body_quat_w"][:, p]  # wxyz
  for j, name in enumerate(jn):
    q[:, model.jnt_qposadr[model.joint(name).id]] = d["joint_pos"][:, j]
  return q


def adam_qpos(model: mujoco.MjModel, m) -> np.ndarray:
  q = np.zeros((len(m["dof_pos"]), model.nq))
  q[:, :3] = m["root_pos"]; q[:, 3:7] = np.asarray(m["root_rot"])[:, [3, 0, 1, 2]]; q[:, 7:] = m["dof_pos"]
  return q


def label(img: np.ndarray, lines: list[str]) -> np.ndarray:
  img = np.ascontiguousarray(img)
  for i, s in enumerate(lines):
    y = 28 + 26 * i
    cv2.putText(img, s, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
  return img


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--src", required=True); ap.add_argument("--dst", required=True); ap.add_argument("--out", required=True)
  ap.add_argument("--robot", default="pnd_adam_tennis"); ap.add_argument("--slow", type=float, default=1.0)
  ap.add_argument("clips", nargs="+")
  a = ap.parse_args()
  mg, mr = load_scene(G1_XML), load_scene(str(ROBOT_XML_DICT[a.robot]))
  dg, dr = mujoco.MjData(mg), mujoco.MjData(mr)
  W, H = 640, 540
  rg, rr = mujoco.Renderer(mg, H, W), mujoco.Renderer(mr, H, W)
  cam = mujoco.MjvCamera(); cam.distance = 4.2; cam.elevation = -10.0
  writer = None
  for clip in a.clips:
    src = np.load(Path(a.src) / f"{clip}.npz"); fps = float(np.asarray(src["fps"]).reshape(-1)[0])
    with (Path(a.dst) / f"{clip}.pkl").open("rb") as f:
      dst = pickle.load(f)
    qg, qr = g1_qpos(mg, src), adam_qpos(mr, dst)
    T = min(len(qg), len(qr))
    disp = qg[T - 1, :2] - qg[0, :2]
    far = np.argmax(np.linalg.norm(qg[:T, :2] - qg[0, :2], axis=-1))
    disp = qg[far, :2] - qg[0, :2]
    cam.azimuth = np.degrees(np.arctan2(disp[1], disp[0])) - 90.0  # side-on, travel to the right
    vg = np.linalg.norm(np.diff(qg[:T, :2], axis=0), axis=-1) * fps
    vr = np.linalg.norm(np.diff(qr[:T, :2], axis=0), axis=-1) * fps
    if writer is None:
      writer = imageio.get_writer(a.out, fps=fps / a.slow, macro_block_size=1, quality=8)
    for t in range(T):
      frames = []
      for m, dd, r, q, v, name in ((mg, dg, rg, qg, vg, "G1 source"), (mr, dr, rr, qr, vr, "Adam retarget")):
        dd.qpos[:] = q[t]; mujoco.mj_forward(m, dd)
        cam.lookat[:] = [q[t, 0], q[t, 1], 0.75]
        r.update_scene(dd, camera=cam)
        sp = v[min(t, len(v) - 1)]
        frames.append(label(r.render(), [name, f"{clip}", f"t {t / fps:4.2f} s  pelvis {sp:4.2f} m/s"]))
      writer.append_data(np.concatenate(frames, axis=1))
    print(f"{clip}: {T} frames, peak G1 {vg.max():.2f} / Adam {vr.max():.2f} m/s", flush=True)
  writer.close()
  print(f"wrote {a.out}")


if __name__ == "__main__":
  main()
