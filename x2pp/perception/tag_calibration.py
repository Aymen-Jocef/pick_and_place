"""Measure the tag36h11 pose error on rendered head camera images and compare it with the assumed noise.

    MUJOCO_GL=egl python -m x2pp.perception.tag_calibration --episodes 20
Frames come from expert episodes, so the hand and the motion of the object are included. Image noise and blur are added.
"""
import argparse
import json

import cv2
import mujoco
import numpy as np
from pupil_apriltags import Detector

from x2pp.env.sim import OBJECTS, ROOT, PickPlaceEnv, canonical
from x2pp.expert.ik import rot_err
from x2pp.expert.scripted import Expert

W, H = 640, 480
CV = np.diag([1.0, -1.0, -1.0])     # MuJoCo camera axes -> OpenCV camera axes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    a = ap.parse_args()
    env = PickPlaceEnv()
    f = H / 2 / np.tan(np.deg2rad(env.m.cam_fovy[env.cam]) / 2)
    det = Detector(families="tag36h11", nthreads=2, quad_decimate=1.0)
    r = mujoco.Renderer(env.m, H, W)
    rng = np.random.default_rng(0)
    sc = env.cfg["scene"]
    out = {}
    for tid, obj in enumerate(OBJECTS):
        size = 0.8 * sc[obj + "_tag"]       # black square without the white border
        P, Rz, n, vis, det_vis, false_vis = [], [], 0, 0, 0, 0
        for ep in range(a.episodes // 2):
            env.reset(90000 + ep, obj)
            ex, act = Expert(env), env.action
            while not env.done():
                act = ex.act(act)
                env.step(act)
                if env.n // 20 % 9:
                    continue
                r.update_scene(env.d, "head_rgbd")
                g = cv2.cvtColor(r.render(), cv2.COLOR_RGB2GRAY)
                g = cv2.GaussianBlur(g, (3, 3), 0.7).astype(float) + rng.normal(0, 4, g.shape)
                res = [t for t in det.detect(np.clip(g, 0, 255).astype(np.uint8), True, (f, f, W / 2, H / 2), size)
                       if t.tag_id == tid and t.decision_margin > 30]
                n += 1
                v = env.tag_visible()
                vis += v
                det_vis += v and bool(res)
                false_vis += (not v) and bool(res)
                if not res:
                    continue
                p, R = env.obj_pose()
                C = env.d.cam_xmat[env.cam].reshape(3, 3) @ CV
                Rt = C @ res[0].pose_R @ CV         # the detector's tag z axis points into the tag
                pt = env.d.cam_xpos[env.cam] + C @ res[0].pose_t[:, 0]
                P.append(pt - Rt[:, 2] * (env.tag_h[obj] + 0.0011) - p)
                Rz.append(rot_err(canonical(Rt, obj if obj == "bottle" else "box"), canonical(R, obj)))
        P, Rz = np.array(P), np.rad2deg(np.array(Rz))
        tagz = np.abs(P)
        out[obj] = dict(frames=n, visible_model=vis / n, detected_when_visible=det_vis / max(vis, 1), detected_when_not=false_vis,
                        pos_mean_mm=(1e3 * P.mean(0)).round(2).tolist(), pos_std_mm=(1e3 * P.std(0)).round(2).tolist(),
                        pos_p95_mm=round(1e3 * float(np.percentile(np.linalg.norm(P, axis=1), 95)), 2),
                        rot_std_deg=Rz.std(0).round(2).tolist(), rot_p95_deg=round(float(np.percentile(np.linalg.norm(Rz, axis=1), 95)), 2))
        print(obj, json.dumps(out[obj]))
    r.close()
    (ROOT / "results/tag_calibration.json").write_text(json.dumps(out, indent=1))


main()
