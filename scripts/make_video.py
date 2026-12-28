"""Video (under 3 minutes): policy rollouts from results/final.json, with randomisation values and real failures.

Every clip is a re-run of a seed of the final evaluation; the outcome shown is the one measured in the re-run.
"""
import json
import sys
from pathlib import Path

import cv2
import imageio
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from x2pp.env.sim import PickPlaceEnv
from x2pp.eval.evaluate import classify
from x2pp.policy.runner import PolicyRunner

W, H, FPS = 1280, 720, 30
FONT = cv2.FONT_HERSHEY_SIMPLEX


def text(img, s, xy, k=.6, col=(255, 255, 255)):
    """One line on a dark strip."""
    t = 1 if k < .7 else 2
    (w, h), b = cv2.getTextSize(s, FONT, k, t)
    x0, y0, x1, y1 = max(xy[0] - 6, 0), max(xy[1] - h - 6, 0), xy[0] + w + 6, xy[1] + b + 2
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * .35).astype(np.uint8)
    cv2.putText(img, s, xy, FONT, k, col, t, cv2.LINE_AA)


def card(wr, lines, sec):
    img = np.full((H, W, 3), 32, np.uint8)
    for i, (s, k) in enumerate(lines):
        cv2.putText(img, s, (80, 200 + 62 * i), FONT, k, (240, 240, 240), 2 if k > .9 else 1, cv2.LINE_AA)
    for _ in range(int(sec * FPS)):
        wr.append_data(img)


def rollout(env, pol, r, big, small, seed, obj, note=""):
    obs = env.reset(seed, obj)
    pol.reset()
    p, frames, lifted = env.params, [], False
    while not env.done():
        a = pol.act(obs)
        env.safety.check_policy(a, obs)
        if env.safety.stopped:
            a = np.r_[env.safety.cmd[:14], env.safety.hand_open, 1.0, .5]
        obs = env.step(a)
        lifted |= env.obj_pose()[0][2] > env.desk_z + .03
        big.update_scene(env.d, "side" if obj == "bottle" else "overview")
        img = big.render().copy()
        small.update_scene(env.d, "head_rgbd")
        img[H - 250:H - 10, W - 330:W - 10] = small.render()[::-1, ::-1]          # the URDF mounts this camera turned by 180 degrees
        text(img, "head camera (turned upright)", (W - 322, H - 262), .5)
        for i, s in enumerate(q for q in (f"{obj}, seed {seed}   t = {env.t:4.1f} s   real time x1",
                               f"mass {1e3 * p['mass']:.0f} g   friction {p['friction']:.2f}   latency {1e3 * p['latency']:.0f} ms",
                               f"pose rate {1 / p['pose_period']:.0f} Hz   pose age {1e3 * p['pose_age']:.0f} ms   camera error "
                               f"{1e3 * np.linalg.norm(p['cam_pos']):.0f} mm, {np.rad2deg(np.linalg.norm(p['cam_rot'])):.1f} deg", note) if q):
            text(img, s, (20, 34 + 32 * i), .6)
        frames.append(img)
    kind = classify(env, lifted, env.obj_pose()[1][2, 2] < .85)
    for _ in range(FPS):
        f = frames[-1].copy()
        text(f, ("SUCCESS" if kind == "success" else f"FAILURE: {kind}"), (20, H - 30), 1.2, (90, 255, 90) if kind == "success" else (255, 90, 90))
        frames.append(f)
    return kind, frames


def main():
    res = json.loads((ROOT / "results/final.json").read_text())
    eps, S = res["episodes"], res["summary"]
    env, pol = PickPlaceEnv(), PolicyRunner.load(ROOT / res["policy"])
    env.safety.obs_mean, env.safety.obs_std = pol.n["obs_mean"], pol.n["obs_std"]
    big, small = mujoco.Renderer(env.m, H, W), mujoco.Renderer(env.m, 240, 320)
    out = ROOT / "results/video.mp4"
    n = 0
    with imageio.get_writer(out, fps=FPS, codec="libx264", quality=7, macro_block_size=8) as wr:
        card(wr, [("AgiBot X2 Ultra: learned pick and place in MuJoCo", 1.2), ("OmniHand (left) wraps a 50 cl bottle, OmniPicker (right) grips an 8 cm box", .8),
                  ("Learned action-chunking policy. Input: joint states and simulated tag poses", .8), ("Every scene is randomised. Contact only, no attachment", .8)], 5)
        for o in ("bottle", "box"):
            good = [e for e in eps if e["obj"] == o and e["ok"]]
            pick = sorted(good, key=lambda e: e["mass"])
            for e in (pick[2], pick[len(pick) // 2], pick[-3]):
                k, fr = rollout(env, pol, None, big, small, e["seed"], o)
                print(o, e["seed"], k, len(fr) / FPS, flush=True)
                for f in fr:
                    wr.append_data(f)
                n += len(fr)
        bad = [e for e in eps if not e["ok"]]
        seen, shown = set(), 0
        if bad:
            card(wr, [("Failures from the same evaluation", 1.2)], 2)
        for e in bad:
            if e["kind"] in seen or shown == 3:
                continue
            seen.add(e["kind"])
            shown += 1
            k, fr = rollout(env, pol, None, big, small, e["seed"], e["obj"], "from the failure list of the evaluation")
            print("failure", e["obj"], e["seed"], e["kind"], "->", k, len(fr) / FPS, flush=True)
            for f in fr:
                wr.append_data(f)
            n += len(fr)
        card(wr, [("Final evaluation, unseen seeds", 1.2)] + [(f"{o}: {s['success']} / {s['n']}   (95 % interval {100 * s['ci95'][0]:.0f} to {100 * s['ci95'][1]:.0f} %)", 1.0)
                                                             for o, s in S.items()], 5)
    big.close(); small.close()
    total = n / FPS + 5 + 5 + (2 if bad else 0)
    print(f"{out}: {total:.0f} s")
    assert total < 180, "the video must stay under 3 minutes"


main()
