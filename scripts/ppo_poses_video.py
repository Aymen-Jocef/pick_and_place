"""Video of successful and failed tries from different start poses. The clips are re-runs of fixed seeds, chosen by hand; the outcome shown is
the one of the re-run, and the last card gives the measured success rates. Clips are rendered in parallel, then joined."""
import json
import subprocess
import sys
import tempfile
from multiprocessing import get_context
from pathlib import Path

import cv2
import imageio
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# ---- what differs between the two methods
NAME, POLICY, OUT = "PPO", "checkpoints/ppo_both.onnx", "results/ppo_video_poses.mp4"
FINAL, PLACEMENT = "results/ppo_final_both.json", "results/ppo_placement.json"
SPEED, LONG = 0.5, 4.0                                             # playback speed; after LONG seconds an episode is shown 3 times faster
FAILED = [("box", 2100045), ("box", 700064), ("box", 700031)]
NOTE = ["box only: the bottle had no failure in 200 test episodes"]
# ---- the same for both methods
GOOD = [("bottle", 2000088), ("bottle", 2000004), ("bottle", 2000013), ("box", 2100058), ("box", 2100064), ("box", 2100012)]
FAR = [("bottle", 8000007), ("box", 8000034), ("bottle", 8000057), ("box", 8000049)]          # start up to 12 cm from the centre
W, H, FPS, FONT = 1280, 720, 30, cv2.FONT_HERSHEY_SIMPLEX
GREEN, RED = (90, 230, 90), (255, 90, 90)


def text(img, s, xy, k=.6, col=(255, 255, 255)):
    """One line on a dark strip."""
    t = 1 if k < .7 else 2
    (w, h), b = cv2.getTextSize(s, FONT, k, t)
    x0, y0, x1, y1 = max(xy[0] - 6, 0), max(xy[1] - h - 6, 0), xy[0] + w + 6, xy[1] + b + 2
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * .35).astype(np.uint8)
    cv2.putText(img, s, xy, FONT, k, col, t, cv2.LINE_AA)


def writer(path):
    return imageio.get_writer(path, fps=FPS, codec="libx264", quality=7, macro_block_size=8)


def card(path, lines, sec):
    img = np.full((H, W, 3), 32, np.uint8)
    for i, (s, k) in enumerate(lines):
        cv2.putText(img, s, (80, 170 + 62 * i), FONT, k, (240, 240, 240), 2 if k > .9 else 1, cv2.LINE_AA)
    with writer(path) as wr:
        for _ in range(int(sec * FPS)):
            wr.append_data(img)


def top_view(env, obj):
    """Desk from above, robot at the bottom: trained start areas, tray and the start pose of this episode."""
    sc, p, s, w, h = env.cfg["scene"], env.params, 380.0, 260, 190
    img = np.full((h, w, 3), 45, np.uint8)
    px = lambda q: np.array([w / 2 - s * q[1], h - s * (q[0] - .16)])
    poly = lambda c, half, a, col, fill: (cv2.fillPoly if fill else lambda i, q, k: cv2.polylines(i, q, True, k, 1, cv2.LINE_AA))(
        img, [np.int32([px(np.array(c) + np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ (np.array(half) * v)) for v in ((1, 1), (1, -1), (-1, -1), (-1, 1))])], col)
    for o in ("bottle", "box"):
        poly(sc[o + "_zone"], (.06, .06), 0, (230, 230, 230) if o == obj else (110, 110, 110), False)
    poly(p["tray"], np.array(sc["tray_inner"]) / 2, np.deg2rad(sc["tray_yaw_deg"]), (60, 120, 220), True)
    if obj == "box":
        poly(p["xy"], (sc["box_size"] / 2,) * 2, p["yaw"], (222, 170, 100), True)
    else:
        cv2.circle(img, tuple(int(v) for v in px(p["xy"])), int(s * sc["bottle_radius"]), (120, 200, 255), -1, cv2.LINE_AA)
    cv2.putText(img, "robot", (w // 2 - 18, h - 5), FONT, .4, (200, 200, 200), 1, cv2.LINE_AA)
    return img


def clip(a):
    path, obj, seed, group, far = a
    import mujoco
    from x2pp.env.sim import PickPlaceEnv, load_cfg
    from x2pp.eval.evaluate import classify
    from x2pp.policy.runner import PolicyRunner
    env, pol = PickPlaceEnv(rand_cfg={**load_cfg("randomisation"), **(dict(object_xy=.12) if far else {})}), PolicyRunner.load(ROOT / POLICY)
    env.safety.obs_mean, env.safety.obs_std = pol.n["obs_mean"], pol.n["obs_std"]
    big, small = mujoco.Renderer(env.m, H, W), mujoco.Renderer(env.m, 240, 320)
    obs = env.reset(seed, obj)
    pol.reset()
    p, sc, view, last, lifted = env.params, env.cfg["scene"], top_view(env, obj), None, False
    dx, dy = (p["xy"] - np.array(sc[obj + "_zone"])) * 100
    turn = np.degrees(p["yaw"]) - (sc["box_yaw_deg"] if obj == "box" else 0)
    where = f"start: {abs(dx):.0f} cm {'farther' if dx > 0 else 'nearer'}, {abs(dy):.0f} cm to the robot's {'left' if dy > 0 else 'right'}, turned {turn:.0f} deg"
    with writer(path) as wr:
        def draw(e):
            nonlocal last
            speed = SPEED if e.t <= LONG else 3.0
            if e.n % round(20 * speed):                            # physics runs at 600 Hz
                return
            big.update_scene(e.d, "side" if obj == "bottle" else "overview")
            img = big.render().copy()
            small.update_scene(e.d, "head_rgbd")
            img[H - 250:H - 10, W - 330:W - 10] = small.render()[::-1, ::-1]          # the URDF mounts this camera turned by 180 degrees
            text(img, "head camera (turned upright)", (W - 322, H - 262), .5)
            img[34:34 + view.shape[0], W - 10 - view.shape[1]:W - 10] = view
            text(img, "start pose, seen from above", (W - 262, 22), .5)
            for i, (s, k) in enumerate(((f"{NAME}: {group}", .75), (f"{obj}, {where}", .6), (f"seed {seed}   t = {e.t:4.1f} s   speed x{speed:g}", .6))):
                text(img, s, (20, 36 + 34 * i), k)
            wr.append_data(img)
            last = img

        env.on_physics = draw
        while not env.done():
            act = pol.act(obs)
            env.safety.check_policy(act, obs)
            if env.safety.stopped:
                act = np.r_[env.safety.cmd[:14], env.safety.hand_open, 1.0, .5]
            obs = env.step(act)
            lifted |= env.obj_pose()[0][2] > env.desk_z + .03
        kind = classify(env, lifted, env.obj_pose()[1][2, 2] < .85)
        ok = kind == "success"
        text(last, "SUCCESS" if ok else f"FAILURE: {kind}", (20, H - 30), 1.2, GREEN if ok else RED)
        cv2.rectangle(last, (0, 0), (W - 1, H - 1), GREEN if ok else RED, 8)
        for _ in range(int(1.5 * FPS)):
            wr.append_data(last)
    big.close(); small.close()
    return obj, seed, group, where, kind


def main():
    S, P = json.loads((ROOT / FINAL).read_text())["summary"], json.loads((ROOT / PLACEMENT).read_text())
    far = {o: [sum(int(P[f"{o} position"][k].split("/")[i]) for k in ("8 to 10 cm", "10 to 12 cm")) for i in (0, 1)] for o in ("bottle", "box")}
    slow = "" if SPEED == 1 else f", shown at x{SPEED:g} speed"
    parts = [("card", [(f"X2 Ultra pick and place: {NAME}", 1.2), ("Different start poses of the bottle and the box, in MuJoCo", .9), (f"Successes and failures, chosen by hand{slow}", .8),
                       ("The map shows the start pose; the white square is the trained area", .8)], 5),
             ("card", [("1. Successful tries inside the trained area", 1.1), ("up to 6 cm from the centre", .8)], 2)]
    parts += [("clip", o, s, "trained area", False) for o, s in GOOD]
    parts += [("card", [("2. Failed tries inside the trained area", 1.1), ("rare: chosen from all test episodes", .8)] + [(n, .8) for n in NOTE], 3)]
    parts += [("clip", o, s, "trained area", False) for o, s in FAILED]
    parts += [("card", [("3. Outside the trained area", 1.1), ("7 to 12 cm from the centre: two successes, two failures", .8)], 3)]
    parts += [("clip", o, s, "outside the trained area", True) for o, s in FAR]
    parts += [("card", [("Measured success rates", 1.2)] + [(f"{o}, trained area: {S[o]['success']} / {S[o]['n']}", .9) for o in S]
               + [(f"{o}, 8 to 12 cm from the centre: {far[o][0]} / {far[o][1]}", .9) for o in far] + [("Simulation only", .8)], 6)]
    with tempfile.TemporaryDirectory() as tmp:
        files = [f"{tmp}/{i:02d}.mp4" for i in range(len(parts))]
        for f, q in zip(files, parts):
            if q[0] == "card":
                card(f, q[1], q[2])
        with get_context("spawn").Pool(4) as pool:
            done = pool.map(clip, [(f, *q[1:]) for f, q in zip(files, parts) if q[0] == "clip"], chunksize=1)
        for r in done:
            print(*r, sep=" | ")
        want = ["success"] * len(GOOD) + ["failure"] * len(FAILED) + ["success", "success", "failure", "failure"]
        assert [("success" if r[4] == "success" else "failure") for r in done] == want, "a re-run ended differently from its section title"
        Path(f"{tmp}/list.txt").write_text("".join(f"file '{f}'\n" for f in files))
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{tmp}/list.txt", "-c", "copy", "-movflags", "+faststart", str(ROOT / OUT)], check=True)
    print(OUT)


if __name__ == "__main__":
    main()
