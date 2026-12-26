"""Gate 1: compare the compiled model with the URDFs, then test holding, hand motion and closing."""
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from x2pp.model.build_hybrid import SRC, urdf_info
from x2pp.names import ARMS, HAND, JAW, JAW2, JAW_STROKE

HOME_L = [0.1, 0.25, 0.0, -2.0, 0.0, 0.0, 0.0]     # forearms raised so that the hands are clear of the desk


def main():
    m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/robot/scene.xml"))
    d = mujoco.MjData(m)
    info = urdf_info(SRC / "X2-Ultra_omnihand.urdf")
    ok = True
    print(f"{'joint':28s}{'lower':>8s}{'upper':>8s}{'torque':>8s}{'mass':>8s}  matches URDF")
    for n in ARMS + HAND:
        j = m.joint(n)
        a = m.actuator(n)
        same = np.allclose(j.range, [info[n]["lower"], info[n]["upper"]], atol=1e-4)
        if n in ARMS:
            same &= bool(np.isclose(a.forcerange[1], info[n]["effort"]))
        ok &= same
        print(f"{n:28s}{j.range[0]:8.3f}{j.range[1]:8.3f}{a.forcerange[1]:8.2f}{m.body_mass[j.bodyid[0]]:8.3f}  {same}")
    q = np.array(HOME_L + [HOME_L[0], -HOME_L[1], 0, HOME_L[3], 0, 0, 0])
    ids = [m.joint(n).qposadr[0] for n in ARMS]
    dof = [m.joint(n).dofadr[0] for n in ARMS]

    def reset():
        mujoco.mj_resetData(m, d)
        d.qpos[ids] = q
        d.ctrl[:14] = q
        d.ctrl[24] = JAW_STROKE
        mujoco.mj_forward(m, d)

    reset()
    v = []
    for i in range(1800):
        mujoco.mj_step(m, d)
        if i > 1200:
            v.append(np.abs(d.qvel[dof]).max())
    err = np.abs(d.qpos[ids] - q).max()
    print(f"hold 3 s: max joint error {err:.4f} rad, max residual speed {max(v):.5f} rad/s")
    ok &= err < 0.02 and max(v) < 0.01
    for k, n in enumerate(HAND):
        reset()
        lo, hi = m.joint(n).range
        tgt = hi if abs(hi) > abs(lo) else lo
        d.ctrl[14 + k] = 0.9 * tgt
        for _ in range(600):
            mujoco.mj_step(m, d)
        got = d.joint(n).qpos[0]
        cp = [(x, round(float(d.joint(x).qpos[0] / got), 2), info[x]["mimic"][1]) for x in info
              if info[x]["mimic"] and info[x]["mimic"][0] == n]
        good = abs(got - .9 * tgt) < 0.06
        ok &= good
        print(f"  {n:22s} target {.9 * tgt:6.2f} reached {got:6.2f} {'ok' if good else 'BAD'} coupled {cp}")
    reset()
    for n in range(14, 24):
        r = m.actuator_ctrlrange[n]
        d.ctrl[n] = r[1] if abs(r[1]) > abs(r[0]) else r[0]
    d.ctrl[24] = 0
    peak = 0
    for i in range(1800):
        mujoco.mj_step(m, d)
        if i > 1200:
            peak = max(peak, np.abs(d.qvel[:32]).max())
    print(f"full close: residual speed {peak:.4f} rad/s, warnings {sum(w.number for w in d.warning)}, "
          f"jaws {d.joint(JAW).qpos[0]:.4f} {d.joint(JAW2).qpos[0]:.4f}")
    ok &= peak < 0.05
    print("GATE 1", "PASS" if ok else "FAIL")
    if "--render" in sys.argv:
        import imageio
        r = mujoco.Renderer(m, 480, 640)
        reset()
        d.joint("bottle_free").qpos[:3] = [.33, .2, .751]
        d.joint("box_free").qpos[:3] = [.33, -.2, .751]
        mujoco.mj_forward(m, d)
        ims = []
        for c in ("overview", "side", "head_rgbd"):
            r.update_scene(d, c)
            ims.append(r.render().copy())
        imageio.imwrite(ROOT / "results/model.png", np.hstack(ims))
        r.close()


main()
