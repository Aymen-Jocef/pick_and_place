"""OmniPicker checks: linkage against the closed-form geometry, stroke, adaptation and grip force on a 8 cm box.
Writes results/gripper.json; --render also writes results/gripper.png"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from x2pp.env.sim import HOME
from x2pp.names import ARMS, JAW, JAW2

m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/robot/scene.xml"))
m.opt.gravity[:] = 0
arm, act = [m.joint(n).qposadr[0] for n in ARMS], m.actuator(JAW).id
base, box = m.body("R_omnipicker_base_link").id, m.body("box").id
frame = lambda d: (d.xpos[base], d.xmat[base].reshape(3, 3))


def new():
    d = mujoco.MjData(m)
    d.qpos[arm] = d.ctrl[:14] = HOME
    mujoco.mj_forward(m, d)
    return d


def pad(d, side):
    """Pad tip and pad normal in the gripper frame."""
    p, R = frame(d)
    b = d.body(f"R_hand_{side}3_Link")
    X = b.xmat.reshape(3, 3)
    s = 1 if side == "narrow" else -1
    tip = R.T @ (b.xpos + X @ [0.047, -s * 0.0222, 0] - p)
    return tip, R.T @ (X @ [0, -s, 0])


def geometry(q):
    """Tip half gap [mm] and pad angle [deg] of the four-bar linkage, coupler against its stop."""
    A, D, L = np.array([48.97, 2.811]), np.array([17.37, 2.133]), np.hypot(31.6, 9.722)
    B = np.array([[np.cos(q), -np.sin(q)], [np.sin(q), np.cos(q)]]) @ A
    v = D - B
    r = np.hypot(*v)
    a = (10.4 ** 2 - L ** 2 + r * r) / (2 * r)
    C = B + a * v / r + np.sqrt(10.4 ** 2 - a * a) * np.array([-v[1], v[0]]) / r
    t = np.arctan2(*(C - B)[::-1]) + np.pi / 2
    return (B + np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ [47, -22.2])[1] + 19.5, np.degrees(t)


out, rows, d = {}, [], new()
for q in np.linspace(0, 1, 11):
    d.ctrl[act] = -q
    for _ in range(600):
        mujoco.mj_step(m, d)
    (tn, nn), (tw, nw) = pad(d, "narrow"), pad(d, "wide")
    qq = -d.joint(JAW).qpos[0]
    g, ang = geometry(qq)
    loop = np.linalg.norm(d.efc_pos[:6].reshape(2, 3), axis=1).max() if d.nefc else 0
    rows.append((qq, -tn[1] * 1e3, tw[1] * 1e3, g, np.degrees(np.arcsin(np.clip(nn @ [0, 0, 1], -1, 1))), ang, tn[2] * 1e3, d.joint(JAW2).qpos[0]))
    print("crank %.3f | tip half gap narrow %.1f wide %.1f geometry %.1f mm | pad angle %.1f geometry %.1f deg | tip z %.1f | wide crank %.3f" % rows[-1])
r = np.array(rows)
out["stroke_mm"] = round(float((r[:, 1] + r[:, 2]).max()), 1)
out["largest_error_against_geometry"] = dict(mm=round(float(np.abs(r[:, 1] - r[:, 3]).max()), 2), deg=round(float(np.abs(np.abs(r[:, 4]) - np.abs(r[:, 5])).max()), 2))
images = []
for depth in (0.132, 0.140, 0.148, 0.156):         # distance of the box centre from the gripper flange
    d = new()
    d.ctrl[act] = -1
    for _ in range(600):
        mujoco.mj_step(m, d)
    p, R = frame(d)
    j = d.joint("box_free")
    X = np.column_stack([R[:, 2], R[:, 1], -R[:, 0]])
    q4 = np.zeros(4)
    mujoco.mju_mat2Quat(q4, X.flatten())
    j.qpos[:3], j.qpos[3:] = p + R @ [0, 0, depth] - 0.04 * X[:, 2], q4
    d.ctrl[act] = 0
    mujoco.mj_forward(m, d)
    d.qvel[:] = 0
    start = [c.dist for c in d.contact[:d.ncon] if box in m.geom_bodyid[c.geom]]
    for _ in range(1200):
        mujoco.mj_step(m, d)
    p, R = frame(d)
    f, F, parts = np.zeros(6), {"narrow": 0.0, "wide": 0.0}, set()
    for i, c in enumerate(d.contact[:d.ncon]):
        if box in m.geom_bodyid[c.geom]:
            g = m.geom(c.geom[0] if m.geom_bodyid[c.geom[1]] == box else c.geom[1]).name
            mujoco.mj_contactForce(m, d, i, f)
            F["narrow" if "narrow" in g else "wide"] += abs(f[0] * (R.T @ c.frame[:3])[1])
            parts.add(g)
    k = f"box_centre_{1000 * depth:.0f}mm"
    out[k] = dict(force_N={a: round(b, 1) for a, b in F.items()}, crank=round(float(-d.joint(JAW).qpos[0]), 3), contact=sorted(parts), overlap_at_start_mm=round(-1e3 * min(start, default=0), 1))
    print(k, out[k])
    if "--render" in sys.argv:
        ren, cam = mujoco.Renderer(m, 400, 400), mujoco.MjvCamera()
        cam.lookat[:], cam.distance = p + R @ [0, 0, 0.11], 0.42
        w = -R[:, 0] if R[2, 0] < 0 else R[:, 0]
        cam.elevation, cam.azimuth = -np.degrees(np.arcsin(w[2])), np.degrees(np.arctan2(-w[1], -w[0]))
        ren.update_scene(d, cam)
        images.append(ren.render().copy())
        ren.close()
(ROOT / "results/gripper.json").write_text(json.dumps(out, indent=1))
if images:
    import matplotlib.pyplot as plt
    plt.imsave(ROOT / "results/gripper.png", np.hstack(images))
print({k: out[k] for k in ("stroke_mm", "largest_error_against_geometry")})
