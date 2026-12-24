"""Search one arm posture (IK branch) that serves every grasp, pre-grasp and place pose. Output is used in expert/ik.py (REST)."""
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from x2pp.expert.grasps import BOTTLE_IN_PALM, BOX_IN_GRIP, left_rot, right_rot, site_pos
from x2pp.expert.ik import ArmIK


def poses(side, tilt, flip, psimin):
    out = []
    Z = .75
    if side == "left":
        for x in (.31, .37, .43):
            for y in (.125, .185, .245):
                R = left_rot(np.clip(-.35 - 2 * (.20 - y), -.7, -.15), tilt)
                p = site_pos(np.array([x, y, Z + .105]), R, BOTTLE_IN_PALM)
                out += [(p, R), (p - .09 * R[:, 0], R), (p + [0, 0, .07], R)]
        for x in (.325, .365):
            for y in (0, .04):
                R = left_rot(-.9, tilt)
                p = site_pos(np.array([x, y, Z + .11]), R, BOTTLE_IN_PALM)
                out += [(p, R), (p + [0, 0, .055], R)]
    else:
        for x in (.31, .37, .43):
            for y in (-.155, -.215, -.275):
                for psi in (psimin, psimin + .52, psimin + 1.04, psimin + 1.57):
                    R = right_rot(psi, tilt, flip)
                    p = site_pos(np.array([x, y, Z + .062]), R, BOX_IN_GRIP)
                    out += [(p, R), (p - .10 * R[:, 2], R), (p + [0, 0, .07], R)]
        for x in (.34, .38):
            for y in (-.02, .02):
                R = right_rot(.2, tilt, flip)
                p = site_pos(np.array([x, y, Z + .066]), R, BOX_IN_GRIP)
                out += [(p, R), (p + [0, 0, .055], R)]
    return out


def job(a):
    side, tilt, flip, psimin, s = a
    m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/robot/x2_hybrid.xml"))
    ik = ArmIK(m, side)
    P = poses(side, tilt, flip, psimin)
    rng = np.random.default_rng(s)
    best = (-1, 0, None)
    for _ in range(8):
        ik.rest = rng.uniform(ik.lo, ik.hi) * .8
        for _ in range(3):      # re-centre the posture on the mean of the solutions
            Q, ok = [], []
            for p, R in P:
                q, ep, er = ik.solve(p, R, ik.rest, iters=40)
                ok.append(ep < .003 and er < .03)
                Q.append(q)
            ok, Q = np.array(ok), np.array(Q)
            if ok.mean() < .3:
                break
            marg = np.minimum(Q - ik.lo, ik.hi - Q).min(1)[ok]
            if (ok.mean(), marg.mean()) > best[:2]:
                best = (ok.mean(), marg.mean(), ik.rest.round(2).tolist())
            ik.rest = np.median(Q[ok], 0)
    return a[:4], best


if __name__ == "__main__":
    J = [("left", t, 1, 0, s) for t in (.0, .2, .35) for s in range(3)]
    J += [("right", t, f, pm, s) for t in (.3, .5, .7) for f in (1, -1) for pm in (-.5, -.2, .1) for s in range(2)]
    with Pool(7) as pool:
        res = pool.map(job, J, chunksize=1)
    for side in ("left", "right"):
        for a, b in sorted([r for r in res if r[0][0] == side], key=lambda r: (-r[1][0], -r[1][1]))[:7]:
            print(a, f"solved {b[0]:.2f} margin {b[1]:.2f}", b[2])
