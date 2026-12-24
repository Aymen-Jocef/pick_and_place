"""Reachability of side grasps over the desk: best joint-limit margin for each object position."""
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from x2pp.expert.grasps import BOTTLE_IN_PALM, BOX_IN_GRIP, left_rot, right_rot, site_pos
from x2pp.expert.ik import ArmIK

XS, YS = np.arange(.24, .51, .05), np.arange(-.05, .36, .05)
SEEDS = [[0, .3, 0, -1.5, 0, 0, 0], [-.5, .5, .5, -1.2, 1, 0, 0], [.3, .3, -.6, -1.6, -1.2, 0, 0]]


def job(a):
    side, desk, tilt, psi, flip = a
    m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/robot/x2_hybrid.xml"))
    ik = ArmIK(m, side, margin=0.0)
    s = 1 if side == "left" else -1
    out = np.full((len(XS), len(YS)), -1.0)
    for i, x in enumerate(XS):
        for j, y in enumerate(YS):
            if side == "left":
                R, off, h = left_rot(psi, tilt), BOTTLE_IN_PALM, .10
            else:
                R, off, h = right_rot(psi, tilt, flip), BOX_IN_GRIP, .06
            p = site_pos(np.array([x, s * y, desk + h]), R, off)
            for q0 in SEEDS:
                q0 = np.array(q0) * ([1] * 7 if s > 0 else [1, -1, -1, 1, -1, 1, -1])
                q, ep, er = ik.solve(p, R, q0, iters=40)
                if ep < .004 and er < .04:
                    out[i, j] = max(out[i, j], np.minimum(q - ik.lo, ik.hi - q).min())
                    if out[i, j] > .1:
                        break
    return a, out


if __name__ == "__main__":
    psis = np.deg2rad([-90, -60, -30, 0, 30, 60, 90])
    jobs = [(sd, dk, t, p, f) for sd in ("left", "right") for dk in (.70, .75, .80) for t in (0, .3, .6)
            for p in psis for f in ((1,) if sd == "left" else (1, -1))]
    with Pool(8) as pool:
        res = pool.map(job, jobs, chunksize=2)
    np.savez(ROOT / "results/reachability.npz", xs=XS, ys=YS, jobs=np.array([[a[0], *map(str, a[1:])] for a, _ in res]),
             margin=np.array([o for _, o in res]))
    good = sorted(res, key=lambda r: -(r[1] > .05).mean())
    for a, o in good[:24]:
        print(a[0], f"desk {a[1]:.2f} tilt {a[2]:.1f} psi {np.rad2deg(a[3]):4.0f} flip {a[4]:2d} "
              f"reach {100 * (o >= 0).mean():3.0f}%  margin>0.05 {100 * (o > .05).mean():3.0f}%")
