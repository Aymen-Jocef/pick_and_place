"""Rest pose of both arms: hands raised beside the work area. The result is HOME in x2pp/env/sim.py."""
import sys
from pathlib import Path
import mujoco
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from x2pp.expert.grasps import left_rot, right_rot
from x2pp.expert.ik import ArmIK
m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/robot/x2_hybrid.xml"))
out = []
for side, p, R in (("left", [.20, .34, .93], left_rot(-.3, .2)), ("right", [.27, -.37, .98], right_rot(.44, .25, -1))):
    ik = ArmIK(m, side)
    q, ep, er = ik.solve(np.array(p), R, ik.rest, iters=200)
    print(side, "error", round(ep, 4), round(er, 4))
    out += q.round(2).tolist()
print("HOME = np.array(%s)" % out)
