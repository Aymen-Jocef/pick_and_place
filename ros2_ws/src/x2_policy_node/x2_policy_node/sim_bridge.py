"""Real-time MuJoCo stand-in for the robot: publishes joint states and tag poses, applies the received commands.

Prints one line per episode and exits. Parameters: object, seed, episodes.
"""
import time

import mujoco
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState

from x2_policy_node.policy_node import QOS
from x2pp.env.sim import CMD_EVERY, PHYS, PickPlaceEnv
from x2pp.names import ARMS, HAND


class SimBridge(Node):
    def __init__(self):
        super().__init__("x2_sim_bridge")
        self.env = PickPlaceEnv()
        obj, seed = self.declare_parameter("object", "bottle").value, self.declare_parameter("seed", 1).value
        self.env.reset(seed, obj)
        self.cmd = self.env.action.copy()
        self.got = False
        self.pa, self.ph = (self.create_publisher(JointState, f"/x2/{n}_state", QOS) for n in ("arm", "hand"))
        self.po, self.pt = (self.create_publisher(PoseStamped, f"/x2/{n}_pose", QOS) for n in ("object", "tray"))
        self.create_subscription(JointState, "/x2/arm_command", self.on_arm, QOS)
        self.create_subscription(JointState, "/x2/hand_command", self.on_hand, QOS)
        self.ok = 0
        self.t0 = time.monotonic()
        self.create_timer(CMD_EVERY * PHYS, self.tick)

    def on_arm(self, m):
        self.cmd[:14], self.got = m.position, True

    def on_hand(self, m):
        self.cmd[14:25], self.cmd[25] = m.position, m.effort[10]

    def tick(self):
        e = self.env
        if self.got:            # transport delay is real here, so the simulated action latency is not added
            e._apply(self.cmd)
            for _ in range(CMD_EVERY):
                mujoco.mj_step(e.m, e.d)
                e.n += 1
            e._update_pose()
            self.ok = self.ok + 1 if e.placed_now() else 0
        o = e.observe()
        self.pa.publish(JointState(name=ARMS, position=o[:14].tolist(), velocity=o[14:28].tolist()))
        self.ph.publish(JointState(name=HAND + ["omnipicker"], position=o[28:39].tolist()))
        x, y = o[42:45], o[45:48]
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.column_stack([x, y, np.cross(x, y)]).flatten().astype(float))
        for pub, p, r in ((self.po, o[39:42], q), (self.pt, o[50:53], [1.0, 0, 0, 0])):
            m = PoseStamped()
            m.header.frame_id = e.obj
            m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, p)
            m.pose.orientation.w, m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z = map(float, r)
            pub.publish(m)
        if self.ok >= 25 or e.fell() or e.t > e.max_time or time.monotonic() - self.t0 > 40:
            print(f"episode {e.obj}: {'SUCCESS' if self.ok >= 25 else 'FAILURE'} after {e.t:.1f} s simulated, "
                  f"{time.monotonic() - self.t0:.1f} s real", flush=True)
            raise SystemExit


def main():
    rclpy.init()
    n = SimBridge()
    try:
        rclpy.spin(n)
    except (SystemExit, KeyboardInterrupt):
        pass
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
