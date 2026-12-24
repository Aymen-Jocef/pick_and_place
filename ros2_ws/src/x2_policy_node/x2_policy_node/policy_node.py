"""Policy node: 30 Hz inference, 50 Hz filtered commands.

In : /x2/arm_state, /x2/hand_state (JointState), /x2/object_pose, /x2/tray_pose (PoseStamped, robot frame, frame_id = object)
Out: /x2/arm_command, /x2/hand_command through a replaceable channel
"""
import time

import mujoco
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState

from x2_policy_node.channels import CHANNELS
from x2pp.env.sim import HAND_OPEN, ROOT, canonical, load_cfg
from x2pp.names import ARMS, HAND
from x2pp.policy.runner import PolicyRunner
from x2pp.safety.filter import SafetyFilter

QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
STATE_TIMEOUT = 0.2     # s without joint state -> stop


class PolicyNode(Node):
    def __init__(self):
        super().__init__("x2_policy_node")
        path = self.declare_parameter("policy", str(ROOT / "checkpoints/final.onnx")).value
        self.policy = PolicyRunner.load(path)
        m = self.m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/robot/x2_hybrid.xml"))
        self.d = mujoco.MjData(m)
        self.qadr = [m.joint(n).qposadr[0] for n in ARMS]
        r = m.actuator_ctrlrange
        self.filter = SafetyFilter(load_cfg("safety"), np.r_[r[:24, 0], 0, 0], np.r_[r[:24, 1], 1, 1], self.fk, HAND_OPEN,
                                   self.policy.n["obs_mean"], self.policy.n["obs_std"])
        self.arm = self.hand = self.obj = self.tray = None
        self.prev = self.action = None
        self.t_action, self.t_state, self.inf = 0.0, 0.0, []
        self.create_subscription(JointState, "/x2/arm_state", self.on_arm, QOS)
        self.create_subscription(JointState, "/x2/hand_state", self.on_hand, QOS)
        self.create_subscription(PoseStamped, "/x2/object_pose", self.on_object, QOS)
        self.create_subscription(PoseStamped, "/x2/tray_pose", self.on_tray, QOS)
        self.out = CHANNELS[self.declare_parameter("channel", "mock").value](self, QOS)
        self.create_timer(1 / 30, self.on_policy)
        self.create_timer(1 / 50, self.on_command)

    def fk(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site("palm_site").xpos.copy(), self.d.site("grip_site").xpos.copy()

    def on_arm(self, msg):
        i = {n: k for k, n in enumerate(msg.name)}
        self.arm = np.r_[[msg.position[i[n]] for n in ARMS], [msg.velocity[i[n]] for n in ARMS]]
        self.t_state = time.monotonic()

    def on_hand(self, msg):
        i = {n: k for k, n in enumerate(msg.name)}
        self.hand = np.array([msg.position[i[n]] for n in HAND + ["omnipicker"]])

    def on_object(self, msg):
        p, q = msg.pose.position, msg.pose.orientation
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.array([q.w, q.x, q.y, q.z]))
        R = canonical(R.reshape(3, 3), msg.header.frame_id)
        self.obj = np.r_[p.x, p.y, p.z, R[:, 0], R[:, 1], [1, 0] if msg.header.frame_id == "bottle" else [0, 1]]

    def on_tray(self, msg):
        p = msg.pose.position
        self.tray = np.array([p.x, p.y, p.z])

    def ready(self):
        return all(x is not None for x in (self.arm, self.hand, self.obj, self.tray))

    def on_policy(self):
        if not self.ready():
            return
        if self.action is None:
            self.action = np.r_[self.arm[:14], HAND_OPEN, 1.0, 0.5]
            self.prev = self.action.copy()
            self.filter.reset(self.action)
        obs = np.r_[self.arm, self.hand, self.obj, self.tray, self.action].astype(np.float32)
        t = time.perf_counter()
        a = self.policy.act(obs)
        self.inf.append(time.perf_counter() - t)
        self.filter.check_policy(a, obs)
        if time.monotonic() - self.t_state > STATE_TIMEOUT:
            self.filter.stop("joint state timeout")
        if self.filter.stopped:
            self.get_logger().error(f"safety stop: {self.filter.reason}", once=True)
            return
        self.prev, self.action, self.t_action = self.action, a, time.monotonic()

    def on_command(self):
        if self.action is None:
            return
        f = min((time.monotonic() - self.t_action + 1 / 50) * 30, 1.0)
        self.out.send(self.filter.step(self.prev + f * (self.action - self.prev), 1 / 50))


def main():
    rclpy.init()
    n = PolicyNode()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():   # Ctrl-C can invalidate the context during a publish; anything else is a real error
            raise
    if n.inf:
        print(f"policy node: {len(n.inf)} inferences, median {1e3 * np.median(n.inf):.2f} ms, p99 {1e3 * np.percentile(n.inf, 99):.2f} ms")
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
