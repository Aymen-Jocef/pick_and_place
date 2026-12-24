"""Command output of the policy node. The hand channel is separate so that it can be replaced (see docs/deployment.md)."""
from sensor_msgs.msg import JointState

from x2pp.names import ARMS, HAND


class MockChannel:
    """sensor_msgs/JointState on /x2/arm_command and /x2/hand_command (hand: 10 OmniHand positions, gripper position, effort)."""

    def __init__(self, node, qos):
        self.node = node
        self.arm = node.create_publisher(JointState, "/x2/arm_command", qos)
        self.hand = node.create_publisher(JointState, "/x2/hand_command", qos)

    def send(self, cmd):
        stamp = self.node.get_clock().now().to_msg()
        a, h = JointState(name=ARMS, position=cmd[:14].tolist()), JointState(name=HAND + ["omnipicker"])
        h.position, h.effort = cmd[14:25].tolist(), [0.0] * 10 + [float(cmd[25])]
        a.header.stamp = h.header.stamp = stamp
        self.arm.publish(a)
        self.hand.publish(h)


class AimdkChannel:
    """Arm on /mc/upper_body_command (UpperBodyCommandArray, 50 Hz). NOT TESTED: aimdk_msgs was not available, and the way to
    command a dexterous left hand together with a claw on the right side is an open question to AgiBot."""

    def __init__(self, node, qos):
        raise NotImplementedError("aimdk_msgs is not installed; see docs/deployment.md for the intended field mapping")


CHANNELS = {"mock": MockChannel, "aimdk": AimdkChannel}
