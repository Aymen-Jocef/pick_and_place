"""Joint names in the order used by AimDK. Everything else indexes through these lists."""
ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_yaw", "wrist_pitch", "wrist_roll"]
LEFT_ARM = [f"left_{j}_joint" for j in ARM]
RIGHT_ARM = [f"right_{j}_joint" for j in ARM]
ARMS = LEFT_ARM + RIGHT_ARM
# OmniHand command order (10 active joints)
HAND = [f"L_{j}_joint" for j in ("thumb_roll", "thumb_abad", "thumb_mcp", "index_abad", "index_pip",
                                 "middle_pip", "ring_abad", "ring_pip", "pinky_abad", "pinky_pip")]
# OmniPicker: one motor turns the crank of the narrow finger, a gear pair turns the crank of the wide finger the other way
JAW = "right_claw_joint"     # revolute, 0 = closed, -1 rad = open (URDF limits)
JAW2 = "R_hand_wide1_joint"
JAW_OPEN = -1.0              # crank angle when open [rad]
