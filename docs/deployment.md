# From the simulation to the robot

`ros2_ws/src/x2_policy_node` holds the policy node (30 Hz inference, 50 Hz filtered commands) and a MuJoCo bridge that plays the robot.
It was tested only against this bridge, on the development laptop (`make ros`). `aimdk_msgs` was not available, so the node talks through
a mock channel (`channels.py`) made of standard messages. Nothing was tested on a real X2.

| Node signal | Mock topic | Intended AimDK interface |
|---|---|---|
| Arm targets (14, left then right, rad) | `/x2/arm_command` | `/mc/upper_body_command`, `UpperBodyCommandArray.arm_pos`, 50 Hz, BEST_EFFORT, stamp younger than 200 ms, robot mode `SD` then `URS` |
| OmniHand positions (10, rad) | `/x2/hand_command` | `hand_pos` with `hand_sub_mode` 2, or `/aima/hal/joint/hand/command` with `HandType` 1 |
| OmniPicker position and effort (0 to 1) | `/x2/hand_command` | `/aima/hal/joint/hand/command` with `HandType` 2 |
| Joint states | `/x2/arm_state`, `/x2/hand_state` | AimDK joint state topics, `/aima/hal/joint/hand/state` |
| Object and tray pose (robot frame) | `/x2/object_pose`, `/x2/tray_pose` | A tag36h11 detector on `/aima/hal/sensor/rgbd_head_front/rgb_image`, plus the hand-eye calibration |

## Open question for AgiBot / Botifull

`UpperBodyCommandArray` has one `hand_sub_mode` for both sides (1 = claw, 2 = dexterous). The documents read so far do not show how to command a
dexterous left hand and a claw on the right. The end effector topic has a type per side, but its page asks to stop the motion control
module, which conflicts with balance. The upper body claw mode also has no effort field. For this reason the hand output is a separate, replaceable
channel (`AimdkChannel` is a stub that raises an error).

## Checks before a first run on the robot

1. Compare joint signs and zero positions with the URDF, one joint at a time, with low speed limits in `configs/safety.yaml`.
2. Read the camera intrinsics, do the hand-eye calibration, and compare the error with the assumed +-5 mm and +-1 degree.
3. Measure the command latency and the response of the arm controller, and compare them with the randomised ranges.
4. First runs without an object, then with the empty bottle.

A stop holds the last arm command and opens both hands. An object that is being carried is therefore dropped: this follows the test statement
("hold position, open gripper"), but for a full bottle a slow descent before opening would be better.
