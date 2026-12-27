# Values that do not come from the URDF

| Value | Choice | Reason |
|---|---|---|
| Arm position gains (kp / kv) | 250/12 (60 Nm joints), 150/8 (36 Nm), 40/1.5 (6 Nm) | Not published. Chosen for a stable response; randomised by +-20 % |
| Arm armature, friction loss | 0.03 kg m2, 0.3 Nm; wrist 0.01, 0.1 | First values from the official `X2-Ultra.xml`; wrist reduced because its motor is smaller |
| Arm gravity compensation | 90 to 100 % of the arm weight, counted in the motor torque; the payload is not compensated | A motion controller that tracks arm targets compensates the arm. To be checked on the robot |
| OmniHand joint torque | 0.36 Nm | Vendor limit of about 5 N at the fingertip times 72 mm. The URDF value (33.5 Nm) is not physical for a finger |
| OmniHand gains | kp 3, kv 0.08, armature 5e-4 | Reaches full torque at 0.12 rad of error |
| OmniPicker linkage | crank (revolute, 0 to -1 rad) and mimic joint from the URDF; the outer links, `fixed` in the URDF, get hinges and a closing constraint | A URDF cannot hold closed loops. The hinge positions come from the URDF frames and the meshes: the pin of the closing link meets the URDF frame within 0.03 mm |
| OmniPicker motor | torque limit 2.3 Nm at the crank, kp 40, kv 1.5, speed limit 1.5 rad/s | Gives the vendor's 30 N at the pads and an opening time of about 0.7 s |
| OmniPicker finger spring | 0.15 Nm/rad, preload 0.05 Nm, travel 0.6 rad | The meshes show a torsion spring. Stiffness from the wire (steel, 1.0 mm thick, 66 mm long); preload and stop are guesses, to be checked on the real gripper |
| Box size | 8 cm | First plan: about 10 cm. The pads close flat only up to about 88 mm, so a 10 cm box cannot be held reliably |
| Pads | thin plates on the pad, slope and heel of each finger | From the URDF fingertip meshes |
| Robot height | pelvis at 0.665 m | Standing with straight legs; the real stance is slightly lower |
| Desk | 0.75 m high | Standard desk, and good in the reachability study |
| Tray | 200 x 150 mm inside, 12 mm rim, turned by 17 degrees | Test statement, plus reachability of the right arm |
| Bottle | radius 32.5 mm, height 210 mm, rigid | 50 cl bottle. Wall deformation is not modelled |
| Bottle content | water column up to the fill level, no sloshing | Gives a realistic centre of mass for each mass |
| Head camera | vertical field of view 58 degrees, 640 x 480, position from the URDF, head pitch 0 | Intrinsics not found; read them from `rgb_camera_info` on the robot |
| Tags | 64 mm on the box, 45 mm on the bottle cap | The bottle tag needs a small flat plate on the cap |
| Fixed base, waist and head | locked at zero | Allowed by the test; load and extension are reported |

# Randomisation ranges

| Parameter | Range | Justification |
|---|---|---|
| Object position | +-6 cm (x, y) | Limited by reach and by the camera view |
| Object yaw | bottle any, box 25 +- 30 degrees | +-45 degrees is not reachable with a side grasp |
| Tray position | +-1.5 cm | Placement tolerance of a person |
| Bottle mass | 0.03 to 0.55 kg | Empty to full |
| Box mass | 0.05 to 0.30 kg | Test statement |
| Friction | 0.5 to 1.2 | Rubber or plastic on PET and cardboard |
| Actuator gains | +-20 % | Unknown controller |
| Joint noise | 0.005 rad, 0.05 rad/s | Above encoder noise, covers calibration error |
| Object pose noise | 3 mm, 1.5 degrees per axis | Standard deviation in 326 detections on rendered images: at most 2.0 mm and 0.2 degrees per axis; increased for real images |
| Pose rate and age | 10 to 30 Hz, 30 to 100 ms, last value held when the tag is hidden | 30 Hz camera plus detection |
| Action latency | 20 to 80 ms | 50 Hz command topic plus transport |
| Camera pose error | +-5 mm, +-1 degree per axis, constant per episode | After a hand-eye calibration. The first idea (+-1 cm, +-2 degrees) moves the object by up to 3 cm at 0.5 m, which is more than the 23 mm the open gripper leaves on each side |
