"""Hand poses for a side grasp, written in world axes. psi: horizontal direction of the fingers, tilt: nose-down angle."""
import numpy as np

# point of the hand where the object axis/centre sits when grasped, relative to the IK site, in hand axes
BOTTLE_IN_PALM = np.array([0.054, 0.0, 0.017])      # x: palm normal, z: along the fingers
BOX_IN_GRIP = np.array([0.0, 0.0, 0.008])       # near face 100 mm from the flange: middle of the range that holds


def frame(z, y):
    return np.column_stack([np.cross(y, z), y, z])


def fingers_dir(psi, tilt):
    return np.array([np.cos(psi) * np.cos(tilt), np.sin(psi) * np.cos(tilt), -np.sin(tilt)])


def left_rot(psi, tilt=0.0, roll=0.0):
    """Palm normal horizontal, pointing to the right of the finger direction (towards the body midline)."""
    z = fingers_dir(psi, tilt)
    x = np.array([np.sin(psi), -np.cos(psi), 0.0])
    x = np.cos(roll) * x + np.sin(roll) * np.cross(z, x)
    return np.column_stack([x, np.cross(z, x), z])


def right_rot(psi, tilt=0.0, flip=1):
    z = fingers_dir(psi, tilt)
    return frame(z, flip * np.array([-np.sin(psi), np.cos(psi), 0.0]))


def site_pos(obj_point, R, offset):
    return obj_point - R @ offset
