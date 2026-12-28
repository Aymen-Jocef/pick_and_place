"""Choose where the object starts, instead of a random place (used by scripts/view.py)."""
import numpy as np


def choose_start(env, obj, pos_cm=None, turn_deg=None):
    """From the next reset on, `obj` starts pos_cm = (away from the robot, to the robot's left) from the centre of its usual area,
    and the box is turned by turn_deg from its usual angle. What is None stays random. Raises ValueError if the place is impossible."""
    if not hasattr(env, "usual"):
        env.usual = {k: np.array(env.cfg["scene"][k], float) for k in ("bottle_zone", "box_zone", "box_yaw_deg")}, dict(env.rc)
    (usual, rc), sc = env.usual, env.cfg["scene"]
    env.rc = dict(rc)
    if turn_deg is not None and obj == "box":
        sc["box_yaw_deg"], env.rc["box_yaw_deg"] = float(usual["box_yaw_deg"] + turn_deg), 0.0
    if pos_cm is None:
        return
    xy = usual[obj + "_zone"] + np.array(pos_cm, float) / 100
    room = (sc["box_size"] / 2 if obj == "box" else sc["bottle_radius"]) * 1.45         # 1.45: any rotation of the box
    lo = np.array([sc["desk_front_x"], -sc["desk_half_size"][1]]) + room
    hi = np.array([sc["desk_front_x"] + 2 * sc["desk_half_size"][0], sc["desk_half_size"][1]]) - room
    if (xy < lo).any() or (xy > hi).any():
        raise ValueError(f"the {obj} would not stand on the desk")
    # the tray moves a little and the box may turn, so every combination has to leave the object beside the tray
    turn = env.rc["box_yaw_deg"] * np.linspace(-1, 1, 7) if obj == "box" else [0.0]
    for t in np.array(np.meshgrid([-1, 1], [-1, 1])).reshape(2, -1).T * env.rc["tray_xy"]:
        for y in turn:
            if not env._clear_of_tray(dict(obj=obj, xy=xy, tray=np.array(sc["tray"]) + t, yaw=np.deg2rad(sc["box_yaw_deg"] + y))):
                raise ValueError(f"the {obj} would stand on the tray")
    sc[obj + "_zone"], env.rc["object_xy"] = xy.tolist(), 0.0
