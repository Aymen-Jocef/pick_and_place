"""Build the hybrid X2 Ultra (OmniHand left, OmniPicker right) and the desk scene from the official URDFs.

    python -m x2pp.model.build_hybrid      ->  assets/robot/x2_hybrid.xml, assets/robot/scene.xml

Nothing is edited by hand: inertias, joint ranges, torque limits and mimic couplings come from the URDFs.
"""
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import yaml

from x2pp.names import ARMS, HAND, JAW, JAW2, JAW_OPEN

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "third_party/agibot_x2_urdf/X2_URDF-v1.4.0"
OUT = ROOT / "assets/robot"
MESH = OUT / "meshes"
G = mujoco.mjtGeom
# collision classes: (contype, conaffinity)
ROBOT, STATIC, OBJECT = (1, 2), (2, 1), (6, 3)
MAX_FACES = 8000


def urdf_info(path):
    info = {}
    for j in ET.parse(path).getroot().findall("joint"):
        lim, mim = j.find("limit"), j.find("mimic")
        if j.get("type") == "revolute":
            info[j.get("name")] = dict(
                lower=float(lim.get("lower")), upper=float(lim.get("upper")), effort=float(lim.get("effort")),
                velocity=float(lim.get("velocity")),
                mimic=(mim.get("joint"), float(mim.get("multiplier"))) if mim is not None else None)
    return info


def subtree(body):
    yield body
    for b in body.bodies:
        yield from subtree(b)


def add_geom(body, name, typ, size, pos=(0, 0, 0), quat=(1, 0, 0, 0), cls=ROBOT, **kw):
    g = body.add_geom(name=name, type=typ, size=list(size) + [0] * (3 - len(size)), pos=pos, quat=quat, **kw)
    g.contype, g.conaffinity = cls
    if "group" not in kw:
        g.group = 3
    if "mass" not in kw:
        g.mass = 0
    return g


def build_robot(cfg):
    hand_urdf, pick_urdf = SRC / "X2-Ultra_omnihand.urdf", SRC / "X2-Ultra_omnipicker.urdf"
    info = urdf_info(hand_urdf)
    claw = {n: j for n, j in urdf_info(pick_urdf).items() if n in (JAW, JAW2)}
    s, p = (mujoco.MjSpec.from_file(str(f)) for f in (hand_urdf, pick_urdf))
    for x in (s, p):
        x.compiler.fusestatic = False
        for e in list(x.equalities):       # mimic couplings are re-added explicitly below
            x.delete(e)

    # right arm (with OmniPicker) comes from the omnipicker URDF
    torso, old = s.body("torso_link"), s.body("right_shoulder_pitch_link")
    pos, quat = old.pos.copy(), old.quat.copy()
    s.delete(old)
    arm = p.body("right_shoulder_pitch_link")
    arm.pos, arm.quat = [0, 0, 0], [1, 0, 0, 0]
    # keep only the assets each side needs, otherwise attach reports duplicated names
    in_arm = {g.meshname for b in subtree(arm) for g in b.geoms}
    in_rest = {g.meshname for g in s.geoms}
    for x, used in ((p, in_arm), (s, in_rest)):
        for m in list(x.meshes):
            if m.name not in used:
                x.delete(m)
    for m in list(p.materials):
        if any(m.name == o.name for o in s.materials):
            p.delete(m)
    torso.add_frame(pos=pos, quat=quat).attach_body(arm, "", "")
    s.modelname = "x2_ultra_hybrid"
    s.compiler.meshdir = "meshes"

    s.body("pelvis").pos = [0, 0, cfg["scene"]["pelvis_height"]]
    # legs, waist and head are locked at zero (fixed base)
    keep = set(ARMS) | {j for j in info if j.startswith("L_")} | {JAW, JAW2}
    for j in list(s.joints):
        if j.name not in keep:
            s.delete(j)

    # --- OmniPicker: the URDF freezes the outer joints because it cannot describe a closed loop; they are restored here --
    # Finger (planar, all joints revolute): crank -> coupler -> pad link <- loop link <- base. The free end of the loop link
    # is pinned to the pad link at the URDF frame "4". A torsion spring (visible in the coupler mesh) holds the coupler against
    # the crank, so the finger moves as a four-bar linkage until the pad link touches something and adapts to it.
    base, gc = s.body("R_omnipicker_base_link"), cfg["gripper"]
    for side, sign, hw in (("narrow", 1, 0.010), ("wide", -1, 0.027)):
        link = {k: s.body(f"R_hand_{side}{k}_Link") for k in ("1", "2", "3", "_loop")}
        s.delete(s.body(f"R_hand_{side}4_Link"))
        for k in ("2", "3", "_loop"):
            jn = link[k].add_joint(name=f"R_hand_{side}{k}_joint", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, -1])
            jn.damping[0], jn.armature = gc["passive_damping"], gc["passive_armature"]
            if k == "2":
                lim = sorted([0.0, -sign * gc["coupler_range"]])
                jn.range, jn.limited = lim, True
                jn.stiffness[0], jn.springref = gc["spring_stiffness"], sign * gc["spring_preload"] / gc["spring_stiffness"]
        e = s.add_equality(name=f"R_{side}_loop", type=mujoco.mjtEq.mjEQ_CONNECT, name1=link["_loop"].name, name2=link["3"].name,
                           objtype=mujoco.mjtObj.mjOBJ_BODY)
        e.data[:3] = [0.0316, -sign * 0.009722, 0]
        e.solref = [0.004, 1]
        # contact surfaces read from the pad mesh: flat tip, slope, and the recessed part near the joint
        for name, (x0, y0), (x1, y1), t in (("pad", (.0300, -.0222), (.0470, -.0222), .003), ("slope", (.0190, -.0172), (.0300, -.0222), .004),
                                            ("heel", (.0035, -.0156), (.0190, -.0168), .005)):
            a, b = np.array([x0, sign * y0]), np.array([x1, sign * y1])
            d = b - a
            n = np.array([-d[1], d[0]]) / np.linalg.norm(d) * sign            # out of the back of the pad
            c, ang = (a + b) / 2 + t * n, np.arctan2(d[1], d[0])
            add_geom(link["3"], f"{name}_{side}", G.mjGEOM_BOX, [np.linalg.norm(d) / 2, t, hw], [*c, 0],
                     [np.cos(ang / 2), 0, 0, np.sin(ang / 2)])
        ang = np.arctan2(-sign * 0.009722, 0.0316)
        add_geom(link["_loop"], f"loop_{side}", G.mjGEOM_BOX, [0.0165, 0.0042, 0.018], [0.0158, -sign * 0.00486, 0],
                 [np.cos(ang / 2), 0, 0, np.sin(ang / 2)])
    base.add_site(name="grip_site", pos=[0, 0, 0.132], size=[.004] * 3, group=4)

    # --- geoms: visual meshes without contact, arm collision = capsules, fingers = URDF primitives -----
    for g in list(s.geoms):
        if g.name.startswith(("pad_", "slope_", "heel_", "loop_")):
            continue
        parent = g.parent.name
        if g.type == G.mjGEOM_MESH:
            if g.contype and g.conaffinity:     # collision copy of a visual mesh
                s.delete(g)
            else:
                g.contype = g.conaffinity = 0
                g.group, g.mass = 1, 0
        elif parent.startswith("L_"):
            if g.contype == 0:
                g.group = 1
                continue
            if g.type == G.mjGEOM_CYLINDER and parent != "L_palm":     # capsules give smoother contact
                g.type = G.mjGEOM_CAPSULE
                g.size = [g.size[0], max(g.size[1] - g.size[0] / 2, 0.004), 0]
            g.contype, g.conaffinity = ROBOT
            g.group = 3
            g.name = f"{parent}_col{sum(1 for x in s.geoms if x.name.startswith(parent + '_col'))}"
        else:
            s.delete(g)
    for side in ("left", "right"):
        add_geom(s.body(f"{side}_shoulder_yaw_link"), f"{side}_upperarm_col", G.mjGEOM_CAPSULE, [.043, .06], [0, 0, 0])
        add_geom(s.body(f"{side}_elbow_link"), f"{side}_forearm_col", G.mjGEOM_CAPSULE, [.040, .05],
                 [-.012, 0, -.065])
        add_geom(s.body(f"{side}_wrist_yaw_link"), f"{side}_wrist_col", G.mjGEOM_CAPSULE, [.034, .03], [0, 0, -.05])
    add_geom(base, "right_gripper_col", G.mjGEOM_BOX, [.028, .038, .040], [0, 0, .042])
    add_geom(torso, "torso_col", G.mjGEOM_BOX, [.10, .11, .14], [-.01, 0, .14])

    # --- joints and actuators ------------------------------------------------------------------------
    for j in s.joints:
        if j.name in claw:
            j.range, j.limited = [claw[j.name]["lower"], claw[j.name]["upper"]], True
            j.damping[0], j.armature = gc["crank_damping"], gc["crank_armature"]
            continue
        if j.name.startswith("R_hand_"):
            continue
        L = info[j.name]
        j.range, j.limited = [L["lower"], L["upper"]], True
        c = cfg["arm"] if j.name in ARMS else cfg["hand"]
        wrist = j.name in ARMS and L["effort"] < 10
        j.damping[0] = 0.0 if j.name in ARMS else c["damping"]
        j.armature = c["armature_wrist"] if wrist else c["armature"]
        j.frictionloss = c["frictionloss_wrist"] if wrist else c["frictionloss"]
        if L["mimic"]:
            e = s.add_equality(name=j.name + "_mimic", type=mujoco.mjtEq.mjEQ_JOINT, name1=j.name,
                               name2=L["mimic"][0], objtype=mujoco.mjtObj.mjOBJ_JOINT)
            e.data[:2] = [0, L["mimic"][1]]
            e.solref = [0.005, 1]
    e = s.add_equality(name="jaw_coupling", type=mujoco.mjtEq.mjEQ_JOINT, name1=JAW2, name2=JAW,
                       objtype=mujoco.mjtObj.mjOBJ_JOINT)
    e.data[:2] = [0, claw[JAW2]["mimic"][1]]
    e.solref = [0.005, 1]

    def servo(name, kp, kv, frc, rng):
        a = s.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=kp, kv=kv)
        a.ctrllimited = a.forcelimited = True
        a.ctrlrange, a.forcerange = rng, [-frc, frc]

    for n in ARMS:
        eff = info[n]["effort"]
        k = cfg["arm"]["gains"][int(eff)]
        servo(n, k[0], k[1], eff, [info[n]["lower"], info[n]["upper"]])
    for n in HAND:
        servo(n, cfg["hand"]["kp"], cfg["hand"]["kv"], cfg["hand"]["torque"], [info[n]["lower"], info[n]["upper"]])
    servo(JAW, gc["kp"], gc["kv"], gc["max_torque"], sorted([0, JAW_OPEN]))

    # The motion controller of the robot compensates the weight of its own arms (not of the payload);
    # actuatorgravcomp makes this torque count against the motor limits.
    for b in subtree(torso):
        b.gravcomp = 1
    for j in s.joints:
        if j.name in ARMS:
            j.actgravcomp = 1

    palm = s.body("L_palm")
    palm.add_site(name="palm_site", pos=[0, 0, 0.075], size=[.004] * 3, group=4)
    head = s.body("rgbd_head_front_link")
    cam = head.add_camera(name="head_rgbd", pos=[0, 0, 0], quat=[0, 1, 0, 0])   # optical frame -> MuJoCo camera
    cam.fovy, cam.resolution = cfg["camera"]["fovy"], cfg["camera"]["resolution"]
    return s, info


def simplify_meshes(s):
    MESH.mkdir(parents=True, exist_ok=True)
    used = {g.meshname for g in s.geoms if g.type == G.mjGEOM_MESH}
    for m in list(s.meshes):
        if m.name not in used:
            s.delete(m)
            continue
        fn = Path(m.file).name
        t = trimesh.load(SRC / "meshes" / fn)
        if len(t.faces) > MAX_FACES:
            t = t.simplify_quadric_decimation(face_count=MAX_FACES)
        t.export(MESH / fn)
        m.file = fn


def add_scene(s, cfg):
    c = cfg["scene"]
    s.option.timestep = 1 / 600
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.option.impratio = 10
    s.option.iterations = 30
    v = s.visual
    v.global_.offwidth, v.global_.offheight = 1280, 960
    v.headlight.ambient, v.headlight.diffuse = [.35] * 3, [.45] * 3
    w = s.worldbody
    w.add_light(pos=[.6, .6, 2.4], dir=[-.1, -.3, -1], diffuse=[.5] * 3)
    s.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                  rgb1=[.75, .82, .9], rgb2=[.95, .95, .95], width=256, height=256)
    w.add_geom(name="floor", type=G.mjGEOM_PLANE, size=[3, 3, .1], rgba=[.6, .6, .62, 1], contype=2, conaffinity=5)
    dh, (dx, dy) = c["desk_height"], c["desk_half_size"]
    desk = w.add_body(name="desk", pos=[c["desk_front_x"] + dx, 0, dh])
    fr = dict(condim=4, friction=[.8, .005, .0001])
    add_geom(desk, "desk_top", G.mjGEOM_BOX, [dx, dy, .015], [0, 0, -.015], cls=STATIC, group=0,
             rgba=[.72, .55, .38, 1], **fr)
    for i, (a, b) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        add_geom(desk, f"leg{i}", G.mjGEOM_BOX, [.02, .02, dh / 2 - .015], [a * (dx - .03), b * (dy - .03), -dh / 2 - .015],
                 cls=(0, 0), group=0, rgba=[.3, .3, .3, 1])
    # tray: 20 x 15 cm inside, thin floor, low rim (mocap only so that it can be re-placed between episodes)
    hx, hy, rim = c["tray_inner"][0] / 2, c["tray_inner"][1] / 2, c["tray_rim"]
    tray = w.add_body(name="tray", pos=[c["tray"][0], c["tray"][1], dh], mocap=True,
                      quat=[np.cos(np.deg2rad(c["tray_yaw_deg"]) / 2), 0, 0, np.sin(np.deg2rad(c["tray_yaw_deg"]) / 2)])
    col = [.2, .45, .75, 1]
    add_geom(tray, "tray_floor", G.mjGEOM_BOX, [hx, hy, .0015], [0, 0, .0015], cls=STATIC, group=0, rgba=col, **fr)
    for i, (a, b, x, y) in enumerate(((hx + .003, 0, .003, hy + .006), (-hx - .003, 0, .003, hy + .006),
                                      (0, hy + .003, hx, .003), (0, -hy - .003, hx, .003))):
        add_geom(tray, f"tray_rim{i}", G.mjGEOM_BOX, [x, y, rim / 2], [a, b, rim / 2], cls=STATIC, group=0, rgba=col, **fr)
    # objects; both have a free joint, the unused one is parked on the floor behind the robot
    for t, n in (("tag_bottle", 0), ("tag_box", 1)):
        s.add_texture(name=t, type=mujoco.mjtTexture.mjTEXTURE_2D, file=f"../objects/tag36h11_{n}.png")
        mat = s.add_material(name=t, texuniform=False)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = t
        mat.specular = 0
    ofr = dict(condim=4, friction=[.8, .005, .0001], solref=[.006, 1], solimp=[.95, .99, .001, .5, 2], priority=1)
    r, h = c["bottle_radius"], c["bottle_height"]
    b = w.add_body(name="bottle", pos=[-1, .3, 0])
    b.add_freejoint(name="bottle_free")
    add_geom(b, "bottle_col", G.mjGEOM_CYLINDER, [r, .39 * h], [0, 0, .39 * h], cls=OBJECT, group=0, mass=.3,
             rgba=[.45, .75, .9, .75], **ofr)
    add_geom(b, "bottle_neck", G.mjGEOM_CYLINDER, [.014, .11 * h], [0, 0, .89 * h], cls=OBJECT, group=0, mass=.001,
             rgba=[.45, .75, .9, .9], **ofr)
    tg = c["bottle_tag"] / 2
    add_geom(b, "bottle_tag", G.mjGEOM_BOX, [tg, tg, .0005], [0, 0, h + .0006], cls=(0, 0), group=0, mass=.001,
             material="tag_bottle")
    a = c["box_size"] / 2
    b = w.add_body(name="box", pos=[-1, -.3, 0])
    b.add_freejoint(name="box_free")
    add_geom(b, "box_col", G.mjGEOM_BOX, [a, a, a], [0, 0, a], cls=OBJECT, group=0, mass=.15,
             rgba=[.78, .6, .4, 1], **ofr)
    tg = c["box_tag"] / 2
    add_geom(b, "box_tag", G.mjGEOM_BOX, [tg, tg, .0005], [0, 0, 2 * a + .0006], cls=(0, 0), group=0, mass=.001,
             material="tag_box")
    # selected self-collisions
    pairs = [(f"L_thumb_{t}_col0", f"L_{f}_{k}_col0") for t in ("dip", "pip") for f in ("index", "middle", "ring")
             for k in ("pip", "dip")]
    pairs += [(f"{q}_{k}_col", "torso_col") for q in ("left", "right") for k in ("forearm", "wrist")]
    pairs += [("L_palm_col1", "torso_col"), ("right_gripper_col", "torso_col"), ("L_palm_col1", "right_gripper_col"),
              ("left_wrist_col", "right_wrist_col"), ("L_palm_col1", "right_wrist_col"),
              ("left_wrist_col", "right_gripper_col")]
    for x, y in pairs:
        s.add_pair(geomname1=x, geomname2=y, condim=3)
    w.add_camera(name="overview", pos=[1.45, .75, 1.45], fovy=42, mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
                 targetbody="tray")
    w.add_camera(name="side", pos=[.45, 1.15, 1.05], fovy=42, mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
                 targetbody="tray")


def make_tags():
    """Draw tag36h11 ids 0 and 1 with the OpenCV dictionary (same family as pupil-apriltags)."""
    import cv2
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    out = ROOT / "assets/objects"
    out.mkdir(parents=True, exist_ok=True)
    for i in (0, 1):
        img = cv2.copyMakeBorder(cv2.aruco.generateImageMarker(d, i, 320), 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
        cv2.imwrite(str(out / f"tag36h11_{i}.png"), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))


def save(s, path):
    """to_xml() keeps an empty nested default class (from the empty attach prefix) and an absolute meshdir."""
    xml = s.to_xml().replace("  <default>\n    <default/>\n  </default>\n", "").replace(str(MESH), "meshes")
    path.write_text(xml)
    mujoco.MjModel.from_xml_path(str(path))      # must load again


def main():
    cfg = yaml.safe_load((ROOT / "configs/env.yaml").read_text())
    make_tags()
    s, _ = build_robot(cfg)
    simplify_meshes(s)
    shutil.copy(SRC.parent / "LICENSE", OUT / "LICENSE_agibot")
    s.meshdir = str(MESH)
    s.modelfiledir = str(OUT)
    m = s.compile()
    save(s, OUT / "x2_hybrid.xml")
    print(f"robot: nq={m.nq} nu={m.nu} mass={m.body_mass.sum():.2f} kg")
    add_scene(s, cfg)
    m = s.compile()
    save(s, OUT / "scene.xml")
    print(f"scene: nq={m.nq} nv={m.nv} nu={m.nu} neq={m.neq} ngeom={m.ngeom}")


if __name__ == "__main__":
    main()
