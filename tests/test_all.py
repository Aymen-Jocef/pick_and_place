import inspect
import re

import numpy as np
import pytest

from x2pp.env.sim import ACT_DIM, HAND_OPEN, OBS_DIM, PickPlaceEnv, canonical, load_cfg, rotvec
from x2pp.expert.ik import ArmIK
from x2pp.expert.scripted import Expert
from x2pp.safety.filter import SafetyFilter


@pytest.fixture(scope="module")
def env():
    return PickPlaceEnv()


def make_filter(fk=lambda q: (np.array([.3, .2, 1.0]), np.array([.3, -.2, 1.0]))):
    f = SafetyFilter(load_cfg("safety"), np.full(26, -2.0), np.full(26, 2.0), fk, HAND_OPEN)
    f.reset(np.zeros(26))
    return f


def test_velocity_clamp():
    f = make_filter()
    out = f.step(np.full(26, 1.5), 0.02)
    assert np.all(np.abs(out[:14]) <= f.c["arm_velocity"] * 0.02 + 1e-9)


def test_joint_limits():
    f = make_filter()
    for _ in range(500):
        out = f.step(np.full(26, 9.0), 0.02)
    assert out.max() <= 2.0 + 1e-9


def test_stop_on_nan_holds_and_opens():
    f = make_filter()
    f.step(np.full(26, 0.01), 0.02)
    f.check_policy(np.full(26, np.nan))
    held = f.cmd[:14].copy()
    for _ in range(100):
        out = f.step(np.full(26, 1.0), 0.02)
    assert f.stopped and np.allclose(out[:14], held) and out[24] == 1.0 and np.allclose(out[14:24], HAND_OPEN)


def test_stop_after_repeated_jumps():
    f = make_filter()
    bad = np.zeros(26)
    bad[3] = 1.5
    for _ in range(f.c["jump_count"] - 1):
        f.check_policy(bad)
    assert not f.stopped
    f.check_policy(bad)
    assert f.stopped


def test_workspace_box():
    fk = lambda q: (np.array([.3, .2, 1.0 - q[0]]), np.array([.3, -.2, 1.0]))      # joint 0 lowers the left hand
    f = make_filter(fk)
    for _ in range(300):
        f.step(np.r_[1.0, np.zeros(25)], 0.02)
    assert fk(f.cmd)[0][2] >= f.box[0][0][2] - 1e-9


def test_ik_reaches_forward_kinematics(env):
    rng = np.random.default_rng(0)
    for side in ("left", "right"):
        ik = ArmIK(env.m, side)
        for _ in range(5):
            q = np.clip(ik.rest + rng.normal(0, .15, 7), ik.lo, ik.hi)
            p, R = ik.fk(q)
            _, ep, er = ik.solve(p, R, ik.rest, iters=100)
            assert ep < 2e-3 and er < 2e-2


def test_observation_is_deployable(env):
    """The observation must not change when only privileged quantities change."""
    src = inspect.getsource(PickPlaceEnv.observe)
    assert not re.search(r"obj_pose|params|xpos|mass|friction|contact|mocap", src)
    env.reset(3, "box")
    env.pose_meas = env.pose_meas.copy()
    state = env.rng.bit_generator.state
    a = env.observe()
    env.d.joint("box_free").qpos[:3] += 0.1         # move the true object without a new camera measurement
    env.params["mass"], env.params["friction"] = 9.0, 9.0
    env.rng.bit_generator.state = state
    assert np.array_equal(a, env.observe()) and a.shape == (OBS_DIM,)


def test_no_shortcut_in_model(env):
    """No constraint and no mocap on the objects: they can only move through contact. Constraints exist only inside the two hands."""
    import mujoco
    m = env.m
    for k in range(m.neq):
        if m.eq_type[k] == mujoco.mjtEq.mjEQ_JOINT:
            bodies = [m.jnt_bodyid[j] for j in (m.eq_obj1id[k], m.eq_obj2id[k])]
        else:
            assert m.eq_type[k] == mujoco.mjtEq.mjEQ_CONNECT
            bodies = [m.eq_obj1id[k], m.eq_obj2id[k]]
        assert all(m.body(b).name.startswith(("L_", "R_hand_")) for b in bodies)
    for o in ("bottle", "box"):
        assert m.body(o).mocapid[0] == -1


def test_gripper_is_the_urdf_linkage(env):
    """Revolute joints only, driven by the URDF joint, closed loops stay closed and the opening follows the four-bar geometry."""
    import mujoco
    m, d = env.m, mujoco.MjData(env.m)
    joints = [m.joint(j) for j in range(m.njnt) if m.joint(j).name.startswith(("right_claw", "R_hand_"))]
    assert len(joints) == 8 and all(j.type[0] == mujoco.mjtJoint.mjJNT_HINGE for j in joints)
    assert np.allclose(m.joint("right_claw_joint").range, [-1, 0])
    env.reset(0, "bottle")
    gap = lambda e: np.linalg.norm(e.d.geom("pad_narrow").xpos - e.d.geom("pad_wide").xpos)
    wide = gap(env)
    for i in range(2):
        a, b = m.equality(("R_narrow_loop", "R_wide_loop")[i]).id, env.d
        p = b.xpos[m.eq_obj1id[a]] + b.xmat[m.eq_obj1id[a]].reshape(3, 3) @ m.eq_data[a, :3]
        q = b.xpos[m.eq_obj2id[a]] + b.xmat[m.eq_obj2id[a]].reshape(3, 3) @ m.eq_data[a, 3:6]
        assert np.linalg.norm(p - q) < 5e-4
    act = env.action.copy()
    act[24] = 0
    for _ in range(45):
        env.step(act)
    assert wide > 0.11 and gap(env) < 0.012


def test_box_symmetry():
    R = rotvec(np.array([0, 0, 0.3]))
    assert np.allclose(canonical(R @ rotvec(np.array([0, 0, np.pi / 2])), "box"), R)


def test_reset_is_reproducible(env):
    assert np.array_equal(env.reset(11, "bottle"), env.reset(11, "bottle"))


@pytest.mark.parametrize("obj", ["bottle", "box"])
def test_replaying_expert_actions_succeeds(env, obj):
    env.reset(5, obj)
    ex, act, log = Expert(env), env.action, []
    while not env.done():
        act = ex.act(act).astype(np.float32)
        log.append(act)
        env.step(act)
    assert env.success()
    env.reset(5, obj)
    for a in log:
        env.step(a)
    assert env.success() and log[0].shape == (ACT_DIM,)


def test_choose_start():
    """The object starts where it is told, the other values stay random, and impossible places are refused."""
    from x2pp.env.start import choose_start
    e = PickPlaceEnv()
    for obj, pos in (("bottle", (4, -3)), ("box", (-5, 2)), ("bottle", (0, 0))):
        choose_start(e, obj, pos, 20)
        centre = e.usual[0][obj + "_zone"]
        masses = []
        for seed in (1, 2):
            e.reset(seed, obj)
            assert np.allclose(e.obj_pose()[0][:2], centre + np.array(pos) / 100, atol=1e-6)
            masses.append(e.params["mass"])
        assert masses[0] != masses[1]
    choose_start(e, "box", (0, 0), 20)
    e.reset(1, "box")
    assert np.isclose(np.degrees(e.params["yaw"]), e.usual[0]["box_yaw_deg"] + 20)
    for obj, pos in (("bottle", (0, -20)), ("box", (0, 23)), ("box", (60, 0))):
        with pytest.raises(ValueError):
            choose_start(e, obj, pos)
