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
    """No weld and no mocap on the objects: they can only move through contact."""
    import mujoco
    assert not np.any(env.m.eq_type == mujoco.mjtEq.mjEQ_WELD) and not np.any(env.m.eq_type == mujoco.mjtEq.mjEQ_CONNECT)
    for o in ("bottle", "box"):
        assert env.m.body(o).mocapid[0] == -1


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
        act = ex.act(act)
        log.append(act.astype(np.float32))
        env.step(act)
    assert env.success()
    env.reset(5, obj)
    for a in log:
        env.step(a)
    assert env.success() and log[0].shape == (ACT_DIM,)
