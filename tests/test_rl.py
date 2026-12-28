import json

import numpy as np
import pytest

from x2pp.env.sim import ACT_DIM, OBS_DIM, load_cfg
from x2pp.policy.runner import PolicyRunner
from x2pp.rl.task import PRIV_DIM, BoxTask, normaliser, scaled_randomisation, to_action


def play(t, name, seed, level):
    """Step the simulator of a task with a shipped policy; yields after every step."""
    pol, obs = PolicyRunner.load(f"checkpoints/ppo_{name}.onnx"), t.reset(seed, level)
    while not t.env.done():
        obs = t.env.step(pol.act(obs))
        yield


@pytest.fixture(scope="module")
def task():
    return BoxTask(load_cfg("ppo"))


def test_curriculum_ends_at_full_randomisation():
    full = load_cfg("randomisation")
    for k, v in scaled_randomisation(1.0).items():
        assert np.allclose(v, full[k]), k


def test_full_level_gives_the_same_episode_as_the_evaluation_env(task):
    from x2pp.env.sim import PickPlaceEnv
    assert np.array_equal(task.reset(2_100_000, 1.0), PickPlaceEnv().reset(2_100_000, "box"))


def test_potential_rises_through_the_stages(task):
    """The shipped policy never shows "place" (4): it reaches the tray with the gripper turned, which counts as no grasp until the box is down."""
    phi, stages = [], []
    seen = (1, 2, 3, 5, 6)
    for _ in play(task, "box", 2_100_001, 1.0):
        p, k = task.potential()
        phi.append(p); stages.append(k)
    assert task.env.success() and set(seen) <= set(stages)
    assert phi[-1] == pytest.approx(11.0, abs=.3)
    level = [np.median([p for p, k in zip(phi, stages) if k == s]) for s in seen]
    assert level == sorted(level)


def test_privileged_state_is_not_in_the_actor_input(task):
    o = task.reset(1, 0.1)
    m, s = normaliser(task.env)
    assert o.shape == (OBS_DIM,) and task.privileged((o - m) / s).shape == (PRIV_DIM,)


def test_export_equals_training_action(tmp_path, task):
    import torch
    from x2pp.rl.ppo import export, make_actor, np_actor, numpy_layers
    cfg = load_cfg("ppo")
    net = make_actor(cfg)
    net[-1].weight.data.mul_(100)
    torch.save(dict(cfg=cfg, actor=net.state_dict()), tmp_path / "a.pt")
    export(tmp_path / "a.pt", tmp_path / "a.onnx")
    pol, (m, s) = PolicyRunner.load(tmp_path / "a.onnx"), normaliser(task.env)
    obs, e = task.reset(3, 1.0), task.env
    for _ in range(20):
        u = np_actor(np.clip((obs - m) / s, -8, 8), numpy_layers(net))
        a = to_action(u, e.action, e.act_lo, e.act_hi, task.arm_step)
        assert np.abs(pol.act(obs) - a).max() < 1e-4
        obs = e.step(a)


def test_waiting_is_free_and_progress_pays(task):
    """Hold, then compare the sum of rewards with the change of the potential."""
    from x2pp.rl.task import ACT_DIM
    task.reset(7, 0.1)
    start, total = task.phi, 0.0
    u = np.zeros(ACT_DIM)
    u[14:24] = -1.0
    u[24] = 1.0
    for _ in range(30):
        _, r, a, b = task.step(u)
        total += r
        assert not (a or b)
    assert total == pytest.approx(task.phi - start, abs=0.02)


def test_approach_reward_has_no_false_optimum():
    """Grid over offset, height and angle: only the aligned low pose is a local maximum, and at box-top height alignment always pays."""
    from x2pp.rl.task import approach
    X, Z, A = np.linspace(-.12, .12, 25), np.linspace(-.015, .195, 15), np.radians(np.linspace(0, 40, 9))
    V = np.array([[[[approach(np.array([x, y, z]), np.array([np.cos(a), np.sin(a), 0]))[0] for a in A] for z in Z] for y in X] for x in X])
    P = np.pad(V, 1, constant_values=-1)
    core = P[1:-1, 1:-1, 1:-1, 1:-1]
    top = np.ones(V.shape, bool)
    for ax in range(4):
        for d in (-1, 1):
            top &= core > np.roll(P, d, ax)[1:-1, 1:-1, 1:-1, 1:-1]
    assert np.argwhere(top).tolist() == [[12, 12, 2, 0]]           # x = y = 0, z = 0.015, angle 0
    k = np.argmin(np.abs(Z - .09))
    assert np.unravel_index(V[:, :, k].argmax(), V[:, :, k].shape) == (12, 12, 0)
    resting = approach(np.array([.01, .005, .095]), np.array([np.cos(.26), np.sin(.26), 0]))
    assert not resting[1] and resting[0] < 0.6


def test_opening_in_the_tray_pays_before_contact_is_lost(task):
    """Take over from the policy once the box is held in the tray, then open the gripper slowly."""
    for _ in play(task, "box", 2_100_006, 1.0):
        if task.potential()[1] == 5:
            break
    e = task.env
    a, phi = e.action.copy(), []
    a[24] = 0.0
    for _ in range(10):
        e.step(a)
    for g in (0.0, 0.2, 0.4, 0.6):
        a[24] = g
        e.step(a)
        assert e.touching_robot() and task.potential()[1] == 5
        phi.append(task.potential()[0])
    assert min(np.diff(phi)) > 0


# ---- bottle ----------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def bottle():
    from x2pp.rl.task import BottleTask
    return BottleTask(load_cfg("ppo_bottle"))


def test_bottle_potential_rises_through_the_stages(bottle):
    phi, stages, cost = [], [], 0.0
    for _ in play(bottle, "bottle", 2_000_006, 1.0):
        cost += bottle.motion_cost()
        p, k = bottle.potential()
        phi.append(p); stages.append(k)
    assert bottle.env.success() and set(range(1, 7)) <= set(stages) and phi[-1] == pytest.approx(11.0, abs=.3)
    level = [np.median([p for p, k in zip(phi, stages) if k == s]) for s in range(1, 7)]
    assert level == sorted(level)                       # not step by step: contact can be lost for a moment
    assert -2 < cost <= 0                               # small next to the 11 points of the task


def test_bottle_approach_has_one_optimum():
    from x2pp.rl.task import approach_bottle
    X, Y, Z = np.linspace(-.027, .213, 25), np.linspace(-.1, .1, 21), np.linspace(-.102, .218, 33)
    A = np.linspace(.2, .8, 7)                           # below 0.2 rad the angle is free
    V = np.array([[[[approach_bottle(np.array([x, y, z]), a)[0] for a in A] for z in Z] for y in Y] for x in X])
    P = np.pad(V, 1, constant_values=-1)
    core, top = P[1:-1, 1:-1, 1:-1, 1:-1], np.ones(V.shape, bool)
    for ax in range(4):
        for d in (-1, 1):
            top &= core > np.roll(P, d, ax)[1:-1, 1:-1, 1:-1, 1:-1]
    assert np.argwhere(top).tolist() == [[8, 10, 12, 0]]                # x = 0.053, y = 0, z = 0.018


def test_hard_contact_and_speed_cost(bottle):
    bottle.reset(3, 1.0)
    assert bottle.motion_cost() == 0
    bottle.force = 90.0
    assert bottle.motion_cost() == pytest.approx(-0.05 * 3.5)
    bottle.palm = bottle.palm + [0.05, 0, 0]             # 1.5 m/s
    assert bottle.motion_cost() == pytest.approx(-0.05 * 2, abs=1e-6)


def test_one_file_with_both_policies_selects_by_tag(tmp_path, task, bottle):
    import torch
    from x2pp.rl.ppo import export, make_actor
    for name, cfg in (("box", "ppo"), ("bottle", "ppo_bottle")):
        net = make_actor(load_cfg(cfg))
        net[-1].weight.data.mul_(100)
        torch.save(dict(cfg=load_cfg(cfg), actor=net.state_dict()), tmp_path / f"{name}.pt")
        export(tmp_path / f"{name}.pt", tmp_path / f"{name}.onnx")
    export(tmp_path / "box.pt", tmp_path / "both.onnx", tmp_path / "bottle.pt")
    pol = {n: PolicyRunner.load(tmp_path / f"{n}.onnx") for n in ("box", "bottle", "both")}
    for name, t in (("box", task), ("bottle", bottle)):
        o = t.reset(1, 1.0)
        assert np.abs(pol["both"].act(o) - pol[name].act(o)).max() < 1e-5
        other = "bottle" if name == "box" else "box"
        assert np.abs(pol["both"].act(o) - pol[other].act(o)).max() > 1e-2
