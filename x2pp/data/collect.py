"""Collect demonstrations with the scripted expert, or DAgger episodes with a policy.

    python -m x2pp.data.collect --out data/demos.npz --episodes 1500            (per object)
    python -m x2pp.data.collect --out data/dagger1.npz --episodes 400 --policy checkpoints/mlp.pt

Only successful episodes are stored. The stored action is the clean expert action; the executed action has noise, so
the data contains recoveries. In DAgger mode the policy drives for a random time while the expert follows the phase,
then the expert takes over and only its part is stored.
"""
import argparse
import time
from multiprocessing import Pool

import numpy as np

from x2pp.env.sim import OBJECTS, ROOT, PickPlaceEnv, load_cfg
from x2pp.expert.scripted import Expert

_W = {}


def geometry_only():
    """Ablation: object and tray poses still vary, physics, sensors and latency are nominal."""
    c = load_cfg("randomisation")
    c.update(bottle_mass=[.25, .25], box_mass=[.15, .15], friction=[.8, .8], actuator_gain=[1, 1], gravity_comp=[1, 1], joint_pos_std=0,
             joint_vel_std=0, pose_pos_std=0, pose_rot_std_deg=0, pose_rate_hz=[30, 30], pose_age_s=[0, 0], action_latency_s=[0, 0],
             camera_pos=0, camera_rot_deg=0)
    return c


def init(randomise, policy):
    _W["env"] = PickPlaceEnv(rand_cfg=None if randomise else geometry_only())
    _W["ex"] = Expert(_W["env"])
    _W["pol"] = None
    if policy:
        import torch
        torch.set_num_threads(1)
        from x2pp.policy.runner import PolicyRunner
        _W["pol"] = PolicyRunner.load(policy)


def episode(a):
    seed, obj = a
    env, ex, pol = _W["env"], _W["ex"], _W["pol"]
    rng = np.random.default_rng(seed + 10 ** 7)
    obs = env.reset(seed, obj)
    ex.reset(speed=rng.uniform(0.85, 1.15))
    side = 0 if obj == "bottle" else 7
    O, A = [], []
    if pol:
        pol.reset()
        for _ in range(rng.integers(10, 210)):
            if env.done():
                break
            ex.shadow()
            obs = env.step(pol.act(obs))
        if env.done():
            return None         # nothing left to correct (success, or object on the floor)
        env.max_time = env.t + 10.0
        ex.v = ex.w = 0.0
    sig = rng.choice([0.0, 0.006, 0.015])
    ou, clean = np.zeros(7), env.action
    while not env.done():
        clean = ex.act(clean)       # reference = clean command: the label always leads back to the nominal path
        O.append(obs)
        A.append(clean.astype(np.float32))
        ou = 0.9 * ou + sig * np.sqrt(1 - 0.81) * rng.normal(size=7)
        noisy = clean.copy()
        noisy[side:side + 7] += ou
        obs = env.step(noisy)
    ok = env.success()
    env.max_time = 12.0
    return (ok, seed, obj, np.array(O), np.array(A)) if len(O) > 5 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=1500)
    ap.add_argument("--objects", nargs="+", default=list(OBJECTS))
    ap.add_argument("--policy")
    ap.add_argument("--no-rand", action="store_true", help="vary only the geometry (ablation)")
    ap.add_argument("--seed", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    t0, O, A, L, S, B, tried = time.time(), [], [], [], [], [], {}
    with Pool(a.workers, init, (not a.no_rand, a.policy)) as pool:
        for k, obj in enumerate(a.objects):
            n = m = 0
            for r in pool.imap_unordered(episode, ((a.seed + k * 500_000 + i, obj) for i in range(a.episodes)), chunksize=4):
                if r is None:
                    continue
                m += 1
                if r[0]:
                    n += 1
                    O.append(r[3]); A.append(r[4]); L.append(len(r[3])); S.append(r[1]); B.append(OBJECTS.index(obj))
            tried[obj] = (n, m)
            print(f"{obj}: {n} successes of {m} expert runs ({100 * n / max(m, 1):.1f}%), {time.time() - t0:.0f} s", flush=True)
    np.savez(ROOT / a.out, obs=np.concatenate(O), act=np.concatenate(A), length=np.array(L), seed=np.array(S), obj=np.array(B))
    print(f"saved {a.out}: {len(L)} episodes, {sum(L)} steps")


if __name__ == "__main__":
    main()
