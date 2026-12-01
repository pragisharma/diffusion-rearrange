"""Collect expert demonstrations in simulation.

    python -m scripts.collect --episodes 1500

Writes data/demos.npz (per-step arrays) and data/episodes.csv (per-episode summary).
Targets never move during demonstrations: the policies only ever see static-target data.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os

import numpy as np
import pandas as pd

TAIL = 10  # extra steps recorded after a cube is placed (teaches "let go, lift, wait")


def run_episode(args):
    ep, n, seed = args
    global ENV
    from rearrange.env import RearrangeEnv
    from rearrange.expert import Sequencer, all_placed, expert_action, make_obs

    if "ENV" not in globals():
        ENV = RearrangeEnv(1)
    env = ENV
    rng = np.random.default_rng(seed)
    env.reset(n, seed=seed, random_ee=bool(rng.random() < 0.5))
    lift, gain = rng.uniform(0.08, 0.16), rng.uniform(5.0, 10.0)
    noise = rng.choice([0.0, 0.1, 0.2])  # DART-style: noise is executed, clean action is the label
    seq = Sequencer()
    s0 = env.state()
    rows, tail = [], 0
    for t in range(300 * n):
        s = env.state()
        i = seq.update(s)
        a = expert_action(s, i, lift, gain)
        rows.append((make_obs(s, i), a, i, s["ee"], s["width"], s["cubes"].copy()))
        exec_a = a.copy()
        exec_a[:3] += rng.normal(0, noise, 3) * (rng.random() < 0.5)
        env.step(exec_a)
        if all_placed(env.state()):
            tail += 1
            if tail > TAIL:
                break
    sT = env.state()
    final_err = np.linalg.norm(sT["cubes"][:, :2] - sT["targets"][:, :2], axis=1)
    cubes = np.full((len(rows), 4, 3), np.nan)
    cubes[:, :n] = np.stack([r[5] for r in rows])
    targets = np.full((4, 3), np.nan)
    targets[:n] = sT["targets"]
    # how far did each cube get pushed around while it was NOT the active cube?
    act_idx = np.array([r[2] for r in rows])
    step_move = np.linalg.norm(np.diff(cubes[:, :n, :2], axis=0), axis=2)  # (T-1, n)
    passive = sum(step_move[act_idx[:-1] != j, j].sum() for j in range(n))
    meta = dict(
        episode=ep, n_objects=n, seed=seed, steps=len(rows) - tail, success=bool(tail > 0),
        max_final_err=float(final_err.max()), lift=lift, gain=gain, noise=noise,
        travel=float(np.linalg.norm(s0["cubes"][:, :2] - s0["targets"][:, :2], axis=1).sum()),
        reach=float(np.linalg.norm(s0["cubes"][0, :2] - s0["ee"][:2])),
        start_x=float(s0["cubes"][0, 0]), start_y=float(s0["cubes"][0, 1]),
        goal_x=float(s0["targets"][0, 0]), goal_y=float(s0["targets"][0, 1]),
        passive_disturbance=float(passive),
    )
    return dict(
        obs=np.stack([r[0] for r in rows]), act=np.stack([r[1] for r in rows]).astype(np.float32),
        active=act_idx, ee=np.stack([r[3] for r in rows]), width=np.array([r[4] for r in rows]),
        cubes=cubes, targets=targets, meta=meta,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(ep, 1 + ep % 3, 10_000 + ep) for ep in range(a.episodes)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(run_episode, jobs, chunksize=8)
    ep_id = np.concatenate([np.full(len(r["obs"]), r["meta"]["episode"]) for r in res])
    cat = lambda k: np.concatenate([r[k] for r in res])
    # split by episode: 80 / 10 / 10
    perm = np.random.default_rng(0).permutation(a.episodes)
    split = np.empty(a.episodes, dtype="<U5")
    split[perm[: int(0.8 * a.episodes)]] = "train"
    split[perm[int(0.8 * a.episodes): int(0.9 * a.episodes)]] = "val"
    split[perm[int(0.9 * a.episodes):]] = "test"
    np.savez_compressed(
        f"{a.out}/demos.npz", obs=cat("obs"), act=cat("act"), active=cat("active"), ee=cat("ee"),
        width=cat("width"), cubes=cat("cubes"), episode=ep_id,
        targets=np.stack([r["targets"] for r in res]), split=split,
    )
    df = pd.DataFrame([r["meta"] for r in res])
    df["split"] = split
    df.to_csv(f"{a.out}/episodes.csv", index=False)
    print(f"{len(df)} episodes, {len(ep_id)} steps, expert success {df.success.mean():.3f}")
    print(df.groupby("n_objects")[["steps", "success", "max_final_err"]].mean())


if __name__ == "__main__":
    main()
