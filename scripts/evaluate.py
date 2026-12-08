"""Closed-loop evaluation in simulation.  python -m scripts.evaluate

Experiments (all on held-out seeds; every policy sees exactly the same scenes/corrections):
  A  static targets, 1-3 cubes                       -> baseline competence
  B  one cube, target moved mid-episode              -> RQ1 (diffusion vs MLP) and
     swept over action horizon k                        RQ2 (replanning rate trade-off)
  S  control for B: same scenes, no correction, swept over k
  C  three cubes, one target moved mid-episode       -> is the rest of the arrangement preserved?

Writes results/eval.csv (one row per episode).
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os

import numpy as np
import pandas as pd

PHASES = ["reach", "transport", "placed"]
DISTS = [0.05, 0.10, 0.20]
KS = [1, 2, 4, 8, 16]
SETTLE = 5  # steps the arrangement must stay solved


def _new_target(rng, state, i, dist):
    from rearrange.env import MIN_SEP, X_RANGE, Y_RANGE
    old = state["targets"][i, :2]
    others = [state["targets"][j, :2] for j in range(len(state["targets"])) if j != i]
    others += [state["cubes"][j, :2] for j in range(len(state["cubes"])) if j != i]
    cand = old
    for _ in range(500):
        ang = rng.uniform(0, 2 * np.pi)
        cand = old + dist * np.array([np.cos(ang), np.sin(ang)])
        if X_RANGE[0] <= cand[0] <= X_RANGE[1] and Y_RANGE[0] <= cand[1] <= Y_RANGE[1] and \
                all(np.linalg.norm(cand - o) >= MIN_SEP for o in others):
            break
    return cand


def run_episode(job: dict) -> dict:
    global ENV, POLICIES
    import torch
    from rearrange.env import SUCCESS_TOL, RearrangeEnv
    from rearrange.expert import all_placed, is_holding
    from rearrange.models import load_policy
    from rearrange.runner import Runner

    if "ENV" not in globals():
        torch.set_num_threads(1)
        ENV = RearrangeEnv(1)
        POLICIES = {"expert": "expert"}
    if job["policy"] not in POLICIES:  # any checkpoints/<name>.pt, loaded once per worker
        POLICIES[job["policy"]] = load_policy(f"checkpoints/{job['policy']}.pt")
    env, n, seed = ENV, job["n"], job["seed"]
    env.reset(n, seed=seed)
    rng = np.random.default_rng(seed + 7919)
    runner = Runner(POLICIES[job["policy"]], k=job["k"], replan_on_correction=job["event"], seed=seed)
    s = env.state()
    d0_ee = np.linalg.norm(s["cubes"][0, :2] - s["ee"][:2])
    d0_tgt = np.linalg.norm(s["targets"][0, :2] - s["cubes"][0, :2])
    travel = float(np.linalg.norm(s["targets"][:, :2] - s["cubes"][:, :2], axis=1).sum())
    phase, t_corr, replan_delay, placed_at_corr, snap = job["phase"], None, None, [], None
    t_max = 150 + 150 * n + (150 if phase or job["exp"] == "S" else 0)
    streak, done_t, corr_i = 0, None, job.get("corr_cube", 0)
    ee_path_after = 0.0
    for t in range(t_max):
        s = env.state()
        # ---- inject the user's correction when the trigger condition is first met
        if phase and t_corr is None:
            c0, tg0 = s["cubes"][0], s["targets"][0]
            fire = {
                "reach": (not is_holding(s, 0)) and np.linalg.norm(c0[:2] - s["ee"][:2]) < 0.5 * d0_ee,
                "transport": is_holding(s, 0) and np.linalg.norm(tg0[:2] - c0[:2]) < 0.5 * d0_tgt,
                "placed": n == 1 and all_placed(s),
                # 3-cube case: cubes 0 and 1 are done and the arm is carrying the last cube
                "multi": n == 3 and bool(np.all(np.linalg.norm(s["targets"][:2, :2] - s["cubes"][:2, :2], axis=1) < SUCCESS_TOL))
                         and is_holding(s, 2),
            }[phase]
            if fire:
                env.set_target(corr_i, _new_target(rng, s, corr_i, job["dist"]))
                runner.notify_correction()
                t_corr = t
                err = np.linalg.norm(s["cubes"][:, :2] - s["targets"][:, :2], axis=1)
                placed_at_corr = [j for j in range(n) if j != corr_i and err[j] < SUCCESS_TOL]
                snap = s["cubes"].copy()
                s = env.state()
        a = runner.step(s)
        if t_corr is not None and replan_delay is None and runner.replanned:
            replan_delay = t - t_corr
        ee_before = s["ee"]
        env.step(a)
        if t_corr is not None:
            ee_path_after += float(np.linalg.norm(env.state()["ee"] - ee_before))
        if (not phase or t_corr is not None) and all_placed(env.state()):
            streak += 1
            if streak >= SETTLE:
                done_t = t + 2 - SETTLE
                break
        else:
            streak = 0
    sT = env.state()
    err = np.linalg.norm(sT["cubes"][:, :2] - sT["targets"][:, :2], axis=1)
    disturbed = max([np.linalg.norm(sT["cubes"][j, :2] - snap[j, :2]) for j in placed_at_corr], default=np.nan)
    return dict(
        **{k: job[k] for k in ("exp", "policy", "k", "event", "n", "seed", "phase", "dist")}, corr_cube=corr_i,
        success=done_t is not None, final_err=float(err.max()), steps=done_t if done_t is not None else t_max,
        corrected=t_corr is not None, t_corr=t_corr,
        recovery_steps=(done_t - t_corr) if (done_t is not None and t_corr is not None) else np.nan,
        replan_delay=replan_delay, n_infer=runner.n_infer, infer_ms=runner.infer_ms, travel=travel,
        ee_path_after=ee_path_after, disturbed_other=disturbed,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=40, help="scenes per condition in experiment B")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--variants", nargs="*", help="only run the correction (B) and control (S) experiments for these "
                    "checkpoints, at k = 4, 8, 16; writes results/eval_variants.csv")
    a = ap.parse_args()
    base = dict(k=8, event=False, phase=None, dist=0.0)
    if a.variants:
        jobs = [dict(base, exp="B", policy=pol, k=k, n=1, seed=60_000 + i, phase=ph, dist=dist)
                for pol in a.variants for k in (4, 8, 16) for ph in PHASES for dist in DISTS for i in range(a.seeds)]
        jobs += [dict(base, exp="S", policy=pol, k=k, n=1, seed=60_000 + i)
                 for pol in a.variants for k in (4, 8, 16) for i in range(a.seeds)]
        print(f"{len(jobs)} episodes on {a.workers} workers")
        with mp.get_context("spawn").Pool(a.workers) as pool:
            df = pd.DataFrame(pool.map(run_episode, jobs, chunksize=4))
        out = "results/eval_variants.csv"
        if os.path.exists(out):  # keep earlier variants' rows, replace re-run ones
            old = pd.read_csv(out)
            df = pd.concat([old[~old.policy.isin(a.variants)], df])
        df.to_csv(out, index=False)
        print(df.groupby(["exp", "policy", "k"]).success.mean().unstack().round(3))
        return
    jobs = []
    for pol in ("expert", "mlp", "diffusion"):
        for n in (1, 2, 3):
            jobs += [dict(base, exp="A", policy=pol, n=n, seed=50_000 + i) for i in range(100)]
    for ph in PHASES:
        for dist in DISTS:
            seeds = [60_000 + i for i in range(a.seeds)]
            jobs += [dict(base, exp="B", policy="expert", n=1, seed=sd, phase=ph, dist=dist) for sd in seeds]
            for pol in ("mlp", "diffusion"):
                for k in KS:
                    jobs += [dict(base, exp="B", policy=pol, k=k, n=1, seed=sd, phase=ph, dist=dist) for sd in seeds]
                for k in (8, 16):
                    jobs += [dict(base, exp="B", policy=pol, k=k, event=True, n=1, seed=sd, phase=ph, dist=dist) for sd in seeds]
    for pol in ("mlp", "diffusion"):  # control for B: same scenes and time limit, but the target never moves
        for k in KS:
            jobs += [dict(base, exp="S", policy=pol, k=k, n=1, seed=60_000 + i) for i in range(a.seeds)]
    for pol in ("expert", "mlp", "diffusion"):
        for cc in (0, 2):  # move the target of an already-placed cube / of the cube in the gripper
            jobs += [dict(base, exp="C", policy=pol, n=3, seed=70_000 + i, phase="multi", dist=0.10, corr_cube=cc) for i in range(60)]
    print(f"{len(jobs)} episodes on {a.workers} workers")
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(run_episode, jobs, chunksize=4)
    os.makedirs("results", exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv("results/eval.csv", index=False)
    print(df[df.exp == "A"].groupby(["policy", "n"])[["success", "final_err", "steps"]].mean().round(3))
    print(df[df.exp == "B"].groupby(["policy", "event", "k"])[["success", "final_err", "recovery_steps", "n_infer"]].mean().round(3))
    print(df[df.exp == "C"].groupby(["policy", "corr_cube"])[["success", "final_err", "disturbed_other"]].mean().round(3))


if __name__ == "__main__":
    main()
