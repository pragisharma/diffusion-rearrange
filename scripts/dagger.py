"""DAgger (Ross et al., 2011): let the learner drive, let the expert label.

    python -m scripts.dagger --rounds 3

Behaviour cloning only sees states the EXPERT visits. When the learned policy makes a
small mistake, it lands in a state the expert never reached, so it never saw how to
recover, and mistakes compound. DAgger fixes this by repeating:

  1. Roll out the CURRENT LEARNER (here with random mid-task target corrections and long
     action horizons, the conditions under which the plain MLP fails).
  2. At visited states, ask the expert what it would have done: save the simulator,
     run the expert 16 steps from there, record its actions, restore the simulator.
  3. Add these (state, expert action chunk) pairs to the training set and retrain.

The learner never executes expert actions; it only gets corrected labels for the places
its own behaviour leads to. Our expert is a program that can label any state, which is
what makes DAgger cheap here (with a human expert it is expensive).

Each round writes data_dagger/round<r>/dagger.npz and trains checkpoints/mlp_dagger<r>.pt.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import subprocess
import sys

import numpy as np

LABEL_EVERY = 3  # label one state in three (labelling costs 16 extra simulator steps)


def rollout(job):
    ckpt, seed, n = job
    import torch

    from rearrange.env import RearrangeEnv
    from rearrange.expert import Sequencer, all_placed, expert_action, is_holding
    from rearrange.models import HORIZON, OBS_HORIZON, load_policy
    from rearrange.runner import Runner
    from scripts.collect import _corr_target

    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    env = RearrangeEnv(1)
    env.reset(n, seed=seed, random_ee=bool(rng.random() < 0.5))
    runner = Runner(load_policy(ckpt), k=int(rng.choice([4, 8, 16])), seed=seed)
    corr = dict(phase=str(rng.choice(["reach", "transport", "placed"])), dist=float(rng.choice([0.05, 0.10, 0.20])),
                cube=int(rng.integers(n)), t=None) if rng.random() < 0.7 else None
    obs_hist, chunks = [], []
    t_max = 300 * n + 150
    for t in range(t_max):
        s = env.state()
        if corr and corr["t"] is None:
            c = corr["cube"]
            err_c = np.linalg.norm(s["targets"][c, :2] - s["cubes"][c, :2])
            fire = {"reach": runner.seq.active == c and not is_holding(s, c) and 0.02 < np.linalg.norm(s["cubes"][c, :2] - s["ee"][:2]) < 0.08,
                    "transport": is_holding(s, c) and err_c > 0.04,
                    "placed": err_c < 0.02 and s["width"] > 0.06 and s["ee"][2] > s["cubes"][c, 2] + 0.04}[corr["phase"]]
            if fire and t > 3:
                new = _corr_target(rng=rng, s=s, i=c, dist=corr["dist"])
                if new is not None:
                    env.set_target(c, new)
                    runner.notify_correction()
                    corr["t"] = t
                    s = env.state()
        a = runner.step(s)  # also advances the runner's sequencer and history
        active = runner.active
        hist = list(runner.hist)  # the learner's own two-frame history (reset when the active cube changes)
        if t % LABEL_EVERY == 0:
            # expert's 16-step answer from exactly this state, then rewind
            sid, t_saved = env.sim.save_state(), env.t
            seq = Sequencer()
            seq.active = active
            chunk = []
            for _ in range(HORIZON):
                ss = env.state()
                i = seq.update(ss)
                if i != active:  # the expert would move on to another cube: pad with "hold still, open"
                    chunk.append(np.array([0.0, 0.0, 0.0, 1.0]))
                    continue
                ea = expert_action(ss, i)
                chunk.append(ea)
                env.step(ea)
            env.sim.restore_state(sid)
            env.sim.remove_state(sid)
            env.t = t_saved
            h = [hist[0]] * (OBS_HORIZON - len(hist)) + hist
            obs_hist.append(np.stack(h))
            chunks.append(np.stack(chunk))
        env.step(a)
        if all_placed(env.state()) and (corr is None or corr["t"] is not None or corr["phase"] != "placed"):
            break
    env.close()
    return np.array(obs_hist, dtype=np.float32), np.array(chunks, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=600, help="learner rollouts per round")
    ap.add_argument("--start", default="checkpoints/mlp.pt")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    ckpt, rounds_done = a.start, []
    for r in range(1, a.rounds + 1):
        out = f"data_dagger/round{r}"
        os.makedirs(out, exist_ok=True)
        # seeds 20000+: not used by the demonstrations (10000+) or any evaluation (50000+)
        jobs = [(ckpt, 20_000 + 1000 * r + i, 1 + i % 3) for i in range(a.episodes)]
        with mp.get_context("spawn").Pool(a.workers) as pool:
            res = pool.map(rollout, jobs, chunksize=4)
        oh = np.concatenate([x[0] for x in res if len(x[0])])
        ch = np.concatenate([x[1] for x in res if len(x[1])])
        np.savez_compressed(f"{out}/dagger.npz", obs_hist=oh, act_chunk=ch)
        rounds_done.append(out)
        print(f"round {r}: {len(oh)} expert-labelled states from {a.episodes} rollouts of {ckpt}", flush=True)
        name = f"mlp_dagger{r}"
        subprocess.run([sys.executable, "-m", "scripts.train", "--model", "mlp", "--device", "cpu", "--batch", "1024",
                        "--epochs", "30", "--name", name, "--extra-data", *rounds_done], check=True,
                       stdout=open(f"logs/train_{name}.log", "w"), stderr=subprocess.STDOUT)
        ckpt = f"checkpoints/{name}.pt"
        print(f"round {r}: trained {ckpt}", flush=True)


if __name__ == "__main__":
    main()
