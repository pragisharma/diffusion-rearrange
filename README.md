# Correctable rearrangement with a diffusion policy

A simulated Franka Panda arm rearranges cubes on a table. While it works, you can drag any
target marker with your cursor and the policy adapts without retraining. The project compares a
**diffusion policy** against an **MLP behaviour-cloning** baseline, and measures how the
replanning rate trades success against compute.

SAAS Data Foundations FA26 final project (Pragya Sharma).

## Research questions and short answers

All numbers below are closed-loop simulation rollouts on held-out scenes
(full tables: [results/summary.md](results/summary.md), raw rows: `results/eval.csv`).

**RQ1. How well does a diffusion policy adapt to a target that moves mid-task, compared with an MLP?**

It depends on how often the policy replans.

- Replanning every 8 steps (320 ms), the diffusion policy completed **99.4%** of corrected
  single-cube tasks versus **87.2%** for the MLP (360 identical scene/correction pairs each;
  diffusion won 46 of the pairs they disagreed on, the MLP 2).
- Replanning every 1 to 4 steps, both policies are at 98 to 100% and there is no meaningful difference.
- The MLP's weak spot is a correction issued *after* the cube was already placed, especially a
  small one: 52% success for a 5 cm move, 88% for a 20 cm move. It tends to keep hovering as if
  the task were still finished. The diffusion policy was at 100% in those cells.

![correction heatmap](results/figures/correction_heatmap.png)

**RQ2. How does the number of actions executed per plan (k) trade success against the cost of correcting?**

| k (steps per plan) | Diffusion success | MLP success | Reaction delay | Recovery time (diffusion) | Diffusion compute / episode |
|---:|---:|---:|---:|---:|---:|
| 1  | 99.4% | 98.9% | 0 ms    | 1.10 s | 873 ms |
| 2  | 99.7% | 99.7% | ~21 ms  | 1.21 s | 471 ms |
| 4  | 99.2% | 98.3% | ~60 ms  | 1.39 s | 282 ms |
| 8  | 99.4% | 87.2% | ~120 ms | 2.06 s | 182 ms |
| 16 | 90.6% | 50.0% | ~330 ms | 4.04 s | 170 ms |

- The hypothesis holds: executing the whole 16-step chunk before looking again ("finishing the
  set sequence") is clearly worse than periodic replanning, and recovery takes about 4x longer.
- `k = 4` is the sweet spot for the diffusion policy: same success as `k = 1` at a third of the compute.
- A control run with **no** correction shows most of the `k = 16` drop is not about the
  correction at all: long open-loop chunks are simply less precise (MLP 72.5%, diffusion 92.5%
  with a target that never moves). The correction costs the MLP a further ~20 points and the
  diffusion policy almost nothing.
- Throwing the plan away the instant a target moves (event-triggered replanning) cuts the
  reaction delay to zero and shortens diffusion recovery at `k = 16` (4.0 s to 3.5 s) but barely
  changes success. Slow reaction is not what makes long horizons fail.

![replanning trade-off](results/figures/replanning_tradeoff.png)

**Honest caveats**

- The MLP is about 90x cheaper per call (0.14 ms vs 12 ms on one CPU thread) and, at small k,
  just as successful. The diffusion policy's advantage is robustness when plans are executed
  for longer, not a blanket win.
- The diffusion policy is slower to finish static tasks (3.3 s vs 2.6 s for one cube; expert 2.0 s).
- Demonstrations come from one scripted controller, so there is little real multi-modality for
  diffusion to exploit. Human demonstrations could change the picture.
- Everything is state-based (no camera images) and simulation only.
- 40 scenes per correction condition, 100 per static condition; small differences (a few points)
  are within noise. See the Wilson intervals in the figures.

### Other findings

- **Static competence (k = 8):** diffusion 100 / 100 / 98% for 1 / 2 / 3 cubes, MLP 97 / 96 / 90%, expert 100%.
- **Preserving the rest of the arrangement (3 cubes, one target moved 10 cm):** when the
  correction was issued, diffusion finished 100% of the time and the MLP ~95%. Already-placed
  cubes whose targets did not change moved a median of < 0.1 mm; the worst case was 16 mm.
  (In 5 of 60 diffusion episodes the scripted trigger for the correction never fired, so those
  episodes are excluded from that 100%; see `results/summary.md`.)
- **Which corrections fail most:** corrections after placing (10 to 15% failure pooled over
  both policies and all k) versus while reaching or carrying (3 to 7%).
- **Task difficulty:** travel distance only weakly predicts episode length in the demonstrations
  (r = 0.2); see `results/figures/eda_difficulty.png`.

## Why does diffusion beat the MLP? (follow-up experiments)

Full tables: [results/variants.md](results/variants.md), [results/why_horizon.md](results/why_horizon.md),
[results/dataset_analysis.md](results/dataset_analysis.md). How the diffusion policy works, step by step:
[results/diffusion_explained.md](results/diffusion_explained.md).

Success after a mid-task correction (360 identical scenes per model):

| Model | Params | k = 8 | k = 16 |
|---|---:|---:|---:|
| MLP | 0.83M | 87.2% | 50.0% |
| MLP, size-matched | 1.14M | 84.2% | 62.8% |
| MLP, 4x larger | 4.29M | 95.8% | 76.9% |
| U-Net trained like the MLP (no diffusion) | 1.16M | 92.5% | 76.1% |
| **Diffusion** | 1.16M | **99.4%** | **90.6%** |
| MLP trained on demos with corrections | 0.83M | 66.7% | 66.9% |
| Diffusion trained on demos with corrections | 1.16M | 99.2% | 87.5% |
| **MLP + DAgger, 2 rounds** | 0.83M | **100%** | **96.7%** |

- **Not just size.** At equal size, the U-Net architecture adds ~13 points and the diffusion
  objective another ~15. A 4x larger MLP still trails diffusion.
- **Regression plans go soft further ahead.** On unseen validation states, by step 16 of a plan the
  MLP moves at ~82% of the expert's speed and its gripper command is undecided (between open and
  close) 22-25% of the time; diffusion stays at ~96% speed and ~7% undecided, like the expert.
  Squared error averages the plausible futures, and they spread out the further ahead you look.
  At k = 16 the robot executes that soft tail; 24 of the MLP's 26 static failures were missed grasps.
- **Ambiguous data breaks the MLP.** The original demos almost never show a placed cube needing
  to move again (113 of 6,213 releases). Adding demos with mid-task target moves makes the same
  state mean "let go" or "hold on"; the MLP then hovers without releasing (k = 8: 87% to 67%),
  diffusion is unaffected.
- **Beyond behaviour cloning: DAgger** (`scripts/dagger.py`). The MLP drives, the scripted expert
  labels the states it reaches (simulator save/restore), retrain. Two rounds lift the plain MLP
  above diffusion. Its plans are still soft; it learned to recover from where they lead. This needs
  an expert that can label any state on demand, which is free here only because the expert is a
  program, and its practice runs included corrections like the test ones.

```bash
python -m scripts.analyze_dataset                                   # what is in the demos
python -m scripts.collect --episodes 3000 --corrections 0.5 --out data_corr
python -m scripts.train --model unet_bc --batch 1024 --epochs 30    # also: --hidden/--depth, --data, --name
python -m scripts.dagger --rounds 3 --episodes 400
python -m scripts.evaluate --variants mlp_1m mlp_4m unet_bc mlp_dagger2
python -m scripts.why_horizon && python -m scripts.report_variants
```

## Run the interactive demo

```bash
python -m server.app
```

Then open http://localhost:8765.

- **Drag a target ring** to change where that cube should go, at any time.
- Switch between the diffusion policy, the MLP, and the scripted expert.
- The slider sets `k`, how many actions are executed before the policy replans.
- The dashboard shows task time, placement error, model calls, inference time, reaction delay
  and recovery time after your last correction. The same events are printed to the terminal.
- The orange line is the hand path the policy currently plans to follow.

## Publish the demo on the web (GitHub Pages)

The demo also runs entirely in the browser, with no Python server, so it can be hosted on GitHub
Pages for free. The trained networks run in JavaScript (`site/policy.js`, checked against PyTorch),
and a light kinematic stand-in replaces PyBullet (`site/sim.js`): the hand follows each command
with the lag measured in the demonstrations, fingers stop on a cube, a held cube moves with the
hand. Cubes do not tip or slide, so it is a little more forgiving than the real simulator. In that
browser world, 20 scenes each at `k = 8`: expert 100%, diffusion 100%, MLP 80 to 85% on static
tasks and 45% when the target moves after placing (`node site/eval.mjs 20 8`).

1. **Build the files to publish:** `python -m scripts.build_web`. This creates a `public` folder
   (about 19 MB: page, models, robot meshes, three.js).
2. **Create a repository** on GitHub, for example `rearrange-demo`, choose **Public**, turn on
   **Add README**, and click **Create repository**.
3. **Upload your files.** On the repository's page, open **Add file** > **Upload files** and drag in
   everything *inside* `public` (the files and the `meshes`, `models` and `vendor` folders, not the
   `public` folder itself). Choose **Commit directly to the main branch** and **Commit changes**.
4. **Turn on GitHub Pages:** **Settings** > **Pages** > **Build and deployment**: Source **Deploy from
   a branch**, Branch `main`, folder `/ (root)`, **Save**.

After a few minutes it is live at `https://<your-username>.github.io/rearrange-demo/`. To publish
a new version, run `python -m scripts.build_web` again and upload the files again.

To check the JavaScript against PyTorch and PyBullet: `python -m scripts.build_web --tests && node site/test.mjs`.
To try the page locally: `python -m http.server 8770 --directory public`, then open http://localhost:8770.

## Run it from VS Code

1. Open this folder in VS Code and install the recommended Python extension when asked.
2. Open **Run and Debug** (⇧⌘D), pick **Run demo server**, and press ▶.
3. Open http://localhost:8765. Stop it with the red square in the debug toolbar.

The configuration uses the project's own `.venv`. If you don't have one yet, create it first
(see the next section).

## Reproduce everything

```bash
python -m venv .venv && source .venv/bin/activate
CFLAGS="-Dfdopen=fdopen" pip install -r requirements.txt   # the flag is only needed on recent macOS, for PyBullet

python -m scripts.collect --episodes 3000     # ~2 min: expert demonstrations -> data/
python -m scripts.eda                         # dataset figures -> results/figures/eda_*.png
python -m scripts.train --model mlp           # ~1 min on CPU
python -m scripts.train --model diffusion --batch 1024 --epochs 30   # ~15 min on Apple GPU
python -m scripts.evaluate                    # ~7 min, 7,060 episodes -> results/eval.csv
python -m scripts.report                      # figures + results/summary.md
```

Trained checkpoints are included in `checkpoints/`, so the demo runs without retraining.

## How it works

| Piece | File | Notes |
|---|---|---|
| Environment | `rearrange/env.py` | panda-gym's PyBullet wrapper and Panda robot, 1 to 4 cubes, movable targets, 25 Hz end-effector control |
| Expert | `rearrange/expert.py` | Stateless scripted pick-and-place controller; 99% success. Also the `Sequencer` that picks which cube to work on |
| Policies | `rearrange/models.py` | MLP (0.83M params) and DDPM diffusion policy with a FiLM-conditioned 1-D U-Net (1.16M params), 10-step DDIM sampling |
| Execution | `rearrange/runner.py` | Receding horizon: predict 16 actions, execute the first `k`, replan |
| Data | `scripts/collect.py` | 3,000 demonstrations (1 to 3 cubes), noise-injected for robustness, split 80/10/10 by episode |
| Evaluation | `scripts/evaluate.py` | Static, corrected, no-correction control, and 3-cube experiments on held-out seeds |
| Demo | `server/app.py`, `web/` | FastAPI + WebSocket simulation server, three.js viewer |

Design choices worth knowing:

- **The policies never saw a moving target.** Training data has static targets only. Adaptation
  comes from the target being part of the observation and from replanning.
- **Object-centric observations.** A policy sees one active cube: hand height, gripper width,
  cube relative to hand, target relative to cube, plus the same offsets at a fine (2 cm) scale.
  This is why single-cube skills transfer to several cubes. A small rule-based sequencer chooses
  the active cube, so multi-cube ordering is not learned.
- **Both policies share inputs, outputs, data and execution loop,** so differences come from the
  model class (regression vs denoising).
- **Success** means every cube is within 2 cm of its target, resting on the table, gripper
  open, for 5 consecutive steps before the time limit.

## Known limitations

- Dragging a target on top of another cube is not prevented; the arm will push things around.
- In the demo, once everything is placed a supervisor holds the arm still until a target moves.
  The evaluation instead ends the episode at that point.
- The first version of the policies (coarser observations, half the data) was noticeably worse
  (3-cube success ~80%). The reported numbers are from the second and final version; the test
  scenes were also used to judge the first version, so they are not a perfectly untouched test set.

## References

- Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion* (2023), arXiv:2303.04137
- Ho et al., *Denoising Diffusion Probabilistic Models* (2020), arXiv:2006.11239
- Gallouédec et al., *panda-gym* — https://github.com/qgallouedec/panda-gym
