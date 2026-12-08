# How the diffusion policy works (in this project)

## The job

Every time the robot replans, the policy gets the **last two observations** (13 numbers each:
hand height, gripper width, where the cube is relative to the hand, where the target is
relative to the cube, plus fine-scale copies of those offsets) and must output a **plan of 16
future actions** (each: move the hand dx, dy, dz and open/close the gripper). The robot runs
the first `k` of them, then asks again.

## The MLP: one guess

The MLP maps the observation straight to the 16×4 plan and is trained to minimise squared error
against the expert's plan. When several futures are plausible from the same state (go now or
wait a step, close the gripper at step 9 or step 11), the squared-error-optimal answer is their
**average**. Averages are fine for the next action, but further into the future the plausible
futures spread out more, so the averaged plan gets slower and the gripper command drifts
towards "half open" (see `why_horizon.md`).

## The diffusion policy: start from noise, remove it step by step

Training (`rearrange/models.py`, `DiffusionPolicy.loss`):

1. Take an expert plan `A` (16×4) from the data.
2. Pick a random noise level `t` between 1 and 100 and mix: `A_t = √ᾱ_t · A + √(1−ᾱ_t) · ε`,
   where `ε` is pure Gaussian noise. At `t = 1` this is almost the clean plan, at `t = 100`
   almost pure noise (cosine schedule).
3. The network (a 1-D U-Net over the 16 time steps) sees `A_t`, `t`, and the observations,
   and must predict the noise `ε` that was added. Loss: squared error on `ε`.

The observation and `t` enter every layer of the U-Net through **FiLM**: each layer computes a
per-channel scale and shift from them, so "where are the cube and target" steers how the
network cleans the plan.

Acting (`DiffusionPolicy.predict`, 10 DDIM steps):

1. Start with a random 16×4 plan of pure noise.
2. Ask the network which part of it is noise, remove a bit of that, repeat (100 → 90 → … → 0).
3. The result is one clean, specific plan.

Why this avoids averaging: the network never has to output "the" answer in one shot. Early
steps decide coarse things (which direction, roughly when to grasp); later steps refine.
Different starting noise lands on different plausible plans, but each one is a *real* plan
(committed speed, decisive gripper), not a blend of several. This is a sample from the learned
distribution of expert plans, rather than its mean.

## What the U-Net adds

The U-Net is a convolution over **time**: neighbouring actions in the plan are processed
together, with down-sampling (to see the whole 16-step shape) and up-sampling with skip
connections (to keep step-level detail). That is a built-in preference for smooth, coherent
plans. The `unet_bc` ablation (same U-Net, trained to output the plan in one shot with squared
error, no noise) separates "this architecture" from "the denoising objective".

## Costs

- 10 network calls per plan instead of 1: ~12 ms vs 0.14 ms on one CPU thread.
- Plans are random: two calls from the same state can differ (the demo's orange line wiggles).
- Slower to finish easy static tasks than the MLP.

## Key numbers

| | MLP | Diffusion |
|---|---|---|
| Parameters | 0.83 M | 1.16 M |
| Calls to the network per plan | 1 | 10 |
| Output | the mean plan | one sampled plan |
| Loss | MSE on actions | MSE on the added noise |
