// Closed-loop success of each policy in the browser world:  node site/eval.mjs [episodes] [k]
import { readFileSync } from 'node:fs';
import { policyFromBuffers } from './policy.js';
import { World, Runner, allPlaced, errors, isHolding, rng } from './sim.js';

const N = +(process.argv[2] || 30), K = +(process.argv[3] || 8);
const load = (n) => policyFromBuffers(JSON.parse(readFileSync(new URL(`../public/models/${n}.json`, import.meta.url))),
  readFileSync(new URL(`../public/models/${n}.bin`, import.meta.url)).buffer.slice(0));
const policies = { expert: 'expert', mlp: load('mlp'), diffusion: load('diffusion') };

function episode(pol, n, seed, corr) {
  const w = new World(seed); w.reset(n, seed);
  const r = new Runner(policies[pol], { k: K, seed });
  const R = rng(seed + 7);
  let streak = 0, moved = false;
  const tMax = 150 + 150 * n + (corr ? 150 : 0);
  for (let t = 0; t < tMax; t++) {
    let s = w.state();
    if (corr && !moved && ((corr === 'carry' && isHolding(s, 0)) || (corr === 'placed' && n === 1 && allPlaced(s)))) {
      const ang = R.uniform(0, 2 * Math.PI);
      w.setTarget(0, [s.targets[0][0] + 0.1 * Math.cos(ang), s.targets[0][1] + 0.1 * Math.sin(ang)]);
      r.notifyCorrection(); moved = true; s = w.state();
    }
    w.step(r.step(s));
    if ((!corr || moved) && allPlaced(w.state())) { if (++streak >= 5) return { ok: true, t, ms: r.inferMs / Math.max(1, r.nInfer) }; } else streak = 0;
  }
  return { ok: false, t: tMax, err: Math.max(...errors(w.state())), ms: r.inferMs / Math.max(1, r.nInfer) };
}

for (const [label, n, corr] of [['1 cube', 1, null], ['2 cubes', 2, null], ['1 cube, target moved while carrying', 1, 'carry'], ['1 cube, target moved after placing', 1, 'placed']]) {
  const row = [];
  for (const pol of Object.keys(policies)) {
    let ok = 0, steps = 0, ms = 0;
    for (let i = 0; i < N; i++) { const e = episode(pol, n, 90000 + i, corr); ok += e.ok; steps += e.t; ms += e.ms; }
    row.push(`${pol} ${(100 * ok / N).toFixed(0)}% (${(steps / N * 0.04).toFixed(1)} s${pol === 'expert' ? '' : `, ${(ms / N).toFixed(0)} ms/plan`})`);
  }
  console.log(`${label.padEnd(38)} ${row.join('   ')}`);
}
