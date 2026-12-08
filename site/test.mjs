// Check the JavaScript ports against PyTorch / PyBullet:  node site/test.mjs
// (needs `python -m scripts.build_web --tests` first)
import { readFileSync } from 'node:fs';
import { policyFromBuffers } from './policy.js';
import { Panda } from './robot.js';

const ref = JSON.parse(readFileSync(new URL('./test/reference.json', import.meta.url)));
const robot = JSON.parse(readFileSync(new URL('../public/robot.json', import.meta.url)));
const load = (n) => policyFromBuffers(JSON.parse(readFileSync(new URL(`../public/models/${n}.json`, import.meta.url))),
  readFileSync(new URL(`../public/models/${n}.bin`, import.meta.url)).buffer.slice(0));
const maxDiff = (a, b) => Math.max(...a.flat().map((v, i) => Math.abs(v - b.flat()[i])));
let ok = true;
const check = (name, d, tol) => { const pass = d < tol; ok &&= pass; console.log(`${pass ? 'ok  ' : 'FAIL'} ${name}: max diff ${d.toExponential(2)}`); };

// forward kinematics: link positions (orientation via quaternion sign-agnostic dot product)
const panda = new Panda(robot);
for (const [i, c] of ref.fk.entries()) {
  panda.q = Float64Array.from(c.q); panda.finger = c.finger;
  const P = panda.poses();
  const dp = Math.max(...c.poses.map((p, k) => Math.hypot(p[0] - P[k][0], p[1] - P[k][1], p[2] - P[k][2])));
  const dq = Math.max(...c.poses.map((p, k) => 1 - Math.abs(p[3] * P[k][3] + p[4] * P[k][4] + p[5] * P[k][5] + p[6] * P[k][6])));
  check(`FK pose ${i} position`, dp, 1e-5); check(`FK pose ${i} rotation`, dq, 1e-6);
}
// IK: follow a continuous path through the workspace (the hand moves <= 2 cm per step)
panda.q = Float64Array.from(robot.neutral);
{
  const way = [[0.038, 0, 0.197], [0.15, -0.24, 0.02], [-0.16, 0.24, 0.02], [-0.16, -0.24, 0.3], [0.16, 0.24, 0.25], [0.0, 0.0, 0.01]];
  let worstP = 0, worstR = 0, cur = way[0].slice();
  for (const w of way.slice(1)) {
    for (;;) {
      const d = w.map((v, k) => v - cur[k]), n = Math.hypot(...d);
      if (n < 1e-9) break;
      cur = cur.map((v, k) => v + d[k] * Math.min(1, 0.02 / n));
      panda.solve(cur);
      const M = panda.ee();
      worstP = Math.max(worstP, Math.hypot(M[3] - cur[0], M[7] - cur[1], M[11] - cur[2]));
      worstR = Math.max(worstR, 1 + M[10]);
    }
  }
  check('IK path: hand position', worstP, 3e-3);
  check('IK path: gripper pointing down', worstR, 1e-2);
}
// policies
const hist = (o) => o.map((r) => Float32Array.from(r));
const mlp = load('mlp');
let t0 = performance.now();
check('MLP chunk', maxDiff(mlp.predict(hist(ref.policies.mlp.obs)).map((a) => [...a]), ref.policies.mlp.act), 1e-4);
console.log(`     MLP ${(performance.now() - t0).toFixed(1)} ms`);
const dif = load('diffusion');
const R = ref.policies.diffusion;
const cond = (() => { const w = dif.w, m = w.get('norm.obs_mean'), s = w.get('norm.obs_std'); return Float32Array.from(R.obs.flatMap((o) => o.map((v, i) => (v - m[i]) / s[i]))); })();
const eps = dif.net(Float32Array.from(R.noise.flat()), R.t0, cond);
check('U-Net noise prediction', maxDiff([[...eps]], [R.eps0.flat()]), 1e-4);
t0 = performance.now();
const act = dif.predict(hist(R.obs), { noise: R.noise.flat() });
console.log(`     diffusion plan ${(performance.now() - t0).toFixed(1)} ms`);
check('diffusion chunk (10 DDIM steps)', maxDiff(act.map((a) => [...a]), R.act), 2e-3);
process.exit(ok ? 0 : 1);
