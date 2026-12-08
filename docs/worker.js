// Runs the simulation and the policies off the main thread (port of server/app.py's Sim).
// Talks to app.js with the same messages the Python server used over its WebSocket.
import { loadPolicy, HORIZON } from './policy.js';
import { World, Runner, allPlaced, errors, COLORS, CUBE, MAX_OBJECTS, SUCCESS_TOL, X_RANGE, Y_RANGE, TABLE_Z, DT } from './sim.js';
import { Panda } from './robot.js';

let world, runner, panda, policies = { expert: 'expert' }, policy = 'diffusion', k = 8, event = false, paused = false;
let events = [], eventId = 0, doneT = null, corr = null, nCorr = 0, wasPlaced = [], trail = [];
const cmds = [];

function log(msg) {
  eventId += 1;
  events = [...events, { id: eventId, t: +(world.t * DT).toFixed(2), msg }].slice(-200);
}
function newRunner() { runner = new Runner(policies[policy], { k, event, seed: (Date.now() % 2 ** 31) | 0 }); }
function newEpisode() {
  doneT = null; corr = null; nCorr = 0; wasPlaced = Array(world.n).fill(false); trail = [];
  log(`new scene: ${world.n} cube(s), policy=${policy}, action horizon k=${k}${event ? ', replan on correction' : ''}`);
}

function handle(c) {
  if (c.type === 'target') {
    const i = c.i | 0;
    if (i < 0 || i >= world.n) return;
    world.setTarget(i, [c.x, c.y]); runner.notifyCorrection();
    if (c.final) {
      nCorr += 1; corr = { t: world.t, delay: null, recovery: null, cube: i }; doneT = null;
      const [tx, ty] = world.targets[i];
      log(`CORRECTION #${nCorr}: target ${i + 1} moved to (${tx >= 0 ? '+' : ''}${tx.toFixed(2)}, ${ty >= 0 ? '+' : ''}${ty.toFixed(2)})`);
    }
  } else if (c.type === 'reset') {
    world.reset(c.n || world.n, (Date.now() * 7) % 2 ** 31); panda.q = Float64Array.from(panda.r.neutral);
    newRunner(); newEpisode();
  } else if (c.type === 'config') {
    if (c.policy in policies) policy = c.policy;
    if (c.k !== undefined) k = Math.max(1, Math.min(HORIZON, c.k | 0));
    if (c.event !== undefined) event = !!c.event;
    const active = runner.seq.active;
    newRunner(); runner.seq.active = runner.active = active;
    log(`settings: policy=${policy}, k=${k}, replan on correction=${event ? 'on' : 'off'}`);
  } else if (c.type === 'pause') {
    paused = !!c.paused;
  } else if (c.type === 'nudge') {
    const i = Math.floor(Math.random() * world.n), ang = Math.random() * 2 * Math.PI, t = world.targets[i];
    const x = Math.min(X_RANGE[1], Math.max(X_RANGE[0], t[0] + 0.1 * Math.cos(ang)));
    const y = Math.min(Y_RANGE[1], Math.max(Y_RANGE[0], t[1] + 0.1 * Math.sin(ang)));
    handle({ type: 'target', i, x, y, final: true });
  }
}

function tick() {
  const r = runner;
  let s = world.state(), a;
  if (policy !== 'expert' && allPlaced(s)) { a = [0, 0, 0, 1]; r.queue = []; r.replanned = false; } // supervisor: wait
  else a = r.step(s);
  if (r.replanned && corr && corr.delay === null) {
    corr.delay = world.t - corr.t;
    if (policy !== 'expert') log(`replanned ${corr.delay} step(s) = ${Math.round(corr.delay * DT * 1000)} ms after the correction`);
  }
  world.step(a);
  s = world.state();
  const err = errors(s);
  const placed = err.map((e, i) => e < SUCCESS_TOL && s.cubes[i][2] < CUBE);
  placed.forEach((now, i) => {
    if (now && !wasPlaced[i] && !(r.active === i && s.width < 0.06)) { log(`cube ${i + 1} placed, error ${(err[i] * 1000).toFixed(1)} mm`); wasPlaced[i] = true; }
    else if (wasPlaced[i] && !now) wasPlaced[i] = false;
  });
  if (doneT === null && allPlaced(s)) {
    doneT = world.t;
    let msg = `ARRANGEMENT COMPLETE at ${(world.t * DT).toFixed(2)}s, max error ${(Math.max(...err) * 1000).toFixed(1)} mm, ${r.nInfer} model calls`;
    if (corr && corr.recovery === null) { corr.recovery = world.t - corr.t; msg += `, recovered ${(corr.recovery * DT).toFixed(2)}s after the correction`; }
    log(msg);
  }
  trail = [...trail, s.ee.map((v) => +v.toFixed(4))].slice(-60);
}

function snapshot() {
  const s = world.state(), err = errors(s);
  panda.solve(s.ee, 6); panda.finger = s.width / 2;
  let p = s.ee.slice();
  const plan = runner.queue.map((a) => (p = p.map((v, i) => v + a[i] * 0.05)));
  return {
    t: world.t, time: +(world.t * DT).toFixed(2), links: panda.poses(),
    cubes: s.cubes.map((c) => [...c, 0, 0, 0, 1]), targets: s.targets.map((t) => [t[0], t[1]]), err,
    placed: err.map((e) => e < SUCCESS_TOL), active: runner.active, plan, trail, policy, k, event, paused,
    done: doneT !== null, done_time: doneT === null ? null : +(doneT * DT).toFixed(2),
    n_infer: runner.nInfer, infer_ms: runner.inferMs / Math.max(runner.nInfer, 1), n_corr: nCorr,
    corr: corr && { cube: corr.cube, delay_ms: corr.delay === null ? null : Math.round(corr.delay * DT * 1000), recovery_s: corr.recovery === null ? null : +(corr.recovery * DT).toFixed(2) },
    events: events.slice(-40),
  };
}

onmessage = (e) => cmds.push(e.data);

(async () => {
  const robot = await fetch('./robot.json').then((r) => r.json());
  panda = new Panda(robot);
  world = new World(Date.now() % 2 ** 31);
  postMessage({ type: 'loading', msg: 'loading models…' });
  for (const name of ['mlp', 'diffusion']) {
    try { policies[name] = await loadPolicy('./models', name); } catch (err) { postMessage({ type: 'loading', msg: `could not load ${name}: ${err}` }); }
  }
  if (!('diffusion' in policies)) policy = 'expert';
  newRunner(); newEpisode();
  postMessage({
    type: 'init', visuals: robot.visuals, colors: COLORS, cube: CUBE, max_objects: MAX_OBJECTS, policies: Object.keys(policies),
    horizon: HORIZON, tol: SUCCESS_TOL, table_z: TABLE_Z,
    bounds: { x: [X_RANGE[0] - 0.02, X_RANGE[1] + 0.02], y: [Y_RANGE[0] - 0.02, Y_RANGE[1] + 0.02] },
  });
  let next = performance.now();
  for (;;) {
    while (cmds.length) { try { handle(cmds.shift()); } catch (err) { console.error('bad command', err); } }
    if (!paused) tick();
    postMessage(snapshot());
    next += DT * 1000;
    const wait = next - performance.now();
    next = Math.max(next, performance.now() - 200);
    await new Promise((res) => setTimeout(res, Math.max(0, wait)));
  }
})();
