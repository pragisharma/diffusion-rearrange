// The task, in the browser. A light kinematic stand-in for the PyBullet simulation the
// policies were trained in (rearrange/env.py), plus straight ports of the scripted expert,
// the cube sequencer and the receding-horizon runner (rearrange/expert.py, runner.py).
//
// What is modelled: the hand follows each commanded displacement with the lag measured in
// the demonstrations; fingers close at the measured rate and stop on a cube; a cube between
// closed fingers moves with the hand; a released cube drops onto the table; fingers landing
// on or sweeping into a cube push it. Cubes stay axis-aligned (no tipping or friction).
import { HORIZON, OBS_HORIZON } from './policy.js';

export const CUBE = 0.04, TABLE_Z = CUBE / 2, X_RANGE = [-0.16, 0.16], Y_RANGE = [-0.24, 0.24];
export const MIN_SEP = 0.10, SUCCESS_TOL = 0.02, MAX_OBJECTS = 4, DT = 0.04;
export const COLORS = [[0.91, 0.33, 0.24], [0.20, 0.56, 0.86], [0.30, 0.72, 0.42], [0.95, 0.72, 0.18]];
const FINE = 0.02, MAX_SPEED = 0.4, PLACE_TOL = 0.006;
// hand response, fitted on the noise-free demonstrations: v[t+1] = GAIN * a * 5 cm + CARRY * v[t]
const GAIN = [0.377, 0.733, 0.588], CARRY = [0.387, 0.092, 0.29];
const GRIP_RATE = 0.8, HOLD_W = 0.0388, W_MIN = CUBE - 0.012, W_MAX = 0.08;
const TIP = 0.005, FINGER_X = 0.0105, FINGER_T = 0.012; // finger pad half-width (x) and thickness (y)

const clip = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const hypot2 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

// small seeded generator (mulberry32) + Gaussian, so scenes are reproducible
export function rng(seed) {
  let s = seed >>> 0;
  const u = () => { s += 0x6D2B79F5; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  return { u, uniform: (a, b) => a + (b - a) * u(), randn: () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u()) };
}

// ------------------------------------------------------------------ the world
export class World {
  constructor(seed = Date.now()) { this.rng = rng(seed); this.reset(2); }
  samplePoints(k, avoid) {
    const pts = [];
    for (let i = 0; i < k; i++) {
      let p;
      for (let t = 0; t < 2000; t++) {
        p = [this.rng.uniform(...X_RANGE), this.rng.uniform(...Y_RANGE)];
        if ([...avoid, ...pts].every((q) => hypot2(p, q) >= MIN_SEP)) break;
      }
      pts.push(p);
    }
    return pts;
  }
  reset(n = this.n, seed = null) {
    if (seed !== null) this.rng = rng(seed);
    this.n = clip(n, 1, MAX_OBJECTS);
    const starts = this.samplePoints(this.n, []), goals = this.samplePoints(this.n, starts);
    this.cubes = starts.map((p) => ({ p: [p[0], p[1], TABLE_Z], held: false, off: null, vz: 0 }));
    this.targets = goals.map((g) => [g[0], g[1], TABLE_Z]);
    this.ee = [0.0384, 0, 0.1974]; this.v = [0, 0, 0]; this.width = 0.0;
    this.t = 0;
  }
  setTarget(i, xy) {
    this.targets[i][0] = clip(xy[0], X_RANGE[0] - 0.02, X_RANGE[1] + 0.02);
    this.targets[i][1] = clip(xy[1], Y_RANGE[0] - 0.02, Y_RANGE[1] + 0.02);
  }
  state() {
    return { ee: this.ee.slice(), width: this.width, cubes: this.cubes.map((c) => c.p.slice()), targets: this.targets.map((t) => t.slice()), t: this.t };
  }
  // finger pads: two boxes beside the hand, along world y
  pads(ee = this.ee, w = this.width) {
    return [-1, 1].map((sd) => {
      const inner = ee[1] + sd * w / 2, outer = inner + sd * FINGER_T;
      return { x: [ee[0] - FINGER_X, ee[0] + FINGER_X], y: [Math.min(inner, outer), Math.max(inner, outer)], z0: ee[2] - TIP };
    });
  }
  overlapXY(pad, c) {
    const h = CUBE / 2;
    return Math.min(pad.x[1], c.p[0] + h) - Math.max(pad.x[0], c.p[0] - h) > 0 && Math.min(pad.y[1], c.p[1] + h) - Math.max(pad.y[0], c.p[1] - h) > 0;
  }
  step(action) {
    const a = action.map((v) => clip(v, -1, 1));
    const held = this.cubes.find((c) => c.held);
    // ---- fingers
    const cmd = clip(this.width + a[3] * 0.2, W_MIN, W_MAX);
    let w = this.width + GRIP_RATE * (cmd - this.width);
    // ---- hand: lagged response, then contacts
    const v = this.v.map((vv, k) => GAIN[k] * a[k] * 0.05 + CARRY[k] * vv);
    const ee = [clip(this.ee[0] + v[0], -0.35, 0.3), clip(this.ee[1] + v[1], -0.4, 0.4), clip(this.ee[2] + v[2], TIP, 0.5)];
    if (held) ee[2] = Math.max(ee[2], TABLE_Z - held.off[2]); // a held cube cannot go through the table
    for (const c of this.cubes) {
      if (c.held) continue;
      const top = c.p[2] + CUBE / 2;
      for (const pad of this.pads(ee, this.width)) {
        if (!this.overlapXY(pad, c) || ee[2] - TIP >= top) continue;
        const wasAbove = this.ee[2] - TIP >= top - 1e-4;
        if (wasAbove) { ee[2] = top + TIP; continue; } // finger lands on the cube
        // finger sweeps into the cube sideways: push the cube out along the shallower axis
        const h = CUBE / 2;
        const px = [pad.x[1] - (c.p[0] - h), (c.p[0] + h) - pad.x[0]], py = [pad.y[1] - (c.p[1] - h), (c.p[1] + h) - pad.y[0]];
        const mx = Math.min(...px), my = Math.min(...py);
        if (mx < my) c.p[0] += px[0] < px[1] ? px[0] : -px[1];
        else c.p[1] += py[0] < py[1] ? py[0] : -py[1];
      }
    }
    // ---- grasp: closing fingers centre a cube that sits between them, then stop on it
    for (const c of this.cubes) {
      if (c.held || w >= CUBE) continue;
      const d = [c.p[0] - ee[0], c.p[1] - ee[1], c.p[2] - ee[2]];
      const between = Math.abs(d[0]) < FINGER_X + CUBE / 2 - 0.004 && d[2] > -0.022 && d[2] < 0.03
        && Math.abs(d[1]) < this.width / 2 - CUBE / 2 + 0.003;
      if (!between) continue;
      c.p[1] = ee[1]; c.held = true; c.off = [d[0], 0, d[2]]; w = HOLD_W;
    }
    for (const c of this.cubes) if (c.held && w > CUBE + 0.004) { c.held = false; c.vz = 0; }
    const holding = this.cubes.find((c) => c.held);
    if (holding) w = Math.max(Math.min(w, HOLD_W), HOLD_W);
    this.v = ee.map((x, k) => x - this.ee[k]);
    this.ee = ee; this.width = w;
    // ---- cubes: carried, or falling onto the table / another cube
    for (const c of this.cubes) {
      if (c.held) { c.p = [ee[0] + c.off[0], ee[1], ee[2] + c.off[2]]; continue; }
      let floor = TABLE_Z;
      for (const o of this.cubes) if (o !== c && Math.abs(o.p[0] - c.p[0]) < CUBE * 0.9 && Math.abs(o.p[1] - c.p[1]) < CUBE * 0.9 && o.p[2] < c.p[2]) floor = Math.max(floor, o.p[2] + CUBE);
      if (c.p[2] > floor) { c.vz += 9.81 * DT; c.p[2] = Math.max(floor, c.p[2] - c.vz * DT); } else { c.p[2] = floor; c.vz = 0; }
    }
    this.t += 1;
  }
}

// ------------------------------------------------------- task logic (expert.py)
export function makeObs(s, i) {
  const ee = s.ee, cube = s.cubes[i], tgt = s.targets[i];
  const ce = [cube[0] - ee[0], cube[1] - ee[1], cube[2] - ee[2]], tc = [tgt[0] - cube[0], tgt[1] - cube[1], tgt[2] - cube[2]];
  return Float32Array.from([ee[2], s.width, ...ce, ...tc, ...ce.map((v) => Math.tanh(v / FINE)), Math.tanh(tc[0] / FINE), Math.tanh(tc[1] / FINE)]);
}
export function isHolding(s, i) {
  const d = [0, 1, 2].map((k) => s.cubes[i][k] - s.ee[k]);
  return s.width < CUBE + 0.006 && Math.hypot(d[0], d[1]) < 0.02 && Math.abs(d[2]) < 0.02;
}
export const errors = (s) => s.cubes.map((c, i) => hypot2(c, s.targets[i]));
export function allPlaced(s) {
  return errors(s).every((e) => e < SUCCESS_TOL) && s.cubes.every((c) => c[2] < TABLE_Z + 0.01) && s.width > 0.06;
}
export class Sequencer {
  constructor() { this.active = 0; }
  update(s) {
    const err = errors(s), n = err.length;
    this.active = Math.min(this.active, n - 1);
    const a = this.active, released = s.width > 0.06 && s.ee[2] > s.cubes[a][2] + 0.04;
    if (err[a] < SUCCESS_TOL && released) {
      const pending = err.map((e, j) => [e, j]).filter(([e]) => e >= SUCCESS_TOL).map(([, j]) => j);
      if (pending.length) this.active = pending[0];
    }
    return this.active;
  }
}
export function expertAction(s, i, lift = 0.12, gain = 8.0) {
  const ee = s.ee, w = s.width, cube = s.cubes[i], tgt = s.targets[i];
  const toT = [tgt[0] - cube[0], tgt[1] - cube[1]], dT = Math.hypot(...toT);
  const go = (xy, z, grip, gate = 1) => {
    const d = [(xy[0] - ee[0]) * gain * gate, (xy[1] - ee[1]) * gain * gate, (z - ee[2]) * gain];
    const n = Math.hypot(...d);
    if (n > MAX_SPEED) for (let k = 0; k < 3; k++) d[k] *= MAX_SPEED / n;
    return [...d, grip];
  };
  const funnel = (d) => clip(3 * (d - PLACE_TOL), 0, lift);
  const gateFor = (zd) => clip(1 - (zd - ee[2] - 0.02) / 0.03, 0, 1);
  if (isHolding(s, i)) {
    if (dT < PLACE_TOL && cube[2] < TABLE_Z + 0.006) return [0, 0, 0, 1];
    const zd = TABLE_Z + funnel(dT);
    return go([ee[0] + toT[0], ee[1] + toT[1]], zd, -1, gateFor(zd));
  }
  if (dT < PLACE_TOL * 2.5 && cube[2] < TABLE_Z + 0.01) {
    if (w < 0.06) return [0, 0, 0, 1];
    return go([ee[0], ee[1]], cube[2] + 0.10, 1);
  }
  const dE = hypot2(cube, ee);
  if (dE < 0.008 && Math.abs(ee[2] - cube[2]) < 0.008) return [0, 0, 0, -1];
  const zd = cube[2] + funnel(dE);
  return go([cube[0], cube[1]], zd, w < 0.075 || dE > 0.008 ? 1 : 0, gateFor(zd));
}

// ------------------------------------------------------------- runner.py
export class Runner {
  constructor(policy, { k = 8, event = false, seed = 1 } = {}) {
    this.policy = policy; this.k = clip(k, 1, HORIZON); this.event = event; this.rng = rng(seed);
    this.seq = new Sequencer(); this.queue = []; this.plan = []; this.hist = [];
    this.active = 0; this.nInfer = 0; this.inferMs = 0; this.replanned = false;
  }
  notifyCorrection() { if (this.event) this.queue = []; }
  step(s) {
    this.replanned = false;
    const prev = this.active;
    this.active = this.seq.update(s);
    if (this.active !== prev) { this.queue = []; this.hist = []; }
    if (this.policy === 'expert') { this.replanned = true; return expertAction(s, this.active); }
    this.hist.push(makeObs(s, this.active));
    this.hist = this.hist.slice(-OBS_HORIZON);
    if (!this.queue.length) {
      const h = [...Array(OBS_HORIZON - this.hist.length).fill(this.hist[0]), ...this.hist];
      const t0 = performance.now();
      const chunk = this.policy.predict(h, { randn: this.rng.randn });
      this.inferMs += performance.now() - t0; this.nInfer += 1;
      this.plan = chunk; this.queue = chunk.slice(0, this.k).map((a) => Array.from(a)); this.replanned = true;
    }
    return this.queue.shift();
  }
}
