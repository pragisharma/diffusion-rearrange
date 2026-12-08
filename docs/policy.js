// Inference for the trained policies in plain JavaScript (no libraries).
// Mirrors rearrange/models.py exactly; checked against PyTorch by site/test.mjs.
export const HORIZON = 16, OBS_HORIZON = 2, OBS_DIM = 13, ACT_DIM = 4;

class Weights {
  constructor(meta, buf) { this.meta = meta; this.f = new Float32Array(buf); }
  get(name) {
    const [off, shape] = this.meta.tensors[name];
    const n = shape.reduce((a, b) => a * b, 1);
    return this.f.subarray(off, off + n);
  }
  has(name) { return name in this.meta.tensors; }
}

export async function loadPolicy(base, name) {
  const [meta, buf] = await Promise.all([
    fetch(`${base}/${name}.json`).then((r) => r.json()),
    fetch(`${base}/${name}.bin`).then((r) => r.arrayBuffer()),
  ]);
  const w = new Weights(meta, buf);
  return meta.kind === 'mlp' ? new MLP(w) : new Diffusion(w);
}

export function policyFromBuffers(meta, buf) {
  const w = new Weights(meta, buf);
  return meta.kind === 'mlp' ? new MLP(w) : new Diffusion(w);
}

// ------------------------------------------------------------------ basic ops
function linear(x, W, b, nIn, nOut) { // W: (nOut, nIn)
  const y = new Float32Array(nOut);
  for (let o = 0; o < nOut; o++) {
    let s = b[o]; const r = o * nIn;
    for (let i = 0; i < nIn; i++) s += W[r + i] * x[i];
    y[o] = s;
  }
  return y;
}
const mish = (v) => v * Math.tanh(v > 20 ? v : Math.log1p(Math.exp(v)));
function mishArr(x) { const y = new Float32Array(x.length); for (let i = 0; i < x.length; i++) y[i] = mish(x[i]); return y; }

// x: (C, L) row-major. W: (cout, cin, k)
function conv1d(x, cin, L, W, b, cout, k, stride, pad) {
  const Lo = Math.floor((L + 2 * pad - k) / stride) + 1;
  const y = new Float32Array(cout * Lo);
  for (let o = 0; o < cout; o++) {
    for (let j = 0; j < Lo; j++) {
      let s = b[o];
      for (let c = 0; c < cin; c++) {
        const wr = (o * cin + c) * k, xr = c * L;
        for (let kk = 0; kk < k; kk++) {
          const p = j * stride - pad + kk;
          if (p >= 0 && p < L) s += W[wr + kk] * x[xr + p];
        }
      }
      y[o * Lo + j] = s;
    }
  }
  return [y, Lo];
}
// ConvTranspose1d(C, C, 4, stride 2, pad 1). W: (cin, cout, k)
function convT1d(x, cin, L, W, b, cout, k, stride, pad) {
  const Lo = (L - 1) * stride - 2 * pad + k;
  const y = new Float32Array(cout * Lo);
  for (let o = 0; o < cout; o++) for (let j = 0; j < Lo; j++) y[o * Lo + j] = b[o];
  for (let c = 0; c < cin; c++) for (let i = 0; i < L; i++) {
    const v = x[c * L + i];
    for (let o = 0; o < cout; o++) {
      const wr = (c * cout + o) * k;
      for (let kk = 0; kk < k; kk++) {
        const j = i * stride - pad + kk;
        if (j >= 0 && j < Lo) y[o * Lo + j] += v * W[wr + kk];
      }
    }
  }
  return [y, Lo];
}
function groupNormMish(x, C, L, g, b, groups = 8) {
  const per = C / groups, y = new Float32Array(C * L);
  for (let gi = 0; gi < groups; gi++) {
    const s0 = gi * per * L, n = per * L;
    let m = 0; for (let i = 0; i < n; i++) m += x[s0 + i]; m /= n;
    let v = 0; for (let i = 0; i < n; i++) { const d = x[s0 + i] - m; v += d * d; } v /= n;
    const inv = 1 / Math.sqrt(v + 1e-5);
    for (let c = gi * per; c < (gi + 1) * per; c++) for (let j = 0; j < L; j++) {
      const idx = c * L + j; y[idx] = mish((x[idx] - m) * inv * g[c] + b[c]);
    }
  }
  return y;
}

// --------------------------------------------------------------- normaliser
function normObs(w, hist) { // hist: array of OBS_HORIZON Float32Array(13) -> Float32Array(26)
  const m = w.get('norm.obs_mean'), s = w.get('norm.obs_std'), out = new Float32Array(OBS_HORIZON * OBS_DIM);
  hist.forEach((o, h) => { for (let i = 0; i < OBS_DIM; i++) out[h * OBS_DIM + i] = (o[i] - m[i]) / s[i]; });
  return out;
}
function unact(w, x) { // (H*A) normalised -> array of H Float32Array(4), clamped
  const sc = w.get('norm.act_scale'), out = [];
  for (let h = 0; h < HORIZON; h++) {
    const a = new Float32Array(ACT_DIM);
    for (let i = 0; i < ACT_DIM; i++) a[i] = Math.max(-1, Math.min(1, x[h * ACT_DIM + i] * sc[i]));
    out.push(a);
  }
  return out;
}

// ---------------------------------------------------------------------- MLP
class MLP {
  constructor(w) { this.w = w; this.kind = 'mlp'; this.depth = w.meta.depth; }
  predict(hist) {
    let x = normObs(this.w, hist);
    for (let l = 0; l < this.depth; l++) {
      const W = this.w.get(`net.${2 * l}.weight`), b = this.w.get(`net.${2 * l}.bias`);
      const nOut = b.length, nIn = W.length / nOut;
      x = linear(x, W, b, nIn, nOut);
      if (l < this.depth - 1) for (let i = 0; i < x.length; i++) x[i] = x[i] > 0 ? x[i] : 0;
    }
    return unact(this.w, x);
  }
}

// ---------------------------------------------------------------- diffusion
class Diffusion {
  constructor(w) {
    this.w = w; this.kind = 'diffusion';
    this.alphaBar = w.get('alpha_bar'); this.T = this.alphaBar.length;
  }
  convBlock(p, x, cin, L) { // Conv1d(k=5) -> GroupNorm(8) -> Mish
    const W = this.w.get(`${p}.block.0.weight`), b = this.w.get(`${p}.block.0.bias`), cout = b.length;
    const [y] = conv1d(x, cin, L, W, b, cout, 5, 1, 2);
    return [groupNormMish(y, cout, L, this.w.get(`${p}.block.1.weight`), this.w.get(`${p}.block.1.bias`)), cout];
  }
  res(p, x, cin, L, cm) { // FiLMResBlock; cm = mish(cond)
    let [h, cout] = this.convBlock(`${p}.b1`, x, cin, L);
    const fb = this.w.get(`${p}.film.1.bias`);
    const f = linear(cm, this.w.get(`${p}.film.1.weight`), fb, cm.length, fb.length);
    for (let c = 0; c < cout; c++) for (let j = 0; j < L; j++) h[c * L + j] = h[c * L + j] * (1 + f[c]) + f[cout + c];
    [h] = this.convBlock(`${p}.b2`, h, cout, L);
    if (this.w.has(`${p}.skip.weight`)) {
      const [s] = conv1d(x, cin, L, this.w.get(`${p}.skip.weight`), this.w.get(`${p}.skip.bias`), cout, 1, 1, 0);
      for (let i = 0; i < h.length; i++) h[i] += s[i];
    } else for (let i = 0; i < h.length; i++) h[i] += x[i];
    return [h, cout];
  }
  // eps prediction. xa: Float32Array(H*A) laid out (h, a); returns the same layout.
  net(xa, t, cond) {
    const w = this.w;
    // time embedding: sinusoid(64) -> Linear -> Mish -> Linear
    const half = 32, te = new Float32Array(64);
    for (let i = 0; i < half; i++) { const f = Math.exp(-Math.log(10000) * i / (half - 1)); te[i] = Math.sin(t * f); te[half + i] = Math.cos(t * f); }
    let e = linear(te, w.get('net.t_emb.1.weight'), w.get('net.t_emb.1.bias'), 64, 256);
    e = mishArr(e);
    e = linear(e, w.get('net.t_emb.3.weight'), w.get('net.t_emb.3.bias'), 256, 64);
    const c = new Float32Array(64 + cond.length); c.set(e); c.set(cond, 64);
    const cm = mishArr(c);
    // (H, A) -> (A, H)
    let L = HORIZON, C = ACT_DIM, x = new Float32Array(C * L);
    for (let h = 0; h < L; h++) for (let a = 0; a < C; a++) x[a * L + h] = xa[h * C + a];
    const skips = [];
    for (let i = 0; i < 3; i++) {
      [x, C] = this.res(`net.down.${i}.0`, x, C, L, cm);
      [x, C] = this.res(`net.down.${i}.1`, x, C, L, cm);
      skips.push([x, C, L]);
      if (i < 2) [x, L] = conv1d(x, C, L, w.get(`net.down.${i}.2.weight`), w.get(`net.down.${i}.2.bias`), C, 3, 2, 1);
    }
    for (let i = 0; i < 2; i++) [x, C] = this.res(`net.mid.${i}`, x, C, L, cm);
    for (let i = 0; i < 2; i++) {
      const [sx, sC] = skips.pop();
      const cat = new Float32Array((C + sC) * L); cat.set(x); cat.set(sx, C * L);
      [x, C] = this.res(`net.up.${i}.0`, cat, C + sC, L, cm);
      [x, C] = this.res(`net.up.${i}.1`, x, C, L, cm);
      [x, L] = convT1d(x, C, L, w.get(`net.up.${i}.2.weight`), w.get(`net.up.${i}.2.bias`), C, 4, 2, 1);
    }
    [x, C] = this.convBlock('net.out.0', x, C, L);
    const ob = w.get('net.out.1.bias');
    [x] = conv1d(x, C, L, w.get('net.out.1.weight'), ob, ob.length, 1, 1, 0);
    const out = new Float32Array(HORIZON * ACT_DIM);
    for (let h = 0; h < HORIZON; h++) for (let a = 0; a < ACT_DIM; a++) out[h * ACT_DIM + a] = x[a * HORIZON + h];
    return out;
  }
  // Deterministic DDIM (eta = 0), as DiffusionPolicy.predict. noise: Float32Array(H*A) or a randn() function.
  predict(hist, { steps = 10, noise = null, randn = Math.random } = {}) {
    const cond = normObs(this.w, hist), n = HORIZON * ACT_DIM;
    let x = noise ? Float32Array.from(noise) : Float32Array.from({ length: n }, () => randn());
    const ts = Array.from({ length: steps }, (_, i) => Math.round((this.T - 1) * (1 - i / (steps - 1))));
    for (let i = 0; i < ts.length; i++) {
      const ab = this.alphaBar[ts[i]];
      const eps = this.net(x, ts[i], cond);
      const x0 = new Float32Array(n);
      for (let j = 0; j < n; j++) x0[j] = Math.max(-1.2, Math.min(1.2, (x[j] - Math.sqrt(1 - ab) * eps[j]) / Math.sqrt(ab)));
      if (i === ts.length - 1) { x = x0; break; }
      const abp = this.alphaBar[ts[i + 1]];
      for (let j = 0; j < n; j++) x[j] = Math.sqrt(abp) * x0[j] + Math.sqrt(1 - abp) * eps[j];
    }
    return unact(this.w, x);
  }
}
