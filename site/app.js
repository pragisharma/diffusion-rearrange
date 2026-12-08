import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';
import { MTLLoader } from 'three/addons/loaders/MTLLoader.js';

THREE.Object3D.DEFAULT_UP.set(0, 0, 1); // the simulator is z-up

const $ = (id) => document.getElementById(id);
const canvas = $('c');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0e1116);
const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 20);
camera.position.set(1.2, -1.05, 0.95);
const controls = new OrbitControls(camera, canvas);
controls.target.set(-0.22, 0, 0.16);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI / 2 - 0.02;
controls.minDistance = 0.4; controls.maxDistance = 3;

scene.add(new THREE.HemisphereLight(0xffffff, 0x30343c, 1.5));
const sun = new THREE.DirectionalLight(0xffffff, 2.2);
sun.position.set(0.6, -0.8, 1.6);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -1, right: 1, top: 1, bottom: -1, near: 0.1, far: 5 });
sun.shadow.bias = -0.0004;
scene.add(sun);

// table + floor
const table = new THREE.Mesh(new THREE.BoxGeometry(1.1, 0.7, 0.4), new THREE.MeshStandardMaterial({ color: 0xd9d4c8, roughness: 0.85 }));
table.position.set(-0.3, 0, -0.2); table.receiveShadow = true; scene.add(table);
const floor = new THREE.Mesh(new THREE.PlaneGeometry(8, 8), new THREE.MeshStandardMaterial({ color: 0x171b22, roughness: 1 }));
floor.position.z = -0.4; floor.receiveShadow = true; scene.add(floor);
const grid = new THREE.GridHelper(8, 40, 0x2a313d, 0x1f252f);
grid.rotation.x = Math.PI / 2; grid.position.z = -0.399; scene.add(grid);

// ---------------------------------------------------------------- scene objects
let init = null, snap = null;
const links = [], cubes = [], targets = [], tethers = [];
let bounds = { x: [-0.18, 0.18], y: [-0.26, 0.26] };

function lineObj(color, maxPts, opts = {}) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(maxPts * 3), 3));
  g.setDrawRange(0, 0);
  const l = new THREE.Line(g, new THREE.LineBasicMaterial({ color, transparent: true, ...opts }));
  l.frustumCulled = false; scene.add(l);
  return l;
}
function setLine(l, pts) {
  const a = l.geometry.attributes.position;
  pts.forEach((p, i) => a.setXYZ(i, p[0], p[1], p[2]));
  a.needsUpdate = true; l.geometry.setDrawRange(0, pts.length);
}
const planLine = lineObj(0xf5a524, 20);
const planDots = new THREE.Points(planLine.geometry, new THREE.PointsMaterial({ color: 0xf5a524, size: 5, sizeAttenuation: false }));
planDots.frustumCulled = false; scene.add(planDots);
const trailLine = lineObj(0x6c7a92, 64, { opacity: 0.8 });

function build(msg) {
  init = msg; bounds = msg.bounds;
  // robot links
  for (let i = 0; i < 13; i++) { const g = new THREE.Group(); scene.add(g); links.push(g); }
  const white = new THREE.MeshStandardMaterial({ color: 0xf2f2f2, roughness: 0.45 });
  const base = new THREE.Mesh(new THREE.CylinderGeometry(0.075, 0.09, 0.14, 32), white);
  base.rotation.x = Math.PI / 2; base.position.z = 0.07; base.castShadow = true; links[0].add(base);
  const flange = new THREE.Mesh(new THREE.CylinderGeometry(0.044, 0.044, 0.09, 24), white);
  flange.rotation.x = Math.PI / 2; flange.position.z = 0.062; flange.castShadow = true; links[7].add(flange);
  for (const v of msg.visuals) {
    new MTLLoader().setPath('./meshes/').load(v.mesh + '.mtl', (mtl) => {
      mtl.preload();
      new OBJLoader().setMaterials(mtl).setPath('./meshes/').load(v.mesh + '.obj', (obj) => {
        obj.position.set(...v.xyz);
        obj.rotation.set(v.rpy[0], v.rpy[1], v.rpy[2], 'ZYX');
        obj.traverse((m) => { if (m.isMesh) { m.castShadow = true; m.receiveShadow = true; } else if (m.isLine || m.isPoints) m.visible = false; });
        links[v.link].add(obj);
      });
    });
  }
  // workspace outline
  const [x0, x1] = bounds.x, [y0, y1] = bounds.y;
  const ws = lineObj(0x9a927f, 5, { opacity: 0.6 });
  setLine(ws, [[x0, y0, 0.001], [x1, y0, 0.001], [x1, y1, 0.001], [x0, y1, 0.001], [x0, y0, 0.001]]);
  // cubes + targets
  msg.colors.forEach((c, i) => {
    const col = new THREE.Color(c[0], c[1], c[2]);
    const cube = new THREE.Mesh(new THREE.BoxGeometry(msg.cube, msg.cube, msg.cube), new THREE.MeshStandardMaterial({ color: col, roughness: 0.5 }));
    cube.castShadow = true; cube.receiveShadow = true; scene.add(cube); cubes.push(cube);
    const t = new THREE.Group();
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.03, 0.039, 48), new THREE.MeshBasicMaterial({ color: col }));
    const pad = new THREE.Mesh(new THREE.PlaneGeometry(msg.cube, msg.cube), new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.28 }));
    ring.position.z = 0.0015; pad.position.z = 0.001;
    t.add(ring, pad); t.userData = { ring, pad }; scene.add(t); targets.push(t);
    tethers.push(lineObj(col.getHex(), 2, { opacity: 0.55 }));
  });
  // controls
  const names = { diffusion: 'Diffusion', mlp: 'MLP BC', expert: 'Scripted expert' };
  $('policy').innerHTML = ['diffusion', 'mlp', 'expert'].filter((p) => msg.policies.includes(p))
    .map((p) => `<button data-p="${p}">${names[p]}</button>`).join('');
  $('policy').querySelectorAll('button').forEach((b) => b.onclick = () => send({ type: 'config', policy: b.dataset.p }));
  $('ncubes').innerHTML = Array.from({ length: msg.max_objects }, (_, i) => `<button data-n="${i + 1}">${i + 1} cube${i ? 's' : ''}</button>`).join('');
  $('ncubes').querySelectorAll('button').forEach((b) => b.onclick = () => send({ type: 'reset', n: +b.dataset.n }));
  $('k').max = msg.horizon;
}

// ---------------------------------------------------------------- simulation worker
// The simulation and both policies run in a background thread (worker.js), entirely in
// this browser. Same messages as the Python server's WebSocket in the original demo.
const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
function send(o) { worker.postMessage(o); }
worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'init') { if (!init) build(m); }
  else if (m.type === 'loading') { $('banner').textContent = m.msg; }
  else snap = m;
};
worker.onerror = (e) => { $('banner').textContent = `error: ${e.message}`; };

$('k').oninput = () => { showK(+$('k').value); };
$('k').onchange = () => send({ type: 'config', k: +$('k').value });
$('event').onchange = () => send({ type: 'config', event: $('event').checked });
$('reset').onclick = () => send({ type: 'reset' });
$('nudge').onclick = () => send({ type: 'nudge' });
$('pause').onclick = () => send({ type: 'pause', paused: !(snap && snap.paused) });
function showK(k) { $('kv').textContent = `${k} step${k > 1 ? 's' : ''} · ${k * 40} ms`; }

// ---------------------------------------------------------------- dragging targets
const ray = new THREE.Raycaster(), ndc = new THREE.Vector2(), plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0), hit = new THREE.Vector3();
let drag = null, lastSent = 0;
const local = {}; // target index -> [x, y] while the server catches up
function tablePoint(ev) {
  const r = canvas.getBoundingClientRect();
  ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(ndc, camera);
  return ray.ray.intersectPlane(plane, hit) ? [hit.x, hit.y] : null;
}
function nearestTarget(p) {
  if (!snap || !p) return -1;
  let best = -1, bd = 0.05;
  snap.targets.forEach((t, i) => { const d = Math.hypot(t[0] - p[0], t[1] - p[1]); if (d < bd) { bd = d; best = i; } });
  return best;
}
const clamp = (v, [lo, hi]) => Math.min(hi, Math.max(lo, v));
canvas.addEventListener('pointerdown', (ev) => {
  const i = nearestTarget(tablePoint(ev));
  if (i < 0) return;
  drag = i; controls.enabled = false; canvas.setPointerCapture(ev.pointerId); canvas.style.cursor = 'grabbing';
}, true);
canvas.addEventListener('pointermove', (ev) => {
  const p = tablePoint(ev);
  if (drag === null) { canvas.style.cursor = nearestTarget(p) >= 0 ? 'grab' : ''; return; }
  if (!p) return;
  local[drag] = [clamp(p[0], bounds.x), clamp(p[1], bounds.y)];
  if (performance.now() - lastSent > 40) { lastSent = performance.now(); send({ type: 'target', i: drag, x: local[drag][0], y: local[drag][1] }); }
});
function endDrag() {
  if (drag === null) return;
  const i = drag; drag = null; controls.enabled = true; canvas.style.cursor = '';
  if (local[i]) { send({ type: 'target', i, x: local[i][0], y: local[i][1], final: true }); setTimeout(() => delete local[i], 250); }
}
canvas.addEventListener('pointerup', endDrag);
canvas.addEventListener('pointercancel', endDrag);

// ---------------------------------------------------------------- dashboard
let lastEvent = 0, lastDash = 0, shownK = null;
function dashboard(s) {
  $('banner').textContent = s.paused ? 'paused' : s.done ? `arrangement complete · ${s.done_time}s` : 'rearranging…';
  $('banner').className = s.done ? 'done' : '';
  $('s-time').textContent = (s.done ? s.done_time : s.time).toFixed(1);
  $('s-err').textContent = (Math.max(...s.err) * 1000).toFixed(1);
  $('s-calls').textContent = s.policy === 'expert' ? '–' : s.n_infer;
  $('s-inf').textContent = s.policy === 'expert' ? '–' : s.infer_ms.toFixed(1);
  $('s-react').textContent = s.corr && s.corr.delay_ms !== null ? s.corr.delay_ms : '–';
  $('s-rec').textContent = s.corr && s.corr.recovery_s !== null ? s.corr.recovery_s.toFixed(2) : '–';
  $('cubes').innerHTML = s.err.map((e, i) => {
    const c = init.colors[i].map((v) => Math.round(v * 255)).join(',');
    const st = s.placed[i] && !(s.active === i && !s.done) ? ['ok', 'placed'] : s.active === i ? ['act', 'moving'] : s.placed[i] ? ['ok', 'placed'] : ['', 'waiting'];
    return `<tr><td><span class="chip" style="background:rgb(${c})"></span>Cube ${i + 1}</td><td>${(e * 1000).toFixed(1)} mm</td><td style="width:74px"><span class="st ${st[0]}">${st[1]}</span></td></tr>`;
  }).join('');
  document.querySelectorAll('#policy button').forEach((b) => b.classList.toggle('on', b.dataset.p === s.policy));
  document.querySelectorAll('#ncubes button').forEach((b) => b.classList.toggle('on', +b.dataset.n === s.err.length));
  if (shownK !== s.k && document.activeElement !== $('k')) { $('k').value = s.k; showK(s.k); shownK = s.k; }
  $('event').checked = s.event;
  $('pause').textContent = s.paused ? 'Resume' : 'Pause';
  const con = $('console');
  for (const ev of s.events) {
    if (ev.id <= lastEvent) continue;
    lastEvent = ev.id;
    const d = document.createElement('div');
    d.className = ev.msg.startsWith('CORRECTION') ? 'hl' : /COMPLETE|placed/.test(ev.msg) ? 'ok' : '';
    d.innerHTML = `<span class="t">${ev.t.toFixed(2).padStart(7)}s</span>  `;
    d.append(ev.msg);
    con.append(d);
    while (con.childElementCount > 200) con.firstChild.remove();
    con.scrollTop = con.scrollHeight;
  }
}

// ---------------------------------------------------------------- render loop
function resize() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.floor(w * renderer.getPixelRatio()) || canvas.height !== Math.floor(h * renderer.getPixelRatio())) {
    renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
  }
}
function frame(now) {
  requestAnimationFrame(frame);
  resize();
  if (init && snap) {
    snap.links.forEach((p, i) => { links[i].position.set(p[0], p[1], p[2]); links[i].quaternion.set(p[3], p[4], p[5], p[6]); });
    const n = snap.cubes.length;
    cubes.forEach((c, i) => {
      c.visible = targets[i].visible = tethers[i].visible = i < n;
      if (i >= n) return;
      const p = snap.cubes[i];
      c.position.set(p[0], p[1], p[2]); c.quaternion.set(p[3], p[4], p[5], p[6]);
      const t = local[i] || snap.targets[i];
      targets[i].position.set(t[0], t[1], 0);
      const pulse = snap.active === i && !snap.done ? 1 + 0.08 * Math.sin(now / 140) : 1;
      targets[i].userData.ring.scale.setScalar(drag === i ? 1.25 : pulse);
      targets[i].userData.pad.material.opacity = snap.placed[i] ? 0.6 : 0.28;
      setLine(tethers[i], [[p[0], p[1], 0.002], [t[0], t[1], 0.002]]);
    });
    const ee = snap.trail.length ? snap.trail[snap.trail.length - 1] : null;
    setLine(planLine, snap.policy !== 'expert' && ee ? [ee, ...snap.plan] : []);
    setLine(trailLine, snap.trail);
    if (now - lastDash > 100) { lastDash = now; dashboard(snap); }
  }
  controls.update();
  renderer.render(scene, camera);
}
requestAnimationFrame(frame);
