// Panda forward kinematics from the URDF (exported to robot.json) and a damped
// least-squares IK that keeps the gripper pointing straight down, like panda-gym.
// Only used to draw the arm: the simulation itself works with the hand position.

const matMul = (A, B) => {
  const C = new Float64Array(16);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {
    let s = 0; for (let k = 0; k < 4; k++) s += A[r * 4 + k] * B[k * 4 + c];
    C[r * 4 + c] = s;
  }
  return C;
};
function fromRpyXyz(rpy, xyz) {
  const [r, p, y] = rpy, cr = Math.cos(r), sr = Math.sin(r), cp = Math.cos(p), sp = Math.sin(p), cy = Math.cos(y), sy = Math.sin(y);
  return Float64Array.from([
    cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, xyz[0],
    sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, xyz[1],
    -sp, cp * sr, cp * cr, xyz[2],
    0, 0, 0, 1]);
}
function axisAngle(ax, q) {
  const [x, y, z] = ax, c = Math.cos(q), s = Math.sin(q), t = 1 - c;
  return Float64Array.from([
    t * x * x + c, t * x * y - s * z, t * x * z + s * y, 0,
    t * x * y + s * z, t * y * y + c, t * y * z - s * x, 0,
    t * x * z - s * y, t * y * z + s * x, t * z * z + c, 0,
    0, 0, 0, 1]);
}
const translate = (ax, d) => Float64Array.from([1, 0, 0, ax[0] * d, 0, 1, 0, ax[1] * d, 0, 0, 1, ax[2] * d, 0, 0, 0, 1]);
function toQuat(M) { // rotation part -> [x, y, z, w]
  const m00 = M[0], m01 = M[1], m02 = M[2], m10 = M[4], m11 = M[5], m12 = M[6], m20 = M[8], m21 = M[9], m22 = M[10];
  const tr = m00 + m11 + m22;
  if (tr > 0) { const s = Math.sqrt(tr + 1) * 2; return [(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s]; }
  if (m00 > m11 && m00 > m22) { const s = Math.sqrt(1 + m00 - m11 - m22) * 2; return [0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s]; }
  if (m11 > m22) { const s = Math.sqrt(1 + m11 - m00 - m22) * 2; return [(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s]; }
  const s = Math.sqrt(1 + m22 - m00 - m11) * 2; return [(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s];
}

export class Panda {
  constructor(robot) {
    this.r = robot;
    this.origins = robot.joints.map((j) => fromRpyXyz(j.rpy, j.xyz));
    this.arm = robot.joints.map((j, i) => i).filter((i) => robot.joints[i].type === 'revolute').slice(0, 7);
    this.fingers = robot.joints.map((j, i) => i).filter((i) => robot.joints[i].type === 'prismatic');
    this.q = Float64Array.from(robot.neutral);
    this.finger = 0.04;
  }
  // world transforms of every link (index 0 = base)
  frames(q = this.q, finger = this.finger) {
    const base = Float64Array.from([1, 0, 0, this.r.base[0], 0, 1, 0, this.r.base[1], 0, 0, 1, this.r.base[2], 0, 0, 0, 1]);
    const T = [base];
    this.r.joints.forEach((j, i) => {
      let M = matMul(T[j.parent], this.origins[i]);
      const ai = this.arm.indexOf(i);
      if (ai >= 0) M = matMul(M, axisAngle(j.axis, q[ai]));
      else if (j.type === 'prismatic') M = matMul(M, translate(j.axis, finger));
      T.push(M);
    });
    return T;
  }
  poses() { return this.frames().map((M) => [M[3], M[7], M[11], ...toQuat(M)]); }
  ee(q = this.q) { return this.frames(q)[this.r.ee_link]; }

  // Move the arm so the grasp point is at p with the gripper pointing down (fingers open along world y).
  solve(p, iters = 12) {
    const n = 7, lam = 0.02, q = this.q;
    const err = (M) => { // 6-vector: position error, orientation error vs R* = diag(1, -1, -1)
      const e = [p[0] - M[3], p[1] - M[7], p[2] - M[11]];
      const cols = [[M[0], M[4], M[8]], [M[1], M[5], M[9]], [M[2], M[6], M[10]]], tgt = [[1, 0, 0], [0, -1, 0], [0, 0, -1]];
      const o = [0, 0, 0];
      for (let k = 0; k < 3; k++) { const a = cols[k], b = tgt[k]; o[0] += a[1] * b[2] - a[2] * b[1]; o[1] += a[2] * b[0] - a[0] * b[2]; o[2] += a[0] * b[1] - a[1] * b[0]; }
      return [...e, 0.5 * o[0] * 0.3, 0.5 * o[1] * 0.3, 0.5 * o[2] * 0.3];
    };
    for (let it = 0; it < iters; it++) {
      const e0 = err(this.ee(q));
      if (Math.hypot(...e0) < 1e-5) break;
      const J = [];
      for (let j = 0; j < n; j++) {
        const dq = Float64Array.from(q); dq[j] += 1e-5;
        const e1 = err(this.ee(dq));
        J.push(e0.map((v, k) => (v - e1[k]) / 1e-5)); // d(pose)/dq = -d(err)/dq
      }
      // dq = J^T (J J^T + lam^2 I)^-1 e  (6x6 solve)
      const A = Array.from({ length: 6 }, (_, r) => Array.from({ length: 6 }, (_, c) => {
        let s = r === c ? lam * lam : 0; for (let j = 0; j < n; j++) s += J[j][r] * J[j][c]; return s;
      }));
      const y = solve6(A, e0);
      for (let j = 0; j < n; j++) {
        let d = 0; for (let k = 0; k < 6; k++) d += J[j][k] * y[k];
        d += 0.002 * (this.r.neutral[j] - q[j]); // gentle pull toward the rest pose
        const jt = this.r.joints[this.arm[j]];
        q[j] = Math.min(jt.upper, Math.max(jt.lower, q[j] + d));
      }
    }
  }
}
function solve6(A, b) {
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  return M.map((r, i) => r[n] / r[i]);
}
