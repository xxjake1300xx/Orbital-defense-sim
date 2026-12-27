import type { MutableVec3, Vec3 } from './interfaces.ts';

/**
 * Pure TypeScript 3D vector, matrix, and seeded PRNG utilities for src/sim/.
 * Zero Three.js or DOM dependencies.
 */

export function vec3(x = 0, y = 0, z = 0): MutableVec3 {
  return { x, y, z };
}

export function cloneVec3(v: Vec3): MutableVec3 {
  return { x: v.x, y: v.y, z: v.z };
}

export function setVec3(out: MutableVec3, x: number, y: number, z: number): MutableVec3 {
  out.x = x;
  out.y = y;
  out.z = z;
  return out;
}

export function copyVec3(out: MutableVec3, v: Vec3): MutableVec3 {
  out.x = v.x;
  out.y = v.y;
  out.z = v.z;
  return out;
}

export function addVec3(a: Vec3, b: Vec3, out: MutableVec3 = vec3()): MutableVec3 {
  out.x = a.x + b.x;
  out.y = a.y + b.y;
  out.z = a.z + b.z;
  return out;
}

export function subVec3(a: Vec3, b: Vec3, out: MutableVec3 = vec3()): MutableVec3 {
  out.x = a.x - b.x;
  out.y = a.y - b.y;
  out.z = a.z - b.z;
  return out;
}

export function scaleVec3(v: Vec3, s: number, out: MutableVec3 = vec3()): MutableVec3 {
  out.x = v.x * s;
  out.y = v.y * s;
  out.z = v.z * s;
  return out;
}

export function addScaledVec3(
  a: Vec3,
  b: Vec3,
  scale: number,
  out: MutableVec3 = vec3(),
): MutableVec3 {
  out.x = a.x + b.x * scale;
  out.y = a.y + b.y * scale;
  out.z = a.z + b.z * scale;
  return out;
}

export function dotVec3(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

export function crossVec3(a: Vec3, b: Vec3, out: MutableVec3 = vec3()): MutableVec3 {
  const ax = a.x;
  const ay = a.y;
  const az = a.z;
  const bx = b.x;
  const by = b.y;
  const bz = b.z;
  out.x = ay * bz - az * by;
  out.y = az * bx - ax * bz;
  out.z = ax * by - ay * bx;
  return out;
}

export function lengthSqVec3(v: Vec3): number {
  return v.x * v.x + v.y * v.y + v.z * v.z;
}

export function lengthVec3(v: Vec3): number {
  return Math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

export function distanceVec3(a: Vec3, b: Vec3): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = a.z - b.z;
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

export function normalizeVec3(v: Vec3, out: MutableVec3 = vec3()): MutableVec3 {
  const len = Math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
  if (len < 1e-15) {
    out.x = 0;
    out.y = 0;
    out.z = 0;
    return out;
  }
  const inv = 1 / len;
  out.x = v.x * inv;
  out.y = v.y * inv;
  out.z = v.z * inv;
  return out;
}

export function clamp(val: number, min: number, max: number): number {
  return val < min ? min : val > max ? max : val;
}

/**
 * Deterministic PRNG (Mulberry32) with Box-Muller standard normal generator.
 */
export class Rng {
  private state: number;
  private spareGaussian: number | null = null;

  constructor(seed?: number) {
    const initial = seed !== undefined ? seed : Math.floor(Math.random() * 0xffffffff);
    this.state = initial >>> 0;
  }

  /** Uniform random in [0, 1). */
  next(): number {
    this.state = (this.state + 0x6d2b79f5) | 0;
    let t = Math.imul(this.state ^ (this.state >>> 15), 1 | this.state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /** Uniform random in [min, max). */
  range(min: number, max: number): number {
    return min + this.next() * (max - min);
  }

  /** Standard Gaussian N(0, 1) via Box-Muller transform. */
  gaussian(): number {
    if (this.spareGaussian !== null) {
      const val = this.spareGaussian;
      this.spareGaussian = null;
      return val;
    }
    let u1 = 0;
    while (u1 <= 1e-12) {
      u1 = this.next();
    }
    const u2 = this.next();
    const r = Math.sqrt(-2 * Math.log(u1));
    const theta = 2 * Math.PI * u2;
    this.spareGaussian = r * Math.sin(theta);
    return r * Math.cos(theta);
  }
}

/**
 * Solve a 3x3 linear system A * x = b using Gaussian elimination with partial pivoting.
 * Matrix A is a 9-element row-major array. Returns null if singular / ill-conditioned.
 */
export function solve3x3(A: Float64Array | number[], b: [number, number, number]): MutableVec3 | null {
  const m = [
    [A[0], A[1], A[2], b[0]],
    [A[3], A[4], A[5], b[1]],
    [A[6], A[7], A[8], b[2]],
  ];

  for (let col = 0; col < 3; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(m[col][col]);
    for (let row = col + 1; row < 3; row++) {
      const absVal = Math.abs(m[row][col]);
      if (absVal > maxAbs) {
        maxAbs = absVal;
        pivotRow = row;
      }
    }
    if (maxAbs < 1e-10) {
      return null;
    }
    if (pivotRow !== col) {
      const tmp = m[col];
      m[col] = m[pivotRow];
      m[pivotRow] = tmp;
    }
    const pivot = m[col][col];
    for (let row = col + 1; row < 3; row++) {
      const factor = m[row][col] / pivot;
      for (let k = col; k < 4; k++) {
        m[row][k] -= factor * m[col][k];
      }
    }
  }

  const x2 = m[2][3] / m[2][2];
  const x1 = (m[1][3] - m[1][2] * x2) / m[1][1];
  const x0 = (m[0][3] - m[0][1] * x1 - m[0][2] * x2) / m[0][0];

  if (!Number.isFinite(x0) || !Number.isFinite(x1) || !Number.isFinite(x2)) {
    return null;
  }
  return { x: x0, y: x1, z: x2 };
}

/**
 * Compute maximum eigenvalue of a 3x3 symmetric matrix via symmetric Jacobi iterations.
 * Used to extract exact 1-sigma principal semi-axis from EKF 3x3 position covariance.
 */
export function maxEigenvalueSym3x3(
  a00: number,
  a01: number,
  a02: number,
  a11: number,
  a12: number,
  a22: number,
): number {
  const m = [
    [a00, a01, a02],
    [a01, a11, a12],
    [a02, a12, a22],
  ];

  for (let iter = 0; iter < 12; iter++) {
    // Find largest off-diagonal element
    let p = 0;
    let q = 1;
    let maxOff = Math.abs(m[0][1]);
    if (Math.abs(m[0][2]) > maxOff) {
      p = 0;
      q = 2;
      maxOff = Math.abs(m[0][2]);
    }
    if (Math.abs(m[1][2]) > maxOff) {
      p = 1;
      q = 2;
      maxOff = Math.abs(m[1][2]);
    }
    if (maxOff < 1e-12) break;

    const app = m[p][p];
    const aqq = m[q][q];
    const apq = m[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    m[p][p] = app - t * apq;
    m[q][q] = aqq + t * apq;
    m[p][q] = 0;
    m[q][p] = 0;

    const r = 3 - p - q;
    const arp = m[r][p];
    const arq = m[r][q];
    m[r][p] = m[p][r] = c * arp - s * arq;
    m[r][q] = m[q][r] = s * arp + c * arq;
  }

  return Math.max(m[0][0], m[1][1], m[2][2]);
}

/**
 * Compute all eigenvalues of an n x n symmetric matrix via cyclic Jacobi algorithm.
 * Useful for SPD covariance checks in tests and diagnostics.
 */
export function symmetricEigenvalues(matrix: Float64Array, n: number): number[] {
  const a = new Float64Array(matrix);
  for (let sweep = 0; sweep < 20; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = a[p * n + q];
        const absApq = Math.abs(apq);
        if (absApq > maxOff) maxOff = absApq;
        if (absApq < 1e-14) continue;

        const app = a[p * n + p];
        const aqq = a[q * n + q];
        const tau = (aqq - app) / (2 * apq);
        const t =
          tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        a[p * n + p] = app - t * apq;
        a[q * n + q] = aqq + t * apq;
        a[p * n + q] = 0;
        a[q * n + p] = 0;

        for (let r = 0; r < n; r++) {
          if (r === p || r === q) continue;
          const arp = a[r * n + p];
          const arq = a[r * n + q];
          const nrp = c * arp - s * arq;
          const nrq = s * arp + c * arq;
          a[r * n + p] = nrp;
          a[p * n + r] = nrp;
          a[r * n + q] = nrq;
          a[q * n + r] = nrq;
        }
      }
    }
    if (maxOff < 1e-12) break;
  }

  const evals: number[] = [];
  for (let i = 0; i < n; i++) {
    evals.push(a[i * n + i]);
  }
  return evals;
}
