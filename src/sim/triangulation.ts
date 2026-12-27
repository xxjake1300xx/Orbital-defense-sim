import { EARTH_RADIUS_M } from './constants.ts';
import type { BearingMeasurement, Vec3 } from './interfaces.ts';
import { clamp, dotVec3, lengthVec3, solve3x3 } from './math.ts';

export interface TriangulationResult {
  readonly positionEci: Vec3;
  readonly residualRmsM: number;
  readonly maxBaselineRad: number;
  readonly meanRangeM: number;
  readonly observerIds: string[];
}

/**
 * Multi-observer 3D least-squares line-of-sight intersection (stereo triangulation).
 * Strictly requires >= 2 simultaneous distinct satellite observers.
 *
 * Minimizes sum_i || (I - u_i u_i^T) (x - p_i) ||^2
 *   => (sum_i (I - u_i u_i^T)) x = sum_i (I - u_i u_i^T) p_i
 */
export function triangulateBearings(
  measurements: readonly BearingMeasurement[],
  minBaselineRad = 0.035, // ~2.0 degrees minimum stereo parallax
): TriangulationResult | null {
  if (measurements.length < 2) return null;

  // Deduplicate by satelliteId (must have >= 2 distinct observers)
  const unique: BearingMeasurement[] = [];
  const seenSat = new Set<string>();
  for (let i = 0; i < measurements.length; i++) {
    const m = measurements[i];
    if (!seenSat.has(m.satelliteId)) {
      seenSat.add(m.satelliteId);
      unique.push(m);
    }
  }
  if (unique.length < 2) return null;

  // Check geometric parallax angle between observer bearing rays
  let maxBaselineRad = 0;
  for (let i = 0; i < unique.length; i++) {
    for (let j = i + 1; j < unique.length; j++) {
      const cosAng = clamp(Math.abs(dotVec3(unique[i].bearingEci, unique[j].bearingEci)), 0, 1);
      const ang = Math.acos(cosAng);
      if (ang > maxBaselineRad) maxBaselineRad = ang;
    }
  }
  if (maxBaselineRad < minBaselineRad) return null;

  // Assemble normal equations A * x = b
  const A = new Float64Array(9);
  let bx = 0;
  let by = 0;
  let bz = 0;

  for (let i = 0; i < unique.length; i++) {
    const p = unique[i].satellitePosEci;
    const u = unique[i].bearingEci;

    // Weight by 1 / sigma^2 (all bearings weighted cleanly if heterogeneous)
    const w = 1 / Math.max(unique[i].sigmaRad * unique[i].sigmaRad, 1e-12);

    const m00 = (1 - u.x * u.x) * w;
    const m01 = -u.x * u.y * w;
    const m02 = -u.x * u.z * w;
    const m11 = (1 - u.y * u.y) * w;
    const m12 = -u.y * u.z * w;
    const m22 = (1 - u.z * u.z) * w;

    A[0] += m00;
    A[1] += m01;
    A[2] += m02;
    A[3] += m01;
    A[4] += m11;
    A[5] += m12;
    A[6] += m02;
    A[7] += m12;
    A[8] += m22;

    bx += m00 * p.x + m01 * p.y + m02 * p.z;
    by += m01 * p.x + m11 * p.y + m12 * p.z;
    bz += m02 * p.x + m12 * p.y + m22 * p.z;
  }

  const x = solve3x3(A, [bx, by, bz]);
  if (!x) return null;

  // Physical validity & positive range in front of every observer
  const rMag = lengthVec3(x);
  if (rMag < EARTH_RADIUS_M - 350_000 || rMag > EARTH_RADIUS_M * 5) {
    return null;
  }

  let sumSqMiss = 0;
  let sumRange = 0;
  for (let i = 0; i < unique.length; i++) {
    const p = unique[i].satellitePosEci;
    const u = unique[i].bearingEci;
    const dx = x.x - p.x;
    const dy = x.y - p.y;
    const dz = x.z - p.z;
    const along = dx * u.x + dy * u.y + dz * u.z;
    // Target must be in front of satellite sensor
    if (along <= 1_000) return null;
    sumRange += along;

    const px = dx - along * u.x;
    const py = dy - along * u.y;
    const pz = dz - along * u.z;
    sumSqMiss += px * px + py * py + pz * pz;
  }

  const residualRmsM = Math.sqrt(sumSqMiss / unique.length);
  const meanRangeM = sumRange / unique.length;

  return {
    positionEci: x,
    residualRmsM,
    maxBaselineRad,
    meanRangeM,
    observerIds: unique.map((m) => m.satelliteId),
  };
}
