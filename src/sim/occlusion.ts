import {
  EARTH_OCCLUSION_RADIUS_M,
  EARTH_RADIUS_M,
} from './constants.ts';
import type { Vec3 } from './interfaces.ts';
import { clamp, distanceVec3, lengthVec3 } from './math.ts';

/**
 * Exact ray-sphere Earth-occlusion geometry in ECI meters.
 * Default limb margin: R_occ = R_E + 20,000 m (6,391,000 m).
 */

/**
 * Compute minimum distance [m] from the origin (Earth center) to line segment [a, b].
 */
export function minimumSegmentRadiusM(a: Vec3, b: Vec3): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const dz = b.z - a.z;
  const lenSq = dx * dx + dy * dy + dz * dz;
  if (lenSq < 1e-12) {
    return lengthVec3(a);
  }
  const t = clamp(-(a.x * dx + a.y * dy + a.z * dz) / lenSq, 0, 1);
  const cx = a.x + t * dx;
  const cy = a.y + t * dy;
  const cz = a.z + t * dz;
  return Math.sqrt(cx * cx + cy * cy + cz * cz);
}

/**
 * Exact ray-segment vs. sphere intersection test against Earth + limb margin.
 * Returns true if the line segment [a, b] intersects or enters the sphere of radius `sphereRadiusM`.
 */
export function isSegmentOccludedBySphere(
  a: Vec3,
  b: Vec3,
  sphereRadiusM: number = EARTH_OCCLUSION_RADIUS_M,
): boolean {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const dz = b.z - a.z;
  const lenSq = dx * dx + dy * dy + dz * dz;
  if (lenSq < 1e-12) {
    const rSq = a.x * a.x + a.y * a.y + a.z * a.z;
    return rSq < sphereRadiusM * sphereRadiusM;
  }
  const t = clamp(-(a.x * dx + a.y * dy + a.z * dz) / lenSq, 0, 1);
  const cx = a.x + t * dx;
  const cy = a.y + t * dy;
  const cz = a.z + t * dz;
  const minDistSq = cx * cx + cy * cy + cz * cz;
  return minDistSq < sphereRadiusM * sphereRadiusM;
}

/**
 * Check unobstructed Optical Inter-Satellite Link (OISL) line-of-sight between two satellites.
 * Requires distance <= maxRangeM and clear sightline above R_E + 20 km limb sphere.
 */
export function hasOislLineOfSight(
  satAPos: Vec3,
  satBPos: Vec3,
  maxRangeM: number,
  limbRadiusM: number = EARTH_OCCLUSION_RADIUS_M,
): boolean {
  const dist = distanceVec3(satAPos, satBPos);
  if (dist > maxRangeM || dist < 1) return false;
  return !isSegmentOccludedBySphere(satAPos, satBPos, limbRadiusM);
}

/**
 * Check unobstructed IR sensor line-of-sight from an orbital satellite to a target.
 * - For targets above the 20 km limb sphere: exact ray-sphere check against R_E + 20 km.
 * - For targets boosting within the lower 20 km atmosphere (R_E <= |target| < R_E + 20 km):
 *   requires the sightline to rise monotonically above the target's local horizon
 *   (elevation >= 3 deg so limb grazing is rejected while overhead boost detection succeeds).
 */
export function hasSensorLineOfSight(
  satPos: Vec3,
  targetPos: Vec3,
  maxRangeM: number,
  limbRadiusM: number = EARTH_OCCLUSION_RADIUS_M,
): boolean {
  const dist = distanceVec3(satPos, targetPos);
  if (dist > maxRangeM || dist < 1) return false;

  const targetR = lengthVec3(targetPos);
  if (targetR < EARTH_RADIUS_M - 10) return false;

  if (targetR >= limbRadiusM) {
    return !isSegmentOccludedBySphere(satPos, targetPos, limbRadiusM);
  }

  // Lower-atmosphere boost target (0 <= alt < 20 km):
  // Sightline from target -> sat must rise cleanly above local horizon (min elevation ~3 deg)
  const dx = satPos.x - targetPos.x;
  const dy = satPos.y - targetPos.y;
  const dz = satPos.z - targetPos.z;
  const sinElev = (dx * targetPos.x + dy * targetPos.y + dz * targetPos.z) / (dist * targetR);
  // sin(3 deg) ≈ 0.05234
  if (sinElev < 0.05234) return false;

  return !isSegmentOccludedBySphere(satPos, targetPos, EARTH_RADIUS_M - 100);
}
