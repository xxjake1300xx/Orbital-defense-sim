import { describe, expect, it } from 'vitest';
import { EARTH_OCCLUSION_RADIUS_M, EARTH_RADIUS_M } from '../src/sim/constants.ts';
import {
  hasOislLineOfSight,
  hasSensorLineOfSight,
  isSegmentOccludedBySphere,
  minimumSegmentRadiusM,
} from '../src/sim/occlusion.ts';

describe('Ray-sphere Earth-occlusion line-of-sight checks (R_E + 20 km limb margin)', () => {
  const rSat = EARTH_RADIUS_M + 3_000_000; // 9,371 km

  it('allows clear unobstructed sightlines above Earth limb', () => {
    // Two satellites at +Z = rSat, separated along X by 4,000 km -> midpoint radius ~9,150 km
    const a = { x: -2_000_000, y: 0, z: rSat };
    const b = { x: 2_000_000, y: 0, z: rSat };
    expect(isSegmentOccludedBySphere(a, b)).toBe(false);
    expect(minimumSegmentRadiusM(a, b)).toBeCloseTo(rSat, 3);
    expect(hasOislLineOfSight(a, b, 12_000_000)).toBe(true);
  });

  it('blocks Earth-occluded sightlines through the planet', () => {
    // Antipodal satellites across Earth center
    const a = { x: rSat, y: 0, z: 0 };
    const b = { x: -rSat, y: 0, z: 0 };
    expect(isSegmentOccludedBySphere(a, b)).toBe(true);
    expect(minimumSegmentRadiusM(a, b)).toBeCloseTo(0, 6);
    expect(hasOislLineOfSight(a, b, 30_000_000)).toBe(false);
  });

  it('handles exact grazing limb boundary at R_E + 20 km (6,391 km)', () => {
    // Horizontal chord parallel to X-axis at z = h_limb
    const zBelowLimb = EARTH_OCCLUSION_RADIUS_M - 100; // R_E + 19.9 km -> occluded!
    const zAboveLimb = EARTH_OCCLUSION_RADIUS_M + 100; // R_E + 20.1 km -> clear!

    const aBlocked = { x: -5_000_000, y: 0, z: zBelowLimb };
    const bBlocked = { x: 5_000_000, y: 0, z: zBelowLimb };
    expect(isSegmentOccludedBySphere(aBlocked, bBlocked)).toBe(true);

    const aClear = { x: -5_000_000, y: 0, z: zAboveLimb };
    const bClear = { x: 5_000_000, y: 0, z: zAboveLimb };
    expect(isSegmentOccludedBySphere(aClear, bClear)).toBe(false);
  });

  it('does not falsely flag segments whose infinite line extension intersects Earth', () => {
    // Both points on the same side of Earth, radially aligned above +X axis
    const a = { x: EARTH_RADIUS_M + 1_000_000, y: 0, z: 0 };
    const b = { x: EARTH_RADIUS_M + 3_000_000, y: 0, z: 0 };
    expect(isSegmentOccludedBySphere(a, b)).toBe(false);
    expect(minimumSegmentRadiusM(a, b)).toBeCloseTo(EARTH_RADIUS_M + 1_000_000, 3);
  });

  it('detects overhead lower-atmosphere boost target while rejecting over-horizon targets', () => {
    const boostTarget = { x: EARTH_RADIUS_M + 5_000, y: 0, z: 0 }; // 5 km alt at +X
    const overheadSat = { x: rSat, y: 0, z: 0 };
    const behindEarthSat = { x: -rSat, y: 0, z: 0 };
    const horizonGrazingSat = { x: EARTH_RADIUS_M, y: 4_000_000, z: 0 }; // slightly below local horizon

    expect(hasSensorLineOfSight(overheadSat, boostTarget, 15_000_000)).toBe(true);
    expect(hasSensorLineOfSight(behindEarthSat, boostTarget, 25_000_000)).toBe(false);
    expect(hasSensorLineOfSight(horizonGrazingSat, boostTarget, 15_000_000)).toBe(false);
  });
});
