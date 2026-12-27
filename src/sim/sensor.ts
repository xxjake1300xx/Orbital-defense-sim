import type {
  BearingMeasurement,
  MissileGroundTruth,
  SatelliteState,
  Vec3,
} from './interfaces.ts';
import {
  crossVec3,
  lengthVec3,
  normalizeVec3,
  type Rng,
  vec3,
} from './math.ts';
import { hasSensorLineOfSight } from './occlusion.ts';

/**
 * Perturb a true unit bearing vector on the unit sphere S^2 with isotropic 2D Gaussian
 * angular noise of standard deviation sigmaRad [rad].
 */
export function perturbUnitBearing(
  trueUnitBearing: Vec3,
  sigmaRad: number,
  rng: Rng,
): Vec3 {
  if (sigmaRad <= 0) {
    return { x: trueUnitBearing.x, y: trueUnitBearing.y, z: trueUnitBearing.z };
  }

  // Build orthonormal tangent basis (e1, e2) perpendicular to trueUnitBearing
  const ref = Math.abs(trueUnitBearing.z) < 0.9 ? vec3(0, 0, 1) : vec3(1, 0, 0);
  const e1 = normalizeVec3(crossVec3(ref, trueUnitBearing));
  const e2 = crossVec3(trueUnitBearing, e1);

  const alpha = rng.gaussian() * sigmaRad;
  const beta = rng.gaussian() * sigmaRad;
  const theta = Math.sqrt(alpha * alpha + beta * beta);
  if (theta < 1e-15) {
    return { x: trueUnitBearing.x, y: trueUnitBearing.y, z: trueUnitBearing.z };
  }

  const cosT = Math.cos(theta);
  const sinOverT = Math.sin(theta) / theta;
  const dx = alpha * e1.x + beta * e2.x;
  const dy = alpha * e1.y + beta * e2.y;
  const dz = alpha * e1.z + beta * e2.z;

  return normalizeVec3({
    x: cosT * trueUnitBearing.x + sinOverT * dx,
    y: cosT * trueUnitBearing.y + sinOverT * dy,
    z: cosT * trueUnitBearing.z + sinOverT * dz,
  });
}

/**
 * Sensor-layer boundary: ONLY place that reads ground-truth missile positions, strictly to
 * synthesize Earth-occluded noisy ECI unit bearing vectors for the downstream tracking system.
 */
export function generateIrBearingMeasurements(
  satellites: readonly SatelliteState[],
  missiles: readonly MissileGroundTruth[],
  simTimeS: number,
  maxSensorRangeM: number,
  sigmaRad: number,
  rng: Rng,
): BearingMeasurement[] {
  const measurements: BearingMeasurement[] = [];

  for (let i = 0; i < satellites.length; i++) {
    satellites[i].observingIds.length = 0;
  }

  for (let mIdx = 0; mIdx < missiles.length; mIdx++) {
    const m = missiles[mIdx];
    if (m.phase === 'IMPACTED') continue;

    const signatureClass: 'BOOST_IR' | 'MIDCOURSE_IR' =
      m.phase === 'BOOST' || m.phase === 'MANEUVER' ? 'BOOST_IR' : 'MIDCOURSE_IR';

    for (let sIdx = 0; sIdx < satellites.length; sIdx++) {
      const sat = satellites[sIdx];
      if (!hasSensorLineOfSight(sat.position, m.position, maxSensorRangeM)) {
        continue;
      }

      const rel = vec3(
        m.position.x - sat.position.x,
        m.position.y - sat.position.y,
        m.position.z - sat.position.z,
      );
      if (lengthVec3(rel) < 10) continue;

      const uTrue = normalizeVec3(rel);
      const uNoisy = perturbUnitBearing(uTrue, sigmaRad, rng);

      sat.observingIds.push(m.id);

      measurements.push({
        timestampS: simTimeS,
        satelliteId: sat.id,
        satellitePosEci: {
          x: sat.position.x,
          y: sat.position.y,
          z: sat.position.z,
        },
        bearingEci: uNoisy,
        sigmaRad,
        trackCorrelationId: m.id,
        signatureClass,
      });
    }
  }

  return measurements;
}
