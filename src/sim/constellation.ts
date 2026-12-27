import {
  DEFAULT_CONSTELLATION_CONFIG,
  DEG_TO_RAD,
  EARTH_RADIUS_M,
  MU_EARTH,
} from './constants.ts';
import type { SatelliteState, Vec3, WalkerDeltaConfig } from './interfaces.ts';
import { vec3 } from './math.ts';
import { stepNewtonianGravityRk4 } from './rk4.ts';

/**
 * Compute valid Walker Delta T/P/F parameters for any satellite count T in [6, 24].
 * Preserves the exact default 10/5/1 when satelliteCount === 10.
 * For composite counts, selects a balanced plane count P dividing T (preferring 3..6 planes)
 * with phasing F = 1; for primes, creates an exact symmetric T/T/1 Rosetta pattern.
 */
export function resolveWalkerDeltaConfig(
  satelliteCount: number,
  altitudeKm: number = DEFAULT_CONSTELLATION_CONFIG.altitudeKm,
  inclinationDeg: number = DEFAULT_CONSTELLATION_CONFIG.inclinationDeg,
): WalkerDeltaConfig {
  const T = Math.max(1, Math.round(satelliteCount));
  let P = T;
  if (T === 10) {
    P = 5;
  } else {
    // Prefer balanced plane counts in [3..6] that divide T cleanly
    const preferred = [5, 6, 4, 3];
    for (const candidate of preferred) {
      if (T % candidate === 0 && T / candidate >= 2) {
        P = candidate;
        break;
      }
    }
    if (P === T) {
      // Check slightly larger divisors (e.g., 14 -> 7 planes of 2, 22 -> 11 planes of 2)
      for (let d = 7; d <= Math.floor(T / 2); d++) {
        if (T % d === 0) {
          P = d;
          break;
        }
      }
    }
  }
  const F = P > 1 ? 1 : 0;
  return {
    satelliteCount: T,
    planes: P,
    phasing: F,
    inclinationDeg,
    altitudeKm,
  };
}

/** Exact circular orbital speed v = sqrt(mu / r) [m/s]. */
export function circularOrbitalSpeedMps(altitudeM: number): number {
  const r = EARTH_RADIUS_M + altitudeM;
  return Math.sqrt(MU_EARTH / r);
}

/** Exact circular orbital period T = 2 * pi * sqrt(r^3 / mu) [s]. */
export function circularOrbitalPeriodS(altitudeM: number): number {
  const r = EARTH_RADIUS_M + altitudeM;
  return 2 * Math.PI * Math.sqrt((r * r * r) / MU_EARTH);
}

/**
 * Convert circular orbital elements (radius, inclination, RAAN, argument of latitude)
 * to exact ECI position [m] and velocity [m/s].
 */
export function circularElementsToEci(
  radiusM: number,
  inclinationRad: number,
  raanRad: number,
  argLatRad: number,
): { position: { x: number; y: number; z: number }; velocity: { x: number; y: number; z: number } } {
  const v = Math.sqrt(MU_EARTH / radiusM);
  const cosO = Math.cos(raanRad);
  const sinO = Math.sin(raanRad);
  const cosU = Math.cos(argLatRad);
  const sinU = Math.sin(argLatRad);
  const cosI = Math.cos(inclinationRad);
  const sinI = Math.sin(inclinationRad);

  const px = radiusM * (cosO * cosU - sinO * sinU * cosI);
  const py = radiusM * (sinO * cosU + cosO * sinU * cosI);
  const pz = radiusM * (sinU * sinI);

  const vx = v * (-cosO * sinU - sinO * cosU * cosI);
  const vy = v * (-sinO * sinU + cosO * cosU * cosI);
  const vz = v * (cosU * sinI);

  return {
    position: vec3(px, py, pz),
    velocity: vec3(vx, vy, vz),
  };
}

/**
 * Generate a Walker Delta T/P/F satellite constellation initialized with exact
 * circular orbital speeds v = sqrt(mu / r).
 */
export function createWalkerDeltaConstellation(config: WalkerDeltaConfig): SatelliteState[] {
  const { satelliteCount: T, planes: P, phasing: F, inclinationDeg, altitudeKm } = config;
  const S = Math.floor(T / P);
  const altitudeM = altitudeKm * 1000;
  const radiusM = EARTH_RADIUS_M + altitudeM;
  const incRad = inclinationDeg * DEG_TO_RAD;

  const satellites: SatelliteState[] = [];
  let idx = 0;

  for (let p = 0; p < P; p++) {
    const raanRad = (2 * Math.PI * p) / P;
    for (let s = 0; s < S; s++) {
      const argLatRad = (2 * Math.PI * s) / S + (2 * Math.PI * F * p) / T;
      const { position, velocity } = circularElementsToEci(radiusM, incRad, raanRad, argLatRad);
      const satNum = idx + 1;
      satellites.push({
        id: `SAT-${satNum.toString().padStart(2, '0')}`,
        index: idx,
        planeIndex: p,
        slotInPlane: s,
        raanRad,
        inclinationRad: incRad,
        nominalAltitudeM: altitudeM,
        position,
        velocity,
        neighbors: [],
        observingIds: [],
      });
      idx++;
    }
  }

  return satellites;
}

/**
 * Propagate all satellites forward by dt [s] using fixed-timestep RK4 Newtonian gravity.
 * NEVER uses parametric circular animations.
 */
export function propagateConstellationRk4(satellites: SatelliteState[], dtS: number): void {
  for (let i = 0; i < satellites.length; i++) {
    const sat = satellites[i];
    stepNewtonianGravityRk4(sat.position, sat.velocity, dtS);
  }
}

/**
 * Compute sample points along an orbital plane ring (ECI meters) from a satellite's
 * current instantaneous orbital plane (r, v) for clean 3D orbital path visualization.
 * Purely geometric visualization of the plane; never used to drive satellite motion.
 */
export function sampleOrbitalPlaneRingEci(
  raanRad: number,
  inclinationRad: number,
  altitudeM: number,
  segments = 128,
): Vec3[] {
  const radiusM = EARTH_RADIUS_M + altitudeM;
  const cosO = Math.cos(raanRad);
  const sinO = Math.sin(raanRad);
  const cosI = Math.cos(inclinationRad);
  const sinI = Math.sin(inclinationRad);

  const pts: Vec3[] = [];
  for (let i = 0; i <= segments; i++) {
    const u = (2 * Math.PI * i) / segments;
    const cosU = Math.cos(u);
    const sinU = Math.sin(u);
    pts.push({
      x: radiusM * (cosO * cosU - sinO * sinU * cosI),
      y: radiusM * (sinO * cosU + cosO * sinU * cosI),
      z: radiusM * (sinU * sinI),
    });
  }
  return pts;
}
