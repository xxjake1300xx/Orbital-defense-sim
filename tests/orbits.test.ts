import { describe, expect, it } from 'vitest';
import {
  DEFAULT_CONSTELLATION_CONFIG,
  EARTH_RADIUS_M,
  FIXED_PHYSICS_DT_S,
  MU_EARTH,
} from '../src/sim/constants.ts';
import {
  circularOrbitalSpeedMps,
  createWalkerDeltaConstellation,
  propagateConstellationRk4,
  resolveWalkerDeltaConfig,
} from '../src/sim/constellation.ts';
import { dotVec3, lengthVec3 } from '../src/sim/math.ts';
import {
  specificAngularMomentum,
  specificOrbitalEnergy,
  stepNewtonianGravityRk4,
} from '../src/sim/rk4.ts';

describe('RK4 Newtonian orbits & Walker Delta constellation', () => {
  it('initializes default Walker Delta 10/5/1 at 3,000 km and 60 deg with exact circular speeds', () => {
    const cfg = resolveWalkerDeltaConfig(
      DEFAULT_CONSTELLATION_CONFIG.satelliteCount,
      DEFAULT_CONSTELLATION_CONFIG.altitudeKm,
      DEFAULT_CONSTELLATION_CONFIG.inclinationDeg,
    );
    expect(cfg.satelliteCount).toBe(10);
    expect(cfg.planes).toBe(5);
    expect(cfg.phasing).toBe(1);

    const sats = createWalkerDeltaConstellation(cfg);
    expect(sats).toHaveLength(10);

    const expectedR = EARTH_RADIUS_M + 3_000_000;
    const expectedV = circularOrbitalSpeedMps(3_000_000);
    expect(expectedV).toBeCloseTo(Math.sqrt(MU_EARTH / expectedR), 9);

    for (const sat of sats) {
      const r = lengthVec3(sat.position);
      const v = lengthVec3(sat.velocity);
      expect(Math.abs(r - expectedR)).toBeLessThan(1e-6);
      expect(Math.abs(v - expectedV)).toBeLessThan(1e-9);
      // Circular orbit orthogonality: r . v = 0
      expect(Math.abs(dotVec3(sat.position, sat.velocity))).toBeLessThan(1e-4);

      // Exact 60-degree inclination via angular momentum z-component
      const h = specificAngularMomentum(sat.position, sat.velocity);
      const incDeg = (Math.acos(h.z / lengthVec3(h)) * 180) / Math.PI;
      expect(incDeg).toBeCloseTo(60, 9);
    }
  });

  it('conserves specific orbital energy and angular momentum within < 0.01% over 24 simulated hours (3,000 km & 500 km)', () => {
    const altitudesKm = [3000, 500];
    const totalSimS = 24 * 3600; // 86,400 s
    const dt = FIXED_PHYSICS_DT_S; // 0.25 s
    const steps = Math.round(totalSimS / dt);

    for (const altKm of altitudesKm) {
      const cfg = resolveWalkerDeltaConfig(10, altKm, 60);
      const sat = createWalkerDeltaConstellation(cfg)[0];

      const e0 = specificOrbitalEnergy(sat.position, sat.velocity);
      const h0Vec = specificAngularMomentum(sat.position, sat.velocity);
      const h0 = lengthVec3(h0Vec);
      const r0 = lengthVec3(sat.position);

      for (let i = 0; i < steps; i++) {
        stepNewtonianGravityRk4(sat.position, sat.velocity, dt);
      }

      const e1 = specificOrbitalEnergy(sat.position, sat.velocity);
      const h1Vec = specificAngularMomentum(sat.position, sat.velocity);
      const h1 = lengthVec3(h1Vec);
      const r1 = lengthVec3(sat.position);

      const energyDriftPct = (Math.abs(e1 - e0) / Math.abs(e0)) * 100;
      const hDriftPct = (Math.abs(h1 - h0) / h0) * 100;
      const radiusDriftM = Math.abs(r1 - r0);

      expect(energyDriftPct, `alt=${altKm}km energy drift %`).toBeLessThan(0.01);
      expect(hDriftPct, `alt=${altKm}km angular momentum drift %`).toBeLessThan(0.01);
      expect(radiusDriftM, `alt=${altKm}km radius drift m`).toBeLessThan(1.0);
    }
  });

  it('propagates full Walker Delta constellation cleanly for any slider count 6..24', () => {
    for (let count = 6; count <= 24; count++) {
      const cfg = resolveWalkerDeltaConfig(count, 2000, 60);
      const sats = createWalkerDeltaConstellation(cfg);
      expect(sats).toHaveLength(count);
      propagateConstellationRk4(sats, 0.5);
      for (const sat of sats) {
        expect(Number.isFinite(sat.position.x)).toBe(true);
        expect(lengthVec3(sat.position)).toBeCloseTo(EARTH_RADIUS_M + 2_000_000, 0);
      }
    }
  });
});
