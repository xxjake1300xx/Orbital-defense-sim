import { describe, expect, it } from 'vitest';
import { EARTH_RADIUS_M, OMEGA_EARTH } from '../src/sim/constants.ts';
import {
  earthSurfaceVelocityEci,
  ecefToEci,
  ecefToLla,
  eciToEcef,
  eciToLla,
  greatCircleDistanceM,
  llaToEcef,
  llaToEci,
} from '../src/sim/coords.ts';
import { distanceVec3, lengthVec3 } from '../src/sim/math.ts';

describe('Coordinate transforms (ECI <-> ECEF <-> LLA)', () => {
  const testCases = [
    { name: 'Equator Prime Meridian (surface)', latDeg: 0, lonDeg: 0, altKm: 0, t: 0 },
    { name: 'Equator 90E at t=3600s', latDeg: 0, lonDeg: 90, altKm: 500, t: 3600 },
    { name: 'Equator Antimeridian +180', latDeg: 0, lonDeg: 180, altKm: 3000, t: 12345 },
    { name: 'Equator Antimeridian -180', latDeg: 0, lonDeg: -180, altKm: 120, t: 43200 },
    { name: 'North Pole (surface)', latDeg: 90, lonDeg: 0, altKm: 0, t: 7200 },
    { name: 'North Pole (orbital)', latDeg: 90, lonDeg: 0, altKm: 3000, t: 25000 },
    { name: 'South Pole (surface)', latDeg: -90, lonDeg: 0, altKm: 0, t: 19876 },
    { name: 'South Pole (orbital)', latDeg: -90, lonDeg: 0, altKm: 1500, t: 86400 },
    { name: 'Mid-latitude Northern Hemisphere', latDeg: 37.7749, lonDeg: -122.4194, altKm: 420, t: 54321 },
    { name: 'Mid-latitude Southern Hemisphere near antimeridian', latDeg: -41.2865, lonDeg: 174.7762, altKm: 800, t: 10000 },
    { name: 'High-latitude crossing antimeridian West', latDeg: 66.5, lonDeg: -179.999, altKm: 10, t: 9999 },
    { name: 'High-latitude crossing antimeridian East', latDeg: -66.5, lonDeg: 179.999, altKm: 2500, t: 65432 },
  ];

  it('achieves round-trip LLA -> ECI -> ECEF -> LLA -> ECI accuracy strictly < 1 meter across equator, poles, and antimeridian', () => {
    for (const tc of testCases) {
      const eci1 = llaToEci({ latDeg: tc.latDeg, lonDeg: tc.lonDeg, altKm: tc.altKm }, tc.t);
      const ecef1 = eciToEcef(eci1, tc.t);
      const llaBack = ecefToLla(ecef1);
      const ecef2 = llaToEcef(llaBack);
      const eci2 = ecefToEci(ecef2, tc.t);

      const errEciM = distanceVec3(eci1, eci2);
      const errEcefM = distanceVec3(ecef1, ecef2);
      expect(errEciM, `${tc.name} ECI round-trip error`).toBeLessThan(1e-6);
      expect(errEcefM, `${tc.name} ECEF round-trip error`).toBeLessThan(1e-6);
      expect(Math.abs(llaBack.altKm - tc.altKm), `${tc.name} altitude`).toBeLessThan(1e-9);
      expect(Math.abs(llaBack.latDeg - tc.latDeg), `${tc.name} latitude`).toBeLessThan(1e-9);

      // Verify direct eciToLla matches
      const llaDirect = eciToLla(eci1, tc.t);
      expect(Math.abs(llaDirect.altM - tc.altKm * 1000)).toBeLessThan(1e-6);

      // At non-poles, longitude matches modulo 360 (handles +180 vs -180 cleanly)
      if (Math.abs(tc.latDeg) < 89.999) {
        const dLon = Math.abs((((llaBack.lonDeg - tc.lonDeg) % 360) + 540) % 360 - 180);
        expect(dLon, `${tc.name} longitude`).toBeLessThan(1e-9);
      }
    }
  });

  it('rotates ECEF eastward at omega_E = 7.2921159e-5 rad/s', () => {
    const r0 = llaToEci({ latDeg: 0, lonDeg: 0, altKm: 0 }, 0);
    expect(r0.x).toBeCloseTo(EARTH_RADIUS_M, 6);
    expect(r0.y).toBeCloseTo(0, 6);

    const quarterSiderealDay = (Math.PI / 2) / OMEGA_EARTH;
    const rQuarter = llaToEci({ latDeg: 0, lonDeg: 0, altKm: 0 }, quarterSiderealDay);
    expect(Math.abs(rQuarter.x)).toBeLessThan(1e-5);
    expect(rQuarter.y).toBeCloseTo(EARTH_RADIUS_M, 5);
    expect(Math.abs(rQuarter.z)).toBeLessThan(1e-5);
  });

  it('computes exact Earth surface rotational velocity v_rot = omega_E x r', () => {
    const rEq = llaToEci({ latDeg: 0, lonDeg: 0, altKm: 0 }, 0);
    const vEq = earthSurfaceVelocityEci(rEq);
    expect(vEq.x).toBeCloseTo(0, 8);
    expect(vEq.y).toBeCloseTo(OMEGA_EARTH * EARTH_RADIUS_M, 6); // ~464.58 m/s eastward
    expect(vEq.z).toBe(0);

    const rPole = llaToEci({ latDeg: 90, lonDeg: 0, altKm: 0 }, 0);
    const vPole = earthSurfaceVelocityEci(rPole);
    expect(lengthVec3(vPole)).toBeLessThan(1e-10);
  });

  it('computes great-circle distances accurately', () => {
    // Equator 90 degrees separation = pi/2 * R_E
    const dQuarter = greatCircleDistanceM(0, 0, 0, 90);
    expect(Math.abs(dQuarter - (Math.PI / 2) * EARTH_RADIUS_M)).toBeLessThan(1e-5);
  });
});
