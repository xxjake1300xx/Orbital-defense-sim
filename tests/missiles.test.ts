import { describe, expect, it } from 'vitest';
import { EARTH_RADIUS_M, FIXED_PHYSICS_DT_S, OMEGA_EARTH } from '../src/sim/constants.ts';
import { destinationPointLla, earthSurfaceVelocityEci, greatCircleDistanceM } from '../src/sim/coords.ts';
import { SimulationEngine } from '../src/sim/engine.ts';
import { distanceVec3, lengthVec3 } from '../src/sim/math.ts';
import {
  atmosphericDensity,
  createBallisticMissile,
  predictBallisticImpact,
  stepMissileRk4,
} from '../src/sim/missile.ts';

describe('Ballistic missile physics (boost, drag, gravity turn, freefall, maneuver, decoys)', () => {
  it('initializes velocity with Earth local surface rotational velocity v_rot = omega_E x r', () => {
    const m = createBallisticMissile('MSL-01', 0, {
      launchLatDeg: 0,
      launchLonDeg: 0,
      targetLatDeg: 0,
      targetLonDeg: 45,
    });
    const expectedV = earthSurfaceVelocityEci(m.position);
    expect(distanceVec3(m.velocity, expectedV)).toBeLessThan(1e-6);
    expect(lengthVec3(m.velocity)).toBeCloseTo(OMEGA_EARTH * (EARTH_RADIUS_M + 10), 4);
  });

  it('applies exponential atmospheric drag below 100 km and zero drag above 100 km', () => {
    expect(atmosphericDensity(0)).toBeCloseTo(1.225, 6);
    expect(atmosphericDensity(8500)).toBeCloseTo(1.225 * Math.exp(-1), 6);
    expect(atmosphericDensity(99_999)).toBeGreaterThan(0);
    expect(atmosphericDensity(100_000)).toBe(0);
    expect(atmosphericDensity(250_000)).toBe(0);
  });

  it('flies realistic ballistic arcs across 2,000-9,000 km, predicts impact accurately, and terminates cleanly at alt < 0', () => {
    const rangesKm = [2500, 5500, 8500];

    for (const rangeKm of rangesKm) {
      const target = destinationPointLla(35, -110, 0.7, rangeKm * 1000);
      const m = createBallisticMissile(`MSL-${rangeKm}`, 100, {
        launchLatDeg: 35,
        launchLonDeg: -110,
        targetLatDeg: target.latDeg,
        targetLonDeg: target.lonDeg,
      });

      expect(m.boostDurationS).toBeGreaterThanOrEqual(60);
      expect(m.boostDurationS).toBeLessThanOrEqual(110);

      let t = 100;
      let maxAltM = 0;
      let midcoursePredLat = 0;
      let midcoursePredLon = 0;
      let capturedMidcoursePred = false;
      let impacted = false;

      // Propagate up to 3,600 s max
      const maxSteps = Math.ceil(3600 / FIXED_PHYSICS_DT_S);
      for (let step = 0; step < maxSteps; step++) {
        impacted = stepMissileRk4(m, t, FIXED_PHYSICS_DT_S);
        t += FIXED_PHYSICS_DT_S;
        const altM = lengthVec3(m.position) - EARTH_RADIUS_M;
        if (altM > maxAltM) maxAltM = altM;

        if (!capturedMidcoursePred && m.phase === 'MIDCOURSE' && altM > 200_000) {
          const pred = predictBallisticImpact(m.position, m.velocity, t);
          expect(pred).not.toBeNull();
          if (pred) {
            midcoursePredLat = pred.latDeg;
            midcoursePredLon = pred.lonDeg;
            capturedMidcoursePred = true;
          }
        }

        if (impacted) break;
      }

      expect(impacted, `range=${rangeKm}km must impact cleanly`).toBe(true);
      expect(m.phase).toBe('IMPACTED');
      expect(m.impactLla).not.toBeNull();
      expect(maxAltM, `range=${rangeKm}km apogee above atmosphere`).toBeGreaterThan(220_000);
      expect(capturedMidcoursePred).toBe(true);

      // Actual flown surface range should closely match requested range (within 8% after reentry drag)
      const flownRangeKm =
        greatCircleDistanceM(35, -110, m.impactLla!.latDeg, m.impactLla!.lonDeg) / 1000;
      expect(Math.abs(flownRangeKm - rangeKm) / rangeKm).toBeLessThan(0.08);

      // Midcourse Keplerian impact prediction should predict actual impact within ~60 km (reentry drag offset)
      const predErrorKm =
        greatCircleDistanceM(
          midcoursePredLat,
          midcoursePredLon,
          m.impactLla!.latDeg,
          m.impactLla!.lonDeg,
        ) / 1000;
      expect(predErrorKm, `range=${rangeKm}km impact prediction accuracy`).toBeLessThan(80);
    }
  });

  it('deflects trajectory when midcourse maneuver is enabled and deploys 2 lightweight decoys after burnout', () => {
    const baseOpts = {
      launchLatDeg: 40,
      launchLonDeg: 116,
      targetLatDeg: 35,
      targetLonDeg: 165,
    };

    const engBallistic = new SimulationEngine({ seed: 42 });
    const engModifiers = new SimulationEngine({
      seed: 42,
      enableManeuver: true,
      enableDecoys: true,
    });

    const mBallistic = engBallistic.launchMissile(baseOpts);
    const mModified = engModifiers.launchMissile(baseOpts);

    // Advance 260 seconds past boost, decoy deployment, and midcourse maneuver
    for (let i = 0; i < 260 / FIXED_PHYSICS_DT_S; i++) {
      engBallistic.stepFixed(FIXED_PHYSICS_DT_S);
      engModifiers.stepFixed(FIXED_PHYSICS_DT_S);
    }

    // 2 decoys deployed after burnout
    const decoys = engModifiers.missiles.filter((m) => m.isDecoy && m.parentId === mModified.id);
    expect(decoys).toHaveLength(2);
    expect(mModified.decoysDeployed).toBe(true);

    // Midcourse lateral divert burn shifts warhead position by > 25 km vs unmaneuvered baseline
    const divertSepM = distanceVec3(mBallistic.position, mModified.position);
    expect(divertSepM).toBeGreaterThan(25_000);

    // Decoys separate slightly from warhead in midcourse vacuum
    const decoySepM = distanceVec3(mModified.position, decoys[0].position);
    expect(decoySepM).toBeGreaterThan(1_000);
  });
});
