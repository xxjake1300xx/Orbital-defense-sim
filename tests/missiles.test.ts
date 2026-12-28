import { describe, expect, it } from 'vitest';
import { EARTH_RADIUS_M, FIXED_PHYSICS_DT_S, OMEGA_EARTH, RAD_TO_DEG } from '../src/sim/constants.ts';
import {
  destinationPointLla,
  earthSurfaceVelocityEci,
  eciToLla,
  greatCircleDistanceM,
  llaToEci,
} from '../src/sim/coords.ts';
import { SimulationEngine } from '../src/sim/engine.ts';
import { distanceVec3, dotVec3, lengthVec3, Rng } from '../src/sim/math.ts';
import {
  atmosphericDensity,
  createBallisticMissile,
  generateClickLaunchOptions,
  generateRandomLaunchOptions,
  predictBallisticImpact,
  samplePredictedBallisticArcEci,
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
      let capturedBurnout = false;
      let boSpeedKms = 0;
      let boHorizKms = 0;
      let boGammaDeg = 0;
      let impacted = false;

      // Propagate up to 3,600 s max
      const maxSteps = Math.ceil(3600 / FIXED_PHYSICS_DT_S);
      for (let step = 0; step < maxSteps; step++) {
        impacted = stepMissileRk4(m, t, FIXED_PHYSICS_DT_S);
        t += FIXED_PHYSICS_DT_S;
        const r = lengthVec3(m.position);
        const altM = r - EARTH_RADIUS_M;
        if (altM > maxAltM) maxAltM = altM;

        if (!capturedBurnout && m.phase !== 'BOOST') {
          capturedBurnout = true;
          const v = lengthVec3(m.velocity);
          const vr = dotVec3(m.position, m.velocity) / r;
          const vh = Math.sqrt(Math.max(0, v * v - vr * vr));
          boSpeedKms = v / 1000;
          boHorizKms = vh / 1000;
          boGammaDeg = Math.atan2(vr, vh) * RAD_TO_DEG;
        }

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
      expect(capturedBurnout, `range=${rangeKm}km burnout captured`).toBe(true);
      expect(boGammaDeg, `range=${rangeKm}km burnout flight-path angle`).toBeGreaterThanOrEqual(20);
      expect(boGammaDeg, `range=${rangeKm}km burnout flight-path angle`).toBeLessThanOrEqual(38);
      expect(boHorizKms, `range=${rangeKm}km burnout horizontal speed`).toBeGreaterThanOrEqual(3.5);
      if (rangeKm >= 5500) {
        expect(boSpeedKms, `range=${rangeKm}km burnout total speed`).toBeGreaterThanOrEqual(5.0);
        expect(boSpeedKms, `range=${rangeKm}km burnout total speed`).toBeLessThanOrEqual(7.2);
      } else {
        expect(boSpeedKms, `range=${rangeKm}km burnout total speed`).toBeGreaterThanOrEqual(4.4);
        expect(boSpeedKms, `range=${rangeKm}km burnout total speed`).toBeLessThanOrEqual(7.4);
      }
      expect(maxAltM, `range=${rangeKm}km apogee above atmosphere`).toBeGreaterThan(250_000);
      expect(maxAltM, `range=${rangeKm}km apogee below 1,800 km`).toBeLessThan(1_800_000);
      expect(capturedMidcoursePred).toBe(true);

      // Actual flown surface range must be realistic (2,000-9,500 km) and within 5% of requested range
      const flownRangeKm =
        greatCircleDistanceM(35, -110, m.impactLla!.latDeg, m.impactLla!.lonDeg) / 1000;
      expect(flownRangeKm, `range=${rangeKm}km great-circle ground range`).toBeGreaterThanOrEqual(2000);
      expect(flownRangeKm, `range=${rangeKm}km great-circle ground range`).toBeLessThanOrEqual(9500);
      expect(Math.abs(flownRangeKm - rangeKm) / rangeKm).toBeLessThan(0.05);

      // Midcourse Keplerian impact prediction should predict actual impact within 40 km (reentry drag offset)
      const predErrorKm =
        greatCircleDistanceM(
          midcoursePredLat,
          midcoursePredLon,
          m.impactLla!.latDeg,
          m.impactLla!.lonDeg,
        ) / 1000;
      expect(predErrorKm, `range=${rangeKm}km impact prediction accuracy`).toBeLessThan(40);
    }
  });

  it('guarantees randomized and click-launched missiles sweep 2,000-9,500 km with proper gravity turn across latitudes and azimuths', () => {
    const rng = new Rng(2026);
    const launchCases = [
      generateRandomLaunchOptions(rng, false, false),
      generateRandomLaunchOptions(rng, false, false),
      generateRandomLaunchOptions(rng, false, false),
      generateRandomLaunchOptions(rng, false, false),
      generateClickLaunchOptions(0, 0, rng, false, false),
      generateClickLaunchOptions(0, 120, rng, false, false),
      generateClickLaunchOptions(35, -118, rng, false, false),
      generateClickLaunchOptions(52, 13, rng, false, false),
      generateClickLaunchOptions(-33, 151, rng, false, false),
      generateClickLaunchOptions(65, -147, rng, false, false),
      generateClickLaunchOptions(-55, -68, rng, false, false),
      generateClickLaunchOptions(28, 77, rng, false, false),
    ];

    for (let i = 0; i < launchCases.length; i++) {
      const opts = launchCases[i];
      const m = createBallisticMissile(`SWEEP-${i}`, 0, opts);
      let t = 0;
      let impacted = false;
      let boGammaDeg = 0;
      let boHorizKms = 0;
      let capturedBurnout = false;

      const maxSteps = Math.ceil(3600 / FIXED_PHYSICS_DT_S);
      for (let step = 0; step < maxSteps; step++) {
        impacted = stepMissileRk4(m, t, FIXED_PHYSICS_DT_S);
        t += FIXED_PHYSICS_DT_S;
        if (!capturedBurnout && m.phase !== 'BOOST') {
          capturedBurnout = true;
          const r = lengthVec3(m.position);
          const v = lengthVec3(m.velocity);
          const vr = dotVec3(m.position, m.velocity) / r;
          const vh = Math.sqrt(Math.max(0, v * v - vr * vr));
          boHorizKms = vh / 1000;
          boGammaDeg = Math.atan2(vr, vh) * RAD_TO_DEG;
        }
        if (impacted) break;
      }

      expect(impacted, `SWEEP-${i} must impact cleanly`).toBe(true);
      expect(capturedBurnout, `SWEEP-${i} burnout captured`).toBe(true);
      expect(boGammaDeg, `SWEEP-${i} burnout gamma`).toBeGreaterThanOrEqual(20);
      expect(boGammaDeg, `SWEEP-${i} burnout gamma`).toBeLessThanOrEqual(38);
      expect(boHorizKms, `SWEEP-${i} burnout horizontal speed`).toBeGreaterThanOrEqual(3.2);

      const flownRangeKm =
        greatCircleDistanceM(
          opts.launchLatDeg,
          opts.launchLonDeg,
          m.impactLla!.latDeg,
          m.impactLla!.lonDeg,
        ) / 1000;
      expect(flownRangeKm, `SWEEP-${i} ground range >= 2000 km`).toBeGreaterThanOrEqual(2000);
      expect(flownRangeKm, `SWEEP-${i} ground range <= 9500 km`).toBeLessThanOrEqual(9500);
    }
  });

  it('samples zero-allocation predicted ballistic arc starting at posEci and ending at the rotated impact point', () => {
    const target = destinationPointLla(35, -110, 0.9, 5500 * 1000);
    const m = createBallisticMissile('ARC-01', 50, {
      launchLatDeg: 35,
      launchLonDeg: -110,
      targetLatDeg: target.latDeg,
      targetLonDeg: target.lonDeg,
    });

    let t = 50;
    while (m.phase === 'BOOST' || lengthVec3(m.position) - EARTH_RADIUS_M < 250_000) {
      stepMissileRk4(m, t, FIXED_PHYSICS_DT_S);
      t += FIXED_PHYSICS_DT_S;
    }

    const pred = predictBallisticImpact(m.position, m.velocity, t);
    expect(pred).not.toBeNull();

    const sampleCount = 89;
    const outBuf = new Float64Array(sampleCount * 3);
    const written = samplePredictedBallisticArcEci(m.position, m.velocity, outBuf, sampleCount);
    expect(written).toBe(sampleCount);

    for (let i = 0; i < written * 3; i++) {
      expect(Number.isFinite(outBuf[i])).toBe(true);
    }

    // Start point matches missile position exactly
    expect(distanceVec3({ x: outBuf[0], y: outBuf[1], z: outBuf[2] }, m.position)).toBeLessThan(1.0);

    // End point lies on Earth's surface R_E and matches predictBallisticImpact's lat/lon at current epoch t
    const endOff = (written - 1) * 3;
    const endPt = { x: outBuf[endOff], y: outBuf[endOff + 1], z: outBuf[endOff + 2] };
    expect(Math.abs(lengthVec3(endPt) - EARTH_RADIUS_M)).toBeLessThan(1.0);
    const endLla = eciToLla(endPt, t);
    const expectedCurrentEpochImpact = llaToEci(
      { latDeg: pred!.latDeg, lonDeg: pred!.lonDeg, altM: 0 },
      t,
    );
    expect(distanceVec3(endPt, expectedCurrentEpochImpact)).toBeLessThan(50);
    expect(Math.abs(endLla.latDeg - pred!.latDeg)).toBeLessThan(1e-3);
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
