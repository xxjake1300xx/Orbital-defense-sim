import { describe, expect, it } from 'vitest';
import {
  DEFAULT_SENSOR_SIGMA_RAD,
  EARTH_RADIUS_M,
  FIXED_PHYSICS_DT_S,
} from '../src/sim/constants.ts';
import { createWalkerDeltaConstellation, resolveWalkerDeltaConfig } from '../src/sim/constellation.ts';
import { SimulationEngine } from '../src/sim/engine.ts';
import type { BearingMeasurement, Vec3 } from '../src/sim/interfaces.ts';
import { distanceVec3, normalizeVec3, Rng, symmetricEigenvalues } from '../src/sim/math.ts';
import { buildOislGraph } from '../src/sim/oisl.ts';
import { stepNewtonianGravityRk4 } from '../src/sim/rk4.ts';
import { perturbUnitBearing } from '../src/sim/sensor.ts';
import { TrackingManager } from '../src/sim/tracking.ts';
import { triangulateBearings } from '../src/sim/triangulation.ts';

function assertCovarianceIsValidSpd(cov: Float64Array, label: string): void {
  expect(cov).toHaveLength(36);
  for (let i = 0; i < 36; i++) {
    expect(Number.isFinite(cov[i]), `${label}: finite entry [${i}]`).toBe(true);
  }
  // Exact symmetry check
  for (let r = 0; r < 6; r++) {
    for (let c = r + 1; c < 6; c++) {
      expect(
        Math.abs(cov[r * 6 + c] - cov[c * 6 + r]),
        `${label}: symmetric (${r},${c})`,
      ).toBeLessThan(1e-8);
    }
    expect(cov[r * 6 + r], `${label}: positive diagonal (${r})`).toBeGreaterThan(0);
  }
  // All 6 eigenvalues strictly positive (positive-definite)
  const evals = symmetricEigenvalues(cov, 6);
  for (let i = 0; i < evals.length; i++) {
    expect(evals[i], `${label}: eigenvalue[${i}] > 0`).toBeGreaterThan(0);
  }
}

describe('Stereo triangulation & 6-state Extended Kalman Filter (EKF)', () => {
  it('strictly requires >= 2 distinct simultaneous observers to triangulate', () => {
    const single: BearingMeasurement[] = [
      {
        timestampS: 10,
        satelliteId: 'SAT-01',
        satellitePosEci: { x: 9_371_000, y: 0, z: 0 },
        bearingEci: { x: -1, y: 0, z: 0 },
        sigmaRad: DEFAULT_SENSOR_SIGMA_RAD,
        trackCorrelationId: 'OBJ-1',
        signatureClass: 'MIDCOURSE_IR',
      },
    ];
    expect(triangulateBearings(single)).toBeNull();

    // Duplicate measurements from the SAME satellite must still be rejected
    expect(triangulateBearings([single[0], { ...single[0] }])).toBeNull();
  });

  it('converges 3D estimation error < 500 m under stereo Gaussian noise with SPD covariance and zero ground-truth coupling', () => {
    // Standalone ballistic target propagated purely via RK4 in test harness;
    // TrackingManager ONLY ever receives noisy BearingMeasurement[]!
    const rng = new Rng(1337);
    const truePos = { x: EARTH_RADIUS_M + 650_000, y: 0, z: 1_200_000 };
    const trueVel = { x: 900, y: 5_200, z: 1_400 };

    // 3 stereo orbital observers with wide baseline around the midcourse arc
    const sats = createWalkerDeltaConstellation(resolveWalkerDeltaConfig(12, 3000, 60));
    // Place 3 dedicated stereo observers clearly in view of the target
    const observerPositions: Array<{ id: string; pos: Vec3 }> = [
      { id: 'SAT-A', pos: { x: EARTH_RADIUS_M + 3_000_000, y: -2_200_000, z: 2_600_000 } },
      { id: 'SAT-B', pos: { x: EARTH_RADIUS_M + 2_800_000, y: 2_800_000, z: 2_100_000 } },
      { id: 'SAT-C', pos: { x: EARTH_RADIUS_M + 2_600_000, y: 1_200_000, z: -2_100_000 } },
    ];
    sats[0].position = { ...observerPositions[0].pos };
    sats[1].position = { ...observerPositions[1].pos };
    sats[2].position = { ...observerPositions[2].pos };

    const graph = buildOislGraph(sats, 15_000_000, 2.0);
    const tracker = new TrackingManager();

    let simTimeS = 0;
    const totalSimS = 120; // 120 seconds of 4 Hz stereo bearing observations
    const dt = FIXED_PHYSICS_DT_S;
    const steps = Math.round(totalSimS / dt);

    for (let step = 0; step < steps; step++) {
      stepNewtonianGravityRk4(truePos, trueVel, dt);
      simTimeS += dt;
      tracker.predictAll(dt, simTimeS);

      // Synthesize noisy bearings ONLY (sigma = 0.0008 rad) at 4 Hz cadence
      const measurements: BearingMeasurement[] = observerPositions.map((obs) => {
        const uTrue = normalizeVec3({
          x: truePos.x - obs.pos.x,
          y: truePos.y - obs.pos.y,
          z: truePos.z - obs.pos.z,
        });
        return {
          timestampS: simTimeS,
          satelliteId: obs.id,
          satellitePosEci: obs.pos,
          bearingEci: perturbUnitBearing(uTrue, DEFAULT_SENSOR_SIGMA_RAD, rng),
          sigmaRad: DEFAULT_SENSOR_SIGMA_RAD,
          trackCorrelationId: 'ANON-TARGET-01',
          signatureClass: 'MIDCOURSE_IR',
        };
      });

      tracker.ingestMeasurements(measurements, graph, simTimeS);

      // Verify SPD covariance at periodic checkpoints throughout convergence
      const tracks = tracker.getTracks();
      if (tracks.length > 0 && step % 30 === 0) {
        assertCovarianceIsValidSpd(tracks[0].covariance, `step=${step}`);
      }
    }

    const tracks = tracker.getTracks();
    expect(tracks).toHaveLength(1);
    const belief = tracks[0];
    assertCovarianceIsValidSpd(belief.covariance, 'final');

    const estPos = { x: belief.state[0], y: belief.state[1], z: belief.state[2] };
    const posErrorM = distanceVec3(estPos, truePos);
    expect(posErrorM, `3D EKF error ${posErrorM.toFixed(1)}m must be < 500m`).toBeLessThan(500);
    expect(belief.sigmaPositionM).toBeLessThan(500);
    expect(belief.status).toBe('CONVERGED');
  });

  it('exhibits delayed detection in 600 km LEO blind spots vs rapid stereo lock at 3,000 km', () => {
    const launch = {
      launchLatDeg: 36,
      launchLonDeg: 10,
      targetLatDeg: 52,
      targetLonDeg: 65,
    };

    const engMeo = new SimulationEngine({
      seed: 101,
      walkerDelta: resolveWalkerDeltaConfig(10, 3000, 60),
    });
    const engLeo = new SimulationEngine({
      seed: 101,
      walkerDelta: resolveWalkerDeltaConfig(10, 600, 60),
    });

    engMeo.launchMissile(launch);
    engLeo.launchMissile(launch);

    let meoLockTimeS: number | null = null;
    let leoLockTimeS: number | null = null;

    for (let i = 0; i < 450 / FIXED_PHYSICS_DT_S; i++) {
      engMeo.stepFixed(FIXED_PHYSICS_DT_S);
      engLeo.stepFixed(FIXED_PHYSICS_DT_S);

      if (meoLockTimeS === null && engMeo.getTrackedThreatCount() > 0) {
        meoLockTimeS = engMeo.simTimeS;
      }
      if (leoLockTimeS === null && engLeo.getTrackedThreatCount() > 0) {
        leoLockTimeS = engLeo.simTimeS;
      }
    }

    expect(meoLockTimeS, '3,000 km constellation must achieve stereo lock quickly').not.toBeNull();
    expect(meoLockTimeS!).toBeLessThan(60);

    // At 600 km LEO with 10 sats, stereo lock is either delayed significantly or blind-spotted longer
    if (leoLockTimeS !== null) {
      expect(leoLockTimeS).toBeGreaterThan(meoLockTimeS!);
    }

    // Verify 3,000 km EKF accuracy converges tightly during midcourse
    const metrics = engMeo.getTrackAccuracyMetrics('MSL-01');
    expect(metrics).not.toBeNull();
    expect(metrics!.positionErrorM).toBeLessThan(500);
  });

  it('maintains SPD covariance with zero NaNs through a lateral midcourse maneuver burn', () => {
    const engine = new SimulationEngine({
      seed: 202,
      walkerDelta: resolveWalkerDeltaConfig(12, 3000, 60),
      enableManeuver: true,
    });
    engine.launchMissile({
      launchLatDeg: 35,
      launchLonDeg: 15,
      targetLatDeg: 50,
      targetLonDeg: 70,
      enableManeuver: true,
    });

    for (let i = 0; i < 360 / FIXED_PHYSICS_DT_S; i++) {
      engine.stepFixed(FIXED_PHYSICS_DT_S);
      if (i % 80 === 0) {
        const tracks = engine.getTracks();
        for (const trk of tracks) {
          assertCovarianceIsValidSpd(trk.covariance, `maneuver-step=${i}`);
        }
      }
    }

    const metrics = engine.getTrackAccuracyMetrics('MSL-01');
    expect(metrics).not.toBeNull();
    expect(Number.isFinite(metrics!.positionErrorM)).toBe(true);
    expect(metrics!.positionErrorM).toBeLessThan(1_500);
  });
});
