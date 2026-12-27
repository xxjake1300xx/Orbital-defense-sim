import {
  ATMOSPHERE_LIMIT_M,
  ATMOSPHERE_SCALE_HEIGHT_M,
  DEG_TO_RAD,
  EARTH_RADIUS_M,
  MU_EARTH,
  OMEGA_EARTH,
  SEA_LEVEL_DENSITY_KG_M3,
} from './constants.ts';
import {
  destinationPointLla,
  earthSurfaceVelocityEci,
  eciToLla,
  greatCircleDistanceM,
  llaToEci,
} from './coords.ts';
import type {
  MissileGroundTruth,
  MissileLaunchOptions,
  MutableVec3,
  PredictedImpact,
  Vec3,
} from './interfaces.ts';
import {
  clamp,
  crossVec3,
  dotVec3,
  lengthSqVec3,
  lengthVec3,
  normalizeVec3,
  type Rng,
  vec3,
} from './math.ts';
import {
  createRk4Scratch,
  newtonianGravityAccel,
  type Rk4Scratch,
  stepRk4,
} from './rk4.ts';

/** Curated global land-based launch regions for realistic random launches. */
const RANDOM_LAUNCH_REGIONS: ReadonlyArray<readonly [number, number]> = [
  [39.9, 116.4],  // East Asia North
  [38.8, 125.7],  // Korean Peninsula
  [55.7, 37.6],   // Western Russia
  [51.5, 46.0],   // Kapustin Yar region
  [35.7, 51.4],   // Middle East
  [28.6, 77.2],   // South Asia
  [34.7, -120.6], // Vandenberg region
  [41.2, -104.8], // North America Plains
  [62.9, 40.5],   // Plesetsk region
  [45.9, 63.3],   // Central Asia
  [-23.5, -46.6], // South America
  [48.8, 2.3],    // Western Europe
];

const MISSILE_SCRATCH: Rk4Scratch = createRk4Scratch();
const CALIBRATION_SCRATCH: Rk4Scratch = createRk4Scratch();

/** Exponential atmospheric density rho(h) [kg/m^3], zero above 100 km. */
export function atmosphericDensity(altitudeM: number): number {
  if (altitudeM >= ATMOSPHERE_LIMIT_M) return 0;
  const h = altitudeM < 0 ? 0 : altitudeM;
  return SEA_LEVEL_DENSITY_KG_M3 * Math.exp(-h / ATMOSPHERE_SCALE_HEIGHT_M);
}

/**
 * Compute analytical two-body Keplerian suborbital impact point on sphere |r| = R_E,
 * accounting for Earth's sidereal rotation during remaining time-of-flight.
 */
export function predictBallisticImpact(
  posEci: Vec3,
  velEci: Vec3,
  simTimeS: number,
): PredictedImpact | null {
  const r = lengthVec3(posEci);
  const v2 = lengthSqVec3(velEci);
  if (r < EARTH_RADIUS_M * 0.9 || v2 < 100) return null;

  // Specific orbital energy
  const energy = 0.5 * v2 - MU_EARTH / r;
  // Must be bound elliptic orbit (escape or near-parabolic won't impact)
  if (energy >= -1e3) return null;

  const a = -MU_EARTH / (2 * energy);
  if (a <= 0 || !Number.isFinite(a)) return null;

  // Angular momentum h = r x v
  const h = crossVec3(posEci, velEci);
  const hMag = lengthVec3(h);
  if (hMag < 1e4) {
    // Near-rectilinear vertical fall: falls straight back below current sub-point
    const vr = dotVec3(posEci, velEci) / r;
    const gLocal = MU_EARTH / (r * r);
    const alt = Math.max(0, r - EARTH_RADIUS_M);
    const tGo = Math.max(1, (vr + Math.sqrt(Math.max(0, vr * vr + 2 * gLocal * alt))) / gLocal);
    const llaNow = eciToLla(posEci, simTimeS);
    const impactTimeS = simTimeS + tGo;
    // Surface rotates under vertical trajectory
    const lonImpact = llaNow.lonDeg - (OMEGA_EARTH * tGo) / DEG_TO_RAD;
    const normLon = ((((lonImpact + 180) % 360) + 360) % 360) - 180;
    const impactEci = llaToEci({ latDeg: llaNow.latDeg, lonDeg: normLon, altM: 0 }, impactTimeS);
    return {
      latDeg: llaNow.latDeg,
      lonDeg: normLon,
      impactEciAtImpact: impactEci,
      timeToImpactS: tGo,
      impactTimeS,
    };
  }

  // Eccentricity vector e = (v x h) / mu - r / |r|
  const vxh = crossVec3(velEci, h);
  const eVec = vec3(
    vxh.x / MU_EARTH - posEci.x / r,
    vxh.y / MU_EARTH - posEci.y / r,
    vxh.z / MU_EARTH - posEci.z / r,
  );
  const e = lengthVec3(eVec);
  if (e < 1e-6 || e >= 0.9999) return null;

  const p = (hMag * hMag) / MU_EARTH;
  const rPerigee = a * (1 - e);
  const rApogee = a * (1 + e);

  // Orbit must intersect Earth's surface (perigee < R_E and apogee > R_E)
  if (rPerigee >= EARTH_RADIUS_M || rApogee <= EARTH_RADIUS_M) return null;

  // Orthonormal perifocal basis (P_hat along eccentricity, Q_hat in orbital plane)
  const pHat = normalizeVec3(eVec);
  const hHat = normalizeVec3(h);
  const qHat = normalizeVec3(crossVec3(hHat, pHat));

  // Current true anomaly nu_now in [0, 2*pi)
  const cosNuNow = clamp(dotVec3(posEci, pHat) / r, -1, 1);
  const sinNuNow = clamp(dotVec3(posEci, qHat) / r, -1, 1);
  let nuNow = Math.atan2(sinNuNow, cosNuNow);
  if (nuNow < 0) nuNow += 2 * Math.PI;

  // Descending Earth-surface intersection occurs at nu_imp in (pi, 2*pi)
  const cosNuImp = clamp((p / EARTH_RADIUS_M - 1) / e, -1, 1);
  const nuImp = 2 * Math.PI - Math.acos(cosNuImp);

  // If already past descending impact point, no valid future impact
  if (nuNow >= nuImp && r <= EARTH_RADIUS_M + 1000) return null;

  // Convert true anomalies to eccentric anomalies E in [0, 2*pi)
  const trueToEccentric = (nu: number): number => {
    const cosE = clamp((e + Math.cos(nu)) / (1 + e * Math.cos(nu)), -1, 1);
    const sinE = (Math.sqrt(1 - e * e) * Math.sin(nu)) / (1 + e * Math.cos(nu));
    let E = Math.atan2(sinE, cosE);
    if (E < 0) E += 2 * Math.PI;
    return E;
  };

  const eNow = trueToEccentric(nuNow);
  const eImp = trueToEccentric(nuImp);

  const mNow = eNow - e * Math.sin(eNow);
  const mImp = eImp - e * Math.sin(eImp);
  let dM = mImp - mNow;
  if (dM < 0) dM += 2 * Math.PI;

  const meanMotion = Math.sqrt(MU_EARTH / (a * a * a));
  const timeToImpactS = dM / meanMotion;
  if (!Number.isFinite(timeToImpactS) || timeToImpactS <= 0 || timeToImpactS > 12_000) {
    return null;
  }

  // Impact point in ECI at t = simTimeS + timeToImpactS
  const sinNuImp = -Math.sqrt(Math.max(0, 1 - cosNuImp * cosNuImp));
  const impactEci = vec3(
    EARTH_RADIUS_M * (cosNuImp * pHat.x + sinNuImp * qHat.x),
    EARTH_RADIUS_M * (cosNuImp * pHat.y + sinNuImp * qHat.y),
    EARTH_RADIUS_M * (cosNuImp * pHat.z + sinNuImp * qHat.z),
  );

  const impactTimeS = simTimeS + timeToImpactS;
  const impactLla = eciToLla(impactEci, impactTimeS);

  return {
    latDeg: impactLla.latDeg,
    lonDeg: impactLla.lonDeg,
    impactEciAtImpact: impactEci,
    timeToImpactS,
    impactTimeS,
  };
}

/**
 * Compute instantaneous missile acceleration in ECI [m/s^2]:
 * - Newtonian gravity a = -mu * r / |r|^3
 * - Boost thrust with gravity-turn pitch profile (60-110 s)
 * - Exponential atmospheric drag below 100 km relative to rotating atmosphere
 * - Optional lateral midcourse maneuver burn
 */
export function computeMissileAcceleration(
  missile: MissileGroundTruth,
  pos: Vec3,
  vel: Vec3,
  simTimeS: number,
  outAccel: MutableVec3,
): void {
  // 1. Newtonian gravity
  newtonianGravityAccel(pos, outAccel);

  const r = lengthVec3(pos);
  const altM = r - EARTH_RADIUS_M;
  const elapsedS = simTimeS - missile.launchTimeS;

  // Instantaneous mass
  let mass = missile.dryMassKg;
  const isBoosting = !missile.isDecoy && elapsedS >= 0 && elapsedS < missile.boostDurationS;
  if (isBoosting) {
    const fracRemaining = 1 - elapsedS / missile.boostDurationS;
    mass = missile.dryMassKg + missile.propellantMassKg * fracRemaining;
  }

  // 2. Exponential atmospheric drag below 100 km
  if (altM < ATMOSPHERE_LIMIT_M) {
    const rho = atmosphericDensity(altM);
    if (rho > 0) {
      // Relative velocity w.r.t. rotating atmosphere: v_rel = v_eci - omega_E x r_eci
      const vRelX = vel.x + OMEGA_EARTH * pos.y;
      const vRelY = vel.y - OMEGA_EARTH * pos.x;
      const vRelZ = vel.z;
      const vRelMag = Math.sqrt(vRelX * vRelX + vRelY * vRelY + vRelZ * vRelZ);
      if (vRelMag > 1e-6) {
        const dragFactor = (-0.5 * rho * missile.dragAreaCdA * vRelMag) / mass;
        outAccel.x += dragFactor * vRelX;
        outAccel.y += dragFactor * vRelY;
        outAccel.z += dragFactor * vRelZ;
      }
    }
  }

  // 3. Boost thrust with smooth gravity-turn pitch profile
  if (isBoosting) {
    const tau = clamp(elapsedS / missile.boostDurationS, 0, 1);

    // Local vertical unit vector
    const invR = 1 / Math.max(r, 1);
    const upX = pos.x * invR;
    const upY = pos.y * invR;
    const upZ = pos.z * invR;

    // Project launch azimuth plane vector orthogonal to local vertical for downrange tangent
    const az = missile.launchAzimuthEci;
    const dotUpAz = upX * az.x + upY * az.y + upZ * az.z;
    let drX = az.x - dotUpAz * upX;
    let drY = az.y - dotUpAz * upY;
    let drZ = az.z - dotUpAz * upZ;
    const drLen = Math.sqrt(drX * drX + drY * drY + drZ * drZ);
    if (drLen > 1e-9) {
      drX /= drLen;
      drY /= drLen;
      drZ /= drLen;
    }

    // Gravity-turn pitch angle gamma (above local horizon):
    // Vertical rise during first 8% of burn, then smooth convex pitch-over to burnout gamma
    let pitchRad = Math.PI * 0.5;
    if (tau > 0.08) {
      const s = (tau - 0.08) / 0.92;
      // Smooth gravity turn curve (fast early pitchover through lower atmosphere, settling to gamma_bo)
      const turnProg = Math.pow(s, 0.72);
      pitchRad = Math.PI * 0.5 * (1 - turnProg) + missile.burnoutFlightPathRad * turnProg;
    }

    const sinP = Math.sin(pitchRad);
    const cosP = Math.cos(pitchRad);
    let tx = sinP * upX + cosP * drX;
    let ty = sinP * upY + cosP * drY;
    let tz = sinP * upZ + cosP * drZ;

    // Realistic solid-booster stage burnout g-limit (~12g max)
    const rawAccel = missile.thrustN / mass;
    const thrustAccel = Math.min(rawAccel, 120.0);
    const tNorm = Math.sqrt(tx * tx + ty * ty + tz * tz);
    if (tNorm > 1e-9) {
      tx /= tNorm;
      ty /= tNorm;
      tz /= tNorm;
    }

    outAccel.x += tx * thrustAccel;
    outAccel.y += ty * thrustAccel;
    outAccel.z += tz * thrustAccel;
  }

  // 4. Optional midcourse lateral maneuver burn (post-burnout)
  if (
    !missile.isDecoy &&
    missile.enableManeuver &&
    elapsedS >= missile.maneuverStartS &&
    elapsedS < missile.maneuverStartS + missile.maneuverDurationS
  ) {
    outAccel.x += missile.maneuverAxisEci.x * missile.maneuverAccelMps2;
    outAccel.y += missile.maneuverAxisEci.y * missile.maneuverAccelMps2;
    outAccel.z += missile.maneuverAxisEci.z * missile.maneuverAccelMps2;
  }
}

/**
 * Calibrate boost thrust N via fast boost-phase shooting so that the resulting
 * suborbital ballistic trajectory reaches the desired target range (2,000 - 9,000 km)
 * after realistic gravity, atmospheric drag, and Earth rotation losses.
 */
function calibrateThrustForRange(
  prototype: MissileGroundTruth,
  desiredRangeM: number,
  simTimeS: number,
): number {
  const theta = desiredRangeM / EARTH_RADIUS_M;
  const sinHalf = Math.sin(theta * 0.5);
  // Minimum-energy burnout speed for target great-circle angle
  const targetSpeedBo = Math.sqrt((MU_EARTH / EARTH_RADIUS_M) * ((2 * sinHalf) / (1 + sinHalf)));
  // Compensate slightly (~1.2%) for terminal reentry drag below 100 km
  const vacuumTargetRangeM = desiredRangeM * 1.012;

  // Fast coarse boost rollout evaluator returning burnout speed & predicted range
  const evaluateThrust = (thrustN: number): { rangeM: number; apogeeM: number; speedMps: number } => {
    const pos = { ...prototype.position };
    const vel = { ...prototype.velocity };
    const probe: MissileGroundTruth = { ...prototype, thrustN };
    const dt = 0.5;
    const steps = Math.ceil(prototype.boostDurationS / dt);
    let t = simTimeS;

    for (let i = 0; i < steps; i++) {
      const stepDt = Math.min(dt, simTimeS + prototype.boostDurationS - t);
      if (stepDt <= 0) break;
      stepRk4(
        pos,
        vel,
        t,
        stepDt,
        (p, v, time, out) => computeMissileAcceleration(probe, p, v, time, out),
        CALIBRATION_SCRATCH,
      );
      t += stepDt;
    }

    const pred = predictBallisticImpact(pos, vel, t);
    const speedMps = lengthVec3(vel);
    const rBo = lengthVec3(pos);
    const energy = 0.5 * speedMps * speedMps - MU_EARTH / rBo;
    const a = energy < 0 ? -MU_EARTH / (2 * energy) : 1e12;
    const apogeeM = a > 0 ? Math.max(0, 2 * a - EARTH_RADIUS_M - EARTH_RADIUS_M) : 1e12;

    if (!pred) {
      return {
        rangeM: speedMps > targetSpeedBo ? 20_000_000 : 0,
        apogeeM,
        speedMps,
      };
    }

    const rangeM = greatCircleDistanceM(
      prototype.launchLla.latDeg,
      prototype.launchLla.lonDeg,
      pred.latDeg,
      pred.lonDeg,
    );
    return { rangeM, apogeeM, speedMps };
  };

  // Bisection on thrustN
  let low = 120_000;
  let high = 3_800_000;
  let bestThrust = 850_000;

  for (let iter = 0; iter < 14; iter++) {
    const mid = 0.5 * (low + high);
    const res = evaluateThrust(mid);
    bestThrust = mid;
    if (res.rangeM < vacuumTargetRangeM) {
      low = mid;
    } else {
      high = mid;
    }
  }

  return bestThrust;
}

/**
 * Create a new ground-launched ballistic missile initialized at surface altitude
 * with Earth's local rotational velocity v_rot = omega_E x r.
 */
export function createBallisticMissile(
  id: string,
  simTimeS: number,
  options: MissileLaunchOptions,
): MissileGroundTruth {
  const launchLla = {
    latDeg: options.launchLatDeg,
    lonDeg: options.launchLonDeg,
    altKm: 0.01,
    altM: 10,
  };
  const targetLla = {
    latDeg: options.targetLatDeg,
    lonDeg: options.targetLonDeg,
    altKm: 0,
    altM: 0,
  };

  const rangeM = clamp(
    greatCircleDistanceM(launchLla.latDeg, launchLla.lonDeg, targetLla.latDeg, targetLla.lonDeg),
    1_500_000,
    11_000_000,
  );
  const theta = rangeM / EARTH_RADIUS_M;

  // Realistic boost duration 60..110 s scaled by range
  const defaultBoostS = clamp(62 + ((rangeM - 2_000_000) / 7_000_000) * 46, 60, 110);
  const boostDurationS = clamp(options.boostDurationS ?? defaultBoostS, 60, 110);

  // Optimal burnout flight path angle slightly lofted for clean orbital sensor geometry
  const burnoutFlightPathRad = clamp(Math.PI * 0.25 - theta * 0.23, 22 * DEG_TO_RAD, 44 * DEG_TO_RAD);

  // Estimate flight time for Earth-rotation lead correction on launch azimuth
  const estFlightS = 550 + (rangeM / 9_000_000) * 1250;
  const rLaunchEci = llaToEci(launchLla, simTimeS);
  const rTargetFutureEci = llaToEci(targetLla, simTimeS + estFlightS);

  // Launch azimuth unit tangent in ECI pointing toward target's future inertial position
  const upLaunch = normalizeVec3(rLaunchEci);
  const rawToTarget = vec3(
    rTargetFutureEci.x - rLaunchEci.x,
    rTargetFutureEci.y - rLaunchEci.y,
    rTargetFutureEci.z - rLaunchEci.z,
  );
  const projUp = dotVec3(rawToTarget, upLaunch);
  const launchAzimuthEci = normalizeVec3(
    vec3(
      rawToTarget.x - projUp * upLaunch.x,
      rawToTarget.y - projUp * upLaunch.y,
      rawToTarget.z - projUp * upLaunch.z,
    ),
  );

  // Cross-track lateral maneuver axis perpendicular to launch trajectory plane
  const maneuverAxisEci = normalizeVec3(crossVec3(upLaunch, launchAzimuthEci));

  // Initial velocity = local Earth surface rotational velocity v_rot = omega_E x r
  const vInitEci = earthSurfaceVelocityEci(rLaunchEci);

  const dryMassKg = 2_400;
  const propellantMassKg = 24_000;

  const missile: MissileGroundTruth = {
    id,
    isDecoy: false,
    launchTimeS: simTimeS,
    boostDurationS,
    launchLla,
    intendedTargetLla: targetLla,
    enableManeuver: options.enableManeuver ?? false,
    enableDecoys: options.enableDecoys ?? false,
    maneuverStartS: boostDurationS + 38,
    maneuverDurationS: 22,
    maneuverAxisEci,
    maneuverAccelMps2: 24.0, // ~528 m/s cross-track midcourse divert
    decoyDeployTimeS: boostDurationS + 16,
    decoysDeployed: false,
    dryMassKg,
    propellantMassKg,
    thrustN: 800_000,
    dragAreaCdA: 0.24,
    burnoutFlightPathRad,
    launchAzimuthEci,
    phase: 'BOOST',
    position: { ...rLaunchEci },
    velocity: { ...vInitEci },
    massKg: dryMassKg + propellantMassKg,
    predictedImpact: null,
    impactTimeS: null,
    impactLla: null,
    trailEci: [{ ...rLaunchEci }],
  };

  // Calibrate thrust precisely for desired great-circle range
  const calibratedThrust = calibrateThrustForRange(missile, rangeM, simTimeS);
  (missile as { thrustN: number }).thrustN = calibratedThrust;

  return missile;
}

/**
 * Create 2 lightweight decoy objects ejected from a parent missile after burnout.
 * Decoys have small separation impulses (~20-30 m/s) and high drag area-to-mass ratio,
 * traveling alongside the warhead in midcourse vacuum before separating on reentry.
 */
export function createDecoysFromMissile(
  parent: MissileGroundTruth,
  simTimeS: number,
  decoyIds: [string, string],
): MissileGroundTruth[] {
  const up = normalizeVec3(parent.position);
  const velDir = normalizeVec3(parent.velocity);
  const cross = normalizeVec3(crossVec3(up, velDir));
  const inPlaneNormal = normalizeVec3(crossVec3(velDir, cross));

  const impulses: Vec3[] = [
    vec3(
      cross.x * 26 + inPlaneNormal.x * 12,
      cross.y * 26 + inPlaneNormal.y * 12,
      cross.z * 26 + inPlaneNormal.z * 12,
    ),
    vec3(
      -cross.x * 24 + inPlaneNormal.x * 15,
      -cross.y * 24 + inPlaneNormal.y * 15,
      -cross.z * 24 + inPlaneNormal.z * 15,
    ),
  ];

  return impulses.map((dv, idx) => {
    const pos = { ...parent.position };
    const vel = {
      x: parent.velocity.x + dv.x,
      y: parent.velocity.y + dv.y,
      z: parent.velocity.z + dv.z,
    };
    const decoy: MissileGroundTruth = {
      id: decoyIds[idx],
      isDecoy: true,
      parentId: parent.id,
      launchTimeS: parent.launchTimeS,
      boostDurationS: 0,
      launchLla: parent.launchLla,
      intendedTargetLla: parent.intendedTargetLla,
      enableManeuver: false,
      enableDecoys: false,
      maneuverStartS: 0,
      maneuverDurationS: 0,
      maneuverAxisEci: vec3(),
      maneuverAccelMps2: 0,
      decoyDeployTimeS: 0,
      decoysDeployed: true,
      dryMassKg: 35, // Lightweight mylar/replica balloon decoy
      propellantMassKg: 0,
      thrustN: 0,
      dragAreaCdA: 1.4, // ~400x higher CdA/m -> rapid atmospheric filtering on reentry
      burnoutFlightPathRad: parent.burnoutFlightPathRad,
      launchAzimuthEci: parent.launchAzimuthEci,
      phase: 'MIDCOURSE',
      position: pos,
      velocity: vel,
      massKg: 35,
      predictedImpact: predictBallisticImpact(pos, vel, simTimeS),
      impactTimeS: null,
      impactLla: null,
      trailEci: [{ ...pos }],
    };
    return decoy;
  });
}

/**
 * Propagate a single ballistic missile/decoy by dtS using the shared RK4 integrator.
 * Returns true if the missile impacted the Earth surface during this step.
 */
export function stepMissileRk4(
  missile: MissileGroundTruth,
  simTimeS: number,
  dtS: number,
): boolean {
  if (missile.phase === 'IMPACTED') return false;

  const prevX = missile.position.x;
  const prevY = missile.position.y;
  const prevZ = missile.position.z;
  const prevAltM = Math.sqrt(prevX * prevX + prevY * prevY + prevZ * prevZ) - EARTH_RADIUS_M;

  stepRk4(
    missile.position,
    missile.velocity,
    simTimeS,
    dtS,
    (p, v, t, out) => computeMissileAcceleration(missile, p, v, t, out),
    MISSILE_SCRATCH,
  );

  const nextTimeS = simTimeS + dtS;
  const elapsedS = nextTimeS - missile.launchTimeS;
  const r = lengthVec3(missile.position);
  const altM = r - EARTH_RADIUS_M;

  // Update mass & phase
  if (!missile.isDecoy && elapsedS < missile.boostDurationS) {
    const fracRemaining = clamp(1 - elapsedS / missile.boostDurationS, 0, 1);
    missile.massKg = missile.dryMassKg + missile.propellantMassKg * fracRemaining;
    missile.phase = 'BOOST';
  } else {
    missile.massKg = missile.dryMassKg;
    if (
      !missile.isDecoy &&
      missile.enableManeuver &&
      elapsedS >= missile.maneuverStartS &&
      elapsedS < missile.maneuverStartS + missile.maneuverDurationS
    ) {
      missile.phase = 'MANEUVER';
    } else if (altM < ATMOSPHERE_LIMIT_M && elapsedS > missile.boostDurationS + 5) {
      missile.phase = 'REENTRY';
    } else {
      missile.phase = 'MIDCOURSE';
    }
  }

  // Clean surface termination when alt < 0 m (after leaving launch pad)
  if (altM < 0 && elapsedS > 5) {
    // Linearly interpolate exact surface crossing |r| = R_E
    const denom = prevAltM - altM;
    const alpha = denom > 1e-6 ? clamp(prevAltM / denom, 0, 1) : 1;
    const ix = prevX + (missile.position.x - prevX) * alpha;
    const iy = prevY + (missile.position.y - prevY) * alpha;
    const iz = prevZ + (missile.position.z - prevZ) * alpha;
    const iLen = Math.sqrt(ix * ix + iy * iy + iz * iz);
    if (iLen > 1) {
      const scale = EARTH_RADIUS_M / iLen;
      missile.position.x = ix * scale;
      missile.position.y = iy * scale;
      missile.position.z = iz * scale;
    }
    missile.velocity.x = 0;
    missile.velocity.y = 0;
    missile.velocity.z = 0;
    missile.phase = 'IMPACTED';
    missile.impactTimeS = simTimeS + dtS * alpha;
    missile.impactLla = eciToLla(missile.position, missile.impactTimeS);
    missile.predictedImpact = null;
    return true;
  }

  return false;
}

/** Generate a random realistic missile launch & distant target 2,000 - 9,000 km away. */
export function generateRandomLaunchOptions(
  rng: Rng,
  enableManeuver: boolean,
  enableDecoys: boolean,
): MissileLaunchOptions {
  const regionIdx = Math.floor(rng.next() * RANDOM_LAUNCH_REGIONS.length);
  const [baseLat, baseLon] = RANDOM_LAUNCH_REGIONS[regionIdx];
  const launchLatDeg = clamp(baseLat + rng.range(-4, 4), -60, 68);
  const launchLonDeg = ((((baseLon + rng.range(-5, 5) + 180) % 360) + 360) % 360) - 180;

  const targetRangeM = rng.range(2_500_000, 8_500_000);
  const azimuthRad = rng.range(0, Math.PI * 2);
  const target = destinationPointLla(launchLatDeg, launchLonDeg, azimuthRad, targetRangeM);

  return {
    launchLatDeg,
    launchLonDeg,
    targetLatDeg: target.latDeg,
    targetLonDeg: target.lonDeg,
    enableManeuver,
    enableDecoys,
  };
}

/** Generate a launch from a user-clicked globe coordinate toward a random point 2,000 - 9,000 km away. */
export function generateClickLaunchOptions(
  launchLatDeg: number,
  launchLonDeg: number,
  rng: Rng,
  enableManeuver: boolean,
  enableDecoys: boolean,
): MissileLaunchOptions {
  const targetRangeM = rng.range(2_200_000, 8_800_000);
  const azimuthRad = rng.range(0, Math.PI * 2);
  const target = destinationPointLla(launchLatDeg, launchLonDeg, azimuthRad, targetRangeM);

  return {
    launchLatDeg,
    launchLonDeg,
    targetLatDeg: target.latDeg,
    targetLonDeg: target.lonDeg,
    enableManeuver,
    enableDecoys,
  };
}
