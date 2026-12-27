import {
  DEG_TO_RAD,
  EARTH_RADIUS_M,
  OMEGA_EARTH,
  RAD_TO_DEG,
} from './constants.ts';
import type { GeodeticLla, MutableVec3, Vec3 } from './interfaces.ts';
import { clamp, vec3 } from './math.ts';

/**
 * Exact coordinate transformations between:
 * - ECI  (Earth-Centered Inertial, right-handed Z-up, SI meters)
 * - ECEF (Earth-Centered Earth-Fixed, rotating at omega_E about +Z, SI meters)
 * - LLA  (Latitude [deg], Longitude [deg], Altitude [km & m] on spherical Earth R_E)
 *
 * At simulation epoch t = 0, GMST theta_G = 0 so ECI and ECEF coincide.
 * At time t, Earth has rotated eastward by theta = omega_E * t:
 *   r_ECI  = R_z(+theta) * r_ECEF
 *   r_ECEF = R_z(-theta) * r_ECI
 */

export function gmstAngleRad(simTimeS: number): number {
  return OMEGA_EARTH * simTimeS;
}

/** Convert ECI position vector [m] to ECEF [m] at simulation time t [s]. */
export function eciToEcef(rEci: Vec3, simTimeS: number, out: MutableVec3 = vec3()): MutableVec3 {
  const theta = OMEGA_EARTH * simTimeS;
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  const x = rEci.x;
  const y = rEci.y;
  out.x = c * x + s * y;
  out.y = -s * x + c * y;
  out.z = rEci.z;
  return out;
}

/** Convert ECEF position vector [m] to ECI [m] at simulation time t [s]. */
export function ecefToEci(rEcef: Vec3, simTimeS: number, out: MutableVec3 = vec3()): MutableVec3 {
  const theta = OMEGA_EARTH * simTimeS;
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  const x = rEcef.x;
  const y = rEcef.y;
  out.x = c * x - s * y;
  out.y = s * x + c * y;
  out.z = rEcef.z;
  return out;
}

/** Normalize longitude to [-180, +180] degrees (preserving +180/-180 cleanly). */
export function normalizeLonDeg(lonDeg: number): number {
  let wrapped = ((lonDeg + 180) % 360 + 360) % 360 - 180;
  // Preserve +180 when input is exactly +180 (mod 360)
  if (wrapped === -180 && lonDeg > 0) {
    wrapped = 180;
  }
  return wrapped === 0 ? 0 : wrapped;
}

/** Convert ECEF position vector [m] to Geodetic LLA (deg, km, m). */
export function ecefToLla(rEcef: Vec3): GeodeticLla {
  const x = rEcef.x;
  const y = rEcef.y;
  const z = rEcef.z;
  const r = Math.sqrt(x * x + y * y + z * z);
  const rho = Math.sqrt(x * x + y * y);

  const altM = r - EARTH_RADIUS_M;
  const altKm = altM * 1e-3;

  if (r < 1e-9) {
    return { latDeg: 0, lonDeg: 0, altKm, altM };
  }

  const latDeg = Math.atan2(z, rho) * RAD_TO_DEG;
  // At exact poles (rho ~ 0), longitude is degenerate; define as 0 deg.
  const lonDeg = rho < 1e-9 ? 0 : Math.atan2(y, x) * RAD_TO_DEG;

  return {
    latDeg,
    lonDeg: lonDeg === 0 ? 0 : lonDeg,
    altKm,
    altM,
  };
}

/** Convert Geodetic LLA to ECEF position vector [m]. Accepts altKm or altM. */
export function llaToEcef(
  lla: { latDeg: number; lonDeg: number; altKm?: number; altM?: number },
  out: MutableVec3 = vec3(),
): MutableVec3 {
  const latRad = lla.latDeg * DEG_TO_RAD;
  const lonRad = lla.lonDeg * DEG_TO_RAD;
  const altM = lla.altM !== undefined ? lla.altM : (lla.altKm ?? 0) * 1000;
  const r = EARTH_RADIUS_M + altM;

  const cosLat = Math.cos(latRad);
  out.x = r * cosLat * Math.cos(lonRad);
  out.y = r * cosLat * Math.sin(lonRad);
  out.z = r * Math.sin(latRad);
  return out;
}

/** Convert ECI position vector [m] directly to Geodetic LLA at simTimeS [s]. */
export function eciToLla(rEci: Vec3, simTimeS: number): GeodeticLla {
  const ecef = eciToEcef(rEci, simTimeS);
  return ecefToLla(ecef);
}

/** Convert Geodetic LLA directly to ECI position vector [m] at simTimeS [s]. */
export function llaToEci(
  lla: { latDeg: number; lonDeg: number; altKm?: number; altM?: number },
  simTimeS: number,
  out: MutableVec3 = vec3(),
): MutableVec3 {
  const ecef = llaToEcef(lla, out);
  return ecefToEci(ecef, simTimeS, out);
}

/**
 * Compute inertial velocity of a point rotating rigidly with Earth:
 *   v_rot = omega_E x r_ECI = (-omega_E * r_y, +omega_E * r_x, 0) [m/s].
 */
export function earthSurfaceVelocityEci(rEci: Vec3, out: MutableVec3 = vec3()): MutableVec3 {
  out.x = -OMEGA_EARTH * rEci.y;
  out.y = OMEGA_EARTH * rEci.x;
  out.z = 0;
  return out;
}

/** Compute spherical Earth great-circle distance [m] between two lat/lon coordinates. */
export function greatCircleDistanceM(
  lat1Deg: number,
  lon1Deg: number,
  lat2Deg: number,
  lon2Deg: number,
): number {
  const phi1 = lat1Deg * DEG_TO_RAD;
  const phi2 = lat2Deg * DEG_TO_RAD;
  const dPhi = (lat2Deg - lat1Deg) * DEG_TO_RAD;
  const dLambda = (lon2Deg - lon1Deg) * DEG_TO_RAD;

  const sinDPhi = Math.sin(dPhi * 0.5);
  const sinDLambda = Math.sin(dLambda * 0.5);
  const a = sinDPhi * sinDPhi + Math.cos(phi1) * Math.cos(phi2) * sinDLambda * sinDLambda;
  const c = 2 * Math.atan2(Math.sqrt(clamp(a, 0, 1)), Math.sqrt(clamp(1 - a, 0, 1)));
  return EARTH_RADIUS_M * c;
}

/**
 * Compute destination point on spherical Earth given start lat/lon [deg],
 * initial forward azimuth [rad] (clockwise from North), and surface distance [m].
 */
export function destinationPointLla(
  latDeg: number,
  lonDeg: number,
  azimuthRad: number,
  distanceM: number,
): GeodeticLla {
  const phi1 = latDeg * DEG_TO_RAD;
  const lambda1 = lonDeg * DEG_TO_RAD;
  const delta = distanceM / EARTH_RADIUS_M;

  const sinPhi1 = Math.sin(phi1);
  const cosPhi1 = Math.cos(phi1);
  const sinDelta = Math.sin(delta);
  const cosDelta = Math.cos(delta);

  const sinPhi2 = clamp(sinPhi1 * cosDelta + cosPhi1 * sinDelta * Math.cos(azimuthRad), -1, 1);
  const phi2 = Math.asin(sinPhi2);
  const y = Math.sin(azimuthRad) * sinDelta * cosPhi1;
  const x = cosDelta - sinPhi1 * sinPhi2;
  const lambda2 = lambda1 + Math.atan2(y, x);

  return {
    latDeg: phi2 * RAD_TO_DEG,
    lonDeg: normalizeLonDeg(lambda2 * RAD_TO_DEG),
    altKm: 0,
    altM: 0,
  };
}

/** Compute initial forward great-circle azimuth [rad] clockwise from North. */
export function initialBearingRad(
  lat1Deg: number,
  lon1Deg: number,
  lat2Deg: number,
  lon2Deg: number,
): number {
  const phi1 = lat1Deg * DEG_TO_RAD;
  const phi2 = lat2Deg * DEG_TO_RAD;
  const dLambda = (lon2Deg - lon1Deg) * DEG_TO_RAD;

  const y = Math.sin(dLambda) * Math.cos(phi2);
  const x = Math.cos(phi1) * Math.sin(phi2) - Math.sin(phi1) * Math.cos(phi2) * Math.cos(dLambda);
  return Math.atan2(y, x);
}
