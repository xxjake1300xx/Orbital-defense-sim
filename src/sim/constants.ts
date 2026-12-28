/**
 * Physical and simulation constants in strict SI units (meters, seconds, kilograms, radians).
 * Coordinate system: Earth-Centered Inertial (ECI), right-handed, Z-up (+Z = North Pole,
 * +X = Prime Meridian at simulation epoch t = 0).
 *
 * Earth Datum: Spherical Earth model of radius R_E = 6,371,000 m so that geodetic/geocentric
 * altitude, missile launch/impact termination (alt < 0), ray-sphere limb occlusion, and
 * 3D globe geometry are mutually exact.
 */

/** Mean spherical Earth radius [m]. */
export const EARTH_RADIUS_M = 6_371_000;

/** Earth standard gravitational parameter mu = G * M_E [m^3 / s^2]. */
export const MU_EARTH = 3.986004418e14;

/** Earth sidereal angular rotation rate omega_E [rad / s]. */
export const OMEGA_EARTH = 7.2921159e-5;

/** Speed of light in vacuum [m / s]. */
export const SPEED_OF_LIGHT_MPS = 299_792_458;

/** Atmospheric limb occlusion margin above Earth surface [m] (20 km). */
export const EARTH_OCCLUSION_MARGIN_M = 20_000;

/** Effective occlusion sphere radius R_E + 20 km [m]. */
export const EARTH_OCCLUSION_RADIUS_M = EARTH_RADIUS_M + EARTH_OCCLUSION_MARGIN_M;

/** Upper altitude cutoff for exponential atmospheric drag [m] (100 km). */
export const ATMOSPHERE_LIMIT_M = 100_000;

/** Sea-level standard atmospheric density rho_0 [kg / m^3]. */
export const SEA_LEVEL_DENSITY_KG_M3 = 1.225;

/** Exponential atmosphere scale height H [m]. */
export const ATMOSPHERE_SCALE_HEIGHT_M = 8_500;

/** Fixed physics RK4 integration substep [s]. */
export const FIXED_PHYSICS_DT_S = 0.25;

/** Degrees to radians conversion factor. */
export const DEG_TO_RAD = Math.PI / 180;

/** Radians to degrees conversion factor. */
export const RAD_TO_DEG = 180 / Math.PI;

/** Default Walker Delta 10/5/1 constellation parameters. */
export const DEFAULT_CONSTELLATION_CONFIG = {
  satelliteCount: 10,
  planes: 5,
  phasing: 1,
  inclinationDeg: 60,
  altitudeKm: 3_000,
} as const;

/** Sensor & OISL defaults. */
export const DEFAULT_SENSOR_SIGMA_RAD = 0.0008;
export const DEFAULT_MAX_SENSOR_RANGE_M = 15_500_000; // 15,500 km horizon-limited IR detection
export const DEFAULT_SENSOR_MIN_ELEVATION_RAD = 0.0; // local horizon mask for low-altitude boost targets
export const DEFAULT_OISL_MAX_RANGE_M = 12_500_000; // 12,500 km optical inter-satellite link range
export const DEFAULT_OISL_RELAY_MS = 2.0; // optical-electrical-optical switching latency per hop [ms]
export const DEFAULT_SENSOR_UPDATE_INTERVAL_S = 0.25; // 4 Hz stereo IR focal-plane cadence

/** Simulation bounds for UI sliders. */
export const DEFAULT_TIME_DILATION = 10;
export const MIN_TIME_DILATION = 0.1;
export const MAX_TIME_DILATION = 50;
export const MIN_SATELLITE_COUNT = 6;
export const MAX_SATELLITE_COUNT = 24;
export const MIN_ALTITUDE_KM = 500;
export const MAX_ALTITUDE_KM = 4_000;
