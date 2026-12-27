import * as THREE from 'three';
import { OMEGA_EARTH } from '../sim/constants.ts';
import type { MutableVec3, Vec3 } from '../sim/interfaces.ts';

/**
 * ONLY location where ECI (Z-up, meters) converts to Three.js scene coordinates (Y-up, 1 unit = 1,000 km).
 *
 * Right-handed proper rotation SO(3) (det = +1):
 *   Three.x =  ECI.x * 1e-6
 *   Three.y =  ECI.z * 1e-6   (+Y up = North Pole)
 *   Three.z = -ECI.y * 1e-6   (-Z = 90 deg E at epoch t=0; counter-clockwise Earth rotation viewed from +Y)
 *
 * Inverse:
 *   ECI.x =  Three.x * 1e6
 *   ECI.y = -Three.z * 1e6
 *   ECI.z =  Three.y * 1e6
 */

/** 1 Three.js scene unit = 1,000 km = 1,000,000 m. */
export const ECI_TO_SCENE_SCALE = 1e-6;
export const SCENE_TO_ECI_SCALE = 1e6;

/** Convert ECI [m] to Three.js scene coordinates [1000 km], writing into `out` (zero-allocation). */
export function eciToThree(eci: Vec3, out: THREE.Vector3): THREE.Vector3 {
  out.set(
    eci.x * ECI_TO_SCENE_SCALE,
    eci.z * ECI_TO_SCENE_SCALE,
    -eci.y * ECI_TO_SCENE_SCALE,
  );
  return out;
}

/** Convert raw ECI scalars [m] to Three.js scene coordinates, writing into `out`. */
export function eciXYZToThree(
  x: number,
  y: number,
  z: number,
  out: THREE.Vector3,
): THREE.Vector3 {
  out.set(
    x * ECI_TO_SCENE_SCALE,
    z * ECI_TO_SCENE_SCALE,
    -y * ECI_TO_SCENE_SCALE,
  );
  return out;
}

/** Convert Three.js scene coordinates [1000 km] back to ECI [m], writing into `out`. */
export function threeToEci(threeVec: THREE.Vector3, out: MutableVec3): MutableVec3 {
  out.x = threeVec.x * SCENE_TO_ECI_SCALE;
  out.y = -threeVec.z * SCENE_TO_ECI_SCALE;
  out.z = threeVec.y * SCENE_TO_ECI_SCALE;
  return out;
}

/**
 * Three.js rotation.y angle [rad] for the ECEF-fixed Earth mesh group at simTimeS.
 * Matches ECI = R_z(+omega_E * t) * ECEF under the (x, z, -y) frame transform.
 */
export function earthRotationYRad(simTimeS: number): number {
  return OMEGA_EARTH * simTimeS;
}
