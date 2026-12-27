import { MU_EARTH } from './constants.ts';
import type { MutableVec3, Vec3 } from './interfaces.ts';
import { crossVec3, lengthSqVec3, lengthVec3, vec3 } from './math.ts';

/**
 * Fixed-timestep 4th-order Runge-Kutta (RK4) integrator for 3D orbital and ballistic dynamics.
 * Pre-allocates reusable scratch vectors to avoid per-step garbage collection pressure.
 */

export type AccelerationFn = (
  pos: Vec3,
  vel: Vec3,
  t: number,
  outAccel: MutableVec3,
) => void;

/**
 * Pure two-body Newtonian central gravity:
 *   a(r) = -mu * r / |r|^3
 */
export function newtonianGravityAccel(pos: Vec3, outAccel: MutableVec3): void {
  const r2 = pos.x * pos.x + pos.y * pos.y + pos.z * pos.z;
  const r = Math.sqrt(r2);
  if (r < 1) {
    outAccel.x = 0;
    outAccel.y = 0;
    outAccel.z = 0;
    return;
  }
  const factor = -MU_EARTH / (r2 * r);
  outAccel.x = pos.x * factor;
  outAccel.y = pos.y * factor;
  outAccel.z = pos.z * factor;
}

export interface Rk4Scratch {
  k1v: MutableVec3;
  k1a: MutableVec3;
  k2v: MutableVec3;
  k2a: MutableVec3;
  k3v: MutableVec3;
  k3a: MutableVec3;
  k4v: MutableVec3;
  k4a: MutableVec3;
  tmpPos: MutableVec3;
  tmpVel: MutableVec3;
}

export function createRk4Scratch(): Rk4Scratch {
  return {
    k1v: vec3(),
    k1a: vec3(),
    k2v: vec3(),
    k2a: vec3(),
    k3v: vec3(),
    k3a: vec3(),
    k4v: vec3(),
    k4a: vec3(),
    tmpPos: vec3(),
    tmpVel: vec3(),
  };
}

const DEFAULT_SCRATCH = createRk4Scratch();

/**
 * Advance (pos, vel) in-place by dt [s] using classical 4th-order Runge-Kutta.
 */
export function stepRk4(
  pos: MutableVec3,
  vel: MutableVec3,
  t: number,
  dt: number,
  accelFn: AccelerationFn,
  scratch: Rk4Scratch = DEFAULT_SCRATCH,
): void {
  const halfDt = 0.5 * dt;
  const sixthDt = dt / 6;

  // Stage 1
  scratch.k1v.x = vel.x;
  scratch.k1v.y = vel.y;
  scratch.k1v.z = vel.z;
  accelFn(pos, vel, t, scratch.k1a);

  // Stage 2
  scratch.tmpPos.x = pos.x + scratch.k1v.x * halfDt;
  scratch.tmpPos.y = pos.y + scratch.k1v.y * halfDt;
  scratch.tmpPos.z = pos.z + scratch.k1v.z * halfDt;
  scratch.tmpVel.x = vel.x + scratch.k1a.x * halfDt;
  scratch.tmpVel.y = vel.y + scratch.k1a.y * halfDt;
  scratch.tmpVel.z = vel.z + scratch.k1a.z * halfDt;
  scratch.k2v.x = scratch.tmpVel.x;
  scratch.k2v.y = scratch.tmpVel.y;
  scratch.k2v.z = scratch.tmpVel.z;
  accelFn(scratch.tmpPos, scratch.tmpVel, t + halfDt, scratch.k2a);

  // Stage 3
  scratch.tmpPos.x = pos.x + scratch.k2v.x * halfDt;
  scratch.tmpPos.y = pos.y + scratch.k2v.y * halfDt;
  scratch.tmpPos.z = pos.z + scratch.k2v.z * halfDt;
  scratch.tmpVel.x = vel.x + scratch.k2a.x * halfDt;
  scratch.tmpVel.y = vel.y + scratch.k2a.y * halfDt;
  scratch.tmpVel.z = vel.z + scratch.k2a.z * halfDt;
  scratch.k3v.x = scratch.tmpVel.x;
  scratch.k3v.y = scratch.tmpVel.y;
  scratch.k3v.z = scratch.tmpVel.z;
  accelFn(scratch.tmpPos, scratch.tmpVel, t + halfDt, scratch.k3a);

  // Stage 4
  scratch.tmpPos.x = pos.x + scratch.k3v.x * dt;
  scratch.tmpPos.y = pos.y + scratch.k3v.y * dt;
  scratch.tmpPos.z = pos.z + scratch.k3v.z * dt;
  scratch.tmpVel.x = vel.x + scratch.k3a.x * dt;
  scratch.tmpVel.y = vel.y + scratch.k3a.y * dt;
  scratch.tmpVel.z = vel.z + scratch.k3a.z * dt;
  scratch.k4v.x = scratch.tmpVel.x;
  scratch.k4v.y = scratch.tmpVel.y;
  scratch.k4v.z = scratch.tmpVel.z;
  accelFn(scratch.tmpPos, scratch.tmpVel, t + dt, scratch.k4a);

  // Combine
  pos.x += sixthDt * (scratch.k1v.x + 2 * scratch.k2v.x + 2 * scratch.k3v.x + scratch.k4v.x);
  pos.y += sixthDt * (scratch.k1v.y + 2 * scratch.k2v.y + 2 * scratch.k3v.y + scratch.k4v.y);
  pos.z += sixthDt * (scratch.k1v.z + 2 * scratch.k2v.z + 2 * scratch.k3v.z + scratch.k4v.z);

  vel.x += sixthDt * (scratch.k1a.x + 2 * scratch.k2a.x + 2 * scratch.k3a.x + scratch.k4a.x);
  vel.y += sixthDt * (scratch.k1a.y + 2 * scratch.k2a.y + 2 * scratch.k3a.y + scratch.k4a.y);
  vel.z += sixthDt * (scratch.k1a.z + 2 * scratch.k2a.z + 2 * scratch.k3a.z + scratch.k4a.z);
}

const PURE_GRAVITY_ACCEL: AccelerationFn = (pos, _vel, _t, out) => {
  newtonianGravityAccel(pos, out);
};

/** Advance a pure Newtonian orbit (pos, vel) in-place by dt [s] via RK4. */
export function stepNewtonianGravityRk4(
  pos: MutableVec3,
  vel: MutableVec3,
  dt: number,
  scratch: Rk4Scratch = DEFAULT_SCRATCH,
): void {
  stepRk4(pos, vel, 0, dt, PURE_GRAVITY_ACCEL, scratch);
}

/**
 * Specific orbital energy epsilon = v^2 / 2 - mu / |r| [J / kg = m^2 / s^2].
 * Conserved in two-body Newtonian motion.
 */
export function specificOrbitalEnergy(pos: Vec3, vel: Vec3): number {
  const v2 = lengthSqVec3(vel);
  const r = lengthVec3(pos);
  return 0.5 * v2 - MU_EARTH / r;
}

/**
 * Specific angular momentum vector h = r x v [m^2 / s].
 * Conserved in two-body Newtonian motion.
 */
export function specificAngularMomentum(pos: Vec3, vel: Vec3, out: MutableVec3 = vec3()): MutableVec3 {
  return crossVec3(pos, vel, out);
}
