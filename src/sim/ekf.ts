import { MU_EARTH } from './constants.ts';
import type { BearingMeasurement, Vec3 } from './interfaces.ts';
import { clamp, maxEigenvalueSym3x3 } from './math.ts';
import { createRk4Scratch, stepNewtonianGravityRk4 } from './rk4.ts';

/**
 * Pure 6-state Extended Kalman Filter [x, y, z, vx, vy, vz] in ECI SI units (meters, m/s).
 *
 * Strictly consumes ONLY noisy satellite bearing measurements (BearingMeasurement).
 * Never imports or reads ground-truth missile states.
 *
 * - Prediction: RK4 Newtonian propagation + linearized gravity-gradient Jacobian STM F
 *   (3rd-order Taylor expansion of exp(A * dt)) + continuous white-noise acceleration Q.
 * - Update: Sequential 2D tangent-plane bearing residual updates with Joseph-form covariance
 *   update P = (I - K H) P (I - K H)^T + K R K^T ensuring symmetric positive-definite (SPD)
 *   numerical stability at all times.
 */

const EKF_RK4_SCRATCH = createRk4Scratch();

export interface EkfInitOptions {
  readonly positionEci: Vec3;
  readonly velocityEci: Vec3;
  readonly initialPosSigmaM: number;
  readonly initialVelSigmaMps: number;
}

export class ExtendedKalmanFilter6State {
  /** State vector [x, y, z, vx, vy, vz] in ECI [m, m/s]. */
  public readonly state = new Float64Array(6);
  /** 6x6 symmetric positive-definite covariance matrix (row-major). */
  public readonly covariance = new Float64Array(36);

  // Pre-allocated 6x6 and 6x2 scratch buffers (zero GC allocation during filter steps)
  private readonly F = new Float64Array(36);
  private readonly FP = new Float64Array(36);
  private readonly Pnext = new Float64Array(36);
  private readonly H = new Float64Array(12); // 2 x 6
  private readonly PHt = new Float64Array(12); // 6 x 2
  private readonly K = new Float64Array(12); // 6 x 2
  private readonly IKH = new Float64Array(36); // 6 x 6
  private readonly tmpPos = { x: 0, y: 0, z: 0 };
  private readonly tmpVel = { x: 0, y: 0, z: 0 };

  private consecutiveHighNis = 0;

  constructor(init: EkfInitOptions) {
    this.state[0] = init.positionEci.x;
    this.state[1] = init.positionEci.y;
    this.state[2] = init.positionEci.z;
    this.state[3] = init.velocityEci.x;
    this.state[4] = init.velocityEci.y;
    this.state[5] = init.velocityEci.z;

    const pVar = Math.max(init.initialPosSigmaM * init.initialPosSigmaM, 1);
    const vVar = Math.max(init.initialVelSigmaMps * init.initialVelSigmaMps, 1);
    this.covariance.fill(0);
    this.covariance[0] = pVar;
    this.covariance[7] = pVar;
    this.covariance[14] = pVar;
    this.covariance[21] = vVar;
    this.covariance[28] = vVar;
    this.covariance[35] = vVar;
  }

  /**
   * Predict state and covariance forward by dtS [s] under Newtonian gravity.
   * @param dtS Time step [s]
   * @param processNoiseAccelDensity White-noise acceleration spectral density q_a [m^2 / s^3]
   */
  public predict(dtS: number, processNoiseAccelDensity = 4.0): void {
    if (dtS <= 0) return;

    // Substep if dtS > 0.5 s so RK4 & linearized STM stay highly accurate
    const substeps = Math.max(1, Math.ceil(dtS / 0.5));
    const h = dtS / substeps;

    for (let s = 0; s < substeps; s++) {
      this.predictSingleStep(h, processNoiseAccelDensity);
    }
  }

  private predictSingleStep(dt: number, qA: number): void {
    const x0 = this.state[0];
    const y0 = this.state[1];
    const z0 = this.state[2];

    this.tmpPos.x = x0;
    this.tmpPos.y = y0;
    this.tmpPos.z = z0;
    this.tmpVel.x = this.state[3];
    this.tmpVel.y = this.state[4];
    this.tmpVel.z = this.state[5];

    // 1. Nonlinear RK4 state propagation under Newtonian gravity
    stepNewtonianGravityRk4(this.tmpPos, this.tmpVel, dt, EKF_RK4_SCRATCH);

    this.state[0] = this.tmpPos.x;
    this.state[1] = this.tmpPos.y;
    this.state[2] = this.tmpPos.z;
    this.state[3] = this.tmpVel.x;
    this.state[4] = this.tmpVel.y;
    this.state[5] = this.tmpVel.z;

    // 2. Gravity-gradient Jacobian G(r) = -(mu / r^3) * (I_3 - 3 r r^T / r^2) evaluated at midpoint
    const mx = 0.5 * (x0 + this.tmpPos.x);
    const my = 0.5 * (y0 + this.tmpPos.y);
    const mz = 0.5 * (z0 + this.tmpPos.z);
    const r2 = Math.max(mx * mx + my * my + mz * mz, 1e6);
    const r = Math.sqrt(r2);
    const r3 = r2 * r;
    const invR2 = 1 / r2;
    const c = -MU_EARTH / r3;

    const g00 = c * (1 - 3 * mx * mx * invR2);
    const g01 = c * (-3 * mx * my * invR2);
    const g02 = c * (-3 * mx * mz * invR2);
    const g11 = c * (1 - 3 * my * my * invR2);
    const g12 = c * (-3 * my * mz * invR2);
    const g22 = c * (1 - 3 * mz * mz * invR2);

    // 3. State transition matrix F = I + A*dt + 0.5*A^2*dt^2 + (1/6)*A^3*dt^3
    const dt2 = dt * dt;
    const halfDt2 = 0.5 * dt2;
    const sixthDt3 = (dt2 * dt) / 6;

    // G^2 symmetric entries for (1/6)*dt^3*G^2 in lower-left block
    const g2_00 = g00 * g00 + g01 * g01 + g02 * g02;
    const g2_01 = g00 * g01 + g01 * g11 + g02 * g12;
    const g2_02 = g00 * g02 + g01 * g12 + g02 * g22;
    const g2_11 = g01 * g01 + g11 * g11 + g12 * g12;
    const g2_12 = g01 * g02 + g11 * g12 + g12 * g22;
    const g2_22 = g02 * g02 + g12 * g12 + g22 * g22;

    const F = this.F;
    F.fill(0);

    // F_pp = I + 0.5 * dt^2 * G
    F[0] = 1 + halfDt2 * g00;
    F[1] = halfDt2 * g01;
    F[2] = halfDt2 * g02;
    F[6] = halfDt2 * g01;
    F[7] = 1 + halfDt2 * g11;
    F[8] = halfDt2 * g12;
    F[12] = halfDt2 * g02;
    F[13] = halfDt2 * g12;
    F[14] = 1 + halfDt2 * g22;

    // F_pv = dt * I + (1/6) * dt^3 * G
    F[3] = dt + sixthDt3 * g00;
    F[4] = sixthDt3 * g01;
    F[5] = sixthDt3 * g02;
    F[9] = sixthDt3 * g01;
    F[10] = dt + sixthDt3 * g11;
    F[11] = sixthDt3 * g12;
    F[15] = sixthDt3 * g02;
    F[16] = sixthDt3 * g12;
    F[17] = dt + sixthDt3 * g22;

    // F_vp = dt * G + (1/6) * dt^3 * G^2
    F[18] = dt * g00 + sixthDt3 * g2_00;
    F[19] = dt * g01 + sixthDt3 * g2_01;
    F[20] = dt * g02 + sixthDt3 * g2_02;
    F[24] = dt * g01 + sixthDt3 * g2_01;
    F[25] = dt * g11 + sixthDt3 * g2_11;
    F[26] = dt * g12 + sixthDt3 * g2_12;
    F[30] = dt * g02 + sixthDt3 * g2_02;
    F[31] = dt * g12 + sixthDt3 * g2_12;
    F[32] = dt * g22 + sixthDt3 * g2_22;

    // F_vv = I + 0.5 * dt^2 * G
    F[21] = F[0];
    F[22] = F[1];
    F[23] = F[2];
    F[27] = F[6];
    F[28] = F[7];
    F[29] = F[8];
    F[33] = F[12];
    F[34] = F[13];
    F[35] = F[14];

    // 4. Covariance propagation: P = F * P * F^T + Q
    const P = this.covariance;
    const FP = this.FP;
    const Pnext = this.Pnext;

    // FP = F * P
    for (let i = 0; i < 6; i++) {
      const i6 = i * 6;
      for (let j = 0; j < 6; j++) {
        let sum = 0;
        for (let k = 0; k < 6; k++) {
          sum += F[i6 + k] * P[k * 6 + j];
        }
        FP[i6 + j] = sum;
      }
    }

    // Pnext = FP * F^T
    for (let i = 0; i < 6; i++) {
      const i6 = i * 6;
      for (let j = 0; j < 6; j++) {
        const j6 = j * 6;
        let sum = 0;
        for (let k = 0; k < 6; k++) {
          sum += FP[i6 + k] * F[j6 + k];
        }
        Pnext[i6 + j] = sum;
      }
    }

    // Add continuous white-noise acceleration process noise Q
    const qPP = (qA * dt2 * dt) / 3;
    const qPV = (qA * dt2) / 2;
    const qVV = qA * dt;

    for (let axis = 0; axis < 3; axis++) {
      Pnext[axis * 6 + axis] += qPP;
      Pnext[axis * 6 + (axis + 3)] += qPV;
      Pnext[(axis + 3) * 6 + axis] += qPV;
      Pnext[(axis + 3) * 6 + (axis + 3)] += qVV;
    }

    // Symmetrize cleanly back into P
    for (let i = 0; i < 6; i++) {
      for (let j = i; j < 6; j++) {
        const sym = 0.5 * (Pnext[i * 6 + j] + Pnext[j * 6 + i]);
        P[i * 6 + j] = sym;
        P[j * 6 + i] = sym;
      }
    }
  }

  /**
   * Sequential bearing measurement update in orthonormal 2D tangent-plane coordinates
   * with Joseph-form covariance update for guaranteed SPD numerical stability.
   *
   * Returns normalized innovation squared (NIS), or -1 if measurement was rejected.
   */
  public updateBearing(measurement: BearingMeasurement): number {
    const pSat = measurement.satellitePosEci;
    const uMeas = measurement.bearingEci;
    const sigma = Math.max(measurement.sigmaRad, 1e-6);

    const dx = this.state[0] - pSat.x;
    const dy = this.state[1] - pSat.y;
    const dz = this.state[2] - pSat.z;
    const rho = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (rho < 1_000 || !Number.isFinite(rho)) {
      return -1;
    }

    const invRho = 1 / rho;
    const ux = dx * invRho;
    const uy = dy * invRho;
    const uz = dz * invRho;

    // Build orthonormal tangent basis {e1, e2, u_hat}
    let rx = 0;
    let ry = 0;
    let rz = 1;
    if (Math.abs(uz) > 0.9) {
      rx = 1;
      ry = 0;
      rz = 0;
    }
    // e1 = normalize(ref x u_hat)
    let e1x = ry * uz - rz * uy;
    let e1y = rz * ux - rx * uz;
    let e1z = rx * uy - ry * ux;
    const e1Len = Math.sqrt(e1x * e1x + e1y * e1y + e1z * e1z);
    if (e1Len < 1e-12) return -1;
    e1x /= e1Len;
    e1y /= e1Len;
    e1z /= e1Len;

    // e2 = u_hat x e1
    const e2x = uy * e1z - uz * e1y;
    const e2y = uz * e1x - ux * e1z;
    const e2z = ux * e1y - uy * e1x;

    // Exact geodesic angular residual on S^2 projected onto (e1, e2)
    const cosAng = clamp(ux * uMeas.x + uy * uMeas.y + uz * uMeas.z, -1, 1);
    const perpX = uMeas.x - cosAng * ux;
    const perpY = uMeas.y - cosAng * uy;
    const perpZ = uMeas.z - cosAng * uz;
    const sinAng = Math.sqrt(perpX * perpX + perpY * perpY + perpZ * perpZ);

    let y0 = 0;
    let y1 = 0;
    if (sinAng > 1e-12) {
      const angRad = Math.atan2(sinAng, cosAng);
      // Reject physically impossible behind-satellite gross outlier (> 35 deg)
      if (angRad > 0.61) return -1;
      const scale = angRad / sinAng;
      y0 = scale * (e1x * perpX + e1y * perpY + e1z * perpZ);
      y1 = scale * (e2x * perpX + e2y * perpY + e2z * perpZ);
    }

    // Measurement Jacobian H (2 x 6): [e1^T / rho, 0; e2^T / rho, 0]
    const H = this.H;
    H[0] = e1x * invRho;
    H[1] = e1y * invRho;
    H[2] = e1z * invRho;
    H[3] = 0;
    H[4] = 0;
    H[5] = 0;
    H[6] = e2x * invRho;
    H[7] = e2y * invRho;
    H[8] = e2z * invRho;
    H[9] = 0;
    H[10] = 0;
    H[11] = 0;

    const rVar = sigma * sigma;
    const P = this.covariance;
    const PHt = this.PHt;

    const computeSAndPHt = () => {
      for (let i = 0; i < 6; i++) {
        const i6 = i * 6;
        PHt[i * 2] = P[i6] * H[0] + P[i6 + 1] * H[1] + P[i6 + 2] * H[2];
        PHt[i * 2 + 1] = P[i6] * H[6] + P[i6 + 1] * H[7] + P[i6 + 2] * H[8];
      }
      const s00 = H[0] * PHt[0] + H[1] * PHt[2] + H[2] * PHt[4] + rVar;
      const s01 = H[0] * PHt[1] + H[1] * PHt[3] + H[2] * PHt[5];
      const s11 = H[6] * PHt[1] + H[7] * PHt[3] + H[8] * PHt[5] + rVar;
      return { s00, s01, s11 };
    };

    let { s00, s01, s11 } = computeSAndPHt();
    let detS = s00 * s11 - s01 * s01;
    if (detS <= 1e-24 || !Number.isFinite(detS)) return -1;

    let invDet = 1 / detS;
    let invS00 = s11 * invDet;
    let invS01 = -s01 * invDet;
    let invS11 = s00 * invDet;

    // Normalized Innovation Squared (NIS) for maneuver / boost agility adaptation.
    // Require sustained high NIS across >= 3 consecutive measurements so isolated Gaussian
    // measurement tails are never amplified as false maneuvers.
    let nis = y0 * (invS00 * y0 + invS01 * y1) + y1 * (invS01 * y0 + invS11 * y1);
    if (nis > 16.0) {
      this.consecutiveHighNis++;
      if (this.consecutiveHighNis >= 3) {
        const boostVelVar = Math.min(nis * 1_200, 600_000);
        P[21] += boostVelVar;
        P[28] += boostVelVar;
        P[35] += boostVelVar;
        const recomputed = computeSAndPHt();
        s00 = recomputed.s00;
        s01 = recomputed.s01;
        s11 = recomputed.s11;
        detS = s00 * s11 - s01 * s01;
        if (detS <= 1e-24 || !Number.isFinite(detS)) return -1;
        invDet = 1 / detS;
        invS00 = s11 * invDet;
        invS01 = -s01 * invDet;
        invS11 = s00 * invDet;
        nis = y0 * (invS00 * y0 + invS01 * y1) + y1 * (invS01 * y0 + invS11 * y1);
      }
    } else if (this.consecutiveHighNis > 0) {
      this.consecutiveHighNis--;
    }

    // Kalman gain K = P H^T S^{-1} (6 x 2)
    const K = this.K;
    for (let i = 0; i < 6; i++) {
      const p0 = PHt[i * 2];
      const p1 = PHt[i * 2 + 1];
      K[i * 2] = p0 * invS00 + p1 * invS01;
      K[i * 2 + 1] = p0 * invS01 + p1 * invS11;
    }

    // State update: x <- x + K * y
    for (let i = 0; i < 6; i++) {
      this.state[i] += K[i * 2] * y0 + K[i * 2 + 1] * y1;
    }

    // Joseph-form covariance update: P_new = (I - K H) P (I - K H)^T + K R K^T
    const IKH = this.IKH;
    for (let i = 0; i < 6; i++) {
      const i6 = i * 6;
      const k0 = K[i * 2];
      const k1 = K[i * 2 + 1];
      for (let j = 0; j < 6; j++) {
        IKH[i6 + j] = (i === j ? 1 : 0) - (k0 * H[j] + k1 * H[6 + j]);
      }
    }

    // FP = IKH * P
    const FP = this.FP;
    for (let i = 0; i < 6; i++) {
      const i6 = i * 6;
      for (let j = 0; j < 6; j++) {
        let sum = 0;
        for (let k = 0; k < 6; k++) {
          sum += IKH[i6 + k] * P[k * 6 + j];
        }
        FP[i6 + j] = sum;
      }
    }

    // Pnext = FP * IKH^T + K * (rVar * I_2) * K^T
    const Pnext = this.Pnext;
    for (let i = 0; i < 6; i++) {
      const i6 = i * 6;
      const ki0 = K[i * 2];
      const ki1 = K[i * 2 + 1];
      for (let j = 0; j < 6; j++) {
        const j6 = j * 6;
        let sum = 0;
        for (let k = 0; k < 6; k++) {
          sum += FP[i6 + k] * IKH[j6 + k];
        }
        // + K R K^T
        sum += rVar * (ki0 * K[j * 2] + ki1 * K[j * 2 + 1]);
        Pnext[i6 + j] = sum;
      }
    }

    // Symmetrize & guard floor so P remains strictly SPD
    for (let i = 0; i < 6; i++) {
      for (let j = i; j < 6; j++) {
        const sym = 0.5 * (Pnext[i * 6 + j] + Pnext[j * 6 + i]);
        const val = i === j ? Math.max(sym, 1e-4) : sym;
        P[i * 6 + j] = val;
        P[j * 6 + i] = val;
      }
    }

    return nis;
  }

  /** 3D 1-sigma RMS position uncertainty sqrt(trace(P_pos)) [m]. */
  public getSigmaPositionM(): number {
    const tracePos = this.covariance[0] + this.covariance[7] + this.covariance[14];
    return Math.sqrt(Math.max(tracePos, 0));
  }

  /** 1-sigma semi-major axis of 3D position uncertainty ellipsoid sqrt(lambda_max(P_pos)) [m]. */
  public getSigmaMaxAxisM(): number {
    const P = this.covariance;
    const maxEig = maxEigenvalueSym3x3(P[0], P[1], P[2], P[7], P[8], P[14]);
    return Math.sqrt(Math.max(maxEig, 0));
  }

  /** 3D 1-sigma RMS velocity uncertainty sqrt(trace(P_vel)) [m/s]. */
  public getSigmaVelocityMps(): number {
    const traceVel = this.covariance[21] + this.covariance[28] + this.covariance[35];
    return Math.sqrt(Math.max(traceVel, 0));
  }
}
