/**
 * Core typed interfaces for Phases 1-3 and clean extension hooks for Phase 4
 * (KKV interceptors, decentralized firing auctions, and cyber/spoofing resilience).
 *
 * All quantities in src/sim/ are in strict SI units (m, s, kg, rad) in ECI Z-up
 * unless a field name explicitly indicates degrees (`Deg`), kilometers (`Km`), or milliseconds (`Ms`).
 */

export interface Vec3 {
  readonly x: number;
  readonly y: number;
  readonly z: number;
}

export interface MutableVec3 {
  x: number;
  y: number;
  z: number;
}

export interface GeodeticLla {
  /** Geodetic/geocentric latitude in degrees [-90, +90]. */
  readonly latDeg: number;
  /** Longitude in degrees [-180, +180]. */
  readonly lonDeg: number;
  /** Altitude above spherical Earth datum R_E in kilometers. */
  readonly altKm: number;
  /** Altitude above spherical Earth datum R_E in meters. */
  readonly altM: number;
}

export interface OrbitalStateEci {
  /** Position in ECI [m]. */
  position: MutableVec3;
  /** Velocity in ECI [m/s]. */
  velocity: MutableVec3;
}

export interface WalkerDeltaConfig {
  /** Total satellites T (6..24). */
  readonly satelliteCount: number;
  /** Number of orbital planes P (must divide T cleanly when exact Walker Delta). */
  readonly planes: number;
  /** Phasing factor F (0 <= F < P). */
  readonly phasing: number;
  /** Inclination [deg]. */
  readonly inclinationDeg: number;
  /** Circular orbital altitude above R_E [km]. */
  readonly altitudeKm: number;
}

export interface SatelliteState {
  readonly id: string;
  readonly index: number;
  readonly planeIndex: number;
  readonly slotInPlane: number;
  readonly raanRad: number;
  readonly inclinationRad: number;
  readonly nominalAltitudeM: number;
  /** Current ECI position [m] propagated by RK4. */
  position: MutableVec3;
  /** Current ECI velocity [m/s] propagated by RK4. */
  velocity: MutableVec3;
  /** Current OISL neighbor satellite IDs. */
  neighbors: string[];
  /** Currently observed target track hints (sensor-side). */
  observingIds: string[];
}

export type MissilePhase = 'BOOST' | 'MIDCOURSE' | 'MANEUVER' | 'REENTRY' | 'IMPACTED';

export interface MissileLaunchOptions {
  readonly launchLatDeg: number;
  readonly launchLonDeg: number;
  readonly targetLatDeg: number;
  readonly targetLonDeg: number;
  /** Enable lateral midcourse divert burn after burnout. */
  readonly enableManeuver?: boolean;
  /** Release 2 lightweight decoys after burnout. */
  readonly enableDecoys?: boolean;
  /** Optional custom boost duration [s] (clamped 60..110s). */
  readonly boostDurationS?: number;
}

export interface PredictedImpact {
  /** Predicted ground impact latitude [deg]. */
  readonly latDeg: number;
  /** Predicted ground impact longitude [deg]. */
  readonly lonDeg: number;
  /** Predicted ECI coordinates at impact time [m]. */
  readonly impactEciAtImpact: Vec3;
  /** Estimated time-to-impact from current simTime [s]. */
  readonly timeToImpactS: number;
  /** Absolute simulation timestamp of predicted impact [s]. */
  readonly impactTimeS: number;
}

/**
 * Ground-truth ballistic missile or decoy state.
 * STRICT RULE: Never passed into EKF or TrackFusionSystem. Only SensorSystem
 * reads ground-truth position to synthesize noisy ECI bearing measurements.
 */
export interface MissileGroundTruth {
  readonly id: string;
  readonly isDecoy: boolean;
  readonly parentId?: string;
  readonly launchTimeS: number;
  readonly boostDurationS: number;
  readonly launchLla: GeodeticLla;
  readonly intendedTargetLla: GeodeticLla;
  readonly enableManeuver: boolean;
  readonly enableDecoys: boolean;
  readonly maneuverStartS: number;
  readonly maneuverDurationS: number;
  readonly maneuverAxisEci: Vec3;
  readonly maneuverAccelMps2: number;
  readonly decoyDeployTimeS: number;
  decoysDeployed: boolean;
  readonly dryMassKg: number;
  readonly propellantMassKg: number;
  readonly thrustN: number;
  readonly dragAreaCdA: number;
  readonly burnoutFlightPathRad: number;
  readonly launchAzimuthEci: Vec3;
  phase: MissilePhase;
  position: MutableVec3;
  velocity: MutableVec3;
  massKg: number;
  predictedImpact: PredictedImpact | null;
  impactTimeS: number | null;
  impactLla: GeodeticLla | null;
  /** Recent ECI ground-truth trail points (ring buffer managed by engine). */
  trailEci: Vec3[];
}

export interface GroundImpactEvent {
  readonly id: string;
  readonly missileId: string;
  readonly isDecoy: boolean;
  readonly timestampS: number;
  readonly lla: GeodeticLla;
  readonly ecef: Vec3;
}

/**
 * Raw optical IR bearing measurement emitted by a single observing satellite.
 * This is the ONLY data crossing the ground-truth -> tracking boundary.
 */
export interface BearingMeasurement {
  readonly timestampS: number;
  readonly satelliteId: string;
  readonly satellitePosEci: Vec3;
  /** Noisy unit bearing vector in ECI from satellite toward observed object. */
  readonly bearingEci: Vec3;
  /** 1-sigma isotropic angular measurement noise [rad]. */
  readonly sigmaRad: number;
  /** Opaque sensor-level correlation token (never leaks true state). */
  readonly trackCorrelationId: string;
  /** Observable IR signature class (bright SWIR boost plume vs. cold LWIR midcourse body). */
  readonly signatureClass: 'BOOST_IR' | 'MIDCOURSE_IR';
}

export type TrackStatus = 'PENDING_STEREO' | 'TRACKING' | 'CONVERGED' | 'COASTING' | 'LOST';

/**
 * Pure sensor-belief track state maintained exclusively by the 6-state EKF.
 * Contains ZERO ground-truth fields.
 */
export interface TrackBelief {
  readonly trackId: string;
  readonly correlationId: string;
  status: TrackStatus;
  /** 6-state EKF estimate [x, y, z, vx, vy, vz] in ECI [m, m/s]. */
  state: Float64Array;
  /** 6x6 symmetric positive-definite covariance matrix (row-major length 36). */
  covariance: Float64Array;
  /** 3D 1-sigma RMS position uncertainty sqrt(trace(P_pos)) [m]. */
  sigmaPositionM: number;
  /** Max principal 1-sigma semi-axis sqrt(lambda_max(P_pos)) [m]. */
  sigmaMaxAxisM: number;
  /** 3D 1-sigma RMS velocity uncertainty sqrt(trace(P_vel)) [m/s]. */
  sigmaVelocityMps: number;
  /** Last measurement update timestamp [s]. */
  lastUpdateTimeS: number;
  /** First stereo lock timestamp [s]. */
  firstLockTimeS: number;
  /** Satellite IDs actively contributing measurements in latest cycle. */
  observerIds: string[];
  /** Satellite ID acting as fusion anchor for OISL routing. */
  fusionAnchorSatId: string;
  /** Total bearing updates ingested. */
  updateCount: number;
  /** Predicted impact computed strictly from EKF state belief. */
  predictedImpact: PredictedImpact | null;
  /** Recent ECI estimated track trail points. */
  trailEci: Vec3[];
}

export interface OislLink {
  readonly fromId: string;
  readonly toId: string;
  readonly distanceM: number;
  readonly latencyMs: number;
}

export interface OislRoute {
  readonly hops: string[];
  readonly totalDistanceM: number;
  readonly totalLatencyMs: number;
}

export type CommsEventType =
  | 'DETECT_BOOST'
  | 'DETECT_MIDCOURSE'
  | 'STEREO_LOCK'
  | 'TRACK_FUSED'
  | 'EKF_CONVERGED'
  | 'IMPACT'
  | 'DECOY_DEPLOY';

export interface OislPacketPulse {
  readonly id: string;
  readonly type: CommsEventType;
  readonly createdAtSimS: number;
  readonly hops: string[];
  readonly totalLatencyMs: number;
  /** Visual duration in real/sim display seconds. */
  readonly hopDurationS: number;
  readonly trackId?: string;
}

export interface CommsLogEntry {
  readonly id: string;
  readonly simTimeS: number;
  readonly type: CommsEventType;
  readonly message: string;
  readonly sourceSatId?: string;
  readonly targetSatId?: string;
  readonly latencyMs?: number;
  readonly trackId?: string;
  readonly correlationId?: string;
  readonly hops?: readonly string[];
}

export interface SimulationConfig {
  walkerDelta: WalkerDeltaConfig;
  sensorSigmaRad: number;
  maxSensorRangeM: number;
  oislMaxRangeM: number;
  oislRelayMs: number;
  sensorUpdateIntervalS: number;
  autoLaunch: boolean;
  autoLaunchIntervalS: number;
  enableManeuver: boolean;
  enableDecoys: boolean;
  /** Optional deterministic RNG seed for reproducible tests. */
  seed?: number;
}

/**
 * Telemetry evaluation snapshot comparing belief vs. truth for UI inspector & QA metrics ONLY.
 * Computed strictly outside the EKF/TrackingSystem boundary.
 */
export interface TrackAccuracyMetrics {
  readonly trackId: string;
  readonly missileId: string;
  readonly positionErrorM: number;
  readonly velocityErrorMps: number;
  readonly sigmaPositionM: number;
  readonly observerCount: number;
}

/* ============================================================================
 * PHASE 4 INTEGRATION HOOKS (INTERFACES ONLY — NOT IMPLEMENTED IN PHASES 1-3)
 * ============================================================================ */

/**
 * Phase 4 Hook: Kinetic Kill Vehicle (KKV) interceptor kinematics & guidance state.
 * Operates exclusively in ECI SI units and consumes TrackBelief (never ground truth).
 */
export interface KkvInterceptorState {
  readonly id: string;
  readonly hostSatelliteId: string;
  readonly targetTrackId: string;
  readonly launchTimeS: number;
  readonly remainingDeltaVMps: number;
  readonly status: 'STOWED' | 'BOOST' | 'HOMING' | 'INTERCEPT' | 'MISS' | 'EXPENDED';
  position: MutableVec3;
  velocity: MutableVec3;
}

/**
 * Phase 4 Hook: Decentralized satellite firing auction bid computed from TrackBelief
 * and routed across the existing OISL Dijkstra mesh.
 */
export interface FiringAuctionBid {
  readonly auctionId: string;
  readonly targetTrackId: string;
  readonly bidderSatId: string;
  readonly estimatedInterceptTimeS: number;
  readonly requiredDeltaVMps: number;
  readonly closingSpeedMps: number;
  readonly interceptProbability: number;
  readonly bidScore: number;
}

/**
 * Phase 4 Hook: Pluggable fire-control auction coordinator interface.
 */
export interface DecentralizedAuctionHook {
  evaluateBids(
    simTimeS: number,
    satellites: readonly SatelliteState[],
    tracks: readonly TrackBelief[],
  ): FiringAuctionBid[];
  selectWinner(bids: readonly FiringAuctionBid[]): FiringAuctionBid | null;
}

/**
 * Phase 4 Hook: Pluggable cyber/spoofing perturbation hook injected cleanly between
 * SensorSystem output and TrackingSystem input without breaking sensor/EKF separation.
 */
export interface MeasurementPerturbationHook {
  transformMeasurements(
    simTimeS: number,
    measurements: readonly BearingMeasurement[],
  ): BearingMeasurement[];
}

/**
 * Optional Phase 4 extension registry accepted by SimulationEngine.
 */
export interface Phase4ExtensionHooks {
  readonly measurementPerturbation?: MeasurementPerturbationHook;
  readonly firingAuction?: DecentralizedAuctionHook;
}
