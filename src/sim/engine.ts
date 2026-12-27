import {
  DEFAULT_CONSTELLATION_CONFIG,
  DEFAULT_MAX_SENSOR_RANGE_M,
  DEFAULT_OISL_MAX_RANGE_M,
  DEFAULT_OISL_RELAY_MS,
  DEFAULT_SENSOR_SIGMA_RAD,
  DEFAULT_SENSOR_UPDATE_INTERVAL_S,
  FIXED_PHYSICS_DT_S,
} from './constants.ts';
import {
  createWalkerDeltaConstellation,
  propagateConstellationRk4,
  resolveWalkerDeltaConfig,
} from './constellation.ts';
import { eciToEcef } from './coords.ts';
import type {
  GroundImpactEvent,
  MissileGroundTruth,
  MissileLaunchOptions,
  Phase4ExtensionHooks,
  SatelliteState,
  SimulationConfig,
} from './interfaces.ts';
import { Rng } from './math.ts';
import {
  createBallisticMissile,
  createDecoysFromMissile,
  generateClickLaunchOptions,
  generateRandomLaunchOptions,
  predictBallisticImpact,
  stepMissileRk4,
} from './missile.ts';

const MAX_ACTIVE_MISSILES = 16;
const MAX_TRAIL_POINTS = 260;
const TRAIL_RECORD_INTERVAL_S = 2.0;
const IMPACT_PREDICT_INTERVAL_S = 1.0;
const IMPACT_EVENT_TTL_S = 120;

export function createDefaultConfig(overrides?: Partial<SimulationConfig>): SimulationConfig {
  return {
    walkerDelta: {
      satelliteCount: DEFAULT_CONSTELLATION_CONFIG.satelliteCount,
      planes: DEFAULT_CONSTELLATION_CONFIG.planes,
      phasing: DEFAULT_CONSTELLATION_CONFIG.phasing,
      inclinationDeg: DEFAULT_CONSTELLATION_CONFIG.inclinationDeg,
      altitudeKm: DEFAULT_CONSTELLATION_CONFIG.altitudeKm,
    },
    sensorSigmaRad: DEFAULT_SENSOR_SIGMA_RAD,
    maxSensorRangeM: DEFAULT_MAX_SENSOR_RANGE_M,
    oislMaxRangeM: DEFAULT_OISL_MAX_RANGE_M,
    oislRelayMs: DEFAULT_OISL_RELAY_MS,
    sensorUpdateIntervalS: DEFAULT_SENSOR_UPDATE_INTERVAL_S,
    autoLaunch: false,
    autoLaunchIntervalS: 35,
    enableManeuver: false,
    enableDecoys: false,
    ...overrides,
  };
}

/**
 * Headless orbital defense simulation engine.
 * Operates strictly in ECI SI units with fixed-timestep RK4 substeps.
 */
export class SimulationEngine {
  public config: SimulationConfig;
  public simTimeS = 0;
  public satellites: SatelliteState[] = [];
  public missiles: MissileGroundTruth[] = [];
  public impactEvents: GroundImpactEvent[] = [];
  public constellationVersion = 1;

  protected readonly phase4Hooks: Phase4ExtensionHooks;
  protected readonly rng: Rng;

  private accumulatorS = 0;
  private missileSeq = 0;
  private impactSeq = 0;
  private lastAutoLaunchS = -1e9;
  private lastTrailRecordS = 0;
  private lastImpactPredictS = 0;

  constructor(config?: Partial<SimulationConfig>, phase4Hooks: Phase4ExtensionHooks = {}) {
    this.config = createDefaultConfig(config);
    this.phase4Hooks = phase4Hooks;
    this.rng = new Rng(this.config.seed);
    this.rebuildConstellation(
      this.config.walkerDelta.satelliteCount,
      this.config.walkerDelta.altitudeKm,
    );
  }

  /** Rebuild the Walker Delta constellation with new count and/or altitude [km]. */
  public rebuildConstellation(satelliteCount: number, altitudeKm: number): void {
    const walker = resolveWalkerDeltaConfig(
      satelliteCount,
      altitudeKm,
      this.config.walkerDelta.inclinationDeg,
    );
    this.config.walkerDelta = walker;
    this.satellites = createWalkerDeltaConstellation(walker);
    this.constellationVersion++;
  }

  /** Launch a ballistic missile with explicit launch & target coordinates. */
  public launchMissile(options: MissileLaunchOptions): MissileGroundTruth {
    // Enforce cap by pruning oldest impacted or oldest active missiles if full
    if (this.getActiveMissileCount() >= MAX_ACTIVE_MISSILES) {
      const oldestIdx = this.missiles.findIndex((m) => !m.isDecoy && m.phase !== 'IMPACTED');
      if (oldestIdx >= 0) {
        const removed = this.missiles[oldestIdx];
        this.missiles.splice(oldestIdx, 1);
        // Remove associated decoys too
        this.missiles = this.missiles.filter((m) => m.parentId !== removed.id);
      }
    }

    this.missileSeq++;
    const id = `MSL-${this.missileSeq.toString().padStart(2, '0')}`;
    const missile = createBallisticMissile(id, this.simTimeS, {
      ...options,
      enableManeuver: options.enableManeuver ?? this.config.enableManeuver,
      enableDecoys: options.enableDecoys ?? this.config.enableDecoys,
    });
    this.missiles.push(missile);
    return missile;
  }

  /** Launch a random global ballistic missile toward a distant point 2,000-9,000 km away. */
  public launchRandomMissile(): MissileGroundTruth {
    const opts = generateRandomLaunchOptions(
      this.rng,
      this.config.enableManeuver,
      this.config.enableDecoys,
    );
    return this.launchMissile(opts);
  }

  /** Launch from a user-clicked globe surface coordinate toward a distant point 2,000-9,000 km away. */
  public launchFromClick(latDeg: number, lonDeg: number): MissileGroundTruth {
    const opts = generateClickLaunchOptions(
      latDeg,
      lonDeg,
      this.rng,
      this.config.enableManeuver,
      this.config.enableDecoys,
    );
    return this.launchMissile(opts);
  }

  /** Number of non-impacted ballistic objects (warheads + decoys). */
  public getActiveMissileCount(): number {
    let count = 0;
    for (let i = 0; i < this.missiles.length; i++) {
      if (this.missiles[i].phase !== 'IMPACTED') count++;
    }
    return count;
  }

  /** Number of active primary warhead threats (excluding decoys). */
  public getActiveThreatCount(): number {
    let count = 0;
    for (let i = 0; i < this.missiles.length; i++) {
      const m = this.missiles[i];
      if (!m.isDecoy && m.phase !== 'IMPACTED') count++;
    }
    return count;
  }

  /**
   * Advance the simulation by elapsedSimDtS [s], broken into fixed RK4 physics substeps
   * so high time dilation (up to 50x) preserves orbital and ballistic accuracy.
   */
  public advance(elapsedSimDtS: number): void {
    if (elapsedSimDtS <= 0) return;
    const clampedDt = Math.min(elapsedSimDtS, 10.0);
    this.accumulatorS += clampedDt;

    while (this.accumulatorS >= FIXED_PHYSICS_DT_S) {
      this.stepFixed(FIXED_PHYSICS_DT_S);
      this.accumulatorS -= FIXED_PHYSICS_DT_S;
    }
  }

  /** Execute a single fixed-timestep RK4 physics tick [s]. */
  public stepFixed(dtS: number): void {
    // 1. Propagate satellites under Newtonian RK4 gravity
    propagateConstellationRk4(this.satellites, dtS);

    // 2. Propagate missiles & decoys under RK4 (thrust + drag + gravity + maneuver)
    const spawnedDecoys: MissileGroundTruth[] = [];
    for (let i = 0; i < this.missiles.length; i++) {
      const m = this.missiles[i];
      if (m.phase === 'IMPACTED') continue;

      const impacted = stepMissileRk4(m, this.simTimeS, dtS);
      if (impacted && m.impactLla && m.impactTimeS !== null) {
        this.impactSeq++;
        this.impactEvents.push({
          id: `IMP-${this.impactSeq}`,
          missileId: m.id,
          isDecoy: m.isDecoy,
          timestampS: m.impactTimeS,
          lla: m.impactLla,
          ecef: eciToEcef(m.position, m.impactTimeS),
        });
      }

      // Check post-burnout decoy deployment
      if (
        !m.isDecoy &&
        m.enableDecoys &&
        !m.decoysDeployed &&
        !impacted &&
        this.simTimeS + dtS - m.launchTimeS >= m.decoyDeployTimeS
      ) {
        m.decoysDeployed = true;
        const decoys = createDecoysFromMissile(m, this.simTimeS + dtS, [
          `${m.id}-D1`,
          `${m.id}-D2`,
        ]);
        spawnedDecoys.push(...decoys);
      }
    }

    if (spawnedDecoys.length > 0) {
      this.missiles.push(...spawnedDecoys);
    }

    this.simTimeS += dtS;

    // 3. Auto-launch scheduler
    if (
      this.config.autoLaunch &&
      this.simTimeS - this.lastAutoLaunchS >= this.config.autoLaunchIntervalS &&
      this.getActiveThreatCount() < 5
    ) {
      this.lastAutoLaunchS = this.simTimeS;
      this.launchRandomMissile();
    }

    // 4. Periodic trail recording
    if (this.simTimeS - this.lastTrailRecordS >= TRAIL_RECORD_INTERVAL_S) {
      this.lastTrailRecordS = this.simTimeS;
      for (let i = 0; i < this.missiles.length; i++) {
        const m = this.missiles[i];
        if (m.phase === 'IMPACTED') continue;
        m.trailEci.push({ x: m.position.x, y: m.position.y, z: m.position.z });
        if (m.trailEci.length > MAX_TRAIL_POINTS) {
          m.trailEci.shift();
        }
      }
    }

    // 5. Periodic ballistic impact prediction update
    if (this.simTimeS - this.lastImpactPredictS >= IMPACT_PREDICT_INTERVAL_S) {
      this.lastImpactPredictS = this.simTimeS;
      for (let i = 0; i < this.missiles.length; i++) {
        const m = this.missiles[i];
        if (m.phase === 'IMPACTED') continue;
        if (this.simTimeS - m.launchTimeS >= 8) {
          m.predictedImpact = predictBallisticImpact(m.position, m.velocity, this.simTimeS);
        }
      }
    }

    // 6. Prune stale impacted missiles & expired impact pings
    if (this.missiles.length > 0) {
      for (let i = this.missiles.length - 1; i >= 0; i--) {
        const m = this.missiles[i];
        if (m.phase === 'IMPACTED' && m.impactTimeS !== null && this.simTimeS - m.impactTimeS > 60) {
          this.missiles.splice(i, 1);
        }
      }
    }
    if (this.impactEvents.length > 0) {
      for (let i = this.impactEvents.length - 1; i >= 0; i--) {
        if (this.simTimeS - this.impactEvents[i].timestampS > IMPACT_EVENT_TTL_S) {
          this.impactEvents.splice(i, 1);
        }
      }
    }
  }

  public getPhase4Hooks(): Phase4ExtensionHooks {
    return this.phase4Hooks;
  }
}
