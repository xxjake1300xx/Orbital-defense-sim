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
import type {
  Phase4ExtensionHooks,
  SatelliteState,
  SimulationConfig,
} from './interfaces.ts';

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
    autoLaunchIntervalS: 45,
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
  public constellationVersion = 1;
  protected readonly phase4Hooks: Phase4ExtensionHooks;

  private accumulatorS = 0;

  constructor(config?: Partial<SimulationConfig>, phase4Hooks: Phase4ExtensionHooks = {}) {
    this.config = createDefaultConfig(config);
    this.phase4Hooks = phase4Hooks;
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

  /**
   * Advance the simulation by elapsedSimDtS [s], broken into fixed RK4 physics substeps
   * so high time dilation (up to 50x) preserves orbital integration accuracy.
   */
  public advance(elapsedSimDtS: number): void {
    if (elapsedSimDtS <= 0) return;
    // Cap large frame spikes so tab switching never freezes the main thread
    const clampedDt = Math.min(elapsedSimDtS, 10.0);
    this.accumulatorS += clampedDt;

    while (this.accumulatorS >= FIXED_PHYSICS_DT_S) {
      this.stepFixed(FIXED_PHYSICS_DT_S);
      this.accumulatorS -= FIXED_PHYSICS_DT_S;
    }
  }

  /** Execute a single fixed-timestep RK4 physics tick [s]. */
  public stepFixed(dtS: number): void {
    propagateConstellationRk4(this.satellites, dtS);
    this.simTimeS += dtS;
  }

  public getPhase4Hooks(): Phase4ExtensionHooks {
    return this.phase4Hooks;
  }
}
