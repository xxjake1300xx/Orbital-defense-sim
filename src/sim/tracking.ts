import { EARTH_RADIUS_M } from './constants.ts';
import type {
  BearingMeasurement,
  CommsEventType,
  CommsLogEntry,
  OislPacketPulse,
  TrackBelief,
} from './interfaces.ts';
import { ExtendedKalmanFilter6State } from './ekf.ts';
import { predictBallisticImpact } from './missile.ts';
import { findShortestOislRoute, type OislGraph } from './oisl.ts';
import { triangulateBearings } from './triangulation.ts';

interface InternalTrackRecord {
  readonly belief: TrackBelief;
  readonly ekf: ExtendedKalmanFilter6State;
  lastSignatureClass: 'BOOST_IR' | 'MIDCOURSE_IR';
  hasLoggedConvergence: boolean;
  lastRoutePulseS: number;
  lastTrailSampleS: number;
  lastImpactPredS: number;
}

const MAX_COMMS_LOG = 150;
const MAX_ACTIVE_PULSES = 48;
const MAX_TRACK_TRAIL = 220;
const TRACK_COAST_DROP_S = 45;

/**
 * Pure sensor-belief Tracking & Mesh Fusion System.
 *
 * STRICT GROUND-TRUTH SEPARATION:
 * This module has ZERO access to MissileGroundTruth objects. It ingests ONLY
 * noisy BearingMeasurement[] outputs from SensorSystem and routes fusion packets
 * across the OISL Dijkstra mesh.
 */
export class TrackingManager {
  public readonly commsLog: CommsLogEntry[] = [];
  public readonly activePulses: OislPacketPulse[] = [];

  private readonly tracksByCorrelation = new Map<string, InternalTrackRecord>();
  private readonly trackListCache: TrackBelief[] = [];
  private readonly loggedSingleDetect = new Set<string>();

  private trackSeq = 0;
  private logSeq = 0;
  private pulseSeq = 0;
  private trackListDirty = false;

  public reset(): void {
    this.tracksByCorrelation.clear();
    this.trackListCache.length = 0;
    this.trackListDirty = false;
    this.loggedSingleDetect.clear();
    this.activePulses.length = 0;
  }

  public getTracks(): readonly TrackBelief[] {
    if (this.trackListDirty) {
      this.trackListCache.length = 0;
      for (const rec of this.tracksByCorrelation.values()) {
        this.trackListCache.push(rec.belief);
      }
      this.trackListDirty = false;
    }
    return this.trackListCache;
  }

  public getTrackById(trackId: string): TrackBelief | undefined {
    for (const rec of this.tracksByCorrelation.values()) {
      if (rec.belief.trackId === trackId) return rec.belief;
    }
    return undefined;
  }

  public getTrackByCorrelationId(correlationId: string): TrackBelief | undefined {
    return this.tracksByCorrelation.get(correlationId)?.belief;
  }

  public getActiveTrackCount(): number {
    let count = 0;
    for (const rec of this.tracksByCorrelation.values()) {
      if (rec.belief.status !== 'LOST') count++;
    }
    return count;
  }

  public pushLog(
    simTimeS: number,
    type: CommsEventType,
    message: string,
    extra?: {
      sourceSatId?: string;
      targetSatId?: string;
      latencyMs?: number;
      trackId?: string;
      correlationId?: string;
      hops?: readonly string[];
    },
  ): void {
    this.logSeq++;
    this.commsLog.push({
      id: `LOG-${this.logSeq}`,
      simTimeS,
      type,
      message,
      sourceSatId: extra?.sourceSatId,
      targetSatId: extra?.targetSatId,
      latencyMs: extra?.latencyMs,
      trackId: extra?.trackId,
      correlationId: extra?.correlationId,
      hops: extra?.hops,
    });
    if (this.commsLog.length > MAX_COMMS_LOG) {
      this.commsLog.shift();
    }
  }

  private backfillTrackId(correlationId: string, trackId: string): void {
    for (let i = 0; i < this.commsLog.length; i++) {
      const entry = this.commsLog[i] as { correlationId?: string; trackId?: string };
      if (entry.correlationId === correlationId && !entry.trackId) {
        entry.trackId = trackId;
      }
    }
  }

  private emitPulse(
    simTimeS: number,
    type: CommsEventType,
    hops: string[],
    totalLatencyMs: number,
    trackId?: string,
  ): void {
    if (hops.length < 2) return;
    this.pulseSeq++;
    this.activePulses.push({
      id: `PLS-${this.pulseSeq}`,
      type,
      createdAtSimS: simTimeS,
      hops,
      totalLatencyMs,
      // Visual pulse transit time per hop in sim/display progression (scaled cleanly in renderer)
      hopDurationS: 0.32,
      trackId,
    });
    if (this.activePulses.length > MAX_ACTIVE_PULSES) {
      this.activePulses.shift();
    }
  }

  /**
   * Predict all active 6-state EKFs forward by dtS under Newtonian gravity.
   * Called on every fixed physics substep so uncertainty spheres smoothly evolve
   * (expanding during sensor blind spots, contracting during stereo lock).
   */
  public predictAll(dtS: number, simTimeS: number): void {
    for (const [corrId, rec] of this.tracksByCorrelation.entries()) {
      // High process noise during active rocket boost; near-zero ballistic vacuum noise in midcourse
      // (midcourse maneuvers are handled dynamically via EKF Mahalanobis NIS inflation)
      const qA = rec.lastSignatureClass === 'BOOST_IR' ? 1_600.0 : 0.05;
      rec.ekf.predict(dtS, qA);

      const belief = rec.belief;
      belief.sigmaPositionM = rec.ekf.getSigmaPositionM();
      belief.sigmaMaxAxisM = rec.ekf.getSigmaMaxAxisM();
      belief.sigmaVelocityMps = rec.ekf.getSigmaVelocityMps();

      const estR = Math.hypot(belief.state[0], belief.state[1], belief.state[2]);
      const estAltM = estR - EARTH_RADIUS_M;

      // Record EKF estimated trajectory trail
      if (simTimeS - rec.lastTrailSampleS >= 2.0) {
        rec.lastTrailSampleS = simTimeS;
        belief.trailEci.push({
          x: belief.state[0],
          y: belief.state[1],
          z: belief.state[2],
        });
        if (belief.trailEci.length > MAX_TRACK_TRAIL) {
          belief.trailEci.shift();
        }
      }

      // Predict ballistic impact strictly from EKF state belief
      if (simTimeS - rec.lastImpactPredS >= 1.2) {
        rec.lastImpactPredS = simTimeS;
        belief.predictedImpact = predictBallisticImpact(
          { x: belief.state[0], y: belief.state[1], z: belief.state[2] },
          { x: belief.state[3], y: belief.state[4], z: belief.state[5] },
          simTimeS,
        );
      }

      // Mark coasting if no fresh measurements recently
      const ageS = simTimeS - belief.lastUpdateTimeS;
      if (ageS > 2.0) {
        belief.observerIds = [];
        belief.status = 'COASTING';
      }

      // Drop stale tracks that impacted or coasted out of visibility
      if (ageS > TRACK_COAST_DROP_S || (ageS > 3.0 && estAltM < -25_000)) {
        this.tracksByCorrelation.delete(corrId);
        this.trackListDirty = true;
      }
    }
  }

  /**
   * Ingest a cycle of noisy IR bearing measurements from observing satellites.
   * Requires >= 2 simultaneous observers to triangulate and initialize a 6-state EKF track.
   * Routes fusion & convergence packets across the OISL Dijkstra mesh.
   */
  public ingestMeasurements(
    measurements: readonly BearingMeasurement[],
    oislGraph: OislGraph,
    simTimeS: number,
  ): void {
    // Group incoming bearings by opaque sensor trackCorrelationId
    const groups = new Map<string, BearingMeasurement[]>();
    for (let i = 0; i < measurements.length; i++) {
      const m = measurements[i];
      let bucket = groups.get(m.trackCorrelationId);
      if (!bucket) {
        bucket = [];
        groups.set(m.trackCorrelationId, bucket);
      }
      bucket.push(m);
    }

    for (const [corrId, group] of groups.entries()) {
      const existing = this.tracksByCorrelation.get(corrId);
      const isBoost = group.some((g) => g.signatureClass === 'BOOST_IR');
      const sigClass: 'BOOST_IR' | 'MIDCOURSE_IR' = isBoost ? 'BOOST_IR' : 'MIDCOURSE_IR';

      if (!existing) {
        // Log initial detection even if only 1 satellite currently sees the launch
        if (!this.loggedSingleDetect.has(corrId)) {
          this.loggedSingleDetect.add(corrId);
          const firstSat = group[0].satelliteId;
          const evType: CommsEventType = isBoost ? 'DETECT_BOOST' : 'DETECT_MIDCOURSE';
          this.pushLog(simTimeS, evType, `${firstSat} ${evType}`, {
            sourceSatId: firstSat,
            correlationId: corrId,
          });
        }

        // STRICT STEREO REQUIREMENT: >= 2 simultaneous distinct observers required to triangulate
        if (group.length < 2) {
          continue;
        }

        const tri = triangulateBearings(group);
        if (!tri) {
          continue;
        }

        // Immediate optimal 6-state EKF initialization on first stereo triangulation:
        // Honest initial covariance lets subsequent bearing updates converge velocity optimally
        // without 2-point finite-difference noise amplification.
        const posSigmaInit = Math.max(tri.meanRangeM * group[0].sigmaRad * 3.5, 8_000);
        const ekf = new ExtendedKalmanFilter6State({
          positionEci: tri.positionEci,
          velocityEci: { x: 0, y: 0, z: 0 },
          initialPosSigmaM: posSigmaInit,
          initialVelSigmaMps: 7_500,
        });

        // Apply immediate sequential bearing updates from all current observers
        for (let i = 0; i < group.length; i++) {
          ekf.updateBearing(group[i]);
        }

        this.trackSeq++;
        const trackId = `TRK-${this.trackSeq.toString().padStart(2, '0')}`;
        const anchorSat = tri.observerIds[0];

        const belief: TrackBelief = {
          trackId,
          correlationId: corrId,
          status: 'TRACKING',
          state: ekf.state,
          covariance: ekf.covariance,
          sigmaPositionM: ekf.getSigmaPositionM(),
          sigmaMaxAxisM: ekf.getSigmaMaxAxisM(),
          sigmaVelocityMps: ekf.getSigmaVelocityMps(),
          lastUpdateTimeS: simTimeS,
          firstLockTimeS: simTimeS,
          observerIds: tri.observerIds,
          fusionAnchorSatId: anchorSat,
          updateCount: group.length,
          predictedImpact: null,
          trailEci: [{ x: ekf.state[0], y: ekf.state[1], z: ekf.state[2] }],
        };

        this.tracksByCorrelation.set(corrId, {
          belief,
          ekf,
          lastSignatureClass: sigClass,
          hasLoggedConvergence: false,
          lastRoutePulseS: simTimeS,
          lastTrailSampleS: simTimeS,
          lastImpactPredS: simTimeS - 2.0,
        });
        this.trackListDirty = true;
        this.backfillTrackId(corrId, trackId);

        // Route initial stereo lock packets across OISL mesh
        this.routeTrackPackets(belief, group, oislGraph, simTimeS, 'STEREO_LOCK');
        continue;
      }

      // Existing EKF track: apply sequential bearing updates from every observing satellite
      existing.lastSignatureClass = sigClass;
      const observers: string[] = [];
      for (let i = 0; i < group.length; i++) {
        const nis = existing.ekf.updateBearing(group[i]);
        if (nis >= 0) {
          observers.push(group[i].satelliteId);
          existing.belief.updateCount++;
        }
      }

      const belief = existing.belief;
      belief.lastUpdateTimeS = simTimeS;
      belief.observerIds = observers;
      belief.sigmaPositionM = existing.ekf.getSigmaPositionM();
      belief.sigmaMaxAxisM = existing.ekf.getSigmaMaxAxisM();
      belief.sigmaVelocityMps = existing.ekf.getSigmaVelocityMps();

      // Update anchor if previous anchor is no longer in the graph
      if (!oislGraph.adjacency.has(belief.fusionAnchorSatId) && observers.length > 0) {
        belief.fusionAnchorSatId = observers[0];
      }

      const isConverged = belief.sigmaPositionM < 500 && observers.length >= 2;
      belief.status = isConverged ? 'CONVERGED' : 'TRACKING';

      if (isConverged && !existing.hasLoggedConvergence) {
        existing.hasLoggedConvergence = true;
        const sigmaRounded = Math.round(belief.sigmaPositionM);
        this.pushLog(
          simTimeS,
          'EKF_CONVERGED',
          `EKF_CONVERGED \u03c3=${sigmaRounded}m (${observers.length} SAT)`,
          {
            trackId: belief.trackId,
            correlationId: belief.correlationId,
            sourceSatId: belief.fusionAnchorSatId,
          },
        );
        this.broadcastMultiHopFromAnchor(belief, oislGraph, simTimeS, 'EKF_CONVERGED');
      }

      // Periodically route OISL fusion laser pulses across active hops
      if (observers.length >= 2 && simTimeS - existing.lastRoutePulseS >= 6.0) {
        existing.lastRoutePulseS = simTimeS;
        this.routeTrackPackets(belief, group, oislGraph, simTimeS, 'TRACK_FUSED');
      }
    }
  }

  private routeTrackPackets(
    belief: TrackBelief,
    group: readonly BearingMeasurement[],
    oislGraph: OislGraph,
    simTimeS: number,
    eventType: 'STEREO_LOCK' | 'TRACK_FUSED',
  ): void {
    // Pick fusion anchor that is currently present in OISL graph (preferring first observer)
    const anchor = oislGraph.adjacency.has(belief.fusionAnchorSatId)
      ? belief.fusionAnchorSatId
      : group[0].satelliteId;

    let loggedThisCycle = false;

    for (let i = 0; i < group.length; i++) {
      const src = group[i].satelliteId;
      if (src === anchor) continue;

      const route = findShortestOislRoute(oislGraph, src, anchor);
      if (route && route.hops.length >= 2) {
        this.emitPulse(simTimeS, eventType, route.hops, route.totalLatencyMs, belief.trackId);
        if (!loggedThisCycle) {
          loggedThisCycle = true;
          const hopLabel = route.hops.length > 2 ? ` (${route.hops.length - 1} hops)` : '';
          this.pushLog(
            simTimeS,
            eventType,
            `${src} \u2192 ${anchor} | ${eventType} (${route.totalLatencyMs.toFixed(1)} ms${hopLabel})`,
            {
              sourceSatId: src,
              targetSatId: anchor,
              hops: route.hops,
              latencyMs: route.totalLatencyMs,
              trackId: belief.trackId,
              correlationId: belief.correlationId,
            },
          );
        }
      }
    }

    // Also route a multi-hop fused track relay to the farthest reachable satellite on the mesh
    if (eventType === 'TRACK_FUSED' && !loggedThisCycle) {
      this.broadcastMultiHopFromAnchor(belief, oislGraph, simTimeS, eventType);
    }
  }

  private broadcastMultiHopFromAnchor(
    belief: TrackBelief,
    oislGraph: OislGraph,
    simTimeS: number,
    eventType: CommsEventType,
  ): void {
    const anchor = belief.fusionAnchorSatId;
    if (!oislGraph.adjacency.has(anchor)) return;

    // Pick a reachable distant satellite (>= 2 hops when available) to showcase multi-hop relay
    let bestRoute: { hops: string[]; totalLatencyMs: number } | null = null;
    for (const candidateId of oislGraph.adjacency.keys()) {
      if (candidateId === anchor) continue;
      const route = findShortestOislRoute(oislGraph, anchor, candidateId);
      if (!route) continue;
      if (!bestRoute || route.hops.length > bestRoute.hops.length) {
        bestRoute = route;
      }
    }

    if (bestRoute && bestRoute.hops.length >= 2) {
      this.emitPulse(simTimeS, eventType, bestRoute.hops, bestRoute.totalLatencyMs, belief.trackId);
      const dest = bestRoute.hops[bestRoute.hops.length - 1];
      this.pushLog(
        simTimeS,
        eventType,
        `${anchor} \u2192 ${dest} | ${eventType} (${bestRoute.totalLatencyMs.toFixed(1)} ms, ${
          bestRoute.hops.length - 1
        }h)`,
        {
          sourceSatId: anchor,
          targetSatId: dest,
          hops: bestRoute.hops,
          latencyMs: bestRoute.totalLatencyMs,
          trackId: belief.trackId,
          correlationId: belief.correlationId,
        },
      );
    }
  }

  /** Expire visual laser pulses that have finished traversing their hops. */
  public pruneExpiredPulses(simTimeS: number, maxPulseWindowS = 18.0): void {
    for (let i = this.activePulses.length - 1; i >= 0; i--) {
      if (simTimeS - this.activePulses[i].createdAtSimS > maxPulseWindowS) {
        this.activePulses.splice(i, 1);
      }
    }
  }
}
