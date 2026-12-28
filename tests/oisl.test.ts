import { describe, expect, it } from 'vitest';
import {
  DEFAULT_OISL_RELAY_MS,
  EARTH_RADIUS_M,
  FIXED_PHYSICS_DT_S,
  SPEED_OF_LIGHT_MPS,
} from '../src/sim/constants.ts';
import { resolveWalkerDeltaConfig } from '../src/sim/constellation.ts';
import { SimulationEngine } from '../src/sim/engine.ts';
import type { SatelliteState } from '../src/sim/interfaces.ts';
import {
  buildOislGraph,
  computeOislHopLatencyMs,
  findShortestOislRoute,
} from '../src/sim/oisl.ts';

function makeSat(id: string, index: number, x: number, y: number, z: number): SatelliteState {
  return {
    id,
    index,
    planeIndex: 0,
    slotInPlane: index,
    raanRad: 0,
    inclinationRad: 0,
    nominalAltitudeM: 3_000_000,
    position: { x, y, z },
    velocity: { x: 0, y: 0, z: 0 },
    neighbors: [],
    observingIds: [],
  };
}

describe('OISL mesh topology & Dijkstra shortest-path routing', () => {
  const r = EARTH_RADIUS_M + 3_000_000; // 9,371 km

  it('routes direct single-hop link with exact light-speed + relay latency', () => {
    // 60 deg apart in equatorial plane -> chord = r = 9,371 km, midpoint radius = r * cos(30) = 8,115 km > R_occ
    const s1 = makeSat('SAT-01', 0, r, 0, 0);
    const s2 = makeSat('SAT-02', 1, r * Math.cos(Math.PI / 3), r * Math.sin(Math.PI / 3), 0);

    const graph = buildOislGraph([s1, s2], 12_000_000, DEFAULT_OISL_RELAY_MS);
    expect(graph.links).toHaveLength(1);
    expect(s1.neighbors).toEqual(['SAT-02']);

    const route = findShortestOislRoute(graph, 'SAT-01', 'SAT-02');
    expect(route).not.toBeNull();
    expect(route!.hops).toEqual(['SAT-01', 'SAT-02']);
    expect(route!.totalDistanceM).toBeCloseTo(r, 2);

    const expectedLatency = (r / SPEED_OF_LIGHT_MPS) * 1000 + DEFAULT_OISL_RELAY_MS;
    expect(route!.totalLatencyMs).toBeCloseTo(expectedLatency, 6);
    expect(computeOislHopLatencyMs(r, DEFAULT_OISL_RELAY_MS)).toBeCloseTo(expectedLatency, 6);
  });

  it('routes multi-hop around Earth when direct antipodal link is Earth-occluded', () => {
    // 4 satellites around equatorial ring at 0, 90, 180, 270 deg
    // Adjacent chord = r * sqrt(2) = 13,252 km, midpoint radius = r / sqrt(2) = 6,626 km > R_occ (6,391 km)
    // Opposite chord (0 -> 180) passes straight through Earth center -> OCCLUDED!
    const s0 = makeSat('SAT-00', 0, r, 0, 0);
    const s1 = makeSat('SAT-01', 1, 0, r, 0);
    const s2 = makeSat('SAT-02', 2, -r, 0, 0);
    const s3 = makeSat('SAT-03', 3, 0, -r, 0);

    const graph = buildOislGraph([s0, s1, s2, s3], 14_000_000, 2.0);
    // Exactly 4 perimeter links; diagonals blocked by Earth
    expect(graph.links).toHaveLength(4);
    expect(s0.neighbors).not.toContain('SAT-02');

    const route = findShortestOislRoute(graph, 'SAT-00', 'SAT-02');
    expect(route).not.toBeNull();
    expect(route!.hops).toHaveLength(3); // 2 hops around Earth
    expect(route!.hops[0]).toBe('SAT-00');
    expect(route!.hops[2]).toBe('SAT-02');
    expect(['SAT-01', 'SAT-03']).toContain(route!.hops[1]);

    const expectedTwoHopMs = 2 * computeOislHopLatencyMs(r * Math.SQRT2, 2.0);
    expect(route!.totalLatencyMs).toBeCloseTo(expectedTwoHopMs, 6);
  });

  it('handles disconnected graphs cleanly by returning null', () => {
    // Two antipodal satellites with no relay intermediaries
    const s1 = makeSat('SAT-01', 0, r, 0, 0);
    const s2 = makeSat('SAT-02', 1, -r, 0, 0);

    const graph = buildOislGraph([s1, s2], 12_000_000, 2.0);
    expect(graph.links).toHaveLength(0);
    expect(findShortestOislRoute(graph, 'SAT-01', 'SAT-02')).toBeNull();
    expect(findShortestOislRoute(graph, 'SAT-01', 'UNKNOWN')).toBeNull();
  });

  it('tags track-related CommsLogEntry records with trackId, sourceSatId, targetSatId, and hop routes', () => {
    const engine = new SimulationEngine({
      seed: 303,
      walkerDelta: resolveWalkerDeltaConfig(12, 3000, 60),
    });
    engine.launchMissile({
      launchLatDeg: 35,
      launchLonDeg: 15,
      targetLatDeg: 50,
      targetLonDeg: 70,
    });

    for (let i = 0; i < 240 / FIXED_PHYSICS_DT_S; i++) {
      engine.stepFixed(FIXED_PHYSICS_DT_S);
    }

    const log = engine.getCommsLog();
    expect(log.length).toBeGreaterThan(0);

    const tracks = engine.getTracks();
    expect(tracks.length).toBeGreaterThanOrEqual(1);
    const trackId = tracks[0].trackId;

    const stereoEntries = log.filter((e) => e.type === 'STEREO_LOCK');
    expect(stereoEntries.length).toBeGreaterThan(0);
    for (const entry of stereoEntries) {
      expect(entry.trackId).toBe(trackId);
      expect(entry.sourceSatId).toBeTruthy();
      expect(entry.targetSatId).toBeTruthy();
      expect(entry.hops).toBeDefined();
      expect(entry.hops!.length).toBeGreaterThanOrEqual(2);
    }

    const fusedEntries = log.filter((e) => e.type === 'TRACK_FUSED');
    expect(fusedEntries.length).toBeGreaterThan(0);
    for (const entry of fusedEntries) {
      expect(entry.trackId).toBe(trackId);
      expect(entry.sourceSatId).toBeTruthy();
      expect(entry.targetSatId).toBeTruthy();
      expect(entry.hops).toBeDefined();
      expect(entry.hops!.length).toBeGreaterThanOrEqual(2);
    }

    const convergedEntries = log.filter((e) => e.type === 'EKF_CONVERGED');
    expect(convergedEntries.length).toBeGreaterThan(0);
    for (const entry of convergedEntries) {
      expect(entry.trackId).toBe(trackId);
      expect(entry.sourceSatId).toBeTruthy();
    }
  });
});
