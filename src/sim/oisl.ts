import {
  DEFAULT_OISL_RELAY_MS,
  EARTH_OCCLUSION_RADIUS_M,
  SPEED_OF_LIGHT_MPS,
} from './constants.ts';
import type { OislLink, OislRoute, SatelliteState } from './interfaces.ts';
import { distanceVec3 } from './math.ts';
import { isSegmentOccludedBySphere } from './occlusion.ts';

export interface OislAdjacencyEdge {
  readonly toId: string;
  readonly distanceM: number;
  readonly latencyMs: number;
}

export interface OislGraph {
  readonly links: OislLink[];
  readonly adjacency: Map<string, OislAdjacencyEdge[]>;
}

/**
 * Compute single-hop OISL optical propagation + switching relay latency [ms].
 *   latencyMs = (distanceM / c) * 1000 + relayMs
 */
export function computeOislHopLatencyMs(
  distanceM: number,
  relayMs: number = DEFAULT_OISL_RELAY_MS,
): number {
  return (distanceM / SPEED_OF_LIGHT_MPS) * 1000 + relayMs;
}

/**
 * Build the instantaneous Optical Inter-Satellite Link (OISL) graph connecting satellite pairs
 * within `maxRangeM` that have unobstructed line-of-sight above R_E + 20 km limb sphere.
 * Also updates each satellite's `neighbors` list in-place.
 */
export function buildOislGraph(
  satellites: readonly SatelliteState[],
  maxRangeM: number,
  relayMs: number = DEFAULT_OISL_RELAY_MS,
  limbRadiusM: number = EARTH_OCCLUSION_RADIUS_M,
): OislGraph {
  const links: OislLink[] = [];
  const adjacency = new Map<string, OislAdjacencyEdge[]>();

  for (let i = 0; i < satellites.length; i++) {
    const sat = satellites[i];
    sat.neighbors.length = 0;
    adjacency.set(sat.id, []);
  }

  for (let i = 0; i < satellites.length; i++) {
    const satA = satellites[i];
    const adjA = adjacency.get(satA.id)!;

    for (let j = i + 1; j < satellites.length; j++) {
      const satB = satellites[j];
      const distM = distanceVec3(satA.position, satB.position);
      if (distM > maxRangeM || distM < 1) continue;
      if (isSegmentOccludedBySphere(satA.position, satB.position, limbRadiusM)) continue;

      const latencyMs = computeOislHopLatencyMs(distM, relayMs);
      links.push({
        fromId: satA.id,
        toId: satB.id,
        distanceM: distM,
        latencyMs,
      });

      satA.neighbors.push(satB.id);
      satB.neighbors.push(satA.id);

      adjA.push({ toId: satB.id, distanceM: distM, latencyMs });
      adjacency.get(satB.id)!.push({ toId: satA.id, distanceM: distM, latencyMs });
    }
  }

  return { links, adjacency };
}

/**
 * Compute shortest-latency multi-hop route between two satellites using Dijkstra's algorithm.
 * Returns null if either satellite is unknown or no connected path exists.
 */
export function findShortestOislRoute(
  graph: OislGraph,
  sourceId: string,
  destId: string,
): OislRoute | null {
  if (!graph.adjacency.has(sourceId) || !graph.adjacency.has(destId)) {
    return null;
  }
  if (sourceId === destId) {
    return {
      hops: [sourceId],
      totalDistanceM: 0,
      totalLatencyMs: 0,
    };
  }

  const distMs = new Map<string, number>();
  const distM = new Map<string, number>();
  const prev = new Map<string, string>();
  const unvisited = new Set<string>();

  for (const id of graph.adjacency.keys()) {
    distMs.set(id, Infinity);
    distM.set(id, 0);
    unvisited.add(id);
  }
  distMs.set(sourceId, 0);

  while (unvisited.size > 0) {
    // Select unvisited node with smallest latency (constellation N <= 24 so O(V^2) is < 500 ops)
    let current: string | null = null;
    let bestLatency = Infinity;
    for (const id of unvisited) {
      const d = distMs.get(id)!;
      if (d < bestLatency) {
        bestLatency = d;
        current = id;
      }
    }

    if (current === null || !Number.isFinite(bestLatency)) {
      break;
    }
    if (current === destId) {
      break;
    }

    unvisited.delete(current);
    const edges = graph.adjacency.get(current)!;
    const curM = distM.get(current)!;

    for (let i = 0; i < edges.length; i++) {
      const edge = edges[i];
      if (!unvisited.has(edge.toId)) continue;
      const altMs = bestLatency + edge.latencyMs;
      if (altMs < distMs.get(edge.toId)!) {
        distMs.set(edge.toId, altMs);
        distM.set(edge.toId, curM + edge.distanceM);
        prev.set(edge.toId, current);
      }
    }
  }

  const totalLatencyMs = distMs.get(destId)!;
  if (!Number.isFinite(totalLatencyMs)) {
    return null;
  }

  const hops: string[] = [];
  let cursor: string | undefined = destId;
  while (cursor !== undefined) {
    hops.push(cursor);
    cursor = prev.get(cursor);
  }
  hops.reverse();

  if (hops[0] !== sourceId) return null;

  return {
    hops,
    totalDistanceM: distM.get(destId)!,
    totalLatencyMs,
  };
}
