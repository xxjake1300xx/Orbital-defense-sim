import * as THREE from 'three';
import * as topojson from 'topojson-client';
import type {
  GeometryCollection as GeoJsonGeometryCollection,
  LineString,
  MultiLineString,
  MultiPolygon,
  Polygon,
} from 'geojson';
import type { GeometryCollection, Topology } from 'topojson-specification';
import countries50mRaw from 'world-atlas/countries-50m.json';
import { DEG_TO_RAD, EARTH_RADIUS_M } from '../sim/constants.ts';
import { llaToEcef, normalizeLonDeg } from '../sim/coords.ts';
import { eciToThree } from './coords.ts';

/**
 * Offline Natural Earth 1:50m vector geography decoder & area filter.
 *
 * Uses GeoJSON coordinate order [lonDeg, latDeg] throughout decoded rings, matching
 * `world-atlas/countries-50m.json`. Filters out minor micro-islands (< 500 km^2) while
 * retaining every continent and major/medium island (Japan, Philippines, Taiwan, Hawaii,
 * Iceland, UK, Cuba, New Zealand, Madagascar, Indonesia, Caribbean).
 */

export const MIN_ISLAND_AREA_KM2 = 500;
const EARTH_RADIUS_KM = EARTH_RADIUS_M * 1e-3;
const COASTLINE_ALT_M = EARTH_RADIUS_M * 0.0015;
const BORDER_ALT_M = EARTH_RADIUS_M * 0.00145;
const MAX_SEGMENT_STEP_DEG = 1.5;
const MIN_OPEN_LINE_LENGTH_KM = 80;

/** GeoJSON coordinate pair in [lonDeg, latDeg] order. */
export type LonLat = readonly [number, number];
export type LonLatRing = ReadonlyArray<LonLat>;

export interface FilteredLandPolygon {
  readonly exterior: LonLatRing;
  readonly holes: ReadonlyArray<LonLatRing>;
  readonly areaKm2: number;
}

export interface NaturalEarthVectorData {
  readonly landPolygons: ReadonlyArray<FilteredLandPolygon>;
  readonly coastlinePositions: Float32Array;
  readonly borderPositions: Float32Array;
}

type WorldAtlasTopology = Topology<{
  countries: GeometryCollection;
  land: GeometryCollection;
}>;

/**
 * Approximate spherical polygon ring area [km^2] using the spherical-excess formula
 * on sphere R_E = 6,371 km (handles antimeridian crossings cleanly).
 */
export function sphericalRingAreaKm2(ring: LonLatRing): number {
  const n = ring.length;
  if (n < 3) return 0;

  let sum = 0;
  for (let i = 0; i < n; i++) {
    const p1 = ring[i];
    const p2 = ring[(i + 1) % n];
    let dLon = (p2[0] - p1[0]) * DEG_TO_RAD;
    if (dLon > Math.PI) dLon -= 2 * Math.PI;
    else if (dLon < -Math.PI) dLon += 2 * Math.PI;
    sum += dLon * (2 + Math.sin(p1[1] * DEG_TO_RAD) + Math.sin(p2[1] * DEG_TO_RAD));
  }
  return Math.abs(sum) * 0.5 * EARTH_RADIUS_KM * EARTH_RADIUS_KM;
}

/**
 * Approximate great-circle polyline length [km] for filtering tiny unclosed coastline fragments.
 */
function polylineLengthKm(line: LonLatRing): number {
  let total = 0;
  for (let i = 0; i < line.length - 1; i++) {
    const [lon1, lat1] = line[i];
    const [lon2, lat2] = line[i + 1];
    const phi1 = lat1 * DEG_TO_RAD;
    const phi2 = lat2 * DEG_TO_RAD;
    const dPhi = phi2 - phi1;
    let dLon = (lon2 - lon1) * DEG_TO_RAD;
    if (dLon > Math.PI) dLon -= 2 * Math.PI;
    else if (dLon < -Math.PI) dLon += 2 * Math.PI;
    const sPhi = Math.sin(dPhi * 0.5);
    const sLon = Math.sin(dLon * 0.5);
    const a = sPhi * sPhi + Math.cos(phi1) * Math.cos(phi2) * sLon * sLon;
    const c = 2 * Math.atan2(Math.sqrt(Math.min(1, Math.max(0, a))), Math.sqrt(Math.min(1, Math.max(0, 1 - a))));
    total += EARTH_RADIUS_KM * c;
  }
  return total;
}

function appendLinesTo3DArray(
  lines: ReadonlyArray<LonLatRing>,
  altM: number,
  filterMicroIslands: boolean,
): Float32Array {
  const out: number[] = [];
  const tmpEcef = { x: 0, y: 0, z: 0 };
  const tmpThree = new THREE.Vector3();

  for (let lIdx = 0; lIdx < lines.length; lIdx++) {
    const line = lines[lIdx];
    if (line.length < 2) continue;

    if (filterMicroIslands) {
      const first = line[0];
      const last = line[line.length - 1];
      const isClosed = Math.hypot(first[0] - last[0], first[1] - last[1]) < 0.01;
      const isAntimeridianLoop = Math.abs(first[0]) > 179.5 && Math.abs(last[0]) > 179.5;
      const areaKm2 = sphericalRingAreaKm2(line);

      if ((isClosed || isAntimeridianLoop) && areaKm2 < MIN_ISLAND_AREA_KM2) {
        continue;
      }
      if (!isClosed && areaKm2 < MIN_ISLAND_AREA_KM2 && polylineLengthKm(line) < MIN_OPEN_LINE_LENGTH_KM) {
        continue;
      }
    }

    for (let i = 0; i < line.length - 1; i++) {
      const [lon1, lat1] = line[i];
      const [lon2, lat2] = line[i + 1];

      // Skip artificial South Pole seam rings (e.g., lat <= -89.85 in Natural Earth)
      if (lat1 <= -89.85 && lat2 <= -89.85) continue;

      // Skip artificial vertical +-180 seam cut edges created by pre-clipped TopoJSON
      if (Math.abs(lon1) >= 179.95 && Math.abs(lon2) >= 179.95 && Math.abs(lat2 - lat1) > 0.2) {
        continue;
      }

      // Unwrap genuine short antimeridian crossings (e.g., 179.87 -> -180 becomes dLon = +0.13)
      let dLon = lon2 - lon1;
      if (dLon > 180) dLon -= 360;
      else if (dLon < -180) dLon += 360;

      // Guard against any pathological cross-map jump
      if (Math.abs(dLon) > 90) continue;

      const dLat = lat2 - lat1;
      const distDeg = Math.hypot(dLat, dLon);
      const subSteps = distDeg > MAX_SEGMENT_STEP_DEG ? Math.ceil(distDeg / MAX_SEGMENT_STEP_DEG) : 1;

      for (let s = 0; s < subSteps; s++) {
        const t0 = s / subSteps;
        const t1 = (s + 1) / subSteps;

        llaToEcef(
          {
            latDeg: lat1 + dLat * t0,
            lonDeg: normalizeLonDeg(lon1 + dLon * t0),
            altM,
          },
          tmpEcef,
        );
        eciToThree(tmpEcef, tmpThree);
        out.push(tmpThree.x, tmpThree.y, tmpThree.z);

        llaToEcef(
          {
            latDeg: lat1 + dLat * t1,
            lonDeg: normalizeLonDeg(lon1 + dLon * t1),
            altM,
          },
          tmpEcef,
        );
        eciToThree(tmpEcef, tmpThree);
        out.push(tmpThree.x, tmpThree.y, tmpThree.z);
      }
    }
  }

  return new Float32Array(out);
}

let cachedVectorData: NaturalEarthVectorData | null = null;

/**
 * Decode, filter (< 500 km^2 islets dropped), and build merged 3D LineSegments buffers
 * for Natural Earth 1:50m land polygons, coastlines, and internal country borders.
 * Cached after first call for zero redundant startup work.
 */
export function buildNaturalEarthVectorData(): NaturalEarthVectorData {
  if (cachedVectorData) return cachedVectorData;

  const topology = countries50mRaw as unknown as WorldAtlasTopology;

  // 1. Decode & filter land polygons for the 4096x2048 equirectangular land-fill canvas
  const landGeo = topojson.feature(topology, topology.objects.land);
  const rawPolygons: Array<ReadonlyArray<LonLatRing>> = [];

  const collectGeom = (geom: Polygon | MultiPolygon | GeoJsonGeometryCollection) => {
    if (geom.type === 'Polygon') {
      rawPolygons.push(geom.coordinates as unknown as ReadonlyArray<LonLatRing>);
    } else if (geom.type === 'MultiPolygon') {
      for (const poly of geom.coordinates) {
        rawPolygons.push(poly as unknown as ReadonlyArray<LonLatRing>);
      }
    } else if (geom.type === 'GeometryCollection') {
      for (const child of geom.geometries) {
        if (child.type === 'Polygon' || child.type === 'MultiPolygon' || child.type === 'GeometryCollection') {
          collectGeom(child);
        }
      }
    }
  };

  if (landGeo.type === 'FeatureCollection') {
    for (const f of landGeo.features) {
      if (f.geometry.type === 'Polygon' || f.geometry.type === 'MultiPolygon' || f.geometry.type === 'GeometryCollection') {
        collectGeom(f.geometry);
      }
    }
  }

  const landPolygons: FilteredLandPolygon[] = [];
  for (let i = 0; i < rawPolygons.length; i++) {
    const poly = rawPolygons[i];
    if (poly.length === 0) continue;
    const exterior = poly[0];
    const areaKm2 = sphericalRingAreaKm2(exterior);
    if (areaKm2 < MIN_ISLAND_AREA_KM2) continue;

    const holes: LonLatRing[] = [];
    for (let h = 1; h < poly.length; h++) {
      if (sphericalRingAreaKm2(poly[h]) >= MIN_ISLAND_AREA_KM2) {
        holes.push(poly[h]);
      }
    }

    landPolygons.push({ exterior, holes, areaKm2 });
  }

  // 2. Extract outer coastlines via topojson.mesh (a === b) and drop micro-islands
  const coastlineMesh = topojson.mesh(
    topology,
    topology.objects.countries,
    (a, b) => a === b,
  ) as MultiLineString | LineString;
  const coastLines: ReadonlyArray<LonLatRing> =
    coastlineMesh.type === 'MultiLineString'
      ? (coastlineMesh.coordinates as unknown as ReadonlyArray<LonLatRing>)
      : [coastlineMesh.coordinates as unknown as LonLatRing];
  const coastlinePositions = appendLinesTo3DArray(coastLines, COASTLINE_ALT_M, true);

  // 3. Extract internal country borders via topojson.mesh (a !== b)
  const borderMesh = topojson.mesh(
    topology,
    topology.objects.countries,
    (a, b) => a !== b,
  ) as MultiLineString | LineString;
  const borderLines: ReadonlyArray<LonLatRing> =
    borderMesh.type === 'MultiLineString'
      ? (borderMesh.coordinates as unknown as ReadonlyArray<LonLatRing>)
      : [borderMesh.coordinates as unknown as LonLatRing];
  const borderPositions = appendLinesTo3DArray(borderLines, BORDER_ALT_M, false);

  cachedVectorData = { landPolygons, coastlinePositions, borderPositions };
  return cachedVectorData;
}
