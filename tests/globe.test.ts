import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { EARTH_RADIUS_M } from '../src/sim/constants.ts';
import { llaToEcef } from '../src/sim/coords.ts';
import {
  buildNaturalEarthVectorData,
  MIN_ISLAND_AREA_KM2,
  type LonLatRing,
} from '../src/render/continents.ts';
import { ECI_TO_SCENE_SCALE, eciToThree } from '../src/render/coords.ts';

const EARTH_SCENE_RADIUS = EARTH_RADIUS_M * ECI_TO_SCENE_SCALE;

function pointInRing(lonDeg: number, latDeg: number, ring: LonLatRing): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const xi = ring[i][0];
    const yi = ring[i][1];
    const xj = ring[j][0];
    const yj = ring[j][1];
    if (yi > latDeg !== yj > latDeg && lonDeg < ((xj - xi) * (latDeg - yi)) / (yj - yi) + xi) {
      inside = !inside;
    }
  }
  return inside;
}

function isPointOnLand(
  lonDeg: number,
  latDeg: number,
  data: ReturnType<typeof buildNaturalEarthVectorData>,
): boolean {
  for (const poly of data.landPolygons) {
    if (!pointInRing(lonDeg, latDeg, poly.exterior)) continue;
    let inHole = false;
    for (const hole of poly.holes) {
      if (pointInRing(lonDeg, latDeg, hole)) {
        inHole = true;
        break;
      }
    }
    if (!inHole) return true;
  }
  return false;
}

function sphereUvToThreePoint(radius: number, lonDeg: number, latDeg: number): THREE.Vector3 {
  const u = (lonDeg + 180) / 360;
  const v = (latDeg + 90) / 180;
  // Exact Three.js SphereGeometry parametric formula
  const phi = u * Math.PI * 2;
  const theta = (1 - v) * Math.PI;
  return new THREE.Vector3(
    -radius * Math.cos(phi) * Math.sin(theta),
    radius * Math.cos(theta),
    radius * Math.sin(phi) * Math.sin(theta),
  );
}

describe('Natural Earth 1:50m globe vectors & alignment', () => {
  it('decodes offline 50m vector data, filters micro-islands < 500 km^2, and retains major landmasses & islands', () => {
    const data = buildNaturalEarthVectorData();

    expect(data.landPolygons.length).toBeGreaterThan(400);
    expect(data.coastlinePositions.length).toBeGreaterThan(100_000);
    expect(data.borderPositions.length).toBeGreaterThan(10_000);

    for (const poly of data.landPolygons) {
      expect(poly.areaKm2).toBeGreaterThanOrEqual(MIN_ISLAND_AREA_KM2);
    }

    const landPoints: ReadonlyArray<readonly [string, number, number]> = [
      ['Tokyo', 139.69, 35.68],
      ['London', -0.13, 51.51],
      ['Richmond VA', -77.44, 37.54],
      ['Taiwan', 121.0, 23.7],
      ['Hawaii Big Island', -155.5, 19.6],
      ['Iceland', -18.5, 64.9],
      ['Cuba (Havana)', -82.36, 23.11],
      ['New Zealand South Island', 170.5, -43.5],
      ['Madagascar', 46.5, -19.0],
      ['Philippines Luzon', 121.0, 15.5],
      ['Java', 110.0, -7.3],
    ];

    for (const [name, lon, lat] of landPoints) {
      expect(isPointOnLand(lon, lat, data), `${name} (${lat}, ${lon}) must lie on land`).toBe(true);
    }

    const oceanPoints: ReadonlyArray<readonly [string, number, number]> = [
      ['Central Pacific', -140.0, 0.0],
      ['Mid Atlantic', -40.0, 30.0],
    ];

    for (const [name, lon, lat] of oceanPoints) {
      expect(isPointOnLand(lon, lat, data), `${name} (${lat}, ${lon}) must lie in ocean`).toBe(
        false,
      );
    }
  });

  it('has zero antimeridian wrap-around streaks and lies cleanly at R * 1.0015', () => {
    const data = buildNaturalEarthVectorData();
    const expectedR = EARTH_SCENE_RADIUS * 1.0015;

    for (const [label, buf] of [
      ['coastlinePositions', data.coastlinePositions],
      ['borderPositions', data.borderPositions],
    ] as const) {
      expect(buf.length % 6, `${label} must contain complete line segment pairs`).toBe(0);

      for (let i = 0; i < buf.length; i += 6) {
        const x1 = buf[i];
        const y1 = buf[i + 1];
        const z1 = buf[i + 2];
        const x2 = buf[i + 3];
        const y2 = buf[i + 4];
        const z2 = buf[i + 5];

        expect(Number.isFinite(x1) && Number.isFinite(y1) && Number.isFinite(z1)).toBe(true);
        expect(Number.isFinite(x2) && Number.isFinite(y2) && Number.isFinite(z2)).toBe(true);

        const r1 = Math.hypot(x1, y1, z1);
        const r2 = Math.hypot(x2, y2, z2);
        expect(Math.abs(r1 - expectedR)).toBeLessThan(0.002);
        expect(Math.abs(r2 - expectedR)).toBeLessThan(0.002);

        const chord = Math.hypot(x2 - x1, y2 - y1, z2 - z1);
        expect(chord, `${label} segment ${i / 6} chord too long`).toBeLessThan(0.5);
      }
    }
  });

  it('aligns SphereGeometry texture UVs, ECEF coordinates, and 3D coastlines for Tokyo, London, and Richmond VA', () => {
    const data = buildNaturalEarthVectorData();
    const coords = data.coastlinePositions;
    const tmpThree = new THREE.Vector3();

    const cities: ReadonlyArray<{
      name: string;
      lonDeg: number;
      latDeg: number;
      maxCoastDistUnits: number;
    }> = [
      { name: 'Tokyo', lonDeg: 139.69, latDeg: 35.68, maxCoastDistUnits: 0.08 },
      { name: 'London', lonDeg: -0.13, latDeg: 51.51, maxCoastDistUnits: 0.1 },
      { name: 'Richmond VA', lonDeg: -77.44, latDeg: 37.54, maxCoastDistUnits: 0.14 },
    ];

    for (const city of cities) {
      const ecef = llaToEcef({ latDeg: city.latDeg, lonDeg: city.lonDeg, altM: 0 });
      eciToThree(ecef, tmpThree);
      const uvPt = sphereUvToThreePoint(EARTH_SCENE_RADIUS, city.lonDeg, city.latDeg);

      // SphereGeometry equirectangular UV maps identically to our ECEF -> Three.js frame
      expect(
        tmpThree.distanceTo(uvPt),
        `${city.name} UV vs ECEF alignment error`,
      ).toBeLessThan(1e-4);

      // Find nearest 3D coastline vertex on sphere (R * 1.0015)
      let minDist = Infinity;
      for (let i = 0; i < coords.length; i += 3) {
        const d = Math.hypot(coords[i] - tmpThree.x, coords[i + 1] - tmpThree.y, coords[i + 2] - tmpThree.z);
        if (d < minDist) minDist = d;
      }

      expect(
        minDist,
        `${city.name} nearest 3D coastline distance (${(minDist * 1000).toFixed(1)} km)`,
      ).toBeLessThan(city.maxCoastDistUnits);
    }
  });
});
