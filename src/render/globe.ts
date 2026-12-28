import * as THREE from 'three';
import { EARTH_RADIUS_M } from '../sim/constants.ts';
import { llaToEcef } from '../sim/coords.ts';
import {
  buildNaturalEarthVectorData,
  type LonLatRing,
  type NaturalEarthVectorData,
} from './continents.ts';
import { earthRotationYRad, ECI_TO_SCENE_SCALE, eciToThree } from './coords.ts';

export interface TacticalGlobe {
  /** Root rotating Earth group (ECEF frame rotated by omega_E * t about +Y). */
  readonly earthGroup: THREE.Group;
  /** Raycast target sphere mesh for Click-to-Launch. */
  readonly earthSphere: THREE.Mesh;
  /** Atmospheric limb halo mesh (non-rotating ECI shell). */
  readonly atmosphereMesh: THREE.Mesh;
  /** Toggle internal country border visibility. */
  setBordersVisible(visible: boolean): void;
  /** Update Earth rotation angle for simulation time t [s]. */
  update(simTimeS: number): void;
  /** Dispose GPU resources. */
  dispose(): void;
}

const EARTH_SCENE_RADIUS = EARTH_RADIUS_M * ECI_TO_SCENE_SCALE; // 6.371 units
const TEXTURE_WIDTH = 4096;
const TEXTURE_HEIGHT = 2048;

interface RingSubpath {
  readonly minX: number;
  readonly maxX: number;
  readonly isPolarSpan: boolean;
  readonly startLon: number;
  readonly endLon: number;
  readonly points: ReadonlyArray<readonly [number, number]>;
}

/**
 * Unwrap a GeoJSON [lonDeg, latDeg] ring across the antimeridian so canvas strokes/fills
 * never produce globe-spanning horizontal streaks, and detect pole-spanning rings (Antarctica).
 */
function prepareRingSubpath(ring: LonLatRing): RingSubpath | null {
  if (ring.length < 3) return null;

  const startLon = ring[0][0];
  let unwrappedLon = startLon;
  let prevRawLon = startLon;
  let minLon = startLon;
  let maxLon = startLon;

  const points: Array<readonly [number, number]> = [[startLon, ring[0][1]]];

  for (let i = 1; i < ring.length; i++) {
    const rawLon = ring[i][0];
    const lat = ring[i][1];
    let dLon = rawLon - prevRawLon;
    if (dLon > 180) dLon -= 360;
    else if (dLon < -180) dLon += 360;
    unwrappedLon += dLon;
    prevRawLon = rawLon;
    if (unwrappedLon < minLon) minLon = unwrappedLon;
    if (unwrappedLon > maxLon) maxLon = unwrappedLon;
    points.push([unwrappedLon, lat]);
  }

  const endLon = unwrappedLon;
  const isPolarSpan = Math.abs(endLon - startLon) > 300;
  return {
    minX: ((minLon + 180) / 360) * TEXTURE_WIDTH,
    maxX: ((maxLon + 180) / 360) * TEXTURE_WIDTH,
    isPolarSpan,
    startLon,
    endLon,
    points,
  };
}

/**
 * Rasterize filtered Natural Earth 1:50m land polygons once at startup onto an offscreen
 * 4096x2048 equirectangular canvas (#040812 ocean, #0f1d33 land). Aligned identically with
 * Three.js SphereGeometry UV mapping and our ECEF prime-meridian / lat-lon convention.
 */
function createProceduralEarthTexture(
  vectorData: NaturalEarthVectorData,
  maxAnisotropy: number,
): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = TEXTURE_WIDTH;
  canvas.height = TEXTURE_HEIGHT;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Could not acquire 2D canvas context for procedural Earth texture');
  }

  // Deep obsidian ocean fill
  ctx.fillStyle = '#040812';
  ctx.fillRect(0, 0, TEXTURE_WIDTH, TEXTURE_HEIGHT);

  const traceSubpath = (sub: RingSubpath, offsetX: number) => {
    const pts = sub.points;
    const toX = (lonDeg: number) => ((lonDeg + 180) / 360) * TEXTURE_WIDTH + offsetX;
    const toY = (latDeg: number) => ((90 - latDeg) / 180) * TEXTURE_HEIGHT;

    ctx.moveTo(toX(pts[0][0]), toY(pts[0][1]));
    for (let i = 1; i < pts.length; i++) {
      ctx.lineTo(toX(pts[i][0]), toY(pts[i][1]));
    }

    // Close Antarctica smoothly along the South Pole edge (y = TEXTURE_HEIGHT)
    if (sub.isPolarSpan) {
      ctx.lineTo(toX(sub.endLon), TEXTURE_HEIGHT);
      ctx.lineTo(toX(sub.startLon), TEXTURE_HEIGHT);
    }
    ctx.closePath();
  };

  ctx.fillStyle = '#0f1d33';

  for (let i = 0; i < vectorData.landPolygons.length; i++) {
    const poly = vectorData.landPolygons[i];
    const extSub = prepareRingSubpath(poly.exterior);
    if (!extSub) continue;

    const holeSubs: RingSubpath[] = [];
    for (let h = 0; h < poly.holes.length; h++) {
      const hs = prepareRingSubpath(poly.holes[h]);
      if (hs) holeSubs.push(hs);
    }

    const offsets: number[] = [0];
    if (!extSub.isPolarSpan) {
      if (extSub.minX < 0) offsets.push(TEXTURE_WIDTH);
      if (extSub.maxX > TEXTURE_WIDTH) offsets.push(-TEXTURE_WIDTH);
    } else if (extSub.endLon < extSub.startLon) {
      // Westward polar wrap (-180 -> -540): shift +TEXTURE_WIDTH into [0, W]
      offsets.push(TEXTURE_WIDTH);
    }

    for (let o = 0; o < offsets.length; o++) {
      const offsetX = offsets[o];
      ctx.beginPath();
      traceSubpath(extSub, offsetX);
      for (let h = 0; h < holeSubs.length; h++) {
        traceSubpath(holeSubs[h], offsetX);
      }
      ctx.fill('evenodd');
    }
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.ClampToEdgeWrapping;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.generateMipmaps = true;
  texture.anisotropy = Math.min(Math.max(maxAnisotropy, 1), 16);
  texture.needsUpdate = true;
  return texture;
}

/**
 * Create the high-resolution hybrid tactical Earth globe:
 * - Natural Earth 1:50m filled land polygons on a 4096x2048 CanvasTexture (#0f1d33 over #040812)
 * - Faint 15-degree lat/lon graticule grid (at R * 1.0010)
 * - Merged 3D vector internal country borders (#1d354f at ~35% opacity, toggleable)
 * - Merged 3D vector coastlines (#386996 at R * 1.0015 + subtle additive rim accent)
 * - Soft blue Fresnel atmospheric rim shader
 */
export function createTacticalGlobe(maxAnisotropy = 8): TacticalGlobe {
  const earthGroup = new THREE.Group();
  earthGroup.name = 'earth-ecef-group';

  const vectorData = buildNaturalEarthVectorData();
  const earthTexture = createProceduralEarthTexture(vectorData, maxAnisotropy);

  // 1. Tactical Earth sphere with high-res 4096x2048 Natural Earth 50m land-fill texture
  const sphereGeo = new THREE.SphereGeometry(EARTH_SCENE_RADIUS, 96, 64);
  const sphereMat = new THREE.MeshPhongMaterial({
    color: 0xffffff,
    map: earthTexture,
    emissive: 0xffffff,
    emissiveMap: earthTexture,
    emissiveIntensity: 0.7,
    specular: 0x10253d,
    shininess: 16,
    polygonOffset: true,
    polygonOffsetFactor: 1,
    polygonOffsetUnits: 1,
  });
  const earthSphere = new THREE.Mesh(sphereGeo, sphereMat);
  earthSphere.name = 'earth-surface-sphere';
  earthGroup.add(earthSphere);

  // 2. Faint lat/lon graticule lines slightly below borders/coastlines (R * 1.0010)
  const graticuleAltM = EARTH_RADIUS_M * 0.001;
  const minorPositions: number[] = [];
  const majorPositions: number[] = [];

  const tmpThree = new THREE.Vector3();
  const tmpEcef = { x: 0, y: 0, z: 0 };

  const pushPoint = (target: number[], latDeg: number, lonDeg: number, altM: number) => {
    llaToEcef({ latDeg, lonDeg, altM }, tmpEcef);
    eciToThree(tmpEcef, tmpThree);
    target.push(tmpThree.x, tmpThree.y, tmpThree.z);
  };

  for (let lat = -75; lat <= 75; lat += 15) {
    const bucket = lat === 0 ? majorPositions : minorPositions;
    const step = 3;
    for (let lon = -180; lon < 180; lon += step) {
      pushPoint(bucket, lat, lon, graticuleAltM);
      pushPoint(bucket, lat, lon + step, graticuleAltM);
    }
  }

  for (let lon = -180; lon < 180; lon += 15) {
    const bucket = lon === 0 ? majorPositions : minorPositions;
    const step = 3;
    for (let lat = -84; lat < 84; lat += step) {
      pushPoint(bucket, lat, lon, graticuleAltM);
      pushPoint(bucket, lat + step, lon, graticuleAltM);
    }
  }

  const minorGeo = new THREE.BufferGeometry();
  minorGeo.setAttribute('position', new THREE.Float32BufferAttribute(minorPositions, 3));
  const minorMat = new THREE.LineBasicMaterial({
    color: 0x162d47,
    transparent: true,
    opacity: 0.2,
    depthWrite: false,
  });
  const minorGrid = new THREE.LineSegments(minorGeo, minorMat);
  minorGrid.raycast = () => {};
  earthGroup.add(minorGrid);

  const majorGeo = new THREE.BufferGeometry();
  majorGeo.setAttribute('position', new THREE.Float32BufferAttribute(majorPositions, 3));
  const majorMat = new THREE.LineBasicMaterial({
    color: 0x224569,
    transparent: true,
    opacity: 0.32,
    depthWrite: false,
  });
  const majorGrid = new THREE.LineSegments(majorGeo, majorMat);
  majorGrid.raycast = () => {};
  earthGroup.add(majorGrid);

  // 3. Single merged 3D internal country borders (very faint #1d354f at ~35% opacity)
  const borderGeo = new THREE.BufferGeometry();
  borderGeo.setAttribute('position', new THREE.BufferAttribute(vectorData.borderPositions, 3));
  const borderMat = new THREE.LineBasicMaterial({
    color: 0x1d354f,
    transparent: true,
    opacity: 0.35,
    depthWrite: false,
  });
  const borderLines = new THREE.LineSegments(borderGeo, borderMat);
  borderLines.name = 'earth-country-borders';
  borderLines.raycast = () => {};
  earthGroup.add(borderLines);

  // 4. Single merged 3D Natural Earth 50m coastlines (#386996 at R * 1.0015)
  const coastGeo = new THREE.BufferGeometry();
  coastGeo.setAttribute('position', new THREE.BufferAttribute(vectorData.coastlinePositions, 3));
  const coastMat = new THREE.LineBasicMaterial({
    color: 0x386996,
    transparent: true,
    opacity: 0.96,
    depthWrite: false,
  });
  const coastLines = new THREE.LineSegments(coastGeo, coastMat);
  coastLines.name = 'earth-coastlines';
  coastLines.raycast = () => {};
  earthGroup.add(coastLines);

  // Subtle luminous glow accent pass sharing the same geometry (zero extra vertex data)
  const coastGlowMat = new THREE.LineBasicMaterial({
    color: 0x4b8ec2,
    transparent: true,
    opacity: 0.16,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const coastGlowLines = new THREE.LineSegments(coastGeo, coastGlowMat);
  coastGlowLines.raycast = () => {};
  earthGroup.add(coastGlowLines);

  // Subtle North/South spin axis ticks
  const axisGeo = new THREE.BufferGeometry();
  const axisPositions = new Float32Array([
    0, EARTH_SCENE_RADIUS * 1.005, 0,
    0, EARTH_SCENE_RADIUS * 1.08, 0,
    0, -EARTH_SCENE_RADIUS * 1.005, 0,
    0, -EARTH_SCENE_RADIUS * 1.08, 0,
  ]);
  axisGeo.setAttribute('position', new THREE.BufferAttribute(axisPositions, 3));
  const axisMat = new THREE.LineBasicMaterial({
    color: 0x2a4d73,
    transparent: true,
    opacity: 0.42,
  });
  const axisLines = new THREE.LineSegments(axisGeo, axisMat);
  axisLines.raycast = () => {};
  earthGroup.add(axisLines);

  // 5. Soft blue Fresnel atmospheric limb halo (ECI shell around globe)
  const atmoGeo = new THREE.SphereGeometry(EARTH_SCENE_RADIUS * 1.055, 64, 48);
  const atmoMat = new THREE.ShaderMaterial({
    uniforms: {
      uGlowColor: { value: new THREE.Color(0x38bdf8) },
    },
    vertexShader: /* glsl */ `
      varying vec3 vNormalWorld;
      varying vec3 vViewDir;
      void main() {
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vNormalWorld = normalize(mat3(modelMatrix) * normal);
        vViewDir = normalize(cameraPosition - worldPos.xyz);
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uGlowColor;
      varying vec3 vNormalWorld;
      varying vec3 vViewDir;
      void main() {
        float ndotv = dot(normalize(vNormalWorld), normalize(vViewDir));
        float rim = clamp(1.0 + ndotv, 0.0, 1.0);
        float intensity = pow(rim, 3.8) * 0.58;
        gl_FragColor = vec4(uGlowColor, intensity);
      }
    `,
    side: THREE.BackSide,
    blending: THREE.AdditiveBlending,
    transparent: true,
    depthWrite: false,
  });
  const atmosphereMesh = new THREE.Mesh(atmoGeo, atmoMat);
  atmosphereMesh.name = 'earth-atmosphere-halo';
  atmosphereMesh.raycast = () => {};

  // Inner surface blue rim highlight
  const rimGeo = new THREE.SphereGeometry(EARTH_SCENE_RADIUS * 1.003, 64, 48);
  const rimMat = new THREE.ShaderMaterial({
    uniforms: {
      uRimColor: { value: new THREE.Color(0x2b95d6) },
    },
    vertexShader: /* glsl */ `
      varying vec3 vNormalWorld;
      varying vec3 vViewDir;
      void main() {
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vNormalWorld = normalize(mat3(modelMatrix) * normal);
        vViewDir = normalize(cameraPosition - worldPos.xyz);
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uRimColor;
      varying vec3 vNormalWorld;
      varying vec3 vViewDir;
      void main() {
        float ndotv = clamp(dot(normalize(vNormalWorld), normalize(vViewDir)), 0.0, 1.0);
        float fresnel = pow(1.0 - ndotv, 4.4) * 0.44;
        gl_FragColor = vec4(uRimColor, fresnel);
      }
    `,
    blending: THREE.AdditiveBlending,
    transparent: true,
    depthWrite: false,
  });
  const innerRim = new THREE.Mesh(rimGeo, rimMat);
  innerRim.raycast = () => {};
  earthGroup.add(innerRim);

  const setBordersVisible = (visible: boolean) => {
    borderLines.visible = visible;
  };

  const update = (simTimeS: number) => {
    earthGroup.rotation.y = earthRotationYRad(simTimeS);
  };

  const dispose = () => {
    earthTexture.dispose();
    sphereGeo.dispose();
    sphereMat.dispose();
    minorGeo.dispose();
    minorMat.dispose();
    majorGeo.dispose();
    majorMat.dispose();
    borderGeo.dispose();
    borderMat.dispose();
    coastGeo.dispose();
    coastMat.dispose();
    coastGlowMat.dispose();
    axisGeo.dispose();
    axisMat.dispose();
    atmoGeo.dispose();
    atmoMat.dispose();
    rimGeo.dispose();
    rimMat.dispose();
  };

  return { earthGroup, earthSphere, atmosphereMesh, setBordersVisible, update, dispose };
}
