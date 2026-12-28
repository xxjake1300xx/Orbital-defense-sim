import * as THREE from 'three';
import { EARTH_RADIUS_M } from '../sim/constants.ts';
import { llaToEcef, normalizeLonDeg } from '../sim/coords.ts';
import { CONTINENT_OUTLINES, type CoastlineRing } from './continents.ts';
import { earthRotationYRad, ECI_TO_SCENE_SCALE, eciToThree } from './coords.ts';

export interface TacticalGlobe {
  /** Root rotating Earth group (ECEF frame rotated by omega_E * t about +Y). */
  readonly earthGroup: THREE.Group;
  /** Raycast target sphere mesh for Click-to-Launch. */
  readonly earthSphere: THREE.Mesh;
  /** Atmospheric limb halo mesh (non-rotating ECI shell). */
  readonly atmosphereMesh: THREE.Mesh;
  /** Update Earth rotation angle for simulation time t [s]. */
  update(simTimeS: number): void;
  /** Dispose GPU resources. */
  dispose(): void;
}

const EARTH_SCENE_RADIUS = EARTH_RADIUS_M * ECI_TO_SCENE_SCALE; // 6.371 units
const TEXTURE_WIDTH = 2048;
const TEXTURE_HEIGHT = 1024;

function isOpenPolarRim(ring: CoastlineRing): boolean {
  if (ring.length < 3) return false;
  return ring[0][1] === -180 && ring[ring.length - 1][1] === 180;
}

/**
 * Rasterize filled dark slate-blue land polygons (#0e1b30) over deeper obsidian
 * oceans (#040812) with subtle glowing cyan-slate coastline accents (#2a4d73).
 * Zero external image or network dependencies.
 */
function createProceduralEarthTexture(): THREE.CanvasTexture {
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

  const traceRingPath = (ring: CoastlineRing, offsetX: number) => {
    const firstLat = ring[0][0];
    const firstLon = ring[0][1];
    let unwrappedLon = firstLon;
    let prevRawLon = firstLon;

    const toX = (lonDeg: number) => ((lonDeg + 180) / 360) * TEXTURE_WIDTH + offsetX;
    const toY = (latDeg: number) => ((90 - latDeg) / 180) * TEXTURE_HEIGHT;

    ctx.beginPath();
    ctx.moveTo(toX(unwrappedLon), toY(firstLat));

    for (let i = 1; i < ring.length; i++) {
      const [lat, rawLon] = ring[i];
      let dLon = rawLon - prevRawLon;
      if (dLon > 180) dLon -= 360;
      else if (dLon < -180) dLon += 360;
      unwrappedLon += dLon;
      prevRawLon = rawLon;
      ctx.lineTo(toX(unwrappedLon), toY(lat));
    }

    if (isOpenPolarRim(ring)) {
      ctx.lineTo(toX(180), TEXTURE_HEIGHT);
      ctx.lineTo(toX(-180), TEXTURE_HEIGHT);
    }
    ctx.closePath();
  };

  const getUnwrappedBoundsX = (ring: CoastlineRing): [number, number] => {
    let unwrappedLon = ring[0][1];
    let prevRawLon = ring[0][1];
    let minLon = unwrappedLon;
    let maxLon = unwrappedLon;
    for (let i = 1; i < ring.length; i++) {
      const rawLon = ring[i][1];
      let dLon = rawLon - prevRawLon;
      if (dLon > 180) dLon -= 360;
      else if (dLon < -180) dLon += 360;
      unwrappedLon += dLon;
      prevRawLon = rawLon;
      if (unwrappedLon < minLon) minLon = unwrappedLon;
      if (unwrappedLon > maxLon) maxLon = unwrappedLon;
    }
    return [
      ((minLon + 180) / 360) * TEXTURE_WIDTH,
      ((maxLon + 180) / 360) * TEXTURE_WIDTH,
    ];
  };

  // Pass 1: Soft outer coastline glow & dark slate-blue land fill
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  for (const ring of CONTINENT_OUTLINES) {
    const [minX, maxX] = getUnwrappedBoundsX(ring);
    const offsets: number[] = [0];
    if (minX < 0) offsets.push(TEXTURE_WIDTH);
    if (maxX > TEXTURE_WIDTH) offsets.push(-TEXTURE_WIDTH);

    for (const offsetX of offsets) {
      traceRingPath(ring, offsetX);
      ctx.save();
      ctx.shadowColor = 'rgba(42, 77, 115, 0.72)';
      ctx.shadowBlur = 5;
      ctx.fillStyle = '#0e1b30';
      ctx.fill();
      ctx.restore();
    }
  }

  // Pass 2: Subtle crisp coastline edge highlight painted directly onto land perimeter
  for (const ring of CONTINENT_OUTLINES) {
    const [minX, maxX] = getUnwrappedBoundsX(ring);
    const offsets: number[] = [0];
    if (minX < 0) offsets.push(TEXTURE_WIDTH);
    if (maxX > TEXTURE_WIDTH) offsets.push(-TEXTURE_WIDTH);

    for (const offsetX of offsets) {
      traceRingPath(ring, offsetX);
      ctx.strokeStyle = '#1c3756';
      ctx.lineWidth = 2.0;
      ctx.stroke();
    }
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = THREE.RepeatWrapping;
  texture.anisotropy = 8;
  texture.needsUpdate = true;
  return texture;
}

/**
 * Create the high-contrast tactical Earth globe with:
 * - Procedural filled dark slate-blue landmasses (#0e1b30) over obsidian oceans (#040812)
 * - Crisp glowing cyan-slate 3D vector coastlines (#2a4d73 + subtle additive glow)
 * - Faint 15-degree lat/lon graticule grid
 * - Soft blue Fresnel atmospheric rim shader
 */
export function createTacticalGlobe(): TacticalGlobe {
  const earthGroup = new THREE.Group();
  earthGroup.name = 'earth-ecef-group';

  const earthTexture = createProceduralEarthTexture();

  // 1. Tactical Earth sphere with procedural continent fill texture
  const sphereGeo = new THREE.SphereGeometry(EARTH_SCENE_RADIUS, 72, 48);
  const sphereMat = new THREE.MeshPhongMaterial({
    color: 0xffffff,
    map: earthTexture,
    emissive: 0xffffff,
    emissiveMap: earthTexture,
    emissiveIntensity: 0.68,
    specular: 0x10253d,
    shininess: 16,
    polygonOffset: true,
    polygonOffsetFactor: 1,
    polygonOffsetUnits: 1,
  });
  const earthSphere = new THREE.Mesh(sphereGeo, sphereMat);
  earthSphere.name = 'earth-surface-sphere';
  earthGroup.add(earthSphere);

  // 2. Faint lat/lon graticule lines (lifted slightly above sphere to prevent z-fighting)
  const graticuleR = EARTH_SCENE_RADIUS * 1.0018;
  const minorPositions: number[] = [];
  const majorPositions: number[] = [];

  const tmpThree = new THREE.Vector3();
  const tmpEcef = { x: 0, y: 0, z: 0 };

  const pushPoint = (target: number[], latDeg: number, lonDeg: number, altM: number) => {
    llaToEcef({ latDeg, lonDeg, altM }, tmpEcef);
    eciToThree(tmpEcef, tmpThree);
    target.push(tmpThree.x, tmpThree.y, tmpThree.z);
  };

  const graticuleAltM = graticuleR / ECI_TO_SCENE_SCALE - EARTH_RADIUS_M;

  // Parallels every 15 degrees (-75..+75)
  for (let lat = -75; lat <= 75; lat += 15) {
    const bucket = lat === 0 ? majorPositions : minorPositions;
    const step = 3;
    for (let lon = -180; lon < 180; lon += step) {
      pushPoint(bucket, lat, lon, graticuleAltM);
      pushPoint(bucket, lat, lon + step, graticuleAltM);
    }
  }

  // Meridians every 15 degrees (-180..165)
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
    opacity: 0.22,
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
    opacity: 0.36,
    depthWrite: false,
  });
  const majorGrid = new THREE.LineSegments(majorGeo, majorMat);
  majorGrid.raycast = () => {};
  earthGroup.add(majorGrid);

  // 3. Crisp glowing cyan-slate 3D vector coastlines (with antimeridian unwrapping)
  const coastAltM = 18_000;
  const coastPositions: number[] = [];
  for (const ring of CONTINENT_OUTLINES) {
    for (let i = 0; i < ring.length - 1; i++) {
      const [lat1, lon1] = ring[i];
      const [lat2, rawLon2] = ring[i + 1];
      let dLon = rawLon2 - lon1;
      if (dLon > 180) dLon -= 360;
      else if (dLon < -180) dLon += 360;

      const distDeg = Math.hypot(lat2 - lat1, dLon);
      const subSteps = Math.max(1, Math.ceil(distDeg / 2.5));
      for (let s = 0; s < subSteps; s++) {
        const t0 = s / subSteps;
        const t1 = (s + 1) / subSteps;
        pushPoint(
          coastPositions,
          lat1 + (lat2 - lat1) * t0,
          normalizeLonDeg(lon1 + dLon * t0),
          coastAltM,
        );
        pushPoint(
          coastPositions,
          lat1 + (lat2 - lat1) * t1,
          normalizeLonDeg(lon1 + dLon * t1),
          coastAltM,
        );
      }
    }
  }

  const coastGeo = new THREE.BufferGeometry();
  coastGeo.setAttribute('position', new THREE.Float32BufferAttribute(coastPositions, 3));
  const coastMat = new THREE.LineBasicMaterial({
    color: 0x2a4d73,
    transparent: true,
    opacity: 0.96,
    depthWrite: false,
  });
  const coastLines = new THREE.LineSegments(coastGeo, coastMat);
  coastLines.raycast = () => {};
  earthGroup.add(coastLines);

  // Secondary subtle luminous glow pass sharing the same geometry (zero extra vertex data)
  const coastGlowMat = new THREE.LineBasicMaterial({
    color: 0x4b8ec2,
    transparent: true,
    opacity: 0.22,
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

  // 4. Soft blue Fresnel atmospheric limb halo (ECI shell around globe)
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

  return { earthGroup, earthSphere, atmosphereMesh, update, dispose };
}
