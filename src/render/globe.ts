import * as THREE from 'three';
import { DEG_TO_RAD, EARTH_RADIUS_M } from '../sim/constants.ts';
import { llaToEcef } from '../sim/coords.ts';
import { CONTINENT_OUTLINES } from './continents.ts';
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

/**
 * Create the dark matte tactical Earth globe with:
 * - Sleek low-gloss dark obsidian-navy surface sphere with subtle directional lighting
 * - Crisp 15-degree lat/lon graticule grid (with distinct Equator & Prime Meridian)
 * - Vector continent coastline outlines rotating rigidly in ECEF
 * - Custom Fresnel atmospheric limb halo
 */
export function createTacticalGlobe(): TacticalGlobe {
  const earthGroup = new THREE.Group();
  earthGroup.name = 'earth-ecef-group';

  // 1. Dark matte tactical Earth sphere
  const sphereGeo = new THREE.SphereGeometry(EARTH_SCENE_RADIUS, 72, 48);
  const sphereMat = new THREE.MeshPhongMaterial({
    color: 0x09131d,
    emissive: 0x03080e,
    specular: 0x16324a,
    shininess: 14,
    polygonOffset: true,
    polygonOffsetFactor: 1,
    polygonOffsetUnits: 1,
  });
  const earthSphere = new THREE.Mesh(sphereGeo, sphereMat);
  earthSphere.name = 'earth-surface-sphere';
  earthGroup.add(earthSphere);

  // 2. Lat/Lon graticule lines (slightly lifted above sphere to prevent z-fighting)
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

  const graticuleAltM = (graticuleR / ECI_TO_SCENE_SCALE) - EARTH_RADIUS_M;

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
    color: 0x1b3a54,
    transparent: true,
    opacity: 0.42,
    depthWrite: false,
  });
  earthGroup.add(new THREE.LineSegments(minorGeo, minorMat));

  const majorGeo = new THREE.BufferGeometry();
  majorGeo.setAttribute('position', new THREE.Float32BufferAttribute(majorPositions, 3));
  const majorMat = new THREE.LineBasicMaterial({
    color: 0x2e6488,
    transparent: true,
    opacity: 0.65,
    depthWrite: false,
  });
  earthGroup.add(new THREE.LineSegments(majorGeo, majorMat));

  // 3. Vector continent outlines (slightly above graticule)
  const coastAltM = 22_000; // 22 km visual lift (0.022 scene units) for crisp anti-aliased rendering
  const coastPositions: number[] = [];
  for (const ring of CONTINENT_OUTLINES) {
    for (let i = 0; i < ring.length - 1; i++) {
      const [lat1, lon1] = ring[i];
      const [lat2, lon2] = ring[i + 1];
      // Skip antimeridian wrap artifacts if delta lon > 180
      if (Math.abs(lon2 - lon1) > 180) continue;
      // Subdivide long segments along great circle / lat-lon so lines hug the curved globe
      const distDeg = Math.hypot(lat2 - lat1, lon2 - lon1);
      const subSteps = Math.max(1, Math.ceil(distDeg / 2.5));
      for (let s = 0; s < subSteps; s++) {
        const t0 = s / subSteps;
        const t1 = (s + 1) / subSteps;
        pushPoint(
          coastPositions,
          lat1 + (lat2 - lat1) * t0,
          lon1 + (lon2 - lon1) * t0,
          coastAltM,
        );
        pushPoint(
          coastPositions,
          lat1 + (lat2 - lat1) * t1,
          lon1 + (lon2 - lon1) * t1,
          coastAltM,
        );
      }
    }
  }

  const coastGeo = new THREE.BufferGeometry();
  coastGeo.setAttribute('position', new THREE.Float32BufferAttribute(coastPositions, 3));
  const coastMat = new THREE.LineBasicMaterial({
    color: 0x52a4c8,
    transparent: true,
    opacity: 0.78,
    depthWrite: false,
  });
  earthGroup.add(new THREE.LineSegments(coastGeo, coastMat));

  // Subtle inner pole markers (North/South spin axis ticks)
  const axisGeo = new THREE.BufferGeometry();
  const axisPositions = new Float32Array([
    0, EARTH_SCENE_RADIUS * 1.005, 0,
    0, EARTH_SCENE_RADIUS * 1.09, 0,
    0, -EARTH_SCENE_RADIUS * 1.005, 0,
    0, -EARTH_SCENE_RADIUS * 1.09, 0,
  ]);
  axisGeo.setAttribute('position', new THREE.BufferAttribute(axisPositions, 3));
  const axisMat = new THREE.LineBasicMaterial({
    color: 0x3b7a9e,
    transparent: true,
    opacity: 0.45,
  });
  earthGroup.add(new THREE.LineSegments(axisGeo, axisMat));

  // 4. Faint Fresnel atmospheric limb halo (ECI shell around globe)
  const atmoGeo = new THREE.SphereGeometry(EARTH_SCENE_RADIUS * 1.045, 64, 48);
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
        // BackSide limb glow peaks softly just outside the Earth horizon
        float rim = clamp(1.0 + ndotv, 0.0, 1.0);
        float intensity = pow(rim, 3.6) * 0.55;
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

  // Inner surface rim highlight (subtle blue-cyan limb scatter on front face)
  const rimGeo = new THREE.SphereGeometry(EARTH_SCENE_RADIUS * 1.003, 64, 48);
  const rimMat = new THREE.ShaderMaterial({
    uniforms: {
      uRimColor: { value: new THREE.Color(0x2ea8df) },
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
        float fresnel = pow(1.0 - ndotv, 4.2) * 0.42;
        gl_FragColor = vec4(uRimColor, fresnel);
      }
    `,
    blending: THREE.AdditiveBlending,
    transparent: true,
    depthWrite: false,
  });
  const innerRim = new THREE.Mesh(rimGeo, rimMat);
  innerRim.raycast = () => {}; // Do not interfere with globe click-to-launch raycasts
  earthGroup.add(innerRim);

  // Mark non-raycastable children cleanly
  atmosphereMesh.raycast = () => {};

  const update = (simTimeS: number) => {
    earthGroup.rotation.y = earthRotationYRad(simTimeS);
  };

  const dispose = () => {
    sphereGeo.dispose();
    sphereMat.dispose();
    minorGeo.dispose();
    minorMat.dispose();
    majorGeo.dispose();
    majorMat.dispose();
    coastGeo.dispose();
    coastMat.dispose();
    axisGeo.dispose();
    axisMat.dispose();
    atmoGeo.dispose();
    atmoMat.dispose();
    rimGeo.dispose();
    rimMat.dispose();
  };

  // Silence unused import if DEG_TO_RAD not needed directly
  void DEG_TO_RAD;

  return { earthGroup, earthSphere, atmosphereMesh, update, dispose };
}
