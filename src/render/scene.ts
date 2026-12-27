import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { SimulationEngine } from '../sim/engine.ts';
import { createTacticalGlobe, type TacticalGlobe } from './globe.ts';
import { SatelliteRenderer } from './satellites.ts';

export interface RenderVisibilityOptions {
  showOrbits: boolean;
  showCones: boolean;
  showOislMesh: boolean;
  showGroundTruth: boolean;
  showUncertaintySpheres: boolean;
}

/**
 * Main Three.js 3D viewport scene managing camera, OrbitControls, starfield,
 * rotating tactical Earth, and Walker Delta satellite constellation.
 */
export class OrbitalScene {
  public readonly renderer: THREE.WebGLRenderer;
  public readonly scene: THREE.Scene;
  public readonly camera: THREE.PerspectiveCamera;
  public readonly controls: OrbitControls;
  public readonly globe: TacticalGlobe;
  public readonly satellites: SatelliteRenderer;

  private readonly container: HTMLElement;
  private readonly starfield: THREE.Points;
  private readonly resizeObserver: ResizeObserver;

  private selectedEntityId: string | null = null;

  constructor(container: HTMLElement) {
    this.container = container;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x03070d);

    const width = Math.max(container.clientWidth, 1);
    const height = Math.max(container.clientHeight, 1);
    this.camera = new THREE.PerspectiveCamera(42, width / height, 0.05, 400);
    this.camera.position.set(16.5, 11.0, 18.0);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
      alpha: false,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(width, height);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.enablePan = false;
    this.controls.minDistance = 8.4;
    this.controls.maxDistance = 68;
    this.controls.rotateSpeed = 0.65;
    this.controls.zoomSpeed = 0.9;

    // Subtle tactical studio lighting for dark matte globe readability
    const ambient = new THREE.AmbientLight(0x88b4d8, 0.85);
    this.scene.add(ambient);

    const keyLight = new THREE.DirectionalLight(0xe0f2fe, 1.35);
    keyLight.position.set(28, 18, 22);
    this.scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.45);
    rimLight.position.set(-24, -12, -20);
    this.scene.add(rimLight);

    // Subtle deep-space starfield
    this.starfield = this.createStarfield();
    this.scene.add(this.starfield);

    // Tactical rotating Earth & atmospheric halo
    this.globe = createTacticalGlobe();
    this.scene.add(this.globe.earthGroup);
    this.scene.add(this.globe.atmosphereMesh);

    // Walker Delta satellite constellation
    this.satellites = new SatelliteRenderer();
    this.scene.add(this.satellites.rootGroup);

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);
  }

  private createStarfield(): THREE.Points {
    const count = 1400;
    const positions = new Float32Array(count * 3);
    // Deterministic star layout
    let seed = 0x51a7f31d;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };

    for (let i = 0; i < count; i++) {
      const u = rand() * 2 - 1;
      const theta = rand() * Math.PI * 2;
      const r = 110 + rand() * 80;
      const s = Math.sqrt(Math.max(0, 1 - u * u));
      positions[i * 3] = r * s * Math.cos(theta);
      positions[i * 3 + 1] = r * u;
      positions[i * 3 + 2] = r * s * Math.sin(theta);
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    const mat = new THREE.PointsMaterial({
      color: 0xcbd5e1,
      size: 0.24,
      transparent: true,
      opacity: 0.48,
      sizeAttenuation: true,
      depthWrite: false,
    });
    const pts = new THREE.Points(geo, mat);
    pts.raycast = () => {};
    return pts;
  }

  public setSelectedEntityId(entityId: string | null): void {
    this.selectedEntityId = entityId;
  }

  public applyVisibility(options: RenderVisibilityOptions): void {
    this.satellites.setOrbitsVisible(options.showOrbits);
    this.satellites.setConesVisible(options.showCones);
  }

  public handleResize(): void {
    const width = Math.max(this.container.clientWidth, 1);
    const height = Math.max(this.container.clientHeight, 1);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
  }

  /** Zero-allocation frame sync & render. */
  public render(engine: SimulationEngine): void {
    this.controls.update();
    this.globe.update(engine.simTimeS);
    this.satellites.update(
      engine.satellites,
      engine.constellationVersion,
      this.selectedEntityId,
      this.camera,
    );
    this.renderer.render(this.scene, this.camera);
  }

  public dispose(): void {
    this.resizeObserver.disconnect();
    this.controls.dispose();
    this.globe.dispose();
    this.satellites.dispose();
    this.starfield.geometry.dispose();
    (this.starfield.material as THREE.Material).dispose();
    this.renderer.dispose();
    if (this.renderer.domElement.parentNode === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
