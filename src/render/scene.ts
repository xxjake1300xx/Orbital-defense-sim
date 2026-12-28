import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { eciToLla } from '../sim/coords.ts';
import type { SimulationEngine } from '../sim/engine.ts';
import { threeToEci } from './coords.ts';
import { createTacticalGlobe, type TacticalGlobe } from './globe.ts';
import { MissileRenderer } from './missiles.ts';
import { SatelliteRenderer } from './satellites.ts';
import { ThreatLabelRenderer } from './threatLabels.ts';
import { TrackingRenderer } from './tracking.ts';

export interface RenderVisibilityOptions {
  showOrbits: boolean;
  showLabels: boolean;
  showThreatLabels: boolean;
  showCones: boolean;
  showBorders: boolean;
  showOislMesh: boolean;
  showGroundTruth: boolean;
  showUncertaintySpheres: boolean;
}

export interface SceneInteractionCallbacks {
  onGlobeClickLaunch?: (latDeg: number, lonDeg: number) => void;
  onEntitySelect?: (entityType: 'satellite' | 'missile' | 'track' | null, entityId: string | null) => void;
}

/**
 * Main Three.js 3D viewport scene managing camera, OrbitControls, starfield,
 * rotating tactical Earth, Walker Delta constellation, ballistic missiles,
 * EKF uncertainty spheres, and OISL laser mesh.
 */
export class OrbitalScene {
  public readonly renderer: THREE.WebGLRenderer;
  public readonly scene: THREE.Scene;
  public readonly camera: THREE.PerspectiveCamera;
  public readonly controls: OrbitControls;
  public readonly globe: TacticalGlobe;
  public readonly satellites: SatelliteRenderer;
  public readonly threatLabels: ThreatLabelRenderer;
  public readonly missiles: MissileRenderer;
  public readonly tracking: TrackingRenderer;

  private readonly container: HTMLElement;
  private readonly labelLayer: HTMLDivElement;
  private readonly starfield: THREE.Points;
  private readonly resizeObserver: ResizeObserver;
  private readonly callbacks: SceneInteractionCallbacks;

  private readonly raycaster = new THREE.Raycaster();
  private readonly pointerNdc = new THREE.Vector2();
  private readonly tmpEciHit = { x: 0, y: 0, z: 0 };
  private readonly pickBuffer: THREE.Object3D[] = [];

  private pointerDownX = 0;
  private pointerDownY = 0;
  private clickToLaunchMode = false;
  private selectedEntityId: string | null = null;
  private showGroundTruth = true;
  private latestSimTimeS = 0;

  constructor(container: HTMLElement, callbacks: SceneInteractionCallbacks = {}) {
    this.container = container;
    this.callbacks = callbacks;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x02050c);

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

    const ambient = new THREE.AmbientLight(0x88b4d8, 0.85);
    this.scene.add(ambient);

    const keyLight = new THREE.DirectionalLight(0xe0f2fe, 1.35);
    keyLight.position.set(28, 18, 22);
    this.scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.45);
    rimLight.position.set(-24, -12, -20);
    this.scene.add(rimLight);

    this.starfield = this.createStarfield();
    this.scene.add(this.starfield);

    this.globe = createTacticalGlobe(this.renderer.capabilities.getMaxAnisotropy());
    this.scene.add(this.globe.earthGroup);
    this.scene.add(this.globe.atmosphereMesh);

    this.labelLayer = document.createElement('div');
    this.labelLayer.className = 'sat-label-layer';
    container.appendChild(this.labelLayer);

    this.satellites = new SatelliteRenderer(this.labelLayer);
    this.scene.add(this.satellites.rootGroup);
    this.threatLabels = new ThreatLabelRenderer(this.labelLayer);

    this.missiles = new MissileRenderer();
    this.scene.add(this.missiles.eciGroup);
    this.globe.earthGroup.add(this.missiles.ecefSurfaceGroup);

    this.tracking = new TrackingRenderer();
    this.scene.add(this.tracking.eciGroup);
    this.globe.earthGroup.add(this.tracking.ecefSurfaceGroup);

    this.renderer.domElement.addEventListener('pointerdown', this.onPointerDown);
    this.renderer.domElement.addEventListener('pointerup', this.onPointerUp);

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);
  }

  private createStarfield(): THREE.Points {
    const count = 1800;
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    const palette = [
      [0.80, 0.84, 0.89], // #cbd5e1 soft cool white
      [0.58, 0.77, 0.99], // #93c5fd faint blue star
      [0.89, 0.91, 0.94], // #e2e8f0 crisp pale white
    ];
    let seed = 0x51a7f31d;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };

    for (let i = 0; i < count; i++) {
      const u = rand() * 2 - 1;
      const theta = rand() * Math.PI * 2;
      const r = 110 + rand() * 85;
      const s = Math.sqrt(Math.max(0, 1 - u * u));
      positions[i * 3] = r * s * Math.cos(theta);
      positions[i * 3 + 1] = r * u;
      positions[i * 3 + 2] = r * s * Math.sin(theta);

      const tint = palette[Math.floor(rand() * palette.length)];
      const brightness = 0.6 + rand() * 0.4;
      colors[i * 3] = tint[0] * brightness;
      colors[i * 3 + 1] = tint[1] * brightness;
      colors[i * 3 + 2] = tint[2] * brightness;
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    const mat = new THREE.PointsMaterial({
      size: 0.26,
      vertexColors: true,
      transparent: true,
      opacity: 0.56,
      sizeAttenuation: true,
      depthWrite: false,
    });
    const pts = new THREE.Points(geo, mat);
    pts.raycast = () => {};
    return pts;
  }

  private readonly onPointerDown = (ev: PointerEvent) => {
    this.pointerDownX = ev.clientX;
    this.pointerDownY = ev.clientY;
  };

  private readonly onPointerUp = (ev: PointerEvent) => {
    if (ev.button !== 0) return;
    const dx = ev.clientX - this.pointerDownX;
    const dy = ev.clientY - this.pointerDownY;
    if (dx * dx + dy * dy > 36) return;

    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointerNdc.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerNdc.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointerNdc, this.camera);

    // 1. Click-to-Launch mode intercepts clicks on the rotating Earth globe
    if (this.clickToLaunchMode) {
      const earthHits = this.raycaster.intersectObject(this.globe.earthSphere, false);
      if (earthHits.length > 0) {
        threeToEci(earthHits[0].point, this.tmpEciHit);
        const lla = eciToLla(this.tmpEciHit, this.latestSimTimeS);
        this.callbacks.onGlobeClickLaunch?.(lla.latDeg, lla.lonDeg);
        return;
      }
    }

    // 2. Entity selection (missiles, EKF tracks, satellites)
    this.pickBuffer.length = 0;
    for (let i = 0; i < this.missiles.pickTargets.length; i++) {
      this.pickBuffer.push(this.missiles.pickTargets[i]);
    }
    for (let i = 0; i < this.tracking.pickTargets.length; i++) {
      this.pickBuffer.push(this.tracking.pickTargets[i]);
    }
    for (let i = 0; i < this.satellites.pickTargets.length; i++) {
      this.pickBuffer.push(this.satellites.pickTargets[i]);
    }

    const hits = this.raycaster.intersectObjects(this.pickBuffer, false);
    if (hits.length > 0) {
      const data = hits[0].object.userData as {
        entityType?: 'satellite' | 'missile' | 'track';
        entityId?: string;
      };
      if (data.entityType && data.entityId) {
        this.selectedEntityId = data.entityId;
        this.callbacks.onEntitySelect?.(data.entityType, data.entityId);
        return;
      }
    }

    this.selectedEntityId = null;
    this.callbacks.onEntitySelect?.(null, null);
  };

  public setClickToLaunchMode(enabled: boolean): void {
    this.clickToLaunchMode = enabled;
    this.renderer.domElement.style.cursor = enabled ? 'crosshair' : 'grab';
  }

  public setSelectedEntityId(entityId: string | null): void {
    this.selectedEntityId = entityId;
  }

  public applyVisibility(options: RenderVisibilityOptions): void {
    this.showGroundTruth = options.showGroundTruth;
    this.globe.setBordersVisible(options.showBorders);
    this.satellites.setOrbitsVisible(options.showOrbits);
    this.satellites.setLabelsVisible(options.showLabels);
    this.satellites.setConesVisible(options.showCones);
    this.threatLabels.setVisible(options.showThreatLabels);
    this.missiles.setGroundTruthVisible(options.showGroundTruth);
    this.tracking.setOislVisible(options.showOislMesh);
    this.tracking.setUncertaintySpheresVisible(options.showUncertaintySpheres);
  }

  public handleResize(): void {
    const width = Math.max(this.container.clientWidth, 1);
    const height = Math.max(this.container.clientHeight, 1);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
  }

  /** Zero-allocation frame sync & render. */
  public render(engine: SimulationEngine, nowRealMs: number = performance.now()): void {
    this.latestSimTimeS = engine.simTimeS;
    this.controls.update();
    this.globe.update(engine.simTimeS);
    this.satellites.update(
      engine.satellites,
      engine.constellationVersion,
      this.selectedEntityId,
      this.camera,
      this.container.clientWidth,
      this.container.clientHeight,
    );
    const selectedMissileId =
      this.selectedEntityId !== null
        ? (engine.tracking.getTrackById(this.selectedEntityId)?.correlationId ??
          this.selectedEntityId)
        : null;
    this.missiles.update(
      engine.missiles,
      engine.impactEvents,
      engine.simTimeS,
      selectedMissileId,
      this.camera,
      nowRealMs,
    );
    this.tracking.update(
      engine.satellites,
      engine.oislGraph,
      engine.getTracks(),
      engine.getActivePulses(),
      this.selectedEntityId,
      this.camera,
      nowRealMs,
    );
    this.threatLabels.update(
      engine.missiles,
      engine.getTracks(),
      this.showGroundTruth,
      this.selectedEntityId,
      this.camera,
      this.container.clientWidth,
      this.container.clientHeight,
    );
    this.renderer.render(this.scene, this.camera);
  }

  public dispose(): void {
    this.renderer.domElement.removeEventListener('pointerdown', this.onPointerDown);
    this.renderer.domElement.removeEventListener('pointerup', this.onPointerUp);
    this.resizeObserver.disconnect();
    this.controls.dispose();
    this.globe.dispose();
    this.satellites.dispose();
    this.threatLabels.dispose();
    this.missiles.dispose();
    this.tracking.dispose();
    this.starfield.geometry.dispose();
    (this.starfield.material as THREE.Material).dispose();
    this.renderer.dispose();
    this.labelLayer.remove();
    if (this.renderer.domElement.parentNode === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
