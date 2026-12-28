import * as THREE from 'three';
import {
  DEFAULT_MAX_SENSOR_RANGE_M,
  EARTH_OCCLUSION_RADIUS_M,
  EARTH_RADIUS_M,
  MAX_SATELLITE_COUNT,
} from '../sim/constants.ts';
import { sampleOrbitalPlaneRingEci } from '../sim/constellation.ts';
import type { SatelliteState } from '../sim/interfaces.ts';
import { clamp } from '../sim/math.ts';
import { ECI_TO_SCENE_SCALE, eciToThree } from './coords.ts';

/**
 * Create a single shared radial-glow CanvasTexture for crisp satellite beacon halos.
 */
function createBeaconGlowTexture(): THREE.CanvasTexture {
  const size = 64;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const half = size * 0.5;
    const grad = ctx.createRadialGradient(half, half, 0, half, half, half);
    grad.addColorStop(0.0, 'rgba(255, 255, 255, 1.0)');
    grad.addColorStop(0.22, 'rgba(186, 230, 253, 0.85)');
    grad.addColorStop(0.5, 'rgba(56, 189, 248, 0.34)');
    grad.addColorStop(1.0, 'rgba(56, 189, 248, 0.0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Zero-allocation satellite constellation renderer:
 * - High-contrast 3D tactical satellites (diamond core + twin outlined solar wings + glowing beacon sprite)
 * - Camera-distance adaptive scaling
 * - Clean orbital plane path rings rebuilt only when constellation config changes
 * - Sleek dashed horizon coverage footprint rings projected onto Earth's surface (no cloudy cage)
 * - Single faint wireframe nadir sensor cone rendered ONLY for the currently selected satellite
 * - Toggleable crisp `SAT-01` HTML callout labels occluded accurately behind the Earth globe
 */
export class SatelliteRenderer {
  public readonly rootGroup = new THREE.Group();
  public readonly pickTargets: THREE.Object3D[] = [];

  private readonly orbitRingsGroup = new THREE.Group();
  private readonly footprintsGroup = new THREE.Group();
  private readonly markersGroup = new THREE.Group();
  private readonly labelContainer: HTMLElement | null;

  // Pre-allocated pool up to MAX_SATELLITE_COUNT
  private readonly satNodes: THREE.Group[] = [];
  private readonly satHitSpheres: THREE.Mesh[] = [];
  private readonly satCoreMeshes: THREE.Mesh[] = [];
  private readonly satBeaconSprites: THREE.Sprite[] = [];
  private readonly satRingMeshes: THREE.Mesh[] = [];
  private readonly footprintGroups: THREE.Group[] = [];
  private readonly footprintDashLines: THREE.LineSegments[] = [];
  private readonly footprintGlowLines: THREE.LineLoop[] = [];
  private readonly labelElements: HTMLDivElement[] = [];
  private readonly labelTexts: string[] = [];
  private readonly labelClasses: string[] = [];

  // Single selected-only wireframe sensor cone
  private readonly selectedConeLines: THREE.LineSegments;
  private readonly selectedConeMat: THREE.LineBasicMaterial;

  // Shared geometries & materials
  private readonly coreGeo: THREE.OctahedronGeometry;
  private readonly wingPanelGeo: THREE.BoxGeometry;
  private readonly wingEdgesGeo: THREE.EdgesGeometry;
  private readonly boomGeo: THREE.BoxGeometry;
  private readonly hitGeo: THREE.SphereGeometry;
  private readonly selectRingGeo: THREE.RingGeometry;
  private readonly unitDashCircleGeo: THREE.BufferGeometry;
  private readonly unitGlowCircleGeo: THREE.BufferGeometry;
  private readonly unitWireConeGeo: THREE.BufferGeometry;
  private readonly beaconTex: THREE.CanvasTexture;

  private readonly wingMat: THREE.MeshBasicMaterial;
  private readonly wingEdgeMat: THREE.LineBasicMaterial;
  private readonly boomMat: THREE.MeshBasicMaterial;
  private readonly hitMat: THREE.MeshBasicMaterial;
  private readonly orbitLineMat: THREE.LineBasicMaterial;
  private readonly selectRingMat: THREE.MeshBasicMaterial;

  // Reusable zero-allocation scratch objects
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpVel = new THREE.Vector3();
  private readonly tmpNadir = new THREE.Vector3();
  private readonly tmpSatDir = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3(0, 1, 0);
  private readonly tmpNegY = new THREE.Vector3(0, -1, 0);
  private readonly tmpZAxis = new THREE.Vector3(0, 0, 1);
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpForward = new THREE.Vector3();
  private readonly tmpMat4 = new THREE.Matrix4();
  private readonly tmpProj = new THREE.Vector3();

  private lastConstellationVersion = -1;
  private activeCount = 0;
  private footprintsVisible = true;
  private labelsVisible = true;

  constructor(labelContainer?: HTMLElement) {
    this.labelContainer = labelContainer ?? null;
    this.rootGroup.name = 'constellation-root';
    this.rootGroup.add(this.orbitRingsGroup, this.footprintsGroup, this.markersGroup);

    this.beaconTex = createBeaconGlowTexture();
    this.coreGeo = new THREE.OctahedronGeometry(0.125, 0);
    this.wingPanelGeo = new THREE.BoxGeometry(0.22, 0.018, 0.105);
    this.wingEdgesGeo = new THREE.EdgesGeometry(this.wingPanelGeo);
    this.boomGeo = new THREE.BoxGeometry(0.46, 0.022, 0.024);
    this.hitGeo = new THREE.SphereGeometry(0.38, 10, 8);
    this.selectRingGeo = new THREE.RingGeometry(0.26, 0.315, 28);

    // Shared dashed unit circle (48 dash segments in XY plane, radius = 1)
    const dashCount = 48;
    const dashPositions = new Float32Array(dashCount * 2 * 3);
    for (let i = 0; i < dashCount; i++) {
      const a0 = (i / dashCount) * Math.PI * 2;
      const a1 = ((i + 0.54) / dashCount) * Math.PI * 2;
      const o = i * 6;
      dashPositions[o] = Math.cos(a0);
      dashPositions[o + 1] = Math.sin(a0);
      dashPositions[o + 2] = 0;
      dashPositions[o + 3] = Math.cos(a1);
      dashPositions[o + 4] = Math.sin(a1);
      dashPositions[o + 5] = 0;
    }
    this.unitDashCircleGeo = new THREE.BufferGeometry();
    this.unitDashCircleGeo.setAttribute('position', new THREE.BufferAttribute(dashPositions, 3));

    // Whisper-subtle continuous unit circle for outer glow accent
    const glowVerts = 64;
    const glowPositions = new Float32Array(glowVerts * 3);
    for (let i = 0; i < glowVerts; i++) {
      const a = (i / glowVerts) * Math.PI * 2;
      glowPositions[i * 3] = Math.cos(a);
      glowPositions[i * 3 + 1] = Math.sin(a);
      glowPositions[i * 3 + 2] = 0;
    }
    this.unitGlowCircleGeo = new THREE.BufferGeometry();
    this.unitGlowCircleGeo.setAttribute('position', new THREE.BufferAttribute(glowPositions, 3));

    // Clean wireframe cone: 16 radial meridian ribs from apex (0,0,0) to base (y=-1, r=1) + midpoint ring (y=-0.5, r=0.5)
    const ribs = 16;
    const coneSegVerts = (ribs + ribs + ribs) * 2; // ribs + midpoint ring + base ring
    const conePositions = new Float32Array(coneSegVerts * 3);
    let cIdx = 0;
    for (let i = 0; i < ribs; i++) {
      const a0 = (i / ribs) * Math.PI * 2;
      const a1 = ((i + 1) / ribs) * Math.PI * 2;
      const c0 = Math.cos(a0);
      const s0 = Math.sin(a0);
      const c1 = Math.cos(a1);
      const s1 = Math.sin(a1);

      // Meridian rib
      conePositions[cIdx++] = 0;
      conePositions[cIdx++] = 0;
      conePositions[cIdx++] = 0;
      conePositions[cIdx++] = c0;
      conePositions[cIdx++] = -1;
      conePositions[cIdx++] = s0;

      // Midpoint circle at y = -0.5, r = 0.5
      conePositions[cIdx++] = c0 * 0.5;
      conePositions[cIdx++] = -0.5;
      conePositions[cIdx++] = s0 * 0.5;
      conePositions[cIdx++] = c1 * 0.5;
      conePositions[cIdx++] = -0.5;
      conePositions[cIdx++] = s1 * 0.5;

      // Base circle at y = -1.0, r = 1.0
      conePositions[cIdx++] = c0;
      conePositions[cIdx++] = -1;
      conePositions[cIdx++] = s0;
      conePositions[cIdx++] = c1;
      conePositions[cIdx++] = -1;
      conePositions[cIdx++] = s1;
    }
    this.unitWireConeGeo = new THREE.BufferGeometry();
    this.unitWireConeGeo.setAttribute('position', new THREE.BufferAttribute(conePositions, 3));

    this.wingMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.88,
    });
    this.wingEdgeMat = new THREE.LineBasicMaterial({
      color: 0xbae6fd,
      transparent: true,
      opacity: 0.92,
    });
    this.boomMat = new THREE.MeshBasicMaterial({
      color: 0x93c5fd,
    });
    this.hitMat = new THREE.MeshBasicMaterial({
      visible: false,
    });
    this.orbitLineMat = new THREE.LineBasicMaterial({
      color: 0x2b6cb0,
      transparent: true,
      opacity: 0.28,
      depthWrite: false,
    });
    this.selectRingMat = new THREE.MeshBasicMaterial({
      color: 0xfacc15,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.95,
      depthTest: false,
    });
    this.selectedConeMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.28,
      depthWrite: false,
    });

    this.selectedConeLines = new THREE.LineSegments(this.unitWireConeGeo, this.selectedConeMat);
    this.selectedConeLines.visible = false;
    this.selectedConeLines.raycast = () => {};
    this.footprintsGroup.add(this.selectedConeLines);

    // Pre-allocate satellite pool & surface horizon footprint rings
    for (let i = 0; i < MAX_SATELLITE_COUNT; i++) {
      const node = new THREE.Group();
      node.visible = false;

      const coreMat = new THREE.MeshBasicMaterial({ color: 0xe0f2fe });
      const coreMesh = new THREE.Mesh(this.coreGeo, coreMat);
      node.add(coreMesh);

      // Connecting boom strut
      const boomMesh = new THREE.Mesh(this.boomGeo, this.boomMat);
      node.add(boomMesh);

      // Twin separated solar wings with crisp wireframe outlines
      const leftWing = new THREE.Mesh(this.wingPanelGeo, this.wingMat);
      leftWing.position.set(-0.22, 0, 0);
      leftWing.add(new THREE.LineSegments(this.wingEdgesGeo, this.wingEdgeMat));
      node.add(leftWing);

      const rightWing = new THREE.Mesh(this.wingPanelGeo, this.wingMat);
      rightWing.position.set(0.22, 0, 0);
      rightWing.add(new THREE.LineSegments(this.wingEdgesGeo, this.wingEdgeMat));
      node.add(rightWing);

      // Glowing additive cyan diamond beacon halo sprite
      const spriteMat = new THREE.SpriteMaterial({
        map: this.beaconTex,
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.85,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const beaconSprite = new THREE.Sprite(spriteMat);
      beaconSprite.scale.setScalar(0.56);
      beaconSprite.raycast = () => {};
      node.add(beaconSprite);

      const selectRing = new THREE.Mesh(this.selectRingGeo, this.selectRingMat);
      selectRing.visible = false;
      selectRing.renderOrder = 10;
      selectRing.raycast = () => {};
      node.add(selectRing);

      const hitMesh = new THREE.Mesh(this.hitGeo, this.hitMat);
      hitMesh.userData = { entityType: 'satellite', entityId: '' };
      node.add(hitMesh);

      // Surface horizon coverage footprint ring (dashed + whisper-subtle outer glow)
      const fpGroup = new THREE.Group();
      fpGroup.visible = false;

      const dashMat = new THREE.LineBasicMaterial({
        color: 0x22d3ee,
        transparent: true,
        opacity: 0.3,
        depthWrite: false,
      });
      const dashLine = new THREE.LineSegments(this.unitDashCircleGeo, dashMat);
      dashLine.raycast = () => {};
      fpGroup.add(dashLine);

      const glowMat = new THREE.LineBasicMaterial({
        color: 0x22d3ee,
        transparent: true,
        opacity: 0.1,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const glowLine = new THREE.LineLoop(this.unitGlowCircleGeo, glowMat);
      glowLine.raycast = () => {};
      fpGroup.add(glowLine);

      this.markersGroup.add(node);
      this.footprintsGroup.add(fpGroup);

      this.satNodes.push(node);
      this.satCoreMeshes.push(coreMesh);
      this.satBeaconSprites.push(beaconSprite);
      this.satRingMeshes.push(selectRing);
      this.satHitSpheres.push(hitMesh);
      this.footprintGroups.push(fpGroup);
      this.footprintDashLines.push(dashLine);
      this.footprintGlowLines.push(glowLine);

      // Pre-allocate callout HTML label node
      const labelEl = document.createElement('div');
      labelEl.className = 'sat-callout-label';
      labelEl.style.display = 'none';
      if (this.labelContainer) {
        this.labelContainer.appendChild(labelEl);
      }
      this.labelElements.push(labelEl);
      this.labelTexts.push('');
      this.labelClasses.push('sat-callout-label');
    }

    this.footprintsGroup.visible = true;
  }

  public setOrbitsVisible(visible: boolean): void {
    this.orbitRingsGroup.visible = visible;
  }

  public setConesVisible(visible: boolean): void {
    this.footprintsVisible = visible;
    this.footprintsGroup.visible = visible;
    if (!visible) {
      this.selectedConeLines.visible = false;
    }
  }

  public setLabelsVisible(visible: boolean): void {
    this.labelsVisible = visible;
    if (!visible) {
      for (let i = 0; i < this.labelElements.length; i++) {
        this.labelElements[i].style.display = 'none';
      }
    }
  }

  public rebuildOrbitRings(satellites: readonly SatelliteState[]): void {
    while (this.orbitRingsGroup.children.length > 0) {
      const child = this.orbitRingsGroup.children[0] as THREE.Line;
      this.orbitRingsGroup.remove(child);
      child.geometry.dispose();
    }

    const seenPlanes = new Set<number>();
    const p3 = new THREE.Vector3();

    for (const sat of satellites) {
      if (seenPlanes.has(sat.planeIndex)) continue;
      seenPlanes.add(sat.planeIndex);

      const pts = sampleOrbitalPlaneRingEci(
        sat.raanRad,
        sat.inclinationRad,
        sat.nominalAltitudeM,
        144,
      );
      const positions = new Float32Array(pts.length * 3);
      for (let i = 0; i < pts.length; i++) {
        eciToThree(pts[i], p3);
        positions[i * 3] = p3.x;
        positions[i * 3 + 1] = p3.y;
        positions[i * 3 + 2] = p3.z;
      }
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      const line = new THREE.Line(geo, this.orbitLineMat);
      line.raycast = () => {};
      this.orbitRingsGroup.add(line);
    }
  }

  /**
   * Zero-allocation ray-sphere occlusion check from camera to satellite against Earth sphere.
   * Returns true if the Earth globe blocks the direct line from camera to targetPos.
   */
  private isOccludedByEarth(camPos: THREE.Vector3, targetPos: THREE.Vector3, occluderR: number): boolean {
    const dx = targetPos.x - camPos.x;
    const dy = targetPos.y - camPos.y;
    const dz = targetPos.z - camPos.z;
    const segLenSq = dx * dx + dy * dy + dz * dz;
    if (segLenSq < 1e-9) return false;
    // Closest parameter t on segment [0, 1] to origin (0,0,0)
    const t = clamp(-(camPos.x * dx + camPos.y * dy + camPos.z * dz) / segLenSq, 0, 1);
    const cx = camPos.x + dx * t;
    const cy = camPos.y + dy * t;
    const cz = camPos.z + dz * t;
    return cx * cx + cy * cy + cz * cz < occluderR * occluderR;
  }

  /**
   * Zero-allocation per-frame transform sync from headless RK4 satellite states.
   */
  public update(
    satellites: readonly SatelliteState[],
    constellationVersion: number,
    selectedEntityId: string | null,
    camera: THREE.Camera,
    viewportWidth = 0,
    viewportHeight = 0,
  ): void {
    if (constellationVersion !== this.lastConstellationVersion) {
      this.lastConstellationVersion = constellationVersion;
      this.rebuildOrbitRings(satellites);
      this.pickTargets.length = 0;
      this.activeCount = Math.min(satellites.length, MAX_SATELLITE_COUNT);

      for (let i = 0; i < MAX_SATELLITE_COUNT; i++) {
        const active = i < this.activeCount;
        this.satNodes[i].visible = active;
        this.footprintGroups[i].visible = active && this.footprintsVisible;
        if (active) {
          this.satHitSpheres[i].userData.entityId = satellites[i].id;
          this.pickTargets.push(this.satHitSpheres[i]);
        } else {
          this.labelElements[i].style.display = 'none';
        }
      }
    }

    const rEarthScene = EARTH_RADIUS_M * ECI_TO_SCENE_SCALE;
    const rRingScene = rEarthScene * 1.0048;
    const rOccScene = EARTH_OCCLUSION_RADIUS_M * ECI_TO_SCENE_SCALE;
    const rMaxSensorScene = DEFAULT_MAX_SENSOR_RANGE_M * ECI_TO_SCENE_SCALE;
    const labelOccR = rEarthScene * 0.995;
    const showLabelsNow = this.labelsVisible && viewportWidth > 0 && viewportHeight > 0;
    const halfW = viewportWidth * 0.5;
    const halfH = viewportHeight * 0.5;

    let renderedSelectedCone = false;

    for (let i = 0; i < this.activeCount; i++) {
      const sat = satellites[i];
      const node = this.satNodes[i];

      eciToThree(sat.position, this.tmpPos);
      node.position.copy(this.tmpPos);

      // Adaptive scale so satellites remain clearly readable at every zoom level
      const camDist = camera.position.distanceTo(this.tmpPos);
      const markerScale = clamp(camDist * 0.042, 0.65, 2.35);
      node.scale.setScalar(markerScale);

      // Orient satellite bus: velocity forward, nadir down
      eciToThree(sat.velocity, this.tmpVel);
      this.tmpForward.copy(this.tmpVel).normalize();
      this.tmpNadir.copy(this.tmpPos).negate().normalize();
      this.tmpRight.crossVectors(this.tmpForward, this.tmpNadir).normalize();
      this.tmpUp.crossVectors(this.tmpNadir, this.tmpRight).normalize();
      this.tmpMat4.makeBasis(this.tmpRight, this.tmpNadir, this.tmpForward);
      node.quaternion.setFromRotationMatrix(this.tmpMat4);

      const isSelected = sat.id === selectedEntityId;
      const isObserving = sat.observingIds.length > 0;

      // High-contrast color hierarchy: gold (selected), emerald (tracking), cyan (nominal)
      const coreMat = this.satCoreMeshes[i].material as THREE.MeshBasicMaterial;
      const beaconMat = this.satBeaconSprites[i].material as THREE.SpriteMaterial;
      if (isSelected) {
        coreMat.color.setHex(0xfacc15);
        beaconMat.color.setHex(0xfacc15);
        beaconMat.opacity = 0.96;
      } else if (isObserving) {
        coreMat.color.setHex(0x6ee7b7);
        beaconMat.color.setHex(0x34d399);
        beaconMat.opacity = 0.9;
      } else {
        coreMat.color.setHex(0xe0f2fe);
        beaconMat.color.setHex(0x38bdf8);
        beaconMat.opacity = 0.8;
      }

      // Selection reticle billboards toward camera
      const ring = this.satRingMeshes[i];
      ring.visible = isSelected;
      if (isSelected) {
        ring.quaternion.copy(node.quaternion).invert().multiply(camera.quaternion);
      }

      const r = this.tmpPos.length();

      // Sleek surface horizon coverage footprint ring
      if (this.footprintsVisible && r > rEarthScene + 0.01) {
        const fpGroup = this.footprintGroups[i];
        this.tmpSatDir.copy(this.tmpPos).multiplyScalar(1 / r);

        const cosHoriz = rEarthScene / r;
        const cosRange =
          (r * r + rEarthScene * rEarthScene - rMaxSensorScene * rMaxSensorScene) /
          (2 * r * rEarthScene);
        const cosAlpha = clamp(Math.max(cosHoriz, cosRange), 0.01, 0.9999);
        const sinAlpha = Math.sqrt(Math.max(0, 1 - cosAlpha * cosAlpha));

        fpGroup.position.copy(this.tmpSatDir).multiplyScalar(rRingScene * cosAlpha);
        this.tmpQuat.setFromUnitVectors(this.tmpZAxis, this.tmpSatDir);
        fpGroup.quaternion.copy(this.tmpQuat);
        const ringRadius = rRingScene * sinAlpha;
        fpGroup.scale.set(ringRadius, ringRadius, 1);
        fpGroup.visible = true;

        const dashMat = this.footprintDashLines[i].material as THREE.LineBasicMaterial;
        const glowMat = this.footprintGlowLines[i].material as THREE.LineBasicMaterial;
        if (isSelected) {
          dashMat.color.setHex(0xfacc15);
          dashMat.opacity = 0.72;
          glowMat.color.setHex(0xfacc15);
          glowMat.opacity = 0.2;
        } else if (isObserving) {
          dashMat.color.setHex(0x34d399);
          dashMat.opacity = 0.44;
          glowMat.color.setHex(0x34d399);
          glowMat.opacity = 0.14;
        } else {
          dashMat.color.setHex(0x22d3ee);
          dashMat.opacity = 0.3;
          glowMat.color.setHex(0x22d3ee);
          glowMat.opacity = 0.09;
        }

        // Single faint wireframe nadir sensor cone ONLY for the selected satellite
        if (isSelected && r > rOccScene + 0.01) {
          const tangentLen = Math.sqrt(r * r - rOccScene * rOccScene);
          const coneHeight = (tangentLen * tangentLen) / r;
          const coneRadius = (rOccScene * tangentLen) / r;

          this.selectedConeLines.position.copy(this.tmpPos);
          this.tmpQuat.setFromUnitVectors(this.tmpNegY, this.tmpNadir);
          this.selectedConeLines.quaternion.copy(this.tmpQuat);
          this.selectedConeLines.scale.set(coneRadius, coneHeight, coneRadius);
          this.selectedConeLines.visible = true;
          renderedSelectedCone = true;
        }
      } else {
        this.footprintGroups[i].visible = false;
      }

      // Crisp toggleable SAT-01 HTML callout label (hidden when occluded behind Earth)
      const labelEl = this.labelElements[i];
      if (showLabelsNow && !this.isOccludedByEarth(camera.position, this.tmpPos, labelOccR)) {
        this.tmpProj.copy(this.tmpPos).project(camera);
        if (
          this.tmpProj.z >= -1 &&
          this.tmpProj.z <= 1 &&
          this.tmpProj.x >= -1.08 &&
          this.tmpProj.x <= 1.08 &&
          this.tmpProj.y >= -1.08 &&
          this.tmpProj.y <= 1.08
        ) {
          const sx = (this.tmpProj.x * halfW + halfW) | 0;
          const sy = (-this.tmpProj.y * halfH + halfH) | 0;
          if (this.labelTexts[i] !== sat.id) {
            this.labelTexts[i] = sat.id;
            labelEl.textContent = sat.id;
          }
          const nextCls = isSelected
            ? 'sat-callout-label selected'
            : isObserving
              ? 'sat-callout-label tracking'
              : 'sat-callout-label';
          if (this.labelClasses[i] !== nextCls) {
            this.labelClasses[i] = nextCls;
            labelEl.className = nextCls;
          }
          labelEl.style.display = 'block';
          labelEl.style.transform = `translate3d(${sx + 10}px, ${sy - 16}px, 0)`;
        } else {
          labelEl.style.display = 'none';
        }
      } else {
        labelEl.style.display = 'none';
      }
    }

    if (!renderedSelectedCone) {
      this.selectedConeLines.visible = false;
    }
  }

  public dispose(): void {
    this.rebuildOrbitRings([]);
    this.coreGeo.dispose();
    this.wingPanelGeo.dispose();
    this.wingEdgesGeo.dispose();
    this.boomGeo.dispose();
    this.hitGeo.dispose();
    this.selectRingGeo.dispose();
    this.unitDashCircleGeo.dispose();
    this.unitGlowCircleGeo.dispose();
    this.unitWireConeGeo.dispose();
    this.beaconTex.dispose();
    this.wingMat.dispose();
    this.wingEdgeMat.dispose();
    this.boomMat.dispose();
    this.hitMat.dispose();
    this.orbitLineMat.dispose();
    this.selectRingMat.dispose();
    this.selectedConeMat.dispose();
    for (const mesh of this.satCoreMeshes) {
      (mesh.material as THREE.Material).dispose();
    }
    for (const sprite of this.satBeaconSprites) {
      (sprite.material as THREE.Material).dispose();
    }
    for (const line of this.footprintDashLines) {
      (line.material as THREE.Material).dispose();
    }
    for (const line of this.footprintGlowLines) {
      (line.material as THREE.Material).dispose();
    }
    for (const el of this.labelElements) {
      el.remove();
    }
  }
}
