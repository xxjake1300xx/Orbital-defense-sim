import * as THREE from 'three';
import {
  EARTH_OCCLUSION_RADIUS_M,
  MAX_SATELLITE_COUNT,
} from '../sim/constants.ts';
import { sampleOrbitalPlaneRingEci } from '../sim/constellation.ts';
import type { SatelliteState } from '../sim/interfaces.ts';
import { ECI_TO_SCENE_SCALE, eciToThree } from './coords.ts';

/**
 * Zero-allocation satellite constellation renderer:
 * - Pre-allocates satellite marker groups (bus + solar panels + selection reticle)
 * - Clean orbital plane path rings rebuilt only when constellation config changes
 * - Toggleable geometrically exact horizon/sensor coverage cones pointing nadir to Earth's limb
 */
export class SatelliteRenderer {
  public readonly rootGroup = new THREE.Group();
  public readonly pickTargets: THREE.Object3D[] = [];

  private readonly orbitRingsGroup = new THREE.Group();
  private readonly conesGroup = new THREE.Group();
  private readonly markersGroup = new THREE.Group();

  // Pre-allocated pool up to MAX_SATELLITE_COUNT
  private readonly satNodes: THREE.Group[] = [];
  private readonly satHitSpheres: THREE.Mesh[] = [];
  private readonly satCoreMeshes: THREE.Mesh[] = [];
  private readonly satRingMeshes: THREE.Mesh[] = [];
  private readonly coneMeshes: THREE.Mesh[] = [];

  // Shared geometries & materials
  private readonly coreGeo: THREE.OctahedronGeometry;
  private readonly wingGeo: THREE.BoxGeometry;
  private readonly hitGeo: THREE.SphereGeometry;
  private readonly selectRingGeo: THREE.RingGeometry;
  private readonly unitConeGeo: THREE.ConeGeometry;

  private readonly wingMat: THREE.MeshBasicMaterial;
  private readonly hitMat: THREE.MeshBasicMaterial;
  private readonly coneMat: THREE.MeshBasicMaterial;
  private readonly coneWireMat: THREE.MeshBasicMaterial;
  private readonly orbitLineMat: THREE.LineBasicMaterial;
  private readonly selectRingMat: THREE.MeshBasicMaterial;

  // Reusable zero-allocation scratch objects
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpVel = new THREE.Vector3();
  private readonly tmpNadir = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3(0, 1, 0);
  private readonly tmpNegY = new THREE.Vector3(0, -1, 0);
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpForward = new THREE.Vector3();
  private readonly tmpMat4 = new THREE.Matrix4();

  private lastConstellationVersion = -1;
  private activeCount = 0;

  constructor() {
    this.rootGroup.name = 'constellation-root';
    this.rootGroup.add(this.orbitRingsGroup, this.conesGroup, this.markersGroup);

    this.coreGeo = new THREE.OctahedronGeometry(0.115, 0);
    this.wingGeo = new THREE.BoxGeometry(0.42, 0.015, 0.085);
    this.hitGeo = new THREE.SphereGeometry(0.32, 10, 8);
    this.selectRingGeo = new THREE.RingGeometry(0.22, 0.27, 24);

    // Unit cone with apex at origin (0,0,0), base radius 1 at y = -1
    this.unitConeGeo = new THREE.ConeGeometry(1, 1, 32, 1, true);
    this.unitConeGeo.translate(0, -0.5, 0);

    this.wingMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.72,
    });
    this.hitMat = new THREE.MeshBasicMaterial({
      visible: false,
    });
    this.coneMat = new THREE.MeshBasicMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.065,
      side: THREE.DoubleSide,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.coneWireMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.16,
      wireframe: true,
      depthWrite: false,
    });
    this.orbitLineMat = new THREE.LineBasicMaterial({
      color: 0x2b6cb0,
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
    });
    this.selectRingMat = new THREE.MeshBasicMaterial({
      color: 0xfacc15,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.95,
      depthTest: false,
    });

    // Pre-allocate satellite pool
    for (let i = 0; i < MAX_SATELLITE_COUNT; i++) {
      const node = new THREE.Group();
      node.visible = false;

      const coreMat = new THREE.MeshBasicMaterial({ color: 0x7dd3fc });
      const coreMesh = new THREE.Mesh(this.coreGeo, coreMat);
      node.add(coreMesh);

      const wingMesh = new THREE.Mesh(this.wingGeo, this.wingMat);
      node.add(wingMesh);

      const selectRing = new THREE.Mesh(this.selectRingGeo, this.selectRingMat);
      selectRing.visible = false;
      selectRing.renderOrder = 10;
      node.add(selectRing);

      const hitMesh = new THREE.Mesh(this.hitGeo, this.hitMat);
      hitMesh.userData = { entityType: 'satellite', entityId: '' };
      node.add(hitMesh);

      // Sensor coverage cone (solid translucent + subtle wireframe edge)
      const coneMesh = new THREE.Mesh(this.unitConeGeo, this.coneMat);
      const coneWire = new THREE.Mesh(this.unitConeGeo, this.coneWireMat);
      coneMesh.add(coneWire);
      coneMesh.visible = false;
      coneMesh.raycast = () => {};
      coneWire.raycast = () => {};

      this.markersGroup.add(node);
      this.conesGroup.add(coneMesh);

      this.satNodes.push(node);
      this.satCoreMeshes.push(coreMesh);
      this.satRingMeshes.push(selectRing);
      this.satHitSpheres.push(hitMesh);
      this.coneMeshes.push(coneMesh);
    }

    this.conesGroup.visible = false; // subtle toggleable coverage cones (off or on via HUD)
  }

  public setOrbitsVisible(visible: boolean): void {
    this.orbitRingsGroup.visible = visible;
  }

  public setConesVisible(visible: boolean): void {
    this.conesGroup.visible = visible;
  }

  public rebuildOrbitRings(satellites: readonly SatelliteState[]): void {
    // Dispose old orbit rings
    while (this.orbitRingsGroup.children.length > 0) {
      const child = this.orbitRingsGroup.children[0] as THREE.Line;
      this.orbitRingsGroup.remove(child);
      child.geometry.dispose();
    }

    // Deduplicate orbital planes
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
   * Zero-allocation per-frame transform sync from headless RK4 satellite states.
   */
  public update(
    satellites: readonly SatelliteState[],
    constellationVersion: number,
    selectedEntityId: string | null,
    camera: THREE.Camera,
  ): void {
    if (constellationVersion !== this.lastConstellationVersion) {
      this.lastConstellationVersion = constellationVersion;
      this.rebuildOrbitRings(satellites);
      this.pickTargets.length = 0;
      this.activeCount = Math.min(satellites.length, MAX_SATELLITE_COUNT);

      for (let i = 0; i < MAX_SATELLITE_COUNT; i++) {
        const active = i < this.activeCount;
        this.satNodes[i].visible = active;
        this.coneMeshes[i].visible = active;
        if (active) {
          this.satHitSpheres[i].userData.entityId = satellites[i].id;
          this.pickTargets.push(this.satHitSpheres[i]);
        }
      }
    }

    const rOccScene = EARTH_OCCLUSION_RADIUS_M * ECI_TO_SCENE_SCALE;
    const conesVisible = this.conesGroup.visible;

    for (let i = 0; i < this.activeCount; i++) {
      const sat = satellites[i];
      const node = this.satNodes[i];

      eciToThree(sat.position, this.tmpPos);
      node.position.copy(this.tmpPos);

      // Orient satellite bus: velocity forward, nadir down
      eciToThree(sat.velocity, this.tmpVel);
      this.tmpForward.copy(this.tmpVel).normalize();
      this.tmpNadir.copy(this.tmpPos).negate().normalize();
      this.tmpRight.crossVectors(this.tmpForward, this.tmpNadir).normalize();
      this.tmpUp.crossVectors(this.tmpNadir, this.tmpRight).normalize();
      this.tmpMat4.makeBasis(this.tmpRight, this.tmpNadir, this.tmpForward);
      node.quaternion.setFromRotationMatrix(this.tmpMat4);

      // Color highlight based on selection or active threat observation
      const coreMat = this.satCoreMeshes[i].material as THREE.MeshBasicMaterial;
      const isSelected = sat.id === selectedEntityId;
      if (isSelected) {
        coreMat.color.setHex(0xfacc15);
      } else if (sat.observingIds.length > 0) {
        coreMat.color.setHex(0x34d399); // active IR track observer
      } else {
        coreMat.color.setHex(0x7dd3fc);
      }

      // Selection reticle billboards toward camera
      const ring = this.satRingMeshes[i];
      ring.visible = isSelected;
      if (isSelected) {
        ring.quaternion.copy(node.quaternion).invert().multiply(camera.quaternion);
      }

      // Geometrically exact nadir horizon coverage cone tangent to R_E + 20 km
      if (conesVisible) {
        const cone = this.coneMeshes[i];
        const r = this.tmpPos.length();
        if (r > rOccScene + 0.01) {
          const tangentLen = Math.sqrt(r * r - rOccScene * rOccScene);
          const coneHeight = (tangentLen * tangentLen) / r;
          const coneRadius = (rOccScene * tangentLen) / r;

          cone.position.copy(this.tmpPos);
          this.tmpQuat.setFromUnitVectors(this.tmpNegY, this.tmpNadir);
          cone.quaternion.copy(this.tmpQuat);
          cone.scale.set(coneRadius, coneHeight, coneRadius);
          cone.visible = true;
        } else {
          cone.visible = false;
        }
      }
    }
  }

  public dispose(): void {
    this.rebuildOrbitRings([]);
    this.coreGeo.dispose();
    this.wingGeo.dispose();
    this.hitGeo.dispose();
    this.selectRingGeo.dispose();
    this.unitConeGeo.dispose();
    this.wingMat.dispose();
    this.hitMat.dispose();
    this.coneMat.dispose();
    this.coneWireMat.dispose();
    this.orbitLineMat.dispose();
    this.selectRingMat.dispose();
    for (const mesh of this.satCoreMeshes) {
      (mesh.material as THREE.Material).dispose();
    }
  }
}
