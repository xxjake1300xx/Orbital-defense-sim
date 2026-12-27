import * as THREE from 'three';
import { llaToEcef } from '../sim/coords.ts';
import type { GroundImpactEvent, MissileGroundTruth } from '../sim/interfaces.ts';
import { eciToThree } from './coords.ts';

const MAX_RENDERED_MISSILES = 48;
const MAX_TRAIL_VERTS = 264;
const MAX_IMPACT_PINGS = 16;

interface MissileVisualSlot {
  group: THREE.Group;
  warheadMesh: THREE.Mesh;
  boostPlumeMesh: THREE.Mesh;
  selectRing: THREE.Mesh;
  hitMesh: THREE.Mesh;
  trailLine: THREE.Line;
  trailBuffer: Float32Array;
  predictedMarker: THREE.Mesh;
}

interface ImpactPingSlot {
  ring: THREE.Mesh;
  core: THREE.Mesh;
}

/**
 * Zero-allocation renderer for ballistic missiles, decoys, boost plumes,
 * ground-truth trajectories, predicted ballistic impact reticles, and surface impact pings.
 */
export class MissileRenderer {
  /** ECI-space group for missiles, plumes, and trails. */
  public readonly eciGroup = new THREE.Group();
  /** ECEF-space group attached to the rotating Earth for surface impact markers & pings. */
  public readonly ecefSurfaceGroup = new THREE.Group();
  public readonly pickTargets: THREE.Object3D[] = [];

  private readonly slots: MissileVisualSlot[] = [];
  private readonly pingSlots: ImpactPingSlot[] = [];

  private readonly warheadGeo: THREE.ConeGeometry;
  private readonly decoyGeo: THREE.OctahedronGeometry;
  private readonly plumeGeo: THREE.SphereGeometry;
  private readonly hitGeo: THREE.SphereGeometry;
  private readonly selectRingGeo: THREE.RingGeometry;
  private readonly predRingGeo: THREE.RingGeometry;
  private readonly pingRingGeo: THREE.RingGeometry;
  private readonly pingCoreGeo: THREE.CircleGeometry;

  private readonly plumeMat: THREE.MeshBasicMaterial;
  private readonly hitMat: THREE.MeshBasicMaterial;
  private readonly selectRingMat: THREE.MeshBasicMaterial;

  // Scratch vectors (zero per-frame allocations)
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpVel = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3(0, 1, 0);
  private readonly tmpZAxis = new THREE.Vector3(0, 0, 1);
  private readonly tmpNorm = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpEcef = { x: 0, y: 0, z: 0 };

  private showGroundTruth = true;

  constructor() {
    this.eciGroup.name = 'missiles-eci-group';
    this.ecefSurfaceGroup.name = 'missiles-ecef-surface-group';

    this.warheadGeo = new THREE.ConeGeometry(0.068, 0.22, 8);
    this.decoyGeo = new THREE.OctahedronGeometry(0.048, 0);
    this.plumeGeo = new THREE.SphereGeometry(0.11, 10, 8);
    this.hitGeo = new THREE.SphereGeometry(0.3, 10, 8);
    this.selectRingGeo = new THREE.RingGeometry(0.2, 0.25, 24);
    this.predRingGeo = new THREE.RingGeometry(0.09, 0.14, 24);
    this.pingRingGeo = new THREE.RingGeometry(0.12, 0.17, 32);
    this.pingCoreGeo = new THREE.CircleGeometry(0.055, 16);

    this.plumeMat = new THREE.MeshBasicMaterial({
      color: 0xfbbf24,
      transparent: true,
      opacity: 0.78,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.hitMat = new THREE.MeshBasicMaterial({ visible: false });
    this.selectRingMat = new THREE.MeshBasicMaterial({
      color: 0xfacc15,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.95,
      depthTest: false,
    });

    // Pre-allocate missile visual pool
    for (let i = 0; i < MAX_RENDERED_MISSILES; i++) {
      const group = new THREE.Group();
      group.visible = false;

      const warheadMat = new THREE.MeshBasicMaterial({ color: 0xf43f5e });
      const warheadMesh = new THREE.Mesh(this.warheadGeo, warheadMat);
      group.add(warheadMesh);

      const boostPlumeMesh = new THREE.Mesh(this.plumeGeo, this.plumeMat);
      boostPlumeMesh.position.set(0, -0.14, 0);
      boostPlumeMesh.visible = false;
      boostPlumeMesh.raycast = () => {};
      group.add(boostPlumeMesh);

      const selectRing = new THREE.Mesh(this.selectRingGeo, this.selectRingMat);
      selectRing.visible = false;
      selectRing.renderOrder = 12;
      selectRing.raycast = () => {};
      group.add(selectRing);

      const hitMesh = new THREE.Mesh(this.hitGeo, this.hitMat);
      hitMesh.userData = { entityType: 'missile', entityId: '' };
      group.add(hitMesh);

      const trailBuffer = new Float32Array(MAX_TRAIL_VERTS * 3);
      const trailGeo = new THREE.BufferGeometry();
      const attr = new THREE.BufferAttribute(trailBuffer, 3);
      attr.setUsage(THREE.DynamicDrawUsage);
      trailGeo.setAttribute('position', attr);
      trailGeo.setDrawRange(0, 0);
      const trailMat = new THREE.LineBasicMaterial({
        color: 0xf43f5e,
        transparent: true,
        opacity: 0.72,
        depthWrite: false,
      });
      const trailLine = new THREE.Line(trailGeo, trailMat);
      trailLine.frustumCulled = false;
      trailLine.visible = false;
      trailLine.raycast = () => {};

      const predMat = new THREE.MeshBasicMaterial({
        color: 0xfb7185,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.8,
        depthWrite: false,
      });
      const predictedMarker = new THREE.Mesh(this.predRingGeo, predMat);
      predictedMarker.visible = false;
      predictedMarker.raycast = () => {};

      this.eciGroup.add(group, trailLine);
      this.ecefSurfaceGroup.add(predictedMarker);

      this.slots.push({
        group,
        warheadMesh,
        boostPlumeMesh,
        selectRing,
        hitMesh,
        trailLine,
        trailBuffer,
        predictedMarker,
      });
    }

    // Pre-allocate ground impact ping rings
    for (let i = 0; i < MAX_IMPACT_PINGS; i++) {
      const ringMat = new THREE.MeshBasicMaterial({
        color: 0xf43f5e,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.9,
        depthWrite: false,
      });
      const ring = new THREE.Mesh(this.pingRingGeo, ringMat);
      ring.visible = false;
      ring.raycast = () => {};

      const coreMat = new THREE.MeshBasicMaterial({
        color: 0xfef08a,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.9,
        depthWrite: false,
      });
      const core = new THREE.Mesh(this.pingCoreGeo, coreMat);
      core.visible = false;
      core.raycast = () => {};

      this.ecefSurfaceGroup.add(ring, core);
      this.pingSlots.push({ ring, core });
    }
  }

  public setGroundTruthVisible(visible: boolean): void {
    this.showGroundTruth = visible;
    this.eciGroup.visible = visible;
    // Predicted impact markers from ground-truth hide when ground truth is hidden
    // (EKF-based impact markers can still display independently in Milestone 3)
    for (let i = 0; i < this.slots.length; i++) {
      if (!visible) {
        this.slots[i].predictedMarker.visible = false;
      }
    }
  }

  /** Zero-allocation frame sync for all active missiles, trails, predicted impacts, and pings. */
  public update(
    missiles: readonly MissileGroundTruth[],
    impactEvents: readonly GroundImpactEvent[],
    simTimeS: number,
    selectedEntityId: string | null,
    camera: THREE.Camera,
  ): void {
    this.pickTargets.length = 0;

    let slotIdx = 0;
    const pulse = 0.85 + 0.25 * Math.sin(performance.now() * 0.015);

    for (let i = 0; i < missiles.length && slotIdx < MAX_RENDERED_MISSILES; i++) {
      const m = missiles[i];
      if (m.phase === 'IMPACTED') continue;

      const slot = this.slots[slotIdx++];
      slot.group.visible = this.showGroundTruth;
      slot.trailLine.visible = this.showGroundTruth;

      if (!this.showGroundTruth) {
        slot.predictedMarker.visible = false;
        continue;
      }

      eciToThree(m.position, this.tmpPos);
      slot.group.position.copy(this.tmpPos);

      // Orient missile nose along velocity vector
      eciToThree(m.velocity, this.tmpVel);
      if (this.tmpVel.lengthSq() > 1e-12) {
        this.tmpVel.normalize();
        this.tmpQuat.setFromUnitVectors(this.tmpUp, this.tmpVel);
        slot.group.quaternion.copy(this.tmpQuat);
      }

      // Distinguish warhead vs decoy & boost/maneuver coloring
      const warheadMat = slot.warheadMesh.material as THREE.MeshBasicMaterial;
      const trailMat = slot.trailLine.material as THREE.LineBasicMaterial;
      const isSelected = m.id === selectedEntityId;

      if (m.isDecoy) {
        if (slot.warheadMesh.geometry !== this.decoyGeo) {
          slot.warheadMesh.geometry = this.decoyGeo;
        }
        warheadMat.color.setHex(isSelected ? 0xfacc15 : 0x94a3b8);
        trailMat.color.setHex(0x64748b);
        trailMat.opacity = 0.45;
        slot.boostPlumeMesh.visible = false;
      } else {
        if (slot.warheadMesh.geometry !== this.warheadGeo) {
          slot.warheadMesh.geometry = this.warheadGeo;
        }
        if (isSelected) {
          warheadMat.color.setHex(0xfacc15);
        } else if (m.phase === 'BOOST') {
          warheadMat.color.setHex(0xf59e0b);
        } else if (m.phase === 'MANEUVER') {
          warheadMat.color.setHex(0xfb923c);
        } else {
          warheadMat.color.setHex(0xf43f5e);
        }
        trailMat.color.setHex(m.phase === 'MANEUVER' ? 0xfb923c : 0xf43f5e);
        trailMat.opacity = 0.72;

        // Glowing boost/divert plume
        const burning = m.phase === 'BOOST' || m.phase === 'MANEUVER';
        slot.boostPlumeMesh.visible = burning;
        if (burning) {
          slot.boostPlumeMesh.scale.setScalar(pulse);
        }
      }

      slot.selectRing.visible = isSelected;
      if (isSelected) {
        slot.selectRing.quaternion.copy(slot.group.quaternion).invert().multiply(camera.quaternion);
      }

      slot.hitMesh.userData.entityId = m.id;
      this.pickTargets.push(slot.hitMesh);

      // Update trail polyline buffer in-place (include live nose point at the end)
      const trail = m.trailEci;
      const maxHistoric = Math.min(trail.length, MAX_TRAIL_VERTS - 1);
      const buf = slot.trailBuffer;
      for (let k = 0; k < maxHistoric; k++) {
        eciToThree(trail[k], this.tmpPos);
        const o = k * 3;
        buf[o] = this.tmpPos.x;
        buf[o + 1] = this.tmpPos.y;
        buf[o + 2] = this.tmpPos.z;
      }
      // Append current exact nose position
      eciToThree(m.position, this.tmpPos);
      const lastOff = maxHistoric * 3;
      buf[lastOff] = this.tmpPos.x;
      buf[lastOff + 1] = this.tmpPos.y;
      buf[lastOff + 2] = this.tmpPos.z;

      const geo = slot.trailLine.geometry;
      geo.setDrawRange(0, maxHistoric + 1);
      (geo.attributes.position as THREE.BufferAttribute).needsUpdate = true;

      // Update predicted ballistic impact reticle on rotating ECEF Earth surface
      if (!m.isDecoy && m.predictedImpact) {
        llaToEcef(
          { latDeg: m.predictedImpact.latDeg, lonDeg: m.predictedImpact.lonDeg, altM: 32_000 },
          this.tmpEcef,
        );
        eciToThree(this.tmpEcef, this.tmpPos);
        slot.predictedMarker.position.copy(this.tmpPos);
        this.tmpNorm.copy(this.tmpPos).normalize();
        // RingGeometry lies in XY with +Z normal; align +Z to outward surface normal
        this.tmpQuat.setFromUnitVectors(this.tmpZAxis, this.tmpNorm);
        slot.predictedMarker.quaternion.copy(this.tmpQuat);
        slot.predictedMarker.visible = true;
      } else {
        slot.predictedMarker.visible = false;
      }
    }

    // Hide unused slots
    for (let i = slotIdx; i < MAX_RENDERED_MISSILES; i++) {
      this.slots[i].group.visible = false;
      this.slots[i].trailLine.visible = false;
      this.slots[i].predictedMarker.visible = false;
    }

    // Render subtle expanding ground impact pings on rotating Earth surface
    let pingIdx = 0;
    for (let i = impactEvents.length - 1; i >= 0 && pingIdx < MAX_IMPACT_PINGS; i--) {
      const ev = impactEvents[i];
      const ageS = simTimeS - ev.timestampS;
      if (ageS < 0 || ageS > 60) continue;

      const pSlot = this.pingSlots[pingIdx++];
      const tNorm = Math.min(ageS / 60, 1);
      const cycle = (ageS * 0.25) % 1;

      llaToEcef({ latDeg: ev.lla.latDeg, lonDeg: ev.lla.lonDeg, altM: 38_000 }, this.tmpEcef);
      eciToThree(this.tmpEcef, this.tmpPos);
      this.tmpNorm.copy(this.tmpPos).normalize();
      this.tmpQuat.setFromUnitVectors(this.tmpZAxis, this.tmpNorm);

      pSlot.ring.position.copy(this.tmpPos);
      pSlot.ring.quaternion.copy(this.tmpQuat);
      const scale = 1 + cycle * 3.2;
      pSlot.ring.scale.setScalar(scale);
      const ringMat = pSlot.ring.material as THREE.MeshBasicMaterial;
      ringMat.opacity = (1 - cycle) * (1 - tNorm * 0.7) * 0.85;
      ringMat.color.setHex(ev.isDecoy ? 0x94a3b8 : 0xf43f5e);
      pSlot.ring.visible = true;

      pSlot.core.position.copy(this.tmpPos);
      pSlot.core.quaternion.copy(this.tmpQuat);
      const coreMat = pSlot.core.material as THREE.MeshBasicMaterial;
      coreMat.opacity = (1 - tNorm) * 0.85;
      pSlot.core.visible = !ev.isDecoy;
    }

    for (let i = pingIdx; i < MAX_IMPACT_PINGS; i++) {
      this.pingSlots[i].ring.visible = false;
      this.pingSlots[i].core.visible = false;
    }
  }

  public dispose(): void {
    this.warheadGeo.dispose();
    this.decoyGeo.dispose();
    this.plumeGeo.dispose();
    this.hitGeo.dispose();
    this.selectRingGeo.dispose();
    this.predRingGeo.dispose();
    this.pingRingGeo.dispose();
    this.pingCoreGeo.dispose();
    this.plumeMat.dispose();
    this.hitMat.dispose();
    this.selectRingMat.dispose();
    for (const s of this.slots) {
      (s.warheadMesh.material as THREE.Material).dispose();
      s.trailLine.geometry.dispose();
      (s.trailLine.material as THREE.Material).dispose();
      (s.predictedMarker.material as THREE.Material).dispose();
    }
    for (const p of this.pingSlots) {
      (p.ring.material as THREE.Material).dispose();
      (p.core.material as THREE.Material).dispose();
    }
  }
}
