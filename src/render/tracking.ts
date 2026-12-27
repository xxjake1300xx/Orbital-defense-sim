import * as THREE from 'three';
import { llaToEcef } from '../sim/coords.ts';
import type {
  OislPacketPulse,
  SatelliteState,
  TrackBelief,
} from '../sim/interfaces.ts';
import type { OislGraph } from '../sim/oisl.ts';
import { clamp } from '../sim/math.ts';
import { eciToThree, eciXYZToThree } from './coords.ts';

const MAX_OISL_LINKS = 300;
const MAX_SIGHTLINES = 96;
const MAX_TRACK_SLOTS = 48;
const MAX_TRACK_TRAIL_VERTS = 224;
const MAX_ACTIVE_PULSE_VISUALS = 48;
const PULSE_REAL_DURATION_PER_HOP_S = 0.28;

interface TrackVisualSlot {
  group: THREE.Group;
  markerMesh: THREE.Mesh;
  wireSphere: THREE.Mesh;
  fillSphere: THREE.Mesh;
  selectRing: THREE.Mesh;
  hitMesh: THREE.Mesh;
  trailLine: THREE.Line;
  trailBuffer: Float32Array;
  predictedMarker: THREE.Mesh;
}

interface PulseVisualSlot {
  beamLine: THREE.Line;
  beamBuffer: Float32Array;
  headMesh: THREE.Mesh;
}

interface ActiveVisualPulse {
  pulse: OislPacketPulse;
  startRealMs: number;
}

/**
 * Zero-allocation Three.js renderer for Phase 3 sensor-belief & OISL mesh layers:
 * - Dim cyan static OISL mesh links
 * - Bright animated laser pulses traversing exact Dijkstra hops
 * - Subtle active stereo IR observation sightlines
 * - EKF estimated track diamond markers & translucent wireframe 1-sigma uncertainty spheres
 * - EKF-only trajectory trails & predicted impact markers (visible even when ground truth is hidden)
 */
export class TrackingRenderer {
  public readonly eciGroup = new THREE.Group();
  public readonly ecefSurfaceGroup = new THREE.Group();
  public readonly pickTargets: THREE.Object3D[] = [];

  private readonly oislGroup = new THREE.Group();
  private readonly tracksGroup = new THREE.Group();

  // Static OISL links buffer
  private readonly oislBuffer = new Float32Array(MAX_OISL_LINKS * 6);
  private readonly oislLines: THREE.LineSegments;

  // Active IR bearing sightlines buffer
  private readonly sightlineBuffer = new Float32Array(MAX_SIGHTLINES * 6);
  private readonly sightlines: THREE.LineSegments;

  // Pooled track visuals
  private readonly trackSlots: TrackVisualSlot[] = [];

  // Pooled animated laser pulses
  private readonly pulseSlots: PulseVisualSlot[] = [];
  private readonly visualPulses = new Map<string, ActiveVisualPulse>();
  private readonly seenPulseIds = new Set<string>();
  private readonly routeLastAnimMs = new Map<string, number>();

  // Shared geometries & materials
  private readonly markerGeo: THREE.OctahedronGeometry;
  private readonly sphereGeo: THREE.IcosahedronGeometry;
  private readonly hitGeo: THREE.SphereGeometry;
  private readonly selectRingGeo: THREE.RingGeometry;
  private readonly predRingGeo: THREE.RingGeometry;
  private readonly pulseHeadGeo: THREE.SphereGeometry;
  private readonly hitMat: THREE.MeshBasicMaterial;
  private readonly selectRingMat: THREE.MeshBasicMaterial;

  // Zero-allocation scratch objects
  private readonly satPosLookup = new Map<string, THREE.Vector3>();
  private readonly satVecPool: THREE.Vector3[] = [];
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpA = new THREE.Vector3();
  private readonly tmpB = new THREE.Vector3();
  private readonly tmpNorm = new THREE.Vector3();
  private readonly tmpZAxis = new THREE.Vector3(0, 0, 1);
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpEcef = { x: 0, y: 0, z: 0 };

  private showOislMesh = true;
  private showUncertaintySpheres = true;

  constructor() {
    this.eciGroup.name = 'tracking-eci-group';
    this.ecefSurfaceGroup.name = 'tracking-ecef-surface-group';
    this.eciGroup.add(this.oislGroup, this.tracksGroup);

    // Pre-allocate satellite position scratch pool (up to 32 sats)
    for (let i = 0; i < 32; i++) {
      this.satVecPool.push(new THREE.Vector3());
    }

    // 1. Dim cyan static OISL laser links
    const oislGeo = new THREE.BufferGeometry();
    const oislAttr = new THREE.BufferAttribute(this.oislBuffer, 3);
    oislAttr.setUsage(THREE.DynamicDrawUsage);
    oislGeo.setAttribute('position', oislAttr);
    oislGeo.setDrawRange(0, 0);
    const oislMat = new THREE.LineBasicMaterial({
      color: 0x0ea5e9,
      transparent: true,
      opacity: 0.24,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.oislLines = new THREE.LineSegments(oislGeo, oislMat);
    this.oislLines.frustumCulled = false;
    this.oislLines.raycast = () => {};
    this.oislGroup.add(this.oislLines);

    // 2. Subtle IR bearing sightlines (observer sat -> tracked EKF belief)
    const sightGeo = new THREE.BufferGeometry();
    const sightAttr = new THREE.BufferAttribute(this.sightlineBuffer, 3);
    sightAttr.setUsage(THREE.DynamicDrawUsage);
    sightGeo.setAttribute('position', sightAttr);
    sightGeo.setDrawRange(0, 0);
    const sightMat = new THREE.LineBasicMaterial({
      color: 0x34d399,
      transparent: true,
      opacity: 0.16,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.sightlines = new THREE.LineSegments(sightGeo, sightMat);
    this.sightlines.frustumCulled = false;
    this.sightlines.raycast = () => {};
    this.tracksGroup.add(this.sightlines);

    // Shared track & pulse geometries
    this.markerGeo = new THREE.OctahedronGeometry(0.082, 0);
    this.sphereGeo = new THREE.IcosahedronGeometry(1, 2);
    this.hitGeo = new THREE.SphereGeometry(0.32, 10, 8);
    this.selectRingGeo = new THREE.RingGeometry(0.22, 0.27, 24);
    this.predRingGeo = new THREE.RingGeometry(0.075, 0.115, 20);
    this.pulseHeadGeo = new THREE.SphereGeometry(0.085, 8, 6);

    this.hitMat = new THREE.MeshBasicMaterial({ visible: false });
    this.selectRingMat = new THREE.MeshBasicMaterial({
      color: 0xfacc15,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.95,
      depthTest: false,
    });

    // 3. Pre-allocated EKF track & uncertainty sphere pool
    for (let i = 0; i < MAX_TRACK_SLOTS; i++) {
      const group = new THREE.Group();
      group.visible = false;

      const markerMat = new THREE.MeshBasicMaterial({ color: 0x34d399 });
      const markerMesh = new THREE.Mesh(this.markerGeo, markerMat);
      markerMesh.raycast = () => {};
      group.add(markerMesh);

      const wireMat = new THREE.MeshBasicMaterial({
        color: 0x34d399,
        wireframe: true,
        transparent: true,
        opacity: 0.44,
        depthWrite: false,
      });
      const wireSphere = new THREE.Mesh(this.sphereGeo, wireMat);
      wireSphere.raycast = () => {};
      group.add(wireSphere);

      const fillMat = new THREE.MeshBasicMaterial({
        color: 0x34d399,
        transparent: true,
        opacity: 0.085,
        depthWrite: false,
        side: THREE.DoubleSide,
      });
      const fillSphere = new THREE.Mesh(this.sphereGeo, fillMat);
      fillSphere.raycast = () => {};
      group.add(fillSphere);

      const selectRing = new THREE.Mesh(this.selectRingGeo, this.selectRingMat);
      selectRing.visible = false;
      selectRing.renderOrder = 13;
      selectRing.raycast = () => {};
      group.add(selectRing);

      const hitMesh = new THREE.Mesh(this.hitGeo, this.hitMat);
      hitMesh.userData = { entityType: 'track', entityId: '' };
      group.add(hitMesh);

      const trailBuffer = new Float32Array(MAX_TRACK_TRAIL_VERTS * 3);
      const trailGeo = new THREE.BufferGeometry();
      const trailAttr = new THREE.BufferAttribute(trailBuffer, 3);
      trailAttr.setUsage(THREE.DynamicDrawUsage);
      trailGeo.setAttribute('position', trailAttr);
      trailGeo.setDrawRange(0, 0);
      const trailMat = new THREE.LineBasicMaterial({
        color: 0x34d399,
        transparent: true,
        opacity: 0.65,
        depthWrite: false,
      });
      const trailLine = new THREE.Line(trailGeo, trailMat);
      trailLine.frustumCulled = false;
      trailLine.visible = false;
      trailLine.raycast = () => {};

      const predMat = new THREE.MeshBasicMaterial({
        color: 0x34d399,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.72,
        depthWrite: false,
      });
      const predictedMarker = new THREE.Mesh(this.predRingGeo, predMat);
      predictedMarker.visible = false;
      predictedMarker.raycast = () => {};

      this.tracksGroup.add(group, trailLine);
      this.ecefSurfaceGroup.add(predictedMarker);

      this.trackSlots.push({
        group,
        markerMesh,
        wireSphere,
        fillSphere,
        selectRing,
        hitMesh,
        trailLine,
        trailBuffer,
        predictedMarker,
      });
    }

    // 4. Pre-allocated animated laser packet pulse visuals
    for (let i = 0; i < MAX_ACTIVE_PULSE_VISUALS; i++) {
      const beamBuffer = new Float32Array(6); // 2 vertices (tail -> head along active hop)
      const beamGeo = new THREE.BufferGeometry();
      const beamAttr = new THREE.BufferAttribute(beamBuffer, 3);
      beamAttr.setUsage(THREE.DynamicDrawUsage);
      beamGeo.setAttribute('position', beamAttr);
      const beamMat = new THREE.LineBasicMaterial({
        color: 0x67e8f9,
        transparent: true,
        opacity: 0.96,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const beamLine = new THREE.Line(beamGeo, beamMat);
      beamLine.frustumCulled = false;
      beamLine.visible = false;
      beamLine.raycast = () => {};

      const headMat = new THREE.MeshBasicMaterial({
        color: 0xe0f2fe,
        transparent: true,
        opacity: 0.98,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const headMesh = new THREE.Mesh(this.pulseHeadGeo, headMat);
      headMesh.visible = false;
      headMesh.raycast = () => {};

      this.oislGroup.add(beamLine, headMesh);
      this.pulseSlots.push({ beamLine, beamBuffer, headMesh });
    }
  }

  public setOislVisible(visible: boolean): void {
    this.showOislMesh = visible;
    this.oislGroup.visible = visible;
  }

  public setUncertaintySpheresVisible(visible: boolean): void {
    this.showUncertaintySpheres = visible;
  }

  /** Zero-allocation per-frame sync for OISL mesh, animated pulses, and EKF belief tracks. */
  public update(
    satellites: readonly SatelliteState[],
    oislGraph: OislGraph,
    tracks: readonly TrackBelief[],
    pulses: readonly OislPacketPulse[],
    selectedEntityId: string | null,
    camera: THREE.Camera,
    nowRealMs: number,
  ): void {
    this.pickTargets.length = 0;

    // 1. Build reusable satellite Three.js position lookup (zero allocations)
    this.satPosLookup.clear();
    const satCount = Math.min(satellites.length, this.satVecPool.length);
    for (let i = 0; i < satCount; i++) {
      const sat = satellites[i];
      const vec = this.satVecPool[i];
      eciToThree(sat.position, vec);
      this.satPosLookup.set(sat.id, vec);
    }

    // 2. Update static OISL cyan mesh links
    if (this.showOislMesh) {
      const linkCount = Math.min(oislGraph.links.length, MAX_OISL_LINKS);
      let vertIdx = 0;
      for (let i = 0; i < linkCount; i++) {
        const link = oislGraph.links[i];
        const pA = this.satPosLookup.get(link.fromId);
        const pB = this.satPosLookup.get(link.toId);
        if (!pA || !pB) continue;
        this.oislBuffer[vertIdx++] = pA.x;
        this.oislBuffer[vertIdx++] = pA.y;
        this.oislBuffer[vertIdx++] = pA.z;
        this.oislBuffer[vertIdx++] = pB.x;
        this.oislBuffer[vertIdx++] = pB.y;
        this.oislBuffer[vertIdx++] = pB.z;
      }
      this.oislLines.geometry.setDrawRange(0, vertIdx / 3);
      (this.oislLines.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    }

    // 3. Ingest newly emitted OISL packets into real-time visual animation registry
    // Rate-limit identical routes to >= 320 ms real-time spacing so 50x dilation stays crisp
    for (let i = 0; i < pulses.length; i++) {
      const p = pulses[i];
      if (this.seenPulseIds.has(p.id)) continue;
      this.seenPulseIds.add(p.id);
      if (this.seenPulseIds.size > 400) {
        this.seenPulseIds.clear();
        for (const k of this.visualPulses.keys()) this.seenPulseIds.add(k);
      }

      const routeKey = p.hops.join('>');
      const lastMs = this.routeLastAnimMs.get(routeKey) ?? -1e9;
      if (p.type === 'EKF_CONVERGED' || p.type === 'STEREO_LOCK' || nowRealMs - lastMs >= 320) {
        this.routeLastAnimMs.set(routeKey, nowRealMs);
        this.visualPulses.set(p.id, { pulse: p, startRealMs: nowRealMs });
      }
    }

    // Animate bright laser pulses along exact Dijkstra hops
    let pSlotIdx = 0;
    for (const [id, vp] of this.visualPulses.entries()) {
      const numHops = vp.pulse.hops.length - 1;
      const elapsedRealS = (nowRealMs - vp.startRealMs) * 0.001;
      const totalVisualS = numHops * PULSE_REAL_DURATION_PER_HOP_S;

      if (numHops < 1 || elapsedRealS >= totalVisualS) {
        this.visualPulses.delete(id);
        continue;
      }

      if (!this.showOislMesh || pSlotIdx >= MAX_ACTIVE_PULSE_VISUALS) {
        continue;
      }

      const hopFloat = elapsedRealS / PULSE_REAL_DURATION_PER_HOP_S;
      const hopIdx = Math.min(Math.floor(hopFloat), numHops - 1);
      const tHead = hopFloat - hopIdx;
      const tTail = Math.max(0, tHead - 0.38);

      const fromPos = this.satPosLookup.get(vp.pulse.hops[hopIdx]);
      const toPos = this.satPosLookup.get(vp.pulse.hops[hopIdx + 1]);
      if (!fromPos || !toPos) continue;

      const slot = this.pulseSlots[pSlotIdx++];
      this.tmpA.lerpVectors(fromPos, toPos, tTail);
      this.tmpB.lerpVectors(fromPos, toPos, tHead);

      slot.beamBuffer[0] = this.tmpA.x;
      slot.beamBuffer[1] = this.tmpA.y;
      slot.beamBuffer[2] = this.tmpA.z;
      slot.beamBuffer[3] = this.tmpB.x;
      slot.beamBuffer[4] = this.tmpB.y;
      slot.beamBuffer[5] = this.tmpB.z;
      (slot.beamLine.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;

      const pulseColor =
        vp.pulse.type === 'EKF_CONVERGED'
          ? 0x34d399
          : vp.pulse.type === 'STEREO_LOCK'
            ? 0xfacc15
            : 0x38bdf8;
      (slot.beamLine.material as THREE.LineBasicMaterial).color.setHex(pulseColor);
      (slot.headMesh.material as THREE.MeshBasicMaterial).color.setHex(
        vp.pulse.type === 'EKF_CONVERGED' ? 0xa7f3d0 : 0xe0f2fe,
      );

      slot.beamLine.visible = true;
      slot.headMesh.position.copy(this.tmpB);
      slot.headMesh.visible = true;
    }

    for (let i = pSlotIdx; i < MAX_ACTIVE_PULSE_VISUALS; i++) {
      this.pulseSlots[i].beamLine.visible = false;
      this.pulseSlots[i].headMesh.visible = false;
    }

    // 4. Update EKF track markers, wireframe 1-sigma uncertainty spheres, trails & sightlines
    let sightVertIdx = 0;
    const activeTracks = Math.min(tracks.length, MAX_TRACK_SLOTS);
    const spinAngle = nowRealMs * 0.00045;

    for (let i = 0; i < activeTracks; i++) {
      const trk = tracks[i];
      const slot = this.trackSlots[i];

      eciXYZToThree(trk.state[0], trk.state[1], trk.state[2], this.tmpPos);
      slot.group.position.copy(this.tmpPos);
      slot.group.visible = true;
      slot.trailLine.visible = true;

      const isSelected =
        trk.trackId === selectedEntityId || trk.correlationId === selectedEntityId;
      const colorHex =
        trk.status === 'CONVERGED'
          ? 0x34d399
          : trk.status === 'COASTING'
            ? 0xf59e0b
            : 0x22d3ee;

      (slot.markerMesh.material as THREE.MeshBasicMaterial).color.setHex(
        isSelected ? 0xfacc15 : colorHex,
      );
      slot.markerMesh.rotation.y = spinAngle * 2.2;

      // Wireframe 1-sigma uncertainty sphere:
      // Monotonic visual radius reflecting true sigmaPositionM (visibly contracts on stereo convergence
      // and inflates during LEO blind-spot coasting)
      const sigmaKm = Math.max(trk.sigmaPositionM * 1e-3, 0.05);
      const visualRadius = clamp(Math.pow(sigmaKm, 0.55) * 0.095, 0.085, 1.05);

      slot.wireSphere.visible = this.showUncertaintySpheres;
      slot.fillSphere.visible = this.showUncertaintySpheres;
      if (this.showUncertaintySpheres) {
        slot.wireSphere.scale.setScalar(visualRadius);
        slot.fillSphere.scale.setScalar(visualRadius);
        slot.wireSphere.rotation.y = spinAngle;
        slot.wireSphere.rotation.x = spinAngle * 0.6;
        (slot.wireSphere.material as THREE.MeshBasicMaterial).color.setHex(colorHex);
        (slot.fillSphere.material as THREE.MeshBasicMaterial).color.setHex(colorHex);
      }

      slot.selectRing.visible = isSelected;
      if (isSelected) {
        slot.selectRing.quaternion.copy(camera.quaternion);
      }

      // Clicking a track selects its correlated threat/track
      slot.hitMesh.userData.entityType = 'track';
      slot.hitMesh.userData.entityId = trk.trackId;
      this.pickTargets.push(slot.hitMesh);

      // Update EKF belief trail buffer in-place
      const trail = trk.trailEci;
      const histCount = Math.min(trail.length, MAX_TRACK_TRAIL_VERTS - 1);
      const buf = slot.trailBuffer;
      for (let k = 0; k < histCount; k++) {
        eciToThree(trail[k], this.tmpA);
        const o = k * 3;
        buf[o] = this.tmpA.x;
        buf[o + 1] = this.tmpA.y;
        buf[o + 2] = this.tmpA.z;
      }
      const endOff = histCount * 3;
      buf[endOff] = this.tmpPos.x;
      buf[endOff + 1] = this.tmpPos.y;
      buf[endOff + 2] = this.tmpPos.z;
      slot.trailLine.geometry.setDrawRange(0, histCount + 1);
      (slot.trailLine.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
      (slot.trailLine.material as THREE.LineBasicMaterial).color.setHex(colorHex);

      // Update EKF-derived predicted impact reticle on rotating Earth surface
      if (trk.predictedImpact) {
        llaToEcef(
          { latDeg: trk.predictedImpact.latDeg, lonDeg: trk.predictedImpact.lonDeg, altM: 34_000 },
          this.tmpEcef,
        );
        eciToThree(this.tmpEcef, this.tmpA);
        slot.predictedMarker.position.copy(this.tmpA);
        this.tmpNorm.copy(this.tmpA).normalize();
        this.tmpQuat.setFromUnitVectors(this.tmpZAxis, this.tmpNorm);
        slot.predictedMarker.quaternion.copy(this.tmpQuat);
        (slot.predictedMarker.material as THREE.MeshBasicMaterial).color.setHex(colorHex);
        slot.predictedMarker.visible = true;
      } else {
        slot.predictedMarker.visible = false;
      }

      // Active IR optical bearing sightlines from observing satellites to EKF track
      for (let oIdx = 0; oIdx < trk.observerIds.length; oIdx++) {
        if (sightVertIdx + 6 > MAX_SIGHTLINES * 6) break;
        const satVec = this.satPosLookup.get(trk.observerIds[oIdx]);
        if (!satVec) continue;
        this.sightlineBuffer[sightVertIdx++] = satVec.x;
        this.sightlineBuffer[sightVertIdx++] = satVec.y;
        this.sightlineBuffer[sightVertIdx++] = satVec.z;
        this.sightlineBuffer[sightVertIdx++] = this.tmpPos.x;
        this.sightlineBuffer[sightVertIdx++] = this.tmpPos.y;
        this.sightlineBuffer[sightVertIdx++] = this.tmpPos.z;
      }
    }

    for (let i = activeTracks; i < MAX_TRACK_SLOTS; i++) {
      this.trackSlots[i].group.visible = false;
      this.trackSlots[i].trailLine.visible = false;
      this.trackSlots[i].predictedMarker.visible = false;
    }

    this.sightlines.geometry.setDrawRange(0, sightVertIdx / 3);
    (this.sightlines.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
  }

  public dispose(): void {
    this.oislLines.geometry.dispose();
    (this.oislLines.material as THREE.Material).dispose();
    this.sightlines.geometry.dispose();
    (this.sightlines.material as THREE.Material).dispose();
    this.markerGeo.dispose();
    this.sphereGeo.dispose();
    this.hitGeo.dispose();
    this.selectRingGeo.dispose();
    this.predRingGeo.dispose();
    this.pulseHeadGeo.dispose();
    this.hitMat.dispose();
    this.selectRingMat.dispose();

    for (const s of this.trackSlots) {
      (s.markerMesh.material as THREE.Material).dispose();
      (s.wireSphere.material as THREE.Material).dispose();
      (s.fillSphere.material as THREE.Material).dispose();
      s.trailLine.geometry.dispose();
      (s.trailLine.material as THREE.Material).dispose();
      (s.predictedMarker.material as THREE.Material).dispose();
    }
    for (const p of this.pulseSlots) {
      p.beamLine.geometry.dispose();
      (p.beamLine.material as THREE.Material).dispose();
      (p.headMesh.material as THREE.Material).dispose();
    }
  }
}
