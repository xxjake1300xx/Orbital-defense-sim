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
  streakMesh: THREE.Mesh;
  streakPosBuffer: Float32Array;
  headSprite: THREE.Sprite;
}

interface ActiveVisualPulse {
  pulse: OislPacketPulse;
  startRealMs: number;
}

function createCyanPhotonTexture(): THREE.CanvasTexture {
  const size = 64;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const half = size * 0.5;
    const grad = ctx.createRadialGradient(half, half, 0, half, half, half);
    grad.addColorStop(0.0, 'rgba(255, 255, 255, 1.0)');
    grad.addColorStop(0.22, 'rgba(224, 250, 255, 0.96)');
    grad.addColorStop(0.5, 'rgba(0, 240, 255, 0.52)');
    grad.addColorStop(1.0, 'rgba(0, 229, 255, 0.0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function createPulseStreakMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTailColor: { value: new THREE.Color(0x00e5ff) },
      uHeadColor: { value: new THREE.Color(0xe0faff) },
    },
    vertexShader: /* glsl */ `
      attribute vec2 aUv;
      varying vec2 vUv;
      void main() {
        vUv = aUv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uTailColor;
      uniform vec3 uHeadColor;
      varying vec2 vUv;
      void main() {
        float perp = (vUv.y - 0.5) * 2.0;
        float core = exp(-perp * perp * 9.0);
        float glow = exp(-perp * perp * 2.4) * 0.55;
        float along = smoothstep(0.0, 0.85, vUv.x) * smoothstep(1.0, 0.92, vUv.x);
        float intensity = (core + glow) * along;
        if (intensity < 0.01) discard;
        vec3 col = mix(uTailColor, uHeadColor, smoothstep(0.45, 0.98, vUv.x));
        gl_FragColor = vec4(col, clamp(intensity, 0.0, 1.0));
      }
    `,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
  });
}

function createSightlineShaderMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
    },
    vertexShader: /* glsl */ `
      attribute float aT;
      varying float vT;
      void main() {
        vT = aT;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      varying float vT;
      void main() {
        float dash = fract(vT * 22.0 - uTime * 1.15);
        if (dash > 0.50) discard;
        vec3 col = mix(vec3(0.91, 0.47, 0.98), vec3(0.98, 0.75, 0.14), vT);
        float alpha = 0.58 * smoothstep(0.0, 0.06, vT) * smoothstep(1.0, 0.96, vT);
        gl_FragColor = vec4(col, alpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
}

/**
 * Zero-allocation Three.js renderer for Phase 3 sensor-belief & OISL mesh layers:
 * - Dim idle cyan static OISL links (~12% opacity) so the globe stays clean
 * - Bright, crisp electric-cyan OISL packet streaks traveling hop-by-hop
 * - Live thin dashed amber/magenta optical IR tracking sightlines (stereo lock >= 2 sats)
 * - Distinct Amber EKF diamond markers & wireframe 1-sigma uncertainty spheres
 * - Amber EKF belief trails & predicted impact markers (clearly distinct from red Ground Truth)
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

  // Active dashed amber/magenta IR bearing sightlines buffer
  private readonly sightlineBuffer = new Float32Array(MAX_SIGHTLINES * 6);
  private readonly sightlines: THREE.LineSegments;
  private readonly sightlineMat: THREE.ShaderMaterial;

  // Pooled track visuals
  private readonly trackSlots: TrackVisualSlot[] = [];

  // Pooled animated electric-cyan laser packet streaks
  private readonly pulseSlots: PulseVisualSlot[] = [];
  private readonly visualPulses = new Map<string, ActiveVisualPulse>();
  private readonly seenPulseIds = new Set<string>();
  private readonly routeLastAnimMs = new Map<string, number>();

  // Shared geometries & materials
  private readonly markerGeo: THREE.OctahedronGeometry;
  private readonly markerEdgesGeo: THREE.EdgesGeometry;
  private readonly markerEdgeMat: THREE.LineBasicMaterial;
  private readonly sphereGeo: THREE.IcosahedronGeometry;
  private readonly hitGeo: THREE.SphereGeometry;
  private readonly selectRingGeo: THREE.RingGeometry;
  private readonly predRingGeo: THREE.RingGeometry;
  private readonly photonTex: THREE.CanvasTexture;
  private readonly pulseStreakMat: THREE.ShaderMaterial;
  private readonly pulseHeadMat: THREE.SpriteMaterial;
  private readonly sharedStreakIndices: THREE.Uint16BufferAttribute;
  private readonly sharedStreakUvs: THREE.BufferAttribute;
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

    // 1. Dim idle OISL static links (~12% opacity, normal blending to prevent over-bright clutter)
    const oislGeo = new THREE.BufferGeometry();
    const oislAttr = new THREE.BufferAttribute(this.oislBuffer, 3);
    oislAttr.setUsage(THREE.DynamicDrawUsage);
    oislGeo.setAttribute('position', oislAttr);
    oislGeo.setDrawRange(0, 0);
    const oislMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.12,
      depthWrite: false,
    });
    this.oislLines = new THREE.LineSegments(oislGeo, oislMat);
    this.oislLines.frustumCulled = false;
    this.oislLines.raycast = () => {};
    this.oislGroup.add(this.oislLines);

    // 2. Live thin dashed amber/magenta IR tracking sightlines (stereo lock >= 2 sats)
    const sightGeo = new THREE.BufferGeometry();
    const sightAttr = new THREE.BufferAttribute(this.sightlineBuffer, 3);
    sightAttr.setUsage(THREE.DynamicDrawUsage);
    sightGeo.setAttribute('position', sightAttr);

    const sightT = new Float32Array(MAX_SIGHTLINES * 2);
    for (let i = 0; i < MAX_SIGHTLINES; i++) {
      sightT[i * 2] = 0.0;
      sightT[i * 2 + 1] = 1.0;
    }
    sightGeo.setAttribute('aT', new THREE.BufferAttribute(sightT, 1));
    sightGeo.setDrawRange(0, 0);

    this.sightlineMat = createSightlineShaderMaterial();
    this.sightlines = new THREE.LineSegments(sightGeo, this.sightlineMat);
    this.sightlines.frustumCulled = false;
    this.sightlines.raycast = () => {};
    this.tracksGroup.add(this.sightlines);

    // Shared track & pulse geometries
    this.markerGeo = new THREE.OctahedronGeometry(0.11, 0);
    this.markerGeo.scale(0.85, 1.35, 0.85);
    this.markerEdgesGeo = new THREE.EdgesGeometry(this.markerGeo);
    this.markerEdgeMat = new THREE.LineBasicMaterial({
      color: 0xfef08a,
      transparent: true,
      opacity: 0.92,
    });

    this.sphereGeo = new THREE.IcosahedronGeometry(1, 1);
    this.hitGeo = new THREE.SphereGeometry(0.32, 10, 8);
    this.selectRingGeo = new THREE.RingGeometry(0.24, 0.295, 24);
    this.predRingGeo = new THREE.RingGeometry(0.075, 0.115, 20);

    this.photonTex = createCyanPhotonTexture();
    this.pulseStreakMat = createPulseStreakMaterial();
    this.pulseHeadMat = new THREE.SpriteMaterial({
      map: this.photonTex,
      color: 0xe0faff,
      transparent: true,
      opacity: 0.98,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.sharedStreakIndices = new THREE.Uint16BufferAttribute([0, 1, 2, 1, 3, 2], 1);
    this.sharedStreakUvs = new THREE.BufferAttribute(
      new Float32Array([
        0, 0, // tail bottom
        0, 1, // tail top
        1, 0, // head bottom
        1, 1, // head top
      ]),
      2,
    );

    this.hitMat = new THREE.MeshBasicMaterial({ visible: false });
    this.selectRingMat = new THREE.MeshBasicMaterial({
      color: 0xfacc15,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.95,
      depthTest: false,
    });

    // 3. Pre-allocated Amber EKF belief diamond & wireframe 1-sigma uncertainty sphere pool
    for (let i = 0; i < MAX_TRACK_SLOTS; i++) {
      const group = new THREE.Group();
      group.visible = false;

      const markerMat = new THREE.MeshBasicMaterial({ color: 0xfbbf24 });
      const markerMesh = new THREE.Mesh(this.markerGeo, markerMat);
      markerMesh.add(new THREE.LineSegments(this.markerEdgesGeo, this.markerEdgeMat));
      markerMesh.raycast = () => {};
      group.add(markerMesh);

      const wireMat = new THREE.MeshBasicMaterial({
        color: 0xf59e0b,
        wireframe: true,
        transparent: true,
        opacity: 0.58,
        depthWrite: false,
      });
      const wireSphere = new THREE.Mesh(this.sphereGeo, wireMat);
      wireSphere.raycast = () => {};
      group.add(wireSphere);

      const fillMat = new THREE.MeshBasicMaterial({
        color: 0xf59e0b,
        transparent: true,
        opacity: 0.08,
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
        color: 0xf59e0b,
        transparent: true,
        opacity: 0.44,
        depthWrite: false,
      });
      const trailLine = new THREE.Line(trailGeo, trailMat);
      trailLine.frustumCulled = false;
      trailLine.visible = false;
      trailLine.raycast = () => {};

      const predMat = new THREE.MeshBasicMaterial({
        color: 0xfbbf24,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.65,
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

    // 4. Pre-allocated electric-cyan animated laser packet streak visuals
    for (let i = 0; i < MAX_ACTIVE_PULSE_VISUALS; i++) {
      const streakPosBuffer = new Float32Array(12); // 4 vertices * 3 floats
      const streakGeo = new THREE.BufferGeometry();
      const posAttr = new THREE.BufferAttribute(streakPosBuffer, 3);
      posAttr.setUsage(THREE.DynamicDrawUsage);
      streakGeo.setAttribute('position', posAttr);
      streakGeo.setAttribute('aUv', this.sharedStreakUvs);
      streakGeo.setIndex(this.sharedStreakIndices);

      const streakMesh = new THREE.Mesh(streakGeo, this.pulseStreakMat);
      streakMesh.frustumCulled = false;
      streakMesh.visible = false;
      streakMesh.raycast = () => {};

      const headSprite = new THREE.Sprite(this.pulseHeadMat);
      headSprite.visible = false;
      headSprite.scale.setScalar(0.38);
      headSprite.raycast = () => {};

      this.oislGroup.add(streakMesh, headSprite);
      this.pulseSlots.push({ streakMesh, streakPosBuffer, headSprite });
    }
  }

  public setOislVisible(visible: boolean): void {
    this.showOislMesh = visible;
    this.oislGroup.visible = visible;
  }

  public setUncertaintySpheresVisible(visible: boolean): void {
    this.showUncertaintySpheres = visible;
  }

  /** Zero-allocation per-frame sync for OISL mesh, electric-cyan streaks, dashed IR rays, and amber EKF tracks. */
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

    const camX = camera.position.x;
    const camY = camera.position.y;
    const camZ = camera.position.z;

    this.sightlineMat.uniforms.uTime.value = nowRealMs * 0.001;

    // 1. Build reusable satellite Three.js position lookup (zero allocations)
    this.satPosLookup.clear();
    const satCount = Math.min(satellites.length, this.satVecPool.length);
    for (let i = 0; i < satCount; i++) {
      const sat = satellites[i];
      const vec = this.satVecPool[i];
      eciToThree(sat.position, vec);
      this.satPosLookup.set(sat.id, vec);
    }

    // 2. Update dim idle static OISL mesh links (~12% opacity)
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

    // Animate bright electric-cyan streak quads hop-by-hop along exact Dijkstra routes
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
      const tTail = Math.max(0, tHead - 0.42);

      const fromPos = this.satPosLookup.get(vp.pulse.hops[hopIdx]);
      const toPos = this.satPosLookup.get(vp.pulse.hops[hopIdx + 1]);
      if (!fromPos || !toPos) continue;

      const slot = this.pulseSlots[pSlotIdx++];
      this.tmpA.lerpVectors(fromPos, toPos, tTail);
      this.tmpB.lerpVectors(fromPos, toPos, tHead);

      const dx = this.tmpB.x - this.tmpA.x;
      const dy = this.tmpB.y - this.tmpA.y;
      const dz = this.tmpB.z - this.tmpA.z;

      const mx = 0.5 * (this.tmpA.x + this.tmpB.x);
      const my = 0.5 * (this.tmpA.y + this.tmpB.y);
      const mz = 0.5 * (this.tmpA.z + this.tmpB.z);
      const vx = camX - mx;
      const vy = camY - my;
      const vz = camZ - mz;
      const camDist = Math.sqrt(vx * vx + vy * vy + vz * vz);

      let sx = dy * vz - dz * vy;
      let sy = dz * vx - dx * vz;
      let sz = dx * vy - dy * vx;
      const sLen = Math.sqrt(sx * sx + sy * sy + sz * sz);
      const halfW = clamp(camDist * 0.0032, 0.032, 0.11);
      if (sLen > 1e-8) {
        const scale = halfW / sLen;
        sx *= scale;
        sy *= scale;
        sz *= scale;
      } else {
        sx = halfW;
        sy = 0;
        sz = 0;
      }

      const buf = slot.streakPosBuffer;
      // tail bottom (0)
      buf[0] = this.tmpA.x - sx;
      buf[1] = this.tmpA.y - sy;
      buf[2] = this.tmpA.z - sz;
      // tail top (1)
      buf[3] = this.tmpA.x + sx;
      buf[4] = this.tmpA.y + sy;
      buf[5] = this.tmpA.z + sz;
      // head bottom (2)
      buf[6] = this.tmpB.x - sx;
      buf[7] = this.tmpB.y - sy;
      buf[8] = this.tmpB.z - sz;
      // head top (3)
      buf[9] = this.tmpB.x + sx;
      buf[10] = this.tmpB.y + sy;
      buf[11] = this.tmpB.z + sz;
      (slot.streakMesh.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;

      slot.streakMesh.visible = true;
      slot.headSprite.position.copy(this.tmpB);
      slot.headSprite.scale.setScalar(clamp(camDist * 0.022, 0.28, 0.72));
      slot.headSprite.visible = true;
    }

    for (let i = pSlotIdx; i < MAX_ACTIVE_PULSE_VISUALS; i++) {
      this.pulseSlots[i].streakMesh.visible = false;
      this.pulseSlots[i].headSprite.visible = false;
    }

    // 4. Update Amber EKF diamond markers, wireframe 1-sigma spheres, trails & stereo IR sightlines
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

      const camDist = camera.position.distanceTo(this.tmpPos);
      const isSelected =
        trk.trackId === selectedEntityId || trk.correlationId === selectedEntityId;
      const colorHex =
        trk.status === 'COASTING' ? 0xea580c : 0xfbbf24;

      (slot.markerMesh.material as THREE.MeshBasicMaterial).color.setHex(
        isSelected ? 0xfacc15 : colorHex,
      );
      slot.markerMesh.scale.setScalar(clamp(camDist * 0.036, 0.72, 2.0));
      slot.markerMesh.rotation.y = spinAngle * 2.0;

      // Distinct Amber wireframe 1-sigma uncertainty sphere
      const sigmaKm = Math.max(trk.sigmaPositionM * 1e-3, 0.05);
      const visualRadius = clamp(Math.pow(sigmaKm, 0.55) * 0.095, 0.135, 1.15);

      slot.wireSphere.visible = this.showUncertaintySpheres;
      slot.fillSphere.visible = this.showUncertaintySpheres;
      if (this.showUncertaintySpheres) {
        slot.wireSphere.scale.setScalar(visualRadius);
        slot.fillSphere.scale.setScalar(visualRadius);
        slot.wireSphere.rotation.y = spinAngle;
        slot.wireSphere.rotation.x = spinAngle * 0.6;
        (slot.wireSphere.material as THREE.MeshBasicMaterial).color.setHex(
          trk.status === 'COASTING' ? 0xea580c : 0xf59e0b,
        );
        (slot.fillSphere.material as THREE.MeshBasicMaterial).color.setHex(
          trk.status === 'COASTING' ? 0xea580c : 0xf59e0b,
        );
      }

      slot.selectRing.visible = isSelected;
      if (isSelected) {
        slot.selectRing.quaternion.copy(camera.quaternion);
      }

      slot.hitMesh.userData.entityType = 'track';
      slot.hitMesh.userData.entityId = trk.trackId;
      this.pickTargets.push(slot.hitMesh);

      // Update Amber EKF belief trail buffer in-place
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
        slot.predictedMarker.visible = true;
      } else {
        slot.predictedMarker.visible = false;
      }

      // Live dashed amber/magenta IR tracking sightlines ONLY during unobstructed stereo lock (>= 2 observers)
      if (trk.observerIds.length >= 2) {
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
    this.sightlineMat.dispose();
    this.markerGeo.dispose();
    this.markerEdgesGeo.dispose();
    this.markerEdgeMat.dispose();
    this.sphereGeo.dispose();
    this.hitGeo.dispose();
    this.selectRingGeo.dispose();
    this.predRingGeo.dispose();
    this.photonTex.dispose();
    this.pulseStreakMat.dispose();
    this.pulseHeadMat.dispose();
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
      p.streakMesh.geometry.dispose();
    }
  }
}
