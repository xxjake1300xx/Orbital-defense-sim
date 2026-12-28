import * as THREE from 'three';
import { llaToEcef } from '../sim/coords.ts';
import type { GroundImpactEvent, MissileGroundTruth } from '../sim/interfaces.ts';
import { clamp } from '../sim/math.ts';
import { samplePredictedBallisticArcEci } from '../sim/missile.ts';
import { eciToThree, eciXYZToThree } from './coords.ts';

const MAX_RENDERED_MISSILES = 48;
const MAX_TRAIL_VERTS = 644;
const MAX_IMPACT_PINGS = 16;
const PRED_ARC_DASHES = 44;
const PRED_SAMPLE_POINTS = PRED_ARC_DASHES * 2 + 1; // 89 samples -> 44 alternating dash segments

interface MissileVisualSlot {
  group: THREE.Group;
  warheadMesh: THREE.Mesh;
  boostPlumeGroup: THREE.Group;
  plumeOuterMesh: THREE.Mesh;
  plumeInnerMesh: THREE.Mesh;
  plumeGlowSprite: THREE.Sprite;
  selectRing: THREE.Mesh;
  hitMesh: THREE.Mesh;
  trailMesh: THREE.Mesh;
  trailPosBuffer: Float32Array;
  trailProgBuffer: Float32Array;
  trailMat: THREE.ShaderMaterial;
  predArcLine: THREE.LineSegments;
  predArcBuffer: Float32Array;
  predictedCrosshair: THREE.Group;
  crosshairOuterRing: THREE.Mesh;
}

interface ImpactPingSlot {
  ring: THREE.Mesh;
  core: THREE.Mesh;
}

function createPlumeGlowTexture(): THREE.CanvasTexture {
  const size = 64;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const half = size * 0.5;
    const grad = ctx.createRadialGradient(half, half, 0, half, half, half);
    grad.addColorStop(0.0, 'rgba(255, 247, 237, 1.0)');
    grad.addColorStop(0.22, 'rgba(255, 168, 56, 0.92)');
    grad.addColorStop(0.48, 'rgba(255, 87, 34, 0.52)');
    grad.addColorStop(0.76, 'rgba(239, 68, 68, 0.16)');
    grad.addColorStop(1.0, 'rgba(239, 68, 68, 0.0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function createTrailRibbonMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uColorTail: { value: new THREE.Color(0xdc2626) },
      uColorMid: { value: new THREE.Color(0xff4526) },
      uColorHead: { value: new THREE.Color(0xff8c38) },
      uOpacity: { value: 0.95 },
    },
    vertexShader: /* glsl */ `
      attribute float aProgress;
      attribute float aSide;
      varying float vProgress;
      varying float vSide;
      void main() {
        vProgress = aProgress;
        vSide = aSide;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uColorTail;
      uniform vec3 uColorMid;
      uniform vec3 uColorHead;
      uniform float uOpacity;
      varying float vProgress;
      varying float vSide;
      void main() {
        float d = abs(vSide - 0.5) * 2.0;
        float core = exp(-d * d * 8.5);
        float glow = exp(-d * d * 2.0) * 0.55;
        float alpha = (core + glow) * smoothstep(0.0, 0.14, vProgress) * uOpacity;
        if (alpha < 0.01) discard;
        vec3 baseCol = mix(uColorTail, uColorMid, smoothstep(0.0, 0.55, vProgress));
        vec3 col = mix(baseCol, uColorHead, smoothstep(0.55, 1.0, vProgress));
        col = mix(col, vec3(1.0, 0.94, 0.85), core * 0.35 * smoothstep(0.7, 1.0, vProgress));
        gl_FragColor = vec4(col, clamp(alpha, 0.0, 1.0));
      }
    `,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
  });
}

/**
 * Zero-allocation renderer for ballistic missiles, decoys, fiery orange-red boost plumes,
 * bold camera-facing red/orange glowing trail ribbons, faint dotted red predicted ballistic
 * arcs, crisp pulsing target crosshairs, and surface impact pings.
 */
export class MissileRenderer {
  /** ECI-space group for missiles, plumes, glowing trails, and predicted arcs. */
  public readonly eciGroup = new THREE.Group();
  /** ECEF-space group attached to the rotating Earth for target crosshairs & impact pings. */
  public readonly ecefSurfaceGroup = new THREE.Group();
  public readonly pickTargets: THREE.Object3D[] = [];

  private readonly slots: MissileVisualSlot[] = [];
  private readonly pingSlots: ImpactPingSlot[] = [];

  private readonly warheadGeo: THREE.ConeGeometry;
  private readonly decoyGeo: THREE.OctahedronGeometry;
  private readonly plumeOuterGeo: THREE.ConeGeometry;
  private readonly plumeInnerGeo: THREE.ConeGeometry;
  private readonly plumeGlowTex: THREE.CanvasTexture;
  private readonly hitGeo: THREE.SphereGeometry;
  private readonly selectRingGeo: THREE.RingGeometry;
  private readonly crosshairInnerGeo: THREE.RingGeometry;
  private readonly crosshairOuterGeo: THREE.RingGeometry;
  private readonly crosshairTicksGeo: THREE.BufferGeometry;
  private readonly crosshairPipGeo: THREE.CircleGeometry;
  private readonly pingRingGeo: THREE.RingGeometry;
  private readonly pingCoreGeo: THREE.CircleGeometry;
  private readonly sharedRibbonIndices: THREE.Uint32BufferAttribute | THREE.Uint16BufferAttribute;
  private readonly sharedRibbonSides: THREE.BufferAttribute;

  private readonly plumeOuterMat: THREE.MeshBasicMaterial;
  private readonly plumeInnerMat: THREE.MeshBasicMaterial;
  private readonly plumeGlowMat: THREE.SpriteMaterial;
  private readonly hitMat: THREE.MeshBasicMaterial;
  private readonly selectRingMat: THREE.MeshBasicMaterial;
  private readonly predArcMat: THREE.LineBasicMaterial;
  private readonly crosshairInnerMat: THREE.MeshBasicMaterial;
  private readonly crosshairTicksMat: THREE.LineBasicMaterial;
  private readonly crosshairPipMat: THREE.MeshBasicMaterial;

  // Scratch vectors & pre-allocated ribbon/arc buffers (zero per-frame allocations)
  private readonly trailPoints3D = new Float32Array(MAX_TRAIL_VERTS * 3);
  private readonly predArcScratchEci = new Float64Array(PRED_SAMPLE_POINTS * 3);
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

    this.warheadGeo = new THREE.ConeGeometry(0.072, 0.24, 8);
    this.decoyGeo = new THREE.OctahedronGeometry(0.048, 0);

    // Multi-layered fiery boost plume cones oriented aft along -Y
    this.plumeOuterGeo = new THREE.ConeGeometry(0.105, 0.56, 10);
    this.plumeOuterGeo.rotateX(Math.PI);
    this.plumeOuterGeo.translate(0, -0.34, 0);

    this.plumeInnerGeo = new THREE.ConeGeometry(0.055, 0.34, 8);
    this.plumeInnerGeo.rotateX(Math.PI);
    this.plumeInnerGeo.translate(0, -0.24, 0);

    this.plumeGlowTex = createPlumeGlowTexture();
    this.hitGeo = new THREE.SphereGeometry(0.32, 10, 8);
    this.selectRingGeo = new THREE.RingGeometry(0.22, 0.275, 24);

    // Pulsing target crosshair shared geometries
    this.crosshairInnerGeo = new THREE.RingGeometry(0.075, 0.102, 32);
    this.crosshairOuterGeo = new THREE.RingGeometry(0.145, 0.172, 32);
    this.crosshairPipGeo = new THREE.CircleGeometry(0.028, 12);
    const tickVerts = new Float32Array([
      // North tick
      0, 0.05, 0, 0, 0.24, 0,
      // South tick
      0, -0.05, 0, 0, -0.24, 0,
      // East tick
      0.05, 0, 0, 0.24, 0, 0,
      // West tick
      -0.05, 0, 0, -0.24, 0, 0,
    ]);
    this.crosshairTicksGeo = new THREE.BufferGeometry();
    this.crosshairTicksGeo.setAttribute('position', new THREE.BufferAttribute(tickVerts, 3));

    this.pingRingGeo = new THREE.RingGeometry(0.12, 0.17, 32);
    this.pingCoreGeo = new THREE.CircleGeometry(0.055, 16);

    // Pre-allocated shared static index & side buffers for all missile trail ribbons
    const ribbonIndexCount = (MAX_TRAIL_VERTS - 1) * 6;
    const indices = new Uint16Array(ribbonIndexCount);
    for (let i = 0; i < MAX_TRAIL_VERTS - 1; i++) {
      const base = i * 2;
      const o = i * 6;
      indices[o] = base;
      indices[o + 1] = base + 1;
      indices[o + 2] = base + 2;
      indices[o + 3] = base + 1;
      indices[o + 4] = base + 3;
      indices[o + 5] = base + 2;
    }
    this.sharedRibbonIndices = new THREE.Uint16BufferAttribute(indices, 1);

    const sides = new Float32Array(MAX_TRAIL_VERTS * 2);
    for (let i = 0; i < MAX_TRAIL_VERTS; i++) {
      sides[i * 2] = 0;
      sides[i * 2 + 1] = 1;
    }
    this.sharedRibbonSides = new THREE.BufferAttribute(sides, 1);

    this.plumeOuterMat = new THREE.MeshBasicMaterial({
      color: 0xff5722,
      transparent: true,
      opacity: 0.85,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.plumeInnerMat = new THREE.MeshBasicMaterial({
      color: 0xfef08a,
      transparent: true,
      opacity: 0.96,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.plumeGlowMat = new THREE.SpriteMaterial({
      map: this.plumeGlowTex,
      color: 0xff7a1a,
      transparent: true,
      opacity: 0.95,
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
    this.predArcMat = new THREE.LineBasicMaterial({
      color: 0xff4d5a,
      transparent: true,
      opacity: 0.5,
      depthWrite: false,
    });
    this.crosshairInnerMat = new THREE.MeshBasicMaterial({
      color: 0xff4d5a,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.94,
      depthWrite: false,
    });
    this.crosshairTicksMat = new THREE.LineBasicMaterial({
      color: 0xff6b78,
      transparent: true,
      opacity: 0.92,
      depthWrite: false,
    });
    this.crosshairPipMat = new THREE.MeshBasicMaterial({
      color: 0xfecdd3,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.95,
      depthWrite: false,
    });

    // Pre-allocate missile visual pool
    for (let i = 0; i < MAX_RENDERED_MISSILES; i++) {
      const group = new THREE.Group();
      group.visible = false;

      const warheadMat = new THREE.MeshBasicMaterial({ color: 0xff3b30 });
      const warheadMesh = new THREE.Mesh(this.warheadGeo, warheadMat);
      warheadMesh.raycast = () => {};
      group.add(warheadMesh);

      const boostPlumeGroup = new THREE.Group();
      boostPlumeGroup.visible = false;

      const plumeOuterMesh = new THREE.Mesh(this.plumeOuterGeo, this.plumeOuterMat);
      plumeOuterMesh.raycast = () => {};
      boostPlumeGroup.add(plumeOuterMesh);

      const plumeInnerMesh = new THREE.Mesh(this.plumeInnerGeo, this.plumeInnerMat);
      plumeInnerMesh.raycast = () => {};
      boostPlumeGroup.add(plumeInnerMesh);

      const plumeGlowSprite = new THREE.Sprite(this.plumeGlowMat);
      plumeGlowSprite.position.set(0, -0.14, 0);
      plumeGlowSprite.scale.setScalar(0.88);
      plumeGlowSprite.raycast = () => {};
      boostPlumeGroup.add(plumeGlowSprite);

      group.add(boostPlumeGroup);

      const selectRing = new THREE.Mesh(this.selectRingGeo, this.selectRingMat);
      selectRing.visible = false;
      selectRing.renderOrder = 12;
      selectRing.raycast = () => {};
      group.add(selectRing);

      const hitMesh = new THREE.Mesh(this.hitGeo, this.hitMat);
      hitMesh.userData = { entityType: 'missile', entityId: '' };
      group.add(hitMesh);

      // Camera-facing glowing trail ribbon
      const trailPosBuffer = new Float32Array(MAX_TRAIL_VERTS * 2 * 3);
      const trailProgBuffer = new Float32Array(MAX_TRAIL_VERTS * 2);
      const trailGeo = new THREE.BufferGeometry();
      const posAttr = new THREE.BufferAttribute(trailPosBuffer, 3);
      posAttr.setUsage(THREE.DynamicDrawUsage);
      const progAttr = new THREE.BufferAttribute(trailProgBuffer, 1);
      progAttr.setUsage(THREE.DynamicDrawUsage);
      trailGeo.setAttribute('position', posAttr);
      trailGeo.setAttribute('aProgress', progAttr);
      trailGeo.setAttribute('aSide', this.sharedRibbonSides);
      trailGeo.setIndex(this.sharedRibbonIndices);
      trailGeo.setDrawRange(0, 0);

      const trailMat = createTrailRibbonMaterial();
      const trailMesh = new THREE.Mesh(trailGeo, trailMat);
      trailMesh.frustumCulled = false;
      trailMesh.visible = false;
      trailMesh.raycast = () => {};

      // Faint dotted red predicted ballistic arc forward to impact crosshair
      const predArcBuffer = new Float32Array(PRED_ARC_DASHES * 2 * 3);
      const predArcGeo = new THREE.BufferGeometry();
      const predArcAttr = new THREE.BufferAttribute(predArcBuffer, 3);
      predArcAttr.setUsage(THREE.DynamicDrawUsage);
      predArcGeo.setAttribute('position', predArcAttr);
      predArcGeo.setDrawRange(0, 0);
      const predArcLine = new THREE.LineSegments(predArcGeo, this.predArcMat);
      predArcLine.frustumCulled = false;
      predArcLine.visible = false;
      predArcLine.raycast = () => {};

      // Crisp pulsing target crosshair on Earth surface
      const predictedCrosshair = new THREE.Group();
      predictedCrosshair.visible = false;

      const innerRing = new THREE.Mesh(this.crosshairInnerGeo, this.crosshairInnerMat);
      innerRing.raycast = () => {};
      predictedCrosshair.add(innerRing);

      const outerMat = new THREE.MeshBasicMaterial({
        color: 0xf43f5e,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.72,
        depthWrite: false,
      });
      const crosshairOuterRing = new THREE.Mesh(this.crosshairOuterGeo, outerMat);
      crosshairOuterRing.raycast = () => {};
      predictedCrosshair.add(crosshairOuterRing);

      const ticks = new THREE.LineSegments(this.crosshairTicksGeo, this.crosshairTicksMat);
      ticks.raycast = () => {};
      predictedCrosshair.add(ticks);

      const pip = new THREE.Mesh(this.crosshairPipGeo, this.crosshairPipMat);
      pip.raycast = () => {};
      predictedCrosshair.add(pip);

      this.eciGroup.add(group, trailMesh, predArcLine);
      this.ecefSurfaceGroup.add(predictedCrosshair);

      this.slots.push({
        group,
        warheadMesh,
        boostPlumeGroup,
        plumeOuterMesh,
        plumeInnerMesh,
        plumeGlowSprite,
        selectRing,
        hitMesh,
        trailMesh,
        trailPosBuffer,
        trailProgBuffer,
        trailMat,
        predArcLine,
        predArcBuffer,
        predictedCrosshair,
        crosshairOuterRing,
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
    if (!visible) {
      for (let i = 0; i < this.slots.length; i++) {
        this.slots[i].predictedCrosshair.visible = false;
        this.slots[i].predArcLine.visible = false;
      }
    }
  }

  /** Zero-allocation frame sync for missiles, glowing ribbons, predicted arcs, crosshairs, and pings. */
  public update(
    missiles: readonly MissileGroundTruth[],
    impactEvents: readonly GroundImpactEvent[],
    simTimeS: number,
    selectedEntityId: string | null,
    camera: THREE.Camera,
    nowRealMs: number = performance.now(),
  ): void {
    this.pickTargets.length = 0;

    const camX = camera.position.x;
    const camY = camera.position.y;
    const camZ = camera.position.z;

    let slotIdx = 0;
    const plumeFlicker = 0.92 + 0.16 * Math.sin(nowRealMs * 0.032);
    const plumeFlare = 0.95 + 0.12 * Math.cos(nowRealMs * 0.047);
    const crosshairPulse = 0.5 + 0.5 * Math.sin(nowRealMs * 0.0065);

    for (let i = 0; i < missiles.length && slotIdx < MAX_RENDERED_MISSILES; i++) {
      const m = missiles[i];
      if (m.phase === 'IMPACTED') continue;

      const slot = this.slots[slotIdx++];
      slot.group.visible = this.showGroundTruth;
      slot.trailMesh.visible = this.showGroundTruth;

      if (!this.showGroundTruth) {
        slot.predictedCrosshair.visible = false;
        slot.predArcLine.visible = false;
        continue;
      }

      eciToThree(m.position, this.tmpPos);
      slot.group.position.copy(this.tmpPos);

      const camDist = camera.position.distanceTo(this.tmpPos);
      const markerScale = clamp(camDist * 0.036, 0.75, 2.1);
      slot.group.scale.setScalar(markerScale);

      // Orient missile nose along velocity vector
      eciToThree(m.velocity, this.tmpVel);
      if (this.tmpVel.lengthSq() > 1e-12) {
        this.tmpVel.normalize();
        this.tmpQuat.setFromUnitVectors(this.tmpUp, this.tmpVel);
        slot.group.quaternion.copy(this.tmpQuat);
      }

      const warheadMat = slot.warheadMesh.material as THREE.MeshBasicMaterial;
      const isSelected = m.id === selectedEntityId;
      const trailUniforms = slot.trailMat.uniforms;

      if (m.isDecoy) {
        if (slot.warheadMesh.geometry !== this.decoyGeo) {
          slot.warheadMesh.geometry = this.decoyGeo;
        }
        warheadMat.color.setHex(isSelected ? 0xfacc15 : 0x94a3b8);
        trailUniforms.uColorTail.value.setHex(0x475569);
        trailUniforms.uColorMid.value.setHex(0x64748b);
        trailUniforms.uColorHead.value.setHex(0x94a3b8);
        trailUniforms.uOpacity.value = 0.5;
        slot.boostPlumeGroup.visible = false;
      } else {
        if (slot.warheadMesh.geometry !== this.warheadGeo) {
          slot.warheadMesh.geometry = this.warheadGeo;
        }
        if (isSelected) {
          warheadMat.color.setHex(0xfacc15);
        } else if (m.phase === 'BOOST' || m.phase === 'MANEUVER') {
          warheadMat.color.setHex(0xff7a1a);
        } else {
          warheadMat.color.setHex(0xff3b30);
        }

        trailUniforms.uColorTail.value.setHex(0xdc2626);
        trailUniforms.uColorMid.value.setHex(m.phase === 'MANEUVER' ? 0xf97316 : 0xff4526);
        trailUniforms.uColorHead.value.setHex(m.phase === 'BOOST' ? 0xffaa44 : 0xff8c38);
        trailUniforms.uOpacity.value = 0.95;

        // Multi-layered fiery orange-red boost plume
        const burning = m.phase === 'BOOST' || m.phase === 'MANEUVER';
        slot.boostPlumeGroup.visible = burning;
        if (burning) {
          const boostScale = m.phase === 'BOOST' ? 1.0 : 0.65;
          slot.plumeOuterMesh.scale.set(
            plumeFlare * boostScale,
            plumeFlicker * boostScale * 1.15,
            plumeFlare * boostScale,
          );
          slot.plumeInnerMesh.scale.set(
            boostScale,
            (0.95 + 0.2 * plumeFlicker) * boostScale,
            boostScale,
          );
          slot.plumeGlowSprite.scale.setScalar((0.84 + 0.22 * plumeFlicker) * boostScale);
        }
      }

      slot.selectRing.visible = isSelected;
      if (isSelected) {
        slot.selectRing.quaternion.copy(slot.group.quaternion).invert().multiply(camera.quaternion);
      }

      slot.hitMesh.userData.entityId = m.id;
      this.pickTargets.push(slot.hitMesh);

      // Build camera-facing glowing trail ribbon vertices in-place (zero allocations)
      const trail = m.trailEci;
      const maxHistoric = Math.min(trail.length, MAX_TRAIL_VERTS - 1);
      const count = maxHistoric + 1;
      const pts = this.trailPoints3D;

      for (let k = 0; k < maxHistoric; k++) {
        eciToThree(trail[k], this.tmpPos);
        const o = k * 3;
        pts[o] = this.tmpPos.x;
        pts[o + 1] = this.tmpPos.y;
        pts[o + 2] = this.tmpPos.z;
      }
      eciToThree(m.position, this.tmpPos);
      pts[maxHistoric * 3] = this.tmpPos.x;
      pts[maxHistoric * 3 + 1] = this.tmpPos.y;
      pts[maxHistoric * 3 + 2] = this.tmpPos.z;

      if (count >= 2) {
        const ribbonPos = slot.trailPosBuffer;
        const ribbonProg = slot.trailProgBuffer;
        const baseHalfW = clamp(camDist * 0.0026, 0.025, 0.105) * (m.isDecoy ? 0.45 : 1.0);
        const invCount = 1 / (count - 1);

        for (let k = 0; k < count; k++) {
          const pOff = k * 3;
          const px = pts[pOff];
          const py = pts[pOff + 1];
          const pz = pts[pOff + 2];

          const prevOff = (k > 0 ? k - 1 : 0) * 3;
          const nextOff = (k < count - 1 ? k + 1 : count - 1) * 3;
          let tx = pts[nextOff] - pts[prevOff];
          let ty = pts[nextOff + 1] - pts[prevOff + 1];
          let tz = pts[nextOff + 2] - pts[prevOff + 2];
          const tLen = Math.sqrt(tx * tx + ty * ty + tz * tz);
          if (tLen > 1e-8) {
            tx /= tLen;
            ty /= tLen;
            tz /= tLen;
          } else {
            tx = 0;
            ty = 1;
            tz = 0;
          }

          // Camera-facing side vector = normalize(tangent x viewDir)
          const vx = camX - px;
          const vy = camY - py;
          const vz = camZ - pz;
          let sx = ty * vz - tz * vy;
          let sy = tz * vx - tx * vz;
          let sz = tx * vy - ty * vx;
          const sLen = Math.sqrt(sx * sx + sy * sy + sz * sz);
          if (sLen > 1e-8) {
            const invS = 1 / sLen;
            sx *= invS;
            sy *= invS;
            sz *= invS;
          } else {
            sx = 1;
            sy = 0;
            sz = 0;
          }

          const prog = k * invCount;
          const halfW = baseHalfW * (0.52 + 0.48 * prog);

          const vBase = k * 2;
          const rOff = vBase * 3;
          ribbonPos[rOff] = px - sx * halfW;
          ribbonPos[rOff + 1] = py - sy * halfW;
          ribbonPos[rOff + 2] = pz - sz * halfW;
          ribbonPos[rOff + 3] = px + sx * halfW;
          ribbonPos[rOff + 4] = py + sy * halfW;
          ribbonPos[rOff + 5] = pz + sz * halfW;

          ribbonProg[vBase] = prog;
          ribbonProg[vBase + 1] = prog;
        }

        const geo = slot.trailMesh.geometry;
        geo.setDrawRange(0, (count - 1) * 6);
        (geo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
        (geo.attributes.aProgress as THREE.BufferAttribute).needsUpdate = true;
        slot.trailMesh.visible = true;
      } else {
        slot.trailMesh.geometry.setDrawRange(0, 0);
        slot.trailMesh.visible = false;
      }

      // Faint dotted red predicted ballistic arc extending forward to impact crosshair
      if (!m.isDecoy && m.predictedImpact) {
        const written = samplePredictedBallisticArcEci(
          m.position,
          m.velocity,
          this.predArcScratchEci,
          PRED_SAMPLE_POINTS,
        );
        if (written >= 2) {
          const buf = slot.predArcBuffer;
          let vertIdx = 0;
          for (let d = 0; d < PRED_ARC_DASHES; d++) {
            const s0 = d * 2;
            const s1 = s0 + 1;
            if (s1 >= written) break;
            const i0 = s0 * 3;
            const i1 = s1 * 3;
            eciXYZToThree(
              this.predArcScratchEci[i0],
              this.predArcScratchEci[i0 + 1],
              this.predArcScratchEci[i0 + 2],
              this.tmpPos,
            );
            buf[vertIdx++] = this.tmpPos.x;
            buf[vertIdx++] = this.tmpPos.y;
            buf[vertIdx++] = this.tmpPos.z;
            eciXYZToThree(
              this.predArcScratchEci[i1],
              this.predArcScratchEci[i1 + 1],
              this.predArcScratchEci[i1 + 2],
              this.tmpPos,
            );
            buf[vertIdx++] = this.tmpPos.x;
            buf[vertIdx++] = this.tmpPos.y;
            buf[vertIdx++] = this.tmpPos.z;
          }
          slot.predArcLine.geometry.setDrawRange(0, vertIdx / 3);
          (slot.predArcLine.geometry.attributes.position as THREE.BufferAttribute).needsUpdate =
            true;
          slot.predArcLine.visible = vertIdx > 0;
        } else {
          slot.predArcLine.visible = false;
        }

        // Crisp pulsing target crosshair at predicted impact point on rotating Earth surface
        llaToEcef(
          { latDeg: m.predictedImpact.latDeg, lonDeg: m.predictedImpact.lonDeg, altM: 34_000 },
          this.tmpEcef,
        );
        eciToThree(this.tmpEcef, this.tmpPos);
        slot.predictedCrosshair.position.copy(this.tmpPos);
        this.tmpNorm.copy(this.tmpPos).normalize();
        this.tmpQuat.setFromUnitVectors(this.tmpZAxis, this.tmpNorm);
        slot.predictedCrosshair.quaternion.copy(this.tmpQuat);

        const chCamDist = camera.position.distanceTo(this.tmpPos);
        slot.predictedCrosshair.scale.setScalar(clamp(chCamDist * 0.042, 0.75, 1.85));

        const outerScale = 0.92 + crosshairPulse * 0.55;
        slot.crosshairOuterRing.scale.setScalar(outerScale);
        (slot.crosshairOuterRing.material as THREE.MeshBasicMaterial).opacity =
          0.9 - crosshairPulse * 0.6;
        slot.predictedCrosshair.visible = true;
      } else {
        slot.predArcLine.visible = false;
        slot.predictedCrosshair.visible = false;
      }
    }

    // Hide unused slots
    for (let i = slotIdx; i < MAX_RENDERED_MISSILES; i++) {
      this.slots[i].group.visible = false;
      this.slots[i].trailMesh.visible = false;
      this.slots[i].predArcLine.visible = false;
      this.slots[i].predictedCrosshair.visible = false;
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
      pSlot.ring.scale.setScalar(1 + cycle * 3.2);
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
    this.plumeOuterGeo.dispose();
    this.plumeInnerGeo.dispose();
    this.plumeGlowTex.dispose();
    this.hitGeo.dispose();
    this.selectRingGeo.dispose();
    this.crosshairInnerGeo.dispose();
    this.crosshairOuterGeo.dispose();
    this.crosshairTicksGeo.dispose();
    this.crosshairPipGeo.dispose();
    this.pingRingGeo.dispose();
    this.pingCoreGeo.dispose();
    this.plumeOuterMat.dispose();
    this.plumeInnerMat.dispose();
    this.plumeGlowMat.dispose();
    this.hitMat.dispose();
    this.selectRingMat.dispose();
    this.predArcMat.dispose();
    this.crosshairInnerMat.dispose();
    this.crosshairTicksMat.dispose();
    this.crosshairPipMat.dispose();

    for (const s of this.slots) {
      (s.warheadMesh.material as THREE.Material).dispose();
      s.trailMesh.geometry.dispose();
      s.trailMat.dispose();
      s.predArcLine.geometry.dispose();
      (s.crosshairOuterRing.material as THREE.Material).dispose();
    }
    for (const p of this.pingSlots) {
      (p.ring.material as THREE.Material).dispose();
      (p.core.material as THREE.Material).dispose();
    }
  }
}
