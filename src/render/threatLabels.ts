import * as THREE from 'three';
import { EARTH_RADIUS_M } from '../sim/constants.ts';
import type { MissileGroundTruth, TrackBelief } from '../sim/interfaces.ts';
import { clamp } from '../sim/math.ts';
import { ECI_TO_SCENE_SCALE, eciToThree, eciXYZToThree } from './coords.ts';

const MAX_THREAT_LABELS = 48;
const EARTH_OCC_SCENE_R = EARTH_RADIUS_M * ECI_TO_SCENE_SCALE * 0.992;

function getTrackTintIndex(trackId: string): number {
  const parsed = parseInt(trackId.slice(4), 10);
  if (!Number.isFinite(parsed)) return 0;
  return (((parsed - 1) % 4) + 4) % 4;
}

/**
 * Zero-allocation pooled 3D-projected HTML callout label renderer for active threats.
 * - Shows `TRK-XX` when tracked (or `MSL-XX` if untracked and Ground Truth is visible).
 * - Follows ground-truth missile position when Ground Truth is ON, and strictly the EKF
 *   estimated position when Ground Truth is OFF.
 * - Hides labels occluded behind the Earth globe using exact ray-sphere checks.
 */
export class ThreatLabelRenderer {
  private readonly labelElements: HTMLDivElement[] = [];
  private readonly labelTexts: string[] = [];
  private readonly labelClasses: string[] = [];
  private readonly trackByCorr = new Map<string, TrackBelief>();
  private readonly seenCorr = new Set<string>();
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpProj = new THREE.Vector3();

  private visible = true;

  constructor(labelContainer: HTMLElement) {
    for (let i = 0; i < MAX_THREAT_LABELS; i++) {
      const el = document.createElement('div');
      el.className = 'threat-callout-label';
      el.style.display = 'none';
      labelContainer.appendChild(el);
      this.labelElements.push(el);
      this.labelTexts.push('');
      this.labelClasses.push('threat-callout-label');
    }
  }

  public setVisible(visible: boolean): void {
    this.visible = visible;
    if (!visible) {
      for (let i = 0; i < this.labelElements.length; i++) {
        this.labelElements[i].style.display = 'none';
      }
    }
  }

  private isOccludedByEarth(camPos: THREE.Vector3, targetPos: THREE.Vector3): boolean {
    const dx = targetPos.x - camPos.x;
    const dy = targetPos.y - camPos.y;
    const dz = targetPos.z - camPos.z;
    const segLenSq = dx * dx + dy * dy + dz * dz;
    if (segLenSq < 1e-9) return false;
    const t = clamp(-(camPos.x * dx + camPos.y * dy + camPos.z * dz) / segLenSq, 0, 1);
    const cx = camPos.x + dx * t;
    const cy = camPos.y + dy * t;
    const cz = camPos.z + dz * t;
    return cx * cx + cy * cy + cz * cz < EARTH_OCC_SCENE_R * EARTH_OCC_SCENE_R;
  }

  private placeLabel(
    slotIdx: number,
    text: string,
    cls: string,
    worldPos: THREE.Vector3,
    camera: THREE.Camera,
    halfW: number,
    halfH: number,
  ): void {
    const el = this.labelElements[slotIdx];
    if (this.isOccludedByEarth(camera.position, worldPos)) {
      el.style.display = 'none';
      return;
    }
    this.tmpProj.copy(worldPos).project(camera);
    if (
      this.tmpProj.z < -1 ||
      this.tmpProj.z > 1 ||
      this.tmpProj.x < -1.08 ||
      this.tmpProj.x > 1.08 ||
      this.tmpProj.y < -1.08 ||
      this.tmpProj.y > 1.08
    ) {
      el.style.display = 'none';
      return;
    }

    const sx = (this.tmpProj.x * halfW + halfW) | 0;
    const sy = (-this.tmpProj.y * halfH + halfH) | 0;

    if (this.labelTexts[slotIdx] !== text) {
      this.labelTexts[slotIdx] = text;
      el.textContent = text;
    }
    if (this.labelClasses[slotIdx] !== cls) {
      this.labelClasses[slotIdx] = cls;
      el.className = cls;
    }
    el.style.display = 'block';
    el.style.transform = `translate3d(${sx + 12}px, ${sy - 14}px, 0)`;
  }

  public update(
    missiles: readonly MissileGroundTruth[],
    tracks: readonly TrackBelief[],
    showGroundTruth: boolean,
    selectedEntityId: string | null,
    camera: THREE.Camera,
    viewportWidth: number,
    viewportHeight: number,
  ): void {
    if (!this.visible || viewportWidth <= 0 || viewportHeight <= 0) {
      for (let i = 0; i < this.labelElements.length; i++) {
        this.labelElements[i].style.display = 'none';
      }
      return;
    }

    const halfW = viewportWidth * 0.5;
    const halfH = viewportHeight * 0.5;

    this.trackByCorr.clear();
    this.seenCorr.clear();
    for (let i = 0; i < tracks.length; i++) {
      const trk = tracks[i];
      if (trk.status !== 'LOST') {
        this.trackByCorr.set(trk.correlationId, trk);
      }
    }

    let slotIdx = 0;

    if (showGroundTruth) {
      // 1. Active ground-truth missiles (labeled TRK-XX when tracked, MSL-XX if untracked)
      for (let i = 0; i < missiles.length && slotIdx < MAX_THREAT_LABELS; i++) {
        const m = missiles[i];
        if (m.phase === 'IMPACTED') continue;

        const trk = this.trackByCorr.get(m.id);
        // Skip untracked lightweight decoys to prevent visual clutter
        if (m.isDecoy && !trk) continue;

        if (trk) this.seenCorr.add(m.id);
        eciToThree(m.position, this.tmpPos);

        const isSelected =
          m.id === selectedEntityId || (trk !== undefined && trk.trackId === selectedEntityId);
        const text = trk ? trk.trackId : m.id;
        const cls = isSelected
          ? 'threat-callout-label selected'
          : trk
            ? `threat-callout-label trk-tint-${getTrackTintIndex(trk.trackId)}`
            : 'threat-callout-label untracked';

        this.placeLabel(slotIdx++, text, cls, this.tmpPos, camera, halfW, halfH);
      }

      // 2. Remaining coasting tracks whose missile already impacted
      for (let i = 0; i < tracks.length && slotIdx < MAX_THREAT_LABELS; i++) {
        const trk = tracks[i];
        if (trk.status === 'LOST' || this.seenCorr.has(trk.correlationId)) continue;

        eciXYZToThree(trk.state[0], trk.state[1], trk.state[2], this.tmpPos);
        const isSelected =
          trk.trackId === selectedEntityId || trk.correlationId === selectedEntityId;
        const cls = isSelected
          ? 'threat-callout-label selected'
          : `threat-callout-label trk-tint-${getTrackTintIndex(trk.trackId)}`;

        this.placeLabel(slotIdx++, trk.trackId, cls, this.tmpPos, camera, halfW, halfH);
      }
    } else {
      // Ground Truth OFF: display ONLY sensor-belief EKF tracks at estimated positions
      for (let i = 0; i < tracks.length && slotIdx < MAX_THREAT_LABELS; i++) {
        const trk = tracks[i];
        if (trk.status === 'LOST') continue;

        eciXYZToThree(trk.state[0], trk.state[1], trk.state[2], this.tmpPos);
        const isSelected =
          trk.trackId === selectedEntityId || trk.correlationId === selectedEntityId;
        const cls = isSelected
          ? 'threat-callout-label selected'
          : `threat-callout-label trk-tint-${getTrackTintIndex(trk.trackId)}`;

        this.placeLabel(slotIdx++, trk.trackId, cls, this.tmpPos, camera, halfW, halfH);
      }
    }

    for (let i = slotIdx; i < MAX_THREAT_LABELS; i++) {
      this.labelElements[i].style.display = 'none';
    }
  }

  public dispose(): void {
    for (let i = 0; i < this.labelElements.length; i++) {
      this.labelElements[i].remove();
    }
  }
}
