import {
  DEFAULT_TIME_DILATION,
  MAX_ALTITUDE_KM,
  MAX_SATELLITE_COUNT,
  MAX_TIME_DILATION,
  MIN_ALTITUDE_KM,
  MIN_SATELLITE_COUNT,
  MIN_TIME_DILATION,
} from '../sim/constants.ts';
import { circularOrbitalPeriodS, circularOrbitalSpeedMps } from '../sim/constellation.ts';
import { eciToLla } from '../sim/coords.ts';
import type { SimulationEngine } from '../sim/engine.ts';
import type { CommsLogEntry, MissileGroundTruth, SatelliteState, TrackBelief } from '../sim/interfaces.ts';
import { lengthVec3 } from '../sim/math.ts';
import type { RenderVisibilityOptions } from '../render/scene.ts';

export type SelectedEntityRef = {
  type: 'satellite' | 'missile' | 'track';
  id: string;
} | null;

export interface HudCallbacks {
  onTogglePlay: () => void;
  onTimeScaleChange: (scale: number) => void;
  onConstellationChange: (satCount: number, altitudeKm: number) => void;
  onVisibilityChange: (visibility: RenderVisibilityOptions) => void;
  onLaunchRandom: () => void;
  onToggleClickLaunch: (enabled: boolean) => void;
  onToggleAutoLaunch: (enabled: boolean) => void;
  onToggleManeuver: (enabled: boolean) => void;
  onToggleDecoys: (enabled: boolean) => void;
  onSelectEntity: (selection: SelectedEntityRef) => void;
}

function formatSimClock(simTimeS: number): string {
  const totalSec = Math.floor(simTimeS);
  const hrs = Math.floor(totalSec / 3600);
  const mins = Math.floor((totalSec % 3600) / 60);
  const secs = totalSec % 60;
  return `T+${hrs.toString().padStart(2, '0')}:${mins.toString().padStart(2, '0')}:${secs
    .toString()
    .padStart(2, '0')}`;
}

function formatLatLon(latDeg: number, lonDeg: number): string {
  const latDir = latDeg >= 0 ? 'N' : 'S';
  const lonDir = lonDeg >= 0 ? 'E' : 'W';
  return `${Math.abs(latDeg).toFixed(2)}°${latDir}, ${Math.abs(lonDeg).toFixed(2)}°${lonDir}`;
}

function formatMeters(m: number): string {
  if (!Number.isFinite(m)) return '—';
  if (m >= 10_000) return `${(m / 1000).toFixed(2)} km`;
  return `${Math.round(m)} m`;
}

function escapeHtml(text: string): string {
  return text
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

/**
 * Glass Box Tactical HUD:
 * - Top bar: clock, active threats, tracked threats, OISL links, FPS, playback & launch controls
 * - Left collapsible drawer: Walker Delta constellation parameters, visual layers, threat modifiers
 * - Right collapsible drawer: Clickable Telemetry Inspector + timestamped Live Comms & Mesh Feed
 */
export class TacticalHud {
  private readonly callbacks: HudCallbacks;

  private readonly clockEl: HTMLElement;
  private readonly threatsEl: HTMLElement;
  private readonly trackedEl: HTMLElement;
  private readonly oislLinksEl: HTMLElement;
  private readonly fpsEl: HTMLElement;
  private readonly walkerSummaryEl: HTMLElement;
  private readonly orbitalMetaEl: HTMLElement;
  private readonly playBtn: HTMLButtonElement;
  private readonly clickLaunchBtn: HTMLButtonElement;
  private readonly modeBannerEl: HTMLElement;
  private readonly timeScaleLabel: HTMLElement;
  private readonly timeSlider: HTMLInputElement;
  private readonly satCountVal: HTMLElement;
  private readonly altVal: HTMLElement;
  private readonly inspectorBodyEl: HTMLElement;
  private readonly commsFeedEl: HTMLElement;
  private readonly commsCountEl: HTMLElement;

  private clickLaunchActive = false;
  private selected: SelectedEntityRef = null;
  private lastRenderedLogId: string | null = null;
  private lastRenderedLogCount = -1;
  private inspectorTemplateKey = '';
  private inspectorAuxKey = '';
  private readonly inspectorFields = new Map<string, HTMLElement>();
  private latestEngine: SimulationEngine | null = null;

  private readonly visibility: RenderVisibilityOptions = {
    showOrbits: true,
    showLabels: true,
    showCones: true,
    showBorders: true,
    showOislMesh: true,
    showGroundTruth: true,
    showUncertaintySpheres: true,
  };

  constructor(root: HTMLElement, engine: SimulationEngine, callbacks: HudCallbacks) {
    this.callbacks = callbacks;
    const walker = engine.config.walkerDelta;
    const initSpeedKms = circularOrbitalSpeedMps(walker.altitudeKm * 1000) / 1000;
    const initPeriodMin = circularOrbitalPeriodS(walker.altitudeKm * 1000) / 60;

    root.innerHTML = `
      <header class="hud-topbar" role="banner">
        <div class="hud-brand">
          <h1 class="hud-brand-title">AEGIS-ORBIT</h1>
          <span class="hud-brand-tag">ECI RK4</span>
        </div>

        <div class="hud-metrics">
          <div class="hud-metric">
            <span class="hud-metric-label">SIM CLOCK</span>
            <span class="hud-metric-value cyan" id="hud-sim-clock">T+00:00:00</span>
          </div>
          <div class="hud-metric">
            <span class="hud-metric-label">THREATS</span>
            <span class="hud-metric-value crimson" id="hud-threats">0</span>
          </div>
          <div class="hud-metric">
            <span class="hud-metric-label">TRACKED</span>
            <span class="hud-metric-value emerald" id="hud-tracked">0</span>
          </div>
          <div class="hud-metric">
            <span class="hud-metric-label">OISL</span>
            <span class="hud-metric-value cyan" id="hud-oisl-links">0</span>
          </div>
          <div class="hud-metric">
            <span class="hud-metric-label">FPS</span>
            <span class="hud-metric-value emerald" id="hud-fps">60</span>
          </div>
        </div>

        <div class="hud-controls-row">
          <button id="btn-launch-random" class="hud-btn danger" type="button">+ LAUNCH</button>
          <button id="btn-click-launch" class="hud-btn" type="button">CLICK-LAUNCH</button>
          <button id="btn-play-pause" class="hud-btn primary" type="button">PAUSE</button>
          <div class="hud-time-control">
            <input
              id="slider-time-scale"
              type="range"
              min="${MIN_TIME_DILATION}"
              max="${MAX_TIME_DILATION}"
              step="0.1"
              value="${DEFAULT_TIME_DILATION}"
              aria-label="Time Dilation"
            />
            <label id="label-time-scale" for="slider-time-scale">${DEFAULT_TIME_DILATION.toFixed(1)}x</label>
          </div>
        </div>
      </header>

      <button id="btn-open-left-drawer" class="hud-reopen-tab left" type="button" style="display: none;">
        CONTROLS &rsaquo;
      </button>

      <aside id="left-drawer" class="hud-drawer left" aria-label="Constellation and Layer Controls">
        <div class="hud-drawer-header">
          <span class="hud-drawer-title">Constellation</span>
          <button id="btn-close-left-drawer" class="hud-collapse-btn" type="button" title="Collapse controls">&lsaquo;</button>
        </div>
        <div class="hud-drawer-body">
          <div class="hud-meta-pill">
            <span>WALKER</span>
            <strong id="walker-summary">${walker.satelliteCount}/${walker.planes}/${walker.phasing} @ ${walker.inclinationDeg}&deg;</strong>
          </div>
          <div class="hud-meta-pill">
            <span>ORBIT</span>
            <span id="orbital-meta">${initSpeedKms.toFixed(2)} km/s &middot; ${initPeriodMin.toFixed(0)}m</span>
          </div>

          <section class="hud-section">
            <div class="hud-section-label">Space Segment</div>
            <div class="hud-slider-group">
              <div class="hud-slider-row">
                <label for="slider-sat-count">Satellites</label>
                <span class="hud-slider-val" id="val-sat-count">${walker.satelliteCount}</span>
              </div>
              <input
                id="slider-sat-count"
                type="range"
                min="${MIN_SATELLITE_COUNT}"
                max="${MAX_SATELLITE_COUNT}"
                step="1"
                value="${walker.satelliteCount}"
              />
            </div>

            <div class="hud-slider-group">
              <div class="hud-slider-row">
                <label for="slider-altitude">Altitude</label>
                <span class="hud-slider-val" id="val-altitude">${walker.altitudeKm} km</span>
              </div>
              <input
                id="slider-altitude"
                type="range"
                min="${MIN_ALTITUDE_KM}"
                max="${MAX_ALTITUDE_KM}"
                step="100"
                value="${walker.altitudeKm}"
              />
            </div>
          </section>

          <section class="hud-section">
            <div class="hud-section-label">Tactical Layers</div>
            <label class="hud-toggle-row">
              <span>Orbital Paths</span>
              <input id="toggle-orbits" type="checkbox" checked />
            </label>
            <label class="hud-toggle-row">
              <span>Satellite Labels</span>
              <input id="toggle-labels" type="checkbox" checked />
            </label>
            <label class="hud-toggle-row">
              <span>Sensor Footprints</span>
              <input id="toggle-cones" type="checkbox" checked />
            </label>
            <label class="hud-toggle-row">
              <span>Country Borders</span>
              <input id="toggle-borders" type="checkbox" checked />
            </label>
            <label class="hud-toggle-row">
              <span>OISL Laser Mesh</span>
              <input id="toggle-oisl" type="checkbox" checked />
            </label>
            <label class="hud-toggle-row">
              <span>Show Ground Truth</span>
              <input id="toggle-ground-truth" type="checkbox" checked />
            </label>
            <label class="hud-toggle-row">
              <span>EKF 1&sigma; Spheres</span>
              <input id="toggle-uncertainty" type="checkbox" checked />
            </label>
          </section>

          <section class="hud-section">
            <div class="hud-section-label">Threat Modifiers</div>
            <label class="hud-toggle-row">
              <span>Auto-Launch</span>
              <input id="toggle-auto-launch" type="checkbox" />
            </label>
            <label class="hud-toggle-row">
              <span>Midcourse Maneuver</span>
              <input id="toggle-maneuver" type="checkbox" />
            </label>
            <label class="hud-toggle-row">
              <span>Deploy Decoys (&times;2)</span>
              <input id="toggle-decoys" type="checkbox" />
            </label>
          </section>
        </div>
      </aside>

      <button id="btn-open-right-drawer" class="hud-reopen-tab right" type="button" style="display: none;">
        &lsaquo; TELEMETRY
      </button>

      <aside id="right-drawer" class="hud-drawer right" aria-label="Telemetry Inspector and Comms Feed">
        <div class="hud-drawer-header">
          <span class="hud-drawer-title">Telemetry &amp; Mesh</span>
          <button id="btn-close-right-drawer" class="hud-collapse-btn" type="button" title="Collapse telemetry">&rsaquo;</button>
        </div>
        <div class="hud-drawer-body">
          <section class="hud-section">
            <div class="hud-section-label">
              <span>Telemetry Inspector</span>
            </div>
            <div id="inspector-body"></div>
          </section>

          <section class="hud-section">
            <div class="hud-section-label">
              <span>OISL Comms Feed</span>
              <span id="comms-count">0</span>
            </div>
            <div id="comms-feed" class="comms-feed" role="log" aria-live="polite"></div>
          </section>
        </div>
      </aside>

      <div id="hud-mode-banner" class="hud-mode-banner" role="status">
        CLICK-TO-LAUNCH ARMED &middot; Click anywhere on the globe to launch &middot; ESC to exit
      </div>
    `;

    this.clockEl = root.querySelector('#hud-sim-clock')!;
    this.threatsEl = root.querySelector('#hud-threats')!;
    this.trackedEl = root.querySelector('#hud-tracked')!;
    this.oislLinksEl = root.querySelector('#hud-oisl-links')!;
    this.fpsEl = root.querySelector('#hud-fps')!;
    this.walkerSummaryEl = root.querySelector('#walker-summary')!;
    this.orbitalMetaEl = root.querySelector('#orbital-meta')!;
    this.playBtn = root.querySelector('#btn-play-pause')!;
    this.clickLaunchBtn = root.querySelector('#btn-click-launch')!;
    this.modeBannerEl = root.querySelector('#hud-mode-banner')!;
    this.timeScaleLabel = root.querySelector('#label-time-scale')!;
    this.timeSlider = root.querySelector<HTMLInputElement>('#slider-time-scale')!;
    this.satCountVal = root.querySelector('#val-sat-count')!;
    this.altVal = root.querySelector('#val-altitude')!;
    this.inspectorBodyEl = root.querySelector('#inspector-body')!;
    this.commsFeedEl = root.querySelector('#comms-feed')!;
    this.commsCountEl = root.querySelector('#comms-count')!;

    this.bindControls(root, engine);
  }

  private bindControls(root: HTMLElement, engine: SimulationEngine): void {
    const launchRandomBtn = root.querySelector<HTMLButtonElement>('#btn-launch-random')!;
    const satSlider = root.querySelector<HTMLInputElement>('#slider-sat-count')!;
    const altSlider = root.querySelector<HTMLInputElement>('#slider-altitude')!;

    const toggleOrbits = root.querySelector<HTMLInputElement>('#toggle-orbits')!;
    const toggleLabels = root.querySelector<HTMLInputElement>('#toggle-labels')!;
    const toggleCones = root.querySelector<HTMLInputElement>('#toggle-cones')!;
    const toggleBorders = root.querySelector<HTMLInputElement>('#toggle-borders')!;
    const toggleOisl = root.querySelector<HTMLInputElement>('#toggle-oisl')!;
    const toggleTruth = root.querySelector<HTMLInputElement>('#toggle-ground-truth')!;
    const toggleUncertainty = root.querySelector<HTMLInputElement>('#toggle-uncertainty')!;

    const toggleAutoLaunch = root.querySelector<HTMLInputElement>('#toggle-auto-launch')!;
    const toggleManeuver = root.querySelector<HTMLInputElement>('#toggle-maneuver')!;
    const toggleDecoys = root.querySelector<HTMLInputElement>('#toggle-decoys')!;

    // Left drawer collapse/reopen
    const leftDrawer = root.querySelector<HTMLElement>('#left-drawer')!;
    const closeLeftBtn = root.querySelector<HTMLButtonElement>('#btn-close-left-drawer')!;
    const openLeftBtn = root.querySelector<HTMLButtonElement>('#btn-open-left-drawer')!;
    closeLeftBtn.addEventListener('click', () => {
      leftDrawer.classList.add('collapsed');
      openLeftBtn.style.display = 'block';
    });
    openLeftBtn.addEventListener('click', () => {
      leftDrawer.classList.remove('collapsed');
      openLeftBtn.style.display = 'none';
    });

    // Right drawer collapse/reopen
    const rightDrawer = root.querySelector<HTMLElement>('#right-drawer')!;
    const closeRightBtn = root.querySelector<HTMLButtonElement>('#btn-close-right-drawer')!;
    const openRightBtn = root.querySelector<HTMLButtonElement>('#btn-open-right-drawer')!;
    closeRightBtn.addEventListener('click', () => {
      rightDrawer.classList.add('collapsed');
      openRightBtn.style.display = 'block';
    });
    openRightBtn.addEventListener('click', () => {
      rightDrawer.classList.remove('collapsed');
      openRightBtn.style.display = 'none';
    });

    // Playback & Launch controls
    this.playBtn.addEventListener('click', () => this.callbacks.onTogglePlay());
    launchRandomBtn.addEventListener('click', () => this.callbacks.onLaunchRandom());

    this.clickLaunchBtn.addEventListener('click', () => {
      this.setClickToLaunchMode(!this.clickLaunchActive);
    });

    this.timeSlider.addEventListener('input', () => {
      const val = parseFloat(this.timeSlider.value);
      this.timeScaleLabel.textContent = `${val.toFixed(1)}x`;
      this.callbacks.onTimeScaleChange(val);
    });

    const emitConstellation = () => {
      const count = parseInt(satSlider.value, 10);
      const altKm = parseInt(altSlider.value, 10);
      this.satCountVal.textContent = `${count}`;
      this.altVal.textContent = `${altKm} km`;
      this.callbacks.onConstellationChange(count, altKm);
      const w = engine.config.walkerDelta;
      const vKms = circularOrbitalSpeedMps(w.altitudeKm * 1000) / 1000;
      const periodMin = circularOrbitalPeriodS(w.altitudeKm * 1000) / 60;
      this.walkerSummaryEl.textContent = `${w.satelliteCount}/${w.planes}/${w.phasing} @ ${w.inclinationDeg}°`;
      this.orbitalMetaEl.textContent = `${vKms.toFixed(2)} km/s · ${periodMin.toFixed(0)}m`;
    };
    satSlider.addEventListener('input', emitConstellation);
    altSlider.addEventListener('input', emitConstellation);

    // Layer toggles
    const emitVis = () => this.callbacks.onVisibilityChange({ ...this.visibility });
    toggleOrbits.addEventListener('change', () => {
      this.visibility.showOrbits = toggleOrbits.checked;
      emitVis();
    });
    toggleLabels.addEventListener('change', () => {
      this.visibility.showLabels = toggleLabels.checked;
      emitVis();
    });
    toggleCones.addEventListener('change', () => {
      this.visibility.showCones = toggleCones.checked;
      emitVis();
    });
    toggleBorders.addEventListener('change', () => {
      this.visibility.showBorders = toggleBorders.checked;
      emitVis();
    });
    toggleOisl.addEventListener('change', () => {
      this.visibility.showOislMesh = toggleOisl.checked;
      emitVis();
    });
    toggleTruth.addEventListener('change', () => {
      this.visibility.showGroundTruth = toggleTruth.checked;
      emitVis();
    });
    toggleUncertainty.addEventListener('change', () => {
      this.visibility.showUncertaintySpheres = toggleUncertainty.checked;
      emitVis();
    });

    // Threat modifiers
    toggleAutoLaunch.addEventListener('change', () =>
      this.callbacks.onToggleAutoLaunch(toggleAutoLaunch.checked),
    );
    toggleManeuver.addEventListener('change', () =>
      this.callbacks.onToggleManeuver(toggleManeuver.checked),
    );
    toggleDecoys.addEventListener('change', () =>
      this.callbacks.onToggleDecoys(toggleDecoys.checked),
    );

    // Event delegation for clickable entity chips inside inspector
    this.inspectorBodyEl.addEventListener('click', (ev) => {
      const target = (ev.target as HTMLElement).closest<HTMLElement>('[data-select-type]');
      if (target) {
        const type = target.dataset.selectType as 'satellite' | 'missile' | 'track';
        const id = target.dataset.selectId!;
        this.setSelectedEntity({ type, id });
        this.callbacks.onSelectEntity({ type, id });
        if (this.latestEngine) this.renderInspector(this.latestEngine);
        return;
      }
      if ((ev.target as HTMLElement).closest('#btn-clear-inspector')) {
        this.setSelectedEntity(null);
        this.callbacks.onSelectEntity(null);
        if (this.latestEngine) this.renderInspector(this.latestEngine);
      }
    });

    // Event delegation for clicking comms log entries to jump to satellite/track
    this.commsFeedEl.addEventListener('click', (ev) => {
      const row = (ev.target as HTMLElement).closest<HTMLElement>('[data-log-type]');
      if (!row) return;
      const selectType = row.dataset.logType as 'satellite' | 'track';
      const selectId = row.dataset.logId!;
      this.setSelectedEntity({ type: selectType, id: selectId });
      this.callbacks.onSelectEntity({ type: selectType, id: selectId });
      if (this.latestEngine) this.renderInspector(this.latestEngine);
    });
  }

  public setClickToLaunchMode(enabled: boolean): void {
    this.clickLaunchActive = enabled;
    this.clickLaunchBtn.classList.toggle('armed', enabled);
    this.clickLaunchBtn.textContent = enabled ? 'ARMED (CLICK GLOBE)' : 'CLICK-LAUNCH';
    this.modeBannerEl.classList.toggle('visible', enabled);
    this.callbacks.onToggleClickLaunch(enabled);
  }

  public isClickToLaunchActive(): boolean {
    return this.clickLaunchActive;
  }

  public getVisibility(): RenderVisibilityOptions {
    return { ...this.visibility };
  }

  public setPlaying(isPlaying: boolean): void {
    this.playBtn.textContent = isPlaying ? 'PAUSE' : 'PLAY';
    this.playBtn.classList.toggle('primary', isPlaying);
    this.playBtn.classList.toggle('active', !isPlaying);
  }

  public setSelectedEntity(selection: SelectedEntityRef): void {
    this.selected = selection;
    if (this.latestEngine) {
      this.renderInspector(this.latestEngine);
    }
  }

  public update(engine: SimulationEngine, fps: number): void {
    this.latestEngine = engine;
    this.clockEl.textContent = formatSimClock(engine.simTimeS);
    this.threatsEl.textContent = `${engine.getActiveThreatCount()}`;
    this.trackedEl.textContent = `${engine.getTrackedThreatCount()}`;
    this.oislLinksEl.textContent = `${engine.oislGraph.links.length}`;
    this.fpsEl.textContent = `${Math.round(fps)}`;

    this.renderInspector(engine);
    this.renderCommsLog(engine.getCommsLog());
  }

  private cacheInspectorFields(): void {
    this.inspectorFields.clear();
    const nodes = this.inspectorBodyEl.querySelectorAll<HTMLElement>('[data-field]');
    for (let i = 0; i < nodes.length; i++) {
      const el = nodes[i];
      const key = el.dataset.field;
      if (key) this.inspectorFields.set(key, el);
    }
  }

  private setFieldText(key: string, text: string): void {
    const el = this.inspectorFields.get(key);
    if (el && el.textContent !== text) {
      el.textContent = text;
    }
  }

  private setFieldClass(key: string, cls: string): void {
    const el = this.inspectorFields.get(key);
    if (el && el.className !== cls) {
      el.className = cls;
    }
  }

  private renderInspector(engine: SimulationEngine): void {
    if (!this.selected) {
      const activeMissiles = engine.missiles.filter((m) => m.phase !== 'IMPACTED');
      const useMissiles = activeMissiles.length > 0;
      const chipIds = useMissiles
        ? activeMissiles.slice(0, 6).map((m) => m.id)
        : engine.satellites.slice(0, 5).map((s) => s.id);
      const templateKey = `empty:${useMissiles ? 'm' : 's'}:${chipIds.join(',')}`;

      // Only touch DOM when standby chip list changes (preserves click targets cleanly!)
      if (this.inspectorTemplateKey !== templateKey) {
        this.inspectorTemplateKey = templateKey;
        this.inspectorAuxKey = '';
        const chipsHtml = useMissiles
          ? chipIds
              .map(
                (id) =>
                  `<button class="entity-chip threat" type="button" data-select-type="missile" data-select-id="${id}">${id}</button>`,
              )
              .join('')
          : chipIds
              .map(
                (id) =>
                  `<button class="entity-chip" type="button" data-select-type="satellite" data-select-id="${id}">${id}</button>`,
              )
              .join('');

        this.inspectorBodyEl.innerHTML = `
          <div class="inspector-empty">
            Click any satellite, threat, or EKF track on the globe to inspect live telemetry.
          </div>
          <div class="chip-list">${chipsHtml}</div>
        `;
        this.inspectorFields.clear();
      }
      return;
    }

    if (this.selected.type === 'satellite') {
      const sat = engine.satellites.find((s) => s.id === this.selected!.id);
      if (!sat) {
        this.selected = null;
        this.renderInspector(engine);
        return;
      }
      this.updateSatelliteInspector(sat, engine.simTimeS);
      return;
    }

    // Missile or Track selection — resolve both belief track and ground truth when present
    let missile: MissileGroundTruth | undefined;
    let track: TrackBelief | undefined;

    if (this.selected.type === 'missile') {
      missile = engine.missiles.find((m) => m.id === this.selected!.id);
      track = engine.tracking.getTrackByCorrelationId(this.selected.id);
    } else {
      track = engine.tracking.getTrackById(this.selected.id);
      if (track) {
        missile = engine.missiles.find((m) => m.id === track!.correlationId);
      }
    }

    if (!missile && !track) {
      this.selected = null;
      this.renderInspector(engine);
      return;
    }

    this.updateThreatInspector(missile, track, engine);
  }

  private updateSatelliteInspector(sat: SatelliteState, simTimeS: number): void {
    const templateKey = `sat:${sat.id}`;
    if (this.inspectorTemplateKey !== templateKey) {
      this.inspectorTemplateKey = templateKey;
      this.inspectorAuxKey = '';
      this.inspectorBodyEl.innerHTML = `
        <div class="inspector-card">
          <div class="inspector-head">
            <span class="inspector-id" data-field="title">${sat.id}</span>
            <div style="display:flex;align-items:center;gap:4px;">
              <span class="inspector-badge cyan" data-field="badge">NOMINAL</span>
              <button id="btn-clear-inspector" class="inspector-clear-btn" type="button" title="Clear selection">&times;</button>
            </div>
          </div>
          <div class="telemetry-grid">
            <div class="telemetry-cell wide">
              <span class="telemetry-k">GEODETIC LAT / LON</span>
              <span class="telemetry-v" data-field="latlon">—</span>
            </div>
            <div class="telemetry-cell">
              <span class="telemetry-k">ALTITUDE</span>
              <span class="telemetry-v cyan" data-field="alt">—</span>
            </div>
            <div class="telemetry-cell">
              <span class="telemetry-k">SPEED</span>
              <span class="telemetry-v" data-field="speed">—</span>
            </div>
            <div class="telemetry-cell wide">
              <span class="telemetry-k">ECI VELOCITY (km/s)</span>
              <span class="telemetry-v" data-field="ecivel">—</span>
            </div>
            <div class="telemetry-cell wide">
              <span class="telemetry-k" data-field="neighbors-label">OISL NEIGHBORS (0)</span>
              <div class="chip-list" data-field="neighbors-chips"></div>
            </div>
            <div class="telemetry-cell wide">
              <span class="telemetry-k">IR LINE-OF-SIGHT</span>
              <div class="chip-list" data-field="obs-chips"></div>
            </div>
          </div>
        </div>
      `;
      this.cacheInspectorFields();
    }

    const lla = eciToLla(sat.position, simTimeS);
    const speedKms = lengthVec3(sat.velocity) / 1000;
    const isTracking = sat.observingIds.length > 0;

    this.setFieldText('badge', isTracking ? `TRACKING (${sat.observingIds.length})` : 'NOMINAL');
    this.setFieldClass('badge', `inspector-badge ${isTracking ? 'emerald' : 'cyan'}`);
    this.setFieldText('latlon', formatLatLon(lla.latDeg, lla.lonDeg));
    this.setFieldText('alt', `${lla.altKm.toFixed(1)} km`);
    this.setFieldText('speed', `${speedKms.toFixed(2)} km/s`);
    this.setFieldText(
      'ecivel',
      `[${(sat.velocity.x / 1000).toFixed(2)}, ${(sat.velocity.y / 1000).toFixed(2)}, ${(
        sat.velocity.z / 1000
      ).toFixed(2)}]`,
    );
    this.setFieldText('neighbors-label', `OISL NEIGHBORS (${sat.neighbors.length})`);

    // Only rebuild neighbor/LOS chip buttons when membership actually changes
    const auxKey = `${sat.neighbors.join(',')}|${sat.observingIds.join(',')}`;
    if (this.inspectorAuxKey !== auxKey) {
      this.inspectorAuxKey = auxKey;
      const neighborsEl = this.inspectorFields.get('neighbors-chips');
      if (neighborsEl) {
        neighborsEl.innerHTML =
          sat.neighbors.length > 0
            ? sat.neighbors
                .map(
                  (nid) =>
                    `<button class="entity-chip" type="button" data-select-type="satellite" data-select-id="${nid}">${nid}</button>`,
                )
                .join('')
            : '<span class="telemetry-v">NONE (ISOLATED)</span>';
      }
      const obsEl = this.inspectorFields.get('obs-chips');
      if (obsEl) {
        obsEl.innerHTML =
          sat.observingIds.length > 0
            ? sat.observingIds
                .map(
                  (mid) =>
                    `<button class="entity-chip threat" type="button" data-select-type="missile" data-select-id="${mid}">${mid}</button>`,
                )
                .join('')
            : '<span class="telemetry-v">CLEAR SKY</span>';
      }
    }
  }

  private updateThreatInspector(
    missile: MissileGroundTruth | undefined,
    track: TrackBelief | undefined,
    engine: SimulationEngine,
  ): void {
    const titleId = missile ? missile.id : track!.trackId;
    const templateKey = `threat:${titleId}`;

    if (this.inspectorTemplateKey !== templateKey) {
      this.inspectorTemplateKey = templateKey;
      this.inspectorAuxKey = '';
      this.inspectorBodyEl.innerHTML = `
        <div class="inspector-card">
          <div class="inspector-head">
            <span class="inspector-id" data-field="title">${titleId}</span>
            <div style="display:flex;align-items:center;gap:4px;">
              <span class="inspector-badge crimson" data-field="badge">TRACKING</span>
              <button id="btn-clear-inspector" class="inspector-clear-btn" type="button" title="Clear selection">&times;</button>
            </div>
          </div>
          <div class="telemetry-grid">
            <div class="telemetry-cell wide">
              <span class="telemetry-k">GEODETIC LAT / LON</span>
              <span class="telemetry-v" data-field="latlon">—</span>
            </div>
            <div class="telemetry-cell">
              <span class="telemetry-k">ALTITUDE</span>
              <span class="telemetry-v cyan" data-field="alt">—</span>
            </div>
            <div class="telemetry-cell">
              <span class="telemetry-k">SPEED</span>
              <span class="telemetry-v" data-field="speed">—</span>
            </div>
            <div class="telemetry-cell wide">
              <span class="telemetry-k">ECI VELOCITY (km/s)</span>
              <span class="telemetry-v" data-field="ecivel">—</span>
            </div>
            <div class="telemetry-cell">
              <span class="telemetry-k">TRUE vs EKF ERR</span>
              <span class="telemetry-v" data-field="ekf-err">NO LOCK</span>
            </div>
            <div class="telemetry-cell">
              <span class="telemetry-k">EKF 1&sigma; RADIUS</span>
              <span class="telemetry-v" data-field="ekf-sigma">—</span>
            </div>
            <div class="telemetry-cell wide">
              <span class="telemetry-k">PREDICTED IMPACT</span>
              <span class="telemetry-v" data-field="impact">COMPUTING...</span>
            </div>
            <div class="telemetry-cell wide">
              <span class="telemetry-k" data-field="obs-label">STEREO OBSERVERS (0)</span>
              <div class="chip-list" data-field="obs-chips"></div>
            </div>
          </div>
        </div>
      `;
      this.cacheInspectorFields();
    }

    const pos = missile
      ? missile.position
      : { x: track!.state[0], y: track!.state[1], z: track!.state[2] };
    const vel = missile
      ? missile.velocity
      : { x: track!.state[3], y: track!.state[4], z: track!.state[5] };

    const lla = eciToLla(pos, engine.simTimeS);
    const speedKms = lengthVec3(vel) / 1000;

    const phaseLabel = missile
      ? missile.isDecoy
        ? `DECOY · ${missile.phase}`
        : missile.phase
      : track!.status;
    const badgeClass =
      missile?.phase === 'BOOST' || missile?.phase === 'MANEUVER'
        ? 'amber'
        : missile?.isDecoy
          ? 'muted'
          : track?.status === 'CONVERGED'
            ? 'emerald'
            : 'crimson';

    const metrics = missile ? engine.getTrackAccuracyMetrics(missile.id) : null;
    const errClass =
      metrics && metrics.positionErrorM < 500
        ? 'emerald'
        : metrics && metrics.positionErrorM < 2_000
          ? 'amber'
          : 'crimson';

    const pred = track?.predictedImpact ?? missile?.predictedImpact ?? null;
    const impactStr = pred
      ? `${formatLatLon(pred.latDeg, pred.lonDeg)} (${Math.round(pred.timeToImpactS)}s)`
      : 'COMPUTING...';

    this.setFieldText('title', `${titleId}${track && missile ? ` / ${track.trackId}` : ''}`);
    this.setFieldText('badge', phaseLabel);
    this.setFieldClass('badge', `inspector-badge ${badgeClass}`);
    this.setFieldText('latlon', formatLatLon(lla.latDeg, lla.lonDeg));
    this.setFieldText('alt', `${lla.altKm.toFixed(1)} km`);
    this.setFieldText('speed', `${speedKms.toFixed(2)} km/s`);
    this.setFieldText(
      'ecivel',
      `[${(vel.x / 1000).toFixed(2)}, ${(vel.y / 1000).toFixed(2)}, ${(vel.z / 1000).toFixed(2)}]`,
    );
    this.setFieldText('ekf-err', metrics ? formatMeters(metrics.positionErrorM) : 'NO LOCK');
    this.setFieldClass('ekf-err', `telemetry-v ${metrics ? errClass : ''}`);
    this.setFieldText('ekf-sigma', track ? formatMeters(track.sigmaPositionM) : '—');
    this.setFieldClass('ekf-sigma', `telemetry-v ${track ? 'amber' : ''}`);
    this.setFieldText('impact', impactStr);

    const obsList = track ? track.observerIds : [];
    this.setFieldText('obs-label', `STEREO OBSERVERS (${obsList.length})`);

    // Only rebuild observer chip buttons when observer list changes (prevents dropped clicks!)
    const auxKey = obsList.join(',');
    if (this.inspectorAuxKey !== auxKey) {
      this.inspectorAuxKey = auxKey;
      const obsEl = this.inspectorFields.get('obs-chips');
      if (obsEl) {
        obsEl.innerHTML =
          obsList.length > 0
            ? obsList
                .map(
                  (sid) =>
                    `<button class="entity-chip" type="button" data-select-type="satellite" data-select-id="${sid}">${sid}</button>`,
                )
                .join('')
            : '<span class="telemetry-v">AWAITING &ge;2 SAT LOCK</span>';
      }
    }
  }

  private renderCommsLog(entries: readonly CommsLogEntry[]): void {
    const latestId = entries.length > 0 ? entries[entries.length - 1].id : null;
    if (latestId === this.lastRenderedLogId && entries.length === this.lastRenderedLogCount) {
      return;
    }
    this.lastRenderedLogId = latestId;
    this.lastRenderedLogCount = entries.length;
    this.commsCountEl.textContent = `${entries.length}`;

    if (entries.length === 0) {
      this.commsFeedEl.innerHTML =
        '<div class="inspector-empty">Mesh standby. Launch a threat to observe OISL routing and EKF lock events.</div>';
      return;
    }

    // Show latest 32 events newest-first so critical detections stay immediately visible at top
    const recent = entries.slice(-32).reverse();
    this.commsFeedEl.innerHTML = recent
      .map((entry) => {
        const clickAttrs = entry.trackId
          ? `data-log-type="track" data-log-id="${entry.trackId}"`
          : entry.sourceSatId
            ? `data-log-type="satellite" data-log-id="${entry.sourceSatId}"`
            : '';
        return `
          <div class="comms-entry ${entry.type}" ${clickAttrs}>
            <span class="comms-time">${formatSimClock(entry.simTimeS)}</span>
            <span class="comms-msg">${escapeHtml(entry.message)}</span>
          </div>
        `;
      })
      .join('');
  }
}
