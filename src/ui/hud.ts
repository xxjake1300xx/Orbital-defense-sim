import {
  MAX_ALTITUDE_KM,
  MAX_SATELLITE_COUNT,
  MAX_TIME_DILATION,
  MIN_ALTITUDE_KM,
  MIN_SATELLITE_COUNT,
  MIN_TIME_DILATION,
} from '../sim/constants.ts';
import type { SimulationEngine } from '../sim/engine.ts';
import type { RenderVisibilityOptions } from '../render/scene.ts';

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

/**
 * Milestone 2 HUD shell with quick launch controls, click-to-launch toggle,
 * auto-launch, and realism modifiers (maneuver/decoys).
 */
export class TacticalHud {
  private readonly clockEl: HTMLElement;
  private readonly threatsEl: HTMLElement;
  private readonly fpsEl: HTMLElement;
  private readonly walkerSummaryEl: HTMLElement;
  private readonly playBtn: HTMLButtonElement;
  private readonly clickLaunchBtn: HTMLButtonElement;
  private readonly timeScaleLabel: HTMLElement;
  private readonly satCountVal: HTMLElement;
  private readonly altVal: HTMLElement;

  private clickLaunchActive = false;

  private readonly visibility: RenderVisibilityOptions = {
    showOrbits: true,
    showCones: false,
    showOislMesh: true,
    showGroundTruth: true,
    showUncertaintySpheres: true,
  };

  constructor(root: HTMLElement, engine: SimulationEngine, callbacks: HudCallbacks) {
    const walker = engine.config.walkerDelta;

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
            <span class="hud-metric-label">FPS</span>
            <span class="hud-metric-value emerald" id="hud-fps">60</span>
          </div>
        </div>

        <div class="hud-controls-row">
          <button id="btn-launch-random" class="hud-btn danger" type="button">+ LAUNCH RANDOM</button>
          <button id="btn-click-launch" class="hud-btn" type="button">CLICK-TO-LAUNCH</button>
          <button id="btn-play-pause" class="hud-btn primary" type="button">PAUSE</button>
          <div class="hud-time-control">
            <input
              id="slider-time-scale"
              type="range"
              min="${MIN_TIME_DILATION}"
              max="${MAX_TIME_DILATION}"
              step="0.1"
              value="1"
              aria-label="Time Dilation"
            />
            <label id="label-time-scale" for="slider-time-scale">1.0x</label>
          </div>
        </div>
      </header>

      <button id="btn-open-left-drawer" class="hud-reopen-tab left" type="button" style="display: none;">
        CONTROLS &rsaquo;
      </button>

      <aside id="left-drawer" class="hud-drawer left" aria-label="Constellation Controls">
        <div class="hud-drawer-header">
          <span class="hud-drawer-title">System Controls</span>
          <button id="btn-close-left-drawer" class="hud-collapse-btn" type="button" title="Collapse panel">&lsaquo;</button>
        </div>
        <div class="hud-drawer-body">
          <div class="hud-meta-pill">
            <span>WALKER DELTA</span>
            <span id="walker-summary">${walker.satelliteCount}/${walker.planes}/${walker.phasing} @ ${walker.inclinationDeg}&deg;</span>
          </div>

          <section class="hud-section">
            <div class="hud-section-label">Constellation</div>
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
            <div class="hud-section-label">Threat Profile</div>
            <label class="hud-toggle-row">
              <span>Auto-Launch Threats</span>
              <input id="toggle-auto-launch" type="checkbox" />
            </label>
            <label class="hud-toggle-row">
              <span>Midcourse Maneuver</span>
              <input id="toggle-maneuver" type="checkbox" />
            </label>
            <label class="hud-toggle-row">
              <span>Deploy Decoys (x2)</span>
              <input id="toggle-decoys" type="checkbox" />
            </label>
          </section>

          <section class="hud-section">
            <div class="hud-section-label">Visual Layers</div>
            <label class="hud-toggle-row">
              <span>Orbital Paths</span>
              <input id="toggle-orbits" type="checkbox" checked />
            </label>
            <label class="hud-toggle-row">
              <span>Horizon Sensor Cones</span>
              <input id="toggle-cones" type="checkbox" />
            </label>
            <label class="hud-toggle-row">
              <span>Ground Truth Missiles</span>
              <input id="toggle-ground-truth" type="checkbox" checked />
            </label>
          </section>
        </div>
      </aside>
    `;

    this.clockEl = root.querySelector('#hud-sim-clock')!;
    this.threatsEl = root.querySelector('#hud-threats')!;
    this.fpsEl = root.querySelector('#hud-fps')!;
    this.walkerSummaryEl = root.querySelector('#walker-summary')!;
    this.playBtn = root.querySelector('#btn-play-pause')!;
    this.clickLaunchBtn = root.querySelector('#btn-click-launch')!;
    this.timeScaleLabel = root.querySelector('#label-time-scale')!;
    this.satCountVal = root.querySelector('#val-sat-count')!;
    this.altVal = root.querySelector('#val-altitude')!;

    const launchRandomBtn = root.querySelector<HTMLButtonElement>('#btn-launch-random')!;
    const timeSlider = root.querySelector<HTMLInputElement>('#slider-time-scale')!;
    const satSlider = root.querySelector<HTMLInputElement>('#slider-sat-count')!;
    const altSlider = root.querySelector<HTMLInputElement>('#slider-altitude')!;
    const toggleAutoLaunch = root.querySelector<HTMLInputElement>('#toggle-auto-launch')!;
    const toggleManeuver = root.querySelector<HTMLInputElement>('#toggle-maneuver')!;
    const toggleDecoys = root.querySelector<HTMLInputElement>('#toggle-decoys')!;
    const toggleOrbits = root.querySelector<HTMLInputElement>('#toggle-orbits')!;
    const toggleCones = root.querySelector<HTMLInputElement>('#toggle-cones')!;
    const toggleTruth = root.querySelector<HTMLInputElement>('#toggle-ground-truth')!;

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

    this.playBtn.addEventListener('click', () => callbacks.onTogglePlay());
    launchRandomBtn.addEventListener('click', () => callbacks.onLaunchRandom());

    this.clickLaunchBtn.addEventListener('click', () => {
      this.clickLaunchActive = !this.clickLaunchActive;
      this.clickLaunchBtn.classList.toggle('active', this.clickLaunchActive);
      this.clickLaunchBtn.textContent = this.clickLaunchActive
        ? 'CLICK GLOBE TO LAUNCH'
        : 'CLICK-TO-LAUNCH';
      callbacks.onToggleClickLaunch(this.clickLaunchActive);
    });

    timeSlider.addEventListener('input', () => {
      const val = parseFloat(timeSlider.value);
      this.timeScaleLabel.textContent = `${val.toFixed(1)}x`;
      callbacks.onTimeScaleChange(val);
    });

    const emitConstellation = () => {
      const count = parseInt(satSlider.value, 10);
      const altKm = parseInt(altSlider.value, 10);
      this.satCountVal.textContent = `${count}`;
      this.altVal.textContent = `${altKm} km`;
      callbacks.onConstellationChange(count, altKm);
      const w = engine.config.walkerDelta;
      this.walkerSummaryEl.textContent = `${w.satelliteCount}/${w.planes}/${w.phasing} @ ${w.inclinationDeg}°`;
    };

    satSlider.addEventListener('input', emitConstellation);
    altSlider.addEventListener('input', emitConstellation);

    toggleAutoLaunch.addEventListener('change', () =>
      callbacks.onToggleAutoLaunch(toggleAutoLaunch.checked),
    );
    toggleManeuver.addEventListener('change', () =>
      callbacks.onToggleManeuver(toggleManeuver.checked),
    );
    toggleDecoys.addEventListener('change', () =>
      callbacks.onToggleDecoys(toggleDecoys.checked),
    );

    toggleOrbits.addEventListener('change', () => {
      this.visibility.showOrbits = toggleOrbits.checked;
      callbacks.onVisibilityChange({ ...this.visibility });
    });
    toggleCones.addEventListener('change', () => {
      this.visibility.showCones = toggleCones.checked;
      callbacks.onVisibilityChange({ ...this.visibility });
    });
    toggleTruth.addEventListener('change', () => {
      this.visibility.showGroundTruth = toggleTruth.checked;
      callbacks.onVisibilityChange({ ...this.visibility });
    });
  }

  public setPlaying(isPlaying: boolean): void {
    this.playBtn.textContent = isPlaying ? 'PAUSE' : 'PLAY';
    this.playBtn.classList.toggle('primary', isPlaying);
    this.playBtn.classList.toggle('active', !isPlaying);
  }

  public update(engine: SimulationEngine, fps: number): void {
    this.clockEl.textContent = formatSimClock(engine.simTimeS);
    this.threatsEl.textContent = `${engine.getActiveThreatCount()}`;
    this.fpsEl.textContent = `${Math.round(fps)}`;
  }
}
