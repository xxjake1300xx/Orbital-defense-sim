import './ui/styles.css';
import { DEFAULT_TIME_DILATION } from './sim/constants.ts';
import { SimulationEngine } from './sim/engine.ts';
import { OrbitalScene } from './render/scene.ts';
import { TacticalHud } from './ui/hud.ts';

function bootstrap(): void {
  const viewportRoot = document.getElementById('viewport-root');
  const hudRoot = document.getElementById('hud-root');
  if (!viewportRoot || !hudRoot) {
    throw new Error('Missing #viewport-root or #hud-root mount elements');
  }

  const engine = new SimulationEngine();
  let isPlaying = true;
  let timeScale = DEFAULT_TIME_DILATION;

  let hud!: TacticalHud;

  const scene = new OrbitalScene(viewportRoot, {
    onGlobeClickLaunch: (latDeg, lonDeg) => {
      const launched = engine.launchFromClick(latDeg, lonDeg);
      if (hud.getVisibility().showGroundTruth) {
        scene.setSelectedEntityId(launched.id);
        hud.setSelectedEntity({ type: 'missile', id: launched.id });
      }
    },
    onEntitySelect: (entityType, entityId) => {
      if (entityType && entityId) {
        hud.setSelectedEntity({ type: entityType, id: entityId });
      } else {
        hud.setSelectedEntity(null);
      }
    },
  });

  hud = new TacticalHud(hudRoot, engine, {
    onTogglePlay: () => {
      isPlaying = !isPlaying;
      hud.setPlaying(isPlaying);
    },
    onTimeScaleChange: (scale) => {
      timeScale = scale;
    },
    onConstellationChange: (satCount, altitudeKm) => {
      engine.rebuildConstellation(satCount, altitudeKm);
    },
    onVisibilityChange: (vis) => {
      scene.applyVisibility(vis);
    },
    onLaunchRandom: () => {
      const launched = engine.launchRandomMissile();
      if (hud.getVisibility().showGroundTruth) {
        scene.setSelectedEntityId(launched.id);
        hud.setSelectedEntity({ type: 'missile', id: launched.id });
      }
    },
    onToggleClickLaunch: (enabled) => {
      scene.setClickToLaunchMode(enabled);
    },
    onToggleAutoLaunch: (enabled) => {
      engine.config.autoLaunch = enabled;
    },
    onToggleManeuver: (enabled) => {
      engine.config.enableManeuver = enabled;
    },
    onToggleDecoys: (enabled) => {
      engine.config.enableDecoys = enabled;
    },
    onSelectEntity: (selection) => {
      scene.setSelectedEntityId(selection ? selection.id : null);
    },
  });

  scene.applyVisibility(hud.getVisibility());

  // Keyboard shortcuts: Escape exits Click-to-Launch or clears selection; Space toggles Play/Pause
  window.addEventListener('keydown', (ev) => {
    const tag = (ev.target as HTMLElement | null)?.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA') return;

    if (ev.key === 'Escape') {
      if (hud.isClickToLaunchActive()) {
        hud.setClickToLaunchMode(false);
      } else {
        scene.setSelectedEntityId(null);
        hud.setSelectedEntity(null);
      }
    } else if (ev.key === ' ') {
      ev.preventDefault();
      isPlaying = !isPlaying;
      hud.setPlaying(isPlaying);
    }
  });

  let lastFrameMs = performance.now();
  let fpsAccumulator = 0;
  let fpsFrames = 0;
  let smoothedFps = 60;
  let lastHudSyncMs = 0;

  const frame = (nowMs: number) => {
    const dtRealS = Math.min((nowMs - lastFrameMs) * 0.001, 0.1);
    lastFrameMs = nowMs;

    if (isPlaying && dtRealS > 0) {
      engine.advance(dtRealS * timeScale);
    }

    scene.render(engine, nowMs);

    fpsAccumulator += dtRealS;
    fpsFrames++;
    if (fpsAccumulator >= 0.35) {
      smoothedFps = fpsFrames / fpsAccumulator;
      fpsAccumulator = 0;
      fpsFrames = 0;
    }

    if (nowMs - lastHudSyncMs >= 100) {
      hud.update(engine, smoothedFps);
      lastHudSyncMs = nowMs;
    }

    requestAnimationFrame(frame);
  };

  requestAnimationFrame(frame);
}

bootstrap();
