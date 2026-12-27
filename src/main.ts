import './ui/styles.css';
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
  const scene = new OrbitalScene(viewportRoot, {
    onGlobeClickLaunch: (latDeg, lonDeg) => {
      engine.launchFromClick(latDeg, lonDeg);
    },
  });

  let isPlaying = true;
  let timeScale = 1.0;

  const hud = new TacticalHud(hudRoot, engine, {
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
      engine.launchRandomMissile();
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
