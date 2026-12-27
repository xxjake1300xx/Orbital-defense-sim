import { readdirSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';

const SIM_DIR = resolve(process.cwd(), 'src/sim');

describe('Architecture isolation & ground-truth separation', () => {
  it('ensures no file in src/sim/ imports Three.js or references browser DOM globals', () => {
    const files = readdirSync(SIM_DIR).filter((f) => f.endsWith('.ts'));
    expect(files.length).toBeGreaterThan(0);

    for (const file of files) {
      const content = readFileSync(join(SIM_DIR, file), 'utf-8');
      expect(content, `${file} must not import three`).not.toMatch(/from\s+['"]three/);
      expect(content, `${file} must not import render/`).not.toMatch(/from\s+['"]\.\.\/render/);
      expect(content, `${file} must not import ui/`).not.toMatch(/from\s+['"]\.\.\/ui/);
      expect(content, `${file} must not reference window/document`).not.toMatch(
        /\b(window|document|HTMLElement|requestAnimationFrame)\b/,
      );
    }
  });

  it('enforces strict ground-truth separation in ekf.ts, triangulation.ts, and tracking.ts', () => {
    const trackingModules = ['ekf.ts', 'triangulation.ts', 'tracking.ts'];
    for (const file of trackingModules) {
      const raw = readFileSync(join(SIM_DIR, file), 'utf-8');
      const codeOnly = raw
        .replace(/\/\*[\s\S]*?\*\//g, '')
        .replace(/\/\/.*$/gm, '');
      expect(codeOnly, `${file} must never read ground-truth missile types`).not.toMatch(
        /MissileGroundTruth|from\s+['"]\.\/sensor/,
      );
    }
  });
});
