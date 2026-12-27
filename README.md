# AEGIS-ORBIT — 3D Orbital Missile-Defense Simulation (Phases 1–3)

A mathematically rigorous, real-time 3D orbital missile-defense simulation built with **Vite**, **TypeScript**, and **Three.js**, featuring a headless SI-unit astrodynamics and estimation engine verified by automated Vitest physics tests.

## Architecture

The codebase enforces strict separation between headless physics, 3D rendering, and UI:

```text
src/
├── sim/        # 100% headless pure TypeScript physics, sensing, EKF & routing (SI units, ECI Z-up; zero Three.js/DOM)
├── render/     # Three.js Y-up viewport (1 unit = 1,000 km), rotating tactical globe, pre-allocated zero-GC renderers
├── ui/         # Minimalist dark command-console HUD, collapsible drawers, live comms feed & clickable inspector
└── main.ts     # Fixed-timestep simulation loop wiring sim, render, and HUD
tests/          # Vitest physics, coordinate, occlusion, EKF convergence, OISL routing, and purity tests
```

## Implemented Capabilities (Phases 1–3)

- **Phase 1 — Rotating Earth & RK4 Walker Delta Constellation**
  - Earth constants: $R_E = 6{,}371{,}000\text{ m}$, $\mu = 3.986004418 \times 10^{14}\text{ m}^3/\text{s}^2$, $\omega_E = 7.2921159 \times 10^{-5}\text{ rad/s}$.
  - Dark matte tactical Earth with 15° lat/lon graticule, vector continent coastlines rotating in ECEF, and a custom Fresnel atmospheric limb halo.
  - Default **Walker Delta `10/5/1`** constellation (60° inclination, 3,000 km altitude) propagated via fixed-timestep 4th-order Runge-Kutta (`stepRk4`) under Newtonian gravity $\mathbf{a} = -\mu \mathbf{r} / |\mathbf{r}|^3$.
  - Live controls for satellite count (`6–24`), altitude (`500–4,000 km`), time dilation (`0.1x–50x`), orbital rings, and nadir tangent horizon coverage cones.

- **Phase 2 — Ground-Launched Ballistic Missiles**
  - Launch via **+ Launch**, **Click-to-Launch** (click anywhere on the rotating globe), or **Auto-Launch**.
  - Initialized with local Earth surface rotational velocity $\mathbf{v}_{\text{rot}} = \boldsymbol{\omega}_E \times \mathbf{r}$.
  - Shared RK4 propagation through boost (`60–110 s`, calibrated gravity-turn pitch profile), exponential atmospheric drag below `100 km`, and midcourse vacuum freefall.
  - Toggleable **Midcourse Maneuver** (post-burnout lateral divert burn) and **Deploy Decoys (×2)** (lightweight high-drag objects that separate upon atmospheric reentry).
  - Analytical Keplerian ballistic impact prediction markers and clean surface impact termination (`alt < 0 m`) with expanding ground impact pings.

- **Phase 3 — Stereo IR Sensors, 6-State EKF & OISL Laser Mesh**
  - **Strict ground-truth separation**: the tracking and EKF pipeline never reads ground-truth missile states; it consumes only noisy ECI unit bearing vectors ($\sigma = 0.0008\text{ rad}$) emitted by satellites passing exact ray-sphere Earth-occlusion checks ($R_E + 20\text{ km}$ limb margin).
  - Requires $\ge 2$ simultaneous distinct satellite observers for least-squares 3D line-of-sight triangulation.
  - **6-state Extended Kalman Filter** $[x, y, z, v_x, v_y, v_z]$ in ECI with RK4 nonlinear prediction, analytical gravity-gradient Jacobian STM $\mathbf{F}$, sequential 2D tangent-plane bearing updates, and **Joseph-form covariance updates** guaranteeing symmetric positive-definite stability.
  - **Optical Inter-Satellite Link (OISL)** dynamic graph with Dijkstra shortest-latency routing ($\text{dist}/c + 2\text{ ms}$ per-hop relay), static cyan mesh links, and animated multi-hop laser pulses.
  - **Glass Box Tactical HUD** with collapsible controls, live timestamped OISL comms feed, clickable entity telemetry inspector, and a **Show Ground Truth** toggle comparing pure sensor belief against reality.

## Running Locally

Requires Node.js 20+ (tested on Node 22).

```bash
npm install
npm run dev
```

Open `http://localhost:5173` in a WebGL-capable browser.

### Scripts

| Command | Description |
| --- | --- |
| `npm run dev` | Start Vite dev server on `http://localhost:5173` |
| `npm run typecheck` | Run strict TypeScript checking (`tsc --noEmit`) |
| `npm test` | Run the full Vitest mathematical & architecture test suite |
| `npm run build` | Build production bundle into `dist/` |

### Controls & Shortcuts

- **Left-drag / Scroll**: Orbit and zoom camera around Earth (`OrbitControls`).
- **Click any Satellite / Missile / EKF Track**: Lock onto entity in the right Telemetry Inspector.
- **`CLICK-LAUNCH`**: Arm globe click-to-launch mode; click anywhere on Earth to launch a ballistic threat toward a distant point `2,000–9,000 km` away.
- **`Space`**: Play / Pause simulation.
- **`Esc`**: Disarm Click-to-Launch or clear Telemetry Inspector selection.

## Phase 4 Integration

See [`HANDOFF.md`](./HANDOFF.md) for exact coordinate conventions, ground-truth isolation contracts, and typed hooks for adding KKV interceptors, decentralized firing auctions, and cyber/spoofing scenarios.
