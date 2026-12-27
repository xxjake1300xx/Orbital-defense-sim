# Phase 4 Integration Handoff (`AEGIS-ORBIT`)

This document specifies the coordinate conventions, architectural boundaries, and pre-defined TypeScript hooks built into Phases 1–3 so Phase 4 (**KKV interceptors**, **decentralized firing auctions**, and **cyber/spoofing resilience**) integrates cleanly without refactoring the core foundation.

---

## 1. Coordinate Systems, Units & Datum

| Layer | Frame | Axes | Units | File |
| --- | --- | --- | --- | --- |
| Physics & Estimation (`src/sim/`) | **ECI** (Inertial) | Right-handed **Z-up** (`+Z` North Pole, `+X` Prime Meridian at $t = 0$) | **SI** (`m`, `s`, `kg`, `rad`) | `src/sim/constants.ts`, `src/sim/coords.ts` |
| Rotating Earth (`src/sim/coords.ts`) | **ECEF** | Rotates eastward about `+Z` at $\omega_E = 7.2921159 \times 10^{-5}\text{ rad/s}$ | **SI** (`m`) | `eciToEcef`, `ecefToEci` |
| Geodetic Display | **LLA** | Spherical Earth datum $R_E = 6{,}371{,}000\text{ m}$ | `latDeg`, `lonDeg`, `altKm`, `altM` | `ecefToLla`, `llaToEcef`, `eciToLla`, `llaToEci` |
| 3D Rendering (`src/render/`) | **Three.js World** | Right-handed **Y-up** (`1 unit = 1,000 km`) | Scene units (`1e-6 * m`) | **ONLY** `src/render/coords.ts` |

### Exact ECI ↔ Three.js Transform (`src/render/coords.ts`)

Proper SO(3) rotation ($\det = +1$, $-90^\circ$ about X):

```text
Three.x =  ECI.x * 1e-6
Three.y =  ECI.z * 1e-6    (+Y = North Pole)
Three.z = -ECI.y * 1e-6    (-Z = 90°E at t = 0)
```

Earth's ECEF mesh group rotates around Three.js `+Y` by `earthRotationYRad(simTimeS) = +OMEGA_EARTH * simTimeS`, matching $\mathbf{r}_{\text{ECI}} = R_z(+\omega_E t)\,\mathbf{r}_{\text{ECEF}}$ exactly.

### Architectural Invariants (Automated in `tests/architecture.test.ts`)

1. **`src/sim/` is 100% headless**: zero `three`, `src/render/`, `src/ui/`, or browser DOM imports.
2. **Ground-truth isolation**: `ekf.ts`, `triangulation.ts`, and `tracking.ts` may **never** import `MissileGroundTruth` or `sensor.ts`. All sensor data enters tracking strictly as `BearingMeasurement[]`.
3. **Zero-allocation render loop**: `src/render/` pre-allocates `Vector3`/`Quaternion`/`Matrix4` scratch objects and fixed-size typed buffers (`Float32Array`) so high time dilation (`50x`) avoids GC stutter.

---

## 2. Exact Phase 4 Hooks (`src/sim/interfaces.ts` & `src/sim/engine.ts`)

`SimulationEngine` already accepts a `Phase4ExtensionHooks` object in its constructor:

```ts
const engine = new SimulationEngine(config, {
  measurementPerturbation: mySpoofingHook,
  firingAuction: myAuctionCoordinator,
});
```

### Hook A — Cyber / Spoofing Perturbations (`MeasurementPerturbationHook`)

**Already wired** inside `SimulationEngine.stepFixed()` (`src/sim/engine.ts`) immediately between `generateIrBearingMeasurements(...)` and `tracking.ingestMeasurements(...)`:

```ts
export interface MeasurementPerturbationHook {
  transformMeasurements(
    simTimeS: number,
    measurements: readonly BearingMeasurement[],
  ): BearingMeasurement[];
}
```

Use this hook to inject:
- Compromised satellite angular bias / drift on `bearingEci`.
- Ghost/spoofed `BearingMeasurement` entries with fabricated `trackCorrelationId`s.
- Selective jamming / packet drops (filtering out measurements from targeted satellites).

Because it sits strictly outside `TrackingManager`, it tests EKF Mahalanobis NIS gating (`ekf.ts`) and stereo triangulation residual checks (`triangulation.ts`) authentically.

### Hook B — Decentralized Firing Auctions (`DecentralizedAuctionHook`, `FiringAuctionBid`)

Defined in `src/sim/interfaces.ts`:

```ts
export interface FiringAuctionBid {
  readonly auctionId: string;
  readonly targetTrackId: string;
  readonly bidderSatId: string;
  readonly estimatedInterceptTimeS: number;
  readonly requiredDeltaVMps: number;
  readonly closingSpeedMps: number;
  readonly interceptProbability: number;
  readonly bidScore: number;
}

export interface DecentralizedAuctionHook {
  evaluateBids(
    simTimeS: number,
    satellites: readonly SatelliteState[],
    tracks: readonly TrackBelief[],
  ): FiringAuctionBid[];
  selectWinner(bids: readonly FiringAuctionBid[]): FiringAuctionBid | null;
}
```

Recommended Phase 4 wiring in `SimulationEngine.stepFixed()`:
1. Trigger when a `TrackBelief` reaches `status === 'CONVERGED'` (or `sigmaPositionM < threshold`) and has no assigned interceptor.
2. Call `phase4Hooks.firingAuction.evaluateBids(simTimeS, this.satellites, this.getTracks())` — bids MUST read `TrackBelief.state` and `TrackBelief.covariance`, never `MissileGroundTruth`.
3. Route each satellite's bid to the track's `fusionAnchorSatId` via `findShortestOislRoute(this.oislGraph, bid.bidderSatId, track.fusionAnchorSatId)` (`src/sim/oisl.ts`). Only bids with a valid connected OISL route reach consensus, naturally respecting Earth occlusion and LEO disconnects!
4. Log bid / win events using `this.tracking.pushLog(...)` and emit visual pulses by extending `CommsEventType` (e.g., `'AUCTION_BID' | 'INTERCEPT_ASSIGNED'`).

### Hook C — Kinetic Kill Vehicle (KKV) Interceptors (`KkvInterceptorState`)

Defined in `src/sim/interfaces.ts`:

```ts
export interface KkvInterceptorState {
  readonly id: string;
  readonly hostSatelliteId: string;
  readonly targetTrackId: string;
  readonly launchTimeS: number;
  readonly remainingDeltaVMps: number;
  readonly status: 'STOWED' | 'BOOST' | 'HOMING' | 'INTERCEPT' | 'MISS' | 'EXPENDED';
  position: MutableVec3;
  velocity: MutableVec3;
}
```

Recommended Phase 4 implementation pattern:
1. Create `src/sim/interceptor.ts` (headless pure TS) propagating each active KKV with the existing `stepRk4` (`src/sim/rk4.ts`) using Newtonian gravity + Lambert initial burn + Augmented Proportional Navigation (APN) homing driven strictly by `TrackBelief` state (or an onboard terminal IR seeker with its own LOS + noise).
2. Add a `public interceptors: KkvInterceptorState[] = []` array on `SimulationEngine`, stepped right after satellites & missiles in `stepFixed(dtS)`.
3. Perform physical hit-to-kill lethality checks strictly at the outer engine layer (closest point of approach during the `dtS` segment between `interceptor.position` and `missile.position` `< killRadiusM`, e.g., `15 m` or sensor-fused proximity envelope).
4. Add a pooled `src/render/interceptors.ts` renderer following the exact zero-allocation buffer pattern used in `src/render/missiles.ts` and attach its `eciGroup` inside `src/render/scene.ts`.

---

## 3. Known Edge Cases & Future Physics Notes

- **Spherical Earth Datum**: Uses exact $R_E = 6{,}371{,}000\text{ m}$ (no WGS84 oblateness or $J_2$ nodal precession). Upgrading to WGS84 + $J_2$ later requires updating `coords.ts`, `newtonianGravityAccel`, `predictBallisticImpact`, and `globe.ts` together so surface altitude and globe mesh stay aligned.
- **Sensor Correlation ID**: `BearingMeasurement.trackCorrelationId` currently serves as an opaque association key from the focal-plane tracker so the EKF never touches ground-truth kinematics. Phase 4 multi-target / dense-decoy stress tests can replace it with JPDA / MHT multi-hypothesis bearing-only association inside `tracking.ts`.
- **Boost-Phase EKF Uncertainty**: During active boost (`60–110 s`), unmodeled rocket thrust causes larger transient EKF errors (`~3–10 km`, with adaptive `q_a = 1600 m^2/s^3`); immediately after burnout, midcourse ballistic freefall (`q_a = 0.05 m^2/s^3`) converges 3D position error cleanly below `500 m` (typically `150–350 m`).
- **LEO 600 km Mesh Partitioning**: At `600 km` altitude with `10` satellites, horizon range shrinks to ~`2,784 km`, frequently partitioning the OISL graph (`0–4` links) and creating genuine stereo blind spots until `2+` satellites clear the local horizon.
