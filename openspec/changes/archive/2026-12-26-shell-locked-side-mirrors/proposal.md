# Proposal: Shell-Locked 3D Side Mirrors & CubeMap Mirror Anchors

## Why

In non-`Classic` modes (`DEV-047`), 3D side mirrors for all 28 retail cabins currently anchor directly at raw `vehicle.tech` meter offsets (`tvCameraPosition1/3 - cam_origin`). That creates three visible immersion defects:
1. **Mirrors drift independently during cabin sway/bumps**: the painted cabin shell sits at `cab_radius` (or the CubeMap cube face `half_extent = cab_radius`), while mirrors sit at raw vehicle-space distances (`0.75..3.2 m`), causing mismatched head-translation parallax (`Δhead / R_mirror ≠ Δhead / R_shell`) on every bump.
2. **Truck mirrors sit too low** (e.g., ZIL left mirror sits near `-17°` to `-29°`, clipping into the door sill): retail `v8.0` authored `tvCameraPosition1/3` for its `90°` (`tan = 1.0`) 2D overlay projection centered against the full viewport rather than the cab's narrower `4:3` `1.6 × 1.2` perspective FOV (`tanX = 0.8`, `tanY = 0.6`) below the `50 px` top HUD bar.
3. **Several passenger cars (`Offroad`, `Pickup`, `Oka`, `Gazelle`, `Mini`, `Fiat`, `Van`, `Marera`) hide the left mirror behind the A-pillar**: retail `v8.0` drew 2D mirrors *over* the cabin so `-41°..-44°` rays were never occluded, whereas OpenKOR renders 3D mirrors *behind* Pass 5.5 (`CABINES.B3D`).

Additionally, native CubeMap cabin remasters (`DEV-051`) have no declarative way in `cabin_cube.ini` to fine-tune left/right mirror direction, size, tilt, or enable state per remastered cabin.

## What Changes

- **Retail 90° → Cab-FOV Mirror Projection Alignment (`openkor-app`)**: In Modern presets (when not overridden by an active `.glb` `MirrorGlassL/R` mesh), remap each vehicle's `eye_to_mirror = mounted_off - cam_origin` vector at its per-vehicle `Drivers_neck_Angles` (`gauge_params_2056[15]` left, `gauge_params_2056[21]` right) from retail `90°` projection (including retail's `50 / 768` top-bar vertical offset) into the retail `4:3` cab FOV (`tanX = 0.8`, `tanY = 0.6`), lifting truck mirrors cleanly into the side windows and pushing narrow passenger-car rays outward past the A-pillar.
- **Zero-Drift Cabin Shell Locking, Equal-Height Right Pitch & Alpha-Mask Window Clearance (`openkor-render`, `openkor-app`)**: Project every Modern non-`.glb` side-mirror display quad along its sight ray directly onto the active cabin's shell surface — cylinder radius `cab_radius` for retail `CABINES.B3D` cabins, or cube face `half_extent / max(|dx|, |dy|, |dz|)` for active CubeMap cabins — derive the far right mirror's elevation angle symmetrically from the left mirror's mounting height (`atan(tan(pitch_L) * D_L / D_R)`), scale identical left/right mirrors by `shell_dist / phys_dist` (with `cabin_has_truck_donor` truck sizing for `BUS`/`GAZELLE`, `±75°` incidence clamping, and `m16\mirrlh.msk` `x = 168` right-edge crop), and automatically nudge A-pillar/frame-occluded mirrors cleanly into the transparent window via a cached 1° `CabinWindowMap` (skipped when manual `[MIRROR_L]`/`[MIRROR_R]` directions are authored).
- **Shared Pass 1.5 / Pass 5.25b Geometry Resolution (`openkor-app`)**: Unify side-mirror 3D quad computation behind a single pure helper used identically by Pass 1.5 frustum culling and Pass 5.25b rendering, while keeping the Pass 1.5 rear-facing RTT world camera at the true exterior vehicle offset (`pm.delta + mounted_off`).
- **Optional CubeMap Mirror Overrides (`openkor-render`, `openkor-app`)**: Extend `CubeMapCabinManifest` (`COMMON/cabs/<Prefix>/cabin_cube.ini`, keeping `schema_version = 1` backward-compatible) with optional `[MIRROR_L]` and `[MIRROR_R]` sections (`yaw_deg`, `pitch_deg`, optional `width`, `height`, `tilt_deg`, `enabled`) parsed via `openkor-formats::ini` over `Vfs`, snapped onto the CubeMap cube shell, and hot-reloaded automatically via existing `Ctrl+F5` / `F11` `[x] АвтоКаб`.
- **Architecture & 4-OS Portability**: 100% pure Rust (`#![forbid(unsafe_code)]`), strictly inside existing `openkor-render` and `openkor-app` crates (zero new dependencies, zero WGSL/shader/SSBO changes, zero simulation/physics/format/Oracle v2 changes, zero platform-specific code — identical across Windows, Linux, macOS, and Android).

## Out of Scope

- Changing `GraphicsPreset::Classic` 2D scissor-rect side-mirror rendering (`m16\mirrL/R.msk`).
- Modifying active 3D `.glb` cabin (`Cabin3dBank`) `MirrorGlassL`/`MirrorGlassR` meshes or `cabin.ini`.
- Adding 3D procedural mirror bracket meshes, new `.msk` assets, or new `openkor.ini` / `TRUCK.INI` keys.
- Altering the Pass 1.5 rear-view RTT camera world placement, mirror FOV, or top rear-view mirror behavior.
- Modifying retail `vehicle.tech`, `CABINES.B3D`, `.pl1`, or `.tr` formats.

## Capabilities

### New Capabilities

_(None — extends existing `rust-render` and `rust-app` capabilities.)_

### Modified Capabilities

- `rust-render`: Optional `[MIRROR_L]` and `[MIRROR_R]` sections in `CubeMapCabinManifest` (`cabin_cube.ini`, backward-compatible with `schema_version = 1`) exposed read-only via `CubeMapCabinBank`.
- `rust-app`: Modern non-`.glb` side-mirror retail `90° -> cab 4:3` projection alignment, cabin-shell depth locking (cylinder `cab_radius` / CubeMap cube face) with angular-size preservation, shared Pass 1.5/5.25b quad resolution, and optional CubeMap `[MIRROR_L]`/`[MIRROR_R]` overrides with hot reload.

## Impact

- **Crates modified**: `crates/openkor-render` (`src/cubemap_cabin.rs`, `src/formats_upload.rs`, `src/lib.rs`), `crates/openkor-app` (`src/live_game/renderer/{mod.rs,passes.rs}`, `src/live_game/tests.rs`), and `docs/DEVIATIONS.md` (`DEV-047` / `DEV-051`).
- **Headless / Simulation / Determinism**: Zero impact on `openkor-math`, `openkor-physics`, `openkor-world`, `openkor-ai`, `openkor-oracle`, `openkor-headless`, saves, or replays.
- **GPU / Android**: Zero new shaders, targets, or SSBOs; Pass 1.5 culling AABB and Pass 5.25b quad stay strictly consistent.
