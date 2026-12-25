# Proposal: Native CubeMap Retail Cabins (`cubemap-retail-cabins`)

## Why

Retail *Hard Truck 2* (`v8.0`) truck and car cabins (`COMMON/CABINES.B3D`) bake the interior onto a low-resolution cylinder cut into 12–30 irregular, multi-island, 90°-rotated UV tiles. Unwrapping that cylinder into a rectangular `(theta, z)` panorama bends straight 3D window seals, pillars, and dashboard edges into sinusoids and stretches lower areas like the passenger armrest—causing both AI restoration tools and human artists to introduce wavy window trims, distorted circular gauges, and seams. Projecting the eye-centered interior onto standard 90°×90° perspective CubeMap faces (`front`, `left`, `right`, `top`, `bottom`, `back`) keeps every 3D straight line mathematically straight, keeps gauges perfectly circular, and eliminates tile-seam artifacts while preserving all 4-OS portability (Windows, Linux, macOS, Android) in 100% pure Rust (`#![forbid(unsafe_code)]`).

## What Changes

- **Pure-Rust `CubeMapCabinBank` in `crates/openkor-render`:**
  - Discovers and loads optional per-cabin CubeMap overrides at `COMMON/cabs/<CabPrefix>/` via `Vfs` (`front.png`, `left.png`, `right.png`, `top.png`, optional `bottom.png`, optional `back.png`, optional `*_normal.png`, `*_roughness.png`, `*_emissive.png`, and optional `cabin_cube.ini` parsed via `openkor_formats::ini`).
  - Supports heterogeneous per-face resolutions (e.g., `front.png` at `2048×2048`, `left/right` at `1024×1024`, `top/bottom/back` at `512×512`) and skips absent/empty faces so mobile Android VRAM stays compact.
  - Renders present faces as 1–6 depth-disabled (`z_enable = false`) quads on a `half_extent = cab_radius` cube using the existing `ForwardHemi` PBR pipeline (`scene_3d.wgsl`) with `TexAddress::Clamp`, half-texel inset UVs (seamless `±45°` edges), alpha-weighted mipmaps, smooth Porter-Duff Over alpha blending on cutout faces (`CabMsaa` and TBDR safe), and dynamic `emissive_gain_override` / `backlight_gain` scaling with zero new WGSL shaders or SSBOs.
  - Tracks `VfsMetadata` `(size: u64, mtime_nanos: i128)` across all loaded/watched files (`BTreeMap<String, Option<(u64, i128)>>`) via `has_changed_on_disk` (safe no-op on `mtime_nanos == 0`), supports atomic `reload_active` (retaining prior textures on mid-write corrupt PNGs) and full GPU teardown on `Classic` or vehicle change, and clamps oversized faces to `adapter_info().max_texture_dimension_2d`.
- **Live Wiring & Hot Reload in `crates/openkor-app`:**
  - Precedence in non-`Classic` modes: (1) opt-in 3D `.glb` cabin (`Cabin3dBank`), (2) `COMMON/cabs/<CabPrefix>/` `CubeMapCabinBank`, (3) retail `CABINES.B3D` cylinder + loose tile overrides, (4) `Classic` preset always bypasses CubeMap and restores untouched retail 1:1.
  - Extends `CachedRetailCylinderInfo` with read-only `cylinder_mesh_nodes: BTreeSet<NodeId>` and `front_mesh_nodes: BTreeSet<NodeId>` (making `cab_radius` non-test) so `LiveWorldRenderer::render_cab_interior_pass` partitions `compiled.batches` cleanly into `(back: hood + wipers + curved rain glass)` → `CubeMapCabinBank::render` → `(front: RadarDetector + 3 live animated needles + 900° steering wheel)` in exact retail painter's order even when rearward look frustum-culls all retail cylinder meshes.
  - Supports optional `allow_360 = true` in `cabin_cube.ini` (when `back.png` is present) to unlock wrapped `±180°` yaw and presence-aware pitch limits across both `LiveWorldRenderer` and `step_cab_look_yaw`, while keeping Hor+ widescreen wall clamping when `allow_360` is `false`.
  - Wires `CubeMapCabinBank` into the unified `Ctrl+F5` / `F11` (`UiAction::DevReloadMaterials`) and `F11` `[x] АвтоКаб` (`0.5 s` `LiveGameSession::step_frame` auto-reload) pipeline (preserving bare `F5` as retail CB Radio) and into `WarmupPipelines` / `WarmupGpuScene` / `clear_gpu_assets` while keeping `openkor-oracle` bit-exact.
  - Records `DEV-051` in `docs/DEVIATIONS.md`.
- **Offline CubeMap Extraction, Vector ZIL Gauges & Seam-Free Packing Tool (`tools/cubemap_cab.py`):**
  - `extract`: projects any of the 28 retail `COMMON/CABINES.B3D` cabins into flat overlapping pinhole views (`Front`, `Console +42°`, `Left`, `Right`, `Top`) + CAD guide overlays (exact B3D gauge centers/circles and straight window guides).
  - `pack`: blends restored flat views in angular space onto the 4–6 standard `90°×90°` CubeMap faces (`front/left/right/top/bottom/back`), runs smooth SDF alpha anti-aliasing, composites **mathematically crisp vector gauges for `ZilCab`** (perfect circles, exact B3D centers, razor-sharp Cyrillic numerals `10..150`, `«ЗИЛ»`, `км/ч`, `0..40`, `1000 об/мин`, green/red ticks, and all 4 secondary dials), generates OpenGL `+Y` `_normal`, `_roughness`, and dial-only `_emissive` maps, and emits a `±45°` corner-seam audit contact sheet.
  - Generates a reference `ZilCab` CubeMap mod pack outside git and verifies live Metal screenshots.

## Out of Scope

- Custom CubeMap cabins, `[GAUGES]` 2D needle definitions, or custom `[WIPER]` definitions for non-retail `vehicle_pack` mod vehicles (deferred to a future phase; this change targets the 28 retail `CABINES.B3D` cabins only).
- Modifying retail `.b3d`, `.res`, `.txr`, `TRUCK.INI`, or committing any retail/generated textures to git.
- Adding `serde`/`toml` or new WGSL shaders / storage buffers.
- Changing simulation physics, camera interpolation semantics, or `openkor-oracle` outputs.

## Capabilities

### New Capabilities
*(None — extends existing `rust-render` and `rust-app` specifications.)*

### Modified Capabilities
- `rust-render`: Add `CubeMapCabinBank` (`COMMON/cabs/<CabPrefix>/` discovery, heterogeneous 4–6 face upload with alpha-weighted mipmaps and PBR sidecars, seamless half-texel-inset quad rendering under `ForwardHemi`/`CabMsaa`, backlight emissive gating, and leak-free hot reload).
- `rust-app`: Wire `CubeMapCabinBank` into `LiveWorldRenderer` painter's-order split (preserving retail hood, wipers, curved glass, `RadarDetector`, live needles, and steering wheel), optional `allow_360` look limits, unified `Ctrl+F5`/`F11`/`АвтоКаб` hot reload, `WarmupPipelines`/`WarmupGpuScene`, `Classic` teardown, Oracle v2 parity, and `tools/cubemap_cab.py` (with vector ZIL dials and `±45°` seam audit).

## Impact

- **Crates:** `crates/openkor-render` (new `src/cubemap_cabin.rs`, re-exports in `src/lib.rs`), `crates/openkor-app` (`src/live_game/renderer/{mod.rs,passes.rs}`, `src/live_game/session/{mod.rs,loading.rs,ui_actions.rs}`, `src/live_game/tests.rs`).
- **Tools & Docs:** new `tools/cubemap_cab.py`, `docs/DEVIATIONS.md` (`DEV-051`).
- **Portability & Safety:** 100% pure Rust (`#![forbid(unsafe_code)]`), `Vfs`-only I/O, `BTreeMap`/`BTreeSet` determinism, zero new WGSL shaders or SSBOs, Vulkan 1.1 / Metal / DX12 / Android compatible.
