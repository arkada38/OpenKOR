# Proposal

## Why

Original *Hard Truck 2: King of the Road* (`v8.0`) cabins in `COMMON/CABINES.B3D` achieve their grounded depth and atmosphere from pre-rendered high-detail 3ds Max cylinder panoramas baked onto an open cylindrical shell (`R = 1.750` on `ZilCab`) paired with crisp retail switches, animated needles, 3 wipers, and paint-matched hoods. Attempting to replace retail or mod cabins with low-poly amateur 3D interiors loses the authentic 2001 feel, whereas upgrading the native retail cylinder path properly — fixing the protruding flat `6.82 m` rain `Glass` quad, preventing Hor+ widescreen discrete and combined side-look from exposing the open rear of each cabin's cylinder, gating night-only `*_emissive.png` gauge backlighting on retail tiles across all non-`Classic` presets, and providing a seam-free barycentric tile remaster pipeline starting with `ZilCab` — delivers a faithful, high-definition remaster that preserves 100% of the original spirit and works across all 28 retail cabins.

## What Changes

- **Curved Cylinder Rain Glass (`InitCylinderGlass` parity, `DEV-050`)**: In non-`Classic` presets, replace the raw 4-vertex flat retail `Glass` quad (which protrudes far beyond `R = 1.750` and clips A-pillars on `16:9` / `21:9` screens across all 28 retail cabins and 6 glass models) at render-submission time with a read-only `32×8` curved cylindrical mesh projected from the driver's eye onto `cab_radius * 1.02`, restoring degenerate zero-`front` (`Mat3x4` row 1 `m[3..6]`) `*GlassSpace` matrices (Zil, Daf, Gazelle), preserving UV0 droplets, and evaluating per-frame `env_kind == 3` refraction `uv1` for `glass_env.txr`.
- **Per-Cabin Measured Widescreen-Safe Neck Clamping**: Measure each retail cabin's actual cylinder angular arc read-only from its direct `VertexGroup` descendants (with a `~3°` safety margin, e.g., `~115°` on `ZilCab` → `~68°` natural glance on `16:9`) and clamp discrete keyboard side-look targets (`±90°`) AND combined `slewed_discrete_yaw + free_yaw` inside those bounds on Hor+ widescreen (`aspect > 1.34`) while always subtracting `Cab_EyeFrame`'s unclamped retail yaw (preserving `4:3`, `Classic`, and 360° `.glb` cabins unchanged).
- **Night-Gated Retail Cabin Emissive Backlighting & Unconditional `ForwardHemi`**: Add an optional `emissive_gain_override: Option<f32>` to `FrameRenderParams` so `SceneSubmitter` clears `PBR_MAP_EMISSIVE` cleanly in daylight (`<= 1e-4`) and scales retail sidecar `COMMON/txr/<stem>_emissive.png` maps smoothly at dusk/night or when headlights are on. Enter `begin_forward_hemi_view` unconditionally in `render_cab_interior_pass` for all non-`Classic` presets (including `Custom` with `clustered_lighting = false`) and append a subtle warm night interior fill light up to `ForwardHemi`'s 16-light budget.
- **Seam-Free Barycentric Retail Cabin Tile Remaster Tool (`tools/remaster_cab_tiles.py`) & Reference ZIL Pack**: Add a pure-Python offline authoring tool (`uv run python tools/remaster_cab_tiles.py`) that parses `COMMON/CABINES.B3D` + `COMMON/CABINES.RES` from `--game-dir`, stitches any of the 28 retail cabins' multi-island / 90°-rotated UV atlases via per-triangle barycentric affine rasterization into a continuous cylindrical panorama, applies faithful 4× structure-preserving remastering without altering retail switch geometry, composites preserved non-cylinder UV regions (e.g., gauge needles in `CabZil_14` and `*Rule` steering wheels), and emits seam-free `COMMON/txr/<stem>.png` + grounded PBR sidecars (`_normal.png`, `_roughness.png`, `_emissive.png`) ready for OpenKOR's existing `DEV-046` + `DEV-042` loaders.
- **Local Test Mod Pack Housekeeping**: Remove the 5 amateur low-poly `cabin.glb`/`cabin.ini` overrides from the user's external test `vehicle_pack` mod so those vehicles cleanly inherit authentic retail cabins.

## Architecture, Pure-Rust Fit & 4-OS Portability

- All runtime engine changes live exclusively inside `crates/openkor-render` and `crates/openkor-app` under strict `#![forbid(unsafe_code)]`, zero `unsafe`, zero new crate dependencies, zero `serde`/`toml`, and zero mutations to `&SceneGraph` or headless crates (`openkor-world`, `openkor-physics`, `openkor-ai`, `openkor-oracle` remain untouched and bit-exact invariant).
- Curved cylinder rain glass (`32×8` = 297 vertices / 512 triangles) and `emissive_gain_override` run through existing `RenderEngine` / `SceneSubmitter` pipelines with `0` extra GPU shaders, `0` extra SSBOs (`<= 2` SSBOs/stage preserved), and `0` extra render passes, ensuring identical behavior and performance across **Windows (DX12/Vulkan)**, **Linux (Vulkan)**, **macOS (Metal)**, and **Android (Vulkan 1.1)**.
- `GraphicsPreset::Classic` bypasses all new remaster behaviors (curved glass, loose HD albedo/PBR sidecars, emissive backlighting, widescreen neck clamping, and Modern 3D mirrors), preserving 100% original `v8.0` rendering.

## Out of Scope

- Replacing the 28 retail cabins with hand-modeled full 3D `.glb` meshes or baking brand-new 3D scenes in Blender Cycles (the existing `Cabin3dBank` `.glb` path remains intact for future simulator-grade 3D mods, but is not used for the retail cabin remaster).
- Closing the unmodeled rear arc behind the driver with AI-invented sleeper walls/beds in retail `CABINES.B3D` meshes.
- Committing any copyrighted retail textures, `.res`/`.b3d` files, or generated HD texture packs into the OpenKOR git repository.
- Modifying `TRUCK.INI`, `openkor.ini` schema, `.pl1` saves, `.tr` replays, or multiplayer protocols.

## Capabilities

### New Capabilities

### Modified Capabilities
- `rust-render`: Add optional per-pass `emissive_gain_override` gating for sidecar PBR emissive maps in `SceneSubmitter` and a read-only curved cylindrical rain-glass builder (`32×8` at `cab_radius * 1.02` with `Mat3x4` row-1 `GlassSpace` recovery and per-frame `env_kind == 3` refraction `uv1`) for retail `CABINES.B3D` cabins.
- `rust-app`: Add per-cabin measured Hor+ widescreen-safe discrete & combined neck-yaw clamping for retail cylinder cabins, wire curved cylinder rain glass, unconditional Modern `ForwardHemi`, and headlight/night-gated retail cabin emissive backlighting + warm interior fill in `LiveWorldRenderer` (bypassed in `Classic`, Oracle v2 invariant), and add offline barycentric tile remaster tooling (`tools/remaster_cab_tiles.py`).

## Impact

- **Affected Crates & Files**:
  - `crates/openkor-render/src/scene_submit.rs` (`FrameRenderParams::emissive_gain_override`, curved `32×8` cylinder rain-glass geometry builder + per-frame `env_kind == 3` `uv1` evaluator)
  - `crates/openkor-app/src/live_game/config.rs` (per-cabin arc-aware `cab_safe_look_bounds_for_walls`, widescreen discrete & combined yaw clamping in `cab_local_head_matrix`)
  - `crates/openkor-app/src/live_game/session/mod.rs` (`step_cab_look_yaw` clamping discrete target on Hor+ widescreen retail cylinder cabins)
  - `crates/openkor-app/src/live_game/renderer/{mod.rs,passes.rs}` (per-`cab_root` read-only cylinder arc & curved glass cache, unconditional Modern `ForwardHemi`, shared `compute_cab_backlight_intensity`, warm night fill light up to 16-light budget, consistent `effective_cab_look_yaw`)
  - `crates/openkor-app/src/live_game/tests.rs` & `crates/openkor-render/src/scene_submit.rs` (unit + offscreen GPU tests covering all 28 retail cabins, `env_kind == 3` refraction, emissive day/night gating, `Custom` preset PBR, widescreen combined clamp, `Classic` bypass, and Oracle v2 invariance)
  - `tools/remaster_cab_tiles.py` (offline barycentric stitch/remaster/slice + non-cylinder island preservation + grounded PBR sidecars)
  - `docs/DEVIATIONS.md` (`DEV-050`)
