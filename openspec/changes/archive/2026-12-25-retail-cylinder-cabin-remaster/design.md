# Design

## Context

See `proposal.md` for motivation and scope. Retail *Hard Truck 2* (`v8.0`) defines **28** interior cabins in `COMMON/CABINES.B3D` + `COMMON/CABINES.RES` (15 trucks/vans + 13 cars/SUVs): an open cylindrical shell (`R = 1.750`, arc `±118.0°` on `ZilCab`; narrowest cabins `GazelCab..MackCab` span `±115.7°`) mapped across multi-island UV atlases (`CabZil_00..28`, including 90°-rotated islands and shared gauge-needle UV islands inside `CabZil_14.txr`), combined with flat 4-vertex cards for `*Rule`, `*Speed`/`*Tacho`/`*FuelArrow`, `Wiper0..2`, and `RadarDetector`, plus a paint-matched 3D hood (`*Capot`) and a single giant flat 4-vertex rain sheet (`Glass`, `Glass2`, `Glass2B`, `Glass3`, `GazelleGlass`, or `StrmGlass`) placed via `{prefix}GlassSpace`.

OpenKOR already provides:
- Loose PNG albedo overrides (`DEV-046`) and PBR sidecars (`_normal`, `_roughness`, `_metallic`, `_emissive`, `DEV-042`) in `SceneAssetBank` (`crates/openkor-render/src/formats_upload.rs`), resolving `COMMON/txr/<stem>.png` via case-insensitive `Vfs` with automatic `Classic` bypass and `Ctrl+F5` / `F11` hot reload.
- True 3D fixed-meter RTT side mirrors (`Pass 5.25b`, `DEV-047`) behind retail cylinder A-pillars.
- Hor+ aspect-aware safe mouse-look bounds (`cab_safe_look_bounds` in `crates/openkor-app/src/live_game/config.rs`).

## Goals / Non-Goals

**Goals:**
- Curve the protruding flat retail `Glass` quad onto a smooth `32×8` cylinder at `cab_radius * 1.02` in Modern modes across all 28 retail cabins without mutating `&SceneGraph`, preserving both `uv0` raindrop/wiper alpha and per-frame `env_kind == 3` refraction `uv1` (`glass_env.txr`).
- Clamp discrete keyboard side-look (`Q`/`E`) and combined `slewed_discrete_yaw + free_yaw` against each cabin's measured cylinder angular arc on Hor+ widescreen (`aspect > 1.34`) without double-yaw stacking or `Cab_EyeFrame` subtraction bugs.
- Gate retail sidecar `*_emissive.png` gauge backlighting cleanly by time-of-day and player headlights across **all** non-`Classic` presets (including `Custom` with `clustered_lighting = false`), paired with an unconditional warm night interior fill light within `ForwardHemi`'s 16-light cap.
- Deliver a deterministic offline barycentric Python pipeline (`tools/remaster_cab_tiles.py`) that handles multi-island / 90°-rotated UV atlases and preserves non-cylinder regions (gauge needles, steering wheels) when stitching, remastering, and re-slicing any of the 28 retail cabins.

**Non-Goals:**
- Mutating `SceneGraph` vertex buffers or changing `openkor-scene` compilation outputs (all overrides happen strictly via `SceneOverrides` and submission/pass-level batch replacement).
- Modifying headless simulation crates (`openkor-world`, `openkor-physics`, `openkor-ai`, `openkor-oracle`) or altering `openkor.ini` / `TRUCK.INI` / `.pl1` / `.tr`.
- Introducing runtime AI upscaling, native C/C++ libraries, or `unsafe` code.

## Decisions

### 1. Read-Only Curved Rain Glass (`32×8` Cylinder) with Live `env_kind == 3` Refraction `uv1`
- **Decision**: Implement pure-Rust `CachedCylinderGlass` + `build_curved_cylinder_glass(...)` and `eval_curved_glass_batch(...)` in `crates/openkor-render/src/scene_submit.rs`, cached per `cab_root: NodeId` inside `LiveWorldRenderer` (`BTreeMap<NodeId, Option<CachedRetailCylinderInfo>>`, invalidated on cluster unload/reload).
- **Exact Topology & Math (verified against all 28 cabins in `COMMON/CABINES.B3D` and `openkor-scene`)**:
  1. **Direct-descendant cylinder measurement**: Walk ONLY direct descendant `VertexGroup1`/`VertexGroup2` nodes of `cab_root` (stopping at `Instance` links so `*Capot` hoods at 3–4 m and `Glass` are excluded!). Record:
     - `cab_radius = max(hypot(v.x, v.y))` (`1.750` on `ZilCab`);
     - `left_wall_rad = max_v(atan2(-v.x, v.y))` and `right_wall_rad = max_v(atan2(v.x, v.y))` over vertices with `hypot(v.x, v.y) >= 0.75 * cab_radius` (giving exact measured cylinder arcs: `±118.0°` on `ZilCab`, `±115.7°` on `GazelCab..MackCab`, `±135°..±145°` on wide cabins).
  2. **Glass node & `GlassSpace` discovery**: Locate `{prefix}GlassSpace` (`NodeKind::Transform`) and traverse the `Instance` link referencing it under `cab_root` (supporting all 6 retail glass targets: `Glass`, `Glass2`, `Glass2B`, `Glass3`, `GazelleGlass`, `StrmGlass`) to find its 4-vertex `VertexGroup` and unnamed `kind=8` polygon child (`glass_mesh_node: NodeId`).
  3. **Row-vector `Mat3x4` degenerate axis recovery**: In `openkor_math::Mat3x4`, rows are `right = m[0..3]`, `front = m[3..6]`, `up = m[6..9]`, `trans = m[9..12]`. Copy `glass_to_cab` from `{prefix}GlassSpace`. If `|det3(glass_to_cab)| <= 1e-6` (confirmed on `ZilGlassSpace`, `DafGlassSpace`, `GazelGlassSpace` where `m[3..6] == [0, 0, 0]`), restore row 1 `front = up.cross(right).normalized()` (yielding right-handed `det > 0`), then invert via `Mat3x4::inverse()` (`cab_to_glass`).
  4. **32×8 cylinder projection (cached once per `cab_root`)**: Order the 4 quad vertices into UV rectangle corners `(u0,v0), (u1,v0), (u0,v1), (u1,v1)`. Sample `a in 0..=32`, `b in 0..=8`:
     - `plane = bilerp(corners, a, b)` in glass-local space;
     - `cab = glass_to_cab.transform_point(plane)`;
     - `range = hypot(cab.x, cab.y)` (require `range > 0.01`);
     - `cyl_cab = cab * (cab_radius * 1.02 / range)`;
     - `pos_local = cab_to_glass.transform_point(cyl_cab)`;
     - Store `(pos_local, cyl_cab, normal, uv0 = [lerp(u0, u1, a), lerp(v0, v1, b)])` and triangle indices `(c00, c01, c11, c00, c11, c10)` (matching retail 1-sided fan winding).
  5. **Per-frame submission & live `env_kind == 3` refraction `uv1`**:
     - Before `collect_visible_interpolated_with_overrides`, override `cab_ov.set_matrix(graph, glass_space_node, restored_glass_to_cab)` so visibility culling and `batch.world_mat` are non-degenerate.
     - After `compile_scene_draws_with_overrides`, find the compiled batch with `batch.node == Some(cached.glass_mesh_node)`. Build the 297 `SceneVertex3D` vertices from the cache, computing **`uv1` per frame** via `openkor-scene`'s exact `env_kind == 3` refraction formula (`p = cyl_cab.transform_point(&(cab_view_mat * proj_mat))`, `u1 = p.x * (1.0 / 7.0) + 0.5`, `v1 = 0.6 - p.z * 0.25`) so `glass_env.txr` refraction tracks head turns and raindrop distortion identically to retail!
     - Replace `batch.geometry` with `SceneBatchGeometry::Dynamic { vertices, indices }` (preserving `batch.material`, `batch.fog_ambient`, `batch.world_mat`, and `compiled.batches.reverse()` painter's order).
- **Why over baking `uv1 = (plane.x, plane.y)`**: In OpenKOR, Stage 0 (`uv0`) carries `glass.txr` (raindrops + wipers) while Stage 1 (`uv1`) carries camera-dependent `glass_env.txr` refraction. Baking `plane.y == 0` would collapse refraction to a single scanline.

### 2. Per-Pass `FrameRenderParams::emissive_gain_override`, Unconditional Modern `ForwardHemi`, and Night Interior Fill
- **Decision**:
  1. Add `pub emissive_gain_override: Option<f32>` (default `None`) to `FrameRenderParams` in `crates/openkor-render/src/scene_submit.rs`. Inside `build_batch_draw_state`, when `Some(gain)` is set and `(st.pbr_maps.mask & PBR_MAP_EMISSIVE) != 0`:
     - If `gain <= 1e-4`: clear `st.pbr_maps.mask &= !PBR_MAP_EMISSIVE` (preventing `scene_3d.wgsl` from mapping `0.0 -> 1.0`).
     - Else: set `st.semantic_material.emissive_gain = gain.clamp(1e-3, 8.0)`.
     - (`Draw3DGroupKey` already hashes both `pbr_maps` and `semantic_material.emissive_gain`, so batching/instancing stays sound.)
  2. In `LiveWorldRenderer::render_cab_interior_pass`, enter `engine.begin_forward_hemi_view(...)` **unconditionally** whenever `!self.classic_mode` (even when `clustered.is_none()`, e.g., `Custom` preset with `clustered_lighting = false`, reusing the same non-clustered hemisphere + directional fallback already proven in `render_glb_cab_interior_pass:3538-3560`). Without this, `pbr_sidecars_active()` / `pbr_eligible` would evaluate `false` under `Custom`.
  3. Share one helper `compute_cab_backlight_intensity(weather_hour: f32, headlight_mode: i32) -> f32` between `render_glb_cab_interior_pass` and `render_cab_interior_pass` (`1.0` when `headlight_mode > 0`, else `((0.85 - k) / 0.55).clamp(0.0, 1.0)`), passing `emissive_gain_override: Some(backlight * 1.4)` in `cab_params`.
  4. When `backlight > 1e-3`, append a subtle warm cab-local point light (`position = [0.0, 0.25, 0.55]`, `range = 2.8`, `diffuse = [1.0, 0.88, 0.72] * (0.20 * backlight)`, `shadow_slot = -1`) unconditionally up to `ForwardHemi`'s 16-light cap (`cab_locals.len() < 16`, never `< 4`) so passing 4 streetlamps never blinks off the interior fill.

### 3. Per-Cabin Measured Hor+ Widescreen Neck-Yaw Clamping (No Double-Yaw, No `Cab_EyeFrame` Bug)
- **Decision**:
  1. Add `cab_safe_look_bounds_for_walls(xpyramid: f32, aspect: f32, left_wall_rad: f32, right_wall_rad: f32) -> (f32, f32, f32, f32)` in `crates/openkor-app/src/live_game/config.rs` (keeping `cab_safe_look_bounds` delegating with `88°/96°` fallback). For a retail cylinder cabin with measured cylinder arc `(left_arc, right_arc)`, pass `(left_arc - 3°)` and `(right_arc - 3°)` clamped into `[80°, 150°]` (so `ZilCab` `118° - 3° = 115°` yields `max_left_yaw ≈ 68.1°` at `16:9`, comfortable and 100% void-free!).
  2. Add `discrete_cab_look_yaw_clamped(look_dir: i32, xpyramid: f32, aspect: f32, walls: Option<(f32, f32)>, clamp_widescreen: bool) -> f32`: returns exact retail `discrete_cab_look_yaw(look_dir)` when `!clamp_widescreen || aspect <= 1.34`, and clamps to `[min_yaw, max_yaw]` otherwise. `LiveGameSession::step_cab_look_yaw` (`session/mod.rs`) slews `renderer.cab_look_yaw` toward this clamped target on Hor+ widescreen retail cylinder cabins.
  3. **Critical `Cab_EyeFrame` subtraction + combined clamp**:
     - `host.world`'s `Cab_EyeFrame` ALREADY rotates `base_cam` by the **unclamped** `retail_target_yaw = discrete_cab_look_yaw(look_dir_1396)`.
     - `renderer/mod.rs` MUST ALWAYS subtract the **unclamped** `retail_target_yaw` — NEVER the clamped target!
     - Update `CameraFeelState::cab_local_head_matrix_with_limits(slewed_discrete_yaw, retail_target_yaw, xpyramid, aspect, walls, clamp_combined)` so when `clamp_combined == true` (`!classic_mode && !cabin_3d.has_active_cabin() && aspect > 1.34`):
       ```text
       eff_yaw = (slewed_discrete_yaw + free_yaw).clamp(min_yaw, max_yaw)
       head_delta_yaw = eff_yaw - retail_target_yaw
       ```
       This eliminates double-yaw stacking (`discrete + mouse` can never exceed `[min_yaw, max_yaw]`) AND cleanly cancels `Cab_EyeFrame`'s baked `±90°`!
     - Apply the exact same `eff_yaw` clamp inside `LiveWorldRenderer::effective_cab_look_yaw()` so `should_show_top_mirror`, `looking_forward_for_rain`, and `retail_side_mirror_rects` stay 100% synchronized with the rendered camera.

### 4. Offline Barycentric Tile Remaster Pipeline (`tools/remaster_cab_tiles.py`)
- **Decision**: Build a deterministic pure-Python script (`uv run python tools/remaster_cab_tiles.py`, reusing `tools/b3d_to_glb.py`'s `parse_b3d`, `parse_scene_res`, and `decode_txr_rgba8(raw)` plus `Pillow` + `numpy` via `uv`) with `stitch`, `remaster`, `slice`, and `--self-test`:
  1. **Per-triangle barycentric affine UV ↔ `(theta, z)` rasterization (`stitch` & `slice`)**:
     - Parses every direct cylinder mesh triangle of `--cabin <Name>` from `COMMON/CABINES.B3D`, computing each triangle vertex's `(theta = atan2(x, y), z)` and `(u, v)` in its assigned `.txr` atlas.
     - Automatically handles arbitrary multi-island UV atlases AND 90°-rotated strips (such as `CabZil_14.txr`'s left A-pillar where `u ↔ z, v ↔ theta`) with zero manual per-tile layout tables!
     - Tracks a per-tile pixel coverage mask (`cylinder_mask`) recording every texel covered by cylinder triangles.
  2. **Non-cylinder UV island preservation**:
     - Any texel outside `cylinder_mask` (such as `ZilSpeed`, `ZilTacho`, and `ZilFuelArrow` needle rectangles at `u=0..0.50, v=0.50..0.59` in `CabZil_14.txr`, plus standalone `*Rule` steering wheel textures) is directly 4× upscaled (edge-preserving + alpha-dilated) from its original `.txr` and composited back into the output `COMMON/txr/<stem>.png` so **zero** needles, switches, or wheels are ever lost or warped!
  3. **Structure-preserving 4× HD remaster (`remaster`)**:
     - Operates on the continuous stitched cylindrical panorama (eliminating seams across adjacent `CabZil_*` borders!): 16-bit RGB565/ARGB4444 quantization de-banding, multi-scale Lanczos + unsharp edge preservation (preserving 100% of retail switches, numbers, and proportions — zero generative hallucination!), subtle material-aware micro-grain, strict alpha-window mask locking with 2-pass RGB edge dilation (zero dark halos around cutout windows), and barycentric slicing back into exact `COMMON/txr/<stem>.png`.
  4. **Grounded PBR sidecars**:
     - `*_normal.png`: subtle Sobel/Scharr relief normal map derived from panorama luminance gradients (masked off across transparent alpha cutouts and needle/dial flats), sliced via the same barycentric mapping (with tangent-frame rotation for 90°-rotated UV islands!).
     - `*_roughness.png`: grounded 2001 matte/satin roughness (`0.72–0.88` vinyl/dash/headliner, `0.45–0.60` painted trim, never glossy mirror plastic).
     - `*_emissive.png`: strictly restricted to B3D gauge cluster bounds (`*SpeedSpace`/`*TachoSpace`/`*FuelArrowSpace` projections + dash switch panel bounds) using luminance/color thresholding on dial scales & indicator legends, plus needle highlights in non-cylinder needle zones — zero glow on bare plastic or steering column.

### 5. Architectural Invariants Verification
- **Crate DAG**: Only `openkor-render` and `openkor-app` are modified; zero new dependencies; zero headless domain crate changes (`openkor-world`, `openkor-physics`, `openkor-ai`, `openkor-oracle` untouched).
- **`#![forbid(unsafe_code)]`**: 100% pure safe Rust across all 17 forbidden crates; verified by `tools/rust_audit.py`.
- **Determinism**: Uses `BTreeMap` for per-`cab_root` cylinder caches; zero `HashMap`/`HashSet` iteration; zero PRNG or simulation state mutation; Oracle v2 stays bit-exact.
- **4-OS Portability**: Pure-Rust `297`-vertex curved glass + existing `SceneSubmitter` / `ForwardHemi` pipelines (`<= 2` SSBOs/stage, `0` storage textures, `0` extra passes) run identically across Windows (DX12/Vulkan), Linux (Vulkan), macOS (Metal), and Android (Vulkan 1.1).

## Risks / Trade-offs

- **[Risk] 90°-rotated UV islands in `*_normal.png`** (e.g., `CabZil_14` left A-pillar) invert or swap tangent-space `(X, Y)` relief if sliced naively → **Mitigation**: Transform panorama normal `(nx, ny)` through each triangle's 2×2 Jacobian of `UV ↔ (theta, z)` during barycentric slicing (normalizing `(nx, ny, nz)` per pixel) so lighting relief aligns identically across rotated and unrotated islands.
- **[Risk] Some of the 28 retail cabins may have subtle glass-space quirks (`PatrolGlassSpace` non-orthonormal `det = 1.4152`, 6 distinct glass model names)** → **Mitigation**: Use full affine `Mat3x4::inverse()` (already verified non-singular for all 28 cabins after row-1 restoration), match the unnamed `kind=8` glass polygon child dynamically per `cab_root`, and assert all 28 retail cabins pass curved-glass construction in a retail unit test.
- **[Risk] Semi-transparent ARGB4444 alpha borders on `CabZil_*` tiles suppress GPU mipmaps in `formats_upload.rs` when `has_alpha == true`** → **Mitigation**: Keep clean binary-or-feathered alpha strictly around genuine window cutouts (preserving `has_alpha` on windowed tiles and full `alpha == 255` on opaque lower-dash tiles `CabZil_03/04/05` so opaque dash tiles keep full GPU mipmaps), and visually verify zero shimmering or dark fringes in 1280×720 Metal renders.
- **[Risk] Automated `_emissive.png` dial masking could highlight bright trim outside gauges** → **Mitigation**: Restrict emissive extraction strictly to B3D gauge/dash angular bounds and visually audit `23:00` night Metal screenshots of `ZilCab` (headlights ON and OFF).
