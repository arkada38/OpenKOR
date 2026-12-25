# Design: Native CubeMap Retail Cabins (`cubemap-retail-cabins`)

## Context

See `proposal.md` for motivation and scope. Existing retail cylinder cabins (`DEV-050`) render via `LiveWorldRenderer::render_cab_interior_pass` inside `CabMsaa` (Desktop SSR) or `SceneHDR` (TBDR/Android), using `ForwardHemi` lighting for all non-`Classic` presets, curved `32×8` rain glass, and per-cabin measured cylinder walls. Inspection of all 28 `*Cab` roots in retail `COMMON/CABINES.B3D` confirmed two structural invariants:
1. Every cabin's direct-descendant cylinder shell (`hypot(x, y) >= cab_radius * 0.75`, stopping at `kind = 18` instances) forms **one single contiguous run** in DFS traversal, strictly between `(Rule, Speed, Tacho, FuelArrow, RadarDetector)` in front and `(Glass, Wipers, DamageFCKey Hood)` behind (reversed to back-to-front painter's order on submit). Note: `Panel` is the separate chase-view mini-panel root, not a `*Cab` child.
2. All 28 cabins span vertical pitches up to `±44.0°` (exceeding a cube's `±35.26°` corner pitch at `yaw = ±45°`), and 10 cabins (`BMWCab`, `DafCab`, `MercedesCab`, `PeterbiltCab`, `InternationalCab`, `ScorpionCab`, etc.) span `±145°` horizontally (exceeding `±135°` on `left`/`right`).

## Goals / Non-Goals

**Goals:**
- Provide a pure-Rust (`#![forbid(unsafe_code)]`), 4-OS (Windows/Linux/macOS/Android), zero-new-shader `CubeMapCabinBank` in `crates/openkor-render` rendering 1–6 standard `90°×90°` perspective CubeMap faces from `COMMON/cabs/<CabPrefix>/` over `Vfs`.
- Preserve 100% of retail animated interior layers (hood damage, 3 wipers, curved `32×8` rain glass, `RadarDetector`, 3 live gauge needles, 900° steering wheel) in exact painter's order with zero `&mut SceneGraph` mutations and bit-exact `openkor-oracle` invariance.
- Support heterogeneous per-face resolutions (keeping Android VRAM compact), seamless `±45°` edge matching, smooth Porter-Duff Over alpha edges (`CabMsaa`-compatible), dynamic night/headlight emissive gating, optional `allow_360`, and unified `Ctrl+F5` / `F11` / `0.5 s` hot reload.
- Provide `tools/cubemap_cab.py` (`extract`, `pack`, `--self-test`) with mathematically crisp vector `ZilCab` gauges locked to exact B3D needle centers and a `±45°` seam audit sheet, and verify a reference HD `ZilCab` CubeMap pack live on Metal.

**Non-Goals:**
- Custom CubeMap cabins, 2D `[GAUGES]` needle placement, or custom `[WIPER]` definitions for non-retail `vehicle_pack` mod vehicles.
- GPU `TextureDimension::Cube` shader variants (2D face quads through `scene_3d.wgsl` reuse existing pipelines, support heterogeneous per-face sizes, and stay within Vulkan 1.1 `<= 2` SSBO limits).
- Modifying retail files or committing retail/generated textures into git.

## Decisions

### 1. Six Standard 90°×90° Axis-Aligned Face Quads via Existing `ForwardHemi` Pipeline
- **Choice:** Render each present face (`Front +Y`, `Right +X`, `Back -Y`, `Left -X`, `Top +Z`, `Bottom -Z`) as a 4-vertex, 2-triangle quad on a cube of `half_extent = cab_radius` centered at `(0, 0, 0)` in cab-local space (`+X` right, `+Y` forward, `+Z` up) through `RenderEngine::draw_3d` inside the active `ForwardHemi` view.
- **Coordinate & Tangent Alignment:** Each face's corners `(TL, TR, BR, BL)` satisfy `dP/du = +screen_right`, `-dP/dv = +screen_up`, and `T × B = inward_normal` toward `(0, 0, 0)`, matching `common_cotangent.wgsl`'s OpenGL `+Y` convention identically on all 6 faces with zero per-face rotation or sign flip.
- **Seamless `±45°` Edges Across Heterogeneous Resolutions:** `tools/cubemap_cab.py pack` evaluates pixel centers `i ∈ 0..W-1` at `s = -1 + 2 * i / (W - 1)` so outer pixel centers lie exactly on the `±45°` cube edges (`±1.0`). At render time, each quad maps UV to `[0.5 / W, 1.0 - 0.5 / W] × [0.5 / H, 1.0 - 0.5 / H]` with `TexAddress::Clamp`, guaranteeing adjacent faces (even `2048` next to `1024` or `512`) sample identical edge colors with zero seam.
- **Why not `TextureDimension::Cube`:** A hardware cubemap forces identical square resolution across all 6 faces (4× more VRAM on `top`/`bottom`/`back` and wastes memory on absent faces) and would require a new WGSL shader + bind group layout. Six quads reuse `scene_3d.wgsl` directly, allocate zero GPU memory for absent faces, and allow `front = 2048²`, `left/right = 1024²`, `top/bottom/back = 512²`.

### 2. Smooth Anti-Aliased Window Edges & Alpha-Weighted Mipmaps (`CabMsaa` + TBDR Safe)
- **Choice:** Inspect each face PNG on upload (clamping/downsampling any face exceeding `engine.adapter_info().max_texture_dimension_2d` for Android/WARP portability): if any pixel has `alpha < 250`, mark `has_alpha = true`, perform 4-pass opaque-RGB edge dilation into transparent texels, build a full alpha-weighted box-filtered mip chain (`Rgba8MipLevel`, preventing shimmer on `2048²` dial markings without black/gray mip halos), and render with `z_enable = false`, `z_write_enable = false`, `cull_mode = CullMode::None`, `alpha_blend_enable = true`, `src_blend = SrcAlpha`, `dst_blend = InvSrcAlpha`, `alpha_test_enable = false`. Opaque faces (`has_alpha == false`) draw with `alpha_blend_enable = false` and standard mipmaps.
- **PSO Warmup:** Extend `enqueue_warmup_tasks` (`crates/openkor-render/src/engine/pipeline.rs`) under `opts.warm_pbr_maps` with `(cull = 0, z_write = false, z_func = Always, blend = None, may_discard = false, shading_mode = 3, has_pbr_maps = true)` so opaque PBR CubeMap faces never hitch on first draw.
- **Why:** `crates/openkor-render/src/engine/pipeline.rs` already maps `SrcAlpha / InvSrcAlpha` to Porter-Duff Over alpha accumulation (`One, OneMinusSrcAlpha`) for premultiplied `CabMsaa` compositing over `scene_hdr`. Thus smooth 8-bit SDF-anti-aliased window borders render seamlessly on both Desktop `CabMsaa` (`4×` MSAA) and Android/TBDR (`1×` MSAA) with zero stair-stepping.

### 3. Manifest Schema (`COMMON/cabs/<CabPrefix>/cabin_cube.ini`) & Precedence
- **Choice:** Discovery probes `COMMON/cabs/<CabPrefix>/front.png` (case-insensitive via `Vfs`). Optional `COMMON/cabs/<CabPrefix>/cabin_cube.ini` (parsed via `openkor_formats::ini::IniDocument`, zero `serde`/`toml`) supports `[CUBEMAP]`:
  - `schema_version = 1` (default `1`; unknown versions log a warning and reject the pack cleanly so retail cylinder renders instead).
  - `allow_360 = false` (only activates wrapped `±180°` look when `back.png` is actually loaded; otherwise standard Hor+ wall clamping remains active).
  - `backlight_gain = 1.4` (clamped `0.0..=8.0`).
  - `roughness = 0.82` (clamped `0.04..=1.0`, fallback when `*_roughness.png` is absent).
- **Precedence & Teardown (non-`Classic`):** `Cabin3dBank` (`.glb`) → `CubeMapCabinBank` (`COMMON/cabs/<CabPrefix>/`) → retail `CABINES.B3D` cylinder (+ loose tile overrides). Call `cubemap_cabin.unload_all(engine)` immediately whenever `classic_mode` is enabled, `cabin_3d` becomes active, or `resolve_player_cab_prefix` returns `None` (preventing stale active flags or leaked GPU textures across vehicle swaps and hot-added `.glb` cabins).
- **`allow_360` Look Limits:** When `cubemap_cabin.allows_360()` (`allow_360 && has_back_face`) is true, disable `clamp_ws` in **both** `LiveGameSession::step_cab_look_yaw` (`session/mod.rs`) and `LiveWorldRenderer::render` (`renderer/mod.rs`), and pass explicit `CabLookLimits` into `cam_feel.set_custom_cab_limits(...)`: `wrap_yaw = true`, `max_yaw_rad = PI`, `eye_offset = Vec3::ZERO`, `max_pitch_up_rad = 60°` if `top.png` is loaded (else retail safe up-pitch), and `max_pitch_down_rad = 60°` if `bottom.png` is loaded (else retail safe down-pitch).

### 4. Exact Painter's-Order Batch Split in `render_cab_interior_pass`
- **Choice:** Remove `#[cfg(test)]` from `CachedRetailCylinderInfo::cab_radius` (falling back to `1.0` if `<= 0.25`) and extend `CachedRetailCylinderInfo` (in `crates/openkor-app/src/live_game/renderer/passes.rs`) with two read-only sets collected during `inspect_retail_cylinder_cabin`:
  - `cylinder_mesh_nodes: BTreeSet<NodeId>`: every `SceneNodeKind::Mesh` child of direct-descendant `VertexGroup` nodes whose vertices satisfy `hypot(x, y) >= cab_radius * 0.75` (stopping at `kind = 18` instances).
  - `front_mesh_nodes: BTreeSet<NodeId>`: every `SceneNodeKind::Mesh` visited *before* the cylinder run in DFS order (`*Rule`, `*Speed`, `*Tacho`, `*FuelArrow`, and pre-cylinder `Instance` targets such as `RadarDetector`).
- Always ensure `self.retail_cylinder_cache` is populated for `cab.cab_root` whenever `!self.classic_mode && (show_rain_glass || self.cubemap_cabin.has_active_cabin())` (covers dry weather, `4:3`, and `allow_360 = true` where `resolve_active_retail_cab_walls` is skipped).
- When `cubemap_cabin.has_active_cabin()` is true:
  1. After `compiled.batches.reverse()`, partition `compiled.batches` into `back_batches` and `front_batches` while filtering out every batch in `cylinder_mesh_nodes`:
     - If at least one cylinder batch survived culling (`first_cyl = Some(idx)`), batches at `< idx` go to `back_batches` and batches at `> idx` (non-cylinder) go to `front_batches`.
     - If **all** cylinder meshes were frustum-culled (`first_cyl = None`, e.g., looking rearward at `180°` under `allow_360 = true`), partition surviving batches via `front_mesh_nodes.contains(node)` (`true` → `front_batches`, `false` → `back_batches`).
  2. Inside the existing `ForwardHemi` view (`begin_forward_hemi_view` … `end_forward_hemi_view`): submit `back_batches` (hood, 3 wipers, curved rain glass) → **always** invoke `cubemap_cabin.render(...)` (1–6 CubeMap faces with `cab_view_4x4`, `proj_4x4`, `dev_vp`, `half_extent = cab_radius`, `backlight_gain`) → submit `front_batches` (`RadarDetector`, 3 live gauge needles, 900° steering wheel).
- **Determinism & Crate DAG:** `CubeMapCabinBank` lives in `openkor-render` (depends only on `openkor-formats`, `openkor-vfs`, `openkor-math`, `log`), uses `BTreeMap`/`BTreeSet` only, zero `unsafe`, and zero headless domain crate changes.

### 5. Hot Reload Integration (`Ctrl+F5` / `F11` / `[x] АвтоКаб`)
- **Choice:** `CubeMapCabinBank` tracks `BTreeMap<String, Option<(u64, i128)>>` (`None` = absent, `Some((size, mtime_nanos))` = present) across watched VFS paths (`cabin_cube.ini` + all 6 faces + their `_normal`/`_roughness`/`_emissive` sidecars) and exposes:
  - `has_changed_on_disk(&self, vfs: &dyn Vfs) -> bool` matching `Cabin3dBank::has_changed_on_disk` (safe no-op for any file reporting `mtime_nanos == 0` as on Android APK assets, while detecting edits, deletions, and newly added files with `mtime_nanos != 0`).
  - Atomic `reload_active(engine, vfs)`: clears negative-cache `missing_prefixes`, decodes/uploads the replacement into a fresh struct before destroying prior GPU textures, and retains the previous active cabin if a mid-write PNG fails to decode.
- Wire `cubemap_cabin` into every existing `cabin_3d` lifecycle hook:
  - `LiveGameSession::step_frame` (`session/mod.rs`, gated by `self.dev_cabin_auto_reload` `[x] АвтоКаб` at `0.5 s` wall-clock interval, triggering `pending_reload_materials = true` so HUD notices and frozen-backdrop refreshes run identically to `.glb` cabins).
  - `LiveWorldRenderer::reload_materials_and_pbr` (`Ctrl+F5` / `F11` `UiAction::DevReloadMaterials`, keeping bare `F5` as retail CB Radio) and the `cab_tag` HUD reload notice in `session/mod.rs`.
  - `clear_gpu_assets`, `Classic` transition teardown, and **both** `GpuLoadStep::WarmupPipelines` and `GpuLoadStep::WarmupGpuScene` in `session/loading.rs`.

### 6. Offline Tool (`tools/cubemap_cab.py`) with Vector `ZilCab` Gauges
- **Choice:** Reuse `tools/b3d_to_glb.py` and `tools/remaster_cab_tiles.py` parsers (PEP 723 script invoked via `uv run --offline tools/cubemap_cab.py ...`):
  - `extract`: renders overlapping flat pinhole views (`Front`, `Console +42°`, `Left`, `Right`, `Top`) plus CAD guide overlays (exact B3D projected gauge centers/circles and straight reference grid).
  - `pack`: works both standalone directly from retail `--game-dir` (or from custom restored flat views via `--views-dir`), inverse-projects each target 90°×90° CubeMap face pixel `(s, t) ∈ [-1, 1]²` into spherical `(yaw, pitch)`, blends contributing views via smooth cosine angular weights, applies `smooth_cutout_alpha` (SDF contour anti-aliasing), optionally overlays **mathematically exact vector `ZilCab` dials** directly on `front.png` (using B3D-projected `SpeedSpace`/`TachoSpace`/`FuelArrowSpace` centers for the 3 live dials + exact measured positions for the 3 static dials, crisp Cyrillic typography `10..150`, `ЗИЛ`, `км/ч`, `0..40`, `1000 об/мин` probing cross-platform Cyrillic TTF fonts with `ImageFont.load_default` fallback, green/red ticks, clean icons, and matching dial-only `front_emissive.png`), generates OpenGL `+Y` `_normal.png`, `_roughness.png`, `_emissive.png`, omits empty faces automatically, and outputs a `±45°` corner-seam audit PNG.

## Risks / Trade-offs

- **[Risk] Corner visibility at `yaw = ±45°`, `pitch = ±35.3°..±44°` if `top.png`/`bottom.png` are omitted** → Mitigation: `tools/cubemap_cab.py pack` automatically projects and writes `top.png`/`bottom.png` (and `back.png` for `±145°` cabins) whenever any non-transparent pixel lands on them, omitting only truly empty faces.
- **[Risk] Vector dial alignment drifting from retail B3D 3D needle hubs** → Mitigation: `tools/cubemap_cab.py` derives the 3 live dial centers (`Speed`, `Tacho`, `Fuel`) directly by pinhole-projecting `ZilSpeedSpace`, `ZilTachoSpace`, and `ZilFuelArrowSpace` from `COMMON/CABINES.B3D` and asserts `< 0.5 px` accuracy in `--self-test`.
- **[Risk] Rearward look under `allow_360 = true` capturing/uploading `glass_env.txr` while facing backward** → Mitigation: `LiveWorldRenderer::render` (`renderer/mod.rs:2545`) already guards `glass_env.txr` unconditionally via `wrap_angle_pi(self.effective_cab_look_yaw()).abs() <= 0.75 && self.cam_feel.cab_mouse_pitch.abs() <= 0.45`, which automatically protects `allow_360` CubeMap cabins too.
- **[Risk] `DevReloadMaterials` or `Classic` toggle leaking GPU textures** → Mitigation: `CubeMapCabinBank::unload_all` and atomic `reload_active` explicitly destroy every old `TextureId` before replacing state; verified via unit tests asserting `active_texture_count() == 0` after teardown and unchanged count across reload.
