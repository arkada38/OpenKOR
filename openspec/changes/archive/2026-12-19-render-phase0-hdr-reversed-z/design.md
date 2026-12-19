# Design: Phase 0 — Modern Backend Baseline, Reversed-Z & HDR/LDR Target Boundary

## Context

See `proposal.md` for motivation and scope.

Currently `crates/openkor-render` initializes `wgpu 31` with `wgpu::Limits::downlevel_webgl2_defaults()` and an Android Vulkan→GLES3 fallback (`engine/mod.rs:317-359`), renders all 3D and 2D work into a single `Rgba8Unorm` `scene_color` + `Depth24Plus` `scene_depth` target (`engine/mod.rs:30-31`), and compiles all 3D + 2D pipelines against that single format.

Meanwhile, `crates/openkor-app` renders live frames in a specific multi-stage order (`session/mod.rs:2000-2065`, `renderer/mod.rs:1171-1290`, `renderer/passes.rs:1878-2130`):
1. `clear(COLOR_AND_DEPTH)` → `Pass 0.5` `BACKFILES` (`draw_2d_quads`) → sky → 3D world → `frame.sprites_2d` (`draw_2d_quads`) → `capture_glass_refraction` (`txr\glass_env.txr`) → `Pass 5.25b` side-mirror 2D bezels (`UiRenderer::submit`) → `Pass 5.5` 3D cab (occluding mirror bezels with A-pillars).
2. Post-3D `snapshot_scene()` (`GrabbedScene`) → `readback_downsampled` (`72x54` `.pl1` thumbnail) → `UiRenderer::submit` (HUD / menus) → `F6` PNG `readback(Scene)` → `present()`.

## Goals / Non-Goals

**Goals:**
- Standardize `openkor-render` on Vulkan (Android `arm64-v8a`/Linux/Windows), Metal (macOS), and DX12 (Windows) with Vulkan-1.1-safe limits.
- Execute true `Depth32Float` Reversed-Z hardware depth strictly inside `openkor-render` without altering `openkor-scene` matrices or breaking existing D3D7 callers.
- Separate 3D `scene_hdr` (`Rgba16Float` + optional MSAA) from 2D/UI `scene_ldr` (`Rgba8Unorm`, `1x`) with an explicit `resolve_hdr_to_ldr()` boundary, per-texture `TextureFormat` tracking, HDR-safe `capture_glass_refraction`, and preserved TBDR `StoreOp::Discard`.
- Maintain strict `#![forbid(unsafe_code)]`, zero crate-DAG regressions, bit-identical Oracle determinism, and 4-OS portability.

**Non-Goals:**
- sRGB texture decode (`Rgba8UnormSrgb`), linear CPU mipmaps, non-linear `ResolveLinear` tone mapping / sRGB OETF, or D3D7 combiner decomposition (all land atomically in **Phase 2**).
- `No LOD`, Render Scale, `openkor.ini`, or Graphics Settings UI (**Phase 1**).
- `Vertex3D`/`Vertex2D` split, `SemanticMaterial`, modular `.wgsl` files, or `PreparedRenderFrame` (**Phase 2**).

## Decisions

### 1. Drop `gles` and Negotiate Vulkan-1.1-Safe Limits
- **Decision**: Remove `features = ["gles"]` from `crates/openkor-render/Cargo.toml`, collapse the Android Vulkan→GLES retry block and `new_with_surface_backends` / `create_instance_with_backends` helpers in `engine/mod.rs:317-376` and `engine/init.rs` (selecting `wgpu::Backends::VULKAN` on Android unless overridden via `WGPU_BACKEND`, and `wgpu::Backends::all()` on desktop), replace `<uses-feature android:glEsVersion="0x00030000" android:required="true" />` in `android/app/src/main/AndroidManifest.xml` with Vulkan hardware `uses-feature` entries (`android.hardware.vulkan.level` `0` and `android.hardware.vulkan.version` `0x400000`, Vulkan 1.0+ matching `minSdk = 26`), and remove stale GLES comments in `crates/openkor-render`. In `engine/init.rs`, compute `required_limits` as:
  ```rust
  let adapter_limits = adapter.limits();
  let mut base = wgpu::Limits::downlevel_defaults();
  base.max_storage_textures_per_shader_stage = 0;
  base.max_storage_textures_in_vertex_stage = 0;
  base.max_storage_textures_in_fragment_stage = 0;
  let required_limits = base
      .using_resolution(adapter_limits.clone())
      .using_alignment(adapter_limits.clone())
      .or_worse_values_from(&adapter_limits);
  ```
- **Rationale**: In `wgpu-core-31.0.1`, `downlevel_defaults()` sets all three `max_storage_textures_*` fields to `4` and recomputes `per_shader_stage = max(per_stage, in_vertex, in_fragment)`, so zeroing only `per_shader_stage` would be a no-op. Meanwhile, in `wgpu-hal-31.0.1` (`vulkan/adapter.rs:1763-1785`), Adreno, Mali, and Xclipse GPUs cap fragment combined output resources (`maxFragmentCombinedOutputResources == 8`) and some Vulkan 1.1 mobile GPUs expose `128` max compute invocations per workgroup instead of `256`. Using `.or_worse_values_from(&adapter_limits)` guarantees safe initialization on every Vulkan/Metal/DX12/software adapter while unlocking compute/storage capabilities for Phases 2–7.
- **Alternative Considered**: `wgpu::Limits::default()` — rejected because it requires `8` SSBOs per stage and `8192` textures, failing on mid-range Android Vulkan GPUs.

### 2. True Reversed-Z Encapsulated Strictly Inside `openkor-render`
- **Decision**: Upgrade `SCENE_DEPTH_FORMAT` to `wgpu::TextureFormat::Depth32Float` with `TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING` (ready for Phase 5/6 depth resolve). Keep the public `openkor-render` API and `openkor-scene` on D3D7 logical `[0, 1]` (`0.0` near, `1.0` far, `CompareFunc::LessEqual`), and perform Reversed-Z conversion exclusively inside `openkor-render`:
  1. **Analytical CPU `f64` projection row-2 reversal** in `PackedDrawUniforms::from_draw_3d`: compute `z_row_rev = w_row - z_row` in `f64` across the 4 elements of `proj_matrix` (`col 0..4`: `proj_rev[2 + 4*c] = (proj[3 + 4*c] as f64 - proj[2 + 4*c] as f64) as f32`). This yields the exact analytical Reversed-Z projection matrix (`z_ndc = 1.0` at near, `0.0` at far) with full `f32` exponent precision at distant geometry, working identically for perspective, orthographic, and negative-X mirror projections.
  2. **`XYZRHW` depth**: in `SCENE_WGSL`, remap `ndc_z = 1.0 - clamp(in.pos.z, 0.0, 1.0)`.
  3. **Viewport depth bounds**: in `encode_scene_pass`, call `pass.set_viewport(..., 1.0 - max_depth, 1.0 - min_depth)`.
  4. **Clears & Post-Discard Depth Init**: invert **once** on the CPU in `clear()` (`let rev_depth = 1.0 - sanitize_clear_depth(depth);` stored in `ClearFull.depth`, `ClearSubRect.depth`, and `ClearUniforms.depth_pad.x`), in `set_msaa_samples()`, and in post-discard depth upgrades (`submit.rs:912, 926`), so logical `1.0` clears hardware depth to `0.0`. Leave `CLEAR_WGSL` unchanged (it writes `u.depth_pad.x` verbatim, avoiding double-inversion on sub-rect clears).
  5. **`CompareFunc` inversion**: in `engine/resources.rs::map_compare`, swap `Less` ↔ `Greater` and `LessEqual` ↔ `GreaterEqual` (keeping `Always`, `Never`, `Equal`, `NotEqual` unchanged).
  6. **Recalibrated positive `decal_depth_bias`**: flip sign from `constant: -2, slope_scale: -1.0` to positive Reversed-Z bias (`constant: +4, slope_scale: +1.5`, calibrated and verified in offscreen golden tests against both coplanar road decals and distant water/glass surfaces).
- **Rationale**: Preserves `openkor-scene`'s D3D7 `proj_4x4` (used by side-mirror anchor projection in `passes.rs:1852` and headless tests), avoids hunting 12+ caller `clear(1.0)` sites across crates, and avoids catastrophic cancellation that would occur if `clip.z = clip.w - clip.z` were computed in `f32` in the vertex shader.
- **Alternative Considered**: Changing `openkor-scene::PortalViewState` to emit Reversed-Z directly — rejected because `openkor-scene` is headless D3D7-parity domain code and mirror projection math depends on standard-Z NDC.

### 3. `scene_hdr` (`Rgba16Float`) → `scene_ldr` (`Rgba8Unorm`) Target Split, Pipelines & Routing
- **Decision**: Split `scene_color` into:
  - **`scene_hdr` (`Rgba16Float`, `1x`, `RENDER_ATTACHMENT | TEXTURE_BINDING | COPY_SRC`)** + optional **`scene_hdr_msaa` (`Rgba16Float`, `2x`/`4x`, `RENDER_ATTACHMENT`)** + **`scene_depth` (`Depth32Float`, `RENDER_ATTACHMENT | TEXTURE_BINDING`)**, with bind group `scene_hdr_blit_bg`.
  - **`scene_ldr` (`Rgba8Unorm`, `1x`, `RENDER_ATTACHMENT | TEXTURE_BINDING | COPY_SRC`)** with **no depth attachment** and **no MSAA**, with bind group `scene_ldr_blit_bg`.
  - Both `init_common()` (`engine/mod.rs:864-866`) and `resize()` (`engine/mod.rs:1254-1255`) recreate `scene_hdr_blit_bg` + `scene_ldr_blit_bg`, explicitly clear both `scene_hdr` + `scene_depth` (`0.0` Reversed-Z far) AND `scene_ldr` (`[0, 0, 0, 1]`), flush, and leave `hdr_dirty = false`.
- **MSAA Probing, Bind-Group Split & Pipeline Split**:
  - Probe `MULTISAMPLE_RESOLVE` strictly on `Rgba16Float` (`SCENE_HDR_FORMAT`), never on `Depth32Float` (WebGPU/wgpu forbids hardware depth resolve). Probe `MULTISAMPLE_X4` and `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`-gated `MULTISAMPLE_X2` on both `Rgba16Float` and `Depth32Float`.
  - Keep exact target-to-consumer bindings:
    - `scene_hdr` / `scene_hdr_blit_bg`: `encode_msaa_seed_pass` (`submit.rs:1118`), `CaptureGlassRefraction` (`submit.rs:847`), and `ResolveHdrToLdr`.
    - `scene_ldr` / `scene_ldr_blit_bg`: `SnapshotScene` (`submit.rs:797`), `copy_scene_texture_to_cpu` (`resources.rs:804`), `readback_downsampled(ReadbackSource::Scene)` (`resources.rs:703`), and `present_blit_frame` (`submit.rs:1032`).
  - Replace the monolithic `blit_scene_pipeline` with:
    1. `blit_hdr_msaa_pipeline` (`Rgba16Float`, `with_depth: true`, `sample_count: msaa_samples`, sampling `scene_hdr_blit_bg`) exclusively for `encode_msaa_seed_pass` (rebuilt in `set_msaa_samples`).
    2. `blit_readback_pipeline` (`Rgba8Unorm`, `with_depth: false`, `sample_count: 1`) reused for `ResolveHdrToLdr`, `Present2D`, and `capture_glass_refraction`. In `BLIT_WGSL` (`shaders.rs:926-937`), explicitly clamp `rgb` to `[0.0, 1.0]` AND clamp `texel.a` to `[0.0, 1.0]` when `flags.x == 0` so `Rgba16Float → Rgba8Unorm` is deterministic across GPU backends.
  - Compile `overlay_pipeline` against `Rgba8Unorm`, `depth_stencil: None`, `sample_count: 1` (removing it from `set_msaa_samples` rebuilds), and add lightweight `(Rgba8Unorm, depth: None, sample_count: 1)` 2D UI pipelines (`ldr_2d_opaque_pipeline`, `ldr_2d_blend_pipeline`).
- **Target Routing, `hdr_dirty` State, Pass-Boundary Rules & TBDR Discard Lookahead**:
  - `draw_3d` and `draw_3d_static` target `scene_hdr` and set `hdr_dirty = true`. `clear()` targets `scene_hdr`/`scene_depth` and sets `hdr_dirty = true` **only when `flags.color` is true** (after early empty-rect return), so depth-only clears never mark HDR color dirty.
  - `draw_2d_quads_scissored` routes to `scene_hdr` while `hdr_dirty == true` (naturally preserving `BACKFILES` in Pass 0.5, `frame.sprites_2d`, and Pass 5.25b side-mirror bezels drawn before Pass 5.5 3D cab) and routes to `scene_ldr` via `ldr_2d_*_pipeline` once `hdr_dirty == false`.
  - Parameterize `PendingOp::ResolveHdrToLdr { discard_hdr: bool }`:
    - `resolve_hdr_to_ldr()` is idempotent (`if !self.hdr_dirty { return; }`, preventing stale `scene_hdr` from overwriting `scene_ldr` on early returns or duplicate calls), binds persistent `self.identity_blit_bg` (`&[0]`) without touching `staging.blit_uniforms`, and enqueues `ResolveHdrToLdr { discard_hdr: true }` before setting `hdr_dirty = false`. `present()` auto-resolve also enqueues `discard_hdr: true`.
    - Mid-frame auto-resolves from `readback(ReadbackSource::Scene)`, `readback_downsampled(ReadbackSource::Scene, ...)` (`resources.rs:606-708`), `snapshot_scene`, and `overlay_draw_triangles` (when `hdr_dirty == true`) enqueue `ResolveHdrToLdr { discard_hdr: false }` before setting `hdr_dirty = false`, keeping `scene_depth` and `scene_hdr_msaa` stored for mid-frame readbacks followed by additional 3D draws (e.g., `xyz_depth_cull_modes_and_coplanar_decal_bias`).
  - **`ScenePass` TBDR `StoreOp::Discard` lookahead**: when planning a `ScenePass` at `seg_idx`, scan `segments[(seg_idx + 1)..]`:
    - If a `PlannedSegment::LdrPass` containing `ResolveHdrToLdr { discard_hdr: true }` appears before the next `ScenePass`, discard `scene_hdr_msaa` and `scene_depth` (so `F6` screenshots flushing via `flush_internal(false)` still get full TBDR discard).
    - If a `PlannedSegment::LdrPass` contains only `ResolveHdrToLdr { discard_hdr: false }`, continue scanning forward so a subsequent `ScenePass` with full clears still triggers discard (preserving Case 5 `SnapshotScene` discard counts in `gpu_offscreen.rs:2334-2361`), whereas a mid-frame `readback` with no later `ScenePass` and `discard_transient_end == false` preserves depth/MSAA.
    - Otherwise fall back to the existing `next_scene` / `discard_transient_end` lookahead logic.
  - **`PlannedSegment::LdrPass` pass boundaries & coalescing**: mirror `ScenePass`'s `ClearFull` boundary rule — `ClearLdr { color }`, `Present2D`, and `ResolveHdrToLdr` MUST **start a new** `PlannedSegment::LdrPass` (`LoadOp::Clear(color)` for `ClearLdr`, `LoadOp::Clear(wgpu::Color::BLACK)` for `Present2D` and `ResolveHdrToLdr`), breaking out of any preceding `LdrPass` so full-frame clears (e.g., `WarmupGpuScene` → `ResolveHdrToLdr` → `ClearLdr` for `UiScreen::Loading`, or `Present2D` letterbox bars after prior 2D draws) always execute cleanly at pass start. Subsequent `DrawLdr2D` and `DrawOverlay` ops coalesce into that same `LdrPass` (or start a `LoadOp::Load` `LdrPass` when no clear/present/resolve leads the segment). Never use `LoadOp::DontCare`, which requires `unsafe` `LoadOpDontCare::enabled()` in `wgpu 31`.
  - `present_2d` overwrites `scene_ldr` completely (`LoadOp::Clear(BLACK)` + letterbox blit), so it does **not** trigger a redundant HDR→LDR resolve; it simply resets `hdr_dirty = false` after rect validation.
  - Add `clear_ldr(color: [f32; 4])` (clears `scene_ldr` directly with `color` and sets `hdr_dirty = false`). In `UiRenderer::submit` (`ui_renderer.rs:744-746`), whenever `dl.clear_black` is true, **always** call `engine.clear_ldr([0.0, 0.0, 0.0, 1.0])` (every `clear_black == true` caller is full-screen 2D UI; Pass 5.25b mirror bezels pass `clear_black = false`), eliminating any need for `is_hdr_active()`. Also update `movie_player.rs` to use `clear_ldr` (dropping its unused `ClearFlags` import).
  - In `crates/openkor-app`: call `engine.resolve_hdr_to_ldr()` in `LiveGameSession::render` (`session/mod.rs`) immediately after `self.renderer.render(...)` and before `snapshot_scene()` / `readback_downsampled()` / `ui_renderer.submit()` / `F6` PNG readback, AND in `GpuLoadStep::WarmupGpuScene` (`session/loading.rs:594-602`) immediately after `self.renderer.render_warmup(...)` so `hdr_dirty` is cleared and the resolve pipeline is warmed up before `UiScreen::Loading` renders.
- **Rationale**: Keeps Phase 0 visually bit-faithful (`[0, 1]` identity, zero gamma shift), avoids MSAA cost and extra TBDR passes on 2D UI/HUD/menus/overlays, preserves mirror-bezel occlusion behind 3D cab A-pillars and mid-frame depth-readback tests, and gives Phase 2 an exact drop-in point to enable `ResolveLinear` + sRGB OETF.

### 4. Per-Texture `wgpu::TextureFormat` & HDR-Safe `capture_glass_refraction`
- **Decision**: Add `format: wgpu::TextureFormat` to `GpuTexture` (initialized to `wgpu::TextureFormat::Rgba8Unorm` for existing uploads in Phase 0, ready for `Rgba8UnormSrgb` / `Rgba16Float` in Phase 2), and include `cur.format != target_format` in `needs_recreate` inside `upload_rgba8_levels_inner` (`resources.rs:207`). Keep `glass_env_target` at `SCENE_LDR_FORMAT` (`Rgba8Unorm`) matching retail `txr\glass_env.txr`, validate `dst.format == SCENE_LDR_FORMAT` and stamp `mark_texture_used_in_epoch(target)` immediately before `pending_ops.push(...)` in `capture_glass_refraction` (`resources.rs:518-560`), and sample resolved `scene_hdr` via `scene_hdr_blit_bg` through `blit_readback_pipeline` (clamping `[0, 1]` with existing D3D7 glass tint).
- **Rationale**: Prevents `wgpu` format mismatch validation errors when `scene_hdr` changes to `Rgba16Float` while preserving exact retail glass refraction behavior and laying the foundation for HDR/sRGB textures in Phase 2.

### 5. Architecture & Invariant Compliance
- **Crate DAG**: Changes stay strictly in `openkor-render`, `openkor-app`, and `android/app/src/main/AndroidManifest.xml`; zero dependencies added to headless domain crates.
- **Safety**: 100% `#![forbid(unsafe_code)]`; zero `unsafe` blocks, zero `wgpu::PipelineCache`, and zero `LoadOp::DontCare`.
- **Determinism**: Rendering-only; zero changes to simulation, physics, AI, `.pl1`, `.tr`, or `openkor-oracle`.
- **4-OS Portability**: Tested paths cover Metal (macOS), Vulkan (Linux/Windows/Android `arm64-v8a`), DX12 (Windows), and software fallback adapters.

## Risks / Trade-offs

- **[Risk] `Depth32Float` decal bias magnitude differs from `Depth24Plus` (too small causes Z-fighting on sloped roads; too large pokes decals through thin roofs/bridges)** → **Mitigation**: Validate positive Reversed-Z `decal_depth_bias` across both near and distant (`> 900 m`) coplanar decal tests and inspect water/glass draws under Phase 0 tests before narrowing bias to `IS_DECAL` in Phase 2.
- **[Risk] `Rgba16Float` `1x`→`Rgba8Unorm` rounding could shift an offscreen golden test by ±1 LSB** → **Mitigation**: Keep `resolve_hdr_to_ldr()` strictly identity clamp `[0, 1]` in `BLIT_WGSL` in Phase 0 (`Rgba16Float` represents all 256 `u8/255` values cleanly within `f16` precision) and run the full existing `openkor-render` pixel-exact test suite.
- **[Risk] Pass-planning `last_flush_stats()` counters change when `Present2D` moves off `ScenePass` onto `LdrPass`** → **Mitigation**: `ResolveHdrToLdr { discard_hdr: true }` acts as a scene-pass terminator preserving `depth_discards` and `msaa_color_discards` on normal 3D frames, while `tbdr_msaa_discard_depth_promotion_and_post_present_reseed` (`gpu_offscreen.rs:2262-2276`) explicitly updates `st_reseed_p2d.scene_passes` from `2` to `1` (because `present_2d` no longer runs a `ScenePass` clear) while keeping the core `msaa_seed_blits == 1` and `staging.blit_uniforms` invariant intact.
- **[Risk] Android devices without hardware Vulkan drivers will no longer fall back to GLES3** → **Mitigation**: Intentional roadmap decision (`docs/ROADMAP.md` §1.2; OpenKOR targets `minSdk = 26`, `arm64-v8a` where Vulkan is standard). Document clearly in `README.md`, `README.ru.md`, and `AndroidManifest.xml`.
