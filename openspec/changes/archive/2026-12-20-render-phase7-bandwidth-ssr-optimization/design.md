# Design

## Context

Profiling live Retina (`3024×1964`) frames on Apple Silicon Metal with Phase 5–6 features active revealed four concrete, measurable GPU memory-bandwidth bottlenecks in `crates/openkor-render`:
1. `PrepassTargets` (`targets.rs:55, 74`) allocates `normal_rough_1x` and `normal_rough_msaa` as 64-bit `Rgba16Float` (~240 MB at 4K Retina 4× MSAA) even though octahedral normals, roughness `[0, 1]`, and cutout coverage `[0, 1]` fit cleanly in 32-bit `Rgba8Unorm`.
2. `PrepassTargets::new` (`targets.rs:104`) unconditionally allocates `cab_1x` (`Rgba16Float`, full HDR res) whenever `desktop_prepass_active() && msaa > 1`, wasting a full-res HDR texture during standalone Desktop GTAO (`reflections < High`).
3. `SsrTargets` (`targets.rs:456-475`) uses a single 2-mip `R32Float` texture for `depth_hiz`, issuing a same-texture mip-0 → mip-1 blit barrier every rainy frame, and `submit.rs` opens separate full-resolution `Rgba16Float` `LoadOp::Load` + `StoreOp::Store` render passes for Pass 6b (`SSR Composite`) before Pass 7 (`PostSsr1x`) and for Pass 8 (`CabComposite`) before the trailing top-mirror `PostSsr1x` (~192 MB/frame redundant DRAM traffic at Retina).
4. `Medium`/`High`/`Ultra` presets default to explicit `render_scale_pct = 100` regardless of drawable pixel count, forcing 3K/4K Retina displays (~6–8M pixels × 4× MSAA) to shade 3–4× more fragments than 1080p when 3D internal scale could adapt automatically while keeping 2D HUD/menus/map native.

## Goals / Non-Goals

- **Goals**:
  - Halve Prepass MSAA/resolved VRAM and DRAM bandwidth via 32-bit `Rgba8Unorm`.
  - Eliminate unused `cab_1x` allocation during standalone GTAO and eliminate cross-mip same-texture Hi-Z barriers via split single-mip `depth_hiz_0`/`depth_hiz_1`.
  - Eliminate redundant full-res `Rgba16Float` `Load+Store` render passes via TBDR pass fusion (`SSR Composite` → Pass 7 `PostSsr1x`, `CabComposite` → trailing `PostSsr1x`, plus consecutive `1×` `PostSsr1x` coalescing) while keeping standalone unit-test paths intact.
  - Speed up `gtao.wgsl` inner tap reconstruction with scalar projection math.
  - Add HiDPI-aware `Auto` 3D render scale (`"Авто"`) that resolves to `100%` on `<= 1080p`, `85%` on 1440p, and `67%` on 3K/4K Retina without ever perturbing `Classic` (`100%`), explicit `50..=150%`, `--render-scale`, or 2D HUD sharpness.
- **Non-Goals**:
  - GPU instancing (Milestone 7.2), PBR mod sidecar maps (Milestone 7.3), or changes to simulation/Oracle crates.

## Decisions

### 1. Compact 32-Bit `Rgba8Unorm` Prepass Target (`openkor-render`)
- Define `pub(crate) const PREPASS_NORMAL_ROUGH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;` in `crates/openkor-render/src/engine/mod.rs`.
- Probe `PREPASS_NORMAL_ROUGH_FORMAT` in `init.rs:122-140` alongside `SCENE_HDR_FORMAT` (`MULTISAMPLE_RESOLVE`, `MULTISAMPLE_X2`, `MULTISAMPLE_X4`) when computing `supported_msaa_mask` (on Metal/Vulkan/DX12 `Rgba8Unorm` always supports >= `Rgba16Float`, and probing guarantees zero validation errors on exotic adapters).
- Update `PrepassTargets::new` (`targets.rs:55, 74`) and `FramePipeline::ensure_prepass_pipeline` (`pipeline.rs`) to use `PREPASS_NORMAL_ROUGH_FORMAT`.
- Encoding/decoding contract:
  - `prepass.wgsl`: output `vec4<f32>(oct_n * 0.5 + vec2<f32>(0.5), out_rough, cov)`.
  - `encode_prepass` (`submit.rs:4157`) and `PrepassTargets::new` initial clear (`targets.rs:153`, currently `Color::TRANSPARENT` with `b = 0.0`): unify both to clear color `wgpu::Color { r: 0.5, g: 0.5, b: 1.0, a: 0.0 }` so cleared sky/background packs to `128/255` (`(+1/255, +1/255)` ≈ `0.32°` from `+Z`), roughness `1.0`, coverage `0.0`.
  - `gtao.wgsl`, `ssr.wgsl`, `ssr_composite.wgsl`: decode normals via `oct_decode(nr.xy * 2.0 - vec2<f32>(1.0))` (`t_normal_rough` remains `Float { filterable: false }` accessed exclusively via `textureLoad`).
  - Roughness (`<= 0.45` wet road vs `1.0` sentinel) and coverage (`0.0..=1.0`) remain `[0, 1]` unorm unchanged (`1/255 ≈ 0.0039` roughness precision; `~0.32°` quantization on flat `+Z` roads, well within SSR/Normals visual tolerances and avoiding `Rgb10a2Unorm`'s 2-bit alpha loss or non-core `Rgba8Snorm` render-attachment portability issues).

### 2. SSR-Only `cab_1x`, Unbroken MSAA Standalone GTAO & Split Single-Mip Hi-Z (`openkor-render`, `openkor-app`)
- **Move `cab_1x` out of `PrepassTargets` into `SsrTargets` + keep standalone Desktop GTAO single-pass MSAA**:
  - Moving `cab_1x: Option<(wgpu::Texture, wgpu::TextureView, wgpu::BindGroup)>` into `SsrTargets` frees an entire full-res `Rgba16Float` target whenever Desktop GTAO runs standalone (`reflections < High`, `desktop_ssr_active() == false`).
  - In `crates/openkor-render/src/engine/submit.rs` (`begin_cab_msaa_pass`), hoist the `self.targets.msaa_samples <= 1 || self.targets.ssr.as_ref().and_then(|s| s.cab_1x.as_ref()).is_none()` early return **above** `self.end_active_render_phase()` so callers already inside `PostSsr1x` stay cleanly in `PostSsr1x` instead of being dropped back to `ActiveRenderPhase::Scene` (which would otherwise trigger an unwanted MSAA re-seed).
  - In `crates/openkor-app/src/live_game/renderer/mod.rs` (`prepass_active` branch), always call `engine.execute_ssr_pass()` right after Pass 5 opaque draws (when `!ssr_active`, `execute_ssr_pass()` clears `prepass_ready_this_frame` and `ao_ready_this_frame` without ending the active MSAA `ScenePass`!). Only enter `begin_post_ssr_scene_pass()` / `begin_cab_msaa_pass()` / trailing top-mirror `PostSsr1x` when `ssr_active == true`. When `prepass_active && !ssr_active` (standalone Desktop GTAO), Pass 7 transparents, foliage, side mirrors, 3D cabin interior, and top mirror continue inside the **same unbroken MSAA `ScenePass`** — preserving 4× MSAA cabin quality while eliminating both `cab_1x` VRAM and the redundant MSAA resolve/composite!
  - Update `PrepassTargets::new`, `SsrTargets::new`, `encode_cab_msaa_pass`, `encode_cab_composite_pass`, and standalone GTAO offscreen test (`gpu_offscreen.rs` `phase6_gtao_crevice_darkening_standalone_ssr_isolation_odd_size_and_debug_view`) accordingly.
- **Split `depth_hiz` into two separate single-mip `R32Float` textures**:
  - In `SsrTargets`, replace `_depth_hiz` (2-mip single texture) with `_depth_hiz_0: wgpu::Texture` (`(hdr_width / 2).max(1) × (hdr_height / 2).max(1)`, `mip_level_count: 1`) and `_depth_hiz_1: wgpu::Texture` (`(hiz0_w / 2).max(1) × (hiz0_h / 2).max(1)`, `mip_level_count: 1`), each with its own view and bind group (`hiz_src_0_bg` reading `resolved_depth_view`, `hiz_src_1_bg` reading `depth_hiz_0_view`).
  - In `pipeline.rs` (`ssr_bgl`) and `ssr.wgsl`, bind `@group(0) @binding(7) var t_depth_hiz_0: texture_2d<f32>;` and `@group(0) @binding(8) var t_depth_hiz_1: texture_2d<f32>;` (7 sampled textures total, 0 SSBOs, 0 storage textures). In `ssr.wgsl:212-220`, sample `t_depth_hiz_0` when `mip == 0` (`s_xy >> 1`) and `t_depth_hiz_1` when `mip == 1` (`s_xy >> 2`). Both textures always exist (`>= 1×1`, verified on odd/tiny dimensions `1×1`, `2×2`, `3×3`, `129×65`), eliminating same-texture mip-to-mip barrier stalls on Metal/Vulkan.

### 3. TBDR Render-Pass Fusion, Consecutive `PostSsr1x` Coalescing & `gtao.wgsl` Scalar Math (`openkor-render`)
- **Depth-compatible composite PSOs (`pipeline.rs`)**:
  - Add `ssr_composite_depth_pipeline` (identical to `ssr_composite_pipeline`, plus `depth_stencil: Some(Depth32Float, depth_write_enabled: false, depth_compare: Always)`) and `cab_composite_depth_pipeline` (identical to `cab_composite_pipeline`, plus `depth_stencil: Some(Depth32Float, depth_write_enabled: false, depth_compare: Always)`).
  - Keep standalone `ssr_composite_pipeline` and `cab_composite_pipeline` (`depth_stencil: None`) for fallback when no `PostSsr1xPass` follows (preserving 100% compatibility with existing unit/offscreen tests).
- **Planner / Executor Fusion in `submit.rs`**:
  - Note on `PendingOp::CullClusteredView`: every `CullClusteredView` allocates its own disjoint `cluster_base_word` slot (`submit.rs:190-214`), is hoisted into `cull_offsets`, and executes in **one upfront compute pass before all render passes** (`submit.rs:3049-3071`) — `PlannedSegment` has no `CullClusteredView` variant, and `encode_hdr_subpass_ops` (`submit.rs:5105`) ignores intervening `BeginPostSsr1x`/`EndPostSsr1x`/`CullClusteredView` markers inside `ops[start..end]`. The real mid-frame barrier segment between `PostSsr1xPass` and `CabMsaaPass` is `PlannedSegment::CaptureGlassRefraction` (`submit.rs:2666`), which reads `scene_hdr` and must NEVER be fused or coalesced across.
  - Define `enum FusedPostSsrPrelude { SsrComposite(usize), CabComposite }` (one optional prelude per `PostSsr1xPass`) attached during segment execution:
    1. **Fusion #1 (`SSR Composite` → `PostSsr1xPass`)**: When `segments[i]` is `PlannedSegment::ExecuteSsr { ssr_index, run_raymarch, run_composite: true }` and `segments[i + 1]` is `PlannedSegment::PostSsr1xPass { .. }`, run `encode_ssr_passes(..., run_composite: false)`, attach `FusedPostSsrPrelude::SsrComposite(ssr_index as usize)` to `segments[i + 1]`, and increment `pass_store_stats.fused_composite_passes`.
    2. **Fusion #2 (`CabComposite` → trailing `PostSsr1xPass`)**: When `segments[i]` is `PlannedSegment::CabMsaaPass { closed: true, .. }` and `segments[i + 1]` is `PlannedSegment::PostSsr1xPass { .. }`, skip standalone `encode_cab_composite_pass`, attach `FusedPostSsrPrelude::CabComposite` to `segments[i + 1]`, and increment `pass_store_stats.fused_composite_passes`.
    3. **Consecutive `1×` `PostSsr1xPass` Coalescing**: In the segment planner (`submit.rs:2775-2790`), if two `PostSsr1xPass` segments are immediately adjacent in `segments` (zero intervening segments — never crossing `CaptureGlassRefraction`, `CabMsaaPass`, `ExecuteSsr`, `LdrPass`, or `ScenePass`), merge `prev.end = next.end; prev.closed = next.closed` into one single `PostSsr1xPass` (`LoadOp::Load` once, `StoreOp::Store` once).
    4. Inside `encode_post_ssr_1x_pass`, draw any `fused_prelude` (`SsrComposite` or `CabComposite`) FIRST (full HDR viewport + scissor, `depth_write_enabled: false`, `depth_compare: Always`) before `encode_hdr_subpass_ops` (which starts with fresh `None` pipeline/viewport/scissor/BG caches), so `scene_hdr` loads into TBDR tile memory once and stores once!
  - **Profiler accounting**: `SSR` and `Cab3D` still record their own raymarch / MSAA cab passes in `PassProfiler`; when composite is fused into `PostSsr1x`, its GPU cost is naturally included in `PostSsr1x` with zero spurious extra pass entries.
  - **Telemetry**: Add `pub fused_composite_passes: u32` to `PassStoreStats` (`crates/openkor-render/src/types.rs`) and `pub fn estimated_target_vram_bytes(&self) -> u64` to `RenderEngine` (`engine/mod.rs`), summing exact byte footprints of allocated targets:
    - Core targets: `scene_hdr` (`hdr_w * hdr_h * 8`), `scene_hdr_msaa` (`hdr_w * hdr_h * 8 * msaa`, when `msaa > 1`), `scene_depth` (`hdr_w * hdr_h * 4 * msaa`), `scene_ldr` (`scene_w * scene_h * 4`).
    - `prepass`: `normal_rough_1x` (`hdr_w * hdr_h * 4`), `normal_rough_msaa` (`hdr_w * hdr_h * 4 * msaa`, when `msaa > 1`), `scene_depth_1x` (`hdr_w * hdr_h * 4`, when `msaa > 1`).
    - `ao`: `3 * ao_w * ao_h * 1` (`ao_raw`, `ao_temp`, `ao_blurred` `R8Unorm`).
    - `ssr`: `2 * ssr_w * ssr_h * 8` (`ssr_curr`/`ssr_prev` `Rgba16Float`) + `hiz0_w * hiz0_h * 4` + `hiz1_w * hiz1_h * 4` (`R32Float`) + `cab_1x` (`hdr_w * hdr_h * 8`, when `msaa > 1`).
    - Post/aux targets: `bloom` (`sum(mw * mh * 8)` across 5 mips), `fxaa` (`scene_w * scene_h * 4`), `grabbed_scene` (`gw * gh * 4`), `glass_env_target` (`gw * gh * format_bpp`, `4` for `Rgba8*` / `8` for `Rgba16Float`).
    - Optional probe/shadow targets: `env_probe_targets.active` (`6 * sum_mips(m^2 * 8) + res^2 * 4`), `shadow_targets.active` (`layers * res^2 * 4`), `spot_shadow_targets.active` (`atlas_w * atlas_h * 4`).
- **`gtao.wgsl` Scalar View-Space Reconstruction**:
  - Replace `reconstruct_view_pos`'s full `mat4x4 * vec4` inside the 18-tap horizon loop with scalar projection formulas (`vx = (ndc_x * inv_proj[0].x + inv_proj[3].x) * inv_w`, `vy = (ndc_y * inv_proj[1].y + inv_proj[3].y) * inv_w`, `vz = (depth * inv_proj[2].z + inv_proj[3].z) * inv_w`, `vw = depth * inv_proj[2].w + inv_proj[3].w`) — mathematically identical for every projection produced by `PortalViewState::to_device_viewport` (including off-axis `narrowed_portal` and Reversed-Z) while cutting inner-loop ALU by ~4×.

### 4. HiDPI-Aware `Auto` 3D Render Scale (`openkor-render`, `openkor-ui`, `openkor-app`)
- In `crates/openkor-render/src/types.rs` (alongside `sanitize_render_scale`, `RENDER_SCALE_MIN`, `RENDER_SCALE_MAX`, and `RenderConfig`, re-exported at crate root `openkor_render::resolve_auto_render_scale`):
  - `pub const fn resolve_auto_render_scale(scene_w: u32, scene_h: u32) -> f32`:
    - `long_edge <= 1920` → `1.00`
    - `1921..=2560` → `0.85`
    - `> 2560` → `0.67`
  - Add `pub auto_render_scale: bool` (default `false`) to `RenderConfig`, `pub auto_render_scale: bool` to `FrameTargets`, and `pub fn auto_render_scale(&self) -> bool` + `pub fn set_auto_render_scale(&mut self, auto: bool) -> f32` (returning the effective resolved scale, mirroring `set_render_scale`) to `RenderEngine`:
    - When `auto == true`, `RenderEngine::new_*`, `set_auto_render_scale(true)`, and `resize(w, h)` automatically resolve `effective_scale = resolve_auto_render_scale(scene_w, scene_h)` and recreate HDR/Prepass/SSR/GTAO/Bloom targets whenever `(hdr_w, hdr_h)` changes.
    - Calling `set_render_scale(explicit)` sets `auto_render_scale = false` and uses `sanitize_render_scale(explicit)`.
- In `crates/openkor-ui`:
  - Add `pub const RENDER_SCALE_PCT_AUTO: u32 = 0;` and prepend `0` to `RENDER_SCALE_PRESETS_PCT: [u32; 9] = [0, 50, 60, 75, 85, 100, 115, 125, 150];` (re-exported from `openkor-ui`).
  - `OpenKorSettings::is_auto_render_scale(&self) -> bool` (`self.render_scale_pct == RENDER_SCALE_PCT_AUTO`), `OpenKorSettings::render_scale(&self) -> f32` (returns `1.0` when `0` as safe non-viewport fallback, else clamped `50..=150 / 100.0`), and `OpenKorSettings::effective_render_scale(&self, scene_w: u32, scene_h: u32) -> f32` (matching `resolve_auto_render_scale` when `0`; guarded by a cross-crate parity unit test in `openkor-app` since `openkor-ui` is a headless domain crate).
  - `OpenKorSettings::apply_preset`:
    - `Classic`: `render_scale_pct = 100` (always explicit native retail).
    - `Low`: `render_scale_pct = 75`.
    - `Medium` / `High` / `Ultra`: `render_scale_pct = RENDER_SCALE_PCT_AUTO` (`0` = `"Авто"`).
  - `openkor.ini` persistence:
    - `encode_ini`: writes `render_scale_pct=auto` when `self.render_scale_pct == RENDER_SCALE_PCT_AUTO`, otherwise `render_scale_pct=<50..=150>`.
    - `parse_openkor_ini`: parses `"auto"` (case-insensitive) or `"0"` as `RENDER_SCALE_PCT_AUTO`; parses positive `u32` clamped to `50..=150`; malformed strings (e.g. `"notanumber"`) or omitted `render_scale_pct` on pre-7.1 `openkor.ini` files fall back safely to explicit `100` (existing `openkor.ini` files with `preset=High` and explicit/omitted `render_scale_pct=100` retain `100` rather than silently switching to `auto`).
    - `OpenKorCliShadow::settings_for_disk`: preserves `RENDER_SCALE_PCT_AUTO` (`0`) without clamping to `50` when restoring shadowed disk `render_scale_pct` (`if rs == RENDER_SCALE_PCT_AUTO { 0 } else { rs.clamp(50, 150) }`).
  - `graphics_panel.rs` Row 1 (`"Масштаб рендера"`): formats `RENDER_SCALE_PCT_AUTO` as `"Авто"`, otherwise `"{pct}%"`.
  - `UiAction::SetOpenKorGraphics`: add `auto_render_scale: bool` (alongside `render_scale: f32`), populated from `self.openkor.is_auto_render_scale()` in `UiOptions::graphics_action()`.
- In `crates/openkor-app`:
  - `LiveGameSession` tracks `pending_render_scale_update: Option<(bool, f32)>` (auto flag + explicit scale), initialized from `ui.options.openkor`, updated on `SetOpenKorGraphics`, and applied to `RenderEngine` in `LiveGameSession::render()` (`set_auto_render_scale(true)` vs `set_render_scale(scale)`).
  - **`ui_actions.rs:1478` trap guard**: When handling `UiAction::SetOpenKorGraphics { auto_render_scale, render_scale, .. }`, branch `self.ui.options.openkor.render_scale_pct = if auto_render_scale { RENDER_SCALE_PCT_AUTO } else { ((clamped_scale * 100.0).round() as u32).clamp(RENDER_SCALE_PCT_MIN, RENDER_SCALE_PCT_MAX) }` so `Auto` is never overwritten back to `100`.
  - **`interactive.rs:191` (`on_resumed`) & `bin/openkor.rs:397` (`run_headless_capture`)**: Forward `auto_render_scale: self.session.auto_render_scale()` into `RenderConfig` on startup and headless capture; when `on_resumed` reuses an existing `RenderEngine`, branch `if self.session.auto_render_scale() { eng.set_auto_render_scale(true); } else { eng.set_render_scale(self.session.render_scale()); }` instead of unconditionally calling `set_render_scale(...)`, and log `auto={}` in the startup render-scale banner.
  - Record `DEV-041` in `docs/DEVIATIONS.md` summarizing Milestone 7.1's HiDPI `Auto` scaling, compact 32-bit Prepass, single-pass MSAA standalone GTAO, and pass-fusion optimizations.

## Risks / Trade-offs

- **[Risk] `Rgba8Unorm` octahedral normal quantization (`~0.32°` on flat `+Z` roads) introducing subtle reflection offset** → Mitigation: horizontal asphalt normals sit near `(0, 0, +1)` where octahedral mapping has high precision (`~0.32°` per LSB, ~1–2 px shift at 30 m); combined with `eval_wet_surface` ripple normals and SSR temporal stabilization, reflections remain smooth while cutting Prepass VRAM/bandwidth by 50%; verified via offscreen `gpu_offscreen.rs` SSR + Normals + GTAO tests.
- **[Risk] `OpenKorCliShadow::settings_for_disk`, `ui_actions.rs`, or `interactive.rs::on_resumed` clobbering `render_scale_pct = 0` (`Auto`) back to `50` or `100`** → Mitigation: explicit `RENDER_SCALE_PCT_AUTO` branching in all three call sites + unit tests covering CLI `--render-scale 0.75` over persisted `render_scale_pct=auto`, `SetOpenKorGraphics` round-trip, and `on_resumed` auto preservation.
- **[Risk] Fusing or coalescing `PostSsr1xPass` across `CaptureGlassRefraction` causing glass refraction to sample an unfinished `scene_hdr`** → Mitigation: fusion and consecutive `PostSsr1xPass` coalescing strictly require adjacent segments (`segments[i]` and `segments[i + 1]`, zero intervening segments), never crossing `CaptureGlassRefraction`, `CabMsaaPass`, `ExecuteSsr`, `LdrPass`, or `ScenePass`.
- **[Risk] Breaking standalone Desktop GTAO 4× MSAA cabin quality or `ActiveRenderPhase` when moving `cab_1x` to `SsrTargets`** → Mitigation: keep standalone Desktop GTAO (`prepass_active && !ssr_active`) inside an unbroken single-pass MSAA `ScenePass` in `renderer/mod.rs` (4× MSAA cab with zero `cab_1x` or extra resolve), and hoist the `cab_1x.is_none()` early return in `begin_cab_msaa_pass()` above `end_active_render_phase()`.
- **[Risk] Breaking existing `openkor-render` or `openkor-ui` tests expecting standalone Pass 6b, `RenderConfig` fields, or `High` `render_scale_pct == 100`** → Mitigation: keep standalone Pass 6b / `CabComposite` fallback when no `PostSsr1xPass` follows, keep `RenderConfig::default().auto_render_scale == false`, update workspace `RenderConfig` literals and `openkor_settings` preset assertions cleanly, and keep pre-7.1 `openkor.ini` fallback at `100`.
