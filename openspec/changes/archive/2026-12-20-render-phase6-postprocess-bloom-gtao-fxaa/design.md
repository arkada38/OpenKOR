# Design: Phase 6.1 — HDR Bloom, Desktop GTAO, and FXAA Post-Processing

## Context

See `proposal.md` for motivation and scope. OpenKOR's current `FramePipeline` executes:
- Pass 1–2: Clustered Light Cull (`light_cull.wgsl`), Sun/Moon CSM (`ShadowCSM`), Spotlight Atlas (`ShadowSpot`), Dynamic EnvProbe (`EnvProbe`).
- Pass 3–3.5 (Desktop): `Prepass` (`normal_rough_1x` + `scene_depth`) and `DepthResolve` (`scene_depth_1x` at `msaa > 1`).
- Pass 5–8: `SceneHDR` (`MainOpaque` + `PreSsrEmissive`), Pass 6 `SSR` (Hi-Z + raymarch + bilateral composite), Pass 7 `PostSsr1x` (`BlendedZWriters`, `SoftTransparent`, mirrors, particles), Pass 8 `Cab3D`.
- Pass 9: `Resolve+UI` (`scene_hdr -> scene_ldr`, followed by 2D HUD/menus/fonts on `scene_ldr`).

All shaders and Rust code obey `#![forbid(unsafe_code)]`, `<= 2` SSBOs/stage, `0` storage textures, deterministic rendering, `openkor.ini` over `Vfs` (zero `TRUCK.INI` / `serde` / `toml`), and 4-OS portability (Windows/Linux/macOS/Android).

## Goals / Non-Goals

**Goals:**
- Energy-conserving multi-mip HDR Bloom across all 4 OSes (including Android) with zero fireflies and zero overhead when disabled.
- Desktop-only half-res GTAO sharing Pass 3 Prepass + Depth Resolve with SSR (and working standalone when `ao = on` + `reflections < High`), cleanly isolated from 3D cabins, sky, mirrors, EnvProbe, and direct light.
- 3D-only FXAA 3.11 fallback at `msaa == 1` across all 4 OSes that never blurs sharp 2D HUD, tablo, menus, or fonts.
- Clean `openkor.ini` persistence, CLI overrides with shadow tracking, scrollable Graphics Settings rows, F11 `AmbientOcclusion` (`"AO"`) debug view, and `DEV-039` in `docs/DEVIATIONS.md`.

**Non-Goals:**
- Volumetric light shafts, height/horizon fog upgrades, `120–240+ Hz` interpolation audit, map/zoom/skid/raindrop polish (Phase 6.2).
- Compute-shader bloom or storage-texture GTAO (0 storage textures preserves mobile/Vulkan 1.1 portability).
- Temporal AO accumulation (bilateral spatial blur over half-res GTAO avoids ghosting under moving trucks/wheels).

## Decisions

### 1. Decouple `PrepassTargets`, `AoTargets`, and `SsrTargets` via `desktop_prepass_active()`
- **Decision:** Keep `bloom_enabled`, `ao_enabled`, and `fxaa_enabled` as `RenderEngine` state (default `false`, mirroring `shadow_quality`/`reflection_quality` rather than bloating `RenderConfig`), exposed via `set_bloom_enabled` / `set_ao_enabled` / `set_fxaa_enabled` and `desktop_prepass_active() = desktop_ssr_active() || desktop_ao_active()`, `desktop_ao_active() = !cfg!(target_os = "android") && self.ao_enabled`, `fxaa_active() = self.fxaa_enabled && self.targets.msaa_samples == 1 && self.render_debug_view == RenderDebugView::Off`.
- **Target split in `FrameTargets`:**
  - `prepass: Option<PrepassTargets>` (allocated whenever `desktop_prepass_active()`): `normal_rough_1x`, `normal_rough_msaa`, `scene_depth_1x`, `depth_resolve_bg`, `cab_1x`. Every existing Prepass / DepthResolve / PostSsr1x / CabMsaa / CabComposite reference moves from `targets.ssr` to `targets.prepass`, and `warmup_core_pipelines` checks `desktop_prepass_active()`.
  - `ao: Option<AoTargets>` (allocated only when `desktop_ao_active()`, keyed on `(hdr_width, hdr_height, msaa_samples)` because `gtao_bg` binds `scene_depth_view` at `1×` vs `prepass.scene_depth_1x` at `> 1×`): half-res `R8Unorm` `ao_raw`, `ao_blur_h`, `ao_final` (cleared to `Color::WHITE` in an init encoder on creation to avoid Vulkan uninitialized layouts) plus `gtao_bg`, `gtao_blur_h_bg`, `gtao_blur_v_bg`.
  - `ssr: Option<SsrTargets>` (allocated only when `desktop_ssr_active()`): 2-mip `depth_hiz`, `ssr_ping`, `ssr_pong`, `ssr_bgs`, `ssr_composite_bgs`.
- **Triggering GTAO & UBO safety:** Inside `end_prepass()`, after queueing `PendingOp::DepthResolve` (when `msaa > 1`), if `self.desktop_ao_active()`:
  - If `self.pending_ops` already contains `PendingOp::ExecuteGtao`, call `self.flush_internal(false)` first so `self.gtao_ub` is never overwritten in-flight.
  - Pack and upload `GtaoUniforms` (`view`, `proj_rev`, `inv_proj`, `full_dims`, `ao_dims`), push `PendingOp::ExecuteGtao`, and set `self.ao_ready_this_frame = true`.
  - Reset `self.ao_ready_this_frame = false` at every lifecycle boundary that resets `self.prepass_ready_this_frame` (`begin_prepass`, `execute_ssr_pass`, `begin_post_ssr_scene_pass`, `begin_cab_msaa_pass`, full depth `clear`, `resolve_hdr_to_ldr`, `auto_resolve_hdr_if_dirty`, `present`, `set_render_scale`, `set_reflection_quality`, `set_msaa_samples`, `set_ao_enabled`, `resize`, `suspend_surface`).
- **SSR-off + AO-on contract:** `REFLECTION_FLAG_SSR_ACTIVE` stays gated strictly on `self.desktop_ssr_active()` (never `desktop_prepass_active()`), so Pass 5 wet roads retain full cubemap IBL when `ao = on` and `reflections < High`. `LiveWorldRenderer` gates the Prepass/PostSsr1x/Cab3D split on `engine.desktop_prepass_active()` and gates `engine.execute_ssr_pass()` strictly on `engine.desktop_ssr_active()`.

### 2. `@group(0) @binding(10)` for `t_ao` and Exact HDR UV Lookup (`common_frame.wgsl` + `scene_3d.wgsl`)
- **Decision:** Add `@group(0) @binding(10) var t_ao: texture_2d<f32>;` to `common_frame.wgsl` and `frame_bgl` (reusing `@binding(9) s_env_linear`), binding `ao.ao_final_view` in `frame_bg` when `AoTargets` exists and a `1×1` `R8Unorm` white (`255`) `dummy_ao_view` otherwise (always `dummy_ao_view` in `env_probe_frame_bg`). Invalidate `self.buffers.frame_bg = None` whenever `AoTargets` is created, resized, MSAA-rebuilt, dropped, or suspended.
- **Exact UV lookup across all lighting modes:** Pack `inv_hdr_w = 1.0 / (hdr_width as f32)` and `inv_hdr_h = 1.0 / (hdr_height as f32)` into the existing unused `.w` padding slots of `frame.hud_xform_x.w` and `frame.hud_xform_y.w` (zero byte-size growth to `FrameUniforms`), and compute `ao_uv = clamp(in.clip_pos.xy * vec2<f32>(frame.hud_xform_x.w, frame.hud_xform_y.w), vec2(0.0), vec2(1.0))`.
- **Lighting-mode gating (exact OpenKOR enum mapping):**
  - OpenKOR's `lighting_mode`: `0` = Classic (`SHADING_MODE == 1u`), `1` = ClusteredForward (`SHADING_MODE == 2u`), `2` = ForwardHemi (`SHADING_MODE == 3u`, exclusively 3D cab interior & planar mirrors).
  - Set `POST_FLAG_AO_ACTIVE` (bit `1 << 24` in `frame.frame_flags.w`) ONLY when `!in_env_probe && !in_post_ssr_1x && !in_cab_msaa && self.ao_ready_this_frame && lighting_mode != 2 && !is_sky && !state.is_rhw`.
  - When `POST_FLAG_AO_ACTIVE` is set, sample `ao = clamp(textureSampleLevel(t_ao, s_env_linear, ao_uv, 0.0).r, 0.28, 1.0)` and attenuate ONLY ambient and indirect cubemap IBL:
    - `SHADING_MODE == 2u` (`ClusteredForward`): `hemi_amb * ao * mat_amb.rgb`, per-light `l.ambient.rgb * mat_amb.rgb * ao`, and indirect `env_col` cubemap IBL (`ao`).
    - `SHADING_MODE == 1u` (`Classic` custom `clustered_lighting = false, ao = on`): `frame.ambient_color.rgb * ao * mat_amb.rgb`, per-light `l.ambient.rgb * mat_amb.rgb * ao`, and indirect `env_col` cubemap IBL (`ao`).
    - `SHADING_MODE == 0u` (unlit/emissives/sky) and `SHADING_MODE == 3u` (`ForwardHemi` 3D cab/mirrors): untouched (`ao = 1.0`).
  - Never multiply direct sun/moon/local diffuse/specular, emissives, or fog by `ao`.
- **Debug view (`RenderDebugView::AmbientOcclusion = 9`):**
  - In `scene_3d.wgsl` (Pass 5), when `debug_view == 9u` and `mat.flags0.x == 0u && !is_sky`, output `vec4<f32>(vec3<f32>(ao), cur.a)` (preserving `cur.a` so PostSsr1x transparents and `CabMsaa` windshield never turn opaque white!).
  - In `ssr_composite.wgsl`, invert the Pass-5 debug guard to `if (debug_view != 0u && debug_view != 4u && debug_view != 7u && debug_view != 8u) { discard; }` so `9u` is always discarded by Pass 6b SSR.

### 3. GTAO Algorithm in D3D7 Left-Handed View Space (`gtao.wgsl` + `gtao_blur.wgsl`)
- **Decision:** Half-resolution `(hdr_w / 2).max(1) × (hdr_h / 2).max(1)` fragment pass reading `t_depth_1x` (`Depth32Float`) and `t_normal_rough` (`Rgba16Float`) via `textureLoad`:
  - **Coordinate system:** OpenKOR uses D3D7 left-handed view space (`+Z` forward into the screen, `view_pos.z > 0`, `+Y` up in view space while screen pixel `Y` points down). Map half-res pixel `px` to full-res center cleanly across odd HDR dimensions via `full_coord = clamp(vec2<i32>((vec2<f32>(px) + vec2<f32>(0.5)) * (full_dims / ao_dims)), vec2(0), full_dims_i - vec2(1))`, `full_uv = (vec2<f32>(full_coord) + vec2<f32>(0.5)) / full_dims`, `ndc = vec4(full_uv.x * 2.0 - 1.0, 1.0 - full_uv.y * 2.0, depth, 1.0)`, `V = normalize(-view_pos)` (`V.z < 0`), `view_norm = normalize(mat3x3(u.view[0..3]) * oct_decode(nr.xy))`, and `linear_view_z(depth) > 0`.
  - Early-out (`return 1.0`) on sky (`depth <= 0.0 || nr.w <= 0.0`) or `view_z > 85.0` (smooth fadeout `65.0..85.0 m`).
  - 4 slice directions × 3 steps per side with deterministic 4×4 Bayer spatial jitter, world radius `1.15 m` (clamped screen radius `3..42 px`), horizon-angle integration projected onto the slice normal plane with depth-discontinuity falloff (`> 1.5 * radius`) so foreground trucks never cast dark halos on distant hills.
  - **Bilateral blur (`gtao_blur.wgsl`):** Two entry points (`fs_blur_h` for `ao_raw -> ao_blur_h`, `fs_blur_v` for `ao_blur_h -> ao_final`) sharing the immutable `gtao_ub` (zero UBO overwrite hazard!), 7-tap Gaussian kernel gated by view-space depth difference `|z_tap - z_center| / max(z_center, 1.0)` and zero weight on sky taps (`tap_depth <= 0.0`).
  - All 3 GTAO passes aggregate under `GTAO_PASS_LABEL = "GTAO"` in `PassProfiler`.

### 4. Energy-Conserving Multi-Mip HDR Bloom (`bloom_downsample.wgsl` + `bloom_upsample.wgsl` + `resolve_post.wgsl`)
- **Decision:** Lazily allocate `BloomTargets` (single `Rgba16Float` mipmapped texture `bloom_tex`, `mip_level_count = max_mips.min(5)`, starting at `(hdr_w / 2).max(1) × (hdr_h / 2).max(1)`) only when `bloom_enabled == true`:
  - **Downsample (`bloom_downsample.wgsl`, zero UBO needed):**
    - Entry point `fs_downsample_first` (`scene_hdr -> bloom mip 0`): 13-tap box-tent filter using `inv_src = 1.0 / vec2<f32>(textureDimensions(t_src))`, per-group Karis average `1 / (1 + luma)` to suppress sub-pixel headlight/wet-road fireflies, soft-knee threshold (`threshold = 1.05`, `knee = 0.50`), NaN/Inf sanitization, and max luminance clamp `<= 32.0`.
    - Entry point `fs_downsample_mip` (`bloom mip k-1 -> bloom mip k`): 13-tap energy-preserving box-tent filter.
  - **Upsample (`bloom_upsample.wgsl`, zero UBO needed):**
    - Guard `if mips >= 2 { for k in (0..=(mips - 2)).rev() { ... } }` (safe on tiny `1×1..3×3` targets where `mips == 1`).
    - 9-tap `3×3` tent filter (`radius = 1.0` texel) reading `bloom mip k + 1` and writing `bloom mip k` with `LoadOp::Load` + hardware additive blend (`One * src + One * dst`).
  - **Pass 9 resolve (`resolve_post.wgsl`):**
    - Dedicated `resolve_post_pipeline` + static 4-slot aligned `resolve_post_ub` covering `(bloom_intensity ∈ {0.0, 0.14}) × (write_luma_alpha ∈ {0, 1})` (zero mid-flush UBO overwrite hazards!) + `resolve_post_bg` binding `t_scene_hdr`, `t_bloom` (`bloom_mip_views[0]` or `1×1` black `dummy_bloom_view`), and `s_linear`. Rebuild `resolve_post_bg` whenever `scene_hdr_view` or `BloomTargets` changes.
    - Combines `hdr = max(scene_hdr, 0) + max(bloom, 0) * bloom_intensity` -> `resolve_linear_shoulder(hdr)` -> `linear_to_srgb(...)`, outputting `.a = dot(srgb, vec3(0.299, 0.587, 0.114))` when `write_luma_alpha != 0u` else `1.0`.
  - **Triggering:** Run `encode_bloom_passes` (aggregated as `BLOOM_PASS_LABEL = "Bloom"`) right before any `LdrPass` whose leading op (`ops[start]`) is `PendingOp::ResolveHdrToLdr { .. }` whenever `bloom_enabled && render_debug_view == RenderDebugView::Off` (covers `resolve_hdr_to_ldr()`, `present()`, `snapshot_scene()`, and `readback(Scene)` consistently; suppressed on all F11 debug views including `ShadowAtlas`).

### 5. 3D-Only `FXAA` (`fxaa.wgsl`) with Clean `PassProfiler` Attribution
- **Decision:** Lazily allocate `fxaa_src_ldr` (`scene_width × scene_height`, `Rgba8Unorm`, `RENDER_ATTACHMENT | TEXTURE_BINDING`) on first active FXAA resolve (`fxaa_active()`), recreating on `resize()` and freeing immediately on `set_fxaa_enabled(false)`, `set_msaa_samples(2|4)`, or `suspend_surface()` (do not thrash/free on transient F11 debug-view toggles).
- **Render-pass split when `fxaa_active()` and `LdrPass` starts with `ResolveHdrToLdr { discard_hdr }`:**
  1. Encode `openkor-hdr-resolve-for-fxaa` (`resolve_post_pipeline`, `write_luma_alpha = 1`, `scene_hdr + bloom -> fxaa_src_ldr`, `LoadOp::Clear(BLACK)`, `StoreOp::Store`), profiled under `"Resolve"`.
  2. Encode dedicated `openkor-fxaa-pass` (`fxaa_pipeline`, FXAA 3.11 reading `fxaa_src_ldr` with precomputed Rec.709 luma in `.a`, edge search up to 6 steps, `edge_threshold = 0.125`, `edge_threshold_min = 0.0625`, `subpix = 0.65`, outputting `alpha = 1.0` into `scene_ldr`), profiled under `FXAA_PASS_LABEL = "FXAA"`.
  3. If trailing ops exist (`start + 1 < end`), encode `openkor-ldr-pass` on `scene_ldr` with `LoadOp::Load` for all 2D HUD/tablo/menus/fonts, profiled under `"LdrUI"` (omitted when no trailing 2D ops follow).
- When `!fxaa_active()`, keep the exact existing single `"Resolve+UI"` render pass (`resolve_post_pipeline` directly into `scene_ldr` + trailing 2D UI + optional `ShadowAtlas` preview).
- **Pipeline compilation:** Compile all 8 new `sample_count = 1` post-process PSOs eagerly in `FramePipeline::new` (zero first-toggle shader hitches).
- **PassProfiler budget:** Register `BLOOM_PASS_LABEL = "Bloom"`, `GTAO_PASS_LABEL = "GTAO"`, and `FXAA_PASS_LABEL = "FXAA"` in `is_aggregated_pass_label()`. Worst-case Ultra frame uses `<= 39` timestamp slots, safely under `MAX_PROFILED_PASSES = 64`.

### 6. Settings, Presets, CLI, and UI (`openkor-ui`, `openkor-app`)
- `OpenKorSettings` adds `bloom: bool`, `ao: bool`, `fxaa: bool` under `[GRAPHICS]` in `openkor.ini`:
  - `Classic`: `bloom = false, ao = false, fxaa = false`
  - `Low` / `Medium`: `bloom = true, ao = false, fxaa = true`
  - `High` / `Ultra`: `bloom = true, ao = !cfg!(target_os = "android"), fxaa = true`
- Pre-Phase-6 `openkor.ini` lacking `bloom`/`ao`/`fxaa` derives defaults from `preset` (`Custom` -> `false` for all three).
- `OpenKorCliShadow` gains `bloom`, `ao`, `fxaa` with `override_bloom`/`override_ao`/`override_fxaa` cleared in `clear_graphics_shadows()`.
- `UiAction::SetOpenKorGraphics` carries `bloom`, `ao`, `fxaa` atomically.
- `graphics_panel.rs` expands `GFX_ROW_COUNT` from `12` to `15` (rows 7–9 right after `"Отражения"`: `"Свечение (Bloom)"`, `"Затенение (AO)"`, `"FXAA (при MSAA Выкл)"`; on Android, row 8 renders `"Выкл (ПК)"` and stepping row 8 is a clean no-op that does not mutate `preset` or rewrite `openkor.ini`). Update existing hardcoded row/scroll assertions in `crates/openkor-ui/src/menus/tests.rs`.
- `openkor` CLI adds `--bloom <on|off>`, `--ao <on|off>`, `--fxaa <on|off>` (accepting `on|off|1|0|true|false`, failing closed on invalid tokens).
- Record `DEV-039` in `docs/DEVIATIONS.md` covering Phase 6.1 post-processing (HDR Bloom, Desktop GTAO, 3D-only FXAA fallback).

## Risks / Trade-offs

- **[Risk] Pass 5 wet roads losing cubemap IBL when `ao = on` and `reflections < High`** → Mitigation: Gate `REFLECTION_FLAG_SSR_ACTIVE` strictly on `desktop_ssr_active()`, while `prepass_ready_this_frame` and `ao_ready_this_frame` drive depth-equal and GTAO.
- **[Risk] Bloom fireflies from bright specular wet-road highlights or headlights** → Mitigation: Level-0 Karis average + soft-knee threshold (`1.05`, knee `0.50`) + NaN/Inf guard + max luminance clamp (`32.0`) + restrained blend weight (`0.14`).
- **[Risk] GTAO halos around trucks against distant sky/hills or crushed wheel arches** → Mitigation: D3D7 `+Z` view-space depth-discontinuity falloff + separable depth-aware bilateral blur + `ao >= 0.28` floor + distance fadeout `65..85 m` + ambient/IBL-only modulation.
- **[Risk] UBO overwrite hazards or `mips - 2` underflow on tiny/multi-pass flushes** → Mitigation: Dual entry points for `gtao_blur.wgsl` and `bloom_downsample.wgsl`, flush-before-overwrite guard in `end_prepass()`, static 4-slot `resolve_post_ub`, and `if mips >= 2` guard on bloom upsample.
- **[Risk] Android VRAM/bandwidth regression** → Mitigation: GTAO is Desktop-only (zero Prepass/AO targets on Android); Bloom and FXAA use zero storage textures and lazy allocation.
