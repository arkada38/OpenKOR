## MODIFIED Requirements

### Requirement: Optional Desktop Depth + Normal/Roughness Prepass and Single-Pass Depth Resolve
`RenderEngine` SHALL lazily allocate Desktop-only (`!cfg!(target_os = "android")`) Prepass and Depth Resolve targets only when Desktop GTAO or `ReflectionQuality::High`/`Ultra` is active, packing `normal_rough` (`Rgba8Unorm`) as `(oct_normal.xy * 0.5 + 0.5, ssr_roughness, coverage_alpha)` (`<= 0.45` wet road, `1.0` otherwise), resolving MSAA Reversed-Z depth via one `textureNumSamples` `@builtin(frag_depth)` pass when `msaa_samples > 1`, and allocating zero targets on Android or when inactive.

#### Scenario: Desktop Prepass and Depth Resolve run at 4x and 1x MSAA while Off/Low/Medium stay zero-prepass TBDR
- **WHEN** an offscreen `RenderEngine` on Desktop enables `ReflectionQuality::High` (at `4×` and `1×` MSAA), runs `begin_prepass` / `draw_3d` (non-blended opaque + A2C cutout + wet road, including retail opaque stage-1 reflective roads) / `end_prepass`, then Pass 5 (color-only clear, sky with forced `z_enable = false` and no depth clear, opaque draws) and Pass 7 (`PostSsr1x`, starting with blended Z-writers after SSR), and later switches to `ReflectionQuality::Medium` (`ao = false`) and `Off`
- **THEN** at `4×` MSAA, `Prepass` resolves `Rgba8Unorm` `normal_rough_msaa` (`StoreOp::Discard`) into `normal_rough_1x` and `DepthResolve` writes closest Reversed-Z (`max`) depth into `scene_depth_1x` with `0` storage textures and `<= 2` SSBOs/stage, and Pass 5 discards both `scene_hdr_msaa` and `scene_depth`; at `1×` MSAA, `DepthResolve` is skipped and Pass 5 preserves `scene_depth` via `StoreOp::Store` for Pass 6/7/8; blended Z-writers render at the start of Pass 7 (`PostSsr1x`, after SSR) in both `4×` and `1×` MSAA with zero SSR bleed over bushes/fences/pedestrians; `msaa_seed_blits == 0` in both modes; direct non-prepass calls stay unaffected; and switching to `Medium` (`ao = false`)/`Off` frees Prepass/SSR targets cleanly

## ADDED Requirements

### Requirement: Compact 32-Bit `Rgba8Unorm` Prepass, SSR-Only `cab_1x`, and Split Single-Mip Hi-Z Targets
`RenderEngine` SHALL allocate `PrepassTargets::normal_rough` (`1x` and MSAA) as 32-bit `Rgba8Unorm` (octahedral normals packed via `oct_encode * 0.5 + 0.5`, clear `(0.5, 0.5, 1.0, 0.0)`, unpacked via `nr.xy * 2.0 - 1.0`), allocate `cab_1x` strictly in `SsrTargets` (with `begin_cab_msaa_pass` preserving the active phase on `false`), split Hi-Z into single-mip `R32Float` `depth_hiz_0`/`depth_hiz_1`, and expose `estimated_target_vram_bytes()`.

#### Scenario: Compact Prepass, standalone GTAO VRAM savings, and split Hi-Z preserve SSR and GTAO accuracy
- **WHEN** an offscreen Desktop `RenderEngine` enables (a) standalone GTAO (`reflections = Medium`, `ao = true`, `4× MSAA`) and (b) full Desktop SSR (`reflections = High`, `ao = true`, `4× MSAA`), renders wet-road SSR, GTAO crevices, and `RenderDebugView::Normals`, and queries `estimated_target_vram_bytes()`
- **THEN** standalone GTAO allocates zero `cab_1x` or SSR/Hi-Z targets and uses 32-bit `Rgba8Unorm` `normal_rough` (50% smaller than `Rgba16Float`), `begin_cab_msaa_pass()` returns `false` without dropping `PostSsr1x` back to `Scene`, SSR builds `depth_hiz_0` and `depth_hiz_1` on separate single-mip textures with zero same-texture mip-blit hazards and `<= 2` SSBOs/stage / `0` storage textures, `Normals`, GTAO, and wet-road SSR reflections remain accurate, and `estimated_target_vram_bytes()` reflects exact allocated target memory

### Requirement: TBDR Render-Pass Fusion for SSR Composite, Cab Composite, and Consecutive `PostSsr1x` Passes
When `ExecuteSsr { run_composite: true }` or `CabMsaaPass { closed: true }` is immediately followed by `PostSsr1xPass` in `segments`, `RenderEngine` SHALL fuse the composite draw into the start of `PostSsr1xPass` using depth-compatible (`depth_write_enabled: false`, `Always`) pipelines, coalesce adjacent `PostSsr1xPass` segments with zero intervening segments (never crossing `CaptureGlassRefraction`), record `PassStoreStats::fused_composite_passes`, and preserve standalone fallbacks.

#### Scenario: SSR Composite and Cab Composite fuse cleanly into PostSsr1x without extra full-res HDR passes
- **WHEN** an offscreen Desktop `RenderEngine` (`4× MSAA`, `ReflectionQuality::High`) executes Prepass, Pass 5 opaque world, Pass 6 SSR (`run_composite = true`), Pass 7 `PostSsr1x` transparents, Pass 8 `CabMsaa`, and a trailing `PostSsr1x` top mirror (with clustered culling hoisted upfront), and in a second run calls `execute_ssr` with no following `PostSsr1x`
- **THEN** the live-shaped frame fuses both Pass 6b SSR composite and Pass 8 Cab composite into their following `PostSsr1x` passes (`last_flush_stats().fused_composite_passes == 2`) with zero extra full-res `scene_hdr` passes, `msaa_seed_blits == 0`, identical visual output on wet roads, transparents, cab, and top mirror, and the standalone `execute_ssr` test still executes Pass 6b cleanly with `fused_composite_passes == 0`

### Requirement: HiDPI-Aware Automatic 3D Render Scale Resolution in `RenderEngine`
`crates/openkor-render` SHALL provide `resolve_auto_render_scale(scene_w, scene_h)` (`<= 1920` → `1.00`, `1921..=2560` → `0.85`, `> 2560` → `0.67`) in `types.rs` and support `RenderConfig::auto_render_scale` (default `false`) plus `RenderEngine::set_auto_render_scale(bool) -> f32`, automatically recalculating internal 3D `hdr_size()` on initialization and `resize()` while keeping `scene_ldr`, UI, and explicit `set_render_scale(f32)` overrides exact.

#### Scenario: Auto render scale adapts internal HDR dimensions across 1080p, 1440p, and 4K Retina resizes
- **WHEN** an offscreen `RenderEngine` enables `set_auto_render_scale(true)` and resizes across `1920×1080`, `2560×1440`, and `3024×1964`, then calls explicit `set_render_scale(0.75)`
- **THEN** `render_scale()` resolves to `1.00` (`1920×1080`), `0.85` (`2176×1224`), and `0.67` (`2026×1316`) while `scene_size()` stays native, and calling `set_render_scale(0.75)` disables `auto_render_scale()` and locks `hdr_size()` to `75%` across subsequent resizes
