# Spec Delta: rust-render

## MODIFIED Requirements

### Requirement: Per-Texture Format Tracking and Explicit HDR-to-LDR Boundary
`RenderEngine` SHALL track per-texture `TextureFormat` (`Rgba8UnormSrgb` for 3D albedo and in-world 2D; `Rgba8Unorm` for UI, fonts, `scene_ldr` masks, and data), shade 3D in linear `scene_hdr` (`Rgba16Float`), and apply `ResolveLinear` tone mapping + sRGB OETF inside idempotent `resolve_hdr_to_ldr()` into `scene_ldr`, preserving depth on mid-frame readbacks and color-space parity on `glass_env`.

#### Scenario: In-world 2D bezels stay behind 3D cab on scene_hdr while post-resolve UI renders on scene_ldr
- **WHEN** a frame clears `scene_hdr` via `clear()`, uploads an `Rgba8UnormSrgb` 3D albedo texture alongside a `UiRenderer` `Rgba8Unorm` in-world 2D bezel, renders 3D world + bezel + overlapping 3D cab into `scene_hdr`, invokes `resolve_hdr_to_ldr()`, captures `snapshot_scene()`, and submits a `Rgba8Unorm` UI quad onto `scene_ldr`
- **THEN** `clear()` linearizes sky color on `scene_hdr`, the `Rgba8Unorm` bezel linearizes cleanly via `tex_is_srgb == 0` behind the 3D cab without double-gamma, `resolve_hdr_to_ldr()` applies `ResolveLinear` (`k = 0.95` shoulder + sRGB OETF, keeping `[0, 0.95]` within `<= 1–2` LSB and compressing HDR `> 1.0` smoothly) while discarding transient HDR MSAA/depth, `snapshot_scene()` captures tone-mapped `scene_ldr`, and post-resolve UI quads render verbatim on `scene_ldr`

#### Scenario: Mid-frame scene readback and downsampled readback preserve depth for subsequent 3D draws
- **WHEN** a test draws a depth-writing 3D surface, calls `readback(ReadbackSource::Scene)` or `readback_downsampled(ReadbackSource::Scene, ...)` without calling `resolve_hdr_to_ldr()` or `present()`, and then draws a coplanar `IS_DECAL` strip with `z_enable = true && !z_write_enable`
- **THEN** the readback auto-resolves `scene_hdr` to `scene_ldr` via `ResolveLinear` with `discard_hdr = false` (retaining `scene_depth` and `scene_hdr_msaa`), returns valid tone-mapped pixels from `scene_ldr`, and the subsequent coplanar decal tests against the preserved depth buffer accurately

#### Scenario: Glass refraction capture stays format-safe when scene_hdr is Rgba16Float
- **WHEN** `capture_glass_refraction(target)` is invoked mid-frame after linear 3D rendering into `scene_hdr` (under `1x` and `4x` MSAA) targeting an `Rgba8UnormSrgb` or `Rgba8Unorm` `glass_env` texture
- **THEN** `RenderEngine` resolves `scene_hdr_msaa` into `scene_hdr`, blits `scene_hdr` through a format-matching `glass_env_target` applying `ResolveLinear` (hardware sRGB encode for `Rgba8UnormSrgb` or explicit sRGB OETF for `Rgba8Unorm`), copies cleanly into `target` without format mismatch errors, and preserves consistent glass color without double-gamma

### Requirement: Phase 0 Offscreen Reversed-Z and HDR-to-LDR Golden Verification
`crates/openkor-render` SHALL include deterministic offscreen `wgpu` regression tests verifying distant Reversed-Z depth separation (`Depth32Float`), `IS_DECAL`-scoped decal depth bias, linear-HDR lighting with `ResolveLinear` sRGB output across `1x` and `4x` MSAA (including `alpha_to_coverage` cutouts), and byte-identical repeated readbacks.

#### Scenario: Distant coplanar decal and HDR-to-LDR readback stay deterministic across repeated runs
- **WHEN** an offscreen `RenderEngine` renders distant surfaces (`z = 990 m` vs `z = 992 m` with `near = 1.0`, `far = 2200.0`), an `IS_DECAL` coplanar strip, an `OpaqueCutout` foliage quad (at `1x` and `4x` MSAA), a lit HDR highlight (`> 1.0`), an in-world 2D overlay, and a post-resolve UI quad across two independent runs
- **THEN** the nearer distant surface cleanly occludes the farther surface without Z-fighting, `IS_DECAL` stays visible without biasing non-decal transparents, `4x` MSAA uses `alpha_to_coverage` smoothly while `1x` falls back to cutout `discard`, HDR highlights compress smoothly without NaN or clipping artifacts, and repeated runs produce byte-identical `RGBA8` readbacks

## ADDED Requirements

### Requirement: Compact Vertex3D and Vertex2D Geometry Split
`crates/openkor-render` SHALL replace the 76-byte monolithic `GpuVertex` with a compact 36-byte `Vertex3D` (`pos: Float32x3`, `normal: Snorm8x4`, `color: Unorm8x4`, `uv0: Float32x2`, `uv1: Float32x2`) for 3D rendering and a 28-byte `Vertex2D` (`pos: Float32x2`, `uv: Float32x2`, `color: Unorm8x4`, `uv_clamp: Unorm16x4`) routed through a dedicated `ui_2d.wgsl` pipeline, plus a shared WGSL screen-space cotangent frame helper.

#### Scenario: 3D geometry packs into 36 bytes and 2D sharp UI quads pack into 28 bytes cleanly
- **WHEN** `SceneSubmitter` uploads static/dynamic 3D meshes and `UiRenderer` submits `sharp_2d` font/sprite quads via `draw_2d_quads_scissored`
- **THEN** `Vertex3D` stride is strictly `36` bytes with full `f32` world-tiled UVs, `Vertex2D` stride is strictly `28` bytes preserving sub-texel `uv_clamp` anti-bleed on `sharp_2d` UI fonts/sprites, `ui_2d.wgsl` executes independently of the 3D shader, and WGSL compilation validates the shared cotangent frame helper

### Requirement: Semantic Material Classification, SurfaceFlags, and materials.ini Overrides
`SceneAssetBank` SHALL classify cluster materials into `SemanticMaterial` (`SurfaceClass` + `SurfaceFlags` `u32`) using `TextureAlphaKind`, defaulting `CarPaint` to matte/satin roughness (`0.45..=0.65`, `clearcoat = 0.0`), layering optional `materials.ini` overrides via `openkor-formats::ini` and `Vfs`, scoping `decal_depth_bias` strictly to `IS_DECAL`, and enabling `alpha_to_coverage` on `OpaqueCutout` strictly when `msaa_samples > 1`.

#### Scenario: Retail materials classify deterministically and honor materials.ini overrides and MSAA cutout rules
- **WHEN** `SceneAssetBank` registers retail road, vehicle paint, foliage cutout, water, glass, and decal materials alongside a `Vfs` `materials.ini` override and renders at `1x` and `4x` MSAA
- **THEN** vehicle paint defaults to satin/matte roughness (`0.45..=0.65`) with zero mirror clearcoat unless overridden by `materials.ini`, only `IS_DECAL` batches receive `decal_depth_bias`, `OpaqueCutout` foliage/fences use `alpha_to_coverage` (`blend = None`, `fwidth`-scaled alpha) strictly at `msaa_samples > 1` and fall back to fragment `discard` (`alpha <= 15/255`) at `1x`, and malformed `materials.ini` entries fall back safely without panicking

### Requirement: sRGB-Correct CPU Mipmaps and Static-Slab Palette Tint Decoupling
`crates/openkor-render` SHALL generate CPU mipmaps for sRGB albedo textures in linear space (`sRGB -> linear -> 2×2 box -> sRGB`) while keeping linear box filtering for non-sRGB data/UI textures, and SHALL keep static GPU vertex slabs resident across dynamic weather palette changes (slots `4` and `8`) by forwarding per-object linear tint via `@group(2)` `ObjectInstance::tint_rgba`.

#### Scenario: sRGB mipmaps avoid gamma darkening and static slabs survive weather palette transitions
- **WHEN** a checkerboard albedo texture generates mipmaps under sRGB vs linear mode, and a cluster static slab with palette-tinted road/unlit geometry renders before and after shared palette slots `4` and `8` change
- **THEN** sRGB mip level 1 averages `0.0` and `1.0` texels to `~0.735` (`~188/255`) rather than gamma-dark `128/255`, static slabs are not invalidated or downgraded to dynamic CPU compilation on palette changes, and rendered output reflects the updated linear tint via `@group(2)`

### Requirement: Modular WGSL Shaders and Three Stage-Split Bind Groups
`crates/openkor-render` SHALL compose modular `.wgsl` files from `crates/openkor-render/shaders/` in pure Rust with WGSL `override` constants and bind 3D passes via three stage-split bind groups obeying the `<= 2` SSBOs/stage limit: `@group(0)` Frame/View (dynamic `FrameUniforms` + 2 `FRAGMENT` read-only SSBOs), `@group(1)` pure Textures/Samplers, and `@group(2)` Object/Material (`1` `VERTEX` read-only SSBO + dynamic `MaterialUniforms`).

#### Scenario: Modular WGSL compiles cleanly and honors struct parity and Vulkan 1.1 SSBO limits
- **WHEN** `openkor-render` unit and GPU tests compose and validate all shader modules and bind-group layouts
- **THEN** every `.wgsl` module compiles under `wgpu`/naga without errors, Rust ↔ WGSL byte sizes and field offsets match strictly, no shader stage binds more than 2 storage buffers, and `RenderEngine` initializes cleanly under Vulkan 1.1 mobile limits

### Requirement: FrameTargets, FramePipeline Warmup, and PassProfiler Telemetry
`crates/openkor-render` SHALL encapsulate render-target lifecycle (resize, MSAA, render scale, suspend/resume, TBDR `StoreOp::Discard`) in `FrameTargets`, expose `FramePipeline::warmup_core_pipelines` for safe loading-screen PSO pre-warming without `unsafe` caches, and provide `PassProfiler` reporting per-pass CPU timings and strictly optional `TIMESTAMP_QUERY` GPU timings when supported by the adapter.

#### Scenario: FrameTargets lifecycle, PSO warmup, and PassProfiler work across adapters with or without GPU timestamps
- **WHEN** `RenderEngine` runs `warmup_core_pipelines()`, executes a multi-pass frame with `PassProfiler` enabled on adapters with and without `wgpu::Features::TIMESTAMP_QUERY`, resizes, toggles MSAA/render scale, and suspends/resumes
- **THEN** core 3D, 2D, and resolve pipelines compile without validation errors, `PassProfiler` always reports finite non-negative CPU pass durations and populates GPU durations only when `TIMESTAMP_QUERY` is supported (silently `None` otherwise), and target recreation preserves textures and static slabs
