# Proposal

## Why

OpenKOR's renderer (`crates/openkor-render`) is currently constrained by legacy OpenGL ES 3 (`gles`) limits (`wgpu::Limits::downlevel_webgl2_defaults()`), a `Depth24Plus` standard-Z depth buffer that suffers from distant Z-fighting on mountains and road decals, and a single `Rgba8Unorm` `scene_color` target shared across 3D world passes and 2D UI/HUD/readback paths. Executing **Phase 0** of `docs/ROADMAP.md` removes the GLES 3 ceiling, upgrades to `Depth32Float` Reversed-Z, and establishes an explicit `scene_hdr` (`Rgba16Float`) → `scene_ldr` (`Rgba8Unorm`) boundary while preserving 100% pure-Rust `#![forbid(unsafe_code)]`, Direct3D 7 visual parity, and 4-OS portability across Windows (DX12/Vulkan), Linux (Vulkan), macOS (Metal), and Android `arm64-v8a` (Vulkan).

## What Changes

- **BREAKING (Backend Scope)**: Remove the `gles` feature from `crates/openkor-render/Cargo.toml`, collapse the Android Vulkan→GLES fallback path in `crates/openkor-render/src/engine/mod.rs`, replace the GLES 3 `uses-feature` in `android/app/src/main/AndroidManifest.xml` with Vulkan hardware `uses-feature` declarations, and clean stale GLES comments/docs (`README.md`, `README.ru.md`), standardizing exclusively on **Vulkan** (Android `arm64-v8a` / Linux / Windows), **Metal** (macOS / iOS), and **DX12** (Windows).
- Raise `RenderEngine` device limit negotiation in `crates/openkor-render/src/engine/init.rs` from `downlevel_webgl2_defaults()` to `wgpu::Limits::downlevel_defaults().using_resolution(adapter_limits).using_alignment(adapter_limits).or_worse_values_from(&adapter_limits)` (zeroing all three unused `max_storage_textures_*` fields), unlocking Vulkan 1.1 compute/storage headroom safely across mid-range Android GPUs (Adreno/Mali/Xclipse).
- Migrate `scene_depth` from `Depth24Plus` to `Depth32Float` (`RENDER_ATTACHMENT | TEXTURE_BINDING`) with hardware **Reversed-Z** (`near = 1.0`, `far = 0.0`) encapsulated strictly inside `openkor-render` (CPU `f64` projection row-2 reversal `w_row - z_row`, inverted `CompareFunc`, flipped and `Depth32Float`-recalibrated `decal_depth_bias`, inverted viewport depth bounds, and remapped `Clear`/`XYZRHW` depths) so `openkor-scene` D3D7 projections and mirror anchor math stay untouched.
- Add per-texture `wgpu::TextureFormat` tracking on `GpuTexture` and split the monolithic `scene_color` into 3D **`scene_hdr` (`Rgba16Float`, with optional `scene_hdr_msaa`)** and 2D/UI **`scene_ldr` (`Rgba8Unorm`, `1×`)**, probing `MULTISAMPLE_RESOLVE` strictly on `Rgba16Float` (never `Depth32Float`) and `MULTISAMPLE_X2`/`MULTISAMPLE_X4` on both `Rgba16Float` and `Depth32Float`.
- Introduce an explicit `RenderEngine::resolve_hdr_to_ldr()` boundary (strict `[0..1]` clamped identity blit in Phase 0, coalesced into a single `LdrPass` with post-resolve 2D/overlay draws), with discard-preserving auto-resolve on `present()` and state-preserving auto-resolve on mid-frame `readback(Scene)`, `readback_downsampled(Scene)`, `snapshot_scene`, and `overlay_draw_triangles` when `hdr_dirty` is set; route in-world 2D draws (`BACKFILES`, `frame.sprites_2d`, Pass 5.25b side-mirror bezels before Pass 5.5 3D cab) to `scene_hdr` and full-screen 2D/UI/`present_2d`/`GrabbedScene`/`.pl1` thumbnails/`F6` PNG readbacks to `scene_ldr`.
- Make `capture_glass_refraction` (`txr\glass_env.txr`) format-safe against `scene_hdr` (resolving `scene_hdr_msaa` first and validating `GpuTexture::format`), and wire `LiveGameSession::render` and `GpuLoadStep::WarmupGpuScene` in `crates/openkor-app` to invoke `resolve_hdr_to_ldr()` after 3D rendering.
- Add deterministic offscreen `wgpu` golden regression coverage for Reversed-Z depth precision, `scene_hdr` → `scene_ldr` identity parity, MSAA resolve/discard stats, `capture_glass_refraction`, and mirror/cab/UI layering.

### Out of Scope

- No sRGB texture upload (`Rgba8UnormSrgb`), linear CPU mipmap conversion, `ResolveLinear` non-linear tone mapping / sRGB OETF, or D3D7 combiner decomposition (deferred atomically to **Phase 2** so Phase 0 maintains exact D3D7 gamma parity).
- No `No LOD`, Render Scale, `openkor.ini`, or Graphics Settings UI (deferred to **Phase 1**).
- No `SemanticMaterial`, `Vertex3D`/`Vertex2D` split, modular `.wgsl` files, `PreparedRenderFrame`, clustered lighting, dynamic shadows, cubemap, SSR, bloom, or GTAO (deferred to **Phases 2–7**).
- No changes to headless simulation crates (`openkor-scene`, `openkor-world`, `openkor-physics`, `openkor-ai`), `.pl1` saves, `.tr` replays, `TRUCK.INI`, or `openkor-oracle`.

## Capabilities

### New Capabilities

<!-- None: Phase 0 evolves the existing rendering and app-session capabilities in place. -->

### Modified Capabilities

- `rust-render`: Remove `gles` backend and lift limits to Vulkan-1.1-safe `downlevel_defaults`, migrate depth to `Depth32Float` Reversed-Z inside `openkor-render`, probe MSAA on `Rgba16Float`/`Depth32Float`, track per-texture `wgpu::TextureFormat`, and enforce the explicit `scene_hdr` → `scene_ldr` resolve boundary with HDR-safe `capture_glass_refraction` and TBDR discard parity.
- `rust-app`: Invoke `RenderEngine::resolve_hdr_to_ldr()` between `LiveWorldRenderer::render` (3D world + in-world 2D mirror bezels + 3D cab) and post-3D `snapshot_scene` / `readback_downsampled` / `UiRenderer::submit` / `F6` PNG readback while remaining Oracle-invariant.

## Impact

- **Affected crates & files**: `crates/openkor-render` (`Cargo.toml`, `src/lib.rs`, `src/engine/{init,mod,resources,submit}.rs`, `src/shaders.rs`, `src/math.rs`, `src/ui_renderer.rs`, `tests/gpu_offscreen.rs`), `crates/openkor-app` (`src/live_game/session/{mod,loading}.rs`, `src/movie_player.rs`), `android/app/src/main/AndroidManifest.xml`, and documentation (`README.md`, `README.ru.md`).
- **Crate DAG & safety**: Zero new workspace dependencies, zero changes to headless domain crates, strict `#![forbid(unsafe_code)]` preserved across all 17 crates.
- **4-OS portability**: Hardware Vulkan (Android `arm64-v8a` / Linux / Windows), Metal (macOS), and DX12 (Windows) remain first-class; offscreen software fallback continues to work in CI/tests.
