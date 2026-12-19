# Proposal

## Why

OpenKOR's renderer currently inherits a Direct3D 7 fixed-function architecture: a 76-byte monolithic `GpuVertex`, a 1424-byte per-draw `DrawUniforms` block bound on every draw call, gamma-space 3D shading with identity HDR resolve, monolithic inline WGSL in `shaders.rs`, static vertex slabs that fall back to CPU dynamic compilation whenever weather palette slots `4`/`8` change, and ~40 per-frame `&mut SceneGraph` node/material save-and-restore mutations during rendering. Replacing this core now unlocks Clustered Forward+ per-pixel lighting (Phase 3), side-effect-free dynamic shadows (Phase 4), reflections/SSR (Phase 5), and GPU instancing/PBR modding (Phase 7) on a single unified, mobile-friendly pipeline.

## What Changes

- **Compact `Vertex3D` / `Vertex2D` Split & Dedicated 2D Pipeline (`openkor-render`)**:
  - Replace the 76-byte `GpuVertex` with a 36-byte `Vertex3D` (`pos: Float32x3`, `normal: Snorm8x4`, `color: Unorm8x4`, `uv0: Float32x2`, `uv1: Float32x2`) for 3D scene geometry and a 28-byte `Vertex2D` (`pos: Float32x2`, `uv: Float32x2`, `color: Unorm8x4`, `uv_clamp: Unorm16x4`) for `draw_2d_quads` / `UiRenderer`, decoupling 2D `sharp_2d` UI quads onto a lean `ui_2d.wgsl` pipeline.
  - Add a shared WGSL screen-space cotangent frame helper (`dpdx`/`dpdy`) for future normal/ripple perturbation without expanding `.b3d` vertex buffers.
- **`SemanticMaterial`, `SurfaceFlags`, `materials.ini` & MSAA `alpha_to_coverage` (`openkor-render`)**:
  - Classify retail `.b3d`/`.res` materials in `SceneAssetBank` (where `TextureAlphaKind` is known, preserving headless `openkor-scene` layering) into `SurfaceClass` (`Standard`, `CarPaint`, `Road`, `Water`, `Foliage`, `Glass`, `Emissive`, `Decal`) + `SurfaceFlags` (`u32`) bitmask, layered with optional `materials.ini` overrides parsed via `openkor-formats::ini` over `Vfs` (`--mod-dir` compatible).
  - Default `CarPaint` to grounded satin/matte roughness (`0.55`, `clearcoat = 0.0`), restrict `decal_depth_bias` strictly to `IS_DECAL`, and enable hardware `alpha_to_coverage` (`blend = None`, `fwidth`-scaled alpha) on `OpaqueCutout` foliage/fences strictly when `msaa_samples > 1` (falling back to fragment `discard` at `msaa == 1` and depth-only passes).
- **Atomic sRGB → Linear Shading, `ResolveLinear` Tone Mapping & Static-Slab Palette Decoupling (`openkor-render`, `openkor-scene`)**:
  - Upgrade CPU mipmap generation in `pixels.rs` to sRGB-correct RGB filtering (`sRGB -> linear -> 2×2 box -> sRGB`, keeping alpha linearly averaged) for albedo textures while keeping linear box filtering for data/UI textures.
  - Upload 3D albedo textures and `SceneAssetBank` in-world 2D textures (`BACKFILES`, in-world `MASKFILES`) as hardware-decoded `Rgba8UnormSrgb`, while keeping `UiRenderer` packs (`esc16`/`ind16`/`LOAD`, including Pass 5.25b bezels), `.fon`/`.sft` fonts, and `V8U8`/data textures in `Rgba8Unorm`, with `ui_2d.wgsl` honoring per-texture `tex_is_srgb` and `TARGET_IS_HDR` so all 4 HDR/LDR × sRGB/Linear combinations stay color-space exact.
  - Linearize `RenderEngine::clear()` colors (keeping `clear_ldr()` in sRGB), evaluate 2-stage texture combiners, vertex/material/fog/light colors, and `tex_factor` in unclamped linear HDR space, activate `ResolveLinear` tone mapping (`exposure` + `k = 0.95` linear-preserving shoulder preserving `[0, 0.95]` cleanly and compressing HDR `> 1.0` smoothly + sRGB OETF) inside `resolve_hdr_to_ldr()`, and keep `capture_glass_refraction` (`glass_env.txr`, including its wet tint constant) color-space consistent.
  - Decouple dynamic weather/unlit palette tints (including shared palette slots `4` and `8`, for uniform-color static meshes where `vertex_kind != 1`) from baked static vertex slabs by baking neutral tint into slabs and supplying per-instance linear tint via `@group(2)` `ObjectInstance::tint_rgba` -> `VsOut`, keeping static road and unlit geometry GPU-resident across weather and lightning transitions.
- **Modular WGSL, 3 Stage-Split Bind Groups, `FrameTargets`, `FramePipeline` & `PassProfiler` (`openkor-render`, `openkor-ui`, `openkor-app`)**:
  - Split monolithic `shaders.rs` into modular `.wgsl` files under `crates/openkor-render/shaders/` composed in pure Rust with WGSL `override` constants and unit tests verifying WGSL compilation and Rust ↔ WGSL struct layout parity.
  - Replace per-draw 1424-byte `DrawUniforms` with 3 stage-split bind groups obeying the Vulkan 1.1 `<= 2` SSBOs/stage budget: `@group(0)` Frame/View (`FrameUniforms` with dynamic offset for multi-view/multi-fog batching, `prev_view_proj`, `frame_index`, plus 2 `FRAGMENT`-only read-only SSBOs: `lights` & `cluster_data`), `@group(1)` pure Textures & Samplers (`t_tex0`/`s_tex0`/`t_tex1`/`s_tex1`, never invalidated by uniform growth), and `@group(2)` Object & Material (`1` `VERTEX`-only read-only `ObjectInstance` SSBO + dynamic-offset `MaterialUniforms` `<= 256 B`).
  - Extract `FrameTargets` and `FramePipeline` (lifecycle, resize/MSAA/render-scale/suspend, TBDR `StoreOp::Discard`, safe loading-screen PSO warmup) plus `PassProfiler` (CPU pass timings always active + strictly optional `wgpu::Features::TIMESTAMP_QUERY` via `RenderPassDescriptor::timestamp_writes` and non-blocking multi-slot readback), displayed side-by-side with Light Inspector in `dev_menu` (`F11`) Tab 5.
- **Immutable `SceneOverrides` & `PreparedRenderFrame` (`openkor-scene`, `openkor-render`, `openkor-app`)**:
  - Add headless read-only `SceneOverrides` in `openkor-scene` (transform, switch, visibility, `EnvFog`, `Light`, and stage-0/stage-1 material overrides via deterministic `BTreeMap`s) consumed by `collect_visible_interpolated_with_overrides` and `compile_scene_draws_with_overrides`.
  - Build `PreparedRenderFrame` once per frame in `LiveWorldRenderer` so sky, weather, `Faza8Key`, vehicles, cab interior, chase panel, and rear-view mirrors execute read-only traversals over `(&SceneGraph, &SceneOverrides)` with zero `&mut SceneGraph` mutations during rendering.

### Out of Scope

- Clustered Forward+ compute light culling, >8 per-pixel lights, hemisphere ambient, reworked headlight beams, and `OffscreenLamps` index (Phase 3).
- Sun/moon CSM, headlight/spotlight shadow atlases, `blobShadows=auto`, and splitting `TerrainRenderer::last_solid_trees` for shadow views (Phase 4).
- Optional Depth/Normal Prepass, single Depth Resolve, environment cubemap probe, procedural puddles, and SSR (Phase 5).
- HDR Bloom, GTAO/SSAO, volumetric light beams, FXAA, and map line AA (Phase 6).
- GPU instancing batch consolidation and sidecar `*_normal.png` / `*_roughness.png` PBR texture overlays (Phase 7).
- Any changes to 60 Hz deterministic simulation/physics, `.pl1` saves, `.tr` replays, `TRUCK.INI`, or Oracle v2 snapshots.

## Capabilities

### New Capabilities

None — all Phase 2 requirements extend existing subsystem specifications.

### Modified Capabilities

- `rust-scene`: Read-only `SceneOverrides` traversal/compilation API and palette-tint-decoupled `StaticMeshKey` classification.
- `rust-render`: Compact `Vertex3D`/`Vertex2D` split, modular `.wgsl` shader composition, 3 stage-split bind groups (`<= 2` SSBOs/stage), `SemanticMaterial`/`SurfaceFlags`/`materials.ini` + MSAA `alpha_to_coverage` + `IS_DECAL`-only bias, atomic sRGB→linear shading + `ResolveLinear` tone mapping + sRGB mipmaps, `FrameTargets`/`FramePipeline`/`PassProfiler`, and updated linear-HDR golden verification policy.
- `rust-ui`: Display of `PassProfiler` CPU/optional-GPU pass timings in `dev_menu` (`F11`) via headless `HudSnapshot` telemetry.
- `rust-app`: `PreparedRenderFrame` read-only scene traversal in `LiveWorldRenderer`, `materials.ini` loading via `Vfs`/`--mod-dir`, loading-screen pipeline warmup, and wiring `PassProfiler` snapshots into `HudSnapshot`.

## Impact

- **Pure-Rust & 4-OS Portability**: 100% pure Rust (`#![forbid(unsafe_code)]`, zero `unsafe`, zero new third-party dependencies, zero `serde`/`toml`). Respects Vulkan 1.1 mobile limits (`<= 2` SSBOs per shader stage, `TIMESTAMP_QUERY` strictly opt-in with silent CPU-only fallback on Android/Metal adapters without GPU timestamps), running identically on Windows (DX12/Vulkan), Linux (Vulkan), macOS (Metal), and Android (Vulkan).
- **Affected Crates**: `crates/openkor-scene`, `crates/openkor-render`, `crates/openkor-ui`, `crates/openkor-app`.
- **Golden Test Policy**: Switching 3D shading from gamma-space identity to linear HDR + `ResolveLinear` shifts midtone lighting blends intentionally (documented as `DEV-033` in `docs/DEVIATIONS.md`); offscreen golden tests update assertions to validate linear-HDR lighting, tone-mapped sRGB output, `alpha_to_coverage`, and deterministic readbacks.
