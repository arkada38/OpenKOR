# Proposal

## Why

With Phases 0–6 complete, OpenKOR renders clustered lighting, CSM + spotlight shadows, dynamic cubemap/SSR puddles, GTAO, Bloom, FXAA, and atmospheric fog across all 4 target OSes — but HiDPI / 3K–4K Retina displays still incur avoidable GPU VRAM and DRAM memory-bandwidth pressure (64-bit `Rgba16Float` MSAA Prepass targets, an unused `cab_1x` target during standalone GTAO, cross-mip same-texture Hi-Z barriers, separate full-res `Rgba16Float` `Load+Store` render passes for SSR Composite and Cab Composite right before `PostSsr1x`, and `100%` 3D HDR scale at 3K/4K Retina under `Medium`/`High`/`Ultra`). Milestone 7.1 eliminates these concrete GPU bandwidth bottlenecks while keeping visual fidelity, 100% native-sharp 2D HUD/UI, `Classic` parity, and Oracle v2 determinism untouched.

## What Changes

- **Compact 32-bit `Rgba8Unorm` Prepass Target (`openkor-render`)**: Switch `PrepassTargets` (`normal_rough_1x` and `normal_rough_msaa`) from 64-bit `Rgba16Float` to 32-bit `Rgba8Unorm` (packing octahedral normals via `oct_encode * 0.5 + 0.5`, wet-road roughness, and cutout coverage, with Prepass clear `(0.5, 0.5, 1.0, 0.0)` and `oct_decode(nr.xy * 2.0 - 1.0)` in `gtao.wgsl`, `ssr.wgsl`, and `ssr_composite.wgsl`), cutting MSAA 2×/4× Prepass VRAM and DRAM bandwidth by 50%.
- **SSR-Only `cab_1x` Allocation, Unbroken Single-Pass MSAA Standalone GTAO & Split Single-Mip Hi-Z (`openkor-render`, `openkor-app`)**: Move `cab_1x` from `PrepassTargets` to `SsrTargets` and keep standalone Desktop GTAO (`prepass_active && !ssr_active`) inside an unbroken MSAA `ScenePass` after Pass 5 opaque draws (clearing prepass/AO flags via `execute_ssr_pass()` without splitting into `PostSsr1x` / `CabMsaa`, preserving 4× MSAA transparents, mirrors, and 3D cabin while saving both the unused full-res `Rgba16Float` `cab_1x` target and an extra MSAA resolve). Also guard `begin_cab_msaa_pass()` before `end_active_render_phase()` so `1×` MSAA / non-SSR callers stay cleanly in their current phase, and split `depth_hiz` into two separate single-mip `R32Float` textures (`depth_hiz_0` 1/2, `depth_hiz_1` 1/4, bound at `@binding(7)` and `@binding(8)` in `ssr.wgsl`) to eliminate cross-mip same-texture hazard barriers on Metal/Vulkan.
- **TBDR Render-Pass Fusion & GTAO Inner-Loop Optimization (`openkor-render`)**:
  - Fuse Pass 6b (`SSR Composite`) into the start of Pass 7 (`PostSsr1x`) using a depth-compatible `ssr_composite_depth_pipeline` (`Depth32Float`, `depth_write_enabled: false`, `depth_compare: Always`) whenever `ExecuteSsr { run_composite: true }` is immediately followed by `PostSsr1xPass`, eliminating one full-res `Rgba16Float` `Load+Store` round-trip per rainy frame (retaining standalone Pass 6b when no `PostSsr1xPass` follows).
  - Fuse Pass 8 (`CabComposite`) into the start of the trailing top-mirror `PostSsr1xPass` whenever `CabMsaaPass { closed: true }` is immediately followed by `PostSsr1xPass` (noting that `PendingOp::CullClusteredView` is already hoisted upfront before all render passes) using a depth-compatible `cab_composite_depth_pipeline`, eliminating a second full-res `Rgba16Float` `Load+Store` round-trip in cab view.
  - Coalesce consecutive `1×` `PostSsr1xPass` segments when no intervening segment (such as `CaptureGlassRefraction`, `CabMsaaPass`, `ExecuteSsr`, `LdrPass`, or `ScenePass`) sits between them, and replace full `mat4x4` per-tap reconstruction inside `gtao.wgsl`'s 18-tap loop with 4-FMA scalar projection math.
  - Expose `PassStoreStats::fused_composite_passes` and `RenderEngine::estimated_target_vram_bytes()` for deterministic automated verification.
- **HiDPI-Aware `Auto` 3D Render Scale (`openkor-render`, `openkor-ui`, `openkor-app`)**:
  - Add pure helper `resolve_auto_render_scale(scene_w, scene_h)` (`<= 1920 px` long edge → `1.00`, `1921..=2560 px` → `0.85`, `> 2560 px` → `0.67`), `RenderConfig::auto_render_scale` (default `false`), and `RenderEngine::set_auto_render_scale(bool)` so `resize()` automatically re-evaluates effective 3D HDR scale across monitor moves while keeping 2D HUD, menus, fonts, and maps 100% native.
  - Add `RENDER_SCALE_PCT_AUTO = 0` (`"Авто"` in Graphics Settings Row 1; serialized as `render_scale_pct=auto` in `openkor.ini`, parsing both `auto` and `0`; default for `Medium`/`High`/`Ultra` presets while keeping `Classic` at explicit `100%` and `Low` at `75%`; explicit `50..=150%` and `--render-scale` CLI overrides always honored verbatim).
  - Carry `auto_render_scale: bool` in `UiAction::SetOpenKorGraphics` and wire startup + live sync through `InteractiveGameApp`, `LiveGameSession`, and `ui_actions.rs`.

### Pure-Rust & 4-OS Portability Fit

All changes live strictly inside `openkor-render`, `openkor-ui`, and `openkor-app` under `#![forbid(unsafe_code)]`, with zero `unsafe`, zero storage textures, `<= 2` SSBOs/stage, zero new crates, and zero headless-domain or retail-format changes. Desktop Metal/Vulkan/DX12 gain immediate 50% Prepass bandwidth savings, pass fusion, and Retina `Auto` scaling; Android Vulkan gains cleaner `Auto` scaling on high-DPI mobile screens and zero Prepass/SSR target allocation.

### Out of Scope

- GPU Instancing for trees/foliage/streetlamps/particles (Milestone 7.2).
- Mod sidecar PBR maps (`*_normal.png`, etc.), loading-screen PSO pre-warming expansion, and expanded golden screenshot suite (Milestone 7.3).
- Any simulation, physics, AI, `.pl1`, `.tr`, `TRUCK.INI`, or `openkor-oracle` changes.

## Capabilities

### New Capabilities

### Modified Capabilities
- `rust-render`: Compact `Rgba8Unorm` Prepass target, SSR-only `cab_1x` (with phase-preserving `begin_cab_msaa_pass`), split single-mip `depth_hiz_0`/`depth_hiz_1`, fused `SSR Composite` & `CabComposite` inside `PostSsr1x` + consecutive `PostSsr1x` coalescing, scalar `gtao.wgsl` tap reconstruction, `PassStoreStats::fused_composite_passes`, `estimated_target_vram_bytes()`, and `auto_render_scale` HiDPI resolution.
- `rust-ui`: `RENDER_SCALE_PCT_AUTO` (`0` / `auto` / `"Авто"`) in `openkor.ini`, `GraphicsPreset`, `UiAction::SetOpenKorGraphics`, and Graphics Settings Row 1.
- `rust-app`: Startup, `on_resumed`, headless capture, and live `auto_render_scale` wiring in `InteractiveGameApp` / `LiveGameSession` / `openkor.rs`, unbroken single-pass MSAA continuation for standalone Desktop GTAO, and bit-exact Oracle invariance.

## Impact

- Affected crates: `crates/openkor-render`, `crates/openkor-ui`, `crates/openkor-app`, and `docs/DEVIATIONS.md` (documenting `DEV-041` if needed for HiDPI `Auto` preset scaling).
- Zero changes to headless domain crates (`openkor-math`, `openkor-vfs`, `openkor-formats`, `openkor-scene`, `openkor-physics`, `openkor-ai`, `openkor-world`, `openkor-oracle`), `TRUCK.INI`, `.pl1`, or `.tr`.
