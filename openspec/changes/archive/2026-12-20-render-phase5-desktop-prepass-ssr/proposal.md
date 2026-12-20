# Proposal

## Why

Phase 5.1 introduced a dynamic player-centered environment cubemap (`EnvProbe`), weather-driven wet asphalt and procedural puddles, and analytic GGX night-light specular highlights while preserving a single unbroken MSAA TBDR pass. However, a single cubemap has no depth parallax and excludes the player's own truck, so puddles on wet highways cannot reflect on-screen vehicles, trailers, taillights, guardrails, road signs, or nearby buildings with accurate 1:1 perspective and contact. Milestone 5.2 adds an optional Desktop Depth + Normal/Roughness Prepass, a single-pass Depth Resolve, and Screen-Space Reflections (SSR) with seamless fallback to the Phase 5.1 `EnvProbe` cubemap — while leaving Android Mobile Vulkan and `Off`/`Low`/`Medium`/`Classic` presets completely untouched on the zero-prepass single-pass TBDR path.

## What Changes

- **Optional Desktop Depth + Compact Normal/Roughness Prepass & Single Depth Resolve (`openkor-render`, `openkor-app`)**:
  - Allocate optional Prepass and SSR targets lazily on Desktop (`!cfg!(target_os = "android")`) strictly when `ReflectionQuality` is `High` (Half-Res SSR) or `Ultra` (Full-Res SSR), freeing them whenever reflections drop below `High` or on Mobile/Classic presets (and resizing SSR buffers cleanly on `High ↔ Ultra` without rebuilding the cubemap).
  - Pack the Prepass color attachment (`Rgba16Float`, verified `MULTISAMPLE_RESOLVE`-capable on all MSAA adapters) as `(oct_normal.xy, ssr_roughness, coverage_alpha)` so `.a` carries cutout coverage for identical `alpha_to_coverage` MSAA masks between Pass 3 and Pass 5, writing `wet_eval.eff_roughness` (`<= 0.45`) strictly for SSR-eligible wet roads (`WET_SURFACE && !IS_WATER && N.z > 0.75 && wetness > 0.001`) and a positive `1.0` sentinel for all other surfaces (`Chrome`, `Glass`, `Emissive`, `CarPaint`, dry roads, terrain, foliage — which retain full Pass 5 cubemap IBL + metallic `f0` + CSM shadows).
  - Run a single render-pass **Depth Resolve** (`texture_depth_multisampled_2d` → `1× Depth32Float` via `@builtin(frag_depth)` using `textureNumSamples`, `max` under Reversed-Z) immediately after Pass 3 whenever `msaa_samples > 1` (skipped completely at `1×` MSAA where `scene_depth` is already single-sampled and retained through Pass 5 via `StoreOp::Store`).
- **Screen-Space Reflections (`Pass 6`) with Energy-Conserving Cubemap Fallback & Explicit Pass 7/8 Contract (`openkor-render`, `openkor-app`)**:
  - Gate Pass 5 prepass-depth mode and `SSR_ACTIVE` strictly on per-frame `prepass_ready_this_frame` (set by `begin_prepass()`/`end_prepass()`) so direct `RenderEngine` callers and Phase 5.1 tests remain untouched.
  - Compile visible rooms, vehicles (`compile_world_vehicle_with_overrides`), and falling trees **once per frame** and split submission across Pass 3 Prepass, Pass 5 MSAA Opaque/Cutout/`SolidHighAlpha`/`$$People` (clearing color only, skipping post-sky depth clear, applying `(1 - refl_w)` Fresnel transmission and skipping cubemap IBL strictly on SSR-eligible wet roads), Pass 6 SSR + bilateral roughness-gated additive composite, Pass 7 `1×` soft transparents/water/vehicle glass/decals/FX + `Pass 5.25b` side mirrors & `1×` bezels, Pass 8 `CabMsaa` → `cab_1x` premultiplied-alpha composite (with MSAA `scene_depth` attached, preserving full `4×` MSAA on steering wheel & A-pillars, or directly at `1×`), and Pass 8 `Pass 6` top rear-view mirror over the cab roof.
  - Execute `ssr.wgsl` (`0` SSBOs, `0` storage textures, `textureLoad` on unfilterable `Depth32Float` and `normal_rough_1x`, linear view-space Reversed-Z thickness, `f64`-inverted camera matrices, ping-pong temporal history `ssr_ping`/`ssr_pong`, seamless `EnvProbe` cubemap fallback) with 4-tap validity-weighted bilateral Half-Res upsampling on `High` (preventing matte tire/curb halos).
  - Record intentional visual enhancement in `docs/DEVIATIONS.md` (`DEV-038`).
- **Diagnostic Debug Views in `F11` Tab 5 (`openkor-render`, `openkor-ui`, `openkor-app`)**:
  - Extend transient `RenderDebugView` with `Normals` (`"Нормали"`) and `SSRConfidence` (`"SSR"`), cycling cleanly in `dev_menu` Tab 5 without persisting to `openkor.ini` or `dev_menu.ini` and without clipping/overlap at minimum (`620×440`) and default (`760×540`) panel sizes.
- **Pure-Rust 4-OS Portability**:
  - 100% pure Rust (`#![forbid(unsafe_code)]`, zero new third-party crates, zero storage textures, `<= 2` SSBOs per shader stage). Runs natively on Windows (DX12/Vulkan), Linux (Vulkan), and macOS (Metal), and auto-disables Desktop Prepass + SSR on Android (`target_os = "android"`) so mobile Vulkan retains the single-pass TBDR Phase 5.1 pipeline with zero extra memory or pass overhead.

### Out of Scope

- Phase 6 HDR Bloom, GTAO / SSAO (although Phase 5.2's Prepass `normal_rough_1x` + `scene_depth_1x` infrastructure is designed to feed Phase 6 GTAO directly), Volumetric Light Beams, FXAA, or high-refresh interpolation extensions.
- Phase 7 GPU instancing or sidecar PBR mod texture maps.
- Planar reflection passes for water (`IS_WATER` continues to use Phase 5.1 dynamic `EnvProbe` cubemap + CSM shadows in Pass 7; SSR targets wet road/puddle surfaces captured in Pass 3/5).
- Adding new `openkor.ini` keys or splitting SSR out of `ReflectionQuality` (`High` = Half-Res SSR, `Ultra` = Full-Res SSR on Desktop; `Off`/`Low`/`Medium` and Android = no Prepass/SSR).
- Any simulation, physics, save-format (`.pl1`), `TRUCK.INI`, or `openkor-oracle` behavior changes.

## Capabilities

### New Capabilities

_(none — extends existing renderer, UI, and app capabilities)_

### Modified Capabilities

- `rust-render`: Optional Desktop Prepass (`prepass.wgsl`), single-pass Depth Resolve (`depth_resolve.wgsl`), Screen-Space Reflections (`ssr.wgsl` + bilateral roughness-gated additive composite + temporal ping-pong), `1×` `PostSsr1x` UI/clear/scene support, MSAA-preserving `cab_1x` premultiplied composite, `VehicleVisuals` compile/submit split, `PassProfiler` entries (`"Prepass"`, `"DepthResolve"`, `"SSR"`, `"Cab3D"`), and `RenderDebugView::{Normals, SSRConfidence}`.
- `rust-ui`: Extend transient `RenderDebugView` cycling in `dev_menu` Tab 5 with `Normals` (`"Нормали"`) and `SSRConfidence` (`"SSR"`).
- `rust-app`: Orchestrate Desktop Prepass + Depth Resolve + single-compile Pass 3/5/6/7/8 split in `LiveWorldRenderer` when Desktop `ReflectionQuality::High | Ultra` is active (keeping Android and `Off`/`Low`/`Medium`/`Classic` strictly on single-pass TBDR) with bit-exact `openkor-oracle` invariance.

## Impact

- **Crates modified**: `crates/openkor-render`, `crates/openkor-ui`, `crates/openkor-app`.
- **Docs modified**: `docs/DEVIATIONS.md` (`DEV-038`), `docs/ROADMAP.md` (upon completion).
- **Zero dependency or safety changes**: No new Cargo dependencies, `#![forbid(unsafe_code)]` preserved across all 17 crates, headless domain crates untouched, `TRUCK.INI` and `.pl1` binary compatibility untouched.
