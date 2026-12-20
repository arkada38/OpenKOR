# rust-render Delta Specification — Phase 7.3

## ADDED Requirements

### Requirement: Stacked `materials.ini` Merging and Sidecar PBR Texture Overlays
`SceneAssetBank` and `RenderEngine` SHALL merge `materials.ini` rules across all VFS layers in bottom-to-top precedence order and auto-discover optional sidecar PNG PBR maps (`*_normal.png`, `*_roughness.png`, `*_metallic.png`, `*_emissive.png`) alongside retail `.txr`/`.res` slots, binding them within Vulkan 1.1 limits (`<= 2` SSBOs/stage, `<= 16` textures/stage) with a zero-overhead vanilla fast path and `Classic` bypass.

#### Scenario: Stacked materials.ini rules merge per-field and sidecar PBR maps shade modern presets cleanly
- **WHEN** `SceneAssetBank` loads `materials.ini` from a multi-layer `OverlayVfs` (`base` + `mod1` + `mod2`, including a higher layer overriding `class`) and resolves a cluster texture slot accompanied by `*_normal.png`, `*_roughness.png`, `*_metallic.png`, and `*_emissive.png` sidecar PNGs
- **THEN** `materials.ini` rules merge deterministically bottom-to-top (resetting lower scalar/class-flag conflicts when a higher layer replaces `class`), roughness+metallic pack into one linear `Rgba8Unorm` map (handling mismatched dimensions cleanly), normals upload as linear `Rgba8Unorm` and emissive as `Rgba8UnormSrgb`, Modern shading applies uniform-flow `cotangent_frame` normal perturbation, mapped roughness/metallic (with metallic cubemap IBL), and emissive glow across Pass 5 and Prepass without clobbering `sem.class`, `Classic` preset bypasses sidecar maps, corrupt sidecars warn and fall back, missing sidecars negatively cache only when `vfs` is present, `Draw3DGroupKey` isolates distinct PBR map sets during GPU instancing, and `unload_cluster` / `unload_all` destroy all sidecar GPU textures with zero leaks

### Requirement: Complete Safe Loading-Screen PSO Pre-Warming
`FramePipeline::warmup_core_pipelines` and `RenderEngine::warmup_core_pipelines_with` SHALL pre-compile core 3D PSOs across active shading modes (`Classic` vs `ClusteredForward` + `ForwardHemi` 3D cabin interior, mirrored `has_stage1` `cull = 2`, lit translucent `may_discard`, `Prepass` + depth-equal pairs, `ForwardHemi` `EnvProbe`, `PostSsr1x` mirrors/cab/decals/translucent, and opt-in `HAS_PBR_MAPS` variants) with zero `unsafe` caches and idempotent repeat calls.

#### Scenario: Warmup pre-compiles active Classic, Modern+Cabin, Prepass, EnvProbe, PostSsr1x, and PBR-mod PSO sets idempotently
- **WHEN** `RenderEngine::warmup_core_pipelines_with` runs under `Classic` (`classic_mode = true`), under Modern + Shadows + SSR + Prepass (`classic_mode = false`, `warm_pbr_maps = false`), and with `warm_pbr_maps = true`, then runs a second time with identical options
- **THEN** each configuration compiles its required 3D, Prepass (excluding `cull = 2` and cabin), `ForwardHemi` `EnvProbe`, and `PostSsr1x` (mirrors/cab/decals/translucent) PSOs without validation errors, the second call is strictly idempotent with zero new pipelines compiled, and vanilla runs (`warm_pbr_maps = false`) skip PBR-map shader specializations

### Requirement: Explicit Color-Space and `scene_ldr` Readback Parity Policy and Expanded Golden Suite
`crates/openkor-render` SHALL enforce an explicit color-space and `scene_ldr` readback parity policy (linear `Rgba16Float` 3D lighting, `Rgba8UnormSrgb` albedo/emissive, linear `Rgba8Unorm` data/UI/`scene_ldr`, single `ResolveLinear` + sRGB OETF boundary, `0`-LSB intra-run determinism, `<= 2` LSB passthrough/UI parity) verified by self-contained offscreen `wgpu` golden regression tests across all major Phase 3–7 rendering paths.

#### Scenario: Expanded offscreen golden suite verifies shadows, night lights, rain SSR, water shadows, cabin/mirrors, and PBR mods
- **WHEN** the offscreen `wgpu` golden regression suite renders synthetic deterministic scenes for (1) daytime CSM opaque + cutout shadows, (2) nighttime clustered headlights + offscreen streetlamp illumination + spot shadow, (3) rain puddles + `EnvProbe` + Prepass + SSR + `PostSsr1x` fused composite, (4) bridge-over-water CSM shadows, (5) `ForwardHemi` cabin interior + rear-view mirror + post-resolve 2D HUD, and (6) sidecar PBR maps + stacked `materials.ini` (Modern vs `Classic`)
- **THEN** every scene produces finite pixels, passes its structural and colorimetric parity assertions (shadow darkening, headlight/offscreen-lamp contrast, puddle SSR lift and `fused_composite_passes > 0` when `desktop_ssr_active()`, water shadow attenuation, cabin isolation and mirror parity, PBR normal/roughness/metallic/emissive deltas with `Classic` bypass, `<= 2` LSB UI passthrough), and yields byte-identical (`0`-LSB) repeated `scene_ldr` readbacks on the same adapter
