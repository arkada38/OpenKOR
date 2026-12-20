# Change: Phase 7.3 — PBR Texture & Material Overlays for Mods, Loading PSO Pre-Warming & Expanded Golden Regression Suite

## Why

Phase 7 Milestones 7.1 (bandwidth optimization, pass fusion, HiDPI Auto render scale) and 7.2 (hardware GPU instancing and dynamic batch consolidation) unlocked modern desktop and mobile frame-rate headroom. The final roadmap milestone (Phase 7.3) delivers long-term community modding extensibility, stutter-free startup across all active rendering modes, and comprehensive offscreen regression coverage:

1. **Mod PBR Texture Overlays & Stacked `materials.ini` Merging**: Today `OverlayVfs::read("materials.ini")` only returns the highest-priority layer (hiding lower mod layers' `materials.ini` rules), and `SceneAssetBank` has no way for texture packs in `--mod-dir` to supply sidecar normal, roughness, metallic, or emissive PNG maps alongside retail `.txr`/`.res` slots.
2. **Complete Safe Loading PSO Pre-Warming**: `FramePipeline::warmup_core_pipelines` currently omits `Classic` (`shading_mode = 1`), `ForwardHemi` 3D cabin interior (`shading_mode = 3`), mirrored `has_stage1` (`cull = 2`), lit translucent `may_discard = true`, `PostSsr1x` decals/translucent cutouts, and active PBR-map shader variants — leaving avoidable first-frame compilation hitches when switching camera views, entering rain/night, or running `Classic` preset.
3. **Explicit Color-Space & `scene_ldr` Readback Parity Policy + Expanded Offscreen Golden Suite**: Phases 3–7 added CSM shadows, clustered headlights/offscreen streetlamps, rain puddles/SSR, bridge water shadows, and 3D cabin/mirror passes. Codifying an explicit color-space and `scene_ldr` readback parity policy in `rust-render/spec.md` alongside deterministic offscreen `wgpu` golden tests locks down visual correctness across Metal, Vulkan, DX12, and software adapters without requiring copyrighted retail assets in CI.

## What Changes

- **`openkor-vfs`**: Add default-implemented `Vfs::read_all_layers(path)` returning all existing layer payloads in bottom-to-top precedence order (`base` → lowest overlay → highest overlay), overridden on `OverlayVfs` (recursing cleanly through nested overlays and propagating `InvalidPath`/`Io` errors immediately).
- **`openkor-formats`**: Extend pure-Rust `openkor_formats::png` (`flate2` / `miniz_oxide`, zero new crates, `#![forbid(unsafe_code)]`) with a validated `decode_png_rgba8` decoder (`PngImage`) supporting RFC 2083 color types 0/2/3/4/6, bit depths 1/2/4/8/16, filters 0–4, `PLTE`/`tRNS`, non-interlaced and Adam7 interlaced streams, strict CRC-32 checks, and bounded allocation/decompression-bomb guards.
- **`openkor-render`**:
  - Merge `materials.ini` across all VFS layers (`MaterialOverrides::load_from_vfs` + `MaterialOverrideRule::merge_from`) in deterministic bottom-to-top order.
  - Extend `SceneAssetBank` to lazily auto-discover optional sidecar PNG maps (`*_normal.png`, `*_roughness.png`, `*_metallic.png`, `*_emissive.png`) via `Vfs`, pack roughness+metallic into one linear `Rgba8Unorm` texture (`t_pbr_rm`), upload normals as linear `Rgba8Unorm` (`t_pbr_normal`) and emissive as `Rgba8UnormSrgb` (`t_pbr_emissive`), negatively cache missing sidecars, and destroy all sidecar GPU textures on `unload_cluster` / `unload_all`.
  - Extend `@group(1)` (`scene_tex_bgl`) with bindings 4–6 (`t_pbr_normal`, `t_pbr_rm`, `t_pbr_emissive`, reusing `s_tex0` — total 9 sampled textures and 4 samplers in `scene_3d.wgsl`, well within Vulkan 1.1 mobile limits of 16/16 and strictly `<= 2` SSBOs/stage), gated by compile-time `override HAS_PBR_MAPS: bool = false;` and `MaterialUniforms::flags2.z` bits `20..24` (preserving `sem.class` in bits `24..32`) so vanilla draws pay zero extra texture fetches or cotangent-frame ALU and `Classic` preset bypasses PBR sidecar maps cleanly.
  - Propagate PBR normal/roughness perturbation into `prepass.wgsl` (`COMMON_COTANGENT_WGSL` + `HAS_PBR_MAPS`) so SSR and GTAO stay consistent with Pass 5, and include `PbrTextureMaps` in `SceneSubmitter` `Draw3DGroupKey` so GPU instancing never merges incompatible PBR map bindings.
  - Complete safe `#![forbid(unsafe_code)]` loading-screen PSO pre-warming in `FramePipeline::warmup_core_pipelines` (covering `Classic` vs `ClusteredForward` + `ForwardHemi` cabin, mirrored `cull = 2` `has_stage1`, lit translucent `may_discard`, actual `ForwardHemi` `EnvProbe` PSOs, `PostSsr1x` mirrors/cab/decals/cutouts, and opt-in `HAS_PBR_MAPS` variants when mod sidecars are present).
  - Add an explicit color-space and `scene_ldr` readback parity policy and a dedicated offscreen `wgpu` golden regression test suite (`crates/openkor-render/tests/phase7_golden_regression.rs`) covering daytime CSM shadows, nighttime headlights + offscreen streetlamps, rain puddles + SSR, bridge water shadows, cabin + rear-view mirror views, and PBR mod sidecars + stacked `materials.ini`.
- **`openkor-app`**: Wire active lighting mode (`Classic` vs modern) and mod PBR-sidecar presence into `GpuLoadStep::WarmupGpuScene`, verify `--mod-dir` stacked `materials.ini` + sidecar PNG overlays live, and guarantee bit-exact `openkor-oracle` invariance.
- **`docs/DEVIATIONS.md` & `docs/ROADMAP.md`**: Record `DEV-042` for optional mod sidecar PBR maps and stacked `materials.ini` merging (bypassed in `Classic` preset).

## Impact

- Affected crates: `openkor-vfs`, `openkor-formats`, `openkor-render`, `openkor-app`.
- Headless simulation crates (`openkor-physics`, `openkor-ai`, `openkor-world`, `openkor-oracle`, `openkor-net`, `openkor-script`) remain untouched — zero gameplay, save/replay, `TRUCK.INI`, or Oracle v2 impact.
- Zero new third-party dependencies, zero `unsafe`, zero changes to `MaterialUniforms` byte size (`176` B) or Vulkan 1.1 SSBO budget (`<= 2` SSBOs/stage, `0` storage textures).
