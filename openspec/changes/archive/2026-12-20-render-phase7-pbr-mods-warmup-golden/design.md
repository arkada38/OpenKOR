# Design: Phase 7.3 — PBR Mod Overlays, Loading PSO Pre-Warming & Expanded Golden Regression Suite

## 1. Multi-Layer VFS Reading (`openkor-vfs`)

- Add a default method to `pub trait Vfs`:
  ```rust
  fn read_all_layers(&self, path: &str) -> Result<Vec<Vec<u8>>, VfsError> {
      match self.read(path) {
          Ok(bytes) => Ok(vec![bytes]),
          Err(VfsError::NotFound(_)) => Ok(Vec::new()),
          Err(err) => Err(err),
      }
  }
  ```
- Override on `OverlayVfs`:
  - Traverse `self.base` first, then `self.overlays.iter().rev()` (lowest-priority overlay to highest-priority overlay, matching `build_layered_host_vfs` in `crates/openkor-app/src/lib.rs` where index `0` is highest priority).
  - Delegate to `layer.read_all_layers(path)?` so nested `OverlayVfs` stacks flatten in exact bottom-to-top precedence order.
  - Skip `NotFound` silently (handled inside child `read_all_layers`), propagate `InvalidPath` / `Io` immediately, and return `Ok(Vec::new())` when absent from all layers.
- Zero breaking changes for `HostFs`, `MemoryVfs`, or custom `Vfs` implementors.

## 2. Pure-Rust PNG Decoder (`openkor-formats::png`)

- Reuse workspace `flate2` (`miniz_oxide`) inside `crates/openkor-formats/src/png.rs` (`#![forbid(unsafe_code)]`, zero new crates).
- Public API:
  - `pub struct PngImage { pub width: u32, pub height: u32, pub rgba: Vec<u8> }`
  - `pub fn decode_png_rgba8(bytes: &[u8]) -> Result<PngImage, PngError>`
- Validation & safety invariants (RFC 2083):
  - Verify 8-byte `PNG_SIGNATURE`.
  - Enforce chunk framing, strict single `IHDR` first (`len == 13`, `compression == 0`, `filter == 0`, `interlace <= 1`), contiguous non-empty `IDAT` chunks, empty `IEND` last, and IEEE 802.3 CRC-32 (`flate2::Crc`) on every chunk.
  - Reject unknown **critical** chunks (`(kind[0] & 0x20) == 0`); skip unknown ancillary chunks (`sRGB`, `gAMA`, `pHYs`, `tEXt`, `iCCP`, etc. emitted by real image editors).
  - Enforce exact `(color_type, bit_depth)` legality matrix:
    - `0` (Grayscale): `{1, 2, 4, 8, 16}`
    - `2` (Truecolour RGB): `{8, 16}`
    - `3` (Indexed): `{1, 2, 4, 8}` (requires `PLTE` before `IDAT`)
    - `4` (Grayscale + Alpha): `{8, 16}`
    - `6` (Truecolour RGBA): `{8, 16}`
  - `PLTE` validation: forbidden for types `0` and `4`, required before `IDAT` for type `3`, `len % 3 == 0` and `1..=256` RGB entries; every decoded palette index bounds-checked against `plte.len()`.
  - `tRNS` validation: must appear before `IDAT` (and after `PLTE` for type `3`), forbidden for types `4` and `6`, exact byte length `2` (type `0`, big-endian `u16`), `6` (type `2`, three big-endian `u16`), or `<= plte.len()` (type `3`); compare `tRNS` transparency keys against **raw unscaled** sample values before `1/2/4`-bit expansion or `16 -> 8` downscaling.
  - Bound decode limits up front BEFORE any pixel/scanline allocation:
    - `width == 0 || height == 0 || width > 8192 || height > 8192` → `Err(PngError::InvalidDimensions { .. })`
    - `width * height * 4 > 64 * 1024 * 1024` (64 MiB RGBA cap) → `Err(PngError::DimensionsTooLarge { .. })`
    - Total concatenated `IDAT` compressed bytes capped at `64 * 1024 * 1024` bytes.
  - Compute exact expected decompressed scanline byte count (`expected_raw`) for non-interlaced (`interlace == 0`) or 7-pass Adam7 (`interlace == 1`), skipping empty Adam7 passes where `pass_w == 0 || pass_h == 0` (**0 bytes** in `IDAT`, not even a filter byte, e.g., on `1×1` or `2×1` images). Decompress via `ZlibDecoder::new(...).take((expected_raw + 1) as u64)` so zlib bombs fail closed without OOM; reject if decompressed length `!= expected_raw`.
  - Unfilter scanlines with all 5 filters (`None=0`, `Sub=1`, `Up=2`, `Average=3` using `u16` addition, `Paeth=4` using `i32` arithmetic) and filter `bpp = (channels * bit_depth).div_ceil(8).max(1)`.
  - Sub-byte pixels unpack MSB-first (`1/2/4`-bit grayscale scaled by `* 255` / `* 85` / `* 17`).
  - Deterministic 16-bit big-endian to 8-bit conversion: `((u32::from(v16) * 255 + 32768) / 65535) as u8` (maps `0x8000 -> 128` accurately for 16-bit normal/roughness maps).
  - Deterministic RGBA8 output (`width * height * 4` bytes, top-down).

## 3. Multi-Layer `materials.ini` Merging & Sidecar PBR Texture Discovery

### 3.1 Stacked `materials.ini` Merging (`semantic_material.rs`)
- Add `MaterialOverrideRule::merge_from(&mut self, higher: &MaterialOverrideRule)`:
  - When `let Some(cls) = higher.class`:
    - Update `self.class = Some(cls)`.
    - Reset lower-layer scalar overrides (`self.roughness = None; self.metallic = None; self.clearcoat = None; self.emissive_gain = None;`) so a lower mod's scalar tweaks never silently shadow the higher mod's newly chosen `class` defaults inside `apply_to()`.
    - Remove any class-implied flags (`IS_DECAL` for `Decal`, `EMISSIVE` for `Emissive`, `IS_FOLIAGE` for `Foliage`, `IS_WATER` for `Water`) from `self.flags_clear` so a lower mod's `emissive = false` cannot suppress a higher mod's `class = emissive`.
  - Apply `higher`'s own explicit scalar overrides (`if higher.roughness.is_some() { self.roughness = higher.roughness; }`, etc.).
  - Resolve explicit flag overrides associatively:
    - `self.flags_clear = (self.flags_clear & !higher.flags_set) | higher.flags_clear;`
    - `self.flags_set = (self.flags_set & !higher.flags_clear) | higher.flags_set;`
- Add `MaterialOverrides::merge_from(&mut self, higher: &MaterialOverrides)`:
  - For each `(k, rule)` in `higher.exact` and `higher.prefixes`, merge into existing entry or insert.
- Update `MaterialOverrides::load_from_vfs(vfs: &dyn Vfs, path: &str)`:
  - Call `vfs.read_all_layers(path)`. On `Err(err)`, log `warn!` and return `Self::default()`.
  - Fold each layer's bytes in bottom-to-top order (`base` → `mod1` → `mod2`) via `Self::parse_ini(&bytes)` + `merged.merge_from(&layer_overrides)`.

### 3.2 Sidecar PBR Discovery & GPU Packing (`formats_upload.rs`)
- Data structures:
  - `pub const PBR_MAP_NORMAL: u8 = 1 << 0;`
  - `pub const PBR_MAP_ROUGHNESS: u8 = 1 << 1;`
  - `pub const PBR_MAP_METALLIC: u8 = 1 << 2;`
  - `pub const PBR_MAP_EMISSIVE: u8 = 1 << 3;`
  - `#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)] pub struct PbrTextureMaps { pub normal: TextureId, pub roughness_metallic: TextureId, pub emissive: TextureId, pub mask: u8 }`
- Path resolution for cluster texture slot `(cluster, tex_idx)` with `entry.name` (verified against retail `COMMON/COMMON.RES`, `ENV/ap.res`, `COMMON/TRUCKS.RES`, `COMMON/CABINES.RES` where `entry.name` is `txr\<name>.txr`):
  1. Normalize `\` to `/`, strip leading `./` or `/`.
  2. Strip the final file extension **only when `.` occurs after the last `/`** (so directory components like `v1.0/road01` are never truncated) to obtain `stem`.
  3. For each suffix in `["_normal", "_roughness", "_metallic", "_emissive"]`, probe `Vfs::read` in deterministic priority order:
     - Candidate A: `join_asset_path(&pack.base_dir, &format!("{stem}{suffix}.png"))` (when `!pack.base_dir.is_empty()`).
     - Candidate B: `format!("{stem}{suffix}.png")` (VFS root fallback, e.g., `txr/road01_normal.png`).
     - Stop on first `Ok(bytes)`; treat `NotFound` as absent; log `warn!` and treat as absent on `Io`/`InvalidPath` or PNG decode error (never failing base albedo texture loading).
- CPU Packing & GPU Upload:
  - **`*_normal.png`**: upload as `TextureColorSpace::Linear` (`Rgba8Unorm`, `has_color_key = false`, `generate_mipmaps = true`).
  - **`*_roughness.png` + `*_metallic.png`**: pack into one `TextureColorSpace::Linear` `Rgba8Unorm` texture (`R = roughness.r`, `G = metallic.r`, `B = 255`, `A = 255`, `generate_mipmaps = true`):
    - If only one exists, use its dimensions and fill the missing channel with neutral `255` (ignored in WGSL via `mask`).
    - If both exist with differing dimensions, target `(w0.max(w1).min(max_dim), h0.max(h1).min(max_dim))` and bilinearly sample each source channel into the packed RGBA8 buffer so mismatched mod resolutions never error.
  - **`*_emissive.png`**: upload as `TextureColorSpace::Srgb` (`Rgba8UnormSrgb`, `has_color_key = false`, `generate_mipmaps = true`).
- Caching, Single-Point Resolution & Lifetime:
  - `SceneAssetBank::pbr_sidecars: BTreeMap<(ClusterId, usize), PbrTextureMaps>` stores discovered maps (`mask == 0` acts as a negative cache entry strictly when `vfs.is_some()`).
  - **No `vfs = None` cache poisoning**: when `get_or_upload_pbr_sidecars(engine, cluster, tex_idx, vfs)` misses the cache and `vfs.is_none()`, return `PbrTextureMaps::default()` **without** inserting a `mask == 0` entry so a subsequent `vfs = Some(...)` call still discovers sidecars cleanly.
  - Track `pbr_sidecar_count: usize` (`O(1)` `has_pbr_sidecars(&self) -> bool`), adjusting the count accurately in both `get_or_upload_pbr_sidecars`, `insert_pbr_sidecars_override` (accounting for overwriting an existing entry), `unload_cluster`, and `unload_all`.
  - Resolve `st.pbr_maps` centrally in `apply_compiled_material_to_draw_state` (`scene_submit.rs`) for stage-0 `StageTextureSource::ClusterTexture` — automatically covering `SceneSubmitter`, `TerrainRenderer` (which routes through `build_named_material_draw_state` → `apply_compiled_material_to_draw_state`), and `MarineRenderer` without duplicating discovery logic.
  - `unload_cluster` and `unload_all` MUST destroy every valid `TextureId` (`normal`, `roughness_metallic`, `emissive`) stored in `pbr_sidecars`, and `cached_texture_count()` includes all valid sidecar `TextureId`s so teardown tests verify zero leaks.

## 4. GPU Bindings, Shaders & Vulkan 1.1 Compliance (`openkor-render`)

### 4.1 `@group(1)` Layout (`scene_tex_bgl`)
Extend `scene_tex_bgl` from 4 entries to 7 entries (reusing `s_tex0` for all 3 PBR maps — **0 extra samplers**):
- `@binding(0)`: `t_tex0: texture_2d<f32>`
- `@binding(1)`: `s_tex0: sampler`
- `@binding(2)`: `t_tex1: texture_2d<f32>`
- `@binding(3)`: `s_tex1: sampler`
- `@binding(4)`: `t_pbr_normal: texture_2d<f32>`
- `@binding(5)`: `t_pbr_rm: texture_2d<f32>`
- `@binding(6)`: `t_pbr_emissive: texture_2d<f32>`

**Vulkan 1.1 Mobile Limit Audit (`scene_3d.wgsl` FRAGMENT stage, verified against `wgpu::Limits::downlevel_defaults()`)**:
- Storage buffers: `2` (`lights`, `cluster_data` in `@group(0)`) — **unchanged `<= 2`**.
- Storage textures: `0` — **unchanged**.
- Sampled textures: `4` in `@group(0)` (`t_csm_shadow`, `t_spot_shadow_atlas`, `t_env_cubemap`, `t_ao`) + `5` in `@group(1)` = **`9 <= 16`**.
- Samplers: `2` in `@group(0)` + `2` in `@group(1)` = **`4 <= 16`**.
- `ui_2d.wgsl` and `shadow_depth.wgsl` continue sharing `scene_tex_bgl` without needing extra bindings; dummy `1×1` persistent textures (`flat_normal_view` `[128, 128, 255, 255]`, `white_view`, `black_view` `[0, 0, 0, 255]`) populate bindings 4–6 for all non-PBR draws.
- `TexBindGroupKey` adds `(t_pbr_normal, t_pbr_rm, t_pbr_emissive): (TexBindTarget, TexBindTarget, TexBindTarget)` where vanilla / `Classic` / `EnvProbe` / sky / RHW draws always bind `(FlatNormal, White, Black)` — zero bind-group explosion for retail scenes.
- **Bind-group & epoch ordering (`engine/submit.rs`)**: compute `in_env_probe`, `is_sky`, and `is_classic` (`self.active_lighting_view.is_none()`) **before** building `TexBindGroupKey` so bypassed draws never bind sidecar textures; call `mark_texture_used_in_epoch` for every bound PBR `TextureId` strictly **after** both `ensure_tex_bind_group` and `ensure_active_lighting_view_staged` (either of which may flush and advance `submit_epoch`); update `evict_tex_bind_groups_for(id)` in `engine/resources.rs` to check all 5 `TexBindTarget` fields (`t0`, `t1`, `t_pbr_normal`, `t_pbr_rm`, `t_pbr_emissive`).

### 4.2 Uniforms, Pipeline Key & Zero-Overhead Vanilla Fast Path
- **`Draw3DState`**: add `pub pbr_maps: PbrTextureMaps` (defaults to `PbrTextureMaps::default()`, all `INVALID`, `mask = 0`).
- **`Draw3DGroupKey`** (`scene_submit.rs`): include `pbr_maps: PbrTextureMaps` so Milestone 7.2 GPU instancing never merges draws with different sidecar maps.
- **`MaterialUniforms::flags2.z`** (unchanged `176`-byte struct! Preserving `sem.class` in bits `24..32`): pack 4-bit `effective_pbr_mask` into unused bits **`20..24`**:
  - `alpha_packed = (alpha_test & 0xFF) | ((alpha_func & 0xFF) << 8) | ((early_alpha_mode & 0x3) << 16) | ((u32::from(effective_pbr_mask) & 0xF) << 20) | (u32::from(sem.class as u8) << 24)`.
  - Pass `effective_pbr_mask: u8` explicitly into `PackedMaterialUniforms::from_draw_3d` so `last_mat_uniform` deduplication stays exact.
- **Pipeline Specialization**:
  - Add `pub has_pbr_maps: bool` to `ScenePipelineKey` and `PrepassPipelineKey`, bound to WGSL `override HAS_PBR_MAPS: bool = false;` in `scene_3d.wgsl` and `prepass.wgsl`.
  - Compute `effective_pbr_mask` in `prepare_3d_draw_instanced` by masking `state.pbr_maps.mask` against valid resolved `TextureId`s and zeroing it whenever `in_env_probe || lighting_pack.lighting_mode == 0 || is_sky || state.is_rhw` (so `Classic` preset bypasses PBR sidecar maps cleanly). `has_pbr_maps = effective_pbr_mask != 0`.
  - For `Prepass` (`prepare_prepass_draw_instanced`), derive `prepass_pbr_mask` **directly** from `state.pbr_maps` (`state.pbr_maps.mask & (PBR_MAP_NORMAL | PBR_MAP_ROUGHNESS)` validated against live `TextureId`s — NOT gated on `lighting_pack.lighting_mode` / `active_lighting_view`, because Pass 3 executes prior to `begin_clustered_view` while `GraphicsPreset::Classic` never runs Prepass). Bind `t_pbr_normal`/`t_pbr_rm` (`t_pbr_emissive: Black`) in Prepass `TexBindGroupKey`, mark them used in epoch after `ensure_tex_bind_group`, pass `prepass_pbr_mask` to `PackedMaterialUniforms::from_draw_3d`, and set `prepass_has_pbr_maps = prepass_pbr_mask != 0 && !is_sky && !state.is_rhw`.
  - **Result**: Under vanilla retail (no sidecars) and under `Classic` preset (`lighting_mode == 0`), `HAS_PBR_MAPS == false`, so Naga dead-code-eliminates all PBR texture fetches and `cotangent_frame` ALU — **zero GPU regression**.
- **WGSL Uniformity & Shading (`scene_3d.wgsl` & `prepass.wgsl`)**:
  - Compose `COMMON_COTANGENT_WGSL` into `prepass_wgsl()` as well so both shaders share identical `cotangent_frame`.
  - **Strict uniformity before `discard`**: in BOTH `scene_3d.wgsl` (before `early_alpha_mode` discard) and `prepass.wgsl` (before `ALPHA_TO_COVERAGE || MAY_DISCARD` discard), normalize `base_world_norm`, sample `t_pbr_normal`, `t_pbr_rm`, `t_pbr_emissive` (in `scene_3d.wgsl`) / `t_pbr_normal`, `t_pbr_rm` (in `prepass.wgsl`), AND compute `cotangent_frame(base_world_norm, in.world_pos, in.uv0)` inside `if (HAS_PBR_MAPS)` strictly **before** any non-uniform `discard` so Naga uniformity validation and pixel quad derivatives remain 100% valid.
  - **Normal**: when `(pbr_mask & 1u) != 0u`, decode `n_ts_raw = pbr_n.xyz * 2.0 - vec3<f32>(1.0)`, renormalize `n_ts = select(vec3<f32>(0.0, 0.0, 1.0), n_ts_raw / n_ts_len, n_ts_len > 1e-4)` (keeping unit tangent length across box-averaged mipmaps), transform `TBN * n_ts`, and normalize before `eval_wet_surface` (so rain puddles flatten normal-mapped roads naturally and Pass 5 / Prepass normals match).
  - **Roughness**: when `(pbr_mask & 2u) != 0u`, `base_roughness = clamp(pbr_rm.r, 0.04, 1.0)` before `eval_wet_surface` (matching in `prepass.wgsl` as well).
  - **Metallic**: when `(pbr_mask & 4u) != 0u`, `metallic = clamp(pbr_rm.g, 0.0, 1.0)`. Fold `let is_pbr_metallic = HAS_PBR_MAPS && ((pbr_mask & 4u) != 0u) && metallic > 0.25;` directly into `let is_reflective = ((mat.flags2.w & SURFACE_REFLECTIVE) != 0u) || is_pbr_metallic;` so both the outer cubemap IBL guard and inner metallic Fresnel branch activate together while `HAS_PBR_MAPS == false` stays bit-identical.
  - **Emissive**: when `(pbr_mask & 8u) != 0u`, add `pbr_emissive.rgb * min(max(mat.pbr_params.w, 1.0), 8.0)` to `cur.rgb` AFTER lighting and BEFORE fog, and when `POST_FLAG_BLOOM_ACTIVE` is active, apply the `SURFACE_EMISSIVE` whole-surface `mat.pbr_params.w` multiplier ONLY when `(pbr_mask & 8u) == 0u` so surfaces with an explicit `*_emissive.png` glow strictly where the emissive map is non-black without double-boosting unmapped diffuse texels.

## 5. Complete Safe Loading PSO Pre-Warming

- Add `pub struct WarmupOptions { pub classic_mode: bool, pub warm_pbr_maps: bool }` (with `Default`: `classic_mode = false`, `warm_pbr_maps = false`), keeping `RenderEngine::warmup_core_pipelines(&mut self) -> usize` backward-compatible (delegating to `warmup_core_pipelines_with(WarmupOptions::default())`) and exposing `RenderEngine::warmup_core_pipelines_with(&mut self, opts: WarmupOptions) -> usize`.
- `FramePipeline::warmup_core_pipelines` pre-compiles (strictly zero `unsafe`, idempotent):
  1. **Active World Shading Mode**:
     - If `opts.classic_mode`: `shading_mode = 1` (`Classic`, `shadow_mode = u8::from(shadows_enabled)` since `Classic` uses CSM-only when enabled, `reflections_on = reflections_enabled` — `false` under `GraphicsPreset::Classic`, preserving `Custom` `!clustered_lighting` + reflections parity), covering opaque (`cull 0,1,2`, `TriangleList`/`TriangleStrip`), `has_stage1 = true` (`cull 0,1,2`), cutouts (`may_discard = true` + A2C when `msaa > 1`), decals (`IS_DECAL`), and translucent (`SrcAlpha/InvSrcAlpha`, additive).
     - If `!opts.classic_mode` (Modern):
       - `shading_mode = 2` (`ClusteredForward`, `world_shadow_mode = 3` when `shadows_enabled` else `0`) covering opaque (`cull 0,1,2`, `List`/`Strip`), `has_stage1 = true` (`cull 0,1,2`, opaque + cutout), cutouts (`may_discard = true` + A2C when `msaa > 1`), decals (`IS_DECAL` lit + unlit), translucent (`SrcAlpha/InvSrcAlpha` with both `may_discard = false` and `may_discard = true` for `early_alpha_mode = 2` lit glass, plus additive blends), and water (`shading_mode = 0`, `shadow_mode = 1`, `has_stage1 = true`, `reflections_on = true`).
       - `shading_mode = 3` (`ForwardHemi`, `shadow_mode = 0`, `reflections_on = false`) for 3D Cabin Interior (`Pass 5.5` / `CabMsaa`): opaque (`cull 0,1,2`, `List`), `has_stage1 = true` (`cull 0,1`), cutouts (`may_discard = true`; plus A2C **only when `msaa_samples > 1 && !desktop_ssr_active`** since `CabMsaa` forces `alpha_to_coverage = false`), and translucent (`SrcAlpha/InvSrcAlpha`, `may_discard = false/true`).
       - If `opts.warm_pbr_maps`: core opaque (`cull 0,1,2`, `List`, `may_discard = false`) and `ForwardHemi` opaque (`cull 0,1`) with `has_pbr_maps = true` (plus corresponding `PrepassPipelineKey` for `cull 0,1` when `desktop_prepass_active`).
  2. **Prepass + Depth-Equal Pass 5 Pairs**: whenever `desktop_prepass_active` and `!key.blend_enable && key.z_write_enable && key.shading_mode != 3 && key.cull_mode != 2` (skipping `cull == 2` mirrors and `ForwardHemi` cabin which never run Pass 3 Prepass), warm both `z_write_enable = false` depth-equal scene PSO and `PrepassPipelineKey::from_scene_key(key)`.
  3. **`EnvProbe` & `PostSsr1x` (`1×` target `env_probe_pipelines`)**:
     - When `reflections_enabled`: sky + opaque/cutout (`cull 0,1`, **`shading_mode = 3`** `ForwardHemi` matching `passes.rs` `begin_forward_hemi_view`, `shadow_mode = 0`, `reflections_on = false`).
     - When `desktop_ssr_active`: all `PostSsr1x` translucent (`may_discard = false` & `true`), additive FX, water, `IS_DECAL`, mirror opaque/cutout world PSOs (`cull = 0,1,2`, parameterized by the active world `(shading_mode, shadow_mode)` and `reflections_on = true`), and at `msaa_samples == 1` the `1×` `ForwardHemi` cabin PSOs (`cull = 0,1`, `shading_mode = 3`).
- In `crates/openkor-app/src/live_game/session/loading.rs` (`GpuLoadStep::WarmupGpuScene`):
  - Compute `let classic_mode = !self.renderer.clustered_lighting;` (the exact live Classic vs Clustered switch in `LiveWorldRenderer`, covering both `GraphicsPreset::Classic` and `Custom` with `clustered_lighting = false`).
  - Call `engine.warmup_core_pipelines_with(WarmupOptions { classic_mode, warm_pbr_maps: !classic_mode && self.renderer.assets.has_pbr_sidecars() })`.
  - After `self.renderer.render_warmup(...)`, if `!classic_mode && self.renderer.assets.has_pbr_sidecars()`, invoke `engine.warmup_core_pipelines_with(WarmupOptions { classic_mode: false, warm_pbr_maps: true })` (idempotent; compiles only newly needed PBR PSOs when initial scene texture upload discovered sidecar maps).

## 6. Color-Space & `scene_ldr` Readback Parity Policy + Golden Suite

- Codified explicitly in `openspec/specs/rust-render/spec.md`:
  1. **Color-Space Contract**: `Rgba8UnormSrgb` for 3D albedo, in-world masks/backdrops, and `*_emissive.png`; linear `Rgba8Unorm` for normal/RM data maps, `V8U8`, 2D UI/HUD/fonts, and `scene_ldr`; linear `Rgba16Float` for `scene_hdr`, `EnvProbe`, Bloom, and SSR. Single `ResolveLinear` + sRGB OETF boundary in `resolve_hdr_to_ldr()`.
  2. **Readback Parity Contract**:
     - Same-adapter intra-run repeated renders of an identical scene MUST be byte-identical (`0` LSB max channel delta).
     - Cross-adapter passthrough (`[0, 0.95]` linear-to-sRGB and post-resolve 2D UI) MUST stay within `<= 2` LSB/channel.
     - 3D lighting/shadow/SSR/water/cabin/mirror/PBR-mod golden regressions assert deterministic physical/colorimetric invariants (finite pixels, umbra vs lit ratios, headlight & offscreen-streetlamp illumination contrast, wet puddle & SSR hit luminance delta, bridge water shadow darkening, cabin isolation & mirror world-shadow parity, PBR normal/roughness/metallic/emissive contrast and `Classic` bypass) rather than driver-brittle full-frame hashes.
- Implemented in a new self-contained integration test target `crates/openkor-render/tests/phase7_golden_regression.rs` (zero retail asset dependency, file-local `static GOLDEN_LOCK: Mutex<()>` for Lavapipe LLVM JIT safety, Desktop-only SSR/Prepass checks gated cleanly on `engine.desktop_ssr_active()`, and Scenario 3 submitting a `PostSsr1x` draw after `execute_ssr_pass()` so `fused_composite_passes > 0` executes and is verified).
