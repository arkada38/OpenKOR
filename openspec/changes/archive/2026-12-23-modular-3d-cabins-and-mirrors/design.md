# Technical Design — Modular 3D `.glb` Cabins & True 3D RTT Side Mirrors

## Context

See `proposal.md` (Why) for problem motivation. Current engine constraints that govern this design:
- **Pure Rust, Zero `unsafe`, Zero `serde`**: 17 of 18 crates enforce `#![forbid(unsafe_code)]`; `openkor-formats` already provides a pure-Rust RFC 2083 PNG decoder (`flate2`) and Win32-parity INI parser (`openkor_formats::ini`).
- **Crate DAG**: `openkor-formats` (headless, zero GPU/UI deps) → `openkor-render` (`wgpu 31`, `Vertex3D`, `PbrTextureMaps`, `ForwardHemi`, `CabMsaa`) → `openkor-app` (`LiveWorldRenderer`, `LiveGameSession`).
- **4-OS Portability & Vulkan 1.1 Mobile Limits**: Windows, Linux, macOS, Android (`<= 2` SSBOs/stage, `<= 16` textures/stage, `<= 128` compute invocations, clean `suspend_surface`/`resume_surface` target recreation).
- **Reversed-Z API Convention**: `RenderEngine` automatically inverts D3D7 depth internally (`submit.rs:1089` maps clear `1.0 → 0.0`, `pipeline.rs:1819-1828` maps `CompareFunc::LessEqual → wgpu::CompareFunction::GreaterEqual`). Callers MUST always pass `depth = 1.0` to `clear(ClearFlags::DEPTH, ...)` and `z_func = CompareFunc::LessEqual` (never double-invert).
- **Read-Only Scene & Determinism**: All render passes traverse `&SceneGraph` via `SceneOverrides` / `PreparedRenderFrame`, never mutating simulation or Oracle v2 state; all collections affecting order use `BTreeMap`/`BTreeSet`.
- **Existing Foundation (`DEV-046`)**: `SceneAssetBank` already supports loose `{stem}.png` albedo + auto-PBR sidecars, `scene_3d.wgsl` already supports fractional `(0.0..=8.0]` `emissive_gain` dimming (with `<= 0.0` defaulting to `1.0`), and `WindscreenRainState` already provides `has_env_capture()` and `upload_textures_guarded`.

## Goals / Non-Goals

### Goals
- Provide a reusable, zero-dependency, validated binary `glTF 2.0 / .glb` parser in `openkor-formats::gltf` ready for both 3D cabins now and future 3D exterior trucks/upgrades later.
- Eliminate the 2D screen-space side-mirror resizing bug on **all** cabins in Modern presets by rendering frustum-culled pre-scene `ForwardHemi` RTT side mirrors onto true 3D cab-space geometry (fixed-meter 3D quads with sRGB asymmetric bezels at `p0`/`p2` on retail `CABINES.B3D`; named `MirrorGlassL`/`MirrorGlassR` meshes inside `cabin.glb`), while preserving 100% original `m16\mirrLL/RL.msk` 2D behavior in `Classic`.
- Support full 360° true-depth 3D `.glb` cabins (`cabins/<Prefix>/cabin.glb` + minimal `cabin.ini`) across all non-`Classic` presets (including `Custom` with `clustered_lighting = false`), with real depth buffering, Blender-authored local pivots (`Wheel`, `Speed/Tacho/Fuel`, `Wiper0..3`, `Glass`, `MirrorGlassL/R`, `Hood*`, `Prop_*`, `Indicator_*`), paint variants, dynamic backlighting + optional interior `PointLight`, depth-enforced hybrid `retail_b3d` hood/wiper fallback, and leak-free hot reload (`Ctrl+F5`, `F11`, transient wall-clock `0.5 s` auto-reload).
- Ship a pure-Python `tools/b3d_to_glb.py` exporter (no copyrighted game assets in git) so retail cabins can be exported at exact scale into Blender and used as the exact 3D skeleton for Stage 2's reference 3D 360° ZIL cabin mod.

### Non-Goals
- Replacing exterior 3D truck/trailer/building `.b3d` meshes in this change (deferred to a follow-up change reusing `openkor_formats::gltf`).
- Skeletal animation, morph targets, sparse accessors, KHR Draco/Basis/Meshopt extensions, or external multi-file `.gltf` URIs.
- Converting the top HUD mirror into a 3D mesh or modifying `TRUCK.INI` / `.pl1` / `.tr` binary formats.

## Decisions

### 1. Zero-Dependency Pure-Rust `glTF 2.0 / .glb` Parser (`openkor-formats::gltf`)
- **Decision**: Implement a self-contained binary GLB v2 parser in `crates/openkor-formats/src/gltf.rs`:
  - Bounded recursive-descent JSON parser (`BTreeMap<String, JsonValue>`, max nesting depth 32) + GLB v2 chunk/accessor/bufferView/node/mesh/material/image validation (`<= 64 MiB` binary cap, `<= 250_000` vertices, `<= 64` textures, typed `GltfError`).
  - Full core glTF 2.0 primitive/material compliance: `u8` (`5121`)/`u16` (`5123`)/`u32` (`5125`) and non-indexed primitives; interleaved `byteStride`; normalized `u8`/`u16` `TEXCOORD_0`/`TEXCOORD_1` and `COLOR_0` (`VEC3` & `VEC4`); automatic flat face-normal synthesis when `NORMAL` is omitted (glTF 2.0 §3.7.2.1); default `pbrMetallicRoughness` (`metallicFactor = 1.0`, `roughnessFactor = 1.0` when omitted); `alphaMode` (`OPAQUE`, `MASK` with `alphaCutoff` default `0.5`, `BLEND`); `doubleSided: true` → `CullMode::None`; explicit `GltfError::UnsupportedFeature` rejection of `sparse` accessors and `KHR_draco_mesh_compression` / `EXT_meshopt_compression` / `KHR_texture_basisu` required extensions. Embedded PNG images decode via `openkor_formats::png::decode_png_rgba8`.
- **Coordinate Conversion**: Standard glTF 2.0 (Blender default `+Y Up` export) uses right-handed `+X` right, `+Y` up, `+Z` toward viewer. OpenKOR uses right-handed `+X` right, `+Y` forward, `+Z` up. Apply the proper orthogonal rotation `C = R_x(+90°)` (`det = +1`, preserving CCW triangle winding verbatim):
  - Position / Normal: `(x, y, z)_ok = (x, -z, y)_gltf`
  - Quaternion: `(qx, qy, qz, qw)_ok = (qx, -qz, qy, qw)_gltf`
  - Scale: `(sx, sy, sz)_ok = (sx, sz, sy)_gltf`
  - Column-major Matrix: `M_ok = C * M_gltf * C^T`
  - UVs (`TEXCOORD_0`, `TEXCOORD_1`): top-left origin `(0, 0)` matches OpenKOR/wgpu directly (no V-flip).
  - **Mirrored & Non-Uniform Scale Nodes (`det(M) < 0`)**: Track node transform determinant; flip `CullMode` (`Cw` ↔ `Ccw`) when `det < 0`, and for static (non-animated) nodes bake inverse-transpose normals + corrected winding at upload time so `scene_3d.wgsl`'s `mat3(world_matrix)` normal transform stays accurate even under mirrored/non-uniform Blender transforms.
- **Alternatives Considered**: Adding the `gltf` crate (pulls `serde`/`serde_json`, violating OpenKOR's zero-`serde` invariant).

### 2. Offscreen `ForwardHemi` 3D RTT Side Mirrors (`Pass 1.5` Pre-Scene + True 3D Cab-Space Quads)
- **Decision**: Add two lazily-allocated offscreen side-mirror RTT slots (`SideMirrorSlot::{Left, Right}`) to `RenderEngine` (`crates/openkor-render/src/engine/{targets.rs,resources.rs,submit.rs,pipeline.rs,mod.rs}`):
  - **Adaptive Resolution & Aspect Ratio**:
    - Heavy trucks (portrait mirror): `128×256` on Android or `Low` preset; `256×512` on Desktop `Medium`/`High`/`Custom`; `384×768` on Desktop `Ultra`.
    - Passenger cars (landscape mirror, e.g. `0.16 m × 0.11 m`): `192×128` on Android or `Low`; `256×192` on Desktop `Medium`/`High`/`Custom`; `384×256` on Desktop `Ultra`.
    - Projection override: always build `mirror_cam.proj_mat = build_perspective_proj(1.0, physical_h / physical_w, true, None)` from the actual physical 3D mirror glass aspect ratio so neither truck nor passenger-car reflections ever stretch or squash.
  - **Strict `ForwardHemi` + `active_side_mirror` Isolation**:
    - Mirror RTT passes run **strictly under `ForwardHemi`** (`env_probe_frame_bg`, `env_probe_pipelines` 1×, `shadows_on = false`, `reflections_on = false`, zero `LightCull` compute dispatch, zero `hdr_width × hdr_height` viewport clamp corruption).
    - Plumb `let in_offscreen_aux = self.active_env_probe_face.is_some() || self.active_side_mirror.is_some();` across all `in_env_probe` isolation checks in `submit.rs` (`clear`, `pbr_eligible`, `primary_view_proj_latched`, `hdr_dirty`, `eff_debug_view`, `stats.scene_passes`, `draw_3d*`, `push_active_3d_op`) so side mirrors never clobber main-pass state or counters.
    - Add a 4th `BlitColorMode::ResolveLinearOnly` (`flags.y == 3u` in `resolve_blit.wgsl`) offset to `identity_blit_ub` and resolve each slot's `Rgba16Float` HDR target via `blit_glass_srgb_pipeline` into a `TextureId` registered in `self.textures` (`Rgba8UnormSrgb`, `RENDER_ATTACHMENT | TEXTURE_BINDING`, marked via `mark_texture_used_in_epoch`). Release all HDR/depth targets and destroy the registered `TextureId`s in `clear_side_mirror_targets()` on `Classic` switches, world unload, and `suspend_surface()`.
  - **Pass Ordering & Pre-Scene Data Dependencies (`renderer/mod.rs`)**:
    - Hoist `compute_player_mirror_geom` immediately before `Pass 1.5` (after `render_env_probe_passes` and `hoisted_clustered`, BEFORE both `if prepass_active` and `else` main branches).
    - Project the 8 corners of each mirror's 3D cab-space AABB through `cab_view_4x4 * cab_proj_4x4`; skip that slot's RTT pass when frustum-culled (all corners outside any NDC clip plane or `w <= 0.05`).
    - Pass `frame_precip_in: None` and build mirror `ForwardHemi` directional/local lights directly from `hoisted_clustered` (or active weather sun when `clustered_lighting = false`).
  - **Retail `CABINES.B3D` 3D Side Mirrors (Modern Mode, `Pass 5.25b`)**:
    - Draw in `Pass 5.25b` (just BEFORE `Pass 5.5` clears depth, so retail A-pillar and door frame naturally occlude the mirror) with **`z_enable = false, z_write_enable = false`** in strict painter's order (glass quad first, bezel quad second) so world depth (`near = 1..2200`) never Z-clips the mirror! Do NOT push to `self.last_side_mirrors` in Modern mode (preventing duplicate 2D HUD bezels).
    - Upload `m16\mirrL[L|H].msk` / `m16\mirrR[L|H].msk` via a dedicated sRGB helper (`upload_msk_with_space(..., TextureColorSpace::Srgb)`) so dark housings stay rich black in linear HDR rather than washing out to gray.
    - Anchor the glass quad at `cab_anchor = mounted_off - pm.cam_origin` with fixed physical meters (`0.18 m × 0.44 m` trucks tilted `~18°` inward toward the driver; `0.16 m × 0.11 m` passenger cars), and compute the bezel quad's 4 edges **asymmetrically** from the glass quad using the exact retail `.msk` cutout margin ratios `(ins_x/gw, (fw - ins_x - gw)/gw, ins_y/gh, (fh - ins_y - gh)/gh)` (`mirrLL`: `9/81, 18/81, 12/243, 13/243`; `mirrRL`: `8/38, 4/38, 6/114, 6/114`).
  - **`.glb` 3D Cabins**: Skip `Pass 5.25b` retail mirror quads whenever `cabin.glb` defines `MirrorGlassL`/`MirrorGlassR`; draw those meshes inside `Pass 5.5` (`CabMsaa`) with depth test/write enabled (`z_enable = true, z_write_enable = true, z_func = CompareFunc::LessEqual`), sampling `side_mirror_texture_id(Left/Right)` unlit (`SelectArg1`). Because `build_mirror_camera` already mirrors X (`proj_mat.m[0] < 0`), `MirrorGlassL`/`MirrorGlassR` UVs MUST run `u = 0 → 1` left-to-right from the driver's POV (`v = 0 → 1` top-to-bottom) without flipping U again.
  - **`Classic` Preset**: Keeps `retail_side_mirror_rects` + `m16\mirrLL/RL.msk` 2D sub-rect rendering verbatim and calls `clear_side_mirror_targets()`.
- **Alternatives Considered**: Running mirror RTTs with `Clustered` lighting (broken viewport clamp at `< 768p` and state leakage); keeping 2D `ScissorRect` quads with `z_enable = true` (Z-clips against world depth and still breaks `1 / z_view` perspective).

### 3. Modular 3D `.glb` Cabin Pipeline (`openkor-render::cabin_3d` + `cabin.ini`)
- **Decision**: Load `cabins/<Prefix>/cabin.glb` alongside optional minimal `cabins/<Prefix>/cabin.ini` (`schema_version = 1`, parsed via `openkor-formats::ini` over `Vfs`).
  - **PBR Channel Swizzle & Textureless Fallbacks**:
    - Swizzle glTF `metallicRoughnessTexture` `(G, B)` → OpenKOR `(R = roughness * roughnessFactor, G = metallic * metallicFactor)` linear `Rgba8Unorm`.
    - Always keep `stage[0]` active (`Modulate` with a `1×1` white fallback `TextureId`) on `.glb` materials lacking `baseColorTexture` so `submit.rs:1494` (`pbr_eligible`) never silently drops normal/roughness/emissive maps.
    - For `.glb` materials with `emissiveFactor > 0` and no `emissiveTexture`, synthesize a `1×1` tinted sRGB emissive texture so dynamic dimming works identically.
    - **Backlight Off Guard**: Because `scene_3d.wgsl:1242` treats `emissive_gain <= 0.0` as `1.0`, whenever effective backlight intensity `<= 1e-4`, `Cabin3dBank` MUST clear `PBR_MAP_EMISSIVE` from `state.pbr_maps.mask`.
  - **Named 3D Node Animation (Column-Vector Post-Multiply `rest_col * R_col`)**:
    - Rigid local-axis rotation around each node's authored glTF pivot using column-vector composition `world_col = parent_world_col * local_rest_col * axis_rot_col(angle)`:
      - `Wheel`: local axis (default `Z`, configurable via `[WHEEL] axis`) rotated by `wheel_angle_rad`.
      - `Speed`, `Tacho`, `Fuel`: local axis (default `Y`) rotated by `zero_deg + sweep_deg * norm` using normalized `speed_norm`/`tacho_norm`/`fuel_norm` (`0..=1`) exposed on `CabRenderInfo`.
      - `Wiper0..Wiper3`: local axis (default `Y`) rotated by `zero_deg + sweep_deg * normalize_wiper_sweep(wiper_rot_y)` where `normalize_wiper_sweep(rot_y) = (-rot_y / (HALF_PI_RETAIL - RETAIL_WIPER_MIN)).clamp(0.0, 1.0)` (since `wiper_rot_y()` runs `0.0` parked → `-1.9269908 rad` full sweep).
      - `Glass`: rendered only when `show_glass && has_env_capture()` with `stage[0] = glass.txr` (`color_op = SelectArg1(Texture)`, `alpha_op = SelectArg1(Texture)`, `address_u = TexAddress::Wrap`, `address_v = TexAddress::Clamp`) and **`stage[1] = glass_env.txr` (`color_op = SelectArg1(Texture)`, `alpha_op = SelectArg2(Current)`, `tex_coord_index = 1`, `TexAddress::Clamp`, `SURFACE_REFRACTIVE_GLASS`)**. If the `.glb` `Glass` primitive omits `TEXCOORD_1`, `Cabin3dBank` automatically synthesizes normalized `uv1 = [(uv0.u - u_min) / (u_max - u_min), uv0.v]` so multi-wiper `u ∈ [0..3]` never clamps sectors 2–3!
      - Both `upload_textures_guarded` (`renderer/mod.rs:2535, 2810`) AND `capture_env_post_scene` (`renderer/mod.rs:2848`) are gated on forward cab look (`|wrap_pi(eff_yaw)| <= 0.75 && |pitch| <= 0.45`) so looking rearward during rain never overwrites `glass_env.txr` with the rear cab wall.
      - `Hood`, `Hood_dmg1`, `Hood_dmg2`: selected by `damage_fc_slot` when `[HOOD] mode = glb`.
      - `Prop_<cond>` / `Indicator_<cond>`: toggled by live `CabinCondition` (`ignition`, `headlights`, `highbeam`, `extra_lights`, `fuel_low`, `handbrake`, `trailer`, `auto_gearbox`, `radar_installed`, `radar_alert`, `abs_installed`, `nitro_installed`, `nitro_active`, `armor_installed`, `engine_upgraded`, `brakes_on`, `reversing`, `damage_high`, `gear:r|n|1..9`). `Indicator_*` renders self-lit (`lighting_enable = false`, Bloom-independent).
  - **Depth & Pass Order in `Pass 5.5` (`CabMsaa` / Always-On `ForwardHemi`)**:
    - Open `ForwardHemi` for `.glb` cabins under **every** non-`Classic` preset (including `Custom` with `clustered_lighting = false`, reusing `render_env_probe_passes`'s weather-sun fallback when `clustered_frame` is `None`).
    - 1. `engine.clear(ClearFlags::DEPTH, [0.0; 4], 1.0, None)` (Reversed-Z far).
    - 2. Hybrid `retail_b3d` `*Capot` (if `hood_mode = retail_b3d`): isolated via `SceneOverrides` hiding sibling subtrees under `cab.cab_root` (preserving `ZilCabSpace`) with **`z_enable = true, z_write_enable = true, z_func = CompareFunc::LessEqual` forced** on compiled batches (overriding `CABINES.RES` `noz`).
    - 3. Opaque & `MASK` `.glb` meshes (shell, dash, wheel, seats, 3D mirror housings, `MirrorGlassL/R`, needles, `Wiper0..3`, `Prop_*`, `Indicator_*`, `Hood*`) with `z_enable = true, z_write_enable = true, z_func = CompareFunc::LessEqual`.
    - 4. Hybrid `retail_b3d` `Wiper*`/`WWiper*` (if `wipers_mode = retail_b3d`): isolated via `SceneOverrides` with **`z_enable = true, z_write_enable = true, z_func = CompareFunc::LessEqual` forced** (preventing `CABINES.RES` `wiper ... noz` from drawing through `.glb` A-pillars/dashboard).
    - 5. Translucent (`BLEND`) `.glb` meshes & `Glass` raindrop mesh with `z_enable = true, z_write_enable = false, z_func = CompareFunc::LessEqual` (`SrcAlpha/InvSrcAlpha`).
  - **PSO Warmup (`engine/pipeline.rs`)**: Extend `enqueue_warmup_pipelines` to pre-warm 1× `cull = 2` `ForwardHemi` mirror PSOs, `ForwardHemi + HAS_PBR_MAPS` with `may_discard = true` (`MASK`) and `alpha_blend + LessEqual`, and unlit `shading_mode = 0` with `z_write = true + LessEqual` (`MirrorGlassL/R`, `Indicator_*`).
  - **UI & Hot Reload**:
    - Add `ctrl: bool` to `UiInputEvent::Key` (`openkor-ui/src/input.rs`), forward `modifiers.ctrl` in `translate_app_event_to_ui` (`session/mod.rs`), and intercept `Ctrl+F5` at the top of `UiController::handle_input` (`openkor-ui/src/controller.rs`) before `dev_menu.open` and `CbRadio` (`F5`).
    - In `dev_menu.rs` Tab 5 (`cy + 158..184`, min `left_w = 353 px` at `620×440`), split cleanly into 3 non-overlapping controls: `MSAA` (`116 px`) + `6 px` + `"Reload PBR/Каб"` (`124 px`) + `6 px` + `[x] АвтоКаб` (`101 px`) = `353 px`, keeping `box_y = cy + 216` (`box_h >= 110 px`) unchanged.
    - Auto-reload polls every `0.5 s` using wall/render `dt` (never sim clock) and safely returns `false` when `Vfs::stat` reports `mtime_nanos == 0` (Android APK assets).

### 4. Retail Exporter (`tools/b3d_to_glb.py`) & Stage 2 Reference ZIL Cabin
- **Decision**: Ship pure-Python `tools/b3d_to_glb.py` reading `<game-dir>/COMMON/CABINES.B3D`, `COMMON/CABINES.RES`, and optional `COMMON/COMMON.RES` (for `Index8` `.txr` palette lookup), resolving intra-file `kind 18` link (`refer`) nodes (`WiperSpace`/`Wiper1Space`/`Wiper2Space`, `GlassKey` active slot `1`, `RD_Key` active slot `1`), converting OpenKOR Z-up → glTF Y-up via `C^T = R_x(-90°)`, embedding PNG textures, and writing an exact-scale Blender-ready `.glb` with named pivot nodes (`Wheel`, `Speed`, `Tacho`, `Fuel`, `Wiper0..2`, `Glass`, `Radar`, `Hood`, `MirrorL`, `MirrorR`).
- **Stage 2 (External `--mod-dir`)**: Export `ZilCab` via `tools/b3d_to_glb.py`, keep the exact retail front 3D skeleton, extend into a closed 3D 360° cabin `.glb` (doors, B-pillars, roof, floor, pedals, seats, rear wall + window, 3D mirror brackets/housings, 3D volumetric steering wheel, HD/PBR textures, factory dial backlighting), and verify live Metal GPU captures across all views.

## Risks / Trade-offs

- **[Risk] RTT mirror GPU cost on low-end / Android GPUs** → Mitigation: Strict `ForwardHemi` (no `LightCull`, no CSM/SSR), frustum culling per side mirror, `128×256` / `192×128` cap on Android/Low, immediate teardown on `Classic` or `suspend_surface()`.
- **[Risk] Hand-written JSON/GLB parser edge cases on Blender exports** → Mitigation: Support full core glTF 2.0 binary spec (`u8`/`u16`/`u32`/non-indexed, `byteStride`, normalized `u8`/`u16` attributes, flat-normal synthesis, `det < 0` mirrored nodes, `doubleSided`, `alphaCutoff`), reject `sparse`/Draco/Meshopt/Basis cleanly with `GltfError::UnsupportedFeature`, and verify with synthetic + `b3d_to_glb.py` round-trip tests.
- **[Risk] Hybrid `retail_b3d` `*Capot` / `Wiper` `noz` bleeding through `.glb` pillars** → Mitigation: Force `z_enable = true, z_write_enable = true, z_func = CompareFunc::LessEqual` on hybrid retail batches inside `Pass 5.5` and isolate via `SceneOverrides`.
- **[Risk] Retail `CABINES.B3D` 3D mirror quad alignment across diverse vehicles** → Mitigation: Asymmetric bezel margins from exact `.msk` pixel ratios, physical aspect ratio projection for both portrait trucks and landscape cars, and `Classic` 2D fallback preserved verbatim.

## Migration Plan

- Strictly opt-in and backward-compatible:
  - `GraphicsPreset::Classic` remains 100% retail (2D `m16\mirrLL/RL.msk` mirrors, vanilla `CABINES.B3D`, zero RTT mirror or `.glb` allocations).
  - Non-`Classic` presets immediately receive perspective-accurate 3D RTT side mirrors on all retail cabins and automatically activate `Cabin3dBank` whenever `cabins/<Prefix>/cabin.glb` is present in `Vfs` / `--mod-dir`.
  - No changes to `TRUCK.INI`, `openkor.ini`, `dev_menu.ini`, `.pl1`, or `.tr`.
