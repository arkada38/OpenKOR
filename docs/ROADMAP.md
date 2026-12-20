# OpenKOR Graphics & Rendering Roadmap

This document defines the long-term architectural plan for upgrading **OpenKOR** from its Direct3D 7 fixed-function parity renderer to a modern, lightweight, cross-platform **`wgpu` + WGSL** rendering architecture — delivering dynamic shadows, reworked per-pixel HDR lighting, reflections, atmospheric effects, high-refresh smoothness, and future mod/PBR extensibility across **macOS (Metal)**, **Windows (DX12 / Vulkan)**, **Linux (Vulkan)**, and **Android (Vulkan)**.

---

## 1. Guiding Principles & Art Direction

1. **Preserve the Gritty 2001 Trucker Atmosphere**
   - Visual upgrades must reinforce the grounded, rugged mood of *Hard Truck 2: King of the Road* — never turn dusty KamAZ/ZIL trucks into glossy, plastic-looking "showroom" toys.
   - By default, retail vehicle paint uses **authentic satin/matte roughness (`~0.45–0.65`)** with subtle, soft sky/streetlamp bounce rather than mirror clearcoat. Crisp reflections are reserved for **wet asphalt, puddles, rivers/lakes/sea, glass, and headlights** (glossy car clearcoat remains strictly opt-in / disabled by default, or authored per-material by future PBR mods).
   - Retail color palettes and 2-stage texture combiners remain faithful: once linear HDR shading lands in Phase 2, tone mapping (`ResolveLinear` + sRGB OETF) preserves colors below `1.0` cleanly and smoothly compresses HDR highlights without washing out day scenes or greying out dark nights.

2. **Modern GPU APIs Only — No OpenGL ES 3 Legacy Tax**
   - Standardize exclusively on **Vulkan** (Android `arm64-v8a` / Linux / Windows), **Metal** (macOS / iOS), and **DirectX 12** (Windows).
   - Drop the legacy `gles` backend feature and request adapter-safe modern limits via `wgpu::Limits::downlevel_defaults().using_resolution(adapter_limits).using_alignment(adapter_limits).or_worse_values_from(&adapter_limits)` (zeroing unused `max_storage_textures_*`).
   - Respect Vulkan 1.1 mobile hardware floors on Adreno/Mali/Xclipse (where `wgpu-hal` caps combined fragment output resources under `maxFragmentCombinedOutputResources == 8`): keep compute workgroups at **`<= 128`** threads (`x/y <= 128, z <= 64`) and bind at most **`<= 2` storage buffers in any single shader stage**.

3. **Single Unified Pipeline ("Classic" as a Preset, Not a Second Engine)**
   - Maintain **one** clean, modular `FramePipeline` rather than two parallel rendering engines.
   - A **"Classic"** preset simply toggles off dynamic shadows, dynamic reflections/SSR, bloom, GTAO, volumetric beams, and No-LOD inside the unified pipeline — giving purists and low-power devices an authentic 2001 presentation with zero dual-engine maintenance burden.

4. **Desktop Quality + Mobile TBDR Performance**
   - Design for both high-resolution desktop GPUs (Apple Silicon, discrete DX12/Vulkan) and mobile Tile-Based Deferred Rendering GPUs (**Android Vulkan** Adreno/Mali/Xclipse).
   - Keep **native hardware MSAA (`1×`/`2×`/`4×`)**, minimize off-chip memory bandwidth via explicit TBDR `StoreOp::Discard`, keep depth/normal prepasses **strictly optional** (disabled on Mobile Vulkan where Clustered Forward+ needs no prepass), and run light culling on the GPU so Android gets modern lighting, shadows, and reflections at smooth frame rates via scalable presets.

5. **Strict OpenKOR Invariants & Fixed-Timestep High-FPS Architecture**
   - `#![forbid(unsafe_code)]` across all rendering and domain crates (`crates/openkor-render`, `crates/openkor-scene`, `crates/openkor-ui`, `crates/openkor-app`). Never rely on `unsafe` GPU APIs such as `wgpu::Device::create_pipeline_cache`.
   - Keep simulation/physics strictly on its deterministic **fixed `60 Hz` timestep** (`DEV-003`) so suspension, collisions, `.tr` replays, multiplayer, and `openkor-oracle` remain frame-rate-independent, while keeping **rendering fully unlocked (`60 / 90 / 120 / 144 / 240+ Hz`)** via sub-tick pose interpolation (`alpha`).
   - Zero impact on simulation determinism, `.pl1` save compatibility, `.tr` replay compatibility, `openkor-oracle`, or `TRUCK.INI` (retail-only keys stay in `TRUCK.INI`; OpenKOR user settings live in `openkor.ini` via `openkor-formats::ini` and `openkor-vfs`, with `dev_menu.ini` reserved for `F11` debug tools and teleport bookmarks).
   - All deliberate presentation departures continue to be tracked in [`docs/DEVIATIONS.md`](DEVIATIONS.md).

---

## 2. Target Rendering Architecture

### Why Clustered Forward+ Instead of Classic 4-RT Deferred

Classic Deferred Shading writes 4 full-screen G-buffer targets (`albedo`, `normal`, `fog`, `light`), breaks hardware MSAA, increases mobile memory bandwidth, and forces transparents, water, cabin interiors, and rear-view mirrors onto a separate legacy forward path.

OpenKOR instead adopts **Clustered Forward+ with an Optional Prepass & Lightweight `FramePipeline`**:

- **Hardware MSAA (`2×`/`4×`) works natively** — crisp wires, fences, road signs, and distant truck silhouettes, resolving cheaply in on-chip tile memory on Apple Silicon and Android Vulkan.
- **No mandatory Depth Prepass** — Clustered Forward+ builds 3D frustum clusters analytically, so Mobile Vulkan and Classic/Low presets skip prepasses entirely and keep maximum TBDR efficiency.
- **Unified shading everywhere** — opaque world, trees, water, glass, cabin interior, and rear-view mirrors all share the same lighting, HDR, and shadow math via `SceneView` profiles.
- **Clean MSAA + SSR + TBDR separation**:
  - When **SSR is off** (Mobile Vulkan / Low / Classic): Pass 5 (Opaque + Cutout + `SolidHighAlpha` + `$$People`) and Pass 7 (soft transparents + water) execute in **one unbroken MSAA render pass** with full `StoreOp::Discard` on both MSAA color and depth.
  - When **SSR is on** (Desktop High / Ultra): Pass 5 (Opaque + Cutout + Z-writing `SolidHighAlpha` and `$$People`) **skips specular IBL on SSR-eligible wet-road/puddle surfaces** and resolves `scene_hdr_msaa` into `scene_hdr_resolved` with **`StoreOp::Discard` on MSAA color**; a single render-pass **Depth Resolve** (`texture_depth_multisampled_2d` → `1× Depth32Float` via `@builtin(frag_depth)`, min/nearest in Reversed-Z) runs **once per frame** (after Pass 3 when Prepass covers Pass-5 depth writers, or after Pass 5 when Prepass is off); Pass 6 traces Half/Full-Res SSR into a dedicated `ssr_tex` (`F * mix(env_cubemap, ssr, confidence)`) and **additively** composites `ssr_tex` onto `scene_hdr_resolved`; Pass 7 (soft transparents: water, glass, particles, glares) renders single-sampled over `scene_hdr_resolved` against resolved depth; Pass 8 renders mirrors into a small dedicated MSAA target → resolve → blit into `mirror_rect` (or `1×` scissored) and renders the 3D cabin either `1×` over `scene_hdr_resolved` (`LoadOp::Load`) or via a transparent-cleared `cab_msaa` → `cab_1x` premultiplied-alpha composite (never resolving directly into `scene_hdr_resolved`, which would clobber the full target).

### Four Architectural Pillars

1. **Semantic PBR-Compatible Material IR (`SemanticMaterial`) & `SurfaceFlags`**
   - Lives in `openkor-render` (at `SceneAssetBank`, where `TextureAlphaKind` is known, preserving strict headless layering of `openkor-scene`).
   - Translates `.b3d`/`.res` materials once into explicit surface classes (`Standard`, `CarPaint`, `Road`, `Water`, `Foliage`, `Glass`, `Emissive`, `Decal`), physical properties (`base_color`, `roughness`, `metallic`, `clearcoat`, `wetness`, `emissive`, `alpha_mode`), and a compact **`SurfaceFlags` (`u32`) bitmask** (`IS_ROAD | IS_WATER | IS_FOLIAGE | IS_GLASS | IS_DECAL | IS_SKY | IS_UNLIT | TWO_SIDED | CAST_SHADOWS | RECEIVE_SHADOWS`).
   - Supports a lightweight data-driven override table (`materials.ini` via `openkor-formats::ini` and `Vfs`/`--mod-dir`) so special retail surfaces (chrome, neon signs, dashboards, frosted glass) and community mods can be tuned without hardcoding material-name branches in Rust.

2. **Split `Vertex3D`/`Vertex2D`, Frequency-Separated Bind Groups & `<= 2` SSBOs/Stage Budget**
   - Splits the legacy 76-byte `GpuVertex` into a compact **`Vertex3D` (`36 bytes`)** — `pos: Float32x3` (12), `normal: Snorm8x4` (4), `color: Unorm8x4` (4), `uv0: Float32x2` (8), `uv1: Float32x2` (8) (preserving full `f32` precision for world-tiled road/terrain UVs) — and **`Vertex2D` (~28–32 bytes)** (keeping `sharp_2d` UV-clamp strictly on 2D UI quads). Derives tangent frames in the fragment shader (**screen-space cotangent frame** via `dpdx`/`dpdy`) for normal maps and puddle ripples without expanding `.b3d` vertex buffers.
   - Replaces the legacy 1424-byte per-draw `DrawUniforms` block with three stage-split bind groups so **no shader stage exceeds 2 SSBOs** and `wgpu` storage access classes match strictly:
     - `@group(0)` **Frame / View (Render)**: camera matrices, `prev_view_proj` + `frame_index` / blue-noise jitter (for temporal denoising), time, weather/wetness, sun/moon, **2 `FRAGMENT`-only read-only SSBOs** (`lights` + packed `cluster_grid_and_indices`, `read_only: true`), shadow maps, environment cubemap (bound once per pass). Pass 4 Compute uses its own dedicated `COMPUTE`-only bind group (`lights` `read_only: true`, `cluster_grid_and_indices` `read_only: false`).
     - `@group(1)` **Material**: per-texture-format sRGB/linear textures (`GpuTexture::format`), samplers, and semantic surface parameters (compact in Phase 2; extended with optional PBR maps in Phase 7).
     - `@group(2)` **Object / Instance**: **1 `VERTEX`-only read-only SSBO** for world transforms, dynamic palette tints (decoupling weather palette slots `4` & `8` from static GPU slabs, forwarded via `VsOut`), and per-instance flags.

3. **Immutable Per-Frame Dynamic Override Snapshot (`PreparedRenderFrame`)**
   - Extracts all per-frame dynamic state **once per frame** into an immutable `PreparedRenderFrame`: active vehicle poses/wheels/cab rock/damage & light switches, falling trees, main-camera terrain foliage (decoupled from `TerrainRenderer::last_solid_trees`), `Faza8Key`, sky/weather params, and all active scene lights + `OffscreenLamps`.
   - Every `SceneView` (`Main`, `Mirror`, `CSM`, `Spot`, `Cubemap`) then runs its own clean, read-only traversal over `(&SceneGraph, &PreparedRenderFrame)` — portal-culled for `Main`/`Mirror`, portal-free room-sphere traversal with main-camera LOD for `Shadow` — eliminating repeated `&mut SceneGraph` mutations and guaranteeing shadow/probe passes can never mutate physics/Oracle state.

4. **Lightweight `FramePipeline` + `FrameTargets` & Composable WGSL Shaders**
   - Rely on `wgpu-core`'s built-in automatic barrier and layout management rather than over-engineering a custom DAG compiler: use a clean `FrameTargets` resource manager (handling resize, MSAA, suspend/resume, and explicit TBDR `StoreOp::Discard`), a modular `FramePipeline`, safe loading-screen pipeline pre-warming, and a built-in `PassProfiler` (CPU timings + strictly optional `wgpu::Features::TIMESTAMP_QUERY` with silent fallback on Android drivers without GPU timestamps).
   - Decompose monolithic `shaders.rs` into modular `.wgsl` files (`crates/openkor-render/shaders/`) with pure-Rust shared includes (`camera`, `lighting`, `shadows`, `pbr`, `tone_map`), WGSL **`override` constants**, and unit tests validating WGSL compilation and Rust ↔ WGSL struct layout parity.

### Frame Pipeline Overview

```mermaid
flowchart TD
    PREP["0. PreparedRenderFrame: 1x/frame immutable dynamic overrides (vehicles, foliage, lights, weather)"] --> S
    S["1. Shadow Passes: Sun/Moon CSM + Headlight/Spotlight Atlas (read-only portal-free traversal)"] --> E
    E["2. Env Probe Pass: 1 Cubemap face/frame (sky + terrain + large rooms)"] --> P
    P["3. Optional Prepass: Depth + (oct_normal.xy, roughness, coverage_alpha) (Phase 5+ Desktop only)"] --> C
    C["4. Light Culling (Compute <= 128, own BG) + Single Depth Resolve (here if Prepass on) -> Optional GTAO"] --> F
    F["5. Main Opaque, Cutout, SolidHighAlpha & $$People Forward+ HDR Pass (Rgba16Float + MSAA, reads GTAO)"] --> SS
    SS["6. Optional SSR Pass: Resolve Pass 5 (Discard MSAA) -> trace ssr_tex -> additive composite on scene_hdr_resolved"] --> T
    T["7. Soft Transparent & Water Pass (1x over resolved HDR + resolved depth if SSR on; same MSAA pass if SSR off)"] --> CAB
    CAB["8. Cabin & Mirrors Views (HDR glass capture, dedicated mirror blit, 1x or premul-alpha cab composite)"] --> PP
    PP["9. Post-Process Pass: HDR Bloom -> ResolveLinear + sRGB OETF (scene_hdr -> scene_ldr) -> Optional FXAA"] --> UI
    UI["10. UI / HUD / Map Pass on scene_ldr (Sharp-Bilinear HUD, Anti-Aliased Map, GrabbedScene, PNG, .pl1 Thumb)"]
```

### Scalability Matrix

| Feature | Classic Preset | Mobile Vulkan (60 FPS) | Desktop High | Desktop Ultra |
|---|---|---|---|---|
| **Lighting** | Unified Forward (8-light parity, no shadows) | Clustered Forward+ HDR (no prepass) | Clustered Forward+ HDR | Clustered Forward+ HDR |
| **Anti-Aliasing** | 1× / 2× MSAA | 2× MSAA or 0.75–0.85 Scale | 4× MSAA | 4× MSAA |
| **Sun/Moon CSM** | Off (retail blobs) | 2 cascades (1024²) | 3 cascades (2048²) | 4 cascades (2048²) |
| **Headlight / Spot Shadows** | Off | Player headlights (512²) | Player + nearby traffic/lamps | Full prioritized atlas |
| **Reflections** | Retail static env layer | Single Cubemap + wet specular | Cubemap + Half-Res SSR + Puddles | Cubemap + Full-Res SSR + Puddles |
| **Post-Process** | Tone map only | Light HDR Bloom | Bloom + GTAO | Bloom + GTAO + Volumetric Beams |
| **LOD** | Retail LOD | Retail / Extended | No-LOD | No-LOD + Extended Draw Distance |

---

## 3. Phased Implementation Roadmap

Each phase is self-contained, shippable, and gated by the full OpenKOR verification suite (`cargo fmt`, `clippy`, `cargo test`, `tools/rust_audit.py`, and deterministic offscreen `wgpu` golden tests).

---

### Phase 0 — Modern Backend Baseline, Reversed-Z & HDR/LDR Target Boundary *(Done)*

*Remove legacy API constraints, establish `Depth32Float` Reversed-Z, and separate 3D HDR targets from 2D/UI LDR targets while preserving exact D3D7 parity.*

- **Drop OpenGL ES 3 (`gles`) & Lift `wgpu::Limits` Safely**
  - Remove the `gles` feature from [`crates/openkor-render/Cargo.toml`](../crates/openkor-render/Cargo.toml), remove the Android Vulkan→GLES fallback in [`crates/openkor-render/src/engine/mod.rs`](../crates/openkor-render/src/engine/mod.rs), and update backend docs (`README.md`, `README.ru.md`, `openspec/specs/rust-render/spec.md`).
  - Raise device limits in [`crates/openkor-render/src/engine/init.rs`](../crates/openkor-render/src/engine/init.rs) to `wgpu::Limits::downlevel_defaults().using_resolution(adapter_limits).using_alignment(adapter_limits).or_worse_values_from(&adapter_limits)` (zeroing unused `max_storage_textures_*`), keeping compute workgroup limits within Vulkan 1.1 floors (`<= 128` invocations, `x/y <= 128, z <= 64`) and shader stages at `<= 2` SSBOs each so Adreno/Mali/Xclipse never fail `request_device`.
- **`Depth32Float` + Reversed-Z (Scoped to `openkor-render`)**
  - Migrate `scene_depth` from `Depth24Plus` to `Depth32Float` with `TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING` (ready for future depth resolve) and Reversed-Z (`near = 1.0`, `far = 0.0`), applied strictly at the `openkor-render` boundary so `openkor-scene` retains its D3D7 standard-Z `proj_4x4` (preserving mirror anchor projection and headless tests).
  - Invert `CompareFunc` mappings (`Less` ↔ `Greater`, `LessEqual` ↔ `GreaterEqual`), flip and recalibrate `decal_depth_bias` (`+constant`, `+slope_scale` tuned for `Depth32Float` ULP precision, verifying water/glass remain artifact-free until Phase 2 narrows bias to `IS_DECAL`), and audit all hardcoded `depth = 1.0` clears (main scene, mirrors, sub-rect clears, `CLEAR_WGSL`) and `XYZRHW` depth mapping to `FAR_DEPTH = 0.0`.
- **Per-Texture Format & Explicit `scene_hdr` → `scene_ldr` Boundary**
  - Store per-texture `wgpu::TextureFormat` on `GpuTexture` (supporting mixed `Rgba8UnormSrgb`, `Rgba8Unorm`, and `Rgba16Float` textures).
  - Allocate 3D **`scene_hdr` (`Rgba16Float`)** alongside 2D/UI **`scene_ldr` (`Rgba8Unorm` `1×`)**; probe `MULTISAMPLE_RESOLVE` strictly on `Rgba16Float` (never on `Depth32Float`) and `MULTISAMPLE_X2` / `MULTISAMPLE_X4` on both `Rgba16Float` and `Depth32Float` via `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`.
  - Add an explicit `resolve_hdr_to_ldr()` boundary between 3D world rendering and `snapshot_scene()` / `ui_renderer.submit()`:
    - In Phase 0 (before Phase 2's linear color-space switch), `resolve_hdr_to_ldr()` is **strictly identity on `[0..1]`** (no non-linear shoulder curve or sRGB OETF yet) so D3D7 colors and existing golden tests remain bit-faithful.
    - Keep **in-world 2D draws** (`BACKFILES` in `Pass 0.5`, `frame.sprites_2d`, and `Pass 5.25b` side-mirror bezels drawn before `Pass 5.5` 3D cab A-pillars) rendering into `scene_hdr`, and keep **UI/HUD 2D draws** (`GrabbedScene`, `72×54` `.pl1` thumbnails, `F6` PNG readbacks, `present_2d`, menus, HUD, `dev_menu`) strictly on `scene_ldr`.
    - Make **`capture_glass_refraction` (`txr\glass_env.txr`)** format-safe with `scene_hdr` (resolving `scene_hdr_msaa` first and matching `GpuTexture::format`, ready for linear HDR in Phase 2).
  - Add a baseline deterministic offscreen `wgpu` golden test covering Reversed-Z + `scene_hdr` → `scene_ldr` identity + MSAA right in Phase 0.

---

### Phase 1 — Quick Wins, `openkor.ini` & Graphics Settings Menu *(Done)*

*Ship immediate player-facing improvements in a fast, low-risk milestone before rewriting the 3D shader core.*

- **"No LOD" Mode (`no_lod`) & Draw Distance**: option in `openkor-scene` ([`visibility.rs`](../crates/openkor-scene/src/visibility.rs)) to disable distance LOD reduction and retain wheels, bumpers, lights, and details on distant vehicles and props, plus optional draw/fog distance scaling.
- **Render Scale (`0.50–1.50`)**: decoupled internal 3D resolution `(scaled_w, scaled_h)` on `scene_hdr` with crisp scaling to native `scene_ldr` — explicitly scaling in-world 2D (`Pass 5.25b` mirror bezels and `frame.sprites_2d`) to `(scaled_w, scaled_h)` so mirrors and world sprites stay accurately aligned at any render scale.
- **Unified User Settings (`openkor.ini`) & In-Game Graphics Menu**:
  - Store all OpenKOR user preferences (graphics presets, shadows, reflections, post-processing, MSAA, Render Scale, No-LOD, HUD, touch, and frame pacing: **VSync**, **FPS cap `30 / 60 / 90 / 120 / 144 / Uncapped`**, and **render interpolation**) in `openkor.ini` using the existing zero-dependency `openkor-formats::ini` parser over `openkor-vfs`.
  - Keep `TRUCK.INI` strictly retail-compatible and perform a one-time non-destructive migration of existing user keys from `dev_menu.ini` into `openkor.ini` while preserving CLI-override non-clobbering (`--msaa`, `--vsync`, `--max-fps`), leaving `dev_menu.ini` for `F11` debug tools and teleport bookmarks.
  - Integrate the pure-Rust `openkor-ui` scrollable **Graphics Settings** screen cleanly with retail UI: unified directly inside the Main Menu ring (`GraphicsOptions` with retail `LOAD.RES` arrows/scrollbar/`c\def`/`g\canc`, keeping retail `Quality`/`Detail` persisted in `TRUCK.INI`) and via a programmatic **Graphics** entry in `EscMenu`/`MpEscMenu` (requiring zero new retail `.msk` assets), supporting keyboard, mouse (+ wheel & thumb drag), gamepad, and Android touch with `Classic` / `Low` / `Medium` / `High` / `Ultra` / `Custom` presets.

---

### Phase 2 — Modern 3D Core & Decoupling from Direct3D 7 *(Done)*

*Replace the D3D7 state-machine bottleneck with clean semantic materials, compact geometry, linear HDR shading, modular WGSL shaders, and an immutable per-frame override snapshot.*

- **Split `Vertex3D` (`36 bytes`) / `Vertex2D` & Screen-Space Cotangent Helper**
  - Replace the monolithic 76-byte `GpuVertex` with compact `Vertex3D` (`pos: Float32x3`, `normal: Snorm8x4`, `color: Unorm8x4`, `uv0: Float32x2`, `uv1: Float32x2` — 36 bytes, keeping full `f32` precision for world-tiled road/terrain UVs) and dedicated `Vertex2D` (~28–32 bytes for `sharp_2d` UI quads).
  - Add a shared WGSL screen-space cotangent frame helper (`dpdx`/`dpdy`) for normal/ripple perturbation without expanding `.b3d` vertex buffers.
- **`SemanticMaterial`, `SurfaceFlags` & `materials.ini` Overrides**
  - Classify `.b3d`/`.res` materials in `openkor-render` (`SceneAssetBank`, using `TextureAlphaKind`) into semantic surface classes (`Standard`, `CarPaint`, `Road`, `Water`, `Foliage`, `Glass`, `Emissive`, `Decal`) + `SurfaceFlags` (`u32`) bitmask, layered with optional `materials.ini` overrides via `openkor-formats::ini` and `Vfs`/`--mod-dir`.
  - Set authentic matte/satin default roughness (`~0.45–0.65`) for retail vehicle paint and restrict `decal_depth_bias` strictly to `IS_DECAL`.
  - Enable **`alpha_to_coverage`** (`blend = None`, with `fwidth`-scaled cutout alpha around the threshold) on `OpaqueCutout` foliage and fences **strictly when `msaa_samples > 1`**, automatically falling back to fragment `discard` (`alpha <= 15/255`) at `msaa_samples == 1` and in all shadow/depth-only passes.
- **Atomic sRGB → Linear Shading, `ResolveLinear` & Static-Slab Palette Decoupling**
  - Upgrade CPU mipmap generation in [`crates/openkor-render/src/pixels.rs`](../crates/openkor-render/src/pixels.rs) to sRGB → linear → box filter → sRGB; upload 3D albedo textures (and in-world 2D sprites/bezels/backdrops) as hardware-decoded **`Rgba8UnormSrgb`** while keeping UI, masks, and data textures in `Rgba8Unorm`.
  - Decompose retail 2-stage gamma texture combiners cleanly into linear direct-lit albedo vs. ambient + emissive, and activate **`ResolveLinear` tone mapping + `exposure` / `glow_gain` + sRGB OETF** in `resolve_hdr_to_ldr()` atomically (keeping `glass_env.txr` color-space consistent).
  - Move dynamic weather palette tints (slots `4` and `8`) out of baked static slab vertices into the `@group(2)` `VERTEX` buffer (forwarded via `VsOut`) so road and unlit meshes remain GPU-resident across weather/lightning transitions.
- **`PreparedRenderFrame`, Modular WGSL & `FramePipeline`**
  - Introduce per-frame immutable `PreparedRenderFrame` dynamic overrides (vehicle poses/wheels/cab rock/switches, falling trees, terrain foliage, `Faza8Key`, weather/sky, active lights) so every `SceneView` executes clean read-only traversal over `(&SceneGraph, &PreparedRenderFrame)`.
  - Split monolithic `shaders.rs` into modular `.wgsl` files (`crates/openkor-render/shaders/`) with pure-Rust shared includes, WGSL `override` constants, and unit tests verifying WGSL compilation and Rust ↔ WGSL struct layout parity.
  - Switch to 3 stage-split bind groups (`@group(0)` Frame/View with `prev_view_proj` + `frame_index` + 2 `FRAGMENT`-only `read_only: true` SSBOs, `@group(1)` compact Material, `@group(2)` 1 `VERTEX`-only `read_only: true` Object/Instance SSBO; compute light culling uses its own `COMPUTE`-only bind group with writable `cluster_grid_and_indices`) respecting the `<= 2` SSBOs/stage budget.
  - Build lightweight `FrameTargets` + `FramePipeline` managing resize/suspend lifecycle, explicit TBDR `StoreOp::Discard`, safe loading-screen pipeline pre-warming, and `PassProfiler` (CPU timings + strictly optional `TIMESTAMP_QUERY` GPU timestamps in `F11`).

---

### Phase 3 — Reworked Per-Pixel Lighting (Clustered Forward+) *(Done)*

*Eliminate Direct3D 7's Gouraud vertex lighting and 8-light-per-object ceiling across all views — without any unnecessary prepass.*

- **GPU Clustered Light Culling (WGSL Compute)**
  - Divide the view frustum analytically into 3D screen-tile × exponential-depth clusters (no depth prepass required); cull all active point, spot, and vehicle-beam lights in a WGSL compute pass (`<= 128` threads/workgroup, `cluster_grid + light_indices` packed into 1 SSBO; directional sun/moon/lightning evaluated globally).
- **Scene-Wide Lighting Fixes for Retail Content**
  - **Global Subtree Lamps**: lift the lexical scoping of `SceneNodeKind::Light { global_pass: false }` ([`visibility.rs`](../crates/openkor-scene/src/visibility.rs)) so streetlamps and building lights illuminate roads, vehicles, and neighboring geometry globally (bounded by subtree/light radius) while keeping the separate `sky_root` sky-dome pass / `IS_SKY` lights isolated from world geometry.
  - **`OffscreenLamps` Index**: track light-emitting `.b3d` nodes across loaded clusters and submit lights whose radius intersects the view frustum even when their parent lamppost/building is culled behind or beside the camera.
- **Atmosphere, Vehicle Lights, Foliage, Cabin & Debug Views**
  - **Hemisphere Ambient & Storm Lightning**: replace flat grey ambient with sky-over-ground hemisphere fill so shadowed areas keep depth; inject brief directional lightning pulses during thunderbolts.
  - **Reworked Vehicle Lights (`BeamShape`)**: replace D3D7's floating overhead spotlight hack with dual beams originating from actual headlight sockets (grazing-angle softened `N·L` + far-throw profile), plus real road-illuminating **brake lights**, **reverse lights**, and **police siren beacons**.
  - **Foliage, Transparents & Cabin Space**: procedural spherical-crown normals blended toward `+Z` with soft wrap diffuse lighting for trees; unified per-pixel HDR lighting across transparents (keeping Z-writing `$$People` and `SolidHighAlpha` in the main MSAA pass), water, and rear-view mirrors (`SceneView` profiles). For the 3D cabin (`Pass 5.5`, currently rendered in truck-local `cab_cam` space), either transform cabin lighting into camera-relative world space or shade cab-local geometry via `truck_inv_rot`-transformed directional light + hemisphere ambient + nearest local lights.
  - Add **Light-Cluster Heatmap & Linear Depth** debug views to `F11`.

---

### Phase 4 — Dynamic Shadows *(Done)*

*Add full sun/moon and vehicle/spotlight shadows with clean, shimmer-free edges and zero simulation side effects. Delivered in two sequential shippable OpenSpec milestones (4.1 CSM & Shadow Infrastructure, then 4.2 Headlight & Spotlight Shadow Atlas), followed by TBDR/Apple Silicon GPU pipeline specialization.*

- **Vulkan 1.1 Binding & Bias Constraints**
  - Because fragment `@group(0)` already consumes both allowed storage buffers (`lights` + `cluster_data`), all CSM cascade matrices, split depths, and shadow-atlas slot metadata MUST be passed via dedicated uniform buffers (`@binding(3)` `ShadowUniforms` for CSM; `@binding(7)` `SpotShadowUniforms` `<= 2 KiB` for atlas matrices & UV rects, well within the mobile `16 KiB` UBO floor) plus `t_csm_shadow: texture_depth_2d_array` (`@binding(4)`), shared `s_shadow_cmp: sampler_comparison` (`@binding(5)`), and `t_spot_shadow_atlas: texture_depth_2d` (`@binding(6)`), storing per-light `shadow_slot` + `shadow_strength` inside aligned `GpuLight` fields — **never** a third fragment SSBO.
  - Apply texel-scaled **normal-offset bias** + slope depth bias carefully on `IS_FOLIAGE` and `TWO_SIDED` geometry (single-plane forest walls, fences, and foliage) using reduced/clamped normal offset so shadows stay anchored without peter-panning.

- **Milestone 4.1 — Shadow Infrastructure & Sun/Moon Cascaded Shadow Maps (CSM)** *(Done)*
  - **Side-Effect-Free Shadow Traversal via `PreparedRenderFrame`**:
    - Split `TerrainRenderer` into once-per-frame `update_main_camera_foliage()` (which feeds `last_solid_trees` to physics) and read-only `render_terrain_and_foliage(view)` so shadow views **never** mutate physics colliders or Oracle determinism.
    - Render shadow views strictly via read-only traversal over `(&SceneGraph, &PreparedRenderFrame)`: **portal-free room traversal** (reusing cached conservative `room_caster_spheres` in `O(1)` so one-way portals never drop shadow casters and distant rooms are rejected cheaply), **main-camera LOD matching** (evaluate LOD distances from the main camera so silhouettes match on-screen geometry), and **two-sided depth rendering** for single-plane forest walls, fences, and foliage (using fragment `discard` on cutouts at `sample_count = 1`, handling `$$People` cutouts cleanly, and suppressing phantom shadows from portal-culled trees inside the main frustum).
  - **Sun & Moon CSM**:
    - Single active directional shadow caster handing off smoothly between antipodal sun and moon via horizon fade.
    - **Texel-snapped cascade bounds** (player-centered or frustum-sliced) to prevent edge swimming during motion.
    - **Staggered far-cascade updates** (storing and uploading each cascade's **cached view-proj matrix from the frame it was last rendered**, preventing 15–30 Hz distant shadow jitter) plus **depth clamping** (using optional `wgpu::Features::DEPTH_CLIP_CONTROL` when supported, with a vertex-shader depth-clamp fallback on Android GPUs without it) so tall buildings/bridges behind the near plane cast full-length shadows.
  - **Filtering, `blobShadows=auto`, Settings & Debug View**:
    - Configurable PCF / pixel-noise-rotated Poisson disk filtering with texel-scaled normal-offset + slope depth bias.
    - **`blobShadows=auto`**: smoothly fade out retail tree ground blobs (fixing the inverted `shadtree0`/`shadtree1` tree-type mapping in `retail_tree_shadow_spec` at the same time) and soften vehicle ground decals into subtle contact darkening whenever directional CSM shadows are active.
    - Add shadow quality controls (`openkor.ini` `[GRAPHICS]` + unified Graphics UI) and **CSM Cascade Overlay** debug view to `F11`.

- **Milestone 4.2 — Headlight & Spotlight Shadow Atlas + Transparent Reception** *(Done)*
  - **Headlight & Spotlight Shadow Atlas**:
    - Shared `Depth32Float` `texture_depth_2d` shadow atlas (`@binding(6)` + `@binding(7)` `SpotShadowUniforms` + aligned `GpuLight` slot/strength fields, reusing `@binding(5)` `s_shadow_cmp` and cached `room_caster_spheres` for fast perspective frustum culling) with **1 merged virtual shadow projector per vehicle headlight pair** (avoiding doubled shadow passes and split near-field edges from closely spaced left/right lamps while still respecting broken-lamp origin shifts), scaling slot budgets by `ShadowQuality`: `Off` → 0, `Low` → 1 (player headlights, `512²`), `Medium` → up to 4 (`1024²`), `High` → up to 8 (`2048×1024`), `Ultra` → up to 16 (`2048²`), plus alternating-frame staggering for distant non-player headlights (`> 45 m`).
    - Priority selection with **hysteresis and smooth shadow-strength fade** to prevent popping; **static spotlight caching** that only re-renders when a dynamic mover enters the light cone (or on world load/reset).
  - **Transparent Reception, TBDR Pipeline Specialization & Debug View**:
    - **Shadow reception on water & glass**: because retail water (`mat_water`, `mat_river_*`, `MarineRenderer`, `IS_WATER`) is largely unlit or driven by static sky reflections, attenuate `IS_WATER` sky reflection / surface brightness directly via CSM shadow coverage under bridges and trees, and shadow lit translucent glass surfaces using the same CSM + spot-atlas maps.
    - **WGSL Pipeline Specialization & Single-Pass TBDR**: compile-time `override` specialization (`ALPHA_TO_COVERAGE`, `MAY_DISCARD`, `SHADING_MODE`, `SHADOW_MODE`, `HAS_STAGE1`, `DEBUG_VIEW_ON`) preserves hardware HSR/Early-Z on opaque and unlit draws and eliminates unused lighting/shadow register pressure; steady-state 30 Hz `GlassRefract` runs post-scene over the clean windshield region (avoiding mid-frame MSAA splits); `SurfaceFlags::SRGB_ALPHA_BLEND` preserves retail soft-edge opacity for legacy sRGB-authored FX sprites (`mvapor`/`msmoke`/`dust`/`mat_l_noise*`) in linear HDR; heavy nighttime storm overcast (`stillness >= 0.68`) skips CSM cleanly.
    - Add **Shadow Atlas Preview** debug view to `F11`.

---

### Phase 5 — Reflections & Wet-Weather Atmosphere *(Done)*

*Introduce dynamic environment cubemap reflections, weather-driven puddles and wet roads, analytic GGX night specular highlights, and optional Desktop Prepass + SSR cleanly alongside MSAA and TBDR. Delivered in two sequential shippable OpenSpec milestones (5.1 Dynamic Cubemap, Wet Roads/Puddles & Analytic Night Specular, then 5.2 Optional Desktop Prepass, Depth Resolve & SSR).*

- **Vulkan 1.1 Binding & Shader Specialization Constraints**
  - Bind the dynamic environment cubemap in `@group(0)` at `@binding(8)` (`t_env_cubemap: texture_cube<f32>`) and `@binding(9)` (`s_env_linear: sampler`) alongside existing `FrameUniforms` (`frame_meta.y` already carries live `wetness`, extended cleanly with reflection/puddle params as needed — zero new SSBOs, staying strictly within `<= 2` SSBOs per shader stage).
  - Gate reflection/puddle/specular shading in `scene_3d.wgsl` via compile-time specialization (keeping `Classic` and unlit/sky/particle pipelines lean with zero reflection register overhead and full TBDR HSR/Early-Z).

- **Milestone 5.1 — Dynamic Env Cubemap, Wet Roads / Procedural Puddles & Analytic Night Specular** *(Done)*
  - **Single Lightweight Dynamic Environment Cubemap Probe (`EnvProbe`)**:
    - One compact `Rgba16Float` cubemap (`64²` on `Low`/`Medium`, `128²` on `High`/`Ultra`) centered on the player vehicle (excluding the player tractor itself while keeping a hitched trailer, and skipping small nearby clutter `< 15 m` so a single probe avoids duplicate-object ghosts without needing a second far-layer cubemap or depth-raymarch parallax).
    - Renders sky + terrain + large rooms via read-only `PreparedRenderFrame` traversal; updated amortized (**1 face/frame**) during normal driving and **synchronously (all 6 faces)** on teleports, world loads, camera cuts, or lighting/reflection toggles so roads and water never flash blank.
    - Pre-filters or generates mipmaps (hardware/compute downsample chain) so rough satin/matte surfaces sample blurry soft sky bounce while puddles, wet asphalt, water, and glass sample sharp reflections.
  - **Procedural Weather-Driven Puddles & Wet Roads**:
    - Presentation-only continuous wetness + drying inertia driven by live weather rain/stillness (zero `.pl1` save or Oracle perturbation).
    - World-space procedural puddle mask on `SurfaceClass::Road` / `SurfaceFlags::WET_SURFACE` surfaces (gated by upward normal `N.z > 0.75`): darkens soaked asphalt albedo, adds animated raindrop ripple normal perturbation via `common_cotangent.wgsl` during active rain, and transitions smoothly from low-roughness mirror puddle centers to rougher damp/wet asphalt.
  - **Analytic GGX Night Specular & Reflections Integration (Single Unbroken MSAA Pass)**:
    - Evaluate energy-conserving GGX specular highlights directly inside `ClusteredForward` (`eval_single_light`) for streetlamps, traffic lights, headlights, taillights, and police sirens — creating crisp bright specular spots in puddles and stretched vertical light reflections across wet highways at full MSAA speed with **zero prepass and zero MSAA split** (works identically on Apple Silicon, Desktop DX12/Vulkan, and Android Mobile Vulkan).
    - Apply dynamic cubemap reflections cleanly to **wet roads/puddles, rivers/lakes/sea (`IS_WATER`), vehicle/building glass (`Glass`), and subtle satin sky bounce on vehicles** while keeping truck cabs authentically matte/satin by default (`roughness ~0.45–0.65`, zero mirror clearcoat unless explicitly enabled via `materials.ini`).
  - **Settings & Debug Views**:
    - Add `reflections` quality control (`Off` / `Low` / `Medium` / `High` / `Ultra`) to `openkor.ini` `[GRAPHICS]` and the unified Graphics Settings UI (with `Classic` setting `reflections = Off`).
    - Add **`PuddleMask`** and **`Roughness`** debug views to `F11`.

- **Milestone 5.2 — Optional Desktop Prepass, Depth Resolve & Screen-Space Reflections (SSR)** *(Done)*
  - **Optional Depth + Compact Normal/Roughness Prepass & Single Depth Resolve**:
    - Enabled only on Desktop presets where SSR (`High`/`Ultra`) or Phase 6 GTAO needs resolved normals; skipped completely on Mobile Vulkan / `Off` / `Low` / `Medium` / `Classic` presets (keeping Pass 5 + Pass 7 in one unbroken MSAA pass with full `StoreOp::Discard`).
    - Pack the Prepass color target as **`(oct_normal.xy, roughness, coverage_alpha)`** so `.a` carries cutout alpha for identical `alpha_to_coverage` MSAA masks between Pass 3 and Pass 5 (never placing roughness in `.a`).
    - Run the render-pass **Depth Resolve** (`texture_depth_multisampled_2d` → `1× Depth32Float` via `@builtin(frag_depth)`, min/nearest under Reversed-Z) **once per frame**: after Pass 3 when Prepass covers all Pass-5 depth writers (allowing Pass 5 to `StoreOp::Discard` MSAA depth), or after Pass 5 when Prepass/GTAO is off.
  - **Screen-Space Reflections (SSR) — Explicit MSAA, Pass 7 & Pass 8 Contract**:
    - When SSR is active (`High` = Half-Res, `Ultra` = Full-Res): Pass 5 (Opaque + Cutout + Z-writing `SolidHighAlpha` and `$$People`, with MSAA) **skips cubemap specular IBL on SSR-eligible wet-road/puddle surfaces** and resolves into `scene_hdr_resolved` (`StoreOp::Discard` on MSAA color); Pass 6 traces SSR over `scene_hdr_resolved` (using resolved depth/normals and optional `prev_view_proj` + `frame_index` temporal denoising on rough wet asphalt) into a dedicated `ssr_tex` (`F * mix(env_cubemap, ssr, confidence)`) and **additively** composites `ssr_tex` onto `scene_hdr_resolved` (zero cubemap double-counting or read-write hazards); Pass 7 renders soft transparents/water single-sampled over `scene_hdr_resolved` against resolved depth; Pass 8 renders mirrors into a small dedicated MSAA target → resolve → blit into `mirror_rect` (or `1×` scissored) and renders the 3D cabin either `1×` over `scene_hdr_resolved` (`LoadOp::Load`) or via a transparent-cleared `cab_msaa` → `cab_1x` premultiplied-alpha composite (never hardware-resolving directly into `scene_hdr_resolved`).
  - **Debug Views**:
    - Add **`Normals`** and **`SSRConfidence`** debug views to `F11`.

---

### Phase 6 — Post-Processing, High-Refresh Polish & UI Visuals *(Done)*

*Cohesive finishing touches, full 120–240+ Hz visual smoothness, and quality-of-life visual upgrades. Delivered in two sequential shippable OpenSpec milestones (6.1 HDR Bloom, Desktop GTAO & 3D-Only FXAA, then 6.2 Atmospheric Fog/Beams, High-Refresh Interpolation, Map AA, Zoom & FX Polish).*

- **Milestone 6.1 — HDR Bloom, Desktop GTAO & 3D-Only FXAA** *(Done)*
  - **HDR Bloom**: energy-conserving multi-mip downsample/upsample bloom (4 separate `Rgba16Float` mip textures capped at `<= 512 px` long edge to eliminate cross-mip hazard stalls on HiDPI/4K) focused on high-intensity emissives (headlights, brake lights, streetlamps, police beacons, lightning).
  - **Screen-Space Ambient Occlusion (Desktop GTAO)**: runs after the shared Phase 5 Desktop Prepass + Depth Resolve (capped at `<= 640 px` long edge with separable bilateral blur) and feeds directly into Pass 5 exterior ambient/IBL lighting (`@group(0) @binding(10)`) for grounded contact shadows under chassis, wheel arches, and bridges (auto-disabled on Mobile/Low presets; 3D cabins render with `z_enable = false` in painter's order and are shaded via hemisphere ambient rather than screen-space GTAO), plus `RenderDebugView::AmbientOcclusion` (`"AO"`).
  - **`FXAA`**: lightweight 3D-only FXAA 3.11 post-AA fallback when `msaa = 1` is selected (running strictly before 2D HUD/UI), plus `openkor.ini` `[GRAPHICS]` (`bloom`/`ao`/`fxaa`), Graphics Settings rows, CLI `--bloom`/`--ao`/`--fxaa`, PSO warmup stabilization, budgeted background texture pre-upload, idle `EnvProbe` throttling, and smoothed headlight beam cones.

- **Milestone 6.2 — Atmospheric Fog & Soft Streetlamp Cones, High-Refresh Interpolation, Map AA, Zoom & FX Polish** *(Done)*
  - **Atmospheric Height/Horizon Fog & Soft Volumetric Beams**: smoother per-pixel height/horizon fog blending across all 8 weather zones (`W1..W8`) in `scene_3d.wgsl` (classic linear/exp fog preserved under `Classic`), plus depth-softened volumetric light cones/glows for headlights and streetlamps in rain/fog when resolved depth is available (graceful distance/angle fade on `1×`/mobile paths).
  - **Full `120–240+ Hz` Interpolation Audit**: extend existing sub-tick `alpha` interpolation (already covering camera, chassis, wheels, cab rock, gauges/wipers, sirens, and scene nodes) to Phase 3–5 dynamic render entities (vehicle local lights/headlight beams, spotlight shadow projector poses, precipitation/particle emitters, and smooth `EnvProbe`/CSM alignment) so high-refresh displays run with zero 60 Hz judder while simulation remains deterministic at 60 Hz.
  - **Anti-Aliased Map & Minimap**: smooth anti-aliased road line rendering in `openkor-ui` / `UiRenderer` with configurable line thickness and icon/label scaling (`openkor.ini` `[HUD]`).
  - **Optional Unified Cabin + World Zoom (`Home`/`End`)**: optional opt-in setting extending `Home`/`End` zoom bounds cleanly across cabin and exterior views without perturbing retail `TRUCK.INI` `xpyramid` range.
  - **Tire Smoke & Windshield Raindrop Polish**: presentation-only wheel-slip tire smoke on dry asphalt skids/burnouts (opt-in visual enhancement, zero Oracle impact) and improved optical windshield raindrop refraction/highlight polish.

---

### Phase 7 — Future-Proofing: Bandwidth Optimization, GPU Instancing, PBR Modding & Platform Tuning *(Done)*

*Unlock modern performance ceilings and long-term community extensibility. Delivered in three sequential shippable OpenSpec milestones (7.1 HiDPI / 4K MSAA Bandwidth, Pass Fusion & Platform Profiling, 7.2 GPU Instancing & Batch Consolidation, and 7.3 PBR Mod Overlays, Loading PSO Pre-Warming & Expanded Golden Regression Suite).*

- **Milestone 7.1 — HiDPI / 4K MSAA Bandwidth, Pass Fusion, Hi-Z Split & Adaptive Scale Profiling *(Done)***
  - **Compact 32-bit Prepass Target (`Rgba16Float` → `Rgba8Unorm`)**: pack octahedral normals (`oct_encode * 0.5 + 0.5`), wet-road roughness, and cutout coverage into `Rgba8Unorm` across `PrepassTargets`, `prepass.wgsl`, `gtao.wgsl`, `ssr.wgsl`, and `ssr_composite.wgsl`, cutting MSAA 2×/4× Prepass VRAM and DRAM resolve/read bandwidth by 50%.
  - **SSR-Only `cab_1x` Allocation & Split Single-Mip Hi-Z Textures**: move `cab_1x` out of `PrepassTargets` into `SsrTargets` (eliminating an unused full-res `Rgba16Float` attachment during standalone Desktop GTAO) and split `depth_hiz` into two separate single-mip `R32Float` textures (`depth_hiz_0` 1/2, `depth_hiz_1` 1/4) to eliminate cross-mip same-texture barrier stalls on Metal/Vulkan.
  - **TBDR Render-Pass Fusion (`SSR Composite` + `Cab3D Composite` into `PostSsr1x`) & `StoreOp::Discard` Audit**: fuse Pass 6b SSR bilateral composite into the start of Pass 7 `PostSsr1x`, fuse Pass 8 `CabComposite` into the trailing top-mirror `PostSsr1x` pass, merge consecutive `1×` `PostSsr1x` passes cleanly, replace full `mat4x4` per-tap reconstruction in `gtao.wgsl` with scalar projection math, and expose `fused_composite_passes` + `estimated_target_vram_bytes()` telemetry.
  - **HiDPI-Aware `Auto` 3D Render Scale & Frame-Pacing Calibration**: add `"Авто"` (`render_scale_pct = 0` / `auto` in `openkor.ini`, default for `Medium`/`High`/`Ultra` while keeping `Classic` at explicit `100%` and `Low` at `75%`) resolving cleanly by native drawable long edge (`<= 1920 px` → `100%`, `1921..=2560 px` → `85%`, `> 2560 px` → `67%`) so 3K/4K Retina displays maintain smooth 60–120 FPS with 100% native-sharp 2D HUD/menus, while preserving explicit `50..=150%` and `--render-scale` overrides and `60 / 90 / 120 Hz` pacing profiles for Desktop and Android.

- **Milestone 7.2 — GPU Instancing & Batch Consolidation *(Done)***
  - Hardware GPU instancing via `@group(2)` / shadow `@group(1)` `objects: array<ObjectInstance>` (`draw_3d_static_instanced`, `draw_3d_instanced`, `draw_shadow_3d_static_instanced`) with `MaterialUniforms` staging and `@group(2)` bind-group deduplication across all 3D pass encoders, plus deterministic multi-room, EnvProbe, shadow, and multi-vehicle static instancing and dynamic `TriangleList` consolidation in `SceneSubmitter` — cutting dense-scene 3D and shadow draw calls dramatically across Desktop and Android with zero shader changes.

- **Milestone 7.3 — PBR Texture & Material Overlays for Mods, Loading PSO Pre-Warming & Expanded Golden Regression Suite *(Done)***
  - Extend `SceneAssetBank` and `openkor-vfs` (`--mod-dir`) to auto-discover optional sidecar PBR maps (`*_normal.png`, `*_roughness.png`, `*_metallic.png`, `*_emissive.png`) alongside retail `.txr`/`.res` slots and merge mod `materials.ini` overrides — letting community texture packs upgrade visuals without code changes.
  - Complete safe loading-screen shader/PSO pre-warming and expand the Phase 0 offscreen `wgpu` golden test suite (with an explicit color-space and `scene_ldr` readback parity policy for `rust-render/spec.md`) to cover daytime shadows, nighttime headlights/offscreen streetlamps, rain puddles/SSR, bridge water shadows, and cabin/mirror views.

---

## 4. Delivery Workflow

- Each phase (or cohesive sub-slice) is proposed and implemented through the **OpenSpec** workflow (`openspec/changes/`) so specifications in [`openspec/specs/rust-render/spec.md`](../openspec/specs/rust-render/spec.md) and [`openspec/specs/rust-scene/spec.md`](../openspec/specs/rust-scene/spec.md) evolve cleanly alongside the code.
- Every milestone must pass all workspace gates before merging:
  ```bash
  cargo fmt --check
  cargo clippy --workspace --all-targets -- -D warnings
  cargo test --workspace
  python3 tools/rust_audit.py
  python3 tools/rust_audit.py --self-test
  cargo build --release -p openkor-app --bin openkor --bin openkor-headless
  ```
