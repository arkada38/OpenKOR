# Spec Delta: rust-render

## MODIFIED Requirements

### Requirement: Safe Cross-Platform Backend and Surface Lifecycle
`crates/openkor-render` SHALL use `wgpu 31` (`vulkan`/`dx12`/`metal` only; no `gles` and no `block v0.1.6`), negotiate Vulkan-1.1-safe `downlevel_defaults` limits clamped to adapter capabilities, enforce `#![forbid(unsafe_code)]` and no stdout/stderr prints, support offscreen/windowed/splash surfaces without owning the window, handle all `CurrentSurfaceTexture` states, and retain resources across `resize`, `suspend_surface`, `resume_surface`, and splash lifecycle calls.

#### Scenario: Offscreen renderer initializes and resizes cleanly
- **WHEN** `RenderEngine::new_offscreen` creates an offscreen renderer at `320x240` without a display handle and calls `resize(640, 480)` followed by `resize(0, 0)`
- **THEN** initialization succeeds on hardware Vulkan/Metal/DX12 or software fallback adapters with Vulkan-1.1-safe limits (all three `max_storage_textures_*` zeroed and clamped via `or_worse_values_from`), both `init` and `resize(640, 480)` initialize `scene_hdr`, `scene_depth` (`0.0` far), and `scene_ldr` (`[0, 0, 0, 1]`) with `hdr_dirty = false` and updated blit bind groups, and `resize(0, 0)` preserves valid non-zero target dimensions without panicking

#### Scenario: Surface suspend and resume retain GPU resources
- **WHEN** a windowed renderer initializes with an optional display handle, uploads a texture, handles `CurrentSurfaceTexture` outcomes (`Success`, `Suboptimal`, `Timeout`, `Occluded`, `Outdated`, `Lost`, `Validation`), calls `suspend_surface`, renders offscreen, and later calls `resume_surface`
- **THEN** `Timeout`/`Occluded` skip the frame cleanly, `Suboptimal` presents the valid frame via `Queue::present` before reconfiguring (never calling `configure` with a live `SurfaceTexture`), `Outdated`/`Lost` reconfigure and retry once across all 7 outcomes, `Validation` returns `Err(RenderError::SurfaceAcquire(..))`, Metal surfaces prefer `Opaque` alpha (never hardcoding `PostMultiplied`), Android targets Vulkan directly without a GLES fallback, uploaded `TextureId`s and cached pipelines remain valid, and zero `unsafe` code exists inside `crates/openkor-render`

#### Scenario: Splash surface presents retail bitmap safely before main surface attaches
- **WHEN** `RenderEngine::new_for_splash` (with an optional display handle) or `show_splash_surface` binds a splash window surface, uploads an `ARGB8888`/`RGBA8` bitmap, handles redraw, attaches the main window via `resume_surface`, and drops the splash via `destroy_splash_surface`
- **THEN** the splash image renders without `unsafe` window-handle wrappers, the warm GPU device transfers directly to the main window swapchain, and `destroy_splash_surface` releases the splash swapchain cleanly before splash window teardown

### Requirement: Direct3D 7 3D and Transformed Pipeline Parity in WGSL
The renderer SHALL accept Direct3D 7 logical `[0, 1]` `XYZ` (`World * View * Proj`) and `XYZRHW` primitives across `PointList`, `LineList`, `LineStrip`, `TriangleList`, `TriangleStrip`, and triangulated `TriangleFan` topologies, executing hardware Reversed-Z (`Depth32Float`, `1.0` near, `0.0` far) strictly inside `openkor-render` with full D3D7 lighting, 2-stage combiners, alpha test, fog, blending, culling, recalibrated Reversed-Z decal bias, and wireframe fallback.

#### Scenario: 3D depth testing, decal depth bias, and cull modes match Direct3D 7
- **WHEN** two `XYZ` surfaces are drawn at different logical `[0, 1]` depths (including distant surfaces near the far plane) with `ZENABLE` and `ZFUNC = LESSEQUAL`, followed by a coplanar decal with `ZENABLE && !ZWRITEENABLE`
- **THEN** `openkor-render` reverses projection row 2 in `f64` (`w_row - z_row`), inverts `CompareFunc`, viewport depth bounds, and clear depth to hardware Reversed-Z (`Depth32Float`), applies positive recalibrated Reversed-Z decal bias so the coplanar decal renders cleanly above the road without sinking or Z-fighting, nearer surfaces occlude farther surfaces across distant ranges without Z-fighting, and `D3DCULL_CW` / `D3DCULL_CCW` / `D3DCULL_NONE` cull the expected winding

#### Scenario: Eight lights, spotlights, fog, and two-stage combiners render accurately
- **WHEN** lit `XYZ` geometry is submitted with `DIRECTIONAL`, `POINT`, and opposing `SPOT` cones, linear/exp/exp2/vertex fog, specular add, or two-stage texture combiners (including `D3DTOP_DISABLE` cascade termination on stage 0, `TEXCOORDINDEX` modes, and `mat_refl_road` planar reflection on stage 1)
- **THEN** spotlight cones remain separated without cross-bleeding, stage 0 `DISABLE` suppresses stage 1, uphill planar road reflection stays smooth without clamp spikes, and fog/alpha-test discard match D3D7 rules

#### Scenario: Unclamped partial-edge mirror viewports clip cleanly inside wgpu limits
- **WHEN** a native `PixelViewport` overhangs any edge of the render target (e.g., negative `x` or negative `y`) under `Clear` or `XYZ`/`XYZRHW` draws
- **THEN** the renderer clamps GPU viewport and scissor rects to `[0, rt_w] x [0, rt_h]` and linearly remaps clip-space X/Y (while mapping logical depth bounds `[min_depth, max_depth]` to Reversed-Z `[1.0 - max_depth, 1.0 - min_depth]`) so visible pixels render at exact coordinates without `wgpu` validation errors

### Requirement: 2D Framebuffer Letterbox Presenter and R8 Overlay Renderer
The renderer SHALL compose `8bpp` (256-entry RGBA palette), `16bpp` (`RGB565`), and `32bpp` (`XRGB8888`) framebuffers into `scene_ldr` (`Rgba8Unorm`) using centered 4:3 letterbox or custom destination rectangles with black borders, and SHALL render `R8` glyph-atlas `OverlayVertex` triangle batches onto `scene_ldr` with alpha blending, a 1x1 fallback atlas, and optional top-down scissor rectangles.

#### Scenario: 8bpp and 16bpp 2D presentation letterboxes on widescreen targets
- **WHEN** an `800x600` 8bpp paletted or 16bpp `RGB565` buffer is composed onto a `16:9` target
- **THEN** pillarbox bars remain opaque black while the centered 4:3 rectangle displays the palette-mapped or RGB565 image on `scene_ldr` before overlay compositing and swapchain present

#### Scenario: R8 glyph atlas overlay composites with scissor clipping
- **WHEN** an `R8` glyph atlas is uploaded (or the default 1x1 fallback atlas is used) and colored `OverlayVertex` triangles are drawn with and without a scissor rectangle over an existing scene
- **THEN** pending `scene_hdr` work resolves to `scene_ldr` first when dirty, pixels covered by non-zero atlas texels alpha-blend cleanly inside the scissor rectangle, and pixels outside the scissor rectangle remain unchanged

### Requirement: Configurable Multisample Anti-Aliasing (MSAA) with Single-Pass Resolve
`RenderEngine` SHALL probe `MULTISAMPLE_RESOLVE` strictly on `Rgba16Float` (never `Depth32Float`) and `MULTISAMPLE_X4`/optional `MULTISAMPLE_X2` on `Rgba16Float` and `Depth32Float` (`RENDER_ATTACHMENT | TEXTURE_BINDING`), expose `supported_msaa_mask` in `AdapterInfo`, clamp `msaa_samples` (default `1`), support runtime `set_msaa_samples`, and for `> 1` render 3D passes into `scene_hdr_msaa` resolving into `scene_hdr`.

#### Scenario: 4x MSAA renders anti-aliased edges and preserves snapshots, refraction, mirrors, UI, and resize
- **WHEN** an offscreen `RenderEngine` enables `4x` MSAA (via `RenderConfig` or `set_msaa_samples(4)`), renders a diagonal 3D triangle, a sub-rect mirror clear + draw, `capture_glass_refraction`, `resolve_hdr_to_ldr`, `snapshot_scene`, 2D UI quads, and `R8` overlay, resizes from `320x240` to `640x480`, and toggles back to `1x`
- **THEN** diagonal 3D edges produce intermediate anti-aliased RGBA8 pixels compared to `1x`, `set_msaa_samples` initializes fresh `scene_depth` to Reversed-Z far (`0.0`) without overwriting resolved `scene_hdr` or `scene_ldr`, `GrabbedScene` / `capture_glass_refraction` / `readback` read valid resolved pixels without validation errors, mirrors and overlays render cleanly, `resize` and `suspend_surface`/`resume_surface` retain textures and static slabs, and switching back to `1x` frees `scene_hdr_msaa`

#### Scenario: Unsupported MSAA sample counts clamp deterministically without failing initialization
- **WHEN** `RenderConfig { msaa_samples: 2, .. }` or `set_msaa_samples(8)` is requested on an adapter supporting only `{1, 4}` (or `{1}` when `MULTISAMPLE_RESOLVE` on `Rgba16Float` or `MULTISAMPLE_X4` on `Rgba16Float`/`Depth32Float` is absent)
- **THEN** initialization and switching succeed without error by clamping to the highest supported sample count `<= requested` (capped at `4`), and `msaa_samples()` reports the active effective count

### Requirement: TBDR Transient Attachment Discard, Depth-Clear Promotion, and Post-Discard Reseeding
`RenderEngine` SHALL plan per-pass `StoreOp::Discard` for `scene_hdr_msaa` (preserving `resolve_target` writes to `scene_hdr`) and `scene_depth` on `resolve_hdr_to_ldr()`, `present()`, and overwritten mid-flush passes, promote leading full-frame depth-only clears on any scene pass to hardware `LoadOp::Clear`, reseed discarded MSAA color (and clear discarded depth to Reversed-Z far `0.0`) before subsequent `LoadOp::Load` passes, and report counts via `last_flush_stats()`.

#### Scenario: Single-pass present under MSAA discards multisampled color and depth while preserving resolved output
- **WHEN** a `RenderEngine` with `4x MSAA` (or `1x`) executes `clear(COLOR_AND_DEPTH)`, draws 3D geometry, and calls `present()`, followed by `readback(ReadbackSource::Scene)`
- **THEN** `last_flush_stats()` reports `scene_passes == 1`, `depth_discards == 1`, `msaa_color_discards == 1` (for `msaa_samples > 1`, `0` for `1x`), and `msaa_seed_blits == 0`, an empty subsequent `flush()` from `readback` leaves `last_flush_stats()` intact, and `readback` returns the exact resolved RGBA8 image from `scene_ldr`

#### Scenario: Split passes and ClearFull(COLOR) + depth-only clear promote depth clears and discard depth
- **WHEN** a `RenderEngine` queues `clear(COLOR_AND_DEPTH)`, world geometry, `capture_glass_refraction(target)`, a full-frame `clear(DEPTH, 1.0, None)`, cab geometry, and calls `present()` — or queues `clear(COLOR)` immediately followed by full-frame `clear(DEPTH, 1.0, None)`
- **THEN** leading full-frame depth-only `ClearSubRect` ops on any scene pass are promoted to hardware `LoadOp::Clear(0.0)` (Reversed-Z far), `CaptureGlassRefraction` split frames report `scene_passes == 2`, `promoted_depth_clears == 1`, `depth_discards == 2`, and `msaa_color_discards == 1` (for `msaa_samples > 1`), `target` receives the refracted world capture without format validation errors, and cab geometry renders cleanly over the world with freshly cleared depth

#### Scenario: Partial LoadOp::Load draw after present reseeds discarded MSAA color and initializes discarded depth without clobbering blit uniforms
- **WHEN** a `RenderEngine` with `4x MSAA` (or `1x`) renders a frame and calls `present()`, then submits a partial `draw_3d` with `z_enable = true` (`LessEqual` at logical `z = 0.5`) without clearing first, followed in the same flush by `capture_glass_refraction` or `present_2d` (which reads `staging.blit_uniforms`)
- **THEN** under `4x MSAA`, `RenderEngine` seeds `scene_hdr_msaa` from resolved `scene_hdr` via `blit_hdr_msaa_pipeline` and its persistent identity blit bind group (`msaa_seed_blits == 1`, `0` at `1x`) without corrupting `staging.blit_uniforms`, upgrades discarded `depth_load` to `LoadOp::Clear(0.0)` (Reversed-Z far), preserves previously rendered pixels outside the new quad, passes the logical `z = 0.5` depth test, and renders the following blit op cleanly (with `present_2d` executing on `LdrPass` rather than adding a second `ScenePass`)

## ADDED Requirements

### Requirement: Per-Texture Format Tracking and Explicit HDR-to-LDR Boundary
`RenderEngine` SHALL track per-texture `wgpu::TextureFormat` on uploaded textures, render 3D and in-world 2D draws into `scene_hdr` (`Rgba16Float`), and expose idempotent `resolve_hdr_to_ldr()` to copy `[0, 1]` clamped RGBA into `scene_ldr` (`Rgba8Unorm`, `1x`, starting new `LdrPass`es on `ClearLdr`/`Present2D`/`ResolveHdrToLdr`) before UI/HUD, snapshots, readbacks, and present, auto-resolving without discarding depth on mid-frame readbacks when `hdr_dirty` is set.

#### Scenario: In-world 2D bezels stay behind 3D cab on scene_hdr while post-resolve UI renders on scene_ldr
- **WHEN** a frame executes `clear(COLOR_AND_DEPTH)`, draws world geometry, draws an in-world 2D bezel via `draw_2d_quads_scissored`, draws an overlapping 3D cab triangle on top, calls `resolve_hdr_to_ldr()`, captures `snapshot_scene()`, and submits a 2D UI quad
- **THEN** the in-world 2D bezel renders on `scene_hdr` behind the 3D cab triangle, `resolve_hdr_to_ldr()` resolves `scene_hdr` to `scene_ldr` via clamped `[0, 1]` identity without gamma distortion while discarding transient HDR MSAA/depth, `snapshot_scene()` copies `scene_ldr` cleanly into `GrabbedScene`, and the post-resolve UI quad renders on single-sample `scene_ldr` above the cab

#### Scenario: Mid-frame scene readback and downsampled readback preserve depth for subsequent 3D draws
- **WHEN** a test draws a depth-writing 3D surface, calls `readback(ReadbackSource::Scene)` or `readback_downsampled(ReadbackSource::Scene, ...)` without calling `resolve_hdr_to_ldr()` or `present()`, and then draws a coplanar decal with `z_enable = true && !z_write_enable`
- **THEN** the readback auto-resolves `scene_hdr` to `scene_ldr` with `discard_hdr = false` (retaining `scene_depth` and `scene_hdr_msaa`), returns valid resolved pixels from `scene_ldr`, and the subsequent coplanar decal tests against the preserved depth buffer accurately

#### Scenario: Glass refraction capture stays format-safe when scene_hdr is Rgba16Float
- **WHEN** `capture_glass_refraction(target)` is invoked mid-frame after 3D rendering into `scene_hdr` (under both `1x` and `4x MSAA`) targeting a `Rgba8Unorm` retail `glass_env` texture
- **THEN** `RenderEngine` resolves `scene_hdr_msaa` into `scene_hdr`, blits `scene_hdr` through its `Rgba8Unorm` `glass_env_target` matching `target`'s tracked `TextureFormat`, copies cleanly into `target` without `wgpu` format mismatch errors, and preserves exact D3D7 glass tinting

### Requirement: Phase 0 Offscreen Reversed-Z and HDR-to-LDR Golden Verification
`crates/openkor-render` SHALL include deterministic offscreen `wgpu` regression tests verifying distant Reversed-Z depth separation (`Depth32Float`), recalibrated coplanar decal bias, `scene_hdr` to `scene_ldr` identity color parity across `1x` and `4x` MSAA, and byte-identical repeated readbacks.

#### Scenario: Distant coplanar decal and HDR-to-LDR readback stay deterministic across repeated runs
- **WHEN** an offscreen `RenderEngine` renders two distant surfaces near the far plane (`z = 990 m` vs `z = 992 m` with `near = 1.0`, `far = 2200.0`), a coplanar decal, an in-world 2D overlay, and a post-resolve UI quad across two independent runs
- **THEN** the nearer distant surface cleanly occludes the farther surface without Z-fighting, the coplanar decal remains visible above its host surface without sinking, `[0, 1]` RGB readbacks match expected D3D7 colors within `<= 1` LSB, and repeated runs produce byte-identical `RGBA8` readbacks
