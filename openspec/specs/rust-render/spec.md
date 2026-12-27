# rust-render Specification

## Purpose

Provides the pure-Rust `wgpu` + WGSL renderer (`crates/openkor-render`) with full Direct3D 7 fixed-function parity, pixel/mipmap conversion, offscreen scene rendering, snapshot and readback, 2D letterbox presentation, `dev_menu` R8 overlay rendering, and cross-platform surface lifecycle management across Windows, Linux, macOS, and Android.

## Requirements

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

### Requirement: Pixel Format Conversion, Edge Dilation, and Mipmap Generation
The renderer SHALL convert `RGB565`, `RGB555`, `ARGB4444`, `ARGB1555`, `V8U8`, `INDEX8`, `XRGB8888`, `ARGB8888`, and `RGBA8` buffers (respecting explicit row `src_pitch`) to `RGBA8`, apply per-format color-key alpha zeroing and 2-pass opaque-RGB edge dilation, and generate or clamp mipmap chains.

#### Scenario: Color-keyed and alpha cutout textures dilate opaque RGB into transparent borders
- **WHEN** an `ARGB4444` or color-keyed `RGB565` texture with opaque white texels adjacent to transparent black texels is converted and uploaded with linear filtering
- **THEN** transparent edge texels retain `alpha == 0` while adopting adjacent opaque RGB colors so linear sampling across cutout boundaries produces no dark halo

#### Scenario: Opaque XRGB8888, padded row pitch, V8U8, and mipmap chains convert accurately
- **WHEN** an opaque `XRGB8888` buffer (zeroed high byte), an odd-width 4-byte-padded `RGB565` surface, a `V8U8` bump map, or a texture with explicit or auto-generated mip levels is uploaded
- **THEN** `XRGB8888` forces `alpha == 0xFF`, row stride honors `src_pitch`, `V8U8` maps signed `(du, dv)` into `[du+128, dv+128, 0x80, 0xFF]`, and mip chains are clamped to valid dimensions down to `1x1` while single-level alpha/color-keyed textures keep 1 level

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

### Requirement: Batched 2D Blits, Scissored Clears, Scene Snapshot, and Readback
The renderer SHALL support sharp-bilinear 2D blits with per-quad UV clamping, independent color/depth full and sub-rect clears, native-resolution GPU scene snapshots (`GrabbedScene`), and full or hardware-downsampled readback from `Scene` or `GrabbedScene` with `src_rect` crop and `dst_pitch` packing to `RGB565`, `XRGB8888`, or `RGBA8`.

#### Scenario: Sub-rect color-only and depth-only clears preserve untouched channels
- **WHEN** a sub-rect depth-only `Clear` runs over colored pixels or a sub-rect color-only `Clear` runs over existing depth values
- **THEN** pixels outside the clear rectangle remain untouched, depth-only clear preserves existing RGB pixels, and color-only clear preserves existing depth values

#### Scenario: Sharp-bilinear 2D blit clamps sub-rect UVs without neighbor bleed
- **WHEN** a color-keyed sharp-bilinear 2D sub-rect blit draws an atlas tile at magnified scale adjacent to a differently colored neighbor tile
- **THEN** texel seams remain crisp without bilinear smear and neighbor atlas texels do not bleed across the clamped UV bounds

#### Scenario: Native scene snapshot and cropped downsampled RGB565 readback capture output
- **WHEN** a `640x480` scene renders colored geometry, captures `GrabbedScene`, overwrites `Scene`, and reads back both `Scene` and `GrabbedScene` (full and downsampled `320x240` `RGB565` with optional `src_rect`)
- **THEN** readback buffers match the respective rendered colors in top-down row order respecting `dst_pitch`, and re-blitting `GrabbedScene` reproduces the captured native frame

### Requirement: 2D Framebuffer Letterbox Presenter and R8 Overlay Renderer
The renderer SHALL compose `8bpp` (256-entry RGBA palette), `16bpp` (`RGB565`), and `32bpp` (`XRGB8888`) framebuffers into `scene_ldr` (`Rgba8Unorm`) using centered 4:3 letterbox or custom destination rectangles with black borders, and SHALL render `R8` glyph-atlas `OverlayVertex` triangle batches onto `scene_ldr` with alpha blending, a 1x1 fallback atlas, and optional top-down scissor rectangles.

#### Scenario: 8bpp and 16bpp 2D presentation letterboxes on widescreen targets
- **WHEN** an `800x600` 8bpp paletted or 16bpp `RGB565` buffer is composed onto a `16:9` target
- **THEN** pillarbox bars remain opaque black while the centered 4:3 rectangle displays the palette-mapped or RGB565 image on `scene_ldr` before overlay compositing and swapchain present

#### Scenario: R8 glyph atlas overlay composites with scissor clipping
- **WHEN** an `R8` glyph atlas is uploaded (or the default 1x1 fallback atlas is used) and colored `OverlayVertex` triangles are drawn with and without a scissor rectangle over an existing scene
- **THEN** pending `scene_hdr` work resolves to `scene_ldr` first when dirty, pixels covered by non-zero atlas texels alpha-blend cleanly inside the scissor rectangle, and pixels outside the scissor rectangle remain unchanged

### Requirement: Retail Visual Format Upload and Cluster Asset Bank
The renderer SHALL expose pre-decoded RGBA8 mip upload preserving `has_color_key` cutout alpha-test and mipmap suppression, upload decoded `.txr`/`.tga`, `.msk`, `BACKFILES`, `.plm`, `.fon`, and `.sft` assets, cache cluster textures keyed by `(cluster, tex_idx, color_key)` with `notile`-derived `TextureSlotMeta`, shared `COMMON.RES` base palette inheritance, and `BACKFILES` corner texels in deterministic order, and release textures cleanly on unload.

#### Scenario: Color-key variants and shared base palette resolve accurately without collision
- **WHEN** a map cluster with `PALETTEFILES 0` inherits the shared `COMMON.RES` palette and two materials bind the same `.txr` slot with `None` vs `Some(key)` color keys
- **THEN** the asset bank uploads distinct `TextureId` handles for each `(cluster, tex_idx, color_key)` preserving `has_color_key` cutout alpha-test and mip suppression, resolves `notile` `TextureSlotMeta::force_clamp`, and destroys all owned textures on `unload_cluster`

#### Scenario: Mask, backdrop, and bitmap font uploads preserve transparency and corner colors
- **WHEN** a retail `MskImage` (`MASK`/`MS16`), `BACKFILES` `TxrImage`, `FonFont`, and `SftFont` are uploaded through the format upload helpers
- **THEN** `.msk` skipped spans map to `alpha == 0` with RGB edge dilation, opaque spans use the cluster/shared palette for 8-bit masks, `BACKFILES` caches `(0, 0)` and `(0, h-1)` corner RGBs, and `.fon`/`.sft` atlases upload valid non-zero `TextureId` handles

### Requirement: Direct Pure-Rust Scene Batch, Sprite, Sky, Backdrop, and Mirror Submission
The renderer SHALL submit `CompiledSceneFrame` batches, unscaled `Sprite2DDrawCmd` billboards, `BackdropStrip` horizon slices/bands (`BACKFILES` `.txr` and inclusive/exclusive RGB565 or sampled bands), `SkyPlacement` sky-dome passes, and rear-view mirror sub-viewport passes directly from `openkor-scene` into `RenderEngine` with exact D3D7 blend, lighting, `tex_factor`, planar reflection, `PointList`, fog, cull, and portal-viewport parity.

#### Scenario: Compiled 3D scene batches preserve lighting, alpha blending, tex_factor, fog, and portal viewports
- **WHEN** a `CompiledSceneFrame` containing lit solid geometry, `SrcAlpha`/`InvSrcAlpha` translucent geometry, `BlendFactorAlpha`/`planar_refl_active` materials, `"nof"` unfogged geometry, `PointList` particles, and portal-narrowed views is submitted to an offscreen `RenderEngine`
- **THEN** lit draws enable shader normals with material color sources, `tex_factor` and stage-1 planar reflection forward intact, `PointList` submits without empty index slices, portal views stay inside their conservative `to_device_viewport` rectangles, and repeated renders produce byte-identical RGBA8 readbacks

#### Scenario: Rear-view mirror pass clears local color/depth and flips winding without full-window aspect squash
- **WHEN** a main 3D scene is rendered followed by a rear-view mirror sub-viewport pass with negative-X mirror projection (`mirror_parity == true`) and `native_aspect = None`
- **THEN** only the mirror rectangle's color and depth buffers are cleared, mirrored geometry renders horizontally reversed with flipped face culling strictly inside the mirror rectangle, and pixels outside the mirror rectangle remain untouched

### Requirement: Pure-Rust Terrain, Marine, Weather, and Vehicle Visual Emitters
The renderer SHALL provide reusable pure-Rust visual emitters for the 3×3 tile terrain heightfield (`459.4` `ter000`/`ter100` UV-channel split, front CCW winding, and foliage decals), animated marine sea grid and opaque `"zero"` foam `PointList`, weather sky/fog/shared palette-8/lightning presets, and `*BoothSpace`-discovered `TRUCKS.B3D` vehicles with animated wheels, cab rock, spotlights, and glare cones, verified by offscreen `wgpu` golden tests.

#### Scenario: Terrain and marine emitters render heightfield splits, foliage, waves, and foam offscreen
- **WHEN** `TerrainRenderer` renders the `3x3` heightfield around `ENV/aa` (including cells below and above `459.4` and foliage plants) and `MarineRenderer` renders animated sea waves and foam particles inside `X[-2650..1850], Y[2500..4500]` with face culling enabled
- **THEN** triangles below `459.4` bind `ter000` (`uv1`), triangles at/above `459.4` bind `ter100` (`uv0`), foliage draws with unlit colorkey transparency, and sea waves plus opaque `"zero"` foam particles render deterministically onto the offscreen target

#### Scenario: Weather and vehicle emitters update scene lighting, switches, and retail offscreen frames
- **WHEN** `WeatherVisuals` applies day, night, and storm/lightning presets and `VehicleVisuals` places a `TRUCKS.B3D` chassis with rotated wheels, headlights, and glare emitters on retail maps (`ENV/ap`, `ENV/aa`, `ENV/ak`, `ENV/bf`)
- **THEN** shared palette entry 8, `sun_gr`/`moon_gr`/`sky_sw`/`rain_key`/`rain_node`/`ILLUM_LEVEL_00..15` switches, lightning `"flash"` quads, and vehicle spotlights/meshes render multi-color offscreen `wgpu` frames that match byte-for-byte across repeated runs

### Requirement: Live Simulated Weather Application and Multi-Vehicle World Instance Rendering
`WeatherVisuals` SHALL apply live simulated weather parameters (`WeatherLiveParams`) to `SceneGraph` weather nodes and `SceneAssetBank` palette entry `8`, and `VehicleVisuals` SHALL render live world vehicles at visual world `Mat3x4` poses with direct body-local wheel overwrites, cab rock, light/siren switches, spotlights/glares, and ground shadows while restoring all modified template nodes afterward.

#### Scenario: Live weather parameters drive scene switches, palette entry 8, and directional light
- **WHEN** `WeatherVisuals::apply_live` receives live simulated parameters (daytime clear, rainy dusk, or storm lightning flash)
- **THEN** shared palette entry `8` updates to the clamped fog RGB (or flash white during lightning), `rain_key`/`rain_node`/`sun_gr`/`moon_gr`/`sky_sw`/`ILLUM_LEVEL_00..15` switches update consistently, and the returned `WeatherFrameOutput` carries finite sky clear color, fog scope, and directional light

#### Scenario: Multi-vehicle world rendering overwrites wheel poses cleanly and restores shared templates
- **WHEN** `VehicleVisuals::render_world_vehicle` renders two live vehicles sharing the same `TRUCKS.B3D` template at distinct visual `Mat3x4` poses with body-local `wheel_mats`, cab rock, and headlight/brake states (plus a fallback raw-node trailer or helicopter without `*BoothSpace`)
- **THEN** each vehicle renders at its exact visual world matrix with wheels overwritten directly (without double-translating by rest frames), cab rock composed over cab rest, headlight spotlights/glares and ground shadow emitted in world space, and all shared template sub-node transforms and light switches restored immediately after each draw


### Requirement: Pure-Rust 2D UI Asset Bank and `UiDrawList` Renderer
`crates/openkor-render` SHALL provide a `UiRenderer` that loads retail `.sft`/`.fon` bitmap fonts and `.msk` sprites via `Vfs` (with a built-in 8×16 ASCII/Cyrillic fallback atlas when retail files are absent) and submits `UiDrawList` solid rects, lines, sprites, text, and scissor clips via `RenderEngine::draw_2d_quads_scissored` with alpha blending (`color_key = true`) for text, sprites, and translucent panels.

#### Scenario: Offscreen `wgpu` rendering of 4:3 menu, Hor+ HUD, and `dev_menu`
- **WHEN** `UiRenderer` submits a `UiDrawList` containing solid panels, 2D map lines, bitmap text, and sprites to an offscreen `RenderEngine`
- **THEN** non-zero pixels are rendered in the expected 4:3 letterbox or full-viewport HUD regions without requiring new WGSL shaders or panicking on missing optional assets.

### Requirement: Retail UI Asset Bank (`.txr`/`.msk`/9 Fonts) and Exact `.fon` Rendering
`crates/openkor-render::UiRenderer` SHALL manage a deterministic `BTreeMap`-backed retail 2D asset bank lazily loading `COMMON/esc16.RES`, `COMMON/ind16.RES`, and `LOAD.RES` plus all 9 retail `.fon`/`.sft` fonts, rendering `UiDrawCmd::Image` with `src_rect` UV cropping and `Text`/`TextBytes` with exact retail `Font_DrawText` `Bottom` baseline, `pre_offsets`, `(adv - 1).max(1)` glyph width, `\n` newlines, and native `.fon` color preservation.

#### Scenario: Retail `esc16.RES` sprites, `src_rect` crop, and `.fon` color glyphs render offscreen
- **WHEN** `UiRenderer` loads retail packs via `Vfs` and submits a `UiDrawList` containing `m16\tablo.txr` with `src_rect`, `m_16\I_tr_my00_0.msk`, and `icon.fon`/`matrix.fon`/`matrix1.fon` text
- **THEN** `UiRenderer` uploads textures deterministically with exact pixel dimensions, applies UV cropping for `src_rect`, preserves `.fon` native atlas colors and `pre_offsets`/`Bottom` alignment, and releases all GPU textures cleanly in `clear_gpu_assets`.

### Requirement: Palette-Indexed Thumbnail Upload, Grabbed Backdrop Blit, and Palette Quantization
`crates/openkor-render::UiRenderer` SHALL render `UiDrawCmd::IndexedImage` by decoding 8-bit pixels through the referenced pack's `.plm` palette into a single reusable GPU texture slot (zero per-frame texture leaks), render `UiDrawCmd::GrabbedBackdrop` via `Quad2DSource::GrabbedScene`, and expose `quantize_rgba_to_load_palette` to quantize `RGBA8` thumbnails to `LOAD.RES` palette indices for `.pl1` saves.

#### Scenario: Indexed `72×54` thumbnail and grabbed backdrop render offscreen without leaking textures
- **WHEN** `UiRenderer` submits a `UiDrawList` containing `UiDrawCmd::GrabbedBackdrop` and repeated `UiDrawCmd::IndexedImage` updates across frames to an offscreen `RenderEngine`
- **THEN** the captured 3D scene blits behind UI panels, the `72×54` indexed thumbnail renders using the `LOAD.RES` palette inside a reused texture handle, and `clear_gpu_assets` destroys the reusable handle cleanly.

#### Scenario: RGBA thumbnail quantizes accurately against `LOAD.RES` palette
- **WHEN** `UiRenderer::quantize_rgba_to_load_palette` quantizes a `72×54` `RGBA8` buffer
- **THEN** it produces `3888` nearest-color 8-bit palette indices that decode back to visually matching colors through the `LOAD.RES` palette.

### Requirement: Built-In 256-Glyph CP1251 8x16 Bitmap Font for `dev_menu` and Debug Overlays
`UiRenderer` SHALL back `UiFontId::Mono8x16` with the embedded 256-glyph CP1251 8×16 bitmap font (`dev_menu_font8x16`) with zero external runtime font files and SHALL support raw upper-half CP1251/glyph bytes (`>= 128`) for `icon.fon` digital counters.

#### Scenario: Cyrillic dev_menu text and shifted icon.fon gas counters render cleanly
- **WHEN** `UiRenderer` draws Cyrillic UTF-8 strings using `UiFontId::Mono8x16` and `+128` byte-shifted digital counters using `UiFontId::IconFon`
- **THEN** every Cyrillic character renders using its exact 8×16 glyph bitmap and `icon.fon` digital readouts sample the shifted upper-half glyph cells without garbling or missing glyphs.

### Requirement: Ground Skidmarks, Conforming Shadows, and Headlight Cone Decals
The renderer SHALL submit bounded ground decals for tire skidmarks (`trace0`/`trace1`), terrain-conforming multi-row vehicle shadows (`Decal_Build`), and ground-projected headlight light cones (`Fx_CarShadows`) with depth bias and alpha blending without mutating simulation state.

#### Scenario: Tire skidmarks and conforming shadows render on sloped terrain
- **WHEN** a vehicle locks its brakes or drives over sloped terrain and ground decal strips are submitted
- **THEN** the renderer draws `trace0`/`trace1` skidmark quads, conforming shadow strips, and active headlight cones cleanly above the road surface without Z-fighting

### Requirement: Complete Vehicle, Siren, Cargo, and World Glare Presentation
The renderer SHALL resolve and animate police siren flashers, rotating roof beacons, visible truck/trailer cargo and hitch switches, dynamic front-glow switches, and `VehGlowTable`/`EffectPool` billboard glares (brake, reverse, marker, turn-signal, siren, helicopter spotlight, and static streetlamps).

#### Scenario: Police cruiser lights and truck cargo switches animate
- **WHEN** a police cruiser has active sirens and a freight truck carries cargo
- **THEN** siren switches and rotating roof beacons animate from simulation state, the truck bed displays its cargo switch, and vehicle/world glares submit via `EffectPool`

### Requirement: Wet-Road Reflectivity, Sky Flares, Mountain Dome, and Multi-Bolt Lightning
`WeatherVisuals` SHALL modulate shared palette entry 4 (`rootPaletteGrey`) and `mat_refl_road` reflectivity from live rain stillness, position sun/moon lens-flare rings (`sun_flare_pre_apply`), select the mountain sky dome (`SkyDomeKey = 1`) in mountain zones, and render world-positioned animated lightning sheets.

#### Scenario: Storm rain increases road reflectivity and renders world lightning
- **WHEN** live weather transitions into a mountain storm with lightning active
- **THEN** `mat_refl_road` reflectivity and palette entry 4 update from stillness, `SkyDomeKey` selects the mountain dome, and world-positioned lightning sheets render

### Requirement: Complete 3D Cabin Dashboard Switches and Outside-Cab Mini-Panel
The renderer SHALL drive all retail 3D cabin indicator switches (`GearKey`, `AvtoKey`, `ParkKey`, `FuelLampKey`, `TrailerKey`, `KMeter0Key..KMeter4Key`) in Cab view and render the retail outside-cab gauge mini-panel (`PanelSpace` / `Dash_Draw`) in external chase views with unconditional scene restore.

#### Scenario: Cab switches and chase mini-panel reflect live vehicle state
- **WHEN** the player shifts gears, engages handbrake, hitches a trailer, or switches to chase view
- **THEN** all 10 cab switches update in Cab view, the chase-view mini-panel displays speed/RPM/fuel/gear gauges, and every scene-graph override restores unconditionally after rendering

### Requirement: Dynamic Object, Glow, Ground Shadow, and Foliage Rendering Parity
`openkor-render` SHALL render `$$People` vertical cylindrical billboards, `$$DynamicGlow`/`$$StaticGlow` lamp glares, `$$WeldingSparkles` bursts, parked-car ground shadows (`parked_car_shadow_quad`), and terrain foliage grids parameterized by `openkor_terrain::detail_levels`.

#### Scenario: People and lamp glow callback packets submit valid draw quads
- **WHEN** `SceneSubmitter` processes `$$People`, `$$DynamicGlow`, `$$StaticGlow`, or `$$WeldingSparkles` packets
- **THEN** it emits camera-aligned vertical billboards or additive glare/spark quads without GPU validation errors.

### Requirement: Road Headlight Beams, VehGlowTable, Ground Snow, and Sky Parallax
`openkor-render` SHALL support road-projected headlight beam decals (`Fx_Beam`, including daytime wet-road projection at `stillness > 0.2`), `VehGlowTable`-backed brake/reverse/headlight glares, stationary fading ground snow flakes (`CDrops` / `DropEmitterSnow`), and configurable `skyzb`/`skyfun` sky dome Z-parallax.

#### Scenario: Wet road and night headlight projections and snow streaks emit geometry
- **WHEN** vehicle headlights are on at night or when `stillness > 0.2`, or when snow precipitation is active in the `470..580 m` altitude band
- **THEN** `openkor-render` emits road-projected headlight beam geometry, `VehGlowTable` light glares, and stationary `0.19 m` ground snow triangles at `+0.25 m` above sampled surfaces, while applying `skyzb`/`skyfun` Z-parallax to the sky dome.

### Requirement: Back-to-Front People Cutouts, Centered UI Images, Tree Shadows, and Quality Gates
`openkor-render` SHALL sort `$$People` Pass-1 cutout billboards back-to-front with retail Z-write and alpha-test (`CompareFunc::Greater`, `alpha_ref = 15`), support center-anchored native UI images, render `shadtree0`/`shadtree1` tree shadows, and expose retail `Effects_FromSettings` (`23` quality/detail gates).

#### Scenario: Closer $$People billboard occludes farther billboard and behind-person Pass-5 geometry
- **WHEN** two overlapping `$$People` billboards are submitted with the closer person first in `frame.batches`, followed by a depth-tested quad behind the closer person
- **THEN** `SceneSubmitter` sorts them back-to-front and writes silhouette depth via `alpha_test`, so the closer person appears in front of both the farther person and the quad behind it.


### Requirement: Daylight Road Material Palette Binding in WeatherVisuals
`WeatherVisuals::apply_live` MUST bind mounted `SceneCluster::road_materials[0..6]` to shared palette slot `4` (`root_palette_grey`) during live weather application and restore their original palette indices via `WeatherGraphBackup::restore`.

#### Scenario: WeatherVisuals applies and restores road material color slot 4
- **WHEN** `WeatherVisuals::apply_live` runs on a scene with `road_materials` populated
- **THEN** those road materials reference palette index `4` while the frame is active and return to their prior palette indices upon `WeatherGraphBackup::restore`.

### Requirement: Frame-Rate-Independent Precipitation Splash Raycast Budget
`PrecipitationVisuals` SHALL accumulate a `dt`-scaled splash probe budget capped at the retail 60 Hz per-tick burst so total B3D surface raycasts per second remain bounded at retail rates regardless of whether rendering runs at 60 Hz, 144 Hz, or 600+ FPS.

#### Scenario: High-FPS small-dt frames cast the same splash raycasts per second as 60 Hz
- **WHEN** `PrecipitationVisuals` advances 1.0 second of rain using 240 frames at `dt = 1/240 s` versus 60 frames at `dt = 1/60 s`
- **THEN** the cumulative number of surface raycast probes issued over 1.0 second stays bounded to the 60 Hz retail rate rather than scaling 4x with frame rate

### Requirement: Per-Line Max-Width Clipping in Multi-Line UI Text
When `FontAtlas::push_text_quads` renders multi-line text with a `max_width` limit across `.fon`, `.sft`, and `Mono8x16` fonts, exceeding `max_width` on one line SHALL clip only the remaining characters on that line and SHALL resume rendering at the start of the next line after `\n`.

#### Scenario: Overflowing first line does not truncate subsequent lines
- **WHEN** `FontAtlas::push_text_quads` renders `"ABCDEFGH\nXY"` with a `max_width` narrower than `"ABCDEFGH"`
- **THEN** the overflowed tail of the first line is clipped and `"XY"` on the second line still emits glyph quads on the next baseline

### Requirement: Native 32-bit index submission and expanded texture bind-group headroom
`crates/openkor-render` SHALL accept `Option<&[u32]>` index slices in `RenderEngine::draw_3d` (forwarding directly into its `Uint32` GPU index staging buffer without `u16` narrowing) and SHALL raise `MAX_TEX_BIND_GROUPS` to at least `8192` so texture-heavy mods avoid mid-frame bind-group cache thrashing.

#### Scenario: Indexed 3D draws with > 65535 vertices render cleanly offscreen
- **WHEN** `RenderEngine::draw_3d` receives a vertex buffer exceeding `65535` vertices paired with `u32` indices referencing tail vertices above `65535`
- **THEN** the offscreen `wgpu` pass draws the referenced triangles without index wrapping or validation errors

### Requirement: Generalized 16-bit and 32-bit alpha classification and non-square texture uploads
`crates/openkor-render` SHALL classify alpha profiles (`SolidHighAlpha`, `OpaqueCutout`, `SoftTranslucent`) for both `Argb4444` and `Argb8888` textures (including top-down, bottom-up, non-square, RLE, and `PFRM`-less 32-bit TGA), SHALL treat all `has_alpha_channel()` stage-0 textures consistently in translucent pass routing, and SHALL upload non-square 24-bit and 32-bit textures cleanly.

#### Scenario: 32-bit Argb8888 cutout, solid, and soft-translucent textures route to the correct render pass
- **WHEN** `SceneAssetBank` registers a cluster containing 32-bit `Argb8888` textures with solid high alpha (`>= 128`), binary cutout alpha (`>= 85%` of non-zero texels `>= 224` with `< 128` holes), and soft semi-transparent alpha
- **THEN** `SceneAssetBank` classifies them as `SolidHighAlpha`, `OpaqueCutout`, and `SoftTranslucent` respectively, `OpaqueCutout` routes to Pass 0 with alpha-test + Z-write, `SoftTranslucent` routes to Pass 1 without Z-write, and a stage-0 `Argb8888` material with a stage-1 reflection never bypasses Pass 1 as opaque

#### Scenario: Non-square 24-bit Xrgb8888 and 32-bit Argb8888 textures upload and generate valid mipmaps
- **WHEN** `upload_txr` uploads non-square (`e.g., 64x16` or `30x12`) 24-bit `Xrgb8888` (opaque and color-keyed) and 32-bit `Argb8888` textures into `RenderEngine`
- **THEN** uploads succeed cleanly, opaque non-square textures build valid mip chains down to `1x1`, and color-keyed/alpha textures apply edge dilation without artifacts

### Requirement: Retail Falling and Ground Snow Geometry and Alpha Parity
`PrecipitationVisuals` SHALL render falling snow (`CSnow`) with unattenuated texture alpha (vertex alpha `1.0`) and SHALL render ground snow (`DropEmitterSnow`) as stationary `0.19 m` vertical camera-facing triangles spawned `+0.25 m` above sampled surfaces, with retail UVs `(0.0, 0.0)`, `(0.5, 1.0)`, `(1.0, 0.0)` and linear `1.0 s` alpha fade from `191.25 / 255.0` to `0.0`.

#### Scenario: Falling snow uses unattenuated texture alpha while clamping daylight greyscale
- **WHEN** `PrecipitationVisuals` steps and renders falling snow at altitude `500 m` under night (`brightness = 0.10`) and daylight (`brightness = 1.0`)
- **THEN** falling snow vertices clamp RGB greyscale to `[0.25, 0.76]` and emit vertex alpha `1.0` so `"snow"` texture alpha is not dimmed by an extra diffuse factor

#### Scenario: Ground snow stays stationary and fades over 1.0 second without velocity streaks
- **WHEN** `PrecipitationVisuals` spawns ground snow over a flat surface at `z = 498.0 m` under wind `wind_y = 4.0`, disables further spawning (`weather_wave = 0.0`), and advances by `0.5 s` and then another `0.6 s` in `<= 0.1 s` steps
- **THEN** spawned ground snow flakes remain at their spawn `(x, y)` coordinates at `z = 498.25 m`, emit `0.19 m` tall × `0.19 m` wide vertical triangles with UVs `(0.0, 0.0)`, `(0.5, 1.0)`, `(1.0, 0.0)`, fade vertex alpha linearly from `191.25 / 255.0` down to half at `0.5 s`, and expire once `phase <= 0.0` at `> 1.0 s`

### Requirement: GPU-Resident Static Vertex/Index Slab Buffers and Pass State Deduplication
`RenderEngine` SHALL manage generational `StaticBufferId` slabs (`upload_static_buffer`, `destroy_static_buffer`, `draw_3d_static`) validating non-empty buffers, `max_buffer_size`, and `u32` indices once at upload, drawing pre-offset 32-bit indices with `base_vertex == 0`, stamping active-epoch usage after potential mid-call flushes, auto-flushing before destroying in-use slabs, and deduplicating redundant `RenderPass` state binds inside `encode_scene_pass`.

#### Scenario: Static-only slab draw, state dedup, and active-epoch destroy succeed safely
- **WHEN** two sub-meshes packed with pre-offset `u32` indices into one `StaticBufferId` are drawn on a fresh `RenderEngine` (with zero prior `draw_3d` calls so `scene_vb` is `None`), interspersed with `ClearSubRect`/`DrawOverlay` and followed by `destroy_static_buffer` before an explicit `flush`
- **THEN** both sub-meshes render accurately with `base_vertex == 0`, out-of-bounds indices and oversized/empty buffers fail at upload with `RenderError::InvalidInput`, `encode_scene_pass` tracks `(viewport, min_depth, max_depth)` and resets invalidated bind-group/VB/pipeline state across non-scene ops, `destroy_static_buffer` flushes in-flight commands before releasing GPU buffers, and stale handles return `RenderError::ResourceUnavailable`

### Requirement: Per-Cluster Static Mesh Slab Cache and GPU-Resident Terrain
`SceneAssetBank` SHALL cache compacted static `.b3d` geometry per `(cluster, intensity_enabled)` in bounded GPU `StaticBufferId` slabs independent of `.res` packs, fall back to scratch-reused dynamic staging when `vertex_group`, unlit color, or stage coords diverge, and free slabs on unload. `TerrainRenderer` SHALL upload terrain splits once into a `StaticBufferId` slab and re-upload after `clear_gpu_assets`.

#### Scenario: Static slab rendering matches dynamic staging pixel-for-pixel and handles re-entry
- **WHEN** retail locations (`ENV/ap`, `ENV/aa` with `TerrainRenderer`, `COMMON/TRUCKS.B3D`) render offscreen via static GPU slabs versus forced dynamic staging, then `unload_cluster` and `TerrainRenderer::clear_gpu_assets` run followed by re-rendering `ENV/aa`
- **THEN** offscreen RGBA8 readbacks match pixel-for-pixel (`0` differing pixels), `TerrainRenderer` and repeated cluster frames perform zero static vertex/index staging uploads after initial upload, dynamic unlit palette or `vertex_group`/skin changes fall back cleanly without stale colors, unloading releases every owned `StaticBufferId`, and re-entering `ENV/aa` re-uploads terrain cleanly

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

### Requirement: Per-Texture Format Tracking and Explicit HDR-to-LDR Boundary
`RenderEngine` SHALL track per-texture `TextureFormat` (`Rgba8UnormSrgb` for 3D albedo and in-world 2D; `Rgba8Unorm` for UI, fonts, `scene_ldr` masks, and data), shade 3D in linear `scene_hdr` (`Rgba16Float`), and apply `ResolveLinear` tone mapping + sRGB OETF inside idempotent `resolve_hdr_to_ldr()` into `scene_ldr`, preserving depth on mid-frame readbacks and color-space parity on `glass_env`.

#### Scenario: In-world 2D bezels stay behind 3D cab on scene_hdr while post-resolve UI renders on scene_ldr
- **WHEN** a frame clears `scene_hdr` via `clear()`, uploads an `Rgba8UnormSrgb` 3D albedo texture alongside a `UiRenderer` `Rgba8Unorm` in-world 2D bezel, renders 3D world + bezel + overlapping 3D cab into `scene_hdr`, invokes `resolve_hdr_to_ldr()`, captures `snapshot_scene()`, and submits a `Rgba8Unorm` UI quad onto `scene_ldr`
- **THEN** `clear()` linearizes sky color on `scene_hdr`, the `Rgba8Unorm` bezel linearizes cleanly via `tex_is_srgb == 0` behind the 3D cab without double-gamma, `resolve_hdr_to_ldr()` applies `ResolveLinear` (`k = 0.95` shoulder + sRGB OETF, keeping `[0, 0.95]` within `<= 1–2` LSB and compressing HDR `> 1.0` smoothly) while discarding transient HDR MSAA/depth, `snapshot_scene()` captures tone-mapped `scene_ldr`, and post-resolve UI quads render verbatim on `scene_ldr`

#### Scenario: Mid-frame scene readback and downsampled readback preserve depth for subsequent 3D draws
- **WHEN** a test draws a depth-writing 3D surface, calls `readback(ReadbackSource::Scene)` or `readback_downsampled(ReadbackSource::Scene, ...)` without calling `resolve_hdr_to_ldr()` or `present()`, and then draws a coplanar `IS_DECAL` strip with `z_enable = true && !z_write_enable`
- **THEN** the readback auto-resolves `scene_hdr` to `scene_ldr` via `ResolveLinear` with `discard_hdr = false` (retaining `scene_depth` and `scene_hdr_msaa`), returns valid tone-mapped pixels from `scene_ldr`, and the subsequent coplanar decal tests against the preserved depth buffer accurately

#### Scenario: Glass refraction capture stays format-safe when scene_hdr is Rgba16Float
- **WHEN** `capture_glass_refraction(target)` is invoked mid-frame after linear 3D rendering into `scene_hdr` (under `1x` and `4x` MSAA) targeting an `Rgba8UnormSrgb` or `Rgba8Unorm` `glass_env` texture
- **THEN** `RenderEngine` resolves `scene_hdr_msaa` into `scene_hdr`, blits `scene_hdr` through a format-matching `glass_env_target` applying `ResolveLinear` (hardware sRGB encode for `Rgba8UnormSrgb` or explicit sRGB OETF for `Rgba8Unorm`), copies cleanly into `target` without format mismatch errors, and preserves consistent glass color without double-gamma

### Requirement: Phase 0 Offscreen Reversed-Z and HDR-to-LDR Golden Verification
`crates/openkor-render` SHALL include deterministic offscreen `wgpu` regression tests verifying distant Reversed-Z depth separation (`Depth32Float`), `IS_DECAL`-scoped decal depth bias, linear-HDR lighting with `ResolveLinear` sRGB output across `1x` and `4x` MSAA (including `alpha_to_coverage` cutouts), and byte-identical repeated readbacks.

#### Scenario: Distant coplanar decal and HDR-to-LDR readback stay deterministic across repeated runs
- **WHEN** an offscreen `RenderEngine` renders distant surfaces (`z = 990 m` vs `z = 992 m` with `near = 1.0`, `far = 2200.0`), an `IS_DECAL` coplanar strip, an `OpaqueCutout` foliage quad (at `1x` and `4x` MSAA), a lit HDR highlight (`> 1.0`), an in-world 2D overlay, and a post-resolve UI quad across two independent runs
- **THEN** the nearer distant surface cleanly occludes the farther surface without Z-fighting, `IS_DECAL` stays visible without biasing non-decal transparents, `4x` MSAA uses `alpha_to_coverage` smoothly while `1x` falls back to cutout `discard`, HDR highlights compress smoothly without NaN or clipping artifacts, and repeated runs produce byte-identical `RGBA8` readbacks

### Requirement: Decoupled 3D Render Scale with Native LDR Presentation
`RenderConfig` and `RenderEngine` SHALL support `render_scale: f32` clamped to `[0.50, 1.50]` (default `1.0`), sizing `scene_hdr`, `scene_hdr_msaa`, and `scene_depth` to scaled `(hdr_w, hdr_h)` while keeping `scene_ldr`, `GrabbedScene`, UI/HUD, `present_2d`, overlays, and readbacks at native `(scene_w, scene_h)`, exposing `hdr_size()`, `render_scale()`, `set_render_scale()`, and `active_2d_target_size()`, and scaling `scene_hdr` into `scene_ldr` inside `resolve_hdr_to_ldr()`.

#### Scenario: Runtime render scale changes resize HDR/depth targets and scale cleanly to native LDR
- **WHEN** an offscreen `RenderEngine` at native `320x240` sets `render_scale` to `0.50` (`160x120`), draws 3D geometry + an in-world 2D quad (querying `active_2d_target_size()`), calls `resolve_hdr_to_ldr()`, draws a post-resolve UI quad on `scene_ldr`, reads back `Scene` (`320x240`), then switches `render_scale` to `1.50` (`480x360`) and back to `1.00` (`320x240`)
- **THEN** `hdr_size()` reports `(160, 120)` → `(480, 360)` → `(320, 240)` while `scene_size()` stays `(320, 240)`, `active_2d_target_size()` reports `hdr_size()` while `hdr_dirty` is true and `scene_size()` when false, `UiRenderer::submit` invokes `clear_ldr` before querying `active_2d_target_size()` so full-screen UI always sizes to `scene_size()` while in-world bezels size to `hdr_size()`, `set_msaa_samples` allocates MSAA/depth at `hdr_size()`, `set_render_scale` leaves `hdr_dirty = false`, `resolve_hdr_to_ldr()` scales `scene_hdr` into native `scene_ldr` cleanly in one `LdrPass`, textures and static slabs remain valid across scale changes, and out-of-range/non-finite scale inputs clamp safely to `[0.50, 1.50]`

### Requirement: Compact Vertex3D and Vertex2D Geometry Split
`crates/openkor-render` SHALL replace the 76-byte monolithic `GpuVertex` with a compact 36-byte `Vertex3D` (`pos: Float32x3`, `normal: Snorm8x4`, `color: Unorm8x4`, `uv0: Float32x2`, `uv1: Float32x2`) for 3D rendering and a 28-byte `Vertex2D` (`pos: Float32x2`, `uv: Float32x2`, `color: Unorm8x4`, `uv_clamp: Unorm16x4`) routed through a dedicated `ui_2d.wgsl` pipeline, plus a shared WGSL screen-space cotangent frame helper.

#### Scenario: 3D geometry packs into 36 bytes and 2D sharp UI quads pack into 28 bytes cleanly
- **WHEN** `SceneSubmitter` uploads static/dynamic 3D meshes and `UiRenderer` submits `sharp_2d` font/sprite quads via `draw_2d_quads_scissored`
- **THEN** `Vertex3D` stride is strictly `36` bytes with full `f32` world-tiled UVs, `Vertex2D` stride is strictly `28` bytes preserving sub-texel `uv_clamp` anti-bleed on `sharp_2d` UI fonts/sprites, `ui_2d.wgsl` executes independently of the 3D shader, and WGSL compilation validates the shared cotangent frame helper

### Requirement: Semantic Material Classification, SurfaceFlags, and materials.ini Overrides
`SceneAssetBank` SHALL classify cluster materials into `SemanticMaterial` (`SurfaceClass` + `SurfaceFlags` `u32`) using `TextureAlphaKind`, defaulting `CarPaint` to matte/satin roughness (`0.45..=0.65`, `clearcoat = 0.0`), layering optional `materials.ini` overrides via `openkor-formats::ini` and `Vfs`, scoping `decal_depth_bias` strictly to `IS_DECAL`, and enabling `alpha_to_coverage` on `OpaqueCutout` strictly when `msaa_samples > 1`.

#### Scenario: Retail materials classify deterministically and honor materials.ini overrides and MSAA cutout rules
- **WHEN** `SceneAssetBank` registers retail road, vehicle paint, foliage cutout, water, glass, and decal materials alongside a `Vfs` `materials.ini` override and renders at `1x` and `4x` MSAA
- **THEN** vehicle paint defaults to satin/matte roughness (`0.45..=0.65`) with zero mirror clearcoat unless overridden by `materials.ini`, only `IS_DECAL` batches receive `decal_depth_bias`, `OpaqueCutout` foliage/fences use `alpha_to_coverage` (`blend = None`, `fwidth`-scaled alpha) strictly at `msaa_samples > 1` and fall back to fragment `discard` (`alpha <= 15/255`) at `1x`, and malformed `materials.ini` entries fall back safely without panicking

### Requirement: sRGB-Correct CPU Mipmaps and Static-Slab Palette Tint Decoupling
`crates/openkor-render` SHALL generate CPU mipmaps for sRGB albedo textures in linear space (`sRGB -> linear -> 2×2 box -> sRGB`) while keeping linear box filtering for non-sRGB data/UI textures, and SHALL keep static GPU vertex slabs resident across dynamic weather palette changes (slots `4` and `8`) by forwarding per-object linear tint via `@group(2)` `ObjectInstance::tint_rgba`.

#### Scenario: sRGB mipmaps avoid gamma darkening and static slabs survive weather palette transitions
- **WHEN** a checkerboard albedo texture generates mipmaps under sRGB vs linear mode, and a cluster static slab with palette-tinted road/unlit geometry renders before and after shared palette slots `4` and `8` change
- **THEN** sRGB mip level 1 averages `0.0` and `1.0` texels to `~0.735` (`~188/255`) rather than gamma-dark `128/255`, static slabs are not invalidated or downgraded to dynamic CPU compilation on palette changes, and rendered output reflects the updated linear tint via `@group(2)`

### Requirement: Modular WGSL Shaders and Three Stage-Split Bind Groups
`crates/openkor-render` SHALL compose modular `.wgsl` files from `crates/openkor-render/shaders/` in pure Rust with WGSL `override` constants and bind 3D passes via three stage-split bind groups obeying the `<= 2` SSBOs/stage limit: `@group(0)` Frame/View (dynamic `FrameUniforms` + 2 `FRAGMENT` read-only SSBOs), `@group(1)` pure Textures/Samplers, and `@group(2)` Object/Material (`1` `VERTEX` read-only SSBO + dynamic `MaterialUniforms`).

#### Scenario: Modular WGSL compiles cleanly and honors struct parity and Vulkan 1.1 SSBO limits
- **WHEN** `openkor-render` unit and GPU tests compose and validate all shader modules and bind-group layouts
- **THEN** every `.wgsl` module compiles under `wgpu`/naga without errors, Rust ↔ WGSL byte sizes and field offsets match strictly, no shader stage binds more than 2 storage buffers, and `RenderEngine` initializes cleanly under Vulkan 1.1 mobile limits

### Requirement: FrameTargets, FramePipeline Warmup, and PassProfiler Telemetry
`crates/openkor-render` SHALL encapsulate render-target lifecycle (resize, MSAA, render scale, suspend/resume, TBDR `StoreOp::Discard`) in `FrameTargets`, expose `FramePipeline::warmup_core_pipelines` for safe loading-screen PSO pre-warming without `unsafe` caches, and provide `PassProfiler` reporting per-pass CPU encoding durations alongside overlap-safe optional `TIMESTAMP_QUERY` GPU intervals and wall-clock span when supported by the adapter.

#### Scenario: FrameTargets lifecycle, PSO warmup, and PassProfiler work across adapters with or without GPU timestamps
- **WHEN** `RenderEngine` runs `warmup_core_pipelines()`, executes a multi-pass frame with `PassProfiler` enabled on adapters with and without `wgpu::Features::TIMESTAMP_QUERY`, resizes, toggles MSAA/render scale, and suspends/resumes
- **THEN** core 3D, 2D, and resolve pipelines compile without validation errors, `PassProfiler` always reports finite non-negative CPU pass durations and populates GPU interval/union timings only when `TIMESTAMP_QUERY` is supported (silently `None` otherwise), and target recreation preserves textures and static slabs

### Requirement: GPU Clustered Light Culling Compute Pass and Single-ScenePass TBDR Preservation
`RenderEngine` SHALL validate Vulkan-1.1-safe compute limits (`<= 128` invocations/workgroup, `<= 2` SSBOs/stage, `>= 6 MiB` storage binding) and run an analytical `16×8×24` (`@workgroup_size(4, 4, 4)`) frustum-cluster WGSL compute pass with zero depth prepass, writing deterministic fixed-stride slices into `cluster_data` before `ScenePass` execution while surviving mid-frame flushes and keeping one unbroken TBDR `ScenePass`.

#### Scenario: Clustered compute cull handles > 8 lights, mirrors, overhanging viewports, and mid-frame flushes cleanly
- **WHEN** an offscreen `RenderEngine` submits a clustered view with 16 simultaneous local point/spot lights (forcing a mid-frame `flush()` partway through the view), followed by a mirrored negative-X subview (including overhanging `vp_remap`) in the same flush, and calls `present()`
- **THEN** `light_cull.wgsl` compiles and dispatches using `<= 2` SSBOs per stage with top-down `NDC Y` parity and apex-safe spot-cone culling, lazy `cluster_data` growth rebuilds `frame_bg`, mid-frame flush re-stages the open clustered view cleanly, all 16 lights contribute beyond the legacy 8-light ceiling, non-flushed multi-view frames report `scene_passes == 1` with MSAA discard preserved, and repeated runs produce byte-identical RGBA8 readbacks

### Requirement: Unified Clustered Forward+ Per-Pixel HDR Lighting, Hemisphere Ambient, and Foliage Wrap
`scene_3d.wgsl` SHALL evaluate directional lights globally and clustered local lights per fragment when `LightingMode::ClusteredForward` is active (supporting `Classic` 8-light parity and `ForwardHemi` for cab-local passes), apply Z-up sky-over-ground hemisphere ambient via `hemi_up`, apply soft wrap diffuse lighting with `color_vertex` support to `SurfaceFlags::IS_FOLIAGE`, and isolate `SurfaceFlags::IS_SKY` from world clustered lights.

#### Scenario: Hemisphere ambient, foliage wrap diffuse with vertex AO, IS_SKY isolation, ForwardHemi, and Classic fallback render deterministically
- **WHEN** an offscreen `RenderEngine` renders upward-facing, downward-facing, `IS_FOLIAGE` (`color_vertex == true`), and lit `IS_SKY` quads under `LightingMode::ClusteredForward` (with distinct sky vs ground ambient and directional + local lights), a `ForwardHemi` view with 12 view-scoped local lights, and `LightingMode::Classic`
- **THEN** upward-facing surfaces reflect sky ambient while downward-facing surfaces reflect ground ambient, `IS_FOLIAGE` surfaces receive soft wrap illumination modulated by vertex AO without NaN, `IS_SKY` preserves its own sky lights while ignoring clustered world lights even inside an active clustered view, `ForwardHemi` evaluates all 12 view-scoped local lights without inflating `Draw3DState`, and `LightingMode::Classic` preserves exact 8-light flat-ambient parity

### Requirement: Reworked Socket-Origin Vehicle Headlight BeamShape, Brake, Reverse, and Siren Lights
`VehicleVisuals` SHALL provide a Clustered Forward+ vehicle light builder emitting dual forward-aimed headlight spotlights from intact `headlight_left`/`headlight_right` sockets with grazing-angle softened `N·L` (`BeamShape`) and smooth range falloff, plus road-illuminating rear brake lights, night taillights, reverse lights, and sweeping police roof siren spotlights, while retaining retail overhead spotlights under `LightingMode::Classic`.

#### Scenario: Socket-origin headlights, broken-lamp asymmetry, brake/reverse lights, and police sirens illuminate road surfaces
- **WHEN** `VehicleVisuals` builds clustered lights for a truck with low/high beam (both intact vs left broken), active brake/tail lights, active reverse lights, and an active police cruiser siren, and submits them to an offscreen flat road scene
- **THEN** intact headlight sockets emit forward beams illuminating grazing-angle asphalt smoothly without a floating 30 m overhead source, a broken headlight emits only the surviving side, active brake and reverse lights cast red and warm-white pools behind the rear axle, police beacons cast sweeping red/blue light, and Classic mode retains retail overhead spotlights

### Requirement: Light-Cluster Heatmap and Linear Depth Debug Views
`RenderEngine` SHALL expose a transient `RenderDebugView` (`Off`, `LightClusterHeatmap`, `LinearDepth`) forwarded in `FrameUniforms`, causing `scene_3d.wgsl` to visualize per-cluster light density (strictly guarding `cluster_data` reads on `lighting_mode == 1u`) or exponential linear camera depth when active, with zero visual change when `Off`.

#### Scenario: Heatmap and linear depth debug modes produce distinct deterministic visualizations across clustered and non-clustered draws
- **WHEN** an offscreen `RenderEngine` renders clustered world geometry alongside a non-clustered `Classic`/`IS_SKY` quad under `RenderDebugView::Off`, `LightClusterHeatmap`, and `LinearDepth`
- **THEN** `Off` renders normal tone-mapped HDR colors, `LightClusterHeatmap` highlights high-light-count tiles in warmer colors than empty tiles without out-of-bounds reads on non-clustered draws, `LinearDepth` maps nearer geometry darker and farther geometry brighter across cluster depth slices, and all modes produce byte-identical repeated readbacks

### Requirement: GPU Cascaded Shadow Map Targets, Depth-Only Pipeline, and Vulkan 1.1 Binding Compliance
`RenderEngine` SHALL manage `Depth32Float` `Texture2DArray` CSM targets (`D2Array` views plus a `1×1×1` pass-cleared dummy fallback), bind CSM state via a `320`-byte `@group(0)` uniform buffer (`ShadowUniforms`) + depth array + comparison sampler (keeping `<= 2` SSBOs/stage), execute `shadow_depth.wgsl` passes (opaque + cutout `discard`, dedicated `@group(1)` `shadow_obj_bgl`, mid-frame flush `LoadOp::Load` recovery, opportunistic `DEPTH_CLIP_CONTROL`), and preserve main TBDR `StoreOp::Discard`.

#### Scenario: CSM depth pass renders opaque and cutout casters across mid-frame flushes with zero extra SSBOs
- **WHEN** an offscreen `RenderEngine` enables CSM shadows (`2`–`4` cascades), submits opaque and `OpaqueCutout` shadow casters (including a tall caster behind the cascade near plane, a `DOUBLE_SIDED` fence, and a forced mid-frame `flush()` partway through a cascade) via `begin_shadow_cascade` / `draw_shadow_3d*` / `end_shadow_cascade`, and then renders a main 3D scene pass and calls `present()`
- **THEN** shadow passes execute before `ScenePass` without breaking single-pass main TBDR `StoreOp::Discard`, no shader stage exceeds `2` storage buffers, mid-frame flush resumes the open cascade with `LoadOp::Load` without erasing prior casters, tall casters stamp valid depth without warping, cutout alpha `<= 15/255` discards at `sample_count = 1`, `PassProfiler` aggregates cascades into one `"ShadowCSM"` row, and repeated runs produce byte-identical RGBA8 readbacks

### Requirement: Texel-Snapped Sun/Moon CSM Math, Staggered Caching, `textureSampleCompareLevel` Filtering, and Debug View
`crates/openkor-render` SHALL compute texel-snapped orthographic cascades with cached staggered matrices, sample directional shadows in `scene_3d.wgsl` via `textureSampleCompareLevel` (PCF/Poisson, UV-bounds cascade selection + border blend, world-distance far fade, normal-offset bias clamped on `IS_FOLIAGE`/`DOUBLE_SIDED`) in `ClusteredForward` and `Classic` modes (excluding `ForwardHemi`/`IS_SKY`), and render `RenderDebugView::ShadowCascades`.

#### Scenario: Occluder casts stable directional shadows across ClusteredForward, Classic, mirrors, and ShadowCascades debug view
- **WHEN** an offscreen `RenderEngine` renders a lit floor occluded by an overhead blocker under directional sun light + hemisphere ambient + a local point light across `ShadowQuality::Off`, `Low` (`2` cascades), `High` (`3` cascades), `Classic` lighting with shadows enabled, a mirrored subview, a staggered skipped cascade update, and `RenderDebugView::ShadowCascades`
- **THEN** shadowed floor pixels darken primary directional light while retaining hemisphere ambient and local point illumination (in both `ClusteredForward` and `Classic` modes, leaving `ForwardHemi` and `IS_SKY` unshadowed), `ShadowQuality::Off` matches unshadowed output, texel snapping and cached staggered matrices prevent edge swimming, UV-bounds selection + world-distance fade prevent mirror/border artifacts, and `ShadowCascades` tints distinct cascade bands cleanly

### Requirement: Semantic Shadow/Foliage Classification, Side-Effect-Free TerrainRenderer Split, and Tree Shadow Parity
`SemanticMaterial` SHALL enable `CASTS_SHADOW` on opaque `Asphalt`, `Dirt`, `Terrain`, and non-translucent `Glass` facades while keeping ground `mat_grass*` out of `IS_FOLIAGE` and classifying `mat_forest*` as `Foliage`; `TerrainRenderer` SHALL separate once-per-frame `ensure_gpu_slab`/`update_main_camera_foliage` from read-only terrain/shadow rendering; and `retail_tree_shadow_spec` SHALL match retail `shadtree0` (`types 0, 4`) vs `shadtree1` (`types 1, 2, 3, 5, 6`).

#### Scenario: Semantic material flags, TerrainRenderer collider isolation, and retail tree shadow spec behave accurately
- **WHEN** `SemanticMaterial` classifies `mat_road`, `ter100`, `mat_grass_1`, `mat_forest1`, opaque `mat_window`, and translucent glass, `TerrainRenderer::update_main_camera_foliage` runs once followed by shadow and mirror terrain renders, and `retail_tree_shadow_spec` runs for types `0..=6`
- **THEN** `mat_road`, `ter100`, `mat_grass_1`, and opaque `mat_window` carry `CASTS_SHADOW` (with `mat_grass_1` not `IS_FOLIAGE` and `mat_forest1` carrying `IS_FOLIAGE | DOUBLE_SIDED`), `TerrainRenderer::last_solid_trees` stays unchanged across shadow and mirror renders, and `retail_tree_shadow_spec` routes types `0`/`4` to `shadtree0` (`use_st1 == false`) and types `1`/`2`/`3`/`5`/`6` to `shadtree1` (`use_st1 == true`)

### Requirement: Shared Spotlight Shadow Atlas Targets, Vulkan 1.1 Binding Layout, and Incremental Tile Clearing
`RenderEngine` SHALL allocate a `Depth32Float` spotlight shadow atlas scaled by `ShadowQuality` (`0`/`1`/`4`/`8`/`16` slots, clamped to `max_texture_dimension_2d`) with a `1×1` dummy fallback, bind `@binding(6)` `t_spot_shadow_atlas` and `@binding(7)` `SpotShadowUniforms` (`<= 2` SSBOs/stage), clear only dirty tiles via scissored quads without wiping cached tiles, and report one `"ShadowSpot"` row in `PassProfiler`.

#### Scenario: Incremental atlas rendering preserves cached static tiles across frames and mid-frame flushes with <= 2 SSBOs/stage
- **WHEN** an offscreen `RenderEngine` enables `ShadowQuality::High`, renders two spotlight tiles (`0` and `1`) using perspective `spot_shadow_*` PSOs (`unclipped_depth = false`) on frame 1, then on frame 2 re-renders dirty tile `0` (forcing a mid-frame `flush()` partway through) and an empty dirty tile `2` while leaving cached tile `1` untouched, and submits a clustered 3D pass
- **THEN** no shader stage exceeds `2` storage buffers, tile `0` clears and updates cleanly without losing earlier casters across the mid-frame flush, empty dirty tile `2` still clears its depth to `1.0`, cached tile `1` preserves its frame-1 depth intact with sparse `active_slot_mask`, `PassProfiler` emits one aggregated `"ShadowSpot"` entry, main TBDR `StoreOp::Discard` stays intact, and repeated runs produce byte-identical RGBA8 readbacks

### Requirement: Pure-Rust Spotlight Shadow Scheduler with Hysteresis, Strength Fade, and Static Cone Caching
`crates/openkor-render` SHALL provide a deterministic `SpotShadowAtlasCache` that computes perspective spotlight matrices and 6-plane frustums, pins the player headlight projector to slot `0`, ranks AI headlights and static spotlights with hysteresis and smooth `shadow_strength` fading, packs slot/strength into `96`-byte `GpuLight`, and caches static spotlight tiles until invalidated or disturbed by dynamic movers.

#### Scenario: Hysteresis, smooth strength fade, and static spotlight caching prevent popping and redundant static renders
- **WHEN** `SpotShadowAtlasCache::plan_frame` runs over a player merged headlight projector, competing AI headlight projectors near the priority boundary (including a higher-priority challenger displacing an active non-player slot), and a static B3D street spotlight across frames where a dynamic truck enters and later exits the static spotlight's cone
- **THEN** the player projector stays pinned to slot `0`, competing lights do not thrash slots under small distance jitter, newly assigned live lights ramp `shadow_strength` smoothly `0.0 -> 1.0` while displaced slots fade `1.0 -> 0.0` before release (with initial post-`invalidate()` frames seeding at `1.0`), the static spotlight renders on initial assignment, skips rendering while undisturbed, re-renders while the truck intersects its cone and for one clean frame after exit, and resets cleanly on `invalidate()`

### Requirement: Spotlight Atlas Sampling, Water/Glass Shadow Reception, and Shadow Atlas Preview Debug View
`scene_3d.wgsl` SHALL sample `t_spot_shadow_atlas` via `textureSampleCompareLevel` for shadowed `ClusteredForward` spotlights independently of CSM availability, apply CSM and spot shadows to translucent `SurfaceClass::Glass` (with `CASTS_SHADOW` off), attenuate `IS_WATER` unlit and sky-reflection terms via CSM without double-sampling, and `RenderEngine` SHALL draw a corner atlas preview on final `scene_ldr` when `ShadowAtlas` is active.

#### Scenario: Spotlights cast shadows, water and translucent glass receive shadows, and ShadowAtlas preview renders on scene_ldr
- **WHEN** an offscreen `RenderEngine` renders (a) a floor lit by a shadowed spotlight occluded by a blocker with CSM disabled (dusk/dawn/spot-only), (b) an unlit `IS_WATER` quad and a lit translucent `Glass` quad beneath an overhead bridge under CSM sunlight, and (c) `RenderDebugView::ShadowAtlas` during final `resolve_hdr_to_ldr()` (`discard_hdr = true`) vs `snapshot_scene()` (`discard_hdr = false`) and `ShadowQuality::Off`
- **THEN** pixels behind the spotlight blocker darken cleanly even when CSM is inactive while out-of-frustum pixels stay unshadowed with zero cross-tile bleed, both `IS_WATER` and translucent `Glass` darken smoothly under the bridge without casting self-shadows from translucent glass, `ShadowAtlas` draws a deterministic linearized depth preview only on final `scene_ldr` (never corrupting mirrors, `snapshot_scene()`, or crashing when `ShadowQuality::Off`), and `ShadowQuality::Off` restores full unshadowed output

### Requirement: Dynamic Environment Cubemap Probe Targets, Render-Pass Mip Chain, and Vulkan 1.1 Binding Compliance
`RenderEngine` SHALL require `max_texture_array_layers >= 6`, manage a `ReflectionQuality`-scaled `Rgba16Float` cubemap (`1×1` dummy when `Off`, `64²`/`128²` active) with render-pass mip downsampling (zero storage textures), bind `@group(0) @binding(8..9)` (`env_probe_frame_bg` using dummy during face passes), route `clear()`/`draw_3d()` safely at `1×` inside `begin_env_probe_face`/`end_env_probe_face`, and aggregate `"EnvProbe"` in `PassProfiler`.

#### Scenario: Six-face cubemap rendering, mip generation, and mid-frame flush safety preserve <= 2 SSBOs/stage and main TBDR discard
- **WHEN** an offscreen `RenderEngine` enables `ReflectionQuality::High`, renders a 2×2 quadrant pattern into each of the 6 cube faces via `begin_env_probe_face` / `clear(DEPTH)` / `draw_3d` / `end_env_probe_face` (including an `OpaqueCutout` quad and a forced mid-frame `flush()` partway through a face), generates each updated face's mip chain via render-pass blits, and then submits a clustered main 3D scene pass and calls `present()`
- **THEN** no shader stage exceeds `2` storage buffers, zero storage textures or read-write hazards occur, off-axis Z-up reflection vectors sample the exact expected quadrant on all 6 faces with smooth higher-mip filtering, cutout geometry discards cleanly at `1×` without A2C artifacts, mid-frame flush preserves open-face color and scratch depth via `StoreOp::Store`/`LoadOp::Load` without corrupting `prev_view_proj` or `hdr_dirty`, `PassProfiler` aggregates `"EnvProbe"` without dropping `SceneHDR`/`Resolve+UI`, main TBDR `StoreOp::Discard` stays intact, and `ReflectionQuality::Off` binds the dummy fallback with zero `"EnvProbe"` passes

### Requirement: Pure-Rust `EnvProbeCache` Camera-Prioritized and Synchronous Face Scheduler
`crates/openkor-render` SHALL provide a deterministic `EnvProbeCache` computing right-handed (`det = +1`) Z-up 90° FOV cube-face view/projection matrices and 6-plane frustums, scheduling camera-prioritized forward horizontal face refreshes (`High`/`Ultra` 1–2 forward + 1 background face/frame, `Medium` 1 forward + 1 background face/frame, `Low` 1 face/frame over the 5 upper/horizontal faces) during driving and synchronous 6-face refreshes on startup, `invalidate()`, quality change, teleports (`> 18 m`), or abrupt weather/day-night transitions.

#### Scenario: EnvProbeCache prioritizes forward faces during steady driving and triggers synchronous 6-face refreshes on teleports and invalidation
- **WHEN** `EnvProbeCache::plan_frame` runs across initial frame 0, steady 1 m/frame motion along axis and diagonal camera headings on `High` and `Low`, a `50 m` teleport jump, a day-to-night flip, `invalidate()`, and `ReflectionQuality::Off`
- **THEN** frame 0 schedules all 6 faces synchronously, steady motion on `High` refreshes the 1–2 forward horizontal faces every frame alongside 1 rotating background face while `Low` cycles 1 face/frame across the 5 sky+horizon faces, the `50 m` teleport, day-to-night flip, and `invalidate()` each schedule all 6 faces synchronously, all 6 face matrices have determinant `+1` matching the `d_cube = (x, z, y)` swizzle, and `ReflectionQuality::Off` schedules 0 faces

### Requirement: Procedural Weather-Driven Puddles, Raindrop Ripples, Analytic GGX Night Specular, and Cubemap IBL
`scene_3d.wgsl` SHALL gate reflections via `override REFLECTIONS_ON: bool`, evaluate world-space puddles and ripples on wet upward-facing (`N.z > 0.75`) `WET_SURFACE` roads, apply energy-conserving Fresnel cubemap IBL and post-combiner GGX specular (suppressing foliage GGX in both Clustered and Classic modes, preserving `IS_WATER`/`Glass` CSM shadows and matte `CarPaint` via `SurfaceClass`), and render `PuddleMask`/`Roughness` debug views even when reflections are `Off`.

#### Scenario: Wet asphalt puddles, night GGX streaks, water/glass reflections, matte CarPaint, and debug views render deterministically
- **WHEN** an offscreen `RenderEngine` renders (a) upward-facing and vertical `WET_SURFACE` asphalt at `wetness = 0.0` vs `wetness = 1.0` with `rain_intensity = 1.0` under a dark road texture and night streetlamp/headlight, (b) unlit `IS_WATER` and lit `Glass` quads reflecting a bright sky cubemap under CSM shadow, (c) a default `CarPaint` (`roughness = 0.55`, `clearcoat = 0.0`) quad and `SHADING_MODE == 1u` `IS_FOLIAGE` quad, and (d) `RenderDebugView::PuddleMask` and `Roughness` (both with `ReflectionQuality::High` and `Off`)
- **THEN** dry asphalt and vertical `WET_SURFACE` walls show zero puddle darkening or wet sheen, wet horizontal asphalt shows crisp post-combiner GGX night-light specular highlights plus energy-conserving puddle reflections and ripples, unlit `IS_WATER` and `Glass` reflect the live cubemap while attenuating under CSM shadows, `IS_FOLIAGE` suppresses GGX in `SHADING_MODE == 1u`, default `CarPaint` shows only subtle rough-mip bounce without mirror glare, `PuddleMask` and `Roughness` produce distinct deterministic visualizations even when reflections are `Off`, and `ReflectionQuality::Off` restores exact unreflected output

### Requirement: Semantic Asphalt Wet-Surface Classification and Static Road Reflection Suppression
`SemanticMaterial` SHALL tag all `SurfaceClass::Asphalt` materials with `SurfaceFlags::WET_SURFACE` while preserving grounded `CarPaint` defaults (`roughness = 0.55`, `clearcoat = 0.0`), and `WeatherVisuals::populate_overrides` SHALL suppress the legacy static `mat_refl_road` planar sky-stretch reflection when dynamic Phase 5 reflections are active so wet roads do not double-reflect.

#### Scenario: Retail asphalt receives WET_SURFACE while CarPaint stays matte and legacy planar road reflection yields to dynamic reflections
- **WHEN** `SemanticMaterial` classifies `mat_road01`, `mat_refl_road`, `asphalt_main`, and `mat_kamaz_body`, and `WeatherVisuals::populate_overrides` runs in rain with dynamic reflections off vs on
- **THEN** all retail asphalt materials carry `SurfaceFlags::WET_SURFACE`, `mat_kamaz_body` keeps `roughness == 0.55` and `clearcoat == 0.0`, and `WeatherVisuals::populate_overrides` sets `mat_refl_road` planar reflect to `> 0.0` only when dynamic reflections are off and `0.0` when dynamic reflections are active

### Requirement: Optional Desktop Depth + Normal/Roughness Prepass and Single-Pass Depth Resolve
`RenderEngine` SHALL lazily allocate Desktop-only (`!cfg!(target_os = "android")`) Prepass and Depth Resolve targets only when Desktop GTAO or `ReflectionQuality::High`/`Ultra` is active, packing `normal_rough` (`Rgba8Unorm`) as `(oct_normal.xy * 0.5 + 0.5, ssr_roughness, coverage_alpha)` (`<= 0.45` wet road, `1.0` otherwise), resolving MSAA Reversed-Z depth via one `textureNumSamples` `@builtin(frag_depth)` pass when `msaa_samples > 1`, and allocating zero targets on Android or when inactive.

#### Scenario: Desktop Prepass and Depth Resolve run at 4x and 1x MSAA while Off/Low/Medium stay zero-prepass TBDR
- **WHEN** an offscreen `RenderEngine` on Desktop enables `ReflectionQuality::High` (at `4×` and `1×` MSAA), runs `begin_prepass` / `draw_3d` (non-blended opaque + A2C cutout + wet road, including retail opaque stage-1 reflective roads) / `end_prepass`, then Pass 5 (color-only clear, sky with forced `z_enable = false` and no depth clear, opaque draws) and Pass 7 (`PostSsr1x`, starting with blended Z-writers after SSR), and later switches to `ReflectionQuality::Medium` (`ao = false`) and `Off`
- **THEN** at `4×` MSAA, `Prepass` resolves `Rgba8Unorm` `normal_rough_msaa` (`StoreOp::Discard`) into `normal_rough_1x` and `DepthResolve` writes closest Reversed-Z (`max`) depth into `scene_depth_1x` with `0` storage textures and `<= 2` SSBOs/stage, and Pass 5 discards both `scene_hdr_msaa` and `scene_depth`; at `1×` MSAA, `DepthResolve` is skipped and Pass 5 preserves `scene_depth` via `StoreOp::Store` for Pass 6/7/8; blended Z-writers render at the start of Pass 7 (`PostSsr1x`, after SSR) in both `4×` and `1×` MSAA with zero SSR bleed over bushes/fences/pedestrians; `msaa_seed_blits == 0` in both modes; direct non-prepass calls stay unaffected; and switching to `Medium` (`ao = false`)/`Off` frees Prepass/SSR targets cleanly

### Requirement: Screen-Space Reflections Pass, Energy-Conserving Cubemap Fallback, and Bilateral Composite
`RenderEngine` SHALL execute `ssr.wgsl` (`High` Half-Res, `Ultra` Full-Res, `0` SSBOs, `0` storage textures, testing compact `normal_rough` before `Depth32Float`, hoisted Hi-Z dims, adaptive distance/roughness raymarch budget, and cubemap fallback) and `ssr_composite.wgsl` (skipping zero-weight bilateral taps), apply `(1 - refl_w)` transmission in Pass 5 strictly when `effective_ssr_frame_active()`, and keep dry frames (`wetness <= 0.001`) target-preserving without splitting MSAA passes.

#### Scenario: On-screen vehicle/pillar reflects in wet puddle with cubemap fallback, intact Chrome/Glass IBL, and zero curb bleed
- **WHEN** an offscreen Desktop `RenderEngine` at `ReflectionQuality::High` (Half-Res) and `Ultra` (Full-Res) runs Prepass + Pass 5 + Pass 6 SSR over a wet horizontal `WET_SURFACE` road (`wetness = 1.0`) beneath a brightly colored pillar, an adjacent matte curb (`roughness = 0.85`), and a metallic `Chrome` quad (`roughness = 0.20`) under a blue sky cubemap, plus a mid-frame flush and `High <-> Ultra` toggle
- **THEN** puddle pixels hitting the pillar reflect its color accurately while off-screen miss pixels match the sky cubemap with zero brightness double-counting, `Chrome` retains full metallic Pass 5 cubemap IBL without wet-road misclassification, the adjacent matte curb has zero half-res reflection bleed or dark halo, zero-weight bilateral taps are skipped identically, `High <-> Ultra` resizes SSR buffers without rebuilding the cubemap, and `PassProfiler` reports `"Prepass"` and `"SSR"` (plus `"DepthResolve"` when `msaa_samples > 1`)

### Requirement: Single-Sampled Pass 7 Transparents, Pass 8 Mirrors, and MSAA-Preserving 3D Cabin
When Desktop SSR is active, `RenderEngine` SHALL route Pass 7 transparents, `sprites_2d`, and Pass 8 scissored mirrors onto `1×` `scene_hdr` + `scene_depth_1x`/`scene_depth` using `1×` scene/clear/`ui_2d_hdr_1x` PSOs with zero MSAA reseeds, and render the Pass 8 3D cabin via transparent-cleared `scene_hdr_msaa` (with MSAA `scene_depth`, `FORCE_OPAQUE_ALPHA` after `MAY_DISCARD`, premultiplied blend) → `cab_1x` composite when `msaa_samples > 1` (or `1×` directly at `1×` MSAA).

#### Scenario: Pass 7 transparents, Pass 5.25b/6 mirrors, and Pass 8 4x MSAA cab preserve depth, bezels, and glass parity
- **WHEN** an offscreen Desktop `RenderEngine` with `4× MSAA` and `ReflectionQuality::High` runs Prepass, Pass 5 opaque world, Pass 6 SSR, `PostSsr1x` Pass 7 transparents + `DrawHdr2D` bezel + `ClearSubRect` side mirror, `begin_cab_msaa_pass` (diagonal opaque + translucent glass + additive glow cab quads + `clear(DEPTH)`) / `end_cab_msaa_pass`, and a trailing `PostSsr1x` top mirror, then calls `resolve_hdr_to_ldr()` and `present()`
- **THEN** `PostSsr1x` renders `1×` transparents, `DrawHdr2D` bezels, and scissored mirrors with zero `sample_count` validation errors, `CabMsaa` renders anti-aliased `4× MSAA` diagonal edges without darkening underlying world pixels through translucent glass or additive glows, the trailing top mirror draws cleanly over the cab roof, `msaa_seed_blits == 0`, `PassProfiler` aggregates `"Cab3D"`, and repeated runs produce byte-identical RGBA8 readbacks

### Requirement: Normals and SSRConfidence Render Debug Views
`RenderEngine` SHALL extend transient `RenderDebugView` with `Normals` and `SSRConfidence` (`Off -> ... -> Roughness -> Normals -> SSRConfidence -> Off`), visualizing world-space normals for `Normals` (at all reflection tiers) and SSR hit confidence heatmap for `SSRConfidence` (dimmed fallback when SSR is inactive), keeping Pass 5 HDR clean for `ssr.wgsl` while rendering consistent debug output across Pass 7/8 transparents, cab, and mirrors.

#### Scenario: Normals and SSRConfidence debug views produce deterministic visualizations across SSR-active and SSR-inactive tiers
- **WHEN** an offscreen `RenderEngine` renders a scene under `RenderDebugView::Normals` and `RenderDebugView::SSRConfidence` at both `ReflectionQuality::High` (SSR active) and `ReflectionQuality::Off` (SSR inactive)
- **THEN** `Normals` renders distinct RGB colors for upward vs side-facing surfaces at both `High` and `Off` (without sampling `scene_hdr` during Pass 6b), `SSRConfidence` blends the confidence heatmap over dimmed scene luminance via ROP `(One, SrcAlpha)` without read-write hazards at `High` and renders a clean dimmed fallback at `Off`, Pass-5 debug views (`PuddleMask`, `Roughness`, etc.) are never washed out by Pass 6b SSR, and `RenderDebugView::Off` restores normal output

### Requirement: Energy-Conserving Multi-Mip HDR Bloom Before Tonemapping
`RenderEngine` SHALL support `bloom_enabled` (default `false`), lazily allocating a 5-mip `Rgba16Float` pyramid (`1/2..1/32` of `hdr_size()`, zero storage textures) only when enabled, running Karis-weighted 13-tap box-tent downsampling (`threshold = 1.05`, `knee = 0.50`) and additive 9-tap tent upsampling before `ResolveHdrToLdr`, adding `bloom * 0.14` prior to `resolve_linear_shoulder` + sRGB OETF (suppressed on debug views), and aggregating `"Bloom"` in `PassProfiler`.

#### Scenario: High-intensity HDR emissive blooms cleanly while diffuse surfaces below threshold remain unbloomed
- **WHEN** an offscreen `RenderEngine` enables `bloom_enabled = true`, renders a bright HDR emissive patch (`linear RGB = [6.0, 2.0, 0.4]`) alongside a matte diffuse patch (`linear RGB = [0.6, 0.6, 0.6]`) over a dark background, calls `resolve_hdr_to_ldr()`, and later switches `bloom_enabled = false` or activates a render debug view
- **THEN** pixels immediately outside the emissive patch receive a smooth, finite, warm bloom halo without NaN or fireflies, pixels around the `<= 1.0` diffuse patch receive zero bloom glow, `"Bloom"` appears as one aggregated row in `PassProfiler`, active F11 render debug views suppress bloom cleanly, and `bloom_enabled = false` frees bloom targets and restores bit-identical unbloomed output with zero `"Bloom"` passes

### Requirement: Desktop Prepass-Fed Half-Res GTAO with Bilateral Blur and Ambient/IBL Attenuation
`RenderEngine` SHALL expose `desktop_prepass_active() = desktop_ssr_active() || desktop_ao_active()` (Desktop-only), lazily allocating half-res `R8Unorm` GTAO targets when `ao_enabled`, running `gtao.wgsl` + separable bilateral blur after `end_prepass()`/`DepthResolve`, binding `@group(0) @binding(10)` (`1×1` white dummy when off) to attenuate Pass 5 exterior ambient/IBL only, adding `RenderDebugView::AmbientOcclusion`, and aggregating `"GTAO"` in `PassProfiler`.

#### Scenario: Desktop GTAO darkens interior corners and under-chassis crevices without darkening sky, direct light, or 3D cabins
- **WHEN** an offscreen Desktop `RenderEngine` enables `ao_enabled = true` (both alongside `ReflectionQuality::High` SSR and independently at `ReflectionQuality::Medium` without SSR targets, across `1×` and `4×` MSAA), renders a ground plane beneath a low overhanging box under ambient sky/ground illumination plus a sunlit strip, a sky quad, and a Pass 8 3D cabin quad, and also renders `RenderDebugView::AmbientOcclusion`
- **THEN** ground pixels directly under the box crevice darken noticeably compared to open ground while preserving a non-black floor (`ao >= 0.28`), sky and Pass 8 3D cabin pixels are unaffected by GTAO, `ReflectionQuality::Medium + ao_enabled` runs Prepass + `"GTAO"` without allocating SSR ping-pong/Hi-Z targets or running `"SSR"`, `RenderDebugView::AmbientOcclusion` renders deterministic grayscale occlusion on geometry while preserving sky, `@group(0)` stays `<= 2` SSBOs/stage with `0` storage textures, and disabling `ao_enabled` frees GTAO targets and restores exact unoccluded output

### Requirement: 3D-Only FXAA Post-AA Fallback When MSAA Is Disabled
`RenderEngine` SHALL support `fxaa_enabled` (default `false`), activating `fxaa_active = fxaa_enabled && msaa_samples == 1 && render_debug_view == Off`, lazily allocating native-res `fxaa_src_ldr` (`Rgba8Unorm`) only while active, writing sRGB 3D color with Rec.709 luma in `.a` into `fxaa_src_ldr`, running `fxaa.wgsl` into `scene_ldr` strictly before 2D HUD/UI inside `LdrPass`, aggregating `"FXAA"` in `PassProfiler`, and freeing `fxaa_src_ldr` when `msaa > 1` or disabled.

#### Scenario: FXAA smooths 1x MSAA diagonal 3D edges without blurring post-resolve 2D HUD/UI and stays inert at 4x MSAA
- **WHEN** an offscreen `RenderEngine` renders a high-contrast diagonal 3D edge and a crisp 1 px post-resolve 2D UI bar on `scene_ldr` at `msaa_samples = 1` with `fxaa_enabled = false` vs `true`, and then switches to `msaa_samples = 4` with `fxaa_enabled = true`
- **THEN** at `1×` MSAA with `fxaa_enabled = true`, diagonal 3D edge pixels exhibit smooth anti-aliased intermediate luminance values compared to `fxaa_enabled = false`, the post-resolve 1 px 2D UI bar stays pixel-sharp with zero blur, `"FXAA"` appears in `PassProfiler`, and at `4×` MSAA `fxaa_src_ldr` is freed and zero `"FXAA"` passes execute

### Requirement: Per-Pixel Atmospheric Height/Horizon Fog and Refractive Droplet Shading with Classic Parity
`RenderEngine` SHALL support `atmospheric_fog_enabled` (default `false`), encoding `POST_FLAG_ATMOS_FOG` (`1 << 2`) in `FrameUniforms.frame_flags.w` without growing `FrameUniforms` or adding bindings, evaluating per-pixel distance and altitude-attenuated fog (converging to full `fog_color` by `fog_end`, skipping `IS_SKY`/`is_rhw`, mirrored in `EnvProbe` and `ssr.wgsl`) plus `SURFACE_REFRACTIVE_GLASS` droplet shading in `scene_3d.wgsl` while preserving `Classic` parity when `false`.

#### Scenario: Atmospheric fog smoothly blends distance and elevation without sky seams or Classic regression
- **WHEN** an offscreen `RenderEngine` renders low-elevation (`z = 0`), high-elevation (`z = 320`) mid-range, far-horizon (`eye_dist >= fog_end`), `IS_SKY`, and `SURFACE_REFRACTIVE_GLASS` multi-stage quads under `fog_enable = true` with `atmospheric_fog_enabled = true` vs `false`
- **THEN** when `atmospheric_fog_enabled = true`, mid-range mountain geometry has less fog than valley geometry at equal distance while far-horizon mountain geometry still reaches full `fog_color` without pop-in or sky-seam tint, `IS_SKY` stays unaffected, `SURFACE_REFRACTIVE_GLASS` with Stage 1 `SelectArg1` (`2u`) modulates `t1.rgb` by `t0.rgb * 2.0` while Stage 1 `Modulate` (`4u`) room-lightmap glass remains unmodified, `@group(0)` keeps `<= 2` SSBOs/stage with `0` storage textures, and `atmospheric_fog_enabled = false` restores bit-identical retail vertex fog and `SelectArg1` glass

### Requirement: Soft Additive Volumetric Streetlamp Glow Cones in Rain and Fog
`openkor-render` SHALL provide a pure-Rust emitter for bounded, camera-aligned additive (`SrcAlpha / One`) volumetric light cones on nearby downward streetlamps (capped at `<= 16` lamps within `85 m`, requiring `Spot` direction `z < -0.25`, fading smoothly with distance, weather intensity, and near-camera proximity) plus optional near-camera fade on vehicle headlight cones with zero extra render passes.

#### Scenario: Rainy nighttime streetlamps emit bounded soft volumetric glow cones that exclude upward lights and fade near camera
- **WHEN** the streetlamp volumetric cone emitter is evaluated with 24 candidate lights (mixing downward spotlights, upward spotlights, and point lamps across `2..120 m`) under rainy night (`intensity = 0.85`) and clear dry day (`intensity = 0.0`) conditions
- **THEN** upward spotlights are excluded, at most 16 nearest eligible lamps within `85 m` emit deterministic additive vertices (sorted by distance then index), lamps beyond `85 m` or under clear dry weather emit zero vertices, and cones within `1.5..4.0 m` of the camera attenuate smoothly to prevent screen-filling flashes

### Requirement: Anti-Aliased Alpha-Blended 3-Strip 2D Line Rasterization in `UiRenderer`
`UiRenderer` SHALL enable alpha blending on all `UiDrawCmd::Line` batches (including opaque colors) and rasterize each segment as 3 parallel strips (solid core flanked by `1 px` outer fringes tapering alpha linearly to `0.0`) using the existing 2D pipeline with zero extra shaders, bind groups, or draw calls.

#### Scenario: Opaque diagonal 2D map road lines render with smooth anti-aliased fringes and finite vertex coverage
- **WHEN** `UiRenderer` draws an opaque (`a = 255`) diagonal `UiDrawCmd::Line` at thickness `1.25 px` onto an offscreen `RenderEngine` target alongside an axis-aligned rectangle outline
- **THEN** the line batch runs with alpha blending enabled, emits 18 vertices (3 strips: core + 2 feathered fringes) producing smooth intermediate edge alpha pixels along the diagonal, skips degenerate segments (`< 1e-4`), leaves `RectOutline` crisp, and adds `0` extra GPU pipelines or textures

### Requirement: Compact 32-Bit `Rgba8Unorm` Prepass, SSR-Only `cab_1x`, and Split Single-Mip Hi-Z Targets
`RenderEngine` SHALL allocate `PrepassTargets::normal_rough` (`1x` and MSAA) as 32-bit `Rgba8Unorm` (octahedral normals packed via `oct_encode * 0.5 + 0.5`, clear `(0.5, 0.5, 1.0, 0.0)`, unpacked via `nr.xy * 2.0 - 1.0`), allocate `cab_1x` strictly in `SsrTargets` (with `begin_cab_msaa_pass` preserving the active phase on `false`), split Hi-Z into single-mip `R32Float` `depth_hiz_0`/`depth_hiz_1`, and expose `estimated_target_vram_bytes()`.

#### Scenario: Compact Prepass, standalone GTAO VRAM savings, and split Hi-Z preserve SSR and GTAO accuracy
- **WHEN** an offscreen Desktop `RenderEngine` enables (a) standalone GTAO (`reflections = Medium`, `ao = true`, `4× MSAA`) and (b) full Desktop SSR (`reflections = High`, `ao = true`, `4× MSAA`), renders wet-road SSR, GTAO crevices, and `RenderDebugView::Normals`, and queries `estimated_target_vram_bytes()`
- **THEN** standalone GTAO allocates zero `cab_1x` or SSR/Hi-Z targets and uses 32-bit `Rgba8Unorm` `normal_rough` (50% smaller than `Rgba16Float`), `begin_cab_msaa_pass()` returns `false` without dropping `PostSsr1x` back to `Scene`, SSR builds `depth_hiz_0` and `depth_hiz_1` on separate single-mip textures with zero same-texture mip-blit hazards and `<= 2` SSBOs/stage / `0` storage textures, `Normals`, GTAO, and wet-road SSR reflections remain accurate, and `estimated_target_vram_bytes()` reflects exact allocated target memory

### Requirement: TBDR Render-Pass Fusion for SSR Composite, Cab Composite, and Consecutive `PostSsr1x` Passes
When `ExecuteSsr { run_composite: true }` or `CabMsaaPass { closed: true }` is immediately followed by `PostSsr1xPass` in `segments`, `RenderEngine` SHALL fuse the composite draw into the start of `PostSsr1xPass` using depth-compatible (`depth_write_enabled: false`, `Always`) pipelines, coalesce adjacent `PostSsr1xPass` segments with zero intervening segments (never crossing `CaptureGlassRefraction`), record `PassStoreStats::fused_composite_passes`, and preserve standalone fallbacks.

#### Scenario: SSR Composite and Cab Composite fuse cleanly into PostSsr1x without extra full-res HDR passes
- **WHEN** an offscreen Desktop `RenderEngine` (`4× MSAA`, `ReflectionQuality::High`) executes Prepass, Pass 5 opaque world, Pass 6 SSR (`run_composite = true`), Pass 7 `PostSsr1x` transparents, Pass 8 `CabMsaa`, and a trailing `PostSsr1x` top mirror (with clustered culling hoisted upfront), and in a second run calls `execute_ssr` with no following `PostSsr1x`
- **THEN** the live-shaped frame fuses both Pass 6b SSR composite and Pass 8 Cab composite into their following `PostSsr1x` passes (`last_flush_stats().fused_composite_passes == 2`) with zero extra full-res `scene_hdr` passes, `msaa_seed_blits == 0`, identical visual output on wet roads, transparents, cab, and top mirror, and the standalone `execute_ssr` test still executes Pass 6b cleanly with `fused_composite_passes == 0`

### Requirement: HiDPI-Aware Automatic 3D Render Scale Resolution in `RenderEngine`
`crates/openkor-render` SHALL provide `resolve_auto_render_scale(scene_w, scene_h)` (`<= 1920` → `1.00`, `1921..=2560` → `0.85`, `> 2560` → `0.67`) in `types.rs` and support `RenderConfig::auto_render_scale` (default `false`) plus `RenderEngine::set_auto_render_scale(bool) -> f32`, automatically recalculating internal 3D `hdr_size()` on initialization and `resize()` while keeping `scene_ldr`, UI, and explicit `set_render_scale(f32)` overrides exact.

#### Scenario: Auto render scale adapts internal HDR dimensions across 1080p, 1440p, and 4K Retina resizes
- **WHEN** an offscreen `RenderEngine` enables `set_auto_render_scale(true)` and resizes across `1920×1080`, `2560×1440`, and `3024×1964`, then calls explicit `set_render_scale(0.75)`
- **THEN** `render_scale()` resolves to `1.00` (`1920×1080`), `0.85` (`2176×1224`), and `0.67` (`2026×1316`) while `scene_size()` stays native, and calling `set_render_scale(0.75)` disables `auto_render_scale()` and locks `hdr_size()` to `75%` across subsequent resizes

### Requirement: Hardware GPU Instancing via `@group(2)` `objects` SSBO and `MaterialUniforms` Deduplication
`RenderEngine` SHALL provide `InstanceTransform`, `draw_3d_static_instanced`, `draw_3d_instanced`, `draw_shadow_3d_static_instanced`, and `uses_per_draw_lights` (`false` in Prepass and Clustered/ForwardHemi views), issuing single instanced draws over the existing `VERTEX` `objects` SSBO (`<= 2` SSBOs/stage, `0` storage textures, per-chunk staging), deduplicating consecutive `MaterialUniforms` + `@group(2)` binds across all 4 3D encoders, and reporting `PassStoreStats` draw/instance counters.

#### Scenario: Instanced static/dynamic 3D and shadow draws match un-instanced output with single GPU draw calls
- **WHEN** an offscreen `RenderEngine` renders 16 differently transformed and tinted quads via `draw_3d_static_instanced` and `draw_3d_instanced` (across `SceneHDR`, `Prepass`, `PostSsr1x`, `EnvProbe`, and `ShadowCSM` via `draw_shadow_3d_static_instanced`) and renders the same 16 quads via individual single-instance calls, plus a synthetic batch exceeding one staging chunk
- **THEN** RGBA8 readbacks and shadow occlusion match the un-instanced renders cleanly, `last_flush_stats().instanced_draw_calls_3d >= 1` and `instances_drawn_3d >= 16` with far fewer `draw_calls_3d` than 16, consecutive identical-material draws reuse `mat_uniforms` without redundant `@group(2)` binds (resetting cleanly on `Clear*` and `Draw*2D`), and multi-chunk instanced draws render every instance without validation errors or orphaned shadow passes

### Requirement: Deterministic Multi-Frame Static Instancing and Dynamic Batch Consolidation in `SceneSubmitter`
`SceneSubmitter` SHALL provide `submit_compiled_frames_masked` and `submit_compiled_shadow_frames`, deterministically instancing identical static meshes (`BTreeMap` + first-seen order, exhaustive `Draw3DGroupKey`/`ShadowGroupKey`, `draw_3d_instanced` on fallback) and merging matching dynamic `TriangleList` batches across Pass 0 Z-writers and Shadows (preserving Prepass depth-equal), while keeping exact order on `!z_write_enable` Pass 0, Pass 1, and Pass 2.

#### Scenario: Repeated static props and dynamic procedural trees consolidate cleanly across color and shadow passes while order-sensitive passes stay exact
- **WHEN** `SceneSubmitter` submits multi-room frames containing repeated `StaticMeshKey` streetlamps/signs (with distinct transforms and tints), multiple `Dynamic` `TriangleList` procedural trees sharing a texture, `!z_write_enable` Pass 0 decals, and overlapping `SrcAlpha/InvSrcAlpha` Pass 1 / `!z_enable` Pass 2 quads (across Prepass, color passes, and `submit_compiled_shadow_frames`, plus `force_dynamic_static_meshes`)
- **THEN** repeated static props submit as single `draw_3d_static_instanced` / `draw_shadow_3d_static_instanced` calls (`stats.instanced_batches >= 1`, `stats.total_instances > stats.instanced_batches`), matching dynamic trees consolidate across both color and shadow passes (`stats.dynamic_batches_merged > 0`) with bit-equivalent visuals and zero Prepass/Pass-5 depth-equal dropouts, `!z_write_enable` Pass 0 decals and Pass 1/Pass 2 overlays never reorder, `force_dynamic_static_meshes` stays pixel-identical, and repeated runs produce deterministic identical draw order and pixels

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

### Requirement: Loose Albedo `.png` Cluster Texture Overrides in `SceneAssetBank`
`SceneAssetBank` SHALL probe `Vfs` for optional loose `{stem}.png` albedo overrides across all mounted clusters (skipping `bumpcoord`/`V8U8` and dynamic `glass*.txr` slots) when enabled, preserving `has_color_key` cutouts and safe mipmap rules, applying sRGB upload + edge dilation, falling back on corrupt PNGs, bypassing in `Classic`, and evicting both overridden and newly-shadowed retail GPU slots on reload or `Classic ↔ Modern` switches.

#### Scenario: Loose PNG overrides retail albedo across Modern, Classic switches, color-key cutouts, and live hot reload
- **WHEN** `SceneAssetBank` caches retail textures in `Classic` (`allow_loose_albedo = false`), switches to Modern (`true`) with a valid loose `{stem}.png`, a color-keyed cutout `{stem}.png`, a `bumpcoord` slot, and a corrupt `.png`, and later adds a new loose `.png` and invokes `reload_materials_and_pbr`
- **THEN** switching `Classic → Modern` evicts newly-shadowed retail slots so valid loose PNGs render with sRGB edge-dilated RGBA8, color-keyed overrides retain `has_color_key = true` (`alpha_test > 0.5`, mipmaps suppressed), `bumpcoord` and dynamic `glass*.txr` slots stay untouched, corrupt PNGs warn and fall back to retail `.txr`, hot reload picks up newly added loose PNGs, and switching back to `Classic` / unloading frees overridden GPU textures with zero leaks

### Requirement: Offscreen `ForwardHemi` 3D RTT Side-Mirror Targets in `RenderEngine`
`RenderEngine` SHALL manage two lazily-allocated offscreen `ForwardHemi` side-mirror RTT slots (`Left`, `Right`) with adaptive portrait/landscape resolution (`128×256` Android/Low, `256×512` Desktop Med/High/Custom, `384×768` Ultra), full isolation from main-pass state/counters, `ResolveLinearOnly` resolution into `Rgba8UnormSrgb` `TextureId`s strictly before main `SceneHDR` opens, sRGB `.msk` upload, and clean teardown on `Classic` or `suspend_surface()`.

#### Scenario: Offscreen mirror RTT pass renders in ForwardHemi, resolves cleanly, and preserves single-pass MSAA
- **WHEN** `RenderEngine` executes `begin_side_mirror_pass(Left, size)` under `ForwardHemi` (`cull = 2` mirrored projection) -> 3D draw -> `end_side_mirror_pass()`, renders a main 4x MSAA `SceneHDR` pass sampling `side_mirror_texture_id(Left)` alongside an sRGB-uploaded `.msk` bezel, and later calls `clear_side_mirror_targets()`
- **THEN** the offscreen mirror target renders and resolves via `ResolveLinearOnly` into a valid registered `Rgba8UnormSrgb` `TextureId` without clobbering `primary_view_proj`, `hdr_dirty`, or `stats.scene_passes`, the main `SceneHDR` pass remains unbroken (`scene_passes == 1`), `enqueue_warmup_pipelines` warms 1× `cull = 2` mirror PSOs idempotently, and `clear_side_mirror_targets()` destroys all mirror GPU resources cleanly

### Requirement: Modular 3D `.glb` Cabin Bank, Animation, Lighting, and Hot Reload
`crates/openkor-render` SHALL provide `Cabin3dBank` loading `cabins/<Prefix>/cabin.glb` and `cabin.ini` (`schema_version = 1`, `#![forbid(unsafe_code)]`), swizzling glTF `(G, B)` → `(R, G)` roughness/metallic maps, animating 3D pivots (`rest_col * R_col`), binding `Glass` (`SelectArg2` alpha + normalized `uv1`) and `MirrorGlassL/R`, toggling `Hood*`/`Prop_*`/`Indicator_*`, scaling backlighting (clearing `PBR_MAP_EMISSIVE` when off), and supporting leak-free hot reload.

#### Scenario: 3D GLB cabin renders with depth testing, 3 wipers, RTT mirrors, backlighting, conditional nodes, and hot reload
- **WHEN** `Cabin3dBank` loads a `cabins/Zil/cabin.glb` + `cabin.ini` containing opaque/cutout/blend meshes (including textureless `baseColorFactor`, `emissiveFactor`-only, and `det < 0` mirrored nodes), `Wheel`, `Speed`/`Tacho`/`Fuel`, 3 wipers (`Wiper0..2`), 3-sector `Glass` (with and without `TEXCOORD_1`), `MirrorGlassL`/`MirrorGlassR`, `Indicator_Handbrake`, and `Prop_Radar`, renders across daytime/nighttime/rain/STO states under `ForwardHemi` and Desktop `CabMsaa`, and reloads after a file edit
- **THEN** opaque geometry writes Reversed-Z depth via `CompareFunc::LessEqual`, glTF `(G, B)` roughness/metallic maps swizzle cleanly to `(R, G)`, textureless PBR materials keep Stage 0 active, all 3 wipers and `Wheel`/needles rotate around their authored 3D pivots, `Glass` preserves raindrop alpha via Stage 1 `SelectArg2` and normalized `uv1`, `MirrorGlassL/R` sample live RTT textures, `Indicator_Handbrake` glows with Bloom off, `Prop_Radar` toggles on `radar_installed`, backlight-off clears `PBR_MAP_EMISSIVE`, `enqueue_warmup_pipelines` warms `.glb` cabin PSOs, and reload/`unload_all` destroy all old GPU resources with zero leaks

### Requirement: Per-Pass Emissive Gain Override in `SceneSubmitter`
`FrameRenderParams` SHALL expose an optional `emissive_gain_override: Option<f32>` (default `None`) applied by `SceneSubmitter` to submitted batches carrying `PBR_MAP_EMISSIVE`: leaving `None` unchanged, clearing `PBR_MAP_EMISSIVE` cleanly when `Some(g)` with `g <= 1e-4`, and clamping `semantic_material.emissive_gain` to `1e-3..=8.0` when `g > 1e-4` with zero extra GPU pipelines, shaders, or SSBOs.

#### Scenario: Sidecar emissive map is suppressed at zero gain and scaled cleanly when enabled
- **WHEN** `SceneSubmitter` submits a compiled 3D batch whose cluster texture has an uploaded `*_emissive.png` sidecar under `emissive_gain_override = Some(0.0)`, `Some(1.4)`, and `None` onto an offscreen `RenderEngine` in Modern mode (and again in `Classic`)
- **THEN** `Some(0.0)` clears `PBR_MAP_EMISSIVE` so the unlit dark surface shows zero emissive glow, `Some(1.4)` illuminates only the emissive mask texels cleanly above the unlit baseline, `None` preserves default sidecar emissive behavior, `Classic` bypasses sidecar maps altogether, and repeated renders stay byte-identical

### Requirement: Read-Only Curved Cylindrical Rain-Glass Mesh Builder with Live Refraction UVs
`crates/openkor-render` SHALL provide a pure-Rust `#![forbid(unsafe_code)]` curved rain-glass builder that projects a 4-vertex retail `CABINES.B3D` `Glass` quad onto a `32×8` cylinder at `cab_radius * 1.02`, restores degenerate zero-`front` `Mat3x4` row 1 (`front = up.cross(right).normalized()`) without mutating `&SceneGraph`, preserves `uv0` droplets, and evaluates per-frame `env_kind == 3` refraction `uv1` from `cab_view_mat * proj_mat`.

#### Scenario: Degenerate retail GlassSpace quad projects onto a 32×8 cylinder with valid dynamic refraction UVs
- **WHEN** the curved rain-glass builder receives a retail 4-vertex `Glass` quad, a degenerate `Mat3x4` with zero row 1 (`m[3..6] == [0, 0, 0]`, as in `ZilGlassSpace`/`DafGlassSpace`/`GazelGlassSpace`), `cab_radius = 1.750`, and a live `cab_view_mat * proj_mat`
- **THEN** the builder recovers a right-handed `front` row (`det > 0`), emits 297 finite vertices (`33×9`) and 1536 indices (`32×8×2` triangles) with cab-space horizontal radii `1.750 * 1.02 ± 1e-4`, preserves `uv0` monotonically across `[u0..u1, v0..v1]`, populates `uv1` via `env_kind == 3` refraction (`u1 = p.x / 7 + 0.5`, `v1 = 0.6 - p.z * 0.25`, non-constant `v1`), and returns `None` cleanly on invalid inputs without panicking

### Requirement: Optional `[MIRROR_L]` and `[MIRROR_R]` Overrides in `CubeMapCabinManifest`
`CubeMapCabinManifest` (`COMMON/cabs/<Prefix>/cabin_cube.ini`, keeping `schema_version = 1` backward-compatible) SHALL parse optional `[MIRROR_L]` and `[MIRROR_R]` sections (`enabled`, `yaw_deg` `+right`/`-left`, `pitch_deg` `+up`/`-down`, `width`/`height` in meters at `1.0 m` reference distance, `tilt_deg` positive = inward toe-in) via `openkor-formats::ini`, clamping finite floats, defaulting `enabled = true`, and exposing active overrides read-only on `CubeMapCabinBank`.

#### Scenario: Manifest parses optional mirror sections, preserves backward compatibility, and rejects invalid floats safely
- **WHEN** `CubeMapCabinManifest::parse` parses (1) an existing `schema_version = 1` `cabin_cube.ini` with no mirror sections (or an empty `[MIRROR_L]` section containing none of the 6 keys), (2) a manifest with `[MIRROR_L]` (`yaw_deg`, `pitch_deg`, `width`, `height`, `tilt_deg`, omitting `enabled`) and `[MIRROR_R]` (`enabled = 0`), and (3) a manifest with out-of-range or non-numeric optional float keys
- **THEN** (1) returns `mirror_left = None` and `mirror_right = None` with zero error, (2) returns exact clamped `CubeMapMirrorOverride` values with `enabled = true` for left and `enabled = false` for right while `CubeMapCabinBank::active_mirror_override` exposes them read-only and updates them on `Ctrl+F5` / auto-reload, and (3) clamps out-of-range finite floats (`yaw_deg` `[-170, 170]`, `pitch_deg` `[-60, 60]`, `width` `[0.04, 0.60]`, `height` `[0.04, 0.80]`, `tilt_deg` `[-60, 60]`) and safely ignores non-finite/malformed keys without failing cabin load

### Requirement: Overlap-Safe GPU Pass Interval Union, Wall-Clock Span, and Resource Telemetry
`PassProfiler` SHALL retain raw GPU `[start_tick, end_tick]` `u64` tick intervals across multi-flush frames, merge overlapping intervals in exact ticks before converting relative deltas via `timestamp_period_ns` into union GPU duration, wall-clock span, overlap ratio, and timeline spans, publish completed-frame snapshots on `mark_frame_complete()` while keeping per-flush `last_timings()`, and expose `RenderResourceStats` plus target-preserving pass-bypass predicates on `RenderEngine`.

#### Scenario: Overlapping sub-passes merge into union GPU duration bounded by GPU wall-clock span
- **WHEN** `PassProfiler` aggregates overlapping GPU tick intervals under one label (e.g., `"SSR"` sub-passes `[100, 400]` and `[250, 500]` at a high `u64` counter base) alongside `[450, 700]` across two flushes of one frame, and `RenderEngine` toggles transient pass bypasses (`disable_gtao`, `disable_ssr`, `disable_bloom`, `disable_fxaa`)
- **THEN** merged `"SSR"` GPU duration equals exact union (`400` ticks, not `550`), frame GPU wall-clock equals `600` ticks without `f64` mantissa loss or `u64` overflow, `completed_frame_timings()` and accumulated `RenderResourceStats` retain all flushes on `mark_frame_complete()` while `last_pass_timings()` still updates per flush for offscreen tests, and transient pass bypasses skip pass execution/flags with safe `1×1` fallbacks without freeing user targets

### Requirement: Single-Submit Fused Swapchain Present, Static Blit Uniforms, Mailbox Selection, and Acquire Timing
`RenderEngine` SHALL select `PresentMode::Mailbox` when `!vsync` and supported by the surface (falling back to `AutoNoVsync`, preserving `AutoVsync` when `vsync`), pre-allocate static present-blit uniform slots in `identity_blit_ub`, fuse the final swapchain blit pass into the single end-of-frame `CommandEncoder` (one `queue.submit` per windowed frame, caching `present_pipeline` before acquire and reconfiguring `Suboptimal` strictly after `queue.present`), and expose `last_present_acquire_ms()`.

#### Scenario: Present mode selection prefers Mailbox when uncapped and single-submit present preserves Suboptimal/Timeout safety
- **WHEN** `select_present_mode` evaluates surface capabilities with and without `PresentMode::Mailbox` for `vsync = false` vs `true`, and `RenderEngine::present()` runs in windowed (including `Suboptimal` / `Timeout` / `Occluded`) and offscreen modes
- **THEN** `vsync = true` selects `AutoVsync`, `vsync = false` selects `Mailbox` when supported and `AutoNoVsync` otherwise (both on init and runtime `set_vsync`), windowed `present()` encodes frame passes plus swapchain blit in one `queue.submit` using static `identity_blit_ub` offsets with zero per-frame uniform writes, `Suboptimal` reconfigures strictly after `queue.present(frame)`, `Timeout`/`Occluded` still flush pending frame ops cleanly, and `last_present_acquire_ms()` reports finite non-negative swapchain acquire time (`0.0` offscreen)

### Requirement: Dry-Frame Unbroken-MSAA Execution Predicates Without Target Reallocation
`RenderEngine` SHALL expose `effective_ssr_frame_active()`, `effective_prepass_frame_active()`, and `finish_prepass_frame_without_ssr()` (clearing prepass/AO readiness without closing MSAA `ScenePass`), reset `ssr_history_valid = false` inside `set_surface_wetness()` whenever `wetness <= 0.001`, and keep target allocation bound to `desktop_ssr_active()` / `desktop_prepass_active()`.

#### Scenario: Dry-to-wet and wet-to-dry transitions toggle SSR execution without reallocating GPU targets or ghosting
- **WHEN** a Desktop `RenderEngine` with `ReflectionQuality::High` renders a dry frame (`wetness = 0.0`, `debug = Off`), transitions to a wet frame (`wetness = 0.9`), returns to dry (`wetness = 0.0`, skipping both Prepass and SSR), transitions back to wet (`wetness = 0.9`), and later enables `RenderDebugView::Normals` or `SSRConfidence` while dry
- **THEN** `effective_ssr_frame_active()` is `false` on the dry `Off` frame and `true` on wet frames and dry `Normals`/`SSRConfidence` frames, `has_ssr_targets()` and `estimated_target_vram_bytes()` remain unchanged across every dry/wet transition, and `set_surface_wetness(0.0, ..)` resets `ssr_history_valid = false` even when AO is off so subsequent wet frames start without stale reprojection ghosting

### Requirement: Tiled Multi-View Render Debug Modes, HDR Overexposure, and SSR-Only Isolation
`RenderEngine` SHALL extend `RenderDebugView` with `Overexposure` (`10`, pre-tonemap HDR peak heatmap in Pass 9 `resolve_post.wgsl`), support a `u32` `RenderDebugMask` selecting up to `4` views (`1` fullscreen, `2` `2×1`, `3..=4` `2×2`) across `scene_3d`, `ssr`, `ssr_composite`, `resolve_post`, and `spot_atlas_preview` in one pass, keep Pass 5 emissive gain active for `Overexposure` while suppressing Bloom blur, and honor `DevRenderPassBypass::ssr_only` even when `render_debug_mask == 0`.

#### Scenario: Tiled multi-view, Overexposure, and SSR-only render deterministically in one pass
- **WHEN** an offscreen `RenderEngine` renders with `RenderDebugView::Overexposure` on emissive/HDR values spanning `0.5..10.0`, with a `2`-tile and `4`-tile `RenderDebugMask` (including `ShadowAtlas`, `Overexposure`, and wet SSR tiles), and with `DevRenderPassBypass::ssr_only = true` at `render_debug_mask == 0`
- **THEN** `Overexposure` maps linear HDR peaks to grayscale/yellow/orange/red/violet bands with zero `queue.write_buffer` on normal frames, wet SSR tiles composite cleanly inside `Overexposure` and empty 4th quadrants, `ssr_only` zeros EnvProbe fallback on misses even when `render_debug_mask == 0`, and `<= 2` SSBOs/stage + `0` storage textures are preserved.

### Requirement: Analytical Clustered Light Overflow Telemetry and Saturated Heatmap Highlight
`openkor-render` SHALL provide a deterministic, zero-readback `compute_cluster_light_stats` helper mirroring `light_cull.wgsl` (`16×8×24`, `63` lights/cluster) that returns `ClusterLightStats` (`active_clusters`, `total_assignments`, `peak_lights_per_cluster`, `overflow_clusters`, `dropped_assignments`) and per-light `cluster_hits`, while `LightClusterHeatmap` in `scene_3d.wgsl` SHALL highlight saturated clusters (`>= 63`) in distinct magenta.

#### Scenario: Analytical cluster stats detect saturation and match frustum bounds
- **WHEN** `compute_cluster_light_stats` evaluates a view with `0` lights, with sparse point/spot lights, and with `70` overlapping point lights inside one cluster, and `scene_3d.wgsl` renders `LightClusterHeatmap`
- **THEN** `0` lights yields all-zero stats, sparse lights report exact `active_clusters`/`cluster_hits` with `overflow_clusters == 0`, `70` overlapping lights reports `peak_lights_per_cluster >= 63`, `overflow_clusters > 0`, and `dropped_assignments > 0`, and saturated heatmap pixels render magenta.

### Requirement: Magenta Diagnostic Clear Mode and Color-Clear Counter
`RenderEngine` SHALL expose `set_magenta_clear_mode(bool)` (default `false`) and `PassStoreStats::color_clears` (counting main HDR/LDR color clears only, excluding `ResolveHdrToLdr`'s overwrite clear), overriding only main HDR/LDR color clears (never `EnvProbe`, `SideMirror`, or `CabMsaa`) to `#FF00FF` and suppressing Bloom and FXAA while enabled so undrawn pixels resolve cleanly without color bleed.

#### Scenario: Magenta clear mode exposes undrawn pixels and counts color clears cleanly
- **WHEN** an offscreen `RenderEngine` with Bloom and FXAA enabled turns on `set_magenta_clear_mode(true)` and draws a partial quad leaving half the viewport untouched, then turns it off on the next frame
- **THEN** untouched pixels read back as unbled vivid magenta (`R >= 250, G <= 5, B >= 250`), covered pixels match normal shading without magenta bloom halo, `last_flush_stats().color_clears >= 1`, and disabling the mode restores normal clearing, Bloom, and FXAA immediately.

### Requirement: GPU-Resident Modular Exterior 3D Vehicle Bank (`Vehicle3dBank`)
`crates/openkor-render` SHALL provide `Vehicle3dBank` (`#![forbid(unsafe_code)]`) loading `vehicles/<id>/exterior.glb` into per-vehicle GPU `StaticBufferId` slabs with shared glTF PBR swizzling and `COLOR_0 * baseColorFactor` baking, hub-normalized `Wheel0..5` animation (preserving retail override hub deltas), optional `Cab` suspension rock (`rock_x`/`rock_y`), `CabPaint` tinting, emissive `Light_Head`/`Tail`/`Brake`/`Reverse`, optional `Damage*` toggles, and leak-free unload/hot reload.

#### Scenario: Exterior 3D vehicle animates wheels, cab rock, lights, paint, and hot-reloads cleanly
- **WHEN** `Vehicle3dBank` loads `exterior.glb` for an added vehicle and a retail override, evaluates live `wheel_mats`, `rock_x`/`rock_y`, `paint_rgb`, light flags, and damage slots, and executes `reload_all` and `unload_all`
- **THEN** each `Wheel0..5` spins/steers around its hub center without double-translation or wobble, `Cab` rocks cleanly while wheels stay grounded, failed reloads retain prior GPU slabs, and `unload_all` destroys all owned buffers and textures

### Requirement: Transparent Exterior Glass (`Glass_Ext`) Ordered Across Prepass, Main Opaque, and `PostSsr1x`
`Vehicle3dBank` SHALL submit opaque exterior hull and wheel meshes to CSM/Spot Shadows, draw opaque hull plus `ExteriorInterior` (`LOD1`) in Pass 3 `Prepass` and Pass 5 `MainOpaque` (`LessEqual`, suppressing `ExteriorInterior` for 1st-person player cab), draw translucent `Glass_Ext` afterward in Pass 7 `PostSsr1x` (or post-opaque, Mirrors, `EnvProbe`), key `Cabin3dBank` by `(vehicle_id, fallback_prefix)`, and support `UiRenderer` `VfsPng` caching/eviction.

#### Scenario: Transparent exterior glass reveals interior cleanly under Desktop SSR, Shadows, and Mirrors
- **WHEN** a modular vehicle with `ExteriorInterior` and translucent `Glass_Ext` renders under Desktop Prepass + SSR, Shadows, and Mirrors
- **THEN** Pass 3 `Prepass` writes opaque hull and `ExteriorInterior` depth, CSM/Spot Shadows cast from the opaque hull, Pass 7 `PostSsr1x` blends `Glass_Ext` cleanly over `ExteriorInterior`, mirror culling flips accurately on `mirror_parity`, and `Cabin3dBank` switches between a mod truck and its retail `inherit` without cache collisions

### Requirement: Pure-Rust `CubeMapCabinBank` for Retail Interior Cabins (`COMMON/cabs/<Prefix>/`)
`crates/openkor-render` SHALL provide a `#![forbid(unsafe_code)]` `CubeMapCabinBank` loading 1–6 standard 90°×90° CubeMap faces (`front`..`bottom`) plus optional PBR sidecars and `cabin_cube.ini` via `Vfs`, supporting heterogeneous face sizes, alpha-weighted mipmaps, half-texel-inset `Clamp` quads under `ForwardHemi`/`CabMsaa`, dynamic backlight gating, and leak-free hot reload.

#### Scenario: Heterogeneous 4-face and 6-face CubeMap cabins render seamlessly under ForwardHemi/CabMsaa with backlight gating and leak-free reload
- **WHEN** `CubeMapCabinBank` loads `COMMON/cabs/Zil/` containing `front.png` (cutout RGBA + `_normal.png` + `_emissive.png`), `left.png`, `right.png`, `top.png`, and `cabin_cube.ini`, renders across daytime (`backlight = 0.0`) and nighttime (`backlight = 1.0`) under `ForwardHemi` and `CabMsaa`, updates `front.png` with a newer `(size, mtime_nanos)` and invokes `has_changed_on_disk` / `reload_active` (including a mid-write corrupt PNG attempt), and later calls `unload_all`
- **THEN** only present faces allocate GPU textures (absent `bottom`/`back` allocate zero textures, and oversized faces clamp to `adapter_info().max_texture_dimension_2d`), cutout faces render via Porter-Duff Over alpha blending with alpha-weighted mipmaps and half-texel-inset `TexAddress::Clamp` UVs (`0.5/W..1-0.5/W`) using zero new WGSL shaders or SSBOs, daytime clears `PBR_MAP_EMISSIVE` cleanly while nighttime illuminates `front_emissive.png`, `has_changed_on_disk` detects edits/additions/deletions (safe no-op when `mtime_nanos == 0`), `reload_active` swaps updated textures atomically without leaking prior GPU handles (retaining previous textures on corrupt mid-write PNG), unsupported `schema_version` warns and fails cleanly, `enqueue_warmup_tasks` warms opaque PBR `z_write=false` CubeMap PSOs, and `unload_all` destroys all GPU textures with zero leaks
