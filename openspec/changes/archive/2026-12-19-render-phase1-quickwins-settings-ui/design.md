# Design: Phase 1 — Quick Wins, `openkor.ini` & Graphics Settings Menu

## Context

See `proposal.md` for motivation and scope.

Phase 0 (`8aae918`) established `Depth32Float` Reversed-Z (`1.0` near, `0.0` far) and split `RenderEngine` targets into `scene_hdr` (`Rgba16Float`, optional MSAA) + `scene_depth` and `scene_ldr` (`Rgba8Unorm`, `1×`) connected by `resolve_hdr_to_ldr()`. Currently:
- `scene_hdr` and `scene_ldr` always share the exact same `(scene_width, scene_height)` dimensions (`crates/openkor-render/src/engine/mod.rs`).
- `openkor-scene::visibility` (`LodConfig`, `select_lod_slot`, `select_volume_lod`) always applies retail distance/volume LOD reduction (`crates/openkor-scene/src/visibility.rs:588-770`).
- `LiveWorldRenderer::render` computes `main_far_z = 600.0 + dtl_frac * 1600.0` (`600..2200 m`) and passes `engine.scene_size()` for both 3D world and HUD/mirror coordinates (`crates/openkor-app/src/live_game/renderer/{mod,passes}.rs`).
- All OpenKOR user preferences (`vsync`, `max_fps`, `render_interpolation`, `msaa`, `hud_top_gap`, `hud_scale_pct`, `touch_steer_mode`, `touch_safe_inset`) are stored inside `dev_menu.ini` `[DEBUG]` (`crates/openkor-ui/src/dev_menu.rs:278-412`), and the only retail graphics UI is Main Menu `GraphicsOptions` (`g\backGrafOpt.txr`, strictly tied to `TRUCK.INI` `video`/`grf`/`dtl`).

## Goals / Non-Goals

**Goals:**
- Add `LodConfig::no_lod` in `openkor-scene` (preserving wheels/bumpers/lights/props on distant objects without mutating `SceneGraph` or breaking named trigger volumes) and `draw_distance_scale` (`1.0..=2.0`) in `LiveWorldRenderer`.
- Decouple `scene_hdr`/`scene_hdr_msaa`/`scene_depth` internal resolution `(hdr_w, hdr_h)` from native `scene_ldr` `(scene_w, scene_h)` via `render_scale` (`0.50..=1.50`), keeping in-world 2D, side mirrors, top mirror, HUD, `GrabbedScene`, and `F6` PNG readbacks aligned.
- Separate OpenKOR user preferences into `openkor.ini` (parsed/written via `openkor-formats::ini` + `openkor-vfs`, one-time non-destructive migration from `dev_menu.ini`, CLI overrides never clobbered) while keeping `TRUCK.INI` strictly retail-only and `dev_menu.ini` strictly debug-only.
- Ship a pure-Rust, 4-input (keyboard/mouse/gamepad/Android touch) `UiScreen::OpenKorGraphics` settings menu reachable from Main Menu `GraphicsOptions` and in-game `EscMenu`/`MpEscMenu` with zero new retail `.msk` assets.

**Non-Goals:**
- Linear HDR shading, sRGB texture uploads, `ResolveLinear` tone mapping, `SemanticMaterial`, or modular WGSL (**Phase 2**).
- Dynamic shadows, clustered lighting, reflections/SSR, bloom, or GTAO (**Phases 3–7**).
- Adding `serde`/`toml` dependencies or altering `.pl1`/`.tr`/`TRUCK.INI` formats.

## Decisions

### 1. `No LOD` & Draw Distance Scaling (`openkor-scene` + `LiveWorldRenderer`)
- **Decision**: Add `pub no_lod: bool` (default `false`) to `LodConfig` in `crates/openkor-scene/src/visibility.rs`.
  - In `select_lod_slot(...)`: when `cfg.no_lod` is true and `n > 0`:
    - For `mode == 1`, preserve the existing behind-camera / NaN guard `if le_or_nan(f64::from(dist) + q, 1.0) { return None; }` (since `SceneNodeKind::Lod` does not run `view_sphere_clip`), then return `Some(LodSelection { primary_slot: n - 1, primary_alpha: 255, fade_neighbor: None })`.
    - For `mode == 0` and other modes, return `Some(LodSelection { primary_slot: 0, primary_alpha: 255, fade_neighbor: None })`.
  - Unify `pub fn select_volume_lod` to take `cfg: LodConfig` (replacing `hidpi_drawable_height: Option<u32>`, matching `select_lod_slot` cleanly across `visibility.rs:1497` and `tests/scene_parity.rs:577,588`). When `cfg.no_lod && is_unnamed && has_slot0_children && matches!(shape, SceneShape::SphereInside { .. })`, return slot `0` directly. Named volumes (`!is_unnamed`, e.g. room triggers/tunnels) and non-sphere volumes (`Cylinder`/`Box`/`Plane`) remain untouched.
  - In `LiveWorldRenderer`: add `pub no_lod: bool` (default `false`) and `pub draw_distance_scale: f32` (clamped `1.0..=2.0`, default `1.0`). Compute:
    - `main_far_z = (600.0 + dtl_frac * 1600.0) * f64::from(self.draw_distance_scale)` (`600..2200 m` at `1.0x`, up to `4400 m` at `2.0x`), and update `select_live_roots` (`renderer/mod.rs:1808`) from hardcoded `surface_dist <= 2200.0` to `surface_dist <= far_z.max(2200.0)` so Free Cam rooms beyond `2200 m` are not clipped when `draw_distance_scale > 1.0`.
    - Derive a single `scaled_fog_scope` from `weather_out.fog_scope`: at `draw_distance_scale <= 1.0`, keep `weather_out.fog_scope` bit-identical; at `> 1.0`, multiply `fog_start` and `fog_end` by `f64::from(self.draw_distance_scale)` and pass `scaled_fog_scope` consistently to `main_cam`, `TerrainRenderer` / `MarineRenderer` (`emit_ctx`), and `Pass 4.5` FallingTree (leaving interior room `EnvFog` overrides untouched).
    - In `render_mirror_subview` (`renderer/mod.rs:616-626`), propagate `self.no_lod` so distant vehicles in mirrors also keep wheels/detail, while keeping `mirror_far_z = weather_out.fog_scope.fog_end.max(450.0)` unscaled (capping mirror cost on mobile TBDR GPUs).
    - Keep `LodConfig::hidpi_drawable_height: Some(native_h)` anchored to native display height `native_h` rather than scaled `hdr_h` so lowering Render Scale (`0.50` on Android) does not silently degrade LOD distances.
- **Alternative Considered**: Multiplying `LodConfig::hidpi_drawable_height` by `1000` to simulate No LOD — rejected because `mode == 1` overflows/clamps unpredictably and `select_volume_lod` only boosts `SphereInside` proportionally rather than unconditionally preserving detail across `4400 m`.

### 2. Decoupled 3D Render Scale (`0.50..=1.50`) in `openkor-render` & `openkor-app`
- **Decision**:
  - Add `pub render_scale: f32` (default `1.0`, normalized via `sanitize_render_scale(s)` -> `if s.is_finite() { s.clamp(0.50, 1.50) } else { 1.0 }`) to `RenderConfig` (dropping `Eq` while retaining `PartialEq`, updating direct struct literals accordingly), and track `hdr_width: u32`, `hdr_height: u32`, `render_scale: f32` on `RenderEngine` alongside native `scene_width`, `scene_height`.
  - Compute `(hdr_w, hdr_h) = ((scene_w as f32 * scale).round() as u32).clamp(1, max_dim)` (same for height). At `scale == 1.0`, `(hdr_w, hdr_h) == (scene_w, scene_h)` exactly.
  - Split `create_scene_targets` into `create_hdr_targets(device, hdr_w, hdr_h, msaa_samples)` (`scene_hdr`, `scene_hdr_msaa`, `scene_depth`) and `create_ldr_target(device, scene_w, scene_h)` (`scene_ldr`).
  - Expose:
    - `scene_size(&self) -> (u32, u32)`: native LDR/UI/output dimensions (unchanged contract for UI, HUD, `GrabbedScene`, `F6` PNG).
    - `hdr_size(&self) -> (u32, u32)`: internal 3D HDR dimensions.
    - `render_scale(&self) -> f32` and `set_render_scale(&mut self, scale: f32) -> f32`: updates `self.render_scale`, and if `(new_hdr_w, new_hdr_h) != (self.hdr_width, self.hdr_height)`, flushes, reallocates ONLY HDR + depth targets + `scene_hdr_blit_bg`, clears HDR + depth (`0.0` Reversed-Z far), flushes, and explicitly resets **`self.hdr_dirty = false`** (since `clear()` sets `hdr_dirty = true` and `flush()` does not clear it!), leaving `scene_ldr`, `GrabbedScene`, textures, static slabs, and pipelines untouched.
    - `active_2d_target_size(&self) -> (u32, u32)`: returns `self.hdr_size()` if `self.hdr_dirty`, else `self.scene_size()`.
  - **Exhaustive coordinate-space audit inside `RenderEngine`**:
    - **Must use `(self.hdr_width, self.hdr_height)`**: `init_common` HDR targets, `resize` HDR targets (updating `(self.hdr_width, self.hdr_height)` **before** calling `self.clear(...)` so `ClearFull` uses the new HDR dimensions), `set_msaa_samples` (`scene_hdr_msaa` + `scene_depth` allocation — prevents `wgpu` attachment mismatch panic when toggling MSAA at `render_scale != 1.0`!), `clear`, `draw_3d`, `draw_3d_static`, `draw_2d_quads_scissored` via `self.active_2d_target_size()` (clamping both `desc.output_box` and `scissor` against the active target!), `flush_internal` `full_rect` (for depth-clear promotion), `encode_msaa_seed_pass`, `encode_scene_pass` (`ClearSubRect`).
    - **Must remain `(self.scene_width, self.scene_height)`**: `init_common`/`resize` LDR target, `present_2d`, `overlay_draw_triangles`, `SnapshotScene`, `ResolveHdrToLdr`, `DrawOverlay`, `snapshot_scene`, `readback`, `readback_downsampled`.
    - `ResolveHdrToLdr` already blits `scene_hdr_blit_bg` (`FilterMode::Linear`) into `scene_ldr_view` with viewport `(0, 0, scene_width, scene_height)` — providing single-pass hardware linear up/downscaling with zero extra passes.
  - **Coordinate-space discipline in `UiRenderer` & `LiveWorldRenderer`**:
    - **`UiRenderer::submit` (`ui_renderer.rs:739-746`)**: execute `if dl.clear_black { engine.clear_ldr([0.0, 0.0, 0.0, 1.0]); }` **strictly BEFORE** reading `let (sw, sh) = engine.active_2d_target_size();`! Otherwise `dl.clear_black == true && engine.hdr_dirty == true` would size `output_box` to `hdr_size()` and then draw onto `scene_ldr` (`scene_size()`).
    - `LiveWorldRenderer::render` reads BOTH `let (native_w, native_h) = engine.scene_size();` and `let (w, h) = engine.hdr_size();`, passes `native_w: u32, native_h: u32` inside `RenderFrameCtx` alongside `w`/`h`, and computes `aspect = (native_w as f32) / (native_h as f32)` so integer rounding of `(hdr_w, hdr_h)` never distorts aspect ratio or `last_main_view_proj`. All 3D passes (`main_cam`, `params`, `BACKFILES`, `frame.sprites_2d`, Pass 5.5 3D cab) use `(w, h)`.
    - **Native-space thresholds (`passes.rs`)**: pass `(ctx.native_w, ctx.native_h)` to `compute_chase_panel_local_offset` (`passes.rs:2229`, preventing spurious `vw < 640` small-screen shrink at `render_scale < 1.0`), and guard `compute_player_mirror_geom` (`passes.rs:1767-1768`) and `render_top_mirror_pass` (`passes.rs:2381-2382`) on `ctx.native_w >= 160 && ctx.native_h >= 120` (plus scaled `mirror_rect.width >= 4 && height >= 4` checks).
    - **Top mirror alignment (`mirrTL.msk`)**: compute `(native_frame_rect, native_mirror_rect)` via `retail_top_mirror_rects(ctx.native_w, ctx.native_h, self.top_hud)` so `self.last_top_mirror_rect = Some(native_frame_rect)` stays exact for the native `scene_ldr` HUD bezel, and scale `native_mirror_rect` by `(ctx.w as f32 / ctx.native_w as f32, ctx.h as f32 / ctx.native_h as f32)` for the `scene_hdr` top-mirror 3D subview.
    - **Side mirror alignment (`Pass 5.25b`, `passes.rs:1821-1861`)**: project `cab_proj_cam` (`aspect` from native), `to_device_viewport(..., [0, 0, ctx.native_w as i32, ctx.native_h as i32])`, and `project_world_to_screen_min_w(..., ctx.native_w as f32, ctx.native_h as f32, 0.15)` in **native** coordinates so `(fx, fy)` is in native space for `retail_side_mirror_rects(ctx.native_w, ctx.native_h, fx, fy, ...)` (keeping `hi_res` / scale-clamp invariant and storing native `frame_rect` in `last_side_mirrors`), and only then scale `(frame_rect, mirror_rect, unclipped_glass)` by `(ctx.w as f32 / ctx.native_w as f32, ctx.h as f32 / ctx.native_h as f32)` (guarding `width >= 4 && height >= 4`) for `render_mirror_subview` and Pass 5.25b bezel submit.
    - **Startup, runtime apply & Android resume**: forward `render_scale: session.render_scale()` into `RenderConfig` in both `interactive.rs` (`InteractiveGameApp::on_resumed` new engine init) and `bin/openkor.rs` (`run_headless_capture`), call `eng.set_render_scale(self.session.render_scale())` when reusing an existing engine across Android `Suspended`/`Resumed`, and track `pending_render_scale_update: Option<f32>` on `LiveGameSession` drained in `LiveGameSession::render` right alongside `pending_msaa_update` (re-arming `needs_scene_grab` when `was_frozen_backdrop`).
- **Alternative Considered**: Rendering 3D into a sub-rect of full-size `scene_hdr` — rejected because `render_scale > 1.0` (supersampling up to `1.50`) requires a larger target than `scene_ldr`, and a tight `(hdr_w, hdr_h)` texture saves real VRAM and mobile TBDR tile bandwidth at `0.50–0.85`.

### 3. Unified `openkor.ini` Persistence & Non-Destructive Migration
- **Decision**: Create `crates/openkor-ui/src/openkor_settings.rs` owning `GraphicsPreset`, `OpenKorSettings`, and per-field `OpenKorCliShadow`, stored as a single source of truth on **`UiOptions`** (`pub openkor: OpenKorSettings`, `pub openkor_cli_shadow: OpenKorCliShadow`, and `pub supported_msaa_mask: u8` synced alongside `DevMenuState` via `UiController::sync_msaa_capabilities` so `UiScreen`, `DevMenuState`, and `UiController` share one state with zero signature churn or sync drift):
  - `GraphicsPreset`: `Classic`, `Low`, `Medium`, `High`, `Ultra`, `Custom` (default `Classic` on fresh install so default behavior remains retail-faithful until the player chooses a higher preset):
    - `Classic`: `msaa = 1`, `render_scale_pct = 100`, `no_lod = false`, `draw_distance_pct = 100`
    - `Low`: `msaa = 1`, `render_scale_pct = 75`, `no_lod = false`, `draw_distance_pct = 100`
    - `Medium`: `msaa = 2` (clamped by adapter), `render_scale_pct = 100`, `no_lod = false`, `draw_distance_pct = 125`
    - `High`: `msaa = 4` (clamped by adapter), `render_scale_pct = 100`, `no_lod = true`, `draw_distance_pct = 150`
    - `Ultra`: `msaa = 4` (clamped by adapter), `render_scale_pct = 125`, `no_lod = true`, `draw_distance_pct = 200`
    - Any manual edit to MSAA, Render Scale, No LOD, or Draw Distance transitions `preset` to `Custom`.
  - `OpenKorSettings` INI layout (`openkor.ini`):
    - `[GRAPHICS]`: `preset`, `msaa` (`1|2|4`), `render_scale_pct` (`50..=150`), `no_lod` (`0|1`), `draw_distance_pct` (`100..=200`).
    - `[DISPLAY]`: `vsync` (`0|1`), `max_fps` (`0..=1000`), `render_interpolation` (`0|1`).
    - `[HUD]`: `top_gap_px` (`0..=TOP_HUD_MAX_GAP_PX`), `scale_pct` (`TOP_HUD_SCALE_PCT_MIN..=TOP_HUD_SCALE_PCT_MAX`).
    - `[TOUCH]`: `steer_mode` (`buttons|slider`), `safe_inset_px` (`0..=TOUCH_MAX_SAFE_INSET_PX`).
  - Parse via `openkor_formats::ini::IniDocument::parse(&bytes)` using **`IniDocument::get_utf8(...)` + `.parse::<u32>()`** (never `IniDocument::get_int`, which silently returns `0` on malformed strings and would turn `render_scale_pct=abc` into `50` instead of keeping default `100`!). Write atomically via `vfs.write_atomic("openkor.ini", ...)`.
  - **One-time non-destructive migration inside `UiController::load_mess(&mut self, vfs: &dyn Vfs)` (`controller.rs:144`)**:
    - If `openkor.ini` exists in `Vfs`, load `OpenKorSettings` from `openkor.ini` (mirroring into `options.top_hud`, `options.touch_hud`, and `dev_menu` display fields) and load only debug flags + bookmarks from `dev_menu.ini`.
    - If `openkor.ini` does NOT exist and `dev_menu.ini` exists, read legacy user keys (`vsync`, `max_fps`, `render_interpolation`, `msaa`, `hud_top_gap`, `hud_scale_pct`, `touch_steer_mode`, `touch_safe_inset`) from `dev_menu.ini`, seed `OpenKorSettings` (marking `preset = Custom` if `msaa != 1`), and attempt `vfs.write_atomic("openkor.ini", ...)` — if writing fails on a read-only `Vfs`, retain the migrated in-memory values cleanly without failing boot or touching `dev_menu.ini`.
    - Route ALL user-preference saves (`OpenKorGraphics`, `dev_menu` Tab 5 pacing/MSAA at `dev_menu.rs:1339,1352,1365,1397`, HUD slider release at `dev_menu.rs:686`, and `TouchDrawerButton::SteerMode` at `controller.rs:683`) to `openkor.ini`, while `dev_menu.save_ini()` writes ONLY `[DEBUG]` (`mini_hud`, `world_traffic`, `world_lights`, `wireframe`) and `[BOOKMARKS]` to `dev_menu.ini`.
    - **Per-field CLI-override shadow & adapter-clamp rules**:
      - `OpenKorCliShadow` tracks independent `Option<T>` persisted values for `preset`, `vsync`, `max_fps`, `render_interpolation`, `msaa`, `render_scale_pct`, and `no_lod` (replacing `dev_menu`'s coupled `persisted_pacing` tuple so editing `max_fps` never clobbers `--no-vsync`, and applying `--render-scale`/`--msaa`/`--no-lod`/`--lod` never flips persisted `preset` to `Custom`).
      - Explicitly editing an individual field in UI clears only that field's shadow (plus `preset` if a graphics field changed); explicitly choosing a `GraphicsPreset` clears all graphics shadows (`preset`, `msaa`, `render_scale_pct`, `no_lod`) so the user's explicit preset persists cleanly.
      - When `LiveGameSession::sync_msaa_from_engine` clamps MSAA on a `1x`-only/software adapter via `UiController::sync_msaa_capabilities`, it updates runtime active MSAA and `supported_msaa_mask` ONLY — it MUST NOT flip persisted `preset` to `Custom` or overwrite `openkor.ini` `msaa`.
      - Keep `UiOptions::openkor` and `DevMenuState` strictly in sync on `SetOpenKorGraphics`, `SetPresentationPacing`, `SetMsaaSamples`, and `dev_menu` Tab 5 edits (a Tab 5 MSAA click also flips `options.openkor.preset = Custom` and writes `openkor.ini`).
- **Alternative Considered**: Adding `toml` + `serde` for `openkor.toml` — rejected per `AGENTS.md` §2.8 and `docs/ROADMAP.md` (zero new dependencies; reuses `openkor-formats::ini` over `Vfs`).

### 4. Canonical Scrollable Graphics Menu (`GraphicsOptions` + `OpenKorGraphics`)
- **Decision**: Share a single scrollable graphics settings model (`GRAPHICS_ROWS`, 9 rows + Preset header, ready for future Phases 2–7 rows) across both:
  1. **Main Menu `UiScreen::GraphicsOptions`** (opened directly by clicking the native **Графика** button on the Main Menu ring — zero extra sub-buttons or nested screens):
     - Renders `m\back_main.txr` + `draw_front_end_ring(..., Some(0))` (highlighting the ring's Graphics slot; clicking other ring buttons commits changes just like retail `Controls`/`DriverChoice`).
     - Inside the center circle (`x = 198..602, y = 148..540`, matching `c\backCtrlOpt.txr` proportions and dark-emerald/gold palette):
       - **Preset header** (`y = 156`, matching `Controls` device picker): native `aleft_*.msk` (`29×29`) + centered `LargeFon` label (`Пресет: Classic / Low / Medium / High / Ultra / Custom`) + native `aright_*.msk` (`29×29`).
       - **Scrollable settings list** (`visible_rows = 7`, `scroll: usize`, thin emerald row borders, `RETAIL_YELLOW` highlight on focused/hovered row, native `MenuFon` labels, `aleft`/`aright` value step arrows on each row, and a right-hand vertical scrollbar using native `atop_*.msk` / `abot_*.msk` buttons + track thumb, plus mouse wheel, keyboard Up/Down/Left/Right, gamepad, and Android touch):
         1. **Сглаживание MSAA** (`Выкл / 2x / 4x`, filtered by `options.supported_msaa_mask`)
         2. **Масштаб рендера** (`50% / 60% / 75% / 85% / 100% / 115% / 125% / 150%`)
         3. **Без упрощения LOD** (`Выкл / Вкл`)
         4. **Дальность прорисовки** (`100% / 125% / 150% / 175% / 200%`)
         5. **Спецэффекты** (`0..100%`, step `10%`, persisted to retail `TRUCK.INI` `grf`)
         6. **Детальность** (`0..100%`, step `10%`, persisted to retail `TRUCK.INI` `dtl`)
         7. **Вертикальная синхр.** (`Выкл / Вкл`)
         8. **Лимит FPS** (`Без лим. / 30 / 60 / 90 / 120 / 144 / 240`, matching `dev_menu` Tab 5)
         9. **Интерполяция кадров** (`Выкл / Вкл`)
       - **Footer retail buttons** (inside the bottom arc, matching `Controls`): native **`c\def`** (`100×36`, «ПО УМОЛЧАНИЮ» — resets to `Classic` + `grf = 100, dtl = 100`) and native **`g\canc`** (`154×49`, «ОТМЕНА» — restores `saved_openkor`/`saved_quality`/`saved_detail` snapshot and returns to `MainMenu`). Leaving via another ring button commits `openkor.ini` and `TRUCK.INI` (`grf`/`dtl`, leaving `video` untouched).
  2. **In-Game `UiScreen::OpenKorGraphics { return_to: OpenKorGraphicsOrigin, selected: usize, scroll: usize }`** (`OpenKorGraphicsOrigin::EscMenu | MpEscMenu { is_host: bool }`):
     - Opened via a compact programmatic **«Графика»** button at index `8` (`x = 18.0, y = 814.0, w = 150.0, h = 30.0` in `215×1200` ESC sidebar space, preserving `ESC_MAIN_BUTTONS` `0..8` unchanged, enabled in both SP `EscMenu` and MP `MpEscMenu`).
     - `is_front_end()` is `false`; `is_esc_modal()` / `freezes_world_with_backdrop()` is `true` strictly for `EscMenu` and `false` for `MpEscMenu` (unpaused live 3D with `clear_black == false`).
     - Renders the exact same Preset header + scrollable 9-row list centered on `FullViewport` (`cw` plumbed into `PressCtx` and `hovered_control_id` for accurate hit-testing at any aspect ratio) using `Esc16` scrollbar textures (`m_16\mup` / `m_16\mrun` / `m_16\mdown`) and a bottom **Назад** button (`Esc` / Back returns to `return_to`).
     - Include `OpenKorGraphics` and `MpEscMenu` in `hide_os_cursor` (`interactive.rs:315-322`) so OS and retail software cursors never double-render.
     - All edits apply live via typed `UiAction::SetOpenKorGraphics(...)` / `UiAction::SetGraphicsOptions(...)` / `UiAction::SetPresentationPacing(...)` / `UiAction::SetMsaaSamples(...)`, persist atomically to `openkor.ini` (and `TRUCK.INI` for `grf`/`dtl`), and re-arm `needs_scene_grab` over frozen `EscMenu` backdrops.
- **Alternative Considered**: Keeping `g\backGrafOpt.txr` with a separate sub-button below it — rejected after inspecting `g\backGraf.txr` (which hard-bakes legacy `3D КАРТА >` / `РАЗРЕШЕНИЕ ЭКРАНА >` artwork) in favor of a single canonical scrollable screen inside the Main Menu ring built from native `LOAD.RES` controls and ready for Phases 2–7.

### 5. Architecture & Invariant Compliance
- **Crate DAG**: `openkor-scene` stays leaf-headless; `openkor-ui` uses only `openkor-formats::ini` and `openkor-vfs` (zero GPU/app deps); `openkor-render` has no UI/app deps; `openkor-app` orchestrates all three.
- **Safety**: 100% `#![forbid(unsafe_code)]`; zero `println!`/`eprintln!` in library crates; zero new third-party dependencies.
- **Determinism**: `no_lod`, `draw_distance_scale`, `render_scale`, and `openkor.ini` are strictly presentation-side; zero mutation of `NativeWorldHost`, `SceneGraph`, PRNG, or `OracleFrameSnapshot`.
- **4-OS Portability**: Works identically across macOS (Metal), Windows (DX12/Vulkan), Linux (Vulkan), and Android `arm64-v8a` (Vulkan + touch).

## Risks / Trade-offs

- **[Risk] `render_scale != 1.0` misaligns side-mirror bezels, top-mirror bezel, `frame.sprites_2d`, or `BACKFILES`** → **Mitigation**: Centralize `hdr_size()` vs `scene_size()` and `active_2d_target_size()` in `RenderEngine`, invoke `clear_ldr` before `active_2d_target_size()` in `UiRenderer::submit`, compute both top and side mirror rects in native `(native_w, native_h)` and scale to `(hdr_w, hdr_h)` for 3D passes, and add offscreen GPU + `openkor-app` tests verifying alignment at `0.50`, `0.75`, `1.00`, and `1.50`.
- **[Risk] `no_lod = true` accidentally opens a named `VolumeSplit` room/trigger volume or renders behind-camera `mode == 1` LODs** → **Mitigation**: Preserve `mode == 1`'s behind-camera/NaN guard in `select_lod_slot`, restrict `select_volume_lod`'s `no_lod` override strictly to `is_unnamed && has_slot0_children && matches!(shape, SceneShape::SphereInside { .. })`, and cover all cases with unit tests in `scene_parity.rs`.
- **[Risk] Existing `dev_menu.ini` tests expect user keys (`vsync`, `max_fps`, `msaa`, `hud_*`, `touch_*`) in `dev_menu.ini`** → **Mitigation**: Update those tests cleanly to verify `openkor.ini` persistence AND add explicit migration tests verifying legacy `dev_menu.ini` files migrate non-destructively (including read-only VFS tolerance) on first load.
- **[Risk] Adding a 9th button to `EscMenu` could collide with existing keyboard index tests (`ESC_MAIN_BUTTONS` length 8)** → **Mitigation**: Keep `ESC_MAIN_BUTTONS` indices `0..8` unchanged and place the programmatic Graphics entry cleanly at index `8` (`y = 814.0`, strictly inside the visible `216..984` sidebar band), auditing `EscMenu`/`MpEscMenu` navigation tests.

## Migration Plan

1. On startup (`UiController::load_mess`), if `openkor.ini` is absent and `dev_menu.ini` exists, read legacy user keys from `dev_menu.ini` and atomically create `openkor.ini` (keeping migrated in-memory values if the VFS is read-only).
2. Leave existing `dev_menu.ini` bookmarks and debug flags intact; future `dev_menu.ini` writes omit migrated user keys.
3. Keep `TRUCK.INI` 100% untouched by OpenKOR-only keys.
