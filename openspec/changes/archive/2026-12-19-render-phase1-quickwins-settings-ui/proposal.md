# Proposal

## Why

With Phase 0's `Depth32Float` Reversed-Z and explicit `scene_hdr` → `scene_ldr` boundary now in place, players still lack direct control over modern visual quality and performance trade-offs: distant vehicles/props still lose wheels and detail to 2001-era LOD pop-in, 3D rendering is locked to `1.0×` native resolution (unable to downscale on Android mobile GPUs or supersample on desktop), and user-facing preferences (VSync, FPS cap, interpolation, MSAA, HUD, touch) are still mixed into `dev_menu.ini` behind the `F11` developer overlay. Executing **Phase 1** of `docs/ROADMAP.md` ships immediate player-facing wins (**No LOD** + draw distance scaling, decoupled **Render Scale `0.50–1.50`**, unified **`openkor.ini`** user settings with non-destructive migration from `dev_menu.ini`, and a pure-Rust in-game **Graphics Settings** menu) while preserving 100% pure-Rust `#![forbid(unsafe_code)]`, strict headless crate layering, retail `TRUCK.INI` compatibility, and 4-OS portability across Windows, Linux, macOS, and Android.

## What Changes

- **"No LOD" Mode (`no_lod`) & Draw Distance Scaling**:
  - Extend `LodConfig` in `crates/openkor-scene` (`src/visibility.rs`) with `no_lod: bool` (default `false`): when enabled, `select_lod_slot` (`Lod_Draw`) selects the highest-detail slot with zero fade-pop (`n - 1` for `mode == 1`, `0` for `mode == 0`/other) and `select_volume_lod` (`Sce_5f8f10`) forces slot `0` on unnamed `SphereInside` volume LODs (preserving wheels, bumpers, lights, and prop detail on distant vehicles without disturbing named trigger/room volumes).
  - Add configurable `draw_distance_scale` (`1.0..=2.0`, default `1.0`) in `LiveWorldRenderer` scaling `main_far_z` (up to `4400 m`, cleanly supported by Phase 0 `Depth32Float` Reversed-Z) and proportional `fog_start`/`fog_end` when `> 1.0`, while keeping `1.0` bit-identical to retail.
- **Decoupled 3D Render Scale (`0.50–1.50`)**:
  - Extend `RenderConfig` and `RenderEngine` in `crates/openkor-render` with `render_scale: f32` (clamped to `0.50..=1.50`, default `1.0`), `hdr_size()`, `render_scale()`, `set_render_scale(scale)`, and `active_2d_target_size()`.
  - Allocate `scene_hdr`, `scene_hdr_msaa`, and `scene_depth` at scaled internal dimensions `(hdr_w, hdr_h)` while keeping `scene_ldr` (`Rgba8Unorm`), `GrabbedScene`, UI/HUD, menus, `present_2d`, overlays, and `F6` PNG readbacks at native `(scene_w, scene_h)`. `resolve_hdr_to_ldr()` scales `scene_hdr` → `scene_ldr` via linear filtering inside the existing single `LdrPass`.
  - Scale `LiveWorldRenderer` 3D passes and in-world 2D (`BACKFILES`, `frame.sprites_2d`, Pass 5.25b side-mirror bezels) to `(hdr_w, hdr_h)`, scale the top-mirror 3D subview rect from native `retail_top_mirror_rects(vw, vh, top_hud)` so it aligns sub-pixel-accurately behind the native `mirrTL.msk` HUD bezel, keep `LodConfig::hidpi_drawable_height` anchored to native `vh`, and keep `HudSnapshot` mirror rects and `dev_menu` 3D labels in native `(vw, vh)` space.
- **Unified User Settings (`openkor.ini`) & Migration**:
  - Introduce `OpenKorSettings` (`openkor.ini` parsed/written via existing zero-dependency `openkor-formats::ini` over `openkor-vfs`, never writing OpenKOR-only keys to `TRUCK.INI` and adding zero `serde`/`toml` deps) storing `[GRAPHICS]` (`preset`, `msaa`, `render_scale_pct`, `no_lod`, `draw_distance_pct`; unknown future keys ignored on load), `[DISPLAY]` (`vsync`, `max_fps`, `render_interpolation`), `[HUD]` (`top_gap_px`, `scale_pct`), and `[TOUCH]` (`steer_mode`, `safe_inset_px`).
  - Perform a one-time non-destructive migration when `openkor.ini` is absent by reading existing user keys (`vsync`, `max_fps`, `render_interpolation`, `msaa`, `hud_top_gap`, `hud_scale_pct`, `touch_steer_mode`, `touch_safe_inset`) from `dev_menu.ini` (leaving `dev_menu.ini` strictly for `F11` `[DEBUG]` flags and `[BOOKMARKS]`), while preserving per-field CLI override non-clobbering (`--msaa`, `--vsync`/`--no-vsync`, `--max-fps`, `--lockstep`, `--no-interp`, plus new `--render-scale` and `--no-lod`/`--lod`).
- **Unified Scrollable In-Game Graphics Settings Screen**:
  - Replace the obsolete 2001 Direct3D resolution sub-panel (`g\backGrafOpt.txr`) inside Main Menu `GraphicsOptions` with a unified, canonical scrollable Graphics screen directly inside the Main Menu ring (`m\back_main.txr` + `draw_front_end_ring`), built with retail `LOAD.RES` controls (`aleft`/`aright` value arrows, `atop`/`abot` vertical scrollbar, `c\def` Default, `g\canc` Cancel with rollback, `LargeFon`/`MenuFon` fonts) and supporting keyboard, mouse (+ wheel), gamepad, and Android touch.
  - Present a Preset header (`Classic` / `Low` / `Medium` / `High` / `Ultra` / `Custom`) above a scrollable list of **MSAA**, **Render Scale (`50%–150%`)**, **No LOD**, **Draw Distance (`100%–200%`)**, retail **Special Effects (`TRUCK.INI grf`)**, retail **Detail (`TRUCK.INI dtl`)**, **VSync**, **FPS Cap (`30 / 60 / 90 / 120 / 144 / 240 / Uncapped`)**, and **Render Interpolation** (with vertical scrolling ready for Phases 2–7), keeping `TRUCK.INI` strictly retail-only and writing OpenKOR keys to `openkor.ini`.
  - Reuse the exact same scrollable settings list inside in-game `EscMenu` / `MpEscMenu` via a programmatic **Графика** entry (`UiScreen::OpenKorGraphics` with `Esc16` `m_16\mup`/`mrun`/`mdown` scrollbar, preserving frozen `GrabbedBackdrop` in singleplayer and unpaused live 3D in multiplayer).

### Out of Scope

- No sRGB texture upload (`Rgba8UnormSrgb`), `ResolveLinear` tone mapping, `SemanticMaterial`, `Vertex3D`/`Vertex2D` split, modular `.wgsl` files, or `PreparedRenderFrame` (deferred to **Phase 2**).
- No dynamic shadows, clustered lighting, cubemap reflections, SSR, bloom, GTAO, or volumetric beams (deferred to **Phases 3–7**; Phase 1 presets only drive active Phase 1 controls and persist preset choice cleanly).
- No changes to deterministic simulation/physics (`openkor-world`, `openkor-physics`, `openkor-ai`), `.pl1` saves, `.tr` replays, `TRUCK.INI` schema, or `openkor-oracle`.

## Capabilities

### New Capabilities

<!-- None: Phase 1 evolves the existing scene, render, UI, and app capabilities in place. -->

### Modified Capabilities

- `rust-scene`: Add `LodConfig::no_lod` forcing highest detail in `select_lod_slot` (`Lod_Draw`) and unnamed `SphereInside` `select_volume_lod` (`Sce_5f8f10`) without mutating scene state.
- `rust-render`: Decouple 3D `scene_hdr`/`scene_hdr_msaa`/`scene_depth` internal resolution via `render_scale` (`0.50..=1.50`) with runtime `set_render_scale`, `hdr_size()`, `active_2d_target_size()`, and single-pass linear scaling in `resolve_hdr_to_ldr()`.
- `rust-ui`: Migrate OpenKOR user preferences from `dev_menu.ini` to `openkor.ini` via `openkor-formats::ini` + `Vfs` (non-destructive one-time migration), unify Main Menu `GraphicsOptions` and in-game `EscMenu`/`MpEscMenu` `OpenKorGraphics` around a shared scrollable graphics settings screen using retail `LOAD.RES`/`Esc16` controls, and synchronize preset/pacing/graphics controls with `dev_menu` Tab 5.
- `rust-app`: Wire `openkor.ini` load/save and per-field non-clobbering CLI overrides (`--render-scale`, `--no-lod`/`--lod`, `--msaa`, pacing flags), apply `render_scale`, `no_lod`, and `draw_distance_scale` live in `LiveGameSession` / `LiveWorldRenderer` / `InteractiveGameApp` with aligned mirrors/sprites and bit-exact Oracle invariance.

## Impact

- **Affected crates**: `crates/openkor-scene` (`src/visibility.rs`, `tests/scene_parity.rs`), `crates/openkor-render` (`src/types.rs`, `src/engine/{init,mod,resources,submit}.rs`, `src/ui_renderer.rs`, `tests/gpu_offscreen.rs`), `crates/openkor-ui` (`src/lib.rs`, `src/input.rs`, `src/openkor_settings.rs` [new], `src/dev_menu.rs`, `src/controller.rs`, `src/menus/{screen,specs,draw,nav,pointer}.rs`), `crates/openkor-app` (`src/bin/openkor.rs`, `src/interactive.rs`, `src/live_game/{config,renderer/mod,renderer/passes,session/mod,session/ui_actions,session/hud_bridge}.rs`).
- **Crate DAG & safety**: Zero new workspace dependencies (reuses `openkor-formats::ini` + `openkor-vfs`), strict `#![forbid(unsafe_code)]` preserved, zero headless layering violations.
- **4-OS portability**: Render Scale (`0.50–1.00`) directly boosts Android Vulkan `arm64-v8a` performance while `1.00–1.50` supports desktop supersampling across macOS (Metal), Windows (DX12/Vulkan), and Linux (Vulkan); the new Graphics Settings UI supports keyboard, mouse, gamepad, and Android touch identically.
