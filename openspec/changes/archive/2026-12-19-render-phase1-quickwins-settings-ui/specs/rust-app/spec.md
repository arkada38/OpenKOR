# Spec Delta: rust-app

## MODIFIED Requirements

### Requirement: Unlocked FPS Frame Pacing, Dynamic VSync, and Tri-State CLI in `openkor`
`openkor` SHALL wire adaptive `FramePacer` + `MonotonicClock` and dynamic `RenderEngine::set_vsync`, configured by tri-state CLI flags (`--vsync`, `--no-vsync`, `--max-fps`, `--lockstep`, `--no-interp`, `--msaa`, `--render-scale`, `--no-lod`, `--lod`) over `openkor.ini` without clobbering disk defaults, while keeping `openkor-headless` strictly 1:1 60 Hz lockstep.

#### Scenario: Tri-state CLI flags and runtime `dev_menu` settings configure VSync, FPS cap, and lockstep cleanly
- **WHEN** `openkor` starts with omitted CLI flags (reading `openkor.ini`), with explicit `--no-vsync --max-fps 144 --render-scale 0.75 --no-lod` or `--lod` or `--lockstep`, or receives a runtime `OpenKorGraphics`/`dev_menu` action
- **THEN** omitted CLI flags honor `openkor.ini` (migrating from `dev_menu.ini` once if absent), explicit CLI flags override runtime settings without overwriting `openkor.ini` (including persisted `preset`), invalid `--render-scale` values fail closed during CLI parsing, `RenderEngine::set_vsync`/`set_render_scale` apply at boot and live, `FramePacer` paces caps accurately and resets on suspend/minimize, and `openkor-headless` remains unaffected

## ADDED Requirements

### Requirement: Live Render Scale, No LOD, and Draw Distance Integration with Mirror Alignment
`LiveGameSession`, `LiveWorldRenderer`, and `InteractiveGameApp` SHALL apply `render_scale`, `no_lod`, and `draw_distance_scale` (`1.0..=2.0`) live from `openkor.ini`/CLI/`UiAction`, rendering 3D and in-world 2D (`BACKFILES`, `sprites_2d`, Pass 5.25b bezels) at `hdr_size()` while keeping top-mirror HUD bezels, `HudSnapshot` mirror rects, `dev_menu` 3D labels, and `LodConfig::hidpi_drawable_height` aligned to native `scene_size()` with Oracle invariance.

#### Scenario: Live render scale, No LOD, and extended draw distance keep mirrors aligned and Oracle bit-exact
- **WHEN** `LiveGameSession` applies `render_scale = 0.75` (and `1.25`), `no_lod = true`, and `draw_distance_scale = 1.5` (including while a frozen backdrop is open) and renders live frames alongside an unrendered headless session
- **THEN** `RenderEngine::set_render_scale` updates internal HDR resolution via `pending_render_scale_update` (and on Android `on_resumed` reuse), frozen backdrops re-arm `needs_scene_grab`, OS cursor stays hidden over `MpEscMenu`/`OpenKorGraphics`, top-mirror 3D subview aligns behind `mirrTL.msk`, side mirrors project cab anchors in native space before scaling bezels/subviews cleanly behind cab A-pillars, chase-panel/mirror thresholds use native dimensions, `main_far_z`, `select_live_roots`, and unified `scaled_fog_scope` scale cleanly by `draw_distance_scale` (`1.0` remaining bit-identical to retail), and every `OracleFrameSnapshot` matches headless stepping bit-for-bit
