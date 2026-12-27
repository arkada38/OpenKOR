# rust-ui Delta Specification

## MODIFIED Requirements

### Requirement: Pure-Rust `dev_menu` Overlay
The UI crate SHALL implement a 7-tab Russian `dev_menu` toggled via `F11` or `` ` `` (`~`) without auto-pausing simulation, featuring a draggable resizable panel (`620×440` min), header controls (`|| Пауза сим.`, `+1 кадр`, `Free Cam`, `X`), tabs `1. Транспорт`..`7. Сценарии` (compact labels below `740 px`), `dev_menu.ini` persistence via `Vfs`, and persistent overlays (Profiler HUD, 3D traffic, 3D lights, scenario banner).

#### Scenario: Dev menu toggles and dispatches diagnostic actions
- **WHEN** the user opens `dev_menu`, switches tabs, and triggers time-of-day change, repair/refuel, town teleport, or Free Cam toggle
- **THEN** `dev_menu` consumes navigation input without leaking to driving controls and emits the corresponding diagnostic `UiAction`.

#### Scenario: Dev menu toggles via F11 or tilde, persists INI settings, and drives all 6 tabs
- **WHEN** the user toggles `dev_menu` with `F11` or `` ` ``, switches across all 7 tabs (`1. Транспорт`, `2. Игрок`, `3. Среда`, `4. Телепорт`, `5. Рендер`, `6. Профайлер`, `7. Сценарии`) via keys `1..7`, arrows/Tab, or mouse at `620×440` and `900×600`, adjusts controls/bookmarks, or triggers vehicle/trailer/upgrade/weather/teleport/render/profiler/scenario commands
- **THEN** `dev_menu` consumes input cleanly without auto-pausing unless `|| Пауза сим.` is toggled, fits all 7 tab labels cleanly without overflow, persists strictly `[DEBUG]` debug flags and `[BOOKMARKS]` to `dev_menu.ini` via `Vfs`, and emits exact diagnostic `UiAction` commands.

### Requirement: Runtime VSync, FPS Cap, and Interpolation Controls in `dev_menu`
`dev_menu` Tab 5 (`5. Рендер`) SHALL expose quick diagnostic pacing and MSAA controls (`VSync`, `Интерполяция`, `Лимит FPS`, `MSAA`) alongside all existing debug toggles (`3D-метки ИИ-трафика`, `3D-метки света`, `Wireframe`, `Сбросить ИИ-трафик рядом`, `Камера Каб`) synchronized with `openkor.ini` (keeping `dev_menu.ini` debug-only), while removing redundant user HUD sliders (`Пробел HUD`, `Масштаб HUD`).

#### Scenario: Two-column Tab 5 controls stay inside bounds, emit actions, and round-trip INI
- **WHEN** the user activates VSync, Render Interpolation, FPS Limit, MSAA, `3D-метки ИИ-трафика`, `3D-метки света`, `Wireframe`, `Сбросить ИИ-трафик рядом`, or `Камера Каб` on Tab 5 (`5. Рендер`) at `620×440` and `900×600`
- **THEN** all Tab 5 controls and Light Inspector boxes have non-overlapping hitboxes inside the panel, duplicate user HUD gap/scale sliders are absent (remaining editable in OpenKOR Settings), `dev_menu` emits matching `UiAction`s, and `openkor.ini` round-trips cleanly without clobbering CLI overrides or writing user keys into `dev_menu.ini`.

### Requirement: Unified `openkor.ini` User Settings with Non-Destructive Migration
`crates/openkor-ui` SHALL persist OpenKOR user preferences (`[GRAPHICS]`, `[DISPLAY]`, `[HUD]`, `[TOUCH]`) in `openkor.ini` via `openkor-formats::ini` and `Vfs` without touching `TRUCK.INI`, performing one-time non-destructive migration from legacy `dev_menu.ini` user keys inside `UiController::load_mess` when `openkor.ini` does not exist, while keeping `dev_menu.ini` strictly for `[DEBUG]` (`mini_hud`, `profiler_hud`, `world_traffic`, `world_lights`, `wireframe`) and `[BOOKMARKS]`.

#### Scenario: First-run migration imports legacy dev_menu.ini user keys into openkor.ini without losing bookmarks
- **WHEN** `UiController::load_mess` loads a `Vfs` containing legacy `dev_menu.ini` (with `vsync=0`, `max_fps=144`, `msaa=4`, `hud_scale_pct=85`, `touch_steer_mode=slider`, `mini_hud=1`, and `[BOOKMARKS]`) and no `openkor.ini`
- **THEN** user preferences populate from `dev_menu.ini` and write atomically to `openkor.ini` (retaining migrated values in memory even if `Vfs` is read-only), malformed integer values fall back to safe defaults, subsequent `dev_menu.ini` writes store only `[DEBUG]` flags (`mini_hud`, `profiler_hud`, `world_traffic`, `world_lights`, `wireframe`) and `[BOOKMARKS]`, per-field CLI overrides and MSAA clamping never clobber persisted `openkor.ini` values, and `TRUCK.INI` remains untouched.

### Requirement: PassProfiler Frame Timing Telemetry in Dev Menu
`crates/openkor-ui` SHALL carry headless `FrameProfileSnapshot` telemetry (frame history ring, rolling `Avg`/`P95`/`1% Low`/`Max`, hierarchical CPU/GPU phase scopes, overlap-safe GPU pass timings, GPU wall-clock span, and `ProfilerResourceStats`) on `HudSnapshot` and present it on dedicated Tab 6 (`6. Профайлер`) plus the detachable Profiler HUD overlay with zero GPU dependencies in `openkor-ui`.

#### Scenario: Dev Menu Tab 5 renders CPU and optional GPU pass timings cleanly without hitbox overlap
- **WHEN** `HudSnapshot` provides `frame_profile` / `pass_timings` (both with `gpu_timestamps_enabled = true` and `false`) and `dev_menu` renders Tab 6 (`6. Профайлер`) at minimum (`620×440`) and default (`900×600`) panel sizes
- **THEN** Tab 6 renders frametime history graph, CPU/GPU phase breakdown, GPU timeline (or explicit `GPU: N/A` notice), scrollable pass timings, and resource/VRAM counters strictly inside panel bounds with zero overlap against interactive controls and zero GPU dependencies in `openkor-ui`.

### Requirement: Dev Hot-Reload Shortcut (`Ctrl+F5`) and Transient Cabin Auto-Reload Toggle in Tab 5
`UiInputEvent::Key` SHALL carry `ctrl: bool`, `UiController::handle_input` SHALL intercept `Ctrl+F5` before `dev_menu.open` and `CbRadio` to emit `UiAction::DevReloadMaterials`, and `DevMenuState` SHALL place `"Reload PBR/Каб"` and transient `[x] АвтоКаб` (`UiAction::SetDevCabinAutoReload(bool)`) cleanly on Tab 5 (`5. Рендер`), resetting transient flags on `on_world_unloaded()` and never writing them to `TRUCK.INI` or `openkor.ini`.

#### Scenario: Ctrl+F5 and Tab 5 reload controls work cleanly at 620x440 and 760x540 without conflicts or config writes
- **WHEN** `UiController` receives `Ctrl+F5` (during driving or with `F11` open) versus bare `F5`, and `DevMenuState` renders Tab 5 (`5. Рендер`) at `620×440`, `760×540`, and `900×600` sizes, clicks `"Reload PBR/Каб"` and `[x] АвтоКаб`, and calls `on_world_unloaded()`
- **THEN** `Ctrl+F5` and `"Reload PBR/Каб"` emit `UiAction::DevReloadMaterials` without opening `CbRadio`, bare `F5` still opens `CbRadio`, `[x] АвтоКаб` emits `UiAction::SetDevCabinAutoReload(true)` and resets to `false` on unload, zero hitbox overlap or label clipping occurs, and neither `TRUCK.INI` nor `openkor.ini` is modified.

## ADDED Requirements

### Requirement: Modular Immediate-Mode Layout, Resizable Window, and Scrollable Tables in `dev_menu`
`crates/openkor-ui` SHALL organize `dev_menu` around a shared single-source layout system so draw and pointer hit-testing compute identical rects, support bottom-right corner resizing clamped between `620×440` and viewport bounds (clipping footer status text away from the resize grip), and pass canvas size into pointer-targeted mouse-wheel scrolling across all list/table panels.

#### Scenario: Resizing the dev_menu window and scrolling lists keep draw and hit-testing aligned
- **WHEN** the user drags the bottom-right resize grip from default size down to `620×440` and up to viewport limits, then scrolls individual panels (Vehicles, Trailers, Towns, Bookmarks, Light Inspector, Profiler pass table, Scenarios) with the mouse wheel over that panel and clicks items
- **THEN** window dimensions clamp cleanly inside the viewport, footer text never overlaps the resize grip, every interactive widget's click target matches its rendered bounds with zero overlap, and wheel scrolling uses live visible-row counts and advances only the hovered scroll region.

### Requirement: Live Transient Render-Pass A/B Toggles in Tab 5 (`5. Рендер`)
`DevMenuState` SHALL maintain transient `DevRenderOverrides` booleans enabling/bypassing individual modern render features (`ShadowCSM`, `ShadowSpot`, `EnvProbe`, `SideMirrors`, `TopMirror`, `GTAO`, `SSR`, `Bloom`, `FXAA`, `Cab3D`) with a one-click `"Сбросить всё"` action, emitting `UiAction::SetDevRenderOverrides(DevRenderOverrides)` without mutating saved user presets, `openkor.ini`, `dev_menu.ini`, or `TRUCK.INI`, and resetting all bypasses on `on_world_unloaded()`.

#### Scenario: Toggling A/B render pass bypasses emits overrides without altering saved configs
- **WHEN** the user toggles `SSR`, `GTAO`, `ShadowCSM`, and `Cab3D` off on Tab 5 (`5. Рендер`), then clicks `"Сбросить всё"` or unloads the world
- **THEN** each toggle emits `UiAction::SetDevRenderOverrides` with exact bit flags, reset restores all flags to enabled, `on_world_unloaded()` clears overrides, and neither `openkor.ini`, `dev_menu.ini`, nor `TRUCK.INI` is modified.

### Requirement: Dedicated Profiler Tab (`6. Профайлер`) and Multi-Mode Detachable Profiler HUD Overlay
`DevMenuState` SHALL provide Tab 6 (`6. Профайлер`) with a frametime graph, rolling stats, CPU/GPU bottleneck badge, phase breakdown, GPU timeline, scrollable pass table, VRAM/resource stats, and `Freeze`/`Сброс`/`Экспорт Trace` controls, plus a persistent `ProfilerHudMode` (`Off`, `Compact`, `Graph`, `Detailed`) visible across gameplay and front-end screens and persisted in `dev_menu.ini` (migrating legacy `mini_hud=1` regardless of key order).

#### Scenario: Profiler tab controls and detachable HUD overlay modes function independently of open F11 window
- **WHEN** the user cycles `ProfilerHudMode` through `Off -> Compact -> Graph -> Detailed -> Off`, closes `F11` (both in-game and on front-end/loading screens), saves/reloads `dev_menu.ini` (including `profiler_hud=2` followed by `mini_hud=1`, and legacy `mini_hud=1` with no `profiler_hud`), and on Tab 6 activates `Freeze`, `Сброс`, and `Экспорт Trace`
- **THEN** closing `F11` keeps the chosen HUD overlay rendering cleanly across gameplay and front-end screens (`Compact` = metrics bar, `Graph` = metrics + live frametime sparkline, `Detailed` = metrics + sparkline + CPU/GPU top passes), `profiler_hud` takes precedence over `mini_hud` regardless of INI line order while legacy `mini_hud=1` migrates to `Compact`, and Tab 6 emits `UiAction::SetDevProfilerFrozen(bool)`, `UiAction::DevResetProfilerStats`, and `UiAction::DevExportProfileTrace`.
