# Spec Delta: rust-ui

## MODIFIED Requirements

### Requirement: Runtime VSync, FPS Cap, and Interpolation Controls in `dev_menu`
`dev_menu` Tab 5 (`Отладка`) SHALL lay out its top section in two non-overlapping columns placing VSync (`vsync`), Render Interpolation (`render_interpolation`), and FPS Limit preset cycling (`Без лим. / 30 / 60 / 90 / 120 / 144 / 240`) alongside the 4 existing debug checkboxes above Clear Traffic and Light Inspector, synchronize all presentation/graphics settings with `openkor.ini` (leaving `dev_menu.ini` strictly for debug flags and `[BOOKMARKS]`), and emit typed `UiAction`s whenever changed.

#### Scenario: Two-column Tab 5 controls stay inside bounds, emit actions, and round-trip INI
- **WHEN** the user activates VSync, toggles Render Interpolation, or cycles the FPS Limit button in `dev_menu` Tab 5 (`Отладка`) at minimum (`440 px`) or default (`540 px`) panel height
- **THEN** all Tab 5 checkboxes, buttons, and Light Inspector boxes have non-overlapping hitboxes inside the panel, `dev_menu` emits `UiAction::SetPresentationPacing { vsync, max_fps, render_interpolation }`, and changes round-trip cleanly in `openkor.ini` (never clobbering CLI overrides and keeping `dev_menu.ini` debug-only)

### Requirement: Dev Menu Tab 5 MSAA Preset Control and INI Persistence
`DevMenuState` SHALL store `msaa_samples` (default `1`) and `supported_msaa_mask` (default `1x`/`2x`/`4x`), persist `[GRAPHICS] msaa=<1|2|4>` in `openkor.ini` via `Vfs` without overwriting disk when a CLI override is active, and place a non-overlapping MSAA preset button (`MSAA: Выкл / 2x / 4x`) on Tab 5 that cycles only through adapter-supported sample counts and emits `UiAction::SetMsaaSamples(u32)`.

#### Scenario: Tab 5 MSAA button cycles only supported presets and isolates CLI overrides
- **WHEN** `DevMenuState` has `supported_msaa_mask` allowing `{1, 4}` (no `2x`) and the user clicks the Tab 5 MSAA button twice, and in a separate session a CLI override sets `msaa = 4` over persisted `msaa = 1` before saving unrelated flags
- **THEN** clicking the button cycles `1 -> 4 -> 1` without getting trapped at `1x`, emits `UiAction::SetMsaaSamples(4)` then `UiAction::SetMsaaSamples(1)`, overlaps zero existing Tab 5 widgets, and preserves `msaa=1` in `openkor.ini` during an active CLI override until explicitly modified in Tab 5 or `OpenKorGraphics`

## ADDED Requirements

### Requirement: Unified `openkor.ini` User Settings with Non-Destructive Migration
`crates/openkor-ui` SHALL persist OpenKOR user preferences (`[GRAPHICS]` preset/msaa/render_scale_pct/no_lod/draw_distance_pct, `[DISPLAY]` vsync/max_fps/render_interpolation, `[HUD]` top_gap_px/scale_pct, `[TOUCH]` steer_mode/safe_inset_px) in `openkor.ini` via `openkor-formats::ini` and `Vfs` without writing OpenKOR keys to `TRUCK.INI`, performing a one-time non-destructive migration from legacy `dev_menu.ini` user keys inside `UiController::load_mess` when `openkor.ini` does not exist.

#### Scenario: First-run migration imports legacy dev_menu.ini user keys into openkor.ini without losing bookmarks
- **WHEN** `UiController::load_mess` loads a `Vfs` containing legacy `dev_menu.ini` (with `vsync=0`, `max_fps=144`, `msaa=4`, `hud_scale_pct=85`, `touch_steer_mode=slider`, `mini_hud=1`, and `[BOOKMARKS]`) and no `openkor.ini`
- **THEN** user preferences populate from `dev_menu.ini` and write atomically to `openkor.ini` (retaining migrated values in memory even if the `Vfs` is read-only), malformed integer values fall back to safe defaults rather than clamping `0`, subsequent `dev_menu.ini` writes store only `[DEBUG]` debug flags (`mini_hud`, `world_traffic`, `world_lights`, `wireframe`) and `[BOOKMARKS]`, per-field CLI overrides (including `preset`) and adapter MSAA clamping never clobber persisted `openkor.ini` values when unrelated settings are saved, and `TRUCK.INI` remains untouched

### Requirement: In-Game Pure-Rust OpenKOR Graphics Settings Screen
`crates/openkor-ui` SHALL unify Main Menu `GraphicsOptions` (inside the Main Menu ring with retail `LOAD.RES` arrows/scrollbar/`c\def`/`g\canc`) and in-game `OpenKorGraphics` (from `EscMenu`/`MpEscMenu` with `Esc16` scrollbar) around a scrollable settings list supporting keyboard, mouse (+ wheel), gamepad, and touch for presets (`Classic`/`Low`/`Medium`/`High`/`Ultra`/`Custom`), MSAA, Render Scale, No LOD, Draw Distance, retail `grf`/`dtl`, VSync, FPS Cap, and Interpolation.

#### Scenario: Opening OpenKOR Graphics from Main Menu and ESC/MP ESC applies presets and persists settings
- **WHEN** the user opens Graphics directly from the Main Menu ring, from singleplayer `EscMenu`, or from multiplayer `MpEscMenu` (with keyboard, gamepad, mouse/wheel, or touch), scrolls through the list, selects a preset (e.g. `Classic` or `High`), tweaks Render Scale, No LOD, or retail `grf`/`dtl` (switching preset to `Custom` for OpenKOR graphics tweaks), and uses Default (`c\def`), Cancel (`g\canc`), or Back/`Esc`
- **THEN** preset selection applies coherent Phase 1 graphics defaults (clearing graphics CLI shadows) and emits typed graphics/pacing `UiAction`s immediately, MSAA cycles only adapter-supported values via `supported_msaa_mask`, manual tweaks switch the preset badge to `Custom`, `openkor.ini` persists atomically via `Vfs` while retail `grf`/`dtl` persist to `TRUCK.INI` (`video` untouched), Main Menu `g\canc` restores pre-entry snapshot, scrolling and pointer/touch hit-testing honor centered `FullViewport` widths, multiplayer `MpEscMenu` keeps simulation unpaused, and Back/`Esc` returns cleanly to `MainMenu`, `EscMenu`, or `MpEscMenu`
