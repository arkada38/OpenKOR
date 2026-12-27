# rust-ui Delta Specification

## MODIFIED Requirements

### Requirement: Dedicated Profiler Tab (`6. Профайлер`) and Multi-Mode Detachable Profiler HUD Overlay
`DevMenuState` SHALL provide Tab 6 (`6. Профайлер`) with a frametime graph, rolling stats, CPU/GPU bottleneck badge (using `swap_acquire_ms` when available), phase breakdown (including `Acq` swapchain acquire wait), GPU timeline, scrollable pass table, VRAM/resource stats, and `Freeze`/`Сброс`/`Экспорт Trace` controls, plus a persistent `ProfilerHudMode` (`Off`, `Compact`, `Graph`, `Detailed`) persisted in `dev_menu.ini` (migrating legacy `mini_hud=1` regardless of key order).

#### Scenario: Profiler tab controls and detachable HUD overlay modes function independently of open F11 window
- **WHEN** the user cycles `ProfilerHudMode` through `Off -> Compact -> Graph -> Detailed -> Off`, closes `F11` (both in-game and on front-end/loading screens), saves/reloads `dev_menu.ini` (including `profiler_hud=2` followed by `mini_hud=1`, and legacy `mini_hud=1` with no `profiler_hud`), and on Tab 6 inspects `swap_acquire_ms` / bottleneck classification and activates `Freeze`, `Сброс`, and `Экспорт Trace`
- **THEN** closing `F11` keeps the chosen HUD overlay rendering cleanly across gameplay and front-end screens (`Compact` = metrics bar, `Graph` = metrics + live frametime sparkline, `Detailed` = metrics + sparkline + CPU/GPU top passes), Tab 6 displays `Acq` inside the phase breakdown and classifies `VSync / Cap` accurately from `swap_acquire_ms`, `profiler_hud` takes precedence over `mini_hud` regardless of INI line order while legacy `mini_hud=1` migrates to `Compact`, and Tab 6 emits `UiAction::SetDevProfilerFrozen(bool)`, `UiAction::DevResetProfilerStats`, and `UiAction::DevExportProfileTrace`.
