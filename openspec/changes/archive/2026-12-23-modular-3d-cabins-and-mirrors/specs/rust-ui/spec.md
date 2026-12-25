# Spec Delta

## ADDED Requirements

### Requirement: Dev Hot-Reload Shortcut (`Ctrl+F5`) and Transient Cabin Auto-Reload Toggle in Tab 5
`UiInputEvent::Key` SHALL carry `ctrl: bool`, `UiController::handle_input` SHALL intercept `Ctrl+F5` before `dev_menu.open` and `CbRadio` to emit `UiAction::DevReloadMaterials`, and `DevMenuState` SHALL split `F11` Tab 5 row `cy + 158` into compact `MSAA` (`116 px`), `"Reload PBR/Каб"` (`124 px`), and transient `[x] АвтоКаб` (`101 px`, `UiAction::SetDevCabinAutoReload(bool)`) controls that reset on `on_world_unloaded()` and never persist to `TRUCK.INI` or `openkor.ini`.

#### Scenario: Ctrl+F5 and Tab 5 reload controls work cleanly at 620x440 and 760x540 without conflicts or config writes
- **WHEN** `UiController` receives `Ctrl+F5` (both during normal driving without opening `CbRadio` and while `F11` is open) and bare `F5` (still opening `CbRadio`), and `DevMenuState` renders `F11` Tab 5 at minimum (`620×440`) and default (`760×540`) sizes, clicks `"Reload PBR/Каб"` and `[x] АвтоКаб`, and calls `on_world_unloaded()`
- **THEN** `Ctrl+F5` and `"Reload PBR/Каб"` emit `UiAction::DevReloadMaterials` without triggering `CbRadio`, `[x] АвтоКаб` emits `UiAction::SetDevCabinAutoReload(true)`, all three controls fit within `353 px` with zero hitbox overlap or label clipping while preserving `box_y = cy + 216` (`box_h >= 110 px`), neither `TRUCK.INI` nor `openkor.ini` is modified, and `on_world_unloaded()` resets the flag to `false`
