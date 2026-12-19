# Spec Delta: rust-ui

## ADDED Requirements

### Requirement: Clustered Lighting Preference in `openkor.ini` and Graphics Settings UI
`crates/openkor-ui` SHALL persist `[GRAPHICS] clustered_lighting=<0|1>` in `openkor.ini` via `openkor-formats::ini` and `Vfs` (defaulting to `false` on `Classic` and `true` on `Low`/`Medium`/`High`/`Ultra`, without touching `TRUCK.INI`), expose an `"Освещение: Классика / Кластерное"` row in the unified Main Menu and ESC/MP ESC Graphics Settings screen, and switch the preset badge to `Custom` when toggled manually.

#### Scenario: Presets and manual toggles synchronize clustered_lighting and persist cleanly in openkor.ini
- **WHEN** the user selects `Classic` vs `High` in Graphics Settings, then manually toggles `"Освещение"`, saves to `openkor.ini`, and reloads settings in a fresh session
- **THEN** `Classic` sets `clustered_lighting = false`, `Low`/`Medium`/`High`/`Ultra` set `clustered_lighting = true`, toggling manually switches `preset` to `Custom` and emits a typed `UiAction`, `openkor.ini` round-trips `[GRAPHICS] clustered_lighting` cleanly, and `TRUCK.INI` remains untouched

### Requirement: Transient Render Debug View Toggle in Dev Menu Tab 5
`DevMenuState` SHALL expose a transient `RenderDebugView` selector (`Выкл` / `Кластеры` / `Глубина`) on Tab 5 (`Отладка`) that fits cleanly without hitbox overlap at minimum (`440 px`) and default (`540 px`) panel heights, emits a typed `UiAction::SetRenderDebugView` on activation, and always resets to `Off` on startup (never persisted to `openkor.ini` or `dev_menu.ini`).

#### Scenario: Dev Menu Tab 5 cycles render debug view cleanly without overlapping existing controls
- **WHEN** the user opens `dev_menu` Tab 5 (`Отладка`) at `440 px` and `540 px` heights and activates the `"Отладка рендера"` button three times
- **THEN** the control cycles `Off -> LightClusterHeatmap -> LinearDepth -> Off`, emits matching `UiAction::SetRenderDebugView` events, has zero hitbox overlap with existing Tab 5 widgets or Light Inspector / Pass Timings panels, and does not persist debug view state into `openkor.ini` or `dev_menu.ini`
