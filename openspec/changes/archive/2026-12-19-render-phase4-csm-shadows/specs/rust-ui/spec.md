# Spec Delta: rust-ui

## ADDED Requirements

### Requirement: Shadow Quality Setting in `openkor.ini`, Atomic `SetOpenKorGraphics`, and Graphics Settings Screen
`crates/openkor-ui` SHALL persist `[GRAPHICS] shadows=<off|low|medium|high|ultra>` in `openkor.ini` via `Vfs` without touching `TRUCK.INI` (deriving legacy defaults from `preset` and honoring non-destructive CLI overrides), carry `shadows` atomically in `UiAction::SetOpenKorGraphics`, map presets (`Classic -> Off`, `Low -> Low`, `Medium -> Medium`, `High -> High`, `Ultra -> Ultra`), expose `"Тени"` in Graphics Settings, and switch `preset` to `Custom` on manual edits.

#### Scenario: Presets, legacy INI migration, CLI shadows, and manual toggles synchronize ShadowQuality cleanly
- **WHEN** `openkor-ui` loads a pre-Phase-4 `openkor.ini` with `preset=High` and no `shadows=` key, applies `Classic`/`Low`/`Medium`/`High`/`Ultra` presets, manually steps `"Тени"`, applies a CLI `--shadows` override, saves unrelated settings, and reloads in a fresh session
- **THEN** missing `shadows=` defaults from `preset` (`High -> High`), each preset sets its matching `ShadowQuality`, manual stepping switches `preset` to `Custom` and emits atomic `UiAction::SetOpenKorGraphics` carrying the updated `shadows`, active CLI overrides do not clobber disk `shadows=`, `openkor.ini` round-trips cleanly, and `TRUCK.INI` remains untouched

### Requirement: Shadow Cascades Debug View Mode in Dev Menu Tab 5
`DevMenuState` SHALL extend transient `RenderDebugView` with `ShadowCascades` (`Каскады`) cycled in `F11` Tab 5 (`Отладка`: `Выкл` → `Кластеры` → `Глубина` → `Каскады` → `Выкл`), emitting `UiAction::SetRenderDebugView` without hitbox overlap at `440 px` or `540 px` panel heights and always resetting to `Off` on startup (never persisted to `openkor.ini` or `dev_menu.ini`).

#### Scenario: Dev Menu Tab 5 cycles through ShadowCascades cleanly without persisting debug state
- **WHEN** the user activates `"Отладка рендера"` four times on `dev_menu` Tab 5 (`Отладка`) at `440 px` and `540 px` heights
- **THEN** the control cycles `Off -> LightClusterHeatmap -> LinearDepth -> ShadowCascades -> Off`, emits matching `UiAction::SetRenderDebugView` actions with zero overlapping hitboxes, and leaves `openkor.ini` and `dev_menu.ini` free of debug-view keys
