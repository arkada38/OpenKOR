## ADDED Requirements

### Requirement: Reflection Quality Setting in `openkor.ini`, Atomic `SetOpenKorGraphics`, and Graphics Settings Screen
`crates/openkor-ui` SHALL persist `[GRAPHICS] reflections=<off|low|medium|high|ultra>` in `openkor.ini` via `Vfs` without touching `TRUCK.INI` (with preset defaults, pre-Phase-5 INI upgrade, and non-destructive CLI shadow tracking), carry `reflections` atomically in `UiAction::SetOpenKorGraphics`, expose `"Отражения"` in unified Graphics Settings, and switch `preset` to `Custom` on manual edits.

#### Scenario: Presets, legacy INI migration, CLI reflections override, and manual toggles synchronize ReflectionQuality cleanly
- **WHEN** `openkor-ui` loads a pre-Phase-5 `openkor.ini` with `preset=High` and no `reflections=` key, applies `Classic`/`Low`/`Medium`/`High`/`Ultra` presets, manually steps `"Отражения"`, applies a CLI `--reflections` override, saves unrelated settings, and reloads in a fresh session
- **THEN** missing `reflections=` defaults from `preset` (`High -> High`), each preset sets its matching `ReflectionQuality`, manual stepping switches `preset` to `Custom` and emits atomic `UiAction::SetOpenKorGraphics` carrying the updated `reflections`, active CLI overrides do not clobber disk `reflections=`, `openkor.ini` round-trips cleanly, and `TRUCK.INI` remains untouched

### Requirement: Puddle Mask and Roughness Debug View Modes in Dev Menu Tab 5
`DevMenuState` SHALL extend transient `RenderDebugView` with `PuddleMask` (`"Лужи"`) and `Roughness` (`"Шерохов."`) cycled in `F11` Tab 5 (`Отладка`: `Выкл` → `Кластеры` → `Глубина` → `Каскады` → `Атлас` → `Лужи` → `Шерохов.` → `Выкл`), emitting `UiAction::SetRenderDebugView` without hitbox overlap or label clipping at minimum (`620×440`) and default (`540 px` height) panel sizes and always resetting to `Off` on startup.

#### Scenario: Dev Menu Tab 5 cycles through PuddleMask and Roughness cleanly without persisting debug state
- **WHEN** the user activates `"Отладка рендера"` seven times on `dev_menu` Tab 5 (`Отладка`) at `620×440` and default panel sizes
- **THEN** the control cycles `Off -> LightClusterHeatmap -> LinearDepth -> ShadowCascades -> ShadowAtlas -> PuddleMask -> Roughness -> Off`, emits matching `UiAction::SetRenderDebugView` actions with zero overlapping hitboxes or clipped labels, and leaves `openkor.ini` and `dev_menu.ini` free of debug-view keys
