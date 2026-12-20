## ADDED Requirements

### Requirement: Bloom, Ambient Occlusion, and FXAA Preferences in `openkor.ini`, Atomic `SetOpenKorGraphics`, and Graphics Settings Screen
`crates/openkor-ui` SHALL persist `[GRAPHICS] bloom=<0|1>`, `ao=<0|1>`, and `fxaa=<0|1>` in `openkor.ini` via `Vfs` without touching `TRUCK.INI` (deriving legacy defaults from `preset` with CLI shadow tracking), carry all three atomically in `UiAction::SetOpenKorGraphics`, apply preset defaults (`Classic`: off; `Low`/`Medium`: `bloom+fxaa`; `High`/`Ultra`: `bloom+ao[Desktop]+fxaa`), expose 3 toggle rows in Graphics Settings, and switch `preset` to `Custom` on manual edits.

#### Scenario: Presets, legacy INI migration, CLI shadows, and manual Graphics Settings toggles synchronize bloom, ao, and fxaa cleanly
- **WHEN** `openkor-ui` loads a pre-Phase-6 `openkor.ini` containing `preset=High` and no `bloom=`/`ao=`/`fxaa=` keys, cycles presets (`Classic`, `Low`, `Medium`, `High`, `Ultra`), toggles `"Свечение (Bloom)"`, `"Затенение (AO)"`, and `"FXAA (при MSAA Выкл)"`, applies CLI overrides for `--bloom`/`--ao`/`--fxaa`, saves unrelated settings, and reloads in a fresh session
- **THEN** missing keys derive cleanly from `preset` (`Classic` -> all false; `Low`/`Medium` -> `bloom=true, ao=false, fxaa=true`; `High`/`Ultra` -> `bloom=true, ao=!android, fxaa=true`), manual toggles switch `preset` to `Custom` and emit atomic `UiAction::SetOpenKorGraphics` carrying updated `bloom`/`ao`/`fxaa` (while stepping `"Затенение (AO)"` on Android is a clean no-op keeping `ao=false`), active CLI overrides do not overwrite persisted `openkor.ini` values when unrelated keys save, `openkor.ini` round-trips cleanly, and `TRUCK.INI` remains untouched

### Requirement: AmbientOcclusion Debug View Mode in Dev Menu Tab 5
`DevMenuState` SHALL extend transient `RenderDebugView` cycling in `F11` Tab 5 (`Отладка`) with `AmbientOcclusion` (`"AO"`) after `SSRConfidence` (`Выкл` → `Кластеры` → `Глубина` → `Каскады` → `Атлас` → `Лужи` → `Шерохов.` → `Нормали` → `SSR` → `AO` → `Выкл`), emitting `UiAction::SetRenderDebugView(RenderDebugView::AmbientOcclusion)` without hitbox overlap or label clipping at minimum (`620×440`) and default (`760×540`) panel sizes and never persisting debug state.

#### Scenario: Dev Menu Tab 5 cycles through AmbientOcclusion cleanly without persisting debug state
- **WHEN** the user activates `"Отладка рендера"` ten times on `dev_menu` Tab 5 (`Отладка`) at `620×440` and `760×540` panel sizes
- **THEN** the control cycles `Off -> LightClusterHeatmap -> LinearDepth -> ShadowCascades -> ShadowAtlas -> PuddleMask -> Roughness -> Normals -> SSRConfidence -> AmbientOcclusion -> Off`, emits matching `UiAction::SetRenderDebugView` actions with zero overlapping hitboxes or clipped labels, and leaves `openkor.ini` and `dev_menu.ini` free of debug-view keys
