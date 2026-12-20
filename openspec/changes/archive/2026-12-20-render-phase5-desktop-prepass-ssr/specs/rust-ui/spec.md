## ADDED Requirements

### Requirement: Normals and SSRConfidence Debug View Modes in Dev Menu Tab 5
`DevMenuState` SHALL extend transient `RenderDebugView` cycling in `F11` Tab 5 (`Отладка`) with `Normals` (`"Нормали"`) and `SSRConfidence` (`"SSR"`) after `Roughness` (`Выкл` → `Кластеры` → `Глубина` → `Каскады` → `Атлас` → `Лужи` → `Шерохов.` → `Нормали` → `SSR` → `Выкл`), emitting `UiAction::SetRenderDebugView` without hitbox overlap or label clipping at minimum (`620×440`) and default (`760×540`) panel sizes and never persisting debug state.

#### Scenario: Dev Menu Tab 5 cycles through Normals and SSRConfidence cleanly without persisting debug state
- **WHEN** the user activates `"Отладка рендера"` nine times on `dev_menu` Tab 5 (`Отладка`) at `620×440` and `760×540` panel sizes
- **THEN** the control cycles `Off -> LightClusterHeatmap -> LinearDepth -> ShadowCascades -> ShadowAtlas -> PuddleMask -> Roughness -> Normals -> SSRConfidence -> Off`, emits matching `UiAction::SetRenderDebugView` actions with zero overlapping hitboxes or clipped labels, and leaves `openkor.ini` and `dev_menu.ini` free of debug-view keys
