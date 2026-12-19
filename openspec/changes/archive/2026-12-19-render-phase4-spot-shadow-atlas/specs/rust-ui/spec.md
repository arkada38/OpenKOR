# Spec Delta: rust-ui

## ADDED Requirements

### Requirement: Shadow Atlas Preview Debug View Mode in Dev Menu Tab 5
`DevMenuState` SHALL extend transient `RenderDebugView` with `ShadowAtlas` (`"Атлас"`) cycled in `F11` Tab 5 (`Отладка`: `Выкл` → `Кластеры` → `Глубина` → `Каскады` → `Атлас` → `Выкл`), emitting `UiAction::SetRenderDebugView(RenderDebugView::ShadowAtlas)` without hitbox overlap at `440 px` or `540 px` panel heights and always resetting to `Off` on startup (never persisted to `openkor.ini` or `dev_menu.ini`).

#### Scenario: Dev Menu Tab 5 cycles through ShadowAtlas cleanly without persisting debug state
- **WHEN** the user activates `"Отладка рендера"` five times on `dev_menu` Tab 5 (`Отладка`) at `440 px` and `540 px` panel heights
- **THEN** the control cycles `Off -> LightClusterHeatmap -> LinearDepth -> ShadowCascades -> ShadowAtlas -> Off`, emits matching `UiAction::SetRenderDebugView` actions with zero overlapping hitboxes, and leaves `openkor.ini` and `dev_menu.ini` free of debug-view keys
