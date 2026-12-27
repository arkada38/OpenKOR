## ADDED Requirements

### Requirement: Tab 5 Multi-Select Render Debug Pills, Freeze Controls, and Enriched Light Inspector
`dev_menu` Tab `5. Рендер` SHALL support toggling up to `4` simultaneous `RenderDebugView` modes (including `Пересвет`) via a transient `u32` mask plus `Только SSR`, `Замор. CSM`, `Замор. Probe`, `3D-боксы` (persisted in `dev_menu.ini` `[DEBUG]`), and `3D-каскады` (transient) without overlap at `620×440`, display a `ClusterLightStats` summary above the Light Inspector, enrich rows with origin/fate/distance/hits, and support clickable row selection.

#### Scenario: Multi-select debug pills, freeze toggles, `world_boxes` persistence, and clickable light selection work at 620x440
- **WHEN** the user toggles two debug view pills (`Нормали`, `Пересвет`), clicks `Только SSR` / `Замор. CSM` / `Замор. Probe`, toggles `3D-боксы` / `3D-каскады`, and clicks a light row on Tab `5. Рендер` at `620×440`
- **THEN** all Tab 5 controls are non-overlapping inside the content rect, `DevMenuState` emits `UiAction::SetRenderDebugMask` (capped at `4` views) and `UiAction::SetDevRenderOverrides`, `world_boxes` round-trips cleanly in `dev_menu.ini` `[DEBUG]` while transient overrides reset on `Сбросить всё` and world unload, and the clicked light row is selected.

### Requirement: Persistent Tile-Legend, Vehicle Box Labels, and Projected 3D Wireframe Overlays
`DevMenuState::draw_persistent_overlays` SHALL draw per-tile title/color-legend badges and 1 px tile dividers whenever `render_debug_mask != 0`, render `HudSnapshot::dev_box_labels` when `world_boxes` is enabled (independently of `world_traffic`), and draw projected 3D wireframe lines from `HudSnapshot::dev_world_lines` via `UiDrawList::line` even while the `F11` window is closed.

#### Scenario: Persistent overlays render tile legends, box labels, and 3D wireframe lines cleanly
- **WHEN** `render_debug_mask` selects `1`, `2`, or `4` debug views, `world_boxes` is enabled with `world_traffic` disabled, and `HudSnapshot::dev_world_lines` + `dev_box_labels` are populated
- **THEN** `draw_persistent_overlays` emits dark-backed tile labels matching the exact `1`/`2×1`/`2×2` screen layout, tile divider lines, vehicle offset labels, and all `UiDrawList::line` segments without clipping errors or requiring `dev_menu.open`.
