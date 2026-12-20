## ADDED Requirements

### Requirement: Phase 6.2 Atmosphere, Tire Smoke, Unified Zoom, and Map Scale Preferences in `openkor.ini` and Graphics UI
`crates/openkor-ui` SHALL persist `[GRAPHICS] atmospheric_fog=<0|1>`, `tire_smoke=<0|1>`, `[DISPLAY] unified_zoom=<0|1>`, `zoom_xpyramid=<1.00..=2.40>` (stored as `zoom_xpyramid_centi: u32` preserving `Eq`), and `[HUD] map_line_width_pct=<75..=200>`, `map_icon_scale_pct=<75..=175>` in `openkor.ini` via `Vfs` without touching `TRUCK.INI` (deriving legacy defaults from `preset`), and append 5 scrollable rows (`15..=19`) to Graphics Settings.

#### Scenario: Presets, legacy INI migration, and manual Graphics Settings controls synchronize Phase 6.2 preferences cleanly
- **WHEN** `openkor-ui` loads a pre-Phase-6.2 `openkor.ini` (`preset=High`, missing Phase 6.2 keys), cycles presets (`Classic`, `Low`, `Medium`, `High`, `Ultra`), adjusts rows `15..=19` (`"Атмосферный туман"`, `"Дым от шин"`, `"Единый зум (Home/End)"`, `"Толщина дорог карты"`, `"Масштаб иконок карты"`), saves, and reloads
- **THEN** missing keys derive cleanly (`Classic` -> `atmospheric_fog=false, tire_smoke=false`; `Low..=Ultra` -> `atmospheric_fog=true, tire_smoke=true`; `unified_zoom=false`, `zoom_xpyramid_centi=160`, `map_line_width_pct=100`, `map_icon_scale_pct=100`), manual `[GRAPHICS]` toggles switch `preset` to `Custom`, `[DISPLAY]`/`[HUD]` rows preserve `preset`, existing rows `0..=14` keep their exact indices, `openkor.ini` round-trips cleanly, and `TRUCK.INI` remains untouched

### Requirement: Configurable Full-Map and Minimap Road Thickness and Icon/Label Scaling
`HudState` (`draw_retail_map`) SHALL scale full-map and minimap road line thickness by `map_line_width_pct / 100.0` (clamped `0.75..=2.0`) and scale map town/service/vehicle/present icons, labels, and label offsets by `map_icon_scale_pct / 100.0` (clamped `0.75..=1.75`) on top of the viewport base scale, keeping `100%` bit-identical to retail proportions.

#### Scenario: Map and minimap draw lists reflect configured road thickness and icon/label scale while preserving 100% parity
- **WHEN** `draw_retail_map` renders both full-map and minimap snapshots at `map_line_width_pct = 100 / 150` and `map_icon_scale_pct = 100 / 150`
- **THEN** at `100%` road thickness and icon/label scale match existing baseline values exactly, at `150%` emitted `UiDrawCmd::Line` thickness and icon/text scales multiply by `1.5×` with proportionally offset labels, and minimap scissor bounds remain strictly enforced
