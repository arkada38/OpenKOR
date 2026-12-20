## ADDED Requirements

### Requirement: Automatic HiDPI 3D Render Scale Option in `openkor.ini`, Presets, and Graphics Settings
`crates/openkor-ui` SHALL support `RENDER_SCALE_PCT_AUTO = 0` (`"Авто"` in Graphics Settings Row 1; serialized as `render_scale_pct=auto` in `openkor.ini`, parsing `"auto"` and `"0"`), default `Medium`/`High`/`Ultra` presets to `RENDER_SCALE_PCT_AUTO` (keeping `Classic` at `100%` and `Low` at `75%`), preserve `Auto` across `OpenKorCliShadow` overrides, and carry `auto_render_scale: bool` in `UiAction::SetOpenKorGraphics`.

#### Scenario: Auto render scale round-trips in openkor.ini, preserves CLI shadows, and steps cleanly in Graphics Settings
- **WHEN** `OpenKorSettings` applies `Classic`, `Low`, `Medium`, `High`, and `Ultra`, encodes and parses `openkor.ini` (`render_scale_pct=auto` and explicit `render_scale_pct=85`), applies a CLI `--render-scale 0.75` override over persisted `auto`, and steps Graphics Settings Row 1 (`"Масштаб рендера"`)
- **THEN** `Classic` sets `100%`, `Low` sets `75%`, `Medium`/`High`/`Ultra` set `RENDER_SCALE_PCT_AUTO` (`"Авто"`), `openkor.ini` round-trips `render_scale_pct=auto` cleanly without touching `TRUCK.INI`, CLI `--render-scale` does not clobber persisted `auto` when saving unrelated settings, and stepping Row 1 emits `UiAction::SetOpenKorGraphics` with accurate `auto_render_scale` and `render_scale`
