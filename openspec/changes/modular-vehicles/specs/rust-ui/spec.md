# rust-ui Specification (Delta: modular-vehicles)

## ADDED Requirements

### Requirement: Dynamic CB Radio Vehicle Order Catalog Beyond 27 Retail Models and 4 Colors
`CbVehicleOrderSnapshot` and `EconomyDialog` SHALL support dynamic orderable vehicle counts (`total_models >= 27`) and per-vehicle color counts (`total_colors >= 1`), introduce `UiPackId::VfsPng` with constructor `UiImageRef::vfs_png(path)`, and render an optional VFS PNG thumbnail (`preview_vfs_path`) aspect-fitted inside the CB Radio truck-order preview rectangle, falling back cleanly to the retail `.msk` sprite when absent or unreadable.

#### Scenario: CB Radio order dialog cycles past 27 models, steps dynamic colors, and fits VFS PNG previews
- **WHEN** `CbVehicleOrderSnapshot` reports `total_models = 29`, `total_colors = 3`, `model_idx = 27`, and `preview_vfs_path = Some("vehicles/kamaz_custom/preview.png")`
- **THEN** model arrows wrap modulo `29`, color arrows wrap modulo `3`, the preview renders aspect-fitted inside the card bounds via `UiPackId::VfsPng` (or falls back to `mask_name` on missing/corrupt PNG), and retail 27-model / 4-color behavior stays identical with no buyable mods
