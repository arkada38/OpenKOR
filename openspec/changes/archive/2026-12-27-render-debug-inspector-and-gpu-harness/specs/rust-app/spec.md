## ADDED Requirements

### Requirement: Live Wiring for Tiled Debug Mask, Freeze Controls, Cluster Telemetry, and 3D Wireframes
`LiveGameSession` and `LiveWorldRenderer` SHALL wire `SetRenderDebugMask`, `ssr_only`, `freeze_csm`, and `freeze_env_probe` (preserving existing GPU cascades/cubemaps and invalidating caches on unfreeze), lazily compute `ClusterLightStats` and enriched `DevLightInspectRow` entries, and project 3D wireframes (selected light even when `F11` closes, vehicle physics-vs-visual OBBs + `dev_box_labels`, CSM bounds) while keeping `openkor-oracle` bit-exact.

#### Scenario: Freeze toggles, cluster stats, and 3D wireframes preserve Oracle invariance
- **WHEN** `LiveGameSession` enables `freeze_csm`, `freeze_env_probe`, `ssr_only`, `world_boxes`, `world_shadow_frusta`, selects an active light, closes `F11`, and later unfreezes CSM/EnvProbe
- **THEN** CSM cascades and EnvProbe faces stay frozen (ignoring weather snaps) until unfrozen (which invalidates both caches), the selected light wireframe and `dev_box_labels` remain visible after closing `F11`, `ClusterLightStats` populates lazily, and `openkor-oracle` stays bit-exact.

### Requirement: Offscreen CLI Benchmark and GPU Regression Harness (`openkor --benchmark` and `tools/gpu_harness.py`)
`openkor` SHALL accept `--benchmark <cutscene_id|list>`, `--out-dir`, `--max-frames`, `--shot-every`, `--export-trace`, `--no-readback`, `--magenta`, and `--debug-view`, short-circuiting `--benchmark list` before VFS/GPU init, stepping built-in cutscenes offscreen at 60 Hz with clean deterministic overlays, and writing `report.json`, `frametimes.csv`, optional `trace.json`, and PNG snapshots; `tools/gpu_harness.py` SHALL provide stdlib-only `run`, `compare`, and `magenta` commands.

#### Scenario: CLI benchmark and Python harness produce verifiable deterministic reports and pixel diffs
- **WHEN** `openkor` runs with `--benchmark list` or `--benchmark yuzhny_night_rain --max-frames 8 --shot-every 4 --out-dir <dir> --export-trace --magenta`, and `tools/gpu_harness.py compare` and `magenta` inspect two output directories
- **THEN** `--benchmark list` prints IDs without opening VFS/GPU, `--benchmark` suppresses live-wallclock HUD/scenario banners for deterministic `img_hash`, writes valid `report.json`, `frametimes.csv`, `trace.json`, and `shot_*.png`, `compare` decodes filtered PNGs and emits `A | B | diff`, and `magenta` writes `_hl.png`.
