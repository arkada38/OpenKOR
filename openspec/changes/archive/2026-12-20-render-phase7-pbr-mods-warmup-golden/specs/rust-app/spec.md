# rust-app Delta Specification — Phase 7.3

## ADDED Requirements

### Requirement: Live Mod PBR Overlay Wiring, Mode-Aware Loading Warmup, and Oracle Invariance
`LiveWorldRenderer` and `LiveGameSession` SHALL pass active graphics mode (`Classic` vs modern) and mod PBR-sidecar presence into loading-screen PSO pre-warming (`GpuLoadStep::WarmupGpuScene`), merge stacked `--mod-dir` `materials.ini` files and resolve sidecar PBR PNG maps through `Vfs` without altering simulation state or `openkor-oracle` parity.

#### Scenario: Stacked --mod-dir PBR overrides and mode-aware loading warmup preserve Oracle v2 determinism
- **WHEN** `LiveGameSession` initializes with stacked `--mod-dir` overlays containing layered `materials.ini` overrides and sidecar `*_normal.png` / `*_roughness.png` / `*_metallic.png` / `*_emissive.png` maps and executes `GpuLoadStep::WarmupGpuScene` under both `Classic` and modern presets
- **THEN** `WarmupGpuScene` pre-warms the active preset's PSOs (including `ForwardHemi` cabin PSOs and PBR variants when sidecars are active), stacked `materials.ini` rules merge in `--mod-dir` order, sidecar PBR maps apply strictly as presentation overlays, and headless/live `openkor-oracle` simulation state remains bit-exact unchanged
