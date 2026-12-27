# Proposal

## Why

OpenKOR recently landed a multi-track TBDR profiler and modular `F11` `dev_menu`, but deep visual and GPU regression debugging still has three blind spots compared to mature workflows like `king_enhanced`:
1. `RenderDebugView` only cycles a single fullscreen view at a time, lacks HDR overexposure inspection, SSR-only isolation, and CSM/EnvProbe freezing for `Free Cam` inspection.
2. The `5. Рендер` light inspector shows a flat list without light origin/fate, clustered-culling overflow telemetry, or 3D world-space wireframes (light cones/spheres, CSM cascade bounds, and vehicle physics-vs-visual bounding boxes).
3. Automated GPU visual regression testing and CLI cutscene benchmarking (`--benchmark <cutscene>` from `docs/ROADMAP.md` Phase 3) do not yet exist: there is no automated per-frame image/state hashing, side-by-side `A | B | diff` image comparison, or `--magenta` undrawn-pixel / redundant-clear detector.

## What Changes

1. **Tiled Multi-View `RenderDebugView`, `Overexposure`, `SsrOnly`, and CSM/EnvProbe Freeze (`openkor-render`, `openkor-ui`, `openkor-app`)**:
   - Add `RenderDebugView::Overexposure` (`10`) in Pass 9 `resolve_post.wgsl` (pre-tonemap linear HDR peak heatmap: `<= 1` grayscale, `1..2` yellow, `2..4` orange, `4..8` red, `> 8` violet) while keeping normal frames at zero per-frame `queue.write_buffer`.
   - Support a `u32` `RenderDebugMask` selecting up to `4` active views (`1` = fullscreen, `2` = `2×1` split, `3..=4` = `2×2` grid) in a single render pass across `scene_3d.wgsl`, `ssr_composite.wgsl`, `resolve_post.wgsl`, and `spot_atlas_preview.wgsl` (preserving existing single-view `set_render_debug_view` API and `ShadowAtlas` corner placement), with per-tile titles, color legends, and 1 px dividers drawn by `openkor-ui`.
   - Add transient `ssr_only`, `freeze_csm`, and `freeze_env_probe` flags to `DevRenderOverrides` / `DevRenderPassBypass` (`5. Рендер` tab, never persisted to INI, reset on world unload): `ssr_only` zeroes EnvProbe fallback on reflective surfaces so SSR misses are immediately visible; `freeze_csm` and `freeze_env_probe` hold the last GPU shadow cascades / environment cubemap across `Free Cam` movement.

2. **Light Inspector Upgrade, Cluster Overflow Telemetry, and 3D World Wireframe Overlays (`openkor-render`, `openkor-ui`, `openkor-app`)**:
   - Add an on-demand CPU analytical mirror of `light_cull.wgsl` (`compute_cluster_light_stats`) in `openkor-render` reporting `ClusterLightStats` (`active_clusters`, `total_assignments`, `peak_lights_per_cluster`, `overflow_clusters`, `dropped_assignments`, and per-light `cluster_hits`) with zero GPU readback stalls, zero atomics, and `<= 2` SSBOs/stage preserved; also highlight saturated clusters (`>= 63`) in magenta inside `LightClusterHeatmap`.
   - Upgrade `DevLightInspectRow` and Tab `5. Рендер` with light `origin`, `fate` (`Кластер` / `Отброш.` / `Слот N` / `Dir`), distance, `cluster_hits`, cluster overflow banner, and clickable row selection.
   - Add projected 3D wireframe overlays (`DevProjectedLine` drawn via `UiDrawList::line`) in `openkor-ui` + `openkor-app`:
     - Selected light volume (spot outer/inner cone + axis, point 3-circle sphere, directional arrow).
     - Toggleable 3D vehicle physics-vs-visual OBB wireframes (green/cyan physics box + white visual box & offset label when `offset > 0.02 m`).
     - Toggleable 3D CSM cascade ortho bounding boxes in cascade-matched colors.

3. **GPU Regression Harness, `--magenta` Undrawn-Pixel Detector, and `--benchmark <cutscene>` CLI (`openkor-render`, `openkor-app`, `tools/gpu_harness.py`)**:
   - Add `RenderEngine::set_magenta_clear_mode(bool)` (default `false`; zero overhead when off) and `PassStoreStats::color_clears`, filling initial main color targets with `#FF00FF` so undrawn pixels / portal holes survive into final readback.
   - Extend `openkor` CLI with `--benchmark <cutscene_id|list>`, `--out-dir <dir>`, `--max-frames <N>`, `--shot-every <N>`, `--export-trace`, `--magenta`, and `--debug-view <names>` (compatible with both `--benchmark` and `--headless-frames`), emitting zero-`serde` `report.json`, `frametimes.csv` (with per-frame FNV-1a `img_hash`, deterministic `state_hash`, `magenta_px`, `color_clears`), optional Perfetto `trace.json`, and pure-Rust PNG snapshots via `openkor_formats::png::encode_rgb_png`.
   - Add pure-stdlib Python driver `tools/gpu_harness.py` (`run`, `compare`, `magenta`) generating side-by-side `A | B | diff` PNGs, frame/GPU timing deltas, and green-highlighted `_hl.png` undrawn-pixel diagnostics.

## Architecture & Portability

- **100% Pure Rust & Zero `unsafe`**: All engine, UI, and CLI code stays under `#![forbid(unsafe_code)]` with zero new workspace crates or third-party dependencies (reusing `openkor-formats::png::encode_rgb_png`, `UiDrawList::line`, `BUILTIN_CUTSCENES`, and `FrameProfiler::export_chrome_trace_json`; zero `serde`/`toml`).
- **4-OS Portability (Windows, Linux, macOS, Android)**: Shader changes stay within Vulkan 1.1 mobile limits (`<= 2` SSBOs/stage, `0` storage textures, `<= 128` compute invocations); `openkor-ui` remains strictly headless and platform-agnostic; `openkor-android` compiles untouched; `tools/gpu_harness.py` uses Python stdlib only and handles Windows/Linux/macOS paths cleanly.
- **Retail & Oracle Compatibility**: All new render debug toggles and masks are transient (never written to `TRUCK.INI`, `openkor.ini`, or `dev_menu.ini` except optional `world_boxes` in `dev_menu.ini` `[DEBUG]` alongside `world_traffic`/`world_lights`), and `openkor-oracle` simulation output remains bit-exact invariant.

## Out of Scope

- Deferred G-Buffer rewrite or full multi-camera re-rendering per tile (OpenKOR remains Clustered Forward+; tiled multi-view splits the single live frame in-shader with zero duplicate geometry passes).
- Offline `malioc` mobile shader register checker (`tools/shader_check`) and economy-vs-physics upgrade mismatch inspector (candidate follow-up changes).
- Interactive UI/input scripting engine (`.txt` mouse/key replay) for `tools/gpu_harness.py` (covered by `openkor-headless` `.scn` scenarios + `--benchmark` cutscenes).
- Headlight ground-probe isoline visualizer or Kelvin temperature tuner.

## Capabilities

### New Capabilities

_(None — extends existing renderer, UI, and application capabilities.)_

### Modified Capabilities

- `rust-render`: Add `RenderDebugView::Overexposure`, `RenderDebugMask` single-pass tiled debug layout (`1..=4` tiles), `DevRenderPassBypass::ssr_only`, `compute_cluster_light_stats` analytical overflow telemetry, `LightClusterHeatmap` saturation color, and `set_magenta_clear_mode` + `PassStoreStats::color_clears`.
- `rust-ui`: Upgrade `dev_menu` Tab `5. Рендер` with multi-select tiled debug view pills, `Только SSR` / `Замор. CSM` / `Замор. Probe` / `3D-боксы` / `3D-каскады` toggles, cluster overflow header, enriched clickable Light Inspector rows, and persistent `UiDrawList` tile-legend + 3D wireframe line overlays.
- `rust-app`: Wire tiled debug mask, `ssr_only`, `freeze_csm`, `freeze_env_probe`, analytical cluster stats, enriched light inspection, 3D projected wireframes (light volumes, vehicle physics-vs-visual OBBs, CSM bounds), and `openkor` CLI `--benchmark` / `--magenta` / `--debug-view` GPU harness plus `tools/gpu_harness.py`.

## Impact

- **Crates modified**: `crates/openkor-render`, `crates/openkor-ui`, `crates/openkor-app`.
- **Tools added**: `tools/gpu_harness.py`.
- **Specs updated on archive**: `openspec/specs/rust-render/spec.md`, `openspec/specs/rust-ui/spec.md`, `openspec/specs/rust-app/spec.md`.
- **No breaking changes**: Existing `RenderDebugView`, `set_render_debug_view`, `UiAction::SetRenderDebugView`, `--headless-frames`, and `--headless-render` contracts remain backward-compatible.
