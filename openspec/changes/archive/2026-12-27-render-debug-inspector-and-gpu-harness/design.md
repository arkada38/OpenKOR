# Design

## Context

See `proposal.md` for motivation and scope. OpenKOR uses a single unified Clustered Forward+ `FramePipeline` (`crates/openkor-render`), a pure-Rust headless UI crate (`crates/openkor-ui`), and `crates/openkor-app` (`LiveGameSession`, `LiveWorldRenderer`, `FrameProfiler`, `openkor` CLI). All workspace crates enforce `#![forbid(unsafe_code)]`, zero `serde`/`toml`, `<= 2` SSBOs per shader stage, `0` storage textures, and 4-OS portability (Windows, Linux, macOS, Android).

## Goals / Non-Goals

**Goals:**
- Deliver tiled multi-view render debugging (`1..=4` views), HDR `Overexposure`, `ssr_only`, and `freeze_csm`/`freeze_env_probe` with zero extra geometry passes and zero per-frame uniform upload overhead on normal frames.
- Deliver zero-stall analytical cluster overflow telemetry, enriched clickable light inspection, and projected 3D wireframe overlays using existing `UiDrawList::line` while fitting Tab 5 cleanly at `620×440`.
- Deliver deterministic offscreen GPU regression testing (`--benchmark <cutscene>`, `--magenta`, `--debug-view`, `tools/gpu_harness.py` `run`/`compare`/`magenta`) reusing `BUILTIN_CUTSCENES`, `FrameProfiler`, and `openkor_formats::png::encode_rgb_png`.

**Non-Goals:**
- No deferred G-Buffer architecture or multi-camera per-tile scene re-submission.
- No synchronous GPU SSBO readbacks during interactive gameplay.
- No new workspace crates or third-party dependencies.

## Decisions

### 1. Single-Pass Fragment-Tiled Multi-View Debug Layout (`openkor-render` + `openkor-ui`)
- **Decision**: Represent multi-view selection as a `u32` bitmask (`bit (view as u32)` for `1..=10`), packed deterministically in canonical ascending enum order into up to `4` tile slots (`tile_count ∈ 0..=4`, `packed_views = v0 | (v1 << 8) | (v2 << 16) | (v3 << 24)`).
  - `tile_count == 1`: fullscreen `[0..1, 0..1]` (100% backward-compatible with `set_render_debug_view`).
  - `tile_count == 2`: `2×1` side-by-side (`uv.x < 0.5` → tile 0, `uv.x >= 0.5` → tile 1).
  - `tile_count ∈ 3..=4`: `2×2` grid (`u32(uv.x >= 0.5) + 2u * u32(uv.y >= 0.5)` → tile `0..3`; when `tile_count == 3`, tile 3 resolves to `0u` = normal scene).
- **Uniform packing**:
  - `FrameUniforms`: append `debug_tiles: vec4<u32>` (`624 -> 640` bytes, `FRAME_UNIFORMS_WORDS: 156 -> 160`, 16-byte aligned): `x = tile_count`, `y = packed_views`, `z = flags` (bit 0 = `ssr_only`), `w = 0`.
  - `SsrUniforms`: append `debug_tiles: vec4<u32>` (`400 -> 416` bytes, `SSR_UNIFORMS_WORDS: 100 -> 104`, still `<= 512` B) in **both** duplicated WGSL structs (`ssr.wgsl` and `ssr_composite.wgsl`): `x = tile_count`, `y = packed_views`, `z = flags` (bit 0 = `ssr_only`), `w = 0`. Both shaders resolve per-pixel `tile_view` from `u.debug_tiles` + normalized full-res `uv`.
  - `ResolvePostUniforms`: reuse existing `flags.y = tile_count`, `flags.z = packed_views` (`32` bytes unchanged). Expand static `resolve_post_ub` from `4` to `5` slots: slots `0..=3` remain pre-filled static `(bloom × luma)` with **zero per-frame `queue.write_buffer`**; slot `4` is written dynamically only when `Overexposure` is present in `render_debug_mask`.
  - `spot_atlas_preview.wgsl` (`ShadowAtlas`): when single-tile (`tile_count == 1`), keeps the existing bottom-right 38% corner inset (preserving existing tests); when multi-tiled (`tile_count >= 2`), sets viewport/scissor to the exact assigned tile rectangle.
- **Mask-aware Pass 5/6/9 gating**:
  - `effective_ssr_frame_active()` and `execute_ssr_pass()` (`needs_ssr_ray`, `run_composite`) inspect `render_debug_mask` instead of only scalar `render_debug_view`: Pass 6 runs when `(wetness > 0.001 && any_tile_needs_normal_ssr)` OR `mask` contains `Normals` (`7`) or `SSRConfidence` (`8`), where `Off` (`0`, including 3-tile empty 4th quadrant), `ShadowAtlas` (`4`), and `Overexposure` (`10`) all count as normal-SSR tiles.
  - `ssr_composite.wgsl` treats `tile_view == 10u` (`Overexposure`) and `tile_view == 0u` identically to `Off`/`ShadowAtlas` (does NOT discard), so wet roads inside `Overexposure` or the 4th empty quadrant keep full SSR reflections.
  - `DEBUG_VIEW_ON` in `scene_3d.wgsl` is enabled whenever `!in_aux_1x && render_debug_mask != 0`.
- **Alternative considered**: Rendering the full scene `N` times into 4 viewports. Rejected because it multiplies CPU cull/draw calls and GPU vertex/shadow work by up to 4× and complicates TBDR pass-fusion.

### 2. HDR Overexposure (`Overexposure = 10`) and `ssr_only` Isolation
- **Decision**:
  - `Overexposure` runs in `resolve_post.wgsl` on pre-tonemap linear `hdr`: `peak = max(hdr.r, max(hdr.g, hdr.b))` → `<= 1.0`: perceptual grayscale; `1..2`: yellow; `2..4`: orange; `4..8`: red; `> 8`: violet.
  - Pass 8/9 Bloom blur (`effective_bloom_active()`) stays `false` when `render_debug_mask != 0`, **but** Pass 5 keeps `POST_FLAG_BLOOM_ACTIVE` enabled whenever `bloom_enabled && !disable_bloom` and `Overexposure` is present in `render_debug_mask` so `SURFACE_EMISSIVE` surfaces retain their real `emissive_gain` (`> 1.0` HDR values) for overexposure diagnosis.
  - `ssr_only` (in `DevRenderPassBypass` & `DevRenderOverrides`): sets bit 0 in `debug_tiles.z` unconditionally (independent of `render_debug_mask`). In `scene_3d.wgsl`, `ssr_only` is evaluated inside the `REFLECTIONS_ON` block (**outside** `DEBUG_VIEW_ON`) so it works even at `render_debug_mask == 0`, suppressing base EnvProbe reflection fallback on reflective surfaces. In `ssr.wgsl`, `ssr_only` zeroes `env_col` before the early-out, miss fallback, and temporal clamp so misses render pure black.

### 3. Freeze CSM & Freeze EnvProbe (`DevRenderOverrides`)
- **Decision**: Add transient `freeze_csm: bool`, `freeze_env_probe: bool`, and `ssr_only: bool` to `DevRenderOverrides` (in `openkor-ui`, never persisted to INI, reset on world unload and `Сбросить всё`).
  - When `freeze_csm` is true (and not `disable_shadow_csm`), `LiveWorldRenderer::render` skips calling `render_csm_shadow_passes`, keeping previously uploaded `CsmShadowUniforms`, GPU `csm_shadow_array`, and `last_csm_bounds` intact. On `freeze_csm: true -> false` (or `reset_transient_dev_state`), `csm_cache.invalidate()` forces a clean refresh.
  - When `freeze_env_probe` is true (and not `disable_env_probe`), `LiveWorldRenderer::render` skips `render_env_probe_passes` AND guards `snapped_for_weather` so weather snaps do not invalidate `env_probe_cache` while frozen. On `freeze_env_probe: true -> false` (or `reset_transient_dev_state`), `env_probe_cache.invalidate()` forces a clean refresh.

### 4. Analytical Cluster Overflow Telemetry, Compact Tab 5 Layout, and 3D Wireframes
- **Decision**:
  - Implement `compute_cluster_light_stats(view, proj, vp_remap, z_near, z_far, local_lights)` in `openkor-render` mirroring `light_cull.wgsl` (`16×8×24`, `63`/cluster). Outer loop over `local_lights` with Z-slice and screen-XY AABB clamping (fallback to full grid when light encloses camera) runs in `< 50 µs` on CPU, invoked lazily only when `dev_menu.open` on Tab 5.
  - In `scene_3d.wgsl`, `heatmap_color(cnt)` renders saturated clusters (`cnt >= CLUSTER_MAX_LIGHTS`) in bright magenta (`vec3(0.95, 0.15, 0.95)`).
  - **Compact `RenderTabLayout` (`620×440` min -> `592×334` content rect, zero overlap)**:
    - Split top area (`y+0..132`): `left_w = 248 px`, `gap = 8 px`, `right_w = content.w - left_w - gap` (`>= 336 px`).
    - Left column (`248 px`): row 1 (`y+0`, `22 px`): `HUD: ...` + `Wireframe`; rows 2–3 (`y+26`, `y+46`, `18 px` each): 2×2 checkboxes (`3D-трафик` | `3D-свет`, `3D-боксы` | `3D-каскады`, `122 px` each); row 4 (`y+68`, `22 px`): `Сбросить ИИ` + `Камера Каб`; row 5 (`y+94`, `22 px`): `MSAA` + `Reload PBR` + `АвтоКаб`.
    - Right column (`>= 336 px`): row 1 (`y+0`, `18 px`): `VSync` + `Интерп. >60`; row 2 (`y+22`, `22 px`): `Лимит FPS`; row 3 (`y+48`, `18 px`): `A/B проходы:` + `Сбросить всё`; rows 4–6 (`y+68..132`, 3×5 grid, `20 px` tall, `2 px` v-gap, `>= 64 px` wide): 10 pass bypasses + `SSRonly`, `FrzCSM`, `FrzEnv` (13 pills).
    - Full-width Debug View Strip (`y+136..196`): header `Отладка рендера (N/4):` + `Сброс` (`18 px`), followed by 2×5 pill grid (`20 px` tall, `>= 115 px` wide) for all 10 `RenderDebugView` modes (`Кластер`, `Глубина`, `Каскады`, `Атлас`, `Лужи`, `Шерохов`, `Нормали`, `SSR`, `AO`, `Пересвет`).
    - Bottom Light Inspector (`y+202..334`): combined 1-line header (`Свет: N | Класт: A/3072 Пик:P/63 Переп:O`) + scrollable clickable `light_box` (`>= 114 px` tall = 6+ rows at min `620×440`).
  - Pass `snap: &HudSnapshot` into `click_tab_render` so clicking a visible row in `light_box` toggles `selected_light_slot: Option<usize>` (kept transient). Store full light geometry (`position`, `direction`, `theta`, `phi`, `range`, `kind`, `origin`, `fate`, `dropped`, `dist_m`, `cluster_hits`) in `DevLightInspectRow` (and in `renderer.last_lights` even while `dev_menu` is closed when `selected_light_slot.is_some()` or `world_lights` is enabled) so the selected light's 3D wireframe stays visible after closing `F11`.
  - Add `HudSnapshot::dev_world_lines: Vec<DevProjectedLine>` and `HudSnapshot::dev_box_labels: Vec<DevProjectedLabel>` rendered in `overlay.rs` (`dev_box_labels` gated on `self.world_boxes`, independent of `self.world_traffic`). Clip 3D segments in view space against `z = 0.25` before projecting.
  - Persist `world_boxes` in `dev_menu.ini` `[DEBUG]` alongside `world_traffic` and `world_lights`; keep `world_shadow_frusta`, `selected_light_slot`, `render_debug_mask`, and `render_overrides` transient.

### 5. Magenta Clear Mode, `--benchmark <cutscene>`, and `tools/gpu_harness.py`
- **Decision**:
  - `RenderEngine::set_magenta_clear_mode(bool)` (default `false`):
    1. Overrides **only** main HDR/LDR color clears (`ClearFull`, `ClearSubRect` / `ClearPostSsr1x` with `flags.color`, `ClearLdr`) to vivid magenta linear `[1.0, 0.0, 1.0, 1.0]` — **never** `EnvProbe`, `SideMirror`, or `CabMsaa`.
    2. Forces `effective_bloom_active()` and `effective_fxaa_active()` to `false` while enabled so Bloom's `0.55` soft-knee and FXAA never bleed magenta onto covered pixels or green into undrawn pixels; linear `[1.0, 0.0, 1.0]` resolves cleanly through `resolve_linear_shoulder` + `linear_to_srgb` to `RGB(252, 0, 252)` (and `ClearLdr` writes `RGB(255, 0, 255)`), both detected by `r >= 250 && g <= 5 && b >= 250`.
    3. `PassStoreStats::color_clears` counts main HDR/LDR color clears only (excluding `ResolveHdrToLdr`'s fullscreen-overwrite `LoadOp::Clear`).
  - **CLI contract (`crates/openkor-app/src/bin/openkor.rs`)**:
    - `--benchmark <cutscene_id|list>`: if `<cutscene_id>` is `list` (case-insensitive), prints all `BUILTIN_CUTSCENES` IDs + titles to stderr/stdout and exits `0` **before** opening VFS or GPU. Mutually exclusive with `--headless-frames` / `--headless-render` (fails closed with exit code `2`).
    - `--out-dir <dir>`: output directory for `--benchmark` (default `target/gpu_harness/<cutscene_id>` relative to cwd — never defaults inside `--game-dir`).
    - `--max-frames <N>`: optional frame cap (`>= 1`) for `--benchmark` (default: full cutscene duration at 60 Hz).
    - `--shot-every <N>`: PNG snapshot stride in `--benchmark` (default `60`; `0` disables snapshots; when `> 0`, captures 1-based frame `1`, multiples of `N`, and final frame as `shot_0001.png`, ... via `openkor_formats::png::encode_rgb_png`).
    - `--export-trace`: writes Perfetto-clean `trace.json` via `FrameProfiler::export_chrome_trace_json()`.
    - `--no-readback`: skips per-frame GPU pixel readback for peak-throughput timing (sets `img_hash = 0`, `magenta_px = 0`; rejected if combined with `--magenta` or `--shot-every > 0`).
    - `--magenta`: enables `RenderEngine::set_magenta_clear_mode(true)` in `--benchmark` or `--headless-frames`.
    - `--debug-view <comma-separated>`: accepts 1..=4 tokens from `{clusters, depth, cascades, atlas, puddles, roughness, normals, ssr, ao, overexposure}` (case-insensitive); fails closed with exit code `2` on unknown tokens, empty tokens, or `> 4` unique views.
  - **Deterministic `--benchmark` execution**:
    - Expose `LiveGameSession::start_builtin_cutscene(def)` and `set_benchmark_clean_overlays(true)` which suppresses `dev_scenario_banner`, `profiler_hud` (even if retail dir's `dev_menu.ini` has `show_mini_hud = 1`), and `dev_menu.ini` 3D overlays so `ReadbackSource::Scene` has zero wall-clock text variance or top-right banner masking (preserving debug tile legends only when `--debug-view` is active).
    - Step each frame with `session.step_sim(1.0 / 60.0)` → `session.render(&mut engine, 1.0)` → `session.commit_frame_profile(&engine, ...)` (so `CutscenePlayer`, `sync_streaming_around`, and `FrameProfiler` all advance identically to interactive playback).
  - **Output schemas**:
    - `frametimes.csv`: header `frame,frame_ms,cpu_ms,gpu_wall_ms,draws_3d,img_hash,state_hash,magenta_px,color_clears` (1-based `frame`, 16-hex-digit `img_hash`/`state_hash`).
    - `report.json`: zero-`serde` JSON object with keys `cutscene`, `width`, `height`, `msaa`, `adapter`, `frames`, `readback_enabled`, `magenta_mode`, `debug_view_mask`, `fps_avg`, `frame_avg_ms`, `frame_p95_ms`, `low_1pct_fps`, `frame_max_ms`, `gpu_wall_avg_ms`, `total_magenta_frames`, `max_magenta_px`, `passes` (`[{label, cpu_avg_ms, gpu_tail_avg_ms, gpu_span_avg_ms}]`).
  - **`tools/gpu_harness.py` (Python stdlib only)**:
    - Full PNG decoder supporting PNG scanline filter types `0..=4` (None, Sub, Up, Average, Paeth — required because `openkor-formats::png::encode_rgb_png` writes Sub-filtered RGB PNGs) + PPM P6 fallback, and PNG writer (`zlib` + `struct`).
    - `run`: invokes `openkor --benchmark ...` into `<out-dir>` without touching retail game files.
    - `compare <dir_a> <dir_b> [--allow-image-diff] [--diff-dir <dir>]`: compares `frametimes.csv` (`state_hash` must always match; `img_hash` and PNGs must match unless `--allow-image-diff`), prints `report.json` frame/GPU timing deltas, generates side-by-side `A | B | diff` PNGs for differing snapshots, and exits `0` on match / `1` on mismatch / `2` on invalid input.
    - `magenta <run_dir> [--no-png]`: summarizes contiguous frame ranges with `magenta_px > 0`, `color_clears`, and writes dimmed + bright-green `#00FF00` `_hl.png` overlays for snapshots containing magenta pixels.

## Risks / Trade-offs

- **Tile clipping on `2×1`/`2×2` split-screen** → Each quadrant inspects its region of the live frame; single-view remains fullscreen and backward-compatible.
- **Near-plane clipping of 3D wireframe lines** → Every 3D segment is clipped against view-space `z = 0.25` before projection so lines crossing behind the camera never invert.
- **Existing `dev_menu/tests.rs` `debug_view_btn` test** → Update that test to exercise the new multi-select debug view pills while keeping a dedicated unit test for backward-compatible `UiAction::SetRenderDebugView`.
- **GPU readback cost during `--benchmark`** → Mitigated via `--no-readback` for pure throughput measurements and explicit `readback_enabled` metadata in `report.json`.
