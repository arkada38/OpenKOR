## ADDED Requirements

### Requirement: Tiled Multi-View Render Debug Modes, HDR Overexposure, and SSR-Only Isolation
`RenderEngine` SHALL extend `RenderDebugView` with `Overexposure` (`10`, pre-tonemap HDR peak heatmap in Pass 9 `resolve_post.wgsl`), support a `u32` `RenderDebugMask` selecting up to `4` views (`1` fullscreen, `2` `2×1`, `3..=4` `2×2`) across `scene_3d`, `ssr`, `ssr_composite`, `resolve_post`, and `spot_atlas_preview` in one pass, keep Pass 5 emissive gain active for `Overexposure` while suppressing Bloom blur, and honor `DevRenderPassBypass::ssr_only` even when `render_debug_mask == 0`.

#### Scenario: Tiled multi-view, Overexposure, and SSR-only render deterministically in one pass
- **WHEN** an offscreen `RenderEngine` renders with `RenderDebugView::Overexposure` on emissive/HDR values spanning `0.5..10.0`, with a `2`-tile and `4`-tile `RenderDebugMask` (including `ShadowAtlas`, `Overexposure`, and wet SSR tiles), and with `DevRenderPassBypass::ssr_only = true` at `render_debug_mask == 0`
- **THEN** `Overexposure` maps linear HDR peaks to grayscale/yellow/orange/red/violet bands with zero `queue.write_buffer` on normal frames, wet SSR tiles composite cleanly inside `Overexposure` and empty 4th quadrants, `ssr_only` zeros EnvProbe fallback on misses even when `render_debug_mask == 0`, and `<= 2` SSBOs/stage + `0` storage textures are preserved.

### Requirement: Analytical Clustered Light Overflow Telemetry and Saturated Heatmap Highlight
`openkor-render` SHALL provide a deterministic, zero-readback `compute_cluster_light_stats` helper mirroring `light_cull.wgsl` (`16×8×24`, `63` lights/cluster) that returns `ClusterLightStats` (`active_clusters`, `total_assignments`, `peak_lights_per_cluster`, `overflow_clusters`, `dropped_assignments`) and per-light `cluster_hits`, while `LightClusterHeatmap` in `scene_3d.wgsl` SHALL highlight saturated clusters (`>= 63`) in distinct magenta.

#### Scenario: Analytical cluster stats detect saturation and match frustum bounds
- **WHEN** `compute_cluster_light_stats` evaluates a view with `0` lights, with sparse point/spot lights, and with `70` overlapping point lights inside one cluster, and `scene_3d.wgsl` renders `LightClusterHeatmap`
- **THEN** `0` lights yields all-zero stats, sparse lights report exact `active_clusters`/`cluster_hits` with `overflow_clusters == 0`, `70` overlapping lights reports `peak_lights_per_cluster >= 63`, `overflow_clusters > 0`, and `dropped_assignments > 0`, and saturated heatmap pixels render magenta.

### Requirement: Magenta Diagnostic Clear Mode and Color-Clear Counter
`RenderEngine` SHALL expose `set_magenta_clear_mode(bool)` (default `false`) and `PassStoreStats::color_clears` (counting main HDR/LDR color clears only, excluding `ResolveHdrToLdr`'s overwrite clear), overriding only main HDR/LDR color clears (never `EnvProbe`, `SideMirror`, or `CabMsaa`) to `#FF00FF` and suppressing Bloom and FXAA while enabled so undrawn pixels resolve cleanly without color bleed.

#### Scenario: Magenta clear mode exposes undrawn pixels and counts color clears cleanly
- **WHEN** an offscreen `RenderEngine` with Bloom and FXAA enabled turns on `set_magenta_clear_mode(true)` and draws a partial quad leaving half the viewport untouched, then turns it off on the next frame
- **THEN** untouched pixels read back as unbled vivid magenta (`R >= 250, G <= 5, B >= 250`), covered pixels match normal shading without magenta bloom halo, `last_flush_stats().color_clears >= 1`, and disabling the mode restores normal clearing, Bloom, and FXAA immediately.
