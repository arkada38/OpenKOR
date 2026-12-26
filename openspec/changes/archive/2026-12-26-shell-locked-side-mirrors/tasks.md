# Tasks: Shell-Locked 3D Side Mirrors & CubeMap Mirror Anchors

## 1. CubeMap Manifest Mirror Overrides (`openkor-render`)

- [x] 1.1 Add `CubeMapMirrorOverride` (with manual `Default` setting `enabled: true`), optional `[MIRROR_L]` / `[MIRROR_R]` parsing to `CubeMapCabinManifest`, `CabinWindowMap` (`240 × 70` 1° angular transparency map with `from_cubemap_masks`, `rasterize_cylinder_triangle`, `box_visibility`, and `fit_mirror_in_window`) in `crates/openkor-render/src/cubemap_cabin.rs`, `SceneAssetBank::decode_material_cutout_mask` in `crates/openkor-render/src/formats_upload.rs`, re-exports in `crates/openkor-render/src/lib.rs`, and read-only `CubeMapCabinBank::active_mirror_override` / `active_window_map` getters with asset-free unit tests (`cargo test -p openkor-render cubemap_cabin`).

## 2. Retail Projection Alignment & Shell-Locked 3D Side Mirrors (`openkor-app`)

- [x] 2.1 Extend `PlayerMirrorGeom` in `crates/openkor-app/src/live_game/renderer/passes.rs` with per-vehicle `neck_left_deg` / `neck_right_deg` (`10.0..=120.0` / `-120.0..=-10.0` guards), `side_mirror_passenger` (`cabin_has_truck_donor` for `BUS`/`GAZELLE`), pure helpers (`CabinMirrorShell`, `physical_side_mirror_distance`, `remap_retail_mirror_ray`, `remapped_retail_mirror_pitch`, `side_mirror_angular_half_extents_deg`, `resolve_modern_side_mirror_quad`, `build_retail_cabin_window_map`), `±75°` incidence clamping, `m16\mirrlh.msk` `x = 168` right-edge crop, and lazy `LiveWorldRenderer::active_cabin_mirror_shell` / `active_cabin_window_map`; relax Pass 1.5 `unclipped_fov_w` denominator to `phys_w.max(1e-4)`, wire Pass 1.5 and Pass 5.25b identically through `resolve_modern_side_mirror_quad` while keeping `Classic`, `.glb` `MirrorGlassL/R`, and Pass 1.5 exterior RTT camera world placement untouched, and verify with unit + full-catalog retail tests in `crates/openkor-app/src/live_game/tests.rs` (`shell_dist / phys_dist` scaling, equal-height right pitch, `CabinWindowMap` A-pillar clearance across all 28+ retail vehicles, manual override priority, zero sway parallax drift, and `Classic` invariance).
- [x] 2.2 Update `DEV-047` and `DEV-051` entries in `docs/DEVIATIONS.md` to document retail `90° -> cab 4:3` side-mirror alignment, cabin-shell depth locking, and optional `cabin_cube.ini` `[MIRROR_L]`/`[MIRROR_R]` sections. Verify `docs/DEVIATIONS.md` links and formatting match existing entries.

## 3. Workspace Verification & Live Retail Check

- [x] 3.1 Run full workspace verification gates (`cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `uv run python tools/rust_audit.py`, `uv run python tools/rust_audit.py --self-test`, `OPENKOR_GAME_DIR=/Users/argo/Developer/local/ht2/game cargo test --workspace`, `cargo build --release -p openkor-app --bin openkor --bin openkor-headless`, and `uv run python tools/run_scenarios.py --game-dir /Users/argo/Developer/local/ht2/game --save-roundtrip local_check`) and verify all pass with zero warnings.

## Workflow follow-up

- Archive `shell-locked-side-mirrors` via `openspec-archive-change` after user inspection.
