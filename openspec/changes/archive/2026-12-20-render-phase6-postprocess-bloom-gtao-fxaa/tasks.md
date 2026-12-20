# Tasks: Phase 6.1 — HDR Bloom, Desktop GTAO, and FXAA Post-Processing

## 1. Shared Types, Uniform Packing & Modular WGSL Shaders (`openkor-render`)

- [x] 1.1 Extend `RenderDebugView` with `AmbientOcclusion = 9`, add `bloom_enabled`/`ao_enabled`/`fxaa_enabled` state + setters/queries (`desktop_prepass_active()`, `desktop_ao_active()`, `fxaa_active()`) on `RenderEngine` (without bloating `RenderConfig`), pack `inv_hdr_w`/`inv_hdr_h` into `hud_xform_x.w`/`hud_xform_y.w`, and add `POST_FLAG_AO_ACTIVE` + `GtaoUniforms` + 4-slot `ResolvePostUniforms` packing in `crates/openkor-render/src/{types.rs,shaders.rs}`. Verify struct byte sizes, offsets, and debug-view cycling via `cargo test -p openkor-render shaders::tests types::`.
- [x] 1.2 Author modular WGSL shaders (`bloom_downsample.wgsl` with `fs_downsample_first`/`fs_downsample_mip`, `bloom_upsample.wgsl`, `gtao.wgsl`, `gtao_blur.wgsl` with `fs_blur_h`/`fs_blur_v`, `resolve_post.wgsl`, `fxaa.wgsl`), bind `@group(0) @binding(10) var t_ao: texture_2d<f32>` in `common_frame.wgsl` + `scene_3d.wgsl` (attenuating exterior `SHADING_MODE == 1u/2u` ambient/IBL only, preserving `cur.a` in `AmbientOcclusion` debug view), guard `9u` in `ssr_composite.wgsl`, and register all shaders in `shaders.rs`. Verify WGSL compilation and Vulkan 1.1 limits (`<= 2` SSBOs/stage, `0` storage textures) via `cargo test -p openkor-render all_composed_wgsl_modules_compile_without_errors`.

## 2. GPU Targets, Pipelines, and Pass Orchestration (`openkor-render`)

- [x] 2.1 Split Desktop targets in `targets.rs`/`pipeline.rs`/`mod.rs` into lazy `PrepassTargets` (`normal_rough`, `scene_depth_1x`, `cab_1x`), `AoTargets` (keyed on `(hdr_w, hdr_h, msaa_samples)`, cleared to white on creation), `SsrTargets` (`depth_hiz`, `ssr_ping/pong`), `BloomTargets` (up to 5-mip `Rgba16Float`), and `fxaa_src_ldr` (`Rgba8Unorm`), bind `dummy_ao_view` (`1×1` white) / `dummy_bloom_view` (`1×1` black) when off, eagerly compile all 8 `1×` post-process PSOs in `FramePipeline::new`, and invalidate `frame_bg`/`resolve_post_bg`/`ao_ready_this_frame` cleanly across all lifecycle boundaries. Verify via `cargo clippy -p openkor-render --all-targets -- -D warnings`.
- [x] 2.2 Implement `encode_gtao_passes` (triggered in `end_prepass()` after `DepthResolve` with flush-before-overwrite guard on `gtao_ub`, aggregated as `"GTAO"`), `encode_bloom_passes` (before `ResolveHdrToLdr`, guarded `if mips >= 2`, aggregated as `"Bloom"`), static 4-slot `resolve_post_pipeline`, and dedicated `openkor-fxaa-pass` (`"FXAA"`) before trailing `"LdrUI"` 2D draws in `submit.rs`/`profiler.rs`, keeping `REFLECTION_FLAG_SSR_ACTIVE` gated strictly on `desktop_ssr_active()`. Verify via offscreen GPU tests in `crates/openkor-render/tests/gpu_offscreen.rs` covering Bloom (emissive halo vs matte `<= 1.0`, debug suppression, toggle off), GTAO (crevice darkening with and without SSR across `1×`/`4×` MSAA + odd HDR size, sky/cab isolation, `AmbientOcclusion` debug view with intact alpha), and FXAA (`1×` diagonal edge smoothing, zero 2D UI blur, `4×` MSAA inertness) via `cargo test -p openkor-render`.

## 3. Settings, Presets, Graphics Menu & Dev Menu (`openkor-ui`)

- [x] 3.1 Add `bloom`, `ao`, and `fxaa` to `OpenKorSettings`, `GraphicsPreset::apply_preset`, `parse_openkor_ini` (with pre-Phase-6 legacy INI upgrade from `preset`), `encode_openkor_ini`, `OpenKorCliShadow`, and `UiAction::SetOpenKorGraphics` without touching `TRUCK.INI`. Verify round-trip, legacy upgrade, and CLI shadow isolation via `cargo test -p openkor-ui openkor_settings`.
- [x] 3.2 Add 3 toggle rows (`"Свечение (Bloom)"`, `"Затенение (AO)"` with Android no-op, `"FXAA (при MSAA Выкл)"`) to `graphics_panel.rs` (`GFX_ROW_COUNT = 15`), update row/scroll tests in `menus/tests.rs`, and extend `DevMenuState`'s `RenderDebugView` cycling with `AmbientOcclusion` (`"AO"`) at `620×440` and `760×540`. Verify via `cargo test -p openkor-ui`.

## 4. Live Session, CLI & Multi-View Wiring (`openkor-app`)

- [x] 4.1 Add tri-state `--bloom`, `--ao`, and `--fxaa` CLI parsing (fail-closed on invalid values) in `crates/openkor-app/src/bin/openkor.rs` + `config.rs`, sync `bloom`/`ao`/`fxaa`/`AmbientOcclusion` through `LiveGameSession` (`session/mod.rs`, `session/ui_actions.rs`, `renderer/mod.rs`), and gate Desktop Prepass/PostSsr1x/Cab3D on `engine.desktop_prepass_active()` while gating `execute_ssr_pass()` strictly on `engine.desktop_ssr_active()`. Verify CLI parsing, live Bloom/GTAO/FXAA pass timings (including AO-without-SSR), and bit-exact Oracle invariance via `OPENKOR_GAME_DIR=/Users/argo/Developer/local/ht2/game cargo test -p openkor-app`.

## 5. Documentation, Review & Final Verification

- [x] 5.1 Record `DEV-039` in `docs/DEVIATIONS.md` (with matching `// Deviation DEV-039:` code comments), run `/ponytail-review` over all Phase 6.1 changes, and apply all justified fixes.
- [x] 5.2 Pass all workspace gates (`cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `uv run python tools/rust_audit.py && uv run python tools/rust_audit.py --self-test`, `OPENKOR_GAME_DIR=/Users/argo/Developer/local/ht2/game cargo test --workspace`, `uv run python tools/run_scenarios.py --game-dir /Users/argo/Developer/local/ht2/game --save-roundtrip local_check`, and `cargo build --release -p openkor-app --bin openkor --bin openkor-headless`).

## Workflow follow-up

- Visually verify Bloom, GTAO (`AO` debug view + under-chassis crevices), and `1×` FXAA live in `./target/release/openkor`, then archive `render-phase6-postprocess-bloom-gtao-fxaa` and commit.
