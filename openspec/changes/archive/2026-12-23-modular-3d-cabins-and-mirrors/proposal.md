# Proposal

## Why

Retail *Hard Truck 2: King of the Road* renders front-only low-polygon 3D cabins (`COMMON/CABINES.B3D`, ~110 triangles, 128–256 px `.txr` packs) with no 360° interior enclosure, and projects side rear-view mirrors as fixed-pixel 2D screen-aligned rectangles (`m16\mirrLL/RL.msk`) with an artificial `look_yaw` width factor that makes mirrors visibly warp and change size relative to the cab window during smooth camera rotation. Replacing fixed 2D side-mirror rectangles with true 3D Render-to-Texture (RTT) mirrors and introducing a pure-Rust `glTF 2.0 / .glb` 3D cabin pipeline gives OpenKOR true physical 3D depth, authentic 3-wiper ZIL geometry, Blender-friendly 360° cabin remasters faithful to the original trucks, and a reusable `.glb` foundation for future 3D truck exteriors and service-station upgrades.

## What Changes

- **Pure-Rust `glTF 2.0 / .glb` Loader (`openkor-formats::gltf`)**:
  - Add a zero-dependency, `#![forbid(unsafe_code)]`, `BTreeMap`-deterministic binary `.glb` parser (JSON + BIN chunks, embedded PNG decoding via existing `openkor_formats::png`, node hierarchy, indexed/non-indexed mesh primitives with `TEXCOORD_0`/`TEXCOORD_1`/`COLOR_0`, flat-normal fallback, PBR metallic-roughness/normal/emissive materials, typed rejection of `sparse`/Draco/Meshopt/Basis, and proper right-handed glTF Y-up → OpenKOR Z-up basis rotation `C = R_x(+90°)`) usable across all 4 OSes (Windows, Linux, macOS, Android) for 3D cabins now and 3D vehicles/upgrades later.
- **True 3D RTT Side Mirrors (`openkor-render` + `openkor-app`)**:
  - Add two lazily-allocated offscreen `ForwardHemi` GPU mirror render targets (`MirrorL`, `MirrorR`) in `RenderEngine` rendered strictly before the main `SceneHDR` pass opens (zero MSAA pass splits), with adaptive resolution (`128×256` Android/Low, `256×512` Desktop Medium/High/Custom, `384×768` Desktop Ultra — plus landscape variants `192×128` / `256×192` / `384×256` for passenger cars), frustum-culled per-frame capture, and `ResolveLinearOnly` resolution into `Rgba8UnormSrgb` `TextureId`s.
  - In Modern presets on **retail `CABINES.B3D` cabins**, replace the screen-space 2D `ScissorRect` + `look_t` width heuristic with fixed-meter 3D planar mirror quads (glass + sRGB-uploaded asymmetric `m16\mirrL/R.msk` bezel) anchored at each vehicle's real 3D `p0`/`p2` coordinates and projected by `cab_view * proj` so mirrors obey exact 3D perspective (`1 / z_view`) with zero unnatural resizing on camera turns.
  - On **3D `.glb` cabins**, bind the live RTT mirror textures directly onto named 3D mirror glass meshes (`MirrorGlassL`, `MirrorGlassR`) mounted on real 3D brackets/housings with depth testing.
  - Preserve 100% original `m16\mirrLL/RL.msk` side-mirror behavior in `GraphicsPreset::Classic`, and keep the optional top HUD rear-view mirror unchanged.
- **Modular 3D `.glb` Cabins (`openkor-render::cabin_3d` + `openkor-app` + `openkor-ui`)**:
  - Support opt-in `cabins/<Prefix>/cabin.glb` + minimal `cabin.ini` (`schema_version = 1` via `openkor-formats::ini` over `Vfs`) under all non-`Classic` presets (including `Custom` with `clustered_lighting = false`), completely bypassed and freed on `Modern → Classic` switches.
  - Animate named 3D nodes directly around their authored Blender local pivots (`rest_col * R_col`): `Wheel`, `Speed`/`Tacho`/`Fuel`, `Wiper0..Wiper3` (supporting all 3 retail ZIL wipers or `wipers_mode = retail_b3d`), `Glass` (3D windshield mesh with `N`-sector `glass.txr` wrap + Stage 1 `alpha_op = SelectArg2` + forward-guarded `glass_env.txr` refraction), `Hood`/`Hood_dmg1`/`Hood_dmg2` (or `hood_mode = retail_b3d` retaining retail `*Capot` paint and tear-off damage with depth writes enforced), `MirrorGlassL`/`MirrorGlassR`, paint material overrides (`paint_0..N`), smooth dynamic backlighting (`emissive_gain` with `PBR_MAP_EMISSIVE` cleared when off + optional `ForwardHemi` interior `PointLight`), and conditional 3D `Prop_*` / `Indicator_*` nodes for STO upgrades and warning lamps.
  - Add 360° continuous in-cab look limits (`wrap_yaw`, configurable yaw/pitch bounds) when a 3D `.glb` cabin is active, plus unified hot reload (`Ctrl+F5` via `UiInputEvent::Key.ctrl` + `UiController`, compact `F11` Tab 5 `"Reload PBR/Каб"` button and transient wall-clock `0.5 s` `[x] АвтоКаб` checkbox never persisted to `TRUCK.INI` or `openkor.ini`).
- **Modder Tooling & Stage 2 Reference ZIL Cabin**:
  - Add pure-Python `tools/b3d_to_glb.py` (no copyrighted retail assets in repo) to export any retail cabin from `COMMON/CABINES.B3D` + `COMMON/CABINES.RES` (resolving intra-file `kind 18` links and `COMMON.RES` palettes) into an exact-scale Blender-ready `.glb` preserving all named pivots.
  - Stage 2 (external `--mod-dir` outside git): build the reference 3D 360° ZIL cabin `.glb` directly on top of the exact exported retail `ZilCab` skeleton with closed 3D doors/seats/floor/roof/rear wall, 3D mirror brackets/housings, 3D volumetric steering wheel, 3 synchronized wipers, and HD/PBR textures.

### Out of Scope

- Replacing exterior 3D truck, semi-trailer, wheel, or world-building `.b3d` meshes with `.glb` in this change (the `openkor-formats::gltf` loader is designed to be reused for those in a future OpenSpec).
- Skeletal skinning, morph targets, sparse accessors, KHR Draco/Basis/Meshopt compression, or `.gltf` multi-file URI loading (Stage 1 supports self-contained binary `.glb` with embedded PNGs and rigid node transforms).
- Converting the top HUD rear-view mirror (`F1` toggle) into a 3D mesh.
- Adding `serde`, `toml`, `gltf`, or any `unsafe` Rust dependencies, or committing retail game assets / `.glb` mod packs into the OpenKOR git repository.

## Capabilities

### New Capabilities

_(None — all requirements extend existing OpenKOR subsystem specifications cleanly.)_

### Modified Capabilities

- `rust-formats-core`: Add a pure-Rust, zero-dependency, validated `glTF 2.0 / .glb` binary scene/mesh/material/texture parser (`openkor_formats::gltf`) with deterministic `BTreeMap` layout and proper right-handed glTF Y-up → OpenKOR Z-up transform conversion.
- `rust-render`: Add dedicated offscreen `ForwardHemi` 3D RTT side-mirror render targets (`RenderEngine`), sRGB `.msk` upload helper, mirror/cabin PSO warmup keys, and `Cabin3dBank` for loading, animating, lighting, and hot-reloading `cabin.glb` + `cabin.ini` 3D cabins in `ForwardHemi` / `CabMsaa`.
- `rust-app`: Integrate frustum-culled pre-scene 3D RTT side mirrors across both retail `CABINES.B3D` and `.glb` cabins in Modern mode (`Classic` retains retail 2D mirrors), wire `Cabin3dBank` into `Pass 5.5` with read-only `SceneOverrides` depth-enabled hybrid `retail_b3d`/`glb` hood & wipers, forward-gated `glass_env.txr` capture, 360° wrapped in-cab camera limits, unified `Ctrl+F5` / `F11` / `0.5 s` auto-reload, and provide `tools/b3d_to_glb.py`.
- `rust-ui`: Add `ctrl: bool` to `UiInputEvent::Key`, intercept `Ctrl+F5` in `UiController::handle_input` ahead of `dev_menu.open` and `CbRadio` to emit `UiAction::DevReloadMaterials`, and split `F11` Tab 5 row `cy + 158` into compact `MSAA` + `"Reload PBR/Каб"` + transient `[x] АвтоКаб` (`UiAction::SetDevCabinAutoReload`) controls without persisting to `TRUCK.INI` or `openkor.ini`.

## Impact

- **Crates affected**: `openkor-formats` (`src/gltf.rs`, `src/lib.rs`), `openkor-render` (`src/cabin_3d.rs`, `src/ui_renderer.rs`, `src/formats_upload.rs`, `src/engine/{targets.rs,resources.rs,submit.rs,pipeline.rs,mod.rs}`, `src/lib.rs`), `openkor-ui` (`src/input.rs`, `src/controller.rs`, `src/dev_menu.rs`), `openkor-app` (`src/live_game/{config.rs,renderer/{mod.rs,passes.rs},session/{mod.rs,loading.rs,ui_actions.rs,hud_bridge.rs},tests.rs}`).
- **Tools & Docs**: `tools/b3d_to_glb.py`, `docs/DEVIATIONS.md` (`DEV-047`).
- **Dependencies & Portability**: Zero new Cargo dependencies, zero `unsafe` code (`#![forbid(unsafe_code)]`), Vulkan 1.1 mobile limits preserved (`<= 2` SSBOs/stage, `<= 16` textures/stage, adaptive Android `128×256` / `192×128` mirror RTT), zero perturbation to retail file formats, `TRUCK.INI`, saves/replays, or Oracle v2 simulation determinism.
