# Proposal

## Why

Live profiling of dense retail towns and forested highways (`room_ap_048`, `room_al_*`, `room_dc_*`) shows 600–1,900+ 3D GPU draw calls per frame even though rain/snow (`precipitation.rs`), tire dust/smoke/debris (`fx.rs`), terrain/foliage slabs (`terrain.rs`), and ground shadows (`vehicles.rs`) are already batched into single buffers. The remaining draw-call bottleneck lives inside `SceneSubmitter` and `RenderEngine`: every repeated static B3D prop (`StaticMeshKey` streetlamps, signs, poles, barriers, modular buildings, wheels) and every procedural roadside tree (`$$TreeGenerator1`) is submitted as a separate 1-instance GPU draw call across Pass 3 Prepass, Pass 5 SceneHDR, Pass 7 PostSsr1x, EnvProbe, Mirrors, CSM (up to 4 cascades), and Spotlight Shadow Atlas (up to 16 tiles), while `RenderEngine` also writes a fresh 256-byte `MaterialUniforms` slot and re-binds `@group(2)` on every draw.

Milestone 7.2 unlocks hardware GPU instancing over the existing `@group(2)` `VERTEX` `objects` storage buffer and deterministic multi-room/multi-vehicle batch consolidation in `SceneSubmitter`, cutting CPU command-recording and driver draw-call overhead across Desktop and Android Vulkan without altering visuals, shaders, retail formats, or Oracle determinism.

## What Changes

- **Multi-Instance GPU Submission & Material Uniform Deduplication (`openkor-render::engine`)**:
  - Add `InstanceTransform { pub world_matrix: [f32; 16], pub tint_rgba: [f32; 4] }` in `crates/openkor-render/src/types.rs` (re-exported at crate root).
  - Add `RenderEngine::draw_3d_static_instanced`, `RenderEngine::draw_3d_instanced`, and `RenderEngine::draw_shadow_3d_static_instanced`, writing `N` consecutive `ObjectInstance` entries into the existing `@group(2)` (and shadow `@group(1)`) `VERTEX` `objects` SSBO and issuing a single hardware instanced `pass.draw_indexed(..., object_index..(object_index + instance_count))` / `pass.draw(..., object_index..(object_index + instance_count))` across all 3D render phases (`Prepass`, `SceneHDR`, `PostSsr1x`, `CabMsaa`, `EnvProbe`, `ShadowCSM`, `ShadowSpot`) with safe per-chunk staging and zero new shaders or bind groups.
  - Deduplicate consecutive identical `PackedMaterialUniforms` writes via `last_mat_uniform` (mirroring `last_frame_uniform`) and skip redundant `pass.set_bind_group(2, ...)` calls across `encode_scene_pass`, `encode_hdr_subpass_ops`, `encode_prepass`, and `encode_env_probe_face_pass` when `mat_uniform_offset` is unchanged.
  - Expose `RenderEngine::uses_per_draw_lights(&self, is_sky: bool) -> bool` (returning `false` during Prepass and active Clustered/ForwardHemi views) and extend `PassStoreStats` with per-flush `draw_calls_3d`, `instanced_draw_calls_3d`, and `instances_drawn_3d`.
- **Deterministic Static Instancing & Dynamic Batch Consolidation (`openkor-render::scene_submit`)**:
  - Add multi-frame slice entry points `SceneSubmitter::submit_compiled_frames_masked` and `SceneSubmitter::submit_compiled_shadow_frames` (with single-frame methods delegating to them) and extend `SceneSubmitStats` with `instanced_batches`, `total_instances`, and `dynamic_batches_merged` (defining `batches_submitted` as post-consolidation GPU draw calls).
  - In strictly order-independent passes (Pass 0 Z-writing `state.z_write_enable == true` draws and Shadow passes), deterministically group repeated `StaticMeshKey` draws (via `BTreeMap` + first-seen insertion order `Vec`) by exhaustive `(StaticBufferId, first_index, index_count, Draw3DGroupKey)` / `ShadowGroupKey` into single `draw_3d_static_instanced` / `draw_shadow_3d_static_instanced` calls (keeping static-fallback paths pixel-identical via `draw_3d_instanced`), and consolidate matching `Dynamic` `TriangleList` batches (such as `$$TreeGenerator1` standing/fallen trees across both color and shadow passes, guarding Pass 3 ↔ Pass 5 depth-equal invariance) into shared world-space vertex/index buffers with identity `world_matrix`.
  - In order-sensitive passes (`!state.z_write_enable` Pass 0 `nozw`/decals, all Pass 1 `SrcAlpha/InvSrcAlpha` draws including `PreSsrEmissive`, water, glass, and globally back-to-front sorted `$$People`, plus painter's-order `!z_enable` Pass 2 such as cab/sky), strictly preserve exact draw order, coalescing only consecutive identical runs.
- **Multi-Room & Multi-Vehicle Consolidated Submission (`openkor-app::live_game::renderer`)**:
  - Route visible room, falling-tree, EnvProbe, and compiled-vehicle batch submissions (both Desktop prepass/SSR and single-pass TBDR/`Classic`/Android) in `LiveWorldRenderer` through `submit_compiled_frames_masked` / `submit_compiled_shadow_frames`, exposing aggregated `SceneSubmitStats` telemetry while keeping `openkor-oracle` bit-exact.

### Pure-Rust & 4-OS Portability Fit

All changes live inside `openkor-render` and `openkor-app` under `#![forbid(unsafe_code)]`, reusing the existing `@group(2)` / shadow `@group(1)` `VERTEX` `objects` SSBO (`<= 2` SSBOs/stage, `0` storage textures, `0` new shaders or crates), deterministic `BTreeMap` ordering, and zero headless-domain or retail-format changes.

### Out of Scope

- Mod sidecar PBR textures (`*_normal.png`, etc.), loading PSO pre-warming expansion, and expanded golden screenshot suite (Milestone 7.3).
- Any changes to simulation, physics, AI, `openkor-ui`, `openkor.ini`, `TRUCK.INI`, `.pl1`, `.tr`, or `openkor-oracle`.

## Capabilities

### New Capabilities

### Modified Capabilities
- `rust-render`: Hardware instanced `draw_3d_static_instanced` / `draw_3d_instanced` / `draw_shadow_3d_static_instanced`, `MaterialUniforms` deduplication + redundant `@group(2)` bind-group skip, `PassStoreStats` draw/instance counters, and deterministic multi-frame static instancing + dynamic `TriangleList` consolidation in `SceneSubmitter`.
- `rust-app`: Multi-room, EnvProbe, and multi-vehicle consolidated submission via `submit_compiled_frames_masked` / `submit_compiled_shadow_frames` in `LiveWorldRenderer` with verifiable retail draw-call reduction and bit-exact Oracle invariance.

## Impact

- Affected crates: `crates/openkor-render`, `crates/openkor-app`, and `docs/ROADMAP.md` (marking Milestone 7.2 complete).
- Zero changes to headless domain crates (`openkor-math`, `openkor-vfs`, `openkor-formats`, `openkor-scene`, `openkor-physics`, `openkor-ai`, `openkor-world`, `openkor-ui`, `openkor-oracle`), shaders, `openkor.ini`, `TRUCK.INI`, `.pl1`, or `.tr`.
