# Spec Delta

## ADDED Requirements

### Requirement: Offscreen `ForwardHemi` 3D RTT Side-Mirror Targets in `RenderEngine`
`RenderEngine` SHALL manage two lazily-allocated offscreen `ForwardHemi` side-mirror RTT slots (`Left`, `Right`) with adaptive portrait/landscape resolution (`128×256` Android/Low, `256×512` Desktop Med/High/Custom, `384×768` Ultra), full isolation from main-pass state/counters, `ResolveLinearOnly` resolution into `Rgba8UnormSrgb` `TextureId`s strictly before main `SceneHDR` opens, sRGB `.msk` upload, and clean teardown on `Classic` or `suspend_surface()`.

#### Scenario: Offscreen mirror RTT pass renders in ForwardHemi, resolves cleanly, and preserves single-pass MSAA
- **WHEN** `RenderEngine` executes `begin_side_mirror_pass(Left, size)` under `ForwardHemi` (`cull = 2` mirrored projection) -> 3D draw -> `end_side_mirror_pass()`, renders a main 4x MSAA `SceneHDR` pass sampling `side_mirror_texture_id(Left)` alongside an sRGB-uploaded `.msk` bezel, and later calls `clear_side_mirror_targets()`
- **THEN** the offscreen mirror target renders and resolves via `ResolveLinearOnly` into a valid registered `Rgba8UnormSrgb` `TextureId` without clobbering `primary_view_proj`, `hdr_dirty`, or `stats.scene_passes`, the main `SceneHDR` pass remains unbroken (`scene_passes == 1`), `enqueue_warmup_pipelines` warms 1× `cull = 2` mirror PSOs idempotently, and `clear_side_mirror_targets()` destroys all mirror GPU resources cleanly

### Requirement: Modular 3D `.glb` Cabin Bank, Animation, Lighting, and Hot Reload
`crates/openkor-render` SHALL provide `Cabin3dBank` loading `cabins/<Prefix>/cabin.glb` and `cabin.ini` (`schema_version = 1`, `#![forbid(unsafe_code)]`), swizzling glTF `(G, B)` → `(R, G)` roughness/metallic maps, animating 3D pivots (`rest_col * R_col`), binding `Glass` (`SelectArg2` alpha + normalized `uv1`) and `MirrorGlassL/R`, toggling `Hood*`/`Prop_*`/`Indicator_*`, scaling backlighting (clearing `PBR_MAP_EMISSIVE` when off), and supporting leak-free hot reload.

#### Scenario: 3D GLB cabin renders with depth testing, 3 wipers, RTT mirrors, backlighting, conditional nodes, and hot reload
- **WHEN** `Cabin3dBank` loads a `cabins/Zil/cabin.glb` + `cabin.ini` containing opaque/cutout/blend meshes (including textureless `baseColorFactor`, `emissiveFactor`-only, and `det < 0` mirrored nodes), `Wheel`, `Speed`/`Tacho`/`Fuel`, 3 wipers (`Wiper0..2`), 3-sector `Glass` (with and without `TEXCOORD_1`), `MirrorGlassL`/`MirrorGlassR`, `Indicator_Handbrake`, and `Prop_Radar`, renders across daytime/nighttime/rain/STO states under `ForwardHemi` and Desktop `CabMsaa`, and reloads after a file edit
- **THEN** opaque geometry writes Reversed-Z depth via `CompareFunc::LessEqual`, glTF `(G, B)` roughness/metallic maps swizzle cleanly to `(R, G)`, textureless PBR materials keep Stage 0 active, all 3 wipers and `Wheel`/needles rotate around their authored 3D pivots, `Glass` preserves raindrop alpha via Stage 1 `SelectArg2` and normalized `uv1`, `MirrorGlassL/R` sample live RTT textures, `Indicator_Handbrake` glows with Bloom off, `Prop_Radar` toggles on `radar_installed`, backlight-off clears `PBR_MAP_EMISSIVE`, `enqueue_warmup_pipelines` warms `.glb` cabin PSOs, and reload/`unload_all` destroy all old GPU resources with zero leaks
