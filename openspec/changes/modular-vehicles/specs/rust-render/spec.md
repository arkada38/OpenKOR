# rust-render Specification (Delta: modular-vehicles)

## ADDED Requirements

### Requirement: GPU-Resident Modular Exterior 3D Vehicle Bank (`Vehicle3dBank`)
`crates/openkor-render` SHALL provide `Vehicle3dBank` (`#![forbid(unsafe_code)]`) loading `vehicles/<id>/exterior.glb` into per-vehicle GPU `StaticBufferId` slabs with shared glTF PBR swizzling and `COLOR_0 * baseColorFactor` baking, hub-normalized `Wheel0..5` animation (preserving retail override hub deltas), optional `Cab` suspension rock (`rock_x`/`rock_y`), `CabPaint` tinting, emissive `Light_Head`/`Tail`/`Brake`/`Reverse`, optional `Damage*` toggles, and leak-free unload/hot reload.

#### Scenario: Exterior 3D vehicle animates wheels, cab rock, lights, paint, and hot-reloads cleanly
- **WHEN** `Vehicle3dBank` loads `exterior.glb` for an added vehicle and a retail override, evaluates live `wheel_mats`, `rock_x`/`rock_y`, `paint_rgb`, light flags, and damage slots, and executes `reload_all` and `unload_all`
- **THEN** each `Wheel0..5` spins/steers around its hub center without double-translation or wobble, `Cab` rocks cleanly while wheels stay grounded, failed reloads retain prior GPU slabs, and `unload_all` destroys all owned buffers and textures

### Requirement: Transparent Exterior Glass (`Glass_Ext`) Ordered Across Prepass, Main Opaque, and `PostSsr1x`
`Vehicle3dBank` SHALL submit opaque exterior hull and wheel meshes to CSM/Spot Shadows, draw opaque hull plus `ExteriorInterior` (`LOD1`) in Pass 3 `Prepass` and Pass 5 `MainOpaque` (`LessEqual`, suppressing `ExteriorInterior` for 1st-person player cab), draw translucent `Glass_Ext` afterward in Pass 7 `PostSsr1x` (or post-opaque, Mirrors, `EnvProbe`), key `Cabin3dBank` by `(vehicle_id, fallback_prefix)`, and support `UiRenderer` `VfsPng` caching/eviction.

#### Scenario: Transparent exterior glass reveals interior cleanly under Desktop SSR, Shadows, and Mirrors
- **WHEN** a modular vehicle with `ExteriorInterior` and translucent `Glass_Ext` renders under Desktop Prepass + SSR, Shadows, and Mirrors
- **THEN** Pass 3 `Prepass` writes opaque hull and `ExteriorInterior` depth, CSM/Spot Shadows cast from the opaque hull, Pass 7 `PostSsr1x` blends `Glass_Ext` cleanly over `ExteriorInterior`, mirror culling flips accurately on `mirror_parity`, and `Cabin3dBank` switches between a mod truck and its retail `inherit` without cache collisions
