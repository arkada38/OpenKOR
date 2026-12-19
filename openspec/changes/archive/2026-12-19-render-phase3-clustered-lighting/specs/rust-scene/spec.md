# Spec Delta: rust-scene

## ADDED Requirements

### Requirement: Global Subtree Lamp Promotion and Read-Only OffscreenLamps Frustum Query
`crates/openkor-scene` SHALL track per-node `has_light_in_subtree` flags (recomputed to a fixed point across `Instance` links) and expose a read-only `collect_cluster_lights_in_frustum` query honoring `LayeredOverrides` that collects enabled `Point`/`Spot` lights (`global_pass` true or false, with finite linear-only ranges `<= 250 m`) intersecting the camera frustum even when offscreen, excluding specified outer roots and deduplicating deterministically.

#### Scenario: Offscreen, linear-only, behind-camera Lod, and instanced streetlamps illuminate frustum without mutating SceneGraph
- **WHEN** a `SceneGraph` mounts a map cluster containing a `global_pass == false` streetlamp behind the camera (including inside a `mode == 1` `Lod` node), a linear-only (`att2 == 0, att1 > 0`) lamp, an `Instance` lamp whose target resides in excluded `COMMON`, an `ILLUM_LEVEL`-switched lamp toggled on via `SceneOverrides`, and an excluded `COMMON` sky-dome `sky_lamp`
- **THEN** `collect_cluster_lights_in_frustum` returns the behind-camera, `Lod`, finite-range linear-only, instanced, and switch-enabled world lamps with exact world transforms and `<= 250 m` radii, skips excluded `COMMON` root sky lights and disabled switches, deduplicates repeated visits deterministically, and leaves `&SceneGraph` unmutated

### Requirement: Procedural Tree Spherical-Crown Normals and Lit Foliage Mode
`crates/openkor-scene` SHALL compute deterministic outward spherical-crown normals blended toward `+Z` on `$$TreeGenerator1` canopy vertices (and radial outward normals on trunk prism vertices), and when `DrawCompileOptions::lit_procedural_trees` is enabled SHALL emit lit tree batches (`lighting_enable == true`, `color_vertex == true`) carrying vertical ambient-occlusion vertex colors (`1.0 / 0.84 / 0.66`) instead of pre-baked `Sky_LightColours`.

#### Scenario: Procedural tree emits outward spherical-crown normals and switches cleanly between Classic baked and Clustered lit modes
- **WHEN** `compile_procedural_tree_batch_with_sway` compiles an upright (`still == false`) and a fallen (`still == true`) `$$TreeGenerator1` tree with `lit_procedural_trees == false` versus `lit_procedural_trees == true`
- **THEN** all crown vertices carry finite unit-length normals pointing outward from the canopy center blended toward `+Z`, trunk vertices carry outward radial normals, `lit_procedural_trees == false` reproduces retail `Sky_LightColours` vertex colors with `lighting_enable == false`, and `lit_procedural_trees == true` sets `lighting_enable == true` and `color_vertex == true` with neutral grayscale vertical-AO vertex colors
