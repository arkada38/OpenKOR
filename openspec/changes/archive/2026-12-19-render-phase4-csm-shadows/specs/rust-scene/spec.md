# Spec Delta: rust-scene

## ADDED Requirements

### Requirement: Portal-Free Read-Only Shadow Caster Traversal with Behind-Camera LOD Parity
`crates/openkor-scene` SHALL expose a read-only `collect_shadow_casters_with_overrides` query honoring `LayeredOverrides` that visits loaded rooms whose conservative caster bounds (including `Instance`, `ProceduralTree`, and `People`) intersect inward-normal orthographic planes without portal clipping, evaluates LODs via unsigned Euclidean main-camera distance (`primary_slot` only, never culling behind-camera `mode == 1` casters), skips sky/hidden subtrees, and leaves `SceneGraph` unmutated.

#### Scenario: One-way portals, behind-camera mode-1 LODs, instanced buildings, and SceneOverrides produce complete deterministic casters
- **WHEN** `collect_shadow_casters_with_overrides` runs over a `SceneGraph` containing two rooms joined by a back-facing/one-way portal, a `mode == 1` `Lod` building behind the main camera, a cross-fading `Lod` prop, a room containing only transformed `Instance` / `ProceduralTree` / `People` casters, a dynamic vehicle overridden via `SceneOverrides`, and an excluded `COMMON` sky dome
- **THEN** casters in all intersecting rooms (including the behind-camera `mode == 1` `Lod` and instanced/tree-only room) are collected with `primary_slot` only (no duplicate `fade_neighbor`), `SceneOverrides` transforms and switches apply cleanly, sky/hidden nodes are excluded, repeated calls return identical deterministic ordering, and `&SceneGraph` remains unmutated
