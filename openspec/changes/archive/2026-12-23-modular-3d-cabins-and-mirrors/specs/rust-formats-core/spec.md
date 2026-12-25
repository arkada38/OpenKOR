# Spec Delta

## ADDED Requirements

### Requirement: Pure-Rust Validated `glTF 2.0 / .glb` Binary Scene Parser
`crates/openkor-formats` SHALL provide a `#![forbid(unsafe_code)]`, zero-dependency `gltf` module parsing binary `.glb` v2 files via bytes or `Vfs` with deterministic `BTreeMap` layout, strict bounds caps (`<= 64 MiB`), embedded PNG decoding, node transforms, indexed/non-indexed meshes with dual UVs and flat-normal fallback, PBR materials, and proper right-handed glTF Y-up to OpenKOR Z-up conversion (`(x, -z, y)`).

#### Scenario: Valid binary GLB parses hierarchy, PBR materials, textures, and Z-up transforms while hostile or unsupported files fail safely
- **WHEN** `openkor_formats::gltf::parse_glb` parses valid `.glb` files containing nested `T/R/S` and `matrix` nodes (including `det < 0` mirrored nodes), `u8`/`u16`/`u32`/non-indexed primitives with `byteStride`, missing `NORMAL`, normalized `u8`/`u16` `TEXCOORD`/`COLOR_0`, `OPAQUE`/`MASK`(`alphaCutoff`)/`BLEND` PBR materials (`doubleSided`, default factors), and embedded PNG textures, and also parses truncated, oversized, out-of-bounds, `sparse`, Draco/Meshopt/Basis, and invalid-JSON `.glb` buffers
- **THEN** valid GLB vertices, normals, and quaternions convert cleanly to OpenKOR Z-up (`det = +1`, CCW winding preserved), missing normals synthesize flat face normals, embedded PNGs decode to RGBA8, PBR factors/texture indices resolve accurately, and every malformed, hostile, or unsupported input returns a typed `GltfError` without panicking or excessive allocation
