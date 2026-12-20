# rust-vfs Delta Specification — Phase 7.3

## ADDED Requirements

### Requirement: Bottom-to-Top Multi-Layer File Collection on Vfs
`crates/openkor-vfs` SHALL expose a default-implemented `Vfs::read_all_layers(&self, path: &str) -> Result<Vec<Vec<u8>>, VfsError>` returning all existing copies of `path` in bottom-to-top precedence order (`base` first, highest-priority overlay last), with `OverlayVfs` overriding it to recurse through base and overlays while skipping `NotFound` and propagating `InvalidPath` or `Io` immediately.

#### Scenario: OverlayVfs collects stacked config files in base-to-top order
- **WHEN** `OverlayVfs` stacks two overlays (`top`, `mid`) over `base`, where `base` and `top` contain `materials.ini` (with mixed case `MATERIALS.INI`), `mid` omits it, and a caller invokes `read_all_layers("materials.ini")`
- **THEN** `read_all_layers` returns `[base_bytes, top_bytes]` in bottom-to-top order, returns `Ok(vec![])` for a path absent from every layer, flattens nested `OverlayVfs` stacks in identical precedence order, and propagates `VfsError::InvalidPath` immediately without falling through
