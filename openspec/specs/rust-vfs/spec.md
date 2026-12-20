# rust-vfs Specification

## Purpose

Provides the headless, `#![forbid(unsafe_code)]`, zero-dependency case-insensitive virtual filesystem abstraction (`Vfs` trait, `HostFs`, `MemoryVfs`, path separator normalization, and wildcard matching) so all Rust game crates work uniformly across Windows, Linux, macOS, and Android scoped storage.

## Requirements

### Requirement: Platform-agnostic case-insensitive VFS trait and deterministic listings
`crates/openkor-vfs` SHALL expose a `#![forbid(unsafe_code)]`, zero-dependency `Vfs` trait (`read`, `write`, `write_atomic`, `stat`, `list_dir`, `create_dir_all`, `remove_file`) with typed `VfsError` and `VfsMetadata`, returning directory entries in deterministic sorted order.

#### Scenario: Case-insensitive lookup across HostFs and MemoryVfs
- **WHEN** a caller writes `COMMON/Common1.ovl` or `TRUCK.INI` through `HostFs` or `MemoryVfs` and reads back `.\common\common1.ovl` or `truck.ini`
- **THEN** both backends resolve the existing entry case-insensitively and return the exact bytes without duplicating files on case-sensitive filesystems

#### Scenario: Directory listings are deterministically ordered
- **WHEN** `list_dir` enumerates a directory containing multiple files and subdirectories
- **THEN** entries are returned in deterministic sorted order with accurate `is_dir` metadata, independent of filesystem or hash iteration order

### Requirement: Path normalization and ASCII case-insensitive wildcard matching
`crates/openkor-vfs` SHALL normalize Windows backslashes (`\`) and redundant separators into `/` while preserving Windows drive prefixes and UNC roots, and SHALL provide `*`/`?` case-insensitive wildcard matching backing `Platform_WildcardMatchNoCase`.

#### Scenario: Wildcard pattern matching handles mixed case and glob wildcards
- **WHEN** `wildcard_match_nocase` matches `*`, `*.*`, `*.pl1`, and `sav?.TR` against mixed-case filenames
- **THEN** `*` and `*.*` match any filename, `*.pl1` matches `TEST.PL1` and `save.pl1`, `sav?.TR` matches `SAV1.tr`, and non-matching names return `false`

### Requirement: Atomic writes and directory cache invalidation in HostFs
`HostFs::write_atomic` SHALL write to a sibling temporary file before replacing the target path, preserve existing target filename case on case-sensitive filesystems, and invalidate affected cached directory listings on file creation, replacement, or deletion.

#### Scenario: Atomic overwrite updates existing mixed-case file without leaving temp artifacts
- **WHEN** `HostFs::write_atomic` writes `truck.ini` in a directory containing `TRUCK.INI`
- **THEN** `TRUCK.INI` is updated in place with the new contents, no sibling duplicate or temp file remains, and subsequent `stat`/`read` calls observe the updated file immediately

### Requirement: Streaming seekable read handle on Vfs
`crates/openkor-vfs` SHALL expose a streaming `VfsReadSeek` (`Read + Seek + Send`) supertrait and default-implemented `Vfs::open_read` method (falling back to `std::io::Cursor::new(self.read(path)?)`), with `HostFs` overriding `open_read` to return a case-insensitively resolved `std::fs::File` without buffering the whole file in RAM and mapping missing paths to `VfsError::NotFound`.

#### Scenario: HostFs streams large files without loading whole file into RAM
- **WHEN** a caller invokes `HostFs::open_read` on a mixed-case path such as `.\KotrDemo.avi`
- **THEN** `HostFs` resolves the existing file case-insensitively and returns a seekable `Read + Seek` stream positioned at byte `0` that supports random seeks and incremental reads

#### Scenario: MemoryVfs and custom Vfs backends inherit working streaming fallback
- **WHEN** a caller invokes `MemoryVfs::open_read` on an existing or missing path
- **THEN** existing files return a seekable cursor with identical bytes to `read()`, and missing paths return `VfsError::NotFound`

### Requirement: Layered case-insensitive OverlayVfs over a writable base Vfs
`crates/openkor-vfs` SHALL expose a `#![forbid(unsafe_code)]`, zero-dependency `OverlayVfs` that stacks zero or more ordered read-only overlay `Vfs` layers over a writable base `Vfs`, resolving `read`, `open_read`, and `stat` from highest-priority overlay down to base, merging `list_dir` deterministically with case-insensitive deduplication, and routing all mutations exclusively to the base layer.

#### Scenario: Higher-priority overlays override lower overlays and base case-insensitively
- **WHEN** `OverlayVfs` stacks two overlays (`top`, `mid`) over `base`, where `base` has `ENV/ap.res` and `TRUCK.INI`, `mid` has `env/AP.RES` and `ENV/extra.b3d`, and `top` has `ENV/ap.res`
- **THEN** `read`, `open_read`, and `stat` on `.\env\ap.res` return `top`'s file, `ENV/extra.b3d` returns `mid`'s file, `truck.ini` returns `base`'s file, and non-`NotFound` errors (`InvalidPath`, `Io`) propagate immediately without falling through

#### Scenario: Merged directory listings are sorted and deduplicated without mutating overlays
- **WHEN** `list_dir` enumerates a directory present across multiple layers (including an empty directory present only in an overlay or mixed-case overlapping filenames) and callers invoke `write`, `write_atomic`, `create_dir_all`, or `remove_file`
- **THEN** `list_dir` returns a deterministically sorted union with higher-priority metadata winning on case-insensitive collisions (returning `Ok(vec![])` for an empty overlay-only directory and `NotFound` only if absent from every layer), all write/create/remove operations modify only the base `Vfs` leaving overlays untouched, and `remove_file` on an overlay-only path returns `Err(VfsError::NotFound)` without creating whiteouts

### Requirement: Rooted HostFs Path Confinement
`HostFs::with_root` SHALL confine all path operations strictly within its root directory by rejecting absolute paths and `..` traversal components that escape above root with `VfsError::InvalidPath`, while unrooted `HostFs::new()` continues to accept absolute host paths.

#### Scenario: Parent traversal escaping root is rejected
- **WHEN** a caller passes `../outside.pl1` or `sub/../../outside.pl1` to `HostFs::with_root`
- **THEN** read, write, stat, list_dir, and remove_file return `Err(VfsError::InvalidPath(_))` without touching the host filesystem

#### Scenario: Absolute path passed to rooted HostFs is rejected
- **WHEN** a caller passes `/tmp/outside.pl1` (or a Windows drive/UNC path) to `HostFs::with_root`
- **THEN** the operation fails closed with `Err(VfsError::InvalidPath(_))`

### Requirement: Crash-Safe Atomic Writes Without Destructive Fallback
`HostFs::write_atomic` SHALL flush and `sync_data()` its sibling temporary file before replacing the target path, and MUST NOT fall back to truncating `fs::write(dst, data)` when temporary file creation fails.

#### Scenario: Temp file creation failure preserves existing target file
- **WHEN** `HostFs::write_atomic` cannot create its sibling temporary file (for example on a read-only directory or exhausted disk)
- **THEN** it returns `Err(VfsError::Io(_))` and leaves any existing target file intact

### Requirement: Bottom-to-Top Multi-Layer File Collection on Vfs
`crates/openkor-vfs` SHALL expose a default-implemented `Vfs::read_all_layers(&self, path: &str) -> Result<Vec<Vec<u8>>, VfsError>` returning all existing copies of `path` in bottom-to-top precedence order (`base` first, highest-priority overlay last), with `OverlayVfs` overriding it to recurse through base and overlays while skipping `NotFound` and propagating `InvalidPath` or `Io` immediately.

#### Scenario: OverlayVfs collects stacked config files in base-to-top order
- **WHEN** `OverlayVfs` stacks two overlays (`top`, `mid`) over `base`, where `base` and `top` contain `materials.ini` (with mixed case `MATERIALS.INI`), `mid` omits it, and a caller invokes `read_all_layers("materials.ini")`
- **THEN** `read_all_layers` returns `[base_bytes, top_bytes]` in bottom-to-top order, returns `Ok(vec![])` for a path absent from every layer, flattens nested `OverlayVfs` stacks in identical precedence order, and propagates `VfsError::InvalidPath` immediately without falling through
