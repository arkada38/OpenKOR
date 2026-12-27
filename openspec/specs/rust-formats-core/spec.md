# rust-formats-core Specification

## Purpose

Provides `#![forbid(unsafe_code)]` pure-Rust retail IO codecs and format parsers in `crates/openkor-formats` (CP1251 text encoding, Win32-parity 8-bit/CP1251 INI engine, pure-Rust RFC 1952 gzip, MS-CFB v3 storage, `.res`/PE `.rsrc` resource archives + DIB decoding, explicit little-endian wire codecs, `.b3d`/`.res`/`.ovl` scene archives, and `.txr`/`.tga`, `.msk`, `.plm`, and `.sft`/`.fon` visual binary decoders).

## Requirements

### Requirement: Canonical CP1251 codec for UTF-8, UTF-16, dual-locale saves, and retail pager text
`crates/openkor-formats` SHALL provide Windows-1251 ↔ UTF-8 and Windows-1251 ↔ UTF-16 codecs preserving all 256 byte values, supporting dual-locale CP1252-widened UTF-16 decoding for `.pl1` saves, and providing retail pager encoding (`Ё/ё -> Е/е`, `«/» -> "`, `–/— -> -`, `№ -> #`).

#### Scenario: CP1251 round-trip and dual-locale UTF-16 decoding match retail CFBF parity
- **WHEN** CP1251 Cyrillic text (including `Ё`, `ё`, `№`, `°`, `«`, `»`) is encoded to UTF-8 or UTF-16 and decoded back, or when English-Windows CP1252-widened UTF-16 code units are decoded via `utf16_to_cp1251`
- **THEN** round-trip bytes match the original CP1251 sequence identically and dual-locale UTF-16 code units recover the original CP1251 bytes cleanly

### Requirement: Win32-parity 8-bit/CP1251-safe INI parser, non-destructive writer, and cache
`crates/openkor-formats` SHALL parse and update INI files with Win32 `GetPrivateProfile*` / `WritePrivateProfileStringA` semantics: ASCII case-insensitive section/key lookup preserving bytes `>= 0x80`, leading-`;` comments only (inline `;` kept verbatim), outer quote stripping, `0x`/base-10 integer parsing, and comment-preserving atomic writes via `Vfs` (retiring the dead Stage-4 FFI `IniCache` and double-NUL buffer helpers).

#### Scenario: Retail INI parity with Win32 semantics and non-destructive updates
- **WHEN** `openkor_formats::ini` parses and updates synthetic edge cases and retail `TRUCK.INI`, `WEATHER.INI`, and `kmjin.ini` via `Vfs`
- **THEN** inline `;` values, outer-quoted values, CP1251 bytes, integer rules, and comment-preserving atomic updates match Win32 behavior identically

### Requirement: Reentrant pure-Rust RFC 1952 gzip replacing legacy 1993 gzip 1.2.4 C code
`crates/openkor-formats` SHALL provide reentrant, panic-free RFC 1952 gzip compression and bounded-output decompression using pure-Rust DEFLATE without C/zlib dependencies or process-aborting `exit(1)` paths, retiring the legacy gzip 1.2.4 code from `src/terrain/gzip.cpp` and `src/terrain/terrain_grid.cpp`.

#### Scenario: Gzip compress and decompress round-trip and reject corrupt inputs safely
- **WHEN** `Gz_Compress` and `Gz_Decompress` (and `openkor_formats::gzip`) compress and decompress empty, small, and multi-kilobyte payloads or receive truncated/corrupt/non-gzip inputs
- **THEN** valid payloads round-trip bit-identically and invalid inputs return a typed error / `-1` without terminating the process, freeing the caller's input stream (avoiding double-free), or leaking memory

### Requirement: Symmetric Rust allocator ownership across legacy-ffi and C++ format tests
`crates/legacy-ffi` SHALL expose `Ht2OwnedBytes` and paired `openkor_free_bytes` so Rust-allocated byte buffers are freed exclusively by Rust across MSVC `/MT` and POSIX CRT boundaries, and `CMakeLists.txt` SHALL link `openkor_ffi` into `test_platform_sdl`, `test_portable_os`, `test_cfbf`, and a new `test_formats` ctest target.

#### Scenario: Cross-target tests and regression oracle pass with Rust VFS and core formats active
- **WHEN** `ctest` and `tools/run_scenarios.py` run across Windows (`ARM64`, `ARM64-dbg`, `x64`) and WSL2 Linux (`ARM64`)
- **THEN** `test_formats`, `test_portable_os`, `test_cfbf`, `test_platform_sdl`, `cargo_test`, `rust_audit`, and all 3 headless oracle scenarios pass with zero leaks, crashes, or divergence

### Requirement: Pure-Rust MS-CFB v3 compound file storage replacing C++ cfbf.cpp
`crates/openkor-formats` SHALL parse (v3/v4) and serialize (v3) MS-CFB compound files via `Vfs` (512B sectors, FAT, DIFAT >109 sectors, 64B MiniFAT/MiniStream <4096B, balanced §2.6.4 RB-tree with ASCII/Cyrillic/Latin-1 folding, iterative traversal, dual-locale CP1251/CP1252 UTF-16LE names, 31-UTF-16-unit limit, cycle/bounds guards) using explicit `commit()` persistence without silent commit-on-`Drop` side effects.

#### Scenario: Bidirectional ole32.dll interop, DIFAT chaining, corruption rejection, and retail DRIVER.pl1
- **WHEN** `openkor-formats` tests run create/open/delete/enumerate with explicit `commit()`, >7.5 MB DIFAT chaining, cyclic-FAT/self-loop-DIFAT/truncated/embedded-NUL rejection, 31-char Cyrillic names, and retail `DRIVER.pl1` reading
- **THEN** all streams, dual-locale names, and MS-CFB structures match retail identically without panics, stack overflow, or bounds errors

#### Scenario: Refcounted handle lifecycle, overwrite rules, and safe FFI edge cases
- **WHEN** callers mutate streams or sub-storages and call `commit()` explicitly versus dropping handles without calling `commit()`, overwrite an existing stream vs sub-storage, invoke re-entrant enumeration, destroy a sub-storage with open child handles, or write to read-only streams
- **THEN** explicit `commit()` persists changes atomically, dropping uncommitted handles leaves the backing file on disk intact (preventing partial-write corruption), `CreateStream` preserves original UTF-16LE names in place, re-entrant enumeration does not deadlock, and tombstoned handles fail cleanly without UAF/ABA

### Requirement: Pure-Rust .res and PE .rsrc resource archive parser and DIB decoder
`crates/openkor-formats` SHALL parse non-empty `.res` and PE32/PE32+ `.rsrc` archives via bytes or `Vfs` (32 MiB/65536-entry DoS caps, `DataDirectory[2].Size` + multi-section RVA bounds, `ResourceKey::Id`/`Name`), decode `RT_STRING` UTF-16LE blocks (`0` on explicit empty slots; `"King Of The Road"` fallback only for missing/truncated ID `130`), select `RT_GROUP_ICON`, and decode `BI_RGB` 1/4/8/24/32-bpp DIB/icon-AND-mask ARGB32 bitmaps backing `Platform_LoadResource*`.

#### Scenario: Synthetic .res and PE32/PE32+ .rsrc, malformed DIBs, and retail king.res / king.exe parity
- **WHEN** `test_portable_os` and `openkor-formats` tests load empty/missing archives, synthetic `.res` and PE32/PE32+ `.rsrc` files (including explicit empty string 130, `biSize > 40`, `topDown`, 1/4/8/24/32-bpp, `INT32_MIN` height, aliased/corrupt PEs), and retail `king.res` / `king.exe`
- **THEN** 3-state reload (`NULL`/`""`/path), lazy loading, string 130 fallback, `TITLEBMP`/`TITLEBMPE`, icon 130, raw resource slices (with optional `outSize`), shutdown cleanup, and malformed-input rejection match C++ behavior identically

### Requirement: Explicit little-endian wire codecs for .pl1, .tr, and engine/truck binary records
`crates/openkor-formats` SHALL provide explicit little-endian streaming and exact-byte typed codecs matching all 17 engine wire records in `src/engine/engine_wire_formats.h` and all 14 truck wire records in `src/truck/truck_wire_formats.h` (excluding pointer-bearing `VehicleResDescMem`), preserving `NetObjMsg` unions/padding and `PlacedObjRes160` raw `+92` bits without unsafe casts.

#### Scenario: Per-field offset tests, C++↔Rust differential round-trips, and retail DRIVER.pl1 decoding
- **WHEN** `openkor-formats` unit tests check exact LE byte offsets for all 31 wire structs and decode `DRIVER.pl1` streams (`settings`, `$dev_000`, `env`, `stat`, `cont`), and `test_formats` verifies C++ packed structs against Rust codecs via `openkor_wire_roundtrip`
- **THEN** serialized bytes are bit-for-bit identical, truncated buffers return typed errors cleanly, and retail `DRIVER.pl1` streams decode with valid fields

### Requirement: Pure-Rust binary .b3d scene archive parser
`crates/openkor-formats` SHALL parse retail `.b3d` binary scene archives from byte slices or `Vfs`, converting CP1251 names to UTF-8, enforcing strict bounds and recursion limits, and decoding headers, material tables, and all 40 valid retail node kinds in `0..=41` (rejecting unknown kinds `32`, `38`, and `>41`) including meshes, animated vertex blocks, volumes, triggers, portals, switches, lights, LODs, sprites, flat-face chains, and `way*` road paths.

#### Scenario: Parse all 45 retail .b3d scene files without error
- **WHEN** `openkor_formats::b3d::parse_b3d` decodes every retail `.b3d` file in `../game` (including `ENV/`, `COMMON/`, `MENV/`, and `VEHICLES/` archives such as `ak.b3d`, `as.b3d`, `at.b3d`, `ap.b3d`, and `trucks.b3d`)
- **THEN** every archive parses with zero errors, consumes the entire node stream through its `222` terminator, preserves all material names as valid UTF-8, and records every node kind and child slot accurately

#### Scenario: Reject truncated, malformed, or hostile .b3d archives safely
- **WHEN** `parse_b3d` receives bad magic bytes, out-of-range section offsets, malformed stream tags (`111`/`333`/`444`/`555`/`222`), negative or huge element counts, excessive nesting depth, or unknown node kinds
- **THEN** it returns a typed `B3dError` without panicking, integer overflow, or excessive allocation

### Requirement: Pure-Rust retail scene .res/.rmp resource pack and material parser
`crates/openkor-formats` SHALL parse retail scene resource packs (`.res`/`.rmp`) in both binary NUL-delimited embedded-payload mode and plain-text line mode, decoding `COLORS`, `EFFECTS`, `SOUNDFILES`, `SOUNDS`, `MASKFILES`, `TEXTUREFILES`, `MATERIALS`, `PALETTEFILES`, and `BACKFILES`, plus material attribute lines (`col`, `tex`/`ttx`/`itx`, `msk`, `transp`, `specular`, `reflect`, `power`, `usecol`, `env*`, `coord`, `att`, `par`, `move`, `RotPoint`, `rot`, and surface flags).

#### Scenario: Parse all 141 retail .res resource packs and decode material flags identically to C++
- **WHEN** `openkor_formats::scene_res::parse_scene_res` decodes every retail `.res` file in `../game` (including `LOAD.RES`, `COMMON/`, `ENV/`, `MENV/`, `MTB/`, and `MTR/`) and `parse_material_spec` parses material attribute strings
- **THEN** all 141 files parse with zero errors, all embedded payload byte ranges lie strictly within input bounds, and parsed material indices, flags, UV motion, and reflection parameters match `Material_Read`

#### Scenario: Reject unknown section keywords or out-of-bounds embedded payloads
- **WHEN** `parse_scene_res` encounters an unrecognized section keyword, negative entry count, or embedded payload length exceeding remaining bytes
- **THEN** it returns a typed `SceneResError` cleanly without panicking

### Requirement: Pure-Rust .ovl overlay definition parser
`crates/openkor-formats` SHALL parse retail `.ovl` overlay definition files from byte slices or `Vfs` with CP1251-to-UTF-8 conversion, decoding `CLUSTER` resource sets (`.txr`/`.tga` images, `.msk` masks, `.wav` sounds, nested cluster references), named/unnamed `OVERLAY` groups, and `ROOM` descriptors (cluster binding, backdrop image, palette files).

#### Scenario: Parse all 11 retail .ovl files cleanly
- **WHEN** `openkor_formats::ovl::parse_ovl` decodes every retail `.ovl` file in `../game`
- **THEN** all 11 files parse with zero errors and classify every entry into its exact cluster, overlay, or room section

### Requirement: Pure-Rust retail .txr/.tga texture and mipmap decoder
`crates/openkor-formats` SHALL decode retail `.txr` and `.tga` textures from byte slices, `Vfs`, or `SceneResFile` payloads: supporting 8-bit BGR24 colormapped and 16/24/32-bit uncompressed truecolor headers (plain 16-bit `RGB555` default, opaque 24-bit `XRGB8888`), top-down/bottom-up rows, order-independent `LOFF` chunks (`LVMP`, 16B/28B `PFRM` `RGB565`/`RGB555`/`ARGB4444`/`XRGB8888`/`ARGB8888`/`V8U8`, `bumpcoord`, `LVLS`/`LVLH`/`LEVL`, `ENDR`), `"ttx"` colorkeys, and RGBA8 edge dilation.

#### Scenario: Decode all 12,229 retail TEXTUREFILES payloads and synthetic LOFF/LVMP/LVLS textures
- **WHEN** the `.txr`/`.tga` decoder parses every embedded `TEXTUREFILES`/`BACKFILES` entry across all 141 retail `.res` archives in `../game` as well as synthetic `Index8`, plain-16b `RGB555`, 24b `XRGB8888`, `RGB565`, `ARGB4444`, `ARGB8888`, `V8U8`, `LVMP`-before-`PFRM`, `LVLS`, and `"ttx"` colorkeyed inputs
- **THEN** all 12,229 retail textures decode with zero errors, row orientation and mip dimensions match retail layout, `"ttx"` keys `Index8`/opaque `RGB565`/`RGB555`/`XRGB8888` while preserving explicit `ARGB4444`/`ARGB8888` alpha and dilating cutout borders, and `V8U8` maps signed bump deltas

#### Scenario: Reject truncated or invalid .txr/.tga headers, palettes, and extension chunks safely
- **WHEN** the `.txr`/`.tga` decoder receives truncated headers, unsupported image/colormap depths, out-of-range colormap indices, invalid `LOFF` offsets, unrecognized or 17..=27B `PFRM` chunks (including `ARGB1555`), or truncated pixel/mip streams
- **THEN** it returns a typed error without panicking, integer overflow, or out-of-bounds reads

### Requirement: Pure-Rust retail .msk RLE span mask, .plm palette, and .sft/.fon font decoders
`crates/openkor-formats` SHALL decode retail `.msk` RLE masks (`MASK` via external `Palette256`, raw 8-bit `MSKR`/`MSK8`, LE `RGB565` `MS16`), `.plm` palettes (`PLM\0`, 4-byte-aligned `PALT` and per-tag `OPAC`/`OP16`, `FOG\0`/`FO16`, `INTE`/`IN16` LUTs, grayscale+8-entry default and `>>8` blended palettes), and `.sft`/`.fon` fonts (`widths[0] != 0` proportionality, raw non-zero pixel cell scan, and retained `TxrImage` atlas) from slices, `Vfs`, or `SceneResFile`.

#### Scenario: Decode all 1,056 retail MASKFILES, 4 PALETTEFILES, 7 .fon, and 2 .sft assets cleanly
- **WHEN** the `.msk`, `.plm`, and font decoders parse every `MASKFILES` and `PALETTEFILES` payload across all 141 retail `.res` packs (including `LOAD.RES` `OPAC`+`INTE`) plus all retail `.fon` (including `matrix.fon` and `icon.fon`) and `.sft` (`MENU.SFT`, `D1.SFT`) files in `../game`
- **THEN** every retail mask, palette, and font decodes with zero errors, RLE rows sum strictly within declared widths, `.plm` LUT table counts/sizes and RGB entries match `Palette_Load`, `MENU.SFT` resolves fixed `default_width` while `matrix.fon` detects `0x0001`/`0x0002` markers, and color `.fon` atlases survive intact

#### Scenario: Reject malformed .msk RLE runs, .plm chunks, and truncated font files safely
- **WHEN** the `.msk`, `.plm`, or font decoders encounter unknown magic tags, zero-step or width-overflowing RLE runs, truncated 4-byte-aligned `.plm` chunks, zero or `>= 255` cell dimensions, or truncated glyph bitmaps
- **THEN** each decoder returns a typed error cleanly without panicking or out-of-bounds access

### Requirement: Pure-Rust RIFF AVI 1.0 streaming demuxer
`crates/openkor-formats` SHALL provide a `#![forbid(unsafe_code)]` RIFF AVI 1.0 demuxer operating over `Read + Seek` or `Vfs::open_read` that parses `hdrl` (`avih`, `strh`, `strf`), `idx1` (both `movi`-relative and absolute offsets) with `movi`/`LIST rec` scan fallback, ignores `##pc` palette-change chunks, enforces bounds against malformed/truncated inputs, and reads video and uncompressed PCM audio chunks on demand.

#### Scenario: Parse retail AVI and BNE headers and stream chunks
- **WHEN** the demuxer opens any retail `.avi` (`kotr.avi`, `kotrDemo.avi`) or `.bne` (`TRirr.bne`, `trp.bne`, etc.) file via `Vfs`
- **THEN** it reports accurate frame dimensions, `rate / scale` FPS, video FourCC (`cvid` or `IV50`), PCM `WAVEFORMATEX` parameters (`tag=1`, `22050 Hz`, 16-bit mono), and deterministic video/audio chunk tables

#### Scenario: Fallback to movi scan when idx1 is absent and reject malformed inputs
- **WHEN** an AVI lacks an `idx1` chunk (including nested `LIST rec` records) or contains truncated/out-of-bounds chunk sizes
- **THEN** a valid indexless AVI builds its chunk tables by scanning `movi`, while truncated or invalid RIFF headers return typed errors without panicking

### Requirement: Pure-Rust Cinepak (`cvid`) intra and inter video decoder
`crates/openkor-formats` SHALL provide a `#![forbid(unsafe_code)]` Cinepak (`cvid`) decoder supporting intra (`0x1000`) and inter (`0x1100`) strips, 12-bit/8-bit smooth (`0x2000`/`0x2100`/`0x2400`/`0x2500`) and detail (`0x2200`/`0x2300`/`0x2600`/`0x2700`) codebooks, V1/V4/skip vector blocks (`0x3000`/`0x3100`/`0x3200`), empty repeat chunks, and YUV-to-RGBA8 conversion with full alpha (`0xFF`).

#### Scenario: Decode retail Cinepak streams end to end without error
- **WHEN** all frames of `kotr.avi` (`640×480`) and `kotrDemo.avi` (`640×440`) are decoded sequentially from frame 0 to EOF
- **THEN** every frame decodes into a valid `width × height × 4` RGBA8 buffer with `alpha = 0xFF` and matches reference decoded pixel output without panics or out-of-bounds access

#### Scenario: Malformed Cinepak packets fail gracefully
- **WHEN** a truncated strip/chunk header or out-of-range codebook/strip coordinate is passed to the decoder
- **THEN** decoding returns a typed error and preserves memory safety without panicking

### Requirement: Pure-Rust Intel Indeo 5 (`IV50`) video decoder
`crates/openkor-formats` SHALL provide a `#![forbid(unsafe_code)]` Intel Indeo 5 (`IV50`) decoder supporting LSB bitstreams, GOP/Picture/Band/Tile headers, built-in and custom Huffman tables, RVLC `rvmap`, dequantization, Slant 8×8 / Slant 4×4 / DC-only inverse transforms, 5/3 wavelet recomposition, intra/P/droppable-P2 reference buffers, half-pel motion compensation, null/repeat (`frame_type = 4` and 0-byte) frames, and YVU9-to-RGBA8 conversion.

#### Scenario: Decode all retail Indeo 5 BNE clips cleanly across intra and inter frames
- **WHEN** all frames of all 7 retail `.bne` files (`TRirr.bne`, `TRw.bne`, `TRw1.bne`, `trbn.bne`, `trml.bne`, `trmm.bne`, `trp.bne`) are decoded sequentially
- **THEN** intra-only clips (`TRw`, `TRw1`, `trml`, `trmm`) and inter/droppable-P2 clips (`trbn`, `trp`, plus `TRirr` with its 2-byte `frame_type = 4` repeat packets) decode into `640×480` RGBA8 frames matching reference output without drift or artifacts

#### Scenario: Unsupported Indeo 5 features and corrupt bitstreams return typed errors
- **WHEN** an `IV50` stream sets encrypted/protected (`lock_word`), transparency, or invalid/truncated Huffman/tile fields
- **THEN** the decoder rejects the stream with a typed error without panicking or allocating unbounded buffers

### Requirement: Compact Alternate Keybinding Table and Non-Destructive Fallback Helper
`crates/openkor-formats` SHALL expose the canonical compact-keyboard alternate VK table (`Home`/`End` -> `[`/`]`, `Delete`/`PageDown` -> `Q`/`E`, `Num+`/`Num-` -> `=`/`-`) and a pure non-destructive fallback helper on `KeyBindings376` that populates those 6 secondary slots only when no keyboard secondary binding (`1..=255`) is present, each slot keeps its expected retail primary VK and has no existing secondary binding (`<= 0`), and the candidate compact VK is unbound elsewhere.

#### Scenario: Legacy retail bindings receive compact alternates without touching primary keys or joystick slots
- **WHEN** the fallback helper runs on a `KeyBindings376` with retail default primary keys, all-`-1` keyboard secondary slots, and a joystick shifter entry (`>= 259`) on a gear slot
- **THEN** slots `24`, `25`, `26`, `27`, `33`, and `34` receive secondary VKs `0xDB` (`[`), `0xDD` (`]`), `0x51` (`Q`), `0x45` (`E`), `0xBB` (`=`), and `0xBD` (`-`) respectively, all primary keys and the `>= 259` joystick slot remain unchanged, and wire serialization stays 376 bytes

#### Scenario: Customized keyboard secondary bindings or conflicting primary keys are preserved
- **WHEN** the fallback helper runs on a `KeyBindings376` that either already has any keyboard secondary VK in `1..=255`, or has rebound `Q` (`0x51`) to another action's primary key, or has changed slot `33`'s primary key away from `Num+` (`0x6B`)
- **THEN** profiles with existing keyboard secondary bindings are left untouched, conflicting VKs (`Q`) are never duplicated, and rebound primary slots (`33`) do not receive the compact alternate

### Requirement: 32-bit B3D vertex indices, material indices, and polygon shape counts
`crates/openkor-formats` SHALL decode `.b3d` polygon face vertex indices as 32-bit unsigned indices (rejecting negative wire values), mesh node material indices as 32-bit signed integers, and kind-6 collision polygon vertex counts without 16-bit bitmask truncation.

#### Scenario: High-poly B3D mesh with vertex indices above 65535 and material index above 65535 decodes losslessly
- **WHEN** `parse_b3d` decodes a `.b3d` archive containing a vertex group with more than `65535` vertices, polygon faces referencing vertex indices `>= 65536`, and a type-35 mesh node with `mat_idx > 65535`
- **THEN** `B3dFaceVertex.index` preserves the full `u32` vertex index, `B3dNodeData::Mesh.mat_idx` preserves the full `i32` material index, and negative face vertex indices return `Err(B3dError::InvalidCount { .. })`

#### Scenario: All 45 retail B3D archives continue parsing without regression
- **WHEN** `parse_b3d` decodes every retail `.b3d` archive in `../game`
- **THEN** every file parses with zero errors and preserves identical geometry, materials, and node trees

### Requirement: RLE-compressed TGA decoding parity in TXR/TGA parser
`crates/openkor-formats` SHALL decode flat pixel-stream RLE-compressed TGA images (`image_type == 9` 8-bit colormapped with palette bounds validation and `image_type == 10` 16/24/32-bit truecolor) consistently across both `probe_txr_meta` and `parse_txr` via unified format validation, capping RLE reads before `LOFF` tail chunks, ignoring trailing TGA 2.0 footers after `width * height` pixels, and rejecting truncated or overflowing packets.

#### Scenario: RLE-compressed 24-bit and 32-bit non-square TGA textures decode identically to uncompressed inputs
- **WHEN** `parse_txr` and `probe_txr_meta` decode top-down and bottom-up non-square RLE TGA textures (`image_type == 9` paletted and `image_type == 10` 16-bit, 24-bit `XRGB8888`, and 32-bit `ARGB8888`/`XRGB8888` with or without `PFRM`, `LOFF`, or trailing TGA 2.0 footer)
- **THEN** decoded mip-0 pixel buffers match uncompressed equivalents byte-for-byte, `probe_txr_meta` agrees with `parse_txr` on every valid and invalid header, and `LVMP`/`LVLS` mip payloads remain uncompressed

#### Scenario: Truncated or overflowing RLE TGA packet returns a typed error
- **WHEN** `parse_txr` decodes an RLE TGA whose run/raw packets end prematurely (including before a `LOFF` tail offset), reference out-of-range colormap indices, or exceed `width * height` pixels
- **THEN** it returns a typed `TxrError` without panicking or reading out of bounds

### Requirement: Retail .rmp -> .res -> .pro resource pack path helper
`crates/openkor-formats` SHALL expose a `Vfs`-backed `resolve_scene_res_path(vfs, stem)` helper that resolves resource packs in retail `OpenAndLoadModuleRes` extension order (`.rmp`, then `.res`, then `.pro`) case-insensitively, accepting only non-directory files (`!meta.is_dir`).

#### Scenario: Resource pack path helper honors .rmp > .res > .pro priority and ignores directories
- **WHEN** `resolve_scene_res_path` queries a stem where a directory shares the `.rmp` name or where `.rmp`, `.res`, and `.pro` files coexist across combinations
- **THEN** directories are skipped, `.rmp` takes priority over `.res`, `.res` takes priority over `.pro`, and `None` is returned when no matching file exists

### Requirement: Pure-Rust lossless 24-bit RGB PNG encoder
`crates/openkor-formats` SHALL provide a pure-Rust (`#![forbid(unsafe_code)]`) lossless 24-bit RGB PNG encoder for `RGBA8` buffers that validates dimensions (`1..=2^31-1`) and input length (`>= width * height * 4`) before allocating, emitting a valid RFC 2083 PNG stream (8-bit Truecolour `IHDR`, one or more zlib-compressed `IDAT` chunks `<= 2^31-1` bytes each, `IEND` with IEEE CRC-32) or a typed error.

#### Scenario: Valid RGBA8 buffer encodes into a lossless 24-bit RGB PNG
- **WHEN** `openkor_formats::png::encode_rgb_png` encodes a valid `RGBA8` buffer (including `1×1`, non-multiple-of-4 widths, multi-row images with `curr < prev` channel wraparound, varying alpha, and buffers with trailing slack bytes beyond `width * height * 4`)
- **THEN** the output starts with the 8-byte PNG signature, contains valid CRC-checked `IHDR` (8-bit RGB, non-interlaced), one or more `IDAT` chunks (valid zlib stream covering strictly `width * height` pixels), and `IEND` (CRC `0xAE426082`), and reconstructing its filtered scanlines reproduces every pixel's exact top-down RGB bytes while ignoring alpha and trailing slack

#### Scenario: Invalid dimensions or truncated input return typed errors without panicking
- **WHEN** `openkor_formats::png::encode_rgb_png` is called with zero width or height, dimensions exceeding `i32::MAX as u32`, dimension overflow, or an `rgba` slice shorter than `width * height * 4` bytes (including large valid-looking width paired with an empty slice)
- **THEN** it returns a typed `PngError` before allocating scanline or encoder buffers, without panicking or OOM

### Requirement: Panic-Free `.txr` Tail Parsing and Bounded RLE Dimensions
`openkor-formats` SHALL parse truncated `.txr` `LOFF` tails and extreme `LVMP` mip counts without panicking or integer overflow, and SHALL reject `.txr` and `.msk` images whose dimensions exceed a safe upper bound (`16384 × 16384`).

#### Scenario: 5-to-7-byte truncated LOFF tail returns typed error
- **WHEN** `parse_txr` decodes a `.txr` file whose `LOFF` tail contains 5, 6, or 7 trailing bytes
- **THEN** it returns `Err(TxrError::TruncatedChunk { .. })` instead of panicking on a 4-byte slice copy

#### Scenario: Extreme LVMP extra mip count saturates safely
- **WHEN** `probe_txr_meta` reads an `LVMP` chunk with `extra == u32::MAX`
- **THEN** mip count saturates and clamps cleanly to `MAX_MIP_LEVELS` without overflowing

### Requirement: Pure-Rust Validated PNG Decoder (`decode_png_rgba8`)
`crates/openkor-formats::png` SHALL expose a `#![forbid(unsafe_code)]`, zero-new-dependency `decode_png_rgba8(bytes: &[u8]) -> Result<PngImage, PngError>` decoding RFC 2083 PNG streams (color types 0/2/3/4/6, legal bit depths 1/2/4/8/16, filters 0–4, `PLTE`/`tRNS`, non-interlaced and Adam7 interlaced including empty passes) into tightly packed `RGBA8`, validating CRCs/critical chunks and rejecting corrupt or oversized streams before allocating.

#### Scenario: Valid PNG color types, filters, ancillary chunks, and Adam7 decode cleanly to RGBA8
- **WHEN** `decode_png_rgba8` decodes 1/2/4/8/16-bit grayscale, RGB (`encode_rgb_png` round-trip), indexed (`PLTE` + `tRNS`), grayscale+alpha, RGBA, ancillary chunks (`sRGB`/`pHYs`/`tEXt`), and Adam7 interlaced PNGs (including `1×1` / `2×1` empty-pass cases) across all five scanline filters
- **THEN** every valid image decodes deterministically to exact `(width, height, rgba)` pixels (`16 -> 8` via `((v16 * 255 + 32768) / 65535)`, `tRNS` matched before scaling) with `rgba.len() == width * height * 4`

#### Scenario: Corrupt CRC, unknown critical chunks, illegal headers, and oversized streams fail closed
- **WHEN** `decode_png_rgba8` receives a PNG with a bad signature, corrupted CRC, unknown critical chunk, illegal `(color_type, bit_depth)`, missing/out-of-range `PLTE`, invalid `tRNS`, truncated `IDAT`, missing `IEND`, dimensions `> 8192` or `> 64 MiB` decoded RGBA / `IDAT`, or a zlib decompression bomb
- **THEN** it returns a typed `Err(PngError::...)` without panicking or performing unbounded allocations

### Requirement: Pure-Rust Validated `glTF 2.0 / .glb` Binary Scene Parser
`crates/openkor-formats` SHALL provide a `#![forbid(unsafe_code)]`, zero-dependency `gltf` module parsing binary `.glb` v2 files via bytes or `Vfs` with deterministic `BTreeMap` layout, strict bounds caps (`<= 64 MiB`), embedded PNG decoding, node transforms, indexed/non-indexed meshes with dual UVs and flat-normal fallback, PBR materials, and proper right-handed glTF Y-up to OpenKOR Z-up conversion (`(x, -z, y)`).

#### Scenario: Valid binary GLB parses hierarchy, PBR materials, textures, and Z-up transforms while hostile or unsupported files fail safely
- **WHEN** `openkor_formats::gltf::parse_glb` parses valid `.glb` files containing nested `T/R/S` and `matrix` nodes (including `det < 0` mirrored nodes), `u8`/`u16`/`u32`/non-indexed primitives with `byteStride`, missing `NORMAL`, normalized `u8`/`u16` `TEXCOORD`/`COLOR_0`, `OPAQUE`/`MASK`(`alphaCutoff`)/`BLEND` PBR materials (`doubleSided`, default factors), and embedded PNG textures, and also parses truncated, oversized, out-of-bounds, `sparse`, Draco/Meshopt/Basis, and invalid-JSON `.glb` buffers
- **THEN** valid GLB vertices, normals, and quaternions convert cleanly to OpenKOR Z-up (`det = +1`, CCW winding preserved), missing normals synthesize flat face normals, embedded PNGs decode to RGBA8, PBR factors/texture indices resolve accurately, and every malformed, hostile, or unsupported input returns a typed `GltfError` without panicking or excessive allocation

### Requirement: Pure-Rust Modular Vehicle Manifest Parsing (`vehicle.ini`)
`openkor-formats` SHALL provide a `#![forbid(unsafe_code)]`, zero-`serde` parser for `vehicles/<id>/vehicle.ini` (`schema_version = 1`) over `IniDocument`, validating ASCII `[a-z0-9_-]` IDs (`<= 29` bytes), required `inherit` and `category` (`car`, `lorry`, `tractor`), `1..=6` `paint_presets`, path traversal safety, and finite numeric bounds across `[VEHICLE]`, `[PHYSICS]`, `[ECONOMY]`, `[PAINT]`, `[LIGHTS]`, `[AUDIO]`, and `[CABIN]`, returning typed errors on malformed input.

#### Scenario: Valid vehicle manifest parses cleanly and malformed inputs fail closed
- **WHEN** `VehicleModManifest::parse_ini` parses a valid `schema_version = 1` INI (`inherit = Zil`, `category = tractor`, `price = 85000`, `power_hp = 360`, `paint_presets` of 1..=6 RGB entries, `buyable = true`, `ai_traffic = false`) plus invalid inputs (`schema_version = 2`, `model = ../bad.glb`, `mass_kg = -10`, `7` paint presets, `id` > 29 bytes)
- **THEN** the valid manifest decodes deterministically with defaults, and every malformed or out-of-range input returns a typed `Err` without panicking

### Requirement: Headless CPU `.glb` Vehicle Geometry and Marker Probe
`openkor-formats::gltf` SHALL provide a pure-CPU vehicle geometry probe (`probe_glb_vehicle_geometry`) extracting sorted `Wheel0..5` world rest hubs and radii (validating 4- or 6-wheel symmetry constraints), non-wheel/non-marker hull `bbox_min`/`bbox_max`, `Hitch`, `Cam_Driver`, optional `MirrorL`/`MirrorR`, and `Lamp_Head`/`Tail`/`Brake`/`Reverse` emitter poses in OpenKOR Z-up meters without GPU dependencies.

#### Scenario: Probing a Z-up converted `.glb` returns exact wheel, mirror, hitch, eye, lamp, and hull metrics
- **WHEN** `probe_glb_vehicle_geometry` inspects a `.glb` scene containing body meshes, 4 or 6 symmetric `Wheel0..5` cylinders at known offsets and radius `0.55 m`, `Hitch`, `Cam_Driver`, `MirrorL`/`MirrorR`, and `Lamp_HeadL`/`Lamp_ReverseL` empties
- **THEN** it extracts exact wheel hub positions and `0.55 m` radius, rejects asymmetric 6-wheel or unsupported 8-wheel layouts with a typed error, excludes wheels and markers from body `bbox`, and returns deterministic sorted marker metadata
