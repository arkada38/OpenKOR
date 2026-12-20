# rust-formats-core Delta Specification — Phase 7.3

## ADDED Requirements

### Requirement: Pure-Rust Validated PNG Decoder (`decode_png_rgba8`)
`crates/openkor-formats::png` SHALL expose a `#![forbid(unsafe_code)]`, zero-new-dependency `decode_png_rgba8(bytes: &[u8]) -> Result<PngImage, PngError>` decoding RFC 2083 PNG streams (color types 0/2/3/4/6, legal bit depths 1/2/4/8/16, filters 0–4, `PLTE`/`tRNS`, non-interlaced and Adam7 interlaced including empty passes) into tightly packed `RGBA8`, validating CRCs/critical chunks and rejecting corrupt or oversized streams before allocating.

#### Scenario: Valid PNG color types, filters, ancillary chunks, and Adam7 decode cleanly to RGBA8
- **WHEN** `decode_png_rgba8` decodes 1/2/4/8/16-bit grayscale, RGB (`encode_rgb_png` round-trip), indexed (`PLTE` + `tRNS`), grayscale+alpha, RGBA, ancillary chunks (`sRGB`/`pHYs`/`tEXt`), and Adam7 interlaced PNGs (including `1×1` / `2×1` empty-pass cases) across all five scanline filters
- **THEN** every valid image decodes deterministically to exact `(width, height, rgba)` pixels (`16 -> 8` via `((v16 * 255 + 32768) / 65535)`, `tRNS` matched before scaling) with `rgba.len() == width * height * 4`

#### Scenario: Corrupt CRC, unknown critical chunks, illegal headers, and oversized streams fail closed
- **WHEN** `decode_png_rgba8` receives a PNG with a bad signature, corrupted CRC, unknown critical chunk, illegal `(color_type, bit_depth)`, missing/out-of-range `PLTE`, invalid `tRNS`, truncated `IDAT`, missing `IEND`, dimensions `> 8192` or `> 64 MiB` decoded RGBA / `IDAT`, or a zlib decompression bomb
- **THEN** it returns a typed `Err(PngError::...)` without panicking or performing unbounded allocations
