//! Pure-Rust lossless PNG encoder & validated RFC 2083 RGBA8 decoder
//! backed by workspace `flate2` (`miniz_oxide`, zero C/zlib dependency).

use std::fmt;
use std::io::{Read, Write};

use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::{Compression, Crc};

/// 8-byte PNG file signature (RFC 2083 §3.1).
pub const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Maximum legal PNG dimension and chunk length (`2^31 - 1`, RFC 2083 §3.2 / §4.1.1).
const MAX_PNG_U31: u32 = i32::MAX as u32;

/// Maximum accepted dimension when decoding untrusted PNG files (`8192 × 8192`).
const MAX_DECODE_DIM: u32 = 8192;
/// Maximum decoded `RGBA8` payload size (`64 MiB`) allocated by [`decode_png_rgba8`].
const MAX_DECODE_RGBA_BYTES: usize = 64 * 1024 * 1024;
/// Maximum concatenated compressed `IDAT` size (`64 MiB`) buffered by [`decode_png_rgba8`].
const MAX_DECODE_IDAT_BYTES: usize = 64 * 1024 * 1024;

/// Adam7 interlace pass geometry `(x_start, y_start, x_step, y_step)` (RFC 2083 §2.6).
const ADAM7_PASSES: [(usize, usize, usize, usize); 7] = [
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
];

/// Decoded top-down tightly packed `RGBA8` image returned by [`decode_png_rgba8`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PngImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Typed errors returned by [`encode_rgb_png`] and [`decode_png_rgba8`].
#[derive(Debug)]
pub enum PngError {
    InvalidDimensions { width: u32, height: u32 },
    BufferTooShort { expected: usize, actual: usize },
    InvalidSignature,
    Truncated(&'static str),
    CrcMismatch { chunk: [u8; 4] },
    InvalidChunk(String),
    UnsupportedFormat(String),
    DimensionsTooLarge { width: u32, height: u32 },
    DecompressFailed(String),
    Io(std::io::Error),
}

impl fmt::Display for PngError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid PNG dimensions: {width}x{height}")
            }
            Self::BufferTooShort { expected, actual } => {
                write!(
                    f,
                    "RGBA buffer too short for PNG: expected at least {expected} bytes, got {actual}"
                )
            }
            Self::InvalidSignature => f.write_str("invalid PNG signature"),
            Self::Truncated(ctx) => write!(f, "truncated PNG stream: {ctx}"),
            Self::CrcMismatch { chunk } => {
                write!(
                    f,
                    "PNG CRC-32 mismatch in chunk {:?}",
                    String::from_utf8_lossy(chunk)
                )
            }
            Self::InvalidChunk(msg) => write!(f, "invalid PNG chunk: {msg}"),
            Self::UnsupportedFormat(msg) => write!(f, "unsupported PNG format: {msg}"),
            Self::DimensionsTooLarge { width, height } => {
                write!(f, "PNG dimensions exceed decode limit: {width}x{height}")
            }
            Self::DecompressFailed(msg) => write!(f, "PNG IDAT decompression failed: {msg}"),
            Self::Io(err) => write!(f, "PNG compression I/O error: {err}"),
        }
    }
}

impl std::error::Error for PngError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::InvalidDimensions { .. }
            | Self::BufferTooShort { .. }
            | Self::InvalidSignature
            | Self::Truncated(_)
            | Self::CrcMismatch { .. }
            | Self::InvalidChunk(_)
            | Self::UnsupportedFormat(_)
            | Self::DimensionsTooLarge { .. }
            | Self::DecompressFailed(_) => None,
        }
    }
}

impl From<std::io::Error> for PngError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

fn validate_rgba_dims(
    width: u32,
    height: u32,
    rgba_len: usize,
) -> Result<(usize, usize, usize), PngError> {
    if width == 0 || height == 0 || width > MAX_PNG_U31 || height > MAX_PNG_U31 {
        return Err(PngError::InvalidDimensions { width, height });
    }
    let (Ok(w), Ok(h)) = (usize::try_from(width), usize::try_from(height)) else {
        return Err(PngError::InvalidDimensions { width, height });
    };
    let Some(row_rgba) = w.checked_mul(4) else {
        return Err(PngError::InvalidDimensions { width, height });
    };
    let Some(expected) = row_rgba.checked_mul(h) else {
        return Err(PngError::InvalidDimensions { width, height });
    };
    if rgba_len < expected {
        return Err(PngError::BufferTooShort {
            expected,
            actual: rgba_len,
        });
    }
    Ok((w, row_rgba, expected))
}

fn finish_png_chunks(width: u32, height: u32, color_type: u8, compressed: &[u8]) -> Vec<u8> {
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = color_type;

    // Signature (8) + IHDR (25) + IDAT framing (12) + IEND (12) = 57 bytes overhead.
    let mut out = Vec::with_capacity(57 + compressed.len());
    out.extend_from_slice(&PNG_SIGNATURE);
    write_chunk(&mut out, *b"IHDR", &ihdr);
    for idat in compressed.chunks(MAX_PNG_U31 as usize) {
        write_chunk(&mut out, *b"IDAT", idat);
    }
    write_chunk(&mut out, *b"IEND", &[]);
    out
}

/// Encodes an `RGBA8` top-down pixel buffer into a lossless 24-bit Truecolour RGB PNG.
///
/// Alpha bytes and any trailing bytes past `width * height * 4` are ignored.
pub fn encode_rgb_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, PngError> {
    let (w, row_rgba, expected) = validate_rgba_dims(width, height, rgba.len())?;

    let pixels = &rgba[..expected];
    // `3 * w + 1 <= 4 * w` for every `w >= 1`, so this cannot overflow after `row_rgba` succeeds.
    let mut scanline = vec![0u8; w * 3 + 1];
    scanline[0] = 1; // PNG Sub filter (bpp = 3)

    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    for row in pixels.chunks_exact(row_rgba) {
        let (mut pr, mut pg, mut pb) = (0u8, 0u8, 0u8);
        for (dst, px) in scanline[1..]
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(row.as_chunks::<4>().0)
        {
            let [r, g, b, _] = *px;
            dst[0] = r.wrapping_sub(pr);
            dst[1] = g.wrapping_sub(pg);
            dst[2] = b.wrapping_sub(pb);
            (pr, pg, pb) = (r, g, b);
        }
        encoder.write_all(&scanline)?;
    }
    let compressed = encoder.finish()?;
    Ok(finish_png_chunks(width, height, 2, &compressed))
}

/// Encodes an `RGBA8` top-down pixel buffer into a lossless 32-bit Truecolour RGBA PNG.
pub fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, PngError> {
    let (_, row_rgba, expected) = validate_rgba_dims(width, height, rgba.len())?;

    let pixels = &rgba[..expected];
    let mut scanline = vec![0u8; row_rgba + 1];
    scanline[0] = 0; // PNG None filter (bpp = 4)

    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    for row in pixels.chunks_exact(row_rgba) {
        scanline[1..].copy_from_slice(row);
        encoder.write_all(&scanline)?;
    }
    let compressed = encoder.finish()?;
    Ok(finish_png_chunks(width, height, 6, &compressed))
}

fn write_chunk(out: &mut Vec<u8>, kind: [u8; 4], data: &[u8]) {
    let len = u32::try_from(data.len()).expect("PNG chunk length bounded to 2^31 - 1");
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&kind);
    out.extend_from_slice(data);
    let mut crc = Crc::new();
    crc.update(&kind);
    crc.update(data);
    out.extend_from_slice(&crc.sum().to_be_bytes());
}

#[derive(Debug, Clone, Copy)]
struct Ihdr {
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    interlace: u8,
}

impl Ihdr {
    const fn channels(self) -> usize {
        match self.color_type {
            0 | 3 => 1,
            2 => 3,
            4 => 2,
            6 => 4,
            _ => 0,
        }
    }

    const fn filter_bpp(self) -> usize {
        let bits = self.channels() * (self.bit_depth as usize);
        let bytes = bits.div_ceil(8);
        if bytes == 0 { 1 } else { bytes }
    }

    fn scanline_payload_bytes(self, pass_w: usize) -> Option<usize> {
        let bits_per_pixel = self.channels().checked_mul(usize::from(self.bit_depth))?;
        let total_bits = pass_w.checked_mul(bits_per_pixel)?;
        Some(total_bits.div_ceil(8))
    }
}

#[derive(Debug, Clone)]
enum TrnsData {
    Gray(u16),
    Rgb([u16; 3]),
    Palette(Vec<u8>),
}

/// Decodes a validated RFC 2083 PNG byte stream into a top-down tightly packed `RGBA8` [`PngImage`].
///
/// Supports color types `0` (grayscale), `2` (RGB), `3` (indexed `PLTE`), `4` (grayscale+alpha),
/// and `6` (RGBA), legal bit depths `1/2/4/8/16`, optional `tRNS` transparency, all 5 scanline
/// filters, and non-interlaced (`0`) or Adam7 interlaced (`1`) streams. Rejects corrupted CRCs,
/// unknown critical chunks, illegal headers, oversized dimensions (`> 8192` or `> 64 MiB` RGBA),
/// and decompression bombs before performing large allocations.
pub fn decode_png_rgba8(bytes: &[u8]) -> Result<PngImage, PngError> {
    if bytes.len() < PNG_SIGNATURE.len() || bytes[..8] != PNG_SIGNATURE {
        return Err(PngError::InvalidSignature);
    }

    let mut pos = 8usize;
    let mut ihdr: Option<Ihdr> = None;
    let mut plte: Option<Vec<[u8; 3]>> = None;
    let mut trns: Option<TrnsData> = None;
    let mut idat: Vec<u8> = Vec::new();
    let mut saw_idat = false;
    let mut saw_post_idat = false;
    let mut saw_iend = false;

    while pos < bytes.len() {
        if saw_iend {
            return Err(PngError::InvalidChunk("trailing bytes after IEND".into()));
        }
        if bytes.len() - pos < 12 {
            return Err(PngError::Truncated("chunk header"));
        }
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
        if len > MAX_PNG_U31 {
            return Err(PngError::InvalidChunk(format!(
                "chunk length {len} exceeds 2^31 - 1"
            )));
        }
        let kind: [u8; 4] = [
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ];
        let data_start = pos + 8;
        let data_len = usize::try_from(len)
            .map_err(|_| PngError::InvalidChunk("chunk length overflow".into()))?;
        let data_end = data_start
            .checked_add(data_len)
            .ok_or(PngError::Truncated("chunk length overflow"))?;
        let crc_end = data_end
            .checked_add(4)
            .ok_or(PngError::Truncated("chunk CRC overflow"))?;
        if crc_end > bytes.len() {
            return Err(PngError::Truncated("chunk payload or CRC"));
        }
        let data = &bytes[data_start..data_end];
        let stored_crc = u32::from_be_bytes([
            bytes[data_end],
            bytes[data_end + 1],
            bytes[data_end + 2],
            bytes[data_end + 3],
        ]);
        let mut crc = Crc::new();
        crc.update(&kind);
        crc.update(data);
        if crc.sum() != stored_crc {
            return Err(PngError::CrcMismatch { chunk: kind });
        }

        if ihdr.is_none() && &kind != b"IHDR" {
            return Err(PngError::InvalidChunk("first chunk must be IHDR".into()));
        }

        match &kind {
            b"IHDR" => {
                if ihdr.is_some() {
                    return Err(PngError::InvalidChunk("duplicate IHDR chunk".into()));
                }
                if data.len() != 13 {
                    return Err(PngError::InvalidChunk(format!(
                        "IHDR length must be 13, got {}",
                        data.len()
                    )));
                }
                let width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
                let height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
                let bit_depth = data[8];
                let color_type = data[9];
                let compression = data[10];
                let filter = data[11];
                let interlace = data[12];
                if width == 0 || height == 0 || width > MAX_PNG_U31 || height > MAX_PNG_U31 {
                    return Err(PngError::InvalidDimensions { width, height });
                }
                if width > MAX_DECODE_DIM || height > MAX_DECODE_DIM {
                    return Err(PngError::DimensionsTooLarge { width, height });
                }
                let rgba_len = usize::try_from(width)
                    .ok()
                    .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
                    .and_then(|px| px.checked_mul(4));
                if rgba_len.is_none_or(|n| n > MAX_DECODE_RGBA_BYTES) {
                    return Err(PngError::DimensionsTooLarge { width, height });
                }
                if !is_valid_color_bit_depth(color_type, bit_depth) {
                    return Err(PngError::UnsupportedFormat(format!(
                        "illegal (color_type={color_type}, bit_depth={bit_depth})"
                    )));
                }
                if compression != 0 || filter != 0 || interlace > 1 {
                    return Err(PngError::UnsupportedFormat(format!(
                        "unsupported IHDR methods (compression={compression}, filter={filter}, interlace={interlace})"
                    )));
                }
                ihdr = Some(Ihdr {
                    width,
                    height,
                    bit_depth,
                    color_type,
                    interlace,
                });
            }
            b"PLTE" => {
                let hdr = ihdr.expect("IHDR checked");
                if plte.is_some() {
                    return Err(PngError::InvalidChunk("duplicate PLTE chunk".into()));
                }
                if saw_idat || trns.is_some() {
                    return Err(PngError::InvalidChunk(
                        "PLTE must appear before IDAT and tRNS".into(),
                    ));
                }
                if hdr.color_type == 0 || hdr.color_type == 4 {
                    return Err(PngError::InvalidChunk(
                        "PLTE forbidden for grayscale PNG".into(),
                    ));
                }
                if data.is_empty() || !data.len().is_multiple_of(3) {
                    return Err(PngError::InvalidChunk(format!(
                        "invalid PLTE length {}",
                        data.len()
                    )));
                }
                let entries = data.len() / 3;
                if entries > 256 {
                    return Err(PngError::InvalidChunk(format!(
                        "PLTE entry count {entries} exceeds 256"
                    )));
                }
                if hdr.color_type == 3 && entries > (1usize << hdr.bit_depth) {
                    return Err(PngError::InvalidChunk(format!(
                        "PLTE entry count {entries} exceeds 2^{}",
                        hdr.bit_depth
                    )));
                }
                let mut pal = Vec::with_capacity(entries);
                for rgb in data.as_chunks::<3>().0 {
                    pal.push(*rgb);
                }
                plte = Some(pal);
            }
            b"tRNS" => {
                let hdr = ihdr.expect("IHDR checked");
                if trns.is_some() {
                    return Err(PngError::InvalidChunk("duplicate tRNS chunk".into()));
                }
                if saw_idat {
                    return Err(PngError::InvalidChunk(
                        "tRNS must appear before IDAT".into(),
                    ));
                }
                match hdr.color_type {
                    0 => {
                        if data.len() != 2 {
                            return Err(PngError::InvalidChunk(format!(
                                "grayscale tRNS length must be 2, got {}",
                                data.len()
                            )));
                        }
                        trns = Some(TrnsData::Gray(u16::from_be_bytes([data[0], data[1]])));
                    }
                    2 => {
                        if data.len() != 6 {
                            return Err(PngError::InvalidChunk(format!(
                                "RGB tRNS length must be 6, got {}",
                                data.len()
                            )));
                        }
                        trns = Some(TrnsData::Rgb([
                            u16::from_be_bytes([data[0], data[1]]),
                            u16::from_be_bytes([data[2], data[3]]),
                            u16::from_be_bytes([data[4], data[5]]),
                        ]));
                    }
                    3 => {
                        let Some(ref pal) = plte else {
                            return Err(PngError::InvalidChunk(
                                "indexed tRNS must follow PLTE".into(),
                            ));
                        };
                        if data.len() > pal.len() {
                            return Err(PngError::InvalidChunk(format!(
                                "indexed tRNS length {} exceeds PLTE entries {}",
                                data.len(),
                                pal.len()
                            )));
                        }
                        trns = Some(TrnsData::Palette(data.to_vec()));
                    }
                    4 | 6 => {
                        return Err(PngError::InvalidChunk(
                            "tRNS forbidden for alpha PNG color types".into(),
                        ));
                    }
                    _ => unreachable!(),
                }
            }
            b"IDAT" => {
                let hdr = ihdr.expect("IHDR checked");
                if hdr.color_type == 3 && plte.is_none() {
                    return Err(PngError::InvalidChunk(
                        "indexed PNG missing PLTE before IDAT".into(),
                    ));
                }
                if saw_post_idat {
                    return Err(PngError::InvalidChunk("non-contiguous IDAT chunks".into()));
                }
                let new_len = idat
                    .len()
                    .checked_add(data.len())
                    .ok_or_else(|| PngError::InvalidChunk("IDAT size overflow".into()))?;
                if new_len > MAX_DECODE_IDAT_BYTES {
                    return Err(PngError::DimensionsTooLarge {
                        width: hdr.width,
                        height: hdr.height,
                    });
                }
                idat.extend_from_slice(data);
                saw_idat = true;
            }
            b"IEND" => {
                if !data.is_empty() {
                    return Err(PngError::InvalidChunk("IEND must be empty".into()));
                }
                saw_iend = true;
            }
            other => {
                if saw_idat {
                    saw_post_idat = true;
                }
                // RFC 2083 §3.3: bit 5 of byte 0 is 0 for critical chunks, 1 for ancillary.
                if (other[0] & 0x20) == 0 {
                    return Err(PngError::UnsupportedFormat(format!(
                        "unknown critical chunk {:?}",
                        String::from_utf8_lossy(other)
                    )));
                }
            }
        }
        pos = crc_end;
    }

    let hdr = ihdr.ok_or(PngError::Truncated("missing IHDR"))?;
    if !saw_iend {
        return Err(PngError::Truncated("missing IEND"));
    }
    if !saw_idat || idat.is_empty() {
        return Err(PngError::InvalidChunk("missing IDAT image data".into()));
    }
    if hdr.color_type == 3 && plte.is_none() {
        return Err(PngError::InvalidChunk("indexed PNG missing PLTE".into()));
    }

    let width = hdr.width as usize;
    let height = hdr.height as usize;
    let expected_raw =
        compute_expected_raw_bytes(hdr, width, height).ok_or(PngError::DimensionsTooLarge {
            width: hdr.width,
            height: hdr.height,
        })?;

    // Guard against zlib decompression bombs by capping both upfront reservation and max read size.
    let init_cap = expected_raw
        .min(idat.len().saturating_mul(8))
        .min(4 * 1024 * 1024);
    let mut raw = Vec::with_capacity(init_cap);
    let mut limited =
        ZlibDecoder::new(idat.as_slice()).take((expected_raw as u64).saturating_add(1));
    limited
        .read_to_end(&mut raw)
        .map_err(|e| PngError::DecompressFailed(e.to_string()))?;
    if raw.len() != expected_raw {
        return Err(PngError::DecompressFailed(format!(
            "decompressed length {} != expected {expected_raw}",
            raw.len()
        )));
    }

    let mut rgba = vec![0u8; width * height * 4];
    if hdr.interlace == 0 {
        decode_pass(
            hdr,
            &raw,
            width,
            height,
            0,
            0,
            1,
            1,
            width,
            plte.as_deref(),
            trns.as_ref(),
            &mut rgba,
        )?;
    } else {
        let mut cursor = 0usize;
        for (x0, y0, dx, dy) in ADAM7_PASSES {
            if x0 >= width || y0 >= height {
                continue;
            }
            let pass_w = (width - x0).div_ceil(dx);
            let pass_h = (height - y0).div_ceil(dy);
            if pass_w == 0 || pass_h == 0 {
                continue;
            }
            let row_payload =
                hdr.scanline_payload_bytes(pass_w)
                    .ok_or(PngError::DimensionsTooLarge {
                        width: hdr.width,
                        height: hdr.height,
                    })?;
            let pass_bytes = (row_payload + 1) * pass_h;
            let slice = &raw[cursor..cursor + pass_bytes];
            cursor += pass_bytes;
            decode_pass(
                hdr,
                slice,
                pass_w,
                pass_h,
                x0,
                y0,
                dx,
                dy,
                width,
                plte.as_deref(),
                trns.as_ref(),
                &mut rgba,
            )?;
        }
    }

    Ok(PngImage {
        width: hdr.width,
        height: hdr.height,
        rgba,
    })
}

const fn is_valid_color_bit_depth(color_type: u8, bit_depth: u8) -> bool {
    match color_type {
        0 => matches!(bit_depth, 1 | 2 | 4 | 8 | 16),
        2 | 4 | 6 => matches!(bit_depth, 8 | 16),
        3 => matches!(bit_depth, 1 | 2 | 4 | 8),
        _ => false,
    }
}

fn compute_expected_raw_bytes(hdr: Ihdr, width: usize, height: usize) -> Option<usize> {
    if hdr.interlace == 0 {
        let row_payload = hdr.scanline_payload_bytes(width)?;
        let stride = row_payload.checked_add(1)?;
        return stride.checked_mul(height);
    }
    let mut total = 0usize;
    for (x0, y0, dx, dy) in ADAM7_PASSES {
        if x0 >= width || y0 >= height {
            continue;
        }
        let pass_w = (width - x0).div_ceil(dx);
        let pass_h = (height - y0).div_ceil(dy);
        if pass_w == 0 || pass_h == 0 {
            continue;
        }
        let row_payload = hdr.scanline_payload_bytes(pass_w)?;
        let stride = row_payload.checked_add(1)?;
        let pass_bytes = stride.checked_mul(pass_h)?;
        total = total.checked_add(pass_bytes)?;
    }
    Some(total)
}

#[inline]
const fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a = a as i32;
    let b = b as i32;
    let c = c as i32;
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

#[inline]
const fn scale_u16_to_u8(v: u16) -> u8 {
    ((v as u32 * 255 + 32_768) / 65_535) as u8
}

#[inline]
const fn scale_subbyte_gray(sample: u8, bit_depth: u8) -> u8 {
    match bit_depth {
        1 => sample * 255,
        2 => sample * 85,
        4 => sample * 17,
        _ => sample,
    }
}

#[inline]
fn extract_subbyte_sample(row: &[u8], pixel_idx: usize, bit_depth: u8) -> u8 {
    let bd = usize::from(bit_depth);
    let bit_offset = pixel_idx * bd;
    let byte = row[bit_offset / 8];
    let shift = 8 - bd - (bit_offset % 8);
    let mask = ((1u16 << bd) - 1) as u8;
    (byte >> shift) & mask
}

#[allow(clippy::too_many_arguments)]
fn decode_pass(
    hdr: Ihdr,
    raw: &[u8],
    pass_w: usize,
    pass_h: usize,
    x0: usize,
    y0: usize,
    dx: usize,
    dy: usize,
    full_w: usize,
    plte: Option<&[[u8; 3]]>,
    trns: Option<&TrnsData>,
    rgba_out: &mut [u8],
) -> Result<(), PngError> {
    let row_payload = hdr
        .scanline_payload_bytes(pass_w)
        .ok_or_else(|| PngError::InvalidChunk("scanline length overflow".into()))?;
    let stride = row_payload + 1;
    let bpp = hdr.filter_bpp();

    let mut prev_row = vec![0u8; row_payload];
    let mut cur_row = vec![0u8; row_payload];

    for py in 0..pass_h {
        let src = &raw[py * stride..(py + 1) * stride];
        let filter_type = src[0];
        let payload = &src[1..];
        match filter_type {
            0 => cur_row.copy_from_slice(payload),
            1 => {
                for i in 0..row_payload {
                    let left = if i >= bpp { cur_row[i - bpp] } else { 0 };
                    cur_row[i] = payload[i].wrapping_add(left);
                }
            }
            2 => {
                for i in 0..row_payload {
                    cur_row[i] = payload[i].wrapping_add(prev_row[i]);
                }
            }
            3 => {
                for i in 0..row_payload {
                    let left = if i >= bpp {
                        u16::from(cur_row[i - bpp])
                    } else {
                        0
                    };
                    let up = u16::from(prev_row[i]);
                    let avg = ((left + up) / 2) as u8;
                    cur_row[i] = payload[i].wrapping_add(avg);
                }
            }
            4 => {
                for i in 0..row_payload {
                    let a = if i >= bpp { cur_row[i - bpp] } else { 0 };
                    let b = prev_row[i];
                    let c = if i >= bpp { prev_row[i - bpp] } else { 0 };
                    cur_row[i] = payload[i].wrapping_add(paeth_predictor(a, b, c));
                }
            }
            other => {
                return Err(PngError::InvalidChunk(format!(
                    "unknown PNG scanline filter type {other}"
                )));
            }
        }

        let dst_y = y0 + py * dy;
        for px in 0..pass_w {
            let dst_x = x0 + px * dx;
            let dst_off = (dst_y * full_w + dst_x) * 4;
            let [r, g, b, a] = match (hdr.color_type, hdr.bit_depth) {
                (0, 1 | 2 | 4) => {
                    let sample = extract_subbyte_sample(&cur_row, px, hdr.bit_depth);
                    let alpha = match trns {
                        Some(TrnsData::Gray(k)) if u16::from(sample) == *k => 0,
                        _ => 255,
                    };
                    let v = scale_subbyte_gray(sample, hdr.bit_depth);
                    [v, v, v, alpha]
                }
                (0, 8) => {
                    let v = cur_row[px];
                    let alpha = match trns {
                        Some(TrnsData::Gray(k)) if u16::from(v) == *k => 0,
                        _ => 255,
                    };
                    [v, v, v, alpha]
                }
                (0, 16) => {
                    let raw16 = u16::from_be_bytes([cur_row[px * 2], cur_row[px * 2 + 1]]);
                    let alpha = match trns {
                        Some(TrnsData::Gray(k)) if raw16 == *k => 0,
                        _ => 255,
                    };
                    let v = scale_u16_to_u8(raw16);
                    [v, v, v, alpha]
                }
                (2, 8) => {
                    let r = cur_row[px * 3];
                    let g = cur_row[px * 3 + 1];
                    let b = cur_row[px * 3 + 2];
                    let alpha = match trns {
                        Some(TrnsData::Rgb(k))
                            if [u16::from(r), u16::from(g), u16::from(b)] == *k =>
                        {
                            0
                        }
                        _ => 255,
                    };
                    [r, g, b, alpha]
                }
                (2, 16) => {
                    let o = px * 6;
                    let r16 = u16::from_be_bytes([cur_row[o], cur_row[o + 1]]);
                    let g16 = u16::from_be_bytes([cur_row[o + 2], cur_row[o + 3]]);
                    let b16 = u16::from_be_bytes([cur_row[o + 4], cur_row[o + 5]]);
                    let alpha = match trns {
                        Some(TrnsData::Rgb(k)) if [r16, g16, b16] == *k => 0,
                        _ => 255,
                    };
                    [
                        scale_u16_to_u8(r16),
                        scale_u16_to_u8(g16),
                        scale_u16_to_u8(b16),
                        alpha,
                    ]
                }
                (3, 1 | 2 | 4 | 8) => {
                    let idx = if hdr.bit_depth == 8 {
                        usize::from(cur_row[px])
                    } else {
                        usize::from(extract_subbyte_sample(&cur_row, px, hdr.bit_depth))
                    };
                    let pal = plte.ok_or_else(|| PngError::InvalidChunk("missing PLTE".into()))?;
                    let &[r, g, b] = pal.get(idx).ok_or_else(|| {
                        PngError::InvalidChunk(format!(
                            "palette index {idx} out of bounds ({})",
                            pal.len()
                        ))
                    })?;
                    let alpha = match trns {
                        Some(TrnsData::Palette(alphas)) => alphas.get(idx).copied().unwrap_or(255),
                        _ => 255,
                    };
                    [r, g, b, alpha]
                }
                (4, 8) => {
                    let v = cur_row[px * 2];
                    let a = cur_row[px * 2 + 1];
                    [v, v, v, a]
                }
                (4, 16) => {
                    let o = px * 4;
                    let v = scale_u16_to_u8(u16::from_be_bytes([cur_row[o], cur_row[o + 1]]));
                    let a = scale_u16_to_u8(u16::from_be_bytes([cur_row[o + 2], cur_row[o + 3]]));
                    [v, v, v, a]
                }
                (6, 8) => {
                    let o = px * 4;
                    [cur_row[o], cur_row[o + 1], cur_row[o + 2], cur_row[o + 3]]
                }
                (6, 16) => {
                    let o = px * 8;
                    [
                        scale_u16_to_u8(u16::from_be_bytes([cur_row[o], cur_row[o + 1]])),
                        scale_u16_to_u8(u16::from_be_bytes([cur_row[o + 2], cur_row[o + 3]])),
                        scale_u16_to_u8(u16::from_be_bytes([cur_row[o + 4], cur_row[o + 5]])),
                        scale_u16_to_u8(u16::from_be_bytes([cur_row[o + 6], cur_row[o + 7]])),
                    ]
                }
                _ => unreachable!("validated color_type/bit_depth"),
            };
            rgba_out[dst_off] = r;
            rgba_out[dst_off + 1] = g;
            rgba_out[dst_off + 2] = b;
            rgba_out[dst_off + 3] = a;
        }
        prev_row.copy_from_slice(&cur_row);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent bitwise IEEE 802.3 CRC-32 (reflected polynomial `0xEDB8_8320`)
    /// so tests verify chunk CRCs without relying solely on `flate2::Crc`.
    fn ieee_crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    fn build_custom_png(
        width: u32,
        height: u32,
        bit_depth: u8,
        color_type: u8,
        interlace: u8,
        extra_chunks_before_idat: &[([u8; 4], &[u8])],
        raw_scanlines: &[u8],
    ) -> Vec<u8> {
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
        encoder.write_all(raw_scanlines).unwrap();
        let compressed = encoder.finish().unwrap();

        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&width.to_be_bytes());
        ihdr[4..8].copy_from_slice(&height.to_be_bytes());
        ihdr[8] = bit_depth;
        ihdr[9] = color_type;
        ihdr[12] = interlace;

        let mut out = Vec::new();
        out.extend_from_slice(&PNG_SIGNATURE);
        write_chunk(&mut out, *b"IHDR", &ihdr);
        for (kind, data) in extra_chunks_before_idat {
            write_chunk(&mut out, *kind, data);
        }
        write_chunk(&mut out, *b"IDAT", &compressed);
        write_chunk(&mut out, *b"IEND", &[]);
        out
    }

    fn decode_rgb_png_for_test(png: &[u8]) -> (u32, u32, Vec<u8>) {
        assert!(png.len() >= 8);
        assert_eq!(&png[..8], &PNG_SIGNATURE);

        let mut pos = 8;
        let mut width = 0u32;
        let mut height = 0u32;
        let mut idat_bytes = Vec::new();
        let mut saw_ihdr = false;
        let mut saw_iend = false;

        while pos < png.len() {
            assert!(pos + 12 <= png.len(), "truncated PNG chunk");
            let len = u32::from_be_bytes(png[pos..pos + 4].try_into().unwrap());
            assert!(len <= MAX_PNG_U31, "chunk length exceeds PNG 31-bit limit");
            let kind: [u8; 4] = png[pos + 4..pos + 8].try_into().unwrap();
            let data_start = pos + 8;
            let data_end = data_start + (len as usize);
            assert!(data_end + 4 <= png.len(), "truncated PNG chunk payload");
            let data = &png[data_start..data_end];
            let stored_crc = u32::from_be_bytes(png[data_end..data_end + 4].try_into().unwrap());
            let expected_crc = ieee_crc32(&png[pos + 4..data_end]);
            assert_eq!(stored_crc, expected_crc, "CRC mismatch on chunk {kind:?}");

            match &kind {
                b"IHDR" => {
                    assert!(!saw_ihdr && pos == 8);
                    assert_eq!(data.len(), 13);
                    width = u32::from_be_bytes(data[0..4].try_into().unwrap());
                    height = u32::from_be_bytes(data[4..8].try_into().unwrap());
                    assert_eq!(&data[8..13], &[8, 2, 0, 0, 0]);
                    saw_ihdr = true;
                }
                b"IDAT" => {
                    assert!(saw_ihdr && !saw_iend);
                    idat_bytes.extend_from_slice(data);
                }
                b"IEND" => {
                    assert!(data.is_empty());
                    assert_eq!(stored_crc, 0xAE42_6082);
                    saw_iend = true;
                }
                other => panic!("unexpected chunk {other:?}"),
            }
            pos = data_end + 4;
        }
        assert!(saw_ihdr && saw_iend && !idat_bytes.is_empty());

        let mut raw = Vec::new();
        ZlibDecoder::new(idat_bytes.as_slice())
            .read_to_end(&mut raw)
            .expect("valid zlib IDAT stream");
        let w = width as usize;
        let h = height as usize;
        let stride = w * 3 + 1;
        assert_eq!(raw.len(), stride * h);

        let mut rgb = Vec::with_capacity(w * h * 3);
        for row in raw.chunks_exact(stride) {
            assert_eq!(row[0], 1, "expected Sub filter byte");
            let mut prev = [0u8; 3];
            for px in row[1..].as_chunks::<3>().0 {
                let r = px[0].wrapping_add(prev[0]);
                let g = px[1].wrapping_add(prev[1]);
                let b = px[2].wrapping_add(prev[2]);
                rgb.extend_from_slice(&[r, g, b]);
                prev = [r, g, b];
            }
        }
        (width, height, rgb)
    }

    #[test]
    fn png_round_trip_1x1_odd_wraparound_alpha_and_slack() {
        // 1x1 edge case
        let one = [42u8, 128, 250, 7];
        let png_1x1 = encode_rgb_png(1, 1, &one).unwrap();
        let (w, h, rgb) = decode_rgb_png_for_test(&png_1x1);
        assert_eq!((w, h), (1, 1));
        assert_eq!(rgb, vec![42, 128, 250]);

        let decoded_1x1 = decode_png_rgba8(&png_1x1).unwrap();
        assert_eq!(decoded_1x1.width, 1);
        assert_eq!(decoded_1x1.height, 1);
        assert_eq!(decoded_1x1.rgba, vec![42, 128, 250, 255]);

        // 3x2 odd width with curr < prev wraparound across channels, varying alpha, and trailing slack.
        let mut rgba = vec![
            // Row 0: (250, 10, 200) -> (5, 255, 10) -> (200, 0, 255)
            250, 10, 200, 0, 5, 255, 10, 127, 200, 0, 255, 255,
            // Row 1 (verifies Sub filter resets per row): (10, 20, 30) -> (10, 20, 30) -> (0, 255, 1)
            10, 20, 30, 64, 10, 20, 30, 192, 0, 255, 1, 13,
        ];
        let expected_rgb = vec![
            250, 10, 200, 5, 255, 10, 200, 0, 255, 10, 20, 30, 10, 20, 30, 0, 255, 1,
        ];
        // Append trailing slack bytes that must be ignored rather than corrupting IDAT.
        rgba.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF]);

        let encoded = encode_rgb_png(3, 2, &rgba).unwrap();
        let (w, h, decoded_rgb) = decode_rgb_png_for_test(&encoded);
        assert_eq!((w, h), (3, 2));
        assert_eq!(decoded_rgb, expected_rgb);

        let decoded = decode_png_rgba8(&encoded).unwrap();
        assert_eq!((decoded.width, decoded.height), (3, 2));
        let mut expected_rgba = Vec::new();
        for px in expected_rgb.as_chunks::<3>().0 {
            expected_rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
        assert_eq!(decoded.rgba, expected_rgba);
    }

    #[test]
    fn png_rejects_invalid_dimensions_and_short_buffers_before_allocating() {
        assert!(matches!(
            encode_rgb_png(0, 10, &[0; 40]),
            Err(PngError::InvalidDimensions {
                width: 0,
                height: 10
            })
        ));
        assert!(matches!(
            encode_rgb_png(10, 0, &[0; 40]),
            Err(PngError::InvalidDimensions {
                width: 10,
                height: 0
            })
        ));
        assert!(matches!(
            encode_rgb_png(MAX_PNG_U31 + 1, 1, &[]),
            Err(PngError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            encode_rgb_png(1, MAX_PNG_U31 + 1, &[]),
            Err(PngError::InvalidDimensions { .. })
        ));
        // Huge valid-looking width paired with empty buffer must fail before scanline allocation.
        assert!(matches!(
            encode_rgb_png(1_000_000_000, 1, &[]),
            Err(PngError::BufferTooShort {
                expected: 4_000_000_000,
                actual: 0
            })
        ));
        // Maximum 31-bit dimensions must fail cleanly without overflow or allocation.
        assert!(encode_rgb_png(MAX_PNG_U31, MAX_PNG_U31, &[]).is_err());
        // Short buffer for small dimensions.
        assert!(matches!(
            encode_rgb_png(2, 2, &[0; 15]),
            Err(PngError::BufferTooShort {
                expected: 16,
                actual: 15
            })
        ));
    }

    #[test]
    fn decode_png_supports_all_color_types_filters_16bit_trns_ancillary_and_adam7() {
        // 1. RGBA8 across all 5 filters (None, Sub, Up, Average, Paeth) + ancillary sRGB/tEXt.
        let rows: [[u8; 8]; 5] = [
            [10, 20, 30, 255, 40, 50, 60, 200],
            [70, 80, 90, 150, 100, 110, 120, 100],
            [130, 140, 150, 50, 160, 170, 180, 25],
            [190, 200, 210, 12, 220, 230, 240, 255],
            [250, 5, 15, 128, 35, 45, 55, 64],
        ];
        let mut raw = Vec::new();
        for y in 0..5 {
            let f = y as u8;
            raw.push(f);
            for i in 0..8 {
                let x = rows[y][i];
                let a = if i >= 4 { rows[y][i - 4] } else { 0 };
                let b = if y > 0 { rows[y - 1][i] } else { 0 };
                let c = if y > 0 && i >= 4 {
                    rows[y - 1][i - 4]
                } else {
                    0
                };
                let enc = match f {
                    0 => x,
                    1 => x.wrapping_sub(a),
                    2 => x.wrapping_sub(b),
                    3 => x.wrapping_sub(((u16::from(a) + u16::from(b)) / 2) as u8),
                    4 => x.wrapping_sub(paeth_predictor(a, b, c)),
                    _ => unreachable!(),
                };
                raw.push(enc);
            }
        }
        let png = build_custom_png(
            2,
            5,
            8,
            6,
            0,
            &[(*b"sRGB", &[0u8]), (*b"tEXt", b"Software\0OpenKOR")],
            &raw,
        );
        let img = decode_png_rgba8(&png).unwrap();
        assert_eq!((img.width, img.height), (2, 5));
        let expected: Vec<u8> = rows.iter().flatten().copied().collect();
        assert_eq!(img.rgba, expected);

        // 2. Indexed (color type 3, 2-bit) with PLTE + tRNS.
        // 4 pixels in 1 byte (MSB-first): indices 0, 1, 2, 3 -> 0b00_01_10_11 = 0x1B.
        let plte = [255u8, 0, 0, 0, 255, 0, 0, 0, 255, 128, 128, 128];
        let trns = [0u8, 128];
        let png_idx = build_custom_png(
            4,
            1,
            2,
            3,
            0,
            &[(*b"PLTE", &plte), (*b"tRNS", &trns)],
            &[0u8, 0x1B],
        );
        let img_idx = decode_png_rgba8(&png_idx).unwrap();
        assert_eq!(
            img_idx.rgba,
            vec![
                255, 0, 0, 0, // idx 0 (tRNS 0)
                0, 255, 0, 128, // idx 1 (tRNS 128)
                0, 0, 255, 255, // idx 2 (implicit 255)
                128, 128, 128, 255, // idx 3 (implicit 255)
            ]
        );

        // 3. 1-bit grayscale with raw unscaled tRNS (key = 1 -> white pixel becomes transparent).
        let png_g1 = build_custom_png(
            2,
            1,
            1,
            0,
            0,
            &[(*b"tRNS", &1u16.to_be_bytes())],
            &[0u8, 0b0100_0000],
        );
        let img_g1 = decode_png_rgba8(&png_g1).unwrap();
        assert_eq!(img_g1.rgba, vec![0, 0, 0, 255, 255, 255, 255, 0]);

        // 4. 16-bit grayscale+alpha checking exact 16->8 rounding (`0x8000 -> 128`, `0xFFFF -> 255`).
        let mut raw16 = vec![0u8];
        raw16.extend_from_slice(&0x8000u16.to_be_bytes());
        raw16.extend_from_slice(&0xFFFFu16.to_be_bytes());
        let png_ga16 = build_custom_png(1, 1, 16, 4, 0, &[], &raw16);
        let img_ga16 = decode_png_rgba8(&png_ga16).unwrap();
        assert_eq!(img_ga16.rgba, vec![128, 128, 128, 255]);

        // 5. 16-bit RGB with raw unscaled tRNS matching exact 16-bit triplet.
        let mut raw_rgb16 = vec![0u8];
        raw_rgb16.extend_from_slice(&0x1234u16.to_be_bytes());
        raw_rgb16.extend_from_slice(&0x5678u16.to_be_bytes());
        raw_rgb16.extend_from_slice(&0x9ABCu16.to_be_bytes());
        let mut trns_rgb16 = Vec::new();
        trns_rgb16.extend_from_slice(&0x1234u16.to_be_bytes());
        trns_rgb16.extend_from_slice(&0x5678u16.to_be_bytes());
        trns_rgb16.extend_from_slice(&0x9ABCu16.to_be_bytes());
        let png_rgb16 = build_custom_png(1, 1, 16, 2, 0, &[(*b"tRNS", &trns_rgb16)], &raw_rgb16);
        let img_rgb16 = decode_png_rgba8(&png_rgb16).unwrap();
        assert_eq!(img_rgb16.rgba[3], 0);

        // 6. Adam7 interlaced 2x1 (passes 2,3,4,5,7 are empty -> 0 bytes, only pass 1 (0,0) and pass 6 (1,0) emit rows).
        // Pass 1 (x0=0,y0=0,dx=8,dy=8): 1x1 pixel (10,20,30)
        // Pass 6 (x0=1,y0=0,dx=2,dy=2): 1x1 pixel (40,50,60)
        let raw_adam7 = vec![0u8, 10, 20, 30, 0u8, 40, 50, 60];
        let png_adam7 = build_custom_png(2, 1, 8, 2, 1, &[], &raw_adam7);
        let img_adam7 = decode_png_rgba8(&png_adam7).unwrap();
        assert_eq!(img_adam7.rgba, vec![10, 20, 30, 255, 40, 50, 60, 255]);
    }

    #[test]
    fn decode_png_rejects_corrupt_crc_unknown_critical_illegal_headers_and_bombs() {
        // Bad signature
        assert!(matches!(
            decode_png_rgba8(b"not a png"),
            Err(PngError::InvalidSignature)
        ));

        // Corrupted CRC
        let mut valid = encode_rgb_png(2, 2, &[128; 16]).unwrap();
        let last_idx = valid.len() - 1;
        valid[last_idx] ^= 0xFF;
        assert!(matches!(
            decode_png_rgba8(&valid),
            Err(PngError::CrcMismatch { .. })
        ));

        // Unknown critical chunk (uppercase first byte)
        let crit = build_custom_png(1, 1, 8, 2, 0, &[(*b"AbCd", &[1, 2, 3])], &[0, 1, 2, 3]);
        assert!(matches!(
            decode_png_rgba8(&crit),
            Err(PngError::UnsupportedFormat(_))
        ));

        // Illegal (color_type=2, bit_depth=4)
        let bad_depth = build_custom_png(1, 1, 4, 2, 0, &[], &[0, 0]);
        assert!(matches!(
            decode_png_rgba8(&bad_depth),
            Err(PngError::UnsupportedFormat(_))
        ));

        // Missing PLTE for indexed color type 3
        let no_plte = build_custom_png(1, 1, 8, 3, 0, &[], &[0, 0]);
        assert!(matches!(
            decode_png_rgba8(&no_plte),
            Err(PngError::InvalidChunk(_))
        ));

        // Oversized dimensions (> 8192) fail before allocating
        let big = build_custom_png(9000, 1, 8, 2, 0, &[], &[]);
        assert!(matches!(
            decode_png_rgba8(&big),
            Err(PngError::DimensionsTooLarge {
                width: 9000,
                height: 1
            })
        ));

        // Zlib decompression bomb (1x1 RGB expects 4 bytes, stream yields 65536 bytes)
        let bomb_raw = vec![0u8; 65_536];
        let bomb = build_custom_png(1, 1, 8, 2, 0, &[], &bomb_raw);
        assert!(matches!(
            decode_png_rgba8(&bomb),
            Err(PngError::DecompressFailed(_))
        ));

        // Truncated before IEND
        let valid2 = encode_rgb_png(1, 1, &[1, 2, 3, 255]).unwrap();
        assert!(matches!(
            decode_png_rgba8(&valid2[..valid2.len() - 12]),
            Err(PngError::Truncated(_))
        ));
    }
}
