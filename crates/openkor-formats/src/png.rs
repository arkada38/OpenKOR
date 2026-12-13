//! Pure-Rust lossless 24-bit RGB PNG encoder (RFC 2083 / ISO 15948)
//! backed by workspace `flate2` (`miniz_oxide`, zero C/zlib dependency).

use std::fmt;
use std::io::Write;

use flate2::write::ZlibEncoder;
use flate2::{Compression, Crc};

/// 8-byte PNG file signature (RFC 2083 §3.1).
pub const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Maximum legal PNG dimension and chunk length (`2^31 - 1`, RFC 2083 §3.2 / §4.1.1).
const MAX_PNG_U31: u32 = i32::MAX as u32;

/// Typed errors returned by [`encode_rgb_png`].
#[derive(Debug)]
pub enum PngError {
    InvalidDimensions { width: u32, height: u32 },
    BufferTooShort { expected: usize, actual: usize },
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
            Self::Io(err) => write!(f, "PNG compression I/O error: {err}"),
        }
    }
}

impl std::error::Error for PngError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::InvalidDimensions { .. } | Self::BufferTooShort { .. } => None,
        }
    }
}

impl From<std::io::Error> for PngError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

/// Encodes an `RGBA8` top-down pixel buffer into a lossless 24-bit Truecolour RGB PNG.
///
/// Alpha bytes and any trailing bytes past `width * height * 4` are ignored.
pub fn encode_rgb_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, PngError> {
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
    if rgba.len() < expected {
        return Err(PngError::BufferTooShort {
            expected,
            actual: rgba.len(),
        });
    }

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

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // color type: Truecolour RGB

    // Signature (8) + IHDR (25) + IDAT framing (12) + IEND (12) = 57 bytes overhead.
    let mut out = Vec::with_capacity(57 + compressed.len());
    out.extend_from_slice(&PNG_SIGNATURE);
    write_chunk(&mut out, *b"IHDR", &ihdr);
    for idat in compressed.chunks(MAX_PNG_U31 as usize) {
        write_chunk(&mut out, *b"IDAT", idat);
    }
    write_chunk(&mut out, *b"IEND", &[]);
    Ok(out)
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

#[cfg(test)]
mod tests {
    use std::io::Read;

    use flate2::read::ZlibDecoder;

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
}
