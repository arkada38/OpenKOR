//! Pure-Rust retail `.msk` RLE span mask decoder
//! (`Mask_ReadHeader` and `Mask_ReadPixels` in `src/engine/framework.cpp:3146-3205, 7356-7362`;
//! `Image_RleTo16` and `Image_RleToSurface` in `src/engine/renderer.cpp:1198-1335`).

use std::fmt;

use openkor_vfs::{Vfs, VfsError};

use crate::plm::{Palette256, rgb565_to_rgb888, rgb888_to_rgb565};
use crate::wire::engine::MaskHeader;
use crate::wire::{LeReader, WireCodec, WireError};

const MAX_MASK_DIM: u32 = 16_384;

/// Retail `.msk` magic variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MskFormat {
    /// `"MASK"`: 8-bit RLE indices expanded through the room's external `.plm` palette.
    Mask,
    /// `"MSKR"`: raw 8-bit RLE indices (`flags |= 0x80`, skips `Image_RleTo16`).
    Mskr,
    /// `"MSK8"`: raw 8-bit RLE indices (`flags |= 0x80`, skips `Image_RleTo16`).
    Msk8,
    /// `"MS16"`: 16-bit little-endian `RGB565` RLE pixels (`2` bytes per opaque pixel).
    Ms16,
}

impl MskFormat {
    /// Bytes per opaque pixel inside an RLE copy run.
    #[inline]
    #[must_use]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Mask | Self::Mskr | Self::Msk8 => 1,
            Self::Ms16 => 2,
        }
    }

    /// Returns `true` for raw 8-bit mask variants (`MSKR` / `MSK8`, `BitmapData::flags & 0x80`).
    #[inline]
    #[must_use]
    pub const fn is_raw_8bit(self) -> bool {
        matches!(self, Self::Mskr | Self::Msk8)
    }
}

/// Errors returned while decoding a `.msk` RLE mask.
#[derive(Debug)]
pub enum MskError {
    Vfs(VfsError),
    Wire(WireError),
    InvalidMagic([u8; 4]),
    DimensionsTooLarge {
        width: u32,
        height: u32,
    },
    InvalidRleSpan {
        row: u32,
        col: u32,
        run: u32,
        width: u32,
    },
    MissingPalette,
}

impl fmt::Display for MskError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vfs(e) => write!(f, "VFS error reading .msk: {e}"),
            Self::Wire(e) => write!(f, "wire error reading .msk: {e}"),
            Self::InvalidMagic(tag) => write!(f, "invalid .msk magic {tag:?}"),
            Self::DimensionsTooLarge { width, height } => write!(
                f,
                ".msk dimensions {width}x{height} exceed limit {MAX_MASK_DIM}"
            ),
            Self::InvalidRleSpan {
                row,
                col,
                run,
                width,
            } => write!(
                f,
                "invalid .msk RLE span (row={row}, col={col}, run={run}, width={width})"
            ),
            Self::MissingPalette => {
                write!(
                    f,
                    "MASK 8-bit RLE conversion requires an external Palette256"
                )
            }
        }
    }
}

impl std::error::Error for MskError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Vfs(e) => Some(e),
            Self::Wire(e) => Some(e),
            _ => None,
        }
    }
}

impl From<VfsError> for MskError {
    fn from(e: VfsError) -> Self {
        Self::Vfs(e)
    }
}

impl From<WireError> for MskError {
    fn from(e: WireError) -> Self {
        Self::Wire(e)
    }
}

/// Decoded `.msk` RLE span image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MskImage {
    pub width: u32,
    pub height: u32,
    pub format: MskFormat,
    /// Validated per-row RLE stream starting after the 776-byte [`MaskHeader`].
    pub rle_data: Vec<u8>,
}

impl MskImage {
    /// Expands an 8-bit mask (`MASK`/`MSKR`/`MSK8`) into `(indices, alpha_mask)` (`255` opaque, `0` skipped).
    #[must_use]
    pub fn to_indexed_with_mask(&self) -> Option<(Vec<u8>, Vec<u8>)> {
        if self.format == MskFormat::Ms16 {
            return None;
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let count = w.checked_mul(h)?;
        let mut rd = LeReader::new(&self.rle_data);
        validate_rle_spans(
            &mut rd,
            self.width,
            self.height,
            self.format.bytes_per_pixel(),
        )
        .ok()?;
        let mut indices = vec![0u8; count];
        let mut mask = vec![0u8; count];
        let mut pos = 0usize;

        for row in 0..h {
            let mut col = 0usize;
            while col < w {
                let ctrl = self.rle_data[pos];
                pos += 1;
                let n = (ctrl & 0x7F) as usize;
                let dst_off = row * w + col;
                if (ctrl & 0x80) == 0 {
                    indices[dst_off..dst_off + n].copy_from_slice(&self.rle_data[pos..pos + n]);
                    mask[dst_off..dst_off + n].fill(255);
                    pos += n;
                }
                col += n;
            }
        }
        Some((indices, mask))
    }

    /// Expands `MS16` (or `MASK` via external `palette`, matching `Image_RleTo16`) into
    /// `(rgb565_pixels, alpha_mask)`.
    pub fn to_rgb565_with_mask(
        &self,
        palette: Option<&Palette256>,
    ) -> Result<(Vec<u16>, Vec<u8>), MskError> {
        let w = self.width as usize;
        let h = self.height as usize;
        let count = w.checked_mul(h).ok_or(MskError::InvalidRleSpan {
            row: 0,
            col: 0,
            run: 0,
            width: self.width,
        })?;
        let mut rd = LeReader::new(&self.rle_data);
        validate_rle_spans(
            &mut rd,
            self.width,
            self.height,
            self.format.bytes_per_pixel(),
        )?;
        let mut out = vec![0u16; count];
        let mut mask = vec![0u8; count];
        let mut pos = 0usize;

        for row in 0..h {
            let mut col = 0usize;
            while col < w {
                let ctrl = self.rle_data[pos];
                pos += 1;
                let n = (ctrl & 0x7F) as usize;
                let dst_off = row * w + col;
                if (ctrl & 0x80) == 0 {
                    match self.format {
                        MskFormat::Ms16 => {
                            for k in 0..n {
                                out[dst_off + k] = u16::from_le_bytes([
                                    self.rle_data[pos + k * 2],
                                    self.rle_data[pos + k * 2 + 1],
                                ]);
                            }
                            pos += n * 2;
                        }
                        MskFormat::Mask | MskFormat::Mskr | MskFormat::Msk8 => {
                            let pal = palette.ok_or(MskError::MissingPalette)?;
                            for k in 0..n {
                                let idx = self.rle_data[pos + k];
                                out[dst_off + k] = pal.rgb565_at(idx);
                            }
                            pos += n;
                        }
                    }
                    mask[dst_off..dst_off + n].fill(255);
                }
                col += n;
            }
        }
        Ok((out, mask))
    }

    /// Expands the RLE mask into tightly packed top-down `RGBA8`.
    ///
    /// When `key_zero_rgb565` is `true`, opaque runs with packed `RGB565 == 0` become transparent,
    /// matching DirectDraw hardware surface blit (`DDCKEY_SRCBLT = 0` in `Image_RleToSurface`).
    pub fn to_rgba8(
        &self,
        palette: Option<&Palette256>,
        key_zero_rgb565: bool,
    ) -> Result<Vec<u8>, MskError> {
        let w = self.width as usize;
        let h = self.height as usize;
        let out_bytes =
            w.checked_mul(h)
                .and_then(|c| c.checked_mul(4))
                .ok_or(MskError::InvalidRleSpan {
                    row: 0,
                    col: 0,
                    run: 0,
                    width: self.width,
                })?;
        let mut rd = LeReader::new(&self.rle_data);
        validate_rle_spans(
            &mut rd,
            self.width,
            self.height,
            self.format.bytes_per_pixel(),
        )?;
        let mut out = vec![0u8; out_bytes];
        let mut pos = 0usize;

        for row in 0..h {
            let mut col = 0usize;
            while col < w {
                let ctrl = self.rle_data[pos];
                pos += 1;
                let n = (ctrl & 0x7F) as usize;
                let base_px = row * w + col;
                if (ctrl & 0x80) == 0 {
                    match self.format {
                        MskFormat::Ms16 => {
                            for k in 0..n {
                                let p = u16::from_le_bytes([
                                    self.rle_data[pos + k * 2],
                                    self.rle_data[pos + k * 2 + 1],
                                ]);
                                if !(key_zero_rgb565 && p == 0) {
                                    let [r, g, b] = rgb565_to_rgb888(p);
                                    let off = (base_px + k) * 4;
                                    out[off..off + 4].copy_from_slice(&[r, g, b, 255]);
                                }
                            }
                            pos += n * 2;
                        }
                        MskFormat::Mask => {
                            let pal = palette.ok_or(MskError::MissingPalette)?;
                            for k in 0..n {
                                let idx = self.rle_data[pos + k];
                                let rgb = pal.rgb[idx as usize];
                                if !(key_zero_rgb565 && rgb888_to_rgb565(rgb) == 0) {
                                    let off = (base_px + k) * 4;
                                    out[off..off + 4]
                                        .copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                                }
                            }
                            pos += n;
                        }
                        MskFormat::Mskr | MskFormat::Msk8 => {
                            for k in 0..n {
                                let idx = self.rle_data[pos + k];
                                let rgb =
                                    palette.map_or([idx, idx, idx], |pal| pal.rgb[idx as usize]);
                                if !(key_zero_rgb565 && idx == 0) {
                                    let off = (base_px + k) * 4;
                                    out[off..off + 4]
                                        .copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                                }
                            }
                            pos += n;
                        }
                    }
                }
                col += n;
            }
        }
        Ok(out)
    }
}

/// Loads and parses a `.msk` file via [`Vfs`].
pub fn load_msk(vfs: &dyn Vfs, path: &str) -> Result<MskImage, MskError> {
    let bytes = vfs.read(path)?;
    parse_msk(&bytes)
}

/// Parses and bounds-validates a `.msk` RLE span stream (`MaskHeader` + per-row RLE spans).
pub fn parse_msk(bytes: &[u8]) -> Result<MskImage, MskError> {
    let mut rd = LeReader::new(bytes);
    // Note: header bytes `8..776` (`palette_or_pad`) are skipped per `Mask_ReadPixels` (`framework.cpp:3201`).
    let hdr = MaskHeader::decode_from(&mut rd)?;
    let format = match &hdr.tag {
        b"MASK" => MskFormat::Mask,
        b"MSKR" => MskFormat::Mskr,
        b"MSK8" => MskFormat::Msk8,
        b"MS16" => MskFormat::Ms16,
        _ => return Err(MskError::InvalidMagic(hdr.tag)),
    };

    let width = u32::from(hdr.width);
    let height = u32::from(hdr.height);
    if width > MAX_MASK_DIM || height > MAX_MASK_DIM {
        return Err(MskError::DimensionsTooLarge { width, height });
    }
    let bpp = format.bytes_per_pixel();
    let rle_start = rd.position();
    validate_rle_spans(&mut rd, width, height, bpp)?;
    let rle_end = rd.position();
    Ok(MskImage {
        width,
        height,
        format,
        rle_data: bytes[rle_start..rle_end].to_vec(),
    })
}

fn validate_rle_spans(
    rd: &mut LeReader<'_>,
    width: u32,
    height: u32,
    bpp: usize,
) -> Result<(), MskError> {
    for row in 0..height {
        let mut col = 0u32;
        while col < width {
            let ctrl = rd.read_u8()?;
            let n = u32::from(ctrl & 0x7F);
            if n == 0 || col + n > width {
                return Err(MskError::InvalidRleSpan {
                    row,
                    col,
                    run: n,
                    width,
                });
            }
            if (ctrl & 0x80) == 0 {
                let _ = rd.read_bytes((n as usize) * bpp)?;
            }
            col += n;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::LeWriter;

    fn build_msk(tag: [u8; 4], width: u16, height: u16, rle: &[u8]) -> Vec<u8> {
        let mh = MaskHeader {
            tag,
            width,
            height,
            palette_or_pad: [0xFE; 768], // intentionally non-zero garbage to verify it is ignored
        };
        let mut w = LeWriter::new();
        mh.encode_to(&mut w);
        w.write_bytes(rle);
        w.into_vec()
    }

    #[test]
    fn decode_mask_mskr_ms16_and_reject_corrupt_spans() {
        let pal = Palette256::default_retail();
        // MASK 3x1: skip 1, copy 2 ([5 = red, 0 = black])
        let m8 = parse_msk(&build_msk(*b"MASK", 3, 1, &[0x81, 0x02, 5, 0])).expect("mask");
        assert_eq!(m8.format, MskFormat::Mask);
        assert!(!m8.format.is_raw_8bit());
        let rgba_keep0 = m8.to_rgba8(Some(&pal), false).expect("rgba keep0");
        assert_eq!(&rgba_keep0[0..4], &[0, 0, 0, 0]);
        assert_eq!(&rgba_keep0[4..8], &[255, 0, 0, 255]); // external palette index 5 (not 0xFE header!)
        assert_eq!(&rgba_keep0[8..12], &[0, 0, 0, 255]);
        let rgba_key0 = m8.to_rgba8(Some(&pal), true).expect("rgba key0");
        assert_eq!(&rgba_key0[8..12], &[0, 0, 0, 0]); // RGB565 == 0 keyed out

        // MSKR preserves raw_8bit flag
        let mr = parse_msk(&build_msk(*b"MSKR", 2, 1, &[0x02, 10, 20])).expect("mskr");
        assert!(mr.format.is_raw_8bit());
        assert_eq!(
            mr.to_indexed_with_mask().unwrap(),
            (vec![10, 20], vec![255, 255])
        );

        // MS16 2x1: copy 1 (`0x07E0` green), skip 1
        let m16 = parse_msk(&build_msk(*b"MS16", 2, 1, &[0x01, 0xE0, 0x07, 0x81])).expect("ms16");
        let rgba16 = m16.to_rgba8(None, true).expect("ms16 rgba");
        assert_eq!(&rgba16[0..4], &[0, 255, 0, 255]);
        assert_eq!(&rgba16[4..8], &[0, 0, 0, 0]);

        // Zero-length run (`0x80` -> `n == 0`) and width-overflowing run must fail cleanly.
        assert!(matches!(
            parse_msk(&build_msk(*b"MASK", 4, 1, &[0x80])),
            Err(MskError::InvalidRleSpan { run: 0, .. })
        ));
        assert!(matches!(
            parse_msk(&build_msk(*b"MASK", 2, 1, &[0x83])),
            Err(MskError::InvalidRleSpan { run: 3, .. })
        ));
        assert!(matches!(
            parse_msk(&build_msk(*b"MS16", (MAX_MASK_DIM + 1) as u16, 1, &[])),
            Err(MskError::DimensionsTooLarge { .. })
        ));
    }
}
