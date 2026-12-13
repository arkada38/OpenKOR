//! Pure-Rust retail `.txr` / `.tga` texture and mipmap decoder
//! (`Tga_ReadHeader`, `Tga_Read`, and `Texture_ReadChunks` in
//! `src/engine/framework.cpp:3435-3487, 4321-4446, 5111-5303, 7380-7402`).

use std::fmt;
use std::ops::Range;

use openkor_vfs::{Vfs, VfsError};

use crate::plm::{Palette256, rgb565_to_rgb888, rgb888_to_rgb565};
use crate::wire::engine::{ChunkHdr, DimsChunk, TgaHeader};
use crate::wire::{LeReader, WireCodec, WireError};

const MAX_TAIL_CHUNKS: usize = 64;
const MAX_MIP_LEVELS: usize = 16;
const MAX_IMAGE_DIM: u16 = 16_384;

/// Source pixel format of a decoded `.txr` / `.tga` texture (`TextureData::format`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TxrPixelFormat {
    /// 8-bit palette-indexed (`image_type == 1`, `cmap_bits == 24`).
    Index8,
    /// 16-bit `0xF800 / 0x07E0 / 0x001F` (`fmt = 2`).
    Rgb565,
    /// 16-bit `0x7C00 / 0x03E0 / 0x001F`, `a_mask == 0` (`fmt = 3`; default for plain 16-bit TGA).
    Rgb555,
    /// 16-bit `0x0F00 / 0x00F0 / 0x000F / 0xF000` (`fmt = 5`).
    Argb4444,
    /// 16-bit signed `(du, dv)` bump map (`fmt = 8`; `m5 == 0xFF00, m6 == 0x00FF` or `bumpcoord`).
    V8U8,
    /// Opaque 24/32-bit `0xXXRRGGBB` stored normalized as 4 LE bytes `[b, g, r, 0]` (`fmt = 6`).
    Xrgb8888,
    /// Alpha 32-bit `0xAARRGGBB` stored as 4 LE bytes `[b, g, r, a]` (`fmt = 7`).
    Argb8888,
}

impl TxrPixelFormat {
    /// Bytes per pixel in the normalized [`TxrMipLevel::data`] buffer.
    #[inline]
    #[must_use]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Index8 => 1,
            Self::Rgb565 | Self::Rgb555 | Self::Argb4444 | Self::V8U8 => 2,
            Self::Xrgb8888 | Self::Argb8888 => 4,
        }
    }

    /// Returns `true` when the format carries its own alpha channel (`ARGB4444` / `ARGB8888`).
    #[inline]
    #[must_use]
    pub const fn has_alpha_channel(self) -> bool {
        matches!(self, Self::Argb4444 | Self::Argb8888)
    }
}

/// Errors returned while decoding a `.txr` / `.tga` texture.
#[derive(Debug)]
pub enum TxrError {
    Vfs(VfsError),
    Wire(WireError),
    ZeroDimensions {
        width: u16,
        height: u16,
    },
    DimensionsTooLarge {
        width: u16,
        height: u16,
    },
    UnsupportedTgaType {
        image_type: u8,
        bpp: u8,
    },
    InvalidColorMap {
        cmap_type: u8,
        cmap_first: u16,
        cmap_len: u16,
        cmap_bits: u8,
    },
    ColorMapIndexOutOfRange {
        index: u8,
        first: u16,
        len: u16,
    },
    InvalidLoffHeader {
        id_len: u8,
        loff_size: u32,
        loff_offset: u32,
        file_len: usize,
    },
    TruncatedChunk {
        tag: [u8; 4],
        size: usize,
        available: usize,
    },
    TooManyChunks,
    UnknownChunk([u8; 4]),
    InvalidPfrmSize(u32),
    UnsupportedPfrm {
        r: u32,
        g: u32,
        b: u32,
        a: u32,
        m5: u32,
        m6: u32,
    },
    InvalidMipChain(&'static str),
    MipLevelOutOfRange {
        level: usize,
        count: usize,
    },
}

impl fmt::Display for TxrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vfs(e) => write!(f, "VFS error reading .txr/.tga: {e}"),
            Self::Wire(e) => write!(f, "wire error reading .txr/.tga: {e}"),
            Self::ZeroDimensions { width, height } => {
                write!(f, "invalid zero .txr/.tga dimensions {width}x{height}")
            }
            Self::DimensionsTooLarge { width, height } => {
                write!(
                    f,
                    ".txr/.tga dimensions {width}x{height} exceed limit {MAX_IMAGE_DIM}"
                )
            }
            Self::UnsupportedTgaType { image_type, bpp } => {
                write!(f, "unsupported TGA image_type={image_type} bpp={bpp}")
            }
            Self::InvalidColorMap {
                cmap_type,
                cmap_first,
                cmap_len,
                cmap_bits,
            } => write!(
                f,
                "invalid TGA color map (type={cmap_type}, first={cmap_first}, len={cmap_len}, bits={cmap_bits})"
            ),
            Self::ColorMapIndexOutOfRange { index, first, len } => write!(
                f,
                "TGA color-map index {index} outside [{first}..{})",
                u32::from(*first) + u32::from(*len)
            ),
            Self::InvalidLoffHeader {
                id_len,
                loff_size,
                loff_offset,
                file_len,
            } => write!(
                f,
                "invalid LOFF header (id_len={id_len}, size={loff_size}, off={loff_offset}, len={file_len})"
            ),
            Self::TruncatedChunk {
                tag,
                size,
                available,
            } => write!(
                f,
                "truncated .txr chunk {tag:?}: need {size} bytes, {available} available"
            ),
            Self::TooManyChunks => write!(f, "too many LOFF tail chunks in .txr"),
            Self::UnknownChunk(tag) => write!(f, "unknown .txr LOFF tail chunk {tag:?}"),
            Self::InvalidPfrmSize(sz) => {
                write!(f, "invalid PFRM chunk size {sz} (expected 16 or >= 28)")
            }
            Self::UnsupportedPfrm { r, g, b, a, m5, m6 } => write!(
                f,
                "unsupported PFRM masks r={r:#x} g={g:#x} b={b:#x} a={a:#x} m5={m5:#x} m6={m6:#x}"
            ),
            Self::InvalidMipChain(msg) => write!(f, "invalid .txr mipmap chain: {msg}"),
            Self::MipLevelOutOfRange { level, count } => {
                write!(f, "mip level {level} out of range (count {count})")
            }
        }
    }
}

impl std::error::Error for TxrError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Vfs(e) => Some(e),
            Self::Wire(e) => Some(e),
            _ => None,
        }
    }
}

impl From<VfsError> for TxrError {
    fn from(e: VfsError) -> Self {
        Self::Vfs(e)
    }
}

impl From<WireError> for TxrError {
    fn from(e: WireError) -> Self {
        Self::Wire(e)
    }
}

/// Top-down decoded mip level of a [`TxrImage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TxrMipLevel {
    pub width: u32,
    pub height: u32,
    /// Tightly packed top-down pixels (`width * height * format.bytes_per_pixel()`).
    pub data: Vec<u8>,
}

/// Decoded `.txr` / `.tga` texture (`mips[0]` is base level 0; `mips[1..]` are embedded mips).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TxrImage {
    pub width: u32,
    pub height: u32,
    pub format: TxrPixelFormat,
    pub palette: Option<Box<Palette256>>,
    pub mips: Vec<TxrMipLevel>,
}

impl TxrImage {
    /// Converts base mip level `0` into tightly packed top-down `RGBA8`.
    pub fn to_rgba8(
        &self,
        color_key_rgb565: Option<u16>,
        dilate_edges: bool,
    ) -> Result<Vec<u8>, TxrError> {
        self.to_rgba8_mip(0, color_key_rgb565, dilate_edges)
    }

    /// Converts mip `level` into tightly packed top-down `RGBA8` matching retail colorkey
    /// and `openkor-render` 2-pass cutout-edge dilation rules.
    pub fn to_rgba8_mip(
        &self,
        level: usize,
        color_key_rgb565: Option<u16>,
        dilate_edges: bool,
    ) -> Result<Vec<u8>, TxrError> {
        let mip = self.mips.get(level).ok_or(TxrError::MipLevelOutOfRange {
            level,
            count: self.mips.len(),
        })?;
        let count = (mip.width as usize)
            .checked_mul(mip.height as usize)
            .ok_or(TxrError::InvalidMipChain("mip pixel count overflow"))?;
        let out_bytes = count
            .checked_mul(4)
            .ok_or(TxrError::InvalidMipChain("mip RGBA8 byte count overflow"))?;
        let req_src_bytes = count
            .checked_mul(self.format.bytes_per_pixel())
            .ok_or(TxrError::InvalidMipChain("mip source byte count overflow"))?;
        if mip.data.len() < req_src_bytes {
            return Err(TxrError::InvalidMipChain(
                "mip buffer shorter than width * height * bpp",
            ));
        }
        let mut out = vec![0u8; out_bytes];
        let src = &mip.data;

        match self.format {
            TxrPixelFormat::Index8 => {
                let pal = self.palette.as_deref();
                for i in 0..count {
                    let idx = src[i];
                    let px = if let Some(p) = pal {
                        let rgb = p.rgb[idx as usize];
                        if color_key_rgb565 == Some(rgb888_to_rgb565(rgb)) {
                            [0, 0, 0, 0]
                        } else {
                            [rgb[0], rgb[1], rgb[2], 255]
                        }
                    } else if color_key_rgb565 == Some(u16::from(idx)) {
                        [0, 0, 0, 0]
                    } else {
                        [0, 0, 0, 255]
                    };
                    out[i * 4..i * 4 + 4].copy_from_slice(&px);
                }
            }
            TxrPixelFormat::Rgb565 => {
                for i in 0..count {
                    let p = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
                    let px = if color_key_rgb565 == Some(p) {
                        [0, 0, 0, 0]
                    } else {
                        let [r, g, b] = rgb565_to_rgb888(p);
                        [r, g, b, 255]
                    };
                    out[i * 4..i * 4 + 4].copy_from_slice(&px);
                }
            }
            TxrPixelFormat::Rgb555 => {
                // Convert RGB565 (`RRRRR_GGGGGG_BBBBB`) -> RGB555 (`0_RRRRR_GGGGG_BBBBB`) matching `Tga_PalPixel`.
                let key15 = color_key_rgb565.map(|k| ((k & 0xFFC0) >> 1) | (k & 0x001F));
                for i in 0..count {
                    let p = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
                    let px = if key15 == Some(p & 0x7FFF) {
                        [0, 0, 0, 0]
                    } else {
                        let r5 = ((p >> 10) & 0x1F) as u8;
                        let g5 = ((p >> 5) & 0x1F) as u8;
                        let b5 = (p & 0x1F) as u8;
                        [
                            (r5 << 3) | (r5 >> 2),
                            (g5 << 3) | (g5 >> 2),
                            (b5 << 3) | (b5 >> 2),
                            255,
                        ]
                    };
                    out[i * 4..i * 4 + 4].copy_from_slice(&px);
                }
            }
            TxrPixelFormat::Argb4444 => {
                // Explicit alpha format ignores RGB565 `"ttx"` colorkeys (`pixels.rs` / retail D3D7).
                for i in 0..count {
                    let p = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
                    let a = ((p >> 12) & 0x0F) as u8;
                    let r = ((p >> 8) & 0x0F) as u8;
                    let g = ((p >> 4) & 0x0F) as u8;
                    let b = (p & 0x0F) as u8;
                    out[i * 4..i * 4 + 4].copy_from_slice(&[
                        r | (r << 4),
                        g | (g << 4),
                        b | (b << 4),
                        a | (a << 4),
                    ]);
                }
            }
            TxrPixelFormat::V8U8 => {
                for i in 0..count {
                    let du = src[i * 2] as i8;
                    let dv = src[i * 2 + 1] as i8;
                    out[i * 4..i * 4 + 4].copy_from_slice(&[
                        (i16::from(du) + 128) as u8,
                        (i16::from(dv) + 128) as u8,
                        0x80,
                        0xFF,
                    ]);
                }
            }
            TxrPixelFormat::Xrgb8888 => {
                for i in 0..count {
                    let b = src[i * 4];
                    let g = src[i * 4 + 1];
                    let r = src[i * 4 + 2];
                    let px = if color_key_rgb565 == Some(rgb888_to_rgb565([r, g, b])) {
                        [0, 0, 0, 0]
                    } else {
                        [r, g, b, 255]
                    };
                    out[i * 4..i * 4 + 4].copy_from_slice(&px);
                }
            }
            TxrPixelFormat::Argb8888 => {
                for i in 0..count {
                    let b = src[i * 4];
                    let g = src[i * 4 + 1];
                    let r = src[i * 4 + 2];
                    let a = src[i * 4 + 3];
                    out[i * 4..i * 4 + 4].copy_from_slice(&[r, g, b, a]);
                }
            }
        }

        let effective_key = !matches!(self.format, TxrPixelFormat::V8U8)
            && !self.format.has_alpha_channel()
            && color_key_rgb565.is_some();
        if dilate_edges && (effective_key || self.format.has_alpha_channel()) {
            dilate_transparent_edges_rgba8(&mut out, mip.width, mip.height);
        }

        Ok(out)
    }
}

/// 2-pass opaque-RGB border dilation into `alpha == 0` texels (`openkor-render` parity).
pub fn dilate_transparent_edges_rgba8(rgba: &mut [u8], width: u32, height: u32) {
    if width <= 1 || height <= 1 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    let Some(count) = w.checked_mul(h) else {
        return;
    };
    if rgba.len() < count * 4 {
        return;
    }

    let mut mask = vec![0u8; count];
    let mut any_zero = false;
    let mut any_opaque = false;
    for (i, slot) in mask.iter_mut().enumerate() {
        let valid = u8::from(rgba[i * 4 + 3] != 0);
        *slot = valid;
        any_opaque |= valid != 0;
        any_zero |= valid == 0;
    }
    if !any_zero || !any_opaque {
        return;
    }

    let mut scratch = vec![0u8; count * 4];
    for pass in 0..2 {
        let src_mask = if pass == 0 { 1u8 } else { 3u8 };
        let mut changed = false;
        for y in 0..h {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            for x in 0..w {
                let idx = y * w + x;
                let off = idx * 4;
                if (mask[idx] & src_mask) != 0 {
                    scratch[off..off + 4].copy_from_slice(&rgba[off..off + 4]);
                    continue;
                }
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                let mut sum_r = 0u32;
                let mut sum_g = 0u32;
                let mut sum_b = 0u32;
                let mut n = 0u32;
                for ny in y0..=y1 {
                    for nx in x0..=x1 {
                        let nidx = ny * w + nx;
                        if (mask[nidx] & src_mask) != 0 {
                            let noff = nidx * 4;
                            sum_r += u32::from(rgba[noff]);
                            sum_g += u32::from(rgba[noff + 1]);
                            sum_b += u32::from(rgba[noff + 2]);
                            n += 1;
                        }
                    }
                }
                if let Some(nz) = core::num::NonZeroU32::new(n) {
                    let half = nz.get() / 2;
                    scratch[off] = ((sum_r + half) / nz) as u8;
                    scratch[off + 1] = ((sum_g + half) / nz) as u8;
                    scratch[off + 2] = ((sum_b + half) / nz) as u8;
                    scratch[off + 3] = 0;
                    if pass == 0 {
                        mask[idx] |= 2;
                    }
                    changed = true;
                } else {
                    scratch[off..off + 4].copy_from_slice(&rgba[off..off + 4]);
                }
            }
        }
        if !changed {
            break;
        }
        rgba[..count * 4].copy_from_slice(&scratch);
    }
}

/// Loads and decodes a standalone `.txr` / `.tga` file via [`Vfs`].
pub fn load_txr(vfs: &dyn Vfs, path: &str) -> Result<TxrImage, TxrError> {
    let bytes = vfs.read(path)?;
    parse_txr(&bytes, false)
}

/// Lightweight header-only probe returning `(format, mip_count)` without allocating or
/// decompressing pixel payloads.
pub fn probe_txr_meta(bytes: &[u8], bumpcoord: bool) -> Result<(TxrPixelFormat, u32), TxrError> {
    let mut rd = LeReader::new(bytes);
    let th = TgaHeader::decode_from(&mut rd)?;
    if th.width == 0 || th.height == 0 {
        return Err(TxrError::ZeroDimensions {
            width: th.width,
            height: th.height,
        });
    }
    if th.width > MAX_IMAGE_DIM || th.height > MAX_IMAGE_DIM {
        return Err(TxrError::DimensionsTooLarge {
            width: th.width,
            height: th.height,
        });
    }
    let id_bytes = rd.read_bytes(th.id_len as usize)?;
    let mut pfrm_format: Option<TxrPixelFormat> = None;
    let mut mip_count = 1u32;

    if id_bytes.len() >= 4 && &id_bytes[..4] == b"LOFF" {
        if id_bytes.len() < 12 {
            return Err(TxrError::InvalidLoffHeader {
                id_len: th.id_len,
                loff_size: 0,
                loff_offset: 0,
                file_len: bytes.len(),
            });
        }
        let loff_size = u32::from_le_bytes([id_bytes[4], id_bytes[5], id_bytes[6], id_bytes[7]]);
        let loff_offset =
            u32::from_le_bytes([id_bytes[8], id_bytes[9], id_bytes[10], id_bytes[11]]);
        if loff_size != 4 || (loff_offset as usize) > bytes.len() {
            return Err(TxrError::InvalidLoffHeader {
                id_len: th.id_len,
                loff_size,
                loff_offset,
                file_len: bytes.len(),
            });
        }
        let mut pos = loff_offset as usize;
        let mut chunks_seen = 0usize;
        while pos + ChunkHdr::WIRE_SIZE <= bytes.len() {
            chunks_seen += 1;
            if chunks_seen > MAX_TAIL_CHUNKS {
                return Err(TxrError::TooManyChunks);
            }
            let mut cr = LeReader::new(&bytes[pos..]);
            let ch = ChunkHdr::decode_from(&mut cr)?;
            if &ch.tag == b"ENDR" {
                break;
            }
            let size = ch.size as usize;
            let data_start = pos + ChunkHdr::WIRE_SIZE;
            if bytes.len() - data_start < size {
                break;
            }
            let chunk_data = &bytes[data_start..data_start + size];
            match &ch.tag {
                b"PFRM" => pfrm_format = Some(parse_pfrm_chunk(chunk_data)?),
                b"LVMP" if size >= 4 => {
                    let extra = u32::from_le_bytes([
                        chunk_data[0],
                        chunk_data[1],
                        chunk_data[2],
                        chunk_data[3],
                    ]);
                    mip_count = extra.saturating_add(1).min(MAX_MIP_LEVELS as u32);
                }
                b"LVLS" => {
                    mip_count = mip_count.max(2);
                }
                _ => {}
            }
            let padded = size.saturating_add(3) & !3;
            pos = data_start.saturating_add(padded).min(bytes.len());
        }
    }

    let format = resolve_pixel_format(&th, pfrm_format, bumpcoord)?;
    Ok((format, mip_count))
}

/// Decodes a `.txr` / `.tga` byte slice (`bumpcoord` forces `V8U8` per `framework.cpp:6628-6629`).
pub fn parse_txr(bytes: &[u8], bumpcoord: bool) -> Result<TxrImage, TxrError> {
    let mut rd = LeReader::new(bytes);
    let th = TgaHeader::decode_from(&mut rd)?;
    if th.width == 0 || th.height == 0 {
        return Err(TxrError::ZeroDimensions {
            width: th.width,
            height: th.height,
        });
    }
    if th.width > MAX_IMAGE_DIM || th.height > MAX_IMAGE_DIM {
        return Err(TxrError::DimensionsTooLarge {
            width: th.width,
            height: th.height,
        });
    }

    let id_len = th.id_len as usize;
    let id_bytes = rd.read_bytes(id_len)?;

    let mut pfrm_format: Option<TxrPixelFormat> = None;
    let mut lvmp_raw: Option<LvmpSection> = None;
    let mut lvls_range: Option<Range<usize>> = None;
    let mut loff_tail_offset: Option<usize> = None;

    if id_bytes.len() >= 4 && &id_bytes[..4] == b"LOFF" {
        if id_bytes.len() < 12 {
            return Err(TxrError::InvalidLoffHeader {
                id_len: th.id_len,
                loff_size: 0,
                loff_offset: 0,
                file_len: bytes.len(),
            });
        }
        let loff_size = u32::from_le_bytes([id_bytes[4], id_bytes[5], id_bytes[6], id_bytes[7]]);
        let loff_offset =
            u32::from_le_bytes([id_bytes[8], id_bytes[9], id_bytes[10], id_bytes[11]]);
        if loff_size != 4 || (loff_offset as usize) > bytes.len() {
            return Err(TxrError::InvalidLoffHeader {
                id_len: th.id_len,
                loff_size,
                loff_offset,
                file_len: bytes.len(),
            });
        }
        loff_tail_offset = Some(loff_offset as usize);

        let mut pos = loff_offset as usize;
        let mut chunks_seen = 0usize;
        while pos < bytes.len() {
            chunks_seen += 1;
            if chunks_seen > MAX_TAIL_CHUNKS {
                return Err(TxrError::TooManyChunks);
            }
            if bytes.len() - pos < ChunkHdr::WIRE_SIZE {
                let mut tag = [0u8; 4];
                let rem = bytes.len() - pos;
                let n = rem.min(4);
                tag[..n].copy_from_slice(&bytes[pos..pos + n]);
                return Err(TxrError::TruncatedChunk {
                    tag,
                    size: ChunkHdr::WIRE_SIZE,
                    available: rem,
                });
            }
            let mut cr = LeReader::new(&bytes[pos..]);
            let ch = ChunkHdr::decode_from(&mut cr)?;
            if &ch.tag == b"ENDR" {
                break;
            }
            let size = ch.size as usize;
            let data_start = pos + ChunkHdr::WIRE_SIZE;
            if bytes.len() - data_start < size {
                return Err(TxrError::TruncatedChunk {
                    tag: ch.tag,
                    size,
                    available: bytes.len() - data_start,
                });
            }
            let data_range = data_start..data_start + size;
            let chunk_data = &bytes[data_range.clone()];

            match &ch.tag {
                b"PFRM" => {
                    pfrm_format = Some(parse_pfrm_chunk(chunk_data)?);
                }
                b"LVMP" => {
                    if size < 16 {
                        return Err(TxrError::TruncatedChunk {
                            tag: ch.tag,
                            size: 16,
                            available: size,
                        });
                    }
                    let mut lr = LeReader::new(chunk_data);
                    let extra_mips = lr.read_u32()?;
                    let _side = lr.read_u32()?;
                    let _reserved = lr.read_u32()?;
                    let src_bpp = lr.read_u32()?;
                    lvmp_raw = Some(LvmpSection {
                        extra_mips,
                        src_bpp,
                        data_range: (data_start + 16)..(data_start + size),
                    });
                }
                b"LVLS" => {
                    lvls_range = Some(data_range);
                }
                _ => return Err(TxrError::UnknownChunk(ch.tag)),
            }

            let padded = size
                .checked_add(3)
                .map(|v| v & !3)
                .ok_or(TxrError::InvalidMipChain("chunk size overflow"))?;
            pos = data_start.saturating_add(padded).min(bytes.len());
        }
    }

    // Read optional BGR24 color map (`Tga_ReadHeader:4406-4424`).
    let palette = if th.cmap_type != 0 {
        let cmap_end = u32::from(th.cmap_first) + u32::from(th.cmap_len);
        if th.cmap_bits != 24 || th.cmap_len == 0 || cmap_end > 256 {
            return Err(TxrError::InvalidColorMap {
                cmap_type: th.cmap_type,
                cmap_first: th.cmap_first,
                cmap_len: th.cmap_len,
                cmap_bits: th.cmap_bits,
            });
        }
        let mut pal = Box::new(Palette256 { rgb: [[0; 3]; 256] });
        pal.apply_defaults_head();
        let raw_pal = rd.read_bytes((th.cmap_len as usize) * 3)?;
        for i in 0..(th.cmap_len as usize) {
            let b = raw_pal[i * 3];
            let g = raw_pal[i * 3 + 1];
            let r = raw_pal[i * 3 + 2];
            pal.rgb[(th.cmap_first as usize) + i] = [r, g, b];
        }
        Some(pal)
    } else {
        None
    };

    let format = resolve_pixel_format(&th, pfrm_format, bumpcoord)?;
    let width = u32::from(th.width);
    let height = u32::from(th.height);
    let top_down = (th.descriptor & 0x20) != 0;

    let pixel_end = loff_tail_offset.map(|off| off.max(rd.position()));
    let mip0_data = decode_base_pixels(&mut rd, bytes, pixel_end, &th, format, top_down)?;
    let mut mips = vec![TxrMipLevel {
        width,
        height,
        data: mip0_data,
    }];

    if let Some(lvmp) = lvmp_raw {
        decode_lvmp_mips(bytes, &th, format, lvmp, &mut mips)?;
    } else if let Some(lvls_span) = lvls_range {
        decode_lvls_mips(&bytes[lvls_span], &th, format, &mut mips)?;
    }

    Ok(TxrImage {
        width,
        height,
        format,
        palette,
        mips,
    })
}

struct LvmpSection {
    extra_mips: u32,
    src_bpp: u32,
    data_range: Range<usize>,
}

fn parse_pfrm_chunk(chunk_data: &[u8]) -> Result<TxrPixelFormat, TxrError> {
    let sz = chunk_data.len() as u32;
    if sz != 16 && sz < 28 {
        return Err(TxrError::InvalidPfrmSize(sz));
    }
    let mut rd = LeReader::new(chunk_data);
    let r = rd.read_u32()?;
    let g = rd.read_u32()?;
    let b = rd.read_u32()?;
    let a = rd.read_u32()?;
    let (m5, m6) = if sz >= 28 {
        let m5 = rd.read_u32()?;
        let m6 = rd.read_u32()?;
        let _m7 = rd.read_u32()?;
        (m5, m6)
    } else {
        (0, 0)
    };

    if b == 0x1F && g == 0x03E0 && r == 0x7C00 && a == 0 {
        Ok(TxrPixelFormat::Rgb555)
    } else if b == 0x1F && g == 0x07E0 && r == 0xF800 && a == 0 {
        Ok(TxrPixelFormat::Rgb565)
    } else if b == 0x0F && g == 0x00F0 && r == 0x0F00 && a == 0xF000 {
        Ok(TxrPixelFormat::Argb4444)
    } else if b == 0xFF && g == 0xFF00 && r == 0x00FF_0000 && a == 0 {
        Ok(TxrPixelFormat::Xrgb8888)
    } else if b == 0xFF && g == 0xFF00 && r == 0x00FF_0000 && a == 0xFF00_0000 {
        Ok(TxrPixelFormat::Argb8888)
    } else if m5 == 0xFF00 && m6 == 0x00FF {
        Ok(TxrPixelFormat::V8U8)
    } else {
        Err(TxrError::UnsupportedPfrm { r, g, b, a, m5, m6 })
    }
}

fn resolve_pixel_format(
    th: &TgaHeader,
    pfrm: Option<TxrPixelFormat>,
    bumpcoord: bool,
) -> Result<TxrPixelFormat, TxrError> {
    let fmt = if bumpcoord {
        TxrPixelFormat::V8U8
    } else if let Some(p) = pfrm {
        p
    } else {
        match (th.image_type, th.bpp) {
            (1 | 9, 8) => TxrPixelFormat::Index8,
            (2 | 10, 16) => TxrPixelFormat::Rgb555,
            (2 | 10, 24) => TxrPixelFormat::Xrgb8888,
            (2 | 10, 32) => TxrPixelFormat::Argb8888,
            _ => {
                return Err(TxrError::UnsupportedTgaType {
                    image_type: th.image_type,
                    bpp: th.bpp,
                });
            }
        }
    };

    let valid = match (th.image_type, th.bpp, fmt) {
        (1 | 9, 8, TxrPixelFormat::Index8) => th.cmap_type != 0,
        (
            2 | 10,
            16,
            TxrPixelFormat::Rgb565
            | TxrPixelFormat::Rgb555
            | TxrPixelFormat::Argb4444
            | TxrPixelFormat::V8U8,
        ) => true,
        (2 | 10, 24, TxrPixelFormat::Xrgb8888) => true,
        (2 | 10, 32, TxrPixelFormat::Xrgb8888 | TxrPixelFormat::Argb8888) => true,
        _ => false,
    };
    if !valid {
        return Err(TxrError::UnsupportedTgaType {
            image_type: th.image_type,
            bpp: th.bpp,
        });
    }
    Ok(fmt)
}

fn decode_base_pixels(
    rd: &mut LeReader<'_>,
    full_bytes: &[u8],
    pixel_end: Option<usize>,
    th: &TgaHeader,
    format: TxrPixelFormat,
    top_down: bool,
) -> Result<Vec<u8>, TxrError> {
    let w = th.width as usize;
    let h = th.height as usize;
    let src_bpp = (th.bpp / 8) as usize;
    let dst_bpp = format.bytes_per_pixel();
    let total_pixels = w
        .checked_mul(h)
        .ok_or(TxrError::InvalidMipChain("image pixel count overflow"))?;
    let src_row_bytes = w
        .checked_mul(src_bpp)
        .ok_or(TxrError::InvalidMipChain("row byte size overflow"))?;
    let total_src = src_row_bytes
        .checked_mul(h)
        .ok_or(TxrError::InvalidMipChain("image byte size overflow"))?;

    let rle_buf: Vec<u8>;
    let raw: &[u8] = if matches!(th.image_type, 9 | 10) {
        let start = rd.position();
        let end = pixel_end.unwrap_or(full_bytes.len()).min(full_bytes.len());
        let avail = end.saturating_sub(start);
        // Each TGA RLE packet takes at least `1 + src_bpp` bytes and emits at most 128 pixels.
        let min_bytes = total_pixels.div_ceil(128).saturating_mul(1 + src_bpp);
        if avail < min_bytes {
            return Err(TxrError::Wire(WireError::UnexpectedEof {
                expected: min_bytes,
                remaining: avail,
            }));
        }
        let mut rle_rd = LeReader::new(&full_bytes[start..end]);
        let mut decoded = Vec::with_capacity(total_src);
        let mut pixels_done = 0usize;
        while pixels_done < total_pixels {
            let hdr = rle_rd.read_u8()?;
            let count = usize::from(hdr & 0x7F) + 1;
            if count > total_pixels - pixels_done {
                return Err(TxrError::InvalidMipChain(
                    "RLE packet overflows image dimensions",
                ));
            }
            if (hdr & 0x80) != 0 {
                let px = rle_rd.read_bytes(src_bpp)?;
                for _ in 0..count {
                    decoded.extend_from_slice(px);
                }
            } else {
                let lit = rle_rd.read_bytes(count * src_bpp)?;
                decoded.extend_from_slice(lit);
            }
            pixels_done += count;
        }
        rle_buf = decoded;
        &rle_buf
    } else {
        rd.read_bytes(total_src)?
    };

    let dst_row_bytes = w * dst_bpp;
    let mut out = vec![0u8; dst_row_bytes * h];

    let cmap_first = th.cmap_first;
    let cmap_end = u32::from(th.cmap_first) + u32::from(th.cmap_len);

    for src_y in 0..h {
        let dst_y = if top_down { src_y } else { h - 1 - src_y };
        let s_row = &raw[src_y * src_row_bytes..(src_y + 1) * src_row_bytes];
        let d_row = &mut out[dst_y * dst_row_bytes..(dst_y + 1) * dst_row_bytes];

        if matches!(th.image_type, 1 | 9) {
            for &ci in s_row {
                if u32::from(ci) < u32::from(cmap_first) || u32::from(ci) >= cmap_end {
                    return Err(TxrError::ColorMapIndexOutOfRange {
                        index: ci,
                        first: cmap_first,
                        len: th.cmap_len,
                    });
                }
            }
            d_row.copy_from_slice(s_row);
        } else if src_bpp == 3 && dst_bpp == 4 {
            for x in 0..w {
                d_row[x * 4] = s_row[x * 3];
                d_row[x * 4 + 1] = s_row[x * 3 + 1];
                d_row[x * 4 + 2] = s_row[x * 3 + 2];
                d_row[x * 4 + 3] = 0;
            }
        } else {
            d_row.copy_from_slice(s_row);
        }
    }

    Ok(out)
}

fn decode_lvmp_mips(
    bytes: &[u8],
    th: &TgaHeader,
    format: TxrPixelFormat,
    lvmp: LvmpSection,
    mips: &mut Vec<TxrMipLevel>,
) -> Result<(), TxrError> {
    if lvmp.extra_mips as usize > MAX_MIP_LEVELS {
        return Err(TxrError::InvalidMipChain("LVMP mip count exceeds maximum"));
    }
    let src_bpp = lvmp.src_bpp as usize;
    let dst_bpp = format.bytes_per_pixel();
    let valid_bpp = matches!(
        (src_bpp, dst_bpp, format),
        (1, 1, TxrPixelFormat::Index8) | (2, 2, _) | (3, 4, TxrPixelFormat::Xrgb8888) | (4, 4, _)
    );
    if !valid_bpp {
        return Err(TxrError::InvalidMipChain(
            "LVMP bytes_per_pixel incompatible with texture format",
        ));
    }

    let mut rd = LeReader::new(&bytes[lvmp.data_range]);
    let cmap_first = th.cmap_first;
    let cmap_end = u32::from(th.cmap_first) + u32::from(th.cmap_len);

    for level in 1..=(lvmp.extra_mips as usize) {
        let mw = (u32::from(th.width) >> level).max(1);
        let mh = (u32::from(th.height) >> level).max(1);
        let px_count = (mw as usize) * (mh as usize);
        let raw = rd.read_bytes(px_count * src_bpp)?;
        let data = if format == TxrPixelFormat::Index8 {
            for &ci in raw {
                if u32::from(ci) < u32::from(cmap_first) || u32::from(ci) >= cmap_end {
                    return Err(TxrError::ColorMapIndexOutOfRange {
                        index: ci,
                        first: cmap_first,
                        len: th.cmap_len,
                    });
                }
            }
            raw.to_vec()
        } else if src_bpp == 3 && dst_bpp == 4 {
            let mut expanded = vec![0u8; px_count * 4];
            for i in 0..px_count {
                expanded[i * 4] = raw[i * 3];
                expanded[i * 4 + 1] = raw[i * 3 + 1];
                expanded[i * 4 + 2] = raw[i * 3 + 2];
            }
            expanded
        } else {
            raw.to_vec()
        };

        mips.push(TxrMipLevel {
            width: mw,
            height: mh,
            data,
        });
    }

    Ok(())
}

fn decode_lvls_mips(
    lvls_bytes: &[u8],
    th: &TgaHeader,
    format: TxrPixelFormat,
    mips: &mut Vec<TxrMipLevel>,
) -> Result<(), TxrError> {
    let mut pos = 0usize;
    let mut extra_levels: Option<usize> = None;
    let mut slots: Vec<Option<TxrMipLevel>> = Vec::new();
    let dst_bpp = format.bytes_per_pixel();
    let src_bpp = (th.bpp / 8) as usize;
    let cmap_first = th.cmap_first;
    let cmap_end = u32::from(th.cmap_first) + u32::from(th.cmap_len);

    while pos < lvls_bytes.len() {
        if lvls_bytes.len() - pos < ChunkHdr::WIRE_SIZE {
            return Err(TxrError::InvalidMipChain("truncated LVLS subchunk header"));
        }
        let mut cr = LeReader::new(&lvls_bytes[pos..]);
        let ch = ChunkHdr::decode_from(&mut cr)?;
        let len = ch.size as usize;
        let start = pos + ChunkHdr::WIRE_SIZE;
        if lvls_bytes.len() - start < len {
            return Err(TxrError::InvalidMipChain("truncated LVLS subchunk payload"));
        }
        let sub = &lvls_bytes[start..start + len];

        if &ch.tag == b"LVLH" {
            if len < 8 {
                return Err(TxrError::InvalidMipChain("LVLH chunk smaller than 8 bytes"));
            }
            let mut lr = LeReader::new(sub);
            let _unk = lr.read_u32()?;
            let n = lr.read_i32()?;
            if n < 0 || (n as usize) > MAX_MIP_LEVELS {
                return Err(TxrError::InvalidMipChain("invalid LVLH level count"));
            }
            extra_levels = Some(n as usize);
            slots = vec![None; n as usize];
        } else if &ch.tag == b"LEVL" {
            let max_lvls =
                extra_levels.ok_or(TxrError::InvalidMipChain("LEVL encountered before LVLH"))?;
            let mut lpos = 0usize;
            let mut cur_dims: Option<DimsChunk> = None;
            while lpos < sub.len() {
                if sub.len() - lpos < ChunkHdr::WIRE_SIZE {
                    return Err(TxrError::InvalidMipChain("truncated LEVL inner chunk"));
                }
                let mut ir = LeReader::new(&sub[lpos..]);
                let ich = ChunkHdr::decode_from(&mut ir)?;
                let ilen = ich.size as usize;
                let istart = lpos + ChunkHdr::WIRE_SIZE;
                if sub.len() - istart < ilen {
                    return Err(TxrError::InvalidMipChain("truncated LEVL inner payload"));
                }
                let inner = &sub[istart..istart + ilen];
                if &ich.tag == b"DIMS" {
                    if ilen < DimsChunk::WIRE_SIZE {
                        return Err(TxrError::InvalidMipChain("truncated DIMS chunk"));
                    }
                    let mut dr = LeReader::new(inner);
                    let dims = DimsChunk::decode_from(&mut dr)?;
                    if dims.level < 1
                        || (dims.level as usize) > max_lvls
                        || dims.width <= 0
                        || dims.height <= 0
                    {
                        return Err(TxrError::InvalidMipChain("out-of-range DIMS fields"));
                    }
                    cur_dims = Some(dims);
                } else if &ich.tag == b"DATA" {
                    let dims = cur_dims
                        .ok_or(TxrError::InvalidMipChain("DATA encountered before DIMS"))?;
                    let px_count = (dims.width as usize)
                        .checked_mul(dims.height as usize)
                        .ok_or(TxrError::InvalidMipChain("DIMS pixel count overflow"))?;
                    let need = px_count
                        .checked_mul(src_bpp)
                        .ok_or(TxrError::InvalidMipChain("DATA byte count overflow"))?;
                    if inner.len() < need {
                        return Err(TxrError::InvalidMipChain("truncated DATA mip bytes"));
                    }
                    let raw = &inner[..need];
                    let data = if format == TxrPixelFormat::Index8 {
                        for &ci in raw {
                            if u32::from(ci) < u32::from(cmap_first) || u32::from(ci) >= cmap_end {
                                return Err(TxrError::ColorMapIndexOutOfRange {
                                    index: ci,
                                    first: cmap_first,
                                    len: th.cmap_len,
                                });
                            }
                        }
                        raw.to_vec()
                    } else if src_bpp == 3 && dst_bpp == 4 {
                        let mut expanded = vec![0u8; px_count * 4];
                        for i in 0..px_count {
                            expanded[i * 4] = raw[i * 3];
                            expanded[i * 4 + 1] = raw[i * 3 + 1];
                            expanded[i * 4 + 2] = raw[i * 3 + 2];
                        }
                        expanded
                    } else {
                        raw.to_vec()
                    };
                    slots[(dims.level as usize) - 1] = Some(TxrMipLevel {
                        width: dims.width as u32,
                        height: dims.height as u32,
                        data,
                    });
                }
                let ipadded = (ilen + 3) & !3;
                lpos = istart.saturating_add(ipadded).min(sub.len());
            }
        }

        let padded = (len + 3) & !3;
        pos = start.saturating_add(padded).min(lvls_bytes.len());
    }

    for slot in slots {
        let mip = slot.ok_or(TxrError::InvalidMipChain("missing LEVL mip slot"))?;
        mips.push(mip);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::LeWriter;

    #[allow(clippy::too_many_arguments)]
    fn make_tga_header(
        id_len: u8,
        cmap_type: u8,
        image_type: u8,
        cmap_len: u16,
        cmap_bits: u8,
        width: u16,
        height: u16,
        bpp: u8,
        descriptor: u8,
    ) -> Vec<u8> {
        let th = TgaHeader {
            id_len,
            cmap_type,
            image_type,
            cmap_first: 0,
            cmap_len,
            cmap_bits,
            x_origin: 0,
            y_origin: 0,
            width,
            height,
            bpp,
            descriptor,
        };
        let mut w = LeWriter::new();
        th.encode_to(&mut w);
        w.into_vec()
    }

    #[test]
    fn decode_plain_16b_rgb555_24b_xrgb_and_index8_bottom_up() {
        // 1. Plain 16-bit TGA without PFRM defaults to Rgb555; bottom-up (descriptor = 0) flips rows.
        let mut b16 = make_tga_header(0, 0, 2, 0, 0, 1, 2, 16, 0);
        b16.extend_from_slice(&0x7C00u16.to_le_bytes()); // bottom row -> red
        b16.extend_from_slice(&0x001Fu16.to_le_bytes()); // top row -> blue
        let img16 = parse_txr(&b16, false).expect("plain 16b");
        assert_eq!(img16.format, TxrPixelFormat::Rgb555);
        let rgba16 = img16.to_rgba8(None, false).expect("rgba16");
        assert_eq!(&rgba16[0..4], &[0, 0, 255, 255]); // flipped top row
        assert_eq!(&rgba16[4..8], &[255, 0, 0, 255]); // flipped bottom row

        // 2. Plain 24-bit BGR TGA maps to opaque Xrgb8888 (alpha = 255).
        let mut b24 = make_tga_header(0, 0, 2, 0, 0, 1, 1, 24, 0x20);
        b24.extend_from_slice(&[10, 20, 30]); // B=10, G=20, R=30
        let img24 = parse_txr(&b24, false).expect("plain 24b");
        assert_eq!(img24.format, TxrPixelFormat::Xrgb8888);
        assert_eq!(img24.to_rgba8(None, false).unwrap(), vec![30, 20, 10, 255]);

        // 3. Type-1 Index8 with BGR24 colormap + RGB565 `"ttx"` colorkey & 2-pass dilation.
        let mut b8 = make_tga_header(0, 1, 1, 2, 24, 2, 1, 8, 0x20);
        b8.extend_from_slice(&[0, 0, 0, 0, 255, 0]); // entry 0 = black, entry 1 = green (BGR)
        b8.extend_from_slice(&[0, 1]);
        let img8 = parse_txr(&b8, false).expect("index8");
        let rgba8 = img8.to_rgba8(Some(0x0000), false).expect("keyed index8");
        assert_eq!(&rgba8[0..4], &[0, 0, 0, 0]);
        assert_eq!(&rgba8[4..8], &[0, 255, 0, 255]);
    }

    #[test]
    fn decode_loff_lvmp_before_pfrm_lvls_v8u8_and_argb4444_colorkey_passthrough() {
        // LVMP -> PFRM (RGB565) -> ENDR order matching all 281 retail mipmapped .txr files.
        let mut buf = make_tga_header(12, 0, 2, 0, 0, 2, 2, 16, 0x20);
        let loff_pos = 18u32 + 12 + 8; // header + 12B ID + 2x2x2B base pixels
        buf.extend_from_slice(b"LOFF");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&loff_pos.to_le_bytes());
        for _ in 0..4 {
            buf.extend_from_slice(&0xF800u16.to_le_bytes());
        }
        assert_eq!(buf.len(), loff_pos as usize);
        // LVMP: 1 extra mip (1x1 = 2 bytes -> 18 bytes payload, padded to 20)
        buf.extend_from_slice(b"LVMP");
        buf.extend_from_slice(&18u32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes()); // extra_mips = 1
        buf.extend_from_slice(&1u32.to_le_bytes()); // side = 1
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes()); // bpp = 2
        buf.extend_from_slice(&0x07E0u16.to_le_bytes()); // 1x1 mip = green
        buf.extend_from_slice(&[0, 0]); // 4-byte pad
        // PFRM (16B RGB565)
        buf.extend_from_slice(b"PFRM");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&0xF800u32.to_le_bytes());
        buf.extend_from_slice(&0x07E0u32.to_le_bytes());
        buf.extend_from_slice(&0x001Fu32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(b"ENDR\x00\x00\x00\x00");

        let img = parse_txr(&buf, false).expect("lvmp before pfrm");
        assert_eq!(img.format, TxrPixelFormat::Rgb565);
        assert_eq!(img.mips.len(), 2);
        assert_eq!(
            img.to_rgba8_mip(1, None, false).unwrap(),
            vec![0, 255, 0, 255]
        );

        // ARGB4444 ignores color_key_rgb565 (`0x0000`) when texel has explicit alpha 0xF000 (opaque black)
        // and dilates RGB into adjacent alpha=0 texels.
        let mut b4444 = make_tga_header(12, 0, 2, 0, 0, 2, 2, 16, 0x20);
        let loff4 = 18u32 + 12 + 8;
        b4444.extend_from_slice(b"LOFF\x04\x00\x00\x00");
        b4444.extend_from_slice(&loff4.to_le_bytes());
        b4444.extend_from_slice(&0xF000u16.to_le_bytes()); // opaque black
        b4444.extend_from_slice(&0xFF00u16.to_le_bytes()); // opaque red
        b4444.extend_from_slice(&0x0000u16.to_le_bytes()); // transparent
        b4444.extend_from_slice(&0x0000u16.to_le_bytes()); // transparent
        b4444.extend_from_slice(b"PFRM");
        b4444.extend_from_slice(&16u32.to_le_bytes());
        b4444.extend_from_slice(&0x0F00u32.to_le_bytes());
        b4444.extend_from_slice(&0x00F0u32.to_le_bytes());
        b4444.extend_from_slice(&0x000Fu32.to_le_bytes());
        b4444.extend_from_slice(&0xF000u32.to_le_bytes());
        b4444.extend_from_slice(b"ENDR\x00\x00\x00\x00");
        let img4 = parse_txr(&b4444, false).expect("argb4444");
        let rgba4 = img4.to_rgba8(Some(0x0000), true).expect("rgba4");
        assert_eq!(&rgba4[0..4], &[0, 0, 0, 255]); // opaque black kept!
        assert_eq!(rgba4[15], 0); // transparent alpha preserved
        assert!(rgba4[12] > 0); // red bled into transparent neighbor

        // V8U8 via 28B PFRM (`m5 = 0xFF00, m6 = 0x00FF`)
        let mut bv = make_tga_header(12, 0, 2, 0, 0, 1, 1, 16, 0x20);
        let loffv = 18u32 + 12 + 2;
        bv.extend_from_slice(b"LOFF\x04\x00\x00\x00");
        bv.extend_from_slice(&loffv.to_le_bytes());
        bv.extend_from_slice(&[(-10i8) as u8, 20u8]);
        bv.extend_from_slice(b"PFRM");
        bv.extend_from_slice(&28u32.to_le_bytes());
        for v in [0u32, 0, 0, 0, 0xFF00, 0x00FF, 0] {
            bv.extend_from_slice(&v.to_le_bytes());
        }
        bv.extend_from_slice(b"ENDR\x00\x00\x00\x00");
        let imgv = parse_txr(&bv, false).expect("v8u8");
        assert_eq!(imgv.format, TxrPixelFormat::V8U8);
        assert_eq!(
            imgv.to_rgba8(Some(0), true).unwrap(),
            vec![118, 148, 0x80, 0xFF]
        );

        // LVLS -> LVLH (8B) -> LEVL (DIMS + DATA)
        let mut bl = make_tga_header(12, 0, 2, 0, 0, 2, 2, 16, 0x20);
        let loffl = 18u32 + 12 + 8;
        bl.extend_from_slice(b"LOFF\x04\x00\x00\x00");
        bl.extend_from_slice(&loffl.to_le_bytes());
        bl.extend_from_slice(&[0u8; 8]);
        let mut levl = Vec::new();
        levl.extend_from_slice(b"DIMS\x0C\x00\x00\x00");
        levl.extend_from_slice(&1i32.to_le_bytes());
        levl.extend_from_slice(&1i32.to_le_bytes());
        levl.extend_from_slice(&1i32.to_le_bytes());
        levl.extend_from_slice(b"DATA\x02\x00\x00\x00\x1F\x00\x00\x00");
        let mut lvls = Vec::new();
        lvls.extend_from_slice(b"LVLH\x08\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00");
        lvls.extend_from_slice(b"LEVL");
        lvls.extend_from_slice(&(levl.len() as u32).to_le_bytes());
        lvls.extend_from_slice(&levl);
        bl.extend_from_slice(b"LVLS");
        bl.extend_from_slice(&(lvls.len() as u32).to_le_bytes());
        bl.extend_from_slice(&lvls);
        bl.extend_from_slice(b"ENDR\x00\x00\x00\x00");
        let imgl = parse_txr(&bl, false).expect("lvls");
        assert_eq!(imgl.mips.len(), 2);
        assert_eq!(imgl.mips[1].width, 1);
    }

    #[test]
    fn reject_invalid_pfrm_argb1555_and_truncated_inputs() {
        // ARGB1555 (`a = 0x8000`) and 20-byte PFRM must be rejected.
        let mut b_bad = make_tga_header(12, 0, 2, 0, 0, 1, 1, 16, 0x20);
        let loff = 18u32 + 12 + 2;
        b_bad.extend_from_slice(b"LOFF\x04\x00\x00\x00");
        b_bad.extend_from_slice(&loff.to_le_bytes());
        b_bad.extend_from_slice(&[0, 0]);
        b_bad.extend_from_slice(b"PFRM\x10\x00\x00\x00");
        for v in [0x7C00u32, 0x03E0, 0x001F, 0x8000] {
            b_bad.extend_from_slice(&v.to_le_bytes());
        }
        assert!(matches!(
            parse_txr(&b_bad, false),
            Err(TxrError::UnsupportedPfrm { .. })
        ));

        let mut b_sz20 = make_tga_header(12, 0, 2, 0, 0, 1, 1, 16, 0x20);
        b_sz20.extend_from_slice(b"LOFF\x04\x00\x00\x00");
        b_sz20.extend_from_slice(&loff.to_le_bytes());
        b_sz20.extend_from_slice(&[0, 0]);
        b_sz20.extend_from_slice(b"PFRM\x14\x00\x00\x00");
        b_sz20.extend_from_slice(&[0u8; 20]);
        assert!(matches!(
            parse_txr(&b_sz20, false),
            Err(TxrError::InvalidPfrmSize(20))
        ));

        // Regression (`ponytail-review`): `Rgb555` non-black RGB565 `"ttx"` colorkeys (`0xF800` red -> `0x7C00`)
        // and defensive `to_rgba8_mip` bounds check on mutated `pub` fields.
        let mut b555 = make_tga_header(0, 0, 2, 0, 0, 2, 1, 16, 0x20);
        b555.extend_from_slice(&0x7C00u16.to_le_bytes()); // red in RGB555
        b555.extend_from_slice(&0x001Fu16.to_le_bytes()); // blue in RGB555
        let mut img555 = parse_txr(&b555, false).expect("rgb555");
        assert_eq!(img555.format, TxrPixelFormat::Rgb555);
        let rgba555 = img555
            .to_rgba8_mip(0, Some(0xF800), false)
            .expect("rgba555");
        assert_eq!(rgba555[3], 0);
        assert_eq!(rgba555[7], 255);

        img555.mips[0].data.truncate(1);
        assert!(matches!(
            img555.to_rgba8_mip(0, None, false),
            Err(TxrError::InvalidMipChain(_))
        ));
    }

    #[test]
    fn rle_tga_24bit_32bit_paletted_non_square_and_error_bounds() {
        // 3x2 non-square 32-bit bottom-up RLE TGA with trailing 26-byte TGA 2.0 footer.
        let mut rle32 = make_tga_header(0, 0, 10, 0, 0, 3, 2, 32, 0x08); // bottom-up
        // Run of 3 pixels for bottom row (src_y=0 -> dst_y=1): [B=10, G=20, R=30, A=255]
        rle32.push(0x80 | 2);
        rle32.extend_from_slice(&[10, 20, 30, 255]);
        // Raw packet of 3 pixels for top row (src_y=1 -> dst_y=0)
        rle32.push(2);
        rle32.extend_from_slice(&[1, 2, 3, 128, 4, 5, 6, 200, 7, 8, 9, 0]);
        // Trailing TGA 2.0 footer must be ignored once 3*2 pixels are decoded.
        rle32.extend_from_slice(&[0u8; 8]);
        rle32.extend_from_slice(b"TRUEVISION-XFILE.\0");

        assert_eq!(
            probe_txr_meta(&rle32, false).unwrap(),
            (TxrPixelFormat::Argb8888, 1)
        );
        let img32 = parse_txr(&rle32, false).expect("decode RLE 32-bit");
        assert_eq!((img32.width, img32.height), (3, 2));
        assert_eq!(img32.format, TxrPixelFormat::Argb8888);
        let rgba32 = img32.to_rgba8(None, false).unwrap();
        // Top row (dst_y=0) is literal packet [3,2,1,128], [6,5,4,200], [9,8,7,0]
        assert_eq!(&rgba32[0..12], &[3, 2, 1, 128, 6, 5, 4, 200, 9, 8, 7, 0]);
        // Bottom row (dst_y=1) is repeated [30,20,10,255]
        assert_eq!(
            &rgba32[12..24],
            &[30, 20, 10, 255, 30, 20, 10, 255, 30, 20, 10, 255]
        );

        // 24-bit top-down non-square 4x1 RLE TGA with PFRM 888 and LOFF cap.
        let mut rle24 = make_tga_header(12, 0, 10, 0, 0, 4, 1, 24, 0x20);
        let rle_payload = [0x80 | 3, 0x00, 0x00, 0xFF]; // 4 red pixels in BGR
        let loff = (18 + 12 + rle_payload.len()) as u32;
        rle24.extend_from_slice(b"LOFF\x04\x00\x00\x00");
        rle24.extend_from_slice(&loff.to_le_bytes());
        rle24.extend_from_slice(&rle_payload);
        rle24.extend_from_slice(b"PFRM\x10\x00\x00\x00");
        for m in [0x00FF_0000u32, 0x0000_FF00, 0x0000_00FF, 0] {
            rle24.extend_from_slice(&m.to_le_bytes());
        }
        rle24.extend_from_slice(b"ENDR\x00\x00\x00\x00");
        assert_eq!(
            probe_txr_meta(&rle24, false).unwrap(),
            (TxrPixelFormat::Xrgb8888, 1)
        );
        let img24 = parse_txr(&rle24, false).expect("decode RLE 24-bit with LOFF");
        assert_eq!(img24.to_rgba8(None, false).unwrap()[0..4], [255, 0, 0, 255]);

        // Valid RLE paletted (image_type=9) and 16-bit truecolor (image_type=10) match uncompressed.
        let mut rle_pal = make_tga_header(0, 1, 9, 2, 24, 3, 1, 8, 0x20);
        rle_pal.extend_from_slice(&[0x10, 0x20, 0x30, 0xAA, 0xBB, 0xCC]); // 2 BGR24 palette entries
        rle_pal.extend_from_slice(&[0x80 | 1, 0, 0x00, 1]); // [0, 0, 1]
        let img_pal = parse_txr(&rle_pal, false).expect("valid RLE paletted");
        assert_eq!(img_pal.format, TxrPixelFormat::Index8);
        assert_eq!(
            img_pal.to_rgba8(None, false).unwrap(),
            vec![
                0x30, 0x20, 0x10, 255, 0x30, 0x20, 0x10, 255, 0xCC, 0xBB, 0xAA, 255
            ]
        );

        let mut rle16 = make_tga_header(0, 0, 10, 0, 0, 2, 1, 16, 0x20);
        rle16.push(0x80 | 1);
        rle16.extend_from_slice(&0x7C00u16.to_le_bytes()); // 2 red RGB555 pixels
        let img16 = parse_txr(&rle16, false).expect("valid RLE 16-bit");
        assert_eq!(img16.format, TxrPixelFormat::Rgb555);
        assert_eq!(
            img16.to_rgba8(None, false).unwrap(),
            vec![255, 0, 0, 255, 255, 0, 0, 255]
        );

        // Giant-header RLE TGA rejects on dimension cap; valid max-dim truncated RLE rejects before allocating.
        let giant_rle = make_tga_header(0, 0, 10, 0, 0, u16::MAX, u16::MAX, 32, 0x20);
        assert!(matches!(
            parse_txr(&giant_rle, false),
            Err(TxrError::DimensionsTooLarge { .. })
        ));
        let max_dim_trunc_rle =
            make_tga_header(0, 0, 10, 0, 0, MAX_IMAGE_DIM, MAX_IMAGE_DIM, 32, 0x20);
        assert!(matches!(
            parse_txr(&max_dim_trunc_rle, false),
            Err(TxrError::Wire(WireError::UnexpectedEof { .. }))
        ));

        // Malformed LOFF pointing inside header/ID before pixels must still cap RLE read to empty.
        let mut early_loff = make_tga_header(24, 0, 10, 0, 0, 2, 1, 24, 0x20);
        early_loff.extend_from_slice(b"LOFF\x04\x00\x00\x00");
        early_loff.extend_from_slice(&30u32.to_le_bytes()); // points inside id_bytes at ENDR
        early_loff.extend_from_slice(b"ENDR\x00\x00\x00\x00\x00\x00\x00\x00");
        early_loff.extend_from_slice(&[0x80 | 1, 1, 2, 3]);
        assert!(matches!(
            parse_txr(&early_loff, false),
            Err(TxrError::Wire(WireError::UnexpectedEof { .. }))
        ));

        // RLE paletted (image_type=9) validates colormap bounds and probe_txr_meta rejects cmap_type=0.
        let bad_pal_hdr = make_tga_header(0, 0, 9, 0, 0, 2, 1, 8, 0x20);
        assert!(matches!(
            probe_txr_meta(&bad_pal_hdr, false),
            Err(TxrError::UnsupportedTgaType {
                image_type: 9,
                bpp: 8
            })
        ));
        let mut rle_pal_oob = make_tga_header(0, 1, 9, 2, 24, 2, 1, 8, 0x20);
        rle_pal_oob.extend_from_slice(&[0, 0, 0, 255, 255, 255]);
        rle_pal_oob.extend_from_slice(&[0x80 | 1, 5]); // index 5 out of [0..2)
        assert!(matches!(
            parse_txr(&rle_pal_oob, false),
            Err(TxrError::ColorMapIndexOutOfRange { index: 5, .. })
        ));

        // Overflowing RLE run count rejected cleanly.
        let mut rle_over = make_tga_header(0, 0, 10, 0, 0, 2, 1, 24, 0x20);
        rle_over.extend_from_slice(&[0x80 | 5, 1, 2, 3]); // 6 pixels > 2*1
        assert!(matches!(
            parse_txr(&rle_over, false),
            Err(TxrError::InvalidMipChain(_))
        ));

        // Truncated RLE stream capped before LOFF tail chunk must fail rather than reading PFRM as pixels.
        let mut rle_trunc_loff = make_tga_header(12, 0, 10, 0, 0, 4, 1, 24, 0x20);
        let trunc_payload = [0x80 | 1, 1, 2, 3]; // only 2 of 4 pixels before LOFF
        let loff2 = (18 + 12 + trunc_payload.len()) as u32;
        rle_trunc_loff.extend_from_slice(b"LOFF\x04\x00\x00\x00");
        rle_trunc_loff.extend_from_slice(&loff2.to_le_bytes());
        rle_trunc_loff.extend_from_slice(&trunc_payload);
        rle_trunc_loff.extend_from_slice(b"PFRM\x10\x00\x00\x00");
        for m in [0x00FF_0000u32, 0x0000_FF00, 0x0000_00FF, 0] {
            rle_trunc_loff.extend_from_slice(&m.to_le_bytes());
        }
        assert!(matches!(
            parse_txr(&rle_trunc_loff, false),
            Err(TxrError::Wire(_))
        ));
    }

    #[test]
    fn rejects_truncated_loff_tail_extreme_lvmp_and_oversized_dimensions() {
        // 5-, 6-, and 7-byte LOFF tails must return TruncatedChunk without panicking.
        for tail_len in [5usize, 6, 7] {
            let mut raw = make_tga_header(12, 0, 2, 0, 0, 1, 1, 24, 0x20);
            let loff_off = (18 + 12 + 3) as u32;
            raw.extend_from_slice(b"LOFF\x04\x00\x00\x00");
            raw.extend_from_slice(&loff_off.to_le_bytes());
            raw.extend_from_slice(&[0x11, 0x22, 0x33]); // 1x1 24-bit pixel
            raw.extend_from_slice(&b"PFRM\x01\x02\x03"[..tail_len]);
            assert!(matches!(
                parse_txr(&raw, false),
                Err(TxrError::TruncatedChunk {
                    tag,
                    available,
                    ..
                }) if tag == *b"PFRM" && available == tail_len
            ));
        }

        // LVMP extra == u32::MAX must saturate cleanly in probe_txr_meta.
        let mut lvmp_max = make_tga_header(12, 0, 2, 0, 0, 2, 2, 24, 0x20);
        let loff_off = (18 + 12 + 12) as u32;
        lvmp_max.extend_from_slice(b"LOFF\x04\x00\x00\x00");
        lvmp_max.extend_from_slice(&loff_off.to_le_bytes());
        lvmp_max.resize(lvmp_max.len() + 12, 0);
        lvmp_max.extend_from_slice(b"LVMP\x04\x00\x00\x00");
        lvmp_max.extend_from_slice(&u32::MAX.to_le_bytes());
        let (_, mips) = probe_txr_meta(&lvmp_max, false).unwrap();
        assert_eq!(mips, MAX_MIP_LEVELS as u32);

        // Oversized dimensions (> 16384) fail closed in both parse_txr and probe_txr_meta.
        let big = make_tga_header(0, 0, 10, 0, 0, MAX_IMAGE_DIM + 1, 1, 24, 0x20);
        assert!(matches!(
            parse_txr(&big, false),
            Err(TxrError::DimensionsTooLarge { .. })
        ));
        assert!(matches!(
            probe_txr_meta(&big, false),
            Err(TxrError::DimensionsTooLarge { .. })
        ));
    }

    #[test]
    fn dilate_transparent_edges_pass1_never_samples_unwritten_pass1_pixels() {
        // 4x2 image: left two columns transparent black, right two columns opaque white.
        // Pass 0 fills x=1 with white; pass 1 fills x=0 with white without polluting x=0's
        // neighbors with stale black from `rgba` while writing into `scratch`.
        let mut rgba = vec![0u8; 4 * 2 * 4];
        for y in 0..2 {
            for x in 2..4 {
                let off = (y * 4 + x) * 4;
                rgba[off..off + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
        dilate_transparent_edges_rgba8(&mut rgba, 4, 2);
        for y in 0..2 {
            for x in 0..2 {
                let off = (y * 4 + x) * 4;
                assert_eq!(
                    &rgba[off..off + 4],
                    &[255, 255, 255, 0],
                    "transparent texel ({x},{y}) must bleed pure white with alpha 0"
                );
            }
        }
    }
}
