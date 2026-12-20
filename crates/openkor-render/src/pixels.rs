//! Pure CPU pixel-format conversion, edge dilation, mipmap generation, and readback packing.

use std::sync::OnceLock;

use crate::types::{PixelFormat, ReadbackFormat, RenderError, ScissorRect};

/// Exact IEC 61966-2-1 sRGB EOTF (`[0, 1]` -> linear `[0, 1]`).
#[inline]
#[must_use]
pub fn srgb_to_linear_f32(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

/// Exact IEC 61966-2-1 sRGB OETF (linear `[0, 1]` -> sRGB `[0, 1]`).
#[inline]
#[must_use]
pub fn linear_to_srgb_f32(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

/// Converts an `[r, g, b, a]` color from sRGB RGB + linear alpha to linear RGBA.
#[inline]
#[must_use]
pub fn srgb_rgba_to_linear(rgba: [f32; 4]) -> [f32; 4] {
    [
        srgb_to_linear_f32(rgba[0]),
        srgb_to_linear_f32(rgba[1]),
        srgb_to_linear_f32(rgba[2]),
        rgba[3],
    ]
}

fn srgb_u8_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0.0f32; 256];
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = srgb_to_linear_f32(i as f32 * (1.0 / 255.0));
        }
        table
    })
}

fn linear_to_srgb_u8_lut() -> &'static [u8; 4096] {
    static LUT: OnceLock<[u8; 4096]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0u8; 4096];
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = linear_to_srgb_u8(i as f32 * (1.0 / 4095.0));
        }
        table
    })
}

/// Fast LUT-backed linear `[0, 1]` -> sRGB `u8` encoder for CPU mipmap generation.
#[inline]
fn linear_to_srgb_u8_fast(c: f32, enc_lut: &[u8; 4096]) -> u8 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.003_130_8 {
        (x * (12.92 * 255.0) + 0.5) as u8
    } else {
        enc_lut[(x * 4095.0 + 0.5) as usize]
    }
}

/// Quantizes a linear `[0, 1]` channel to an sRGB `u8` (`0..=255`).
#[inline]
#[must_use]
pub fn linear_to_srgb_u8(c: f32) -> u8 {
    (linear_to_srgb_f32(c) * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// Maximum valid mip levels for a `width x height` 2D texture (`>= 1`).
#[inline]
pub const fn max_mip_levels(width: u32, height: u32) -> u32 {
    let max_dim = if width > height { width } else { height };
    if max_dim == 0 {
        0
    } else {
        32 - max_dim.leading_zeros()
    }
}

/// Expected mip dimensions at `level` (`0` = base).
#[inline]
pub const fn mip_dimensions(base_w: u32, base_h: u32, level: u32) -> (u32, u32) {
    let w = match base_w.checked_shr(level) {
        Some(v) if v > 0 => v,
        _ => 1,
    };
    let h = match base_h.checked_shr(level) {
        Some(v) if v > 0 => v,
        _ => 1,
    };
    (w, h)
}

/// Unpacks a D3D7 ARGB `0xAARRGGBB` color into normalized `[r, g, b, a]`.
#[inline]
pub fn unpack_d3d_argb(c: u32) -> [f32; 4] {
    [
        ((c >> 16) & 0xFF) as f32 * (1.0 / 255.0),
        ((c >> 8) & 0xFF) as f32 * (1.0 / 255.0),
        (c & 0xFF) as f32 * (1.0 / 255.0),
        ((c >> 24) & 0xFF) as f32 * (1.0 / 255.0),
    ]
}

/// Converts a single pixel row/image from a retail D3D7 `PixelFormat` into tightly packed `RGBA8`.
///
/// Validates `width > 0`, `height > 0`, `src_pitch >= width * bpp`, and sufficient slice length.
/// Applies source color-key zeroing when `color_key` is `Some(key)` (except `V8U8`, matching
/// `d3d7_hal.cpp`), and runs 2-pass opaque-RGB transparent-edge dilation when `dilate_edges` is
/// requested.
#[allow(clippy::too_many_arguments)]
pub fn convert_surface_to_rgba8(
    src: &[u8],
    width: u32,
    height: u32,
    src_pitch: usize,
    format: PixelFormat,
    color_key: Option<u32>,
    palette: Option<&[[u8; 4]; 256]>,
    dilate_edges: bool,
) -> Result<Vec<u8>, RenderError> {
    if width == 0 || height == 0 {
        return Err(RenderError::InvalidInput(
            "surface dimensions must be non-zero".into(),
        ));
    }
    let w = width as usize;
    let h = height as usize;
    let bpp = format.bytes_per_pixel();
    let row_bytes = w
        .checked_mul(bpp)
        .ok_or_else(|| RenderError::InvalidInput("row byte size overflow".into()))?;
    if src_pitch < row_bytes {
        return Err(RenderError::InvalidInput(format!(
            "src_pitch ({src_pitch}) < width * bpp ({row_bytes})"
        )));
    }
    let min_src_bytes = src_pitch
        .checked_mul(h - 1)
        .and_then(|v| v.checked_add(row_bytes))
        .ok_or_else(|| RenderError::InvalidInput("source slice size overflow".into()))?;
    if src.len() < min_src_bytes {
        return Err(RenderError::InvalidInput(format!(
            "source buffer too small: {} < {}",
            src.len(),
            min_src_bytes
        )));
    }

    let pixel_count = w
        .checked_mul(h)
        .ok_or_else(|| RenderError::InvalidInput("pixel count overflow".into()))?;
    let out_bytes = pixel_count
        .checked_mul(4)
        .ok_or_else(|| RenderError::InvalidInput("output byte size overflow".into()))?;
    let mut out = vec![0u8; out_bytes];

    for y in 0..h {
        let s_row = &src[y * src_pitch..y * src_pitch + row_bytes];
        let d_row = &mut out[y * w * 4..(y + 1) * w * 4];

        match format {
            PixelFormat::Index8 => {
                let key = color_key.map(|k| (k & 0xFF) as u8);
                for x in 0..w {
                    let idx = s_row[x];
                    let px = if key == Some(idx) {
                        [0, 0, 0, 0]
                    } else if let Some(pal) = palette {
                        pal[idx as usize]
                    } else {
                        [0, 0, 0, 255]
                    };
                    d_row[x * 4..x * 4 + 4].copy_from_slice(&px);
                }
            }

            PixelFormat::Rgb555 => {
                let key = color_key.map(|k| (k & 0x7FFF) as u16);
                for x in 0..w {
                    let p = u16::from_le_bytes([s_row[x * 2], s_row[x * 2 + 1]]);
                    let px = if key == Some(p & 0x7FFF) {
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
                    d_row[x * 4..x * 4 + 4].copy_from_slice(&px);
                }
            }

            PixelFormat::Argb1555 => {
                let key = color_key.map(|k| k as u16);
                for x in 0..w {
                    let p = u16::from_le_bytes([s_row[x * 2], s_row[x * 2 + 1]]);
                    let px = if key == Some(p) {
                        [0, 0, 0, 0]
                    } else {
                        let a = if (p & 0x8000) != 0 { 255 } else { 0 };
                        let r5 = ((p >> 10) & 0x1F) as u8;
                        let g5 = ((p >> 5) & 0x1F) as u8;
                        let b5 = (p & 0x1F) as u8;
                        [
                            (r5 << 3) | (r5 >> 2),
                            (g5 << 3) | (g5 >> 2),
                            (b5 << 3) | (b5 >> 2),
                            a,
                        ]
                    };
                    d_row[x * 4..x * 4 + 4].copy_from_slice(&px);
                }
            }

            PixelFormat::Argb4444 => {
                let key = color_key.map(|k| k as u16);
                for x in 0..w {
                    let p = u16::from_le_bytes([s_row[x * 2], s_row[x * 2 + 1]]);
                    let px = if key == Some(p) {
                        [0, 0, 0, 0]
                    } else {
                        let a = ((p >> 12) & 0x0F) as u8;
                        let r = ((p >> 8) & 0x0F) as u8;
                        let g = ((p >> 4) & 0x0F) as u8;
                        let b = (p & 0x0F) as u8;
                        [r | (r << 4), g | (g << 4), b | (b << 4), a | (a << 4)]
                    };
                    d_row[x * 4..x * 4 + 4].copy_from_slice(&px);
                }
            }

            PixelFormat::V8U8 => {
                // V8U8 stores signed 8-bit bump deltas (du, dv); ignores color key.
                for x in 0..w {
                    let du = s_row[x * 2] as i8;
                    let dv = s_row[x * 2 + 1] as i8;
                    let r = (i16::from(du) + 128) as u8;
                    let g = (i16::from(dv) + 128) as u8;
                    d_row[x * 4..x * 4 + 4].copy_from_slice(&[r, g, 0x80, 0xFF]);
                }
            }

            PixelFormat::Xrgb8888 | PixelFormat::Argb8888 => {
                let keep_alpha = matches!(format, PixelFormat::Argb8888);
                let key = color_key.map(|k| k & 0x00FF_FFFF);
                for x in 0..w {
                    let p = u32::from_le_bytes([
                        s_row[x * 4],
                        s_row[x * 4 + 1],
                        s_row[x * 4 + 2],
                        s_row[x * 4 + 3],
                    ]);
                    let px = if key == Some(p & 0x00FF_FFFF) {
                        [0, 0, 0, 0]
                    } else {
                        let a = if keep_alpha {
                            ((p >> 24) & 0xFF) as u8
                        } else {
                            255
                        };
                        let r = ((p >> 16) & 0xFF) as u8;
                        let g = ((p >> 8) & 0xFF) as u8;
                        let b = (p & 0xFF) as u8;
                        [r, g, b, a]
                    };
                    d_row[x * 4..x * 4 + 4].copy_from_slice(&px);
                }
            }

            PixelFormat::Rgba8 => {
                if let Some(k) = color_key {
                    let key_rgb = k & 0x00FF_FFFF;
                    for x in 0..w {
                        let r = s_row[x * 4];
                        let g = s_row[x * 4 + 1];
                        let b = s_row[x * 4 + 2];
                        let a = s_row[x * 4 + 3];
                        let packed_rgb = (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b);
                        let px = if packed_rgb == key_rgb {
                            [0, 0, 0, 0]
                        } else {
                            [r, g, b, a]
                        };
                        d_row[x * 4..x * 4 + 4].copy_from_slice(&px);
                    }
                } else {
                    d_row.copy_from_slice(s_row);
                }
            }

            PixelFormat::Rgb565 => {
                let key = color_key.map(|k| k as u16);
                for x in 0..w {
                    let p = u16::from_le_bytes([s_row[x * 2], s_row[x * 2 + 1]]);
                    let px = if key == Some(p) {
                        [0, 0, 0, 0]
                    } else {
                        let r5 = ((p >> 11) & 0x1F) as u8;
                        let g6 = ((p >> 5) & 0x3F) as u8;
                        let b5 = (p & 0x1F) as u8;
                        [
                            (r5 << 3) | (r5 >> 2),
                            (g6 << 2) | (g6 >> 4),
                            (b5 << 3) | (b5 >> 2),
                            255,
                        ]
                    };
                    d_row[x * 4..x * 4 + 4].copy_from_slice(&px);
                }
            }
        }
    }

    if dilate_edges && (color_key.is_some() || format.has_alpha_channel()) {
        openkor_formats::txr::dilate_transparent_edges_rgba8(&mut out, width, height);
    }

    Ok(out)
}

/// Generates a deterministic 2x2 box-filter RGBA8 mipmap chain starting from level 0.
pub fn generate_rgba8_mipmaps(base: &[u8], width: u32, height: u32) -> Vec<(u32, u32, Vec<u8>)> {
    let levels = max_mip_levels(width, height);
    if levels == 0 || base.len() < (width as usize) * (height as usize) * 4 {
        return Vec::new();
    }

    let mut chain = Vec::with_capacity(levels as usize);
    let mut cur_w = width;
    let mut cur_h = height;
    chain.push((
        cur_w,
        cur_h,
        base[..(width as usize) * (height as usize) * 4].to_vec(),
    ));

    while cur_w > 1 || cur_h > 1 {
        let next_w = (cur_w / 2).max(1);
        let next_h = (cur_h / 2).max(1);
        let mut next = vec![0u8; (next_w as usize) * (next_h as usize) * 4];
        let cur = &chain[chain.len() - 1].2;
        for y in 0..next_h {
            let sy0 = (y * 2) as usize;
            let sy1 = ((y * 2 + 1).min(cur_h - 1)) as usize;
            for x in 0..next_w {
                let sx0 = (x * 2) as usize;
                let sx1 = ((x * 2 + 1).min(cur_w - 1)) as usize;
                let p00 = (sy0 * cur_w as usize + sx0) * 4;
                let p10 = (sy0 * cur_w as usize + sx1) * 4;
                let p01 = (sy1 * cur_w as usize + sx0) * 4;
                let p11 = (sy1 * cur_w as usize + sx1) * 4;
                let dst = (y as usize * next_w as usize + x as usize) * 4;
                for c in 0..4 {
                    let sum = u32::from(cur[p00 + c])
                        + u32::from(cur[p10 + c])
                        + u32::from(cur[p01 + c])
                        + u32::from(cur[p11 + c])
                        + 2;
                    next[dst + c] = (sum / 4) as u8;
                }
            }
        }
        chain.push((next_w, next_h, next));
        cur_w = next_w;
        cur_h = next_h;
    }
    chain
}

/// Generates a deterministic 2x2 box-filter RGBA8 mipmap chain in **sRGB-correct linear light**
/// starting from level 0: RGB channels are decoded via a 256-entry `sRGB -> linear` LUT,
/// box-averaged in linear space, and re-encoded to sRGB, while alpha is box-averaged linearly
/// (`(a00 + a10 + a01 + a11 + 2) / 4`).
pub fn generate_rgba8_mip_srgb(base: &[u8], width: u32, height: u32) -> Vec<(u32, u32, Vec<u8>)> {
    let levels = max_mip_levels(width, height);
    if levels == 0 || base.len() < (width as usize) * (height as usize) * 4 {
        return Vec::new();
    }

    let lut = srgb_u8_lut();
    let enc_lut = linear_to_srgb_u8_lut();
    let mut chain = Vec::with_capacity(levels as usize);
    let mut cur_w = width;
    let mut cur_h = height;
    chain.push((
        cur_w,
        cur_h,
        base[..(width as usize) * (height as usize) * 4].to_vec(),
    ));

    while cur_w > 1 || cur_h > 1 {
        let next_w = (cur_w / 2).max(1);
        let next_h = (cur_h / 2).max(1);
        let mut next = vec![0u8; (next_w as usize) * (next_h as usize) * 4];
        let cur = &chain[chain.len() - 1].2;
        for y in 0..next_h {
            let sy0 = (y * 2) as usize;
            let sy1 = ((y * 2 + 1).min(cur_h - 1)) as usize;
            for x in 0..next_w {
                let sx0 = (x * 2) as usize;
                let sx1 = ((x * 2 + 1).min(cur_w - 1)) as usize;
                let p00 = (sy0 * cur_w as usize + sx0) * 4;
                let p10 = (sy0 * cur_w as usize + sx1) * 4;
                let p01 = (sy1 * cur_w as usize + sx0) * 4;
                let p11 = (sy1 * cur_w as usize + sx1) * 4;
                let dst = (y as usize * next_w as usize + x as usize) * 4;
                for c in 0..3 {
                    let lin_avg = 0.25
                        * (lut[cur[p00 + c] as usize]
                            + lut[cur[p10 + c] as usize]
                            + lut[cur[p01 + c] as usize]
                            + lut[cur[p11 + c] as usize]);
                    next[dst + c] = linear_to_srgb_u8_fast(lin_avg, enc_lut);
                }
                let a_sum = u32::from(cur[p00 + 3])
                    + u32::from(cur[p10 + 3])
                    + u32::from(cur[p01 + 3])
                    + u32::from(cur[p11 + 3])
                    + 2;
                next[dst + 3] = (a_sum / 4) as u8;
            }
        }
        chain.push((next_w, next_h, next));
        cur_w = next_w;
        cur_h = next_h;
    }
    chain
}

/// Validates destination readback buffer dimensions, pitch, and byte length with overflow checks.
pub fn validate_readback_dst(
    dst: &[u8],
    dst_w: u32,
    dst_h: u32,
    dst_pitch: usize,
    format: ReadbackFormat,
) -> Result<usize, RenderError> {
    if dst_w == 0 || dst_h == 0 {
        return Err(RenderError::InvalidInput(
            "readback dimensions must be non-zero".into(),
        ));
    }
    let dst_row_bytes = (dst_w as usize)
        .checked_mul(format.bytes_per_pixel())
        .ok_or_else(|| RenderError::InvalidInput("dst row byte size overflow".into()))?;
    if dst_pitch < dst_row_bytes {
        return Err(RenderError::InvalidInput(
            "dst_pitch smaller than dst_w * bpp".into(),
        ));
    }
    let min_dst_len = dst_pitch
        .checked_mul(dst_h as usize - 1)
        .and_then(|v| v.checked_add(dst_row_bytes))
        .ok_or_else(|| RenderError::InvalidInput("destination readback size overflow".into()))?;
    if dst.len() < min_dst_len {
        return Err(RenderError::InvalidInput(
            "destination readback buffer too small".into(),
        ));
    }
    Ok(dst_row_bytes)
}

/// Packs a top-down `RGBA8` image (with optional padded `src_row_bytes`) and optional `src_rect`
/// crop into a destination buffer of size `dst_w x dst_h` using nearest resampling when dimensions
/// differ, matching `PackRgbaReadbackToFramebuffer` in `d3d7_hal.cpp` (top-down, no GL Y-flip).
#[allow(clippy::too_many_arguments)]
pub fn pack_rgba8_readback(
    src_rgba: &[u8],
    src_w: u32,
    src_h: u32,
    src_row_bytes: usize,
    src_rect: Option<ScissorRect>,
    dst: &mut [u8],
    dst_w: u32,
    dst_h: u32,
    dst_pitch: usize,
    format: ReadbackFormat,
) -> Result<(), RenderError> {
    if src_w == 0 || src_h == 0 {
        return Err(RenderError::InvalidInput(
            "readback dimensions must be non-zero".into(),
        ));
    }
    let dst_row_bytes = validate_readback_dst(dst, dst_w, dst_h, dst_pitch, format)?;
    let min_src_row = (src_w as usize)
        .checked_mul(4)
        .ok_or_else(|| RenderError::InvalidInput("src row byte size overflow".into()))?;
    if src_row_bytes < min_src_row {
        return Err(RenderError::InvalidInput(
            "src_row_bytes smaller than src_w * 4".into(),
        ));
    }
    let min_src_len = src_row_bytes
        .checked_mul(src_h as usize - 1)
        .and_then(|v| v.checked_add(min_src_row))
        .ok_or_else(|| RenderError::InvalidInput("src_rgba size overflow".into()))?;
    if src_rgba.len() < min_src_len {
        return Err(RenderError::InvalidInput(
            "src_rgba buffer shorter than image dimensions".into(),
        ));
    }

    let rect = src_rect.unwrap_or(ScissorRect {
        x: 0,
        y: 0,
        width: src_w,
        height: src_h,
    });
    if rect.width == 0 || rect.height == 0 {
        return Err(RenderError::InvalidInput(
            "readback src_rect must be non-empty".into(),
        ));
    }

    let one_to_one = rect.x == 0
        && rect.y == 0
        && rect.width == src_w
        && rect.height == src_h
        && src_w == dst_w
        && src_h == dst_h;

    for ly in 0..dst_h {
        let wy = if one_to_one {
            ly
        } else {
            let scaled = (u64::from(ly) * u64::from(rect.height)) / u64::from(dst_h);
            (u64::from(rect.y) + scaled).min(u64::from(src_h - 1)) as u32
        };
        let s_row = &src_rgba[wy as usize * src_row_bytes..];
        let d_row = &mut dst[ly as usize * dst_pitch..ly as usize * dst_pitch + dst_row_bytes];

        match format {
            ReadbackFormat::Rgb565 => {
                for lx in 0..dst_w {
                    let wx = if one_to_one {
                        lx
                    } else {
                        let scaled = (u64::from(lx) * u64::from(rect.width)) / u64::from(dst_w);
                        (u64::from(rect.x) + scaled).min(u64::from(src_w - 1)) as u32
                    };
                    let off = wx as usize * 4;
                    let r = u16::from(s_row[off] >> 3);
                    let g = u16::from(s_row[off + 1] >> 2);
                    let b = u16::from(s_row[off + 2] >> 3);
                    let rgb565 = (r << 11) | (g << 5) | b;
                    let out_off = lx as usize * 2;
                    d_row[out_off..out_off + 2].copy_from_slice(&rgb565.to_le_bytes());
                }
            }
            ReadbackFormat::Xrgb8888 => {
                for lx in 0..dst_w {
                    let wx = if one_to_one {
                        lx
                    } else {
                        let scaled = (u64::from(lx) * u64::from(rect.width)) / u64::from(dst_w);
                        (u64::from(rect.x) + scaled).min(u64::from(src_w - 1)) as u32
                    };
                    let off = wx as usize * 4;
                    let px = 0xFF00_0000u32
                        | (u32::from(s_row[off]) << 16)
                        | (u32::from(s_row[off + 1]) << 8)
                        | u32::from(s_row[off + 2]);
                    let out_off = lx as usize * 4;
                    d_row[out_off..out_off + 4].copy_from_slice(&px.to_le_bytes());
                }
            }
            ReadbackFormat::Rgba8 => {
                if one_to_one {
                    d_row.copy_from_slice(&s_row[..dst_row_bytes]);
                } else {
                    for lx in 0..dst_w {
                        let scaled = (u64::from(lx) * u64::from(rect.width)) / u64::from(dst_w);
                        let wx = (u64::from(rect.x) + scaled).min(u64::from(src_w - 1)) as u32;
                        let off = wx as usize * 4;
                        let out_off = lx as usize * 4;
                        d_row[out_off..out_off + 4].copy_from_slice(&s_row[off..off + 4]);
                    }
                }
            }
        }
    }

    Ok(())
}

/// Computes the 4-row FNV-1a framebuffer sample hash matching `HashFramebufferSample` in `d3d7_hal.cpp`.
pub fn hash_framebuffer_sample(
    bits: &[u8],
    width: u32,
    height: u32,
    pitch: usize,
    bpp: usize,
) -> u64 {
    if width == 0 || height == 0 || pitch == 0 || bpp == 0 {
        return 0;
    }
    let Some(row_bytes) = (width as usize).checked_mul(bpp) else {
        return 0;
    };
    if pitch < row_bytes {
        return 0;
    }
    let rows = [0, height / 3, (2 * height) / 3, height - 1];
    let mut hash: u64 = 1_469_598_103_934_665_603;
    for r in rows {
        let Some(start) = (r as usize).checked_mul(pitch) else {
            return 0;
        };
        let Some(end) = start.checked_add(row_bytes) else {
            return 0;
        };
        let Some(slice) = bits.get(start..end) else {
            return 0;
        };
        for &b in slice {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(1_099_511_628_211);
        }
    }
    if hash == 0 { 1 } else { hash }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_all_retail_pixel_formats_and_color_keys() {
        // RGB565: pure red (0xF800), pure green (0x07E0), keyed black (0x0000) with 4-byte padded pitch on width=3
        let rgb565_row: [u8; 8] = [
            0x00, 0xF8, // red
            0xE0, 0x07, // green
            0x00, 0x00, // black (key)
            0xAA, 0xBB, // row padding (ignored)
        ];
        let rgba = convert_surface_to_rgba8(
            &rgb565_row,
            3,
            1,
            8,
            PixelFormat::Rgb565,
            Some(0),
            None,
            false,
        )
        .unwrap();
        assert_eq!(&rgba[0..4], &[255, 0, 0, 255]);
        assert_eq!(&rgba[4..8], &[0, 255, 0, 255]);
        assert_eq!(&rgba[8..12], &[0, 0, 0, 0]);

        // RGB555: bit 15 ignored for color key comparison
        let rgb555_px = [0x1Fu16 | 0x8000, 0x7C00u16]; // blue with bit15 set (matches key 0x1F), pure red
        let rgb555_bytes: Vec<u8> = rgb555_px.iter().flat_map(|p| p.to_le_bytes()).collect();
        let rgba = convert_surface_to_rgba8(
            &rgb555_bytes,
            2,
            1,
            4,
            PixelFormat::Rgb555,
            Some(0x001F),
            None,
            false,
        )
        .unwrap();
        assert_eq!(&rgba[0..4], &[0, 0, 0, 0]);
        assert_eq!(&rgba[4..8], &[255, 0, 0, 255]);

        // ARGB4444: 0x8F08 -> R=0xFF, G=0x00, B=0x88, A=0x88
        let argb4444 = 0x8F08u16.to_le_bytes();
        let rgba =
            convert_surface_to_rgba8(&argb4444, 1, 1, 2, PixelFormat::Argb4444, None, None, false)
                .unwrap();
        assert_eq!(&rgba, &[0xFF, 0x00, 0x88, 0x88]);

        // ARGB1555: bit15=0 -> alpha 0, bit15=1 -> alpha 255
        let argb1555 = [0x03E0u16, 0x83E0u16];
        let bytes: Vec<u8> = argb1555.iter().flat_map(|p| p.to_le_bytes()).collect();
        let rgba =
            convert_surface_to_rgba8(&bytes, 2, 1, 4, PixelFormat::Argb1555, None, None, false)
                .unwrap();
        assert_eq!(&rgba[0..4], &[0, 255, 0, 0]);
        assert_eq!(&rgba[4..8], &[0, 255, 0, 255]);

        // V8U8: du = -128 -> 0, dv = 127 -> 255, B = 0x80, A = 0xFF (ignores color key)
        let v8u8 = [(-128i8) as u8, 127u8];
        let rgba =
            convert_surface_to_rgba8(&v8u8, 1, 1, 2, PixelFormat::V8U8, Some(0x7F80), None, false)
                .unwrap();
        assert_eq!(&rgba, &[0, 255, 0x80, 0xFF]);

        // INDEX8 with palette & color key
        let mut pal = [[0u8, 0, 0, 255]; 256];
        pal[5] = [10, 20, 30, 255];
        pal[9] = [40, 50, 60, 255];
        let idx_buf = [5u8, 9u8, 0xFF, 0xFF]; // pitch=4 for width=2
        let rgba = convert_surface_to_rgba8(
            &idx_buf,
            2,
            1,
            4,
            PixelFormat::Index8,
            Some(9),
            Some(&pal),
            false,
        )
        .unwrap();
        assert_eq!(&rgba[0..4], &[10, 20, 30, 255]);
        assert_eq!(&rgba[4..8], &[0, 0, 0, 0]);

        // XRGB8888 (zero high byte -> alpha forced to 255) vs ARGB8888 (alpha preserved)
        let xrgb_px = 0x0011_2233u32.to_le_bytes();
        let rgba_x =
            convert_surface_to_rgba8(&xrgb_px, 1, 1, 4, PixelFormat::Xrgb8888, None, None, false)
                .unwrap();
        assert_eq!(&rgba_x, &[0x11, 0x22, 0x33, 0xFF]);
        let rgba_a =
            convert_surface_to_rgba8(&xrgb_px, 1, 1, 4, PixelFormat::Argb8888, None, None, false)
                .unwrap();
        assert_eq!(&rgba_a, &[0x11, 0x22, 0x33, 0x00]);
    }

    #[test]
    fn edge_dilation_bleeds_opaque_rgb_two_passes_keeping_alpha_zero() {
        // 4x2 texture: col 0 is opaque white, cols 1..3 are transparent black
        let mut src = Vec::new();
        for _y in 0..2 {
            for x in 0..4 {
                let px: u16 = if x == 0 { 0xFFFF } else { 0x0000 };
                src.extend_from_slice(&px.to_le_bytes());
            }
        }
        let rgba = convert_surface_to_rgba8(&src, 4, 2, 8, PixelFormat::Argb4444, None, None, true)
            .unwrap();
        // Col 0: opaque white
        assert_eq!(&rgba[0..4], &[255, 255, 255, 255]);
        // Col 1 & Col 2: dilated over 2 passes to white with alpha = 0
        assert_eq!(&rgba[4..8], &[255, 255, 255, 0]);
        assert_eq!(&rgba[8..12], &[255, 255, 255, 0]);
        // Col 3: 3 pixels away -> untouched transparent black
        assert_eq!(&rgba[12..16], &[0, 0, 0, 0]);
    }

    #[test]
    fn mipmap_generation_and_dimensions() {
        assert_eq!(max_mip_levels(4, 2), 3);
        assert_eq!(mip_dimensions(4, 2, 0), (4, 2));
        assert_eq!(mip_dimensions(4, 2, 1), (2, 1));
        assert_eq!(mip_dimensions(4, 2, 2), (1, 1));

        let mut base = vec![0u8; 4 * 2 * 4];
        for i in 0..8 {
            base[i * 4..i * 4 + 4].copy_from_slice(&[100, 160, 200, 255]);
        }
        let chain = generate_rgba8_mipmaps(&base, 4, 2);
        assert_eq!(chain.len(), 3);
        assert_eq!((chain[0].0, chain[0].1), (4, 2));
        assert_eq!((chain[1].0, chain[1].1), (2, 1));
        assert_eq!((chain[2].0, chain[2].1), (1, 1));
        assert_eq!(&chain[2].2, &[100, 160, 200, 255]);
    }

    #[test]
    fn readback_packing_supports_padded_rows_crop_and_rgb565_xrgb8888() {
        // 4x2 source with padded row stride 256 (matching wgpu COPY_BYTES_PER_ROW_ALIGNMENT)
        let mut src = vec![0u8; 256 * 2];
        // Left half red, right half green
        for y in 0..2 {
            for x in 0..4 {
                let off = y * 256 + x * 4;
                if x < 2 {
                    src[off..off + 4].copy_from_slice(&[255, 0, 0, 255]);
                } else {
                    src[off..off + 4].copy_from_slice(&[0, 255, 0, 255]);
                }
            }
        }
        // Crop right half [x=2..4, y=0..2] into 2x2 RGB565 with dst_pitch = 8
        let mut dst565 = vec![0u8; 16];
        pack_rgba8_readback(
            &src,
            4,
            2,
            256,
            Some(ScissorRect {
                x: 2,
                y: 0,
                width: 2,
                height: 2,
            }),
            &mut dst565,
            2,
            2,
            8,
            ReadbackFormat::Rgb565,
        )
        .unwrap();
        assert_eq!(u16::from_le_bytes([dst565[0], dst565[1]]), 0x07E0);
        assert_eq!(u16::from_le_bytes([dst565[8], dst565[9]]), 0x07E0);

        // Full 4x2 -> 4x2 XRGB8888
        let mut dst32 = vec![0u8; 4 * 2 * 4];
        pack_rgba8_readback(
            &src,
            4,
            2,
            256,
            None,
            &mut dst32,
            4,
            2,
            16,
            ReadbackFormat::Xrgb8888,
        )
        .unwrap();
        assert_eq!(
            u32::from_le_bytes(dst32[0..4].try_into().unwrap()),
            0xFFFF_0000
        );
        assert_eq!(
            u32::from_le_bytes(dst32[8..12].try_into().unwrap()),
            0xFF00_FF00
        );
    }

    #[test]
    fn rejects_invalid_pitch_or_truncated_buffers() {
        let err =
            convert_surface_to_rgba8(&[0u8; 4], 4, 1, 4, PixelFormat::Rgb565, None, None, false);
        assert!(matches!(err, Err(RenderError::InvalidInput(_))));

        // Unchecked-overflow regression for pack_rgba8_readback
        let src = [0u8; 64];
        let mut dst = [0u8; 64];
        assert!(matches!(
            pack_rgba8_readback(
                &src,
                2,
                2,
                usize::MAX,
                None,
                &mut dst,
                2,
                2,
                4,
                ReadbackFormat::Rgb565
            ),
            Err(RenderError::InvalidInput(_))
        ));
        assert!(matches!(
            pack_rgba8_readback(
                &src,
                2,
                2,
                8,
                None,
                &mut dst,
                2,
                2,
                usize::MAX,
                ReadbackFormat::Rgb565
            ),
            Err(RenderError::InvalidInput(_))
        ));
    }

    #[test]
    fn hash_framebuffer_sample_is_deterministic_sensitive_and_safe() {
        assert_eq!(hash_framebuffer_sample(&[], 0, 4, 8, 2), 0);
        assert_eq!(hash_framebuffer_sample(&[1u8; 16], 4, 2, 4, 2), 0); // pitch < row_bytes
        assert_eq!(hash_framebuffer_sample(&[1u8; 16], 2, 2, usize::MAX, 2), 0); // overflow guard

        let mut buf = vec![0x11u8; 12 * 8]; // 4x6 RGB565 with pitch=12 (4 padding bytes/row)
        let h1 = hash_framebuffer_sample(&buf, 4, 6, 12, 2);
        let h2 = hash_framebuffer_sample(&buf, 4, 6, 12, 2);
        assert_ne!(h1, 0);
        assert_eq!(h1, h2);

        // Mutating padding byte outside width*bpp must not alter hash
        buf[10] ^= 0xFF;
        assert_eq!(hash_framebuffer_sample(&buf, 4, 6, 12, 2), h1);

        // Mutating a sampled row pixel (row 2 = height/3) must change hash
        buf[2 * 12 + 3] ^= 0x55;
        assert_ne!(hash_framebuffer_sample(&buf, 4, 6, 12, 2), h1);
    }

    #[test]
    fn srgb_mipmap_averages_rgb_in_linear_light_and_alpha_linearly() {
        // 2x2 black/white checkerboard with mixed alpha (0, 255, 0, 255):
        // Linear RGB average is 0.5 -> sRGB ~188/255 (NOT 128/255!).
        // Alpha average stays linear: (0 + 255 + 0 + 255 + 2) / 4 = 128.
        let base = [
            0u8, 0, 0, 0, // (0, 0) black, alpha 0
            255, 255, 255, 255, // (1, 0) white, alpha 255
            255, 255, 255, 0, // (0, 1) white, alpha 0
            0, 0, 0, 255, // (1, 1) black, alpha 255
        ];
        let chain = generate_rgba8_mip_srgb(&base, 2, 2);
        assert_eq!(chain.len(), 2);
        assert_eq!(chain[1].0, 1);
        assert_eq!(chain[1].1, 1);
        let mip1 = &chain[1].2;
        for (ch, &val) in mip1.iter().enumerate().take(3) {
            assert!(
                (i32::from(val) - 188).abs() <= 1,
                "sRGB mip channel {ch} expected ~188, got {val}"
            );
        }
        assert_eq!(mip1[3], 128, "alpha channel must average linearly to 128");
    }

    #[test]
    fn fast_srgb_encoder_lut_matches_exact_oetf_within_one_lsb() {
        let enc_lut = linear_to_srgb_u8_lut();
        for i in 0..=1000 {
            let x = i as f32 * 0.001;
            let exact = linear_to_srgb_u8(x);
            let fast = linear_to_srgb_u8_fast(x, enc_lut);
            assert!(
                (i32::from(exact) - i32::from(fast)).abs() <= 1,
                "x={x}: exact={exact}, fast={fast}"
            );
        }
    }
}
