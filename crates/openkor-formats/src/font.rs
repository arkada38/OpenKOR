//! Pure-Rust retail `.sft` and `.fon` bitmap font decoders
//! (`Font_LoadFile`, `Font_ReadFile`, `Font_LoadImage`, and `Font_PixelSet` in
//! `src/engine/framework.cpp:1603-1695, 2122-2167, 4630-4675`).

use std::fmt;

use openkor_vfs::{Vfs, VfsError};

use crate::plm::rgb888_to_rgb565;
use crate::txr::{TxrError, TxrImage, TxrPixelFormat, parse_txr};
use crate::wire::engine::FontInfoAt16;
use crate::wire::{LeReader, WireCodec, WireError};

const SFT_INFO_OFFSET: usize = 16;
const SFT_WIDTHS_OFFSET: usize = 250;
const SFT_GLYPHS_OFFSET: usize = 344;

/// Errors returned while decoding a `.sft` or `.fon` bitmap font.
#[derive(Debug)]
pub enum FontError {
    Vfs(VfsError),
    Wire(WireError),
    Txr(TxrError),
    InvalidDimensions { count: usize, width: u8, height: u8 },
    InvalidAtlasSize { width: u32, height: u32 },
    TruncatedFont { needed: usize, available: usize },
}

impl fmt::Display for FontError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vfs(e) => write!(f, "VFS error reading font: {e}"),
            Self::Wire(e) => write!(f, "wire error reading font: {e}"),
            Self::Txr(e) => write!(f, "TGA/TXR error reading .fon font: {e}"),
            Self::InvalidDimensions {
                count,
                width,
                height,
            } => write!(
                f,
                "invalid font dimensions (count={count}, width={width}, height={height})"
            ),
            Self::InvalidAtlasSize { width, height } => write!(
                f,
                "invalid .fon 16x16 cell atlas size {width}x{height} (need >= 16x32)"
            ),
            Self::TruncatedFont { needed, available } => {
                write!(
                    f,
                    "truncated font file: need {needed} bytes, got {available}"
                )
            }
        }
    }
}

impl std::error::Error for FontError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Vfs(e) => Some(e),
            Self::Wire(e) => Some(e),
            Self::Txr(e) => Some(e),
            _ => None,
        }
    }
}

impl From<VfsError> for FontError {
    fn from(e: VfsError) -> Self {
        Self::Vfs(e)
    }
}

impl From<WireError> for FontError {
    fn from(e: WireError) -> Self {
        Self::Wire(e)
    }
}

impl From<TxrError> for FontError {
    fn from(e: TxrError) -> Self {
        Self::Txr(e)
    }
}

/// Decoded `.sft` 1-bit bitmap font (`Font_ReadFile`, `framework.cpp:2142-2167`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SftFont {
    pub first_char: u16,
    pub last_char: u16,
    pub default_width: u8,
    pub height: u8,
    /// `widths[0] != 0` (`FwFont::flags & 1`): when `false` (e.g. retail `MENU.SFT`),
    /// every glyph uses `default_width` (`Font_DrawText`, `framework.cpp:4634-4638`).
    pub is_proportional: bool,
    pub widths: Vec<u8>,
    pub row_stride: usize,
    /// 1-bit MSB-first glyph rows (`row_stride * height * widths.len()`).
    pub glyphs: Vec<u8>,
}

impl SftFont {
    /// Horizontal advance for CP1251 character `code`, or `None` if outside `[first_char..=last_char]`.
    #[inline]
    #[must_use]
    pub fn glyph_advance(&self, code: u16) -> Option<u8> {
        if code < self.first_char || code > self.last_char {
            return None;
        }
        let idx = (code - self.first_char) as usize;
        Some(if self.is_proportional {
            self.widths[idx]
        } else {
            self.default_width
        })
    }

    /// Samples the 1-bit glyph mask at `(x, y)` for character `code`.
    #[inline]
    #[must_use]
    pub fn glyph_bit(&self, code: u16, x: u8, y: u8) -> bool {
        if code < self.first_char
            || code > self.last_char
            || x >= self.default_width
            || y >= self.height
        {
            return false;
        }
        let idx = (code - self.first_char) as usize;
        let off = idx * self.row_stride * (self.height as usize)
            + (y as usize) * self.row_stride
            + (x as usize) / 8;
        (self.glyphs[off] & (128u8 >> (x % 8))) != 0
    }
}

/// Decoded `.fon` 256-glyph 16×16 cell-atlas bitmap font (`Font_LoadImage`, `framework.cpp:1611-1695`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FonFont {
    pub default_width: u8,
    pub height: u8,
    pub pre_offsets: [u8; 256],
    pub widths: [u8; 256],
    pub row_stride: usize,
    /// 1-bit MSB-first glyph masks (`row_stride * height * 256`).
    pub glyphs: Vec<u8>,
    /// Retained color texture atlas (`16 * default_width` × `16 * (height + 1)`) for textured font blits.
    pub atlas: TxrImage,
}

impl FonFont {
    /// Cell top-left pixel `(x, y)` inside `self.atlas` (skipping the cell's top marker row).
    #[inline]
    #[must_use]
    pub const fn glyph_atlas_origin(&self, code: u8) -> (u32, u32) {
        let col = (code % 16) as u32;
        let row = (code / 16) as u32;
        let cell_h = (self.height as u32) + 1;
        (col * (self.default_width as u32), row * cell_h + 1)
    }

    /// Samples the 1-bit glyph mask at `(x, y)` for CP1251 byte `code`.
    #[inline]
    #[must_use]
    pub fn glyph_bit(&self, code: u8, x: u8, y: u8) -> bool {
        if x >= self.default_width || y >= self.height {
            return false;
        }
        let off = (code as usize) * self.row_stride * (self.height as usize)
            + (y as usize) * self.row_stride
            + (x as usize) / 8;
        (self.glyphs[off] & (128u8 >> (x % 8))) != 0
    }
}

/// Unified retail bitmap font (`.fon` image cell grid vs `.sft` 1-bit table).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BitmapFont {
    Fon(Box<FonFont>),
    Sft(SftFont),
}

/// Loads a `.fon` or `.sft` font via [`Vfs`], dispatching by file extension (`Font_LoadFile`).
pub fn load_font(vfs: &dyn Vfs, path: &str) -> Result<BitmapFont, FontError> {
    let bytes = vfs.read(path)?;
    let is_fon = path
        .rsplit_once('.')
        .is_some_and(|(_, ext)| ext.eq_ignore_ascii_case("fon"));
    if is_fon {
        Ok(BitmapFont::Fon(Box::new(parse_fon(&bytes)?)))
    } else {
        Ok(BitmapFont::Sft(parse_sft(&bytes)?))
    }
}

/// Decodes a `.sft` binary font slice (`Font_ReadFile`, `framework.cpp:2142-2167`).
pub fn parse_sft(bytes: &[u8]) -> Result<SftFont, FontError> {
    if bytes.len() < SFT_GLYPHS_OFFSET {
        return Err(FontError::TruncatedFont {
            needed: SFT_GLYPHS_OFFSET,
            available: bytes.len(),
        });
    }
    let mut info_rd = LeReader::new(&bytes[SFT_INFO_OFFSET..]);
    let info = FontInfoAt16::decode_from(&mut info_rd)?;
    let count = info.char_count as usize;
    if count == 0 || info.cell_w == 0 || info.cell_h == 0 {
        return Err(FontError::InvalidDimensions {
            count,
            width: info.cell_w,
            height: info.cell_h,
        });
    }

    let first_char = u16::from(info.first_minus32) + 32;
    let last_char = first_char + (count as u16) - 1;
    let widths_end = SFT_WIDTHS_OFFSET + count;
    if bytes.len() < widths_end {
        return Err(FontError::TruncatedFont {
            needed: widths_end,
            available: bytes.len(),
        });
    }
    let widths = bytes[SFT_WIDTHS_OFFSET..widths_end].to_vec();
    let is_proportional = widths[0] != 0;

    let row_stride = ((info.cell_w as usize) - 1) / 8 + 1;
    let glyph_bytes = row_stride
        .checked_mul(info.cell_h as usize)
        .and_then(|cs| cs.checked_mul(count))
        .ok_or(FontError::InvalidDimensions {
            count,
            width: info.cell_w,
            height: info.cell_h,
        })?;
    let glyphs_end =
        SFT_GLYPHS_OFFSET
            .checked_add(glyph_bytes)
            .ok_or(FontError::InvalidDimensions {
                count,
                width: info.cell_w,
                height: info.cell_h,
            })?;
    if bytes.len() < glyphs_end {
        return Err(FontError::TruncatedFont {
            needed: glyphs_end,
            available: bytes.len(),
        });
    }

    Ok(SftFont {
        first_char,
        last_char,
        default_width: info.cell_w,
        height: info.cell_h,
        is_proportional,
        widths,
        row_stride,
        glyphs: bytes[SFT_GLYPHS_OFFSET..glyphs_end].to_vec(),
    })
}

/// Decodes a `.fon` 16×16 TGA cell-grid font (`Font_LoadImage`, `framework.cpp:1611-1695`).
pub fn parse_fon(bytes: &[u8]) -> Result<FonFont, FontError> {
    let atlas = parse_txr(bytes, false)?;
    let cell_w_u32 = atlas.width >> 4;
    let cell_h_u32 = atlas.height >> 4;
    // `cell_w_u32 >= 255` would wrap `(x + 1) as u8` (`256 -> 0`) when a marker spans all 255 columns.
    if cell_w_u32 == 0 || cell_w_u32 >= 255 || cell_h_u32 <= 1 || (cell_h_u32 - 1) > 255 {
        return Err(FontError::InvalidAtlasSize {
            width: atlas.width,
            height: atlas.height,
        });
    }

    let default_width = cell_w_u32 as u8;
    let height = (cell_h_u32 - 1) as u8;
    let row_stride = ((default_width as usize) - 1) / 8 + 1;
    let char_stride = row_stride * (height as usize);
    let mut pre_offsets = [0u8; 256];
    let mut widths = [0u8; 256];
    let mut glyphs = vec![0u8; char_stride * 256];

    let cw = default_width as usize;
    let ch_plus_1 = (height as usize) + 1;

    for c in 0..256usize {
        let base_y = (c / 16) * ch_plus_1;
        let base_x = (c % 16) * cw;

        let mut x = 0usize;
        while x < cw && !atlas_pixel_nonzero(&atlas, base_x + x, base_y) {
            x += 1;
        }
        let start = x;
        while x < cw && atlas_pixel_nonzero(&atlas, base_x + x, base_y) {
            x += 1;
        }
        pre_offsets[c] = start as u8;
        if x > 0 {
            x += 1;
        }
        widths[c] = x as u8;

        let glyph_base = c * char_stride;
        for y in 0..(height as usize) {
            let py = base_y + 1 + y;
            let row_off = glyph_base + y * row_stride;
            for i in 0..cw {
                if atlas_pixel_nonzero(&atlas, base_x + i, py) {
                    glyphs[row_off + i / 8] |= 128u8 >> (i % 8);
                }
            }
        }
    }

    Ok(FonFont {
        default_width,
        height,
        pre_offsets,
        widths,
        row_stride,
        glyphs,
        atlas,
    })
}

/// Exact `Font_PixelSet` (`framework.cpp:1603-1608`) under retail 16-bit surface semantics:
/// raw 16-bit pixel `!= 0` (so `matrix.fon`'s `0x0001`/`0x0002` markers register as set).
#[inline]
fn atlas_pixel_nonzero(atlas: &TxrImage, x: usize, y: usize) -> bool {
    let mip = &atlas.mips[0];
    let idx = y * (mip.width as usize) + x;
    match atlas.format {
        TxrPixelFormat::Index8 => {
            let ci = mip.data[idx];
            if let Some(ref pal) = atlas.palette {
                rgb888_to_rgb565(pal.rgb[ci as usize]) != 0
            } else {
                ci != 0
            }
        }
        TxrPixelFormat::Rgb565
        | TxrPixelFormat::Rgb555
        | TxrPixelFormat::Argb4444
        | TxrPixelFormat::V8U8 => {
            u16::from_le_bytes([mip.data[idx * 2], mip.data[idx * 2 + 1]]) != 0
        }
        TxrPixelFormat::Xrgb8888 | TxrPixelFormat::Argb8888 => {
            (mip.data[idx * 4] | mip.data[idx * 4 + 1] | mip.data[idx * 4 + 2]) != 0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::LeWriter;
    use crate::wire::engine::TgaHeader;
    use std::path::PathBuf;

    #[test]
    fn parse_synthetic_sft_proportional_and_fixed_width_modes() {
        let mut sft = vec![0u8; SFT_GLYPHS_OFFSET + 8];
        sft[SFT_INFO_OFFSET] = 1; // count = 1
        sft[SFT_INFO_OFFSET + 1] = 33; // first = 65 ('A')
        sft[SFT_INFO_OFFSET + 3] = 8; // default_width = 8
        sft[SFT_INFO_OFFSET + 4] = 8; // height = 8
        // Case 1: all-zero widths[] (like MENU.SFT) -> fixed default_width = 8
        sft[SFT_GLYPHS_OFFSET] = 0b1000_0001;
        let f_fixed = parse_sft(&sft).expect("fixed sft");
        assert!(!f_fixed.is_proportional);
        assert_eq!(f_fixed.glyph_advance(b'A'.into()), Some(8));
        assert!(f_fixed.glyph_bit(b'A'.into(), 0, 0));
        assert!(f_fixed.glyph_bit(b'A'.into(), 7, 0));
        assert!(!f_fixed.glyph_bit(b'A'.into(), 1, 0));

        // Case 2: non-zero widths[0] (like D1.SFT) -> proportional
        sft[SFT_WIDTHS_OFFSET] = 5;
        let f_prop = parse_sft(&sft).expect("prop sft");
        assert!(f_prop.is_proportional);
        assert_eq!(f_prop.glyph_advance(b'A'.into()), Some(5));
    }

    #[test]
    fn parse_fon_detects_sub_rgb565_0x0001_marker_pixels() {
        // 128x64 RGB555 TGA (`cell_w = 8`, `height = 3`) with raw `0x0001`/`0x0002` in cell 65.
        let th = TgaHeader {
            id_len: 0,
            cmap_type: 0,
            image_type: 2,
            cmap_first: 0,
            cmap_len: 0,
            cmap_bits: 0,
            x_origin: 0,
            y_origin: 0,
            width: 128,
            height: 64,
            bpp: 16,
            descriptor: 0x20,
        };
        let mut w = LeWriter::new();
        th.encode_to(&mut w);
        let mut px = vec![0u16; 128 * 64];
        // Character 65: grid row `65 / 16 = 4` (`base_y = 16`), grid col `65 % 16 = 1` (`base_x = 8`).
        for dx in 1..4 {
            px[16 * 128 + 8 + dx] = 0x0001; // marker span cols 1..4 -> pre=1, end=4, width=5
        }
        px[17 * 128 + 8 + 2] = 0x0002; // glyph row 0, col 2
        for p in px {
            w.write_u16(p);
        }
        let fon = parse_fon(&w.into_vec()).expect("fon 0x0001");
        assert_eq!(fon.pre_offsets[65], 1);
        assert_eq!(fon.widths[65], 5);
        assert!(fon.glyph_bit(65, 2, 0));
        assert!(!fon.glyph_bit(65, 0, 0));
        // Empty cell 0 scans to `cw = 8` -> `pre = 8, width = 9` (`Font_LoadImage:1634-1642`).
        assert_eq!(fon.pre_offsets[0], 8);
        assert_eq!(fon.widths[0], 9);
    }

    #[test]
    fn retail_visual_formats_full_corpus_decodes_cleanly() {
        let game_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        if !game_dir.is_dir() {
            return;
        }

        // 1. All 141 retail .res packs: every TEXTUREFILES, MASKFILES, PALETTEFILES, and BACKFILES payload.
        let mut res_files = Vec::new();
        crate::collect_ext(&game_dir, "res", &mut res_files);
        res_files.sort();
        assert!(res_files.len() >= 141);

        let mut tex_total = 0usize;
        let mut msk_total = 0usize;
        let mut plm_total = 0usize;
        for path in &res_files {
            let bytes = std::fs::read(path).expect("read .res");
            let pack = crate::scene_res::parse_scene_res(&bytes)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));

            for i in 0..pack.texture_files.len() {
                if pack.texture_files[i].payload.is_some() {
                    let img = pack
                        .decode_texture_payload(&bytes, i)
                        .unwrap_or_else(|e| {
                            panic!(
                                "{} tex[{}] ({}): {e}",
                                path.display(),
                                i,
                                pack.texture_files[i].name
                            )
                        })
                        .expect("some txr");
                    assert!(img.width > 0 && img.height > 0);
                    tex_total += 1;
                }
            }
            for i in 0..pack.mask_files.len() {
                if pack.mask_files[i].payload.is_some() {
                    let msk = pack
                        .decode_mask_payload(&bytes, i)
                        .unwrap_or_else(|e| {
                            panic!(
                                "{} msk[{}] ({}): {e}",
                                path.display(),
                                i,
                                pack.mask_files[i].name
                            )
                        })
                        .expect("some msk");
                    assert!(msk.width > 0 && msk.height > 0);
                    msk_total += 1;
                }
            }
            for i in 0..pack.palette_files.len() {
                if pack.palette_files[i].payload.is_some() {
                    let _ = pack
                        .decode_palette_payload(&bytes, i)
                        .unwrap_or_else(|e| panic!("{} plm[{}]: {e}", path.display(), i))
                        .expect("some plm");
                    plm_total += 1;
                }
            }
            for i in 0..pack.back_files.len() {
                if pack.back_files[i].payload.is_some() {
                    let _ = pack
                        .decode_back_payload(&bytes, i)
                        .unwrap_or_else(|e| panic!("{} back[{}]: {e}", path.display(), i));
                }
            }
        }
        assert_eq!(tex_total, 12_229);
        assert_eq!(msk_total, 1_056);
        assert_eq!(plm_total, 4);

        // 2. All retail .fon and .sft bitmap fonts in ../game.
        let mut fon_files = Vec::new();
        crate::collect_ext(&game_dir, "fon", &mut fon_files);
        fon_files.sort();
        assert!(fon_files.len() >= 7, "found {} .fon files", fon_files.len());
        for path in &fon_files {
            let bytes = std::fs::read(path).expect("read .fon");
            let fon = parse_fon(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            assert!(
                fon.widths.iter().any(|&w| w > 0),
                "{} had all-zero widths",
                path.display()
            );
        }

        let mut sft_files = Vec::new();
        crate::collect_ext(&game_dir, "sft", &mut sft_files);
        sft_files.sort();
        assert!(sft_files.len() >= 2, "found {} .sft files", sft_files.len());
        for path in &sft_files {
            let bytes = std::fs::read(path).expect("read .sft");
            let sft = parse_sft(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            assert!(sft.glyph_advance(sft.first_char).unwrap_or(0) > 0);
        }
    }

    #[test]
    fn reject_fon_cell_width_255_overflow_boundary() {
        // `4080 >> 4 == 255`, which would wrap `width = (255 + 1) as u8` to `0` if accepted.
        let mut tga = vec![0u8; 18 + 4080 * 32 * 2];
        tga[2] = 2; // truecolor 16-bit TGA
        tga[12..14].copy_from_slice(&4080u16.to_le_bytes());
        tga[14..16].copy_from_slice(&32u16.to_le_bytes());
        tga[16] = 16;
        tga[17] = 0x20;
        assert!(matches!(
            parse_fon(&tga),
            Err(FontError::InvalidAtlasSize { width: 4080, .. })
        ));
    }
}
