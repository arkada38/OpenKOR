//! Pure-Rust retail `.plm` palette parser and 256-entry RGB888 palette helpers
//! (`Palette_Load`, `Plm_Tables`, and `Fw_MakeCluster` in `src/engine/framework.cpp:4161-4279, 6159-6160`;
//! `Palette_Defaults`, `Palette_Gray`, and `Palette_Blend` in `src/engine/renderer.cpp:598-616, 1146-1167`).

use std::fmt;

use openkor_vfs::{Vfs, VfsError};

use crate::wire::engine::{ChunkHdr, PlmLutHdr};
use crate::wire::{LeReader, WireCodec, WireError};

/// First 8 standard retail palette entries written by `Palette_Defaults` (`renderer.cpp:600-604`).
const RETAIL_DEFAULT_HEAD: [[u8; 3]; 8] = [
    [0, 0, 0],
    [64, 64, 64],
    [128, 128, 128],
    [172, 172, 172],
    [255, 255, 255],
    [255, 0, 0],
    [0, 255, 0],
    [0, 0, 255],
];

/// Packs an 8-bit `(r, g, b)` triple into retail 16-bit `RGB565` (`framework.cpp:7395`).
#[inline]
#[must_use]
pub const fn rgb888_to_rgb565(rgb: [u8; 3]) -> u16 {
    ((rgb[0] as u16 & 0xF8) << 8) | ((rgb[1] as u16 & 0xFC) << 3) | (rgb[2] as u16 >> 3)
}

/// Unpacks a 16-bit `RGB565` pixel into `[r, g, b]` replicating top bits (`openkor-render` parity).
#[inline]
#[must_use]
pub const fn rgb565_to_rgb888(px: u16) -> [u8; 3] {
    let r5 = ((px >> 11) & 0x1F) as u8;
    let g6 = ((px >> 5) & 0x3F) as u8;
    let b5 = (px & 0x1F) as u8;
    [
        (r5 << 3) | (r5 >> 2),
        (g6 << 2) | (g6 >> 4),
        (b5 << 3) | (b5 >> 2),
    ]
}

/// Errors returned while parsing a `.plm` palette stream.
#[derive(Debug)]
pub enum PlmError {
    Vfs(VfsError),
    Wire(WireError),
    InvalidMagic([u8; 4]),
    TruncatedPayload {
        declared: usize,
        available: usize,
    },
    TruncatedChunk {
        tag: [u8; 4],
        size: usize,
        available: usize,
    },
    InvalidLutLayout {
        tag: [u8; 4],
        a: i32,
        b: i32,
        size: usize,
    },
}

impl fmt::Display for PlmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vfs(e) => write!(f, "VFS error reading .plm: {e}"),
            Self::Wire(e) => write!(f, "wire error reading .plm: {e}"),
            Self::InvalidMagic(m) => write!(f, "invalid .plm magic {m:?} (expected b\"PLM\\0\")"),
            Self::TruncatedPayload {
                declared,
                available,
            } => write!(
                f,
                ".plm payload size {declared} exceeds available {available} bytes"
            ),
            Self::TruncatedChunk {
                tag,
                size,
                available,
            } => write!(
                f,
                ".plm chunk {tag:?} size {size} exceeds remaining {available} bytes"
            ),
            Self::InvalidLutLayout { tag, a, b, size } => write!(
                f,
                "invalid .plm LUT header ({a}, {b}) for chunk {tag:?} of size {size}"
            ),
        }
    }
}

impl std::error::Error for PlmError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Vfs(e) => Some(e),
            Self::Wire(e) => Some(e),
            _ => None,
        }
    }
}

impl From<VfsError> for PlmError {
    fn from(e: VfsError) -> Self {
        Self::Vfs(e)
    }
}

impl From<WireError> for PlmError {
    fn from(e: WireError) -> Self {
        Self::Wire(e)
    }
}

/// 256-entry RGB888 palette (`PaletteData` / `PaletteObj`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Palette256 {
    pub rgb: [[u8; 3]; 256],
}

impl Default for Palette256 {
    fn default() -> Self {
        Self::default_retail()
    }
}

impl Palette256 {
    /// Linear `0..=255` grayscale ramp (`Palette_Gray`, `renderer.cpp:609-616`).
    #[must_use]
    pub const fn grayscale() -> Self {
        let mut rgb = [[0u8; 3]; 256];
        let mut i = 0usize;
        while i < 256 {
            let v = i as u8;
            rgb[i] = [v, v, v];
            i += 1;
        }
        Self { rgb }
    }

    /// Cluster default palette (`Palette_Gray` followed by `Palette_Defaults`,
    /// `framework.cpp:6159-6160` + `renderer.cpp:600-604`).
    #[must_use]
    pub const fn default_retail() -> Self {
        let mut pal = Self::grayscale();
        let mut i = 0usize;
        while i < RETAIL_DEFAULT_HEAD.len() {
            pal.rgb[i] = RETAIL_DEFAULT_HEAD[i];
            i += 1;
        }
        pal
    }

    /// Overwrites only indices `0..8` with the retail standard colors (`Palette_Defaults`).
    pub fn apply_defaults_head(&mut self) {
        self.rgb[..8].copy_from_slice(&RETAIL_DEFAULT_HEAD);
    }

    /// Returns the `RGB565`-packed color at `idx` (`framework.cpp:7395`).
    #[inline]
    #[must_use]
    pub const fn rgb565_at(&self, idx: u8) -> u16 {
        rgb888_to_rgb565(self.rgb[idx as usize])
    }

    /// Converts all 256 entries into `[r, g, b, 255]` `RGBA8`.
    #[must_use]
    pub const fn to_rgba_array(&self) -> [[u8; 4]; 256] {
        let mut out = [[0u8; 4]; 256];
        let mut i = 0usize;
        while i < 256 {
            let c = self.rgb[i];
            out[i] = [c[0], c[1], c[2], 255];
            i += 1;
        }
        out
    }

    /// Blends entries `first..=last` toward `target` using retail `Palette_Blend` (`renderer.cpp:1146-1167`).
    pub fn blend(&mut self, first: i32, last: i32, target: [u8; 3], alpha: i32) {
        let first = if first < 0 {
            0
        } else if first > 255 {
            return;
        } else {
            first
        };
        if last < 0 {
            return;
        }
        let last = last.min(255);
        if alpha <= 0 || alpha > 255 || first > last {
            return;
        }
        let r_term = i32::from(target[0]) * alpha;
        let g_term = i32::from(target[1]) * alpha;
        let b_term = i32::from(target[2]) * alpha;
        let inv = 255 - alpha;
        for p in &mut self.rgb[(first as usize)..=(last as usize)] {
            p[0] = ((i32::from(p[0]) * inv + r_term) >> 8) as u8;
            p[1] = ((i32::from(p[1]) * inv + g_term) >> 8) as u8;
            p[2] = ((i32::from(p[2]) * inv + b_term) >> 8) as u8;
        }
    }
}

/// Optional software LUT chunk stored inside a `.plm` file (`Plm_Tables`, `framework.cpp:4161-4187`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlmLutSet {
    pub wide_16bit: bool,
    pub table_count: usize,
    pub aux_param: i32,
    pub bytes_per_table: usize,
    pub data: Vec<u8>,
}

/// Parsed `.plm` file (`Palette_Load`, `framework.cpp:4193-4279`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlmFile {
    pub palette: Palette256,
    pub opacity: Option<PlmLutSet>,
    pub fog: Option<PlmLutSet>,
    pub intensity: Option<PlmLutSet>,
}

/// Loads and parses a `.plm` file via [`Vfs`].
pub fn load_plm(vfs: &dyn Vfs, path: &str) -> Result<PlmFile, PlmError> {
    let bytes = vfs.read(path)?;
    parse_plm(&bytes)
}

/// Parses a binary `.plm` stream (`"PLM\0"` + `u32` byte length + 4-byte-aligned chunks).
pub fn parse_plm(bytes: &[u8]) -> Result<PlmFile, PlmError> {
    let mut rd = LeReader::new(bytes);
    let hdr = ChunkHdr::decode_from(&mut rd)?;
    if &hdr.tag != b"PLM\0" {
        return Err(PlmError::InvalidMagic(hdr.tag));
    }
    let payload_len = hdr.size as usize;
    if payload_len > rd.remaining() {
        return Err(PlmError::TruncatedPayload {
            declared: payload_len,
            available: rd.remaining(),
        });
    }

    // `Palette_Construct` starts zeroed with `Palette_Defaults` on indices `0..8` (`renderer.cpp:511-534`).
    let mut palette = Palette256 { rgb: [[0; 3]; 256] };
    palette.apply_defaults_head();
    let mut opacity = None;
    let mut fog = None;
    let mut intensity = None;

    let body = rd.read_bytes(payload_len)?;
    let mut pos = 0usize;
    while pos < body.len() {
        if body.len() - pos < ChunkHdr::WIRE_SIZE {
            let mut tag = [0u8; 4];
            let rem = body.len() - pos;
            tag[..rem.min(4)].copy_from_slice(&body[pos..pos + rem.min(4)]);
            return Err(PlmError::TruncatedChunk {
                tag,
                size: ChunkHdr::WIRE_SIZE,
                available: rem,
            });
        }
        let mut cr = LeReader::new(&body[pos..]);
        let ch = ChunkHdr::decode_from(&mut cr)?;
        let size = ch.size as usize;
        let padded = size
            .checked_add(3)
            .map(|v| v & !3)
            .ok_or(PlmError::TruncatedChunk {
                tag: ch.tag,
                size,
                available: body.len() - pos - ChunkHdr::WIRE_SIZE,
            })?;
        let data_start = pos + ChunkHdr::WIRE_SIZE;
        if body.len() - data_start < padded {
            return Err(PlmError::TruncatedChunk {
                tag: ch.tag,
                size: padded,
                available: body.len() - data_start,
            });
        }
        let chunk_bytes = &body[data_start..data_start + size];

        match &ch.tag {
            b"PALT" => {
                let count = (size / 3).min(256);
                for i in 0..count {
                    palette.rgb[i] = [
                        chunk_bytes[i * 3],
                        chunk_bytes[i * 3 + 1],
                        chunk_bytes[i * 3 + 2],
                    ];
                }
            }
            b"OPAC" | b"OP16" => {
                let wide = &ch.tag == b"OP16";
                opacity = Some(parse_lut_chunk(
                    ch.tag,
                    chunk_bytes,
                    wide,
                    LutKind::Opacity,
                )?);
            }
            b"FOG\0" | b"FO16" => {
                let wide = &ch.tag == b"FO16";
                fog = Some(parse_lut_chunk(ch.tag, chunk_bytes, wide, LutKind::Fog)?);
            }
            b"INTE" | b"IN16" => {
                let wide = &ch.tag == b"IN16";
                intensity = Some(parse_lut_chunk(
                    ch.tag,
                    chunk_bytes,
                    wide,
                    LutKind::Intensity,
                )?);
            }
            _ => {}
        }

        pos = data_start + padded;
    }

    Ok(PlmFile {
        palette,
        opacity,
        fog,
        intensity,
    })
}

#[derive(Clone, Copy)]
enum LutKind {
    Opacity,
    Fog,
    Intensity,
}

fn parse_lut_chunk(
    tag: [u8; 4],
    chunk_bytes: &[u8],
    wide: bool,
    kind: LutKind,
) -> Result<PlmLutSet, PlmError> {
    if chunk_bytes.len() < PlmLutHdr::WIRE_SIZE {
        return Err(PlmError::InvalidLutLayout {
            tag,
            a: 0,
            b: 0,
            size: chunk_bytes.len(),
        });
    }
    let mut rd = LeReader::new(chunk_bytes);
    let hdr = PlmLutHdr::decode_from(&mut rd)?;
    let (table_count_i32, aux_param, bytes_per_table) = match kind {
        LutKind::Opacity => {
            if hdr.a < 0 || hdr.b < 0 {
                return Err(PlmError::InvalidLutLayout {
                    tag,
                    a: hdr.a,
                    b: hdr.b,
                    size: chunk_bytes.len(),
                });
            }
            let shift = if wide { 16u32 } else { 8u32 };
            let bpt = (hdr.b as usize)
                .checked_shl(shift)
                .ok_or(PlmError::InvalidLutLayout {
                    tag,
                    a: hdr.a,
                    b: hdr.b,
                    size: chunk_bytes.len(),
                })?;
            (hdr.a, hdr.b, bpt)
        }
        LutKind::Fog | LutKind::Intensity => {
            if hdr.b < 0 {
                return Err(PlmError::InvalidLutLayout {
                    tag,
                    a: hdr.a,
                    b: hdr.b,
                    size: chunk_bytes.len(),
                });
            }
            let bpt = if wide { 65_536usize } else { 256usize };
            (hdr.b, hdr.a, bpt)
        }
    };

    let table_count = table_count_i32 as usize;
    let data_bytes =
        table_count
            .checked_mul(bytes_per_table)
            .ok_or(PlmError::InvalidLutLayout {
                tag,
                a: hdr.a,
                b: hdr.b,
                size: chunk_bytes.len(),
            })?;
    if rd.remaining() < data_bytes {
        return Err(PlmError::InvalidLutLayout {
            tag,
            a: hdr.a,
            b: hdr.b,
            size: chunk_bytes.len(),
        });
    }

    Ok(PlmLutSet {
        wide_16bit: wide,
        table_count,
        aux_param,
        bytes_per_table,
        data: rd.read_bytes(data_bytes)?.to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn default_grayscale_blend_and_rgb565_match_retail() {
        let def = Palette256::default_retail();
        assert_eq!(def.rgb[0], [0, 0, 0]);
        assert_eq!(def.rgb[4], [255, 255, 255]);
        assert_eq!(def.rgb[5], [255, 0, 0]);
        assert_eq!(def.rgb[7], [0, 0, 255]);
        assert_eq!(def.rgb[8], [8, 8, 8]);
        assert_eq!(def.rgb[200], [200, 200, 200]);
        assert_eq!(def.rgb565_at(5), 0xF800);
        assert_eq!(def.rgb565_at(6), 0x07E0);
        assert_eq!(def.rgb565_at(7), 0x001F);

        let mut blended = Palette256::grayscale();
        blended.blend(10, 10, [255, 0, 128], 128);
        // `(10 * (255 - 128) + target * 128) >> 8`
        assert_eq!(
            blended.rgb[10],
            [
                ((10 * 127 + 255 * 128) >> 8) as u8,
                ((10 * 127) >> 8) as u8,
                ((10 * 127 + 128 * 128) >> 8) as u8,
            ]
        );
        // No-op edge cases
        let snap = blended;
        blended.blend(20, 10, [255, 255, 255], 100);
        blended.blend(0, 10, [255, 255, 255], 0);
        blended.blend(0, 10, [255, 255, 255], 256);
        assert_eq!(blended, snap);
    }

    #[test]
    fn parse_synthetic_and_malformed_plm_chunks() {
        let mut buf = Vec::new();
        // Build PALT (9 bytes -> padded to 12) + OPAC (hdr 2,1,256 -> 12 + 512) + INTE (hdr 0,2,256 -> 12 + 512)
        let mut body = Vec::new();
        body.extend_from_slice(b"PALT");
        body.extend_from_slice(&9u32.to_le_bytes());
        body.extend_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80, 90, 0, 0, 0]);

        body.extend_from_slice(b"OPAC");
        body.extend_from_slice(&(12u32 + 512).to_le_bytes());
        body.extend_from_slice(&2i32.to_le_bytes());
        body.extend_from_slice(&1i32.to_le_bytes());
        body.extend_from_slice(&256i32.to_le_bytes());
        body.extend_from_slice(&vec![0xAA; 512]);

        body.extend_from_slice(b"INTE");
        body.extend_from_slice(&(12u32 + 512).to_le_bytes());
        body.extend_from_slice(&0i32.to_le_bytes());
        body.extend_from_slice(&2i32.to_le_bytes());
        body.extend_from_slice(&256i32.to_le_bytes());
        body.extend_from_slice(&vec![0x55; 512]);

        buf.extend_from_slice(b"PLM\0");
        buf.extend_from_slice(&(body.len() as u32).to_le_bytes());
        buf.extend_from_slice(&body);

        let plm = parse_plm(&buf).expect("parse synthetic plm");
        assert_eq!(plm.palette.rgb[0], [10, 20, 30]);
        assert_eq!(plm.palette.rgb[1], [40, 50, 60]);
        assert_eq!(plm.palette.rgb[2], [70, 80, 90]);
        assert_eq!(plm.palette.rgb[4], [255, 255, 255]); // default head preserved past count=3
        let opac = plm.opacity.expect("opac");
        assert_eq!(opac.table_count, 2);
        assert_eq!(opac.bytes_per_table, 256);
        let inte = plm.intensity.expect("inte");
        assert_eq!(inte.table_count, 2);
        assert_eq!(inte.bytes_per_table, 256);

        // Bad magic and truncated payload errors
        assert!(matches!(
            parse_plm(b"BAD!\x00\x00\x00\x00"),
            Err(PlmError::InvalidMagic(_))
        ));
        assert!(matches!(
            parse_plm(b"PLM\0\x20\x00\x00\x00"),
            Err(PlmError::TruncatedPayload { .. })
        ));
    }

    #[test]
    fn retail_palettefiles_all_decode_including_load_res_luts() {
        let game_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        if !game_dir.is_dir() {
            return;
        }
        let mut files = Vec::new();
        crate::collect_ext(&game_dir, "res", &mut files);
        files.sort();
        let mut total_palettes = 0usize;
        let mut saw_load_luts = false;
        for path in &files {
            let data = std::fs::read(path).expect("read .res");
            let parsed = crate::scene_res::parse_scene_res(&data).expect("parse .res");
            for idx in 0..parsed.palette_files.len() {
                if parsed.palette_files[idx].payload.is_some() {
                    let plm = parsed
                        .decode_palette_payload(&data, idx)
                        .expect("decode embedded plm")
                        .expect("some plm");
                    total_palettes += 1;
                    if let (Some(op), Some(inte)) = (&plm.opacity, &plm.intensity) {
                        assert!(op.table_count > 0);
                        assert!(inte.table_count > 0);
                        saw_load_luts = true;
                    }
                }
            }
        }
        assert_eq!(total_palettes, 4);
        assert!(saw_load_luts, "expected LOAD.RES OPAC + INTE LUTs");
    }
}
