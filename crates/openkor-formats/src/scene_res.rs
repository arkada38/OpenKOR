//! Pure-Rust retail scene `.res` / `.rmp` resource pack and `Material_Read`
//! parser (`Image_ReadResources` in `src/engine/framework.cpp`, `Material_Read`
//! and `Clu5ea830_Construct` in `src/engine/clusters.cpp`).
//!
//! Supports both retail binary NUL-delimited packs (with embedded `<i32 size>`
//! payloads stored as zero-copy `Range<usize>` byte spans) and plain-text line
//! packs. All names and attribute strings are decoded from CP1251 to UTF-8.

use std::fmt;
use std::ops::Range;

use openkor_vfs::{Vfs, VfsError};

use crate::cp1251::decode_cp1251;

/// Exact retail `pi / 180` constant from `Material_Read` (`clusters.cpp:1562`).
const MATERIAL_DEG_TO_RAD: f64 = f64::from_bits(0x3f91_df46_9d35_3918);

/// Framing mode for scene `.res`/`.rmp` files (`Image_ReadResources` `mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SceneResMode {
    /// NUL-terminated lines with embedded `<i32 size><payload>` blobs (`mode != 0`).
    Binary,
    /// Newline-delimited plain text referencing external files (`mode == 0`).
    Text,
}

/// Typed errors returned while parsing a scene `.res`/`.rmp` pack.
#[derive(Debug)]
pub enum SceneResError {
    Vfs(VfsError),
    InvalidCount {
        section: &'static str,
        token: String,
    },
    UnexpectedEof {
        section: &'static str,
        offset: usize,
    },
    InvalidPayloadSize {
        section: &'static str,
        size: i32,
        remaining: usize,
        offset: usize,
    },
    UnknownSection {
        keyword: String,
        offset: usize,
    },
}

impl fmt::Display for SceneResError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vfs(e) => write!(f, "VFS error reading scene .res: {e}"),
            Self::InvalidCount { section, token } => {
                write!(f, "invalid count in {section}: {token:?}")
            }
            Self::UnexpectedEof { section, offset } => {
                write!(
                    f,
                    "unexpected EOF in scene .res section {section} at byte {offset}"
                )
            }
            Self::InvalidPayloadSize {
                section,
                size,
                remaining,
                offset,
            } => write!(
                f,
                "invalid payload size {size} in {section} at byte {offset} ({remaining} remaining)"
            ),
            Self::UnknownSection { keyword, offset } => {
                write!(
                    f,
                    "unknown scene .res section keyword {keyword:?} at byte {offset}"
                )
            }
        }
    }
}

impl std::error::Error for SceneResError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Vfs(e) => Some(e),
            _ => None,
        }
    }
}

impl From<VfsError> for SceneResError {
    fn from(e: VfsError) -> Self {
        Self::Vfs(e)
    }
}

/// Parsed scene `.res`/`.rmp` resource pack.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneResFile {
    pub mode: SceneResMode,
    pub colors: Vec<String>,
    pub effects: Vec<EffectEntry>,
    pub sound_files: Vec<SoundFileEntry>,
    pub sounds: Vec<SoundAliasEntry>,
    pub mask_files: Vec<MaskFileEntry>,
    pub texture_files: Vec<TextureFileEntry>,
    pub materials: Vec<MaterialEntry>,
    pub palette_files: Vec<PaletteFileEntry>,
    pub back_files: Vec<BackFileEntry>,
}

/// Entry from the `EFFECTS` section (`name` + remainder text).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectEntry {
    pub name: String,
    pub text: String,
}

/// Entry from `SOUNDFILES`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SoundFileEntry {
    pub name: String,
    pub noload: bool,
    pub payload: Option<Range<usize>>,
}

/// Entry from `SOUNDS` (`name` + 0-based sample index `atoi(tok) - 1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SoundAliasEntry {
    pub name: String,
    pub sample_index: i32,
}

/// Entry from `MASKFILES`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaskFileEntry {
    pub name: String,
    pub noload: bool,
    pub payload: Option<Range<usize>>,
}

/// Entry from `TEXTUREFILES`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextureFileEntry {
    pub name: String,
    pub noload: bool,
    pub memfix: bool,
    pub bumpcoord: bool,
    pub extra_param: i32,
    pub payload: Option<Range<usize>>,
}

/// Entry from `MATERIALS` (`name` + raw attribute line + parsed `MaterialSpec`).
#[derive(Debug, Clone, PartialEq)]
pub struct MaterialEntry {
    pub name: String,
    pub raw_spec: String,
    pub spec: MaterialSpec,
}

/// Entry from `PALETTEFILES`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PaletteFileEntry {
    pub name: String,
    pub payload: Option<Range<usize>>,
}

/// Entry from `BACKFILES`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackFileEntry {
    pub name: String,
    pub noload: bool,
    pub payload: Option<Range<usize>>,
}

/// Parsed material attributes matching `CluMaterial` + `Material_Read`
/// (`src/engine/clusters.cpp:763-788, 1560-1680`).
#[derive(Debug, Clone, PartialEq)]
pub struct MaterialSpec {
    pub flags: u32,
    pub color: i32,
    pub tex_idx: i32,
    pub mask_idx: i32,
    pub env_kind: i32,
    pub coord_idx: i32,
    pub att_idx: i32,
    pub par_idx: i32,
    pub power: i32,
    pub alpha: f32,
    pub specular: f32,
    pub reflect: f32,
    pub scale_u: f32,
    pub scale_v: f32,
    pub move_u: f32,
    pub move_v: f32,
    pub rot_rate: f32,
    pub rot_point_u: f32,
    pub rot_point_v: f32,
    pub b120: u8,
}

impl Default for MaterialSpec {
    fn default() -> Self {
        // Matches `Clu5ea830_Construct` (`src/engine/clusters.cpp:763-788`).
        Self {
            flags: 0,
            color: 0,
            tex_idx: 0,
            mask_idx: 0,
            env_kind: 0,
            coord_idx: 0,
            att_idx: -1,
            par_idx: -1,
            power: 0,
            alpha: 0.0,
            specular: 0.0,
            reflect: 0.0,
            scale_u: 1.0,
            scale_v: 1.0,
            move_u: 0.0,
            move_v: 0.0,
            rot_rate: 0.0,
            rot_point_u: 0.0,
            rot_point_v: 0.0,
            b120: 238,
        }
    }
}

impl SceneResFile {
    /// Decodes an embedded `TEXTUREFILES` payload from `pack_bytes` (`None` when the entry has no embedded blob).
    pub fn decode_texture_payload(
        &self,
        pack_bytes: &[u8],
        index: usize,
    ) -> Result<Option<crate::txr::TxrImage>, crate::txr::TxrError> {
        let Some(entry) = self.texture_files.get(index) else {
            return Ok(None);
        };
        let Some(ref range) = entry.payload else {
            return Ok(None);
        };
        let slice = pack_bytes
            .get(range.clone())
            .ok_or(crate::txr::TxrError::TruncatedChunk {
                tag: *b"TXR\0",
                size: range.end,
                available: pack_bytes.len(),
            })?;
        crate::txr::parse_txr(slice, entry.bumpcoord).map(Some)
    }

    /// Decodes an embedded `BACKFILES` payload from `pack_bytes` (`None` when the entry has no embedded blob).
    pub fn decode_back_payload(
        &self,
        pack_bytes: &[u8],
        index: usize,
    ) -> Result<Option<crate::txr::TxrImage>, crate::txr::TxrError> {
        let Some(entry) = self.back_files.get(index) else {
            return Ok(None);
        };
        let Some(ref range) = entry.payload else {
            return Ok(None);
        };
        let slice = pack_bytes
            .get(range.clone())
            .ok_or(crate::txr::TxrError::TruncatedChunk {
                tag: *b"BACK",
                size: range.end,
                available: pack_bytes.len(),
            })?;
        crate::txr::parse_txr(slice, false).map(Some)
    }

    /// Decodes an embedded `MASKFILES` payload from `pack_bytes` (`None` when the entry has no embedded blob).
    pub fn decode_mask_payload(
        &self,
        pack_bytes: &[u8],
        index: usize,
    ) -> Result<Option<crate::msk::MskImage>, crate::msk::MskError> {
        let Some(entry) = self.mask_files.get(index) else {
            return Ok(None);
        };
        let Some(ref range) = entry.payload else {
            return Ok(None);
        };
        let slice = pack_bytes
            .get(range.clone())
            .ok_or(crate::msk::MskError::Wire(
                crate::wire::WireError::UnexpectedEof {
                    expected: range.end,
                    remaining: pack_bytes.len(),
                },
            ))?;
        crate::msk::parse_msk(slice).map(Some)
    }

    /// Decodes an embedded `PALETTEFILES` payload from `pack_bytes` (`None` when the entry has no embedded blob).
    pub fn decode_palette_payload(
        &self,
        pack_bytes: &[u8],
        index: usize,
    ) -> Result<Option<crate::plm::PlmFile>, crate::plm::PlmError> {
        let Some(entry) = self.palette_files.get(index) else {
            return Ok(None);
        };
        let Some(ref range) = entry.payload else {
            return Ok(None);
        };
        let slice =
            pack_bytes
                .get(range.clone())
                .ok_or(crate::plm::PlmError::TruncatedPayload {
                    declared: range.end,
                    available: pack_bytes.len(),
                })?;
        crate::plm::parse_plm(slice).map(Some)
    }
}

/// Resolves a scene/module resource pack in retail `OpenAndLoadModuleRes`
/// extension priority (`.rmp` -> `.res` -> `.pro`), matching only non-directory entries.
#[must_use]
pub fn resolve_scene_res_path(vfs: &dyn Vfs, stem: &str) -> Option<String> {
    for ext in ["rmp", "res", "pro"] {
        let cand = format!("{stem}.{ext}");
        if vfs.stat(&cand).is_ok_and(|meta| !meta.is_dir) {
            return Some(cand);
        }
    }
    None
}

/// Loads and parses a scene `.res`/`.rmp` pack through [`Vfs`].
pub fn load_scene_res(vfs: &dyn Vfs, path: &str) -> Result<SceneResFile, SceneResError> {
    let bytes = vfs.read(path)?;
    parse_scene_res(&bytes)
}

/// Parses a scene `.res`/`.rmp` pack, auto-detecting binary NUL-delimited mode
/// vs plain-text newline mode.
pub fn parse_scene_res(bytes: &[u8]) -> Result<SceneResFile, SceneResError> {
    let mode = detect_mode(bytes);
    parse_scene_res_with_mode(bytes, mode)
}

/// Parses a scene `.res`/`.rmp` pack with an explicit framing mode.
pub fn parse_scene_res_with_mode(
    bytes: &[u8],
    mode: SceneResMode,
) -> Result<SceneResFile, SceneResError> {
    let mut cur = ResCursor {
        bytes,
        pos: 0,
        mode,
    };
    let mut out = SceneResFile {
        mode,
        colors: Vec::new(),
        effects: Vec::new(),
        sound_files: Vec::new(),
        sounds: Vec::new(),
        mask_files: Vec::new(),
        texture_files: Vec::new(),
        materials: Vec::new(),
        palette_files: Vec::new(),
        back_files: Vec::new(),
    };

    while let Some((line_off, line)) = cur.next_nonempty_line() {
        let mut tok_cur = TokenCursor::new(&line);
        let Some(key_bytes) = tok_cur.next_token() else {
            continue;
        };
        let key = decode_cp1251(key_bytes);

        match key.as_str() {
            "COLORS" => {
                let n = parse_count("COLORS", tok_cur.next_token())?;
                for _ in 0..n {
                    let (_, entry_line) = cur.require_nonempty_line("COLORS")?;
                    out.colors.push(decode_cp1251(&entry_line));
                }
            }
            "EFFECTS" => {
                let n = parse_count("EFFECTS", tok_cur.next_token())?;
                for _ in 0..n {
                    let (_, entry_line) = cur.require_nonempty_line("EFFECTS")?;
                    let mut ec = TokenCursor::new(&entry_line);
                    let name = decode_cp1251(ec.next_token().unwrap_or(&[]));
                    let text = decode_cp1251(ec.remainder());
                    out.effects.push(EffectEntry { name, text });
                }
            }
            "SOUNDFILES" => {
                let n = parse_count("SOUNDFILES", tok_cur.next_token())?;
                for _ in 0..n {
                    let (_, entry_line) = cur.require_nonempty_line("SOUNDFILES")?;
                    let mut ec = TokenCursor::new(&entry_line);
                    let name = decode_cp1251(ec.next_token().unwrap_or(&[]));
                    let noload = ec.next_token() == Some(b"noload".as_slice());
                    let payload = cur.read_optional_payload("SOUNDFILES")?;
                    out.sound_files.push(SoundFileEntry {
                        name,
                        noload,
                        payload,
                    });
                }
            }
            "SOUNDS" => {
                let n = parse_count("SOUNDS", tok_cur.next_token())?;
                for _ in 0..n {
                    let (_, entry_line) = cur.require_nonempty_line("SOUNDS")?;
                    let mut ec = TokenCursor::new(&entry_line);
                    let name = decode_cp1251(ec.next_token().unwrap_or(&[]));
                    let idx_raw = ec.next_token().map(parse_c_atoi).unwrap_or(0);
                    out.sounds.push(SoundAliasEntry {
                        name,
                        sample_index: idx_raw.saturating_sub(1),
                    });
                }
            }
            "MASKFILES" => {
                let n = parse_count("MASKFILES", tok_cur.next_token())?;
                for _ in 0..n {
                    let (_, entry_line) = cur.require_nonempty_line("MASKFILES")?;
                    let mut ec = TokenCursor::new(&entry_line);
                    let name = decode_cp1251(ec.next_token().unwrap_or(&[]));
                    let noload = ec.next_token() == Some(b"noload".as_slice());
                    let payload = cur.read_optional_payload("MASKFILES")?;
                    out.mask_files.push(MaskFileEntry {
                        name,
                        noload,
                        payload,
                    });
                }
            }
            "TEXTUREFILES" => {
                let n = parse_count("TEXTUREFILES", tok_cur.next_token())?;
                for _ in 0..n {
                    let (_, entry_line) = cur.require_nonempty_line("TEXTUREFILES")?;
                    let mut ec = TokenCursor::new(&entry_line);
                    let name = decode_cp1251(ec.next_token().unwrap_or(&[]));
                    let t = ec.next_token();
                    let payload = cur.read_optional_payload("TEXTUREFILES")?;
                    let (noload, memfix, bumpcoord, extra_param) = match t {
                        Some(b"noload") => {
                            let t3 = ec.next_token();
                            let memfix = t3 == Some(b"memfix".as_slice());
                            (true, memfix, false, 0)
                        }
                        Some(b"memfix") => (false, true, false, 0),
                        Some(b"bumpcoord") => (false, false, true, 0),
                        Some(other) => (false, false, false, parse_c_atoi(other)),
                        None => (false, false, false, 0),
                    };
                    out.texture_files.push(TextureFileEntry {
                        name,
                        noload,
                        memfix,
                        bumpcoord,
                        extra_param,
                        payload,
                    });
                }
            }
            "MATERIALS" => {
                let n = parse_count("MATERIALS", tok_cur.next_token())?;
                for _ in 0..n {
                    let (_, entry_line) = cur.require_nonempty_line("MATERIALS")?;
                    let mut ec = TokenCursor::new(&entry_line);
                    let name = decode_cp1251(ec.next_token().unwrap_or(&[]));
                    let raw_spec = decode_cp1251(ec.remainder());
                    let spec = parse_material_spec(&raw_spec, true);
                    out.materials.push(MaterialEntry {
                        name,
                        raw_spec,
                        spec,
                    });
                }
            }
            "PALETTEFILES" => {
                let n = parse_count("PALETTEFILES", tok_cur.next_token())?;
                for _ in 0..n {
                    let (_, entry_line) = cur.require_nonempty_line("PALETTEFILES")?;
                    let mut ec = TokenCursor::new(&entry_line);
                    let name = decode_cp1251(ec.next_token().unwrap_or(&[]));
                    let payload = cur.read_optional_payload("PALETTEFILES")?;
                    out.palette_files.push(PaletteFileEntry { name, payload });
                }
            }
            "BACKFILES" => {
                let n = parse_count("BACKFILES", tok_cur.next_token())?;
                for _ in 0..n {
                    let (_, entry_line) = cur.require_nonempty_line("BACKFILES")?;
                    let mut ec = TokenCursor::new(&entry_line);
                    let name = decode_cp1251(ec.next_token().unwrap_or(&[]));
                    let noload = ec.next_token() == Some(b"noload".as_slice());
                    let payload = cur.read_optional_payload("BACKFILES")?;
                    out.back_files.push(BackFileEntry {
                        name,
                        noload,
                        payload,
                    });
                }
            }
            _ => {
                return Err(SceneResError::UnknownSection {
                    keyword: key,
                    offset: line_off,
                });
            }
        }
    }

    Ok(out)
}

/// Parses a retail material attribute string matching `Material_Read`
/// (`src/engine/clusters.cpp:1560-1680`).
#[must_use]
pub fn parse_material_spec(text: &str, has_d3d_device: bool) -> MaterialSpec {
    let cleaned: String = text
        .chars()
        .map(|c| if c == '"' { ' ' } else { c })
        .collect();
    let mut cur = TokenCursor::new(cleaned.as_bytes());
    let mut out = MaterialSpec::default();

    while let Some(tok_bytes) = cur.next_token() {
        let Ok(tok) = std::str::from_utf8(tok_bytes) else {
            continue;
        };
        match tok {
            "col" => {
                if let Some(t) = cur.next_token() {
                    out.color = parse_c_atoi(t).saturating_sub(1);
                }
            }
            "tex" | "ttx" | "itx" => {
                let flag = match tok {
                    "tex" => 1u32,
                    "ttx" => 3u32,
                    "itx" => 65u32,
                    _ => 0,
                };
                out.flags |= flag;
                if let Some(t) = cur.next_token() {
                    out.tex_idx = parse_c_atoi(t).saturating_sub(1);
                }
            }
            "msk" => {
                out.flags |= 16;
                if let Some(t) = cur.next_token() {
                    out.mask_idx = parse_c_atoi(t).saturating_sub(1);
                }
            }
            "transp" => {
                out.flags |= 32;
                if !has_d3d_device {
                    out.flags |= 384;
                }
                if let Some(t) = cur.next_token() {
                    out.alpha = parse_c_atof(t) as f32;
                }
            }
            "specular" => {
                if let Some(t) = cur.next_token() {
                    out.specular = parse_c_atof(t) as f32;
                }
            }
            "reflect" => {
                if let Some(t) = cur.next_token() {
                    out.reflect = parse_c_atof(t) as f32;
                }
                out.flags |= 0x2000;
            }
            "alphamirr" => out.flags |= 0x4000,
            "wave" => out.flags |= 0x10_0000,
            "bumpcoord" => out.flags |= 0x8_0000,
            "power" => {
                if let Some(t) = cur.next_token() {
                    out.power = parse_c_atoi(t);
                }
            }
            "usecol" => out.flags |= 0x1000,
            "env" => {
                if let Some(t) = cur.next_token() {
                    out.scale_u = parse_c_atof(t) as f32;
                }
                if let Some(t) = cur.next_token() {
                    out.scale_v = parse_c_atof(t) as f32;
                }
                out.env_kind = 0;
                out.flags |= 0x800;
            }
            other if other.starts_with("env") => {
                let b = other.as_bytes();
                out.env_kind = if b.len() > 3 {
                    i32::from(b[3]) - i32::from(b'0')
                } else {
                    0
                };
                if let Some(t) = cur.next_token() {
                    out.scale_u = parse_c_atof(t) as f32;
                }
                if let Some(t) = cur.next_token() {
                    out.scale_v = parse_c_atof(t) as f32;
                }
                out.flags |= 0x800;
            }
            "coord" => {
                if let Some(t) = cur.next_token() {
                    out.coord_idx = parse_c_atoi(t).saturating_sub(1);
                }
            }
            "att" => {
                if let Some(t) = cur.next_token() {
                    out.att_idx = parse_c_atoi(t).saturating_sub(1);
                    out.flags |= 0x400;
                }
            }
            "par" => {
                if let Some(t) = cur.next_token() {
                    out.par_idx = parse_c_atoi(t).saturating_sub(1);
                }
            }
            "move" => {
                out.flags |= 4;
                if let Some(t) = cur.next_token() {
                    out.move_u = parse_c_atof(t) as f32;
                }
                if let Some(t) = cur.next_token() {
                    out.move_v = parse_c_atof(t) as f32;
                }
            }
            "RotPoint" => {
                if let Some(t) = cur.next_token() {
                    out.rot_point_u = parse_c_atof(t) as f32;
                }
                if let Some(t) = cur.next_token() {
                    out.rot_point_v = parse_c_atof(t) as f32;
                }
            }
            "rot" => {
                out.flags |= 8;
                if let Some(t) = cur.next_token() {
                    out.rot_rate = (parse_c_atof(t) * MATERIAL_DEG_TO_RAD) as f32;
                }
            }
            "noz" => out.flags |= 0x80,
            "nof" => out.flags |= 0x100,
            "notile" => out.flags |= 0x200,
            "notileu" => out.flags |= 0x8000,
            "notilev" => out.flags |= 0x1_0000,
            _ => {}
        }
    }

    out
}

/// Computes the retail `mat_road*` lookup slot (`0..6`) matching
/// `Image_ReadResources` (`src/engine/framework.cpp:6689-6696`).
///
/// `"mat_road"` → `Some(0)`, `"mat_road0"` → `Some(1)` .. `"mat_road4"` → `Some(5)`.
#[must_use]
pub fn road_material_slot(name: &str) -> Option<usize> {
    let b = name.as_bytes();
    if b.len() < 8 || &b[..8] != b"mat_road" {
        return None;
    }
    let mut c = b.get(8).copied().unwrap_or(0) as i8 as i32;
    if c > 0 {
        c -= 47;
    }
    if (0..6).contains(&c) {
        Some(c as usize)
    } else {
        None
    }
}

fn detect_mode(bytes: &[u8]) -> SceneResMode {
    let probe_len = bytes.len().min(64);
    for &b in &bytes[..probe_len] {
        if b == 0 {
            return SceneResMode::Binary;
        }
        if b == b'\n' || b == b'\r' {
            return SceneResMode::Text;
        }
    }
    if bytes.contains(&0) {
        SceneResMode::Binary
    } else {
        SceneResMode::Text
    }
}

struct ResCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
    mode: SceneResMode,
}

impl<'a> ResCursor<'a> {
    fn read_line(&mut self) -> Option<(usize, Vec<u8>)> {
        if self.pos >= self.bytes.len() {
            return None;
        }
        let start = self.pos;
        match self.mode {
            SceneResMode::Binary => {
                let mut end = start;
                while end < self.bytes.len() && self.bytes[end] != 0 {
                    end += 1;
                }
                let slice = self.bytes[start..end].to_vec();
                self.pos = if end < self.bytes.len() { end + 1 } else { end };
                Some((start, slice))
            }
            SceneResMode::Text => {
                let mut end = start;
                while end < self.bytes.len() && self.bytes[end] != b'\n' {
                    end += 1;
                }
                let line_end = if end > start && self.bytes[end - 1] == b'\r' {
                    end - 1
                } else {
                    end
                };
                let slice = self.bytes[start..line_end].to_vec();
                self.pos = if end < self.bytes.len() { end + 1 } else { end };
                Some((start, slice))
            }
        }
    }

    fn next_nonempty_line(&mut self) -> Option<(usize, Vec<u8>)> {
        while let Some((off, line)) = self.read_line() {
            if TokenCursor::new(&line).next_token().is_some() {
                return Some((off, line));
            }
        }
        None
    }

    fn require_nonempty_line(
        &mut self,
        section: &'static str,
    ) -> Result<(usize, Vec<u8>), SceneResError> {
        self.next_nonempty_line()
            .ok_or(SceneResError::UnexpectedEof {
                section,
                offset: self.pos,
            })
    }

    fn read_optional_payload(
        &mut self,
        section: &'static str,
    ) -> Result<Option<Range<usize>>, SceneResError> {
        if self.mode == SceneResMode::Text {
            return Ok(None);
        }
        if self.bytes.len().saturating_sub(self.pos) < 4 {
            return Err(SceneResError::UnexpectedEof {
                section,
                offset: self.pos,
            });
        }
        let size = i32::from_le_bytes([
            self.bytes[self.pos],
            self.bytes[self.pos + 1],
            self.bytes[self.pos + 2],
            self.bytes[self.pos + 3],
        ]);
        let size_off = self.pos;
        self.pos += 4;
        let rem = self.bytes.len() - self.pos;
        if size < 0 || (size as usize) > rem {
            return Err(SceneResError::InvalidPayloadSize {
                section,
                size,
                remaining: rem,
                offset: size_off,
            });
        }
        let start = self.pos;
        let end = start + size as usize;
        self.pos = end;
        Ok(Some(start..end))
    }
}

/// Exact mirror of `NextToken` (`src/engine/legacy_runtime_thunks.cpp:728-758`):
/// skips `' '` and `'\t'`, stops at any byte `< 32`, reads bytes `> 32`.
pub(crate) struct TokenCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
    exhausted: bool,
}

impl<'a> TokenCursor<'a> {
    pub(crate) const fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            pos: 0,
            exhausted: false,
        }
    }

    pub(crate) fn next_token(&mut self) -> Option<&'a [u8]> {
        if self.exhausted {
            return None;
        }
        while self.pos < self.bytes.len()
            && (self.bytes[self.pos] == b' ' || self.bytes[self.pos] == b'\t')
        {
            self.pos += 1;
        }
        if self.pos >= self.bytes.len() || self.bytes[self.pos] < 32 {
            self.exhausted = true;
            return None;
        }
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos] > 32 {
            self.pos += 1;
        }
        let tok = &self.bytes[start..self.pos];
        if self.pos >= self.bytes.len()
            || (self.bytes[self.pos] != b' ' && self.bytes[self.pos] != b'\t')
        {
            self.exhausted = true;
            return Some(tok);
        }
        self.pos += 1;
        if self.pos < self.bytes.len() && self.bytes[self.pos] < 32 && self.bytes[self.pos] != b'\t'
        {
            self.exhausted = true;
        }
        Some(tok)
    }

    pub(crate) fn remainder(&self) -> &'a [u8] {
        if self.exhausted || self.pos >= self.bytes.len() {
            &[]
        } else {
            &self.bytes[self.pos..]
        }
    }
}

fn parse_count(section: &'static str, tok: Option<&[u8]>) -> Result<usize, SceneResError> {
    let Some(bytes) = tok else {
        return Err(SceneResError::InvalidCount {
            section,
            token: String::new(),
        });
    };
    let s = decode_cp1251(bytes);
    let val = s.parse::<i32>().map_err(|_| SceneResError::InvalidCount {
        section,
        token: s.clone(),
    })?;
    if val < 0 {
        return Err(SceneResError::InvalidCount { section, token: s });
    }
    Ok(val as usize)
}

fn parse_c_atoi(bytes: &[u8]) -> i32 {
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    let sign = if i < bytes.len() && bytes[i] == b'-' {
        i += 1;
        -1i64
    } else {
        if i < bytes.len() && bytes[i] == b'+' {
            i += 1;
        }
        1i64
    };
    let mut acc = 0i64;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        acc = acc
            .saturating_mul(10)
            .saturating_add(i64::from(bytes[i] - b'0'));
        i += 1;
    }
    (acc * sign).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

fn parse_c_atof(bytes: &[u8]) -> f64 {
    let s = std::str::from_utf8(bytes).unwrap_or("");
    let trimmed = s.trim_start();
    // Parse leading float prefix matching C `atof`.
    let mut end = 0;
    let b = trimmed.as_bytes();
    if end < b.len() && (b[end] == b'+' || b[end] == b'-') {
        end += 1;
    }
    while end < b.len() && b[end].is_ascii_digit() {
        end += 1;
    }
    if end < b.len() && b[end] == b'.' {
        end += 1;
        while end < b.len() && b[end].is_ascii_digit() {
            end += 1;
        }
    }
    if end < b.len() && (b[end] == b'e' || b[end] == b'E') {
        let exp_start = end;
        end += 1;
        if end < b.len() && (b[end] == b'+' || b[end] == b'-') {
            end += 1;
        }
        let digits_start = end;
        while end < b.len() && b[end].is_ascii_digit() {
            end += 1;
        }
        if end == digits_start {
            end = exp_start;
        }
    }
    trimmed[..end].parse::<f64>().unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn material_spec_defaults_and_flags_match_material_read() {
        let def = MaterialSpec::default();
        assert_eq!(def.att_idx, -1);
        assert_eq!(def.par_idx, -1);
        assert_eq!(def.scale_u, 1.0);
        assert_eq!(def.scale_v, 1.0);
        assert_eq!(def.b120, 238);

        let mat = parse_material_spec(
            "\"tex 3 msk 2 col 5 transp 0.5 specular 0.8 reflect 0.25 power 16 usecol env2 1.5 2.0 coord 2 att 4 par 1 move 0.1 -0.2 RotPoint 0.5 0.5 rot 90 noz nof notile notileu notilev alphamirr wave bumpcoord\"",
            false,
        );
        assert_eq!(mat.tex_idx, 2);
        assert_eq!(mat.mask_idx, 1);
        assert_eq!(mat.color, 4);
        assert_eq!(mat.alpha, 0.5);
        assert_eq!(mat.specular, 0.8);
        assert_eq!(mat.reflect, 0.25);
        assert_eq!(mat.power, 16);
        assert_eq!(mat.env_kind, 2);
        assert_eq!(mat.scale_u, 1.5);
        assert_eq!(mat.scale_v, 2.0);
        assert_eq!(mat.coord_idx, 1);
        assert_eq!(mat.att_idx, 3);
        assert_eq!(mat.par_idx, 0);
        assert_eq!(mat.move_u, 0.1);
        assert_eq!(mat.move_v, -0.2);
        assert_eq!(mat.rot_point_u, 0.5);
        assert_eq!(mat.rot_point_v, 0.5);
        assert!((mat.rot_rate - core::f32::consts::FRAC_PI_2).abs() < 1e-6);
        let expected_flags = 1
            | 16
            | 32
            | 384 // software mode transp adds 384
            | 0x2000
            | 0x1000
            | 0x800
            | 0x400
            | 4
            | 8
            | 0x80
            | 0x100
            | 0x200
            | 0x8000
            | 0x1_0000
            | 0x4000
            | 0x10_0000
            | 0x8_0000;
        assert_eq!(mat.flags, expected_flags);
    }

    #[test]
    fn road_material_slot_matches_retail_formula() {
        assert_eq!(road_material_slot("mat_road"), Some(0));
        assert_eq!(road_material_slot("mat_road0"), Some(1));
        assert_eq!(road_material_slot("mat_road1"), Some(2));
        assert_eq!(road_material_slot("mat_road4"), Some(5));
        assert_eq!(road_material_slot("mat_road5"), None);
        assert_eq!(road_material_slot("mat_grass"), None);
    }

    #[test]
    fn text_mode_and_error_handling() {
        let txt = b"COLORS 2\n0.0\n1.0\nMATERIALS 1\nmat_road tex 1 notile\n";
        let parsed = parse_scene_res(txt).expect("parse text res");
        assert_eq!(parsed.mode, SceneResMode::Text);
        assert_eq!(parsed.colors.len(), 2);
        assert_eq!(parsed.materials.len(), 1);
        assert_eq!(parsed.materials[0].name, "mat_road");
        assert_eq!(parsed.materials[0].spec.flags, 1 | 0x200);

        // Unknown section rejected
        assert!(matches!(
            parse_scene_res(b"BOGUS 1\n"),
            Err(SceneResError::UnknownSection { .. })
        ));
        // Out-of-bounds embedded payload rejected
        let mut bad_bin = Vec::new();
        bad_bin.extend_from_slice(b"TEXTUREFILES 1\0a.txr\0");
        bad_bin.extend_from_slice(&999i32.to_le_bytes());
        assert!(matches!(
            parse_scene_res(&bad_bin),
            Err(SceneResError::InvalidPayloadSize { .. })
        ));
        // `i32::MIN` index must not panic on underflow.
        let min_mat = parse_material_spec("col -2147483648 tex -2147483648 msk -2147483648", true);
        assert_eq!(min_mat.color, i32::MIN);
        assert_eq!(min_mat.tex_idx, i32::MIN);
        assert_eq!(min_mat.mask_idx, i32::MIN);
        let min_snd = parse_scene_res(b"SOUNDS 1\nsnd -2147483648\n").expect("min snd");
        assert_eq!(min_snd.sounds[0].sample_index, i32::MIN);
    }

    #[test]
    fn resolve_scene_res_path_honors_rmp_res_pro_priority_and_skips_dirs() {
        let vfs = openkor_vfs::MemoryVfs::new();
        vfs.create_dir_all("ENV/ap.rmp").unwrap();
        assert_eq!(resolve_scene_res_path(&vfs, "ENV/ap"), None);

        vfs.write("ENV/ap.pro", b"COLORS 0\n").unwrap();
        assert_eq!(
            resolve_scene_res_path(&vfs, "ENV/ap").as_deref(),
            Some("ENV/ap.pro")
        );

        vfs.write("ENV/ap.res", b"COLORS 0\0").unwrap();
        assert_eq!(
            resolve_scene_res_path(&vfs, "ENV/ap").as_deref(),
            Some("ENV/ap.res")
        );

        vfs.create_dir_all("COMMON").unwrap();
        vfs.write("COMMON/TRUCKS.RMP", b"COLORS 0\0").unwrap();
        vfs.write("COMMON/TRUCKS.RES", b"COLORS 0\0").unwrap();
        assert_eq!(
            resolve_scene_res_path(&vfs, "COMMON/TRUCKS").as_deref(),
            Some("COMMON/TRUCKS.rmp")
        );
    }

    #[test]
    fn retail_res_corpus_all_files_parse_cleanly() {
        let game_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        if !game_dir.is_dir() {
            return;
        }
        let mut files = Vec::new();
        crate::collect_ext(&game_dir, "res", &mut files);
        files.sort();
        assert!(
            files.len() >= 141,
            "expected at least 141 retail .res files, found {}",
            files.len()
        );
        for path in &files {
            let data = std::fs::read(path).expect("read retail .res");
            let parsed = parse_scene_res(&data)
                .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
            for tex in &parsed.texture_files {
                if let Some(ref span) = tex.payload {
                    assert!(span.end <= data.len());
                }
            }
        }
    }
}
