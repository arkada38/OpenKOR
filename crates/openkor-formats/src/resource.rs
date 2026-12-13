//! Portable Win32 `.res` and PE32/PE32+ `.rsrc` resource archive parser and
//! `BI_RGB` DIB/icon ARGB32 decoder for `OpenKOR`.
//!
//! Replaces the C++ resource and DIB parser previously embedded in
//! `src/engine/platform_sdl.cpp` while remaining `#![forbid(unsafe_code)]`,
//! deterministic, bounded against malformed/aliased inputs, and `Vfs`-backed
//! for Windows, Linux, macOS, and Android.

use std::fmt;

use openkor_vfs::{Vfs, VfsError};

use crate::cp1251;
use crate::wire::engine::BitmapInfoHeader;
use crate::wire::{LeReader, WireCodec};

pub const RT_BITMAP: u16 = 2;
pub const RT_ICON: u16 = 3;
pub const RT_STRING: u16 = 6;
pub const RT_GROUP_ICON: u16 = 14;

/// Maximum single resource archive file size (`32 MiB`, matching `ResTryLoadFile`).
pub const MAX_ARCHIVE_BYTES: usize = 32 * 1024 * 1024;
/// Maximum number of resource entries parsed from a single archive (DoS bound).
pub const MAX_RESOURCE_ENTRIES: usize = 65_536;
/// Maximum PE `.rsrc` directory/section traversal steps (stops crafted cyclic/aliased DAG hangs).
pub const MAX_PE_DIR_STEPS: usize = MAX_RESOURCE_ENTRIES * 4;
/// Maximum cumulative copied payload bytes across all entries (stops PE DAG-aliasing OOM).
pub const MAX_TOTAL_PAYLOAD_BYTES: usize = 32 * 1024 * 1024;

/// Fallback window title returned for string ID `130` when no block provides it.
pub const FALLBACK_TITLE_130: &[u8] = b"King Of The Road";

/// Typed errors returned by resource archive and DIB decoding operations.
#[derive(Debug)]
pub enum ResourceError {
    EmptyArchive,
    ArchiveTooLarge(usize),
    InvalidFormat(&'static str),
    InvalidDib(&'static str),
    Vfs(VfsError),
}

impl fmt::Display for ResourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyArchive => write!(f, "resource archive contained no valid entries"),
            Self::ArchiveTooLarge(n) => write!(f, "resource archive size {n} exceeds limit"),
            Self::InvalidFormat(msg) => write!(f, "invalid resource archive: {msg}"),
            Self::InvalidDib(msg) => write!(f, "invalid DIB/icon payload: {msg}"),
            Self::Vfs(err) => write!(f, "resource VFS error: {err}"),
        }
    }
}

impl std::error::Error for ResourceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Vfs(err) => Some(err),
            _ => None,
        }
    }
}

impl From<VfsError> for ResourceError {
    fn from(err: VfsError) -> Self {
        Self::Vfs(err)
    }
}

/// Strongly typed resource type or name key (prevents integer `Id(0)` vs `Name("")` collisions).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResourceKey {
    Id(u16),
    /// Normalized ASCII-uppercase name.
    Name(String),
}

impl ResourceKey {
    /// Creates an ASCII-uppercased name key.
    #[must_use]
    pub fn name(s: &str) -> Self {
        Self::Name(upper_ascii(s))
    }

    /// Creates an ASCII-uppercased name key from raw C string bytes, mapping
    /// non-ASCII bytes to U+FFFD so raw CP1251 bytes never falsely match `'?'`.
    #[must_use]
    pub fn from_c_bytes(bytes: &[u8]) -> Self {
        let mut out = String::with_capacity(bytes.len());
        for &b in bytes {
            if b < 128 {
                out.push((b as char).to_ascii_uppercase());
            } else {
                out.push('\u{FFFD}');
            }
        }
        Self::Name(out)
    }
}

fn upper_ascii(s: &str) -> String {
    s.chars().map(|c| c.to_ascii_uppercase()).collect()
}

/// Single parsed entry inside a [`ResourceArchive`].
#[derive(Debug, Clone)]
pub struct ResourceEntry {
    pub res_type: ResourceKey,
    pub res_name: ResourceKey,
    pub data: Vec<u8>,
}

/// Decoded `ARGB32` (`0xAARRGGBB`) bitmap or icon.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedBitmap {
    pub width: u32,
    pub height: u32,
    pub pixels_argb32: Vec<u32>,
}

impl DecodedBitmap {
    /// Converts `pixels_argb32` into a genuine align-1 native-endian `Vec<u8>`
    /// safe to pass across FFI as `Ht2OwnedBytes`.
    #[must_use]
    pub fn into_argb32_ne_bytes(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.pixels_argb32.len() * 4);
        for px in self.pixels_argb32 {
            out.extend_from_slice(&px.to_ne_bytes());
        }
        out
    }
}

/// Immutable parsed collection of Win32 `.res` or PE32/PE32+ `.rsrc` entries.
#[derive(Debug, Clone)]
pub struct ResourceArchive {
    entries: Vec<ResourceEntry>,
}

#[inline]
fn rd_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

impl ResourceArchive {
    /// Parses a Win32 `.res` binary or PE32/PE32+ executable's `.rsrc` section.
    ///
    /// Returns [`ResourceError::EmptyArchive`] if zero non-empty entries were extracted.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, ResourceError> {
        if buf.len() > MAX_ARCHIVE_BYTES {
            return Err(ResourceError::ArchiveTooLarge(buf.len()));
        }
        if buf.len() < 16 {
            return Err(ResourceError::InvalidFormat("input smaller than 16 bytes"));
        }
        let entries = if buf[0] == b'M' && buf[1] == b'Z' {
            parse_pe_rsrc(buf)?
        } else {
            parse_dot_res(buf)?
        };
        if entries.is_empty() {
            return Err(ResourceError::EmptyArchive);
        }
        Ok(Self { entries })
    }

    /// Loads and parses a resource archive through [`Vfs`], rejecting directories,
    /// empty files, and files exceeding [`MAX_ARCHIVE_BYTES`] via `stat()` before reading.
    pub fn load_from_vfs(vfs: &dyn Vfs, path: &str) -> Result<Self, ResourceError> {
        let meta = vfs.stat(path)?;
        if meta.is_dir || meta.size == 0 {
            return Err(ResourceError::EmptyArchive);
        }
        if meta.size > MAX_ARCHIVE_BYTES as u64 {
            return Err(ResourceError::ArchiveTooLarge(
                usize::try_from(meta.size).unwrap_or(usize::MAX),
            ));
        }
        let bytes = vfs.read(path)?;
        Self::from_bytes(&bytes)
    }

    /// Returns all parsed entries in deterministic file order.
    #[must_use]
    pub fn entries(&self) -> &[ResourceEntry] {
        &self.entries
    }

    /// Looks up the first entry matching `res_type` and `res_name`.
    #[must_use]
    pub fn find(&self, res_type: &ResourceKey, res_name: &ResourceKey) -> Option<&[u8]> {
        for e in &self.entries {
            if &e.res_type == res_type && &e.res_name == res_name {
                return Some(&e.data);
            }
        }
        None
    }

    /// Decodes a UTF-16LE string from `RT_STRING` block `(id / 16) + 1`, slot `id % 16`.
    ///
    /// Returns `Some(vec![])` when the block exists and the slot explicitly has length `0`,
    /// distinguishing an explicit empty string from `None` (missing or truncated block).
    #[must_use]
    pub fn load_string_utf16(&self, id: u32) -> Option<Vec<u16>> {
        let block_id = u16::try_from((id / 16).checked_add(1)?).ok()?;
        let slot = (id % 16) as usize;
        let data = self.find(&ResourceKey::Id(RT_STRING), &ResourceKey::Id(block_id))?;
        let mut off = 0usize;
        for k in 0..=slot {
            if off.checked_add(2)? > data.len() {
                return None;
            }
            let slen = rd_u16(data, off) as usize;
            off += 2;
            let byte_len = slen.checked_mul(2)?;
            if off.checked_add(byte_len)? > data.len() {
                return None;
            }
            if k == slot {
                let mut units = Vec::with_capacity(slen);
                for i in 0..slen {
                    units.push(rd_u16(data, off + i * 2));
                }
                return Some(units);
            }
            off += byte_len;
        }
        None
    }

    /// Selects the highest-scoring icon DIB from `RT_GROUP_ICON` (`id`) and returns
    /// the referenced `RT_ICON` raw DIB payload.
    #[must_use]
    pub fn find_best_icon_dib(&self, group_id: u16) -> Option<&[u8]> {
        let grp = self.find(&ResourceKey::Id(RT_GROUP_ICON), &ResourceKey::Id(group_id))?;
        if grp.len() < 6 {
            return None;
        }
        let count = rd_u16(grp, 4) as usize;
        let mut best_id = 0u16;
        let mut best_score = -1i32;
        for i in 0..count {
            let off = 6usize.checked_add(i.checked_mul(14)?)?;
            if off.checked_add(14)? > grp.len() {
                break;
            }
            let w = if grp[off] == 0 {
                256i32
            } else {
                i32::from(grp[off])
            };
            let bpp = i32::from(rd_u16(grp, off + 6));
            let icon_id = rd_u16(grp, off + 12);
            let score = w * 100 + bpp;
            if score > best_score {
                best_score = score;
                best_id = icon_id;
            }
        }
        if best_id == 0 {
            return None;
        }
        self.find(&ResourceKey::Id(RT_ICON), &ResourceKey::Id(best_id))
    }

    /// Decodes a bitmap resource (`RT_BITMAP`) by key into ARGB32 pixels.
    pub fn decode_bitmap(&self, name: &ResourceKey) -> Result<DecodedBitmap, ResourceError> {
        let dib = self
            .find(&ResourceKey::Id(RT_BITMAP), name)
            .ok_or(ResourceError::InvalidDib("bitmap resource not found"))?;
        decode_dib_argb32(dib, false)
    }

    /// Decodes an icon group (`RT_GROUP_ICON` + `RT_ICON`) into ARGB32 pixels.
    pub fn decode_icon(&self, group_id: u16) -> Result<DecodedBitmap, ResourceError> {
        let dib = self
            .find_best_icon_dib(group_id)
            .ok_or(ResourceError::InvalidDib("icon resource not found"))?;
        decode_dib_argb32(dib, true)
    }
}

/// Loads `RT_STRING` `id` encoded as CP1251 bytes (stopping at any embedded NUL),
/// falling back to `"King Of The Road"` ONLY when `id == 130` and the string block
/// is missing or truncated (an explicit `slen == 0` slot returns `Some(vec![])`).
#[must_use]
pub fn load_string_cp1251_with_fallback(
    archive: Option<&ResourceArchive>,
    id: u32,
) -> Option<Vec<u8>> {
    if let Some(units) = archive.and_then(|a| a.load_string_utf16(id)) {
        let end = units.iter().position(|&u| u == 0).unwrap_or(units.len());
        return Some(cp1251::utf16_to_cp1251(&units[..end]));
    }
    if id == 130 {
        return Some(FALLBACK_TITLE_130.to_vec());
    }
    None
}

fn parse_dot_res(buf: &[u8]) -> Result<Vec<ResourceEntry>, ResourceError> {
    let mut entries = Vec::new();
    let mut total_payload = 0usize;
    let mut pos = 0usize;

    while pos.checked_add(8).is_some_and(|e| e <= buf.len()) {
        let data_size = rd_u32(buf, pos) as usize;
        let hdr_size = rd_u32(buf, pos + 4) as usize;
        let Some(hdr_end) = pos.checked_add(hdr_size) else {
            break;
        };
        if hdr_size < 16 || hdr_end > buf.len() || data_size > buf.len() - hdr_end {
            break;
        }

        let mut p = pos + 8;
        let Some(res_type) = read_res_id_or_name(buf, &mut p, hdr_end) else {
            break;
        };
        let Some(res_name) = read_res_id_or_name(buf, &mut p, hdr_end) else {
            break;
        };

        if data_size > 0 {
            if entries.len() >= MAX_RESOURCE_ENTRIES {
                return Err(ResourceError::InvalidFormat(
                    "resource entry count limit exceeded",
                ));
            }
            total_payload = total_payload
                .checked_add(data_size)
                .ok_or(ResourceError::ArchiveTooLarge(usize::MAX))?;
            if total_payload > MAX_TOTAL_PAYLOAD_BYTES {
                return Err(ResourceError::ArchiveTooLarge(total_payload));
            }
            entries.push(ResourceEntry {
                res_type,
                res_name,
                data: buf[hdr_end..hdr_end + data_size].to_vec(),
            });
        }

        let Some(unaligned_next) = hdr_end.checked_add(data_size) else {
            break;
        };
        let Some(next_pos) = unaligned_next.checked_add(3).map(|v| v & !3usize) else {
            break;
        };
        if next_pos <= pos {
            break;
        }
        pos = next_pos;
    }

    Ok(entries)
}

fn read_res_id_or_name(buf: &[u8], p: &mut usize, hdr_end: usize) -> Option<ResourceKey> {
    if p.checked_add(2)? > hdr_end {
        return None;
    }
    let w = rd_u16(buf, *p);
    if w == 0xFFFF {
        if p.checked_add(4)? > hdr_end {
            return None;
        }
        let id = rd_u16(buf, *p + 2);
        *p += 4;
        return Some(ResourceKey::Id(id));
    }
    let mut name = String::new();
    while p.checked_add(2)? <= hdr_end {
        let ch = rd_u16(buf, *p);
        *p += 2;
        if ch == 0 {
            return Some(ResourceKey::Name(name));
        }
        let ac = if ch < 128 {
            (ch as u8 as char).to_ascii_uppercase()
        } else {
            '?'
        };
        name.push(ac);
    }
    None
}

struct PeSection {
    va: u32,
    raw: usize,
    usable_raw_sz: usize,
}

fn map_rva_in_section<'a>(buf: &'a [u8], s: &PeSection, drva: u32, dsz: usize) -> Option<&'a [u8]> {
    if drva >= s.va {
        let delta = (drva - s.va) as usize;
        if delta < s.usable_raw_sz {
            let avail = s.usable_raw_sz - delta;
            if dsz <= avail {
                let file_off = s.raw.checked_add(delta)?;
                let end_off = file_off.checked_add(dsz)?;
                return buf.get(file_off..end_off);
            }
        }
    }
    None
}

fn parse_pe_rsrc(buf: &[u8]) -> Result<Vec<ResourceEntry>, ResourceError> {
    if buf.len() < 0x40 || buf[0] != b'M' || buf[1] != b'Z' {
        return Err(ResourceError::InvalidFormat("missing MZ header"));
    }
    let pe = rd_u32(buf, 0x3C) as usize;
    if pe > buf.len() || buf.len() - pe < 24 || &buf[pe..pe + 4] != b"PE\0\0" {
        return Err(ResourceError::InvalidFormat("invalid PE signature"));
    }
    let nsec = rd_u16(buf, pe + 6) as usize;
    let opt_size = rd_u16(buf, pe + 20) as usize;
    let opt_base = pe
        .checked_add(24)
        .ok_or(ResourceError::InvalidFormat("PE header offset overflow"))?;
    let sec_off = opt_base
        .checked_add(opt_size)
        .ok_or(ResourceError::InvalidFormat("PE optional header overflow"))?;
    if opt_size < 2 || sec_off > buf.len() {
        return Err(ResourceError::InvalidFormat("truncated PE optional header"));
    }

    let opt_magic = rd_u16(buf, opt_base);
    let (num_rva_off, rsrc_dir_off) = match opt_magic {
        0x10B => {
            if opt_size < 120 {
                return Err(ResourceError::InvalidFormat(
                    "PE32 optional header too small",
                ));
            }
            (opt_base + 92, opt_base + 112)
        }
        0x20B => {
            if opt_size < 136 {
                return Err(ResourceError::InvalidFormat(
                    "PE32+ optional header too small",
                ));
            }
            (opt_base + 108, opt_base + 128)
        }
        _ => {
            return Err(ResourceError::InvalidFormat(
                "unknown PE optional header magic",
            ));
        }
    };
    if rd_u32(buf, num_rva_off) <= 2 {
        return Err(ResourceError::InvalidFormat(
            "PE missing resource data directory",
        ));
    }
    let rsrc_rva = rd_u32(buf, rsrc_dir_off);
    let rsrc_size = rd_u32(buf, rsrc_dir_off + 4) as usize;
    if rsrc_rva == 0 || rsrc_size < 16 {
        return Err(ResourceError::InvalidFormat("empty PE resource directory"));
    }

    let mut sections = Vec::with_capacity(nsec.min(256));
    let mut rsrc_bounds: Option<(usize, usize)> = None;
    let mut rsrc_sec_idx: Option<usize> = None;
    for i in 0..nsec {
        let Some(s) = i.checked_mul(40).and_then(|o| sec_off.checked_add(o)) else {
            break;
        };
        if s.checked_add(40).is_none_or(|e| e > buf.len()) {
            break;
        }
        let vsz = rd_u32(buf, s + 8);
        let va = rd_u32(buf, s + 12);
        let raw_sz = rd_u32(buf, s + 16) as usize;
        let raw = rd_u32(buf, s + 20) as usize;
        let usable_raw_sz = buf.len().saturating_sub(raw).min(raw_sz);
        if usable_raw_sz == 0 {
            continue;
        }
        let sec_idx = sections.len();
        let span = u64::from(vsz).max(raw_sz as u64);
        if rsrc_bounds.is_none()
            && u64::from(rsrc_rva) >= u64::from(va)
            && u64::from(rsrc_rva) < u64::from(va).saturating_add(span)
        {
            let delta = (rsrc_rva - va) as usize;
            if delta < usable_raw_sz {
                let rraw = raw + delta;
                let sec_end = raw + usable_raw_sz;
                let rsrc_end = sec_end.min(rraw.saturating_add(rsrc_size));
                if rsrc_end >= rraw.saturating_add(16) {
                    rsrc_bounds = Some((rraw, rsrc_end));
                    rsrc_sec_idx = Some(sec_idx);
                }
            }
        }
        sections.push(PeSection {
            va,
            raw,
            usable_raw_sz,
        });
    }

    let (rraw, rsrc_end) =
        rsrc_bounds.ok_or(ResourceError::InvalidFormat("PE .rsrc section not found"))?;

    let decode_pe_name = |id_val: u32| -> Option<ResourceKey> {
        if (id_val & 0x8000_0000) != 0 {
            let mut noff = rraw.checked_add((id_val & 0x7FFF_FFFF) as usize)?;
            if noff.checked_add(2)? > rsrc_end {
                return None;
            }
            let nchars = rd_u16(buf, noff) as usize;
            noff += 2;
            let byte_len = nchars.checked_mul(2)?;
            if noff.checked_add(byte_len)? > rsrc_end {
                return None;
            }
            let mut out = String::with_capacity(nchars);
            for c in 0..nchars {
                let ch = rd_u16(buf, noff + c * 2);
                let ac = if ch < 128 {
                    (ch as u8 as char).to_ascii_uppercase()
                } else {
                    '?'
                };
                out.push(ac);
            }
            Some(ResourceKey::Name(out))
        } else {
            Some(ResourceKey::Id((id_val & 0xFFFF) as u16))
        }
    };

    let map_rva_slice =
        |drva: u32, dsz: usize, steps: &mut usize| -> Result<Option<&[u8]>, ResourceError> {
            if dsz == 0 {
                return Ok(None);
            }
            // Fast-path: retail PE resources almost always live inside `.rsrc` itself.
            if let Some(idx) = rsrc_sec_idx
                && let Some(slice) = map_rva_in_section(buf, &sections[idx], drva, dsz)
            {
                return Ok(Some(slice));
            }
            for (idx, s) in sections.iter().enumerate() {
                if Some(idx) == rsrc_sec_idx {
                    continue;
                }
                *steps = steps.saturating_add(1);
                if *steps > MAX_PE_DIR_STEPS {
                    return Err(ResourceError::InvalidFormat(
                        "resource directory step limit exceeded",
                    ));
                }
                if let Some(slice) = map_rva_in_section(buf, s, drva, dsz) {
                    return Ok(Some(slice));
                }
            }
            Ok(None)
        };

    let tc = usize::from(rd_u16(buf, rraw + 12)) + usize::from(rd_u16(buf, rraw + 14));
    let mut entries = Vec::new();
    let mut total_payload = 0usize;
    let mut dir_steps = 0usize;

    for i in 0..tc {
        dir_steps = dir_steps.saturating_add(1);
        if dir_steps > MAX_PE_DIR_STEPS {
            return Err(ResourceError::InvalidFormat(
                "resource directory step limit exceeded",
            ));
        }
        let Some(te) = i.checked_mul(8).and_then(|o| rraw.checked_add(16 + o)) else {
            break;
        };
        if te.checked_add(8).is_none_or(|e| e > rsrc_end) {
            break;
        }
        let tid = rd_u32(buf, te);
        let toff = rd_u32(buf, te + 4);
        if (toff & 0x8000_0000) == 0 {
            continue;
        }
        let Some(res_type) = decode_pe_name(tid) else {
            continue;
        };

        let Some(nd) = rraw.checked_add((toff & 0x7FFF_FFFF) as usize) else {
            continue;
        };
        if nd.checked_add(16).is_none_or(|e| e > rsrc_end) {
            continue;
        }
        let nc = usize::from(rd_u16(buf, nd + 12)) + usize::from(rd_u16(buf, nd + 14));
        for j in 0..nc {
            dir_steps = dir_steps.saturating_add(1);
            if dir_steps > MAX_PE_DIR_STEPS {
                return Err(ResourceError::InvalidFormat(
                    "resource directory step limit exceeded",
                ));
            }
            let Some(ne) = j.checked_mul(8).and_then(|o| nd.checked_add(16 + o)) else {
                break;
            };
            if ne.checked_add(8).is_none_or(|e| e > rsrc_end) {
                break;
            }
            let nid = rd_u32(buf, ne);
            let noff = rd_u32(buf, ne + 4);
            if (noff & 0x8000_0000) == 0 {
                continue;
            }
            let Some(res_name) = decode_pe_name(nid) else {
                continue;
            };

            let Some(ld) = rraw.checked_add((noff & 0x7FFF_FFFF) as usize) else {
                continue;
            };
            if ld.checked_add(16).is_none_or(|e| e > rsrc_end) {
                continue;
            }
            let lc = usize::from(rd_u16(buf, ld + 12)) + usize::from(rd_u16(buf, ld + 14));
            for k in 0..lc {
                dir_steps = dir_steps.saturating_add(1);
                if dir_steps > MAX_PE_DIR_STEPS {
                    return Err(ResourceError::InvalidFormat(
                        "resource directory step limit exceeded",
                    ));
                }
                let Some(le) = k.checked_mul(8).and_then(|o| ld.checked_add(16 + o)) else {
                    break;
                };
                if le.checked_add(8).is_none_or(|e| e > rsrc_end) {
                    break;
                }
                let loff = rd_u32(buf, le + 4);
                if (loff & 0x8000_0000) != 0 {
                    continue;
                }
                let Some(data_entry) = rraw.checked_add(loff as usize) else {
                    continue;
                };
                if data_entry.checked_add(16).is_none_or(|e| e > rsrc_end) {
                    continue;
                }
                let drva = rd_u32(buf, data_entry);
                let dsz = rd_u32(buf, data_entry + 4) as usize;
                let Some(payload) = map_rva_slice(drva, dsz, &mut dir_steps)? else {
                    continue;
                };
                if entries.len() >= MAX_RESOURCE_ENTRIES {
                    return Err(ResourceError::InvalidFormat(
                        "resource entry count limit exceeded",
                    ));
                }
                total_payload = total_payload
                    .checked_add(payload.len())
                    .ok_or(ResourceError::ArchiveTooLarge(usize::MAX))?;
                if total_payload > MAX_TOTAL_PAYLOAD_BYTES {
                    return Err(ResourceError::ArchiveTooLarge(total_payload));
                }
                entries.push(ResourceEntry {
                    res_type: res_type.clone(),
                    res_name,
                    data: payload.to_vec(),
                });
                break; // first language matches extract_resources.py
            }
        }
    }

    Ok(entries)
}

/// Decodes a `BI_RGB` 1/4/8/24/32-bpp DIB (or icon DIB with optional 1-bpp AND mask)
/// into an ARGB32 (`0xAARRGGBB`) [`DecodedBitmap`].
pub fn decode_dib_argb32(dib: &[u8], is_icon: bool) -> Result<DecodedBitmap, ResourceError> {
    if dib.len() < BitmapInfoHeader::WIRE_SIZE {
        return Err(ResourceError::InvalidDib("DIB smaller than 40-byte header"));
    }
    let mut r = LeReader::new(dib);
    let hdr = BitmapInfoHeader::decode_from(&mut r)
        .map_err(|_| ResourceError::InvalidDib("failed to parse BITMAPINFOHEADER"))?;

    let bi_size = hdr.bi_size as usize;
    if bi_size < 40 || bi_size > dib.len() {
        return Err(ResourceError::InvalidDib("invalid biSize"));
    }
    let w_raw = hdr.bi_width;
    let raw_h = hdr.bi_height;
    let bpp = hdr.bi_bit_count;
    let comp = hdr.bi_compression;
    let clr_used = hdr.bi_clr_used;

    let top_down = raw_h < 0;
    let mut abs_h = i64::from(raw_h).unsigned_abs();
    if is_icon {
        abs_h /= 2;
    }
    if w_raw <= 0 || abs_h == 0 || w_raw > 4096 || abs_h > 4096 {
        return Err(ResourceError::InvalidDib("DIB dimensions out of range"));
    }
    if comp != 0 {
        return Err(ResourceError::InvalidDib(
            "only uncompressed BI_RGB DIBs are supported",
        ));
    }
    if !matches!(bpp, 1 | 4 | 8 | 24 | 32) {
        return Err(ResourceError::InvalidDib("unsupported DIB bit depth"));
    }

    let w = w_raw as usize;
    let h = abs_h as usize;

    let pal_count: usize = if bpp <= 8 {
        if clr_used > 0 && clr_used <= 256 {
            clr_used as usize
        } else {
            1usize << bpp
        }
    } else {
        0
    };
    let pal_off = bi_size;
    let pal_bytes = pal_count
        .checked_mul(4)
        .ok_or(ResourceError::InvalidDib("palette size overflow"))?;
    let bits_off = pal_off
        .checked_add(pal_bytes)
        .ok_or(ResourceError::InvalidDib("pixel offset overflow"))?;
    let row_bits = w
        .checked_mul(usize::from(bpp))
        .and_then(|v| v.checked_add(31))
        .ok_or(ResourceError::InvalidDib("row stride overflow"))?;
    let row_stride = (row_bits / 32) * 4;
    let xor_size = row_stride
        .checked_mul(h)
        .ok_or(ResourceError::InvalidDib("XOR image size overflow"))?;
    if bits_off > dib.len() || xor_size > dib.len() - bits_off {
        return Err(ResourceError::InvalidDib("DIB pixel buffer truncated"));
    }

    let mut pixels = vec![0u32; w * h];
    let mut has_alpha32 = false;

    for y in 0..h {
        let dst_y = if top_down { y } else { h - 1 - y };
        let src_row = &dib[bits_off + y * row_stride..bits_off + (y + 1) * row_stride];
        let dst_row = &mut pixels[dst_y * w..(dst_y + 1) * w];
        for (x, dst_px) in dst_row.iter_mut().enumerate() {
            let (mut r_ch, mut g_ch, mut b_ch, mut a_ch) = (0u8, 0u8, 0u8, 0xFFu8);
            match bpp {
                8 => {
                    let idx = usize::from(src_row[x]);
                    if idx < pal_count {
                        let c = &dib[pal_off + idx * 4..pal_off + idx * 4 + 4];
                        b_ch = c[0];
                        g_ch = c[1];
                        r_ch = c[2];
                    }
                }
                4 => {
                    let byte = src_row[x >> 1];
                    let idx = usize::from(if (x & 1) != 0 {
                        byte & 0x0F
                    } else {
                        (byte >> 4) & 0x0F
                    });
                    if idx < pal_count {
                        let c = &dib[pal_off + idx * 4..pal_off + idx * 4 + 4];
                        b_ch = c[0];
                        g_ch = c[1];
                        r_ch = c[2];
                    }
                }
                1 => {
                    let idx = usize::from((src_row[x >> 3] >> (7 - (x & 7))) & 1);
                    if idx < pal_count {
                        let c = &dib[pal_off + idx * 4..pal_off + idx * 4 + 4];
                        b_ch = c[0];
                        g_ch = c[1];
                        r_ch = c[2];
                    }
                }
                24 => {
                    b_ch = src_row[x * 3];
                    g_ch = src_row[x * 3 + 1];
                    r_ch = src_row[x * 3 + 2];
                }
                32 => {
                    b_ch = src_row[x * 4];
                    g_ch = src_row[x * 4 + 1];
                    r_ch = src_row[x * 4 + 2];
                    a_ch = src_row[x * 4 + 3];
                    if a_ch != 0 {
                        has_alpha32 = true;
                    }
                }
                _ => unreachable!(),
            }
            *dst_px = (u32::from(a_ch) << 24)
                | (u32::from(r_ch) << 16)
                | (u32::from(g_ch) << 8)
                | u32::from(b_ch);
        }
    }

    if is_icon && (!has_alpha32 || bpp != 32) {
        let and_off = bits_off.checked_add(xor_size);
        let and_stride = w.div_ceil(32) * 4;
        let and_size = and_stride.checked_mul(h);
        if let (Some(ao), Some(asz)) = (and_off, and_size)
            && ao.checked_add(asz).is_some_and(|end| end <= dib.len())
        {
            for y in 0..h {
                let dst_y = if top_down { y } else { h - 1 - y };
                let mask_row = &dib[ao + y * and_stride..ao + (y + 1) * and_stride];
                let dst_row = &mut pixels[dst_y * w..(dst_y + 1) * w];
                for (x, dst_px) in dst_row.iter_mut().enumerate() {
                    let transparent = ((mask_row[x >> 3] >> (7 - (x & 7))) & 1) != 0;
                    *dst_px = (*dst_px & 0x00FF_FFFF)
                        | if transparent {
                            0x0000_0000
                        } else {
                            0xFF00_0000
                        };
                }
            }
        }
    }

    Ok(DecodedBitmap {
        width: w as u32,
        height: h as u32,
        pixels_argb32: pixels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use openkor_vfs::MemoryVfs;
    use std::path::PathBuf;

    fn append_res_entry(
        out: &mut Vec<u8>,
        type_id: u16,
        name_id: u16,
        name_str: Option<&str>,
        payload: &[u8],
    ) {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(&0xFFFFu16.to_le_bytes());
        hdr.extend_from_slice(&type_id.to_le_bytes());
        if let Some(name) = name_str {
            for ch in name.encode_utf16() {
                hdr.extend_from_slice(&ch.to_le_bytes());
            }
            hdr.extend_from_slice(&0u16.to_le_bytes());
        } else {
            hdr.extend_from_slice(&0xFFFFu16.to_le_bytes());
            hdr.extend_from_slice(&name_id.to_le_bytes());
        }
        while (hdr.len() & 3) != 0 {
            hdr.push(0);
        }
        hdr.extend_from_slice(&[0u8; 16]);
        let hdr_size = (8 + hdr.len()) as u32;
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&hdr_size.to_le_bytes());
        out.extend_from_slice(&hdr);
        out.extend_from_slice(payload);
        while (out.len() & 3) != 0 {
            out.push(0);
        }
    }

    fn make_string_block(slot: usize, text: &str) -> Vec<u8> {
        let mut block = Vec::new();
        for s in 0..16 {
            if s == slot {
                let units: Vec<u16> = text.encode_utf16().collect();
                block.extend_from_slice(&(units.len() as u16).to_le_bytes());
                for u in units {
                    block.extend_from_slice(&u.to_le_bytes());
                }
            } else {
                block.extend_from_slice(&0u16.to_le_bytes());
            }
        }
        block
    }

    fn build_synthetic_pe(is_pe64: bool, payload: &[u8], alias_entries: usize) -> Vec<u8> {
        // .rsrc layout at 0x200 (dynamic size to support arbitrary alias_entries):
        // +0x00: Type dir (1 entry: RT_STRING=6 -> 0x30)
        // +0x30: Name dir (alias_entries entries -> ld_off)
        // +ld_off: Lang dir (1 entry: id=1033 -> de_off)
        // +de_off: DataEntry (drva=0x2000, size=payload.len())
        let n_entries = alias_entries.max(1);
        let ld_off = 0x30 + 16 + n_entries * 8;
        let de_off = ld_off + 24;
        let rsrc_sz = (de_off + 32).next_multiple_of(0x200);
        let rdata_file = 0x200 + rsrc_sz;
        let rdata_va = 0x1000u32 + (rsrc_sz as u32).next_multiple_of(0x1000);
        let mut buf = vec![0u8; rdata_file + payload.len() + 0x100];
        buf[0] = b'M';
        buf[1] = b'Z';
        let pe = 0x80usize;
        buf[0x3C..0x40].copy_from_slice(&(pe as u32).to_le_bytes());
        buf[pe..pe + 4].copy_from_slice(b"PE\0\0");
        buf[pe + 6..pe + 8].copy_from_slice(&2u16.to_le_bytes()); // 2 sections
        let opt_size: u16 = if is_pe64 { 0xF0 } else { 0xE0 };
        buf[pe + 20..pe + 22].copy_from_slice(&opt_size.to_le_bytes());
        let opt = pe + 24;
        buf[opt..opt + 2]
            .copy_from_slice(&(if is_pe64 { 0x20Bu16 } else { 0x10Bu16 }).to_le_bytes());
        let (num_rva_off, rsrc_dir_off) = if is_pe64 {
            (opt + 108, opt + 128)
        } else {
            (opt + 92, opt + 112)
        };
        buf[num_rva_off..num_rva_off + 4].copy_from_slice(&16u32.to_le_bytes());
        buf[rsrc_dir_off..rsrc_dir_off + 4].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[rsrc_dir_off + 4..rsrc_dir_off + 8].copy_from_slice(&(rsrc_sz as u32).to_le_bytes());

        // Section 0: .rsrc (VA 0x1000, raw 0x200, size rsrc_sz)
        let s0 = opt + opt_size as usize;
        buf[s0..s0 + 5].copy_from_slice(b".rsrc");
        buf[s0 + 8..s0 + 12].copy_from_slice(&(rsrc_sz as u32).to_le_bytes());
        buf[s0 + 12..s0 + 16].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[s0 + 16..s0 + 20].copy_from_slice(&(rsrc_sz as u32).to_le_bytes());
        buf[s0 + 20..s0 + 24].copy_from_slice(&0x200u32.to_le_bytes());

        // Section 1: .rdata (VA rdata_va, raw rdata_file) -> cross-section RVA!
        let s1 = s0 + 40;
        buf[s1..s1 + 6].copy_from_slice(b".rdata");
        let rdata_sz = (payload.len() + 0x100) as u32;
        buf[s1 + 8..s1 + 12].copy_from_slice(&rdata_sz.to_le_bytes());
        buf[s1 + 12..s1 + 16].copy_from_slice(&rdata_va.to_le_bytes());
        buf[s1 + 16..s1 + 20].copy_from_slice(&rdata_sz.to_le_bytes());
        buf[s1 + 20..s1 + 24].copy_from_slice(&(rdata_file as u32).to_le_bytes());

        buf[rdata_file..rdata_file + payload.len()].copy_from_slice(payload);

        let rraw = 0x200usize;
        buf[rraw + 14..rraw + 16].copy_from_slice(&1u16.to_le_bytes());
        buf[rraw + 16..rraw + 20].copy_from_slice(&u32::from(RT_STRING).to_le_bytes());
        buf[rraw + 20..rraw + 24].copy_from_slice(&(0x8000_0030u32).to_le_bytes());

        let nd = rraw + 0x30;
        buf[nd + 14..nd + 16].copy_from_slice(&(n_entries as u16).to_le_bytes());
        for i in 0..n_entries {
            let e = nd + 16 + i * 8;
            buf[e..e + 4].copy_from_slice(&(9u32 + i as u32).to_le_bytes());
            buf[e + 4..e + 8].copy_from_slice(&((0x8000_0000u32) | (ld_off as u32)).to_le_bytes());
        }

        let ld = rraw + ld_off;
        buf[ld + 14..ld + 16].copy_from_slice(&1u16.to_le_bytes());
        buf[ld + 16..ld + 20].copy_from_slice(&1033u32.to_le_bytes());
        buf[ld + 20..ld + 24].copy_from_slice(&(de_off as u32).to_le_bytes());

        let de = rraw + de_off;
        buf[de..de + 4].copy_from_slice(&rdata_va.to_le_bytes());
        buf[de + 4..de + 8].copy_from_slice(&(payload.len() as u32).to_le_bytes());

        buf
    }

    #[test]
    fn synthetic_res_and_explicit_empty_string_130_vs_fallback() {
        // Missing archive -> fallback for ID 130, None for others.
        assert_eq!(
            load_string_cp1251_with_fallback(None, 130).as_deref(),
            Some(FALLBACK_TITLE_130)
        );
        assert!(load_string_cp1251_with_fallback(None, 131).is_none());

        // Header-only .res (0 non-empty entries) must return Err(EmptyArchive) so fallback continues.
        let mut empty_res = Vec::new();
        append_res_entry(&mut empty_res, 0, 0, None, &[]);
        assert!(matches!(
            ResourceArchive::from_bytes(&empty_res),
            Err(ResourceError::EmptyArchive)
        ));

        // Explicit empty string at slot 2 of block 9 (ID 130) MUST return empty vec (no fallback!).
        let mut empty_str_res = empty_res.clone();
        let all_empty_block = make_string_block(2, "");
        append_res_entry(&mut empty_str_res, RT_STRING, 9, None, &all_empty_block);
        let arch_empty = ResourceArchive::from_bytes(&empty_str_res).unwrap();
        assert_eq!(
            load_string_cp1251_with_fallback(Some(&arch_empty), 130),
            Some(Vec::new())
        );

        // Non-empty string 130 + Vfs::load_from_vfs
        let mut res = Vec::new();
        append_res_entry(&mut res, 0, 0, None, &[]);
        append_res_entry(
            &mut res,
            RT_STRING,
            9,
            None,
            &make_string_block(2, "Synthetic HT2"),
        );
        let vfs = MemoryVfs::new();
        vfs.write("KING.RES", &res).unwrap();
        let loaded = ResourceArchive::load_from_vfs(&vfs, "king.res").unwrap();
        assert_eq!(
            load_string_cp1251_with_fallback(Some(&loaded), 130).as_deref(),
            Some(b"Synthetic HT2".as_slice())
        );
    }

    #[test]
    fn pe32_and_pe32_plus_multi_section_rva_and_truncation_guards() {
        let block = make_string_block(2, "PE Resource OK");
        for is_pe64 in [false, true] {
            let pe = build_synthetic_pe(is_pe64, &block, 1);
            let arch = ResourceArchive::from_bytes(&pe).expect("synthetic PE must parse");
            assert_eq!(
                load_string_cp1251_with_fallback(Some(&arch), 130).as_deref(),
                Some(b"PE Resource OK".as_slice())
            );
            // Truncated PE whose section rawSz exceeds buf.len() must not panic.
            let trunc = &pe[..0x404];
            let _ = ResourceArchive::from_bytes(trunc);
        }
    }

    #[test]
    fn dib_all_bpps_topdown_bisize_alpha_and_malformed_rejection() {
        // 1. 4x2 24-bpp top-down DIB with biSize = 52 (>40)
        let mut dib24 = BitmapInfoHeader {
            bi_size: 52,
            bi_width: 4,
            bi_height: -2, // top-down
            bi_planes: 1,
            bi_bit_count: 24,
            bi_compression: 0,
            ..BitmapInfoHeader::default()
        }
        .to_bytes();
        dib24.extend_from_slice(&[0u8; 12]); // extra header bytes (52 - 40)
        // Row 0: 4 pixels BGR (B=1, G=2, R=3) = 12 bytes (already 4-byte aligned)
        for _ in 0..4 {
            dib24.extend_from_slice(&[1, 2, 3]);
        }
        // Row 1: 4 pixels BGR (B=4, G=5, R=6)
        for _ in 0..4 {
            dib24.extend_from_slice(&[4, 5, 6]);
        }
        let bm = decode_dib_argb32(&dib24, false).unwrap();
        assert_eq!((bm.width, bm.height), (4, 2));
        assert_eq!(bm.pixels_argb32[0], 0xFF03_0201);
        assert_eq!(bm.pixels_argb32[4], 0xFF06_0504);

        // 2. 1-bpp, 4-bpp, 8-bpp paletted DIBs (including out-of-palette index -> 0xFF00_0000)
        let mut dib8 = BitmapInfoHeader {
            bi_size: 40,
            bi_width: 2,
            bi_height: 1,
            bi_planes: 1,
            bi_bit_count: 8,
            bi_clr_used: 1, // only index 0 defined
            ..BitmapInfoHeader::default()
        }
        .to_bytes();
        dib8.extend_from_slice(&[0x10, 0x20, 0x30, 0x00]); // palette[0] = BGR(10, 20, 30)
        dib8.extend_from_slice(&[0, 5, 0, 0]); // pixel 0=idx 0, pixel 1=idx 5 (OOB->black), pad
        let bm8 = decode_dib_argb32(&dib8, false).unwrap();
        assert_eq!(bm8.pixels_argb32, vec![0xFF30_2010, 0xFF00_0000]);

        let mut dib4 = BitmapInfoHeader {
            bi_size: 40,
            bi_width: 2,
            bi_height: 1,
            bi_planes: 1,
            bi_bit_count: 4,
            bi_clr_used: 2,
            ..BitmapInfoHeader::default()
        }
        .to_bytes();
        dib4.extend_from_slice(&[0x01, 0x02, 0x03, 0, 0x04, 0x05, 0x06, 0]);
        dib4.extend_from_slice(&[0x01, 0, 0, 0]); // high nibble 0, low nibble 1
        let bm4 = decode_dib_argb32(&dib4, false).unwrap();
        assert_eq!(bm4.pixels_argb32, vec![0xFF03_0201, 0xFF06_0504]);

        let mut dib1 = BitmapInfoHeader {
            bi_size: 40,
            bi_width: 2,
            bi_height: 1,
            bi_planes: 1,
            bi_bit_count: 1,
            bi_clr_used: 2,
            ..BitmapInfoHeader::default()
        }
        .to_bytes();
        dib1.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0, 0x11, 0x22, 0x33, 0]);
        dib1.extend_from_slice(&[0x40, 0, 0, 0]); // bit7=0, bit6=1
        let bm1 = decode_dib_argb32(&dib1, false).unwrap();
        assert_eq!(bm1.pixels_argb32, vec![0xFFCC_BBAA, 0xFF33_2211]);

        // 3. 32-bpp icon with all-zero alpha falls back to AND mask; with non-zero alpha keeps alpha.
        let mut ico32_zero_alpha = BitmapInfoHeader {
            bi_size: 40,
            bi_width: 2,
            bi_height: 2, // icon height = 2 / 2 = 1
            bi_planes: 1,
            bi_bit_count: 32,
            ..BitmapInfoHeader::default()
        }
        .to_bytes();
        ico32_zero_alpha.extend_from_slice(&[1, 2, 3, 0, 4, 5, 6, 0]); // XOR (all alpha=0)
        ico32_zero_alpha.extend_from_slice(&[0x80, 0, 0, 0]); // AND mask: x=0 transparent, x=1 opaque
        let bm_ico = decode_dib_argb32(&ico32_zero_alpha, true).unwrap();
        assert_eq!(bm_ico.pixels_argb32, vec![0x0003_0201, 0xFF06_0504]);

        let mut ico32_real_alpha = ico32_zero_alpha.clone();
        ico32_real_alpha[43] = 0x7F; // non-zero alpha on pixel 0 -> ignore AND mask
        let bm_ico_a = decode_dib_argb32(&ico32_real_alpha, true).unwrap();
        assert_eq!(bm_ico_a.pixels_argb32, vec![0x7F03_0201, 0x0006_0504]);

        // 4. Malformed biHeight == i32::MIN rejected cleanly without overflow
        let mut bad_min = dib24.clone();
        bad_min[8..12].copy_from_slice(&i32::MIN.to_le_bytes());
        assert!(decode_dib_argb32(&bad_min, false).is_err());

        // 5. Align-1 native-endian byte conversion matches ARGB32 words
        let raw_bytes = bm8.clone().into_argb32_ne_bytes();
        assert_eq!(raw_bytes.len(), 8);
        assert_eq!(&raw_bytes[0..4], &0xFF30_2010u32.to_ne_bytes());
    }

    #[test]
    fn pe_aliasing_step_limit_named_entries_icon_scoring_and_vfs_guards() {
        // 1. Crafted self-referential PE directory (100 entries pointing to offset 0 -> 100^3 = 1M steps)
        // must fail fast with directory step limit exceeded rather than stalling!
        let mut bomb = build_synthetic_pe(false, b"x", 128);
        let rraw = 0x200usize;
        bomb[rraw + 12..rraw + 14].copy_from_slice(&0u16.to_le_bytes());
        bomb[rraw + 14..rraw + 16].copy_from_slice(&100u16.to_le_bytes());
        for i in 0..100usize {
            let e = rraw + 16 + i * 8;
            bomb[e..e + 4].copy_from_slice(&(1u32 + i as u32).to_le_bytes());
            bomb[e + 4..e + 8].copy_from_slice(&0x8000_0000u32.to_le_bytes()); // self-loop to root
        }
        assert!(matches!(
            ResourceArchive::from_bytes(&bomb),
            Err(ResourceError::InvalidFormat(
                "resource directory step limit exceeded"
            ))
        ));

        // 2. PE DAG-aliasing cumulative payload cap (> 32 MiB from 1 MiB payload * 33 aliases).
        let big_payload = vec![0x5Au8; 1024 * 1024];
        let aliased_pe = build_synthetic_pe(false, &big_payload, 33);
        assert!(matches!(
            ResourceArchive::from_bytes(&aliased_pe),
            Err(ResourceError::ArchiveTooLarge(_))
        ));

        // 3. PE string-named entries (valid mixed-case + non-ASCII -> '?', plus truncated OOB name skipped).
        let mut named_pe = build_synthetic_pe(true, b"hello", 2);
        let nd = 0x200 + 0x30;
        // Write UTF-16LE name "Ab\u{0416}" (len=3) at .rsrc+0x180
        let name_rel = 0x180usize;
        let name_abs = 0x200 + name_rel;
        named_pe[name_abs..name_abs + 2].copy_from_slice(&3u16.to_le_bytes());
        named_pe[name_abs + 2..name_abs + 4].copy_from_slice(&u16::from(b'A').to_le_bytes());
        named_pe[name_abs + 4..name_abs + 6].copy_from_slice(&u16::from(b'b').to_le_bytes());
        named_pe[name_abs + 6..name_abs + 8].copy_from_slice(&0x0416u16.to_le_bytes()); // non-ASCII -> '?'
        // Write OOB name header at .rsrc+0x190 claiming 5000 chars (exceeds rsrc_end)
        let bad_name_rel = 0x190usize;
        let bad_name_abs = 0x200 + bad_name_rel;
        named_pe[bad_name_abs..bad_name_abs + 2].copy_from_slice(&5000u16.to_le_bytes());
        // Mark both Name dir entries as named (NumberOfNamedEntries=2, NumberOfIdEntries=0)
        named_pe[nd + 12..nd + 14].copy_from_slice(&2u16.to_le_bytes());
        named_pe[nd + 14..nd + 16].copy_from_slice(&0u16.to_le_bytes());
        named_pe[nd + 16..nd + 20]
            .copy_from_slice(&(0x8000_0000u32 | name_rel as u32).to_le_bytes());
        named_pe[nd + 24..nd + 28]
            .copy_from_slice(&(0x8000_0000u32 | bad_name_rel as u32).to_le_bytes());
        let named_arch = ResourceArchive::from_bytes(&named_pe).unwrap();
        assert_eq!(named_arch.entries().len(), 1);
        assert_eq!(
            named_arch.find(
                &ResourceKey::Id(RT_STRING),
                &ResourceKey::Name("AB?".into())
            ),
            Some(b"hello".as_slice())
        );

        // 4. Multi-entry RT_GROUP_ICON scoring: bWidth==0 -> 256, higher bpp wins, ties keep first, id==0 rejected.
        let make_grp = |items: &[(u8, u16, u16)]| -> Vec<u8> {
            let mut g = vec![0u8; 6 + items.len() * 14];
            g[2..4].copy_from_slice(&1u16.to_le_bytes());
            g[4..6].copy_from_slice(&(items.len() as u16).to_le_bytes());
            for (idx, &(w, bpp, id)) in items.iter().enumerate() {
                let off = 6 + idx * 14;
                g[off] = w;
                g[off + 6..off + 8].copy_from_slice(&bpp.to_le_bytes());
                g[off + 12..off + 14].copy_from_slice(&id.to_le_bytes());
            }
            g
        };
        let mut ico_res = Vec::new();
        append_res_entry(&mut ico_res, 0, 0, None, &[]);
        append_res_entry(&mut ico_res, RT_ICON, 1, None, b"ICO_32_8");
        append_res_entry(&mut ico_res, RT_ICON, 2, None, b"ICO_32_32_FIRST");
        append_res_entry(&mut ico_res, RT_ICON, 3, None, b"ICO_32_32_TIE");
        append_res_entry(&mut ico_res, RT_ICON, 4, None, b"ICO_256_4");
        // Group 10: 32x8 vs 32x32 vs tie 32x32 -> picks ID 2 (higher bpp, tie keeps first)
        append_res_entry(
            &mut ico_res,
            RT_GROUP_ICON,
            10,
            None,
            &make_grp(&[(32, 8, 1), (32, 32, 2), (32, 32, 3)]),
        );
        // Group 11: 48x32 vs 0 (256)x4 -> picks ID 4 (256*100+4 > 48*100+32)
        append_res_entry(
            &mut ico_res,
            RT_GROUP_ICON,
            11,
            None,
            &make_grp(&[(48, 32, 2), (0, 4, 4)]),
        );
        // Group 12: best entry has nID == 0 -> rejected (None)
        append_res_entry(
            &mut ico_res,
            RT_GROUP_ICON,
            12,
            None,
            &make_grp(&[(32, 32, 0)]),
        );
        let ico_arch = ResourceArchive::from_bytes(&ico_res).unwrap();
        assert_eq!(
            ico_arch.find_best_icon_dib(10),
            Some(b"ICO_32_32_FIRST".as_slice())
        );
        assert_eq!(
            ico_arch.find_best_icon_dib(11),
            Some(b"ICO_256_4".as_slice())
        );
        assert_eq!(ico_arch.find_best_icon_dib(12), None);

        // 5. ResourceArchive::load_from_vfs stat() guards (dir, empty, > MAX_ARCHIVE_BYTES without reading).
        struct StatOnlyVfs {
            meta: openkor_vfs::VfsMetadata,
        }
        impl Vfs for StatOnlyVfs {
            fn stat(&self, _path: &str) -> Result<openkor_vfs::VfsMetadata, VfsError> {
                Ok(self.meta)
            }
            fn read(&self, _path: &str) -> Result<Vec<u8>, VfsError> {
                panic!("load_from_vfs must reject before calling read()");
            }
            fn write(&self, _path: &str, _data: &[u8]) -> Result<(), VfsError> {
                Err(VfsError::NotFound("ro".into()))
            }
            fn write_atomic(&self, _path: &str, _data: &[u8]) -> Result<(), VfsError> {
                Err(VfsError::NotFound("ro".into()))
            }
            fn create_dir_all(&self, _path: &str) -> Result<(), VfsError> {
                Err(VfsError::NotFound("ro".into()))
            }
            fn remove_file(&self, _path: &str) -> Result<(), VfsError> {
                Err(VfsError::NotFound("ro".into()))
            }
            fn list_dir(&self, _dir: &str) -> Result<Vec<openkor_vfs::VfsDirEntry>, VfsError> {
                Ok(Vec::new())
            }
        }
        let dir_vfs = StatOnlyVfs {
            meta: openkor_vfs::VfsMetadata {
                size: 1024,
                is_dir: true,
                mtime_nanos: 0,
            },
        };
        assert!(matches!(
            ResourceArchive::load_from_vfs(&dir_vfs, "dir"),
            Err(ResourceError::EmptyArchive)
        ));
        let empty_vfs = StatOnlyVfs {
            meta: openkor_vfs::VfsMetadata {
                size: 0,
                is_dir: false,
                mtime_nanos: 0,
            },
        };
        assert!(matches!(
            ResourceArchive::load_from_vfs(&empty_vfs, "empty.res"),
            Err(ResourceError::EmptyArchive)
        ));
        let huge_vfs = StatOnlyVfs {
            meta: openkor_vfs::VfsMetadata {
                size: (MAX_ARCHIVE_BYTES as u64) + 1,
                is_dir: false,
                mtime_nanos: 0,
            },
        };
        assert!(matches!(
            ResourceArchive::load_from_vfs(&huge_vfs, "huge.exe"),
            Err(ResourceError::ArchiveTooLarge(_))
        ));
    }

    #[test]
    fn retail_king_exe_resources_parse_if_present() {
        let king_exe = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
            .join("game")
            .join("king.exe");
        if !king_exe.is_file() {
            return;
        }
        let bytes = std::fs::read(&king_exe).unwrap();
        let arch = ResourceArchive::from_bytes(&bytes).unwrap();
        assert_eq!(
            load_string_cp1251_with_fallback(Some(&arch), 130).as_deref(),
            Some(b"King Of The Road".as_slice())
        );
        let tb = arch.decode_bitmap(&ResourceKey::name("titlebmp")).unwrap();
        let tbe = arch.decode_bitmap(&ResourceKey::name("TITLEBMPE")).unwrap();
        let ico = arch.decode_icon(130).unwrap();
        assert!(tb.width > 100 && tb.height > 100);
        assert!(tbe.width > 100 && tbe.height > 100);
        assert!(ico.width >= 16 && ico.height >= 16);
    }
}
