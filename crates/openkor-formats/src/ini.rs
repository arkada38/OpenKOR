//! Deterministic, 8-bit/CP1251-safe Win32-parity INI parser and writer.
//!
//! Matches Win32 `GetPrivateProfileStringA`, `GetPrivateProfileIntA`, and
//! `WritePrivateProfileStringA` semantics verified against retail `TRUCK.INI`,
//! `WEATHER.INI`, and `vehicle.tech`.

use std::collections::BTreeMap;

use openkor_vfs::{Vfs, VfsError};

use crate::cp1251;

#[inline]
const fn is_ini_space(b: u8) -> bool {
    b == b' ' || b == b'\t'
}

fn to_ascii_lower(bytes: &[u8]) -> Vec<u8> {
    bytes.iter().map(u8::to_ascii_lowercase).collect()
}

fn trim_spaces(bytes: &[u8]) -> &[u8] {
    let mut start = 0;
    while start < bytes.len() && is_ini_space(bytes[start]) {
        start += 1;
    }
    let mut end = bytes.len();
    while end > start && is_ini_space(bytes[end - 1]) {
        end -= 1;
    }
    &bytes[start..end]
}

fn strip_outer_quotes(bytes: &[u8]) -> &[u8] {
    if bytes.len() >= 2 {
        let first = bytes[0];
        let last = bytes[bytes.len() - 1];
        if (first == b'"' && last == b'"') || (first == b'\'' && last == b'\'') {
            return &bytes[1..bytes.len() - 1];
        }
    }
    bytes
}

fn parse_section_header(line: &[u8]) -> Option<&[u8]> {
    let mut i = 0;
    while i < line.len() && is_ini_space(line[i]) {
        i += 1;
    }
    if i >= line.len() || line[i] != b'[' {
        return None;
    }
    let rest = &line[i + 1..];
    if let Some(close) = rest.iter().position(|&b| b == b']') {
        Some(trim_spaces(&rest[..close]))
    } else {
        // Win32 accepts an unclosed '[' up to EOL as a section header.
        Some(trim_spaces(rest))
    }
}

fn parse_key_value(line: &[u8]) -> Option<(&[u8], &[u8])> {
    let mut i = 0;
    while i < line.len() && is_ini_space(line[i]) {
        i += 1;
    }
    if i >= line.len() || line[i] == b';' || line[i] == b'[' {
        return None;
    }
    let rel_eq = line[i..].iter().position(|&b| b == b'=')?;
    let eq = i + rel_eq;
    let key = trim_spaces(&line[i..eq]);
    let val = trim_spaces(&line[eq + 1..]);
    Some((key, val))
}

fn split_raw_lines(data: &[u8]) -> (Vec<Vec<u8>>, bool) {
    if data.is_empty() {
        return (Vec::new(), true);
    }
    let use_crlf = data
        .iter()
        .position(|&b| b == b'\n')
        .is_none_or(|lf| lf > 0 && data[lf - 1] == b'\r');

    let mut lines = Vec::new();
    let mut pos = 0;
    while pos < data.len() {
        if let Some(rel_nl) = data[pos..].iter().position(|&b| b == b'\n') {
            let nl = pos + rel_nl;
            let mut end = nl;
            if end > pos && data[end - 1] == b'\r' {
                end -= 1;
            }
            lines.push(data[pos..end].to_vec());
            pos = nl + 1;
        } else {
            let mut end = data.len();
            if end > pos && data[end - 1] == b'\r' {
                end -= 1;
            }
            lines.push(data[pos..end].to_vec());
            break;
        }
    }
    (lines, use_crlf)
}

#[derive(Debug, Clone)]
struct ParsedSection {
    orig_name: Vec<u8>,
    key_order: Vec<Vec<u8>>,
    /// `ascii_lower_key -> unquoted raw bytes`
    kv: BTreeMap<Vec<u8>, Vec<u8>>,
}

/// Parsed read-only view of an INI file preserving exact raw bytes (CP1251-safe)
/// and first-seen section/key ordering.
#[derive(Debug, Clone, Default)]
pub struct IniDocument {
    section_order: Vec<Vec<u8>>,
    sections: BTreeMap<Vec<u8>, ParsedSection>,
}

impl IniDocument {
    /// Parses raw INI bytes using Win32 `GetPrivateProfile*` semantics.
    #[must_use]
    pub fn parse(data: &[u8]) -> Self {
        let (lines, _) = split_raw_lines(data);
        let mut doc = Self::default();
        let mut cur_sec_key: Option<Vec<u8>> = None;

        for line in &lines {
            if let Some(sec_name) = parse_section_header(line) {
                let lower = to_ascii_lower(sec_name);
                if !doc.sections.contains_key(&lower) {
                    doc.section_order.push(lower.clone());
                    doc.sections.insert(
                        lower.clone(),
                        ParsedSection {
                            orig_name: sec_name.to_vec(),
                            key_order: Vec::new(),
                            kv: BTreeMap::new(),
                        },
                    );
                }
                cur_sec_key = Some(lower);
                continue;
            }
            let Some(ref sec_key) = cur_sec_key else {
                continue;
            };
            if let Some((key, val)) = parse_key_value(line) {
                let lkey = to_ascii_lower(key);
                if let Some(sec) = doc.sections.get_mut(sec_key)
                    && !sec.kv.contains_key(&lkey)
                {
                    sec.key_order.push(key.to_vec());
                    sec.kv.insert(lkey, strip_outer_quotes(val).to_vec());
                }
            }
        }
        doc
    }

    /// Reads and parses an INI file from any [`Vfs`].
    pub fn read_from_vfs(vfs: &dyn Vfs, path: &str) -> Result<Self, VfsError> {
        let raw = vfs.read(path)?;
        Ok(Self::parse(&raw))
    }

    /// Returns all section names in first-seen order (original case/bytes).
    #[must_use]
    pub fn section_names(&self) -> Vec<&[u8]> {
        self.section_order
            .iter()
            .filter_map(|lsec| self.sections.get(lsec).map(|s| s.orig_name.as_slice()))
            .collect()
    }

    /// Returns all key names in `section` in first-seen order (original case/bytes).
    #[must_use]
    pub fn section_keys(&self, section: &[u8]) -> Vec<&[u8]> {
        let lsec = to_ascii_lower(trim_spaces(section));
        self.sections
            .get(&lsec)
            .map(|s| s.key_order.iter().map(Vec::as_slice).collect())
            .unwrap_or_default()
    }

    /// Looks up raw value bytes for `(section, key)` (ASCII case-insensitive).
    #[must_use]
    pub fn get_bytes(&self, section: &[u8], key: &[u8]) -> Option<&[u8]> {
        let lsec = to_ascii_lower(trim_spaces(section));
        let sec = self.sections.get(&lsec)?;
        let lkey = to_ascii_lower(trim_spaces(key));
        sec.kv.get(&lkey).map(Vec::as_slice)
    }

    /// Looks up a value decoded from CP1251 into UTF-8.
    #[must_use]
    pub fn get_utf8(&self, section: &str, key: &str) -> Option<String> {
        self.get_bytes(section.as_bytes(), key.as_bytes())
            .map(cp1251::decode_cp1251)
    }

    /// Looks up an integer using Win32 `GetPrivateProfileIntA` parsing rules.
    #[must_use]
    pub fn get_int(&self, section: &[u8], key: &[u8], default: i32) -> i32 {
        match self.get_bytes(section, key) {
            Some(raw) if !raw.is_empty() => parse_win32_int(raw, default),
            _ => default,
        }
    }
}

/// Parses an INI integer matching Win32 `GetPrivateProfileIntA`:
/// optional `+`/`-`, lowercase `"0x"` hex (not `"0X"`), otherwise base 10;
/// returns `default` if blank and `0` if non-numeric.
#[must_use]
pub fn parse_win32_int(val: &[u8], default: i32) -> i32 {
    let mut i = 0;
    while i < val.len() && is_ini_space(val[i]) {
        i += 1;
    }
    if i >= val.len() {
        return default;
    }
    let mut neg = false;
    if val[i] == b'-' {
        neg = true;
        i += 1;
    } else if val[i] == b'+' {
        i += 1;
    }

    let radix = if i + 1 < val.len() && val[i] == b'0' && val[i + 1] == b'x' {
        i += 2;
        16u32
    } else {
        10u32
    };

    let mut parsed_any = false;
    let mut acc: u64 = 0;
    while i < val.len() {
        let digit = match val[i] {
            b'0'..=b'9' => Some(u64::from(val[i] - b'0')),
            b'a'..=b'f' if radix == 16 => Some(u64::from(val[i] - b'a' + 10)),
            b'A'..=b'F' if radix == 16 => Some(u64::from(val[i] - b'A' + 10)),
            _ => None,
        };
        let Some(d) = digit else {
            break;
        };
        parsed_any = true;
        acc = acc.saturating_mul(u64::from(radix)).saturating_add(d);
        i += 1;
    }

    if !parsed_any {
        return 0;
    }
    let mag = (acc.min(u64::from(u32::MAX)) as u32) as i32;
    if neg { mag.wrapping_neg() } else { mag }
}

/// Applies a non-destructive Win32 `WritePrivateProfileStringA` mutation to raw
/// INI bytes, preserving comments, ordering, and CRLF vs LF line endings.
///
/// Returns `Ok(None)` when deleting from a non-existent file (no-op success).
#[must_use]
pub fn mutate_raw_ini(
    existing: Option<&[u8]>,
    section: &[u8],
    key: Option<&[u8]>,
    val: Option<&[u8]>,
) -> Option<Vec<u8>> {
    let (mut lines, use_crlf) = match existing {
        Some(raw) => split_raw_lines(raw),
        None => (Vec::new(), true),
    };
    let existed = existing.is_some();

    let target_sec_trim = trim_spaces(section);
    let target_sec_lower = to_ascii_lower(target_sec_trim);

    // Delete entire section when key is None.
    let Some(raw_key) = key else {
        if !existed {
            return None;
        }
        let mut out = Vec::with_capacity(lines.len());
        let mut in_target = false;
        for line in lines {
            if let Some(sec_name) = parse_section_header(&line) {
                in_target = to_ascii_lower(sec_name) == target_sec_lower;
                if !in_target {
                    out.push(line);
                }
                continue;
            }
            if !in_target {
                out.push(line);
            }
        }
        return Some(join_raw_lines(&out, use_crlf));
    };

    let target_key_trim = trim_spaces(raw_key);
    let target_key_lower = to_ascii_lower(target_key_trim);

    // Delete key when val is None.
    let Some(raw_val) = val else {
        if !existed {
            return None;
        }
        let mut out = Vec::with_capacity(lines.len());
        let mut in_target = false;
        for line in lines {
            if let Some(sec_name) = parse_section_header(&line) {
                in_target = to_ascii_lower(sec_name) == target_sec_lower;
                out.push(line);
                continue;
            }
            if in_target
                && let Some((k, _)) = parse_key_value(&line)
                && to_ascii_lower(k) == target_key_lower
            {
                continue;
            }
            out.push(line);
        }
        return Some(join_raw_lines(&out, use_crlf));
    };

    // Update existing key in place, append at end of first matching section, or create section.
    let mut new_line = Vec::with_capacity(target_key_trim.len() + 1 + raw_val.len());
    new_line.extend_from_slice(target_key_trim);
    new_line.push(b'=');
    new_line.extend_from_slice(raw_val);

    let mut in_target = false;
    let mut found_section = false;
    let mut replaced = false;
    let mut insert_pos = lines.len();

    for (i, line) in lines.iter_mut().enumerate() {
        if let Some(sec_name) = parse_section_header(line) {
            if in_target {
                in_target = false;
            } else if !found_section && to_ascii_lower(sec_name) == target_sec_lower {
                found_section = true;
                in_target = true;
                insert_pos = i + 1;
            }
            continue;
        }
        if in_target && let Some((k, _)) = parse_key_value(line) {
            if !replaced && to_ascii_lower(k) == target_key_lower {
                *line = new_line.clone();
                replaced = true;
            }
            insert_pos = i + 1;
        }
    }

    if !found_section {
        if lines.last().is_some_and(|l| !l.is_empty()) {
            lines.push(Vec::new());
        }
        let mut header = Vec::with_capacity(target_sec_trim.len() + 2);
        header.push(b'[');
        header.extend_from_slice(target_sec_trim);
        header.push(b']');
        lines.push(header);
        lines.push(new_line);
    } else if !replaced {
        lines.insert(insert_pos, new_line);
    }

    Some(join_raw_lines(&lines, use_crlf))
}

fn join_raw_lines(lines: &[Vec<u8>], use_crlf: bool) -> Vec<u8> {
    let eol: &[u8] = if use_crlf { b"\r\n" } else { b"\n" };
    let cap: usize = lines.iter().map(|l| l.len() + eol.len()).sum();
    let mut out = Vec::with_capacity(cap);
    for line in lines {
        out.extend_from_slice(line);
        out.extend_from_slice(eol);
    }
    out
}

/// Applies a Win32-parity write/delete operation to an INI file through [`Vfs`].
pub fn write_to_vfs(
    vfs: &dyn Vfs,
    path: &str,
    section: &[u8],
    key: Option<&[u8]>,
    val: Option<&[u8]>,
) -> Result<(), VfsError> {
    let existing = match vfs.read(path) {
        Ok(bytes) => Some(bytes),
        Err(VfsError::NotFound(_)) => None,
        Err(e) => return Err(e),
    };
    if let Some(updated) = mutate_raw_ini(existing.as_deref(), section, key, val) {
        vfs.write_atomic(path, &updated)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use openkor_vfs::MemoryVfs;

    use super::*;

    const SAMPLE_INI: &[u8] = b"; top comment\r\n\
   ; indented comment\r\n\
[General]\r\n\
  xpyramid = 2.15   ; 21:9 ultrawide FOV  \r\n\
idle_steering=0.5;\r\n\
quoted_dbl = \"  keep spaces  \"\r\n\
quoted_sgl = 'single val'\r\n\
hex_val = 0x1A\r\n\
hex_upper_bad = 0X1A\r\n\
dec_lead0 = 08\r\n\
neg_val = -42\r\n\
bad_int = abc\r\n\
empty_val =\r\n\
cp1251_name = \xC7\xC8\xCB-133\xC3\xDF\r\n\
\r\n\
[WEATHER]\r\n\
moon_goodnight\t=  25 51 64\t;46 92 115\r\n";

    #[test]
    fn ini_parse_win32_parity_and_cp1251_preservation() {
        let doc = IniDocument::parse(SAMPLE_INI);
        assert_eq!(
            doc.get_bytes(b"general", b"XPYRAMID"),
            Some(&b"2.15   ; 21:9 ultrawide FOV"[..])
        );
        assert_eq!(
            doc.get_bytes(b"GENERAL", b"idle_steering"),
            Some(&b"0.5;"[..])
        );
        assert_eq!(
            doc.get_bytes(b"General", b"quoted_dbl"),
            Some(&b"  keep spaces  "[..])
        );
        assert_eq!(
            doc.get_bytes(b"General", b"quoted_sgl"),
            Some(&b"single val"[..])
        );
        assert_eq!(
            doc.get_utf8("General", "cp1251_name").as_deref(),
            Some("ЗИЛ-133ГЯ")
        );
        assert_eq!(
            doc.get_bytes(b"weather", b"MOON_GOODNIGHT"),
            Some(&b"25 51 64\t;46 92 115"[..])
        );

        assert_eq!(doc.get_int(b"General", b"hex_val", -1), 0x1A);
        assert_eq!(doc.get_int(b"General", b"hex_upper_bad", -1), 0); // uppercase 0X -> base 10 stops at 'X' -> 0
        assert_eq!(doc.get_int(b"General", b"dec_lead0", -1), 8);
        assert_eq!(doc.get_int(b"General", b"neg_val", 0), -42);
        assert_eq!(doc.get_int(b"General", b"bad_int", 99), 0);
        assert_eq!(doc.get_int(b"General", b"empty_val", 77), 77);
        assert_eq!(doc.get_int(b"General", b"missing", 77), 77);

        assert_eq!(doc.section_names(), vec![&b"General"[..], &b"WEATHER"[..]]);
    }

    #[test]
    fn non_destructive_vfs_write_preserves_comments_and_handles_deletes() {
        let vfs = MemoryVfs::new();
        vfs.write("TRUCK.INI", SAMPLE_INI).unwrap();

        write_to_vfs(
            &vfs,
            "truck.ini",
            b"GENERAL",
            Some(b"idle_steering"),
            Some(b"0.75"),
        )
        .unwrap();
        write_to_vfs(
            &vfs,
            "truck.ini",
            b"General",
            Some(b"added_key"),
            Some(b"hello"),
        )
        .unwrap();
        write_to_vfs(&vfs, "truck.ini", b"NewSec", Some(b"k1"), Some(b"v1")).unwrap();

        let doc = IniDocument::read_from_vfs(&vfs, "TRUCK.INI").unwrap();
        assert_eq!(
            doc.get_bytes(b"general", b"idle_steering"),
            Some(&b"0.75"[..])
        );
        assert_eq!(doc.get_bytes(b"general", b"added_key"), Some(&b"hello"[..]));
        assert_eq!(doc.get_bytes(b"newsec", b"k1"), Some(&b"v1"[..]));

        // Delete key and delete section.
        write_to_vfs(&vfs, "truck.ini", b"General", Some(b"added_key"), None).unwrap();
        write_to_vfs(&vfs, "truck.ini", b"NewSec", None, None).unwrap();
        let doc2 = IniDocument::read_from_vfs(&vfs, "TRUCK.INI").unwrap();
        assert!(doc2.get_bytes(b"general", b"added_key").is_none());
        assert!(doc2.get_bytes(b"newsec", b"k1").is_none());

        let raw = vfs.read("TRUCK.INI").unwrap();
        assert!(
            raw.windows(b"; top comment".len())
                .any(|w| w == b"; top comment")
        );
        assert!(raw.windows(b"\r\n".len()).any(|w| w == b"\r\n"));
    }

    #[test]
    fn unclosed_section_duplicates_lf_preservation_and_int_edges() {
        let lf_ini = b"[Unclosed\nk=first\nk=second\n[UNCLOSED]\nk2=merged\n";
        let doc = IniDocument::parse(lf_ini);
        assert_eq!(doc.section_names(), vec![&b"Unclosed"[..]]);
        assert_eq!(doc.get_bytes(b"unclosed", b"k"), Some(&b"first"[..]));
        assert_eq!(doc.get_bytes(b"unclosed", b"k2"), Some(&b"merged"[..]));

        // Preserves LF-only line endings on mutation (never forces CRLF).
        let updated = mutate_raw_ini(Some(lf_ini), b"unclosed", Some(b"k3"), Some(b"v3")).unwrap();
        assert!(!updated.contains(&b'\r'));
        assert_eq!(
            IniDocument::parse(&updated).get_bytes(b"unclosed", b"k3"),
            Some(&b"v3"[..])
        );

        // Edge integers: 0x with no digits -> 0, 0xFFFFFFFF -> -1, i32::MIN -> i32::MIN
        assert_eq!(parse_win32_int(b"0x", 99), 0);
        assert_eq!(parse_win32_int(b"0xFFFFFFFF", 0), -1);
        assert_eq!(parse_win32_int(b"-2147483648", 0), i32::MIN);
        assert_eq!(parse_win32_int(b"   ", 55), 55);
    }
}
