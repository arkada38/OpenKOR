//! Retail CP1251 localization table (`mess.txt`, matching `Messages_Load` in
//! `src/engine/core.cpp:1701-1741`).
//!
//! Retail `..\game\mess.txt` has 343 physical lines containing 310 quoted entries (`0..309`),
//! with 33 blank or `/* ... */` comment lines skipped during load. Backslash sequences
//! `\NNN` decode 3 octal digits into a single CP1251 byte (used for special glyphs in
//! `matrix.fon`/`icon.fon`).

use openkor_formats::cp1251::decode_cp1251;
use openkor_vfs::Vfs;

const FALLBACK_INTERNAL_ERR: &[u8] = b"Internal error, please contact ";
const MAX_MESSAGES: usize = 1000;

/// One retail localization entry stored as both raw CP1251 bytes (for `.fon` glyph codes)
/// and decoded UTF-8 string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MessEntry {
    pub cp1251: Vec<u8>,
    pub utf8: String,
}

/// Deterministic retail localization table parsed from `mess.txt` via [`Vfs`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MessTable {
    entries: Vec<MessEntry>,
    is_russian: bool,
}

impl MessTable {
    /// Creates an empty localization table with the 3 retail fallback entries (`0..3`).
    #[must_use]
    pub fn empty_with_defaults() -> Self {
        let mut entries = Vec::with_capacity(3);
        for _ in 0..3 {
            entries.push(MessEntry {
                cp1251: FALLBACK_INTERNAL_ERR.to_vec(),
                utf8: decode_cp1251(FALLBACK_INTERNAL_ERR),
            });
        }
        Self {
            entries,
            is_russian: false,
        }
    }

    /// Loads and parses `mess.txt` from `vfs` (returns defaults if absent/unreadable).
    #[must_use]
    pub fn load_from_vfs(vfs: &dyn Vfs) -> Self {
        match vfs.read("mess.txt") {
            Ok(bytes) => Self::parse_bytes(&bytes),
            Err(_) => Self::empty_with_defaults(),
        }
    }

    /// Parses raw CP1251 `mess.txt` bytes matching `Messages_Load` (`core.cpp:1701-1741`).
    ///
    /// Lines without a `"` delimiter (blank lines and `/* ... */` section headers) are
    /// skipped so entry indices match retail `Table71e858_Get(id)` identically.
    #[must_use]
    pub fn parse_bytes(bytes: &[u8]) -> Self {
        let mut entries: Vec<MessEntry> = Self::empty_with_defaults().entries;
        let mut next_idx = 0usize;

        for line in bytes.split(|&b| b == b'\n') {
            if next_idx >= MAX_MESSAGES {
                break;
            }
            let Some(first_q) = line.iter().position(|&b| b == b'"') else {
                continue;
            };
            let rest = &line[first_q + 1..];
            let mut raw = Vec::with_capacity(rest.len());
            let mut i = 0usize;
            while i < rest.len() {
                let b = rest[i];
                if b == b'"' || b == b'\r' || b == 0 {
                    break;
                }
                if b == b'\\' && i + 3 < rest.len() {
                    let b1 = rest[i + 1];
                    let b2 = rest[i + 2];
                    let b3 = rest[i + 3];
                    if (b'0'..=b'7').contains(&b1)
                        && (b'0'..=b'7').contains(&b2)
                        && (b'0'..=b'7').contains(&b3)
                    {
                        let v = ((b1 - b'0') << 6)
                            .wrapping_add((b2 - b'0') << 3)
                            .wrapping_add(b3 - b'0');
                        raw.push(v);
                        i += 4;
                        continue;
                    }
                }
                raw.push(b);
                i += 1;
            }
            let entry = MessEntry {
                utf8: decode_cp1251(&raw),
                cp1251: raw,
            };
            if next_idx < entries.len() {
                entries[next_idx] = entry;
            } else {
                entries.push(entry);
            }
            next_idx += 1;
        }

        let is_russian = entries.iter().any(|e| {
            e.utf8
                .chars()
                .any(|c| ('\u{0400}'..='\u{04FF}').contains(&c))
        });
        Self {
            entries,
            is_russian,
        }
    }

    /// Number of loaded entries (310 on retail `mess.txt`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the decoded UTF-8 string for `id` (or `""` if out of range).
    #[inline]
    #[must_use]
    pub fn get_utf8(&self, id: usize) -> &str {
        self.entries.get(id).map_or("", |e| e.utf8.as_str())
    }

    /// Returns the raw CP1251 bytes for `id` (or `&[]` if out of range).
    #[inline]
    #[must_use]
    pub fn get_cp1251(&self, id: usize) -> &[u8] {
        self.entries.get(id).map_or(&[], |e| e.cp1251.as_slice())
    }

    /// Returns `true` when loaded `mess.txt` entries contain Cyrillic characters (Russian retail locale).
    #[inline]
    #[must_use]
    pub const fn is_russian(&self) -> bool {
        self.is_russian
    }

    /// Formats a CP1251 `%c` template with a byte slice (used for single-char and 2-digit gears).
    #[must_use]
    pub fn format_bytes_cp1251(&self, id: usize, replacement: &[u8]) -> Vec<u8> {
        let tmpl = self.get_cp1251(id);
        let mut out = Vec::with_capacity(tmpl.len() + replacement.len());
        let mut i = 0usize;
        let mut replaced = false;
        while i < tmpl.len() {
            if !replaced && tmpl[i] == b'%' && i + 1 < tmpl.len() && tmpl[i + 1] == b'c' {
                out.extend_from_slice(replacement);
                replaced = true;
                i += 2;
            } else {
                out.push(tmpl[i]);
                i += 1;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn parses_quoted_lines_skips_comments_and_decodes_octal() {
        let sample =
            b"\"First\"\r\n\r\n/* Tool Tips */\r\n\"Second \\200\\377 end\",\r\n\"Trunc \\2\"\r\n";
        let table = MessTable::parse_bytes(sample);
        assert_eq!(table.len(), 3);
        assert_eq!(table.get_utf8(0), "First");
        assert_eq!(table.get_cp1251(1), b"Second \x80\xff end");
        // Truncated trailing backslash must not panic and preserves literal bytes
        assert_eq!(table.get_cp1251(2), b"Trunc \\2");
    }

    #[test]
    fn format_bytes_cp1251_replaces_percent_c() {
        let sample = b"\"AKPP %c\"\n";
        let table = MessTable::parse_bytes(sample);
        assert_eq!(table.format_bytes_cp1251(0, b"N"), b"AKPP N");
        assert_eq!(table.format_bytes_cp1251(0, b"3"), b"AKPP 3");
        assert_eq!(table.format_bytes_cp1251(0, b"10"), b"AKPP 10");
        assert_eq!(table.format_bytes_cp1251(0, b"12"), b"AKPP 12");
    }

    #[test]
    fn retail_mess_txt_parses_310_entries_with_exact_ids() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game/mess.txt");
        let Ok(bytes) = std::fs::read(&path) else {
            return;
        };
        let table = MessTable::parse_bytes(&bytes);
        assert_eq!(table.len(), 310, "retail mess.txt has 310 quoted entries");
        assert_eq!(table.get_utf8(88), "Кольцо");
        assert_eq!(table.get_utf8(89), "ПОЗИЦИЯ");
        assert_eq!(table.get_utf8(90), "ОСТ.ВРЕМЯ");
        assert_eq!(table.get_utf8(91), "АКПП  %c");
        assert_eq!(table.get_utf8(92), "КПП  %c");
        assert_eq!(table.get_utf8(93), "км/ч");
        assert_eq!(table.get_utf8(94), "x100 об/м");
        assert_eq!(table.get_utf8(95), "из");
        assert_eq!(table.get_utf8(101), "ЛИЦЕНЗИЙ");
        assert_eq!(table.get_utf8(108), "Пауза");
        // Entry past the first comment block at physical line 126 must remain non-empty & valid
        assert!(!table.get_utf8(126).is_empty());
        assert!(!table.get_utf8(309).is_empty());
    }
}
