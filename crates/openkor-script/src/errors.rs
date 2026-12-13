//! Retail HT2 Scheme error/message tables and reader error caret formatting.
//!
//! Preserves all 34 entries of `g_msgs670a7c` (including the retail typo
//! `"Supplimantary Info:"`) and `g_msgs670e08`, severity letter mapping, and
//! `Reader_ErrorLine` formatting.

use openkor_formats::cp1251::decode_cp1251;

/// 34-entry retail internal error format table (`g_msgs670a7c`).
pub const ERROR_TABLE: [&str; 34] = [
    "  0 NULL dereference",
    "  1 Name %s is too long. Truncated.",
    "  2 Illegal Reference Conversion %s to %s",
    "  3 Corruption of the structure",
    "  4 Immediate object dereference",
    "  5 Memory leak!",
    "  6 Non-immediate object assignment",
    "  7 ",
    "  8 ",
    "  9 ",
    " 10 Copy-constructor for SchemeCollectable called",
    " 11 ",
    " 12 Scheme Stack is empty",
    " 13 ",
    " 14 ",
    " 15 ",
    " 16 Supplimantary Info:",
    " 17 ",
    " 18 ",
    " 19 ",
    " 20 Syntax error %s %s",
    " 21 Unsupported type %s",
    " 22 ",
    " 23 ",
    " 24 car of non-pair",
    " 25 cdr of non-pair",
    " 26 ",
    " 27 ",
    " 28 ",
    " 29 ",
    " 30 Illegal number of arguments for procedure %s",
    " 31 () as a form head",
    " 32 Unbound variable: %s",
    " 33 ",
];

/// 34-entry retail VM message format table (`g_msgs670e08`).
pub const MESSAGE_TABLE: [&str; 34] = [
    "  0 NULL dereference",
    "  1 Generic Scheme Exception",
    "  2 Illegal Reference Conversion %s to %s",
    "  3 Corruption of the structure",
    "  4 ",
    "  5 ",
    "  6 ",
    "  7 ",
    "  8 Can not open file %s",
    "  9 ",
    " 10 Illegal arguments to %s",
    " 11 ",
    " 12 ",
    " 13 ",
    " 14 ",
    " 15 Non-%s argument to %s",
    " 16 Supplimantary Info:",
    " 17 Improper list supplied to %s",
    " 18 ",
    " 19 ",
    " 20 Syntax error %s %s",
    " 21 Unsupported type %s",
    " 22 ",
    " 23 Index out of range in %s",
    " 24 ",
    " 25 The last argument to apply is not a proper list",
    " 26 The closure has malformed argument list",
    " 27 Not enough arguments for closure",
    " 28 Extra arguments for closure",
    " 29 Illegal head %s",
    " 30 Illegal number of arguments for procedure %s",
    " 31 () as a form head",
    " 32 Unbound variable: %s",
    " 33 Illegal number of arguments for embedded procedure %s",
];

/// Maps a retail severity integer to its 1-letter tag (`I`, `W`, `E`, `F`, or `?`).
#[must_use]
pub const fn severity_char(severity: i32) -> char {
    if severity >= 768 {
        'I'
    } else if severity >= 512 {
        'W'
    } else if severity >= 256 {
        'E'
    } else if severity >= 1 {
        'F'
    } else {
        '?'
    }
}

/// Splits a table entry `" NN <rest>"` into `(parsed_code, "<rest>")` like C `strtol(..., &end, 0)`.
fn split_table_entry(entry: &str) -> (i32, &str) {
    let trimmed = entry.trim_start_matches(' ');
    let digits_end = trimmed.bytes().take_while(u8::is_ascii_digit).count();
    let parsed = trimmed[..digits_end].parse::<i32>().unwrap_or(-1);
    (parsed, &trimmed[digits_end..])
}

/// Formats internal error `code` with `severity`, matching `Sch_ErrorText`.
///
/// Returns `None` if `code` is outside `0..34`.
#[must_use]
pub fn format_error_text(code: i32, severity: i32) -> Option<String> {
    let idx = usize::try_from(code).ok()?;
    let entry = *ERROR_TABLE.get(idx)?;
    let (_, tail) = split_table_entry(entry);
    let sev = severity_char(severity);
    Some(format!("**** {sev} [{code:03}]{tail}"))
}

/// Formats VM message `code`, matching `Sch_MessageText`.
///
/// Returns `None` if `code` is outside `0..34`.
#[must_use]
pub fn format_message_text(code: i32) -> Option<String> {
    let idx = usize::try_from(code).ok()?;
    let entry = *MESSAGE_TABLE.get(idx)?;
    let (_, tail) = split_table_entry(entry);
    Some(format!("**** [{code:03}]{tail}"))
}

/// Formats a reader error line in raw bytes matching `Reader_ErrorLine` (without trailing NUL).
///
/// Preserves retail `line_bytes` (including any terminating `\n` or `0xFF`) followed by an extra
/// `\n`, `max(col - 1, 0)` spaces, `'^'`, and `\n`.
#[must_use]
pub fn format_reader_error_line_bytes(line: i32, col: i32, line_bytes: &[u8]) -> Vec<u8> {
    let header = format!("({line}:{col})\n");
    let spaces = usize::try_from(col.saturating_sub(1)).unwrap_or(0);
    let mut out = Vec::with_capacity(header.len() + line_bytes.len() + spaces + 3);
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(line_bytes);
    out.push(b'\n');
    out.resize(out.len() + spaces, b' ');
    out.push(b'^');
    out.push(b'\n');
    out
}

/// Formats a reader error line as a UTF-8 [`String`], decoding CP1251 `line_bytes` at the boundary.
#[must_use]
pub fn format_reader_error_line(line: i32, col: i32, line_bytes: &[u8]) -> String {
    let decoded = decode_cp1251(line_bytes);
    let spaces = usize::try_from(col.saturating_sub(1)).unwrap_or(0);
    let mut out = format!("({line}:{col})\n{decoded}\n");
    for _ in 0..spaces {
        out.push(' ');
    }
    out.push_str("^\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_34_table_indices_match_their_prefixes() {
        for (i, &entry) in ERROR_TABLE.iter().enumerate() {
            let (parsed, tail) = split_table_entry(entry);
            assert_eq!(parsed, i as i32);
            let formatted = format_error_text(i as i32, 768).unwrap();
            assert_eq!(formatted, format!("**** I [{i:03}]{tail}"));
        }
        for (i, &entry) in MESSAGE_TABLE.iter().enumerate() {
            let (parsed, tail) = split_table_entry(entry);
            assert_eq!(parsed, i as i32);
            let formatted = format_message_text(i as i32).unwrap();
            assert_eq!(formatted, format!("**** [{i:03}]{tail}"));
        }
    }

    #[test]
    fn severity_mapping_and_bounds() {
        assert_eq!(severity_char(-1), '?');
        assert_eq!(severity_char(0), '?');
        assert_eq!(severity_char(1), 'F');
        assert_eq!(severity_char(255), 'F');
        assert_eq!(severity_char(256), 'E');
        assert_eq!(severity_char(511), 'E');
        assert_eq!(severity_char(512), 'W');
        assert_eq!(severity_char(767), 'W');
        assert_eq!(severity_char(768), 'I');
        assert_eq!(severity_char(1024), 'I');

        assert_eq!(
            format_error_text(16, 512).as_deref(),
            Some("**** W [016] Supplimantary Info:")
        );
        assert_eq!(
            format_error_text(20, 768).as_deref(),
            Some("**** I [020] Syntax error %s %s")
        );
        assert_eq!(
            format_message_text(8).as_deref(),
            Some("**** [008] Can not open file %s")
        );
        assert_eq!(format_error_text(-1, 1), None);
        assert_eq!(format_error_text(34, 1), None);
        assert_eq!(format_message_text(-1), None);
        assert_eq!(format_message_text(34), None);
    }

    #[test]
    fn reader_error_line_preserves_retail_double_newline_and_caret() {
        let raw = format_reader_error_line_bytes(3, 5, b"(foo \xcf\xf0\xe8\xe2\xe5\xf2)\n");
        assert_eq!(raw, b"(3:5)\n(foo \xcf\xf0\xe8\xe2\xe5\xf2)\n\n    ^\n");
        let utf8 = format_reader_error_line(3, 5, b"(foo \xcf\xf0\xe8\xe2\xe5\xf2)\n");
        assert_eq!(utf8, "(3:5)\n(foo Привет)\n\n    ^\n");
        assert_eq!(
            format_reader_error_line_bytes(1, 0, b"\xff"),
            b"(1:0)\n\xff\n^\n"
        );
    }
}
