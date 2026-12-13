//! Canonical Windows-1251 ↔ UTF-8 / UTF-16 codecs for retail HT2 files.
//!
//! Preserves all 256 byte values, supports dual-locale CP1252-widened UTF-16
//! decoding (needed for English-Windows `.pl1` CFBF saves), and provides
//! retail pager font encoding (`Ё/ё -> Е/е`, `«/» -> "`, `–/— -> -`, `№ -> #`).

/// Official 128-entry Windows-1251 (`0x80..=0xFF`) → Unicode BMP (`u16`) table.
pub const CP1251_TO_UTF16: [u16; 128] = [
    0x0402, 0x0403, 0x201A, 0x0453, 0x201E, 0x2026, 0x2020, 0x2021, // 80..87
    0x20AC, 0x2030, 0x0409, 0x2039, 0x040A, 0x040C, 0x040B, 0x040F, // 88..8F
    0x0452, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014, // 90..97
    0x0098, 0x2122, 0x0459, 0x203A, 0x045A, 0x045C, 0x045B, 0x045F, // 98..9F
    0x00A0, 0x040E, 0x045E, 0x0408, 0x00A4, 0x0490, 0x00A6, 0x00A7, // A0..A7
    0x0401, 0x00A9, 0x0404, 0x00AB, 0x00AC, 0x00AD, 0x00AE, 0x0407, // A8..AF
    0x00B0, 0x00B1, 0x0406, 0x0456, 0x0491, 0x00B5, 0x00B6, 0x00B7, // B0..B7
    0x0451, 0x2116, 0x0454, 0x00BB, 0x0458, 0x0405, 0x0455, 0x0457, // B8..BF
    0x0410, 0x0411, 0x0412, 0x0413, 0x0414, 0x0415, 0x0416, 0x0417, // C0..C7
    0x0418, 0x0419, 0x041A, 0x041B, 0x041C, 0x041D, 0x041E, 0x041F, // C8..CF
    0x0420, 0x0421, 0x0422, 0x0423, 0x0424, 0x0425, 0x0426, 0x0427, // D0..D7
    0x0428, 0x0429, 0x042A, 0x042B, 0x042C, 0x042D, 0x042E, 0x042F, // D8..DF
    0x0430, 0x0431, 0x0432, 0x0433, 0x0434, 0x0435, 0x0436, 0x0437, // E0..E7
    0x0438, 0x0439, 0x043A, 0x043B, 0x043C, 0x043D, 0x043E, 0x043F, // E8..EF
    0x0440, 0x0441, 0x0442, 0x0443, 0x0444, 0x0445, 0x0446, 0x0447, // F0..F7
    0x0448, 0x0449, 0x044A, 0x044B, 0x044C, 0x044D, 0x044E, 0x044F, // F8..FF
];

/// Windows-1252 (`0x80..=0x9F`) codepoints so English-Windows widened `.pl1`
/// CFBF directory names recover their original CP1251 bytes cleanly.
const CP1252_LOW: [u16; 32] = [
    0x20AC, 0x0081, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, //
    0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0x008D, 0x017D, 0x008F, //
    0x0090, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014, //
    0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0x009D, 0x017E, 0x0178,
];

/// Maps a single CP1251 byte to its Unicode BMP `u16` code unit.
#[must_use]
#[inline]
pub const fn byte_to_utf16(b: u8) -> u16 {
    if b < 0x80 {
        b as u16
    } else {
        CP1251_TO_UTF16[(b - 0x80) as usize]
    }
}

/// Maps a raw CP1251 byte to its Windows-1252-widened UTF-16 code unit
/// (matching retail `king.exe` `MultiByteToWideChar(CP_ACP=1252, ...)`).
#[must_use]
#[inline]
pub const fn cp1252_byte_to_utf16(b: u8) -> u16 {
    if b < 0x80 {
        b as u16
    } else if b < 0xA0 {
        CP1252_LOW[(b - 0x80) as usize]
    } else {
        b as u16
    }
}

/// Returns `true` if `u` is a Windows-1252-widened code unit that never occurs
/// in valid CP1251-decoded UTF-16 (`U+00C0..=U+00FF` or CP1252-only `0x80..=0x9F`).
#[must_use]
#[inline]
pub const fn is_cp1252_widened_marker(u: u16) -> bool {
    (u >= 0x00C0 && u <= 0x00FF)
        || matches!(
            u,
            0x0152 | 0x0153 | 0x0160 | 0x0161 | 0x0178 | 0x017D | 0x017E | 0x0192 | 0x02C6 | 0x02DC
        )
}

/// Maps a Unicode BMP `u16` code unit to a CP1251 byte, including dual-locale
/// CP1252-widened (`U+0080..=U+00FF` + `CP1252_LOW`) recovery for `.pl1` saves.
#[must_use]
pub fn utf16_unit_to_cp1251(u: u16) -> u8 {
    if u < 0x80 {
        return u as u8;
    }
    for (i, &code) in CP1251_TO_UTF16.iter().enumerate() {
        if code == u {
            return (0x80 + i) as u8;
        }
    }
    if u <= 0xFF {
        return u as u8;
    }
    for (i, &code) in CP1252_LOW.iter().enumerate() {
        if code == u {
            return (0x80 + i) as u8;
        }
    }
    b'?'
}

/// Decodes a CP1251 byte slice into a UTF-8 [`String`].
#[must_use]
pub fn decode_cp1251(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len());
    for &b in bytes {
        let u = u32::from(byte_to_utf16(b));
        if let Some(ch) = char::from_u32(u) {
            out.push(ch);
        }
    }
    out
}

/// Encodes a UTF-8 string into CP1251 bytes (unmappable characters become `b'?'`).
#[must_use]
pub fn encode_cp1251(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    for ch in s.chars() {
        let code = ch as u32;
        if code < 0x80 {
            out.push(code as u8);
        } else if let Ok(u16_code) = u16::try_from(code) {
            let mut found = None;
            for (i, &mapped) in CP1251_TO_UTF16.iter().enumerate() {
                if mapped == u16_code {
                    found = Some((0x80 + i) as u8);
                    break;
                }
            }
            out.push(found.unwrap_or(b'?'));
        } else {
            out.push(b'?');
        }
    }
    out
}

/// Encodes UTF-8 text into CP1251 for retail HT2 pager/UI bitmap fonts, which
/// omit `Ё`/`ё`/`«`/`»`/`–`/`—`/`№` (`Ё/ё -> Е/е`, `«/» -> "`, `–/— -> -`, `№ -> #`).
#[must_use]
pub fn encode_cp1251_pager(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    for ch in s.chars() {
        let byte = match ch {
            '\u{0000}'..='\u{007F}' => ch as u8,
            'Ё' => 0xC5, // Е
            'ё' => 0xE5, // е
            'А'..='Я' => 0xC0 + ((ch as u32) - ('А' as u32)) as u8,
            'а'..='я' => 0xE0 + ((ch as u32) - ('а' as u32)) as u8,
            '«' | '»' => b'"',
            '°' => 0xB0,
            '–' | '—' => b'-',
            '№' => b'#',
            _ => b'?',
        };
        out.push(byte);
    }
    out
}

/// Converts a CP1251 byte slice into UTF-16 code units.
#[must_use]
pub fn cp1251_to_utf16(bytes: &[u8]) -> Vec<u16> {
    bytes.iter().copied().map(byte_to_utf16).collect()
}

/// Converts a CP1251 byte slice into Windows-1252-widened UTF-16 code units.
#[must_use]
pub fn cp1251_to_cp1252_utf16(bytes: &[u8]) -> Vec<u16> {
    bytes.iter().copied().map(cp1252_byte_to_utf16).collect()
}

/// Converts UTF-16 code units into CP1251 bytes (including dual-locale CP1252 recovery).
#[must_use]
pub fn utf16_to_cp1251(units: &[u16]) -> Vec<u8> {
    units.iter().copied().map(utf16_unit_to_cp1251).collect()
}

/// Uppercases ASCII (`a..=z`) and Russian Cyrillic (`а..=я`, `ё`) bytes in CP1251.
#[must_use]
#[inline]
pub const fn cp1251_upper_byte(b: u8) -> u8 {
    if b.is_ascii_lowercase() || b >= 0xE0 {
        b - 0x20
    } else if b == 0xB8 {
        0xA8
    } else {
        b
    }
}

/// Case-insensitive comparison for CP1251 byte strings (ASCII + Russian Cyrillic).
#[must_use]
pub fn cp1251_eq_nocase(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(&x, &y)| cp1251_upper_byte(x) == cp1251_upper_byte(y))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_256_cp1251_bytes_round_trip_utf8_and_utf16() {
        for b in 0u8..=255 {
            let u = byte_to_utf16(b);
            assert_eq!(utf16_unit_to_cp1251(u), b);
            let s = decode_cp1251(&[b]);
            let back = encode_cp1251(&s);
            assert_eq!(back, vec![b]);
        }
    }

    #[test]
    fn cyrillic_and_dual_locale_cp1252_widened_decode() {
        // "Прицеп" in CP1251 = CF F0 E8 F6 E5 EF
        let pricep = [0xCFu8, 0xF0, 0xE8, 0xF6, 0xE5, 0xEF];
        assert_eq!(decode_cp1251(&pricep), "Прицеп");
        assert_eq!(encode_cp1251("Прицеп"), pricep);

        let u16_ru = cp1251_to_utf16(&pricep);
        assert_eq!(u16_ru, [0x041F, 0x0440, 0x0438, 0x0446, 0x0435, 0x043F]);
        assert_eq!(utf16_to_cp1251(&u16_ru), pricep);

        // English-Windows CP1252-widened Latin-1 code units recover original CP1251 bytes.
        let widened_en = [0x00CFu16, 0x00F0, 0x00E8, 0x00F6, 0x00E5, 0x00EF];
        assert_eq!(utf16_to_cp1251(&widened_en), pricep);

        // CP1252 low range (0x80..=0x9F) special codepoints (e.g. U+0152 -> 0x8C, U+017D -> 0x8E)
        assert_eq!(utf16_unit_to_cp1251(0x0152), 0x8C);
        assert_eq!(utf16_unit_to_cp1251(0x017D), 0x8E);
    }

    #[test]
    fn pager_encoding_and_case_insensitive_compare() {
        let pager = encode_cp1251_pager("Тест «ёж» — Ё№°");
        assert_eq!(decode_cp1251(&pager), "Тест \"еж\" - Е#°");
        assert!(cp1251_eq_nocase(
            &encode_cp1251("ПрицепЁ"),
            &encode_cp1251("прицепё")
        ));
        assert!(!cp1251_eq_nocase(b"abc", b"abd"));
    }

    #[test]
    fn cp1252_widening_and_marker_have_no_false_positives_on_cp1251() {
        for &u in &CP1251_TO_UTF16 {
            assert!(
                !is_cp1252_widened_marker(u),
                "valid CP1251 UTF-16 unit U+{u:04X} must not trigger CP1252 marker"
            );
        }
        for b in 0u8..=0x7F {
            assert_eq!(cp1252_byte_to_utf16(b), u16::from(b));
            assert!(!is_cp1252_widened_marker(u16::from(b)));
        }
        // Russian Cyrillic bytes (0xC0..=0xFF) widen to Latin-1 U+00C0..=U+00FF and trigger marker.
        for b in 0xC0u8..=0xFF {
            let u = cp1252_byte_to_utf16(b);
            assert_eq!(u, u16::from(b));
            assert!(is_cp1252_widened_marker(u));
        }
        // CP1252-only low-range codepoints (`0x80..=0x9F`).
        assert_eq!(cp1252_byte_to_utf16(0x80), 0x20AC);
        assert_eq!(cp1252_byte_to_utf16(0x8C), 0x0152);
        assert!(is_cp1252_widened_marker(0x0152));
        assert_eq!(
            cp1251_to_cp1252_utf16(&[b'A', 0x8C, 0xCF]),
            [0x0041, 0x0152, 0x00CF]
        );
    }
}
