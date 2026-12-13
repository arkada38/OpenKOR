//! UTF-8 Scheme S-expression AST (`Datum`), character predicates, and symbol matching.
//!
//! All strings and symbols stored inside `openkor-script` are UTF-8; CP1251 decoding/encoding
//! happens strictly at byte I/O boundaries via `openkor_formats::cp1251`.

use std::cmp::Ordering;

use crate::number::ScriptNumber;

/// Pure-Rust UTF-8 representation of a Scheme datum.
#[derive(Debug, Clone, PartialEq)]
pub enum Datum {
    /// Empty list `()` / empty script value.
    Nil,
    /// Scheme boolean (`#t` / `#f`).
    Bool(bool),
    /// Scheme character (CP1251 bytes decoded bijectively to Unicode BMP `char` at I/O boundary).
    Char(char),
    /// End-of-file sentinel returned when reading past the last datum.
    Eof,
    /// Scheme complex/real number with exactness flag.
    Number(ScriptNumber),
    /// UTF-8 string literal (decoded from CP1251 at I/O boundary).
    String(String),
    /// UTF-8 identifier/symbol (decoded from CP1251 at I/O boundary).
    Symbol(String),
    /// Cons cell `(car . cdr)`.
    Pair(Box<(Datum, Datum)>),
    /// Scheme vector `#(...)`.
    Vector(Vec<Datum>),
    /// Unspecified value (`#<unspecified>`).
    Unspecified,
}

impl Drop for Datum {
    /// Iterative drop prevents stack overflow on long flat Scheme lists.
    fn drop(&mut self) {
        let mut stack = Vec::new();
        match self {
            Self::Pair(pair) => {
                stack.push(std::mem::replace(&mut pair.0, Self::Nil));
                stack.push(std::mem::replace(&mut pair.1, Self::Nil));
            }
            Self::Vector(elems) => stack.append(elems),
            _ => return,
        }
        while let Some(mut node) = stack.pop() {
            match &mut node {
                Self::Pair(pair) => {
                    stack.push(std::mem::replace(&mut pair.0, Self::Nil));
                    stack.push(std::mem::replace(&mut pair.1, Self::Nil));
                }
                Self::Vector(elems) => stack.append(elems),
                _ => {}
            }
        }
    }
}

impl Datum {
    /// Constructs a cons pair `(car . cdr)`.
    #[must_use]
    pub fn pair(car: Datum, cdr: Datum) -> Self {
        Self::Pair(Box::new((car, cdr)))
    }

    /// Constructs a proper Scheme list from an iterator of elements.
    #[must_use]
    pub fn list<I>(elems: I) -> Self
    where
        I: IntoIterator<Item = Datum>,
        I::IntoIter: DoubleEndedIterator,
    {
        elems
            .into_iter()
            .rev()
            .fold(Self::Nil, |cdr, car| Self::pair(car, cdr))
    }

    /// Returns `true` if `self` is a `Symbol` matching `name` ASCII case-insensitively.
    #[must_use]
    pub fn is_symbol_named(&self, name: &str) -> bool {
        match self {
            Self::Symbol(s) => ascii_eq_nocase(s, name),
            _ => false,
        }
    }
}

/// Retail `Sch_IsSpaceChar` (`(c as u8) <= 32`).
///
/// Note: for `-1` (`EOF`), `(-1i32 as u8) == 255`, so `is_space(-1)` is `false`.
#[must_use]
pub const fn is_space(c: i32) -> bool {
    (c as u8) <= 32
}

/// Retail `Sch_IsSpaceOrEof` (`c <= 32 || c == -1`).
#[must_use]
pub const fn is_space_or_eof(c: i32) -> bool {
    c <= 32 || c == -1
}

/// Retail `Sch_IsSymbolChar`: matches the 19 allowed Scheme punctuation characters on `(c as u8)`.
#[must_use]
pub const fn is_symbol_char(c: i32) -> bool {
    matches!(
        c as u8,
        b'|' | b'!'
            | b'$'
            | b'%'
            | b'&'
            | b'*'
            | b'+'
            | b'-'
            | b'.'
            | b'/'
            | b':'
            | b'<'
            | b'='
            | b'>'
            | b'?'
            | b'@'
            | b'^'
            | b'_'
            | b'~'
    )
}

/// ASCII case-insensitive string equality matching C-locale `_stricmp == 0` on CP1251-decoded UTF-8.
#[must_use]
pub fn ascii_eq_nocase(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b)
}

/// Deterministic ASCII case-insensitive ordering over UTF-8 strings (for `BTreeMap` keys).
#[must_use]
pub fn ascii_cmp_nocase(a: &str, b: &str) -> Ordering {
    let mut ia = a.chars().map(|ch| ch.to_ascii_lowercase());
    let mut ib = b.chars().map(|ch| ch.to_ascii_lowercase());
    loop {
        match (ia.next(), ib.next()) {
            (Some(ca), Some(cb)) => match ca.cmp(&cb) {
                Ordering::Equal => continue,
                ord => return ord,
            },
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use openkor_formats::cp1251::decode_cp1251;

    #[test]
    fn char_predicates_match_retail_across_all_256_bytes_and_eof() {
        assert!(!is_space(-1));
        assert!(is_space_or_eof(-1));
        assert!(!is_symbol_char(-1));
        assert!(is_space(256)); // (256 as u8) == 0 <= 32
        assert!(!is_space_or_eof(256));

        let expected_symbols = b"|!$%&*+-./:<=>?@^_~";
        for b in 0u8..=255 {
            let c = i32::from(b);
            assert_eq!(is_space(c), b <= 32);
            assert_eq!(is_space_or_eof(c), b <= 32);
            assert_eq!(is_symbol_char(c), expected_symbols.contains(&b));
        }
    }

    #[test]
    fn ascii_nocase_matching_and_cp1251_utf8_semantics() {
        assert!(ascii_eq_nocase("Define", "define"));
        assert!(ascii_eq_nocase("CAR", "car"));
        assert!(!ascii_eq_nocase("car", "cdr"));

        // Retail C-locale _stricmp does not fold CP1251 Cyrillic case.
        let upper = decode_cp1251(b"\xcf\xd0\xc8\xc2\xc5\xd2"); // "ПРИВЕТ"
        let lower = decode_cp1251(b"\xef\xf0\xe8\xe2\xe5\xf2"); // "привет"
        assert!(ascii_eq_nocase(&upper, &upper));
        assert!(!ascii_eq_nocase(&upper, &lower));

        let sym = Datum::Symbol("LoadRoom".to_string());
        assert!(sym.is_symbol_named("loadroom"));
        assert!(!sym.is_symbol_named("LoadRoad"));

        assert_eq!(ascii_cmp_nocase("Alpha", "alpha"), Ordering::Equal);
        assert_eq!(ascii_cmp_nocase("alpha", "Beta"), Ordering::Less);
        assert_eq!(ascii_cmp_nocase("Beta", "alpha"), Ordering::Greater);
    }
}
