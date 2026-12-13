//! Retail Scheme datum serializer matching `Sch_Write`, `Sch_WriteListTail`, and `Sch_CaretLine`.
//!
//! Internally formats UTF-8 and encodes to retail CP1251 bytes exclusively via
//! `openkor_formats::cp1251::encode_cp1251` at the byte output boundary.

use openkor_formats::cp1251::encode_cp1251;

use crate::datum::Datum;

/// Serializes `datum` into UTF-8 text matching retail `Sch_Write` spacing and escaping.
#[must_use]
pub fn write_datum_utf8(datum: &Datum) -> String {
    let mut out = String::new();
    let mut depth = 0i32;
    write_inner(datum, &mut depth, &mut out);
    out
}

/// Serializes `datum` into retail CP1251 bytes via `openkor_formats::cp1251::encode_cp1251`.
#[must_use]
pub fn write_datum_cp1251(datum: &Datum) -> Vec<u8> {
    encode_cp1251(&write_datum_utf8(datum))
}

pub(crate) fn write_caret_line(depth: i32, out: &mut String) {
    out.push_str("\r\n");
    for _ in 0..depth.saturating_sub(1) {
        out.push_str("  ");
    }
}

pub(crate) fn write_escaped_string(s: &str, out: &mut String) {
    out.push_str(" \"");
    for ch in s.chars() {
        match ch {
            '\n' => out.push_str("\\n"),
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\0' => break,
            other => out.push(other),
        }
    }
    out.push_str("\" ");
}

pub(crate) fn write_char_literal(ch: char, out: &mut String) {
    out.push(' ');
    match ch {
        '\n' => out.push_str("#\\newline"),
        ' ' => out.push_str("#\\space"),
        other => {
            out.push_str("#\\");
            out.push(other);
        }
    }
    out.push(' ');
}

pub(crate) fn write_symbol_literal(s: &str, out: &mut String) {
    out.push(' ');
    for ch in s.chars() {
        if ch == '\0' {
            break;
        }
        out.push(ch);
    }
    out.push(' ');
}

fn write_inner(datum: &Datum, depth: &mut i32, out: &mut String) {
    match datum {
        Datum::Nil | Datum::Eof => out.push_str("()"),
        Datum::Pair(pair) => {
            *depth += 1;
            write_caret_line(*depth, out);
            out.push('(');
            write_inner(&pair.0, depth, out);
            let mut cur = &pair.1;
            loop {
                match cur {
                    Datum::Nil | Datum::Eof => {
                        out.push(')');
                        *depth -= 1;
                        break;
                    }
                    Datum::Pair(next) => {
                        write_inner(&next.0, depth, out);
                        cur = &next.1;
                    }
                    other => {
                        out.push_str(" . ");
                        write_inner(other, depth, out);
                        out.push(')');
                        *depth -= 1;
                        break;
                    }
                }
            }
        }
        Datum::String(s) => write_escaped_string(s, out),
        Datum::Number(n) => {
            out.push(' ');
            out.push_str(&n.format_script());
            out.push(' ');
        }
        Datum::Bool(b) => {
            out.push(' ');
            out.push_str(if *b { "#t" } else { "#f" });
            out.push(' ');
        }
        Datum::Char(ch) => write_char_literal(*ch, out),
        Datum::Symbol(s) => write_symbol_literal(s, out),
        Datum::Vector(elems) => {
            out.push_str(" #(");
            for elem in elems {
                write_inner(elem, depth, out);
            }
            out.push_str(") ");
        }
        Datum::Unspecified => out.push_str("#<unspecified>"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::number::ScriptNumber;
    use crate::reader::read_all_from_bytes;

    #[test]
    fn writes_primitives_escaping_indentation_and_dotted_pairs() {
        assert_eq!(write_datum_utf8(&Datum::Nil), "()");
        assert_eq!(write_datum_utf8(&Datum::Bool(true)), " #t ");
        assert_eq!(write_datum_utf8(&Datum::Bool(false)), " #f ");
        assert_eq!(write_datum_utf8(&Datum::Char('\n')), " #\\newline ");
        assert_eq!(write_datum_utf8(&Datum::Char(' ')), " #\\space ");
        assert_eq!(write_datum_utf8(&Datum::Char('Z')), " #\\Z ");
        assert_eq!(write_datum_utf8(&Datum::Unspecified), "#<unspecified>");
        assert_eq!(
            write_datum_utf8(&Datum::String("a\nb\\c\"d\0ignored".into())),
            " \"a\\nb\\\\c\\\"d\" "
        );
        assert_eq!(
            write_datum_utf8(&Datum::pair(
                Datum::Symbol("x".into()),
                Datum::Number(ScriptNumber::from_i32(7, false))
            )),
            "\r\n( x  .  7 )"
        );
        // Nested list gets two-space indent per nesting level.
        let nested = Datum::list([
            Datum::Symbol("outer".into()),
            Datum::list([Datum::Number(ScriptNumber::from_i32(1, false))]),
        ]);
        assert_eq!(write_datum_utf8(&nested), "\r\n( outer \r\n  ( 1 ))");
    }

    #[test]
    fn cp1251_cyrillic_and_complex_roundtrip() {
        let datum = Datum::list([
            Datum::Symbol("cargo".into()),
            Datum::String("Дальнобойщики 2\n\"Король дорог\"".into()),
            Datum::Vector(vec![
                Datum::Number(ScriptNumber::new(12.5, 0.0, false)),
                Datum::Number(ScriptNumber::new(3.0, 4.0, true)),
                Datum::Char('Я'),
            ]),
            Datum::pair(Datum::Bool(true), Datum::Bool(false)),
        ]);
        let cp1251 = write_datum_cp1251(&datum);
        let (parsed, diags) = read_all_from_bytes(&cp1251);
        assert!(diags.is_empty(), "unexpected diagnostics: {diags:?}");
        assert_eq!(parsed, vec![datum]);
    }
}
