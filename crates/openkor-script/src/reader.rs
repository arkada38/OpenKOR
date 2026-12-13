//! Line-buffered Scheme S-expression reader with `"SDTE"` decryption and CP1251→UTF-8 boundary.
//!
//! Matches retail `Reader_Read`, `Reader_ListTail`, `Reader_String`, `Reader_Char`,
//! `Reader_Vector`, `Reader_Symbol`, `Reader_Fill`, `Reader_SkipBlanks`, `Sch_ParseNumber`,
//! `Num_ReadReal`, `Num_ParseDigits`, `Num_ReadExponent`, and `Deque_ReadDigits`, while
//! hardening untrusted-input boundaries against infinite loops, deep recursion stack overflow,
//! and huge-exponent DoS.

use std::collections::VecDeque;

use openkor_formats::cp1251::{byte_to_utf16, decode_cp1251};
use openkor_vfs::{Vfs, VfsError};

use crate::bigint::{BigInt, Rational, ScriptMathError};
use crate::datum::{Datum, is_space, is_space_or_eof, is_symbol_char};
use crate::errors::format_reader_error_line_bytes;
use crate::number::ScriptNumber;
use crate::rng::{SDTE_SEED, SubtractiveRng, is_sdte_header};

/// Maximum nested list/vector/quote depth accepted by [`ScriptReader`].
pub const MAX_NESTING_DEPTH: usize = 1024;

/// Category of a diagnostic emitted during script reading or number parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ScriptDiagnosticKind {
    /// Reader syntax diagnostic (`Sch_Error(20, 768, msg, caret_line)`).
    ReaderSyntax = 0,
    /// Number parser syntax diagnostic (`Sch_TypeError(20, 768, msg)`).
    NumberSyntax = 1,
    /// Rational zero-denominator error (`g_onError("Rational", "Zero denominator.")`).
    ZeroDenominator = 2,
    /// BigInt limb-cap error (`g_onError("Integer", "Requested length out of range")`).
    BigIntRange = 3,
}

/// Diagnostic emitted by [`ScriptReader`] or [`parse_number_bytes`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptDiagnostic {
    pub kind: ScriptDiagnosticKind,
    pub message: &'static str,
    /// Raw CP1251 `Reader_ErrorLine` bytes (without trailing NUL) when `kind == ReaderSyntax`.
    pub line_bytes: Vec<u8>,
}

/// Byte stream abstraction consumed by [`ScriptReader`].
pub trait ByteSource {
    /// Returns the next byte from the stream, or `None` at EOF.
    fn read_byte(&mut self) -> Option<u8>;
}

/// [`ByteSource`] over an in-memory byte slice.
#[derive(Debug, Clone)]
pub struct SliceSource<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SliceSource<'a> {
    /// Wraps `data` as a [`ByteSource`].
    #[must_use]
    pub const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
}

impl ByteSource for SliceSource<'_> {
    fn read_byte(&mut self) -> Option<u8> {
        let &b = self.data.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }
}

/// Streaming `"SDTE"` auto-decrypting wrapper around any [`ByteSource`].
#[derive(Debug, Clone)]
pub struct SdteSource<S> {
    inner: S,
    header_checked: bool,
    rng: Option<SubtractiveRng>,
    pending: VecDeque<u8>,
}

impl<S: ByteSource> SdteSource<S> {
    /// Wraps `inner` with automatic `"SDTE"` magic header detection and XOR decryption.
    #[must_use]
    pub const fn new(inner: S) -> Self {
        Self {
            inner,
            header_checked: false,
            rng: None,
            pending: VecDeque::new(),
        }
    }

    fn ensure_header(&mut self) {
        if self.header_checked {
            return;
        }
        self.header_checked = true;
        let mut hdr = [0u8; 4];
        let mut n = 0usize;
        while n < 4 {
            match self.inner.read_byte() {
                Some(b) => {
                    hdr[n] = b;
                    n += 1;
                }
                None => break,
            }
        }
        if n == 4 && is_sdte_header(&hdr) {
            self.rng = Some(SubtractiveRng::new(SDTE_SEED));
        } else {
            for &b in &hdr[..n] {
                self.pending.push_back(b);
            }
        }
    }
}

impl<S: ByteSource> ByteSource for SdteSource<S> {
    fn read_byte(&mut self) -> Option<u8> {
        self.ensure_header();
        if let Some(b) = self.pending.pop_front() {
            return Some(b);
        }
        let mut b = self.inner.read_byte()?;
        if let Some(rng) = self.rng.as_mut() {
            let mut single = [b];
            rng.xor_bytes(&mut single);
            b = single[0];
        }
        Some(b)
    }
}

/// Stateful line-buffered Scheme reader matching retail `ScriptReader`.
pub struct ScriptReader<S: ByteSource> {
    source: S,
    buf: VecDeque<i32>,
    line_buf: Vec<u8>,
    line: i32,
    col: i32,
}

enum ReadFrame {
    Quote(&'static str),
    ListElem(Vec<Datum>),
    ListDot(Vec<Datum>),
    Vector(Vec<Datum>),
}

impl<S: ByteSource> ScriptReader<S> {
    /// Creates a new line-buffered reader over `source`.
    #[must_use]
    pub fn new(source: S) -> Self {
        Self {
            source,
            buf: VecDeque::new(),
            line_buf: Vec::new(),
            line: 0,
            col: 0,
        }
    }

    /// Reads one S-expression datum, forwarding any diagnostics to `on_diag`.
    ///
    /// Uses an explicit heap frame stack so arbitrarily nested lists, vectors, and
    /// quote forms cannot overflow debug or mobile thread stacks.
    pub fn read_datum_with<F>(&mut self, on_diag: &mut F) -> Datum
    where
        F: FnMut(ScriptDiagnostic),
    {
        let mut stack: Vec<ReadFrame> = Vec::new();
        loop {
            let mut value = loop {
                self.fill(1);
                self.skip_blanks();
                let c = self.peek(0);
                match c {
                    -1 => {
                        self.drop_char();
                        break Datum::Eof;
                    }
                    0x28 /* '(' */ => {
                        self.drop_char();
                        self.fill(1);
                        self.skip_blanks();
                        if stack.len() >= MAX_NESTING_DEPTH {
                            self.emit_reader_error("Maximum nesting depth exceeded", on_diag);
                            break Datum::Nil;
                        }
                        self.fill(1);
                        if self.peek(0) == i32::from(b')') {
                            self.drop_char();
                            break Datum::Nil;
                        }
                        stack.push(ReadFrame::ListElem(Vec::new()));
                    }
                    0x22 /* '"' */ => break self.read_string(on_diag),
                    0x27 /* '\'' */ | 0x60 /* '`' */ => {
                        let name = if c == i32::from(b'\'') {
                            "quote"
                        } else {
                            "quasiquote"
                        };
                        self.drop_char();
                        if stack.len() >= MAX_NESTING_DEPTH {
                            self.emit_reader_error("Maximum nesting depth exceeded", on_diag);
                            break Datum::list([Datum::Symbol(name.to_string()), Datum::Nil]);
                        }
                        stack.push(ReadFrame::Quote(name));
                    }
                    0x2C /* ',' */ => {
                        self.fill(2);
                        let name = if self.peek(1) == i32::from(b'@') {
                            self.drop_char();
                            "unquote-splicing"
                        } else {
                            "unquote"
                        };
                        self.drop_char();
                        if stack.len() >= MAX_NESTING_DEPTH {
                            self.emit_reader_error("Maximum nesting depth exceeded", on_diag);
                            break Datum::list([Datum::Symbol(name.to_string()), Datum::Nil]);
                        }
                        stack.push(ReadFrame::Quote(name));
                    }
                    0x2B /* '+' */ | 0x2D /* '-' */ | 0x2E /* '.' */ => {
                        self.fill(2);
                        if is_ascii_digit_i32(self.peek(1)) {
                            break self.read_number(on_diag);
                        }
                        break self.read_symbol();
                    }
                    0x23 /* '#' */ => {
                        self.fill(2);
                        match self.peek(1) {
                            0x28 /* '(' */ => {
                                self.drop_char();
                                self.drop_char();
                                if stack.len() >= MAX_NESTING_DEPTH {
                                    self.emit_reader_error(
                                        "Maximum nesting depth exceeded",
                                        on_diag,
                                    );
                                    break Datum::Vector(Vec::new());
                                }
                                self.skip_blanks();
                                if self.peek(0) == i32::from(b')') {
                                    self.drop_char();
                                    break Datum::Vector(Vec::new());
                                }
                                if self.peek(0) == -1 {
                                    // Safety guard: retail loops forever on unterminated `#(...)`.
                                    self.emit_reader_error("Unexpected EOF", on_diag);
                                    break Datum::Vector(Vec::new());
                                }
                                stack.push(ReadFrame::Vector(Vec::new()));
                            }
                            0x5C /* '\\' */ => break self.read_char(on_diag),
                            0x62 /* 'b' */
                            | 0x64 /* 'd' */
                            | 0x65 /* 'e' */
                            | 0x69 /* 'i' */
                            | 0x6F /* 'o' */
                            | 0x78 /* 'x' */ => break self.read_number(on_diag),
                            0x74 /* 't' */ => {
                                self.drop_char();
                                self.drop_char();
                                break Datum::Bool(true);
                            }
                            0x66 /* 'f' */ => {
                                self.drop_char();
                                self.drop_char();
                                break Datum::Bool(false);
                            }
                            0x7C /* '|' */ => {
                                // Retail quirk: loop stops at "|#" and falls through so '|' is
                                // read as symbol "|" leaving '#' in the stream.
                                loop {
                                    self.fill(2);
                                    if self.peek(0) == i32::from(b'|')
                                        && self.peek(1) == i32::from(b'#')
                                    {
                                        break;
                                    }
                                    if self.peek(0) == -1 {
                                        self.emit_reader_error("Unclosed comment", on_diag);
                                        break;
                                    }
                                    self.drop_char();
                                }
                                if self.peek(0) == -1 {
                                    break Datum::Eof;
                                }
                                break self.read_symbol();
                            }
                            _ => {
                                // Safety guard: retail falls through and loops forever on unknown `#?`.
                                self.emit_reader_error("Unexpected symbol", on_diag);
                                if self.peek(0) == -1 {
                                    break Datum::Eof;
                                }
                                self.drop_char();
                            }
                        }
                    }
                    _ => {
                        if is_ascii_digit_i32(c) {
                            break self.read_number(on_diag);
                        }
                        if is_ascii_alnum_i32(c) || is_symbol_char(c) {
                            break self.read_symbol();
                        }
                        // Safety guard: advance past illegal char so `]` etc. cannot hang.
                        self.emit_reader_error("Unexpected symbol", on_diag);
                        self.drop_char();
                    }
                }
            };

            loop {
                match stack.pop() {
                    None => return value,
                    Some(ReadFrame::Quote(name)) => {
                        value =
                            Datum::list([Datum::Symbol(name.to_string()), normalize_nested(value)]);
                    }
                    Some(ReadFrame::ListElem(mut elems)) => {
                        elems.push(normalize_nested(value));
                        self.skip_blanks();
                        self.fill(2);
                        if self.peek(0) == -1 {
                            self.emit_reader_error("Unexpected EOF", on_diag);
                            value = elems
                                .into_iter()
                                .rev()
                                .fold(Datum::Nil, |cdr, car| Datum::pair(car, cdr));
                        } else if self.peek(0) == i32::from(b'.') && is_space_or_eof(self.peek(1)) {
                            self.drop_char();
                            stack.push(ReadFrame::ListDot(elems));
                            break;
                        } else if self.peek(0) == i32::from(b')') {
                            self.drop_char();
                            value = elems
                                .into_iter()
                                .rev()
                                .fold(Datum::Nil, |cdr, car| Datum::pair(car, cdr));
                        } else {
                            stack.push(ReadFrame::ListElem(elems));
                            break;
                        }
                    }
                    Some(ReadFrame::ListDot(elems)) => {
                        let tail = normalize_nested(value);
                        self.skip_blanks();
                        self.fill(1);
                        if self.peek(0) == i32::from(b')') {
                            self.drop_char();
                        } else {
                            self.emit_reader_error("Expected )", on_diag);
                        }
                        value = elems
                            .into_iter()
                            .rev()
                            .fold(tail, |cdr, car| Datum::pair(car, cdr));
                    }
                    Some(ReadFrame::Vector(mut elems)) => {
                        elems.push(normalize_nested(value));
                        self.skip_blanks();
                        if self.peek(0) == i32::from(b')') {
                            self.drop_char();
                            value = Datum::Vector(elems);
                        } else if self.peek(0) == -1 {
                            self.emit_reader_error("Unexpected EOF", on_diag);
                            value = Datum::Vector(elems);
                        } else {
                            stack.push(ReadFrame::Vector(elems));
                            break;
                        }
                    }
                }
            }
        }
    }

    /// Reads one S-expression datum and collects all diagnostics.
    pub fn read_datum(&mut self) -> (Datum, Vec<ScriptDiagnostic>) {
        let mut diags = Vec::new();
        let datum = self.read_datum_with(&mut |d| diags.push(d));
        (datum, diags)
    }

    /// Reads all datums until [`Datum::Eof`], collecting all diagnostics.
    pub fn read_all(&mut self) -> (Vec<Datum>, Vec<ScriptDiagnostic>) {
        let mut datums = Vec::new();
        let mut diags = Vec::new();
        loop {
            let d = self.read_datum_with(&mut |diag| diags.push(diag));
            if matches!(d, Datum::Eof) {
                break;
            }
            datums.push(d);
        }
        (datums, diags)
    }

    /// Drains any buffered non-EOF bytes remaining in the line lookahead queue.
    pub(crate) fn drain_buffered_bytes(&mut self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.buf.len());
        while let Some(c) = self.buf.pop_front() {
            if c >= 0 {
                out.push(c as u8);
            }
        }
        out
    }

    /// Consumes the reader and returns its underlying [`ByteSource`].
    pub(crate) fn into_source(self) -> S {
        self.source
    }

    /// Pulls complete lines into `buf` until `buf.len() >= n` (`Reader_Fill` parity).
    fn fill(&mut self, n: usize) {
        while self.buf.len() < n {
            self.line_buf.clear();
            self.col = 0;
            self.line = self.line.saturating_add(1);
            loop {
                let c = match self.source.read_byte() {
                    Some(b) => i32::from(b),
                    None => -1,
                };
                self.buf.push_back(c);
                self.line_buf.push(c as u8);
                if c == 10 || c == -1 {
                    break;
                }
            }
        }
    }

    fn peek(&self, idx: usize) -> i32 {
        self.buf.get(idx).copied().unwrap_or(-1)
    }

    /// Drops the front char and advances `col` (`Rd_Drop` / `SchReader_Skip`).
    fn drop_char(&mut self) {
        self.fill(1);
        self.buf.pop_front();
        self.col = self.col.saturating_add(1);
    }

    fn emit_reader_error<F: FnMut(ScriptDiagnostic)>(
        &self,
        message: &'static str,
        on_diag: &mut F,
    ) {
        on_diag(ScriptDiagnostic {
            kind: ScriptDiagnosticKind::ReaderSyntax,
            message,
            line_bytes: format_reader_error_line_bytes(self.line, self.col, &self.line_buf),
        });
    }

    fn skip_blanks(&mut self) {
        loop {
            self.fill(1);
            if is_space(self.peek(0)) {
                self.drop_char();
                continue;
            }
            if self.peek(0) != i32::from(b';') {
                return;
            }
            loop {
                self.drop_char();
                self.fill(1);
                let c = self.peek(0);
                if c == -1 {
                    return;
                }
                if c == 10 {
                    break;
                }
            }
        }
    }

    fn read_string<F: FnMut(ScriptDiagnostic)>(&mut self, on_diag: &mut F) -> Datum {
        self.drop_char(); // opening '"'
        let mut raw = Vec::new();
        loop {
            self.fill(1);
            let c = self.peek(0);
            if c == -1 {
                // Safety guard: retail loops forever on unterminated string literal.
                self.emit_reader_error("Unexpected EOF", on_diag);
                break;
            }
            if c == i32::from(b'\\') {
                self.drop_char();
                self.fill(1);
                let e = self.peek(0);
                if e == -1 {
                    self.emit_reader_error("Unexpected EOF", on_diag);
                    break;
                }
                let ch = match e as u8 {
                    b'n' => b'\n',
                    b'r' => b'\r',
                    b't' => b'\t',
                    other => other,
                };
                raw.push(ch);
                self.drop_char();
            } else if c == i32::from(b'"') {
                self.drop_char();
                break;
            } else {
                raw.push(c as u8);
                self.drop_char();
            }
        }
        Datum::String(decode_cp1251(&raw))
    }

    fn read_char<F: FnMut(ScriptDiagnostic)>(&mut self, on_diag: &mut F) -> Datum {
        self.drop_char(); // '#'
        self.drop_char(); // '\\'
        self.fill(1);
        let c = self.peek(0);
        if c == i32::from(b'n') {
            self.fill(8);
            if self.match_char_name(b"newline") {
                return Datum::Char('\n');
            }
            return Datum::Nil;
        }
        if c == i32::from(b's') {
            self.fill(6);
            if self.match_char_name(b"space") {
                return Datum::Char(' ');
            }
            return Datum::Nil;
        }
        if c == -1 {
            self.emit_reader_error("Unexpected EOF", on_diag);
            return Datum::Nil;
        }
        self.drop_char();
        Datum::Char(cp1251_byte_to_char(c as u8))
    }

    fn match_char_name(&mut self, name: &[u8]) -> bool {
        for (i, &expected) in name.iter().enumerate().skip(1) {
            if self.peek(i) != i32::from(expected) {
                return false;
            }
        }
        for _ in 0..name.len() {
            self.drop_char();
        }
        true
    }

    fn read_symbol(&mut self) -> Datum {
        self.fill(1);
        let mut n = 0usize;
        loop {
            if n >= self.buf.len() {
                self.fill(n + 1);
            }
            let c = self.peek(n);
            if is_ascii_alnum_i32(c) || is_symbol_char(c) {
                n += 1;
            } else {
                break;
            }
        }
        let mut raw = Vec::with_capacity(n);
        for _ in 0..n {
            raw.push(self.peek(0) as u8);
            self.drop_char();
        }
        Datum::Symbol(decode_cp1251(&raw))
    }

    fn read_number<F: FnMut(ScriptDiagnostic)>(&mut self, on_diag: &mut F) -> Datum {
        self.fill(1);
        let num = parse_number_deque(&mut self.buf, on_diag);
        Datum::Number(num)
    }
}

/// Parses a single Scheme datum from a byte slice (auto-decrypting `"SDTE"` if present).
#[must_use]
pub fn read_datum_from_bytes(data: &[u8]) -> (Datum, Vec<ScriptDiagnostic>) {
    let mut reader = ScriptReader::new(SdteSource::new(SliceSource::new(data)));
    reader.read_datum()
}

/// Parses all Scheme datums from a byte slice (auto-decrypting `"SDTE"` if present).
#[must_use]
pub fn read_all_from_bytes(data: &[u8]) -> (Vec<Datum>, Vec<ScriptDiagnostic>) {
    let mut reader = ScriptReader::new(SdteSource::new(SliceSource::new(data)));
    reader.read_all()
}

/// Reads and parses all Scheme datums from `path` via [`Vfs`] (case-insensitive, `"SDTE"`-aware).
pub fn read_all_from_vfs(
    vfs: &dyn Vfs,
    path: &str,
) -> Result<(Vec<Datum>, Vec<ScriptDiagnostic>), VfsError> {
    let raw = vfs.read(path)?;
    Ok(read_all_from_bytes(&raw))
}

/// Parses a Scheme number from raw bytes (matching `Sch_ParseNumber` / `Nat_StringToNumber`).
///
/// Returns `(number, consumed_bytes)` and forwards diagnostics to `on_diag`.
pub fn parse_number_bytes_with<F>(bytes: &[u8], on_diag: &mut F) -> (ScriptNumber, usize)
where
    F: FnMut(ScriptDiagnostic),
{
    let mut deque: VecDeque<i32> = bytes.iter().map(|&b| i32::from(b)).collect();
    let initial_len = deque.len();
    let num = parse_number_deque(&mut deque, on_diag);
    let consumed = initial_len - deque.len();
    (num, consumed)
}

/// Parses a Scheme number from raw bytes, returning `(number, consumed_bytes, diagnostics)`.
#[must_use]
pub fn parse_number_bytes(bytes: &[u8]) -> (ScriptNumber, usize, Vec<ScriptDiagnostic>) {
    let mut diags = Vec::new();
    let (num, consumed) = parse_number_bytes_with(bytes, &mut |d| diags.push(d));
    (num, consumed, diags)
}

/// Retail `Sch_ParseNumber` operating solely on a character deque (`pop_front` only, no `col`).
fn parse_number_deque<F: FnMut(ScriptDiagnostic)>(
    deque: &mut VecDeque<i32>,
    on_diag: &mut F,
) -> ScriptNumber {
    let mut inexact = false;
    let mut radix = 10i32;

    for _ in 0..2 {
        if peek_dq(deque, 0) != i32::from(b'#') {
            break;
        }
        match peek_dq(deque, 1) {
            0x69 /* 'i' */ => inexact = true,
            0x65 /* 'e' */ => inexact = false,
            0x62 /* 'b' */ => radix = 2,
            0x6F /* 'o' */ => radix = 8,
            0x64 /* 'd' */ => radix = 10,
            0x78 /* 'x' */ => radix = 16,
            _ => {}
        }
        deque.pop_front();
        deque.pop_front();
    }

    let c0 = peek_dq(deque, 0);
    if (c0 == i32::from(b'+') || c0 == i32::from(b'-')) && peek_dq(deque, 1) == i32::from(b'i') {
        let sign = if c0 == i32::from(b'+') { 1.0 } else { -1.0 };
        deque.pop_front();
        deque.pop_front();
        return ScriptNumber::new(0.0, sign, inexact);
    }

    let re = read_real(deque, radix, on_diag);
    let c = peek_dq(deque, 0);
    let im = if c == i32::from(b'@') {
        deque.pop_front();
        read_real(deque, radix, on_diag)
    } else if c == i32::from(b'+') {
        deque.pop_front();
        if peek_dq(deque, 0) == i32::from(b'i') {
            deque.pop_front();
            Rational::from_i32(1)
        } else {
            let im = read_real(deque, radix, on_diag);
            if peek_dq(deque, 0) == i32::from(b'i') {
                deque.pop_front();
            } else {
                emit_number_error("'i' expected", on_diag);
            }
            im
        }
    } else if c == i32::from(b'-') {
        // Retail quirk (`values.cpp:1730`): does not pop '-' before checking `peek(0) == 'i'`,
        // so `3-i` falls into `read_real` (yielding 0), consumes 'i', and produces `3 + 0i`.
        let im = read_real(deque, radix, on_diag);
        if peek_dq(deque, 0) == i32::from(b'i') {
            deque.pop_front();
        } else {
            emit_number_error("'i' expected", on_diag);
        }
        im
    } else {
        Rational::from_i32(0)
    };

    let re_f64 = rational_to_f64_or_zero(&re, on_diag);
    let im_f64 = rational_to_f64_or_zero(&im, on_diag);
    ScriptNumber::new(re_f64, im_f64, inexact)
}

fn read_real<F: FnMut(ScriptDiagnostic)>(
    deque: &mut VecDeque<i32>,
    radix: i32,
    on_diag: &mut F,
) -> Rational {
    let mut num = BigInt::zero();
    let mut den = BigInt::one();
    let mut neg = false;
    let c = peek_dq(deque, 0);
    if c == i32::from(b'-') {
        neg = true;
        deque.pop_front();
    } else if c == i32::from(b'+') {
        deque.pop_front();
    }

    let has_frac_or_exp = if radix == 10 {
        parse_digits_dec(deque, &mut num, &mut den, on_diag)
    } else {
        num = read_digits_radix(deque, radix, on_diag);
        false
    };

    if peek_dq(deque, 0) == i32::from(b'/') && !has_frac_or_exp {
        deque.pop_front();
        den = read_digits_radix(deque, radix, on_diag);
    }

    if neg {
        num = num.negate();
    }

    match Rational::new(num, den) {
        Ok(r) => r,
        Err(err) => {
            emit_math_error(err, on_diag);
            Rational::from_i32(0)
        }
    }
}

fn parse_digits_dec<F: FnMut(ScriptDiagnostic)>(
    deque: &mut VecDeque<i32>,
    num: &mut BigInt,
    den: &mut BigInt,
    on_diag: &mut F,
) -> bool {
    let mut c = ascii_upper_i32(peek_dq(deque, 0));
    loop {
        if c == i32::from(b'#') {
            // Retail radix-10 '#' wildcard is skipped without scaling.
        } else if (i32::from(b'0')..=i32::from(b'9')).contains(&c) {
            append_digit(num, c - i32::from(b'0'), 10, on_diag);
        } else if c == i32::from(b'.') {
            break;
        } else if is_exp_marker(c) {
            apply_exponent(deque, num, den, on_diag);
            return true;
        } else {
            return false;
        }
        deque.pop_front();
        c = ascii_upper_i32(peek_dq(deque, 0));
    }

    loop {
        deque.pop_front();
        c = ascii_upper_i32(peek_dq(deque, 0));
        if c == i32::from(b'#') {
            continue;
        }
        if (i32::from(b'0')..=i32::from(b'9')).contains(&c) {
            append_digit(num, c - i32::from(b'0'), 10, on_diag);
            mul_10(den, on_diag);
        } else if is_exp_marker(c) {
            apply_exponent(deque, num, den, on_diag);
            return true;
        } else {
            return true;
        }
    }
}

fn apply_exponent<F: FnMut(ScriptDiagnostic)>(
    deque: &mut VecDeque<i32>,
    num: &mut BigInt,
    den: &mut BigInt,
    on_diag: &mut F,
) {
    let e = read_exponent(deque, on_diag);
    if e > 0 {
        if num.is_zero() {
            return;
        }
        match BigInt::pow10(e as u32).and_then(|scale| num.mul(&scale)) {
            Ok(v) => *num = v,
            Err(err) => emit_math_error(err, on_diag),
        }
    } else if e < 0 {
        match BigInt::pow10(e.unsigned_abs()).and_then(|scale| den.mul(&scale)) {
            Ok(v) => *den = v,
            Err(err) => emit_math_error(err, on_diag),
        }
    }
}

fn read_exponent<F: FnMut(ScriptDiagnostic)>(deque: &mut VecDeque<i32>, on_diag: &mut F) -> i32 {
    deque.pop_front(); // marker D/E/F/L/S
    let mut sign = 1i32;
    let c = peek_dq(deque, 0);
    if c == i32::from(b'+') {
        deque.pop_front();
    } else if c == i32::from(b'-') {
        deque.pop_front();
        sign = -1;
    }
    if !is_ascii_digit_i32(peek_dq(deque, 0)) {
        emit_number_error("Digit expected", on_diag);
    }
    let mut n = 0i32;
    loop {
        let ch = ascii_upper_i32(peek_dq(deque, 0));
        if !(i32::from(b'0')..=i32::from(b'9')).contains(&ch) {
            break;
        }
        n = n.saturating_mul(10).saturating_add(ch - i32::from(b'0'));
        deque.pop_front();
    }
    sign.saturating_mul(n)
}

/// Retail `Deque_ReadDigits` (`'A'..'F' -> 0..5` quirk preserved).
fn read_digits_radix<F: FnMut(ScriptDiagnostic)>(
    deque: &mut VecDeque<i32>,
    radix: i32,
    on_diag: &mut F,
) -> BigInt {
    let mut acc = BigInt::zero();
    loop {
        let c = ascii_upper_i32(peek_dq(deque, 0));
        let d = if (i32::from(b'A')..=i32::from(b'F')).contains(&c) {
            c - i32::from(b'A')
        } else if (i32::from(b'0')..=i32::from(b'9')).contains(&c) {
            c - i32::from(b'0')
        } else {
            break;
        };
        if d >= radix {
            emit_number_error("Illegal digit for given radix", on_diag);
        }
        append_digit(&mut acc, d, radix, on_diag);
        deque.pop_front();
    }
    acc
}

fn append_digit<F: FnMut(ScriptDiagnostic)>(
    acc: &mut BigInt,
    digit: i32,
    radix: i32,
    on_diag: &mut F,
) {
    match acc
        .mul_i32(radix)
        .and_then(|scaled| scaled.add_signed(false, &BigInt::from_i32(digit), false))
    {
        Ok(v) => *acc = v,
        Err(err) => emit_math_error(err, on_diag),
    }
}

fn mul_10<F: FnMut(ScriptDiagnostic)>(acc: &mut BigInt, on_diag: &mut F) {
    match acc.mul_i32(10) {
        Ok(v) => *acc = v,
        Err(err) => emit_math_error(err, on_diag),
    }
}

fn rational_to_f64_or_zero<F: FnMut(ScriptDiagnostic)>(r: &Rational, on_diag: &mut F) -> f64 {
    match r.to_f64() {
        Ok(v) => v,
        Err(err) => {
            emit_math_error(err, on_diag);
            0.0
        }
    }
}

fn emit_number_error<F: FnMut(ScriptDiagnostic)>(message: &'static str, on_diag: &mut F) {
    on_diag(ScriptDiagnostic {
        kind: ScriptDiagnosticKind::NumberSyntax,
        message,
        line_bytes: Vec::new(),
    });
}

fn emit_math_error<F: FnMut(ScriptDiagnostic)>(err: ScriptMathError, on_diag: &mut F) {
    match err {
        ScriptMathError::ZeroDenominator => on_diag(ScriptDiagnostic {
            kind: ScriptDiagnosticKind::ZeroDenominator,
            message: "Zero denominator.",
            line_bytes: Vec::new(),
        }),
        ScriptMathError::LengthOutOfRange => on_diag(ScriptDiagnostic {
            kind: ScriptDiagnosticKind::BigIntRange,
            message: "Requested length out of range",
            line_bytes: Vec::new(),
        }),
        ScriptMathError::DivisionByZero => on_diag(ScriptDiagnostic {
            kind: ScriptDiagnosticKind::ZeroDenominator,
            message: "attempted division by zero",
            line_bytes: Vec::new(),
        }),
    }
}

fn peek_dq(deque: &VecDeque<i32>, idx: usize) -> i32 {
    deque.get(idx).copied().unwrap_or(-1)
}

const fn is_ascii_digit_i32(c: i32) -> bool {
    c >= b'0' as i32 && c <= b'9' as i32
}

const fn is_ascii_alnum_i32(c: i32) -> bool {
    is_ascii_digit_i32(c)
        || (c >= b'A' as i32 && c <= b'Z' as i32)
        || (c >= b'a' as i32 && c <= b'z' as i32)
}

const fn ascii_upper_i32(c: i32) -> i32 {
    if c >= b'a' as i32 && c <= b'z' as i32 {
        c - 32
    } else {
        c
    }
}

const fn is_exp_marker(c: i32) -> bool {
    matches!(
        c,
        0x44 /* D */ | 0x45 /* E */ | 0x46 /* F */ | 0x4C /* L */ | 0x53 /* S */
    )
}

fn normalize_nested(d: Datum) -> Datum {
    if matches!(d, Datum::Eof) {
        Datum::Nil
    } else {
        d
    }
}

/// Converts any CP1251 byte `0..=255` bijectively to its Unicode BMP `char`.
#[must_use]
pub(crate) fn cp1251_byte_to_char(b: u8) -> char {
    char::from_u32(u32::from(byte_to_utf16(b)))
        .expect("CP1251 BMP mapping never produces UTF-16 surrogates")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::encrypt_sdte_slice;
    use openkor_formats::cp1251::encode_cp1251;
    use openkor_vfs::MemoryVfs;

    #[test]
    fn parses_lists_dotted_pairs_vectors_quotes_comments_and_chars() {
        let src = b"; heading comment\n\
            (1 (2 . 3) #(4 (5 6)) 'a `b ,c ,@d #t #f #\\A #\\space #\\newline \"hi\\n\\r\\t\\\\\\\"!\")";
        let (datums, diags) = read_all_from_bytes(src);
        assert!(diags.is_empty(), "unexpected diagnostics: {diags:?}");
        assert_eq!(datums.len(), 1);
        let expected = Datum::list([
            Datum::Number(ScriptNumber::from_i32(1, false)),
            Datum::pair(
                Datum::Number(ScriptNumber::from_i32(2, false)),
                Datum::Number(ScriptNumber::from_i32(3, false)),
            ),
            Datum::Vector(vec![
                Datum::Number(ScriptNumber::from_i32(4, false)),
                Datum::list([
                    Datum::Number(ScriptNumber::from_i32(5, false)),
                    Datum::Number(ScriptNumber::from_i32(6, false)),
                ]),
            ]),
            Datum::list([Datum::Symbol("quote".into()), Datum::Symbol("a".into())]),
            Datum::list([
                Datum::Symbol("quasiquote".into()),
                Datum::Symbol("b".into()),
            ]),
            Datum::list([Datum::Symbol("unquote".into()), Datum::Symbol("c".into())]),
            Datum::list([
                Datum::Symbol("unquote-splicing".into()),
                Datum::Symbol("d".into()),
            ]),
            Datum::Bool(true),
            Datum::Bool(false),
            Datum::Char('A'),
            Datum::Char(' '),
            Datum::Char('\n'),
            Datum::String("hi\n\r\t\\\"!".into()),
        ]);
        assert_eq!(datums[0], expected);
    }

    #[test]
    fn preserves_retail_quirks_for_symbols_numbers_block_comments_and_partial_chars() {
        // +i, -i, +.5, -.5 parse as symbols at top-level reader because peek(1) is not a digit.
        let (datums, diags) = read_all_from_bytes(b"+i -i +.5 -.5");
        assert!(diags.is_empty());
        assert_eq!(
            datums,
            vec![
                Datum::Symbol("+i".into()),
                Datum::Symbol("-i".into()),
                Datum::Symbol("+.5".into()),
                Datum::Symbol("-.5".into()),
            ]
        );

        // Retail complex/radix/wildcard/A..F quirks.
        let (n1, _, d1) = parse_number_bytes(b"3-i");
        assert!(d1.is_empty());
        assert_eq!(n1, ScriptNumber::new(3.0, 0.0, false));

        let (n2, _, d2) = parse_number_bytes(b"3+i");
        assert!(d2.is_empty());
        assert_eq!(n2, ScriptNumber::new(3.0, 1.0, false));

        let (n3, _, d3) = parse_number_bytes(b"3@4");
        assert!(d3.is_empty());
        assert_eq!(n3, ScriptNumber::new(3.0, 4.0, false));

        let (n4, _, d4) = parse_number_bytes(b"#i#b1011");
        assert!(d4.is_empty());
        assert_eq!(n4, ScriptNumber::new(11.0, 0.0, true));

        let (n5, _, d5) = parse_number_bytes(b"#x1a"); // 'a' -> 0 in retail Deque_ReadDigits
        assert!(d5.is_empty());
        assert_eq!(n5, ScriptNumber::new(16.0, 0.0, false));

        let (n6, _, d6) = parse_number_bytes(b"12#3"); // '#' skipped without scaling
        assert!(d6.is_empty());
        assert_eq!(n6, ScriptNumber::new(123.0, 0.0, false));

        let (n7, _, d7) = parse_number_bytes(b"1.5/2"); // fraction suppresses /den, stays exact
        assert!(d7.is_empty());
        assert_eq!(n7, ScriptNumber::new(1.5, 0.0, false));

        // Partial #\n and #\s return Nil and leave 'n'/'s' unconsumed.
        let (datums, diags) = read_all_from_bytes(b"#\\nx #\\sy");
        assert!(diags.is_empty());
        assert_eq!(
            datums,
            vec![
                Datum::Nil,
                Datum::Symbol("nx".into()),
                Datum::Nil,
                Datum::Symbol("sy".into()),
            ]
        );

        // Retail #|...|# stops on '|', reading symbol "|" and leaving '#'.
        let mut reader = ScriptReader::new(SliceSource::new(b"#| comment |#"));
        let (first, d_first) = reader.read_datum();
        assert!(d_first.is_empty());
        assert_eq!(first, Datum::Symbol("|".into()));
    }

    #[test]
    fn reads_cp1251_and_sdte_through_memory_vfs_case_insensitively() {
        let vfs = MemoryVfs::new();
        vfs.create_dir_all("ENV").unwrap();
        let plain = encode_cp1251("(merchandise \"Кирпичи\" \"Щебень\" 1200)\n");
        let cipher = encrypt_sdte_slice(&plain);
        vfs.write("ENV/Merchandise.SCH", &cipher).unwrap();

        let (datums, diags) = read_all_from_vfs(&vfs, "env\\merchandise.sch").unwrap();
        assert!(diags.is_empty());
        assert_eq!(
            datums,
            vec![Datum::list([
                Datum::Symbol("merchandise".into()),
                Datum::String("Кирпичи".into()),
                Datum::String("Щебень".into()),
                Datum::Number(ScriptNumber::from_i32(1200, false)),
            ])]
        );
    }

    #[test]
    fn malformed_eof_deep_and_huge_exponent_inputs_terminate_safely() {
        // Inputs that hang retail C++ Reader_Read / Reader_String / Reader_Vector:
        for bad in [
            &b"]"[..],
            &b"#z"[..],
            &b"\"unterminated"[..],
            &b"\"trailing\\"[..],
            &b"#(1 2"[..],
            &b"#| unclosed"[..],
            &b"(1 2"[..],
            &b"(1 . 2 3)"[..],
            &b"#\\"[..],
        ] {
            let (_, diags) = read_all_from_bytes(bad);
            assert!(!diags.is_empty(), "expected diagnostic for {bad:?}");
        }

        // Huge-exponent DoS terminates quickly with BigIntRange.
        let (_, _, diags) = parse_number_bytes(b"1e1000000");
        assert!(
            diags
                .iter()
                .any(|d| d.kind == ScriptDiagnosticKind::BigIntRange)
        );
        // Zero denominator terminates cleanly with ZeroDenominator.
        let (_, _, diags_z) = parse_number_bytes(b"5/0");
        assert!(
            diags_z
                .iter()
                .any(|d| d.kind == ScriptDiagnosticKind::ZeroDenominator)
        );

        // Long flat list (5000 elements) parses iteratively without stack overflow.
        let mut long_list = Vec::with_capacity(12000);
        long_list.push(b'(');
        for _ in 0..5000 {
            long_list.extend_from_slice(b"1 ");
        }
        long_list.push(b')');
        let (datums, diags) = read_all_from_bytes(&long_list);
        assert!(diags.is_empty());
        assert_eq!(datums.len(), 1);

        // Overly nested parentheses and vectors hit MAX_NESTING_DEPTH safely without looping.
        let mut deep = vec![b'('; MAX_NESTING_DEPTH + 10];
        deep.extend(std::iter::repeat_n(b')', MAX_NESTING_DEPTH + 10));
        let (_, diags_deep) = read_all_from_bytes(&deep);
        assert!(!diags_deep.is_empty());

        let mut list_then_vec = vec![b'('; MAX_NESTING_DEPTH];
        list_then_vec.extend_from_slice(b"#()");
        list_then_vec.extend(std::iter::repeat_n(b')', MAX_NESTING_DEPTH));
        let (_, diags_lv) = read_all_from_bytes(&list_then_vec);
        assert!(!diags_lv.is_empty());

        let mut deep_vecs = Vec::with_capacity((MAX_NESTING_DEPTH + 2) * 3);
        for _ in 0..(MAX_NESTING_DEPTH + 2) {
            deep_vecs.extend_from_slice(b"#(");
        }
        deep_vecs.extend(std::iter::repeat_n(b')', MAX_NESTING_DEPTH + 2));
        let (_, diags_vv) = read_all_from_bytes(&deep_vecs);
        assert!(!diags_vv.is_empty());
    }

    #[test]
    fn sdte_source_and_read_datum_from_bytes_cover_all_header_edges() {
        assert_eq!(read_datum_from_bytes(b"").0, Datum::Eof);
        assert_eq!(read_datum_from_bytes(b"SDT").0, Datum::Symbol("SDT".into()));
        assert_eq!(read_datum_from_bytes(b"SDTE").0, Datum::Eof);
        assert_eq!(
            read_datum_from_bytes(b"(plain 7)").0,
            Datum::list([
                Datum::Symbol("plain".into()),
                Datum::Number(ScriptNumber::from_i32(7, false)),
            ])
        );
        let enc = encrypt_sdte_slice(b"(secret 99)");
        let (datum, diags) = read_datum_from_bytes(&enc);
        assert!(diags.is_empty());
        assert_eq!(
            datum,
            Datum::list([
                Datum::Symbol("secret".into()),
                Datum::Number(ScriptNumber::from_i32(99, false)),
            ])
        );
    }
}
