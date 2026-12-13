//! Retail Scheme complex number representation, arithmetic, comparisons, and formatting.
//!
//! Matches `ScriptNumber` in `src/script/values.cpp`:
//! - Bit 0 of retail `ScriptNumber::flags` marks an **inexact** number (`#i` in `Number_Write`,
//!   `exact?` tests `!(flags & 1)`, `inexact?` tests `flags & 1`).
//! - Comparisons operate on the real part only and preserve retail x87 `NaN` flag outcomes.
//! - `format_script` reproduces C99 `%g`, `#i`, `#`-before-first-`e`/`E` on both passes, and `@im`.

/// Comparison operator selector for [`ScriptNumber::cmp_op`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum NumberCmpOp {
    Eq = 0,
    Ne = 1,
    Lt = 2,
    Gt = 3,
    Le = 4,
    Ge = 5,
}

impl NumberCmpOp {
    /// Converts a C-ABI integer opcode (`0..=5`) to a [`NumberCmpOp`].
    #[must_use]
    pub const fn from_i32(op: i32) -> Option<Self> {
        match op {
            0 => Some(Self::Eq),
            1 => Some(Self::Ne),
            2 => Some(Self::Lt),
            3 => Some(Self::Gt),
            4 => Some(Self::Le),
            5 => Some(Self::Ge),
            _ => None,
        }
    }
}

/// Retail HT2 Scheme numeric value `(re + im*i)` with exactness flag.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScriptNumber {
    pub re: f64,
    pub im: f64,
    /// `true` iff bit 0 of retail `ScriptNumber::flags` is set (emits `#i` in `Number_Write`).
    pub inexact: bool,
}

impl ScriptNumber {
    /// Constructs a complex number from real/imaginary parts and exactness flag.
    #[must_use]
    pub const fn new(re: f64, im: f64, inexact: bool) -> Self {
        Self { re, im, inexact }
    }

    /// Constructs a real number from a signed 32-bit integer.
    #[must_use]
    pub const fn from_i32(v: i32, inexact: bool) -> Self {
        Self {
            re: v as f64,
            im: 0.0,
            inexact,
        }
    }

    /// Constructs a real number from an unsigned 32-bit integer.
    #[must_use]
    pub const fn from_u32(v: u32, inexact: bool) -> Self {
        Self {
            re: v as f64,
            im: 0.0,
            inexact,
        }
    }

    /// Returns `true` when the imaginary part is zero or `NaN` (`x87_eq(im, 0.0)` parity).
    #[must_use]
    pub fn is_real(&self) -> bool {
        self.im == 0.0 || self.im.is_nan()
    }

    /// Returns `true` when the number is exact (`!(flags & 1)`).
    #[must_use]
    pub const fn is_exact(&self) -> bool {
        !self.inexact
    }

    /// Returns `true` when the number is inexact (`(flags & 1) != 0`).
    #[must_use]
    pub const fn is_inexact(&self) -> bool {
        self.inexact
    }

    /// Retail equality on real parts (`x87_eq`: `true` when either operand is `NaN`).
    #[must_use]
    pub fn eq_retail(self, other: Self) -> bool {
        self.re == other.re || self.re.is_nan() || other.re.is_nan()
    }

    /// Retail inequality on real parts (`!eq_retail`: `false` when either operand is `NaN`).
    #[must_use]
    pub fn ne_retail(self, other: Self) -> bool {
        !self.eq_retail(other)
    }

    /// Retail `<` on real parts (`!(a >= b)`: `true` when either operand is `NaN`).
    #[must_use]
    pub fn lt_retail(self, other: Self) -> bool {
        self.re < other.re || self.re.is_nan() || other.re.is_nan()
    }

    /// Retail `>` on real parts (`a > b`: `false` when either operand is `NaN`).
    #[must_use]
    pub fn gt_retail(self, other: Self) -> bool {
        self.re > other.re
    }

    /// Retail `<=` on real parts (`!(a > b)`: `true` when either operand is `NaN`).
    #[must_use]
    pub fn le_retail(self, other: Self) -> bool {
        self.re <= other.re || self.re.is_nan() || other.re.is_nan()
    }

    /// Retail `>=` on real parts (`a >= b`: `false` when either operand is `NaN`).
    #[must_use]
    pub fn ge_retail(self, other: Self) -> bool {
        self.re >= other.re
    }

    /// Dispatches a retail comparison operator on real parts.
    #[must_use]
    pub fn cmp_op(self, other: Self, op: NumberCmpOp) -> bool {
        match op {
            NumberCmpOp::Eq => self.eq_retail(other),
            NumberCmpOp::Ne => self.ne_retail(other),
            NumberCmpOp::Lt => self.lt_retail(other),
            NumberCmpOp::Gt => self.gt_retail(other),
            NumberCmpOp::Le => self.le_retail(other),
            NumberCmpOp::Ge => self.ge_retail(other),
        }
    }

    /// Truncates the real part to `i32` (`0` on `NaN`, saturating on out-of-range).
    #[must_use]
    pub fn to_i32_trunc(self) -> i32 {
        self.re as i32
    }

    /// Formats the number in retail HT2 script text (`Number_Write` parity).
    ///
    /// - Prefixes `#i` when `self.inexact` is `true`.
    /// - Formats `re` with C99 `%g` (precision 6) and inserts `'#'` before the first `'e'`/`'E'`.
    /// - When `im != 0.0 && !im.is_nan()` (nonzero and non-`NaN`, including `±inf`), appends `'@'` +
    ///   `%g(im)` and runs the retail scan-from-start `'#'` exponent marker again.
    #[must_use]
    pub fn format_script(self) -> String {
        let mut out = String::new();
        if self.inexact {
            out.push_str("#i");
        }
        push_c_g6(&mut out, self.re);
        mark_first_exponent(&mut out);
        if self.im != 0.0 && !self.im.is_nan() {
            out.push('@');
            push_c_g6(&mut out, self.im);
            mark_first_exponent(&mut out);
        }
        out
    }
}

impl core::ops::Add for ScriptNumber {
    type Output = Self;

    /// Complex addition matching `SchNumber_Add` (preserves `self.inexact`).
    fn add(self, other: Self) -> Self {
        Self {
            re: other.re + self.re,
            im: other.im + self.im,
            inexact: self.inexact,
        }
    }
}

impl core::ops::Sub for ScriptNumber {
    type Output = Self;

    /// Complex subtraction matching `SchNumber_Sub` (preserves `self.inexact`).
    fn sub(self, other: Self) -> Self {
        Self {
            re: self.re - other.re,
            im: self.im - other.im,
            inexact: self.inexact,
        }
    }
}

impl core::ops::Mul for ScriptNumber {
    type Output = Self;

    /// Complex multiplication matching `SchNumber_Mul` (preserves `self.inexact`).
    fn mul(self, other: Self) -> Self {
        let im = other.im * self.re + self.im * other.re;
        let re = other.re * self.re - other.im * self.im;
        Self {
            re,
            im,
            inexact: self.inexact,
        }
    }
}

impl core::ops::Div for ScriptNumber {
    type Output = Self;

    /// Complex division matching `SchNumber_Div` (preserves `self.inexact`).
    fn div(self, other: Self) -> Self {
        let den = other.re * other.re + other.im * other.im;
        let im = (other.re * self.im - self.re * other.im) / den;
        let re = (self.re * other.re + other.im * self.im) / den;
        Self {
            re,
            im,
            inexact: self.inexact,
        }
    }
}

/// Inserts `'#'` before the first `'e'` or `'E'` in `out`, matching `Chars_MarkExponent`.
fn mark_first_exponent(out: &mut String) {
    if let Some(pos) = out.bytes().position(|b| b == b'e' || b == b'E') {
        out.insert(pos, '#');
    }
}

/// Formats `x` with C99 `%g` (default precision 6) derived from Rust's exact `format!("{:.5e}")`.
///
/// Non-finite values use canonical lowercase strings (`"nan"`, `"inf"`, `"-inf"`).
fn push_c_g6(out: &mut String, x: f64) {
    if x.is_nan() {
        out.push_str("nan");
        return;
    }
    if x.is_infinite() {
        if x.is_sign_negative() {
            out.push_str("-inf");
        } else {
            out.push_str("inf");
        }
        return;
    }
    let neg = x.is_sign_negative();
    if x == 0.0 {
        if neg {
            out.push_str("-0");
        } else {
            out.push('0');
        }
        return;
    }

    let sci = format!("{:.5e}", x.abs());
    let (mant, exp_str) = sci
        .split_once('e')
        .expect("scientific formatting always contains 'e'");
    let exp: i32 = exp_str
        .parse()
        .expect("scientific exponent is always a valid i32");

    // Extract the 6 significant ASCII digits from "d.ddddd".
    let mant_bytes = mant.as_bytes();
    let digits = [
        mant_bytes[0],
        mant_bytes[2],
        mant_bytes[3],
        mant_bytes[4],
        mant_bytes[5],
        mant_bytes[6],
    ];

    if neg {
        out.push('-');
    }

    if !(-4..6).contains(&exp) {
        // Scientific notation: d[.ddd...]e±dd
        out.push(digits[0] as char);
        let mut end = digits.len();
        while end > 1 && digits[end - 1] == b'0' {
            end -= 1;
        }
        if end > 1 {
            out.push('.');
            for &d in &digits[1..end] {
                out.push(d as char);
            }
        }
        out.push('e');
        if exp >= 0 {
            out.push('+');
        } else {
            out.push('-');
        }
        let abs_exp = exp.unsigned_abs();
        if abs_exp < 10 {
            out.push('0');
        }
        out.push_str(&abs_exp.to_string());
    } else if exp < 0 {
        // Fixed notation < 1: 0.[000...]digits (trailing zeros stripped).
        out.push_str("0.");
        let leading_zeros = (-exp - 1) as usize;
        for _ in 0..leading_zeros {
            out.push('0');
        }
        let mut end = digits.len();
        while end > 1 && digits[end - 1] == b'0' {
            end -= 1;
        }
        for &d in &digits[..end] {
            out.push(d as char);
        }
    } else {
        // Fixed notation >= 1: 0 <= exp <= 5.
        let int_len = (exp as usize) + 1;
        for &d in &digits[..int_len] {
            out.push(d as char);
        }
        let mut frac_end = digits.len();
        while frac_end > int_len && digits[frac_end - 1] == b'0' {
            frac_end -= 1;
        }
        if frac_end > int_len {
            out.push('.');
            for &d in &digits[int_len..frac_end] {
                out.push(d as char);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructors_exactness_and_is_real() {
        let exact = ScriptNumber::from_i32(-42, false);
        assert_eq!(exact.re, -42.0);
        assert_eq!(exact.im, 0.0);
        assert!(exact.is_exact());
        assert!(!exact.is_inexact());
        assert!(exact.is_real());
        assert_eq!(exact.to_i32_trunc(), -42);

        let inexact = ScriptNumber::from_u32(3_000_000_000, true);
        assert_eq!(inexact.re, 3_000_000_000.0);
        assert!(!inexact.is_exact());
        assert!(inexact.is_inexact());
        assert!(inexact.is_real());

        assert!(!ScriptNumber::new(1.0, 2.0, false).is_real());
        assert!(ScriptNumber::new(1.0, -0.0, false).is_real());
        assert!(ScriptNumber::new(1.0, f64::NAN, false).is_real());
        assert_eq!(ScriptNumber::new(f64::NAN, 0.0, false).to_i32_trunc(), 0);
    }

    #[test]
    fn complex_arithmetic_matches_retail() {
        let a = ScriptNumber::new(3.0, 4.0, false);
        let b = ScriptNumber::new(1.0, -2.0, true);
        assert_eq!(a + b, ScriptNumber::new(4.0, 2.0, false));
        assert_eq!(a - b, ScriptNumber::new(2.0, 6.0, false));
        assert_eq!(a * b, ScriptNumber::new(11.0, -2.0, false));
        let q = a / b;
        assert!((q.re - (-1.0)).abs() < 1e-12);
        assert!((q.im - 2.0).abs() < 1e-12);
        assert!(!q.inexact);
    }

    #[test]
    fn retail_nan_comparisons() {
        let one = ScriptNumber::from_i32(1, false);
        let two = ScriptNumber::from_i32(2, false);
        let nan = ScriptNumber::new(f64::NAN, 0.0, false);

        assert!(one.cmp_op(one, NumberCmpOp::Eq));
        assert!(!one.cmp_op(one, NumberCmpOp::Ne));
        assert!(one.cmp_op(two, NumberCmpOp::Lt));
        assert!(one.cmp_op(two, NumberCmpOp::Le));
        assert!(two.cmp_op(one, NumberCmpOp::Gt));
        assert!(two.cmp_op(one, NumberCmpOp::Ge));

        // Retail x87 NaN semantics: Eq/Le/Lt true, Ne/Gt/Ge false.
        for (a, b) in [(nan, one), (one, nan), (nan, nan)] {
            assert!(a.cmp_op(b, NumberCmpOp::Eq));
            assert!(!a.cmp_op(b, NumberCmpOp::Ne));
            assert!(a.cmp_op(b, NumberCmpOp::Lt));
            assert!(a.cmp_op(b, NumberCmpOp::Le));
            assert!(!a.cmp_op(b, NumberCmpOp::Gt));
            assert!(!a.cmp_op(b, NumberCmpOp::Ge));
        }
    }

    #[test]
    fn format_script_matches_retail_number_write_including_exponent_marking() {
        assert_eq!(ScriptNumber::from_i32(0, false).format_script(), "0");
        assert_eq!(ScriptNumber::new(-0.0, 0.0, false).format_script(), "-0");
        assert_eq!(ScriptNumber::from_i32(42, true).format_script(), "#i42");
        assert_eq!(
            ScriptNumber::new(3.25159, 0.0, false).format_script(),
            "3.25159"
        );
        assert_eq!(
            ScriptNumber::new(0.0001, 0.0, false).format_script(),
            "0.0001"
        );
        assert_eq!(
            ScriptNumber::new(0.00009, 0.0, false).format_script(),
            "9#e-05"
        );
        assert_eq!(
            ScriptNumber::new(999_999.9, 0.0, false).format_script(),
            "1#e+06"
        );
        assert_eq!(
            ScriptNumber::new(0.00009999999, 0.0, false).format_script(),
            "0.0001"
        );
        assert_eq!(
            ScriptNumber::new(1e100, 0.0, false).format_script(),
            "1#e+100"
        );
        assert_eq!(ScriptNumber::new(3.0, 4.0, false).format_script(), "3@4");
        assert_eq!(
            ScriptNumber::new(3.0, -4.5, true).format_script(),
            "#i3@-4.5"
        );
        // Retail double-pass Chars_MarkExponent scans from start on both passes:
        assert_eq!(
            ScriptNumber::new(1e6, 2.0, false).format_script(),
            "1##e+06@2"
        );
        assert_eq!(
            ScriptNumber::new(1e6, 1e6, false).format_script(),
            "1##e+06@1e+06"
        );
        // Non-finite real and imaginary values:
        assert_eq!(
            ScriptNumber::new(f64::NAN, 0.0, false).format_script(),
            "nan"
        );
        assert_eq!(
            ScriptNumber::new(f64::INFINITY, 0.0, false).format_script(),
            "inf"
        );
        assert_eq!(
            ScriptNumber::new(f64::NEG_INFINITY, 0.0, false).format_script(),
            "-inf"
        );
        assert_eq!(
            ScriptNumber::new(1.0, f64::INFINITY, false).format_script(),
            "1@inf"
        );
        assert_eq!(
            ScriptNumber::new(1.0, f64::NEG_INFINITY, false).format_script(),
            "1@-inf"
        );
        assert_eq!(ScriptNumber::new(1.0, f64::NAN, false).format_script(), "1");
    }
}
