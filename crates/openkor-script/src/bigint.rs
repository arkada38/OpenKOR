//! Arbitrary-precision signed base-65536 integers (`BigInt`) and reduced rationals (`Rational`).
//!
//! Matches `src/script/runtime.cpp` (`BigInt_*`, `Int_*`, `Rational_Reduce`) and
//! `src/script/values.cpp` (`Rational_ToDouble`), enforcing the retail `MAX_LIMBS = 32763`
//! limb cap as a typed [`ScriptMathError`].

use std::cmp::Ordering;
use std::fmt;

/// Maximum number of 16-bit limbs permitted in a [`BigInt`] (retail length cap).
pub const MAX_LIMBS: usize = 32_763;

/// Retail overflow threshold (`0x7fdfffffffffffff`) used by `Int_ToDouble`.
const TO_F64_OVERFLOW_THRESHOLD: f64 = f64::from_bits(0x7fdfffffffffffff);

/// Typed error returned by [`BigInt`] and [`Rational`] operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScriptMathError {
    /// Requested limb count exceeds [`MAX_LIMBS`].
    LengthOutOfRange,
    /// Attempted integer division by zero.
    DivisionByZero,
    /// Attempted rational construction or reduction with a zero denominator.
    ZeroDenominator,
}

impl fmt::Display for ScriptMathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthOutOfRange => f.write_str("Requested length out of range"),
            Self::DivisionByZero => f.write_str("attempted division by zero"),
            Self::ZeroDenominator => f.write_str("Zero denominator."),
        }
    }
}

impl std::error::Error for ScriptMathError {}

/// Arbitrary-precision signed base-65536 integer (least-significant limb first).
///
/// Invariant: no trailing zero limbs, and zero is always non-negative (`negative == false`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BigInt {
    limbs: Vec<u16>,
    negative: bool,
}

impl BigInt {
    /// Constructs `0`.
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            limbs: Vec::new(),
            negative: false,
        }
    }

    /// Constructs `1`.
    #[must_use]
    pub fn one() -> Self {
        Self {
            limbs: vec![1],
            negative: false,
        }
    }

    /// Constructs a [`BigInt`] from a signed 32-bit integer (handles `i32::MIN`).
    #[must_use]
    pub fn from_i32(v: i32) -> Self {
        let mut r = Self::from_u32(v.unsigned_abs());
        if v < 0 && !r.is_zero() {
            r.negative = true;
        }
        r
    }

    /// Constructs a non-negative [`BigInt`] from an unsigned 32-bit integer.
    #[must_use]
    pub fn from_u32(mut v: u32) -> Self {
        let mut limbs = Vec::with_capacity(2);
        while v != 0 {
            limbs.push((v & 0xffff) as u16);
            v >>= 16;
        }
        Self {
            limbs,
            negative: false,
        }
    }

    /// Constructs a normalized [`BigInt`] from raw base-65536 limbs (LSW first) and sign.
    pub fn from_limbs(mut limbs: Vec<u16>, negative: bool) -> Result<Self, ScriptMathError> {
        while limbs.last() == Some(&0) {
            limbs.pop();
        }
        if limbs.len() > MAX_LIMBS {
            return Err(ScriptMathError::LengthOutOfRange);
        }
        let negative = if limbs.is_empty() { false } else { negative };
        Ok(Self { limbs, negative })
    }

    /// Returns `true` if this integer equals zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    /// Returns `true` if this integer is strictly negative.
    #[must_use]
    pub const fn is_negative(&self) -> bool {
        self.negative
    }

    /// Returns the base-65536 limbs (least-significant limb first).
    #[must_use]
    pub fn limbs(&self) -> &[u16] {
        &self.limbs
    }

    /// Returns the absolute value `|self|`.
    #[must_use]
    pub fn abs(&self) -> Self {
        Self {
            limbs: self.limbs.clone(),
            negative: false,
        }
    }

    /// Returns `-self` (zero stays non-negative).
    #[must_use]
    pub fn negate(&self) -> Self {
        Self {
            limbs: self.limbs.clone(),
            negative: !self.limbs.is_empty() && !self.negative,
        }
    }

    /// Compares magnitudes `|self|` vs `|other|`, matching `Int_CompareMagnitude`.
    #[must_use]
    pub fn cmp_magnitude(&self, other: &Self) -> Ordering {
        match self.limbs.len().cmp(&other.limbs.len()) {
            Ordering::Equal => {}
            ord => return ord,
        }
        for (&a, &b) in self.limbs.iter().rev().zip(other.limbs.iter().rev()) {
            match a.cmp(&b) {
                Ordering::Equal => {}
                ord => return ord,
            }
        }
        Ordering::Equal
    }

    fn normalize(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
        if self.limbs.is_empty() {
            self.negative = false;
        }
    }

    /// Computes `(±self) + (±other)`, matching `Int_AddSigned`.
    pub fn add_signed(
        &self,
        negate_self: bool,
        other: &Self,
        negate_other: bool,
    ) -> Result<Self, ScriptMathError> {
        let neg_a = !self.is_zero() && (self.negative ^ negate_self);
        let neg_b = !other.is_zero() && (other.negative ^ negate_other);

        if other.is_zero() {
            return Ok(Self {
                limbs: self.limbs.clone(),
                negative: neg_a,
            });
        }
        if self.is_zero() {
            return Ok(Self {
                limbs: other.limbs.clone(),
                negative: neg_b,
            });
        }

        if neg_a == neg_b {
            let (lo, sh) = if self.limbs.len() >= other.limbs.len() {
                (&self.limbs, &other.limbs)
            } else {
                (&other.limbs, &self.limbs)
            };
            let max_len = lo.len() + 1;
            if max_len > MAX_LIMBS {
                return Err(ScriptMathError::LengthOutOfRange);
            }
            let mut out = Vec::with_capacity(max_len);
            let mut carry = 0u32;
            for i in 0..sh.len() {
                let sum = u32::from(lo[i]) + u32::from(sh[i]) + carry;
                out.push((sum & 0xffff) as u16);
                carry = sum >> 16;
            }
            for &limb in &lo[sh.len()..] {
                let sum = u32::from(limb) + carry;
                out.push((sum & 0xffff) as u16);
                carry = sum >> 16;
            }
            if carry != 0 {
                out.push(carry as u16);
            }
            let mut r = Self {
                limbs: out,
                negative: neg_a,
            };
            r.normalize();
            return Ok(r);
        }

        match self.cmp_magnitude(other) {
            Ordering::Equal => Ok(Self::zero()),
            Ordering::Greater => Ok(sub_magnitude(&self.limbs, &other.limbs, neg_a)),
            Ordering::Less => Ok(sub_magnitude(&other.limbs, &self.limbs, neg_b)),
        }
    }

    /// Computes `self * other`, matching `Int_Mul`.
    pub fn mul(&self, other: &Self) -> Result<Self, ScriptMathError> {
        if self.is_zero() || other.is_zero() {
            return Ok(Self::zero());
        }
        let negative = self.negative ^ other.negative;
        if self.limbs.len() == 1 && self.limbs[0] == 1 {
            return Ok(Self {
                limbs: other.limbs.clone(),
                negative,
            });
        }
        if other.limbs.len() == 1 && other.limbs[0] == 1 {
            return Ok(Self {
                limbs: self.limbs.clone(),
                negative,
            });
        }
        let n = self.limbs.len().saturating_add(other.limbs.len());
        if n > MAX_LIMBS {
            return Err(ScriptMathError::LengthOutOfRange);
        }
        let mut out = vec![0u16; n];
        for (i, &a) in self.limbs.iter().enumerate() {
            if a == 0 {
                continue;
            }
            let av = u32::from(a);
            let mut carry = 0u32;
            for (j, &b) in other.limbs.iter().enumerate() {
                let prod = av * u32::from(b) + u32::from(out[i + j]) + carry;
                out[i + j] = (prod & 0xffff) as u16;
                carry = prod >> 16;
            }
            let mut k = i + other.limbs.len();
            while carry != 0 && k < n {
                let sum = u32::from(out[k]) + carry;
                out[k] = (sum & 0xffff) as u16;
                carry = sum >> 16;
                k += 1;
            }
        }
        let mut r = Self {
            limbs: out,
            negative,
        };
        r.normalize();
        Ok(r)
    }

    /// Computes `self * k`, matching `Int_MulInt`.
    pub fn mul_i32(&self, k: i32) -> Result<Self, ScriptMathError> {
        if self.is_zero() || k == 0 {
            return Ok(Self::zero());
        }
        if k == 1 {
            return Ok(self.clone());
        }
        self.mul(&Self::from_i32(k))
    }

    /// Computes `10^exp` via binary exponentiation with early [`MAX_LIMBS`] overflow detection.
    pub fn pow10(mut exp: u32) -> Result<Self, ScriptMathError> {
        // 10^157804 > 2^(32763 * 16), so reject huge exponents before squaring.
        if exp > 157_803 {
            return Err(ScriptMathError::LengthOutOfRange);
        }
        let mut result = Self::one();
        let mut base = Self::from_u32(10);
        while exp > 0 {
            if (exp & 1) != 0 {
                result = result.mul(&base)?;
            }
            exp >>= 1;
            if exp > 0 {
                base = base.mul(&base)?;
            }
        }
        Ok(result)
    }

    /// Shifts `self` left when `sh > 0` or right when `sh < 0`, matching `Int_Shift`.
    pub fn shift(&self, sh: i32) -> Result<Self, ScriptMathError> {
        if self.is_zero() || sh == 0 {
            return Ok(self.clone());
        }
        let u = sh.unsigned_abs() as usize;
        let words = u >> 4;
        let bits = u & 15;
        if sh > 0 {
            let len = self.limbs.len().saturating_add(words).saturating_add(1);
            if len > MAX_LIMBS {
                return Err(ScriptMathError::LengthOutOfRange);
            }
            let mut out = vec![0u16; len];
            let mut acc = 0u32;
            let mut dst = len - 1;
            for &limb in self.limbs.iter().rev() {
                acc = (acc << 16) | (u32::from(limb) << bits);
                out[dst] = (acc >> 16) as u16;
                dst -= 1;
            }
            out[dst] = (acc & 0xffff) as u16;
            let mut r = Self {
                limbs: out,
                negative: self.negative,
            };
            r.normalize();
            Ok(r)
        } else {
            if words >= self.limbs.len() {
                return Ok(Self::zero());
            }
            let len = self.limbs.len() - words;
            let mut out = vec![0u16; len];
            let mut acc = u32::from(self.limbs[words]) >> bits;
            for (dst_idx, &limb) in self.limbs[(words + 1)..].iter().enumerate() {
                acc |= u32::from(limb) << (16 - bits);
                out[dst_idx] = (acc & 0xffff) as u16;
                acc >>= 16;
            }
            out[len - 1] = (acc & 0xffff) as u16;
            let mut r = Self {
                limbs: out,
                negative: self.negative,
            };
            r.normalize();
            Ok(r)
        }
    }

    /// Divides base-65536 limbs by a single nonzero `u16` divisor, matching `Int_DivSmall`.
    pub fn div_small(digits: &[u16], divisor: u16) -> Result<(Vec<u16>, u16), ScriptMathError> {
        if divisor == 0 {
            return Err(ScriptMathError::DivisionByZero);
        }
        if digits.is_empty() {
            return Ok((Vec::new(), 0));
        }
        if divisor == 1 {
            return Ok((digits.to_vec(), 0));
        }
        let dv = u32::from(divisor);
        let mut q = vec![0u16; digits.len()];
        let mut rem = 0u32;
        for i in (0..digits.len()).rev() {
            rem = (rem << 16) | u32::from(digits[i]);
            let v = rem / dv;
            q[i] = v as u16;
            rem -= dv * v;
        }
        Ok((q, rem as u16))
    }

    /// Computes truncated `(quotient, remainder)` (`remainder` keeps `self`'s sign), matching `BigInt_DivMod`.
    pub fn div_mod(&self, other: &Self) -> Result<(Self, Self), ScriptMathError> {
        if other.is_zero() {
            return Err(ScriptMathError::DivisionByZero);
        }
        let q_neg = self.negative ^ other.negative;
        match self.cmp_magnitude(other) {
            Ordering::Less => Ok((Self::zero(), self.clone())),
            Ordering::Equal => Ok((
                Self {
                    limbs: vec![1],
                    negative: q_neg,
                },
                Self::zero(),
            )),
            Ordering::Greater => {
                if other.limbs.len() == 1 {
                    let (q_limbs, rem) = Self::div_small(&self.limbs, other.limbs[0])?;
                    let mut q = Self {
                        limbs: q_limbs,
                        negative: q_neg,
                    };
                    q.normalize();
                    let r = if rem == 0 {
                        Self::zero()
                    } else {
                        Self {
                            limbs: vec![rem],
                            negative: self.negative,
                        }
                    };
                    return Ok((q, r));
                }

                let la = self.limbs.len();
                let lb = other.limbs.len();
                if la + 1 > MAX_LIMBS {
                    return Err(ScriptMathError::LengthOutOfRange);
                }
                let d = (65_536u32 / (u32::from(other.limbs[lb - 1]) + 1)) as u16;
                let (v_limbs, mut r_limbs) = if d == 1 {
                    let mut r = Vec::with_capacity(la + 1);
                    r.extend_from_slice(&self.limbs);
                    r.push(0);
                    (other.limbs.clone(), r)
                } else {
                    let v = mul_limbs_u16(&other.limbs, d)?;
                    let mut r = mul_limbs_u16(&self.limbs, d)?;
                    r.resize(la + 1, 0);
                    (v, r)
                };
                let qn = la - lb + 1;
                let mut q_limbs = vec![0u16; qn];
                div_digits_knuth(&mut r_limbs, &v_limbs, &mut q_limbs);

                if d != 1 {
                    while r_limbs.last() == Some(&0) {
                        r_limbs.pop();
                    }
                    let (unnorm_r, _) = Self::div_small(&r_limbs, d)?;
                    r_limbs = unnorm_r;
                }

                let mut q = Self {
                    limbs: q_limbs,
                    negative: q_neg,
                };
                q.normalize();
                let mut r = Self {
                    limbs: r_limbs,
                    negative: self.negative,
                };
                r.normalize();
                Ok((q, r))
            }
        }
    }

    /// Computes truncated quotient `self / other`, matching `BigInt_Quotient`.
    pub fn quotient(&self, other: &Self) -> Result<Self, ScriptMathError> {
        let (q, _) = self.div_mod(other)?;
        Ok(q)
    }

    /// Computes non-negative `gcd(|self|, |other|)` via Stein's binary algorithm (`BigInt_Gcd`).
    pub fn gcd(&self, other: &Self) -> Result<Self, ScriptMathError> {
        if other.is_zero() {
            return Ok(self.abs());
        }
        if self.is_zero() {
            return Ok(other.abs());
        }
        let mut u = self.abs();
        let mut v = other.abs();
        let k = common_trailing_zeros(&u.limbs, Some(&v.limbs));
        if k > 0 {
            u = u.shift(-k)?;
            v = v.shift(-k)?;
        }
        let mut t = if (u.limbs[0] & 1) != 0 {
            v.negate()
        } else {
            u.clone()
        };
        while !t.is_zero() {
            let s = common_trailing_zeros(&t.limbs, None);
            if s > 0 {
                t = t.shift(-s)?;
            }
            if !t.is_negative() {
                u = t.clone();
                t = t.add_signed(false, &v, true)?;
            } else {
                v = t.negate();
                t = t.add_signed(false, &u, false)?;
            }
        }
        if k > 0 { u.shift(k) } else { Ok(u) }
    }

    /// Converts `self` to `f64` bit-by-bit, returning `±inf` past `0x7fdfffffffffffff` (`Int_ToDouble`).
    #[must_use]
    pub fn to_f64(&self) -> f64 {
        let mut v = 0.0f64;
        for &limb in self.limbs.iter().rev() {
            let mut bit = 0x8000u16;
            while bit != 0 {
                if v >= TO_F64_OVERFLOW_THRESHOLD {
                    return if self.negative {
                        f64::NEG_INFINITY
                    } else {
                        f64::INFINITY
                    };
                }
                v += v;
                if (limb & bit) != 0 {
                    v += 1.0;
                }
                bit >>= 1;
            }
        }
        if self.negative { -v } else { v }
    }
}

/// Subtracts `sh` from `lo` (caller guarantees `|lo| > |sh|`).
fn sub_magnitude(lo: &[u16], sh: &[u16], negative: bool) -> BigInt {
    let mut out = Vec::with_capacity(lo.len());
    let mut carry = 1u32;
    for i in 0..sh.len() {
        let s = carry + u32::from(lo[i]) + 65_535 - u32::from(sh[i]);
        out.push((s & 0xffff) as u16);
        carry = s >> 16;
    }
    let mut idx = sh.len();
    if carry == 0 {
        while idx < lo.len() {
            let s = u32::from(lo[idx]) + 65_535;
            out.push((s & 0xffff) as u16);
            idx += 1;
            if (s & 0xffff_0000) != 0 {
                break;
            }
        }
    }
    out.extend_from_slice(&lo[idx..]);
    let mut r = BigInt {
        limbs: out,
        negative,
    };
    r.normalize();
    r
}

/// Multiplies unsigned limbs by a single nonzero `u16` scalar (for Knuth normalization).
fn mul_limbs_u16(digits: &[u16], k: u16) -> Result<Vec<u16>, ScriptMathError> {
    let n = digits.len() + 1;
    if n > MAX_LIMBS {
        return Err(ScriptMathError::LengthOutOfRange);
    }
    let kv = u32::from(k);
    let mut out = Vec::with_capacity(n);
    let mut carry = 0u32;
    for &d in digits {
        let t = u32::from(d) * kv + carry;
        out.push((t & 0xffff) as u16);
        carry = t >> 16;
    }
    if carry != 0 {
        out.push(carry as u16);
    }
    Ok(out)
}

/// Knuth Algorithm D inner division pass matching `Int_DivDigits` (`runtime.cpp:802-847`).
fn div_digits_knuth(r: &mut [u16], v: &[u16], q: &mut [u16]) {
    let vn = v.len();
    let qn = q.len();
    let v1 = u32::from(v[vn - 1]);
    let v2 = u32::from(v[vn - 2]);

    for j in (0..qn).rev() {
        let top = j + vn;
        let mut qhat = if v1 == u32::from(r[top]) {
            0xffffu32
        } else {
            ((u32::from(r[top]) << 16) | u32::from(r[top - 1])) / v1
        };
        loop {
            let q_lo = qhat & 0xffff;
            let lo = v2 * q_lo;
            let mid = q_lo * v1 + (lo >> 16);
            let t = [
                (lo & 0xffff) as u16,
                (mid & 0xffff) as u16,
                (mid >> 16) as u16,
            ];
            let mut diff = 0i32;
            for k in (0..3).rev() {
                diff = i32::from(t[k]) - i32::from(r[top + k - 2]);
                if diff != 0 {
                    break;
                }
            }
            if diff <= 0 {
                break;
            }
            qhat = qhat.wrapping_add(0xffff);
        }
        let q_lo = qhat & 0xffff;
        let mut mul = 0u32;
        let mut borrow = 1u32;
        for (idx, &v_limb) in v.iter().enumerate() {
            mul = (mul >> 16) + u32::from(v_limb) * q_lo;
            borrow = borrow + u32::from(r[j + idx]) + 0xffff - (mul & 0xffff);
            r[j + idx] = (borrow & 0xffff) as u16;
            borrow >>= 16;
        }
        borrow = borrow + u32::from(r[j + vn]) + 0xffff - (mul >> 16);
        r[j + vn] = (borrow & 0xffff) as u16;
        if (borrow & 0xffff_0000) == 0 {
            qhat = qhat.wrapping_add(0xffff);
            let mut c = 0u32;
            for (idx, &v_limb) in v.iter().enumerate() {
                c = (c >> 16) + u32::from(r[j + idx]) + u32::from(v_limb);
                r[j + idx] = (c & 0xffff) as u16;
            }
            r[j + vn] = 0;
        }
        q[j] = (qhat & 0xffff) as u16;
    }
}

/// Counts trailing zero bits across `a` (and `b` when provided), matching `Gcd_TrailingZeros`.
fn common_trailing_zeros(a: &[u16], b: Option<&[u16]>) -> i32 {
    let n = match b {
        Some(bb) => a.len().min(bb.len()),
        None => a.len(),
    };
    let mut k = 0i32;
    for i in 0..n {
        let mut wa = a[i];
        let mut wb = b.map_or(0u16, |bb| bb[i]);
        for _ in 0..16 {
            if ((wa | wb) & 1) != 0 {
                return k;
            }
            k += 1;
            wa >>= 1;
            wb >>= 1;
        }
    }
    k
}

/// Reduced arbitrary-precision rational number (`num / den` with `den > 0`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rational {
    pub num: BigInt,
    pub den: BigInt,
}

impl Rational {
    /// Constructs and reduces `num / den`, returning [`ScriptMathError::ZeroDenominator`] when `den == 0`.
    pub fn new(num: BigInt, den: BigInt) -> Result<Self, ScriptMathError> {
        let mut r = Self { num, den };
        r.reduce()?;
        Ok(r)
    }

    /// Constructs the exact integer rational `n / 1`.
    #[must_use]
    pub fn from_i32(n: i32) -> Self {
        Self {
            num: BigInt::from_i32(n),
            den: BigInt::one(),
        }
    }

    /// Reduces `self` in-place so `den > 0` and `gcd(|num|, den) == 1`, matching `Rational_Reduce`.
    pub fn reduce(&mut self) -> Result<(), ScriptMathError> {
        if self.den.is_zero() {
            return Err(ScriptMathError::ZeroDenominator);
        }
        if self.den.is_negative() {
            self.den = self.den.negate();
            self.num = self.num.negate();
        }
        let g = self.num.gcd(&self.den)?;
        let one = BigInt::one();
        if g.cmp_magnitude(&one) != Ordering::Equal {
            self.num = self.num.quotient(&g)?;
            self.den = self.den.quotient(&g)?;
        }
        Ok(())
    }

    /// Converts `num / den` to `f64` using the exact retail remainder bit loop (`Rational_ToDouble`).
    pub fn to_f64(&self) -> Result<f64, ScriptMathError> {
        let (q, r) = self.num.div_mod(&self.den)?;
        let v = q.to_f64();
        let mut res = v;
        if v < f64::MAX && v > -f64::MAX && !r.is_zero() {
            let rl = r.limbs().len();
            let dw = self.den.limbs();
            let rw = r.limbs();
            let mut n = 0.0f64;
            let mut d = 0.0f64;
            'outer: for i in (0..dw.len()).rev() {
                let mut m = 0x8000u16;
                while m != 0 {
                    if d + 1.0 == d {
                        break 'outer;
                    }
                    d += d;
                    if (dw[i] & m) != 0 {
                        d += 1.0;
                    }
                    if i < rl {
                        n += n;
                        if (rw[i] & m) != 0 {
                            n += 1.0;
                        }
                    }
                    m >>= 1;
                }
            }
            if r.is_negative() ^ self.den.is_negative() {
                n = -n;
            }
            res = n / d + v;
        }
        Ok(res)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructors_zero_i32_min_and_sign_normalization() {
        let z = BigInt::zero();
        assert!(z.is_zero());
        assert!(!z.is_negative());
        assert_eq!(z.negate(), z);
        assert_eq!(z.to_f64().to_bits(), 0.0f64.to_bits());

        let min = BigInt::from_i32(i32::MIN);
        assert!(min.is_negative());
        assert_eq!(min.limbs(), &[0, 0x8000]);
        assert_eq!(min.to_f64(), -2_147_483_648.0);
        assert_eq!(min.negate().to_f64(), 2_147_483_648.0);
    }

    #[test]
    fn add_mul_shift_div_mod_and_gcd() {
        let a = BigInt::from_u32(0x1234_5678)
            .mul(&BigInt::from_u32(0x9abc_def1))
            .unwrap();
        let b = BigInt::from_u32(0x0012_3457);
        let (q, r) = a.div_mod(&b).unwrap();
        let recomposed = q.mul(&b).unwrap().add_signed(false, &r, false).unwrap();
        assert_eq!(recomposed, a);
        assert_eq!(r.cmp_magnitude(&b), Ordering::Less);

        // Multi-limb Knuth division (vn >= 2) including negative dividend/divisor signs.
        let big_a = BigInt::pow10(30).unwrap().negate();
        let big_b = BigInt::pow10(11)
            .unwrap()
            .add_signed(false, &BigInt::from_u32(7), false)
            .unwrap();
        let (q2, r2) = big_a.div_mod(&big_b).unwrap();
        assert!(q2.is_negative());
        assert!(r2.is_negative() || r2.is_zero());
        let check = q2
            .mul(&big_b)
            .unwrap()
            .add_signed(false, &r2, false)
            .unwrap();
        assert_eq!(check, big_a);

        // Binary GCD.
        let g = BigInt::from_i32(-48).gcd(&BigInt::from_i32(180)).unwrap();
        assert_eq!(g, BigInt::from_u32(12));
        assert_eq!(
            BigInt::zero().gcd(&BigInt::from_i32(-77)).unwrap(),
            BigInt::from_u32(77)
        );

        // Shifts.
        let s = BigInt::from_u32(0x12345).shift(20).unwrap();
        assert_eq!(s.shift(-20).unwrap(), BigInt::from_u32(0x12345));
        assert_eq!(BigInt::from_u32(42).shift(-100).unwrap(), BigInt::zero());
    }

    #[test]
    fn overflow_limb_cap_and_zero_denominator_errors() {
        // 2^1024 overflows 0x7fdfffffffffffff threshold -> ±inf.
        let huge = BigInt::one().shift(1024).unwrap();
        assert_eq!(huge.to_f64(), f64::INFINITY);
        assert_eq!(huge.negate().to_f64(), f64::NEG_INFINITY);

        // Limb cap enforcement.
        assert_eq!(
            BigInt::from_limbs(vec![1; MAX_LIMBS + 1], false),
            Err(ScriptMathError::LengthOutOfRange)
        );
        assert_eq!(
            BigInt::pow10(1_000_000),
            Err(ScriptMathError::LengthOutOfRange)
        );

        // Division by zero & zero denominator.
        assert_eq!(
            BigInt::one().div_mod(&BigInt::zero()),
            Err(ScriptMathError::DivisionByZero)
        );
        assert_eq!(
            Rational::new(BigInt::one(), BigInt::zero()),
            Err(ScriptMathError::ZeroDenominator)
        );
    }

    #[test]
    fn rational_reduction_and_repeating_fractions() {
        let r = Rational::new(BigInt::from_i32(6), BigInt::from_i32(-9)).unwrap();
        assert_eq!(r.num, BigInt::from_i32(-2));
        assert_eq!(r.den, BigInt::from_i32(3));
        assert!((r.to_f64().unwrap() - (-2.0 / 3.0)).abs() < 1e-15);

        // 1/3 and large multi-limb fraction (10^25 + 1) / (3 * 10^25).
        let third = Rational::new(BigInt::one(), BigInt::from_u32(3)).unwrap();
        assert_eq!(third.to_f64().unwrap().to_bits(), (1.0f64 / 3.0).to_bits());

        let ten25 = BigInt::pow10(25).unwrap();
        let num = ten25.add_signed(false, &BigInt::one(), false).unwrap();
        let den = ten25.mul_i32(3).unwrap();
        let big_third = Rational::new(num, den).unwrap();
        assert!((big_third.to_f64().unwrap() - (1.0 / 3.0)).abs() < 1e-15);

        // Directly constructed unreduced rational with negative denominator keeps remainder sign.
        let unreduced = Rational {
            num: BigInt::from_i32(5),
            den: BigInt::from_i32(-2),
        };
        assert_eq!(unreduced.to_f64().unwrap(), -2.5);
    }
}
