//! Highest-first scalar/vector polynomials, Chebyshev interpolation, Newton
//! minimization, and Cox-de Boor B-spline pieces matching `src/script/runtime.cpp`
//! and.

use openkor_math::{DVec3, safe_sqrt};

/// Maximum number of coefficients stored in a retail [`Poly`] or [`VecPoly`].
pub const MAX_POLY_COEFFS: usize = 24;

/// Exact retail double constant `k_dbl_64b828` (`pi`).
pub const PI_RETAIL: f64 = f64::from_bits(0x4009_21fb_5444_2d18);

/// Scalar polynomial with up to 24 `f64` coefficients stored highest-degree first.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Poly {
    /// Coefficients in highest-degree-first order (`coeffs[0]` is leading).
    pub coeffs: [f64; MAX_POLY_COEFFS],
    /// Number of active coefficients (`0..=24`).
    pub count: usize,
}

impl Default for Poly {
    fn default() -> Self {
        Self::new()
    }
}

impl Poly {
    /// Creates an empty (zero-term) polynomial.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            coeffs: [0.0; MAX_POLY_COEFFS],
            count: 0,
        }
    }

    /// Creates a polynomial from highest-first coefficients (clamped to [`MAX_POLY_COEFFS`]).
    #[must_use]
    pub fn from_slice(src: &[f64]) -> Self {
        let mut out = Self::new();
        let n = src.len().min(MAX_POLY_COEFFS);
        out.coeffs[..n].copy_from_slice(&src[..n]);
        out.count = n;
        out
    }

    /// Active coefficient slice.
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.coeffs[..self.count.min(MAX_POLY_COEFFS)]
    }

    /// Evaluates the polynomial at `x` using Horner's rule (`Poly::Eval`).
    #[must_use]
    pub fn eval(&self, x: f64) -> f64 {
        let n = self.count.min(MAX_POLY_COEFFS);
        if n == 0 {
            return 0.0;
        }
        let mut p = self.coeffs[0];
        for &coeff in self.coeffs.iter().take(n).skip(1) {
            p = p * x + coeff;
        }
        p
    }

    /// Adds two polynomials aligned at their constant term (`Poly_Add`).
    #[must_use]
    pub fn add(&self, other: &Self) -> Self {
        let na = self.count.min(MAX_POLY_COEFFS);
        let nb = other.count.min(MAX_POLY_COEFFS);
        if na == 0 {
            return Self::from_slice(&other.coeffs[..nb]);
        }
        if nb == 0 {
            return Self::from_slice(&self.coeffs[..na]);
        }
        let mut r = Self::new();
        let n = na.max(nb);
        let d = na.abs_diff(nb);
        let longer = if na > nb { self } else { other };
        for &coeff in longer.coeffs.iter().take(d) {
            r.coeffs[r.count] = coeff;
            r.count += 1;
        }
        for i in d..n {
            let x = if na > nb {
                self.coeffs[i]
            } else {
                self.coeffs[i - d]
            };
            let y = if na > nb {
                other.coeffs[i - d]
            } else {
                other.coeffs[i]
            };
            r.coeffs[r.count] = x + y;
            r.count += 1;
        }
        r
    }

    /// Multiplies two polynomials by convolution (`Poly_Multiply`).
    #[must_use]
    pub fn mul(&self, other: &Self) -> Self {
        let na = self.count.min(MAX_POLY_COEFFS);
        let nb = other.count.min(MAX_POLY_COEFFS);
        let mut r = Self::new();
        if na == 0 || nb == 0 {
            return r;
        }
        let out_len = (na + nb - 1).min(MAX_POLY_COEFFS);
        for k in 0..out_len {
            let mut acc = 0.0;
            let lo = (k + 1).saturating_sub(na);
            let hi = nb.min(k + 1);
            for j in lo..hi {
                acc += self.coeffs[k - j] * other.coeffs[j];
            }
            r.coeffs[r.count] = acc;
            r.count += 1;
        }
        r
    }

    /// Scales every coefficient by `k` (`Poly_Scaled`).
    #[must_use]
    pub fn scale(&self, k: f64) -> Self {
        let n = self.count.min(MAX_POLY_COEFFS);
        let mut r = Self::new();
        for i in 0..n {
            r.coeffs[i] = k * self.coeffs[i];
        }
        r.count = n;
        r
    }

    /// Formal derivative (`Poly_Derivative`).
    #[must_use]
    pub fn derivative(&self) -> Self {
        let n = self.count.min(MAX_POLY_COEFFS);
        let mut r = Self::new();
        for (i, &coeff) in self.coeffs.iter().enumerate().take(n.saturating_sub(1)) {
            let k = (n - i - 1) as i64;
            r.coeffs[r.count] = (k as f64) * coeff;
            r.count += 1;
        }
        r
    }

    /// Formal antiderivative with constant term `0.0` (`Poly_Integral`).
    #[must_use]
    pub fn integral(&self) -> Self {
        let n = self.count.min(MAX_POLY_COEFFS);
        let mut r = Self::new();
        for (i, &coeff) in self.coeffs.iter().enumerate().take(n) {
            let k = (n - i) as i64;
            r.coeffs[r.count] = coeff / (k as f64);
            r.count += 1;
        }
        if r.count < MAX_POLY_COEFFS {
            r.coeffs[r.count] = 0.0;
            r.count += 1;
        }
        r
    }

    /// Interpolates `sqrt(f(x))` at the `n + 1` Chebyshev nodes of `[a, b]` using
    /// Lagrange basis polynomials (`Poly_ChebyshevFit`).
    #[must_use]
    pub fn chebyshev_fit(a: f64, b: f64, n: i32, f: &Self) -> Self {
        if n < 0 {
            return Self::new();
        }
        let deg = (n as usize).min(MAX_POLY_COEFFS - 1);
        let mut nodes = [0.0f64; MAX_POLY_COEFFS];
        let d = (deg as f64 + 1.0) * 2.0;
        let w = b - a;
        let m = a + b;
        for (i, slot) in nodes.iter_mut().enumerate().take(deg + 1) {
            *slot = ((((i as f64) * 2.0 + 1.0) * PI_RETAIL / d).cos() * w + m) * 0.5;
        }

        let mut acc = Self::new();
        for k in 0..=deg {
            let xk = nodes[k];
            let mut y = safe_sqrt(f.eval(xk));
            let mut lagrange = Self::from_slice(&[1.0]);
            for (j, &xj) in nodes.iter().enumerate().take(deg + 1) {
                if j == k {
                    continue;
                }
                y /= xk - xj;
                let linear = Self::from_slice(&[1.0, -xj]);
                lagrange = lagrange.mul(&linear);
            }
            let scaled = lagrange.scale(y);
            acc = acc.add(&scaled);
        }
        acc
    }

    /// Minimizes `self` on `[lo, hi]` from `n` uniform samples refined by 3 Newton
    /// steps on `p' / p''` (`Poly_FindMin`).
    ///
    /// Rejects out-of-range and `NaN` Newton iterates via `x <= hi && x >= lo`,
    /// matching:153-157`.
    pub fn find_min(&self, best: &mut f64, at: &mut f64, lo: f64, hi: f64, n: i32) -> bool {
        if n <= 0 {
            return false;
        }
        let d1 = self.derivative();
        let d2 = d1.derivative();
        let span = hi - lo;
        let steps = (n - 1) as f64;
        let mut found = false;

        for i in 0..n {
            let mut x = (i as f64) * span / steps + lo;
            let mut v = self.eval(x);
            if v < *best {
                *best = v;
                *at = x;
                found = true;
            }
            for _ in 0..3 {
                let s = d1.eval(x);
                x -= s / d2.eval(x);
                v = self.eval(x);
                if v < *best && x <= hi && x >= lo {
                    *best = v;
                    *at = x;
                    found = true;
                }
            }
        }
        found
    }

    /// Builds `|v(t) - c|^2` as a scalar polynomial (`Poly_DistanceSq`),
    /// preserving the exact retail `z + y + x` component summation order.
    #[must_use]
    pub fn distance_sq(v: &VecPoly, c: DVec3) -> Self {
        let neg = VecPoly::from_slice(&[DVec3::new(-c.x, -c.y, -c.z)]);
        let diff = v.add(&neg);
        let sq = diff.mul(&diff);
        let mut out = Self::new();
        for i in 0..sq.count.min(MAX_POLY_COEFFS) {
            let p = sq.coeffs[i];
            out.coeffs[i] = p.z + p.y + p.x;
        }
        out.count = sq.count.min(MAX_POLY_COEFFS);
        out
    }
}

/// Vector polynomial with up to 24 [`DVec3`] coefficients stored highest-degree first.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VecPoly {
    /// Coefficients in highest-degree-first order (`coeffs[0]` is leading).
    pub coeffs: [DVec3; MAX_POLY_COEFFS],
    /// Number of active coefficients (`0..=24`).
    pub count: usize,
}

impl Default for VecPoly {
    fn default() -> Self {
        Self::new()
    }
}

impl VecPoly {
    /// Creates an empty (zero-term) vector polynomial.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            coeffs: [DVec3::ZERO; MAX_POLY_COEFFS],
            count: 0,
        }
    }

    /// Creates a vector polynomial from highest-first coefficients (clamped to [`MAX_POLY_COEFFS`]).
    #[must_use]
    pub fn from_slice(src: &[DVec3]) -> Self {
        let mut out = Self::new();
        let n = src.len().min(MAX_POLY_COEFFS);
        out.coeffs[..n].copy_from_slice(&src[..n]);
        out.count = n;
        out
    }

    /// Linear vector polynomial `a * t + b` (`VecPoly_Line`).
    #[must_use]
    pub fn line(a: DVec3, b: DVec3) -> Self {
        let mut out = Self::new();
        out.coeffs[0] = a;
        out.coeffs[1] = b;
        out.count = 2;
        out
    }

    /// Active coefficient slice.
    #[must_use]
    pub fn as_slice(&self) -> &[DVec3] {
        &self.coeffs[..self.count.min(MAX_POLY_COEFFS)]
    }

    /// Evaluates at `t` using Horner's rule (`VecPoly_Eval`).
    #[must_use]
    pub fn eval(&self, t: f64) -> DVec3 {
        let n = self.count.min(MAX_POLY_COEFFS);
        if n == 0 {
            return DVec3::ZERO;
        }
        let mut r = self.coeffs[0];
        for &coeff in self.coeffs.iter().take(n).skip(1) {
            let rx = r.x * t + coeff.x;
            let ry = coeff.y + r.y * t;
            let rz = coeff.z + r.z * t;
            r = DVec3::new(rx, ry, rz);
        }
        r
    }

    /// Adds two vector polynomials aligned at their constant term (`VPoly_Add`).
    #[must_use]
    pub fn add(&self, other: &Self) -> Self {
        let na = self.count.min(MAX_POLY_COEFFS);
        let nb = other.count.min(MAX_POLY_COEFFS);
        if na == 0 {
            return Self::from_slice(&other.coeffs[..nb]);
        }
        if nb == 0 {
            return Self::from_slice(&self.coeffs[..na]);
        }
        let mut r = Self::new();
        let n = na.max(nb);
        let d = na.abs_diff(nb);
        let longer = if na > nb { self } else { other };
        for &coeff in longer.coeffs.iter().take(d) {
            r.coeffs[r.count] = coeff;
            r.count += 1;
        }
        for i in d..n {
            let p = if na > nb {
                self.coeffs[i]
            } else {
                self.coeffs[i - d]
            };
            let q = if na > nb {
                other.coeffs[i - d]
            } else {
                other.coeffs[i]
            };
            r.coeffs[r.count] = DVec3::new(q.x + p.x, q.y + p.y, q.z + p.z);
            r.count += 1;
        }
        r
    }

    /// Component-wise polynomial product (`VPoly_Multiply`).
    #[must_use]
    pub fn mul(&self, other: &Self) -> Self {
        let na = self.count.min(MAX_POLY_COEFFS);
        let nb = other.count.min(MAX_POLY_COEFFS);
        let mut r = Self::new();
        if na == 0 || nb == 0 {
            return r;
        }
        let out_len = (na + nb - 1).min(MAX_POLY_COEFFS);
        for k in 0..out_len {
            let mut x = 0.0;
            let mut y = 0.0;
            let mut z = 0.0;
            let lo = (k + 1).saturating_sub(na);
            let hi = nb.min(k + 1);
            for j in lo..hi {
                let p = self.coeffs[k - j];
                let q = other.coeffs[j];
                x += p.x * q.x;
                y += p.y * q.y;
                z += p.z * q.z;
            }
            r.coeffs[r.count] = DVec3::new(x, y, z);
            r.count += 1;
        }
        r
    }

    /// Component-wise scaling (`VPoly_Scale`).
    #[must_use]
    pub fn scale(&self, k: DVec3) -> Self {
        let n = self.count.min(MAX_POLY_COEFFS);
        let mut r = Self::new();
        for i in 0..n {
            let c = self.coeffs[i];
            r.coeffs[i] = DVec3::new(c.x * k.x, c.y * k.y, k.z * c.z);
        }
        r.count = n;
        r
    }

    /// Component-wise division via precomputed reciprocals (`VPoly_Divide`).
    #[must_use]
    pub fn divide(&self, v: DVec3) -> Self {
        let kx = 1.0 / v.x;
        let ky = 1.0 / v.y;
        let kz = 1.0 / v.z;
        let n = self.count.min(MAX_POLY_COEFFS);
        let mut r = Self::new();
        for i in 0..n {
            let c = self.coeffs[i];
            r.coeffs[i] = DVec3::new(c.x * kx, c.y * ky, c.z * kz);
        }
        r.count = n;
        r
    }

    /// Formal derivative (`VPoly_Derivative`), safely returning empty when `count <= 1`.
    #[must_use]
    pub fn derivative(&self) -> Self {
        let n = self.count.min(MAX_POLY_COEFFS);
        let mut r = Self::new();
        for (i, &c) in self.coeffs.iter().enumerate().take(n.saturating_sub(1)) {
            let k = (n - i - 1) as i64 as f64;
            r.coeffs[r.count] = DVec3::new(c.x * k, c.y * k, c.z * k);
            r.count += 1;
        }
        r
    }

    /// Horner polynomial composition `self(x)` (`VPoly_Evaluate`), returning empty when `count == 0`.
    #[must_use]
    pub fn evaluate(&self, x: &Self) -> Self {
        let n = self.count.min(MAX_POLY_COEFFS);
        if n == 0 {
            return Self::new();
        }
        let mut acc = Self::from_slice(&[self.coeffs[0]]);
        for &coeff in self.coeffs.iter().take(n).skip(1) {
            let term = Self::from_slice(&[coeff]);
            let prod = acc.mul(x);
            acc = prod.add(&term);
        }
        acc
    }

    /// Squared derivative `|p'(t)|^2` as a scalar polynomial (`VPoly_SquaredDerivative`),
    /// preserving the exact retail `z + x + y` component summation order.
    #[must_use]
    pub fn squared_derivative(&self) -> Poly {
        let d = self.derivative();
        let sq = d.mul(&d);
        let mut out = Poly::new();
        for i in 0..sq.count.min(MAX_POLY_COEFFS) {
            let c = sq.coeffs[i];
            out.coeffs[i] = c.z + c.x + c.y;
        }
        out.count = sq.count.min(MAX_POLY_COEFFS);
        out
    }

    /// Cox-de Boor B-spline basis polynomial (`VPoly_Basis`).
    #[must_use]
    pub fn basis(knots: &[f64], i: usize, n: usize, k: usize) -> Self {
        if n == 0 {
            return Self::new();
        }
        if n == 1 {
            return if i == k {
                Self::from_slice(&[DVec3::new(1.0, 1.0, 1.0)])
            } else {
                Self::new()
            };
        }
        if i.checked_add(n).is_none_or(|end| end >= knots.len()) {
            return Self::new();
        }
        let a = Self::basis(knots, i, n - 1, k);
        let b = Self::basis(knots, i + 1, n - 1, k);
        let right = if b.count > 0 {
            let d = knots[i + n] - knots[i + 1];
            let dd = DVec3::new(d, d, d);
            let c = DVec3::new(knots[i + n], knots[i + n], knots[i + n]);
            let m = DVec3::new(-1.0, -1.0, -1.0);
            Self::line(m, c).divide(dd).mul(&b)
        } else {
            Self::new()
        };
        let left = if a.count > 0 {
            let d = knots[i + n - 1] - knots[i];
            let dd = DVec3::new(d, d, d);
            let c = DVec3::new(-knots[i], -knots[i], -knots[i]);
            let p = DVec3::new(1.0, 1.0, 1.0);
            Self::line(p, c).divide(dd).mul(&a)
        } else {
            Self::new()
        };
        left.add(&right)
    }
}

/// B-spline curve representation matching retail `ScriptBLine`.
#[derive(Debug, Clone, PartialEq)]
pub struct BLine {
    /// Spline degree (3 for cubic).
    pub degree: i32,
    /// Control points.
    pub points: Vec<DVec3>,
    /// Knot vector.
    pub knots: Vec<f64>,
}

/// Builds a cubic B-line through 4 control points with clamped knots `0 0 0 0 1 1 1 1`
/// (`BLine_FromPoints`).
#[must_use]
pub fn bline_from_points(pts: [DVec3; 4]) -> BLine {
    BLine {
        degree: 3,
        points: pts.to_vec(),
        knots: vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
    }
}

/// Converts a B-spline over `knots` and `ctrl` of degree `deg` into polynomial
/// pieces reparameterized over `[0, 1]` (`Spline_Pieces`).
///
/// Guards invalid `deg < 0`, `deg >= MAX_POLY_COEFFS`, empty `ctrl`, or insufficient
/// knot/control-point counts safely by returning an empty vector.
#[must_use]
pub fn spline_pieces(knots: &[f64], ctrl: &[DVec3], deg: i32) -> Vec<VecPoly> {
    if deg < 0 || (deg as usize) >= MAX_POLY_COEFFS || ctrl.is_empty() {
        return Vec::new();
    }
    let d = deg as usize;
    if knots.len() <= d + 1 {
        return Vec::new();
    }
    let m = knots.len() - d - 1;
    if m == 0 || m > ctrl.len() {
        return Vec::new();
    }

    let mut out = Vec::new();
    for i in d..m {
        if knots[i] == knots[i + 1] {
            continue;
        }
        let mut acc = VecPoly::new();
        for j in 0..=d {
            let k = j + i - d;
            let p = ctrl[(k + m) % m];
            let b = VecPoly::basis(knots, k, d + 1, i);
            let sc = b.scale(p);
            acc = acc.add(&sc);
        }
        let a = knots[i];
        let h = knots[i + 1] - knots[i];
        let base = DVec3::new(a, a, a);
        let len = DVec3::new(h, h, h);
        let line = VecPoly::line(len, base);
        acc = acc.evaluate(&line);
        out.push(acc);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn poly_algebra_and_empty_safety() {
        let empty = Poly::new();
        assert_eq!(empty.eval(42.0), 0.0);
        assert_eq!(empty.derivative().count, 0);
        assert_eq!(empty.integral().as_slice(), &[0.0]);
        assert_eq!(empty.mul(&Poly::from_slice(&[1.0, 2.0])).count, 0);

        // p(x) = 2x^2 + 3x + 5, q(x) = 4x - 1
        let p = Poly::from_slice(&[2.0, 3.0, 5.0]);
        let q = Poly::from_slice(&[4.0, -1.0]);
        assert_eq!(p.eval(3.0), 2.0 * 9.0 + 3.0 * 3.0 + 5.0);
        assert_eq!(p.add(&q).as_slice(), &[2.0, 7.0, 4.0]);
        assert_eq!(q.add(&p).as_slice(), &[2.0, 7.0, 4.0]);
        assert_eq!(p.mul(&q).as_slice(), &[8.0, 10.0, 17.0, -5.0]);
        assert_eq!(p.derivative().as_slice(), &[4.0, 3.0]);
        let integ = p.integral();
        assert!(approx(integ.eval(3.0) - integ.eval(1.0), 118.0 / 3.0, 1e-9));
        assert_eq!(p.scale(2.0).as_slice(), &[4.0, 6.0, 10.0]);
    }

    #[test]
    fn poly_capacity_clamping_never_panics() {
        let full = Poly::from_slice(&[1.0; 30]);
        assert_eq!(full.count, MAX_POLY_COEFFS);
        assert_eq!(full.mul(&full).count, MAX_POLY_COEFFS);
        assert_eq!(full.integral().count, MAX_POLY_COEFFS);
    }

    #[test]
    fn chebyshev_fit_and_guards() {
        // f(x) = (2x + 3)^2 => sqrt(f(x)) = 2x + 3 exactly on [0, 1].
        let f = Poly::from_slice(&[4.0, 12.0, 9.0]);
        let fit = Poly::chebyshev_fit(0.0, 1.0, 4, &f);
        assert_eq!(fit.count, 5);
        for k in 0..=10 {
            let x = k as f64 * 0.1;
            assert!(approx(fit.eval(x), 2.0 * x + 3.0, 1e-11));
        }
        assert_eq!(Poly::chebyshev_fit(0.0, 1.0, -1, &f).count, 0);
        assert_eq!(Poly::chebyshev_fit(0.0, 1.0, 50, &f).count, MAX_POLY_COEFFS);
    }

    #[test]
    fn poly_find_min_newton_and_nan_guards() {
        // p(x) = (x - 0.35)^2 + 2.0 => min 2.0 at x = 0.35
        let p = Poly::from_slice(&[1.0, -0.7, 2.1225]);
        let mut best = 100.0;
        let mut at = -1.0;
        assert!(p.find_min(&mut best, &mut at, 0.0, 1.0, 3));
        assert!(approx(best, 2.0, 1e-12));
        assert!(approx(at, 0.35, 1e-12));

        // n <= 0 returns false without modifying outputs.
        let mut b0 = 5.0;
        let mut a0 = 0.5;
        assert!(!p.find_min(&mut b0, &mut a0, 0.0, 1.0, 0));
        assert_eq!((b0, a0), (5.0, 0.5));

        // n == 1 divides by steps = 0.0 -> NaN iterate, must not write NaN to `at`.
        let mut b1 = 100.0;
        let mut a1 = 0.25;
        assert!(!p.find_min(&mut b1, &mut a1, 0.0, 1.0, 1));
        assert_eq!(a1, 0.25);

        // Linear polynomial has d2 == 0 -> Newton step yields inf/NaN, must not overwrite `at`.
        let lin = Poly::from_slice(&[2.0, 1.0]);
        let mut bl = 10.0;
        let mut al = -1.0;
        assert!(lin.find_min(&mut bl, &mut al, 0.0, 1.0, 3));
        assert!(approx(bl, 1.0, 1e-12));
        assert!(approx(al, 0.0, 1e-12));
    }

    #[test]
    fn vecpoly_ops_and_cubic_bline_spline_pieces() {
        let empty = VecPoly::new();
        assert_eq!(empty.eval(0.5), DVec3::ZERO);
        assert_eq!(empty.derivative().count, 0);
        assert_eq!(empty.evaluate(&empty).count, 0);

        let pts = [
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(10.0, 5.0, 0.0),
            DVec3::new(20.0, 5.0, 2.0),
            DVec3::new(30.0, 0.0, 4.0),
        ];
        let bline = bline_from_points(pts);
        let pieces = spline_pieces(&bline.knots, &bline.points, bline.degree);
        assert_eq!(pieces.len(), 1);
        let p = pieces[0];
        // Clamped cubic Bezier endpoints match pts[0] and pts[3].
        let p0 = p.eval(0.0);
        let p1 = p.eval(1.0);
        assert!(approx(p0.x, 0.0, 1e-12) && approx(p0.y, 0.0, 1e-12) && approx(p0.z, 0.0, 1e-12));
        assert!(approx(p1.x, 30.0, 1e-12) && approx(p1.y, 0.0, 1e-12) && approx(p1.z, 4.0, 1e-12));
        // Midpoint of cubic Bezier is (p0 + 3*p1 + 3*p2 + p3) / 8 = (15.0, 3.75, 1.25).
        let mid = p.eval(0.5);
        assert!(approx(mid.x, 15.0, 1e-12));
        assert!(approx(mid.y, 3.75, 1e-12));
        assert!(approx(mid.z, 1.25, 1e-12));

        // Multi-span non-unit cubic B-spline `[0,0,0,0, 2, 5,5,5,5]` -> 2 continuous pieces.
        let multi_knots = [0.0, 0.0, 0.0, 0.0, 2.0, 5.0, 5.0, 5.0, 5.0];
        let multi_pts = [
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(5.0, 10.0, 0.0),
            DVec3::new(15.0, 10.0, 2.0),
            DVec3::new(25.0, 2.0, 4.0),
            DVec3::new(35.0, 0.0, 6.0),
        ];
        let multi = spline_pieces(&multi_knots, &multi_pts, 3);
        assert_eq!(multi.len(), 2);
        let s0 = multi[0].eval(0.0);
        let j0 = multi[0].eval(1.0);
        let j1 = multi[1].eval(0.0);
        let e1 = multi[1].eval(1.0);
        assert!(approx(s0.x, 0.0, 1e-11) && approx(s0.y, 0.0, 1e-11) && approx(s0.z, 0.0, 1e-11));
        assert!(
            approx(j0.x, j1.x, 1e-11) && approx(j0.y, j1.y, 1e-11) && approx(j0.z, j1.z, 1e-11)
        );
        assert!(approx(e1.x, 35.0, 1e-11) && approx(e1.y, 0.0, 1e-11) && approx(e1.z, 6.0, 1e-11));
        // C1 tangent continuity across knot 2.0 accounting for span lengths h0 = 2.0 and h1 = 3.0.
        let d0 = multi[0].derivative().eval(1.0);
        let d1 = multi[1].derivative().eval(0.0);
        assert!(approx(d0.x / 2.0, d1.x / 3.0, 1e-11));
        assert!(approx(d0.y / 2.0, d1.y / 3.0, 1e-11));
        assert!(approx(d0.z / 2.0, d1.z / 3.0, 1e-11));

        // Direct VecPoly::basis guards: overflow safety and `n == 1` at last knot.
        assert_eq!(VecPoly::basis(&[0.0, 1.0], usize::MAX, 2, 0).count, 0);
        assert_eq!(VecPoly::basis(&[0.0, 1.0], 1, 1, 1).count, 1);

        // Guard invalid degrees and short arrays.
        assert!(spline_pieces(&bline.knots, &bline.points, -1).is_empty());
        assert!(spline_pieces(&bline.knots, &bline.points, 24).is_empty());
        assert!(spline_pieces(&[0.0, 1.0], &pts, 3).is_empty());
        assert!(spline_pieces(&bline.knots, &pts[..2], 3).is_empty());
    }
}
