//! First- and second-order discrete smoothing filters used for AI driving controls.

const RESPONSE_SCALE: f64 = 0.7353265585246408;

/// First-order exponential smoothing filter: `value = keep * value + x * gain`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Filter1 {
    pub gain: f64,
    pub keep: f64,
    pub value: f64,
}

impl Default for Filter1 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Filter1 {
    #[inline]
    pub const fn new() -> Self {
        Self {
            gain: 1.0,
            keep: 0.0,
            value: 0.0,
        }
    }

    /// Configures averaging over approximately `n` steps; `n <= 0` passes input straight through.
    #[inline]
    pub fn set_length(&mut self, n: i32) {
        if n <= 0 {
            self.gain = 1.0;
            self.keep = 0.0;
            return;
        }
        let g = 1.0 / f64::from(n);
        self.gain = g;
        self.keep = 1.0 - g;
    }

    #[inline]
    pub fn reset(&mut self) {
        self.value = 0.0;
    }

    #[inline]
    pub fn set(&mut self, v: f64) {
        self.value = v;
    }

    #[inline]
    pub fn update(&mut self, x: f64) -> f64 {
        self.value = self.keep * self.value + x * self.gain;
        self.value
    }
}

/// Second-order IIR smoothing filter: `y = (y1 * c1 + y2 * c2) + x * c0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Filter2 {
    pub c0: f64,
    pub c1: f64,
    pub c2: f64,
    pub y1: f64,
    pub y2: f64,
}

impl Default for Filter2 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Filter2 {
    #[inline]
    pub const fn new() -> Self {
        Self {
            c0: 1.0,
            c1: 0.0,
            c2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.y1 = 0.0;
        self.y2 = 0.0;
    }

    #[inline]
    pub fn set(&mut self, v: f64) {
        self.y2 = v;
        self.y1 = v;
    }

    /// Configures complex conjugate poles `re +- i * im` with unit DC gain.
    #[inline]
    pub fn set_poles(&mut self, re: f64, im: f64) {
        let two_re = re + re;
        self.c1 = two_re;
        let c = re * -re - (-im) * (-im);
        self.c2 = c;
        self.c0 = (1.0 - two_re) - c;
    }

    /// Configures a Butterworth-like pole pair for response time `t`.
    ///
    /// Preserves exact left-to-right multiplication order `(t * -1.5) * SCALE`
    /// and `(t * 0.866) * SCALE`.
    #[inline]
    pub fn set_response(&mut self, t: f64) {
        let u = (t * -1.5) * RESPONSE_SCALE;
        let v = (t * 0.866) * RESPONSE_SCALE;
        let a = 1.0 - u;
        let nv = -v;
        let b = u + 1.0;
        let d = nv * nv + a * a;
        let re = (v * nv + b * a) / d;
        let im = (a * v - nv * b) / d;
        self.set_poles(re, im);
    }

    #[inline]
    pub fn update(&mut self, x: f64) -> f64 {
        let old = self.y2;
        self.y2 = self.y1;
        let r = (self.y1 * self.c1 + old * self.c2) + x * self.c0;
        self.y1 = r;
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter1_length_and_step() {
        let mut f = Filter1::new();
        assert_eq!(f.update(3.5), 3.5);
        f.set_length(-5);
        assert_eq!((f.gain, f.keep), (1.0, 0.0));
        f.set_length(0);
        assert_eq!((f.gain, f.keep), (1.0, 0.0));
        f.set_length(4);
        f.reset();
        assert_eq!(f.update(1.0), 0.25);
        assert_eq!(f.update(1.0), 0.4375);
        f.set(10.0);
        assert_eq!(f.value, 10.0);
    }

    #[test]
    fn filter2_poles_response_and_dc_gain() {
        let mut f = Filter2::new();
        assert_eq!(f.update(2.0), 2.0);
        f.set_poles(0.5, 0.25);
        assert_eq!(f.c1, 1.0);
        assert_eq!(f.c2, -0.3125);
        assert_eq!(f.c0, 0.3125);

        let mut g = Filter2::new();
        let t = 0.2;
        g.set_response(t);
        let u = (t * -1.5) * RESPONSE_SCALE;
        let v = (t * 0.866) * RESPONSE_SCALE;
        let a = 1.0 - u;
        let nv = -v;
        let b = u + 1.0;
        let d = nv * nv + a * a;
        let re = (v * nv + b * a) / d;
        let im = (a * v - nv * b) / d;
        let expected_c1 = re + re;
        let expected_c2 = re * -re - (-im) * (-im);
        let expected_c0 = (1.0 - expected_c1) - expected_c2;
        assert_eq!(g.c0.to_bits(), expected_c0.to_bits());
        assert_eq!(g.c1.to_bits(), expected_c1.to_bits());
        assert_eq!(g.c2.to_bits(), expected_c2.to_bits());

        g.reset();
        let mut y = 0.0;
        for _ in 0..200 {
            y = g.update(1.0);
        }
        assert!((y - 1.0).abs() < 1e-12);
    }
}
