//! Pure-Rust timed history ring filter and window functions.
//!
//! Replaces C++ `HistoryBuf` + `Window_Box..Window_Cosine`, `History_Construct`,
//! `Arrays_Fill`, `Arrays_Free`, `History_Record` , and
//! `Filter_Value` in `src/truck/world.cpp`.

use crate::le_or_unordered;

const WIN_LO: f32 = f32::from_bits(0xbf80_0000); // -1.0f (g_wl64c938 / g_fv64c938)
const WIN_HI: f64 = f64::from_bits(0x3f50_624d_d2f1_a9fc); // 0.001 (g_wl64b658 / g_fv64b658)
const WIN_COS_PI: f64 = f64::from_bits(0x4009_21fb_5444_2eea); // g_wl64d938 (NOT PI_RETAIL)
const HISTORY_STEP_SEC: f64 = f64::from_bits(0x3f9e_b851_eb85_1eb8); // 0.03 (g_64d668)
const MAX_HISTORY_LENGTH: f32 = 1000.0;

/// Supported retail filter window kernels (`Window_Box`..`Window_Cosine`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum FilterWindow {
    Box = 0,
    Ramp = 1,
    Parabola = 2,
    Root = 3,
    Cosine = 4,
}

impl FilterWindow {
    /// Converts a raw C-ABI discriminant (`0..=4`) into a [`FilterWindow`].
    #[must_use]
    pub const fn from_raw(raw: i32) -> Option<Self> {
        match raw {
            0 => Some(Self::Box),
            1 => Some(Self::Ramp),
            2 => Some(Self::Parabola),
            3 => Some(Self::Root),
            4 => Some(Self::Cosine),
            _ => None,
        }
    }
}

#[inline]
fn window_in_support(x: f32) -> bool {
    x > WIN_LO && f64::from(x) <= WIN_HI
}

/// Evaluates `kind` over `(-1.0f, 0.001]` (returns `0.0` outside support or on `NaN`).
#[must_use]
pub fn eval_window(kind: FilterWindow, x: f32) -> f64 {
    if !window_in_support(x) {
        return 0.0;
    }
    let xd = f64::from(x);
    match kind {
        FilterWindow::Box => 1.0,
        FilterWindow::Ramp => 1.0 + xd,
        FilterWindow::Parabola => 1.0 - xd * xd,
        FilterWindow::Root => 1.0 - xd.abs().sqrt(),
        FilterWindow::Cosine => ((xd * WIN_COS_PI).cos() + 1.0) * 0.5,
    }
}

/// Timed sample ring filter owning its timestamps and raw 32-bit sample words.
#[derive(Debug, Clone)]
pub struct HistoryFilter {
    span: f32,
    inv_span: f32,
    default_val: f32,
    primary: FilterWindow,
    blend: Option<FilterWindow>,
    times: Vec<f32>,
    values: Vec<u32>,
}

impl HistoryFilter {
    /// Constructs a filter spanning `length` seconds (`count = trunc(length / 0.03)`).
    /// Returns `None` if `length <= 0.0`, `NaN`, non-finite, or `> 1000.0` (matches
    /// `History_Construct` fatal check while guarding against OOM on corrupt huge inputs).
    #[must_use]
    pub fn new(
        primary: FilterWindow,
        length: f32,
        blend: Option<FilterWindow>,
        default_val_bits: u32,
    ) -> Option<Self> {
        if le_or_unordered(length, 0.0) || !length.is_finite() || length > MAX_HISTORY_LENGTH {
            return None;
        }
        let count = (f64::from(length) / HISTORY_STEP_SEC) as i32;
        let len = usize::try_from(count).ok()?;
        let inv_span = (1.0_f64 / f64::from(length)) as f32;
        Some(Self {
            span: length,
            inv_span,
            default_val: f32::from_bits(default_val_bits),
            primary,
            blend,
            times: vec![0.0_f32; len],
            values: vec![0_u32; len],
        })
    }

    /// Returns the window span in seconds (`HistoryBuf::f0`).
    #[must_use]
    pub const fn span(&self) -> f32 {
        self.span
    }

    /// Returns the number of allocated sample slots (`HistoryBuf::count`).
    #[must_use]
    pub fn count(&self) -> usize {
        self.times.len()
    }

    /// Returns sample timestamps (for retail overflow diagnostic formatting).
    #[must_use]
    pub fn times(&self) -> &[f32] {
        &self.times
    }

    /// Returns raw 32-bit sample words (for retail overflow diagnostic formatting).
    #[must_use]
    pub fn values(&self) -> &[u32] {
        &self.values
    }

    /// Fills all slots with `(time_bits, value_bits)` (`Arrays_Fill`).
    pub fn fill(&mut self, time_bits: u32, value_bits: u32) {
        let t = f32::from_bits(time_bits);
        self.times.fill(t);
        self.values.fill(value_bits);
    }

    /// Records `value_bits` at `now = game_time as f32` (`History_Record`).
    ///
    /// Returns `true` when stored (matching-time slot, first expired slot `times[i] < now - span`,
    /// or oldest slot `times[i] < now`), or `false` on overflow (no slot older than `now`).
    pub fn record(&mut self, game_time: f64, value_bits: u32) -> bool {
        let now = game_time as f32;
        let old = (f64::from(now) - f64::from(self.span)) as f32;
        let mut best = now;
        let mut best_idx: Option<usize> = None;

        for i in 0..self.times.len() {
            let ti = self.times[i];
            if now == ti {
                self.values[i] = value_bits;
                return true;
            }
            if old > ti {
                self.times[i] = now;
                self.values[i] = value_bits;
                return true;
            }
            if best > ti {
                best = ti;
                best_idx = Some(i);
            }
        }
        if let Some(bi) = best_idx {
            self.times[bi] = now;
            self.values[bi] = value_bits;
            return true;
        }
        false
    }

    /// Evaluates the window-weighted mean of recorded float samples (`Filter_Value`).
    #[must_use]
    pub fn filter_value(&self, game_time: f64) -> f32 {
        let now = game_time as f32;
        let mut acc = 0.0_f32;
        let mut wsum = 0.0_f32;
        let mut cnt = 0_u32;

        for i in 0..self.times.len() {
            let x = (self.times[i] - now) * self.inv_span;
            if !window_in_support(x) {
                continue;
            }
            let w = eval_window(self.primary, x) as f32;
            let val = f32::from_bits(self.values[i]);
            if let Some(blend_win) = self.blend {
                let b = eval_window(blend_win, x) as f32;
                acc = (((1.0_f64 - f64::from(b)) * f64::from(self.default_val)
                    + f64::from(b) * f64::from(val))
                    * f64::from(w)
                    + f64::from(acc)) as f32;
            } else {
                acc += w * val;
            }
            wsum += w;
            cnt += 1;
        }
        if cnt != 0 { acc / wsum } else { 0.0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_match_support_and_exact_cosine_pi() {
        assert_eq!(eval_window(FilterWindow::Box, -1.0), 0.0);
        assert_eq!(eval_window(FilterWindow::Box, 0.0), 1.0);
        assert_eq!(eval_window(FilterWindow::Box, 0.000999), 1.0);
        assert_eq!(eval_window(FilterWindow::Box, 0.001), 0.0); // 0.001_f32 > 0.001_f64
        assert_eq!(eval_window(FilterWindow::Box, 0.002), 0.0);
        assert_eq!(eval_window(FilterWindow::Box, f32::NAN), 0.0);

        assert!((eval_window(FilterWindow::Ramp, -0.25) - 0.75).abs() < 1e-12);
        assert!((eval_window(FilterWindow::Parabola, -0.5) - 0.75).abs() < 1e-12);
        assert!((eval_window(FilterWindow::Root, -0.25) - 0.5).abs() < 1e-12);

        let x = -0.3_f32;
        let expected_cos = ((f64::from(x) * WIN_COS_PI).cos() + 1.0) * 0.5;
        assert_eq!(
            eval_window(FilterWindow::Cosine, x).to_bits(),
            expected_cos.to_bits()
        );
    }

    #[test]
    fn history_new_validation_and_zero_slot_filter() {
        assert!(HistoryFilter::new(FilterWindow::Ramp, 0.0, None, 0).is_none());
        assert!(HistoryFilter::new(FilterWindow::Ramp, -0.5, None, 0).is_none());
        assert!(HistoryFilter::new(FilterWindow::Ramp, f32::NAN, None, 0).is_none());
        assert!(HistoryFilter::new(FilterWindow::Ramp, f32::INFINITY, None, 0).is_none());
        assert!(HistoryFilter::new(FilterWindow::Ramp, 1000.1, None, 0).is_none());

        // 0 < length < 0.03 yields valid 0-slot filter
        let mut empty = HistoryFilter::new(FilterWindow::Ramp, 0.01, None, 0).unwrap();
        assert_eq!(empty.count(), 0);
        empty.fill(0, 0);
        assert!(!empty.record(1.0, 1.0_f32.to_bits()));
        assert_eq!(empty.filter_value(1.0), 0.0);
    }

    #[test]
    fn history_record_overwrite_expired_oldest_overflow_and_filter() {
        // length = 0.1 -> count = trunc(0.1 / 0.03) = 3 slots
        let mut h = HistoryFilter::new(
            FilterWindow::Ramp,
            0.1,
            Some(FilterWindow::Ramp),
            2.0_f32.to_bits(),
        )
        .unwrap();
        assert_eq!(h.count(), 3);
        h.fill((-1.0e10_f32).to_bits(), 0);

        // Fill all 3 expired slots
        assert!(h.record(10.00, 4.0_f32.to_bits()));
        assert!(h.record(10.02, 6.0_f32.to_bits()));
        assert!(h.record(10.04, 8.0_f32.to_bits()));

        // Same timestamp overwrites value in place
        assert!(h.record(10.04, 10.0_f32.to_bits()));
        assert_eq!(h.values()[2], 10.0_f32.to_bits());

        // Non-expired slots: replaces oldest (10.00 at index 0)
        assert!(h.record(10.06, 12.0_f32.to_bits()));
        assert_eq!(h.times()[0], 10.06_f32);

        // Dual-window filtered value is finite and lies between default_val (2) and max sample (12)
        let fv = h.filter_value(10.06);
        assert!(fv.is_finite() && fv > 2.0 && fv <= 12.0);

        // Overflow: all timestamps > now -> returns false without panicking
        assert!(!h.record(9.0, 1.0_f32.to_bits()));

        // Single-window filter
        let mut s = HistoryFilter::new(FilterWindow::Parabola, 0.1, None, 0).unwrap();
        s.fill((-1.0e10_f32).to_bits(), 0);
        assert!(s.record(5.0, 20.0_f32.to_bits()));
        assert!((s.filter_value(5.0) - 20.0).abs() < 1e-5);
    }
}
