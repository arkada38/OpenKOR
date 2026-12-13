//! Degree-indexed lookup trigonometry matching retail `MarineAngle_Sine` / `MarineAngle_Cosine`.
//!
//! Retail initializes the two 360-entry degree tables in swapped roles:
//! `Tables_InitCos` fills `sine_lookup` (`g_mc_sine`) with `cos(i°)` and
//! `Tables_InitSin` fills `cosine_lookup` (`g_mc_cosine`) with `sin(i°)`.
//! Both lookups and their sign conventions are preserved verbatim.

use crate::config::MARINE_PI_APPROX;
use crate::lt_or_unordered;

/// Retail inverse of `180` (`1.0 / 180.0` as `f32`), used in `Tables_InitSin`/`Tables_InitCos`.
const INV_180_F32: f32 = 0.005_555_555_7_f32;

/// Retail radian-to-degree scale (`180.0 / 3.1415999f`, initialized by `GspInit_60b9b0`).
#[allow(clippy::approx_constant)]
pub const DEFAULT_RAD_TO_DEG: f32 = (180.0_f64 / MARINE_PI_APPROX as f64) as f32;

/// Borrowed view of the 360-entry marine degree lookup tables.
#[derive(Debug, Clone, Copy)]
pub struct MarineTrigTable<'a> {
    /// Table indexed by [`Self::angle_sine`] (populated with `cos(i°)` in retail).
    pub sine_lookup: &'a [f32; 360],
    /// Table indexed by [`Self::angle_cosine`] (populated with `sin(i°)` in retail).
    pub cosine_lookup: &'a [f32; 360],
    /// Radians-to-degrees scale factor (`g_mc_724960`).
    pub rad_to_deg: f32,
}

impl MarineTrigTable<'_> {
    /// Odd-symmetric lookup matching retail `MarineAngle_Sine`.
    ///
    /// Never panics on `NaN`, infinities, or huge angles.
    #[must_use]
    pub fn angle_sine(&self, angle: f32) -> f64 {
        let negative = lt_or_unordered(angle, 0.0_f32);
        let raw_idx = (f64::from(self.rad_to_deg) * f64::from(angle)) as i64 as u32;
        let idx = if negative {
            0_u32.wrapping_sub(raw_idx)
        } else {
            raw_idx
        };
        let value = f64::from(self.sine_lookup[(idx % 360) as usize]);
        if negative { -value } else { value }
    }

    /// Even-symmetric lookup matching retail `MarineAngle_Cosine`.
    ///
    /// Never panics on `NaN`, infinities, or huge angles.
    #[must_use]
    pub fn angle_cosine(&self, angle: f32) -> f64 {
        let mut value = f64::from(angle);
        if lt_or_unordered(value, 0.0_f64) {
            value = -value;
        }
        let idx = (f64::from(self.rad_to_deg) * value) as i64 as u32;
        f64::from(self.cosine_lookup[(idx % 360) as usize])
    }
}

/// Owned 360-entry degree tables reproducing retail `Tables_InitAll()` + `GspInit_60b9b0()`.
#[derive(Debug, Clone)]
pub struct OwnedMarineTrigTable {
    pub sine_lookup: [f32; 360],
    pub cosine_lookup: [f32; 360],
    pub rad_to_deg: f32,
}

impl OwnedMarineTrigTable {
    /// Builds the default retail tables (`sine_lookup[i] = cos(i°)`, `cosine_lookup[i] = sin(i°)`).
    #[must_use]
    pub fn build_default() -> Self {
        let mut sine_lookup = [0.0_f32; 360];
        let mut cosine_lookup = [0.0_f32; 360];
        for i in 0..360_u32 {
            let rad = f64::from(i) * f64::from(MARINE_PI_APPROX) * f64::from(INV_180_F32);
            sine_lookup[i as usize] = rad.cos() as f32;
            cosine_lookup[i as usize] = rad.sin() as f32;
        }
        Self {
            sine_lookup,
            cosine_lookup,
            rad_to_deg: DEFAULT_RAD_TO_DEG,
        }
    }

    /// Borrows this owned table as a [`MarineTrigTable`].
    #[must_use]
    pub const fn as_ref(&self) -> MarineTrigTable<'_> {
        MarineTrigTable {
            sine_lookup: &self.sine_lookup,
            cosine_lookup: &self.cosine_lookup,
            rad_to_deg: self.rad_to_deg,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_table_preserves_retail_swapped_roles() {
        let owned = OwnedMarineTrigTable::build_default();
        let t = owned.as_ref();
        // angle_sine(0) reads sine_lookup[0] == cos(0°) == 1.0
        assert_eq!(t.angle_sine(0.0), 1.0);
        // -0.0 >= 0.0 is true in IEEE-754 -> non-negative branch -> +1.0
        assert_eq!(t.angle_sine(-0.0), 1.0);
        // angle_cosine(0) reads cosine_lookup[0] == sin(0°) == 0.0
        assert_eq!(t.angle_cosine(0.0), 0.0);
        // Negative angle flips sign in angle_sine, stays positive in angle_cosine
        let half_rad = 0.5_f32;
        assert_eq!(t.angle_sine(-half_rad), -t.angle_sine(half_rad));
        assert_eq!(t.angle_cosine(-half_rad), t.angle_cosine(half_rad));
        // 90° wrap: cos(90°) ~ 0, sin(90°) ~ 1
        let deg90 = core::f32::consts::FRAC_PI_2;
        assert!(t.angle_sine(deg90).abs() < 0.02);
        assert!((t.angle_cosine(deg90) - 1.0).abs() < 0.02);
    }

    #[test]
    fn extreme_and_nan_angles_never_panic() {
        let owned = OwnedMarineTrigTable::build_default();
        let t = owned.as_ref();
        for angle in [
            f32::NAN,
            -f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
            -1e20_f32,
            1e20_f32,
        ] {
            let s = t.angle_sine(angle);
            let c = t.angle_cosine(angle);
            assert!(s.is_finite());
            assert!(c.is_finite());
        }
    }
}
