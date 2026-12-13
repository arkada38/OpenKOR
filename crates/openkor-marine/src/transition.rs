//! Vertex geometry interpolation and terrain/water morph transition helpers
//! (`MarineGeometry_Interpolate`, `MarineTransition_Create`/`Advance`).

use openkor_math::safe_sqrt;

/// Quiets an IEEE-754 single-precision signaling NaN by setting quiet bit 22,
/// matching x87 `FLD`/`FSTP` deterministically under `--release` optimizations.
#[inline]
#[must_use]
pub const fn quiet_snan_f32_bits(bits: u32) -> u32 {
    if (bits & 0x7f80_0000) == 0x7f80_0000 && (bits & 0x007f_ffff) != 0 {
        bits | 0x0040_0000
    } else {
        bits
    }
}

/// Interpolates a 10-word vertex record from `source` to `target` at `fraction`
/// (`MarineGeometry_Interpolate`).
///
/// Preserves VC6 x87 rounding: `dx` stays in `f64` while `dy`/`dz` and scaled
/// `sy`/`sz` round through `f32`, the normal `[3..6]` divides by
/// `safe_sqrt((z*z + y*y) + x*x) as f32`, and words `[6..10]` copy from `target`
/// with signaling NaNs quieted via [`quiet_snan_f32_bits`].
#[must_use]
pub fn interpolate_vertex(source: &[u32; 10], target: &[u32; 10], fraction: f32) -> [u32; 10] {
    let a = [
        f32::from_bits(source[0]),
        f32::from_bits(source[1]),
        f32::from_bits(source[2]),
        f32::from_bits(source[3]),
        f32::from_bits(source[4]),
        f32::from_bits(source[5]),
    ];
    let b = [
        f32::from_bits(target[0]),
        f32::from_bits(target[1]),
        f32::from_bits(target[2]),
        f32::from_bits(target[3]),
        f32::from_bits(target[4]),
        f32::from_bits(target[5]),
    ];
    let frac = f64::from(fraction);

    let ndx = f64::from(b[3]) - f64::from(a[3]);
    let ndy = (f64::from(b[4]) - f64::from(a[4])) as f32;
    let ndz = (f64::from(b[5]) - f64::from(a[5])) as f32;
    let nx = ndx * frac + f64::from(a[3]);
    let nsy = (f64::from(ndy) * frac) as f32;
    let nsz = (f64::from(ndz) * frac) as f32;
    let ny = f64::from(nsy) + f64::from(a[4]);
    let nz = f64::from(nsz) + f64::from(a[5]);
    let length = safe_sqrt((nz * nz + ny * ny) + nx * nx) as f32;
    let len_f64 = f64::from(length);

    let pdx = f64::from(b[0]) - f64::from(a[0]);
    let pdy = (f64::from(b[1]) - f64::from(a[1])) as f32;
    let pdz = (f64::from(b[2]) - f64::from(a[2])) as f32;
    let psy = (f64::from(pdy) * frac) as f32;
    let psz = (f64::from(pdz) * frac) as f32;

    [
        ((pdx * frac + f64::from(a[0])) as f32).to_bits(),
        ((f64::from(psy) + f64::from(a[1])) as f32).to_bits(),
        ((f64::from(psz) + f64::from(a[2])) as f32).to_bits(),
        ((nx / len_f64) as f32).to_bits(),
        ((ny / len_f64) as f32).to_bits(),
        ((nz / len_f64) as f32).to_bits(),
        quiet_snan_f32_bits(target[6]),
        quiet_snan_f32_bits(target[7]),
        quiet_snan_f32_bits(target[8]),
        quiet_snan_f32_bits(target[9]),
    ]
}

/// Returns `(duration_ms, copy_snapshot_uvs)` for a transition type
/// (`MarineTransition_Create`).
#[inline]
#[must_use]
pub const fn transition_spec(transition_type: u32) -> (u32, bool) {
    if transition_type < 9 {
        (5, false)
    } else if transition_type < 11 {
        (100, true)
    } else {
        (250, true)
    }
}

/// Advances a vertex transition at `now` (`MarineTransition_Advance`).
///
/// Note on legacy C++ `MarineTransition` field names: C++ stores `target` in
/// `fromVert` (+20) and `source` in `toVert` (+60). Here `source` and `target`
/// follow their mathematical roles (`source -> target`).
///
/// Returns `(completed, out_vertex_words)`. Preserves signed `start_time`
/// subtraction (`f64::from(now) - f64::from(start_time as i32)`) and strict
/// `elapsed > duration` completion (`elapsed == duration` interpolates at `1.0`).
#[must_use]
pub fn advance_transition(
    start_time: u32,
    duration: u32,
    now: u32,
    source: &[u32; 10],
    target: &[u32; 10],
) -> (bool, [u32; 10]) {
    let elapsed = f64::from(now) - f64::from(start_time as i32);
    let dur = f64::from(duration);
    if elapsed > dur {
        (true, *target)
    } else {
        let factor = (elapsed / dur) as f32;
        (false, interpolate_vertex(source, target, factor))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack(vals: [f32; 10]) -> [u32; 10] {
        vals.map(f32::to_bits)
    }

    #[test]
    fn transition_spec_thresholds() {
        assert_eq!(transition_spec(0), (5, false));
        assert_eq!(transition_spec(8), (5, false));
        assert_eq!(transition_spec(9), (100, true));
        assert_eq!(transition_spec(10), (100, true));
        assert_eq!(transition_spec(11), (250, true));
        assert_eq!(transition_spec(99), (250, true));
    }

    #[test]
    fn interpolate_vertex_normalizes_and_quiets_snan() {
        let src = pack([0.0, 10.0, 20.0, 1.0, 0.0, 0.0, 0.1, 0.2, 0.3, 0.4]);
        let mut dst = pack([10.0, 30.0, 40.0, 0.0, 1.0, 0.0, 0.5, 0.6, 0.7, 0.8]);
        // Inject signaling NaN (bit 22 == 0, non-zero payload) into dst[6] and +inf into dst[7]
        dst[6] = 0x7f80_0001;
        dst[7] = 0x7f80_0000;
        let mid = interpolate_vertex(&src, &dst, 0.5);
        assert_eq!(f32::from_bits(mid[0]), 5.0);
        assert_eq!(f32::from_bits(mid[1]), 20.0);
        assert_eq!(f32::from_bits(mid[2]), 30.0);
        let inv_sqrt2 = core::f32::consts::FRAC_1_SQRT_2;
        assert!((f32::from_bits(mid[3]) - inv_sqrt2).abs() < 1e-6);
        assert!((f32::from_bits(mid[4]) - inv_sqrt2).abs() < 1e-6);
        assert_eq!(f32::from_bits(mid[5]), 0.0);
        // sNaN becomes qNaN (bit 22 set); +inf stays untouched
        assert_eq!(mid[6], 0x7fc0_0001);
        assert_eq!(mid[7], 0x7f80_0000);
        assert_eq!(mid[8], dst[8]);
        assert_eq!(mid[9], dst[9]);
    }

    #[test]
    fn advance_transition_boundaries_and_signed_start_time() {
        let src = pack([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        let dst = pack([10.0, 20.0, 30.0, 0.0, 0.0, 1.0, 1.0, 2.0, 3.0, 4.0]);

        // Strict `>` completion: elapsed == duration still interpolates and returns false!
        let (done_eq, v_eq) = advance_transition(100, 50, 150, &src, &dst);
        assert!(!done_eq);
        assert_eq!(f32::from_bits(v_eq[0]), 10.0);

        // elapsed > duration completes and copies target verbatim
        let (done_gt, v_gt) = advance_transition(100, 50, 151, &src, &dst);
        assert!(done_gt);
        assert_eq!(v_gt, dst);

        // Signed start_time (e.g. 0xffff_fff0 = -16): now=0 gives elapsed = +16 > 5 -> completed!
        let (done_signed, _) = advance_transition(0xffff_fff0, 5, 0, &src, &dst);
        assert!(done_signed);

        // duration == 0, elapsed == 0 -> not completed, factor = NaN
        let (done_zero, v_zero) = advance_transition(100, 0, 100, &src, &dst);
        assert!(!done_zero);
        assert!(f32::from_bits(v_zero[0]).is_nan());
    }
}
