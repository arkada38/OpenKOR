//! 4×4 single-precision marine transform matrices (`src/marine/marine_core.cpp`).

use crate::config::mat4_identity;

const ONE_BITS: u32 = 0x3f80_0000;

/// Returns a 4×4 zero matrix (`MarineMatrix_Zero`).
#[inline]
#[must_use]
pub const fn mat4_zero() -> [f32; 16] {
    [0.0; 16]
}

/// Builds a 4×4 Z-axis rotation matrix (`MarineMatrix_RotateZ`).
///
/// Preserves the retail sign layout (`m[0] = cos`, `m[1] = -sin`, `m[4] = sin`, `m[5] = cos`),
/// including `-0.0f` at `m[1]` when `angle == 0.0`.
#[must_use]
pub fn mat4_rotate_z(angle: f32) -> [f32; 16] {
    let rad = f64::from(angle);
    let cosine = rad.cos() as f32;
    let sine = rad.sin() as f32;
    let mut m = mat4_identity();
    m[0] = cosine;
    m[1] = -sine;
    m[4] = sine;
    m[5] = cosine;
    m
}

/// Builds a 4×4 translation matrix from raw `u32` bit patterns (`MarineMatrix_Translate`).
///
/// Preserves exact bit patterns (including `-0.0` or NaN payloads) in slots 12..15.
#[inline]
#[must_use]
pub const fn mat4_translate_bits(x_bits: u32, y_bits: u32, z_bits: u32) -> [u32; 16] {
    [
        ONE_BITS, 0, 0, 0, //
        0, ONE_BITS, 0, 0, //
        0, 0, ONE_BITS, 0, //
        x_bits, y_bits, z_bits, ONE_BITS,
    ]
}

/// Multiplies two 4×4 matrices matching retail `MarineMatrix_Multiply(out, right, left)`.
///
/// Note the retail argument order (`right` first, `left` second) and accumulation
/// `sum = right[k*4 + col] * left[row*4 + k] + sum` in `f64`.
#[must_use]
pub fn mat4_mul(right: &[f32; 16], left: &[f32; 16]) -> [f32; 16] {
    let mut out = [0.0_f32; 16];
    for row in 0..4_usize {
        for col in 0..4_usize {
            let mut sum = 0.0_f64;
            for k in 0..4_usize {
                sum += f64::from(right[k * 4 + col]) * f64::from(left[row * 4 + k]);
            }
            out[row * 4 + col] = sum as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotate_z_and_translate_bits_preserve_signs_and_payloads() {
        assert_eq!(mat4_zero(), [0.0; 16]);
        let r0 = mat4_rotate_z(0.0);
        assert_eq!(r0[0], 1.0);
        assert_eq!(r0[1].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(r0[4].to_bits(), 0.0_f32.to_bits());
        assert_eq!(r0[5], 1.0);

        let t = mat4_translate_bits(0x8000_0000, 0x4120_0000, 0x7fc0_1234);
        assert_eq!(t[0], ONE_BITS);
        assert_eq!(t[12], 0x8000_0000);
        assert_eq!(t[13], 0x4120_0000);
        assert_eq!(t[14], 0x7fc0_1234);
        assert_eq!(t[15], ONE_BITS);
    }

    #[test]
    fn mat4_mul_matches_retail_translation_times_rotation() {
        let trans =
            mat4_translate_bits(10.0_f32.to_bits(), (-20.0_f32).to_bits(), 5.0_f32.to_bits())
                .map(f32::from_bits);
        let rot = mat4_rotate_z(core::f32::consts::FRAC_PI_2);
        // Retail calls MarineMatrix_Multiply(out, translation, rotation) -> left=rot, right=trans
        let prod = mat4_mul(&trans, &rot);
        assert!(prod[0].abs() < 1e-6);
        assert!((prod[1] + 1.0).abs() < 1e-6);
        assert!((prod[4] - 1.0).abs() < 1e-6);
        assert!(prod[5].abs() < 1e-6);
        assert_eq!(prod[12], 10.0);
        assert_eq!(prod[13], -20.0);
        assert_eq!(prod[14], 5.0);
        assert_eq!(prod[15], 1.0);
    }
}
