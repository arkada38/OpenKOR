#![forbid(unsafe_code)]

//! Pure-Rust headless water/waves subsystem (`src/marine/`).
//!
//! Implements refinement priority metrics, wave vertex generation, foam burst
//! emission, degree-lookup trigonometry, camera tracking, random direction
//! noise generation, initial checkerboard grid topology, and boundary trimming
//! without OS, GPU, or unsafe pointer dependencies.

pub mod config;
pub mod grid;
pub mod matrix;
pub mod motion;
pub mod particles;
pub mod refinement;
pub mod task;
pub mod transition;
pub mod trig;
pub mod vertices;

use openkor_math::{Vec3, safe_sqrt};
pub(crate) use openkor_math::{eq_or_unordered, le_or_unordered, lt_or_unordered};

/// Normalizes `v` by dividing each component by its `f32`-rounded Euclidean
/// length without a `< 1e-5` zero-clamp, matching C++ `Vec3_DivBy`.
#[inline]
pub(crate) fn vec3_div_by_length(v: Vec3) -> Vec3 {
    let len = safe_sqrt(v.length_sq()) as f32;
    let d = f64::from(len);
    Vec3::new(
        (f64::from(v.x) / d) as f32,
        (f64::from(v.y) / d) as f32,
        (f64::from(v.z) / d) as f32,
    )
}
