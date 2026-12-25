#![forbid(unsafe_code)]

//! Pure-Rust headless vehicle physics and drivetrain domain crate for `OpenKOR`.
//!
//! All simulation math uses standard IEEE-754 `f32`/`f64` arithmetic together
//! with [`openkor_math::safe_sqrt`] and [`openkor_math::safe_acos`], with zero OS,
//! GPU, audio, or FFI dependencies.

pub mod ai_driver;
pub mod cab_dynamics;
pub mod chassis_step;
pub mod collision_solver;
pub mod copter;
pub mod copter_controller;
pub mod drivetrain;
pub mod ground_placement;
pub mod hitch;
pub mod vehicle_engine;
pub mod vehicle_physics;
pub mod vehicle_setup;
pub mod vehicle_state;

pub(crate) use openkor_math::{
    eq_or_unordered, ge_or_unordered, gt_or_unordered, le_or_unordered, lt_or_unordered,
};
