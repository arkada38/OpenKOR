#![forbid(unsafe_code)]

//! Pure-Rust headless world domain crate for `OpenKOR`.
//!
//! Owns typed world handles, the deterministic 300-slot object ID pool,
//! moving-item rigid-body/frame kinematics, and the weather simulation engine
//! with zero OS, GPU, audio, or FFI dependencies.

pub mod ai_driver;
pub mod cab;
pub mod catalog;
pub mod copter;
pub mod decals;
pub mod fleet;
pub mod history;
pub mod host;
pub mod ids;
pub mod mod_vehicles;
pub mod moving_bodies;
pub mod moving_items;
pub mod mp_sync;
pub mod native_host;
pub mod native_scene;
pub mod object_ids;
pub mod pl1_save;
pub mod player_view;
pub mod resource_table;
pub mod scenario_runner;
pub mod scenery;
pub mod sparks;
pub mod startup;
pub mod tch;
pub mod tr_replay;
pub mod truck_world;
pub mod ui_hooks;
pub mod vehicle;
pub mod weather;
pub mod world_math;

pub use openkor_physics::collision_solver::CollisionSolverMode;

use openkor_math::Vec3;

#[inline]
pub(crate) const fn v3(a: [f32; 3]) -> Vec3 {
    Vec3::new(a[0], a[1], a[2])
}

#[inline]
pub(crate) const fn arr3(v: Vec3) -> [f32; 3] {
    [v.x, v.y, v.z]
}

pub(crate) use openkor_math::{ge_or_unordered, gt_or_unordered, le_or_unordered, lt_or_unordered};
