//! Marine subsystem startup constants, identity matrix, and default work limits.

use openkor_math::Vec3;

/// Retail single-precision pi approximation (`3.1415998935699463f`).
#[allow(clippy::approx_constant)]
pub const MARINE_PI_APPROX: f32 = 3.141_6_f32;

/// Retail `2 * pi` derived from [`MARINE_PI_APPROX`].
pub const MARINE_TWO_PI: f32 = (MARINE_PI_APPROX as f64 + MARINE_PI_APPROX as f64) as f32;

/// Default work-budget and mesh-refinement configuration (`g_mi_725e28`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarineConfig {
    pub refinement_limit: u32,
    pub max_nodes: u32,
    pub particles_enabled: u32,
    pub max_depth_extra: u32,
    pub particle_capacity: u32,
    pub sub_limit: u32,
    pub pool_aux: u32,
    pub particle_vertices: u32,
    pub depth_limit: u32,
    pub trim_limit: u32,
    pub grid_width: u32,
    pub grid_height: u32,
    pub work_budget: i32,
    pub fov_angle: f32,
    pub fov_cos_threshold: f32,
}

impl MarineConfig {
    /// Computes the retail default marine work limits and FOV cosine threshold.
    #[must_use]
    pub fn default_limits() -> Self {
        let angle = f64::from(MARINE_PI_APPROX) * 0.25_f64;
        Self {
            refinement_limit: 10,
            max_nodes: 500,
            particles_enabled: 1,
            max_depth_extra: 8,
            particle_capacity: 50,
            sub_limit: 25,
            pool_aux: 50,
            particle_vertices: 120,
            depth_limit: 10,
            trim_limit: 11,
            grid_width: 11,
            grid_height: 1500,
            work_budget: 1500,
            fov_angle: angle as f32,
            fov_cos_threshold: angle.cos() as f32,
        }
    }
}

/// Shared startup vectors, matrix, and scale defaults initialized at engine boot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarineStartupDefaults {
    pub flat_normal: Vec3,
    pub default_normal: Vec3,
    pub motion_offset: Vec3,
    pub restore_matrix: [f32; 16],
    pub two_pi: f32,
}

impl MarineStartupDefaults {
    /// Returns the retail startup defaults for externally visible marine globals.
    #[must_use]
    pub const fn retail() -> Self {
        Self {
            flat_normal: Vec3::AXIS_Z,
            default_normal: Vec3::AXIS_Z,
            motion_offset: Vec3::new(0.0, 8.0, 0.0),
            restore_matrix: mat4_identity(),
            two_pi: MARINE_TWO_PI,
        }
    }
}

/// Returns a 4×4 single-precision identity matrix (`MarineInit_Identity`).
#[must_use]
pub const fn mat4_identity() -> [f32; 16] {
    [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_matrix_matches_retail_bits() {
        let id = mat4_identity();
        for (i, &v) in id.iter().enumerate() {
            let expected = if i % 5 == 0 { 0x3f80_0000_u32 } else { 0 };
            assert_eq!(v.to_bits(), expected, "slot {i}");
        }
    }

    #[test]
    fn default_limits_match_retail_values() {
        let cfg = MarineConfig::default_limits();
        assert_eq!(
            [
                cfg.refinement_limit,
                cfg.max_nodes,
                cfg.particles_enabled,
                cfg.max_depth_extra,
                cfg.particle_capacity,
                cfg.sub_limit,
                cfg.pool_aux,
                cfg.particle_vertices,
                cfg.depth_limit,
                cfg.trim_limit,
                cfg.grid_width,
                cfg.grid_height,
            ],
            [10, 500, 1, 8, 50, 25, 50, 120, 10, 11, 11, 1500]
        );
        assert_eq!(cfg.work_budget, 1500);
        let expected_angle = f64::from(MARINE_PI_APPROX) * 0.25;
        assert_eq!(cfg.fov_angle.to_bits(), (expected_angle as f32).to_bits());
        assert_eq!(
            cfg.fov_cos_threshold.to_bits(),
            (expected_angle.cos() as f32).to_bits()
        );
    }

    #[test]
    fn startup_defaults_match_retail() {
        let defs = MarineStartupDefaults::retail();
        assert_eq!(defs.flat_normal, Vec3::new(0.0, 0.0, 1.0));
        assert_eq!(defs.default_normal, Vec3::new(0.0, 0.0, 1.0));
        assert_eq!(defs.motion_offset, Vec3::new(0.0, 8.0, 0.0));
        assert_eq!(defs.restore_matrix, mat4_identity());
        assert_eq!(
            defs.two_pi.to_bits(),
            ((f64::from(MARINE_PI_APPROX) + f64::from(MARINE_PI_APPROX)) as f32).to_bits()
        );
    }
}
