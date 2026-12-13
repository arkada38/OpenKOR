//! Retail terrain grid configuration defaults and `TGridMesh_Build` parameter math.

const LIMIT_ANGLE1_RAD: f64 = 1.0471975803375244;
const LIMIT_ANGLE2_RAD: f64 = 0.7853981852531433;
const VIEW_MOVE_DEG_TO_RAD: f32 = f32::from_bits(0x3c8e_fa35); // 0.01745329238474369f
const VIEW_MOVE_ANGLE_DEG: f32 = 45.0_f32;
const BUILD_CELL_SCALE: f32 = 0.001_f32; // 0x3a83126f == 0.0010000000474974513f

/// Retail terrain grid configuration (`TerrainGridConfig`, `Grid61c0f0_Construct`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerrainGridConfig {
    pub cell_size_x: f32,
    pub cell_size_y: f32,
    pub cos_limit1: f32,
    pub cos_limit2: f32,
    pub angle1: f32,
    pub angle2: f32,
    pub deepest_level: i32,
    pub unk28: i32,
    pub level32: i32,
    pub max_dist: i32,
}

impl TerrainGridConfig {
    /// Returns exact retail startup defaults matching `Grid61c0f0_Construct`.
    #[inline]
    pub fn defaults() -> Self {
        Self {
            cell_size_x: 8.0,
            cell_size_y: 8.0,
            cos_limit1: LIMIT_ANGLE1_RAD.cos() as f32,
            cos_limit2: LIMIT_ANGLE2_RAD.cos() as f32,
            angle1: f32::from_bits(1_065_749_138),
            angle2: f32::from_bits(1_061_752_795),
            deepest_level: 12,
            unk28: 12,
            level32: 3000,
            max_dist: 3000,
        }
    }
}

impl Default for TerrainGridConfig {
    #[inline]
    fn default() -> Self {
        Self::defaults()
    }
}

/// Retail cosine threshold used by `TerrainView_Move` (`TerInit_614260`: `cos(45°)`).
#[inline]
pub fn view_move_cos_limit_45() -> f32 {
    ((VIEW_MOVE_DEG_TO_RAD as f64) * (VIEW_MOVE_ANGLE_DEG as f64)).cos() as f32
}

/// Pure grid dimensions, scales, and world bounds computed at the top of `TGridMesh_Build`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridBuildParams {
    pub nx: u32,
    pub ny: u32,
    pub cells: u32,
    pub verts: u32,
    pub grid_nx: u32,
    pub grid_ny: u32,
    pub origin_x: f32,
    pub max_x: f32,
    pub origin_y: f32,
    pub max_y: f32,
    pub scale_x: f32,
    pub scale_y: f32,
    pub half_cell_x: f32,
    pub half_cell_y: f32,
    pub step_x: f32,
    pub step_y: f32,
}

impl GridBuildParams {
    /// Computes retail grid dimensions, scales, and bounds for a terrain of size
    /// `(size_x, size_y)` centered at `pos = [cx, cy]`.
    pub fn compute(pos: [f32; 2], size_x: f32, size_y: f32) -> Self {
        let nx = ((size_x as f64) * (BUILD_CELL_SCALE as f64)) as i32 as u32;
        let ny = ((size_y as f64) * (BUILD_CELL_SCALE as f64)) as i32 as u32;
        let cells = ny.wrapping_mul(nx);
        let verts = ny.wrapping_add(1).wrapping_mul(nx.wrapping_add(1));
        let grid_nx = nx << 8;
        let grid_ny = ny << 8;

        let sx = ((size_x as f64) / (grid_nx as f64)) as f32;
        let sy = (size_y as f64) / (grid_ny as f64);
        let hx = (size_x as f64) * 0.5_f64;
        let hy = (size_y as f64) * 0.5_f64;

        let origin_x = ((pos[0] as f64) - hx) as f32;
        let max_x = (hx + (pos[0] as f64)) as f32;
        let max_y = (hy + (pos[1] as f64)) as f32;
        let origin_y = ((pos[1] as f64) - hy) as f32;

        Self {
            nx,
            ny,
            cells,
            verts,
            grid_nx,
            grid_ny,
            origin_x,
            max_x,
            origin_y,
            max_y,
            scale_x: sx,
            scale_y: sy as f32,
            half_cell_x: ((sx as f64) * 0.5_f64) as f32,
            half_cell_y: (sy * 0.5_f64) as f32,
            step_x: 24.0,
            step_y: 24.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retail_grid_config_defaults_match_exact_bits() {
        let cfg = TerrainGridConfig::defaults();
        assert_eq!(cfg.cell_size_x, 8.0);
        assert_eq!(cfg.cell_size_y, 8.0);
        assert_eq!(cfg.angle1.to_bits(), 1_065_749_138);
        assert_eq!(cfg.angle2.to_bits(), 1_061_752_795);
        assert!((cfg.cos_limit1 - 0.5).abs() < 1e-6);
        assert!((cfg.cos_limit2 - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        assert_eq!(cfg.deepest_level, 12);
        assert_eq!(cfg.unk28, 12);
        assert_eq!(cfg.level32, 3000);
        assert_eq!(cfg.max_dist, 3000);
        assert!((view_move_cos_limit_45() - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    }

    #[test]
    fn grid_build_params_computes_retail_scales_and_bounds() {
        let p = GridBuildParams::compute([100.0, -200.0], 3000.0, 3000.0);
        assert_eq!(p.nx, 3);
        assert_eq!(p.ny, 3);
        assert_eq!(p.cells, 9);
        assert_eq!(p.verts, 16);
        assert_eq!(p.grid_nx, 768);
        assert_eq!(p.grid_ny, 768);
        assert_eq!(p.origin_x, -1400.0);
        assert_eq!(p.max_x, 1600.0);
        assert_eq!(p.origin_y, -1700.0);
        assert_eq!(p.max_y, 1300.0);
        assert!((p.scale_x - (3000.0_f64 / 768.0) as f32).abs() == 0.0);
        assert!((p.scale_y - (3000.0_f64 / 768.0) as f32).abs() == 0.0);
        assert_eq!(p.half_cell_x, ((p.scale_x as f64) * 0.5) as f32);
        assert_eq!(p.half_cell_y, ((3000.0_f64 / 768.0) * 0.5) as f32);
        assert_eq!(p.step_x, 24.0);
        assert_eq!(p.step_y, 24.0);
    }
}
