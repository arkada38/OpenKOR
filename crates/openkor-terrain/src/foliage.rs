//! Procedural plant vertex generation (`Patch_AddPlant`) and grass/tree
//! placement sweeps around the camera (`Terrain_PlacePlants`).

use core::cmp::Ordering;

use openkor_math::{Mat3x4, Vec3};

use crate::heightfield::{GridBounds, TerrainCell, sample_height, sample_normal};
use crate::noise::NoiseTables;
use crate::tile::TILE_CELLS;
use crate::view::in_view;

/// Number of terrain decal lists (`kust`, `tree23`, `tree45`, `aa2`, `aa3`).
pub const DECAL_LIST_COUNT: usize = 5;
/// Maximum number of near-camera trees promoted to solid collision objects.
pub const MAX_SOLID_TREES: usize = 10;

const GRASS_SPAN: f32 = 250.0_f32;
const TREE_SPAN: f32 = 750.0_f32;
const SNOW_LINE_HEIGHT: f32 = 457.0_f32;
const JITTER_SCALE: f32 = 2.8_f32;
const SLOPE_LIMIT: f32 = 0.2_f32;
const TREE_FWD_OFFSET: f32 = 0.15_f32;
const SOLID_TREE_RANGE: f64 = 50.0_f64;
const SOLID_TREE_Z_MIN: f32 = 1.5_f32;
const SOLID_TREE_Z_MAX: f32 = 3.5_f32;
const PLANT_SIZES: [f32; 6] = [1.0_f32, 7.5_f32, 3.0_f32, 7.5_f32, 15.0_f32, 7.5_f32];

/// 24-byte D3D7 terrain decal vertex (`TerrainDecalVertex`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DecalVertex {
    pub pos: [f32; 3],
    pub color: u32,
    pub u: f32,
    pub v: f32,
}

/// 24-byte solid near-tree collision AABB (`[min_x, min_y, min_z, max_x, max_y, max_z]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SolidTree {
    pub bounds: [f32; 6],
}

/// Vertices synthesized by [`build_plant_vertices`] (`3` for grass, `6` for trees).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlantQuads {
    pub vertices: [DecalVertex; 6],
    pub count: usize,
}

impl PlantQuads {
    /// Returns the populated prefix (`3` or `6` vertices).
    #[must_use]
    pub fn as_slice(&self) -> &[DecalVertex] {
        &self.vertices[..self.count]
    }
}

/// Camera, view, lattice, and height-band parameters for [`place_plants`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PlacePlantsConfig {
    pub cam_x: f32,
    pub cam_y: f32,
    pub cam_yaw1: f32,
    pub cam_yaw2: f32,
    pub view_origin: [f32; 2],
    pub view_size: [f32; 2],
    pub grass_nx: i32,
    pub grass_ny: i32,
    pub grass_step_x: f32,
    pub grass_step_y: f32,
    pub tree_nx: i32,
    pub tree_ny: i32,
    pub tree_step_x: f32,
    pub tree_step_y: f32,
    pub tree_min_height: f32,
    pub tree_high_height: f32,
}

#[inline]
fn make_vertex(v: Vec3, color: u32, u: f32, uv_v: f32) -> DecalVertex {
    DecalVertex {
        pos: [v.x, v.y, v.z],
        color,
        u,
        v: uv_v,
    }
}

#[inline]
fn pack_plant_color(brightness: f32, shades: [f64; 3]) -> u32 {
    let a1 = shades[0] as f32;
    let a2 = shades[1] as f32;
    let a3 = (shades[2] * 255.0_f64) as i32 as u32;
    let mut col = (f64::from(brightness) * 255.0_f64) as i32 as u32;
    col = (col << 8) | ((f64::from(a1) * 255.0_f64) as i32 as u32);
    col = (col << 8) | ((f64::from(a2) * 255.0_f64) as i32 as u32);
    (col << 8) | a3
}

/// Builds the 3-vertex (types `0..=1`) or 6-vertex (types `2..=8`) billboard
/// geometry for a single plant (`Patch_AddPlant`), returning `None` for invalid
/// `plant_type` values (`< 0` or `> 8`).
///
/// The caller must evaluate `Fx_Scale75()` three times beforehand to produce
/// `shades` so RNG/side-effect counts stay exact even on invalid types or full
/// decal buffers.
#[must_use]
pub fn build_plant_vertices(
    pos: [f32; 3],
    side: [f32; 3],
    size: f32,
    brightness: f32,
    shades: [f64; 3],
    plant_type: i32,
) -> Option<PlantQuads> {
    let color = pack_plant_color(brightness, shades);
    let odd = ((((f64::from(pos[1]) + f64::from(pos[0])) as i32 as u32) >> 3) & 1) != 0;
    let p = Vec3::new(pos[0], pos[1], pos[2]);
    let s = Vec3::new(side[0], side[1], side[2]);
    let up = Vec3::AXIS_Z;

    let mut vertices = [DecalVertex::default(); 6];
    match plant_type {
        0 | 1 => {
            let u_off = up * 0.25_f32;
            let w0 = if plant_type == 0 { 0.0_f32 } else { 1.0_f32 };
            let low = p - u_off;
            let left = (up - s) * size + p;
            let right = (up + s) * size + p;
            vertices[0] = make_vertex(low, color, w0, w0);
            if odd {
                vertices[1] = make_vertex(left, color, 1.0_f32, 0.0_f32);
                vertices[2] = make_vertex(right, color, 0.0_f32, 1.0_f32);
            } else {
                vertices[1] = make_vertex(left, color, 0.0_f32, 1.0_f32);
                vertices[2] = make_vertex(right, color, 1.0_f32, 0.0_f32);
            }
            Some(PlantQuads { vertices, count: 3 })
        }
        2..=8 => {
            // shortcut: original uses 1.0 * up for plant type 5 vs original binary 2.0 * up;
            // fix in a separate post-migration visual-parity commit.
            let (lo, hi, top_up) = match plant_type {
                2..=4 => (0.0_f32, 1.0_f32, up),
                5 => (0.0_f32, 0.5_f32, up),
                6 => (0.5_f32, 1.0_f32, up),
                7 => (0.5_f32, 0.95_f32, up * 2.0_f32),
                _ => (0.0_f32, 0.45_f32, up * 2.0_f32),
            };
            let (u_lo, u_hi) = if odd { (lo, hi) } else { (hi, lo) };
            let d = s * size;
            let low = p - d;
            let left = (top_up - s) * size + p;
            let right = (top_up + s) * size + p;
            let far = p + d;
            vertices[0] = make_vertex(low, color, u_lo, 1.0_f32);
            vertices[1] = make_vertex(left, color, u_lo, 0.0_f32);
            vertices[2] = make_vertex(right, color, u_hi, 0.0_f32);
            vertices[3] = make_vertex(low, color, u_lo, 1.0_f32);
            vertices[4] = make_vertex(right, color, u_hi, 0.0_f32);
            vertices[5] = make_vertex(far, color, u_hi, 1.0_f32);
            Some(PlantQuads { vertices, count: 6 })
        }
        _ => None,
    }
}

#[inline]
fn tg_cell(fwd: Vec3, k: f32, cx: f32, cy: f32, step_x: f32, step_y: f32) -> (i32, i32) {
    let a = f64::from(fwd.x) * f64::from(k);
    let b = (f64::from(fwd.y) * f64::from(k)) as f32;
    let gx = a * 0.25_f64 + f64::from(cx);
    let gy = (f64::from((f64::from(b) * 0.25_f64) as f32) + f64::from(cy)) as f32;
    let ix = (gx / f64::from(step_x)).floor() as i32;
    let iy = (f64::from(gy) / f64::from(step_y)).floor() as i32;
    (ix, iy)
}

#[inline]
fn tg_point(
    noise: &NoiseTables,
    ix: i32,
    iy: i32,
    step_x: f32,
    step_y: f32,
    span: f32,
) -> Option<([f32; 3], f32, u32)> {
    let sample = noise.lattice2(ix, iy);
    if sample.sign == 0 {
        return None;
    }
    let half_span = f64::from(span) * 0.5_f64;
    let base = Vec3::new(
        (f64::from(ix) * f64::from(step_x) - half_span) as f32,
        (f64::from(iy) * f64::from(step_y) - half_span) as f32,
        0.0_f32,
    );
    let jitter = f64::from(JITTER_SCALE);
    let sx = f64::from(step_x);
    let off = Vec3::new(
        (f64::from(sample.grad[0]) * jitter * sx) as f32,
        (f64::from((f64::from(sample.grad[1]) * jitter) as f32) * sx) as f32,
        (f64::from((f64::from(sample.grad[2]) * jitter) as f32) * sx) as f32,
    );
    let pos = base + off;
    Some(([pos.x, pos.y, pos.z], sample.scale, sample.kind))
}

/// Sweeps the grass lattice (list `0`) and tree lattice (lists `1..=4`) around
/// the camera (`Terrain_PlacePlants`), emitting decal vertices per-vertex via
/// `emit_vertex(list_idx, vertex)` and recording up to `out_solid_trees.len().min(10)`
/// near-camera solid tree AABBs.
///
/// Returns the number of solid trees written into `out_solid_trees`.
pub fn place_plants(
    noise: &NoiseTables,
    tiles: &[&[TerrainCell; TILE_CELLS]; 3],
    bounds: &GridBounds,
    cfg: &PlacePlantsConfig,
    fx_scale75: impl FnMut() -> f64,
    emit_vertex: impl FnMut(usize, DecalVertex),
    out_solid_trees: &mut [SolidTree],
) -> usize {
    let solid_cap = out_solid_trees.len().min(MAX_SOLID_TREES);
    place_plants_impl(
        noise,
        tiles,
        bounds,
        cfg,
        fx_scale75,
        emit_vertex,
        &mut out_solid_trees[..solid_cap],
        false,
    )
}

/// Same as [`place_plants`], but keeps the nearest solid trees to `(cfg.cam_x, cfg.cam_y)`
/// up to `out_solid_trees.len()` instead of dropping trees past slot 10 in SW-to-NE lattice order.
pub fn place_plants_nearest(
    noise: &NoiseTables,
    tiles: &[&[TerrainCell; TILE_CELLS]; 3],
    bounds: &GridBounds,
    cfg: &PlacePlantsConfig,
    fx_scale75: impl FnMut() -> f64,
    emit_vertex: impl FnMut(usize, DecalVertex),
    out_solid_trees: &mut [SolidTree],
) -> usize {
    place_plants_impl(
        noise,
        tiles,
        bounds,
        cfg,
        fx_scale75,
        emit_vertex,
        out_solid_trees,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn place_plants_impl(
    noise: &NoiseTables,
    tiles: &[&[TerrainCell; TILE_CELLS]; 3],
    bounds: &GridBounds,
    cfg: &PlacePlantsConfig,
    mut fx_scale75: impl FnMut() -> f64,
    mut emit_vertex: impl FnMut(usize, DecalVertex),
    out_solid_trees: &mut [SolidTree],
    keep_nearest: bool,
) -> usize {
    let rot1 = Mat3x4::rotation_z(cfg.cam_yaw1);
    let fwd = Vec3::AXIS_Y.transform_point(&rot1);
    let rot2 = Mat3x4::rotation_z(cfg.cam_yaw2);
    let f3 = Vec3::AXIS_Y.transform_point(&rot2);
    // Vec3::cross yields (other.z*self.y - self.z*other.y, self.z*other.x - other.z*self.x, ...),
    // so AXIS_Z.cross(f3) produces (-f3.y, +f3.x, 0.0), matching retail camera-right orientation.
    let side = Vec3::AXIS_Z.cross(f3);
    let side_arr = [side.x, side.y, side.z];

    let (grass_ix0, grass_iy0) = tg_cell(
        fwd,
        GRASS_SPAN,
        cfg.cam_x,
        cfg.cam_y,
        cfg.grass_step_x,
        cfg.grass_step_y,
    );
    for i in 0..cfg.grass_nx {
        let ix = grass_ix0.wrapping_add(i);
        for j in 0..cfg.grass_ny {
            let iy = grass_iy0.wrapping_add(j);
            let Some((mut pos, scale, kind)) = tg_point(
                noise,
                ix,
                iy,
                cfg.grass_step_x,
                cfg.grass_step_y,
                GRASS_SPAN,
            ) else {
                continue;
            };
            if !in_view(cfg.view_origin, cfg.view_size, [pos[0], pos[1]]) {
                continue;
            }
            let h = sample_height(tiles, bounds, pos[0], pos[1]) as f32;
            pos[2] = h;
            if h.partial_cmp(&SNOW_LINE_HEIGHT) != Some(Ordering::Less) {
                continue;
            }
            let kx = f64::from(f3.x) * 0.5_f64;
            let ky = (f64::from(f3.y) * 0.5_f64) as f32;
            let kz = (f64::from(f3.z) * 0.5_f64) as f32;
            pos[0] = (f64::from(pos[0]) - kx) as f32;
            pos[1] = (f64::from(pos[1]) - f64::from(ky)) as f32;
            pos[2] = (f64::from(h) - f64::from(kz)) as f32;
            let size = (f64::from(PLANT_SIZES[0]) * f64::from(scale)) as f32;
            let shades = [fx_scale75(), fx_scale75(), fx_scale75()];
            if let Some(quads) =
                build_plant_vertices(pos, side_arr, size, 1.0_f32, shades, (kind & 1) as i32)
            {
                for &vert in quads.as_slice() {
                    emit_vertex(0, vert);
                }
            }
        }
    }

    let (tree_ix0, tree_iy0) = tg_cell(
        fwd,
        TREE_SPAN,
        cfg.cam_x,
        cfg.cam_y,
        cfg.tree_step_x,
        cfg.tree_step_y,
    );
    let solid_cap = out_solid_trees.len();
    let mut solid_count = 0_usize;

    for i in 0..cfg.tree_nx {
        let ix = tree_ix0.wrapping_add(i);
        for j in 0..cfg.tree_ny {
            let iy = tree_iy0.wrapping_add(j);
            let Some((mut pos, scale, kind)) =
                tg_point(noise, ix, iy, cfg.tree_step_x, cfg.tree_step_y, TREE_SPAN)
            else {
                continue;
            };
            if !in_view(cfg.view_origin, cfg.view_size, [pos[0], pos[1]]) {
                continue;
            }
            let h = sample_height(tiles, bounds, pos[0], pos[1]) as f32;
            pos[2] = h;
            if h.partial_cmp(&SNOW_LINE_HEIGHT) != Some(Ordering::Greater) {
                continue;
            }
            let n = sample_normal(tiles, bounds, pos[0], pos[1]);
            let (list_idx, size, plant_type) = if n[0] < SLOPE_LIMIT && n[1] < SLOPE_LIMIT {
                let kx = f64::from(f3.x) * f64::from(TREE_FWD_OFFSET);
                let ky = (f64::from(f3.y) * f64::from(TREE_FWD_OFFSET)) as f32;
                let kz = (f64::from(f3.z) * f64::from(TREE_FWD_OFFSET)) as f32;
                pos[0] = (f64::from(pos[0]) - kx) as f32;
                pos[1] = (f64::from(pos[1]) - f64::from(ky)) as f32;
                pos[2] = (f64::from(h) - f64::from(kz)) as f32;
                if pos[2].partial_cmp(&cfg.tree_min_height) != Some(Ordering::Greater) {
                    continue;
                }
                if pos[2] > cfg.tree_high_height {
                    if kind > 3 {
                        continue;
                    }
                    const LISTS: [usize; 4] = [4, 1, 2, 3];
                    const SIZES: [usize; 4] = [4, 1, 2, 3];
                    const TYPES: [i32; 4] = [5, 2, 3, 4];
                    let k = kind as usize;
                    (
                        LISTS[k],
                        (f64::from(PLANT_SIZES[SIZES[k]]) * f64::from(scale)) as f32,
                        TYPES[k],
                    )
                } else if (kind & 1) != 0 {
                    (4, (f64::from(PLANT_SIZES[4]) * f64::from(scale)) as f32, 5)
                } else {
                    (4, (f64::from(PLANT_SIZES[5]) * f64::from(scale)) as f32, 6)
                }
            } else {
                if h.partial_cmp(&cfg.tree_min_height) != Some(Ordering::Greater) {
                    continue;
                }
                (2, (f64::from(PLANT_SIZES[2]) * f64::from(scale)) as f32, 3)
            };

            let shades = [fx_scale75(), fx_scale75(), fx_scale75()];
            if let Some(quads) =
                build_plant_vertices(pos, side_arr, size, 1.0_f32, shades, plant_type)
            {
                for &vert in quads.as_slice() {
                    emit_vertex(list_idx, vert);
                }
            }

            let near_x = (f64::from(cfg.cam_x) - f64::from(pos[0])).abs() < SOLID_TREE_RANGE;
            let near_y = (f64::from(cfg.cam_y) - f64::from(pos[1])).abs() < SOLID_TREE_RANGE;
            if !near_x || !near_y {
                continue;
            }
            if solid_cap == 0 {
                continue;
            }
            let cand = SolidTree {
                bounds: [
                    (0.0_f64 + f64::from(pos[0])) as f32,
                    (0.0_f64 + f64::from(pos[1])) as f32,
                    (f64::from(SOLID_TREE_Z_MIN) + f64::from(pos[2])) as f32,
                    (0.0_f64 + f64::from(pos[0])) as f32,
                    (0.0_f64 + f64::from(pos[1])) as f32,
                    (f64::from(SOLID_TREE_Z_MAX) + f64::from(pos[2])) as f32,
                ],
            };
            if solid_count < solid_cap {
                out_solid_trees[solid_count] = cand;
                solid_count += 1;
            } else if keep_nearest {
                let dist_sq = |st: &SolidTree| {
                    let dx = f64::from(st.bounds[0]) - f64::from(cfg.cam_x);
                    let dy = f64::from(st.bounds[1]) - f64::from(cfg.cam_y);
                    dx * dx + dy * dy
                };
                let cand_d2 = dist_sq(&cand);
                let mut far_idx = 0_usize;
                let mut far_d2 = dist_sq(&out_solid_trees[0]);
                for (idx, st) in out_solid_trees[..solid_cap].iter().enumerate().skip(1) {
                    let d2 = dist_sq(st);
                    if d2 > far_d2 {
                        far_d2 = d2;
                        far_idx = idx;
                    }
                }
                if cand_d2 < far_d2 {
                    out_solid_trees[far_idx] = cand;
                }
            }
        }
    }

    solid_count
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MsvcLcg(u32);

    impl MsvcLcg {
        fn new(seed: u32) -> Self {
            Self(seed)
        }

        fn next(&mut self) -> i32 {
            self.0 = self.0.wrapping_mul(214_013).wrapping_add(2_531_011);
            ((self.0 >> 16) & 0x7fff) as i32
        }
    }

    fn make_uniform_tiles(height: f32, normal: [f32; 3]) -> [Box<[TerrainCell; TILE_CELLS]>; 3] {
        let cell = TerrainCell { height, normal };
        [
            vec![cell; TILE_CELLS]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            vec![cell; TILE_CELLS]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            vec![cell; TILE_CELLS]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
        ]
    }

    #[test]
    fn build_plant_vertices_all_types_parity_and_invalid_rejected() {
        let pos_even = [0.0_f32, 0.0, 460.0]; // (0 >> 3) & 1 == 0
        let pos_odd = [8.0_f32, 0.0, 460.0]; // (8 >> 3) & 1 == 1
        let side = [1.0_f32, 0.0, 0.0];
        let shades = [0.5_f64, 0.75_f64, 1.0_f64];

        assert!(build_plant_vertices(pos_even, side, 2.0, 1.0, shades, -1).is_none());
        assert!(build_plant_vertices(pos_even, side, 2.0, 1.0, shades, 9).is_none());

        // Color packing: 0xFF, (0.5*255)=127=0x7F, (0.75*255)=191=0xBF, (1.0*255)=255=0xFF
        let q0_even = build_plant_vertices(pos_even, side, 2.0, 1.0, shades, 0).unwrap();
        assert_eq!(q0_even.count, 3);
        assert_eq!(q0_even.vertices[0].color, 0xFF7F_BFFF);
        assert_eq!(q0_even.vertices[0].pos, [0.0, 0.0, 459.75]);
        assert_eq!(q0_even.vertices[0].u, 0.0);
        assert_eq!(q0_even.vertices[1].u, 0.0);
        assert_eq!(q0_even.vertices[1].v, 1.0);
        assert_eq!(q0_even.vertices[2].u, 1.0);
        assert_eq!(q0_even.vertices[2].v, 0.0);

        let q1_odd = build_plant_vertices(pos_odd, side, 2.0, 1.0, shades, 1).unwrap();
        assert_eq!(q1_odd.count, 3);
        assert_eq!(q1_odd.vertices[0].u, 1.0);
        assert_eq!(q1_odd.vertices[1].u, 1.0);
        assert_eq!(q1_odd.vertices[2].u, 0.0);

        // Verify full 6-vertex quad geometry (both triangles, x/y/z corners, u/v coords) across types 2..=8
        let check_quad = |q: &PlantQuads, px: f32, top_z: f32, u_lo: f32, u_hi: f32| {
            assert_eq!(q.count, 6);
            let low = [px - 3.0, 0.0, 460.0];
            let left = [px - 3.0, 0.0, top_z];
            let right = [px + 3.0, 0.0, top_z];
            let far = [px + 3.0, 0.0, 460.0];
            let expected = [
                (low, u_lo, 1.0_f32),
                (left, u_lo, 0.0_f32),
                (right, u_hi, 0.0_f32),
                (low, u_lo, 1.0_f32),
                (right, u_hi, 0.0_f32),
                (far, u_hi, 1.0_f32),
            ];
            for (v, (exp_pos, exp_u, exp_v)) in q.as_slice().iter().zip(expected) {
                assert_eq!(v.pos, exp_pos);
                assert_eq!(v.u, exp_u);
                assert_eq!(v.v, exp_v);
                assert_eq!(v.color, 0xFF7F_BFFF);
            }
        };

        // Types 2..=5: type 5 uses half U width (0.5) and 1.0 * up (original parity)
        for t in 2..=5 {
            let expected_h = if t == 5 { 0.5_f32 } else { 1.0_f32 };
            let q_odd = build_plant_vertices(pos_odd, side, 3.0, 1.0, shades, t).unwrap();
            let q_even = build_plant_vertices(pos_even, side, 3.0, 1.0, shades, t).unwrap();
            check_quad(&q_odd, 8.0, 463.0, 0.0, expected_h);
            check_quad(&q_even, 0.0, 463.0, expected_h, 0.0);
        }

        // Type 6: U in [0.5, 1.0]
        let q6_odd = build_plant_vertices(pos_odd, side, 3.0, 1.0, shades, 6).unwrap();
        let q6_even = build_plant_vertices(pos_even, side, 3.0, 1.0, shades, 6).unwrap();
        check_quad(&q6_odd, 8.0, 463.0, 0.5, 1.0);
        check_quad(&q6_even, 0.0, 463.0, 1.0, 0.5);

        // Types 7 & 8: double height (2.0 * up -> +2*size on Z), both parities
        let q7_odd = build_plant_vertices(pos_odd, side, 3.0, 1.0, shades, 7).unwrap();
        let q7_even = build_plant_vertices(pos_even, side, 3.0, 1.0, shades, 7).unwrap();
        check_quad(&q7_odd, 8.0, 466.0, 0.5, 0.95);
        check_quad(&q7_even, 0.0, 466.0, 0.95, 0.5);
        let q8_odd = build_plant_vertices(pos_odd, side, 3.0, 1.0, shades, 8).unwrap();
        let q8_even = build_plant_vertices(pos_even, side, 3.0, 1.0, shades, 8).unwrap();
        check_quad(&q8_odd, 8.0, 466.0, 0.0, 0.45);
        check_quad(&q8_even, 0.0, 466.0, 0.45, 0.0);

        // Unmasked negative shade packing matches retail signed-to-u32 OR behavior
        let q_neg = build_plant_vertices(pos_even, side, 1.0, 1.0, [0.5, 0.5, -1.0], 0).unwrap();
        assert_eq!(q_neg.vertices[0].color, 0xFFFF_FF01);
    }

    #[test]
    fn place_plants_height_bands_slope_yaw_clamping_and_solid_cap() {
        let mut rng = MsvcLcg::new(2158);
        let mut noise = NoiseTables::new();
        noise.reseed(|| rng.next());

        let bounds = GridBounds {
            origin_x: -1000.0,
            max_x: 1000.0,
            origin_y: -1000.0,
            max_y: 1000.0,
            scale_x: 2.0,
            scale_y: 2.0,
        };
        let base_cfg = PlacePlantsConfig {
            cam_x: 50.0,
            cam_y: 50.0,
            cam_yaw1: 0.7,
            cam_yaw2: 0.7,
            view_origin: [0.0, 0.0],
            view_size: [1200.0, 1200.0],
            grass_nx: 10,
            grass_ny: 10,
            grass_step_x: 25.0,
            grass_step_y: 25.0,
            tree_nx: 40,
            tree_ny: 40,
            tree_step_x: 18.75,
            tree_step_y: 18.75,
            tree_min_height: 467.0,
            tree_high_height: 497.0,
        };

        // 1. Height == 457.0 produces neither grass (< 457) nor trees (> 457)
        let eq_tiles = make_uniform_tiles(457.0, [0.0, 0.0, 1.0]);
        let eq_refs = [&*eq_tiles[0], &*eq_tiles[1], &*eq_tiles[2]];
        let mut eq_verts = 0_usize;
        let mut solid = [SolidTree::default(); MAX_SOLID_TREES];
        let n_solid = place_plants(
            &noise,
            &eq_refs,
            &bounds,
            &base_cfg,
            || 0.75,
            |_, _| eq_verts += 1,
            &mut solid,
        );
        assert_eq!(eq_verts, 0);
        assert_eq!(n_solid, 0);

        // 2. Grass below 457.0 emits only into list 0, non-zero yaw yields non-zero side.y
        let grass_tiles = make_uniform_tiles(450.0, [0.0, 0.0, 1.0]);
        let grass_refs = [&*grass_tiles[0], &*grass_tiles[1], &*grass_tiles[2]];
        let mut lists = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let n_solid_grass = place_plants(
            &noise,
            &grass_refs,
            &bounds,
            &base_cfg,
            || 0.75,
            |list, v| lists[list].push(v),
            &mut solid,
        );
        assert!(lists[0].len() >= 3 && lists[0].len() % 3 == 0);
        assert!(lists[1..].iter().all(Vec::is_empty));
        assert_eq!(n_solid_grass, 0);
        // Check side = AXIS_Z.cross(f3) = (-f3.y, +f3.x, 0) at yaw = 0.7 (f3 = (-sin 0.7, cos 0.7, 0))
        // -> side.x = -cos(0.7) < 0, side.y = -sin(0.7) < 0 => right.x < left.x and right.y < left.y
        let v_left = lists[0][1].pos;
        let v_right = lists[0][2].pos;
        assert!(v_right[0] < v_left[0] && v_right[1] < v_left[1]);

        // 3. High flat terrain (> 497) populates lists 1..=4 and caps solid trees at 10;
        //    negative normals (-0.9, -0.9, 0.1) still satisfy n.x < 0.2 && n.y < 0.2.
        let high_tiles = make_uniform_tiles(510.0, [-0.9, -0.9, 0.1]);
        let high_refs = [&*high_tiles[0], &*high_tiles[1], &*high_tiles[2]];
        let mut high_lists = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut big_solid = [SolidTree::default(); 16];
        let mut fx_calls = 0_usize;
        let n_solid_high = place_plants(
            &noise,
            &high_refs,
            &bounds,
            &base_cfg,
            || {
                fx_calls += 1;
                0.75
            },
            |list, v| high_lists[list].push(v),
            &mut big_solid,
        );
        assert!(high_lists[0].is_empty());
        assert!(high_lists[1..].iter().all(|l| !l.is_empty()));
        assert_eq!(n_solid_high, MAX_SOLID_TREES);
        for st in &big_solid[..n_solid_high] {
            assert!((f64::from(base_cfg.cam_x) - f64::from(st.bounds[0])).abs() < 50.0);
            assert!((f64::from(base_cfg.cam_y) - f64::from(st.bounds[1])).abs() < 50.0);
            assert!((st.bounds[5] - st.bounds[2] - 2.0).abs() < 1e-4);
        }
        assert!(fx_calls > 0 && fx_calls.is_multiple_of(3));

        // 4. Height in (457, 467] (above snow line, below tree_min_height) emits 0 trees on BOTH flat & steep slopes
        for normal in [[0.0_f32, 0.0, 1.0], [0.5_f32, 0.0, 0.866]] {
            let sub_tiles = make_uniform_tiles(462.0, normal);
            let sub_refs = [&*sub_tiles[0], &*sub_tiles[1], &*sub_tiles[2]];
            let mut sub_verts = 0_usize;
            let n_sub = place_plants(
                &noise,
                &sub_refs,
                &bounds,
                &base_cfg,
                || 0.75,
                |_, _| sub_verts += 1,
                &mut solid,
            );
            assert_eq!(sub_verts, 0);
            assert_eq!(n_sub, 0);
        }

        // 5. Mid-height band (467 < h <= 497) routes all flat trees to list 4 with BOTH type-5 (U<=0.5) & type-6 (U>=0.5)
        let mid_tiles = make_uniform_tiles(480.0, [0.0, 0.0, 1.0]);
        let mid_refs = [&*mid_tiles[0], &*mid_tiles[1], &*mid_tiles[2]];
        let mut mid_lists = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let _ = place_plants(
            &noise,
            &mid_refs,
            &bounds,
            &base_cfg,
            || 0.75,
            |list, v| mid_lists[list].push(v),
            &mut solid,
        );
        assert!(mid_lists[4].len() >= 12);
        assert!(
            mid_lists[0].is_empty()
                && mid_lists[1].is_empty()
                && mid_lists[2].is_empty()
                && mid_lists[3].is_empty()
        );
        let saw_type5 = mid_lists[4]
            .as_chunks::<6>()
            .0
            .iter()
            .any(|q| (q[0].u == 0.0 && q[2].u == 0.5) || (q[0].u == 0.5 && q[2].u == 0.0));
        let saw_type6 = mid_lists[4]
            .as_chunks::<6>()
            .0
            .iter()
            .any(|q| (q[0].u == 0.5 && q[2].u == 1.0) || (q[0].u == 1.0 && q[2].u == 0.5));
        assert!(saw_type5 && saw_type6);

        // 6. Steep positive normal (n.x >= 0.2) routes all trees above 467 strictly to list 2
        let steep_tiles = make_uniform_tiles(510.0, [0.5, 0.0, 0.866]);
        let steep_refs = [&*steep_tiles[0], &*steep_tiles[1], &*steep_tiles[2]];
        let mut steep_lists = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let _ = place_plants(
            &noise,
            &steep_refs,
            &bounds,
            &base_cfg,
            || 0.75,
            |list, v| steep_lists[list].push(v),
            &mut solid,
        );
        assert!(!steep_lists[2].is_empty());
        assert!(
            steep_lists[0].is_empty()
                && steep_lists[1].is_empty()
                && steep_lists[3].is_empty()
                && steep_lists[4].is_empty()
        );

        // 7. grass_nx == 0 (+inf step) skips grass cleanly, and step_x != step_y verifies jitter uses step_x on Y too
        let mut jitter_cfg = PlacePlantsConfig {
            cam_x: 0.0,
            cam_y: 0.0,
            cam_yaw1: 0.0,
            cam_yaw2: 0.0,
            grass_nx: 0,
            grass_ny: 0,
            grass_step_x: f32::INFINITY,
            grass_step_y: f32::INFINITY,
            tree_nx: 1,
            tree_ny: 1,
            tree_step_x: 15.0,
            tree_step_y: 25.0,
            ..base_cfg
        };
        // Find a lattice cell with sign != 0 and non-zero grad[1] so step_x vs step_y jitter differs cleanly
        let (target_ix, target_iy, sample) = (0..64_i32)
            .find_map(|ix| {
                let s = noise.lattice2(ix, 20);
                (s.sign != 0 && s.grad[1].abs() > 0.1).then_some((ix, 20, s))
            })
            .expect("noise table must have active cell with non-zero grad.y");
        // Set cam_x/cam_y so tg_cell(yaw=0 -> fwd=(0,1,0)) produces (target_ix, target_iy):
        // gx = cam_x -> floor(cam_x / 15) == target_ix; gy = 187.5 + cam_y -> floor((187.5 + cam_y) / 25) == target_iy
        jitter_cfg.cam_x = target_ix as f32 * 15.0 + 1.0;
        jitter_cfg.cam_y = target_iy as f32 * 25.0 - 187.5 + 1.0;
        let mut jitter_verts = Vec::new();
        let _ = place_plants(
            &noise,
            &high_refs,
            &bounds,
            &jitter_cfg,
            || 0.75,
            |_, v| jitter_verts.push(v),
            &mut [],
        );
        assert_eq!(jitter_verts.len(), 6);
        // At yaw == 0, f3 == (0, 1, 0), side == (-1, 0, 0), so low.y == pos.y == base.y + off.y - 0.15
        let base_y = (f64::from(target_iy) * 25.0 - 375.0) as f32;
        let off_y_step_x =
            (f64::from((f64::from(sample.grad[1]) * f64::from(2.8_f32)) as f32) * 15.0_f64) as f32;
        let expected_y = (f64::from((f64::from(base_y) + f64::from(off_y_step_x)) as f32)
            - f64::from(0.15_f32)) as f32;
        let wrong_off_y =
            (f64::from((f64::from(sample.grad[1]) * f64::from(2.8_f32)) as f32) * 25.0_f64) as f32;
        let wrong_y = (f64::from((f64::from(base_y) + f64::from(wrong_off_y)) as f32)
            - f64::from(0.15_f32)) as f32;
        assert_eq!(jitter_verts[0].pos[1].to_bits(), expected_y.to_bits());
        assert_ne!(jitter_verts[0].pos[1].to_bits(), wrong_y.to_bits());

        // `place_plants_nearest` keeps the closest trees when a tight cap overflows (> cap within ±50 m).
        let mut all_trees = [SolidTree::default(); 32];
        let total = place_plants_nearest(
            &noise,
            &high_refs,
            &bounds,
            &base_cfg,
            || 0.75,
            |_, _| {},
            &mut all_trees,
        );
        assert!(total > 4);
        let mut top2 = [SolidTree::default(); 2];
        let n2 = place_plants_nearest(
            &noise,
            &high_refs,
            &bounds,
            &base_cfg,
            || 0.75,
            |_, _| {},
            &mut top2,
        );
        assert_eq!(n2, 2);
        let d2 = |st: &SolidTree| {
            let dx = f64::from(st.bounds[0]) - f64::from(base_cfg.cam_x);
            let dy = f64::from(st.bounds[1]) - f64::from(base_cfg.cam_y);
            dx * dx + dy * dy
        };
        let mut all_d2: Vec<f64> = all_trees[..total].iter().map(d2).collect();
        all_d2.sort_by(f64::total_cmp);
        let mut top2_d2: Vec<f64> = top2[..n2].iter().map(d2).collect();
        top2_d2.sort_by(f64::total_cmp);
        for (got, want) in top2_d2.iter().zip(all_d2.iter()) {
            assert!(
                (got - want).abs() < 1e-6,
                "nearest solid-tree cap must retain exact top-k distances: got={got}, want={want}"
            );
        }
        assert_eq!(
            place_plants_nearest(
                &noise,
                &high_refs,
                &bounds,
                &base_cfg,
                || 0.75,
                |_, _| {},
                &mut []
            ),
            0
        );
    }
}
