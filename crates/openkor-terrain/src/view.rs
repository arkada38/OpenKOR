//! Terrain vertex synthesis, midpoint interpolation, camera-following view wedges,
//! water classification, detail levels, visibility test, and focus planning.

use crate::priority::{dirty_vertex_uvs, normalize_direction_raw};

const AA_FIXED_A: [f64; 2] = [2050.0, -3750.0];
const AA_FIXED_B: [f64; 2] = [2500.0, -3000.0];
const VIEW_MOVE_QUICK_DIST: f64 = 50.0;
const VIEW_MOVE_AA_RADIUS: f64 = 10.0;
const IN_VIEW_MARGIN: f64 = 60.0;

/// Updated camera-follow center, dirty state, and near/far wedge edge normals (`TGrid_FollowCamera`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FollowCameraResult {
    pub center_x: f32,
    pub center_y: f32,
    pub dirty: bool,
    pub near_edges: [f32; 4],
    pub far_edges: [f32; 4],
}

/// Tree and grass detail counts and cell step sizes (`Terrain_SetDetail`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetailLevels {
    pub tree_nx: i32,
    pub tree_ny: i32,
    pub tree_step_x: f32,
    pub tree_step_y: f32,
    pub grass_nx: i32,
    pub grass_ny: i32,
    pub grass_step_x: f32,
    pub grass_step_y: f32,
}

/// Move decision, effective grid look direction, and normalized camera direction (`TerrainView_Move`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewMovePlan {
    pub quick: bool,
    pub look_dir: [f32; 3],
    pub next_cam_dir: [f32; 3],
}

/// Midpoint of two 40-byte terrain vertices (`GridNode_Midpoint`): averages position and
/// normal with exact retail mixed `f64`/`f32` rounding and copies `b[6..10]`.
#[inline]
pub fn grid_node_midpoint(a: [f32; 10], b: [f32; 10]) -> [f32; 10] {
    let s3 = (a[3] as f64) + (b[3] as f64);
    let f4 = ((a[4] as f64) + (b[4] as f64)) as f32;
    let f5 = ((a[5] as f64) + (b[5] as f64)) as f32;
    let r3 = (s3 * 0.5_f64) as f32;
    let r4 = ((f4 as f64) * 0.5_f64) as f32;
    let r5 = ((f5 as f64) * 0.5_f64) as f32;

    let s0 = (a[0] as f64) + (b[0] as f64);
    let f1 = ((a[1] as f64) + (b[1] as f64)) as f32;
    let f2 = ((a[2] as f64) + (b[2] as f64)) as f32;
    let r0 = (s0 * 0.5_f64) as f32;
    let r1 = ((f1 as f64) * 0.5_f64) as f32;
    let r2 = ((f2 as f64) * 0.5_f64) as f32;

    [r0, r1, r2, r3, r4, r5, b[6], b[7], b[8], b[9]]
}

/// Synthesizes a 40-byte terrain vertex (`TGrid_MakeNode`) from grid coordinates, tile
/// height/normal, grid center, scale, and origin.
#[inline]
pub fn make_vertex_node(
    coord: [u32; 2],
    center: [f32; 2],
    scale: [f32; 2],
    origin: [f32; 2],
    height: f32,
    normal: [f32; 3],
) -> [f32; 10] {
    let xf = (coord[0] as f64) as f32;
    let yf = (coord[1] as f64) as f32;
    let uvs = dirty_vertex_uvs(coord[0], coord[1], center[0], center[1]);
    let px = ((xf as f64) * (scale[0] as f64) + (origin[0] as f64)) as f32;
    let py = ((yf as f64) * (scale[1] as f64) + (origin[1] as f64)) as f32;
    [
        px, py, height, normal[0], normal[1], normal[2], uvs[0], uvs[1], uvs[2], uvs[3],
    ]
}

/// Computes the four view-wedge edge normals for half-angle `angle` and unit 2D heading
/// `(nx, ny)` (`TGrid_ViewEdges`).
#[inline]
pub fn view_edges(angle: f32, nx: f32, ny: f32) -> [f32; 4] {
    let c = (angle as f64).cos() as f32;
    let sn = (angle as f64).sin();
    let sny = (sn * (ny as f64)) as f32;
    let cnx = (c as f64) * (nx as f64);
    let cnxf = cnx as f32;
    let e0 = (cnx + (sny as f64)) as f32;
    let cny = ((c as f64) * (ny as f64)) as f32;
    let snx = sn * (nx as f64);
    let e1 = ((cny as f64) - snx) as f32;
    let e2 = (-((cnxf as f64) - (sny as f64))) as f32;
    let e3 = (-(snx + (cny as f64))) as f32;
    [e0, e1, e2, e3]
}

/// Updates terrain grid center in whole `step` increments and recomputes near/far view
/// wedge normals (`TGrid_FollowCamera`).
///
/// Preserves retail `gx: f64` vs `gy: f32`, never clears `dirty` when unchanged, and
/// leaves zero-length 2D direction unclamped (`NaN`).
#[allow(clippy::too_many_arguments)]
pub fn follow_camera(
    pos: [f32; 2],
    cam_dir: [f32; 2],
    origin: [f32; 2],
    scale: [f32; 2],
    step: [f32; 2],
    center: [f32; 2],
    mut dirty: bool,
    angle1: f32,
    angle2: f32,
) -> FollowCameraResult {
    let gx = ((pos[0] as f64) - (origin[0] as f64)) / (scale[0] as f64);
    let gy = (((pos[1] as f64) - (origin[1] as f64)) / (scale[1] as f64)) as f32;

    let mut center_x = center[0];
    let mut ax = gx - (center_x as f64);
    if ax < 0.0 {
        ax = -ax;
    }
    if ax >= (step[0] as f64) {
        let two = (step[0] as f64) + (step[0] as f64);
        if ax < two {
            center_x = if gx > (center_x as f64) {
                ((center_x as f64) + (step[0] as f64)) as f32
            } else {
                ((center_x as f64) - (step[0] as f64)) as f32
            };
        } else {
            center_x = gx as f32;
        }
        dirty = true;
    }

    let mut center_y = center[1];
    let mut ay = (gy as f64) - (center_y as f64);
    if ay < 0.0 {
        ay = -ay;
    }
    if ay >= (step[1] as f64) {
        let two = (step[1] as f64) + (step[1] as f64);
        if ay < two {
            center_y = if gy > center_y {
                ((center_y as f64) + (step[1] as f64)) as f32
            } else {
                ((center_y as f64) - (step[1] as f64)) as f32
            };
        } else {
            center_y = gy;
        }
        dirty = true;
    }

    let fx = cam_dir[0];
    let fy = cam_dir[1];
    let len = openkor_math::safe_sqrt((fy as f64) * (fy as f64) + (fx as f64) * (fx as f64)) as f32;
    let nx = ((fx as f64) / (len as f64)) as f32;
    let ny = ((fy as f64) / (len as f64)) as f32;

    FollowCameraResult {
        center_x,
        center_y,
        dirty,
        near_edges: view_edges(angle1, nx, ny),
        far_edges: view_edges(angle2, nx, ny),
    }
}

/// Returns whether all three triangle vertex heights lie strictly below `water_level`
/// (`Tgr_AddTriangle`), preserving retail `!(z >= water_level)` `NaN` polarity.
#[inline]
pub fn triangle_below_water(z_a: f32, z_b: f32, z_c: f32, water_level: f32) -> bool {
    let below = |z: f32| z < water_level || z.is_nan() || water_level.is_nan();
    below(z_a) && below(z_b) && below(z_c)
}

/// Computes tree and grass lattice counts and cell steps (`Terrain_SetDetail`).
///
/// Counts `< 5` clamp to `0`, yielding IEEE-754 `+inf` step sizes (`750.0 / 0.0` and
/// `250.0 / 0.0`), matching retail `Terrain_SetDetail`.
#[inline]
pub fn detail_levels(a: f32, b: f32) -> DetailLevels {
    let d = (a as f64) * (b as f64);
    let mut tree_n = (d * 40.0_f64) as i32;
    if tree_n < 5 {
        tree_n = 0;
    }
    let tree_step = (750.0_f64 / (tree_n as f64)) as f32;

    let mut grass_n = (d * 20.0_f64) as i32;
    if grass_n < 5 {
        grass_n = 0;
    }
    let grass_step = (250.0_f64 / (grass_n as f64)) as f32;

    DetailLevels {
        tree_nx: tree_n,
        tree_ny: tree_n,
        tree_step_x: tree_step,
        tree_step_y: tree_step,
        grass_nx: grass_n,
        grass_ny: grass_n,
        grass_step_x: grass_step,
        grass_step_y: grass_step,
    }
}

/// Returns whether `point = [x, y]` lies inside the visible terrain square with the
/// retail 60-unit upper margin (`Terrain_InView`), preserving retail `NaN` polarity.
#[inline]
pub fn in_view(origin: [f32; 2], size: [f32; 2], point: [f32; 2]) -> bool {
    let hx = (size[0] as f64) * 0.5_f64;
    if (origin[0] as f64) - hx > (point[0] as f64) {
        return false;
    }
    if hx + (origin[0] as f64) - IN_VIEW_MARGIN < (point[0] as f64)
        || (hx + (origin[0] as f64) - IN_VIEW_MARGIN).is_nan()
        || point[0].is_nan()
    {
        return false;
    }
    let hy = (size[1] as f64) * 0.5_f64;
    if (origin[1] as f64) - hy > (point[1] as f64) {
        return false;
    }
    hy + (origin[1] as f64) - IN_VIEW_MARGIN >= (point[1] as f64)
}

/// Plans a `TerrainView_Move` camera transition (`quick` vs full drain+reprioritize,
/// aa-map fixed-point look override, and unit `next_cam_dir`).
pub fn plan_view_move(
    prev_pos: [f32; 3],
    prev_dir: [f32; 3],
    pos: [f32; 3],
    dir: [f32; 3],
    cos_limit: f32,
    is_room_tr: bool,
) -> ViewMovePlan {
    let dx = (pos[0] as f64) - (prev_pos[0] as f64);
    let dy = (pos[1] as f64) - (prev_pos[1] as f64);
    let dz = (pos[2] as f64) - (prev_pos[2] as f64);

    let dl = openkor_math::safe_sqrt(
        (dir[0] as f64) * (dir[0] as f64)
            + (dir[1] as f64) * (dir[1] as f64)
            + (dir[2] as f64) * (dir[2] as f64),
    );
    let c = (((prev_dir[2] as f64) * (dir[2] as f64)
        + (prev_dir[1] as f64) * (dir[1] as f64)
        + (prev_dir[0] as f64) * (dir[0] as f64))
        / dl) as f32;
    let l = openkor_math::safe_sqrt(dz * dz + dy * dy + dx * dx);

    let quick = l < VIEW_MOVE_QUICK_DIST && (c > cos_limit || -(cos_limit as f64) > (c as f64));
    let mut look_dir = dir;
    if !quick && !is_room_tr {
        let x1 = (pos[0] as f64) - AA_FIXED_B[0];
        let y1 = (pos[1] as f64) - AA_FIXED_B[1];
        let d1 = openkor_math::safe_sqrt(x1 * x1 + y1 * y1);

        let x2 = (pos[0] as f64) - AA_FIXED_A[0];
        let y2 = (pos[1] as f64) - AA_FIXED_A[1];
        let d2 = openkor_math::safe_sqrt(x2 * x2 + y2 * y2);

        if d2 < VIEW_MOVE_AA_RADIUS {
            look_dir = [1.0, 0.0, 0.0];
        } else if d1 < VIEW_MOVE_AA_RADIUS {
            look_dir = [0.0, -1.0, 0.0];
        }
    }

    ViewMovePlan {
        quick,
        look_dir,
        next_cam_dir: normalize_direction_raw(dir),
    }
}

/// Plans the focus look direction for `TerrainView_Place`.
///
/// Preserves the retail quirk where `hf = (size[0] * 0.5) as f32` is reused for the Y
/// lower bound, and returns `None` only when `pos` fails the bounds test and `(da, db)`
/// are unordered (`NaN`).
pub fn plan_view_place(
    origin: [f32; 2],
    size: [f32; 2],
    pos: [f32; 2],
    dir: [f32; 3],
) -> Option<[f32; 3]> {
    let h = (size[0] as f64) * 0.5_f64;
    let hf = h as f32;
    let outside = h + (origin[0] as f64) < (pos[0] as f64)
        || (origin[0] as f64) - (hf as f64) > (pos[0] as f64)
        || (size[1] as f64) * 0.5_f64 + (origin[1] as f64) < (pos[1] as f64)
        || (origin[1] as f64) - (hf as f64) > (pos[1] as f64);
    if !outside {
        return Some(dir);
    }

    let ay = (pos[1] as f64) - AA_FIXED_A[1];
    let ax = (pos[0] as f64) - AA_FIXED_A[0];
    let da = openkor_math::safe_sqrt(ay * ay + ax * ax) as f32;

    let bx = (pos[0] as f64) - AA_FIXED_B[0];
    let by = (pos[1] as f64) - AA_FIXED_B[1];
    let db = openkor_math::safe_sqrt(bx * bx + by * by) as f32;

    if da < db {
        Some([1.0, 0.0, 0.0])
    } else if da > db {
        Some([0.0, -1.0, 0.0])
    } else if da == db {
        Some([1.0, -1.0, 0.0])
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{TerrainGridConfig, view_move_cos_limit_45};

    #[test]
    fn grid_node_midpoint_and_make_vertex_node() {
        let a = [1.0, 2.0, 3.0, 0.2, 0.4, 0.6, 10.0, 20.0, 30.0, 40.0];
        let b = [5.0, 6.0, 7.0, 0.8, 0.6, 0.4, 1.5, 2.5, 3.5, 4.5];
        let mid = grid_node_midpoint(a, b);
        assert_eq!(mid[0..6], [3.0, 4.0, 5.0, 0.5, 0.5, 0.5]);
        assert_eq!(mid[6..10], [1.5, 2.5, 3.5, 4.5]);

        let v = make_vertex_node(
            [257, 257],
            [0.1, 0.1],
            [4.0, 4.0],
            [-1000.0, -500.0],
            475.5,
            [0.0, 0.0, 1.0],
        );
        assert_eq!(v[0], 257.0 * 4.0 - 1000.0);
        assert_eq!(v[1], 257.0 * 4.0 - 500.0);
        assert_eq!(v[2], 475.5);
        assert_eq!(&v[3..6], &[0.0, 0.0, 1.0]);
        assert_eq!(v[8].to_bits(), 0x42ab_4445);
        assert_eq!(v[9].to_bits(), 0x42ab_4444);
    }

    #[test]
    fn follow_camera_handles_unchanged_single_step_jump_and_zero_dir() {
        let cfg = TerrainGridConfig::defaults();
        // Unchanged move must preserve dirty=false and dirty=true alike
        let r0 = follow_camera(
            [100.0, 100.0],
            [0.0, 1.0],
            [0.0, 0.0],
            [1.0, 1.0],
            [24.0, 24.0],
            [100.0, 100.0],
            false,
            cfg.angle1,
            cfg.angle2,
        );
        assert!(!r0.dirty);
        assert_eq!([r0.center_x, r0.center_y], [100.0, 100.0]);

        let r0_dirty = follow_camera(
            [100.0, 100.0],
            [0.0, 1.0],
            [0.0, 0.0],
            [1.0, 1.0],
            [24.0, 24.0],
            [100.0, 100.0],
            true,
            cfg.angle1,
            cfg.angle2,
        );
        assert!(r0_dirty.dirty);

        // Single-step (+step when step <= delta < 2*step, -step when negative)
        let r1 = follow_camera(
            [130.0, 70.0],
            [1.0, 0.0],
            [0.0, 0.0],
            [1.0, 1.0],
            [24.0, 24.0],
            [100.0, 100.0],
            false,
            cfg.angle1,
            cfg.angle2,
        );
        assert!(r1.dirty);
        assert_eq!(r1.center_x, 124.0);
        assert_eq!(r1.center_y, 76.0);

        // Large jump (>= 2*step) snaps directly to gx / gy
        let r2 = follow_camera(
            [200.0, 10.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 1.0],
            [24.0, 24.0],
            [100.0, 100.0],
            false,
            cfg.angle1,
            cfg.angle2,
        );
        assert!(r2.dirty);
        assert_eq!(r2.center_x, 200.0);
        assert_eq!(r2.center_y, 10.0);
        assert!(r2.near_edges.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn water_split_detail_levels_and_in_view_edge_cases() {
        assert!(triangle_below_water(10.0, 20.0, 30.0, 31.0));
        assert!(!triangle_below_water(10.0, 20.0, 31.0, 31.0));
        assert!(triangle_below_water(f32::NAN, 10.0, 20.0, 31.0));

        let low = detail_levels(0.1, 1.0);
        assert_eq!(low.tree_nx, 0);
        assert_eq!(low.grass_nx, 0);
        assert!(low.tree_step_x.is_infinite() && low.tree_step_x.is_sign_positive());
        assert!(low.grass_step_y.is_infinite() && low.grass_step_y.is_sign_positive());

        let hi = detail_levels(1.0, 1.0);
        assert_eq!(hi.tree_nx, 40);
        assert_eq!(hi.grass_nx, 20);
        assert_eq!(hi.tree_step_x, 18.75);
        assert_eq!(hi.grass_step_x, 12.5);

        assert!(in_view([0.0, 0.0], [1000.0, 1000.0], [-500.0, -500.0]));
        assert!(in_view([0.0, 0.0], [1000.0, 1000.0], [440.0, 440.0]));
        assert!(!in_view([0.0, 0.0], [1000.0, 1000.0], [440.1, 0.0]));
        assert!(!in_view([0.0, 0.0], [1000.0, 1000.0], [f32::NAN, 0.0]));
    }

    #[test]
    fn view_move_and_view_place_cover_quick_overrides_hf_quirk_and_nan() {
        let cos45 = view_move_cos_limit_45();
        let quick = plan_view_move(
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            cos45,
            false,
        );
        assert!(quick.quick);
        assert_eq!(quick.look_dir, [0.0, 2.0, 0.0]);
        assert_eq!(quick.next_cam_dir, [0.0, 1.0, 0.0]);

        // Opposite heading (c < -cos45) within 50m still counts as quick!
        let quick_back = plan_view_move(
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            cos45,
            false,
        );
        assert!(quick_back.quick);

        // Far move near AA fixed points overrides look_dir on aa map, not tr map
        let near_a = plan_view_move(
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2052.0, -3752.0, 0.0],
            [0.0, 1.0, 0.0],
            cos45,
            false,
        );
        assert!(!near_a.quick);
        assert_eq!(near_a.look_dir, [1.0, 0.0, 0.0]);

        let near_b = plan_view_move(
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2502.0, -3002.0, 0.0],
            [0.0, 1.0, 0.0],
            cos45,
            false,
        );
        assert_eq!(near_b.look_dir, [0.0, -1.0, 0.0]);

        let near_a_tr = plan_view_move(
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2052.0, -3752.0, 0.0],
            [0.0, 1.0, 0.0],
            cos45,
            true,
        );
        assert_eq!(near_a_tr.look_dir, [0.0, 1.0, 0.0]);

        // TerrainView_Place: hf quirk uses size_x * 0.5 on Y lower bound
        assert_eq!(
            plan_view_place([0.0, 0.0], [1000.0, 200.0], [0.0, -400.0], [0.0, 1.0, 0.0]),
            Some([0.0, 1.0, 0.0])
        );
        // Outside near A -> +X; near B -> -Y; equidistant -> (+1, -1, 0)
        assert_eq!(
            plan_view_place(
                [0.0, 0.0],
                [100.0, 100.0],
                [2050.0, -3750.0],
                [0.0, 1.0, 0.0]
            ),
            Some([1.0, 0.0, 0.0])
        );
        assert_eq!(
            plan_view_place(
                [0.0, 0.0],
                [100.0, 100.0],
                [2500.0, -3000.0],
                [0.0, 1.0, 0.0]
            ),
            Some([0.0, -1.0, 0.0])
        );
        assert_eq!(
            plan_view_place(
                [0.0, 0.0],
                [100.0, 100.0],
                [2275.0, -3375.0],
                [0.0, 1.0, 0.0]
            ),
            Some([1.0, -1.0, 0.0])
        );
        // NaN inside bounds (all four checks false -> enters if branch -> Some(dir))
        assert_eq!(
            plan_view_place([0.0, 0.0], [100.0, 100.0], [f32::NAN, 0.0], [0.0, 1.0, 0.0]),
            Some([0.0, 1.0, 0.0])
        );
        // Out-of-bounds finite X with NaN Y enters else -> da/db NaN -> None
        assert_eq!(
            plan_view_place(
                [0.0, 0.0],
                [100.0, 100.0],
                [500.0, f32::NAN],
                [0.0, 1.0, 0.0]
            ),
            None
        );
    }
}
