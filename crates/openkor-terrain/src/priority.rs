//! Terrain camera normalization, bounding circles, view-wedge predicates,
//! ROAM refinement priority scoring, step decisions, and dirty vertex UVs.

const THIRD_F32: f32 = f32::from_bits(0x3eaa_aaab); // 0.3333333432674408f
const EDGE_FAR_EPS: f64 = f32::from_bits(0x3727_c5ac) as f64; // 9.999999747378752e-6f
const EDGE_BIAS: f64 = f32::from_bits(0x3d4c_cccd) as f64; // 0.05000000074505806f
const REFINE50_MIN_PRIO: f64 = f64::from_bits(0x3f2a_36e2_eb1c_432d); // 0.0002_f64

/// Camera position and near/far view-wedge edge normals used by ROAM scoring.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CameraView {
    pub cam_pos: [f32; 2],
    pub near_edges: [f32; 4],
    pub far_edges: [f32; 4],
}

/// Terrain ROAM triangle/edge bounding circle, height error weight, and depth.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RefNode {
    pub circle: [f32; 3],
    pub weight: f32,
    pub depth: u32,
}

/// Action selected by one iteration of `GridMesh_Refine50`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum RefineAction {
    Stop = 0,
    ForceSplit = 1,
    RemoveEdge = 2,
}

/// Normalizes a 3D direction in `f64` without zero-length clamping, matching
/// retail `GridBase_SetCameraAndOrigin` (`x87_normalize`).
#[inline]
pub fn normalize_direction_raw(dir: [f32; 3]) -> [f32; 3] {
    let x = dir[0] as f64;
    let y = dir[1] as f64;
    let z = dir[2] as f64;
    let len = ((x * x + y * y) + z * z).sqrt();
    [(x / len) as f32, (y / len) as f32, (z / len) as f32]
}

/// Computes the midpoint of two unsigned grid coordinates (`Gs_Mid`).
#[inline]
pub fn grid_coord_midpoint(a: u32, b: u32) -> i32 {
    ((a.wrapping_add(b) as f64) * 0.5_f64) as i32
}

/// Returns whether a cell depth meets the fine-detail threshold (`depth >= 10`).
#[inline]
pub const fn is_fine_depth(depth: u32) -> bool {
    depth >= 10
}

/// Returns how far `(x, y)` lies outside `circle = [cx, cy, radius]`, or `0.0`
/// when inside or unordered (`Circle_Outside`).
#[inline]
pub fn circle_outside(circle: [f32; 3], x: f32, y: f32) -> f64 {
    let dy = (circle[1] as f64) - (y as f64);
    let dx = (circle[0] as f64) - (x as f64);
    let r = openkor_math::safe_sqrt(dx * dx + dy * dy) - (circle[2] as f64);
    if r > 0.0 { r } else { 0.0 }
}

/// Returns whether `circle = [cx, cy, radius]` intersects the interior of the
/// wedge anchored at `(x, y)` with edge normals `edges = [a, b, c, d]` (`Point_InWedge`).
#[inline]
pub fn point_in_wedge(circle: [f32; 3], x: f32, y: f32, edges: [f32; 4]) -> bool {
    let dx = (circle[0] as f64) - (x as f64);
    let dy = (circle[1] as f64) - (y as f64);
    let nz = -(circle[2] as f64);
    dy * (edges[0] as f64) - dx * (edges[1] as f64) >= nz
        && dy * (edges[2] as f64) - dx * (edges[3] as f64) >= nz
}

/// Computes the centroid bounding circle `[cx, cy, radius]` of grid triangle
/// `(va, vb, vc)` using exact retail `u32 as f64` mixed-precision rounding
/// (`Fs_Circle` / `Gn_Circle` / `Grid_NewCell` / `Tb_CellB`).
pub fn triangle_bounding_circle(
    va: [u32; 2],
    vb: [u32; 2],
    vc: [u32; 2],
    scale: [f32; 2],
    origin: [f32; 2],
) -> [f32; 3] {
    let third = THIRD_F32 as f64;
    let sx = scale[0] as f64;
    let sy = scale[1] as f64;
    let ox = origin[0] as f64;
    let oy = origin[1] as f64;

    let ax = (va[0] as f64) * sx + ox;
    let ay = (va[1] as f64) * sy + oy;
    let bx = ((vb[0] as f64) * sx + ox) as f32;
    let by = ((vb[1] as f64) * sy + oy) as f32;
    let cx = ((vc[0] as f64) * sx + ox) as f32;
    let cy = ((vc[1] as f64) * sy + oy) as f32;

    let mx = ((((cx as f64) + (bx as f64)) + ax) * third) as f32;
    let my = ((((cy as f64) + (by as f64)) + ay) * third) as f32;

    let day = (ay - (my as f64)) as f32;
    let dax = ax - (mx as f64);
    let mut r = dax * dax + (day as f64) * (day as f64);

    let dbx = (bx as f64) - (mx as f64);
    let dby = (by as f64) - (my as f64);
    let rb = (dbx * dbx + dby * dby) as f32;
    r = if r > (rb as f64) { r } else { rb as f64 };

    let dcx = (cx as f64) - (mx as f64);
    let dcy = (cy as f64) - (my as f64);
    let rc = (dcx * dcx + dcy * dcy) as f32;
    r = if r > (rc as f64) { r } else { rc as f64 };

    [mx, my, openkor_math::safe_sqrt(r) as f32]
}

/// Computes the centroid bounding circle `[cx, cy, radius]` for `TGridMesh_Build`
/// `Tb_CellA`: all six vertex coordinates rounded to `f32`, centroid `mx` kept in `f64`,
/// and `ay - my` kept in `f64`.
pub fn triangle_bounding_circle_rounded_a(
    va: [u32; 2],
    vb: [u32; 2],
    vc: [u32; 2],
    scale: [f32; 2],
    origin: [f32; 2],
) -> [f32; 3] {
    let third = THIRD_F32 as f64;
    let sx = scale[0] as f64;
    let sy = scale[1] as f64;
    let ox = origin[0] as f64;
    let oy = origin[1] as f64;

    let ax = ((va[0] as f64) * sx + ox) as f32;
    let ay = ((va[1] as f64) * sy + oy) as f32;
    let bx = ((vb[0] as f64) * sx + ox) as f32;
    let by = ((vb[1] as f64) * sy + oy) as f32;
    let cx = ((vc[0] as f64) * sx + ox) as f32;
    let cy = ((vc[1] as f64) * sy + oy) as f32;

    let mx = (((cx as f64) + (bx as f64)) + (ax as f64)) * third;
    let my = ((((cy as f64) + (by as f64)) + (ay as f64)) * third) as f32;

    let day = (ay as f64) - (my as f64);
    let dax = (ax as f64) - mx;
    let mut r = dax * dax + day * day;

    let dbx = (bx as f64) - mx;
    let dby = (by as f64) - (my as f64);
    let rb = (dbx * dbx + dby * dby) as f32;
    r = if r > (rb as f64) { r } else { rb as f64 };

    let dcx = (cx as f64) - mx;
    let dcy = (cy as f64) - (my as f64);
    let rc = (dcx * dcx + dcy * dcy) as f32;
    r = if r > (rc as f64) { r } else { rc as f64 };

    [mx as f32, my, openkor_math::safe_sqrt(r) as f32]
}

/// Computes the midpoint height error `|avg(h_a, h_c) - h_mid|` for `Grid_NewCell`,
/// preserving `-0.0` sign bit via `if d < 0.0 { d = -d; }`.
#[inline]
pub fn cell_height_error(h_a: f32, h_c: f32, h_mid: f32) -> f32 {
    let h = (((h_c as f64) + (h_a as f64)) * 0.5_f64) as f32;
    let mut d = (h as f64) - (h_mid as f64);
    if d < 0.0 {
        d = -d;
    }
    d as f32
}

#[inline]
fn far_wedge_hit(cam: &CameraView, node: &RefNode, f32_far_wedge: bool) -> bool {
    if f32_far_wedge {
        let [px, py, pz] = node.circle;
        let exf = ((px as f64) - (cam.cam_pos[0] as f64)) as f32 as f64;
        let eyf = ((py as f64) - (cam.cam_pos[1] as f64)) as f32 as f64;
        let mz = (-pz) as f64;
        eyf * (cam.far_edges[0] as f64) - exf * (cam.far_edges[1] as f64) >= mz
            && eyf * (cam.far_edges[2] as f64) - exf * (cam.far_edges[3] as f64) >= mz
    } else {
        point_in_wedge(node.circle, cam.cam_pos[0], cam.cam_pos[1], cam.far_edges)
    }
}

fn edge_priority_inner(cam: &CameraView, node: &RefNode, f32_far_wedge: bool) -> f64 {
    let [px, py, pz] = node.circle;
    let dy = (py as f64) - (cam.cam_pos[1] as f64);
    let dx = (px as f64) - (cam.cam_pos[0] as f64);
    let dd = openkor_math::safe_sqrt(dx * dx + dy * dy) - (pz as f64);
    if dd > 0.0 {
        // `dd > 0.0` guarantees `d` is non-NaN, so `<` matches `!(>=)`.
        let d = dd as f32;
        if d > 1500.0 {
            return EDGE_FAR_EPS / (d as f64);
        }
        if d < 50.0 {
            return 1000.0;
        }
        if !point_in_wedge(node.circle, cam.cam_pos[0], cam.cam_pos[1], cam.near_edges) {
            return EDGE_FAR_EPS / (d as f64);
        }
        if node.depth < 8 {
            return 10.0 / ((d as f64) + 1.0);
        }
        let base = (node.weight as f64) / (d as f64) + EDGE_BIAS;
        if d < 500.0 {
            return base;
        }
        if far_wedge_hit(cam, node, f32_far_wedge) {
            base
        } else {
            base * 0.5
        }
    } else {
        1000.0
    }
}

/// Computes an edge node's refinement priority (`GridCamera_NodePriority`).
#[inline]
pub fn edge_node_priority(cam: &CameraView, node: &RefNode) -> f64 {
    edge_priority_inner(cam, node, true)
}

/// Computes the combined edge priority of node `a` (rounded to `f32`) and optional
/// node `b` (`GridCamera_PairPriority`).
#[inline]
pub fn edge_pair_priority(cam: &CameraView, a: &RefNode, b: Option<&RefNode>) -> f64 {
    let pa = edge_node_priority(cam, a) as f32;
    let pb = b.map_or(0.0, |node_b| edge_node_priority(cam, node_b));
    if (pa as f64) > pb { pa as f64 } else { pb }
}

fn cell_priority_inner(
    cam: &CameraView,
    node: &RefNode,
    deepest_level: u32,
    f32_far_wedge: bool,
) -> f64 {
    if node.depth >= deepest_level {
        return 0.0;
    }
    let [px, py, pz] = node.circle;
    let dy = (py as f64) - (cam.cam_pos[1] as f64);
    let dx = (px as f64) - (cam.cam_pos[0] as f64);
    let dd = openkor_math::safe_sqrt(dx * dx + dy * dy) - (pz as f64);
    if dd > 0.0 {
        let d = dd as f32;
        if d > 1500.0 {
            return 0.0;
        }
        if d < 50.0 {
            return 1000.0;
        }
        if !point_in_wedge(node.circle, cam.cam_pos[0], cam.cam_pos[1], cam.near_edges) {
            return 0.0;
        }
        if node.depth < 8 {
            return 10.0 / ((d as f64) + 1.0);
        }
        if d < 500.0 || far_wedge_hit(cam, node, f32_far_wedge) {
            (node.weight as f64) / (d as f64)
        } else {
            ((node.weight as f64) * 0.5) / (d as f64)
        }
    } else {
        1000.0
    }
}

/// Unified cell split priority for `GridMesh_Reprioritise`, `Grid_RefreshPriorities`,
/// and `Grid_NewCell`.
#[inline]
pub fn cell_node_priority(cam: &CameraView, node: &RefNode, deepest_level: u32) -> f32 {
    cell_priority_inner(cam, node, deepest_level, false) as f32
}

/// Cell priority for `TGridCamera_NodePriority` (returns `f64`, uses `f32`-truncated
/// `exf`/`eyf` deltas for the far-wedge check).
#[inline]
pub fn tgrid_cell_node_priority(cam: &CameraView, node: &RefNode, deepest_level: u32) -> f64 {
    cell_priority_inner(cam, node, deepest_level, true)
}

/// Computes the unrounded `f64` work-edge priority used in `Grid_RefreshPriorities`
/// so C++ preserves retail `c->score != pri` (`f32 != f64`) update triggers.
#[inline]
pub fn work_edge_refresh_priority(
    cam: &CameraView,
    info0: &RefNode,
    info1: Option<&RefNode>,
) -> f64 {
    if let Some(node1) = info1 {
        edge_pair_priority(cam, info0, Some(node1))
    } else {
        let pri = edge_node_priority(cam, info0);
        if pri > 0.0 { pri } else { 0.0 }
    }
}

/// Computes the initial work-queue score for `Grid_NewSplit` (paired or single).
pub fn split_node_priority(cam: &CameraView, info0: &RefNode, info1: Option<&RefNode>) -> f32 {
    if let Some(node1) = info1 {
        let p = edge_priority_inner(cam, info0, false) as f32;
        let q = edge_node_priority(cam, node1) as f32;
        if p > q { p } else { q }
    } else {
        let p = edge_priority_inner(cam, info0, false);
        let clamped = if p > 0.0 { p } else { 0.0 };
        clamped as f32
    }
}

/// Decides one refinement step of `GridMesh_Refine50` using the exact retail
/// `0.0002_f64` threshold and unsigned `cell_count <= max_dist`.
#[inline]
pub fn refine50_step(
    top_work_score: f32,
    top_deferred_prio: f32,
    cell_count: u32,
    max_dist: u32,
) -> RefineAction {
    if top_deferred_prio > top_work_score {
        if (top_deferred_prio as f64) >= REFINE50_MIN_PRIO && cell_count <= max_dist {
            RefineAction::ForceSplit
        } else {
            RefineAction::RemoveEdge
        }
    } else {
        RefineAction::Stop
    }
}

/// Computes `[u0, v0, u1, v1]` texture coordinates for a terrain vertex during
/// `GridMesh_Frame` dirty-UV updates, preserving `yf = y as f32` before `v1`.
#[inline]
pub fn dirty_vertex_uvs(coord_x: u32, coord_y: u32, center_x: f32, center_y: f32) -> [f32; 4] {
    let third = THIRD_F32 as f64;
    let x = (coord_x as f64) - (center_x as f64);
    let u0 = (x * 0.125_f64) as f32;
    let y = (coord_y as f64) - (center_y as f64);
    let yf = y as f32;
    let v0 = (y * 0.125_f64) as f32;
    let u1 = (x * third) as f32;
    let v1 = ((yf as f64) * third) as f32;
    [u0, v0, u1, v1]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_camera() -> CameraView {
        let (ns, nc) = (60.0_f32.to_radians().sin(), 60.0_f32.to_radians().cos());
        let (fs, fc) = (30.0_f32.to_radians().sin(), 30.0_f32.to_radians().cos());
        CameraView {
            cam_pos: [100.0, 200.0],
            near_edges: [ns, nc, ns, -nc],
            far_edges: [fs, fc, fs, -fc],
        }
    }

    #[test]
    fn normalize_midpoint_and_is_fine() {
        let n = normalize_direction_raw([3.0, 4.0, 0.0]);
        assert!((n[0] - 0.6).abs() < 1e-6);
        assert!((n[1] - 0.8).abs() < 1e-6);
        assert_eq!(n[2], 0.0);

        let zero_n = normalize_direction_raw([0.0, 0.0, 0.0]);
        assert!(zero_n.iter().all(|c| c.is_nan()));

        assert_eq!(grid_coord_midpoint(0, 256), 128);
        assert_eq!(grid_coord_midpoint(3, 4), 3);
        assert!(!is_fine_depth(0));
        assert!(!is_fine_depth(9));
        assert!(is_fine_depth(10));
        assert!(is_fine_depth(u32::MAX));
    }

    #[test]
    fn circle_outside_and_point_in_wedge_boundaries() {
        let c = [10.0, 20.0, 5.0];
        assert_eq!(circle_outside(c, 10.0, 20.0), 0.0);
        assert_eq!(circle_outside(c, 13.0, 24.0), 0.0);
        assert!((circle_outside(c, 16.0, 28.0) - 5.0).abs() < 1e-12);
        assert_eq!(circle_outside([f32::NAN, 0.0, 1.0], 0.0, 0.0), 0.0);

        let cam = test_camera();
        assert!(point_in_wedge(
            [100.0, 500.0, 10.0],
            cam.cam_pos[0],
            cam.cam_pos[1],
            cam.near_edges
        ));
        assert!(!point_in_wedge(
            [100.0, -500.0, 10.0],
            cam.cam_pos[0],
            cam.cam_pos[1],
            cam.near_edges
        ));
        assert!(!point_in_wedge(
            [f32::NAN, 500.0, 10.0],
            cam.cam_pos[0],
            cam.cam_pos[1],
            cam.near_edges
        ));
    }

    #[test]
    fn bounding_circle_and_cell_height_error_preserve_retail_rounding_and_neg_zero() {
        // Check exact max-vertex selection across va, vb, vc (scalene triangles where each vertex dominates)
        let c_a = triangle_bounding_circle([100, 0], [0, 0], [0, 1], [1.0, 1.0], [0.0, 0.0]);
        assert!((c_a[0] - 33.333336).abs() < 1e-4);
        assert!((c_a[2] - (66.666664_f32.hypot(0.33333334))).abs() < 1e-3);

        let c_b = triangle_bounding_circle([0, 0], [100, 0], [0, 1], [1.0, 1.0], [0.0, 0.0]);
        assert!((c_b[2] - c_a[2]).abs() < 1e-4);

        let c_c = triangle_bounding_circle([0, 0], [0, 1], [100, 0], [1.0, 1.0], [0.0, 0.0]);
        assert!((c_c[2] - c_a[2]).abs() < 1e-4);

        // Verify `triangle_bounding_circle_rounded_a` differs from `triangle_bounding_circle`
        // when vertex `va` world coordinate loses precision upon `f32` truncation.
        let c_ra = triangle_bounding_circle_rounded_a(
            [1, 1],
            [257, 1],
            [1, 257],
            [3.891_050_6, 3.891_050_6],
            [-1500.0, -1500.0],
        );
        let c_rb = triangle_bounding_circle(
            [1, 1],
            [257, 1],
            [1, 257],
            [3.891_050_6, 3.891_050_6],
            [-1500.0, -1500.0],
        );
        assert_ne!(c_ra[2].to_bits(), c_rb[2].to_bits());
        assert!((c_ra[2] - c_rb[2]).abs() < 1e-3);

        let neg_zero = cell_height_error(-0.0, -0.0, 0.0);
        assert_eq!(neg_zero.to_bits(), (-0.0_f32).to_bits());
        assert_eq!(cell_height_error(10.0, 20.0, 12.5), 2.5);
        assert_eq!(cell_height_error(10.0, 20.0, 18.0), 3.0);
    }

    #[test]
    fn priority_bands_for_edge_cell_work_refresh_and_split() {
        let cam = test_camera();

        let inside = RefNode {
            circle: [100.0, 200.0, 25.0],
            weight: 4.0,
            depth: 9,
        };
        assert_eq!(edge_node_priority(&cam, &inside), 1000.0);
        assert_eq!(cell_node_priority(&cam, &inside, 12), 1000.0);

        let too_deep = RefNode {
            depth: 12,
            ..inside
        };
        assert_eq!(cell_node_priority(&cam, &too_deep, 12), 0.0);
        assert_eq!(edge_node_priority(&cam, &too_deep), 1000.0);

        let near = RefNode {
            circle: [100.0, 240.0, 5.0],
            weight: 4.0,
            depth: 9,
        };
        assert_eq!(edge_node_priority(&cam, &near), 1000.0);
        assert_eq!(cell_node_priority(&cam, &near, 12), 1000.0);

        let very_far = RefNode {
            circle: [100.0, 2000.0, 10.0],
            weight: 4.0,
            depth: 9,
        };
        let d_far = 1790.0_f32 as f64;
        assert_eq!(edge_node_priority(&cam, &very_far), EDGE_FAR_EPS / d_far);
        assert_eq!(cell_node_priority(&cam, &very_far, 12), 0.0);

        let behind = RefNode {
            circle: [100.0, 0.0, 10.0],
            weight: 4.0,
            depth: 9,
        };
        assert_eq!(edge_node_priority(&cam, &behind), EDGE_FAR_EPS / 190.0);
        assert_eq!(cell_node_priority(&cam, &behind, 12), 0.0);

        let mid_shallow = RefNode {
            circle: [100.0, 410.0, 10.0],
            weight: 4.0,
            depth: 5,
        };
        assert_eq!(edge_node_priority(&cam, &mid_shallow), 10.0 / 201.0);
        assert_eq!(
            cell_node_priority(&cam, &mid_shallow, 12),
            (10.0 / 201.0) as f32
        );
        assert_eq!(
            tgrid_cell_node_priority(&cam, &mid_shallow, 12),
            10.0 / 201.0
        );
        assert_ne!(
            tgrid_cell_node_priority(&cam, &mid_shallow, 12),
            cell_node_priority(&cam, &mid_shallow, 12) as f64
        );
        assert_eq!(tgrid_cell_node_priority(&cam, &too_deep, 12), 0.0);
        assert_eq!(tgrid_cell_node_priority(&cam, &inside, 12), 1000.0);
        assert_eq!(tgrid_cell_node_priority(&cam, &very_far, 12), 0.0);

        // 50 <= d < 500, depth >= 8, positive weight (unhalved)
        let mid_deep = RefNode {
            circle: [100.0, 410.0, 10.0],
            weight: 8.0,
            depth: 9,
        };
        assert_eq!(edge_node_priority(&cam, &mid_deep), 8.0 / 200.0 + EDGE_BIAS);
        assert_eq!(
            cell_node_priority(&cam, &mid_deep, 12),
            (8.0 / 200.0) as f32
        );

        // d >= 500, depth >= 8, directly ahead -> inside far_edges (unhalved)
        let ahead_far = RefNode {
            circle: [100.0, 910.0, 10.0],
            weight: 14.0,
            depth: 10,
        };
        assert_eq!(
            edge_node_priority(&cam, &ahead_far),
            14.0 / 700.0 + EDGE_BIAS
        );
        assert_eq!(
            cell_node_priority(&cam, &ahead_far, 12),
            (14.0 / 700.0) as f32
        );

        // 500 <= d <= 1500, depth >= 8, inside near wedge & outside far wedge (halved)
        let side_far = RefNode {
            circle: [600.0, 700.0, 10.0],
            weight: 12.0,
            depth: 10,
        };
        let d_sf = ((500.0_f64.hypot(500.0) - 10.0) as f32) as f64;
        let expected_edge = (12.0 / d_sf + EDGE_BIAS) * 0.5;
        let expected_cell = ((12.0 * 0.5) / d_sf) as f32;
        assert!((edge_node_priority(&cam, &side_far) - expected_edge).abs() < 1e-12);
        assert_eq!(cell_node_priority(&cam, &side_far, 12), expected_cell);
        assert_eq!(tgrid_cell_node_priority(&cam, &ahead_far, 12), 14.0 / 700.0);
        assert_eq!(
            tgrid_cell_node_priority(&cam, &side_far, 12),
            (12.0 * 0.5) / d_sf
        );

        let w_single = work_edge_refresh_priority(&cam, &mid_shallow, None);
        assert_eq!(w_single, 10.0 / 201.0);
        assert_ne!((w_single as f32) as f64, w_single);
        assert_eq!(
            work_edge_refresh_priority(&cam, &side_far, Some(&mid_deep)),
            edge_pair_priority(&cam, &side_far, Some(&mid_deep))
        );

        let neg_weight = RefNode {
            circle: [100.0, 410.0, 10.0],
            weight: -50.0,
            depth: 10,
        };
        assert_eq!(work_edge_refresh_priority(&cam, &neg_weight, None), 0.0);
        assert_eq!(split_node_priority(&cam, &neg_weight, None), 0.0);
        assert_eq!(edge_pair_priority(&cam, &neg_weight, None), 0.0);
        // Paired split_node_priority: picks q > p, and does NOT clamp negative pair to 0.0
        assert_eq!(
            split_node_priority(&cam, &side_far, Some(&mid_deep)),
            edge_node_priority(&cam, &mid_deep) as f32
        );
        assert!(split_node_priority(&cam, &neg_weight, Some(&neg_weight)) < 0.0);

        let nan_node = RefNode {
            circle: [f32::NAN, 410.0, 10.0],
            weight: 4.0,
            depth: 9,
        };
        assert_eq!(edge_node_priority(&cam, &nan_node), 1000.0);
        assert_eq!(cell_node_priority(&cam, &nan_node, 12), 1000.0);
        assert_eq!(
            split_node_priority(&cam, &nan_node, Some(&mid_shallow)),
            1000.0
        );
    }

    #[test]
    fn refine50_distinguishes_f32_vs_f64_0002_threshold_and_unsigned_max_dist() {
        assert_eq!(
            refine50_step(0.0, 0.0002_f32, 100, 3000),
            RefineAction::RemoveEdge
        );
        let above = f32::from_bits(0.0002_f32.to_bits() + 1);
        assert!((above as f64) >= REFINE50_MIN_PRIO);
        assert_eq!(
            refine50_step(0.0, above, 3000, 3000),
            RefineAction::ForceSplit
        );
        assert_eq!(
            refine50_step(0.0, above, 3001, 3000),
            RefineAction::RemoveEdge
        );
        assert_eq!(refine50_step(1.0, 1.0, 100, 3000), RefineAction::Stop);
        assert_eq!(refine50_step(1.0, f32::NAN, 100, 3000), RefineAction::Stop);
    }

    #[test]
    fn dirty_vertex_uvs_matches_retail_yf_truncation() {
        // y = 257.0 - 0.1_f32 loses precision in f32, shifting v1 by 1 ULP vs unrounded y * third.
        let uvs = dirty_vertex_uvs(257, 257, 0.1_f32, 0.1_f32);
        let x = 257.0_f64 - (0.1_f32 as f64);
        let without_yf = (x * (THIRD_F32 as f64)) as f32;
        assert_eq!(uvs[2].to_bits(), 0x42ab_4445);
        assert_eq!(uvs[3].to_bits(), 0x42ab_4444);
        assert_ne!(uvs[3].to_bits(), without_yf.to_bits());
        assert_eq!(uvs[0], (x * 0.125_f64) as f32);
        assert_eq!(uvs[1], (x * 0.125_f64) as f32);
    }
}
