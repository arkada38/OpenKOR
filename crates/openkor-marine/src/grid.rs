//! Marine grid defaults, camera tracking, random direction noise table,
//! initial checkerboard mesh topology, and recursive boundary trimming
//! (`src/marine/marine_grid.cpp` and `src/marine/mesh_construct.cpp`).

use openkor_math::{Vec3, safe_sqrt};

use crate::config::MARINE_PI_APPROX;
use crate::{le_or_unordered, lt_or_unordered};

const RANDOM_UNIT: f32 = 3.051_851e-5_f32;
const TRACK_UPPER: f32 = 256.0_f32;
const TRACK_LOWER: f32 = -256.0_f32;
const GRID_RESOLUTION: f32 = 0.002_f32;
const HALF: f32 = 0.5_f32;
const TRIM_MAX_DEPTH: u32 = 10;

/// Boundary neighbor sentinel in [`TriangleNeighbors`].
pub const NO_NEIGHBOR: u32 = u32::MAX;

/// Base scalar defaults applied by `MarineGrid_ConstructBase`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridBaseDefaults {
    pub wave_len_x: f32,
    pub wave_len_y: f32,
    pub sin_angle: f32,
    pub cos_angle: f32,
    pub normal_z: f32,
    pub uv_scale_x: f32,
    pub uv_scale_y: f32,
    pub far_dist: f32,
}

impl GridBaseDefaults {
    #[must_use]
    pub const fn retail() -> Self {
        Self {
            wave_len_x: 0.0,
            wave_len_y: 0.0,
            sin_angle: 0.0,
            cos_angle: 1.0,
            normal_z: 1.0,
            uv_scale_x: 10.0,
            uv_scale_y: 10.0,
            far_dist: 3000.0,
        }
    }
}

/// Retail quality scale factor (`MarineGrid_QualityScale`, constantly `1.0`).
#[inline]
#[must_use]
pub const fn quality_scale(_distance: f32, _range: f32) -> f64 {
    1.0_f64
}

/// Computes the desired refinement work budget (`MarineGrid_DesiredWork`).
///
/// Preserves the retail `((dx*dx + dy*dy) + camera.z) + camera.z` radicand
/// evaluated through [`safe_sqrt`] and signed `i32` budget.
#[must_use]
pub fn desired_work(camera: Vec3, center_x: f32, center_y: f32, budget: i32) -> u32 {
    let dx = f64::from(camera.x) - f64::from(center_x);
    let dy = f64::from(camera.y) - f64::from(center_y);
    let distance =
        safe_sqrt(((dx * dx + dy * dy) + f64::from(camera.z)) + f64::from(camera.z)) as f32;
    (quality_scale(distance, 4096.0_f32) * f64::from(budget)) as i64 as u32
}

/// Camera tracking input and in/out origin state (`MarineGrid_TrackCamera`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraTrackState {
    pub cur_u: f32,
    pub cur_v: f32,
    pub origin_u: f32,
    pub origin_v: f32,
}

/// Updates clamped grid cursor `(cur_u, cur_v)` and snaps `(origin_u, origin_v)`
/// when camera drift exceeds `±256 * step` (`MarineGrid_TrackCamera`).
///
/// Preserves the retail lower-Y threshold using `step_x * -256.0`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn track_camera(
    position: Vec3,
    min_x: f32,
    min_y: f32,
    step_x: f32,
    step_y: f32,
    width_samples: u32,
    height_samples: u32,
    origin_u: f32,
    origin_v: f32,
) -> CameraTrackState {
    let mut cur_u = ((f64::from(position.x) - f64::from(min_x)) / f64::from(step_x)) as f32;
    let mut cur_v = ((f64::from(position.y) - f64::from(min_y)) / f64::from(step_y)) as f32;

    let width_bound = f64::from(width_samples);
    if lt_or_unordered(width_bound, f64::from(cur_u)) {
        cur_u = width_bound as f32;
    }
    let height_bound = f64::from(height_samples);
    if lt_or_unordered(height_bound, f64::from(cur_v)) {
        cur_v = height_bound as f32;
    }
    if lt_or_unordered(cur_u, 0.0_f32) {
        cur_u = 0.0_f32;
    }
    if lt_or_unordered(cur_v, 0.0_f32) {
        cur_v = 0.0_f32;
    }

    let mut next_origin_u = origin_u;
    let delta_u = f64::from(cur_u) - f64::from(origin_u);
    if delta_u > f64::from(step_x) * f64::from(TRACK_UPPER)
        || lt_or_unordered(delta_u, f64::from(step_x) * f64::from(TRACK_LOWER))
    {
        next_origin_u = cur_u;
    }

    let mut next_origin_v = origin_v;
    let delta_v = f64::from(cur_v) - f64::from(origin_v);
    // Retail lower Y threshold intentionally uses step_x rather than step_y.
    if delta_v > f64::from(step_y) * f64::from(TRACK_UPPER)
        || lt_or_unordered(delta_v, f64::from(step_x) * f64::from(TRACK_LOWER))
    {
        next_origin_v = cur_v;
    }

    CameraTrackState {
        cur_u,
        cur_v,
        origin_u: next_origin_u,
        origin_v: next_origin_v,
    }
}

/// Host 15-bit PRNG seam matching retail `srand`/`rand` (`0..=32767`).
pub trait MarineRng {
    fn srand(&mut self, seed: u32);
    fn rand_i32(&mut self) -> i32;
}

/// 514-entry random direction, permutation, and phase-angle table
/// (`MarineGrid_BuildRandomDirections`).
///
/// Sized for 256 base entries plus the retail 258-entry copy (repeating the
/// first two records) without out-of-bounds access.
#[derive(Debug, Clone, PartialEq)]
pub struct RandomDirectionTable {
    pub dirs: [[f32; 3]; 514],
    pub perm: [u32; 514],
    pub angles: [f32; 514],
}

impl Default for RandomDirectionTable {
    fn default() -> Self {
        Self {
            dirs: [[0.0; 3]; 514],
            perm: [0; 514],
            angles: [0.0; 514],
        }
    }
}

/// Populates `storage` in place in exact retail `rand()` draw order
/// (`MarineGrid_BuildRandomDirections`).
///
/// Preserves cross-call `storage.perm[256]` persistence entering the
/// `i = 256, 254, ..., 2` swap loop.
pub fn build_random_directions(
    seed: u32,
    rng: &mut impl MarineRng,
    storage: &mut RandomDirectionTable,
) {
    build_random_directions_parts(
        seed,
        rng,
        &mut storage.dirs,
        &mut storage.perm,
        &mut storage.angles,
    );
}

/// In-place field-slice variant of [`build_random_directions`] avoiding large
/// table copies across boundaries.
pub fn build_random_directions_parts(
    seed: u32,
    rng: &mut impl MarineRng,
    dirs: &mut [[f32; 3]; 514],
    perm: &mut [u32; 514],
    angles: &mut [f32; 514],
) {
    rng.srand(seed);
    let unit = f64::from(RANDOM_UNIT);
    for i in 0..256_usize {
        let (x, y, z, length) = loop {
            let first = (f64::from(rng.rand_i32()) * unit) as f32;
            let second = (f64::from(rng.rand_i32()) * unit) as f32;
            let third = (f64::from(rng.rand_i32()) * unit) as f32;
            let fourth = (f64::from(rng.rand_i32()) * unit) as f32;
            let fifth = f64::from(rng.rand_i32()) * unit;
            let x = (f64::from(fourth) - fifth) as f32;
            let y = (f64::from(second) - f64::from(third)) as f32;
            let sixth = f64::from(rng.rand_i32()) * unit - f64::from(first);
            let z = sixth as f32;
            let squared =
                (sixth * f64::from(z) + f64::from(y) * f64::from(y)) + f64::from(x) * f64::from(x);
            if le_or_unordered(squared, 1.0_f64) {
                break (x, y, z, safe_sqrt(squared) as f32);
            }
        };
        let radius = f64::from(rng.rand_i32()) * unit;
        let scaled = f64::from(MARINE_PI_APPROX) * radius;
        angles[i] = (scaled + scaled) as f32;
        let len_f64 = f64::from(length);
        dirs[i] = [
            (f64::from(x) / len_f64) as f32,
            (f64::from(y) / len_f64) as f32,
            (f64::from(z) / len_f64) as f32,
        ];
    }

    for (i, slot) in perm.iter_mut().enumerate().take(256_usize) {
        *slot = i as u32;
    }
    // Retail intentionally starts at i = 256 (preserving prior perm[256] across calls).
    let mut i = 256_usize;
    while i > 0 {
        let index = rng.rand_i32().rem_euclid(256) as usize;
        perm.swap(i, index);
        i -= 2;
    }

    // Retail copies 258 entries starting at 0 into 256..514 (entries 256..258 repeat 0..2).
    for i in 0..258_usize {
        perm[256 + i] = perm[i];
        dirs[256 + i] = dirs[i];
        angles[256 + i] = angles[i];
    }
}

/// Grid dimensions, world bounds, and step sizes computed by `MarineMesh_ConstructGrid`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InitialGridSpec {
    pub nx: u32,
    pub ny: u32,
    pub cells: u32,
    pub vertices: u32,
    pub triangles: u32,
    pub sx: u32,
    pub sy: u32,
    pub min_x: f32,
    pub max_x: f32,
    pub min_y: f32,
    pub max_y: f32,
    pub step_x: f32,
    pub step_y: f32,
}

/// Computes initial grid dimensions and world bounds with checked arithmetic.
///
/// Returns `None` on non-finite, non-positive, or overflowing dimensions.
#[must_use]
pub fn compute_initial_grid_spec(
    center_x: f32,
    center_y: f32,
    width: f32,
    height: f32,
) -> Option<InitialGridSpec> {
    if !width.is_finite()
        || !height.is_finite()
        || !center_x.is_finite()
        || !center_y.is_finite()
        || width <= 0.0
        || height <= 0.0
    {
        return None;
    }
    let nx_f = (f64::from(width) * f64::from(GRID_RESOLUTION)).ceil();
    let ny_f = (f64::from(height) * f64::from(GRID_RESOLUTION)).ceil();
    if !(1.0..=u32::MAX as f64).contains(&nx_f) || !(1.0..=u32::MAX as f64).contains(&ny_f) {
        return None;
    }
    let nx = nx_f as u32;
    let ny = ny_f as u32;
    let sx = nx.checked_mul(128)?;
    let sy = ny.checked_mul(128)?;
    let cells = nx.checked_mul(ny)?;
    let vertices = nx.checked_add(1)?.checked_mul(ny.checked_add(1)?)?;
    let triangles = cells.checked_mul(2)?;

    let half_w = f64::from(width) * f64::from(HALF);
    let half_h = f64::from(height) * f64::from(HALF);
    Some(InitialGridSpec {
        nx,
        ny,
        cells,
        vertices,
        triangles,
        sx,
        sy,
        min_x: (f64::from(center_x) - half_w) as f32,
        max_x: (half_w + f64::from(center_x)) as f32,
        min_y: (f64::from(center_y) - half_h) as f32,
        max_y: (half_h + f64::from(center_y)) as f32,
        step_x: (f64::from(width) / f64::from(sx)) as f32,
        step_y: (f64::from(height) / f64::from(sy)) as f32,
    })
}

/// Grid sample coordinate `(x, y)` for an initial mesh vertex.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GridPointCoord {
    pub x: u32,
    pub y: u32,
}

/// Three column-major point indices `(a, b, c)` into `out_points`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TriangleVertexIndices {
    pub a: u32,
    pub b: u32,
    pub c: u32,
}

/// Triangle neighbor indices (`opp`, `left`, `right`), using [`NO_NEIGHBOR`] for boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TriangleNeighbors {
    pub opp: u32,
    pub left: u32,
    pub right: u32,
}

/// Validates `(nx, ny)` and exact output lengths, then emits column-major
/// vertex coordinates (`id = x * (ny + 1) + y`), checkerboard triangle vertex
/// indices, and symmetric neighbor links directly through callbacks.
///
/// Allows callers (including FFI writing into uninitialized C buffers) to
/// initialize output memory in place with zero intermediate heap allocations.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn emit_initial_grid_topology(
    nx: u32,
    ny: u32,
    points_len: usize,
    tris_len: usize,
    neighbors_len: usize,
    mut emit_point: impl FnMut(usize, GridPointCoord),
    mut emit_tri: impl FnMut(usize, TriangleVertexIndices),
    mut emit_neighbor: impl FnMut(usize, TriangleNeighbors),
) -> bool {
    if nx == 0 || ny == 0 || nx.checked_mul(128).is_none() || ny.checked_mul(128).is_none() {
        return false;
    }
    let Some(stride_y) = ny.checked_add(1) else {
        return false;
    };
    let Some(vertices) = nx.checked_add(1).and_then(|v| v.checked_mul(stride_y)) else {
        return false;
    };
    let Some(triangles) = nx.checked_mul(ny).and_then(|c| c.checked_mul(2)) else {
        return false;
    };
    let (Ok(v_len), Ok(t_len)) = (usize::try_from(vertices), usize::try_from(triangles)) else {
        return false;
    };
    if points_len != v_len || tris_len != t_len || neighbors_len != t_len {
        return false;
    }

    // Column-major order matches retail self->points[id] insertion (x outer, y inner).
    let mut p_idx = 0_usize;
    for x in 0..=nx {
        for y in 0..=ny {
            emit_point(
                p_idx,
                GridPointCoord {
                    x: x * 128,
                    y: y * 128,
                },
            );
            p_idx += 1;
        }
    }

    let point_id = |x: u32, y: u32| -> u32 { x * stride_y + y };
    let col_stride = ny * 2;
    let mut at = 0_u32;
    for x in 1..=nx {
        for y in 1..=ny {
            let a = point_id(x - 1, y - 1);
            let b = point_id(x, y - 1);
            let c = point_id(x - 1, y);
            let d = point_id(x, y);
            let idx = at as usize;
            if ((x ^ y) & 1) == 0 {
                emit_tri(idx, TriangleVertexIndices { a: d, b, c: a });
                emit_tri(idx + 1, TriangleVertexIndices { a, b: c, c: d });
                emit_neighbor(
                    idx,
                    TriangleNeighbors {
                        opp: at + 1,
                        left: if x == nx {
                            NO_NEIGHBOR
                        } else {
                            at + col_stride
                        },
                        right: if y == 1 { NO_NEIGHBOR } else { at - 1 },
                    },
                );
                emit_neighbor(
                    idx + 1,
                    TriangleNeighbors {
                        opp: at,
                        left: if x == 1 {
                            NO_NEIGHBOR
                        } else {
                            at - col_stride + 1
                        },
                        right: if y == ny { NO_NEIGHBOR } else { at + 2 },
                    },
                );
            } else {
                emit_tri(idx, TriangleVertexIndices { a: b, b: a, c });
                emit_tri(idx + 1, TriangleVertexIndices { a: c, b: d, c: b });
                emit_neighbor(
                    idx,
                    TriangleNeighbors {
                        opp: at + 1,
                        left: if y == 1 { NO_NEIGHBOR } else { at - 1 },
                        right: if x == 1 { NO_NEIGHBOR } else { at - col_stride },
                    },
                );
                emit_neighbor(
                    idx + 1,
                    TriangleNeighbors {
                        opp: at,
                        left: if y == ny { NO_NEIGHBOR } else { at + 2 },
                        right: if x == nx {
                            NO_NEIGHBOR
                        } else {
                            at + col_stride + 1
                        },
                    },
                );
            }
            at += 2;
        }
    }
    true
}

/// Populates column-major vertex coordinates (`id = x * (ny + 1) + y`),
/// checkerboard triangle vertex indices, and symmetric neighbor links.
///
/// Returns `false` if dimensions overflow or output slice lengths do not match.
#[must_use]
pub fn fill_initial_grid_topology(
    nx: u32,
    ny: u32,
    out_points: &mut [GridPointCoord],
    out_tris: &mut [TriangleVertexIndices],
    out_neighbors: &mut [TriangleNeighbors],
) -> bool {
    emit_initial_grid_topology(
        nx,
        ny,
        out_points.len(),
        out_tris.len(),
        out_neighbors.len(),
        |i, pt| out_points[i] = pt,
        |i, tri| out_tris[i] = tri,
        |i, nbr| out_neighbors[i] = nbr,
    )
}

/// Live-query callback host for [`trim_grid`] (`MarineGrid_Trim`).
///
/// All branch and triangle handles are opaque non-zero tokens (`Option<usize>`),
/// queried live on every step so host mutations during `refine_branch` and
/// `create_edge` are always observed immediately.
pub trait MarineTrimHost {
    fn has_grid(&self) -> bool;
    fn on_missing_grid(&mut self);
    fn on_invalid_classification(&mut self);
    fn on_inconsistent_parent(&mut self);
    fn get_trim_limit(&self) -> u32;
    fn set_trim_limit(&mut self, limit: u32);
    fn cell_count(&self) -> u32;
    fn cell_child_a(&self, cell_index: u32) -> Option<usize>;
    fn cell_child_b(&self, cell_index: u32) -> Option<usize>;
    fn branch_tri(&self, branch: usize) -> Option<usize>;
    fn branch_child_a(&self, branch: usize) -> Option<usize>;
    fn branch_child_b(&self, branch: usize) -> Option<usize>;
    fn branch_parent(&self, branch: usize) -> Option<usize>;
    fn classify_triangle(&mut self, tri: usize) -> u32;
    fn triangle_depth(&self, tri: usize) -> u32;
    fn remove_node(&mut self, tri: usize);
    fn refine_branch(&mut self, branch: usize);
    fn drain_edges(&mut self);
    fn prune_vertices(&mut self);
    fn node_queue_head(&self) -> Option<usize>;
    fn node_queue_next(&self, node: usize) -> Option<usize>;
    fn node_has_edge(&self, node: usize) -> bool;
    fn node_left(&self, node: usize) -> Option<usize>;
    fn node_right(&self, node: usize) -> Option<usize>;
    fn node_group_parent(&self, node: usize) -> Option<usize>;
    fn create_edge(&mut self, edge: usize, replacement: Option<usize>);
}

fn trim_branch(host: &mut impl MarineTrimHost, branch: usize) -> bool {
    if let Some(tri) = host.branch_tri(branch) {
        let kind = host.classify_triangle(tri);
        if kind == 1 {
            host.remove_node(tri);
            return true;
        }
        if kind == 4 {
            return true;
        }
        if kind != 2 {
            host.on_invalid_classification();
            return false;
        }
        if host.triangle_depth(tri) >= TRIM_MAX_DEPTH {
            host.remove_node(tri);
            return true;
        }
        host.refine_branch(branch);
    }
    // Live-read child_a after refine_branch and child_b after recursing into child_a;
    // evaluate both unconditionally to match C++ `left & right`.
    let left = match host.branch_child_a(branch) {
        Some(child_a) => trim_branch(host, child_a),
        None => false,
    };
    let right = match host.branch_child_b(branch) {
        Some(child_b) => trim_branch(host, child_b),
        None => false,
    };
    left && right
}

/// Executes the retail `MarineGrid_Trim` algorithm against a live host.
pub fn trim_grid(host: &mut impl MarineTrimHost) {
    if !host.has_grid() {
        host.on_missing_grid();
    }
    let saved_limit = host.get_trim_limit();
    host.set_trim_limit(TRIM_MAX_DEPTH);

    let cells = host.cell_count();
    for i in 0..cells {
        if let Some(child_a) = host.cell_child_a(i) {
            let _ = trim_branch(host, child_a);
        }
        host.drain_edges();
        // Query child_b strictly after drain_edges() completes for child_a.
        if let Some(child_b) = host.cell_child_b(i) {
            let _ = trim_branch(host, child_b);
        }
        host.drain_edges();
    }

    host.set_trim_limit(saved_limit);

    let mut cur = host.node_queue_head();
    while let Some(node) = cur {
        let left = host.node_left(node);
        let right = host.node_right(node);
        if !host.node_has_edge(node)
            && (left.is_some() || right.is_some())
            && let Some(edge) = host.node_group_parent(node)
            && let (Some(a), Some(b)) = (host.branch_child_a(edge), host.branch_child_b(edge))
        {
            let bn = host.branch_tri(b);
            let an = host.branch_tri(a);
            let mut candidate = false;
            let mut replacement = None;
            if bn != Some(node) && an != Some(node) {
                host.on_inconsistent_parent();
            } else if an == Some(node) {
                match right {
                    None => {
                        candidate = left.is_some_and(|l| host.node_left(l).is_none());
                    }
                    Some(r) => {
                        if let Some(rr) = host.node_right(r) {
                            let r_parent = host.node_group_parent(r);
                            replacement = r_parent;
                            candidate = r_parent == host.node_group_parent(rr);
                        }
                    }
                }
            } else {
                match left {
                    None => {
                        candidate = right.is_some_and(|r| host.node_right(r).is_none());
                    }
                    Some(l) => {
                        if let Some(ll) = host.node_left(l) {
                            let l_parent = host.node_group_parent(l);
                            replacement = l_parent;
                            candidate = l_parent == host.node_group_parent(ll);
                        }
                    }
                }
            }
            if candidate {
                let extra = host.branch_parent(edge);
                let should_create = replacement.is_some()
                    || extra.is_some_and(|e| {
                        host.branch_child_a(e).is_none() || host.branch_child_b(e).is_none()
                    });
                if should_create {
                    host.create_edge(edge, replacement);
                }
            }
        }
        cur = host.node_queue_next(node);
    }

    host.drain_edges();
    host.prune_vertices();
}

#[cfg(test)]
mod tests {
    use super::*;

    struct LcgRng {
        state: u32,
        draws: u32,
    }

    impl LcgRng {
        fn new() -> Self {
            Self { state: 1, draws: 0 }
        }
    }

    impl MarineRng for LcgRng {
        fn srand(&mut self, seed: u32) {
            self.state = seed;
        }
        fn rand_i32(&mut self) -> i32 {
            self.draws += 1;
            self.state = self.state.wrapping_mul(214_013).wrapping_add(2_531_011);
            ((self.state >> 16) & 0x7fff) as i32
        }
    }

    #[test]
    fn desired_work_and_negative_z_safe_sqrt() {
        assert_eq!(
            desired_work(Vec3::new(0.0, 0.0, -50.0), 0.0, 0.0, 1500),
            1500
        );
        assert_eq!(
            desired_work(Vec3::new(10.0, 20.0, 5.0), 0.0, 0.0, -100),
            (-100_i64) as u32
        );
    }

    #[test]
    fn track_camera_clamps_and_uses_step_x_for_lower_y() {
        // step_x = 1.0, step_y = 10.0. delta_v = -300.0 is below step_x * -256 (-256),
        // even though it is above step_y * -256 (-2560) -> must snap origin_v!
        let st = track_camera(
            Vec3::new(100.0, 1000.0, 0.0),
            0.0,
            0.0,
            1.0,
            10.0,
            1000,
            1000,
            100.0,
            400.0, // cur_v = 100.0 -> delta_v = -300.0
        );
        assert_eq!(st.cur_u, 100.0);
        assert_eq!(st.cur_v, 100.0);
        assert_eq!(st.origin_u, 100.0);
        assert_eq!(st.origin_v, 100.0);

        // Out-of-bounds clamping to [0, samples]
        let clamped = track_camera(
            Vec3::new(-50.0, 99999.0, 0.0),
            0.0,
            0.0,
            1.0,
            1.0,
            512,
            256,
            0.0,
            256.0,
        );
        assert_eq!(clamped.cur_u, 0.0);
        assert_eq!(clamped.cur_v, 256.0);
    }

    #[test]
    fn random_directions_second_call_preserves_perm_256() {
        let mut table = RandomDirectionTable::default();
        let mut rng = LcgRng::new();
        build_random_directions(42, &mut rng, &mut table);
        assert!(rng.draws >= 256 * 7 + 128);
        // 258-entry copy mirrors 0..258 into 256..514
        for i in 0..258 {
            assert_eq!(table.perm[256 + i], table.perm[i]);
            assert_eq!(table.dirs[256 + i], table.dirs[i]);
            assert_eq!(table.angles[256 + i], table.angles[i]);
        }
        // Unit-length normalized directions
        for d in &table.dirs[..256] {
            let len = (f64::from(d[0]).powi(2) + f64::from(d[1]).powi(2) + f64::from(d[2]).powi(2))
                .sqrt();
            assert!((len - 1.0).abs() < 1e-5, "len={len}");
        }

        // Second call with a seed that swapped perm[0] carries perm[256] across calls
        // (verified explicitly against a pre-seeded perm[256] table).
        let mut table_a = RandomDirectionTable::default();
        table_a.perm[256] = 77;
        let mut rng_a = LcgRng::new();
        build_random_directions(42, &mut rng_a, &mut table_a);
        assert_ne!(table_a.perm, table.perm);
        assert_eq!(rng_a.draws, rng.draws);
        // Verify sequential second call picks up call #1's perm[256] (= perm[0])
        let (seed_with_swap, mut seq_table) = {
            let mut seed = 1_u32;
            loop {
                let mut candidate = RandomDirectionTable::default();
                let mut r = LcgRng::new();
                build_random_directions(seed, &mut r, &mut candidate);
                if candidate.perm[256] != 0 {
                    break (seed, candidate);
                }
                seed += 1;
            }
        };
        let first_perm = seq_table.perm;
        let mut r2 = LcgRng::new();
        build_random_directions(seed_with_swap, &mut r2, &mut seq_table);
        assert_ne!(seq_table.perm, first_perm);
    }

    #[test]
    fn retail_nonsquare_10x5_grid_topology_is_column_major_and_symmetric() {
        // 0.002f is slightly above 1/500, so ceil(4500 * 0.002f) == 10 and ceil(2000 * 0.002f) == 5.
        let spec = compute_initial_grid_spec(100.0, -50.0, 4500.0, 2000.0).expect("valid retail");
        assert_eq!(spec.nx, 10);
        assert_eq!(spec.ny, 5);
        assert_eq!(spec.cells, 50);
        assert_eq!(spec.vertices, 66);
        assert_eq!(spec.triangles, 100);
        assert_eq!(spec.sx, 10 * 128);
        assert_eq!(spec.sy, 5 * 128);

        let mut pts = vec![GridPointCoord::default(); spec.vertices as usize];
        let mut tris = vec![TriangleVertexIndices::default(); spec.triangles as usize];
        let mut nbrs = vec![TriangleNeighbors::default(); spec.triangles as usize];
        assert!(fill_initial_grid_topology(
            spec.nx, spec.ny, &mut pts, &mut tris, &mut nbrs
        ));

        // Verify column-major point ordering: x outer, y inner -> index x*(ny+1)+y
        let stride = spec.ny + 1;
        assert_eq!(pts[0], GridPointCoord { x: 0, y: 0 });
        assert_eq!(pts[1], GridPointCoord { x: 0, y: 128 });
        assert_eq!(pts[stride as usize], GridPointCoord { x: 128, y: 0 });
        assert_eq!(
            pts[(spec.vertices - 1) as usize],
            GridPointCoord {
                x: 10 * 128,
                y: 5 * 128
            }
        );

        // First cell (x=1, y=1): (1^1)&1 == 0 -> tri 0 is (d, b, a) = ((1,1), (1,0), (0,0))
        assert_eq!(
            tris[0],
            TriangleVertexIndices {
                a: stride + 1,
                b: stride,
                c: 0,
            }
        );

        // Verify strict adjacency symmetry across all 100 triangles
        for (i, n) in nbrs.iter().enumerate() {
            let idx = i as u32;
            assert_ne!(n.opp, NO_NEIGHBOR);
            assert_eq!(nbrs[n.opp as usize].opp, idx);
            if n.left != NO_NEIGHBOR {
                assert_eq!(nbrs[n.left as usize].right, idx);
            }
            if n.right != NO_NEIGHBOR {
                assert_eq!(nbrs[n.right as usize].left, idx);
            }
        }
    }

    #[test]
    fn grid_spec_and_topology_reject_invalid_and_overflow_inputs() {
        assert!(compute_initial_grid_spec(0.0, 0.0, 0.0, 100.0).is_none());
        assert!(compute_initial_grid_spec(0.0, 0.0, -10.0, 100.0).is_none());
        assert!(compute_initial_grid_spec(0.0, 0.0, f32::NAN, 100.0).is_none());
        assert!(compute_initial_grid_spec(0.0, 0.0, f32::INFINITY, 100.0).is_none());
        assert!(compute_initial_grid_spec(0.0, 0.0, 1e20, 100.0).is_none());

        let mut pts = Vec::new();
        let mut tris = Vec::new();
        let mut nbrs = Vec::new();
        assert!(!fill_initial_grid_topology(
            0, 1, &mut pts, &mut tris, &mut nbrs
        ));
        assert!(!fill_initial_grid_topology(
            1 << 26,
            1,
            &mut pts,
            &mut tris,
            &mut nbrs
        ));
        assert!(!fill_initial_grid_topology(
            2, 2, &mut pts, &mut tris, &mut nbrs
        ));
    }

    #[test]
    fn trim_grid_live_mutations_and_error_hooks() {
        #[derive(Default)]
        struct Branch {
            tri: Option<usize>,
            child_a: Option<usize>,
            child_b: Option<usize>,
            parent: Option<usize>,
        }
        #[derive(Default)]
        struct Node {
            kind: u32,
            depth: u32,
            has_edge: bool,
            left: Option<usize>,
            right: Option<usize>,
            group_parent: Option<usize>,
        }
        struct MockTrimHost {
            has_grid: bool,
            missing_grid_calls: u32,
            invalid_class_calls: u32,
            inconsistent_parent_calls: u32,
            trim_limit: u32,
            observed_trim_limit_during_classify: u32,
            branches: Vec<Branch>, // 1-based handles
            nodes: Vec<Node>,      // 1-based handles
            queue: Vec<usize>,
            removed: Vec<usize>,
            created_edges: Vec<(usize, Option<usize>)>,
            drain_calls: u32,
            prune_calls: u32,
        }
        impl MarineTrimHost for MockTrimHost {
            fn has_grid(&self) -> bool {
                self.has_grid
            }
            fn on_missing_grid(&mut self) {
                self.missing_grid_calls += 1;
            }
            fn on_invalid_classification(&mut self) {
                self.invalid_class_calls += 1;
            }
            fn on_inconsistent_parent(&mut self) {
                self.inconsistent_parent_calls += 1;
            }
            fn get_trim_limit(&self) -> u32 {
                self.trim_limit
            }
            fn set_trim_limit(&mut self, limit: u32) {
                self.trim_limit = limit;
            }
            fn cell_count(&self) -> u32 {
                1
            }
            fn cell_child_a(&self, _i: u32) -> Option<usize> {
                Some(1)
            }
            fn cell_child_b(&self, _i: u32) -> Option<usize> {
                Some(2)
            }
            fn branch_tri(&self, b: usize) -> Option<usize> {
                self.branches[b - 1].tri
            }
            fn branch_child_a(&self, b: usize) -> Option<usize> {
                self.branches[b - 1].child_a
            }
            fn branch_child_b(&self, b: usize) -> Option<usize> {
                self.branches[b - 1].child_b
            }
            fn branch_parent(&self, b: usize) -> Option<usize> {
                self.branches[b - 1].parent
            }
            fn classify_triangle(&mut self, t: usize) -> u32 {
                self.observed_trim_limit_during_classify = self.trim_limit;
                self.nodes[t - 1].kind
            }
            fn triangle_depth(&self, t: usize) -> u32 {
                self.nodes[t - 1].depth
            }
            fn remove_node(&mut self, t: usize) {
                self.removed.push(t);
            }
            fn refine_branch(&mut self, b: usize) {
                // Live mutation: splitting branch 1 populates child_a = 3, child_b = 4.
                if b == 1 {
                    self.branches[0].child_a = Some(3);
                    self.branches[0].child_b = Some(4);
                }
            }
            fn drain_edges(&mut self) {
                self.drain_calls += 1;
            }
            fn prune_vertices(&mut self) {
                self.prune_calls += 1;
            }
            fn node_queue_head(&self) -> Option<usize> {
                self.queue.first().copied()
            }
            fn node_queue_next(&self, node: usize) -> Option<usize> {
                let pos = self.queue.iter().position(|&n| n == node)?;
                self.queue.get(pos + 1).copied()
            }
            fn node_has_edge(&self, node: usize) -> bool {
                self.nodes[node - 1].has_edge
            }
            fn node_left(&self, node: usize) -> Option<usize> {
                self.nodes[node - 1].left
            }
            fn node_right(&self, node: usize) -> Option<usize> {
                self.nodes[node - 1].right
            }
            fn node_group_parent(&self, node: usize) -> Option<usize> {
                self.nodes[node - 1].group_parent
            }
            fn create_edge(&mut self, edge: usize, replacement: Option<usize>) {
                self.created_edges.push((edge, replacement));
                // Live mutation: creating edge marks sibling node 4 as having an edge.
                self.nodes[3].has_edge = true;
            }
        }

        // Branches:
        // 1: tri=1 (kind=2, depth=3 -> refines into children 3 and 4)
        // 2: tri=2 (kind=99 -> invalid classification error)
        // 3: tri=3 (kind=1 -> removed), parent=1
        // 4: tri=4 (kind=4 -> kept), parent=1
        // 5: parent branch with children (3, 4) for inconsistent parent test on node 5
        let mut host = MockTrimHost {
            has_grid: false,
            missing_grid_calls: 0,
            invalid_class_calls: 0,
            inconsistent_parent_calls: 0,
            trim_limit: 11,
            observed_trim_limit_during_classify: 0,
            branches: vec![
                Branch {
                    tri: Some(1),
                    child_a: None,
                    child_b: None,
                    parent: Some(5),
                },
                Branch {
                    tri: Some(2),
                    child_a: None,
                    child_b: None,
                    parent: None,
                },
                Branch {
                    tri: Some(3),
                    child_a: None,
                    child_b: None,
                    parent: Some(1),
                },
                Branch {
                    tri: Some(4),
                    child_a: None,
                    child_b: None,
                    parent: Some(1),
                },
                Branch {
                    tri: None,
                    child_a: Some(1),
                    child_b: None,
                    parent: None,
                },
            ],
            nodes: vec![
                Node {
                    kind: 2,
                    depth: 3,
                    ..Node::default()
                },
                Node {
                    kind: 99,
                    depth: 1,
                    ..Node::default()
                },
                // Node 3: an == 3, right == None, left == Some(4) with node 4 left == None -> candidate!
                // extra = branch 5 has child_b == None -> create_edge(1, None)
                Node {
                    kind: 1,
                    depth: 4,
                    left: Some(4),
                    group_parent: Some(1),
                    ..Node::default()
                },
                // Node 4: marked has_edge=true by create_edge on node 3 -> skipped on live re-read!
                Node {
                    kind: 4,
                    depth: 4,
                    right: Some(3),
                    group_parent: Some(1),
                    ..Node::default()
                },
                // Node 5: group_parent = 1 whose children are tri 3 & 4 (neither is 5) -> inconsistent parent!
                Node {
                    kind: 4,
                    depth: 4,
                    left: Some(4),
                    group_parent: Some(1),
                    ..Node::default()
                },
            ],
            queue: vec![3, 4, 5],
            removed: Vec::new(),
            created_edges: Vec::new(),
            drain_calls: 0,
            prune_calls: 0,
        };

        trim_grid(&mut host);

        assert_eq!(host.missing_grid_calls, 1);
        assert_eq!(host.invalid_class_calls, 1);
        assert_eq!(host.inconsistent_parent_calls, 1);
        assert_eq!(host.observed_trim_limit_during_classify, 10);
        assert_eq!(host.trim_limit, 11); // saved & restored
        assert_eq!(host.removed, vec![3]);
        assert_eq!(host.created_edges, vec![(1, None)]); // node 4 skipped due to live has_edge mutation
        assert_eq!(host.drain_calls, 3); // 2 cell drains + 1 final drain
        assert_eq!(host.prune_calls, 1);
    }

    #[test]
    fn trim_grid_depth_cap_bn_branch_replacements_and_suppressed_extra() {
        #[derive(Default)]
        struct Branch {
            tri: Option<usize>,
            child_a: Option<usize>,
            child_b: Option<usize>,
            parent: Option<usize>,
        }
        #[derive(Default)]
        struct Node {
            kind: u32,
            depth: u32,
            has_edge: bool,
            left: Option<usize>,
            right: Option<usize>,
            group_parent: Option<usize>,
        }
        struct BranchTrimHost {
            branches: Vec<Branch>,
            nodes: Vec<Node>,
            queue: Vec<usize>,
            removed: Vec<usize>,
            created_edges: Vec<(usize, Option<usize>)>,
        }
        impl MarineTrimHost for BranchTrimHost {
            fn has_grid(&self) -> bool {
                true
            }
            fn on_missing_grid(&mut self) {}
            fn on_invalid_classification(&mut self) {}
            fn on_inconsistent_parent(&mut self) {
                panic!("unexpected inconsistent parent");
            }
            fn get_trim_limit(&self) -> u32 {
                11
            }
            fn set_trim_limit(&mut self, _: u32) {}
            fn cell_count(&self) -> u32 {
                1
            }
            fn cell_child_a(&self, _: u32) -> Option<usize> {
                Some(1)
            }
            fn cell_child_b(&self, _: u32) -> Option<usize> {
                None
            }
            fn branch_tri(&self, b: usize) -> Option<usize> {
                self.branches[b - 1].tri
            }
            fn branch_child_a(&self, b: usize) -> Option<usize> {
                self.branches[b - 1].child_a
            }
            fn branch_child_b(&self, b: usize) -> Option<usize> {
                self.branches[b - 1].child_b
            }
            fn branch_parent(&self, b: usize) -> Option<usize> {
                self.branches[b - 1].parent
            }
            fn classify_triangle(&mut self, t: usize) -> u32 {
                self.nodes[t - 1].kind
            }
            fn triangle_depth(&self, t: usize) -> u32 {
                self.nodes[t - 1].depth
            }
            fn remove_node(&mut self, t: usize) {
                self.removed.push(t);
            }
            fn refine_branch(&mut self, _: usize) {
                panic!("depth >= 10 must remove, not refine");
            }
            fn drain_edges(&mut self) {}
            fn prune_vertices(&mut self) {}
            fn node_queue_head(&self) -> Option<usize> {
                self.queue.first().copied()
            }
            fn node_queue_next(&self, node: usize) -> Option<usize> {
                let pos = self.queue.iter().position(|&n| n == node)?;
                self.queue.get(pos + 1).copied()
            }
            fn node_has_edge(&self, n: usize) -> bool {
                self.nodes[n - 1].has_edge
            }
            fn node_left(&self, n: usize) -> Option<usize> {
                self.nodes[n - 1].left
            }
            fn node_right(&self, n: usize) -> Option<usize> {
                self.nodes[n - 1].right
            }
            fn node_group_parent(&self, n: usize) -> Option<usize> {
                self.nodes[n - 1].group_parent
            }
            fn create_edge(&mut self, e: usize, rep: Option<usize>) {
                self.created_edges.push((e, rep));
            }
        }

        // Branch 1: tri=1 with kind=2, depth=10 -> must be removed directly without refine_branch.
        // Branch 2 (edge for an==2): children 3(tri=2), 4(tri=3), parent=9 (full parent -> suppresses None rep).
        // Branch 5 (replacement for right->right match): shared group_parent of nodes 4 & 5.
        // Branch 6 (edge for bn==7): children 7(tri=6), 8(tri=7), parent=10 (partial parent -> allows None rep).
        // Branch 11 (replacement for left->left match on bn==9): shared group_parent of nodes 10 & 11.
        let mut host = BranchTrimHost {
            branches: vec![
                Branch {
                    tri: Some(1),
                    ..Default::default()
                }, // 1
                Branch {
                    child_a: Some(3),
                    child_b: Some(4),
                    parent: Some(9),
                    ..Default::default()
                }, // 2
                Branch {
                    tri: Some(2),
                    parent: Some(2),
                    ..Default::default()
                }, // 3
                Branch {
                    tri: Some(3),
                    parent: Some(2),
                    ..Default::default()
                }, // 4
                Branch::default(), // 5 (rep for an)
                Branch {
                    child_a: Some(7),
                    child_b: Some(8),
                    parent: Some(10),
                    ..Default::default()
                }, // 6
                Branch {
                    tri: Some(6),
                    parent: Some(6),
                    ..Default::default()
                }, // 7
                Branch {
                    tri: Some(7),
                    parent: Some(6),
                    ..Default::default()
                }, // 8
                Branch {
                    child_a: Some(1),
                    child_b: Some(2),
                    ..Default::default()
                }, // 9 (full extra)
                Branch {
                    child_a: Some(6),
                    child_b: None,
                    ..Default::default()
                }, // 10 (partial extra)
                Branch::default(), // 11 (rep for bn)
                Branch {
                    child_a: Some(13),
                    child_b: Some(14),
                    parent: Some(9),
                    ..Default::default()
                }, // 12
                Branch {
                    tri: Some(8),
                    parent: Some(12),
                    ..Default::default()
                }, // 13
                Branch {
                    tri: Some(9),
                    parent: Some(12),
                    ..Default::default()
                }, // 14
            ],
            nodes: vec![
                Node {
                    kind: 2,
                    depth: 10,
                    ..Default::default()
                }, // 1 (depth cap)
                // 2: an==2, right=4 -> right->right=5 both share group_parent=5 -> create_edge(2, Some(5))
                Node {
                    right: Some(4),
                    group_parent: Some(2),
                    ..Default::default()
                }, // 2
                // 3: bn==3, left=None, right=12 (right->right=None), extra=9 has BOTH children -> suppressed!
                Node {
                    right: Some(12),
                    group_parent: Some(2),
                    ..Default::default()
                }, // 3
                Node {
                    right: Some(5),
                    group_parent: Some(5),
                    ..Default::default()
                }, // 4
                Node {
                    group_parent: Some(5),
                    ..Default::default()
                }, // 5
                // 6: an==6, right=4 whose rr=12 has DIFFERENT group_parent -> mismatch (no edge)
                Node {
                    right: Some(13),
                    group_parent: Some(6),
                    ..Default::default()
                }, // 6
                // 7: bn==7, left=None, right=12 (rr=None), extra=10 has child_b=None -> create_edge(6, None)
                Node {
                    right: Some(12),
                    group_parent: Some(6),
                    ..Default::default()
                }, // 7
                Node::default(), // 8
                // 9: bn==9, left=10 -> left->left=11 both share group_parent=11 -> create_edge(12, Some(11))
                Node {
                    left: Some(10),
                    group_parent: Some(12),
                    ..Default::default()
                }, // 9
                Node {
                    left: Some(11),
                    group_parent: Some(11),
                    ..Default::default()
                }, // 10
                Node {
                    group_parent: Some(11),
                    ..Default::default()
                }, // 11
                Node::default(), // 12 (rr=None)
                Node {
                    right: Some(12),
                    group_parent: Some(5),
                    ..Default::default()
                }, // 13 (gp=5 != 12's None)
            ],
            queue: vec![2, 3, 6, 7, 9],
            removed: Vec::new(),
            created_edges: Vec::new(),
        };

        trim_grid(&mut host);

        assert_eq!(host.removed, vec![1]);
        assert_eq!(
            host.created_edges,
            vec![(2, Some(5)), (6, None), (12, Some(11))]
        );
    }
}
