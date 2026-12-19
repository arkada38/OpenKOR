//! Hierarchical transform propagation (`Node_GetWorld`) and `(prev, curr)`
//! interpolation pose slots for Stage 5 frame-rate-independent rendering.

use openkor_math::{Mat3x4, Vec3};

use crate::graph::{SceneGraph, SceneNodeKind};
use crate::ids::NodeId;
use crate::overrides::LayeredOverrides;

/// Transform composition mode matching `SceMatrixNode::on56` (`scene.cpp:213`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixMode {
    /// Mode `0`: absolute world matrix (replaces parent frame).
    WorldOnly = 0,
    /// Mode `1`: local transform relative to enclosing frame.
    Local = 1,
    /// Mode `2`: composed with parent `Matrix` node (`local * parent_world`).
    ParentComposed = 2,
}

impl MatrixMode {
    #[must_use]
    pub const fn from_raw(flag: i32) -> Self {
        match flag {
            1 => Self::Local,
            2 => Self::ParentComposed,
            _ => Self::WorldOnly,
        }
    }
}

/// Evaluates the world matrix and effective root mode of a `Matrix` node,
/// matching `Node_GetWorld` (`src/engine/scene.cpp:213-234`).
///
/// Only recurses when the node's parent is also a `Matrix` node. When a matrix
/// parent exists, composition is forced (`out = local * parent_world` via
/// `Mat3x4::pre_multiply`) and the parent's root mode is returned. An orphan
/// `ParentComposed` node with no matrix parent returns `WorldOnly` (`0`).
#[must_use]
pub fn node_world_matrix(graph: &SceneGraph, node_id: NodeId) -> (Mat3x4, MatrixMode) {
    node_world_matrix_interpolated(graph, node_id, 1.0)
}

/// Evaluates `node_world_matrix` sampling `DynamicPoseSlot::interpolate(alpha)` (`0.0..=1.0`).
#[must_use]
pub fn node_world_matrix_interpolated(
    graph: &SceneGraph,
    node_id: NodeId,
    alpha: f32,
) -> (Mat3x4, MatrixMode) {
    node_world_matrix_with_overrides(graph, LayeredOverrides::empty(), node_id, alpha)
}

/// Evaluates `node_world_matrix` with read-only [`LayeredOverrides`]: checks `overrides.matrix` at
/// every recursive `matrix_parent` hop (bypassing `DynamicPoseSlot::interpolate` when overridden,
/// matching `snap_pose: true`) and normalizes `Instance` nodes via [`SceneGraph::resolve_matrix_node`].
#[must_use]
pub fn node_world_matrix_with_overrides(
    graph: &SceneGraph,
    overrides: LayeredOverrides<'_>,
    node_id: NodeId,
    alpha: f32,
) -> (Mat3x4, MatrixMode) {
    let resolved = graph.resolve_matrix_node(node_id).unwrap_or(node_id);
    node_world_matrix_inner(graph, overrides, resolved, alpha, 0)
}

fn node_world_matrix_inner(
    graph: &SceneGraph,
    overrides: LayeredOverrides<'_>,
    node_id: NodeId,
    alpha: f32,
    depth: usize,
) -> (Mat3x4, MatrixMode) {
    if depth >= 128 {
        return (Mat3x4::IDENTITY, MatrixMode::WorldOnly);
    }
    let Some(node) = graph.node(node_id) else {
        return (Mat3x4::IDENTITY, MatrixMode::WorldOnly);
    };
    let SceneNodeKind::Matrix { pose, mode } = &node.kind else {
        return (Mat3x4::IDENTITY, MatrixMode::WorldOnly);
    };
    let local = overrides
        .matrix(node_id)
        .unwrap_or_else(|| pose.interpolate(alpha));

    let matrix_parent = node.parent.filter(|&pid| {
        matches!(
            graph.node(pid).map(|p| &p.kind),
            Some(SceneNodeKind::Matrix { .. })
        )
    });

    if let Some(pid) = matrix_parent {
        let (mut parent_world, root_mode) =
            node_world_matrix_inner(graph, overrides, pid, alpha, depth + 1);
        parent_world.pre_multiply(&local);
        (parent_world, root_mode)
    } else {
        let eff_mode = match mode {
            MatrixMode::Local => MatrixMode::Local,
            MatrixMode::WorldOnly | MatrixMode::ParentComposed => MatrixMode::WorldOnly,
        };
        (local, eff_mode)
    }
}

/// Evaluates the world-space position of a node matching `SceneNode5f40a0_WorldPos`,
/// `SceneNode5f2e70_WorldPos`, and `SceneNode5f9760_WorldPos` (`scene.cpp:2414-2429`).
#[must_use]
pub fn node_world_pos(graph: &SceneGraph, node_id: NodeId) -> Vec3 {
    node_world_pos_interpolated(graph, node_id, 1.0)
}

/// Evaluates `node_world_pos` sampling `DynamicPoseSlot::interpolate(alpha)`.
#[must_use]
pub fn node_world_pos_interpolated(graph: &SceneGraph, node_id: NodeId, alpha: f32) -> Vec3 {
    let Some(node) = graph.node(node_id) else {
        return Vec3::ZERO;
    };
    let xform_ref = match &node.kind {
        SceneNodeKind::TransformGroup { world_node, .. }
        | SceneNodeKind::VertexGroup2 { world_node, .. }
        | SceneNodeKind::Instance {
            transform_node: world_node,
            ..
        } => *world_node,
        SceneNodeKind::Matrix { .. } => Some(node_id),
        _ => None,
    };
    let Some(xid) = xform_ref else {
        return node.sphere.center;
    };
    let (m, _) = node_world_matrix_interpolated(graph, xid, alpha);
    node.sphere.center.transform_point(&m)
}

/// Stores `(prev, curr)` rigid/affine transforms for a mutable scene node so
/// Stage 5 rendering can interpolate cleanly between fixed simulation ticks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicPoseSlot {
    pub prev: Mat3x4,
    pub curr: Mat3x4,
}

impl Default for DynamicPoseSlot {
    fn default() -> Self {
        Self::identity()
    }
}

impl DynamicPoseSlot {
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            prev: Mat3x4::IDENTITY,
            curr: Mat3x4::IDENTITY,
        }
    }

    #[must_use]
    pub const fn snapped(m: Mat3x4) -> Self {
        Self { prev: m, curr: m }
    }

    /// Snaps both `prev` and `curr` to `m` (teleports / initial placement).
    pub fn snap(&mut self, m: Mat3x4) {
        self.prev = m;
        self.curr = m;
    }

    /// Shifts `curr` into `prev` and writes `next` to `curr` at tick boundary.
    pub fn advance(&mut self, next: Mat3x4) {
        self.prev = self.curr;
        self.curr = next;
    }

    /// Interpolates between `prev` (`alpha == 0.0`) and `curr` (`alpha == 1.0`).
    ///
    /// Returns exact `prev` / `curr` endpoints at `0.0` / `1.0`, blends translation and per-row
    /// scale magnitudes linearly with Gram-Schmidt orthonormalized rotation rows, and falls back
    /// cleanly to `self.curr` on degenerate ~180° antipodal midpoints.
    #[must_use]
    pub fn interpolate(&self, alpha: f32) -> Mat3x4 {
        let a = alpha.clamp(0.0, 1.0);
        if a <= 0.0 {
            return self.prev;
        }
        if a >= 1.0 || self.prev == self.curr {
            return self.curr;
        }
        let inv = 1.0 - a;
        let p = &self.prev.m;
        let c = &self.curr.m;

        let row_vec = |m: &[f32; 12], i: usize| Vec3::new(m[i], m[i + 1], m[i + 2]);
        let lerp3 = |i: usize| {
            Vec3::new(
                p[i] * inv + c[i] * a,
                p[i + 1] * inv + c[i + 1] * a,
                p[i + 2] * inv + c[i + 2] * a,
            )
        };

        let s0 = (row_vec(p, 0).length() as f32) * inv + (row_vec(c, 0).length() as f32) * a;
        let s1 = (row_vec(p, 3).length() as f32) * inv + (row_vec(c, 3).length() as f32) * a;
        let s2 = (row_vec(p, 6).length() as f32) * inv + (row_vec(c, 6).length() as f32) * a;

        let r0_raw = lerp3(0);
        let r1_raw = lerp3(3);
        let r2_raw = lerp3(6);

        let r0_len = r0_raw.length();
        let r1_len = r1_raw.length();
        if r0_len <= 1e-5 || r1_len <= 1e-5 {
            // Degenerate ~180° antipodal midpoint (e.g. heavy wheelspin): avoid flattening.
            return self.curr;
        }
        let u0 = r0_raw.normalized();
        let proj = u0.dot(r1_raw) as f32;
        let u1_raw = r1_raw - u0.scale(proj);
        if u1_raw.length() <= 1e-5 {
            return self.curr;
        }
        let u1 = u1_raw.normalized();
        let cross = u0.cross(u1);
        let u2 = if cross.dot(r2_raw) < 0.0 {
            -cross
        } else {
            cross
        };

        let r0 = u0.scale(s0);
        let r1 = u1.scale(s1);
        let r2 = u2.scale(s2);
        let t = lerp3(9);
        Mat3x4::from_array([
            r0.x, r0.y, r0.z, //
            r1.x, r1.y, r1.z, //
            r2.x, r2.y, r2.z, //
            t.x, t.y, t.z,
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::SceneGraph;
    use crate::runtime::MatrixApplyMode;

    #[test]
    fn dynamic_pose_slot_preserves_scale_and_handles_180_degree_fallback() {
        let scaled_prev = Mat3x4::from_array([
            2.0, 0.0, 0.0, //
            0.0, 2.0, 0.0, //
            0.0, 0.0, 2.0, //
            0.0, 0.0, 0.0,
        ]);
        let scaled_curr = Mat3x4::from_array([
            0.0, 4.0, 0.0, //
            -4.0, 0.0, 0.0, //
            0.0, 0.0, 4.0, //
            10.0, 0.0, 0.0,
        ]);
        let slot = DynamicPoseSlot {
            prev: scaled_prev,
            curr: scaled_curr,
        };
        let mid = slot.interpolate(0.5);
        let r0 = Vec3::new(mid.m[0], mid.m[1], mid.m[2]);
        let r1 = Vec3::new(mid.m[3], mid.m[4], mid.m[5]);
        let r2 = Vec3::new(mid.m[6], mid.m[7], mid.m[8]);
        assert!((r0.length() - 3.0).abs() < 1e-4, "r0 scale={}", r0.length());
        assert!((r1.length() - 3.0).abs() < 1e-4, "r1 scale={}", r1.length());
        assert!((r2.length() - 3.0).abs() < 1e-4, "r2 scale={}", r2.length());
        assert!((mid.m[9] - 5.0).abs() < 1e-4);

        // 180-degree X-axis wheelspin falls back to curr rather than flattening to 0.
        let spin = DynamicPoseSlot {
            prev: Mat3x4::IDENTITY,
            curr: Mat3x4::rotation_x(core::f32::consts::PI),
        };
        let mid_spin = spin.interpolate(0.5);
        assert_eq!(mid_spin, spin.curr);

        // Stationary sheared matrix (`prev == curr`) short-circuits without losing shear.
        let sheared = Mat3x4::from_array([
            1.0, 0.4, 0.0, //
            0.0, 1.0, 0.0, //
            0.0, 0.0, 1.0, //
            3.0, 4.0, 5.0,
        ]);
        let static_slot = DynamicPoseSlot::snapped(sheared);
        assert_eq!(static_slot.interpolate(0.5), sheared);
    }

    #[test]
    fn scene_graph_begin_sim_tick_and_snap_dynamic_poses_handle_multiwrite_stop_and_boot() {
        let mut g = SceneGraph::new();
        let c = g.add_empty_cluster("env");
        let n_boot = g.spawn_dynamic_matrix(c, "boot", Mat3x4::IDENTITY, MatrixMode::WorldOnly);
        let n_mov = g.spawn_dynamic_matrix(c, "mov", Mat3x4::IDENTITY, MatrixMode::WorldOnly);

        // Pre-tick boot placement before begin_sim_tick has ever run.
        g.apply_matrix(
            n_boot,
            Mat3x4::translation(Vec3::new(100.0, 0.0, 0.0)),
            MatrixApplyMode::Overwrite,
            false,
        );
        g.snap_dynamic_poses();
        let (boot_mid, _) = node_world_matrix_interpolated(&g, n_boot, 0.5);
        assert!((boot_mid.m[9] - 100.0).abs() < 1e-5);

        // Tick 1: multi-write A (0) -> B1 (4) -> B2 (10) preserves prev == 0.
        g.begin_sim_tick();
        g.apply_matrix(
            n_mov,
            Mat3x4::translation(Vec3::new(4.0, 0.0, 0.0)),
            MatrixApplyMode::Overwrite,
            false,
        );
        g.apply_matrix(
            n_mov,
            Mat3x4::translation(Vec3::new(10.0, 0.0, 0.0)),
            MatrixApplyMode::Overwrite,
            false,
        );
        let (mid1, _) = node_world_matrix_interpolated(&g, n_mov, 0.5);
        assert!((mid1.m[9] - 5.0).abs() < 1e-5, "got {}", mid1.m[9]);

        // Tick 2: stationary stop snaps prev = curr = 10 cleanly.
        g.begin_sim_tick();
        let (mid2, _) = node_world_matrix_interpolated(&g, n_mov, 0.5);
        assert!((mid2.m[9] - 10.0).abs() < 1e-5, "got {}", mid2.m[9]);
    }
}
