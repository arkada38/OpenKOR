//! Read-only frustum culling (`View_SphereClip`, `Clip_InFront`), portal view
//! narrowing (`Render_PortalView`), LOD selection (`Lod_Draw`, `Sce_5f8f10`),
//! and pure draw-packet visibility traversal (`collect_visible`).
//!
//! Traversal takes `&SceneGraph` (zero mutation of scene nodes or simulation
//! flags) and uses local per-frame visited sets so it is reentrant and ready
//! for Stage 4c-3 direct `openkor-render` submission.

use std::collections::{BTreeMap, BTreeSet};

use openkor_math::{Mat3x4, Plane, Vec3};

use crate::graph::{SceneGraph, SceneNodeKind, SceneShape};
use crate::ids::{
    BoundingSphere, ClusterId, NodeId, exact_sphere_union, ge_or_nan, gt_or_nan, le_or_nan,
};
use crate::lighting::{SceneLightDesc, SceneLightType, compile_scene_light_with_overrides};
use crate::overrides::LayeredOverrides;
use crate::spatial::volume_contains;
use crate::transform::{MatrixMode, node_world_matrix_with_overrides};

/// `sqrt(2) * 0.5` (`g_fr702990` in `src/engine/renderer.cpp:5439`).
const FRUSTUM_SQRT2_HALF: f64 = core::f64::consts::FRAC_1_SQRT_2;
/// `Clip_InFront` threshold (`g_eps001 = 0.001` in `renderer.cpp:975`).
const CLIP_IN_FRONT_EPS: f64 = f64::from_bits(0x3f50_624d_d2f1_a9fc);
/// Behind-eye depth cutoff in `Render_PortalView` (`g_rp64b5b8 = 0.1`).
const PORTAL_BEHIND_EYE_Y: f64 = f64::from_bits(0x3fb9_9999_9999_999a);
/// Portal global-pass facing epsilon (`g_pp64b748 = 1e-5` in `scene.cpp:2925`).
const PORTAL_PASS_DOT_EPS: f64 = f64::from_bits(0x3ee4_f8b5_88e3_68f1);
/// Portal global-pass max distance (`g_pp64d7b8 = 1000.0` in `scene.cpp:2926`).
const PORTAL_PASS_MAX_DIST: f64 = 1000.0;
/// `Render_SetDeviceView` near-clip guard (`g_vp64b930 = 1e-4` in `renderer.cpp:4203`).
const DEVICE_VIEW_MIN_NEAR: f64 = 1e-4;
/// Maximum nested portal stack depth (`renderer.cpp:6066`).
const MAX_PORTAL_DEPTH: usize = 18;
/// Maximum lexically nested local lights tracked per [`DrawPacket`].
pub const MAX_SCOPED_PACKET_LIGHTS: usize = 8;

/// Frustum plane clip bitmask matching `View_SphereClip` & `Clip_Inside`
/// (`src/engine/renderer.cpp:2503-2513, 5435-5522`).
pub struct FrustumClipFlags;

impl FrustumClipFlags {
    pub const OUTSIDE: u32 = 0;
    pub const NEAR: u32 = 1;
    pub const LEFT: u32 = 2;
    /// `z <= y` (`Clip_Inside` case `4`).
    pub const TOP: u32 = 4;
    /// `z >= -y` (`Clip_Inside` case `8`).
    pub const BOTTOM: u32 = 8;
    pub const RIGHT: u32 = 16;
    pub const FAR: u32 = 32;
    /// Returned when `sphere.radius == 0.0`.
    pub const ZERO_RADIUS: u32 = 31;
    /// Completely inside all 6 frustum planes.
    pub const INSIDE: u32 = 64;
}

/// Retail `View_SphereClip` (`src/engine/renderer.cpp:5435-5522`).
///
/// Tests `sphere` against the 6 frustum planes extracted from `view_mat`.
/// When `has_d3d_device` is `false` (software mode), depth planes use
/// `(1.0, far_z / near_z)` matching `renderer.cpp:5453-5457`.
#[must_use]
pub fn view_sphere_clip(
    view_mat: &Mat3x4,
    near_z: f64,
    far_z: f64,
    has_d3d_device: bool,
    sphere: BoundingSphere,
) -> u32 {
    if sphere.radius == 0.0 {
        return FrustumClipFlags::ZERO_RADIUS;
    }

    let tm = view_mat.transpose_rotation();
    let t = &tm.m;
    let (nz, fz) = if has_d3d_device {
        (near_z, far_z)
    } else {
        (1.0, far_z / near_z)
    };

    let mut flags = 0u32;

    // Far plane (bit 32)
    let p = unit_plane(
        Vec3::new(-t[3], -t[4], -t[5]),
        (fz - f64::from(t[10])) as f32,
    );
    match frustum_side(plane_dist(p, sphere.center), sphere.radius) {
        -1 => return FrustumClipFlags::OUTSIDE,
        1 => flags |= FrustumClipFlags::FAR,
        _ => {}
    }

    // Near plane (bit 1)
    let p = unit_plane(Vec3::new(t[3], t[4], t[5]), (f64::from(t[10]) - nz) as f32);
    match frustum_side(plane_dist(p, sphere.center), sphere.radius) {
        -1 => return FrustumClipFlags::OUTSIDE,
        1 => flags |= FrustumClipFlags::NEAR,
        _ => {}
    }

    let c = FRUSTUM_SQRT2_HALF as f32;
    let cf = f64::from(c);

    // Left plane (bit 2: x >= -y)
    let p = unit_plane(
        Vec3::new(
            (cf * f64::from(t[0]) + cf * f64::from(t[3])) as f32,
            (cf * f64::from(t[1]) + cf * f64::from(t[4])) as f32,
            (cf * f64::from(t[2]) + cf * f64::from(t[5])) as f32,
        ),
        (f64::from(t[9]) * cf + f64::from(t[10]) * cf) as f32,
    );
    match frustum_side(plane_dist(p, sphere.center), sphere.radius) {
        -1 => return FrustumClipFlags::OUTSIDE,
        1 => flags |= FrustumClipFlags::LEFT,
        _ => {}
    }

    // Right plane (bit 16: x <= y)
    let nc = (-FRUSTUM_SQRT2_HALF) as f32;
    let ncf = f64::from(nc);
    let p = unit_plane(
        Vec3::new(
            (ncf * f64::from(t[0]) + cf * f64::from(t[3])) as f32,
            (ncf * f64::from(t[1]) + cf * f64::from(t[4])) as f32,
            (ncf * f64::from(t[2]) + cf * f64::from(t[5])) as f32,
        ),
        (f64::from(t[9]) * ncf + f64::from(t[10]) * cf) as f32,
    );
    match frustum_side(plane_dist(p, sphere.center), sphere.radius) {
        -1 => return FrustumClipFlags::OUTSIDE,
        1 => flags |= FrustumClipFlags::RIGHT,
        _ => {}
    }

    // Bottom plane (bit 8: z >= -y)
    let p = unit_plane(
        Vec3::new(
            (cf * f64::from(t[6]) + cf * f64::from(t[3])) as f32,
            (cf * f64::from(t[7]) + cf * f64::from(t[4])) as f32,
            (cf * f64::from(t[8]) + cf * f64::from(t[5])) as f32,
        ),
        (f64::from(t[11]) * cf + f64::from(t[10]) * cf) as f32,
    );
    match frustum_side(plane_dist(p, sphere.center), sphere.radius) {
        -1 => return FrustumClipFlags::OUTSIDE,
        1 => flags |= FrustumClipFlags::BOTTOM,
        _ => {}
    }

    // Top plane (bit 4: z <= y)
    let q = Vec3::new(0.0, c, -c);
    let d_top = q.dot(Vec3::new(t[9], t[10], t[11])) as f32;
    let rq = q.transform_dir(&tm);
    let p = unit_plane(rq, d_top);
    match frustum_side(plane_dist(p, sphere.center), sphere.radius) {
        -1 => return FrustumClipFlags::OUTSIDE,
        1 => flags |= FrustumClipFlags::TOP,
        _ => {}
    }

    if flags == 0 {
        FrustumClipFlags::INSIDE
    } else {
        flags
    }
}

fn unit_plane(n: Vec3, d: f32) -> Plane {
    let l = n.length() as f32;
    if l == 0.0 || !l.is_finite() {
        return Plane::new(n, d);
    }
    let lf = f64::from(l);
    Plane::new(
        Vec3::new(
            (f64::from(n.x) / lf) as f32,
            (f64::from(n.y) / lf) as f32,
            (f64::from(n.z) / lf) as f32,
        ),
        (f64::from(d) / lf) as f32,
    )
}

fn plane_dist(p: Plane, s: Vec3) -> f64 {
    f64::from(s.x) * f64::from(p.normal.x)
        + f64::from(s.y) * f64::from(p.normal.y)
        + f64::from(s.z) * f64::from(p.normal.z)
        + f64::from(p.d)
}

fn frustum_side(dist: f64, radius: f32) -> i32 {
    let r = f64::from(radius);
    if dist < -r {
        -1
    } else if dist < r {
        1
    } else {
        0
    }
}

/// Retail `Clip_InFront` (`src/engine/renderer.cpp:971-976`): whether the eye
/// position (row 3 of `inv_view_mat`) lies more than `0.001` in front of `plane`.
#[must_use]
pub fn clip_in_front(inv_view_mat: &Mat3x4, plane: Plane) -> bool {
    let eye = Vec3::new(inv_view_mat.m[9], inv_view_mat.m[10], inv_view_mat.m[11]);
    let d = f64::from(eye.z) * f64::from(plane.normal.z)
        + f64::from(eye.y) * f64::from(plane.normal.y)
        + f64::from(eye.x) * f64::from(plane.normal.x)
        + f64::from(plane.d);
    d > CLIP_IN_FRONT_EPS
}

/// Camera / view-stack state passed to [`render_portal_view`] and [`select_lod_slot`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PortalViewState {
    /// Current `model * cam * proj` matrix (`mats2240[matIdx]`).
    pub mvp_mat: Mat3x4,
    /// Current model/world frame (`m_5216[worldIdx]`).
    pub model_mat: Mat3x4,
    /// Camera view matrix (`camMat4208`).
    pub cam_view_mat: Mat3x4,
    /// Active narrowed projection matrix (`proj4256[projIdx]`).
    pub proj_mat: Mat3x4,
    /// Viewport `(x, y, half_w, half_h)` in retail `12.20` fixed-point (`i_1952..i_1964`),
    /// widened to `i64` so QHD/4K/5K+ resolutions never overflow `2 * half_w` or `width << 19`.
    pub viewport: [i64; 4],
    pub near_z: f64,
    pub far_z: f64,
    pub has_d3d_device: bool,
    pub depth: usize,
    pub mirror_parity: bool,
    /// `true` once `Render_PortalView` has narrowed `proj_mat` & `viewport` (`i_8228 > 1`).
    pub narrowed_portal: bool,
}

/// Hardware pixel viewport (`[x, y, width, height]`) and column-major 4×4 D3D7 projection
/// matrix produced by [`PortalViewState::to_device_viewport`] (`Render_SetDeviceView`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeviceViewportProjection {
    pub rect: [i32; 4],
    pub proj_4x4: [f32; 16],
}

impl PortalViewState {
    #[must_use]
    pub fn from_camera(cam: &VisibilityCamera) -> Self {
        let mvp_mat = cam.view_mat.mul_mat(&cam.proj_mat);
        // Retail: `(dim << 19) - 524_288` (`(dim - 1) << 19`).
        let half_w_fp = (i64::from(cam.viewport_width.max(1)) << 19) - 524_288;
        let half_h_fp = (i64::from(cam.viewport_height.max(1)) << 19) - 524_288;
        Self {
            mvp_mat,
            model_mat: Mat3x4::IDENTITY,
            cam_view_mat: cam.view_mat,
            proj_mat: cam.proj_mat,
            viewport: [0, 0, half_w_fp, half_h_fp],
            near_z: cam.near_z,
            far_z: cam.far_z,
            has_d3d_device: cam.has_d3d_device,
            depth: 0,
            // Rear-view mirror cameras negate `proj_mat.m[0]` in `CamNode_Apply`.
            mirror_parity: cam.proj_mat.m[0] < 0.0,
            narrowed_portal: false,
        }
    }

    /// Logical pixel width matching `Render_Level` (`(i_1960 >> 19) + 1`, `renderer.cpp:90`).
    #[inline]
    #[must_use]
    pub const fn render_level_width(&self) -> i32 {
        ((self.viewport[2] >> 19) + 1) as i32
    }

    /// Converts the `12.20` fixed-point viewport and `proj_mat` into a conservative pixel
    /// rectangle inside `win_rect` (`[min_x, min_y, max_x, max_y]`) and a sub-pixel-aligned
    /// 4×4 D3D7 projection matrix, matching `Render_SetDeviceView` (`renderer.cpp:4160-4244`).
    #[must_use]
    pub fn to_device_viewport(
        &self,
        root: &PortalViewState,
        win_rect: [i32; 4],
    ) -> DeviceViewportProjection {
        let [min_x, min_y, max_x, max_y] = win_rect;
        let min_x64 = i64::from(min_x);
        let min_y64 = i64::from(min_y);
        let max_x64 = i64::from(max_x);
        let max_y64 = i64::from(max_y);
        let r_w = (max_x64 - min_x64).max(1);
        let r_h = (max_y64 - min_y64).max(1);

        let root_x = ((root.viewport[0] >> 20) + min_x64) as i32;
        let root_y = ((root.viewport[1] >> 20) + min_y64) as i32;
        let root_hw = (root.viewport[2] >> 20) + 1;
        let root_hh = (root.viewport[3] >> 20) + 1;
        let root_w = (root_hw * 2).min(r_w).max(1) as i32;
        let root_h = (root_hh * 2).min(r_h).max(1) as i32;

        let rect = if self.narrowed_portal {
            let x0 = ((self.viewport[0] >> 20) + min_x64).max(min_x64);
            let y0 = ((self.viewport[1] >> 20) + min_y64).max(min_y64);
            let x1 = (((self.viewport[0] + self.viewport[2] * 2 + 0xFFFFF) >> 20) + min_x64)
                .min(max_x64);
            let y1 = (((self.viewport[1] + self.viewport[3] * 2 + 0xFFFFF) >> 20) + min_y64)
                .min(max_y64);
            let pw = (x1 - x0).max(1) as i32;
            let ph = (y1 - y0).max(1) as i32;
            [x0 as i32, y0 as i32, pw, ph]
        } else {
            let x = ((self.viewport[0] >> 20) + min_x64) as i32;
            let y = ((self.viewport[1] >> 20) + min_y64) as i32;
            let hw = (self.viewport[2] >> 20) + 1;
            let hh = (self.viewport[3] >> 20) + 1;
            let pw = (hw * 2).min(r_w).max(1) as i32;
            let ph = (hh * 2).min(r_h).max(1) as i32;
            [x, y, pw, ph]
        };

        let mut p = [0.0f32; 16];
        if self.near_z > DEVICE_VIEW_MIN_NEAR && (self.far_z - self.near_z).abs() > 1e-9 {
            let d = self.far_z - self.near_z;
            let m = &self.proj_mat.m;
            p[0] = m[0];
            p[5] = m[8];
            p[8] = m[3];
            p[9] = m[5];
            if self.narrowed_portal {
                let [vwx, vwy, vww, vwh] = rect;
                let m0 = &root.proj_mat.m;
                let sx = f64::from(root_w) / f64::from(vww);
                let ox = (2.0 * f64::from(root_x - vwx) + f64::from(root_w - vww)) / f64::from(vww);
                let sy = f64::from(root_h) / f64::from(vwh);
                let oy = (2.0 * f64::from(vwy - root_y) + f64::from(vwh - root_h)) / f64::from(vwh);
                p[0] = (f64::from(m0[0]) * sx) as f32;
                p[8] = (f64::from(m0[3]) * sx + ox) as f32;
                p[5] = (f64::from(m0[8]) * sy) as f32;
                p[9] = (f64::from(m0[5]) * sy + oy) as f32;
            }
            p[10] = (self.far_z / d) as f32;
            p[11] = 1.0;
            p[14] = -(self.near_z * self.far_z / d) as f32;
        } else {
            p[0] = 1.0;
            p[5] = 1.0;
            p[10] = 1.0;
            p[15] = 1.0;
        }

        DeviceViewportProjection { rect, proj_4x4: p }
    }

    #[must_use]
    pub fn eye_local(&self) -> Vec3 {
        // `proj_mat` has zero translation (`m[9..11] == 0`), so `(M * V * P)^(-1).m[9..11]`
        // equals `(M * V)^(-1).m[9..11]` algebraically without narrow-portal `2/w` ill-conditioning.
        let inv = self.model_mat.mul_mat(&self.cam_view_mat).inverse();
        Vec3::new(inv.m[9], inv.m[10], inv.m[11])
    }

    #[must_use]
    pub fn push_model(&self, world: &Mat3x4, mode: MatrixMode) -> Self {
        let next_model = match mode {
            MatrixMode::Local => world.mul_mat(&self.model_mat),
            MatrixMode::WorldOnly | MatrixMode::ParentComposed => *world,
        };
        let next_mvp = next_model
            .mul_mat(&self.cam_view_mat)
            .mul_mat(&self.proj_mat);
        Self {
            mvp_mat: next_mvp,
            model_mat: next_model,
            ..*self
        }
    }
}

/// Retail `Render_PortalView` (`src/engine/renderer.cpp:5963-6105`).
///
/// Clips the portal quad against the 4 side planes (`4, 16, 8, 2`), narrows
/// the projection matrix & viewport to the projected NDC box (or keeps the
/// full view when any clipped corner is behind `y < 0.1`), and optionally
/// applies the mirror reflection transform. Enforces `MAX_PORTAL_DEPTH` (`18`)
/// on all paths including the behind-eye fallback.
#[must_use]
pub fn render_portal_view(
    state: &PortalViewState,
    corners: &[Vec3; 4],
    mirror: bool,
) -> Option<PortalViewState> {
    if state.depth >= MAX_PORTAL_DEPTH {
        return None;
    }
    let mut poly: Vec<Vec3> = corners
        .iter()
        .map(|&p| p.transform_point(&state.mvp_mat))
        .collect();

    for plane in [4u32, 16, 8, 2] {
        poly = clip_poly_plane(&poly, plane);
        if poly.is_empty() {
            return None;
        }
    }

    let mut x0 = 1.0_f32;
    let mut x1 = -1.0_f32;
    let mut y0 = 1.0_f32;
    let mut y1 = -1.0_f32;

    for &v in &poly {
        if f64::from(v.y) < PORTAL_BEHIND_EYE_Y {
            // Behind-eye fallback: keep whole view, increment depth (no mirror flip per C++).
            return Some(PortalViewState {
                depth: state.depth + 1,
                mirror_parity: state.mirror_parity ^ mirror,
                ..*state
            });
        }
        let x = f64::from(v.x) / f64::from(v.y);
        let y = (f64::from(v.z) / f64::from(v.y)) as f32;
        if f64::from(x0) > x {
            x0 = x as f32;
        }
        if f64::from(x1) < x {
            x1 = x as f32;
        }
        if y0 > y {
            y0 = y;
        }
        if y1 < y {
            y1 = y;
        }
    }

    if gt_or_nan(x0, 1.0) || gt_or_nan(y0, 1.0) || x1 < -1.0 || y1 < -1.0 {
        return None;
    }
    x0 = x0.max(-1.0);
    x1 = x1.min(1.0);
    y0 = y0.max(-1.0);
    y1 = y1.min(1.0);
    if ge_or_nan(x0, x1) || ge_or_nan(y0, y1) {
        return None;
    }

    let cx = ((f64::from(x1) + f64::from(x0)) * 0.5) as f32;
    let cy = ((f64::from(y1) + f64::from(y0)) * 0.5) as f32;
    let w = (f64::from(x1) - f64::from(x0)) as f32;
    let h = (f64::from(y1) - f64::from(y0)) as f32;

    let mut narrow = Mat3x4::from_array([
        1.0, 0.0, 0.0, //
        -cx, 1.0, -cy, //
        0.0, 0.0, 1.0, //
        0.0, 0.0, 0.0,
    ]);
    let sc = Mat3x4::scale(Vec3::new(
        (2.0 / f64::from(w)) as f32,
        1.0,
        (2.0 / f64::from(h)) as f32,
    ));
    narrow.transform_in_place(&sc);
    let next_proj = state.proj_mat.mul_mat(&narrow);

    let next_model = if mirror {
        let q0 = corners[0];
        let q1 = corners[1];
        let q2 = corners[2];
        let a = f64::from(q2.x) - f64::from(q1.x);
        let b = f64::from(q2.y) - f64::from(q1.y);
        let c = f64::from(q2.z) - f64::from(q1.z);
        let d0 = (f64::from(q0.x) - f64::from(q1.x)) as f32;
        let d1 = (f64::from(q0.y) - f64::from(q1.y)) as f32;
        let d2 = f64::from(q0.z) - f64::from(q1.z);
        let n = Vec3::new(
            (c * f64::from(d1) - b * d2) as f32,
            (d2 * a - c * f64::from(d0)) as f32,
            (b * f64::from(d0) - f64::from(d1) * a) as f32,
        );
        let (az, po) = n.to_angles();
        let tr = Mat3x4::translation(-q0);
        let rz = Mat3x4::rotation_z(-az);
        let rx = Mat3x4::rotation_x(-po);
        let frame = tr.mul_mat(&rz).mul_mat(&rx);
        let inv_frame = frame.inverse();
        let flip_x = Mat3x4::from_array([
            -1.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, //
            0.0, 0.0, 1.0, //
            0.0, 0.0, 0.0,
        ]);
        let refl = frame.mul_mat(&flip_x).mul_mat(&inv_frame);
        state.model_mat.mul_mat(&refl)
    } else {
        state.model_mat
    };

    // Exact retail `Render_PortalView` viewport narrowing (`renderer.cpp:6090-6104`).
    let big_w = state.viewport[2];
    let big_h = state.viewport[3];
    let bx = ((f64::from(x0) + 1.0) * (big_w as f64)) as i64;
    let by = ((1.0 - f64::from(y1)) * (big_h as f32 as f64)) as i64;
    let mut bw = 32768i64 - ((big_w as f64) * f64::from(w) * -0.5) as i64;
    let mut bh = 32768i64 - ((big_h as f32 as f64) * f64::from(h) * -0.5) as i64;
    if bx + bw * 2 > 2 * big_w {
        bw = big_w - (bx >> 1);
    }
    if by + bh * 2 > 2 * big_h {
        bh = big_h - (by >> 1);
    }

    let next_mvp = next_model.mul_mat(&state.cam_view_mat).mul_mat(&next_proj);
    Some(PortalViewState {
        mvp_mat: next_mvp,
        model_mat: next_model,
        cam_view_mat: state.cam_view_mat,
        proj_mat: next_proj,
        viewport: [state.viewport[0] + bx, state.viewport[1] + by, bw, bh],
        near_z: state.near_z,
        far_z: state.far_z,
        has_d3d_device: state.has_d3d_device,
        depth: state.depth + 1,
        mirror_parity: state.mirror_parity ^ mirror,
        narrowed_portal: true,
    })
}

fn clip_inside(v: Vec3, plane: u32) -> bool {
    match plane {
        1 => v.y >= 1.0,
        2 => le_or_nan(-v.y, v.x),
        4 => le_or_nan(v.z, v.y),
        8 => le_or_nan(-v.y, v.z),
        16 => le_or_nan(v.x, v.y),
        _ => true,
    }
}

fn clip_edge_vertex(a: Vec3, b: Vec3, plane: u32) -> Vec3 {
    let dx = (f64::from(b.x) - f64::from(a.x)) as f32;
    let dy = (f64::from(b.y) - f64::from(a.y)) as f32;
    let dz = (f64::from(b.z) - f64::from(a.z)) as f32;
    let t = match plane {
        1 => (1.0 - f64::from(a.y)) / f64::from(dy),
        2 => -((f64::from(a.y) + f64::from(a.x)) / (f64::from(dy) + f64::from(dx))),
        4 => -((f64::from(a.y) - f64::from(a.z)) / (f64::from(dy) - f64::from(dz))),
        8 => -((f64::from(a.z) + f64::from(a.y)) / (f64::from(dz) + f64::from(dy))),
        16 => -((f64::from(a.y) - f64::from(a.x)) / (f64::from(dy) - f64::from(dx))),
        _ => f64::from(a.y),
    };
    Vec3::new(
        (t * f64::from(dx) + f64::from(a.x)) as f32,
        (t * f64::from(dy) + f64::from(a.y)) as f32,
        (t * f64::from(dz) + f64::from(a.z)) as f32,
    )
}

/// Safe Rust equivalent of `Rn_ClipIds` (`renderer.cpp:1687-1717`) with bounded indexing.
fn clip_poly_plane(verts: &[Vec3], plane: u32) -> Vec<Vec3> {
    if verts.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(verts.len() + 2);
    let first_in = clip_inside(verts[0], plane);
    let mut prev_in = first_in;
    let mut last_v = verts[0];

    for (i, &v) in verts.iter().enumerate() {
        let cur_in = clip_inside(v, plane);
        if i > 0 && cur_in != prev_in {
            out.push(clip_edge_vertex(v, last_v, plane));
        }
        if cur_in {
            out.push(v);
        }
        last_v = v;
        prev_in = cur_in;
    }
    if first_in != prev_in {
        out.push(clip_edge_vertex(verts[0], last_v, plane));
    }
    out
}

/// Configuration for LOD distance scaling (`Lod_Draw` & `Sce_5f8f10`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LodConfig {
    /// Retail `ren->v8456` detail slider (`0..=100`; `0` = max detail).
    pub detail_setting: i32,
    /// Legacy `Render_Level(v)` screen height (typically `480`).
    pub render_level: i32,
    /// Optional HiDPI drawable height (`HT2_ENABLE_SDL3` scaling in `Lod_Draw` / `Sce_5f8f10`).
    /// `None` preserves strict 480p original retail parity.
    pub hidpi_drawable_height: Option<u32>,
    /// Deviation DEV-032: when `true`, forces the highest-detail slot on LOD nodes
    /// (`n - 1` for `mode == 1`, `0` for `mode == 0`/other, zero fade blending) and
    /// forces slot `0` on unnamed `SphereInside` volume LODs.
    pub no_lod: bool,
}

impl Default for LodConfig {
    fn default() -> Self {
        Self {
            detail_setting: 0,
            render_level: 480,
            hidpi_drawable_height: None,
            no_lod: false,
        }
    }
}

/// Selected LOD slot(s) and fade alpha (`0..=255`) returned by [`select_lod_slot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LodSelection {
    pub primary_slot: usize,
    pub primary_alpha: u8,
    pub fade_neighbor: Option<(usize, u8)>,
}

/// Retail `Lod_Draw` (`src/engine/scene.cpp:4325-4435`).
///
/// Guards `i == 0` when `fade == true` so safe Rust never performs the C++
/// `dists[i - 1]` OOB read (`scene.cpp:4415`).
#[must_use]
pub fn select_lod_slot(
    mode: u8,
    fade: bool,
    center: Vec3,
    radius: f32,
    dists: &[f32],
    state: &PortalViewState,
    cfg: LodConfig,
) -> Option<LodSelection> {
    let n = dists.len();
    if n == 0 {
        return None;
    }
    // Deviation DEV-032: when `no_lod` is enabled, keep `mode == 1`'s behind-camera/NaN guard
    // below and otherwise force the highest-detail slot without alpha crossfade.
    if cfg.no_lod && mode != 1 {
        return Some(LodSelection {
            primary_slot: 0,
            primary_alpha: 255,
            fade_neighbor: None,
        });
    }
    let dist = match mode {
        1 => {
            let m = &state.mvp_mat.m;
            (f64::from(m[7]) * f64::from(center.z)
                + f64::from(center.y) * f64::from(m[4])
                + f64::from(m[1]) * f64::from(center.x)
                + f64::from(m[10])) as f32
        }
        0 => {
            let w = center.transform_point(&state.model_mat);
            let c = &state.cam_view_mat.m;
            (f64::from(w.y) * f64::from(c[4])
                + f64::from(w.z) * f64::from(c[7])
                + f64::from(w.x) * f64::from(c[1])
                + f64::from(c[10])) as f32
        }
        _ => {
            let mv = state.model_mat.mul_mat(&state.cam_view_mat);
            let pl = Plane::new(center, radius).transform(&mv);
            let l = pl.normal.length();
            (f64::from(pl.d) / l) as f32
        }
    };

    let (slot, metric) = if mode == 1 {
        let pm = &state.proj_mat.m;
        let m = f64::from(pm[0]).max(f64::from(pm[4]));
        let q = f64::from(100 - cfg.detail_setting) * f64::from(radius) * m * 0.01;
        if le_or_nan(f64::from(dist) + q, 1.0) {
            return None;
        }
        if cfg.no_lod {
            return Some(LodSelection {
                primary_slot: n - 1,
                primary_alpha: 255,
                fade_neighbor: None,
            });
        }
        if f64::from(dist) < 0.01 {
            (n - 1, dist)
        } else {
            let mut half = cfg.render_level / 2;
            if let Some(draw_h) = cfg.hidpi_drawable_height {
                let native_half = ((draw_h as i32) * 2) / 3;
                if native_half > half {
                    half = native_half;
                }
            }
            let r = (f64::from(half) * ((q + q) / f64::from(dist))) as f32;
            let mut chosen = None;
            for i in (0..n).rev() {
                if dists[i] < r {
                    chosen = Some(i);
                    break;
                }
            }
            (chosen?, r)
        }
    } else {
        let lod_scale = match cfg.hidpi_drawable_height {
            Some(draw_h) if draw_h > 480 => 480.0 / f64::from(draw_h),
            _ => 1.0,
        };
        let r = (f64::from(100 - cfg.detail_setting) * f64::from(dist) * 0.01 * lod_scale) as f32;
        let mut chosen = None;
        for (i, &d_i) in dists.iter().enumerate() {
            if d_i > r {
                chosen = Some(i);
                break;
            }
        }
        (chosen?, r)
    };

    if !fade {
        return Some(LodSelection {
            primary_slot: slot,
            primary_alpha: 255,
            fade_neighbor: None,
        });
    }

    // Safe guard for `slot == 0` (C++ read `dists[-1]` at `scene.cpp:4415`).
    let prev_d = if slot > 0 {
        f64::from(dists[slot - 1])
    } else {
        0.0
    };
    let denom = f64::from(dists[slot]) - prev_d;
    let t = if denom.abs() < 1e-12 {
        0.5
    } else {
        ((f64::from(metric) - prev_d) / denom).clamp(0.0, 1.0)
    };
    let fade_neighbor = if slot > 0 && t < 0.5 {
        Some((slot - 1, ((1.0 - (t + t)) * 255.0) as u8))
    } else if slot + 1 < n && t > 0.5 {
        Some((slot + 1, ((t - 0.5) * 510.0) as u8))
    } else {
        None
    };

    Some(LodSelection {
        primary_slot: slot,
        primary_alpha: 255,
        fade_neighbor,
    })
}

/// Retail `Sce_5f8f10` (`src/engine/scene.cpp:1219-1248`): returns slot `0`
/// (detail inside volume) or slot `1` (outside volume), with optional HiDPI
/// sphere radius boost and `cfg.no_lod` override for unnamed sphere volumes.
#[must_use]
pub fn select_volume_lod(
    shape: &SceneShape,
    eye_local: Vec3,
    is_unnamed: bool,
    has_slot0_children: bool,
    cluster_name: Option<&str>,
    cfg: LodConfig,
) -> usize {
    if cfg.no_lod
        && is_unnamed
        && has_slot0_children
        && matches!(shape, SceneShape::SphereInside { .. })
    {
        return 0;
    }
    let mut k = if volume_contains(shape, eye_local) {
        0usize
    } else {
        1usize
    };
    if k == 1
        && is_unnamed
        && has_slot0_children
        && let Some(draw_h) = cfg.hidpi_drawable_height
        && let SceneShape::SphereInside { center, radius } = shape
    {
        let base_h = if cluster_name.is_some_and(|c| c.eq_ignore_ascii_case("trucks")) {
            240.0
        } else {
            480.0
        };
        if f64::from(draw_h) > base_h {
            let dx = f64::from(eye_local.x) - f64::from(center.x);
            let dy = f64::from(eye_local.y) - f64::from(center.y);
            let dz = f64::from(eye_local.z) - f64::from(center.z);
            let r = f64::from(*radius) * (f64::from(draw_h) / base_h);
            if dx * dx + dy * dy + dz * dz <= r * r {
                k = 0;
            }
        }
    }
    k
}

/// Input camera configuration for [`collect_visible`] and [`collect_visible_interpolated`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisibilityCamera {
    pub view_mat: Mat3x4,
    pub proj_mat: Mat3x4,
    pub near_z: f64,
    pub far_z: f64,
    pub viewport_width: i32,
    pub viewport_height: i32,
    pub has_d3d_device: bool,
    pub lod_config: LodConfig,
    /// Root fog start distance (`CluCamParams::fogStart` / `Render_SetFog`).
    pub fog_start: f64,
    /// Root fog end distance (`CluCamParams::fogEnd` / `Render_SetFog`).
    pub fog_end: f64,
    /// Root fog palette index (`< 0` disables fog; `>= 0` indexes `Palette256::rgb`).
    pub fog_palette_idx: i32,
    /// Root ambient RGB intensity (`[0.0..=1.0]`).
    pub ambient: [f64; 3],
    /// Active room projected-lightmap slot (`CluRenderer::v8660`, `< 0` disables `Sce_5fcba0`).
    pub env_map_slot: i32,
}

impl Default for VisibilityCamera {
    fn default() -> Self {
        Self {
            view_mat: Mat3x4::IDENTITY,
            proj_mat: Mat3x4::IDENTITY,
            near_z: 0.5,
            far_z: 1000.0,
            viewport_width: 640,
            viewport_height: 480,
            has_d3d_device: true,
            lod_config: LodConfig::default(),
            fog_start: 200.0,
            fog_end: 800.0,
            fog_palette_idx: -1,
            ambient: [0.5, 0.5, 0.5],
            env_map_slot: -1,
        }
    }
}

/// Lexically scoped fog & ambient state (`Node_DrawWithFog`, `scene.cpp:2076-2098`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScopedFogAmbient {
    pub fog_start: f64,
    pub fog_end: f64,
    /// Direct palette index (`< 0` disables fog).
    pub fog_palette_idx: i32,
    pub ambient: [f64; 3],
}

/// Room projected-environment texture & UV bounds (`Sce_5fcba0`, `scene.cpp:1224-1246`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoomEnvMap {
    pub cluster: ClusterId,
    pub material_idx: usize,
    pub bounds: [f32; 4],
}

/// Enabled scene light node instance captured with its enclosing world matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScopedLightInstance {
    pub node: NodeId,
    pub cluster: ClusterId,
    pub world_mat: Mat3x4,
}

/// Kind of visible render packet emitted by [`collect_visible`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrawPacketKind {
    Mesh,
    FlatFaceChain,
    Billboard,
    SpriteLod,
    PointCloud,
    Light,
    /// Procedural swaying/knockable roadside tree (`$$TreeGenerator1`, `raw_kind == 40`).
    ProceduralTree,
    /// Cylindrical vertical pedestrian billboard (`$$People` / `Fx_ReflectionQuad`).
    PeopleBillboard,
    /// Streetlamp / base lamp glare callback (`$$DynamicGlow` / `$$StaticGlow` / `LampGlows_Draw`).
    LampGlow,
}

/// Visible B3D Kind 25 ambient sound emitter collected during read-only visibility traversal
/// (`SoundSource_Update`: e.g. `wa_fallSound`, `applauseSound`).
#[derive(Debug, Clone, PartialEq)]
pub struct VisibleSoundSource {
    pub node: NodeId,
    pub cluster: ClusterId,
    pub sound_name: String,
    pub world_pos: Vec3,
    pub axis: Vec3,
    pub dist_lo: f32,
    pub dist_hi: f32,
    pub volume: f32,
    pub sound_kind: i32,
}

/// Visible B3D `$$WeldingSparkles` emitter collected during read-only visibility traversal
/// (`Fx_ScrapeSpark`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisibleWeldingEmitter {
    pub node: NodeId,
    pub cluster: ClusterId,
    pub world_pos: Vec3,
    pub dir: Vec3,
}

/// Pure, immutable render submission packet produced by read-only traversal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrawPacket {
    pub node: NodeId,
    pub cluster: ClusterId,
    pub kind: DrawPacketKind,
    pub world_mat: Mat3x4,
    pub clip_flags: u32,
    pub alpha: u8,
    pub mirror_parity: bool,
    pub active_vertex_group: Option<NodeId>,
    /// Index into [`VisibilityFrame::views`].
    pub view_idx: usize,
    /// Index into [`VisibilityFrame::fog_scopes`].
    pub fog_idx: usize,
    /// `true` inside a `"noz*"` group (`Obj_DrawTested`, `scene.cpp:639-652`).
    pub noz_override: bool,
    /// Index into [`VisibilityFrame::room_envs`] when an active room projected lightmap applies.
    pub room_env_idx: Option<usize>,
    /// Indices into [`VisibilityFrame::scoped_lights`] (`0..local_light_count`).
    pub local_light_indices: [u16; MAX_SCOPED_PACKET_LIGHTS],
    pub local_light_count: u8,
}

/// Output of a single read-only visibility pass.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VisibilityFrame {
    pub packets: Vec<DrawPacket>,
    pub visited_rooms: Vec<NodeId>,
    pub traversed_portals: Vec<NodeId>,
    pub views: Vec<PortalViewState>,
    pub fog_scopes: Vec<ScopedFogAmbient>,
    pub room_envs: Vec<RoomEnvMap>,
    pub scoped_lights: Vec<ScopedLightInstance>,
    pub global_lights: Vec<ScopedLightInstance>,
    /// B3D Kind 25 sound sources (`SceneNodeKind::SoundSource`) reached during traversal.
    pub sound_sources: Vec<VisibleSoundSource>,
    /// B3D `$$WeldingSparkles` emitters visible in the frustum.
    pub welding_emitters: Vec<VisibleWeldingEmitter>,
}

#[derive(Clone, Copy)]
struct LexicalDrawScope {
    view_idx: usize,
    fog_idx: usize,
    noz_override: bool,
    in_mirror_room: bool,
    room_env_idx: Option<usize>,
    local_lights: [u16; MAX_SCOPED_PACKET_LIGHTS],
    local_light_count: u8,
    alpha: u8,
    vertex_group: Option<NodeId>,
    switch_override_inst: Option<NodeId>,
    pose_alpha: f32,
}

/// Performs read-only frustum, portal, BSP, switch, volume-LOD, and distance-LOD
/// traversal starting from `root` at `pose_alpha = 1.0`.
#[must_use]
pub fn collect_visible(
    graph: &SceneGraph,
    root: NodeId,
    camera: &VisibilityCamera,
) -> VisibilityFrame {
    collect_visible_interpolated(graph, root, camera, 1.0)
}

/// Performs read-only visibility traversal sampling dynamic node poses at `pose_alpha` (`0.0..=1.0`).
#[must_use]
pub fn collect_visible_interpolated(
    graph: &SceneGraph,
    root: NodeId,
    camera: &VisibilityCamera,
    pose_alpha: f32,
) -> VisibilityFrame {
    collect_visible_interpolated_with_overrides(
        graph,
        LayeredOverrides::empty(),
        root,
        camera,
        pose_alpha,
    )
}

/// Performs read-only visibility traversal with [`LayeredOverrides`] (matrices, switches, hidden
/// flags, `EnvFog`, and `Light` overrides) without mutating [`SceneGraph`].
#[must_use]
pub fn collect_visible_interpolated_with_overrides(
    graph: &SceneGraph,
    overrides: LayeredOverrides<'_>,
    root: NodeId,
    camera: &VisibilityCamera,
    pose_alpha: f32,
) -> VisibilityFrame {
    let root_view = PortalViewState::from_camera(camera);
    let mut frame = VisibilityFrame {
        packets: Vec::new(),
        visited_rooms: Vec::new(),
        traversed_portals: Vec::new(),
        views: vec![root_view],
        fog_scopes: vec![ScopedFogAmbient {
            fog_start: camera.fog_start,
            fog_end: camera.fog_end,
            fog_palette_idx: camera.fog_palette_idx,
            ambient: camera.ambient,
        }],
        room_envs: Vec::new(),
        scoped_lights: Vec::new(),
        global_lights: Vec::new(),
        sound_sources: Vec::new(),
        welding_emitters: Vec::new(),
    };

    let mut visited_portal_pass = BTreeSet::new();
    visited_portal_pass.insert(root);
    GlobalLightWalk {
        graph,
        overrides,
        pose_alpha,
        visited_rooms: &mut visited_portal_pass,
        out: &mut frame.global_lights,
    }
    .walk(root, &root_view, None, 0);

    let mut visited_rooms = BTreeSet::new();
    let init_scope = LexicalDrawScope {
        view_idx: 0,
        fog_idx: 0,
        noz_override: false,
        in_mirror_room: false,
        room_env_idx: None,
        local_lights: [0; MAX_SCOPED_PACKET_LIGHTS],
        local_light_count: 0,
        alpha: 255,
        vertex_group: None,
        switch_override_inst: None,
        pose_alpha,
    };
    VisibilityWalk {
        graph,
        overrides,
        lod_cfg: camera.lod_config,
        env_map_slot: camera.env_map_slot,
        visited_rooms: &mut visited_rooms,
        frame: &mut frame,
    }
    .visit_node(root, &root_view, init_scope, 0);
    frame
}

fn find_root_node(graph: &SceneGraph, mut cur: NodeId) -> NodeId {
    let mut hops = 0usize;
    while hops < 64 {
        let Some(p) = graph.node(cur).and_then(|n| n.parent) else {
            break;
        };
        cur = p;
        hops += 1;
    }
    cur
}

/// Retail `CluNode_VPass` (`framework.cpp:3702`) + `Sce_5f39a0` (`scene.cpp:914-922`) +
/// `Portal_Pass` (`scene.cpp:2934-2954`): collects `global_pass && i136 != 0` lights
/// without frustum culling across non-mirror portals within `1000.0` units.
struct GlobalLightWalk<'a> {
    graph: &'a SceneGraph,
    overrides: LayeredOverrides<'a>,
    pose_alpha: f32,
    visited_rooms: &'a mut BTreeSet<NodeId>,
    out: &'a mut Vec<ScopedLightInstance>,
}

impl GlobalLightWalk<'_> {
    fn descend_slot(
        &mut self,
        node_id: NodeId,
        slot_idx: usize,
        state: &PortalViewState,
        switch_inst: Option<NodeId>,
        depth: usize,
    ) {
        let Some(children) = self.graph.node(node_id).and_then(|n| n.slots.get(slot_idx)) else {
            return;
        };
        for &ch in children {
            self.walk(ch, state, switch_inst, depth + 1);
        }
    }

    fn walk(
        &mut self,
        node_id: NodeId,
        state: &PortalViewState,
        switch_inst: Option<NodeId>,
        depth: usize,
    ) {
        if depth >= 64 {
            return;
        }
        let graph = self.graph;
        let overrides = self.overrides;
        let pose_alpha = self.pose_alpha;
        let Some(node) = graph.node(node_id) else {
            return;
        };
        if overrides
            .hidden(node_id)
            .unwrap_or_else(|| node.is_hidden())
        {
            return;
        }

        match &node.kind {
            SceneNodeKind::PlaneOrder { .. } => {
                // `Sce_5f4920` (`scene.cpp:907-909`): visits slots 0, 1, 2 unconditionally.
                for slot in 0..3 {
                    self.descend_slot(node_id, slot, state, switch_inst, depth);
                }
            }
            SceneNodeKind::Matrix { .. } => {
                let (w, mode) =
                    node_world_matrix_with_overrides(graph, overrides, node_id, pose_alpha);
                let next = state.push_model(&w, mode);
                self.descend_slot(node_id, 0, &next, switch_inst, depth);
            }
            SceneNodeKind::TransformGroup { world_node, .. }
            | SceneNodeKind::VertexGroup2 { world_node, .. } => {
                let next = match *world_node {
                    Some(xid) => {
                        let (w, mode) =
                            node_world_matrix_with_overrides(graph, overrides, xid, pose_alpha);
                        state.push_model(&w, mode)
                    }
                    None => *state,
                };
                self.descend_slot(node_id, 0, &next, switch_inst, depth);
            }
            SceneNodeKind::Instance {
                transform_node,
                target_node,
                switch_overrides,
                ..
            } => {
                let Some(target) = *target_node else {
                    return;
                };
                let next = match *transform_node {
                    Some(xid) => {
                        let (w, mode) =
                            node_world_matrix_with_overrides(graph, overrides, xid, pose_alpha);
                        state.push_model(&w, mode)
                    }
                    None => *state,
                };
                let next_inst = if switch_overrides.is_empty() {
                    switch_inst
                } else {
                    Some(node_id)
                };
                self.walk(target, &next, next_inst, depth + 1);
            }
            SceneNodeKind::Switch {
                active_slot,
                refer_node,
                ..
            } => {
                let idx = overrides.resolve_switch_slot(
                    graph,
                    switch_inst,
                    node_id,
                    *active_slot,
                    *refer_node,
                );
                if idx >= 0 {
                    self.descend_slot(node_id, idx as usize, state, switch_inst, depth);
                }
            }
            SceneNodeKind::VolumeSplit { shape } => {
                // `Sce_5f8f70` (`scene.cpp:925-934`).
                let slot = usize::from(!volume_contains(shape, state.eye_local()));
                self.descend_slot(node_id, slot, state, switch_inst, depth);
            }
            SceneNodeKind::Light {
                i136, global_pass, ..
            } => {
                self.descend_slot(node_id, 0, state, switch_inst, depth);
                let eff_enabled = overrides
                    .light(node_id)
                    .and_then(|o| o.enabled)
                    .unwrap_or(*i136);
                if *global_pass && eff_enabled != 0 {
                    self.out.push(ScopedLightInstance {
                        node: node_id,
                        cluster: node.cluster,
                        world_mat: state.model_mat,
                    });
                }
            }
            SceneNodeKind::Portal(portal) => {
                if portal.mirror {
                    return;
                }
                let Some(target) = portal.resolved_target else {
                    return;
                };
                let eye = state.eye_local();
                let d = portal.corners[0] - eye;
                if d.dot(portal.normal) > PORTAL_PASS_DOT_EPS
                    && d.length() < PORTAL_PASS_MAX_DIST
                    && self.visited_rooms.insert(target)
                {
                    self.walk(target, state, switch_inst, depth + 1);
                }
            }
            SceneNodeKind::Room { .. }
            | SceneNodeKind::SortedGroup
            | SceneNodeKind::NamedGroup { .. }
            | SceneNodeKind::MidGroup { .. }
            | SceneNodeKind::EnvFog { .. }
            | SceneNodeKind::VertexGroup1 { .. } => {
                self.descend_slot(node_id, 0, state, switch_inst, depth);
            }
            SceneNodeKind::Lod { .. } => {
                // `Sce_5fa310` (`scene.cpp:873`): global pass visits `SlotCount() - 1` (highest-detail slot).
                if !node.slots.is_empty() {
                    self.descend_slot(node_id, node.slots.len() - 1, state, switch_inst, depth);
                }
            }
            SceneNodeKind::Mesh { .. }
            | SceneNodeKind::FlatFaceChain { .. }
            | SceneNodeKind::Billboard { .. }
            | SceneNodeKind::SpriteLod { .. }
            | SceneNodeKind::PointCloud { .. }
            | SceneNodeKind::Trigger { .. }
            | SceneNodeKind::SoundSource { .. }
            | SceneNodeKind::Callback { .. } => {}
        }
    }
}

struct VisibilityWalk<'a> {
    graph: &'a SceneGraph,
    overrides: LayeredOverrides<'a>,
    lod_cfg: LodConfig,
    env_map_slot: i32,
    visited_rooms: &'a mut BTreeSet<NodeId>,
    frame: &'a mut VisibilityFrame,
}

impl VisibilityWalk<'_> {
    fn visit_node(
        &mut self,
        node_id: NodeId,
        state: &PortalViewState,
        scope: LexicalDrawScope,
        depth: usize,
    ) {
        let graph = self.graph;
        let overrides = self.overrides;
        let lod_cfg = self.lod_cfg;
        let env_map_slot = self.env_map_slot;
        if depth >= 64 {
            return;
        }
        let Some(node) = graph.node(node_id) else {
            return;
        };
        if overrides
            .hidden(node_id)
            .unwrap_or_else(|| node.is_hidden())
        {
            return;
        }

        match &node.kind {
            SceneNodeKind::Room {
                env_params,
                env_mat_table,
                ..
            } => {
                // Do not short-circuit revisited rooms: mirror portals and multi-window views
                // legitimately re-enter the same room under a narrowed/reflected frustum;
                // recursion terminates via `MAX_PORTAL_DEPTH` (18) and frustum culling.
                if self.visited_rooms.insert(node_id) {
                    self.frame.visited_rooms.push(node_id);
                }
                // `Sce_5fcba0` (`scene.cpp:1224-1246`): bind room env lightmap if `env_params` is present.
                let mut next_scope = scope;
                if let Some(bounds64) = *env_params {
                    if env_map_slot >= 0
                        && let Some(&mat_k) = env_mat_table.get(env_map_slot as usize)
                        && mat_k >= 0
                    {
                        let idx = self.frame.room_envs.len();
                        self.frame.room_envs.push(RoomEnvMap {
                            cluster: node.cluster,
                            material_idx: mat_k as usize,
                            bounds: [
                                bounds64[0] as f32,
                                bounds64[1] as f32,
                                bounds64[2] as f32,
                                bounds64[3] as f32,
                            ],
                        });
                        next_scope.room_env_idx = Some(idx);
                    } else {
                        next_scope.room_env_idx = None;
                    }
                }
                self.visit_slot(node_id, 0, state, next_scope, depth + 1);
            }
            SceneNodeKind::EnvFog {
                d56,
                d64,
                d72,
                d80,
                d88,
                i96,
            } => {
                let clip = view_sphere_clip(
                    &state.mvp_mat,
                    state.near_z,
                    state.far_z,
                    state.has_d3d_device,
                    graph.node_visual_sphere(node_id),
                );
                if clip == FrustumClipFlags::OUTSIDE
                    && !has_transformed_instance_child(graph, node_id)
                {
                    return;
                }
                let fog_idx = self.frame.fog_scopes.len();
                let fog_entry = if let Some(ov) = overrides.env_fog(node_id) {
                    ScopedFogAmbient {
                        fog_start: ov.d56,
                        fog_end: ov.d64,
                        fog_palette_idx: ov.i96,
                        ambient: [ov.d72, ov.d80, ov.d88],
                    }
                } else {
                    ScopedFogAmbient {
                        fog_start: *d56,
                        fog_end: *d64,
                        fog_palette_idx: *i96,
                        ambient: [*d72, *d80, *d88],
                    }
                };
                self.frame.fog_scopes.push(fog_entry);
                let mut next_scope = scope;
                next_scope.fog_idx = fog_idx;
                if node.name.starts_with("noz") {
                    next_scope.noz_override = true;
                }
                self.visit_slot(node_id, 0, state, next_scope, depth + 1);
            }
            SceneNodeKind::SortedGroup
            | SceneNodeKind::NamedGroup { .. }
            | SceneNodeKind::MidGroup { .. } => {
                // `compute_child_bounds` merges raw `Instance` spheres without applying their
                // `transform_node` (matching `Sce_ChildBounds` for physics broadphase parity),
                // leaving wrapper groups around distant `Instance` buildings (e.g. `link_store_ap`)
                // with an untransformed local-origin sphere. Skip wrapper frustum rejection when a
                // direct transformed `Instance` sits underneath so the target clips in its real space.
                let clip = view_sphere_clip(
                    &state.mvp_mat,
                    state.near_z,
                    state.far_z,
                    state.has_d3d_device,
                    graph.node_visual_sphere(node_id),
                );
                if clip == FrustumClipFlags::OUTSIDE
                    && !has_transformed_instance_child(graph, node_id)
                {
                    return;
                }
                let mut next_scope = scope;
                if node.name.starts_with("noz") {
                    next_scope.noz_override = true;
                }
                self.visit_slot(node_id, 0, state, next_scope, depth + 1);
            }
            SceneNodeKind::PlaneOrder { plane } => {
                // Retail `Sce_5f4880` (`scene.cpp:1279-1288`): front => [0, 2, 1], back => [2, 0, 1].
                let inv = state.model_mat.mul_mat(&state.cam_view_mat).inverse();
                let front_first = clip_in_front(&inv, *plane);
                let (first, second) = if front_first { (0, 2) } else { (2, 0) };
                for slot in [first, second, 1] {
                    self.visit_slot(node_id, slot, state, scope, depth + 1);
                }
            }
            SceneNodeKind::Matrix { .. } => {
                let (w, mode) =
                    node_world_matrix_with_overrides(graph, overrides, node_id, scope.pose_alpha);
                let next_state = state.push_model(&w, mode);
                self.visit_slot(node_id, 0, &next_state, scope, depth + 1);
            }
            SceneNodeKind::TransformGroup { world_node, .. } => {
                let next_state = match *world_node {
                    Some(xid) => {
                        let (w, mode) = node_world_matrix_with_overrides(
                            graph,
                            overrides,
                            xid,
                            scope.pose_alpha,
                        );
                        state.push_model(&w, mode)
                    }
                    None => *state,
                };
                if view_sphere_clip(
                    &next_state.mvp_mat,
                    next_state.near_z,
                    next_state.far_z,
                    next_state.has_d3d_device,
                    graph.node_visual_sphere(node_id),
                ) == FrustumClipFlags::OUTSIDE
                    && !has_transformed_instance_child(graph, node_id)
                {
                    return;
                }
                let mut next_scope = scope;
                if node.name.starts_with("noz") {
                    next_scope.noz_override = true;
                }
                self.visit_slot(node_id, 0, &next_state, next_scope, depth + 1);
            }
            SceneNodeKind::VertexGroup2 { world_node, .. } => {
                let next_state = match *world_node {
                    Some(xid) => {
                        let (w, mode) = node_world_matrix_with_overrides(
                            graph,
                            overrides,
                            xid,
                            scope.pose_alpha,
                        );
                        state.push_model(&w, mode)
                    }
                    None => *state,
                };
                if view_sphere_clip(
                    &next_state.mvp_mat,
                    next_state.near_z,
                    next_state.far_z,
                    next_state.has_d3d_device,
                    graph.node_visual_sphere(node_id),
                ) == FrustumClipFlags::OUTSIDE
                    && !has_transformed_instance_child(graph, node_id)
                {
                    return;
                }
                let mut next_scope = scope;
                next_scope.vertex_group = Some(node_id);
                self.visit_slot(node_id, 0, &next_state, next_scope, depth + 1);
            }
            SceneNodeKind::VertexGroup1 { .. } => {
                if view_sphere_clip(
                    &state.mvp_mat,
                    state.near_z,
                    state.far_z,
                    state.has_d3d_device,
                    graph.node_visual_sphere(node_id),
                ) == FrustumClipFlags::OUTSIDE
                {
                    return;
                }
                let mut next_scope = scope;
                next_scope.vertex_group = Some(node_id);
                self.visit_slot(node_id, 0, state, next_scope, depth + 1);
            }
            SceneNodeKind::Instance {
                transform_node,
                target_node,
                owner_tag,
                switch_overrides,
                ..
            } => {
                let Some(target) = *target_node else {
                    return;
                };
                let mut next_state = match *transform_node {
                    Some(xid) => {
                        let (w, mode) = node_world_matrix_with_overrides(
                            graph,
                            overrides,
                            xid,
                            scope.pose_alpha,
                        );
                        state.push_model(&w, mode)
                    }
                    None => *state,
                };
                let mut next_scope = scope;
                if !switch_overrides.is_empty() {
                    next_scope.switch_override_inst = Some(node_id);
                }
                // Deviation DEV-022: a dynamic vehicle straddling a room boundary must not lose
                // protruding body parts to the narrowed portal window of its current room. Check the
                // whole instance sphere against the narrowed portal window, then cull its children
                // against the unclipped base view (`views[0]`). Planar mirror rooms stay clipped.
                if owner_tag.is_some()
                    && transform_node.is_some()
                    && state.narrowed_portal
                    && !scope.in_mirror_room
                {
                    let check_sphere = exact_sphere_union(
                        graph.node_visual_sphere(node_id),
                        graph.node_visual_sphere(target),
                    );
                    if check_sphere.radius > 0.0 {
                        if view_sphere_clip(
                            &next_state.mvp_mat,
                            next_state.near_z,
                            next_state.far_z,
                            next_state.has_d3d_device,
                            check_sphere,
                        ) == FrustumClipFlags::OUTSIDE
                        {
                            return;
                        }
                        let root_view = self.frame.views[0];
                        let unclipped_mvp = next_state
                            .model_mat
                            .mul_mat(&root_view.cam_view_mat)
                            .mul_mat(&root_view.proj_mat);
                        next_state = PortalViewState {
                            mvp_mat: unclipped_mvp,
                            model_mat: next_state.model_mat,
                            depth: next_state.depth,
                            ..root_view
                        };
                        next_scope.view_idx = 0;
                    }
                }
                self.visit_node(target, &next_state, next_scope, depth + 1);
            }
            SceneNodeKind::Switch {
                active_slot,
                refer_node,
                ..
            } => {
                let idx = overrides.resolve_switch_slot(
                    graph,
                    scope.switch_override_inst,
                    node_id,
                    *active_slot,
                    *refer_node,
                );
                if idx >= 0 {
                    self.visit_slot(node_id, idx as usize, state, scope, depth + 1);
                }
            }
            SceneNodeKind::VolumeSplit { shape } => {
                let eye = state.eye_local();
                let cluster_name = graph.cluster(node.cluster).map(|c| c.name.as_str());
                let has_slot0 = node.slots.first().is_some_and(|s| !s.is_empty());
                let slot = select_volume_lod(
                    shape,
                    eye,
                    node.name.is_empty(),
                    has_slot0,
                    cluster_name,
                    lod_cfg,
                );
                self.visit_slot(node_id, slot, state, scope, depth + 1);
            }
            SceneNodeKind::Lod {
                mode,
                fade,
                center,
                radius,
                dists,
            } => {
                let Some(sel) =
                    select_lod_slot(*mode, *fade, *center, *radius, dists, state, lod_cfg)
                else {
                    return;
                };
                if let Some((n_slot, n_alpha)) = sel.fade_neighbor
                    && n_slot < sel.primary_slot
                {
                    let mut ns = scope;
                    ns.alpha = n_alpha;
                    self.visit_slot(node_id, n_slot, state, ns, depth + 1);
                }
                let mut ps = scope;
                ps.alpha = sel.primary_alpha;
                self.visit_slot(node_id, sel.primary_slot, state, ps, depth + 1);
                if let Some((n_slot, n_alpha)) = sel.fade_neighbor
                    && n_slot > sel.primary_slot
                {
                    let mut ns = scope;
                    ns.alpha = n_alpha;
                    self.visit_slot(node_id, n_slot, state, ns, depth + 1);
                }
            }
            SceneNodeKind::Portal(portal) => {
                // `Portal_Draw` (`scene.cpp:4263-4267`): planar mirror with no target reflects its root room.
                let Some(target) = portal
                    .resolved_target
                    .or_else(|| portal.mirror.then(|| find_root_node(graph, node_id)))
                else {
                    return;
                };
                if view_sphere_clip(
                    &state.mvp_mat,
                    state.near_z,
                    state.far_z,
                    state.has_d3d_device,
                    node.sphere,
                ) == FrustumClipFlags::OUTSIDE
                {
                    return;
                }
                let eye = state.eye_local();
                let d = portal.corners[0] - eye;
                if le_or_nan(d.dot(portal.normal), 0.0) {
                    return;
                }
                let Some(portal_state) = render_portal_view(state, &portal.corners, portal.mirror)
                else {
                    return;
                };
                self.frame.traversed_portals.push(node_id);
                let view_idx = self.frame.views.len();
                self.frame.views.push(portal_state);
                let mut next_scope = scope;
                next_scope.view_idx = view_idx;
                next_scope.in_mirror_room = scope.in_mirror_room || portal.mirror;
                // `Portal_Draw` (`scene.cpp:4274-4282`) clears `envTex8632` before entering the target room.
                next_scope.room_env_idx = None;
                self.visit_node(target, &portal_state, next_scope, depth + 1);
            }
            SceneNodeKind::Light {
                i136, global_pass, ..
            } => {
                if *global_pass {
                    return;
                }
                // `Sce_5f3920` (`scene.cpp:982-994`): local lights are NOT frustum-culled by `ln->sphere`;
                // they apply lexically around slot 0 only when `i136 != 0`.
                let mut next_scope = scope;
                let eff_enabled = overrides
                    .light(node_id)
                    .and_then(|o| o.enabled)
                    .unwrap_or(*i136);
                if eff_enabled != 0 {
                    let l_idx = self.frame.scoped_lights.len();
                    if let Ok(idx_u16) = u16::try_from(l_idx)
                        && (next_scope.local_light_count as usize) < MAX_SCOPED_PACKET_LIGHTS
                    {
                        self.frame.scoped_lights.push(ScopedLightInstance {
                            node: node_id,
                            cluster: node.cluster,
                            world_mat: state.model_mat,
                        });
                        next_scope.local_lights[next_scope.local_light_count as usize] = idx_u16;
                        next_scope.local_light_count += 1;
                    }
                    self.frame.packets.push(DrawPacket {
                        node: node_id,
                        cluster: node.cluster,
                        kind: DrawPacketKind::Light,
                        world_mat: state.model_mat,
                        clip_flags: FrustumClipFlags::INSIDE,
                        alpha: scope.alpha,
                        mirror_parity: state.mirror_parity,
                        active_vertex_group: scope.vertex_group,
                        view_idx: scope.view_idx,
                        fog_idx: scope.fog_idx,
                        noz_override: scope.noz_override,
                        room_env_idx: scope.room_env_idx,
                        local_light_indices: next_scope.local_lights,
                        local_light_count: next_scope.local_light_count,
                    });
                }
                self.visit_slot(node_id, 0, state, next_scope, depth + 1);
            }
            SceneNodeKind::Mesh { .. }
            | SceneNodeKind::FlatFaceChain { .. }
            | SceneNodeKind::Billboard { .. }
            | SceneNodeKind::SpriteLod { .. }
            | SceneNodeKind::PointCloud { .. } => {
                let clip = view_sphere_clip(
                    &state.mvp_mat,
                    state.near_z,
                    state.far_z,
                    state.has_d3d_device,
                    graph.node_visual_sphere(node_id),
                );
                if clip == FrustumClipFlags::OUTSIDE {
                    return;
                }
                let pkt_kind = match node.kind {
                    SceneNodeKind::Mesh { .. } => DrawPacketKind::Mesh,
                    SceneNodeKind::FlatFaceChain { .. } => DrawPacketKind::FlatFaceChain,
                    SceneNodeKind::Billboard { .. } => DrawPacketKind::Billboard,
                    SceneNodeKind::SpriteLod { .. } => DrawPacketKind::SpriteLod,
                    SceneNodeKind::PointCloud { .. } => DrawPacketKind::PointCloud,
                    _ => unreachable!(),
                };
                self.frame.packets.push(DrawPacket {
                    node: node_id,
                    cluster: node.cluster,
                    kind: pkt_kind,
                    world_mat: state.model_mat,
                    clip_flags: clip,
                    alpha: scope.alpha,
                    mirror_parity: state.mirror_parity,
                    active_vertex_group: scope.vertex_group,
                    view_idx: scope.view_idx,
                    fog_idx: scope.fog_idx,
                    noz_override: scope.noz_override,
                    room_env_idx: scope.room_env_idx,
                    local_light_indices: scope.local_lights,
                    local_light_count: scope.local_light_count,
                });
            }
            SceneNodeKind::Callback { test_fn, .. } if test_fn == "$$TreeGenerator1" => {
                // Retail `TreeGen_Draw` (`src/engine/media.cpp:5667`): `sphere` stores base XYZ and
                // tree height; shift the culling sphere center up by `0.5 * height` so tall canopies
                // near the top/bottom frustum edge never pop prematurely.
                let base = node.sphere.center;
                let height = node.sphere.radius;
                if height <= 0.05 {
                    return;
                }
                let tree_sph = BoundingSphere::new(
                    Vec3::new(base.x, base.y, base.z + height * 0.5),
                    height * 0.75,
                );
                let clip = view_sphere_clip(
                    &state.mvp_mat,
                    state.near_z,
                    state.far_z,
                    state.has_d3d_device,
                    tree_sph,
                );
                if clip == FrustumClipFlags::OUTSIDE {
                    return;
                }
                self.frame.packets.push(DrawPacket {
                    node: node_id,
                    cluster: node.cluster,
                    kind: DrawPacketKind::ProceduralTree,
                    world_mat: state.model_mat,
                    clip_flags: clip,
                    alpha: scope.alpha,
                    mirror_parity: state.mirror_parity,
                    active_vertex_group: None,
                    view_idx: scope.view_idx,
                    fog_idx: scope.fog_idx,
                    noz_override: scope.noz_override,
                    room_env_idx: scope.room_env_idx,
                    local_light_indices: scope.local_lights,
                    local_light_count: scope.local_light_count,
                });
            }
            SceneNodeKind::Callback { test_fn, info, .. } if test_fn == "$$People" => {
                if info.values.len() != 22 {
                    return;
                }
                let sph = if node.sphere.radius > 0.01 {
                    node.sphere
                } else {
                    BoundingSphere::new(node.sphere.center, 2.5)
                };
                let clip = view_sphere_clip(
                    &state.mvp_mat,
                    state.near_z,
                    state.far_z,
                    state.has_d3d_device,
                    sph,
                );
                if clip == FrustumClipFlags::OUTSIDE {
                    return;
                }
                self.frame.packets.push(DrawPacket {
                    node: node_id,
                    cluster: node.cluster,
                    kind: DrawPacketKind::PeopleBillboard,
                    world_mat: state.model_mat,
                    clip_flags: clip,
                    alpha: scope.alpha,
                    mirror_parity: state.mirror_parity,
                    active_vertex_group: None,
                    view_idx: scope.view_idx,
                    fog_idx: scope.fog_idx,
                    noz_override: scope.noz_override,
                    room_env_idx: scope.room_env_idx,
                    local_light_indices: scope.local_lights,
                    local_light_count: scope.local_light_count,
                });
            }
            SceneNodeKind::Callback { test_fn, .. }
                if test_fn == "$$DynamicGlow" || test_fn == "$$StaticGlow" =>
            {
                if state.mirror_parity {
                    return;
                }
                let sph = if node.sphere.radius > 0.01 {
                    node.sphere
                } else {
                    BoundingSphere::new(node.sphere.center, 4.0)
                };
                let clip = view_sphere_clip(
                    &state.mvp_mat,
                    state.near_z,
                    state.far_z,
                    state.has_d3d_device,
                    sph,
                );
                if clip == FrustumClipFlags::OUTSIDE {
                    return;
                }
                self.frame.packets.push(DrawPacket {
                    node: node_id,
                    cluster: node.cluster,
                    kind: DrawPacketKind::LampGlow,
                    world_mat: state.model_mat,
                    clip_flags: clip,
                    alpha: scope.alpha,
                    mirror_parity: state.mirror_parity,
                    active_vertex_group: None,
                    view_idx: scope.view_idx,
                    fog_idx: scope.fog_idx,
                    noz_override: scope.noz_override,
                    room_env_idx: scope.room_env_idx,
                    local_light_indices: scope.local_lights,
                    local_light_count: scope.local_light_count,
                });
            }
            SceneNodeKind::Callback { test_fn, info, .. } if test_fn == "$$WeldingSparkles" => {
                if info.values.len() >= 6 {
                    let p = Vec3::new(
                        f32::from_bits(info.values[0] as u32),
                        f32::from_bits(info.values[1] as u32),
                        f32::from_bits(info.values[2] as u32),
                    );
                    let n = Vec3::new(
                        f32::from_bits(info.values[3] as u32),
                        f32::from_bits(info.values[4] as u32),
                        f32::from_bits(info.values[5] as u32),
                    );
                    if !(p.x.is_finite()
                        && p.y.is_finite()
                        && p.z.is_finite()
                        && n.x.is_finite()
                        && n.y.is_finite()
                        && n.z.is_finite())
                    {
                        return;
                    }
                    let clip = view_sphere_clip(
                        &state.mvp_mat,
                        state.near_z,
                        state.far_z,
                        state.has_d3d_device,
                        BoundingSphere::new(p, 4.0),
                    );
                    if clip != FrustumClipFlags::OUTSIDE {
                        self.frame.welding_emitters.push(VisibleWeldingEmitter {
                            node: node_id,
                            cluster: node.cluster,
                            world_pos: p.transform_point(&state.model_mat),
                            dir: Vec3::new(
                                n.x * state.model_mat.m[0]
                                    + n.y * state.model_mat.m[3]
                                    + n.z * state.model_mat.m[6],
                                n.x * state.model_mat.m[1]
                                    + n.y * state.model_mat.m[4]
                                    + n.z * state.model_mat.m[7],
                                n.x * state.model_mat.m[2]
                                    + n.y * state.model_mat.m[5]
                                    + n.z * state.model_mat.m[8],
                            ),
                        });
                    }
                }
            }
            SceneNodeKind::SoundSource {
                sound_name,
                pos,
                axis,
                dist_lo,
                dist_hi,
                volume,
                sound_kind,
                ..
            } => {
                if !state.mirror_parity && !sound_name.is_empty() {
                    let world_pos = pos.transform_point(&state.model_mat);
                    let world_axis = Vec3::new(
                        axis.x * state.model_mat.m[0]
                            + axis.y * state.model_mat.m[3]
                            + axis.z * state.model_mat.m[6],
                        axis.x * state.model_mat.m[1]
                            + axis.y * state.model_mat.m[4]
                            + axis.z * state.model_mat.m[7],
                        axis.x * state.model_mat.m[2]
                            + axis.y * state.model_mat.m[5]
                            + axis.z * state.model_mat.m[8],
                    );
                    self.frame.sound_sources.push(VisibleSoundSource {
                        node: node_id,
                        cluster: node.cluster,
                        sound_name: sound_name.clone(),
                        world_pos,
                        axis: world_axis,
                        dist_lo: *dist_lo,
                        dist_hi: *dist_hi,
                        volume: *volume,
                        sound_kind: *sound_kind,
                    });
                }
            }
            SceneNodeKind::Trigger { .. } | SceneNodeKind::Callback { .. } => {}
        }
    }

    fn visit_slot(
        &mut self,
        node_id: NodeId,
        slot_idx: usize,
        state: &PortalViewState,
        scope: LexicalDrawScope,
        depth: usize,
    ) {
        let Some(children) = self.graph.node(node_id).and_then(|n| n.slots.get(slot_idx)) else {
            return;
        };
        for &child in children {
            self.visit_node(child, state, scope, depth);
        }
    }
}

fn has_transformed_instance_child(graph: &SceneGraph, node_id: NodeId) -> bool {
    let mut stack: Vec<(NodeId, u8)> = vec![(node_id, 0)];
    let mut visited = 0usize;
    while let Some((cur, depth)) = stack.pop() {
        if depth >= 8 || visited >= 256 {
            continue;
        }
        let Some(node) = graph.node(cur) else {
            continue;
        };
        for slot in &node.slots {
            for &cid in slot {
                visited += 1;
                if visited > 256 {
                    return false;
                }
                let Some(child) = graph.node(cid) else {
                    continue;
                };
                if matches!(
                    child.kind,
                    SceneNodeKind::Instance {
                        transform_node: Some(_),
                        ..
                    } | SceneNodeKind::TransformGroup {
                        world_node: Some(_),
                        ..
                    }
                ) {
                    return true;
                }
                if matches!(
                    child.kind,
                    SceneNodeKind::SortedGroup
                        | SceneNodeKind::NamedGroup { .. }
                        | SceneNodeKind::MidGroup { .. }
                        | SceneNodeKind::TransformGroup { .. }
                        | SceneNodeKind::EnvFog { .. }
                        | SceneNodeKind::Switch { .. }
                        | SceneNodeKind::Lod { .. }
                        | SceneNodeKind::VolumeSplit { .. }
                        | SceneNodeKind::PlaneOrder { .. }
                        | SceneNodeKind::Matrix { .. }
                ) {
                    stack.push((cid, depth + 1));
                }
            }
        }
    }
    false
}

/// Maximum effective culling range for local cluster lamps collected by
/// [`collect_cluster_lights_in_frustum`] (prevents unattenuated lamps from flooding all clusters).
const MAX_CLUSTER_LAMP_RANGE: f32 = 250.0;

/// Read-only `OffscreenLamps` + local-subtree lamp discovery across mounted map clusters.
///
/// Walks every alive cluster not listed in `exclude_clusters` (descending exclusively into
/// `has_light_in_subtree` branches while following `Instance -> target_node` even into excluded
/// prototype clusters such as `COMMON`), honoring [`LayeredOverrides`] (`hidden`, `Switch`,
/// `Matrix`, `Light`), lifting `global_pass == false` retail lamps, deriving finite ranges for
/// linear-only (`att2 == 0`) lamps, descending highest-detail `Lod` slots without behind-camera
/// rejection, and collecting every enabled `Point`/`Spot` light whose world sphere intersects
/// `camera`'s frustum within `max_dist`. Results are deduplicated deterministically without
/// mutating [`SceneGraph`].
#[must_use]
pub fn collect_cluster_lights_in_frustum(
    graph: &SceneGraph,
    overrides: LayeredOverrides<'_>,
    exclude_clusters: &[ClusterId],
    camera: &VisibilityCamera,
    max_dist: f32,
    pose_alpha: f32,
) -> Vec<SceneLightDesc> {
    let root_view = PortalViewState::from_camera(camera);
    let cam_mvp = camera.view_mat.mul_mat(&camera.proj_mat);
    let cam_pos = root_view.eye_local();
    let max_dist = if max_dist.is_finite() && max_dist > 0.0 {
        max_dist
    } else {
        camera.far_z as f32
    };

    let mut out = Vec::new();
    let mut seen: BTreeSet<(NodeId, [i32; 3])> = BTreeSet::new();
    let mut walker = ClusterLightWalk {
        graph,
        overrides,
        pose_alpha,
        camera,
        cam_mvp,
        cam_pos,
        max_dist,
        seen: &mut seen,
        out: &mut out,
    };

    for cl in graph.clusters_iter() {
        if exclude_clusters.contains(&cl.id) {
            continue;
        }
        if !cl.root_nodes.is_empty() {
            for &root in &cl.root_nodes {
                walker.walk(root, &root_view, None, 0);
            }
        } else {
            for &nid in &cl.node_ids {
                if graph.node(nid).is_some_and(|n| n.parent.is_none()) {
                    walker.walk(nid, &root_view, None, 0);
                }
            }
        }
    }

    out
}

struct ClusterLightWalk<'a> {
    graph: &'a SceneGraph,
    overrides: LayeredOverrides<'a>,
    pose_alpha: f32,
    camera: &'a VisibilityCamera,
    cam_mvp: Mat3x4,
    cam_pos: Vec3,
    max_dist: f32,
    seen: &'a mut BTreeSet<(NodeId, [i32; 3])>,
    out: &'a mut Vec<SceneLightDesc>,
}

impl ClusterLightWalk<'_> {
    fn descend_slot(
        &mut self,
        node_id: NodeId,
        slot_idx: usize,
        state: &PortalViewState,
        switch_inst: Option<NodeId>,
        depth: usize,
    ) {
        let Some(children) = self.graph.node(node_id).and_then(|n| n.slots.get(slot_idx)) else {
            return;
        };
        for &ch in children {
            self.walk(ch, state, switch_inst, depth + 1);
        }
    }

    fn walk(
        &mut self,
        node_id: NodeId,
        state: &PortalViewState,
        switch_inst: Option<NodeId>,
        depth: usize,
    ) {
        if depth >= 64 || !self.graph.node_has_light_in_subtree(node_id) {
            return;
        }
        let graph = self.graph;
        let overrides = self.overrides;
        let pose_alpha = self.pose_alpha;
        let Some(node) = graph.node(node_id) else {
            return;
        };
        if overrides
            .hidden(node_id)
            .unwrap_or_else(|| node.is_hidden())
        {
            return;
        }

        match &node.kind {
            SceneNodeKind::PlaneOrder { .. } => {
                for slot in 0..3 {
                    self.descend_slot(node_id, slot, state, switch_inst, depth);
                }
            }
            SceneNodeKind::Matrix { .. } => {
                let (w, mode) =
                    node_world_matrix_with_overrides(graph, overrides, node_id, pose_alpha);
                let next = state.push_model(&w, mode);
                self.descend_slot(node_id, 0, &next, switch_inst, depth);
            }
            SceneNodeKind::TransformGroup { world_node, .. }
            | SceneNodeKind::VertexGroup2 { world_node, .. } => {
                let next = match *world_node {
                    Some(xid) => {
                        let (w, mode) =
                            node_world_matrix_with_overrides(graph, overrides, xid, pose_alpha);
                        state.push_model(&w, mode)
                    }
                    None => *state,
                };
                self.descend_slot(node_id, 0, &next, switch_inst, depth);
            }
            SceneNodeKind::Instance {
                transform_node,
                target_node,
                switch_overrides,
                split_piece,
                ..
            } => {
                if *split_piece {
                    return;
                }
                let Some(target) = *target_node else {
                    return;
                };
                let next = match *transform_node {
                    Some(xid) => {
                        let (w, mode) =
                            node_world_matrix_with_overrides(graph, overrides, xid, pose_alpha);
                        state.push_model(&w, mode)
                    }
                    None => *state,
                };
                let next_inst = if switch_overrides.is_empty() {
                    switch_inst
                } else {
                    Some(node_id)
                };
                self.walk(target, &next, next_inst, depth + 1);
            }
            SceneNodeKind::Switch {
                active_slot,
                refer_node,
                ..
            } => {
                let idx = overrides.resolve_switch_slot(
                    graph,
                    switch_inst,
                    node_id,
                    *active_slot,
                    *refer_node,
                );
                if idx >= 0 {
                    self.descend_slot(node_id, idx as usize, state, switch_inst, depth);
                }
            }
            SceneNodeKind::VolumeSplit { shape } => {
                let slot = usize::from(!volume_contains(shape, state.eye_local()));
                self.descend_slot(node_id, slot, state, switch_inst, depth);
            }
            SceneNodeKind::Lod { mode, .. } => {
                // Never call screen-projected `select_lod_slot` (which rejects behind-camera
                // `mode == 1` nodes): descend directly into the highest-detail slot.
                if !node.slots.is_empty() {
                    let hi = if *mode == 1 { node.slots.len() - 1 } else { 0 };
                    self.descend_slot(node_id, hi, state, switch_inst, depth);
                }
            }
            SceneNodeKind::Light { .. } => {
                self.descend_slot(node_id, 0, state, switch_inst, depth);
                let inst = ScopedLightInstance {
                    node: node_id,
                    cluster: node.cluster,
                    world_mat: state.model_mat,
                };
                let Some(mut desc) = compile_scene_light_with_overrides(graph, overrides, &inst)
                else {
                    return;
                };
                if !matches!(
                    desc.light_type,
                    SceneLightType::Point | SceneLightType::Spot
                ) {
                    return;
                }
                let [r, g, b, _] = desc.diffuse;
                if !r.is_finite() || !g.is_finite() || !b.is_finite() || r.max(g).max(b) <= 1e-4 {
                    return;
                }
                if desc.attenuation[2] <= 1e-9 && desc.attenuation[1] > 1e-6 {
                    desc.range = ((16.0 - desc.attenuation[0]).max(1.0) / desc.attenuation[1])
                        .clamp(4.0, 200.0);
                }
                desc.range = desc.range.clamp(0.5, MAX_CLUSTER_LAMP_RANGE);
                let dist = (desc.position - self.cam_pos).length() as f32;
                if !dist.is_finite() || dist > self.max_dist + desc.range {
                    return;
                }
                let sphere = BoundingSphere::new(desc.position, desc.range);
                if view_sphere_clip(
                    &self.cam_mvp,
                    self.camera.near_z,
                    self.camera.far_z,
                    self.camera.has_d3d_device,
                    sphere,
                ) == FrustumClipFlags::OUTSIDE
                {
                    return;
                }
                let qpos = [
                    (f64::from(desc.position.x) * 100.0).round() as i32,
                    (f64::from(desc.position.y) * 100.0).round() as i32,
                    (f64::from(desc.position.z) * 100.0).round() as i32,
                ];
                if self.seen.insert((node_id, qpos)) {
                    self.out.push(desc);
                }
            }
            SceneNodeKind::Room { .. }
            | SceneNodeKind::SortedGroup
            | SceneNodeKind::NamedGroup { .. }
            | SceneNodeKind::MidGroup { .. }
            | SceneNodeKind::EnvFog { .. }
            | SceneNodeKind::VertexGroup1 { .. } => {
                self.descend_slot(node_id, 0, state, switch_inst, depth);
            }
            SceneNodeKind::Portal(_)
            | SceneNodeKind::Mesh { .. }
            | SceneNodeKind::FlatFaceChain { .. }
            | SceneNodeKind::Billboard { .. }
            | SceneNodeKind::SpriteLod { .. }
            | SceneNodeKind::PointCloud { .. }
            | SceneNodeKind::Trigger { .. }
            | SceneNodeKind::SoundSource { .. }
            | SceneNodeKind::Callback { .. } => {}
        }
    }
}

/// Shadow-safe distance-LOD slot selection (`mode == 0` and `mode == 1`).
///
/// Uses unsigned Euclidean world distance `(world_center - lod_cam_world_pos).length()` for both
/// `mode == 0` and `mode == 1` so casters behind the main camera are never culled by `mode == 1`'s
/// `dist + q <= 1.0` guard or forced to slot `0` by negative camera-forward depth. Always selects
/// a single `primary_slot` (never a cross-fade `fade_neighbor`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn select_lod_slot_for_shadow(
    mode: u8,
    center: Vec3,
    radius: f32,
    dists: &[f32],
    model_mat: &Mat3x4,
    lod_cam_world_pos: Vec3,
    proj_mat: &Mat3x4,
    cfg: LodConfig,
) -> Option<usize> {
    let n = dists.len();
    if n == 0 {
        return None;
    }
    let world_center = center.transform_point(model_mat);
    let dist_f64 = (world_center - lod_cam_world_pos).length();
    if !dist_f64.is_finite() {
        return None;
    }
    if mode == 1 {
        if cfg.no_lod {
            return Some(n - 1);
        }
        let pm = &proj_mat.m;
        let m = f64::from(pm[0]).max(f64::from(pm[4]));
        let q = f64::from(100 - cfg.detail_setting) * f64::from(radius) * m * 0.01;
        if dist_f64 < 0.01 {
            return Some(n - 1);
        }
        let mut half = cfg.render_level / 2;
        if let Some(draw_h) = cfg.hidpi_drawable_height {
            let native_half = ((draw_h as i32) * 2) / 3;
            if native_half > half {
                half = native_half;
            }
        }
        let r = (f64::from(half) * ((q + q) / dist_f64)) as f32;
        for i in (0..n).rev() {
            if dists[i] < r {
                return Some(i);
            }
        }
        None
    } else {
        if cfg.no_lod {
            return Some(0);
        }
        let lod_scale = match cfg.hidpi_drawable_height {
            Some(draw_h) if draw_h > 480 => 480.0 / f64::from(draw_h),
            _ => 1.0,
        };
        let r = (f64::from(100 - cfg.detail_setting) * dist_f64 * 0.01 * lod_scale) as f32;
        for (i, &d_i) in dists.iter().enumerate() {
            if d_i > r {
                return Some(i);
            }
        }
        None
    }
}

/// Tests whether `sphere` intersects a 6-plane orthographic frustum using inward-facing normals
/// (`plane.normal.dot(sphere.center) + plane.d >= -sphere.radius` for all 6 planes).
///
/// Zero-radius spheres pass conservatively (matching `FrustumClipFlags::ZERO_RADIUS`).
#[must_use]
pub fn sphere_intersects_ortho_planes(ortho_planes: &[Plane; 6], sphere: BoundingSphere) -> bool {
    if sphere.radius <= 0.0 {
        return true;
    }
    let neg_r = -f64::from(sphere.radius);
    for p in ortho_planes {
        if plane_dist(*p, sphere.center) < neg_r {
            return false;
        }
    }
    true
}

/// Conservatively transforms a local [`BoundingSphere`] by `mat` (scaling radius by max basis norm).
#[must_use]
pub fn transform_bounding_sphere(sphere: BoundingSphere, mat: &Mat3x4) -> BoundingSphere {
    let center = sphere.center.transform_point(mat);
    if sphere.radius <= 0.0 {
        return BoundingSphere::new(center, 0.0);
    }
    let a = &mat.m;
    let sx = f64::from(a[0]) * f64::from(a[0])
        + f64::from(a[1]) * f64::from(a[1])
        + f64::from(a[2]) * f64::from(a[2]);
    let sy = f64::from(a[3]) * f64::from(a[3])
        + f64::from(a[4]) * f64::from(a[4])
        + f64::from(a[5]) * f64::from(a[5]);
    let sz = f64::from(a[6]) * f64::from(a[6])
        + f64::from(a[7]) * f64::from(a[7])
        + f64::from(a[8]) * f64::from(a[8]);
    let max_scale = openkor_math::safe_sqrt(sx.max(sy).max(sz)) as f32;
    BoundingSphere::new(center, sphere.radius * max_scale)
}

/// Computes a conservative world-space shadow caster bounding sphere for `room_id`, unioning
/// static geometry bounds with transformed `Instance` target spheres, `TransformGroup`/`Matrix`
/// subtrees, `ProceduralTree` (`$$TreeGenerator1`), and `People` (`$$People`) callbacks.
#[must_use]
pub fn compute_room_caster_sphere(
    graph: &SceneGraph,
    overrides: LayeredOverrides<'_>,
    room_id: NodeId,
    pose_alpha: f32,
) -> BoundingSphere {
    let mut acc = graph.node_visual_sphere(room_id);
    accumulate_room_caster_sphere(
        graph,
        overrides,
        room_id,
        &Mat3x4::IDENTITY,
        None,
        pose_alpha,
        false,
        0,
        &mut acc,
    );
    acc
}

/// Computes an override-independent conservative world-space shadow caster bounding sphere for
/// `room_id`, unioning ALL `Switch` slots and ignoring child hidden flags so the result can be
/// cached per mounted cluster topology and reused in O(1) across every cascade and frame.
#[must_use]
pub fn compute_conservative_room_caster_sphere(
    graph: &SceneGraph,
    room_id: NodeId,
) -> BoundingSphere {
    let mut acc = graph.node_visual_sphere(room_id);
    accumulate_room_caster_sphere(
        graph,
        LayeredOverrides::empty(),
        room_id,
        &Mat3x4::IDENTITY,
        None,
        1.0,
        true,
        0,
        &mut acc,
    );
    acc
}

#[allow(clippy::too_many_arguments)]
fn accumulate_room_caster_sphere(
    graph: &SceneGraph,
    overrides: LayeredOverrides<'_>,
    node_id: NodeId,
    model_mat: &Mat3x4,
    switch_inst: Option<NodeId>,
    pose_alpha: f32,
    conservative_all_slots: bool,
    depth: usize,
    acc: &mut BoundingSphere,
) {
    if depth >= 64 {
        return;
    }
    let Some(node) = graph.node(node_id) else {
        return;
    };
    if !conservative_all_slots
        && overrides
            .hidden(node_id)
            .unwrap_or_else(|| node.is_hidden())
    {
        return;
    }
    match &node.kind {
        SceneNodeKind::Portal(_)
        | SceneNodeKind::Trigger { .. }
        | SceneNodeKind::SoundSource { .. } => {}
        SceneNodeKind::Light { global_pass, .. } => {
            if !*global_pass {
                for &cid in node.slots.first().into_iter().flatten() {
                    accumulate_room_caster_sphere(
                        graph,
                        overrides,
                        cid,
                        model_mat,
                        switch_inst,
                        pose_alpha,
                        conservative_all_slots,
                        depth + 1,
                        acc,
                    );
                }
            }
        }
        SceneNodeKind::Matrix { .. } => {
            let (w, mode) = node_world_matrix_with_overrides(graph, overrides, node_id, pose_alpha);
            let next_mat = push_model_mat(model_mat, &w, mode);
            for &cid in node.slots.first().into_iter().flatten() {
                accumulate_room_caster_sphere(
                    graph,
                    overrides,
                    cid,
                    &next_mat,
                    switch_inst,
                    pose_alpha,
                    conservative_all_slots,
                    depth + 1,
                    acc,
                );
            }
        }
        SceneNodeKind::TransformGroup { world_node, .. }
        | SceneNodeKind::VertexGroup2 { world_node, .. } => {
            let next_mat = match *world_node {
                Some(xid) => {
                    let (w, mode) =
                        node_world_matrix_with_overrides(graph, overrides, xid, pose_alpha);
                    push_model_mat(model_mat, &w, mode)
                }
                None => *model_mat,
            };
            let s = transform_bounding_sphere(graph.node_visual_sphere(node_id), &next_mat);
            if s.radius > 0.0 {
                *acc = exact_sphere_union(*acc, s);
            }
            for &cid in node.slots.first().into_iter().flatten() {
                accumulate_room_caster_sphere(
                    graph,
                    overrides,
                    cid,
                    &next_mat,
                    switch_inst,
                    pose_alpha,
                    conservative_all_slots,
                    depth + 1,
                    acc,
                );
            }
        }
        SceneNodeKind::Instance {
            transform_node,
            target_node,
            switch_overrides,
            ..
        } => {
            let Some(target) = *target_node else {
                return;
            };
            let next_mat = match *transform_node {
                Some(xid) => {
                    let (w, mode) =
                        node_world_matrix_with_overrides(graph, overrides, xid, pose_alpha);
                    push_model_mat(model_mat, &w, mode)
                }
                None => *model_mat,
            };
            let local_union = exact_sphere_union(
                graph.node_visual_sphere(node_id),
                graph.node_visual_sphere(target),
            );
            if local_union.radius > 0.0 {
                *acc = exact_sphere_union(*acc, transform_bounding_sphere(local_union, &next_mat));
            } else {
                let next_inst = if switch_overrides.is_empty() {
                    switch_inst
                } else {
                    Some(node_id)
                };
                accumulate_room_caster_sphere(
                    graph,
                    overrides,
                    target,
                    &next_mat,
                    next_inst,
                    pose_alpha,
                    conservative_all_slots,
                    depth + 1,
                    acc,
                );
            }
        }
        SceneNodeKind::Switch {
            active_slot,
            refer_node,
            ..
        } => {
            if conservative_all_slots {
                for slot in &node.slots {
                    for &cid in slot {
                        accumulate_room_caster_sphere(
                            graph,
                            overrides,
                            cid,
                            model_mat,
                            switch_inst,
                            pose_alpha,
                            conservative_all_slots,
                            depth + 1,
                            acc,
                        );
                    }
                }
            } else {
                let idx = overrides.resolve_switch_slot(
                    graph,
                    switch_inst,
                    node_id,
                    *active_slot,
                    *refer_node,
                );
                if idx >= 0 {
                    for &cid in node.slots.get(idx as usize).into_iter().flatten() {
                        accumulate_room_caster_sphere(
                            graph,
                            overrides,
                            cid,
                            model_mat,
                            switch_inst,
                            pose_alpha,
                            conservative_all_slots,
                            depth + 1,
                            acc,
                        );
                    }
                }
            }
        }
        SceneNodeKind::Callback { test_fn, .. } if test_fn == "$$TreeGenerator1" => {
            let base = node.sphere.center;
            let height = node.sphere.radius;
            if height > 0.05 {
                let tree_sph = BoundingSphere::new(
                    Vec3::new(base.x, base.y, base.z + height * 0.5),
                    height * 0.75,
                );
                *acc = exact_sphere_union(*acc, transform_bounding_sphere(tree_sph, model_mat));
            }
        }
        SceneNodeKind::Callback { test_fn, info, .. } if test_fn == "$$People" => {
            if info.values.len() == 22 {
                let sph = if node.sphere.radius > 0.01 {
                    node.sphere
                } else {
                    BoundingSphere::new(node.sphere.center, 2.5)
                };
                *acc = exact_sphere_union(*acc, transform_bounding_sphere(sph, model_mat));
            }
        }
        SceneNodeKind::Mesh { .. } | SceneNodeKind::FlatFaceChain { .. } => {
            let s = transform_bounding_sphere(graph.node_visual_sphere(node_id), model_mat);
            if s.radius > 0.0 {
                *acc = exact_sphere_union(*acc, s);
            }
        }
        SceneNodeKind::Room { .. }
        | SceneNodeKind::SortedGroup
        | SceneNodeKind::NamedGroup { .. }
        | SceneNodeKind::MidGroup { .. }
        | SceneNodeKind::EnvFog { .. }
        | SceneNodeKind::VertexGroup1 { .. }
        | SceneNodeKind::PlaneOrder { .. }
        | SceneNodeKind::Lod { .. }
        | SceneNodeKind::VolumeSplit { .. } => {
            for slot in &node.slots {
                for &cid in slot {
                    accumulate_room_caster_sphere(
                        graph,
                        overrides,
                        cid,
                        model_mat,
                        switch_inst,
                        pose_alpha,
                        conservative_all_slots,
                        depth + 1,
                        acc,
                    );
                }
            }
        }
        SceneNodeKind::Billboard { .. }
        | SceneNodeKind::SpriteLod { .. }
        | SceneNodeKind::PointCloud { .. }
        | SceneNodeKind::Callback { .. } => {}
    }
}

fn push_model_mat(cur: &Mat3x4, world_mat: &Mat3x4, mode: MatrixMode) -> Mat3x4 {
    match mode {
        MatrixMode::Local => world_mat.mul_mat(cur),
        MatrixMode::WorldOnly | MatrixMode::ParentComposed => *world_mat,
    }
}

/// Pure, immutable shadow-caster packet produced by [`collect_shadow_casters_with_overrides`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowCasterPacket {
    pub node: NodeId,
    pub cluster: ClusterId,
    pub kind: DrawPacketKind,
    pub world_mat: Mat3x4,
    pub active_vertex_group: Option<NodeId>,
    /// World-space bounding sphere of this shadow caster.
    pub world_sphere: BoundingSphere,
}

/// Output of a read-only, portal-free shadow caster traversal.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ShadowCasterFrame {
    pub packets: Vec<ShadowCasterPacket>,
    pub visited_rooms: Vec<NodeId>,
}

/// Performs read-only, portal-free shadow caster traversal across all loaded rooms in `graph`
/// (excluding rooms in `exclude_clusters`) whose conservative world-space caster bounds intersect
/// `ortho_planes`, evaluating LODs against `lod_cam` via shadow-safe Euclidean distance
/// (`primary_slot` only, never culling behind-camera `mode == 1` casters), honoring
/// [`LayeredOverrides`] without mutating [`SceneGraph`].
#[must_use]
pub fn collect_shadow_casters_with_overrides(
    graph: &SceneGraph,
    overrides: LayeredOverrides<'_>,
    exclude_clusters: &[ClusterId],
    ortho_planes: &[Plane; 6],
    lod_cam: &VisibilityCamera,
    pose_alpha: f32,
) -> ShadowCasterFrame {
    collect_shadow_casters_with_room_bounds(
        graph,
        overrides,
        exclude_clusters,
        ortho_planes,
        lod_cam,
        pose_alpha,
        None,
    )
}

/// Like [`collect_shadow_casters_with_overrides`], optionally consulting precomputed conservative
/// room caster spheres (`cached_room_bounds`, from [`compute_conservative_room_caster_sphere`])
/// so distant rooms are rejected in O(1) without walking their subtrees on every cascade.
#[must_use]
pub fn collect_shadow_casters_with_room_bounds(
    graph: &SceneGraph,
    overrides: LayeredOverrides<'_>,
    exclude_clusters: &[ClusterId],
    ortho_planes: &[Plane; 6],
    lod_cam: &VisibilityCamera,
    pose_alpha: f32,
    cached_room_bounds: Option<&BTreeMap<NodeId, BoundingSphere>>,
) -> ShadowCasterFrame {
    let root_view = PortalViewState::from_camera(lod_cam);
    let lod_cam_world_pos = root_view.eye_local();
    let mut frame = ShadowCasterFrame::default();
    let mut visited_rooms: BTreeSet<NodeId> = BTreeSet::new();

    let mut walker = ShadowCasterWalk {
        graph,
        overrides,
        ortho_planes,
        lod_cam_world_pos,
        lod_proj_mat: lod_cam.proj_mat,
        lod_cfg: lod_cam.lod_config,
        pose_alpha,
        frame: &mut frame,
    };

    for &room_id in graph.rooms() {
        let Some(room_node) = graph.node(room_id) else {
            continue;
        };
        if exclude_clusters.contains(&room_node.cluster) {
            continue;
        }
        if overrides
            .hidden(room_id)
            .unwrap_or_else(|| room_node.is_hidden())
        {
            continue;
        }
        if !visited_rooms.insert(room_id) {
            continue;
        }

        // Fast path: O(1) cached conservative room caster sphere (or static visual sphere).
        let intersects = if let Some(&cached) = cached_room_bounds.and_then(|m| m.get(&room_id)) {
            cached.radius > 0.0 && sphere_intersects_ortho_planes(ortho_planes, cached)
        } else {
            let base_sphere = graph.node_visual_sphere(room_id);
            if base_sphere.radius > 0.0 && sphere_intersects_ortho_planes(ortho_planes, base_sphere)
            {
                true
            } else {
                let full_sphere = compute_room_caster_sphere(graph, overrides, room_id, pose_alpha);
                full_sphere.radius > 0.0
                    && sphere_intersects_ortho_planes(ortho_planes, full_sphere)
            }
        };
        if !intersects {
            continue;
        }

        walker.frame.visited_rooms.push(room_id);
        walker.visit_slot(room_id, 0, &root_view, None, None, 1);
    }

    frame
}

/// Transforms a world-space inward-normal plane into the local space of a rigid `instance_world`
/// transform (`p_world = p_local * instance_world`).
#[inline]
fn world_plane_to_local(p: Plane, m: &Mat3x4) -> Plane {
    let a = &m.m;
    let nx = f64::from(p.normal.x) * f64::from(a[0])
        + f64::from(p.normal.y) * f64::from(a[1])
        + f64::from(p.normal.z) * f64::from(a[2]);
    let ny = f64::from(p.normal.x) * f64::from(a[3])
        + f64::from(p.normal.y) * f64::from(a[4])
        + f64::from(p.normal.z) * f64::from(a[5]);
    let nz = f64::from(p.normal.x) * f64::from(a[6])
        + f64::from(p.normal.y) * f64::from(a[7])
        + f64::from(p.normal.z) * f64::from(a[8]);
    let d = f64::from(p.normal.x) * f64::from(a[9])
        + f64::from(p.normal.y) * f64::from(a[10])
        + f64::from(p.normal.z) * f64::from(a[11])
        + f64::from(p.d);
    let len = openkor_math::safe_sqrt(nx * nx + ny * ny + nz * nz);
    if len > 1e-6 {
        let inv = 1.0 / len;
        Plane {
            normal: Vec3::new((nx * inv) as f32, (ny * inv) as f32, (nz * inv) as f32),
            d: (d * inv) as f32,
        }
    } else {
        Plane {
            normal: Vec3::ZERO,
            d: 1.0e9,
        }
    }
}

/// Performs read-only shadow caster traversal starting from an arbitrary subtree root (e.g. a
/// `COMMON/TRUCKS.B3D` vehicle/trailer template instantiated at `instance_world`), culling against
/// `ortho_planes` and evaluating LODs against `lod_cam` via shadow-safe Euclidean distance without
/// mutating [`SceneGraph`].
#[must_use]
pub fn collect_subtree_shadow_casters_with_overrides(
    graph: &SceneGraph,
    overrides: LayeredOverrides<'_>,
    root: NodeId,
    instance_world: &Mat3x4,
    ortho_planes: &[Plane; 6],
    lod_cam: &VisibilityCamera,
    pose_alpha: f32,
) -> ShadowCasterFrame {
    let mut local_cam = *lod_cam;
    local_cam.view_mat = instance_world.mul_mat(&lod_cam.view_mat);
    let root_view = PortalViewState::from_camera(&local_cam);
    let lod_cam_world_pos = root_view.eye_local();
    let local_planes =
        core::array::from_fn(|i| world_plane_to_local(ortho_planes[i], instance_world));
    let mut frame = ShadowCasterFrame::default();
    let mut walker = ShadowCasterWalk {
        graph,
        overrides,
        ortho_planes: &local_planes,
        lod_cam_world_pos,
        lod_proj_mat: local_cam.proj_mat,
        lod_cfg: local_cam.lod_config,
        pose_alpha,
        frame: &mut frame,
    };
    walker.visit_node(root, &root_view, None, None, 0);
    for pkt in &mut frame.packets {
        pkt.world_mat = pkt.world_mat.mul_mat(instance_world);
        pkt.world_sphere = transform_bounding_sphere(pkt.world_sphere, instance_world);
    }
    frame
}

struct ShadowCasterWalk<'a> {
    graph: &'a SceneGraph,
    overrides: LayeredOverrides<'a>,
    ortho_planes: &'a [Plane; 6],
    lod_cam_world_pos: Vec3,
    lod_proj_mat: Mat3x4,
    lod_cfg: LodConfig,
    pose_alpha: f32,
    frame: &'a mut ShadowCasterFrame,
}

impl ShadowCasterWalk<'_> {
    fn visit_slot(
        &mut self,
        node_id: NodeId,
        slot_idx: usize,
        state: &PortalViewState,
        vertex_group: Option<NodeId>,
        switch_inst: Option<NodeId>,
        depth: usize,
    ) {
        let Some(children) = self.graph.node(node_id).and_then(|n| n.slots.get(slot_idx)) else {
            return;
        };
        for &child in children {
            self.visit_node(child, state, vertex_group, switch_inst, depth);
        }
    }

    fn visit_node(
        &mut self,
        node_id: NodeId,
        state: &PortalViewState,
        vertex_group: Option<NodeId>,
        switch_inst: Option<NodeId>,
        depth: usize,
    ) {
        if depth >= 64 {
            return;
        }
        let graph = self.graph;
        let overrides = self.overrides;
        let Some(node) = graph.node(node_id) else {
            return;
        };
        if overrides
            .hidden(node_id)
            .unwrap_or_else(|| node.is_hidden())
        {
            return;
        }

        match &node.kind {
            // Portal-free traversal: every intersecting room is entered directly at top level.
            SceneNodeKind::Portal(_)
            | SceneNodeKind::Trigger { .. }
            | SceneNodeKind::SoundSource { .. }
            | SceneNodeKind::Billboard { .. }
            | SceneNodeKind::SpriteLod { .. }
            | SceneNodeKind::PointCloud { .. } => {}
            SceneNodeKind::Room { .. } => {
                self.visit_slot(node_id, 0, state, vertex_group, switch_inst, depth + 1);
            }
            SceneNodeKind::Light { global_pass, .. } => {
                if !*global_pass {
                    self.visit_slot(node_id, 0, state, vertex_group, switch_inst, depth + 1);
                }
            }
            SceneNodeKind::EnvFog { .. }
            | SceneNodeKind::SortedGroup
            | SceneNodeKind::NamedGroup { .. }
            | SceneNodeKind::MidGroup { .. } => {
                let ws =
                    transform_bounding_sphere(graph.node_visual_sphere(node_id), &state.model_mat);
                if !sphere_intersects_ortho_planes(self.ortho_planes, ws)
                    && !has_transformed_instance_child(graph, node_id)
                {
                    return;
                }
                self.visit_slot(node_id, 0, state, vertex_group, switch_inst, depth + 1);
            }
            SceneNodeKind::PlaneOrder { .. } => {
                for slot in [0usize, 2, 1] {
                    self.visit_slot(node_id, slot, state, vertex_group, switch_inst, depth + 1);
                }
            }
            SceneNodeKind::Matrix { .. } => {
                let (w, mode) =
                    node_world_matrix_with_overrides(graph, overrides, node_id, self.pose_alpha);
                let next_state = state.push_model(&w, mode);
                self.visit_slot(
                    node_id,
                    0,
                    &next_state,
                    vertex_group,
                    switch_inst,
                    depth + 1,
                );
            }
            SceneNodeKind::TransformGroup { world_node, .. } => {
                let next_state = match *world_node {
                    Some(xid) => {
                        let (w, mode) = node_world_matrix_with_overrides(
                            graph,
                            overrides,
                            xid,
                            self.pose_alpha,
                        );
                        state.push_model(&w, mode)
                    }
                    None => *state,
                };
                let ws = transform_bounding_sphere(
                    graph.node_visual_sphere(node_id),
                    &next_state.model_mat,
                );
                if !sphere_intersects_ortho_planes(self.ortho_planes, ws)
                    && !has_transformed_instance_child(graph, node_id)
                {
                    return;
                }
                self.visit_slot(
                    node_id,
                    0,
                    &next_state,
                    vertex_group,
                    switch_inst,
                    depth + 1,
                );
            }
            SceneNodeKind::VertexGroup2 { world_node, .. } => {
                let next_state = match *world_node {
                    Some(xid) => {
                        let (w, mode) = node_world_matrix_with_overrides(
                            graph,
                            overrides,
                            xid,
                            self.pose_alpha,
                        );
                        state.push_model(&w, mode)
                    }
                    None => *state,
                };
                let ws = transform_bounding_sphere(
                    graph.node_visual_sphere(node_id),
                    &next_state.model_mat,
                );
                if !sphere_intersects_ortho_planes(self.ortho_planes, ws)
                    && !has_transformed_instance_child(graph, node_id)
                {
                    return;
                }
                self.visit_slot(
                    node_id,
                    0,
                    &next_state,
                    Some(node_id),
                    switch_inst,
                    depth + 1,
                );
            }
            SceneNodeKind::VertexGroup1 { .. } => {
                let ws =
                    transform_bounding_sphere(graph.node_visual_sphere(node_id), &state.model_mat);
                if !sphere_intersects_ortho_planes(self.ortho_planes, ws) {
                    return;
                }
                self.visit_slot(node_id, 0, state, Some(node_id), switch_inst, depth + 1);
            }
            SceneNodeKind::Instance {
                transform_node,
                target_node,
                switch_overrides,
                ..
            } => {
                let Some(target) = *target_node else {
                    return;
                };
                let next_state = match *transform_node {
                    Some(xid) => {
                        let (w, mode) = node_world_matrix_with_overrides(
                            graph,
                            overrides,
                            xid,
                            self.pose_alpha,
                        );
                        state.push_model(&w, mode)
                    }
                    None => *state,
                };
                let next_inst = if switch_overrides.is_empty() {
                    switch_inst
                } else {
                    Some(node_id)
                };
                self.visit_node(target, &next_state, vertex_group, next_inst, depth + 1);
            }
            SceneNodeKind::Switch {
                active_slot,
                refer_node,
                ..
            } => {
                let idx = overrides.resolve_switch_slot(
                    graph,
                    switch_inst,
                    node_id,
                    *active_slot,
                    *refer_node,
                );
                if idx >= 0 {
                    self.visit_slot(
                        node_id,
                        idx as usize,
                        state,
                        vertex_group,
                        switch_inst,
                        depth + 1,
                    );
                }
            }
            SceneNodeKind::VolumeSplit { shape } => {
                let eye = state.eye_local();
                let cluster_name = graph.cluster(node.cluster).map(|c| c.name.as_str());
                let has_slot0 = node.slots.first().is_some_and(|s| !s.is_empty());
                let slot = select_volume_lod(
                    shape,
                    eye,
                    node.name.is_empty(),
                    has_slot0,
                    cluster_name,
                    self.lod_cfg,
                );
                self.visit_slot(node_id, slot, state, vertex_group, switch_inst, depth + 1);
            }
            SceneNodeKind::Lod {
                mode,
                center,
                radius,
                dists,
                ..
            } => {
                let Some(primary_slot) = select_lod_slot_for_shadow(
                    *mode,
                    *center,
                    *radius,
                    dists,
                    &state.model_mat,
                    self.lod_cam_world_pos,
                    &self.lod_proj_mat,
                    self.lod_cfg,
                ) else {
                    return;
                };
                self.visit_slot(
                    node_id,
                    primary_slot,
                    state,
                    vertex_group,
                    switch_inst,
                    depth + 1,
                );
            }
            SceneNodeKind::Mesh { .. } | SceneNodeKind::FlatFaceChain { .. } => {
                let world_sphere =
                    transform_bounding_sphere(graph.node_visual_sphere(node_id), &state.model_mat);
                if !sphere_intersects_ortho_planes(self.ortho_planes, world_sphere) {
                    return;
                }
                let kind = match node.kind {
                    SceneNodeKind::Mesh { .. } => DrawPacketKind::Mesh,
                    SceneNodeKind::FlatFaceChain { .. } => DrawPacketKind::FlatFaceChain,
                    _ => unreachable!(),
                };
                self.frame.packets.push(ShadowCasterPacket {
                    node: node_id,
                    cluster: node.cluster,
                    kind,
                    world_mat: state.model_mat,
                    active_vertex_group: vertex_group,
                    world_sphere,
                });
            }
            SceneNodeKind::Callback { test_fn, .. } if test_fn == "$$TreeGenerator1" => {
                let base = node.sphere.center;
                let height = node.sphere.radius;
                if height <= 0.05 {
                    return;
                }
                let tree_sph = BoundingSphere::new(
                    Vec3::new(base.x, base.y, base.z + height * 0.5),
                    height * 0.75,
                );
                let world_sphere = transform_bounding_sphere(tree_sph, &state.model_mat);
                if !sphere_intersects_ortho_planes(self.ortho_planes, world_sphere) {
                    return;
                }
                self.frame.packets.push(ShadowCasterPacket {
                    node: node_id,
                    cluster: node.cluster,
                    kind: DrawPacketKind::ProceduralTree,
                    world_mat: state.model_mat,
                    active_vertex_group: None,
                    world_sphere,
                });
            }
            SceneNodeKind::Callback { test_fn, info, .. } if test_fn == "$$People" => {
                if info.values.len() != 22 {
                    return;
                }
                let sph = if node.sphere.radius > 0.01 {
                    node.sphere
                } else {
                    BoundingSphere::new(node.sphere.center, 2.5)
                };
                let world_sphere = transform_bounding_sphere(sph, &state.model_mat);
                if !sphere_intersects_ortho_planes(self.ortho_planes, world_sphere) {
                    return;
                }
                self.frame.packets.push(ShadowCasterPacket {
                    node: node_id,
                    cluster: node.cluster,
                    kind: DrawPacketKind::PeopleBillboard,
                    world_mat: state.model_mat,
                    active_vertex_group: None,
                    world_sphere,
                });
            }
            SceneNodeKind::Callback { .. } => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{PortalGeometry, SceneNode};
    use crate::transform::DynamicPoseSlot;
    use openkor_formats::b3d::{B3dLightKind, B3dMeshFaces};

    fn mk_node(
        cluster: ClusterId,
        name: &str,
        sphere: BoundingSphere,
        kind: SceneNodeKind,
    ) -> SceneNode {
        SceneNode {
            id: NodeId(0),
            cluster,
            alive: true,
            name: name.into(),
            raw_kind: 0,
            parent: None,
            flags: 0,
            sphere,
            slots: vec![Vec::new()],
            kind,
        }
    }

    #[test]
    fn portal_12_20_viewport_narrows_without_false_clamping_and_maps_device_rect() {
        let cam = VisibilityCamera::default(); // 640x480
        let root = PortalViewState::from_camera(&cam);
        assert_eq!(root.render_level_width(), 640);
        let root_dev = root.to_device_viewport(&root, [0, 0, 640, 480]);
        assert_eq!(root_dev.rect, [0, 0, 640, 480]);

        // Centered portal covering NDC `[-0.25, 0.25] x [-0.25, 0.25]` (`160x120` centered at `320, 240`).
        let quad = [
            Vec3::new(-5.0, 20.0, -5.0),
            Vec3::new(5.0, 20.0, -5.0),
            Vec3::new(5.0, 20.0, 5.0),
            Vec3::new(-5.0, 20.0, 5.0),
        ];
        let narrowed = render_portal_view(&root, &quad, false).expect("narrowed");
        assert!(narrowed.narrowed_portal);
        let dev = narrowed.to_device_viewport(&root, [0, 0, 640, 480]);
        assert!((dev.rect[0] - 240).abs() <= 1, "dev.rect={:?}", dev.rect);
        assert!((dev.rect[1] - 180).abs() <= 1, "dev.rect={:?}", dev.rect);
        assert!((dev.rect[2] - 160).abs() <= 2, "dev.rect={:?}", dev.rect);
        assert!((dev.rect[3] - 120).abs() <= 2, "dev.rect={:?}", dev.rect);
    }

    #[test]
    fn lexical_env_fog_noz_lights_room_env_and_pose_interpolation_scope_cleanly() {
        let mut g = SceneGraph::new();
        let clu = g.add_empty_cluster("test");
        let vis_sphere = BoundingSphere::new(Vec3::new(0.0, 10.0, 0.0), 5.0);
        let behind_sphere = BoundingSphere::new(Vec3::new(0.0, -50.0, 0.0), 1.0);

        let room_a = g.insert_node(mk_node(
            clu,
            "room_a",
            vis_sphere,
            SceneNodeKind::Room {
                ways: Vec::new(),
                env_params: Some([-10.0, 10.0, 10.0, -10.0]),
                env_mat_table: vec![3],
            },
        ));
        let room_b = g.insert_node(mk_node(
            clu,
            "room_b",
            vis_sphere,
            SceneNodeKind::Room {
                ways: Vec::new(),
                env_params: None,
                env_mat_table: Vec::new(),
            },
        ));

        // EnvFog + "noz_grp" + enabled local light (even with behind-camera sphere!) + disabled local light.
        let env_fog = g.insert_node(mk_node(
            clu,
            "fog1",
            vis_sphere,
            SceneNodeKind::EnvFog {
                d56: 25.0,
                d64: 90.0,
                d72: 0.2,
                d80: 0.2,
                d88: 0.2,
                i96: 4,
            },
        ));
        let noz_grp = g.insert_node(mk_node(
            clu,
            "noz_ decals",
            vis_sphere,
            SceneNodeKind::SortedGroup,
        ));
        let local_light_on = g.insert_node(mk_node(
            clu,
            "l_on",
            behind_sphere, // outside frustum, yet Sce_5f3920 MUST keep it!
            SceneNodeKind::Light {
                i136: 1,
                global_pass: false,
                light_kind: B3dLightKind::Point,
                pos: Vec3::new(0.0, 10.0, 2.0),
                dir: Vec3::ZERO,
                color: [1.0, 0.0, 0.01, 1.0],
                cone_inner: core::f32::consts::PI,
                cone_outer: 0.0,
                extra: [1.0, 1.0, 1.0],
                legacy_lamp: false,
            },
        ));
        let local_light_off = g.insert_node(mk_node(
            clu,
            "l_off",
            vis_sphere,
            SceneNodeKind::Light {
                i136: 0,
                global_pass: false,
                light_kind: B3dLightKind::Point,
                pos: Vec3::ZERO,
                dir: Vec3::ZERO,
                color: [1.0, 0.0, 0.01, 1.0],
                cone_inner: core::f32::consts::PI,
                cone_outer: 0.0,
                extra: [1.0, 1.0, 1.0],
                legacy_lamp: false,
            },
        ));

        let mut pose = DynamicPoseSlot::snapped(Mat3x4::translation(Vec3::new(0.0, 0.0, 0.0)));
        pose.advance(Mat3x4::translation(Vec3::new(10.0, 0.0, 0.0)));
        let mat_node = g.insert_node(mk_node(
            clu,
            "dyn_m",
            vis_sphere,
            SceneNodeKind::Matrix {
                pose,
                mode: MatrixMode::WorldOnly,
            },
        ));
        let mesh_scoped = g.insert_node(mk_node(
            clu,
            "m_scoped",
            vis_sphere,
            SceneNodeKind::Mesh {
                mesh_kind: 2,
                mat_idx: 0,
                faces: B3dMeshFaces::Polygons(Vec::new()),
            },
        ));
        let mesh_sibling = g.insert_node(mk_node(
            clu,
            "m_sibling",
            vis_sphere,
            SceneNodeKind::Mesh {
                mesh_kind: 2,
                mat_idx: 0,
                faces: B3dMeshFaces::Polygons(Vec::new()),
            },
        ));

        // Global light in room_b behind camera (`y = -20`), reached through portal!
        let global_fader = g.insert_node(mk_node(
            clu,
            "ThrowLamp",
            behind_sphere,
            SceneNodeKind::Light {
                i136: 1,
                global_pass: true,
                light_kind: B3dLightKind::Point,
                pos: Vec3::new(0.0, -20.0, 0.0),
                dir: Vec3::ZERO,
                color: [1.0, 0.0, 0.08, 0.7],
                cone_inner: core::f32::consts::PI,
                cone_outer: 0.0,
                extra: [1.0, 1.0, 1.0],
                legacy_lamp: false,
            },
        ));
        let mesh_room_b = g.insert_node(mk_node(
            clu,
            "m_b",
            vis_sphere,
            SceneNodeKind::Mesh {
                mesh_kind: 2,
                mat_idx: 0,
                faces: B3dMeshFaces::Polygons(Vec::new()),
            },
        ));
        let mut pgeom = PortalGeometry::from_corners(
            Vec3::new(-4.0, 15.0, -4.0),
            Vec3::new(4.0, 15.0, 4.0),
            false,
            Some("room_b".into()),
            "p_out".into(),
        );
        pgeom.normal = Vec3::new(0.0, 1.0, 0.0);
        pgeom.resolved_target = Some(room_b);
        let portal = g.insert_node(mk_node(
            clu,
            "p_ab",
            vis_sphere,
            SceneNodeKind::Portal(pgeom),
        ));

        // Build hierarchy:
        // room_a -> [env_fog -> [noz_grp -> [local_light_on -> [local_light_off -> [mat_node -> [mesh_scoped]]]]], mesh_sibling, portal -> room_b -> [global_fader, mesh_room_b]]
        g.attach_child(mat_node, 0, mesh_scoped);
        g.attach_child(local_light_off, 0, mat_node);
        g.attach_child(local_light_on, 0, local_light_off);
        g.attach_child(noz_grp, 0, local_light_on);
        g.attach_child(env_fog, 0, noz_grp);
        g.attach_child(room_a, 0, env_fog);
        g.attach_child(room_a, 0, mesh_sibling);
        g.attach_child(room_a, 0, portal);
        g.attach_child(room_b, 0, global_fader);
        g.attach_child(room_b, 0, mesh_room_b);

        let cam = VisibilityCamera {
            env_map_slot: 0,
            ..VisibilityCamera::default()
        };
        let vf = collect_visible_interpolated(&g, room_a, &cam, 0.5);
        assert_eq!(vf.global_lights.len(), 1);
        assert_eq!(vf.global_lights[0].node, global_fader);

        let p_scoped = vf
            .packets
            .iter()
            .find(|p| p.node == mesh_scoped)
            .expect("scoped");
        let p_sibling = vf
            .packets
            .iter()
            .find(|p| p.node == mesh_sibling)
            .expect("sibling");
        let p_b = vf
            .packets
            .iter()
            .find(|p| p.node == mesh_room_b)
            .expect("room_b");

        assert_eq!(vf.fog_scopes[p_scoped.fog_idx].fog_start, 25.0);
        assert_eq!(p_sibling.fog_idx, 0); // restored after EnvFog!
        assert!(p_scoped.noz_override);
        assert!(!p_sibling.noz_override); // restored after "noz*" group!
        assert_eq!(p_scoped.local_light_count, 1); // `l_on` kept, `l_off` ignored!
        assert_eq!(p_sibling.local_light_count, 0); // restored after `l_on`!
        assert!((p_scoped.world_mat.m[9] - 5.0).abs() < 1e-5); // interpolated at alpha = 0.5!
        assert!(p_scoped.room_env_idx.is_some());
        assert!(p_b.room_env_idx.is_none()); // cleared across portal into plain room_b!
        assert!(p_b.view_idx > 0);

        // Regression (`ponytail-review`): QHD/4K/5K `12.20` viewport narrowing does not overflow,
        // rear-view mirror camera (`proj_mat.m[0] < 0`) seeds `mirror_parity == true`, and `Lod`
        // global-light pass visits `slots.len() - 1`.
        let mut rear_proj = Mat3x4::IDENTITY;
        rear_proj.m[0] = -1.0;
        let cam_5k = VisibilityCamera {
            proj_mat: rear_proj,
            viewport_width: 5120,
            viewport_height: 2880,
            ..VisibilityCamera::default()
        };
        let root_5k = PortalViewState::from_camera(&cam_5k);
        assert!(root_5k.mirror_parity);
        assert_eq!(root_5k.render_level_width(), 5120);
        let narrowed_5k = render_portal_view(
            &root_5k,
            &[
                Vec3::new(-4.0, 20.0, -4.0),
                Vec3::new(4.0, 20.0, -4.0),
                Vec3::new(4.0, 20.0, 4.0),
                Vec3::new(-4.0, 20.0, 4.0),
            ],
            false,
        )
        .expect("5k portal narrow");
        let dev_5k = narrowed_5k.to_device_viewport(&root_5k, [0, 0, 5120, 2880]);
        assert!(dev_5k.rect[2] > 0 && dev_5k.rect[2] <= 5120);
        assert!(dev_5k.rect[3] > 0 && dev_5k.rect[3] <= 2880);

        let lod_node = g.insert_node(SceneNode {
            id: NodeId(0),
            cluster: clu,
            alive: true,
            name: "lod_gl".into(),
            raw_kind: 29,
            parent: None,
            flags: 0,
            sphere: vis_sphere,
            slots: vec![Vec::new(), Vec::new()],
            kind: SceneNodeKind::Lod {
                mode: 0,
                fade: false,
                center: Vec3::ZERO,
                radius: 10.0,
                dists: vec![50.0, 100.0],
            },
        });
        let lod_light = g.insert_node(SceneNode {
            id: NodeId(0),
            cluster: clu,
            alive: true,
            name: "lod_throw".into(),
            raw_kind: 31,
            parent: None,
            flags: 0,
            sphere: vis_sphere,
            slots: Vec::new(),
            kind: SceneNodeKind::Light {
                i136: 1,
                global_pass: true,
                light_kind: B3dLightKind::Point,
                pos: Vec3::ZERO,
                dir: Vec3::AXIS_Y,
                color: [1.0, 0.0, 0.01, 1.0],
                cone_inner: 0.0,
                cone_outer: 0.0,
                extra: [1.0, 1.0, 1.0],
                legacy_lamp: false,
            },
        });
        g.attach_child(lod_node, 1, lod_light); // highest-detail slot `slots.len() - 1`
        g.attach_child(room_a, 0, lod_node);
        let vf_lod = collect_visible(&g, room_a, &cam);
        assert!(vf_lod.global_lights.iter().any(|l| l.node == lod_light));
    }

    #[test]
    fn recompute_visual_bounds_prevents_false_culling_while_preserving_physics_sphere() {
        let mut g = SceneGraph::new();
        let clu = g.add_empty_cluster("bounds_test");
        let room = g.insert_node(SceneNode {
            id: NodeId(0),
            cluster: clu,
            alive: true,
            name: "room_0".into(),
            raw_kind: 19,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::ZERO, 200.0),
            slots: vec![Vec::new()],
            kind: SceneNodeKind::Room {
                ways: Vec::new(),
                env_params: None,
                env_mat_table: Vec::new(),
            },
        });
        // Parent group has a tight sphere behind the camera (`y = -30, r = 5`), while its child
        // mesh lies directly in front of the camera (`y = +20, r = 5`).
        let grp = g.insert_node(SceneNode {
            id: NodeId(0),
            cluster: clu,
            alive: true,
            name: "show_shrunk".into(),
            raw_kind: 5,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::new(0.0, -30.0, 0.0), 5.0),
            slots: vec![Vec::new()],
            kind: SceneNodeKind::NamedGroup {
                target_ref: String::new(),
                target_node: None,
            },
        });
        let leaf = g.insert_node(SceneNode {
            id: NodeId(0),
            cluster: clu,
            alive: true,
            name: "visible_road".into(),
            raw_kind: 8,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::new(0.0, 20.0, 0.0), 5.0),
            slots: Vec::new(),
            kind: SceneNodeKind::PointCloud {
                points: vec![(Vec3::new(0.0, 20.0, 0.0), 0x00FF_FFFF)],
            },
        });
        g.attach_child(grp, 0, leaf);
        g.attach_child(room, 0, grp);

        let cam = VisibilityCamera {
            view_mat: Mat3x4::IDENTITY,
            proj_mat: Mat3x4::IDENTITY,
            near_z: 1.0,
            far_z: 200.0,
            ..VisibilityCamera::default()
        };
        // Before `recompute_visual_bounds`, the undersized parent sphere culls `leaf`.
        assert!(collect_visible(&g, room, &cam).packets.is_empty());

        let orig_phys_sphere = g.node(grp).unwrap().sphere;
        g.recompute_visual_bounds(room);
        // Physics broadphase sphere is untouched, while visual traversal now keeps `leaf` visible.
        assert_eq!(g.node(grp).unwrap().sphere, orig_phys_sphere);
        assert!(
            collect_visible(&g, room, &cam)
                .packets
                .iter()
                .any(|p| p.node == leaf)
        );
    }

    #[test]
    fn boundary_straddling_dynamic_instance_keeps_protruding_parts_except_in_mirrors() {
        let mut g = SceneGraph::new();
        let clu = ClusterId(0);
        let room_a = g.insert_node(SceneNode {
            id: NodeId(0),
            cluster: clu,
            alive: true,
            name: "room_a".into(),
            raw_kind: 19,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::ZERO, 200.0),
            slots: vec![Vec::new()],
            kind: SceneNodeKind::Room {
                ways: Vec::new(),
                env_params: None,
                env_mat_table: Vec::new(),
            },
        });
        let room_b = g.insert_node(SceneNode {
            id: NodeId(0),
            cluster: clu,
            alive: true,
            name: "room_b".into(),
            raw_kind: 19,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::ZERO, 200.0),
            slots: vec![Vec::new()],
            kind: SceneNodeKind::Room {
                ways: Vec::new(),
                env_params: None,
                env_mat_table: Vec::new(),
            },
        });

        // Vehicle prototype: cabin near origin + rear bumper offset at local x = -6.0 m
        // (protruding outside a narrow portal window centered around x = 0).
        let veh_root = g.insert_node(SceneNode {
            id: NodeId(0),
            cluster: clu,
            alive: true,
            name: "veh_proto".into(),
            raw_kind: 5,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::ZERO, 8.0),
            slots: vec![Vec::new()],
            kind: SceneNodeKind::NamedGroup {
                target_ref: String::new(),
                target_node: None,
            },
        });
        let cab_mesh = g.insert_node(SceneNode {
            id: NodeId(0),
            cluster: clu,
            alive: true,
            name: "cab_mesh".into(),
            raw_kind: 8,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::ZERO, 1.5),
            slots: Vec::new(),
            kind: SceneNodeKind::PointCloud {
                points: vec![(Vec3::ZERO, 0x00FF_FFFF)],
            },
        });
        let bumper_mesh = g.insert_node(SceneNode {
            id: NodeId(0),
            cluster: clu,
            alive: true,
            name: "rear_bumper".into(),
            raw_kind: 8,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::new(-6.0, 0.0, 0.0), 1.0),
            slots: Vec::new(),
            kind: SceneNodeKind::PointCloud {
                points: vec![(Vec3::new(-6.0, 0.0, 0.0), 0x00FF_0000)],
            },
        });
        g.attach_child(veh_root, 0, cab_mesh);
        g.attach_child(veh_root, 0, bumper_mesh);

        // Straddling dynamic vehicle at (0, 20, 0): intersects narrow portal [-2..2] at y=10,
        // while its rear bumper at (-6, 20, 0) lies outside the portal window (NDC x = -0.3)
        // yet well inside the full camera view ([-1..1]).
        let (straddling_inst, _) = g.spawn_dynamic_instance(
            clu,
            "veh_straddling",
            Mat3x4::translation(Vec3::new(0.0, 20.0, 0.0)),
            Some(veh_root),
            BoundingSphere::new(Vec3::ZERO, 8.0),
            Some(1),
        );
        // Off-portal dynamic vehicle far to the right at (16, 20, 0): outside the narrow portal.
        let (hidden_inst, _) = g.spawn_dynamic_instance(
            clu,
            "veh_hidden",
            Mat3x4::translation(Vec3::new(16.0, 20.0, 0.0)),
            Some(veh_root),
            BoundingSphere::new(Vec3::ZERO, 2.0),
            Some(2),
        );
        g.attach_child(room_b, 0, straddling_inst);
        g.attach_child(room_b, 0, hidden_inst);

        // Narrow portal at y = 10 spanning x in [-2, 2], z in [-2, 2] -> NDC [-0.2, 0.2].
        let make_portal = |mirror: bool| {
            let mut pgeom = PortalGeometry::from_corners(
                Vec3::new(-2.0, 10.0, -2.0),
                Vec3::new(2.0, 10.0, 2.0),
                mirror,
                None,
                "room_b".into(),
            );
            pgeom.resolved_target = Some(room_b);
            SceneNode {
                id: NodeId(0),
                cluster: clu,
                alive: true,
                name: if mirror {
                    "mirror_portal".into()
                } else {
                    "door_portal".into()
                },
                raw_kind: 14,
                parent: None,
                flags: 0,
                sphere: BoundingSphere::new(Vec3::new(0.0, 10.0, 0.0), 4.0),
                slots: Vec::new(),
                kind: SceneNodeKind::Portal(pgeom),
            }
        };
        let door_portal = g.insert_node(make_portal(false));
        g.attach_child(room_a, 0, door_portal);

        let cam = VisibilityCamera {
            view_mat: Mat3x4::IDENTITY,
            proj_mat: Mat3x4::IDENTITY,
            near_z: 1.0,
            far_z: 200.0,
            ..VisibilityCamera::default()
        };

        let vf = collect_visible(&g, room_a, &cam);
        let cab_pkts: Vec<_> = vf.packets.iter().filter(|p| p.node == cab_mesh).collect();
        let bumper_pkts: Vec<_> = vf
            .packets
            .iter()
            .filter(|p| p.node == bumper_mesh)
            .collect();
        assert_eq!(
            cab_pkts.len(),
            1,
            "only the straddling vehicle cab should be visible (off-portal vehicle culled)"
        );
        assert_eq!(
            bumper_pkts.len(),
            1,
            "protruding rear bumper must stay visible through non-mirror room portal"
        );
        assert_eq!(bumper_pkts[0].view_idx, 0);

        // Switching to a planar mirror portal must keep the protruding bumper clipped.
        g.detach_node(door_portal);
        let mirror_portal = g.insert_node(make_portal(true));
        g.attach_child(room_a, 0, mirror_portal);
        let vf_mirror = collect_visible(&g, room_a, &cam);
        assert_eq!(
            vf_mirror
                .packets
                .iter()
                .filter(|p| p.node == cab_mesh)
                .count(),
            1
        );
        assert_eq!(
            vf_mirror
                .packets
                .iter()
                .filter(|p| p.node == bumper_mesh)
                .count(),
            0,
            "planar mirror portal must keep protruding parts clipped to the mirror quad"
        );
    }

    #[test]
    fn offscreen_cluster_lights_promote_local_lod_linear_and_instanced_lamps_and_isolate_sky() {
        use crate::overrides::SceneOverrides;

        let mut g = SceneGraph::new();
        let common_clu = g.add_empty_cluster("COMMON");
        let map_clu = g.add_empty_cluster("ap");

        // Excluded COMMON root sky light (`sky_lamp`) — must NEVER leak via COMMON root.
        let sky_root = g.insert_node(mk_node(
            common_clu,
            "gr_main",
            BoundingSphere::new(Vec3::ZERO, 100.0),
            SceneNodeKind::SortedGroup,
        ));
        let sky_lamp = g.insert_node(mk_node(
            common_clu,
            "sky_lamp",
            BoundingSphere::new(Vec3::new(0.0, 20.0, 5.0), 10.0),
            SceneNodeKind::Light {
                i136: 1,
                global_pass: true,
                light_kind: B3dLightKind::Point,
                pos: Vec3::new(0.0, 20.0, 5.0),
                dir: Vec3::new(0.0, 0.0, -1.0),
                color: [1.0, 0.0, 0.01, 1.0],
                cone_inner: 0.0,
                cone_outer: 0.0,
                extra: [1.0, 0.2, 0.2],
                legacy_lamp: false,
            },
        ));
        g.attach_child(sky_root, 0, sky_lamp);

        // Prototype streetlamp inside excluded COMMON, instantiated inside map cluster via Instance!
        let proto_lamp = g.insert_node(mk_node(
            common_clu,
            "proto_street_lamp",
            BoundingSphere::new(Vec3::ZERO, 20.0),
            SceneNodeKind::Light {
                i136: 1,
                global_pass: false,
                light_kind: B3dLightKind::Point,
                pos: Vec3::ZERO,
                dir: Vec3::new(0.0, 0.0, -1.0),
                color: [1.0, 0.0, 0.04, 1.0], // range = 4 / 0.2 = 20 m
                cone_inner: 0.0,
                cone_outer: 0.0,
                extra: [0.2, 0.9, 0.2],
                legacy_lamp: false,
            },
        ));

        let map_room = g.insert_node(mk_node(
            map_clu,
            "room_ap_00",
            BoundingSphere::new(Vec3::ZERO, 500.0),
            SceneNodeKind::Room {
                ways: Vec::new(),
                env_params: None,
                env_mat_table: Vec::new(),
            },
        ));

        // 1. Behind-camera `global_pass == false` streetlamp inside a `mode == 1` Lod node
        //    (at y = -10 m, range = 40 m -> reaches +30 m into camera frustum!).
        let lod = g.insert_node(mk_node(
            map_clu,
            "lamp_lod",
            BoundingSphere::new(Vec3::new(0.0, -10.0, 4.0), 5.0),
            SceneNodeKind::Lod {
                mode: 1,
                fade: false,
                center: Vec3::new(0.0, -10.0, 4.0),
                radius: 5.0,
                dists: vec![50.0],
            },
        ));
        let behind_lamp = g.insert_node(mk_node(
            map_clu,
            "behind_street_lamp",
            BoundingSphere::new(Vec3::new(0.0, -10.0, 4.0), 5.0),
            SceneNodeKind::Light {
                i136: 1,
                global_pass: false,
                light_kind: B3dLightKind::Point,
                pos: Vec3::new(0.0, -10.0, 4.0),
                dir: Vec3::new(0.0, 0.0, -1.0),
                color: [1.0, 0.0, 0.01, 1.0], // range = 4 / 0.1 = 40 m
                cone_inner: 0.0,
                cone_outer: 0.0,
                extra: [1.0, 0.8, 0.4],
                legacy_lamp: false,
            },
        ));
        g.attach_child(lod, 1, behind_lamp);
        g.attach_child(map_room, 0, lod);

        // 2. Linear-only (`att2 == 0, att1 > 0`) lamp — must get finite range <= 200 m (not 10_000 m).
        let linear_lamp = g.insert_node(mk_node(
            map_clu,
            "linear_only_lamp",
            BoundingSphere::new(Vec3::new(5.0, 30.0, 3.0), 5.0),
            SceneNodeKind::Light {
                i136: 1,
                global_pass: false,
                light_kind: B3dLightKind::Point,
                pos: Vec3::new(5.0, 30.0, 3.0),
                dir: Vec3::new(0.0, 0.0, -1.0),
                color: [1.0, 0.25, 0.0, 1.0], // linear-only -> (16 - 1) / 0.25 = 60 m
                cone_inner: 0.0,
                cone_outer: 0.0,
                extra: [0.4, 0.6, 1.0],
                legacy_lamp: false,
            },
        ));
        g.attach_child(map_room, 0, linear_lamp);

        // 3. `ILLUM_LEVEL_00` switch lamp (slot 0 = off, slot 1 = lamp) toggled on via SceneOverrides.
        let illum_sw = g.insert_node(mk_node(
            map_clu,
            "ILLUM_LEVEL_00",
            BoundingSphere::new(Vec3::new(-4.0, 25.0, 4.0), 5.0),
            SceneNodeKind::Switch {
                active_slot: 0,
                refer_target: None,
                refer_node: None,
            },
        ));
        let sw_lamp = g.insert_node(mk_node(
            map_clu,
            "night_lamp",
            BoundingSphere::new(Vec3::new(-4.0, 25.0, 4.0), 5.0),
            SceneNodeKind::Light {
                i136: 1,
                global_pass: false,
                light_kind: B3dLightKind::Point,
                pos: Vec3::new(-4.0, 25.0, 4.0),
                dir: Vec3::new(0.0, 0.0, -1.0),
                color: [1.0, 0.0, 0.04, 1.0],
                cone_inner: 0.0,
                cone_outer: 0.0,
                extra: [0.9, 0.5, 0.1],
                legacy_lamp: false,
            },
        ));
        g.attach_child(illum_sw, 1, sw_lamp);
        g.attach_child(map_room, 0, illum_sw);

        // 4. Instance placed in map cluster pointing into excluded `COMMON` prototype lamp.
        let xform = g.insert_node(mk_node(
            map_clu,
            "inst_lamp_pos",
            BoundingSphere::new(Vec3::new(2.0, 18.0, 6.0), 1.0),
            SceneNodeKind::Matrix {
                pose: DynamicPoseSlot::snapped(Mat3x4::translation(Vec3::new(2.0, 18.0, 6.0))),
                mode: MatrixMode::Local,
            },
        ));
        let inst = g.insert_node(mk_node(
            map_clu,
            "inst_lamp",
            BoundingSphere::new(Vec3::new(2.0, 18.0, 6.0), 5.0),
            SceneNodeKind::Instance {
                transform_ref: "inst_lamp_pos".into(),
                target_ref: "proto_street_lamp".into(),
                transform_node: None,
                target_node: None,
                owner_tag: None,
                hit_switch: None,
                switch_overrides: Vec::new(),
                split_piece: false,
                split_sibling: None,
                clip_plane: None,
            },
        ));
        g.attach_child(map_room, 0, inst);
        g.resolve_links();

        assert!(g.node_has_light_in_subtree(proto_lamp));
        assert!(g.node_has_light_in_subtree(inst));
        assert!(g.node_has_light_in_subtree(map_room));

        let cam = VisibilityCamera {
            view_mat: Mat3x4::IDENTITY,
            proj_mat: Mat3x4::IDENTITY,
            near_z: 1.0,
            far_z: 200.0,
            ..VisibilityCamera::default()
        };

        // Daytime (switch slot 0 -> sw_lamp off): behind_lamp, linear_lamp, inst_lamp (3 total);
        // sky_lamp excluded via `exclude_clusters = &[common_clu]`.
        let day_lights = collect_cluster_lights_in_frustum(
            &g,
            LayeredOverrides::empty(),
            &[common_clu],
            &cam,
            200.0,
            1.0,
        );
        assert_eq!(
            day_lights.len(),
            3,
            "expected behind + linear + instanced lamps"
        );
        assert!(
            day_lights
                .iter()
                .all(|l| (l.diffuse[0] - 1.0).abs() > 0.01 || (l.diffuse[1] - 0.2).abs() > 0.01),
            "COMMON sky_lamp must not leak"
        );
        let lin = day_lights
            .iter()
            .find(|l| (l.position.y - 30.0).abs() < 0.1)
            .expect("linear_only_lamp must be collected");
        assert!(
            (lin.range - 60.0).abs() < 0.5 && lin.range <= 250.0,
            "linear-only lamp must derive finite range ~60 m, got {}",
            lin.range
        );
        assert!(
            day_lights.iter().any(|l| (l.position.y + 10.0).abs() < 0.1),
            "behind-camera mode==1 Lod lamp whose radius enters frustum must be collected"
        );
        assert!(
            day_lights.iter().any(|l| (l.position.y - 18.0).abs() < 0.1),
            "Instance targeting prototype in excluded COMMON must still resolve"
        );

        // Nighttime override toggling ILLUM_LEVEL_00 -> slot 1 adds sw_lamp without mutating graph.
        let mut ov = SceneOverrides::default();
        ov.set_switch(&g, illum_sw, 1);
        let night_lights = collect_cluster_lights_in_frustum(
            &g,
            LayeredOverrides::single(&ov),
            &[common_clu],
            &cam,
            200.0,
            1.0,
        );
        assert_eq!(night_lights.len(), 4);
        assert_eq!(
            g.selected_switch(illum_sw),
            0,
            "SceneGraph switch must remain unmutated"
        );

        // Zero-intensity lamps must be skipped, and dynamically inserted Instance nodes pointing
        // to an already light-bearing prototype must propagate `has_light_in_subtree` into a fresh
        // room immediately without needing another `resolve_links()` pass.
        let black_lamp = g.insert_node(mk_node(
            map_clu,
            "black_lamp",
            BoundingSphere::new(Vec3::new(0.0, 12.0, 2.0), 5.0),
            SceneNodeKind::Light {
                i136: 1,
                global_pass: false,
                light_kind: B3dLightKind::Point,
                pos: Vec3::new(0.0, 12.0, 2.0),
                dir: Vec3::new(0.0, 0.0, -1.0),
                color: [1.0, 0.05, 0.01, 0.0],
                cone_inner: 0.0,
                cone_outer: 0.0,
                extra: [0.0, 0.0, 0.0],
                legacy_lamp: false,
            },
        ));
        g.attach_child(map_room, 0, black_lamp);

        let dyn_room = g.insert_node(mk_node(
            map_clu,
            "dyn_room",
            BoundingSphere::new(Vec3::new(4.0, 22.0, 6.0), 20.0),
            SceneNodeKind::Room {
                ways: Vec::new(),
                env_params: None,
                env_mat_table: Vec::new(),
            },
        ));
        assert!(!g.node_has_light_in_subtree(dyn_room));
        let dyn_xform = g.insert_node(mk_node(
            map_clu,
            "dyn_lamp_pos",
            BoundingSphere::new(Vec3::new(4.0, 22.0, 6.0), 1.0),
            SceneNodeKind::Matrix {
                pose: DynamicPoseSlot::snapped(Mat3x4::translation(Vec3::new(4.0, 22.0, 6.0))),
                mode: MatrixMode::Local,
            },
        ));
        let dyn_inst = g.insert_node(mk_node(
            map_clu,
            "dyn_inst_lamp",
            BoundingSphere::new(Vec3::new(4.0, 22.0, 6.0), 5.0),
            SceneNodeKind::Instance {
                transform_ref: "dyn_lamp_pos".into(),
                target_ref: "proto_street_lamp".into(),
                transform_node: Some(dyn_xform),
                target_node: Some(proto_lamp),
                owner_tag: None,
                hit_switch: None,
                switch_overrides: Vec::new(),
                split_piece: false,
                split_sibling: None,
                clip_plane: None,
            },
        ));
        g.attach_child(dyn_room, 0, dyn_inst);
        assert!(g.node_has_light_in_subtree(dyn_inst));
        assert!(g.node_has_light_in_subtree(dyn_room));

        let after_dyn = collect_cluster_lights_in_frustum(
            &g,
            LayeredOverrides::empty(),
            &[common_clu],
            &cam,
            200.0,
            1.0,
        );
        assert_eq!(
            after_dyn.len(),
            4,
            "black lamp must be skipped while dynamic Instance lamp must be discovered without resolve_links"
        );
        assert!(
            after_dyn
                .iter()
                .any(|l| (l.position.x - 4.0).abs() < 0.1 && (l.position.y - 22.0).abs() < 0.1),
            "dynamically inserted Instance targeting light prototype must be found immediately"
        );
        let _ = xform;
    }

    fn ortho_box_planes(min: Vec3, max: Vec3) -> [Plane; 6] {
        [
            Plane::new(Vec3::new(1.0, 0.0, 0.0), -min.x),
            Plane::new(Vec3::new(-1.0, 0.0, 0.0), max.x),
            Plane::new(Vec3::new(0.0, 1.0, 0.0), -min.y),
            Plane::new(Vec3::new(0.0, -1.0, 0.0), max.y),
            Plane::new(Vec3::new(0.0, 0.0, 1.0), -min.z),
            Plane::new(Vec3::new(0.0, 0.0, -1.0), max.z),
        ]
    }

    #[test]
    fn select_lod_slot_for_shadow_handles_behind_camera_mode0_and_mode1() {
        let cam = VisibilityCamera {
            view_mat: Mat3x4::IDENTITY, // eye at origin, looking +Y
            proj_mat: Mat3x4::IDENTITY,
            ..VisibilityCamera::default()
        };
        let state = PortalViewState::from_camera(&cam);
        let cfg = LodConfig {
            detail_setting: 0,
            render_level: 480,
            hidpi_drawable_height: None,
            no_lod: false,
        };

        // Mode 1 building strictly behind the main camera (y = -30, radius = 10).
        // Retail `select_lod_slot` culls it (`dist + q = -30 + 10 = -20 <= 1.0`).
        let dists_m1 = [5.0_f32, 30.0, 120.0];
        let retail_m1 = select_lod_slot(
            1,
            true,
            Vec3::new(0.0, -30.0, 0.0),
            10.0,
            &dists_m1,
            &state,
            cfg,
        );
        assert!(
            retail_m1.is_none(),
            "retail mode==1 must cull behind camera"
        );
        let shadow_m1 = select_lod_slot_for_shadow(
            1,
            Vec3::new(0.0, -30.0, 0.0),
            10.0,
            &dists_m1,
            &Mat3x4::IDENTITY,
            Vec3::ZERO,
            &cam.proj_mat,
            cfg,
        );
        assert_eq!(
            shadow_m1,
            Some(2),
            "shadow mode==1 must use unsigned Euclidean distance (r=160 > 120 -> slot 2)"
        );

        // Mode 0 building 80 m behind the camera: retail negative dist gives slot 0,
        // whereas shadow Euclidean distance 80 m picks slot 1 (`dists = [50, 150, 400]`).
        let dists_m0 = [50.0_f32, 150.0, 400.0];
        let shadow_m0 = select_lod_slot_for_shadow(
            0,
            Vec3::new(0.0, -80.0, 0.0),
            5.0,
            &dists_m0,
            &Mat3x4::IDENTITY,
            Vec3::ZERO,
            &cam.proj_mat,
            cfg,
        );
        assert_eq!(
            shadow_m0,
            Some(1),
            "shadow mode==0 must use unsigned Euclidean distance (80 m -> slot 1, not slot 0)"
        );
    }

    #[test]
    fn collect_shadow_casters_portal_free_lods_instances_trees_people_and_overrides() {
        use crate::overrides::SceneOverrides;
        use openkor_formats::b3d::B3dInts3;

        let mut g = SceneGraph::new();
        let common_clu = g.add_empty_cluster("COMMON");
        let map_clu = g.add_empty_cluster("MAP");

        // Excluded COMMON sky dome room (inside ortho frustum, must be skipped).
        let sky_room = g.insert_node(mk_node(
            common_clu,
            "sky_room",
            BoundingSphere::new(Vec3::new(0.0, 0.0, 0.0), 500.0),
            SceneNodeKind::Room {
                ways: Vec::new(),
                env_params: None,
                env_mat_table: Vec::new(),
            },
        ));
        let sky_mesh = g.insert_node(mk_node(
            common_clu,
            "sky_mesh",
            BoundingSphere::new(Vec3::new(0.0, 0.0, 0.0), 100.0),
            SceneNodeKind::Mesh {
                mesh_kind: 8,
                mat_idx: 0,
                faces: B3dMeshFaces::Triangles(Vec::new()),
            },
        ));
        g.attach_child(sky_room, 0, sky_mesh);

        // Prototype building inside COMMON (instanced from MAP room 2).
        let proto_bldg = g.insert_node(mk_node(
            common_clu,
            "proto_bldg",
            BoundingSphere::new(Vec3::ZERO, 8.0),
            SceneNodeKind::Mesh {
                mesh_kind: 8,
                mat_idx: 0,
                faces: B3dMeshFaces::Triangles(Vec::new()),
            },
        ));

        // MAP Room 1 (contains a back-facing one-way portal to Room 2, behind-camera mode==1 LOD,
        // and cross-fading mode==0 LOD).
        let room1 = g.insert_node(mk_node(
            map_clu,
            "room1",
            BoundingSphere::new(Vec3::new(0.0, 0.0, 0.0), 80.0),
            SceneNodeKind::Room {
                ways: Vec::new(),
                env_params: None,
                env_mat_table: Vec::new(),
            },
        ));
        let behind_lod_lo = g.insert_node(mk_node(
            map_clu,
            "behind_lod_lo",
            BoundingSphere::new(Vec3::new(0.0, -25.0, 0.0), 8.0),
            SceneNodeKind::Mesh {
                mesh_kind: 8,
                mat_idx: 0,
                faces: B3dMeshFaces::Triangles(Vec::new()),
            },
        ));
        let behind_lod_hi = g.insert_node(mk_node(
            map_clu,
            "behind_lod_hi",
            BoundingSphere::new(Vec3::new(0.0, -25.0, 0.0), 8.0),
            SceneNodeKind::Mesh {
                mesh_kind: 8,
                mat_idx: 0,
                faces: B3dMeshFaces::Triangles(Vec::new()),
            },
        ));
        let mut behind_lod_node = mk_node(
            map_clu,
            "behind_lod",
            BoundingSphere::new(Vec3::new(0.0, -25.0, 0.0), 10.0),
            SceneNodeKind::Lod {
                mode: 1,
                fade: true,
                center: Vec3::new(0.0, -25.0, 0.0),
                radius: 10.0,
                dists: vec![10.0, 80.0],
            },
        );
        behind_lod_node.slots = vec![Vec::new(), Vec::new()];
        let behind_lod = g.insert_node(behind_lod_node);
        g.attach_child(behind_lod, 0, behind_lod_lo);
        g.attach_child(behind_lod, 1, behind_lod_hi);
        g.attach_child(room1, 0, behind_lod);

        // Cross-fading mode == 0 LOD (must emit ONLY primary_slot, never fade_neighbor).
        let fade_slot0 = g.insert_node(mk_node(
            map_clu,
            "fade_slot0",
            BoundingSphere::new(Vec3::new(0.0, 45.0, 0.0), 4.0),
            SceneNodeKind::Mesh {
                mesh_kind: 8,
                mat_idx: 0,
                faces: B3dMeshFaces::Triangles(Vec::new()),
            },
        ));
        let fade_slot1 = g.insert_node(mk_node(
            map_clu,
            "fade_slot1",
            BoundingSphere::new(Vec3::new(0.0, 45.0, 0.0), 4.0),
            SceneNodeKind::Mesh {
                mesh_kind: 8,
                mat_idx: 0,
                faces: B3dMeshFaces::Triangles(Vec::new()),
            },
        ));
        let mut fade_lod_node = mk_node(
            map_clu,
            "fade_lod",
            BoundingSphere::new(Vec3::new(0.0, 45.0, 0.0), 4.0),
            SceneNodeKind::Lod {
                mode: 0,
                fade: true,
                center: Vec3::new(0.0, 45.0, 0.0),
                radius: 4.0,
                dists: vec![50.0, 150.0],
            },
        );
        fade_lod_node.slots = vec![Vec::new(), Vec::new()];
        let fade_lod = g.insert_node(fade_lod_node);
        g.attach_child(fade_lod, 0, fade_slot0);
        g.attach_child(fade_lod, 1, fade_slot1);
        g.attach_child(room1, 0, fade_lod);

        // MAP Room 2: zero static visual sphere, contains ONLY a transformed Instance,
        // a $$TreeGenerator1, a $$People, and a dynamic Switch overridden via SceneOverrides.
        let room2 = g.insert_node(mk_node(
            map_clu,
            "room2_inst_tree_only",
            BoundingSphere::new(Vec3::ZERO, 0.0),
            SceneNodeKind::Room {
                ways: Vec::new(),
                env_params: None,
                env_mat_table: Vec::new(),
            },
        ));
        // Back-facing one-way portal from room1 -> room2 (main view would not traverse it).
        let portal = g.insert_node(mk_node(
            map_clu,
            "back_portal",
            BoundingSphere::new(Vec3::new(0.0, 10.0, 0.0), 5.0),
            SceneNodeKind::Portal(PortalGeometry {
                target_room: Some("room2_inst_tree_only".into()),
                target_obj: String::new(),
                resolved_target: Some(room2),
                mirror: false,
                corners: [
                    Vec3::new(-5.0, 10.0, -5.0),
                    Vec3::new(5.0, 10.0, -5.0),
                    Vec3::new(5.0, 10.0, 5.0),
                    Vec3::new(-5.0, 10.0, 5.0),
                ],
                normal: Vec3::new(0.0, -1.0, 0.0), // back-facing from origin
            }),
        ));
        g.attach_child(room1, 0, portal);

        let xform_id = g.insert_node(mk_node(
            map_clu,
            "inst_xform",
            BoundingSphere::default(),
            SceneNodeKind::Matrix {
                pose: DynamicPoseSlot::snapped(Mat3x4::translation(Vec3::new(20.0, 20.0, 0.0))),
                mode: MatrixMode::WorldOnly,
            },
        ));
        let inst_node = g.insert_node(mk_node(
            map_clu,
            "bldg_inst",
            BoundingSphere::default(),
            SceneNodeKind::Instance {
                transform_ref: "inst_xform".into(),
                target_ref: "proto_bldg".into(),
                transform_node: Some(xform_id),
                target_node: Some(proto_bldg),
                owner_tag: None,
                hit_switch: None,
                switch_overrides: Vec::new(),
                split_piece: false,
                split_sibling: None,
                clip_plane: None,
            },
        ));
        let tree_node = g.insert_node(mk_node(
            map_clu,
            "road_tree",
            BoundingSphere::new(Vec3::new(-15.0, 25.0, 0.0), 12.0),
            SceneNodeKind::Callback {
                event_fn: None,
                target_ref: None,
                target_node: None,
                test_fn: "$$TreeGenerator1".into(),
                info: B3dInts3 {
                    a: 0,
                    b: 0,
                    values: Vec::new(),
                },
            },
        ));
        let people_node = g.insert_node(mk_node(
            map_clu,
            "pedestrian",
            BoundingSphere::new(Vec3::new(5.0, 15.0, 0.0), 0.0),
            SceneNodeKind::Callback {
                event_fn: None,
                target_ref: None,
                target_node: None,
                test_fn: "$$People".into(),
                info: B3dInts3 {
                    a: 0,
                    b: 0,
                    values: vec![0; 22],
                },
            },
        ));
        let sw_mesh_off = g.insert_node(mk_node(
            map_clu,
            "sw_off",
            BoundingSphere::new(Vec3::new(10.0, 10.0, 0.0), 2.0),
            SceneNodeKind::Mesh {
                mesh_kind: 8,
                mat_idx: 0,
                faces: B3dMeshFaces::Triangles(Vec::new()),
            },
        ));
        let sw_mesh_on = g.insert_node(mk_node(
            map_clu,
            "sw_on",
            BoundingSphere::new(Vec3::new(10.0, 10.0, 0.0), 2.0),
            SceneNodeKind::Mesh {
                mesh_kind: 8,
                mat_idx: 0,
                faces: B3dMeshFaces::Triangles(Vec::new()),
            },
        ));
        let mut sw_node = mk_node(
            map_clu,
            "dyn_sw",
            BoundingSphere::new(Vec3::new(10.0, 10.0, 0.0), 3.0),
            SceneNodeKind::Switch {
                active_slot: 0,
                refer_target: None,
                refer_node: None,
            },
        );
        sw_node.slots = vec![Vec::new(), Vec::new()];
        let sw_id = g.insert_node(sw_node);
        g.attach_child(sw_id, 0, sw_mesh_off);
        g.attach_child(sw_id, 1, sw_mesh_on);
        g.attach_child(room2, 0, inst_node);
        g.attach_child(room2, 0, tree_node);
        g.attach_child(room2, 0, people_node);
        g.attach_child(room2, 0, sw_id);

        // MAP Room 3: strictly outside the ortho box (must NOT be visited).
        let room3_far = g.insert_node(mk_node(
            map_clu,
            "room3_far",
            BoundingSphere::new(Vec3::new(500.0, 500.0, 0.0), 10.0),
            SceneNodeKind::Room {
                ways: Vec::new(),
                env_params: None,
                env_mat_table: Vec::new(),
            },
        ));
        let far_mesh = g.insert_node(mk_node(
            map_clu,
            "far_mesh",
            BoundingSphere::new(Vec3::new(500.0, 500.0, 0.0), 5.0),
            SceneNodeKind::Mesh {
                mesh_kind: 8,
                mat_idx: 0,
                faces: B3dMeshFaces::Triangles(Vec::new()),
            },
        ));
        g.attach_child(room3_far, 0, far_mesh);

        // Apply SceneOverrides: move `inst_xform` to (25, 30, 0) and flip `dyn_sw` to slot 1.
        let mut ov = SceneOverrides::default();
        ov.set_matrix(
            &g,
            xform_id,
            Mat3x4::translation(Vec3::new(25.0, 30.0, 0.0)),
        );
        ov.set_switch(&g, sw_id, 1);

        let cam = VisibilityCamera::default();
        let ortho = ortho_box_planes(Vec3::new(-60.0, -60.0, -40.0), Vec3::new(60.0, 60.0, 40.0));

        let f1 = collect_shadow_casters_with_overrides(
            &g,
            LayeredOverrides::single(&ov),
            &[common_clu],
            &ortho,
            &cam,
            1.0,
        );
        let f2 = collect_shadow_casters_with_overrides(
            &g,
            LayeredOverrides::single(&ov),
            &[common_clu],
            &ortho,
            &cam,
            1.0,
        );
        assert_eq!(
            f1, f2,
            "shadow caster traversal must be strictly deterministic"
        );

        // Rooms visited: room1 and room2 (NOT sky_room, NOT room3_far).
        assert_eq!(f1.visited_rooms, vec![room1, room2]);

        let nodes: Vec<NodeId> = f1.packets.iter().map(|p| p.node).collect();
        assert!(
            !nodes.contains(&sky_mesh),
            "excluded COMMON sky must not cast"
        );
        assert!(
            !nodes.contains(&far_mesh),
            "outside ortho room must be culled"
        );
        assert!(
            nodes.contains(&behind_lod_hi),
            "behind-camera mode==1 LOD must select slot 1, not be culled"
        );
        assert!(!nodes.contains(&behind_lod_lo));
        assert!(
            nodes.contains(&fade_slot0) && !nodes.contains(&fade_slot1),
            "cross-fading LOD must emit primary_slot only (no fade_neighbor)"
        );
        assert!(
            nodes.contains(&tree_node),
            "ProceduralTree must be collected"
        );
        assert!(
            nodes.contains(&people_node),
            "PeopleBillboard must be collected"
        );
        assert!(
            nodes.contains(&sw_mesh_on) && !nodes.contains(&sw_mesh_off),
            "SceneOverrides switch slot must apply cleanly"
        );
        let inst_pkt = f1
            .packets
            .iter()
            .find(|p| p.node == proto_bldg)
            .expect("instanced building from COMMON prototype must be collected");
        assert!(
            (inst_pkt.world_mat.m[9] - 25.0).abs() < 1e-4
                && (inst_pkt.world_mat.m[10] - 30.0).abs() < 1e-4,
            "SceneOverrides matrix must apply to Instance transform"
        );
        // Verify zero SceneGraph mutation: base node still has original switch slot 0 and matrix x=20.
        if let SceneNodeKind::Switch { active_slot, .. } = g.node(sw_id).unwrap().kind {
            assert_eq!(active_slot, 0);
        }
        if let SceneNodeKind::Matrix { pose, .. } = &g.node(xform_id).unwrap().kind {
            assert!((pose.curr.m[9] - 20.0).abs() < 1e-4);
        }
    }
}
