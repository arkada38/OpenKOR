use crate::catalog::CarCatalog;
use crate::host::{
    HostNodeHandle, SceneHost, SceneQueryHit, SceneQueryKind, SharpPointMessage, SurfaceMaterial,
};
use crate::ids::{ModelId, MoverId};
use crate::moving_bodies::{
    ContactSample, MAX_BODY_PLANES, PlaneRecord, bodies_overlap, bodies_touch, bodies_touch_test,
    body_nearest_contact_select, body_point_contact, body_reset_points_lift, body_segment_near_box,
};
use crate::moving_items::{item_move_fraction, record_contact};
use crate::object_ids::{check_point_xy_out_of_box, vec3_out_of_box};
use crate::scenery::scenery_car_res_key;
use crate::world_math::line_project;
use crate::{arr3, ge_or_unordered, lt_or_unordered, v3};
use openkor_math::{Mat3x4, Vec3};

use super::registry::MoverFleet;
use super::types::{
    AXIS_UP, HIT_WAKE_BIAS, HIT_WAKE_SCALE, MoverKind, MovingBodyState, NEIGHBOUR_DIST_SENTINEL,
};

/// Deviation DEV-052: returns the convex hull planes used by patched vehicle-to-vehicle
/// sweeps and overlap separation. Validates that `body.planes` has unit-length normals
/// strictly enclosing the hull centroid; if retail data is malformed (notably retail
/// `[8] Bus`, whose top plane `(0, 0, +1, +3.2)` defines an empty half-space `z <= -3.2`),
/// synthesizes the 6 axis-aligned bounding planes from CG-local `body.box_bounds`.
pub(super) fn effective_hull_planes(
    body: &MovingBodyState,
) -> ([PlaneRecord; MAX_BODY_PLANES], usize) {
    let mut out = [PlaneRecord::default(); MAX_BODY_PLANES];
    let n = body.planes.len().min(MAX_BODY_PLANES);
    let centroid = if !body.first_pts.is_empty() {
        let mut sx = 0.0_f64;
        let mut sy = 0.0_f64;
        let mut sz = 0.0_f64;
        for pt in &body.first_pts {
            sx += f64::from(pt[0]);
            sy += f64::from(pt[1]);
            sz += f64::from(pt[2]);
        }
        let inv = 1.0 / (body.first_pts.len() as f64);
        [sx * inv, sy * inv, sz * inv]
    } else if body.box_bounds[1] > body.box_bounds[0]
        && body.box_bounds[2] > body.box_bounds[3]
        && body.box_bounds[4] > body.box_bounds[5]
    {
        [
            0.5 * (f64::from(body.box_bounds[0]) + f64::from(body.box_bounds[1])),
            0.5 * (f64::from(body.box_bounds[3]) + f64::from(body.box_bounds[2])),
            0.5 * (f64::from(body.box_bounds[5]) + f64::from(body.box_bounds[4])),
        ]
    } else {
        [0.0; 3]
    };

    if n >= 6 {
        let mut valid = true;
        for pl in &body.planes[..n] {
            let nx = f64::from(pl.normal[0]);
            let ny = f64::from(pl.normal[1]);
            let nz = f64::from(pl.normal[2]);
            let n2 = nx * nx + ny * ny + nz * nz;
            if !(0.5..=2.0).contains(&n2) {
                valid = false;
                break;
            }
            let dist = (centroid[0] - f64::from(pl.point[0])) * nx
                + (centroid[1] - f64::from(pl.point[1])) * ny
                + (centroid[2] - f64::from(pl.point[2])) * nz;
            if ge_or_unordered(dist, -0.05) {
                valid = false;
                break;
            }
        }
        if valid {
            out[..n].copy_from_slice(&body.planes[..n]);
            return (out, n);
        }
    }

    // Fallback: synthesize 6 axis-aligned planes from `box_bounds` (`[minX, maxX, maxY, minY, maxZ, minZ]`).
    let min_x = body.box_bounds[0];
    let max_x = body.box_bounds[1];
    let max_y = body.box_bounds[2];
    let min_y = body.box_bounds[3];
    let max_z = body.box_bounds[4];
    let min_z = body.box_bounds[5];
    if max_x > min_x && max_y > min_y && max_z > min_z {
        out[0] = PlaneRecord {
            normal: [-1.0, 0.0, 0.0],
            d: min_x,
            point: [min_x, 0.0, 0.0],
        };
        out[1] = PlaneRecord {
            normal: [1.0, 0.0, 0.0],
            d: -max_x,
            point: [max_x, 0.0, 0.0],
        };
        out[2] = PlaneRecord {
            normal: [0.0, -1.0, 0.0],
            d: min_y,
            point: [0.0, min_y, 0.0],
        };
        out[3] = PlaneRecord {
            normal: [0.0, 1.0, 0.0],
            d: -max_y,
            point: [0.0, max_y, 0.0],
        };
        out[4] = PlaneRecord {
            normal: [0.0, 0.0, -1.0],
            d: min_z,
            point: [0.0, 0.0, min_z],
        };
        out[5] = PlaneRecord {
            normal: [0.0, 0.0, 1.0],
            d: -max_z,
            point: [0.0, 0.0, max_z],
        };
        return (out, 6);
    }

    if n > 0 {
        out[..n].copy_from_slice(&body.planes[..n]);
    }
    (out, n)
}

/// Deviation DEV-053: verifies that a `sharp_benzo` (`msg = 2, kind = 3`) contact is a genuine
/// structural impact into the fuel pump rather than a parallel side-graze or corner-aura clip.
/// Applies identically to player and AI vehicles.
pub(crate) fn is_real_pump_impact(
    saved_vel: [f32; 3],
    hit_normal: [f32; 3],
    pump_world: [f32; 3],
    inv_mat: &Mat3x4,
    box_bounds: [f32; 6],
) -> bool {
    const PUMP_MIN_NORMAL_SPEED: f64 = 5.0; // >= 18 km/h inward along contact normal
    const PUMP_MIN_IMPACT_COS: f64 = 0.70; // <= ~45 deg from contact normal (rejects grazes)

    let v = v3(saved_vel);
    let spd = v.length();
    if lt_or_unordered(spd, PUMP_MIN_NORMAL_SPEED) {
        return false;
    }
    let n = v3(hit_normal);
    let n_len = n.length();
    if !n_len.is_finite() || n_len < 1e-4 {
        return false;
    }
    // `record_contact` flips `hit_normal` to point from the pump INTO the vehicle;
    // inward closing speed toward the pump is `-dot(v, n / |n|)`.
    let v_into = -(f64::from(v.x) * f64::from(n.x)
        + f64::from(v.y) * f64::from(n.y)
        + f64::from(v.z) * f64::from(n.z))
        / n_len;
    if lt_or_unordered(v_into, PUMP_MIN_NORMAL_SPEED) {
        return false;
    }
    if lt_or_unordered(v_into / spd, PUMP_MIN_IMPACT_COS) {
        return false;
    }

    // Reject close parallel passes where the pump center passes outside the vehicle's actual
    // cross-section along the impact axis (e.g., clipping the 0.45 m trigger sphere on tight roads).
    let min_x = box_bounds[0];
    let max_x = box_bounds[1];
    let max_y = box_bounds[2];
    let min_y = box_bounds[3];
    if max_x > min_x && max_y > min_y {
        let p_loc = v3(pump_world).transform_point(inv_mat);
        let v_loc = v.transform_dir(inv_mat);
        if v_loc.y.abs() >= v_loc.x.abs() {
            if p_loc.x < min_x || p_loc.x > max_x {
                return false;
            }
        } else if p_loc.y < min_y || p_loc.y > max_y {
            return false;
        }
    }
    true
}

impl MoverFleet {
    // -----------------------------------------------------------------------
    // Stage 4b-7b2-3c: Rigid-Body Sweeps, Flight Loop, Gate/Sign & Unload
    // -----------------------------------------------------------------------

    /// Retail `Item_FindNeighbours` (`moving_items.cpp:1250`, plain item: does NOT skip `attached_body`).
    pub fn item_find_neighbours(&mut self, id: MoverId) {
        let Some(pos) = self.get(id).map(MovingBodyState::pos536) else {
            return;
        };
        let mut best_ids: [Option<MoverId>; 6] = [None; 6];
        let mut best_d2: [f32; 6] = [NEIGHBOUR_DIST_SENTINEL; 6];
        for cand_id in self.active_ids_rev() {
            if cand_id == id {
                continue;
            }
            let Some(o) = self.get(cand_id) else {
                continue;
            };
            let m = o.active_matrix();
            let c = o.item.center_3436;
            let wx = f64::from(m.m[3]) * f64::from(c[1])
                + f64::from(m.m[6]) * f64::from(c[2])
                + f64::from(c[0]) * f64::from(m.m[0])
                + f64::from(m.m[9]);
            let wy = (f64::from(m.m[4]) * f64::from(c[1])
                + f64::from(m.m[7]) * f64::from(c[2])
                + f64::from(m.m[1]) * f64::from(c[0])
                + f64::from(m.m[10])) as f32;
            let wz = (f64::from(m.m[5]) * f64::from(c[1])
                + f64::from(m.m[8]) * f64::from(c[2])
                + f64::from(m.m[2]) * f64::from(c[0])
                + f64::from(m.m[11])) as f32;
            let dx = (wx - f64::from(pos[0])) as f32;
            let dy = (f64::from(wy) - f64::from(pos[1])) as f32;
            let dz = f64::from(wz) - f64::from(pos[2]);
            let d2 = f64::from(dx) * f64::from(dx) + f64::from(dy) * f64::from(dy) + dz * dz;
            let mut slot = 6;
            for i in 0..6 {
                if best_ids[i].is_none() || d2 < f64::from(best_d2[i]) {
                    slot = i;
                    break;
                }
            }
            if slot == 6 {
                continue;
            }
            for j in (slot + 1..6).rev() {
                best_ids[j] = best_ids[j - 1];
                best_d2[j] = best_d2[j - 1];
            }
            best_ids[slot] = Some(cand_id);
            best_d2[slot] = d2 as f32;
        }
        if let Some(b) = self.get_mut(id) {
            b.item.contact_slots = best_ids;
            b.item.slot_dist_sq = best_d2;
        }
    }

    /// Dispatches `Item_FindNeighbours` (`PlainItem`/`SceneryEvent`) vs `Body_FindNeighbours` (`MovingBody+`).
    pub fn dispatch_find_neighbours(&mut self, id: MoverId) {
        let Some(kind) = self.get(id).map(|b| b.kind) else {
            return;
        };
        if matches!(kind, MoverKind::PlainItem | MoverKind::SceneryEvent) {
            self.item_find_neighbours(id);
        } else {
            self.find_neighbours(id);
        }
    }

    /// Mirrors `Bodies_Pair` (`moving_bodies.cpp:555-569`).
    #[must_use]
    pub fn bodies_pair(
        &self,
        a: MoverId,
        ma: &Mat3x4,
        pa: &Mat3x4,
        b: MoverId,
        mb: &Mat3x4,
        pb: &Mat3x4,
    ) -> (bool, f32) {
        let (Some(ba), Some(bb)) = (self.get(a), self.get(b)) else {
            return (false, 0.0);
        };
        match (ba.item.body_type_392, bb.item.body_type_392) {
            (2, 2) => {
                let res = bodies_overlap(
                    ba.item.center_3436,
                    ma,
                    pa,
                    ba.item.radius_3272,
                    ba.item.radius_3280,
                    &ba.first_pts,
                    ba.first_cursor,
                    &ba.planes,
                    ba.plane_cursor,
                    bb.item.center_3436,
                    mb,
                    pb,
                    bb.item.radius_3272,
                    bb.item.radius_3280,
                    &bb.first_pts,
                    bb.first_cursor,
                    &bb.planes,
                    bb.plane_cursor,
                );
                (res.overlap, res.depth)
            }
            (1, 1) => {
                let hit = bodies_touch(
                    ba.item.center_3436,
                    ma,
                    ba.item.radius_3272,
                    ba.item.radius_3280,
                    bb.item.center_3436,
                    mb,
                    bb.item.radius_3272,
                    bb.item.radius_3280,
                );
                (hit, 0.0)
            }
            (2, 1) => {
                let res = bodies_touch_test(
                    ba.item.center_3436,
                    ma,
                    pa,
                    ba.item.radius_3272,
                    ba.item.radius_3280,
                    &ba.first_pts,
                    ba.first_cursor,
                    &ba.planes,
                    ba.plane_cursor,
                    bb.item.center_3436,
                    mb,
                    bb.item.radius_3272,
                    bb.item.radius_3280,
                );
                (res.hit, res.depth)
            }
            (1, 2) => {
                let res = bodies_touch_test(
                    bb.item.center_3436,
                    mb,
                    pb,
                    bb.item.radius_3272,
                    bb.item.radius_3280,
                    &bb.first_pts,
                    bb.first_cursor,
                    &bb.planes,
                    bb.plane_cursor,
                    ba.item.center_3436,
                    ma,
                    ba.item.radius_3272,
                    ba.item.radius_3280,
                );
                (res.hit, res.depth)
            }
            _ => (false, 0.0),
        }
    }

    /// Deviation DEV-052: Cyrus-Beck convex slab clipping with validated hull planes,
    /// inward-motion gating + deep-interior anti-tunneling, sloped hood/windshield ramp
    /// flattening on horizontal sweeps, and virtual vertical-edge corner deflection
    /// (`<= min(0.25, 0.35 * half_x)`, `0°..55°`).
    #[must_use]
    pub fn body_segment_contact_patched(
        &self,
        a: [f32; 3],
        b: [f32; 3],
        body_id: MoverId,
        eps: f32,
    ) -> Option<SceneQueryHit> {
        const MIN_INWARD_COS: f64 = 0.05;
        const MIN_INWARD_STEP: f64 = 1.0e-4;
        const DEEP_INSIDE_DEPTH_M: f64 = -0.12;
        const RAMP_HORIZ_MIN: f64 = 0.15;
        const RAMP_Z_MIN: f64 = 0.15;
        const CORNER_BEVEL_MAX_M: f64 = 0.25;
        const CORNER_BEVEL_WIDTH_RATIO: f64 = 0.35;
        const CORNER_DEFLECT_MAX_RAD: f64 = 55.0_f64 * std::f64::consts::PI / 180.0;

        let body = self.get(body_id)?;
        let (planes, plane_count) = effective_hull_planes(body);
        if plane_count == 0 {
            return None;
        }
        let mat1 = body.active_matrix();
        let mat2 = body.active_inv_matrix();
        let a_loc = pb_through(&mat2, a);
        let b_loc = pb_through(&mat2, b);
        let seg = [
            f64::from(b_loc.x) - f64::from(a_loc.x),
            f64::from(b_loc.y) - f64::from(a_loc.y),
            f64::from(b_loc.z) - f64::from(a_loc.z),
        ];
        let eps64 = f64::from(eps);

        let mut from_dist = [0.0_f64; MAX_BODY_PLANES];
        let mut to_dist = [0.0_f64; MAX_BODY_PLANES];
        let mut along = [0.0_f64; MAX_BODY_PLANES];
        let mut from_inside = true;
        let mut enter_idx: Option<usize> = None;
        let mut t_enter = 0.0_f64;
        let mut t_exit = 1.0_f64;
        let mut nearest_idx: Option<usize> = None;
        let mut nearest_dist = 0.0_f64;
        let mut nearest_b = f64::NEG_INFINITY;

        for i in 0..plane_count {
            let pl = &planes[i];
            let nx = f64::from(pl.normal[0]);
            let ny = f64::from(pl.normal[1]);
            let nz = f64::from(pl.normal[2]);
            let px = f64::from(pl.point[0]);
            let py = f64::from(pl.point[1]);
            let pz = f64::from(pl.point[2]);
            let da = (f64::from(a_loc.x) - px) * nx
                + (f64::from(a_loc.y) - py) * ny
                + (f64::from(a_loc.z) - pz) * nz
                - eps64;
            let db = (f64::from(b_loc.x) - px) * nx
                + (f64::from(b_loc.y) - py) * ny
                + (f64::from(b_loc.z) - pz) * nz
                - eps64;
            if da > 0.0 && db > 0.0 {
                return None;
            }
            from_dist[i] = da;
            to_dist[i] = db;
            if db > nearest_b {
                nearest_b = db;
            }
            along[i] = seg[0] * nx + seg[1] * ny + seg[2] * nz;
            if da > 0.0 {
                from_inside = false;
                let denom = da - db;
                if denom > 0.0 {
                    let t = da / denom;
                    if enter_idx.is_none() || t > t_enter {
                        enter_idx = Some(i);
                        t_enter = t;
                    }
                }
            } else {
                if db > 0.0 {
                    let denom = da - db;
                    if denom < 0.0 {
                        let t = da / denom;
                        if t < t_exit {
                            t_exit = t;
                        }
                    }
                }
                if nearest_idx.is_none() || da > nearest_dist {
                    nearest_idx = Some(i);
                    nearest_dist = da;
                }
            }
        }

        let (plane_idx, hit_local) = if from_inside {
            let seg_len =
                openkor_math::safe_sqrt(seg[0] * seg[0] + seg[1] * seg[1] + seg[2] * seg[2]);
            let inward_min = -(MIN_INWARD_COS * seg_len).max(MIN_INWARD_STEP);
            let mut best: Option<usize> = None;
            for i in 0..plane_count {
                if from_dist[i] > nearest_dist - 2.0 * eps64
                    && along[i] < inward_min
                    && best.is_none_or(|bi| along[i] < along[bi])
                {
                    best = Some(i);
                }
            }
            // Deep-interior anti-tunneling: if a fast vertex is embedded > 12 cm inside every
            // face and continues plunging deeper toward the hull center rather than exiting,
            // resolve against the entry face crossed most recently (`min from_dist / along`).
            if best.is_none() && nearest_dist < DEEP_INSIDE_DEPTH_M && nearest_b <= 0.0 {
                let cx = 0.5 * (f64::from(body.box_bounds[0]) + f64::from(body.box_bounds[1]));
                let cy = 0.5 * (f64::from(body.box_bounds[3]) + f64::from(body.box_bounds[2]));
                let cz = 0.5 * (f64::from(body.box_bounds[5]) + f64::from(body.box_bounds[4]));
                let toward_center = seg[0] * (f64::from(a_loc.x) - cx)
                    + seg[1] * (f64::from(a_loc.y) - cy)
                    + seg[2] * (f64::from(a_loc.z) - cz)
                    < 0.0;
                if toward_center && nearest_b <= nearest_dist + 1.0e-4 {
                    let mut best_t = f64::INFINITY;
                    for i in 0..plane_count {
                        if along[i] < inward_min && to_dist[i] < from_dist[i] {
                            let t_back = from_dist[i] / along[i];
                            if t_back >= 0.0 && t_back < best_t {
                                best_t = t_back;
                                best = Some(i);
                            }
                        }
                    }
                }
            }
            (best?, a_loc)
        } else {
            let idx = enter_idx?;
            if t_enter > t_exit {
                return None;
            }
            let hl = Vec3::new(
                (f64::from(a_loc.x) + seg[0] * t_enter) as f32,
                (f64::from(a_loc.y) + seg[1] * t_enter) as f32,
                (f64::from(a_loc.z) + seg[2] * t_enter) as f32,
            );
            (idx, hl)
        };

        let base_n = planes[plane_idx].normal;
        let mut local_n = [
            f64::from(base_n[0]),
            f64::from(base_n[1]),
            f64::from(base_n[2]),
        ];

        // Flatten sloped hood/windshield/underbelly ramp planes to horizontal XY during
        // predominantly horizontal vehicle sweeps so convex hull wedges do not launch
        // oncoming trucks into the air; flat roofs/floors (`horiz_n <= 0.15`) and vertical
        // drops (`|seg.z| >= seg_horiz`) remain untouched.
        let horiz_n = openkor_math::safe_sqrt(local_n[0] * local_n[0] + local_n[1] * local_n[1]);
        let seg_horiz = openkor_math::safe_sqrt(seg[0] * seg[0] + seg[1] * seg[1]);
        if horiz_n > RAMP_HORIZ_MIN && local_n[2].abs() > RAMP_Z_MIN && seg_horiz > seg[2].abs() {
            let cand = [local_n[0] / horiz_n, local_n[1] / horiz_n, 0.0];
            if seg[0] * cand[0] + seg[1] * cand[1] < 0.0 {
                local_n = cand;
            }
        }

        // Virtual vertical-edge chamfer: smoothly deflect front/rear bumper corner hits
        // laterally while leaving centered bumper impacts 100% head-on.
        if local_n[1].abs() > 0.7 && local_n[2].abs() < 0.5 {
            let min_x = f64::from(body.box_bounds[0]);
            let max_x = f64::from(body.box_bounds[1]);
            let half_x = 0.5 * (max_x - min_x);
            if half_x > 0.4 {
                let bevel = CORNER_BEVEL_MAX_M.min(half_x * CORNER_BEVEL_WIDTH_RATIO);
                let hx = f64::from(hit_local.x);
                let dist_to_side = (max_x - hx).min(hx - min_x);
                if dist_to_side < bevel {
                    let u = ((bevel - dist_to_side) / bevel).clamp(0.0, 1.0);
                    let theta = u * CORNER_DEFLECT_MAX_RAD;
                    let sx = if hx >= 0.5 * (min_x + max_x) {
                        1.0
                    } else {
                        -1.0
                    };
                    let sy = if local_n[1] >= 0.0 { 1.0 } else { -1.0 };
                    let (sin_t, cos_t) = theta.sin_cos();
                    let cand = [sx * sin_t, sy * cos_t, local_n[2] * cos_t];
                    let cand_len = openkor_math::safe_sqrt(
                        cand[0] * cand[0] + cand[1] * cand[1] + cand[2] * cand[2],
                    );
                    if cand_len > 1.0e-6 {
                        let cand_n = [cand[0] / cand_len, cand[1] / cand_len, cand[2] / cand_len];
                        let face_dot = cand_n[0] * local_n[0]
                            + cand_n[1] * local_n[1]
                            + cand_n[2] * local_n[2];
                        let seg_ok = !from_inside
                            || (seg[0] * cand_n[0] + seg[1] * cand_n[1] + seg[2] * cand_n[2]) < 0.0;
                        if face_dot > 0.4 && seg_ok {
                            local_n = cand_n;
                        }
                    }
                }
            }
        }

        let world_pt = if from_inside {
            v3(a)
        } else {
            pb_through(&mat1, arr3(hit_local))
        };
        let world_nrm = Vec3::new(
            (f64::from(mat1.m[0]) * local_n[0]
                + f64::from(mat1.m[3]) * local_n[1]
                + f64::from(mat1.m[6]) * local_n[2]) as f32,
            (f64::from(mat1.m[1]) * local_n[0]
                + f64::from(mat1.m[4]) * local_n[1]
                + f64::from(mat1.m[7]) * local_n[2]) as f32,
            (f64::from(mat1.m[2]) * local_n[0]
                + f64::from(mat1.m[5]) * local_n[1]
                + f64::from(mat1.m[8]) * local_n[2]) as f32,
        );
        Some(SceneQueryHit {
            point: world_pt,
            normal: world_nrm,
            dir: v3(b),
            hit_mover: Some(body_id),
            hit_node: body.item.host_node,
            raw_flags: 1,
            ..SceneQueryHit::default()
        })
    }

    /// Mirrors `Body_SegmentContact` (`moving_bodies.cpp:836-854`).
    #[must_use]
    pub fn body_segment_contact(
        &self,
        a: [f32; 3],
        b: [f32; 3],
        body_id: MoverId,
        eps: f32,
    ) -> Option<SceneQueryHit> {
        let body = self.get(body_id)?;
        let mat1 = body.active_matrix();
        let mat2 = body.active_inv_matrix();
        if let Ok(Some(hit)) = body_point_contact(
            a,
            &mat2,
            &mat1,
            &body.planes,
            body.plane_cursor,
            body.item.radius_3280,
            eps,
        ) {
            let dx = f64::from(b[0]) - f64::from(a[0]);
            let dy = f64::from(b[1]) - f64::from(a[1]);
            let dz = f64::from(b[2]) - f64::from(a[2]);
            let dot = f64::from(hit.normal[2]) * dz
                + f64::from(hit.normal[1]) * dy
                + f64::from(hit.normal[0]) * dx;
            if !ge_or_unordered(dot, 0.0) {
                return Some(SceneQueryHit {
                    point: v3(a),
                    normal: v3(hit.normal),
                    hit_mover: Some(body_id),
                    hit_node: body.item.host_node,
                    raw_flags: 1,
                    ..SceneQueryHit::default()
                });
            }
            return None;
        }
        let hit = body_point_contact(
            b,
            &mat2,
            &mat1,
            &body.planes,
            body.plane_cursor,
            body.item.radius_3280,
            eps,
        )
        .ok()??;
        let proj = line_project(hit.point, hit.normal, a, b);
        Some(SceneQueryHit {
            point: v3(proj),
            normal: v3(hit.normal),
            hit_mover: Some(body_id),
            hit_node: body.item.host_node,
            raw_flags: 1,
            ..SceneQueryHit::default()
        })
    }

    /// Advances `Points_NextFirst` (`first_cursor`), returning 1-based index and point.
    fn points_next_first(&mut self, id: MoverId) -> Option<(usize, [f32; 3])> {
        let b = self.get_mut(id)?;
        if b.first_cursor >= b.first_pts.len() {
            b.first_cursor = 0;
            return None;
        }
        let idx = b.first_cursor;
        let pt = b.first_pts[idx];
        b.first_cursor += 1;
        Some((idx + 1, pt))
    }

    /// Advances `Points_Next` (`contact_mode_3588 == 0`: `first_pts`, else active `active_pts`).
    fn points_next(&mut self, id: MoverId) -> Option<(usize, [f32; 3])> {
        let b = self.get_mut(id)?;
        if b.contact_mode_3588 == 0 {
            if b.first_cursor >= b.first_pts.len() {
                b.first_cursor = 0;
                return None;
            }
            let idx = b.first_cursor;
            let pt = b.first_pts[idx];
            b.first_cursor += 1;
            return Some((idx + 1, pt));
        }
        while b.active_cursor < b.active_pts.len() {
            let idx = b.active_cursor;
            b.active_cursor += 1;
            if b.active_flags.get(idx).copied().unwrap_or(0) != 0 {
                return Some((idx + 1, b.active_pts[idx]));
            }
        }
        b.active_cursor = 0;
        None
    }

    /// Drains remaining `Points_Next` cursor back to `0` (`moving_bodies.cpp:2220,2465`).
    fn drain_points_next(&mut self, id: MoverId) {
        if let Some(b) = self.get_mut(id) {
            if b.contact_mode_3588 == 0 {
                b.first_cursor = 0;
            } else {
                b.active_cursor = 0;
            }
        }
    }

    /// Mirrors `Item_SweepPoints` (`moving_bodies.cpp:2135-2254`).
    pub fn sweep_points<H: SceneHost>(
        &mut self,
        id: MoverId,
        mx: &Mat3x4,
        out: &mut ContactSet,
        flags: u32,
        host: &mut H,
    ) -> usize {
        const PB_HALF: f32 = f32::from_bits(0x3f00_0000); // 0.5f
        const PB_ZERO: f64 = 0.0;
        const PB_EPS_DD: f64 = f64::from_bits(0x3e11_2e0b_e826_d695); // 1e-9
        const PB_ONE_F64: f64 = 1.0;

        let Some((
            room,
            wm,
            sweep_lim,
            sweep_face_lim,
            sweep_orig,
            sweep_nrm,
            sweep_axis,
            sweep_two,
            on_wheel_suspension,
            contact_mode_3588,
        )) = self.get(id).map(|b| {
            (
                b.item.room,
                b.active_matrix(),
                b.sweep_plane_lim_5144,
                b.sweep_face_lim_5148,
                b.sweep_plane_origin_5152,
                b.sweep_plane_normal_5164,
                b.sweep_face_axis_5176,
                b.sweep_plane_two_sided_5188,
                b.on_wheel_suspension,
                b.contact_mode_3588,
            )
        })
        else {
            return 0;
        };
        const WHEEL_POINT_SUPPORT_COS: f64 = 0.5;
        let body_up = [wm.m[6], wm.m[7], wm.m[8]];
        let filter_wheel_support = self.collision_patches() && on_wheel_suspension;

        let mut hits = 0usize;
        loop {
            let next = if (flags & 512) != 0 {
                self.points_next_first(id)
            } else {
                self.points_next(id)
            };
            let Some((one_based_i, pt)) = next else {
                return hits;
            };
            let (a, b_pt, hit_room) = if (flags & 512) != 0 {
                (
                    Vec3::new(wm.m[9], wm.m[10], wm.m[11]),
                    pb_through(&wm, pt),
                    room,
                )
            } else {
                let a = pb_through(&wm, pt);
                let b_pt = pb_through(mx, pt);
                let origin = Vec3::new(wm.m[9], wm.m[10], wm.m[11]);
                let tr = host.query_room_transition(room, origin, a);
                let hr = if let Some(nr) = tr {
                    if !nr.is_null() {
                        nr
                    } else {
                        host.on_queue_post_event_mover(id, 1);
                        room
                    }
                } else {
                    host.on_queue_post_event_mover(id, 1);
                    room
                };
                (a, b_pt, hr)
            };

            // Deviation DEV-052: wheel-mount hull points (`first_vals == 3`) on suspension
            // do not support the body against upward asphalt normals (Car_V wheels hold support),
            // preventing body roll against a wall from catapulting the chassis upward.
            let is_wheel_pt = filter_wheel_support
                && ((flags & 512) != 0 || contact_mode_3588 == 0)
                && self
                    .get(id)
                    .and_then(|b| b.first_vals.get(one_based_i - 1).copied())
                    == Some(3);
            let drop_wheel_support = |qh: Option<SceneQueryHit>| -> (Option<SceneQueryHit>, bool) {
                if let Some(h) = qh
                    && (h.raw_flags & 1) != 0
                {
                    if is_wheel_pt {
                        let up_dot = f64::from(h.normal.x) * f64::from(body_up[0])
                            + f64::from(h.normal.y) * f64::from(body_up[1])
                            + f64::from(h.normal.z) * f64::from(body_up[2]);
                        if up_dot > WHEEL_POINT_SUPPORT_COS {
                            return (None, false);
                        }
                    }
                    (Some(h), true)
                } else {
                    (qh, false)
                }
            };

            let (mut query_hit, mut hit_ok) = drop_wheel_support(host.query_scene(
                SceneQueryKind::HullScene,
                Some(id),
                hit_room,
                a,
                b_pt,
                0.0,
            ));
            if !hit_ok {
                let mut skip = false;
                if (flags & 16) != 0 {
                    let mut d1 = pb_side(sweep_orig, sweep_nrm, a);
                    let mut d2 = pb_side(sweep_orig, sweep_nrm, b_pt) as f32;
                    if sweep_two != 0 {
                        d1 = d1.abs();
                        d2 = f64::from(d2).abs() as f32;
                    }
                    let lim = f64::from(sweep_lim) - f64::from(PB_HALF);
                    if d1 < lim && f64::from(d2) < lim {
                        skip = if sweep_two != 0 {
                            d1 > PB_ZERO && f64::from(d2) > PB_ZERO
                        } else {
                            d1 > f64::from(PB_HALF) && f64::from(d2) > f64::from(PB_HALF)
                        };
                    }
                    if !skip && (flags & 32) != 0 {
                        let u = sweep_nrm;
                        let v = sweep_axis;
                        let mut c = [
                            (f64::from(v[1]) * f64::from(u[2]) - f64::from(v[2]) * f64::from(u[1]))
                                as f32,
                            (f64::from(v[2]) * f64::from(u[0]) - f64::from(u[2]) * f64::from(v[0]))
                                as f32,
                            (f64::from(u[1]) * f64::from(v[0]) - f64::from(v[1]) * f64::from(u[0]))
                                as f32,
                        ];
                        if f64::from(c[2]) * f64::from(AXIS_UP[2])
                            + f64::from(c[1]) * f64::from(AXIS_UP[1])
                            + f64::from(c[0]) * f64::from(AXIS_UP[0])
                            < PB_ZERO
                        {
                            c = [-c[0], -c[1], -c[2]];
                        }
                        let x = f64::from(b_pt.x) - f64::from(sweep_orig[0]);
                        let y = f64::from(b_pt.y) - f64::from(sweep_orig[1]);
                        let z = f64::from(b_pt.z) - f64::from(sweep_orig[2]);
                        if x * f64::from(c[0]) + z * f64::from(c[2]) + y * f64::from(c[1])
                            > f64::from(sweep_face_lim)
                        {
                            skip = true;
                        }
                    }
                }
                if !skip {
                    (query_hit, hit_ok) = drop_wheel_support(host.query_scene(
                        SceneQueryKind::HullSceneFallback,
                        Some(id),
                        hit_room,
                        a,
                        b_pt,
                        0.0,
                    ));
                }
            }

            if out.len() >= CONTACT_SET_LIMIT {
                if (flags & 512) != 0 {
                    if let Some(mb) = self.get_mut(id) {
                        mb.first_cursor = 0;
                    }
                } else {
                    self.drain_points_next(id);
                }
                return hits;
            }
            if !hit_ok {
                continue;
            }
            let Some(wq) = query_hit else {
                continue;
            };
            hits += 1;
            let pt_idx = one_based_i - 1;
            if let Some(mb) = self.get_mut(id)
                && pt_idx < 20
            {
                let fl = mb.contact_flags_a[pt_idx] | 1;
                mb.contact_flags_a[pt_idx] = fl;
                mb.contact_flags_b[pt_idx] = fl;
                mb.contacts[pt_idx] = wq;
            }
            let end_pt = wq.dir; // WorldQuery::d88 (segment end)
            let t1 = pb_diff(arr3(end_pt), a);
            let t2 = pb_diff(arr3(wq.point), a);
            let t3 = pb_diff(arr3(wq.point), b_pt);
            let n = wq.normal;
            let depth = (f64::from(t3[2]) * f64::from(n.z)
                + f64::from(t3[1]) * f64::from(n.y)
                + f64::from(t3[0]) * f64::from(n.x)) as f32;
            let dd = (f64::from(t1[0]) * f64::from(t1[0])
                + f64::from(t1[1]) * f64::from(t1[1])
                + f64::from(t1[2]) * f64::from(t1[2])) as f32;
            let ee = f64::from(t2[0]) * f64::from(t2[0])
                + f64::from(t2[1]) * f64::from(t2[1])
                + f64::from(t2[2]) * f64::from(t2[2]);
            let mut share = 0.0_f32;
            if !lt_or_unordered(f64::from(dd), PB_EPS_DD) {
                let mut q = ee / f64::from(dd);
                if q > PB_ONE_F64 {
                    q = PB_ONE_F64;
                }
                share = q.sqrt() as f32;
            }
            out.push(
                ContactSample {
                    point: arr3(wq.point),
                    normal: arr3(wq.normal),
                    share,
                    depth,
                    flag: 1,
                    point_idx: pt_idx as i32,
                },
                wq.hit_mover,
                wq.hit_node,
                wq.material,
                Mat3x4::IDENTITY,
            );
        }
    }

    /// Mirrors `Box_PointContacts` (`moving_bodies.cpp:2447-2574`).
    pub fn box_point_contacts<H: SceneHost>(
        &mut self,
        b_id: MoverId,
        m: &Mat3x4,
        out: &mut ContactSet,
        o_id: MoverId,
        sign: i32,
        host: &mut H,
    ) -> usize {
        const BX_EPS_LA: f64 = f64::from_bits(0x3e7a_d7f2_9abc_af48);
        const BX_BACKOFF: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b); // 0.01
        const BX_SEG_EPS: f32 = f32::from_bits(0x3c23_d70a); // 0.01f

        let (wb, b_host_node, b_kind, b_is_tractor, b_is_trailer) = match self.get(b_id) {
            Some(b) => (
                b.active_matrix(),
                b.item.host_node,
                b.kind,
                b.is_tractor,
                b.is_trailer,
            ),
            None => return 0,
        };
        let (
            o_type,
            o_mat692,
            o_mat1,
            o_mat2,
            o_bounds,
            o_model_node,
            o_host_node,
            o_kind,
            o_is_tractor,
            o_is_trailer,
            o_plane_count,
        ) = match self.get(o_id) {
            Some(o) => (
                o.item.body_type_392,
                o.item.mat692,
                o.active_matrix(),
                o.active_inv_matrix(),
                o.box_bounds,
                o.item.model_node,
                o.item.host_node,
                o.kind,
                o.is_tractor,
                o.is_trailer,
                o.planes.len(),
            ),
            None => return 0,
        };

        // Deviation DEV-052: for vehicle-to-vehicle contacts with convex `vehicle.tech` planes
        // (excluding tractor<->trailer pairs so fifth-wheel hitch clearance uses retail B3D),
        // sweep convex `planes` directly instead of concave visual B3D meshes.
        let use_convex_vehicle_hull = self.collision_patches()
            && o_type == 2
            && o_plane_count >= 6
            && matches!(b_kind, MoverKind::VehicleBody | MoverKind::ParkedCar)
            && matches!(o_kind, MoverKind::VehicleBody | MoverKind::ParkedCar)
            && !((b_is_tractor && o_is_trailer) || (b_is_trailer && o_is_tractor));

        let mut count = 0usize;
        while let Some((one_based_r, pt)) = self.points_next(b_id) {
            if out.len() >= CONTACT_SET_LIMIT {
                self.drain_points_next(b_id);
                return count;
            }
            let p = arr3(pb_through(&wb, pt));
            let q = arr3(pb_through(m, pt));
            let mut hit_res: Option<SceneQueryHit> = None;

            if o_type != 2 || body_segment_near_box(&o_mat2, o_bounds, p, q) {
                if use_convex_vehicle_hull {
                    hit_res = self.body_segment_contact_patched(p, q, o_id, BX_SEG_EPS);
                } else {
                    let c_mat = o_mat692.mul_mat(&o_mat1);
                    let ci_mat = c_mat.inverse();
                    let lp = pb_through(&ci_mat, p);
                    let lq = pb_through(&ci_mat, q);
                    let query = host.query_scene(
                        SceneQueryKind::BodyLocalSegment,
                        Some(o_id),
                        o_model_node,
                        lp,
                        lq,
                        0.0,
                    );
                    if let Some(mut wq) = query.filter(|h| (h.raw_flags & 1) != 0) {
                        let wp = arr3(pb_through(&c_mat, arr3(wq.point)));
                        let nn = arr3(wq.normal);
                        let wn = [
                            (f64::from(c_mat.m[3]) * f64::from(nn[1])
                                + f64::from(c_mat.m[6]) * f64::from(nn[2])
                                + f64::from(c_mat.m[0]) * f64::from(nn[0]))
                                as f32,
                            (f64::from(c_mat.m[1]) * f64::from(nn[0])
                                + f64::from(c_mat.m[4]) * f64::from(nn[1])
                                + f64::from(c_mat.m[7]) * f64::from(nn[2]))
                                as f32,
                            (f64::from(c_mat.m[2]) * f64::from(nn[0])
                                + f64::from(c_mat.m[5]) * f64::from(nn[1])
                                + f64::from(c_mat.m[8]) * f64::from(nn[2]))
                                as f32,
                        ];
                        if vec3_out_of_box(wp, 10_000.0) || vec3_out_of_box(nn, 2.0) {
                            host.on_fatal(
                                "Box_PointContacts: contact point or normal out of bounds",
                            );
                        }
                        wq.point = v3(wp);
                        wq.normal = v3(wn);
                        wq.hit_mover = Some(if sign > 0 { o_id } else { b_id });
                        wq.hit_node = if sign > 0 { o_host_node } else { b_host_node };
                        hit_res = Some(wq);
                    } else if o_type == 2 {
                        if self.collision_patches() {
                            hit_res = self.body_segment_contact_patched(p, q, o_id, BX_SEG_EPS);
                        } else if let Some(mut seg_hit) =
                            self.body_segment_contact(p, q, o_id, BX_SEG_EPS)
                        {
                            seg_hit.dir = if o_model_node.is_null() && o_host_node.is_null() {
                                Vec3::ZERO
                            } else {
                                lq
                            };
                            hit_res = Some(seg_hit);
                        }
                    }
                }
            }

            let Some(wq) = hit_res else {
                continue;
            };
            count += 1;
            let sg = f64::from(sign);
            let np = arr3(wq.point);
            let nn = arr3(wq.normal);
            let signed_normal = [
                (sg * f64::from(nn[0])) as f32,
                (sg * f64::from(nn[1])) as f32,
                (sg * f64::from(nn[2])) as f32,
            ];
            let pt_idx = one_based_r - 1;
            let (hit_mover, hit_node) = if sign > 0 {
                if let Some(mb) = self.get_mut(b_id)
                    && pt_idx < 20
                {
                    let fl = mb.contact_flags_a[pt_idx] | 2;
                    mb.contact_flags_a[pt_idx] = fl;
                    mb.contact_flags_b[pt_idx] = fl;
                    mb.contacts[pt_idx] = wq;
                }
                (wq.hit_mover.or(Some(o_id)), wq.hit_node)
            } else {
                (Some(b_id), b_host_node)
            };

            let e = arr3(wq.dir);
            let ax = f64::from(e[0]) - f64::from(p[0]);
            let ay = f64::from(e[1]) - f64::from(p[1]);
            let az = f64::from(e[2]) - f64::from(p[2]);
            let h = [
                (f64::from(np[0]) - f64::from(p[0])) as f32,
                (f64::from(np[1]) - f64::from(p[1])) as f32,
                (f64::from(np[2]) - f64::from(p[2])) as f32,
            ];
            let gx = f64::from(np[0]) - f64::from(q[0]);
            let gy = f64::from(np[1]) - f64::from(q[1]);
            let gz = (f64::from(np[2]) - f64::from(q[2])) as f32;
            let depth = (gx * f64::from(nn[0])
                + (f64::from(gz) * f64::from(nn[2]) + gy * f64::from(nn[1])))
                as f32;
            let la = (ax * ax + ay * ay + az * az) as f32;
            let lh = f64::from(h[0]) * f64::from(h[0])
                + f64::from(h[1]) * f64::from(h[1])
                + f64::from(h[2]) * f64::from(h[2]);
            let mut share = 0.0_f32;
            if !lt_or_unordered(f64::from(la), BX_EPS_LA) {
                let t = lh.sqrt() - BX_BACKOFF;
                share = if t > 0.0 {
                    (t / f64::from(la).sqrt()) as f32
                } else {
                    0.0
                };
            }
            out.push(
                ContactSample {
                    point: np,
                    normal: signed_normal,
                    share,
                    depth,
                    flag: sign,
                    point_idx: pt_idx as i32,
                },
                hit_mover,
                hit_node,
                wq.material,
                Mat3x4::IDENTITY,
            );
        }
        count
    }

    /// Mirrors `Item_PointContact` (`moving_items.cpp:1776-1816`).
    pub fn item_point_contact<H: SceneHost>(
        &self,
        from: [f32; 3],
        to: [f32; 3],
        out: &mut ContactSet,
        b_id: MoverId,
        host: &mut H,
    ) -> usize {
        let Some(b) = self.get(b_id) else {
            return 0;
        };
        let kind = b.item.body_type_392;
        let (hit, pt, nrm, end_pt) = if kind != 1 && !(kind == 2 && b.move_mode == 3) {
            let wm = b.active_matrix();
            let center = pb_through(&wm, b.item.probe_3448);
            if let Some((hp, hn)) =
                shape_sweep_sphere_outside(center, b.item.radius_3284, 0, v3(from), v3(to), 0.0)
            {
                (true, arr3(hp), arr3(hn), [0.0; 3])
            } else {
                (false, [0.0; 3], AXIS_UP, [0.0; 3])
            }
        } else if let Some(wq) = host.query_scene(
            SceneQueryKind::BodySharpPoint,
            None,
            b.item.host_node,
            v3(from),
            v3(to),
            0.0,
        ) {
            (
                (wq.raw_flags & 1) != 0,
                arr3(wq.point),
                arr3(wq.normal),
                arr3(wq.dir),
            )
        } else {
            (false, [0.0; 3], AXIS_UP, to)
        };
        if out.len() >= CONTACT_SET_LIMIT {
            host.on_fatal("try_SharpPoint_col_Node_arr(): arr.cnt>=ARRCNT-1");
            return 0;
        }
        let rec = record_contact(i32::from(hit), false, 1, 0.0, from, to, pt, nrm, end_pt);
        if !rec.recorded {
            return 0;
        }
        out.push(
            ContactSample {
                point: rec.point,
                normal: rec.normal,
                share: rec.share,
                depth: rec.depth,
                flag: rec.flag,
                point_idx: 0,
            },
            None,
            HostNodeHandle::NULL,
            None,
            Mat3x4::IDENTITY,
        );
        1
    }

    /// Mirrors `Item_SphereContact` (`moving_items.cpp:1826-1866`).
    #[allow(clippy::too_many_arguments)]
    pub fn item_sphere_contact<H: SceneHost>(
        &self,
        from: [f32; 3],
        to: [f32; 3],
        rad: f32,
        out: &mut ContactSet,
        b_id: MoverId,
        sign: i32,
        host: &mut H,
    ) -> usize {
        let Some(b) = self.get(b_id) else {
            return 0;
        };
        let kind = b.item.body_type_392;
        let (hit, pt, nrm, end_pt) = if kind != 1 && !(kind == 2 && b.move_mode == 3) {
            let wm = b.active_matrix();
            let center = pb_through(&wm, b.item.probe_3448);
            if let Some((hp, hn)) =
                shape_sweep_sphere_outside(center, b.item.radius_3284, 2, v3(from), v3(to), rad)
            {
                (true, arr3(hp), arr3(hn), [0.0; 3])
            } else {
                (false, [0.0; 3], AXIS_UP, [0.0; 3])
            }
        } else if let Some(wq) = host.query_scene(
            SceneQueryKind::BodySharpSphere,
            None,
            b.item.host_node,
            v3(from),
            v3(to),
            rad,
        ) {
            (
                (wq.raw_flags & 1) != 0,
                arr3(wq.point),
                arr3(wq.normal),
                arr3(wq.dir),
            )
        } else {
            (false, [0.0; 3], AXIS_UP, to)
        };
        if out.len() >= CONTACT_SET_LIMIT {
            host.on_fatal("try_SharpSphere_col_Node_arr(): arr.cnt>=ARRCNT-1");
            return 0;
        }
        let rec = record_contact(i32::from(hit), true, sign, rad, from, to, pt, nrm, end_pt);
        if !rec.recorded {
            return 0;
        }
        out.push(
            ContactSample {
                point: rec.point,
                normal: rec.normal,
                share: rec.share,
                depth: rec.depth,
                flag: rec.flag,
                point_idx: 0,
            },
            None,
            HostNodeHandle::NULL,
            None,
            Mat3x4::IDENTITY,
        );
        1
    }

    /// Mirrors `Body_NeighbourContacts` (`moving_bodies.cpp:1285-1326`):
    /// preserves retail `break` on `slot_dist_sq[i] > d*d` and `i == 0` transform setup.
    pub fn body_neighbour_contacts<H: SceneHost>(
        &mut self,
        b_id: MoverId,
        m: &Mat3x4,
        out: &mut ContactSet,
        host: &mut H,
    ) -> usize {
        let Some((slots, dist_sq, b_saved_vel, b_rad, b_m2)) = self.get(b_id).map(|b| {
            (
                b.item.contact_slots,
                b.item.slot_dist_sq,
                b.item.saved_vel_3300,
                b.item.radius_3272,
                b.active_inv_matrix(),
            )
        }) else {
            return 0;
        };
        let patches = self.collision_patches();
        let dt = host.frame_time() as f32;
        let mut c_mat = Mat3x4::IDENTITY;
        let mut c_mat_ready = false;
        let mut total = 0usize;
        for i in 0..6 {
            let Some(o_id) = slots[i] else {
                if patches {
                    continue;
                }
                break;
            };
            let Some((o_saved_vel, o_rad, o_type, o_m1, o_host_node)) = self.get(o_id).map(|o| {
                (
                    o.item.saved_vel_3300,
                    o.item.radius_3272,
                    o.item.body_type_392,
                    o.active_matrix(),
                    o.item.host_node,
                )
            }) else {
                if patches {
                    continue;
                }
                break;
            };
            let d = ((f64::from(o_saved_vel[2]) - f64::from(b_saved_vel[2])).abs()
                + (f64::from(o_saved_vel[1]) - f64::from(b_saved_vel[1])).abs()
                + (f64::from(o_saved_vel[0]) - f64::from(b_saved_vel[0])).abs())
                * f64::from(dt)
                + f64::from(o_rad)
                + f64::from(b_rad);
            if f64::from(dist_sq[i]) > d * d {
                // Deviation DEV-052: a nearby small car or prop can fail the radius test while
                // a slightly farther large oncoming bus/tractor (larger `o_rad` & closing speed)
                // is already within reach; continue scanning remaining neighbour slots.
                if patches {
                    continue;
                }
                break;
            }
            if o_type == 1 || o_type == 2 {
                if (!patches && i == 0) || (patches && !c_mat_ready) {
                    let b_rel = b_m2.mul_mat(m);
                    c_mat = b_rel.inverse();
                    c_mat_ready = true;
                }
                let r_mat = o_m1.mul_mat(&c_mat);
                let first = out.len();
                if o_type == 2 {
                    total += self.box_point_contacts(o_id, &r_mat, out, b_id, -1, host);
                } else {
                    let from_o = [o_m1.m[9], o_m1.m[10], o_m1.m[11]];
                    let to_o = [r_mat.m[9], r_mat.m[10], r_mat.m[11]];
                    let k = self.item_sphere_contact(from_o, to_o, o_rad, out, b_id, -1, host);
                    if k > 0 {
                        total += k;
                        if let Some(last) = out.len().checked_sub(1) {
                            out.hit_movers[last] = Some(o_id);
                            out.hit_nodes[last] = o_host_node;
                        }
                    }
                }
                let end = out.len();
                for slot in &mut out.rel_mats[first..end] {
                    *slot = c_mat;
                }
            }
            total += self.box_point_contacts(b_id, m, out, o_id, 1, host);
        }
        total
    }

    /// Mirrors `Item_OnMessage` (`moving_items.cpp:755-807`), handling road signs (`1,2,4,5,6`)
    /// and gas-pump / race-gate pass checks (`k == 3`, `|v452| >= 5.0` -> `host.on_gate_passed`).
    pub fn item_on_message<H: SceneHost>(
        &mut self,
        id: MoverId,
        msg: &SharpPointMessage,
        node: HostNodeHandle,
        list_obj: HostNodeHandle,
        hit_point: [f32; 3],
        host: &mut H,
    ) -> i32 {
        self.item_on_message_inner(id, msg, node, list_obj, hit_point, None, host)
    }

    #[allow(clippy::too_many_arguments)]
    fn item_on_message_inner<H: SceneHost>(
        &mut self,
        id: MoverId,
        msg: &SharpPointMessage,
        node: HostNodeHandle,
        list_obj: HostNodeHandle,
        hit_point: [f32; 3],
        pump_impact_ok: Option<bool>,
        host: &mut H,
    ) -> i32 {
        const GATE_MIN_SPEED: f32 = f32::from_bits(0x40a0_0000); // 5.0f

        if msg.msg != 2 {
            return 0;
        }
        let kind = msg.kind;
        if let Some(b) = self.get_mut(id) {
            b.item.i1208 = kind;
        } else {
            return 0;
        }
        match kind {
            1 | 4 | 5 | 6 => {
                if !node.is_null()
                    && let Some(b) = self.get_mut(id)
                {
                    b.item.sign_frame = node;
                    b.item.sign_obj = list_obj;
                    b.item.hit_pt_1220 = hit_point;
                    if kind == 5 {
                        b.item.sign_extra_id_1232 = msg.value_word as i32;
                    } else if kind == 6 {
                        b.item.sign_extra_names_1232 = msg.text_pair.clone();
                    }
                }
            }
            2 => {
                if let Some(b) = self.get_mut(id) {
                    b.item.sign_obj = msg.target_handle;
                }
            }
            3 => {
                let (saved_vel, room, pos536) = match self.get(id) {
                    Some(b) => (b.item.saved_vel_452, b.item.room, b.pos536()),
                    None => return 0,
                };
                let trigger_ok = pump_impact_ok.unwrap_or_else(|| {
                    !lt_or_unordered(v3(saved_vel).length(), f64::from(GATE_MIN_SPEED))
                });
                if trigger_ok {
                    let gate_slot = (msg.value_word & 0xFFFF) as i32;
                    if gate_slot > 2 {
                        host.on_fatal(&format!("Item_OnMessage: invalid gate slot {gate_slot}"));
                    } else if host.on_gate_passed(room, v3(pos536), gate_slot)
                        && let Some(b) = self.get_mut(id)
                    {
                        b.item.gate_bonus_hits = b.item.gate_bonus_hits.saturating_add(1);
                    }
                }
            }
            _ => {
                if let Some(b) = self.get_mut(id) {
                    b.item.i1208 = 0;
                }
                return 0;
            }
        }
        let now = host.game_time() as f32;
        if let Some(b) = self.get_mut(id) {
            b.item.flags_892 |= 4;
            b.item.last_contact_904 = now;
        }
        1
    }

    /// Mirrors `Item_PointContacts` (`moving_items.cpp:1501-1565`).
    pub fn item_point_contacts<H: SceneHost>(
        &mut self,
        id: MoverId,
        m: &Mat3x4,
        out: &mut ContactSet,
        host: &mut H,
    ) -> i32 {
        const IP_MARGIN: f32 = f32::from_bits(0x4000_0000); // 2.0f

        let Some((room, c, speed_3460, rad_3272, m1, m2, saved_vel_452, box_bounds)) =
            self.get(id).map(|b| {
                (
                    b.item.room,
                    b.item.center_3436,
                    b.item.speed_3460,
                    b.item.radius_3272,
                    b.active_matrix(),
                    b.active_inv_matrix(),
                    b.item.saved_vel_452,
                    b.box_bounds,
                )
            })
        else {
            return 0;
        };
        let dt = host.frame_time();
        let center = pb_through(m, c);
        let r = (dt * f64::from(speed_3460) + f64::from(rad_3272) + f64::from(IP_MARGIN)) as f32;
        let groups = host.query_sharp_points(room, center, r);
        if groups.is_empty() {
            return 0;
        }
        let mm = m2.mul_mat(m);
        let inv = mm.inverse();
        let r2 = f64::from(r) * f64::from(r);
        let mut total = 0i32;
        let mut msg_hits = 0i32;
        for grp in &groups {
            let w = if grp.node.is_null() {
                Mat3x4::IDENTITY
            } else {
                grp.node_world_mat
            };
            for &lp in &grp.local_points {
                let y = f64::from(w.m[1]) * f64::from(lp.x)
                    + f64::from(w.m[7]) * f64::from(lp.z)
                    + f64::from(w.m[4]) * f64::from(lp.y)
                    + f64::from(w.m[10]);
                let z = f64::from(w.m[2]) * f64::from(lp.x)
                    + f64::from(w.m[8]) * f64::from(lp.z)
                    + f64::from(w.m[5]) * f64::from(lp.y)
                    + f64::from(w.m[11]);
                let wp = [
                    (f64::from(w.m[0]) * f64::from(lp.x)
                        + f64::from(w.m[6]) * f64::from(lp.z)
                        + f64::from(w.m[3]) * f64::from(lp.y)
                        + f64::from(w.m[9])) as f32,
                    y as f32,
                    z as f32,
                ];
                let dx = (f64::from(wp[0]) - f64::from(m1.m[9])) as f32;
                let dy = (y - f64::from(m1.m[10])) as f32;
                let dz = z - f64::from(m1.m[11]);
                let d2 = f64::from(dx) * f64::from(dx)
                    + f64::from(dy) * f64::from(dy)
                    + dz * dz
                    + grp.radius * grp.radius;
                #[allow(clippy::neg_cmp_op_on_partial_ord)]
                if !(d2 <= r2) {
                    continue;
                }
                let l = [
                    (f64::from(inv.m[3]) * y
                        + f64::from(inv.m[6]) * z
                        + f64::from(inv.m[0]) * f64::from(wp[0])
                        + f64::from(inv.m[9])) as f32,
                    (f64::from(inv.m[1]) * f64::from(wp[0])
                        + f64::from(inv.m[4]) * y
                        + f64::from(inv.m[7]) * z
                        + f64::from(inv.m[10])) as f32,
                    (f64::from(inv.m[2]) * f64::from(wp[0])
                        + f64::from(inv.m[5]) * y
                        + f64::from(inv.m[8]) * z
                        + f64::from(inv.m[11])) as f32,
                ];
                let h = if grp.is_sphere {
                    self.item_sphere_contact(wp, l, grp.radius as f32, out, id, 1, host)
                } else {
                    self.item_point_contact(wp, l, out, id, host)
                };
                if h > 0 {
                    if let Some(ref msg) = grp.message {
                        let (hit_pt, hit_nrm) = out
                            .samples
                            .last()
                            .map_or((wp, [0.0; 3]), |s| (s.point, s.normal));
                        // Deviation DEV-053: require a genuine structural impact into the fuel
                        // pump (inward normal speed >= 5 m/s, impact angle <= ~45 deg, and pump
                        // center within the vehicle's cross-section) identically for player and AI
                        // so close parallel passes on tight roads do not detonate gas stations.
                        let pump_impact_ok = (msg.msg == 2 && msg.kind == 3).then(|| {
                            is_real_pump_impact(saved_vel_452, hit_nrm, wp, &m2, box_bounds)
                        });
                        msg_hits += self.item_on_message_inner(
                            id,
                            msg,
                            grp.node,
                            grp.list_obj,
                            hit_pt,
                            pump_impact_ok,
                            host,
                        );
                    } else if let Some(b) = self.get_mut(id) {
                        b.item.step_flags_3464 |= 4;
                    }
                }
                total += h as i32;
            }
        }
        if msg_hits != 0 { -total } else { total }
    }

    /// Mirrors `Item_NeighbourContact` (`moving_items.cpp:696-739`).
    pub fn item_neighbour_contact<H: SceneHost>(
        &self,
        b_id: MoverId,
        from: &mut [f32; 3],
        to: &mut [f32; 3],
        m: &Mat3x4,
        host: &mut H,
    ) -> Option<SceneQueryHit> {
        let b = self.get(b_id)?;
        let dt = host.frame_time() as f32;
        let b_m1 = b.active_matrix();
        for i in 0..6 {
            let o_id = b.item.contact_slots[i]?;
            let o = self.get(o_id)?;
            let d = ((f64::from(o.item.saved_vel_3300[0]) - f64::from(b.item.saved_vel_3300[0]))
                .abs()
                + (f64::from(o.item.saved_vel_3300[1]) - f64::from(b.item.saved_vel_3300[1]))
                    .abs()
                + (f64::from(o.item.saved_vel_3300[2]) - f64::from(b.item.saved_vel_3300[2]))
                    .abs())
                * f64::from(dt)
                + f64::from(o.item.radius_3272)
                + f64::from(b.item.radius_3272);
            if d * d < f64::from(b.item.slot_dist_sq[i]) {
                continue;
            }
            if o.item.body_type_392 == 2 && o.move_mode == 2 {
                let o_m1 = o.active_matrix();
                let center = Vec3::new(o_m1.m[9], o_m1.m[10], o_m1.m[11]);
                let p = Vec3::new(b_m1.m[9], b_m1.m[10], b_m1.m[11]);
                let q = Vec3::new(m.m[9], m.m[10], m.m[11]);
                *from = arr3(p);
                *to = arr3(q);
                if !q.nearly_equal(p)
                    && let Some((hp, hn)) = shape_sweep_sphere_outside(
                        center,
                        o.item.radius_3272,
                        2,
                        p,
                        q,
                        b.item.radius_3280,
                    )
                {
                    return Some(SceneQueryHit {
                        point: hp,
                        normal: hn,
                        hit_mover: Some(o_id),
                        hit_node: o.item.host_node,
                        raw_flags: 1,
                        ..SceneQueryHit::default()
                    });
                }
            } else if let Some(mut wq) = host.query_scene(
                SceneQueryKind::NeighbourQuery,
                None,
                o.item.host_node,
                v3(*from),
                v3(*to),
                b.item.radius_3280,
            ) && (wq.raw_flags & 1) != 0
            {
                if wq.hit_mover.is_none() {
                    wq.hit_mover = Some(o_id);
                }
                return Some(wq);
            }
        }
        None
    }

    /// Mirrors `Item_MoveFraction` (`moving_items.cpp:1347-1358`).
    pub fn item_move_fraction_query<H: SceneHost>(
        &self,
        id: MoverId,
        target_mat: &Mat3x4,
        scale: &mut f32,
        dist: &mut f32,
        host: &mut H,
    ) -> Option<(i32, SceneQueryHit)> {
        let b = self.get(id)?;
        let m = b.active_matrix();
        let p = [m.m[9], m.m[10], m.m[11]];
        let q = [target_mat.m[9], target_mat.m[10], target_mat.m[11]];
        let hit = host.query_scene(
            SceneQueryKind::ObstacleRay,
            Some(id),
            b.item.room,
            v3(p),
            v3(q),
            0.0,
        )?;
        if (hit.raw_flags & 1) == 0 {
            return None;
        }
        let res = item_move_fraction(p, q, arr3(hit.point), arr3(hit.normal), *scale);
        *scale = res.new_scale;
        *dist = res.dist;
        Some((res.status, hit))
    }

    /// Mirrors `Item_BodyContact` (`moving_items.cpp:1394-1484`).
    pub fn item_body_contact_query<H: SceneHost>(
        &mut self,
        id: MoverId,
        m: &Mat3x4,
        scale: &mut f32,
        depth: &mut f32,
        flags: u32,
        host: &mut H,
    ) -> Option<(i32, SceneQueryHit)> {
        const IC_EPS: f64 = f64::from_bits(0x3eb0_c6f7_a0b5_ed8d);

        let (body_type, room, mi, probe, r_3272, r_3276, r_3280, r_3284) = {
            let b = self.get(id)?;
            if b.item.body_type_392 != 1 && b.item.body_type_392 != 2 {
                return None;
            }
            (
                b.item.body_type_392,
                b.item.room,
                b.active_matrix(),
                b.item.probe_3448,
                b.item.radius_3272,
                b.item.radius_3276,
                b.item.radius_3280,
                b.item.radius_3284,
            )
        };
        let _ = body_type;
        let mut a = arr3(pb_through(&mi, probe));
        let mut b_pt = arr3(pb_through(m, probe));
        let d = [
            (f64::from(b_pt[0]) - f64::from(a[0])) as f32,
            (f64::from(b_pt[1]) - f64::from(a[1])) as f32,
            (f64::from(b_pt[2]) - f64::from(a[2])) as f32,
        ];
        let origin = Vec3::new(mi.m[9], mi.m[10], mi.m[11]);
        let hit_room = match host.query_room_transition(room, origin, v3(a)) {
            Some(r) if !r.is_null() => r,
            _ => {
                host.on_queue_post_event_mover(id, 1);
                room
            }
        };

        let ic_off = |q_pt: [f32; 3], q_nrm: [f32; 3], rad: f64, ref_pt: [f32; 3]| -> [f32; 3] {
            let tx = (rad * f64::from(q_nrm[0])) as f32;
            let ty = (rad * f64::from(q_nrm[1])) as f32;
            let tz = (rad * f64::from(q_nrm[2])) as f32;
            let ux = (f64::from(tx) + f64::from(q_pt[0])) as f32;
            let uy = (f64::from(ty) + f64::from(q_pt[1])) as f32;
            let uz = (f64::from(tz) + f64::from(q_pt[2])) as f32;
            [
                (f64::from(ux) - f64::from(ref_pt[0])) as f32,
                (f64::from(uy) - f64::from(ref_pt[1])) as f32,
                (f64::from(uz) - f64::from(ref_pt[2])) as f32,
            ]
        };

        let (kind, hit, v) = if let Some(wq) = host
            .query_scene(
                SceneQueryKind::GroundRay,
                Some(id),
                hit_room,
                v3(a),
                v3(b_pt),
                r_3276,
            )
            .filter(|h| (h.raw_flags & 1) != 0)
        {
            let t = ic_off(arr3(wq.point), arr3(wq.normal), f64::from(r_3276), b_pt);
            *depth = (f64::from(t[0]) * f64::from(wq.normal.x)
                + f64::from(t[1]) * f64::from(wq.normal.y)
                + f64::from(t[2]) * f64::from(wq.normal.z)) as f32;
            let vv = ic_off(arr3(wq.point), arr3(wq.normal), f64::from(r_3276), a);
            (1, wq, vv)
        } else if let Some(wq) = self.item_neighbour_contact(id, &mut a, &mut b_pt, m, host) {
            let t = ic_off(arr3(wq.point), arr3(wq.normal), f64::from(r_3280), b_pt);
            *depth = (f64::from(wq.normal.y) * f64::from(t[1])
                + f64::from(wq.normal.z) * f64::from(t[2])
                + f64::from(t[0]) * f64::from(wq.normal.x)) as f32;
            let vv = ic_off(arr3(wq.point), arr3(wq.normal), f64::from(r_3280), a);
            (2, wq, vv)
        } else if let Some(wq) = host
            .query_scene(
                SceneQueryKind::ObstacleRay,
                Some(id),
                hit_room,
                v3(a),
                v3(b_pt),
                r_3284,
            )
            .filter(|h| (h.raw_flags & 1) != 0)
        {
            let t = ic_off(arr3(wq.point), arr3(wq.normal), f64::from(r_3284), b_pt);
            *depth = (f64::from(wq.normal.y) * f64::from(t[1])
                + f64::from(wq.normal.z) * f64::from(t[2])
                + f64::from(wq.normal.x) * f64::from(t[0])) as f32;
            let vv = ic_off(arr3(wq.point), arr3(wq.normal), f64::from(r_3284), a);
            (3, wq, vv)
        } else {
            if (flags & 64) != 0 {
                return None;
            }
            let mut tr = ContactSet::new();
            let r = self.item_point_contacts(id, m, &mut tr, host);
            if r == 0 {
                return None;
            }
            let mut out_q = SceneQueryHit::default();
            let mut vv = [0.0_f32; 3];
            for s in &tr.samples {
                if s.flag == 0 {
                    continue;
                }
                *depth = s.depth;
                vv = ic_off(s.point, s.normal, f64::from(r_3272), a);
                out_q.hit_mover = None;
                out_q.hit_node = HostNodeHandle::NULL;
                out_q.point = v3(s.point);
                out_q.normal = v3(s.normal);
                out_q.raw_flags = 1;
            }
            (4, out_q, vv)
        };

        let d2 = (f64::from(d[0]) * f64::from(d[0])
            + f64::from(d[1]) * f64::from(d[1])
            + f64::from(d[2]) * f64::from(d[2])) as f32;
        let m2x = f64::from(v[0]) * f64::from(v[0])
            + f64::from(v[1]) * f64::from(v[1])
            + f64::from(v[2]) * f64::from(v[2]);
        let m2 = m2x as f32;
        if m2x < IC_EPS || f64::from(d2) < IC_EPS {
            *scale = 0.0;
            return Some((kind, hit));
        }
        let mut t = f64::from(m2) / f64::from(d2);
        if t > 1.0 {
            t = 1.0;
        }
        *scale = (t.sqrt() * f64::from(*scale)) as f32;
        Some((kind, hit))
    }

    /// Mirrors full `Body_NearestContact` (`moving_bodies.cpp:1436-1476`), sweeping ground,
    /// neighbours, and sharp points, then selecting the nearest contact via `body_nearest_contact_select`.
    pub fn nearest_contact_full<H: SceneHost>(
        &mut self,
        id: MoverId,
        m: &Mat3x4,
        scale: &mut f32,
        value: &mut f32,
        flags: u32,
        host: &mut H,
    ) -> Option<(u32, SceneQueryHit)> {
        let mut cs = ContactSet::new();
        let ground = self.sweep_points(id, m, &mut cs, flags, host);
        let nb = self.body_neighbour_contacts(id, m, &mut cs, host);
        let other = self.item_point_contacts(id, m, &mut cs, host);
        if ground == 0 && nb == 0 && other == 0 {
            return None;
        }
        let (mode_3588, first_vals) = {
            let b = self.get(id)?;
            (b.contact_mode_3588, b.first_vals.clone())
        };
        let res = body_nearest_contact_select(
            &cs.samples,
            *scale,
            mode_3588,
            &first_vals,
            ground != 0,
            nb != 0,
            other != 0,
        )?;
        *scale = res.new_scale;
        *value = res.value;
        let best = res.best_idx;
        let mut out_q = SceneQueryHit {
            point: v3(res.point),
            normal: v3(res.normal),
            hit_mover: cs.hit_movers.get(best).copied().flatten(),
            hit_node: cs
                .hit_nodes
                .get(best)
                .copied()
                .unwrap_or(HostNodeHandle::NULL),
            material: cs.materials.get(best).copied().flatten(),
            raw_flags: res.flags as u32,
            ..SceneQueryHit::default()
        };
        if cs.samples.get(best).is_some_and(|s| s.flag == -1)
            && let Some(&rm) = cs.rel_mats.get(best)
        {
            out_q.rel_mat = rm;
        }
        Some((res.flags as u32, out_q))
    }

    /// Mirrors `Movite_585d30` (`moving_items.cpp:362-369`, `PlainItem`/`SceneryEvent` slot 17).
    pub fn movite_585d30<H: SceneHost>(
        &mut self,
        id: MoverId,
        m: &Mat3x4,
        scale: &mut f32,
        value: &mut f32,
        flags: u32,
        host: &mut H,
    ) -> Option<(u32, SceneQueryHit)> {
        let k = self.get(id)?.item.body_type_392;
        if k == 1 && (flags & 4) != 0 {
            let (code, hit) = self.item_move_fraction_query(id, m, scale, value, host)?;
            return Some((code as u32, hit));
        }
        if k == 1 || (k == 2 && (flags & 2) != 0) {
            let (code, hit) = self.item_body_contact_query(id, m, scale, value, flags, host)?;
            return Some((code as u32, hit));
        }
        None
    }

    /// Mirrors `Body_Collide` (`moving_bodies.cpp:1399-1422`, `MovingBody+` slot 17).
    pub fn body_collide<H: SceneHost>(
        &mut self,
        id: MoverId,
        m: &Mat3x4,
        scale: &mut f32,
        value: &mut f32,
        flags: u32,
        host: &mut H,
    ) -> Option<(u32, SceneQueryHit)> {
        if (flags & 4) != 0 {
            let (code, hit) = self.item_move_fraction_query(id, m, scale, value, host)?;
            return Some((code as u32, hit));
        }
        if (flags & 2) != 0 {
            let (code, hit) = self.item_body_contact_query(id, m, scale, value, flags, host)?;
            return Some((code as u32, hit));
        }
        let res = self.nearest_contact_full(id, m, scale, value, flags, host);
        if res.is_some() {
            self.activate_all_points(id);
        }
        res
    }

    /// Dispatches slot 17 (`Movite_585d30` vs `Body_Collide`) by `MoverKind`.
    pub fn dispatch_collide<H: SceneHost>(
        &mut self,
        id: MoverId,
        m: &Mat3x4,
        scale: &mut f32,
        value: &mut f32,
        flags: u32,
        host: &mut H,
    ) -> Option<(u32, SceneQueryHit)> {
        let kind = self.get(id)?.kind;
        if matches!(kind, MoverKind::PlainItem | MoverKind::SceneryEvent) {
            self.movite_585d30(id, m, scale, value, flags, host)
        } else {
            self.body_collide(id, m, scale, value, flags, host)
        }
    }

    /// Mirrors `Item_ResetFlags` (`moving_items.cpp:308-314`, `PlainItem` slot 21).
    pub fn item_reset_flags(&mut self, id: MoverId) -> bool {
        let Some(b) = self.get_mut(id) else {
            return false;
        };
        let f = b.item.flags_892;
        b.item.step_flags_3464 = 0;
        b.item.flags_896 = f as i32;
        b.item.flags_892 = f & !5;
        true
    }

    /// Mirrors `Movite_586180` (`moving_items.cpp:338-343`): wakes item once (`state_1200`) and posts event 1.
    pub fn movite_586180<H: SceneHost>(&mut self, id: MoverId, host: &mut H) {
        let Some(b) = self.get_mut(id) else {
            return;
        };
        if b.item.state_1200 != 0 {
            return;
        }
        b.item.state_1200 = 1;
        host.on_queue_post_event_mover(id, 1);
    }

    /// Mirrors `MovingItem_Place` (vcall 27, `moving_items.cpp:633-654`) for `PlainItem` / `SceneryEvent`:
    /// lifts `mat1696` translation via `body_reset_points_lift(2, ...)` when `hist_idx_1432 > 0`,
    /// resets contact/sign state, checks `15000.0` bounds, and runs `dispatch_collide`.
    pub fn plain_item_place<H: SceneHost>(&mut self, id: MoverId, flags: u32, host: &mut H) {
        let pos_check = {
            let Some(b) = self.get_mut(id) else {
                return;
            };
            if b.item.hist_idx_1432 > 0 {
                let lift = body_reset_points_lift(
                    2,
                    b.item.v1996,
                    b.item.v2008,
                    arr3(b.item.q1464.point),
                    arr3(b.item.q1464.normal),
                    0.0,
                    0.0,
                    b.item.radius_3284,
                );
                if lift.updated {
                    b.item.mat1696.m[9] = lift.lifted_pos[0];
                    b.item.mat1696.m[10] = lift.lifted_pos[1];
                    b.item.mat1696.m[11] = lift.lifted_pos[2];
                }
            }
            b.item.knocked_1692 = false;
            b.item.i1208 = 0;
            b.item.step_k_1456 = 1.0;
            b.item.sign_obj = HostNodeHandle::NULL;
            b.item.sign_frame = HostNodeHandle::NULL;
            b.item.hit_pt_1220 = [0.0; 3];
            b.item.sign_extra_id_1232 = 0;
            b.item.sign_extra_names_1232 = (String::new(), String::new());
            [
                b.item.mat1696.m[9],
                b.item.mat1696.m[10],
                b.item.mat1696.m[11],
            ]
        };
        if check_point_xy_out_of_box(pos_check, 15_000.0) {
            host.on_fatal("MovingItem_Place: position out of bounds");
        }
        let m1696 = self.get(id).map_or(Mat3x4::IDENTITY, |b| b.item.mat1696);
        let mut k_scale = 1.0_f32;
        let mut depth = 0.0_f32;
        if let Some((hit_flags, hit_q)) =
            self.dispatch_collide(id, &m1696, &mut k_scale, &mut depth, flags, host)
        {
            if let Some(b) = self.get_mut(id) {
                b.item.hit_flags_1672 = hit_flags;
                b.item.step_k_1456 = k_scale;
                b.item.q1464 = hit_q;
            }
        } else if let Some(b) = self.get_mut(id) {
            b.item.hit_flags_1672 = 0;
        }
    }

    /// Mirrors `Movite_RunSteps` (`moving_items.cpp:375-395`) with vcall 41 (`on_hit`) dispatch:
    /// outer flight substep loop (`start_flight` -> per-leg `step_start`, `step_frame(1.0)`,
    /// `plain_item_place` / `reset_points` + collide check, `Item582920_HasLink` on zero-hit or
    /// `step_moving_item` + `step_end` + `on_hit` + `movite_step` -> `end_leg`).
    pub fn run_steps_with_hit<H: SceneHost>(
        &mut self,
        id: MoverId,
        flags: u32,
        host: &mut H,
        on_hit: &mut dyn FnMut(&mut Self, MoverId, Vec3, Vec3, &mut H),
    ) -> bool {
        let mut done = false;
        if self.start_flight(id, flags, host) {
            loop {
                self.step_start(id);
                self.step_frame(id, 1.0, host);
                let kind = self.get(id).map_or(MoverKind::PlainItem, |b| b.kind);
                if matches!(kind, MoverKind::PlainItem | MoverKind::SceneryEvent) {
                    self.plain_item_place(id, flags, host);
                } else {
                    self.reset_points(id, flags, host);
                }

                let hit_flags = self.get(id).map_or(0, |b| b.item.hit_flags_1672);
                let keep_going = if hit_flags == 0 {
                    // Retail vcall 28 (`Item582920_HasLink`): `*st = (i1432 != 0)` without mutating `mat1792`.
                    done = self.get(id).is_some_and(|b| b.item.hist_idx_1432 != 0);
                    false
                } else {
                    let k = self.get(id).map_or(1.0, |b| b.item.step_k_1456);
                    self.step_moving_item_with_hit(id, flags as i32, k, host, on_hit);
                    if let Some((pt, imp)) = self.step_end(id, flags) {
                        on_hit(self, id, pt, imp, host);
                    }
                    self.movite_step(id)
                };
                if !keep_going {
                    break;
                }
            }
            // Retail `Item_EndLeg` preserves `*st` when `i1432 <= limit` and sets `*st = 1` when exceeded.
            done |= self.end_leg(id, host);
        }
        if let Some(b) = self.get_mut(id) {
            b.item.in_step_1440 = 0;
        }
        done
    }

    /// Mirrors `Movite_RunSteps` (`moving_items.cpp:375-395`), queueing `VehicleBody`
    /// hits in `pending_vehicle_hits` and dispatching scenery hits directly.
    pub fn run_steps<H: SceneHost>(&mut self, id: MoverId, flags: u32, host: &mut H) -> bool {
        self.run_steps_with_hit(id, flags, host, &mut Self::default_on_hit)
    }

    /// Mirrors `Item_Apply84` (`moving_items.cpp:321-333`) with custom vcall 41 (`on_hit`) dispatch:
    /// dispatches slot 21 (`Item_ResetFlags` vs `Body_Place`), runs `run_steps_with_hit` if placed,
    /// then either `set_position` (when `net_slave_372 != 0`) or slot 22 (`settle_moving_item` vs `settle_body`),
    /// and zeroes `delta_vel_476` / `delta_spin_488`.
    pub fn item_apply_84_with_hit<H: SceneHost>(
        &mut self,
        id: MoverId,
        _a: f32,
        flags_in: u32,
        host: &mut H,
        on_hit: &mut dyn FnMut(&mut Self, MoverId, Vec3, Vec3, &mut H),
    ) -> bool {
        let Some((kind, net_slave)) = self.get_mut(id).map(|b| {
            b.is_at_rest = false;
            (b.kind, b.item.net_slave_372)
        }) else {
            return false;
        };
        let mut flags = flags_in;
        let run_ok = if matches!(kind, MoverKind::PlainItem | MoverKind::SceneryEvent) {
            self.item_reset_flags(id)
        } else {
            self.body_place_step(id, &mut flags, host)
        };
        let res = if run_ok {
            self.run_steps_with_hit(id, flags, host, on_hit)
        } else {
            false
        };
        if net_slave != 0 {
            if let Some((room, mat)) = self.get(id).map(|b| (b.item.room, b.item.mat500)) {
                self.set_position_v35(id, room, &mat, host);
            }
        } else if matches!(kind, MoverKind::PlainItem | MoverKind::SceneryEvent) {
            self.settle_moving_item(id, host);
        } else {
            self.settle_body(id, host);
        }
        if let Some(b) = self.get_mut(id) {
            b.item.delta_vel_476 = [0.0; 3];
            b.item.delta_spin_488 = [0.0; 3];
        }
        res
    }

    /// Mirrors `Item_Apply84` (`moving_items.cpp:321-333`), queueing `VehicleBody`
    /// hits in `pending_vehicle_hits` and dispatching scenery hits directly.
    pub fn item_apply_84<H: SceneHost>(
        &mut self,
        id: MoverId,
        a: f32,
        flags_in: u32,
        host: &mut H,
    ) -> bool {
        self.item_apply_84_with_hit(id, a, flags_in, host, &mut Self::default_on_hit)
    }

    /// Mirrors `Item_AfterEvents` (`moving_items.cpp:949-993`):
    /// syncs slave frame `mat816` / `creation_ts_808` / `saved_vel_864` / `saved_spin_876` when
    /// `net_slave_372 != 0` and triggers pending `place_world` (`vcall 15`) if `flags_892 | flags_896 != 0`.
    pub fn item_after_events<H: SceneHost>(&mut self, id: MoverId, host: &mut H) {
        const RA_DIST_SQ: f64 = f64::from_bits(0x3f1a_36e2_eb1c_432d);

        let Some((net_slave, host_node, mat740, pos536, w812, w814, vel, local_spin)) =
            self.get(id).map(|b| {
                (
                    b.item.net_slave_372,
                    b.item.host_node,
                    b.item.mat740,
                    b.pos536(),
                    b.item.slave_seq_812,
                    b.item.frame_seq_814,
                    b.item.vel,
                    b.item.local_spin,
                )
            })
        else {
            return;
        };
        if net_slave == 0 {
            return;
        }
        let m = host.node_get_local_matrix(host_node);
        let w = mat740.mul_mat(&m);
        let dx = (f64::from(w.m[9]) - f64::from(pos536[0])) as f32;
        let dy = (f64::from(w.m[10]) - f64::from(pos536[1])) as f32;
        let dz = f64::from(w.m[11]) - f64::from(pos536[2]);
        let mv_time = host.main_view_time() as f32;
        if (w812 != w814
            || f64::from(dy) * f64::from(dy) + f64::from(dx) * f64::from(dx) + dz * dz > RA_DIST_SQ)
            && let Some(b) = self.get_mut(id)
        {
            b.item.slave_seq_812 = w814;
            b.item.mat816 = m;
            b.item.creation_ts_808 = mv_time;
            b.item.saved_vel_864 = vel;
            b.item.saved_spin_876 = local_spin;
        }
        self.set_velocity(id, vel, "after_events_vel", host);
        self.set_spin(id, local_spin, "after_events_spin", host);
        let pending = self
            .get(id)
            .is_some_and(|b| b.item.flags_892 != 0 || b.item.flags_896 != 0);
        if pending {
            if let Some(b) = self.get_mut(id) {
                b.item.frame_phase_3556 = 1;
            }
            self.place_world(id, host);
            if let Some(b) = self.get_mut(id) {
                b.item.flags_892 = 0;
            }
        }
    }

    /// Mirrors `Box_ReceiveHitSet` (`moving_items.cpp:1174-1209`, `vcall 42`).
    #[allow(clippy::too_many_arguments)]
    pub fn box_receive_hit_set<H: SceneHost>(
        &mut self,
        id: MoverId,
        contact_pt: [f32; 3],
        contact_nrm: [f32; 3],
        hitter: Option<MoverId>,
        dt: f32,
        vel_in: [f32; 3],
        spin_in: [f32; 3],
        host: &mut H,
    ) {
        let mut nv = vel_in;
        let woken = self.get(id).is_some_and(|b| b.item.state_1200 == 0);
        if woken {
            host.on_queue_post_event_mover(id, 1);
            if let Some(b) = self.get_mut(id) {
                b.item.state_1200 = 1;
            }
            let len = v3(vel_in).length() * HIT_WAKE_SCALE + HIT_WAKE_BIAS;
            for j in 0..3 {
                nv[j] += (f64::from(AXIS_UP[j]) * len) as f32;
            }
        }
        let now = host.game_time() as f32;
        if let Some(b) = self.get_mut(id) {
            b.item.settled_1192 = 0;
            b.item.flags_892 |= 2;
            b.item.last_contact_904 = now;
            b.item.q912.point = v3(contact_pt);
            b.item.q912.normal = Vec3::new(-contact_nrm[0], -contact_nrm[1], -contact_nrm[2]);
            b.item.q912.hit_mover = hitter;
        }
        self.set_velocity(id, nv, "Box_ReceiveHitSet_v", host);
        self.set_spin(id, spin_in, "Box_ReceiveHitSet_w", host);
        if let Some(b) = self.get_mut(id) {
            for i in 0..3 {
                b.item.frame_move_3148[i] = (f64::from(dt) * f64::from(b.item.vel[i])) as f32;
                b.item.frame_spin_3160[i] =
                    (f64::from(dt) * f64::from(b.item.local_spin[i])) as f32;
            }
        }
        self.item_apply_84(id, dt, 1, host);
        let now2 = host.game_time() as f32;
        if let Some(b) = self.get_mut(id) {
            b.item.last_body_contact_3144 = now2;
        }
    }

    /// Mirrors `Item_SendContact` (`moving_items.cpp:821-850`) with immediate vcall 41 (`on_hit`) dispatch:
    /// runs `receive_hit_with_hit` (vcall 41) BEFORE recursive `item_apply_84_with_hit` (vcall 20),
    /// matching retail `Box_ReceiveHit` (`moving_items.cpp:1117-1127`).
    pub fn item_send_contact_with_hit<H: SceneHost>(
        &mut self,
        source_id: MoverId,
        target_id: MoverId,
        contact: &SceneQueryHit,
        k: f32,
        host: &mut H,
        on_hit: &mut dyn FnMut(&mut Self, MoverId, Vec3, Vec3, &mut H),
    ) -> Option<i32> {
        let (net_slave, net_id) = self
            .get(target_id)
            .map(|b| (b.item.net_slave_372, b.item.net_id_1188))?;
        if net_slave != 0 {
            return Some(net_id);
        }
        if let Some(mb) = self.get_mut(target_id) {
            for j in 0..3 {
                mb.item.frame_move_3148[j] = (f64::from(mb.item.vel[j]) * f64::from(k)) as f32;
                mb.item.frame_spin_3160[j] =
                    (f64::from(mb.item.local_spin[j]) * f64::from(k)) as f32;
            }
        }
        self.receive_hit_with_hit(target_id, contact, Some(source_id), k, host, on_hit);
        self.item_apply_84_with_hit(target_id, k, 1, host, on_hit);
        None
    }

    /// Mirrors `Item_SendContact` (`moving_items.cpp:821-850`) with default deferred vehicle hit queue.
    pub fn item_send_contact<H: SceneHost>(
        &mut self,
        source_id: MoverId,
        target_id: MoverId,
        contact: &SceneQueryHit,
        k: f32,
        host: &mut H,
    ) -> Option<i32> {
        self.item_send_contact_with_hit(
            source_id,
            target_id,
            contact,
            k,
            host,
            &mut Self::default_on_hit,
        )
    }

    /// Mirrors `Object_QueryShape` (`object_ids.cpp:499-526`, slot 12):
    /// queries `SlideMove` from `pos584` to `pos536` with radius `scale_f400`, posts event `1`
    /// on `(raw_flags & 2) && hit_node.is_null()`, and inverse-transforms `point`/`normal` by `rel_mat` on hit.
    pub fn object_query_shape<H: SceneHost>(
        &self,
        id: MoverId,
        host: &mut H,
    ) -> Option<SceneQueryHit> {
        let b = self.get(id)?;
        let mut hit = host.query_scene(
            SceneQueryKind::SlideMove,
            Some(id),
            b.item.saved_room,
            v3(b.pos584()),
            v3(b.pos536()),
            b.item.scale_f400,
        )?;
        if (hit.raw_flags & 2) != 0 && hit.hit_node.is_null() {
            host.on_queue_post_event_mover(id, 1);
        }
        if (hit.raw_flags & 1) != 0 {
            let inv = hit.rel_mat.inverse();
            hit.point = pb_through(&inv, arr3(hit.point));
            let n = hit.normal;
            hit.normal = Vec3::new(
                (f64::from(inv.m[0]) * f64::from(n.x)
                    + f64::from(inv.m[6]) * f64::from(n.z)
                    + f64::from(inv.m[3]) * f64::from(n.y)) as f32,
                (f64::from(inv.m[1]) * f64::from(n.x)
                    + f64::from(inv.m[7]) * f64::from(n.z)
                    + f64::from(inv.m[4]) * f64::from(n.y)) as f32,
                (f64::from(inv.m[2]) * f64::from(n.x)
                    + f64::from(inv.m[8]) * f64::from(n.z)
                    + f64::from(inv.m[5]) * f64::from(n.y)) as f32,
            );
        }
        Some(hit)
    }

    /// Mirrors `Cars_Deliver` (`scenery.cpp:931-959`): finds the first active `2xxxxx`
    /// scenery/parked-car mover matching `res_id` (or `instance_mover`), returning its `MoverId`.
    #[must_use]
    pub fn find_scenery_for_deliver(
        &self,
        res_id: i32,
        instance_mover: Option<MoverId>,
        catalog: &CarCatalog,
    ) -> Option<MoverId> {
        if res_id / 100_000 != 2 {
            return None;
        }
        let g = &catalog.types.type_groups;
        let groups = [g[1], g[2], g[3], g[4], g[5], g[6], g[7]];
        for id in self.active_ids_rev() {
            let Some(ent) = self.get(id) else {
                continue;
            };
            if ent.item.body_type_392 == 2 && ent.scenery.slot_3568 == 1 {
                let model_idx = ent.scenery.model_id.map_or(-1, ModelId::raw);
                if instance_mover == Some(id)
                    || scenery_car_res_key(model_idx, ent.scenery.parked_mode, &groups) == res_id
                {
                    return Some(id);
                }
            }
            if ent.item.body_type_392 == 1
                && (instance_mover == Some(id)
                    || scenery_car_res_key(ent.scenery.slot_3568, ent.scenery.slot_3572, &groups)
                        == res_id)
            {
                return Some(id);
            }
        }
        None
    }

    /// Retail `SceneObj_FindCommandTarget` (`moving_items.cpp:259`):
    /// searches the active mover list in LIFO order for `item.net_id_1188 == key`.
    #[must_use]
    pub fn find_by_command_id(&self, key: i32) -> Option<MoverId> {
        self.active_ids_rev()
            .into_iter()
            .find(|&id| self.get(id).is_some_and(|m| m.item.net_id_1188 == key))
    }

    /// Retail `SceneObj_PlaceByName` (`moving_items.cpp:291`):
    /// parses `"name\0"` (`len < 100`, else fatal) followed by a 48-byte LE matrix
    /// and applies it to the named scene node via `host.node_apply_matrix`.
    pub fn scene_obj_place_by_name<H: SceneHost>(rec: &[u8], host: &mut H) {
        let Some(nul) = rec.iter().position(|&b| b == 0) else {
            host.on_fatal("SceneObj_PlaceByName: unterminated name");
            return;
        };
        if nul >= 100 {
            host.on_fatal("SceneObj_PlaceByName: name too long");
            return;
        }
        let mat_off = nul + 1;
        if rec.len() < mat_off + 48 {
            return;
        }
        let name = openkor_formats::cp1251::decode_cp1251(&rec[..nul]);
        let mut m = [0.0f32; 12];
        for (i, dst) in m.iter_mut().enumerate() {
            let off = mat_off + i * 4;
            *dst = f32::from_le_bytes([rec[off], rec[off + 1], rec[off + 2], rec[off + 3]]);
        }
        let node = host.scene_find_node(HostNodeHandle::NULL, &name);
        if !node.is_null() {
            host.node_apply_matrix(node, Mat3x4::from_array(m), false);
        }
    }

    /// Retail `Cars_ApplyUpdate` (`moving_items.cpp:491`):
    /// unpacks a 288-byte hit-set record `(id:4, node:208, a:4, mat:48, v1:12, v2:12)`
    /// and forwards it to `box_receive_hit_set` against the mover with `net_id_1188 == id`.
    pub fn cars_apply_update<H: SceneHost>(
        &mut self,
        target: MoverId,
        record: &[u8],
        host: &mut H,
    ) {
        if record.len() < 288 {
            return;
        }
        let rd_i32 = |o: usize| -> i32 {
            i32::from_le_bytes([record[o], record[o + 1], record[o + 2], record[o + 3]])
        };
        let rd_f32 = |o: usize| -> f32 {
            f32::from_le_bytes([record[o], record[o + 1], record[o + 2], record[o + 3]])
        };
        let other_cmd_id = rd_i32(0);
        let Some(other) = self.find_by_command_id(other_cmd_id) else {
            return;
        };
        let hit_pt = [rd_f32(56), rd_f32(60), rd_f32(64)];
        let hit_nrm = [rd_f32(68), rd_f32(72), rd_f32(76)];
        let frac = rd_f32(212);
        let v1 = [rd_f32(264), rd_f32(268), rd_f32(272)];
        let v2 = [rd_f32(276), rd_f32(280), rd_f32(284)];
        self.box_receive_hit_set(target, hit_pt, hit_nrm, Some(other), frac, v1, v2, host);
    }

    /// Retail `SceneObj_OnMessage` (`moving_items.cpp:473`):
    /// validates `packet[0..4] == item.net_id_1188` (fatal otherwise) and handles
    /// messages `1` (`Cars_ApplyUpdate`), `3`/`4` (`Movite_586180`), and `12` (`SceneObj_PlaceByName`).
    pub fn scene_obj_on_message<H: SceneHost>(
        &mut self,
        target: MoverId,
        packet: &[u8],
        host: &mut H,
    ) -> bool {
        if packet.len() < 8 {
            return false;
        }
        let msg_id = i32::from_le_bytes([packet[0], packet[1], packet[2], packet[3]]);
        let msg_kind = i32::from_le_bytes([packet[4], packet[5], packet[6], packet[7]]);
        let Some(expected) = self.get(target).map(|m| m.item.net_id_1188) else {
            return false;
        };
        if msg_id != expected {
            host.on_fatal("SceneObj_OnMessage: target id mismatch");
            return false;
        }
        match msg_kind {
            1 => {
                self.cars_apply_update(target, &packet[8..], host);
                true
            }
            3 | 4 => {
                self.movite_586180(target, host);
                true
            }
            12 => {
                Self::scene_obj_place_by_name(&packet[8..], host);
                true
            }
            _ => false,
        }
    }

    /// Retail `SceneObj_DispatchCommand` (`moving_items.cpp:268`) for non-car movers.
    pub fn scene_obj_dispatch_command<H: SceneHost>(
        &mut self,
        command: i32,
        scene_command_code: i32,
        packet: &[u8],
        host: &mut H,
    ) -> bool {
        if command != scene_command_code || packet.len() < 8 {
            return false;
        }
        let target_key = i32::from_le_bytes([packet[0], packet[1], packet[2], packet[3]]);
        let Some(target) = self.find_by_command_id(target_key) else {
            return false;
        };
        let _ = self.scene_obj_on_message(target, packet, host);
        true
    }
}

/// Retail contact-set ceiling (`ARRCNT - 1 = 63`, `moving_bodies.cpp:2218,2463`).
pub const CONTACT_SET_LIMIT: usize = 63;

/// Pure-Rust equivalent of retail `ContactSet` (`moving_bodies.cpp:1438`).
#[derive(Debug, Clone, Default)]
pub struct ContactSet {
    pub samples: Vec<ContactSample>,
    pub hit_movers: Vec<Option<MoverId>>,
    pub hit_nodes: Vec<HostNodeHandle>,
    pub materials: Vec<Option<SurfaceMaterial>>,
    pub rel_mats: Vec<Mat3x4>,
}

impl ContactSet {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn push(
        &mut self,
        sample: ContactSample,
        hit_mover: Option<MoverId>,
        hit_node: HostNodeHandle,
        material: Option<SurfaceMaterial>,
        rel_mat: Mat3x4,
    ) {
        self.samples.push(sample);
        self.hit_movers.push(hit_mover);
        self.hit_nodes.push(hit_node);
        self.materials.push(material);
        self.rel_mats.push(rel_mat);
    }
}

/// Retail `openkor::sce::Shape_SweepHit` `case 1` (outside of sphere, `src/engine/scene.cpp:4627-4653`).
///
/// Returns `Some((hit_point, outward_normal))` on hit, preserving the exact `Vec3::nearly_equal`
/// branch (no `Sh_Back`) and swept branch (with `Sh_Back`: `p_out = p' - n * m`).
#[must_use]
pub fn shape_sweep_sphere_outside(
    center: Vec3,
    sphere_radius: f32,
    flags: i32,
    from: Vec3,
    to: Vec3,
    sweep_radius: f32,
) -> Option<(Vec3, Vec3)> {
    const EPS_NEAR: f64 = f64::from_bits(0x3ee4_f8b5_88e3_68f1); // 1e-5
    const FOUR_F64: f64 = 4.0;
    const HALF_F64: f64 = 0.5;

    let m = if (flags & 2) != 0 { sweep_radius } else { 0.0 };
    let big_r = (f64::from(m) + f64::from(sphere_radius)) as f32;
    if to.nearly_equal(from) {
        let diff = to - center;
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(diff.length() < f64::from(big_r) + EPS_NEAR) {
            return None;
        }
        return Some((to, diff.normalized()));
    }
    let seg = to - from;
    let dir = seg.normalized();
    let vx = f64::from(from.x) - f64::from(center.x);
    let vy = f64::from(from.y) - f64::from(center.y);
    let vz = f64::from(from.z) - f64::from(center.z);
    let b = ((vx * f64::from(dir.x) + vz * f64::from(dir.z) + vy * f64::from(dir.y)) * 2.0) as f32;
    let c = (vx * vx + vy * vy + vz * vz - f64::from(big_r) * f64::from(big_r)) as f32;
    let bb = f64::from(b) * f64::from(b);
    let ac = f64::from(c) * FOUR_F64;
    if bb < ac {
        return None;
    }
    let t = ((-f64::from(b) - (bb - ac).sqrt()) * HALF_F64) as f32;
    if t < 0.0 || seg.length() < f64::from(t) {
        return None;
    }
    let hit_p = Vec3::new(dir.x * t + from.x, dir.y * t + from.y, dir.z * t + from.z);
    let nrm = (hit_p - center).normalized();
    let out_p = Vec3::new(
        hit_p.x - nrm.x * m,
        hit_p.y - nrm.y * m,
        hit_p.z - nrm.z * m,
    );
    Some((out_p, nrm))
}

#[inline]
fn pb_through(m: &Mat3x4, p: [f32; 3]) -> Vec3 {
    Vec3::new(
        (f64::from(m.m[6]) * f64::from(p[2])
            + f64::from(m.m[3]) * f64::from(p[1])
            + f64::from(m.m[0]) * f64::from(p[0])
            + f64::from(m.m[9])) as f32,
        (f64::from(m.m[7]) * f64::from(p[2])
            + f64::from(m.m[4]) * f64::from(p[1])
            + f64::from(m.m[1]) * f64::from(p[0])
            + f64::from(m.m[10])) as f32,
        (f64::from(m.m[8]) * f64::from(p[2])
            + f64::from(m.m[5]) * f64::from(p[1])
            + f64::from(m.m[2]) * f64::from(p[0])
            + f64::from(m.m[11])) as f32,
    )
}

#[inline]
fn pb_side(orig: [f32; 3], nrm: [f32; 3], p: Vec3) -> f64 {
    let x = f64::from(p.x) - f64::from(orig[0]);
    let y = f64::from(p.y) - f64::from(orig[1]);
    let z = f64::from(p.z) - f64::from(orig[2]);
    z * f64::from(nrm[2]) + y * f64::from(nrm[1]) + x * f64::from(nrm[0])
}

#[inline]
fn pb_diff(a: [f32; 3], b: Vec3) -> [f32; 3] {
    [
        (f64::from(a[0]) - f64::from(b.x)) as f32,
        (f64::from(a[1]) - f64::from(b.y)) as f32,
        (f64::from(a[2]) - f64::from(b.z)) as f32,
    ]
}
