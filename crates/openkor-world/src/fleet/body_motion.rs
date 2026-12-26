use crate::host::{HostNodeHandle, SceneHost, SceneQueryHit, SceneQueryKind};
use crate::ids::MoverId;
use crate::moving_bodies::{
    BodyGroundStepInput, BodyRestProbeKind, BodySettleBranch, ContactSample, GroundStepCheckTag,
    GroundStepKind, LyingCheckKind, MovingBodySettleInput, bodies_overlap, body_ground_step,
    body_nearest_contact_select, body_onto_plane_pose, body_reset_points_lift,
    body_settle_on_plane, body_update_lying, body_update_planes, moving_body_settle,
};
use crate::moving_items::{
    body_contact_motion_frame, item_end_leg, item_flight_speeds, point_bounce_friction,
    point_bounce_friction_mu,
};
use crate::object_ids::{
    BodiesImpulseInput, ImpulseBodyInput, RailInput, SurfaceResponseInput, bodies_impulse,
    body_surface_response, check_point_xy_out_of_box, hold_on_rail,
};
use crate::{arr3, le_or_unordered, v3};
use openkor_math::{Mat3x4, Vec3};
use openkor_physics::chassis_step::{
    FixedPointImpulseInput, MovingPointImpulseInput, body_fixed_point_impulse,
    body_moving_point_impulse,
};

use super::registry::MoverFleet;
use super::sweeps::{ContactSet, effective_hull_planes};
use super::types::{
    AXIS_UP, MAX_ITEM_SPEED, MoverKind, MovingBodyState, MovingItemState, NEIGHBOUR_DIST_SENTINEL,
};

/// Retail `Body_Settle` flat-ground normal Z threshold (`0.6`, `0x3FE3333333333333`).
const REST_RAY_MIN_NORMAL_Z: f64 = f64::from_bits(0x3FE3_3333_3333_3333);
/// Deviation DEV-052: horizontal overlap separation parameters.
const OVERLAP_SLOP: f64 = 0.01;
const OVERLAP_PUSH_FRACTION: f64 = 0.25;
const OVERLAP_PUSH_MAX_SPEED: f64 = 1.5;
const OVERLAP_MAX_NORMAL_Z: f64 = 0.5;
const OVERLAP_MIN_MUTUAL_SHARE: f64 = 0.15;
const OVERLAP_MAX_MUTUAL_SHARE: f64 = 0.85;
/// Deviation DEV-052: reduced tangential friction for vertical static walls (`|n.z| < 0.5`).
const VERTICAL_WALL_FRICTION_MU: f64 = 0.35;
/// Deviation DEV-052: grounded vehicle-to-vehicle impact guards preventing unrealistic
/// mid-air somersaults and ski-jump launches from sloped convex hulls or corner lever arms.
const COPLANAR_UP_DOT_MIN: f64 = 0.5;
const COPLANAR_HEIGHT_DIFF_MAX: f64 = 1.5;
const HORIZ_NORMAL_MIN_LEN: f64 = 0.15;
const MIN_IMPULSE_LEVER_ARM_M: f64 = 0.1;
const MAX_VEHICLE_IMPACT_UP_VEL: f64 = 2.0;
const HEAVY_VEHICLE_MASS_KG: f32 = 3_000.0;
const HEAVY_IMPACT_MAX_PITCH_SPIN: f32 = 1.6;
const HEAVY_IMPACT_MAX_ROLL_SPIN: f32 = 2.0;
const LIGHT_IMPACT_MAX_PITCH_SPIN: f32 = 2.5;
const LIGHT_IMPACT_MAX_ROLL_SPIN: f32 = 3.0;

#[inline]
fn body_can_shift_out_of_overlap(b: &MovingBodyState) -> bool {
    b.item.net_slave_372 == 0
        && b.item.body_type_392 == 2
        && b.move_mode == 3
        && b.kind != MoverKind::FallingTree
        && !b.planes.is_empty()
        && !b.first_pts.is_empty()
}

#[inline]
fn body_shifts_out_of_overlap_itself(b: &MovingBodyState) -> bool {
    if !body_can_shift_out_of_overlap(b) || b.item.settled_1192 != 0 {
        return false;
    }
    if b.kind == MoverKind::VehicleBody {
        !b.is_at_rest
    } else {
        b.item.state_1200 != 0
    }
}

#[inline]
fn transform_pt_mat(m: &Mat3x4, pt: [f32; 3]) -> Vec3 {
    Vec3::new(
        (f64::from(m.m[0]) * f64::from(pt[0])
            + f64::from(m.m[3]) * f64::from(pt[1])
            + f64::from(m.m[6]) * f64::from(pt[2])
            + f64::from(m.m[9])) as f32,
        (f64::from(m.m[1]) * f64::from(pt[0])
            + f64::from(m.m[4]) * f64::from(pt[1])
            + f64::from(m.m[7]) * f64::from(pt[2])
            + f64::from(m.m[10])) as f32,
        (f64::from(m.m[2]) * f64::from(pt[0])
            + f64::from(m.m[5]) * f64::from(pt[1])
            + f64::from(m.m[8]) * f64::from(pt[2])
            + f64::from(m.m[11])) as f32,
    )
}

#[inline]
fn transform_dir_mat(m: &Mat3x4, dir: [f32; 3]) -> Vec3 {
    Vec3::new(
        (f64::from(m.m[0]) * f64::from(dir[0])
            + f64::from(m.m[3]) * f64::from(dir[1])
            + f64::from(m.m[6]) * f64::from(dir[2])) as f32,
        (f64::from(m.m[1]) * f64::from(dir[0])
            + f64::from(m.m[4]) * f64::from(dir[1])
            + f64::from(m.m[7]) * f64::from(dir[2])) as f32,
        (f64::from(m.m[2]) * f64::from(dir[0])
            + f64::from(m.m[5]) * f64::from(dir[1])
            + f64::from(m.m[8]) * f64::from(dir[2])) as f32,
    )
}

/// Face-SAT minimum penetration between two convex plane-hulls; returned normal points
/// from `other` toward `self_body`.
fn find_hull_penetration(
    self_body: &MovingBodyState,
    self_pose: &Mat3x4,
    other: &MovingBodyState,
    other_pose: &Mat3x4,
) -> Option<(f32, Vec3)> {
    const MAX_PTS: usize = crate::moving_bodies::MAX_BODY_FIRST_POINTS;
    let self_count = self_body.first_pts.len().min(MAX_PTS);
    let other_count = other.first_pts.len().min(MAX_PTS);
    if self_count == 0 || other_count == 0 {
        return None;
    }
    let mut self_pts = [Vec3::ZERO; MAX_PTS];
    let mut other_pts = [Vec3::ZERO; MAX_PTS];
    for (dst, &pt) in self_pts
        .iter_mut()
        .zip(self_body.first_pts.iter().take(self_count))
    {
        *dst = transform_pt_mat(self_pose, pt);
    }
    for (dst, &pt) in other_pts
        .iter_mut()
        .zip(other.first_pts.iter().take(other_count))
    {
        *dst = transform_pt_mat(other_pose, pt);
    }

    let mut found = false;
    let mut best_pen = 0.0_f64;
    let mut best_n = Vec3::ZERO;

    let mut test_faces =
        |owner: &MovingBodyState, owner_pose: &Mat3x4, pts: &[Vec3], sign: f32| -> bool {
            let (planes, plane_count) = effective_hull_planes(owner);
            if plane_count == 0 {
                return false;
            }
            for pl in &planes[..plane_count] {
                let n = transform_dir_mat(owner_pose, pl.normal);
                let plane_pos = transform_pt_mat(owner_pose, pl.point);
                let mut min_dist = 0.0_f64;
                for (k, &pt) in pts.iter().enumerate() {
                    let d = (pt - plane_pos).dot(n);
                    if k == 0 || d < min_dist {
                        min_dist = d;
                    }
                }
                let pen = -min_dist;
                if le_or_unordered(pen, 0.0) {
                    return false;
                }
                if !found || pen < best_pen {
                    found = true;
                    best_pen = pen;
                    best_n = n.scale(sign);
                }
            }
            true
        };

    if !test_faces(other, other_pose, &self_pts[..self_count], 1.0)
        || !test_faces(self_body, self_pose, &other_pts[..other_count], -1.0)
    {
        return None;
    }
    found.then_some((best_pen as f32, best_n))
}

const AXIS_AHEAD: [f32; 3] = [0.0, 1.0, 0.0];
const AXIS_X: Vec3 = Vec3::new(1.0, 0.0, 0.0);
const AXIS_Y: Vec3 = Vec3::new(0.0, 1.0, 0.0);

impl MoverFleet {
    /// Mirrors `Obj580ff0_Place` (`object_ids.cpp:238`).
    pub fn place_world<H: SceneHost>(&mut self, id: MoverId, host: &mut H) {
        let Some((mat_world, room, old_pos, node, already_oow)) = self.get(id).map(|b| {
            let m = b.item.mat692.mul_mat(&b.item.mat500);
            (
                m,
                b.item.room,
                v3(b.pos536()),
                b.item.host_node,
                b.item.out_of_world_b1132,
            )
        }) else {
            return;
        };
        let (final_room, out_of_world) = if already_oow {
            (room, true)
        } else {
            let new_pos = Vec3::new(mat_world.m[9], mat_world.m[10], mat_world.m[11]);
            let (found_room, oow) = host.lookup_room_with_flag(room, old_pos, new_pos);
            if let Some(b) = self.get_mut(id) {
                b.item.out_of_world_b1132 = oow;
            }
            (found_room.unwrap_or(room), oow)
        };
        // Retail `Obj580ff0_Place` passes `final_room` only to visual
        // `SceneObj_SetPlace` and NEVER overwrites `b.item.room` (`MovingItem::pb800`).
        if !node.is_null() {
            host.place_world_relink(node, final_room, mat_world, out_of_world);
        }
    }

    /// Mirrors `Obj_HoldOnRail` (`object_ids.cpp:575`).
    pub fn hold_on_rail<H: SceneHost>(
        &mut self,
        id: MoverId,
        rail_radius: f32,
        rail_start: [f32; 3],
        rail_dir: [f32; 3],
        host: &mut H,
    ) {
        let _ = host.frame_time();
        let Some(inp) = self.get(id).map(|b| RailInput {
            mat3172: b.item.mat3172,
            saved_vel: b.item.saved_vel_3300,
            bounce: b.item.bounce_1424,
            rail_time: rail_radius,
            rail_start,
            rail_dir,
        }) else {
            return;
        };
        let out = hold_on_rail(&inp);
        if let Some(b) = self.get_mut(id) {
            b.item.mat500 = out.out_mat;
        }
        self.set_velocity(id, out.out_vel, "Obj_HoldOnRail", host);
    }

    /// Mirrors `Body_SurfaceResponse` (`object_ids.cpp:836`).
    pub fn surface_response<H: SceneHost>(
        &mut self,
        id: MoverId,
        normal: [f32; 3],
        frame: &Mat3x4,
        host: &mut H,
    ) {
        let dt = host.frame_time() as f32;
        let Some(inp) = self.get(id).map(|b| SurfaceResponseInput {
            normal,
            vel: b.item.vel,
            spin: b.item.local_spin,
            bounce: b.item.bounce_1424,
            radius: b.item.radius_3280,
            dt,
            frame: *frame,
        }) else {
            return;
        };
        let out = body_surface_response(&inp);
        self.set_velocity(id, out.new_vel, "Body_SurfaceResponse", host);
        self.set_spin(id, out.new_spin, "Body_SurfaceResponse", host);
    }

    /// Mirrors `Bodies_Impulse` (`object_ids.cpp:926`) cleanly on two distinct
    /// owned bodies without raw pointers or `RefCell`.
    pub fn resolve_bodies_impulse<H: SceneHost>(
        &mut self,
        a: MoverId,
        b: MoverId,
        contact_point: [f32; 3],
        contact_normal: [f32; 3],
        host: &mut H,
    ) -> bool {
        if a == b {
            return false;
        }
        let (Some(ba), Some(bb)) = (self.get(a), self.get(b)) else {
            return false;
        };
        let pack = |m: &MovingItemState| ImpulseBodyInput {
            mat3172: m.mat3172,
            vel: m.vel,
            spin: m.local_spin,
            saved_vel: m.saved_vel_3300,
            saved_spin: m.saved_spin_3312,
            mass: m.mass_3268,
            inertia: m.inertia_3288,
        };
        let mut eff_point = contact_point;
        let mut eff_normal = contact_normal;
        let mut coplanar_up: Option<Vec3> = None;
        let old_vel_a = ba.item.vel;
        let old_spin_a = ba.item.local_spin;
        let mass_a = ba.item.mass_3268;
        let old_vel_b = bb.item.vel;
        let old_spin_b = bb.item.local_spin;
        let mass_b = bb.item.mass_3268;

        // Deviation DEV-052: for co-planar upright vehicle-to-vehicle collisions, remove
        // vertical ramp slope from `contact_normal` and project `contact_point` onto the
        // pair's mid-CG plane along the road/vehicle up axis so single-corner height offsets
        // and undersized retail pitch inertia do not launch trucks into mid-air somersaults.
        if self.collision_patches()
            && ba.item.body_type_392 == 2
            && bb.item.body_type_392 == 2
            && matches!(ba.kind, MoverKind::VehicleBody | MoverKind::ParkedCar)
            && matches!(bb.kind, MoverKind::VehicleBody | MoverKind::ParkedCar)
        {
            let ma = &ba.item.mat3172.m;
            let mb = &bb.item.mat3172.m;
            let up_a = Vec3::new(ma[6], ma[7], ma[8]);
            let up_b = Vec3::new(mb[6], mb[7], mb[8]);
            if up_a.dot(up_b) > COPLANAR_UP_DOT_MIN {
                let avg_raw = up_a + up_b;
                let avg_len = avg_raw.length();
                if avg_len > 1.0e-6 {
                    let avg_up = Vec3::new(
                        (f64::from(avg_raw.x) / avg_len) as f32,
                        (f64::from(avg_raw.y) / avg_len) as f32,
                        (f64::from(avg_raw.z) / avg_len) as f32,
                    );
                    let pos_a = Vec3::new(ma[9], ma[10], ma[11]);
                    let pos_b = Vec3::new(mb[9], mb[10], mb[11]);
                    if f64::from(avg_up.z) > COPLANAR_UP_DOT_MIN
                        && (pos_a - pos_b).dot(avg_up).abs() < COPLANAR_HEIGHT_DIFF_MAX
                    {
                        coplanar_up = Some(avg_up);
                        let n_v = v3(eff_normal);
                        let n_horiz = n_v - avg_up.scale(n_v.dot(avg_up) as f32);
                        let nh_len = n_horiz.length();
                        if nh_len > HORIZ_NORMAL_MIN_LEN {
                            eff_normal = [
                                (f64::from(n_horiz.x) / nh_len) as f32,
                                (f64::from(n_horiz.y) / nh_len) as f32,
                                (f64::from(n_horiz.z) / nh_len) as f32,
                            ];
                        }
                        let mid = Vec3::new(
                            (0.5 * (f64::from(pos_a.x) + f64::from(pos_b.x))) as f32,
                            (0.5 * (f64::from(pos_a.y) + f64::from(pos_b.y))) as f32,
                            (0.5 * (f64::from(pos_a.z) + f64::from(pos_b.z))) as f32,
                        );
                        let pt_v = v3(eff_point);
                        let dz = (pt_v - mid).dot(avg_up);
                        let adj_pt = pt_v - avg_up.scale(dz as f32);
                        if (adj_pt - pos_a).length() > MIN_IMPULSE_LEVER_ARM_M
                            && (adj_pt - pos_b).length() > MIN_IMPULSE_LEVER_ARM_M
                        {
                            eff_point = arr3(adj_pt);
                        }
                    }
                }
            }
        }

        let inp = BodiesImpulseInput {
            body_a: pack(&ba.item),
            body_b: pack(&bb.item),
            contact_point: eff_point,
            contact_normal: eff_normal,
            restitution: host.restitution(),
        };
        let mut out = bodies_impulse(&inp);
        if out.pre_check_fail != 0 {
            let lim = if out.pre_check_fail <= 2 {
                MAX_ITEM_SPEED
            } else {
                30.0
            };
            if check_point_xy_out_of_box(out.pre_check_vec, lim) {
                host.on_fatal("Bodies_Impulse pre-check vector out of range");
            }
        }
        if out.out_of_box {
            host.on_fatal("Bodies_Impulse output out of box");
        }
        if let Some(avg_up) = coplanar_up {
            let clamp_body = |old_v: [f32; 3],
                              old_s: [f32; 3],
                              mass: f32,
                              new_v: &mut [f32; 3],
                              new_s: &mut [f32; 3]| {
                let old_up = v3(old_v).dot(avg_up);
                let max_up = old_up.max(0.0) + MAX_VEHICLE_IMPACT_UP_VEL;
                let cur_up = v3(*new_v).dot(avg_up);
                if cur_up > max_up {
                    let excess = (cur_up - max_up) as f32;
                    *new_v = arr3(v3(*new_v) - avg_up.scale(excess));
                }
                let (pitch_cap, roll_cap) = if mass >= HEAVY_VEHICLE_MASS_KG {
                    (HEAVY_IMPACT_MAX_PITCH_SPIN, HEAVY_IMPACT_MAX_ROLL_SPIN)
                } else {
                    (LIGHT_IMPACT_MAX_PITCH_SPIN, LIGHT_IMPACT_MAX_ROLL_SPIN)
                };
                let max_pitch = old_s[0].abs().max(pitch_cap);
                let max_roll = old_s[1].abs().max(roll_cap);
                new_s[0] = new_s[0].clamp(-max_pitch, max_pitch);
                new_s[1] = new_s[1].clamp(-max_roll, max_roll);
            };
            clamp_body(
                old_vel_a,
                old_spin_a,
                mass_a,
                &mut out.new_vel_a,
                &mut out.new_spin_a,
            );
            clamp_body(
                old_vel_b,
                old_spin_b,
                mass_b,
                &mut out.new_vel_b,
                &mut out.new_spin_b,
            );
        }
        // Exact retail call order: a vel/spin, then b vel/spin.
        self.set_velocity(a, out.new_vel_a, "Bodies_Impulse A", host);
        self.set_spin(a, out.new_spin_a, "Bodies_Impulse A", host);
        self.set_velocity(b, out.new_vel_b, "Bodies_Impulse B", host);
        self.set_spin(b, out.new_spin_b, "Bodies_Impulse B", host);
        true
    }

    // -----------------------------------------------------------------------
    // MovingBody Hull, Neighbour, Ground, Lying & Settle (`moving_bodies.cpp`)
    // -----------------------------------------------------------------------

    /// Adds a hull vertex (`Points_Add`: `kind == 0` -> `first_pts`, `kind == 1` -> `active_pts`).
    pub fn add_point(&mut self, id: MoverId, kind: i32, pt: [f32; 3], val: i32) {
        let Some(b) = self.get_mut(id) else {
            return;
        };
        if kind == 0 {
            if b.first_pts.len() < 20 {
                b.first_pts.push(pt);
                b.first_vals.push(val);
            }
        } else if b.active_pts.len() < 4 {
            b.active_pts.push(pt);
            // Retail `Points_Add(second=1)` unconditionally activates the point (`activeFlags[n] = 1`).
            b.active_flags.push(1);
        }
    }

    /// Mirrors `Points_ActivateAll` (sets all `active_flags` to `1`).
    pub fn activate_all_points(&mut self, id: MoverId) {
        let Some(b) = self.get_mut(id) else {
            return;
        };
        b.active_flags.fill(1);
    }

    /// Mirrors `Body_UpdatePlanes` (`moving_bodies.cpp`).
    pub fn update_planes(&mut self, id: MoverId) {
        let Some(b) = self.get_mut(id) else {
            return;
        };
        let n = b.local_planes.len().min(20);
        let out = body_update_planes(&b.item.mat692, &b.local_planes, &b.first_pts, &b.active_pts);
        b.planes = out.planes[..n].to_vec();
        b.box_bounds = out.box_bounds;
        b.min_plane_dist = out.min_plane_dist;
    }

    /// Mirrors `Body_ResetPoints` (`moving_bodies.cpp:2268-2300`):
    /// activates points and lifts `mat1696` when `hist_idx > 0 && (flags & 6) != 0`
    /// (plus `body_settle_on_plane` when `hit_flags_1672 == 1`), clears contact flags
    /// & sign refs, and validates `mat1696`.
    pub fn reset_points<H: SceneHost>(&mut self, id: MoverId, flags: u32, host: &mut H) {
        let Some(hist_idx) = self.get(id).map(|b| b.item.hist_idx_1432) else {
            return;
        };
        if hist_idx > 0 {
            self.activate_all_points(id);
            if (flags & 6) != 0
                && let Some(b) = self.get_mut(id)
            {
                let out = body_reset_points_lift(
                    b.item.hit_flags_1672 as i32,
                    b.item.v1996,
                    b.item.v2008,
                    arr3(b.item.q1464.point),
                    arr3(b.item.q1464.normal),
                    b.item.radius_3276,
                    b.item.radius_3280,
                    b.item.radius_3284,
                );
                if out.updated {
                    b.item.mat1696.m[9] = out.lifted_pos[0];
                    b.item.mat1696.m[10] = out.lifted_pos[1];
                    b.item.mat1696.m[11] = out.lifted_pos[2];
                }
                if b.item.hit_flags_1672 == 1 {
                    let inv = b.item.mat1696.inverse();
                    b.item.mat1744 = inv;
                    let settled = body_settle_on_plane(
                        &b.item.mat1696,
                        &inv,
                        arr3(b.item.q1464.normal),
                        arr3(b.item.q1464.point),
                        &b.planes,
                        b.min_plane_dist,
                        b.points_view(),
                    );
                    b.item.mat1696 = settled.out_mat;
                    if settled.reset_pts_cursor {
                        b.first_cursor = 0;
                        b.active_cursor = 0;
                    }
                }
            }
        }
        let check_mat = if let Some(b) = self.get_mut(id) {
            b.contact_flags_a = [0; 20];
            b.item.step_k_1456 = 1.0;
            b.item.knocked_1692 = false;
            b.item.i1208 = 0;
            b.item.sign_obj = HostNodeHandle::NULL;
            b.item.sign_frame = HostNodeHandle::NULL;
            b.item.hit_pt_1220 = [0.0; 3];
            Some((b.item.mat1696, b.item.hist_idx_1432 as i32))
        } else {
            None
        };
        if let Some((m1696, code)) = check_mat {
            self.check_frame_validity(id, &m1696, "Body_ResetPoints", code, host);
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
    }

    /// Mirrors `Body_FindNeighbours` (`moving_bodies.cpp:1490-1527`):
    /// insertion-sorts the 6 nearest live bodies (skipping `self` and `attached_body`)
    /// by squared distance from `self.pos536` to `other.active_matrix() * other.center_3436`.
    pub fn find_neighbours(&mut self, id: MoverId) {
        let Some((pos, attached)) = self.get(id).map(|b| (b.pos536(), b.attached_body)) else {
            return;
        };

        let mut slots: [Option<MoverId>; 6] = [None; 6];
        let mut dists: [f32; 6] = [NEIGHBOUR_DIST_SENTINEL; 6];

        for other_id in self.active_ids_rev() {
            if other_id == id || Some(other_id) == attached {
                continue;
            }
            let Some(other) = self.get(other_id) else {
                continue;
            };
            let m = other.active_matrix().m;
            let c = other.item.center_3436;
            let wx = f64::from(m[3]) * f64::from(c[1])
                + f64::from(m[6]) * f64::from(c[2])
                + f64::from(c[0]) * f64::from(m[0])
                + f64::from(m[9]);
            let wy = (f64::from(m[4]) * f64::from(c[1])
                + f64::from(m[7]) * f64::from(c[2])
                + f64::from(m[1]) * f64::from(c[0])
                + f64::from(m[10])) as f32;
            let wz = (f64::from(m[5]) * f64::from(c[1])
                + f64::from(m[8]) * f64::from(c[2])
                + f64::from(m[2]) * f64::from(c[0])
                + f64::from(m[11])) as f32;
            let dx = (wx - f64::from(pos[0])) as f32;
            let dy = (f64::from(wy) - f64::from(pos[1])) as f32;
            let dz = f64::from(wz) - f64::from(pos[2]);
            let d2 = f64::from(dx) * f64::from(dx) + f64::from(dy) * f64::from(dy) + dz * dz;

            let mut ins = 6usize;
            for i in 0..6 {
                if slots[i].is_none() || d2 < f64::from(dists[i]) {
                    ins = i;
                    break;
                }
            }
            if ins == 6 {
                continue;
            }
            for j in (ins + 1..6).rev() {
                slots[j] = slots[j - 1];
                dists[j] = dists[j - 1];
            }
            slots[ins] = Some(other_id);
            dists[ins] = d2 as f32;
        }

        if let Some(b) = self.get_mut(id) {
            b.item.contact_slots = slots;
            b.item.slot_dist_sq = dists;
        }
    }

    /// Mirrors `Body_FindOverlap` (`moving_bodies.cpp:1925`), early-returning at
    /// the first `None` slot in `contact_slots` and using `radius_3280` as inner radius.
    pub fn find_overlap(&mut self, id: MoverId) -> Option<MoverId> {
        let (slots, center_a, ma, pa, outer_a, inner_a, pts_a, pts_cur_a, planes_a, pl_cur_a) = {
            let b = self.get(id)?;
            (
                b.item.contact_slots,
                b.item.center_3436,
                b.active_matrix(),
                b.active_inv_matrix(),
                b.item.radius_3272,
                b.item.radius_3280,
                b.first_pts.clone(),
                b.first_cursor,
                b.planes.clone(),
                b.plane_cursor,
            )
        };
        for slot in slots {
            let other_id = slot?;
            let Some(other) = self.get(other_id) else {
                continue;
            };
            let res = bodies_overlap(
                center_a,
                &ma,
                &pa,
                outer_a,
                inner_a,
                &pts_a,
                pts_cur_a,
                &planes_a,
                pl_cur_a,
                other.item.center_3436,
                &other.active_matrix(),
                &other.active_inv_matrix(),
                other.item.radius_3272,
                other.item.radius_3280,
                &other.first_pts,
                other.first_cursor,
                &other.planes,
                other.plane_cursor,
            );
            if (res.reset_a_pts_cursor || res.reset_a_planes_cursor)
                && let Some(b) = self.get_mut(id)
            {
                if res.reset_a_pts_cursor {
                    b.first_cursor = 0;
                }
                if res.reset_a_planes_cursor {
                    b.plane_cursor = 0;
                }
            }
            if (res.reset_b_pts_cursor || res.reset_b_planes_cursor)
                && let Some(o) = self.get_mut(other_id)
            {
                if res.reset_b_pts_cursor {
                    o.first_cursor = 0;
                }
                if res.reset_b_planes_cursor {
                    o.plane_cursor = 0;
                }
            }
            if res.overlap {
                return Some(other_id);
            }
        }
        None
    }

    /// Mirrors `Body_AttachedInReach` (`moving_bodies.cpp:650-676`):
    /// checks the 6 `contact_slots` (stopping on the first `None`) for bounding/inner
    /// sphere reach using `radius_3272` and `radius_3280`.
    #[must_use]
    pub fn attached_in_reach(&self, id: MoverId) -> Option<MoverId> {
        let b = self.get(id)?;
        let pos = b.pos536();
        let self_outer = b.item.radius_3272;
        let self_inner = b.item.radius_3280;
        for slot in b.item.contact_slots {
            let other_id = slot?;
            let Some(other) = self.get(other_id) else {
                continue;
            };
            let m = other.active_matrix().m;
            let c = other.item.center_3436;
            let wx = (f64::from(m[6]) * f64::from(c[2]) + f64::from(m[3]) * f64::from(c[1]))
                + f64::from(c[0]) * f64::from(m[0])
                + f64::from(m[9]);
            let wy = ((f64::from(m[1]) * f64::from(c[0]) + f64::from(m[7]) * f64::from(c[2]))
                + f64::from(m[4]) * f64::from(c[1])
                + f64::from(m[10])) as f32;
            let wz = ((f64::from(m[2]) * f64::from(c[0]) + f64::from(m[8]) * f64::from(c[2]))
                + f64::from(m[5]) * f64::from(c[1])
                + f64::from(m[11])) as f32;
            let dx = (wx - f64::from(pos[0])) as f32;
            let dy = (f64::from(wy) - f64::from(pos[1])) as f32;
            let dz = f64::from(wz) - f64::from(pos[2]);
            let sum = (f64::from(dx) * f64::from(dx) + f64::from(dy) * f64::from(dy)) + dz * dz;
            let r1 = f64::from(other.item.radius_3272) + f64::from(self_inner);
            let r2 = (f64::from(other.item.radius_3280) + f64::from(self_outer)) as f32;
            let within_inner = sum.partial_cmp(&(r1 * r1)) != Some(std::cmp::Ordering::Greater);
            let within_outer = matches!(
                sum.partial_cmp(&(f64::from(r2) * f64::from(r2))),
                None | Some(std::cmp::Ordering::Less)
            );
            if within_inner || within_outer {
                return Some(other_id);
            }
        }
        None
    }

    /// Mirrors `Body_NearestContact` (`moving_bodies.cpp:1436`).
    #[must_use]
    pub fn nearest_contact(
        &self,
        id: MoverId,
        samples: &[ContactSample],
        has_ground: bool,
        has_nb: bool,
        has_other: bool,
    ) -> Option<crate::moving_bodies::NearestContactOutput> {
        let b = self.get(id)?;
        body_nearest_contact_select(
            samples,
            b.item.scale_f400,
            b.contact_mode_3588,
            &b.first_vals,
            has_ground,
            has_nb,
            has_other,
        )
    }

    /// Mirrors `Body_SetContactMode` (`moving_bodies.cpp:794-832`):
    /// mode 0 runs up to 3 deepest-contact push-outs; if all 3 fail to clear,
    /// reverts `(room, mat500)` via `set_position` and leaves `contact_mode_3588` unchanged.
    pub fn set_contact_mode<H: SceneHost>(&mut self, id: MoverId, mut mode: i32, host: &mut H) {
        let (force_zero, cur_mode, orig_mat, orig_room) = {
            let Some(b) = self.get(id) else {
                return;
            };
            (
                b.force_mode_zero_3984,
                b.contact_mode_3588,
                b.item.mat500,
                b.item.room,
            )
        };
        if force_zero {
            mode = 0;
        }
        if mode == cur_mode {
            return;
        }
        if mode == 1 {
            if let Some(b) = self.get_mut(id) {
                b.contact_mode_3588 = 1;
            }
            return;
        }

        let mut attempts = 0;
        while attempts < 3 {
            let Some((push_dir, depth)) = self.deepest_contact(id, host) else {
                break;
            };
            let k = f64::from(depth) + 0.01;
            let Some((cur_room, old_pos, mut m1)) = self
                .get(id)
                .map(|b| (b.item.room, v3(b.pos536()), b.item.mat500))
            else {
                return;
            };
            m1.m[9] += (f64::from(push_dir[0]) * k) as f32;
            m1.m[10] += (f64::from(push_dir[1]) * k) as f32;
            m1.m[11] += (f64::from(push_dir[2]) * k) as f32;
            let new_pos = Vec3::new(m1.m[9], m1.m[10], m1.m[11]);
            let next_room = match host.query_room_transition(cur_room, old_pos, new_pos) {
                Some(r) if !r.is_null() => r,
                _ => {
                    host.on_queue_post_event_mover(id, 1);
                    cur_room
                }
            };
            self.set_position_v35(id, next_room, &m1, host);
            attempts += 1;
        }

        if attempts == 3 {
            self.set_position_v35(id, orig_room, &orig_mat, host);
            return;
        }
        if let Some(b) = self.get_mut(id) {
            b.contact_mode_3588 = mode;
        }
    }

    /// Mirrors `Body_DeepestContact` (`moving_bodies.cpp:559-586`):
    /// sweeps `first_pts` from body center against static world geometry (`sweep_points(..., 512)`)
    /// and returns `(normal, depth)` for the deepest flagged contact.
    fn deepest_contact<H: SceneHost>(
        &mut self,
        id: MoverId,
        host: &mut H,
    ) -> Option<([f32; 3], f32)> {
        let mut cs = ContactSet::default();
        if self.sweep_points(id, &Mat3x4::IDENTITY, &mut cs, 512, host) == 0 {
            return None;
        }
        let mut best = 0.0_f32;
        let mut idx = 0usize;
        for (k, sample) in cs.samples.iter().enumerate() {
            if sample.flag != 0 && crate::lt_or_unordered(best, sample.depth) {
                best = sample.depth;
                idx = k;
            }
        }
        cs.samples.get(idx).map(|s| (s.normal, best))
    }

    /// Mirrors `Body_OntoPlane` (`moving_bodies.cpp:2315-2339`):
    /// early-returns if `planes` is empty, aligns using forward `AXIS_AHEAD` (`[0, 1, 0]`),
    /// settles the hull onto the plane via `body_settle_on_plane`, updates room/out-of-world
    /// via `lookup_room_with_flag`, and commits via `set_position`.
    pub fn onto_plane<H: SceneHost>(
        &mut self,
        id: MoverId,
        plane_pt: [f32; 3],
        plane_nrm: [f32; 3],
        align: bool,
        host: &mut H,
    ) {
        let Some((settled_mat, room, old_pos)) = self.get_mut(id).and_then(|b| {
            if b.planes.is_empty() {
                return None;
            }
            let pose = body_onto_plane_pose(
                &b.item.mat500,
                b.scenery.slot_3568,
                plane_pt,
                plane_nrm,
                AXIS_AHEAD,
                align,
            );
            let settled = body_settle_on_plane(
                &pose.mat,
                &pose.inv_mat,
                plane_nrm,
                pose.lifted_pt,
                &b.planes,
                b.min_plane_dist,
                b.points_view(),
            );
            if settled.reset_pts_cursor {
                b.first_cursor = 0;
                b.active_cursor = 0;
            }
            Some((settled.out_mat, b.item.room, v3(b.pos536())))
        }) else {
            return;
        };
        let new_pos = Vec3::new(settled_mat.m[9], settled_mat.m[10], settled_mat.m[11]);
        let (found_room, out_of_world) = host.lookup_room_with_flag(room, old_pos, new_pos);
        let next_room = found_room.unwrap_or(room);
        if let Some(b) = self.get_mut(id) {
            b.item.out_of_world_b1132 = out_of_world;
        }
        self.set_position_v35(id, next_room, &settled_mat, host);
    }

    /// Mirrors `Body_SettleOnPlane` (`moving_bodies.cpp`).
    #[must_use]
    pub fn settle_on_plane(
        &self,
        id: MoverId,
        frame: &Mat3x4,
        rot_inv: &Mat3x4,
        plane_nrm: [f32; 3],
        plane_pt: [f32; 3],
    ) -> Option<crate::moving_bodies::BodySettleOnPlaneOutput> {
        let b = self.get(id)?;
        Some(body_settle_on_plane(
            frame,
            rot_inv,
            plane_nrm,
            plane_pt,
            &b.planes,
            b.min_plane_dist,
            b.points_view(),
        ))
    }

    /// Mirrors `Body_ProbeGround` (`moving_bodies.cpp:756-777`).
    pub fn probe_ground<H: SceneHost>(&mut self, id: MoverId, align: bool, host: &mut H) {
        let Some((has_planes, room, pos)) = self
            .get(id)
            .map(|b| (!b.planes.is_empty(), b.item.room, b.pos536()))
        else {
            return;
        };
        if !has_planes {
            return;
        }
        let from = Vec3::new(
            (f64::from(AXIS_UP[0]) * 5.0 + f64::from(pos[0])) as f32,
            (f64::from(AXIS_UP[1]) * 5.0 + f64::from(pos[1])) as f32,
            (f64::from(AXIS_UP[2]) * 5.0 + f64::from(pos[2])) as f32,
        );
        let to = Vec3::new(
            (f64::from(from.x) - f64::from(AXIS_UP[0]) * 100.0) as f32,
            (f64::from(from.y) - f64::from(AXIS_UP[1]) * 100.0) as f32,
            (f64::from(from.z) - f64::from(AXIS_UP[2]) * 100.0) as f32,
        );
        if let Some(hit) =
            host.query_scene(SceneQueryKind::ProbeGround, Some(id), room, from, to, 0.0)
        {
            self.onto_plane(id, arr3(hit.point), arr3(hit.normal), align, host);
        }
    }

    /// Mirrors `Body_GroundStep` (`moving_bodies.cpp:1650-1718`).
    pub fn ground_step<H: SceneHost>(&mut self, id: MoverId, k: f32, host: &mut H) {
        let dt = host.frame_time() as f32;
        let bounce_dt = host.main_view_dt() as f32;
        let gravity = arr3(host.gravity());

        let res = {
            let Some(b) = self.get(id) else {
                return;
            };
            let contacts = b.point_contact_infos();
            let inp = BodyGroundStepInput {
                dt,
                bounce_dt,
                k,
                vel: b.item.vel,
                accel: b.item.accel_v788,
                local_spin: b.item.local_spin,
                inertia: b.item.inertia_v404,
                mass: b.item.mass,
                gravity,
                mat500: b.item.mat500,
                mat596: b.item.mat596,
                q912_point: arr3(b.item.q912.point),
                q912_normal: arr3(b.item.q912.normal),
                points: b.points_view(),
                point_contacts: &contacts,
                planes: &b.planes,
            };
            body_ground_step(&inp)
        };

        if res.reset_pts_cursor
            && let Some(b) = self.get_mut(id)
        {
            b.first_cursor = 0;
            b.active_cursor = 0;
        }

        match res.kind {
            GroundStepKind::Bounced => {
                if let Some(b) = self.get_mut(id) {
                    b.item.delta_spin_488 = res.delta_spin;
                    b.item.delta_vel_476 = res.delta_vel;
                    b.item.vel = res.vel;
                    b.item.local_spin = res.local_spin;
                    b.item.world_spin = res.world_spin;
                    b.item.frame_move_3148 = res.frame_move;
                    b.item.frame_spin_3160 = res.frame_spin;
                }
            }
            GroundStepKind::Projected => {
                if check_point_xy_out_of_box(res.vel, MAX_ITEM_SPEED) {
                    host.on_fatal("Body_GroundStep projected velocity out of range");
                }
                if let Some(b) = self.get_mut(id) {
                    b.item.vel = res.vel;
                    b.item.frame_move_3148 = res.frame_move;
                }
            }
            GroundStepKind::Moved => {
                if let Some(b) = self.get_mut(id) {
                    b.item.delta_vel_476 = res.delta_vel;
                    b.item.vel = res.vel;
                }
                if res.check_tag != GroundStepCheckTag::None
                    && check_point_xy_out_of_box(res.vel, MAX_ITEM_SPEED)
                {
                    host.on_fatal("Body_GroundStep moved velocity out of range");
                }
                if res.high_speed_halve {
                    for _ in 0..2 {
                        let Some((v, w)) = self.get(id).map(|b| (b.item.vel, b.item.world_spin))
                        else {
                            return;
                        };
                        self.set_velocity(
                            id,
                            [v[0] * 0.5, v[1] * 0.5, v[2] * 0.5],
                            "Body_GroundStep halve",
                            host,
                        );
                        self.set_world_spin(id, [w[0] * 0.5, w[1] * 0.5, w[2] * 0.5]);
                    }
                }
                if let Some(b) = self.get_mut(id) {
                    if check_point_xy_out_of_box(b.item.vel, MAX_ITEM_SPEED) {
                        host.on_fatal("Body_GroundStep final velocity out of range");
                    }
                    b.item.frame_move_3148 =
                        [b.item.vel[0] * dt, b.item.vel[1] * dt, b.item.vel[2] * dt];
                }
            }
        }
    }

    /// Mirrors `Body_UpdateLying` (`moving_bodies.cpp:2594-2624`).
    pub fn update_lying<H: SceneHost>(&mut self, id: MoverId, host: &mut H) {
        let cam_mat = host.camera_matrix();
        let (flags1196, mode, pending, pos) = {
            let Some(b) = self.get(id) else {
                return;
            };
            (
                b.item.flags_1196,
                b.move_mode,
                b.pending_move_mode,
                b.pos536(),
            )
        };
        let Ok(out) = body_update_lying(flags1196, mode, pending, pos, &cam_mat) else {
            host.on_fatal("Body_UpdateLying invalid lying mode");
            return;
        };
        if let Some(b) = self.get_mut(id) {
            b.move_mode = out.mode;
            b.pending_move_mode = out.pending_mode;
        }
        let ok = match out.check {
            LyingCheckKind::None => return,
            LyingCheckKind::ContactModeZero => {
                if let Some(b) = self.get_mut(id) {
                    b.contact_mode_3588 = 1;
                }
                self.set_contact_mode(id, 0, host);
                self.get(id).is_some_and(|b| b.contact_mode_3588 == 0)
            }
            LyingCheckKind::AttachedInReach => self.attached_in_reach(id).is_none(),
        };
        if !ok {
            return;
        }
        if let Some(b) = self.get_mut(id) {
            if b.pending_move_mode == 2 {
                b.move_mode = 2;
            }
            if b.pending_move_mode == 3 {
                b.move_mode = 3;
            }
            b.pending_move_mode = 0;
        }
    }

    /// Deviation DEV-052: gently separates horizontally overlapping convex box hulls without
    /// changing velocity or kicking suspension, weighted by inverse mass and aborted if any
    /// hull vertex would hit static world geometry.
    pub(crate) fn shift_out_of_neighbour_overlap<H: SceneHost>(
        &mut self,
        id: MoverId,
        host: &mut H,
    ) -> bool {
        if let Some(b) = self.get_mut(id) {
            b.overlap_shifted = false;
        }
        let Some((
            orig_mat,
            self_center,
            self_rad,
            self_mass,
            attached,
            slots,
            room,
            self_is_tractor,
            self_is_trailer,
            on_wheel_suspension,
        )) = self.get(id).and_then(|b| {
            body_can_shift_out_of_overlap(b).then_some((
                b.item.mat500,
                b.item.center_3436,
                b.item.radius_3272,
                b.item.mass_3268,
                b.attached_body,
                b.item.contact_slots,
                b.item.room,
                b.is_tractor,
                b.is_trailer,
                b.on_wheel_suspension,
            ))
        })
        else {
            return false;
        };

        let frame_dt = host.frame_time().max(0.0);
        let max_shift = OVERLAP_PUSH_MAX_SPEED * frame_dt;
        if le_or_unordered(max_shift, 0.0) {
            return false;
        }

        let mut pose = orig_mat;
        for slot in slots {
            let Some(nb_id) = slot else {
                continue;
            };
            if nb_id == id || attached == Some(nb_id) {
                continue;
            }
            let Some((depth, normal, nb_mass, nb_shifts_itself)) =
                self.get(id).zip(self.get(nb_id)).and_then(|(b, nb)| {
                    if !body_can_shift_out_of_overlap(nb) {
                        return None;
                    }
                    // Keep fifth-wheel approach and post-unhitch clearance unobstructed for
                    // tractor <-> semitrailer pairs (matching `box_point_contacts`).
                    if (self_is_tractor && nb.is_trailer) || (self_is_trailer && nb.is_tractor) {
                        return None;
                    }
                    let nb_pose = nb.active_matrix();
                    let apart = transform_pt_mat(&pose, self_center)
                        - transform_pt_mat(&nb_pose, nb.item.center_3436);
                    let reach = f64::from(self_rad) + f64::from(nb.item.radius_3272);
                    if apart.length_sq() > reach * reach {
                        return None;
                    }
                    let (d, n) = find_hull_penetration(b, &pose, nb, &nb_pose)?;
                    Some((
                        d,
                        n,
                        nb.item.mass_3268,
                        body_shifts_out_of_overlap_itself(nb),
                    ))
                })
            else {
                continue;
            };

            if le_or_unordered(f64::from(depth), OVERLAP_SLOP)
                || f64::from(normal.z).abs() > OVERLAP_MAX_NORMAL_Z
            {
                continue;
            }
            let fx = f64::from(normal.x);
            let fy = f64::from(normal.y);
            let flen = openkor_math::safe_sqrt(fx * fx + fy * fy);
            if flen <= 1.0e-6 {
                continue;
            }
            let share = if nb_shifts_itself {
                let inv_self = 1.0 / f64::from(self_mass.max(1.0));
                let inv_nb = 1.0 / f64::from(nb_mass.max(1.0));
                (inv_self / (inv_self + inv_nb))
                    .clamp(OVERLAP_MIN_MUTUAL_SHARE, OVERLAP_MAX_MUTUAL_SHARE)
            } else {
                1.0
            };
            let push = (f64::from(depth) - OVERLAP_SLOP) * OVERLAP_PUSH_FRACTION * share;
            pose.m[9] += (fx / flen * push) as f32;
            pose.m[10] += (fy / flen * push) as f32;
        }

        let mut dx = f64::from(pose.m[9]) - f64::from(orig_mat.m[9]);
        let mut dy = f64::from(pose.m[10]) - f64::from(orig_mat.m[10]);
        let size = openkor_math::safe_sqrt(dx * dx + dy * dy);
        if le_or_unordered(size, 0.0) {
            return false;
        }
        if size > max_shift {
            let s = max_shift / size;
            dx *= s;
            dy *= s;
        }
        let clamped_len = openkor_math::safe_sqrt(dx * dx + dy * dy);
        let reach_scale = (clamped_len + OVERLAP_SLOP) / clamped_len;
        let reach = Vec3::new((dx * reach_scale) as f32, (dy * reach_scale) as f32, 0.0);

        let orig_pos = Vec3::new(orig_mat.m[9], orig_mat.m[10], orig_mat.m[11]);
        let body_up = [orig_mat.m[6], orig_mat.m[7], orig_mat.m[8]];
        const MAX_PTS: usize = crate::moving_bodies::MAX_BODY_FIRST_POINTS;
        const WHEEL_POINT_SUPPORT_COS: f64 = 0.5;
        let mut pts = [([0.0_f32; 3], false); MAX_PTS];
        let mut pt_count = 0usize;
        if let Some(b) = self.get(id) {
            for (i, &pt) in b.first_pts.iter().take(MAX_PTS).enumerate() {
                let is_wheel_pt = on_wheel_suspension && b.first_vals.get(i).copied() == Some(3);
                pts[pt_count] = (pt, is_wheel_pt);
                pt_count += 1;
            }
        }
        let blocks_shift = |qh: Option<SceneQueryHit>, is_wheel_pt: bool| -> bool {
            let Some(h) = qh.filter(|h| (h.raw_flags & 1) != 0) else {
                return false;
            };
            if is_wheel_pt {
                let up_dot = f64::from(h.normal.x) * f64::from(body_up[0])
                    + f64::from(h.normal.y) * f64::from(body_up[1])
                    + f64::from(h.normal.z) * f64::from(body_up[2]);
                if up_dot > WHEEL_POINT_SUPPORT_COS {
                    return false;
                }
            }
            true
        };
        for &(pt, is_wheel_pt) in &pts[..pt_count] {
            let top = transform_pt_mat(&orig_mat, pt);
            let bottom = top + reach;
            let hit_room = host
                .query_room_transition(room, orig_pos, top)
                .unwrap_or(room);
            if blocks_shift(
                host.query_scene(
                    SceneQueryKind::HullScene,
                    Some(id),
                    hit_room,
                    top,
                    bottom,
                    0.0,
                ),
                is_wheel_pt,
            ) {
                return false;
            }
            if blocks_shift(
                host.query_scene(
                    SceneQueryKind::HullSceneFallback,
                    Some(id),
                    hit_room,
                    top,
                    bottom,
                    0.0,
                ),
                is_wheel_pt,
            ) {
                return false;
            }
        }

        let new_pos = Vec3::new(
            (f64::from(orig_mat.m[9]) + dx) as f32,
            (f64::from(orig_mat.m[10]) + dy) as f32,
            orig_mat.m[11],
        );
        let (found_room, out_of_world) = host.lookup_room_with_flag(room, orig_pos, new_pos);
        if let Some(b) = self.get_mut(id) {
            b.item.mat500.m[9] = new_pos.x;
            b.item.mat500.m[10] = new_pos.y;
            b.item.mat596 = b.item.mat500.inverse();
            b.item.room = found_room.unwrap_or(room);
            b.item.out_of_world_b1132 = out_of_world;
            b.overlap_shifted = true;
            return true;
        }
        false
    }

    /// Mirrors `MovingBody_Settle` (`moving_bodies.cpp:2645-2707`).
    pub fn settle_body<H: SceneHost>(&mut self, id: MoverId, host: &mut H) {
        let shifted_out_of_overlap = if self.collision_patches() {
            self.shift_out_of_neighbour_overlap(id, host)
        } else {
            false
        };
        let frame_dt = host.frame_time();
        let has_lateral_item_contact = self.collision_patches()
            && self.get(id).is_some_and(|b| {
                f64::from(b.item.q912.normal.z).abs() <= REST_RAY_MIN_NORMAL_Z
                    && b.item.q912.hit_mover.is_some_and(|m| self.get(m).is_some())
            });
        let res = {
            let Some(b) = self.get(id) else {
                return;
            };
            let contacts = b.point_contact_infos();
            let inp = MovingBodySettleInput {
                vel: b.item.vel,
                spin: b.item.local_spin,
                ground: b.item.flags_892 as i32,
                flags1196: b.item.flags_1196,
                move_mode: b.move_mode,
                size_f400: b.item.scale_f400,
                frame_dt,
                mat500: b.item.mat500,
                rest_pos: b.pos584(),
                q912_normal: arr3(b.item.q912.normal),
                q912_has_obj: b.item.q912.hit_mover.is_some(),
                up_axis: AXIS_UP,
                planes: &b.planes,
                points: b.points_view(),
                point_contacts: &contacts,
            };
            moving_body_settle(&inp)
        };

        if res.reset_pts_cursor
            && let Some(b) = self.get_mut(id)
        {
            b.first_cursor = 0;
            b.active_cursor = 0;
        }

        match res.branch {
            BodySettleBranch::UprightProbe => {
                if let Some(b) = self.get_mut(id) {
                    b.item.mat500 = res.upright_mat;
                }
                self.probe_ground(id, false, host);
            }
            BodySettleBranch::PlaceCurrent => {
                if let Some((room, m500)) = self.get(id).map(|b| (b.item.room, b.item.mat500)) {
                    self.set_position_v35(id, room, &m500, host);
                }
            }
            BodySettleBranch::RestPose => {
                // Deviation DEV-052: skip `RestPose` rollback on lateral mover contacts or when
                // horizontal overlap separation shifted the body so cars do not freeze at a neighbor's side.
                if self.collision_patches() && (has_lateral_item_contact || shifted_out_of_overlap)
                {
                    if let Some((room, m500)) = self.get(id).map(|b| (b.item.room, b.item.mat500)) {
                        self.set_position_v35(id, room, &m500, host);
                    }
                } else {
                    let Some((saved_room, mat548, flags1196, room, q912_nrm_z, ground, q912_mover)) =
                        self.get(id).map(|b| {
                            (
                                b.item.saved_room,
                                b.item.mat548,
                                b.item.flags_1196,
                                b.item.room,
                                f64::from(b.item.q912.normal.z),
                                b.item.flags_892,
                                b.item.q912.hit_mover,
                            )
                        })
                    else {
                        return;
                    };
                    self.set_position_v35(id, saved_room, &mat548, host);
                    if (flags1196 & 2) != 0 {
                        match res.rest_probe {
                            BodyRestProbeKind::None => {}
                            BodyRestProbeKind::ProbeGround => {
                                self.probe_ground(id, false, host);
                            }
                            BodyRestProbeKind::RayCast => {
                                if let Some(probe) = host.query_scene(
                                    SceneQueryKind::RestRay,
                                    Some(id),
                                    room,
                                    v3(res.ray_from),
                                    v3(res.ray_to),
                                    0.0,
                                ) {
                                    // Retail checks `probe.pb116 == NULL` and `q912.normal.z > 0.6` (`moving_bodies.cpp:2690`).
                                    // `probe.hit_node` holds portal neighbor room (`pb104`), not a moving body.
                                    if probe.hit_mover.is_none()
                                        && q912_nrm_z > REST_RAY_MIN_NORMAL_Z
                                    {
                                        self.onto_plane(
                                            id,
                                            arr3(probe.point),
                                            arr3(probe.normal),
                                            false,
                                            host,
                                        );
                                    }
                                }
                            }
                        }
                        if (ground == 0 || q912_mover.is_none())
                            && let Some(b) = self.get_mut(id)
                        {
                            b.item.settled_1192 = 1;
                        }
                    }
                }
            }
            BodySettleBranch::NormalStep => {
                if res.damp_vel {
                    self.set_velocity(id, res.damped_vel, "MovingBody_Settle", host);
                }
                if let Some((room, m500)) = self.get(id).map(|b| (b.item.room, b.item.mat500)) {
                    self.set_position_v35(id, room, &m500, host);
                }
            }
        }

        let flag_6f6568 = self.race.flag_6f6568;
        if let Some(b) = self.get_mut(id) {
            if flag_6f6568 {
                b.item.flags_892 |= 32;
            }
            b.item.flags_896 = i32::from(b.item.flags_896 != 0 || b.item.flags_892 != 0);
            b.item.flags_900 = b.item.flags_892;
        }
    }

    // -----------------------------------------------------------------------
    // MovingItem Flight, Frame, Step, Settle, Bounce, Rest & KnockOver (`moving_items.cpp`)
    // -----------------------------------------------------------------------

    /// Mirrors `Item_GroundNormal` (`moving_items.cpp:1024-1066`):
    /// probes vertically around `pos536`, caching hit point/normal in `v1164`/`v1176`.
    /// Mirrors `Item_GroundNormal` (`moving_items.cpp:1024-1066`):
    /// reuses cached `(v1164, v1176)` while within `scale_f400 * 1.5` sq-dist of `pos536`,
    /// otherwise probes `p -> p - 10 * scale_f400 * up` (skip = none), falling back to
    /// `p + 100 * up -> p - 100 * up`.
    pub fn ground_normal<H: SceneHost>(&mut self, id: MoverId, host: &mut H) -> [f32; 3] {
        const CACHE_SCALE: f64 = f64::from_bits(0x3ff8_0000_0000_0000); // 1.5
        const FALLBACK_DIST: f32 = f32::from_bits(0x42c8_0000); // 100.0
        let Some((room, pos, scale_r, cached_pt, cached_nrm)) = self.get(id).map(|b| {
            (
                b.item.room,
                b.pos536(),
                b.item.scale_f400,
                b.item.v1164,
                b.item.v1176,
            )
        }) else {
            return AXIS_UP;
        };
        let fdx = (f64::from(cached_pt[0]) - f64::from(pos[0])) as f32;
        let fdy = (f64::from(cached_pt[1]) - f64::from(pos[1])) as f32;
        let dz = f64::from(cached_pt[2]) - f64::from(pos[2]);
        let dist_sq = f64::from(fdx) * f64::from(fdx) + f64::from(fdy) * f64::from(fdy) + dz * dz;
        if f64::from(scale_r) * CACHE_SCALE > dist_sq {
            return cached_nrm;
        }
        let r = f64::from(scale_r);
        let ux = (f64::from(AXIS_UP[0]) * r) as f32;
        let uy = (f64::from(AXIS_UP[1]) * r) as f32;
        let uz = r * f64::from(AXIS_UP[2]);
        let a = (f64::from(ux) * 10.0) as f32;
        let b_y = (f64::from(uy) * 10.0) as f32;
        let c = uz * 10.0;
        let p_v = v3(pos);
        let from_down = Vec3::new(
            (f64::from(pos[0]) - f64::from(a)) as f32,
            (f64::from(pos[1]) - f64::from(b_y)) as f32,
            (f64::from(pos[2]) - c) as f32,
        );
        if let Some(hit) =
            host.query_scene(SceneQueryKind::GroundRay, None, room, p_v, from_down, 0.0)
        {
            if let Some(b) = self.get_mut(id) {
                b.item.v1164 = arr3(hit.point);
                b.item.v1176 = arr3(hit.normal);
            }
            return arr3(hit.normal);
        }
        let vx = f64::from(AXIS_UP[0]) * f64::from(FALLBACK_DIST);
        let vy = (f64::from(AXIS_UP[1]) * f64::from(FALLBACK_DIST)) as f32;
        let vz = (f64::from(AXIS_UP[2]) * f64::from(FALLBACK_DIST)) as f32;
        let below = Vec3::new(
            (f64::from(pos[0]) - vx) as f32,
            (f64::from(pos[1]) - f64::from(vy)) as f32,
            (f64::from(pos[2]) - f64::from(vz)) as f32,
        );
        let to = Vec3::new(
            (f64::from(pos[0]) + vx as f32 as f64) as f32,
            (f64::from(pos[1]) + f64::from(vy)) as f32,
            (f64::from(pos[2]) + f64::from(vz)) as f32,
        );
        if let Some(hit) = host.query_scene(SceneQueryKind::GroundRay, None, room, to, below, 0.0) {
            if let Some(b) = self.get_mut(id) {
                b.item.v1164 = arr3(hit.point);
                b.item.v1176 = arr3(hit.normal);
            }
            arr3(hit.normal)
        } else {
            cached_nrm
        }
    }

    /// Mirrors `Item_Rest` (`moving_items.cpp:1307-1323`).
    pub fn item_rest<H: SceneHost>(&mut self, id: MoverId, host: &mut H) {
        let should_sleep = self
            .get(id)
            .is_some_and(|b| b.item.settled_1192 != 0 && b.item.flags_892 != 0);
        if should_sleep {
            if let Some(b) = self.get_mut(id) {
                b.item.state_1200 = 0;
            }
            return;
        }
        if let Some(b) = self.get_mut(id) {
            b.item.delta_vel_476 = [0.0; 3];
            b.item.delta_spin_488 = [0.0; 3];
            b.item.flags_892 = 0;
        }
        self.dispatch_find_neighbours(id);
        if let Some(b) = self.get_mut(id) {
            b.item.settled_1192 = 0;
            b.item.state_1200 = 1;
        }
        host.on_queue_post_event_mover(id, 1);
    }

    /// Mirrors `MovingItem_Fly` (`moving_items.cpp:590`).
    pub fn moving_item_fly<H: SceneHost>(&mut self, id: MoverId, host: &mut H) {
        let dt = host.frame_time();
        let Some(b) = self.get_mut(id) else {
            return;
        };
        let a = dt * f64::from(b.item.accel_v788[0]);
        let by = (dt * f64::from(b.item.accel_v788[1])) as f32;
        let bz = (dt * f64::from(b.item.accel_v788[2])) as f32;
        b.item.vel[0] = (a + f64::from(b.item.vel[0])) as f32;
        b.item.vel[1] = (f64::from(by) + f64::from(b.item.vel[1])) as f32;
        b.item.vel[2] = (f64::from(bz) + f64::from(b.item.vel[2])) as f32;
        for k in 0..3 {
            b.item.frame_move_3148[k] = (dt * f64::from(b.item.vel[k])) as f32;
            b.item.frame_spin_3160[k] = (dt * f64::from(b.item.local_spin[k])) as f32;
        }
        if check_point_xy_out_of_box(b.item.vel, MAX_ITEM_SPEED) {
            host.on_fatal("MovingItem_Fly velocity out of range");
        }
    }

    /// Deviation DEV-052: projects remaining substep translation out of hit-mover contact
    /// normals so vehicles slide tangentially along a neighbor instead of exhausting substeps.
    fn exclude_step_into_item_contacts(&mut self, id: MoverId) {
        let Some((last_idx, pos1792, queries, mut frame_move)) = self.get(id).map(|b| {
            (
                b.item.hist_idx_1432.min(4),
                Vec3::new(
                    b.item.mat1792.m[9],
                    b.item.mat1792.m[10],
                    b.item.mat1792.m[11],
                ),
                b.item.step_queries,
                v3(b.item.frame_move_3148),
            )
        }) else {
            return;
        };
        for q in &queries[..=last_idx] {
            if !q.hit_mover.is_some_and(|m| self.get(m).is_some()) {
                continue;
            }
            let mut n = q.normal;
            if (q.point - pos1792).dot(n) > 0.0 {
                n = -n;
            }
            let into = frame_move.dot(n);
            if into < 0.0 {
                frame_move -= n.scale(into as f32);
            }
        }
        if let Some(b) = self.get_mut(id) {
            b.item.frame_move_3148 = arr3(frame_move);
        }
    }

    /// Mirrors `Item_FlightSpeeds` (`moving_items.cpp:1003-1011`):
    /// passes `(flight_dt_1448, step_dt_1452)` and stores `out.spin_len` in `spin_len_1444`.
    pub fn flight_speeds(&mut self, id: MoverId) {
        let patches = self.collision_patches();
        let Some(b) = self.get_mut(id) else {
            return;
        };
        let out = item_flight_speeds(
            b.item.on_rail_1676,
            b.item.flight_dt_1448,
            b.item.step_dt_1452,
            b.item.vel,
            b.item.local_spin,
            b.item.frame_move_3148,
            b.item.flags_1436,
            b.item.flags_892 as i32,
            arr3(b.item.q912.normal),
        );
        b.item.frame_move_3148 = out.frame_move;
        b.item.frame_spin_3160 = out.frame_spin;
        b.item.spin_len_1444 = out.spin_len;
        if patches {
            self.exclude_step_into_item_contacts(id);
        }
    }

    /// Mirrors `Item_EndLeg` (`moving_items.cpp:1575-1609`).
    /// Returns `done` (`true` when `hist_idx > max_hist + extra_hist` and leg fell back to `mat548`,
    /// or `mat1792` under DEV-052 when stopped by a live mover contact).
    pub fn end_leg<H: SceneHost>(&mut self, id: MoverId, host: &mut H) -> bool {
        let patches = self.collision_patches();
        let Some((
            hist_idx,
            limit,
            saved_room,
            step_room,
            pos584,
            mat1696,
            mat1792,
            mat548,
            vel,
            world_spin,
            inertia,
            q912_mover,
        )) = self.get(id).map(|b| {
            (
                b.item.hist_idx_1432,
                b.item.max_hist_1680 + b.item.extra_hist_1684,
                b.item.saved_room,
                b.item.step_room,
                v3(b.pos584()),
                b.item.mat1696,
                b.item.mat1792,
                b.item.mat548,
                b.item.vel,
                b.item.world_spin,
                b.item.inertia_v404,
                b.item.q912.hit_mover,
            )
        })
        else {
            return false;
        };

        let has_live_mover_contact = patches && q912_mover.is_some_and(|m| self.get(m).is_some());
        let (done, commit_oow, next_room, out_of_world, chosen_mat, new_speed) =
            if hist_idx <= limit {
                let new_pos = Vec3::new(mat1696.m[9], mat1696.m[10], mat1696.m[11]);
                let (found, oow) = host.lookup_room_with_flag(saved_room, pos584, new_pos);
                (
                    false,
                    true,
                    found.unwrap_or(saved_room),
                    oow,
                    mat1696,
                    Some(v3(vel).length() as f32),
                )
            } else if has_live_mover_contact {
                // Deviation DEV-052: commit last safe pre-contact pose (`mat1792`) instead of
                // rolling back to frame-start `mat548` when substep budget expires on a mover.
                let new_pos = Vec3::new(mat1792.m[9], mat1792.m[10], mat1792.m[11]);
                let (found, oow) = host.lookup_room_with_flag(saved_room, pos584, new_pos);
                (
                    true,
                    true,
                    found.unwrap_or(step_room),
                    oow,
                    mat1792,
                    Some(v3(vel).length() as f32),
                )
            } else {
                (true, false, saved_room, false, mat548, None)
            };

        let out = item_end_leg(&chosen_mat, world_spin, inertia);
        if let Some(b) = self.get_mut(id) {
            b.item.room = next_room;
            if commit_oow {
                b.item.out_of_world_b1132 = out_of_world;
            }
            if let Some(spd) = new_speed {
                b.item.speed_888 = spd;
            }
            b.item.mat500 = chosen_mat;
            b.item.mat596 = out.mat596;
            b.item.local_spin = out.local_spin;
            b.item.world_spin = out.world_spin;
        }
        self.set_world_spin(id, out.world_spin);
        if let Some(b) = self.get_mut(id) {
            b.item.delta_vel_476 = [0.0; 3];
            b.item.delta_spin_488 = [0.0; 3];
            b.item.thrown_1420 = 0;
        }
        self.make_out(id, host);
        done
    }

    /// Mirrors `MovingItem_PointBounce` (`moving_items.cpp:2226`) using
    /// [`openkor_physics::chassis_step::body_moving_point_impulse`].
    pub fn point_bounce<H: SceneHost>(
        &mut self,
        id: MoverId,
        pa: [f32; 3],
        nb: [f32; 3],
        host: &mut H,
    ) {
        let Some((m3172, mass, friction, old_vel, old_spin, inertia)) = self.get(id).map(|b| {
            (
                b.item.mat3172,
                b.item.mass_3268,
                b.item.friction_1428,
                b.item.vel,
                b.item.local_spin,
                b.item.inertia_3288,
            )
        }) else {
            return;
        };
        let m_inv = m3172.inverse();
        let imp = body_moving_point_impulse(&MovingPointImpulseInput {
            pa: v3(pa),
            nb: v3(nb),
            ma: m3172,
            mb: m_inv,
            k24: mass,
            k28: friction,
            k32: 1.0,
            pc: v3(old_vel),
            vc: v3(old_spin),
            ic: v3(inertia),
        });
        // Deviation DEV-052: reduce tangential wall friction from retail 2.0 to 0.35 on
        // vertical walls (`|nb.z| < 0.5`), preserving retail 2.0 on ground and overturned roofs.
        let final_vel = if self.collision_patches() && f64::from(nb[2]).abs() < 0.5 {
            point_bounce_friction_mu(
                old_vel,
                arr3(imp.out_p),
                nb,
                mass,
                VERTICAL_WALL_FRICTION_MU,
            )
        } else {
            point_bounce_friction(old_vel, arr3(imp.out_p), nb, mass)
        };
        self.set_velocity(id, final_vel, "MovingItem_PointBounce", host);
        self.set_spin(id, arr3(imp.out_v), "MovingItem_PointBounce", host);
    }

    /// Mirrors `MovingItem_Contact` (`moving_items.cpp:614`) using
    /// [`openkor_physics::chassis_step::body_fixed_point_impulse`].
    pub fn fixed_point_contact<H: SceneHost>(
        &mut self,
        id: MoverId,
        pt: [f32; 3],
        nrm: [f32; 3],
        host: &mut H,
    ) {
        let Some((m3172, vel, spin, inertia, mass, bounce)) = self.get(id).map(|b| {
            (
                b.item.mat3172,
                b.item.vel,
                b.item.local_spin,
                b.item.inertia_3288,
                b.item.mass_3268,
                b.item.bounce_1424,
            )
        }) else {
            return;
        };
        let imp = body_fixed_point_impulse(&FixedPointImpulseInput {
            ma: m3172,
            vel: v3(vel),
            spin: v3(spin),
            ic: v3(inertia),
            pt: v3(pt),
            nrm: v3(nrm),
            k36: mass,
            k40: bounce,
            k44: 0.0,
            axis_x: AXIS_X,
            axis_y: AXIS_Y,
        });
        self.set_velocity(id, arr3(imp.out_v), "MovingItem_Contact", host);
        self.set_spin(id, arr3(imp.out_w), "MovingItem_Contact", host);
    }

    /// Mirrors `MovingItem_BodyContact` (`moving_items.cpp:2257`).
    /// Mirrors `MovingItem_BodyContact` (`moving_items.cpp:1580-1634`) with immediate vcall 41 (`on_hit`) dispatch.
    pub fn body_contact_with_hit<H: SceneHost>(
        &mut self,
        id: MoverId,
        contact: &SceneQueryHit,
        fl: u32,
        k: f32,
        host: &mut H,
        on_hit: &mut dyn FnMut(&mut Self, MoverId, Vec3, Vec3, &mut H),
    ) {
        let other = contact
            .hit_mover
            .or_else(|| self.find_by_host_node(contact.hit_node));
        let Some(other_id) = other else {
            self.point_bounce(id, arr3(contact.point), arr3(contact.normal), host);
            return;
        };
        let Some(other_type) = self.get(other_id).map(|b| b.item.body_type_392) else {
            self.point_bounce(id, arr3(contact.point), arr3(contact.normal), host);
            return;
        };
        if other_type != 1 && other_type != 2 {
            self.point_bounce(id, arr3(contact.point), arr3(contact.normal), host);
            return;
        }
        if (fl & 0x0800_0000) != 0
            && let Some(other_mat1) = self.get(other_id).map(MovingBodyState::active_matrix)
        {
            let m3172 = body_contact_motion_frame(&contact.rel_mat, &other_mat1, k);
            if let Some(ob) = self.get_mut(other_id) {
                ob.item.mat3172 = m3172;
            }
        }
        self.resolve_bodies_impulse(
            id,
            other_id,
            arr3(contact.point),
            arr3(contact.normal),
            host,
        );
        if other_type == 2 {
            self.activate_all_points(other_id);
        }
        let dt = host.frame_time() as f32;
        let _ = self.item_send_contact_with_hit(id, other_id, contact, dt, host, on_hit);
        let now = host.game_time() as f32;
        if let Some(b) = self.get_mut(id) {
            b.item.last_body_contact_3144 = now;
        }
    }
}
