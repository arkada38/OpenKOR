use crate::cab::{AXIS_Y, CabFleet, HitchBridge, HitchPairParams};
use crate::catalog::CarCatalog;
use crate::copter::CopterManager;
use crate::fleet::MoverFleet;
use crate::host::{HostNodeHandle, SceneHost};
use crate::ids::{CabId, MoverId, TruckCarId};
use crate::object_ids::{matrix_from_pose, matrix_to_angles};
use crate::player_view::VehicleHost;
use crate::truck_world::{HistoryRegistry, StartupRuntime, WeatherRuntime};
use crate::world_math::angle_f2pi;
use crate::{arr3, lt_or_unordered, v3};
use openkor_ai::host::AiHost;
use openkor_ai::world::AiWorld;
use openkor_math::{Mat3x4, Vec3};
use openkor_physics::collision_solver::CollisionSolverMode;
use openkor_physics::hitch::{ExactJointRequest, ExactJointResponse};
use openkor_physics::vehicle_engine::{
    AttachPostFields, AttachPreFields, HitchLifecycleHost, TakerHost, TractorUnhitchFields,
    TrailerUnhitchPreFields, attach_vehicle, find_taker, unhitch_tractor, unhitch_trailer,
};

use super::registry::VehicleFleet;
use super::types::{
    INV_TWELVE_F32, VehicleKind, body_pair_impulse, car_type_record, rotate_dir_mat,
    transform_point_mat,
};

const THREE_QUARTER_PI_F64: f64 = f64::from_bits(0x4002_d97c_7f33_21d2); // 3*pi/4
const HITCH_DIST_SQ_MAX: f64 = 100.0;
const HITCH_HEIGHT_MAX: f64 = f64::from_bits(0x3fd3_3333_3333_3333); // 0.3
const HITCH_FWD_DOT_MIN: f64 = f64::from_bits(0x3fc9_9999_9999_999a); // 0.2

impl VehicleFleet {
    // -----------------------------------------------------------------------
    // Articulated Tractor-Trailer Hitching (Task Group 4)
    // -----------------------------------------------------------------------

    /// Computes body-space hitch anchor for a tractor or trailer (`tc[156]` / `tt[168] + tc[204]*Y`).
    pub(crate) fn hitch_anchors_local(
        &self,
        tractor: TruckCarId,
        trailer: TruckCarId,
        fleet: &MoverFleet,
        catalog: &CarCatalog,
    ) -> Option<(Vec3, Vec3)> {
        let tr = self.get(tractor)?;
        let tl = self.get(trailer)?;
        let tc = car_type_record(catalog, tr.car_type)?;
        let tt = car_type_record(catalog, tl.car_type)?;
        let tr_body = fleet.get(tr.body)?;
        let tl_body = fleet.get(tl.body)?;
        let p_tr = transform_point_mat(&tr_body.item.mat692, v3(tc.tractor_pt));
        let tl_raw = v3(tt.trailer_pt) + AXIS_Y.scale(tc.hitch_z);
        let p_tl = transform_point_mat(&tl_body.item.mat692, tl_raw);
        Some((p_tr, p_tl))
    }

    /// Retail `Trailer_HitchCheck` (`vehicle.cpp:7342`): returns `0` if hitchable, else `1..=7`.
    #[must_use]
    pub fn trailer_hitch_check(
        &self,
        tractor: TruckCarId,
        trailer: TruckCarId,
        fleet: &MoverFleet,
        catalog: &CarCatalog,
    ) -> i32 {
        let (Some(tr), Some(tl)) = (self.get(tractor), self.get(trailer)) else {
            return 1;
        };
        if tr.kind != VehicleKind::Tractor || tl.kind != VehicleKind::Trailer {
            return 2;
        }
        if tr.cab.is_none() || tl.cab.is_none() {
            return 3;
        }
        if tr.hitch_partner.is_some() {
            return 4;
        }
        let (Some(tr_body), Some(tl_body)) = (fleet.get(tr.body), fleet.get(tl.body)) else {
            return 1;
        };
        let Some((p_tr_loc, p_tl_loc)) = self.hitch_anchors_local(tractor, trailer, fleet, catalog)
        else {
            return 1;
        };
        let m_tr = tr_body.active_matrix();
        let m_tl = tl_body.active_matrix();
        let ha = transform_point_mat(&m_tr, p_tr_loc);
        let hb = transform_point_mat(&m_tl, p_tl_loc);
        if (ha - hb).length_sq() > HITCH_DIST_SQ_MAX {
            return 5;
        }
        let dz = f64::from(p_tl_loc.z - tl.rest_height_21048)
            - f64::from(p_tr_loc.z - tr.rest_height_21048);
        if dz.abs() > HITCH_HEIGHT_MAX {
            return 6;
        }
        let fwd_tr = rotate_dir_mat(&m_tr, AXIS_Y);
        let fwd_tl = rotate_dir_mat(&m_tl, AXIS_Y);
        if fwd_tr.dot(fwd_tl) < HITCH_FWD_DOT_MIN {
            return 7;
        }
        0
    }

    /// Retail `Car_HitchImpulse` (`vehicle.cpp:7481`): resolves coupled velocity/angular-momentum
    /// impulse between a tractor and its hitched trailer using `body_pair_impulse`.
    pub fn car_hitch_impulse<H: SceneHost>(
        &mut self,
        tractor: TruckCarId,
        fleet: &mut MoverFleet,
        catalog: &CarCatalog,
        host: &mut H,
    ) {
        let Some((i21888, trailer_opt, tr_body_id, tr_hitch_pos, tr_hitch_ang)) =
            self.get(tractor).map(|v| {
                (
                    v.hitch.i21888,
                    v.hitch_partner,
                    v.body,
                    v.hitch.hitch_pos,
                    v.hitch.hitch_ang,
                )
            })
        else {
            return;
        };
        let Some(trailer) = trailer_opt else {
            return;
        };
        if i21888 == 0 {
            return;
        }
        if let Some(tr) = self.get_mut(tractor) {
            tr.hitch.i21888 = 0;
        }
        let (tl_body_id, tl_hitch_pos, tl_hitch_ang) = match self.get_mut(trailer) {
            Some(tl) => {
                tl.hitch.i21884 = 0;
                (tl.body, tl.hitch.hitch_pos, tl.hitch.hitch_ang)
            }
            None => return,
        };
        let Some((p_tr_loc, p_tl_loc)) = self.hitch_anchors_local(tractor, trailer, fleet, catalog)
        else {
            return;
        };
        let (Some(tb), Some(lb)) = (fleet.get(tr_body_id), fleet.get(tl_body_id)) else {
            return;
        };
        let va_in = v3(tb.item.inertia_3288);
        let vb_in = v3(lb.item.inertia_3288);
        let pl = rotate_dir_mat(&tb.item.mat1792, p_tr_loc);
        let ql = rotate_dir_mat(&lb.item.mat1792, p_tl_loc);
        let wa = rotate_dir_mat(
            &tb.item.mat1792,
            Vec3::new(
                tr_hitch_ang.x * va_in.x,
                tr_hitch_ang.y * va_in.y,
                tr_hitch_ang.z * va_in.z,
            ),
        );
        let wb = rotate_dir_mat(
            &lb.item.mat1792,
            Vec3::new(
                tl_hitch_ang.x * vb_in.x,
                tl_hitch_ang.y * vb_in.y,
                tl_hitch_ang.z * vb_in.z,
            ),
        );
        let req = ExactJointRequest {
            tractor_mass: tb.item.mass_3268,
            trailer_mass: lb.item.mass_3268,
            r_t: pl,
            r_r: ql,
            vel_t: tr_hitch_pos,
            vel_r: tl_hitch_pos,
            spin_t: wa,
            spin_r: wb,
            mat_t: tb.item.mat1792,
            mat_r: lb.item.mat1792,
            inv_mat_t: tb.item.mat1840,
            inv_mat_r: lb.item.mat1840,
            inertia_t: va_in,
            inertia_r: vb_in,
        };
        let resp = body_pair_impulse(&req, self.globals.pair_impulse_mode_67a4a8);
        fleet.set_velocity(tr_body_id, arr3(resp.out_vel_t), "Car_HitchImpulse", host);
        fleet.set_world_spin(tr_body_id, arr3(resp.out_spin_t));
        fleet.set_velocity(tl_body_id, arr3(resp.out_vel_r), "Car_HitchImpulse", host);
        fleet.set_world_spin(tl_body_id, arr3(resp.out_spin_r));
    }

    /// Retail `Hitch_Align` (`vehicle.cpp:8372`): checks hard yaw/pitch/roll detach limits
    /// (`3*pi/4`, `pi/4`) with `A`-before-`B` early-out, applies mass-weighted `Mat3x4::look_at`
    /// yaw bend, normal/tangential velocity & shared-inertia spin damping, and trailer roll clamping.
    /// Returns `true` if detached.
    #[allow(clippy::too_many_arguments)]
    pub fn hitch_align<H: SceneHost>(
        &self,
        tractor: TruckCarId,
        trailer: TruckCarId,
        m1: &mut Mat3x4,
        m2: &mut Mat3x4,
        fleet: &MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        host: &mut H,
    ) -> bool {
        fn hc_angles(a: &Mat3x4, b: &Mat3x4) -> [f64; 3] {
            let mut m = (*a) * b.inverse();
            m.m[9] = 0.0;
            m.m[10] = 0.0;
            m.m[11] = 0.0;
            let raw = matrix_to_angles(&m);
            [
                angle_f2pi(raw[3] as f32).map_or(raw[3], f64::from),
                angle_f2pi(raw[4] as f32).map_or(raw[4], f64::from),
                angle_f2pi(raw[5] as f32).map_or(raw[5], f64::from),
            ]
        }

        let lim_pr = f64::from_bits(0x3fe9_21fb_5444_2d18); // pi/4
        let yaw_lim = f64::from(self.globals.hitch_yaw_limit_67a4b0);
        let roll_lim = f64::from(self.globals.hitch_roll_limit_67a4b4);

        let a_ang = hc_angles(m2, m1);
        let a1 = a_ang[0].abs();
        if a1 > THREE_QUARTER_PI_F64 || a_ang[1].abs() > lim_pr {
            return true;
        }
        let a3 = a_ang[2].abs();
        if a3 > lim_pr {
            return true;
        }
        if yaw_lim > a1 && a3 < roll_lim {
            return false;
        }

        let b_ang = hc_angles(m1, m2);
        let b1 = b_ang[0].abs();
        if b1 > THREE_QUARTER_PI_F64 || b_ang[1].abs() > lim_pr {
            return true;
        }
        let b3 = b_ang[2].abs();
        if b3 > lim_pr {
            return true;
        }
        if b1 < yaw_lim && b3 < roll_lim {
            return false;
        }

        let (Some(tr), Some(tl)) = (self.get(tractor), self.get(trailer)) else {
            return false;
        };
        let (Some(tr_cab), Some(tl_cab)) = (tr.cab, tl.cab) else {
            return false;
        };
        let (Some(tb), Some(lb)) = (fleet.get(tr.body), fleet.get(tl.body)) else {
            return false;
        };
        let ms = f64::from(tb.item.mass_3268);
        let mo = f64::from(lb.item.mass_3268);
        let totd = mo + ms;
        if totd <= 0.0 {
            return false;
        }
        let inv = (1.0 / totd) as f32;
        let inv_d = f64::from(inv);
        let (h1, h2) = self
            .hitch_anchors_local(tractor, trailer, fleet, catalog)
            .unwrap_or((Vec3::ZERO, Vec3::ZERO));

        let inv1 = m1.inverse();
        let inv2 = m2.inverse();
        let mut l1 = Mat3x4::IDENTITY;
        let mut l2 = Mat3x4::IDENTITY;
        let mut d = ((ms * a_ang[0] - mo * b_ang[0]) * inv_d) as f32;
        if b1 > yaw_lim && yaw_lim < f64::from(d).abs() {
            let k_lim = if d > 0.0 { yaw_lim } else { -yaw_lim };
            d = (f64::from(d) - k_lim) as f32;

            // Mean hitch up axis `N` (`vehicle.cpp:8429-8447`).
            let e1 = Vec3::new(m1.m[6], m1.m[7], m1.m[8]);
            let e2 = Vec3::new(m2.m[6], m2.m[7], m2.m[8]);
            let n_up = Vec3::new(
                ((f64::from(e1.x) * ms + (f64::from(e2.x) * mo) as f32 as f64) * inv_d) as f32,
                (((f64::from(e2.y) * mo) as f32 as f64 + (f64::from(e1.y) * ms) as f32 as f64)
                    * inv_d) as f32,
                (((f64::from(e2.z) * mo) as f32 as f64 + (f64::from(e1.z) * ms) as f32 as f64)
                    * inv_d) as f32,
            )
            .normalized();

            let ps = v3(tb.item.inertia_3288);
            let po = v3(lb.item.inertia_3288);
            let mut v_in = Vec3::new(
                (f64::from(po.x) + f64::from(ps.x)) as f32,
                (f64::from(po.y) + f64::from(ps.y)) as f32,
                (f64::from(po.z) + f64::from(ps.z)) as f32,
            );
            let axis_a = rotate_dir_mat(&inv1, n_up);
            let axis_b = rotate_dir_mat(&inv2, n_up);
            let d2 = (f64::from(d) * inv_d) as f32;
            l1 = Mat3x4::look_at(h1, axis_a, (f64::from(d2) * mo * 1.1) as f32);
            l2 = Mat3x4::look_at(h2, axis_b, (-(f64::from(d2) * ms) * 1.1) as f32);

            // Shared inertia about the hitch (`vehicle.cpp:8461-8465`).
            let sin_lim = f64::from(self.globals.hitch_yaw_limit_67a4b0.sin().abs());
            let cos_lim = f64::from(self.globals.hitch_yaw_limit_67a4b0.cos().abs());
            let (bs_x, bs_y) = car_type_record(catalog, tr.car_type).map_or((2.0, 6.0), |r| {
                (f64::from(r.bbox_size[0]), f64::from(r.bbox_size[1]))
            });
            let (bo_x, bo_y) = car_type_record(catalog, tl.car_type).map_or((2.0, 6.0), |r| {
                (f64::from(r.bbox_size[0]), f64::from(r.bbox_size[1]))
            });
            let u = (bs_x + bo_x) * (sin_lim + 1.0) * 0.5;
            let v_len = (bs_y + bo_y) * (cos_lim + 1.0) * 0.5;
            v_in.z = ((v_len * v_len + u * u)
                * f64::from(totd as f32)
                * f64::from(INV_TWELVE_F32)
                * f64::from(self.globals.hitch_inertia_k_67a4b8)) as f32;

            // Normal/tangential velocity & shared-inertia spin damping (`vehicle.cpp:8467-8514`).
            let vs = cabs.get_vel_9012(tr_cab);
            let vo = cabs.get_vel_9012(tl_cab);
            let v_avg = Vec3::new(
                ((f64::from((f64::from(vs.x) * ms) as f32)
                    + f64::from((f64::from(vo.x) * mo) as f32))
                    * inv_d) as f32,
                ((f64::from((f64::from(vs.y) * ms) as f32)
                    + f64::from((f64::from(vo.y) * mo) as f32))
                    * inv_d) as f32,
                ((f64::from((f64::from(vs.z) * ms) as f32)
                    + f64::from((f64::from(vo.z) * mo) as f32))
                    * inv_d) as f32,
            );
            let dvs = vs - v_avg;
            let dvo = vo - v_avg;
            let k1 = f64::from(dvs.x) * f64::from(n_up.x)
                + f64::from(dvs.z) * f64::from(n_up.z)
                + f64::from(dvs.y) * f64::from(n_up.y);
            let ns = n_up.scale(k1 as f32);
            let ts = dvs - ns;
            let k2 = f64::from(dvo.x) * f64::from(n_up.x)
                + f64::from(dvo.z) * f64::from(n_up.z)
                + f64::from(dvo.y) * f64::from(n_up.y);
            let no = n_up.scale(k2 as f32);
            let to = dvo - no;

            let ws = cabs.get_world_spin_9024(tr_cab);
            let wo = cabs.get_world_spin_9024(tl_cab);
            let w_sum = wo + ws;
            let ls = cabs.get_local_spin_9048(tr_cab);
            let lo = cabs.get_local_spin_9048(tl_cab);
            let q1 = rotate_dir_mat(&inv1, w_sum).div_components(v_in);
            let q2 = rotate_dir_mat(&inv2, w_sum).div_components(v_in);
            let rs1 = ls - q1;
            let ro1 = lo - q2;
            let k3 = f64::from(rs1.x) * f64::from(axis_a.x)
                + f64::from(rs1.y) * f64::from(axis_a.y)
                + f64::from(rs1.z) * f64::from(axis_a.z);
            let ra = axis_a.scale(k3 as f32);
            let rt = rs1 - ra;
            let bp = axis_b.scale(ro1.dot(axis_b) as f32);
            let bo = ro1 - bp;

            let k_damp = self.globals.hitch_damp_k_6ef2cc;
            let n1 = ns - ts.scale(k_damp);
            let n2 = no - to.scale(k_damp);
            let n3 = rt - ra.scale(k_damp);
            let n4 = bo - bp.scale(k_damp);
            cabs.set_vel_9012(tr_cab, n1 + v_avg);
            cabs.set_vel_9012(tl_cab, n2 + v_avg);
            cabs.set_spin_scaled(tr_cab, n3 + q1);
            cabs.set_spin_scaled(tl_cab, n4 + q2);
        }

        let mut ry = Mat3x4::IDENTITY;
        if self.globals.hitch_roll_limit_enabled_6ef2d0 {
            let a = ((a_ang[2] - b_ang[2]) * 0.5) as f32;
            let mut w = cabs.get_local_spin_9048(tl_cab);
            let h = roll_lim * 0.5;
            let hf = h as f32;
            let aa = f64::from(a).abs();
            if roll_lim < aa {
                let ang = (-f64::from(a) * 0.5) as f32;
                ry = Mat3x4::rotation_y(ang);
                if f64::from(w.y) * f64::from(ang) < 0.0 {
                    w.y = (f64::from(w.y) * -0.1) as f32;
                    cabs.set_spin_scaled(tl_cab, w);
                }
            } else if aa > h {
                let ang =
                    ((aa - f64::from(hf)) * -f64::from(a) / (roll_lim - f64::from(hf))) as f32;
                ry = Mat3x4::rotation_y(ang);
            }
            if f64::from(w.y) * f64::from(a) > 0.0 {
                let mut f = (1.0 - aa * 1.5 / roll_lim) as f32;
                if f < 0.0 {
                    f = 0.0;
                }
                w.y = (host.frame_time() * f64::from(f) * f64::from(w.y) * 3.0) as f32;
                cabs.set_spin_scaled(tl_cab, w);
            }
        }

        *m1 = l1 * (*m1);
        *m2 = (ry * l2) * (*m2);
        false
    }

    /// Retail `Car_PlaceWithTrailer` (`vehicle.cpp:4309`): updates rooms from
    /// `cab.mat16[9..12]`, marks `out_of_world` on room miss, and calls `cab.set_orientation`.
    #[allow(clippy::too_many_arguments)]
    pub fn car_place_with_trailer<H: SceneHost>(
        &self,
        tractor: TruckCarId,
        trailer: TruckCarId,
        mat_t: &Mat3x4,
        mat_r: &Mat3x4,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        host: &mut H,
    ) {
        let (Some(tr), Some(tl)) = (self.get(tractor), self.get(trailer)) else {
            return;
        };
        let (Some(tr_cab), Some(tl_cab)) = (tr.cab, tl.cab) else {
            return;
        };
        let (r1, p1_old) = match cabs.get(tr_cab) {
            Some(c) => (
                c.pose.room244,
                Vec3::new(c.pose.mat16.m[9], c.pose.mat16.m[10], c.pose.mat16.m[11]),
            ),
            None => return,
        };
        let (r2, p2_old) = match cabs.get(tl_cab) {
            Some(c) => (
                c.pose.room244,
                Vec3::new(c.pose.mat16.m[9], c.pose.mat16.m[10], c.pose.mat16.m[11]),
            ),
            None => return,
        };
        let g1 =
            host.query_room_transition(r1, p1_old, Vec3::new(mat_t.m[9], mat_t.m[10], mat_t.m[11]));
        let g2 =
            host.query_room_transition(r2, p2_old, Vec3::new(mat_r.m[9], mat_r.m[10], mat_r.m[11]));
        let room2 = match g2 {
            Some(r) => r,
            None => {
                fleet.make_out(tl.body, host);
                r2
            }
        };
        let room1 = match g1 {
            Some(r) => r,
            None => {
                fleet.make_out(tr.body, host);
                r1
            }
        };
        cabs.set_orientation(tr_cab, room1, mat_t);
        cabs.set_orientation(tl_cab, room2, mat_r);
    }

    /// Retail `Truck_PlaceWithTrailer` (`vehicle.cpp:12047`): places tractor at
    /// `(room, mat)` and translates its hitched trailer by the local hitch gap.
    #[allow(clippy::too_many_arguments)]
    pub fn truck_place_with_trailer<H: SceneHost>(
        &self,
        tractor: TruckCarId,
        room: HostNodeHandle,
        mat: &Mat3x4,
        mode: i32,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        let Some(tr) = self.get(tractor) else {
            return;
        };
        let tr_body = tr.body;
        let tr_cab = tr.cab;
        let trailer_opt = if tr.kind == VehicleKind::Tractor {
            tr.hitch_partner
        } else {
            None
        };
        let put_mode = if mode == 2 { 2 } else { 1 };
        fleet.set_position(tr_body, room, mat, host);
        if let Some(cid) = tr_cab {
            cabs.put_down(cid, put_mode, room, mat, catalog, startup, host);
        }
        if let Some(trailer) = trailer_opt
            && let Some((hp, tp)) = self.hitch_anchors_local(tractor, trailer, fleet, catalog)
            && let Some(tl) = self.get(trailer)
        {
            let gap = hp - tp;
            let w_mat = Mat3x4::translation(gap) * (*mat);
            let (old_room, old_pos) = fleet.get(tl.body).map_or(
                (room, Vec3::new(mat.m[9], mat.m[10], mat.m[11])),
                |lb| {
                    let mt = lb.active_matrix();
                    (lb.item.room, Vec3::new(mt.m[9], mt.m[10], mt.m[11]))
                },
            );
            let new_pos = Vec3::new(w_mat.m[9], w_mat.m[10], w_mat.m[11]);
            let next_room = match host.query_room_transition(old_room, old_pos, new_pos) {
                Some(r) => r,
                None => {
                    fleet.make_out(tr_body, host);
                    old_room
                }
            };
            fleet.set_position(tl.body, next_room, &w_mat, host);
            if let Some(tl_cab) = tl.cab {
                cabs.put_down(tl_cab, put_mode, next_room, &w_mat, catalog, startup, host);
            }
        }
    }

    /// Retail `Truck_HitchTrailer` (`vehicle.cpp:9722`), delegating attach transitions to
    /// `openkor_physics::vehicle_engine::attach_vehicle`.
    #[allow(clippy::too_many_arguments)]
    pub fn truck_hitch_trailer<H: SceneHost>(
        &mut self,
        tractor: TruckCarId,
        trailer: TruckCarId,
        put: bool,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) -> bool {
        if self.trailer_hitch_check(tractor, trailer, fleet, catalog) != 0 {
            return false;
        }
        let (tr_body, tr_cab, tl_body, tl_cab) = match (self.get(tractor), self.get(trailer)) {
            (Some(tr), Some(tl)) => {
                let (Some(tc), Some(lc)) = (tr.cab, tl.cab) else {
                    return false;
                };
                (tr.body, tc, tl.body, lc)
            }
            _ => return false,
        };

        // Run `vehicle_engine::attach_vehicle` on the trailer (`g_702650 = Vec3::ZERO`).
        {
            let mut lc_host = VehicleHitchLifecycleHost {
                vehicles: self,
                cabs,
                catalog,
                host,
                car: trailer,
                cab: tl_cab,
            };
            attach_vehicle(&mut lc_host, [0u32; 3]);
        }

        // `Vehicle_AttachCar(tractor, trailer)` (`vehicle.cpp:1318`).
        let tl_mass = fleet.get(tl_body).map_or(5000.0, |b| b.item.mass_3268);
        let saddle_load =
            cabs.trailer_saddle_load(tl_cab, Vec3::new(0.0, 0.0, -1.0), catalog, host);
        if let Some(cab) = cabs.get_mut(tr_cab) {
            cab.engine.towed_flag_10096 = 1;
        }
        cabs.engine_set_load_mode(tr_cab, saddle_load as f32, catalog, host);
        if let Some(cab) = cabs.get_mut(tr_cab) {
            cab.engine.towed_mass_10124 = tl_mass;
        }
        if let Some(tr) = self.get_mut(tractor) {
            tr.not_towed_20936 = 0;
            tr.hitch_partner = Some(trailer);
            tr.hitch.i21888 = 0;
            tr.hitch.state_21892 = -1;
            tr.hitch.i21884 = 0;
        }
        if let Some(tl) = self.get_mut(trailer) {
            tl.hitch_partner = Some(tractor);
        }
        if let Some(tb) = fleet.get_mut(tr_body) {
            tb.attached_body = Some(tl_body);
        }
        if let Some(lb) = fleet.get_mut(tl_body) {
            lb.attached_body = Some(tr_body);
        }

        // Level trailer if severely tilted (`B.m[8] < 0.7`, `vehicle.cpp:9740`).
        if let Some((m, room)) = fleet
            .get(tl_body)
            .map(|lb| (lb.active_matrix(), lb.item.room))
            && f64::from(m.m[8]) < 0.7
        {
            let ux = f64::from(m.m[3]);
            let uy = f64::from(m.m[4]);
            let pitch = f64::from(m.m[5].clamp(-1.0, 1.0)).asin();
            let ang = matrix_to_angles(&m);
            let leveled = matrix_from_pose(ang[0], ang[1], ang[2], -ux.atan2(uy), pitch, 0.0);
            fleet.set_position(tl_body, room, &leveled, host);
            cabs.put_down(tl_cab, 1, room, &leveled, catalog, startup, host);
        }

        if put
            && let Some((p1_loc, p2_loc)) =
                self.hitch_anchors_local(tractor, trailer, fleet, catalog)
            && let (Some(tb), Some(lb)) = (fleet.get(tr_body), fleet.get(tl_body))
        {
            let m1 = tb.active_matrix();
            let mut m2 = lb.active_matrix();
            let p1 = transform_point_mat(&m1, p1_loc);
            let p2 = transform_point_mat(&m2, p2_loc);
            let delta = p1 - p2;
            let old_p = Vec3::new(m2.m[9], m2.m[10], m2.m[11]);
            m2.m[9] += delta.x;
            m2.m[10] += delta.y;
            m2.m[11] += delta.z;
            let new_p = Vec3::new(m2.m[9], m2.m[10], m2.m[11]);
            let cur_room = lb.item.room;
            let room = match host.query_room_transition(cur_room, old_p, new_p) {
                Some(hit) => hit,
                None => {
                    host.on_queue_post_event_mover(tl_body, 1);
                    cur_room
                }
            };
            fleet.set_position(tl_body, room, &m2, host);
            cabs.put_down(tl_cab, 1, room, &m2, catalog, startup, host);
            fleet.set_velocity(tl_body, [0.0; 3], "Truck_HitchTrailer", host);
            fleet.set_spin(tl_body, [0.0; 3], "Truck_HitchTrailer", host);
            self.sync_dirty_cab_kinematics(fleet, cabs, None, host);
        }

        cabs.set_mode(tr_cab, 3);
        cabs.set_mode(tl_cab, 3);
        if let Some((ap, cr)) = cabs
            .get(tr_cab)
            .map(|c| (c.engine.auto_pedal_9988, c.engine.cruise_9990))
            && let Some(lc) = cabs.get_mut(tl_cab)
        {
            lc.engine.auto_pedal_9988 = ap;
            lc.engine.cruise_9990 = cr;
        }
        true
    }

    /// Retail `Vehicle_FindTaker` (`vehicle_engine.cpp`): searches active vehicles for a
    /// compatible `Trailer`, wakes it if needed, and hitches it via `truck_hitch_trailer`.
    #[allow(clippy::too_many_arguments)]
    pub fn find_trailer_taker<H: SceneHost>(
        &mut self,
        tractor: TruckCarId,
        put: i32,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) -> i32 {
        let candidates: Vec<TruckCarId> = self.iter_active().collect();
        let mut taker = VehicleTakerHost {
            vehicles: self,
            fleet,
            cabs,
            catalog,
            startup,
            host,
            tractor,
            candidates,
            cursor: 0,
        };
        find_taker(&mut taker, put)
    }

    /// Retail `Tractor_PlaceTrailer` (`vehicle.cpp:13169`): kinematic mode-1 trailer follow.
    #[allow(clippy::too_many_arguments)]
    pub fn tractor_place_trailer<H: SceneHost>(
        &self,
        tractor: TruckCarId,
        trailer: TruckCarId,
        fleet: &MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        histories: &mut HistoryRegistry,
        startup: &StartupRuntime,
        host: &mut H,
    ) -> bool {
        let (Some(tr), Some(tl)) = (self.get(tractor), self.get(trailer)) else {
            return false;
        };
        let (Some(tr_cab), Some(tl_cab)) = (tr.cab, tl.cab) else {
            return false;
        };
        let Some((p1, p2)) = self.hitch_anchors_local(tractor, trailer, fleet, catalog) else {
            return false;
        };
        let tl_mass = fleet.get(tl.body).map_or(5000.0, |b| b.item.mass_3268);
        if let Some(tc) = cabs.get_mut(tr_cab) {
            tc.engine.towed_mass_10124 = tl_mass;
        }
        cabs.take_mode(tr_cab, catalog, histories, startup, host);

        let (mut m3, tr_vel, tr_spin) = match cabs.get(tr_cab) {
            Some(c) => (
                c.snap.mat10736,
                c.snap.saved_vel_10832,
                c.snap.saved_body_spin_10868,
            ),
            None => return false,
        };
        let (orig_m4, orig_m4_inv, tl_room, tl_old_pos) = match cabs.get(tl_cab) {
            Some(c) => (
                c.snap.mat10736,
                c.snap.mat10784,
                fleet.get(tl.body).map_or(c.pose.room244, |b| b.item.room),
                fleet.get(tl.body).map_or(
                    Vec3::new(c.pose.mat16.m[9], c.pose.mat16.m[10], c.pose.mat16.m[11]),
                    |b| {
                        Vec3::new(
                            b.item.saved_mat_3336.m[9],
                            b.item.saved_mat_3336.m[10],
                            b.item.saved_mat_3336.m[11],
                        )
                    },
                ),
            ),
            None => return false,
        };
        cabs.set_position(tl_cab, tr_vel, host);
        cabs.set_vec88(tl_cab, tr_spin);

        // Retail (`vehicle.cpp:13199, 13226`) ignores `Hitch_Align`'s return value here, computes
        // `r_loc`/`shift_w` against pre-align `tcab.mat10784`/`mat10736`, multiplies `rot * orig_m4`,
        // places `tl_cab`, and always returns `false`.
        let mut m4 = orig_m4;
        let _ = self.hitch_align(
            tractor, trailer, &mut m3, &mut m4, fleet, cabs, catalog, host,
        );

        let v_world = transform_point_mat(&m3, p1);
        let r_loc = transform_point_mat(&orig_m4_inv, v_world);
        let len_p2 = p2.length();
        let len_r = r_loc.length();
        if len_p2 > 1e-5 && len_r > 1e-5 {
            let n1 = r_loc.normalized();
            let w_vec = n1.scale(len_p2 as f32);
            let n2 = p2.normalized();
            let d_loc = r_loc - w_vec;
            let shift_w = rotate_dir_mat(&orig_m4, d_loc);
            let wn = w_vec.normalized();
            let c_axis = n2.cross(wn);
            let cl = (c_axis.length() as f32).clamp(-1.0, 1.0);
            let rot = if cl.abs() > 1e-6 {
                let axis = c_axis.scale(1.0 / cl);
                let ang = f64::from(cl).asin() as f32;
                Mat3x4::look_at(Vec3::ZERO, axis, ang)
            } else {
                Mat3x4::IDENTITY
            };
            m4 = rot * orig_m4;
            m4.m[9] += shift_w.x;
            m4.m[10] += shift_w.y;
            m4.m[11] += shift_w.z;
        }
        let new_pos = Vec3::new(m4.m[9], m4.m[10], m4.m[11]);
        let next_room = host
            .query_room_transition(tl_room, tl_old_pos, new_pos)
            .unwrap_or(tl_room);
        cabs.place_at_frame(tl_cab, next_room, &m4, catalog, startup, host);
        false
    }

    /// Retail `Tractor_Move` (`vehicle.cpp:12741`): coupled rigid-body collision sub-stepping for
    /// tractor + hitched trailer with `Tm_Offset`/`Tm_Restore` mass+inertia sharing and
    /// `car_hitch_impulse` between sub-steps.
    #[allow(clippy::too_many_arguments)]
    pub fn tractor_move<H: VehicleHost>(
        &mut self,
        tractor: TruckCarId,
        trailer: TruckCarId,
        mut a1: u32,
        mut a2: u32,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        mut copters: Option<&mut CopterManager>,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        ai: &mut AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) {
        fn tm_offset(fleet: &mut MoverFleet, target: MoverId, other: MoverId, base: MoverId) {
            let (Some(bm), Some(bi)) = fleet
                .get(base)
                .map(|b| (b.item.mass, b.item.inertia_v404))
                .map(|(m, i)| (Some(m), Some(i)))
                .unwrap_or((None, None))
            else {
                return;
            };
            let (Some(om), Some(oi)) = fleet
                .get(other)
                .map(|b| (b.item.mass, b.item.inertia_v404))
                .map(|(m, i)| (Some(m), Some(i)))
                .unwrap_or((None, None))
            else {
                return;
            };
            if let Some(t) = fleet.get_mut(target) {
                t.item.mass_3268 = bm + om;
                for k in 0..3 {
                    t.item.inertia_3288[k] = bi[k] + oi[k];
                }
            }
        }
        fn tm_restore(fleet: &mut MoverFleet, target: MoverId) {
            if let Some(t) = fleet.get_mut(target) {
                t.item.mass_3268 = t.item.mass;
                t.item.inertia_3288 = t.item.inertia_v404;
            }
        }

        let (Some(tr_body), Some(tl_body)) = (
            self.get(tractor).map(|v| v.body),
            self.get(trailer).map(|v| v.body),
        ) else {
            return;
        };
        if let Some(tr_mode) = fleet.get(tr_body).map(|b| b.move_mode)
            && let Some(lb) = fleet.get_mut(tl_body)
        {
            lb.move_mode = tr_mode;
            lb.pending_move_mode = 0;
        }
        let r1 = fleet.body_place_step(tr_body, &mut a1, host);
        let r2 = fleet.body_place_step(tl_body, &mut a2, host);
        if r1 && r2 {
            if !fleet.start_flight(tr_body, a1, host) {
                host.on_fatal("_VEH_Tractor::Move() : !MoveItem_1()");
                return;
            }
            if !fleet.start_flight(tl_body, a2, host) {
                host.on_fatal("_VEH_Tractor::Move() : !semitr->MoveItem_1()");
                return;
            }
            let mut b = true;
            let mut x = true;
            while b || x {
                fleet.step_start(tr_body);
                fleet.step_start(tl_body);
                fleet.step_frame(tr_body, 1.0, host);
                fleet.step_frame(tl_body, 1.0, host);
                fleet.reset_points(tr_body, a1, host);
                fleet.reset_points(tl_body, a2, host);
                let ps = fleet
                    .get(tr_body)
                    .is_some_and(|m| m.item.hit_flags_1672 != 0);
                let pt = fleet
                    .get(tl_body)
                    .is_some_and(|m| m.item.hit_flags_1672 != 0);
                if !ps && !pt {
                    b = fleet.has_link(tr_body, host);
                    x = fleet.has_link(tl_body, host);
                    continue;
                }
                if let Some(tr) = self.get_mut(tractor) {
                    tr.hitch.i21884 = 1;
                }
                let k_tr = fleet.get(tr_body).map_or(1.0, |m| m.item.step_k_1456);
                let k_tl = fleet.get(tl_body).map_or(1.0, |m| m.item.step_k_1456);
                let step = k_tl.min(k_tr);
                let self_first = if ps && pt { k_tr < k_tl } else { ps && !pt };
                let is_modern = fleet.collision_solver() == CollisionSolverMode::Modern;
                if !self_first {
                    fleet.step_frame(tr_body, step, host);
                    if is_modern && let Some(tb) = fleet.get_mut(tr_body) {
                        tb.item.mat1792 = tb.item.mat1696;
                        tb.item.mat1840 = tb.item.mat1744;
                        tb.item.step_dt_1452 =
                            (f64::from(1.0_f32 - step) * f64::from(tb.item.step_dt_1452)) as f32;
                    }
                    let tl_has_hit = fleet
                        .get(tl_body)
                        .is_some_and(|m| m.item.q912.hit_mover.is_some());
                    if tl_has_hit {
                        tm_offset(fleet, tl_body, tr_body, tl_body);
                    }
                    fleet.step_moving_item_with_hit(
                        tl_body,
                        a2 as i32,
                        step,
                        host,
                        &mut |fl, hit_body, pt, imp, h| {
                            self.sync_dirty_cab_kinematics(fl, cabs, copters.as_deref_mut(), h);
                            self.sync_dirty_cab_poses(
                                fl,
                                cabs,
                                copters.as_deref_mut(),
                                catalog,
                                startup,
                                h,
                            );
                            let target = if hit_body == tl_body {
                                Some(trailer)
                            } else if hit_body == tr_body {
                                Some(tractor)
                            } else {
                                self.find_by_body(hit_body)
                            };
                            if let Some(target_car) = target {
                                self.car_hit(
                                    target_car, pt, imp, fl, cabs, catalog, ai, ai_host, h,
                                );
                            } else {
                                fl.scenery_hit(hit_body, arr3(pt), arr3(imp), h);
                            }
                        },
                    );
                    tm_restore(fleet, tl_body);
                    if !is_modern {
                        self.car_hitch_impulse(tractor, fleet, catalog, host);
                    }
                    self.sync_dirty_cab_kinematics(fleet, cabs, copters.as_deref_mut(), host);
                    fleet.flight_speeds(tr_body);
                    if let Some((pt, imp)) = fleet.step_end(tl_body, a2) {
                        self.sync_dirty_cab_kinematics(fleet, cabs, copters.as_deref_mut(), host);
                        self.sync_dirty_cab_poses(
                            fleet,
                            cabs,
                            copters.as_deref_mut(),
                            catalog,
                            startup,
                            host,
                        );
                        self.car_hit(trailer, pt, imp, fleet, cabs, catalog, ai, ai_host, host);
                    }
                    b = false;
                    x = fleet.movite_step(tl_body);
                } else {
                    fleet.step_frame(tl_body, step, host);
                    if is_modern && let Some(lb) = fleet.get_mut(tl_body) {
                        lb.item.mat1792 = lb.item.mat1696;
                        lb.item.mat1840 = lb.item.mat1744;
                        lb.item.step_dt_1452 =
                            (f64::from(1.0_f32 - step) * f64::from(lb.item.step_dt_1452)) as f32;
                    }
                    let tr_has_mover = fleet
                        .get(tr_body)
                        .is_some_and(|m| m.item.q912.hit_mover.is_some());
                    if tr_has_mover {
                        tm_offset(fleet, tr_body, tr_body, tl_body);
                    }
                    fleet.step_moving_item_with_hit(
                        tr_body,
                        a1 as i32,
                        step,
                        host,
                        &mut |fl, hit_body, pt, imp, h| {
                            self.sync_dirty_cab_kinematics(fl, cabs, copters.as_deref_mut(), h);
                            self.sync_dirty_cab_poses(
                                fl,
                                cabs,
                                copters.as_deref_mut(),
                                catalog,
                                startup,
                                h,
                            );
                            let target = if hit_body == tr_body {
                                Some(tractor)
                            } else if hit_body == tl_body {
                                Some(trailer)
                            } else {
                                self.find_by_body(hit_body)
                            };
                            if let Some(target_car) = target {
                                self.car_hit(
                                    target_car, pt, imp, fl, cabs, catalog, ai, ai_host, h,
                                );
                            } else {
                                fl.scenery_hit(hit_body, arr3(pt), arr3(imp), h);
                            }
                        },
                    );
                    tm_restore(fleet, tr_body);
                    if !is_modern {
                        self.car_hitch_impulse(tractor, fleet, catalog, host);
                    }
                    self.sync_dirty_cab_kinematics(fleet, cabs, copters.as_deref_mut(), host);
                    fleet.flight_speeds(tl_body);
                    if let Some((pt, imp)) = fleet.step_end(tr_body, a1) {
                        self.sync_dirty_cab_kinematics(fleet, cabs, copters.as_deref_mut(), host);
                        self.sync_dirty_cab_poses(
                            fleet,
                            cabs,
                            copters.as_deref_mut(),
                            catalog,
                            startup,
                            host,
                        );
                        self.car_hit(tractor, pt, imp, fleet, cabs, catalog, ai, ai_host, host);
                    }
                    b = fleet.movite_step(tr_body);
                    x = false;
                }
            }
            let _ = fleet.end_leg(tr_body, host);
            let _ = fleet.end_leg(tl_body, host);
            if let Some(tb) = fleet.get_mut(tr_body) {
                tb.item.in_step_1440 = 0;
            }
            if let Some(lb) = fleet.get_mut(tl_body) {
                lb.item.in_step_1440 = 0;
            }
        }
        let tr_slave = fleet
            .get(tr_body)
            .is_some_and(|b| b.item.net_slave_372 != 0);
        let tl_slave = fleet
            .get(tl_body)
            .is_some_and(|b| b.item.net_slave_372 != 0);
        if tr_slave || tl_slave {
            host.on_fatal("_VEH_Tractor::Move() :this and/or semitrailer are in slavemode");
            return;
        }
        fleet.settle_body(tr_body, host);
        fleet.settle_body(tl_body, host);
        self.sync_dirty_cab_kinematics(fleet, cabs, copters.as_deref_mut(), host);
        self.sync_dirty_cab_poses(fleet, cabs, copters, catalog, startup, host);
    }

    /// Retail `Tractor_Frame` (`vehicle.cpp:13331`): steps an articulated tractor + trailer
    /// pair across mode `1` (`tractor_place_trailer`), mode `3` (`CabFleet::solve_hitch` with
    /// `VehicleHitchBridge`), and the `-1 -> 0 -> 1 -> 2 -> detached` unhitch state machine.
    /// Returns `(need_tractor_lamp_shadows, trailer_needing_lamp_shadows)` so the C++ host
    /// invokes `Car_LampShadows` AFTER returning from Rust (zero re-entry).
    #[allow(clippy::too_many_arguments)]
    pub fn tractor_frame<H: VehicleHost>(
        &mut self,
        tractor: TruckCarId,
        player_car: Option<TruckCarId>,
        ignore_police: bool,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        mut copters: Option<&mut CopterManager>,
        catalog: &CarCatalog,
        weather: &WeatherRuntime,
        histories: &mut HistoryRegistry,
        startup: &StartupRuntime,
        ai: &mut AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) -> (bool, Option<TruckCarId>) {
        let Some(trailer_opt) = self.get(tractor).map(|v| v.hitch_partner) else {
            return (false, None);
        };
        let Some(trailer) = trailer_opt else {
            if let Some(v) = self.get_mut(tractor) {
                v.net_flags_10164 &= !0x20000;
            }
            self.vehicle_frame_step(
                tractor,
                None,
                ignore_police,
                fleet,
                cabs,
                catalog,
                weather,
                histories,
                startup,
                ai,
                ai_host,
                host,
            );
            let tr_dirty = self.take_lamp_shadow_dirty(tractor);
            return (tr_dirty, None);
        };
        let Some(should_detach) = self.tractor_frame_hitched_pre(
            tractor, trailer, fleet, cabs, catalog, histories, startup, host,
        ) else {
            return (false, None);
        };

        // Separation check when detaching (`hitch_state > 0`).
        if should_detach {
            let (ok_tr, fl_tr) = self.car_step(tractor, fleet, cabs, catalog, ai, ai_host, host);
            if ok_tr {
                self.car_54ef20(
                    tractor,
                    fl_tr,
                    fleet,
                    cabs,
                    copters.as_deref_mut(),
                    catalog,
                    startup,
                    ai,
                    ai_host,
                    host,
                );
                self.car_after_physics(
                    tractor,
                    fleet,
                    cabs,
                    copters.as_deref_mut(),
                    weather,
                    ai,
                    ai_host,
                    host,
                );
            }
            self.tractor_detach_restore_kinematics(tractor, trailer, fleet, cabs, host);
            let (ok_tl, fl_tl) = self.car_step(trailer, fleet, cabs, catalog, ai, ai_host, host);
            if ok_tl {
                self.car_54ef20(
                    trailer,
                    fl_tl,
                    fleet,
                    cabs,
                    copters.as_deref_mut(),
                    catalog,
                    startup,
                    ai,
                    ai_host,
                    host,
                );
                self.car_after_physics(
                    trailer,
                    fleet,
                    cabs,
                    copters.as_deref_mut(),
                    weather,
                    ai,
                    ai_host,
                    host,
                );
            }
            self.tractor_detach_unhitch(tractor, trailer, fleet, cabs, catalog, host);
            self.drain_gate_bonus_hits(tractor, player_car, fleet, ai);
            return (self.take_lamp_shadow_dirty(tractor), None);
        }

        let (ok_tr, r1) = self.car_step(tractor, fleet, cabs, catalog, ai, ai_host, host);
        let (ok_tl, r2) = self.car_step(trailer, fleet, cabs, catalog, ai, ai_host, host);
        self.tractor_frame_post(
            tractor, trailer, player_car, ok_tr, ok_tl, r1, r2, fleet, cabs, copters, catalog,
            startup, weather, ai, ai_host, host,
        )
    }

    fn tractor_should_detach(
        &self,
        tractor: TruckCarId,
        trailer: TruckCarId,
        hitch_state: i64,
        fleet: &MoverFleet,
        catalog: &CarCatalog,
    ) -> bool {
        if hitch_state <= 0 {
            return false;
        }
        let (Some(tr_body), Some(tl_body)) = (
            self.get(tractor).map(|v| v.body),
            self.get(trailer).map(|v| v.body),
        ) else {
            return false;
        };
        let Some((p1, p2)) = self.hitch_anchors_local(tractor, trailer, fleet, catalog) else {
            return false;
        };
        let (Some(tb), Some(lb)) = (fleet.get(tr_body), fleet.get(tl_body)) else {
            return false;
        };
        let (m_tr, inv_tr) = (tb.active_matrix(), tb.active_inv_matrix());
        let (m_tl, inv_tl) = (lb.active_matrix(), lb.active_inv_matrix());
        let apart = !fleet
            .bodies_pair(tr_body, &m_tr, &inv_tr, tl_body, &m_tl, &inv_tl)
            .0;
        let h1 = transform_point_mat(&m_tr, p1);
        let h2 = transform_point_mat(&m_tl, p2);
        apart && (h1 - h2).length() > 3.0
    }

    pub(crate) fn tractor_detach_restore_kinematics<H: SceneHost>(
        &self,
        tractor: TruckCarId,
        trailer: TruckCarId,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        host: &mut H,
    ) {
        let (Some(tr_body), Some(tl_body)) = (
            self.get(tractor).map(|v| v.body),
            self.get(trailer).map(|v| v.body),
        ) else {
            return;
        };
        let (tr_sv, tr_sw) = self.get(tractor).map_or((Vec3::ZERO, Vec3::ZERO), |v| {
            (v.hitch.saved_vel, v.hitch.saved_spin)
        });
        let (tl_sv, tl_sw) = self.get(trailer).map_or((Vec3::ZERO, Vec3::ZERO), |v| {
            (v.hitch.saved_vel, v.hitch.saved_spin)
        });
        fleet.set_velocity(tr_body, arr3(tr_sv), "Tractor_Frame_Detach", host);
        fleet.set_spin(tr_body, arr3(tr_sw), "Tractor_Frame_Detach", host);
        fleet.set_velocity(tl_body, arr3(tl_sv), "Tractor_Frame_Detach", host);
        fleet.set_spin(tl_body, arr3(tl_sw), "Tractor_Frame_Detach", host);
        self.sync_dirty_cab_kinematics(fleet, cabs, None, host);
    }

    pub(crate) fn tractor_detach_unhitch<H: VehicleHost>(
        &mut self,
        tractor: TruckCarId,
        trailer: TruckCarId,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        host: &mut H,
    ) {
        let (Some((tr_body, Some(tr_cab))), Some((tl_body, Some(tl_cab)))) = (
            self.get(tractor).map(|v| (v.body, v.cab)),
            self.get(trailer).map(|v| (v.body, v.cab)),
        ) else {
            return;
        };
        {
            let mut lc_tl = VehicleHitchLifecycleHost {
                vehicles: self,
                cabs,
                catalog,
                host,
                car: trailer,
                cab: tl_cab,
            };
            unhitch_trailer(&mut lc_tl);
        }
        {
            let mut lc_tr = VehicleHitchLifecycleHost {
                vehicles: self,
                cabs,
                catalog,
                host,
                car: tractor,
                cab: tr_cab,
            };
            unhitch_tractor(&mut lc_tr);
        }
        if let Some(tr) = self.get_mut(tractor) {
            tr.hitch_partner = None;
            tr.not_towed_20936 = 1;
            tr.hitch.state_21892 = 0;
        }
        if let Some(tl) = self.get_mut(trailer) {
            tl.hitch_partner = None;
            tl.hidden_flag_9616 = 0;
        }
        if let Some(tb) = fleet.get_mut(tr_body) {
            tb.attached_body = None;
        }
        if let Some(lb) = fleet.get_mut(tl_body) {
            lb.attached_body = None;
        }
    }

    /// Runs the hitched tractor/trailer hitch-check, `solve_hitch` / `tractor_place_trailer`,
    /// and detach state machine (`Tractor_Frame` pre-`Car_Step`). Returns `Some(true)` if
    /// ready to detach (`Car_ApplyFound` x2 + unhitch), `Some(false)` if still coupled, or
    /// `None` if tractor/trailer handles are invalid.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn tractor_frame_hitched_pre<H: VehicleHost>(
        &mut self,
        tractor: TruckCarId,
        trailer: TruckCarId,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        histories: &mut HistoryRegistry,
        startup: &StartupRuntime,
        host: &mut H,
    ) -> Option<bool> {
        let (tr_body, tr_cab_opt) = self.get(tractor).map(|v| (v.body, v.cab))?;
        let (tl_body, tl_cab_opt) = self.get(trailer).map(|v| (v.body, v.cab))?;
        let (Some(tr_cab), Some(tl_cab)) = (tr_cab_opt, tl_cab_opt) else {
            return None;
        };

        let (hitch_nonzero, sync_20860, sync_20916, i21884) = {
            let tr = self.get_mut(tractor).expect("checked");
            tr.net_flags_10164 |= 0x20000;
            (
                tr.hitch.state_21892 != 0,
                tr.sync_light_20860,
                tr.sync_lights_night_20916,
                tr.hitch.i21884,
            )
        };
        if let Some(synced) =
            cabs.copy_to_towed(tr_cab, tl_cab, hitch_nonzero, sync_20860, sync_20916)
            && let Some(tl) = self.get_mut(trailer)
        {
            tl.sync_light_20860 = synced.sync_20860;
            tl.sync_lights_night_20916 = synced.sync_20916;
        }

        let is_player = fleet.get(tr_body).is_some_and(|b| b.item.flag_1204 != 0);
        let mut cab_mode = cabs.get(tr_cab).map_or(3, |c| c.substep.mode_9784);
        if i21884 != 0
            && !is_player
            && cab_mode == 1
            && let Some((p1, p2)) = self.hitch_anchors_local(tractor, trailer, fleet, catalog)
            && let (Some(tb), Some(lb)) = (fleet.get(tr_body), fleet.get(tl_body))
        {
            let h1 = transform_point_mat(&tb.active_matrix(), p1);
            let h2 = transform_point_mat(&lb.active_matrix(), p2);
            if lt_or_unordered((h1 - h2).length_sq(), 0.01) {
                if let Some(tr) = self.get_mut(tractor) {
                    tr.hitch.i21884 = 0;
                }
            } else {
                cab_mode = 3;
                cabs.set_mode(tr_cab, 3);
            }
        }
        cabs.set_mode(tl_cab, cab_mode);

        let mut hitch_state = self.get(tractor).map_or(0, |v| v.hitch.state_21892);
        let detached_now = if cab_mode == 1 {
            self.tractor_place_trailer(
                tractor, trailer, fleet, cabs, catalog, histories, startup, host,
            )
        } else {
            let pair = HitchPairParams {
                tractor_body_mat: fleet
                    .get(tr_body)
                    .map_or(Mat3x4::IDENTITY, |b| b.item.mat692),
                trailer_body_mat: fleet
                    .get(tl_body)
                    .map_or(Mat3x4::IDENTITY, |b| b.item.mat692),
                tractor_mass: fleet.get(tr_body).map_or(5000.0, |b| b.item.mass_3268),
                trailer_mass: fleet.get(tl_body).map_or(5000.0, |b| b.item.mass_3268),
                tractor_inertia: fleet
                    .get(tr_body)
                    .map_or(Vec3::new(1.0, 1.0, 1.0), |b| v3(b.item.inertia_3288)),
                trailer_inertia: fleet
                    .get(tl_body)
                    .map_or(Vec3::new(1.0, 1.0, 1.0), |b| v3(b.item.inertia_3288)),
            };
            let mut bridge = VehicleHitchBridge {
                vehicles: self,
                fleet,
                tractor,
                trailer,
            };
            cabs.solve_hitch(
                tr_cab,
                tl_cab,
                &pair,
                &mut hitch_state,
                catalog,
                histories,
                startup,
                host,
                &mut bridge,
            )
        };

        if hitch_state == 0 && detached_now {
            hitch_state = 1;
        }
        if hitch_state == 1 {
            hitch_state = 2;
            if let (Some(tb), Some(lb)) = (fleet.get(tr_body), fleet.get(tl_body)) {
                let (tv, tw) = (v3(tb.item.vel), v3(tb.item.local_spin));
                let (lv, lw) = (v3(lb.item.vel), v3(lb.item.local_spin));
                if let Some(tr) = self.get_mut(tractor) {
                    tr.hitch.saved_vel = tv;
                    tr.hitch.saved_spin = tw;
                }
                if let Some(tl) = self.get_mut(trailer) {
                    tl.hitch.saved_vel = lv;
                    tl.hitch.saved_spin = lw;
                }
            }
            cabs.update_hitch(tl_cab, catalog, 1);
        }
        if let Some(tr) = self.get_mut(tractor) {
            tr.hitch.state_21892 = hitch_state;
        }

        if let Some(rev) = cabs.get(tr_cab).map(|c| c.snap.reverse_flag_13512)
            && let Some(lc) = cabs.get_mut(tl_cab)
        {
            lc.snap.reverse_flag_13512 = rev;
        }

        Some(self.tractor_should_detach(tractor, trailer, hitch_state, fleet, catalog))
    }

    /// Post-`Car_Step` phase of hitched `Tractor_Frame` (`tractor_move` + `car_after_physics` x2).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn tractor_frame_post<H: VehicleHost>(
        &mut self,
        tractor: TruckCarId,
        trailer: TruckCarId,
        player_car: Option<TruckCarId>,
        ok_tr: bool,
        ok_tl: bool,
        r1: u32,
        r2: u32,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        mut copters: Option<&mut CopterManager>,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        weather: &WeatherRuntime,
        ai: &mut AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) -> (bool, Option<TruckCarId>) {
        if ok_tr != ok_tl {
            host.on_fatal("Tractor_Frame: tractor/trailer Car_Step active mismatch");
            return (false, None);
        }
        if ok_tr {
            self.tractor_move(
                tractor,
                trailer,
                r1,
                r2,
                fleet,
                cabs,
                copters.as_deref_mut(),
                catalog,
                startup,
                ai,
                ai_host,
                host,
            );
            self.car_after_physics(
                tractor,
                fleet,
                cabs,
                copters.as_deref_mut(),
                weather,
                ai,
                ai_host,
                host,
            );
            self.car_after_physics(trailer, fleet, cabs, copters, weather, ai, ai_host, host);
        }
        self.drain_gate_bonus_hits(tractor, player_car, fleet, ai);
        let tr_dirty = self.take_lamp_shadow_dirty(tractor);
        let tl_dirty = self.take_lamp_shadow_dirty(trailer).then_some(trailer);
        (tr_dirty, tl_dirty)
    }

    /// Retail `Veh548100_ReleaseAttachment` (`vcall 25`, `hidden = false`) and
    /// `Car_SetFlag9616` (`vcall 26`, `hidden = true`), including the towed trailer
    /// for tractors (`Car_55e540` / `Car_55e560`).
    pub fn set_hidden_flag_with_trailer(&mut self, id: TruckCarId, hidden: bool) {
        let val = i32::from(hidden);
        let trailer_opt = self.get(id).and_then(|v| {
            if v.kind == VehicleKind::Tractor {
                v.hitch_partner
            } else {
                None
            }
        });
        if let Some(v) = self.get_mut(id) {
            v.hidden_flag_9616 = val;
        }
        if let Some(tid) = trailer_opt
            && let Some(tv) = self.get_mut(tid)
        {
            tv.hidden_flag_9616 = val;
        }
    }

    /// Consumes `lamp_shadow_dirty_10580` on `id`, returning `true` if `Car_LampShadows` must run.
    pub(crate) fn take_lamp_shadow_dirty(&mut self, id: TruckCarId) -> bool {
        if let Some(v) = self.get_mut(id)
            && v.lamp_shadow_dirty_10580 != 0
        {
            v.lamp_shadow_dirty_10580 = 0;
            true
        } else {
            false
        }
    }
}

// ---------------------------------------------------------------------------
// Stack-local zero-`unsafe` bridge adapters for `CabFleet::solve_hitch` and
// `openkor_physics::vehicle_engine`
// ---------------------------------------------------------------------------

struct VehicleHitchBridge<'a> {
    vehicles: &'a VehicleFleet,
    fleet: &'a mut MoverFleet,
    tractor: TruckCarId,
    trailer: TruckCarId,
}

impl<H: SceneHost> HitchBridge<H> for VehicleHitchBridge<'_> {
    fn solve_exact_joint(&mut self, req: &ExactJointRequest) -> ExactJointResponse {
        body_pair_impulse(req, self.vehicles.globals.pair_impulse_mode_67a4a8)
    }

    fn align_and_place(
        &mut self,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        host: &mut H,
        mut mat_t: Mat3x4,
        mut mat_r: Mat3x4,
    ) -> bool {
        let detached = self.vehicles.hitch_align(
            self.tractor,
            self.trailer,
            &mut mat_t,
            &mut mat_r,
            self.fleet,
            cabs,
            catalog,
            host,
        );
        self.vehicles.car_place_with_trailer(
            self.tractor,
            self.trailer,
            &mat_t,
            &mat_r,
            self.fleet,
            cabs,
            host,
        );
        detached
    }
}

struct VehicleHitchLifecycleHost<'a, H: SceneHost> {
    vehicles: &'a mut VehicleFleet,
    cabs: &'a mut CabFleet,
    catalog: &'a CarCatalog,
    host: &'a mut H,
    car: TruckCarId,
    cab: CabId,
}

impl<H: SceneHost> HitchLifecycleHost for VehicleHitchLifecycleHost<'_, H> {
    fn apply_tractor_unhitch(&mut self, fields: TractorUnhitchFields) {
        if let Some(v) = self.vehicles.get_mut(self.car) {
            v.not_towed_20936 = fields.sync_detached;
        }
        self.cabs
            .unhitch_tractor_cab(self.cab, self.catalog, self.host);
    }

    fn apply_trailer_unhitch_pre(&mut self, fields: TrailerUnhitchPreFields) {
        if let Some(v) = self.vehicles.get_mut(self.car) {
            v.not_towed_20936 = fields.sync_detached;
        }
        self.cabs
            .unhitch_trailer_cab(self.cab, self.catalog, self.host);
    }

    fn clear_towed_link(&mut self) {
        if let Some(v) = self.vehicles.get_mut(self.car) {
            v.hitch_partner = None;
        }
    }

    fn apply_attach_pre(&mut self, fields: AttachPreFields) {
        if let Some(v) = self.vehicles.get_mut(self.car) {
            v.not_towed_20936 = fields.sync_detached;
        }
        let attach_vec = Vec3::new(
            f32::from_bits(fields.cab_vec_bits[0]),
            f32::from_bits(fields.cab_vec_bits[1]),
            f32::from_bits(fields.cab_vec_bits[2]),
        );
        self.cabs.attach_cab_pre(self.cab, attach_vec);
    }

    fn apply_attach_post(&mut self, fields: AttachPostFields) {
        self.cabs.attach_cab_post(self.cab);
        if let Some(v) = self.vehicles.get_mut(self.car) {
            v.hitch.i21884 = fields.hitch_timer as i32;
        }
    }

    fn reset_engine(&mut self) {
        // Already invoked inside `unhitch_tractor_cab` / `unhitch_trailer_cab`.
    }

    fn count_type(&mut self) {
        self.cabs.count_type(self.cab, self.catalog, self.host);
    }

    fn reset_switch(&mut self, index: i32) {
        if let Some(car_type) = self.vehicles.get(self.car).map(|v| v.car_type)
            && let Some(sw) = self.vehicles.car_model(car_type).map(|m| m.switch_264)
            && !sw.is_null()
        {
            self.host.switch_select(sw, index, false);
        }
    }
}

struct VehicleTakerHost<'a, H: SceneHost> {
    vehicles: &'a mut VehicleFleet,
    fleet: &'a mut MoverFleet,
    cabs: &'a mut CabFleet,
    catalog: &'a CarCatalog,
    startup: &'a StartupRuntime,
    host: &'a mut H,
    tractor: TruckCarId,
    candidates: Vec<TruckCarId>,
    cursor: usize,
}

impl<H: SceneHost> TakerHost for VehicleTakerHost<'_, H> {
    fn has_vehicle(&self) -> bool {
        self.vehicles.contains(self.tractor)
    }

    fn vehicle_kind(&mut self) -> i32 {
        self.vehicles
            .get(self.tractor)
            .map_or(0, |v| v.kind.as_i32())
    }

    fn has_engine(&self) -> bool {
        self.vehicles
            .get(self.tractor)
            .is_some_and(|v| v.cab.is_some())
    }

    fn has_towed(&self) -> bool {
        self.vehicles
            .get(self.tractor)
            .is_some_and(|v| v.hitch_partner.is_some())
    }

    fn has_candidate_list(&self) -> bool {
        !self.candidates.is_empty()
    }

    fn prepare_matrix(&mut self) {}

    fn next_candidate(&mut self) -> Option<usize> {
        if self.cursor >= self.candidates.len() {
            return None;
        }
        let idx = self.cursor;
        self.cursor += 1;
        Some(idx)
    }

    fn candidate_kind(&mut self, handle: usize) -> i32 {
        self.candidates
            .get(handle)
            .and_then(|&id| self.vehicles.get(id))
            .map_or(0, |v| v.kind.as_i32())
    }

    fn hitch_check(&mut self, handle: usize) -> i32 {
        let Some(&trailer) = self.candidates.get(handle) else {
            return 1;
        };
        self.vehicles
            .trailer_hitch_check(self.tractor, trailer, self.fleet, self.catalog)
    }

    fn candidate_is_inactive(&self, handle: usize) -> bool {
        self.candidates
            .get(handle)
            .and_then(|&id| self.vehicles.get(id))
            .and_then(|v| v.cab)
            .and_then(|cid| self.cabs.get(cid))
            .is_some_and(|c| c.snap.tipped_13124 != 0)
    }

    fn wake_candidate(&mut self, handle: usize) {
        if let Some(&trailer) = self.candidates.get(handle) {
            if let Some(cid) = self.vehicles.get(trailer).and_then(|v| v.cab) {
                let _ = self
                    .cabs
                    .set_upright(cid, self.catalog, self.startup, self.host);
            }
            self.vehicles.car_set_in_mode(
                trailer,
                1,
                self.fleet,
                self.cabs,
                self.catalog,
                self.startup,
                self.host,
            );
        }
    }

    fn hitch_trailer(&mut self, handle: usize, arg: i32) {
        if let Some(&trailer) = self.candidates.get(handle) {
            let _ = self.vehicles.truck_hitch_trailer(
                self.tractor,
                trailer,
                arg != 0,
                self.fleet,
                self.cabs,
                self.catalog,
                self.startup,
                self.host,
            );
        }
    }
}
