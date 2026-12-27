use crate::cab::{AXIS_X, AXIS_Z, CabFleet};
use crate::catalog::CarCatalog;
use crate::copter::{CopterManager, CopterSyncFrame};
use crate::fleet::MoverFleet;
use crate::host::{HostNodeHandle, SceneFxEvent, SceneHost, SceneQueryKind};
use crate::ids::{CabId, MoverId, TruckCarId};
use crate::moving_bodies::DamageProgress;
use crate::object_ids::{matrix_from_pose, matrix_to_angles};
use crate::player_view::{CarSceneEvent, VehicleHost, VehicleSoundEvent};
use crate::truck_world::{HistoryRegistry, StartupRuntime, WeatherRuntime};
use crate::world_math::{angle_f2pi, vec3_plane_hit_t};
use crate::{arr3, ge_or_unordered, gt_or_unordered, le_or_unordered, v3};
use openkor_ai::host::AiHost;
use openkor_ai::world::AiWorld;
use openkor_math::{Mat3x4, Vec3, safe_sqrt};
use openkor_physics::vehicle_physics::MAX_WHEELS;
use openkor_physics::vehicle_state::{
    CarHitDebrisInput, CarHitEventsInput, CarHitPlanInput, FollowLeaderInput,
    car_follow_leader_decide, car_hit_debris, car_hit_events_compute, car_hit_plan,
};

use super::registry::VehicleFleet;
use super::types::{
    CabDispatchKind, VehicleKind, car_type_record, ramp_54a330, rotate_dir_mat,
    transform_point_mat, wheels_mean,
};

pub(super) const QUARTER_PI_F32: f32 = f32::from_bits(0x3f49_0fdb); // pi/4
const HALF_PI_F32: f32 = f32::from_bits(0x3fc9_0fdb); // pi/2
const INV_127_F64: f64 = f64::from_bits(0x3f80_2040_8102_0408); // 1/127
const COS_30_DEG: f64 = f64::from_bits(0x3feb_b645_a1ca_c083); // ~0.866

impl VehicleFleet {
    // -----------------------------------------------------------------------
    // Events, Give-Way, Follow-Leader, Contacts, Hits & Stepping (Task 3.2)
    // -----------------------------------------------------------------------

    /// Retail `Car_HandleEvent` (`vehicle.cpp:10293`).
    pub fn car_handle_event<H: SceneHost>(
        &mut self,
        id: TruckCarId,
        event: CarSceneEvent,
        fleet: &MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        host: &mut H,
    ) -> i32 {
        match event {
            CarSceneEvent::SpeedLimit { speed_arg } => {
                if let Some(v) = self.get_mut(id) {
                    v.i20320 = 1;
                    v.f5164_speed_limit = (f64::from(speed_arg) * 0.1) as f32;
                }
                1
            }
            CarSceneEvent::EdgeHold => {
                if let Some(v) = self.get_mut(id) {
                    v.i20324 = 1;
                }
                1
            }
            CarSceneEvent::RoadFlag { value } => {
                if let Some(v) = self.get_mut(id) {
                    if value == 0 {
                        v.i20316 = 0;
                    } else {
                        v.i4000 = 1;
                    }
                }
                1
            }
            CarSceneEvent::RopeStrip { a, b, width } => {
                let Some(cab_id) = self.get(id).and_then(|v| v.cab) else {
                    return 0;
                };
                let Some(cab) = cabs.get_mut(cab_id) else {
                    return 0;
                };
                let k = cab.engine.patch_count_10704;
                if !(0..4).contains(&k) {
                    host.on_fatal(&format!("Car_HandleEvent(31): patch slot overflow k={k}"));
                    return 0;
                }
                let d = b - a;
                let len = d.length();
                if !(0.01..=1.5).contains(&width) || !(0.1..=100.0).contains(&len) {
                    host.on_fatal(&format!(
                        "Car_HandleEvent(31): invalid rope strip width={width} len={len}"
                    ));
                    return 0;
                }
                let dir = d.scale((1.0 / len) as f32);
                let side = rotate_dir_mat(&Mat3x4::rotation_z(HALF_PI_F32), dir).scale(0.5);
                let ku = k as usize;
                cab.engine.patch_flags_10688[ku] = width.to_bits() as i32;
                // Retail quad winding (`vehicle.cpp:10350-10356`): `[a-h, a+h, b+h, b-h]`.
                cab.engine.patch_quads_10496[ku] = [a - side, a + side, b + side, b - side];
                cab.engine.patch_count_10704 += 1;
                1
            }
            CarSceneEvent::FireZone { mask, station_mat } => {
                let Some((body_id, car_type, eff_state)) = self
                    .get(id)
                    .map(|v| (v.body, v.car_type, v.effect_21568.state_10176))
                else {
                    return 0;
                };
                if matches!(eff_state, 1..=3) {
                    return 0;
                }
                // Deviation DEV-023: shift 2-bit pump masks for pumps 0, 1, and 2 (retail
                // tested `(mask & 12) == 1` and `(mask & 48) == 1`, which were always false, and
                // used an identity matrix instead of `station_mat`), evaluate actual pump fire
                // centers `(-9, 1, 1)`, `(0, 1, 1)`, `(8, 1, 1)` with a tightened `2.5 m` radius
                // (`6.25 m^2`) so adjacent highway traffic is outside the flame column, and
                // require `2.0 s` of continuous exposure before ignition so vehicles driving past
                // tight roadside stations (`au_030`, `aj_025`) do not instantly burst into flames.
                const PUMP_SLOTS: [(u32, f32); 3] = [(0, -9.0_f32), (2, 0.0_f32), (4, 8.0_f32)];
                const FIRE_ZONE_RADIUS_SQ: f64 = 2.5 * 2.5;
                const FIRE_ZONE_IGNITE_DELAY_SECS: f64 = 2.0;
                const FIRE_ZONE_MAX_STEP_SECS: f64 = 0.25;
                let lamp_local = car_type_record(catalog, car_type)
                    .map_or(Vec3::ZERO, |r| v3(r.cam_lamp_vecs_1856[4]));
                let now = host.game_time();
                if let Some(body) = fleet.get(body_id) {
                    let w_pt = transform_point_mat(&body.item.mat500, lamp_local);
                    let near_burning_pump = PUMP_SLOTS.iter().any(|&(shift, x_off)| {
                        ((mask >> shift) & 3) == 1 && {
                            let p_ref =
                                transform_point_mat(&station_mat, Vec3::new(x_off, 1.0, 1.0));
                            (w_pt - p_ref).length_sq() < FIRE_ZONE_RADIUS_SQ
                        }
                    });
                    if near_burning_pump && let Some(v) = self.get_mut(id) {
                        let dt = now - v.give_way.fire_zone_last_time;
                        if dt > 0.0 && dt <= FIRE_ZONE_MAX_STEP_SECS {
                            v.give_way.fire_zone_exposure_secs += dt as f32;
                        } else if dt < 0.0 || dt > FIRE_ZONE_MAX_STEP_SECS {
                            v.give_way.fire_zone_exposure_secs = 0.0;
                        }
                        v.give_way.fire_zone_last_time = now;
                        if f64::from(v.give_way.fire_zone_exposure_secs)
                            >= FIRE_ZONE_IGNITE_DELAY_SECS
                        {
                            let ignited = v.effect_21568.start(0.0, now as f32);
                            let car_type = v.car_type;
                            v.give_way.fire_zone_exposure_secs = 0.0;
                            if ignited
                                && car_type_record(catalog, car_type)
                                    .is_some_and(|r| r.fuel_flag == 3)
                            {
                                // Deviation DEV-054: initial fuel-tanker ignition signal.
                                host.on_tanker_ignited(id);
                            }
                        }
                    }
                }
                0
            }
        }
    }

    /// Retail `Car_GiveWay` (`vehicle.cpp:11805`): classifies collision fault (`0..=6`) for police/AI.
    pub fn car_give_way<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        fleet: &MoverFleet,
        ai: &AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) -> Option<MoverId> {
        let now = host.game_time();
        let body_id = {
            let v = self.get_mut(id)?;
            v.give_way.pending_20600 = 0;
            if v.give_way.cooldown_20604 != 0
                || f64::from(v.give_way.cooldown_dur_20616)
                    < now - f64::from(v.give_way.fault_time_20612)
            {
                v.give_way.fault_20596 = 0;
                v.give_way.fault_amount_20628 = 0.0;
                v.give_way.other_body_20632 = None;
            }
            v.body
        };
        let body = fleet.get(body_id)?;
        if body.item.flag_1204 == 0
            || body.item.flags_896 == 0
            || host.net_player_count() > 1
            || body.item.net_slave_372 != 0
        {
            return None;
        }
        let other_mover = body.item.q912.hit_mover?;
        let other_body = fleet.get(other_mover)?;

        {
            let v = self.get_mut(id)?;
            if v.give_way.cooldown_20604 != 0
                && f64::from(v.give_way.cooldown_dur_20616)
                    > now - f64::from(v.give_way.fault_time_20612)
            {
                return None;
            }
            v.give_way.cooldown_20604 = 0;
            v.give_way.cooldown_dur_20616 = 10.0;
        }

        let fwd = Vec3::new(
            body.item.mat548.m[3],
            body.item.mat548.m[4],
            body.item.mat548.m[5],
        );
        let mv = v3(other_body.item.saved_vel_452);
        let spd = mv.length() as f32;
        let m548_other = other_body.item.mat548;
        let dv = v3(other_body.item.vel) - mv;
        let len = dv.length();
        if len > 100.0 || len < 2.0 {
            return None;
        }

        let sv = v3(body.item.saved_vel_452);
        let dd = (f64::from(sv.z) - f64::from(mv.z)) * (f64::from(mv.z) + f64::from(sv.z))
            + (f64::from(sv.y) - f64::from(mv.y)) * (f64::from(mv.y) + f64::from(sv.y))
            + (f64::from(sv.x) - f64::from(mv.x)) * (f64::from(mv.x) + f64::from(sv.x));
        let ahead6 = if dd > 0.0 { 6 } else { 0 };
        let other_car = self.find_by_body(other_mover);

        let finish = |vehicles: &mut VehicleFleet, st: i32| -> Option<MoverId> {
            if len < 3.0 {
                return other_car.map(|_| other_mover);
            }
            let amount = safe_sqrt(
                (len - 3.0)
                    * f64::from(other_body.item.mass_3268)
                    * f64::from_bits(0x3efa_36e2_eb1c_432d),
            ) as f32;
            if let Some(v) = vehicles.get_mut(id) {
                if st != 0 {
                    v.give_way.cooldown_20604 = 0;
                } else {
                    v.give_way.cooldown_20604 = 1;
                    v.give_way.cooldown_dur_20616 = (v3(body.item.vel).length()
                        * f64::from(f32::from_bits(0x3eaa_aaab))
                        + 10.0) as f32;
                }
                v.give_way.fault_time_20612 = now as f32;
                v.give_way.fault_20596 = st;
                v.give_way.pending_20600 = st;
                v.give_way.fault_amount_20628 = amount;
                v.give_way.other_body_20632 = other_car.map(|_| other_mover);
            }
            other_car.map(|_| other_mover)
        };

        let room_object_at =
            |room_node: HostNodeHandle, pos: Vec3, host: &mut H, ai_host: &mut dyn AiHost| {
                let name = host.node_name(room_node)?;
                let room_id = ai.room_id_by_name(&name);
                if room_id == -1 {
                    return None;
                }
                let p = ai.get_position_id_rv(room_id, pos.x, pos.y, pos.z, ai_host);
                if p.road == -1
                    && p.node == -1
                    && p.t == 0.0
                    && p.segment == 0
                    && p.object == 0
                    && p.flags == 0
                {
                    return None;
                }
                let rp = ai.road_get_parameters(p, ai_host);
                let rn = rp.room_name?;
                if host.scene_find_node(HostNodeHandle::NULL, rn).is_null() {
                    return None;
                }
                Some(p)
            };

        let mut st = 0;
        let mut keep = 0;
        let mut skip_keep = false;
        'road_rules: {
            if other_car.is_none() {
                break 'road_rules;
            }
            let pos1_w = Vec3::new(
                body.item.mat548.m[9],
                body.item.mat548.m[10],
                body.item.mat548.m[11],
            );
            let pos2_w = Vec3::new(m548_other.m[9], m548_other.m[10], m548_other.m[11]);
            let Some(p1_raw) = room_object_at(body.item.saved_room, pos1_w, host, ai_host) else {
                break 'road_rules;
            };
            let Some(p2_raw) = room_object_at(other_body.item.saved_room, pos2_w, host, ai_host)
            else {
                break 'road_rules;
            };
            let p1 = ai.road_right_direction_of(p1_raw, ai_host);
            let p2 = ai.road_right_direction_of(p2_raw, ai_host);
            let r1 = ai.road_get_parameters(p1, ai_host);
            let r2 = ai.road_get_parameters(p2, ai_host);
            let wide = r1.surface_kind > 1;
            let half0 = (r1.width * 0.5) as f32;
            let c_pt = v3(ai.road_coordinates_f32(p1, ai_host));
            let tn = v3(ai.road_tangent_f32(p1, ai_host)).normalized();
            let mut side_n = tn.cross(AXIS_Z).normalized();
            let r_off = c_pt - pos1_w;
            let _ = ai.road_coordinates_f32(p2, ai_host);
            let _ = ai.road_tangent_f32(p2, ai_host);
            if tn.dot(fwd) < 0.0 {
                side_n = -side_n;
            }
            let place = (r1.flags & 12) != 0;
            let w_dir = if r_off.cross(AXIS_Z).dot(tn) < 0.0 {
                -tn
            } else {
                tn
            };

            let lane_pad = 2.0_f32;
            let half = (f64::from(half0) + f64::from(lane_pad)) as f32;
            let mut lo = (f64::from(half) + 1.0) as f32;
            let mut hi = -lo;
            let mut found = false;
            let m548 = &body.item.mat548;
            for (idx, pt_arr) in body.active_pts.iter().enumerate() {
                if body.active_flags.get(idx).copied().unwrap_or(0) == 0 {
                    continue;
                }
                if found {
                    break;
                }
                let q = transform_point_mat(m548, v3(*pt_arr));
                let v_lat = (f64::from(c_pt.y) - f64::from(q.y)) * f64::from(side_n.y)
                    + (f64::from(c_pt.x) - f64::from(q.x)) * f64::from(side_n.x);
                if v_lat < f64::from(lo) {
                    lo = v_lat as f32;
                }
                if v_lat > f64::from(hi) {
                    hi = v_lat as f32;
                }
                if (!place && v_lat > -f64::from(half) && v_lat < f64::from(half))
                    || (place && v_lat < f64::from(lane_pad) && v_lat > -f64::from(half))
                {
                    found = true;
                }
            }
            if !found {
                let q = transform_point_mat(m548, Vec3::ZERO);
                let v_lat = (f64::from(c_pt.y) - f64::from(q.y)) * f64::from(side_n.y)
                    + (f64::from(c_pt.x) - f64::from(q.x)) * f64::from(side_n.x);
                if v_lat < f64::from(lo) {
                    lo = v_lat as f32;
                }
                if v_lat > f64::from(hi) {
                    hi = v_lat as f32;
                }
                if (!place && v_lat > -f64::from(half) && v_lat < f64::from(half))
                    || (place && v_lat < f64::from(lane_pad) && v_lat > -f64::from(half))
                {
                    found = true;
                }
            }

            let (from1, to1) = ai.road_edge_node_ids(p1.road);
            let (from2, to2) = ai.road_edge_node_ids(p2.road);
            let (a1, b1) = (from1 as i16, to1 as i16);
            let (a2, b2) = (from2 as i16, to2 as i16);
            let same_road = ((a1 == a2 && b1 == b2) || (a1 == b2 && b1 == a2))
                && (r1.flags & 48) == 0
                && (r2.flags & 48) == 0;
            if !found || !same_road {
                break 'road_rules;
            }

            let sp = sv.length() as f32;
            let lr = r_off.length() as f32;
            let vel_dir = if sp > 0.0 {
                Vec3::new(
                    (f64::from(sv.x) / f64::from(sp)) as f32,
                    (f64::from(sv.y) / f64::from(sp)) as f32,
                    (f64::from(sv.z) / f64::from(sp)) as f32,
                )
            } else {
                fwd
            };
            let dw = w_dir.dot(fwd);
            let fwd_ok = dw > 0.0;
            let fwd_strong = dw > 0.8;
            let vel_ok = vel_dir.dot(w_dir) > 0.8;
            let backward = vel_dir.dot(fwd) < -0.8;
            if sp > 1.0 {
                if !fwd_ok && f64::from(lr) > 1.5 && !wide {
                    return finish(self, 1);
                }
                if backward {
                    return finish(self, 3);
                }
                if !fwd_strong || !vel_ok {
                    return finish(self, 2);
                }
                if !wide && f64::from(hi) > 0.3 && lo < 0.0 {
                    return finish(self, 5);
                }
                break 'road_rules;
            }
            if !fwd_ok || !fwd_strong {
                return finish(self, 4);
            }
            let n2 = ((f64::from(half0) - f64::from(lr)) / 3.0) as i32 + 1;
            if n2 <= 1 {
                st = 0;
                skip_keep = true;
                break 'road_rules;
            }
            let p_self = v3(body.pos536());
            let mut blocked_by_queue = false;
            for (slot_opt, &dsq) in body
                .item
                .contact_slots
                .iter()
                .zip(body.item.slot_dist_sq.iter())
            {
                let Some(nb_id) = *slot_opt else {
                    break;
                };
                if nb_id == body_id || ge_or_unordered(f64::from(dsq), 1000.0) {
                    continue;
                }
                if let Some(nb) = fleet.get(nb_id) {
                    let nb_pos = v3(nb.pos536());
                    let local_nb = transform_point_mat(&body.item.mat644, nb_pos);
                    if ge_or_unordered(f64::from(local_nb.x).abs(), f64::from(local_nb.y)) {
                        continue;
                    }
                    let d3 = p_self - nb_pos;
                    if d3.dot(v3(nb.item.saved_vel_452)) > 0.0 {
                        blocked_by_queue = true;
                        break;
                    }
                }
            }
            if blocked_by_queue {
                keep = 0;
            } else {
                return finish(self, 4);
            }
        }
        if !skip_keep {
            st = keep;
        }
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if ahead6 == 6 && (!(spd > 5.0) || !(mv.dot(fwd) < 0.0)) {
            st = 6;
        }
        finish(self, st)
    }

    /// Retail `Car_FollowLeader` (`vehicle.cpp:4114`), delegating to `car_follow_leader_decide`.
    pub fn car_follow_leader<H: SceneHost>(
        &self,
        id: TruckCarId,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        let Some((body_id, cab_id)) = self.get(id).and_then(|v| Some((v.body, v.cab?))) else {
            return;
        };
        let (room, mat, vel, spin, pos, rad, move_mode, leader_opt) = match fleet.get(body_id) {
            Some(b) => (
                b.item.room,
                b.item.mat500,
                b.item.vel,
                b.item.local_spin,
                b.pos536(),
                b.item.radius_3272,
                b.move_mode,
                b.item.contact_slots[0],
            ),
            None => return,
        };
        let Some(leader_id) = leader_opt else {
            cabs.set_control_mode(
                cab_id,
                1,
                room,
                &mat,
                v3(vel),
                v3(spin),
                catalog,
                startup,
                host,
            );
            return;
        };
        let Some(leader) = fleet.get(leader_id) else {
            cabs.set_control_mode(
                cab_id,
                1,
                room,
                &mat,
                v3(vel),
                v3(spin),
                catalog,
                startup,
                host,
            );
            return;
        };
        let Some(cab) = cabs.get(cab_id) else {
            return;
        };
        let dec = car_follow_leader_decide(&FollowLeaderInput {
            leader_inv_mat: leader.active_inv_matrix(),
            leader_pos_3336: [
                leader.item.saved_mat_3336.m[9],
                leader.item.saved_mat_3336.m[10],
                leader.item.saved_mat_3336.m[11],
            ],
            leader_vel_3300: leader.item.saved_vel_3300,
            leader_radius_3272: leader.item.radius_3272,
            leader_driven_1204: leader.item.flag_1204,
            car_pos_552: pos,
            car_vel_432: vel,
            car_radius_3288: rad,
            cab_mode_9784: cab.substep.mode_9784,
            cab_wheel_count_13120: cab.snap.wheel_count_copy_13120,
            cab_contact_13380: cab.snap.saved_airborne_13380,
            cab_contact_13420: cab.snap.saved_wheel_slip_13420,
            cab_contact_13452: cab.snap.saved_locked_13452,
            cab_race_flag_15448: cab.snap.gravel_hit_15448,
            frame_dt: host.frame_time(),
        });
        cabs.set_control_mode(
            cab_id,
            dec.control_mode,
            room,
            &mat,
            v3(vel),
            v3(spin),
            catalog,
            startup,
            host,
        );
        if dec.should_stop
            && (self.globals.flags_6796b0 & 4) == 0
            && move_mode != 3
            && fleet.find_overlap(body_id).is_none()
            && let Some(b) = fleet.get_mut(body_id)
        {
            b.move_mode = 3;
        }
    }

    /// Retail `Car_HitEvents` (`vehicle.cpp:4879`), delegating to `car_hit_events_compute`.
    pub fn car_hit_events<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        fleet: &MoverFleet,
        cabs: &CabFleet,
        host: &mut H,
    ) {
        let Some((body_id, cab_id, driven_wheels)) = self
            .get(id)
            .and_then(|v| Some((v.body, v.cab?, v.driven_wheels_10428)))
        else {
            return;
        };
        let Some(cab) = cabs.get(cab_id) else {
            return;
        };
        if cab.snap.saved_is_player_13484 != 1 {
            return;
        }
        let Some(body) = fleet.get(body_id) else {
            return;
        };
        let out = car_hit_events_compute(&CarHitEventsInput {
            has_live_body_13484_eq_1: true,
            has_hit_908: body.item.flags_892 != 0,
            hit_is_moving_body: body.item.q912.hit_mover.is_some(),
            mat_612: body.item.mat596.m,
            mat_660_rot: [
                body.item.mat644.m[0],
                body.item.mat644.m[1],
                body.item.mat644.m[2],
                body.item.mat644.m[3],
                body.item.mat644.m[4],
                body.item.mat644.m[5],
                body.item.mat644.m[6],
                body.item.mat644.m[7],
                body.item.mat644.m[8],
            ],
            mat_516_rot: [
                body.item.mat500.m[0],
                body.item.mat500.m[1],
                body.item.mat500.m[2],
                body.item.mat500.m[3],
                body.item.mat500.m[4],
                body.item.mat500.m[5],
                body.item.mat500.m[6],
                body.item.mat500.m[7],
                body.item.mat500.m[8],
            ],
            inertia_404: body.item.inertia_v404,
            vel_432: body.item.vel,
            prev_vel_468: body.item.saved_vel_452,
            spin_444: body.item.local_spin,
            torque_480: body.item.v464,
            contact_point_980: arr3(body.item.q912.point),
            contact_normal_992: arr3(body.item.q912.normal),
            scrape_thresh_904: body.item.last_contact_904,
            cab_active_13124: cab.snap.tipped_13124,
            driven_wheels_10428: driven_wheels,
            mass_412: body.item.mass,
            part_damages_15336: cab.snap.hit_impulse_15336,
            pos_536: body.pos536(),
            hit_mode_1428: body.item.i1412,
            hit_strength_1432: body.item.f1416,
        });
        if let Some(v) = self.get_mut(id) {
            for k in 0..10 {
                if (out.slot_mask & (1u32 << k)) != 0 {
                    v.hit_slots[k].active = 1;
                    v.hit_slots[k].strength = out.slot_strength[k];
                    v.hit_slots[k].point = v3(out.slot_pos[k]);
                }
            }
        }
        if out.send_lamps {
            self.send_lamps_packet(id, fleet, host);
        }
    }

    /// Retail `Car_Hit` (`vehicle.cpp:7243`): runs `car_give_way`, `car_hit_plan`,
    /// `AiWorld::hit_player` (with `Standard`/`Tractor` `ramps[1]` multiplier vs `Trailer` raw),
    /// fire effect trigger, `CabFleet::cab_hit`, front/rear `DamageProgress` advance, and
    /// `SceneFxEvent::DebrisBurst`.
    #[allow(clippy::too_many_arguments)]
    pub fn car_hit<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        point: Vec3,
        dir: Vec3,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        ai: &mut AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) {
        let Some((
            kind,
            partner,
            body_id,
            cab_opt,
            player_opt,
            car_type,
            sync_flags,
            spark_flag,
            half_damage,
            ramp0_val,
            ramp1_val,
        )) = self.get(id).map(|v| {
            (
                v.kind,
                v.hitch_partner,
                v.body,
                v.cab,
                v.player,
                v.car_type,
                v.sync_flags_20900,
                v.spark_flag_10808,
                i32::from(v.ramps_21152[7].range != 0 || v.half_damage_21556 != 0),
                v.ramps_21152[0].value(),
                v.ramps_21152[1].value(),
            )
        })
        else {
            return;
        };
        if (sync_flags & 128) == 0 || fleet.get(body_id).is_none_or(|b| b.item.net_slave_372 != 0) {
            return;
        }

        let _ = self.car_give_way(id, fleet, ai, ai_host, host);

        let (
            mass_412,
            has_hit_908,
            hit_has_other,
            hit_normal,
            mat_612,
            mat_500,
            spin_428,
            vel_432,
            fuel_548,
        ) = match fleet.get(body_id) {
            Some(b) => (
                b.item.mass,
                b.item.flags_892 as i32,
                b.item.q912.hit_mover.is_some(),
                b.item.q912.normal,
                b.item.mat596,
                b.item.mat500,
                b.item.local_spin,
                b.item.vel,
                b.item.mat500.m[8],
            ),
            None => return,
        };
        let model_kind = car_type_record(catalog, car_type).map_or(0, |r| r.fuel_flag);

        let plan = car_hit_plan(&CarHitPlanInput {
            ramp_value: ramp0_val,
            point: arr3(point),
            dir: arr3(dir),
            mass_412,
            has_cab: cab_opt.is_some(),
            hit_has_other_body: hit_has_other,
            hit_normal_z: hit_normal.z,
            spark_flag_10808: spark_flag,
            model_kind_2280: model_kind,
            flags_20900: sync_flags,
            has_hit_908,
            fuel_548,
            mat_612: mat_612.m,
            half_damage_21556: half_damage,
        });

        let now = host.game_time() as f32;
        if let Some(v) = self.get_mut(id) {
            if plan.kill_engine {
                v.give_way.engine_kill_time_20620 = now;
                v.give_way.engine_alive_20608 = 0;
            }
            if plan.set_spark_point {
                v.spark_flag_10808 = 1;
                v.spark_pt_10812 = point;
            }
        }
        if !plan.proceed_after_vcall {
            return;
        }

        // Retail vcall[45]: `Car_NotifyHit554bb0` vs `Car_NotifyTrailerHit55ef90`.
        let imp_mag = v3(plan.impulse).length();
        match kind {
            VehicleKind::Trailer => {
                if let Some(tractor_player) =
                    partner.and_then(|tid| self.get(tid)).and_then(|t| t.player)
                {
                    ai.hit_player(tractor_player, imp_mag / f64::from(mass_412), ai_host);
                }
            }
            VehicleKind::Standard | VehicleKind::Tractor => {
                if let Some(pl) = player_opt {
                    ai.hit_player(pl, ramp1_val * (imp_mag / f64::from(mass_412)), ai_host);
                }
            }
        }

        if plan.start_fire_effect
            && let Some(v) = self.get_mut(id)
        {
            let ignited = v.effect_21568.start(plan.l_val, now);
            let car_type = v.car_type;
            if ignited && car_type_record(catalog, car_type).is_some_and(|r| r.fuel_flag == 3) {
                // Deviation DEV-054: initial fuel-tanker ignition signal.
                host.on_tanker_ignited(id);
            }
        }

        if let Some(cab_id) = cab_opt {
            cabs.cab_hit(
                cab_id,
                v3(plan.local_v),
                v3(plan.impulse),
                plan.strength,
                catalog,
                host,
            );
        }

        if plan.skip_body_damage {
            return;
        }

        let mut cnt = 0_i32;
        let mut flag = 0_i32;
        let mut front_hit = false;
        let mut rear_diff = 0_i32;
        if let Some(body) = fleet.get_mut(body_id) {
            let mut progs: Vec<DamageProgress> =
                body.damage_slots.iter().map(|s| s.progress).collect();
            for entry in &plan.entries[..plan.front_entry_count] {
                let _ = DamageProgress::advance_indexed(
                    &mut progs,
                    entry.part_idx as isize,
                    entry.amount,
                    &mut cnt,
                    &mut flag,
                );
            }
            if cnt > 0 {
                front_hit = true;
            }
            let before_rear = cnt;
            for entry in &plan.entries[plan.front_entry_count..plan.total_entry_count] {
                let _ = DamageProgress::advance_indexed(
                    &mut progs,
                    entry.part_idx as isize,
                    entry.amount,
                    &mut cnt,
                    &mut flag,
                );
            }
            rear_diff = cnt - before_rear;
            for (dst, src) in body.damage_slots.iter_mut().zip(progs) {
                dst.progress = src;
            }
        }

        if let Some(v) = self.get_mut(id) {
            if front_hit {
                v.hit_slots[6].active = 1;
                v.hit_slots[6].point = point;
                v.hit_slots[6].strength = 1.0;
            }
            if rear_diff == 1 {
                v.hit_slots[4].active = 1;
                v.hit_slots[4].point = point;
                v.hit_slots[4].strength = 1.0;
            } else if rear_diff > 1 {
                v.hit_slots[5].active = 1;
                v.hit_slots[5].point = point;
                v.hit_slots[5].strength = 1.0;
            }
        }

        if cnt > 0 {
            let deb = car_hit_debris(&CarHitDebrisInput {
                local_v: plan.local_v,
                spin_428,
                mat_500_rot: [
                    mat_500.m[0],
                    mat_500.m[1],
                    mat_500.m[2],
                    mat_500.m[3],
                    mat_500.m[4],
                    mat_500.m[5],
                    mat_500.m[6],
                    mat_500.m[7],
                    mat_500.m[8],
                ],
                vel_432,
                cnt,
                flag,
            });
            host.on_fx_event(SceneFxEvent::DebrisBurst {
                pos: point,
                normal: hit_normal,
                vel: v3(deb.vel),
                size: deb.size,
                count: deb.kind,
                speed: deb.spd,
                kind: 1,
            });
        }
    }

    /// Retail `Car_TakeContacts` (`vehicle.cpp:6922`): copies cab physics snapshot into `sync`,
    /// projects extra wheels via `Wheels_Mean`, decays hit counter, triggers tire trails & mine hits.
    #[allow(clippy::too_many_arguments)]
    pub fn car_take_contacts<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        ignore_police: bool,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        ai: &mut AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) {
        let Some((
            body_id,
            cab_id,
            driven_wheels,
            total_wheels,
            sync_flags,
            extra_local,
            susp_travel,
        )) = self.get(id).and_then(|v| {
            Some((
                v.body,
                v.cab?,
                v.driven_wheels_10428.clamp(0, MAX_WHEELS as i32) as usize,
                v.wheel_count_10424.clamp(0, MAX_WHEELS as i32) as usize,
                v.sync_flags_20900,
                v.extra_wheel_local_10712,
                v.susp_travel_10584,
            ))
        })
        else {
            return;
        };

        let Some(cab_snap) = cabs.get(cab_id).cloned() else {
            return;
        };

        // Accumulate touching wheel contacts & validate wheel angles via `angle_f2pi`.
        let mut touch_sum = Vec3::ZERO;
        let mut touch_pts = [Vec3::ZERO; 3];
        let mut touch_cnt = 0usize;
        let mut wheel_flags = [0_i32; 9];
        let mut wheel_ang = [0.0_f32; MAX_WHEELS];
        let mut wheel_comp = [0.0_f32; MAX_WHEELS];
        for i in 0..driven_wheels {
            let w = cab_snap.wheels.saved_wheels[i];
            if w.touching != 0 {
                touch_sum += w.point;
                if touch_cnt < 3 {
                    touch_pts[touch_cnt] = w.point;
                }
                touch_cnt += 1;
            }
            let t = cab_snap.snap.saved_locked_13452[i];
            wheel_flags[i] = if w.touching != 0 && t != 0 { t } else { 0 };
            wheel_comp[i] = cab_snap.snap.saved_spring_13128[i];
            if let Some(a) = angle_f2pi(cab_snap.snap.saved_wheel_angle_13164[i]) {
                wheel_ang[i] = a;
            } else {
                host.on_fatal("Car_TakeContacts: bad wheel angle");
            }
        }

        // Extra (non-driven) wheels projected onto mean ground plane (`vehicle.cpp:6962-6990`).
        if total_wheels > driven_wheels {
            let mean_plane = wheels_mean(&cab_snap, driven_wheels);
            let m = &cab_snap.snap.mat10736;
            let m_inv = &cab_snap.snap.mat10784.m;
            let ray_dir = Vec3::new(m.m[6], m.m[7], m.m[8]);
            for k in driven_wheels..total_wheels {
                let extra_idx = k - driven_wheels;
                wheel_flags[k] = 0;
                let Some((mean_p, mean_n)) = mean_plane else {
                    wheel_comp[k] = susp_travel[k];
                    continue;
                };
                let q = extra_local[extra_idx];
                let wp = transform_point_mat(m, q);
                let (hit_pt, _) =
                    vec3_plane_hit_t(arr3(mean_p), arr3(mean_n), arr3(wp), arr3(ray_dir));
                let z = f64::from(hit_pt[0]) * f64::from(m_inv[2])
                    + f64::from(hit_pt[2]) * f64::from(m_inv[8])
                    + f64::from(hit_pt[1]) * f64::from(m_inv[5])
                    + f64::from(m_inv[11]);
                let mut h =
                    (f64::from(q.z) - f64::from(cab_snap.snap.water_drag_coeff_13492) - z) as f32;
                if h > susp_travel[k] {
                    h = susp_travel[k];
                } else if h < 0.0 {
                    h = 0.0;
                }
                wheel_comp[k] = h;
            }
        }

        // Tire trails (`Trail_Follow`, `vehicle.cpp:7029-7047`) using `susp_track_13552` (`i13520[8..]`).
        if (sync_flags & 16) != 0 && self.globals.trails_enabled_6961f8 {
            let car_node = fleet
                .get(body_id)
                .map_or(HostNodeHandle::NULL, |b| b.item.host_node);
            let has_3d_cab = host.has_3d_cab_view();
            for j in 0..driven_wheels {
                let slip_mark = cab_snap.wheels.slip_mark_13520[j];
                if slip_mark != 0 {
                    let opp = (j + 2) % 4;
                    let s_j = cab_snap.wheels.susp_track_13552[j];
                    let s_opp = cab_snap.wheels.susp_track_13552[opp];
                    let speed = if s_j > s_opp {
                        ((f64::from(s_j) + f64::from(s_opp)) * 0.5) as f32
                    } else {
                        s_j
                    };
                    let mut wq = cab_snap.wheels.wheel_queries[j];
                    if !has_3d_cab {
                        wq.hit_node = car_node;
                    }
                    host.on_trail_follow(j, speed, slip_mark - 1, &wq);
                    if let Some(cab) = cabs.get_mut(cab_id) {
                        cab.wheels.slip_mark_13520[j] = 0;
                    }
                }
            }
        }

        // Compute ground plane mean point, normal & angles (`vehicle.cpp:6995-7028`).
        let mut gp = [0_i32; 11];
        if touch_cnt > 0 && cab_snap.snap.tipped_13124 == 0 {
            let nrm = if touch_cnt >= 3 {
                let a = touch_pts[2] - touch_pts[0];
                let b = touch_pts[1] - touch_pts[0];
                let c = Vec3::new(
                    (f64::from(a.z) * f64::from(b.y) - f64::from(a.y) * f64::from(b.z)) as f32,
                    (f64::from(b.z) * f64::from(a.x) - f64::from(a.z) * f64::from(b.x)) as f32,
                    (f64::from(a.y) * f64::from(b.x) - f64::from(b.y) * f64::from(a.x)) as f32,
                )
                .normalized();
                let d = f64::from(c.z) * f64::from(cab_snap.snap.saved_ground_normal_11072.z)
                    + f64::from(c.y) * f64::from(cab_snap.snap.saved_ground_normal_11072.y)
                    + f64::from(c.x) * f64::from(cab_snap.snap.saved_ground_normal_11072.x);
                if d > 0.0 {
                    c
                } else {
                    Vec3::new(-c.x, -c.y, -c.z)
                }
            } else {
                cab_snap.snap.saved_ground_normal_11072
            };
            if nrm.z >= 0.5 {
                let cnt_f = touch_cnt as f64;
                gp[0] = 1;
                gp[1] = ((f64::from(touch_sum.x) / cnt_f) as f32).to_bits() as i32;
                gp[2] = ((f64::from(touch_sum.y) / cnt_f) as f32).to_bits() as i32;
                gp[3] = ((f64::from(touch_sum.z) / cnt_f) as f32).to_bits() as i32;
                gp[4] = nrm.x.to_bits() as i32;
                gp[5] = nrm.y.to_bits() as i32;
                gp[6] = nrm.z.to_bits() as i32;
                gp[7] = cab_snap.snap.saved_angles_13084.y.to_bits() as i32;
                gp[8] = cab_snap.snap.saved_angles_13084.z.to_bits() as i32;
                gp[9] = cab_snap.snap.saved_angles_13084.x.to_bits() as i32;
            }
        }

        // Write synced telemetry onto `VehicleState`.
        let horn = cab_snap.snap.skid_flag_15384;
        let (body_mat596, body_mat740) = self
            .get(id)
            .and_then(|v| fleet.get(v.body))
            .map_or((Mat3x4::IDENTITY, Mat3x4::IDENTITY), |b| {
                (b.item.mat596, b.item.mat740)
            });
        let mut clear_cab_horn = false;
        if let Some(v) = self.get_mut(id) {
            v.sync.mat_20640 = cab_snap.snap.mat10736;
            v.sync.rail_vel_20688 = cab_snap.snap.saved_vel_10832;
            v.sync.vel_20700 = cab_snap.snap.saved_proj_vel_10844;
            v.sync.cam_eye_20712 = cab_snap.snap.saved_body_spin_10868;
            v.sync_steer_20736 = cab_snap.snap.saved_steer_13160;
            v.sync_wheel_ang_20772 = wheel_ang;
            v.sync_wheel_comp_20740 = wheel_comp;
            v.sync_wheel_flags_20864 = wheel_flags;
            v.sync_room = cab_snap.pose.room11084;
            v.sync_light_20856 = cab_snap.snap.braking_flag_13508;
            v.sync_light_20860 = cab_snap.snap.reverse_flag_13512;
            v.sync_wheel_flags_20864[8] = cab_snap.snap.launch_flag_13516;
            let prev_hit_decay = v.sync_ground_plane_20812[10];
            v.sync_ground_plane_20812 = gp;
            v.sync_ground_plane_20812[10] = if cab_snap.snap.last_hit_step_15372 != 0 {
                2
            } else {
                (prev_hit_decay.min(2) - 1).max(0)
            };
            v.sync_gravity_20724 = cab_snap.snap.saved_gravity_13072;

            // Horn bits (`vehicle.cpp:7048-7056`).
            if horn != 0 && (v.sync_flags_20900 & 64) != 0 {
                v.net_flags_10164 |= if horn == 2 { 0x10000 } else { 0x8000 };
                clear_cab_horn = true;
            } else {
                v.net_flags_10164 &= !0x8000;
            }
            v.net_flags_10164 &= !0x10000;

            // Four lamp wheel contacts (`vehicle.cpp:7068-7089`).
            const LAMP_Z_LIMIT: f64 = f64::from_bits(0x4009_21f9_f01b_866e);
            v.lamp_mask_10273 = 0;
            for i in 0..4 {
                let k = (v.lamp_wheel_idx_20400[i] as usize).min(MAX_WHEELS - 1);
                let cw = cab_snap.wheels.saved_wheels[k];
                if cw.touching == 0 {
                    v.lamp_flag_10274[i] = 0;
                    v.lamp_pos_10284[i] = Vec3::ZERO;
                    v.lamp_dir_10332[i] = Vec3::AXIS_Z;
                    continue;
                }
                v.lamp_mask_10273 |= 1 << i;
                // Retail `Car_TakeContacts` (`vehicle.cpp:7083-7088`): `lampFlag10274[i] = (mat.kind0 == 1)`,
                // `Ct_Through` transforms through `body.mat596` then `body.mat740`.
                v.lamp_flag_10274[i] = u8::from(cw.query.material.is_some_and(|m| m.kind0 == 1));
                let lp =
                    transform_point_mat(&body_mat740, transform_point_mat(&body_mat596, cw.point));
                let ld = rotate_dir_mat(&body_mat740, rotate_dir_mat(&body_mat596, cw.normal));
                v.lamp_pos_10284[i] = lp;
                v.lamp_dir_10332[i] = ld;
                if (f64::from(lp.z) - f64::from(v.lamp_base_z_10280)).abs() > LAMP_Z_LIMIT {
                    v.lamp_flag_10274[i] = 0;
                    v.lamp_pos_10284[i] = Vec3::ZERO;
                    v.lamp_dir_10332[i] = Vec3::AXIS_Z;
                }
            }

            for i in 0..MAX_WHEELS {
                v.i21120[i] = cab_snap.wear.wear_ramps[3 + i].level;
            }
        }
        if clear_cab_horn && let Some(cab) = cabs.get_mut(cab_id) {
            cab.snap.skid_flag_15384 = 0;
        }

        // Mine hit triggers `Mine_Explode` + `Car_Hit` (`vcall 41`).
        if cab_snap.snap.gravel_hit_15448 != 0 {
            let pt = cab_snap.snap.gravel_point_15464;
            let imp = cab_snap.snap.gravel_impulse_15452.scale(25.0);
            if !ignore_police {
                host.on_mine_explode(cab_snap.snap.gravel_hit_15448);
            }
            self.car_hit(id, pt, imp, fleet, cabs, catalog, ai, ai_host, host);
        }
    }

    /// Retail `Car_Step` (`vehicle.cpp:6659`), returning `(active, out_flags)`.
    #[allow(clippy::too_many_arguments)]
    pub fn car_step<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        ai: &mut AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) -> (bool, u32) {
        let Some(out_flags) = self.car_step_pre(id, fleet, cabs, catalog, ai, host) else {
            return (false, 0);
        };
        self.car_step_post(id, out_flags, fleet, cabs, ai, ai_host, host)
    }

    /// Pre-vcall-14 phase of retail `Car_Step` (`vehicle.cpp:6670-6792`).
    /// Returns `Some(out_flags)` if the caller should invoke `Vehicle_FrameStep` (vcall 14)
    /// and then [`Self::car_step_post`], or `None` if `Car_Step` exited early.
    pub(crate) fn car_step_pre<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        ai: &mut AiWorld,
        host: &mut H,
    ) -> Option<u32> {
        let (body_id, cab_opt, copter_opt, player_opt, sync_flags) = self
            .get(id)
            .map(|v| (v.body, v.cab, v.copter, v.player, v.sync_flags_20900))?;
        if (self.globals.flags_6796b0 & 1) == 0 {
            host.on_queue_post_event_mover(body_id, 1);
            return None;
        }
        if fleet
            .get(body_id)
            .is_some_and(|b| b.item.net_slave_372 != 0)
        {
            return None;
        }

        if let Some(b) = fleet.get_mut(body_id) {
            b.item.frame_phase_3556 = 2;
        }
        self.sync_mover_collision_meta(id, fleet);
        fleet.save_state(body_id);
        fleet.update_lying(body_id, host);

        let mut out_flags = 0u32;
        if let Some(v) = self.get_mut(id) {
            v.i20316 = 1;
            v.i4000 = 0;
            v.i20320 = 0;
            v.i20324 = 0;
        }
        if let Some(cab) = cab_opt.and_then(|cid| cabs.get_mut(cid)) {
            cab.engine.patch_count_10704 = 0;
        }

        // Non-reentrant `Light_Set` event query -> `Car_HandleEvent`.
        let now_gt = host.game_time();
        if let Some((room, pos)) = fleet.get(body_id).map(|b| (b.item.room, v3(b.pos536()))) {
            let events = host.query_light_set_events(room, pos);
            for ev in events {
                let _ = self.car_handle_event(id, ev, fleet, cabs, catalog, host);
            }
        }
        // Deviation DEV-023: reset fire-zone dwell timer once per step only if no FireZone event
        // matched a burning pump this tick (handles overlapping twin stations such as `cc.b3d`).
        if let Some(v) = self.get_mut(id)
            && v.give_way.fire_zone_last_time != now_gt
        {
            v.give_way.fire_zone_exposure_secs = 0.0;
            v.give_way.fire_zone_last_time = f64::NEG_INFINITY;
        }
        if self.get(id).is_some_and(|v| v.i20320 != 0) {
            out_flags |= 32;
        }

        if let Some(b) = fleet.get_mut(body_id)
            && (((self.globals.flags_6796b0 & 4) != 0 && b.move_mode == 3) || copter_opt.is_some())
        {
            b.move_mode = 2;
        }

        // Fire propagation & fuel/burnout drain (`sync_flags & 0x100`, `vehicle.cpp:6695-6758`).
        let mv_dt = host.main_view_dt() as f32;
        let mv_now = host.main_view_time();
        if (sync_flags & 0x100) != 0 {
            let burn_dur = self.globals.fire_drain_div_6796c4;
            if let Some(v) = self.get_mut(id) {
                v.effect_21568.step_light(now_gt, burn_dur);
            }
            let (eff_state, my_type) = self
                .get(id)
                .map_or((0, 0), |v| (v.effect_21568.state_10176, v.car_type));
            if matches!(eff_state, 1 | 2) {
                if let Some(cab) = cab_opt.and_then(|cid| cabs.get_mut(cid)) {
                    let div = self.globals.fire_drain_div_6796c4.max(1e-6);
                    let r = mv_dt / div;
                    let p0 = (cab.wear.ramps[0].pos - r).max(0.0);
                    cab.wear.ramps[0].set_position(p0);
                    let p1 = (cab.wear.ramps[1].pos - 0.2 * r).max(0.0);
                    cab.wear.ramps[1].set_position(p1);
                }
                let mut expired = false;
                if self
                    .get(id)
                    .is_some_and(|v| mv_now - f64::from(v.effect_21568.timer_4) > 5.0)
                {
                    let (extinguished, _ran_empty) = self.car_effect_end_at(id, 0, now_gt as f32);
                    expired = extinguished;
                }
                if expired
                    && let Some(pl) = player_opt
                    && let Some(mut st) = ai.player_get_state(pl)
                {
                    if le_or_unordered(st[12].d8, 0.0) {
                        st[12].dw0 = 0;
                    } else {
                        st[12].d8 -= 0.25;
                        if le_or_unordered(st[12].d8, 0.0) {
                            st[12].dw0 = 0;
                        }
                    }
                    let _ = ai.player_set_state(pl, &st);
                }
            } else if let Some(body) = fleet.get(body_id) {
                let my_tank_loc = car_type_record(catalog, my_type)
                    .map_or(Vec3::ZERO, |r| v3(r.cam_lamp_vecs_1856[4]));
                let my_tank = transform_point_mat(&body.item.mat500, my_tank_loc);
                let mut near_burning = false;
                for (slot_opt, &dist_sq) in body
                    .item
                    .contact_slots
                    .iter()
                    .zip(body.item.slot_dist_sq.iter())
                {
                    let Some(nb_body) = *slot_opt else {
                        break;
                    };
                    if dist_sq > 1000.0 {
                        break;
                    }
                    if let Some(nb_car) = self.find_by_body(nb_body)
                        && let Some(nv) = self.get(nb_car)
                        && nv.effect_21568.is_burning_or_exploded()
                        && let Some(nb_b) = fleet.get(nb_body)
                    {
                        let nb_tank_loc = car_type_record(catalog, nv.car_type)
                            .map_or(Vec3::ZERO, |r| v3(r.cam_lamp_vecs_1856[4]));
                        let nb_tank = transform_point_mat(&nb_b.active_matrix(), nb_tank_loc);
                        if (my_tank - nb_tank).length_sq() < 10.0 {
                            near_burning = true;
                        }
                    }
                }
                if let Some(v) = self.get_mut(id) {
                    if near_burning {
                        if now_gt - f64::from(v.give_way.fire_contact_timer_20524) > 5.0 {
                            let ignited = v.effect_21568.start(0.0, now_gt as f32);
                            let car_type = v.car_type;
                            if ignited
                                && car_type_record(catalog, car_type)
                                    .is_some_and(|r| r.fuel_flag == 3)
                            {
                                // Deviation DEV-054: initial fuel-tanker ignition signal.
                                host.on_tanker_ignited(id);
                            }
                        }
                    } else {
                        v.give_way.fire_contact_timer_20524 = now_gt as f32;
                    }
                }
            }
        }
        Some(out_flags)
    }

    /// Post-vcall-14 phase of retail `Car_Step` (`vehicle.cpp:6794-6890`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn car_step_post<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        mut out_flags: u32,
        fleet: &mut MoverFleet,
        cabs: &CabFleet,
        ai: &AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) -> (bool, u32) {
        let Some((body_id, cab_opt, copter_opt, player_opt)) =
            self.get(id).map(|v| (v.body, v.cab, v.copter, v.player))
        else {
            return (false, 0);
        };
        let _ = host;

        // Update active corner flags (`vehicle.cpp:6794-6820`) or probe direction.
        if let Some(b) = fleet.get_mut(body_id) {
            if b.move_mode == 2 {
                if self.get(id).is_some_and(|v| v.i20324 != 0) {
                    out_flags |= 64;
                }
            } else {
                let vel = b.item.vel;
                let spin = b.item.local_spin;
                let m596 = &b.item.mat596.m;
                let e1 = f64::from(vel[1]) * f64::from(m596[3])
                    + f64::from(vel[0]) * f64::from(m596[0])
                    + f64::from(vel[2]) * f64::from(m596[6]);
                let e2 = (f64::from(vel[2]) * f64::from(m596[7])
                    + f64::from(vel[1]) * f64::from(m596[4])
                    + f64::from(vel[0]) * f64::from(m596[1])) as f32;
                for i in 0..b.active_pts.len().min(4) {
                    let n = b.active_pts[i];
                    let c1 =
                        f64::from(spin[1]) * f64::from(n[2]) - f64::from(n[1]) * f64::from(spin[2]);
                    let c2 = (f64::from(spin[2]) * f64::from(n[0])
                        - f64::from(spin[0]) * f64::from(n[2])) as f32;
                    let mut flag = 1;
                    let u = c1 + e1;
                    let w = (f64::from(c2) + f64::from(e2)) as f32;
                    if ge_or_unordered(u, 0.0) {
                        if ge_or_unordered(w, 0.0)
                            && le_or_unordered(n[0], 0.0)
                            && le_or_unordered(n[1], 0.0)
                        {
                            flag = 0;
                        }
                        if le_or_unordered(w, 0.0)
                            && le_or_unordered(n[0], 0.0)
                            && ge_or_unordered(n[1], 0.0)
                        {
                            flag = 0;
                        }
                    }
                    if le_or_unordered(u, 0.0) {
                        if ge_or_unordered(w, 0.0)
                            && ge_or_unordered(n[0], 0.0)
                            && le_or_unordered(n[1], 0.0)
                        {
                            flag = 0;
                        }
                        if le_or_unordered(w, 0.0)
                            && ge_or_unordered(n[0], 0.0)
                            && ge_or_unordered(n[1], 0.0)
                        {
                            flag = 0;
                        }
                    }
                    b.active_flags[i] = flag;
                }
            }
        }

        if cab_opt
            .and_then(|cid| cabs.get(cid))
            .is_some_and(|c| c.snap.tipped_13124 == 0)
        {
            out_flags |= 8;
        }

        // Direct `AiWorld` road query when `i20316 != 0 && player.is_some()`.
        if self.get(id).is_some_and(|v| v.i20316 != 0)
            && player_opt.is_some()
            && let Some(body) = fleet.get(body_id)
        {
            let pos = v3(body.pos536());
            let rpos = ai.get_position_id_v(pos.x, pos.y, pos.z, ai_host);
            if rpos.road < 0 {
                if let Some(v) = self.get_mut(id) {
                    v.i20316 = 0;
                }
            } else {
                let road_pt = v3(ai.road_coordinates_f32(rpos, ai_host));
                let tan = v3(ai.road_tangent_f32(rpos, ai_host)).normalized();
                let side = tan.cross(AXIS_Z);
                let rp = ai.road_get_parameters(rpos, ai_host);
                if let Some(v) = self.get_mut(id) {
                    v.f5160_road_half_w = (rp.width * 0.5) as f32;
                    v.v5168_road_pt = road_pt;
                    v.v5192_road_tan = tan;
                    v.v5180_road_side = side;
                    v.i5204_not_place = i32::from((rp.flags & 12) == 0);
                }
            }
        }

        if (self.globals.flags_6796b0 & 2) == 0 && self.get(id).is_some_and(|v| v.i20316 != 0) {
            out_flags |= 16;
        }
        if let Some(b) = fleet.get_mut(body_id) {
            b.item.flags_896 = b.item.flags_892 as i32;
            b.item.flags_892 &= 0xfa;
        }
        if copter_opt.is_some() {
            out_flags |= 256;
        }
        (true, out_flags)
    }

    /// Retail `Car_AfterPhysics` (`vehicle.cpp:13600`).
    #[allow(clippy::too_many_arguments)]
    pub fn car_after_physics<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        fleet: &mut MoverFleet,
        cabs: &CabFleet,
        copters: Option<&mut CopterManager>,
        weather: &WeatherRuntime,
        ai: &AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) {
        let Some((body_id, cab_opt, copter_opt, spark_flag, spark_pt, in_mode, driven_wheels)) =
            self.get(id).map(|v| {
                (
                    v.body,
                    v.cab,
                    v.copter,
                    v.spark_flag_10808,
                    v.spark_pt_10812,
                    v.in_mode_10924,
                    v.driven_wheels_10428.clamp(0, MAX_WHEELS as i32) as usize,
                )
            })
        else {
            return;
        };

        let mut collided = false;
        if let Some(b) = fleet.get_mut(body_id) {
            b.item.flags_896 = i32::from(b.item.flags_896 != 0 || b.item.flags_892 != 0);
            b.item.flags_900 = b.item.flags_892;
            collided = b.item.flags_892 != 0;
        }
        if collided
            && let Some(cid) = copter_opt
            && let Some(c) = copters.and_then(|cm| cm.get_mut(cid))
        {
            c.flag_3488 = 1;
        }

        self.car_update_cargo(id, fleet, cabs, host);

        // Scrape sparks (`i10808 && !suppress_sparks_6ef200`).
        let dt = host.frame_time();
        if let Some(b) = fleet.get(body_id) {
            if spark_flag != 0 && !self.globals.suppress_sparks_6ef200 {
                let local_p = transform_point_mat(&b.item.mat596, spark_pt);
                let u = v3(b.item.vel) + v3(b.item.local_spin).cross(local_p);
                let hn = b.item.q912.normal;
                if b.item.flags_892 != 0
                    && b.item.q912.hit_mover.is_none()
                    && hn.dot(u.normalized()).abs() < 0.6
                    && f64::from(hn.z).abs() < 0.5
                {
                    host.on_skid_fx(spark_pt, u);
                }
            }

            // Body rocking angles (`f20308`, `f20312`, `vehicle.cpp:13630-13662`) with spin-accel terms.
            if dt > 1e-6 {
                let dtf = dt as f32;
                let m = &b.item.mat596.m;
                let az = (f64::from(b.item.vel[2]) - f64::from(b.item.saved_vel_452[2]))
                    / f64::from(dtf);
                let ay = f64::from(
                    (f64::from(b.item.vel[1]) - f64::from(b.item.saved_vel_452[1])) as f32,
                ) / f64::from(dtf);
                let ax = f64::from(
                    (f64::from(b.item.vel[0]) - f64::from(b.item.saved_vel_452[0])) as f32,
                ) / f64::from(dtf);
                let l0 =
                    (ay * f64::from(m[3]) + az * f64::from(m[6]) + ax * f64::from(m[0])) as f32;
                let l1 =
                    (ax * f64::from(m[1]) + ay * f64::from(m[4]) + az * f64::from(m[7])) as f32;
                let gp = rotate_dir_mat(&b.item.mat596, v3(b.item.v464));
                let r_spin = gp.div_components(v3(b.item.inertia_v404));
                let w0 = (f64::from(b.item.local_spin[0]) - f64::from(r_spin.x)) as f32;
                let s28 = ((f64::from(b.item.local_spin[1]) - f64::from(r_spin.y)) / f64::from(dtf))
                    as f32;
                let s32 = (f64::from(w0) / f64::from(dtf)) as f32;
                const ROCK_GAIN_X_6796D8: f32 = f32::from_bits(0x3be5_6042); // 0.007
                const ROCK_GAIN_Y_6796DC: f32 = f32::from_bits(0x3ba3_d70a); // 0.005
                let p = f64::from(self.globals.rock_smooth_6796cc).powf(10.0 * f64::from(dtf));
                let lim_x = self.globals.rock_lim_x_6796d0;
                let lim_y = self.globals.rock_lim_y_6796d4;
                let _ = (s28, s32); // `g_6ef2a0`/`g_6ef2a4` are `.bss` zero in retail.
                let mut e1 = (f64::from(l1) * f64::from(ROCK_GAIN_X_6796D8)) as f32;
                let mut e2 = -(f64::from(l0) * f64::from(ROCK_GAIN_Y_6796DC));
                if gt_or_unordered(e1, lim_x) {
                    e1 = lim_x;
                }
                if e1 < -lim_x {
                    e1 = -lim_x;
                }
                if e2 > f64::from(lim_y) {
                    e2 = f64::from(lim_y);
                }
                if e2 < f64::from(-lim_y) {
                    e2 = f64::from(-lim_y);
                }
                let q = 1.0 - p;
                if let Some(v) = self.get_mut(id) {
                    v.rock_x_20308 = (q * f64::from(e1) + p * f64::from(v.rock_x_20308)) as f32;
                    v.rock_y_20312 = (q * e2 + p * f64::from(v.rock_y_20312)) as f32;
                }
            }
            // Unconditional post-physics net/spark state (`vehicle.cpp:13659-13681`).
            if let Some(v) = self.get_mut(id) {
                v.spark_flag_10808 = 0;
                v.spark_pt_10812 = Vec3::ZERO;
                v.net_mode_10168 = b.move_mode as u8;
                let mut nf = v.net_flags_10164;
                if v.sync.flags_20920 == 1 {
                    nf = (nf & !0x10) | 4;
                } else if v.sync.flags_20920 == 2 {
                    nf = (nf & !4) | 16;
                } else {
                    nf &= !0x14;
                }
                if v.sync_lights_night_20916 != 0 {
                    nf |= 8;
                } else {
                    nf &= !8;
                }
                if v.sync_light_20860 != 0 {
                    nf |= 64;
                } else {
                    nf &= !64;
                }
                if v.sync_light_20856 != 0 {
                    nf |= 32;
                } else {
                    nf &= !32;
                }
                if b.item.flag_1204 != 0 {
                    nf |= 1;
                } else {
                    nf &= !1;
                }
                if v.sync_wheel_flags_20864[8] != 0 {
                    nf |= 0x400;
                } else {
                    nf &= !0x400;
                }
                if v.sync_flag_20928 != 0 {
                    nf |= 0x40000;
                } else {
                    nf &= !0x40000;
                }
                v.net_flags_10164 = nf;
            }
            self.car_546ad0(id, host);
        }

        self.car_hit_events(id, fleet, cabs, host);

        let hour_i = weather.active_hour() as i32;
        if let Some(v) = self.get_mut(id) {
            v.sync_lights_night_20916 = i32::from(!(5..=22).contains(&hour_i));
            v.dust_rumble_10224 = [0.0; MAX_WHEELS];
        }
        fleet.item_rest(body_id, host);

        // Wheel rough-ground dust/rumble (`f10224[0..driven_wheels]`, `vehicle.cpp:13692-13716`).
        if in_mode == 1
            && let Some(cab) = cab_opt.and_then(|cid| cabs.get(cid))
            && cab.snap.tipped_13124 == 0
        {
            let sp = f64::from(cab.snap.saved_proj_speed_13100).abs();
            if sp > 1.0 {
                let rough = if sp < 15.0 {
                    ((sp - f64::from(cab.snap.saved_fwd_speed_13104).abs() * 0.7).abs()
                        * (1.0 / 15.0)) as f32
                } else {
                    1.0_f32
                };
                let mut k = safe_sqrt(f64::from(rough)) * 0.4;
                let mass = fleet.get(body_id).map_or(10_000.0, |b| b.item.mass);
                if mass < 10_000.0 {
                    k *= safe_sqrt(f64::from(mass) * 1e-4);
                }
                if k > 0.1
                    && let Some(v) = self.get_mut(id)
                {
                    for i in 0..driven_wheels {
                        let sw = &cab.wheels.saved_wheels[i];
                        if sw.touching == 0
                            || cab.snap.saved_airborne_13380[i] != 0
                            || sw.query.shape_handle.is_null()
                        {
                            continue;
                        }
                        if sw
                            .query
                            .material
                            .is_some_and(|m| matches!(m.kind1, 6 | 10 | 11))
                        {
                            v.dust_rumble_10224[i] = k as f32;
                        }
                    }
                }
            }
        }
        // Police roof beacon animation (`vehicle.cpp:14185-14199`).
        let has_siren_switch = self
            .get(id)
            .and_then(|v| self.car_models.get(usize::try_from(v.car_type).ok()?))
            .is_some_and(|m| !m.siren_switch_1064.is_null());
        let work_order = self.car_working_order(id, fleet);
        let gt = host.game_time();
        if let Some(v) = self.get_mut(id) {
            if v.sync_siren_20924 != 0 && has_siren_switch && work_order > 0.3 {
                v.siren_active_20520 = 1;
                let t = gt + f64::from(v.siren_offset_20508);
                let a = ((t - f64::from(t as i32)) * std::f64::consts::TAU) as f32;
                v.siren_phase_20512 = a;
                v.beacon_angle_20516 = if f64::from(a) > std::f64::consts::PI {
                    (f64::from(a) - std::f64::consts::TAU) as f32
                } else {
                    a
                };
            } else {
                v.siren_active_20520 = 0;
            }
        }
        self.record_pending_effect(id);

        let _ = self.car_give_way(id, fleet, ai, ai_host, host);

        let now = host.game_time() as f32;
        if let Some(v) = self.get_mut(id)
            && v.give_way.engine_alive_20608 == 0
            && v.give_way.engine_kill_time_20620 + v.give_way.engine_recover_dur_20624 < now
        {
            v.give_way.engine_alive_20608 = 1;
        }
        let _ = self.car_pack_state(id);
        if let Some(b) = fleet.get_mut(body_id) {
            b.item.frame_phase_3556 = 0;
        }
    }

    /// Retail `Vehicle_FrameStep` (`vehicle.cpp:7748`): executes one vehicle frame step
    /// across modes `0..=5`. For `mode == 5`, pass `copter_sync` from `CopterManager`.
    #[allow(clippy::too_many_arguments)]
    pub fn vehicle_frame_step<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        copter_sync: Option<CopterSyncFrame>,
        ignore_police: bool,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        weather: &WeatherRuntime,
        histories: &mut HistoryRegistry,
        startup: &StartupRuntime,
        ai: &mut AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) {
        self.vehicle_frame_step_inner(
            id,
            copter_sync,
            false,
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
    }

    /// Runs the pre-`Ai_DriverStep` upright setup (`vehicle.cpp:7896-7919`) for
    /// [`CabDispatchKind::AiDriver`] vehicles. Returns `true` if the caller should invoke
    /// `ai_driver::ai_driver_step` before calling [`Self::vehicle_frame_step_after_driver`].
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_ai_driver_frame_step<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        ai: &mut AiWorld,
        host: &mut H,
    ) -> bool {
        let Some((body_id, cab_id, mode, dispatch, not_towed, player_opt, i21452, abs_fitted)) =
            self.get(id).and_then(|v| {
                Some((
                    v.body,
                    v.cab?,
                    v.in_mode_10924,
                    v.cab_dispatch,
                    v.not_towed_20936,
                    v.player,
                    v.i21452,
                    v.ramps_21152[5].range != 0,
                ))
            })
        else {
            return false;
        };
        if dispatch != CabDispatchKind::AiDriver || !matches!(mode, 1 | 4) || not_towed == 0 {
            return false;
        }
        let tipped = cabs.get(cab_id).is_some_and(|c| c.snap.tipped_13124 != 0);
        if tipped && !cabs.check_upright(cab_id) {
            return false;
        }
        if let Some(v) = self.get_mut(id) {
            v.net_flags_10164 &= !2;
            v.lamp_flag_10274 = [0; 4];
            v.skid_21036 = 0.0;
            v.skid_21032 = 0.0;
        }
        if let Some(b) = fleet.get_mut(body_id) {
            b.item.flags_1196 &= !8;
        }
        let triggers_flag =
            player_opt.map_or(0, |pl| i32::from((ai.player_flags(pl) & 0x0200_0000) != 0));
        let dt = host.frame_time() as f32;
        let is_ai_cab = if let Some(cab) = cabs.get_mut(cab_id) {
            cab.engine.flag_10060 = i21452;
            cab.engine.i10064 = i21452;
            cab.engine.auto_throttle_cap_10068 = i21452;
            cab.engine.abs_fitted = abs_fitted;
            cab.engine.triggers_active_10116 = triggers_flag;
            cab.engine.is_player_10048 == 0
        } else {
            false
        };
        if is_ai_cab {
            Self::apply_ai_mine_contact(body_id, cab_id, dt, fleet, cabs);
            self.car_follow_leader(id, fleet, cabs, catalog, startup, host);
        }
        true
    }

    /// Completes `Vehicle_FrameStep` after `ai_driver::ai_driver_step` already ran the cab step.
    #[allow(clippy::too_many_arguments)]
    pub fn vehicle_frame_step_after_driver<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        copter_sync: Option<CopterSyncFrame>,
        ignore_police: bool,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        weather: &WeatherRuntime,
        histories: &mut HistoryRegistry,
        startup: &StartupRuntime,
        ai: &mut AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) {
        self.vehicle_frame_step_inner(
            id,
            copter_sync,
            true,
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
    }

    /// Retail `Vs_Integrate` (`vehicle.cpp:7729`): `(LookAt(0, spin, |spin|*dt) * mat548) * Translation(vel*dt)`.
    fn vs_integrate(b: &crate::fleet::MovingBodyState, dt: f32) -> Mat3x4 {
        let tr = Mat3x4::translation(Vec3::new(
            (f64::from(dt) * f64::from(b.item.vel[0])) as f32,
            (f64::from(dt) * f64::from(b.item.vel[1])) as f32,
            (f64::from(dt) * f64::from(b.item.vel[2])) as f32,
        ));
        let spin = v3(b.item.local_spin);
        let len = (spin.length() * f64::from(dt)) as f32;
        let rot = Mat3x4::look_at(Vec3::ZERO, spin, len);
        (rot * b.item.mat548) * tr
    }

    /// Retail `Vs_SpinToFrame` (`vehicle.cpp:7703`): `world_spin = rotate_dir(m, local_spin * inertia)`.
    fn vs_spin_to_frame(b: &mut crate::fleet::MovingBodyState, m: &Mat3x4) {
        let t = Vec3::new(
            b.item.local_spin[0] * b.item.inertia_v404[0],
            b.item.local_spin[1] * b.item.inertia_v404[1],
            b.item.local_spin[2] * b.item.inertia_v404[2],
        );
        b.item.world_spin = arr3(rotate_dir_mat(m, t));
    }

    /// Retail AI mine contact (`vehicle.cpp:7905-7917`): divides impulse by `dt` and transforms
    /// world hit point into body-local space through `body.item.mat596`.
    fn apply_ai_mine_contact(
        body_id: MoverId,
        cab_id: CabId,
        dt: f32,
        fleet: &MoverFleet,
        cabs: &mut CabFleet,
    ) {
        if let Some(cab) = cabs.get(cab_id)
            && cab.snap.gravel_hit_15448 != 0
            && cab.substep.mode_9784 == 1
            && dt.abs() > 1e-12
            && let Some(b) = fleet.get(body_id)
        {
            let imp_raw = cab.snap.gravel_impulse_15452;
            let p = Vec3::new(
                (f64::from(imp_raw.x) / f64::from(dt)) as f32,
                (f64::from(imp_raw.y) / f64::from(dt)) as f32,
                (f64::from(imp_raw.z) / f64::from(dt)) as f32,
            );
            let pt = transform_point_mat(&b.item.mat596, cab.snap.gravel_point_15464);
            let _ = cabs.engine_add_contact(cab_id, pt, p, Vec3::ZERO);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn vehicle_frame_step_inner<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        copter_sync: Option<CopterSyncFrame>,
        cab_already_stepped: bool,
        ignore_police: bool,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        weather: &WeatherRuntime,
        histories: &mut HistoryRegistry,
        startup: &StartupRuntime,
        ai: &mut AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) {
        let Some((
            body_id,
            cab_opt,
            mode,
            not_towed,
            anchor,
            rest_h,
            player_opt,
            i21452,
            abs_fitted,
            total_wheels,
            driven_wheels,
        )) = self.get(id).map(|v| {
            (
                v.body,
                v.cab,
                v.in_mode_10924,
                v.not_towed_20936,
                v.anchor_offset_21040,
                v.rest_height_21048,
                v.player,
                v.i21452,
                v.ramps_21152[5].range != 0,
                v.wheel_count_10424.clamp(0, MAX_WHEELS as i32) as usize,
                v.driven_wheels_10428.clamp(0, MAX_WHEELS as i32) as usize,
            )
        })
        else {
            return;
        };
        if !cab_already_stepped {
            if let Some(v) = self.get_mut(id) {
                v.net_flags_10164 &= !2;
                v.lamp_flag_10274 = [0; 4];
            }
            if let Some(b) = fleet.get_mut(body_id) {
                b.item.flags_1196 |= 8;
            }
        }

        let dt = host.frame_time() as f32;
        let mut mw = fleet
            .get(body_id)
            .map_or(Mat3x4::IDENTITY, |b| b.item.mat548);
        let mut step_contact = false;
        let mut ok_contact = 0;

        match mode {
            0 => {
                // Free-fly mode (`vehicle.cpp:7759-7767`).
                if let Some(b) = fleet.get_mut(body_id) {
                    b.item.vel[0] += (f64::from(dt) * f64::from(b.item.accel_v788[0])) as f32;
                    b.item.vel[1] += (f64::from(dt) * f64::from(b.item.accel_v788[1])) as f32;
                    b.item.vel[2] += (f64::from(dt) * f64::from(b.item.accel_v788[2])) as f32;
                }
                fleet.set_contact_mode(body_id, 0, host);
                self.sync_dirty_cab_poses(fleet, cabs, None, catalog, startup, host);
                let spd = if let Some(b) = fleet.get(body_id) {
                    mw = Self::vs_integrate(b, dt);
                    v3(b.item.vel).length() as f32
                } else {
                    0.0
                };
                if let Some(b) = fleet.get_mut(body_id) {
                    b.item.speed_888 = spd;
                }
                if let Some(v) = self.get_mut(id) {
                    v.sync_ground_plane_20812[10] = 0;
                    v.launch_speed_20964 = spd;
                }
            }
            5 => {
                // Helicopter sync mode (`vehicle.cpp:7768-7786`).
                if let Some(cs) = copter_sync {
                    mw = cs.mat;
                    if let Some(v) = self.get_mut(id) {
                        v.sync.mat_20640 = cs.mat;
                        v.sync_room = cs.room;
                        v.sync.rail_vel_20688 = cs.vel;
                        v.sync.cam_eye_20712 = cs.ang_vel;
                    }
                    if let Some(b) = fleet.get_mut(body_id) {
                        b.item.vel = arr3(cs.vel);
                        b.item.local_spin = arr3(cs.ang_vel);
                        b.item.speed_888 = cs.vel.length() as f32;
                        Self::vs_spin_to_frame(b, &mw);
                    }
                }
            }
            2 => {
                // AI / rail sync mode (`vehicle.cpp:7787-7809`).
                let (rv, av, mut m) = match self.get_mut(id) {
                    Some(v) => {
                        let mut sum = 0.0_f64;
                        for &s in v.susp_travel_10584.iter().take(total_wheels) {
                            sum += f64::from(s) * 0.5;
                        }
                        if total_wheels > 0 {
                            let mean = (sum / (total_wheels as f64)) as f32;
                            for slot in v.sync_wheel_comp_20740.iter_mut().take(total_wheels) {
                                *slot = mean;
                            }
                        }
                        v.sync_ground_plane_20812[10] = 0;
                        (
                            v.sync.rail_vel_20688,
                            v.sync.cam_eye_20712,
                            v.sync.mat_20640,
                        )
                    }
                    None => (Vec3::ZERO, Vec3::ZERO, Mat3x4::IDENTITY),
                };
                let off = rotate_dir_mat(&m, Vec3::new(-anchor.x, -anchor.y, -rest_h));
                m.m[9] += off.x;
                m.m[10] += off.y;
                m.m[11] += off.z;
                mw = m;
                let spd = rv.length() as f32;
                if let Some(b) = fleet.get_mut(body_id) {
                    b.item.vel = arr3(rv);
                    b.item.local_spin = arr3(av);
                    b.item.speed_888 = spd;
                    Self::vs_spin_to_frame(b, &mw);
                }
                fleet.set_contact_mode(body_id, 1, host);
                if let Some(v) = self.get_mut(id) {
                    v.launch_speed_20964 = spd;
                }
            }
            3 => {
                // Fixed sync mode (`vehicle.cpp:7810-7817`).
                if let Some(v) = self.get_mut(id) {
                    mw = v.sync.mat_20640;
                    v.sync_ground_plane_20812[10] = 0;
                }
                fleet.set_contact_mode(body_id, 1, host);
                let spd = fleet
                    .get(body_id)
                    .map_or(0.0, |b| v3(b.item.vel).length() as f32);
                if let Some(b) = fleet.get_mut(body_id) {
                    b.item.speed_888 = spd;
                }
                if let Some(v) = self.get_mut(id) {
                    v.launch_speed_20964 = spd;
                }
            }
            1 | 4 => {
                let Some(cab_id) = cab_opt else {
                    fleet.moving_item_fly(body_id, host);
                    fleet.set_contact_mode(body_id, 1, host);
                    return;
                };
                step_contact = true;
                if !cab_already_stepped && let Some(v) = self.get_mut(id) {
                    v.skid_21036 = 0.0;
                    v.skid_21032 = 0.0;
                }
                let tipped = cabs.get(cab_id).is_some_and(|c| c.snap.tipped_13124 != 0);
                let upright = if tipped {
                    cabs.check_upright(cab_id)
                } else {
                    true
                };
                if tipped && !upright {
                    if mode == 1 {
                        fleet.ground_step(body_id, 0.0, host);
                        if let Some(b) = fleet.get_mut(body_id) {
                            if b.item.flags_896 != 0 {
                                // Retail (`vehicle.cpp:7839-7869`): `fwd = mat500 * AXIS_Y`,
                                // `d = |fwd.z| - cos30`, negated when `fwd.z > 0`, after `world_spin -> local_spin`.
                                let a = f64::from(b.item.mat500.m[3]);
                                let bb = f64::from(b.item.mat500.m[4]);
                                let c = b.item.mat500.m[5];
                                let hn = b.item.q912.normal;
                                let dot = f64::from(hn.x) * a
                                    + (f64::from(hn.z) * f64::from(c) + f64::from(hn.y) * bb);
                                if dot.abs() > COS_30_DEG {
                                    let d = f64::from(c).abs() - COS_30_DEG;
                                    let mut off_x = (d as f32) + (d as f32);
                                    if c > 0.0 {
                                        off_x = -off_x;
                                    }
                                    let r_spin =
                                        rotate_dir_mat(&b.item.mat596, v3(b.item.world_spin))
                                            .div_components(v3(b.item.inertia_v404));
                                    b.item.local_spin = [r_spin.x + off_x, r_spin.y, r_spin.z];
                                    let m500 = b.item.mat500;
                                    Self::vs_spin_to_frame(b, &m500);
                                }
                            }
                            mw = Self::vs_integrate(b, dt);
                            let spd = v3(b.item.vel).length() as f32;
                            b.item.speed_888 = spd;
                            let bv = v3(b.item.vel);
                            let bw = v3(b.item.world_spin);
                            cabs.set_position(cab_id, bv, host);
                            cabs.set_velocity(cab_id, bw);
                            if let Some(v) = self.get_mut(id) {
                                v.sync_ground_plane_20812[10] = 0;
                                v.launch_speed_20964 = spd;
                            }
                        }
                    } else if let Some(v) = self.get_mut(id) {
                        mw = v.sync.mat_20640;
                        let spd = cabs.get_vel_9012(cab_id).length() as f32;
                        v.launch_speed_20964 = spd;
                    }
                    if let Some(cab) = cabs.get(cab_id)
                        && let Some(v) = self.get_mut(id)
                    {
                        v.rpm_20968 = cab.snap.saved_rpm_15420;
                        v.rpm2_20972 = cab.snap.saved_rpm_clamped_15424;
                        v.flag_21000 = 0;
                    }
                    ok_contact = 0;
                } else {
                    if !cab_already_stepped {
                        if let Some(b) = fleet.get_mut(body_id) {
                            b.item.flags_1196 &= !8;
                        }
                        let triggers_flag = player_opt
                            .map_or(0, |pl| i32::from((ai.player_flags(pl) & 0x0200_0000) != 0));
                        let is_ai_cab = if let Some(cab) = cabs.get_mut(cab_id) {
                            cab.engine.flag_10060 = i21452;
                            cab.engine.i10064 = i21452;
                            cab.engine.auto_throttle_cap_10068 = i21452;
                            cab.engine.abs_fitted = abs_fitted;
                            cab.engine.triggers_active_10116 = triggers_flag;
                            cab.engine.is_player_10048 == 0
                        } else {
                            false
                        };
                        if not_towed != 0 {
                            if is_ai_cab {
                                Self::apply_ai_mine_contact(body_id, cab_id, dt, fleet, cabs);
                                self.car_follow_leader(id, fleet, cabs, catalog, startup, host);
                            }
                            cabs.take_mode(cab_id, catalog, histories, startup, host);
                        }
                    }
                    self.car_take_contacts(
                        id,
                        ignore_police,
                        fleet,
                        cabs,
                        catalog,
                        ai,
                        ai_host,
                        host,
                    );

                    if let Some(v) = self.get(id) {
                        mw = v.sync.mat_20640;
                        if let Some(b) = fleet.get_mut(body_id) {
                            b.item.vel = arr3(v.sync.rail_vel_20688);
                            b.item.local_spin = arr3(v.sync.cam_eye_20712);
                            b.item.accel_v788 = arr3(v.sync_gravity_20724);
                            b.item.speed_888 = v.sync.rail_vel_20688.length() as f32;
                            Self::vs_spin_to_frame(b, &mw);
                            // Retail (`vehicle.cpp:7939-7946`): copy last touching wheel ground contact.
                            if let Some(cab) = cabs.get(cab_id) {
                                for wc in cab.wheels.saved_wheels.iter().take(driven_wheels) {
                                    if wc.touching != 0 {
                                        b.item.v1176 = arr3(wc.normal);
                                        b.item.v1164 = arr3(wc.point);
                                    }
                                }
                            }
                        }
                    }

                    // Telemetry copy (`vehicle.cpp:7966-8046`). Retail calls non-virtual `::Car_555500`.
                    let wear = self.car_health_single(id, fleet, cabs) as f32;
                    if let Some(cab) = cabs.get(cab_id)
                        && let Some(v) = self.get_mut(id)
                    {
                        v.launch_speed_20964 = cab.snap.saved_fwd_speed_13104;
                        v.rpm_20968 = cab.snap.saved_rpm_15420;
                        v.rpm2_20972 = cab.snap.saved_rpm_clamped_15424;
                        v.torque_rpm_20976 = cab.snap.saved_torque_rpm_15428;
                        v.odo_20980 = cab.snap.saved_odo_13112 as f32;
                        v.throttle_20984 = cab.snap.saved_throttle_15416;
                        v.gear_20996 = cab.snap.saved_gear_15320;
                        v.fuel_20988 = cab.wear.ramps[1].position();
                        v.wear_20992 = wear;
                        v.random_step_21004 = cab.snap.random_step_flag_15496;
                        v.puncture_21008 = cab.snap.puncture_flag_15492;
                        v.engine_state_21012 = cab.snap.saved_clutch_15488;
                        v.gearbox_wear_21016 = cab.snap.saved_gearbox_wear_15504;
                        v.auto_21024 = cab.drivetrain.auto_gearbox_7188;
                        v.flag_21020 = cab.snap.brake_active_15440;
                        v.flag_21000 = cab.snap.shift_out_15412;
                        if v.flag_21000 != 0 {
                            v.net_flags_10164 |= 2;
                        }

                        // Slippery-ground wheel skid gauges (`vehicle.cpp:7989-8046`).
                        let cnt = car_type_record(catalog, cab.pose.car_type_2252)
                            .map_or(driven_wheels, |r| {
                                r.wheel_count_2144.clamp(0, MAX_WHEELS as i32) as usize
                            });
                        if cnt > 0 {
                            let mut ak = [0_i32; MAX_WHEELS];
                            let mut bk = [0_i32; MAX_WHEELS];
                            let mut any_l = false;
                            let mut any_r = false;
                            for k in 0..cnt {
                                let wc = &cab.wheels.saved_wheels[k];
                                let base = cab.snap.saved_airborne_13380[k] == 0
                                    && wc.touching != 0
                                    && wc.query.material.is_some_and(|m| m.kind0 == 1);
                                let a = i32::from(base && cab.snap.saved_wheel_slip_13420[k] != 0);
                                let b = i32::from(base && cab.snap.saved_locked_13452[k] != 0);
                                ak[k] = a;
                                bk[k] = b;
                                any_l |= a != 0;
                                any_r |= b != 0;
                            }
                            if (any_l && cab.snap.saved_proj_speed_13100 > 0.5) || any_r {
                                let mut sum = 0.0_f64;
                                for c in 0..cnt {
                                    let sv = f64::from(cab.snap.saved_slip_angle_13196[c]).abs();
                                    let cf = if sv > 2.5 { 1.0_f32 } else { (sv * 0.4) as f32 };
                                    sum += f64::from(ak[c]) * f64::from(cf) * 0.3;
                                }
                                let fs = sum as f32;
                                let p = f64::from(ak[1]) * f64::from(ak[0]) * 0.06
                                    + f64::from(ak[3]) * 0.2
                                    + f64::from(ak[2]) * 0.3;
                                let total =
                                    (ramp_54a330(cab.snap.saved_fwd_speed_13104) * f64::from(fs)
                                        + p * 3.0
                                        + f64::from(bk[3] + bk[2] + bk[1] + bk[0]) * 0.5
                                        + f64::from(fs)) as f32;
                                let mut sl = 0_i32;
                                let mut sr = 0_i32;
                                for c in 0..cnt {
                                    if ak[c] != 0 {
                                        let kind = cab.wheels.saved_wheels[c]
                                            .query
                                            .material
                                            .map_or(0, |m| m.kind1);
                                        ak[c] = if kind == 1 || kind == 5 {
                                            1
                                        } else if kind == 2 || kind == 6 {
                                            -1
                                        } else {
                                            0
                                        };
                                    }
                                    sr += bk[c];
                                    sl += ak[c];
                                }
                                if sl != 0 || sr != 0 {
                                    let val = if sl < 0 { 2.0_f32 } else { 1.0_f32 };
                                    let xv = (f64::from(total) * 0.3).min(1.0) as f32;
                                    v.skid_21036 = xv;
                                    v.skid_21032 = val;
                                }
                            }
                        }
                    }

                    let now = host.game_time() as f32;
                    ok_contact = match fleet.get(body_id) {
                        Some(b)
                            if b.item.flags_896 != 0
                                || now - b.item.last_contact_904 < 1.0
                                || mw.m[8] < 0.6 =>
                        {
                            0
                        }
                        Some(b) => {
                            // Retail (`vehicle.cpp:7951-7965`): disable contacts if approaching
                            // nearest neighbour (`slots[0]`) within `1.5 * r^2`.
                            let mut ok = 1;
                            if let Some(other_id) = b.item.contact_slots[0]
                                && let Some(mo) = fleet.get(other_id)
                            {
                                let dpx = (f64::from(b.item.vel[0])
                                    - f64::from(mo.item.saved_vel_3300[0]))
                                    as f32;
                                let dpy = (f64::from(b.item.vel[1])
                                    - f64::from(mo.item.saved_vel_3300[1]))
                                    as f32;
                                let dpz = (f64::from(b.item.vel[2])
                                    - f64::from(mo.item.saved_vel_3300[2]))
                                    as f32;
                                let dvx = (f64::from(b.item.mat500.m[9])
                                    - f64::from(mo.item.saved_mat_3336.m[9]))
                                    as f32;
                                let dvy = (f64::from(b.item.mat500.m[10])
                                    - f64::from(mo.item.saved_mat_3336.m[10]))
                                    as f32;
                                let dvz = (f64::from(b.item.mat500.m[11])
                                    - f64::from(mo.item.saved_mat_3336.m[11]))
                                    as f32;
                                let mut r =
                                    f64::from(mo.item.radius_3272) + f64::from(b.item.scale_f400);
                                if f64::from(dpz) * f64::from(dvz)
                                    + f64::from(dpy) * f64::from(dvy)
                                    + f64::from(dvx) * f64::from(dpx)
                                    < 0.0
                                {
                                    r += safe_sqrt(
                                        f64::from(dpx) * f64::from(dpx)
                                            + f64::from(dpy) * f64::from(dpy)
                                            + f64::from(dpz) * f64::from(dpz),
                                    ) * f64::from(dt);
                                }
                                if r * r * 1.5 > f64::from(b.item.slot_dist_sq[0]) {
                                    ok = 0;
                                }
                            }
                            ok
                        }
                        None => 1,
                    };
                }
            }
            _ => {}
        }

        if step_contact {
            fleet.set_contact_mode(body_id, ok_contact, host);
            self.sync_dirty_cab_poses(fleet, cabs, None, catalog, startup, host);
        }

        // Post-mode frame records (`vehicle.cpp:8055-8118`):
        // Branch 1: `i20852 != 0 && cab != null` syncs `saved_room`/`mat548`/`mat644` from `cab`,
        // sets `vel`/`frame_move_3148`, and dispatches wheel hit impulses (`dw15336[k]`) to `car_hit`.
        let mut wheel_hits: Vec<(Vec3, Vec3)> = Vec::new();
        let sync_20852 = self
            .get(id)
            .is_some_and(|v| v.sync_ground_plane_20812[10] != 0);
        let sync_rail_vel = self.get(id).map_or(Vec3::ZERO, |v| v.sync.rail_vel_20688);
        let sync_mat = self.get(id).map_or(Mat3x4::IDENTITY, |v| v.sync.mat_20640);
        if sync_20852
            && let Some(cab_id) = cab_opt
            && let Some(cab) = cabs.get(cab_id)
        {
            if let Some(b) = fleet.get_mut(body_id) {
                b.item.saved_room = cab.pose.room6672;
                b.item.mat548 = cab.pose.mat2256;
                b.item.mat644 = cab.pose.mat2352;
                b.item.vel = arr3(sync_rail_vel);
                b.item.frame_move_3148 = [
                    (f64::from(dt) * f64::from(b.item.vel[0])) as f32,
                    (f64::from(dt) * f64::from(b.item.vel[1])) as f32,
                    (f64::from(dt) * f64::from(b.item.vel[2])) as f32,
                ];
            }
            let a = &sync_mat.m;
            for k in 0..driven_wheels {
                let imp_i = cab.snap.hit_impulse_15336[k];
                if imp_i == 0 {
                    continue;
                }
                let c = cab.snap.saved_mass_hubs_13252[k];
                let pt = Vec3::new(
                    (f64::from(a[6]) * f64::from(c.z)
                        + f64::from(a[3]) * f64::from(c.y)
                        + f64::from(a[0]) * f64::from(c.x)
                        + f64::from(a[9])) as f32,
                    (f64::from(a[1]) * f64::from(c.x)
                        + f64::from(a[7]) * f64::from(c.z)
                        + f64::from(a[4]) * f64::from(c.y)
                        + f64::from(a[10])) as f32,
                    (f64::from(a[2]) * f64::from(c.x)
                        + f64::from(a[8]) * f64::from(c.z)
                        + f64::from(a[5]) * f64::from(c.y)
                        + f64::from(a[11])) as f32,
                );
                let f = imp_i as f32;
                let imp = Vec3::new(
                    (f64::from(a[6]) * f64::from(f)) as f32,
                    (f64::from(f) * f64::from(a[7])) as f32,
                    (f64::from(f) * f64::from(a[8])) as f32,
                );
                wheel_hits.push((pt, imp));
            }
        } else if let Some(b) = fleet.get_mut(body_id) {
            if b.item.flags_896 != 0 {
                if mode != 5 && mode != 1 {
                    b.item.vel = arr3(sync_rail_vel);
                }
                b.item.frame_move_3148 = [
                    (f64::from(dt) * f64::from(b.item.vel[0])) as f32,
                    (f64::from(dt) * f64::from(b.item.vel[1])) as f32,
                    (f64::from(dt) * f64::from(b.item.vel[2])) as f32,
                ];
            } else {
                b.item.frame_move_3148 = [
                    (f64::from(mw.m[9]) - f64::from(b.item.mat548.m[9])) as f32,
                    (f64::from(mw.m[10]) - f64::from(b.item.mat548.m[10])) as f32,
                    (f64::from(mw.m[11]) - f64::from(b.item.mat548.m[11])) as f32,
                ];
            }
        }
        for (pt, imp) in wheel_hits {
            self.car_hit(id, pt, imp, fleet, cabs, catalog, ai, ai_host, host);
        }

        if let Some(b) = fleet.get_mut(body_id) {
            const VS_PITCH_EPS: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b); // 0.01
            const VS_PITCH_ADD: f64 = f64::from_bits(0x3f50_624d_d2f1_a9fc); // 0.001
            const VS_PITCH_SCALE: f64 = f64::from_bits(0x4059_0000_0000_0000); // 100.0
            let mut mi = mw * b.item.mat644;
            mi.m[9] = 0.0;
            mi.m[10] = 0.0;
            mi.m[11] = 0.0;
            let dec = matrix_to_angles(&mi);
            let a0 = -(dec[4] as f32);
            let mut a1 = dec[5] as f32;
            let a2 = dec[3] as f32;
            let ap = f64::from(a1).abs();
            if ap < VS_PITCH_EPS {
                a1 = ((ap + VS_PITCH_ADD) * f64::from(a1) * VS_PITCH_SCALE) as f32;
            }
            b.item.frame_spin_3160 = [a0, a1, a2];
            b.item.saved_vel_3300 = b.item.vel;
            b.item.saved_spin_3312 = b.item.local_spin;
            b.item.saved_world_spin_3324 = b.item.world_spin;
        }

        // Per-wheel ice/sand spray fountains (`Gauge_Create`, `vehicle.cpp:8126-8181`).
        let spray_ready = self.get(id).is_some_and(|v| {
            v.in_mode_10924 == 1
                && (v.sync_flags_20900 & 4) != 0
                && cab_opt
                    .and_then(|cid| cabs.get(cid))
                    .is_some_and(|c| c.snap.tipped_13124 == 0)
        });
        if spray_ready
            && host.wheel_spray_enabled()
            && let Some(cab_id) = cab_opt
        {
            const VS_SPRAY_CAP: f32 = f32::from_bits(0x3f4c_cccd); // 0.8f
            const VS_SPRAY_RATE: f32 = f32::from_bits(0x3fa0_0000); // 1.25f
            const VS_SPRAY_LIFT: f32 = f32::from_bits(0x3e99_999a); // 0.3f
            const VS_SPRAY_BASE: f64 = f64::from_bits(0x3fc9_9999_9999_999a); // 0.2
            const VS_SPRAY_PI: f32 = core::f32::consts::PI;
            let body_mat500 = fleet
                .get(body_id)
                .map_or(Mat3x4::IDENTITY, |b| b.item.mat500);
            for k in 0..driven_wheels {
                let (in_mode_now, g_flag, mut g_state, mut g_time) = match self.get(id) {
                    Some(v) => (
                        v.in_mode_10924,
                        v.sync_wheel_flags_20864[k],
                        v.spray_state_10856[k],
                        v.spray_time_10824[k],
                    ),
                    None => break,
                };
                let wheel_info = cabs.get(cab_id).map(|c| {
                    let wc = &c.wheels.saved_wheels[k];
                    (
                        wc.point,
                        wc.query.material,
                        c.snap.saved_steer_13160,
                        c.wheels.steered_7124[k] != 0,
                    )
                });
                let Some((pos, mat_opt, steer, is_steered)) = wheel_info else {
                    break;
                };
                let Some(mat) = mat_opt.filter(|m| m.kind0 == 1 && (m.kind1 == 2 || m.kind1 == 6))
                else {
                    if let Some(v) = self.get_mut(id) {
                        v.spray_state_10856[k] = -1;
                    }
                    continue;
                };
                if g_flag == 0 || in_mode_now != 1 {
                    if let Some(v) = self.get_mut(id) {
                        v.spray_state_10856[k] = -1;
                    }
                    continue;
                }
                let mut m = body_mat500;
                // Deviation DEV-018: rotate spray direction by per-wheel steering flags from
                // tech data (`steered_7124[k]`) instead of hardcoding wheels `0` and `1`.
                if is_steered {
                    m = Mat3x4::rotation_z(steer) * m;
                }
                if mat.kind1 != g_state && g_state != -1 {
                    g_state = -1;
                }
                let now64 = host.game_time();
                if g_state == -1 {
                    g_time = now64 as f32;
                    g_state = mat.kind1;
                }
                if let Some(v) = self.get_mut(id) {
                    v.spray_state_10856[k] = g_state;
                    v.spray_time_10824[k] = g_time;
                }
                let dt_spray = now64 - f64::from(g_time);
                let t = if dt_spray > f64::from(VS_SPRAY_CAP) {
                    1.0_f64
                } else {
                    safe_sqrt(dt_spray * f64::from(VS_SPRAY_RATE))
                };
                let span = (t + t + VS_SPRAY_BASE) as f32;
                if g_flag != -1 {
                    m = Mat3x4::rotation_z(VS_SPRAY_PI) * m;
                }
                let dir = Vec3::new(
                    m.m[3],
                    m.m[4],
                    (f64::from(m.m[5]) + f64::from(VS_SPRAY_LIFT)) as f32,
                );
                host.on_wheel_spray(pos, dir, span, g_state != 2);
            }
        }

        // Per-wheel scrape (`vehicle.cpp:8178-8228`): `s_touching != 0 && saved_airborne[k] == 0`.
        if let Some(cab_id) = cab_opt
            && let Some(cab) = cabs.get(cab_id)
            && cab.substep.mode_9784 == 3
            && cab.snap.tipped_13124 == 0
        {
            let m = &cab.snap.mat10736;
            let vx = rotate_dir_mat(m, AXIS_X);
            let (body_flag_1204, body_vel) = fleet
                .get(body_id)
                .map_or((0, Vec3::ZERO), |b| (b.item.flag_1204, v3(b.item.vel)));
            let crash_stillness_ok = weather.world_stillness() > 0.2_f32;
            for k in 0..driven_wheels {
                let sw = &cab.wheels.saved_wheels[k];
                if sw.touching == 0 || cab.snap.saved_airborne_13380[k] != 0 {
                    continue;
                }
                let u = cab.snap.saved_body_spin_10868;
                let r = cab.snap.saved_local_hubs_10976[k];
                let c = u.cross(r);
                let p = rotate_dir_mat(m, c) + cab.snap.saved_vel_10832;
                let mut dir = AXIS_Z;
                if r.x < 0.0_f32 {
                    dir -= vx;
                } else {
                    dir += vx;
                }
                dir = dir.normalized();
                let mut fl = if body_flag_1204 != 0 { 2 } else { 0 };
                if let Some(mat) = cab.wheels.wheel_queries[k].material
                    && mat.kind0 == 1
                    && matches!(mat.kind1, 4 | 7 | 9)
                {
                    fl |= 1;
                }
                host.on_sound_event(VehicleSoundEvent::WheelScrape {
                    speed: p.length() as f32,
                    flags: fl,
                });
                if crash_stillness_ok {
                    host.on_crash_burst(
                        sw.point,
                        body_vel,
                        dir,
                        fl,
                        cab.snap.water_drag_coeff_13492,
                    );
                }
            }
        }

        // Gauge needles & wheel transform matrices (`vehicle.cpp:8230-8273`).
        let mut wheel_ang_10192 = [0.0_f32; MAX_WHEELS];
        let mut wheel_comp_byte = [0_u8; MAX_WHEELS];
        let mut steer_byte = 0_i8;
        if let Some(v) = self.get_mut(id) {
            let steer_ratio = f64::from(v.sync_steer_20736) / f64::from(QUARTER_PI_F32);
            // Deviation DEV-014: clamp steer & suspension travel bytes instead of wrapping on overshoot.
            v.net_steer_10180 = (steer_ratio * 127.0).clamp(-127.0, 127.0) as i8;
            steer_byte = v.net_steer_10180;
            v.speed_20960 = steer_ratio as f32;
            for j in 0..total_wheels {
                let travel = v.susp_travel_10584[j];
                wheel_comp_byte[j] = if travel.abs() > 1e-12 {
                    (f64::from(v.sync_wheel_comp_20740[j]) / f64::from(travel) * 255.0)
                        .clamp(0.0, 255.0) as u8
                } else {
                    0
                };
                wheel_ang_10192[j] = if j < driven_wheels {
                    v.sync_wheel_ang_20772[j]
                } else if j >= 2 && j - 2 < driven_wheels {
                    (f64::from(v.sync_wheel_ang_20772[j - 2]) + 0.942_477_8) as f32
                } else if j >= 4 && j - 4 < driven_wheels {
                    (f64::from(v.sync_wheel_ang_20772[j - 4]) - 0.942_477_8) as f32
                } else {
                    0.0
                };
            }
        }
        self.rebuild_wheel_mats(id, steer_byte, &wheel_ang_10192, &wheel_comp_byte, catalog);
    }

    /// Recomputes body-local `wheel_mats_9652` from steering byte, per-wheel spin angles,
    /// and suspension compression bytes (`Car_StepPost` and MP guest `NetVehIn`).
    pub fn rebuild_wheel_mats(
        &mut self,
        id: TruckCarId,
        steer_byte: i8,
        wheel_angles: &[f32; MAX_WHEELS],
        comp_bytes: &[u8; MAX_WHEELS],
        catalog: &CarCatalog,
    ) {
        let Some((car_type, total_wheels)) = self.get(id).map(|v| {
            (
                v.car_type,
                v.wheel_count_10424.clamp(0, MAX_WHEELS as i32) as usize,
            )
        }) else {
            return;
        };
        let cm = self.car_model(car_type).cloned().unwrap_or_default();
        let steer_flags =
            car_type_record(catalog, car_type).map_or([0_i32; MAX_WHEELS], |r| r.wheel_steer_flags);
        let steer_ang = (f64::from(steer_byte) * f64::from(QUARTER_PI_F32) * INV_127_F64) as f32;
        if let Some(v) = self.get_mut(id) {
            for i in 0..total_wheels {
                let mut m = Mat3x4::rotation_x(wheel_angles[i]);
                if steer_flags[i] != 0 {
                    m = m * Mat3x4::rotation_z(steer_ang);
                }
                let wf = &cm.wheel_frames_272[i].m;
                m.m[9] = wf[9];
                m.m[10] = wf[10];
                m.m[11] = (f64::from(wf[11])
                    - f64::from(comp_bytes[i]) * f64::from(v.susp_travel_10584[i]) * (1.0 / 255.0))
                    as f32;
                v.wheel_mats_9652[i] = m;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Ground Drop & Road Placement (Task 3.3)
    // -----------------------------------------------------------------------

    /// Retail `Car_DropToGround` (`vehicle.cpp:14540`): probes `±(10^i + 1)` along `+Z` for `i=0..4`.
    pub fn car_drop_to_ground<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) -> bool {
        let Some(body_id) = self.get(id).map(|v| v.body) else {
            return false;
        };
        let Some((room, mat)) = fleet.get(body_id).map(|b| (b.item.room, b.active_matrix())) else {
            return false;
        };
        let angles = matrix_to_angles(&mat);
        let pos = Vec3::new(mat.m[9], mat.m[10], mat.m[11]);
        let mut t = 1.0_f64;
        for _ in 0..4 {
            let d = (t + 1.0) as f32;
            let start = Vec3::new(pos.x, pos.y, pos.z + d);
            let end = Vec3::new(pos.x, pos.y, pos.z - d);
            if let Some(hit) = host.query_scene(
                SceneQueryKind::GroundRay,
                Some(body_id),
                room,
                start,
                end,
                0.0,
            ) {
                let lifted = Vec3::new(hit.point.x, hit.point.y, hit.point.z + 1.5);
                let pose = matrix_from_pose(
                    f64::from(lifted.x),
                    f64::from(lifted.y),
                    f64::from(lifted.z),
                    angles[3],
                    0.0,
                    0.0,
                );
                let next_room = host
                    .query_room_transition(room, pos, lifted)
                    .unwrap_or(room);
                self.truck_place_with_trailer(
                    id, next_room, &pose, 1, fleet, cabs, catalog, startup, host,
                );
                host.on_view_set_camera(next_room, &pose);
                return true;
            }
            t *= 10.0;
        }
        false
    }

    /// Retail `Car_PlaceOnRoad` (`vehicle.cpp:13985`): places `id` on a clear road lane,
    /// falling back to `car_drop_to_ground` after up to 15 tries.
    #[allow(clippy::too_many_arguments)]
    pub fn car_place_on_road<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        special: bool,
        fallback_pos: Vec3,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        ai: &AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) -> i32 {
        let Some((body_id, cab_opt, reset_mat, has_player)) = self
            .get(id)
            .map(|v| (v.body, v.cab, v.reset_mat_20212, v.player.is_some()))
        else {
            return 0;
        };
        let place_now = host.game_time() as f32;
        if self
            .get(id)
            .is_some_and(|v| matches!(v.effect_21568.state_10176, 1 | 2))
        {
            let _ = self.car_effect_end_at(id, 1, place_now);
        }
        if let Some(cab) = cab_opt.and_then(|cid| cabs.get_mut(cid)) {
            cab.engine.upright_reset_10056 = 1;
        }
        fleet.set_velocity(body_id, [0.0; 3], "Car_PlaceOnRoad", host);
        fleet.set_spin(body_id, [0.0; 3], "Car_PlaceOnRoad", host);
        self.sync_dirty_cab_kinematics(fleet, cabs, None, host);

        let (cur_room, cur_mat) = match fleet.get(body_id) {
            Some(b) => (b.item.room, b.active_matrix()),
            None => return 0,
        };
        let seed_pos = if special {
            Vec3::new(cur_mat.m[9], cur_mat.m[10], cur_mat.m[11])
        } else {
            fallback_pos
        };
        let cur_fwd = Vec3::new(cur_mat.m[3], cur_mat.m[4], 0.0).normalized();

        for try_idx in 0..15 {
            // Retail (`vehicle.cpp:14046-14068`): alternates forward/back when unattached to a
            // player (`try_idx & 2 => try_idx*5/2`, else `(-1 - try_idx)*5/2`); otherwise `-5m`.
            let step_dist = if try_idx == 0 {
                0.0_f32
            } else if !has_player {
                let k = if (try_idx & 2) != 0 {
                    try_idx * 5 / 2
                } else {
                    (-1 - try_idx) * 5 / 2
                };
                k as f32
            } else {
                -((try_idx as f32) * 5.0)
            };
            let probe = Vec3::new(
                seed_pos.x + cur_fwd.x * step_dist,
                seed_pos.y + cur_fwd.y * step_dist,
                seed_pos.z,
            );
            let rpos = ai.get_position_id_v(probe.x, probe.y, probe.z, ai_host);
            let (base_pt, mut tan, width) = if rpos.road >= 0 {
                let rp = ai.road_get_parameters(rpos, ai_host);
                (
                    v3(ai.road_coordinates_f32(rpos, ai_host)),
                    v3(ai.road_tangent_f32(rpos, ai_host)).normalized(),
                    rp.width as f32,
                )
            } else {
                (
                    Vec3::new(reset_mat.m[9], reset_mat.m[10], reset_mat.m[11]),
                    Vec3::new(reset_mat.m[3], reset_mat.m[4], 0.0).normalized(),
                    8.0,
                )
            };
            if tan.dot(cur_fwd) < 0.0 {
                tan = Vec3::new(-tan.x, -tan.y, -tan.z);
            }
            let yaw = f64::from(-tan.x).atan2(f64::from(tan.y));
            let side = tan.cross(AXIS_Z).normalized();
            let lat_base = (width * 0.5 - 1.5).max(0.0);

            // Vertical ground search `±2^j` (`j = 1..=15`).
            let mut ground_pt = None;
            for j in 1..=15u32 {
                let h = (1u32 << j) as f32;
                let s = Vec3::new(
                    base_pt.x + side.x * lat_base,
                    base_pt.y + side.y * lat_base,
                    base_pt.z + h,
                );
                let e = Vec3::new(s.x, s.y, base_pt.z - h);
                if let Some(hit) = host.query_scene(
                    SceneQueryKind::GroundRay,
                    Some(body_id),
                    cur_room,
                    s,
                    e,
                    0.0,
                ) {
                    ground_pt = Some(hit.point + hit.normal.scale(1.5));
                    break;
                }
            }
            let Some(gp) = ground_pt else {
                let _ = self.car_drop_to_ground(id, fleet, cabs, catalog, startup, host);
                return if special { try_idx + 10 } else { try_idx + 20 };
            };

            // Lateral slide loop searching for a non-overlapping lane slot.
            let trailer_body = self
                .get(id)
                .and_then(|v| v.hitch_partner)
                .and_then(|tid| self.get(tid))
                .map(|t| t.body);
            let cnt = (((width - 1.5) * 0.5 + 1.0) as i32).max(1);
            for slot in 0..cnt {
                let p = gp - side.scale((slot as f32) * 2.0);
                let cand_mat = matrix_from_pose(
                    f64::from(p.x),
                    f64::from(p.y),
                    f64::from(p.z),
                    yaw,
                    0.0,
                    0.0,
                );
                let cand_inv = cand_mat.inverse();
                let overlaps_mover = fleet.active_ids_rev().any(|other_id| {
                    if other_id == body_id || Some(other_id) == trailer_body {
                        return false;
                    }
                    fleet.get(other_id).is_some_and(|ob| {
                        let (om, oi) = (ob.active_matrix(), ob.active_inv_matrix());
                        fleet
                            .bodies_pair(body_id, &cand_mat, &cand_inv, other_id, &om, &oi)
                            .0
                    })
                });
                if !overlaps_mover && !host.query_shape_overlap(id, cur_room, &cand_mat) {
                    let next_room = host
                        .query_room_transition(cur_room, seed_pos, p)
                        .unwrap_or(cur_room);
                    self.truck_place_with_trailer(
                        id, next_room, &cand_mat, 1, fleet, cabs, catalog, startup, host,
                    );
                    host.on_view_set_camera(next_room, &cand_mat);
                    return try_idx;
                }
            }
        }

        if self.car_drop_to_ground(id, fleet, cabs, catalog, startup, host) {
            100
        } else {
            -100
        }
    }
}
