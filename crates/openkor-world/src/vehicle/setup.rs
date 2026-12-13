use crate::cab::CabFleet;
use crate::catalog::CarCatalog;
use crate::fleet::MoverFleet;
use crate::host::{HostNodeHandle, SceneHost};
use crate::ids::TruckCarId;
use crate::moving_bodies::{body_level_step, plane_set_with_point};
use crate::object_ids::{check_point_xy_out_of_box, vec3_out_of_box};
use crate::player_view::VehicleHost;
use crate::truck_world::StartupRuntime;
use crate::{arr3, le_or_unordered, lt_or_unordered, v3};
use openkor_math::{Mat3x4, Vec3};
use openkor_physics::vehicle_physics::MAX_WHEELS;
use openkor_physics::vehicle_state::{
    CarCanSleepInput, SleepNeighbor, VehiclePackStateInput, VehiclePackStateOutput, car_can_sleep,
    vehicle_pack_state,
};

use super::registry::VehicleFleet;
use super::types::{
    COPTER_CLUSTER_CAR_TYPE, GiveWayState, INV_TWELVE_F32, VehicleHitSlot, VehicleKind,
    car_type_record, mass_shares, transform_point_mat,
};

const CARGO_1_OVER_7_F32: f32 = 0.142_857_15_f32;

impl VehicleFleet {
    /// Retail `Car_CanSleep` (`vehicle.cpp:4547`) delegating to `openkor_physics::vehicle_state::car_can_sleep`.
    #[must_use]
    pub fn car_can_sleep(
        &self,
        id: TruckCarId,
        fleet: &MoverFleet,
        cabs: &CabFleet,
        frame_dt: f32,
    ) -> bool {
        let Some(v) = self.get(id) else {
            return false;
        };
        let Some(body) = fleet.get(v.body) else {
            return false;
        };
        let cab = v.cab.and_then(|cid| cabs.get(cid));
        let mut neighbors = [SleepNeighbor::default(); 6];
        for (dst, slot_opt) in neighbors.iter_mut().zip(body.item.contact_slots.iter()) {
            if let Some(nb) = slot_opt.and_then(|nid| fleet.get(nid)) {
                *dst = SleepNeighbor {
                    active_1204: nb.item.flag_1204 != 0,
                    pos_3336: [
                        nb.item.saved_mat_3336.m[9],
                        nb.item.saved_mat_3336.m[10],
                        nb.item.saved_mat_3336.m[11],
                    ],
                    vel_3300: nb.item.saved_vel_3300,
                    radius_3272: nb.item.radius_3272,
                };
            }
        }
        car_can_sleep(&CarCanSleepInput {
            held_1220: body.item.flag_1204,
            has_cab: cab.is_some(),
            cab_throttle_9996: cab.map_or(0.0, |c| c.engine.manual_throttle_9996),
            cab_active_13416: cab.map_or(0, |c| c.snap.saved_any_airborne_13416),
            cab_steer_10012: cab.map_or(0.0, |c| c.engine.cruise_target_10012),
            cab_brake_10000: cab.map_or(0.0, |c| c.engine.pedal_brake_10000),
            cab_gear_10004: cab.map_or(0, |c| c.engine.manual_gas_10004),
            cab_flag_10006: cab.map_or(0, |c| c.engine.brake_key_10006),
            stored_throttle_20528: v.sleep_cache.throttle_20528,
            stored_steer_20532: v.sleep_cache.steer_20532,
            stored_brake_20536: v.sleep_cache.brake_20536,
            stored_gear_20540: v.sleep_cache.gear_20540,
            stored_flag_20544: v.sleep_cache.flag_20544,
            stored_sync_20548: v.sleep_cache.sync_pos_20548,
            cur_sync_20676: [
                v.sync.mat_20640.m[9],
                v.sync.mat_20640.m[10],
                v.sync.mat_20640.m[11],
            ],
            stored_pos_20560: v.sleep_cache.pos_20560,
            cur_pos_552: body.pos536(),
            stored_vel_20572: v.sleep_cache.vel_20572,
            cur_vel_432: body.item.vel,
            stored_spin_20584: v.sleep_cache.spin_20584,
            cur_spin_444: body.item.local_spin,
            radius_3288: body.item.radius_3272,
            frame_dt,
            neighbors,
        })
    }

    /// Retail `Vehicle_PackState` (`vehicle.cpp:3297`) delegating to `openkor_physics::vehicle_state::vehicle_pack_state`.
    pub fn car_pack_state(&mut self, id: TruckCarId) -> Option<VehiclePackStateOutput> {
        let v = self.get_mut(id)?;
        let mut wheel_ids = [0u8; 8];
        for (i, slot) in wheel_ids.iter_mut().enumerate() {
            *slot = v.sync_wheel_flags_20864[i] as u8;
        }
        let mut body_angles = [0.0_f32; 4];
        let mut susp_a = [0.0_f32; 4];
        let mut susp_b = [0.0_f32; 4];
        for i in 0..4 {
            body_angles[i] = v.lamp_pos_10284[i].z;
            susp_a[i] = v.lamp_dir_10332[i].x;
            susp_b[i] = v.lamp_dir_10332[i].y;
        }
        // shortcut: multiplayer-only `VehNetState` header/player fields (`id_0`, `light_hi_188`,
        // `player_v296`, `player_flag_312`, `player_bits_316`) use defaults until Stage 4d network cutover.
        let inp = VehiclePackStateInput {
            id_0: 1,
            non_player_size_4: v.net_non_player_size_10088,
            player_size_8: v.net_player_size_10092,
            wheel_count_16: v.wheel_count_10424,
            flags_80: v.net_flags_10164,
            gear_84: v.gear_20996.clamp(0, 7) as u8,
            steer_88: v.sync_steer_20736,
            kind_92: u32::from(v.net_mode_10168),
            byte_96: 0,
            wheel_ids_97: wheel_ids,
            wheel_angles_108: v.sync_wheel_ang_20772,
            wheel_loads_140: v.sync_wheel_comp_20740,
            player_rpm_172: v.rpm_20968,
            player_speed_176: v.speed_20960,
            player_v180: v.fuel_20988,
            player_v184: v.wear_20992,
            light_hi_188: 1,
            light_lo_189: v.lamp_mask_10273,
            contacts_190: v.lamp_flag_10274,
            body_base_ang_196: v.lamp_base_z_10280,
            body_angles_208: body_angles,
            susp_a_248: susp_a,
            susp_b_252: susp_b,
            player_v296: 1.0,
            player_flag_300: v.auto_21024,
            player_flag_304: v.flag_21020,
            player_gear_308: v.gear_20996,
            player_flag_312: 1,
            player_bits_316: 0,
            player_flag_320: v.flag_21000,
            player_v324: v.skid_21032,
            player_v328: v.skid_21036,
        };
        let out = vehicle_pack_state(&inp);
        v.packed_net_state = out.packed_20;
        v.net_flags_10164 = out.out_flags_80;
        Some(out)
    }

    /// Retail `Car_UpdateCargo` (`vehicle.cpp:1253`).
    pub fn car_update_cargo<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        fleet: &mut MoverFleet,
        cabs: &CabFleet,
        host: &mut H,
    ) {
        let Some((sync_flags, body_id)) = self.get(id).map(|v| (v.sync_flags_20900, v.body)) else {
            return;
        };
        if (sync_flags & 0x80) == 0 {
            return;
        }
        let mut steps = [0_i32; 9];
        if let Some(body) = fleet.get_mut(body_id)
            && body.damage_slots.len() >= 4
        {
            let a = body.damage_slots[2].progress.step;
            let s3 = body.damage_slots[3].progress.step;
            let s0 = body.damage_slots[0].progress.step;
            let s1 = body.damage_slots[1].progress.step;
            let next_step = if a >= 2 && s3 >= 2 {
                4
            } else if a >= 1 && s3 >= 1 {
                3
            } else if a >= 1 && s0 < 3 {
                2
            } else if s3 >= 1 && s0 < 3 {
                1
            } else if s1 > 0 {
                3
            } else {
                0
            };
            body.damage_slots[0].progress.set_step(next_step);
            for (i, slot) in body.damage_slots.iter().take(9).enumerate() {
                steps[i] = slot.progress.step;
            }
        }
        let mut dirty = false;
        if let Some(v) = self.get_mut(id) {
            for (i, &st) in steps.iter().enumerate() {
                if v.i21052[i] != st {
                    v.cargo_dirty_20304 = 1;
                    break;
                }
            }
            for i in 0..8 {
                if v.i21052[9 + i] != v.i21052[17 + i] {
                    v.cargo_dirty_20304 = 1;
                    break;
                }
            }
            dirty = v.cargo_dirty_20304 != 0;
        }
        if dirty {
            self.send_cargo_msg_packet(id, fleet, cabs, host);
        }
        let mut still_dirty = false;
        if let Some(v) = self.get_mut(id) {
            v.i21052[0..9].copy_from_slice(&steps);
            for i in 0..8 {
                v.i21052[9 + i] = v.i21052[17 + i];
            }
            if v.cargo_dirty_20304 != 0 {
                v.cargo_dirty_20304 = 0;
                still_dirty = true;
            }
        }
        if still_dirty {
            self.send_cargo_msg_packet(id, fleet, cabs, host);
        }
    }

    /// Retail `Car_556040`: loads or unloads ballast cargo mass on trucks/tractors
    /// (`[g_typeClass1, g_typeClass3)` = `[type_groups[2], type_groups[4])`, `vehicle.cpp:575`).
    #[allow(clippy::too_many_arguments)]
    pub fn car_556040<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        mode: i32,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        let Some((ct, active)) = self
            .get(id)
            .map(|v| (v.car_type, v.cargo_hold.active_44 != 0))
        else {
            return;
        };
        if ct < catalog.types.type_groups[2] || ct >= catalog.types.type_groups[4] {
            return;
        }
        if mode == 1 {
            if !active {
                self.car_apply_type_vec(id, fleet, cabs, catalog, startup, host);
            }
            let (mut a1, mut a2) = {
                let Some(v) = self.get_mut(id) else {
                    return;
                };
                let amt = v.cargo_hold.state.cap2_16 * CARGO_1_OVER_7_F32;
                v.cargo_hold.state.floor2_28 = amt;
                v.cargo_hold.state.buf2_32 = amt;
                (v.cargo_hold.state.level1_36, v.cargo_hold.state.level2_24)
            };
            let _ = self.car_load_cargo(id, &mut a1, &mut a2, fleet, cabs, catalog, startup, host);
        } else if mode == 0 && active {
            let (mut a1, mut a2) = {
                let Some(v) = self.get_mut(id) else {
                    return;
                };
                v.cargo_hold.state.floor2_28 = 0.0;
                v.cargo_hold.state.buf2_32 = 0.0;
                (v.cargo_hold.state.level1_36, v.cargo_hold.state.level2_24)
            };
            let _ = self.car_load_cargo(id, &mut a1, &mut a2, fleet, cabs, catalog, startup, host);
        }
    }

    // -----------------------------------------------------------------------
    // Reset, Mode, Inertia, Mass, Lights & LowerStep (Tasks 2.2 & 3.1)
    // -----------------------------------------------------------------------

    /// Retail `Car_SetInertia` (`vehicle.cpp:13050`).
    pub fn car_set_inertia<H: SceneHost>(
        &self,
        id: TruckCarId,
        fleet: &mut MoverFleet,
        catalog: &CarCatalog,
        host: &mut H,
    ) {
        let Some(v) = self.get(id) else {
            return;
        };
        let Some(rec) = car_type_record(catalog, v.car_type) else {
            return;
        };
        let Some(body) = fleet.get_mut(v.body) else {
            return;
        };
        let a = rec.bbox_size[0];
        let mut b = (f64::from(rec.bbox_size[1]) * 0.5) as f32;
        let c = rec.bbox_size[2];
        let in_group3 =
            v.car_type >= catalog.types.type_groups[4] && v.car_type < catalog.types.type_groups[5];
        if b < 3.0 || body.item.mass < 2000.0 || in_group3 {
            b = (f64::from(b) + f64::from(b)) as f32;
        }
        if a < 1.0 || b < 1.0 || c < 1.0 {
            host.on_fatal(&format!(
                "Car_SetInertia: invalid hull dimensions ({a}, {b}, {c}) for car_type={}",
                v.car_type
            ));
            return;
        }
        let hv = if v.cargo_hold.active_44 != 0 {
            f64::from(v.cargo_hold.state.cap1_20)
        } else {
            -1.0
        };
        let f = if le_or_unordered(hv, 0.0) {
            1.0_f64
        } else {
            let h = hv as f32;
            let h2 = v.cargo_hold.state.level1_36.min(h);
            let load = v.cargo_hold.state.level2_24;
            let cap2 = f64::from(v.cargo_hold.state.cap2_16);
            f64::from(h2) / f64::from(h) * f64::from(load) / cap2 * (f64::from(c) - 1.0) + 1.0
        };
        let f2 = f * f;
        let b2 = f64::from(b) * f64::from(b);
        let a2 = f64::from(a) * f64::from(a);
        let fb2 = b2 as f32;
        let fa2 = a2 as f32;
        let m = f64::from(body.item.mass);
        let k = f64::from(INV_TWELVE_F32);
        let inertia = [
            ((b2 + f2) * m * k) as f32,
            ((a2 + f2) * m * k) as f32,
            ((f64::from(fa2) + f64::from(fb2)) * m * k) as f32,
        ];
        body.item.inertia_v404 = inertia;
        body.item.inertia_3288 = inertia;
    }

    /// Retail `Car_Centre` (`vehicle.cpp:4511`): updates `anchor_offset_21040`, `rest_height_21048`,
    /// and initializes `sync_wheel_comp_20740` to mean half suspension travel.
    pub fn car_centre(&mut self, id: TruckCarId, fleet: &MoverFleet, catalog: &CarCatalog) {
        let Some((body_id, car_type, wheel_count, susp_travel)) = self.get(id).map(|v| {
            (
                v.body,
                v.car_type,
                v.wheel_count_10424.clamp(0, MAX_WHEELS as i32) as usize,
                v.susp_travel_10584,
            )
        }) else {
            return;
        };
        let Some(body) = fleet.get(body_id) else {
            return;
        };
        let mut lo = [0.0_f32; 2];
        let mut hi = [0.0_f32; 2];
        for p in &body.first_pts {
            for k in 0..2 {
                if p[k] < lo[k] {
                    lo[k] = p[k];
                }
                if p[k] > hi[k] {
                    hi[k] = p[k];
                }
            }
        }
        let cx = ((f64::from(lo[0]) + f64::from(hi[0])) * 0.5) as f32;
        let cy = ((f64::from(lo[1]) + f64::from(hi[1])) * 0.5) as f32;

        let mut sum = 0.0_f64;
        for s in susp_travel.iter().take(wheel_count) {
            sum += f64::from(*s) * 0.5;
        }
        let mean_half = if wheel_count > 0 {
            sum / (wheel_count as f64)
        } else {
            0.0
        };
        let m692 = &body.item.mat692.m;
        let (wm0, wheel_radius) = car_type_record(catalog, car_type)
            .map_or(([0.0; 3], 0.0), |r| (r.wheel_mounts_424[0], r.wheel_radius));
        let z = f64::from(m692[8]) * f64::from(wm0[2])
            + f64::from(m692[5]) * f64::from(wm0[1])
            + f64::from(m692[2]) * f64::from(wm0[0])
            + f64::from(m692[11]);
        let h = mean_half + f64::from(wheel_radius);

        if let Some(v) = self.get_mut(id) {
            for slot in v.sync_wheel_comp_20740.iter_mut().take(wheel_count) {
                *slot = mean_half as f32;
            }
            v.anchor_offset_21040 = Vec3::new(cx, cy, -(h - z) as f32);
            v.rest_height_21048 = -(h - z) as f32;
        }
    }

    /// Retail `Car_AddMass` (`vehicle.cpp:7122`).
    #[allow(clippy::too_many_arguments)]
    pub fn car_add_mass<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        added_mass: f32,
        added_pos: Vec3,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) -> i32 {
        let Some((body_id, car_type, base_mass, cab_opt, extra_pos, probe_wf, probe_wr)) =
            self.get(id).map(|v| {
                (
                    v.body,
                    v.car_type,
                    v.base_mass_9552,
                    v.cab,
                    v.extra_wheel_pos_10616,
                    v.probe_world_front_20356,
                    v.probe_world_rear_20368,
                )
            })
        else {
            return 0;
        };
        let cm = self.car_model(car_type).cloned().unwrap_or_default();
        let total = (f64::from(base_mass) + f64::from(added_mass)) as f32;
        if total <= 0.0 {
            return 0;
        }
        let bf_pos = Vec3::new(
            cm.body_frame_704.m[9],
            cm.body_frame_704.m[10],
            cm.body_frame_704.m[11],
        );
        let ctr = Vec3::new(
            ((f64::from(bf_pos.x) * f64::from(base_mass)
                + f64::from(added_pos.x) * f64::from(added_mass))
                / f64::from(total)) as f32,
            ((f64::from(bf_pos.y) * f64::from(base_mass)
                + f64::from(added_pos.y) * f64::from(added_mass))
                / f64::from(total)) as f32,
            ((f64::from(bf_pos.z) * f64::from(base_mass)
                + f64::from(added_pos.z) * f64::from(added_mass))
                / f64::from(total)) as f32,
        );

        let (m192, old_pos, cur_room, net_slave) = match fleet.get_mut(body_id) {
            Some(body) => {
                let m192 = body.item.mat692 * body.item.mat500;
                let old_pos = Vec3::new(
                    body.item.mat500.m[9],
                    body.item.mat500.m[10],
                    body.item.mat500.m[11],
                );
                body.item.mass = total;
                body.item.mass_3268 = total;
                (m192, old_pos, body.item.room, body.item.net_slave_372)
            }
            None => return 0,
        };

        self.car_set_inertia(id, fleet, catalog, host);
        let mat756 = Mat3x4::translation(ctr);
        let mat708 = mat756.inverse();

        let rec_opt = car_type_record(catalog, car_type);
        let probe_front = transform_point_mat(&mat708, probe_wf);
        let probe_rear = transform_point_mat(&mat708, probe_wr);
        let i20328 = self.get(id).map_or(1, |v| v.i20328);

        let inertia_404 = if let Some(body) = fleet.get_mut(body_id) {
            body.item.mat740 = mat756;
            body.item.mat692 = mat708;
            body.item.center_3436 = arr3(transform_point_mat(&mat708, cm.cg_offset_800));
            body.item.probe_3448 = arr3(if i20328 != 0 { probe_front } else { probe_rear });
            // Re-transform original `CarTypeRecord` points (`vehicle.cpp:7161-7176`) so repeated
            // calls never compound `mat708` onto already-shifted points.
            if let Some(rec) = rec_opt {
                let n4 = rec.num_pts_4.clamp(0, 4) as usize;
                for (dst, src) in body.active_pts.iter_mut().zip(rec.pts_4.iter().take(n4)) {
                    *dst = arr3(transform_point_mat(&mat708, v3(*src)));
                }
                let n1 = rec.num_pts_a.clamp(0, 20) as usize;
                let n2 = rec.num_pts_b.clamp(0, 20) as usize;
                for (j, src) in rec.pts_a.iter().take(n1).enumerate() {
                    if let Some(dst) = body.first_pts.get_mut(j) {
                        *dst = arr3(transform_point_mat(&mat708, v3(*src)));
                    }
                }
                for (j, src) in rec.pts_b.iter().take(n2).enumerate() {
                    if let Some(dst) = body.first_pts.get_mut(n1 + j) {
                        *dst = arr3(transform_point_mat(&mat708, v3(*src)));
                    }
                }
            }
            v3(body.item.inertia_v404)
        } else {
            return 0;
        };

        fleet.update_planes(body_id);

        if let Some(v) = self.get_mut(id) {
            let extra =
                (v.wheel_count_10424 - v.driven_wheels_10428).clamp(0, MAX_WHEELS as i32) as usize;
            for i in 0..extra {
                v.extra_wheel_local_10712[i] = transform_point_mat(&mat708, extra_pos[i]);
            }
            v.probe_front_20332 = probe_front;
            v.probe_rear_20344 = probe_rear;
            if let Some(rec) = rec_opt {
                v.mat_10036 = (Mat3x4::rotation_x(rec.cg_pitch_408)
                    * Mat3x4::translation(v3(rec.cg_offset_396)))
                    * mat708;
            }
        }
        self.car_centre(id, fleet, catalog);

        if let Some(cab_id) = cab_opt {
            cabs.set_mass(cab_id, total, &mat756, inertia_404, catalog, host);
        }

        let m288 = mat756 * m192;
        let new_pos = Vec3::new(m288.m[9], m288.m[10], m288.m[11]);
        let next_room = match host.query_room_transition(cur_room, old_pos, new_pos) {
            Some(r) => r,
            None => {
                fleet.make_out(body_id, host);
                cur_room
            }
        };
        // Retail `Car_Place(s, next_room, &m288)` (`vehicle.cpp:7191`):
        // commits body world placement and snaps cab + wheels via `Body_PutDown(mode=2)`.
        fleet.set_position(body_id, next_room, &m288, host);
        if let Some(cab_id) = cab_opt {
            cabs.put_down(cab_id, 2, next_room, &m288, catalog, startup, host);
        }
        if net_slave == 0 {
            self.send_state_packet(id, fleet, host);
            0
        } else {
            net_slave
        }
    }

    /// Retail `Car_Reset` (`vehicle.cpp:5691`).
    pub fn car_reset<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        self.car_reset_inner(id, fleet, cabs, catalog, startup, host, true);
    }

    /// Runs retail `Car_Reset` body/wheel/hull/inertia/centre initialization without
    /// acquiring an additional cluster ref (used when `configure_vehicle_from_model`
    /// already acquired the model cluster ref).
    pub fn car_reset_geometry<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        self.car_reset_inner(id, fleet, cabs, catalog, startup, host, false);
    }

    #[allow(clippy::too_many_arguments)]
    fn car_reset_inner<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
        acquire_cluster_ref: bool,
    ) {
        let Some((body_id, car_type, i9548)) = self.get(id).map(|v| (v.body, v.car_type, v.i9548))
        else {
            return;
        };
        let Some(rec) = car_type_record(catalog, car_type).cloned() else {
            return;
        };
        let cm = self.car_model(car_type).cloned().unwrap_or_default();
        let now = host.game_time() as f32;

        // Initialize body mass, frames, points, planes & damage slots.
        if let Some(body) = fleet.get_mut(body_id) {
            body.item.mass = rec.mass_96.max(1.0);
            body.item.mass_3268 = body.item.mass;
            body.item.inertia_v404 = rec.inertia_412;
            body.item.inertia_3288 = rec.inertia_412;
            body.move_mode = 3;
            body.pending_move_mode = 0;
            body.scenery.slot_3568 = 2;
            body.item.flags_1196 |= 1;
            body.item.flags_892 = 0;
            body.item.mat740 = cm.body_frame_704;
            body.item.mat692 = cm.body_frame_inv_752;
            body.item.center_3436 = arr3(transform_point_mat(
                &cm.body_frame_inv_752,
                cm.cg_offset_800,
            ));
            body.first_pts.clear();
            body.active_pts.clear();
            body.active_flags.clear();
            body.first_vals.clear();
            let n_pts4 = rec.num_pts_4.clamp(0, 4) as usize;
            for p in rec.pts_4.iter().take(n_pts4) {
                let tp = transform_point_mat(&cm.body_frame_inv_752, v3(*p));
                body.active_pts.push(arr3(tp));
                body.active_flags.push(1);
            }
            let mut lo_x = 10_000.0_f32;
            let mut hi_x = -10_000.0_f32;
            let n_pts_a = rec.num_pts_a.clamp(0, 20) as usize;
            for p in rec.pts_a.iter().take(n_pts_a) {
                let tp = transform_point_mat(&cm.body_frame_inv_752, v3(*p));
                if lo_x > tp.x {
                    lo_x = tp.x;
                }
                if lt_or_unordered(hi_x, tp.x) {
                    hi_x = tp.x;
                }
                body.first_pts.push(arr3(tp));
                body.first_vals.push(0);
            }
            let n_pts_b = rec.num_pts_b.clamp(0, 20) as usize;
            for p in rec.pts_b.iter().take(n_pts_b) {
                let tp = transform_point_mat(&cm.body_frame_inv_752, v3(*p));
                if lo_x > tp.x {
                    lo_x = tp.x;
                }
                if lt_or_unordered(hi_x, tp.x) {
                    hi_x = tp.x;
                }
                body.first_pts.push(arr3(tp));
                body.first_vals.push(3);
            }
            body.item.radius_3276 = 0.5;
            if n_pts_a + n_pts_b > 0 {
                let half_w = ((f64::from(hi_x) - f64::from(lo_x)) * 0.5) as f32;
                body.item.radius_3280 = half_w;
                body.item.radius_3284 = half_w;
            }
            body.local_planes.clear();
            let np = rec.num_planes.clamp(0, 20) as usize;
            for pl in rec.planes.iter().take(np) {
                body.local_planes.push(plane_set_with_point(*pl));
            }
            body.damage_slots = crate::fleet::make_vehicle_damage_slots(host);
        }
        fleet.update_planes(body_id);
        self.car_set_inertia(id, fleet, catalog, host);

        let total_wheels = rec.total_wheel_count_2148.clamp(0, MAX_WHEELS as i32);
        let driven_wheels = rec.wheel_count_2144.clamp(0, MAX_WHEELS as i32);
        let in_class3 =
            car_type >= catalog.types.type_groups[4] && car_type < catalog.types.type_groups[5];

        let (body_mat, body_room, base_mass, initial_steps) = match fleet.get(body_id) {
            Some(b) => {
                let mut steps = [0_i32; 9];
                for (i, s) in b.damage_slots.iter().take(9).enumerate() {
                    steps[i] = s.progress.step;
                }
                (b.item.mat500, b.item.room, b.item.mass, steps)
            }
            None => (Mat3x4::IDENTITY, HostNodeHandle::NULL, 1000.0, [0; 9]),
        };

        let cab_light_switch = host.scene_find_node(HostNodeHandle::NULL, "HeadLightKey");
        let extra_switch = host.scene_find_node(HostNodeHandle::NULL, "HornKey");

        if let Some(v) = self.get_mut(id) {
            v.cab_light_switch_20500 = cab_light_switch;
            v.extra_switch_20504 = extra_switch;
            v.i9544 = 0;
            v.cargo_dirty_20304 = 0;
            v.in_mode_10924 = 0;
            v.spark_flag_10808 = 0;
            v.spark_pt_10812 = Vec3::ZERO;
            v.base_mass_9552 = base_mass;
            v.wheel_count_10424 = total_wheels;
            v.driven_wheels_10428 = driven_wheels;
            v.wheel_mats_9652 = [Mat3x4::IDENTITY; MAX_WHEELS];
            let extra = (total_wheels - driven_wheels).max(0) as usize;
            for i in 0..extra.min(MAX_WHEELS) {
                // Retail `B + 424` (`B = g_697914 - 76 = offset 96`) -> record offset 520 = `spare_wheel_mounts_520`.
                let p = v3(rec.spare_wheel_mounts_520[i]);
                v.extra_wheel_pos_10616[i] = p;
                v.extra_wheel_local_10712[i] = transform_point_mat(&cm.body_frame_inv_752, p);
            }
            let total_u = total_wheels.max(0) as usize;
            let driven_u = driven_wheels.max(0) as usize;
            for i in 0..total_u {
                v.susp_travel_10584[i] = if i < driven_u {
                    (f64::from(rec.susp_travel_748[i]) - f64::from(rec.susp_min_716[i])) as f32
                } else if driven_u > 0 {
                    v.susp_travel_10584[driven_u - 1]
                } else {
                    0.0
                };
            }
            // Front/rear probe anchor points (`vehicle.cpp:5779-5798`).
            let m2 = &cm.body_frame_704.m;
            let v_probe = 0.5_f64 * 2.0 - f64::from(rec.wheel_radius);
            let xf = f64::from(rec.wheel_mounts_424[0][0]);
            let yf = f64::from(rec.wheel_mounts_424[0][1]);
            let zf = v_probe + f64::from(rec.wheel_mounts_424[0][2]);
            let pz = (zf * f64::from(m2[8])
                + yf * f64::from(m2[5])
                + xf * f64::from(m2[2])
                + f64::from(m2[11])) as f32;
            let pf_y = ((f64::from(cm.wheel_frames_272[1].m[10])
                + f64::from(cm.wheel_frames_272[0].m[10]))
                * 0.5) as f32;
            let pr_y = ((f64::from(cm.wheel_frames_272[3].m[10])
                + f64::from(cm.wheel_frames_272[2].m[10]))
                * 0.5) as f32;
            v.probe_world_front_20356 = Vec3::new(0.0, pf_y, pz);
            v.probe_world_rear_20368 = Vec3::new(0.0, pr_y, pz);
            v.probe_front_20332 =
                transform_point_mat(&cm.body_frame_inv_752, v.probe_world_front_20356);
            v.probe_rear_20344 =
                transform_point_mat(&cm.body_frame_inv_752, v.probe_world_rear_20368);
            v.sync_wheel_flags_20864 = [0; 9];
            v.spray_time_10824 = [0.0; MAX_WHEELS];
            v.spray_state_10856 = [-1; MAX_WHEELS];
            v.mat_10036 = (Mat3x4::rotation_x(rec.cg_pitch_408)
                * Mat3x4::translation(v3(rec.cg_offset_396)))
                * cm.body_frame_inv_752;
            v.i20328 = 1;
            v.sync_flags_20900 |= 128;
            if rec.mass_96 > 4000.0 {
                v.sync_flags_20900 |= 2;
            }
            v.i21052 = [0; 25];
            v.i21052[0..9].copy_from_slice(&initial_steps);
            v.eye_height_20296 = 0.0;
            v.hit_slots.fill(VehicleHitSlot {
                active: 0,
                point: Vec3::ZERO,
                strength: 0.0,
                stamp: now - 1000.0,
            });
            v.lamp_wheel_idx_20400 = if in_class3 {
                [2, 2, 0, 1]
            } else if driven_wheels == 6 {
                [0, 1, 4, 5]
            } else {
                [0, 1, 2, 3]
            };
            // Retail `Car_Reset` (`vehicle.cpp:5851-5864`): base wheel contact Z and initial lamp contact points.
            v.lamp_base_z_10280 =
                (f64::from(rec.wheel_mounts_424[0][2]) - f64::from(rec.susp_min_716[0])) as f32;
            v.lamp_flag_10274 = [0; 4];
            for i in 0..4 {
                let k = (v.lamp_wheel_idx_20400[i] as usize).min(MAX_WHEELS - 1);
                let p = rec.wheel_mounts_424[k];
                let w = f64::from(rec.susp_min_716[k]);
                v.lamp_pos_10284[i] = Vec3::new(p[0], p[1], (f64::from(p[2]) - w) as f32);
                v.lamp_dir_10332[i] = Vec3::AXIS_Z;
            }
            v.rock_x_20308 = 0.0;
            v.rock_y_20312 = 0.0;
            v.net_steer_10180 = 0;
            v.net_mode_10168 = 3;
            v.net_flags_10164 = 0;
            v.net_non_player_size_10088 = (total_wheels + 8) * 3;
            v.net_player_size_10092 = v.net_non_player_size_10088 + 10;
            v.sub_model_20396 = 0;
            v.effect_21568.reset();
            v.give_way = GiveWayState::default();
            v.weights_10432 = mass_shares(driven_wheels.max(1));
            v.history_ring.reset();
            v.reset_mat_20212 = body_mat;
            if let Some(rn) = host.node_name(body_room) {
                v.reset_room_20260 = rn;
            }
        }
        self.car_546ad0(id, host);

        let _ = self.car_add_mass(id, 0.0, Vec3::ZERO, fleet, cabs, catalog, startup, host);
        // Retail `Car_Reset` (`vehicle.cpp:5865, 5919`): 4 lamp flicker phases (`g_cr6796bc = 5.0f`,
        // `g_cr64c254 = 1/32767`) + `f20508` random phase (`g_cr64f510`), executed AFTER `Car_AddMass`.
        if let Some(v) = self.get_mut(id) {
            const LAMP_PERIOD_6796BC: f64 = 5.0;
            const INV_RAND_MAX_64C254: f32 = f32::from_bits(0x3800_0100);
            for phase in &mut v.lamp_flicker_phase_20456 {
                *phase =
                    f64::from(host.rng_i32()) * LAMP_PERIOD_6796BC * f64::from(INV_RAND_MAX_64C254);
            }
            v.siren_offset_20508 =
                (f64::from(host.rng_i32()) * f64::from(INV_RAND_MAX_64C254)) as f32;
        }
        let _ = self.car_pack_state(id);

        if acquire_cluster_ref {
            if i9548 != 5 {
                if let Ok(ct) = usize::try_from(car_type)
                    && let Some(model) = self.car_models.get_mut(ct)
                {
                    if model.cluster_ref_counts_1008[0] == 0 && model.has_cluster_984[0] {
                        host.on_model_cluster_ref(car_type, 0, true);
                    }
                    model.cluster_ref_counts_1008[0] += 1;
                }
            } else {
                if self.globals.copter_cluster_ref_6ef1f0 == 0 {
                    host.on_model_cluster_ref(COPTER_CLUSTER_CAR_TYPE, 0, true);
                }
                self.globals.copter_cluster_ref_6ef1f0 += 1;
            }
        }
    }

    /// Retail `Car_SetInMode` (`vehicle.cpp:1168`): switches mode (`0..=5`).
    #[allow(clippy::too_many_arguments)]
    pub fn car_set_in_mode<H: SceneHost>(
        &mut self,
        id: TruckCarId,
        mode: i32,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        let Some((cur_mode, mode_lock, body_id, cab_opt)) = self
            .get(id)
            .map(|v| (v.in_mode_10924, v.mode_lock_20908, v.body, v.cab))
        else {
            return;
        };
        if cur_mode == 1
            && mode != 1
            && let Some(cab_id) = cab_opt
        {
            cabs.clear_mode(cab_id);
        }
        if mode == 1 {
            let body_move_mode = fleet.get(body_id).map_or(3, |b| b.move_mode);
            if cur_mode != 1 && (mode_lock == 0 || body_move_mode == 3) {
                if cur_mode == 2
                    && fleet
                        .get(body_id)
                        .is_some_and(|b| vec3_out_of_box(b.item.vel, 100.0))
                {
                    fleet.set_velocity(body_id, [0.0; 3], "SetVehinMode", host);
                }
                if let Some(body) = fleet.get(body_id) {
                    if check_point_xy_out_of_box(body.item.vel, 100.0) {
                        host.on_fatal("SetVehinMode: velocity out of bounds");
                    }
                    let room = body.item.room;
                    let mat = body.item.mat500;
                    let vel = v3(body.item.vel);
                    let spin = v3(body.item.local_spin);
                    if let Some(cab_id) = cab_opt {
                        cabs.set_mode_4fc930(
                            cab_id, 3, room, &mat, vel, spin, catalog, startup, host,
                        );
                    }
                }
                if let Some(v) = self.get_mut(id) {
                    v.mode_lock_20908 = 0;
                    v.in_mode_10924 = mode;
                }
                return;
            }
        } else if mode == 2
            && let Some(v) = self.get_mut(id)
        {
            v.sync.rail_vel_20688 = Vec3::ZERO;
            v.sync.cam_eye_20712 = Vec3::ZERO;
        }
        if let Some(v) = self.get_mut(id) {
            v.in_mode_10924 = mode;
        }
    }

    /// Retail `Car_SetLights` (`vehicle.cpp:1293`): steps cab wear controls `0, 1, 3+k, 11+k, 19+k, 2`.
    pub fn car_set_lights(
        &self,
        id: TruckCarId,
        level: &mut f32,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
    ) -> bool {
        if *level > 1.0 {
            *level = 1.0;
        }
        let Some(v) = self.get(id) else {
            return false;
        };
        let Some(cab_id) = v.cab else {
            return false;
        };
        let _ = cabs.control_move(cab_id, 0, level, v.weights_10432[9]);
        let _ = cabs.control_move(cab_id, 1, level, v.weights_10432[10]);
        let wheel_n = car_type_record(catalog, v.car_type)
            .map_or(v.driven_wheels_10428, |r| r.wheel_count_2144)
            .clamp(0, MAX_WHEELS as i32) as usize;
        for k in 0..wheel_n {
            let _ = cabs.control_move(cab_id, 3 + k, level, v.weights_10432[12 + k]);
            let _ = cabs.control_move(cab_id, 11 + k, level, v.weights_10432[20 + k]);
            let _ = cabs.control_move(cab_id, 19 + k, level, v.weights_10432[28 + k]);
        }
        let _ = cabs.control_move(cab_id, 2, level, v.weights_10432[11]);
        *level > 0.0
    }

    /// Retail `Vehicle_LowerStep` (`vehicle.cpp:3409`): steps repair (`x >= 0`) or damage
    /// (`x < 0`) budget `x`. On `VehicleKind::Tractor`, chains to hitched trailer (`Car_55e2f0`).
    pub fn vehicle_lower_step(
        &mut self,
        id: TruckCarId,
        x: &mut f32,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
    ) -> bool {
        let Some((kind, partner, body_id, cab_opt, weights, wheel_n)) = self.get(id).map(|v| {
            (
                v.kind,
                v.hitch_partner,
                v.body,
                v.cab,
                v.weights_10432,
                v.driven_wheels_10428.clamp(0, MAX_WHEELS as i32) as usize,
            )
        }) else {
            return false;
        };
        if *x > 1.0 {
            *x = 1.0;
        }
        if *x < 0.0 {
            // Retail alternates `Car_SetLights` vs body-damage order by `base.count & 1` (`vehicle.cpp:3413`).
            let odd = fleet
                .get(body_id)
                .is_some_and(|b| (b.item.hist_idx_1432 & 1) != 0);
            if odd {
                let _ = self.car_set_lights(id, x, cabs, catalog);
                if let Some(body) = fleet.get_mut(body_id) {
                    for (i, slot) in body.damage_slots.iter_mut().take(9).enumerate() {
                        let _ = body_level_step(&mut slot.progress, x, weights[i]);
                    }
                }
            } else {
                if let Some(body) = fleet.get_mut(body_id) {
                    for (i, slot) in body.damage_slots.iter_mut().take(9).enumerate() {
                        let _ = body_level_step(&mut slot.progress, x, weights[i]);
                    }
                }
                let _ = self.car_set_lights(id, x, cabs, catalog);
            }
            if kind == VehicleKind::Tractor
                && let Some(tid) = partner
            {
                let _ = self.vehicle_lower_step(tid, x, fleet, cabs, catalog);
            }
            return *x != 0.0;
        }

        // Repair path (`x >= 0`, `vehicle.cpp:3422-3452`).
        if self
            .get(id)
            .is_some_and(|v| matches!(v.effect_21568.state_10176, 1 | 2))
        {
            let _ = self.car_effect_end(id, 1);
        }
        let _ = self.car_health_555500(id, fleet, cabs);

        if let Some(cab_id) = cab_opt {
            let _ = cabs.control_move(cab_id, 0, x, weights[9]);
            let wear_lvl = cabs.get(cab_id).map_or(-1, |c| c.wear.wear_ramps[0].level);
            if wear_lvl == 0 || wear_lvl == 1 {
                cabs.ramp_from_top(cab_id, 0, 0.0);
            } else if wear_lvl == 2 {
                cabs.ramp_down(cab_id, 0, -0.6);
            }
            let _ = cabs.control_move(cab_id, 1, x, weights[10]);
        }

        if let Some(body) = fleet.get_mut(body_id)
            && body.damage_slots.len() > 1
        {
            let _ = body_level_step(&mut body.damage_slots[1].progress, x, weights[1]);
            let burn_s = body.damage_slots[1].progress.part + 0.2;
            if let Some(v) = self.get_mut(id) {
                v.effect_21568.burn_scale_28 = burn_s;
            }
        }
        if let Some(cab_id) = cab_opt {
            for k in 0..wheel_n.min(2) {
                let _ = cabs.control_move(cab_id, 3 + k, x, weights[12 + k]);
                let _ = cabs.control_move(cab_id, 11 + k, x, weights[20 + k]);
                let _ = cabs.control_move(cab_id, 19 + k, x, weights[28 + k]);
            }
        }
        if let Some(body) = fleet.get_mut(body_id) {
            for idx in [0usize, 3, 2] {
                if let Some(slot) = body.damage_slots.get_mut(idx) {
                    let _ = body_level_step(&mut slot.progress, x, weights[idx]);
                }
            }
        }
        if let Some(cab_id) = cab_opt {
            for k in 2..wheel_n {
                let _ = cabs.control_move(cab_id, 3 + k, x, weights[12 + k]);
                let _ = cabs.control_move(cab_id, 11 + k, x, weights[20 + k]);
                let _ = cabs.control_move(cab_id, 19 + k, x, weights[28 + k]);
            }
        }
        if let Some(body) = fleet.get_mut(body_id) {
            for idx in [8usize, 7, 6, 5, 4] {
                if let Some(slot) = body.damage_slots.get_mut(idx) {
                    let _ = body_level_step(&mut slot.progress, x, weights[idx]);
                }
            }
        }
        if let Some(cab_id) = cab_opt {
            let _ = cabs.control_move(cab_id, 2, x, weights[11]);
        }
        if kind == VehicleKind::Tractor
            && let Some(tid) = partner
        {
            let _ = self.vehicle_lower_step(tid, x, fleet, cabs, catalog);
        }
        *x != 0.0
    }
}
