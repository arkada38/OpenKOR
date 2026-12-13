use crate::catalog::CarCatalog;
use crate::host::{HostNodeHandle, SceneHost, SceneQueryHit, SceneQueryKind, SurfaceMaterial};
use crate::ids::CabId;
use crate::scenery::{
    CarCheckDamageInput, WheelContactSample, car_check_damage, patch_segment_hits,
    wheel_contact_aggregate,
};
use crate::startup::DEFAULT_FRICTION_COEFF;
use crate::truck_world::{HistoryRegistry, StartupRuntime};
use crate::world_math::line_project;
use crate::{arr3, v3};
use openkor_math::{Mat3x4, Vec3, safe_sqrt};
use openkor_physics::drivetrain;
use openkor_physics::ground_placement::{
    BodySlideMoveInput, CarPlaceOnGroundInput, CarPlaceOnGroundState, PlaceOnGroundHost,
    PlaceWheelProbeResult, SlideCastResult, SlideMoveHost, WheelGroundProbeResult,
    WheelsFindGroundInput, WheelsFindGroundState, WheelsGroundHost, body_slide_move,
    car_place_on_ground, wheels_find_ground,
};
use openkor_physics::vehicle_physics::MAX_WHEELS;
use openkor_physics::vehicle_setup::{
    BodyInWaterInput, CabHitInput, CarDriveStepInput, CarDriveStepState, DriveHistoryTag,
    DriveStepHost, WEAR_RAMP_COUNT, WheelRollDragInput, WheelSurfaceInput, body_ground_normal,
    body_in_water, cab_hit, car_axle_flat, car_calc_throttle_cap, car_drive_force, car_drive_step,
    car_engine_brake_torque, car_min_wear_factor, car_tach_target, car_wheel_speed, control_move,
    wheel_advance_ramps, wheel_roll_drag, wheel_step_level, wheel_surface,
};

use super::lifecycle::CabFleet;
use super::types::{
    AXIS_X, AXIS_Z, CONTROL_RAMP_COUNT, DEFAULT_PARTS1_MATERIAL, DEFAULT_ROUGH_LOAD,
    PATCH_QUAD_COUNT, PB_0_5_F32, car_type_record, clamp_wheels, material_water_height,
};

#[inline]
fn wg_side(m: &Mat3x4, k: f64) -> Vec3 {
    let kx = (k * f64::from(AXIS_X.x)) as f32;
    let ky = (k * f64::from(AXIS_X.y)) as f32;
    let kz = k * f64::from(AXIS_X.z);
    let m = &m.m;
    Vec3::new(
        (kz * f64::from(m[6]) + f64::from(ky) * f64::from(m[3]) + f64::from(kx) * f64::from(m[0]))
            as f32,
        (f64::from(kx) * f64::from(m[1]) + kz * f64::from(m[7]) + f64::from(ky) * f64::from(m[4]))
            as f32,
        (f64::from(kx) * f64::from(m[2]) + kz * f64::from(m[8]) + f64::from(ky) * f64::from(m[5]))
            as f32,
    )
}

#[inline]
fn is_water_material(mat: Option<SurfaceMaterial>) -> bool {
    mat.is_some_and(|m| m.kind0 == 1 && (m.kind1 == 7 || m.kind1 == 4))
}

#[inline]
fn startup_global_grip(startup: &StartupRuntime) -> f32 {
    startup
        .config
        .as_ref()
        .map_or(DEFAULT_FRICTION_COEFF, |c| c.car.friction_coeff)
}

#[inline]
fn startup_asts(startup: &StartupRuntime) -> i32 {
    startup.config.as_ref().map_or(0, |c| i32::from(c.car.asts))
}

// ---------------------------------------------------------------------------
// Vehicle setup, drivetrain, wear, and ground orchestration (`vehicle_setup.cpp`)

struct CabDriveHistoryBridge<'a, H: SceneHost> {
    hist_force: u64,
    hist_rpm: u64,
    histories: &'a mut HistoryRegistry,
    host: &'a mut H,
}

impl<H: SceneHost> DriveStepHost for CabDriveHistoryBridge<'_, H> {
    fn record_rpm(&mut self, tag: DriveHistoryTag, value_bits: u32) -> f32 {
        let name = match tag {
            DriveHistoryTag::EngineTach => "EngineTach",
            DriveHistoryTag::Idle => "Idle",
            DriveHistoryTag::Shift => "Shift",
            DriveHistoryTag::Shifting => "Shifting",
        };
        let mv_time = self.host.main_view_time();
        if let Err(msg) = self
            .histories
            .record(self.hist_rpm, mv_time, value_bits, name, || {
                (self.host.main_view_dt(), self.host.game_time())
            })
        {
            self.host.on_fatal(&msg);
        }
        self.histories.filter_value(self.hist_rpm, mv_time)
    }

    fn record_force(&mut self, value_bits: u32) -> f32 {
        let mv_time = self.host.main_view_time();
        if let Err(msg) =
            self.histories
                .record(self.hist_force, mv_time, value_bits, "EngineForce", || {
                    (self.host.main_view_dt(), self.host.game_time())
                })
        {
            self.host.on_fatal(&msg);
        }
        self.histories.filter_value(self.hist_force, mv_time)
    }
}

struct CabSlideMoveBridge<'a, H: SceneHost> {
    room6672: HostNodeHandle,
    last_hit_node: HostNodeHandle,
    host: &'a mut H,
}

impl<H: SceneHost> SlideMoveHost for CabSlideMoveBridge<'_, H> {
    fn cast_move(&mut self, start: Vec3, end: Vec3, radius: f32) -> SlideCastResult {
        if self.room6672.is_null() {
            return SlideCastResult::default();
        }
        let Some(hit) = self.host.query_scene(
            SceneQueryKind::SlideMove,
            None,
            self.room6672,
            start,
            end,
            radius,
        ) else {
            return SlideCastResult::default();
        };
        let hit_room_null = hit.hit_node.is_null();
        let node = if (hit.raw_flags & 2) != 0 && hit_room_null {
            self.room6672
        } else {
            hit.hit_node
        };
        self.last_hit_node = node;
        SlideCastResult {
            flags: hit.raw_flags as i32,
            hit_normal: hit.normal,
            hit_room_null,
        }
    }
}

struct CabWheelsGroundBridge<'a, H: SceneHost> {
    fleet: &'a mut CabFleet,
    id: CabId,
    catalog: &'a CarCatalog,
    startup: &'a StartupRuntime,
    host: &'a mut H,
}

impl<H: SceneHost> WheelsGroundHost for CabWheelsGroundBridge<'_, H> {
    fn find_wheel_ground(&mut self, wheel_idx: usize, pos: Vec3) -> WheelGroundProbeResult {
        if let Some(cab) = self.fleet.get_mut(self.id)
            && wheel_idx < MAX_WHEELS
        {
            cab.wheels.drag_vec_3848[wheel_idx] = Vec3::ZERO;
        }
        let ret = self.fleet.wheel_find_ground(
            self.id,
            false,
            pos,
            HostNodeHandle::NULL,
            wheel_idx,
            self.catalog,
            self.startup,
            self.host,
        );
        let Some(cab) = self.fleet.get(self.id) else {
            return WheelGroundProbeResult::default();
        };
        let w = &cab.wheels.wheels[wheel_idx];
        WheelGroundProbeResult {
            ret,
            replaced_15444: cab.snap.room_replaced_15444 != 0,
            touching: w.touching,
            is_water_contact: is_water_material(w.query.material),
            contact_point: w.point,
            contact_normal: w.normal,
            shake_3644: cab.wheels.shake_3644[wheel_idx],
            surface_grip_9840: cab.wheels.surface_grip_9840[wheel_idx],
        }
    }
}

struct CabPlaceOnGroundBridge<'a, H: SceneHost> {
    fleet: &'a mut CabFleet,
    id: CabId,
    catalog: &'a CarCatalog,
    startup: &'a StartupRuntime,
    host: &'a mut H,
}

impl<H: SceneHost> PlaceOnGroundHost for CabPlaceOnGroundBridge<'_, H> {
    fn find_wheel_ground(&mut self, wheel_idx: usize, pos: Vec3) -> PlaceWheelProbeResult {
        let ret = self.fleet.wheel_find_ground(
            self.id,
            false,
            pos,
            HostNodeHandle::NULL,
            wheel_idx,
            self.catalog,
            self.startup,
            self.host,
        );
        let Some(cab) = self.fleet.get(self.id) else {
            return PlaceWheelProbeResult::default();
        };
        let w = &cab.wheels.wheels[wheel_idx];
        PlaceWheelProbeResult {
            ret,
            touching: w.touching,
            contact_point: w.point,
            contact_normal: w.normal,
            surface_grip_9840: cab.wheels.surface_grip_9840[wheel_idx],
        }
    }

    fn copy_wheel_contact(&mut self, dst_idx: usize, src_idx: usize, projected_point: Vec3) {
        if let Some(cab) = self.fleet.get_mut(self.id)
            && dst_idx < MAX_WHEELS
            && src_idx < MAX_WHEELS
        {
            cab.wheels.wheel_queries[dst_idx] = cab.wheels.wheel_queries[src_idx];
            cab.wheels.wheels[dst_idx] = cab.wheels.wheels[src_idx];
            cab.wheels.wheels[dst_idx].point = projected_point;
        }
    }
}

impl CabFleet {
    #[inline]
    pub(super) fn wheel_airborne_i16(airborne: &[u16; MAX_WHEELS]) -> [i16; MAX_WHEELS] {
        let mut out = [0_i16; MAX_WHEELS];
        for i in 0..MAX_WHEELS {
            out[i] = airborne[i] as i16;
        }
        out
    }

    /// `Car::WheelSpeed` (`vehicle_setup.cpp:52`).
    #[must_use]
    pub fn wheel_speed(&self, id: CabId, gear: i32) -> f32 {
        if gear == 1 {
            return 0.0;
        }
        let Some(cab) = self.get(id) else {
            return 0.0;
        };
        let rate = usize::try_from(gear)
            .ok()
            .and_then(|g| cab.drivetrain.cab_gear_ratios_7236.get(g).copied())
            .unwrap_or(0.0);
        let lifted = Self::wheel_airborne_i16(&cab.wheels.airborne_6564);
        car_wheel_speed(
            gear,
            rate,
            cab.wheels.wheel_count_3540,
            &cab.wheels.driving_7092,
            &lifted,
            cab.wheels.wheel_radius_7024,
            cab.pose.fwd_speed_3528,
            cab.drivetrain.torque_rpm_7304,
        )
    }

    /// `Car::TopSpeed` (`vehicle_setup.cpp:70`).
    #[must_use]
    pub fn top_speed(&self, id: CabId, gear: i32, catalog: &CarCatalog) -> f32 {
        let Some(cab) = self.get(id) else {
            return 0.0;
        };
        let Ok(tech_idx) = usize::try_from(cab.pose.car_type_2252) else {
            return 0.0;
        };
        catalog
            .top_speed_in_gear(tech_idx, gear, cab.pose.mass_9792)
            .map_or(0.0, |r| r.speed)
    }

    /// `Car::BestGear` (`vehicle_setup.cpp:75`).
    #[must_use]
    pub fn best_gear_now(&self, id: CabId, catalog: &CarCatalog) -> f32 {
        let Some(cab) = self.get(id) else {
            return 0.0;
        };
        let Ok(tech_idx) = usize::try_from(cab.pose.car_type_2252) else {
            return 0.0;
        };
        catalog
            .best_gear(tech_idx, cab.pose.mass_9792)
            .map_or(0.0, |r| r.speed)
    }

    /// `Car::DriveForce` (`vehicle_setup.cpp:82`).
    #[must_use]
    pub fn drive_force(&self, id: CabId) -> f64 {
        let Some(cab) = self.get(id) else {
            return 0.0;
        };
        let lifted = Self::wheel_airborne_i16(&cab.wheels.airborne_6564);
        car_drive_force(
            cab.wheels.wheel_count_3540,
            &cab.wheels.driving_7092,
            &lifted,
            &cab.wheels.normal_load_3360,
            &cab.wheels.surface_grip_9840,
        )
    }

    /// `Car_WheelForceIn` (`vehicle_setup.cpp:190`).
    #[must_use]
    pub fn wheel_force_in(&self, id: CabId, torque: f32, gear: i32, catalog: &CarCatalog) -> f64 {
        let Some(cab) = self.get(id) else {
            return 0.0;
        };
        let Ok(tech_idx) = usize::try_from(cab.pose.car_type_2252) else {
            return 0.0;
        };
        catalog.wheel_force(tech_idx, torque, gear).unwrap_or(0.0)
    }

    /// `Car_WheelForceNow` (`vehicle_setup.cpp:199`).
    #[must_use]
    pub fn wheel_force_now(&self, id: CabId, torque: f32, catalog: &CarCatalog) -> f64 {
        let Some(cab) = self.get(id) else {
            return 0.0;
        };
        self.wheel_force_in(id, torque, cab.drivetrain.gear_7196, catalog)
    }

    /// `Car_TorqueAt` (`vehicle_setup.cpp:404`).
    #[must_use]
    pub fn torque_at(&self, id: CabId, rpm: f32) -> f64 {
        let Some(cab) = self.get(id) else {
            return 0.0;
        };
        let scale = cab.wear.ramps[5].value() as f32;
        let max_torque = cab.wear.ramps[0].value() as f32;
        drivetrain::engine_torque(rpm, cab.drivetrain.torque_rpm_7304, max_torque, scale)
    }

    /// `Car_TorqueNow` (`vehicle_setup.cpp:411`).
    #[must_use]
    pub fn torque_now(&self, id: CabId) -> f64 {
        let Some(cab) = self.get(id) else {
            return 0.0;
        };
        self.torque_at(id, cab.drivetrain.rpm_7300)
    }

    /// `Car_EngineBrakeTorque` (`vehicle_setup.cpp:276`).
    #[must_use]
    pub fn engine_brake_torque(&self, id: CabId, speed: f32) -> f64 {
        let Some(cab) = self.get(id) else {
            return 0.0;
        };
        if cab.drivetrain.brake_flag_7208 == 1 {
            return 0.0;
        }
        let ramp6 = cab.wear.ramps[6].value() as f32;
        car_engine_brake_torque(
            cab.drivetrain.brake_flag_7208,
            speed,
            cab.drivetrain.engine_brake_7308,
            ramp6,
            cab.engine.brake_10716,
        )
    }

    /// `Car_TorqueRatio` (`vehicle_setup.cpp:416`).
    #[must_use]
    pub fn torque_ratio(&self, id: CabId, rpm: f32) -> f64 {
        let t = self.torque_at(id, rpm) as f32;
        let u = self.engine_brake_torque(id, rpm);
        -(u / (f64::from(t) - u))
    }

    /// `Car_TorqueThrottle` (`vehicle_setup.cpp:423`).
    #[must_use]
    pub fn torque_throttle(&self, id: CabId, rpm: f32, throttle: f32) -> f64 {
        let t = self.torque_at(id, rpm) as f32;
        let u = self.engine_brake_torque(id, rpm) as f32;
        drivetrain::throttle_torque(t, u, throttle)
    }

    /// `Car_CalcThrottleCap` (`vehicle_setup.cpp:1487`).
    #[must_use]
    pub fn calc_throttle_cap(&self, id: CabId, catalog: &CarCatalog) -> f64 {
        let Some(cab) = self.get(id) else {
            return 1.0;
        };
        if cab.drivetrain.gear_7196 == 1 || cab.drivetrain.rpm_7300 < 1.0 {
            return 1.0;
        }
        let rpm = cab.drivetrain.rpm_7300;
        let t_engine = self.torque_now(id);
        let t_brake = self.engine_brake_torque(id, rpm);
        let f_engine = self.wheel_force_now(id, t_engine as f32, catalog);
        let f_brake = self.wheel_force_now(id, t_brake as f32, catalog);
        let f_drive = self.drive_force(id);
        car_calc_throttle_cap(cab.drivetrain.gear_7196, rpm, f_engine, f_brake, f_drive)
    }

    /// `Car_SetAuto` (`vehicle_setup.cpp:211`).
    pub fn set_auto_gearbox(&mut self, id: CabId, auto_mode: i32) {
        if let Some(cab) = self.get_mut(id) {
            cab.drivetrain.auto_gearbox_7188 = i32::from(auto_mode == 1);
        }
    }

    /// `Car_StartEngine` (`vehicle_setup.cpp:441`).
    pub fn start_engine<H: SceneHost>(
        &mut self,
        id: CabId,
        histories: &mut HistoryRegistry,
        host: &mut H,
    ) {
        let gt = host.game_time() as f32;
        let mv_time = host.main_view_time();
        let Some((hist_rpm, v)) = self.get_mut(id).map(|cab| {
            cab.drivetrain.gear_7196 = 1;
            cab.drivetrain.shifting_7204 = 0;
            cab.drivetrain.start_time_7228 = gt;
            let d =
                f64::from(cab.engine.throttle_10712) * f64::from(cab.drivetrain.torque_rpm_7304);
            let v = (d + d) as f32;
            cab.drivetrain.rpm_7300 = v;
            (cab.drivetrain.hist_rpm, v)
        }) else {
            return;
        };
        if let Err(msg) = histories.record(hist_rpm, mv_time, v.to_bits(), "StartEngine", || {
            (host.main_view_dt(), host.game_time())
        }) {
            host.on_fatal(&msg);
        }
        let filtered = histories.filter_value(hist_rpm, mv_time);
        if let Some(cab) = self.get_mut(id) {
            cab.drivetrain.rpm_7300 = filtered;
        }
    }

    /// `Car_UpdateTach` (`vehicle_setup.cpp:308`).
    pub fn update_tach<H: SceneHost>(
        &mut self,
        id: CabId,
        rpm: f32,
        histories: &mut HistoryRegistry,
        host: &mut H,
    ) {
        let Some((res, hist_rpm)) = self.get_mut(id).map(|cab| {
            let res = car_tach_target(
                cab.wheels.wheel_count_3540,
                cab.drivetrain.gear_7196,
                rpm,
                cab.engine.throttle_10712,
                cab.drivetrain.torque_rpm_7304,
                &cab.wheels.driving_7092,
                &cab.wheels.airborne_6564,
                &cab.wheels.locked_6612,
                &cab.wheels.surface_grip_9840,
            );
            cab.drivetrain.slip_scale_7352 = res.slip_scale;
            (res, cab.drivetrain.hist_rpm)
        }) else {
            return;
        };
        let mv_time = host.main_view_time();
        if let Err(msg) = histories.record(
            hist_rpm,
            mv_time,
            res.target_rpm.to_bits(),
            "EngineTach",
            || (host.main_view_dt(), host.game_time()),
        ) {
            host.on_fatal(&msg);
        }
        let filtered = histories.filter_value(hist_rpm, mv_time);
        if let Some(cab) = self.get_mut(id) {
            cab.drivetrain.rpm_7300 = filtered;
        }
    }

    /// `Car_DriveStep` (`vehicle_setup.cpp:1537`).
    pub fn car_drive_step<H: SceneHost>(
        &mut self,
        id: CabId,
        catalog: &CarCatalog,
        histories: &mut HistoryRegistry,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        let game_time = host.game_time();
        let frame_dt = host.frame_time();
        let g_gb674410 = self.globals.gb674410;
        let g_gb67440c = self.globals.gb67440c;
        let g_gb696c4c = startup_asts(startup);

        let Some((inp, mut st, hist_force, hist_rpm)) = self.get(id).and_then(|cab| {
            let rec = car_type_record(catalog, cab.pose.car_type_2252)?;
            let inp = CarDriveStepInput {
                spec: rec.drivetrain_spec(),
                game_time,
                frame_dt,
                g_gb674410,
                g_gb67440c,
                g_gb696c4c,
                axis_z: AXIS_Z,
                mat16: cab.pose.mat16,
                wheel_count: cab.wheels.wheel_count_3540,
                wheel_radius_7024: cab.wheels.wheel_radius_7024,
                fwd_speed_3528: cab.pose.fwd_speed_3528,
                proj_speed_3524: cab.pose.proj_speed_3524,
                torque_rpm_7304: cab.drivetrain.torque_rpm_7304,
                engine_brake_7308: cab.drivetrain.engine_brake_7308,
                gear_max_7192: cab.drivetrain.gear_max_7192,
                auto_gearbox_7188: cab.drivetrain.auto_gearbox_7188,
                shift_time_manual_7216: cab.drivetrain.shift_times_7216[0],
                shift_time_auto_7220: cab.drivetrain.shift_times_7216[1],
                shift_time_neutral_7224: cab.drivetrain.shift_times_7216[2],
                stall_delay_7232: cab.drivetrain.stall_delay_7232,
                fuel_15316: cab.drivetrain.fuel_15316,
                engine_on_10100: cab.engine.engine_on_10100,
                fuel_drain_on_10080: cab.engine.fuel_drain_on_10080,
                auto_throttle_cap_10068: cab.engine.auto_throttle_cap_10068,
                is_player_10048: cab.engine.is_player_10048,
                mode_byte_9984: cab.engine.b9984,
                key_hold_9985: cab.engine.key_hold_9985,
                auto_pedal_9988: cab.engine.auto_pedal_9988,
                manual_throttle_9996: cab.engine.manual_throttle_9996,
                pedal_brake_10000: cab.engine.pedal_brake_10000,
                manual_gas_10004: cab.engine.manual_gas_10004,
                brake_key_10006: cab.engine.brake_key_10006,
                rev_state_10008: cab.engine.rev_state_10008,
                cab_gear_ratios_7236: cab.drivetrain.cab_gear_ratios_7236,
                driving_7092: cab.wheels.driving_7092,
                airborne_6564: Self::wheel_airborne_i16(&cab.wheels.airborne_6564),
                locked_6612: cab.wheels.locked_6612,
                normal_load_3360: cab.wheels.normal_load_3360,
                surface_grip_9840: cab.wheels.surface_grip_9840,
                body_contacts_6212_01: [
                    cab.wheels.body_contacts_6212[0],
                    cab.wheels.body_contacts_6212[1],
                ],
                wheel_radii_7028_01: [
                    cab.wheels.wheel_radii_7028[0],
                    cab.wheels.wheel_radii_7028[1],
                ],
                ramp0: cab.wear.ramps[0],
                ramp4: cab.wear.ramps[4],
                ramp5: cab.wear.ramps[5],
                ramp6: cab.wear.ramps[6],
            };
            let st = CarDriveStepState {
                brake_10716: cab.engine.brake_10716,
                throttle_10712: cab.engine.throttle_10712,
                gear_7196: cab.drivetrain.gear_7196,
                target_gear_7200: cab.drivetrain.target_gear_7200,
                shifting_7204: cab.drivetrain.shifting_7204,
                brake_flag_7208: cab.drivetrain.brake_flag_7208,
                shift_start_7212: cab.drivetrain.shift_start_7212,
                start_time_7228: cab.drivetrain.start_time_7228,
                rpm_7300: cab.drivetrain.rpm_7300,
                shift_rpm_7312: cab.drivetrain.shift_rpm_7312,
                drive_force_7316: cab.drivetrain.drive_force_7316,
                slip_scale_7352: cab.drivetrain.slip_scale_7352,
                brake_time_6108: cab.drivetrain.brake_time_6108,
                throttle_time_6104: cab.drivetrain.throttle_time_6104,
                clutch_state_6948: cab.drivetrain.clutch_state_6948,
                starter_time_6952: cab.drivetrain.starter_time_6952,
                slip_time_6956: cab.drivetrain.slip_time_6956,
                gear_req_10054: cab.engine.gear_req_10054,
                starter_req_10108: cab.engine.starter_req_10108,
                launch_flag_13516: cab.snap.launch_flag_13516,
                shift_out_15412: cab.snap.shift_out_15412,
                no_fuel_15484: cab.drivetrain.no_fuel_15484,
                fuel_val_15476: cab.drivetrain.fuel_val_15476,
                saved_target_15332: cab.snap.saved_target_15332,
                saved_shift_start_15376: cab.snap.saved_shift_start_15376,
                saved_start_time_15380: cab.snap.saved_start_time_15380,
                skid_flag_15384: cab.snap.skid_flag_15384,
                skid_pts_15388: cab.snap.skid_pts_15388,
                ramp1: cab.wear.ramps[1],
            };
            Some((inp, st, cab.drivetrain.hist_force, cab.drivetrain.hist_rpm))
        }) else {
            return;
        };

        let mut bridge = CabDriveHistoryBridge {
            hist_force,
            hist_rpm,
            histories,
            host,
        };
        car_drive_step(&inp, &mut st, &mut bridge);

        if let Some(cab) = self.get_mut(id) {
            cab.engine.brake_10716 = st.brake_10716;
            cab.engine.throttle_10712 = st.throttle_10712;
            cab.drivetrain.gear_7196 = st.gear_7196;
            cab.drivetrain.target_gear_7200 = st.target_gear_7200;
            cab.drivetrain.shifting_7204 = st.shifting_7204;
            cab.drivetrain.brake_flag_7208 = st.brake_flag_7208;
            cab.drivetrain.shift_start_7212 = st.shift_start_7212;
            cab.drivetrain.start_time_7228 = st.start_time_7228;
            cab.drivetrain.rpm_7300 = st.rpm_7300;
            cab.drivetrain.shift_rpm_7312 = st.shift_rpm_7312;
            cab.drivetrain.drive_force_7316 = st.drive_force_7316;
            cab.drivetrain.slip_scale_7352 = st.slip_scale_7352;
            cab.drivetrain.brake_time_6108 = st.brake_time_6108;
            cab.drivetrain.throttle_time_6104 = st.throttle_time_6104;
            cab.drivetrain.clutch_state_6948 = st.clutch_state_6948;
            cab.drivetrain.starter_time_6952 = st.starter_time_6952;
            cab.drivetrain.slip_time_6956 = st.slip_time_6956;
            cab.engine.gear_req_10054 = st.gear_req_10054;
            cab.engine.starter_req_10108 = st.starter_req_10108;
            cab.snap.launch_flag_13516 = st.launch_flag_13516;
            cab.snap.shift_out_15412 = st.shift_out_15412;
            cab.drivetrain.no_fuel_15484 = st.no_fuel_15484;
            cab.drivetrain.fuel_val_15476 = st.fuel_val_15476;
            cab.snap.saved_target_15332 = st.saved_target_15332;
            cab.snap.saved_shift_start_15376 = st.saved_shift_start_15376;
            cab.snap.saved_start_time_15380 = st.saved_start_time_15380;
            cab.snap.skid_flag_15384 = st.skid_flag_15384;
            cab.snap.skid_pts_15388 = st.skid_pts_15388;
            cab.wear.ramps[1] = st.ramp1;
        }
    }

    // --- 27-slot wear settings & damage ---

    /// `Car::SetSettings` (`vehicle_setup.cpp:103`).
    pub fn set_settings(&mut self, id: CabId, vals: &[f32; WEAR_RAMP_COUNT]) -> usize {
        for (i, &v) in vals.iter().enumerate() {
            self.set_setting(id, i, v);
        }
        WEAR_RAMP_COUNT
    }

    /// `Car::GetSettings` (`vehicle_setup.cpp:110`): returns normalized `frac` for each of the 27 slots.
    #[must_use]
    pub fn get_settings(&self, id: CabId) -> [f32; WEAR_RAMP_COUNT] {
        let mut out = [0.0_f32; WEAR_RAMP_COUNT];
        let Some(cab) = self.get(id) else {
            return out;
        };
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = cab.wear.wear_ramps[i].frac;
        }
        out
    }

    /// `Car::SetSetting` (`vehicle_setup.cpp:117`).
    pub fn set_setting(&mut self, id: CabId, idx: usize, v: f32) {
        if idx >= WEAR_RAMP_COUNT {
            return;
        }
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        let enabled = cab.engine.wear_enabled_10058 != 0;
        openkor_physics::vehicle_setup::wear_ramp_set(&mut cab.wear.wear_ramps[idx], enabled, v);
    }

    /// `Car::SetSettingRaw` (`vehicle_setup.cpp:127`).
    pub fn set_setting_raw(&mut self, id: CabId, idx: usize, x: i32) {
        if idx >= WEAR_RAMP_COUNT {
            return;
        }
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        let enabled = cab.engine.wear_enabled_10058 != 0;
        openkor_physics::vehicle_setup::wear_ramp_set_raw(
            &mut cab.wear.wear_ramps[idx],
            enabled,
            x,
        );
    }

    /// `Car::StepSetting` (`vehicle_setup.cpp:138`).
    pub fn step_setting(&mut self, id: CabId, idx: usize) {
        if idx >= WEAR_RAMP_COUNT {
            return;
        }
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        let enabled = cab.engine.wear_enabled_10058 != 0;
        openkor_physics::vehicle_setup::wear_ramp_step(&mut cab.wear.wear_ramps[idx], enabled);
    }

    /// `Car_ClearSettings` (`vehicle_setup.cpp:160`).
    #[must_use]
    pub const fn clear_settings() -> [f32; WEAR_RAMP_COUNT] {
        [0.0; WEAR_RAMP_COUNT]
    }

    /// `Car_ResetSettings35` (`vehicle_setup.cpp:385`): 27 zeros, 1 zero odometer, 7 ones.
    #[must_use]
    pub fn reset_settings_35() -> [f32; 35] {
        let mut out = [0.0_f32; 35];
        for slot in out.iter_mut().skip(28) {
            *slot = 1.0;
        }
        out
    }

    /// `Car_ReadSettings35` (`vehicle_setup.cpp:430`): 27 wear fractions + odometer + 7 ramp positions.
    #[must_use]
    pub fn read_settings_35(&self, id: CabId) -> [f32; 35] {
        let mut out = [0.0_f32; 35];
        let Some(cab) = self.get(id) else {
            return out;
        };
        for i in 0..WEAR_RAMP_COUNT {
            out[i] = cab.wear.wear_ramps[i].frac;
        }
        out[27] = cab.pose.odometer_3808 as f32;
        for k in 0..CONTROL_RAMP_COUNT {
            out[28 + k] = cab.wear.ramps[k].position();
        }
        out
    }

    /// `Cab_ReadSettings` (`vehicle.cpp:12972`): restores 27 wear fractions via `set_settings`,
    /// `odometer_3808`, and all 7 control ramp positions (`ramps[0..7]`), returning `35`.
    pub fn write_settings_35(&mut self, id: CabId, vals: &[f32; 35]) -> usize {
        let mut wear = [0.0_f32; WEAR_RAMP_COUNT];
        wear.copy_from_slice(&vals[0..WEAR_RAMP_COUNT]);
        let mut k = self.set_settings(id, &wear);
        if let Some(cab) = self.get_mut(id) {
            cab.pose.odometer_3808 = f64::from(vals[k]);
            k += 1;
            for ramp in cab.wear.ramps.iter_mut().take(CONTROL_RAMP_COUNT) {
                ramp.set_position(vals[k]);
                k += 1;
            }
        }
        k
    }

    /// `Car_MinWearFactor` (`vehicle_setup.cpp:293`).
    #[must_use]
    pub fn min_wear_factor(&self, id: CabId) -> f64 {
        let Some(cab) = self.get(id) else {
            return 1.0;
        };
        car_min_wear_factor(
            cab.wheels.wheel_count_3540,
            &cab.wear.wear_ramps,
            &cab.wheels.steered_7124,
        )
    }

    /// `Control_Move` (`vehicle_setup.cpp:686`).
    pub fn control_move(&mut self, id: CabId, k: usize, amount: &mut f32, speed: f32) -> i32 {
        if k >= WEAR_RAMP_COUNT {
            return 0;
        }
        let Some(cab) = self.get_mut(id) else {
            return 0;
        };
        control_move(&mut cab.wear.wear_ramps[k], k, amount, speed)
    }

    /// `Wheel_StepLevel` (`vehicle_setup.cpp:330`).
    pub fn wheel_step_level(&mut self, id: CabId, idx: usize, amount: &mut f32, rate: f32) -> i32 {
        if idx >= WEAR_RAMP_COUNT {
            return 0;
        }
        let Some(cab) = self.get_mut(id) else {
            return 0;
        };
        wheel_step_level(&mut cab.wear.wear_ramps[idx], amount, rate)
    }

    /// `Wheel_AdvanceRamps` (`vehicle_setup.cpp:284`).
    pub fn wheel_advance_ramps(&mut self, id: CabId, wheel_idx: usize, dt: f32) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        wheel_advance_ramps(&mut cab.wear.wear_ramps, wheel_idx, dt);
    }

    /// `Car_CheckDamage` (`vehicle_setup.cpp:344`).
    pub fn check_damage<H: SceneHost>(
        &mut self,
        id: CabId,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        let n = cab.wheels.wheel_count_3540;
        let nc = clamp_wheels(n);
        let mut wear_wheel_level = [0_i32; MAX_WHEELS];
        let mut wear_wheel_max = [0_i32; MAX_WHEELS];
        let mut wear_drive_level = [0_i32; MAX_WHEELS];
        let mut radius_a_bits = [0_u32; MAX_WHEELS];
        let mut radius_b_bits = [0_u32; MAX_WHEELS];
        for k in 0..nc {
            wear_wheel_level[k] = cab.wear.wear_ramps[3 + k].level;
            wear_wheel_max[k] = cab.wear.wear_ramps[3 + k].max_level;
            wear_drive_level[k] = cab.wear.wear_ramps[19 + k].level;
            radius_a_bits[k] = cab.wheels.base_wheel_radii_7520[k].to_bits();
            radius_b_bits[k] = cab.wheels.base_flat_radii_7552[k].to_bits();
        }
        let inp = CarCheckDamageInput {
            wheel_count: n,
            wear_wheel_level,
            wear_wheel_max,
            wear_drive_level,
            wheel_angle: cab.wheels.wheel_angle_3740,
            radius_a_bits,
            radius_b_bits,
            drive_share_base: cab.wheels.base_drive_load_7812,
            ramp3_val: if nc > 0 {
                cab.wear.ramps[3].value()
            } else {
                0.0
            },
            gearbox_wear_level: cab.wear.wear_ramps[1].level,
            base_gear_max: cab.drivetrain.base_gear_max_7684,
            shift_time_bits: [
                cab.drivetrain.base_shift_times_7708[0].to_bits(),
                cab.drivetrain.base_shift_times_7708[1].to_bits(),
                cab.drivetrain.base_shift_times_7708[2].to_bits(),
            ],
        };
        match car_check_damage(&inp, &startup.sin_table_360) {
            Ok(out) => {
                for k in 0..nc {
                    cab.wheels.wheel_radii_7028[k] = f32::from_bits(out.wheel_radius_bits[k]);
                    cab.wheels.drive_load_7320[k] = out.drive_shares[k];
                }
                cab.drivetrain.gear_max_7192 = out.gear_max;
                cab.drivetrain.shift_times_7216[0] = f32::from_bits(out.shift_time_bits[0]);
                cab.drivetrain.shift_times_7216[1] = f32::from_bits(out.shift_time_bits[1]);
                cab.drivetrain.shift_times_7216[2] = f32::from_bits(out.shift_time_bits[2]);
            }
            Err(bad_angle) => {
                host.on_fatal(&format!(
                    "Angle_F2Pi out of range in _Car_V::check_damage: {bad_angle}"
                ));
            }
        }
    }

    /// `Cab_Hit` (`vehicle_setup.cpp:749`).
    pub fn cab_hit<H: SceneHost>(
        &mut self,
        id: CabId,
        point: Vec3,
        normal: Vec3,
        force: f32,
        catalog: &CarCatalog,
        host: &mut H,
    ) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        let type_wheel_count =
            car_type_record(catalog, cab.pose.car_type_2252).map_or(0, |r| r.wheel_count_2144);
        let inp = CabHitInput {
            enabled_10058: cab.engine.wear_enabled_10058 != 0,
            is_player_10048: cab.engine.is_player_10048 != 0,
            type_wheel_count,
            point,
            normal,
            force,
            mat16: cab.pose.mat16,
            gravity_dir: AXIS_Z,
            hubs_7356: cab.wheels.hubs_7356,
        };
        cab_hit(
            &inp,
            &mut cab.wear.wear_ramps,
            &mut cab.wear.ramps[0],
            &mut || host.rng_i32(),
        );
    }

    // --- Wheel contacts, water, ground probes, surface, drag, slide move ---

    /// `Car_AxleFlat` (`vehicle_setup.cpp:665`).
    #[must_use]
    pub fn car_axle_flat(&self, id: CabId, k: u32) -> i32 {
        let Some(cab) = self.get(id) else {
            return 0;
        };
        if cab.wheels.wheel_count_3540 < 4 {
            return 1;
        }
        if k > 3 {
            return 0;
        }
        let touching = [
            cab.wheels.wheels[0].touching,
            cab.wheels.wheels[1].touching,
            cab.wheels.wheels[2].touching,
            cab.wheels.wheels[3].touching,
        ];
        let points = [
            cab.wheels.wheels[0].point,
            cab.wheels.wheels[1].point,
            cab.wheels.wheels[2].point,
            cab.wheels.wheels[3].point,
        ];
        let normals = [
            cab.wheels.wheels[0].normal,
            cab.wheels.wheels[1].normal,
            cab.wheels.wheels[2].normal,
            cab.wheels.wheels[3].normal,
        ];
        car_axle_flat(
            cab.wheels.wheel_count_3540,
            k,
            &touching,
            &points,
            &normals,
            cab.pose.axle_tols_8036[k as usize],
            self.globals.axle_tol_scale,
        )
    }

    /// `Car::FindParts` (`vehicle_setup.cpp:148`).
    pub fn find_parts(&mut self, id: CabId) -> i32 {
        let mut flats = [0_i32; 4];
        for (i, slot) in flats.iter_mut().enumerate() {
            *slot = self.car_axle_flat(id, i as u32);
        }
        let Some(cab) = self.get_mut(id) else {
            return 0;
        };
        cab.wheels.axle_flat_2236 = flats;
        let all = i32::from(flats[0] != 0 && flats[1] != 0 && flats[2] != 0 && flats[3] != 0);
        cab.wheels.axle_flat_all_2232 = all;
        all
    }

    /// `Car_WheelContact` (`vehicle_setup.cpp:564`).
    #[must_use]
    pub fn car_wheel_contact(&self, id: CabId, out: &mut SceneQueryHit) -> bool {
        let Some(cab) = self.get(id) else {
            return false;
        };
        let nc = clamp_wheels(cab.wheels.wheel_count_3540);
        let mut samples = [WheelContactSample::default(); MAX_WHEELS];
        for (i, sample) in samples.iter_mut().enumerate().take(nc) {
            let w = &cab.wheels.wheels[i];
            *sample = WheelContactSample {
                enabled: cab.wheels.brake_enabled_7156[i] != 0,
                touching: w.touching != 0,
                point: arr3(w.point),
                normal: arr3(w.normal),
                query_has_material: w.query.has_material(),
                query_start_pos: arr3(w.query.start_pos),
                query_dir: arr3(w.query.dir),
            };
        }
        let Some(agg) = wheel_contact_aggregate(
            cab.wheels.wheel_count_3540,
            &samples,
            arr3(out.start_pos),
            arr3(out.dir),
        ) else {
            return false;
        };
        if agg.copy_first_query {
            *out = cab.wheels.wheels[agg.first_wheel_idx].query;
        } else {
            out.query_radius = 0.0;
            out.rel_mat = Mat3x4::IDENTITY;
            out.material = None;
            out.hit_mover = None;
            out.raw_flags = 0;
        }
        out.point = v3(agg.hit_point);
        out.normal = v3(agg.hit_normal);
        true
    }

    /// `Body_GroundNormal` (`vehicle_setup.cpp:1024`).
    pub fn body_ground_normal(&mut self, id: CabId, need: i32) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        let touching = [
            cab.wheels.wheels[0].touching,
            cab.wheels.wheels[1].touching,
            cab.wheels.wheels[2].touching,
            cab.wheels.wheels[3].touching,
        ];
        let points = [
            cab.wheels.wheels[0].point,
            cab.wheels.wheels[1].point,
            cab.wheels.wheels[2].point,
            cab.wheels.wheels[3].point,
        ];
        cab.pose.ground_normal_208 = body_ground_normal(
            cab.wheels.wheel_count_3540,
            cab.wheels.air_flags_6580[5],
            cab.wheels.max_comp_3640,
            cab.wheels.axle_flat_all_2232,
            need,
            cab.pose.mean_normal_196,
            &touching,
            &points,
        );
    }

    /// `Body_InWater` (`vehicle_setup.cpp:707`).
    pub fn body_in_water(&mut self, id: CabId) {
        let spring_scale = self.globals.spring_scale;
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        let nc = clamp_wheels(cab.wheels.wheel_count_3540);
        let has_water_contact = cab.wheels.wheels[..nc]
            .iter()
            .any(|w| is_water_material(w.query.material));
        let out = body_in_water(&BodyInWaterInput {
            has_water_contact,
            is_player_cab: cab.engine.is_player_10048 == 1,
            body_mat: cab.pose.mat16,
            hub0: cab.wheels.hubs_7356[0],
            hub2: cab.wheels.hubs_7356[2],
            spring_len0: cab.wheels.spring_max_8092[0],
            wheel_radius: cab.wheels.wheel_radius_7024,
            gravity_dir: AXIS_Z,
            gravity_scale: spring_scale,
            vel: cab.pose.vel_64,
            spin: cab.pose.body_spin_88,
            speed_sq: cab.pose.speed_3520,
            damp_vel: cab.pose.damp_vel_3320,
            damp_spin: cab.pose.damp_spin_3324,
        });
        cab.pose.gravity_3392 = out.buoyancy;
        cab.snap.saved_gravity_13072 = out.buoyancy;
        cab.pose.water_damp_3216 = out.vel_damp;
        cab.pose.water_spin_damp_3288 = out.spin_damp;
        cab.snap.water_depth_15432 = out.depth_abs;
        cab.snap.in_water_15436 = i32::from(out.in_water);
        if out.set_deep_cab {
            cab.snap.tipped_13124 = 1;
        }
    }

    /// `Vehicle_RayTest` (`vehicle_setup.cpp:241`).
    ///
    /// Returns `(is_clear, resolved_room)` matching retail `0` = hit (updates `*p`), `1` = clear.
    pub fn vehicle_ray_test<H: SceneHost>(
        &mut self,
        id: CabId,
        p: &mut Vec3,
        host: &mut H,
    ) -> (bool, HostNodeHandle) {
        let Some((scene, prev_pos)) = self.get(id).map(|cab| {
            let v2292 = Vec3::new(
                cab.pose.mat2256.m[9],
                cab.pose.mat2256.m[10],
                cab.pose.mat2256.m[11],
            );
            (cab.pose.room6672, v2292)
        }) else {
            return (true, HostNodeHandle::NULL);
        };
        if scene.is_null() {
            return (true, HostNodeHandle::NULL);
        }
        let Some(hit) = host.query_scene(
            SceneQueryKind::VehicleRayTest,
            None,
            scene,
            prev_pos,
            *p,
            0.0,
        ) else {
            return (true, scene);
        };
        let two = (hit.raw_flags & 2) != 0;
        let mut other = hit.hit_node;
        if two && other.is_null() {
            if let Some(cab) = self.get_mut(id) {
                cab.snap.room_replaced_15444 = 1;
            }
            other = scene;
        }
        let resolved = if two { other } else { scene };
        if (hit.raw_flags & 1) != 0 {
            *p = hit.point;
            (false, resolved)
        } else {
            (true, resolved)
        }
    }

    /// `Wheel_Surface` (`vehicle_setup.cpp:912`).
    pub fn wheel_surface<H: SceneHost>(
        &mut self,
        id: CabId,
        query: &SceneQueryHit,
        wheel_idx: usize,
        startup: &StartupRuntime,
        host: &mut H,
    ) -> i32 {
        if wheel_idx >= MAX_WHEELS {
            return 0;
        }
        // Zero per-wheel outputs BEFORE checking `material.is_none()` (retail parity).
        let Some((globals, cab)) = self.get_mut_with_globals(id) else {
            return 0;
        };
        cab.wheels.drag_vec_3848[wheel_idx] = Vec3::ZERO;
        cab.wheels.drag_scalar_3816[wheel_idx] = 0.0;
        cab.wheels.arm_drop_3944[wheel_idx] = 0.0;
        cab.wheels.slip_mark_13520[wheel_idx] = 0;

        let Some(mat) = query.material else {
            return 0;
        };
        let mat0 = mat.kind0;
        let mat1 = mat.kind1;
        let mut kind = mat1;

        if cab.wheels.prev_wheels[wheel_idx].touching != 0 {
            let p = arr3(cab.wheels.prev_wheels[wheel_idx].point);
            let q = arr3(query.point);
            let patch_count = cab
                .engine
                .patch_count_10704
                .clamp(0, PATCH_QUAD_COUNT as i32) as usize;
            for patch in cab.engine.patch_quads_10496.iter().take(patch_count) {
                let quad = [
                    arr3(patch[0]),
                    arr3(patch[1]),
                    arr3(patch[2]),
                    arr3(patch[3]),
                ];
                if patch_segment_hits(quad, p, q) {
                    kind = 13;
                }
            }
        }

        let mut tbl_rough_a = 0.0_f32;
        let mut tbl_rough_b = 0.0_f32;
        let mut tbl_grip = 0.0_f32;
        let weather_wet = globals.weather_wet;
        if mat0 == 1 && kind > 0 && kind <= 13 {
            // Bounds-checked lookup by ORIGINAL `mat1` (matching retail `(&g_ws697688)[mat1]` etc.).
            if let Ok(m1_idx) = usize::try_from(mat1) {
                if m1_idx < 14 {
                    tbl_rough_a = f32::from_bits(globals.tuning_26[m1_idx]);
                    tbl_rough_b = f32::from_bits(globals.tuning_26[14 + m1_idx]);
                }
                let row = weather_wet + cab.wear.ramps[2].range * 2;
                if let Ok(row_idx) = usize::try_from(row) {
                    let grip_idx = m1_idx + 14 * row_idx;
                    if grip_idx < globals.tuning_78.len() {
                        tbl_grip = f32::from_bits(globals.tuning_78[grip_idx]);
                    }
                }
            }
        }

        let camera_pos = if mat0 == 1
            && mat1 == 8
            && cab.wheels.airborne_6564[wheel_idx] == 0
            && cab.engine.is_player_10048 == 0
        {
            let cam = host.camera_matrix();
            Vec3::new(cam.m[9], cam.m[10], cam.m[11])
        } else {
            Vec3::ZERO
        };

        let inp = WheelSurfaceInput {
            mat_kind0: mat0,
            mat_kind: mat1,
            effective_kind: kind,
            mat_param_count: mat.param_count,
            mat_params_bits: mat.params_bits,
            weather_wet_69784c: weather_wet,
            global_grip_696bdc: startup_global_grip(startup),
            tbl_rough_b,
            tbl_rough_a,
            tbl_grip,
            frame_dt: host.frame_time() as f32,
            speed_6500: cab.wheels.speed_6500[wheel_idx],
            slip_cos_6780: cab.wheels.slip_cos_6780[wheel_idx],
            slip_sin_6748: cab.wheels.slip_sin_6748[wheel_idx],
            slip_angle_6704: cab.wheels.slip_angle_6704[wheel_idx],
            wheel_slip_6596: cab.wheels.wheel_slip_6596[wheel_idx],
            locked_6612: cab.wheels.locked_6612[wheel_idx],
            airborne_6564: cab.wheels.airborne_6564[wheel_idx] != 0,
            is_player_10048: cab.engine.is_player_10048 != 0,
            game_mode_10092: cab.engine.game_mode_10092,
            spring_len_8092: cab.wheels.spring_max_8092[wheel_idx],
            shake_3644: cab.wheels.shake_3644[wheel_idx],
            shake_vel_3676: cab.wheels.shake_vel_3676[wheel_idx],
            ramp2: cab.wear.ramps[2],
            cab_pos_52: Vec3::new(
                cab.pose.mat16.m[9],
                cab.pose.mat16.m[10],
                cab.pose.mat16.m[11],
            ),
            camera_pos,
            hit_point: query.point,
            hit_normal: query.normal,
            mass_9792: cab.pose.mass_9792,
            inv_frame_2304: cab.pose.mat2304,
        };
        let out = wheel_surface(&inp, &mut || host.rng_i32());

        cab.wheels.surface_grip_9840[wheel_idx] = out.grip_9840;
        cab.wheels.rough_load_9872[wheel_idx] = out.rough_9872;
        cab.wheels.slip_mark_13520[wheel_idx] = out.slip_mark_13520;
        cab.wheels.shake_3644[wheel_idx] = out.shake_3644;
        cab.wheels.shake_vel_3676[wheel_idx] = out.shake_vel_3676;
        cab.wheels.wheel_loads_15248[wheel_idx] = out.shake_3644;
        if out.gravel_hit {
            cab.snap.gravel_hit_15448 = out.gravel_flag_15448;
            cab.snap.gravel_impulse_15452 = out.gravel_impulse_15452;
            cab.snap.gravel_point_15464 = out.gravel_point_15464;
            let pt = out.contact_body_pt;
            let f_div_dt = out.contact_force_div_dt;
            let _ = self.engine_add_contact(id, pt, f_div_dt, Vec3::ZERO);
        }
        out.kind_ret
    }

    /// `Wheel_RollDrag` (`vehicle_setup.cpp:1437`).
    pub fn wheel_roll_drag<H: SceneHost>(
        &mut self,
        id: CabId,
        query: &SceneQueryHit,
        wheel_idx: usize,
        surface_kind: i32,
        host: &mut H,
    ) {
        if wheel_idx >= MAX_WHEELS {
            return;
        }
        let puncture_scale = self.globals.puncture_scale;
        let frame_dt = host.frame_time();
        let game_time = host.game_time();
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        let water_z = material_water_height(query.material);
        let inp = WheelRollDragInput {
            has_material: query.material.is_some(),
            surface_kind,
            mat_kind: query.material.map_or(0, |m| m.kind1),
            has_water_height: water_z.is_some(),
            water_surface_z: water_z.unwrap_or(0.0),
            hit_z: query.point.z,
            airborne: cab.wheels.airborne_6564[wheel_idx] != 0,
            speed_limit: cab.wheels.speed_6500[wheel_idx],
            spin_t: cab.wheels.slope_speed_6532[wheel_idx],
            load: cab.wheels.rough_load_9872[wheel_idx],
            grip: cab.wheels.normal_load_3360[wheel_idx],
            surface_grip: cab.wheels.surface_grip_9840[wheel_idx],
            mass: cab.pose.mass_9792,
            water_drag_coeff: cab.snap.water_drag_coeff_13492,
            frame_dt,
            game_time,
            puncture_scale,
            wheel_punctured: cab.wheels.punctured_9920[wheel_idx] != 0,
            wear_level: cab.wear.wear_ramps[3 + wheel_idx].level,
            wear_max_level: cab.wear.wear_ramps[3 + wheel_idx].max_level,
            wear_frac: cab.wear.wear_ramps[3 + wheel_idx].frac,
            spring_len: cab.wheels.wheel_radii_7028[wheel_idx],
            wheel_dir: cab.wheels.contact_dir_6404[wheel_idx],
        };
        let out = wheel_roll_drag(&inp);
        cab.wheels.drag_scalar_3816[wheel_idx] = out.drag_scalar;
        cab.wheels.drag_vec_3848[wheel_idx] = out.drag_vec;
        if out.punctured {
            cab.snap.puncture_flag_15492 = 1;
            cab.wheels.punctured_9920[wheel_idx] = 1;
            cab.wheels.puncture_time_9952[wheel_idx] = out.puncture_time;
        }
    }

    /// `Wheel_FindGround` (`vehicle_setup.cpp:1245`).
    ///
    /// Returns `1` touching, `0` not touching, `2` no object.
    #[allow(clippy::too_many_arguments)]
    pub fn wheel_find_ground<H: SceneHost>(
        &mut self,
        id: CabId,
        keep: bool,
        p: Vec3,
        mut obj: HostNodeHandle,
        wheel_idx: usize,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) -> i32 {
        if wheel_idx >= MAX_WHEELS {
            return 0;
        }
        let Some(m16) = self.get(id).map(|c| c.pose.mat16) else {
            return 0;
        };
        let d = Vec3::new(
            (f64::from(AXIS_Z.z) * f64::from(m16.m[6])
                + f64::from(AXIS_Z.y) * f64::from(m16.m[3])
                + f64::from(AXIS_Z.x) * f64::from(m16.m[0])) as f32,
            (f64::from(AXIS_Z.z) * f64::from(m16.m[7])
                + f64::from(AXIS_Z.y) * f64::from(m16.m[4])
                + f64::from(AXIS_Z.x) * f64::from(m16.m[1])) as f32,
            (f64::from(AXIS_Z.z) * f64::from(m16.m[8])
                + f64::from(AXIS_Z.y) * f64::from(m16.m[5])
                + f64::from(AXIS_Z.x) * f64::from(m16.m[2])) as f32,
        );
        let mut u = Vec3::new(
            (f64::from(p.x) + f64::from(AXIS_Z.x)) as f32,
            (f64::from(p.y) + f64::from(AXIS_Z.y)) as f32,
            (f64::from(p.z) + f64::from(AXIS_Z.z)) as f32,
        );
        if obj.is_null() {
            let (is_clear, resolved) = self.vehicle_ray_test(id, &mut u, host);
            obj = resolved;
            if !is_clear {
                // Retail quirk: `Vehicle_RayTest == 0` sets `rec.point = P` AND `rec.normal = P`.
                if let Some(cab) = self.get_mut(id) {
                    let rec = &mut cab.wheels.wheels[wheel_idx];
                    rec.hit_obj = HostNodeHandle::NULL;
                    rec.touching = 0;
                    rec.point = p;
                    rec.query.material = None;
                    rec.flags26 = 0;
                    rec.normal = p;
                }
                return 2;
            }
        }
        if self.get(id).is_none_or(|c| c.snap.room_replaced_15444 != 0) {
            return 0;
        }

        let mut it = 1_i32;
        let mut nd;
        loop {
            let dt = host.frame_time();
            let Some((speed, rad, skip_mover, brake_en, parts_mode)) = self.get(id).map(|c| {
                (
                    c.pose.speed_3520,
                    c.wheels.wheel_radii_7028[wheel_idx],
                    c.pose.body_owner,
                    c.wheels.brake_enabled_7156[wheel_idx] != 0,
                    c.engine.parts_query_9992 != 0,
                )
            }) else {
                return 0;
            };
            let len = ((dt * safe_sqrt(f64::from(speed)) + f64::from(rad)) * f64::from(it * it)
                + 1.0) as f32;
            let dx = f64::from(d.x) * f64::from(len);
            let dy = (f64::from(d.y) * f64::from(len)) as f32;
            let dz = (f64::from(d.z) * f64::from(len)) as f32;
            let start_pos = Vec3::new(
                (dx + f64::from(p.x)) as f32,
                (f64::from(dy) + f64::from(p.y)) as f32,
                (f64::from(dz) + f64::from(p.z)) as f32,
            );
            let dir = Vec3::new(
                (f64::from(p.x) - dx) as f32,
                (f64::from(p.y) - f64::from(dy)) as f32,
                (f64::from(p.z) - f64::from(dz)) as f32,
            );

            nd = SceneQueryHit {
                start_pos,
                dir,
                ..SceneQueryHit::default()
            };

            let hit_ok = if brake_en {
                if parts_mode {
                    if let Some(h2) = host.query_scene(
                        SceneQueryKind::WheelGroundParts2,
                        skip_mover,
                        obj,
                        start_pos,
                        dir,
                        0.0,
                    ) && (h2.raw_flags & 1) != 0
                    {
                        nd = h2;
                        nd.start_pos = start_pos;
                        nd.dir = dir;
                        true
                    } else if let Some(mut h1) = host.query_scene(
                        SceneQueryKind::WheelGroundParts1,
                        skip_mover,
                        obj,
                        start_pos,
                        dir,
                        0.0,
                    ) && (h1.raw_flags & 1) != 0
                    {
                        if h1.material.is_none() {
                            h1.material = Some(DEFAULT_PARTS1_MATERIAL);
                        }
                        nd = h1;
                        nd.start_pos = start_pos;
                        nd.dir = dir;
                        true
                    } else {
                        false
                    }
                } else if let Some(hd) = host.query_scene(
                    SceneQueryKind::WheelGroundDefault,
                    skip_mover,
                    obj,
                    start_pos,
                    dir,
                    0.0,
                ) && (hd.raw_flags & 1) != 0
                {
                    nd = hd;
                    nd.start_pos = start_pos;
                    nd.dir = dir;
                    true
                } else {
                    false
                }
            } else {
                self.car_wheel_contact(id, &mut nd)
            };

            if hit_ok {
                break;
            }
            it += 1;
            if it > 3 {
                // No hit: try projecting previous contact onto the wheel line.
                let Some(cab) = self.get_mut(id) else {
                    return 0;
                };
                let rec = &mut cab.wheels.wheels[wheel_idx];
                if rec.touching != 0 && rec.flags26 == 0 {
                    let up = Vec3::new(
                        (f64::from(d.x) + f64::from(p.x)) as f32,
                        (f64::from(p.y) + f64::from(d.y)) as f32,
                        (f64::from(p.z) + f64::from(d.z)) as f32,
                    );
                    let dn = Vec3::new(
                        (f64::from(p.x) - f64::from(d.x)) as f32,
                        (f64::from(p.y) - f64::from(d.y)) as f32,
                        (f64::from(p.z) - f64::from(d.z)) as f32,
                    );
                    let q = v3(line_project(
                        arr3(rec.point),
                        arr3(rec.normal),
                        arr3(up),
                        arr3(dn),
                    ));
                    let e = Vec3::new(
                        (f64::from(p.x) - f64::from(q.x)) as f32,
                        (f64::from(p.y) - f64::from(q.y)) as f32,
                        (f64::from(p.z) - f64::from(q.z)) as f32,
                    );
                    let elen = e.length();
                    let n = rec.normal;
                    let ne = f64::from(n.z) * f64::from(e.z)
                        + f64::from(n.y) * f64::from(e.y)
                        + f64::from(n.x) * f64::from(e.x);
                    let nd_dot = f64::from(n.z) * f64::from(d.z)
                        + f64::from(n.y) * f64::from(d.y)
                        + f64::from(n.x) * f64::from(d.x);
                    if ne > 0.0
                        && nd_dot > 0.0
                        && elen
                            < f64::from(cab.wheels.spring_max_8092[wheel_idx])
                                + f64::from(cab.wheels.wheel_radii_7028[wheel_idx])
                    {
                        rec.hit_obj = obj;
                        rec.point = q;
                        rec.touching = 1;
                        rec.flags26 = 1;
                        return 1;
                    }
                    rec.hit_obj = HostNodeHandle::NULL;
                } else {
                    rec.hit_obj = HostNodeHandle::NULL;
                    rec.point = Vec3::ZERO;
                    rec.normal = Vec3::ZERO;
                }
                rec.touching = 0;
                rec.flags26 = 0;
                rec.query.material = None;
                return 0;
            }
        }

        // Hit: two-frame touch debounce (`vehicle_setup.cpp:1383-1387`).
        let Some((car_type, m16)) = self.get_mut(id).and_then(|cab| {
            let rec = &mut cab.wheels.wheels[wheel_idx];
            if rec.touching == 0 && rec.flags26 == 0 {
                rec.flags26 = 1;
                return None;
            }
            rec.hit_obj = obj;
            rec.query = nd;
            rec.point = nd.point;
            rec.touching = 1;
            rec.flags26 = 0;
            rec.normal = nd.normal;
            Some((cab.pose.car_type_2252, cab.pose.mat16))
        }) else {
            return 0;
        };

        if !keep {
            let (s184, s188) =
                car_type_record(catalog, car_type).map_or((0.0, 0.0), |r| (r.susp_184, r.susp_188));
            match wheel_idx {
                0 => nd.point += wg_side(&m16, f64::from(s184) * f64::from(PB_0_5_F32)),
                1 => nd.point -= wg_side(&m16, f64::from(s184) * f64::from(PB_0_5_F32)),
                2 | 4 => nd.point += wg_side(&m16, f64::from(s188) * f64::from(PB_0_5_F32)),
                3 | 5 => nd.point -= wg_side(&m16, f64::from(s188) * f64::from(PB_0_5_F32)),
                _ => {}
            }
            let surf = self.wheel_surface(id, &nd, wheel_idx, startup, host);
            self.wheel_roll_drag(id, &nd, wheel_idx, surf, host);
        }
        if let Some(cab) = self.get_mut(id) {
            cab.wheels.wheel_queries[wheel_idx] = nd;
        }
        1
    }

    /// `Wheels_FindGround` (`vehicle_setup.cpp:808`).
    pub fn wheels_find_ground<H: SceneHost>(
        &mut self,
        id: CabId,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) -> bool {
        let spring_scale = self.globals.spring_scale;
        let axle_tol_scale = self.globals.axle_tol_scale;
        let Some((inp, mut st)) = self.get(id).map(|cab| {
            let inp = WheelsFindGroundInput {
                wheel_count: cab.wheels.wheel_count_3540,
                is_player_cab: cab.engine.is_player_10048 == 1,
                mass_9792: cab.pose.mass_9792,
                wheel_radius_7024: cab.wheels.wheel_radius_7024,
                speed_3520: cab.pose.speed_3520,
                damp_vel_3320: cab.pose.damp_vel_3320,
                damp_spin_3324: cab.pose.damp_spin_3324,
                gravity_scale_674414: spring_scale,
                axle_tol_scale_6749f0: axle_tol_scale,
                axle_tols_8036: cab.pose.axle_tols_8036,
                axis_z: AXIS_Z,
                vel_64: cab.pose.vel_64,
                omega_88: cab.pose.body_spin_88,
                mat16: cab.pose.mat16,
                mat2304: cab.pose.mat2304,
                spring_len_7028: cab.wheels.wheel_radii_7028,
                spring_max_8092: cab.wheels.spring_max_8092,
                hubs_7356: cab.wheels.hubs_7356,
            };
            let mut wheel_touching = [0_u16; MAX_WHEELS];
            let mut wheel_points = [Vec3::ZERO; MAX_WHEELS];
            let mut wheel_normals = [Vec3::ZERO; MAX_WHEELS];
            let mut wheel_water = [false; MAX_WHEELS];
            for i in 0..MAX_WHEELS {
                wheel_touching[i] = cab.wheels.wheels[i].touching;
                wheel_points[i] = cab.wheels.wheels[i].point;
                wheel_normals[i] = cab.wheels.wheels[i].normal;
                wheel_water[i] = is_water_material(cab.wheels.wheels[i].query.material);
            }
            let st = WheelsFindGroundState {
                mean_normal_196: cab.pose.mean_normal_196,
                ground_normal_208: cab.pose.ground_normal_208,
                mean_grip_9904: cab.pose.mean_grip_9904,
                max_comp_3640: cab.wheels.max_comp_3640,
                axle_flat_all_2232: cab.wheels.axle_flat_all_2232,
                axle_flat_2236: cab.wheels.axle_flat_2236,
                flags_6580: cab.wheels.air_flags_6580,
                airborne_6564: cab.wheels.airborne_6564,
                wheel_hubs_100: cab.wheels.wheel_hubs_100,
                body_contacts_6212: cab.wheels.body_contacts_6212,
                wheel_comp_3608: cab.wheels.wheel_comp_3608,
                spring_3544: cab.wheels.spring_3544,
                normal_load_3360: cab.wheels.normal_load_3360,
                wheel_touching,
                wheel_points,
                wheel_normals,
                wheel_water,
                water_ran: false,
                water_out: openkor_physics::vehicle_setup::BodyInWaterOutput {
                    buoyancy: Vec3::ZERO,
                    vel_damp: Vec3::ZERO,
                    spin_damp: Vec3::ZERO,
                    depth_abs: 0.0,
                    in_water: false,
                    set_deep_cab: false,
                },
            };
            (inp, st)
        }) else {
            return false;
        };

        let mut bridge = CabWheelsGroundBridge {
            fleet: self,
            id,
            catalog,
            startup,
            host,
        };
        let ok = wheels_find_ground(&inp, &mut st, &mut bridge);

        if let Some(cab) = self.get_mut(id) {
            cab.pose.mean_normal_196 = st.mean_normal_196;
            cab.pose.ground_normal_208 = st.ground_normal_208;
            cab.pose.mean_grip_9904 = st.mean_grip_9904;
            cab.wheels.max_comp_3640 = st.max_comp_3640;
            cab.wheels.axle_flat_all_2232 = st.axle_flat_all_2232;
            cab.wheels.axle_flat_2236 = st.axle_flat_2236;
            cab.wheels.air_flags_6580 = st.flags_6580;
            cab.wheels.wheel_hubs_100 = st.wheel_hubs_100;
            cab.wheels.body_contacts_6212 = st.body_contacts_6212;
            cab.wheels.wheel_comp_3608 = st.wheel_comp_3608;
            cab.wheels.spring_3544 = st.spring_3544;
            cab.wheels.normal_load_3360 = st.normal_load_3360;
            cab.wheels.airborne_6564 = st.airborne_6564;
            if st.water_ran {
                cab.pose.gravity_3392 = st.water_out.buoyancy;
                cab.snap.saved_gravity_13072 = st.water_out.buoyancy;
                cab.pose.water_damp_3216 = st.water_out.vel_damp;
                cab.pose.water_spin_damp_3288 = st.water_out.spin_damp;
                cab.snap.water_depth_15432 = st.water_out.depth_abs;
                cab.snap.in_water_15436 = i32::from(st.water_out.in_water);
                if st.water_out.set_deep_cab {
                    cab.snap.tipped_13124 = 1;
                }
            }
        }
        ok
    }

    /// `Body_SlideMove` (`vehicle_setup.cpp:1064`).
    pub fn body_slide_move<H: SceneHost>(&mut self, id: CabId, host: &mut H) -> bool {
        let Some((inp, room6672)) = self.get(id).map(|cab| {
            (
                BodySlideMoveInput {
                    radius_6668: cab.pose.slide_radius_6668,
                    mat16: cab.pose.mat16,
                    mat2256: cab.pose.mat2256,
                },
                cab.pose.room6672,
            )
        }) else {
            return false;
        };
        let mut bridge = CabSlideMoveBridge {
            room6672,
            last_hit_node: HostNodeHandle::NULL,
            host,
        };
        let out = body_slide_move(&inp, &mut bridge);
        let hit_node = bridge.last_hit_node;

        if let Some(cab) = self.get_mut(id) {
            if out.set_replaced_15444 {
                cab.snap.room_replaced_15444 = 1;
            }
            cab.pose.mat16.m[9] = out.pos52.x;
            cab.pose.mat16.m[10] = out.pos52.y;
            cab.pose.mat16.m[11] = out.pos52.z;
            if out.moved {
                cab.pose.mat2256.m[9] = out.prev_pos_2292.x;
                cab.pose.mat2256.m[10] = out.prev_pos_2292.y;
                cab.pose.mat2256.m[11] = out.prev_pos_2292.z;
            }
            cab.pose.mat2304 = out.mat2304;
            if out.write_mat2352 {
                cab.pose.mat2352 = out.mat2352;
            }
            if out.update_room_244 {
                cab.pose.room244 = hit_node;
            }
        }
        out.moved
    }

    /// `Car_PlaceOnGround` (`vehicle_setup.cpp:1121`).
    pub fn car_place_on_ground<H: SceneHost>(
        &mut self,
        id: CabId,
        frame: &Mat3x4,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        let axle_tol_scale = self.globals.axle_tol_scale;
        let Some((inp, mut st)) = self.get_mut(id).map(|cab| {
            let nc = clamp_wheels(cab.wheels.wheel_count_3540);
            for i in 0..nc {
                cab.wheels.drag_vec_3848[i] = Vec3::ZERO;
                cab.wheels.drag_scalar_3816[i] = 0.0;
                cab.wheels.rough_load_9872[i] = DEFAULT_ROUGH_LOAD;
                cab.wheels.surface_grip_9840[i] = 0.5;
            }
            let inp = CarPlaceOnGroundInput {
                wheel_count: cab.wheels.wheel_count_3540,
                car_type_2252: cab.pose.car_type_2252,
                special_type_lo_6ce33c: catalog.types.type_groups[4],
                special_type_hi_6ce340: catalog.types.type_groups[5],
                axle_flat_0_2236: cab.wheels.axle_flat_2236[0],
                axle_flat_2_2244: cab.wheels.axle_flat_2236[2],
                fwd_speed_3528: cab.pose.fwd_speed_3528,
                mass_9792: cab.pose.mass_9792,
                axle_tol_1_8040: cab.pose.axle_tols_8036[1],
                axle_tol_3_8048: cab.pose.axle_tols_8036[3],
                axle_tol_scale_6749f0: axle_tol_scale,
                axis_z: AXIS_Z,
                frame: *frame,
                spring_len_7028: cab.wheels.wheel_radii_7028,
                spring_max_8092: cab.wheels.spring_max_8092,
                hubs_7356: cab.wheels.hubs_7356,
            };
            let mut wheel_touching = [0_u16; MAX_WHEELS];
            let mut wheel_points = [Vec3::ZERO; MAX_WHEELS];
            let mut wheel_normals = [Vec3::ZERO; MAX_WHEELS];
            for i in 0..MAX_WHEELS {
                wheel_touching[i] = cab.wheels.wheels[i].touching;
                wheel_points[i] = cab.wheels.wheels[i].point;
                wheel_normals[i] = cab.wheels.wheels[i].normal;
            }
            let st = CarPlaceOnGroundState {
                mean_normal_196: cab.pose.mean_normal_196,
                ground_normal_208: cab.pose.ground_normal_208,
                mean_point_8724: cab.pose.ground_point_8724,
                mean_grip_9904: cab.pose.mean_grip_9904,
                max_comp_3640: cab.wheels.max_comp_3640,
                axle_flat_all_2232: cab.wheels.axle_flat_all_2232,
                axle_flat_1_2240: cab.wheels.axle_flat_2236[1],
                axle_flat_3_2248: cab.wheels.axle_flat_2236[3],
                flags_6580: cab.wheels.air_flags_6580,
                airborne_6564: cab.wheels.airborne_6564,
                wheel_hubs_100: cab.wheels.wheel_hubs_100,
                body_contacts_6212: cab.wheels.body_contacts_6212,
                wheel_comp_3608: cab.wheels.wheel_comp_3608,
                spring_3544: cab.wheels.spring_3544,
                normal_load_3360: cab.wheels.normal_load_3360,
                surface_grip_9840: cab.wheels.surface_grip_9840,
                wheel_touching,
                wheel_points,
                wheel_normals,
            };
            (inp, st)
        }) else {
            return;
        };

        let mut bridge = CabPlaceOnGroundBridge {
            fleet: self,
            id,
            catalog,
            startup,
            host,
        };
        car_place_on_ground(&inp, &mut st, &mut bridge);

        if let Some(cab) = self.get_mut(id) {
            cab.pose.mean_normal_196 = st.mean_normal_196;
            cab.pose.ground_normal_208 = st.ground_normal_208;
            cab.pose.ground_point_8724 = st.mean_point_8724;
            cab.pose.mean_grip_9904 = st.mean_grip_9904;
            cab.wheels.max_comp_3640 = st.max_comp_3640;
            cab.wheels.axle_flat_all_2232 = st.axle_flat_all_2232;
            cab.wheels.axle_flat_2236[1] = st.axle_flat_1_2240;
            cab.wheels.axle_flat_2236[3] = st.axle_flat_3_2248;
            cab.wheels.air_flags_6580 = st.flags_6580;
            cab.wheels.wheel_hubs_100 = st.wheel_hubs_100;
            cab.wheels.body_contacts_6212 = st.body_contacts_6212;
            cab.wheels.wheel_comp_3608 = st.wheel_comp_3608;
            cab.wheels.spring_3544 = st.spring_3544;
            cab.wheels.normal_load_3360 = st.normal_load_3360;
            cab.wheels.airborne_6564 = st.airborne_6564;
        }
    }
}
