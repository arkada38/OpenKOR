use crate::catalog::CarCatalog;
use crate::host::{HostNodeHandle, SceneHost, SceneQueryKind};
use crate::ids::{CabId, MoverId};
use crate::object_ids::{matrix_from_pose, matrix_to_angles};
use crate::truck_world::{HistoryRegistry, StartupRuntime};
use crate::v3;
use openkor_math::{Mat3x4, Vec3};
use openkor_physics::chassis_step::{BodyAxisRestartInput, body_axis_restart, body_reset_motion};
use openkor_physics::vehicle_physics::{
    BodyLimitChangeInput, BodySetLoadInput, BodySetMassInput, BodySlopeLeanInput, ControlRamp,
    MAX_WHEELS, TyreForcesInput, WheelSegmentContactInput, WheelSegmentContactOutput,
    WheelsDriveForcesInput, WheelsDriveForcesState, WheelsForceTorqueInput, WheelsFrameSpinInput,
    WheelsFrameSpinState, WheelsStepFramesInput, body_frame_terms, body_is_tipped,
    body_limit_change, body_set_load, body_set_mass, body_slope_lean, body_spin_axis,
    body_steer_angle, body_step_vectors, body_update_grip, steering_update, tyre_forces,
    wheel_segment_contact, wheels_drive_forces, wheels_force_torque, wheels_frame_spin,
    wheels_load_shares, wheels_min_grip, wheels_on_plane, wheels_step_frames,
};

use super::lifecycle::CabFleet;
use super::types::{
    AXIS_Y, AXIS_Z, CONTROL_RAMP_COUNT, DEFAULT_ROUGH_LOAD, LOAD_SHARE_10_F32, PB_0_01_F64,
    UNIT_INERTIA, VehicleCabState, car_type_record, check_point_xy, clamp_wheels,
    rotate_dir_mat_exact,
};

const HITCH_Z_OFFSET: f64 = f64::from_bits(0x3fec_cccc_cccc_cccd); // 0.9

// ---------------------------------------------------------------------------
// Chassis kinematics, ramps, placement & wheel forces (`vehicle_physics.cpp`)

impl CabFleet {
    // --- Control ramps (`Ramp_*`, `vehicle_physics.cpp:124-179`) ---

    pub fn ramp_set_range(
        &mut self,
        id: CabId,
        ramp_idx: usize,
        slot: i32,
        lo: f32,
        hi: f32,
        time: f32,
    ) {
        if let Some(cab) = self.get_mut(id)
            && ramp_idx < CONTROL_RAMP_COUNT
        {
            cab.wear.ramps[ramp_idx].set_range(slot, lo, hi, time);
        }
    }

    #[must_use]
    pub fn ramp_value(&self, id: CabId, ramp_idx: usize) -> f64 {
        self.get(id)
            .and_then(|c| c.wear.ramps.get(ramp_idx))
            .map_or(0.0, ControlRamp::value)
    }

    pub fn ramp_set_value(&mut self, id: CabId, ramp_idx: usize, v: f32) {
        if let Some(cab) = self.get_mut(id)
            && ramp_idx < CONTROL_RAMP_COUNT
        {
            cab.wear.ramps[ramp_idx].set_value(v);
        }
    }

    #[must_use]
    pub fn ramp_high(&self, id: CabId, ramp_idx: usize) -> f32 {
        self.get(id)
            .and_then(|c| c.wear.ramps.get(ramp_idx))
            .map_or(0.0, ControlRamp::high)
    }

    #[must_use]
    pub fn ramp_position(&self, id: CabId, ramp_idx: usize) -> f32 {
        self.get(id)
            .and_then(|c| c.wear.ramps.get(ramp_idx))
            .map_or(0.0, ControlRamp::position)
    }

    pub fn ramp_set_position(&mut self, id: CabId, ramp_idx: usize, p: f32) {
        if let Some(cab) = self.get_mut(id)
            && ramp_idx < CONTROL_RAMP_COUNT
        {
            cab.wear.ramps[ramp_idx].set_position(p);
        }
    }

    pub fn ramp_down(&mut self, id: CabId, ramp_idx: usize, dt: f32) {
        if let Some(cab) = self.get_mut(id)
            && ramp_idx < CONTROL_RAMP_COUNT
        {
            cab.wear.ramps[ramp_idx].down(dt);
        }
    }

    pub fn ramp_from_top(&mut self, id: CabId, ramp_idx: usize, dt: f32) {
        if let Some(cab) = self.get_mut(id)
            && ramp_idx < CONTROL_RAMP_COUNT
        {
            cab.wear.ramps[ramp_idx].from_top(dt);
        }
    }

    // --- Orientation, steering, state snapshots & mode setters ---

    /// `Body_IsTipped` (`vehicle_physics.cpp:265`).
    #[must_use]
    pub fn is_tipped(&self, id: CabId) -> bool {
        self.get(id)
            .is_some_and(|cab| body_is_tipped(AXIS_Z, &cab.pose.mat16) != 0)
    }

    /// `Body_CheckUpright` (`vehicle_physics.cpp:270`).
    pub fn check_upright(&mut self, id: CabId) -> bool {
        let Some(tipped_flag) = self.get(id).map(|c| c.snap.tipped_13124 != 0) else {
            return false;
        };
        if tipped_flag && self.is_tipped(id) {
            return false;
        }
        if let Some(cab) = self.get_mut(id) {
            cab.snap.tipped_13124 = 0;
            cab.engine.upright_reset_10056 = 1;
        }
        true
    }

    /// `Steering_Update` (`vehicle_physics.cpp:279`).
    pub fn steering_update(&mut self, id: CabId) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        let r = steering_update(
            cab.pose.steer_angle_6688,
            cab.pose.track_rear_8056,
            cab.pose.wheelbase_8032,
        );
        cab.pose.inner_angle_6692 = r.inner_angle_6692;
        cab.pose.sin_outer_6736 = r.sin_outer_6736;
        cab.pose.sin_inner_6740 = r.sin_inner_6740;
        cab.pose.sin_diff_6744 = r.sin_diff_6744;
    }

    /// `Body_Mean1a30` (`vehicle_physics.cpp:288`).
    #[must_use]
    pub fn mean_slip_front(&self, id: CabId) -> f64 {
        self.get(id).map_or(0.0, |c| {
            (f64::from(c.wheels.slip_angle_6704[1]) + f64::from(c.wheels.slip_angle_6704[0]))
                * f64::from(0.5_f32)
        })
    }

    /// `Body_Mean1a38` (`vehicle_physics.cpp:292`).
    #[must_use]
    pub fn mean_slip_rear(&self, id: CabId) -> f64 {
        self.get(id).map_or(0.0, |c| {
            (f64::from(c.wheels.slip_angle_6704[3]) + f64::from(c.wheels.slip_angle_6704[2]))
                * f64::from(0.5_f32)
        })
    }

    /// `Body_SaveState` (`vehicle_physics.cpp:297`).
    pub fn save_state(&mut self, id: CabId) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        cab.snap.saved_vel_10832 = cab.pose.vel_64;
        cab.snap.saved_proj_vel_10844 = cab.pose.proj_vel_2544;
        cab.snap.saved_fwd_vel_10856 = cab.pose.fwd_vel_2592;
        cab.snap.saved_proj_speed_13100 = cab.pose.proj_speed_3524;
        cab.snap.saved_speed_13096 = cab.pose.speed_3520;
        cab.snap.saved_fwd_speed_13104 = cab.pose.fwd_speed_3528;
        cab.snap.saved_odo_13112 = cab.pose.odometer_3808;
        let nc = clamp_wheels(cab.wheels.wheel_count_3540);
        cab.wheels.saved_surface_grip_15280[..nc]
            .copy_from_slice(&cab.wheels.surface_grip_9840[..nc]);
    }

    /// `Body_SaveVec88` (`vehicle_physics.cpp:310`).
    pub fn save_vec88(&mut self, id: CabId) {
        if let Some(cab) = self.get_mut(id) {
            cab.snap.saved_body_spin_10868 = cab.pose.body_spin_88;
        }
    }

    /// `Body_SaveAll` (`vehicle_physics.cpp:395`).
    pub fn save_all(&mut self, id: CabId) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        cab.pose.mat2256 = cab.pose.mat16;
        cab.pose.mat2352 = cab.pose.mat2304;
        cab.pose.room6672 = cab.pose.room244;
        cab.pose.saved_vel_2568 = cab.pose.vel_64;
        cab.pose.saved_spin_3132 = cab.pose.world_spin_76;
        let nc = clamp_wheels(cab.wheels.wheel_count_3540);
        for i in 0..nc {
            cab.wheels.prev_wheels[i] = cab.wheels.wheels[i];
            cab.wheels.prev_hubs_6116[i] = cab.wheels.wheel_hubs_100[i];
            cab.wheels.prev_travel_3576[i] = cab.wheels.spring_3544[i];
        }
    }

    /// `Body_UpdateContacts` (`vehicle_physics.cpp:410`).
    pub fn update_contacts(&mut self, id: CabId) {
        self.frame_terms(id);
        self.spin_axis(id);
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        cab.wheels.air_flags_6580[0] = 1;
        cab.wheels.air_flags_6580[6] = 0;
        let nc = clamp_wheels(cab.wheels.wheel_count_3540);
        for i in 0..nc {
            if cab.wheels.wheels[i].touching == 0 {
                cab.wheels.spring_3544[i] = cab.wheels.spring_max_8092[i];
                cab.wheels.airborne_6564[i] = 1;
            }
            let on = cab.wheels.airborne_6564[i] != 0;
            cab.wheels.air_flags_6580[0] = u8::from(cab.wheels.air_flags_6580[0] != 0 && on);
            cab.wheels.air_flags_6580[6] = u8::from(cab.wheels.air_flags_6580[6] != 0 || on);
        }
        if cab.wheels.wheel_count_3540 >= 4 {
            cab.wheels.air_flags_6580[3] =
                u8::from(cab.wheels.airborne_6564[2] != 0 && cab.wheels.airborne_6564[3] != 0);
        }
        cab.wheels.air_flags_6580[1] =
            u8::from(cab.wheels.airborne_6564[0] != 0 && cab.wheels.airborne_6564[1] != 0);
    }

    /// `Body_UpdateGrip` (`vehicle_physics.cpp:430`).
    pub fn update_grip(&mut self, id: CabId) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        let air = Self::wheel_airborne_i16(&cab.wheels.airborne_6564);
        body_update_grip(
            cab.wheels.wheel_count_3540,
            &cab.wheels.wheel_slip_6596,
            &air,
            &mut cab.wheels.grip_flags,
        );
    }

    /// `Wheels_MinGrip` (`vehicle_physics.cpp:320`).
    #[must_use]
    pub fn wheels_min_grip(&self, id: CabId) -> f32 {
        let Some(cab) = self.get(id) else {
            return 1.0;
        };
        let air = Self::wheel_airborne_i16(&cab.wheels.airborne_6564);
        wheels_min_grip(
            cab.substep.mode_9784,
            cab.wheels.wheel_count_3540,
            &air,
            &cab.wheels.normal_load_3360,
            &cab.wheels.surface_grip_9840,
            &cab.wheels.slip_cos_6780,
            &cab.wheels.drive_load_7320,
        )
    }

    /// `Body_SteerAngle` (`vehicle_physics.cpp:477`).
    #[must_use]
    pub fn steer_angle(&self, id: CabId) -> f64 {
        let Some(cab) = self.get(id) else {
            return 0.0;
        };
        body_steer_angle(
            cab.wear.wear_ramps[2].level,
            cab.wear.wear_ramps[2].max_level,
            cab.engine.pedal_10720,
            self.globals.quarter_pi,
        )
    }

    /// `Body_KeepFrame` (`vehicle_physics.cpp:1176`).
    pub fn keep_frame(&mut self, id: CabId, angles6: &[f64; 6], catalog: &CarCatalog) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        cab.snap.mat10736 = cab.pose.mat16;
        cab.snap.mat10784 = cab.pose.mat2304;
        cab.pose.room11084 = cab.pose.room244;
        cab.snap.saved_angles_13084 =
            Vec3::new(angles6[3] as f32, angles6[4] as f32, angles6[5] as f32);
        cab.snap.local_eff_grav_13228 =
            rotate_dir_mat_exact(&cab.pose.mat2304, cab.pose.eff_grav_3416);
        let nc = clamp_wheels(cab.wheels.wheel_count_3540);
        for i in 0..nc {
            cab.snap.saved_hubs_10880[i] = cab.wheels.wheel_hubs_100[i];
            cab.snap.saved_local_hubs_10976[i] = cab.wheels.hubs_7356[i];
        }
        cab.snap.saved_throttle_15416 = cab.engine.throttle_10712;
        cab.snap.saved_brake_15312 = cab.engine.brake_10716;
        cab.snap.saved_gear_15320 = cab.drivetrain.gear_7196;
        cab.snap.saved_rpm_15420 = cab.drivetrain.rpm_7300;
        let mut clamped_rpm = cab.drivetrain.rpm_7300;
        if let Some(rec) = car_type_record(catalog, cab.pose.car_type_2252) {
            let lim = rec.tach_rpm_cap();
            if clamped_rpm > lim {
                clamped_rpm = lim;
            }
        }
        cab.snap.saved_rpm_clamped_15424 = clamped_rpm;
        cab.snap.saved_torque_rpm_15428 = cab.drivetrain.torque_rpm_7304;
        cab.snap.saved_clutch_15488 = cab.drivetrain.clutch_state_6948;
        cab.snap.saved_gearbox_wear_15504 = cab.wear.wear_ramps[1].level;
        let mut mask = 0_i32;
        for i in 0..nc {
            if cab.wear.wear_ramps[3 + i].level != 0 {
                mask |= 1 << i;
            }
        }
        cab.snap.wear_mask_15508 = mask;
        cab.snap.steer_wear_15512 = cab.wear.wear_ramps[2].level;
    }

    /// `Body_Step` (`vehicle_physics.cpp:446`).
    pub fn body_step<H: SceneHost>(
        &mut self,
        id: CabId,
        angles6: &[f64; 6],
        catalog: &CarCatalog,
        host: &mut H,
    ) {
        if let Some(cab) = self.get_mut(id) {
            cab.snap.saved_mass_13488 = cab.pose.mass_9792;
            cab.snap.saved_inertia_13496 = cab.pose.inertia_8008;
            cab.snap.saved_is_player_13484 = i32::from(cab.engine.is_player_10048);
        }
        self.keep_frame(id, angles6, catalog);
        self.save_state(id);
        self.save_vec88(id);
        let _ = host.frame_time();
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        cab.snap.saved_steer_13160 = cab.pose.steer_angle_6688;
        cab.snap.saved_ground_normal_11072 = cab.pose.ground_normal_208;
        let nc = clamp_wheels(cab.wheels.wheel_count_3540);
        for i in 0..nc {
            cab.snap.saved_wheel_angle_13164[i] = cab.wheels.wheel_angle_3740[i];
            cab.snap.saved_slip_angle_13196[i] = cab.wheels.slip_angle_6704[i];
            cab.wheels.saved_wheels[i] = cab.wheels.wheels[i];
            cab.snap.saved_spring_13128[i] = cab.wheels.spring_3544[i];
            cab.snap.saved_airborne_13380[i] = i32::from(cab.wheels.airborne_6564[i] as i16);
            cab.snap.saved_wheel_slip_13420[i] = i32::from(cab.wheels.wheel_slip_6596[i]);
            cab.snap.saved_locked_13452[i] = cab.wheels.locked_6612[i];
        }
        cab.snap.saved_any_airborne_13416 = i32::from(cab.wheels.air_flags_6580[6] as i8);
        cab.snap.saved_all_airborne_13412 = i32::from(cab.wheels.air_flags_6580[0] as i8);
        cab.snap.braking_flag_13508 = i32::from(f64::from(cab.engine.brake_10716) > PB_0_01_F64);
        cab.snap.reverse_flag_13512 = i32::from(cab.drivetrain.gear_7196 == 0);
    }

    // --- Velocity, spin, pose & mass/load mutations ---

    /// `Body_SetVelocity` (`vehicle_physics.cpp:483`): sets world angular momentum (`+76`) and body spin (`+88`).
    pub fn set_velocity(&mut self, id: CabId, world_spin: Vec3) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        cab.pose.world_spin_76 = world_spin;
        let m = &cab.pose.mat2304.m;
        let ax = f64::from(world_spin.x);
        let ay = f64::from(world_spin.y);
        let az = f64::from(world_spin.z);
        let t = Vec3::new(
            (f64::from(m[6]) * az + f64::from(m[3]) * ay + ax * f64::from(m[0])) as f32,
            (f64::from(m[7]) * az + f64::from(m[1]) * ax + f64::from(m[4]) * ay) as f32,
            (f64::from(m[8]) * az + f64::from(m[2]) * ax + f64::from(m[5]) * ay) as f32,
        );
        cab.pose.body_spin_88 = t.div_components(cab.pose.inertia_8008);
        self.save_vec88(id);
    }

    /// `Body_SetSpin` (`vehicle_physics.cpp:498`).
    pub fn set_spin(&mut self, id: CabId, spin_world: Vec3) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        cab.substep.spin_world_9024 = spin_world;
        let m = &cab.substep.mats8772[4].m;
        let ax = f64::from(spin_world.x);
        let ay = f64::from(spin_world.y);
        let az = f64::from(spin_world.z);
        let local = Vec3::new(
            (f64::from(m[6]) * az + f64::from(m[3]) * ay + ax * f64::from(m[0])) as f32,
            (f64::from(m[7]) * az + f64::from(m[1]) * ax + f64::from(m[4]) * ay) as f32,
            (f64::from(m[8]) * az + f64::from(m[2]) * ax + f64::from(m[5]) * ay) as f32,
        );
        cab.substep.spin_body_9036 = local;
        cab.substep.omega_body_9048 = local.div_components(cab.pose.inertia_8008);
    }

    /// `Body_SetSpinScaled` (`vehicle_physics.cpp:513`).
    pub fn set_spin_scaled(&mut self, id: CabId, omega_body: Vec3) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        cab.substep.omega_body_9048 = omega_body;
        let local = omega_body.mul_components(cab.pose.inertia_8008);
        cab.substep.spin_body_9036 = local;
        let m = &cab.substep.mats8772[2].m;
        let bx = f64::from(local.x);
        let by = f64::from(local.y);
        let bz = f64::from(local.z);
        cab.substep.spin_world_9024 = Vec3::new(
            (f64::from(m[3]) * by + f64::from(m[6]) * bz + bx * f64::from(m[0])) as f32,
            (f64::from(m[4]) * by + f64::from(m[1]) * bx + f64::from(m[7]) * bz) as f32,
            (f64::from(m[5]) * by + f64::from(m[2]) * bx + f64::from(m[8]) * bz) as f32,
        );
    }

    /// `Body_SetOrientation` (`vehicle_physics.cpp:529`).
    pub fn set_orientation(&mut self, id: CabId, room: HostNodeHandle, mat: &Mat3x4) {
        let need_place = self
            .get(id)
            .is_some_and(|c| c.substep.step_idx_9524 > c.substep.step_count_9520);
        if need_place {
            self.place_at(id, room, mat);
        }
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        cab.substep.mats8772[2] = mat.mul_mat(&cab.substep.mats8772[1]);
        cab.substep.mats8772[4] = cab.pose.mat16.inverse();
        let m = &cab.substep.mats8772[4].m;
        let ax = f64::from(cab.substep.spin_world_9024.x);
        let ay = f64::from(cab.substep.spin_world_9024.y);
        let az = f64::from(cab.substep.spin_world_9024.z);
        let local = Vec3::new(
            (f64::from(m[3]) * ay + f64::from(m[6]) * az + ax * f64::from(m[0])) as f32,
            (f64::from(m[4]) * ay + f64::from(m[1]) * ax + f64::from(m[7]) * az) as f32,
            (f64::from(m[5]) * ay + f64::from(m[2]) * ax + f64::from(m[8]) * az) as f32,
        );
        cab.substep.spin_body_9036 = local;
        cab.substep.omega_body_9048 = local.div_components(cab.pose.inertia_8008);
    }

    /// `Body_SetPosition` (`vehicle_physics.cpp:750`): validates and sets linear velocity (`+64`).
    pub fn set_position<H: SceneHost>(&mut self, id: CabId, vel: Vec3, host: &mut H) {
        check_point_xy(vel, 100.0, "Body_SetPosition", host);
        if let Some(cab) = self.get_mut(id) {
            cab.pose.vel_64 = vel;
        }
        self.spin_axis(id);
        self.save_state(id);
    }

    /// `Body_SetVec88` (`vehicle_physics.cpp:924`).
    pub fn set_vec88(&mut self, id: CabId, local_spin: Vec3) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        cab.pose.body_spin_88 = local_spin;
        let r = local_spin.mul_components(cab.pose.inertia_8008);
        let m = &cab.pose.mat16.m;
        cab.pose.world_spin_76 = Vec3::new(
            (f64::from(m[3]) * f64::from(r.y)
                + f64::from(m[6]) * f64::from(r.z)
                + f64::from(r.x) * f64::from(m[0])) as f32,
            (f64::from(m[4]) * f64::from(r.y)
                + f64::from(m[1]) * f64::from(r.x)
                + f64::from(m[7]) * f64::from(r.z)) as f32,
            (f64::from(m[5]) * f64::from(r.y)
                + f64::from(m[2]) * f64::from(r.x)
                + f64::from(m[8]) * f64::from(r.z)) as f32,
        );
        self.save_vec88(id);
    }

    /// `Body_Rebuild` (`vehicle_physics.cpp:902`).
    pub fn rebuild(&mut self, id: CabId, catalog: &CarCatalog) {
        let Some(d) = self.get_mut(id).map(|cab| {
            let d = matrix_to_angles(&cab.pose.mat16);
            cab.pose.mat16 = matrix_from_pose(d[0], d[1], d[2], d[3], d[4], d[5]);
            d
        }) else {
            return;
        };
        self.keep_frame(id, &d, catalog);
    }

    /// `Body_SetUpright` (`vehicle_physics.cpp:910`).
    pub fn set_upright<H: SceneHost>(
        &mut self,
        id: CabId,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) -> i32 {
        let Some((room, m)) = self.get(id).and_then(|cab| {
            if cab.snap.tipped_13124 == 0 {
                return None;
            }
            let d = matrix_to_angles(&cab.pose.mat16);
            let m = matrix_from_pose(d[0], d[1], d[2], d[3], 0.0, 0.0);
            Some((cab.pose.room244, m))
        }) else {
            return 1;
        };
        self.put_down(id, 2, room, &m, catalog, startup, host);
        self.check_upright(id);
        0
    }

    /// `Body_UpdateHitch` (`vehicle_physics.cpp:555`).
    pub fn update_hitch(&mut self, id: CabId, catalog: &CarCatalog, keep: i32) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        if cab.engine.hitch_mode_10104 != 2 {
            return;
        }
        let n = cab.wheels.wheel_count_3540;
        if !(1..=MAX_WHEELS as i32).contains(&n) {
            return;
        }
        let slot = (n - 1) as usize;
        if keep != 0 {
            let z0 = cab.wheels.hubs_7356[0].z;
            cab.wheels.base_hubs_7848[slot].z = z0;
            cab.wheels.hubs_7356[slot].z = z0;
            return;
        }
        let p = car_type_record(catalog, cab.pose.car_type_2252)
            .map_or(Vec3::ZERO, |r| v3(r.trailer_pt));
        let m = &cab.engine.inv_frame_10128.m;
        let x = (f64::from(m[6]) * f64::from(p.z)
            + f64::from(m[3]) * f64::from(p.y)
            + f64::from(p.x) * f64::from(m[0])
            + f64::from(m[9])) as f32;
        let y = (f64::from(m[7]) * f64::from(p.z)
            + f64::from(m[1]) * f64::from(p.x)
            + f64::from(m[4]) * f64::from(p.y)
            + f64::from(m[10])) as f32;
        let z = (f64::from(cab.wheels.hubs_7356[0].z) + HITCH_Z_OFFSET) as f32;
        let hub = Vec3::new(x, y, z);
        cab.wheels.base_hubs_7848[slot] = hub;
        cab.wheels.hubs_7356[slot] = hub;
    }

    /// `Wheels_LoadShares` (`vehicle_physics.cpp:1953`).
    pub fn wheels_load_shares<H: SceneHost>(
        &mut self,
        id: CabId,
        catalog: &CarCatalog,
        host: &mut H,
    ) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        let n = cab.wheels.wheel_count_3540;
        let nc = clamp_wheels(n);
        match wheels_load_shares(
            n,
            AXIS_Z,
            &cab.pose.mat2304,
            &cab.wheels.hubs_7356,
            &cab.wheels.body_contacts_6212,
        ) {
            Ok(shares) => {
                cab.wheels.load_shares_9808[..nc].copy_from_slice(&shares[..nc]);
            }
            Err(bad_n) => {
                let ty = cab.pose.car_type_2252;
                let name = car_type_record(catalog, ty).map_or("", |r| r.type_name.as_str());
                host.on_fatal(&format!(
                    "Wheels_LoadShares: invalid wheel count {bad_n} for car_type {ty} ('{name}')"
                ));
            }
        }
    }

    /// `Body_SetLoad` (`vehicle_physics.cpp:579`).
    pub fn set_load<H: SceneHost>(
        &mut self,
        id: CabId,
        load: f32,
        catalog: &CarCatalog,
        host: &mut H,
    ) {
        let spring_scale = self.globals.spring_scale;
        let Some(res) = self.get(id).map(|cab| {
            let inp = BodySetLoadInput {
                wheel_count: cab.wheels.wheel_count_3540,
                load,
                mass: cab.pose.mass_9792,
                axis_z: AXIS_Z,
                spring_scale_674414: spring_scale,
                inv_frame: cab.pose.mat2304,
                hubs: cab.wheels.hubs_7356,
                contacts: cab.wheels.body_contacts_6212,
                spring_rest_8060: cab.wheels.spring_rest_8060,
                spring_len_8092: cab.wheels.spring_max_8092,
            };
            body_set_load(&inp)
        }) else {
            return;
        };
        match res {
            Ok(out) => {
                if let Some(cab) = self.get_mut(id) {
                    let nc = clamp_wheels(cab.wheels.wheel_count_3540);
                    cab.engine.fixed_load_10120 = out.load_10120;
                    cab.pose.weight_3156 = out.weight_3156;
                    cab.wheels.load_shares_9808[..nc].copy_from_slice(&out.shares_9808[..nc]);
                    cab.wheels.stiffness_8124[..nc].copy_from_slice(&out.stiffness_8124[..nc]);
                    cab.wheels.rest_load_7484[..nc].copy_from_slice(&out.rest_load_7484[..nc]);
                    cab.wheels.drive_load_7320[..nc].copy_from_slice(&out.drive_load_7320[..nc]);
                }
            }
            Err(_) => {
                self.wheels_load_shares(id, catalog, host);
            }
        }
    }

    /// `Body_SetMass` (`vehicle_physics.cpp:1983`).
    pub fn set_mass<H: SceneHost>(
        &mut self,
        id: CabId,
        mass: f32,
        frame: &Mat3x4,
        inertia: Vec3,
        catalog: &CarCatalog,
        host: &mut H,
    ) {
        let spring_scale = self.globals.spring_scale;
        let Some(res) = self.get(id).map(|cab| {
            let rec = car_type_record(catalog, cab.pose.car_type_2252);
            let mut type_hubs = [Vec3::ZERO; MAX_WHEELS];
            let mut hitch_point = Vec3::ZERO;
            if let Some(r) = rec {
                for i in 0..MAX_WHEELS {
                    type_hubs[i] = v3(r.wheel_mounts_424[i]);
                }
                if cab.engine.hitch_mode_10104 == 2 {
                    hitch_point = v3(r.trailer_pt);
                }
            }
            let inp = BodySetMassInput {
                wheel_count: cab.wheels.wheel_count_3540,
                mass,
                frame: *frame,
                inertia,
                inertia_unit: UNIT_INERTIA,
                axis_z: AXIS_Z,
                spring_scale_674414: spring_scale,
                wheel_radius_7024: cab.wheels.wheel_radius_7024,
                hitch_mode_10104: cab.engine.hitch_mode_10104,
                fixed_load_10120: cab.engine.fixed_load_10120,
                inv_frame_2304: cab.pose.mat2304,
                type_hubs,
                hitch_point,
                spring_rest_8060: cab.wheels.spring_rest_8060,
                spring_len_8092: cab.wheels.spring_max_8092,
            };
            body_set_mass(&inp)
        }) else {
            return;
        };
        match res {
            Ok(out) => {
                if let Some(cab) = self.get_mut(id) {
                    let nc = clamp_wheels(cab.wheels.wheel_count_3540);
                    cab.pose.mass_9792 = out.mass_9792;
                    cab.snap.saved_mass_13488 = out.mass_9792;
                    cab.pose.inertia_8008 = out.inertia_8008;
                    cab.snap.saved_inertia_13496 = out.inertia_8008;
                    cab.pose.inv_inertia_8020 = out.inv_inertia_8020;
                    cab.engine.inv_frame_10128 = out.inv_frame_10128;
                    for i in 0..nc {
                        cab.wheels.hubs_7356[i] = out.hubs_7356[i];
                        cab.wheels.hub_lens_7452[i] = out.hub_lens_7452[i];
                        cab.snap.saved_mass_hubs_13252[i] = out.hubs_7356[i];
                        cab.snap.saved_mass_hub_lens_13348[i] = out.hub_lens_7452[i];
                        cab.wheels.body_contacts_6212[i] = out.contacts_6212[i];
                        cab.wheels.load_shares_9808[i] = out.shares_9808[i];
                        cab.wheels.stiffness_8124[i] = out.stiffness_8124[i];
                        cab.wheels.rest_load_7484[i] = out.rest_load_7484[i];
                        cab.wheels.drive_load_7320[i] = out.drive_load_7320[i];
                    }
                    if out.has_hitch_hub && nc > 0 {
                        cab.wheels.base_hubs_7848[nc - 1] = out.hitch_hub_7848_last;
                    }
                    cab.pose.track_front_8052 = out.track_front_8052;
                    cab.pose.track_rear_8056 = out.track_rear_8056;
                    cab.pose.ground_height_8736 = out.spring_rest_8736;
                    cab.pose.weight_3156 = out.weight_3156;
                }
            }
            Err(_) => {
                self.wheels_load_shares(id, catalog, host);
            }
        }
    }

    /// `Body_ResetMotion` (`vehicle_physics.cpp:612`).
    pub fn reset_motion(&mut self, id: CabId) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        let out = body_reset_motion(cab.pose.ground_forward_2616, cab.pose.gravity_3392);
        cab.pose.vel_64 = out.vel_64;
        cab.pose.saved_vel_2568 = out.saved_vel_2568;
        cab.pose.lean_vel_220 = out.lean_vel_220;
        cab.pose.proj_vel_2544 = out.proj_vel_2544;
        cab.pose.speed_3520 = out.speed_3520;
        cab.pose.proj_speed_3524 = out.proj_speed_3524;
        cab.pose.water_damp_3216 = out.water_damp_3216;
        cab.pose.total_force_3180 = out.total_force_3180;
        cab.pose.contact_force_3228 = out.contact_force_3228;
        cab.pose.move_dir_2556 = out.vel_dir_2556;
        cab.pose.fwd_speed_3528 = out.fwd_speed_3528;
        cab.pose.fwd_vel_2592 = out.fwd_vel_2592;
        cab.pose.accel_mag_3452 = out.accel_mag_3452;
        cab.pose.eff_grav_3416 = out.eff_grav_3416;
    }

    // --- Mode switches & placement ---

    /// `Body_ToggleMode` (`vehicle_physics.cpp:369`).
    pub fn toggle_mode(&mut self, id: CabId) {
        if let Some(cab) = self.get_mut(id) {
            cab.substep.mode_9784 = if cab.substep.mode_9784 == 1 { 3 } else { 1 };
        }
    }

    /// `Body_ClearMode` (`vehicle_physics.cpp:373`).
    pub fn clear_mode(&mut self, id: CabId) {
        if let Some(cab) = self.get_mut(id) {
            cab.substep.mode_9784 = 0;
        }
    }

    /// `Body_SetMode` (`vehicle_physics.cpp:377`).
    pub fn set_mode(&mut self, id: CabId, mode: i32) {
        if let Some(cab) = self.get_mut(id) {
            cab.substep.mode_9784 = mode;
        }
    }

    /// `Body_SetControlMode` (`vehicle_physics.cpp:774`).
    #[allow(clippy::too_many_arguments)]
    pub fn set_control_mode<H: SceneHost>(
        &mut self,
        id: CabId,
        mode: i32,
        room: HostNodeHandle,
        mat: &Mat3x4,
        vel: Vec3,
        local_spin: Vec3,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        if mode == 0 {
            self.clear_mode(id);
            return;
        }
        let Some(cur_mode) = self.get(id).map(|c| c.substep.mode_9784) else {
            return;
        };
        if !(0..=3).contains(&mode) || cur_mode == mode {
            return;
        }
        self.set_mode(id, mode);
        self.put_down(id, 2, room, mat, catalog, startup, host);
        self.set_position(id, vel, host);
        self.set_vec88(id, local_spin);
    }

    /// `Body4fc930_SetMode` (`vehicle_physics.cpp:836`).
    #[allow(clippy::too_many_arguments)]
    pub fn set_mode_4fc930<H: SceneHost>(
        &mut self,
        id: CabId,
        mode: u32,
        room: HostNodeHandle,
        mat: &Mat3x4,
        vel: Vec3,
        local_spin: Vec3,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        match mode {
            0 => self.set_mode(id, 0),
            1 => self.set_mode(id, 1),
            2 | 3 => {
                self.put_down(id, 2, room, mat, catalog, startup, host);
                self.set_position(id, vel, host);
                self.set_vec88(id, local_spin);
                self.set_mode(id, mode as i32);
            }
            _ => {}
        }
    }

    /// `Body_TakeMode` (`vehicle_physics.cpp:758`).
    pub fn take_mode<H: SceneHost>(
        &mut self,
        id: CabId,
        catalog: &CarCatalog,
        histories: &mut HistoryRegistry,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        let Some(m) = self.get_mut(id).map(|cab| {
            let m = cab.engine.pending_skip_10112;
            cab.snap.pending_mode_15500 = m;
            if m != 0 {
                cab.engine.pending_skip_10112 = 0;
            }
            m
        }) else {
            return;
        };
        if m != 0 {
            return;
        }
        while self.state_step(id, catalog, histories, startup, host) != 0 {}
    }

    /// `Body_PlaceAt` (`vehicle_physics.cpp:1218`).
    pub fn place_at(&mut self, id: CabId, room: HostNodeHandle, mat: &Mat3x4) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        cab.pose.mat16 = *mat;
        let inv = cab.pose.mat16.inverse();
        cab.pose.mat2304 = inv;
        let l = Vec3::new(
            (f64::from(inv.m[6]) * f64::from(cab.pose.world_spin_76.z)
                + f64::from(inv.m[3]) * f64::from(cab.pose.world_spin_76.y)
                + f64::from(cab.pose.world_spin_76.x) * f64::from(inv.m[0])) as f32,
            (f64::from(inv.m[7]) * f64::from(cab.pose.world_spin_76.z)
                + f64::from(inv.m[1]) * f64::from(cab.pose.world_spin_76.x)
                + f64::from(inv.m[4]) * f64::from(cab.pose.world_spin_76.y)) as f32,
            (f64::from(inv.m[8]) * f64::from(cab.pose.world_spin_76.z)
                + f64::from(inv.m[2]) * f64::from(cab.pose.world_spin_76.x)
                + f64::from(inv.m[5]) * f64::from(cab.pose.world_spin_76.y)) as f32,
        );
        cab.pose.body_spin_88 = l.div_components(cab.pose.inertia_8008);
        cab.pose.room244 = room;
        let m = &cab.pose.mat16.m;
        let nc = clamp_wheels(cab.wheels.wheel_count_3540);
        for i in 0..nc {
            let q = cab.wheels.body_contacts_6212[i];
            cab.wheels.wheel_hubs_100[i] = Vec3::new(
                (f64::from(q.y) * f64::from(m[3])
                    + f64::from(q.z) * f64::from(m[6])
                    + f64::from(q.x) * f64::from(m[0])
                    + f64::from(m[9])) as f32,
                (f64::from(q.y) * f64::from(m[4])
                    + f64::from(m[1]) * f64::from(q.x)
                    + f64::from(q.z) * f64::from(m[7])
                    + f64::from(m[10])) as f32,
                (f64::from(q.z) * f64::from(m[8])
                    + f64::from(q.y) * f64::from(m[5])
                    + f64::from(q.x) * f64::from(m[2])
                    + f64::from(m[11])) as f32,
            );
            cab.wheels.drag_vec_3848[i] = Vec3::ZERO;
            cab.wheels.drag_scalar_3816[i] = 0.0;
            cab.wheels.arm_drop_3944[i] = 0.0;
            cab.wheels.rough_load_9872[i] = DEFAULT_ROUGH_LOAD;
            cab.wheels.surface_grip_9840[i] = 0.5;
        }
    }

    /// Applies a collision pose shift from `Modern` Split Impulse depenetration without
    /// clobbering `surface_grip_9840` or `rough_load_9872`, translating both cab matrices
    /// and wheel contact points (`wheels[i].point`, `prev_wheels[i].point`, `saved_wheels[i].point`).
    /// Falls back to [`Self::put_down`] with `mode == 1` (preserves `mat` without ground-snap hop)
    /// when the shift exceeds `0.35 m` or rotation exceeds `0.12 rad`.
    // Deviation DEV-049: clean Car_V pose/wheel shift sync for Modern Split Impulse depenetration.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_collision_shift<H: SceneHost>(
        &mut self,
        id: CabId,
        room: HostNodeHandle,
        new_mat: &Mat3x4,
        delta_pos: Vec3,
        delta_angle_rad: f32,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        if delta_pos.length() > 0.35 || delta_angle_rad.abs() > 0.12 {
            self.put_down(id, 1, room, new_mat, catalog, startup, host);
            return;
        }
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        cab.pose.mat16 = *new_mat;
        let inv = cab.pose.mat16.inverse();
        cab.pose.mat2304 = inv;
        cab.pose.mat2256 = cab.pose.mat16;
        cab.pose.mat2352 = inv;
        cab.pose.room244 = room;
        cab.pose.room6672 = room;
        cab.pose.room11084 = room;
        cab.snap.mat10736 = cab.pose.mat16;
        cab.snap.mat10784 = inv;

        let m = &cab.pose.mat16.m;
        let nc = clamp_wheels(cab.wheels.wheel_count_3540);
        for i in 0..nc {
            let q = cab.wheels.body_contacts_6212[i];
            let hub = Vec3::new(
                (f64::from(q.y) * f64::from(m[3])
                    + f64::from(q.z) * f64::from(m[6])
                    + f64::from(q.x) * f64::from(m[0])
                    + f64::from(m[9])) as f32,
                (f64::from(q.y) * f64::from(m[4])
                    + f64::from(m[1]) * f64::from(q.x)
                    + f64::from(q.z) * f64::from(m[7])
                    + f64::from(m[10])) as f32,
                (f64::from(q.z) * f64::from(m[8])
                    + f64::from(q.y) * f64::from(m[5])
                    + f64::from(q.x) * f64::from(m[2])
                    + f64::from(m[11])) as f32,
            );
            cab.wheels.wheel_hubs_100[i] = hub;
            cab.wheels.prev_hubs_6116[i] += delta_pos;
            cab.snap.saved_hubs_10880[i] += delta_pos;
            cab.wheels.wheels[i].point += delta_pos;
            cab.wheels.prev_wheels[i].point += delta_pos;
            cab.wheels.saved_wheels[i].point += delta_pos;
        }
        // Recompute `mat2304`, `body_spin_88`, `forward_2604`, and `ground_forward_2616`
        // for the shifted orientation before subsequent `set_position`/`set_velocity` calls.
        self.frame_terms(id);
        self.save_vec88(id);
    }

    /// `Body_PlaceReset` (`vehicle_physics.cpp:1321`).
    pub fn place_reset<H: SceneHost>(
        &mut self,
        id: CabId,
        room: HostNodeHandle,
        mat: &Mat3x4,
        catalog: &CarCatalog,
        host: &mut H,
    ) {
        if let Some(cab) = self.get_mut(id) {
            cab.pose.mat16 = *mat;
            let inv = cab.pose.mat16.inverse();
            cab.pose.mat2304 = inv;
            let l = Vec3::new(
                (f64::from(inv.m[6]) * f64::from(cab.pose.world_spin_76.z)
                    + f64::from(inv.m[3]) * f64::from(cab.pose.world_spin_76.y)
                    + f64::from(cab.pose.world_spin_76.x) * f64::from(inv.m[0]))
                    as f32,
                (f64::from(inv.m[7]) * f64::from(cab.pose.world_spin_76.z)
                    + f64::from(inv.m[1]) * f64::from(cab.pose.world_spin_76.x)
                    + f64::from(inv.m[4]) * f64::from(cab.pose.world_spin_76.y))
                    as f32,
                (f64::from(inv.m[8]) * f64::from(cab.pose.world_spin_76.z)
                    + f64::from(inv.m[2]) * f64::from(cab.pose.world_spin_76.x)
                    + f64::from(inv.m[5]) * f64::from(cab.pose.world_spin_76.y))
                    as f32,
            );
            cab.pose.body_spin_88 = l.div_components(cab.pose.inertia_8008);
            cab.pose.room244 = room;
        } else {
            return;
        }
        self.wheels_load_shares(id, catalog, host);
        if let Some(cab) = self.get_mut(id) {
            let m = &cab.pose.mat16.m;
            let nc = clamp_wheels(cab.wheels.wheel_count_3540);
            for i in 0..nc {
                let q = cab.wheels.body_contacts_6212[i];
                cab.wheels.wheel_hubs_100[i] = Vec3::new(
                    (f64::from(m[6]) * f64::from(q.z)
                        + f64::from(m[0]) * f64::from(q.x)
                        + f64::from(q.y) * f64::from(m[3])
                        + f64::from(m[9])) as f32,
                    (f64::from(m[1]) * f64::from(q.x)
                        + f64::from(m[7]) * f64::from(q.z)
                        + f64::from(q.y) * f64::from(m[4])
                        + f64::from(m[10])) as f32,
                    (f64::from(q.y) * f64::from(m[5])
                        + f64::from(m[2]) * f64::from(q.x)
                        + f64::from(q.z) * f64::from(m[8])
                        + f64::from(m[11])) as f32,
                );
                cab.wheels.drag_vec_3848[i] = Vec3::ZERO;
                cab.wheels.drag_scalar_3816[i] = 0.0;
                cab.wheels.rough_load_9872[i] = DEFAULT_ROUGH_LOAD;
                cab.wheels.surface_grip_9840[i] = 0.5;
                cab.wheels.arm_drop_3944[i] = 0.0;
                cab.wheels.normal_load_3360[i] = (f64::from(cab.wheels.load_shares_9808[i])
                    * f64::from(cab.pose.mass_9792)
                    * f64::from(LOAD_SHARE_10_F32))
                    as f32;
            }
        }
    }

    fn probe_ground_column<H: SceneHost>(
        skip: Option<MoverId>,
        room: HostNodeHandle,
        pos: Vec3,
        host: &mut H,
    ) -> Option<(Vec3, Vec3)> {
        if room.is_null() {
            return None;
        }
        for i in 1..=3_i32 {
            let k = f64::from(i * i * i + 1);
            let ax = (k * f64::from(AXIS_Z.x)) as f32;
            let ay = (k * f64::from(AXIS_Z.y)) as f32;
            let up = Vec3::new(
                (f64::from(ax) + f64::from(pos.x)) as f32,
                (f64::from(ay) + f64::from(pos.y)) as f32,
                (k * f64::from(AXIS_Z.z) + f64::from(pos.z)) as f32,
            );
            let dn = Vec3::new(
                (f64::from(pos.x) - f64::from(ax)) as f32,
                (f64::from(pos.y) - f64::from(ay)) as f32,
                (f64::from(pos.z) - k * f64::from(AXIS_Z.z)) as f32,
            );
            if let Some(h) =
                host.query_scene(SceneQueryKind::WheelGroundParts2, skip, room, up, dn, 0.0)
                && (h.raw_flags & 1) != 0
            {
                return Some((h.point, h.normal));
            }
        }
        None
    }

    /// `Body_PutDown` (`vehicle_physics.cpp:1824`).
    #[allow(clippy::too_many_arguments)]
    pub fn put_down<H: SceneHost>(
        &mut self,
        id: CabId,
        mode: i32,
        room: HostNodeHandle,
        mat: &Mat3x4,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        let spring_scale = self.globals.spring_scale;
        let Some((skip, wheel_r, hub0_z, spring0)) = self.get_mut(id).map(|cab| {
            cab.pose.water_damp_3216 = Vec3::ZERO;
            cab.pose.water_spin_damp_3288 = Vec3::ZERO;
            cab.pose.contact_force_3228 = Vec3::ZERO;
            cab.pose.contact_torque_3300 = Vec3::ZERO;
            (
                cab.pose.body_owner,
                cab.wheels.wheel_radius_7024,
                cab.wheels.hubs_7356[0].z,
                cab.wheels.spring_max_8092[0],
            )
        }) else {
            return;
        };

        let pos = Vec3::new(mat.m[9], mat.m[10], mat.m[11]);
        if let Some((hit, n)) = Self::probe_ground_column(skip, room, pos, host) {
            let mut mc = *mat;
            if mode == 2 {
                let inv = mat.inverse();
                let h = f64::from(wheel_r) - f64::from(hub0_z)
                    + f64::from(spring_scale) * f64::from(spring0);
                let ox = (f64::from(n.x) * h) as f32;
                let oy = (f64::from(n.y) * h) as f32;
                let px = (f64::from(ox) + f64::from(hit.x)) as f32;
                let py = (f64::from(oy) + f64::from(hit.y)) as f32;
                let pz = (f64::from(n.z) * h + f64::from(hit.z)) as f32;
                let im = &inv.m;
                let lx = f64::from(im[3]) * f64::from(n.y)
                    + f64::from(im[6]) * f64::from(n.z)
                    + f64::from(im[0]) * f64::from(n.x);
                let ly = (f64::from(im[4]) * f64::from(n.y)
                    + f64::from(im[7]) * f64::from(n.z)
                    + f64::from(im[1]) * f64::from(n.x)) as f32;
                let lz = (f64::from(im[5]) * f64::from(n.y)
                    + f64::from(im[8]) * f64::from(n.z)
                    + f64::from(im[2]) * f64::from(n.x)) as f32;
                let c = Vec3::new(
                    (f64::from(lz) * f64::from(AXIS_Z.y) - f64::from(ly) * f64::from(AXIS_Z.z))
                        as f32,
                    (lx * f64::from(AXIS_Z.z) - f64::from(lz) * f64::from(AXIS_Z.x)) as f32,
                    (f64::from(ly) * f64::from(AXIS_Z.x) - lx * f64::from(AXIS_Z.y)) as f32,
                );
                let ang = c.length() as f32;
                mc = Mat3x4::look_at(Vec3::ZERO, c, ang).mul_mat(mat);
                mc.m[9] = px;
                mc.m[10] = py;
                mc.m[11] = pz;
            }
            self.place_reset(id, room, &mc, catalog, host);
            if let Some(cab) = self.get_mut(id) {
                cab.pose.mat2256 = cab.pose.mat16;
                cab.pose.room6672 = cab.pose.room244;
                cab.pose.mat2352 = cab.pose.mat2304;
            }
            self.wheels_on_plane(id, true, hit, n);
            if mode == 1 || mode == 2 {
                self.wheels_find_ground(id, catalog, startup, host);
            }
        } else {
            self.place_reset(id, room, mat, catalog, host);
            let p52 = if let Some(cab) = self.get_mut(id) {
                cab.pose.mat2256 = cab.pose.mat16;
                cab.pose.room6672 = cab.pose.room244;
                cab.pose.mat2352 = cab.pose.mat2304;
                Vec3::new(
                    cab.pose.mat16.m[9],
                    cab.pose.mat16.m[10],
                    cab.pose.mat16.m[11],
                )
            } else {
                Vec3::ZERO
            };
            let h = f64::from(spring_scale) * f64::from(spring0) + f64::from(wheel_r)
                - f64::from(hub0_z);
            let v = Vec3::new(
                (h * f64::from(AXIS_Z.x)) as f32,
                (h * f64::from(AXIS_Z.y)) as f32,
                (h * f64::from(AXIS_Z.z)) as f32,
            );
            let d = p52 - v;
            self.wheels_on_plane(id, true, d, AXIS_Z);
        }
        self.frame_terms(id);
        self.rebuild(id, catalog);
    }

    /// `Body_PlaceAtFrame` (`vehicle_physics.cpp:2060`).
    pub fn place_at_frame<H: SceneHost>(
        &mut self,
        id: CabId,
        room: HostNodeHandle,
        mat: &Mat3x4,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        self.save_all(id);
        let spring_scale = self.globals.spring_scale;
        let Some((skip, wheel_r, hub0_z, spring0)) = self.get_mut(id).map(|cab| {
            cab.pose.water_damp_3216 = Vec3::ZERO;
            cab.pose.water_spin_damp_3288 = Vec3::ZERO;
            cab.pose.contact_force_3228 = Vec3::ZERO;
            cab.pose.contact_torque_3300 = Vec3::ZERO;
            (
                cab.pose.body_owner,
                cab.wheels.wheel_radius_7024,
                cab.wheels.hubs_7356[0].z,
                cab.wheels.spring_max_8092[0],
            )
        }) else {
            return;
        };

        let pos = Vec3::new(mat.m[9], mat.m[10], mat.m[11]);
        if let Some((p, n)) = Self::probe_ground_column(skip, room, pos, host) {
            let inv = mat.inverse();
            let lift = f64::from(wheel_r) - f64::from(hub0_z)
                + f64::from(spring_scale) * f64::from(spring0);
            let nx = (f64::from(n.x) * lift) as f32;
            let ny = (f64::from(n.y) * lift) as f32;
            let q = Vec3::new(
                (f64::from(nx) + f64::from(p.x)) as f32,
                (f64::from(ny) + f64::from(p.y)) as f32,
                (f64::from(n.z) * lift + f64::from(p.z)) as f32,
            );
            let r = &inv.m;
            let ax = f64::from(r[3]) * f64::from(n.y)
                + f64::from(r[6]) * f64::from(n.z)
                + f64::from(r[0]) * f64::from(n.x);
            let ay = f64::from(r[4]) * f64::from(n.y)
                + f64::from(r[7]) * f64::from(n.z)
                + f64::from(r[1]) * f64::from(n.x);
            let az = f64::from(r[5]) * f64::from(n.y)
                + f64::from(r[8]) * f64::from(n.z)
                + f64::from(r[2]) * f64::from(n.x);
            let d = Vec3::new(
                (az * f64::from(AXIS_Z.y) - ay * f64::from(AXIS_Z.z)) as f32,
                (ax * f64::from(AXIS_Z.z) - az * f64::from(AXIS_Z.x)) as f32,
                (ay * f64::from(AXIS_Z.x) - ax * f64::from(AXIS_Z.y)) as f32,
            );
            let len = d.length() as f32;
            let mut m = Mat3x4::look_at(Vec3::ZERO, d, len).mul_mat(mat);
            m.m[9] = q.x;
            m.m[10] = q.y;
            m.m[11] = q.z;

            self.place_reset(id, room, &m, catalog, host);
            self.frame_terms(id);
            self.wheels_on_plane(id, true, p, n);
            let m16 = self.get(id).map_or(Mat3x4::IDENTITY, |c| c.pose.mat16);
            self.car_place_on_ground(id, &m16, catalog, startup, host);
            if let Some(cab) = self.get_mut(id) {
                let mut cnt = cab.wheels.wheel_count_3540;
                cab.wheels.air_flags_6580[6] = 0;
                if cab.engine.hitch_mode_10104 == 2 {
                    cnt -= 1;
                }
                let nc = clamp_wheels(cnt);
                for i in 0..nc {
                    if cab.wheels.airborne_6564[i] != 0 {
                        cab.wheels.air_flags_6580[6] = 1;
                    }
                }
            }
            let nf = self.next_frame(id, host);
            let (room244, p52) = self
                .get(id)
                .map_or((HostNodeHandle::NULL, Vec3::ZERO), |c| {
                    (
                        c.pose.room244,
                        Vec3::new(c.pose.mat16.m[9], c.pose.mat16.m[10], c.pose.mat16.m[11]),
                    )
                });
            let nf_pos = Vec3::new(nf.m[9], nf.m[10], nf.m[11]);
            let obj = host
                .query_room_transition(room244, p52, nf_pos)
                .unwrap_or(room244);
            self.place_reset(id, obj, &nf, catalog, host);
        } else {
            self.place_reset(id, room, mat, catalog, host);
            let p52 = self.get(id).map_or(Vec3::ZERO, |c| {
                Vec3::new(c.pose.mat16.m[9], c.pose.mat16.m[10], c.pose.mat16.m[11])
            });
            let lift = f64::from(spring_scale) * f64::from(spring0) + f64::from(wheel_r)
                - f64::from(hub0_z);
            let v = Vec3::new(
                (lift * f64::from(AXIS_Z.x)) as f32,
                (lift * f64::from(AXIS_Z.y)) as f32,
                (lift * f64::from(AXIS_Z.z)) as f32,
            );
            let d = p52 - v;
            self.wheels_on_plane(id, true, d, AXIS_Z);
        }

        self.frame_terms(id);
        self.rebuild(id, catalog);
        let a = {
            let Some(cab) = self.get_mut(id) else {
                return;
            };
            let a = matrix_to_angles(&cab.pose.mat16);
            cab.pose.mat16 = matrix_from_pose(a[0], a[1], a[2], a[3], a[4], a[5]);
            a
        };
        self.body_step(id, &a, catalog, host);
    }

    // --- Frame terms, spin axis, slope lean, axis restart, step vectors ---

    /// `Body_FrameTerms` (`vehicle_physics.cpp:1292`).
    pub fn frame_terms(&mut self, id: CabId) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        let out = body_frame_terms(
            &cab.pose.mat16,
            cab.pose.world_spin_76,
            cab.pose.inertia_8008,
            AXIS_Y,
            cab.pose.ground_normal_208,
        );
        cab.pose.mat2304 = out.inv_frame_2304;
        cab.pose.body_spin_88 = out.body_spin_88;
        cab.pose.forward_2604 = out.forward_2604;
        cab.pose.ground_forward_2616 = out.ground_forward_2616;
    }

    /// `Body_SpinAxis` (`vehicle_physics.cpp:1272`).
    pub fn spin_axis(&mut self, id: CabId) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        let out = body_spin_axis(
            cab.pose.vel_64,
            cab.pose.speed_3520,
            cab.pose.ground_normal_208,
            cab.pose.ground_forward_2616,
        );
        if out.clear_damping {
            cab.pose.water_damp_3216 = Vec3::ZERO;
            cab.pose.water_spin_damp_3288 = Vec3::ZERO;
        }
        cab.pose.speed_3520 = out.speed_3520;
        cab.pose.proj_vel_2544 = out.proj_vel_2544;
        cab.pose.proj_speed_3524 = out.proj_speed_3524;
        cab.pose.fwd_speed_3528 = out.fwd_speed_3528;
        cab.pose.fwd_vel_2592 = out.fwd_vel_2592;
        cab.pose.move_dir_2556 = out.move_dir_2556;
    }

    /// `Body_SlopeLean` (`vehicle_physics.cpp:1252`).
    pub fn slope_lean(&mut self, id: CabId) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        let out = body_slope_lean(&BodySlopeLeanInput {
            inner_angle_6692: cab.pose.inner_angle_6692,
            steer_angle_6688: cab.pose.steer_angle_6688,
            wheel0_vel_6308: cab.wheels.contact_vel_6308[0],
            wheel0_dir_2724: cab.wheels.wheel_fwd_2724[0],
            wheel2_vel_6332: cab.wheels.contact_vel_6308[2],
            wheel2_dir_2748: cab.wheels.wheel_fwd_2724[2],
            ground_forward_2616: cab.pose.ground_forward_2616,
            wheelbase_8032: cab.pose.wheelbase_8032,
            ground_normal_208: cab.pose.ground_normal_208,
            inv_frame_2304: cab.pose.mat2304,
        });
        cab.pose.speed_front_3532 = out.speed_front_3532;
        cab.pose.speed_rear_3536 = out.speed_rear_3536;
        cab.pose.lean_vel_220 = out.lean_vel_220;
        cab.pose.lean_spin_232 = out.lean_spin_232;
    }

    /// `Body_AxisRestart` (`vehicle_physics.cpp:1356`).
    pub fn axis_restart(&mut self, id: CabId) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        let nc = clamp_wheels(cab.wheels.wheel_count_3540);
        let out = body_axis_restart(&BodyAxisRestartInput {
            wheel_count: cab.wheels.wheel_count_3540,
            ground_normal_208: cab.pose.ground_normal_208,
            vel_64: cab.pose.vel_64,
            spin_76: cab.pose.world_spin_76,
            mat16: cab.pose.mat16,
            axis_y: AXIS_Y,
            gravity_3392: cab.pose.gravity_3392,
            airborne_6564: Self::wheel_airborne_i16(&cab.wheels.airborne_6564),
            wheel_slip_6596: cab.wheels.wheel_slip_6596,
            locked_6612: cab.wheels.locked_6612,
            grip_flags: cab.wheels.grip_flags,
        });
        cab.pose.vel_64 = out.vel_64;
        cab.pose.world_spin_76 = out.spin_76;
        cab.pose.zero_3108 = out.zero_3108;
        cab.pose.speed_3520 = out.speed_3520;
        cab.pose.proj_speed_3524 = out.proj_speed_3524;
        cab.wheels.wheel_slip_6596[..nc].copy_from_slice(&out.wheel_slip_6596[..nc]);
        cab.wheels.locked_6612[..nc].copy_from_slice(&out.locked_6612[..nc]);
        cab.wheels.grip_flags = out.grip_flags;
        cab.wheels.air_flags_6580[0] = 0;
        cab.wheels.air_flags_6580[1] = 0;
        cab.wheels.air_flags_6580[3] = 0;
        cab.pose.mat2400 = out.mat2400;
        cab.pose.accel_mag_3452 = out.accel_mag_3452;
        cab.pose.forward_2604 = out.forward_2604;
        cab.pose.ground_forward_2616 = out.ground_forward_2616;
        cab.pose.proj_vel_2544 = out.proj_vel_2544;
        cab.pose.move_dir_2556 = out.vel_dir_2556;
        cab.pose.fwd_speed_3528 = out.fwd_speed_3528;
        cab.pose.fwd_vel_2592 = out.fwd_vel_2592;
        cab.pose.eff_grav_3416 = out.eff_grav_3416;
    }

    /// `Body_StepVectors` (`vehicle_physics.cpp:1783`).
    pub fn step_vectors(&mut self, id: CabId) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        let out = body_step_vectors(
            cab.substep.mode_9784,
            &cab.pose.mat16,
            cab.pose.body_spin_88,
            cab.pose.inertia_8008,
            AXIS_Y,
            cab.pose.ground_normal_208,
            cab.pose.vel_64,
        );
        cab.pose.body_spin_88 = out.body_spin_88;
        cab.pose.world_spin_76 = out.world_mom_76;
        cab.pose.saved_spin_3132 = out.world_mom_76;
        cab.pose.zero_3108 = Vec3::ZERO;
        cab.pose.lean_spin_232 = Vec3::ZERO;
        cab.pose.zero_3428 = Vec3::ZERO;
        cab.pose.water_spin_damp_3288 = Vec3::ZERO;
        cab.pose.total_torque_3264 = Vec3::ZERO;
        cab.pose.mat2400 = Mat3x4::IDENTITY;
        cab.pose.forward_2604 = out.forward_2604;
        cab.pose.ground_forward_2616 = out.ground_forward_2616;
        cab.pose.speed_3520 = out.speed_3520;
        cab.pose.proj_vel_2544 = out.proj_vel_2544;
        cab.pose.proj_speed_3524 = out.proj_speed_3524;
        cab.pose.move_dir_2556 = out.move_dir_2556;
        cab.pose.fwd_speed_3528 = out.fwd_speed_3528;
        cab.pose.fwd_vel_2592 = out.fwd_vel_2592;
    }

    // --- Wheel plane, frames, drive/tyre forces, velocity limiting, frame spin ---

    /// `Wheels_OnPlane` (`vehicle_physics.cpp:1736`).
    pub fn wheels_on_plane(&mut self, id: CabId, reset: bool, plane_pt: Vec3, plane_nrm: Vec3) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        cab.pose.mean_normal_196 = plane_nrm;
        cab.pose.ground_normal_208 = plane_nrm;
        let nc = clamp_wheels(cab.wheels.wheel_count_3540);
        if reset {
            for i in 0..nc {
                cab.wheels.drag_vec_3848[i] = Vec3::ZERO;
                cab.wheels.drag_scalar_3816[i] = 0.0;
                cab.wheels.arm_drop_3944[i] = 0.0;
                cab.wheels.rough_load_9872[i] = DEFAULT_ROUGH_LOAD;
                cab.wheels.surface_grip_9840[i] = 0.5;
            }
        }
        let res = wheels_on_plane(
            cab.wheels.wheel_count_3540,
            plane_pt,
            plane_nrm,
            AXIS_Z,
            &cab.pose.mat16,
            &cab.pose.mat2304,
            &cab.wheels.hubs_7356,
            &cab.wheels.wheel_radii_7028,
            &cab.wheels.spring_max_8092,
        );
        for (i, r) in res.iter().enumerate().take(nc) {
            let w = &mut cab.wheels.wheels[i];
            w.flags26 = 0;
            w.touching = r.touching;
            w.point = r.point;
            w.normal = r.normal;
            w.query.material = None;
            w.hit_obj = HostNodeHandle::NULL;
            cab.wheels.airborne_6564[i] = r.airborne_6564;
            cab.wheels.spring_3544[i] = r.spring_3544;
            cab.wheels.wheel_hubs_100[i] = r.point;
            if r.degenerate {
                cab.wheels.prev_wheels[i] = cab.wheels.wheels[i];
                cab.wheels.prev_hubs_6116[i] = r.point;
            } else {
                cab.wheels.body_contacts_6212[i] = r.body_contact_6212;
            }
        }
    }

    /// `Wheels_StepFrames` (`vehicle_physics.cpp:1905`).
    #[allow(clippy::too_many_arguments)]
    pub fn wheels_step_frames(
        &mut self,
        id: CabId,
        steer_rot: &Mat3x4,
        body_rot: &Mat3x4,
        inv_rot: &Mat3x4,
        base_vel: Vec3,
        world_mom: Vec3,
        turn: f32,
        fwd_dir: Vec3,
    ) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        let nc = clamp_wheels(cab.wheels.wheel_count_3540);
        let mut wheel_normals = [Vec3::ZERO; MAX_WHEELS];
        let mut hub_y_7360 = [0.0_f32; MAX_WHEELS];
        for i in 0..nc {
            wheel_normals[i] = cab.wheels.wheels[i].normal;
            hub_y_7360[i] = cab.wheels.hubs_7356[i].y;
        }
        let out = wheels_step_frames(&WheelsStepFramesInput {
            wheel_count: cab.wheels.wheel_count_3540,
            mode_9784: cab.substep.mode_9784,
            ground_normal_208: cab.pose.ground_normal_208,
            steer_rot_a1: *steer_rot,
            body_rot_a2: *body_rot,
            inv_rot_a3: *inv_rot,
            base_vel_a4: base_vel,
            world_mom_v: world_mom,
            turn,
            fwd_dir_d: fwd_dir,
            inv_inertia_8020: cab.pose.inv_inertia_8020,
            steer_angle_6688: cab.pose.steer_angle_6688,
            wheel_normals,
            body_contacts_6212: cab.wheels.body_contacts_6212,
            steered_7124: cab.wheels.steered_7124,
            hub_y_7360,
            normal_load_3360: cab.wheels.normal_load_3360,
            surface_grip_9840: cab.wheels.surface_grip_9840,
        });
        for i in 0..nc {
            cab.wheels.contact_vel_6308[i] = out.contact_vel_6308[i];
            cab.wheels.contact_dir_6404[i] = out.contact_dir_6404[i];
            cab.wheels.roll_dir_2628[i] = out.roll_dir_2628[i];
            cab.wheels.wheel_fwd_2724[i] = out.wheel_fwd_2724[i];
            cab.wheels.wheel_side_2916[i] = out.wheel_side_2916[i];
            cab.wheels.slip_side_2820[i] = out.slip_side_2820[i];
            cab.wheels.speed_6500[i] = out.speed_6500[i];
            cab.wheels.slope_speed_6532[i] = out.slope_speed_6532[i];
            cab.wheels.slip_sin_6748[i] = out.slip_sin_6748[i];
            cab.wheels.slip_cos_6780[i] = out.slip_cos_6780[i];
            cab.wheels.slip_angle_6704[i] = out.slip_angle_6704[i];
            cab.wheels.grip_limit_3328[i] = out.grip_limit_3328[i];
        }
    }

    /// `Body_4f2630` (`vehicle_physics.cpp:314`).
    pub fn step_frames_with_steer(&mut self, id: CabId, steer_rot: &Mat3x4) {
        let Some((m16, m2304, v2544, v76, fwd_spd, v2616)) = self.get(id).map(|c| {
            (
                c.pose.mat16,
                c.pose.mat2304,
                c.pose.proj_vel_2544,
                c.pose.world_spin_76,
                c.pose.fwd_speed_3528,
                c.pose.ground_forward_2616,
            )
        }) else {
            return;
        };
        self.wheels_step_frames(id, steer_rot, &m16, &m2304, v2544, v76, fwd_spd, v2616);
    }

    /// `Wheel_SegmentContact` (`vehicle_physics.cpp:1521`).
    #[must_use]
    pub fn wheel_segment_contact(
        &self,
        id: CabId,
        frame: &Mat3x4,
        p0: Vec3,
        p1: Vec3,
        wheel_idx: usize,
    ) -> WheelSegmentContactOutput {
        let Some(cab) = self.get(id) else {
            return WheelSegmentContactOutput {
                hit: 0,
                at: Vec3::ZERO,
                normal: Vec3::ZERO,
            };
        };
        if wheel_idx >= MAX_WHEELS {
            return WheelSegmentContactOutput {
                hit: 0,
                at: Vec3::ZERO,
                normal: Vec3::ZERO,
            };
        }
        wheel_segment_contact(&WheelSegmentContactInput {
            hub: cab.wheels.hubs_7356[wheel_idx],
            frame: *frame,
            axis_z: AXIS_Z,
            p0,
            p1,
            prev_point: cab.wheels.prev_wheels[wheel_idx].point,
            prev_normal: cab.wheels.prev_wheels[wheel_idx].normal,
            cur_point: cab.wheels.wheels[wheel_idx].point,
            cur_normal: cab.wheels.wheels[wheel_idx].normal,
        })
    }

    fn build_drive_forces_input(cab: &VehicleCabState) -> WheelsDriveForcesInput {
        WheelsDriveForcesInput {
            wheel_count: cab.wheels.wheel_count_3540,
            brake_pedal_10716: cab.engine.brake_10716,
            drive_force_7316: cab.drivetrain.drive_force_7316,
            fwd_speed_3528: cab.pose.fwd_speed_3528,
            mat16_row1: Vec3::new(
                cab.pose.mat16.m[3],
                cab.pose.mat16.m[4],
                cab.pose.mat16.m[5],
            ),
            ground_forward_2616: cab.pose.ground_forward_2616,
            airborne_6564: Self::wheel_airborne_i16(&cab.wheels.airborne_6564),
            driving_7092: cab.wheels.driving_7092,
            surface_grip_9840: cab.wheels.surface_grip_9840,
            normal_load_3360: cab.wheels.normal_load_3360,
            slip_cos_6780: cab.wheels.slip_cos_6780,
            drive_load_7320: cab.wheels.drive_load_7320,
            speed_6500: cab.wheels.speed_6500,
            contact_dir_6404: cab.wheels.contact_dir_6404,
            wheel_fwd_2724: cab.wheels.wheel_fwd_2724,
            roll_dir_2628: cab.wheels.roll_dir_2628,
            abs_fitted: cab.engine.abs_fitted,
        }
    }

    fn read_drive_forces_state(cab: &VehicleCabState) -> WheelsDriveForcesState {
        WheelsDriveForcesState {
            braking_6844: cab.pose.braking_6844,
            locked_6612: cab.wheels.locked_6612,
            wheel_slip_6596: cab.wheels.wheel_slip_6596,
            wheel_spin_3772: cab.wheels.wheel_spin_3772,
            brake_force_8628: cab.wheels.brake_force_8628,
            drive_force_8340: cab.wheels.drive_force_8340,
            side_force_8436: cab.wheels.side_force_8436,
            fwd_force_8532: cab.wheels.fwd_force_8532,
            grip_flags: cab.wheels.grip_flags,
        }
    }

    fn write_drive_forces_state(cab: &mut VehicleCabState, st: &WheelsDriveForcesState) {
        let nc = clamp_wheels(cab.wheels.wheel_count_3540);
        cab.pose.braking_6844 = st.braking_6844;
        cab.wheels.locked_6612[..nc].copy_from_slice(&st.locked_6612[..nc]);
        cab.wheels.wheel_slip_6596[..nc].copy_from_slice(&st.wheel_slip_6596[..nc]);
        cab.wheels.wheel_spin_3772[..nc].copy_from_slice(&st.wheel_spin_3772[..nc]);
        cab.wheels.brake_force_8628[..nc].copy_from_slice(&st.brake_force_8628[..nc]);
        cab.wheels.drive_force_8340[..nc].copy_from_slice(&st.drive_force_8340[..nc]);
        cab.wheels.side_force_8436[..nc].copy_from_slice(&st.side_force_8436[..nc]);
        cab.wheels.fwd_force_8532[..nc].copy_from_slice(&st.fwd_force_8532[..nc]);
        cab.wheels.grip_flags = st.grip_flags;
    }

    /// `Wheels_DriveForces` (`vehicle_physics.cpp:1463`).
    pub fn wheels_drive_forces<H: SceneHost>(&mut self, id: CabId, host: &mut H) -> f32 {
        let _ = host.frame_time();
        let Some(cab) = self.get_mut(id) else {
            return 0.0;
        };
        let inp = Self::build_drive_forces_input(cab);
        let mut st = Self::read_drive_forces_state(cab);
        let total = wheels_drive_forces(&inp, &mut st);
        Self::write_drive_forces_state(cab, &st);
        total
    }

    /// `Tyre_Forces` (`vehicle_physics.cpp:1474`).
    pub fn tyre_forces<H: SceneHost>(
        &mut self,
        id: CabId,
        loads: &[f32; MAX_WHEELS],
        host: &mut H,
    ) {
        let lateral_scale = self.globals.lateral_scale;
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        let nc = clamp_wheels(cab.wheels.wheel_count_3540);
        let out = tyre_forces(
            &TyreForcesInput {
                wheel_count: cab.wheels.wheel_count_3540,
                loads: *loads,
                full_sim_10088: cab.engine.full_sim_10088,
                lateral_scale_674404: lateral_scale,
                speed_front_3532: cab.pose.speed_front_3532,
                speed_rear_3536: cab.pose.speed_rear_3536,
                sin_outer_6736: cab.pose.sin_outer_6736,
                sin_inner_6740: cab.pose.sin_inner_6740,
                sin_diff_6744: cab.pose.sin_diff_6744,
                mass_9792: cab.pose.mass_9792,
                rear_track_8056: cab.pose.track_rear_8056,
                wheelbase_8032: cab.pose.wheelbase_8032,
                inv_frame_2304: cab.pose.mat2304,
                airborne_6564: Self::wheel_airborne_i16(&cab.wheels.airborne_6564),
                locked_6612: cab.wheels.locked_6612,
                steered_7124: cab.wheels.steered_7124,
                surface_grip_9840: cab.wheels.surface_grip_9840,
                slip_angle_6704: cab.wheels.slip_angle_6704,
                slip_sin_6748: cab.wheels.slip_sin_6748,
                speed_6500: cab.wheels.speed_6500,
                slip_side_2820: cab.wheels.slip_side_2820,
                wheel_side_2916: cab.wheels.wheel_side_2916,
                body_contacts_6212: cab.wheels.body_contacts_6212,
            },
            cab.wheels.grip_flags,
        );
        let k = cab.pose.mass_9792 * 1000.0;
        for i in 0..nc {
            cab.wheels.grip_limit_3328[i] = out.grip_limit_3328[i];
            cab.wheels.side_force_8436[i] = out.side_force_8436[i];
            cab.wheels.fwd_force_8532[i] = out.fwd_force_8532[i];
            cab.wheels.wheel_slip_6596[i] = out.wheel_slip_6596[i];
            check_point_xy(out.side_force_8436[i], k, "Tyre_Forces", host);
        }
        cab.pose.tyre_force_3192 = out.force_sum_3192;
        cab.pose.zero_3108 = out.zero_3108;
        cab.pose.tyre_torque_3276 = out.torque_sum_3276;
        cab.wheels.grip_flags = out.grip_flags;
    }

    /// `Wheels_ForceTorque` (`vehicle_physics.cpp:1709`).
    #[must_use]
    pub fn wheels_force_torque(&self, id: CabId) -> (Vec3, Vec3) {
        let Some(cab) = self.get(id) else {
            return (Vec3::ZERO, Vec3::ZERO);
        };
        wheels_force_torque(&WheelsForceTorqueInput {
            wheel_count: cab.wheels.wheel_count_3540,
            full_sim_10088: cab.engine.full_sim_10088,
            lateral_scale_674404: self.globals.lateral_scale,
            axis_z: AXIS_Z,
            inv_frame_2304: cab.pose.mat2304,
            airborne_6564: Self::wheel_airborne_i16(&cab.wheels.airborne_6564),
            drag_force_3848: cab.wheels.drag_vec_3848,
            side_force_8436: cab.wheels.side_force_8436,
            brake_force_8628: cab.wheels.brake_force_8628,
            body_contacts_6212: cab.wheels.body_contacts_6212,
            arm_drop_3944: cab.wheels.arm_drop_3944,
        })
    }

    /// `Body_LimitChange` (`vehicle_physics.cpp:1540`).
    pub fn limit_change(
        &mut self,
        id: CabId,
        dv: &mut Vec3,
        dw: &mut Vec3,
        e: &mut Vec3,
        q: Vec3,
        k: f32,
    ) {
        let Some(out) = self.get(id).map(|cab| {
            body_limit_change(
                &BodyLimitChangeInput {
                    all_airborne_6580: cab.wheels.air_flags_6580[0],
                    mass_9792: cab.pose.mass_9792,
                    prev_contact_force_3228: cab.pose.contact_force_3228,
                    lean_vel_220: cab.pose.lean_vel_220,
                    ground_normal_208: cab.pose.ground_normal_208,
                    vel_64: cab.pose.vel_64,
                    inv_frame_2304: cab.pose.mat2304,
                    lean_spin_232: cab.pose.lean_spin_232,
                    inertia_8008: cab.pose.inertia_8008,
                    sin_outer_6736: cab.pose.sin_outer_6736,
                    proj_speed_3524: cab.pose.proj_speed_3524,
                    axis_y: AXIS_Y,
                    axis_z: AXIS_Z,
                    q,
                    k,
                },
                *dv,
                *dw,
                *e,
            )
        }) else {
            return;
        };
        if out.reset_motion {
            self.reset_motion(id);
        }
        *dv = out.dv;
        *dw = out.dw;
        *e = out.e;
    }

    /// `Wheels_FrameSpin` (`vehicle_physics.cpp:4125`).
    pub fn wheels_frame_spin<H: SceneHost>(&mut self, id: CabId, host: &mut H) {
        let dt = host.frame_time() as f32;
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        let nc = clamp_wheels(cab.wheels.wheel_count_3540);
        let gear = cab.drivetrain.gear_7196;
        let gear_ratio_cur = usize::try_from(gear)
            .ok()
            .and_then(|g| cab.drivetrain.cab_gear_ratios_7236.get(g).copied())
            .unwrap_or(0.0);
        let inp = WheelsFrameSpinInput {
            dt,
            gear_7196: gear,
            gear_ratio_cur,
            rpm_7300: cab.drivetrain.rpm_7300,
            torque_rpm_7304: cab.drivetrain.torque_rpm_7304,
            mass_9792: cab.pose.mass_9792,
            drive_input: Self::build_drive_forces_input(cab),
            contact_vel_6308: cab.wheels.contact_vel_6308,
            wheel_radii_7028: cab.wheels.wheel_radii_7028,
        };
        let mut st = WheelsFrameSpinState {
            drive_state: Self::read_drive_forces_state(cab),
            wheel_angle_3740: cab.wheels.wheel_angle_3740,
            ramp3: cab.wear.ramps[3],
            ramp4: cab.wear.ramps[4],
        };
        let res = wheels_frame_spin(&inp, &mut st);
        Self::write_drive_forces_state(cab, &st.drive_state);
        cab.wheels.wheel_angle_3740[..nc].copy_from_slice(&st.wheel_angle_3740[..nc]);
        cab.wear.ramps[3] = st.ramp3;
        cab.wear.ramps[4] = st.ramp4;

        if let Err(err) = res {
            host.on_fatal(&format!(
                "Angle_F2Pi out of range in Wheels_FrameSpin site {} wheel {}: {}",
                err.site, err.wheel_idx, err.bad_angle
            ));
        }
    }
}
