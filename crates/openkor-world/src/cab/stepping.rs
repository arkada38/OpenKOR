use crate::catalog::CarCatalog;
use crate::host::{SceneHost, SceneQueryKind};
use crate::ids::CabId;
use crate::object_ids::{matrix_from_pose, matrix_to_angles};
use crate::truck_world::{HistoryRegistry, StartupRuntime};
use crate::{ge_or_unordered, gt_or_unordered, le_or_unordered};
use openkor_math::{Mat3x4, Vec3};
use openkor_physics::chassis_step::{
    BodyEndStepsInput, BodyFrameIntegrateInput, BodyNextFrameInput, BodyPrepareStepsInput,
    BodySubStepDiag, BodySubStepInput, BodySubStepState, MAX_BODY_CONTACTS, MAX_BODY_PUSHES,
    MPI_DIAG_ENERGY_RATIO_OVERFLOW, MPI_DIAG_RATIO_OUT_OF_RANGE, SubStepWheelMaterial,
    body_end_steps, body_frame_integrate, body_next_frame, body_prepare_steps, body_sub_step,
};
use openkor_physics::vehicle_physics::{BodyIntegrateInput, MAX_WHEELS, body_integrate};

use super::lifecycle::CabFleet;
use super::types::{
    AXIS_X, AXIS_Y, AXIS_Z, DEFAULT_THROTTLE_IDLE, LOAD_SHARE_10_F32, PB_0_01_F64, PB_0_5_F32,
    PB_0_5_F64, PB_4_0_F32, check_point_xy, clamp_wheels, material_water_height,
    rotate_dir_mat_exact,
};

const HALF_PI_RETAIL: f64 = f64::from_bits(0x3ff9_21fb_4d12_d84a);
const PB_0_8_F64: f64 = f64::from_bits(0x3fe9_9999_9999_999a);
const PB_0_1_F64: f64 = f64::from_bits(0x3fb9_9999_9999_999a);
const SS_33_333_F64: f64 = f64::from_bits(0x4040_aaaa_aaaa_aaab);
const PITCH_HACK_ANGLE: f32 = f32::from_bits(1_043_511_490);
const STEER_TAN_CLAMP: f32 = f32::from_bits(0x47c3_5000); // 100000.0f

#[inline]
fn ps_inv(m: &Mat3x4, p: Vec3) -> Vec3 {
    let m = &m.m;
    Vec3::new(
        (f64::from(m[6]) * f64::from(p.z)
            + f64::from(p.x) * f64::from(m[0])
            + f64::from(p.y) * f64::from(m[3])
            + f64::from(m[9])) as f32,
        (f64::from(p.x) * f64::from(m[1])
            + f64::from(m[7]) * f64::from(p.z)
            + f64::from(p.y) * f64::from(m[4])
            + f64::from(m[10])) as f32,
        (f64::from(p.y) * f64::from(m[5])
            + f64::from(p.x) * f64::from(m[2])
            + f64::from(p.z) * f64::from(m[8])
            + f64::from(m[11])) as f32,
    )
}

#[inline]
fn ps_tangent(v: Vec3, n: Vec3) -> Vec3 {
    let c0 = f64::from(v.z) * f64::from(n.y) - f64::from(n.z) * f64::from(v.y);
    let c1 = f64::from(n.z) * f64::from(v.x) - f64::from(n.x) * f64::from(v.z);
    let c2 = f64::from(n.x) * f64::from(v.y) - f64::from(v.x) * f64::from(n.y);
    Vec3::new(
        (c1 * f64::from(n.z) - c2 * f64::from(n.y)) as f32,
        (c2 * f64::from(n.x) - c0 * f64::from(n.z)) as f32,
        (c0 * f64::from(n.y) - c1 * f64::from(n.x)) as f32,
    )
}

impl CabFleet {
    // --- Substep accessors (`vehicle_physics.cpp:335-359`) ---

    pub fn set_vel_9012(&mut self, id: CabId, v: Vec3) {
        if let Some(cab) = self.get_mut(id) {
            cab.substep.vel_9012 = v;
        }
    }

    #[must_use]
    pub fn get_vel_9012(&self, id: CabId) -> Vec3 {
        self.get(id).map_or(Vec3::ZERO, |c| c.substep.vel_9012)
    }

    #[must_use]
    pub fn get_world_spin_9024(&self, id: CabId) -> Vec3 {
        self.get(id)
            .map_or(Vec3::ZERO, |c| c.substep.spin_world_9024)
    }

    #[must_use]
    pub fn get_local_spin_9048(&self, id: CabId) -> Vec3 {
        self.get(id)
            .map_or(Vec3::ZERO, |c| c.substep.omega_body_9048)
    }

    #[must_use]
    pub fn get_lin_force_9084(&self, id: CabId) -> Vec3 {
        self.get(id)
            .map_or(Vec3::ZERO, |c| c.substep.net_force_copy_9084)
    }

    #[must_use]
    pub fn get_ang_torque_9144(&self, id: CabId) -> Vec3 {
        self.get(id)
            .map_or(Vec3::ZERO, |c| c.substep.net_torque_9144)
    }

    /// `Body_Matrix22a4`: `mats8772[2].mul_mat(&mats8772[0])` (`8868 * 8772`).
    #[must_use]
    pub fn matrix_22a4(&self, id: CabId) -> Mat3x4 {
        self.get(id).map_or(Mat3x4::IDENTITY, |c| {
            c.substep.mats8772[2].mul_mat(&c.substep.mats8772[0])
        })
    }

    /// `Body_Matrix2274`: `mats8772[1].mul_mat(&mats8772[4])` (`8820 * 8964`).
    #[must_use]
    pub fn matrix_2274(&self, id: CabId) -> Mat3x4 {
        self.get(id).map_or(Mat3x4::IDENTITY, |c| {
            c.substep.mats8772[1].mul_mat(&c.substep.mats8772[4])
        })
    }

    #[must_use]
    pub fn get_rot_dt_9508(&self, id: CabId) -> f32 {
        self.get(id).map_or(0.0, |c| c.substep.rot_dt_9508)
    }

    // --- Substep pipeline & main step state machine ---

    /// `Body_PrepareSteps` (`vehicle_physics.cpp:1570`).
    pub fn prepare_steps<H: SceneHost>(&mut self, id: CabId, full: i32, host: &mut H) {
        let frame_time = host.frame_time();
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        let nc = clamp_wheels(cab.wheels.wheel_count_3540);
        let out = body_prepare_steps(&BodyPrepareStepsInput {
            full,
            frame_time,
            wheel_count: cab.wheels.wheel_count_3540,
            is_player_10048: cab.engine.is_player_10048 as u16,
            game_mode_10092: cab.engine.game_mode_10092,
            braking_6844: cab.pose.braking_6844,
            mass_9792: cab.pose.mass_9792,
            downforce_9796: cab.pose.downforce_9796,
            drag_front_9800: cab.pose.drag_front_9800,
            drag_side_9804: cab.pose.drag_side_9804,
            proj_speed_3524: cab.pose.proj_speed_3524,
            saved_speed_9240: cab.substep.saved_speed_9240,
            mat2256: cab.pose.mat2256,
            saved_vel_2568: cab.pose.saved_vel_2568,
            saved_spin_3132: cab.pose.saved_spin_3132,
            inertia_8008: cab.pose.inertia_8008,
            total_force_3180: cab.pose.total_force_3180,
            total_torque_3264: cab.pose.total_torque_3264,
            weight_3156: cab.pose.weight_3156,
            mean_normal_196: cab.pose.mean_normal_196,
            ground_normal_208: cab.pose.ground_normal_208,
            ground_forward_2616: cab.pose.ground_forward_2616,
            vel_64: cab.pose.vel_64,
            wind_10484: cab.engine.wind_10484,
            aero_arm_9908: cab.pose.aero_arm_9908,
            axis_z: AXIS_Z,
            airborne_6564: cab.wheels.airborne_6564,
            prev_travel_3576: cab.wheels.prev_travel_3576,
            cur_hubs_100: cab.wheels.wheel_hubs_100,
            prev_hubs_6116: cab.wheels.prev_hubs_6116,
        });
        cab.substep.mats8772 = [
            out.mat8772,
            out.mat8820,
            out.mat8868,
            out.mat8916,
            out.mat8964,
        ];
        cab.substep.mat9700 = out.mat9700;
        cab.substep.vel_9012 = out.vel_9012;
        cab.substep.spin_world_9024 = out.spin_world_9024;
        cab.substep.spin_body_9036 = out.spin_body_9036;
        cab.substep.omega_body_9048 = out.omega_body_9048;
        cab.substep.force_9096 = Vec3::ZERO;
        cab.substep.force_9120 = Vec3::ZERO;
        cab.substep.force_9132 = Vec3::ZERO;
        cab.substep.force_9108 = out.force_9108;
        cab.substep.torque_9168 = out.torque_9168;
        cab.substep.torque_9180 = Vec3::ZERO;
        cab.substep.torque_9192 = Vec3::ZERO;
        cab.substep.travel_9244[..nc].copy_from_slice(&out.travel_9244[..nc]);
        cab.substep.prev_pts_9308[..nc].copy_from_slice(&out.prev_pts_9308[..nc]);
        cab.substep.cur_pts_9404[..nc].copy_from_slice(&out.cur_pts_9404[..nc]);
        cab.substep.frame_dt_9500 = out.frame_dt_9500;
        cab.substep.elapsed_9504 = out.elapsed_9504;
        cab.substep.rot_dt_9508 = out.rot_dt_9508;
        cab.substep.lin_dt_9512 = out.lin_dt_9512;
        cab.substep.step_count_f_9516 = out.step_count_f_9516;
        cab.substep.step_count_9520 = out.step_count_9520;
        cab.substep.step_idx_9524 = out.step_idx_9524;
        cab.pose.proj_speed_3524 = out.proj_speed_3524;
        cab.substep.saved_speed_9240 = out.saved_speed_9240;
        cab.substep.normal_body_9624 = out.normal_body_9624;
        cab.substep.slope_tan_9636 = out.slope_tan_9636;
        cab.substep.slope_dir_9648 = out.slope_dir_9648;
        cab.substep.weight_9684 = out.weight_9684;
        cab.substep.slope_len_9696 = out.slope_len_9696;
        cab.substep.drag_force_9748 = out.drag_force_9748;
        cab.substep.drag_torque_9760 = out.drag_torque_9760;
    }

    /// `Body_Integrate` (`vehicle_physics.cpp:1138`).
    pub fn integrate(&mut self, id: CabId, force: Vec3, torque: Vec3) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        let out = body_integrate(&BodyIntegrateInput {
            lin_dt_9512: cab.substep.lin_dt_9512,
            rot_dt_9508: cab.substep.rot_dt_9508,
            frame_dt_9500: cab.substep.frame_dt_9500,
            braking_6844: cab.pose.braking_6844,
            slide_flag_6586: cab.wheels.air_flags_6580[6] as i8,
            force,
            torque,
            vel_9012: cab.substep.vel_9012,
            ground_normal_208: cab.pose.ground_normal_208,
            inertia_8008: cab.pose.inertia_8008,
            ang_mom_9036: cab.substep.spin_body_9036,
            ang_vel_9048: cab.substep.omega_body_9048,
            body_rot_8868: cab.substep.mats8772[2],
        });
        cab.substep.vel_9012 = out.vel_9012;
        cab.pose.proj_speed_3524 = out.proj_speed_3524;
        cab.substep.spin_body_9036 = out.ang_mom_9036;
        cab.substep.omega_body_9048 = out.ang_vel_9048;
        cab.substep.delta_omega_9060 = out.ang_vel_delta_9060;
        cab.substep.spin_world_9024 = out.world_ang_mom_9024;
    }

    fn update_room_from_query_4e5b22<H: SceneHost>(&mut self, id: CabId, host: &mut H) {
        let Some((room6672, prev_pos, cur_pos)) = self.get(id).map(|cab| {
            (
                cab.pose.room6672,
                Vec3::new(
                    cab.pose.mat2256.m[9],
                    cab.pose.mat2256.m[10],
                    cab.pose.mat2256.m[11],
                ),
                Vec3::new(
                    cab.pose.mat16.m[9],
                    cab.pose.mat16.m[10],
                    cab.pose.mat16.m[11],
                ),
            )
        }) else {
            return;
        };
        if room6672.is_null() {
            return;
        }
        if let Some(hit) = host.query_scene(
            SceneQueryKind::VehicleRayTest,
            None,
            room6672,
            prev_pos,
            cur_pos,
            0.0,
        ) && hit.raw_flags != 0
            && let Some(cab) = self.get_mut(id)
        {
            cab.pose.room244 = hit.hit_node;
        }
    }

    /// `Body_FrameIntegrate` (`vehicle_physics.cpp:1652`).
    pub fn frame_integrate<H: SceneHost>(
        &mut self,
        id: CabId,
        dt: f32,
        catalog: &CarCatalog,
        host: &mut H,
    ) {
        let Some((vel_9012, spin_9024, mat8868)) = self.get_mut(id).map(|cab| {
            let out = body_frame_integrate(&BodyFrameIntegrateInput {
                dt,
                mass_9792: cab.pose.mass_9792,
                contact_count_10176: cab.engine.contact_count_10176,
                push_count_10180: cab.engine.push_count_10180,
                saved_vel_2568: cab.pose.saved_vel_2568,
                weight_3156: cab.pose.weight_3156,
                spin_76: cab.pose.world_spin_76,
                inertia_8008: cab.pose.inertia_8008,
                delta_omega_9060: cab.substep.delta_omega_9060,
                ground_normal_208: cab.pose.ground_normal_208,
                mat2256: cab.pose.mat2256,
                mat2352: cab.pose.mat2352,
                contact_pts_10184: cab.engine.contact_pts_10184,
                contact_forces_a_10244: cab.engine.contact_forces_a_10244,
                contact_forces_b_10304: cab.engine.contact_forces_b_10304,
                push_a_10364: cab.engine.push_a_10364,
                push_b_10424: cab.engine.push_b_10424,
            });
            cab.substep.mats8772 = [
                out.mat8772,
                out.mat8820,
                out.mat8868,
                out.mat8916,
                out.mat8964,
            ];
            cab.substep.mat9700 = out.mat9700;
            cab.substep.vel_9012 = out.vel_9012;
            cab.substep.spin_world_9024 = out.spin_world_9024;
            cab.substep.spin_body_9036 = out.spin_body_9036;
            cab.substep.omega_body_9048 = out.omega_body_9048;
            cab.substep.delta_omega_9060 = out.delta_omega_9060;
            cab.substep.normal_body_9624 = out.normal_body_9624;
            (out.vel_9012, out.spin_world_9024, out.mat8868)
        }) else {
            return;
        };
        self.set_position(id, vel_9012, host);
        self.set_velocity(id, spin_9024);
        if let Some(cab) = self.get_mut(id) {
            cab.pose.mat16 = mat8868;
        }
        self.update_room_from_query_4e5b22(id, host);
        self.rebuild(id, catalog);
        self.save_state(id);
        self.save_vec88(id);
    }

    fn report_substep_diag<H: SceneHost>(
        diag: &BodySubStepDiag,
        wheel_count: i32,
        mass_9792: f32,
        host: &mut H,
    ) {
        if diag.tyre_check_mask != 0 {
            let k = mass_9792 * 1000.0;
            let nc = clamp_wheels(wheel_count);
            for i in 0..nc {
                if (diag.tyre_check_mask & (1_u8 << i)) != 0 {
                    check_point_xy(diag.tyre_check_forces[i], k, "Tyre_Forces", host);
                }
            }
        }
        if (diag.impulse_diag_flags & MPI_DIAG_RATIO_OUT_OF_RANGE) != 0 {
            host.on_fatal(&format!(
                "Body_MovingPointImpulse ratio out of range: r296={}",
                diag.impulse_diag_vals[0]
            ));
        }
        if (diag.impulse_diag_flags & MPI_DIAG_ENERGY_RATIO_OVERFLOW) != 0 {
            host.on_fatal("Body_MovingPointImpulse energy ratio overflow (> 1.01)");
        }
    }

    /// `Body_SubStep` (`vehicle_physics.cpp:3754`).
    pub fn sub_step<H: SceneHost>(&mut self, id: CabId, _mode: i32, host: &mut H) -> bool {
        let frame_dt = host.frame_time();
        let game_time = host.game_time();
        let g = &self.globals;
        let (puncture_scale, lateral_scale, damp_rebound, damp_bump) = (
            g.puncture_scale,
            g.lateral_scale,
            g.damp_rebound,
            g.damp_bump,
        );
        let Some(cab) = self.get_mut(id) else {
            return false;
        };
        let nc = clamp_wheels(cab.wheels.wheel_count_3540);
        let mut cur_wheel_touching = [0_u16; MAX_WHEELS];
        let mut prev_wheel_touching = [0_u16; MAX_WHEELS];
        let mut cur_wheel_point = [Vec3::ZERO; MAX_WHEELS];
        let mut cur_wheel_normal = [Vec3::ZERO; MAX_WHEELS];
        let mut prev_wheel_point = [Vec3::ZERO; MAX_WHEELS];
        let mut prev_wheel_normal = [Vec3::ZERO; MAX_WHEELS];
        let mut wheel_mat = [SubStepWheelMaterial::default(); MAX_WHEELS];
        for i in 0..nc {
            cur_wheel_touching[i] = cab.wheels.wheels[i].touching;
            prev_wheel_touching[i] = cab.wheels.prev_wheels[i].touching;
            cur_wheel_point[i] = cab.wheels.wheels[i].point;
            cur_wheel_normal[i] = cab.wheels.wheels[i].normal;
            prev_wheel_point[i] = cab.wheels.prev_wheels[i].point;
            prev_wheel_normal[i] = cab.wheels.prev_wheels[i].normal;
            let q = &cab.wheels.wheel_queries[i];
            let wz = material_water_height(q.material);
            wheel_mat[i] = SubStepWheelMaterial {
                has_material: q.material.is_some(),
                mat_kind: q.material.map_or(0, |m| m.kind1),
                has_water_height: wz.is_some(),
                water_surface_z: wz.unwrap_or(0.0),
                hit_z: q.point.z,
                wear_level: cab.wear.wear_ramps[3 + i].level,
                wear_max_level: cab.wear.wear_ramps[3 + i].max_level,
                wear_frac: cab.wear.wear_ramps[3 + i].frac,
            };
        }

        let inp = BodySubStepInput {
            wheel_count: cab.wheels.wheel_count_3540,
            mode_9784: cab.substep.mode_9784,
            full_sim_10088: cab.engine.full_sim_10088,
            game_mode_10092: cab.engine.game_mode_10092,
            frozen_10104: cab.engine.hitch_mode_10104,
            droop_mode_16204: cab.wear.ramps[2].range,
            contact_count_10176: cab.engine.contact_count_10176,
            push_count_10180: cab.engine.push_count_10180,
            step_count_9520: cab.substep.step_count_9520,
            frame_dt,
            game_time,
            puncture_scale_674444: puncture_scale,
            lateral_scale_674404: lateral_scale,
            damp_rebound_674454: damp_rebound,
            damp_bump_674450: damp_bump,
            mass_9792: cab.pose.mass_9792,
            water_drag_coeff_13492: cab.snap.water_drag_coeff_13492,
            rear_track_8056: cab.pose.track_rear_8056,
            wheelbase_8032: cab.pose.wheelbase_8032,
            steer_angle_6688: cab.pose.steer_angle_6688,
            inner_angle_6692: cab.pose.inner_angle_6692,
            sin_outer_6736: cab.pose.sin_outer_6736,
            sin_inner_6740: cab.pose.sin_inner_6740,
            sin_diff_6744: cab.pose.sin_diff_6744,
            brake_pedal_10716: cab.engine.brake_10716,
            drive_force_7316: cab.drivetrain.drive_force_7316,
            abs_fitted: cab.engine.abs_fitted,
            rot_dt_9508: cab.substep.rot_dt_9508,
            lin_dt_9512: cab.substep.lin_dt_9512,
            frame_dt_9500: cab.substep.frame_dt_9500,
            axis_y: AXIS_Y,
            axis_z: AXIS_Z,
            mat16_row1: Vec3::new(
                cab.pose.mat16.m[3],
                cab.pose.mat16.m[4],
                cab.pose.mat16.m[5],
            ),
            inv_frame_2304: cab.pose.mat2304,
            steer_mat_8196: cab.pose.mat8196,
            ground_normal_208: cab.pose.ground_normal_208,
            ground_forward_2616: cab.pose.ground_forward_2616,
            extra_vel_2580: cab.pose.extra_vel_2580,
            gravity_3392: cab.pose.gravity_3392,
            weight_9684: cab.substep.weight_9684,
            drag_force_9748: cab.substep.drag_force_9748,
            drag_torque_9760: cab.substep.drag_torque_9760,
            inertia_8008: cab.pose.inertia_8008,
            inv_inertia_8020: cab.pose.inv_inertia_8020,
            water_spin_damp_3288: cab.pose.water_spin_damp_3288,
            contact_pts_10184: cab.engine.contact_pts_10184,
            contact_forces_a_10244: cab.engine.contact_forces_a_10244,
            contact_forces_b_10304: cab.engine.contact_forces_b_10304,
            push_a_10364: cab.engine.push_a_10364,
            push_b_10424: cab.engine.push_b_10424,
            driving_7092: cab.wheels.driving_7092,
            steered_7124: cab.wheels.steered_7124,
            spring_len_7028: cab.wheels.wheel_radii_7028,
            drive_load_7320: cab.wheels.drive_load_7320,
            rest_load_7484: cab.wheels.rest_load_7484,
            spring_rest_8060: cab.wheels.spring_rest_8060,
            spring_max_8092: cab.wheels.spring_max_8092,
            stiffness_8124: cab.wheels.stiffness_8124,
            surface_grip_9840: cab.wheels.surface_grip_9840,
            rough_load_9872: cab.wheels.rough_load_9872,
            normal_load_3360: cab.wheels.normal_load_3360,
            arm_drop_3944: cab.wheels.arm_drop_3944,
            hubs_7356: cab.wheels.hubs_7356,
            body_contacts_6212: cab.wheels.body_contacts_6212,
            prev_pts_9308: cab.substep.prev_pts_9308,
            cur_pts_9404: cab.substep.cur_pts_9404,
            cur_wheel_touching,
            prev_wheel_touching,
            cur_wheel_point,
            cur_wheel_normal,
            prev_wheel_point,
            prev_wheel_normal,
            wheel_mat,
        };

        let mut st = BodySubStepState {
            step_idx_9524: cab.substep.step_idx_9524,
            elapsed_9504: cab.substep.elapsed_9504,
            braking_6844: cab.pose.braking_6844,
            hit_steer_15368: cab.snap.hit_steer_15368,
            last_hit_step_15372: cab.snap.last_hit_step_15372,
            puncture_flag_15492: cab.snap.puncture_flag_15492,
            speed_3520: cab.pose.speed_3520,
            proj_speed_3524: cab.pose.proj_speed_3524,
            fwd_speed_3528: cab.pose.fwd_speed_3528,
            speed_front_3532: cab.pose.speed_front_3532,
            speed_rear_3536: cab.pose.speed_rear_3536,
            accel_mag_3452: cab.pose.accel_mag_3452,
            all_airborne_6580: cab.wheels.air_flags_6580[0],
            any_airborne_6586: cab.wheels.air_flags_6580[6],
            grip_flags: cab.wheels.grip_flags,
            vel_64: cab.pose.vel_64,
            saved_vel_2568: cab.pose.saved_vel_2568,
            lean_vel_220: cab.pose.lean_vel_220,
            lean_spin_232: cab.pose.lean_spin_232,
            proj_vel_2544: cab.pose.proj_vel_2544,
            vel_dir_2556: cab.pose.move_dir_2556,
            fwd_vel_2592: cab.pose.fwd_vel_2592,
            eff_grav_3416: cab.pose.eff_grav_3416,
            total_force_3180: cab.pose.total_force_3180,
            tyre_force_3192: cab.pose.tyre_force_3192,
            zero_3108: cab.pose.zero_3108,
            water_damp_3216: cab.pose.water_damp_3216,
            contact_force_3228: cab.pose.contact_force_3228,
            total_torque_3264: cab.pose.total_torque_3264,
            tyre_torque_3276: cab.pose.tyre_torque_3276,
            contact_torque_3300: cab.pose.contact_torque_3300,
            mat8868: cab.substep.mats8772[2],
            mat8916: cab.substep.mats8772[3],
            mat8964: cab.substep.mats8772[4],
            mat9700: cab.substep.mat9700,
            vel_9012: cab.substep.vel_9012,
            spin_world_9024: cab.substep.spin_world_9024,
            spin_body_9036: cab.substep.spin_body_9036,
            omega_body_9048: cab.substep.omega_body_9048,
            delta_omega_9060: cab.substep.delta_omega_9060,
            net_force_9072: cab.substep.net_force_9072,
            net_force_copy_9084: cab.substep.net_force_copy_9084,
            force_9096: cab.substep.force_9096,
            force_9108: cab.substep.force_9108,
            force_9120: cab.substep.force_9120,
            force_9132: cab.substep.force_9132,
            net_torque_9144: cab.substep.net_torque_9144,
            contact_torque_9156: cab.substep.contact_torque_9156,
            torque_9168: cab.substep.torque_9168,
            torque_9180: cab.substep.torque_9180,
            torque_9192: cab.substep.torque_9192,
            torque_9204: cab.substep.torque_9204,
            torque_9216: cab.substep.torque_9216,
            torque_9228: cab.substep.torque_9228,
            normal_body_9624: cab.substep.normal_body_9624,
            airborne_6564: cab.wheels.airborne_6564,
            wheel_slip_6596: cab.wheels.wheel_slip_6596,
            locked_6612: cab.wheels.locked_6612,
            punctured_9920: cab.wheels.punctured_9920,
            puncture_time_9952: cab.wheels.puncture_time_9952,
            hit_impulse_15336: cab.snap.hit_impulse_15336,
            spring_force_8740: cab.substep.spring_force_8740,
            travel_9244: cab.substep.travel_9244,
            prev_travel_9276: cab.substep.prev_travel_9276,
            grip_limit_3328: cab.wheels.grip_limit_3328,
            wheel_spin_3772: cab.wheels.wheel_spin_3772,
            drag_scalar_3816: cab.wheels.drag_scalar_3816,
            speed_6500: cab.wheels.speed_6500,
            slope_speed_6532: cab.wheels.slope_speed_6532,
            slip_angle_6704: cab.wheels.slip_angle_6704,
            slip_sin_6748: cab.wheels.slip_sin_6748,
            slip_cos_6780: cab.wheels.slip_cos_6780,
            roll_dir_2628: cab.wheels.roll_dir_2628,
            wheel_fwd_2724: cab.wheels.wheel_fwd_2724,
            slip_side_2820: cab.wheels.slip_side_2820,
            wheel_side_2916: cab.wheels.wheel_side_2916,
            drag_vec_3848: cab.wheels.drag_vec_3848,
            contact_vel_6308: cab.wheels.contact_vel_6308,
            contact_dir_6404: cab.wheels.contact_dir_6404,
            drive_force_8340: cab.wheels.drive_force_8340,
            side_force_8436: cab.wheels.side_force_8436,
            fwd_force_8532: cab.wheels.fwd_force_8532,
            brake_force_8628: cab.wheels.brake_force_8628,
            wheel_pts_9528: cab.substep.wheel_pts_9528,
        };

        let (more, diag) = body_sub_step(&inp, &mut st);
        let mass_9792 = cab.pose.mass_9792;
        let wheel_count = cab.wheels.wheel_count_3540;

        cab.substep.mats8772[2] = st.mat8868;
        cab.substep.mats8772[3] = st.mat8916;
        cab.substep.mats8772[4] = st.mat8964;
        cab.substep.mat9700 = st.mat9700;
        cab.substep.step_idx_9524 = st.step_idx_9524;
        cab.substep.elapsed_9504 = st.elapsed_9504;
        cab.pose.braking_6844 = st.braking_6844;
        cab.snap.hit_steer_15368 = st.hit_steer_15368;
        cab.snap.last_hit_step_15372 = st.last_hit_step_15372;
        cab.snap.puncture_flag_15492 = st.puncture_flag_15492;
        cab.pose.speed_3520 = st.speed_3520;
        cab.pose.proj_speed_3524 = st.proj_speed_3524;
        cab.pose.fwd_speed_3528 = st.fwd_speed_3528;
        cab.pose.speed_front_3532 = st.speed_front_3532;
        cab.pose.speed_rear_3536 = st.speed_rear_3536;
        cab.pose.accel_mag_3452 = st.accel_mag_3452;
        cab.pose.vel_64 = st.vel_64;
        cab.pose.saved_vel_2568 = st.saved_vel_2568;
        cab.pose.lean_vel_220 = st.lean_vel_220;
        cab.pose.lean_spin_232 = st.lean_spin_232;
        cab.pose.proj_vel_2544 = st.proj_vel_2544;
        cab.pose.move_dir_2556 = st.vel_dir_2556;
        cab.pose.fwd_vel_2592 = st.fwd_vel_2592;
        cab.pose.eff_grav_3416 = st.eff_grav_3416;
        cab.pose.total_force_3180 = st.total_force_3180;
        cab.pose.tyre_force_3192 = st.tyre_force_3192;
        cab.pose.zero_3108 = st.zero_3108;
        cab.pose.water_damp_3216 = st.water_damp_3216;
        cab.pose.contact_force_3228 = st.contact_force_3228;
        cab.pose.total_torque_3264 = st.total_torque_3264;
        cab.pose.tyre_torque_3276 = st.tyre_torque_3276;
        cab.pose.contact_torque_3300 = st.contact_torque_3300;
        cab.substep.vel_9012 = st.vel_9012;
        cab.substep.spin_world_9024 = st.spin_world_9024;
        cab.substep.spin_body_9036 = st.spin_body_9036;
        cab.substep.omega_body_9048 = st.omega_body_9048;
        cab.substep.delta_omega_9060 = st.delta_omega_9060;
        cab.substep.net_force_9072 = st.net_force_9072;
        cab.substep.net_force_copy_9084 = st.net_force_copy_9084;
        cab.substep.force_9096 = st.force_9096;
        cab.substep.force_9108 = st.force_9108;
        cab.substep.force_9120 = st.force_9120;
        cab.substep.force_9132 = st.force_9132;
        cab.substep.net_torque_9144 = st.net_torque_9144;
        cab.substep.contact_torque_9156 = st.contact_torque_9156;
        cab.substep.torque_9168 = st.torque_9168;
        cab.substep.torque_9180 = st.torque_9180;
        cab.substep.torque_9192 = st.torque_9192;
        cab.substep.torque_9204 = st.torque_9204;
        cab.substep.torque_9216 = st.torque_9216;
        cab.substep.torque_9228 = st.torque_9228;
        cab.substep.normal_body_9624 = st.normal_body_9624;
        cab.wheels.locked_6612 = st.locked_6612;
        cab.wheels.punctured_9920 = st.punctured_9920;
        cab.wheels.puncture_time_9952 = st.puncture_time_9952;
        cab.snap.hit_impulse_15336 = st.hit_impulse_15336;
        cab.substep.spring_force_8740 = st.spring_force_8740;
        cab.substep.travel_9244 = st.travel_9244;
        cab.substep.prev_travel_9276 = st.prev_travel_9276;
        cab.wheels.grip_limit_3328 = st.grip_limit_3328;
        cab.wheels.wheel_spin_3772 = st.wheel_spin_3772;
        cab.wheels.drag_scalar_3816 = st.drag_scalar_3816;
        cab.wheels.speed_6500 = st.speed_6500;
        cab.wheels.slope_speed_6532 = st.slope_speed_6532;
        cab.wheels.slip_angle_6704 = st.slip_angle_6704;
        cab.wheels.slip_sin_6748 = st.slip_sin_6748;
        cab.wheels.slip_cos_6780 = st.slip_cos_6780;
        cab.wheels.roll_dir_2628 = st.roll_dir_2628;
        cab.wheels.wheel_fwd_2724 = st.wheel_fwd_2724;
        cab.wheels.slip_side_2820 = st.slip_side_2820;
        cab.wheels.wheel_side_2916 = st.wheel_side_2916;
        cab.wheels.drag_vec_3848 = st.drag_vec_3848;
        cab.wheels.contact_vel_6308 = st.contact_vel_6308;
        cab.wheels.contact_dir_6404 = st.contact_dir_6404;
        cab.wheels.drive_force_8340 = st.drive_force_8340;
        cab.wheels.side_force_8436 = st.side_force_8436;
        cab.wheels.fwd_force_8532 = st.fwd_force_8532;
        cab.wheels.brake_force_8628 = st.brake_force_8628;
        cab.substep.wheel_pts_9528 = st.wheel_pts_9528;
        cab.wheels.airborne_6564 = st.airborne_6564;
        cab.wheels.wheel_slip_6596 = st.wheel_slip_6596;
        cab.wheels.grip_flags = st.grip_flags;
        cab.wheels.air_flags_6580[0] = st.all_airborne_6580;
        cab.wheels.air_flags_6580[6] = st.any_airborne_6586;

        Self::report_substep_diag(&diag, wheel_count, mass_9792, host);
        more
    }

    /// `Body_4fc8b0` (`vehicle_physics.cpp:361`).
    pub fn sub_step_dispatch<H: SceneHost>(&mut self, id: CabId, host: &mut H) -> bool {
        let Some(mode) = self.get(id).map(|c| c.substep.mode_9784) else {
            return false;
        };
        if mode == 2 {
            self.sub_step(id, 0, host)
        } else if mode == 3 {
            self.sub_step(id, 1, host)
        } else {
            false
        }
    }

    /// `Body_EndSteps` (`vehicle_physics.cpp:2877`).
    pub fn end_steps<H: SceneHost>(&mut self, id: CabId, keep: i32, host: &mut H) {
        let game_frame_time = host.frame_time() as f32;
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        let nc = clamp_wheels(cab.wheels.wheel_count_3540);
        let out = body_end_steps(&BodyEndStepsInput {
            keep,
            game_frame_time,
            wheel_count: cab.wheels.wheel_count_3540,
            last_hit_step_15372: cab.snap.last_hit_step_15372,
            step_count_9520: cab.substep.step_count_9520,
            lin_dt_9512: cab.substep.lin_dt_9512,
            frame_dt_9500: cab.substep.frame_dt_9500,
            normal_accel_9788: cab.pose.normal_accel_9788,
            mass_9792: cab.pose.mass_9792,
            axis_y: AXIS_Y,
            axis_z: AXIS_Z,
            ground_normal_208: cab.pose.ground_normal_208,
            inertia_8008: cab.pose.inertia_8008,
            old_omega_88: cab.pose.body_spin_88,
            extra_vel_2580: cab.pose.extra_vel_2580,
            vel_9012: cab.substep.vel_9012,
            spin_world_9024: cab.substep.spin_world_9024,
            spin_body_9036: cab.substep.spin_body_9036,
            omega_body_9048: cab.substep.omega_body_9048,
            delta_omega_9060: cab.substep.delta_omega_9060,
            normal_body_9624: cab.substep.normal_body_9624,
            mat8772: cab.substep.mats8772[0],
            mat8868: cab.substep.mats8772[2],
            mat8916: cab.substep.mats8772[3],
            mat8964: cab.substep.mats8772[4],
            mat9700: cab.substep.mat9700,
            airborne_6564: cab.wheels.airborne_6564,
            travel_9244: cab.substep.travel_9244,
            wheel_pts_9528: cab.substep.wheel_pts_9528,
            spring_force_8740: cab.substep.spring_force_8740,
        });
        if let Some(bad_angle) = out.bad_angle {
            host.on_fatal(&format!(
                "Angle_F2Pi out of range in Body_EndSteps: {bad_angle}"
            ));
        }
        cab.substep.mat9700 = out.mat9700;
        cab.substep.mats8772[2] = out.mat8868;
        cab.substep.mats8772[4] = out.mat8964;
        cab.substep.normal_body_9624 = out.normal_body_9624;
        cab.substep.spin_body_9036 = out.spin_body_9036;
        cab.substep.omega_body_9048 = out.omega_body_9048;
        cab.substep.vel_9012 = out.vel_9012;
        cab.pose.vel_64 = out.vel_64;
        cab.pose.mat16 = out.mat16;
        cab.pose.mat2304 = out.mat2304;
        cab.snap.ang_accel_13240 = out.ang_accel_13240;
        cab.pose.body_spin_88 = out.omega_88;
        cab.pose.world_spin_76 = out.spin_76;
        cab.wheels.spring_3544[..nc].copy_from_slice(&out.spring_3544[..nc]);
        cab.wheels.wheel_hubs_100[..nc].copy_from_slice(&out.wheel_hubs_100[..nc]);
        cab.wheels.normal_load_3360[..nc].copy_from_slice(&out.normal_load_3360[..nc]);
        cab.wheels.load_shares_9808[..nc].copy_from_slice(&out.load_share_9808[..nc]);
    }

    /// `Body_NextFrame` (`vehicle_physics.cpp:2943`).
    pub fn next_frame<H: SceneHost>(&mut self, id: CabId, host: &mut H) -> Mat3x4 {
        let dt = host.frame_time() as f32;
        let lift_scale = self.globals.lift_scale;
        let ease_base = self.globals.ease_base;
        let Some(cab) = self.get_mut(id) else {
            return Mat3x4::IDENTITY;
        };
        let mut wheel_normals = [Vec3::ZERO; MAX_WHEELS];
        for i in 0..MAX_WHEELS {
            wheel_normals[i] = cab.wheels.wheels[i].normal;
        }
        let res = body_next_frame(&BodyNextFrameInput {
            dt,
            wheel_count: cab.wheels.wheel_count_3540,
            all_airborne_6580: cab.wheels.air_flags_6580[0],
            front_air_6581: cab.wheels.air_flags_6580[1],
            left_air_6582: cab.wheels.air_flags_6580[2],
            rear_air_6583: cab.wheels.air_flags_6580[3],
            right_air_6584: cab.wheels.air_flags_6580[4],
            any_air_6586: cab.wheels.air_flags_6580[6],
            max_spring_3640: cab.wheels.max_comp_3640,
            speed_3520: cab.pose.speed_3520,
            mass_9792: cab.pose.mass_9792,
            ground_height_8736: cab.pose.ground_height_8736,
            lift_scale_674458: lift_scale,
            ease_base_67445c: ease_base,
            axis_x: AXIS_X,
            axis_z: AXIS_Z,
            mat16: cab.pose.mat16,
            mat2304: cab.pose.mat2304,
            ground_normal_208: cab.pose.ground_normal_208,
            ground_point_8724: cab.pose.ground_point_8724,
            ground_forward_2616: cab.pose.ground_forward_2616,
            forward_2604: cab.pose.forward_2604,
            saved_vel_2568: cab.pose.saved_vel_2568,
            total_force_3180: cab.pose.total_force_3180,
            tyre_force_3192: cab.pose.tyre_force_3192,
            gravity_3392: cab.pose.gravity_3392,
            airborne_6564: cab.wheels.airborne_6564,
            spring_len_7028: cab.wheels.wheel_radii_7028,
            spring_rest_8060: cab.wheels.spring_rest_8060,
            wheel_comp_3608: cab.wheels.wheel_comp_3608,
            hubs_7356: cab.wheels.hubs_7356,
            wheel_normals,
        });
        if res.write_vel_64 {
            cab.pose.vel_64 = res.vel_64;
        }
        res.out_frame
    }

    /// `Body_PhysicsFrame` (`vehicle_physics.cpp:1080`).
    pub fn physics_frame<H: SceneHost>(&mut self, id: CabId, catalog: &CarCatalog, host: &mut H) {
        let Some(d) = self.get_mut(id).map(|cab| {
            let d = matrix_to_angles(&cab.pose.mat16);
            cab.pose.mat16 = matrix_from_pose(d[0], d[1], d[2], d[3], d[4], d[5]);
            d
        }) else {
            return;
        };
        self.update_room_from_query_4e5b22(id, host);
        if let Some(cab) = self.get_mut(id)
            && cab.wheels.air_flags_6580[0] == 0
        {
            let p = Vec3::new(
                cab.pose.mat16.m[9],
                cab.pose.mat16.m[10],
                cab.pose.mat16.m[11],
            );
            let q = Vec3::new(
                cab.pose.mat2256.m[9],
                cab.pose.mat2256.m[10],
                cab.pose.mat2256.m[11],
            );
            let dx = f64::from(p.x) - f64::from(q.x);
            let dy = f64::from(p.y) - f64::from(q.y);
            let dz = f64::from(p.z) - f64::from(q.z);
            let n = cab.pose.ground_normal_208;
            let cx = (dz * f64::from(n.y) - dy * f64::from(n.z)) as f32;
            let cy = (dx * f64::from(n.z) - dz * f64::from(n.x)) as f32;
            let cz = dy * f64::from(n.x) - dx * f64::from(n.y);
            let e = Vec3::new(
                (f64::from(cy) * f64::from(n.z) - cz * f64::from(n.y)) as f32,
                (cz * f64::from(n.x) - f64::from(cx) * f64::from(n.z)) as f32,
                (f64::from(cx) * f64::from(n.y) - f64::from(cy) * f64::from(n.x)) as f32,
            );
            let len = e.length();
            cab.pose.odometer_3808 += len;
            cab.wear.ramps[2].down(len as f32);
        }
        self.update_contacts(id);
        self.body_step(id, &d, catalog, host);
        if self.is_tipped(id) {
            if let Some(cab) = self.get_mut(id) {
                let nc = clamp_wheels(cab.wheels.wheel_count_3540);
                cab.wheels.spring_3544[..nc].copy_from_slice(&cab.wheels.spring_max_8092[..nc]);
                cab.snap.tipped_13124 = 1;
            }
            return;
        }
        if let Some(cab) = self.get_mut(id) {
            let n_c = cab
                .engine
                .contact_count_10176
                .clamp(0, MAX_BODY_CONTACTS as i32) as usize;
            for i in 0..n_c {
                cab.engine.contact_forces_a_10244[i] = Vec3::ZERO;
                cab.engine.contact_forces_b_10304[i] = Vec3::ZERO;
            }
            let n_p = cab.engine.push_count_10180.clamp(0, MAX_BODY_PUSHES as i32) as usize;
            for i in 0..n_p {
                cab.engine.push_a_10364[i] = Vec3::ZERO;
                cab.engine.push_b_10424[i] = Vec3::ZERO;
            }
            cab.engine.contact_count_10176 = 0;
            cab.engine.push_count_10180 = 0;
        }
    }

    /// `Car_PedalStep` (`vehicle_physics.cpp:4059`): updates pedals, updates `globals.pd_scale`
    /// when flagged, runs `car_drive_step`, then clears per-frame gear/gravel/puncture requests.
    pub fn pedal_step<H: SceneHost>(
        &mut self,
        id: CabId,
        catalog: &CarCatalog,
        histories: &mut HistoryRegistry,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        let game_time = host.game_time();
        let frame_dt = host.frame_time() as f32;
        let pd_scale = self.globals.pd_scale;
        let Some(out) = self.get(id).map(|cab| {
            openkor_physics::vehicle_physics::car_pedal_step(
                &openkor_physics::vehicle_physics::CarPedalStepInput {
                    frame_dt,
                    game_time,
                    key_up_9986: cab.engine.key_up_9986,
                    key_down_9987: cab.engine.key_down_9987,
                    key_hold_9985: cab.engine.key_hold_9985,
                    prev_hold_6944: cab.drivetrain.prev_hold_6944,
                    is_player_10048: cab.engine.is_player_10048 as u16,
                    flag_10060: cab.engine.flag_10060,
                    cruise_9990: cab.engine.cruise_9990,
                    cruise_target_10012: cab.engine.cruise_target_10012,
                    pedal_sens_10020: cab.engine.pedal_sens_10020,
                    grip_ease_10024: cab.engine.grip_ease_10024,
                    pedal_10720: cab.engine.pedal_10720,
                    cruise_easing_10728: cab.engine.cruise_easing_10728,
                    fwd_speed_3528: cab.pose.fwd_speed_3528,
                    speed_3520: cab.pose.speed_3520,
                    mean_grip_9904: cab.pose.mean_grip_9904,
                    steer_k_9788: cab.pose.normal_accel_9788,
                    wheelbase_8032: cab.pose.wheelbase_8032,
                    time_up_10032: cab.engine.time_up_10032,
                    time_down_10040: cab.engine.time_down_10040,
                    saved_up_6936: cab.drivetrain.saved_up_6936,
                    saved_down_6940: cab.drivetrain.saved_down_6940,
                    rev_state_10008: cab.engine.rev_state_10008,
                    rev_key_10010: cab.engine.rev_key_10010,
                    brake_key_10006: cab.engine.brake_key_10006 as u16,
                    pd_scale_67484c: pd_scale,
                },
            )
        }) else {
            return;
        };

        if out.write_pd_scale_67484c {
            self.globals.pd_scale = out.pd_scale_67484c;
        }
        if let Some(cab) = self.get_mut(id) {
            cab.engine.time_up_10032 = out.time_up_10032;
            cab.engine.time_down_10040 = out.time_down_10040;
            cab.engine.cruise_target_10012 = out.cruise_target_10012;
            cab.engine.pedal_10720 = out.pedal_10720;
            cab.engine.cruise_easing_10728 = out.cruise_easing_10728;
            cab.drivetrain.saved_up_6936 = out.saved_up_6936;
            cab.drivetrain.saved_down_6940 = out.saved_down_6940;
            cab.drivetrain.prev_hold_6944 = out.prev_hold_6944;
            cab.snap.brake_active_15440 = out.brake_active_15440;
            cab.engine.rev_state_10008 = out.rev_state_10008;
            cab.engine.brake_key_10006 = out.brake_key_10006 as i16;
        }

        self.car_drive_step(id, catalog, histories, startup, host);

        if let Some(cab) = self.get_mut(id) {
            cab.engine.gear_req_10054 = 0;
            cab.snap.gravel_hit_15448 = 0;
            cab.snap.gravel_impulse_15452 = Vec3::ZERO;
            cab.snap.puncture_flag_15492 = 0;
        }
    }

    /// `Body_StartSteps` (`vehicle_physics.cpp:3358`).
    pub fn start_steps<H: SceneHost>(
        &mut self,
        id: CabId,
        catalog: &CarCatalog,
        histories: &mut HistoryRegistry,
        startup: &StartupRuntime,
        host: &mut H,
    ) -> i32 {
        let dt = host.frame_time() as f32;
        let gt = host.game_time();
        let now = gt as f32;
        let triggers_active = {
            let Some(cab) = self.get_mut(id) else {
                return -1;
            };
            cab.pose.elapsed_12 = (gt - f64::from(cab.pose.spawn_time_8)) as f32;
            cab.snap.random_step_flag_15496 = 0;
            cab.engine.triggers_active_10116 != 0
        };
        if triggers_active {
            self.step_noise_triggers(id, host);
        }
        let gt2 = host.game_time();
        let puncture_scale = self.globals.puncture_scale;
        let mut puncture_updates = [None; MAX_WHEELS];
        if let Some(cab) = self.get_mut(id) {
            cab.drivetrain.fuel_15316 = (gt2 - f64::from(cab.drivetrain.fuel_ref_time_6112)) as f32;
            cab.snap.puncture_flag_15492 = 0;
            cab.snap.gravel_hit_15448 = 0;
            cab.snap.gravel_impulse_15452 = Vec3::ZERO;
            for (i, slot) in puncture_updates.iter_mut().enumerate() {
                if cab.wheels.punctured_9920[i] == 0 {
                    continue;
                }
                let t = cab.wheels.puncture_time_9952[i];
                if gt_or_unordered(f64::from(puncture_scale) + f64::from(t), f64::from(now)) {
                    *slot =
                        Some(((f64::from(now) - f64::from(t)) / f64::from(puncture_scale)) as f32);
                } else {
                    cab.wheels.punctured_9920[i] = 0;
                    *slot = Some(1.0);
                }
            }
        }
        for (i, val) in puncture_updates.into_iter().enumerate() {
            if let Some(v) = val {
                self.set_setting(id, 3 + i, v);
            }
        }

        self.check_damage(id, startup, host);
        self.pedal_step(id, catalog, histories, startup, host);

        let should_reset_upright = {
            let Some(cab) = self.get_mut(id) else {
                return -1;
            };
            if cab.snap.tipped_13124 != 0 && cab.engine.upright_reset_10056 == 0 {
                return -1;
            }
            let f = f64::from(cab.pose.mass_9792);
            cab.pose.weight_3156 = Vec3::new(
                (f * f64::from(cab.pose.gravity_3392.x)) as f32,
                (f * f64::from(cab.pose.gravity_3392.y)) as f32,
                (f * f64::from(cab.pose.gravity_3392.z)) as f32,
            );
            if cab.engine.upright_reset_10056 != 0 {
                cab.snap.tipped_13124 = 0;
                cab.engine.upright_reset_10056 = 0;
                cab.engine.cruise_target_10012 = 0.0;
                cab.engine.pedal_10720 = 0.0;
                cab.engine.i10016 = 0;
                cab.engine.brake_10716 = 0.0;
                cab.engine.throttle_10712 = DEFAULT_THROTTLE_IDLE;
                cab.engine.cruise_easing_10728 = 0;
                true
            } else {
                false
            }
        };
        if should_reset_upright {
            self.reset_engine(id, host);
        }

        self.save_all(id);
        self.update_contacts(id);

        let steer = self.steer_angle(id) as f32;
        let steer_mat = {
            let Some(cab) = self.get_mut(id) else {
                return -1;
            };
            let m = &cab.pose.mat2304.m;
            let nc = clamp_wheels(cab.wheels.wheel_count_3540);
            for i in 0..nc {
                cab.wheels.grip_limit_3328[i] = 0.0;
                cab.wheels.side_force_8436[i] = Vec3::ZERO;
                let p = cab.wheels.wheel_hubs_100[i];
                cab.wheels.body_contacts_6212[i] = Vec3::new(
                    (f64::from(m[6]) * f64::from(p.z)
                        + f64::from(m[0]) * f64::from(p.x)
                        + f64::from(m[3]) * f64::from(p.y)
                        + f64::from(m[9])) as f32,
                    (f64::from(p.z) * f64::from(m[7])
                        + f64::from(m[1]) * f64::from(p.x)
                        + f64::from(m[4]) * f64::from(p.y)
                        + f64::from(m[10])) as f32,
                    (f64::from(p.y) * f64::from(m[5])
                        + f64::from(p.z) * f64::from(m[8])
                        + f64::from(m[2]) * f64::from(p.x)
                        + f64::from(m[11])) as f32,
                );
                cab.wheels.wheel_slip_6596[i] = 0;
            }
            let n = cab.pose.ground_normal_208;
            cab.pose.local_normal_4104 = Vec3::new(
                (f64::from(m[3]) * f64::from(n.y)
                    + f64::from(m[6]) * f64::from(n.z)
                    + f64::from(m[0]) * f64::from(n.x)) as f32,
                (f64::from(m[4]) * f64::from(n.y)
                    + f64::from(m[7]) * f64::from(n.z)
                    + f64::from(m[1]) * f64::from(n.x)) as f32,
                (f64::from(m[5]) * f64::from(n.y)
                    + f64::from(m[8]) * f64::from(n.z)
                    + f64::from(m[2]) * f64::from(n.x)) as f32,
            );
            cab.pose.steer_angle_6688 = steer;
            Mat3x4::look_at(Vec3::ZERO, n, steer)
        };
        self.steering_update(id);
        if let Some(cab) = self.get_mut(id) {
            cab.pose.mat8196 = steer_mat;
        }
        self.step_frames_with_steer(id, &steer_mat);
        self.update_grip(id);
        self.slope_lean(id);

        let loads = {
            let Some(cab) = self.get_mut(id) else {
                return -1;
            };
            cab.pose.steer_tan_6676 = STEER_TAN_CLAMP;
            let sa = f64::from(cab.pose.steer_angle_6688);
            if (sa - HALF_PI_RETAIL).abs() > PB_0_01_F64 {
                cab.pose.steer_tan_6676 = (sa.sin() / sa.cos()) as f32;
            }
            cab.wheels.normal_load_3360
        };
        self.tyre_forces(id, &loads, host);
        let mf = self.mean_slip_front(id) as f32;
        let mr = self.mean_slip_rear(id) as f32;
        if let Some(cab) = self.get_mut(id) {
            cab.pose.mean_slip_front_6696 = mf;
            cab.pose.mean_slip_rear_6700 = mr;
        }
        self.wheels_frame_spin(id, host);

        let (mut fv, mut tv) = self.wheels_force_torque(id);
        let (mut proj_vel, spin76, h) =
            self.get(id).map_or((Vec3::ZERO, Vec3::ZERO, 0.0_f32), |c| {
                let h = f64::from(dt)
                    / ((f64::from(c.substep.frame_dt_9500) * SS_33_333_F64).floor() + 1.0);
                (c.pose.proj_vel_2544, c.pose.world_spin_76, h as f32)
            });
        self.limit_change(id, &mut fv, &mut tv, &mut proj_vel, spin76, h);
        if let Some(cab) = self.get_mut(id) {
            cab.pose.proj_vel_2544 = proj_vel;
        }

        let (do_reset_motion, do_step_vectors) = self.get(id).map_or((false, false), |cab| {
            if cab.wheels.air_flags_6580[0] != 0 {
                return (false, false);
            }
            let nc = clamp_wheels(cab.wheels.wheel_count_3540);
            let mut sum3 = Vec3::ZERO;
            let mut load = 0.0_f32;
            for i in 0..nc {
                load = (f64::from(load) + f64::from(cab.wheels.speed_6500[i])) as f32;
                sum3 += cab.wheels.contact_vel_6308[i];
            }
            let len = sum3.length() as f32;
            let rm = cab.pose.braking_6844 != 0 && f64::from(cab.pose.proj_speed_3524) < PB_0_5_F64;
            let sv = f64::from(len) + f64::from(len) < f64::from(load)
                && f64::from(cab.pose.body_spin_88.z).abs() < PB_0_5_F64;
            (rm, sv)
        });
        if do_reset_motion {
            fv = Vec3::ZERO;
            self.reset_motion(id);
        }
        if do_step_vectors {
            tv = Vec3::ZERO;
            self.step_vectors(id);
        }

        if let Some(cab) = self.get_mut(id) {
            let nc = clamp_wheels(cab.wheels.wheel_count_3540);
            for i in 0..nc {
                let a = cab.wheels.drive_force_8340[i];
                let r = cab.wheels.wheels[i].normal;
                let c0 = f64::from(r.y) * f64::from(a.z) - f64::from(r.z) * f64::from(a.y);
                let c1 = f64::from(a.x) * f64::from(r.z) - f64::from(r.x) * f64::from(a.z);
                let c2 = f64::from(a.y) * f64::from(r.x) - f64::from(a.x) * f64::from(r.y);
                cab.wheels.proj_drive_8244[i] = Vec3::new(
                    (c1 * f64::from(r.z) - c2 * f64::from(r.y)) as f32,
                    (c2 * f64::from(r.x) - c0 * f64::from(r.z)) as f32,
                    (c0 * f64::from(r.y) - c1 * f64::from(r.x)) as f32,
                );
            }
            cab.pose.contact_force_3228 = Vec3::ZERO;
            cab.pose.contact_torque_3300 = Vec3::ZERO;
            let m = &cab.pose.mat2304.m;
            for i in 0..nc {
                let v = cab.wheels.proj_drive_8244[i];
                cab.pose.contact_force_3228 += v;
                let x = f64::from(m[6]) * f64::from(v.z)
                    + f64::from(m[0]) * f64::from(v.x)
                    + f64::from(m[3]) * f64::from(v.y);
                let y = f64::from(m[1]) * f64::from(v.x)
                    + f64::from(m[7]) * f64::from(v.z)
                    + f64::from(m[4]) * f64::from(v.y);
                let z = f64::from(m[2]) * f64::from(v.x)
                    + f64::from(v.z) * f64::from(m[8])
                    + f64::from(v.y) * f64::from(m[5]);
                let w = cab.wheels.body_contacts_6212[i];
                cab.pose.contact_torque_3300 += Vec3::new(
                    (z * f64::from(w.y) - y * f64::from(w.z)) as f32,
                    (x * f64::from(w.z) - z * f64::from(w.x)) as f32,
                    (y * f64::from(w.x) - x * f64::from(w.y)) as f32,
                );
            }

            let ax = f64::from(fv.x) + f64::from(cab.pose.contact_force_3228.x);
            let ay = (f64::from(fv.y) + f64::from(cab.pose.contact_force_3228.y)) as f32;
            let az = (f64::from(fv.z) + f64::from(cab.pose.contact_force_3228.z)) as f32;
            let bx = ax + f64::from(cab.pose.water_damp_3216.x);
            let by = (f64::from(ay) + f64::from(cab.pose.water_damp_3216.y)) as f32;
            let bz = (f64::from(az) + f64::from(cab.pose.water_damp_3216.z)) as f32;
            cab.pose.total_force_3180 = Vec3::new(
                (bx + f64::from(cab.pose.tyre_force_3192.x)) as f32,
                (f64::from(by) + f64::from(cab.pose.tyre_force_3192.y)) as f32,
                (f64::from(bz) + f64::from(cab.pose.tyre_force_3192.z)) as f32,
            );
            let cx = f64::from(tv.x) + f64::from(cab.pose.contact_torque_3300.x);
            let cy = (f64::from(tv.y) + f64::from(cab.pose.contact_torque_3300.y)) as f32;
            let cz = (f64::from(tv.z) + f64::from(cab.pose.contact_torque_3300.z)) as f32;
            let dx = cx + f64::from(cab.pose.water_spin_damp_3288.x);
            let dy = (f64::from(cy) + f64::from(cab.pose.water_spin_damp_3288.y)) as f32;
            let dz = (f64::from(cz) + f64::from(cab.pose.water_spin_damp_3288.z)) as f32;
            cab.pose.total_torque_3264 = Vec3::new(
                (dx + f64::from(cab.pose.tyre_torque_3276.x)) as f32,
                (f64::from(dy) + f64::from(cab.pose.tyre_torque_3276.y)) as f32,
                (f64::from(dz) + f64::from(cab.pose.tyre_torque_3276.z)) as f32,
            );

            let ms = f64::from(cab.pose.mass_9792);
            let a0 = (f64::from(cab.pose.total_force_3180.x) / ms) as f32;
            let a1 = (f64::from(cab.pose.total_force_3180.y) / ms) as f32;
            let a2 = f64::from(cab.pose.total_force_3180.z) / ms;
            let eg = Vec3::new(
                (f64::from(cab.pose.gravity_3392.x) - f64::from(a0)) as f32,
                (f64::from(cab.pose.gravity_3392.y) - f64::from(a1)) as f32,
                (f64::from(cab.pose.gravity_3392.z) - a2) as f32,
            );
            cab.pose.eff_grav_3416 = eg;
            cab.pose.accel_mag_3452 = eg.length() as f32;
            let n = cab.pose.ground_normal_208;
            let nd = f64::from(n.x) * (-f64::from(eg.x))
                + ((-f64::from(eg.z)) * f64::from(n.z) + f64::from(n.y) * (-f64::from(eg.y)));
            cab.pose.normal_accel_9788 = nd as f32;
            cab.pose.normal_accel_vec_3440 = Vec3::new(
                (nd * f64::from(n.x)) as f32,
                (nd * f64::from(n.y)) as f32,
                (nd * f64::from(n.z)) as f32,
            );

            // Pivot computation + unconditional `pivot_6652.z = 0.0` (`vehicle_physics.cpp:3530-3540`).
            cab.pose.pivot_6652 = Vec3::ZERO;
            if cab.wheels.grip_flags.rear_lost_6595 != 0
                && cab.wheels.grip_flags.front_lost_6594 == 0
            {
                let h0 = cab.wheels.hubs_7356[0];
                let h1 = cab.wheels.hubs_7356[1];
                let px = f64::from(h1.x) + f64::from(h0.x);
                let py = (f64::from(h0.y) + f64::from(h1.y)) as f32;
                cab.pose.pivot_6652 = Vec3::new(
                    (px * f64::from(PB_0_5_F32)) as f32,
                    (f64::from(py) * f64::from(PB_0_5_F32)) as f32,
                    0.0,
                );
            }
            cab.pose.pivot_6652.z = 0.0;

            cab.pose.total_with_weight_3144 = Vec3::new(
                (f64::from(cab.pose.weight_3156.x) + f64::from(cab.pose.total_force_3180.x)) as f32,
                (f64::from(cab.pose.total_force_3180.y) + f64::from(cab.pose.weight_3156.y)) as f32,
                (f64::from(cab.pose.total_force_3180.z) + f64::from(cab.pose.weight_3156.z)) as f32,
            );
            cab.pose.extra_vel_2580 = Vec3::ZERO;
            let dv = Vec3::new(
                (f64::from(a0) * f64::from(dt)) as f32,
                (f64::from(a1) * f64::from(dt)) as f32,
                (a2 * f64::from(dt)) as f32,
            );
            cab.pose.vel_64 += dv;
            cab.pose.saved_torque_3240 = cab.pose.total_torque_3264;
            cab.pose.zero_3120 = Vec3::ZERO;
            let t = Vec3::new(
                (f64::from(dt) * f64::from(cab.pose.saved_torque_3240.x)) as f32,
                (f64::from(dt) * f64::from(cab.pose.saved_torque_3240.y)) as f32,
                (f64::from(dt) * f64::from(cab.pose.saved_torque_3240.z)) as f32,
            );
            let w = cab.pose.world_spin_76;
            let r = Vec3::new(
                (f64::from(m[6]) * f64::from(w.z)
                    + f64::from(m[3]) * f64::from(w.y)
                    + f64::from(w.x) * f64::from(m[0])) as f32,
                (f64::from(m[7]) * f64::from(w.z)
                    + f64::from(m[4]) * f64::from(w.y)
                    + f64::from(m[1]) * f64::from(w.x)) as f32,
                (f64::from(m[8]) * f64::from(w.z)
                    + f64::from(m[5]) * f64::from(w.y)
                    + f64::from(m[2]) * f64::from(w.x)) as f32,
            );
            let q = Vec3::new(
                (f64::from(r.x) + f64::from(t.x)) as f32,
                (f64::from(t.y) + f64::from(r.y)) as f32,
                (f64::from(t.z) + f64::from(r.z)) as f32,
            );
            let m16 = &cab.pose.mat16.m;
            cab.pose.world_spin_76 = Vec3::new(
                (f64::from(q.y) * f64::from(m16[3])
                    + f64::from(q.z) * f64::from(m16[6])
                    + f64::from(q.x) * f64::from(m16[0])) as f32,
                (f64::from(q.y) * f64::from(m16[4])
                    + f64::from(q.z) * f64::from(m16[7])
                    + f64::from(q.x) * f64::from(m16[1])) as f32,
                (f64::from(q.y) * f64::from(m16[5])
                    + f64::from(q.z) * f64::from(m16[8])
                    + f64::from(q.x) * f64::from(m16[2])) as f32,
            );
            cab.pose.body_spin_88 = q.div_components(cab.pose.inertia_8008);
        }

        if self.is_tipped(id) {
            if let Some(cab) = self.get_mut(id) {
                cab.snap.tipped_13124 = 1;
            }
            self.body_slide_move(id, host);
            return -1;
        }

        if let Some(cab) = self.get_mut(id) {
            let m = &cab.pose.mat2304.m;
            let n = cab.pose.ground_normal_208;
            let nb = Vec3::new(
                (f64::from(m[6]) * f64::from(n.z)
                    + f64::from(m[3]) * f64::from(n.y)
                    + f64::from(n.x) * f64::from(m[0])) as f32,
                (f64::from(m[1]) * f64::from(n.x)
                    + f64::from(m[7]) * f64::from(n.z)
                    + f64::from(m[4]) * f64::from(n.y)) as f32,
                (f64::from(m[2]) * f64::from(n.x)
                    + f64::from(m[8]) * f64::from(n.z)
                    + f64::from(m[5]) * f64::from(n.y)) as f32,
            );
            let c1 = nb.cross(cab.pose.body_spin_88);
            let c2 = c1.cross(nb);
            let d = cab.pose.body_spin_88.dot(nb) as f32;
            let dir = nb.scale(d);
            let roll = dir.scale(dt).length() as f32;
            cab.pose.mat2448 = Mat3x4::look_at(cab.pose.pivot_6652, dir, roll);
            let roll2 = c2.scale(dt).length() as f32;
            cab.pose.mat2400 = Mat3x4::look_at(Vec3::ZERO, c2, roll2);
            cab.pose.mat16 = cab.pose.mat2448.mul_mat(&cab.pose.mat16);
            let vs = cab.pose.vel_64 + cab.pose.extra_vel_2580;
            let tm = Mat3x4::translation(vs.scale(dt));
            cab.pose.mat16 = cab.pose.mat16.mul_mat(&tm);
            cab.pose.mat2304 = cab.pose.mat16.inverse();
            let r = cab.pose.world_spin_76.transform_dir(&cab.pose.mat2304);
            cab.pose.body_spin_88 = r.mul_components(cab.pose.inv_inertia_8020);
        }

        self.wheels_find_ground(id, catalog, startup, host);
        if let Some(cab) = self.get_mut(id) {
            cab.snap.hit_impulse_15336 = [0; MAX_WHEELS];
            cab.snap.hit_steer_15368 = 0;
            cab.snap.last_hit_step_15372 = 0;
        }
        1
    }

    /// `Body_PlainStep` (`vehicle_physics.cpp:3036`).
    pub fn plain_step<H: SceneHost>(
        &mut self,
        id: CabId,
        catalog: &CarCatalog,
        histories: &mut HistoryRegistry,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        let dt = host.frame_time() as f32;
        let gt = host.game_time();
        if let Some(cab) = self.get(id) {
            check_point_xy(cab.pose.vel_64, 150.0, "Body_PlainStep[1]", host);
        } else {
            return;
        }
        if let Some(cab) = self.get_mut(id) {
            cab.drivetrain.fuel_15316 = (gt - f64::from(cab.drivetrain.fuel_ref_time_6112)) as f32;
        }
        self.check_damage(id, startup, host);
        self.pedal_step(id, catalog, histories, startup, host);

        let should_reset_upright = {
            let Some(cab) = self.get_mut(id) else {
                return;
            };
            cab.snap.puncture_flag_15492 = 0;
            cab.snap.gravel_hit_15448 = 0;
            cab.snap.gravel_impulse_15452 = Vec3::ZERO;
            cab.snap.random_step_flag_15496 = 0;
            let f = f64::from(cab.pose.mass_9792);
            cab.pose.weight_3156 = Vec3::new(
                (f * f64::from(cab.pose.gravity_3392.x)) as f32,
                (f * f64::from(cab.pose.gravity_3392.y)) as f32,
                (f * f64::from(cab.pose.gravity_3392.z)) as f32,
            );
            let nc = clamp_wheels(cab.wheels.wheel_count_3540);
            for i in 0..nc {
                cab.wheels.shake_3644[i] = 0.0;
                cab.wheels.wheel_loads_15248[i] = 0.0;
                cab.wheels.aux_3708[i] = 0.0;
                cab.wheels.shake_vel_3676[i] = 0.0;
            }
            if cab.engine.upright_reset_10056 != 0 {
                cab.snap.tipped_13124 = 0;
                cab.engine.upright_reset_10056 = 0;
                cab.engine.cruise_target_10012 = 0.0;
                cab.engine.pedal_10720 = 0.0;
                cab.engine.i10016 = 0;
                cab.engine.brake_10716 = 0.0;
                cab.engine.throttle_10712 = DEFAULT_THROTTLE_IDLE;
                cab.engine.cruise_easing_10728 = 0;
                true
            } else {
                false
            }
        };
        if should_reset_upright {
            self.reset_engine(id, host);
        }

        self.save_all(id);
        self.update_contacts(id);

        let steer = self.steer_angle(id) as f32;
        let rz = Mat3x4::rotation_z(steer);
        if let Some(cab) = self.get_mut(id) {
            let inv = cab.pose.mat2304;
            let nc = clamp_wheels(cab.wheels.wheel_count_3540);
            for i in 0..nc {
                cab.wheels.grip_limit_3328[i] = 0.0;
                cab.wheels.side_force_8436[i] = Vec3::ZERO;
                cab.wheels.body_contacts_6212[i] = ps_inv(&inv, cab.wheels.wheel_hubs_100[i]);
                cab.wheels.wheel_slip_6596[i] = 0;
            }
            cab.pose.local_normal_4104 = rotate_dir_mat_exact(&inv, cab.pose.ground_normal_208);
            cab.pose.steer_angle_6688 = steer;
        }
        self.step_frames_with_steer(id, &rz);
        self.update_grip(id);

        let (vsf, sgn) = {
            let Some(cab) = self.get_mut(id) else {
                return;
            };
            let sn = f64::from(cab.pose.steer_angle_6688).sin();
            let sinf = sn as f32;
            let v = if cab.wheels.air_flags_6580[1] != 0 {
                0.0
            } else {
                sn.abs() / f64::from(cab.pose.wheelbase_8032)
            };
            let sp = f64::from(cab.pose.fwd_speed_3528).abs();
            let vs = v * sp;
            let vsf = vs as f32;
            let vs2 = (vs * sp) as f32;
            let a = sinf > 0.0;
            let g = cab.pose.move_dir_2556;
            let fwd = cab.pose.forward_2604;
            let d = f64::from(g.z) * f64::from(fwd.z)
                + f64::from(g.y) * f64::from(fwd.y)
                + f64::from(fwd.x) * f64::from(g.x);
            let b = d > 0.0;
            let sgn = if a != b { -1.0_f32 } else { 1.0_f32 };
            let n = cab.pose.ground_normal_208;
            let w = v * (f64::from(sgn) * f64::from(cab.pose.proj_speed_3524));
            cab.pose.zero_3108 = Vec3::new(
                (w * f64::from(n.x)) as f32,
                (w * f64::from(n.y)) as f32,
                (w * f64::from(n.z)) as f32,
            );
            let c0 = f64::from(n.y) * f64::from(g.z) - f64::from(g.y) * f64::from(n.z);
            let c1 = (f64::from(g.x) * f64::from(n.z) - f64::from(n.x) * f64::from(g.z)) as f32;
            let c2 = (f64::from(g.y) * f64::from(n.x) - f64::from(g.x) * f64::from(n.y)) as f32;
            let k = (f64::from(sgn) * f64::from(cab.pose.mass_9792) * f64::from(vs2)) as f32;
            let e = Vec3::new(
                (c0 * f64::from(k)) as f32,
                (f64::from(c1) * f64::from(k)) as f32,
                (f64::from(c2) * f64::from(k)) as f32,
            );
            let rm = &rz.m;
            cab.pose.tyre_force_3192 = Vec3::new(
                (f64::from(rm[0]) * f64::from(e.x)
                    + f64::from(rm[6]) * f64::from(e.z)
                    + f64::from(rm[3]) * f64::from(e.y)) as f32,
                (f64::from(rm[1]) * f64::from(e.x)
                    + f64::from(rm[7]) * f64::from(e.z)
                    + f64::from(rm[4]) * f64::from(e.y)) as f32,
                (f64::from(rm[2]) * f64::from(e.x)
                    + f64::from(rm[8]) * f64::from(e.z)
                    + f64::from(rm[5]) * f64::from(e.y)) as f32,
            );
            (vsf, sgn)
        };
        self.wheels_frame_spin(id, host);

        let pitch_hack = self.globals.plain_step_pitch_hack;
        let (need_axis_restart, vel_after_check2, vel_after_check3) = {
            let Some(cab) = self.get_mut(id) else {
                return;
            };
            let n_c = cab
                .engine
                .contact_count_10176
                .clamp(0, MAX_BODY_CONTACTS as i32) as usize;
            let mut a_sum = Vec3::ZERO;
            for &f in cab.engine.contact_forces_a_10244.iter().take(n_c) {
                a_sum += f;
            }
            cab.pose.total_force_3180 = Vec3::ZERO;
            cab.pose.total_torque_3264 = Vec3::ZERO;
            let nc = clamp_wheels(cab.wheels.wheel_count_3540);
            let mut touch = false;
            for i in 0..nc {
                let free = cab.wheels.airborne_6564[i] == 0;
                if !free {
                    touch = true;
                }
                let (fa, fb) = if free {
                    (cab.wheels.brake_force_8628[i], cab.wheels.drag_vec_3848[i])
                } else {
                    (Vec3::ZERO, Vec3::ZERO)
                };
                let t = Vec3::new(
                    (f64::from(fb.x) + f64::from(fa.x)) as f32,
                    (f64::from(fb.y) + f64::from(fa.y)) as f32,
                    (f64::from(fb.z) + f64::from(fa.z)) as f32,
                );
                cab.pose.total_force_3180 += t;
                if free {
                    let a = cab.wheels.drive_force_8340[i];
                    let r = cab.wheels.wheels[i].normal;
                    let c0 = f64::from(a.z) * f64::from(r.y) - f64::from(a.y) * f64::from(r.z);
                    let c1 = f64::from(a.x) * f64::from(r.z) - f64::from(a.z) * f64::from(r.x);
                    let c2 = f64::from(a.y) * f64::from(r.x) - f64::from(r.y) * f64::from(a.x);
                    let d = Vec3::new(
                        (c1 * f64::from(r.z) - c2 * f64::from(r.y)) as f32,
                        (c2 * f64::from(r.x) - c0 * f64::from(r.z)) as f32,
                        (c0 * f64::from(r.y) - c1 * f64::from(r.x)) as f32,
                    );
                    cab.wheels.proj_drive_8244[i] = d;
                    cab.pose.total_force_3180 += d;
                }
            }
            let e = cab.pose.tyre_force_3192;
            let m = f64::from(cab.pose.mass_9792);
            let x = f64::from(e.x) + f64::from(cab.pose.total_force_3180.x);
            let y = (f64::from(cab.pose.total_force_3180.y) + f64::from(e.y)) as f32;
            let z = (f64::from(cab.pose.total_force_3180.z) + f64::from(e.z)) as f32;
            let ax = x / m;
            let ay = (f64::from(y) / m) as f32;
            let az = (f64::from(z) / m) as f32;
            let w = cab.pose.gravity_3392;
            cab.pose.eff_grav_3416 = Vec3::new(
                (f64::from(w.x) - ax) as f32,
                (f64::from(w.y) - f64::from(ay)) as f32,
                (f64::from(w.z) - f64::from(az)) as f32,
            );
            let n = cab.pose.ground_normal_208;
            let mut u = w;
            if !touch {
                let vn = f64::from(w.z) * f64::from(n.z)
                    + f64::from(w.y) * f64::from(n.y)
                    + f64::from(w.x) * f64::from(n.x);
                let nx = (vn * f64::from(n.x)) as f32;
                let ny = (vn * f64::from(n.y)) as f32;
                let nz = vn * f64::from(n.z);
                let c0 = f64::from(w.z) * f64::from(n.y) - f64::from(n.z) * f64::from(w.y);
                let c1 = f64::from(n.z) * f64::from(w.x) - f64::from(n.x) * f64::from(w.z);
                let c2 = f64::from(n.x) * f64::from(w.y) - f64::from(w.x) * f64::from(n.y);
                let d0 = (c1 * f64::from(n.z) - c2 * f64::from(n.y)) as f32;
                let d1 = (c2 * f64::from(n.x) - c0 * f64::from(n.z)) as f32;
                let d2 = c0 * f64::from(n.y) - c1 * f64::from(n.x);
                let h0 = (f64::from(d0) * f64::from(PB_0_5_F32)) as f32;
                let h1 = (f64::from(d1) * f64::from(PB_0_5_F32)) as f32;
                let h2 = d2 * f64::from(PB_0_5_F32);
                u = Vec3::new(
                    (f64::from(h0) + f64::from(nx)) as f32,
                    (f64::from(ny) + f64::from(h1)) as f32,
                    (nz + h2) as f32,
                );
            }
            let m2 = f64::from(cab.engine.towed_mass_10124) + f64::from(cab.pose.mass_9792);
            let a0 = (f64::from(a_sum.x) / m) as f32;
            let a1 = (f64::from(a_sum.y) / m) as f32;
            let a2 = (f64::from(a_sum.z) / m) as f32;
            let f0 = (f64::from(cab.pose.total_force_3180.x) / m2) as f32;
            let f1 = (f64::from(cab.pose.total_force_3180.y) / m2) as f32;
            let f2 = f64::from(cab.pose.total_force_3180.z) / m2;
            let b0 = (f64::from(u.x) + f64::from(f0)) as f32;
            let b1 = (f64::from(f1) + f64::from(u.y)) as f32;
            let b2 = f2 + f64::from(u.z);
            let c0 = (f64::from(b0) + f64::from(a0)) as f32;
            let c1 = (f64::from(a1) + f64::from(b1)) as f32;
            let c2 = b2 + f64::from(a2);
            cab.pose.vel_64 += Vec3::new(
                (f64::from(c0) * f64::from(dt)) as f32,
                (f64::from(c1) * f64::from(dt)) as f32,
                (c2 * f64::from(dt)) as f32,
            );
            let v_c2 = cab.pose.vel_64;

            let mut need_restart = false;
            let mut v_c3 = None;
            if !(touch && cab.wheels.air_flags_6580[1] != 0 && cab.wheels.air_flags_6580[3] != 0) {
                cab.pose.vel_64 = ps_tangent(cab.pose.vel_64, n);
                let len = cab.pose.vel_64.length();
                cab.pose.speed_3520 = len as f32;
                let mx = if cab.wheels.air_flags_6580[2] == 0 && cab.wheels.air_flags_6580[4] == 0 {
                    f64::from(cab.wheels.spring_rest_8060[0]) * f64::from(PB_0_5_F32)
                } else {
                    let mut m_val = 0.0_f64;
                    for &comp in cab.wheels.wheel_comp_3608.iter().take(nc) {
                        if m_val < f64::from(comp) {
                            m_val = f64::from(comp);
                        }
                    }
                    m_val
                };
                if ge_or_unordered(f64::from(n.z), PB_0_8_F64)
                    && le_or_unordered(
                        mx,
                        f64::from(cab.wheels.spring_rest_8060[0]) * f64::from(PB_4_0_F32),
                    )
                {
                    let g = cab.pose.ground_forward_2616;
                    let dot = f64::from(cab.pose.vel_64.z) * f64::from(g.z)
                        + f64::from(cab.pose.vel_64.y) * f64::from(g.y)
                        + f64::from(g.x) * f64::from(cab.pose.vel_64.x);
                    let sg = if dot > 0.0 { 1.0_f64 } else { -1.0_f64 };
                    let q = Vec3::new(
                        (len * f64::from(g.x)) as f32,
                        (len * f64::from(g.y)) as f32,
                        (len * f64::from(g.z)) as f32,
                    );
                    cab.pose.vel_64 = Vec3::new(
                        (f64::from(q.x) * sg) as f32,
                        (f64::from(q.y) * sg) as f32,
                        (f64::from(q.z) * sg) as f32,
                    );
                } else {
                    cab.pose.speed_3520 = cab.pose.vel_64.length() as f32;
                }
                v_c3 = Some(cab.pose.vel_64);
                let dot_prev = f64::from(cab.pose.vel_64.z) * f64::from(cab.pose.saved_vel_2568.z)
                    + f64::from(cab.pose.vel_64.y) * f64::from(cab.pose.saved_vel_2568.y)
                    + f64::from(cab.pose.vel_64.x) * f64::from(cab.pose.saved_vel_2568.x);
                if cab.pose.braking_6844 != 0
                    && (f64::from(cab.pose.proj_speed_3524) < PB_0_1_F64 || dot_prev < 0.0)
                {
                    need_restart = true;
                }
            }
            (need_restart, v_c2, v_c3)
        };

        check_point_xy(vel_after_check2, 150.0, "Body_PlainStep[2]", host);
        if let Some(v3) = vel_after_check3 {
            check_point_xy(v3, 150.0, "Body_PlainStep[3]", host);
        }
        if need_axis_restart {
            self.axis_restart(id);
            if let Some(cab) = self.get_mut(id) {
                cab.pose.total_force_3180 = Vec3::ZERO;
                cab.pose.extra_vel_2580 = Vec3::ZERO;
            }
        }

        let m16_for_place = {
            let Some(cab) = self.get_mut(id) else {
                return;
            };
            let mut rm = if cab.wheels.air_flags_6580[1] != 0 {
                let a =
                    Mat3x4::rotation_y((f64::from(dt) * f64::from(cab.pose.body_spin_88.y)) as f32);
                let b =
                    Mat3x4::rotation_x((f64::from(dt) * f64::from(cab.pose.body_spin_88.x)) as f32);
                let c =
                    Mat3x4::rotation_z((f64::from(dt) * f64::from(cab.pose.body_spin_88.z)) as f32);
                c.mul_mat(&b).mul_mat(&a)
            } else {
                let inv = &cab.pose.mat2304.m;
                let w = cab.pose.zero_3108;
                cab.pose.body_spin_88 = Vec3::new(
                    (f64::from(inv[6]) * f64::from(w.z)
                        + f64::from(inv[3]) * f64::from(w.y)
                        + f64::from(w.x) * f64::from(inv[0])) as f32,
                    (f64::from(inv[1]) * f64::from(w.x)
                        + f64::from(inv[7]) * f64::from(w.z)
                        + f64::from(inv[4]) * f64::from(w.y)) as f32,
                    (f64::from(inv[2]) * f64::from(w.x)
                        + f64::from(inv[8]) * f64::from(w.z)
                        + f64::from(inv[5]) * f64::from(w.y)) as f32,
                );
                let mc = cab.pose.body_spin_88.mul_components(cab.pose.inertia_8008);
                cab.pose.world_spin_76 = mc.transform_dir(&cab.pose.mat16);
                Mat3x4::rotation_z((f64::from(sgn) * f64::from(vsf) * f64::from(dt)) as f32)
            };
            if pitch_hack {
                rm = rm.mul_mat(&Mat3x4::rotation_x(PITCH_HACK_ANGLE));
            }
            let d = Vec3::new(
                (f64::from(dt) * f64::from(cab.pose.vel_64.x)) as f32,
                (f64::from(dt) * f64::from(cab.pose.vel_64.y)) as f32,
                (f64::from(dt) * f64::from(cab.pose.vel_64.z)) as f32,
            );
            let t = Mat3x4::translation(d);
            cab.pose.mat16 = rm.mul_mat(&cab.pose.mat16).mul_mat(&t);
            let n = cab.pose.ground_normal_208;
            cab.pose.forward_2604 = AXIS_Y.transform_dir(&cab.pose.mat16);
            cab.pose.ground_forward_2616 = n.cross(cab.pose.forward_2604).cross(n).normalized();
            cab.pose.mat16
        };

        self.car_place_on_ground(id, &m16_for_place, catalog, startup, host);
        let nf = self.next_frame(id, host);
        let an = {
            let Some(cab) = self.get_mut(id) else {
                return;
            };
            cab.pose.mat16 = nf;
            let iv = cab.pose.mat16.inverse();
            cab.pose.mat2304 = iv;
            let r = cab.pose.world_spin_76.transform_dir(&iv);
            cab.pose.body_spin_88 = r.div_components(cab.pose.inertia_8008);
            cab.snap.hit_impulse_15336 = [0; MAX_WHEELS];
            cab.snap.hit_steer_15368 = 0;
            cab.snap.last_hit_step_15372 = 0;
            matrix_to_angles(&cab.pose.mat16)
        };
        self.update_room_from_query_4e5b22(id, host);
        self.update_contacts(id);
        self.body_step(id, &an, catalog, host);
        if self.is_tipped(id) {
            if let Some(cab) = self.get_mut(id) {
                let nc = clamp_wheels(cab.wheels.wheel_count_3540);
                cab.wheels.spring_3544[..nc].copy_from_slice(&cab.wheels.spring_max_8092[..nc]);
                cab.snap.tipped_13124 = 1;
            }
            return;
        }
        let vel_end = {
            let Some(cab) = self.get_mut(id) else {
                return;
            };
            let n_c = cab
                .engine
                .contact_count_10176
                .clamp(0, MAX_BODY_CONTACTS as i32) as usize;
            for f in cab.engine.contact_forces_a_10244.iter_mut().take(n_c) {
                *f = Vec3::ZERO;
            }
            cab.engine.contact_count_10176 = 0;
            cab.pose.vel_64
        };
        check_point_xy(vel_end, 150.0, "Body_PlainStep[4]", host);
    }

    /// `Body_StateStep` (`vehicle_physics.cpp:2806`).
    pub fn state_step<H: SceneHost>(
        &mut self,
        id: CabId,
        catalog: &CarCatalog,
        histories: &mut HistoryRegistry,
        startup: &StartupRuntime,
        host: &mut H,
    ) -> i32 {
        let substep_enabled = self.globals.substep_enabled;
        let Some((pending_skip, mode, st, step_active)) = self.get_mut(id).map(|cab| {
            let skip = cab.engine.pending_skip_10112 != 0;
            if skip {
                cab.engine.pending_skip_10112 = 0;
            }
            (
                skip,
                cab.substep.mode_9784,
                cab.substep.state_step_9776,
                cab.substep.step_active_9772,
            )
        }) else {
            return 0;
        };
        if pending_skip {
            return 0;
        }
        if !substep_enabled || mode <= 1 {
            self.plain_step(id, catalog, histories, startup, host);
            if let Some(cab) = self.get_mut(id) {
                cab.substep.state_step_9776 = 0;
            }
            return 0;
        }
        if st == 0 {
            let r = self.start_steps(id, catalog, histories, startup, host);
            if let Some(cab) = self.get_mut(id) {
                cab.substep.step_active_9772 = r;
            }
            if r == -1 {
                return 0;
            }
            if r != 0 {
                self.prepare_steps(id, 1, host);
            }
            return self.get_mut(id).map_or(0, |cab| {
                cab.substep.state_step_9776 += 1;
                cab.substep.state_step_9776
            });
        }
        if st < 0 {
            self.end_steps(id, 1, host);
            self.physics_frame(id, catalog, host);
            if let Some(cab) = self.get_mut(id) {
                cab.substep.state_step_9776 = 0;
            }
            return 0;
        }
        if step_active != 0 {
            if self.sub_step_dispatch(id, host) {
                return self.get_mut(id).map_or(0, |cab| {
                    cab.substep.state_step_9776 += 1;
                    cab.substep.state_step_9776
                });
            }
            if let Some(cab) = self.get_mut(id) {
                cab.substep.state_step_9776 = -1;
            }
            return -1;
        }

        if let Some(cab) = self.get_mut(id) {
            cab.snap.ang_accel_13240 = Vec3::ZERO;
        }
        let nf = self.next_frame(id, host);
        if let Some(cab) = self.get_mut(id) {
            cab.pose.mat16 = nf;
            let inv = cab.pose.mat16.inverse();
            cab.pose.mat2304 = inv;
            let v = rotate_dir_mat_exact(&inv, cab.pose.world_spin_76);
            cab.pose.body_spin_88 = v.div_components(cab.pose.inertia_8008);
        }
        self.wheels_load_shares(id, catalog, host);
        if let Some(cab) = self.get_mut(id) {
            let nc = clamp_wheels(cab.wheels.wheel_count_3540);
            for i in 0..nc {
                if cab.wheels.airborne_6564[i] != 0 {
                    cab.wheels.normal_load_3360[i] = 0.0;
                } else {
                    cab.wheels.normal_load_3360[i] = (f64::from(cab.wheels.load_shares_9808[i])
                        * f64::from(cab.pose.mass_9792)
                        * f64::from(LOAD_SHARE_10_F32))
                        as f32;
                }
            }
            cab.substep.state_step_9776 = 0;
        }
        self.physics_frame(id, catalog, host);
        if let Some(cab) = self.get_mut(id) {
            cab.substep.state_step_9776 = 0;
        }
        0
    }
}
