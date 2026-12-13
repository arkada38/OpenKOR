use crate::arr3;
use crate::catalog::{CarCatalog, CarTypeRecord};
use crate::host::{HostNodeHandle, SceneHost, SceneQueryHit, SurfaceMaterial};
use crate::ids::MoverId;
use crate::object_ids::check_point_xy_out_of_box;
use crate::startup::DEFAULT_CAR_FLAG_SHORT;
use openkor_math::{Mat3x4, Vec3};
use openkor_physics::chassis_step::{MAX_BODY_CONTACTS, MAX_BODY_PUSHES};
use openkor_physics::hitch::{ExactJointRequest, ExactJointResponse};
use openkor_physics::vehicle_physics::{ControlRamp, GripFlagsState, MAX_WHEELS};
use openkor_physics::vehicle_setup::{
    CAB_GEAR_SLOTS, WEAR_RAMP_COUNT, WearRamp, apply_tuning_defaults_26, apply_tuning_defaults_78,
};

use super::lifecycle::CabFleet;

/// Retail world basis vectors (`g_axisX`, `g_axisY`, `g_axisZ`).
pub const AXIS_X: Vec3 = Vec3::new(1.0, 0.0, 0.0);
pub const AXIS_Y: Vec3 = Vec3::new(0.0, 1.0, 0.0);
pub const AXIS_Z: Vec3 = Vec3::new(0.0, 0.0, 1.0);
/// Retail unit inertia vector (`g_6974a8`).
pub const UNIT_INERTIA: Vec3 = Vec3::new(1.0, 1.0, 1.0);

/// Number of control ramps on a vehicle cab (`ramps16060[7]`).
pub const CONTROL_RAMP_COUNT: usize = 7;

/// Number of noise triggers on a vehicle cab (`triggers8188`, `k = 0..4`).
pub const NOISE_TRIGGER_COUNT: usize = 4;

/// Number of patch quads stored on a vehicle cab (`mats10496[4]`).
pub const PATCH_QUAD_COUNT: usize = 4;

/// Retail fallback surface material (`g_697678 = { 1, 12, 0, nullptr }`) injected ONLY on
/// `WheelGroundParts1` hits when `material.is_none()`.
pub const DEFAULT_PARTS1_MATERIAL: SurfaceMaterial = SurfaceMaterial {
    kind0: 1,
    kind1: 12,
    param_count: 0,
    params_bits: [0; 4],
};

// Bit-exact retail constants from `src/truck/vehicle_physics.cpp` and `vehicle_setup.cpp`.

const ENGINE_CONTACT_INIT_Z: f32 = f32::from_bits(0xc020_0000); // -2.5f
const ENGINE_F10084_INIT: f32 = f32::from_bits(0x3e99_999a); // 0.3f

pub(super) const GRAVITY_9_8_F32: f32 = f32::from_bits(0x411c_cccd); // 9.8f
pub(super) const LOAD_SHARE_10_F32: f32 = f32::from_bits(0x4120_0000); // 10.0f
pub(super) const PB_4_0_F32: f32 = f32::from_bits(0x4080_0000);
pub(super) const PB_0_5_F64: f64 = f64::from_bits(0x3fe0_0000_0000_0000);
pub(super) const PB_0_1_F32: f32 = f32::from_bits(0x3dcc_cccd);
pub(super) const PB_0_5_F32: f32 = f32::from_bits(0x3f00_0000);
pub(super) const PB_0_01_F64: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b);
pub(super) const DEFAULT_THROTTLE_IDLE: f32 = f32::from_bits(0x3d4c_cccd); // 0.05f
pub(super) const DEFAULT_ROUGH_LOAD: f32 = f32::from_bits(0x3c23_d70a); // 0.01f
pub(super) const SHIFT_TIME_AUTO_DEFAULT: f32 = f32::from_bits(0x3ba3_d70a);
pub(super) const SLIDE_RADIUS_INIT: f32 = f32::from_bits(0x3fcc_cccd); // 1.6f
pub(super) const SENTINEL_3516: f32 = f32::from_bits(0x5014_f9f9);

#[inline]
pub(super) fn clamp_wheels(n: i32) -> usize {
    if n <= 0 {
        0
    } else {
        (n as usize).min(MAX_WHEELS)
    }
}

#[inline]
pub(super) fn car_type_record(catalog: &CarCatalog, car_type: i32) -> Option<&CarTypeRecord> {
    usize::try_from(car_type)
        .ok()
        .and_then(|i| catalog.types.records.get(i))
}

/// Retail `World_CheckPoint(v, tag, lim)`: checks `x` and `y` (`z = 0`), reporting fatal if out of box.
#[inline]
pub(super) fn check_point_xy(v: Vec3, lim: f32, tag: &str, host: &mut impl SceneHost) {
    if check_point_xy_out_of_box(arr3(v), lim) {
        host.on_fatal(&format!(
            "World_CheckPoint failed ({tag}): ({}, {}, {}) limit={lim}",
            v.x, v.y, v.z
        ));
    }
}

#[inline]
pub(super) fn rotate_dir_mat_exact(m: &Mat3x4, v: Vec3) -> Vec3 {
    let m = &m.m;
    Vec3::new(
        (f64::from(m[3]) * f64::from(v.y)
            + f64::from(m[6]) * f64::from(v.z)
            + f64::from(v.x) * f64::from(m[0])) as f32,
        (f64::from(m[4]) * f64::from(v.y)
            + f64::from(m[1]) * f64::from(v.x)
            + f64::from(m[7]) * f64::from(v.z)) as f32,
        (f64::from(m[5]) * f64::from(v.y)
            + f64::from(m[2]) * f64::from(v.x)
            + f64::from(m[8]) * f64::from(v.z)) as f32,
    )
}

#[inline]
pub(super) fn material_water_height(mat: Option<SurfaceMaterial>) -> Option<f32> {
    let m = mat?;
    let byte_count = (m.param_count as u32).wrapping_shl(2);
    if byte_count > 8 {
        Some(f32::from_bits(m.params_bits[2]))
    } else {
        None
    }
}

/// Global retail physics constants, runtime flags, and surface tuning tables owned by [`CabFleet`].
///
/// Every constant is initialized from the exact IEEE-754 bit patterns of `v8.0 30.01.03`.
#[derive(Debug, Clone, PartialEq)]
pub struct CabPhysicsGlobals {
    /// `g_674404` (`2.0f`).
    pub lateral_scale: f32,
    /// `g_674408` (`pi/4 = 0.7853982f`).
    pub quarter_pi: f32,
    /// `g_67440c` (`2.98f`).
    pub gb67440c: f32,
    /// `g_674410` (`0.6f`).
    pub gb674410: f32,
    /// `g_674414` (`0.75f`).
    pub spring_scale: f32,
    /// `g_674444` (`2.0f`).
    pub puncture_scale: f32,
    /// `g_674450` (`0.8f`).
    pub damp_bump: f32,
    /// `g_674454` (`1.0f`).
    pub damp_rebound: f32,
    /// `g_674458` (`0.2f`).
    pub lift_scale: f32,
    /// `g_67445c` (`0.5f`).
    pub ease_base: f32,
    /// `g_674460` (`1` = substep physics enabled).
    pub substep_enabled: bool,
    /// `g_67484c` (`0.2f`, mutated by `car_pedal_step` when `write_pd_scale_67484c`).
    pub pd_scale: f32,
    /// `g_6749f0` (`0.044680428f`).
    pub axle_tol_scale: f32,
    /// `g_69784c` (wet road surface row toggle `0`/`1`).
    pub weather_wet: i32,
    /// `g_697670` (optional plain-step pitch rotation quirk).
    pub plain_step_pitch_hack: bool,
    /// `g_6ef2c8` (exact joint solver flag in `solve_hitch`).
    pub enable_exact_joint: bool,
    /// `g_697688` (`0..14` = `tbl_rough_a`) + `g_6976c0` (`14..28` = `tbl_rough_b`).
    pub tuning_26: [u32; 28],
    /// `g_6976f8` (`6 * 14` surface grip lookup table).
    pub tuning_78: [u32; 84],
}

impl Default for CabPhysicsGlobals {
    fn default() -> Self {
        let mut tuning_26 = [0u32; 28];
        apply_tuning_defaults_26(&mut tuning_26);
        let mut tuning_78 = [0u32; 84];
        apply_tuning_defaults_78(&mut tuning_78);
        Self {
            lateral_scale: f32::from_bits(0x4000_0000),
            quarter_pi: f32::from_bits(0x3f49_0fdb),
            gb67440c: f32::from_bits(0x403e_b852),
            gb674410: f32::from_bits(0x3f19_999a),
            spring_scale: f32::from_bits(0x3f40_0000),
            puncture_scale: f32::from_bits(0x4000_0000),
            damp_bump: f32::from_bits(0x3f4c_cccd),
            damp_rebound: f32::from_bits(0x3f80_0000),
            lift_scale: f32::from_bits(0x3e4c_cccd),
            ease_base: f32::from_bits(0x3f00_0000),
            substep_enabled: true,
            pd_scale: f32::from_bits(0x3e4c_cccd),
            axle_tol_scale: f32::from_bits(0x3d37_02d3),
            weather_wet: 0,
            plain_step_pitch_hack: false,
            enable_exact_joint: false,
            tuning_26,
            tuning_78,
        }
    }
}

// ---------------------------------------------------------------------------
// Per-wheel contact, noise triggers, hitch params & bridge

/// Pointer-free wheel ground contact record (`CabWheelContact`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CabWheelContactState {
    pub point: Vec3,
    pub normal: Vec3,
    pub touching: u16,
    pub flags26: u16,
    pub query: SceneQueryHit,
    pub hit_obj: HostNodeHandle,
}

impl Default for CabWheelContactState {
    fn default() -> Self {
        Self {
            point: Vec3::ZERO,
            normal: AXIS_Z,
            touching: 0,
            flags26: 0,
            query: SceneQueryHit::default(),
            hit_obj: HostNodeHandle::NULL,
        }
    }
}

/// Random wear noise trigger (`CabNoiseGen`), stored in a fixed 4-element array
/// traversed in forward `0..4` order matching `ListItem_PutOnTail` + `ListItem_PrevObj`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CabNoiseTrigger {
    pub last_time: f32,
    pub next_time: f32,
    pub mean_interval: f32,
    pub kind: i32,
    pub done: bool,
}

/// Read-only `MovingItem` properties for a tractor-trailer hitch solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HitchPairParams {
    pub tractor_body_mat: Mat3x4,
    pub trailer_body_mat: Mat3x4,
    pub tractor_mass: f32,
    pub trailer_mass: f32,
    pub tractor_inertia: Vec3,
    pub trailer_inertia: Vec3,
}

/// Minimal 2-method bridge for external hitch callbacks (`g_hj67a4ac`, `Hitch_Align` + `Car_PlaceWithTrailer`).
pub trait HitchBridge<H: SceneHost> {
    /// Runs the optional exact joint solver (`g_hj67a4ac`, only invoked when `enable_exact_joint` is true).
    fn solve_exact_joint(&mut self, req: &ExactJointRequest) -> ExactJointResponse;

    /// Aligns trailer matrices (`Hitch_Align`) and places via `Car_PlaceWithTrailer`.
    /// Returns `true` when `Hitch_Align` reports non-zero (detached/aligned flag).
    fn align_and_place(
        &mut self,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        host: &mut H,
        mat_t: Mat3x4,
        mat_r: Mat3x4,
    ) -> bool;
}

/// Output of [`CabFleet::copy_to_towed`] carrying the synchronized vehicle-level fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TowedSyncOutput {
    pub sync_20860: i32,
    pub sync_20916: i32,
}

// ---------------------------------------------------------------------------
// Complete structured VehicleCabState (TruckCarCab, 16.4 KB)

/// Pose, linear/angular kinematics, accumulated forces/torques, inertia, and room handles.
#[derive(Debug, Clone, PartialEq)]
pub struct CabPoseAndKinematics {
    pub car_type_2252: i32,
    pub spawn_time_8: f32,
    pub elapsed_12: f32,
    pub mat16: Mat3x4,
    pub mat2256: Mat3x4,
    pub mat2304: Mat3x4,
    pub mat2352: Mat3x4,
    pub mat2400: Mat3x4,
    pub mat2448: Mat3x4,
    pub mat6888: Mat3x4,
    pub mat8196: Mat3x4,
    pub vel_64: Vec3,
    pub world_spin_76: Vec3,
    pub body_spin_88: Vec3,
    pub mean_normal_196: Vec3,
    pub ground_normal_208: Vec3,
    pub lean_vel_220: Vec3,
    pub lean_spin_232: Vec3,
    pub local_normal_4104: Vec3,
    pub proj_vel_2544: Vec3,
    pub move_dir_2556: Vec3,
    pub saved_vel_2568: Vec3,
    pub extra_vel_2580: Vec3,
    pub fwd_vel_2592: Vec3,
    pub forward_2604: Vec3,
    pub ground_forward_2616: Vec3,
    pub zero_3108: Vec3,
    pub zero_3120: Vec3,
    pub saved_spin_3132: Vec3,
    pub total_with_weight_3144: Vec3,
    pub weight_3156: Vec3,
    pub total_force_3180: Vec3,
    pub tyre_force_3192: Vec3,
    pub water_damp_3216: Vec3,
    pub contact_force_3228: Vec3,
    pub saved_torque_3240: Vec3,
    pub total_torque_3264: Vec3,
    pub tyre_torque_3276: Vec3,
    pub water_spin_damp_3288: Vec3,
    pub contact_torque_3300: Vec3,
    pub i3312: i32,
    pub i3316: i32,
    pub damp_vel_3320: f32,
    pub damp_spin_3324: f32,
    pub gravity_3392: Vec3,
    pub zero_3404: Vec3,
    pub eff_grav_3416: Vec3,
    pub zero_3428: Vec3,
    pub normal_accel_vec_3440: Vec3,
    pub accel_mag_3452: f32,
    pub zero_3468: Vec3,
    pub sentinel_3516: f32,
    pub speed_3520: f32,
    pub proj_speed_3524: f32,
    pub fwd_speed_3528: f32,
    pub speed_front_3532: f32,
    pub speed_rear_3536: f32,
    pub odometer_3808: f64,
    pub pivot_6652: Vec3,
    pub slide_radius_6668: f32,
    pub steer_tan_6676: f32,
    pub i6680: i32,
    pub steer_angle_6688: f32,
    pub inner_angle_6692: f32,
    pub mean_slip_front_6696: f32,
    pub mean_slip_rear_6700: f32,
    pub sin_outer_6736: f32,
    pub sin_inner_6740: f32,
    pub sin_diff_6744: f32,
    pub braking_6844: i32,
    pub inertia_8008: Vec3,
    pub inv_inertia_8020: Vec3,
    pub wheelbase_8032: f32,
    pub axle_tols_8036: [f32; 4],
    pub track_front_8052: f32,
    pub track_rear_8056: f32,
    pub ground_point_8724: Vec3,
    pub ground_height_8736: f32,
    pub normal_accel_9788: f32,
    pub mass_9792: f32,
    pub downforce_9796: f32,
    pub drag_front_9800: f32,
    pub drag_side_9804: f32,
    pub mean_grip_9904: f32,
    pub aero_arm_9908: Vec3,
    pub room244: HostNodeHandle,
    pub room6672: HostNodeHandle,
    pub room6884: HostNodeHandle,
    pub room11084: HostNodeHandle,
    pub body_owner: Option<MoverId>,
}

impl Default for CabPoseAndKinematics {
    fn default() -> Self {
        Self {
            car_type_2252: 0,
            spawn_time_8: 0.0,
            elapsed_12: 0.0,
            mat16: Mat3x4::IDENTITY,
            mat2256: Mat3x4::IDENTITY,
            mat2304: Mat3x4::IDENTITY,
            mat2352: Mat3x4::IDENTITY,
            mat2400: Mat3x4::IDENTITY,
            mat2448: Mat3x4::IDENTITY,
            mat6888: Mat3x4::IDENTITY,
            mat8196: Mat3x4::IDENTITY,
            vel_64: Vec3::ZERO,
            world_spin_76: Vec3::ZERO,
            body_spin_88: Vec3::ZERO,
            mean_normal_196: Vec3::ZERO,
            ground_normal_208: AXIS_Z,
            lean_vel_220: Vec3::ZERO,
            lean_spin_232: Vec3::ZERO,
            local_normal_4104: Vec3::ZERO,
            proj_vel_2544: Vec3::ZERO,
            move_dir_2556: Vec3::ZERO,
            saved_vel_2568: Vec3::ZERO,
            extra_vel_2580: Vec3::ZERO,
            fwd_vel_2592: Vec3::ZERO,
            forward_2604: Vec3::ZERO,
            ground_forward_2616: Vec3::ZERO,
            zero_3108: Vec3::ZERO,
            zero_3120: Vec3::ZERO,
            saved_spin_3132: Vec3::ZERO,
            total_with_weight_3144: Vec3::ZERO,
            weight_3156: Vec3::ZERO,
            total_force_3180: Vec3::ZERO,
            tyre_force_3192: Vec3::ZERO,
            water_damp_3216: Vec3::ZERO,
            contact_force_3228: Vec3::ZERO,
            saved_torque_3240: Vec3::ZERO,
            total_torque_3264: Vec3::ZERO,
            tyre_torque_3276: Vec3::ZERO,
            water_spin_damp_3288: Vec3::ZERO,
            contact_torque_3300: Vec3::ZERO,
            i3312: 0,
            i3316: 0,
            damp_vel_3320: 1000.0,
            damp_spin_3324: 100.0,
            gravity_3392: Vec3::ZERO,
            zero_3404: Vec3::ZERO,
            eff_grav_3416: Vec3::ZERO,
            zero_3428: Vec3::ZERO,
            normal_accel_vec_3440: Vec3::ZERO,
            accel_mag_3452: 0.0,
            zero_3468: Vec3::ZERO,
            sentinel_3516: SENTINEL_3516,
            speed_3520: 0.0,
            proj_speed_3524: 0.0,
            fwd_speed_3528: 0.0,
            speed_front_3532: 0.0,
            speed_rear_3536: 0.0,
            odometer_3808: 0.0,
            pivot_6652: Vec3::ZERO,
            slide_radius_6668: SLIDE_RADIUS_INIT,
            steer_tan_6676: 0.0,
            i6680: 0,
            steer_angle_6688: 0.0,
            inner_angle_6692: 0.0,
            mean_slip_front_6696: 0.0,
            mean_slip_rear_6700: 0.0,
            sin_outer_6736: 0.0,
            sin_inner_6740: 0.0,
            sin_diff_6744: 0.0,
            braking_6844: 0,
            inertia_8008: Vec3::ZERO,
            inv_inertia_8020: Vec3::ZERO,
            wheelbase_8032: 0.0,
            axle_tols_8036: [0.0; 4],
            track_front_8052: 0.0,
            track_rear_8056: 0.0,
            ground_point_8724: Vec3::ZERO,
            ground_height_8736: 0.0,
            normal_accel_9788: 0.0,
            mass_9792: 0.0,
            downforce_9796: 0.0,
            drag_front_9800: 0.0,
            drag_side_9804: 0.0,
            mean_grip_9904: 0.5,
            aero_arm_9908: Vec3::ZERO,
            room244: HostNodeHandle::NULL,
            room6672: HostNodeHandle::NULL,
            room6884: HostNodeHandle::NULL,
            room11084: HostNodeHandle::NULL,
            body_owner: None,
        }
    }
}

/// Per-wheel geometry, contacts, springs, loads, slip, tyre forces, and backup arrays (`[7516..8008)`).
#[derive(Debug, Clone, PartialEq)]
pub struct CabWheelsState {
    pub wheel_count_3540: i32,
    pub wheel_radius_7024: f32,
    pub wheel_radii_7028: [f32; MAX_WHEELS],
    pub flat_radii_7060: [f32; MAX_WHEELS],
    /// Backup of `wheel_radii_7028` (`+7520`) copied by `PhysBody_Construct` (`memcpy(7516, 7024, 492)`).
    pub base_wheel_radii_7520: [f32; MAX_WHEELS],
    /// Backup of `flat_radii_7060` (`+7552`).
    pub base_flat_radii_7552: [f32; MAX_WHEELS],
    /// Backup of `hubs_7356` (`+7848`), mutated at index `n - 1` by `Body_SetMass` & `Body_UpdateHitch`.
    pub base_hubs_7848: [Vec3; MAX_WHEELS],
    pub wheels: [CabWheelContactState; MAX_WHEELS],
    pub prev_wheels: [CabWheelContactState; MAX_WHEELS],
    pub saved_wheels: [CabWheelContactState; MAX_WHEELS],
    pub wheel_queries: [SceneQueryHit; MAX_WHEELS],
    pub hubs_7356: [Vec3; MAX_WHEELS],
    pub hub_lens_7452: [f32; MAX_WHEELS],
    pub wheel_hubs_100: [Vec3; MAX_WHEELS],
    pub prev_hubs_6116: [Vec3; MAX_WHEELS],
    pub body_contacts_6212: [Vec3; MAX_WHEELS],
    pub spring_3544: [f32; MAX_WHEELS],
    pub prev_travel_3576: [f32; MAX_WHEELS],
    pub wheel_comp_3608: [f32; MAX_WHEELS],
    pub max_comp_3640: f32,
    pub spring_rest_8060: [f32; MAX_WHEELS],
    pub spring_max_8092: [f32; MAX_WHEELS],
    pub stiffness_8124: [f32; MAX_WHEELS],
    pub rest_load_7484: [f32; MAX_WHEELS],
    pub drive_load_7320: [f32; MAX_WHEELS],
    pub base_drive_load_7812: [f32; MAX_WHEELS],
    pub normal_load_3360: [f32; MAX_WHEELS],
    pub load_shares_9808: [f32; MAX_WHEELS],
    pub surface_grip_9840: [f32; MAX_WHEELS],
    pub rough_load_9872: [f32; MAX_WHEELS],
    pub grip_limit_3328: [f32; MAX_WHEELS],
    pub wheel_angle_3740: [f32; MAX_WHEELS],
    pub wheel_spin_3772: [f32; MAX_WHEELS],
    pub drag_scalar_3816: [f32; MAX_WHEELS],
    pub drag_vec_3848: [Vec3; MAX_WHEELS],
    pub arm_drop_3944: [f32; MAX_WHEELS],
    pub shake_3644: [f32; MAX_WHEELS],
    pub shake_vel_3676: [f32; MAX_WHEELS],
    pub aux_3708: [f32; MAX_WHEELS],
    pub aux_3976: [f32; MAX_WHEELS],
    pub aux_4040: [f32; MAX_WHEELS],
    pub wheel_loads_15248: [f32; MAX_WHEELS],
    pub saved_surface_grip_15280: [f32; MAX_WHEELS],
    pub contact_vel_6308: [Vec3; MAX_WHEELS],
    pub contact_dir_6404: [Vec3; MAX_WHEELS],
    pub roll_dir_2628: [Vec3; MAX_WHEELS],
    pub wheel_fwd_2724: [Vec3; MAX_WHEELS],
    pub slip_side_2820: [Vec3; MAX_WHEELS],
    pub wheel_side_2916: [Vec3; MAX_WHEELS],
    pub speed_6500: [f32; MAX_WHEELS],
    pub slope_speed_6532: [f32; MAX_WHEELS],
    pub slip_angle_6704: [f32; MAX_WHEELS],
    pub slip_sin_6748: [f32; MAX_WHEELS],
    pub slip_cos_6780: [f32; MAX_WHEELS],
    pub drive_force_8340: [Vec3; MAX_WHEELS],
    pub side_force_8436: [Vec3; MAX_WHEELS],
    pub fwd_force_8532: [Vec3; MAX_WHEELS],
    pub brake_force_8628: [Vec3; MAX_WHEELS],
    pub proj_drive_8244: [Vec3; MAX_WHEELS],
    pub airborne_6564: [u16; MAX_WHEELS],
    pub air_flags_6580: [u8; 7],
    pub grip_flags: GripFlagsState,
    pub wheel_slip_6596: [i8; MAX_WHEELS],
    pub locked_6612: [i32; MAX_WHEELS],
    pub driving_7092: [i32; MAX_WHEELS],
    pub steered_7124: [i32; MAX_WHEELS],
    pub brake_enabled_7156: [i32; MAX_WHEELS],
    pub punctured_9920: [i32; MAX_WHEELS],
    pub puncture_time_9952: [f32; MAX_WHEELS],
    pub slip_mark_13520: [i32; MAX_WHEELS],
    pub susp_track_13552: [f32; MAX_WHEELS],
    pub axle_flat_all_2232: i32,
    pub axle_flat_2236: [i32; 4],
}

impl Default for CabWheelsState {
    fn default() -> Self {
        Self {
            wheel_count_3540: 0,
            wheel_radius_7024: 0.0,
            wheel_radii_7028: [0.0; MAX_WHEELS],
            flat_radii_7060: [0.0; MAX_WHEELS],
            base_wheel_radii_7520: [0.0; MAX_WHEELS],
            base_flat_radii_7552: [0.0; MAX_WHEELS],
            base_hubs_7848: [Vec3::ZERO; MAX_WHEELS],
            wheels: [CabWheelContactState::default(); MAX_WHEELS],
            prev_wheels: [CabWheelContactState::default(); MAX_WHEELS],
            saved_wheels: [CabWheelContactState::default(); MAX_WHEELS],
            wheel_queries: [SceneQueryHit::default(); MAX_WHEELS],
            hubs_7356: [Vec3::ZERO; MAX_WHEELS],
            hub_lens_7452: [0.0; MAX_WHEELS],
            wheel_hubs_100: [Vec3::ZERO; MAX_WHEELS],
            prev_hubs_6116: [Vec3::ZERO; MAX_WHEELS],
            body_contacts_6212: [Vec3::ZERO; MAX_WHEELS],
            spring_3544: [0.0; MAX_WHEELS],
            prev_travel_3576: [0.0; MAX_WHEELS],
            wheel_comp_3608: [0.0; MAX_WHEELS],
            max_comp_3640: 0.0,
            spring_rest_8060: [0.0; MAX_WHEELS],
            spring_max_8092: [0.0; MAX_WHEELS],
            stiffness_8124: [0.0; MAX_WHEELS],
            rest_load_7484: [0.0; MAX_WHEELS],
            drive_load_7320: [0.0; MAX_WHEELS],
            base_drive_load_7812: [0.0; MAX_WHEELS],
            normal_load_3360: [0.0; MAX_WHEELS],
            load_shares_9808: [0.0; MAX_WHEELS],
            surface_grip_9840: [0.5; MAX_WHEELS],
            rough_load_9872: [DEFAULT_ROUGH_LOAD; MAX_WHEELS],
            grip_limit_3328: [0.0; MAX_WHEELS],
            wheel_angle_3740: [0.0; MAX_WHEELS],
            wheel_spin_3772: [0.0; MAX_WHEELS],
            drag_scalar_3816: [0.0; MAX_WHEELS],
            drag_vec_3848: [Vec3::ZERO; MAX_WHEELS],
            arm_drop_3944: [0.0; MAX_WHEELS],
            shake_3644: [0.0; MAX_WHEELS],
            shake_vel_3676: [0.0; MAX_WHEELS],
            aux_3708: [0.0; MAX_WHEELS],
            aux_3976: [0.0; MAX_WHEELS],
            aux_4040: [0.0; MAX_WHEELS],
            wheel_loads_15248: [0.0; MAX_WHEELS],
            saved_surface_grip_15280: [0.5; MAX_WHEELS],
            contact_vel_6308: [Vec3::ZERO; MAX_WHEELS],
            contact_dir_6404: [Vec3::ZERO; MAX_WHEELS],
            roll_dir_2628: [Vec3::ZERO; MAX_WHEELS],
            wheel_fwd_2724: [Vec3::ZERO; MAX_WHEELS],
            slip_side_2820: [Vec3::ZERO; MAX_WHEELS],
            wheel_side_2916: [Vec3::ZERO; MAX_WHEELS],
            speed_6500: [0.0; MAX_WHEELS],
            slope_speed_6532: [0.0; MAX_WHEELS],
            slip_angle_6704: [0.0; MAX_WHEELS],
            slip_sin_6748: [0.0; MAX_WHEELS],
            slip_cos_6780: [1.0; MAX_WHEELS],
            drive_force_8340: [Vec3::ZERO; MAX_WHEELS],
            side_force_8436: [Vec3::ZERO; MAX_WHEELS],
            fwd_force_8532: [Vec3::ZERO; MAX_WHEELS],
            brake_force_8628: [Vec3::ZERO; MAX_WHEELS],
            proj_drive_8244: [Vec3::ZERO; MAX_WHEELS],
            airborne_6564: [0; MAX_WHEELS],
            air_flags_6580: [0; 7],
            grip_flags: GripFlagsState::default(),
            wheel_slip_6596: [0; MAX_WHEELS],
            locked_6612: [0; MAX_WHEELS],
            driving_7092: [0; MAX_WHEELS],
            steered_7124: [0; MAX_WHEELS],
            brake_enabled_7156: [0; MAX_WHEELS],
            punctured_9920: [0; MAX_WHEELS],
            puncture_time_9952: [0.0; MAX_WHEELS],
            slip_mark_13520: [0; MAX_WHEELS],
            susp_track_13552: [0.0; MAX_WHEELS],
            axle_flat_all_2232: 0,
            axle_flat_2236: [0; 4],
        }
    }
}

/// Gearbox, RPM, clutch, fuel, and owned `HistoryRegistry` handles (`hist6960`/`hist6992`).
#[derive(Debug, Clone, PartialEq)]
pub struct CabDrivetrainState {
    pub gear_7196: i32,
    pub target_gear_7200: i32,
    pub shifting_7204: i32,
    pub brake_flag_7208: i32,
    pub gear_max_7192: i32,
    pub base_gear_max_7684: i32,
    pub auto_gearbox_7188: i32,
    pub shift_start_7212: f32,
    pub shift_times_7216: [f32; 3],
    pub base_shift_times_7708: [f32; 3],
    pub start_time_7228: f32,
    pub stall_delay_7232: f32,
    pub cab_gear_ratios_7236: [f32; CAB_GEAR_SLOTS],
    pub final_drive_7296: f32,
    pub rpm_7300: f32,
    pub torque_rpm_7304: f32,
    pub engine_brake_7308: f32,
    pub shift_rpm_7312: f32,
    pub drive_force_7316: f32,
    pub slip_scale_7352: f32,
    /// Handle in `HistoryRegistry` replacing `hist6960` (force filter, `Window_Parabola(0.5)`).
    pub hist_force: u64,
    /// Handle in `HistoryRegistry` replacing `hist6992` (RPM filter, `Window_Cosine(0x3f333333)`).
    pub hist_rpm: u64,
    pub throttle_time_6104: f32,
    pub brake_time_6108: f32,
    pub fuel_ref_time_6112: f32,
    pub saved_up_6936: f32,
    pub saved_down_6940: f32,
    pub prev_hold_6944: i32,
    pub clutch_state_6948: i32,
    pub starter_time_6952: f32,
    pub slip_time_6956: f32,
    pub fuel_15316: f32,
    pub fuel_val_15476: f32,
    pub no_fuel_15484: i32,
}

impl Default for CabDrivetrainState {
    fn default() -> Self {
        Self {
            gear_7196: 1,
            target_gear_7200: -1,
            shifting_7204: 0,
            brake_flag_7208: 0,
            gear_max_7192: 0,
            base_gear_max_7684: 0,
            auto_gearbox_7188: 1,
            shift_start_7212: 0.0,
            shift_times_7216: [0.5, SHIFT_TIME_AUTO_DEFAULT, PB_0_1_F32],
            base_shift_times_7708: [0.5, SHIFT_TIME_AUTO_DEFAULT, PB_0_1_F32],
            start_time_7228: 0.0,
            stall_delay_7232: 0.5,
            cab_gear_ratios_7236: [0.0; CAB_GEAR_SLOTS],
            final_drive_7296: 0.0,
            rpm_7300: 0.0,
            torque_rpm_7304: 0.0,
            engine_brake_7308: 0.0,
            shift_rpm_7312: 0.0,
            drive_force_7316: 0.0,
            slip_scale_7352: 1.0,
            hist_force: 0,
            hist_rpm: 0,
            throttle_time_6104: 0.0,
            brake_time_6108: 0.0,
            fuel_ref_time_6112: 0.0,
            saved_up_6936: 0.0,
            saved_down_6940: 0.0,
            prev_hold_6944: 0,
            clutch_state_6948: 0,
            starter_time_6952: 0.5,
            slip_time_6956: 0.0,
            fuel_15316: 0.0,
            fuel_val_15476: 0.0,
            no_fuel_15484: 0,
        }
    }
}

/// Engine control block (`+9984..+10735`), contacts/pushes, patch quads, and pedal state.
#[derive(Debug, Clone, PartialEq)]
pub struct CabEngineControlState {
    pub b9984: u8,
    pub key_hold_9985: u8,
    pub key_up_9986: u8,
    pub key_down_9987: u8,
    pub auto_pedal_9988: i16,
    pub cruise_9990: u16,
    pub parts_query_9992: i16,
    pub manual_throttle_9996: f32,
    pub pedal_brake_10000: f32,
    pub manual_gas_10004: i16,
    pub brake_key_10006: i16,
    pub rev_state_10008: i16,
    pub rev_key_10010: u16,
    pub cruise_target_10012: f32,
    pub i10016: i32,
    pub pedal_sens_10020: f32,
    pub grip_ease_10024: f32,
    pub f10028: f32,
    pub time_up_10032: f64,
    pub time_down_10040: f64,
    pub is_player_10048: i16,
    pub w10050: u16,
    pub s10052: i16,
    pub gear_req_10054: i16,
    pub upright_reset_10056: u16,
    pub wear_enabled_10058: u16,
    pub flag_10060: i32,
    pub i10064: i32,
    pub auto_throttle_cap_10068: i32,
    /// STO ABS upgrade active on this vehicle (`v.ramps_21152[5].range != 0`, `DEV-011`).
    pub abs_fitted: bool,
    pub i10072: i32,
    pub pass_obj_10076: i32,
    pub fuel_drain_on_10080: i32,
    pub f10084: f32,
    pub full_sim_10088: i32,
    pub game_mode_10092: i32,
    pub towed_flag_10096: i32,
    pub engine_on_10100: i32,
    pub hitch_mode_10104: i32,
    pub starter_req_10108: i32,
    pub pending_skip_10112: i32,
    pub triggers_active_10116: i32,
    pub fixed_load_10120: f32,
    pub towed_mass_10124: f32,
    pub inv_frame_10128: Mat3x4,
    pub contact_count_10176: i32,
    pub push_count_10180: i32,
    pub contact_pts_10184: [Vec3; MAX_BODY_CONTACTS],
    pub contact_forces_a_10244: [Vec3; MAX_BODY_CONTACTS],
    pub contact_forces_b_10304: [Vec3; MAX_BODY_CONTACTS],
    pub push_a_10364: [Vec3; MAX_BODY_PUSHES],
    pub push_b_10424: [Vec3; MAX_BODY_PUSHES],
    pub wind_10484: Vec3,
    pub patch_quads_10496: [[Vec3; 4]; PATCH_QUAD_COUNT],
    pub patch_flags_10688: [i32; PATCH_QUAD_COUNT],
    pub patch_count_10704: i32,
    pub throttle_10712: f32,
    pub brake_10716: f32,
    pub pedal_10720: f32,
    pub cruise_easing_10728: i32,
}

impl Default for CabEngineControlState {
    fn default() -> Self {
        Self {
            b9984: 2,
            key_hold_9985: 0,
            key_up_9986: 0,
            key_down_9987: 0,
            auto_pedal_9988: 0,
            cruise_9990: 0,
            parts_query_9992: DEFAULT_CAR_FLAG_SHORT,
            manual_throttle_9996: 0.0,
            pedal_brake_10000: 1.0,
            manual_gas_10004: 0,
            brake_key_10006: 0,
            rev_state_10008: 0,
            rev_key_10010: 0,
            cruise_target_10012: 0.0,
            i10016: 0,
            pedal_sens_10020: 0.4,
            grip_ease_10024: 0.6,
            f10028: 1.0,
            time_up_10032: 0.0,
            time_down_10040: 0.0,
            is_player_10048: 0,
            w10050: 0,
            s10052: 0,
            gear_req_10054: 0,
            upright_reset_10056: 0,
            wear_enabled_10058: 1,
            flag_10060: 0,
            i10064: 1,
            auto_throttle_cap_10068: 1,
            abs_fitted: false,
            i10072: 1,
            pass_obj_10076: 0,
            fuel_drain_on_10080: 0,
            f10084: ENGINE_F10084_INIT,
            full_sim_10088: 1,
            game_mode_10092: 0,
            towed_flag_10096: 0,
            engine_on_10100: 1,
            hitch_mode_10104: 0,
            starter_req_10108: 0,
            pending_skip_10112: 0,
            triggers_active_10116: 0,
            fixed_load_10120: 0.0,
            towed_mass_10124: 0.0,
            inv_frame_10128: Mat3x4::IDENTITY,
            contact_count_10176: 0,
            push_count_10180: 0,
            contact_pts_10184: [Vec3::new(0.0, 0.0, ENGINE_CONTACT_INIT_Z); MAX_BODY_CONTACTS],
            contact_forces_a_10244: [Vec3::ZERO; MAX_BODY_CONTACTS],
            contact_forces_b_10304: [Vec3::ZERO; MAX_BODY_CONTACTS],
            push_a_10364: [Vec3::ZERO; MAX_BODY_PUSHES],
            push_b_10424: [Vec3::ZERO; MAX_BODY_PUSHES],
            wind_10484: Vec3::ZERO,
            patch_quads_10496: [[Vec3::ZERO; 4]; PATCH_QUAD_COUNT],
            patch_flags_10688: [0; PATCH_QUAD_COUNT],
            patch_count_10704: 0,
            throttle_10712: DEFAULT_THROTTLE_IDLE,
            brake_10716: 0.0,
            pedal_10720: 0.0,
            cruise_easing_10728: 0,
        }
    }
}

/// Sub-stepping integrator state (`+8740..+9787`).
#[derive(Debug, Clone, PartialEq)]
pub struct CabSubStepState {
    pub spring_force_8740: [f32; MAX_WHEELS],
    pub mats8772: [Mat3x4; 5],
    pub vel_9012: Vec3,
    pub spin_world_9024: Vec3,
    pub spin_body_9036: Vec3,
    pub omega_body_9048: Vec3,
    pub delta_omega_9060: Vec3,
    pub net_force_9072: Vec3,
    pub net_force_copy_9084: Vec3,
    pub force_9096: Vec3,
    pub force_9108: Vec3,
    pub force_9120: Vec3,
    pub force_9132: Vec3,
    pub net_torque_9144: Vec3,
    pub contact_torque_9156: Vec3,
    pub torque_9168: Vec3,
    pub torque_9180: Vec3,
    pub torque_9192: Vec3,
    pub torque_9204: Vec3,
    pub torque_9216: Vec3,
    pub torque_9228: Vec3,
    pub saved_speed_9240: f32,
    pub travel_9244: [f32; MAX_WHEELS],
    pub prev_travel_9276: [f32; MAX_WHEELS],
    pub prev_pts_9308: [Vec3; MAX_WHEELS],
    pub cur_pts_9404: [Vec3; MAX_WHEELS],
    pub frame_dt_9500: f32,
    pub elapsed_9504: f32,
    pub rot_dt_9508: f32,
    pub lin_dt_9512: f32,
    pub step_count_f_9516: f32,
    pub step_count_9520: i32,
    pub step_idx_9524: i32,
    pub wheel_pts_9528: [Vec3; MAX_WHEELS],
    pub normal_body_9624: Vec3,
    pub slope_tan_9636: Vec3,
    pub slope_dir_9648: Vec3,
    pub aux_9660: Vec3,
    pub aux_9672: Vec3,
    pub weight_9684: Vec3,
    pub slope_len_9696: f32,
    pub mat9700: Mat3x4,
    pub drag_force_9748: Vec3,
    pub drag_torque_9760: Vec3,
    pub step_active_9772: i32,
    pub state_step_9776: i32,
    pub i9780: i32,
    pub mode_9784: i32,
}

impl Default for CabSubStepState {
    fn default() -> Self {
        Self {
            spring_force_8740: [0.0; MAX_WHEELS],
            mats8772: [Mat3x4::IDENTITY; 5],
            vel_9012: Vec3::ZERO,
            spin_world_9024: Vec3::ZERO,
            spin_body_9036: Vec3::ZERO,
            omega_body_9048: Vec3::ZERO,
            delta_omega_9060: Vec3::ZERO,
            net_force_9072: Vec3::ZERO,
            net_force_copy_9084: Vec3::ZERO,
            force_9096: Vec3::ZERO,
            force_9108: Vec3::ZERO,
            force_9120: Vec3::ZERO,
            force_9132: Vec3::ZERO,
            net_torque_9144: Vec3::ZERO,
            contact_torque_9156: Vec3::ZERO,
            torque_9168: Vec3::ZERO,
            torque_9180: Vec3::ZERO,
            torque_9192: Vec3::ZERO,
            torque_9204: Vec3::ZERO,
            torque_9216: Vec3::ZERO,
            torque_9228: Vec3::ZERO,
            saved_speed_9240: 0.0,
            travel_9244: [0.0; MAX_WHEELS],
            prev_travel_9276: [0.0; MAX_WHEELS],
            prev_pts_9308: [Vec3::ZERO; MAX_WHEELS],
            cur_pts_9404: [Vec3::ZERO; MAX_WHEELS],
            frame_dt_9500: 0.1,
            elapsed_9504: PB_0_1_F32,
            rot_dt_9508: 0.1,
            lin_dt_9512: 0.1,
            step_count_f_9516: 0.1,
            step_count_9520: 1,
            step_idx_9524: 0,
            wheel_pts_9528: [Vec3::ZERO; MAX_WHEELS],
            normal_body_9624: Vec3::ZERO,
            slope_tan_9636: Vec3::ZERO,
            slope_dir_9648: AXIS_Z,
            aux_9660: Vec3::ZERO,
            aux_9672: Vec3::ZERO,
            weight_9684: Vec3::ZERO,
            slope_len_9696: 1.0,
            mat9700: Mat3x4::IDENTITY,
            drag_force_9748: Vec3::ZERO,
            drag_torque_9760: Vec3::ZERO,
            step_active_9772: 1,
            state_step_9776: 0,
            i9780: -1,
            mode_9784: 1,
        }
    }
}

/// 27 wear ramps, 7 control ramps, and 4 noise triggers.
#[derive(Debug, Clone, PartialEq)]
pub struct CabWearAndRampsState {
    pub wear_ramps: [WearRamp; WEAR_RAMP_COUNT],
    pub ramps: [ControlRamp; CONTROL_RAMP_COUNT],
    pub triggers: [CabNoiseTrigger; NOISE_TRIGGER_COUNT],
}

impl Default for CabWearAndRampsState {
    fn default() -> Self {
        Self {
            wear_ramps: [WearRamp::default(); WEAR_RAMP_COUNT],
            ramps: [ControlRamp::new(); CONTROL_RAMP_COUNT],
            triggers: [CabNoiseTrigger::default(); NOISE_TRIGGER_COUNT],
        }
    }
}

/// Telemetry & end-of-frame snapshot fields (`+10736..+15519`).
#[derive(Debug, Clone, PartialEq)]
pub struct CabSnapshotState {
    pub mat10736: Mat3x4,
    pub mat10784: Mat3x4,
    pub saved_vel_10832: Vec3,
    pub saved_proj_vel_10844: Vec3,
    pub saved_fwd_vel_10856: Vec3,
    pub saved_body_spin_10868: Vec3,
    pub saved_hubs_10880: [Vec3; MAX_WHEELS],
    pub saved_local_hubs_10976: [Vec3; MAX_WHEELS],
    pub saved_ground_normal_11072: Vec3,
    pub saved_gravity_13072: Vec3,
    pub saved_angles_13084: Vec3,
    pub saved_speed_13096: f32,
    pub saved_proj_speed_13100: f32,
    pub saved_fwd_speed_13104: f32,
    pub saved_odo_13112: f64,
    pub wheel_count_copy_13120: i32,
    pub tipped_13124: i32,
    pub saved_spring_13128: [f32; MAX_WHEELS],
    pub saved_steer_13160: f32,
    pub saved_wheel_angle_13164: [f32; MAX_WHEELS],
    pub saved_slip_angle_13196: [f32; MAX_WHEELS],
    pub local_eff_grav_13228: Vec3,
    pub ang_accel_13240: Vec3,
    pub saved_mass_hubs_13252: [Vec3; MAX_WHEELS],
    pub saved_mass_hub_lens_13348: [f32; MAX_WHEELS],
    pub saved_airborne_13380: [i32; MAX_WHEELS],
    pub saved_all_airborne_13412: i32,
    pub saved_any_airborne_13416: i32,
    pub saved_wheel_slip_13420: [i32; MAX_WHEELS],
    pub saved_locked_13452: [i32; MAX_WHEELS],
    pub saved_is_player_13484: i32,
    pub saved_mass_13488: f32,
    pub water_drag_coeff_13492: f32,
    pub saved_inertia_13496: Vec3,
    pub braking_flag_13508: i32,
    pub reverse_flag_13512: i32,
    pub launch_flag_13516: i32,
    pub saved_brake_15312: f32,
    pub saved_gear_15320: i32,
    pub saved_gear_max_15324: i32,
    pub saved_target_15332: i32,
    pub hit_impulse_15336: [i32; MAX_WHEELS],
    pub hit_steer_15368: i32,
    pub last_hit_step_15372: i32,
    pub saved_shift_start_15376: f32,
    pub saved_start_time_15380: f32,
    pub skid_flag_15384: i32,
    pub skid_pts_15388: [Vec3; 2],
    pub shift_out_15412: i32,
    pub saved_throttle_15416: f32,
    pub saved_rpm_15420: f32,
    pub saved_rpm_clamped_15424: f32,
    pub saved_torque_rpm_15428: f32,
    pub water_depth_15432: f32,
    pub in_water_15436: i32,
    pub brake_active_15440: i32,
    pub room_replaced_15444: i32,
    pub gravel_hit_15448: i32,
    pub gravel_impulse_15452: Vec3,
    pub gravel_point_15464: Vec3,
    pub saved_fuel_max_15480: f32,
    pub saved_clutch_15488: i32,
    pub puncture_flag_15492: i32,
    pub random_step_flag_15496: i32,
    pub pending_mode_15500: i32,
    pub saved_gearbox_wear_15504: i32,
    pub wear_mask_15508: i32,
    pub steer_wear_15512: i32,
}

impl Default for CabSnapshotState {
    fn default() -> Self {
        Self {
            mat10736: Mat3x4::IDENTITY,
            mat10784: Mat3x4::IDENTITY,
            saved_vel_10832: Vec3::ZERO,
            saved_proj_vel_10844: Vec3::ZERO,
            saved_fwd_vel_10856: Vec3::ZERO,
            saved_body_spin_10868: Vec3::ZERO,
            saved_hubs_10880: [Vec3::ZERO; MAX_WHEELS],
            saved_local_hubs_10976: [Vec3::ZERO; MAX_WHEELS],
            saved_ground_normal_11072: Vec3::ZERO,
            saved_gravity_13072: Vec3::ZERO,
            saved_angles_13084: Vec3::ZERO,
            saved_speed_13096: 0.0,
            saved_proj_speed_13100: 0.0,
            saved_fwd_speed_13104: 0.0,
            saved_odo_13112: 0.0,
            wheel_count_copy_13120: 0,
            tipped_13124: 0,
            saved_spring_13128: [0.0; MAX_WHEELS],
            saved_steer_13160: 0.0,
            saved_wheel_angle_13164: [0.0; MAX_WHEELS],
            saved_slip_angle_13196: [0.0; MAX_WHEELS],
            local_eff_grav_13228: Vec3::ZERO,
            ang_accel_13240: Vec3::ZERO,
            saved_mass_hubs_13252: [Vec3::ZERO; MAX_WHEELS],
            saved_mass_hub_lens_13348: [0.0; MAX_WHEELS],
            saved_airborne_13380: [0; MAX_WHEELS],
            saved_all_airborne_13412: 0,
            saved_any_airborne_13416: 0,
            saved_wheel_slip_13420: [0; MAX_WHEELS],
            saved_locked_13452: [0; MAX_WHEELS],
            saved_is_player_13484: 0,
            saved_mass_13488: 0.0,
            water_drag_coeff_13492: 0.0,
            saved_inertia_13496: Vec3::ZERO,
            braking_flag_13508: 0,
            reverse_flag_13512: 0,
            launch_flag_13516: 0,
            saved_brake_15312: 0.0,
            saved_gear_15320: 1,
            saved_gear_max_15324: 0,
            saved_target_15332: 1,
            hit_impulse_15336: [0; MAX_WHEELS],
            hit_steer_15368: 0,
            last_hit_step_15372: 0,
            saved_shift_start_15376: 0.0,
            saved_start_time_15380: 0.0,
            skid_flag_15384: 0,
            skid_pts_15388: [Vec3::ZERO; 2],
            shift_out_15412: 0,
            saved_throttle_15416: 0.0,
            saved_rpm_15420: 0.0,
            saved_rpm_clamped_15424: 0.0,
            saved_torque_rpm_15428: 0.0,
            water_depth_15432: 0.0,
            in_water_15436: 0,
            brake_active_15440: 0,
            room_replaced_15444: 0,
            gravel_hit_15448: 0,
            gravel_impulse_15452: Vec3::ZERO,
            gravel_point_15464: Vec3::ZERO,
            saved_fuel_max_15480: 0.0,
            saved_clutch_15488: 0,
            puncture_flag_15492: 0,
            random_step_flag_15496: 0,
            pending_mode_15500: 0,
            saved_gearbox_wear_15504: 0,
            wear_mask_15508: 0,
            steer_wear_15512: 0,
        }
    }
}

/// Per-cab AI driver and police controller tail state (`TruckCarCab +16424..+16575`).
#[derive(Debug, Clone, PartialEq)]
pub struct CabAiDriverState {
    pub i16424: i32,
    pub stuck_flag_16428: i32,
    pub i16432: i32,
    pub i16436: i32,
    pub stuck_timer_16440: f64,
    pub d16448: f64,
    pub heading_lat_16456: f64,
    pub fw_16464: [f32; 3],
    pub lane_slot_16476: i32,
    pub swing_steps_16480: i32,
    pub gear_block_mask_16484: u32,
    pub brake_mask_16488: u32,
    pub state_16492: i32,
    pub flags_16496: u32,
    pub reverse_lane_16500: i32,
    pub aggressive_16504: i32,
    pub max_lane_16508: i32,
    pub i16512: i32,
    pub i16516: i32,
    pub i16520: [i32; 4],
    pub warn_stamp_16536: f64,
    pub last_hit_16544: f64,
    pub lane_step_16552: f64,
    pub room_left_16560: f64,
    pub lat_offset_16568: f64,
}

impl Default for CabAiDriverState {
    fn default() -> Self {
        Self {
            i16424: 0,
            stuck_flag_16428: 0,
            i16432: 0,
            i16436: 0,
            stuck_timer_16440: 0.0,
            d16448: 0.0,
            heading_lat_16456: 0.0,
            fw_16464: [0.0; 3],
            lane_slot_16476: 0,
            swing_steps_16480: 10,
            gear_block_mask_16484: 0,
            brake_mask_16488: 0,
            state_16492: 0,
            flags_16496: 0,
            reverse_lane_16500: 0,
            aggressive_16504: 0,
            max_lane_16508: 0,
            i16512: -1,
            i16516: -1,
            i16520: [0; 4],
            warn_stamp_16536: 0.0,
            last_hit_16544: 0.0,
            lane_step_16552: f64::from_bits(0x400c_0000_0000_0000), // 3.5
            room_left_16560: -1.0,
            lat_offset_16568: 0.0,
        }
    }
}

/// Complete pointer-free pure-Rust vehicle cab physics state (`TruckCarCab`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct VehicleCabState {
    pub pose: CabPoseAndKinematics,
    pub wheels: CabWheelsState,
    pub drivetrain: CabDrivetrainState,
    pub engine: CabEngineControlState,
    pub substep: CabSubStepState,
    pub wear: CabWearAndRampsState,
    pub snap: CabSnapshotState,
    pub ai_driver: CabAiDriverState,
}
