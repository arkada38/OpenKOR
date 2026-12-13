//! Pure-Rust police helicopter flight and obstacle-avoidance autopilot.
//!
//! Port of `src/truck/copter_step.cpp` ( in), keeping
//! live damping flush (`f3212..f3228`) before `Copter_SideDrift`, the exact
//! `dt` `f64`-vs-`f32` precision split, 4-pass ground clearance probing, yaw
//! PID + hover wobble (`0..=32767` `rand_i32` contract), forward slope climb/
//! brake (`!(slopeRatio >= 0.5)`), NaN-safe `PlaneCircle` arc selection,
//! bounded left/right turn simulations with side-tagged `World_Fatal`,
//! corner-trap/sticky recovery, and altitude-hold PID.

use openkor_math::{Mat3x4, Vec3, safe_acos, safe_sqrt};

use crate::{le_or_unordered, lt_or_unordered};

const FAR_DIST: f32 = 100_000.0;
const WOBBLE_RAND_SCALE_F32: f32 = 3.051_851e-5;
const YAW_RAMP_MIN: f64 = 0.400_000_005_960_464_5;
const YAW_RAMP_INV_SPAN: f64 = 1.666_666_683_223_512_6;
const ALT_RAMP_MIN: f64 = 0.600_000_023_841_857_9;
const ALT_RAMP_INV_SPAN: f64 = 2.500_000_149_011_621;
const WALL_NORMAL_Z_LIMIT: f64 = 0.800_000_011_920_929;
const HALF_PI_AVOID: f64 = core::f64::consts::FRAC_PI_2;
const HALF_PI_CORNER: f64 = 1.570_796_283_083_506_5;
const CORNER_DIAG_FACTOR_F32: f32 = 1.414_427_2;
const ROT_45_RAD: f32 = core::f32::consts::FRAC_PI_4;

/// Frame timing, tuning constants, and world axes passed to [`step_copter`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CopterParams {
    /// Full-precision frame step (`Game_FrameTime()`).
    pub dt: f64,
    /// Turn angular acceleration (`g_hel67b290`).
    pub turn_accel: f32,
    /// Maximum yaw rate (`g_hel67b294`).
    pub max_turn_rate: f32,
    /// Hover wobble amplitude (`g_hel67b2a8`).
    pub wobble_amp: f32,
    /// Turn-simulation horizon (`g_hel6f2c38`).
    pub turn_sim_horizon: f32,
    pub axis_y: Vec3,
    pub axis_z: Vec3,
}

/// Helicopter inputs and read-modify-write autopilot state for [`step_copter`].
///
/// World position (`pos36`) is stored in `world_mat.m[9..12]`, mirroring
/// `TruckCopter`'s union alias with zero redundant state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CopterState {
    // Read-only inputs for this step.
    pub world_mat: Mat3x4,
    pub inv_mat: Mat3x4,
    pub vel: Vec3,
    pub ang_vel_z: f32,
    pub mode: i32,
    pub target_alt_dm: i32,
    pub has_aim: bool,
    pub aim: Vec3,

    // Read-modify-write autopilot state.
    pub ground_hit: Vec3,
    pub obs_hit: Vec3,
    pub obs_normal: Vec3,
    pub sticky_obs_dir: i32,
    pub damping: [f32; 5],
    pub yaw_wobble_phase: f32,
    pub yaw_wobble_vel: f32,
    pub alt_wobble_phase: f32,
    pub alt_wobble_vel: f32,
    pub cmd_yaw_dir: i32,
    pub cmd_brake_dir: i32,
    pub cmd_climb_flag: i32,
    pub cmd_yaw: f32,
    pub cmd_brake: f32,
    pub cmd_alt: f32,
    pub corner_trap_dir: i32,
    pub saved_hit: Vec3,
}

impl Default for CopterState {
    fn default() -> Self {
        Self {
            world_mat: Mat3x4::IDENTITY,
            inv_mat: Mat3x4::IDENTITY,
            vel: Vec3::ZERO,
            ang_vel_z: 0.0,
            mode: 0,
            target_alt_dm: 0,
            has_aim: false,
            aim: Vec3::ZERO,
            ground_hit: Vec3::ZERO,
            obs_hit: Vec3::ZERO,
            obs_normal: Vec3::ZERO,
            sticky_obs_dir: 0,
            damping: [0.0; 5],
            yaw_wobble_phase: 0.0,
            yaw_wobble_vel: 0.0,
            alt_wobble_phase: 0.0,
            alt_wobble_vel: 0.0,
            cmd_yaw_dir: 0,
            cmd_brake_dir: 0,
            cmd_climb_flag: 0,
            cmd_yaw: 0.0,
            cmd_brake: 0.0,
            cmd_alt: 0.0,
            corner_trap_dir: 0,
            saved_hit: Vec3::ZERO,
        }
    }
}

/// Host callbacks required by [`step_copter`].
pub trait CopterHost {
    /// Invoked immediately after computing frame damping factors (`f3212..f3228`),
    /// before [`side_drift`](Self::side_drift), so host code reading `f3216`/`f3228`
    /// observes fresh values.
    fn on_damping_updated(&mut self, damping: [f32; 5]);

    /// Ground clearance ray probe (`Query_4e7261`, masked `& 1`), returning `(hit_pt, hit_normal)`.
    fn query_ground(&mut self, radius_bits: i32, start: Vec3, end: Vec3) -> Option<(Vec3, Vec3)>;

    /// Obstacle ray probe (`Query_4e7566`, masked `& 1`), returning `(hit_pt, hit_normal)`.
    fn query_obstacle(&mut self, radius_bits: i32, start: Vec3, end: Vec3) -> Option<(Vec3, Vec3)>;

    /// Evaluates lateral stopping distance (`Copter_SideDrift`).
    fn side_drift(&mut self, fwd_horiz: Vec3) -> f32;

    /// Intersects the turning circle with an obstacle plane (`Copter_PlaneCircle`),
    /// returning `Some((hit_point, arc_distance))` when the return code is non-zero.
    #[allow(clippy::too_many_arguments)]
    fn plane_circle(
        &mut self,
        plane_pt: Vec3,
        normal: Vec3,
        center: Vec3,
        dir: Vec3,
        speed: f32,
        up_axis: Vec3,
        ang_vel: f32,
    ) -> Option<(Vec3, f32)>;

    /// Wraps an angle into `[0, 2π)` (`Angle_F2Pi`).
    fn angle_f2pi(&mut self, angle: f32) -> f32;

    /// Returns a 15-bit pseudo-random integer in `0..=32767` (MSVC/VC6 `RAND_MAX` contract).
    fn rand_i32(&mut self) -> i32;

    /// Reports turn-simulation overflow (`World_Fatal(&s_67b4f8)` for left, `&s_67b4cc` for right).
    fn fatal_turn_overflow(&mut self, is_left: bool);
}

#[inline]
fn clamp_neg1_to_0(v: f64) -> f64 {
    if lt_or_unordered(v, -1.0) {
        -1.0
    } else if v > 0.0 {
        0.0
    } else {
        v
    }
}

#[inline]
fn update_wobble(
    phase: &mut f32,
    vel: &mut f32,
    dt_d: f64,
    wobble_amp: f32,
    host: &mut impl CopterHost,
) -> f32 {
    let r = 0.5 - f64::from(host.rand_i32()) * f64::from(WOBBLE_RAND_SCALE_F32);
    *vel = ((dt_d * 2.0) * r + f64::from(*vel)) as f32;
    if f64::from(*vel) > 1.0 {
        *vel = 0.0;
    }
    if lt_or_unordered(f64::from(*vel), -1.0) {
        *vel = 0.0;
    }
    let next_phase = (dt_d * f64::from(*vel) + f64::from(*phase)) as f32;
    *phase = host.angle_f2pi(next_phase);
    (f64::from(*phase).sin() * f64::from(wobble_amp)) as f32
}

/// Executes one autopilot step of the police helicopter controller (`Copter_Step`).
pub fn step_copter<H: CopterHost>(params: &CopterParams, state: &mut CopterState, host: &mut H) {
    let pos = Vec3::new(
        state.world_mat.m[9],
        state.world_mat.m[10],
        state.world_mat.m[11],
    );

    // 1. Frame damping factors and horizontal forward unit vector.
    // Full f64 `params.dt` is used only for `dt10` and `update_wobble`; all other
    // step calculations promote `dt = params.dt as f32` to match.
    let dt_d = params.dt;
    let dt = dt_d as f32;
    let dt_f = f64::from(dt);
    let dt10 = dt_d * 10.0;
    let damp_90 = 0.9_f64.powf(dt10) as f32;
    let damp_99 = 0.99_f64.powf(dt10) as f32;
    let damp_92 = 0.92_f64.powf(dt10) as f32;
    state.damping = [damp_90, damp_99, damp_90, damp_92, damp_90];
    host.on_damping_updated(state.damping);

    let m0 = &state.world_mat.m;
    let ay = params.axis_y;
    let az = params.axis_z;
    let fwd_x = f64::from(ay.z) * f64::from(m0[6])
        + f64::from(ay.y) * f64::from(m0[3])
        + f64::from(ay.x) * f64::from(m0[0]);
    let fwd_y = f64::from(ay.z) * f64::from(m0[7])
        + f64::from(ay.y) * f64::from(m0[4])
        + f64::from(ay.x) * f64::from(m0[1]);
    let fwd_z = f64::from(ay.z) * f64::from(m0[8])
        + f64::from(ay.y) * f64::from(m0[5])
        + f64::from(ay.x) * f64::from(m0[2]);
    let c1x = (fwd_z * f64::from(az.y) - fwd_y * f64::from(az.z)) as f32;
    let c1y = (fwd_x * f64::from(az.z) - fwd_z * f64::from(az.x)) as f32;
    let c1z = fwd_y * f64::from(az.x) - fwd_x * f64::from(az.y);
    let horiz_raw = Vec3::new(
        (f64::from(c1y) * f64::from(az.z) - c1z * f64::from(az.y)) as f32,
        (c1z * f64::from(az.x) - f64::from(c1x) * f64::from(az.z)) as f32,
        (f64::from(c1x) * f64::from(az.y) - f64::from(c1y) * f64::from(az.x)) as f32,
    );
    let fwd_horiz = horiz_raw.normalized();

    let m48 = &state.inv_mat.m;
    let fwd_speed = (f64::from(m48[7]) * f64::from(state.vel.z)
        + f64::from(state.vel.y) * f64::from(m48[4])
        + f64::from(m48[1]) * f64::from(state.vel.x)) as f32;
    let speed_sign = if f64::from(fwd_speed) > 0.0 {
        1.0_f32
    } else {
        -1.0_f32
    };
    let look_ahead =
        (((dt_f / (1.0 - f64::from(state.damping[2]))) * 2.0) * f64::from(fwd_speed)) as f32;

    // 2. Vertical ground-clearance ray probe (4 widening ranges, fallback to pos - targetAlt).
    let neg_zx = -f64::from(az.x);
    let neg_zy = (-f64::from(az.y)) as f32;
    let neg_zz = (-f64::from(az.z)) as f32;
    let target_alt = (f64::from(state.target_alt_dm) * 0.1) as f32;
    let down_x = neg_zx * f64::from(target_alt);
    let down_y = (f64::from(neg_zy) * f64::from(target_alt)) as f32;
    let down_z = (f64::from(neg_zz) * f64::from(target_alt)) as f32;
    let up_step = Vec3::new((-down_x) as f32, -down_y, -down_z);
    let down_step = Vec3::new((down_x + down_x) as f32, down_y + down_y, down_z + down_z);

    let mut probe_scale = 1.0_f32;
    let mut ground_found = false;
    let ground_radius_bits = 1.0_f32.to_bits() as i32;
    for _ in 0..4 {
        let up_mult = f64::from(probe_scale) - 1.0;
        let ray_start = Vec3::new(
            (f64::from((f64::from(up_step.x) * up_mult) as f32) + f64::from(pos.x)) as f32,
            (f64::from((up_mult * f64::from(up_step.y)) as f32) + f64::from(pos.y)) as f32,
            (up_mult * f64::from(up_step.z) + f64::from(pos.z)) as f32,
        );
        let ray_end = Vec3::new(
            ((f64::from(down_step.x) * f64::from(probe_scale)
                + f64::from(fwd_horiz.x) * f64::from(look_ahead))
                + f64::from(pos.x)) as f32,
            (f64::from(
                (f64::from((f64::from(down_step.y) * f64::from(probe_scale)) as f32)
                    + f64::from((f64::from(fwd_horiz.y) * f64::from(look_ahead)) as f32))
                    as f32,
            ) + f64::from(pos.y)) as f32,
            (f64::from(
                (f64::from((f64::from(down_step.z) * f64::from(probe_scale)) as f32)
                    + f64::from((f64::from(fwd_horiz.z) * f64::from(look_ahead)) as f32))
                    as f32,
            ) + f64::from(pos.z)) as f32,
        );
        if let Some((hit_pt, _)) = host.query_ground(ground_radius_bits, ray_start, ray_end) {
            state.ground_hit = hit_pt;
            ground_found = true;
            break;
        }
        probe_scale = (f64::from(probe_scale) * 4.0) as f32;
    }
    if !ground_found {
        let alt_d = f64::from(state.target_alt_dm);
        let ox = (f64::from((alt_d * f64::from(az.x)) as f32) * f64::from(0.1_f32)) as f32;
        let oy = (f64::from((alt_d * f64::from(az.y)) as f32) * f64::from(0.1_f32)) as f32;
        let oz = (alt_d * f64::from(az.z)) * f64::from(0.1_f32);
        state.ground_hit = Vec3::new(
            (f64::from(pos.x) - f64::from(ox)) as f32,
            (f64::from(pos.y) - f64::from(oy)) as f32,
            (f64::from(pos.z) - oz) as f32,
        );
    }

    // 3. Target yaw steering controller + hover yaw wobble.
    if state.cmd_yaw_dir == 0 && state.has_aim {
        let aim_x = f64::from(m48[6]) * f64::from(state.aim.z)
            + f64::from(m48[3]) * f64::from(state.aim.y)
            + f64::from(m48[0]) * f64::from(state.aim.x)
            + f64::from(m48[9]);
        let aim_y = f64::from(m48[7]) * f64::from(state.aim.z)
            + f64::from(m48[1]) * f64::from(state.aim.x)
            + f64::from(m48[4]) * f64::from(state.aim.y)
            + f64::from(m48[10]);
        let mut yaw_cmd = -aim_x.atan2(aim_y);
        let stop_angle = ((dt_f * f64::from(state.ang_vel_z)).abs()
            * (1.0 / (1.0 - f64::from(state.damping[3])))
            + 0.01) as f32;
        if yaw_cmd * f64::from(state.ang_vel_z) > 0.0 {
            let abs_yaw = yaw_cmd.abs();
            if lt_or_unordered(abs_yaw, f64::from(stop_angle)) {
                if lt_or_unordered(abs_yaw, f64::from(stop_angle) * f64::from(0.4_f32)) {
                    if state.mode == 10 {
                        yaw_cmd *= -10.0;
                        state.cmd_yaw_dir = if yaw_cmd > 0.0 { 1 } else { -1 };
                    } else {
                        yaw_cmd = 0.0;
                    }
                } else {
                    yaw_cmd = (abs_yaw / f64::from(stop_angle) - YAW_RAMP_MIN)
                        * yaw_cmd
                        * YAW_RAMP_INV_SPAN;
                    state.cmd_yaw_dir = if yaw_cmd > 0.0 { 1 } else { -1 };
                }
            }
        }
        state.cmd_yaw = yaw_cmd as f32;

        let hover_wobble =
            state.mode == 3 || state.mode == 11 || (state.mode == 10 && f64::from(fwd_speed) < 2.0);
        if hover_wobble {
            let wob = update_wobble(
                &mut state.yaw_wobble_phase,
                &mut state.yaw_wobble_vel,
                dt_d,
                params.wobble_amp,
                host,
            );
            state.cmd_yaw = (f64::from(wob) + f64::from(state.cmd_yaw)) as f32;
        }
    }

    // 4. Forward obstacle probe, slope climb check, and braking ramp.
    let side_drift = (f64::from(host.side_drift(fwd_horiz)) + 5.0) as f32;
    let probe_dist = (f64::from(side_drift) * 1.5) as f32;
    let signed_probe = (if f64::from(fwd_speed) < 0.0 {
        -1.0
    } else {
        1.0
    }) * f64::from(probe_dist);
    let probe_vec = Vec3::new(
        (f64::from(fwd_horiz.x) * signed_probe) as f32,
        (f64::from(fwd_horiz.y) * signed_probe) as f32,
        (f64::from(fwd_horiz.z) * signed_probe) as f32,
    );
    let fwd_end = Vec3::new(
        (f64::from(probe_vec.x) + f64::from(pos.x)) as f32,
        (f64::from(probe_vec.y) + f64::from(pos.y)) as f32,
        (f64::from(probe_vec.z) + f64::from(pos.z)) as f32,
    );
    let fwd_hit_opt = host.query_obstacle(1.5_f32.to_bits() as i32, pos, fwd_end);
    let fwd_hit = fwd_hit_opt.is_some();

    let mut fwd_hit_dist = FAR_DIST;
    let mut best_hit_pt = Vec3::ZERO;
    let mut best_hit_norm = Vec3::ZERO;
    if let Some((pt, nm)) = fwd_hit_opt {
        let diff = Vec3::new(
            (f64::from(pos.x) - f64::from(pt.x)) as f32,
            (f64::from(pos.y) - f64::from(pt.y)) as f32,
            (f64::from(pos.z) - f64::from(pt.z)) as f32,
        );
        fwd_hit_dist = diff.length() as f32;
        best_hit_pt = pt;
        best_hit_norm = nm;
    }

    let margin = f64::from(probe_dist) - f64::from(side_drift);
    let mid_dist = (margin * 0.5 + f64::from(side_drift)) as f32;
    let far_dist = (margin * 0.7 + f64::from(side_drift)) as f32;
    let mid_span = (f64::from(mid_dist) - f64::from(side_drift)) as f32;
    let far_span = (f64::from(far_dist) - f64::from(side_drift)) as f32;
    let raw_brake_d = (f64::from(fwd_hit_dist) - f64::from(mid_dist)) / f64::from(mid_span);
    let raw_brake = raw_brake_d as f32;
    let raw_steer = ((f64::from(fwd_hit_dist) - f64::from(far_dist)) / f64::from(far_span)) as f32;
    let mut brake_val = clamp_neg1_to_0(raw_brake_d) as f32;
    let mut steer_val = clamp_neg1_to_0(f64::from(raw_steer)) as f32;

    let mut did_brake = false;
    let mut did_climb = false;
    if fwd_hit {
        let c0x = f64::from(best_hit_norm.y) * f64::from(fwd_horiz.z)
            - f64::from(fwd_horiz.y) * f64::from(best_hit_norm.z);
        let c0y = f64::from(fwd_horiz.x) * f64::from(best_hit_norm.z)
            - f64::from(fwd_horiz.z) * f64::from(best_hit_norm.x);
        let c0z = f64::from(fwd_horiz.y) * f64::from(best_hit_norm.x)
            - f64::from(fwd_horiz.x) * f64::from(best_hit_norm.y);
        let tangent_raw = Vec3::new(
            (c0y * f64::from(best_hit_norm.z) - c0z * f64::from(best_hit_norm.y)) as f32,
            (c0z * f64::from(best_hit_norm.x) - f64::from(best_hit_norm.z) * c0x) as f32,
            (f64::from(best_hit_norm.y) * c0x - c0y * f64::from(best_hit_norm.x)) as f32,
        );
        let slope_dir = tangent_raw.normalized();
        if f64::from(best_hit_norm.z) > 0.0 && f64::from(fwd_speed) != 0.0 {
            let slope_ratio = f64::from(slope_dir.z)
                / safe_sqrt(
                    f64::from(slope_dir.y) * f64::from(slope_dir.y)
                        + f64::from(slope_dir.x) * f64::from(slope_dir.x),
                );
            let climb_ratio = f64::from(state.vel.z) / f64::from(fwd_speed).abs();
            if lt_or_unordered(slope_ratio, 0.5) {
                state.cmd_climb_flag = 1;
                state.cmd_alt = 1.0;
                did_climb = true;
            }
            if slope_ratio > climb_ratio && f64::from(brake_val) < 0.0 {
                state.cmd_brake_dir = speed_sign as i32;
                did_brake = true;
                state.cmd_brake = (f64::from(brake_val) * f64::from(speed_sign)) as f32;
            }
        }
    }

    // 5. Left/Right/Center obstacle avoidance arcs and sticky corner recovery.
    if state.mode != 1 {
        let rot_left = Mat3x4::rotation_z(ROT_45_RAD);
        let left_off = probe_vec.transform_dir(&rot_left);
        let left_end = Vec3::new(
            (f64::from(left_off.x) + f64::from(pos.x)) as f32,
            (f64::from(left_off.y) + f64::from(pos.y)) as f32,
            (f64::from(left_off.z) + f64::from(pos.z)) as f32,
        );
        let rot_right = Mat3x4::rotation_z(-ROT_45_RAD);
        let right_off = probe_vec.transform_dir(&rot_right);
        let right_end = Vec3::new(
            (f64::from(right_off.x) + f64::from(pos.x)) as f32,
            (f64::from(right_off.y) + f64::from(pos.y)) as f32,
            (f64::from(right_off.z) + f64::from(pos.z)) as f32,
        );

        let left_hit_opt = host.query_obstacle(0, pos, left_end);
        let right_hit_opt = host.query_obstacle(0, pos, right_end);
        let (left_hit_pt, left_hit_norm) = left_hit_opt.unwrap_or((Vec3::ZERO, Vec3::ZERO));
        let (right_hit_pt, right_hit_norm) = right_hit_opt.unwrap_or((Vec3::ZERO, Vec3::ZERO));

        let left_dist = if left_hit_opt.is_some() {
            Vec3::new(
                (f64::from(left_hit_pt.x) - f64::from(pos.x)) as f32,
                (f64::from(left_hit_pt.y) - f64::from(pos.y)) as f32,
                (f64::from(left_hit_pt.z) - f64::from(pos.z)) as f32,
            )
            .length() as f32
        } else {
            FAR_DIST
        };
        let right_dist = if right_hit_opt.is_some() {
            Vec3::new(
                (f64::from(right_hit_pt.x) - f64::from(pos.x)) as f32,
                (f64::from(right_hit_pt.y) - f64::from(pos.y)) as f32,
                (f64::from(right_hit_pt.z) - f64::from(pos.z)) as f32,
            )
            .length() as f32
        } else {
            FAR_DIST
        };

        let eval_plane_circle = |hit_pt: Vec3,
                                 hit_norm: Vec3,
                                 host: &mut H|
         -> Option<(Vec3, f32)> {
            let mut d = (f64::from(pos.x) - f64::from(hit_pt.x)) * f64::from(hit_norm.x)
                + (f64::from(pos.y) - f64::from(hit_pt.y)) * f64::from(hit_norm.y)
                + (f64::from(pos.z) - f64::from(hit_pt.z)) * f64::from(hit_norm.z);
            let min_d = (f64::from(fwd_speed).abs() * 0.2 + 2.25) as f32;
            if d > f64::from(min_d) {
                d = f64::from(min_d);
            }
            let ox = (f64::from((d * f64::from(hit_norm.x)) as f32) * f64::from(0.9_f32)) as f32;
            let oy = (f64::from((f64::from(hit_norm.y) * d) as f32) * f64::from(0.9_f32)) as f32;
            let oz = (d * f64::from(hit_norm.z)) * f64::from(0.9_f32);
            let plane_pt = Vec3::new(
                (f64::from(ox) + f64::from(hit_pt.x)) as f32,
                (f64::from(oy) + f64::from(hit_pt.y)) as f32,
                (oz + f64::from(hit_pt.z)) as f32,
            );
            host.plane_circle(
                plane_pt,
                hit_norm,
                pos,
                fwd_horiz,
                fwd_speed,
                az,
                state.ang_vel_z,
            )
        };

        let mut left_at = Vec3::ZERO;
        let mut center_at = Vec3::ZERO;
        let mut right_at = Vec3::ZERO;
        let mut left_arc_dist = FAR_DIST;
        let mut center_arc_dist = FAR_DIST;
        let mut right_arc_dist = FAR_DIST;
        let mut left_arc_ok = false;
        let mut center_arc_ok = false;
        let mut right_arc_ok = false;

        if left_hit_opt.is_some()
            && let Some((at, angle)) = eval_plane_circle(left_hit_pt, left_hit_norm, host)
        {
            left_at = at;
            left_arc_dist = angle;
            left_arc_ok = true;
            let sx =
                f64::from(fwd_horiz.z) * f64::from(az.y) - f64::from(fwd_horiz.y) * f64::from(az.z);
            let sy =
                f64::from(fwd_horiz.x) * f64::from(az.z) - f64::from(fwd_horiz.z) * f64::from(az.x);
            let sz =
                f64::from(fwd_horiz.y) * f64::from(az.x) - f64::from(fwd_horiz.x) * f64::from(az.y);
            let dz = (f64::from(left_at.z) - f64::from(pos.z)) as f32;
            let proj = ((f64::from(left_at.x) - f64::from(pos.x)) * sx
                + sz * f64::from(dz)
                + sy * (f64::from(left_at.y) - f64::from(pos.y))) as f32;
            if f64::from(proj) < 1.5 {
                left_arc_ok = false;
                left_arc_dist = FAR_DIST;
            }
        }
        if fwd_hit && let Some((at, angle)) = eval_plane_circle(best_hit_pt, best_hit_norm, host) {
            center_at = at;
            center_arc_dist = angle;
            center_arc_ok = true;
        }
        if right_hit_opt.is_some()
            && let Some((at, angle)) = eval_plane_circle(right_hit_pt, right_hit_norm, host)
        {
            right_at = at;
            right_arc_dist = angle;
            right_arc_ok = true;
            let sx =
                f64::from(fwd_horiz.y) * f64::from(az.z) - f64::from(fwd_horiz.z) * f64::from(az.y);
            let sy =
                f64::from(fwd_horiz.z) * f64::from(az.x) - f64::from(fwd_horiz.x) * f64::from(az.z);
            let sz =
                f64::from(fwd_horiz.x) * f64::from(az.y) - f64::from(fwd_horiz.y) * f64::from(az.x);
            let dz = (f64::from(right_at.z) - f64::from(pos.z)) as f32;
            let proj = ((f64::from(right_at.x) - f64::from(pos.x)) * sx
                + sz * f64::from(dz)
                + sy * (f64::from(right_at.y) - f64::from(pos.y))) as f32;
            if f64::from(proj) < 1.5 {
                right_arc_ok = false;
                right_arc_dist = FAR_DIST;
            }
        }

        let mut sel_pt = best_hit_pt;
        let mut sel_norm = best_hit_norm;
        let mut sel_dist = FAR_DIST;
        let mut has_arc = false;
        if left_arc_ok || right_arc_ok || center_arc_ok {
            if left_arc_ok
                && le_or_unordered(left_arc_dist, right_arc_dist)
                && le_or_unordered(left_arc_dist, center_arc_dist)
            {
                sel_dist = left_arc_dist;
                sel_pt = left_at;
                sel_norm = left_hit_norm;
            } else if right_arc_ok && le_or_unordered(right_arc_dist, center_arc_dist) {
                sel_dist = right_arc_dist;
                sel_pt = right_at;
                sel_norm = right_hit_norm;
            } else if center_arc_ok {
                sel_dist = center_arc_dist;
                sel_pt = center_at;
                sel_norm = best_hit_norm;
            }
            if lt_or_unordered(sel_dist, probe_dist) {
                brake_val = clamp_neg1_to_0(
                    (f64::from(sel_dist) - f64::from(mid_dist)) / f64::from(mid_span),
                ) as f32;
                steer_val = clamp_neg1_to_0(
                    (f64::from(sel_dist) - f64::from(far_dist)) / f64::from(far_span),
                ) as f32;
                has_arc = true;
            }
        }

        let cross_z = (f64::from(fwd_horiz.x) * f64::from(sel_norm.y)
            - f64::from(fwd_horiz.y) * f64::from(sel_norm.x)) as f32;

        let mut do_avoid = false;
        if has_arc
            && f64::from(sel_norm.z).abs() < WALL_NORMAL_Z_LIMIT
            && f64::from(steer_val) < 0.0
        {
            let dot_n = f64::from(sel_norm.y) * f64::from(fwd_horiz.y)
                + f64::from(sel_norm.x) * f64::from(fwd_horiz.x)
                + f64::from(sel_norm.z) * f64::from(fwd_horiz.z);
            if safe_acos(dot_n).abs() > HALF_PI_AVOID {
                do_avoid = true;
            }
        }

        if do_avoid {
            let max_steps =
                ((((f64::from(params.turn_sim_horizon) * 2.0) / dt_f) * 2.0) + 10.0) as i32;
            let max_rate_a = (f64::from(params.turn_accel) * f64::from(state.damping[3]) * dt_f)
                / (1.0 - f64::from(state.damping[3]));
            let max_rate_b = f64::from(params.max_turn_rate);
            let target_ang_vel = ((if max_rate_a < max_rate_b {
                max_rate_a
            } else {
                max_rate_b
            }) * 0.9) as f32;

            let sim_turn = |is_left: bool, target_w: f32, host: &mut H| -> (bool, f32) {
                let mut sim_vel = state.vel;
                let mut sim_pos = pos;
                let mut sim_w = state.ang_vel_z;
                let mut sim_time = 0.0_f32;
                let mut sim_angle = 0.0_f32;
                let mut step = 0_i32;
                let mut hits_plane = false;
                let mut arc_hit_dist = 0.0_f32;

                // Standard `<`/`>` (not unordered) ensures NaN `sim_w`/`target_w` exits immediately.
                while if is_left {
                    f64::from(sim_w) < f64::from(target_w)
                } else {
                    f64::from(sim_w) > f64::from(target_w)
                } {
                    let dw = f64::from(params.turn_accel) * dt_f;
                    let next_sim_w = if is_left {
                        (dw + f64::from(sim_w)) as f32
                    } else {
                        (f64::from(sim_w) - dw) as f32
                    };
                    if dw <= 0.0 || !dw.is_finite() || next_sim_w == sim_w {
                        host.fatal_turn_overflow(is_left);
                        break;
                    }
                    sim_time = (f64::from(sim_time) + dt_f) as f32;
                    sim_w = next_sim_w;
                    let d_ang = (f64::from(sim_w) * dt_f) as f32;
                    sim_angle = (f64::from(d_ang) + f64::from(sim_angle)) as f32;
                    let step_rot = Mat3x4::rotation_z(d_ang);
                    sim_vel = sim_vel.transform_dir(&step_rot);
                    let d_pos = Vec3::new(
                        (f64::from(sim_vel.x) * dt_f) as f32,
                        (f64::from(sim_vel.y) * dt_f) as f32,
                        (f64::from(sim_vel.z) * dt_f) as f32,
                    );
                    sim_pos += d_pos;
                    let plane_d = (f64::from(sim_pos.x) - f64::from(sel_pt.x))
                        * f64::from(sel_norm.x)
                        + (f64::from(sim_pos.z) - f64::from(sel_pt.z)) * f64::from(sel_norm.z)
                        + (f64::from(sim_pos.y) - f64::from(sel_pt.y)) * f64::from(sel_norm.y);
                    if plane_d < 0.0 {
                        hits_plane = true;
                        break;
                    }
                    if step > max_steps {
                        host.fatal_turn_overflow(is_left);
                        break;
                    }
                    step += 1;
                }

                if !hits_plane {
                    let end_rot = Mat3x4::rotation_z(sim_angle);
                    let dir_rot = fwd_horiz.transform_dir(&end_rot);
                    if let Some((_, dist)) =
                        host.plane_circle(sel_pt, sel_norm, sim_pos, dir_rot, fwd_speed, az, sim_w)
                    {
                        hits_plane = true;
                        arc_hit_dist = dist;
                    }
                }
                let out_hit_dist = if hits_plane {
                    (f64::from(fwd_speed) * f64::from(sim_time) + f64::from(arc_hit_dist)) as f32
                } else {
                    0.0
                };
                (hits_plane, out_hit_dist)
            };

            let (left_hits, left_hit_dist) = sim_turn(true, target_ang_vel, host);
            let (right_hits, right_hit_dist) = sim_turn(false, -target_ang_vel, host);

            // In original, the non-hitting side keeps 0.0f distance, driving a full turn toward clear space.
            if !right_hits && left_hits {
                if lt_or_unordered(right_hit_dist, far_dist) {
                    state.cmd_yaw_dir = -1;
                    let cmd = clamp_neg1_to_0(
                        (f64::from(right_hit_dist) - f64::from(far_dist)) / f64::from(far_span),
                    );
                    if cmd < f64::from(state.cmd_yaw) {
                        state.cmd_yaw = cmd as f32;
                    }
                }
            } else if right_hits && !left_hits {
                if lt_or_unordered(left_hit_dist, far_dist) {
                    state.cmd_yaw_dir = 1;
                    let cmd = -clamp_neg1_to_0(
                        (f64::from(left_hit_dist) - f64::from(far_dist)) / f64::from(far_span),
                    );
                    if cmd > f64::from(state.cmd_yaw) {
                        state.cmd_yaw = cmd as f32;
                    }
                }
            } else {
                let mut new_brake_raw = 0.0_f64;
                if right_hits && left_hits {
                    if left_hit_dist > right_hit_dist {
                        state.cmd_yaw_dir = 1;
                        new_brake_raw =
                            (f64::from(left_hit_dist) - f64::from(mid_dist)) / f64::from(mid_span);
                        let cmd = -clamp_neg1_to_0(
                            (f64::from(left_hit_dist) - f64::from(far_dist)) / f64::from(far_span),
                        );
                        if cmd > f64::from(state.cmd_yaw) {
                            state.cmd_yaw = cmd as f32;
                        }
                    } else {
                        state.cmd_yaw_dir = -1;
                        new_brake_raw =
                            (f64::from(right_hit_dist) - f64::from(mid_dist)) / f64::from(mid_span);
                        let cmd = clamp_neg1_to_0(
                            (f64::from(right_hit_dist) - f64::from(far_dist)) / f64::from(far_span),
                        );
                        if cmd < f64::from(state.cmd_yaw) {
                            state.cmd_yaw = cmd as f32;
                        }
                    }
                } else if fwd_hit && lt_or_unordered(fwd_hit_dist, far_dist) {
                    new_brake_raw = f64::from(raw_brake);
                    let mut cmd = clamp_neg1_to_0(f64::from(raw_steer));
                    if f64::from(cross_z) > 0.0 {
                        cmd = -cmd;
                        state.cmd_yaw_dir = 1;
                        if cmd > f64::from(state.cmd_yaw) {
                            state.cmd_yaw = cmd as f32;
                        }
                    } else {
                        state.cmd_yaw_dir = -1;
                        if cmd < f64::from(state.cmd_yaw) {
                            state.cmd_yaw = cmd as f32;
                        }
                    }
                }
                brake_val = clamp_neg1_to_0(new_brake_raw) as f32;
                if f64::from(brake_val) < 0.0 {
                    state.cmd_brake_dir = speed_sign as i32;
                    did_brake = true;
                    state.cmd_brake = (f64::from(brake_val) * f64::from(speed_sign)) as f32;
                }
            }

            // Corner-trap detection: boxed in by walls on both diagonals.
            if left_hit_opt.is_some()
                && right_hit_opt.is_some()
                && left_dist < fwd_hit_dist
                && right_dist < fwd_hit_dist
                && f64::from(left_hit_norm.z).abs() < WALL_NORMAL_Z_LIMIT
                && f64::from(right_hit_norm.z).abs() < WALL_NORMAL_Z_LIMIT
            {
                let s90 = HALF_PI_CORNER.sin();
                let wider_ahead = (s90 * f64::from(left_dist) * f64::from(CORNER_DIAG_FACTOR_F32)
                    > f64::from(fwd_hit_dist))
                    && (s90 * f64::from(right_dist) * f64::from(CORNER_DIAG_FACTOR_F32)
                        > f64::from(fwd_hit_dist));
                if wider_ahead || fwd_hit_dist < side_drift {
                    state.corner_trap_dir = state.cmd_yaw_dir;
                    state.saved_hit = best_hit_pt;
                }
            }

            state.obs_hit = sel_pt;
            state.obs_normal = sel_norm;
            state.sticky_obs_dir = state.cmd_yaw_dir;
            if state.cmd_yaw_dir == 0 && !did_brake && !did_climb {
                state.cmd_brake = (f64::from(brake_val) * f64::from(speed_sign)) as f32;
                state.cmd_brake_dir = speed_sign as i32;
            }
        } else if state.corner_trap_dir != 0 || state.sticky_obs_dir != 0 {
            // Sticky obstacle recovery when no immediate avoidance arc is active.
            if state.corner_trap_dir != 0 {
                if right_hit_opt.is_none() || left_hit_opt.is_none() {
                    state.corner_trap_dir = 0;
                } else {
                    let sx = f64::from(m48[6]) * f64::from(state.saved_hit.z)
                        + f64::from(m48[3]) * f64::from(state.saved_hit.y)
                        + f64::from(state.saved_hit.x) * f64::from(m48[0])
                        + f64::from(m48[9]);
                    let sy = f64::from(m48[1]) * f64::from(state.saved_hit.x)
                        + f64::from(m48[7]) * f64::from(state.saved_hit.z)
                        + f64::from(m48[4]) * f64::from(state.saved_hit.y)
                        + f64::from(m48[10]);
                    if sx.abs() * -0.1 > sy {
                        state.corner_trap_dir = 0;
                    }
                }
            }

            if state.corner_trap_dir != 0 {
                state.cmd_yaw_dir = state.corner_trap_dir;
                state.cmd_yaw = state.corner_trap_dir as f32;
                state.sticky_obs_dir = 0;
            } else if state.sticky_obs_dir != 0 {
                let n_dot_h = (f64::from(state.obs_normal.y) * f64::from(fwd_horiz.y)
                    + f64::from(state.obs_normal.z) * f64::from(fwd_horiz.z)
                    + f64::from(fwd_horiz.x) * f64::from(state.obs_normal.x))
                    as f32;
                if f64::from(n_dot_h) < f64::from(0.38_f32) {
                    let mut turn_cmd = 0.0_f64;
                    if state.sticky_obs_dir > 0 {
                        if f64::from(state.ang_vel_z) < f64::from(0.1_f32) {
                            turn_cmd = (f64::from(0.1_f32) - f64::from(state.ang_vel_z))
                                / f64::from(params.max_turn_rate)
                                + 0.1;
                        } else if f64::from(state.ang_vel_z) > f64::from(0.3_f32) {
                            turn_cmd = (f64::from(0.3_f32) - f64::from(state.ang_vel_z))
                                / f64::from(params.max_turn_rate)
                                - 0.1;
                        } else if f64::from(n_dot_h) > f64::from(0.098_f32) {
                            state.sticky_obs_dir = 0;
                        }
                    } else if f64::from(state.ang_vel_z) > f64::from(-0.1_f32) {
                        turn_cmd = (f64::from(-0.1_f32) - f64::from(state.ang_vel_z))
                            / f64::from(params.max_turn_rate)
                            - 0.1;
                    } else if f64::from(state.ang_vel_z) < f64::from(-0.3_f32) {
                        turn_cmd = (f64::from(-0.3_f32) - f64::from(state.ang_vel_z))
                            / f64::from(params.max_turn_rate)
                            + 0.1;
                    } else if f64::from(n_dot_h) > f64::from(0.098_f32) {
                        state.sticky_obs_dir = 0;
                    }
                    if (state.sticky_obs_dir > 0 && turn_cmd > f64::from(state.cmd_yaw))
                        || (state.sticky_obs_dir < 0 && turn_cmd < f64::from(state.cmd_yaw))
                    {
                        state.cmd_yaw = turn_cmd as f32;
                        state.cmd_yaw_dir = if turn_cmd > 0.0 { 1 } else { -1 };
                    }
                } else {
                    state.sticky_obs_dir = 0;
                }
            }
        }
    }

    // 6. Altitude-hold controller + hover vertical wobble.
    if state.cmd_climb_flag == 0 && state.target_alt_dm > 0 {
        let alt_err = (f64::from(pos.z)
            - (f64::from(state.ground_hit.z) + f64::from(state.target_alt_dm) * 0.1))
            as f32;
        let stop_alt = ((dt_f * f64::from(state.vel.z)).abs()
            * (1.0 / (1.0 - f64::from(state.damping[2])))
            + 0.1) as f32;
        if f64::from(alt_err) > f64::from(stop_alt) {
            state.cmd_alt = -1.0;
        } else if -f64::from(stop_alt) > f64::from(alt_err) {
            state.cmd_alt = 1.0;
        } else {
            state.cmd_alt = -(f64::from(alt_err) / f64::from(stop_alt)) as f32;
        }

        if f64::from(alt_err) * f64::from(state.vel.z) < 0.0 {
            let abs_err = f64::from(alt_err).abs();
            if abs_err < f64::from(stop_alt) {
                if abs_err < f64::from(stop_alt) * f64::from(0.6_f32) {
                    state.cmd_alt = 0.0;
                } else {
                    state.cmd_alt = ((abs_err / f64::from(stop_alt) - ALT_RAMP_MIN)
                        * (-f64::from(alt_err))
                        * ALT_RAMP_INV_SPAN) as f32;
                }
            }
        }

        if state.mode == 3 || state.mode == 11 {
            let wob = update_wobble(
                &mut state.alt_wobble_phase,
                &mut state.alt_wobble_vel,
                dt_d,
                params.wobble_amp,
                host,
            );
            state.cmd_alt = (f64::from(wob) + f64::from(state.cmd_alt)) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockCopterHost {
        damping_flushed: Option<[f32; 5]>,
        damping_seen_at_side_drift: Option<[f32; 5]>,
        ground_queries: Vec<Option<(Vec3, Vec3)>>,
        ground_idx: usize,
        obs_queries: Vec<Option<(Vec3, Vec3)>>,
        obs_idx: usize,
        side_drift_val: f32,
        pc_results: Vec<Option<(Vec3, f32)>>,
        pc_idx: usize,
        rand_vals: Vec<i32>,
        rand_idx: usize,
        fatal_sides: Vec<bool>,
    }

    impl Default for MockCopterHost {
        fn default() -> Self {
            Self {
                damping_flushed: None,
                damping_seen_at_side_drift: None,
                ground_queries: Vec::new(),
                ground_idx: 0,
                obs_queries: Vec::new(),
                obs_idx: 0,
                side_drift_val: 4.0,
                pc_results: Vec::new(),
                pc_idx: 0,
                rand_vals: vec![16384],
                rand_idx: 0,
                fatal_sides: Vec::new(),
            }
        }
    }

    impl CopterHost for MockCopterHost {
        fn on_damping_updated(&mut self, damping: [f32; 5]) {
            self.damping_flushed = Some(damping);
        }

        fn query_ground(
            &mut self,
            _radius_bits: i32,
            _start: Vec3,
            _end: Vec3,
        ) -> Option<(Vec3, Vec3)> {
            if self.ground_idx < self.ground_queries.len() {
                let r = self.ground_queries[self.ground_idx];
                self.ground_idx += 1;
                r
            } else {
                None
            }
        }

        fn query_obstacle(
            &mut self,
            _radius_bits: i32,
            _start: Vec3,
            _end: Vec3,
        ) -> Option<(Vec3, Vec3)> {
            if self.obs_idx < self.obs_queries.len() {
                let r = self.obs_queries[self.obs_idx];
                self.obs_idx += 1;
                r
            } else {
                None
            }
        }

        fn side_drift(&mut self, _fwd_horiz: Vec3) -> f32 {
            self.damping_seen_at_side_drift = self.damping_flushed;
            self.side_drift_val
        }

        fn plane_circle(
            &mut self,
            _plane_pt: Vec3,
            _normal: Vec3,
            _center: Vec3,
            _dir: Vec3,
            _speed: f32,
            _up_axis: Vec3,
            _ang_vel: f32,
        ) -> Option<(Vec3, f32)> {
            if self.pc_idx < self.pc_results.len() {
                let r = self.pc_results[self.pc_idx];
                self.pc_idx += 1;
                r
            } else {
                None
            }
        }

        fn angle_f2pi(&mut self, angle: f32) -> f32 {
            angle
        }

        fn rand_i32(&mut self) -> i32 {
            let v = self.rand_vals[self.rand_idx.min(self.rand_vals.len() - 1)];
            self.rand_idx += 1;
            v
        }

        fn fatal_turn_overflow(&mut self, is_left: bool) {
            self.fatal_sides.push(is_left);
        }
    }

    fn base_params() -> CopterParams {
        CopterParams {
            dt: 0.016,
            turn_accel: 2.0,
            max_turn_rate: 1.2,
            wobble_amp: 0.5,
            turn_sim_horizon: 1.0,
            axis_y: Vec3::AXIS_Y,
            axis_z: Vec3::AXIS_Z,
        }
    }

    fn base_state() -> CopterState {
        CopterState {
            world_mat: Mat3x4::translation(Vec3::new(10.0, 20.0, 50.0)),
            inv_mat: Mat3x4::IDENTITY,
            vel: Vec3::new(0.0, 10.0, 0.0),
            ang_vel_z: 0.05,
            mode: 2,
            target_alt_dm: 200,
            ..Default::default()
        }
    }

    #[test]
    fn damping_is_flushed_before_side_drift_and_ground_fallback_works() {
        let params = base_params();
        let mut state = base_state();
        let mut host = MockCopterHost::default();

        step_copter(&params, &mut state, &mut host);

        let seen = host
            .damping_seen_at_side_drift
            .expect("damping must flush before side_drift");
        assert_eq!(seen, state.damping);
        assert!((seen[0] - 0.983_283_64).abs() < 1e-6);
        assert!((seen[1] - 0.998_393_24).abs() < 1e-6);
        assert!((seen[3] - 0.986_747_56).abs() < 1e-6);
        assert_eq!(state.ground_hit, Vec3::new(10.0, 20.0, 30.0));
    }

    #[test]
    fn dt_f64_vs_f32_split_preserves_precision() {
        // Choose a dt where f64 vs f32 differs visibly (e.g. 1.0 / 60.0).
        let mut params = base_params();
        params.dt = 1.0_f64 / 60.0;
        let mut state = base_state();
        state.mode = 3;
        state.vel = Vec3::new(0.0, 5.0, -2.5);
        state.alt_wobble_phase = 0.4;
        state.alt_wobble_vel = 0.2;
        let mut host = MockCopterHost {
            rand_vals: vec![0], // r = 0.5
            ..Default::default()
        };

        step_copter(&params, &mut state, &mut host);

        let expected_d0 = 0.9_f64.powf((1.0_f64 / 60.0) * 10.0) as f32;
        assert_eq!(state.damping[0].to_bits(), expected_d0.to_bits());
        let expected_vel = (((1.0_f64 / 60.0) * 2.0) * 0.5 + f64::from(0.2_f32)) as f32;
        assert_eq!(state.alt_wobble_vel.to_bits(), expected_vel.to_bits());
    }

    #[test]
    fn read_modify_write_fields_not_clobbered_when_guards_false() {
        let params = base_params();
        let mut state = base_state();
        state.mode = 1; // skips section 5
        state.has_aim = false;
        state.target_alt_dm = 0; // skips section 6
        state.obs_hit = Vec3::new(1.0, 2.0, 3.0);
        state.obs_normal = Vec3::new(0.0, 1.0, 0.0);
        state.saved_hit = Vec3::new(4.0, 5.0, 6.0);
        state.cmd_yaw = 0.75;
        state.cmd_brake = -0.25;
        state.cmd_brake_dir = -1;
        state.cmd_alt = 0.5;
        let mut host = MockCopterHost::default();

        step_copter(&params, &mut state, &mut host);

        assert_eq!(state.obs_hit, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(state.obs_normal, Vec3::new(0.0, 1.0, 0.0));
        assert_eq!(state.saved_hit, Vec3::new(4.0, 5.0, 6.0));
        assert_eq!(state.cmd_yaw, 0.75);
        assert_eq!(state.cmd_brake, -0.25);
        assert_eq!(state.cmd_brake_dir, -1);
        assert_eq!(state.cmd_alt, 0.5);
    }

    #[test]
    fn true_slope_ratio_nan_triggers_climb_via_unordered_compare() {
        let params = base_params();
        let mut state = base_state();
        state.mode = 1;
        // Vertical forward vector (0, 0, 1) -> fwd_horiz == ZERO -> slope_dir == ZERO -> slope_ratio == NaN!
        state.world_mat = Mat3x4::from_array([
            1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, // row 1 = +Z so axis_y * m0 = (0, 0, 1)
            0.0, -1.0, 0.0, //
            10.0, 20.0, 50.0,
        ]);
        let mut host = MockCopterHost {
            ground_queries: vec![Some((Vec3::new(10.0, 20.0, 30.0), Vec3::AXIS_Z))],
            obs_queries: vec![Some((
                Vec3::new(10.0, 20.0, 50.0),
                Vec3::new(0.0, -0.3, 0.95),
            ))],
            ..Default::default()
        };

        step_copter(&params, &mut state, &mut host);

        assert_eq!(state.cmd_climb_flag, 1);
        assert_eq!(state.cmd_alt, 1.0);
    }

    #[test]
    fn nan_arc_selection_and_altitude_bands() {
        let params = base_params();
        let mut state = base_state();
        let mut host = MockCopterHost {
            ground_queries: vec![Some((Vec3::new(10.0, 20.0, 30.0), Vec3::AXIS_Z))],
            obs_queries: vec![
                Some((Vec3::new(10.0, 28.0, 50.0), Vec3::new(0.2, -0.9798, 0.0))),
                Some((Vec3::new(6.0, 24.47, 50.0), Vec3::new(0.7, -0.7, 0.1))),
                None,
            ],
            pc_results: vec![
                Some((Vec3::new(7.0, 26.0, 50.0), 8.0)),
                Some((Vec3::new(10.0, 27.5, 50.0), f32::NAN)),
                Some((Vec3::new(8.0, 27.0, 50.0), f32::NAN)),
                None,
            ],
            ..Default::default()
        };

        step_copter(&params, &mut state, &mut host);
        assert_eq!(state.cmd_yaw_dir, -1);
        assert_eq!(state.cmd_yaw, -1.0);
        assert_eq!(state.cmd_brake_dir, 0);

        // Altitude deadzone & saturation checks.
        let mut high = base_state();
        high.vel = Vec3::new(0.0, 10.0, 0.0);
        let mut h_high = MockCopterHost {
            ground_queries: vec![Some((Vec3::new(10.0, 20.0, 10.0), Vec3::AXIS_Z))],
            ..Default::default()
        };
        step_copter(&params, &mut high, &mut h_high);
        assert_eq!(high.cmd_alt, -1.0);

        let mut dead = base_state();
        dead.world_mat = Mat3x4::translation(Vec3::new(10.0, 20.0, 31.0));
        dead.vel = Vec3::new(0.0, 10.0, -3.0);
        let mut h_dead = MockCopterHost {
            ground_queries: vec![Some((Vec3::new(10.0, 20.0, 10.0), Vec3::AXIS_Z))],
            ..Default::default()
        };
        step_copter(&params, &mut dead, &mut h_dead);
        assert_eq!(dead.cmd_alt, 0.0);
    }

    fn setup_avoid_host() -> MockCopterHost {
        MockCopterHost {
            ground_queries: vec![Some((Vec3::new(10.0, 20.0, 30.0), Vec3::AXIS_Z))],
            obs_queries: vec![
                Some((Vec3::new(10.0, 28.0, 50.0), Vec3::new(0.2, -0.9798, 0.0))),
                None,
                None,
            ],
            pc_results: vec![Some((Vec3::new(10.0, 28.0, 50.0), 7.5)), None, None],
            ..Default::default()
        }
    }

    #[test]
    fn sim_turn_bounded_termination_on_non_progress_and_max_steps() {
        // 1. dw == 0.0 (turn_accel == 0.0 => target_ang_vel == 0.0):
        //    ang_vel_z < 0 enters left loop (true), ang_vel_z > 0 enters right loop (false).
        let mut p_zero = base_params();
        p_zero.turn_accel = 0.0;
        let mut s_zero_l = base_state();
        s_zero_l.ang_vel_z = -0.05;
        let mut h_zero_l = setup_avoid_host();
        step_copter(&p_zero, &mut s_zero_l, &mut h_zero_l);
        assert_eq!(h_zero_l.fatal_sides, vec![true]);

        let mut s_zero_r = base_state();
        s_zero_r.ang_vel_z = 0.05;
        let mut h_zero_r = setup_avoid_host();
        step_copter(&p_zero, &mut s_zero_r, &mut h_zero_r);
        assert_eq!(h_zero_r.fatal_sides, vec![false]);

        // 2. dw < 0.0 (negative turn_accel) terminates cleanly with left/right tagging.
        let mut p_neg = base_params();
        p_neg.turn_accel = -1.0;
        let mut s_neg_l = base_state();
        s_neg_l.ang_vel_z = -5.0;
        let mut h_neg_l = setup_avoid_host();
        step_copter(&p_neg, &mut s_neg_l, &mut h_neg_l);
        assert_eq!(h_neg_l.fatal_sides, vec![true]);

        let mut s_neg_r = base_state();
        s_neg_r.ang_vel_z = 5.0;
        let mut h_neg_r = setup_avoid_host();
        step_copter(&p_neg, &mut s_neg_r, &mut h_neg_r);
        assert_eq!(h_neg_r.fatal_sides, vec![false]);

        // 3. dt == 0.0 terminates cleanly (does not divide by zero into hang).
        let mut p_dt0 = base_params();
        p_dt0.dt = 0.0;
        let mut s_dt0 = base_state();
        let mut h_dt0 = setup_avoid_host();
        step_copter(&p_dt0, &mut s_dt0, &mut h_dt0);
        assert_eq!(h_dt0.fatal_sides, vec![true, false]);

        // 4. f32 ULP stagnation (|sim_w| huge, tiny dw): next_sim_w == sim_w breaks immediately.
        let mut p_stag = base_params();
        p_stag.turn_accel = 1e-6;
        p_stag.max_turn_rate = 1e8;
        let mut s_stag_l = base_state();
        s_stag_l.ang_vel_z = -1e7;
        let mut h_stag_l = setup_avoid_host();
        step_copter(&p_stag, &mut s_stag_l, &mut h_stag_l);
        assert_eq!(h_stag_l.fatal_sides, vec![true]);

        let mut s_stag_r = base_state();
        s_stag_r.ang_vel_z = 1e7;
        let mut h_stag_r = setup_avoid_host();
        step_copter(&p_stag, &mut s_stag_r, &mut h_stag_r);
        assert_eq!(h_stag_r.fatal_sides, vec![false]);

        // 5. step > max_steps (tiny horizon + tiny turn_accel) triggers fatal and breaks.
        let mut p_max = base_params();
        p_max.turn_sim_horizon = 0.0; // max_steps = 10
        p_max.turn_accel = 0.01;
        p_max.max_turn_rate = 10.0;
        let mut s_max = base_state();
        s_max.vel = Vec3::new(0.0, 0.1, 0.0); // slow so plane_d stays >= 0
        s_max.ang_vel_z = 0.0;
        let mut h_max = setup_avoid_host();
        step_copter(&p_max, &mut s_max, &mut h_max);
        assert_eq!(h_max.fatal_sides, vec![true, false]);
    }

    #[test]
    fn sticky_recovery_and_wobble_paths() {
        let mut params = base_params();
        params.max_turn_rate = 2.0;
        let mut state = base_state();
        state.sticky_obs_dir = 1;
        state.ang_vel_z = 0.02;
        state.cmd_yaw = -0.5;
        state.obs_normal = Vec3::new(0.98, 0.2, 0.0);
        let mut host = MockCopterHost {
            ground_queries: vec![Some((Vec3::new(10.0, 20.0, 30.0), Vec3::AXIS_Z))],
            ..Default::default()
        };

        step_copter(&params, &mut state, &mut host);
        assert_eq!(state.cmd_yaw_dir, 1);
        assert!((state.cmd_yaw - 0.14).abs() < 1e-6);
    }

    struct MsvcRand(u32);
    impl MsvcRand {
        fn next(&mut self) -> i32 {
            self.0 = self.0.wrapping_mul(214_013).wrapping_add(2_531_011);
            ((self.0 >> 16) & 0x7fff) as i32
        }
    }

    struct GoldenCopterHost {
        damping_flushed: Option<[f32; 5]>,
        damping_seen_at_side_drift: Option<[f32; 5]>,
        ground_queries: Vec<(i32, Vec3, Vec3)>,
        ground_idx: usize,
        obs_queries: Vec<(i32, Vec3, Vec3)>,
        obs_idx: usize,
        side_drift_val: f32,
        pc_results: Vec<Option<(Vec3, f32)>>,
        pc_idx: usize,
        rng: MsvcRand,
        fatal_sides: Vec<bool>,
    }

    impl Default for GoldenCopterHost {
        fn default() -> Self {
            Self {
                damping_flushed: None,
                damping_seen_at_side_drift: None,
                ground_queries: Vec::new(),
                ground_idx: 0,
                obs_queries: Vec::new(),
                obs_idx: 0,
                side_drift_val: 4.0,
                pc_results: Vec::new(),
                pc_idx: 0,
                rng: MsvcRand(1),
                fatal_sides: Vec::new(),
            }
        }
    }

    impl CopterHost for GoldenCopterHost {
        fn on_damping_updated(&mut self, damping: [f32; 5]) {
            self.damping_flushed = Some(damping);
        }

        fn query_ground(
            &mut self,
            _radius_bits: i32,
            _start: Vec3,
            _end: Vec3,
        ) -> Option<(Vec3, Vec3)> {
            if self.ground_idx < self.ground_queries.len() {
                let (rc, pt, nm) = self.ground_queries[self.ground_idx];
                self.ground_idx += 1;
                ((rc & 1) != 0).then_some((pt, nm))
            } else {
                None
            }
        }

        fn query_obstacle(
            &mut self,
            _radius_bits: i32,
            _start: Vec3,
            _end: Vec3,
        ) -> Option<(Vec3, Vec3)> {
            if self.obs_idx < self.obs_queries.len() {
                let (rc, pt, nm) = self.obs_queries[self.obs_idx];
                self.obs_idx += 1;
                ((rc & 1) != 0).then_some((pt, nm))
            } else {
                None
            }
        }

        fn side_drift(&mut self, _fwd_horiz: Vec3) -> f32 {
            self.damping_seen_at_side_drift = self.damping_flushed;
            self.side_drift_val
        }

        fn plane_circle(
            &mut self,
            _plane_pt: Vec3,
            _normal: Vec3,
            _center: Vec3,
            _dir: Vec3,
            _speed: f32,
            _up_axis: Vec3,
            _ang_vel: f32,
        ) -> Option<(Vec3, f32)> {
            if self.pc_idx < self.pc_results.len() {
                let r = self.pc_results[self.pc_idx];
                self.pc_idx += 1;
                r
            } else {
                None
            }
        }

        fn angle_f2pi(&mut self, angle: f32) -> f32 {
            angle
        }

        fn rand_i32(&mut self) -> i32 {
            self.rng.next()
        }

        fn fatal_turn_overflow(&mut self, is_left: bool) {
            self.fatal_sides.push(is_left);
        }
    }

    fn golden_params() -> CopterParams {
        CopterParams {
            dt: 0.016,
            turn_accel: 1.0,
            max_turn_rate: 2.0,
            wobble_amp: 0.5,
            turn_sim_horizon: 10.0,
            axis_y: Vec3::AXIS_Y,
            axis_z: Vec3::AXIS_Z,
        }
    }

    fn golden_state() -> CopterState {
        CopterState {
            world_mat: Mat3x4::translation(Vec3::new(10.0, 20.0, 50.0)),
            inv_mat: Mat3x4::IDENTITY,
            vel: Vec3::new(0.0, 12.0, 0.5),
            ang_vel_z: 0.25,
            target_alt_dm: 200,
            ..Default::default()
        }
    }

    fn assert_close(label: &str, got: f32, exp: f32) {
        let diff = (got - exp).abs();
        assert!(
            diff <= 1e-5,
            "{label}: got {got:.9} (0x{:08x}) expected {exp:.9} (0x{:08x}) diff={diff}",
            got.to_bits(),
            exp.to_bits()
        );
    }

    #[test]
    fn golden_parity_c1_through_c9_and_regressions() {
        // C1: Ground probe 4x miss fallback + altitude PID + hover wobble (mode 3)
        {
            let p = golden_params();
            let mut s = golden_state();
            s.mode = 3;
            s.vel = Vec3::new(0.0, 5.0, -2.5);
            s.alt_wobble_vel = 0.2;
            s.alt_wobble_phase = 0.4;
            let mut h = GoldenCopterHost {
                rng: MsvcRand(12345),
                ..Default::default()
            };
            step_copter(&p, &mut s, &mut h);
            assert_close("C1.d0", s.damping[0], 0.983_283_64);
            assert_close("C1.d1", s.damping[1], 0.998_393_24);
            assert_close("C1.d3", s.damping[3], 0.986_747_56);
            assert_close("C1.gHitZ", s.ground_hit.z, 30.0);
            assert_close("C1.cmd_alt", s.cmd_alt, 0.196_245_1);
            assert_close("C1.alt_wobble_phase", s.alt_wobble_phase, 0.403_337_5);
            assert_close("C1.alt_wobble_vel", s.alt_wobble_vel, 0.208_593_53);

            // C1b: altitude PID moving toward target in [0.6, 1.0] band
            let mut s2 = golden_state();
            s2.mode = 2;
            s2.world_mat = Mat3x4::translation(Vec3::new(10.0, 20.0, 32.0));
            s2.vel.z = -3.0;
            let mut h2 = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(10.0, 20.0, 10.0), Vec3::AXIS_Z)],
                ..Default::default()
            };
            step_copter(&p, &mut s2, &mut h2);
            assert_close("C1.altMid", s2.cmd_alt, -0.365_373_37);
        }

        // C2: Aim yaw steering + mode 10 reverse-damping + hover wobble + medium braking band
        {
            let p = golden_params();
            let mut s = golden_state();
            s.has_aim = true;
            s.mode = 10;
            s.vel = Vec3::new(0.0, 1.0, 0.0);
            s.ang_vel_z = 1.5;
            s.aim = Vec3::new(-0.3, 1.0, 0.0);
            let mut h = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(0.0, 0.0, 30.0), Vec3::AXIS_Z)],
                rng: MsvcRand(777),
                ..Default::default()
            };
            step_copter(&p, &mut s, &mut h);
            assert_eq!(s.cmd_yaw_dir, -1);
            assert_close("C2.cmd_yaw_m10", s.cmd_yaw, -2.914_460_2);
            assert_close("C2.yaw_wobble_phase", s.yaw_wobble_phase, 0.000_215_764_4);

            let mut s2 = golden_state();
            s2.has_aim = true;
            s2.mode = 2;
            s2.ang_vel_z = 1.5;
            s2.aim = Vec3::new(-1.8, 1.0, 0.0);
            let mut h2 = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(0.0, 0.0, 30.0), Vec3::AXIS_Z)],
                ..Default::default()
            };
            step_copter(&p, &mut s2, &mut h2);
            assert_eq!(s2.cmd_yaw_dir, 1);
            assert_close("C2.cmd_yaw_mid", s2.cmd_yaw, 0.326_435_27);
        }

        // C3: Forward hit sloped terrain climb & brake (mode 1 skips side arcs)
        {
            let p = golden_params();
            let mut s = golden_state();
            s.mode = 1;
            s.vel = Vec3::new(0.0, 10.0, 1.0);
            let mut h = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(10.0, 20.0, 30.0), Vec3::AXIS_Z)],
                obs_queries: vec![(
                    1,
                    Vec3::new(10.0, 26.0, 50.0),
                    Vec3::new(0.0, -0.35, 0.936_749_7),
                )],
                ..Default::default()
            };
            step_copter(&p, &mut s, &mut h);
            assert_eq!(s.cmd_climb_flag, 1);
            assert_close("C3.cmd_alt", s.cmd_alt, 1.0);
            assert_eq!(s.cmd_brake_dir, 1);
            assert_close("C3.cmd_brake", s.cmd_brake, -1.0);
        }

        // C4: Full obstacle avoidance arcs + turn-simulation loops + corner trap
        {
            let p = base_params();
            let mut s = golden_state();
            s.mode = 2;
            s.vel = Vec3::new(0.0, 10.0, 0.0);
            s.ang_vel_z = 0.05;
            let mut h = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(10.0, 20.0, 30.0), Vec3::AXIS_Z)],
                obs_queries: vec![
                    (1, Vec3::new(10.0, 28.0, 50.0), Vec3::new(0.2, -0.9798, 0.0)),
                    (1, Vec3::new(6.0, 24.47, 50.0), Vec3::new(0.7, -0.7, 0.1)),
                    (1, Vec3::new(15.0, 24.9, 50.0), Vec3::new(-0.7, -0.7, 0.1)),
                ],
                pc_results: vec![
                    Some((Vec3::new(7.0, 26.0, 50.0), 9.5)),
                    Some((Vec3::new(10.0, 27.5, 50.0), 7.5)),
                    Some((Vec3::new(13.0, 26.0, 50.0), 10.5)),
                    Some((Vec3::new(8.0, 27.0, 50.0), 5.5)),
                    Some((Vec3::new(12.0, 27.0, 50.0), 4.0)),
                ],
                ..Default::default()
            };
            step_copter(&p, &mut s, &mut h);
            assert_eq!(s.cmd_yaw_dir, 1);
            assert_close("C4.cmd_yaw", s.cmd_yaw, 0.434_920_64);
            assert_eq!(s.cmd_brake_dir, 1);
            assert_close("C4.cmd_brake", s.cmd_brake, -0.208_889);
            assert_eq!(s.corner_trap_dir, 1);
            assert_eq!(s.sticky_obs_dir, 1);
            assert_close("C4.obsHitX", s.obs_hit.x, 10.0);
            assert_close("C4.savedHitY", s.saved_hit.y, 28.0);
        }

        // C5: Sticky turn recovery (sticky_turn_dir kept; sticky_obs_dir > 0 and < 0)
        {
            let mut p = base_params();
            let mut s = golden_state();
            s.mode = 2;
            s.corner_trap_dir = -1;
            s.saved_hit = Vec3::new(10.0, 25.0, 50.0);
            s.inv_mat = Mat3x4::translation(Vec3::new(-10.0, -20.0, -50.0));
            let mut h = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(10.0, 20.0, 30.0), Vec3::AXIS_Z)],
                obs_queries: vec![
                    (0, Vec3::ZERO, Vec3::ZERO),
                    (1, Vec3::new(6.0, 24.0, 50.0), Vec3::AXIS_X),
                    (1, Vec3::new(14.0, 24.0, 50.0), Vec3::new(-1.0, 0.0, 0.0)),
                ],
                ..Default::default()
            };
            step_copter(&p, &mut s, &mut h);
            assert_eq!(s.corner_trap_dir, -1);
            assert_eq!(s.cmd_yaw_dir, -1);
            assert_close("C5.cmd_yaw_pad", s.cmd_yaw, -1.0);

            p.max_turn_rate = 2.0;
            let mut s_pos = golden_state();
            s_pos.mode = 2;
            s_pos.sticky_obs_dir = 1;
            s_pos.ang_vel_z = 0.02;
            s_pos.cmd_yaw = -0.5;
            s_pos.obs_normal = Vec3::new(0.98, 0.2, 0.0);
            let mut h_pos = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(10.0, 20.0, 30.0), Vec3::AXIS_Z)],
                ..Default::default()
            };
            step_copter(&p, &mut s_pos, &mut h_pos);
            assert_eq!(s_pos.cmd_yaw_dir, 1);
            assert_close("C5.cmd_yaw_pos", s_pos.cmd_yaw, 0.14);

            let mut s_neg = golden_state();
            s_neg.mode = 2;
            s_neg.sticky_obs_dir = -1;
            s_neg.ang_vel_z = -0.02;
            s_neg.cmd_yaw = 0.5;
            s_neg.obs_normal = Vec3::new(-0.98, 0.2, 0.0);
            let mut h_neg = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(10.0, 20.0, 30.0), Vec3::AXIS_Z)],
                ..Default::default()
            };
            step_copter(&p, &mut s_neg, &mut h_neg);
            assert_eq!(s_neg.cmd_yaw_dir, -1);
            assert_close("C5.cmd_yaw_neg", s_neg.cmd_yaw, -0.14);
        }

        // C6: NaN arc distance & vertical normal slopeRatio=NaN
        {
            let p = base_params();
            let mut s = golden_state();
            s.mode = 2;
            s.vel = Vec3::new(0.0, 10.0, 0.0);
            s.ang_vel_z = 0.05;
            let mut h = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(10.0, 20.0, 30.0), Vec3::AXIS_Z)],
                obs_queries: vec![
                    (1, Vec3::new(10.0, 28.0, 50.0), Vec3::new(0.2, -0.9798, 0.0)),
                    (1, Vec3::new(6.0, 24.47, 50.0), Vec3::new(0.7, -0.7, 0.1)),
                    (0, Vec3::ZERO, Vec3::ZERO),
                ],
                pc_results: vec![
                    Some((Vec3::new(7.0, 26.0, 50.0), 8.0)),
                    Some((Vec3::new(10.0, 27.5, 50.0), f32::NAN)),
                    Some((Vec3::new(8.0, 27.0, 50.0), f32::NAN)),
                    None,
                ],
                ..Default::default()
            };
            step_copter(&p, &mut s, &mut h);
            assert_eq!(s.cmd_yaw_dir, -1);
            assert_close("C6.cmd_yaw", s.cmd_yaw, -1.0);
            assert_eq!(s.cmd_brake_dir, 0);
            assert_close("C6.cmd_brake", s.cmd_brake, 0.0);

            let mut s_v = golden_state();
            s_v.mode = 1;
            s_v.vel = Vec3::new(0.0, 10.0, 1.0);
            let mut h_v = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(10.0, 20.0, 30.0), Vec3::AXIS_Z)],
                obs_queries: vec![(1, Vec3::new(10.0, 26.0, 50.0), Vec3::AXIS_Z)],
                ..Default::default()
            };
            step_copter(&p, &mut s_v, &mut h_v);
            assert_eq!(s_v.cmd_climb_flag, 1);
            assert_close("C6b.cmd_alt", s_v.cmd_alt, 1.0);
        }

        // C7a..C7d: Left/Right arc selection, proj < 1.5 rejection, (1,0)/(0,1)/(1,1)/(0,0)
        {
            let p = base_params();
            // C7a
            let mut s = golden_state();
            s.mode = 2;
            s.vel = Vec3::new(0.0, 10.0, 0.0);
            s.ang_vel_z = 0.05;
            let mut h = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(10.0, 20.0, 30.0), Vec3::AXIS_Z)],
                obs_queries: vec![
                    (0, Vec3::ZERO, Vec3::ZERO),
                    (
                        1,
                        Vec3::new(6.0, 22.0, 50.0),
                        Vec3::new(0.7, -0.714_142_8, 0.0),
                    ),
                    (
                        1,
                        Vec3::new(14.0, 22.0, 50.0),
                        Vec3::new(-0.2, -0.9798, 0.0),
                    ),
                ],
                pc_results: vec![
                    Some((Vec3::new(7.0, 22.5, 50.0), 5.0)),
                    Some((Vec3::new(10.5, 22.0, 50.0), 2.0)),
                    None,
                ],
                ..Default::default()
            };
            step_copter(&p, &mut s, &mut h);
            assert_eq!(h.pc_idx, 3);
            assert_eq!(s.cmd_yaw_dir, -1);
            assert_close("C7a.cmd_yaw", s.cmd_yaw, -1.0);
            assert_close("C7a.obsHitX", s.obs_hit.x, 7.0);

            // C7b
            let mut s = golden_state();
            s.mode = 2;
            s.vel = Vec3::new(0.0, 10.0, 0.0);
            s.ang_vel_z = 0.05;
            let mut h = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(10.0, 20.0, 30.0), Vec3::AXIS_Z)],
                obs_queries: vec![
                    (0, Vec3::ZERO, Vec3::ZERO),
                    (1, Vec3::new(6.0, 24.0, 50.0), Vec3::new(0.2, -0.9798, 0.0)),
                    (
                        1,
                        Vec3::new(14.0, 28.0, 50.0),
                        Vec3::new(-0.2, -0.9798, 0.0),
                    ),
                ],
                pc_results: vec![
                    Some((Vec3::new(9.5, 26.0, 50.0), 3.0)),
                    Some((Vec3::new(13.0, 28.0, 50.0), 6.0)),
                    None,
                    Some((Vec3::new(12.0, 28.0, 50.0), 4.0)),
                ],
                ..Default::default()
            };
            step_copter(&p, &mut s, &mut h);
            assert_eq!(s.cmd_yaw_dir, 1);
            assert_close("C7b.cmd_yaw", s.cmd_yaw, 1.0);
            assert_close("C7b.obsHitX", s.obs_hit.x, 13.0);

            // C7c
            let mut s = golden_state();
            s.mode = 2;
            s.vel = Vec3::new(0.0, 10.0, 0.0);
            s.ang_vel_z = 0.05;
            let mut h = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(10.0, 20.0, 30.0), Vec3::AXIS_Z)],
                obs_queries: vec![(1, Vec3::new(10.0, 28.0, 50.0), Vec3::new(0.2, -0.9798, 0.0))],
                pc_results: vec![
                    Some((Vec3::new(10.0, 28.0, 50.0), 7.0)),
                    Some((Vec3::new(8.0, 28.0, 50.0), 2.0)),
                    Some((Vec3::new(12.0, 28.0, 50.0), 6.0)),
                ],
                ..Default::default()
            };
            step_copter(&p, &mut s, &mut h);
            assert_eq!(s.cmd_yaw_dir, -1);
            assert_close("C7c.cmd_yaw", s.cmd_yaw, -0.123_809_65);
            assert_close("C7c.cmd_brake", s.cmd_brake, 0.0);

            // C7d pos & neg
            let mut s_pos = golden_state();
            s_pos.mode = 2;
            s_pos.vel = Vec3::new(0.0, 10.0, 0.0);
            s_pos.ang_vel_z = 0.05;
            let mut h_pos = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(10.0, 20.0, 30.0), Vec3::AXIS_Z)],
                obs_queries: vec![(
                    1,
                    Vec3::new(10.0, 28.0, 50.0),
                    Vec3::new(-0.3, -0.953_939_2, 0.0),
                )],
                pc_results: vec![Some((Vec3::new(10.0, 28.0, 50.0), 7.5)), None, None],
                ..Default::default()
            };
            step_copter(&p, &mut s_pos, &mut h_pos);
            assert_eq!(s_pos.cmd_yaw_dir, 1);
            assert_close("C7d_pos.cmd_yaw", s_pos.cmd_yaw, 1.0);
            assert_close("C7d_pos.cmd_brake", s_pos.cmd_brake, -1.0);

            let mut s_neg = golden_state();
            s_neg.mode = 2;
            s_neg.vel = Vec3::new(0.0, 10.0, 0.0);
            s_neg.ang_vel_z = 0.05;
            let mut h_neg = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(10.0, 20.0, 30.0), Vec3::AXIS_Z)],
                obs_queries: vec![(
                    1,
                    Vec3::new(10.0, 28.0, 50.0),
                    Vec3::new(0.3, -0.953_939_2, 0.0),
                )],
                pc_results: vec![Some((Vec3::new(10.0, 28.0, 50.0), 7.5)), None, None],
                ..Default::default()
            };
            step_copter(&p, &mut s_neg, &mut h_neg);
            assert_eq!(s_neg.cmd_yaw_dir, -1);
            assert_close("C7d_neg.cmd_yaw", s_neg.cmd_yaw, -1.0);
        }

        // C8a..C8f: Sticky recovery clearing & |ang_vel_z| > 0.3 bands
        {
            let mut p = base_params();
            // C8a
            let mut s = golden_state();
            s.mode = 2;
            s.corner_trap_dir = -1;
            let mut h = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(10.0, 20.0, 30.0), Vec3::AXIS_Z)],
                ..Default::default()
            };
            step_copter(&p, &mut s, &mut h);
            assert_eq!(s.corner_trap_dir, 0);

            // C8b
            let mut s = golden_state();
            s.mode = 2;
            s.corner_trap_dir = 1;
            s.saved_hit = Vec3::new(10.0, 15.0, 50.0);
            s.inv_mat = Mat3x4::translation(Vec3::new(-10.0, -20.0, -50.0));
            let mut h = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(10.0, 20.0, 30.0), Vec3::AXIS_Z)],
                obs_queries: vec![
                    (0, Vec3::ZERO, Vec3::ZERO),
                    (1, Vec3::new(6.0, 24.0, 50.0), Vec3::AXIS_X),
                    (1, Vec3::new(14.0, 24.0, 50.0), Vec3::new(-1.0, 0.0, 0.0)),
                ],
                ..Default::default()
            };
            step_copter(&p, &mut s, &mut h);
            assert_eq!(s.corner_trap_dir, 0);

            // C8c & C8d
            p.max_turn_rate = 2.0;
            let mut s = golden_state();
            s.mode = 2;
            s.sticky_obs_dir = 1;
            s.ang_vel_z = 0.5;
            s.cmd_yaw = -0.5;
            s.obs_normal = Vec3::new(0.98, 0.2, 0.0);
            let mut h = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(10.0, 20.0, 30.0), Vec3::AXIS_Z)],
                ..Default::default()
            };
            step_copter(&p, &mut s, &mut h);
            assert_eq!(s.cmd_yaw_dir, -1);
            assert_close("C8c.cmd_yaw", s.cmd_yaw, -0.2);

            let mut s = golden_state();
            s.mode = 2;
            s.sticky_obs_dir = -1;
            s.ang_vel_z = -0.5;
            s.cmd_yaw = 0.5;
            s.obs_normal = Vec3::new(-0.98, 0.2, 0.0);
            let mut h = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(10.0, 20.0, 30.0), Vec3::AXIS_Z)],
                ..Default::default()
            };
            step_copter(&p, &mut s, &mut h);
            assert_eq!(s.cmd_yaw_dir, 1);
            assert_close("C8d.cmd_yaw", s.cmd_yaw, 0.2);

            // C8e & C8f
            let mut s = golden_state();
            s.mode = 2;
            s.sticky_obs_dir = 1;
            s.ang_vel_z = 0.2;
            s.obs_normal = Vec3::new(0.98, 0.2, 0.0);
            let mut h = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(10.0, 20.0, 30.0), Vec3::AXIS_Z)],
                ..Default::default()
            };
            step_copter(&p, &mut s, &mut h);
            assert_eq!(s.sticky_obs_dir, 0);

            let mut s = golden_state();
            s.mode = 2;
            s.sticky_obs_dir = -1;
            s.ang_vel_z = -0.02;
            s.obs_normal = Vec3::new(0.0, 0.5, 0.0);
            let mut h = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(10.0, 20.0, 30.0), Vec3::AXIS_Z)],
                ..Default::default()
            };
            step_copter(&p, &mut s, &mut h);
            assert_eq!(s.sticky_obs_dir, 0);
        }

        // C9a..C9c: Altitude hold saturation & deadzone
        {
            let p = golden_params();
            let mut s = golden_state();
            s.mode = 2;
            s.world_mat = Mat3x4::translation(Vec3::new(10.0, 20.0, 50.0));
            s.vel.z = 0.0;
            let mut h = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(10.0, 20.0, 10.0), Vec3::AXIS_Z)],
                ..Default::default()
            };
            step_copter(&p, &mut s, &mut h);
            assert_close("C9a.high", s.cmd_alt, -1.0);

            let mut s = golden_state();
            s.mode = 2;
            s.world_mat = Mat3x4::translation(Vec3::new(10.0, 20.0, 15.0));
            s.vel.z = 0.0;
            let mut h = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(10.0, 20.0, 10.0), Vec3::AXIS_Z)],
                ..Default::default()
            };
            step_copter(&p, &mut s, &mut h);
            assert_close("C9b.low", s.cmd_alt, 1.0);

            let mut s = golden_state();
            s.mode = 2;
            s.world_mat = Mat3x4::translation(Vec3::new(10.0, 20.0, 31.0));
            s.vel.z = -3.0;
            let mut h = GoldenCopterHost {
                ground_queries: vec![(1, Vec3::new(10.0, 20.0, 10.0), Vec3::AXIS_Z)],
                ..Default::default()
            };
            step_copter(&p, &mut s, &mut h);
            assert_close("C9c.deadzone", s.cmd_alt, 0.0);
        }

        // R_f: Query return code 2 (bit 0 clear) must be treated as miss
        {
            let p = base_params();
            let mut s = golden_state();
            s.mode = 1;
            let mut h = GoldenCopterHost {
                ground_queries: vec![
                    (2, Vec3::new(10.0, 20.0, 99.0), Vec3::AXIS_Z),
                    (2, Vec3::new(10.0, 20.0, 99.0), Vec3::AXIS_Z),
                    (2, Vec3::new(10.0, 20.0, 99.0), Vec3::AXIS_Z),
                    (2, Vec3::new(10.0, 20.0, 99.0), Vec3::AXIS_Z),
                ],
                obs_queries: vec![(
                    2,
                    Vec3::new(10.0, 26.0, 50.0),
                    Vec3::new(0.0, -0.35, 0.936_749_7),
                )],
                ..Default::default()
            };
            step_copter(&p, &mut s, &mut h);
            assert_close("R_f.groundFallbackZ", s.ground_hit.z, 30.0);
            assert_eq!(s.cmd_climb_flag, 0);
        }
    }
}
