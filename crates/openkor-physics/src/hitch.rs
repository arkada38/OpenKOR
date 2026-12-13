//! Pure-Rust tractor-trailer fifth-wheel hitch constraint solver.
//!
//! Port of `src/truck/hitch_solver.cpp` ( in), keeping
//! exact `f32`/`f64` rounding, `ProjectDampAlongArm` projection, articulation
//! limit and yaw-spin damping torques, pull-in mid-loop 64-bit snap, detached
//! push-off, slot write asymmetry (`10244`-only on pull-in/detached), live
//! `i13124` inactive queries, exact joint dispatch, and trailer alignment.

use openkor_math::{Mat3x4, Vec3, safe_sqrt};

const ARTICULATION_SIN_THRESHOLD: f64 = 0.534_070_751_110_264_9;

/// Identifies either body in a coupled tractor-trailer hitch pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum HitchBody {
    Tractor = 0,
    Trailer = 1,
}

/// Read-only geometry, mass/inertia, and initial hitch state for [`solve_hitch`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HitchConfig {
    /// Initial 64-bit `tractor->i21892` hitch state (`0` = snapped, `-1` = pull-in, `> 0` = detached).
    pub hitch_state: i64,
    pub tractor_body_mat: Mat3x4,
    pub trailer_body_mat: Mat3x4,
    pub tractor_hitch_local: Vec3,
    pub tractor_hitch_len: f32,
    pub trailer_hitch_local: Vec3,
    pub tractor_mass: f32,
    pub trailer_mass: f32,
    pub tractor_inertia: Vec3,
    pub trailer_inertia: Vec3,
    pub enable_exact_joint: bool,
    pub axis_y: Vec3,
    pub axis_z: Vec3,
}

/// Inputs passed to the host exact joint solver callback (`g_hj67a4ac`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExactJointRequest {
    pub tractor_mass: f32,
    pub trailer_mass: f32,
    pub r_t: Vec3,
    pub r_r: Vec3,
    pub vel_t: Vec3,
    pub vel_r: Vec3,
    pub spin_t: Vec3,
    pub spin_r: Vec3,
    pub mat_t: Mat3x4,
    pub mat_r: Mat3x4,
    pub inv_mat_t: Mat3x4,
    pub inv_mat_r: Mat3x4,
    pub inertia_t: Vec3,
    pub inertia_r: Vec3,
}

/// Velocity and spin impulse results returned by the host exact joint solver.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ExactJointResponse {
    pub out_vel_t: Vec3,
    pub out_vel_r: Vec3,
    pub out_spin_t: Vec3,
    pub out_spin_r: Vec3,
}

/// Host callbacks required by [`solve_hitch`].
pub trait HitchHost {
    /// Live query of `AsCab(pb21600)->i13124 != 0` (must not be cached across substeps).
    fn is_body_inactive(&self, body: HitchBody) -> bool;

    /// Persists full 64-bit `tractor->i21892` (e.g. `0` when pull-in snaps within `0.5` m).
    fn set_hitch_state(&mut self, value: i64);

    /// Evaluates `Trailer_SaddleLoad(trailer->pb21600, down_dir)`.
    fn saddle_load(&mut self, down_dir: Vec3) -> f32;

    /// Registers a contact slot on `body` at body-local `anchor` (`Engine_AddContact`).
    fn add_contact(&mut self, body: HitchBody, anchor: Vec3) -> i32;

    /// Registers a push torque slot on `body` (`Engine_AddPush`).
    fn add_push(&mut self, body: HitchBody) -> i32;

    /// Queries the current world transform (`Body_Matrix22a4`).
    fn body_matrix(&mut self, body: HitchBody) -> Mat3x4;

    /// Queries the current inverse transform (`Body_Matrix2274`).
    fn body_inv_matrix(&mut self, body: HitchBody) -> Mat3x4;

    /// Reads linear velocity (`Body_GetVec9012`).
    fn body_lin_vel(&mut self, body: HitchBody) -> Vec3;

    /// Reads world angular velocity for exact joint dispatch (`Body_GetVec9024`).
    fn body_world_spin(&mut self, body: HitchBody) -> Vec3;

    /// Reads body-local angular velocity for relative velocity & yaw damping (`Body_GetVec9048`).
    fn body_local_spin(&mut self, body: HitchBody) -> Vec3;

    /// Reads accumulated linear force (`Body_GetVec9084`).
    fn body_lin_force(&mut self, body: HitchBody) -> Vec3;

    /// Reads accumulated angular torque (`Body_GetVec9144`).
    fn body_ang_torque(&mut self, body: HitchBody) -> Vec3;

    /// Writes contact force slot (`CabSlotVec(..., 10244, slot)`).
    fn write_contact_force(&mut self, body: HitchBody, slot: i32, force: Vec3);

    /// Writes contact damping slot (`CabSlotVec(..., 10304, slot)`).
    fn write_contact_damp(&mut self, body: HitchBody, slot: i32, damp: Vec3);

    /// Writes push torque slot (`CabSlotVec(..., 10364, slot)`).
    fn write_push_torque(&mut self, body: HitchBody, slot: i32, torque: Vec3);

    /// Writes push auxiliary slot (`CabSlotVec(..., 10424, slot)`).
    fn write_push_aux(&mut self, body: HitchBody, slot: i32, aux: Vec3);

    /// Advances the body substep state machine (`Body_StateStep`).
    fn body_state_step(&mut self, body: HitchBody) -> i32;

    /// Integrates an inactive `target` body using `dt_source`'s frame step (`Body_FrameIntegrate`).
    fn body_frame_integrate(&mut self, target: HitchBody, dt_source: HitchBody);

    /// Applies linear and angular accelerations (`Body_Integrate`).
    fn body_integrate(&mut self, body: HitchBody, lin_acc: Vec3, ang_acc: Vec3);

    /// Runs the exact joint solver (`g_hj67a4ac`).
    fn solve_exact_joint(&mut self, req: &ExactJointRequest) -> ExactJointResponse;

    /// Writes updated linear velocity (`Body_SetVec9012`) and spin (`Body_SetSpin`).
    fn set_body_vel_and_spin(&mut self, body: HitchBody, vel: Vec3, spin: Vec3);

    /// Aligns trailer matrices via `Hitch_Align` and places via `Car_PlaceWithTrailer`.
    /// Returns `true` when `Hitch_Align` reports non-zero (detached/aligned flag).
    fn align_and_place(&mut self, mat_t: Mat3x4, mat_r: Mat3x4) -> bool;
}

/// Rotates `v` by the upper 3x3 of `m` using the exact `m[0]*x + m[6]*z + m[3]*y` summation order.
#[inline]
fn rotate_3x3(m: &Mat3x4, v: Vec3) -> Vec3 {
    Vec3::new(
        (f64::from(m.m[0]) * f64::from(v.x)
            + f64::from(m.m[6]) * f64::from(v.z)
            + f64::from(m.m[3]) * f64::from(v.y)) as f32,
        (f64::from(m.m[1]) * f64::from(v.x)
            + f64::from(m.m[7]) * f64::from(v.z)
            + f64::from(m.m[4]) * f64::from(v.y)) as f32,
        (f64::from(m.m[2]) * f64::from(v.x)
            + f64::from(m.m[8]) * f64::from(v.z)
            + f64::from(m.m[5]) * f64::from(v.y)) as f32,
    )
}

#[inline]
fn project_damp_along_arm(damp: &mut Vec3, body_pos: Vec3, anchor_pos: Vec3) {
    let dlen = damp.length() as f32;
    let d_unit = if f64::from(dlen) > 0.0 {
        let inv = 1.0 / f64::from(dlen);
        Vec3::new(
            (inv * f64::from(damp.x)) as f32,
            (inv * f64::from(damp.y)) as f32,
            (inv * f64::from(damp.z)) as f32,
        )
    } else {
        Vec3::ZERO
    };
    let arm_diff = Vec3::new(
        (f64::from(body_pos.x) - f64::from(anchor_pos.x)) as f32,
        (f64::from(body_pos.y) - f64::from(anchor_pos.y)) as f32,
        (f64::from(body_pos.z) - f64::from(anchor_pos.z)) as f32,
    );
    let arm_dir = arm_diff.normalized();
    let cross_v = Vec3::new(
        (f64::from(arm_dir.z) * f64::from(d_unit.y) - f64::from(arm_dir.y) * f64::from(d_unit.z))
            as f32,
        (f64::from(d_unit.z) * f64::from(arm_dir.x) - f64::from(arm_dir.z) * f64::from(d_unit.x))
            as f32,
        (f64::from(arm_dir.y) * f64::from(d_unit.x) - f64::from(d_unit.y) * f64::from(arm_dir.x))
            as f32,
    );
    let cross_sq = f64::from(cross_v.x) * f64::from(cross_v.x)
        + f64::from(cross_v.y) * f64::from(cross_v.y)
        + f64::from(cross_v.z) * f64::from(cross_v.z);
    if cross_sq < 0.25 {
        let dot = f64::from(arm_dir.z) * f64::from(damp.z)
            + f64::from(arm_dir.y) * f64::from(damp.y)
            + f64::from(arm_dir.x) * f64::from(damp.x);
        let signed_len = if dot > 0.0 {
            f64::from(dlen)
        } else {
            -f64::from(dlen)
        };
        *damp = Vec3::new(
            (signed_len * f64::from(arm_dir.x)) as f32,
            (signed_len * f64::from(arm_dir.y)) as f32,
            (signed_len * f64::from(arm_dir.z)) as f32,
        );
    }
}

#[inline]
fn integrate_pair(cfg: &HitchConfig, host: &mut impl HitchHost) {
    let lin_src_t = host.body_lin_force(HitchBody::Tractor);
    let lin_src_r = host.body_lin_force(HitchBody::Trailer);
    let ang_src_t = host.body_ang_torque(HitchBody::Tractor);
    let ang_src_r = host.body_ang_torque(HitchBody::Trailer);
    let lin_acc_t = lin_src_t / cfg.tractor_mass;
    let lin_acc_r = lin_src_r / cfg.trailer_mass;
    let ang_acc_t = ang_src_t.div_components(cfg.tractor_inertia);
    let ang_acc_r = ang_src_r.div_components(cfg.trailer_inertia);
    host.body_integrate(HitchBody::Tractor, lin_acc_t, ang_acc_t);
    host.body_integrate(HitchBody::Trailer, lin_acc_r, ang_acc_r);
}

/// Executes the fifth-wheel hitch constraint solver loop (`Hitch_Solve`).
///
/// Returns `true` when the hitch finishes detached (`1`), `false` when coupled (`0`).
pub fn solve_hitch(cfg: &HitchConfig, host: &mut impl HitchHost) -> bool {
    let tr_m = &cfg.tractor_body_mat.m;
    let tr_h = cfg.tractor_hitch_local;
    let tractor_anchor = Vec3::new(
        (f64::from(tr_m[6]) * f64::from(tr_h.z)
            + f64::from(tr_m[3]) * f64::from(tr_h.y)
            + f64::from(tr_m[0]) * f64::from(tr_h.x)
            + f64::from(tr_m[9])) as f32,
        (f64::from(tr_m[4]) * f64::from(tr_h.y)
            + f64::from(tr_m[1]) * f64::from(tr_h.x)
            + f64::from(tr_m[7]) * f64::from(tr_h.z)
            + f64::from(tr_m[10])) as f32,
        (f64::from(tr_m[2]) * f64::from(tr_h.x)
            + f64::from(tr_m[8]) * f64::from(tr_h.z)
            + f64::from(tr_m[5]) * f64::from(tr_h.y)
            + f64::from(tr_m[11])) as f32,
    );

    let tl_m = &cfg.trailer_body_mat.m;
    let tl_h = cfg.trailer_hitch_local;
    let tl_off_x = (f64::from(cfg.tractor_hitch_len) * f64::from(cfg.axis_y.x)) as f32;
    let tl_off_y = (f64::from(cfg.tractor_hitch_len) * f64::from(cfg.axis_y.y)) as f32;
    let tl_off_z = f64::from(cfg.tractor_hitch_len) * f64::from(cfg.axis_y.z);
    let tl_loc_x = (f64::from(tl_off_x) + f64::from(tl_h.x)) as f32;
    let tl_loc_y = (f64::from(tl_off_y) + f64::from(tl_h.y)) as f32;
    let tl_loc_z = tl_off_z + f64::from(tl_h.z);

    let trailer_anchor = Vec3::new(
        (f64::from(tl_m[0]) * f64::from(tl_loc_x)
            + tl_loc_z * f64::from(tl_m[6])
            + f64::from(tl_loc_y) * f64::from(tl_m[3])
            + f64::from(tl_m[9])) as f32,
        (f64::from(tl_loc_x) * f64::from(tl_m[1])
            + tl_loc_z * f64::from(tl_m[7])
            + f64::from(tl_loc_y) * f64::from(tl_m[4])
            + f64::from(tl_m[10])) as f32,
        (f64::from(tl_loc_x) * f64::from(tl_m[2])
            + tl_loc_z * f64::from(tl_m[8])
            + f64::from(tl_loc_y) * f64::from(tl_m[5])
            + f64::from(tl_m[11])) as f32,
    );

    let mut tractor_active = i32::from(!host.is_body_inactive(HitchBody::Tractor));
    let mut trailer_active = i32::from(!host.is_body_inactive(HitchBody::Trailer));

    let down_dir = -cfg.axis_z;
    let saddle_load = host.saddle_load(down_dir);

    let mut hitch_state = cfg.hitch_state;
    let mut hitch_detached = tractor_active == 0 || trailer_active == 0 || hitch_state > 0;

    let contact_slot_t = host.add_contact(HitchBody::Tractor, tractor_anchor);
    let contact_slot_r = host.add_contact(HitchBody::Trailer, trailer_anchor);
    let push_slot_t = host.add_push(HitchBody::Tractor);
    let push_slot_r = host.add_push(HitchBody::Trailer);

    while tractor_active != 0 || trailer_active != 0 {
        let mut mat_t = host.body_matrix(HitchBody::Tractor);
        let mut mat_r = host.body_matrix(HitchBody::Trailer);
        let mut inv_mat_t = host.body_inv_matrix(HitchBody::Tractor);
        let mut inv_mat_r = host.body_inv_matrix(HitchBody::Trailer);

        let r_t = rotate_3x3(&mat_t, tractor_anchor);
        let r_r = rotate_3x3(&mat_r, trailer_anchor);
        let world_anchor_t = Vec3::new(
            (f64::from(r_t.x) + f64::from(mat_t.m[9])) as f32,
            (f64::from(r_t.y) + f64::from(mat_t.m[10])) as f32,
            (f64::from(r_t.z) + f64::from(mat_t.m[11])) as f32,
        );
        let world_anchor_r = Vec3::new(
            (f64::from(r_r.x) + f64::from(mat_r.m[9])) as f32,
            (f64::from(r_r.y) + f64::from(mat_r.m[10])) as f32,
            (f64::from(r_r.z) + f64::from(mat_r.m[11])) as f32,
        );
        let disp = Vec3::new(
            (f64::from(world_anchor_t.x) - f64::from(world_anchor_r.x)) as f32,
            (f64::from(world_anchor_t.y) - f64::from(world_anchor_r.y)) as f32,
            (f64::from(world_anchor_t.z) - f64::from(world_anchor_r.z)) as f32,
        );

        let lin_vel_t = host.body_lin_vel(HitchBody::Tractor);
        let lin_vel_r = host.body_lin_vel(HitchBody::Trailer);
        let ang_local_t = host.body_local_spin(HitchBody::Tractor);
        let ang_world_t = rotate_3x3(&mat_t, ang_local_t);
        let ang_local_r = host.body_local_spin(HitchBody::Trailer);
        let w_rx = f64::from(mat_r.m[0]) * f64::from(ang_local_r.x)
            + f64::from(mat_r.m[6]) * f64::from(ang_local_r.z)
            + f64::from(mat_r.m[3]) * f64::from(ang_local_r.y);
        let w_ry = f64::from(mat_r.m[1]) * f64::from(ang_local_r.x)
            + f64::from(mat_r.m[7]) * f64::from(ang_local_r.z)
            + f64::from(mat_r.m[4]) * f64::from(ang_local_r.y);
        let w_rz = f64::from(mat_r.m[2]) * f64::from(ang_local_r.x)
            + f64::from(mat_r.m[8]) * f64::from(ang_local_r.z)
            + f64::from(mat_r.m[5]) * f64::from(ang_local_r.y);

        let cross_tx = f64::from(ang_world_t.y) * f64::from(r_t.z)
            - f64::from(ang_world_t.z) * f64::from(r_t.y);
        let cross_ty = (f64::from(r_t.x) * f64::from(ang_world_t.z)
            - f64::from(ang_world_t.x) * f64::from(r_t.z)) as f32;
        let cross_tz = (f64::from(ang_world_t.x) * f64::from(r_t.y)
            - f64::from(r_t.x) * f64::from(ang_world_t.y)) as f32;
        let pt_vel_t = Vec3::new(
            (f64::from(lin_vel_t.x) + cross_tx) as f32,
            (f64::from(cross_ty) + f64::from(lin_vel_t.y)) as f32,
            (f64::from(cross_tz) + f64::from(lin_vel_t.z)) as f32,
        );

        let cross_rx = (w_ry * f64::from(r_r.z) - w_rz * f64::from(r_r.y)) as f32;
        let cross_ry = (f64::from(r_r.x) * w_rz - w_rx * f64::from(r_r.z)) as f32;
        let cross_rz = w_rx * f64::from(r_r.y) - f64::from(r_r.x) * w_ry;
        let pt_vel_r = Vec3::new(
            (f64::from(lin_vel_r.x) + f64::from(cross_rx)) as f32,
            (f64::from(cross_ry) + f64::from(lin_vel_r.y)) as f32,
            (cross_rz + f64::from(lin_vel_r.z)) as f32,
        );
        let rel_vel = Vec3::new(
            (f64::from(pt_vel_t.x) - f64::from(pt_vel_r.x)) as f32,
            (f64::from(pt_vel_t.y) - f64::from(pt_vel_r.y)) as f32,
            (f64::from(pt_vel_t.z) - f64::from(pt_vel_r.z)) as f32,
        );

        let dist_d = disp.length();
        let dist = dist_d as f32;
        let disp_dir = if dist_d > 0.0 {
            Vec3::new(
                (f64::from(disp.x) / f64::from(dist)) as f32,
                (f64::from(disp.y) / f64::from(dist)) as f32,
                (f64::from(disp.z) / f64::from(dist)) as f32,
            )
        } else {
            disp
        };

        if !hitch_detached && hitch_state != -1 {
            // Active snapped hitch: spring + velocity damping + articulation limit + yaw spin damping.
            let red_mass_sqrt_d = safe_sqrt(
                (f64::from(cfg.trailer_mass) * f64::from(cfg.tractor_mass))
                    / (f64::from(cfg.trailer_mass) + f64::from(cfg.tractor_mass)),
            );
            let red_mass_sqrt = red_mass_sqrt_d as f32;
            let spring_k = (red_mass_sqrt_d * 5000.0) as f32;
            let mut eff_dist = f64::from(dist);
            if eff_dist > f64::from(0.2_f32) {
                eff_dist = safe_sqrt(eff_dist * f64::from(0.2_f32));
            }
            let spring_mag = eff_dist * f64::from(spring_k);
            let spring_force = Vec3::new(
                (f64::from(disp_dir.x) * spring_mag) as f32,
                (f64::from(disp_dir.y) * spring_mag) as f32,
                (f64::from(disp_dir.z) * spring_mag) as f32,
            );

            let damp_coeff = f64::from(red_mass_sqrt) * 1000.0;
            let mut damp_force = Vec3::new(
                (damp_coeff * f64::from(rel_vel.x)) as f32,
                (damp_coeff * f64::from(rel_vel.y)) as f32,
                (damp_coeff * f64::from(rel_vel.z)) as f32,
            );
            let separating = f64::from(rel_vel.x) * f64::from(disp.x)
                + f64::from(rel_vel.y) * f64::from(disp.y)
                + f64::from(rel_vel.z) * f64::from(disp.z);
            if separating > 0.0 {
                damp_force *= 2.0;
            }
            if f64::from(dist) < f64::from(0.2_f32) {
                damp_force *= safe_sqrt(f64::from(dist) * 5.0) as f32;
            }
            let damp_len = damp_force.length() as f32;
            let max_damp = f64::from(spring_k) + f64::from(spring_k);
            if max_damp < f64::from(damp_len) {
                damp_force *= (max_damp / f64::from(damp_len)) as f32;
            }

            let mut damp_t = damp_force;
            let mut damp_r = damp_force;
            let rel_vel_sq = f64::from(rel_vel.y) * f64::from(rel_vel.y)
                + f64::from(rel_vel.x) * f64::from(rel_vel.x)
                + f64::from(rel_vel.z) * f64::from(rel_vel.z);
            if f64::from(dist) < f64::from(0.1_f32) && rel_vel_sq > 9.0 {
                project_damp_along_arm(
                    &mut damp_t,
                    Vec3::new(mat_t.m[9], mat_t.m[10], mat_t.m[11]),
                    world_anchor_t,
                );
                project_damp_along_arm(
                    &mut damp_r,
                    Vec3::new(mat_r.m[9], mat_r.m[10], mat_r.m[11]),
                    world_anchor_r,
                );
            }

            let force_r = Vec3::new(
                (f64::from(cfg.axis_z.x) + f64::from(spring_force.x)) as f32,
                (f64::from(cfg.axis_z.y) + f64::from(spring_force.y)) as f32,
                (f64::from(cfg.axis_z.z) + f64::from(spring_force.z)) as f32,
            );
            let force_t = -force_r;

            let yaw_cross = Vec3::new(mat_t.m[3], mat_t.m[4], mat_t.m[5])
                .cross(Vec3::new(mat_r.m[3], mat_r.m[4], mat_r.m[5]));
            let sin_angle = yaw_cross.length();
            let limit_torque = if sin_angle > ARTICULATION_SIN_THRESHOLD {
                let k = ((f64::from(cfg.trailer_inertia.z) * f64::from(cfg.tractor_inertia.z))
                    * (sin_angle - ARTICULATION_SIN_THRESHOLD)
                    * sin_angle
                    * 10.0)
                    / (f64::from(cfg.trailer_inertia.z) + f64::from(cfg.tractor_inertia.z));
                yaw_cross.scale(k as f32)
            } else {
                Vec3::ZERO
            };

            let spin_t = host.body_local_spin(HitchBody::Tractor);
            let spin_r = host.body_local_spin(HitchBody::Trailer);
            let yaw_torque_y = (((f64::from(cfg.trailer_inertia.y)
                * f64::from(cfg.tractor_inertia.y))
                * (f64::from(spin_r.y) - f64::from(spin_t.y))
                * 10.0)
                / (f64::from(cfg.trailer_inertia.y) + f64::from(cfg.tractor_inertia.y)))
                as f32;

            host.write_contact_force(HitchBody::Tractor, contact_slot_t, force_t);
            host.write_contact_damp(HitchBody::Tractor, contact_slot_t, -damp_t);
            host.write_contact_force(HitchBody::Trailer, contact_slot_r, force_r);
            host.write_contact_damp(HitchBody::Trailer, contact_slot_r, damp_r);

            let push_t = limit_torque.transform_dir(&inv_mat_t) + cfg.axis_y.scale(yaw_torque_y);
            host.write_push_torque(HitchBody::Tractor, push_slot_t, push_t);

            let push_r =
                (-limit_torque).transform_dir(&inv_mat_r) + cfg.axis_y.scale(-yaw_torque_y);
            host.write_push_torque(HitchBody::Trailer, push_slot_r, push_r);

            host.write_push_aux(HitchBody::Tractor, push_slot_t, Vec3::ZERO);
            host.write_push_aux(HitchBody::Trailer, push_slot_r, Vec3::ZERO);

            if f64::from(dist) > 5.0 {
                hitch_detached = true;
            }
        } else {
            // Pull-in (i21892 == -1) or detached push-off: writes only contact force slot 10244.
            let v_len = rel_vel.length();
            let damp_factor = (v_len / (v_len + 1.0)) as f32;
            let mut tilt = 1.0 - f64::from(mat_r.m[5]);
            if tilt < 1.0 {
                tilt = tilt * (tilt * tilt);
            }

            let mut pull_force = Vec3::ZERO;
            if hitch_state == -1 {
                let mut up_z = if f64::from(mat_r.m[8]) > 0.0 {
                    f64::from(mat_r.m[8])
                } else {
                    0.0
                };
                if f64::from(dist) > 0.0 {
                    up_z *= (f64::from(disp.z) * 0.3) / f64::from(dist) + 1.0;
                }
                let lift_mag =
                    ((tilt * ((f64::from(dist) + 0.5) * up_z)) * f64::from(saddle_load) * 1.1)
                        / (f64::from(dist) + 1.0);
                let lift_local = Vec3::new(
                    (lift_mag * f64::from(cfg.axis_z.x)) as f32,
                    (lift_mag * f64::from(cfg.axis_z.y)) as f32,
                    (lift_mag * f64::from(cfg.axis_z.z)) as f32,
                );
                let lift_world = rotate_3x3(&mat_t, lift_local);
                pull_force += -lift_world;

                let damp_k = safe_sqrt(
                    (f64::from(cfg.trailer_mass) * f64::from(cfg.tractor_mass))
                        / (f64::from(cfg.trailer_mass) + f64::from(cfg.tractor_mass)),
                ) * -150.0;
                let pull_damp = Vec3::new(
                    (f64::from(rel_vel.x) * damp_k) as f32,
                    (f64::from(rel_vel.y) * damp_k) as f32,
                    (f64::from(rel_vel.z) * damp_k) as f32,
                );
                let pull_spring = Vec3::new(
                    (f64::from((f64::from(disp_dir.x) * f64::from(saddle_load)) as f32) * 3.0)
                        as f32,
                    (f64::from((f64::from(disp_dir.y) * f64::from(saddle_load)) as f32) * 3.0)
                        as f32,
                    (f64::from((f64::from(disp_dir.z) * f64::from(saddle_load)) as f32) * 3.0)
                        as f32,
                );
                let delta = Vec3::new(
                    (f64::from(pull_damp.x) - f64::from(pull_spring.x)) as f32,
                    (f64::from(pull_damp.y) - f64::from(pull_spring.y)) as f32,
                    (f64::from(pull_damp.z) - f64::from(pull_spring.z)) as f32,
                );
                pull_force += delta;

                if f64::from(dist) < 0.5 {
                    hitch_state = 0;
                    host.set_hitch_state(0);
                }
            } else {
                let z_scaled = Vec3::new(
                    (tilt * f64::from(cfg.axis_z.x)) as f32,
                    (tilt * f64::from(cfg.axis_z.y)) as f32,
                    (tilt * f64::from(cfg.axis_z.z)) as f32,
                );
                let y_scaled = Vec3::new(
                    (f64::from(cfg.axis_y.x) * 1.5) as f32,
                    (f64::from(cfg.axis_y.y) * 1.5) as f32,
                    (f64::from(cfg.axis_y.z) * 1.5) as f32,
                );
                let s_load = f64::from(saddle_load) * 1.2;
                let local_push = Vec3::new(
                    (f64::from((f64::from(y_scaled.x) - f64::from(z_scaled.x)) as f32) * s_load)
                        as f32,
                    (f64::from((f64::from(y_scaled.y) - f64::from(z_scaled.y)) as f32) * s_load)
                        as f32,
                    (f64::from((f64::from(y_scaled.z) - f64::from(z_scaled.z)) as f32) * s_load)
                        as f32,
                );
                let world_push = rotate_3x3(&mat_t, local_push);
                pull_force += world_push;

                let scale = 1.0 - f64::from(damp_factor) * f64::from(damp_factor);
                pull_force = Vec3::new(
                    (f64::from(pull_force.x) * scale) as f32,
                    (f64::from(pull_force.y) * scale) as f32,
                    (f64::from(pull_force.z) * scale) as f32,
                );
            }

            host.write_contact_force(HitchBody::Tractor, contact_slot_t, pull_force);
            host.write_contact_force(HitchBody::Trailer, contact_slot_r, -pull_force);
        }

        // Advance body state machines (or frame-integrate an inactive partner).
        if tractor_active != 0 {
            tractor_active = host.body_state_step(HitchBody::Tractor);
        } else if host.is_body_inactive(HitchBody::Tractor) {
            host.body_frame_integrate(HitchBody::Tractor, HitchBody::Trailer);
        }

        if trailer_active != 0 {
            trailer_active = host.body_state_step(HitchBody::Trailer);
        } else if host.is_body_inactive(HitchBody::Trailer) {
            host.body_frame_integrate(HitchBody::Trailer, HitchBody::Tractor);
        }

        let both_stepping = (tractor_active > 1 || tractor_active == -1)
            && (trailer_active > 1 || trailer_active == -1);
        if !hitch_detached && hitch_state != -1 {
            if both_stepping {
                integrate_pair(cfg, host);
            }
        } else {
            integrate_pair(cfg, host);
            if hitch_detached {
                continue;
            }
        }

        if host.is_body_inactive(HitchBody::Tractor) || host.is_body_inactive(HitchBody::Trailer) {
            hitch_detached = true;
            continue;
        }

        hitch_detached = false;
        if hitch_state != -1 && cfg.enable_exact_joint && both_stepping {
            mat_t = host.body_matrix(HitchBody::Tractor);
            mat_r = host.body_matrix(HitchBody::Trailer);
            inv_mat_t = host.body_inv_matrix(HitchBody::Tractor);
            inv_mat_r = host.body_inv_matrix(HitchBody::Trailer);

            let j_rt = tractor_anchor.transform_dir(&mat_t);
            let j_rr = trailer_anchor.transform_dir(&mat_r);
            let vel_t = host.body_lin_vel(HitchBody::Tractor);
            let vel_r = host.body_lin_vel(HitchBody::Trailer);
            let spin_t = host.body_world_spin(HitchBody::Tractor);
            let spin_r = host.body_world_spin(HitchBody::Trailer);

            let resp = host.solve_exact_joint(&ExactJointRequest {
                tractor_mass: cfg.tractor_mass,
                trailer_mass: cfg.trailer_mass,
                r_t: j_rt,
                r_r: j_rr,
                vel_t,
                vel_r,
                spin_t,
                spin_r,
                mat_t,
                mat_r,
                inv_mat_t,
                inv_mat_r,
                inertia_t: cfg.tractor_inertia,
                inertia_r: cfg.trailer_inertia,
            });
            host.set_body_vel_and_spin(HitchBody::Tractor, resp.out_vel_t, resp.out_spin_t);
            host.set_body_vel_and_spin(HitchBody::Trailer, resp.out_vel_r, resp.out_spin_r);
        }

        if tractor_active != 0 || trailer_active != 0 {
            let align_t = host.body_matrix(HitchBody::Tractor);
            let align_r = host.body_matrix(HitchBody::Trailer);
            hitch_detached = host.align_and_place(align_t, align_r);
        }
    }

    hitch_detached
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockBody {
        inactive: bool,
        mat: Mat3x4,
        inv_mat: Mat3x4,
        lin_vel: Vec3,
        world_spin: Vec3,
        local_spin: Vec3,
        lin_force: Vec3,
        ang_torque: Vec3,
        slot_force: Option<Vec3>,
        slot_damp: Option<Vec3>,
        slot_push: Option<Vec3>,
        slot_aux: Option<Vec3>,
        last_lin_acc: Vec3,
        last_ang_acc: Vec3,
        set_vel: Option<Vec3>,
        set_spin: Option<Vec3>,
    }

    impl Default for MockBody {
        fn default() -> Self {
            Self {
                inactive: false,
                mat: Mat3x4::IDENTITY,
                inv_mat: Mat3x4::IDENTITY,
                lin_vel: Vec3::ZERO,
                world_spin: Vec3::ZERO,
                local_spin: Vec3::ZERO,
                lin_force: Vec3::ZERO,
                ang_torque: Vec3::ZERO,
                slot_force: None,
                slot_damp: None,
                slot_push: None,
                slot_aux: None,
                last_lin_acc: Vec3::ZERO,
                last_ang_acc: Vec3::ZERO,
                set_vel: None,
                set_spin: None,
            }
        }
    }

    struct MockHost {
        tractor: MockBody,
        trailer: MockBody,
        hitch_states: Vec<i64>,
        saddle_load_calls: usize,
        saddle_load_val: f32,
        add_contact_calls: Vec<(HitchBody, Vec3)>,
        add_push_calls: Vec<HitchBody>,
        state_seq: Vec<i32>,
        state_idx: usize,
        flip_tractor_inactive_on_step: Option<usize>,
        step_calls: usize,
        frame_integrate_calls: Vec<(HitchBody, HitchBody)>,
        integrate_calls: usize,
        exact_joint_reqs: Vec<ExactJointRequest>,
        exact_joint_resp: ExactJointResponse,
        align_calls: Vec<(Mat3x4, Mat3x4)>,
        align_ret: bool,
    }

    impl Default for MockHost {
        fn default() -> Self {
            Self {
                tractor: MockBody::default(),
                trailer: MockBody::default(),
                hitch_states: Vec::new(),
                saddle_load_calls: 0,
                saddle_load_val: 500.0,
                add_contact_calls: Vec::new(),
                add_push_calls: Vec::new(),
                state_seq: Vec::new(),
                state_idx: 0,
                flip_tractor_inactive_on_step: None,
                step_calls: 0,
                frame_integrate_calls: Vec::new(),
                integrate_calls: 0,
                exact_joint_reqs: Vec::new(),
                exact_joint_resp: ExactJointResponse::default(),
                align_calls: Vec::new(),
                align_ret: false,
            }
        }
    }

    impl MockHost {
        fn body(&self, which: HitchBody) -> &MockBody {
            match which {
                HitchBody::Tractor => &self.tractor,
                HitchBody::Trailer => &self.trailer,
            }
        }

        fn body_mut(&mut self, which: HitchBody) -> &mut MockBody {
            match which {
                HitchBody::Tractor => &mut self.tractor,
                HitchBody::Trailer => &mut self.trailer,
            }
        }
    }

    impl HitchHost for MockHost {
        fn is_body_inactive(&self, body: HitchBody) -> bool {
            self.body(body).inactive
        }

        fn set_hitch_state(&mut self, value: i64) {
            self.hitch_states.push(value);
        }

        fn saddle_load(&mut self, _down_dir: Vec3) -> f32 {
            self.saddle_load_calls += 1;
            self.saddle_load_val
        }

        fn add_contact(&mut self, body: HitchBody, anchor: Vec3) -> i32 {
            self.add_contact_calls.push((body, anchor));
            1
        }

        fn add_push(&mut self, body: HitchBody) -> i32 {
            self.add_push_calls.push(body);
            1
        }

        fn body_matrix(&mut self, body: HitchBody) -> Mat3x4 {
            self.body(body).mat
        }

        fn body_inv_matrix(&mut self, body: HitchBody) -> Mat3x4 {
            self.body(body).inv_mat
        }

        fn body_lin_vel(&mut self, body: HitchBody) -> Vec3 {
            self.body(body).lin_vel
        }

        fn body_world_spin(&mut self, body: HitchBody) -> Vec3 {
            self.body(body).world_spin
        }

        fn body_local_spin(&mut self, body: HitchBody) -> Vec3 {
            self.body(body).local_spin
        }

        fn body_lin_force(&mut self, body: HitchBody) -> Vec3 {
            self.body(body).lin_force
        }

        fn body_ang_torque(&mut self, body: HitchBody) -> Vec3 {
            self.body(body).ang_torque
        }

        fn write_contact_force(&mut self, body: HitchBody, _slot: i32, force: Vec3) {
            self.body_mut(body).slot_force = Some(force);
        }

        fn write_contact_damp(&mut self, body: HitchBody, _slot: i32, damp: Vec3) {
            self.body_mut(body).slot_damp = Some(damp);
        }

        fn write_push_torque(&mut self, body: HitchBody, _slot: i32, torque: Vec3) {
            self.body_mut(body).slot_push = Some(torque);
        }

        fn write_push_aux(&mut self, body: HitchBody, _slot: i32, aux: Vec3) {
            self.body_mut(body).slot_aux = Some(aux);
        }

        fn body_state_step(&mut self, body: HitchBody) -> i32 {
            self.step_calls += 1;
            if self.flip_tractor_inactive_on_step == Some(self.step_calls)
                && body == HitchBody::Tractor
            {
                self.tractor.inactive = true;
            }
            if self.state_idx < self.state_seq.len() {
                let v = self.state_seq[self.state_idx];
                self.state_idx += 1;
                v
            } else {
                0
            }
        }

        fn body_frame_integrate(&mut self, target: HitchBody, dt_source: HitchBody) {
            self.frame_integrate_calls.push((target, dt_source));
        }

        fn body_integrate(&mut self, body: HitchBody, lin_acc: Vec3, ang_acc: Vec3) {
            self.integrate_calls += 1;
            let b = self.body_mut(body);
            b.last_lin_acc = lin_acc;
            b.last_ang_acc = ang_acc;
        }

        fn solve_exact_joint(&mut self, req: &ExactJointRequest) -> ExactJointResponse {
            self.exact_joint_reqs.push(*req);
            self.exact_joint_resp
        }

        fn set_body_vel_and_spin(&mut self, body: HitchBody, vel: Vec3, spin: Vec3) {
            let b = self.body_mut(body);
            b.set_vel = Some(vel);
            b.set_spin = Some(spin);
        }

        fn align_and_place(&mut self, mat_t: Mat3x4, mat_r: Mat3x4) -> bool {
            self.align_calls.push((mat_t, mat_r));
            self.align_ret
        }
    }

    fn base_cfg() -> HitchConfig {
        HitchConfig {
            hitch_state: 0,
            tractor_body_mat: Mat3x4::IDENTITY,
            trailer_body_mat: Mat3x4::IDENTITY,
            tractor_hitch_local: Vec3::ZERO,
            tractor_hitch_len: 0.0,
            trailer_hitch_local: Vec3::ZERO,
            tractor_mass: 8500.0,
            trailer_mass: 18000.0,
            tractor_inertia: Vec3::new(12000.0, 35000.0, 38000.0),
            trailer_inertia: Vec3::new(25000.0, 180000.0, 185000.0),
            enable_exact_joint: false,
            axis_y: Vec3::AXIS_Y,
            axis_z: Vec3::AXIS_Z,
        }
    }

    #[test]
    fn both_bodies_inactive_runs_preloop_only_and_returns_detached() {
        let cfg = base_cfg();
        let mut host = MockHost::default();
        host.tractor.inactive = true;
        host.trailer.inactive = true;

        assert!(solve_hitch(&cfg, &mut host));
        assert_eq!(host.saddle_load_calls, 1);
        assert_eq!(host.add_contact_calls.len(), 2);
        assert_eq!(host.add_push_calls.len(), 2);
        assert_eq!(host.step_calls, 0);
        assert!(host.tractor.slot_force.is_none());
    }

    #[test]
    fn snapped_drive_arm_projection_and_breakaway() {
        let mut cfg = base_cfg();
        cfg.tractor_body_mat.m[10] = -2.0;
        cfg.trailer_body_mat.m[10] = 3.0;
        let mut host = MockHost::default();
        host.trailer.mat = Mat3x4::translation(Vec3::new(0.0, -5.05, 0.0));
        host.tractor.lin_vel = Vec3::new(2.0, 25.0, 0.5);
        host.trailer.lin_vel = Vec3::new(0.0, 5.0, 0.0);

        assert!(!solve_hitch(&cfg, &mut host));
        let dt = host.tractor.slot_damp.expect("damp written");
        assert_eq!(dt.x, 0.0);
        assert!((dt.y - (-759_841.1)).abs() < 0.1);
        assert_eq!(dt.z, 0.0);
        assert_eq!(host.tractor.slot_aux, Some(Vec3::ZERO));

        // Breakaway > 5.0m returns detached = true.
        let cfg_far = base_cfg();
        let mut host_far = MockHost::default();
        host_far.trailer.mat = Mat3x4::translation(Vec3::new(6.2, -1.5, 0.0));
        assert!(solve_hitch(&cfg_far, &mut host_far));
    }

    #[test]
    fn pull_in_mid_loop_snap_both_stepping_and_non_stepping() {
        // When both_stepping == true, mid-loop snap triggers exact joint within the same iteration.
        let mut cfg = base_cfg();
        cfg.hitch_state = -1;
        cfg.enable_exact_joint = true;
        let mut host = MockHost {
            state_seq: vec![2, -1, 0, 0],
            exact_joint_resp: ExactJointResponse {
                out_vel_t: Vec3::new(1.5, -2.5, 3.5),
                out_vel_r: Vec3::new(-4.5, 5.5, -6.5),
                out_spin_t: Vec3::new(0.1, -0.2, 0.3),
                out_spin_r: Vec3::new(-0.4, 0.5, -0.6),
            },
            ..Default::default()
        };
        host.trailer.mat = Mat3x4::translation(Vec3::new(0.25, 0.15, 0.0));

        assert!(!solve_hitch(&cfg, &mut host));
        assert_eq!(host.hitch_states, vec![0]);
        assert_eq!(host.exact_joint_reqs.len(), 1);
        assert_eq!(host.tractor.set_vel, Some(Vec3::new(1.5, -2.5, 3.5)));
        assert_eq!(host.align_calls.len(), 1);

        // When both_stepping == false (Body_StateStep returns 0), mid-loop snap updates local
        // hitch_state to 0 so line 438 skips integrate_pair instead of entering the pull-in else!
        let mut host_no_step = MockHost::default();
        host_no_step.trailer.mat = Mat3x4::translation(Vec3::new(0.25, 0.15, 0.0));
        // Sentinel values prove pull-in writes ONLY slot 10244 (never 10304/10364/10424).
        let sentinel = Vec3::new(42.0, -7.0, 99.0);
        host_no_step.tractor.slot_damp = Some(sentinel);
        host_no_step.tractor.slot_push = Some(sentinel);
        host_no_step.tractor.slot_aux = Some(sentinel);

        assert!(!solve_hitch(&cfg, &mut host_no_step));
        assert_eq!(host_no_step.hitch_states, vec![0]);
        assert_eq!(host_no_step.integrate_calls, 0);
        assert_eq!(host_no_step.tractor.slot_damp, Some(sentinel));
        assert_eq!(host_no_step.tractor.slot_push, Some(sentinel));
        assert_eq!(host_no_step.tractor.slot_aux, Some(sentinel));
    }

    #[test]
    fn detached_push_off_writes_force_only_and_never_clobbers_other_slots() {
        let mut cfg = base_cfg();
        cfg.hitch_state = 2;
        let sentinel = Vec3::new(11.0, 22.0, 33.0);
        let mut host = MockHost::default();
        host.tractor.slot_damp = Some(sentinel);
        host.tractor.slot_push = Some(sentinel);
        host.tractor.slot_aux = Some(sentinel);
        host.trailer.slot_damp = Some(sentinel);
        host.trailer.slot_push = Some(sentinel);
        host.trailer.slot_aux = Some(sentinel);
        host.trailer.mat.m[5] = 0.35;

        assert!(solve_hitch(&cfg, &mut host));
        assert!(host.tractor.slot_force.is_some());
        assert_eq!(host.tractor.slot_damp, Some(sentinel));
        assert_eq!(host.tractor.slot_push, Some(sentinel));
        assert_eq!(host.tractor.slot_aux, Some(sentinel));
        assert_eq!(host.trailer.slot_damp, Some(sentinel));
        assert_eq!(host.trailer.slot_push, Some(sentinel));
        assert_eq!(host.trailer.slot_aux, Some(sentinel));
    }

    #[test]
    fn dynamic_mid_loop_inactive_transition_detaches_and_frame_integrates_next_iter() {
        let mut cfg = base_cfg();
        cfg.enable_exact_joint = true;
        // Iter 1: tractor Body_StateStep returns 0 AND flips tractor.inactive = true;
        // trailer Body_StateStep returns 2. Post-step live i13124 check must set detached=true
        // and skip exact_joint + align_and_place.
        // Iter 2: tractor_active == 0 && tractor.inactive == true -> body_frame_integrate(Tractor, Trailer);
        // trailer returns 0 -> loop exits detached=true.
        let mut host = MockHost {
            state_seq: vec![0, 2, 0],
            flip_tractor_inactive_on_step: Some(1),
            ..Default::default()
        };

        assert!(solve_hitch(&cfg, &mut host));
        assert_eq!(host.exact_joint_reqs.len(), 0);
        assert_eq!(host.align_calls.len(), 0);
        assert_eq!(
            host.frame_integrate_calls,
            vec![(HitchBody::Tractor, HitchBody::Trailer)]
        );
    }

    #[test]
    fn align_and_place_propagates_detached_flag_and_post_step_matrices() {
        let mut cfg = base_cfg();
        cfg.enable_exact_joint = true;
        let mat_t = Mat3x4::translation(Vec3::new(1.0, 2.0, 3.0));
        let mat_r = Mat3x4::translation(Vec3::new(1.2, 2.1, 3.0));
        let mut host = MockHost {
            state_seq: vec![2, -1, 0, 0],
            align_ret: true,
            ..Default::default()
        };
        host.tractor.mat = mat_t;
        host.trailer.mat = mat_r;
        host.tractor.lin_force = Vec3::new(8500.0, 0.0, 0.0);
        host.trailer.ang_torque = Vec3::new(0.0, 0.0, 1850.0);

        assert!(solve_hitch(&cfg, &mut host));
        assert_eq!(host.exact_joint_reqs.len(), 1);
        assert_eq!(host.align_calls, vec![(mat_t, mat_r)]);
        assert_eq!(host.tractor.last_lin_acc.x, 1.0);
        assert!((host.trailer.last_ang_acc.z - 0.01).abs() < 1e-6);
    }
}
