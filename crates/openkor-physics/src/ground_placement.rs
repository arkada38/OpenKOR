//! Pure-Rust vehicle slide-move and ground-contact placement routines
//! (`Body_SlideMove`, `Wheels_FindGround`, `Car_PlaceOnGround`).
//!
//! 1:1 original parity for `src/truck/vehicle_setup.cpp`
//! using strictly `openkor-math` (`#![forbid(unsafe_code)]`).

use openkor_math::{Mat3x4, Vec3};

use crate::chassis_step::vec3_plane_hit;
use crate::vehicle_physics::clamp_wheels;
use crate::vehicle_setup::{
    BodyInWaterInput, BodyInWaterOutput, MAX_WHEELS, body_ground_normal, body_in_water,
    car_axle_flat,
};
use crate::{ge_or_unordered, gt_or_unordered, le_or_unordered};

// ---------------------------------------------------------------------------
// Body_SlideMove

/// Result of one world cast performed by [`SlideMoveHost::cast_move`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SlideCastResult {
    /// Bitmask returned by the room query (`bit 0` = hit, `bit 1` = room changed).
    pub flags: i32,
    pub hit_normal: Vec3,
    /// True when `nd.pb104 == nullptr` on this query (triggers sticky `i15444 = 1` if `flags & 2`).
    pub hit_room_null: bool,
}

/// 1-callback host trait for [`body_slide_move`].
///
/// The C++ host owns `SceQuery208 nd` across all up-to-3 iterations (keeping raw pointers out
/// of headless Rust) and updates `nd.pb104 = room6672` when `(flags & 2) && !nd.pb104`.
pub trait SlideMoveHost {
    fn cast_move(&mut self, start: Vec3, end: Vec3, radius: f32) -> SlideCastResult;
}

/// Inputs for [`body_slide_move`].
#[derive(Debug, Clone, Copy)]
pub struct BodySlideMoveInput {
    pub radius_6668: f32,
    pub mat16: Mat3x4,
    pub mat2256: Mat3x4,
}

/// Outputs of [`body_slide_move`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodySlideMoveOutput {
    pub moved: bool,
    /// Sticky flag: set if any iteration observed `(res & 2) && hit_room_null`.
    pub set_replaced_15444: bool,
    /// True when the winning iteration had `(res & 2)` (C++ assigns `cab->room244 = nd.pb104`).
    pub update_room_244: bool,
    /// True when `mat2352` was recomputed (only on `moved == true`).
    pub write_mat2352: bool,
    pub pos52: Vec3,
    pub prev_pos_2292: Vec3,
    pub mat2304: Mat3x4,
    pub mat2352: Mat3x4,
}

/// Casts and slides a body's move from `mat2256.pos` (`v2292`) to `mat16.pos` (`pos52`) up to
/// three times (`Body_SlideMove`).
pub fn body_slide_move<H: SlideMoveHost>(
    inp: &BodySlideMoveInput,
    host: &mut H,
) -> BodySlideMoveOutput {
    const SL_0_25: f64 = 0.25;

    let mut mat16 = inp.mat16;
    let mut mat2256 = inp.mat2256;
    let p0 = Vec3::new(mat16.m[9], mat16.m[10], mat16.m[11]);
    let q0 = Vec3::new(mat2256.m[9], mat2256.m[10], mat2256.m[11]);
    let d = Vec3::new(
        (f64::from(p0.x) - f64::from(q0.x)) as f32,
        (f64::from(p0.y) - f64::from(q0.y)) as f32,
        (f64::from(p0.z) - f64::from(q0.z)) as f32,
    );
    let mut w = d;
    let mut start = p0;
    let mut end = Vec3::new(
        (f64::from(d.x) + f64::from(p0.x)) as f32,
        (f64::from(d.y) + f64::from(p0.y)) as f32,
        (f64::from(d.z) + f64::from(p0.z)) as f32,
    );
    let mut set_replaced_15444 = false;

    for i in 0..3 {
        let res = host.cast_move(start, end, inp.radius_6668);
        if (res.flags & 2) != 0 && res.hit_room_null {
            set_replaced_15444 = true;
        }
        if (res.flags & 1) == 0 {
            let new_p = Vec3::new(
                (f64::from(p0.x) + f64::from(w.x)) as f32,
                (f64::from(w.y) + f64::from(p0.y)) as f32,
                (f64::from(w.z) + f64::from(p0.z)) as f32,
            );
            let e = Vec3::new(
                (f64::from(w.x) - f64::from(d.x)) as f32,
                (f64::from(w.y) - f64::from(d.y)) as f32,
                (f64::from(w.z) - f64::from(d.z)) as f32,
            );
            let new_q = q0 + e;
            mat16.m[9] = new_p.x;
            mat16.m[10] = new_p.y;
            mat16.m[11] = new_p.z;
            mat2256.m[9] = new_q.x;
            mat2256.m[10] = new_q.y;
            mat2256.m[11] = new_q.z;
            return BodySlideMoveOutput {
                moved: true,
                set_replaced_15444,
                update_room_244: (res.flags & 2) != 0,
                write_mat2352: true,
                pos52: new_p,
                prev_pos_2292: new_q,
                mat2304: mat16.inverse(),
                mat2352: mat2256.inverse(),
            };
        }
        let n = res.hit_normal;
        let len = w.length();
        let nn = Vec3::new(
            (f64::from(n.x) * len) as f32,
            (f64::from(n.y) * len) as f32,
            (f64::from(n.z) * len) as f32,
        );
        let k = f64::from(i);
        let m = Vec3::new(
            (f64::from(nn.x) * k) as f32,
            (f64::from(nn.y) * k) as f32,
            (f64::from(nn.z) * k) as f32,
        );
        let cc = Vec3::new(
            (f64::from(m.x) * SL_0_25) as f32,
            (f64::from(m.y) * SL_0_25) as f32,
            (f64::from(m.z) * SL_0_25) as f32,
        );
        let cr = Vec3::new(
            (f64::from(n.y) * f64::from(w.z) - f64::from(n.z) * f64::from(w.y)) as f32,
            (f64::from(n.z) * f64::from(w.x) - f64::from(w.z) * f64::from(n.x)) as f32,
            (f64::from(w.y) * f64::from(n.x) - f64::from(n.y) * f64::from(w.x)) as f32,
        );
        w = cr.cross(n) + cc;
        start = p0;
        end = p0 + w;
    }

    mat16.m[9] = q0.x;
    mat16.m[10] = q0.y;
    mat16.m[11] = q0.z;
    BodySlideMoveOutput {
        moved: false,
        set_replaced_15444,
        update_room_244: false,
        write_mat2352: false,
        pos52: q0,
        prev_pos_2292: q0,
        mat2304: mat16.inverse(),
        mat2352: Mat3x4::IDENTITY,
    }
}

// ---------------------------------------------------------------------------
// Wheels_FindGround

/// Result of probing one wheel's ground contact via [`WheelsGroundHost::find_wheel_ground`].
#[derive(Debug, Clone, Copy, Default)]
pub struct WheelGroundProbeResult {
    /// Return value of `Wheel_FindGround` (`1` = hit, `0` = miss, `2` = no object).
    pub ret: i32,
    /// `cab->i15444 != 0` after `Wheel_FindGround`.
    pub replaced_15444: bool,
    /// Updated `cab->wheels[i].touching`.
    pub touching: u16,
    /// True when `cab->wheels[i].query.pb100` has `mat[0] == 1 && (mat[1] == 7 || mat[1] == 4)`.
    pub is_water_contact: bool,
    /// Updated `cab->wheels[i].point`.
    pub contact_point: Vec3,
    /// Updated `cab->wheels[i].normal`.
    pub contact_normal: Vec3,
    /// Updated `cab->f3644[i]`.
    pub shake_3644: f32,
    /// Updated `cab->f9840[i]`.
    pub surface_grip_9840: f32,
}

/// 1-callback host trait for [`wheels_find_ground`].
///
/// The C++ callback zeroes `cab->v3848[wheel_idx]` before invoking `Wheel_FindGround`, then
/// reads back the mutated wheel contact fields into [`WheelGroundProbeResult`].
pub trait WheelsGroundHost {
    fn find_wheel_ground(&mut self, wheel_idx: usize, pos: Vec3) -> WheelGroundProbeResult;
}

/// Read-only inputs for [`wheels_find_ground`].
#[derive(Debug, Clone, Copy)]
pub struct WheelsFindGroundInput {
    pub wheel_count: i32,
    pub is_player_cab: bool,
    pub mass_9792: f32,
    pub wheel_radius_7024: f32,
    pub speed_3520: f32,
    pub damp_vel_3320: f32,
    pub damp_spin_3324: f32,
    pub gravity_scale_674414: f32,
    pub axle_tol_scale_6749f0: f32,
    pub axle_tols_8036: [f32; 4],
    pub axis_z: Vec3,
    pub vel_64: Vec3,
    pub omega_88: Vec3,
    pub mat16: Mat3x4,
    pub mat2304: Mat3x4,
    pub spring_len_7028: [f32; MAX_WHEELS],
    pub spring_max_8092: [f32; MAX_WHEELS],
    pub hubs_7356: [Vec3; MAX_WHEELS],
}

/// Mutable in-out state updated by [`wheels_find_ground`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WheelsFindGroundState {
    pub mean_normal_196: Vec3,
    pub ground_normal_208: Vec3,
    pub mean_grip_9904: f32,
    pub max_comp_3640: f32,
    pub axle_flat_all_2232: i32,
    pub axle_flat_2236: [i32; 4],
    pub flags_6580: [u8; 7],
    pub airborne_6564: [u16; MAX_WHEELS],
    pub wheel_hubs_100: [Vec3; MAX_WHEELS],
    pub body_contacts_6212: [Vec3; MAX_WHEELS],
    pub wheel_comp_3608: [f32; MAX_WHEELS],
    pub spring_3544: [f32; MAX_WHEELS],
    pub normal_load_3360: [f32; MAX_WHEELS],
    pub wheel_touching: [u16; MAX_WHEELS],
    pub wheel_points: [Vec3; MAX_WHEELS],
    pub wheel_normals: [Vec3; MAX_WHEELS],
    pub wheel_water: [bool; MAX_WHEELS],
    /// Populated only when the function completes without early `i15444` exit.
    pub water_ran: bool,
    pub water_out: BodyInWaterOutput,
}

/// Probes ground contacts for all wheels, updates suspension compressions/loads, computes water
/// buoyancy (`body_in_water`), axle flatness (`car_axle_flat(0..4)`), axle flags, and ground
/// normal (`body_ground_normal(..., need = 1)`) (`Wheels_FindGround`).
///
/// Returns `false` on mid-loop `i15444` early exit (with partial state preserved in `st`), or
/// `true` on normal completion.
pub fn wheels_find_ground<H: WheelsGroundHost>(
    inp: &WheelsFindGroundInput,
    st: &mut WheelsFindGroundState,
    host: &mut H,
) -> bool {
    const GC_1000: f32 = f32::from_bits(0x447a_0000);
    const GC_0_001: f64 = f64::from_bits(0x3f50_624d_d2f1_a9fc);
    const GC_2_45: f64 = f64::from_bits(0x4003_9999_9999_999a);

    st.mean_normal_196 = Vec3::ZERO;
    st.mean_grip_9904 = 0.0;
    st.water_ran = false;
    let mut count = 0i32;

    let n = clamp_wheels(inp.wheel_count);
    let m16 = &inp.mat16.m;
    let m23 = &inp.mat2304.m;
    let az = inp.axis_z;

    for i in 0..n {
        let h = inp.spring_len_7028[i];
        let hub = inp.hubs_7356[i];
        let rx = hub.x - az.x * h;
        let ry = hub.y - az.y * h;
        let rz = f64::from(hub.z) - f64::from(h) * f64::from(az.z);
        let pos = Vec3::new(
            (rz * f64::from(m16[6])
                + f64::from(ry) * f64::from(m16[3])
                + f64::from(rx) * f64::from(m16[0])
                + f64::from(m16[9])) as f32,
            (rz * f64::from(m16[7])
                + f64::from(ry) * f64::from(m16[4])
                + f64::from(rx) * f64::from(m16[1])
                + f64::from(m16[10])) as f32,
            (rz * f64::from(m16[8])
                + f64::from(ry) * f64::from(m16[5])
                + f64::from(rx) * f64::from(m16[2])
                + f64::from(m16[11])) as f32,
        );

        let probe = host.find_wheel_ground(i, pos);
        st.wheel_touching[i] = probe.touching;
        st.wheel_points[i] = probe.contact_point;
        st.wheel_normals[i] = probe.contact_normal;
        st.wheel_water[i] = probe.is_water_contact;
        if probe.replaced_15444 {
            return false;
        }

        if probe.ret == 1 {
            let k = probe.shake_3644;
            let pt = probe.contact_point;
            let nrm = probe.contact_normal;
            let c = Vec3::new(k * nrm.x + pt.x, k * nrm.y + pt.y, k * nrm.z + pt.z);
            st.wheel_hubs_100[i] = c;
            st.mean_normal_196 += nrm;
            st.mean_grip_9904 += probe.surface_grip_9840;
            count += 1;
            let wc = Vec3::new(
                (f64::from(m23[6]) * f64::from(c.z)
                    + f64::from(m23[3]) * f64::from(c.y)
                    + f64::from(m23[0]) * f64::from(c.x)
                    + f64::from(m23[9])) as f32,
                (f64::from(m23[7]) * f64::from(c.z)
                    + f64::from(m23[4]) * f64::from(c.y)
                    + f64::from(m23[1]) * f64::from(c.x)
                    + f64::from(m23[10])) as f32,
                (f64::from(m23[8]) * f64::from(c.z)
                    + f64::from(m23[5]) * f64::from(c.y)
                    + f64::from(m23[2]) * f64::from(c.x)
                    + f64::from(m23[11])) as f32,
            );
            st.body_contacts_6212[i] = wc;
            let d = hub.z - h - wc.z;
            st.wheel_comp_3608[i] = d;
            st.spring_3544[i] = d;
            if d > inp.spring_max_8092[i] {
                st.spring_3544[i] = inp.spring_max_8092[i];
                st.airborne_6564[i] = 1;
                continue;
            }
            if d < 0.0 {
                st.spring_3544[i] = 0.0;
            }
            if f64::from(st.normal_load_3360[i]) < GC_0_001 && st.airborne_6564[i] == 0 {
                st.normal_load_3360[i] =
                    (f64::from(nrm.z).abs() * f64::from(inp.mass_9792) * GC_2_45) as f32;
            }
            st.airborne_6564[i] = 0;
        } else {
            let ox = az.x * GC_1000;
            let oy = az.y * GC_1000;
            let oz = az.z * GC_1000;
            let ax = f64::from(oz) * f64::from(m16[6])
                + f64::from(oy) * f64::from(m16[3])
                + f64::from(ox) * f64::from(m16[0]);
            let ay = f64::from(ox) * f64::from(m16[1])
                + f64::from(oz) * f64::from(m16[7])
                + f64::from(oy) * f64::from(m16[4]);
            let az_w = f64::from(ox) * f64::from(m16[2])
                + f64::from(oz) * f64::from(m16[8])
                + f64::from(oy) * f64::from(m16[5]);
            st.wheel_hubs_100[i] = Vec3::new(
                pos.x - (ax as f32),
                pos.y - (ay as f32),
                (f64::from(pos.z) - az_w) as f32,
            );
            st.body_contacts_6212[i] = Vec3::new(hub.x - ox, hub.y - oy, hub.z - oz);
            st.wheel_comp_3608[i] = GC_1000;
            st.spring_3544[i] = inp.spring_max_8092[i];
            st.airborne_6564[i] = 1;
            st.normal_load_3360[i] = 0.0;
        }
    }

    let m1 = if st.wheel_comp_3608[2] < st.wheel_comp_3608[3] {
        st.wheel_comp_3608[3]
    } else {
        st.wheel_comp_3608[2]
    };
    let m2 = if st.wheel_comp_3608[0] < st.wheel_comp_3608[1] {
        st.wheel_comp_3608[1]
    } else {
        st.wheel_comp_3608[0]
    };
    st.max_comp_3640 = if m2 < m1 { m1 } else { m2 };

    if count != 0 {
        st.mean_normal_196.normalize_in_place();
        st.mean_grip_9904 /= count as f32;
    } else {
        st.mean_normal_196 = az;
    }

    // Body_InWater
    let has_water_contact = st.wheel_water.iter().take(n).any(|&w| w);
    st.water_out = body_in_water(&BodyInWaterInput {
        has_water_contact,
        is_player_cab: inp.is_player_cab,
        body_mat: inp.mat16,
        hub0: inp.hubs_7356[0],
        hub2: inp.hubs_7356[2],
        spring_len0: inp.spring_max_8092[0],
        wheel_radius: inp.wheel_radius_7024,
        gravity_dir: az,
        gravity_scale: inp.gravity_scale_674414,
        vel: inp.vel_64,
        spin: inp.omega_88,
        speed_sq: inp.speed_3520,
        damp_vel: inp.damp_vel_3320,
        damp_spin: inp.damp_spin_3324,
    });
    st.water_ran = true;

    // Car::FindParts (4 calls to car_axle_flat)
    let t4 = [
        st.wheel_touching[0],
        st.wheel_touching[1],
        st.wheel_touching[2],
        st.wheel_touching[3],
    ];
    let p4 = [
        st.wheel_points[0],
        st.wheel_points[1],
        st.wheel_points[2],
        st.wheel_points[3],
    ];
    let n4 = [
        st.wheel_normals[0],
        st.wheel_normals[1],
        st.wheel_normals[2],
        st.wheel_normals[3],
    ];
    for k in 0..4u32 {
        st.axle_flat_2236[k as usize] = car_axle_flat(
            inp.wheel_count,
            k,
            &t4,
            &p4,
            &n4,
            inp.axle_tols_8036[k as usize],
            inp.axle_tol_scale_6749f0,
        );
    }
    st.axle_flat_all_2232 = i32::from(
        st.axle_flat_2236[0] != 0
            && st.axle_flat_2236[1] != 0
            && st.axle_flat_2236[2] != 0
            && st.axle_flat_2236[3] != 0,
    );

    // Axle airborne flags b6580[0..7]
    let w = &st.airborne_6564;
    if inp.wheel_count == 6 {
        st.flags_6580[3] = u8::from(w[2] != 0 && w[3] != 0 && w[4] != 0 && w[5] != 0);
        st.flags_6580[1] = u8::from(w[0] != 0 && w[1] != 0);
        st.flags_6580[2] = u8::from(w[0] != 0 && w[2] != 0 && w[4] != 0);
        st.flags_6580[4] = u8::from(w[1] != 0 && w[3] != 0 && w[5] != 0);
    } else {
        st.flags_6580[3] = u8::from(w[2] != 0 && w[3] != 0);
        st.flags_6580[1] = u8::from(w[0] != 0 && w[1] != 0);
        st.flags_6580[2] = u8::from(w[0] != 0 && w[2] != 0);
        st.flags_6580[4] = u8::from(w[1] != 0 && w[3] != 0);
    }
    st.flags_6580[0] = 1;
    st.flags_6580[5] = u8::from(
        st.flags_6580[1] != 0
            || st.flags_6580[2] != 0
            || st.flags_6580[3] != 0
            || st.flags_6580[4] != 0,
    );
    st.flags_6580[6] = 0;
    for &wi in w.iter().take(n) {
        st.flags_6580[6] = u8::from(st.flags_6580[6] != 0 || wi != 0);
        st.flags_6580[0] = u8::from(st.flags_6580[0] != 0 && wi != 0);
    }

    st.ground_normal_208 = body_ground_normal(
        inp.wheel_count,
        st.flags_6580[5],
        st.max_comp_3640,
        st.axle_flat_all_2232,
        1,
        st.mean_normal_196,
        &t4,
        &p4,
    );
    true
}

// ---------------------------------------------------------------------------
// Car_PlaceOnGround

/// Result of probing one wheel in [`PlaceOnGroundHost::find_wheel_ground`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PlaceWheelProbeResult {
    /// Return value of `Wheel_FindGround` (`0`, `1`, or `2`).
    pub ret: i32,
    pub touching: u16,
    pub contact_point: Vec3,
    pub contact_normal: Vec3,
    pub surface_grip_9840: f32,
}

/// 2-callback host trait for [`car_place_on_ground`].
pub trait PlaceOnGroundHost {
    fn find_wheel_ground(&mut self, wheel_idx: usize, pos: Vec3) -> PlaceWheelProbeResult;
    fn copy_wheel_contact(&mut self, dst_idx: usize, src_idx: usize, projected_point: Vec3);
}

/// Read-only inputs for [`car_place_on_ground`].
#[derive(Debug, Clone, Copy)]
pub struct CarPlaceOnGroundInput {
    pub wheel_count: i32,
    pub car_type_2252: i32,
    pub special_type_lo_6ce33c: i32,
    pub special_type_hi_6ce340: i32,
    pub axle_flat_0_2236: i32,
    pub axle_flat_2_2244: i32,
    pub fwd_speed_3528: f32,
    pub mass_9792: f32,
    pub axle_tol_1_8040: f32,
    pub axle_tol_3_8048: f32,
    pub axle_tol_scale_6749f0: f32,
    pub axis_z: Vec3,
    pub frame: Mat3x4,
    pub spring_len_7028: [f32; MAX_WHEELS],
    pub spring_max_8092: [f32; MAX_WHEELS],
    pub hubs_7356: [Vec3; MAX_WHEELS],
}

/// Mutable in-out state updated by [`car_place_on_ground`].
///
/// Pre-populated from `cab` on entry so unprobed wheels (when `bi < 0`), `R[i] == 2` wheels,
/// and fixed-index reads (`i3540 < 4`) preserve exact retail state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarPlaceOnGroundState {
    pub mean_normal_196: Vec3,
    pub ground_normal_208: Vec3,
    pub mean_point_8724: Vec3,
    pub mean_grip_9904: f32,
    pub max_comp_3640: f32,
    pub axle_flat_all_2232: i32,
    pub axle_flat_1_2240: i32,
    pub axle_flat_3_2248: i32,
    pub flags_6580: [u8; 7],
    pub airborne_6564: [u16; MAX_WHEELS],
    pub wheel_hubs_100: [Vec3; MAX_WHEELS],
    pub body_contacts_6212: [Vec3; MAX_WHEELS],
    pub wheel_comp_3608: [f32; MAX_WHEELS],
    pub spring_3544: [f32; MAX_WHEELS],
    pub normal_load_3360: [f32; MAX_WHEELS],
    pub surface_grip_9840: [f32; MAX_WHEELS],
    pub wheel_touching: [u16; MAX_WHEELS],
    pub wheel_points: [Vec3; MAX_WHEELS],
    pub wheel_normals: [Vec3; MAX_WHEELS],
}

#[inline]
fn gp_take_hub(
    inp: &CarPlaceOnGroundInput,
    st: &mut CarPlaceOnGroundState,
    i: usize,
    inv: &Mat3x4,
) {
    let v = st.wheel_points[i];
    st.wheel_hubs_100[i] = v;
    let im = &inv.m;
    let b = Vec3::new(
        (f64::from(im[0]) * f64::from(v.x)
            + f64::from(im[6]) * f64::from(v.z)
            + f64::from(im[3]) * f64::from(v.y)
            + f64::from(im[9])) as f32,
        (f64::from(im[7]) * f64::from(v.z)
            + f64::from(im[4]) * f64::from(v.y)
            + f64::from(im[1]) * f64::from(v.x)
            + f64::from(im[10])) as f32,
        (f64::from(im[8]) * f64::from(v.z)
            + f64::from(im[5]) * f64::from(v.y)
            + f64::from(im[2]) * f64::from(v.x)
            + f64::from(im[11])) as f32,
    );
    st.body_contacts_6212[i] = b;
    let h =
        (f64::from(inp.hubs_7356[i].z) - f64::from(inp.spring_len_7028[i]) - f64::from(b.z)) as f32;
    st.wheel_comp_3608[i] = h;
    st.spring_3544[i] = h;
}

/// Places a car's wheels on the ground in `inp.frame` (`Car_PlaceOnGround`).
///
/// The C++ wrapper performs the pre-probe resets (`v3848 = 0`, `i3816 = 0`, `f9872 = 0.01`,
/// `f9840 = 0.5`) before calling into Rust and does NOT overwrite them on return.
pub fn car_place_on_ground<H: PlaceOnGroundHost>(
    inp: &CarPlaceOnGroundInput,
    st: &mut CarPlaceOnGroundState,
    host: &mut H,
) {
    const GP_NEG_100: f64 = f64::from_bits(0xc059_0000_0000_0000); // -100.0 (from -100.0f)
    const GP_9_8: f64 = f64::from_bits(0x4023_9999_9999_999a);
    const GC_1000: f64 = 1000.0;

    let iv = inp.frame.inverse();
    let m = &inp.frame.m;
    st.mean_normal_196 = Vec3::ZERO;
    st.mean_point_8724 = Vec3::ZERO;
    st.mean_grip_9904 = 0.0;
    let mut cnt = 0i32;

    let n = clamp_wheels(inp.wheel_count);
    let mut pts = [Vec3::ZERO; MAX_WHEELS];
    for i in 0..n {
        st.surface_grip_9840[i] = 0.5;
        let v = inp.hubs_7356[i];
        pts[i] = Vec3::new(
            (f64::from(v.x) * f64::from(m[0])
                + f64::from(v.y) * f64::from(m[3])
                + f64::from(v.z) * f64::from(m[6])
                + f64::from(m[9])) as f32,
            (f64::from(m[1]) * f64::from(v.x)
                + f64::from(v.z) * f64::from(m[7])
                + f64::from(v.y) * f64::from(m[4])
                + f64::from(m[10])) as f32,
            (f64::from(m[8]) * f64::from(v.z)
                + f64::from(m[5]) * f64::from(v.y)
                + f64::from(v.x) * f64::from(m[2])
                + f64::from(m[11])) as f32,
        );
    }

    // Two extreme hubs by local Y
    let mut fl = [false; MAX_WHEELS];
    let mut r = [0i32; MAX_WHEELS];
    let (mut lo1, mut lo2, mut hi1, mut hi2) = (0usize, 0usize, 0usize, 0usize);
    let (mut min1, mut min2, mut max1) = (100.0_f32, 100.0_f32, -100.0_f32);
    let mut max2 = GP_NEG_100;
    for (i, hub) in inp.hubs_7356.iter().enumerate().take(n) {
        let y = hub.y;
        if le_or_unordered(y, min2) {
            if le_or_unordered(y, min1) {
                min2 = min1;
                lo2 = lo1;
                min1 = y;
                lo1 = i;
            } else {
                min2 = y;
                lo2 = i;
            }
        }
        if ge_or_unordered(f64::from(y), max2) {
            if y < max1 {
                max2 = f64::from(y);
                hi2 = i;
            } else {
                max2 = f64::from(max1);
                hi2 = hi1;
                max1 = y;
                hi1 = i;
            }
        }
    }
    if n > 0 {
        if inp.fwd_speed_3528 < 0.0 {
            fl[lo1] = true;
            fl[lo2] = true;
        } else {
            fl[hi1] = true;
            fl[hi2] = true;
        }
    }

    for i in 0..n {
        if fl[i] {
            let probe = host.find_wheel_ground(i, pts[i]);
            r[i] = probe.ret;
            st.wheel_touching[i] = probe.touching;
            st.wheel_points[i] = probe.contact_point;
            st.wheel_normals[i] = probe.contact_normal;
            st.surface_grip_9840[i] = probe.surface_grip_9840;
        }
    }

    let z = inp.axis_z;
    let up = Vec3::new(
        (f64::from(z.z) * f64::from(m[6])
            + f64::from(z.x) * f64::from(m[0])
            + f64::from(z.y) * f64::from(m[3])) as f32,
        (f64::from(z.x) * f64::from(m[1])
            + f64::from(z.z) * f64::from(m[7])
            + f64::from(z.y) * f64::from(m[4])) as f32,
        (f64::from(z.z) * f64::from(m[8])
            + f64::from(z.y) * f64::from(m[5])
            + f64::from(z.x) * f64::from(m[2])) as f32,
    );

    // Copy unprobed wheels from nearest touching probed wheel projected along `up`
    for i in 0..n {
        if fl[i] {
            continue;
        }
        let mut best = 1000.0_f32;
        let mut bi: Option<usize> = None;
        for j in 0..n {
            if !fl[j] || st.wheel_touching[j] == 0 {
                continue;
            }
            let dx = (f64::from(inp.hubs_7356[j].x) - f64::from(inp.hubs_7356[i].x)) as f32;
            let dy = (f64::from(inp.hubs_7356[j].y) - f64::from(inp.hubs_7356[i].y)) as f32;
            let dz = f64::from(inp.hubs_7356[j].z) - f64::from(inp.hubs_7356[i].z);
            let dd = f64::from(dx) * f64::from(dx) + f64::from(dy) * f64::from(dy) + dz * dz;
            if dd < f64::from(best) {
                best = dd as f32;
                bi = Some(j);
            }
        }
        if let Some(src) = bi {
            let proj = vec3_plane_hit(st.wheel_points[src], st.wheel_normals[src], pts[i], up);
            host.copy_wheel_contact(i, src, proj);
            st.wheel_touching[i] = st.wheel_touching[src];
            st.wheel_normals[i] = st.wheel_normals[src];
            st.wheel_points[i] = proj;
            r[i] = r[src];
        }
    }

    // Springs
    for i in 0..n {
        let copied = !fl[i] && r[i] != 0;
        let mut fresh = false;
        if (fl[i] && r[i] == 1) || (copied && r[i] == 1) {
            gp_take_hub(inp, st, i, &iv);
            let h = st.wheel_comp_3608[i];
            if !(f64::from(h) >= 0.0 && h <= inp.spring_max_8092[i]) && copied {
                fresh = true;
            }
        } else if copied {
            fresh = true;
        }
        if fresh {
            let probe = host.find_wheel_ground(i, pts[i]);
            r[i] = probe.ret;
            st.wheel_touching[i] = probe.touching;
            st.wheel_points[i] = probe.contact_point;
            st.wheel_normals[i] = probe.contact_normal;
            st.surface_grip_9840[i] = probe.surface_grip_9840;
            if r[i] != 0 {
                gp_take_hub(inp, st, i, &iv);
            }
        }
        if r[i] != 0 {
            st.mean_normal_196 += st.wheel_normals[i];
            st.mean_grip_9904 =
                (f64::from(st.surface_grip_9840[i]) + f64::from(st.mean_grip_9904)) as f32;
            st.mean_point_8724 += st.wheel_hubs_100[i];
            cnt += 1;
            if gt_or_unordered(st.spring_3544[i], inp.spring_max_8092[i]) {
                st.spring_3544[i] = inp.spring_max_8092[i];
                st.airborne_6564[i] = 1;
            } else {
                if st.spring_3544[i] < 0.0 {
                    st.spring_3544[i] = 0.0;
                }
                st.normal_load_3360[i] = (f64::from(st.wheel_normals[i].z).abs()
                    * (f64::from(inp.mass_9792) / f64::from(inp.wheel_count))
                    * GP_9_8) as f32;
                st.airborne_6564[i] = 0;
            }
        } else {
            let zx = f64::from(z.x) * GC_1000;
            let zy = f64::from(z.y) * GC_1000;
            let zz = f64::from(z.z) * GC_1000;
            let wx = (zx * f64::from(m[0]) + zy * f64::from(m[3]) + zz * f64::from(m[6])) as f32;
            let wy = (zx * f64::from(m[1]) + zz * f64::from(m[7]) + zy * f64::from(m[4])) as f32;
            let wz = zz * f64::from(m[8]) + zy * f64::from(m[5]) + zx * f64::from(m[2]);
            st.wheel_hubs_100[i] = Vec3::new(
                (f64::from(pts[i].x) - f64::from(wx)) as f32,
                (f64::from(pts[i].y) - f64::from(wy)) as f32,
                (f64::from(pts[i].z) - wz) as f32,
            );
            let ky = zy as f32;
            let kz = zz as f32;
            st.body_contacts_6212[i] = Vec3::new(
                (f64::from(inp.hubs_7356[i].x) - zx) as f32,
                (f64::from(inp.hubs_7356[i].y) - f64::from(ky)) as f32,
                (f64::from(inp.hubs_7356[i].z) - f64::from(kz)) as f32,
            );
            st.wheel_comp_3608[i] = 1000.0;
            st.spring_3544[i] = inp.spring_max_8092[i];
            st.normal_load_3360[i] = 0.0;
            st.airborne_6564[i] = 1;
        }
    }

    let a = if st.wheel_comp_3608[2] < st.wheel_comp_3608[3] {
        st.wheel_comp_3608[3]
    } else {
        st.wheel_comp_3608[2]
    };
    let b = if st.wheel_comp_3608[0] < st.wheel_comp_3608[1] {
        st.wheel_comp_3608[1]
    } else {
        st.wheel_comp_3608[0]
    };
    st.max_comp_3640 = if b < a { a } else { b };

    if cnt != 0 {
        st.mean_normal_196.normalize_in_place();
        let q = 1.0 / f64::from(cnt);
        let f = q as f32;
        st.mean_grip_9904 = (q * f64::from(st.mean_grip_9904)) as f32;
        st.mean_point_8724 = st.mean_point_8724.scale(f);
    } else {
        st.mean_normal_196 = z;
        st.mean_point_8724 = Vec3::ZERO;
    }

    let t4 = [
        st.wheel_touching[0],
        st.wheel_touching[1],
        st.wheel_touching[2],
        st.wheel_touching[3],
    ];
    let p4 = [
        st.wheel_points[0],
        st.wheel_points[1],
        st.wheel_points[2],
        st.wheel_points[3],
    ];
    let n4 = [
        st.wheel_normals[0],
        st.wheel_normals[1],
        st.wheel_normals[2],
        st.wheel_normals[3],
    ];
    st.axle_flat_1_2240 = car_axle_flat(
        inp.wheel_count,
        1,
        &t4,
        &p4,
        &n4,
        inp.axle_tol_1_8040,
        inp.axle_tol_scale_6749f0,
    );
    st.axle_flat_3_2248 = car_axle_flat(
        inp.wheel_count,
        3,
        &t4,
        &p4,
        &n4,
        inp.axle_tol_3_8048,
        inp.axle_tol_scale_6749f0,
    );
    st.axle_flat_all_2232 = i32::from(
        inp.axle_flat_0_2236 != 0
            && st.axle_flat_1_2240 != 0
            && inp.axle_flat_2_2244 != 0
            && st.axle_flat_3_2248 != 0,
    );

    let w = &st.airborne_6564;
    if inp.wheel_count == 3
        && inp.car_type_2252 >= inp.special_type_lo_6ce33c
        && inp.car_type_2252 < inp.special_type_hi_6ce340
    {
        st.flags_6580[3] = u8::from(w[0] != 0 && w[1] != 0);
        st.flags_6580[1] = w[2] as u8;
        st.flags_6580[2] = u8::from(w[0] != 0 && w[2] != 0);
        st.flags_6580[4] = u8::from(w[1] != 0 && w[2] != 0);
    } else {
        st.flags_6580[3] = u8::from(w[2] != 0 && w[3] != 0);
        st.flags_6580[1] = u8::from(w[0] != 0 && w[1] != 0);
        st.flags_6580[2] = u8::from(w[0] != 0 && w[2] != 0);
        st.flags_6580[4] = u8::from(w[1] != 0 && w[3] != 0);
    }
    st.flags_6580[0] = 1;
    st.flags_6580[6] = 0;
    for &wi in w.iter().take(n) {
        st.flags_6580[0] = u8::from(st.flags_6580[0] != 0 && wi != 0);
        st.flags_6580[6] = u8::from(st.flags_6580[6] != 0 || wi != 0);
    }
    st.flags_6580[5] = u8::from(
        st.flags_6580[1] != 0
            || st.flags_6580[2] != 0
            || st.flags_6580[3] != 0
            || st.flags_6580[4] != 0,
    );

    st.ground_normal_208 = body_ground_normal(
        inp.wheel_count,
        st.flags_6580[5],
        st.max_comp_3640,
        st.axle_flat_all_2232,
        0,
        st.mean_normal_196,
        &t4,
        &p4,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockSlideHost {
        responses: [SlideCastResult; 3],
        calls: usize,
    }
    impl SlideMoveHost for MockSlideHost {
        fn cast_move(&mut self, _start: Vec3, _end: Vec3, _radius: f32) -> SlideCastResult {
            let r = self.responses[self.calls.min(2)];
            self.calls += 1;
            r
        }
    }

    #[test]
    fn slide_move_clear_slide_and_all_blocked_sticky_flag() {
        let inp = BodySlideMoveInput {
            radius_6668: 1.5,
            mat16: Mat3x4::translation(Vec3::new(10.0, 2.0, 0.0)),
            mat2256: Mat3x4::translation(Vec3::new(10.0, 0.0, 0.0)),
        };

        // Hit once with (flags=3, hit_room_null=true) then clear with flags=2
        let mut host = MockSlideHost {
            responses: [
                SlideCastResult {
                    flags: 3,
                    hit_normal: Vec3::AXIS_X,
                    hit_room_null: true,
                },
                SlideCastResult {
                    flags: 2,
                    hit_normal: Vec3::ZERO,
                    hit_room_null: false,
                },
                SlideCastResult::default(),
            ],
            calls: 0,
        };
        let out = body_slide_move(&inp, &mut host);
        assert!(out.moved);
        assert_eq!(host.calls, 2);
        assert!(out.set_replaced_15444);
        assert!(out.update_room_244);
        assert!(out.write_mat2352);

        // All 3 hits: falls back to prev_pos_2292, keeps sticky set_replaced_15444
        let mut blocked = MockSlideHost {
            responses: [
                SlideCastResult {
                    flags: 3,
                    hit_normal: Vec3::AXIS_Y,
                    hit_room_null: true,
                },
                SlideCastResult {
                    flags: 1,
                    hit_normal: Vec3::AXIS_Y,
                    hit_room_null: false,
                },
                SlideCastResult {
                    flags: 1,
                    hit_normal: Vec3::AXIS_Y,
                    hit_room_null: false,
                },
            ],
            calls: 0,
        };
        let out_b = body_slide_move(&inp, &mut blocked);
        assert!(!out_b.moved);
        assert_eq!(blocked.calls, 3);
        assert!(out_b.set_replaced_15444);
        assert!(!out_b.write_mat2352);
        assert_eq!(out_b.pos52, Vec3::new(10.0, 0.0, 0.0));
    }

    struct MockWheelsHost {
        replace_on: Option<usize>,
        miss_wheel: Option<usize>,
    }
    impl WheelsGroundHost for MockWheelsHost {
        fn find_wheel_ground(&mut self, wheel_idx: usize, pos: Vec3) -> WheelGroundProbeResult {
            if self.replace_on == Some(wheel_idx) {
                return WheelGroundProbeResult {
                    ret: 0,
                    replaced_15444: true,
                    ..Default::default()
                };
            }
            if self.miss_wheel == Some(wheel_idx) {
                return WheelGroundProbeResult {
                    ret: 0,
                    replaced_15444: false,
                    touching: 0,
                    ..Default::default()
                };
            }
            WheelGroundProbeResult {
                ret: 1,
                replaced_15444: false,
                touching: 1,
                is_water_contact: false,
                contact_point: Vec3::new(pos.x, pos.y, 0.0),
                contact_normal: Vec3::AXIS_Z,
                shake_3644: 0.0,
                surface_grip_9840: 0.8,
            }
        }
    }

    #[test]
    fn wheels_find_ground_normal_and_midloop_replace() {
        let inp = WheelsFindGroundInput {
            wheel_count: 4,
            is_player_cab: true,
            mass_9792: 4000.0,
            wheel_radius_7024: 0.5,
            speed_3520: 5.0,
            damp_vel_3320: 1.0,
            damp_spin_3324: 1.0,
            gravity_scale_674414: 0.75,
            axle_tol_scale_6749f0: 1.0,
            axle_tols_8036: [0.5; 4],
            axis_z: Vec3::AXIS_Z,
            vel_64: Vec3::ZERO,
            omega_88: Vec3::ZERO,
            mat16: Mat3x4::IDENTITY,
            mat2304: Mat3x4::IDENTITY,
            spring_len_7028: [0.4; MAX_WHEELS],
            spring_max_8092: [0.5; MAX_WHEELS],
            hubs_7356: [
                Vec3::new(-1.0, 2.0, 0.6),
                Vec3::new(1.0, 2.0, 0.6),
                Vec3::new(-1.0, -2.0, 0.6),
                Vec3::new(1.0, -2.0, 0.6),
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
            ],
        };
        let mut st = WheelsFindGroundState {
            mean_normal_196: Vec3::ZERO,
            ground_normal_208: Vec3::ZERO,
            mean_grip_9904: 0.0,
            max_comp_3640: 0.0,
            axle_flat_all_2232: 0,
            axle_flat_2236: [0; 4],
            flags_6580: [0; 7],
            airborne_6564: [0; MAX_WHEELS],
            wheel_hubs_100: [Vec3::ZERO; MAX_WHEELS],
            body_contacts_6212: [Vec3::ZERO; MAX_WHEELS],
            wheel_comp_3608: [0.0; MAX_WHEELS],
            spring_3544: [0.0; MAX_WHEELS],
            normal_load_3360: [0.0; MAX_WHEELS],
            wheel_touching: [0; MAX_WHEELS],
            wheel_points: [Vec3::ZERO; MAX_WHEELS],
            wheel_normals: [Vec3::AXIS_Z; MAX_WHEELS],
            wheel_water: [false; MAX_WHEELS],
            water_ran: false,
            water_out: BodyInWaterOutput {
                buoyancy: Vec3::ZERO,
                vel_damp: Vec3::ZERO,
                spin_damp: Vec3::ZERO,
                depth_abs: 0.0,
                in_water: false,
                set_deep_cab: false,
            },
        };

        let mut host = MockWheelsHost {
            replace_on: None,
            miss_wheel: None,
        };
        assert!(wheels_find_ground(&inp, &mut st, &mut host));
        assert!(st.water_ran);
        assert_eq!(st.axle_flat_all_2232, 1);
        assert_eq!(st.flags_6580[0], 0);
        assert!((st.mean_grip_9904 - 0.8).abs() < 1e-5);
        assert!((st.ground_normal_208.z - 1.0).abs() < 1e-5);

        // Mid-loop i15444 on wheel 2 returns false, preserving wheel 0..1 updates
        let mut host_rep = MockWheelsHost {
            replace_on: Some(2),
            miss_wheel: None,
        };
        assert!(!wheels_find_ground(&inp, &mut st, &mut host_rep));
        assert!(!st.water_ran);
        assert!((st.mean_grip_9904 - 1.6).abs() < 1e-5);
    }

    struct MockPlaceHost {
        probes: usize,
        copies: usize,
        ret_code: i32,
    }
    impl PlaceOnGroundHost for MockPlaceHost {
        fn find_wheel_ground(&mut self, _wheel_idx: usize, pos: Vec3) -> PlaceWheelProbeResult {
            self.probes += 1;
            PlaceWheelProbeResult {
                ret: self.ret_code,
                touching: u16::from(self.ret_code == 1),
                contact_point: Vec3::new(pos.x, pos.y, 0.0),
                contact_normal: Vec3::AXIS_Z,
                surface_grip_9840: 0.9,
            }
        }
        fn copy_wheel_contact(&mut self, _dst_idx: usize, _src_idx: usize, _proj: Vec3) {
            self.copies += 1;
        }
    }

    #[test]
    fn car_place_on_ground_projection_r2_and_three_wheel_special() {
        let mut inp = CarPlaceOnGroundInput {
            wheel_count: 4,
            car_type_2252: 5,
            special_type_lo_6ce33c: 10,
            special_type_hi_6ce340: 20,
            axle_flat_0_2236: 1,
            axle_flat_2_2244: 1,
            fwd_speed_3528: 1.0,
            mass_9792: 4000.0,
            axle_tol_1_8040: 0.5,
            axle_tol_3_8048: 0.5,
            axle_tol_scale_6749f0: 1.0,
            axis_z: Vec3::AXIS_Z,
            frame: Mat3x4::IDENTITY,
            spring_len_7028: [0.4; MAX_WHEELS],
            spring_max_8092: [0.5; MAX_WHEELS],
            hubs_7356: [
                Vec3::new(-1.0, 2.0, 0.6),
                Vec3::new(1.0, 2.0, 0.6),
                Vec3::new(-1.0, -2.0, 0.6),
                Vec3::new(1.0, -2.0, 0.6),
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
            ],
        };
        let mut st = CarPlaceOnGroundState {
            mean_normal_196: Vec3::ZERO,
            ground_normal_208: Vec3::ZERO,
            mean_point_8724: Vec3::ZERO,
            mean_grip_9904: 0.0,
            max_comp_3640: 0.0,
            axle_flat_all_2232: 0,
            axle_flat_1_2240: 0,
            axle_flat_3_2248: 0,
            flags_6580: [0; 7],
            airborne_6564: [0; MAX_WHEELS],
            wheel_hubs_100: [Vec3::ZERO; MAX_WHEELS],
            body_contacts_6212: [Vec3::ZERO; MAX_WHEELS],
            wheel_comp_3608: [0.0; MAX_WHEELS],
            spring_3544: [0.0; MAX_WHEELS],
            normal_load_3360: [0.0; MAX_WHEELS],
            surface_grip_9840: [0.5; MAX_WHEELS],
            wheel_touching: [0; MAX_WHEELS],
            wheel_points: [Vec3::ZERO; MAX_WHEELS],
            wheel_normals: [Vec3::AXIS_Z; MAX_WHEELS],
        };
        let mut host = MockPlaceHost {
            probes: 0,
            copies: 0,
            ret_code: 1,
        };
        car_place_on_ground(&inp, &mut st, &mut host);
        assert_eq!(host.probes, 2); // 2 front extreme hubs probed
        assert_eq!(host.copies, 2); // 2 rear wheels projected from front plane
        assert_eq!(st.axle_flat_all_2232, 1);
        assert_eq!(st.flags_6580[0], 0);
        assert!((st.normal_load_3360[0] - 9800.0).abs() < 1e-2);

        // R[i] == 2 skips gp_take_hub but enters if (R[i]) branch
        let mut host_r2 = MockPlaceHost {
            probes: 0,
            copies: 0,
            ret_code: 2,
        };
        st.wheel_hubs_100[0] = Vec3::new(7.0, 8.0, 9.0);
        car_place_on_ground(&inp, &mut st, &mut host_r2);
        assert_eq!(st.wheel_hubs_100[0], Vec3::new(7.0, 8.0, 9.0));

        // 3-wheel special car_type branch
        inp.wheel_count = 3;
        inp.car_type_2252 = 12;
        let mut host_3w = MockPlaceHost {
            probes: 0,
            copies: 0,
            ret_code: 0,
        };
        car_place_on_ground(&inp, &mut st, &mut host_3w);
        assert_eq!(st.flags_6580[1], 1);
        assert_eq!(st.flags_6580[3], 1);
    }

    #[test]
    fn ground_placement_preserves_normalize_in_place_on_near_zero_and_tilted_normals() {
        struct TinyNormalHost(Vec3);
        impl WheelsGroundHost for TinyNormalHost {
            fn find_wheel_ground(&mut self, _idx: usize, pos: Vec3) -> WheelGroundProbeResult {
                WheelGroundProbeResult {
                    ret: 1,
                    replaced_15444: false,
                    touching: 1,
                    is_water_contact: false,
                    contact_point: Vec3::new(pos.x, pos.y, 0.0),
                    contact_normal: self.0,
                    shake_3644: 0.0,
                    surface_grip_9840: 0.7,
                }
            }
        }
        impl PlaceOnGroundHost for TinyNormalHost {
            fn find_wheel_ground(&mut self, _idx: usize, pos: Vec3) -> PlaceWheelProbeResult {
                PlaceWheelProbeResult {
                    ret: 1,
                    touching: 1,
                    contact_point: Vec3::new(pos.x, pos.y, 0.0),
                    contact_normal: self.0,
                    surface_grip_9840: 0.7,
                }
            }
            fn copy_wheel_contact(&mut self, _dst: usize, _src: usize, _projected_point: Vec3) {}
        }

        let tiny = Vec3::new(1.0e-7, 2.0e-7, 3.0e-7);
        let tilted = Vec3::new(0.3, 0.4, 0.866_025_4);
        let mut expected_tilted = tilted.scale(4.0);
        expected_tilted.normalize_in_place();

        let wg_inp = WheelsFindGroundInput {
            wheel_count: 4,
            is_player_cab: false,
            mass_9792: 2000.0,
            wheel_radius_7024: 0.5,
            speed_3520: 0.0,
            damp_vel_3320: 0.5,
            damp_spin_3324: 0.25,
            gravity_scale_674414: 0.75,
            axle_tol_scale_6749f0: 0.1,
            axle_tols_8036: [1.0; 4],
            mat16: Mat3x4::translation(Vec3::new(0.0, 0.0, 0.1)),
            mat2304: Mat3x4::translation(Vec3::new(0.0, 0.0, -0.1)),
            axis_z: Vec3::AXIS_Z,
            vel_64: Vec3::ZERO,
            omega_88: Vec3::ZERO,
            spring_len_7028: [0.4; MAX_WHEELS],
            spring_max_8092: [0.5; MAX_WHEELS],
            hubs_7356: [Vec3::new(0.0, 0.0, 0.6); MAX_WHEELS],
        };
        let mut wg_st = WheelsFindGroundState {
            mean_normal_196: Vec3::ZERO,
            ground_normal_208: Vec3::ZERO,
            mean_grip_9904: 0.0,
            max_comp_3640: 0.0,
            axle_flat_all_2232: 0,
            axle_flat_2236: [0; 4],
            flags_6580: [0; 7],
            airborne_6564: [0; MAX_WHEELS],
            wheel_hubs_100: [Vec3::ZERO; MAX_WHEELS],
            body_contacts_6212: [Vec3::ZERO; MAX_WHEELS],
            wheel_comp_3608: [0.0; MAX_WHEELS],
            spring_3544: [0.0; MAX_WHEELS],
            normal_load_3360: [0.0; MAX_WHEELS],
            wheel_touching: [0; MAX_WHEELS],
            wheel_points: [Vec3::ZERO; MAX_WHEELS],
            wheel_normals: [Vec3::AXIS_Z; MAX_WHEELS],
            wheel_water: [false; MAX_WHEELS],
            water_ran: false,
            water_out: BodyInWaterOutput {
                buoyancy: Vec3::ZERO,
                vel_damp: Vec3::ZERO,
                spin_damp: Vec3::ZERO,
                depth_abs: 0.0,
                in_water: false,
                set_deep_cab: false,
            },
        };

        // Vec3_NormalizeThis leaves vectors shorter than 1e-5 unchanged (unlike .normalized()).
        assert!(wheels_find_ground(
            &wg_inp,
            &mut wg_st,
            &mut TinyNormalHost(tiny)
        ));
        assert_ne!(wg_st.mean_normal_196, Vec3::ZERO);
        assert!(wheels_find_ground(
            &wg_inp,
            &mut wg_st,
            &mut TinyNormalHost(tilted)
        ));
        assert_eq!(
            wg_st.mean_normal_196.x.to_bits(),
            expected_tilted.x.to_bits()
        );
        assert_eq!(
            wg_st.mean_normal_196.y.to_bits(),
            expected_tilted.y.to_bits()
        );
        assert_eq!(
            wg_st.mean_normal_196.z.to_bits(),
            expected_tilted.z.to_bits()
        );

        let pg_inp = CarPlaceOnGroundInput {
            frame: Mat3x4::translation(Vec3::new(0.0, 0.0, 0.1)),
            wheel_count: 4,
            car_type_2252: 0,
            special_type_lo_6ce33c: 10,
            special_type_hi_6ce340: 20,
            axle_flat_0_2236: 1,
            axle_flat_2_2244: 1,
            fwd_speed_3528: 0.0,
            mass_9792: 2000.0,
            axle_tol_1_8040: 1.0,
            axle_tol_3_8048: 1.0,
            axle_tol_scale_6749f0: 0.1,
            axis_z: Vec3::AXIS_Z,
            spring_len_7028: [0.4; MAX_WHEELS],
            spring_max_8092: [0.5; MAX_WHEELS],
            hubs_7356: [
                Vec3::new(-1.0, 1.5, 0.6),
                Vec3::new(1.0, 1.5, 0.6),
                Vec3::new(-1.0, -1.5, 0.6),
                Vec3::new(1.0, -1.5, 0.6),
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
            ],
        };
        let mut pg_st = CarPlaceOnGroundState {
            mean_normal_196: Vec3::ZERO,
            ground_normal_208: Vec3::ZERO,
            mean_point_8724: Vec3::ZERO,
            mean_grip_9904: 0.0,
            max_comp_3640: 0.0,
            axle_flat_all_2232: 0,
            axle_flat_1_2240: 0,
            axle_flat_3_2248: 0,
            flags_6580: [0; 7],
            airborne_6564: [0; MAX_WHEELS],
            wheel_hubs_100: [Vec3::ZERO; MAX_WHEELS],
            body_contacts_6212: [Vec3::ZERO; MAX_WHEELS],
            wheel_comp_3608: [0.0; MAX_WHEELS],
            spring_3544: [0.0; MAX_WHEELS],
            normal_load_3360: [0.0; MAX_WHEELS],
            surface_grip_9840: [0.5; MAX_WHEELS],
            wheel_touching: [0; MAX_WHEELS],
            wheel_points: [Vec3::ZERO; MAX_WHEELS],
            wheel_normals: [Vec3::AXIS_Z; MAX_WHEELS],
        };
        car_place_on_ground(&pg_inp, &mut pg_st, &mut TinyNormalHost(tiny));
        assert_ne!(pg_st.mean_normal_196, Vec3::ZERO);
        car_place_on_ground(&pg_inp, &mut pg_st, &mut TinyNormalHost(tilted));
        assert_eq!(
            pg_st.mean_normal_196.x.to_bits(),
            expected_tilted.x.to_bits()
        );
        assert_eq!(
            pg_st.mean_normal_196.y.to_bits(),
            expected_tilted.y.to_bits()
        );
        assert_eq!(
            pg_st.mean_normal_196.z.to_bits(),
            expected_tilted.z.to_bits()
        );
    }
}
