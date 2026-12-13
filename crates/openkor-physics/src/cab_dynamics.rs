//! Pure-Rust cab sway, felt gravity, cab camera eye frame, and view sway dynamics.
//!
//! 1:1 original parity for `Cab_Sway`, `Cab_FeltGravity`,
//! `Cab_EyeFrame`, `CabView_Update`, and `Cab_ViewSway` from `src/truck/vehicle.cpp`.

use openkor_math::{Mat3x4, Vec3, safe_sqrt};

use crate::{gt_or_unordered, le_or_unordered};

// ---------------------------------------------------------------------------
// Cab_Sway constants (src/truck/vehicle.cpp:15084-15110)
// ---------------------------------------------------------------------------

const CS_64F3B8: f32 = f32::from_bits(0x3ba3_d70a); // 0.005
const CS_64F3A4: f32 = f32::from_bits(0x3db2_b8c2);
const CS_64F3A0: f32 = f32::from_bits(0xbdb2_b8c2);
const CS_SIDE_POS: f32 = f32::from_bits(1026734274);
const CS_SIDE_NEG: f32 = f32::from_bits(3174217922);
const CS_64C250: f32 = f32::from_bits(0x3f80_0000); // 1.0
const CS_64C264: f32 = 0.0;
const CS_64C338: f32 = f32::from_bits(0x3e99_999a); // 0.3
const CS_64DA78: f32 = f32::from_bits(0xbe99_999a); // -0.3
const CS_64D2F8: f32 = f32::from_bits(0x4040_0000); // 3.0
const CS_64C904: f32 = f32::from_bits(0x3eaa_aaab); // 1/3
const CS_64C408: f32 = f32::from_bits(0x4080_0000); // 4.0
const CS_64D694: f32 = f32::from_bits(0xc080_0000); // -4.0

const CS_64B780: f64 = f64::from_bits(0x4024_0000_0000_0000); // 10.0
const CS_64B898: f64 = f64::from_bits(0x3fe9_9999_9999_999a); // 0.8
const CS_64B670: f64 = f64::from_bits(0x3ff0_0000_0000_0000); // 1.0
const CS_64B6D0: f64 = f64::from_bits(0x4014_0000_0000_0000); // 5.0
const CS_64B5B8: f64 = f64::from_bits(0x3fb9_9999_9999_999a); // 0.1
const CS_64C958: f64 = f64::from_bits(0x3fec_cccc_cccc_cccd); // 0.9
const CS_64D0F0: f64 = f64::from_bits(0x3fd3_3333_3333_3333); // 0.3
const CS_64F3B0: f64 = f64::from_bits(0x3fa6_5718_4000_0000);
const CS_64F3A8: f64 = f64::from_bits(0x3fb6_5718_4000_0000);
const CS_64B7A8: f64 = f64::from_bits(0x3fe6_6666_6666_6666); // 0.7
const CS_64DD78: f64 = f64::from_bits(0xbfd3_3333_3333_3333); // -0.3
const CS_64B840: f64 = f64::from_bits(0x3fc9_9999_9999_999a); // 0.2
const CS_64F398: f64 = f64::from_bits(0xbfc9_9999_9999_999a); // -0.2
const CS_64F390: f64 = f64::from_bits(0x3fb6_45a1_cac0_8312); // 0.087
const CS_64F388: f64 = f64::from_bits(0xbfb6_45a1_cac0_8312); // -0.087
const CS_TILT_X_POS: f32 = f32::from_bits(1045220557);
const CS_TILT_X_NEG: f32 = f32::from_bits(3192704205);
const CS_TILT_Y_POS: f32 = f32::from_bits(1035087118);
const CS_TILT_Y_NEG: f32 = f32::from_bits(3182570766);

// ---------------------------------------------------------------------------
// Cab_EyeFrame constants (src/truck/vehicle.cpp:15222-15285)
// ---------------------------------------------------------------------------

const CE_64D680: f32 = f32::from_bits(0xbe80_0000); // -0.25
const CE_64D688: f64 = f64::from_bits(0x3ff9_21fb_5444_2d18); // pi/2
const CE_TURN_M1: f32 = f32::from_bits(3208357990);
const CE_TURN_M2: f32 = f32::from_bits(3217625051);
const CE_TURN_P1: f32 = f32::from_bits(1057360530);
const CE_TURN_P2: f32 = f32::from_bits(1070141403);

// ---------------------------------------------------------------------------
// CabView_Update constants (src/truck/vehicle.cpp:4678-4701)
// ---------------------------------------------------------------------------

const CV_64F380: f32 = f32::from_bits(0xc2b4_0000); // -90.0
const CV_64B6D0: f64 = f64::from_bits(0x4014_0000_0000_0000); // 5.0
const CV_64F378: f64 = f64::from_bits(0x402a_0000_0000_0000); // 13.0
const CV_64F370: f64 = f64::from_bits(0x4030_0000_0000_0000); // 16.0
const CV_64B6F0: f64 = f64::from_bits(0x4034_0000_0000_0000); // 20.0
const CV_64ED90: f64 = f64::from_bits(0x4039_0000_0000_0000); // 25.0
const CV_64F368: f64 = f64::from_bits(0x403f_0000_0000_0000); // 31.0
const CV_64F360: f64 = f64::from_bits(0x4043_0000_0000_0000); // 38.0
const CV_64F358: f64 = f64::from_bits(0x4047_0000_0000_0000); // 46.0
const CV_64F350: f64 = f64::from_bits(0x404b_8000_0000_0000); // 55.0
const CV_64F348: f64 = f64::from_bits(0x4050_4000_0000_0000); // 65.0
const CV_64F340: f64 = f64::from_bits(0x4053_0000_0000_0000); // 76.0
const CV_64C2F8: f32 = f32::from_bits(0x42c8_0000); // 100.0
const CV_64D980: f32 = f32::from_bits(0xc2c8_0000); // -100.0
const CV_64F338: f32 = f32::from_bits(0x428c_0000); // 70.0
const CV_64C664: f32 = f32::from_bits(0x41f0_0000); // 30.0
const CV_64C32C: f32 = f32::from_bits(0x41a0_0000); // 20.0
const CV_64F330: f64 = f64::from_bits(0x3f10_624d_d2f1_a9fc); // 1/16384-ish (6.25e-5)
const CV_64F328: f64 = f64::from_bits(0x3f39_9999_9999_999a); // 0.0004
const CV_64F320: f64 = f64::from_bits(0x3f49_9999_9999_999a); // 0.0008
const CV_64F31C: f32 = f32::from_bits(0xc1f0_0000); // -30.0
const CV_64F318: f32 = f32::from_bits(0xc28c_0000); // -70.0
const CV_64C258: f32 = f32::from_bits(0x3f00_0000); // 0.5
const CV_64B670: f64 = f64::from_bits(0x3ff0_0000_0000_0000); // 1.0
const SL_64B5A0: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b); // 0.01

// ---------------------------------------------------------------------------
// Cab_ViewSway constants (src/truck/vehicle.cpp:7905-7924)
// ---------------------------------------------------------------------------

const CW_64D688: f64 = f64::from_bits(0x3ff9_21fb_5444_2d18); // pi/2
const CW_64D6B8: f64 = f64::from_bits(0x4023_9999_9999_999a); // 9.8
const CW_64D6B0: f64 = f64::from_bits(0x3fae_b851_e000_0000); // 0.06
const CW_64C260: f32 = f32::from_bits(0x3e4c_cccd); // 0.2
const CW_64D6AC: f32 = f32::from_bits(0xbe4c_cccd); // -0.2
const CW_64D6A8: f32 = f32::from_bits(0x3d75_c28f); // 0.06
const CW_64B898: f64 = f64::from_bits(0x3fe9_9999_9999_999a); // 0.8
const CW_64B6A8: f64 = f64::from_bits(0xbfe9_9999_9999_999a); // -0.8
const CW_64B6E0: f64 = f64::from_bits(0x3fe0_0000_0000_0000); // 0.5
const CW_64B6B8: f64 = f64::from_bits(0xbfe0_0000_0000_0000); // -0.5
const CW_64D6A4: f32 = f32::from_bits(0x3e86_0a92);
const CW_64D6A0: f32 = f32::from_bits(0xbe86_0a92);
const CW_64D698: f64 = f64::from_bits(0x3fb4_7ae1_47ae_147b);
const CW_64D670: f32 = f32::from_bits(0xbe06_0a92);
const CW_64D698_BITS: f32 = f32::from_bits(1034147594);
const CW_64C408: f32 = f32::from_bits(0x4080_0000); // 4.0
const CW_64D694: f32 = f32::from_bits(0xc080_0000); // -4.0
const CW_64C304: f32 = f32::from_bits(0x3dcc_cccd); // 0.1
const CW_64D690: f32 = f32::from_bits(0xbdcc_cccd); // -0.1

#[inline]
fn cv_clamp(mut v: i32, lim: i32) -> i32 {
    if v < -lim {
        v = -lim;
    }
    if v > lim {
        v = lim;
    }
    v
}

// ---------------------------------------------------------------------------
// Cab_Sway
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default)]
pub struct CabSwayInput {
    pub has_cab: bool,
    pub pull_fwd_13228: f32,
    pub pull_side_13232: f32,
    pub frame_dt: f64,
    pub speed_13100: f32,
    pub speed_signed_13104: f32,
    pub hang_flag_10092: i32,
    pub hang_state_16204: i32,
    pub cam_lean_x_5084: f32,
    pub cam_lean_y_5088: f32,
    pub wheel_arms_13252: [[f32; 3]; 4],
    pub wheel_loads_15248: [f32; 4],
    pub gravity: [f32; 3],
    pub prev_bounce_h_1616: f32,
    pub prev_offset_1620: [f32; 3],
}

#[derive(Debug, Clone, Copy)]
pub struct CabSwayOutput {
    pub cam_lean_x_5084: f32,
    pub cam_lean_y_5088: f32,
    pub bounce_h_1616: f32,
    pub offset_1620: [f32; 3],
    pub cab_mat_1520: Mat3x4,
}

/// Computes cab view sway lean, bounce height, offset easing, and 3x4 cab matrix
/// (`Cab_Sway`).
#[must_use]
pub fn cab_sway(inp: &CabSwayInput) -> CabSwayOutput {
    if !inp.has_cab {
        return CabSwayOutput {
            cam_lean_x_5084: inp.cam_lean_x_5084,
            cam_lean_y_5088: inp.cam_lean_y_5088,
            bounce_h_1616: inp.prev_bounce_h_1616,
            offset_1620: inp.prev_offset_1620,
            cab_mat_1520: Mat3x4::IDENTITY,
        };
    }

    let mut side = (f64::from(inp.pull_side_13232) * f64::from(CS_64F3B8)) as f32;
    let fwd = (f64::from(inp.pull_fwd_13228) * f64::from(CS_64F3B8)) as f32;
    let ex = inp.frame_dt * CS_64B780;
    let k = CS_64B898.powf(ex) as f32;
    let a = f64::from(inp.speed_13100).abs();
    let kb = ((CS_64B670 - a / (a + CS_64B6D0)) * CS_64B5B8 + CS_64C958).powf(ex) as f32;

    let mut y: f64;
    if inp.hang_flag_10092 != 0 || inp.hang_state_16204 == 1 {
        side = (f64::from(side) * CS_64D0F0) as f32;
        y = f64::from(fwd) * CS_64D0F0;
    } else {
        y = f64::from(fwd);
    }
    if gt_or_unordered(f64::from(side).abs(), CS_64F3B0) {
        side = if side > CS_64C264 {
            CS_SIDE_POS
        } else {
            CS_SIDE_NEG
        };
    }
    if gt_or_unordered(y.abs(), CS_64F3A8) {
        y = if y > f64::from(CS_64C264) {
            f64::from(CS_64F3A4)
        } else {
            f64::from(CS_64F3A0)
        };
    }

    let m = f64::from(CS_64C250) - f64::from(k);
    let cam_lean_x = (f64::from(k) * f64::from(inp.cam_lean_x_5084) + m * f64::from(side)) as f32;
    let cam_lean_y = (f64::from(k) * f64::from(inp.cam_lean_y_5088) + m * y) as f32;

    // : the wheels' arms turned by their loads
    let mut load = 0.0_f32;
    let mut tilt = Vec3::ZERO;
    let g = inp.gravity;
    for j in 0..4 {
        let p = inp.wheel_arms_13252[j];
        let w = inp.wheel_loads_15248[j];
        load += w;
        let c = Vec3::new(
            (f64::from(g[1]) * f64::from(p[2]) - f64::from(g[2]) * f64::from(p[1])) as f32,
            (f64::from(g[2]) * f64::from(p[0]) - f64::from(g[0]) * f64::from(p[2])) as f32,
            (f64::from(g[0]) * f64::from(p[1]) - f64::from(g[1]) * f64::from(p[0])) as f32,
        );
        let r = (CS_64B7A8
            / safe_sqrt(f64::from(p[0]) * f64::from(p[0]) + f64::from(p[1]) * f64::from(p[1])))
            as f32;
        let as_val = (f64::from(r) * f64::from(w)).asin();
        let scale = ((as_val + as_val) * f64::from(r)) as f32;
        let scaled = c.scale(scale);
        tilt += scaled;
    }

    let mut h = f64::from(load) * CS_64D0F0;
    if gt_or_unordered(h, CS_64D0F0) {
        h = f64::from(CS_64C338);
    }
    if h < CS_64DD78 {
        h = f64::from(CS_64DA78);
    }
    let c1 = f64::from(CS_64C250) - f64::from(kb);
    let kc = c1 as f32;
    let bounce_h = (c1 * h + f64::from(kb) * f64::from(inp.prev_bounce_h_1616)) as f32;

    if inp.speed_signed_13104 < CS_64D2F8 {
        let sc = (f64::from(inp.speed_signed_13104) * f64::from(CS_64C904)).abs() as f32;
        tilt = tilt.scale(sc);
    }
    if gt_or_unordered(f64::from(tilt.x), CS_64B840) {
        tilt.x = CS_TILT_X_POS;
    }
    if f64::from(tilt.x) < CS_64F398 {
        tilt.x = CS_TILT_X_NEG;
    }
    if gt_or_unordered(f64::from(tilt.y), CS_64F390) {
        tilt.y = CS_TILT_Y_POS;
    }
    if f64::from(tilt.y) < CS_64F388 {
        tilt.y = CS_TILT_Y_NEG;
    }

    // : the offset eased, then the frame
    let q0 = kc * tilt.x;
    let q1 = kc * tilt.y;
    let q2 = f64::from(kc) * f64::from(tilt.z);
    let r0 = f64::from(kb) * f64::from(inp.prev_offset_1620[0]);
    let r1 = kb * inp.prev_offset_1620[1];
    let r2 = kb * inp.prev_offset_1620[2];
    let off0 = (r0 + f64::from(q0)) as f32;
    let off1 = q1 + r1;
    let off2 = (q2 + f64::from(r2)) as f32;

    let big_x = (-f64::from(cam_lean_x) - f64::from(off0)) as f32;
    let big_yd = f64::from(cam_lean_y) - f64::from(off1);
    let big_y = big_yd as f32;

    let d = Vec3::new(
        (big_yd * f64::from(CS_64C408)) as f32,
        (f64::from(big_x) * f64::from(CS_64D694)) as f32,
        (f64::from(bounce_h)
            - (f64::from(big_y) * f64::from(big_y) + f64::from(big_x) * f64::from(big_x))
                * f64::from(CS_64C408)) as f32,
    );
    let t = Mat3x4::translation(d);
    let r1m = Mat3x4::rotation_y((f64::from(big_y) * CS_64B5B8) as f32);
    let r2m = Mat3x4::rotation_x(big_x);
    let mm = r2m * r1m;
    let cab_mat = mm * t;

    CabSwayOutput {
        cam_lean_x_5084: cam_lean_x,
        cam_lean_y_5088: cam_lean_y,
        bounce_h_1616: bounce_h,
        offset_1620: [off0, off1, off2],
        cab_mat_1520: cab_mat,
    }
}

// ---------------------------------------------------------------------------
// Cab_FeltGravity
// ---------------------------------------------------------------------------

/// Computes the down direction felt in the cab (`Cab_FeltGravity`).
#[must_use]
pub fn cab_felt_gravity(
    has_car_and_cab: bool,
    cab_active_13124: bool,
    cab_tilt_13228: [f32; 3],
    gravity: [f32; 3],
) -> [f32; 3] {
    if !has_car_and_cab {
        return gravity;
    }
    let (x, y, z) = if cab_active_13124 {
        let n = Vec3::new(cab_tilt_13228[0], cab_tilt_13228[1], cab_tilt_13228[2]).normalized();
        (-n.x, -n.y, -n.z)
    } else {
        (gravity[0], gravity[1], gravity[2])
    };
    [-x, -y, z]
}

// ---------------------------------------------------------------------------
// Cab_EyeFrame
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct CabEyeFrameInput {
    pub has_car: bool,
    pub free_view: bool,
    pub keep: bool,
    pub look_angle: f32,
    pub eye_height_1: f32,
    pub eye_height_2: f32,
    pub obj_float_200: f64,
    pub look_dir_1396: i32,
    pub gravity: [f32; 3],
    pub head_mat_472: Mat3x4,
    pub cab_mat_1520: Mat3x4,
}

/// Computes the cab camera's frame in the car (`Cab_EyeFrame`).
#[must_use]
pub fn cab_eye_frame(inp: &CabEyeFrameInput) -> Mat3x4 {
    if !inp.has_car {
        return Mat3x4::IDENTITY;
    }
    let b = if inp.free_view {
        let ang = -inp.look_angle;
        let tilt = if inp.keep {
            Mat3x4::IDENTITY
        } else {
            let c = if gt_or_unordered(f64::from(ang).abs(), CE_64D688) {
                0.0
            } else {
                f64::from(ang).cos()
            };
            Mat3x4::rotation_x((inp.obj_float_200 * c) as f32)
        };
        let h2 = f64::from(inp.eye_height_2);
        let d = Vec3::new(
            (h2 * f64::from(inp.gravity[0])) as f32,
            (h2 * f64::from(inp.gravity[1])) as f32,
            (h2 * f64::from(inp.gravity[2])) as f32,
        );
        let t = Mat3x4::translation(d);
        let a = tilt * Mat3x4::rotation_z(ang);
        a * t
    } else {
        let h = inp.eye_height_1;
        let pitch = (f64::from(h) * f64::from(CE_64D680)) as f32;
        let d = Vec3::new(
            (f64::from(inp.gravity[0]) * f64::from(h)) as f32,
            (f64::from(inp.gravity[1]) * f64::from(h)) as f32,
            (f64::from(inp.gravity[2]) * f64::from(h)) as f32,
        );
        let mut m = Mat3x4::translation(d);
        let turn = match inp.look_dir_1396 {
            -1 => Some(CE_TURN_M1),
            -2 => Some(CE_TURN_M2),
            1 => Some(CE_TURN_P1),
            2 => Some(CE_TURN_P2),
            _ => None,
        };
        if let Some(ang) = turn {
            m = Mat3x4::rotation_z(ang) * m;
        }
        let h1 = inp.head_mat_472 * Mat3x4::rotation_x(pitch);
        h1 * m
    };
    inp.cab_mat_1520 * b
}

// ---------------------------------------------------------------------------
// CabView_Update
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default)]
pub struct CabViewUpdateInput {
    pub has_car: bool,
    pub has_cab: bool,
    pub is_outside_view_1400: bool,
    pub prev_needle_1060: i32,
    pub car_speed_20960: f32,
    pub default_tilt_702650: [f32; 3],
    pub cab_tilt_13228: [f32; 3],
    pub wheel_loads_15248: [f32; 4],
    pub frame_dt: f32,
    pub eye_height_556650: f32,
    pub prev_sway_x_1376: i32,
    pub prev_sway_y_1380: i32,
    pub max_sway_x_1384: i32,
    pub max_sway_y_1388: i32,
    pub screen_w: i32,
    pub screen_h: i32,
    pub look_dir_1396: i32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CabViewUpdateOutput {
    pub needle_1060: i32,
    pub sway_x_1376: i32,
    pub sway_y_1380: i32,
    pub lean_x_1368: i32,
    pub lean_y_1372: i32,
}

/// Computes the speedometer needle frame, sway, shake, and lean (`CabView_Update`).
///
/// Calls `next_rand` twice (in `sway_x`, `sway_y` order) ONLY when `!is_outside_view_1400 && shake != 0`.
pub fn cab_view_update(
    inp: &CabViewUpdateInput,
    mut next_rand: impl FnMut() -> i32,
) -> CabViewUpdateOutput {
    let mut v = inp.default_tilt_702650;
    let mut shake: i32 = 0;
    let mut needle = inp.prev_needle_1060;

    if inp.has_car {
        let r = (f64::from(inp.car_speed_20960) * f64::from(CV_64F380)) as i32;
        let sg = if r < 0 { -1 } else { 1 };
        let a = f64::from(r).abs();
        needle = if le_or_unordered(a, CV_64B6D0) {
            r + 19
        } else if le_or_unordered(a, CV_64F378) {
            (r - 5 * sg) / 2 + 5 * sg + 19
        } else if le_or_unordered(a, CV_64F370) {
            10 * sg + 19
        } else if le_or_unordered(a, CV_64B6F0) {
            11 * sg + 19
        } else if le_or_unordered(a, CV_64ED90) {
            12 * sg + 19
        } else if le_or_unordered(a, CV_64F368) {
            13 * sg + 19
        } else if le_or_unordered(a, CV_64F360) {
            14 * sg + 19
        } else if le_or_unordered(a, CV_64F358) {
            15 * sg + 19
        } else if le_or_unordered(a, CV_64F350) {
            16 * sg + 19
        } else if le_or_unordered(a, CV_64F348) {
            17 * sg + 19
        } else if le_or_unordered(a, CV_64F340) {
            18 * sg + 19
        } else {
            19 * sg + 19
        };
        if inp.has_cab {
            v = inp.cab_tilt_13228;
            for &wl in &inp.wheel_loads_15248 {
                shake = (f64::from(wl) * f64::from(CV_64C2F8) + f64::from(shake)) as i32;
            }
        }
    }
    if needle < 0 {
        needle = 0;
    }
    if needle >= 39 {
        needle = 38;
    }

    if inp.is_outside_view_1400 {
        return CabViewUpdateOutput {
            needle_1060: needle,
            sway_x_1376: inp.prev_sway_x_1376,
            sway_y_1380: inp.prev_sway_y_1380,
            lean_x_1368: 0,
            lean_y_1372: 0,
        };
    }

    let az = f64::from(v[2]).abs();
    let mut ty = 0.0_f32;
    let mut tx = 0_i32;
    if az > SL_64B5A0 {
        tx = (f64::from(v[0] / v[2]) * f64::from(CV_64D980)) as i32;
        ty = (f64::from(v[1] / v[2]) * f64::from(CV_64F338)) as f32;
    }

    let f = f64::from(inp.eye_height_556650) * f64::from(CV_64C664) + f64::from(ty);
    let cy = inp.prev_sway_y_1380;
    let ny = if f64::from(cy).abs() > f.abs() {
        ((f64::from(cy) + f) * f64::from(CV_64C258)) as i32
    } else {
        f as i32
    };

    let lim = (f64::from(inp.frame_dt) * f64::from(CV_64C32C)) as i32;
    let dx = cv_clamp(tx - inp.prev_sway_x_1376, lim);
    let dy = cv_clamp(ny - cy, lim);
    let mut sway_x = inp.prev_sway_x_1376 + dx;
    let mut sway_y = cy + dy;

    if shake != 0 {
        let k = f64::from(shake);
        let r1 = f64::from(next_rand());
        sway_x = ((CV_64B670 - r1 * CV_64F330) * f64::from(inp.screen_w) * k * CV_64F328
            + f64::from(sway_x)) as i32;
        let r2 = f64::from(next_rand());
        sway_y = ((CV_64B670 - r2 * CV_64F330) * f64::from(inp.screen_h) * k * CV_64F320
            + f64::from(sway_y)) as i32;
    }
    sway_x = cv_clamp(sway_x, inp.max_sway_x_1384);
    sway_y = cv_clamp(sway_y, inp.max_sway_y_1388);

    let mut lx = tx;
    let mut ly = ny;
    if inp.look_dir_1396 < 0 {
        lx = 0;
        ly = 0;
        if az > SL_64B5A0 {
            lx = (f64::from(inp.cab_tilt_13228[1] / v[2]) * f64::from(CV_64C664)) as i32;
            ly = (f64::from(inp.cab_tilt_13228[0] / v[2]) * f64::from(CV_64F338)) as i32;
        }
    } else if inp.look_dir_1396 > 0 {
        lx = 0;
        ly = 0;
        if az > SL_64B5A0 {
            lx = (f64::from(inp.cab_tilt_13228[1] / v[2]) * f64::from(CV_64F31C)) as i32;
            ly = (f64::from(inp.cab_tilt_13228[0] / v[2]) * f64::from(CV_64F318)) as i32;
        }
    }

    let lean_x = cv_clamp(lx, inp.max_sway_x_1384);
    let lean_y = cv_clamp(ly, inp.max_sway_y_1388);

    CabViewUpdateOutput {
        needle_1060: needle,
        sway_x_1376: sway_x,
        sway_y_1380: sway_y,
        lean_x_1368: lean_x,
        lean_y_1372: lean_y,
    }
}

// ---------------------------------------------------------------------------
// Cab_ViewSway helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct CabViewSwayBounceInput {
    pub has_cab: bool,
    pub rule_mat: Mat3x4,
    pub cab_tilt_10720: f32,
    pub cab_pull_13228: [f32; 3],
    pub body_mat_692: Mat3x4,
    pub cab_vel_10868: [f32; 3],
    pub eye_offset_556: [f32; 3],
}

#[derive(Debug, Clone, Copy)]
pub struct CabViewSwayBounceOutput {
    pub seat_mat: Mat3x4,
    pub bounce_xf: f32,
    pub roll_yf: f32,
}

/// Computes the seat matrix rotation and bounce/roll filter inputs (`Cab_ViewSway` part 1).
#[must_use]
pub fn cab_view_sway_bounce(inp: &CabViewSwayBounceInput) -> CabViewSwayBounceOutput {
    let mut seat_mat = inp.rule_mat;
    if !inp.has_cab {
        return CabViewSwayBounceOutput {
            seat_mat,
            bounce_xf: 0.0,
            roll_yf: 0.0,
        };
    }

    let rz = Mat3x4::rotation_z((f64::from(inp.cab_tilt_10720) * CW_64D688) as f32);
    seat_mat = rz * seat_mat;

    let p = inp.cab_pull_13228;
    let r = &inp.body_mat_692.m;
    let l = Vec3::new(
        inp.cab_vel_10868[0],
        inp.cab_vel_10868[1],
        inp.cab_vel_10868[2],
    )
    .length();
    let d = inp.eye_offset_556;
    let a = (f64::from(r[1]) * f64::from(d[0])
        + f64::from(r[7]) * f64::from(d[2])
        + f64::from(r[4]) * f64::from(d[1])
        + f64::from(r[10])) as f32;
    let b = (f64::from(r[2]) * f64::from(d[0])
        + f64::from(r[8]) * f64::from(d[2])
        + f64::from(r[5]) * f64::from(d[1])
        + f64::from(r[11])) as f32;
    let a_l = (f64::from(a) * l) as f32;

    let x = ((l * f64::from(b) + f64::from(p[2])) + CW_64D6B8) * CW_64D6B0;
    let xf = ((x * x.abs()) as f32).clamp(CW_64D6AC, CW_64C260);

    let y = (f64::from(a_l) + f64::from(p[1])) * f64::from(CW_64D6A8) * CW_64B898;
    let yf = ((y * y.abs()) as f32).clamp(CW_64D6AC, CW_64C260);

    CabViewSwayBounceOutput {
        seat_mat,
        bounce_xf: xf,
        roll_yf: yf,
    }
}

/// Applies filtered bounce/roll values to camera matrix `C` (`Cab_ViewSway` filter apply).
#[must_use]
pub fn cab_view_sway_apply_filters(mut cam_c: Mat3x4, f1: f64, mut f2: f64) -> Mat3x4 {
    cam_c.m[11] = (f64::from(cam_c.m[11]) + f1) as f32;
    if f2 > f64::from(CW_64C260) {
        f2 = f64::from(CW_64C260);
    } else if f2 < f64::from(CW_64D6AC) {
        f2 = f64::from(CW_64D6AC);
    }
    cam_c.m[10] = (f64::from(cam_c.m[10]) + f2) as f32;
    cam_c
}

/// Computes pitch/roll lean angles `(p1, p2)` for the `0x100` cab-sway option (`Cab_ViewSway` part 2a).
#[must_use]
pub fn cab_view_sway_lean_angles(look_angle: f32, mat3336_m2: f32, mat3336_m5: f32) -> (f32, f32) {
    let c = f64::from(look_angle).cos().abs() as f32;

    let v = mat3336_m2;
    let k = if v > 0.0 {
        if f64::from(v) > CW_64B898 {
            f64::from(v)
        } else {
            0.8
        }
    } else if f64::from(v) >= CW_64B6A8 {
        -f64::from(v)
    } else {
        -0.8
    };
    let p1 =
        ((f64::from(v).asin() * f64::from(c) * k * CW_64B898) as f32).clamp(CW_64D6A0, CW_64D6A4);

    let v2 = mat3336_m5;
    let k2 = if v2 > 0.0 {
        if f64::from(v2) > CW_64B6E0 {
            f64::from(v2)
        } else {
            0.5
        }
    } else if f64::from(v2) >= CW_64B6B8 {
        -f64::from(v2)
    } else {
        0.5
    };
    let mut p2 = -(f64::from(v2).asin() * f64::from(c) * k2) as f32;

    if f64::from(p2) > CW_64D698 {
        p2 = CW_64D698_BITS;
    } else if p2 < CW_64D670 {
        p2 = CW_64D670;
    }

    (p1, p2)
}

/// Applies the `0x100` lean/shift transform `((RX * RY) * C) * T` (`Cab_ViewSway` part 2b).
#[must_use]
pub fn cab_view_sway_lean_apply(cam_c: Mat3x4, p2: f32, f3d: f64) -> Mat3x4 {
    let f3 = f3d as f32;
    let tx = ((f3d * f64::from(CW_64C408)) as f32).clamp(CW_64D690, CW_64C304);
    let ty = (f64::from(p2) * f64::from(CW_64D694)) as f32;
    let tz = (((f64::from(p2) * f64::from(p2) + f64::from(f3) * f64::from(f3))
        * f64::from(CW_64D694)) as f32)
        .clamp(CW_64D690, CW_64C304);
    let t = Mat3x4::translation(Vec3::new(tx, ty, tz));
    let ry = Mat3x4::rotation_y(f3);
    let rx = Mat3x4::rotation_x(p2);
    ((rx * ry) * cam_c) * t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cab_sway_without_cab_returns_identity_and_preserves_state() {
        let inp = CabSwayInput {
            has_cab: false,
            cam_lean_x_5084: 0.12,
            cam_lean_y_5088: -0.05,
            prev_bounce_h_1616: 0.03,
            prev_offset_1620: [0.1, 0.2, 0.3],
            ..CabSwayInput::default()
        };
        let out = cab_sway(&inp);
        assert_eq!(out.cab_mat_1520, Mat3x4::IDENTITY);
        assert_eq!(out.cam_lean_x_5084, 0.12);
        assert_eq!(out.cam_lean_y_5088, -0.05);
        assert_eq!(out.bounce_h_1616, 0.03);
        assert_eq!(out.offset_1620, [0.1, 0.2, 0.3]);
    }

    #[test]
    fn cab_sway_active_clamps_and_builds_finite_matrix() {
        let inp = CabSwayInput {
            has_cab: true,
            pull_fwd_13228: 50.0,
            pull_side_13232: -50.0,
            frame_dt: 0.05,
            speed_13100: 15.0,
            speed_signed_13104: 2.0,
            hang_flag_10092: 1,
            hang_state_16204: 0,
            cam_lean_x_5084: 0.0,
            cam_lean_y_5088: 0.0,
            wheel_arms_13252: [
                [-1.0, 2.0, -0.5],
                [1.0, 2.0, -0.5],
                [-1.0, -2.0, -0.5],
                [1.0, -2.0, -0.5],
            ],
            wheel_loads_15248: [0.4, 0.2, 0.5, 0.3],
            gravity: [0.0, 0.0, -1.0],
            prev_bounce_h_1616: 0.0,
            prev_offset_1620: [0.0, 0.0, 0.0],
        };
        let out = cab_sway(&inp);
        assert!(out.cam_lean_x_5084 < 0.0);
        assert!(out.cam_lean_y_5088 > 0.0);
        assert!(out.bounce_h_1616 > 0.0 && out.bounce_h_1616 <= 0.3);
        assert!(out.cab_mat_1520.m.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn cab_felt_gravity_branches() {
        let g = [0.25, -0.5, -1.0];
        assert_eq!(cab_felt_gravity(false, true, [1.0, 0.0, 0.0], g), g);
        assert_eq!(
            cab_felt_gravity(true, false, [1.0, 0.0, 0.0], g),
            [-0.25, 0.5, -1.0]
        );
        let active = cab_felt_gravity(true, true, [3.0, 4.0, 0.0], g);
        assert!((active[0] - 0.6).abs() < 1e-6);
        assert!((active[1] - 0.8).abs() < 1e-6);
        assert_eq!(active[2], 0.0);
    }

    #[test]
    fn cab_eye_frame_free_view_and_fixed_look() {
        let base = CabEyeFrameInput {
            has_car: true,
            free_view: true,
            keep: false,
            look_angle: 0.5,
            eye_height_1: 1.5,
            eye_height_2: 1.5,
            obj_float_200: 0.2,
            look_dir_1396: 0,
            gravity: [0.0, 0.0, -1.0],
            head_mat_472: Mat3x4::IDENTITY,
            cab_mat_1520: Mat3x4::IDENTITY,
        };
        let m_free = cab_eye_frame(&base);
        assert!(m_free.m.iter().all(|v| v.is_finite()));

        for look in [-2, -1, 0, 1, 2] {
            let mut f = base;
            f.free_view = false;
            f.look_dir_1396 = look;
            let m = cab_eye_frame(&f);
            assert!(m.m.iter().all(|v| v.is_finite()));
        }

        let mut no_car = base;
        no_car.has_car = false;
        assert_eq!(cab_eye_frame(&no_car), Mat3x4::IDENTITY);
    }

    #[test]
    fn cab_view_update_needle_bins_and_conditional_rng() {
        let mut rng_calls = 0;
        let inp = CabViewUpdateInput {
            has_car: true,
            has_cab: true,
            is_outside_view_1400: false,
            prev_needle_1060: 19,
            car_speed_20960: 0.0,
            default_tilt_702650: [0.0, 0.0, -1.0],
            cab_tilt_13228: [0.1, 0.2, -1.0],
            wheel_loads_15248: [0.0; 4],
            frame_dt: 0.05,
            eye_height_556650: 0.0,
            prev_sway_x_1376: 0,
            prev_sway_y_1380: 0,
            max_sway_x_1384: 40,
            max_sway_y_1388: 30,
            screen_w: 800,
            screen_h: 600,
            look_dir_1396: 0,
        };
        let out = cab_view_update(&inp, || {
            rng_calls += 1;
            12345
        });
        assert_eq!(out.needle_1060, 19);
        assert_eq!(rng_calls, 0, "shake == 0 must not consume rand()");

        let mut inp_shake = inp;
        inp_shake.wheel_loads_15248 = [0.1, 0.0, 0.0, 0.0];
        inp_shake.car_speed_20960 = -1.0; // r = 90 -> bin 19*1+19 = 38
        let out_shake = cab_view_update(&inp_shake, || {
            rng_calls += 1;
            16384
        });
        assert_eq!(out_shake.needle_1060, 38);
        assert_eq!(rng_calls, 2, "shake != 0 must consume rand() exactly twice");

        let mut inp_outside = inp_shake;
        inp_outside.is_outside_view_1400 = true;
        let out_outside = cab_view_update(&inp_outside, || {
            rng_calls += 1;
            0
        });
        assert_eq!(out_outside.needle_1060, 38);
        assert_eq!(rng_calls, 2, "outside view must return early without RNG");
    }

    #[test]
    fn cab_view_sway_bounce_and_lean_clamps() {
        let b = cab_view_sway_bounce(&CabViewSwayBounceInput {
            has_cab: true,
            rule_mat: Mat3x4::IDENTITY,
            cab_tilt_10720: 0.25,
            cab_pull_13228: [0.0, 5.0, -9.8],
            body_mat_692: Mat3x4::IDENTITY,
            cab_vel_10868: [10.0, 0.0, 0.0],
            eye_offset_556: [0.0, 0.5, 1.0],
        });
        assert!((-0.2..=0.2).contains(&b.bounce_xf));
        assert!((-0.2..=0.2).contains(&b.roll_yf));

        let c = cab_view_sway_apply_filters(Mat3x4::IDENTITY, 0.05, 0.9);
        assert!((c.m[11] - 0.05).abs() < 1e-6);
        assert!((c.m[10] - 0.2).abs() < 1e-6);

        let (p1, p2) = cab_view_sway_lean_angles(0.0, 0.9, -0.7);
        assert!((-0.3..=0.3).contains(&p1));
        assert!((-0.2..=0.2).contains(&p2));
        let leaned = cab_view_sway_lean_apply(c, p2, f64::from(p1));
        assert!(leaned.m.iter().all(|v| v.is_finite()));
    }
}
