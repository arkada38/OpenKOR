//! Pure-Rust scenery domain logic and world-coupled vehicle geometry helpers
//! (migrated from `src/truck/scenery.cpp` and `src/truck/vehicle_setup.cpp`).

use openkor_formats::wire::WireCodec;
use openkor_formats::wire::truck::SceneryCarRes156;
use openkor_math::{Mat3x4, Vec3};

use crate::catalog::car_type_number;
use crate::startup::{copy_c_field_31, table360_at, vec3_div_scalar};
use crate::world_math::{angle_f2pi, line_project, vec3_plane_hit_t};
use crate::{arr3, ge_or_unordered, gt_or_unordered, v3};

/// Number of collision model variants per car model row (`CarCollisionRow::models[5]`).
pub const COLLISION_SLOT_COUNT: usize = 5;

/// Number of key-binding action slots in `KeyProfile` / `ScyKeyPreset`.
pub const KEY_PRESET_FLAG_COUNT: usize = 47;

/// Number of key-preset axes in `ScyKeyPreset`.
pub const KEY_PRESET_AXIS_COUNT: usize = 10;

/// Maximum wheels handled in `wheel_contact_aggregate` and `car_check_damage`.
pub const MAX_VEHICLE_WHEELS: usize = 8;

// ---------------------------------------------------------------------------
// Car collision part slot refcount state machine (`Slot_Construct`, `CarPart_Select`, `Part_Release`)

/// Pure state for one row of 5 collision model slots (Wave-3 seam for `CarCollisionRow`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CarCollisionSlotState {
    pub present: [bool; COLLISION_SLOT_COUNT],
    pub uses: [i32; COLLISION_SLOT_COUNT],
}

/// Output of [`slot_construct_step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotConstructAction {
    pub col: i32,
    pub call_vcall10: bool,
    pub new_uses: i32,
}

/// Evaluates `Slot_Construct` (`src/truck/scenery.cpp:112`).
///
/// Preserves the retail loop quirk that inspects `present[0]` and `uses[0]` on each iteration,
/// always resolving `col = 0`.
#[must_use]
pub fn slot_construct_step(state: &mut CarCollisionSlotState) -> SlotConstructAction {
    let mut col = 0_usize;
    let present0 = state.present[0];
    for i in 0..COLLISION_SLOT_COUNT {
        if present0 && state.uses[0] != 0 {
            col = i;
            break;
        }
    }
    let call_vcall10 = state.uses[col] == 0 && state.present[col];
    state.uses[col] = state.uses[col].wrapping_add(1);
    SlotConstructAction {
        col: col as i32,
        call_vcall10,
        new_uses: state.uses[col],
    }
}

/// Output of [`car_part_select_step`].
///
/// Host executes side effects in exact retail order when `changed` is true:
/// 1. `rows[row].uses[old_col] = old_col_new_uses`
/// 2. if `call_vcall9_old`: `VCall(models[old_col], 9)`
/// 3. `slot.col = new_col`
/// 4. if `send_state`: `Car_SendState(slot, 1)`
/// 5. if `call_vcall10_new`: `VCall(models[new_col], 10)`
/// 6. `rows[row].uses[new_col] = new_col_new_uses`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CarPartSelectAction {
    pub changed: bool,
    pub old_col: i32,
    pub new_col: i32,
    pub old_col_new_uses: i32,
    pub new_col_new_uses: i32,
    pub call_vcall9_old: bool,
    pub send_state: bool,
    pub call_vcall10_new: bool,
}

/// Evaluates `CarPart_Select` (`src/truck/scenery.cpp:311`).
#[must_use]
pub fn car_part_select_step(
    state: &mut CarCollisionSlotState,
    old_col: i32,
    mode: i32,
    target_col: i32,
) -> CarPartSelectAction {
    let noop = CarPartSelectAction {
        changed: false,
        old_col,
        new_col: old_col,
        old_col_new_uses: 0,
        new_col_new_uses: 0,
        call_vcall9_old: false,
        send_state: false,
        call_vcall10_new: false,
    };
    if target_col == old_col
        || !(0..COLLISION_SLOT_COUNT as i32).contains(&target_col)
        || !(0..COLLISION_SLOT_COUNT as i32).contains(&old_col)
    {
        return noop;
    }
    let old_idx = old_col as usize;
    let new_idx = target_col as usize;
    if !state.present[new_idx] {
        return noop;
    }
    state.uses[old_idx] = state.uses[old_idx].wrapping_sub(1);
    let old_col_new_uses = state.uses[old_idx];
    let call_vcall9_old = old_col_new_uses == 0 && state.present[old_idx];
    let send_state = mode == 0;
    let call_vcall10_new = state.uses[new_idx] == 0;
    state.uses[new_idx] = state.uses[new_idx].wrapping_add(1);
    CarPartSelectAction {
        changed: true,
        old_col,
        new_col: target_col,
        old_col_new_uses,
        new_col_new_uses: state.uses[new_idx],
        call_vcall9_old,
        send_state,
        call_vcall10_new,
    }
}

/// Output of [`part_release_step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PartReleaseAction {
    pub valid: bool,
    pub new_uses: i32,
    pub call_vcall9: bool,
    pub underflow_log: bool,
}

/// Evaluates `Part_Release` (`src/truck/scenery.cpp:666`).
#[must_use]
pub fn part_release_step(state: &mut CarCollisionSlotState, col: i32) -> PartReleaseAction {
    if !(0..COLLISION_SLOT_COUNT as i32).contains(&col) {
        return PartReleaseAction {
            valid: false,
            new_uses: 0,
            call_vcall9: false,
            underflow_log: false,
        };
    }
    let idx = col as usize;
    state.uses[idx] = state.uses[idx].wrapping_sub(1);
    let new_uses = state.uses[idx];
    PartReleaseAction {
        valid: true,
        new_uses,
        call_vcall9: new_uses == 0 && state.present[idx],
        underflow_log: new_uses < 0,
    }
}

// ---------------------------------------------------------------------------
// ParkedCar_DrawShadow 6-face orientation quad

/// Inputs for [`parked_car_shadow_quad`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParkedShadowInput {
    pub cam_pos: [f32; 3],
    pub body_mat500: Mat3x4,
    pub local_mat692: Mat3x4,
    pub bbox_min: [f32; 3],
    pub bbox_max: [f32; 3],
    pub shadow_kind: i32,
}

/// Result of [`parked_car_shadow_quad`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParkedShadowQuad {
    pub corners: [[f32; 3]; 4],
    pub mark: i32,
}

#[inline]
fn ps_corner_xy(m: &[f32; 12], xv: f64, yv: f64, xm: f32, ym: f32, zm: f64) -> [f32; 3] {
    [
        (f64::from(m[3]) * yv + f64::from(m[0]) * xv + f64::from(m[9]) + f64::from(xm)) as f32,
        (f64::from(m[4]) * yv + f64::from(m[1]) * xv + f64::from(m[10]) + f64::from(ym)) as f32,
        (f64::from(m[5]) * yv + f64::from(m[2]) * xv + f64::from(m[11]) + zm) as f32,
    ]
}

#[inline]
fn ps_corner_xz(m: &[f32; 12], xv: f64, zv: f64, xm: f32, ym: f32, zm: f64) -> [f32; 3] {
    [
        (f64::from(m[6]) * zv + f64::from(m[0]) * xv + f64::from(m[9]) + f64::from(xm)) as f32,
        (f64::from(m[7]) * zv + f64::from(m[1]) * xv + f64::from(m[10]) + f64::from(ym)) as f32,
        (f64::from(m[8]) * zv + f64::from(m[2]) * xv + f64::from(m[11]) + zm) as f32,
    ]
}

#[inline]
fn ps_corner_xzm(m: &[f32; 12], xv: f64, zv: f64, mid: f32) -> [f32; 3] {
    [
        (f64::from(m[6]) * zv
            + f64::from(m[0]) * xv
            + f64::from(m[3]) * f64::from(mid)
            + f64::from(m[9])) as f32,
        (f64::from(m[1]) * xv
            + f64::from(m[4]) * f64::from(mid)
            + f64::from(m[7]) * zv
            + f64::from(m[10])) as f32,
        (f64::from(m[2]) * xv
            + f64::from(m[5]) * f64::from(mid)
            + f64::from(m[8]) * zv
            + f64::from(m[11])) as f32,
    ]
}

/// Evaluates the camera-distance gate (`<= 1000.0`) and 6-face shadow quad corners for a parked car.
///
/// Mirrors `ParkedCar_DrawShadow` (`src/truck/scenery.cpp:1399-1492`).
#[must_use]
pub fn parked_car_shadow_quad(input: &ParkedShadowInput) -> Option<ParkedShadowQuad> {
    const MAX_DIST_SQ: f64 = 1000.0;
    const POS_THRESH: f64 = f64::from_bits(0x3fe6_6666_6666_6666); // +0.7
    const NEG_THRESH: f64 = f64::from_bits(0xbfe6_6666_6666_6666); // -0.7

    let b = &input.body_mat500.m;
    let dx = (f64::from(input.cam_pos[0]) - f64::from(b[9])) as f32;
    let dy = (f64::from(input.cam_pos[1]) - f64::from(b[10])) as f32;
    let dz = f64::from(input.cam_pos[2]) - f64::from(b[11]);
    let dist_sq = f64::from(dx) * f64::from(dx) + f64::from(dy) * f64::from(dy) + dz * dz;
    if gt_or_unordered(dist_sq, MAX_DIST_SQ) {
        return None;
    }

    let mm = input.local_mat692.mul_mat(&input.body_mat500);
    let m = &mm.m;
    let [r456, r460, r464] = input.bbox_min;
    let [r468, r472, r476] = input.bbox_max;
    let kind = input.shadow_kind;

    // f532 = body_mat500.m[8], f516 = body_mat500.m[4], f512 = body_mat500.m[3]
    let f532 = f64::from(b[8]);
    let f516 = f64::from(b[4]);
    let f512 = f64::from(b[3]);

    let mut corners = [[0.0_f32; 3]; 4];
    let mut mark = 0_i32;

    if f532 > POS_THRESH || f532 < NEG_THRESH {
        let mid = (f64::from(r464) + f64::from(r476)) * 0.5;
        let xm = (f64::from(m[6]) * mid) as f32;
        let ym = (f64::from(m[7]) * mid) as f32;
        let zm = f64::from(m[8]) * mid;
        let c0 = ps_corner_xy(m, f64::from(r468), f64::from(r460), xm, ym, zm);
        let c1 = ps_corner_xy(m, f64::from(r456), f64::from(r460), xm, ym, zm);
        let c2 = ps_corner_xy(m, f64::from(r468), f64::from(r472), xm, ym, zm);
        let c3 = ps_corner_xy(m, f64::from(r456), f64::from(r472), xm, ym, zm);
        if f532 > POS_THRESH {
            corners = [c0, c1, c2, c3];
        } else {
            corners = [c3, c2, c1, c0];
        }
        if kind == 3 {
            mark = 1;
        }
    } else if f516 < NEG_THRESH {
        let mid = (f64::from(r472) + f64::from(r460)) * 0.5;
        let xm = (f64::from(m[3]) * mid) as f32;
        let ym = (f64::from(m[4]) * mid) as f32;
        let zm = f64::from(m[5]) * mid;
        corners[0] = ps_corner_xz(m, f64::from(r456), f64::from(r476), xm, ym, zm);
        corners[1] = ps_corner_xz(m, f64::from(r468), f64::from(r476), xm, ym, zm);
        corners[2] = ps_corner_xz(m, f64::from(r456), f64::from(r464), xm, ym, zm);
        corners[3] = ps_corner_xz(m, f64::from(r468), f64::from(r464), xm, ym, zm);
        if kind == 2 {
            mark = 2;
        }
    } else if f516 > POS_THRESH {
        let mid = ((f64::from(r472) + f64::from(r460)) * 0.5) as f32;
        corners[3] = ps_corner_xzm(m, f64::from(r468), f64::from(r476), mid);
        corners[2] = ps_corner_xzm(m, f64::from(r456), f64::from(r476), mid);
        corners[1] = ps_corner_xzm(m, f64::from(r468), f64::from(r464), mid);
        corners[0] = ps_corner_xzm(m, f64::from(r456), f64::from(r464), mid);
        if kind == 2 {
            mark = 2;
        }
    } else if f512 > POS_THRESH {
        let mid = ((f64::from(r456) + f64::from(r468)) * 0.5) as f32;
        corners[0] = [
            (f64::from(m[6]) * f64::from(r464)
                + f64::from(m[3]) * f64::from(r460)
                + f64::from(m[0]) * f64::from(mid)
                + f64::from(m[9])) as f32,
            (f64::from(m[1]) * f64::from(mid)
                + f64::from(m[7]) * f64::from(r464)
                + f64::from(m[4]) * f64::from(r460)
                + f64::from(m[10])) as f32,
            (f64::from(m[2]) * f64::from(mid)
                + f64::from(m[8]) * f64::from(r464)
                + f64::from(m[5]) * f64::from(r460)
                + f64::from(m[11])) as f32,
        ];
        corners[1] = arr3(Vec3::new(mid, r460, r476).transform_point(&mm));
        corners[2] = arr3(Vec3::new(mid, r472, r464).transform_point(&mm));
        corners[3] = arr3(Vec3::new(mid, r472, r476).transform_point(&mm));
        if kind == 1 {
            mark = 1;
        }
    } else {
        let mid = ((f64::from(r456) + f64::from(r468)) * 0.5) as f32;
        corners[3] = arr3(Vec3::new(mid, r460, r464).transform_point(&mm));
        corners[2] = arr3(Vec3::new(mid, r460, r476).transform_point(&mm));
        corners[1] = arr3(Vec3::new(mid, r472, r464).transform_point(&mm));
        corners[0] = arr3(Vec3::new(mid, r472, r476).transform_point(&mm));
        if kind == 1 {
            mark = 1;
        }
    }

    Some(ParkedShadowQuad { corners, mark })
}

// ---------------------------------------------------------------------------
// Scenery_Hit damage stage evaluation & debris burst

/// Result of [`scenery_hit_impact`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneryHitStages {
    pub local_hit: [f32; 3],
    pub apply_stages_1_to_3: bool,
    pub stage_1_to_3_k: f32,
    pub apply_stage_2_corner: bool,
    pub stage_2_corner_k: f32,
}

/// Evaluates whether a hit dents a scenery object and computes per-stage damage deltas.
///
/// Mirrors `Scenery_Hit` (`src/truck/scenery.cpp:1187-1213`).
#[must_use]
pub fn scenery_hit_impact(
    impulse: [f32; 3],
    mass: f32,
    hit_point: [f32; 3],
    inv_mat596: &Mat3x4,
) -> Option<SceneryHitStages> {
    const SCALE_004: f32 = f32::from_bits(0x3d23_d70a); // 0.04f
    const GAUSS_WEIGHT: f64 = f64::from_bits(0x3fee_b851_eb85_1eb8); // 0.96
    const CORNER_SCALE: f64 = f64::from_bits(0x3fe6_9fbe_8000_0000); // ~0.707

    let mut len = v3(impulse).length() / f64::from(mass);
    if len < 2.0 {
        return None;
    }
    len -= 2.0;
    let y = (len - 10.0) * f64::from(SCALE_004);
    let g = 1.0 - (-(y * y)).exp() * GAUSS_WEIGHT;
    let strength = (g * (len * 15.0 / (len + 5.0) + 1.0) * len) as f32;

    let m = &inv_mat596.m;
    let w = [
        (f64::from(m[3]) * f64::from(hit_point[1])
            + f64::from(m[6]) * f64::from(hit_point[2])
            + f64::from(m[0]) * f64::from(hit_point[0])
            + f64::from(m[9])) as f32,
        (f64::from(m[1]) * f64::from(hit_point[0])
            + f64::from(m[4]) * f64::from(hit_point[1])
            + f64::from(m[7]) * f64::from(hit_point[2])
            + f64::from(m[10])) as f32,
        (f64::from(m[2]) * f64::from(hit_point[0])
            + f64::from(m[5]) * f64::from(hit_point[1])
            + f64::from(m[8]) * f64::from(hit_point[2])
            + f64::from(m[11])) as f32,
    ];
    let n = arr3(v3(w).normalized());
    if f64::from(w[1]).abs() < f64::from(w[2]) && f64::from(w[0]).abs() < f64::from(w[2]) {
        return None;
    }

    let apply_stages_1_to_3 = n[1] > 0.0;
    let stage_1_to_3_k = if apply_stages_1_to_3 {
        n[1] * n[1] * strength
    } else {
        0.0
    };

    let q = (f64::from(n[0]) + f64::from(n[1])) * CORNER_SCALE;
    let apply_stage_2_corner = q > 0.0;
    let stage_2_corner_k = if apply_stage_2_corner {
        (q * q * f64::from(strength)) as f32
    } else {
        0.0
    };

    Some(SceneryHitStages {
        local_hit: w,
        apply_stages_1_to_3,
        stage_1_to_3_k,
        apply_stage_2_corner,
        stage_2_corner_k,
    })
}

/// Result of [`scenery_hit_debris`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneryDebrisBurst {
    pub vel: [f32; 3],
    pub size: f32,
    pub count: i32,
    pub speed: f32,
}

/// Computes debris burst velocity, size, particle count, and speed after `Progresses_Advance`.
///
/// Mirrors `Scenery_Hit` (`src/truck/scenery.cpp:1216-1237`), preserving exact `f32`/`f64`
/// rounding of `pos[0]`, `pos[1]`, and `pos[2]`.
#[must_use]
pub fn scenery_hit_debris(
    cnt: i32,
    fin: i32,
    local_hit: [f32; 3],
    spin_v428: [f32; 3],
    vel_v416: [f32; 3],
    mat500: &Mat3x4,
) -> SceneryDebrisBurst {
    const SPEED_NORMAL: f32 = f32::from_bits(0x3e19_999a); // 0.15f
    const SPEED_FIN: f32 = f32::from_bits(0x3e66_6667); // 0.225f
    const MIN_Z_SCALE: f64 = f64::from_bits(0x3fb9_9999_9999_999a); // 0.1

    let x = f64::from(spin_v428[1]) * f64::from(local_hit[2])
        - f64::from(spin_v428[2]) * f64::from(local_hit[1]);
    let y = f64::from(spin_v428[2]) * f64::from(local_hit[0])
        - f64::from(spin_v428[0]) * f64::from(local_hit[2]);
    let z = f64::from(spin_v428[0]) * f64::from(local_hit[1])
        - f64::from(spin_v428[1]) * f64::from(local_hit[0]);

    let m = &mat500.m;
    let mut pos = [
        ((z * f64::from(m[6]) + y * f64::from(m[3]) + x * f64::from(m[0])) as f32) + vel_v416[0],
        ((z * f64::from(m[7]) + y * f64::from(m[4]) + x * f64::from(m[1])) as f32) + vel_v416[1],
        (y * f64::from(m[5]) + z * f64::from(m[8]) + x * f64::from(m[2]) + f64::from(vel_v416[2]))
            as f32,
    ];

    let mut num = if cnt < 2 {
        4
    } else if cnt >= 3 {
        10
    } else {
        7
    };
    if fin != 0 {
        num += num;
    }

    let mut speed = SPEED_NORMAL;
    let mut size = v3(pos).length() as f32;
    if fin != 0 {
        speed = SPEED_FIN;
        size = ((openkor_math::safe_sqrt(f64::from(fin)) + 1.0) * f64::from(size)) as f32;
    }

    pos[0] *= 0.5;
    pos[1] *= 0.5;
    pos[2] *= 0.5;

    let lim = f64::from(size) * MIN_Z_SCALE;
    if f64::from(pos[2]) < lim {
        pos[2] = lim as f32;
    }

    SceneryDebrisBurst {
        vel: pos,
        size,
        count: num,
        speed,
    }
}

// ---------------------------------------------------------------------------
// Sr32_Run velocity damping & spin rotation (`FTree_Run`, `TrashBox_Run`, `Scenery_Run`)

/// Applies `Sr32_Run` exponential damping `0.95^(dt * 10.0)` to `spin_v428` and transforms
/// `spin_v428 * half_size_v404` through the upper 3x3 of `mat500`.
///
/// Mirrors `Sr32_Run` (`src/truck/scenery.cpp:1575-1594`).
#[must_use]
pub fn scenery_step_damping(
    spin_v428: [f32; 3],
    half_size_v404: [f32; 3],
    mat500: &Mat3x4,
    frame_dt: f64,
) -> ([f32; 3], [f32; 3]) {
    let k = 0.95_f64.powf(frame_dt * 10.0);
    let damped = [
        (k * f64::from(spin_v428[0])) as f32,
        (k * f64::from(spin_v428[1])) as f32,
        (k * f64::from(spin_v428[2])) as f32,
    ];
    let r = v3(damped).mul_components(v3(half_size_v404));
    let m = &mat500.m;
    let turn = [
        ((f64::from(m[3]) * f64::from(r.y) + f64::from(m[6]) * f64::from(r.z))
            + f64::from(r.x) * f64::from(m[0])) as f32,
        ((f64::from(m[4]) * f64::from(r.y) + f64::from(m[7]) * f64::from(r.z))
            + f64::from(r.x) * f64::from(m[1])) as f32,
        ((f64::from(m[5]) * f64::from(r.y) + f64::from(m[8]) * f64::from(r.z))
            + f64::from(r.x) * f64::from(m[2])) as f32,
    ];
    (damped, turn)
}

// ---------------------------------------------------------------------------
// Key preset init (`Scy52fce0_Construct`) & default bindings (`ControlPreset_Default`)

/// Initial 11 active flag indices for `Scy52fce0_Construct` .
pub const KEY_PRESET_INITIAL_ONE_FLAGS: [usize; 11] = [0, 41, 1, 2, 3, 4, 21, 24, 25, 26, 27];

/// Builds the initial 47-flag table for `Scy52fce0_Construct`.
#[must_use]
pub fn scenery_key_preset_initial_flags() -> [i32; KEY_PRESET_FLAG_COUNT] {
    let mut flags = [0_i32; KEY_PRESET_FLAG_COUNT];
    for idx in KEY_PRESET_INITIAL_ONE_FLAGS {
        flags[idx] = 1;
    }
    flags
}

/// 43 `(slot_index, byte_offset_in_key_table)` pairs for `ControlPreset_Default` .
pub const CONTROL_PRESET_KEY_BINDINGS: [(usize, u16); 43] = [
    (0, 0x4c),
    (1, 0x4a),
    (2, 0x4e),
    (3, 0x50),
    (4, 0x22),
    (5, 0x82),
    (6, 0xb4),
    (7, 0xb0),
    (8, 0x62),
    (9, 0x64),
    (10, 0x66),
    (11, 0x68),
    (12, 0x6a),
    (13, 0x6c),
    (14, 0x6e),
    (15, 0x70),
    (16, 0x72),
    (17, 0x60),
    (20, 0xac),
    (21, 0x90),
    (22, 0x84),
    (23, 0x98),
    (24, 0x48),
    (25, 0x46),
    (26, 0x5c),
    (27, 0x44),
    (28, 0x9a),
    (29, 0xee),
    (30, 0xf0),
    (31, 0xe8),
    (32, 0xea),
    (33, 0xd6),
    (34, 0xda),
    (35, 0x12),
    (36, 0xe2),
    (37, 0xe4),
    (38, 0xae),
    (39, 0xe0),
    (40, 0xa8),
    (41, 0x40),
    (42, 0x10),
    (43, 0xa0),
    (44, 0xe6),
];

/// Resolves the 47 default key-table byte offsets (`-1` for unbound slots `18, 19, 45, 46`)
/// and language name selector (`0` for language 3 / French, `1` for language 1 / Russian,
/// `2` otherwise) for `ControlPreset_Default` .
#[must_use]
pub fn control_preset_default_bindings(language: i32) -> (i32, [i32; KEY_PRESET_FLAG_COUNT]) {
    let lang_idx = match language {
        3 => 0,
        1 => 1,
        _ => 2,
    };
    let mut offsets = [-1_i32; KEY_PRESET_FLAG_COUNT];
    for (slot, off) in CONTROL_PRESET_KEY_BINDINGS {
        offsets[slot] = i32::from(off);
    }
    (lang_idx, offsets)
}

// ---------------------------------------------------------------------------
// Scenery car resource key & 156-byte wire payload (`Scenery_Destroy`, `ParkedCar_Destroy`, `Cars_Deliver`)

/// Computes the world resource key `(car_type_number(model_idx, groups) + 200) * 1000 + sub_id`.
#[must_use]
pub fn scenery_car_res_key(model_idx: i32, sub_id: i32, groups: &[i32; 7]) -> i32 {
    let num = car_type_number(model_idx, groups);
    (num + 200) * 1000 + sub_id
}

/// Encodes the 156-byte `SceneryCarRes156` state payload saved by `Scenery_Destroy` and `ParkedCar_Destroy`.
///
/// Accepts raw CP1251 byte slices for `room_name` and `model_name`, truncating at 31 bytes with zero padding.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn encode_scenery_car_res156(
    model_idx: i32,
    sub_id: i32,
    groups: &[i32; 7],
    flags8: i32,
    state12: i32,
    vel: [f32; 3],
    ang_vel: [f32; 3],
    mat: [f32; 12],
    room_name: &[u8],
    model_name: &[u8],
) -> (i32, [u8; 156]) {
    let car_type_num = car_type_number(model_idx, groups);
    let key = (car_type_num + 200) * 1000 + sub_id;
    let msg = SceneryCarRes156 {
        car_type_num,
        sub_id,
        flags8,
        state12,
        extra16: 0,
        vel,
        ang_vel,
        mat,
        room_name: copy_c_field_31(room_name),
        model_name: copy_c_field_31(model_name),
    };
    let encoded = msg.to_bytes();
    let mut payload = [0u8; 156];
    payload.copy_from_slice(&encoded);
    (key, payload)
}

// ---------------------------------------------------------------------------
// World-geometry vehicle setup helpers (`Patch_SegmentHits`, `Car_WheelContact`, `Car_CheckDamage`)

/// Tests whether either endpoint `a`/`b` lies inside the 4-corner patch `p[4]` or segment `a-b`
/// crosses any edge's outward plane within that edge.
///
/// Mirrors `Patch_SegmentHits` (`src/truck/vehicle_setup.cpp:1542`).
#[must_use]
pub fn patch_segment_hits(p: [[f32; 3]; 4], a: [f32; 3], b: [f32; 3]) -> bool {
    let r = Mat3x4::rotation_z(1.570_796_4_f32);
    let mut edge = [[0.0_f32; 3]; 4];
    let mut nrm = [[0.0_f32; 3]; 4];
    let mut len = [0.0_f32; 4];

    for i in 0..4 {
        if i < 2 {
            edge[i] = [
                (f64::from(p[i + 1][0]) - f64::from(p[i][0])) as f32,
                (f64::from(p[i + 1][1]) - f64::from(p[i][1])) as f32,
                (f64::from(p[i + 1][2]) - f64::from(p[i][2])) as f32,
            ];
            let l = v3(edge[i]).length();
            len[i] = l as f32;
            if l != 0.0 {
                let s = (1.0 / l) as f32;
                edge[i] = arr3(v3(edge[i]).scale(s));
            }
        } else {
            len[i] = len[i - 2];
            edge[i] = [-edge[i - 2][0], -edge[i - 2][1], -edge[i - 2][2]];
        }
    }

    let m = &r.m;
    for i in 0..4 {
        if i < 2 {
            let e = edge[i];
            nrm[i] = [
                (f64::from(m[6]) * f64::from(e[2])
                    + f64::from(m[0]) * f64::from(e[0])
                    + f64::from(m[3]) * f64::from(e[1])
                    + f64::from(m[9])) as f32,
                (f64::from(m[7]) * f64::from(e[2])
                    + f64::from(m[1]) * f64::from(e[0])
                    + f64::from(m[4]) * f64::from(e[1])
                    + f64::from(m[10])) as f32,
                (f64::from(m[8]) * f64::from(e[2])
                    + f64::from(m[2]) * f64::from(e[0])
                    + f64::from(m[5]) * f64::from(e[1])
                    + f64::from(m[11])) as f32,
            ];
        } else {
            nrm[i] = [-nrm[i - 2][0], -nrm[i - 2][1], -nrm[i - 2][2]];
        }
    }

    for q in [a, b] {
        let mut inside = true;
        for i in 0..4 {
            let dot = (f64::from(q[2]) - f64::from(p[i][2])) * f64::from(nrm[i][2])
                + (f64::from(q[1]) - f64::from(p[i][1])) * f64::from(nrm[i][1])
                + (f64::from(q[0]) - f64::from(p[i][0])) * f64::from(nrm[i][0]);
            if ge_or_unordered(dot, 0.0) {
                inside = false;
                break;
            }
        }
        if inside {
            return true;
        }
    }

    let mut d = [
        (f64::from(b[0]) - f64::from(a[0])) as f32,
        (f64::from(b[1]) - f64::from(a[1])) as f32,
        (f64::from(b[2]) - f64::from(a[2])) as f32,
    ];
    let l = v3(d).length();
    if l == 0.0 {
        return false;
    }
    d = arr3(v3(d).scale((1.0 / l) as f32));

    for i in 0..4 {
        let (hit, t) = vec3_plane_hit_t(p[i], nrm[i], a, d);
        if t >= 0.0 && t <= l {
            let pr = (f64::from(hit[0]) - f64::from(p[i][0])) * f64::from(edge[i][0])
                + (f64::from(hit[1]) - f64::from(p[i][1])) * f64::from(edge[i][1])
                + (f64::from(hit[2]) - f64::from(p[i][2])) * f64::from(edge[i][2]);
            if pr >= 0.0 && pr <= f64::from(len[i]) {
                return true;
            }
        }
    }
    false
}

/// Per-wheel snapshot passed to [`wheel_contact_aggregate`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct WheelContactSample {
    pub enabled: bool,
    pub touching: bool,
    pub point: [f32; 3],
    pub normal: [f32; 3],
    pub query_has_material: bool,
    pub query_start_pos: [f32; 3],
    pub query_dir: [f32; 3],
}

/// Result of [`wheel_contact_aggregate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WheelContactAggregate {
    pub first_wheel_idx: usize,
    pub copy_first_query: bool,
    pub hit_point: [f32; 3],
    pub hit_normal: [f32; 3],
}

/// Aggregates touching enabled wheels into a mean contact normal and projected contact point.
///
/// Mirrors `Car_WheelContact` (`src/truck/vehicle_setup.cpp:691`), selecting
/// `w0.query.startPos`/`dir` when `w0.query_has_material` is set and falling back to
/// `out_start_pos`/`out_dir` otherwise.
#[must_use]
pub fn wheel_contact_aggregate(
    wheel_count: i32,
    wheels: &[WheelContactSample; MAX_VEHICLE_WHEELS],
    out_start_pos: [f32; 3],
    out_dir: [f32; 3],
) -> Option<WheelContactAggregate> {
    let n_max = wheel_count.clamp(0, MAX_VEHICLE_WHEELS as i32) as usize;
    let mut idx = [0usize; MAX_VEHICLE_WHEELS];
    let mut pts = [[0.0_f32; 3]; MAX_VEHICLE_WHEELS];
    let mut nrms = [[0.0_f32; 3]; MAX_VEHICLE_WHEELS];
    let mut n = 0usize;

    for (i, w) in wheels.iter().enumerate().take(n_max) {
        if !w.enabled || !w.touching {
            continue;
        }
        idx[n] = i;
        pts[n] = w.point;
        nrms[n] = w.normal;
        n += 1;
    }
    if n == 0 {
        return None;
    }

    let (a, b) = if n == 1 {
        (pts[0], nrms[0])
    } else {
        let mut a = [0.0_f32; 3];
        let mut b = [0.0_f32; 3];
        for i in 0..n {
            a[0] += pts[i][0];
            a[1] += pts[i][1];
            a[2] += pts[i][2];
            b[0] += nrms[i][0];
            b[1] += nrms[i][1];
            b[2] += nrms[i][2];
        }
        (vec3_div_scalar(a, n as f32), vec3_div_scalar(b, n as f32))
    };

    let first = idx[0];
    let w0 = wheels[first];
    let (line_p0, line_p1) = if w0.query_has_material {
        (w0.query_start_pos, w0.query_dir)
    } else {
        (out_start_pos, out_dir)
    };

    let hit_point = line_project(a, b, line_p0, line_p1);
    Some(WheelContactAggregate {
        first_wheel_idx: first,
        copy_first_query: w0.query_has_material,
        hit_point,
        hit_normal: b,
    })
}

/// Inputs for [`car_check_damage`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarCheckDamageInput {
    pub wheel_count: i32,
    pub wear_wheel_level: [i32; MAX_VEHICLE_WHEELS],
    pub wear_wheel_max: [i32; MAX_VEHICLE_WHEELS],
    pub wear_drive_level: [i32; MAX_VEHICLE_WHEELS],
    pub wheel_angle: [f32; MAX_VEHICLE_WHEELS],
    pub radius_a_bits: [u32; MAX_VEHICLE_WHEELS],
    pub radius_b_bits: [u32; MAX_VEHICLE_WHEELS],
    pub drive_share_base: [f32; MAX_VEHICLE_WHEELS],
    pub ramp3_val: f64,
    pub gearbox_wear_level: i32,
    pub base_gear_max: i32,
    pub shift_time_bits: [u32; 3],
}

/// Outputs of [`car_check_damage`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarCheckDamageOutput {
    pub wheel_radius_bits: [u32; MAX_VEHICLE_WHEELS],
    pub drive_shares: [f32; MAX_VEHICLE_WHEELS],
    pub gear_max: i32,
    pub shift_time_bits: [u32; 3],
}

/// Computes damaged-wheel wobble radii, drive shares, and gearbox damage tier.
///
/// Mirrors `Car_CheckDamage` (`src/truck/vehicle_setup.cpp:432`). Returns
/// `Err(bad_angle)` when `angle_f2pi` hits its fatal out-of-range sentinel so the host
/// forwards to `Angle_F2Pi(bad_angle, "_Car_V::check_damage")`.
pub fn car_check_damage(
    input: &CarCheckDamageInput,
    sin_table: &[f32; 360],
) -> Result<CarCheckDamageOutput, f32> {
    let n = input.wheel_count.clamp(0, MAX_VEHICLE_WHEELS as i32) as usize;
    let mut wheel_radius_bits = [0u32; MAX_VEHICLE_WHEELS];
    let mut drive_shares = [0.0_f32; MAX_VEHICLE_WHEELS];

    for k in 0..n {
        let a = input.wear_wheel_level[k];
        let b = input.wear_wheel_max[k];
        if a == b {
            wheel_radius_bits[k] = input.radius_b_bits[k];
        } else if a == 2 || a == 1 {
            #[allow(clippy::approx_constant)]
            const HALF_PI_RETAIL: f64 = 1.570_796_326_795;
            #[allow(clippy::approx_constant)]
            const PI_RETAIL: f64 = 3.141_592_653_59;
            let t = (f64::from(input.wheel_angle[k]) + HALF_PI_RETAIL) as f32;
            let wrapped = angle_f2pi(t).ok_or(t)?;
            let u = (f64::from(wrapped) + PI_RETAIL) as f32;
            let c = f64::from(table360_at(sin_table, u));
            let fa = f64::from(f32::from_bits(input.radius_a_bits[k]));
            let fb = f64::from(f32::from_bits(input.radius_b_bits[k]));
            let out = if a == 2 {
                ((c * (fa - fb) + (fa + fb)) * 0.5) as f32
            } else {
                ((c * (fa - fb) + fb) * 0.25 + fa * 0.75) as f32
            };
            wheel_radius_bits[k] = out.to_bits();
        } else {
            wheel_radius_bits[k] = input.radius_a_bits[k];
        }
    }

    for k in 0..n {
        let mut r = input.ramp3_val * f64::from(input.drive_share_base[k]);
        if input.wear_drive_level[k] != 0 {
            r *= 0.2;
        }
        drive_shares[k] = r as f32;
    }

    let (gear_max, shift_time_bits) = if input.gearbox_wear_level == 2 {
        let g = input.base_gear_max - 3;
        (
            if g < 1 { 1 } else { g },
            [
                ((f64::from(f32::from_bits(input.shift_time_bits[0])) * 5.0) as f32).to_bits(),
                ((f64::from(f32::from_bits(input.shift_time_bits[1])) * 5.0) as f32).to_bits(),
                ((f64::from(f32::from_bits(input.shift_time_bits[2])) * 5.0) as f32).to_bits(),
            ],
        )
    } else if input.gearbox_wear_level == 1 {
        let s0 = f64::from(f32::from_bits(input.shift_time_bits[0]));
        let s1 = f64::from(f32::from_bits(input.shift_time_bits[1]));
        let s2 = f64::from(f32::from_bits(input.shift_time_bits[2]));
        (
            input.base_gear_max - 1,
            [
                ((s0 + s0) as f32).to_bits(),
                ((s1 + s1) as f32).to_bits(),
                ((s2 + s2) as f32).to_bits(),
            ],
        )
    } else {
        (input.base_gear_max, input.shift_time_bits)
    };

    Ok(CarCheckDamageOutput {
        wheel_radius_bits,
        drive_shares,
        gear_max,
        shift_time_bits,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::startup::build_sin_table_360;

    #[test]
    fn collision_slot_state_machine_and_underflow() {
        let mut s = CarCollisionSlotState {
            present: [true, true, false, false, false],
            uses: [0; 5],
        };
        let c1 = slot_construct_step(&mut s);
        assert_eq!(c1.col, 0);
        assert!(c1.call_vcall10);
        assert_eq!(c1.new_uses, 1);

        // Second construct preserves slot-0 quirk and does not call vcall10
        let c2 = slot_construct_step(&mut s);
        assert_eq!(c2.col, 0);
        assert!(!c2.call_vcall10);
        assert_eq!(c2.new_uses, 2);

        // Invalid selects are no-ops
        assert!(!car_part_select_step(&mut s, 0, 0, 0).changed);
        assert!(!car_part_select_step(&mut s, 0, 0, 2).changed); // not present
        assert!(!car_part_select_step(&mut s, 0, 0, 5).changed);

        // Valid select 0 -> 1 in mode 0 sends state and calls vcall10 on slot 1
        let sel = car_part_select_step(&mut s, 0, 0, 1);
        assert!(sel.changed);
        assert_eq!(sel.old_col_new_uses, 1);
        assert!(!sel.call_vcall9_old);
        assert!(sel.send_state);
        assert!(sel.call_vcall10_new);
        assert_eq!(sel.new_col_new_uses, 1);

        // Release slot 1 -> calls vcall9; second release triggers underflow_log
        let r1 = part_release_step(&mut s, 1);
        assert!(r1.valid && r1.call_vcall9 && !r1.underflow_log && r1.new_uses == 0);
        let r2 = part_release_step(&mut s, 1);
        assert!(r2.valid && !r2.call_vcall9 && r2.underflow_log && r2.new_uses == -1);
    }

    #[test]
    fn parked_car_shadow_quad_all_six_orientations_and_range() {
        let id = Mat3x4::IDENTITY;
        let base = ParkedShadowInput {
            cam_pos: [0.0, 0.0, 0.0],
            body_mat500: id,
            local_mat692: id,
            bbox_min: [-1.0, -2.0, 0.0],
            bbox_max: [1.0, 2.0, 2.0],
            shadow_kind: 3,
        };
        // Out of range (> 1000.0)
        let mut far = base;
        far.cam_pos = [40.0, 0.0, 0.0];
        assert!(parked_car_shadow_quad(&far).is_none());

        // 1: Upright (m[8] > 0.7)
        let q_up = parked_car_shadow_quad(&base).expect("upright");
        assert_eq!(q_up.mark, 1);
        assert_eq!(q_up.corners[0], [1.0, -2.0, 1.0]);

        // 2: Upside down (m[8] < -0.7) reverses corner order
        let mut upside = base;
        upside.body_mat500.m[8] = -1.0;
        let q_dn = parked_car_shadow_quad(&upside).expect("upside down");
        assert_eq!(q_dn.mark, 1);
        assert_eq!(q_dn.corners[3], [1.0, -2.0, -1.0]);

        // 3 & 4: On side (m[4] < -0.7 and m[4] > 0.7)
        let mut side_neg = base;
        side_neg.shadow_kind = 2;
        side_neg.body_mat500.m[8] = 0.0;
        side_neg.body_mat500.m[4] = -1.0;
        assert_eq!(parked_car_shadow_quad(&side_neg).expect("side neg").mark, 2);

        let mut side_pos = side_neg;
        side_pos.body_mat500.m[4] = 1.0;
        assert_eq!(parked_car_shadow_quad(&side_pos).expect("side pos").mark, 2);

        // 5 & 6: On nose/tail (m[3] > 0.7 and else)
        let mut nose_pos = base;
        nose_pos.shadow_kind = 1;
        nose_pos.body_mat500.m[8] = 0.0;
        nose_pos.body_mat500.m[4] = 0.0;
        nose_pos.body_mat500.m[3] = 1.0;
        assert_eq!(parked_car_shadow_quad(&nose_pos).expect("nose pos").mark, 1);

        let mut nose_neg = nose_pos;
        nose_neg.body_mat500.m[3] = -1.0;
        assert_eq!(parked_car_shadow_quad(&nose_neg).expect("nose neg").mark, 1);
    }

    #[test]
    fn scenery_hit_impact_debris_and_damping() {
        let id = Mat3x4::IDENTITY;
        // Weak hit (< 2.0) rejected
        assert!(scenery_hit_impact([1.0, 0.0, 0.0], 1.0, [0.0, 1.0, 0.0], &id).is_none());
        // Bottom hit rejected
        assert!(scenery_hit_impact([10.0, 0.0, 0.0], 1.0, [0.1, 0.1, 2.0], &id).is_none());

        let stages = scenery_hit_impact([12.0, 0.0, 0.0], 1.0, [1.0, 1.0, 0.0], &id)
            .expect("strong side/corner hit");
        assert!(stages.apply_stages_1_to_3 && stages.stage_1_to_3_k > 0.0);
        assert!(stages.apply_stage_2_corner && stages.stage_2_corner_k > 0.0);

        let burst = scenery_hit_debris(
            2,
            1,
            stages.local_hit,
            [0.0, 0.0, 2.0],
            [1.0, 2.0, -5.0],
            &id,
        );
        assert_eq!(burst.count, 14);
        assert_eq!(burst.speed, f32::from_bits(0x3e66_6667));
        assert!(burst.vel[2] >= (f64::from(burst.size) * 0.1) as f32);

        let (damped, turn) = scenery_step_damping([1.0, 2.0, 3.0], [2.0, 3.0, 4.0], &id, 0.1);
        assert!((damped[0] - 0.95).abs() < 1e-6);
        assert!((turn[1] - (2.0 * 0.95 * 3.0)).abs() < 1e-5);
    }

    #[test]
    fn presets_wire_res156_patch_wheel_contact_and_damage() {
        let flags = scenery_key_preset_initial_flags();
        assert_eq!(flags[0], 1);
        assert_eq!(flags[41], 1);
        assert_eq!(flags[5], 0);

        let (lang_fr, binds) = control_preset_default_bindings(3);
        assert_eq!(lang_fr, 0);
        assert_eq!(binds[0], 0x4c);
        assert_eq!(binds[18], -1);
        assert_eq!(binds[44], 0xe6);
        assert_eq!(binds[46], -1);

        let groups = [0, 5, 10, 15, 20, 25, 30];
        let key = scenery_car_res_key(2, 7, &groups);
        assert_eq!(key, (3 + 200) * 1000 + 7);
        let (key2, payload) = encode_scenery_car_res156(
            2,
            7,
            &groups,
            1,
            2,
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            Mat3x4::IDENTITY.m,
            b"room_cp1251_\xC0\xC1",
            b"model_name_long_012345678901234567890",
        );
        assert_eq!(key, key2);
        let decoded = SceneryCarRes156::decode_exact(&payload).expect("valid 156B wire");
        assert_eq!(decoded.car_type_num, 3);
        assert_eq!(decoded.sub_id, 7);
        assert_eq!(decoded.model_name[31], 0);
        assert_eq!(&decoded.room_name[12..14], b"\xC0\xC1");

        // Patch segment hit: interior endpoint, edge crossing from outside, nonzero miss, zero-length miss
        let quad = [
            [0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [2.0, 2.0, 0.0],
            [2.0, 0.0, 0.0],
        ];
        assert!(patch_segment_hits(quad, [1.0, 1.0, 0.0], [5.0, 5.0, 0.0]));
        assert!(patch_segment_hits(quad, [-1.0, 1.0, 0.0], [3.0, 1.0, 0.0]));
        assert!(!patch_segment_hits(quad, [3.0, 0.0, 0.0], [3.0, 2.0, 0.0]));
        assert!(!patch_segment_hits(quad, [5.0, 5.0, 0.0], [5.0, 5.0, 0.0]));

        // Wheel contact aggregate: 0 wheels -> None, 1 wheel w0 query line, 2 wheels averaging + fallback line
        let mut wheels = [WheelContactSample::default(); MAX_VEHICLE_WHEELS];
        assert!(wheel_contact_aggregate(4, &wheels, [9.0, 9.0, 5.0], [9.0, 9.0, -5.0]).is_none());
        wheels[1] = WheelContactSample {
            enabled: true,
            touching: true,
            point: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            query_has_material: true,
            query_start_pos: [2.0, 3.0, 5.0],
            query_dir: [2.0, 3.0, -5.0],
        };
        let agg = wheel_contact_aggregate(4, &wheels, [9.0, 9.0, 5.0], [9.0, 9.0, -5.0])
            .expect("1 wheel touching");
        assert_eq!(agg.first_wheel_idx, 1);
        assert!(agg.copy_first_query);
        assert!((agg.hit_point[0] - 2.0).abs() < 1e-5);
        assert!(agg.hit_point[2].abs() < 1e-5);

        wheels[1].query_has_material = false;
        wheels[2] = WheelContactSample {
            enabled: true,
            touching: true,
            point: [0.0, 0.0, 2.0],
            normal: [0.0, 0.0, 1.0],
            query_has_material: false,
            query_start_pos: [0.0; 3],
            query_dir: [0.0; 3],
        };
        let agg2 = wheel_contact_aggregate(4, &wheels, [9.0, 9.0, 5.0], [9.0, 9.0, -5.0])
            .expect("2 wheels touching");
        assert_eq!(agg2.first_wheel_idx, 1);
        assert!(!agg2.copy_first_query);
        assert!((agg2.hit_point[0] - 9.0).abs() < 1e-5);
        assert!((agg2.hit_point[2] - 1.0).abs() < 1e-5);

        // Car check damage: wobble levels 1 & 2, fatal angle, and gearbox wear tiers 1 & 2
        let sin_tbl = build_sin_table_360();
        let mut dmg = CarCheckDamageInput {
            wheel_count: 4,
            wear_wheel_level: [0, 1, 2, 4, 0, 0, 0, 0],
            wear_wheel_max: [4, 4, 4, 4, 4, 4, 4, 4],
            wear_drive_level: [0, 1, 0, 0, 0, 0, 0, 0],
            wheel_angle: [0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            radius_a_bits: [1.0_f32.to_bits(); 8],
            radius_b_bits: [0.5_f32.to_bits(); 8],
            drive_share_base: [10.0; 8],
            ramp3_val: 1.0,
            gearbox_wear_level: 2,
            base_gear_max: 2,
            shift_time_bits: [0.2_f32.to_bits(), 0.3_f32.to_bits(), 0.4_f32.to_bits()],
        };
        let out = car_check_damage(&dmg, &sin_tbl).expect("valid angles");
        assert_eq!(out.wheel_radius_bits[0], 1.0_f32.to_bits());
        let r1 = f32::from_bits(out.wheel_radius_bits[1]);
        let r2 = f32::from_bits(out.wheel_radius_bits[2]);
        assert!((0.5..=1.0).contains(&r1) && r1 != 1.0 && r1 != 0.5);
        assert!((0.5..=1.0).contains(&r2) && r2 != 1.0 && r2 != 0.5);
        assert_eq!(out.wheel_radius_bits[3], 0.5_f32.to_bits());
        assert!((out.drive_shares[1] - 2.0).abs() < 1e-5);
        assert_eq!(out.gear_max, 1); // max(2 - 3, 1)
        assert!((f32::from_bits(out.shift_time_bits[0]) - 1.0).abs() < 1e-5);

        // Gearbox wear tier 1: base_gear_max - 1, doubled shift times
        dmg.gearbox_wear_level = 1;
        dmg.base_gear_max = 6;
        let out1 = car_check_damage(&dmg, &sin_tbl).expect("tier 1");
        assert_eq!(out1.gear_max, 5);
        assert!((f32::from_bits(out1.shift_time_bits[0]) - 0.4).abs() < 1e-6);
        assert!((f32::from_bits(out1.shift_time_bits[1]) - 0.6).abs() < 1e-6);
        assert!((f32::from_bits(out1.shift_time_bits[2]) - 0.8).abs() < 1e-6);

        // Fatal out-of-range angle returns Err(t)
        dmg.wheel_angle[1] = 2000.0;
        assert!(car_check_damage(&dmg, &sin_tbl).is_err());
    }
}
