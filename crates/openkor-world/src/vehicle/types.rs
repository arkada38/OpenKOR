use crate::ai_driver::AiVehicleSync;
use crate::catalog::{CarCatalog, CarTypeRecord};
use crate::copter::CopterId;
use crate::fleet::DamageSlot;
use crate::host::{HostNodeHandle, SceneHost};
use crate::ids::{CabId, MoverId, TruckCarId};
use crate::{lt_or_unordered, v3};
use openkor_ai::ids::PlayerId;
use openkor_math::{Mat3x4, Vec3};
use openkor_physics::hitch::{ExactJointRequest, ExactJointResponse};
use openkor_physics::vehicle_physics::{CONTROL_RAMP_SLOTS, ControlRamp, MAX_WHEELS};
use openkor_physics::vehicle_state::{
    CargoHoldState, car_effect_curve, cargo_take, limit_share, tanks_fill,
};

// ---------------------------------------------------------------------------
// Retail constants from `src/truck/vehicle.cpp`
// ---------------------------------------------------------------------------

/// Number of hit event slots on a vehicle (`21608`, `21652`, `21784`, `21828`).
pub const VEHICLE_HIT_SLOTS: usize = 11;

/// Number of vehicle-level control ramps (`ramps21152[0..8]`).
pub const VEHICLE_RAMP_COUNT: usize = 8;

/// Sentinel `car_type` passed to `VehicleHost::on_model_cluster_ref` for the police helicopter
/// texture cluster (`g_6ef204` / `g_6ef1f0`), distinct from `CarModel[0..80].clusters984[0..6]`.
pub const COPTER_CLUSTER_CAR_TYPE: i32 = -1;

/// Base sentinel for scenery/traffic `CarCollisionRow[0..35].models[0..5]` texture clusters:
/// row `r` is encoded as `SCENERY_CLUSTER_CAR_TYPE_BASE - r` (`-2 - r`).
pub const SCENERY_CLUSTER_CAR_TYPE_BASE: i32 = -2;

/// Encodes a scenery/traffic collision-row index (`0..35`) for `on_model_cluster_ref`.
#[must_use]
pub const fn scenery_cluster_car_type(row: i32) -> i32 {
    SCENERY_CLUSTER_CAR_TYPE_BASE - row
}

/// Length of the per-vehicle history ring (`Car_History`, 50 entries).
pub const VEHICLE_HISTORY_LEN: usize = 50;

/// Number of `Weights_Sum` / `Mass_Shares` weights (`[0..36]` + total `[36]`).
pub const VEHICLE_WEIGHT_COUNT: usize = 37;

const HITCH_DET_EPS: f64 = f64::from_bits(0x3f50_624d_d2f1_a9fc); // 0.001
const GRAVITY_9_8_F32: f32 = f32::from_bits(0x411c_cccd);

pub(super) const INV_TWELVE_F32: f32 = f32::from_bits(0x3daa_aaab); // 1/12

#[inline]
pub(super) fn car_type_record(catalog: &CarCatalog, car_type: i32) -> Option<&CarTypeRecord> {
    usize::try_from(car_type)
        .ok()
        .and_then(|i| catalog.types.records.get(i))
}

#[inline]
pub(super) fn rotate_dir_mat(m: &Mat3x4, v: Vec3) -> Vec3 {
    let r = &m.m;
    Vec3::new(
        (f64::from(r[0]) * f64::from(v.x)
            + f64::from(r[3]) * f64::from(v.y)
            + f64::from(r[6]) * f64::from(v.z)) as f32,
        (f64::from(r[1]) * f64::from(v.x)
            + f64::from(r[4]) * f64::from(v.y)
            + f64::from(r[7]) * f64::from(v.z)) as f32,
        (f64::from(r[2]) * f64::from(v.x)
            + f64::from(r[5]) * f64::from(v.y)
            + f64::from(r[8]) * f64::from(v.z)) as f32,
    )
}

#[inline]
pub(super) fn transform_point_mat(m: &Mat3x4, p: Vec3) -> Vec3 {
    let r = rotate_dir_mat(m, p);
    Vec3::new(
        (f64::from(r.x) + f64::from(m.m[9])) as f32,
        (f64::from(r.y) + f64::from(m.m[10])) as f32,
        (f64::from(r.z) + f64::from(m.m[11])) as f32,
    )
}

// ---------------------------------------------------------------------------
// Pure retail math & upgrade switch helpers
// ---------------------------------------------------------------------------

/// Retail `Switch3_Set` (`src/truck/vehicle.cpp:12986`): switches a [`ControlRamp`]
/// to range slot `g` (`0..=2`), reporting fatal on out-of-range or `g > count`.
pub fn switch3_set<H: SceneHost>(ramp: &mut ControlRamp, g: i32, host: &mut H) {
    if !(0..CONTROL_RAMP_SLOTS as i32).contains(&g) || g > ramp.count {
        host.on_fatal(&format!("Switch3_Set: bad gear {g} (count={})", ramp.count));
        return;
    }
    let c = ramp.range;
    if g == c {
        return;
    }
    let gi = g as usize;
    let ci = c.clamp(0, (CONTROL_RAMP_SLOTS - 1) as i32) as usize;
    match ramp.flags_48 {
        0 => {
            ramp.range = g;
            ramp.pos = 1.0;
            return;
        }
        1 => {
            ramp.range = g;
            ramp.pos = 0.0;
            return;
        }
        2 => {
            let d = f64::from(ramp.hi[gi]) - f64::from(ramp.lo[gi]);
            if d != 0.0 {
                let t = ((f64::from(ramp.hi[ci]) - f64::from(ramp.lo[ci])) * f64::from(ramp.pos)
                    + f64::from(ramp.lo[ci])
                    - f64::from(ramp.lo[gi]))
                    / d;
                ramp.pos = t as f32;
                if t > 1.0 {
                    ramp.pos = 1.0;
                }
                if ramp.pos < 0.0 {
                    ramp.range = g;
                    ramp.pos = 0.0;
                    return;
                }
            }
        }
        _ => {}
    }
    ramp.range = g;
}

/// Retail `Ramp_54a330`: `0.3` below `5.0`, linear up to `1.0` at `20.0` (`vehicle.cpp:492`).
#[must_use]
pub fn ramp_54a330(x: f32) -> f64 {
    if lt_or_unordered(x, 5.0) {
        return f64::from(0.3_f32);
    }
    if x > 20.0 {
        return 1.0;
    }
    (f64::from(x) - 5.0) * 0.046_666_666_666_666_66 + 0.3
}

/// Retail `Mass_Shares` (`vehicle.cpp:1055`): normalized 36 damage weights + total `[36]`.
#[must_use]
pub fn mass_shares(wheels: i32) -> [f32; VEHICLE_WEIGHT_COUNT] {
    let mut w = [0.0_f32; VEHICLE_WEIGHT_COUNT];
    w[0] = 0.0;
    w[1] = 2.0;
    w[2] = 1.5;
    w[3] = 1.5;
    for slot in &mut w[4..=8] {
        *slot = 1.0;
    }
    w[9] = 5.0;
    w[10] = 4.0;
    w[11] = 7.0;
    for i in 0..8 {
        w[20 + i] = 0.0;
        if (i as i32) < wheels {
            w[12 + i] = 2.0;
            w[28 + i] = 1.0;
        } else {
            w[12 + i] = 0.0;
            w[28 + i] = 0.0;
        }
    }
    let mut s1 = 0.0_f64;
    for &v in &w[0..9] {
        s1 += f64::from(v);
    }
    let mut s2 = 0.0_f64;
    for &v in &w[9..36] {
        s2 += f64::from(v);
    }
    let total = (s2 + s1) as f32;
    w[36] = total;
    for v in &mut w[0..9] {
        *v /= total;
    }
    for v in &mut w[9..36] {
        *v /= total;
    }
    w
}

/// Retail `Weights_Sum` (`vehicle.cpp:300`): weighted sum of `state[0..9]` and `state[14..41]`.
#[must_use]
pub fn weights_sum(weights: &[f32; VEHICLE_WEIGHT_COUNT], state: &[f32; 49]) -> f64 {
    let mut s = 0.0_f64;
    for i in 0..9 {
        s += f64::from(state[i]).abs() * f64::from(weights[i]);
    }
    for i in 0..27 {
        s += f64::from(state[14 + i]).abs() * f64::from(weights[9 + i]);
    }
    s
}

/// Retail `Switches_Apply` (`vehicle.cpp:362`): selects scene switch nodes for `damage_slots`,
/// applying value `2` on slot `1` when `step == max_step`.
pub fn switches_apply<H: SceneHost>(slots: &[DamageSlot], host: &mut H) {
    for (i, slot) in slots.iter().enumerate() {
        if slot.switch_node.is_null() {
            continue;
        }
        let val = if i == 1 && slot.progress.step == slot.progress.max_step {
            2
        } else {
            slot.progress.step
        };
        host.switch_select(slot.switch_node, val, false);
    }
}

/// Retail `CarType_Class` (`vehicle.cpp:310`): classifies `car_type` into `0..=5` using
/// [`CarTypeCatalog::category_of`] (retail `type_groups[1..=7]` + modular `rec.category`).
#[must_use]
pub fn car_type_class(types: &crate::catalog::CarTypeCatalog, car_type: i32) -> i32 {
    types.category_of(car_type).unwrap_or(0)
}

/// Retail `Wheels_Mean` (`vehicle.cpp:1130`): mean position and normal of touching saved wheels.
#[must_use]
pub fn wheels_mean(cab: &crate::cab::VehicleCabState, wheel_count: usize) -> Option<(Vec3, Vec3)> {
    let n = wheel_count.min(MAX_WHEELS);
    if n == 0 {
        return None;
    }
    let mut pos = Vec3::ZERO;
    let mut nrm = Vec3::ZERO;
    let mut cnt = 0usize;
    for w in cab.wheels.saved_wheels.iter().take(n) {
        if w.touching == 0 {
            continue;
        }
        cnt += 1;
        pos = Vec3::new(pos.x + w.point.x, pos.y + w.point.y, pos.z + w.point.z);
        nrm = Vec3::new(nrm.x + w.normal.x, nrm.y + w.normal.y, nrm.z + w.normal.z);
    }
    if cnt == 0 {
        return None;
    }
    let inv = 1.0 / (cnt as f32);
    Some((pos.scale(inv), nrm.scale(inv)))
}

// ---------------------------------------------------------------------------
// Exact 1:1 `Body_PairImpulse` ( / `g_hj67a4ac`, `vehicle.cpp:6215-6336`)
// ---------------------------------------------------------------------------

/// Builds a `Mat3x4` whose 3 basis columns are `(axis_x x r, axis_y x r, axis_z x r)` (`Bp_CrossRows`).
#[inline]
#[must_use]
fn bp_cross_rows(r: Vec3) -> Mat3x4 {
    let cx = Vec3::new(1.0, 0.0, 0.0).cross(r);
    let cy = Vec3::new(0.0, 1.0, 0.0).cross(r);
    let cz = Vec3::new(0.0, 0.0, 1.0).cross(r);
    Mat3x4 {
        m: [
            cx.x, cx.y, cx.z, cy.x, cy.y, cy.z, cz.x, cz.y, cz.z, 0.0, 0.0, 0.0,
        ],
    }
}

/// Retail `Body_PairImpulse` ( / `g_hj67a4ac`, `vehicle.cpp:6228`).
///
/// `mode` mirrors retail `g_bp67a4a8`:
/// - `2`: axial-constrained output `(v_a, 0, w_a, 0)`
/// - `1`: axial-constrained output `(v_a, v_b, w_a, w_b)`
/// - other (`0`): unconstrained 3D joint output `(v_a, v_b, w_a, w_b)`
/// - near-singular (`|det(m516)| < 0.001`): returns `(vel_t, vel_r, spin_t, spin_r)` unchanged.
#[must_use]
pub fn body_pair_impulse(req: &ExactJointRequest, mode: i32) -> ExactJointResponse {
    let ma = req.tractor_mass;
    let mb = req.trailer_mass;
    let ra = req.r_t;
    let rb = req.r_r;
    let va = req.vel_t;
    let vb = req.vel_r;
    let wa = req.spin_t;
    let wb = req.spin_r;

    let m96 = req.inv_mat_t.scale_columns(req.inertia_t);
    let m48 = req.inv_mat_r.scale_columns(req.inertia_r);
    let m864 = m96.mul_mat(&req.mat_t);
    let m456 = m48.mul_mat(&req.mat_r);
    let m756 = m864.inverse();
    let m1104 = m456.inverse();
    let m708 = bp_cross_rows(ra);
    let m804 = bp_cross_rows(rb);

    let v1164 = rotate_dir_mat(&m756, wa);
    let v1140 = rotate_dir_mat(&m1104, wb);
    let v1228 = (v1164.cross(ra) + va).scale(ma);
    let v1240 = (v1140.cross(rb) + vb).scale(mb) + v1228;
    let sum = f64::from(ma) + f64::from(mb);
    let v1188 = Vec3::new(
        (f64::from(v1240.x) / sum) as f32,
        (f64::from(v1240.y) / sum) as f32,
        (f64::from(v1240.z) / sum) as f32,
    );
    let sumf = sum as f32;

    let m288 = m864.mul_mat(&m1104);
    let m756_b = m288.mul_mat(&m804);
    let m240 = m756_b.scale_rows(mb);
    let m144 = m708.scale_rows(ma);
    let m516 = m144.sub_rows(&m240);
    if m516.determinant().abs() < HITCH_DET_EPS {
        return ExactJointResponse {
            out_vel_t: va,
            out_vel_r: vb,
            out_spin_t: wa,
            out_spin_r: wb,
        };
    }

    let m336 = m516.inverse();
    let v1152 = va.scale(ma) + vb.scale(mb);
    let v1056 = wa + wb;
    let v1252 = rotate_dir_mat(&m1104, v1056).cross(rb).scale(mb);
    let v948 = (v1188.scale(sumf) - v1152) - v1252;
    let v960 = rotate_dir_mat(&m336, v948);
    let v1128 = rotate_dir_mat(&m1104, rotate_dir_mat(&m864, v960));
    let v900 = rotate_dir_mat(&m1104, v1056) - v1128;
    let v1008 = v1188 - v960.cross(ra);
    let v1032 = v1188 - v900.cross(rb);
    let v924 = rotate_dir_mat(&m864, v960);
    let v996 = rotate_dir_mat(&m456, v900);

    if mode != 1 && mode != 2 {
        return ExactJointResponse {
            out_vel_t: v1008,
            out_vel_r: v1032,
            out_spin_t: v924,
            out_spin_r: v996,
        };
    }

    let inv = (1.0_f64 / f64::from(mb)) as f32;
    let v1044 = ra.normalized();
    let m144_2 = m864.mul_mat(&m1104).mul_mat(&m804);
    let mut m636 = m708
        .scale_rows((f64::from(inv) * f64::from(ma)) as f32)
        .sub_rows(&m144_2);
    m636.m[2] = v1044.x;
    m636.m[5] = v1044.y;
    m636.m[8] = v1044.z;
    let m384 = m636.inverse();

    let v648 = (v1152 - v1188.scale(ma)).scale(inv);
    let v660 = rotate_dir_mat(&m1104, v1056).cross(rb);
    let v876 = (v1188 - v648) - v660;
    let v1020 = Vec3::new(v876.x, v876.y, v1164.dot(v1044) as f32);
    let v984 = rotate_dir_mat(&m384, v1020);
    let v816 = rotate_dir_mat(&m1104, v1056 - rotate_dir_mat(&m864, v984));
    let v1176 = v1188 - v984.cross(ra);
    let v888 = (v1152 - v1176.scale(ma)) / mb;
    let v1116 = rotate_dir_mat(&m864, v984);
    let v972 = rotate_dir_mat(&m456, v816);

    if mode == 2 {
        ExactJointResponse {
            out_vel_t: v1176,
            out_vel_r: Vec3::ZERO,
            out_spin_t: v1116,
            out_spin_r: Vec3::ZERO,
        }
    } else {
        ExactJointResponse {
            out_vel_t: v1176,
            out_vel_r: v888,
            out_spin_t: v1116,
            out_spin_r: v972,
        }
    }
}

// ---------------------------------------------------------------------------
// Pointer-free `vehicle_seam.h` snapshot PODs
// ---------------------------------------------------------------------------

/// Pointer-free Oracle v2 player-car snapshot (`OraclePlayerCarSnapshot`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct OraclePlayerCarSnapshot {
    pub has_car: bool,
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub angvel: [f32; 3],
    pub fwd: [f32; 3],
    pub up: [f32; 3],
    pub fuel: f32,
    pub wear: f32,
}

/// Pointer-free HUD lights/ramps snapshot (`VehicleHudLightsSnapshot`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VehicleHudLightsSnapshot {
    pub has_cab: bool,
    pub cab_type: i32,
    pub flags_15508: u8,
    pub i15504: i32,
    pub i15512: i32,
    pub f15552: f32,
    pub ramp_16060: f32,
    pub ramp_16164: f32,
    pub ramp_16216: f32,
}

/// Pointer-free dashboard telemetry snapshot (`VehicleDashSnapshot`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VehicleDashSnapshot {
    pub has_car: bool,
    pub has_cab: bool,
    pub cab_type: i32,
    pub player: Option<PlayerId>,
    pub vel: [f32; 3],
    pub i21020: i32,
    pub gear_20996: i32,
    pub auto_21024: i32,
    pub rpm_20968: f32,
    pub fuel_20988: f32,
    pub wear_20992: f32,
}

/// Pointer-free bullet kinematics snapshot (`VehicleBulletKinematics`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VehicleBulletKinematics {
    pub vel: [f32; 3],
    pub ang_vel_440: [f32; 3],
    pub ang_vel_428: [f32; 3],
    pub mass_3268: f32,
    pub ramp_21256_val: f64,
}

/// Pointer-free water immersion snapshot (`VehicleWaterSnapshot`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VehicleWaterSnapshot {
    pub has_cab: bool,
    pub in_water_flag: i32,
    pub dead_flag: i32,
    pub water_depth: f32,
    pub wheel_water_surf: i32,
}

/// Pointer-free developer-menu debug row (`VehicleDebugRow`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VehicleDebugRow {
    pub model_group: i32,
    pub resource_id: i32,
    pub is_copter: bool,
    pub player: Option<PlayerId>,
    pub vel: [f32; 3],
}

// ---------------------------------------------------------------------------
// Owned `VehicleState`, `CarModelRuntime`, and auxiliary structs
// ---------------------------------------------------------------------------

/// Retail vehicle vtable subclass kind (`vcall[1]`: `0`=standard, `1`=tractor, `2`=trailer).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(i32)]
pub enum VehicleKind {
    #[default]
    Standard = 0,
    Tractor = 1,
    Trailer = 2,
}

impl VehicleKind {
    #[must_use]
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

/// Retail cab step virtual dispatch kind (`cab->vcall[0]`: `TruckCarPhys` vs `TruckCarFx`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CabDispatchKind {
    #[default]
    PhysicsOnly,
    AiDriver,
}

/// Runtime per-car-type model geometry & switch handles (`g_carModels[80]`, separate from
/// the 35-slot `CarModelCatalog`).
#[derive(Debug, Clone, PartialEq)]
pub struct CarModelRuntime {
    pub body_frame_704: Mat3x4,
    pub body_frame_inv_752: Mat3x4,
    pub cg_offset_800: Vec3,
    pub wheel_frames_272: [Mat3x4; MAX_WHEELS],
    pub sub_group_switch_72: HostNodeHandle,
    pub switch_264: HostNodeHandle,
    pub siren_switch_1064: HostNodeHandle,
    pub point_pos_a_1076: [Vec3; 3],
    pub has_cluster_984: [bool; 6],
    pub cluster_ref_counts_1008: [i32; 6],
    /// Whether `bodyNode->name` starts with `"bmwM5"` (4 chars, case-insensitive; `vehicle.cpp:12279`).
    pub body_node_is_bmw_m5: bool,
    /// Bounding sphere radius of `bodyNode` (`bodyNode->sphereU[3]`, `vehicle.cpp:3125,12256`).
    pub body_node_radius: f32,
}

impl Default for CarModelRuntime {
    fn default() -> Self {
        Self {
            body_frame_704: Mat3x4::IDENTITY,
            body_frame_inv_752: Mat3x4::IDENTITY,
            cg_offset_800: Vec3::ZERO,
            wheel_frames_272: [Mat3x4::IDENTITY; MAX_WHEELS],
            sub_group_switch_72: HostNodeHandle::NULL,
            switch_264: HostNodeHandle::NULL,
            siren_switch_1064: HostNodeHandle::NULL,
            point_pos_a_1076: [Vec3::ZERO; 3],
            has_cluster_984: [false; 6],
            cluster_ref_counts_1008: [0; 6],
            body_node_is_bmw_m5: false,
            body_node_radius: 2.5,
        }
    }
}

/// Owned cargo hold state (`Obj556670`, wrapping [`CargoHoldState`]).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VehicleCargoHold {
    pub pos_0: Vec3,
    pub type_cap_12: f32,
    pub state: CargoHoldState,
    pub active_44: i32,
    pub param_a_48: f32,
    pub param_b_52: f32,
    pub param_c_56: f32,
}

impl VehicleCargoHold {
    /// Retail `Obj556670_Init` (`vehicle.cpp:603`): reads hold capacity at `g_carTypes + 176`
    /// (offset `+272` in the 2416-byte `CarTypeRecord`, stored in `base_cost`).
    pub fn init_from_type(&mut self, rec: &CarTypeRecord) {
        *self = Self::default();
        self.type_cap_12 = rec.base_cost;
        self.state.cap2_16 = rec.base_cost;
        self.pos_0 = v3(rec.cargo_center_288);
    }

    /// Retail `Obj556a30_Clear` (`vehicle.cpp:627`).
    pub fn clear(&mut self) {
        self.state.level2_24 = 0.0;
        self.state.flag_40 = 0;
        self.state.level1_36 = 0.0;
        self.state.buf2_32 = 0.0;
    }

    /// Retail `Obj556740_Stop` (`vehicle.cpp:634`).
    pub fn stop(&mut self) {
        if self.state.level2_24 > 0.0 {
            self.clear();
        }
        self.active_44 = 0;
        self.param_a_48 = 0.0;
        self.param_b_52 = 0.0;
        self.param_c_56 = 0.0;
        self.state.cap1_20 = 0.0;
        self.state.cap2_16 = 0.0;
    }

    /// Retail `Obj5566e0_Start` (`vehicle.cpp:645`).
    pub fn start(&mut self, a: f32, b: f32, c: f32) {
        if self.active_44 != 0 {
            self.stop();
        }
        self.param_a_48 = a;
        self.active_44 = 1;
        self.state.cap2_16 = self.type_cap_12 - a;
        self.param_b_52 = b;
        self.param_c_56 = c;
        self.state.level2_24 = 0.0;
        self.state.buf2_32 = self.state.floor2_28;
        self.state.level1_36 = 0.0;
        self.state.cap1_20 = b * c;
    }

    #[inline]
    pub fn tanks_fill(&mut self, a: &mut f32, b: &mut f32) -> i32 {
        tanks_fill(&mut self.state, a, b)
    }

    #[inline]
    pub fn limit_share(&mut self, a: &mut f32, b: &mut f32) -> i32 {
        limit_share(&mut self.state, a, b)
    }

    #[inline]
    pub fn take(&mut self, t: f32, a: &mut f32, b: &mut f32) {
        cargo_take(&mut self.state, t, a, b);
    }
}

/// Owned fire / explosion / flasher effect state (`TruckCar::effect21568`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarEffectState {
    pub active_0: i32,
    /// Per-fire `Lamp_Flash` guard (`CarEffect32::i0`, cleared when not in state 1/2).
    pub flash_stage_0: i32,
    /// Start timestamp (`CarEffect32::f4`, `Game_Time()`).
    pub timer_4: f32,
    /// Stop timestamp (`CarEffect32::f8`, `Game_Time()` when entering state 4).
    pub stop_time_8: f32,
    /// Burnout timestamp (`CarEffect32::f12`, `Game_Time()` when entering state 3).
    pub burnout_time_12: f32,
    /// Elapsed seconds in current state (`pb20+8`, fed into `car_effect_curve`).
    pub elapsed_8: f32,
    pub state_10176: i32,
    pub has_flasher: bool,
    pub burn_scale_28: f32,
}

impl Default for CarEffectState {
    fn default() -> Self {
        Self {
            active_0: 0,
            flash_stage_0: 0,
            timer_4: 0.0,
            stop_time_8: 0.0,
            burnout_time_12: 0.0,
            elapsed_8: 0.0,
            state_10176: 0,
            has_flasher: false,
            burn_scale_28: 0.2,
        }
    }
}

impl CarEffectState {
    /// Retail `Obj5498b0_Init` (`vehicle.cpp:464`).
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Retail `CarEffect_Start` (`vehicle.cpp`): ignores re-entry when already active,
    /// records `burn_scale_28 = t + 0.2`, sets `state_10176 = 1`, and stamps `timer_4 = Game_Time()`.
    ///
    /// Returns `true` strictly on the initial `0 -> 1` ignition transition (`DEV-054`).
    pub fn start(&mut self, t: f32, now: f32) -> bool {
        if self.state_10176 != 0 {
            return false;
        }
        self.active_0 = 1;
        self.flash_stage_0 = 0;
        self.burn_scale_28 = (f64::from(t) + 0.2) as f32;
        self.state_10176 = 1;
        self.timer_4 = now;
        self.elapsed_8 = 0.0;
        true
    }

    /// Retail `Flasher_StepLight` (`vehicle.cpp`): updates elapsed time (`pb20+8`),
    /// clears `flash_stage_0` when not burning, and handles state `1|2 -> 3` and `4 -> 0` timeouts.
    pub fn step_light(&mut self, now: f64, burn_duration: f32) {
        let mut el = 0.0_f32;
        if self.state_10176 != 1 && self.state_10176 != 2 {
            self.flash_stage_0 = 0;
        } else {
            el = (now - f64::from(self.timer_4)) as f32;
            if el > burn_duration {
                self.state_10176 = 3;
                self.burnout_time_12 = now as f32;
                self.has_flasher = false;
            }
        }
        if self.state_10176 == 4 {
            el = (now - f64::from(self.stop_time_8)) as f32;
            if el > 5.0 {
                self.state_10176 = 0;
            }
        }
        match self.state_10176 {
            1 | 2 => el = (now - f64::from(self.timer_4)) as f32,
            4 => el = (now - f64::from(self.stop_time_8)) as f32,
            3 => el = (now - f64::from(self.burnout_time_12)) as f32,
            _ => {}
        }
        self.elapsed_8 = el;
    }

    /// Retail `CarEffect_StartFlasher`.
    pub fn start_flasher(&mut self) {
        self.has_flasher = true;
    }

    /// Retail `CarEffect_End`.
    pub fn end(&mut self, next_state: i32) {
        self.active_0 = 0;
        self.flash_stage_0 = 0;
        self.state_10176 = next_state;
        self.elapsed_8 = 0.0;
        self.has_flasher = false;
    }

    /// Retail `Vehicle_IsBurningOrExploded` (`vehicle_seam.cpp:625`).
    #[must_use]
    #[inline]
    pub const fn is_burning_or_exploded(&self) -> bool {
        self.state_10176 != 0 || self.active_0 != 0 || self.has_flasher
    }

    /// Evaluates intensity curve (`CarEffect_Curve`) from elapsed time (`pb20+8`).
    #[must_use]
    #[inline]
    pub fn curve(&self) -> (f32, f32, f64) {
        car_effect_curve(self.elapsed_8, self.state_10176)
    }
}

/// One of the 11 hit-event slots on `TruckCar` (`21608`, `21652`, `21784`, `21828`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VehicleHitSlot {
    pub active: i32,
    pub point: Vec3,
    pub strength: f32,
    pub stamp: f32,
}

/// Collision-fault & engine-kill recovery state (`Car_GiveWay` / `Car_54efd0` / `Car_54f000`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GiveWayState {
    pub fault_20596: i32,
    pub pending_20600: i32,
    pub cooldown_20604: i32,
    pub engine_alive_20608: i32,
    pub fault_time_20612: f32,
    pub cooldown_dur_20616: f32,
    pub engine_kill_time_20620: f32,
    pub engine_recover_dur_20624: f32,
    pub fault_amount_20628: f32,
    pub other_body_20632: Option<MoverId>,
    pub fire_contact_timer_20524: f32,
    /// Deviation DEV-023: continuous exposure seconds inside a burning gas pump's flame zone.
    pub fire_zone_exposure_secs: f32,
    /// Deviation DEV-023: last `game_time()` when `CarSceneEvent::FireZone` was evaluated.
    pub fire_zone_last_time: f64,
}

impl Default for GiveWayState {
    fn default() -> Self {
        Self {
            fault_20596: 0,
            pending_20600: 0,
            cooldown_20604: 0,
            engine_alive_20608: 1,
            fault_time_20612: 0.0,
            cooldown_dur_20616: 10.0,
            engine_kill_time_20620: 0.0,
            engine_recover_dur_20624: 60.0,
            fault_amount_20628: 0.0,
            other_body_20632: None,
            fire_contact_timer_20524: 0.0,
            fire_zone_exposure_secs: 0.0,
            fire_zone_last_time: f64::NEG_INFINITY,
        }
    }
}

/// Tractor/trailer hitch state tail (`TruckCar +21880..`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VehicleHitchState {
    pub i21884: i32,
    pub i21888: i32,
    /// Detach state machine (`-1`=pull-in, `0`=snapped, `1`=just detached, `2`=pushing off).
    pub state_21892: i64,
    pub hitch_pos: Vec3,
    pub hitch_ang: Vec3,
    pub saved_vel: Vec3,
    pub saved_spin: Vec3,
}

/// Sleep check snapshot cache (`TruckCar +20528..+20584`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VehicleSleepCache {
    pub throttle_20528: f32,
    pub steer_20532: f32,
    pub brake_20536: f32,
    pub gear_20540: i32,
    pub flag_20544: i32,
    pub sync_pos_20548: [f32; 3],
    pub pos_20560: [f32; 3],
    pub vel_20572: [f32; 3],
    pub spin_20584: [f32; 3],
}

/// One entry in the 50-slot `Car_History` ring (`10940..18540`).
#[derive(Debug, Clone, PartialEq)]
pub struct VehicleHistoryEntry {
    pub a: i32,
    pub b: i32,
    pub d: i32,
    pub c: i32,
    pub m1: Mat3x4,
    pub m2: Mat3x4,
    pub v1: Vec3,
    pub v2: Vec3,
    pub v3: Vec3,
    pub trail_room: HostNodeHandle,
    pub room_name: String,
}

impl Default for VehicleHistoryEntry {
    fn default() -> Self {
        Self {
            a: 0,
            b: 0,
            d: 0,
            c: 0,
            m1: Mat3x4::IDENTITY,
            m2: Mat3x4::IDENTITY,
            v1: Vec3::ZERO,
            v2: Vec3::ZERO,
            v3: Vec3::ZERO,
            trail_room: HostNodeHandle::NULL,
            room_name: String::new(),
        }
    }
}

/// 50-entry circular vehicle history ring (`Car_History`, `vehicle.cpp:1234`).
#[derive(Debug, Clone, PartialEq)]
pub struct VehicleHistoryRing {
    pub head_10936: usize,
    pub entries: Vec<VehicleHistoryEntry>,
}

impl Default for VehicleHistoryRing {
    fn default() -> Self {
        Self {
            head_10936: 0,
            entries: vec![VehicleHistoryEntry::default(); VEHICLE_HISTORY_LEN],
        }
    }
}

impl VehicleHistoryRing {
    pub fn reset(&mut self) {
        self.head_10936 = 0;
        for e in &mut self.entries {
            *e = VehicleHistoryEntry::default();
        }
    }

    #[must_use]
    pub fn get_back(&self, back: usize) -> Option<&VehicleHistoryEntry> {
        if back >= VEHICLE_HISTORY_LEN || self.entries.len() < VEHICLE_HISTORY_LEN {
            return None;
        }
        let idx = (self.head_10936 + VEHICLE_HISTORY_LEN - back) % VEHICLE_HISTORY_LEN;
        self.entries.get(idx)
    }
}

/// Complete pointer-free pure-Rust simulation state for one live `TruckCar`.
#[derive(Debug, Clone, PartialEq)]
pub struct VehicleState {
    pub kind: VehicleKind,
    pub cab_dispatch: CabDispatchKind,
    pub body: MoverId,
    pub cab: Option<CabId>,
    pub player: Option<PlayerId>,
    pub copter: Option<CopterId>,
    /// On a `Tractor`: its hitched `Trailer`. On a `Trailer`: back-link to its towing `Tractor`.
    pub hitch_partner: Option<TruckCarId>,
    pub car_type: i32,
    pub sub_model_20396: i32,
    pub i9544: i32,
    pub i9548: i32,
    pub resource_id: i32,
    pub base_mass_9552: f32,
    pub wheel_count_10424: i32,
    pub driven_wheels_10428: i32,
    pub extra_wheel_pos_10616: [Vec3; MAX_WHEELS],
    pub extra_wheel_local_10712: [Vec3; MAX_WHEELS],
    pub susp_travel_10584: [f32; MAX_WHEELS],
    pub wheel_mats_9652: [Mat3x4; MAX_WHEELS],
    pub lamp_wheel_idx_20400: [i32; 4],
    pub mat_10036: Mat3x4,
    pub in_mode_10924: i32,
    pub look_at_node_10920: HostNodeHandle,
    pub mode_lock_20908: i32,
    pub not_towed_20936: i32,
    pub cop_kind_21880: i32,
    pub anchor_offset_21040: Vec3,
    pub rest_height_21048: f32,
    pub eye_height_20296: f32,
    pub eye_height_flag_20904: i32,
    pub sync: AiVehicleSync,
    pub sync_flags_20900: u32,
    pub sync_light_20856: i32,
    pub sync_light_20860: i32,
    pub sync_wheel_flags_20864: [i32; 9],
    pub spray_time_10824: [f32; MAX_WHEELS],
    pub spray_state_10856: [i32; MAX_WHEELS],
    pub sync_ground_plane_20812: [i32; 11],
    pub sync_gravity_20724: Vec3,
    pub sync_steer_20736: f32,
    pub sync_wheel_comp_20740: [f32; MAX_WHEELS],
    pub sync_wheel_ang_20772: [f32; MAX_WHEELS],
    pub sync_room: HostNodeHandle,
    pub sync_lights_night_20916: i32,
    pub sync_siren_20924: i32,
    pub sync_flag_20928: i32,
    pub sync_flag_20852: i32,
    pub net_flags_10164: u32,
    pub net_mode_10168: u8,
    pub net_steer_10180: i8,
    pub net_wear_10416: f32,
    pub net_non_player_size_10088: i32,
    pub net_player_size_10092: i32,
    pub packed_net_state: [u8; 60],
    pub speed_20960: f32,
    pub launch_speed_20964: f32,
    pub rpm_20968: f32,
    pub rpm2_20972: f32,
    pub torque_rpm_20976: f32,
    pub odo_20980: f32,
    pub throttle_20984: f32,
    pub fuel_20988: f32,
    pub wear_20992: f32,
    pub gear_20996: i32,
    pub flag_21000: i32,
    pub random_step_21004: i32,
    pub puncture_21008: i32,
    pub engine_state_21012: i32,
    pub gearbox_wear_21016: i32,
    pub flag_21020: i32,
    pub auto_21024: i32,
    pub flag_21028: i32,
    pub skid_21032: f32,
    pub skid_21036: f32,
    /// Copter teardown resource slot offset (`car+20948`, saved under `id + 300_000` in `Vehicle_Destruct`).
    pub copter_res_id_20948: i32,
    /// Pending `Car_LampShadows` refresh trigger (`car+10580`).
    pub lamp_shadow_dirty_10580: i32,
    /// Hide/mirror render flag (`car+9616`, checked by `Car_Draw`/`Car_LampShadows`).
    pub hidden_flag_9616: i32,
    /// Re-entrant draw guard (`car+3572`, set during `Car_ApplySettings`).
    pub draw_guard_3572: i32,
    /// Siren light animation state (`car+20508..20520`).
    pub siren_offset_20508: f32,
    pub siren_phase_20512: f32,
    pub beacon_angle_20516: f32,
    pub siren_active_20520: i32,
    /// Per-car light switch handles (`car+20500`, `car+20504`).
    pub cab_light_switch_20500: HostNodeHandle,
    pub extra_switch_20504: HostNodeHandle,
    /// Guest net wheel IDs & angles (`car+10181`, `car+10192`, unpacked by `NetVehIn_Get`).
    pub net_wheel_ids_10181: [u8; MAX_WHEELS],
    pub net_wheel_angles_10192: [f32; MAX_WHEELS],
    /// Per-lamp flicker phase (`car+20456`, updated by `Car_LampShadows`).
    pub lamp_flicker_phase_20456: [f64; 4],
    /// History ring sampling interval, last timestamp, and 5-frame stability window (`10928`, `10932`, `20192`).
    pub hist_interval_10928: f32,
    pub hist_last_time_10932: f32,
    pub hist_stable_flags_20192: [i32; 5],
    pub rock_x_20308: f32,
    pub rock_y_20312: f32,
    pub i20316: i32,
    pub i20320: i32,
    pub i20324: i32,
    pub i20328: i32,
    pub i4000: i32,
    pub f5160_road_half_w: f32,
    pub f5164_speed_limit: f32,
    pub v5168_road_pt: Vec3,
    pub v5180_road_side: Vec3,
    pub v5192_road_tan: Vec3,
    pub i5204_not_place: i32,
    pub probe_front_20332: Vec3,
    pub probe_rear_20344: Vec3,
    pub probe_world_front_20356: Vec3,
    pub probe_world_rear_20368: Vec3,
    pub cargo_dirty_20304: i32,
    pub i21052: [i32; 25],
    pub i21120: [i32; MAX_WHEELS],
    pub i21452: i32,
    pub half_damage_21556: i32,
    pub spark_flag_10808: i32,
    pub spark_pt_10812: Vec3,
    pub dust_rumble_10224: [f32; MAX_WHEELS],
    pub reset_mat_20212: Mat3x4,
    pub reset_room_20260: String,
    pub weights_10432: [f32; VEHICLE_WEIGHT_COUNT],
    pub ramps_21152: [ControlRamp; VEHICLE_RAMP_COUNT],
    pub cargo_hold: VehicleCargoHold,
    pub effect_21568: CarEffectState,
    pub hit_slots: [VehicleHitSlot; VEHICLE_HIT_SLOTS],
    pub give_way: GiveWayState,
    pub sleep_cache: VehicleSleepCache,
    /// Pending event-29 speed cap (`rec21872`) and previous record (`rec21876`).
    pub event29_pending: Option<(i32, f32)>,
    pub event29_prev: Option<(i32, f32)>,
    pub hitch: VehicleHitchState,
    pub history_ring: VehicleHistoryRing,
    /// Per-wheel lamp contact state (`b10273`, `lampFlag10274`, `f10280`, `lampPos10284`, `lampDir10332`).
    pub lamp_mask_10273: u8,
    pub lamp_flag_10274: [u8; 4],
    pub lamp_base_z_10280: f32,
    pub lamp_pos_10284: [Vec3; 4],
    pub lamp_dir_10332: [Vec3; 4],
}

impl VehicleState {
    pub(super) fn new(kind: VehicleKind, body: MoverId, car_type: i32, resource_id: i32) -> Self {
        Self {
            kind,
            cab_dispatch: CabDispatchKind::PhysicsOnly,
            body,
            cab: None,
            player: None,
            copter: None,
            hitch_partner: None,
            car_type,
            sub_model_20396: 0,
            i9544: 0,
            i9548: 0,
            resource_id,
            base_mass_9552: 1000.0,
            wheel_count_10424: 4,
            driven_wheels_10428: 4,
            extra_wheel_pos_10616: [Vec3::ZERO; MAX_WHEELS],
            extra_wheel_local_10712: [Vec3::ZERO; MAX_WHEELS],
            susp_travel_10584: [0.0; MAX_WHEELS],
            wheel_mats_9652: [Mat3x4::IDENTITY; MAX_WHEELS],
            lamp_wheel_idx_20400: [0, 1, 2, 3],
            mat_10036: Mat3x4::IDENTITY,
            in_mode_10924: 0,
            look_at_node_10920: HostNodeHandle::NULL,
            mode_lock_20908: 0,
            not_towed_20936: 1,
            cop_kind_21880: 0,
            anchor_offset_21040: Vec3::ZERO,
            rest_height_21048: 0.0,
            eye_height_20296: 0.0,
            eye_height_flag_20904: 0,
            sync: AiVehicleSync {
                mat_20640: Mat3x4::IDENTITY,
                ..AiVehicleSync::default()
            },
            sync_flags_20900: 328,
            sync_light_20856: 0,
            sync_light_20860: 0,
            sync_wheel_flags_20864: [0; 9],
            spray_time_10824: [0.0; MAX_WHEELS],
            spray_state_10856: [-1; MAX_WHEELS],
            sync_ground_plane_20812: [0; 11],
            sync_gravity_20724: Vec3::new(0.0, 0.0, -GRAVITY_9_8_F32),
            sync_steer_20736: 0.0,
            sync_wheel_comp_20740: [0.0; MAX_WHEELS],
            sync_wheel_ang_20772: [0.0; MAX_WHEELS],
            sync_room: HostNodeHandle::NULL,
            sync_lights_night_20916: 0,
            sync_siren_20924: 0,
            sync_flag_20928: 0,
            sync_flag_20852: 0,
            net_flags_10164: 0,
            net_mode_10168: 3,
            net_steer_10180: 0,
            net_wear_10416: 0.0,
            net_non_player_size_10088: 36,
            net_player_size_10092: 46,
            packed_net_state: [0; 60],
            speed_20960: 0.0,
            launch_speed_20964: 0.0,
            rpm_20968: 0.0,
            rpm2_20972: 0.0,
            torque_rpm_20976: 1000.0,
            odo_20980: 0.0,
            throttle_20984: 0.0,
            fuel_20988: 1.0,
            wear_20992: 0.0,
            gear_20996: 1,
            flag_21000: 0,
            random_step_21004: 0,
            puncture_21008: 0,
            engine_state_21012: 0,
            gearbox_wear_21016: 0,
            flag_21020: 0,
            auto_21024: 1,
            flag_21028: 0,
            skid_21032: 0.0,
            skid_21036: 0.0,
            copter_res_id_20948: -1000,
            lamp_shadow_dirty_10580: 0,
            hidden_flag_9616: 0,
            draw_guard_3572: 0,
            siren_offset_20508: 0.0,
            siren_phase_20512: 0.0,
            beacon_angle_20516: 0.0,
            siren_active_20520: 0,
            cab_light_switch_20500: HostNodeHandle::NULL,
            extra_switch_20504: HostNodeHandle::NULL,
            net_wheel_ids_10181: [0; MAX_WHEELS],
            net_wheel_angles_10192: [0.0; MAX_WHEELS],
            lamp_flicker_phase_20456: [0.0; 4],
            hist_interval_10928: 0.25,
            hist_last_time_10932: 0.0,
            hist_stable_flags_20192: [0; 5],
            rock_x_20308: 0.0,
            rock_y_20312: 0.0,
            i20316: 0,
            i20320: 0,
            i20324: 0,
            i20328: 1,
            i4000: 0,
            f5160_road_half_w: 0.0,
            f5164_speed_limit: 0.0,
            v5168_road_pt: Vec3::ZERO,
            v5180_road_side: Vec3::ZERO,
            v5192_road_tan: Vec3::ZERO,
            i5204_not_place: 0,
            probe_front_20332: Vec3::ZERO,
            probe_rear_20344: Vec3::ZERO,
            probe_world_front_20356: Vec3::ZERO,
            probe_world_rear_20368: Vec3::ZERO,
            cargo_dirty_20304: 0,
            i21052: [0; 25],
            i21120: [0; MAX_WHEELS],
            i21452: 0,
            half_damage_21556: 0,
            spark_flag_10808: 0,
            spark_pt_10812: Vec3::ZERO,
            dust_rumble_10224: [0.0; MAX_WHEELS],
            reset_mat_20212: Mat3x4::IDENTITY,
            reset_room_20260: String::new(),
            weights_10432: mass_shares(8),
            ramps_21152: [ControlRamp::new(); VEHICLE_RAMP_COUNT],
            cargo_hold: VehicleCargoHold::default(),
            effect_21568: CarEffectState::default(),
            hit_slots: [VehicleHitSlot::default(); VEHICLE_HIT_SLOTS],
            give_way: GiveWayState::default(),
            sleep_cache: VehicleSleepCache::default(),
            event29_pending: None,
            event29_prev: None,
            hitch: VehicleHitchState::default(),
            history_ring: VehicleHistoryRing::default(),
            lamp_mask_10273: 0,
            lamp_flag_10274: [0; 4],
            lamp_base_z_10280: -0.5,
            lamp_pos_10284: [Vec3::ZERO; 4],
            lamp_dir_10332: [Vec3::ZERO; 4],
        }
    }

    /// Retail `Car_556650`: eye height offset when `eye_height_flag_20904 != 0`.
    #[must_use]
    #[inline]
    pub const fn eye_height_556650(&self) -> f32 {
        if self.eye_height_flag_20904 != 0 {
            self.eye_height_20296
        } else {
            0.0
        }
    }
}

/// Retail vehicle & hitch global configuration owned by [`super::VehicleFleet`].
#[derive(Debug, Clone, PartialEq)]
pub struct VehicleGlobals {
    /// `g_6796b0` global vehicle behavior bitmask (bit 0=step enabled, bit 1=road gate,
    /// bit 2=force mode 2, bit 3=apply placement).
    pub flags_6796b0: u32,
    /// `g_6796c4` fire fuel-drain divisor.
    pub fire_drain_div_6796c4: f32,
    /// `g_6796cc` body rock smoothing base.
    pub rock_smooth_6796cc: f32,
    /// `g_6796d0` / `g_6796d4` body rock clamp limits.
    pub rock_lim_x_6796d0: f32,
    pub rock_lim_y_6796d4: f32,
    /// `g_bp67a4a8` exact joint impulse output mode (`0`/`1`/`2`).
    pub pair_impulse_mode_67a4a8: i32,
    /// `g_67a4b0` hitch yaw bend deadzone (radians).
    pub hitch_yaw_limit_67a4b0: f32,
    /// `g_67a4b4` hitch roll bend deadzone (radians).
    pub hitch_roll_limit_67a4b4: f32,
    /// `g_67a4b8` hitch combined inertia factor.
    pub hitch_inertia_k_67a4b8: f32,
    /// `g_6ef2cc` hitch tangential velocity damping gain.
    pub hitch_damp_k_6ef2cc: f32,
    /// `g_6ef2d0` enable hitch roll/pitch limit damping.
    pub hitch_roll_limit_enabled_6ef2d0: bool,
    /// `g_6ef1f0` copter cluster refcount.
    pub copter_cluster_ref_6ef1f0: i32,
    /// `g_6961f8` tire trail FX enabled.
    pub trails_enabled_6961f8: bool,
    /// `g_6ef200` suppress scrape sparks.
    pub suppress_sparks_6ef200: bool,
    /// `g_6ef210..6ef248` (`Cars_ResetGlobals`).
    pub perf_counters_6ef210: [i32; 12],
}

impl Default for VehicleGlobals {
    fn default() -> Self {
        // Retail `.data`/`.bss` values (`6796b0..6796dc`, `67a4a8..67a4b8`, `6ef2cc..6ef2d0`).
        Self {
            flags_6796b0: 3,
            fire_drain_div_6796c4: f32::from_bits(0x4270_0000), // 60.0
            rock_smooth_6796cc: f32::from_bits(0x3f19_999a),    // 0.6
            rock_lim_x_6796d0: f32::from_bits(0x3db2_b8c2),     // 5 deg (0.08726646)
            rock_lim_y_6796d4: f32::from_bits(0x3db2_b8c2),     // 5 deg (0.08726646)
            pair_impulse_mode_67a4a8: 1,
            hitch_yaw_limit_67a4b0: f32::from_bits(0x4016_cbe4), // 135 deg (2.3561945)
            hitch_roll_limit_67a4b4: f32::from_bits(0x3e32_b8c2), // 10 deg (0.17453292)
            hitch_inertia_k_67a4b8: f32::from_bits(0x3f00_0000), // 0.5
            hitch_damp_k_6ef2cc: 0.0,
            hitch_roll_limit_enabled_6ef2d0: false,
            copter_cluster_ref_6ef1f0: 0,
            trails_enabled_6961f8: true,
            suppress_sparks_6ef200: false,
            perf_counters_6ef210: [0; 12],
        }
    }
}
