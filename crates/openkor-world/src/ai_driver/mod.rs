//! Pure-Rust owned AI traffic driver, road-following lane/gear planner,
//! hit-law/route sync, and police cruiser controller (`#![forbid(unsafe_code)]`,
//! Stage `4b-7b2-3a`).
//!
//! Directly composes [`TruckCore`] (`cabs`, `fleet`, `catalog`, `weather`,
//! `copters`, `histories`, `startup`), [`openkor_ai::world::AiWorld`], and
//! [`openkor_physics::ai_driver`] kernels with 1:1 `src/truck/effects.cpp` /
//! parity and zero FFI callbacks.

use openkor_ai::host::AiHost;
use openkor_ai::ids::PlayerId;
use openkor_ai::world::AiWorld;
use openkor_math::{Mat3x4, Vec3};

use crate::catalog::{CarCatalog, CarTypeRecord};
use crate::copter::CopterId;
use crate::host::{HostNodeHandle, SceneHost, SceneQueryKind, WorldEventItem};
use crate::ids::{CabId, MoverId, TruckCarId};
use crate::truck_world::TruckCore;

mod driver_fsm;
mod law_cop;
mod steering;
#[cfg(test)]
mod tests;

pub use driver_fsm::{
    ai_car_frame, ai_car_target_speed, ai_car_target_speed_with_step, ai_driver_step, car_launch,
    effect_too_far, fx_attach_vehicle, fx_near_truck, fx_park_vehicle, fx_vehicle_near,
};
pub use law_cop::{car_hits_and_frame, cop_step, cop_step_pre_body};
pub use steering::{
    ai_look_ahead, ai_target_speed, ai_throttle_brake, cab_level_for_height, cab_set_steer_shown,
    cab_steer_from_swing, car_gear_block_mask, effect_direction, fx_lifted_matrix, fx_swing_step,
    fx_turn_rate, fx_vehicle_matrix, fx_vehicle_matrix_at, gear_choose, road_lateral_offset,
    road_turn_ahead,
};

// ---------------------------------------------------------------------------
// Shared bit-exact retail constants from `src/truck/effects.cpp`
// ---------------------------------------------------------------------------

const LR_HALF: f64 = f64::from_bits(0x3fe0_0000_0000_0000); // 0.5 (`g_lr64b6e0`)
const LR_ONE: f64 = f64::from_bits(0x3ff0_0000_0000_0000); // 1.0 (`g_lr64b670`)
const LR_NEG_ONE: f64 = f64::from_bits(0xbff0_0000_0000_0000); // -1.0 (`g_lr64ca48`)
const LR_TEN: f64 = f64::from_bits(0x4024_0000_0000_0000); // 10.0 (`g_lr64b780`)

// ---------------------------------------------------------------------------
// Headless Vehicle & Runtime State Types
// ---------------------------------------------------------------------------

/// Pointer-free handle identifying a live vehicle (`TruckCar`) across the
/// [`AiDriverHost`] seam (fulfilled directly by `VehicleFleet` in Stage `4b-7b2-3b`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct AiVehicleId(pub u64);

impl AiVehicleId {
    pub const NULL: Self = Self(0);

    #[must_use]
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != 0
    }
}

impl From<TruckCarId> for AiVehicleId {
    #[inline]
    fn from(id: TruckCarId) -> Self {
        Self(id.to_u64())
    }
}

impl TryFrom<AiVehicleId> for TruckCarId {
    type Error = ();

    #[inline]
    fn try_from(id: AiVehicleId) -> Result<Self, Self::Error> {
        Self::from_u64(id.0).ok_or(())
    }
}

/// Owned AI driver and police controller runtime globals stored on [`TruckCore`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AiDriverGlobals {
    /// Player vehicle's lateral margin outside road edge (`g_ad696348`).
    pub player_lat_margin_696348: f64,
    /// Last speeding-fine posted speed limit (`g_cp6f3488`).
    pub fine_limit_6f3488: i32,
    /// Last speeding-fine recorded player speed in km/h (`g_cp6f348c`).
    pub fine_speed_6f348c: i32,
    /// Follow-camera / demo-AI takeover flag (`g_ad696328` / `g_fx696328`).
    pub follow_flag_696328: bool,
    /// Followed AI player handle when `follow_flag_696328` is active (`g_fx6962cc`).
    pub follow_player_6962cc: Option<PlayerId>,
    /// Network/multiplayer session active flag (`CWnd6cec6c::m_1316`).
    pub net_game_1316: bool,
    /// Display/race mode (`ShellDisplayOptionsScreen::i384`; `2` = demo/arena off-road bypass).
    pub display_race_mode_384: i32,
    /// Player collision/hit cleared flag (`g_ph6f33c0`).
    pub player_hit_flag_6f33c0: i32,
    /// Last vehicle attached as active or followed (`g_fx696340`).
    pub last_attach_car_696340: Option<AiVehicleId>,
    /// AI driver step entry clock stamp (`g_ad6962c0`).
    pub clock_start_6962c0: i32,
    /// AI driver step exit clock stamp (`g_ad6962c4`).
    pub clock_end_6962c4: i32,
    /// Deferred `Car_LampShadows` request set by `cop_step` when its inner `car_body_step`
    /// needed lamp shadows (consumed by the C++ host AFTER `cop_step` returns — zero re-entry).
    pub pending_lamp_shadow_car: Option<TruckCarId>,
}

/// Mutable vehicle sync fields (`TruckCar::sync20636` + police timer/shot counters).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AiVehicleSync {
    /// Rail/world frame (`TruckCar::sync20636.f20640..f20684` as 4×3 matrix).
    pub mat_20640: Mat3x4,
    /// Rail velocity vector (`sync20636.f20688..f20696`, unit tangent * 18.0f).
    pub rail_vel_20688: Vec3,
    /// Current synced vehicle velocity (`sync20636.v20700`).
    pub vel_20700: Vec3,
    /// Synced camera eye vector (`sync20636.v20712`).
    pub cam_eye_20712: Vec3,
    /// Headlight/lamp state (`sync20636.flags20920`).
    pub flags_20920: i32,
    /// Player police warning / wanted counter (`sync20636.money20944`).
    pub warn_cnt_20944: i32,
    /// Nearest chasing cop normalized distance (`sync20636.f20952`).
    pub player_dist_20952: f32,
    /// Police car shoot/chase timer (`TruckCar::d21912`).
    pub cop_timer_21912: f64,
    /// Police car shot counter (`TruckCar::i21924`).
    pub cop_shot_21924: i32,
}

/// Read-only snapshot of a vehicle (`TruckCar`) across the [`AiDriverHost`] seam.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AiVehicleInfo {
    pub id: AiVehicleId,
    pub cab: Option<CabId>,
    pub body: MoverId,
    pub player: Option<PlayerId>,
    /// Vehicle type index into [`CarCatalog`] (`TruckCar::i10420`).
    pub car_type: i32,
    /// World resource ID (`TruckCar::body.i344`).
    pub resource_id: i32,
    /// Local anchor offset (`TruckCar::v21040`).
    pub anchor_offset_21040: Vec3,
    /// Default launch speed when detached from an AI player (`TruckCar::f20964`).
    pub launch_speed_20964: f32,
    /// True for articulated tractors (`vtable[1] == 1`).
    pub is_tractor: bool,
    /// True when a trailer is currently hitched (`towed21880 != null`).
    pub has_trailer: bool,
    /// Attached police helicopter handle (`copter21604`), if any.
    pub copter: Option<CopterId>,
    /// Police car AI role (`TruckCar::i21880`: `5` chasing, `6` stopping).
    pub cop_kind_21880: i32,
    pub sync: AiVehicleSync,
}

/// Pointer-free hit report returned by `Car_54f000` (`Car_HitsAndFrame`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AiHitInfo {
    /// Retail hit kind (`1..=6`, `0` = no hit).
    pub kind: i32,
    /// Impact severity / amount (`amount` float).
    pub amount: f32,
    /// Other vehicle when `other.i3568 == 2`.
    pub other_vehicle: Option<AiVehicleId>,
    /// Other body's resource ID (`MovingBody::i344`) when not a vehicle (`231` present, `201`/`202` scenery).
    pub other_resource_id: Option<i32>,
}

/// Output of [`road_lateral_offset`] (`Road_LateralOffset`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RoadLateralInfo {
    pub lat: f64,
    pub half_width: f64,
    pub v24: f64,
    pub flags: i32,
}

/// Output of [`road_turn_ahead`] (`Road_TurnAhead`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RoadTurnAheadInfo {
    pub turn: f64,
    pub slope: f64,
    pub left: f64,
    pub flags: i32,
}

/// Output of [`car_gear_block_mask`] (`Car_GearBlockMask`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GearBlockResult {
    pub mask: u32,
    pub follow_speed: f64,
    pub nearest_dist: f64,
}

/// Output of [`gear_choose`] (`Gear_Choose`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GearChooseResult {
    pub nearest_dist: f64,
    pub follow_speed: f64,
    pub mask: u32,
    pub flags: u32,
    pub chosen_slot: i32,
}

/// Headless host seam for AI driver and police cruiser orchestration
/// (Stage `4b-7b2-3a` pure Rust -> Stage `4b-7b2-3b` `VehicleFleet` -> Stage `4b-7b2-4` cutover).
///
/// The 9 vehicle query/mutation methods default to reading and writing
/// `core.vehicles` and `core.player_view` directly with zero aliasing.
pub trait AiDriverHost: SceneHost {
    /// Local human player's active vehicle (`PlayerView::pb616`).
    fn player_vehicle_id(&self, core: &TruckCore) -> Option<AiVehicleId> {
        core.player_view
            .validated_player_car(&core.vehicles)
            .map(AiVehicleId::from)
    }

    /// Looks up a live vehicle by world resource ID (`Resources_Get(id)->instance`).
    fn vehicle_by_resource_id(&self, core: &TruckCore, resource_id: i32) -> Option<AiVehicleId> {
        core.vehicles
            .find_by_resource_id(resource_id)
            .map(AiVehicleId::from)
    }

    /// Returns a snapshot of `vehicle`'s links and sync state.
    fn vehicle_info(&self, core: &TruckCore, vehicle: AiVehicleId) -> Option<AiVehicleInfo> {
        TruckCarId::try_from(vehicle)
            .ok()
            .and_then(|id| core.vehicles.ai_vehicle_info(id))
    }

    /// Lists all active vehicles in exact reverse-insertion order (`Obj541970_First`/`ListItem_PrevObj`).
    fn iter_active_vehicles(&self, core: &TruckCore) -> Vec<AiVehicleId> {
        core.vehicles.iter_active().map(AiVehicleId::from).collect()
    }

    /// Commits updated sync fields back to `vehicle`.
    fn update_vehicle_sync(
        &mut self,
        core: &mut TruckCore,
        vehicle: AiVehicleId,
        sync: AiVehicleSync,
    ) {
        if let Ok(id) = TruckCarId::try_from(vehicle) {
            core.vehicles.update_ai_vehicle_sync(id, sync);
        }
    }

    /// Returns vehicle health (`Car_VGetHealth`).
    fn vehicle_health(&self, core: &TruckCore, vehicle: AiVehicleId) -> f64 {
        TruckCarId::try_from(vehicle).ok().map_or(0.0, |id| {
            core.vehicles.car_health_555500(id, &core.fleet, &core.cabs)
        })
    }

    /// Returns vehicle working order in `[0.0, 1.0]` (`Car_WorkingOrder`).
    fn vehicle_working_order(&self, core: &TruckCore, vehicle: AiVehicleId) -> f64 {
        TruckCarId::try_from(vehicle)
            .ok()
            .map_or(0.0, |id| core.vehicles.car_working_order(id, &core.fleet))
    }

    /// Reads the pending collision hit on `vehicle` (`Car_54f000`).
    fn vehicle_take_hit(
        &mut self,
        core: &mut TruckCore,
        vehicle: AiVehicleId,
    ) -> Option<AiHitInfo> {
        TruckCarId::try_from(vehicle)
            .ok()
            .and_then(|id| core.vehicles.car_54f000(id, &core.fleet))
    }

    /// Consumes pending event-29 speed-cap record (`rec21872`/`rec21876`).
    ///
    /// Implementations MUST clear `rec21872` whenever `!rec21876 && event.i0 == 29`,
    /// returning `Some(v)` only when `v > 0.0 && event.i4 == 0`.
    fn vehicle_consume_event29(
        &mut self,
        core: &mut TruckCore,
        vehicle: AiVehicleId,
    ) -> Option<f32> {
        TruckCarId::try_from(vehicle)
            .ok()
            .and_then(|id| core.vehicles.consume_event29(id))
    }

    /// Pushes an event-29 record onto `vehicle`'s `rec21872`/`rec21876` two-slot shift queue.
    fn vehicle_push_event29(
        &mut self,
        core: &mut TruckCore,
        vehicle: AiVehicleId,
        flag_i4: i32,
        side: f32,
    ) {
        if let Ok(id) = TruckCarId::try_from(vehicle) {
            core.vehicles.push_event29(id, flag_i4, side);
        }
    }

    /// Enumerates world-space sharp-sphere obstacle points in `room` intersecting
    /// sphere `(center, radius)` (`Enum_56f3f0` + `Enum_56f650` + `Node_GetWorld`).
    fn query_sharp_spheres(&mut self, room: HostNodeHandle, center: Vec3, radius: f32)
    -> Vec<Vec3>;

    /// Resolves the destination room name along `from -> to` starting from `room`
    /// (`Scene_FindObject` + `Query_HitObject` -> `CluNode::name`).
    fn find_room_name_along(
        &mut self,
        room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
    ) -> Option<String>;

    /// Monotonic millisecond clock (`Tsc_Now`).
    fn tsc_now_ms(&self) -> f64;

    /// Wall/simulation timer used by `Fx_AttachVehicle` (`Timer_Now`).
    fn timer_now(&self) -> f64;

    // --- Re-entrant hooks (invoked with zero active `&mut` borrows into TruckCore/AiWorld) ---

    /// Switches vehicle mode (`Car_SetInMode`: `1` = live physics, `2` = rail/parked).
    fn set_vehicle_in_mode(&mut self, core: &mut TruckCore, vehicle: AiVehicleId, mode: i32);

    /// Steps the vehicle body for `Cop_Step` (`CarBody_Step`).
    /// Returns `true` when `Car_LampShadows` must be invoked after returning from Rust.
    fn step_vehicle_body(
        &mut self,
        core: &mut TruckCore,
        ai: &mut AiWorld,
        vehicle: AiVehicleId,
    ) -> bool;

    /// Dispatches a police radio command (`Copter_RadioCommand`).
    fn on_radio_command(&mut self, core: &mut TruckCore, ai: &mut AiWorld, cmd: i32);

    /// Fires a police bullet ray (`Bullet_Fly`).
    #[allow(clippy::too_many_arguments)]
    fn bullet_fly(
        &mut self,
        core: &mut TruckCore,
        ai: &mut AiWorld,
        room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
        skip_body: MoverId,
        power: f32,
    );

    // --- Optional diagnostic & FX hooks (default no-op for lean headless hosts) ---

    /// Mirrors speeding-ticket limit/speed globals (`g_6f3488`, `g_6f348c`) to the C++ HUD notice.
    fn on_speed_fine(&mut self, _limit: i32, _speed: i32) {}

    /// Queries world events at `(room, pos)` via `Light_Set` (strictly non-reentrant),
    /// returning `(traffic_light_state_36, events)` so `Car_WorldEvent` runs in pure Rust.
    fn query_world_events(
        &mut self,
        _room: HostNodeHandle,
        _pos: Vec3,
    ) -> (Option<i32>, Vec<WorldEventItem>) {
        (None, Vec::new())
    }

    /// Plays the hard-bump spatial sound in player-relative coordinates (`Sound_PlayAt`).
    /// `horn_kind`: `0` = light `g_6ef264`, `1` = heavy `g_6ef268`, `2` = cop/extra `g_6ef270`.
    fn play_vehicle_bump_sound(&mut self, _vehicle: AiVehicleId, _horn_kind: i32, _rel_pos: Vec3) {}

    /// Logs a diagnostic message (`Sys_Log` / `Eff_Log`).
    fn on_log_frame(&mut self, _tag: &str) {}

    /// Appends a trace marker (`Ad_Trace`).
    fn on_trace(&mut self, _tag: &str) {}
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

#[inline]
fn car_type_record(catalog: &CarCatalog, car_type: i32) -> Option<&CarTypeRecord> {
    usize::try_from(car_type)
        .ok()
        .and_then(|i| catalog.types.records.get(i))
}

#[inline]
fn body_active_matrix(core: &TruckCore, body_id: MoverId) -> Mat3x4 {
    core.fleet
        .get(body_id)
        .map_or(Mat3x4::IDENTITY, |b| b.active_matrix())
}

#[inline]
fn body_room(core: &TruckCore, body_id: MoverId) -> HostNodeHandle {
    core.fleet.get(body_id).map_or(HostNodeHandle::NULL, |b| {
        if b.item.in_step_1440 != 0 {
            b.item.step_room
        } else {
            b.item.room
        }
    })
}

#[inline]
fn player_vehicle_player<H: AiDriverHost>(core: &TruckCore, driver_host: &H) -> Option<PlayerId> {
    let pv = driver_host.player_vehicle_id(core)?;
    driver_host.vehicle_info(core, pv)?.player
}

// ---------------------------------------------------------------------------
// Shared Retail Flag Helpers & Direct Headless Target-Speed Entry
// ---------------------------------------------------------------------------

/// Parity with `Fx_EvenStep` (`src/truck/effects.cpp:339`).
#[must_use]
#[inline]
pub const fn fx_even_step(x: i32) -> i32 {
    let adj = if x < 4 { x + 1 } else { x };
    if adj % 2 != 0 { 0 } else { -1 }
}

/// Parity with `Eff_KindFlag` (`src/truck/effects.cpp:4778`).
#[must_use]
#[inline]
pub const fn eff_kind_flag(kind: i32) -> i32 {
    match kind {
        1 => 1,
        2 => 16,
        3 => 2,
        4 => 4,
        5 => 8,
        6 => 32,
        _ => 0,
    }
}

/// Zero-sized read-only [`AiDriverHost`] that answers all `core.vehicles` /
/// `core.player_view` queries directly for [`ai_car_target_speed_direct`].
struct DirectCoreAiDriverHost;

impl SceneHost for DirectCoreAiDriverHost {
    fn node_root(&mut self, _: HostNodeHandle) -> HostNodeHandle {
        HostNodeHandle::NULL
    }
    fn node_parent(&mut self, _: HostNodeHandle) -> HostNodeHandle {
        HostNodeHandle::NULL
    }
    fn node_name(&mut self, _: HostNodeHandle) -> Option<String> {
        None
    }
    fn query_room_transition(
        &mut self,
        _: HostNodeHandle,
        _: Vec3,
        _: Vec3,
    ) -> Option<HostNodeHandle> {
        None
    }
    fn lookup_room_with_flag(
        &mut self,
        _: HostNodeHandle,
        _: Vec3,
        _: Vec3,
    ) -> (Option<HostNodeHandle>, bool) {
        (None, false)
    }
    fn node_get_local_matrix(&mut self, _: HostNodeHandle) -> Mat3x4 {
        Mat3x4::IDENTITY
    }
    fn node_get_world_matrix(&mut self, _: HostNodeHandle) -> Mat3x4 {
        Mat3x4::IDENTITY
    }
    fn node_apply_matrix(&mut self, _: HostNodeHandle, _: Mat3x4, _: bool) {}
    fn switch_select(&mut self, _: HostNodeHandle, _: i32, _: bool) {}
    fn query_scene(
        &mut self,
        _: SceneQueryKind,
        _: Option<MoverId>,
        _: HostNodeHandle,
        _: Vec3,
        _: Vec3,
        _: f32,
    ) -> Option<crate::host::SceneQueryHit> {
        None
    }
    fn game_time(&mut self) -> f64 {
        0.0
    }
    fn frame_time(&mut self) -> f64 {
        0.0
    }
    fn main_view_time(&mut self) -> f64 {
        0.0
    }
    fn main_view_dt(&mut self) -> f64 {
        0.0
    }
    fn rng_i32(&mut self) -> i32 {
        0
    }
    fn gravity(&self) -> Vec3 {
        Vec3::ZERO
    }
    fn restitution(&self) -> f32 {
        0.0
    }
    fn camera_matrix(&self) -> Mat3x4 {
        Mat3x4::IDENTITY
    }
    fn is_net_guest(&self) -> bool {
        false
    }
    fn on_fx_event(&mut self, _: crate::host::SceneFxEvent) {}
    fn on_knock_over_node(&mut self, _: crate::host::SceneKnockOverCmd) {}
    fn on_fatal(&mut self, _: &str) {}
}

impl AiDriverHost for DirectCoreAiDriverHost {
    fn query_sharp_spheres(&mut self, _: HostNodeHandle, _: Vec3, _: f32) -> Vec<Vec3> {
        Vec::new()
    }
    fn find_room_name_along(&mut self, _: HostNodeHandle, _: Vec3, _: Vec3) -> Option<String> {
        None
    }
    fn tsc_now_ms(&self) -> f64 {
        0.0
    }
    fn timer_now(&self) -> f64 {
        0.0
    }
    fn set_vehicle_in_mode(&mut self, _: &mut TruckCore, _: AiVehicleId, _: i32) {}
    fn step_vehicle_body(&mut self, _: &mut TruckCore, _: &mut AiWorld, _: AiVehicleId) -> bool {
        false
    }
    fn on_radio_command(&mut self, _: &mut TruckCore, _: &mut AiWorld, _: i32) {}
    fn bullet_fly(
        &mut self,
        _: &mut TruckCore,
        _: &mut AiWorld,
        _: HostNodeHandle,
        _: Vec3,
        _: Vec3,
        _: MoverId,
        _: f32,
    ) {
    }
}

/// Direct pure-Rust `Ai_CarTargetSpeed` invoked by `TruckAiHost::vehicle_target_speed`
/// with zero C++ FFI callbacks. Returns `(speed, updated_lane_step)`.
pub fn ai_car_target_speed_direct(
    core: &TruckCore,
    ai: &mut AiWorld,
    resource_id: i32,
    ai_host: &mut dyn AiHost,
) -> (f64, Option<(CabId, f64)>) {
    ai_car_target_speed_with_step(core, ai, resource_id, ai_host, &DirectCoreAiDriverHost)
}
