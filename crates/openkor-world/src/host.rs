//! Unified host callback seam for [`crate::truck_world::TruckWorld`].
//!
//! Keeps `openkor-world` strictly headless (`#![forbid(unsafe_code)]`, zero
//! scene/renderer/UI/FFI dependencies). All 9 genuinely re-entrant side-effect
//! hooks (2 truck + 7 AI) receive `(core: &mut TruckCore, ai: &mut AiWorld)` so
//! nested host -> Rust -> host -> Rust calls derive strictly from valid Rust
//! reborrows with zero aliasing.

use openkor_ai::host::{AiDiagnostic, FinishEventInfo};
use openkor_ai::ids::{PlayerId, VehicleId};
use openkor_ai::world::AiWorld;
use openkor_math::{Mat3x4, Vec3};

use crate::ids::MoverId;
use crate::truck_world::TruckCore;

/// Opaque scene node / switch / room handle owned by the C++ host until Stage 4c.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct HostNodeHandle(pub u64);

impl HostNodeHandle {
    pub const NULL: Self = Self(0);

    #[must_use]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }
}

/// Non-reentrant world-event payload returned by `query_world_events` (`Car_WorldEvent` / `SceInts3`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct WorldEventItem {
    /// Event code (`m->a`: `3264`, `16`, `29`).
    pub a: i32,
    /// Secondary event code (`m->b`: traffic light phase code for event `29`).
    pub b: i32,
    /// Whether `m->data != nullptr`.
    pub has_data: bool,
    /// First 4 floats from `m->data` (`[0]` = height limit for `16`, `[0..4]` = plane for `29`).
    pub data: [f32; 4],
}

/// Unified host callbacks required by [`crate::truck_world::TruckWorld`]
/// (37 core callbacks; all vehicle, catalog, weather, and AI->Vehicle queries are
/// answered directly in pure Rust inside `TruckWorld`).
pub trait TruckHost {
    // --- Clock / RNG / Diagnostics (7) ---
    /// Truck simulation clock (`Game_Time()`).
    fn game_time(&mut self) -> f64;
    fn frame_time(&mut self) -> f64;
    fn main_view_time(&mut self) -> f64;
    fn main_view_dt(&mut self) -> f64;
    /// Cross-OS 15-bit `0..=32767` PRNG (`Ht2_Rand`).
    fn rng_i32(&mut self) -> i32;
    fn fatal(&mut self, msg: &str);
    /// Unified retail `Sys_Log(label, value)`.
    fn sys_log(&mut self, label: &str, value: i32);

    // --- Scene / Spatial / Switch (5) ---
    /// Unified spatial ray/sphere query (`SceneQueryKind::GroundRay`, `ObstacleRay`, `LosRay`, etc.).
    fn query_scene(
        &mut self,
        kind: SceneQueryKind,
        skip: Option<MoverId>,
        room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
        radius: f32,
    ) -> Option<SceneQueryHit>;

    /// Room transition query (`Query_HitObject`); returns new room handle when transitioned.
    fn query_room_transition(
        &mut self,
        room: HostNodeHandle,
        old_pos: Vec3,
        new_pos: Vec3,
    ) -> Option<HostNodeHandle>;

    /// Finds a scene node (`Scene_FindObject` when `!fail_if_missing`, `Scene_FindOrFail` otherwise).
    fn scene_find_node(
        &mut self,
        root: HostNodeHandle,
        name: &str,
        fail_if_missing: bool,
    ) -> HostNodeHandle;

    /// Returns the name of a scene/room node (`CluNode::name`).
    fn node_room_name(&mut self, node: HostNodeHandle) -> Option<String>;

    /// Selects a switch child (`Switch_Select` when `!checked`, `Switch_SelectChecked` otherwise).
    fn switch_select(&mut self, node: HostNodeHandle, idx: i32, checked: bool);

    // --- Resource Read (1; shared with VehicleHost::read_resource_entry) ---
    /// Reads an unloaded resource entry `(module_name, raw_bytes)` (`Resources_Get`).
    fn read_resource_entry(&self, _resource_id: i32) -> Option<(String, Vec<u8>)> {
        None
    }

    // --- Re-entrant Truck Side-Effect Hooks (2) ---
    fn on_radio_command(&mut self, core: &mut TruckCore, ai: &mut AiWorld, cmd: i32);
    #[allow(clippy::too_many_arguments)]
    fn bullet_fly(
        &mut self,
        core: &mut TruckCore,
        ai: &mut AiWorld,
        room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
        skip_body: Option<MoverId>,
        power: f32,
    );

    // --- Read-Only AI Host Queries (6; `&self` for `AiHost` parity) ---
    /// Null-safe AI clock (`AI_Time()`: `(w && w->m_1356) ? w->m_1356->m_2968 : 0.0`).
    fn ai_game_time(&self) -> f64;
    fn road_level(&self) -> i32;
    fn vehicle_flag_4012(&self, vehicle: VehicleId) -> bool;
    fn vehicle_time_over(&self, vehicle: Option<VehicleId>) -> bool;
    fn way_point_count(&self) -> usize;
    fn way_point(&self, index: usize) -> Option<([f32; 3], Option<VehicleId>)>;

    // --- Non-Reentrant AI Host Hooks (11) ---
    fn update_switch(&mut self, module: &str, switch: &str, state: i32);
    fn show_screen_message(&mut self, message: &str);
    fn show_event_banner(&mut self, event_id: i32, value: f64, message: &str);
    fn on_diagnostic(&mut self, diag: AiDiagnostic);
    fn on_loading_step(&mut self);
    fn on_hud_message(&mut self, message: &str);
    fn on_road_discovered(&mut self, kind: i32, edge_id: i32);
    fn on_service_sound(&mut self, sound_id: u32);
    fn on_ambush_light(&mut self, is_police: bool, light_id: u32, state: i32);
    fn on_net_send(&mut self, msg_id: u32, payload: &[u8]);
    fn net_poll_peers(&mut self) -> (u32, Vec<u32>);

    // --- Re-entrant AI Host Hooks (6) ---
    fn vehicle_load_resource(&mut self, core: &mut TruckCore, ai: &mut AiWorld, vehicle: VehicleId);
    fn vehicle_release(&mut self, core: &mut TruckCore, ai: &mut AiWorld, vehicle: VehicleId);
    fn on_present_changed(
        &mut self,
        core: &mut TruckCore,
        ai: &mut AiWorld,
        present_id: u32,
        added: bool,
    );
    fn on_ai_event(
        &mut self,
        core: &mut TruckCore,
        ai: &mut AiWorld,
        player: PlayerId,
        kind: i32,
        arg: i64,
    ) -> i32;
    fn on_apply_cargo(&mut self, core: &mut TruckCore, ai: &mut AiWorld);
    fn on_player_finish_event(
        &mut self,
        core: &mut TruckCore,
        ai: &mut AiWorld,
        player: PlayerId,
        info: Option<&FinishEventInfo>,
    );

    // --- Headless Fader Light Visual Hooks (default no-op until Stage 4c-3) ---
    /// Spawns a `"ThrowLamp"` global-pass point light (`Fader_Construct`), returning an opaque handle.
    fn fader_spawn_light(&mut self, _desc: openkor_scene::FaderSpawnDesc) -> Option<i32> {
        None
    }
    /// Sets opacity (`SceLightNode::color84[3]`) of a live fader light (`Fader_Step`).
    fn fader_set_light_alpha(&mut self, _handle: i32, _alpha: f32) {}
    /// Detaches and destroys a fader light (`Fader_Release`).
    fn fader_destroy_light(&mut self, _handle: i32) {}

    /// Presentation-only achievement signal forwarded from [`AiWorld`] (`DEV-054`).
    fn on_achievement_signal(&mut self, _signal: openkor_ai::AiAchievementSignal) {}
}

// ---------------------------------------------------------------------------
// Headless SceneHost seam for owned MoverFleet / Vehicle simulation
// (Stage 4b-7b2-1..3 pure Rust -> Stage 4b-7b2-4 FFI -> Stage 4c openkor-scene)
// ---------------------------------------------------------------------------

/// Spatial query kind routed through [`SceneHost::query_scene`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SceneQueryKind {
    /// Ground support ray (`Query_4e7261` / `Query_4e6749`).
    GroundRay,
    /// Obstacle / wall ray (`Query_4e7566` / `Query_4e6578`).
    ObstacleRay,
    /// Moving-body ground probe (`Query_4e7168`).
    ProbeGround,
    /// Moving-body rest settle downward ray (`Query_4e57e8`).
    RestRay,
    /// Vehicle room/ray check (`Vehicle_RayTest`, scene vcall 13 arg 0).
    /// Returns `Some(hit)` whenever `raw_flags != 0` so `(raw_flags & 2)` room
    /// transitions survive `(raw_flags & 1) == 0` misses.
    VehicleRayTest,
    /// Wheel ground probe against secondary parts (`Query_Parts1`, arg 4).
    WheelGroundParts1,
    /// Wheel/put-down ground probe against primary parts (`Query_Parts2` / `Query_4e6621`, arg 4).
    WheelGroundParts2,
    /// Default wheel ground probe (scene vcall 13 arg 4).
    /// Returns `Some(hit)` whenever `raw_flags != 0` so `(raw_flags & 2)` null-room checks fire.
    WheelGroundDefault,
    /// Sliding move sphere/ray cast (`Body_SlideMove`, scene vcall 13 arg 6).
    /// Returns `Some(hit)` whenever `raw_flags != 0` so `(raw_flags & 2)` room updates survive misses.
    SlideMove,
    /// Body hull point sweep against primary scene geometry (`Query_4e67d1`).
    HullScene,
    /// Body hull point sweep fallback against secondary scene geometry (`Query_4e6ac4`).
    HullSceneFallback,
    /// Segment sweep in neighbor body's local model space (`Query_4e52fc`, passed `model_node`).
    BodyLocalSegment,
    /// Sharp-point sweep against a rigid body's instance node (`Query_4e570f`, passed `host_node`).
    BodySharpPoint,
    /// Sharp-sphere sweep against a rigid body's instance node (`Query_4e774a`, passed `host_node`).
    BodySharpSphere,
    /// Neighbor moving-item sweep (`Query_4e5a45`, passed `other.host_node`).
    NeighbourQuery,
    /// Road-sign look-ahead ray (`Car_LookAtSign`, scene vcall 13 arg 7 on `pb10920`).
    LookAtSign,
    /// Helicopter line-of-sight raycast (`Query_4e7476`), preserving retail
    /// non-car hit (`Some(SceneQueryHit { hit_mover: None, .. })`) vs ray miss (`None`).
    LosRay,
    /// Raw `Car_AskNear` neighbor sphere sweep (`vcall(eNode, 13, 6, q)`, no `Obj_TransformVecs`).
    CamAvoidNeighbor,
    /// Raw `Car_AskNear` secondary parts sweep (`Model_FindPart2(room)` + `vcall(p, 13, 6, q)`, no `Obj_TransformVecs`).
    CamAvoidPart2,
    /// Raw `Car_AskNear` primary parts sweep (`Model_FindPart1(room)` + `vcall(p, 13, 6, q)`, no `Obj_TransformVecs`).
    CamAvoidPart1,
    /// Raw `Car_AskNear` room portal check (`vcall(room, 13, 0, q)` with `f0 = radius`, `pv104 = room`, `pb120 = skip`).
    CamAvoidRoom,
}

/// Pointer-free surface material descriptor (`SceInts3` / `VsSurfProp` at `WorldQuery::pb100`).
///
/// When the C++ material has `data == nullptr`, `param_count` MUST be `0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SurfaceMaterial {
    /// Primary surface class (`pb100[0]`), e.g. `1` = road/ground/water plane.
    pub kind0: i32,
    /// Secondary material kind (`pb100[1]`), e.g. `1..=13` road/gravel/water (`4`/`7`).
    pub kind1: i32,
    /// Number of valid `u32` parameter entries in `params_bits` (`0` when `data == nullptr`).
    pub param_count: i32,
    /// Raw IEEE-754 / integer parameter words (`params[0..4]`; `params[2]` = water surface Z).
    pub params_bits: [u32; 4],
}

/// Pointer-free result of a spatial query (`SceQuery208` / `WorldQuery`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneQueryHit {
    /// Query sphere radius (`WorldQuery::i0` as `f32`, used by `Obj_HoldOnRail`).
    pub query_radius: f32,
    pub point: Vec3,
    pub normal: Vec3,
    pub start_pos: Vec3,
    pub dir: Vec3,
    /// Relative motion frame (`WorldQuery::mat4`).
    pub rel_mat: Mat3x4,
    /// Hit scene/room node (`WorldQuery::pb116` / `pv104`).
    pub hit_node: HostNodeHandle,
    /// Hit shape handle (`WorldQuery::pb108` / `SceShape*`) for `Trail_Follow` / `Hit_Fill`.
    pub shape_handle: HostNodeHandle,
    /// Hit shape sub-index (`WorldQuery::i112`) for `Trail_Follow` / `Hit_Fill`.
    pub shape_index: i32,
    /// Resolved moving-body handle when `hit_node` belongs to a live [`MoverId`].
    pub hit_mover: Option<MoverId>,
    /// Surface material descriptor (`WorldQuery::pb100`), if populated.
    pub material: Option<SurfaceMaterial>,
    /// Raw scene query result bitmask (bit 0 = hit, bit 1 = room transition / miss).
    pub raw_flags: u32,
}

impl SceneQueryHit {
    /// Whether surface material descriptor (`pb100`) is present.
    #[must_use]
    #[inline]
    pub const fn has_material(&self) -> bool {
        self.material.is_some()
    }

    /// Primary surface class (`pb100[0]`), or `0` when no material is present.
    #[must_use]
    #[inline]
    pub const fn surface_kind(&self) -> i32 {
        match self.material {
            Some(m) => m.kind0,
            None => 0,
        }
    }
}

impl Default for SceneQueryHit {
    fn default() -> Self {
        Self {
            query_radius: 0.0,
            point: Vec3::ZERO,
            normal: Vec3::new(0.0, 0.0, 1.0),
            start_pos: Vec3::ZERO,
            dir: Vec3::ZERO,
            rel_mat: Mat3x4::IDENTITY,
            hit_node: HostNodeHandle::NULL,
            shape_handle: HostNodeHandle::NULL,
            shape_index: 0,
            hit_mover: None,
            material: None,
            raw_flags: 0,
        }
    }
}

/// Outbound fire-and-forget visual FX trigger.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SceneFxEvent {
    /// Scenery dent/break debris burst (`Fx_DebrisBurst`).
    DebrisBurst {
        pos: Vec3,
        normal: Vec3,
        vel: Vec3,
        size: f32,
        count: i32,
        speed: f32,
        kind: i32,
    },
}

/// Outbound knock-over scene mutation command (`Item_KnockOver`).
#[derive(Debug, Clone, PartialEq)]
pub struct SceneKnockOverCmd {
    pub node: HostNodeHandle,
    pub sign_obj: HostNodeHandle,
    pub node_name: String,
    pub world_mat: Mat3x4,
    pub over: bool,
    pub fell: bool,
    /// Retail `Item_OnMessage` sub-kind (`1`=sign, `4`=traffic light, `5`=radar, `6`=street lamp).
    pub kind: i32,
    /// Resource ID for `kind == 5` (speed radar `anmobj0003xxx`).
    pub extra_id: i32,
    /// `(light_name, glow_name)` pair for `kind == 6` (street lamp).
    pub extra_names: (String, String),
}

/// Optional message payload attached to a sharp-point/sphere scene group (`Enum_56f650`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharpPointMessage {
    /// Low 16-bit message code (`(short)faces[0]`, e.g. `2`).
    pub msg: i32,
    /// High 16-bit sub-kind (`faces[0] >> 16`, e.g. `1..=6`; `3` = race gate).
    pub kind: i32,
    /// Raw 32-bit payload word (`faces + 4`, e.g. gate index `0..=2` or car ID for `k == 5`).
    pub value_word: u32,
    /// Optional target handle (`*(void**)(faces + 4)` for `k == 2` sign swing).
    pub target_handle: HostNodeHandle,
    /// Optional two NUL-terminated strings (`faces + 4` for `k == 6`).
    pub text_pair: (String, String),
}

/// Sharp-point or sharp-sphere obstacle group returned by [`SceneHost::query_sharp_points`]
/// (`Enum_56f3f0` + `Enum_56f650`).
#[derive(Debug, Clone, PartialEq)]
pub struct SharpPointGroup {
    /// Local-space points (`pts[0..n]`) before applying `node` world transform.
    pub local_points: Vec<Vec3>,
    /// World transform of `node` (`Mat3x4::IDENTITY` when `node.is_null()`).
    pub node_world_mat: Mat3x4,
    /// Non-zero when points are spheres of `radius` (`flag` from `Enum_56f650`).
    pub is_sphere: bool,
    /// Sphere radius (`rad` from `Enum_56f650`).
    pub radius: f64,
    /// Group frame node (`node` from `Enum_56f650`, passed as `sign_frame`).
    pub node: HostNodeHandle,
    /// Group list object (`list[i]` from `Enum_56f3f0`, passed as `sign_obj`).
    pub list_obj: HostNodeHandle,
    /// Optional message metadata (`f2 != 0`).
    pub message: Option<SharpPointMessage>,
}

/// Headless scene/spatial host seam consumed by owned [`crate::fleet::MoverFleet`]
/// simulation (and later `TruckCarCab` / `TruckCar` in Stage 4b-7b2-2..3).
///
/// Kept intentionally separate from [`TruckHost`] during the pure-Rust ownership
/// waves so `crates/legacy-ffi` remains untouched until the atomic Stage 4b-7b2-4
/// cutover, and later implemented directly by `crates/openkor-scene` in Stage 4c.
pub trait SceneHost {
    // --- Node / Room Lookup & Hierarchy ---
    fn node_root(&mut self, node: HostNodeHandle) -> HostNodeHandle;
    fn node_parent(&mut self, node: HostNodeHandle) -> HostNodeHandle;
    fn node_name(&mut self, node: HostNodeHandle) -> Option<String>;
    /// Room transition query (`Query_HitObject`).
    fn query_room_transition(
        &mut self,
        room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
    ) -> Option<HostNodeHandle>;
    /// Room transition query with out-of-world flag (`Obj_Lookup4e5b22`).
    fn lookup_room_with_flag(
        &mut self,
        room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
    ) -> (Option<HostNodeHandle>, bool);

    // --- Node Transforms & Switches ---
    fn node_get_local_matrix(&mut self, node: HostNodeHandle) -> Mat3x4;
    fn node_get_world_matrix(&mut self, node: HostNodeHandle) -> Mat3x4;
    fn node_apply_matrix(&mut self, node: HostNodeHandle, mat: Mat3x4, checked: bool);
    /// Retail `SceneObj_SetPlace` (`moving_items.cpp:241-251`): detaches `node`, applies `mat`,
    /// re-attaches `node` into `room` (updating `Resources` table on module change), or unlinks
    /// on `out_of_world`. Default falls back to `node_apply_matrix` for headless unit tests.
    fn place_world_relink(
        &mut self,
        node: HostNodeHandle,
        _room: HostNodeHandle,
        mat: Mat3x4,
        out_of_world: bool,
    ) {
        if !out_of_world && !node.is_null() {
            self.node_apply_matrix(node, mat, false);
        }
    }
    fn switch_select(&mut self, node: HostNodeHandle, idx: i32, checked: bool);

    // --- Spatial Queries ---
    fn query_scene(
        &mut self,
        kind: SceneQueryKind,
        skip: Option<MoverId>,
        room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
        radius: f32,
    ) -> Option<SceneQueryHit>;

    // --- Clock, Environment & Outbound Side Effects ---
    fn game_time(&mut self) -> f64;
    fn frame_time(&mut self) -> f64;
    fn main_view_time(&mut self) -> f64;
    fn main_view_dt(&mut self) -> f64;
    /// Cross-OS 15-bit `0..=32767` deterministic PRNG (`Ht2_Rand`).
    fn rng_i32(&mut self) -> i32;
    fn gravity(&self) -> Vec3;
    fn restitution(&self) -> f32;
    fn camera_matrix(&self) -> Mat3x4;
    fn is_net_guest(&self) -> bool;

    fn on_fx_event(&mut self, event: SceneFxEvent);
    fn on_knock_over_node(&mut self, cmd: SceneKnockOverCmd);
    fn on_fatal(&mut self, msg: &str);

    // --- Stage 4b-7b2-3c Default-Implemented Sweep & Event Hooks ---
    /// Enumerates sharp-point / sharp-sphere obstacle groups (`Enum_56f3f0` + `Enum_56f650`).
    fn query_sharp_points(
        &mut self,
        _room: HostNodeHandle,
        _center: Vec3,
        _radius: f32,
    ) -> Vec<SharpPointGroup> {
        Vec::new()
    }

    /// Triggers visual race-gate pass (`Light_Set(..., Rec_GetValue32) -> Screen_56f210 -> Gate_Passed`
    /// visual side only). Returns `true` iff the gate was unlit (`HeliWorldItem::i416 == 0`) so
    /// Rust applies the retail law time bonus (`cglt0_d0 += 6200.0; cglt0_i8 |= 32`) directly
    /// to `AiWorld` without re-entry.
    fn on_gate_passed(&mut self, _room: HostNodeHandle, _pos: Vec3, _gate_slot: i32) -> bool {
        false
    }

    /// Applies swing impulse to a hanging road sign (`Sign_Swing` in `Item_KnockOver` `type == 2`).
    fn on_sign_swing(&mut self, _sign_obj: HostNodeHandle, _impulse: Vec3) {}

    /// Posts a deferred `CoreQueue` event for a mover (`Queue_PostEvent` / `vcall 7(1)`).
    fn on_queue_post_event_mover(&mut self, _mover: MoverId, _event_tag: i32) {}

    /// Looks up a named scene node (`Scene_FindObject(root, name)`).
    fn scene_find_node(&mut self, _root: HostNodeHandle, _name: &str) -> HostNodeHandle {
        HostNodeHandle::NULL
    }

    /// Returns the cluster/module owner node of a scene leaf (`CluLeafBase::owner` at `+36`).
    fn node_owner(&mut self, _node: HostNodeHandle) -> HostNodeHandle {
        HostNodeHandle::NULL
    }

    /// Retail `Car_546ad0` (`src/truck/vehicle.cpp:773-786`): binds a mover's per-instance
    /// `CollisionKey` switch slot so concurrent vehicles of the same car type never clobber
    /// each other's collision hull mode during spatial queries.
    fn bind_mover_collision_switch(
        &mut self,
        _mover: MoverId,
        _switch_node: HostNodeHandle,
        _slot: i32,
    ) {
    }

    /// Presentation-only notification emitted on initial ignition (`state: 0 -> 1`) of a
    /// fuel-tanker vehicle (`fuel_flag == 3`, `kTrailerTypeTank`, `DEV-054`).
    fn on_tanker_ignited(&mut self, _car_id: crate::ids::TruckCarId) {}
}
