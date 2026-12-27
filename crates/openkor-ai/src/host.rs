//! Thin [`AiHost`] trait seam isolating engine, scene, HUD, and vehicle-layer
//! side effects from pure-Rust AI logic.
//!
//! Methods mirror the audited outgoing call surface from `src/ai/` into
//! `src/truck/` and `src/engine/` (`ai_task.cpp`, `ai_drivers.cpp`,
//! `ai_traffic.cpp`, `ai_world.cpp`), keeping `openkor-ai` headless, deterministic,
//! and portable across Windows, Linux, macOS, and Android.

use std::collections::BTreeMap;

use crate::ids::{PlayerId, VehicleId};
use crate::world::AiWorld;

/// Structured AI diagnostic mirroring retail `AiError(kind, code, file, id, line, msg, a, b)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AiDiagnostic {
    pub kind: i32,
    pub code: i32,
    pub line: i32,
    pub message: String,
    pub arg_a: String,
    pub arg_b: String,
}

impl AiDiagnostic {
    /// Creates a structured diagnostic with UTF-8 message and arguments.
    #[must_use]
    pub fn new(
        kind: i32,
        code: i32,
        line: i32,
        message: impl Into<String>,
        arg_a: impl Into<String>,
        arg_b: impl Into<String>,
    ) -> Self {
        Self {
            kind,
            code,
            line,
            message: message.into(),
            arg_a: arg_a.into(),
            arg_b: arg_b.into(),
        }
    }
}

/// Pure-Rust delivery/race finish payload replacing the raw pointer passed to
/// `Ai_PlayerEvent(player, 11, &info)` in `Ai_LoadOrder`, `Ai_ActOnArrival`, and `Ai_FinishPlayer`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FinishEventInfo {
    pub flags: u32,
    pub count: i32,
    pub level: i32,
    pub delay: f64,
    pub elapsed_time: f64,
    pub sum: f64,
    pub integrity: f64,
    pub price: f64,
    pub value: f64,
}

impl Default for FinishEventInfo {
    fn default() -> Self {
        Self {
            flags: 0,
            count: 0,
            level: 0,
            delay: 0.0,
            elapsed_time: 0.0,
            sum: 0.0,
            integrity: 1.0,
            price: 0.0,
            value: 0.0,
        }
    }
}

/// Presentation-only achievement notification emitted by [`AiWorld`] (`DEV-054`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AiAchievementSignal {
    /// Local human player loaded cargo (from town warehouse or roadside present).
    CargoLoaded {
        at_start_money: bool,
        active_orders: usize,
    },
    /// Local human player's carried cargo took collision damage.
    CargoDamaged,
    /// Local human player lost one or more carried orders to damage.
    OrderLost { is_pentium_iii: bool },
    /// A racing/competing AI driver arrived at the destination before the human.
    CompetitorArrived,
    /// Local human player delivered one or more orders at a town.
    Delivery {
        earnings: f64,
        integrity_percent: i32,
    },
    /// An event banner (including traffic-violation fines) was flushed.
    EventBanner { banner_id: i32 },
    /// Local human player's active trip was aborted (expired, forfeited, or seized).
    TripAborted,
    /// Local human player's load state / cash changed.
    LoadStateChanged { money: f64 },
    /// Local human player passed a road network node.
    NodePassed {
        node: i32,
        dist_to_almazny: f64,
        active_orders: usize,
    },
    /// Local human player won a career ring-race (`scenario == 0`).
    RaceWon,
    /// Local human player paid a Mafia protection bribe (`role == 6`, `flags & 8 != 0`).
    MafiaProtectionPaid,
}

/// Thin host seam between `crates/openkor-ai` and external truck/engine/UI subsystems.
pub trait AiHost {
    /// Current game clock in seconds (`AI_Time()`).
    fn game_time(&self) -> f64;

    /// Current in-game hour of day (`GetAiTruckHour()`).
    fn time_of_day_hours(&self) -> f64;

    /// Evaluates the weather wave curve at `phase` (`Wave_Value`).
    fn weather_wave(&self, phase: f64) -> f64;

    /// Current game/road difficulty level (`Ai6ced70`).
    fn road_level(&self) -> i32;

    /// Sets a named scene switch inside a loaded module (`updateSwitch` / `Switch_Select`).
    fn update_switch(&mut self, module: &str, switch: &str, state: i32);

    /// Displays an on-screen notice (`displayScreenMessage` / `Notice_Show`).
    fn show_screen_message(&mut self, message: &str);

    /// Displays an event banner with accumulated numeric value (`eventBanner` / `Notice_Banner`).
    fn show_event_banner(&mut self, event_id: i32, value: f64, message: &str);

    /// Returns whether a live vehicle instance currently exists (`Vehicle_Exists`).
    fn vehicle_exists(&self, vehicle: VehicleId) -> bool;

    /// Requests loading vehicle render/physics resources (`Vehicle_LoadResource`).
    fn vehicle_load_resource(&mut self, world: &mut AiWorld, vehicle: VehicleId);

    /// Releases vehicle render/physics resources (`Vehicle_Release`).
    fn vehicle_release(&mut self, world: &mut AiWorld, vehicle: VehicleId);

    /// Returns the vehicle damage/condition scalar in `0.0..=1.0` (`Vehicle_Value4cd730`).
    fn vehicle_value(&self, vehicle: VehicleId) -> f64;

    /// Returns the scripted vehicle target cruise speed (`Ai_CarTargetSpeed`), or `< 0.0` when unset.
    fn vehicle_target_speed(&mut self, world: &mut AiWorld, vehicle: VehicleId) -> f64;

    /// Notifies the host that a world present/pickup was added or removed (`PresentHook`).
    fn on_present_changed(&mut self, world: &mut AiWorld, present_id: u32, added: bool);

    /// Delivers a gameplay AI event to the host (`AiEventHook`).
    fn on_ai_event(&mut self, world: &mut AiWorld, player: PlayerId, kind: i32, arg: i64) -> i32;

    /// Receives a structured AI diagnostic (`AiError`).
    fn on_diagnostic(&mut self, diag: AiDiagnostic);

    /// Looks up a car-tech type index by exact (case-sensitive) name (`Vehicle_IndexByName`).
    fn car_type_index_by_name(&self, _name: &str) -> Option<usize> {
        None
    }

    /// Looks up a car-tech model index by exact (case-sensitive) name (`Vehicle_ModelIndexByName`).
    fn car_model_index_by_name(&self, _name: &str) -> Option<usize> {
        None
    }

    /// Returns `(base_cost, price_per_capacity * capacity)` (`(f100, f112 * f108)`) for a car-tech type.
    fn car_type_costs(&self, _tech_index: usize) -> Option<(f64, f64)> {
        None
    }

    /// Returns the car-tech fuel/operating factor (`g_carModels6978f8[tech_index].f12`) for a car-tech type.
    fn car_type_fuel_factor(&self, _tech_index: usize) -> f32 {
        0.0
    }

    /// Returns whether the live vehicle is eligible for streaming eviction/updates (`Vehicle_Flag4012`).
    fn vehicle_flag_4012(&self, _vehicle: VehicleId) -> bool {
        true
    }

    /// Returns whether vehicle streaming cooldown has elapsed (`Vehicle_TimeOver`; `None` for `-1`).
    fn vehicle_time_over(&self, _vehicle: Option<VehicleId>) -> bool {
        true
    }

    /// Fallback camera/anchor player when no local human exists (`Player_CarId`).
    fn fallback_camera_player(&self) -> Option<PlayerId> {
        None
    }

    /// Steps the loading screen progress indicator (`Loading_Step` / `AI_Step3`).
    fn on_loading_step(&mut self) {}

    /// Appends a HUD log/ticker message (`Messages_Add`, distinct from `Notice_Show`).
    fn on_hud_message(&mut self, _message: &str) {}

    /// Notifies the truck/copter layer to re-apply cargo state (`Copter_ApplyCargo`).
    fn on_apply_cargo(&mut self, _world: &mut AiWorld) {}

    /// Notifies the map/HUD layer that a road segment was discovered .
    fn on_road_discovered(&mut self, _kind: i32, _edge_id: i32) {}

    /// Triggers an ambient roadside/service sound (`Screen_569150`).
    fn on_service_sound(&mut self, _sound_id: u32) {}

    /// Updates police (`is_police = true`, `Screen_569310`) or mafia (`false`, `Screen_569410`) ambush lights.
    fn on_ambush_light(&mut self, _is_police: bool, _light_id: u32, _state: i32) {}

    /// Number of host-managed world way-points queried during `load_entities` (`g_wayPoints67b2b8`).
    fn way_point_count(&self) -> usize {
        0
    }

    /// Returns `(position, vehicle)` for host way-point `index` (`Way_Point`), or `None` if skipped.
    fn way_point(&self, _index: usize) -> Option<([f32; 3], Option<VehicleId>)> {
        None
    }

    /// Delivers a structured delivery/race finish event (AI event kind `11`, `None` in scenario 2).
    fn on_player_finish_event(
        &mut self,
        _world: &mut AiWorld,
        _player: PlayerId,
        _info: Option<&FinishEventInfo>,
    ) {
    }

    /// Sends an AI multiplayer packet (`991`/`994` immediate `Dp_Send`, `992` per-tick `Msg_Write120`).
    fn on_net_send(&mut self, _msg_id: u32, _payload: &[u8]) {}

    /// Polls `(local_station_id, peer_station_ids)` from the multiplayer transport (`Dp_Get723d88`/`Dp_Receive`).
    fn net_poll_peers(&mut self) -> (u32, Vec<u32>) {
        (0, Vec::new())
    }

    /// Logs a retail system-log `(label, value)` entry (`Sys_Log` in `Load_Town`).
    fn on_sys_log(&mut self, _label: &str, _value: i32) {}

    /// Receives a presentation-only achievement signal (`DEV-054`).
    fn on_achievement_signal(&mut self, _signal: AiAchievementSignal) {}
}

/// Headless no-op [`AiHost`] recording outgoing calls and diagnostics for tests.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct NullAiHost {
    pub game_time: f64,
    pub time_of_day_hours: f64,
    pub weather_wave: f64,
    pub road_level: i32,
    pub car_types: BTreeMap<String, usize>,
    pub car_models: BTreeMap<String, usize>,
    pub car_type_costs: BTreeMap<usize, (f64, f64)>,
    pub car_type_fuel_factors: BTreeMap<usize, f32>,
    pub vehicle_exists_map: BTreeMap<VehicleId, bool>,
    pub vehicle_values: BTreeMap<VehicleId, f64>,
    pub vehicle_target_speeds: BTreeMap<VehicleId, f64>,
    pub vehicle_flags_4012: BTreeMap<VehicleId, bool>,
    pub vehicle_time_overs: BTreeMap<Option<VehicleId>, bool>,
    pub fallback_camera_player: Option<PlayerId>,
    pub way_points: Vec<Option<([f32; 3], Option<VehicleId>)>>,
    pub net_peers: (u32, Vec<u32>),
    pub ai_event_return: i32,
    pub switches: Vec<(String, String, i32)>,
    pub screen_messages: Vec<String>,
    pub hud_messages: Vec<String>,
    pub event_banners: Vec<(i32, f64, String)>,
    pub loaded_vehicles: Vec<VehicleId>,
    pub released_vehicles: Vec<VehicleId>,
    pub present_changes: Vec<(u32, bool)>,
    pub ai_events: Vec<(PlayerId, i32, i64)>,
    pub finish_events: Vec<(PlayerId, Option<FinishEventInfo>)>,
    pub apply_cargo_count: usize,
    pub discovered_roads: Vec<(i32, i32)>,
    pub service_sounds: Vec<u32>,
    pub ambush_lights: Vec<(bool, u32, i32)>,
    pub loading_steps: usize,
    pub net_sends: Vec<(u32, Vec<u8>)>,
    pub sys_logs: Vec<(String, i32)>,
    pub diagnostics: Vec<AiDiagnostic>,
    pub achievement_signals: Vec<AiAchievementSignal>,
}

impl NullAiHost {
    /// Creates a zeroed headless host with empty event logs and retail sentinel defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl AiHost for NullAiHost {
    fn game_time(&self) -> f64 {
        self.game_time
    }

    fn time_of_day_hours(&self) -> f64 {
        self.time_of_day_hours
    }

    fn weather_wave(&self, _phase: f64) -> f64 {
        self.weather_wave
    }

    fn road_level(&self) -> i32 {
        self.road_level
    }

    fn update_switch(&mut self, module: &str, switch: &str, state: i32) {
        self.switches
            .push((module.to_owned(), switch.to_owned(), state));
    }

    fn show_screen_message(&mut self, message: &str) {
        self.screen_messages.push(message.to_owned());
    }

    fn show_event_banner(&mut self, event_id: i32, value: f64, message: &str) {
        self.event_banners
            .push((event_id, value, message.to_owned()));
    }

    fn vehicle_exists(&self, vehicle: VehicleId) -> bool {
        self.vehicle_exists_map
            .get(&vehicle)
            .copied()
            .unwrap_or(false)
    }

    fn vehicle_load_resource(&mut self, _world: &mut AiWorld, vehicle: VehicleId) {
        self.loaded_vehicles.push(vehicle);
    }

    fn vehicle_release(&mut self, _world: &mut AiWorld, vehicle: VehicleId) {
        self.released_vehicles.push(vehicle);
    }

    fn vehicle_value(&self, vehicle: VehicleId) -> f64 {
        self.vehicle_values.get(&vehicle).copied().unwrap_or(0.0)
    }

    fn vehicle_target_speed(&mut self, _world: &mut AiWorld, vehicle: VehicleId) -> f64 {
        self.vehicle_target_speeds
            .get(&vehicle)
            .copied()
            .unwrap_or(-1.0)
    }

    fn on_present_changed(&mut self, _world: &mut AiWorld, present_id: u32, added: bool) {
        self.present_changes.push((present_id, added));
    }

    fn on_ai_event(&mut self, _world: &mut AiWorld, player: PlayerId, kind: i32, arg: i64) -> i32 {
        self.ai_events.push((player, kind, arg));
        self.ai_event_return
    }

    fn on_diagnostic(&mut self, diag: AiDiagnostic) {
        self.diagnostics.push(diag);
    }

    fn car_type_index_by_name(&self, name: &str) -> Option<usize> {
        self.car_types.get(name).copied()
    }

    fn car_model_index_by_name(&self, name: &str) -> Option<usize> {
        self.car_models.get(name).copied()
    }

    fn car_type_costs(&self, tech_index: usize) -> Option<(f64, f64)> {
        self.car_type_costs.get(&tech_index).copied()
    }

    fn car_type_fuel_factor(&self, tech_index: usize) -> f32 {
        self.car_type_fuel_factors
            .get(&tech_index)
            .copied()
            .unwrap_or(0.0)
    }

    fn vehicle_flag_4012(&self, vehicle: VehicleId) -> bool {
        self.vehicle_flags_4012
            .get(&vehicle)
            .copied()
            .unwrap_or(true)
    }

    fn vehicle_time_over(&self, vehicle: Option<VehicleId>) -> bool {
        self.vehicle_time_overs
            .get(&vehicle)
            .copied()
            .unwrap_or(true)
    }

    fn fallback_camera_player(&self) -> Option<PlayerId> {
        self.fallback_camera_player
    }

    fn on_loading_step(&mut self) {
        self.loading_steps += 1;
    }

    fn on_hud_message(&mut self, message: &str) {
        self.hud_messages.push(message.to_owned());
    }

    fn on_apply_cargo(&mut self, _world: &mut AiWorld) {
        self.apply_cargo_count += 1;
    }

    fn on_road_discovered(&mut self, kind: i32, edge_id: i32) {
        self.discovered_roads.push((kind, edge_id));
    }

    fn on_service_sound(&mut self, sound_id: u32) {
        self.service_sounds.push(sound_id);
    }

    fn on_ambush_light(&mut self, is_police: bool, light_id: u32, state: i32) {
        self.ambush_lights.push((is_police, light_id, state));
    }

    fn way_point_count(&self) -> usize {
        self.way_points.len()
    }

    fn way_point(&self, index: usize) -> Option<([f32; 3], Option<VehicleId>)> {
        self.way_points.get(index).copied().flatten()
    }

    fn on_player_finish_event(
        &mut self,
        _world: &mut AiWorld,
        player: PlayerId,
        info: Option<&FinishEventInfo>,
    ) {
        self.finish_events.push((player, info.copied()));
    }

    fn on_net_send(&mut self, msg_id: u32, payload: &[u8]) {
        self.net_sends.push((msg_id, payload.to_vec()));
    }

    fn net_poll_peers(&mut self) -> (u32, Vec<u32>) {
        self.net_peers.clone()
    }

    fn on_sys_log(&mut self, label: &str, value: i32) {
        self.sys_logs.push((label.to_owned(), value));
    }

    fn on_achievement_signal(&mut self, signal: AiAchievementSignal) {
        self.achievement_signals.push(signal);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_host_records_all_events_and_diagnostics() {
        let mut world = AiWorld::new();
        let mut host = NullAiHost {
            game_time: 123.5,
            time_of_day_hours: 14.25,
            road_level: 3,
            ..NullAiHost::new()
        };

        assert_eq!(host.game_time(), 123.5);
        assert_eq!(host.time_of_day_hours(), 14.25);
        assert_eq!(host.weather_wave(0.5), 0.0);
        assert_eq!(host.road_level(), 3);
        assert!(!host.vehicle_exists(VehicleId::new(1)));
        assert_eq!(host.vehicle_value(VehicleId::new(1)), 0.0);
        assert_eq!(
            host.vehicle_target_speed(&mut world, VehicleId::new(1)),
            -1.0
        );
        assert!(host.vehicle_flag_4012(VehicleId::new(1)));
        assert!(host.vehicle_time_over(None));
        assert_eq!(host.fallback_camera_player(), None);
        assert_eq!(host.way_point_count(), 0);
        assert_eq!(host.way_point(0), None);

        host.update_switch("mod_a", "sw_gate", 2);
        host.show_screen_message("Cargo delivered");
        host.show_event_banner(7, 5000.0, "Bonus");
        host.vehicle_load_resource(&mut world, VehicleId::new(4));
        host.vehicle_release(&mut world, VehicleId::new(4));
        host.on_present_changed(&mut world, 9, true);
        assert_eq!(host.on_ai_event(&mut world, PlayerId::new(3), 11, -5), 0);
        host.on_diagnostic(AiDiagnostic::new(
            0,
            200,
            187,
            "Internal error 09458",
            "",
            "",
        ));

        assert_eq!(
            host.switches,
            vec![("mod_a".to_owned(), "sw_gate".to_owned(), 2)]
        );
        assert_eq!(host.screen_messages, vec!["Cargo delivered".to_owned()]);
        assert_eq!(host.event_banners, vec![(7, 5000.0, "Bonus".to_owned())]);
        assert_eq!(host.loaded_vehicles, vec![VehicleId::new(4)]);
        assert_eq!(host.released_vehicles, vec![VehicleId::new(4)]);
        assert_eq!(host.present_changes, vec![(9, true)]);
        assert_eq!(host.ai_events, vec![(PlayerId::new(3), 11, -5)]);
        assert_eq!(host.diagnostics.len(), 1);
        assert_eq!(host.diagnostics[0].code, 200);
        assert_eq!(host.diagnostics[0].line, 187);
    }

    #[test]
    fn null_host_car_tech_weather_and_sys_log() {
        let default_host = NullAiHost::new();
        assert_eq!(default_host.weather_wave(0.0), 0.0);
        assert_eq!(default_host.car_type_index_by_name("ZIL"), None);
        assert_eq!(default_host.car_model_index_by_name("ZIL_M"), None);
        assert_eq!(default_host.car_type_costs(0), None);
        assert_eq!(default_host.car_type_fuel_factor(0), 0.0);

        let mut host = NullAiHost::new();
        host.weather_wave = 0.75;
        host.car_types.insert("ZIL".to_owned(), 3);
        host.car_models.insert("ZIL_M".to_owned(), 7);
        host.car_type_costs.insert(3, (12000.0, 24000.0));
        host.car_type_fuel_factors.insert(3, 1.75);

        assert_eq!(host.weather_wave(0.0), 0.75);
        assert_eq!(host.car_type_index_by_name("ZIL"), Some(3));
        assert_eq!(host.car_type_index_by_name("zil"), None);
        assert_eq!(host.car_model_index_by_name("ZIL_M"), Some(7));
        assert_eq!(host.car_model_index_by_name("zil_m"), None);
        assert_eq!(host.car_type_costs(3), Some((12000.0, 24000.0)));
        assert_eq!(host.car_type_costs(99), None);
        assert_eq!(host.car_type_fuel_factor(3), 1.75);
        assert_eq!(host.car_type_fuel_factor(99), 0.0);

        host.on_sys_log("additional: ", 42);
        host.on_sys_log("additional: ", 7);
        assert_eq!(
            host.sys_logs,
            vec![
                ("additional: ".to_owned(), 42),
                ("additional: ".to_owned(), 7)
            ]
        );
    }

    #[test]
    fn null_host_simulation_hooks_and_defaults() {
        let mut world = AiWorld::new();
        let mut host = NullAiHost::new();
        let v1 = VehicleId::new(1);
        let p2 = PlayerId::new(2);

        host.vehicle_exists_map.insert(v1, true);
        host.vehicle_values.insert(v1, 0.35);
        host.vehicle_target_speeds.insert(v1, 25.0);
        host.vehicle_flags_4012.insert(v1, false);
        host.vehicle_time_overs.insert(None, false);
        host.fallback_camera_player = Some(p2);
        host.way_points.push(Some(([1.0, 2.0, 3.0], Some(v1))));
        host.way_points.push(None);
        host.net_peers = (10, vec![10, 20]);

        assert!(host.vehicle_exists(v1));
        assert_eq!(host.vehicle_value(v1), 0.35);
        assert_eq!(host.vehicle_target_speed(&mut world, v1), 25.0);
        assert!(!host.vehicle_flag_4012(v1));
        assert!(!host.vehicle_time_over(None));
        assert!(host.vehicle_time_over(Some(v1)));
        assert_eq!(host.fallback_camera_player(), Some(p2));
        assert_eq!(host.way_point_count(), 2);
        assert_eq!(host.way_point(0), Some(([1.0, 2.0, 3.0], Some(v1))));
        assert_eq!(host.way_point(1), None);
        assert_eq!(host.net_poll_peers(), (10, vec![10, 20]));

        let info = FinishEventInfo {
            flags: 3,
            count: 2,
            level: 1,
            delay: 420.0,
            elapsed_time: 120.0,
            sum: 9500.0,
            integrity: 0.95,
            price: 8000.0,
            value: 9500.0,
        };
        host.on_loading_step();
        host.on_hud_message("NO_MONEY_FOR_ADVANCE");
        host.on_apply_cargo(&mut world);
        host.on_road_discovered(0, 17);
        host.on_service_sound(5);
        host.on_ambush_light(true, 42, 1);
        host.on_ambush_light(false, 7, 0);
        host.on_player_finish_event(&mut world, p2, Some(&info));
        host.on_player_finish_event(&mut world, p2, None);
        host.on_net_send(991, &[1, 2, 3]);

        assert_eq!(host.loading_steps, 1);
        assert_eq!(host.hud_messages, vec!["NO_MONEY_FOR_ADVANCE".to_owned()]);
        assert_eq!(host.apply_cargo_count, 1);
        assert_eq!(host.discovered_roads, vec![(0, 17)]);
        assert_eq!(host.service_sounds, vec![5]);
        assert_eq!(host.ambush_lights, vec![(true, 42, 1), (false, 7, 0)]);
        assert_eq!(host.finish_events, vec![(p2, Some(info)), (p2, None)]);
        assert_eq!(host.net_sends, vec![(991, vec![1, 2, 3])]);
    }
}
