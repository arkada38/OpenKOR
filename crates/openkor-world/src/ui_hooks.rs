//! Non-stubbed pure-Rust UI, economy, context-panel, F4/F5, Gas/Service, and `dev_menu`
//! query & mutation hooks on [`NativeWorldHost`], backed directly by `AiWorld`, `TruckWorld`,
//! and promoted `ScenarioRunner` helpers.

use openkor_ai::ids::PlayerId;
use openkor_ai::world::economy::ai_base_factor;
use openkor_ai::world::types::{DriverSex, VehicleClass};
use openkor_math::Vec3;

use crate::native_host::{NativeWorldHost, UiActiveTrigger, UiTriggerKind};
use crate::scenario_runner::{DmCatalog, ScenarioRunner};
use crate::vehicle::VehicleKind;

#[inline]
fn mat_pos(m: &[f32; 12]) -> Vec3 {
    Vec3::new(m[9], m[10], m[11])
}

/// Exact retail CB Radio truck-order preview mask prefixes (27 models).
pub const CB_TRUCK_MASK_PREFIXES: [&str; 27] = [
    "Daf",
    "Freightliner",
    "International",
    "Kamaz",
    "Kenworth",
    "Mack",
    "Mercedes",
    "Peterbilt",
    "Renault",
    "Scania",
    "Storm",
    "Volvo",
    "Zil",
    "DafR",
    "Sobol",
    "KamazR",
    "MercedesR",
    "RenaultR",
    "ScaniaR",
    "StormR",
    "VolvoR",
    "ZilR",
    "BmwM5",
    "Patrol",
    "Gazelle",
    "Toyota",
    "Cayman",
];

const CB_TRUCK_AI_PREFIXES: [&str; 23] = [
    "DAF_TRACTOR",
    "FREIGHTLINER_TRACTOR",
    "INTERNATIONAL_TRACTOR",
    "KAMAZ_TRACTOR",
    "KENWORTH_TRACTOR",
    "MACK_TRACTOR",
    "MERCEDES_TRACTOR",
    "PETERBILT_TRACTOR",
    "RENAULT_TRACTOR",
    "SCANIA_TRACTOR",
    "URAGAN_TRACTOR",
    "VOLVO_TRACTOR",
    "ZIL_TRACTOR",
    "DAF_LORRY",
    "GAZEL_LORRY",
    "KAMAZ_LORRY",
    "MERCEDES_LORRY",
    "RENAULT_LORRY",
    "SCANIA_LORRY",
    "STORM_LORRY",
    "VOLVO_LORRY",
    "ZIL_LORRY",
    "BMW_M5_",
];

const CB_TRUCK_AI_SPECIAL: [&str; 16] = [
    "JEEP_NISSAN_GREEN",
    "JEEP_NISSAN_BLACK",
    "JEEP_NISSAN_WHITE",
    "JEEP_NISSAN_VIOLET",
    "GAZEL_BLUE_VAN",
    "GAZEL_GREEN_VAN",
    "GAZEL_GRAY_VAN",
    "GAZEL_RED_VAN",
    "JEEP_TOYOTA_GREEN",
    "JEEP_TOYOTA_BLACK",
    "JEEP_TOYOTA_PINK",
    "JEEP_TOYOTA_BROWN",
    "CAYMAN1",
    "CAYMAN2",
    "CAYMAN3",
    "CAYMAN4",
];

/// Exact retail `Carat_TypeName(model_idx, color_idx)` (`game_shell.cpp:369-377`).
#[must_use]
pub fn cb_truck_ai_model_name(model_idx: usize, color_idx: usize) -> Option<String> {
    if model_idx >= 27 || color_idx >= 4 {
        return None;
    }
    if model_idx < 23 {
        Some(format!(
            "{}{}",
            CB_TRUCK_AI_PREFIXES[model_idx],
            color_idx + 1
        ))
    } else {
        let idx = (model_idx - 23) * 4 + color_idx;
        CB_TRUCK_AI_SPECIAL.get(idx).map(|s| (*s).to_owned())
    }
}

/// Retail `ServiceScreen_Open` (`game_shell.cpp:6905-6996`) mapping from upgrade checkbox
/// index `k ∈ 0..19` to `(ai_light_slot, bit_value)`.
pub const SERVICE_UPGRADE_MAP: [(usize, i32); 19] = [
    (3, 1),  // 0: Suspension
    (4, 1),  // 1: Brakes
    (5, 1),  // 2: Engine brake
    (6, 1),  // 3: Frame/Chassis
    (7, 1),  // 4: Armored glass
    (17, 1), // 5: Headlights
    (0, 1),  // 6: Engine/Turbo
    (1, 1),  // 7: Oil/Cooling
    (18, 1), // 8: Snorkel/Exhaust
    (9, 1),  // 9: Tires type 1 (mutually exclusive with 10)
    (9, 2),  // 10: Tires type 2 (mutually exclusive with 9)
    (13, 1), // 11: Fuel tank
    (2, 1),  // 12: ABS
    (15, 1), // 13: Radar detector
    (16, 1), // 14: Stealth/Anti-radar
    (10, 1), // 15: Cargo/Vehicle scanner
    (12, 1), // 16: Fire extinguisher
    (8, 1),  // 17: GPS navigator
    (11, 1), // 18: CB/Alarm signal
];

/// Retail `ServiceScreen_Open` repair checkbox index `i ∈ 0..7` → `TruckWorld::service_query` button
/// (`TruckWorld::service_query` already orders buttons `0..7` in retail `k_ssRefill` order).
pub const SERVICE_REPAIR_BUTTONS: [usize; 7] = [0, 1, 2, 3, 4, 5, 6];

/// Retail `g_doOffers675c50` (`4×4` offer bitmasks per CB Radio variant `0..=3`).
pub const CB_OFFER_MASKS: [[i32; 4]; 4] = [
    [1, 2, 4, -1],    // 0: Police
    [8, 4, 4, -1],    // 1: Mafia (`idx 2` = Truck Order)
    [32, 16, -1, -1], // 2: Opponent
    [64, 64, -1, -1], // 3: Seller / Driver (`idx 0` = Roadside Repair, `idx 1` = Truck Order)
];

/// Read-only context panel payload matching `CopterPanel_Draw` (`helicopter.cpp:3155-3316`).
#[derive(Debug, Clone, PartialEq)]
pub enum UiContextPanelData {
    /// Mode `17` (`sub % 100 == 0`): Warehouse unload bay (`BackOrder.txr`, `mess[56]`).
    WarehouseUnload {
        town_sort_key: i32,
        has_order_for_town: bool,
    },
    /// Mode `17` (`sub % 100 != 0`): Warehouse loading bay (`BackOrder.txr`).
    WarehouseOrder {
        town_sort_key: i32,
        bay: usize,
        cargo_name: String,
        illegal_name: Option<String>,
        destination: String,
        reward: i32,
        duration_secs: i32,
        weight_tons: f32,
        volume_m3: f32,
        fragility_pct: i32,
    },
    /// Mode `19`: Town orders board (`BackInfo.txr`).
    TownBoard {
        town_sort_key: i32,
        rows: Vec<UiTownBoardRow>,
    },
    /// Mode `20` or `25`: Roadside cargo or trailer present (`BackOrder.txr`).
    RoadsidePresent {
        present_id: u32,
        is_trailer: bool,
        cargo_name: String,
        illegal_name: Option<String>,
        destination: String,
        reward: i32,
        duration_secs: i32,
        weight_tons: f32,
        volume_m3: f32,
        fragility_pct: i32,
    },
    /// Mode `18`: Parked truck for sale within `20 m` (`BackSale.txr`, `helicopter.cpp:3162-3185`).
    ParkedCarForSale {
        target_pid: u32,
        model_name: String,
        /// Retail `g_cpParking.d24` (`pk.vehicle_profit` — asking price in $, `%.2f`).
        price: f64,
        /// Retail `g_cpParking.d32` (`pk.vehicle_value_param` — engine power hp, `%d`).
        power: i32,
        /// Retail `g_cpParking.d16` (`pk.vehicle_price` — payload capacity kg, `%d`).
        payload: i32,
        is_stolen: bool,
        is_used: bool,
    },
    /// Mode `24`: Freelance driver for hire within `20 m` (`BackJob.txr`, `helicopter.cpp:3187-3210`).
    FreelanceDriverForHire {
        target_pid: u32,
        driver_name: String,
        /// Retail `g_cpParking.d56` (`pk.hire_cost` — driver hiring tariff, `%.2f`).
        tariff: f64,
        vehicle_name: String,
        /// Retail `g_cpParking.d24` (`pk.vehicle_profit` — driver's vehicle price in $, `%.2f`).
        vehicle_price: f64,
        /// Retail `g_cpParking.d32` (`pk.vehicle_value_param` — engine power hp, `%d`).
        vehicle_power: i32,
        /// Retail `g_cpParking.d16` (`pk.vehicle_price` — payload capacity kg, `%d`).
        vehicle_payload: i32,
        photo_idx: i32,
    },
}

/// One row of the Mode `19` Town Orders Board (`BackInfo.txr`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UiTownBoardRow {
    pub cargo_name: String,
    pub company_bay: String,
    pub destination: String,
    pub duration_secs: i32,
}

/// Snapshot of live Filling Station state (`ShellRefuelScreen`, `BackGas.txr`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UiGasStationInfo {
    pub fuel_liters: f32,
    pub tank_cap: f32,
    pub price_per_liter: f32,
    pub cash: i32,
    pub in_gas_zone: bool,
    pub stopped: bool,
}

/// Snapshot of live Service Station state (`ShellColumnsScreen`, `BackService.txr`).
#[derive(Debug, Clone, PartialEq)]
pub struct UiServiceScreenData {
    pub vehicle_name: String,
    pub cash: i32,
    pub in_service_zone: bool,
    pub stopped: bool,
    /// Per-upgrade availability at this service station (`false` -> `_n.txr`).
    pub upgrade_available: [bool; 19],
    /// Already installed on the player vehicle (`true` -> disabled / `_n.txr` or checked).
    pub upgrade_installed: [bool; 19],
    /// Price in dollars for each upgrade slot `0..19` (`-1` if unavailable/installed).
    pub upgrade_prices: [i32; 19],
    /// Price in dollars for each repair slot `0..7` (`-1` if wear < 0.01 -> `_ok.txr`).
    pub repair_prices: [i32; 7],
    /// Hidden used-car surcharge added when "All Repairs" is purchased (`flags & 0x2000000`).
    pub used_car_surcharge: i32,
    pub has_used_car_flag: bool,
}

/// Result of applying a Service Station transaction (`ServiceScreen_Command(279)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiServiceOutcome {
    /// Paid and applied; `(total_cost, cleared_used_car_flag)`.
    Paid { cost: i32, used_car_warn: bool },
    /// Insufficient cash (`mess[12]`); screen stays open.
    InsufficientFunds,
    /// Nothing selected / no player.
    NoChange,
}

/// One hired driver row in F4 Company / Exchange (`BackMy.txr`).
#[derive(Debug, Clone, PartialEq)]
pub struct UiExchangeDriverRow {
    pub player_id: u32,
    pub name: String,
    pub skill_norm: f32,
    pub profit: i32,
    pub vehicle_name: String,
    pub photo_idx: i32,
    pub can_swap: bool,
}

/// Complete F4 Company / Exchange snapshot (`ShellExchangeScreen`, `BackMy.txr`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct UiExchangeScreenData {
    pub total_capital: i32,
    pub cash: i32,
    pub assets: i32,
    pub max_bar_value: f64,
    pub licences: i32,
    pub company_logo_idx: i32,
    pub is_licensed: bool,
    pub drivers: Vec<UiExchangeDriverRow>,
}

/// One scanned CB Radio target class (`CbRadio_Open`, `game_shell.cpp:8766-8808`).
#[derive(Debug, Clone, PartialEq)]
pub struct UiCbTarget {
    pub class_idx: usize,
    pub variant: u8,
    pub player_id: u32,
    pub name: String,
    pub portrait_idx: i32,
    pub is_female: bool,
    pub offer_disabled: [bool; 4],
    pub offer_refusal_flag: [bool; 4],
    pub offer_prices: [i32; 4],
    pub can_order_truck: bool,
}

/// Prepared CB Radio custom truck order info (`AiWorld::prepare_vehicle_order`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct UiCbVehicleOrderInfo {
    pub model_idx: usize,
    pub color_idx: usize,
    pub total_models: usize,
    pub total_colors: usize,
    pub mask_name: String,
    pub preview_vfs_path: Option<String>,
    pub model_display_name: String,
    /// Retail `ShellDealerInfo::d32` (`info.value_param`, engine power hp, `Dealer_Draw:7101`).
    pub power_hp: i32,
    /// Retail `ShellDealerInfo::price` (`info.base_price`, payload capacity kg, `Dealer_Draw:7103`).
    pub payload_kg: i32,
    pub location: String,
    pub order_fee: i32,
}

/// Result of pressing `Num+` at a Warehouse Bay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiWarehouseInteractOutcome {
    None,
    Loaded,
    Unloaded,
}

/// Result of pressing `T` (`ToggleHitch`) on the player vehicle .
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiHitchOutcome {
    NoChange,
    DetachRequested,
    Hitched { loaded_cargo: bool },
}

/// Debug telemetry for one active AI/traffic vehicle projected into 3D world labels (`dev_menu` Tab 5).
#[derive(Debug, Clone, PartialEq)]
pub struct DevTrafficDebugEntry {
    pub resource_id: i32,
    pub role_tag: &'static str,
    pub model_name: String,
    pub pos: [f32; 3],
    pub speed_kmh: f32,
    pub dist_m: f32,
    pub is_reverse: bool,
    pub is_stopped: bool,
    pub on_rails: bool,
}

impl NativeWorldHost {
    /// Builds the `dev_menu` vehicle and semitrailer catalog (`DmCatalog::build`).
    #[must_use]
    pub fn ui_dm_catalog(&self) -> DmCatalog {
        DmCatalog::build(self)
    }

    /// Spawns/replaces the player vehicle in-place (`dev_menu` Tab 1), preserving current
    /// linear/angular velocity (`dev_menu.cpp:918-920, 1053-1060`).
    pub fn ui_spawn_player_vehicle(&mut self, veh_idx: usize, skin_slot: usize) -> bool {
        let mut runner = Self::empty_ui_runner();
        runner.catalog = Some(DmCatalog::build(self));
        runner.spawn_player_vehicle_ex(veh_idx, skin_slot as i32, true, self)
    }

    /// Attaches a semitrailer to the player tractor (`dev_menu` Tab 1).
    pub fn ui_attach_semi_trailer(&mut self, tr_idx: usize, skin_slot: usize) -> bool {
        let mut runner = Self::empty_ui_runner();
        runner.catalog = Some(DmCatalog::build(self));
        runner.attach_semi_trailer(tr_idx, skin_slot as i32, self)
    }

    /// Detaches any currently hitched semitrailer (`dev_menu` Tab 1).
    pub fn ui_detach_semi_trailer(&mut self) -> bool {
        let mut runner = Self::empty_ui_runner();
        runner.detach_semi_trailer(self) != 0
    }

    /// Installs all 18 STO upgrades and silently repairs (`dev_menu` Tab 2).
    pub fn ui_install_all_upgrades(&mut self) {
        let runner = Self::empty_ui_runner();
        runner.install_all_upgrades(self);
    }

    /// Snaps the chase camera immediately to the player vehicle's current pose so teleports
    /// and 911 road recoveries never drag the camera across the map.
    pub(crate) fn snap_player_chase_camera(&mut self) {
        if let Some(car) = ScenarioRunner::player_car(self) {
            self.world.core.player_view.reset_chase_camera_for_car(
                car,
                &self.world.core.vehicles,
                &self.world.core.fleet,
                &self.world.core.catalog,
                &mut self.env,
            );
        }
    }

    /// Places the player truck back on the road (`dev_menu` Tab 2).
    pub fn ui_place_on_road(&mut self) {
        let mut runner = Self::empty_ui_runner();
        runner.place_player_on_road(self);
        self.snap_player_chase_camera();
    }

    /// Unloads/resets nearby AI traffic while preserving player, trailer, and copters (`dev_menu` Tab 5).
    pub fn ui_clear_nearby_traffic(&mut self) {
        let runner = Self::empty_ui_runner();
        runner.clear_nearby_traffic(self);
    }

    /// Spawns a road hazard (`1` = mine, `2` = spikes) ahead of the player (`dev_menu` Tab 2).
    pub fn ui_spawn_road_hazard_ahead(&mut self, kind: i32, dist: f32, lat: f32) -> bool {
        let mut runner = Self::empty_ui_runner();
        runner.spawn_road_hazard_ahead(kind, dist, lat, self)
    }

    /// Teleports the player vehicle to world `(x, y, z)` and heading `yaw` (`dev_menu` Tab 4).
    pub fn ui_teleport_to_xyz(&mut self, x: f32, y: f32, z: f32, yaw: f32, snap_to_road: bool) {
        let mut runner = Self::empty_ui_runner();
        runner.teleport_to_xyz(x, y, z, yaw, snap_to_road, None, None, self);
        self.snap_player_chase_camera();
    }

    /// Teleports the player truck to town `town_idx` at `dist` m approach (`dev_menu` Tab 4).
    pub fn ui_teleport_to_town_approach(&mut self, town_idx: usize, dist: f32) -> bool {
        let mut runner = Self::empty_ui_runner();
        let ok = runner.teleport_to_town_approach(town_idx, -1, dist, self);
        if ok {
            self.snap_player_chase_camera();
        }
        ok
    }

    /// Sets weather intensity `[0..1]` and optional zone (`-1` keeps current zone) (`dev_menu` Tab 3).
    pub fn ui_set_weather_level(&mut self, level_0_to_1: f32, zone: i32) {
        ScenarioRunner::set_weather_level(self, level_0_to_1, zone);
    }

    /// Forces uniform weather zone palette `0..8` (`dev_menu` Tab 3).
    pub fn ui_set_uniform_zone(&mut self, zone: i32) {
        self.world.core.weather.set_zone_mix(zone, 0.0);
        self.world.core.weather.set_uniform_zone(zone);
    }

    /// Sets the player's cash balance to an exact amount (`dev_menu` Tab 2).
    pub fn ui_set_money(&mut self, amount: f64) {
        if let Some(pid) = ScenarioRunner::player_id(self) {
            self.world.with_ai(&mut self.env, |ai, ah| {
                ai.player_set_money(pid, amount.max(0.0), ah);
            });
        }
    }

    /// Grants `count` hiring licences for `duration_secs` seconds (`dev_menu` Tab 2).
    pub fn ui_grant_licenses(&mut self, count: i32, duration_secs: f64) {
        if let Some(pid) = ScenarioRunner::player_id(self) {
            self.world
                .ai
                .add_arrivals(pid, duration_secs.max(60.0), count.max(1));
        }
    }

    /// Toggles `dev_menu` ignore-police flag on the police helicopter manager.
    pub fn ui_set_ignore_police(&mut self, ignore: bool) {
        self.world.core.copters.ignore_police = ignore;
        if ignore {
            self.ui_clear_police_and_mafia();
        }
    }

    /// Toggles `dev_menu` map-reveal flag (reveals hidden secret roads on map).
    pub fn ui_set_map_reveal(&mut self, reveal: bool) {
        self.env.ui_events.map_reveal = reveal;
    }

    /// Returns `(current_fuel_liters, tank_capacity_liters)` for the player cab.
    #[must_use]
    pub fn ui_player_fuel_liters_and_cap(&self) -> (f32, f32) {
        let Some(car) = ScenarioRunner::player_car(self) else {
            return (0.0, 100.0);
        };
        let Some(cab_id) = self.world.core.vehicles.get(car).and_then(|v| v.cab) else {
            return (0.0, 100.0);
        };
        let Some(cab) = self.world.core.cabs.get(cab_id) else {
            return (0.0, 100.0);
        };
        let ramp = cab.wear.ramps[1];
        let cap = ramp.high().max(1.0);
        let cur = (ramp.value() as f32).clamp(0.0, cap);
        (cur, cap)
    }

    /// Returns the display name of the currently hitched semitrailer, if any.
    #[must_use]
    pub fn ui_player_trailer_name(&self) -> Option<String> {
        let car = ScenarioRunner::player_car(self)?;
        let tr = self.world.core.vehicles.get(car)?.hitch_partner?;
        let ct = self.world.core.vehicles.get(tr)?.car_type;
        let rec = self.world.core.catalog.types.get(ct as usize)?;
        Some(rec.type_name.clone())
    }

    /// Returns active non-player AI traffic vehicles within `320 m` for `dev_menu` Tab 5 3D labels.
    #[must_use]
    pub fn ui_active_traffic_debug(&self) -> Vec<DevTrafficDebugEntry> {
        let pcar = ScenarioRunner::player_car(self);
        let player_trailer = pcar
            .and_then(|c| self.world.core.vehicles.get(c))
            .and_then(|v| v.hitch_partner);
        let ppos = pcar
            .and_then(|c| self.world.core.vehicles.get(c))
            .and_then(|v| self.world.core.fleet.get(v.body))
            .map_or(Vec3::ZERO, |b| mat_pos(&b.item.mat500.m));

        let mut out = Vec::new();
        for cid in self.world.core.vehicles.iter_active() {
            if Some(cid) == pcar || Some(cid) == player_trailer {
                continue;
            }
            let Some(v) = self.world.core.vehicles.get(cid) else {
                continue;
            };
            let Some(body) = self.world.core.fleet.get(v.body) else {
                continue;
            };
            let pos = mat_pos(&body.item.mat500.m);
            let dist_m = (pos - ppos).length() as f32;
            if dist_m > 320.0 {
                continue;
            }
            let vel = Vec3::new(body.item.vel[0], body.item.vel[1], body.item.vel[2]);
            let spd_kmh = (vel.length() * 3.6) as f32;
            let fwd = Vec3::new(
                body.item.mat500.m[3],
                body.item.mat500.m[4],
                body.item.mat500.m[5],
            );
            let fwd_speed = vel.dot(fwd);
            let is_reverse = fwd_speed < -0.5;
            let is_stopped = spd_kmh < 1.0;
            let on_rails = v
                .cab
                .and_then(|c| self.world.core.cabs.get(c))
                .is_some_and(|c| c.ai_driver.flags_16496 & 16 != 0);

            let is_copter = v.i9548 == 5 || v.copter.is_some();
            let role_tag = if is_copter {
                "COP"
            } else {
                match v
                    .player
                    .and_then(|pid| self.world.ai.players.get(&pid))
                    .map(|p| p.kind)
                {
                    Some(5) => "COP",
                    Some(6) => "MAFIA",
                    Some(2..=4) => "DRV",
                    _ => "AI",
                }
            };
            let model_name = if is_copter {
                "Вертолёт (Ка-50)".to_owned()
            } else {
                self.world
                    .core
                    .catalog
                    .types
                    .get(v.car_type as usize)
                    .map_or_else(|| format!("T{}", v.car_type), |r| r.type_name.clone())
            };

            out.push(DevTrafficDebugEntry {
                resource_id: v.resource_id,
                role_tag,
                model_name,
                pos: [pos.x, pos.y, pos.z],
                speed_kmh: spd_kmh,
                dist_m,
                is_reverse,
                is_stopped,
                on_rails,
            });
        }
        out.sort_by(|a, b| a.dist_m.total_cmp(&b.dist_m));
        out.truncate(32);
        out
    }

    /// Parks the player cab while Gas Station or Service Station UI is open (`Vehicle_ParkCabForService`).
    pub fn ui_park_cab_for_service(&mut self) {
        if let Some(car) = ScenarioRunner::player_car(self) {
            self.world
                .core
                .vehicles
                .park_cab_for_service(car, &mut self.world.core.cabs);
        }
    }

    /// Restores normal player cab control when leaving Gas Station or Service Station (`Vehicle_SetCabEngineMode(..., 2)`).
    pub fn ui_restore_cab_from_service(&mut self) {
        if let Some(car) = ScenarioRunner::player_car(self)
            && let Some(cid) = self.world.core.vehicles.get(car).and_then(|v| v.cab)
            && let Some(cab) = self.world.core.cabs.get_mut(cid)
        {
            cab.engine.b9984 = 2;
            cab.engine.brake_key_10006 = 0;
            cab.engine.pedal_brake_10000 = 0.0;
        }
    }

    /// Returns whether the player is currently inside a trigger of `kind`.
    #[must_use]
    pub fn ui_active_trigger(&self, kind: UiTriggerKind) -> Option<UiActiveTrigger> {
        self.env
            .ui_events
            .active_triggers
            .iter()
            .copied()
            .find(|t| t.kind == kind)
    }

    /// Returns player ground speed in m/s (`Vec3::length(vel)`).
    #[must_use]
    pub fn ui_player_speed_mps(&self) -> f32 {
        ScenarioRunner::player_car(self)
            .and_then(|c| self.world.core.vehicles.get(c))
            .and_then(|v| self.world.core.fleet.get(v.body))
            .map_or(0.0, |b| {
                Vec3::new(b.item.vel[0], b.item.vel[1], b.item.vel[2]).length() as f32
            })
    }

    /// Returns live Filling Station info (`Station_Draw`, `game_shell.cpp:9260-9313`).
    #[must_use]
    pub fn ui_gas_station_info(&self) -> UiGasStationInfo {
        let (fuel_liters, tank_cap) = self.ui_player_fuel_liters_and_cap();
        let pos = ScenarioRunner::player_car(self)
            .and_then(|c| self.world.core.vehicles.get(c))
            .and_then(|v| self.world.core.fleet.get(v.body))
            .map_or(Vec3::ZERO, |b| mat_pos(&b.item.mat500.m));
        let price_per_liter = ai_base_factor(pos.x, pos.y, pos.z).max(0.5) as f32;
        let cash = ScenarioRunner::player_money(self).round() as i32;
        let in_gas_zone = self.ui_active_trigger(UiTriggerKind::GasStation).is_some();
        let stopped = self.ui_player_speed_mps() < 0.5;
        UiGasStationInfo {
            fuel_liters,
            tank_cap,
            price_per_liter,
            cash,
            in_gas_zone,
            stopped,
        }
    }

    /// Completes a Filling Station pump transaction (`Station_Draw:9294-9313`): sets fuel liters and deducts cost.
    pub fn ui_apply_refuel_liters(
        &mut self,
        initial_liters: f32,
        pumped_liters: f32,
    ) -> (bool, i32) {
        if pumped_liters <= 0.001 {
            return (false, 0);
        }
        let info = self.ui_gas_station_info();
        let cost = (f64::from(info.price_per_liter) * f64::from(pumped_liters)).max(0.0);
        let cost_i32 = cost.round() as i32;
        if let Some(car) = ScenarioRunner::player_car(self)
            && let Some(cid) = self.world.core.vehicles.get(car).and_then(|v| v.cab)
            && let Some(cab) = self.world.core.cabs.get_mut(cid)
        {
            let target = (initial_liters + pumped_liters).min(cab.wear.ramps[1].high());
            cab.wear.ramps[1].set_value(target);
        }
        if let Some(pid) = ScenarioRunner::player_id(self) {
            let cur = ScenarioRunner::player_money(self);
            self.world.with_ai(&mut self.env, |ai, ah| {
                ai.player_set_money(pid, (cur - cost).max(0.0), ah);
            });
        }
        (true, cost_i32)
    }

    /// Arcade instant auto-refuel ($2/L) when entering a Gas Station bay (`helicopter.cpp:4866-4900`).
    pub fn ui_arcade_auto_refuel(&mut self) -> Option<i32> {
        let info = self.ui_gas_station_info();
        let missing = (info.tank_cap - info.fuel_liters).max(0.0);
        if missing < 1.0 {
            return None;
        }
        let max_afford = (f64::from(info.cash) / f64::from(info.price_per_liter.max(0.5))) as f32;
        let pumped = missing.min(max_afford);
        if pumped < 0.5 {
            return None;
        }
        let (ok, cost) = self.ui_apply_refuel_liters(info.fuel_liters, pumped);
        ok.then_some(cost)
    }

    /// Executes retail Arcade Service Station auto-repair (`Game_PlayerMessage` `case 15`,
    /// `src/truck/helicopter.cpp:4901-4949`). Returns `Some((paid_cost, cleared_used_car_flag))`
    /// when vehicle damage exceeded `0.01` and repair was performed.
    pub fn ui_arcade_auto_repair(&mut self) -> Option<(i32, bool)> {
        let car = ScenarioRunner::player_car(self)?;
        let pid = ScenarioRunner::player_id(self)?;
        let dmg = self.world.core.vehicles.car_health_555500(
            car,
            &self.world.core.fleet,
            &self.world.core.cabs,
        );
        if !dmg.is_finite() || dmg <= 0.01 {
            return None;
        }
        let money = ScenarioRunner::player_money(self);
        if !money.is_finite() || money < 1.0 {
            return None;
        }
        let repair_cost = (dmg * 5000.0) as i32;
        let has_used_flag = (self.world.ai.player_flags(pid) & 0x0200_0000) != 0;
        let cargo_surcharge = if has_used_flag {
            self.world.ai.driver_cargo_factor_for(pid).max(0.0)
        } else {
            0.0
        };
        let total_cost = cargo_surcharge + f64::from(repair_cost);
        let (paid, mut budget, cleared_used) = if money < total_cost {
            let afford_dmg = (money / 5000.0).min(dmg);
            let paid = ((afford_dmg * 5000.0) as i32).min(repair_cost);
            (paid, afford_dmg as f32, false)
        } else {
            (total_cost as i32, (dmg + 0.01) as f32, has_used_flag)
        };
        if paid <= 0 && !cleared_used {
            return None;
        }
        self.world
            .core
            .vehicles
            .car_ramp_a(car, &mut self.world.core.cabs);
        self.world
            .core
            .vehicles
            .car_ramp_b(car, &mut self.world.core.cabs);
        if cleared_used {
            self.world.ai.player_clear_flags(pid);
        }
        for &btn in &SERVICE_REPAIR_BUTTONS {
            if budget <= 0.0 {
                break;
            }
            self.world.service_repair(car, btn, &mut budget);
        }
        if money >= total_cost {
            self.world.core.vehicles.clear_cab_damage_and_punctures(
                car,
                true,
                &mut self.world.core.cabs,
            );
        }
        self.world.with_ai(&mut self.env, |ai, ah| {
            ai.player_set_money(pid, (money - f64::from(paid)).max(0.0), ah);
        });
        Some((paid, cleared_used))
    }

    /// Queries full retail Service Station state (`ServiceScreen_Open`, `game_shell.cpp:6905-6996`).
    #[must_use]
    pub fn ui_query_service_screen(&self) -> UiServiceScreenData {
        let cash = ScenarioRunner::player_money(self).round() as i32;
        let in_service_zone = self
            .ui_active_trigger(UiTriggerKind::ServiceStation)
            .is_some();
        let stopped = self.ui_player_speed_mps() < 0.5;
        let Some(car) = ScenarioRunner::player_car(self) else {
            return UiServiceScreenData {
                vehicle_name: String::new(),
                cash,
                in_service_zone,
                stopped,
                upgrade_available: [false; 19],
                upgrade_installed: [false; 19],
                upgrade_prices: [-1; 19],
                repair_prices: [-1; 7],
                used_car_surcharge: 0,
                has_used_car_flag: false,
            };
        };

        let ppos = self
            .world
            .core
            .vehicles
            .get(car)
            .and_then(|v| self.world.core.fleet.get(v.body))
            .map_or(Vec3::ZERO, |b| mat_pos(&b.item.mat500.m));

        let pid_opt = ScenarioRunner::player_id(self);
        let vehicle_name = pid_opt
            .and_then(|pid| {
                self.world
                    .ai
                    .players
                    .get(&pid)
                    .and_then(|p| {
                        let dv = p.primary_vehicle.as_ref()?;
                        self.world
                            .ai
                            .vehicle_descr_info(dv.vehicle_descr_idx.max(0) as usize)
                    })
                    .and_then(|vd| vd.display_name.map(str::to_owned))
            })
            .or_else(|| {
                let ct = self.world.core.vehicles.get(car)?.car_type;
                self.world
                    .core
                    .catalog
                    .types
                    .get(ct as usize)
                    .map(|r| r.type_name.clone())
            })
            .unwrap_or_default();

        // Find nearest service station within 30.0 m (fallback to nearest overall when opened manually/nearby).
        let mut best_svc = None;
        let mut best_d2 = f32::INFINITY;
        for idx in 0..self.world.ai.service_count() {
            if let Some(svc) = self.world.ai.service_info(idx) {
                let d2 = (svc.pos[0] - ppos.x).powi(2)
                    + (svc.pos[1] - ppos.y).powi(2)
                    + (svc.pos[2] - ppos.z).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_svc = Some(svc);
                }
            }
        }
        // Only restrict by station slot flags when a station is within 30 m (otherwise allow all).
        let svc_slots = best_svc.filter(|_| best_d2 <= 30.0 * 30.0).map(|s| s.slots);

        let cur_state = pid_opt.and_then(|pid| self.world.ai.player_get_state(pid));
        let mut upgrade_available = [false; 19];
        let mut upgrade_installed = [false; 19];
        let mut upgrade_prices = [-1i32; 19];

        for (k, &(slot, bit_val)) in SERVICE_UPGRADE_MAP.iter().enumerate() {
            let installed = cur_state.is_some_and(|st| st[slot].dw0 as i32 == bit_val);
            upgrade_installed[k] = installed;
            let offered = svc_slots.is_none_or(|sl| {
                let offered_val = sl[slot].flags;
                if k == 9 || k == 10 {
                    (offered_val & (bit_val as u32)) != 0
                } else {
                    offered_val != 0
                }
            });
            upgrade_available[k] = offered && !installed;
            if upgrade_available[k] {
                let p = self
                    .world
                    .ai
                    .service_resource_price(slot, bit_val as usize)
                    .round() as i32;
                upgrade_prices[k] = if p > 0 { p } else { 1000 };
            }
        }

        let mut repair_prices = [-1i32; 7];
        for (i, &btn) in SERVICE_REPAIR_BUTTONS.iter().enumerate() {
            let wear = self.world.service_query(car, btn).max(0.0);
            if wear >= 0.01 {
                repair_prices[i] = (wear * 5000.0) as i32;
            }
        }

        let (has_used_car_flag, used_car_surcharge) = pid_opt.map_or((false, 0), |pid| {
            let used = self.world.ai.players.get(&pid).is_some_and(|p| {
                (p.flags & 0x0200_0000) != 0
                    || p.primary_vehicle
                        .as_ref()
                        .is_some_and(|v| (v.flags40 & 1) != 0)
            });
            let extra = if used {
                self.world.ai.driver_cargo_factor_for(pid).round().max(0.0) as i32
            } else {
                0
            };
            (used, extra)
        });

        UiServiceScreenData {
            vehicle_name,
            cash,
            in_service_zone,
            stopped,
            upgrade_available,
            upgrade_installed,
            upgrade_prices,
            repair_prices,
            used_car_surcharge,
            has_used_car_flag,
        }
    }

    /// Executes real retail Service Station purchase (`ServiceScreen_Command(279)`).
    pub fn ui_apply_service_transaction(
        &mut self,
        selected_upgrades: &[bool; 19],
        selected_repairs: &[bool; 7],
        all_repairs_checked: bool,
    ) -> UiServiceOutcome {
        let Some(car) = ScenarioRunner::player_car(self) else {
            return UiServiceOutcome::NoChange;
        };
        let Some(pid) = ScenarioRunner::player_id(self) else {
            return UiServiceOutcome::NoChange;
        };
        let info = self.ui_query_service_screen();

        // Guard mutually exclusive tire slots 9 & 10 even if a caller bypasses UI exclusivity.
        let mut selected_upgrades = *selected_upgrades;
        if selected_upgrades[9] && selected_upgrades[10] {
            selected_upgrades[9] = false;
        }

        let mut total_cost = 0i32;
        let mut any_selected = false;
        for k in 0..19 {
            if selected_upgrades[k] && info.upgrade_available[k] && info.upgrade_prices[k] >= 0 {
                total_cost += info.upgrade_prices[k];
                any_selected = true;
            }
        }
        for i in 0..7 {
            if selected_repairs[i] && info.repair_prices[i] >= 0 {
                total_cost += info.repair_prices[i];
                any_selected = true;
            }
        }
        let extra = if all_repairs_checked && info.has_used_car_flag {
            info.used_car_surcharge
        } else {
            0
        };
        total_cost += extra;
        if all_repairs_checked {
            any_selected = true;
        }
        if !any_selected {
            return UiServiceOutcome::NoChange;
        }
        // Retail `ServiceScreen_Command` (`game_shell.cpp:7312-7316`): warns `"Вам продали
        // подержанную машину"` on any paid STO checkout while `0x2000000` is set, and only clears
        // the flag when "Full repair" (`271`) was checked (`extra > 1`).
        let used_car_warn = info.has_used_car_flag;

        let cur_money = ScenarioRunner::player_money(self);
        if cur_money < f64::from(total_cost) {
            return UiServiceOutcome::InsufficientFunds;
        }

        // Apply selected upgrades into AiWorld 19-slot state table + TruckWorld switches.
        if let Some(mut slots) = self.world.ai.player_get_state(pid) {
            let mut changed_upgrade = false;
            for (k, &(slot, bit_val)) in SERVICE_UPGRADE_MAP.iter().enumerate() {
                if selected_upgrades[k] && info.upgrade_available[k] {
                    // Deviation DEV-008: newly purchased fire extinguisher starts with full stock.
                    if slot == 12 {
                        slots[slot].d8 = 1.0;
                    }
                    slots[slot].dw0 = bit_val as u32;
                    changed_upgrade = true;
                }
            }
            if changed_upgrade {
                let _ = self.world.ai.player_set_state(pid, &slots);
                self.world.core.vehicles.apply_player_upgrade_slots(
                    car,
                    &slots,
                    &mut self.world.core.cabs,
                    &mut self.env,
                );
            }
        }

        // Retail `ServiceScreen_Command` (`game_shell.cpp:7310-7311`) unconditionally resets
        // tire tread (`ramps[2]`) and brake wear (`ramps[3]`) on every paid STO checkout.
        self.world
            .core
            .vehicles
            .car_ramp_a(car, &mut self.world.core.cabs);
        self.world
            .core
            .vehicles
            .car_ramp_b(car, &mut self.world.core.cabs);

        // Apply selected repairs via real `TruckWorld::service_repair`.
        for (i, &btn) in SERVICE_REPAIR_BUTTONS.iter().enumerate() {
            if selected_repairs[i] && info.repair_prices[i] >= 0 {
                let mut amount = 2.0f32;
                self.world.service_repair(car, btn, &mut amount);
            }
        }
        if all_repairs_checked {
            self.world.core.vehicles.clear_cab_damage_and_punctures(
                car,
                true,
                &mut self.world.core.cabs,
            );
        }
        if extra > 1 {
            self.world.ai.player_clear_flags(pid);
        }

        self.world.with_ai(&mut self.env, |ai, ah| {
            ai.player_set_money(pid, (cur_money - f64::from(total_cost)).max(0.0), ah);
        });

        UiServiceOutcome::Paid {
            cost: total_cost,
            used_car_warn,
        }
    }

    /// Read-only scan of the currently active retail `CopterPanel` context (zone triggers `17/19/20/25`
    /// or `20 m` proximity to Parked Sale Truck `18` / Freelance Driver `24`).
    pub fn ui_scan_context_panel(&mut self) -> Option<UiContextPanelData> {
        let pid = ScenarioRunner::player_id(self)?;
        let pcar = ScenarioRunner::player_car(self)?;
        let ppos = self
            .world
            .core
            .vehicles
            .get(pcar)
            .and_then(|v| self.world.core.fleet.get(v.body))
            .map_or(Vec3::ZERO, |b| mat_pos(&b.item.mat500.m));
        let speed = self.ui_player_speed_mps();

        // 1. Active trigger zones (`17` Warehouse, `19` Town board, `20`/`25` Present)
        let triggers = self.env.ui_events.active_triggers.clone();
        for trig in triggers {
            match trig.kind {
                UiTriggerKind::WarehouseBay => {
                    let town_sort_key = trig.sub / 100;
                    let bay = (trig.sub % 100).max(0) as usize;
                    if bay == 0 {
                        let has_order_for_town = self.world.with_ai(&mut self.env, |ai, ah| {
                            ai.has_order_for_town(pid, town_sort_key, ah)
                        });
                        // Retail `Game_PlayerMessage` case 17 (`helicopter.cpp:5078-5105`):
                        // broad yard triggers fire `bay == 0` even at nearby gas stations;
                        // only open `BackOrder` ("РАЗГРУЗКА") when the player carries an order for this town.
                        if has_order_for_town {
                            return Some(UiContextPanelData::WarehouseUnload {
                                town_sort_key,
                                has_order_for_town: true,
                            });
                        }
                        continue;
                    }
                    let (rc, oi) = self.world.with_ai(&mut self.env, |ai, ah| {
                        ai.get_order_info(Some(pid), town_sort_key, bay, ah)
                    });
                    if rc >= 0 && oi.valid && oi.cargo_id >= 0 {
                        return Some(UiContextPanelData::WarehouseOrder {
                            town_sort_key,
                            bay,
                            cargo_name: oi.cargo_name,
                            illegal_name: oi.illegal_name,
                            destination: oi.dest_town_title,
                            reward: oi.pay_base.round() as i32,
                            duration_secs: oi.route_duration.round() as i32,
                            weight_tons: (oi.load_weight * 0.001) as f32,
                            volume_m3: oi.load_volume as f32,
                            fragility_pct: ((1.0 - oi.fragility) * 100.0).clamp(0.0, 100.0) as i32,
                        });
                    }
                }
                // Retail `Game_PlayerMessage` case 19 ( = 2.0f`).
                UiTriggerKind::TownBoard if speed <= 2.0 => {
                    if let Some(ti) = self.world.with_ai(&mut self.env, |ai, ah| {
                        ai.get_town_info(Some(pid), trig.sub, ah)
                    }) && !ti.orders.is_empty()
                    {
                        let rows = ti
                            .orders
                            .into_iter()
                            .filter(|o| o.valid && o.cargo_id >= 0)
                            .take(12)
                            .map(|o| UiTownBoardRow {
                                cargo_name: o.cargo_name,
                                company_bay: o.src_town_title,
                                destination: o.dest_town_title,
                                duration_secs: o.route_duration.round() as i32,
                            })
                            .collect();
                        return Some(UiContextPanelData::TownBoard {
                            town_sort_key: trig.sub,
                            rows,
                        });
                    }
                }
                UiTriggerKind::CargoPresent | UiTriggerKind::TrailerPresent => {
                    let is_trailer = trig.kind == UiTriggerKind::TrailerPresent;
                    // Retail `Game_PlayerMessage` case 25 :
                    // trailer context panel only opens for an unhitched tractor.
                    if is_trailer
                        && !self.world.core.vehicles.get(pcar).is_some_and(|v| {
                            v.kind == VehicleKind::Tractor && v.hitch_partner.is_none()
                        })
                    {
                        continue;
                    }
                    // Retail `Copter_BoardNearby` (`helicopter.cpp:5032`, `gm_64c32c`): 20.0 m for
                    // roadside SuperCargo containers (trigger sphere radius 17.5 m), 100.0 m for trailers.
                    let max_dist = if is_trailer { 100.0_f64 } else { 20.0_f64 };
                    let mut best: Option<(f64, u32)> = None;
                    for (&pres_id, pr) in &self.world.ai.presents {
                        let matches_flags = if is_trailer {
                            (pr.state_flags & 32) != 0 && (pr.state_flags & 64) != 0
                        } else {
                            (pr.state_flags & 64) != 0 && (pr.state_flags & 32) == 0
                        };
                        if !matches_flags {
                            continue;
                        }
                        let rid = pr.category_flags as i32;
                        let pr_pos = if let Some(&cid) = self.env.res_to_car.get(&rid)
                            && let Some(v) = self.world.core.vehicles.get(cid)
                            && let Some(b) = self.world.core.fleet.get(v.body)
                        {
                            mat_pos(&b.item.mat500.m)
                        } else if let Some(&mid) = self.env.res_to_mover.get(&rid)
                            && let Some(b) = self.world.core.fleet.get(mid)
                        {
                            mat_pos(&b.item.mat500.m)
                        } else {
                            Vec3::new(pr.pos.x as f32, pr.pos.y as f32, pr.pos.z as f32)
                        };
                        let d = (pr_pos - ppos).length();
                        if d < max_dist && best.is_none_or(|(bd, _)| d < bd) {
                            best = Some((d, pres_id));
                        }
                    }
                    if let Some((_, pres_id)) = best
                        && let Some(pd) = self.world.with_ai(&mut self.env, |ai, ah| {
                            ai.get_present_data(Some(pid), pres_id, ah)
                        })
                        && pd.order_info.valid
                        && pd.order_info.cargo_id >= 0
                    {
                        let oi = pd.order_info;
                        return Some(UiContextPanelData::RoadsidePresent {
                            present_id: pres_id,
                            is_trailer,
                            cargo_name: oi.cargo_name,
                            illegal_name: oi.illegal_name,
                            destination: oi.dest_town_title,
                            reward: oi.pay_base.round() as i32,
                            duration_secs: oi.route_duration.round() as i32,
                            weight_tons: (oi.load_weight * 0.001) as f32,
                            volume_m3: oi.load_volume as f32,
                            fragility_pct: ((1.0 - oi.fragility) * 100.0).clamp(0.0, 100.0) as i32,
                        });
                    }
                }
                _ => {}
            }
        }

        // 2. Proximity scan within 20.0 m (`Copter_BoardNearby`, `helicopter.cpp:3823-3894`)
        let mut best_sale: Option<(f32, PlayerId)> = None;
        let mut best_hire: Option<(f32, PlayerId)> = None;
        for cid in self.world.core.vehicles.iter_active() {
            if cid == pcar {
                continue;
            }
            let Some(v) = self.world.core.vehicles.get(cid) else {
                continue;
            };
            let Some(target_pid) = v.player else {
                continue;
            };
            let Some(body) = self.world.core.fleet.get(v.body) else {
                continue;
            };
            let d = (mat_pos(&body.item.mat500.m) - ppos).length() as f32;
            if d > 20.0 {
                continue;
            }
            let flags = self.world.ai.player_flags(target_pid);
            if (flags & 64) != 0 && best_sale.is_none_or(|(bd, _)| d < bd) {
                best_sale = Some((d, target_pid));
            } else if (flags & 0x400) != 0 && best_hire.is_none_or(|(bd, _)| d < bd) {
                best_hire = Some((d, target_pid));
            }
        }

        if let Some((_, target_pid)) = best_sale
            && let Some(pk) = self
                .world
                .with_ai(&mut self.env, |ai, ah| ai.get_parking_info(target_pid, ah))
        {
            return Some(UiContextPanelData::ParkedCarForSale {
                target_pid: target_pid.raw(),
                model_name: pk.vehicle_display_name.unwrap_or_default(),
                price: pk.vehicle_profit,
                power: pk.vehicle_value_param as i32,
                payload: pk.vehicle_price as i32,
                is_stolen: (pk.flags & 4) != 0,
                is_used: (pk.flags & 8) != 0,
            });
        }

        if let Some((_, target_pid)) = best_hire {
            let (pk_opt, pdata, photo_idx) = self.world.with_ai(&mut self.env, |ai, ah| {
                (
                    ai.get_parking_info(target_pid, ah),
                    ai.get_player_data(target_pid, ah),
                    ai.player_place_rank(target_pid, ah),
                )
            });
            if let Some(pk) = pk_opt {
                return Some(UiContextPanelData::FreelanceDriverForHire {
                    target_pid: target_pid.raw(),
                    driver_name: pdata.display_name,
                    tariff: pk.hire_cost,
                    vehicle_name: pk
                        .vehicle_display_name
                        .or(pdata.primary_display_name)
                        .unwrap_or_default(),
                    vehicle_price: pk.vehicle_profit,
                    vehicle_power: pk.vehicle_value_param as i32,
                    vehicle_payload: pk.vehicle_price as i32,
                    photo_idx: photo_idx.clamp(1, 51),
                });
            }
        }

        None
    }

    /// Executes real retail Warehouse Bay load or unload (`AiWorld::load_order` + `apply_cargo`).
    pub fn ui_interact_warehouse_bay(
        &mut self,
        town_sort_key: i32,
        bay: usize,
        unload: bool,
    ) -> UiWarehouseInteractOutcome {
        let Some(pid) = ScenarioRunner::player_id(self) else {
            return UiWarehouseInteractOutcome::None;
        };
        let mut qty = if unload { -10.0 } else { 10.0 };
        let mut out_order_id = -1;
        let order_idx = if unload {
            let has_order = self.world.with_ai(&mut self.env, |ai, ah| {
                ai.has_order_for_town(pid, town_sort_key, ah)
            });
            if !has_order {
                return UiWarehouseInteractOutcome::None;
            }
            if let Some(ti) = self
                .world
                .ai
                .towns
                .iter()
                .position(|t| t.sort_key == town_sort_key)
            {
                if self.world.ai.town_entry_is_delivery(ti, bay) {
                    bay
                } else {
                    (0..self.world.ai.town_entry_count(ti))
                        .find(|&oi| self.world.ai.town_entry_is_delivery(ti, oi))
                        .unwrap_or(0)
                }
            } else {
                0
            }
        } else {
            bay
        };
        let rc = self.world.with_ai(&mut self.env, |ai, ah| {
            ai.load_order(
                pid,
                town_sort_key,
                order_idx,
                &mut qty,
                &mut out_order_id,
                ah,
            )
        });
        if rc >= 0 {
            self.env
                .handle_apply_cargo(&mut self.world.core, &mut self.world.ai);
            if unload {
                UiWarehouseInteractOutcome::Unloaded
            } else {
                UiWarehouseInteractOutcome::Loaded
            }
        } else {
            UiWarehouseInteractOutcome::None
        }
    }

    /// Auto-unloads any matching player cargo orders when an active `WarehouseBay` unload trigger
    /// (`ev.a == 17`, `sub % 100 == 0` or a delivery bay) fires — immediately on the first
    /// boundary crossing at any vehicle speed, matching retail `Game_PlayerMessage` case `17`.
    pub fn ui_try_auto_unload_warehouse(&mut self) -> bool {
        if self.env.ui_events.active_triggers.is_empty() {
            return false;
        }
        let triggers = self.env.ui_events.active_triggers.clone();
        let mut unloaded = false;
        for trig in triggers {
            if trig.kind != UiTriggerKind::WarehouseBay {
                continue;
            }
            let town_sort_key = trig.sub / 100;
            let bay = (trig.sub % 100).max(0) as usize;
            let is_unload_bay = bay == 0
                || self
                    .world
                    .ai
                    .towns
                    .iter()
                    .position(|t| t.sort_key == town_sort_key)
                    .is_some_and(|ti| self.world.ai.town_entry_is_delivery(ti, bay));
            if !is_unload_bay {
                continue;
            }
            if self.ui_interact_warehouse_bay(town_sort_key, bay, true)
                == UiWarehouseInteractOutcome::Unloaded
            {
                unloaded = true;
            }
        }
        unloaded
    }

    /// Loads a roadside cargo/trailer present (`AiWorld::load_present` + `apply_cargo`).
    pub fn ui_interact_present(&mut self, present_id: u32) -> bool {
        let Some(pid) = ScenarioRunner::player_id(self) else {
            return false;
        };
        let mut out_order_id = -1;
        let rc = self.world.with_ai(&mut self.env, |ai, ah| {
            let r = ai.load_present(pid, present_id, &mut out_order_id, ah);
            if r >= 0 {
                ai.pick_present_later(pid, present_id, ah);
            }
            r
        });
        if rc >= 0 {
            self.env
                .handle_apply_cargo(&mut self.world.core, &mut self.world.ai);
            true
        } else {
            false
        }
    }

    /// Toggles tractor-semitrailer hitching (`T`, retail +
    /// `Game_PlayerMessage` case 25).
    ///
    /// When hitching succeeds, syncs `AiWorld`'s `trailer_vehicle` by picking the matching
    /// semitrailer present (`load_present` for loaded trailers + `pick_present`), or falling back
    /// to `player_attach_trailer_rec` if the physical trailer has no active `Present` record.
    pub fn ui_toggle_hitch(&mut self) -> UiHitchOutcome {
        let Some(pcar) = self
            .world
            .core
            .player_view
            .validated_player_car(&self.world.core.vehicles)
        else {
            return UiHitchOutcome::NoChange;
        };
        let has_trailer = self
            .world
            .core
            .vehicles
            .get(pcar)
            .is_some_and(|v| v.hitch_partner.is_some());
        if has_trailer {
            if let Some(v) = self.world.core.vehicles.get_mut(pcar) {
                v.hitch.state_21892 = 1;
            }
            return UiHitchOutcome::DetachRequested;
        }

        let rc = self.world.core.vehicles.find_trailer_taker(
            pcar,
            0,
            &mut self.world.core.fleet,
            &mut self.world.core.cabs,
            &self.world.core.catalog,
            &self.world.core.startup,
            &mut self.env,
        );
        if rc != 0 {
            return UiHitchOutcome::NoChange;
        }

        let Some((pid, trailer_car)) = self
            .world
            .core
            .vehicles
            .get(pcar)
            .and_then(|v| Some((v.player?, v.hitch_partner?)))
        else {
            return UiHitchOutcome::Hitched {
                loaded_cargo: false,
            };
        };
        let Some((tr_res_id, tr_car_type, tr_sub_model)) = self
            .world
            .core
            .vehicles
            .get(trailer_car)
            .map(|v| (v.resource_id, v.car_type, v.sub_model_20396))
        else {
            return UiHitchOutcome::Hitched {
                loaded_cargo: false,
            };
        };

        let matched_present = self.world.ai.presents.iter().find_map(|(&pres_id, pr)| {
            ((pr.state_flags & 32) != 0 && pr.category_flags as i32 == tr_res_id)
                .then_some((pres_id, pr.state_flags))
        });

        let loaded_cargo = if let Some((pres_id, state_flags)) = matched_present {
            let has_cargo = (state_flags & 64) != 0;
            self.world.with_ai(&mut self.env, |ai, ah| {
                if has_cargo {
                    let mut out_order_id = -1;
                    let _ = ai.load_present(pid, pres_id, &mut out_order_id, ah);
                }
                ai.pick_present(pid, pres_id, ah);
            });
            has_cargo
        } else {
            // Fallback for orphaned physical trailers without a `Present` (e.g. pre-fix saves
            // or dev-spawned loose trailers): bind `trailer_vehicle` by matching `VehicleDescr`.
            let ai_idx = self
                .world
                .ai
                .vehicles
                .iter()
                .position(|vd| {
                    vd.class == VehicleClass::Semitrailer
                        && vd.tech_type_idx == tr_car_type
                        && vd.owner_kind == tr_sub_model
                })
                .or_else(|| {
                    self.world.ai.vehicles.iter().position(|vd| {
                        vd.class == VehicleClass::Semitrailer && vd.tech_type_idx == tr_car_type
                    })
                });
            if let Some(idx) = ai_idx {
                self.world
                    .ai
                    .player_attach_trailer_rec(pid, tr_res_id, idx as i32, false);
            }
            false
        };

        self.env
            .handle_apply_cargo(&mut self.world.core, &mut self.world.ai);
        UiHitchOutcome::Hitched { loaded_cargo }
    }

    /// Syncs `AiWorld` when the player's tractor loses its hitched semitrailer via `T` or physics
    /// separation (retail `Radio_Update`).
    pub fn ui_on_player_trailer_detached(&mut self) -> bool {
        let Some(pid) = ScenarioRunner::player_id(self) else {
            return false;
        };
        if !self.world.ai.player_has_trailer_rec(pid) {
            return false;
        }
        self.world.with_ai(&mut self.env, |ai, ah| {
            let _ = ai.loose_semitrailer(pid, ah);
        });
        self.env
            .handle_apply_cargo(&mut self.world.core, &mut self.world.ai);
        true
    }

    /// Drops/forfeits active player cargo orders (`Num-`, `AiWorld::drop_orders_forfeit` + `apply_cargo`).
    pub fn ui_drop_orders_forfeit(&mut self) -> bool {
        let Some(pid) = ScenarioRunner::player_id(self) else {
            return false;
        };
        let had_order = self.world.with_ai(&mut self.env, |ai, ah| {
            ai.get_player_order_info(pid, 0, ah).is_some()
        });
        if !had_order {
            return false;
        }
        self.world.with_ai(&mut self.env, |ai, ah| {
            let _ = ai.drop_orders_forfeit(pid, ah);
        });
        self.env
            .handle_apply_cargo(&mut self.world.core, &mut self.world.ai);
        true
    }

    /// Queries full F4 Company / Hired Drivers / Exchange state (`PlayersScreen_Open` + `Exchange_Draw`).
    pub fn ui_query_exchange_screen(&mut self) -> UiExchangeScreenData {
        let Some(pid) = ScenarioRunner::player_id(self) else {
            return UiExchangeScreenData::default();
        };
        let (pdata, logo_idx, hired_ids) = self.world.with_ai(&mut self.env, |ai, ah| {
            let pd = ai.get_player_data(pid, ah);
            let logo = ai.player_company_logo(pid, ah);
            let mut ids = Vec::new();
            let mut cur = ai.player_hired_first(pid);
            while let Some(hid) = cur {
                ids.push(hid);
                cur = ai.player_hired_next(pid);
            }
            (pd, logo, ids)
        });

        // Retail `Ve_Class(t)` (`game_shell.cpp:8298-8302`): disallow swap for semi-tractors.
        let player_is_tractor = self
            .world
            .core
            .catalog
            .types
            .category_of(pdata.primary_tech_type)
            == Some(2);
        let player_in_race = (pdata.flags & 0x4000) != 0;

        let mut drivers = Vec::with_capacity(hired_ids.len());
        for hid in hired_ids {
            let (hd, photo) = self.world.with_ai(&mut self.env, |ai, ah| {
                (ai.get_player_data(hid, ah), ai.player_place_rank(hid, ah))
            });
            let drv_is_tractor = self
                .world
                .core
                .catalog
                .types
                .category_of(hd.primary_tech_type)
                == Some(2);
            let drv_in_race = (hd.flags & 0x4000) != 0;
            drivers.push(UiExchangeDriverRow {
                player_id: hid.raw(),
                name: hd.display_name,
                skill_norm: hd.rating.clamp(0.0, 1.0) as f32,
                profit: hd.team_cost.round() as i32,
                vehicle_name: hd.primary_display_name.unwrap_or_default(),
                photo_idx: photo.clamp(1, 51),
                can_swap: !player_is_tractor && !drv_is_tractor && !player_in_race && !drv_in_race,
            });
        }

        let cash = pdata.money.round() as i32;
        let total_capital = pdata.capital.round() as i32;
        let assets = (total_capital - cash).max(0);
        UiExchangeScreenData {
            total_capital,
            cash,
            assets,
            max_bar_value: pdata.virtual_capital.max(f64::from(total_capital.max(1))),
            licences: pdata.licence_count as i32,
            company_logo_idx: logo_idx,
            is_licensed: (pdata.flags & 0x1000) != 0,
            drivers,
        }
    }

    /// Fires a hired driver (`Garage_Message(186)`, `AiWorld::player_give_back_cargo`).
    pub fn ui_fire_hired_driver(&mut self, target_pid: u32) -> bool {
        let Some(pid) = ScenarioRunner::player_id(self) else {
            return false;
        };
        let target = PlayerId::new(target_pid);
        if !self.world.ai.players.contains_key(&target) {
            return false;
        }
        let rc = self.world.with_ai(&mut self.env, |ai, ah| {
            ai.player_give_back_cargo(pid, target, 0, ah)
        });
        rc >= 0
    }

    /// Swaps the player vehicle with either a parked car (`flags = 0`) or a hired driver (`flags = 1`).
    pub fn ui_swap_vehicle_with_driver(
        &mut self,
        target_pid: u32,
        is_hired_exchange: bool,
    ) -> bool {
        let Some(pid) = ScenarioRunner::player_id(self) else {
            return false;
        };
        let target = PlayerId::new(target_pid);
        if !self.world.ai.players.contains_key(&target) {
            return false;
        }
        let old_car = ScenarioRunner::player_car(self);
        let old_vid = self.world.ai.players.get(&pid).map(|p| p.vr_id);
        let flags = i32::from(is_hired_exchange);
        let rc = self.world.with_ai(&mut self.env, |ai, ah| {
            ai.player_swap_vehicles(pid, target, flags, ah)
        });
        if rc < 0 {
            return false;
        }
        let new_vid = self.world.ai.players.get(&pid).map(|p| p.vr_id);
        // Sync resource ownership maps & lock flags (`Garage_Message`, `game_shell.cpp:10865-10885`).
        if let Some(ovid) = old_vid {
            self.env.res_players.insert(ovid, target);
            if let Some(e) = self.env.resources.get_mut(ovid) {
                e.flags &= !1;
            }
        }
        if let Some(nvid) = new_vid {
            self.env.res_players.insert(nvid, pid);
            if let Some(e) = self.env.resources.get_mut(nvid) {
                e.flags |= 1;
            }
        }
        let sync_vehicle_owner =
            |v: &mut crate::vehicle::VehicleState, new_owner: PlayerId, new_kind: i32| {
                v.player = Some(new_owner);
                if v.cop_kind_21880 != new_kind {
                    v.cop_kind_21880 = new_kind;
                    v.sync.cop_timer_21912 = 0.0;
                    v.sync.cop_shot_21924 = 0;
                    v.sync_siren_20924 = 0;
                    v.siren_active_20520 = 0;
                }
            };
        // Release old player vehicle back to AI/parked ownership before attaching the new one.
        if let Some(ocar) = old_car {
            self.world
                .core
                .vehicles
                .release_cab_for_ai_swap(ocar, true, &mut self.world.core.cabs);
            let target_kind = self.world.ai.player_kind(target);
            if let Some(v) = self.world.core.vehicles.get_mut(ocar) {
                sync_vehicle_owner(v, target, target_kind);
            }
            self.env.human_cars.remove(&ocar);
            self.env.ai_logged_cars.insert(ocar);
            self.world.detach_player_vehicle();
        }
        // Spawn target vehicle if its resource is currently unloaded in another room.
        if let Some(nvid) = new_vid
            && !self.env.res_to_car.contains_key(&nvid)
        {
            let (mod_name, room_name) = self.world.with_ai(&mut self.env, |ai, ah| {
                let pos = ai.player_position(pid, ah);
                let rp = ai.road_get_parameters(pos, ah);
                (
                    rp.module_name.unwrap_or_default().to_owned(),
                    rp.room_name.unwrap_or_default().to_owned(),
                )
            });
            if !mod_name.is_empty() && !room_name.is_empty() {
                self.reload_room_with_deactivation(&mod_name, &room_name, &[]);
            }
            if !self.env.res_to_car.contains_key(&nvid) {
                self.env
                    .charge_resource_entry(&mut self.world.core, &mut self.world.ai, nvid);
            }
        }
        if let Some(nvid) = new_vid
            && let Some(&new_car) = self.env.res_to_car.get(&nvid)
        {
            self.world
                .core
                .vehicles
                .claim_cab_for_player(new_car, &mut self.world.core.cabs);
            let player_kind = self.world.ai.player_kind(pid);
            if let Some(v) = self.world.core.vehicles.get_mut(new_car) {
                sync_vehicle_owner(v, pid, player_kind);
            }
            self.env.human_cars.insert(new_car);
            // Keep the human player car in `ai_logged_cars` (matching initial spawn) so
            // `ai_car_frame` + `set_player_matrix_in_room` continue updating `pl.pos.road` and
            // `update_player_boxes` (hidden road discovery & navigator).
            self.env.ai_logged_cars.insert(new_car);
            self.world.core.player_view.attach_vehicle(
                new_car,
                &mut self.world.core.vehicles,
                &mut self.world.core.fleet,
                &mut self.world.core.cabs,
                &self.world.core.catalog,
                &mut self.world.core.histories,
                &mut self.env,
            );
        }
        self.env
            .handle_apply_cargo(&mut self.world.core, &mut self.world.ai);
        true
    }

    /// Hires a specific freelance driver (`BackJob.txr` + `Num+`, `AiWorld::player_hire`).
    pub fn ui_hire_nearby_driver(&mut self, target_pid: u32) -> bool {
        let Some(pid) = ScenarioRunner::player_id(self) else {
            return false;
        };
        let target = PlayerId::new(target_pid);
        if !self.world.ai.players.contains_key(&target) {
            return false;
        }
        let rc = self
            .world
            .with_ai(&mut self.env, |ai, ah| ai.player_hire(pid, target, ah));
        rc >= 0
    }

    /// Scans nearest non-player vehicles within `100.0 m` across all 5 retail CB Radio classes
    /// (`CbRadio_Open`, `game_shell.cpp:8766-8808`).
    pub fn ui_scan_cb_radio_targets(&mut self) -> [Option<UiCbTarget>; 5] {
        let mut out: [Option<UiCbTarget>; 5] = [None, None, None, None, None];
        let Some(pid) = ScenarioRunner::player_id(self) else {
            return out;
        };
        let Some(pcar) = ScenarioRunner::player_car(self) else {
            return out;
        };
        let ppos = self
            .world
            .core
            .vehicles
            .get(pcar)
            .and_then(|v| self.world.core.fleet.get(v.body))
            .map_or(Vec3::ZERO, |b| mat_pos(&b.item.mat500.m));

        let mut nearest: [Option<(f32, PlayerId)>; 5] = [None; 5];
        for cid in self.world.core.vehicles.iter_active() {
            if cid == pcar {
                continue;
            }
            let Some(v) = self.world.core.vehicles.get(cid) else {
                continue;
            };
            let Some(tid) = v.player else {
                continue;
            };
            let Some(body) = self.world.core.fleet.get(v.body) else {
                continue;
            };
            let dist = (mat_pos(&body.item.mat500.m) - ppos).length() as f32;
            if dist > 100.0 {
                continue;
            }
            let Some(pl) = self.world.ai.players.get(&tid) else {
                continue;
            };
            let cls = if pl.kind == 5 {
                0 // Police
            } else if pl.kind == 6 {
                1 // Mafia
            } else if (pl.flags & 128) != 0 {
                2 // Opponent
            } else if (pl.flags & 64) != 0 {
                3 // Seller/Dealer
            } else {
                4 // Other Driver
            };
            if nearest[cls].is_none_or(|(bd, _)| dist < bd) {
                nearest[cls] = Some((dist, tid));
            }
        }

        let roadside_repair_cost = self.ui_compute_load_factor(500.0).round() as i32;

        for (cls, slot) in nearest.into_iter().enumerate() {
            let Some((_, tid)) = slot else {
                continue;
            };
            let variant = cls.min(3) as u8;
            let (name, portrait_idx, is_female) = self.world.with_ai(&mut self.env, |ai, ah| {
                let pd = ai.get_player_data(tid, ah);
                let portrait = ai.player_place_rank(tid, ah);
                let female = ai
                    .players
                    .get(&tid)
                    .and_then(|p| {
                        usize::try_from(p.place_id)
                            .ok()
                            .and_then(|i| ai.names.get(i))
                    })
                    .is_some_and(|n| n.sex == DriverSex::Female);
                (pd.display_name, portrait, female)
            });

            let mut offer_disabled = [false; 4];
            let mut offer_refusal_flag = [false; 4];
            let mut offer_prices = [0i32; 4];
            let mut can_order_truck = false;

            let masks = CB_OFFER_MASKS[variant as usize];
            for i in 0..4 {
                let mask = masks[i];
                if mask < 0 {
                    continue;
                }
                let is_order_btn = (variant == 1 && i == 2) || (variant == 3 && i == 1);
                if is_order_btn {
                    let (rc, _) = self.world.with_ai(&mut self.env, |ai, ah| {
                        ai.prepare_vehicle_order(tid, None, ah)
                    });
                    if rc == 3 {
                        offer_disabled[i] = true;
                    } else {
                        can_order_truck = true;
                    }
                    continue;
                }
                if variant == 3 && i == 0 {
                    // Retail `Dealer_Open` (`game_shell.cpp:7974-7980`): still query `query_bribe_sum(..., 64)`
                    // for disabled/refusal flags; only price comes from `Player_LoadFactor(500.0)`.
                    let (rc, _) = self
                        .world
                        .with_ai(&mut self.env, |ai, ah| ai.query_bribe_sum(pid, tid, 64, ah));
                    match rc {
                        1 => offer_disabled[i] = true,
                        2 => offer_refusal_flag[i] = true,
                        _ => offer_prices[i] = roadside_repair_cost,
                    }
                    continue;
                }
                let (rc, sum) = self.world.with_ai(&mut self.env, |ai, ah| {
                    ai.query_bribe_sum(pid, tid, mask as u32, ah)
                });
                match rc {
                    1 => offer_disabled[i] = true,
                    2 => offer_refusal_flag[i] = true,
                    _ => offer_prices[i] = sum.round().max(0.0) as i32,
                }
            }

            let max_portrait = match variant {
                0 => 15,
                1 => 8,
                _ => 51,
            };

            out[cls] = Some(UiCbTarget {
                class_idx: cls,
                variant,
                player_id: tid.raw(),
                name,
                portrait_idx: portrait_idx.clamp(1, max_portrait),
                is_female,
                offer_disabled,
                offer_refusal_flag,
                offer_prices,
                can_order_truck,
            });
        }
        out
    }

    /// Computes retail `Player_LoadFactor(base)` (`game_shell.cpp:1313-1332`):
    /// `base + damage * 5000 + fuel_deficit_below_30pct + used_car_surcharge`.
    #[must_use]
    pub fn ui_compute_load_factor(&self, base: f64) -> f64 {
        let Some(car) = ScenarioRunner::player_car(self) else {
            return base;
        };
        let damage = self
            .world
            .core
            .vehicles
            .car_health_555500(car, &self.world.core.fleet, &self.world.core.cabs)
            .max(0.0);
        let (fuel_ramp_pos, fuel_high) = self
            .world
            .core
            .vehicles
            .get(car)
            .and_then(|v| v.cab)
            .and_then(|cid| self.world.core.cabs.get(cid))
            .map_or((1.0, 0.0), |cab| {
                let ramp = cab.wear.ramps[1];
                (
                    f64::from(ramp.position()).clamp(0.0, 1.0),
                    f64::from(ramp.high().max(0.0)),
                )
            });
        let mut cost = base + damage * 5000.0;
        let used_fuel_frac = 1.0 - fuel_ramp_pos;
        if used_fuel_frac > 0.7 && fuel_high > 0.0 {
            cost += 2.0 * (used_fuel_frac - 0.7) * fuel_high;
        }
        if let Some(pid) = ScenarioRunner::player_id(self)
            && self.world.ai.players.get(&pid).is_some_and(|p| {
                (p.flags & 0x0200_0000) != 0
                    || p.primary_vehicle
                        .as_ref()
                        .is_some_and(|v| (v.flags40 & 1) != 0)
            })
        {
            cost += self.world.ai.driver_cargo_factor_for(pid).max(0.0);
        }
        cost
    }

    /// Queries prepared vehicle order info for `model_idx ∈ 0..total_models` (`27` retail +
    /// `buyable = true` modular vehicles) and `color_idx ∈ 0..total_colors`.
    /// Skips unavailable (`rc == 1`) models in `step_dir` (`+1` or `-1`) matching `Dealer_Draw:7087-7095`.
    pub fn ui_prepare_cb_vehicle_order(
        &mut self,
        target_pid: u32,
        model_idx: usize,
        color_idx: usize,
        step_dir: i8,
    ) -> Option<UiCbVehicleOrderInfo> {
        let tid = PlayerId::new(target_pid);
        let buyable_mods: Vec<(String, usize, Option<String>, &'static str)> = self
            .mod_vehicles
            .buyable_added_entries()
            .map(|e| {
                let fallback_mask = match e.manifest.category {
                    openkor_formats::vehicle_mod::VehicleModCategory::Car => "m16\\bmw1.msk",
                    openkor_formats::vehicle_mod::VehicleModCategory::Lorry => "m16\\zil1.msk",
                    openkor_formats::vehicle_mod::VehicleModCategory::Tractor => "m16\\daf1.msk",
                };
                (
                    e.id.clone(),
                    e.paint_presets.len().clamp(1, 6),
                    e.preview_path.clone(),
                    fallback_mask,
                )
            })
            .collect();
        let total_models = 27 + buyable_mods.len();
        let step = if step_dir < 0 {
            total_models - 1
        } else {
            1usize
        };
        let mut cur = model_idx % total_models;
        for _ in 0..total_models {
            let (model, total_colors, clamped_color, mask_name, preview_vfs_path) = if cur < 27 {
                let c = color_idx % 4;
                let Some(m) = cb_truck_ai_model_name(cur, c) else {
                    cur = (cur + step) % total_models;
                    continue;
                };
                (
                    m,
                    4usize,
                    c,
                    format!("m16\\{}{}.msk", CB_TRUCK_MASK_PREFIXES[cur], c + 1),
                    None,
                )
            } else {
                let (ref id, preset_cnt, ref preview, fallback_mask) = buyable_mods[cur - 27];
                let c = color_idx % preset_cnt;
                (
                    format!("MOD_{}_{}", id.to_ascii_uppercase(), c + 1),
                    preset_cnt,
                    c,
                    fallback_mask.to_owned(),
                    preview.clone(),
                )
            };
            let (rc, info_opt) = self.world.with_ai(&mut self.env, |ai, ah| {
                ai.prepare_vehicle_order(tid, Some(&model), ah)
            });
            if rc != 1
                && let Some(info) = info_opt
            {
                return Some(UiCbVehicleOrderInfo {
                    model_idx: cur,
                    color_idx: clamped_color,
                    total_models,
                    total_colors,
                    mask_name,
                    preview_vfs_path,
                    model_display_name: info.vehicle_display_name,
                    // Retail `ai_host_adapter.cpp:1773-1775` + `Dealer_Draw:7101-7104`:
                    // `d32` ("МОЩНОСТЬ") = `value_param` (hp), `price` ("ГРУЗОПОДЪЕМН.") = `base_price` (kg).
                    power_hp: info.value_param.round() as i32,
                    payload_kg: info.base_price.round() as i32,
                    location: info.location,
                    order_fee: info.order_fee.round() as i32,
                });
            }
            cur = (cur + step) % total_models;
        }
        None
    }

    /// Executes a CB Radio bribe/protection/hire/tip offer (`AiWorld::offer_bribe`).
    pub fn ui_execute_cb_offer(&mut self, target_pid: u32, offer_mask: u32) -> bool {
        let Some(pid) = ScenarioRunner::player_id(self) else {
            return false;
        };
        let tid = PlayerId::new(target_pid);
        if !self.world.ai.players.contains_key(&tid) {
            return false;
        }
        let rc = self.world.with_ai(&mut self.env, |ai, ah| {
            ai.offer_bribe(pid, tid, offer_mask, ah)
        });
        rc >= 0
    }

    /// Executes CB Radio roadside repair (`Shell_PayRepair(Player_LoadFactor(500.0), 10)`).
    pub fn ui_execute_cb_roadside_repair(&mut self) -> (u8, i32, bool) {
        let cost = self.ui_compute_load_factor(500.0);
        let cost_i32 = cost.round().max(0.0) as i32;
        let Some(pid) = ScenarioRunner::player_id(self) else {
            return (0, 0, false);
        };
        let cur = ScenarioRunner::player_money(self);
        if !cur.is_finite() || cur <= cost {
            return (2, 0, false);
        }
        let used_car = (self.world.ai.player_flags(pid) & 0x0200_0000) != 0;
        self.world.with_ai(&mut self.env, |ai, ah| {
            ai.player_set_money(pid, (cur - cost).max(0.0), ah);
        });
        self.world.ai.player_clear_flags(pid);
        let mut runner = Self::empty_ui_runner();
        runner.full_repair(self);
        if let Some(car) = ScenarioRunner::player_car(self)
            && let Some(cab_id) = self.world.core.vehicles.get(car).and_then(|v| v.cab)
            && let Some(cab) = self.world.core.cabs.get_mut(cab_id)
        {
            cab.snap.tipped_13124 = 0;
            if cab.wear.ramps[1].position() < 0.3 {
                cab.wear.ramps[1].set_position(0.3);
            }
        }
        runner.place_player_on_road(self);
        (1, cost_i32, used_car)
    }

    /// Orders a custom vehicle via CB Radio (`AiWorld::order_vehicle`), supporting both the 27
    /// retail slots (`0..27`) and appended `buyable = true` modular vehicles (`>= 27`).
    pub fn ui_execute_cb_order_vehicle(
        &mut self,
        target_pid: u32,
        model_idx: usize,
        color_idx: usize,
    ) -> bool {
        let Some(pid) = ScenarioRunner::player_id(self) else {
            return false;
        };
        let tid = PlayerId::new(target_pid);
        let model = if model_idx < 27 {
            let Some(m) = cb_truck_ai_model_name(model_idx, color_idx % 4) else {
                return false;
            };
            m
        } else {
            let Some(entry) = self
                .mod_vehicles
                .buyable_added_entries()
                .nth(model_idx - 27)
            else {
                return false;
            };
            let preset_cnt = entry.paint_presets.len().clamp(1, 6);
            format!(
                "MOD_{}_{}",
                entry.id.to_ascii_uppercase(),
                (color_idx % preset_cnt) + 1
            )
        };
        let rc = self.world.with_ai(&mut self.env, |ai, ah| {
            ai.order_vehicle(pid, tid, Some(&model), ah)
        });
        rc >= 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cb_truck_ai_model_names_match_retail_table_exact() {
        assert_eq!(
            cb_truck_ai_model_name(0, 0).as_deref(),
            Some("DAF_TRACTOR1")
        );
        assert_eq!(
            cb_truck_ai_model_name(10, 2).as_deref(),
            Some("URAGAN_TRACTOR3")
        );
        assert_eq!(
            cb_truck_ai_model_name(14, 1).as_deref(),
            Some("GAZEL_LORRY2")
        );
        assert_eq!(cb_truck_ai_model_name(22, 3).as_deref(), Some("BMW_M5_4"));
        assert_eq!(
            cb_truck_ai_model_name(23, 0).as_deref(),
            Some("JEEP_NISSAN_GREEN")
        );
        assert_eq!(
            cb_truck_ai_model_name(24, 3).as_deref(),
            Some("GAZEL_RED_VAN")
        );
        assert_eq!(cb_truck_ai_model_name(26, 2).as_deref(), Some("CAYMAN3"));
        assert_eq!(cb_truck_ai_model_name(27, 0), None);
        assert_eq!(SERVICE_REPAIR_BUTTONS, [0, 1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn retail_ui_hooks_warehouse_service_load_factor_swap_and_presents() {
        use std::path::PathBuf;
        use std::sync::Arc;
        let game_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        if !game_dir.join("TRUCK.INI").exists() {
            return;
        }
        let vfs: Arc<dyn openkor_vfs::Vfs> = Arc::new(openkor_vfs::HostFs::with_root(&game_dir));
        let mut host = NativeWorldHost::new(vfs);
        host.start_new_game_with_options("TestDriver", false, false, 50, 50, 50)
            .expect("start_new_game_with_options");
        // Advance a few frames so towns populate warehouse orders & AI vehicles settle.
        for _ in 0..5 {
            host.step_frame(1.0 / 30.0);
        }

        let pid = ScenarioRunner::player_id(&host).expect("human player id");
        let pcar = ScenarioRunner::player_car(&host).expect("human player car");

        // 1. Warehouse Bay 1 (`sub = town * 100 + 1`) previews real cargo (`entries[1]`) and loads it.
        let town_keys: Vec<i32> = host.world.ai.towns.iter().map(|t| t.sort_key).collect();
        let town_with_bay1 = town_keys.into_iter().find(|&sk| {
            let (rc, oi) = host.world.with_ai(&mut host.env, |ai, ah| {
                ai.get_order_info(Some(pid), sk, 1, ah)
            });
            rc >= 0 && oi.valid && oi.cargo_id >= 0
        });
        if let Some(town_sk) = town_with_bay1 {
            host.env.ui_events.active_triggers = vec![crate::native_host::UiActiveTrigger {
                kind: UiTriggerKind::WarehouseBay,
                sub: town_sk * 100 + 1,
            }];
            let panel = host.ui_scan_context_panel();
            assert!(
                matches!(
                    panel,
                    Some(UiContextPanelData::WarehouseOrder { bay: 1, .. })
                ),
                "Bay 1 trigger must preview entries[1], got {panel:?}"
            );
            let outcome = host.ui_interact_warehouse_bay(town_sk, 1, false);
            assert_eq!(outcome, UiWarehouseInteractOutcome::Loaded);
            assert!(host.ui_drop_orders_forfeit());

            // Empty unload bay (`bay == 0` with no matching cargo) must NOT open an empty
            // `WarehouseUnload` panel and must continue scanning subsequent triggers (e.g. bay 1).
            host.env.ui_events.active_triggers = vec![
                crate::native_host::UiActiveTrigger {
                    kind: UiTriggerKind::WarehouseBay,
                    sub: town_sk * 100,
                },
                crate::native_host::UiActiveTrigger {
                    kind: UiTriggerKind::WarehouseBay,
                    sub: town_sk * 100 + 1,
                },
            ];
            let fallback_panel = host.ui_scan_context_panel();
            assert!(
                matches!(
                    fallback_panel,
                    Some(UiContextPanelData::WarehouseOrder { bay: 1, .. })
                ),
                "empty bay 0 must be skipped in favor of subsequent active trigger, got {fallback_panel:?}"
            );
            host.env.ui_events.active_triggers = vec![crate::native_host::UiActiveTrigger {
                kind: UiTriggerKind::WarehouseBay,
                sub: town_sk * 100,
            }];
            assert!(
                !matches!(
                    host.ui_scan_context_panel(),
                    Some(UiContextPanelData::WarehouseUnload { .. })
                ),
                "empty unload bay without cargo must not show WarehouseUnload panel"
            );
            host.env.ui_events.active_triggers = vec![crate::native_host::UiActiveTrigger {
                kind: UiTriggerKind::TownBoard,
                sub: town_sk,
            }];
            assert!(
                matches!(
                    host.ui_scan_context_panel(),
                    Some(UiContextPanelData::TownBoard { .. })
                ),
                "TownBoard must open when stopped (speed <= 2.0 m/s)"
            );
            let pbody = host.world.core.vehicles.get(pcar).unwrap().body;
            let saved_vel = host.world.core.fleet.get(pbody).unwrap().item.vel;
            host.world.core.fleet.get_mut(pbody).unwrap().item.vel = [3.0, 0.0, 0.0];
            assert!(
                !matches!(
                    host.ui_scan_context_panel(),
                    Some(UiContextPanelData::TownBoard { .. })
                ),
                "TownBoard must not open above retail 2.0 m/s speed threshold"
            );
            host.world.core.fleet.get_mut(pbody).unwrap().item.vel = saved_vel;
            host.env.ui_events.active_triggers.clear();
        }

        // 2. Service station reads real `restable.sch` option[1]/option[2] prices (not bogus 1000 fallback)
        //    and respects tire bitmask (`flags == 2` offers tire 2 `k=10` ONLY, not tire 1 `k=9`).
        let svc = host.ui_query_service_screen();
        assert!(
            svc.upgrade_prices.iter().any(|&p| p > 0 && p != 1000),
            "service upgrades must read real restable.sch option[1]/option[2] prices, got {:?}",
            svc.upgrade_prices
        );
        // Place a synthetic service station with slot 9 flags == 2 (tire 2 only) at player position.
        let ppos = host
            .world
            .core
            .vehicles
            .get(pcar)
            .and_then(|v| host.world.core.fleet.get(v.body))
            .map(|b| mat_pos(&b.item.mat500.m))
            .unwrap_or(Vec3::ZERO);
        if let Some(first_svc) = host.world.ai.services.first_mut() {
            first_svc.pos =
                openkor_math::DVec3::new(f64::from(ppos.x), f64::from(ppos.y), f64::from(ppos.z));
            first_svc.slots[9].flags = 2;
        }
        let svc_masked = host.ui_query_service_screen();
        assert!(
            !svc_masked.upgrade_available[9] && svc_masked.upgrade_available[10],
            "tire bitmask flags==2 must hide tire 1 (k=9) and offer tire 2 (k=10)"
        );

        // Regression DEV-008: repurchasing an exhausted fire extinguisher (`slot 12`: `dw0=0, d8=0.0`)
        // at STO must restore full charge stock (`d8 == 1.0`, `ramps_21152[4].position() == 1.0`).
        if let Some(first_svc) = host.world.ai.services.first_mut() {
            first_svc.slots[12].flags = 1;
        }
        if let Some(mut st) = host.world.ai.player_get_state(pid) {
            st[12].dw0 = 0;
            st[12].d8 = 0.0;
            let _ = host.world.ai.player_set_state(pid, &st);
        }
        if let Some(pl) = host.world.ai.players.get_mut(&pid) {
            pl.money = pl.money.max(50_000.0);
        }
        let mut buy_ext = [false; 19];
        buy_ext[16] = true; // SERVICE_UPGRADE_MAP[16] = (12, 1) Fire extinguisher
        let ext_res = host.ui_apply_service_transaction(&buy_ext, &[false; 7], false);
        assert!(
            matches!(ext_res, UiServiceOutcome::Paid { .. }),
            "expected STO extinguisher purchase to succeed, got {ext_res:?}"
        );
        let st_after = host.world.ai.player_get_state(pid).expect("player state");
        assert_eq!(st_after[12].dw0, 1);
        assert!(
            (st_after[12].d8 - 1.0).abs() < 1e-6,
            "DEV-008: repurchased extinguisher must reset d8 to 1.0, got {}",
            st_after[12].d8
        );
        assert!(
            (host.world.core.vehicles.get(pcar).unwrap().ramps_21152[4].position() - 1.0).abs()
                < 1e-5
        );

        // 3. `ui_compute_load_factor` reads `cab.wear.ramps[1]` fuel deficit and used-car flag `0x0200_0000`,
        //    and `ui_execute_cb_roadside_repair` tops cab fuel to 0.3 and clears `0x0200_0000`.
        let base_full = host.ui_compute_load_factor(500.0);
        if let Some(cab_id) = host.world.core.vehicles.get(pcar).and_then(|v| v.cab)
            && let Some(cab) = host.world.core.cabs.get_mut(cab_id)
        {
            cab.wear.ramps[1].set_position(0.05);
        }
        let low_fuel_cost = host.ui_compute_load_factor(500.0);
        assert!(
            low_fuel_cost > base_full + 1.0,
            "low cab fuel must increase load factor ({low_fuel_cost} vs {base_full})"
        );
        if let Some(p) = host.world.ai.players.get_mut(&pid) {
            if let Some(v) = p.primary_vehicle.as_mut() {
                v.flags40 |= 1;
            }
            p.flags |= 0x0200_0000;
        }
        let used_cost = host.ui_compute_load_factor(500.0);
        assert!(
            used_cost >= low_fuel_cost,
            "used-car flag must add surcharge ({used_cost} vs {low_fuel_cost})"
        );
        let (rc_rep, fee_rep, used_warn) = host.ui_execute_cb_roadside_repair();
        assert_eq!(rc_rep, 1);
        assert!(fee_rep > 0 && used_warn);
        assert_eq!(host.world.ai.player_flags(pid) & 0x0200_0000, 0);
        let fuel_after = host
            .world
            .core
            .vehicles
            .get(pcar)
            .and_then(|v| v.cab)
            .and_then(|cid| host.world.core.cabs.get(cid))
            .map(|c| c.wear.ramps[1].position())
            .unwrap_or(0.0);
        assert!(
            fuel_after >= 0.29,
            "roadside repair must top up cab fuel to >= 0.3, got {fuel_after}"
        );

        // 4. F4 `can_swap` excludes semi-tractors (`type_groups[3]..type_groups[4]`), NOT passenger cars.
        let groups = host.world.core.catalog.types.type_groups;
        assert!(
            groups[3] < groups[4],
            "expected non-empty tractor tech group"
        );
        let tractor_descr_idx = host
            .world
            .ai
            .vehicles
            .iter()
            .position(|v| v.tech_type_idx >= groups[3] && v.tech_type_idx < groups[4])
            .expect("tractor vehicle descr") as i32;
        let nontractor_descr_idx = host
            .world
            .ai
            .vehicles
            .iter()
            .position(|v| v.tech_type_idx >= 0 && v.tech_type_idx < groups[3])
            .expect("non-tractor vehicle descr") as i32;
        if let Some(other_pid) = host
            .world
            .ai
            .players
            .keys()
            .copied()
            .find(|&k| k != pid && host.world.ai.players[&k].kind == 2)
        {
            // Temporarily hire `other_pid` into player's team to verify `can_swap` logic.
            if let Some(p) = host.world.ai.players.get_mut(&pid) {
                p.hired_drivers.push(openkor_ai::world::types::PlayerRef {
                    id: Some(other_pid),
                    name: None,
                });
            }
            if let Some(op) = host.world.ai.players.get_mut(&other_pid) {
                op.flags &= !0x4000;
                if let Some(v) = op.primary_vehicle.as_mut() {
                    v.vehicle_descr_idx = tractor_descr_idx;
                }
            }
            let ex_tractor = host.ui_query_exchange_screen();
            let row_tr = ex_tractor
                .drivers
                .iter()
                .find(|d| d.player_id == other_pid.raw())
                .expect("hired driver row");
            assert!(
                !row_tr.can_swap,
                "hired driver in semi-tractor must have can_swap == false"
            );
            if let Some(op) = host.world.ai.players.get_mut(&other_pid)
                && let Some(v) = op.primary_vehicle.as_mut()
            {
                v.vehicle_descr_idx = nontractor_descr_idx;
            }
            let ex_car = host.ui_query_exchange_screen();
            let row_car = ex_car
                .drivers
                .iter()
                .find(|d| d.player_id == other_pid.raw())
                .expect("hired driver row");
            assert!(
                row_car.can_swap,
                "hired driver in non-tractor must have can_swap == true"
            );
        }

        // 5. Vehicle swap transfers `v.player`, `human_cars`, and `res_players` ownership cleanly.
        let active_other = host.world.core.vehicles.iter_active().find_map(|cid| {
            if cid == pcar {
                return None;
            }
            let v = host.world.core.vehicles.get(cid)?;
            let tpid = v.player?;
            (tpid != pid && host.world.ai.players.contains_key(&tpid)).then_some((cid, tpid))
        });
        let (target_car, target_pid) =
            active_other.expect("retail world must have another active vehicle for swap test");
        let player_kind = host.world.ai.player_kind(pid);
        let target_kind = host.world.ai.player_kind(target_pid);
        assert_eq!(player_kind, 1, "human player must have retail kind 1");
        assert_ne!(
            target_kind, 1,
            "swap target driver must have non-human kind so cop_kind_21880 sync is non-tautological"
        );
        if let Some(v) = host.world.core.vehicles.get_mut(target_car) {
            v.cop_kind_21880 = 5;
            v.sync.cop_timer_21912 = 12.0;
            v.sync.cop_shot_21924 = 1;
            v.sync_siren_20924 = 1;
            v.siren_active_20520 = 1;
        }
        // Regression DEV-005: install radar detector (slot 15) + extra fuel tank (slot 13)
        // on the old player car while keeping them uninstalled on `target_car`; swapping must
        // NOT clobber `pcar`'s upgrades during the mid-swap `on_apply_cargo` callback.
        if let Some(mut p_slots) = host.world.ai.player_get_state(pid) {
            p_slots[13].dw0 = 1;
            p_slots[15].dw0 = 1;
            let _ = host.world.ai.player_set_state(pid, &p_slots);
            let mut vals = [0i32; 19];
            for (dst, s) in vals.iter_mut().zip(p_slots.iter()) {
                *dst = s.dw0 as i32;
            }
            host.world.core.vehicles.apply_upgrade_switches(
                pcar,
                &vals,
                &mut host.world.core.cabs,
                &mut host.env,
            );
        }
        if let Some(mut t_slots) = host.world.ai.player_get_state(target_pid) {
            t_slots[13].dw0 = 0;
            t_slots[15].dw0 = 0;
            let _ = host.world.ai.player_set_state(target_pid, &t_slots);
        }

        let swapped = host.ui_swap_vehicle_with_driver(target_pid.raw(), true);
        assert!(swapped, "ui_swap_vehicle_with_driver must succeed");
        assert_eq!(
            host.world.core.vehicles.get(pcar).and_then(|v| v.player),
            Some(target_pid),
            "old player car must transfer ownership to swapped driver"
        );
        assert_eq!(
            host.world.core.vehicles.get(pcar).map(|v| v.cop_kind_21880),
            Some(target_kind),
            "old player car must sync cop_kind_21880 to swapped driver's kind"
        );
        assert_eq!(
            host.world
                .core
                .vehicles
                .get(pcar)
                .map(|v| v.ramps_21152[6].range),
            Some(1),
            "DEV-005: old player car must keep its radar detector upgrade across swap"
        );
        assert_eq!(
            host.world
                .core
                .vehicles
                .get(pcar)
                .and_then(|v| v.cab)
                .and_then(|cid| host.world.core.cabs.get(cid))
                .map(|c| c.wear.ramps[1].range),
            Some(1),
            "DEV-005: old player car must keep its extra fuel tank across swap"
        );
        assert_eq!(
            host.world
                .core
                .vehicles
                .get(target_car)
                .and_then(|v| v.player),
            Some(pid),
            "new player car must transfer ownership to human player"
        );
        let new_v = host.world.core.vehicles.get(target_car).unwrap();
        assert_eq!(
            new_v.cop_kind_21880, player_kind,
            "new player car must sync cop_kind_21880 to human player's kind"
        );
        assert_eq!(
            new_v.sync.cop_timer_21912, 0.0,
            "role change on vehicle swap must clear stale cop_timer_21912"
        );
        assert_eq!(
            new_v.sync.cop_shot_21924, 0,
            "role change on vehicle swap must clear stale cop_shot_21924"
        );
        assert_eq!(
            new_v.sync_siren_20924, 0,
            "role change on vehicle swap must clear stale sync_siren_20924"
        );
        assert_eq!(
            new_v.siren_active_20520, 0,
            "role change on vehicle swap must clear stale siren_active_20520"
        );
        assert_eq!(
            host.world
                .core
                .vehicles
                .get(target_car)
                .map(|v| v.ramps_21152[6].range),
            Some(0),
            "new player car must reflect its own (uninstalled) radar upgrade after swap"
        );
        assert!(!host.env.human_cars.contains(&pcar));
        assert!(host.env.human_cars.contains(&target_car));
        assert!(
            host.env.ai_logged_cars.contains(&target_car),
            "swapped human car must stay in ai_logged_cars for road discovery"
        );

        // 6. `ui_spawn_player_vehicle` populates `DmCatalog` and switches the player truck in-place.
        let cat = host.ui_dm_catalog();
        assert!(
            cat.vehicles.len() >= 2,
            "DmCatalog must expose multiple selectable vehicles"
        );
        let cur_car = ScenarioRunner::player_car(&host).expect("current player car");
        let cur_type = host
            .world
            .core
            .vehicles
            .get(cur_car)
            .map(|v| v.car_type)
            .expect("current car type");
        let alt_idx = cat
            .vehicles
            .iter()
            .position(|v| v.grp != cur_type)
            .expect("alternate vehicle index in catalog");
        let alt_grp = cat.vehicles[alt_idx].grp;
        assert!(
            host.ui_spawn_player_vehicle(alt_idx, 0),
            "ui_spawn_player_vehicle must succeed with catalog populated"
        );
        for _ in 0..3 {
            host.step_frame(1.0 / 30.0);
        }
        let new_car = ScenarioRunner::player_car(&host).expect("spawned player car");
        let new_type = host
            .world
            .core
            .vehicles
            .get(new_car)
            .map(|v| v.car_type)
            .expect("spawned car type");
        assert_eq!(
            new_type, alt_grp,
            "player car_type must switch to requested DmCatalog vehicle grp"
        );

        // 7. `ui_spawn_player_vehicle` preserves stationary zero velocity (no AI rail launch
        //    impulse) and `ui_teleport_to_xyz` snaps the chase camera immediately to the new pose.
        let body_before = host
            .world
            .core
            .vehicles
            .get(new_car)
            .expect("spawned car")
            .body;
        let zero_vel = [0.0_f32; 3];
        host.world
            .core
            .fleet
            .set_velocity(body_before, zero_vel, "test_zero", &mut host.env);
        if let Some(cid) = host.world.core.vehicles.get(new_car).and_then(|v| v.cab) {
            host.world
                .core
                .cabs
                .set_position(cid, Vec3::ZERO, &mut host.env);
        }
        assert!(host.ui_spawn_player_vehicle(0, 0));
        let swapped = ScenarioRunner::player_car(&host).expect("swapped car");
        let swapped_vel = host
            .world
            .core
            .vehicles
            .get(swapped)
            .and_then(|v| host.world.core.fleet.get(v.body))
            .map(|b| b.item.vel)
            .expect("swapped body");
        let speed_after = (swapped_vel[0] * swapped_vel[0]
            + swapped_vel[1] * swapped_vel[1]
            + swapped_vel[2] * swapped_vel[2])
            .sqrt();
        assert!(
            speed_after < 0.05,
            "interactive vehicle swap must preserve stationary velocity, got {speed_after:.2} m/s"
        );

        let cur_pos = host
            .world
            .core
            .vehicles
            .get(swapped)
            .and_then(|v| host.world.core.fleet.get(v.body))
            .map(|b| mat_pos(&b.active_matrix().m))
            .expect("pos");
        host.ui_teleport_to_xyz(
            cur_pos.x + 120.0,
            cur_pos.y + 80.0,
            cur_pos.z + 2.0,
            0.0,
            false,
        );
        assert!(
            host.world.core.player_view.chase_camera.reset_flag
                || (Vec3::new(
                    host.world.core.player_view.chase_camera.smoothed_mat.m[9],
                    host.world.core.player_view.chase_camera.smoothed_mat.m[10],
                    host.world.core.player_view.chase_camera.smoothed_mat.m[11],
                ) - Vec3::new(cur_pos.x + 120.0, cur_pos.y + 80.0, cur_pos.z + 2.0))
                .length()
                    < 30.0,
            "teleport must snap chase camera near new car pose immediately"
        );

        // 8. Retail CB Radio dealer vehicle order (`ui_prepare_cb_vehicle_order`) returns
        //    real horsepower (`value_param`, NOT vehicle cost like 58000) and a non-empty
        //    delivery town name (`location`) from retail `mod_*.sch` parkings.
        let dealer_pid = host
            .world
            .ai
            .players
            .iter()
            .find_map(|(&id, pl)| matches!(pl.kind, 6 | 7 | 9).then_some(id.raw()))
            .expect("retail world must have at least one dealer/mafia");
        let ord = host
            .ui_prepare_cb_vehicle_order(dealer_pid, 0, 0, 1)
            .expect("dealer must offer at least one vehicle");
        assert!(
            (50..=1500).contains(&ord.power_hp),
            "expected realistic engine power_hp (not vehicle dollar price), got {ord:?}"
        );
        assert!(
            ord.payload_kg > 0,
            "expected positive payload_kg, got {ord:?}"
        );
        assert!(
            !ord.location.trim().is_empty(),
            "expected non-empty delivery location for dealer order, got {ord:?}"
        );
    }

    #[test]
    fn service_transaction_guards_mutually_exclusive_tire_slots_9_and_10() {
        let game_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        if !game_dir.join("TRUCK.INI").is_file() {
            return;
        }
        let vfs: std::sync::Arc<dyn openkor_vfs::Vfs> =
            std::sync::Arc::new(openkor_vfs::HostFs::with_root(&game_dir));
        let mut host = NativeWorldHost::new(vfs);
        host.start_new_game("TIRES").expect("start new game");
        host.ui_set_money(1_000_000.0);

        let info = host.ui_query_service_screen();
        if !info.upgrade_available[9] || !info.upgrade_available[10] {
            return;
        }
        let price_10 = info.upgrade_prices[10];
        let mut both = [false; 19];
        both[9] = true;
        both[10] = true;
        let outcome = host.ui_apply_service_transaction(&both, &[false; 7], false);
        assert!(matches!(
            outcome,
            UiServiceOutcome::Paid { cost, .. } if cost == price_10
        ));
    }

    #[test]
    fn toggle_hitch_syncs_ai_trailer_for_warehouse_loading_and_detach_roundtrip() {
        let game_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        if !game_dir.join("TRUCK.INI").is_file() {
            return;
        }
        let vfs: std::sync::Arc<dyn openkor_vfs::Vfs> =
            std::sync::Arc::new(openkor_vfs::HostFs::with_root(&game_dir));
        let mut host = NativeWorldHost::new(vfs);
        host.start_new_game("HITCH").expect("start new game");
        host.world.ai.globals.last_human_load_time = -30.0;
        host.world
            .with_ai(&mut host.env, |ai, ah| ai.task_form_orders(ah));

        let cat = host.ui_dm_catalog();
        let groups = host.world.core.catalog.types.type_groups;
        let tractor_idx = cat
            .vehicles
            .iter()
            .position(|v| v.grp >= groups[3] && v.grp < groups[4])
            .expect("catalog must contain a semi-tractor");
        let van_trailer_idx = cat
            .trailers
            .iter()
            .position(|t| {
                t.skin_ai_idx.first().copied().is_some_and(|ai_i| {
                    ai_i >= 0
                        && host
                            .world
                            .ai
                            .vehicles
                            .get(ai_i as usize)
                            .is_some_and(|vd| (vd.extra_i4 & 1) == 0)
                })
            })
            .expect("catalog must contain a non-tanker semitrailer");

        assert!(host.ui_spawn_player_vehicle(tractor_idx, 0));
        let pid = ScenarioRunner::player_id(&host).expect("human player id");
        let pcar = ScenarioRunner::player_car(&host).expect("human tractor");
        assert_eq!(
            host.world.core.vehicles.get(pcar).map(|v| v.kind),
            Some(VehicleKind::Tractor)
        );
        assert!(host.world.ai.players[&pid].trailer_vehicle.is_none());

        // Find any town bay offering a non-oil cargo.
        let (town_sk, bay) = host
            .world
            .ai
            .towns
            .iter()
            .filter_map(|t| {
                let sk = t.sort_key;
                (1..t.entries.len()).find_map(|b| {
                    let cid = t.entries[b].slot0.or(t.entries[b].slot1)?.cargo_id as usize;
                    let is_oil = host
                        .world
                        .ai
                        .merchandise
                        .get(cid)
                        .is_some_and(|m| (m.flags & 4) != 0);
                    (!is_oil).then_some((sk, b))
                })
            })
            .next()
            .expect("retail world must have a non-oil warehouse bay");

        // Unhitched tractor has zero cargo volume and cannot load.
        let (_, oi_unhitched) = host.world.with_ai(&mut host.env, |ai, ah| {
            ai.get_order_info(Some(pid), town_sk, bay, ah)
        });
        assert_eq!(oi_unhitched.load_weight, 0.0);
        assert_eq!(oi_unhitched.load_volume, 0.0);
        assert_eq!(
            host.ui_interact_warehouse_bay(town_sk, bay, false),
            UiWarehouseInteractOutcome::None
        );

        // Place a real semitrailer at hitchable pose and detach it into an empty `Present` (`32`).
        assert!(host.ui_attach_semi_trailer(van_trailer_idx, 0));
        let tr_res_id = host
            .world
            .core
            .vehicles
            .get(pcar)
            .and_then(|v| v.hitch_partner)
            .and_then(|tr| host.world.core.vehicles.get(tr))
            .map(|v| v.resource_id)
            .expect("attached semitrailer resource_id");
        assert!(tr_res_id >= 101_000);
        assert!(host.ui_detach_semi_trailer());
        assert!(host.world.ai.players[&pid].trailer_vehicle.is_none());
        assert!(
            host.world
                .ai
                .presents
                .values()
                .any(|pr| pr.state_flags == 32 && pr.category_flags as i32 == tr_res_id),
            "detached empty trailer must exist as an active Present"
        );

        // 1. Pressing `T` (`ui_toggle_hitch`) hitches the trailer, picks its `Present`, populates
        //    `pl.trailer_vehicle`, and enables non-zero warehouse order quotes & loading.
        assert_eq!(
            host.ui_toggle_hitch(),
            UiHitchOutcome::Hitched {
                loaded_cargo: false
            }
        );
        let tr_car = host
            .world
            .core
            .vehicles
            .get(pcar)
            .and_then(|v| v.hitch_partner)
            .expect("tractor must be physically hitched");
        assert_eq!(
            host.world.core.vehicles.get(tr_car).map(|v| v.resource_id),
            Some(tr_res_id)
        );
        assert_eq!(
            host.world.ai.players[&pid]
                .trailer_vehicle
                .as_ref()
                .map(|t| t.id0),
            Some(tr_res_id as u32)
        );
        assert!(
            !host
                .world
                .ai
                .presents
                .values()
                .any(|pr| pr.category_flags as i32 == tr_res_id),
            "picked semitrailer Present must be removed from ai.presents"
        );
        let (_, oi_hitched) = host.world.with_ai(&mut host.env, |ai, ah| {
            ai.get_order_info(Some(pid), town_sk, bay, ah)
        });
        assert!(
            oi_hitched.load_weight > 0.0,
            "expected positive load_weight"
        );
        assert!(
            oi_hitched.load_volume > 0.0,
            "expected positive load_volume"
        );
        assert!(oi_hitched.pay_base > 0.0, "expected positive pay_base");
        assert_eq!(
            host.ui_interact_warehouse_bay(town_sk, bay, false),
            UiWarehouseInteractOutcome::Loaded
        );
        assert!(
            !host.world.ai.players[&pid]
                .trailer_vehicle
                .as_ref()
                .expect("trailer_vehicle")
                .orders
                .is_empty()
        );

        // 2. Pressing `T` while coupled requests detach (`state_21892 == 1`); once physics uncouples
        //    and `ui_on_player_trailer_detached` fires, `Ai_LooseSemitrailer` turns it into a
        //    loaded stray `Present` (`32 | 64`) preserving the cargo order.
        assert_eq!(host.ui_toggle_hitch(), UiHitchOutcome::DetachRequested);
        assert_eq!(
            host.world
                .core
                .vehicles
                .get(pcar)
                .map(|v| v.hitch.state_21892),
            Some(1)
        );
        host.world.core.vehicles.tractor_detach_unhitch(
            pcar,
            tr_car,
            &mut host.world.core.fleet,
            &mut host.world.core.cabs,
            &host.world.core.catalog,
            &mut host.env,
        );
        assert!(host.ui_on_player_trailer_detached());
        assert!(host.world.ai.players[&pid].trailer_vehicle.is_none());
        assert!(
            host.world.ai.presents.values().any(|pr| {
                pr.state_flags == (32 | 64)
                    && pr.active_flag == 1
                    && pr.category_flags as i32 == tr_res_id
                    && pr.vehicle.as_ref().is_some_and(|v| !v.orders.is_empty())
            }),
            "detached loaded trailer must become a loaded stray Present"
        );

        // 3. Re-hitching that loaded stray trailer restores the carried order and signals `loaded_cargo`.
        assert_eq!(
            host.ui_toggle_hitch(),
            UiHitchOutcome::Hitched { loaded_cargo: true }
        );
        assert!(
            host.world.ai.players[&pid]
                .trailer_vehicle
                .as_ref()
                .is_some_and(|t| t.id0 == tr_res_id as u32 && !t.orders.is_empty()),
            "re-hitching detached loaded trailer must restore trailer_vehicle and its orders"
        );

        // 4. Fallback: hitching an orphaned physical trailer without any `Present` still binds
        //    `pl.trailer_vehicle` so warehouse orders work.
        host.world.core.vehicles.tractor_detach_unhitch(
            pcar,
            tr_car,
            &mut host.world.core.fleet,
            &mut host.world.core.cabs,
            &host.world.core.catalog,
            &mut host.env,
        );
        host.world.ai.players.get_mut(&pid).unwrap().trailer_vehicle = None;
        assert_eq!(
            host.ui_toggle_hitch(),
            UiHitchOutcome::Hitched {
                loaded_cargo: false
            }
        );
        assert_eq!(
            host.world.ai.players[&pid]
                .trailer_vehicle
                .as_ref()
                .map(|t| t.id0),
            Some(tr_res_id as u32)
        );
        let (_, oi_fallback) = host.world.with_ai(&mut host.env, |ai, ah| {
            ai.get_order_info(Some(pid), town_sk, bay, ah)
        });
        assert!(oi_fallback.load_weight > 0.0 && oi_fallback.load_volume > 0.0);
    }

    #[test]
    fn auto_unload_warehouse_delivers_on_first_crossing_at_high_speed_and_overlapping_triggers() {
        use crate::fleet::{MoverKind, SpawnMoverParams};
        use crate::host::HostNodeHandle;
        use crate::native_host::{UiActiveTrigger, UiNoticeCardEvent};
        use crate::vehicle::{CabDispatchKind, SpawnVehicleParams, VehicleKind};
        use openkor_ai::ids::PlayerId;
        use openkor_ai::world::types::{
            DriverVehicle, Merchandise, Player, PlayerOrder, Town, TownEntry,
        };
        use openkor_math::Mat3x4;
        use openkor_road::PositionId;
        use std::sync::Arc;

        let vfs: Arc<dyn openkor_vfs::Vfs> = Arc::new(openkor_vfs::MemoryVfs::new());
        let mut host = NativeWorldHost::new(vfs);

        // Spawn a player truck moving at 25 m/s (90 km/h) — well above the old buggy 2.0 m/s cap.
        let body = host.world.core.spawn_mover(
            &SpawnMoverParams {
                kind: MoverKind::VehicleBody,
                host_node: HostNodeHandle::NULL,
                room: HostNodeHandle::NULL,
                parent_mat: Mat3x4::IDENTITY,
                local_mat: Mat3x4::IDENTITY,
                scale: 1.0,
                net_id: 0,
                resource_id: 100,
                preallocated_object_id: None,
                node_name: "player_truck".to_owned(),
                resource_cluster_name: String::new(),
            },
            &mut host.env,
        );
        host.world.core.fleet.get_mut(body).unwrap().item.vel = [25.0, 0.0, 0.0];
        let pcar = host.world.core.vehicles.spawn_vehicle(SpawnVehicleParams {
            kind: VehicleKind::Standard,
            body,
            cab: None,
            cab_dispatch: CabDispatchKind::PhysicsOnly,
            car_type: 0,
            resource_id: 100,
        });
        let pid = PlayerId::from_raw(1).unwrap();
        host.world.core.vehicles.get_mut(pcar).unwrap().player = Some(pid);
        host.world.core.player_view.player_car = Some(pcar);
        host.env.res_to_car.insert(100, pcar);

        host.world.ai.merchandise.push(Merchandise {
            id: "CARGO_A".to_owned(),
            display_name: "Cargo A".to_owned(),
            weight_per_unit: 100.0,
            volume_per_unit: 1.0,
            max_price: 500.0,
            flags: 0,
            ..Merchandise::default()
        });
        host.world.ai.towns = vec![
            Town {
                name: "SRC".to_owned(),
                title: "Origin".to_owned(),
                sort_key: 10,
                unload_node: 0,
                primary_node: 0,
                town_costs: vec![0.0, 100.0],
                entries: vec![TownEntry {
                    node_id: 0,
                    flags: 1,
                    slot0: None,
                    slot1: None,
                }],
                merchandise_ids: vec![0],
                ..Town::default()
            },
            Town {
                name: "DST".to_owned(),
                title: "Dest".to_owned(),
                sort_key: 20,
                unload_node: 1,
                primary_node: 1,
                town_costs: vec![100.0, 0.0],
                entries: vec![
                    TownEntry {
                        node_id: 1,
                        flags: 1, // unload bay (bay == 0)
                        slot0: None,
                        slot1: None,
                    },
                    TownEntry {
                        node_id: 2,
                        flags: 0, // loading bay (bay == 1)
                        slot0: None,
                        slot1: None,
                    },
                ],
                merchandise_ids: vec![0],
                ..Town::default()
            },
        ];

        let mut player = Player::new(pid, "Driver");
        player.kind = 1;
        player.b792 = true;
        player.vr_id = 100;
        player.money = 1_000.0;
        let mut drv = DriverVehicle {
            vehicle_descr_idx: 0,
            ..Default::default()
        };
        drv.orders.push(PlayerOrder {
            cargo_id: 0,
            dest_town: 1,
            src_town: 0,
            pos: PositionId::nowhere(),
            quantity: 5.0,
            price: 100.0,
            remaining_fraction: 1.0,
            deadline: 600.0,
            created: 0.0,
            route_duration: 600.0,
            order_kind: 1,
            route_cost: 100.0,
            player_refs: Vec::new(),
            ref_count: 0,
            slot_a: -1,
            slot_b: -1,
            seen_flag: -1,
        });
        player.primary_vehicle = Some(drv);
        host.world.ai.players.insert(pid, player);

        // Overlapping triggers: loading bay 1 appears BEFORE unload bay 0, and speed is 25 m/s.
        host.env.ui_events.active_triggers = vec![
            UiActiveTrigger {
                kind: UiTriggerKind::WarehouseBay,
                sub: 20 * 100 + 1,
            },
            UiActiveTrigger {
                kind: UiTriggerKind::WarehouseBay,
                sub: 20 * 100,
            },
        ];
        assert!(host.ui_player_speed_mps() > 20.0);

        // First crossing MUST immediately deliver the order without showing WarehouseUnload.
        assert!(
            host.ui_try_auto_unload_warehouse(),
            "first crossing of destination unload bay must deliver cargo immediately at any speed"
        );
        assert!(
            host.world.ai.players[&pid]
                .primary_vehicle
                .as_ref()
                .unwrap()
                .orders
                .is_empty(),
            "delivered order must be removed on first crossing"
        );
        assert!(
            host.world.ai.players[&pid].money > 1_000.0,
            "player must be paid on first crossing"
        );
        assert!(
            host.env
                .ui_events
                .pending_notices
                .iter()
                .any(|n| matches!(n, UiNoticeCardEvent::DeliveryOrLicense { .. })),
            "delivery receipt notice must be queued immediately"
        );
        assert!(
            !matches!(
                host.ui_scan_context_panel(),
                Some(UiContextPanelData::WarehouseUnload { .. })
            ),
            "empty WarehouseUnload panel must never show after auto-unload"
        );

        // Subsequent tick inside the same trigger zone must be a no-op (no double pay).
        let money_after = host.world.ai.players[&pid].money;
        assert!(!host.ui_try_auto_unload_warehouse());
        assert_eq!(host.world.ai.players[&pid].money, money_after);
    }

    #[test]
    fn cb_order_mod_vehicle_bypasses_dealer_assortment_and_preserves_world_rng() {
        use crate::catalog::CarTypeRecord;
        use crate::mod_vehicles::discover_and_register_mod_vehicles;
        use openkor_ai::host::NullAiHost;
        use openkor_ai::world::loaders::{build_vehicle_queues, markets_fill_assortments};
        use openkor_ai::world::types::{
            Parking, ParkingSlot, Player, VehicleClass, VehicleDescr, VehicleQueues,
        };
        use openkor_math::DVec3;
        use openkor_vfs::{MemoryVfs, Vfs};
        use std::sync::Arc;

        let vfs = Arc::new(MemoryVfs::new());
        vfs.create_dir_all("vehicles/scania_r500").unwrap();
        vfs.write(
            "vehicles/scania_r500/vehicle.ini",
            b"[VEHICLE]\nschema_version = 1\ninherit = Zil\ncategory = tractor\ndisplay_name = Scania R500\n\n[PHYSICS]\nmass_kg = 9500\npower_hp = 500\n\n[ECONOMY]\nprice = 95000\npayload_kg = 18500\nbuyable = true\nai_traffic = false\n\n[PAINT]\npreset.0 = 0.85, 0.12, 0.10\npreset.1 = 0.12, 0.25, 0.65\n",
        )
        .unwrap();
        // Minimal valid 0-wheel GLB (inherits 4-wheel mounts from Zil).
        let json = br#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[]}],"nodes":[]}"#;
        let mut jb = json.to_vec();
        while !jb.len().is_multiple_of(4) {
            jb.push(b' ');
        }
        let total = 12 + 8 + jb.len();
        let mut glb = Vec::with_capacity(total);
        glb.extend_from_slice(&0x4654_6C67_u32.to_le_bytes());
        glb.extend_from_slice(&2_u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes());
        glb.extend_from_slice(&jb);
        vfs.write("vehicles/scania_r500/exterior.glb", &glb)
            .unwrap();
        vfs.write(
            "vehicles/scania_r500/preview.png",
            &[0x89, b'P', b'N', b'G'],
        )
        .unwrap();

        let mut host = NativeWorldHost::new(vfs.clone());
        let zil = CarTypeRecord {
            type_name: "Zil".to_owned(),
            tech_name: "ZIL 133540".to_owned(),
            category: 1,
            base_cost: 6000.0,
            wheel_count_2144: 4,
            total_wheel_count_2148: 4,
            ..CarTypeRecord::default()
        };
        host.world.core.catalog.types.records = vec![CarTypeRecord::default(); 80];
        host.world.core.catalog.types.records[0] = zil;
        host.world.core.catalog.types.type_groups = [1, 0, 0, 1, 1, 1, 1, 1];

        host.mod_vehicles =
            discover_and_register_mod_vehicles(vfs.as_ref(), &mut host.world.core.catalog);
        assert_eq!(host.mod_vehicles.entries.len(), 1);

        // Seed 1 retail tractor + 1 retail lorry so trailer cloning and RNG checks are realistic.
        let mut retail_tractor = VehicleDescr {
            index: 0,
            id: "DAF_TRACTOR1".to_owned(),
            tech_name: "Daf".to_owned(),
            class: VehicleClass::Tractor,
            allowed_kinds: vec![2, 7],
            weight_param: 40_000.0,
            value_param: 350.0,
            tech_type_idx: 0,
            owner_kind: 0,
            display_name: "DAF".to_owned(),
            trailer_indices: vec![99],
            ..VehicleDescr::default()
        };
        retail_tractor.allow_ai_traffic = true;
        host.world.ai.vehicles.push(retail_tractor);
        host.world.ai.retail_vehicle_descr_count = 1;

        // Baseline vanilla RNG trajectory before mod registration.
        let mut rng_vanilla = host.world.ai.world_rng;
        let mut q_vanilla = VehicleQueues::default();
        build_vehicle_queues(
            &host.world.ai.vehicles,
            0,
            0.5,
            &mut rng_vanilla,
            &mut q_vanilla,
        );

        host.register_mod_vehicles_into_ai();
        assert_eq!(host.world.ai.vehicles.len(), 3); // 1 retail + 2 paint slots
        assert_eq!(host.world.ai.vehicles[1].trailer_indices, vec![99]);
        assert!(!host.world.ai.vehicles[1].allow_ai_traffic);
        assert!(host.world.ai.vehicles[1].is_mod_buyable);

        // Mod with `ai_traffic = false` MUST produce identical queues and world_rng state!
        let mut rng_mod = host.world.ai.world_rng;
        let mut q_mod = VehicleQueues::default();
        build_vehicle_queues(&host.world.ai.vehicles, 0, 0.5, &mut rng_mod, &mut q_mod);
        assert_eq!(q_vanilla, q_mod);
        assert_eq!(rng_vanilla.next_mod(1_000_000), rng_mod.next_mod(1_000_000));

        // Add a road node, parking slot (far from dealer) with empty assortment, and a dealer.
        host.world
            .ai
            .road_net
            .nodes
            .push(openkor_road::RoadNodeGeom {
                pos: DVec3::new(1000.0, 1000.0, 0.0),
                ..openkor_road::RoadNodeGeom::default()
            });
        let mut park = Parking {
            anchor_pos: DVec3::new(1000.0, 1000.0, 0.0),
            assortment_cap: 0.0,
            ..Parking::default()
        };
        park.slots.push(ParkingSlot {
            node_id: 0,
            flags: 4,
            location: "Almazniy".to_owned(),
            ..ParkingSlot::default()
        });
        host.world.ai.parkings.push(park);
        let mut rng_asst = host.world.ai.world_rng;
        let mut dummy_park = host.world.ai.parkings.clone();
        let mut ah = NullAiHost::default();
        markets_fill_assortments(
            &mut dummy_park,
            &host.world.ai.vehicles,
            &mut rng_asst,
            &mut ah,
        );

        let dealer_id = PlayerId::new(42);
        let mut dealer = Player::new(dealer_id, "Dealer");
        dealer.kind = 9; // regular dealer (not mafia)
        dealer.parking_id = 0;
        dealer.parking_slot = 0;
        host.world.ai.players.insert(dealer_id, dealer);

        // Model 27 = Scania R500, color 1 (2nd paint preset).
        let info = host
            .ui_prepare_cb_vehicle_order(42, 27, 1, 1)
            .expect("mod vehicle must be orderable at any dealer");
        assert_eq!(info.model_idx, 27);
        assert_eq!(info.color_idx, 1);
        assert_eq!(info.total_models, 28);
        assert_eq!(info.total_colors, 2);
        assert_eq!(info.model_display_name, "Scania R500");
        assert_eq!(info.power_hp, 500);
        assert_eq!(info.payload_kg, 18500);
        assert_eq!(
            info.preview_vfs_path.as_deref(),
            Some("vehicles/scania_r500/preview.png")
        );
    }
}
