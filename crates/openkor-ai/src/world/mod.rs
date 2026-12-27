//! Owned pure-Rust `AiWorld` state container, task scheduler, `.way`/`*.sch`/`game.cnf`
//! loaders, lifecycle hooks, and full `XAI` save/load orchestration.
//!
//! `AiWorld` is single-owner (`Send + !Sync`, matching `RoadNetwork`'s `Cell`-based
//! edge-cost cache in the single-threaded desktop and Android simulation loop) and
//! completely free of `unsafe`, `std::fs`, `static mut`, and VC6 memory layouts.

pub mod accessors;
pub mod actors;
pub mod economy;
pub mod law_events;
pub mod loaders;
pub mod navigation;
pub mod roads;
pub mod saveload;
pub mod tasks;
pub mod tick;
pub mod types;

use std::collections::BTreeMap;

use openkor_math::{DVec3, safe_sqrt};
use openkor_road::{
    DEFAULT_NODE_SNAP_EPSILON, Hop, PositionId, ROUTE_UNKNOWN, RoadNetwork, SubtractiveRng,
    find_position_route, orient_hops, position_cost_best,
};
use openkor_vfs::Vfs;

use crate::host::{AiDiagnostic, AiHost, FinishEventInfo};
use crate::ids::PlayerId;
use crate::net::NetMachineTable;
use crate::saveload::{SaveLoadError, ServiceSlotWire, WaypointWire};
use crate::world::loaders::{
    NetworkRouteAdapter, WorldLoadError, WorldParseTarget, ambushes_link, build_vehicle_queues,
    cars_check_count, emit_spatial_diag, list_world_files_vfs, load_assoc_strings_vfs,
    load_game_cnf_vfs, load_merchandise_vfs, load_names_vfs, load_restable_vfs,
    load_trashboxes_vfs, load_vehicles_vfs, load_world_files_vfs, markets_fill_assortments,
    parkings_mark_nodes, parse_single_world_file_vfs, sort_towns_markets_dealers, town_cost_nodes,
    towns_costs, towns_costs_cell, towns_mark_nodes, towns_mark_special, vehicles_average_ratio,
    vehicles_resolve_models,
};
use crate::world::roads::{RoadLoadError, load_roads_from_vfs};
use crate::world::tasks::TaskScheduler;
use crate::world::types::{
    Ambush, DEFAULT_AMBUSH_DISTANCE, LOGO_SLOTS, MarketClassState, Merchandise, ModuleRecord,
    NameEntry, NodeMeta, Obstacle, PLAYER_KIND_SLOTS, Parking, PeopleKind, PeopleSwitch, Player,
    Present, ResourceEntry, SERVICE_SLOT_COUNT, Service, StartGameSettings, SwitchBinding, Town,
    TrashboxDescr, VehicleDescr, VehicleQueues, WorldGlobals, WorldSettings,
};
use crate::{eq_or_unordered, lt_or_unordered};

/// Error returned by [`AiWorld::prepare_start_game`].
#[derive(Debug)]
pub enum StartGameError {
    WorldLoad(WorldLoadError),
    SaveLoad(SaveLoadError),
}

impl core::fmt::Display for StartGameError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::WorldLoad(err) => write!(f, "world load failed during start_game: {err}"),
            Self::SaveLoad(err) => write!(f, "XAI save load failed during start_game: {err}"),
        }
    }
}

impl std::error::Error for StartGameError {}

impl From<WorldLoadError> for StartGameError {
    fn from(value: WorldLoadError) -> Self {
        Self::WorldLoad(value)
    }
}

impl From<SaveLoadError> for StartGameError {
    fn from(value: SaveLoadError) -> Self {
        Self::SaveLoad(value)
    }
}

/// High-level milestone reported by [`AiStartGameStepper`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AiLoadPhase {
    LoadingWorldData,
    ComputingRoutes,
    SpawningWorld,
}

/// Fractional progress snapshot emitted between [`AiStartGameStepper::step`] calls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AiLoadPhaseProgress {
    pub phase: AiLoadPhase,
    pub phase_fraction: f32,
    pub total_fraction: f32,
}

/// Result of advancing [`AiStartGameStepper`] by one bounded step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AiLoadStepResult {
    Continue(AiLoadPhaseProgress),
    Done,
}

#[derive(Debug)]
enum AiStartStage {
    ResetAndConfig,
    ParseModules {
        norm_dir: String,
        names: Vec<String>,
        next_idx: usize,
    },
    TownRoutes {
        nodes: Vec<i32>,
        next_town: usize,
        next_col: usize,
    },
    FinalizePrepare,
    SpawnWorld,
    Done,
}

/// Owned, deterministic, step-driven state machine implementing [`AiWorld::start_game`].
///
/// Stepping this loader across frames executes the exact same operations and RNG draws as
/// [`AiWorld::start_game`] in identical order, guaranteeing bit-for-bit Oracle parity.
#[derive(Debug)]
pub struct AiStartGameStepper {
    saved_xai: Option<Vec<u8>>,
    flags: u32,
    settings: Option<StartGameSettings>,
    bump_catalog_before_reset: bool,
    stage: AiStartStage,
}

impl AiStartGameStepper {
    /// Creates a new incremental AI startup stepper for `NewGame`, `LoadSave`, or `Multiplayer`.
    #[must_use]
    pub fn new(
        saved_xai: Option<Vec<u8>>,
        flags: u32,
        settings: Option<StartGameSettings>,
    ) -> Self {
        Self {
            saved_xai,
            flags,
            settings,
            bump_catalog_before_reset: true,
            stage: AiStartStage::ResetAndConfig,
        }
    }

    fn finish_module_parse(&mut self, ai: &mut AiWorld, host: &mut dyn AiHost) -> AiLoadStepResult {
        ambushes_link(&mut ai.towns, &mut ai.ambushes, host);
        sort_towns_markets_dealers(&mut ai.towns, &mut ai.parkings, &mut ai.services);
        let nodes = town_cost_nodes(&ai.towns);
        if nodes.is_empty() {
            self.stage = AiStartStage::FinalizePrepare;
            return AiLoadStepResult::Continue(AiLoadPhaseProgress {
                phase: AiLoadPhase::ComputingRoutes,
                phase_fraction: 0.9,
                total_fraction: 0.65,
            });
        }
        self.stage = AiStartStage::TownRoutes {
            nodes,
            next_town: 0,
            next_col: 0,
        };
        AiLoadStepResult::Continue(AiLoadPhaseProgress {
            phase: AiLoadPhase::ComputingRoutes,
            phase_fraction: 0.0,
            total_fraction: 0.20,
        })
    }

    /// Returns the milestone currently pending execution.
    #[must_use]
    pub fn current_phase(&self) -> AiLoadPhase {
        match &self.stage {
            AiStartStage::ResetAndConfig | AiStartStage::ParseModules { .. } => {
                AiLoadPhase::LoadingWorldData
            }
            AiStartStage::TownRoutes { .. } | AiStartStage::FinalizePrepare => {
                AiLoadPhase::ComputingRoutes
            }
            AiStartStage::SpawnWorld | AiStartStage::Done => AiLoadPhase::SpawningWorld,
        }
    }

    /// Advances the AI startup by at most `max_work_items` bounded work units (clamped to `>= 1`).
    pub fn step(
        &mut self,
        ai: &mut AiWorld,
        vfs: &dyn Vfs,
        host: &mut dyn AiHost,
        max_work_items: usize,
    ) -> Result<AiLoadStepResult, StartGameError> {
        let budget = max_work_items.max(1);
        match core::mem::replace(&mut self.stage, AiStartStage::Done) {
            AiStartStage::ResetAndConfig => {
                // Preserve exact double `catalog_generation` increment parity with `start_game` -> `reset`.
                if self.bump_catalog_before_reset {
                    ai.catalog_generation = ai.catalog_generation.wrapping_add(1);
                }
                ai.reset();
                let seed = (ai.globals.last_event_time as i32 as u32) ^ openkor_road::DEFAULT_SEED;
                let (table, index1, index2) =
                    openkor_script::SubtractiveRng::new(seed).into_raw_parts();
                ai.start_rng = SubtractiveRng {
                    table,
                    index1,
                    index2,
                };

                ai.globals.network_mode = (self.flags & 1) != 0;
                if ai.globals.network_mode {
                    ai.globals.is_host = ((self.flags >> 1) & 1) != 0;
                }
                if let Some(s) = &self.settings {
                    ai.globals.traffic_scale = s.traffic_scale;
                    ai.globals.jeep_mode = s.jeep_mode;
                }

                load_game_cnf_vfs(vfs, &ai.world_dir, &mut ai.settings, &mut ai.globals, host);
                let (norm_dir, names) = list_world_files_vfs(vfs, &ai.world_dir)?;
                if names.is_empty() {
                    return Ok(self.finish_module_parse(ai, host));
                }
                self.stage = AiStartStage::ParseModules {
                    norm_dir,
                    names,
                    next_idx: 0,
                };
                Ok(AiLoadStepResult::Continue(AiLoadPhaseProgress {
                    phase: AiLoadPhase::LoadingWorldData,
                    phase_fraction: 0.25,
                    total_fraction: 0.05,
                }))
            }
            AiStartStage::ParseModules {
                norm_dir,
                names,
                mut next_idx,
            } => {
                let end = next_idx.saturating_add(budget).min(names.len());
                {
                    let mut target = WorldParseTarget {
                        road_net: &ai.road_net,
                        node_meta: &mut ai.node_meta,
                        node_name_map: &ai.node_name_map,
                        module_name_map: &ai.module_name_map,
                        merchandise: &ai.merchandise,
                        resources: &ai.resources,
                        towns: &mut ai.towns,
                        parkings: &mut ai.parkings,
                        services: &mut ai.services,
                        obstacles: &mut ai.obstacles,
                        people: &mut ai.people,
                        ambushes: &mut ai.ambushes,
                    };
                    for name in &names[next_idx..end] {
                        parse_single_world_file_vfs(vfs, &norm_dir, name, &mut target, host);
                    }
                }
                next_idx = end;
                if next_idx < names.len() {
                    let frac = (next_idx as f32) / (names.len() as f32);
                    self.stage = AiStartStage::ParseModules {
                        norm_dir,
                        names,
                        next_idx,
                    };
                    return Ok(AiLoadStepResult::Continue(AiLoadPhaseProgress {
                        phase: AiLoadPhase::LoadingWorldData,
                        phase_fraction: (0.25 + 0.75 * frac).clamp(0.0, 1.0),
                        total_fraction: (0.05 + 0.15 * frac).clamp(0.0, 1.0),
                    }));
                }
                Ok(self.finish_module_parse(ai, host))
            }
            AiStartStage::TownRoutes {
                nodes,
                mut next_town,
                mut next_col,
            } => {
                let total_towns = ai.towns.len();
                let n_cols = nodes.len();
                let mut done_items = 0usize;
                while next_town < total_towns && done_items < budget {
                    if next_col == 0 {
                        ai.towns[next_town].town_costs.clear();
                        ai.towns[next_town].town_costs.reserve(n_cols);
                    }
                    let a = nodes[next_town];
                    while next_col < n_cols && done_items < budget {
                        let cost = towns_costs_cell(
                            a,
                            nodes[next_col],
                            &ai.road_net,
                            &mut ai.route_tables,
                            host,
                        );
                        ai.towns[next_town].town_costs.push(cost);
                        next_col += 1;
                        done_items += 1;
                    }
                    if next_col >= n_cols {
                        next_col = 0;
                        next_town += 1;
                    }
                }
                if next_town < total_towns {
                    let total_cells = total_towns.saturating_mul(n_cols).max(1);
                    let completed_cells = next_town.saturating_mul(n_cols).saturating_add(next_col);
                    let frac = (completed_cells as f32) / (total_cells as f32);
                    self.stage = AiStartStage::TownRoutes {
                        nodes,
                        next_town,
                        next_col,
                    };
                    return Ok(AiLoadStepResult::Continue(AiLoadPhaseProgress {
                        phase: AiLoadPhase::ComputingRoutes,
                        phase_fraction: (0.98 * frac).clamp(0.0, 1.0),
                        total_fraction: (0.20 + 0.45 * frac).clamp(0.0, 1.0),
                    }));
                }
                self.stage = AiStartStage::FinalizePrepare;
                Ok(AiLoadStepResult::Continue(AiLoadPhaseProgress {
                    phase: AiLoadPhase::ComputingRoutes,
                    phase_fraction: 0.98,
                    total_fraction: 0.65,
                }))
            }
            AiStartStage::FinalizePrepare => {
                towns_mark_nodes(&ai.towns, &mut ai.road_net, &mut ai.node_meta);
                parkings_mark_nodes(&ai.parkings, &mut ai.road_net, &mut ai.node_meta, host);
                markets_fill_assortments(&mut ai.parkings, &ai.vehicles, &mut ai.world_rng, host);
                towns_mark_special(&mut ai.towns, &ai.merchandise);
                cars_check_count(&ai.parkings, &mut ai.globals, host);

                if ai.globals.scenario == 0 || ai.globals.scenario == 1 {
                    let key = match &self.settings {
                        Some(s) if ai.globals.scenario != 0 => s.start_key,
                        _ => 1,
                    };
                    ai.set_start_key(key, host);
                }

                build_vehicle_queues(
                    &ai.vehicles,
                    ai.globals.scenario,
                    ai.globals.traffic_scale,
                    &mut ai.world_rng,
                    &mut ai.vehicle_queues,
                );

                let now = host.game_time();
                ai.globals.obstacle_next_time = 0.0;
                ai.globals.last_event_time = now;
                ai.globals.last_speed_time = now;

                if let (Some(bytes), true) = (self.saved_xai.as_deref(), ai.globals.is_host) {
                    ai.load_from_xai(bytes, host)?;
                } else {
                    ai.globals.start_time = ai.globals.last_event_time;
                }
                if eq_or_unordered(ai.globals.obstacle_next_time, 0.0) {
                    ai.globals.obstacle_next_time = ai.globals.last_event_time + 600.0;
                }
                if ai.globals.network_mode {
                    ai.net_list_machines(host);
                }

                let now2 = host.game_time();
                ai.globals.last_event_time = now2;
                ai.globals.last_speed_time = now2;
                ai.human_vehicle_key = None;
                if let Some(s) = &self.settings {
                    ai.human_vehicle_key = s.human_vehicle_key.clone();
                    ai.driver_name = s.driver_name.clone();
                }

                self.stage = AiStartStage::SpawnWorld;
                Ok(AiLoadStepResult::Continue(AiLoadPhaseProgress {
                    phase: AiLoadPhase::SpawningWorld,
                    phase_fraction: 0.0,
                    total_fraction: 0.75,
                }))
            }
            AiStartStage::SpawnWorld => {
                let from_saved = self.saved_xai.is_some();
                if !(from_saved && ai.globals.is_host) {
                    ai.start_world(host);
                    ai.place_presents(0.0, host);
                    if ai.globals.scenario == 0 || ai.globals.scenario == 1 {
                        for node_name in ["pos_work_dr_33", "pos_work_dr_37"] {
                            if let Some(node_id) = ai.node_by_name(node_name, host) {
                                ai.present_at_node(node_id as i32, host);
                            }
                        }
                    }
                }
                ai.finalize_start_game(from_saved, host);
                self.stage = AiStartStage::Done;
                Ok(AiLoadStepResult::Done)
            }
            AiStartStage::Done => Ok(AiLoadStepResult::Done),
        }
    }
}

/// Complete owned state of the Hard Truck 2 AI subsystem.
#[derive(Debug)]
pub struct AiWorld {
    pub world_dir: String,
    pub road_net: RoadNetwork,
    pub node_meta: Vec<NodeMeta>,
    pub edge_names: Vec<String>,
    pub route_tables: [Vec<Vec<u8>>; 2],
    pub modules: Vec<ModuleRecord>,
    pub room_name_map: BTreeMap<String, usize>,
    pub node_name_map: BTreeMap<String, usize>,
    pub module_name_map: BTreeMap<String, usize>,
    pub way_crc: u32,
    pub way_count: u32,
    pub net_machines: NetMachineTable,
    pub world_rng: SubtractiveRng,
    pub start_rng: SubtractiveRng,
    pub shuffle_rng: SubtractiveRng,
    pub scheduler: TaskScheduler,
    pub kind_names: [Option<String>; PLAYER_KIND_SLOTS],
    pub driver_name: String,
    pub human_vehicle_key: Option<String>,
    pub messages: Vec<(String, String)>,
    pub vehicle_display_names: Vec<(String, String)>,
    pub names: Vec<NameEntry>,
    pub merchandise: Vec<Merchandise>,
    pub resources: Vec<ResourceEntry>,
    pub vehicles: Vec<VehicleDescr>,
    pub trashboxes: Vec<TrashboxDescr>,
    pub vehicle_queues: VehicleQueues,
    pub towns: Vec<Town>,
    pub parkings: Vec<Parking>,
    pub services: Vec<Service>,
    pub obstacles: Vec<Obstacle>,
    pub people: Vec<PeopleSwitch>,
    pub ambushes: Vec<Ambush>,
    pub players: BTreeMap<PlayerId, Player>,
    pub next_player_id: u32,
    pub listed_players: Vec<PlayerId>,
    pub waiting_players: Vec<PlayerId>,
    pub presents: BTreeMap<u32, Present>,
    pub next_present_id: u32,
    pub settings: WorldSettings,
    pub globals: WorldGlobals,
    /// Accumulated numeric banner sum (`AI_AddToBanner` / `eventBanner`).
    pub banner_value: f64,
    /// Global AI event kill switch (`g_68d115`, blocks all event kinds including 1 and 7).
    pub events_disabled: bool,
    /// Secondary event suppression flag (`g_68d114`, blocks event kinds != 1 during batch ops).
    pub suppress_events: bool,
    /// Current human/anchor camera world position (`g_68bab0`).
    pub camera_pos: DVec3,
    /// Precomputed race leg remaining costs (`g_raceTimes68cf70[0..12]`).
    pub race_leg_costs: [f64; 12],
    /// Maximum waiting racers required to start a regular race countdown (`g_sg66c6d0` = 4).
    pub race_max_wait: usize,
    /// Per-vehicle free mask for network player creation (`g_cpnFree68a860`).
    pub vehicle_free_mask: Vec<bool>,
    /// Gates multiplayer player-state tick emissions (`g_66f62b`).
    pub net_tick_enabled: bool,
    /// Counter of periodic lane-change ticks (`g_68d1ac`).
    pub change_lanes_count: u32,
    /// Counter of `load_entities` passes (`g_loadCount68d1b4`).
    pub load_count: u32,
    /// Timestamp of the last numbered competition screen message (`g_time68d1b8`).
    pub last_numbered_message_time: f64,
    /// Monotonic catalog generation incremented by `reset`, `initialize`, and `start_game`.
    pub catalog_generation: u64,
    /// Number of retail [`VehicleDescr`] entries loaded from `evehicles.sch` before any
    /// modular vehicles are appended via [`Self::register_mod_vehicle_descr`].
    pub retail_vehicle_descr_count: usize,
}

impl Default for AiWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl AiWorld {
    /// Creates an empty, uninitialized [`AiWorld`] with retail default RNG states.
    #[must_use]
    pub fn new() -> Self {
        let mut world = Self {
            world_dir: String::new(),
            road_net: RoadNetwork::new(),
            node_meta: Vec::new(),
            edge_names: Vec::new(),
            route_tables: [Vec::new(), Vec::new()],
            modules: Vec::new(),
            room_name_map: BTreeMap::new(),
            node_name_map: BTreeMap::new(),
            module_name_map: BTreeMap::new(),
            way_crc: 0xFFFF_FFFF,
            way_count: 0,
            net_machines: NetMachineTable::new(),
            world_rng: SubtractiveRng::init_default(),
            start_rng: SubtractiveRng::init_default(),
            shuffle_rng: SubtractiveRng::init_default(),
            scheduler: TaskScheduler::new(),
            kind_names: default_kind_names(),
            driver_name: "DRIVER".to_owned(),
            human_vehicle_key: None,
            messages: Vec::new(),
            vehicle_display_names: Vec::new(),
            names: Vec::new(),
            merchandise: Vec::new(),
            resources: Vec::new(),
            vehicles: Vec::new(),
            trashboxes: Vec::new(),
            vehicle_queues: VehicleQueues::default(),
            towns: Vec::new(),
            parkings: Vec::new(),
            services: Vec::new(),
            obstacles: Vec::new(),
            people: Vec::new(),
            ambushes: Vec::new(),
            players: BTreeMap::new(),
            next_player_id: 0,
            listed_players: Vec::new(),
            waiting_players: Vec::new(),
            presents: BTreeMap::new(),
            next_present_id: 0,
            settings: WorldSettings::default(),
            globals: WorldGlobals::default(),
            banner_value: 0.0,
            events_disabled: false,
            suppress_events: false,
            camera_pos: DVec3::ZERO,
            race_leg_costs: [0.0; 12],
            race_max_wait: 4,
            vehicle_free_mask: Vec::new(),
            net_tick_enabled: true,
            change_lanes_count: 0,
            load_count: 0,
            last_numbered_message_time: 0.0,
            catalog_generation: 0,
            retail_vehicle_descr_count: 0,
        };
        world.clear_world();
        world
    }

    /// Clears road/catalog world data and resets kind names and driver name (`Ai_ClearWorld`).
    pub fn clear_world(&mut self) {
        self.globals.world_loaded = false;
        self.kind_names = default_kind_names();
        self.driver_name = "DRIVER".to_owned();
        self.vehicles.clear();
        self.road_net = RoadNetwork::new();
        self.node_meta.clear();
        self.edge_names.clear();
        self.route_tables = [Vec::new(), Vec::new()];
        self.modules.clear();
        self.room_name_map.clear();
        self.node_name_map.clear();
        self.module_name_map.clear();
        self.merchandise.clear();
        self.resources.clear();
    }

    /// Resets per-session runtime state, RNG, settings, players, presents, towns, and name counters
    /// (`Ai_Reset`).
    pub fn reset(&mut self) {
        self.catalog_generation = self.catalog_generation.wrapping_add(1);
        self.globals.world_loaded = false;
        self.world_rng = SubtractiveRng::init_default();
        self.globals.start_money = 40000.0;
        self.globals.traffic_scale = 1.0;
        self.globals.jeep_mode = false;

        let saved_density = self.settings.traffic_density;
        let saved_truck = self.settings.human_truck_name.clone();
        let saved_owner = self.settings.human_owner;
        self.settings = WorldSettings {
            traffic_density: saved_density,
            human_truck_name: saved_truck,
            human_owner: saved_owner,
            ..WorldSettings::default()
        };

        self.globals.scenario = 0;
        self.globals.i158 = 0;
        self.globals.first_start_flag = true;
        self.globals.market_classes = [
            MarketClassState {
                class_id: 0,
                parked_count: 0,
                target_count: 0,
                busy_count: 0,
            },
            MarketClassState {
                class_id: 1,
                parked_count: 0,
                target_count: 0,
                busy_count: 0,
            },
            MarketClassState {
                class_id: 2,
                parked_count: 0,
                target_count: 0,
                busy_count: 0,
            },
        ];
        self.globals.dealers_parked = 0;
        self.globals.dealers_target = 0;
        self.globals.dealers_busy = 0;
        self.globals.i160 = 3;
        self.listed_players.clear();
        self.globals.i164 = 0;
        self.waiting_players.clear();
        self.globals.d6d8 = f64::MAX;

        self.towns.clear();
        self.parkings.clear();
        self.services.clear();
        let obstacle_roads: Vec<i32> = self.obstacles.iter().map(|o| o.road_id).collect();
        for road_id in obstacle_roads {
            self.road_net.clear_edge_object_obstacle_flag(road_id);
        }
        self.obstacles.clear();
        self.clear_route_tables();
        for edge in &mut self.road_net.edges {
            edge.flags &= !512;
        }
        for veh in &mut self.vehicles {
            veh.active_count = 0;
            veh.cost_ratio = 1.0;
        }
        for tb in &mut self.trashboxes {
            tb.active_count = 0;
        }
        self.people.clear();
        self.ambushes.clear();
        self.players.clear();
        self.next_player_id = 0;
        // Mirror retail `Ai_Reset` calling `Ai_DestroyPresentSilently` on each present:
        // release occupied-present flag `0x10` on road nodes so a session restart without
        // `initialize()` can re-place presents on fixed nodes (e.g. `pos_work_dr_33`).
        for pr in self.presents.values() {
            if pr.node_id >= 0
                && let Some(rn) = self.road_net.nodes.get_mut(pr.node_id as usize)
            {
                rn.flags &= !0x10u32;
            }
        }
        self.presents.clear();
        self.next_present_id = 0;

        self.globals.present_limits = [2, 5, 5, 5, 5];
        self.globals.present_counts = [0; 5];
        self.globals.kind_counts = [0; PLAYER_KIND_SLOTS];
        self.globals.kind_ids_a = vec![0; PLAYER_KIND_SLOTS];
        self.globals.is_host = true;
        self.globals.network_mode = false;
        self.globals.active_hired_bosses = 0;
        self.globals.logo_flags = vec![0; LOGO_SLOTS];
        self.globals.d190 = 0.0;
        self.globals.i66c700 = 7;
        self.globals.i6e0 = 3;
        self.globals.d6f8 = 300.0;
        self.globals.load_radius = 0.0;
        self.globals.load_done = 0;
        self.globals.load_flag_66c60a = true;
        self.globals.load_i68d134 = 0;
        self.globals.load_near = 0;
        self.globals.d710 = 0.51;
        self.globals.allow_kind7 = false;
        self.last_numbered_message_time = 0.0;

        for entry in &mut self.names {
            entry.active_primary_count = 0;
            entry.active_secondary_count = 0;
        }
    }

    /// Initializes the road network and root catalogs from `vfs` (`Ai_Initialize`).
    pub fn initialize(
        &mut self,
        vfs: &dyn Vfs,
        world_dir: &str,
        host: &mut dyn AiHost,
    ) -> Result<(), RoadLoadError> {
        self.catalog_generation = self.catalog_generation.wrapping_add(1);
        self.world_dir = openkor_vfs::normalize_separators(world_dir);
        self.globals.last_speed_time = self.globals.last_event_time;
        self.clear_world();

        let loaded = load_roads_from_vfs(vfs, &self.world_dir, &mut self.globals.i158, host)?;
        self.road_net = loaded.road_net;
        self.node_meta = loaded.node_meta;
        self.edge_names = loaded.edge_names;
        self.modules = loaded.modules;
        self.room_name_map = loaded.room_name_map;
        self.node_name_map = loaded.node_name_map;
        self.module_name_map = loaded.module_name_map;
        self.way_crc = loaded.way_crc;
        self.way_count = loaded.way_count;
        self.route_tables = [Vec::new(), Vec::new()];

        if self.road_net.nodes.is_empty() {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                100,
                14311,
                "No nodes were defined",
                "",
                "",
            ));
        }
        if self.road_net.edges.is_empty() {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                100,
                14315,
                "No roads were defined",
                "",
                "",
            ));
        }

        self.messages = load_assoc_strings_vfs(vfs, "ms.sch", 2750, host);
        self.vehicle_display_names = load_assoc_strings_vfs(vfs, "vd.sch", 2765, host);
        self.names = load_names_vfs(vfs, host);
        self.merchandise = load_merchandise_vfs(vfs, host);
        self.resources = load_restable_vfs(vfs, host);
        self.vehicles = load_vehicles_vfs(vfs, &self.vehicle_display_names, host);
        self.retail_vehicle_descr_count = self.vehicles.len();
        self.trashboxes = load_trashboxes_vfs(vfs, host);
        vehicles_resolve_models(&mut self.vehicles, host);
        vehicles_average_ratio(&self.vehicles, host, &mut self.globals);
        Ok(())
    }

    /// Looks up a [`VehicleDescr`] by exact `id` without emitting a diagnostic on miss.
    #[must_use]
    pub fn vehicle_descr_by_id(&self, id: &str) -> Option<(usize, &VehicleDescr)> {
        self.vehicles
            .iter()
            .enumerate()
            .find(|(_, v)| v.id.eq_ignore_ascii_case(id))
    }

    /// Registers an idempotent modular [`VehicleDescr`] entry (appended at `>= retail_vehicle_descr_count`).
    /// For [`VehicleClass::Tractor`] with empty `trailer_indices`, clones compatible semi-trailer
    /// indices from `inherit_tech_name` (or the first retail tractor with trailers).
    pub fn register_mod_vehicle_descr(
        &mut self,
        mut descr: VehicleDescr,
        inherit_tech_name: &str,
    ) -> usize {
        if let Some((existing, _)) = self.vehicle_descr_by_id(&descr.id) {
            return existing;
        }
        let idx = self.vehicles.len();
        descr.index = idx as i32;
        if descr.class == types::VehicleClass::Tractor && descr.trailer_indices.is_empty() {
            let retail_end = self.retail_vehicle_descr_count.min(self.vehicles.len());
            let donor = self.vehicles[..retail_end]
                .iter()
                .find(|v| {
                    v.tech_name.eq_ignore_ascii_case(inherit_tech_name)
                        && !v.trailer_indices.is_empty()
                })
                .or_else(|| {
                    self.vehicles[..retail_end].iter().find(|v| {
                        v.class == types::VehicleClass::Tractor && !v.trailer_indices.is_empty()
                    })
                });
            if let Some(d) = donor {
                descr.trailer_indices = d.trailer_indices.clone();
                descr.trailer_id_names = d.trailer_id_names.clone();
            }
        }
        self.vehicles.push(descr);
        if self.vehicle_free_mask.len() < self.vehicles.len() {
            self.vehicle_free_mask.resize(self.vehicles.len(), true);
        }
        idx
    }

    /// Loads `game.cnf` and all sorted `mod_*.sch` files from `self.world_dir` and executes
    /// the retail post-load world passes (`Ai_ReadGameCnf` .. `Cars_CheckCount`).
    pub fn load_game_world(
        &mut self,
        vfs: &dyn Vfs,
        host: &mut dyn AiHost,
    ) -> Result<(), WorldLoadError> {
        load_game_cnf_vfs(
            vfs,
            &self.world_dir,
            &mut self.settings,
            &mut self.globals,
            host,
        );
        {
            let mut target = WorldParseTarget {
                road_net: &self.road_net,
                node_meta: &mut self.node_meta,
                node_name_map: &self.node_name_map,
                module_name_map: &self.module_name_map,
                merchandise: &self.merchandise,
                resources: &self.resources,
                towns: &mut self.towns,
                parkings: &mut self.parkings,
                services: &mut self.services,
                obstacles: &mut self.obstacles,
                people: &mut self.people,
                ambushes: &mut self.ambushes,
            };
            load_world_files_vfs(vfs, &self.world_dir, &mut target, host)?;
        }
        ambushes_link(&mut self.towns, &mut self.ambushes, host);
        sort_towns_markets_dealers(&mut self.towns, &mut self.parkings, &mut self.services);
        towns_costs(
            &mut self.towns,
            &self.road_net,
            &mut self.route_tables,
            host,
        );
        towns_mark_nodes(&self.towns, &mut self.road_net, &mut self.node_meta);
        parkings_mark_nodes(
            &self.parkings,
            &mut self.road_net,
            &mut self.node_meta,
            host,
        );
        markets_fill_assortments(
            &mut self.parkings,
            &self.vehicles,
            &mut self.world_rng,
            host,
        );
        towns_mark_special(&mut self.towns, &self.merchandise);
        cars_check_count(&self.parkings, &mut self.globals, host);
        Ok(())
    }

    /// Sets `start_key` and updates the `"dr"` `"StartKey"` switch (`AI_SetStartKey`).
    pub fn set_start_key(&mut self, key: i32, host: &mut dyn AiHost) {
        self.globals.start_key = key;
        host.update_switch("dr", "StartKey", i32::from(key != 1));
    }

    /// Pre-spawn phase of `Ai_StartGame`: resets state, seeds `start_rng`, loads `game.cnf`
    /// and `mod_*.sch`, updates `StartKey`, builds vehicle queues, and optionally loads `saved_xai`.
    pub fn prepare_start_game(
        &mut self,
        vfs: &dyn Vfs,
        saved_xai: Option<&[u8]>,
        flags: u32,
        settings: Option<&StartGameSettings>,
        host: &mut dyn AiHost,
    ) -> Result<(), StartGameError> {
        let mut stepper = AiStartGameStepper {
            bump_catalog_before_reset: false,
            ..AiStartGameStepper::new(saved_xai.map(ToOwned::to_owned), flags, settings.cloned())
        };
        while !matches!(stepper.stage, AiStartStage::SpawnWorld | AiStartStage::Done) {
            let _ = stepper.step(self, vfs, host, usize::MAX)?;
        }
        Ok(())
    }

    /// Post-spawn phase of `Ai_StartGame`: room sync, logo/market/dealer accounting,
    /// `players_clear_flags_440`, and registration of the 20 periodic tasks for scenario 0.
    pub fn finalize_start_game(&mut self, from_saved: bool, host: &mut dyn AiHost) {
        if from_saved && self.globals.is_host {
            self.globals.first_start_flag = false;
            self.reset_player_rooms(host);
        }
        if self.globals.scenario == 1 || self.globals.scenario == 2 {
            self.globals.b168 = 1;
        }
        self.globals.last_human_load_time = -2048.0;
        self.globals.race_interval = f64::from(self.start_rng.next_mod(600).unwrap_or(0) + 600);
        if from_saved {
            self.globals.next_race_time =
                self.globals.last_event_time + self.globals.race_interval - 300.0;
        }
        self.update_player_rooms(host);

        if let Some(human) = self.local_human_player()
            && human.rating > 0.51
        {
            self.globals.allow_kind7 = true;
        }

        for pl in self.players.values() {
            if pl.logo_idx >= 0
                && let Some(slot) = self.globals.logo_flags.get_mut(pl.logo_idx as usize)
            {
                *slot |= 1;
            }
        }
        if from_saved {
            for pl in self.players.values() {
                if pl.state == 256
                    && (pl.flags & 4) != 0
                    && let Some(cls) = pl.market_class
                    && let Some(mc) = self.globals.market_classes.get_mut(cls)
                {
                    mc.busy_count += 1;
                }
            }
        }
        for pl in self.players.values() {
            if pl.state == 257 && (pl.flags & 4) != 0 {
                self.globals.dealers_busy += 1;
            }
        }

        self.players_clear_flags_440();
        self.scheduler.clear();
        if self.globals.scenario == 0 {
            self.scheduler.register_default_tasks(
                host.game_time(),
                self.globals.traffic_scale,
                self.globals.obstacle_next_time,
                &mut self.world_rng,
            );
        }
        self.globals.world_loaded = true;
    }

    /// Reschedules `ProvideCompetitionRegular` to the front of the queue, resets
    /// entity-loading counters, and spreads nearby players apart (`Ai_RescheduleLoadTask`).
    pub fn reschedule_load_task(&mut self, now: f64, host: &mut dyn AiHost) -> bool {
        let moved = self.scheduler.reschedule_load_task(now);
        self.globals.load_tick = 200;
        self.globals.load_radius = 0.0;
        self.globals.load_done = 0;
        self.globals.load_flag_66c60a = true;
        self.globals.load_near = 0;
        self.re_uncontradict(host);
        moved
    }

    // -----------------------------------------------------------------------
    // Shared RoadNetwork / Hop routing adapters

    /// Converts serialized `WaypointWire` entries into `openkor_road::Hop` values.
    #[must_use]
    pub(crate) fn wire_to_hops(wires: &[WaypointWire]) -> Vec<Hop> {
        wires
            .iter()
            .map(|w| Hop::new(w.node, w.edge_id, w.dir, ROUTE_UNKNOWN))
            .collect()
    }

    /// Converts `openkor_road::Hop` values into serialized `WaypointWire` entries.
    #[must_use]
    pub(crate) fn hops_to_wire(hops: &[Hop]) -> Vec<WaypointWire> {
        hops.iter()
            .map(|h| WaypointWire {
                dir: h.dir,
                node: h.node,
                edge_id: h.edge,
            })
            .collect()
    }

    /// Computes a route of oriented hops and cost between two positions (`Road_FindPositionRoute`).
    pub(crate) fn route_between_positions(
        &mut self,
        side: usize,
        from: PositionId,
        to: PositionId,
        host: &mut dyn AiHost,
    ) -> (Vec<Hop>, f64) {
        let mut adapter = NetworkRouteAdapter {
            road_net: &self.road_net,
            route_tables: &mut self.route_tables,
            host,
        };
        let res = find_position_route(&mut adapter, side, from, to, DEFAULT_NODE_SNAP_EPSILON);
        (res.hops, res.cost)
    }

    /// Evaluates best-direction road route cost between two positions (`Road_PositionCostBest`).
    pub(crate) fn position_route_cost_best(
        &mut self,
        side: usize,
        from: PositionId,
        to: PositionId,
        host: &mut dyn AiHost,
    ) -> f64 {
        let mut adapter = NetworkRouteAdapter {
            road_net: &self.road_net,
            route_tables: &mut self.route_tables,
            host,
        };
        position_cost_best(&mut adapter, side, from, to, DEFAULT_NODE_SNAP_EPSILON).0
    }

    /// Orients a slice of hops in place using `road_net` edge endpoints (`Road_OrientHops`).
    pub(crate) fn orient_road_hops(&self, hops: &mut [Hop], host: &mut dyn AiHost) {
        orient_hops(
            hops,
            |edge_id| self.edge_endpoints(edge_id),
            |_dup| {},
            |err, _hops| {
                host.on_diagnostic(AiDiagnostic::new(
                    0,
                    err.level(),
                    err.line(),
                    err.message(),
                    "",
                    "",
                ));
            },
        );
    }

    /// Refreshes every player's cached `(room_id, module_id)` without firing events
    /// (`Ai_ResetPlayerRooms`).
    pub fn reset_player_rooms(&mut self, host: &mut dyn AiHost) {
        let road_net = &self.road_net;
        for pl in self.players.values_mut() {
            let (room, module) = road_net
                .position_keys(pl.pos, |d| emit_spatial_diag(host, d))
                .unwrap_or((-1, -1));
            pl.room_id = room;
            pl.module_id = module;
        }
    }

    /// Refreshes every player's `(room_id, module_id)`, firing `ai_player_event(pid, 5, 0)`
    /// whenever either ID changes (`Ai_UpdatePlayerRooms`).
    pub fn update_player_rooms(&mut self, host: &mut dyn AiHost) {
        let pids: Vec<PlayerId> = self.players.keys().copied().collect();
        for pid in pids {
            let (pos, old_room, old_mod) = {
                let pl = &self.players[&pid];
                (pl.pos, pl.room_id, pl.module_id)
            };
            let (room, module) = self
                .road_net
                .position_keys(pos, |d| emit_spatial_diag(host, d))
                .unwrap_or((-1, -1));
            if module != old_mod || room != old_room {
                let _ = self.ai_player_event(pid, 5, 0, host);
            }
            if let Some(pl) = self.players.get_mut(&pid) {
                pl.room_id = room;
                pl.module_id = module;
            }
        }
    }

    /// Delivers a gated AI player event to `host` (`Ai_PlayerEvent`).
    ///
    /// - Suppressed when `events_disabled` (`g_68d115`) is true, or when `kind != 7` and
    ///   `(pl.flags & 0x40000) != 0` (removed player).
    /// - `kind == 1` sets `pl.b792 = true` once (emitting line `186` `"Internal error 04721"` if already set).
    /// - All other kinds fire only when `pl.b792 && !suppress_events` (`g_68d114`).
    pub fn ai_player_event(
        &mut self,
        player_id: PlayerId,
        kind: i32,
        arg: i64,
        host: &mut dyn AiHost,
    ) -> i32 {
        if self.events_disabled {
            return 0;
        }
        let Some((flags, b792)) = self.players.get(&player_id).map(|pl| (pl.flags, pl.b792)) else {
            return 0;
        };
        if kind != 7 && (flags & 0x40000) != 0 {
            return 0;
        }
        if kind == 1 {
            if b792 {
                host.on_diagnostic(AiDiagnostic::new(0, 1, 186, "Internal error 04721", "", ""));
                0
            } else {
                if let Some(pl) = self.players.get_mut(&player_id) {
                    pl.b792 = true;
                }
                host.on_ai_event(self, player_id, 1, arg)
            }
        } else if b792 && !self.suppress_events {
            host.on_ai_event(self, player_id, kind, arg)
        } else {
            0
        }
    }

    /// Delivers a structured delivery/race finish event (AI event kind `11`) through the same
    /// `Ai_PlayerEvent` gate (`!events_disabled && !(flags & 0x40000) && b792 && !suppress_events`).
    pub fn ai_player_finish_event(
        &mut self,
        player_id: PlayerId,
        info: Option<&FinishEventInfo>,
        host: &mut dyn AiHost,
    ) {
        if self.events_disabled || self.suppress_events {
            return;
        }
        let allow = self
            .players
            .get(&player_id)
            .is_some_and(|pl| (pl.flags & 0x40000) == 0 && pl.b792);
        if !allow {
            return;
        }
        host.on_player_finish_event(self, player_id, info);
    }

    /// Accumulates `value` into the pending event-banner amount (`AI_AddToBanner`).
    pub fn add_to_banner(&mut self, value: f64) {
        self.banner_value += value;
    }

    /// Flushes `banner_value` to `host.show_event_banner` and resets it to `0.0` (`eventBanner`).
    pub fn flush_event_banner(&mut self, event_id: i32, message: &str, host: &mut dyn AiHost) {
        let value = self.banner_value;
        self.banner_value = 0.0;
        host.show_event_banner(event_id, value, message);
        // Deviation DEV-054: event banner achievement signal.
        host.on_achievement_signal(crate::host::AiAchievementSignal::EventBanner {
            banner_id: event_id,
        });
    }

    /// Clears flags `0x440` (`!0x440 = 0xFFFF_FBBF`) on players without flag `4`
    /// (`Players_ClearFlags440`).
    pub fn players_clear_flags_440(&mut self) {
        for pl in self.players.values_mut() {
            if (pl.flags & 4) == 0 {
                pl.flags &= !0x440;
            }
        }
    }

    /// Applies a scene switch through `host.update_switch` if module and switch name are non-empty
    /// (`AI_UpdateSwitch`).
    pub(crate) fn apply_switch(
        modules: &[ModuleRecord],
        sw: &SwitchBinding,
        host: &mut dyn AiHost,
    ) {
        let Some(mod_idx) = sw.module_idx else {
            return;
        };
        let Some(module) = modules.get(mod_idx) else {
            return;
        };
        if !module.name.is_empty() && !sw.switch_name.is_empty() {
            host.update_switch(&module.name, &sw.switch_name, i32::from(sw.value));
        }
    }

    /// Updates all obstacle, people, ambush, and `"dr"` `"StartKey"` switches when module `name`
    /// loads (`Ai_OnModuleLoadX`).
    pub fn on_module_load_x(&mut self, name: &str, host: &mut dyn AiHost) {
        let in_module = |modules: &[ModuleRecord], sw: &SwitchBinding| -> bool {
            sw.module_idx
                .and_then(|idx| modules.get(idx))
                .is_some_and(|m| m.name == name)
        };

        for ob in &self.obstacles {
            if in_module(&self.modules, &ob.switch) {
                Self::apply_switch(&self.modules, &ob.switch, host);
            }
        }

        if host.road_level() >= 3 {
            for ppl in &mut self.people {
                if !in_module(&self.modules, &ppl.switch) {
                    continue;
                }
                let roll = |rng: &mut SubtractiveRng, chance: f64| -> bool {
                    let r = rng.next_mod(1_000_000).unwrap_or(0);
                    chance * 1_000_000.0 > f64::from(r)
                };
                let grip_low =
                    |h: &dyn AiHost| -> bool { lt_or_unordered(h.weather_wave(0.0), 0.2) };
                let in_daylight = |h: &dyn AiHost| -> bool {
                    let hr = h.time_of_day_hours();
                    hr > 8.0 && lt_or_unordered(hr, 21.0)
                };
                match ppl.kind {
                    PeopleKind::Unconditional => {
                        ppl.switch.value = roll(&mut self.world_rng, ppl.chance);
                    }
                    PeopleKind::GoodWeather => {
                        ppl.switch.value = grip_low(host) && roll(&mut self.world_rng, ppl.chance);
                    }
                    PeopleKind::DayOnly => {
                        ppl.switch.value =
                            in_daylight(host) && roll(&mut self.world_rng, ppl.chance);
                    }
                    PeopleKind::DayGoodWeather => {
                        ppl.switch.value = in_daylight(host)
                            && grip_low(host)
                            && roll(&mut self.world_rng, ppl.chance);
                    }
                    PeopleKind::Unknown => {}
                }
                Self::apply_switch(&self.modules, &ppl.switch, host);
            }
        } else {
            for ppl in &mut self.people {
                if !in_module(&self.modules, &ppl.switch) {
                    continue;
                }
                ppl.switch.value = false;
                Self::apply_switch(&self.modules, &ppl.switch, host);
            }
        }

        for am in &self.ambushes {
            if in_module(&self.modules, &am.switch) {
                Self::apply_switch(&self.modules, &am.switch, host);
            }
        }

        if name.eq_ignore_ascii_case("dr") {
            host.update_switch(name, "StartKey", i32::from(self.globals.start_key != 1));
        }
    }

    // -----------------------------------------------------------------------
    // Player & entity helper operations shared with saveload and Stage 4a-5b

    /// Returns the first local human player (`kind == 1 && (flags & 256) == 0`, `Player_FromId`).
    #[must_use]
    pub fn local_human_player(&self) -> Option<&Player> {
        self.players.values().find(|p| p.is_local_human())
    }

    /// Allocates and inserts a new player with a monotonic [`PlayerId`] (`Players_Append`).
    pub fn add_player(&mut self, name: impl Into<String>) -> PlayerId {
        let id = PlayerId::new(self.next_player_id);
        self.next_player_id = self
            .next_player_id
            .checked_add(1)
            .expect("PlayerId space exhausted");
        self.players.insert(id, Player::new(id, name));
        id
    }

    /// Looks up a player by exact name (`Aidri204_Find`).
    #[must_use]
    pub fn find_player_by_name(&self, name: &str) -> Option<PlayerId> {
        self.players
            .iter()
            .find(|(_, p)| p.name == name)
            .map(|(&id, _)| id)
    }

    /// Allocates and inserts a new present with a monotonic `u32` ID (`Presents_Append`).
    pub fn insert_present(&mut self, mut present: Present) -> u32 {
        let id = self.next_present_id;
        self.next_present_id = self
            .next_present_id
            .checked_add(1)
            .expect("PresentId space exhausted");
        present.id = id;
        self.presents.insert(id, present);
        id
    }

    /// Sets a player's road position (`PlayerBase::SetPosition`): validates position, computes
    /// `world_pos` via `RoadNetwork::point_of`, preserves previous `pos.node` if within `0.001` m,
    /// and forces `pos.m_28 = -1`.
    pub fn set_player_position(
        &mut self,
        player_id: PlayerId,
        pos: PositionId,
        host: &mut dyn AiHost,
    ) {
        self.road_net
            .check_position_arg(pos, 633, |d| emit_spatial_diag(host, d));
        let point = self.road_net.point_of(pos, |d| emit_spatial_diag(host, d));
        let Some(pl) = self.players.get_mut(&player_id) else {
            return;
        };
        pl.world_pos = point;
        let prev_node = pl.pos.node;
        if prev_node >= 0
            && let Some(rn) = self.road_net.nodes.get(prev_node as usize)
        {
            let dx = rn.pos.x - point.x;
            let dy = rn.pos.y - point.y;
            let dz = rn.pos.z - point.z;
            if lt_or_unordered(safe_sqrt((dx * dx + dy * dy) + dz * dz), 0.001) {
                pl.pos = pos;
                pl.pos.node = prev_node;
                pl.pos.m_28 = -1;
                return;
            }
        }
        pl.pos = pos;
        pl.pos.m_28 = -1;
    }

    /// Sets a player's `vr_id`, emitting `(0, 1, 398, "Duplicate vrId", self_name, other_name)`
    /// for each distinct player sharing `vr_id != -1` (`Player::SetVrId`).
    pub fn set_player_vr_id(&mut self, player_id: PlayerId, vr_id: i32, host: &mut dyn AiHost) {
        if vr_id != -1
            && let Some(self_name) = self.players.get(&player_id).map(|p| p.name.clone())
        {
            for (&other_id, other) in &self.players {
                if other_id != player_id && other.vr_id == vr_id {
                    host.on_diagnostic(AiDiagnostic::new(
                        0,
                        1,
                        398,
                        "Duplicate vrId",
                        &self_name,
                        &other.name,
                    ));
                }
            }
        }
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.vr_id = vr_id;
        }
    }

    /// Sets a player's `place_id` (index into `self.names`) and updates `NameEntry` usage counters
    /// (`Player::SetPlace`, bounds-checked).
    pub fn set_player_place(&mut self, player_id: PlayerId, place_id: i32) {
        let Some(pl) = self.players.get_mut(&player_id) else {
            return;
        };
        if pl.place_id == place_id {
            return;
        }
        let primary = matches!(pl.kind, 1 | 2 | 5 | 6);
        let old_place = pl.place_id;
        pl.place_id = place_id;

        if old_place >= 0
            && let Some(entry) = self.names.get_mut(old_place as usize)
        {
            if primary {
                entry.active_primary_count -= 1;
            } else {
                entry.active_secondary_count -= 1;
            }
        }
        if place_id >= 0
            && let Some(entry) = self.names.get_mut(place_id as usize)
        {
            if primary {
                entry.active_primary_count += 1;
            } else {
                entry.active_secondary_count += 1;
            }
        }
    }

    /// Increments `vehicles[descr].active_count` and `globals.kind_counts[kind]` (`Player_Register`).
    pub fn register_player(&mut self, player_id: PlayerId) {
        let Some(pl) = self.players.get(&player_id) else {
            return;
        };
        if let Some(veh) = &pl.primary_vehicle
            && veh.vehicle_descr_idx >= 0
            && let Some(vd) = self.vehicles.get_mut(veh.vehicle_descr_idx as usize)
        {
            vd.active_count += 1;
        }
        if pl.kind >= 0
            && let Some(cnt) = self.globals.kind_counts.get_mut(pl.kind as usize)
        {
            *cnt += 1;
        }
    }

    /// Marks a computer player as listed (`Player_MarkListed`), skipping local human players,
    /// and refreshes derived `flags` (`Player_UpdateFlags`).
    pub fn mark_player_listed(&mut self, player_id: PlayerId) {
        let Some(pl) = self.players.get_mut(&player_id) else {
            return;
        };
        if !pl.is_local_human() {
            if !self.listed_players.contains(&player_id) {
                self.listed_players.push(player_id);
            }
            pl.listed_flag = 1;
        }
        pl.refresh_flags();
        pl.dirty_sync = true;
    }

    /// Retires a player (`Player_Retire`: appends to `waiting_players` unless local human, sets
    /// `state = 5`, `flags |= 0x4000`, refreshes derived `flags`, and marks `dirty_sync = true`).
    pub fn retire_player(&mut self, player_id: PlayerId) {
        let Some(pl) = self.players.get_mut(&player_id) else {
            return;
        };
        if !pl.is_local_human() && !self.waiting_players.contains(&player_id) {
            self.waiting_players.push(player_id);
        }
        pl.state = 5;
        pl.flags |= 0x4000;
        pl.refresh_flags();
        pl.dirty_sync = true;
    }

    // -----------------------------------------------------------------------
    // Stage 4a-6 external C++ entry-point accessors

    /// Resets per-session world state and clears the task scheduler (`AI_FreeList68b99c`).
    pub fn clear_world_and_tasks(&mut self) {
        self.reset();
        self.scheduler.clear();
    }

    /// Sets a present's live vehicle resource handle (`Rec_SetField0`), mirroring into
    /// `Present::vehicle.id0` when present.
    pub fn set_present_vehicle_id(&mut self, present_id: u32, vr_id: i32, host: &mut dyn AiHost) {
        let Some(pr) = self.presents.get_mut(&present_id) else {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                16685,
                "Invalid id",
                "PresentId",
                "()",
            ));
            return;
        };
        pr.category_flags = vr_id as u32;
        if let Some(veh) = pr.vehicle.as_mut() {
            veh.id0 = vr_id as u32;
        }
    }

    /// Returns a present's `state_flags` (`Rec_Field8`), emitting diagnostic `16594` if invalid.
    pub fn present_state_flags(&self, present_id: u32, host: &mut dyn AiHost) -> i32 {
        let Some(pr) = self.presents.get(&present_id) else {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                16594,
                "Invalid id",
                "PresentId",
                "()",
            ));
            return 0;
        };
        pr.state_flags as i32
    }

    /// Returns the speed-limit threshold of the ambush assigned to police player `player_id`
    /// (`Ai_QuerySpeedLimit`), or [`DEFAULT_AMBUSH_DISTANCE`] (`1e28`).
    pub fn query_speed_limit(&self, player_id: PlayerId, host: &mut dyn AiHost) -> f64 {
        let Some(pl) = self.players.get(&player_id) else {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                11493,
                "Invalid id",
                "PlayerId",
                "()",
            ));
            return DEFAULT_AMBUSH_DISTANCE;
        };
        if pl.kind == 5
            && let Some(amb) = self
                .ambushes
                .iter()
                .find(|a| a.assigned_player.id == Some(player_id))
        {
            return amb.distance_limit;
        }
        DEFAULT_AMBUSH_DISTANCE
    }

    /// Sets a player's live vehicle resource handle and mirrors it into `primary_vehicle.id0`
    /// (`Player_SetVehicleId`).
    pub fn player_set_vehicle_id(
        &mut self,
        player_id: PlayerId,
        vr_id: i32,
        host: &mut dyn AiHost,
    ) {
        if !self.players.contains_key(&player_id) {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                16675,
                "Invalid id",
                "PlayerId",
                "()",
            ));
            return;
        }
        self.set_player_vr_id(player_id, vr_id, host);
        if let Some(pl) = self.players.get_mut(&player_id)
            && let Some(veh) = pl.primary_vehicle.as_mut()
        {
            veh.id0 = vr_id as u32;
        }
    }

    /// Returns a player's cash balance (`Player_Value136`), emitting diagnostic `16607` if invalid.
    pub fn player_money(&self, player_id: PlayerId, host: &mut dyn AiHost) -> f64 {
        let Some(pl) = self.players.get(&player_id) else {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                16607,
                "Invalid id",
                "PlayerId",
                "()",
            ));
            return 0.0;
        };
        pl.money
    }

    /// Sets a player's cash balance and runs bankruptcy scheduling (`Player_Set136`).
    pub fn player_set_money(&mut self, player_id: PlayerId, money: f64, host: &mut dyn AiHost) {
        let Some(pl) = self.players.get_mut(&player_id) else {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                16613,
                "Invalid id",
                "PlayerId",
                "()",
            ));
            return;
        };
        pl.money = money;
        self.player_check_bankrupt(player_id);
    }

    /// Refreshes derived flags and returns `pl.flags`, or `0` when missing (`Player_Flags`).
    pub fn player_flags(&mut self, player_id: PlayerId) -> u32 {
        let Some(pl) = self.players.get_mut(&player_id) else {
            return 0;
        };
        pl.refresh_flags();
        pl.flags
    }

    /// Overwrites `pl.flags` and refreshes derived summary bits (`Player_SetFlags`).
    pub fn player_set_flags(&mut self, player_id: PlayerId, flags: u32, host: &mut dyn AiHost) {
        let Some(pl) = self.players.get_mut(&player_id) else {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                16578,
                "Invalid id",
                "PlayerId",
                "()",
            ));
            return;
        };
        pl.flags = flags;
        pl.refresh_flags();
    }

    /// Marks player for delayed removal on next tick (`Player_SetFlag20000`).
    pub fn player_set_flag_20000(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        let Some(pl) = self.players.get_mut(&player_id) else {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                18335,
                "Invalid id",
                "PlayerId",
                "()",
            ));
            return;
        };
        pl.flags |= 0x20000;
    }

    /// Sets a player's current road-slot bitmask (`Player_Set884`).
    pub fn player_set_road_slot(&mut self, player_id: PlayerId, slot: i32, host: &mut dyn AiHost) {
        let Some(pl) = self.players.get_mut(&player_id) else {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                15275,
                "Invalid id",
                "PlayerId",
                "()",
            ));
            return;
        };
        pl.current_road_slot = slot;
    }

    /// Resets a player's road-slot bitmask to `4096` (`AI_RoomFlags4096`).
    pub fn player_reset_road_slot(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        self.player_set_road_slot(player_id, 4096, host);
    }

    /// Updates a player's advance-speed override flag and distance limit (`Player_Set976`).
    pub fn player_set_976(
        &mut self,
        player_id: PlayerId,
        b968: bool,
        d976: f64,
        host: &mut dyn AiHost,
    ) {
        let Some(pl) = self.players.get_mut(&player_id) else {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                18441,
                "Invalid id",
                "PlayerId",
                "()",
            ));
            return;
        };
        pl.b968 = b968;
        pl.d976 = d976;
    }

    /// Returns `names[pl.place_id].portrait_id` (`AiNameRec::i20`), or `-1` when unassigned (`Player_PlaceField20`).
    pub fn player_place_rank(&self, player_id: PlayerId, host: &mut dyn AiHost) -> i32 {
        let Some(pl) = self.players.get(&player_id) else {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                16634,
                "Invalid id",
                "PlayerId",
                "()",
            ));
            return -1;
        };
        if pl.place_id < 0 {
            return -1;
        }
        self.names
            .get(pl.place_id as usize)
            .map_or(-1, |entry| entry.portrait_id)
    }

    /// Returns the player's company logo index (or its boss's logo index), or `-1` if solo
    /// (`Player_Value156`).
    pub fn player_company_logo(&self, player_id: PlayerId, host: &mut dyn AiHost) -> i32 {
        let Some(pl) = self.players.get(&player_id) else {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                16620,
                "Invalid id",
                "PlayerId",
                "()",
            ));
            return -1;
        };
        if let Some(boss_id) = pl.boss.id {
            return self.players.get(&boss_id).map_or(-1, |boss| boss.logo_idx);
        }
        if pl.hired_drivers.is_empty() {
            return -1;
        }
        pl.logo_idx
    }

    /// Replaces the 19 service slots on `primary_vehicle` (`Vehicle_SetTable516`).
    pub fn player_set_vehicle_slots(
        &mut self,
        player_id: PlayerId,
        slots: &[ServiceSlotWire; SERVICE_SLOT_COUNT],
    ) -> i32 {
        let Some(pl) = self.players.get_mut(&player_id) else {
            return -1;
        };
        let Some(veh) = pl.primary_vehicle.as_mut() else {
            return -1;
        };
        veh.slots.clear();
        veh.slots.extend_from_slice(slots);
        0
    }

    /// Places `player_id` at `node_a` and plans a route to `node_b` (`Route_TraceEvent487290`).
    pub fn route_trace_between_nodes(
        &mut self,
        player_id: PlayerId,
        node_a: i32,
        node_b: i32,
        host: &mut dyn AiHost,
    ) {
        let pos = PositionId {
            road: -1,
            node: node_a,
            t: 0.0,
            segment: 0,
            object: 0,
            flags: 0,
            m_28: -1,
        };
        self.set_player_position(player_id, pos, host);
        let _ = self.player_replan_to_node(player_id, node_b, host);
    }
}

fn default_kind_names() -> [Option<String>; PLAYER_KIND_SLOTS] {
    let mut names: [Option<String>; PLAYER_KIND_SLOTS] = core::array::from_fn(|_| None);
    names[1] = Some("LIVE".to_owned());
    names[2] = Some("AI".to_owned());
    names[5] = Some("POLICE".to_owned());
    names[6] = Some("MAFIA".to_owned());
    names[7] = Some("DUMB".to_owned());
    names[8] = Some("GHOST".to_owned());
    names[9] = Some("DEALER".to_owned());
    names
}

#[cfg(test)]
mod tests {
    use openkor_vfs::MemoryVfs;

    use super::*;
    use crate::host::NullAiHost;

    fn assert_send<T: Send>() {}

    #[test]
    fn ai_world_is_send_and_clear_reset_preserve_retail_defaults() {
        assert_send::<AiWorld>();

        let mut world = AiWorld::new();
        assert_eq!(world.driver_name, "DRIVER");
        assert_eq!(world.kind_names[1].as_deref(), Some("LIVE"));
        assert_eq!(world.kind_names[9].as_deref(), Some("DEALER"));

        world.names.push(NameEntry {
            name: "Driver".to_owned(),
            active_primary_count: 3,
            active_secondary_count: 2,
            ..NameEntry::default()
        });
        world.globals.start_money = 999.0;
        world.globals.world_loaded = true;
        world.world_rng.next_mod(100);

        world.reset();
        assert!(!world.globals.world_loaded);
        assert_eq!(world.globals.start_money, 40000.0);
        assert_eq!(world.world_rng, SubtractiveRng::init_default());
        assert_eq!(world.names[0].active_primary_count, 0);
        assert_eq!(world.names[0].active_secondary_count, 0);
        assert_eq!(world.settings.counts[8], 50);
        assert_eq!(world.settings.counts[9], 150);
    }

    #[test]
    fn reset_clears_present_node_flag_for_session_restart() {
        use crate::world::types::TrashboxKind;
        use openkor_road::{RoadEdgeGeom, RoadNodeGeom, RoadObjectGeom, RoadObjectShape, RoomGeom};

        let mut world = AiWorld::new();
        world.road_net.rooms.push(RoomGeom {
            name: Some("r0".to_owned()),
            module_name: Some("m0".to_owned()),
            objects: vec![(0, 0)],
            edges: vec![0],
        });
        let p0 = DVec3::new(0.0, 0.0, 0.0);
        let p1 = DVec3::new(100.0, 0.0, 0.0);
        for (pos, flags, out_e, in_e) in [(p0, 0x02, vec![0], vec![]), (p1, 0, vec![], vec![0])] {
            world.road_net.nodes.push(RoadNodeGeom {
                pos,
                flags,
                room_id: 0,
                module_id: 0,
                room_name: Some("r0".to_owned()),
                module_name: Some("m0".to_owned()),
                edges_out: out_e,
                edges_in: in_e,
            });
        }
        world.road_net.edges.push(RoadEdgeGeom {
            id: 0,
            from_node: 0,
            to_node: 1,
            objects: vec![RoadObjectGeom::new(
                0,
                0,
                RoadObjectShape::from_polyline(vec![p0, p1]),
            )],
            length: 100.0,
            ..RoadEdgeGeom::default()
        });
        world.trashboxes.push(TrashboxDescr {
            kind: TrashboxKind::Roadwork,
            ..TrashboxDescr::default()
        });

        let mut host = NullAiHost::default();
        let pr1 = world.present_at_node(0, &mut host);
        assert!(pr1.is_some());
        assert_eq!(world.road_net.nodes[0].flags, 0x02 | 0x10);
        assert!(host.diagnostics.is_empty());

        world.reset();
        assert_eq!(world.road_net.nodes[0].flags, 0x02);
        assert!(world.presents.is_empty());

        let pr2 = world.present_at_node(0, &mut host);
        assert!(pr2.is_some());
        assert!(host.diagnostics.is_empty());
    }

    #[test]
    fn on_module_load_x_matches_case_sensitivity_and_level3_short_circuit() {
        let mut world = AiWorld::new();
        world.modules.push(ModuleRecord {
            name: "Mod_A".to_owned(),
            index: 0,
            total_len: 0.0,
        });
        world.obstacles.push(Obstacle {
            name: "ob1".to_owned(),
            switch: SwitchBinding {
                module_idx: Some(0),
                switch_name: "sw_ob".to_owned(),
                value: true,
            },
            ..Obstacle::default()
        });
        world.people.push(PeopleSwitch {
            name: "sw_daygw".to_owned(),
            switch: SwitchBinding {
                module_idx: Some(0),
                switch_name: "sw_daygw".to_owned(),
                value: true,
            },
            kind: PeopleKind::DayGoodWeather,
            chance: 1.0,
        });
        world.ambushes.push(Ambush {
            name: "am1".to_owned(),
            switch: SwitchBinding {
                module_idx: Some(0),
                switch_name: "sw_am".to_owned(),
                value: true,
            },
            ..Ambush::default()
        });

        let mut host = NullAiHost::new();
        // Wrong case for module name ("mod_a" != "Mod_A") must NOT fire switches.
        world.on_module_load_x("mod_a", &mut host);
        assert!(host.switches.is_empty());

        // Road level < 3 clears people switch to 0 without advancing world_rng.
        let rng_before = world.world_rng;
        host.road_level = 2;
        world.on_module_load_x("Mod_A", &mut host);
        assert_eq!(world.world_rng, rng_before);
        assert_eq!(
            host.switches,
            vec![
                ("Mod_A".to_owned(), "sw_ob".to_owned(), 1),
                ("Mod_A".to_owned(), "sw_daygw".to_owned(), 0),
                ("Mod_A".to_owned(), "sw_am".to_owned(), 1),
            ]
        );

        // Road level >= 3 at night (hour = 3.0) short-circuits DayGoodWeather without RNG roll!
        host.switches.clear();
        host.road_level = 3;
        host.time_of_day_hours = 3.0;
        host.weather_wave = 0.0;
        world.on_module_load_x("Mod_A", &mut host);
        assert_eq!(world.world_rng, rng_before);
        assert!(!world.people[0].switch.value);

        // Road level >= 3 in daylight (12.0) with good grip (wave = 0.0 < 0.2) rolls world_rng once and sets true.
        host.switches.clear();
        host.time_of_day_hours = 12.0;
        world.on_module_load_x("Mod_A", &mut host);
        assert_ne!(world.world_rng, rng_before);
        assert!(world.people[0].switch.value);

        // Case-insensitive "DR" fires StartKey passing incoming module name.
        host.switches.clear();
        world.globals.start_key = 2;
        world.on_module_load_x("DR", &mut host);
        assert_eq!(
            host.switches,
            vec![("DR".to_owned(), "StartKey".to_owned(), 1)]
        );
    }

    #[test]
    fn start_game_setup_scenarios_and_clear_flags_440() {
        let vfs = MemoryVfs::new();
        vfs.create_dir_all("ENV").expect("mkdir");
        vfs.write("ENV/game.cnf", b"((scenario normal))")
            .expect("game.cnf");
        let mut world = AiWorld::new();
        world.world_dir = "ENV".to_owned();
        let mut host = NullAiHost {
            game_time: 100.0,
            ..NullAiHost::new()
        };

        let start_cfg = StartGameSettings {
            traffic_scale: 0.8,
            human_vehicle_key: Some("ZIL".to_owned()),
            driver_name: "IVAN".to_owned(),
            start_key: 3,
            jeep_mode: true,
        };
        world
            .prepare_start_game(&vfs, None, 0, Some(&start_cfg), &mut host)
            .expect("prepare");
        assert_eq!(world.driver_name, "IVAN");
        assert_eq!(world.globals.start_key, 1); // scenario 0 forces start_key=1
        assert_eq!(world.globals.obstacle_next_time, 700.0); // now(100) + 600

        // start_rng must be seeded from globals.last_event_time (0.0 -> seed = DEFAULT_SEED),
        // NOT host.game_time() (100.0).
        let (exp_table, exp_i1, exp_i2) =
            openkor_script::SubtractiveRng::new(openkor_road::DEFAULT_SEED).into_raw_parts();
        let mut expected_start_rng = SubtractiveRng {
            table: exp_table,
            index1: exp_i1,
            index2: exp_i2,
        };
        assert_eq!(world.start_rng, expected_start_rng);
        let expected_race_interval = f64::from(expected_start_rng.next_mod(600).unwrap_or(0) + 600);

        let p_free = world.add_player("p_free");
        // Verify Player::new retail defaults (Player_Construct) and Player::refresh_flags.
        {
            let pl = &world.players[&p_free];
            assert_eq!(pl.kind, -1);
            assert_eq!(pl.deal_time, f64::MAX);
            assert_eq!(pl.aux_dw120, u32::MAX);
            assert_eq!(pl.aux_dw124, u32::MAX);
            assert_eq!(pl.target_speed, 20.0);
            assert_eq!(pl.d856, 1000.0);
            assert_eq!(pl.bounds_road_id, -1);
            assert_eq!(pl.filter728.value, 2.0);
            assert_eq!(pl.filter728.gain, 1.0 / 256.0);
            assert_eq!(pl.filter448.y1, 1.0);
            assert_eq!(pl.filter408.y1, 0.0);
        }
        world.mark_player_listed(p_free);
        assert_ne!(
            world.players[&p_free].flags & crate::drivers::PLAYER_FLAG_LISTED,
            0
        );
        world.retire_player(p_free);
        assert_ne!(
            world.players[&p_free].flags & crate::drivers::PLAYER_FLAG_RACING,
            0
        );

        world.players.get_mut(&p_free).unwrap().flags = 0x440;
        let p_locked = world.add_player("p_locked");
        world.players.get_mut(&p_locked).unwrap().flags = 0x444; // bit 4 set -> preserved

        world.finalize_start_game(false, &mut host);
        assert!(world.globals.world_loaded);
        assert_eq!(world.globals.race_interval, expected_race_interval);
        assert_eq!(world.start_rng, expected_start_rng);
        assert_eq!(world.scheduler.tasks.len(), 20);
        assert_eq!(world.scheduler.tasks[5].due, 700.0);
        assert_eq!(world.players[&p_free].flags, 0);
        assert_eq!(world.players[&p_locked].flags, 0x444);

        // Scenario 1 (races): registers 0 tasks and sets b168 = 1.
        vfs.write("ENV/game.cnf", b"((scenario races))")
            .expect("game.cnf races");
        world
            .prepare_start_game(&vfs, None, 0, Some(&start_cfg), &mut host)
            .expect("prepare races");
        assert_eq!(world.globals.scenario, 1);
        assert_eq!(world.globals.start_key, 3);
        world.finalize_start_game(false, &mut host);
        assert!(world.scheduler.tasks.is_empty());
        assert_eq!(world.globals.b168, 1);
    }

    #[test]
    fn initialize_on_empty_world_emits_no_nodes_no_roads_and_reschedule_resets_counters() {
        let vfs = MemoryVfs::new();
        vfs.create_dir_all("ENV").expect("mkdir");
        vfs.write("ms.sch", b"()").expect("ms");
        vfs.write("vd.sch", b"()").expect("vd");
        vfs.write("names.sch", b"()").expect("names");
        vfs.write("merchandise.sch", b"()").expect("merch");
        vfs.write("restable.sch", b"()").expect("restable");
        vfs.write("evehicles.sch", b"()").expect("eveh");

        let mut world = AiWorld::new();
        world.globals.last_event_time = 7.25;
        let mut host = NullAiHost {
            game_time: 12.5,
            ..NullAiHost::new()
        };
        world.initialize(&vfs, "ENV\\", &mut host).expect("init");
        assert_eq!(world.world_dir, "ENV");
        // Retail Ai_Initialize copies AI_Now (globals.last_event_time), NOT AI_Time (host.game_time).
        assert_eq!(world.globals.last_speed_time, 7.25);
        assert_eq!(world.globals.present_limits, [2, 5, 5, 5, 5]);
        assert!(host.diagnostics.iter().any(|d| d.line == 14311));
        assert!(host.diagnostics.iter().any(|d| d.line == 14315));

        // Root VFS paths must survive normalization intact.
        assert_eq!(roads::join_vfs_path("/", "a.way"), "/a.way");
        assert_eq!(roads::join_vfs_path("C:\\", "a.way"), "C:/a.way");
        assert_eq!(roads::join_vfs_path("ENV\\", "a.way"), "ENV/a.way");

        world
            .scheduler
            .register_default_tasks(12.5, 1.0, 612.5, &mut world.world_rng);
        world.globals.load_tick = 1;
        world.globals.load_radius = 999.0;
        world.globals.load_done = 5;
        world.globals.load_flag_66c60a = false;
        world.globals.load_near = 7;

        assert!(world.reschedule_load_task(12.5, &mut host));
        assert_eq!(world.globals.load_tick, 200);
        assert_eq!(world.globals.load_radius, 0.0);
        assert_eq!(world.globals.load_done, 0);
        assert!(world.globals.load_flag_66c60a);
        assert_eq!(world.globals.load_near, 0);
    }

    #[test]
    fn ai_start_game_stepper_matches_monolithic_start_game_bit_for_bit() {
        use openkor_road::{RoadEdgeGeom, RoadNodeGeom, RoadObjectGeom, RoadObjectShape, RoomGeom};

        let vfs = MemoryVfs::new();
        vfs.create_dir_all("ENV").expect("mkdir");
        vfs.write("ENV/game.cnf", b"((scenario normal))")
            .expect("game.cnf");
        vfs.write(
            "ENV/mod_a.sch",
            b"((town (name \"TownA\") (key 1) (node \"node_0\")))",
        )
        .expect("mod_a");
        vfs.write(
            "ENV/mod_b.sch",
            b"((town (name \"TownB\") (key 2) (node \"node_2\")))",
        )
        .expect("mod_b");
        vfs.write(
            "ENV/mod_c.sch",
            b"((town (name \"TownC\") (key 3) (node \"node_3\")))",
        )
        .expect("mod_c");

        let make_world = || {
            let mut net = RoadNetwork::new();
            net.rooms.push(RoomGeom {
                name: Some("r0".to_owned()),
                module_name: Some("m0".to_owned()),
                objects: Vec::new(),
                edges: Vec::new(),
            });
            let coords = [
                DVec3::new(0.0, 0.0, 0.0),
                DVec3::new(200.0, 0.0, 0.0),
                DVec3::new(500.0, 0.0, 0.0),
                DVec3::new(1200.0, 0.0, 0.0),
            ];
            for pos in coords {
                net.nodes.push(RoadNodeGeom {
                    pos,
                    flags: 64 | 1 | 2,
                    room_id: 0,
                    module_id: 0,
                    room_name: Some("r0".to_owned()),
                    module_name: Some("m0".to_owned()),
                    edges_out: Vec::new(),
                    edges_in: Vec::new(),
                });
            }
            let mut eid = 0i32;
            for i in 0..(coords.len() - 1) {
                for &(a, b) in &[(i, i + 1), (i + 1, i)] {
                    let mut obj = RoadObjectGeom::new(
                        0,
                        0,
                        RoadObjectShape::from_polyline(vec![coords[a], coords[b]]),
                    );
                    obj.flags = 128;
                    net.edges.push(RoadEdgeGeom {
                        id: eid,
                        from_node: a as i32,
                        to_node: b as i32,
                        objects: vec![obj],
                        ..RoadEdgeGeom::default()
                    });
                    net.nodes[a].edges_out.push(eid);
                    net.nodes[b].edges_in.push(eid);
                    eid += 1;
                }
            }
            net.finish_network();
            net.collect_room_edges();

            let mut w = AiWorld::new();
            w.world_dir = "ENV".to_owned();
            w.road_net = net;
            w.modules.push(ModuleRecord {
                name: "m0".to_owned(),
                index: 0,
                total_len: 1200.0,
            });
            w.node_meta = (0..4)
                .map(|i| NodeMeta {
                    name: format!("node_{i}"),
                    ..NodeMeta::default()
                })
                .collect();
            for (i, m) in w.node_meta.iter().enumerate() {
                w.node_name_map.insert(m.name.clone(), i);
            }
            w
        };

        let cfg = StartGameSettings {
            traffic_scale: 0.5,
            human_vehicle_key: None,
            driver_name: "DRIVER".to_owned(),
            start_key: 1,
            jeep_mode: false,
        };

        let mut mono = make_world();
        let mut mono_host = NullAiHost {
            game_time: 42.0,
            ..NullAiHost::new()
        };
        mono.start_game(&vfs, None, 0, Some(&cfg), &mut mono_host)
            .expect("monolithic start_game");

        let mut stepped = make_world();
        let mut step_host = NullAiHost {
            game_time: 42.0,
            ..NullAiHost::new()
        };
        let mut stepper = AiStartGameStepper::new(None, 0, Some(cfg.clone()));
        let mut prev_frac = -1.0_f32;
        let mut seen_phases = Vec::new();
        let mut steps = 0usize;
        loop {
            steps += 1;
            match stepper
                .step(&mut stepped, &vfs, &mut step_host, 1)
                .expect("step")
            {
                AiLoadStepResult::Continue(p) => {
                    assert!(
                        p.phase_fraction.is_finite() && (0.0..=1.0).contains(&p.phase_fraction)
                    );
                    assert!(
                        p.total_fraction.is_finite() && (0.0..=1.0).contains(&p.total_fraction)
                    );
                    assert!(
                        p.total_fraction >= prev_frac,
                        "progress regressed: {} < {}",
                        p.total_fraction,
                        prev_frac
                    );
                    prev_frac = p.total_fraction;
                    seen_phases.push(p.phase);
                }
                AiLoadStepResult::Done => break,
            }
        }

        assert!(steps >= 6, "expected multiple granular steps, got {steps}");
        assert!(seen_phases.contains(&AiLoadPhase::LoadingWorldData));
        assert!(seen_phases.contains(&AiLoadPhase::ComputingRoutes));
        assert!(seen_phases.contains(&AiLoadPhase::SpawningWorld));

        assert_eq!(stepped.catalog_generation, mono.catalog_generation);
        assert_eq!(stepped.start_rng, mono.start_rng);
        assert_eq!(stepped.world_rng, mono.world_rng);
        assert_eq!(stepped.towns.len(), mono.towns.len());
        for (a, b) in stepped.towns.iter().zip(mono.towns.iter()) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.town_costs, b.town_costs);
        }
        assert_eq!(stepped.route_tables, mono.route_tables);
        assert_eq!(stepped.players.len(), mono.players.len());
        assert_eq!(stepped.presents.len(), mono.presents.len());
        assert_eq!(stepped.scheduler.tasks.len(), mono.scheduler.tasks.len());
        assert_eq!(stepped.globals.race_interval, mono.globals.race_interval);
        assert_eq!(stepped.globals.start_time, mono.globals.start_time);
        assert_eq!(step_host.diagnostics, mono_host.diagnostics);
        assert_eq!(step_host.switches, mono_host.switches);
        assert_eq!(step_host.loading_steps, mono_host.loading_steps);
    }

    #[test]
    fn ai_start_game_stepper_handles_empty_zero_town_world_without_div_by_zero() {
        let vfs = MemoryVfs::new();
        vfs.create_dir_all("ENV").expect("mkdir");
        vfs.write("ENV/game.cnf", b"((scenario normal))")
            .expect("game.cnf");

        let mut world = AiWorld::new();
        world.world_dir = "ENV".to_owned();
        let mut host = NullAiHost::new();
        let mut stepper = AiStartGameStepper::new(None, 0, None);
        let mut prev_frac = 0.0_f32;
        while let AiLoadStepResult::Continue(p) =
            stepper.step(&mut world, &vfs, &mut host, 1).expect("step")
        {
            assert!(p.phase_fraction.is_finite() && (0.0..=1.0).contains(&p.phase_fraction));
            assert!(p.total_fraction.is_finite() && (0.0..=1.0).contains(&p.total_fraction));
            assert!(p.total_fraction >= prev_frac);
            prev_frac = p.total_fraction;
        }
        assert!(world.globals.world_loaded);
        assert!(world.towns.is_empty());
    }
}
