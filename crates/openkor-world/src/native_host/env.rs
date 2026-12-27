use crate::ai_driver::AiVehicleId;
use crate::catalog::{CAR_MODEL_SLOTS, CAR_TYPE_SLOTS, TrashBoxKind};
use crate::fleet::{MoverKind, SpawnMoverParams};
use crate::host::{HostNodeHandle, SceneQueryKind, TruckHost};
use crate::ids::{ModelId, MoverId, TruckCarId};
use crate::native_scene::{NativeSceneAdapter, RoomStreamPlan};
use crate::pl1_save::Pl1GameState;
use crate::resource_table::{ChargeOutcome, MAX_MODULE_ITEMS, ModuleResState, WorldResourceTable};
use crate::startup::check_object_still;
use crate::truck_world::TruckCore;
use crate::vehicle::{CabDispatchKind, SpawnVehicleParams, VehicleKind};
use openkor_ai::host::FinishEventInfo;
use openkor_ai::ids::{PlayerId, VehicleId};
use openkor_ai::world::AiWorld;
use openkor_formats::cp1251::decode_cp1251;
use openkor_formats::wire::WireCodec;
use openkor_formats::wire::truck::{
    CopterItemRes72, CopterItemRes76, PlacedObjRes160, SceneryCarRes156, VehicleResDesc300,
};
use openkor_math::{Mat3x4, Vec3};
use openkor_physics::copter_controller::{
    BulletHitImpulseInput, BulletHitPostVcallInput, bullet_hit_car_flasher_check,
    bullet_hit_car_impulse, bullet_hit_car_post_vcall,
};
use openkor_vfs::Vfs;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use super::ai_bridge::{BorrowedNativeAiHost, CatalogAiCache, DeferredAiAction, SplitNativeAiHost};
use super::events::{
    BulletVisualEvent, FallingTreeVisual, GasPumpExplosionVisualEvent,
    GasPumpFireColumnVisualEvent, GasStationExplosionProcess, INITIAL_FX_RNG_STATE,
    PendingTreeKnock, UiEndGameKind, UiMovieKind, UiNoticeCardEvent, UiWorldEvents,
};
use super::types::{
    HostLog, InteractiveWorldItem, KeyInputState, SimClock, VIDEO_MODE_BUDGETS, fresh_vehicle_desc,
    write_cstr_bytes,
};

/// Retail restitution (`g_696be0`, initialized from `[CAR] steering_sence = 0.5`).
const RETAIL_RESTITUTION: f32 = 0.5;

/// Retail wheel mount X-axis offset scale (`g_cp702640 = 1.0`).
const AXIS_X: Vec3 = Vec3::new(1.0, 0.0, 0.0);

/// Disjoint host environment owned alongside [`crate::truck_world::TruckWorld`] inside [`super::NativeWorldHost`].
pub struct NativeHostEnv {
    pub vfs: Arc<dyn Vfs>,
    pub scene: NativeSceneAdapter,
    pub resources: WorldResourceTable,
    /// Runtime `PlayerId` binding for `100xxx` resource entries (since bytes `296..300` are zeroed on disk).
    pub res_players: BTreeMap<i32, PlayerId>,
    /// Resource ID -> live `TruckCarId` / `MoverId` maps for `cb2008` teardown and AI lookups.
    pub res_to_car: BTreeMap<i32, TruckCarId>,
    pub res_to_mover: BTreeMap<i32, MoverId>,
    /// Reverse lookup `MoverId -> (resource_id, Option<TruckCarId>)` for `place_world_relink`.
    pub mover_to_res: BTreeMap<MoverId, (i32, Option<TruckCarId>)>,
    /// Reverse lookup `TruckCarId -> body MoverId` for `query_shape_overlap` and `Way_Point`.
    pub car_to_mover: BTreeMap<TruckCarId, MoverId>,
    /// Tracks single-player AI-driven vehicles (`ai_logged_step`, `truck_entity_shells.cpp:150`).
    pub ai_logged_cars: BTreeSet<TruckCarId>,
    /// Row-100 police cruisers (`vkind == 4`, `car_type in groups[1]..groups[2]`).
    pub police_cars: BTreeSet<TruckCarId>,
    /// Row-100 human-driven cars (`is_human == true`), allowed to rehome across modules.
    pub human_cars: BTreeSet<TruckCarId>,
    /// Interactive world items (`rows 1..=4`: mines, spikes, speed radars, race gates).
    pub world_items: BTreeMap<i32, InteractiveWorldItem>,
    /// Police helicopter initial waypoints (`Way_Add` / `g_wayPoints67b2b8`).
    pub way_points: Vec<([f32; 3], Option<VehicleId>)>,
    /// MSVC 15-bit LCG PRNG state (`s * 214013 + 2531011`).
    pub rng_state: u32,
    pub clock: SimClock,
    pub input: KeyInputState,
    pub restitution: f32,
    pub road_level: i32,
    pub video_mode: usize,
    pub traffic_scale: f64,
    /// Retail `TRUCK.INI` `[EFFECTS]` weather/time schedule (`helicopter.cpp:2329-2342`).
    pub start_hour: f64,
    pub start_day_scaled: f64,
    pub day_len: f64,
    pub sun_period: f64,
    pub wave_scale: f64,
    /// Retail `CoreQueue::tick` counter (`core.cpp:449`): `0` on the first `World_Frame`
    /// after `World_Reset` (`due == 1` tasks begin executing on `queue_tick >= 1`).
    pub queue_tick: u64,
    pub next_vid_slot: i32,
    pub last_player_vid: i32,
    pub lightning_flags: u32,
    /// Last `main_view_time` when storm lightning fired (`WeatherLayer::lastTime`, `weather.cpp:1096`).
    pub last_lightning_time: f64,
    /// Latest simulated weather frame output retained for live rendering and audio presentation.
    pub last_weather: Option<crate::weather::WeatherFrameOutput>,
    pub traffic_light_state: Option<i32>,
    /// Retail `gm_6f34d0` (`helicopter.cpp:5178`): tracks whether the player entered an
    /// intersection on green (`1`) vs red (`0`) for `Game_PlayerMessage` `case 29`.
    pub traffic_light_green_passed: i32,
    /// Retail ring-race checkpoint index (`gm_6f33b8`, `-1` initially) and completed laps (`gm_6f33bc`).
    pub race_checkpoint: i32,
    pub race_lap: i32,
    /// Retail `gm_6f33c0` roof/tunnel occlusion flag set by trigger `case 4` / `case 22` for the current frame.
    pub roof_cover_active: bool,
    /// Retail `gm_6f34c8` coastal surf ambience timer (`0.4 s` set by trigger `case 28`, decayed per tick).
    pub coastal_surf_timer: f32,
    /// Mirrored `core.ai_drivers.fine_limit_6f3488` / `fine_speed_6f348c` for direct `AiHost::show_event_banner`.
    pub last_fine_limit: i32,
    pub last_fine_speed: i32,
    pub world_loaded: bool,
    pub paused: bool,
    /// Retail `g_bPlayTrirrMovie` (`Ht2_Global_6f3428`, set by `Game_PlayerMessage`
    /// events `16` (deep-water threshold `pos.z < h`) / `3264` and `Car_555500 > 0.9`).
    pub play_trirr_movie: bool,
    /// Monotonic counter incremented every time `VehicleHost::on_mine_explode` fires.
    pub mine_explosion_count: u64,
    pub game_state: Pl1GameState,
    /// Initial camera module & room captured during `Media_AiEvent(kind=1)`.
    pub pending_init_module: String,
    pub pending_init_room: String,
    /// Pending fader light handles (`FaderList<i32>`).
    pub(super) next_fader_handle: i32,
    pub fader_lights: BTreeMap<i32, HostNodeHandle>,
    pub log: HostLog,
    /// Model cluster budget sizes (`car_type -> [size; 6]`) and scenery collision sizes (`model_idx -> size`).
    pub(super) car_cluster_sizes: Vec<[u32; 6]>,
    pub(super) scenery_cluster_sizes: Vec<u32>,
    pub(crate) car_body_nodes: Vec<Option<openkor_scene::NodeId>>,
    pub(crate) scenery_model_nodes: Vec<Option<openkor_scene::NodeId>>,
    pub(super) catalog_cache: Option<Arc<CatalogAiCache>>,
    /// Active physical `MoverKind::FallingTree` bodies spawned via retail `Object_HandToHook`
    /// -> `TreeBox_CreateHost` (`src/engine/media.cpp:4060`, `src/truck/startup.cpp:1414`).
    pub falling_trees: BTreeMap<MoverId, FallingTreeVisual>,
    pub(super) pending_tree_knocks: Vec<PendingTreeKnock>,
    pub(super) pending_tree_crashes: Vec<([f32; 3], f32)>,
    /// Active gas-station chain-reaction explosion processes (`BlowProcessBenzo` + `BenzoNotify`).
    pub(super) active_gas_explosions: Vec<GasStationExplosionProcess>,
    /// Presentation-isolated LCG PRNG for FX timing/variants (never mutates retail `rng_state`).
    pub(super) fx_rng_state: u32,
    /// Presentation-only UI trigger, notice card, radio, and end-game event queues.
    pub ui_events: UiWorldEvents,
    /// Active multiplayer replication state (`None` in singleplayer; zero SP overhead).
    pub mp_sync: Option<crate::mp_sync::MpWorldSyncState>,
    /// Tracks which VFS directory `AiWorld` was initialized from (`"ENV/"`, `"MENV/"`, `"MTR/"`).
    pub(crate) ai_loaded_subdir: String,
    /// Outgoing `980/*` payloads emitted by `VehicleHost::on_car_net_send` during MP ticks.
    pub(crate) pending_mp_car_net_sends: Vec<Vec<u8>>,
}

impl NativeHostEnv {
    /// Returns the VFS subdirectory currently loaded into `AiWorld` (`"ENV/"`, `"MENV/"`, `"MTR/"`, or `""`).
    #[inline]
    #[must_use]
    pub fn ai_loaded_subdir(&self) -> &str {
        &self.ai_loaded_subdir
    }

    #[must_use]
    pub fn new(vfs: Arc<dyn Vfs>) -> Self {
        Self {
            vfs,
            scene: NativeSceneAdapter::new(),
            resources: WorldResourceTable::with_budget(VIDEO_MODE_BUDGETS[4]),
            res_players: BTreeMap::new(),
            res_to_car: BTreeMap::new(),
            res_to_mover: BTreeMap::new(),
            mover_to_res: BTreeMap::new(),
            car_to_mover: BTreeMap::new(),
            ai_logged_cars: BTreeSet::new(),
            police_cars: BTreeSet::new(),
            human_cars: BTreeSet::new(),
            world_items: BTreeMap::new(),
            way_points: Vec::new(),
            rng_state: 1,
            clock: SimClock::default(),
            input: KeyInputState::default(),
            restitution: RETAIL_RESTITUTION,
            road_level: 4,
            video_mode: 4,
            traffic_scale: 1.0,
            start_hour: 10.0,
            start_day_scaled: 0.15,
            day_len: 0.52,
            sun_period: 0.1,
            wave_scale: 0.6,
            queue_tick: 0,
            next_vid_slot: 0,
            last_player_vid: -1,
            lightning_flags: 1,
            last_lightning_time: 0.0,
            last_weather: None,
            traffic_light_state: Some(0),
            traffic_light_green_passed: 0,
            race_checkpoint: -1,
            race_lap: 0,
            roof_cover_active: false,
            coastal_surf_timer: 0.0,
            last_fine_limit: 0,
            last_fine_speed: 0,
            world_loaded: false,
            paused: false,
            play_trirr_movie: false,
            mine_explosion_count: 0,
            game_state: Pl1GameState::default(),
            pending_init_module: String::new(),
            pending_init_room: String::new(),
            next_fader_handle: 1,
            fader_lights: BTreeMap::new(),
            log: HostLog::default(),
            car_cluster_sizes: vec![[32_768; 6]; CAR_TYPE_SLOTS],
            scenery_cluster_sizes: vec![4_096; CAR_MODEL_SLOTS],
            scenery_model_nodes: vec![None; CAR_MODEL_SLOTS],
            car_body_nodes: vec![None; CAR_TYPE_SLOTS],
            catalog_cache: None,
            falling_trees: BTreeMap::new(),
            pending_tree_knocks: Vec::new(),
            pending_tree_crashes: Vec::new(),
            active_gas_explosions: Vec::new(),
            fx_rng_state: INITIAL_FX_RNG_STATE,
            ui_events: UiWorldEvents::default(),
            mp_sync: None,
            ai_loaded_subdir: String::new(),
            pending_mp_car_net_sends: Vec::new(),
        }
    }

    /// Resizes per-car-type and per-scenery-model lookup vectors to fit loaded catalogs.
    pub(crate) fn sync_catalog_capacity(&mut self, type_count: usize, model_count: usize) {
        let t_cap = type_count.max(CAR_TYPE_SLOTS);
        if self.car_cluster_sizes.len() < t_cap {
            self.car_cluster_sizes.resize(t_cap, [32_768; 6]);
        }
        if self.car_body_nodes.len() < t_cap {
            self.car_body_nodes.resize(t_cap, None);
        }
        let m_cap = model_count.max(CAR_MODEL_SLOTS);
        if self.scenery_cluster_sizes.len() < m_cap {
            self.scenery_cluster_sizes.resize(m_cap, 4_096);
        }
        if self.scenery_model_nodes.len() < m_cap {
            self.scenery_model_nodes.resize(m_cap, None);
        }
    }

    /// Drains queued tree-felling audio events `(world_pos, intensity)` for the live presenter.
    pub fn drain_tree_crashes(&mut self) -> Vec<([f32; 3], f32)> {
        std::mem::take(&mut self.pending_tree_crashes)
    }

    /// Cross-OS retail 15-bit MSVC LCG PRNG (`Ht2_Rand`, `src/common/king.h:187-196`).
    #[inline]
    pub fn next_rng_i32(&mut self) -> i32 {
        self.rng_state = self.rng_state.wrapping_mul(214_013).wrapping_add(2_531_011);
        ((self.rng_state >> 16) & 0x7FFF) as i32
    }

    /// Returns the `COMMON/TRUCKS.B3D` template root [`openkor_scene::NodeId`] for `car_type`, if loaded.
    #[must_use]
    pub fn car_body_node(&self, car_type: i32) -> Option<openkor_scene::NodeId> {
        usize::try_from(car_type)
            .ok()
            .and_then(|idx| self.car_body_nodes.get(idx).copied().flatten())
    }

    /// Reads an unloaded resource entry `(module_name, raw_bytes)` (`Resources_Get`).
    #[must_use]
    pub fn read_res_entry(&self, resource_id: i32) -> Option<(String, Vec<u8>)> {
        let e = self.resources.get(resource_id)?;
        Some((e.module_name.clone().unwrap_or_default(), e.data.clone()))
    }

    /// Evaluates retail `Way_Point(index)` (`helicopter.cpp:466-487`): reads live helicopter
    /// instance world coordinates if active, else decodes `PlacedObjRes160::mat[9..12]`.
    #[must_use]
    pub fn live_way_point(&self, index: usize) -> Option<([f32; 3], Option<VehicleId>)> {
        let &(fallback_pos, fallback_vid) = self.way_points.get(index)?;
        let rid = 300_000 + index as i32;
        if let Some(&car) = self.res_to_car.get(&rid)
            && let Some(&mover) = self.car_to_mover.get(&car)
            && let Some(inst) = self.scene.mover_instance_node(mover)
        {
            let m = self.scene.node_world_matrix(inst);
            return Some(([m.m[9], m.m[10], m.m[11]], VehicleId::from_raw(rid)));
        }
        if let Some(e) = self.resources.get(rid)
            && e.data.len() >= PlacedObjRes160::WIRE_SIZE
            && let Ok(desc) = PlacedObjRes160::decode_exact(&e.data[..PlacedObjRes160::WIRE_SIZE])
        {
            return Some((
                [desc.mat[9], desc.mat[10], desc.mat[11]],
                VehicleId::from_raw(rid),
            ));
        }
        Some((fallback_pos, fallback_vid))
    }

    /// Rebinds a resource entry to `module_name` matching retail `Resources_AddRecord`
    /// (`src/engine/framework.cpp:2052-2080`): skips auto-charging when `(flags & 1) != 0`,
    /// and unloads active entries moved into a `Parked` module when `unload_if_parked` is set.
    fn rebind_resource_record(
        &mut self,
        core: &mut TruckCore,
        ai: &mut AiWorld,
        id: i32,
        module_name: &str,
        unload_if_parked: bool,
    ) {
        let Ok(target_state) = self.resources.bind_module(id, module_name) else {
            return;
        };
        let Some((flags, status)) = self.resources.get(id).map(|e| (e.flags, e.status)) else {
            return;
        };
        match target_state {
            ModuleResState::ActiveInScene => {
                if (flags & 1) == 0 && status != crate::resource_table::ResourceStatus::Active {
                    self.charge_resource_entry(core, ai, id);
                }
            }
            ModuleResState::Parked => {
                if status == crate::resource_table::ResourceStatus::Active && unload_if_parked {
                    self.unload_resource_entry(core, ai, id);
                }
            }
        }
    }

    /// Allocates the first unused resource ID starting at `base` within `[row*1000 .. row*1000+500)`.
    pub(crate) fn alloc_free_res_id(&self, base: i32) -> i32 {
        let row = base / 1000;
        let mut slot = base % 1000;
        for _ in 0..500 {
            let cand = row * 1000 + slot;
            if self.resources.get(cand).is_none() {
                return cand;
            }
            slot = (slot + 1) % 500;
        }
        base
    }

    pub(crate) fn car_cluster_size(&self, grp: i32, sub: i32) -> u32 {
        let g = usize::try_from(grp).unwrap_or(0);
        let s = usize::try_from(sub).unwrap_or(0).min(5);
        self.car_cluster_sizes.get(g).map_or(32_768, |arr| arr[s])
    }

    fn scenery_cluster_size(&self, model_idx: i32) -> u32 {
        usize::try_from(model_idx)
            .ok()
            .and_then(|i| self.scenery_cluster_sizes.get(i).copied())
            .unwrap_or(4_096)
    }

    /// Retail `Screen_5692e0(id)`: returns `i4` of resource entry `id` (or `0` if absent).
    #[must_use]
    pub fn screen_5692e0(&self, id: i32) -> i32 {
        if let Some(item) = self.world_items.get(&id) {
            return item.state;
        }
        self.resources
            .get(id)
            .and_then(|e| {
                if e.data.len() >= 8 {
                    Some(i32::from_le_bytes([
                        e.data[4], e.data[5], e.data[6], e.data[7],
                    ]))
                } else {
                    None
                }
            })
            .unwrap_or(0)
    }

    /// Retail `Screen_56f210(id)`: returns live `lit_mask` (`i416`) of item `id`, or `-1` if not live.
    #[must_use]
    pub fn screen_56f210(&self, id: i32) -> i32 {
        self.world_items.get(&id).map_or(-1, |it| it.lit_mask)
    }

    /// Presentation-isolated deterministic `[0, 1)` PRNG for gas-station FX jitter/variants.
    pub(super) fn next_fx_rand01(&mut self) -> f32 {
        self.fx_rng_state = self
            .fx_rng_state
            .wrapping_mul(214_013)
            .wrapping_add(2_531_011);
        f32::from(((self.fx_rng_state >> 16) & 0x7FFF) as u16) / 32_767.0
    }

    /// Resolves a road mine's world-space blast position before detaching its collision instance.
    pub(crate) fn mine_explode_world_pos(
        &self,
        mine_id: i32,
        item_node: HostNodeHandle,
    ) -> Option<Vec3> {
        self.scene.mine_world_position(mine_id).or_else(|| {
            if item_node.is_null() {
                return None;
            }
            let m = self.scene.node_world_matrix(item_node);
            let p = Vec3::new(m.m[9], m.m[10], m.m[11]);
            (p.x.is_finite() && p.y.is_finite() && p.z.is_finite()).then_some(p)
        })
    }

    /// Retail `Screen_569150` / `569310` / `569410`: updates state/lit_mask on row 1..4 entry.
    pub(crate) fn update_hazard_entry_state(
        &mut self,
        id: i32,
        value: i32,
        is_gate_reset: bool,
        broadcast: bool,
    ) {
        if let Some(entry) = self.resources.get_mut(id)
            && entry.data.len() >= 8
        {
            entry.data[4..8].copy_from_slice(&value.to_le_bytes());
        }
        let kind = if let Some(item) = self.world_items.get_mut(&id) {
            if is_gate_reset {
                item.lit_mask = value;
            } else {
                item.state = value;
            }
            Some(item.kind)
        } else {
            None
        };
        self.sync_hazard_node_state(id);
        if broadcast {
            let row = kind.unwrap_or(id / 1000);
            self.mp_broadcast_hazard_state(row, id, value);
        }
    }

    /// Synchronizes a static map road hazard (`anmobj0001..0004*`) scene `Instance` node's
    /// visibility, per-instance mine collision tag, and shared-prototype switch overrides
    /// (`Hel_RotorFrames` / `Hel_573590` / `Hel_573960` / `Hel_5739b0` parity).
    pub(super) fn sync_hazard_node_state(&mut self, id: i32) {
        let Some((kind, state, lit_mask, mut node, item_name)) =
            self.world_items.get(&id).map(|it| {
                (
                    it.kind,
                    it.state,
                    it.lit_mask,
                    it.node,
                    it.item_name.clone(),
                )
            })
        else {
            return;
        };
        if node.is_null() && !item_name.is_empty() {
            node = self.scene.find_node(HostNodeHandle::NULL, &item_name);
            if let Some(it) = self.world_items.get_mut(&id) {
                it.node = node;
            }
        }
        let Some(nid) = NativeSceneAdapter::decode_node(node) else {
            return;
        };
        match kind {
            1 => {
                // Static mine: visible and collidable ONLY when armed (`state == 1`).
                let armed = state == 1;
                let _ = self.scene.graph.set_node_hidden(nid, !armed);
                if armed {
                    self.scene.bind_static_mine_node(node, id);
                } else {
                    self.scene.detach_mine_instance(id);
                }
            }
            2 => {
                // Static police spike strip: visible ONLY when deployed (`state != 0`).
                let _ = self.scene.graph.set_node_hidden(nid, state == 0);
            }
            3 => {
                // Speed radar (`anmobj0003xxx`): `state < 0` means knocked over (`flags40 |= 1`).
                let knocked = state < 0;
                let _ = self.scene.graph.set_node_hidden(nid, knocked);
                if let Some(radar_key) = self.scene.graph.find_by_name("RadarKey") {
                    self.scene.graph.set_instance_switch_overrides(
                        nid,
                        vec![(radar_key, i32::from(state > 0))],
                    );
                }
            }
            4 => {
                // Gas station (`anmobj0004xxx` -> `COMMON/COMMON.B3D` `AnmObj0004`):
                // Retail `Hel_RotorFrames` (`src/truck/helicopter.cpp:1473-1491`) switches:
                // - `BenzoKey`: 0 (intact refuel + pump colliders) vs 1 (any pump destroyed)
                // - `Benzo0Key`/`Benzo1Key`/`Benzo2Key`: 0 (`kolon_n`/`kolon_f`) vs 1 (`kolon_v` stump)
                let _ = self.scene.graph.set_node_hidden(nid, false);
                let mut overrides = Vec::with_capacity(4);
                let any_hit = i32::from((lit_mask & 0x3F) != 0);
                if let Some(k) = self.scene.graph.find_by_name("BenzoKey") {
                    overrides.push((k, any_hit));
                }
                for (slot, name) in [(0, "Benzo0Key"), (1, "Benzo1Key"), (2, "Benzo2Key")] {
                    if let Some(k) = self.scene.graph.find_by_name(name) {
                        let destroyed = i32::from((lit_mask & (3 << (slot * 2))) != 0);
                        overrides.push((k, destroyed));
                    }
                }
                self.scene
                    .graph
                    .set_instance_switch_overrides(nid, overrides);
            }
            _ => {}
        }
    }

    /// Reads live `lit_mask` from `world_items` or falls back to `resources[res_id].data[4..8]`
    /// if the map module unloaded mid-explosion.
    fn gas_station_lit_mask(&self, res_id: i32) -> i32 {
        if let Some(it) = self.world_items.get(&res_id) {
            return it.lit_mask;
        }
        if let Some(entry) = self.resources.get(res_id)
            && entry.data.len() >= 8
        {
            return i32::from_le_bytes([
                entry.data[4],
                entry.data[5],
                entry.data[6],
                entry.data[7],
            ]);
        }
        0
    }

    /// Retail `Copter_SetSideState` (`src/truck/helicopter.cpp:1573-1587`):
    /// `phase == 0` sets `1 << (pump * 2)` (`0b01` burning); `phase == 1` sets `2 << (pump * 2)` (`0b11` burned out).
    fn set_gas_pump_state(&mut self, res_id: i32, pump_id: i32, phase: i32) {
        let side = pump_id.clamp(0, 2);
        let bit = match phase {
            0 => 1i32 << (side * 2),
            1 => 2i32 << (side * 2),
            _ => return,
        };
        let new_mask = self.gas_station_lit_mask(res_id) | bit;
        self.update_hazard_entry_state(res_id, new_mask, true, true);
    }

    /// Advances active gas-station `BlowProcessBenzo` + `BenzoNotify` chain reactions by `dt`.
    pub(crate) fn step_gas_station_explosions(&mut self, dt: f32) {
        if self.active_gas_explosions.is_empty() || dt <= 0.0 {
            return;
        }
        const PUMP_OFFSETS: [Vec3; 3] = [
            Vec3::new(-9.0, 1.0, 1.0),
            Vec3::new(0.0, 1.0, 1.0),
            Vec3::new(8.0, 1.0, 1.0),
        ];
        const MN_BLOW3_DURATION: f32 = 2.0;

        let mut processes = std::mem::take(&mut self.active_gas_explosions);
        let mut to_mark_burning: Vec<(i32, i32)> = Vec::new();
        let mut to_mark_burned_out: Vec<(i32, i32)> = Vec::new();

        for proc in &mut processes {
            proc.elapsed += dt;
            let m = &proc.station_mat;
            let up = Vec3::new(m.m[6], m.m[7], m.m[8]).normalized();
            let station_loaded = self.world_items.contains_key(&proc.res_id);

            for stage in &mut proc.pumps {
                let idx = stage.pump_id.clamp(0, 2) as usize;
                let local_pos = PUMP_OFFSETS[idx];

                if !stage.detonated && proc.elapsed >= stage.detonate_time {
                    stage.detonated = true;
                    let already_blown =
                        (self.gas_station_lit_mask(proc.res_id) & (3 << (idx * 2))) != 0;
                    if !already_blown {
                        let sound_variant = if self.next_fx_rand01() < 0.5 { 2 } else { 3 };
                        if station_loaded {
                            let world_pos = local_pos.transform_point(m);
                            self.ui_events
                                .push_gas_pump_explosion(GasPumpExplosionVisualEvent {
                                    pos: world_pos,
                                    up,
                                    sound_variant,
                                });
                        }
                        stage.mark_burning_ticks = Some(3);
                    } else {
                        stage.fire_spawned = true;
                    }
                }

                if let Some(ticks) = stage.mark_burning_ticks.as_mut() {
                    if *ticks <= 1 {
                        stage.mark_burning_ticks = None;
                        to_mark_burning.push((proc.res_id, stage.pump_id));
                    } else {
                        *ticks -= 1;
                    }
                }

                if stage.detonated
                    && !stage.fire_spawned
                    && proc.elapsed >= stage.detonate_time + MN_BLOW3_DURATION
                {
                    stage.fire_spawned = true;
                    // Retail `SmokeBurst_Destroy` (`src/truck/effects.cpp:5377-5419`):
                    // spawns 2 lingering `mnFire` columns (`60..90 s` with sparks + `30..45 s` without)
                    // at `m * (local_pos - (0,0,1))` and schedules `BenzoNotify` for `max(h1, h2)`.
                    let h1 = 60.0 + self.next_fx_rand01() * 30.0;
                    let h2 = 30.0 + self.next_fx_rand01() * 15.0;
                    if station_loaded {
                        let fire_origin = Vec3::new(local_pos.x, local_pos.y, local_pos.z - 1.0)
                            .transform_point(m);
                        self.ui_events
                            .push_gas_pump_fire(GasPumpFireColumnVisualEvent {
                                pos: fire_origin,
                                up,
                                duration: h1,
                                with_sparks: true,
                            });
                        self.ui_events
                            .push_gas_pump_fire(GasPumpFireColumnVisualEvent {
                                pos: fire_origin,
                                up,
                                duration: h2,
                                with_sparks: false,
                            });
                    }
                    stage.notify_remaining = Some(h1.max(h2));
                }

                if let Some(rem) = stage.notify_remaining.as_mut() {
                    *rem -= dt;
                    if *rem <= 0.0 {
                        stage.notify_remaining = None;
                        to_mark_burned_out.push((proc.res_id, stage.pump_id));
                    }
                }
            }
        }

        processes.retain(|proc| {
            proc.pumps.iter().any(|s| {
                !s.detonated
                    || s.mark_burning_ticks.is_some()
                    || !s.fire_spawned
                    || s.notify_remaining.is_some()
            })
        });
        self.active_gas_explosions = processes;

        for (res_id, pump_id) in to_mark_burning {
            self.set_gas_pump_state(res_id, pump_id, 0);
        }
        for (res_id, pump_id) in to_mark_burned_out {
            self.set_gas_pump_state(res_id, pump_id, 1);
        }
    }

    /// Retail `AnmObj_OnLoad` (`src/truck/helicopter.cpp:5694-5790`): scans a newly mounted map
    /// cluster for static road hazard instances (`anmobj` + 7 digits, `kind == 0`, `sub in 1..=4`:
    /// mines, spikes, radars, race gates), registers missing resource entries with `extra = 0`,
    /// and hides inactive mines/spikes so `MineKey`/`PinKey` default slot 1 never renders or
    /// detonates on unarmed road hazards.
    fn register_module_anm_objects(&mut self, module_name: &str) {
        let Some(cid) = self.scene.map_cluster_id(module_name) else {
            return;
        };
        struct AnmObjFound {
            nid: openkor_scene::NodeId,
            id: i32,
            kind: i32,
            sub: i32,
            room_name: String,
            item_name: String,
            xform_node: Option<openkor_scene::NodeId>,
            target_name: Option<String>,
        }
        let found: Vec<AnmObjFound> = self
            .scene
            .graph
            .nodes()
            .iter()
            .filter_map(|n| {
                if !n.alive || n.cluster != cid {
                    return None;
                }
                let (xform_node, target_node, target_ref) = match &n.kind {
                    openkor_scene::SceneNodeKind::Instance {
                        transform_node,
                        target_node,
                        target_ref,
                        ..
                    } => (*transform_node, *target_node, target_ref.as_str()),
                    _ => return None,
                };
                let bytes = n.name.as_bytes();
                if bytes.len() < 13
                    || !bytes[..6].eq_ignore_ascii_case(b"anmobj")
                    || !bytes[6..13].iter().all(u8::is_ascii_digit)
                {
                    return None;
                }
                let id: i32 = n.name[6..13].parse().ok()?;
                let kind = id / 100_000;
                let sub = (id / 1000) % 100;
                if kind == 0 {
                    if !(1..=4).contains(&sub) {
                        return None;
                    }
                } else if kind != 2 || !(1..=99).contains(&sub) {
                    return None;
                }
                let root = self.scene.graph.node_root(n.id);
                let room_name = self
                    .scene
                    .graph
                    .node(root)
                    .map(|rn| rn.name.clone())
                    .unwrap_or_default();
                let target_name = target_node
                    .and_then(|tn| self.scene.graph.node(tn))
                    .map(|tn| tn.name.clone())
                    .or_else(|| (!target_ref.is_empty()).then(|| target_ref.to_owned()));
                Some(AnmObjFound {
                    nid: n.id,
                    id,
                    kind,
                    sub,
                    room_name,
                    item_name: n.name.clone(),
                    xform_node,
                    target_name,
                })
            })
            .collect();

        for AnmObjFound {
            nid,
            id,
            kind,
            sub,
            room_name,
            item_name,
            xform_node,
            target_name,
        } in found
        {
            if kind == 2 {
                // Retail `AnmObj_OnLoad` (`helicopter.cpp:5712-5746`): register `anmobj0201..0209`
                // (`etrashboxes.sch` crates/barrels/containers) as sleeping `SceneryCarRes156` entries
                // under row `id / 1000` (`201..209`) and hide the static B3D template instance.
                let _ = self.scene.graph.set_node_hidden(nid, true);
                if let Some(mp) = self.mp_sync.as_ref() {
                    let pc = i32::from(mp.config.players_count.max(1));
                    let my_idx = i32::from(mp.config.local_player_index);
                    if (id % 1000) % pc != my_idx {
                        continue;
                    }
                }
                let row = (id / 1000) as usize;
                let _ = self.resources.ensure_row(row);
                if self.resources.get(id).is_none()
                    && let Some(model_name) = target_name
                {
                    let world_mat = xform_node
                        .map(|xn| openkor_scene::node_world_matrix(&self.scene.graph, xn).0)
                        .unwrap_or(Mat3x4::IDENTITY);
                    let _ = self.resources.create_entry(id, module_name);
                    let mut d = SceneryCarRes156 {
                        car_type_num: sub,
                        sub_id: id % 1000,
                        vel: [0.0; 3],
                        ang_vel: [0.0; 3],
                        mat: world_mat.m,
                        room_name: [0; 32],
                        model_name: [0; 32],
                        ..SceneryCarRes156::default()
                    };
                    write_cstr_bytes(&mut d.room_name, &room_name);
                    write_cstr_bytes(&mut d.model_name, &model_name);
                    let _ = self.resources.set_data(id, module_name, d.to_bytes());
                }
                continue;
            }
            if sub == 1 || sub == 2 {
                let _ = self.scene.graph.set_node_hidden(nid, true);
            }
            let _ = self.resources.ensure_row(sub as usize);
            if self.resources.get(id).is_none() {
                let _ = self.resources.create_entry(id, module_name);
                let encoded = if sub == 3 {
                    let mut d = CopterItemRes72 {
                        id,
                        is_local_or_net: 1,
                        ..CopterItemRes72::default()
                    };
                    write_cstr_bytes(&mut d.mod_name, &room_name);
                    write_cstr_bytes(&mut d.item_name, &item_name);
                    d.to_bytes()
                } else {
                    let mut d = CopterItemRes76 {
                        id,
                        extra: 0,
                        is_local_or_net: 1,
                        ..CopterItemRes76::default()
                    };
                    write_cstr_bytes(&mut d.mod_name, &room_name);
                    write_cstr_bytes(&mut d.item_name, &item_name);
                    d.to_bytes()
                };
                let _ = self.resources.set_data(id, module_name, encoded);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Two-phase Resource Table Charge / Unload / Module Activation
    // -----------------------------------------------------------------------

    pub(crate) fn charge_resource_entry(
        &mut self,
        core: &mut TruckCore,
        ai: &mut AiWorld,
        id: i32,
    ) {
        let Ok((outcome, size)) = self.resources.begin_charge_entry(id) else {
            return;
        };
        match outcome {
            ChargeOutcome::Skipped => {}
            ChargeOutcome::InsufficientBudget => {
                self.game_create_object(core, ai, id, false);
            }
            ChargeOutcome::Charged => {
                self.game_create_object(core, ai, id, true);
                self.resources.finish_charge_entry(size);
            }
        }
    }

    pub(crate) fn unload_resource_entry(
        &mut self,
        core: &mut TruckCore,
        ai: &mut AiWorld,
        id: i32,
    ) {
        let Ok(Some(size)) = self.resources.begin_unload_entry(id) else {
            return;
        };
        self.mission_obj_event(core, ai, id);
        self.resources.finish_unload_entry(size);
    }

    fn activate_module_resources(
        &mut self,
        core: &mut TruckCore,
        ai: &mut AiWorld,
        module_name: &str,
    ) {
        if self.resources.module_state(module_name) != Some(ModuleResState::Parked) {
            return;
        }
        self.resources
            .set_module_state(module_name, ModuleResState::ActiveInScene);
        for slot_idx in 0..MAX_MODULE_ITEMS {
            let Some(id) = self.resources.module_slot_id(module_name, slot_idx) else {
                continue;
            };
            if self.resources.get(id).is_none_or(|e| (e.flags & 1) != 0) {
                continue;
            }
            self.charge_resource_entry(core, ai, id);
        }
    }

    pub(crate) fn deactivate_module_resources(
        &mut self,
        core: &mut TruckCore,
        ai: &mut AiWorld,
        module_name: &str,
        skip_ids: &[i32],
    ) {
        if self.resources.module_state(module_name) != Some(ModuleResState::ActiveInScene) {
            return;
        }
        for slot_idx in 0..MAX_MODULE_ITEMS {
            let Some(id) = self.resources.module_slot_id(module_name, slot_idx) else {
                continue;
            };
            if skip_ids.contains(&id) {
                continue;
            }
            if self.resources.get(id).is_some() {
                self.unload_resource_entry(core, ai, id);
            }
        }
        self.resources
            .set_module_state(module_name, ModuleResState::Parked);
    }

    pub(crate) fn apply_stream_plan(
        &mut self,
        core: &mut TruckCore,
        ai: &mut AiWorld,
        plan: &RoomStreamPlan,
    ) {
        for unmounted in &plan.unmounted_modules {
            self.deactivate_module_resources(core, ai, unmounted, &[]);
        }
        if !plan.unmounted_modules.is_empty() && !self.falling_trees.is_empty() {
            let dead: Vec<MoverId> = self
                .falling_trees
                .iter()
                .filter_map(|(&mid, ft)| {
                    (!self.scene.graph.node(ft.tree_node).is_some_and(|n| n.alive)).then_some(mid)
                })
                .collect();
            for mid in dead {
                self.falling_trees.remove(&mid);
                let _ = core.destroy_mover(mid);
                self.scene.destroy_mover_node(mid);
            }
        }
        if let Some(ref mounted) = plan.mounted_module {
            self.resources.ensure_module(mounted);
            self.register_module_anm_objects(mounted);
            // Retail `Fw_LoadRoom` (`framework.cpp:1573`) -> `Copter_OnModuleLoad`
            // (`helicopter.cpp:4217`) calls `Ai_OnModuleLoadX(module)` before activating
            // module resources (advancing `world_rng` for `PeopleSwitch` when `road_level >= 3`).
            let deferred = {
                let mut ai_host = BorrowedNativeAiHost::new(core, self);
                ai.on_module_load_x(mounted, &mut ai_host);
                ai_host.deferred
            };
            self.flush_deferred_ai(core, ai, deferred);
            self.activate_module_resources(core, ai, mounted);
            // Retail `Game_Frame` zone refresh (`world_objects.cpp:4434-4450`) + `skyIdx76` (`fog_flag`):
            let z = self.scene.camera_module.as_str();
            if z.eq_ignore_ascii_case("aa") || z.eq_ignore_ascii_case("tr") {
                core.weather.mix.set_zone_mix(5, 0.0);
                core.weather.set_active_fog_flag(1);
            } else if z.eq_ignore_ascii_case("db") {
                core.weather.mix.set_zone_mix(6, 0.0);
                core.weather.set_active_fog_flag(1);
            } else if z.eq_ignore_ascii_case("da") || z.eq_ignore_ascii_case("ab") {
                core.weather.mix.set_zone_mix(7, 0.0);
                core.weather.set_active_fog_flag(0);
            } else {
                core.weather.mix.set_zone_mix(0, 1.0);
                core.weather.set_active_fog_flag(0);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Retail cb2004 (`Copter_LoadHook` -> `TrashBox_LoadHook` -> `Game_CreateObject`)
    // -----------------------------------------------------------------------

    pub(super) fn game_create_object(
        &mut self,
        core: &mut TruckCore,
        ai: &mut AiWorld,
        id: i32,
        create_flag: bool,
    ) {
        let row = id / 1000;
        let slot = id % 1000;
        let Some(data) = self.resources.get(id).map(|e| e.data.clone()) else {
            return;
        };

        // Row 300: Police helicopter (`Copter_LoadHook`, `startup.cpp:1080`)
        if row == 300 {
            if !create_flag || data.len() < PlacedObjRes160::WIRE_SIZE {
                return;
            }
            let Ok(desc) = PlacedObjRes160::decode_exact(&data[..PlacedObjRes160::WIRE_SIZE])
            else {
                return;
            };
            if !check_object_still(desc.vel, desc.ang_vel) {
                return;
            }
            let room_name = cstr_bytes(&desc.room_name);
            let room = self.scene.find_node(HostNodeHandle::NULL, &room_name);
            if room.is_null() {
                return;
            }
            let mat = Mat3x4 { m: desc.mat };
            let copter_id = core.copters.create(room, mat, desc.param92, ai, self);
            if core.copter_has_failed(copter_id) {
                core.copters.destroy(copter_id);
                return;
            }
            let car_type = desc.type_idx;
            let obj_name = cstr_bytes(&desc.obj_name);
            let body_node = (!obj_name.is_empty())
                .then(|| self.scene.graph.find_by_name(&obj_name))
                .flatten()
                .or_else(|| self.scene.graph.find_by_name("k50"))
                .or_else(|| {
                    self.car_body_nodes
                        .get(usize::try_from(car_type).unwrap_or(0))
                        .copied()
                        .flatten()
                });
            let radius = body_node
                .and_then(|nid| self.scene.graph.node(nid))
                .map(|n| n.sphere.radius)
                .filter(|&r| r > 0.0)
                .unwrap_or_else(|| {
                    core.vehicles
                        .car_models
                        .get(usize::try_from(car_type).unwrap_or(0))
                        .map_or(2.5, |m| m.body_node_radius.max(1.0))
                });
            let mover_params = SpawnMoverParams {
                kind: MoverKind::VehicleBody,
                host_node: HostNodeHandle::NULL,
                room,
                parent_mat: mat,
                local_mat: mat,
                scale: radius,
                net_id: 0,
                resource_id: id,
                preallocated_object_id: None,
                node_name: format!("copter_{slot}"),
                resource_cluster_name: String::new(),
            };
            let mover = core.spawn_mover(&mover_params, self);
            let node = self.scene.spawn_mover_node(
                mover,
                format!("copter_{slot}"),
                body_node,
                room,
                mat,
                radius,
            );
            if let Some(m) = core.fleet.get_mut(mover) {
                m.item.host_node = node;
                m.item.model_node =
                    body_node.map_or(HostNodeHandle::NULL, NativeSceneAdapter::encode_node);
                m.item.owner_node = self.scene.node_owner(room);
                m.item.vel = desc.vel;
                m.item.world_spin = desc.ang_vel;
            }
            let car = core.vehicles.spawn_vehicle(SpawnVehicleParams {
                kind: VehicleKind::Standard,
                cab_dispatch: CabDispatchKind::PhysicsOnly,
                body: mover,
                cab: None,
                car_type,
                resource_id: id,
            });
            core.vehicles.configure_vehicle_from_model(
                car,
                car_type,
                0,
                true,
                &mut core.cabs,
                &core.catalog,
                self,
            );
            core.vehicles.car_reset_geometry(
                car,
                &mut core.fleet,
                &mut core.cabs,
                &core.catalog,
                &core.startup,
                self,
            );
            if let Some(v) = core.vehicles.get_mut(car) {
                v.copter = Some(copter_id);
                v.copter_res_id_20948 = slot;
                v.in_mode_10924 = 5;
                v.i9548 = 5;
                v.sync_room = room;
                v.sync.mat_20640 = mat;
                v.sync_flags_20900 &= 0xFFFF_FE7F;
                v.lamp_flicker_phase_20456 = [0.0; 4];
            }
            if let Some(b) = core.fleet.get_mut(mover) {
                b.item.flags_1196 |= 0x100;
            }
            if let Some(bn) = body_node {
                core.copter_find_lights(copter_id, NativeSceneAdapter::encode_node(bn), self);
            }
            core.copter_set_car_body(copter_id, Some(mover));
            core.copter_reset_kinematics(copter_id);
            core.copter_set_vel(copter_id, Vec3::new(desc.vel[0], desc.vel[1], desc.vel[2]));
            core.copter_set_ang_vel(
                copter_id,
                Vec3::new(desc.ang_vel[0], desc.ang_vel[1], desc.ang_vel[2]),
            );
            core.copter_clear_axes(copter_id);
            core.copter_command(copter_id, desc.kind, desc.field12, self);

            self.res_to_car.insert(id, car);
            self.car_to_mover.insert(car, mover);
            self.mover_to_res.insert(mover, (id, Some(car)));
            if let Some(e) = self.resources.get_mut(id) {
                e.live_handle = car.to_u64();
            }
            return;
        }

        // Rows 200..=299: Scenery / Parked Cars / TrashBoxes (`TrashBox_LoadHook`, `startup.cpp:1149`)
        if (200..=299).contains(&row) {
            if !create_flag || data.len() < SceneryCarRes156::WIRE_SIZE {
                return;
            }
            let Ok(desc) = SceneryCarRes156::decode_exact(&data[..SceneryCarRes156::WIRE_SIZE])
            else {
                return;
            };
            if !check_object_still(desc.vel, desc.ang_vel) {
                return;
            }
            let model_idx_raw = core.catalog.models.type_from_number(desc.car_type_num);
            if model_idx_raw < 0 {
                return;
            }
            let model_idx = model_idx_raw as usize;
            let room_name = cstr_bytes(&desc.room_name);
            let room = self.scene.find_node(HostNodeHandle::NULL, &room_name);
            if room.is_null() {
                return;
            }
            let model_name = cstr_bytes(&desc.model_name);
            // Retail `TrashBox_LoadHook` (`startup.cpp:1163`) -> `Scenery_CreateTrashItem`
            // (`vehicle_seam.cpp:1377`): resolve the visual model node from `desc.model_name`
            // (e.g. `PBmwM5`, whose B3D `NamedGroup::target_node` delegates collision to
            // `hit_PBmwM5`); never substitute `hit_*` as the instance target or parked cars
            // become invisible collision hulls.
            let model_node = NativeSceneAdapter::decode_node(
                self.scene.find_node(HostNodeHandle::NULL, &model_name),
            )
            .or_else(|| self.scenery_model_nodes.get(model_idx).copied().flatten());
            // Retail `Scenery_CreateTrashItem` (`vehicle_seam.cpp:1373-1396`) + `truck_world_fleet.rs:607-631`:
            // `Car (0) -> TrashBox`, `Bus (1) -> SceneryEvent`, `Truck (2) -> FallingTree`;
            // `parent_mat = base_mat * raw_mat` and `local_mat = raw_mat` so `mat692 = base_mat`
            // and `mat740 = inv(base_mat)` keep containers (e.g. SuperCargo `AnmObj0231`, `z = -1.25`)
            // grounded at terrain height rather than sunk by `base_mat`.
            let raw_mat = Mat3x4 { m: desc.mat };
            let placed_mat = core
                .catalog
                .models
                .records
                .get(model_idx)
                .map_or(raw_mat, |m| (Mat3x4 { m: m.base_mat }).mul_mat(&raw_mat));
            let trash_kind = core.catalog.models.classify_trash_kind(model_idx_raw);
            let kind = match trash_kind {
                TrashBoxKind::Car => MoverKind::TrashBox,
                TrashBoxKind::Bus => MoverKind::SceneryEvent,
                TrashBoxKind::Truck | TrashBoxKind::None => MoverKind::FallingTree,
            };
            let radius = core
                .catalog
                .models
                .records
                .get(model_idx)
                .map_or(1.5, |m| m.inner_radius.max(0.5));
            let scale = core
                .catalog
                .models
                .records
                .get(model_idx)
                .map_or(radius, |m| m.model_param());
            let mover_params = SpawnMoverParams {
                kind,
                host_node: HostNodeHandle::NULL,
                room,
                parent_mat: placed_mat,
                local_mat: raw_mat,
                scale,
                net_id: 0,
                resource_id: id,
                preallocated_object_id: None,
                node_name: format!("scenery_{id}"),
                resource_cluster_name: String::new(),
            };
            let mover = core.spawn_mover(&mover_params, self);
            let node = self.scene.spawn_mover_node(
                mover,
                format!("scenery_{id}"),
                model_node,
                room,
                placed_mat,
                radius,
            );
            if let Some(m) = core.fleet.get_mut(mover) {
                m.item.host_node = node;
            }
            if let Some(mid) = ModelId::from_catalog(model_idx_raw) {
                if kind == MoverKind::SceneryEvent {
                    core.fleet.car_set_model(mover, mid, 0, &core.catalog, self);
                } else {
                    let _ = core.parked_setup(mover, mid, 0, self);
                }
            }
            // Apply saved velocity/spin AFTER `car_set_model`/`parked_setup` (which zero them),
            // matching retail `TrashBox_LoadHook` (`src/truck/startup.cpp:1184-1185`).
            if let Some(m) = core.fleet.get_mut(mover) {
                m.item.vel = desc.vel;
                m.item.world_spin = desc.ang_vel;
            }
            self.res_to_mover.insert(id, mover);
            self.mover_to_res.insert(mover, (id, None));
            if self.mp_sync.is_some() {
                let net_id = crate::mp_sync::compute_vr_net_id(id);
                let cmd_id = crate::mp_sync::net_command_id(net_id);
                if let Some(m) = core.fleet.get_mut(mover) {
                    m.item.net_id_1188 = cmd_id;
                    if id == crate::mp_sync::TRUCKBALL_BALL_VR_ID {
                        m.item.state_1200 = 1;
                    }
                }
                if let Some(mp) = self.mp_sync.as_mut() {
                    if id == crate::mp_sync::TRUCKBALL_BALL_VR_ID {
                        let mut spawn_pose = placed_mat;
                        spawn_pose.m[11] += 10.0;
                        mp.truckball.ball_mover = Some(mover);
                        mp.truckball.ball_net_id = net_id;
                        mp.truckball.ball_spawn_pose = spawn_pose;
                        mp.truckball.ball_spawn_room = room_name.clone();
                    }
                    mp.hosted_items.insert(
                        net_id,
                        crate::mp_sync::HostedNetKind::Ball { mover, vr_id: id },
                    );
                }
                let module_name_str = self
                    .resources
                    .get(id)
                    .and_then(|e| e.module_name.as_deref())
                    .unwrap_or("tb")
                    .to_owned();
                self.mp_broadcast_item_birth(
                    net_id,
                    id,
                    &module_name_str,
                    &room_name,
                    &model_name,
                    placed_mat,
                    radius,
                    0,
                    None,
                );
            }
            if let Some(e) = self.resources.get_mut(id) {
                e.live_handle = mover.to_u64();
            }
            return;
        }

        // Rows 100 & 101: Vehicles & Semitrailers (`Game_CreateObject`, `helicopter.cpp:2492-2588`)
        if row == 100 || row == 101 {
            if data.len() < VehicleResDesc300::WIRE_SIZE {
                return;
            }
            let Ok(desc) = VehicleResDesc300::decode_exact(&data[..VehicleResDesc300::WIRE_SIZE])
            else {
                return;
            };
            let bound_player = if row == 100 {
                self.res_players.get(&id).copied()
            } else {
                None
            };
            if !create_flag {
                if let Some(pid) = bound_player
                    && let Some(p) = ai.players.get_mut(&pid)
                {
                    p.flags |= 16;
                }
                return;
            }

            let room_name = cstr_bytes(&desc.room_name);
            let mut room = self.scene.find_node(HostNodeHandle::NULL, &room_name);
            if let Some(pid) = bound_player
                && ai.player_kind(pid) != 1
            {
                let mut ai_host = BorrowedNativeAiHost::new(core, self);
                let pos = ai.player_position(pid, &mut ai_host);
                let rp = ai.road_get_parameters(pos, &mut ai_host);
                let road_room = self
                    .scene
                    .find_node(HostNodeHandle::NULL, rp.room_name.unwrap_or_default());
                if !road_room.is_null() {
                    let orient = ai.road_orientation_f32(pos, &mut ai_host);
                    let p0 = Vec3::new(orient[9], orient[10], orient[11]);
                    let p1 = Vec3::new(p0.x, p0.y, p0.z + 1.0);
                    let dst = Vec3::new(desc.mat[9], desc.mat[10], desc.mat[11]);
                    if let Some(h1) = self.scene.query_room_transition(road_room, p0, p1)
                        && let Some(h2) = self.scene.query_room_transition(h1, p1, dst)
                        && !h2.is_null()
                    {
                        room = h2;
                    }
                }
            }
            if room.is_null() {
                room = self.scene.camera_room;
            }
            if room.is_null() {
                return;
            }

            let car_type = desc.type_and_variant % 1000;
            let sub_variant = desc.type_and_variant / 1000;
            let type_idx = usize::try_from(car_type).unwrap_or(0);
            let model_rt = core
                .vehicles
                .car_models
                .get(type_idx)
                .cloned()
                .unwrap_or_default();
            let world_mat = Mat3x4 { m: desc.mat };
            let cat = core.catalog.types.category_of(car_type);
            let is_police = row == 100 && cat == Some(0);
            let veh_kind = if row == 101 {
                VehicleKind::Trailer
            } else if cat == Some(2) {
                VehicleKind::Tractor
            } else {
                VehicleKind::Standard
            };
            let is_human = bound_player.is_some_and(|pid| ai.player_kind(pid) == 1);
            // Retail `Vehicle_CreateFromFx` (`vehicle_seam.cpp:1233-1260`): all row-100 vehicles
            // use `CabDispatchKind::AiDriver` (`aiLogged = 1`); row-101 trailers use `PhysicsOnly`.
            let cab_dispatch = if row == 101 {
                CabDispatchKind::PhysicsOnly
            } else {
                CabDispatchKind::AiDriver
            };

            // Retail `openkor_truck_vehicle_spawn` (`truck_world_fleet.rs:1318-1443`):
            // 1. Spawn cab FIRST at `world_mat` (`desc.mat`) BEFORE spawning the vehicle's
            //    scene node so wheel/ground raycasts inside `spawn_cab` never self-hit.
            let cab_id = core.spawn_cab(
                room,
                world_mat,
                car_type,
                model_rt.body_frame_704,
                None,
                self,
            );
            let (croom, cmat) = core
                .cabs
                .get(cab_id)
                .map_or((room, world_mat), |c| (c.pose.room244, c.pose.mat16));
            let body_parent = model_rt.body_frame_inv_752.mul_mat(&cmat);
            let body_local = cmat;

            let body_node = self.car_body_nodes.get(type_idx).copied().flatten();
            let radius = model_rt.body_node_radius.max(1.0);
            let mp_net_id = self
                .mp_sync
                .is_some()
                .then(|| crate::mp_sync::compute_vr_net_id(id));
            let mover_params = SpawnMoverParams {
                kind: MoverKind::VehicleBody,
                host_node: HostNodeHandle::NULL,
                room: croom,
                parent_mat: body_parent,
                local_mat: body_local,
                scale: radius,
                net_id: mp_net_id.map_or(0, crate::mp_sync::net_command_id),
                resource_id: id,
                preallocated_object_id: None,
                node_name: format!("veh_{id}"),
                resource_cluster_name: String::new(),
            };
            let mover = core.spawn_mover(&mover_params, self);
            let inst_node = self.scene.spawn_mover_node(
                mover,
                format!("veh_{id}"),
                body_node,
                croom,
                body_parent,
                radius,
            );
            if let Some(m) = core.fleet.get_mut(mover) {
                m.item.host_node = inst_node;
            }
            if row == 100 {
                let full_sim_disabled = !self.input.full_sim_enabled;
                core.cabs
                    .init_ai_driver_defaults(cab_id, full_sim_disabled, self);
            }
            // 2. Base `Vehicle_Construct` (`Standard`) + `car_reset_geometry` + `car_556040(1)`.
            let car = core.vehicles.spawn_vehicle_full(
                mover,
                cab_id,
                car_type,
                None,
                id,
                VehicleKind::Standard,
                cab_dispatch,
                &mut core.cabs,
                &core.catalog,
                self,
            );
            core.vehicles.car_reset_geometry(
                car,
                &mut core.fleet,
                &mut core.cabs,
                &core.catalog,
                &core.startup,
                self,
            );
            if let Some(c) = core.cabs.get_mut(cab_id) {
                c.pose.body_owner = Some(mover);
            }
            if let Some(v) = core.vehicles.get_mut(car) {
                v.in_mode_10924 = 1;
            }
            core.vehicles.car_556040(
                car,
                1,
                &mut core.fleet,
                &mut core.cabs,
                &core.catalog,
                &core.startup,
                self,
            );
            // 3. Derived subclass tail (`Tractor` / `Trailer` / `Standard`).
            if let Some(v) = core.vehicles.get_mut(car) {
                v.kind = veh_kind;
                v.player = bound_player;
                if matches!(veh_kind, VehicleKind::Tractor | VehicleKind::Trailer) {
                    v.not_towed_20936 = 1;
                }
            }
            core.vehicles
                .sync_mover_collision_meta(car, &mut core.fleet);
            if veh_kind == VehicleKind::Trailer {
                core.cabs.set_auto_gearbox(cab_id, 0);
                core.cabs.start_engine(cab_id, &mut core.histories, self);
                if let Some(c) = core.cabs.get_mut(cab_id) {
                    c.engine.brake_key_10006 = 1;
                    c.engine.pedal_brake_10000 = 1.0;
                }
            }
            if veh_kind != VehicleKind::Tractor {
                core.vehicles.car_apply_type_vec(
                    car,
                    &mut core.fleet,
                    &mut core.cabs,
                    &core.catalog,
                    &core.startup,
                    self,
                );
            }
            self.res_to_car.insert(id, car);
            self.car_to_mover.insert(car, mover);
            self.mover_to_res.insert(mover, (id, Some(car)));
            if let Some(e) = self.resources.get_mut(id) {
                e.live_handle = car.to_u64();
            }
            if let Some(net_id) = mp_net_id {
                let color = (desc.type_and_variant / 1000).max(0);
                let model_node_name = core
                    .catalog
                    .types
                    .get(type_idx)
                    .map(|t| t.name_698166.clone())
                    .unwrap_or_default();
                let module_name_str = self
                    .resources
                    .get(id)
                    .and_then(|e| e.module_name.as_deref())
                    .unwrap_or("dr")
                    .to_owned();
                if let Some(mp) = self.mp_sync.as_mut() {
                    mp.hosted_items.insert(
                        net_id,
                        crate::mp_sync::HostedNetKind::Vehicle {
                            car,
                            mover,
                            vr_id: id,
                            car_type,
                            color,
                        },
                    );
                }
                self.mp_broadcast_item_birth(
                    net_id,
                    id,
                    &module_name_str,
                    &room_name,
                    &model_node_name,
                    body_parent,
                    radius,
                    0,
                    Some((id % 1000, color)),
                );
            }

            if row == 100 {
                if is_police {
                    self.police_cars.insert(car);
                } else {
                    self.ai_logged_cars.insert(car);
                }
                if is_human {
                    self.human_cars.insert(car);
                }
                // Retail command 58 (`vehicle_seam.cpp:1273-1274`, `helicopter.cpp:5832`):
                // `gearboxFlag` is `g_6f3310` (`game_state.cab_flag`, saved handbrake bit), NOT `auto_gearbox`.
                if let Some(cab) = core.cabs.get_mut(cab_id) {
                    if is_human {
                        cab.engine.rev_state_10008 =
                            if self.game_state.cab_flag != 0 { 2 } else { 0 };
                    }
                    cab.ai_driver.state_16492 = 1;
                }
                if is_human && let Some(v) = core.vehicles.get_mut(car) {
                    v.sync.flags_20920 = self.game_state.cam_mode;
                }
                // Retail `Fx_AttachVehicle` (`vehicle_seam.cpp:1278`, `ai_driver.rs:1885`).
                let mut ai_host = SplitNativeAiHost::snapshot(core, self);
                crate::ai_driver::fx_attach_vehicle(
                    core,
                    ai,
                    AiVehicleId::from(car),
                    cab_id,
                    bound_player,
                    &mut ai_host,
                    self,
                );
                let deferred = std::mem::take(&mut ai_host.deferred);
                self.flush_deferred_ai(core, ai, deferred);
                if is_human {
                    core.player_view.attach_vehicle(
                        car,
                        &mut core.vehicles,
                        &mut core.fleet,
                        &mut core.cabs,
                        &core.catalog,
                        &mut core.histories,
                        self,
                    );
                }
            }

            // Retail `Fx_MakePlayerVehicle` (`helicopter.cpp:5837`): `Car_ApplyPlayerSettings`
            // runs BEFORE `Car_SetView` / `Car_ApplySetup` (`helicopter.cpp:2559-2561`) so `.pl1`
            // ramp/wear/fuel values are NOT clobbered by upgrade switch resets.
            if let Some(pid) = bound_player {
                let slots = ai.player_get_state(pid).unwrap_or_default();
                core.vehicles
                    .apply_player_upgrade_slots(car, &slots, &mut core.cabs, self);
            }

            // Apply sub-variant, `.pl1` 49-float setup, and slot color/view.
            core.vehicles
                .car_set_view(car, sub_variant, &core.fleet, self);
            let mut setup49 = [0.0f32; 49];
            setup49[0..9].copy_from_slice(&desc.setup.progress_parts);
            setup49[9..13].copy_from_slice(&desc.setup.ramps);
            setup49[13] = desc.setup.extra_val13;
            setup49[14..49].copy_from_slice(&desc.setup.cab_settings);
            let _ = core
                .vehicles
                .car_apply_setup(car, &setup49, &mut core.fleet, &mut core.cabs);
            core.vehicles.car_53fcd0(car, slot, &core.fleet, self);
            return;
        }

        // Rows 1..=4: Interactive world items (mine, spike, radar, race gate)
        if (1..=4).contains(&row) {
            if !create_flag {
                return;
            }
            let item = if row == 3 && data.len() >= CopterItemRes72::WIRE_SIZE {
                let Ok(d) = CopterItemRes72::decode_exact(&data[..CopterItemRes72::WIRE_SIZE])
                else {
                    return;
                };
                InteractiveWorldItem {
                    kind: row,
                    resource_id: id,
                    item_id: d.id,
                    state: 0,
                    lit_mask: 0,
                    is_local: d.is_local_or_net,
                    trigger_time: 0.0,
                    mod_name: cstr_bytes(&d.mod_name),
                    item_name: cstr_bytes(&d.item_name),
                    node: HostNodeHandle::NULL,
                }
            } else if data.len() >= CopterItemRes76::WIRE_SIZE {
                let Ok(d) = CopterItemRes76::decode_exact(&data[..CopterItemRes76::WIRE_SIZE])
                else {
                    return;
                };
                InteractiveWorldItem {
                    kind: row,
                    resource_id: id,
                    item_id: d.id,
                    state: if row == 4 { 0 } else { d.extra },
                    lit_mask: if row == 4 { d.extra } else { 0 },
                    is_local: d.is_local_or_net,
                    trigger_time: 0.0,
                    mod_name: cstr_bytes(&d.mod_name),
                    item_name: cstr_bytes(&d.item_name),
                    node: HostNodeHandle::NULL,
                }
            } else {
                return;
            };
            self.world_items.insert(id, item);
            self.sync_hazard_node_state(id);
            if let Some(e) = self.resources.get_mut(id) {
                e.live_handle = id as u64;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Retail cb2008 (`Item_OnEvent` -> `Cars_Deliver` -> `MissionObj_Event`)
    // -----------------------------------------------------------------------

    pub(super) fn mission_obj_event(&mut self, core: &mut TruckCore, ai: &mut AiWorld, id: i32) {
        let row = id / 1000;

        if row == 300 || row == 100 || row == 101 {
            self.mp_broadcast_item_death_for_vr(id);
            if let Some(car) = self.res_to_car.remove(&id) {
                self.ai_logged_cars.remove(&car);
                self.police_cars.remove(&car);
                self.human_cars.remove(&car);
                self.car_to_mover.remove(&car);
                if row == 100
                    && let Some(pid) = self.res_players.get(&id).copied()
                    && let Some(p) = ai.players.get_mut(&pid)
                {
                    p.flags &= !1;
                }
                if core.player_view.player_car == Some(car) {
                    core.player_view.detach_car(
                        &mut core.vehicles,
                        &mut core.fleet,
                        &mut core.cabs,
                    );
                }
                let body_mover = core.vehicles.get(car).map(|v| v.body);
                core.vehicles.vehicle_destruct_full(
                    car,
                    &mut core.fleet,
                    &mut core.cabs,
                    &mut core.copters,
                    &mut core.histories,
                    &mut core.id_pool,
                    self,
                );
                if let Some(m) = body_mover {
                    self.mover_to_res.remove(&m);
                    self.scene.destroy_mover_node(m);
                }
            } else if row == 100
                && let Some(pid) = self.res_players.get(&id).copied()
                && let Some(p) = ai.players.get_mut(&pid)
            {
                p.flags &= !16;
            }
            if let Some(e) = self.resources.get_mut(id) {
                e.live_handle = 0;
            }
            return;
        }

        if (200..=299).contains(&row) {
            self.mp_broadcast_item_death_for_vr(id);
            if let Some(mover) = self.res_to_mover.remove(&id) {
                self.mover_to_res.remove(&mover);
                let _ = core.destroy_mover(mover);
                self.scene.destroy_mover_node(mover);
            }
            if let Some(e) = self.resources.get_mut(id) {
                e.live_handle = 0;
            }
            return;
        }

        if (1..=4).contains(&row) {
            if row == 1 {
                self.scene.detach_mine_instance(id);
            }
            if let Some(item) = self.world_items.remove(&id) {
                // Retail `Copter_Report`: write live state back into resource table entry.
                let encoded = if row == 3 {
                    let mut d = CopterItemRes72 {
                        id: item.item_id,
                        is_local_or_net: item.is_local,
                        ..CopterItemRes72::default()
                    };
                    write_cstr_bytes(&mut d.mod_name, &item.mod_name);
                    write_cstr_bytes(&mut d.item_name, &item.item_name);
                    d.to_bytes()
                } else {
                    let mut d = CopterItemRes76 {
                        id: item.item_id,
                        extra: if row == 4 { item.lit_mask } else { item.state },
                        is_local_or_net: item.is_local,
                        ..CopterItemRes76::default()
                    };
                    write_cstr_bytes(&mut d.mod_name, &item.mod_name);
                    write_cstr_bytes(&mut d.item_name, &item.item_name);
                    d.to_bytes()
                };
                if let Some(e) = self.resources.get_mut(id) {
                    e.data = encoded;
                    e.live_handle = 0;
                }
            } else if let Some(e) = self.resources.get_mut(id) {
                e.live_handle = 0;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Retail `Media_AiEvent` & `Present_OnEvent` Helpers
    // -----------------------------------------------------------------------

    fn fx_lifted_matrix(orient: [f32; 12], level: i32) -> Mat3x4 {
        let h = (f64::from(level) + 0.5) * 3.5;
        let t = Mat3x4::translation(Vec3::new((h * f64::from(AXIS_X.x)) as f32, 0.0, 0.0));
        t.mul_mat(&Mat3x4 { m: orient })
    }

    fn fx_even_step(x: i32) -> i32 {
        let v = if x < 4 { x + 1 } else { x };
        if v % 2 != 0 { 0 } else { -1 }
    }

    fn fx_vehicle_matrix_at(
        &self,
        core: &TruckCore,
        ai: &AiWorld,
        player: PlayerId,
    ) -> (Mat3x4, String, String) {
        let mut ai_host = BorrowedNativeAiHost::new(core, self);
        let pos = ai.player_position(player, &mut ai_host);
        let rp = ai.road_get_parameters(pos, &mut ai_host);
        let orient = ai.road_orientation_f32(pos, &mut ai_host);
        let flags = ai.player_raw_flags(player);
        let lane = ai.player_lane_index(player);
        let level = if (flags & 0x4000) == 0 && self.input.net_game_mode == 0 {
            let n = ((rp.width * 0.5 + 1.75) * (2.0 / 7.0)) as i32;
            if n != 0 { n - 1 } else { 0 }
        } else {
            Self::fx_even_step(lane)
        };
        (
            Self::fx_lifted_matrix(orient, level),
            rp.module_name.unwrap_or_default().to_owned(),
            rp.room_name.unwrap_or_default().to_owned(),
        )
    }

    pub(super) fn handle_ai_event(
        &mut self,
        core: &mut TruckCore,
        ai: &mut AiWorld,
        player: PlayerId,
        kind: i32,
        _arg: i64,
    ) -> i32 {
        if !ai.players.contains_key(&player) {
            return -1;
        }
        let mut ai_host = BorrowedNativeAiHost::new(core, self);
        let pdata = ai.get_player_data(player, &mut ai_host);
        let (p_kind, p_flags, p_vid, p_grp, p_sub) = (
            pdata.kind,
            pdata.flags,
            pdata.vr_id,
            pdata.primary_tech_type.max(0),
            pdata.primary_owner_kind.max(0),
        );

        match kind {
            1 => {
                if (p_flags & 0x100) != 0 {
                    if let Some(p) = ai.players.get_mut(&player) {
                        p.vr_id = -1;
                    }
                    return 0;
                }
                let (vid, mat) = if p_vid < 0 {
                    let base = 100_000 + self.next_vid_slot;
                    self.next_vid_slot = (self.next_vid_slot + 1) % 500;
                    let id = self.alloc_free_res_id(base);
                    let (mat, module, room) = self.fx_vehicle_matrix_at(core, ai, player);
                    let _ = self.resources.ensure_row(100);
                    let _ = self.resources.create_entry(id, &module);
                    if p_kind == 1 {
                        self.pending_init_module = module.clone();
                        self.pending_init_room = room.clone();
                    }
                    let desc = fresh_vehicle_desc(p_grp + p_sub * 1000, id % 1000, mat.m, &room);
                    let _ = self.resources.set_data(id, &module, desc.to_bytes());
                    self.res_players.insert(id, player);
                    if let Some(p) = ai.players.get_mut(&player) {
                        p.vr_id = id;
                    }
                    if p_kind != 1
                        && let Some(e) = self.resources.get_mut(id)
                    {
                        e.flags |= 1;
                    }
                    (id, mat)
                } else {
                    let Some((mod_name, raw)) = self.read_res_entry(p_vid) else {
                        return 0;
                    };
                    self.res_players.insert(p_vid, player);
                    let desc = VehicleResDesc300::decode_exact(&raw).unwrap_or_default();
                    let mat = Mat3x4 { m: desc.mat };
                    if p_kind != 1 {
                        if let Some(e) = self.resources.get_mut(p_vid) {
                            e.flags |= 1;
                        }
                    } else {
                        self.pending_init_module = mod_name;
                        self.pending_init_room = cstr_bytes(&desc.room_name);
                    }
                    (p_vid, mat)
                };

                if p_kind == 1 {
                    self.scene.camera_matrix = mat;
                    self.last_player_vid = vid;
                }
                let sz = self.car_cluster_size(p_grp, p_sub);
                if let Some(e) = self.resources.get_mut(vid) {
                    e.size = sz;
                }
                0
            }
            4 => {
                if p_vid < 0 || self.resources.get(p_vid).is_none_or(|e| e.is_locked()) {
                    return 0;
                }
                let (mat, _, _) = self.fx_vehicle_matrix_at(core, ai, player);
                if let Some(e) = self.resources.get_mut(p_vid)
                    && e.data.len() == VehicleResDesc300::WIRE_SIZE
                    && let Ok(mut desc) = VehicleResDesc300::decode_exact(&e.data)
                {
                    desc.mat = mat.m;
                    e.data = desc.to_bytes();
                }
                0
            }
            5 => {
                if p_vid < 0 || p_kind == 1 {
                    return 0;
                }
                let (mat, module, room) = self.fx_vehicle_matrix_at(core, ai, player);
                if let Some(e) = self.resources.get_mut(p_vid)
                    && e.data.len() == VehicleResDesc300::WIRE_SIZE
                    && let Ok(mut desc) = VehicleResDesc300::decode_exact(&e.data)
                {
                    write_cstr_bytes(&mut desc.room_name, &room);
                    desc.mat = mat.m;
                    e.data = desc.to_bytes();
                }
                self.rebind_resource_record(core, ai, p_vid, &module, true);
                0
            }
            7 => {
                if p_vid < 0 || self.resources.get(p_vid).is_none() {
                    return -1;
                }
                let attached_trailer_rid = if p_kind == 8
                    && let Some(&car) = self.res_to_car.get(&p_vid)
                    && let Some(tr_id) = core.vehicles.get(car).and_then(|v| v.hitch_partner)
                    && let Some(tr) = core.vehicles.get(tr_id)
                    && tr.resource_id / 1000 == 101
                {
                    Some(tr.resource_id)
                } else {
                    None
                };

                if self.resources.get(p_vid).is_some_and(|e| e.is_locked()) {
                    self.unload_resource_entry(core, ai, p_vid);
                }
                self.res_players.remove(&p_vid);
                let _ = self.resources.delete_entry(p_vid);

                if let Some(tr_rid) = attached_trailer_rid {
                    if self.resources.get(tr_rid).is_some_and(|e| e.is_locked()) {
                        self.unload_resource_entry(core, ai, tr_rid);
                    }
                    let _ = self.resources.delete_entry(tr_rid);
                }
                -1
            }
            14 | 15 | 17 => {
                if let Some(&car) = self.res_to_car.get(&p_vid)
                    && let Some(cab_id) = core.vehicles.get(car).and_then(|v| v.cab)
                {
                    let road_width = if kind == 14 {
                        let mut ai_host = BorrowedNativeAiHost::new(core, self);
                        let pos = ai.player_position(player, &mut ai_host);
                        let rp = ai.road_get_parameters(pos, &mut ai_host);
                        Some(rp.width)
                    } else {
                        None
                    };
                    if let Some(cab) = core.cabs.get_mut(cab_id) {
                        match kind {
                            15 => {
                                cab.ai_driver.max_lane_16508 = 0;
                                cab.ai_driver.lane_slot_16476 = 0;
                                cab.ai_driver.flags_16496 |= 16;
                            }
                            14 => {
                                let step = cab.ai_driver.lane_step_16552.max(0.1);
                                let v = (road_width.unwrap_or(0.0) * 0.5 / step - 1.0) as i32;
                                cab.ai_driver.max_lane_16508 = v;
                                cab.ai_driver.lane_slot_16476 = v * 2;
                                cab.ai_driver.flags_16496 |= 16;
                            }
                            _ => {
                                let v = self.next_rng_i32() % 4;
                                cab.ai_driver.max_lane_16508 = v;
                                cab.ai_driver.lane_slot_16476 = v * 2;
                                cab.ai_driver.flags_16496 &= !16;
                            }
                        }
                    }
                }
                0
            }
            12 => {
                // Retail `Effects_OnAiEvent` case 12 :
                // local human + `0x10000` -> Bankruptcy (`trbn.bne`), local human -> Career Win
                // (`trw1.bne`), otherwise -> AI competitor win (`BackLoose1`).
                let is_local_human = ai.local_human_player().is_some_and(|p| p.id == player);
                let end_kind = if is_local_human {
                    if (p_flags & 0x10000) != 0 {
                        UiEndGameKind::Bankrupt
                    } else {
                        UiEndGameKind::PlayerWin
                    }
                } else {
                    UiEndGameKind::AiWin
                };
                self.ui_events.pending_end_game = Some(end_kind);
                -1
            }
            9..=11 | 13 => -1,
            _ => -1,
        }
    }

    pub(super) fn handle_present_changed(
        &mut self,
        core: &mut TruckCore,
        ai: &mut AiWorld,
        present_id: u32,
        added: bool,
    ) {
        // Retail `Effects_OnPresentChanged` (`src/truck/effects.cpp:4876-4920`):
        // `Present::category_flags` is `Rec_Field0` (assigned resource ID, `-1i32 as u32` when
        // unassigned), and `Present::state_flags` is `Rec_Field8` (`16` = car/box, `32` =
        // semitrailer, `64|128` = cargo).
        let Some((res_id, state_flags, road_pos)) = ai
            .presents
            .get(&present_id)
            .map(|pr| (pr.category_flags as i32, pr.state_flags, pr.road_pos))
        else {
            return;
        };

        if added {
            if res_id < 0 {
                let mut ai_host = BorrowedNativeAiHost::new(core, self);
                let pdata = ai.get_present_data(None, present_id, &mut ai_host);
                let rp = ai.road_get_parameters(road_pos, &mut ai_host);
                let rp_mod = pdata
                    .as_ref()
                    .filter(|p| !p.module_name.is_empty())
                    .map(|p| p.module_name.clone())
                    .unwrap_or_else(|| rp.module_name.unwrap_or_default().to_owned());
                let rp_room = pdata
                    .as_ref()
                    .filter(|p| !p.room_name.is_empty())
                    .map(|p| p.room_name.clone())
                    .unwrap_or_else(|| rp.room_name.unwrap_or_default().to_owned());
                let orient = pdata
                    .as_ref()
                    .filter(|p| {
                        p.matrix[0] != 0.0
                            || p.matrix[1] != 0.0
                            || p.matrix[4] != 0.0
                            || p.matrix[8] != 0.0
                    })
                    .map(|p| p.matrix)
                    .unwrap_or_else(|| ai.road_orientation_f32(road_pos, &mut ai_host));
                // Retail `Effects_OnPresentChanged` (`src/truck/effects.cpp:4887-4892`):
                // check `fl & 16` FIRST, then `fl & 32` (loaded semitrailers have `32 | 64 = 96`!),
                // then `fl & 192`. Both `16` and `192` pass `pdata.tech_type_idx` (`tb.model_idx`),
                // NOT raw `pr.trashbox_idx`, to `Net_CreateCarObject`.
                let tech_type = pdata.as_ref().map_or(-1, |p| p.tech_type_idx);
                let owner_kind = pdata.as_ref().map_or(0, |p| p.owner_kind_or_variant.max(0));
                let mut create_scenery = |this: &mut Self, model_idx_raw: i32| -> i32 {
                    let Ok(model_idx) = usize::try_from(model_idx_raw) else {
                        return -1;
                    };
                    let num = core.catalog.models.type_number(model_idx_raw);
                    if num < 0 {
                        return -1;
                    }
                    let row = (200 + num).clamp(200, 299);
                    let _ = this.resources.ensure_row(row as usize);
                    let id = this.alloc_free_res_id(row * 1000);
                    let _ = this.resources.create_entry(id, &rp_mod);
                    let mut desc = SceneryCarRes156 {
                        car_type_num: num,
                        sub_id: id % 1000,
                        mat: orient,
                        ..SceneryCarRes156::default()
                    };
                    write_cstr_bytes(&mut desc.room_name, &rp_room);
                    if let Some(m) = core.catalog.models.records.get(model_idx) {
                        write_cstr_bytes(&mut desc.model_name, &m.name);
                    }
                    let _ = this.resources.set_data(id, &rp_mod, desc.to_bytes());
                    let sz = this.scenery_cluster_size(model_idx_raw);
                    if let Some(e) = this.resources.get_mut(id) {
                        e.size = sz;
                    }
                    this.charge_resource_entry(core, ai, id);
                    id
                };
                let new_id = if (state_flags & 16) != 0 {
                    create_scenery(self, tech_type)
                } else if (state_flags & 32) != 0 {
                    let tech_type = tech_type.max(0);
                    let _ = self.resources.ensure_row(101);
                    let id = self.alloc_free_res_id(101_000);
                    let _ = self.resources.create_entry(id, &rp_mod);
                    let desc = fresh_vehicle_desc(
                        tech_type + 1000 * owner_kind,
                        id % 1000,
                        orient,
                        &rp_room,
                    );
                    let _ = self.resources.set_data(id, &rp_mod, desc.to_bytes());
                    let sz = self.car_cluster_size(tech_type, owner_kind);
                    if let Some(e) = self.resources.get_mut(id) {
                        e.size = sz;
                    }
                    id
                } else if (state_flags & 192) != 0 {
                    create_scenery(self, tech_type)
                } else {
                    -1
                };
                if new_id >= 0
                    && let Some(pr) = ai.presents.get_mut(&present_id)
                {
                    pr.category_flags = new_id as u32;
                    if let Some(v) = pr.vehicle.as_mut() {
                        v.id0 = new_id as u32;
                    }
                }
            } else if self.resources.get(res_id).is_some() {
                let mut ai_host = BorrowedNativeAiHost::new(core, self);
                let (tech_type, owner_kind) = ai
                    .get_present_data(None, present_id, &mut ai_host)
                    .map_or((-1, 0), |p| {
                        (p.tech_type_idx, p.owner_kind_or_variant.max(0))
                    });
                let sz = if (state_flags & 32) != 0 {
                    self.res_players.remove(&res_id);
                    self.car_cluster_size(tech_type.max(0), owner_kind)
                } else {
                    self.scenery_cluster_size(tech_type.max(0))
                };
                if let Some(e) = self.resources.get_mut(res_id) {
                    e.size = sz;
                }
            }
        } else if res_id >= 0 && res_id / 1000 != 101 && self.resources.get(res_id).is_some() {
            if self.resources.get(res_id).is_some_and(|e| e.is_locked()) {
                self.unload_resource_entry(core, ai, res_id);
            }
            let _ = self.resources.delete_entry(res_id);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn handle_bullet_fly(
        &mut self,
        core: &mut TruckCore,
        ai: &mut AiWorld,
        room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
        skip_body: Option<MoverId>,
        power: f32,
    ) {
        let Some(hit) =
            self.scene
                .query_scene(SceneQueryKind::LosRay, skip_body, room, from, to, 0.0)
        else {
            self.ui_events.push_bullet(BulletVisualEvent {
                from,
                to,
                hit_point: None,
                hit_car: false,
                scrape_vel: Vec3::ZERO,
            });
            return;
        };
        let Some((hit_mover, car)) = hit
            .hit_mover
            .and_then(|m| core.vehicles.find_by_body(m).map(|c| (m, c)))
        else {
            self.ui_events.push_bullet(BulletVisualEvent {
                from,
                to,
                hit_point: Some(hit.point),
                hit_car: false,
                scrape_vel: Vec3::ZERO,
            });
            return;
        };
        let Some(body) = core.fleet.get(hit_mover) else {
            return;
        };
        let kin_pre = core.vehicles.bullet_kinematics(car, &core.fleet);
        let rand_dir = self.next_rng_i32();
        let imp = bullet_hit_car_impulse(&BulletHitImpulseInput {
            from,
            to,
            hit_pt: hit.point,
            up_axis: Vec3::new(0.0, 0.0, 1.0),
            spread_scale_67b2b0: 1500.0,
            forward_scale_67b2ac: 1500.0,
            torque_scale_67b2b4: 2.0,
            car_mass: kin_pre.mass_3268.max(1.0),
            power,
            car_vel: Vec3::new(kin_pre.vel[0], kin_pre.vel[1], kin_pre.vel[2]),
            car_ang_vel_440: Vec3::new(
                kin_pre.ang_vel_440[0],
                kin_pre.ang_vel_440[1],
                kin_pre.ang_vel_440[2],
            ),
            car_pos_m1: Vec3::new(
                body.item.mat500.m[9],
                body.item.mat500.m[10],
                body.item.mat500.m[11],
            ),
            rand_dir,
        });
        if let Some(b) = core.fleet.get_mut(hit_mover) {
            b.item.vel = [imp.new_vel.x, imp.new_vel.y, imp.new_vel.z];
            b.item.world_spin = [imp.new_ang_vel.x, imp.new_ang_vel.y, imp.new_ang_vel.z];
        }
        let (car_mat1, car_mat2) = core
            .fleet
            .get(hit_mover)
            .map_or((Mat3x4::IDENTITY, Mat3x4::IDENTITY), |b| {
                (b.item.mat500, b.item.mat548)
            });
        let kin_post = core.vehicles.bullet_kinematics(car, &core.fleet);
        let post = bullet_hit_car_post_vcall(&BulletHitPostVcallInput {
            hit_pt: hit.point,
            impulse_j: imp.impulse_j,
            car_vel_post: Vec3::new(kin_post.vel[0], kin_post.vel[1], kin_post.vel[2]),
            car_ang_vel_post: Vec3::new(
                kin_post.ang_vel_428[0],
                kin_post.ang_vel_428[1],
                kin_post.ang_vel_428[2],
            ),
            car_mat1,
            car_mat2,
            ramp_val_before_hit: kin_post.ramp_21256_val,
        });
        let mut ai_host = SplitNativeAiHost::snapshot(core, self);
        core.vehicles.car_hit(
            car,
            hit.point,
            post.damage_impulse,
            &mut core.fleet,
            &mut core.cabs,
            &core.catalog,
            ai,
            &mut ai_host,
            self,
        );
        self.flush_deferred_ai(core, ai, ai_host.deferred);
        let rand_flasher = self.next_rng_i32();
        let _ = core
            .vehicles
            .car_health_555500(car, &core.fleet, &core.cabs);
        let kin_flash = core.vehicles.bullet_kinematics(car, &core.fleet);
        if bullet_hit_car_flasher_check(kin_flash.ramp_21256_val, power, rand_flasher)
            && let Some(v) = core.vehicles.get_mut(car)
        {
            v.effect_21568.start_flasher();
        }
        core.vehicles.record_bullet_hit(car, hit.point);
        self.ui_events.push_bullet(BulletVisualEvent {
            from,
            to,
            hit_point: Some(hit.point),
            hit_car: true,
            scrape_vel: post.scrape_vel,
        });
    }

    /// Retail `Copter_ApplyCargo` (`src/truck/helicopter.cpp:4238-4260`): sums the player's
    /// active cargo order weights/volumes into `car_load_cargo_slot42`, then applies
    /// player upgrade switches (`Car_ApplyPlayerSettings`).
    pub(crate) fn handle_apply_cargo(&mut self, core: &mut TruckCore, ai: &mut AiWorld) {
        let Some(car) = core.player_view.validated_player_car(&core.vehicles) else {
            return;
        };
        let Some((pid, car_vr_id)) = core
            .vehicles
            .get(car)
            .and_then(|v| v.player.map(|pid| (pid, v.resource_id)))
        else {
            return;
        };
        // Deviation DEV-005: skip applying cargo/upgrades while the camera is still attached
        // to the previous vehicle mid-swap (`pl.vr_id != car.resource_id`).
        if ai
            .players
            .get(&pid)
            .is_some_and(|pl| pl.vr_id >= 0 && pl.vr_id != car_vr_id)
        {
            return;
        }
        let mut a = 0.0f32;
        let mut b = 0.0f32;
        let deferred = {
            let mut ai_host = BorrowedNativeAiHost::new(core, self);
            let mut idx = 0usize;
            while let Some(oi) = ai.get_player_order_info(pid, idx, &mut ai_host) {
                if let Some(mp) = ai.get_merchandise_properties(oi.cargo_id, &mut ai_host) {
                    a = (mp.weight_per_unit * oi.quantity + f64::from(a)) as f32;
                    b = (mp.volume_per_unit * oi.quantity + f64::from(b)) as f32;
                }
                idx += 1;
            }
            ai_host.deferred
        };
        self.flush_deferred_ai(core, ai, deferred);
        let _ = core.vehicles.car_load_cargo_slot42(
            car,
            &mut b,
            &mut a,
            &mut core.fleet,
            &mut core.cabs,
            &core.catalog,
            &core.startup,
            self,
        );
        let slots = ai.player_get_state(pid).unwrap_or_default();
        core.vehicles
            .apply_player_upgrade_slots(car, &slots, &mut core.cabs, self);
    }

    pub(crate) fn flush_deferred_ai(
        &mut self,
        core: &mut TruckCore,
        ai: &mut AiWorld,
        actions: Vec<DeferredAiAction>,
    ) {
        for act in actions {
            match act {
                DeferredAiAction::UpdateSwitch {
                    module,
                    switch,
                    state,
                } => self.update_switch(&module, &switch, state),
                DeferredAiAction::ShowScreenMessage(m) => self.log.push_screen_message(m),
                DeferredAiAction::ShowEventBanner {
                    event_id,
                    value,
                    message,
                } => {
                    self.ui_events.push_notice(UiNoticeCardEvent::EventBanner {
                        event_id,
                        value: value.round() as i32,
                        message,
                        fine_limit: core.ai_drivers.fine_limit_6f3488,
                        fine_speed: core.ai_drivers.fine_speed_6f348c,
                    });
                }
                DeferredAiAction::OnDiagnostic(d) => self.log.push_diagnostic(d),
                DeferredAiAction::OnHudMessage(m) => self.log.push_hud_message(m),
                DeferredAiAction::OnServiceSound(id) => {
                    self.update_hazard_entry_state(id as i32 + 4000, 0, true, true);
                }
                DeferredAiAction::OnAmbushLight {
                    is_police,
                    light_id,
                    state,
                } => {
                    let base = if is_police { 2000 } else { 1000 };
                    self.update_hazard_entry_state(light_id as i32 + base, state, false, true);
                }
                DeferredAiAction::VehicleLoadResource(v) => {
                    self.charge_resource_entry(core, ai, v.raw() as i32);
                }
                DeferredAiAction::VehicleRelease(v) => {
                    self.unload_resource_entry(core, ai, v.raw() as i32);
                }
                DeferredAiAction::OnPresentChanged { present_id, added } => {
                    self.handle_present_changed(core, ai, present_id, added);
                }
                DeferredAiAction::OnAiEvent { player, kind, arg } => {
                    let _ = self.handle_ai_event(core, ai, player, kind, arg);
                }
                DeferredAiAction::OnApplyCargo => self.handle_apply_cargo(core, ai),
                DeferredAiAction::OnRoadDiscovered => {
                    self.ui_events.map_roads_dirty = true;
                }
                DeferredAiAction::OnPlayerFinish { player, info } => {
                    self.record_player_finish_event(ai, player, info.as_ref());
                }
                DeferredAiAction::OnNetSend { msg_id, payload } => {
                    self.mp_on_ai_net_send(msg_id, &payload);
                }
                DeferredAiAction::OnAchievementSignal(signal) => {
                    self.push_ai_achievement_signal(signal);
                }
            }
        }
    }

    /// Buffers a presentation-only AI achievement signal, gating `RaceWon` on singleplayer (`DEV-054`).
    pub(crate) fn push_ai_achievement_signal(&mut self, signal: openkor_ai::AiAchievementSignal) {
        if matches!(signal, openkor_ai::AiAchievementSignal::RaceWon)
            && self.input.net_game_mode != 0
        {
            return;
        }
        self.ui_events
            .push_achievement_signal(super::events::WorldAchievementSignal::Ai(signal));
    }

    pub(crate) fn record_player_finish_event(
        &mut self,
        ai: &mut AiWorld,
        player: PlayerId,
        info: Option<&FinishEventInfo>,
    ) {
        // Retail `Effects_OnAiEvent` case 11 ignores null `info`
        // and non-local players.
        let Some(fin) = info else {
            return;
        };
        if !ai.local_human_player().is_some_and(|p| p.id == player) {
            return;
        }
        let p_flags = ai.players.get(&player).map_or(0, |p| p.flags);
        if (fin.flags & 1) != 0 {
            // License / race arrival award (`effects.cpp:9795`).
            // Deviation DEV-025: play `trw.bne` at most once per singleplayer playthrough.
            if self.input.net_game_mode == 0 && !ai.player_licence_movie_shown(player) {
                ai.mark_player_licence_movie_shown(player);
                self.ui_events.push_movie(UiMovieKind::RaceWin);
            }
            self.ui_events
                .push_notice(UiNoticeCardEvent::DeliveryOrLicense {
                    kind_arg: fin.count.max(1),
                    arg_b: fin.level + (fin.delay as i32) * 100,
                    gross_pay: fin.sum.round() as i32,
                    penalty: 0,
                    has_license_flag: (p_flags & 0x1000) != 0,
                });
        } else if (p_flags & 0x4000) == 0 {
            // Cargo delivery receipt (`effects.cpp:9809`)
            let gross = fin.price.round() as i32;
            let pen = fin.value.round() as i32;
            let integrity_pct = (100.0 - fin.integrity * 100.0).clamp(0.0, 100.0) as i32;
            self.ui_events
                .push_notice(UiNoticeCardEvent::DeliveryOrLicense {
                    kind_arg: 0,
                    arg_b: integrity_pct,
                    gross_pay: gross,
                    penalty: pen,
                    has_license_flag: (p_flags & 0x1000) != 0,
                });
        }
    }
}

fn cstr_bytes(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    decode_cp1251(&buf[..end])
}
