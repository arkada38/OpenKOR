use crate::ids::TruckCarId;
use crate::resource_table::ModuleResState;
use crate::truck_world::TruckCore;
use openkor_ai::host::{AiAchievementSignal, AiDiagnostic, AiHost, FinishEventInfo};
use openkor_ai::ids::{PlayerId, VehicleId};
use openkor_ai::world::AiWorld;
use std::collections::BTreeMap;
use std::sync::Arc;

use super::env::NativeHostEnv;
use super::types::VIDEO_MODE_FREE_THRESHOLDS;

/// Deferred mutating `AiHost` call recorded by [`SplitNativeAiHost`] during
/// simultaneous `(&mut TruckCore, &mut AiWorld, &mut dyn AiHost, &mut NativeHostEnv)` steps
/// and flushed immediately after the step returns.
#[derive(Debug, Clone)]
pub(crate) enum DeferredAiAction {
    UpdateSwitch {
        module: String,
        switch: String,
        state: i32,
    },
    ShowScreenMessage(String),
    ShowEventBanner {
        event_id: i32,
        value: f64,
        message: String,
    },
    OnDiagnostic(AiDiagnostic),
    OnHudMessage(String),
    OnServiceSound(u32),
    OnAmbushLight {
        is_police: bool,
        light_id: u32,
        state: i32,
    },
    VehicleLoadResource(VehicleId),
    VehicleRelease(VehicleId),
    OnPresentChanged {
        present_id: u32,
        added: bool,
    },
    OnAiEvent {
        player: PlayerId,
        kind: i32,
        arg: i64,
    },
    OnApplyCargo,
    OnRoadDiscovered,
    OnPlayerFinish {
        player: PlayerId,
        info: Option<FinishEventInfo>,
    },
    OnNetSend {
        msg_id: u32,
        payload: Vec<u8>,
    },
    OnAchievementSignal(AiAchievementSignal),
}

/// Cached immutable catalog lookup tables shared by [`SplitNativeAiHost`] snapshots
/// so per-vehicle steps do not rebuild and clone 100+ catalog strings every tick.
#[derive(Debug, Default)]
pub(super) struct CatalogAiCache {
    type_names: BTreeMap<String, usize>,
    model_names: BTreeMap<String, usize>,
    type_costs: Vec<(f64, f64, f32)>,
}

impl CatalogAiCache {
    pub(super) fn from_catalog(catalog: &crate::catalog::CarCatalog) -> Self {
        let mut type_names = BTreeMap::new();
        let mut type_costs = Vec::with_capacity(catalog.types.active_count());
        for i in 0..catalog.types.active_count() {
            if let Some(rec) = catalog.types.get(i) {
                type_names.insert(rec.type_name.clone(), i);
                type_costs.push((
                    f64::from(rec.base_cost),
                    f64::from(rec.price_per_cap) * f64::from(rec.capacity),
                    rec.fuel_factor,
                ));
            }
        }
        let mut model_names = BTreeMap::new();
        for i in 0..catalog.models.active_count() {
            if let Some(m) = catalog.models.records.get(i) {
                model_names.insert(m.name.clone(), i);
            }
        }
        Self {
            type_names,
            model_names,
            type_costs,
        }
    }
}

/// Zero-allocation borrowed [`AiHost`] used whenever `&TruckCore` and `&NativeHostEnv`
/// can be borrowed immutably during an `AiWorld` call (avoids cloning resource/catalog
/// snapshots on hot AI event paths).
pub(super) struct BorrowedNativeAiHost<'a> {
    core: &'a TruckCore,
    env: &'a NativeHostEnv,
    pub(super) deferred: Vec<DeferredAiAction>,
}

impl<'a> BorrowedNativeAiHost<'a> {
    #[inline]
    pub(super) fn new(core: &'a TruckCore, env: &'a NativeHostEnv) -> Self {
        Self {
            core,
            env,
            deferred: Vec::new(),
        }
    }
}

impl AiHost for BorrowedNativeAiHost<'_> {
    #[allow(clippy::misnamed_getters)]
    fn game_time(&self) -> f64 {
        self.env.clock.main_view_time
    }
    fn time_of_day_hours(&self) -> f64 {
        self.core.weather.active_hour()
    }
    fn weather_wave(&self, phase: f64) -> f64 {
        if !self.core.weather.active_slot_present {
            return 0.0;
        }
        crate::weather::wave_value(
            self.core.weather.state.wave_scale,
            self.core.weather.state.moon_angle,
            self.core.weather.state.sun_angle,
            phase,
        )
    }
    fn road_level(&self) -> i32 {
        self.env.road_level
    }
    fn update_switch(&mut self, module: &str, switch: &str, state: i32) {
        self.deferred.push(DeferredAiAction::UpdateSwitch {
            module: module.to_owned(),
            switch: switch.to_owned(),
            state,
        });
    }
    fn show_screen_message(&mut self, message: &str) {
        self.deferred
            .push(DeferredAiAction::ShowScreenMessage(message.to_owned()));
    }
    fn show_event_banner(&mut self, event_id: i32, value: f64, message: &str) {
        self.deferred.push(DeferredAiAction::ShowEventBanner {
            event_id,
            value,
            message: message.to_owned(),
        });
    }
    fn vehicle_exists(&self, vehicle: VehicleId) -> bool {
        self.core
            .vehicles
            .vehicle_exists_by_res_id(vehicle.raw() as i32)
    }
    fn vehicle_load_resource(&mut self, _world: &mut AiWorld, vehicle: VehicleId) {
        self.deferred
            .push(DeferredAiAction::VehicleLoadResource(vehicle));
    }
    fn vehicle_release(&mut self, _world: &mut AiWorld, vehicle: VehicleId) {
        self.deferred
            .push(DeferredAiAction::VehicleRelease(vehicle));
    }
    fn vehicle_value(&self, vehicle: VehicleId) -> f64 {
        let rid = vehicle.raw() as i32;
        if let Some(cid) = self.core.vehicles.find_by_resource_id(rid) {
            self.core
                .vehicles
                .car_health_555500(cid, &self.core.fleet, &self.core.cabs)
        } else if let Some(entry) = self.env.resources.get(rid)
            && entry.data.len() >= 248
        {
            f64::from(f32::from_le_bytes([
                entry.data[244],
                entry.data[245],
                entry.data[246],
                entry.data[247],
            ]))
        } else {
            0.0
        }
    }
    fn vehicle_target_speed(&mut self, _world: &mut AiWorld, _vehicle: VehicleId) -> f64 {
        -1.0
    }
    fn on_present_changed(&mut self, _world: &mut AiWorld, present_id: u32, added: bool) {
        self.deferred
            .push(DeferredAiAction::OnPresentChanged { present_id, added });
    }
    fn on_ai_event(&mut self, _world: &mut AiWorld, player: PlayerId, kind: i32, arg: i64) -> i32 {
        self.deferred
            .push(DeferredAiAction::OnAiEvent { player, kind, arg });
        0
    }
    fn on_diagnostic(&mut self, diag: AiDiagnostic) {
        self.deferred.push(DeferredAiAction::OnDiagnostic(diag));
    }
    fn car_type_index_by_name(&self, name: &str) -> Option<usize> {
        if let Some(cache) = &self.env.catalog_cache
            && cache.type_costs.len() == self.core.catalog.types.active_count()
        {
            return cache.type_names.get(name).copied();
        }
        self.core.catalog.find_type_by_name(name)
    }
    fn car_model_index_by_name(&self, name: &str) -> Option<usize> {
        if let Some(cache) = &self.env.catalog_cache
            && cache.model_names.len() == self.core.catalog.models.active_count()
        {
            return cache.model_names.get(name).copied();
        }
        self.core.catalog.find_model_by_name(name)
    }
    fn car_type_costs(&self, tech_index: usize) -> Option<(f64, f64)> {
        self.core.catalog.types.get(tech_index).map(|rec| {
            (
                f64::from(rec.base_cost),
                f64::from(rec.price_per_cap) * f64::from(rec.capacity),
            )
        })
    }
    fn car_type_fuel_factor(&self, tech_index: usize) -> f32 {
        self.core
            .catalog
            .types
            .get(tech_index)
            .map_or(0.0, |rec| rec.fuel_factor)
    }
    fn vehicle_flag_4012(&self, vehicle: VehicleId) -> bool {
        self.env
            .resources
            .get(vehicle.raw() as i32)
            .and_then(|e| e.module_name.as_deref())
            .and_then(|m| self.env.resources.module_state(m))
            == Some(ModuleResState::ActiveInScene)
    }
    fn vehicle_time_over(&self, vehicle: Option<VehicleId>) -> bool {
        let free_threshold = VIDEO_MODE_FREE_THRESHOLDS[self.env.video_mode.min(4)];
        if let Some(vid) = vehicle
            && let Some(entry) = self.env.resources.get(vid.raw() as i32)
        {
            return self.env.resources.total_bytes >= entry.size
                || self.env.resources.total_bytes >= free_threshold;
        }
        self.env.resources.total_bytes >= free_threshold
    }
    fn fallback_camera_player(&self) -> Option<PlayerId> {
        self.core
            .player_view
            .validated_player_car(&self.core.vehicles)
            .and_then(|car| self.core.vehicles.get(car)?.player)
    }
    fn on_hud_message(&mut self, message: &str) {
        self.deferred
            .push(DeferredAiAction::OnHudMessage(message.to_owned()));
    }
    fn on_apply_cargo(&mut self, _world: &mut AiWorld) {
        self.deferred.push(DeferredAiAction::OnApplyCargo);
    }
    fn on_road_discovered(&mut self, _kind: i32, _edge_id: i32) {
        self.deferred.push(DeferredAiAction::OnRoadDiscovered);
    }
    fn on_service_sound(&mut self, sound_id: u32) {
        self.deferred
            .push(DeferredAiAction::OnServiceSound(sound_id));
    }
    fn on_ambush_light(&mut self, is_police: bool, light_id: u32, state: i32) {
        self.deferred.push(DeferredAiAction::OnAmbushLight {
            is_police,
            light_id,
            state,
        });
    }
    fn way_point_count(&self) -> usize {
        self.env.way_points.len()
    }
    fn way_point(&self, index: usize) -> Option<([f32; 3], Option<VehicleId>)> {
        self.env.live_way_point(index)
    }
    fn on_player_finish_event(
        &mut self,
        _world: &mut AiWorld,
        player: PlayerId,
        info: Option<&FinishEventInfo>,
    ) {
        self.deferred.push(DeferredAiAction::OnPlayerFinish {
            player,
            info: info.copied(),
        });
    }
    fn on_net_send(&mut self, msg_id: u32, payload: &[u8]) {
        self.deferred.push(DeferredAiAction::OnNetSend {
            msg_id,
            payload: payload.to_vec(),
        });
    }
    fn net_poll_peers(&mut self) -> (u32, Vec<u32>) {
        self.env.mp_poll_peers()
    }
    fn on_achievement_signal(&mut self, signal: AiAchievementSignal) {
        self.deferred
            .push(DeferredAiAction::OnAchievementSignal(signal));
    }
}

/// Value-snapshotted [`AiHost`] used when `&mut TruckCore` and `&mut NativeHostEnv`
/// are both mutably borrowed at the same time (e.g., vehicle/driver/player steps).
pub(crate) struct SplitNativeAiHost {
    game_time: f64,
    time_of_day_hours: f64,
    road_level: i32,
    weather_active_slot: bool,
    weather_wave_scale: f32,
    weather_moon_angle: f64,
    weather_sun_angle: f64,
    fallback_player: Option<PlayerId>,
    way_points: Vec<([f32; 3], Option<VehicleId>)>,
    /// Snapshot of resource `id -> (exists_live, active_module, time_over, health_value)`.
    res_snap: BTreeMap<i32, (bool, bool, bool, f64)>,
    budget_over_threshold: bool,
    /// Shared snapshot of catalog name/cost/fuel lookups.
    catalog_cache: Arc<CatalogAiCache>,
    pub(crate) deferred: Vec<DeferredAiAction>,
}

impl SplitNativeAiHost {
    pub(crate) fn snapshot(core: &TruckCore, env: &NativeHostEnv) -> Self {
        let mut active_by_res: BTreeMap<i32, TruckCarId> = BTreeMap::new();
        for cid in core.vehicles.iter_active() {
            if let Some(v) = core.vehicles.get(cid)
                && v.resource_id >= 0
            {
                active_by_res.entry(v.resource_id).or_insert(cid);
            }
        }
        let free_threshold = VIDEO_MODE_FREE_THRESHOLDS[env.video_mode.min(4)];
        let budget_over_threshold = env.resources.total_bytes >= free_threshold;
        let mut res_snap = BTreeMap::new();
        for entry in env.resources.iter_entries() {
            let live_cid = active_by_res.get(&entry.id).copied();
            let live = live_cid.is_some();
            let active_mod = entry
                .module_name
                .as_deref()
                .and_then(|m| env.resources.module_state(m))
                == Some(ModuleResState::ActiveInScene);
            let time_over = env.resources.total_bytes >= entry.size || budget_over_threshold;
            let health = if let Some(cid) = live_cid {
                core.vehicles
                    .car_health_555500(cid, &core.fleet, &core.cabs)
            } else if entry.data.len() >= 248 {
                f64::from(f32::from_le_bytes([
                    entry.data[244],
                    entry.data[245],
                    entry.data[246],
                    entry.data[247],
                ]))
            } else {
                0.0
            };
            res_snap.insert(entry.id, (live, active_mod, time_over, health));
        }
        let catalog_cache = match &env.catalog_cache {
            Some(c)
                if c.type_costs.len() == core.catalog.types.active_count()
                    && c.model_names.len() == core.catalog.models.active_count() =>
            {
                Arc::clone(c)
            }
            _ => Arc::new(CatalogAiCache::from_catalog(&core.catalog)),
        };
        let live_way_points: Vec<([f32; 3], Option<VehicleId>)> = (0..env.way_points.len())
            .filter_map(|i| env.live_way_point(i))
            .collect();
        Self {
            game_time: env.clock.main_view_time,
            time_of_day_hours: core.weather.active_hour(),
            road_level: env.road_level,
            weather_active_slot: core.weather.active_slot_present,
            weather_wave_scale: core.weather.state.wave_scale,
            weather_moon_angle: core.weather.state.moon_angle,
            weather_sun_angle: core.weather.state.sun_angle,
            fallback_player: core
                .player_view
                .validated_player_car(&core.vehicles)
                .and_then(|car| core.vehicles.get(car)?.player),
            way_points: live_way_points,
            res_snap,
            budget_over_threshold,
            catalog_cache,
            deferred: Vec::new(),
        }
    }
}

impl AiHost for SplitNativeAiHost {
    fn game_time(&self) -> f64 {
        self.game_time
    }
    fn time_of_day_hours(&self) -> f64 {
        self.time_of_day_hours
    }
    fn weather_wave(&self, phase: f64) -> f64 {
        if !self.weather_active_slot {
            return 0.0;
        }
        crate::weather::wave_value(
            self.weather_wave_scale,
            self.weather_moon_angle,
            self.weather_sun_angle,
            phase,
        )
    }
    fn road_level(&self) -> i32 {
        self.road_level
    }
    fn update_switch(&mut self, module: &str, switch: &str, state: i32) {
        self.deferred.push(DeferredAiAction::UpdateSwitch {
            module: module.to_owned(),
            switch: switch.to_owned(),
            state,
        });
    }
    fn show_screen_message(&mut self, message: &str) {
        self.deferred
            .push(DeferredAiAction::ShowScreenMessage(message.to_owned()));
    }
    fn show_event_banner(&mut self, event_id: i32, value: f64, message: &str) {
        self.deferred.push(DeferredAiAction::ShowEventBanner {
            event_id,
            value,
            message: message.to_owned(),
        });
    }
    fn vehicle_exists(&self, vehicle: VehicleId) -> bool {
        self.res_snap
            .get(&(vehicle.raw() as i32))
            .is_some_and(|&(live, _, _, _)| live)
    }
    fn vehicle_load_resource(&mut self, _world: &mut AiWorld, vehicle: VehicleId) {
        self.deferred
            .push(DeferredAiAction::VehicleLoadResource(vehicle));
    }
    fn vehicle_release(&mut self, _world: &mut AiWorld, vehicle: VehicleId) {
        self.deferred
            .push(DeferredAiAction::VehicleRelease(vehicle));
    }
    fn vehicle_value(&self, vehicle: VehicleId) -> f64 {
        self.res_snap
            .get(&(vehicle.raw() as i32))
            .map_or(0.0, |&(_, _, _, val)| val)
    }
    fn vehicle_target_speed(&mut self, _world: &mut AiWorld, _vehicle: VehicleId) -> f64 {
        -1.0
    }
    fn on_present_changed(&mut self, _world: &mut AiWorld, present_id: u32, added: bool) {
        self.deferred
            .push(DeferredAiAction::OnPresentChanged { present_id, added });
    }
    fn on_ai_event(&mut self, _world: &mut AiWorld, player: PlayerId, kind: i32, arg: i64) -> i32 {
        self.deferred
            .push(DeferredAiAction::OnAiEvent { player, kind, arg });
        0
    }
    fn on_diagnostic(&mut self, diag: AiDiagnostic) {
        self.deferred.push(DeferredAiAction::OnDiagnostic(diag));
    }
    fn car_type_index_by_name(&self, name: &str) -> Option<usize> {
        self.catalog_cache.type_names.get(name).copied()
    }
    fn car_model_index_by_name(&self, name: &str) -> Option<usize> {
        self.catalog_cache.model_names.get(name).copied()
    }
    fn car_type_costs(&self, tech_index: usize) -> Option<(f64, f64)> {
        self.catalog_cache
            .type_costs
            .get(tech_index)
            .map(|&(base, cap, _)| (base, cap))
    }
    fn car_type_fuel_factor(&self, tech_index: usize) -> f32 {
        self.catalog_cache
            .type_costs
            .get(tech_index)
            .map_or(0.0, |&(_, _, f)| f)
    }
    fn vehicle_flag_4012(&self, vehicle: VehicleId) -> bool {
        self.res_snap
            .get(&(vehicle.raw() as i32))
            .is_some_and(|&(_, active, _, _)| active)
    }
    fn vehicle_time_over(&self, vehicle: Option<VehicleId>) -> bool {
        if let Some(vid) = vehicle
            && let Some(&(_, _, over, _)) = self.res_snap.get(&(vid.raw() as i32))
        {
            return over;
        }
        self.budget_over_threshold
    }
    fn fallback_camera_player(&self) -> Option<PlayerId> {
        self.fallback_player
    }
    fn on_hud_message(&mut self, message: &str) {
        self.deferred
            .push(DeferredAiAction::OnHudMessage(message.to_owned()));
    }
    fn on_apply_cargo(&mut self, _world: &mut AiWorld) {
        self.deferred.push(DeferredAiAction::OnApplyCargo);
    }
    fn on_road_discovered(&mut self, _kind: i32, _edge_id: i32) {
        self.deferred.push(DeferredAiAction::OnRoadDiscovered);
    }
    fn on_service_sound(&mut self, sound_id: u32) {
        self.deferred
            .push(DeferredAiAction::OnServiceSound(sound_id));
    }
    fn on_ambush_light(&mut self, is_police: bool, light_id: u32, state: i32) {
        self.deferred.push(DeferredAiAction::OnAmbushLight {
            is_police,
            light_id,
            state,
        });
    }
    fn way_point_count(&self) -> usize {
        self.way_points.len()
    }
    fn way_point(&self, index: usize) -> Option<([f32; 3], Option<VehicleId>)> {
        self.way_points.get(index).copied()
    }
    fn on_player_finish_event(
        &mut self,
        _world: &mut AiWorld,
        player: PlayerId,
        info: Option<&FinishEventInfo>,
    ) {
        self.deferred.push(DeferredAiAction::OnPlayerFinish {
            player,
            info: info.copied(),
        });
    }
    fn on_net_send(&mut self, msg_id: u32, payload: &[u8]) {
        self.deferred.push(DeferredAiAction::OnNetSend {
            msg_id,
            payload: payload.to_vec(),
        });
    }
    fn net_poll_peers(&mut self) -> (u32, Vec<u32>) {
        (0, Vec::new())
    }
    fn on_achievement_signal(&mut self, signal: AiAchievementSignal) {
        self.deferred
            .push(DeferredAiAction::OnAchievementSignal(signal));
    }
}
