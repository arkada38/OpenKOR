//! Top-level pure-Rust [`TruckWorld`] aggregate composing [`TruckCore`] and
//! [`AiWorld`] directly in pure Rust (`#![forbid(unsafe_code)]`):
//!
//! - [`TruckCore`]:
//!   - [`CopterManager`] (police helicopters, `RouteStack`, `CopterAxesState`, `ignore_police`)
//!   - [`WeatherRuntime`] (VFS-backed `WeatherSettings`, `WeatherMix`, `WeatherState`, dual-slot presence, water-wind smoother)
//!   - [`CarCatalog`] (owned 80-slot `CarTypeCatalog` + 35-slot `CarModelCatalog`)
//!   - [`ObjectIdPool`] (300-slot `[100..400)` ID allocator)
//!   - [`HistoryRegistry`] (generational `u64`-indexed `HistoryFilter` pool with retail overflow diagnostics)
//!   - [`StartupRuntime`] (`StartupConfig`, 360-entry sine table, 45-slot sound fallback resolution)
//!   - [`SparksPool`] (256-slot intrusive-list spark particle pool)
//! - [`AiWorld`]: complete AI/road/economy/traffic world composed directly so
//!   helicopter road-graph queries and AI weather/catalog queries execute in
//!   pure Rust with zero cross-world C++ callbacks.

use std::collections::BTreeMap;

use openkor_ai::host::{AiDiagnostic, AiHost, FinishEventInfo};
use openkor_ai::ids::{PlayerId, VehicleId};
use openkor_ai::world::AiWorld;
use openkor_math::{Mat3x4, Vec3};
use openkor_scene::FaderList;
use openkor_vfs::{Vfs, VfsError};

use crate::ai_driver::{AiDriverGlobals, AiDriverHost, AiVehicleId};
use crate::cab::{CabFleet, HitchBridge, HitchPairParams};
use crate::catalog::CarCatalog;
use crate::copter::{
    CopterId, CopterManager, CopterScenarioSnapshot, CopterSyncFrame, CopterTuning,
};
use crate::fleet::{MoverFleet, PackedSceneryResource, SpawnMoverParams};
use crate::history::{FilterWindow, HistoryFilter};
use crate::host::{HostNodeHandle, SceneHost, TruckHost};
use crate::ids::{CabId, ModelId, MoverId, TruckCarId};
use crate::object_ids::ObjectIdPool;
use crate::player_view::{
    PlayerControlInput, PlayerFrameOutput, PlayerViewState, StartLightsOutput, VehicleHost,
};
use crate::sparks::{SparkLineSegment, SparksPool};
use crate::startup::{
    StartupConfig, StartupError, VEHICLE_SOUND_SLOT_COUNT, build_sin_table_360,
    resolve_vehicle_sounds,
};
use crate::vehicle::{
    CarModelRuntime, NetVehInHeader, NetVehUnpacked, OraclePlayerCarSnapshot, SpawnVehicleParams,
    VehicleBulletKinematics, VehicleDashSnapshot, VehicleDebugRow, VehicleDrawSnapshot,
    VehicleFleet, VehicleHudLightsSnapshot, VehicleKind, VehicleLampSnapshot, VehicleSoundSnapshot,
    VehicleWaterSnapshot,
};
use crate::weather::{
    WATER_WIND_SMOOTH_INIT, WaterWindLevels, WeatherFrameOutput, WeatherMix, WeatherSettings,
    WeatherState, step_water_wind_level,
};

/// Pointer-free Oracle v2 weather snapshot (`OracleWeatherSnapshot`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct OracleWeatherSnapshot {
    pub has_truck: bool,
    pub truck_hour: f64,
    pub truck_stillness: f32,
}

/// Live weather runtime owned by [`TruckCore`], preserving exact retail
/// dual-slot presence (`6f33ac` active slot vs `7025b8` world slot).
#[derive(Debug, Clone)]
pub struct WeatherRuntime {
    pub settings: WeatherSettings,
    pub mix: WeatherMix,
    pub state: WeatherState,
    pub water_wind_smooth: f64,
    pub active_slot_present: bool,
    pub world_slot_present: bool,
}

impl Default for WeatherRuntime {
    fn default() -> Self {
        Self {
            settings: WeatherSettings::default(),
            mix: WeatherMix::default(),
            state: WeatherState::default(),
            water_wind_smooth: WATER_WIND_SMOOTH_INIT,
            active_slot_present: false,
            world_slot_present: false,
        }
    }
}

impl WeatherRuntime {
    /// Resets `WeatherMix` to default (`[0, 0, 0, 0]`, `u = 1.0`, `v = 1.0`) (`WeaInit_5a73a0`).
    pub fn reset_zone_mix(&mut self) {
        self.mix = WeatherMix::default();
    }

    /// Loads `WEATHER.INI` from a case-insensitive [`Vfs`].
    pub fn load_ini(&mut self, vfs: &dyn Vfs, path: &str) -> Result<(), VfsError> {
        self.settings = WeatherSettings::load_from_vfs(vfs, path)?;
        Ok(())
    }

    /// Initializes the live world weather instance (`WeatherObj_Construct`).
    /// Preserves `demo_mode`, `demo_phase` (`g_wfPhase`), and `no_thunder` across reloads.
    pub fn bind_world_presenter(&mut self) {
        let prev_demo_mode = self.state.demo_mode;
        let prev_demo_phase = self.state.demo_phase;
        let prev_no_thunder = self.state.no_thunder;
        self.state = WeatherState::default();
        self.state.demo_mode = prev_demo_mode;
        self.state.demo_phase = prev_demo_phase;
        self.state.no_thunder = prev_no_thunder;
        self.mix = WeatherMix::default();
        self.world_slot_present = true;
    }

    /// Marks the active weather slot present (`CopterWorld_Setup`: `g_wsWeather6f33ac = w`).
    pub fn bind_active_presenter(&mut self) {
        self.active_slot_present = true;
    }

    /// Clears the world weather slot (`Wea5a73f0_Destruct`: `g_q47_7025b8 = 0`).
    pub fn clear_world_slot(&mut self) {
        self.world_slot_present = false;
    }

    /// Clears the active weather slot (`World_FreeAll` / `Game_StartWorld`: `g_6f33ac = 0`).
    pub fn clear_active_slot(&mut self) {
        self.active_slot_present = false;
    }

    #[inline]
    #[must_use]
    pub fn has_dev_obj(&self) -> bool {
        self.world_slot_present || self.active_slot_present
    }

    /// Executes one full weather frame (`prepare_frame -> apply_sky -> compute_daylight -> advance_frame`).
    pub fn step_frame(
        &mut self,
        dt: f64,
        game_time: f64,
        lightning_flags: u32,
        has_sun_obj: bool,
    ) -> WeatherFrameOutput {
        self.state.step_frame(
            &self.settings,
            &mut self.mix,
            dt,
            game_time,
            lightning_flags,
            has_sun_obj,
        )
    }

    /// Steps water wind smoothing (`Water_Draw`).
    pub fn step_water_wind(&mut self, wave_level88: f64) -> WaterWindLevels {
        let lamp = if self.world_slot_present {
            self.state.lamp_level
        } else {
            0.0
        };
        let out = step_water_wind_level(self.water_wind_smooth, lamp, wave_level88);
        self.water_wind_smooth = out.smooth;
        out
    }

    /// Applies `Set6fb3e8(zone, mix_v)`.
    pub fn set_zone_mix(&mut self, zone: i32, mix_v: f32) {
        self.mix.set_zone_mix(zone, mix_v);
    }

    /// Sets uniform zone across all 4 slots (`Weather_SetUniformZone`).
    pub fn set_uniform_zone(&mut self, zone_idx: i32) {
        self.mix.zones = [zone_idx as u32; 4];
        self.mix.u = 0.0;
        self.mix.v = 0.0;
    }

    #[must_use]
    pub fn oracle_snapshot(&self) -> OracleWeatherSnapshot {
        OracleWeatherSnapshot {
            has_truck: self.active_slot_present,
            truck_hour: if self.active_slot_present {
                self.state.hour
            } else {
                0.0
            },
            truck_stillness: if self.active_slot_present {
                self.state.stillness
            } else {
                0.0
            },
        }
    }

    #[must_use]
    pub fn active_hour(&self) -> f64 {
        if self.active_slot_present {
            self.state.hour
        } else {
            0.0
        }
    }

    #[must_use]
    pub fn active_sun_angle(&self) -> f64 {
        if self.active_slot_present {
            self.state.sun_angle
        } else {
            0.0
        }
    }

    #[must_use]
    pub fn active_wave_scale(&self) -> f32 {
        if self.active_slot_present {
            self.state.wave_scale
        } else {
            0.0
        }
    }

    #[must_use]
    pub fn active_brightness(&self) -> f32 {
        if self.active_slot_present {
            self.state.brightness
        } else {
            0.0
        }
    }

    #[must_use]
    pub fn active_stillness(&self) -> f32 {
        if self.active_slot_present {
            self.state.stillness
        } else {
            0.0
        }
    }

    pub fn set_active_cricket_gain(&mut self, gain: f32) {
        if self.active_slot_present {
            self.state.cricket_gain = gain;
        }
    }

    pub fn set_active_fog_flag(&mut self, flag: i32) {
        if self.active_slot_present {
            self.state.fog_flag = flag;
        }
    }

    pub fn set_schedule(&mut self, hour: f64, freq: f64, day_len: f64, sun_period: f64) {
        self.state.set_schedule(hour, freq, day_len, sun_period);
    }

    pub fn set_wave_scale(&mut self, wave_scale: f32) {
        self.state.wave_scale = wave_scale;
    }

    pub fn set_demo_mode(&mut self, demo_mode: bool) {
        self.state.demo_mode = demo_mode;
    }

    pub fn update_flags(&mut self, and_mask: u32, or_mask: u32) {
        self.state.flags = (self.state.flags & and_mask) | or_mask;
    }

    #[must_use]
    pub fn active_wave_value(&self, phase: f64) -> f64 {
        if self.active_slot_present {
            self.state.wave_value(phase)
        } else {
            0.0
        }
    }

    #[must_use]
    pub fn world_lamp_level(&self) -> f32 {
        if self.world_slot_present {
            self.state.lamp_level
        } else {
            0.0
        }
    }

    #[must_use]
    pub fn world_brightness(&self) -> f32 {
        if self.world_slot_present {
            self.state.brightness
        } else {
            0.0
        }
    }

    #[must_use]
    pub fn world_stillness(&self) -> f32 {
        if self.world_slot_present {
            self.state.stillness
        } else {
            0.0
        }
    }

    #[must_use]
    pub fn world_sky_rgb(&self) -> Option<([f32; 3], f32)> {
        if self.world_slot_present {
            Some((self.state.sky_rgb, self.state.brightness))
        } else {
            None
        }
    }

    #[must_use]
    pub fn world_wave_value(&self, phase: f64) -> f64 {
        if self.world_slot_present {
            self.state.wave_value(phase)
        } else {
            0.0
        }
    }

    #[must_use]
    pub fn dev_hour(&self) -> f64 {
        if self.has_dev_obj() {
            self.state.hour
        } else {
            0.0
        }
    }

    pub fn dev_set_hour(&mut self, hour: f64) {
        if self.has_dev_obj() {
            self.state.hour = hour;
        }
    }

    /// Evaluates a strictly presentation-only [`WeatherFrameOutput`] with optional time-of-day
    /// (`0..24`) and rain/weather intensity (`0..1`) overrides on a temporary clone, leaving
    /// simulation weather state and RNG completely untouched (Photo Mode / Cutscenes, DEV-044/045).
    #[must_use]
    pub fn preview_presentation_weather(
        &self,
        hour_override: Option<f64>,
        weather_level_override: Option<f32>,
        main_view_time: f64,
    ) -> (WeatherFrameOutput, f64, f32) {
        let mut tmp = self.clone();
        if let Some(h) = hour_override
            && h.is_finite()
        {
            tmp.state.hour = h.rem_euclid(24.0);
        }
        if let Some(lvl) = weather_level_override
            && lvl.is_finite()
        {
            let clamped = lvl.clamp(0.0, 1.0);
            let s = (f64::from(clamped) * 2.0 - 1.0).clamp(-1.0, 1.0);
            tmp.state.wave_scale = 0.5;
            tmp.state.moon_angle = 0.0;
            tmp.state.sun_angle = s.asin() + core::f64::consts::FRAC_PI_2;
        }
        let eff_hour = tmp.state.hour;
        let out = tmp.step_frame(0.0, main_view_time, 0, true);
        let wave = tmp.state.wave_value(0.0) as f32;
        (out, eff_hour, wave)
    }

    #[must_use]
    pub fn dev_day_len(&self) -> f64 {
        if self.has_dev_obj() {
            self.state.day_len
        } else {
            0.0
        }
    }

    pub fn dev_set_day_len(&mut self, day_len: f64) {
        if self.has_dev_obj() {
            self.state.day_len = day_len;
        }
    }

    #[must_use]
    pub fn dev_sun_angle(&self) -> f64 {
        if self.has_dev_obj() {
            self.state.sun_angle
        } else {
            0.0
        }
    }

    #[must_use]
    pub fn dev_wave_value(&self, phase: f64) -> f64 {
        if self.has_dev_obj() {
            self.state.wave_value(phase)
        } else {
            0.0
        }
    }

    pub fn dev_set_wave_override(&mut self, wave_scale: f32, moon_angle: f64, sun_angle: f64) {
        if self.has_dev_obj() {
            self.state.wave_scale = wave_scale;
            self.state.moon_angle = moon_angle;
            self.state.sun_angle = sun_angle;
        }
    }

    pub fn dev_freeze_wave(&mut self, sun_angle: f64) {
        if self.has_dev_obj() {
            self.state.sun_angle = sun_angle;
            self.state.moon_angle = 0.0;
        }
    }

    #[must_use]
    pub fn zone_index(&self) -> i32 {
        self.mix.zones[2] as i32
    }
}

/// Deterministic generational `u64`-indexed registry of [`HistoryFilter`] instances.
#[derive(Debug, Default)]
pub struct HistoryRegistry {
    next_handle: u64,
    filters: BTreeMap<u64, HistoryFilter>,
}

impl HistoryRegistry {
    pub fn create(
        &mut self,
        primary: FilterWindow,
        length: f32,
        blend: Option<FilterWindow>,
        default_val_bits: u32,
    ) -> Option<u64> {
        let hf = HistoryFilter::new(primary, length, blend, default_val_bits)?;
        self.next_handle = self.next_handle.wrapping_add(1).max(1);
        let handle = self.next_handle;
        self.filters.insert(handle, hf);
        Some(handle)
    }

    pub fn destroy(&mut self, handle: u64) -> bool {
        self.filters.remove(&handle).is_some()
    }

    pub fn fill(&mut self, handle: u64, time_bits: u32, value_bits: u32) -> bool {
        let Some(hf) = self.filters.get_mut(&handle) else {
            return false;
        };
        hf.fill(time_bits, value_bits);
        true
    }

    #[must_use]
    pub fn filter_value(&self, handle: u64, game_time: f64) -> f32 {
        let Some(hf) = self.filters.get(&handle) else {
            return 0.0;
        };
        hf.filter_value(game_time)
    }

    /// Records a sample; returns `Ok(())` on success or `Err(diagnostic_msg)` on overflow.
    /// `on_overflow_times` is invoked only on overflow to avoid extra FFI calls on the hot path.
    pub fn record(
        &mut self,
        handle: u64,
        main_view_time: f64,
        value_bits: u32,
        name: &str,
        on_overflow_times: impl FnOnce() -> (f64, f64),
    ) -> Result<(), String> {
        let Some(hf) = self.filters.get_mut(&handle) else {
            return Ok(());
        };
        if hf.record(main_view_time, value_bits) {
            return Ok(());
        }
        let (main_view_dt, game_time) = on_overflow_times();
        let now = main_view_time as f32;
        let vf = f32::from_bits(value_bits);
        let n = hf.count();
        let mut msg = format!(
            "History overflow: val={} name={} n={} span={} dt={} now={} t={}\n",
            f64::from(vf),
            name,
            n,
            f64::from(hf.span()),
            main_view_dt,
            f64::from(now),
            game_time,
        );
        let times = hf.times();
        let vals = hf.values();
        for i in 0..(n / 2) {
            let f0 = f32::from_bits(vals[2 * i]);
            let f1 = f32::from_bits(vals[2 * i + 1]);
            msg.push_str(&format!(
                "[{}]=({},{}) [{}]=({},{})\n",
                2 * i,
                f64::from(times[2 * i]),
                f64::from(f0),
                2 * i + 1,
                f64::from(times[2 * i + 1]),
                f64::from(f1),
            ));
        }
        if (n & 1) != 0 {
            let fl = f32::from_bits(vals[n - 1]);
            msg.push_str(&format!(
                "[{}]=({},{})\n",
                n - 1,
                f64::from(times[n - 1]),
                f64::from(fl),
            ));
        }
        Err(msg)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.filters.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.filters.is_empty()
    }
}

/// Live startup configuration & sine table owned by [`TruckCore`].
#[derive(Debug, Clone)]
pub struct StartupRuntime {
    pub config: Option<StartupConfig>,
    pub sin_table_360: [f32; 360],
}

impl Default for StartupRuntime {
    fn default() -> Self {
        Self {
            config: None,
            sin_table_360: build_sin_table_360(),
        }
    }
}

impl StartupRuntime {
    pub fn load_ini(&mut self, vfs: &dyn Vfs, path: &str) -> Result<&StartupConfig, StartupError> {
        let cfg = StartupConfig::load_from_vfs(vfs, path)?;
        self.config = Some(cfg);
        Ok(self.config.as_ref().expect("just inserted"))
    }

    pub fn init_sin_table_360(&mut self) -> &[f32; 360] {
        self.sin_table_360 = build_sin_table_360();
        &self.sin_table_360
    }

    pub fn resolve_vehicle_sounds<T: Copy>(
        &self,
        find: impl FnMut(&str) -> Option<T>,
    ) -> [Option<T>; VEHICLE_SOUND_SLOT_COUNT] {
        resolve_vehicle_sounds(find)
    }
}

/// Non-AI truck world-core state stored disjointly from [`AiWorld`] inside
/// [`TruckWorld`], enabling zero-`unsafe` split borrows and sound dual-pointer
/// FFI re-entrancy.
#[derive(Debug, Default)]
pub struct TruckCore {
    pub copters: CopterManager,
    pub weather: WeatherRuntime,
    pub catalog: CarCatalog,
    pub id_pool: ObjectIdPool,
    pub fleet: MoverFleet,
    pub cabs: CabFleet,
    pub vehicles: VehicleFleet,
    pub player_view: PlayerViewState,
    pub ai_drivers: AiDriverGlobals,
    pub histories: HistoryRegistry,
    pub startup: StartupRuntime,
}

impl TruckCore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    // --- Police Helicopter Operations ---

    pub fn set_copter_tuning(&mut self, tuning: CopterTuning) {
        self.copters.tuning = tuning;
    }

    pub fn copter_create<H: TruckHost>(
        &mut self,
        room: HostNodeHandle,
        mat: Mat3x4,
        param92: i32,
        ai: &AiWorld,
        host: &mut H,
    ) -> CopterId {
        self.copters.create(room, mat, param92, ai, host)
    }

    pub fn copter_destroy(&mut self, id: CopterId) -> bool {
        self.copters.destroy(id)
    }

    #[must_use]
    pub fn copter_has_failed(&self, id: CopterId) -> bool {
        self.copters.get(id).is_none_or(|c| c.failed)
    }

    pub fn copter_reset_kinematics(&mut self, id: CopterId) {
        if let Some(c) = self.copters.get_mut(id) {
            c.reset_kinematics();
        }
    }

    pub fn copter_clear_axes(&mut self, id: CopterId) {
        if let Some(c) = self.copters.get_mut(id) {
            c.clear_axes();
        }
    }

    pub fn copter_set_matrix(&mut self, id: CopterId, room: HostNodeHandle, mat: Mat3x4) {
        if let Some(c) = self.copters.get_mut(id) {
            c.set_matrix(room, mat);
        }
    }

    pub fn copter_set_vel(&mut self, id: CopterId, vel: Vec3) {
        if let Some(c) = self.copters.get_mut(id) {
            c.vel = vel;
        }
    }

    pub fn copter_set_ang_vel(&mut self, id: CopterId, ang_vel: Vec3) {
        if let Some(c) = self.copters.get_mut(id) {
            c.ang_vel = ang_vel;
        }
    }

    pub fn copter_set_car_body(&mut self, id: CopterId, body: Option<MoverId>) {
        if let Some(c) = self.copters.get_mut(id) {
            c.car_body = body;
        }
    }

    pub fn copter_mark_flag_3488(&mut self, id: CopterId) {
        if let Some(c) = self.copters.get_mut(id) {
            c.flag_3488 = 1;
        }
    }

    pub fn copter_set_state<H: TruckHost>(&mut self, id: CopterId, new_state: i32, host: &mut H) {
        let now = host.game_time();
        if let Some(c) = self.copters.get_mut(id) {
            c.set_state(new_state, now);
        }
    }

    pub fn copter_chase_6<H: TruckHost>(
        &mut self,
        id: CopterId,
        target: Option<TruckCarId>,
        host: &mut H,
    ) {
        if target.is_none() {
            return;
        }
        let now = host.game_time();
        if let Some(c) = self.copters.get_mut(id) {
            c.chase_6(target, now);
        }
    }

    pub fn copter_chase_7<H: TruckHost>(
        &mut self,
        id: CopterId,
        target: Option<TruckCarId>,
        host: &mut H,
    ) {
        if target.is_none() {
            return;
        }
        let now = host.game_time();
        if let Some(c) = self.copters.get_mut(id) {
            c.chase_7(target, now);
        }
    }

    pub fn copter_chase_10<H: TruckHost>(
        &mut self,
        id: CopterId,
        target: Option<TruckCarId>,
        host: &mut H,
    ) {
        if target.is_none() {
            return;
        }
        let now = host.game_time();
        if let Some(c) = self.copters.get_mut(id) {
            c.chase_10(target, now);
        }
    }

    pub fn copter_command<H: TruckHost>(&mut self, id: CopterId, cmd: i32, arg: i32, host: &mut H) {
        let Some(c) = self.copters.get_mut(id) else {
            return;
        };
        let found = if arg == 0 {
            c.nearest_visible(1, 0, &self.vehicles, &self.fleet, host)
        } else {
            c.nearest_visible(0, arg, &self.vehicles, &self.fleet, host)
        };
        if found.is_some() || cmd == 11 {
            let now = host.game_time();
            c.set_state(cmd, now);
        }
    }

    pub fn copter_find_lights<H: TruckHost>(
        &mut self,
        id: CopterId,
        model: HostNodeHandle,
        host: &mut H,
    ) {
        if let Some(c) = self.copters.get_mut(id) {
            c.find_lights(model, host);
        }
    }

    pub fn copter_update_lights<H: TruckHost>(&mut self, id: CopterId, host: &mut H) {
        let hour_i = self.weather.active_hour() as i32;
        if let Some(c) = self.copters.get_mut(id) {
            c.update_lights(hour_i, host);
        }
    }

    /// Runs the full retail `Copter_UpdateAll` pipeline with direct `&AiWorld`
    /// road queries, direct `VehicleFleet`/`MoverFleet`/`CabFleet` reads, and
    /// sound dual-pointer re-entrancy across `on_radio_command` and `bullet_fly`.
    pub fn copter_update_all<H: TruckHost>(
        &mut self,
        id: CopterId,
        ai: &mut AiWorld,
        host: &mut H,
    ) {
        // 1. Check failed & refresh followed target (`Copter_UpdateAll` prelude).
        {
            let Some(c) = self.copters.get_mut(id) else {
                return;
            };
            if c.failed {
                return;
            }
            if let Some(target) = c.target {
                if let Some(v) = self.vehicles.get(target) {
                    c.target = Some(target);
                    c.target_trailer = if v.kind == VehicleKind::Tractor {
                        v.hitch_partner
                    } else {
                        None
                    };
                } else {
                    c.target = None;
                    c.target_trailer = None;
                }
            }
        }

        // 2. Copter_Warnings (phase 1 -> re-entrant radio -> phase 2).
        let player_car = self.player_view.validated_player_car(&self.vehicles);
        let (warn_st, warn_car) = {
            let Some(c) = self.copters.get_mut(id) else {
                return;
            };
            c.prepare_warnings(player_car, &self.vehicles, &self.fleet, &self.cabs, host)
        };
        let radio_count = warn_st.radio_cmd_count.clamp(0, 4) as usize;
        for &cmd in warn_st.radio_cmds.iter().take(radio_count) {
            host.on_radio_command(self, ai, cmd);
        }
        if let Some(c) = self.copters.get_mut(id) {
            c.finish_warnings(&warn_st, warn_car, &mut self.vehicles, host);
        } else {
            return;
        }

        // 3. Copter_Frame, Copter_FindLanding, Copter_Step, Copter_FlightStep.
        let tuning = self.copters.tuning;
        if let Some(c) = self.copters.get_mut(id) {
            c.step_frame(&tuning, &self.vehicles, &self.fleet, ai, host);
            c.step_find_landing(ai, host);
            c.step_autopilot(&tuning, host);
            c.step_flight(&tuning, host);
        } else {
            return;
        }

        // 4. Copter_UpdateWarning (phase 1 turret -> re-entrant bullet_fly -> phase 2 switches).
        let shot = self
            .copters
            .get_mut(id)
            .and_then(|c| c.prepare_turret_fire(&self.vehicles, &self.fleet, host));
        if let Some((room, muzzle, aim_end, skip_body)) = shot {
            host.bullet_fly(self, ai, room, muzzle, aim_end, skip_body, 2.0);
        }
        if let Some(c) = self.copters.get_mut(id) {
            c.finish_warning_switches(host);
        }
    }

    #[must_use]
    pub fn copter_mode(&self, id: CopterId) -> i32 {
        self.copters.get(id).map_or(0, |c| c.mode)
    }

    #[must_use]
    pub fn copter_target(&self, id: CopterId) -> Option<TruckCarId> {
        self.copters.get(id).and_then(|c| c.target)
    }

    #[must_use]
    pub fn copter_speed_tag(&self, id: CopterId) -> i32 {
        self.copters.get(id).map_or(0, |c| c.speed_tag())
    }

    #[must_use]
    pub fn copter_velocity(&self, id: CopterId) -> Vec3 {
        self.copters.get(id).map_or(Vec3::ZERO, |c| c.vel)
    }

    #[must_use]
    pub fn copter_sync_frame(&self, id: CopterId) -> Option<CopterSyncFrame> {
        self.copters.get(id).map(|c| c.sync_frame())
    }

    #[must_use]
    pub fn copter_scenario_snapshot(&self, id: CopterId) -> Option<CopterScenarioSnapshot> {
        self.copters.get(id).map(|c| c.scenario_snapshot())
    }

    pub fn set_ignore_police(&mut self, ignore: bool) {
        self.copters.ignore_police = ignore;
    }

    #[must_use]
    pub fn ignore_police(&self) -> bool {
        self.copters.ignore_police
    }

    // --- History Operations ---

    pub fn history_record<H: TruckHost>(
        &mut self,
        handle: u64,
        value_bits: u32,
        name: &str,
        host: &mut H,
    ) {
        let mv_time = host.main_view_time();
        if let Err(msg) = self
            .histories
            .record(handle, mv_time, value_bits, name, || {
                (host.main_view_dt(), host.game_time())
            })
        {
            host.fatal(&msg);
        }
    }

    // --- Owned MoverFleet Cross-Subsystem Split-Borrow Entry Points ---

    pub fn spawn_mover<H: SceneHost>(
        &mut self,
        params: &SpawnMoverParams,
        host: &mut H,
    ) -> MoverId {
        self.fleet.spawn_body(params, &mut self.id_pool, host)
    }

    pub fn destroy_mover(&mut self, id: MoverId) -> bool {
        self.fleet.destroy_body(id, &mut self.id_pool)
    }

    pub fn parked_setup<H: SceneHost>(
        &mut self,
        id: MoverId,
        model_id: ModelId,
        parked_mode: i32,
        host: &mut H,
    ) -> bool {
        self.fleet
            .parked_setup(id, model_id, parked_mode, &self.catalog, host)
    }

    pub fn car_set_model<H: SceneHost>(
        &mut self,
        id: MoverId,
        model_id: ModelId,
        sub_slot: i32,
        host: &mut H,
    ) -> bool {
        self.fleet
            .car_set_model(id, model_id, sub_slot, &self.catalog, host)
    }

    #[must_use]
    pub fn pack_parked_car_resource(
        &self,
        id: MoverId,
        room_name: &str,
    ) -> Option<PackedSceneryResource> {
        self.fleet
            .pack_parked_car_resource(id, room_name, &self.catalog)
    }

    #[must_use]
    pub fn pack_scenery_body_resource(
        &self,
        id: MoverId,
        room_name: &str,
    ) -> Option<PackedSceneryResource> {
        self.fleet
            .pack_scenery_body_resource(id, room_name, &self.catalog)
    }

    // --- Owned CabFleet Cross-Subsystem Split-Borrow Entry Points ---

    pub fn spawn_cab<H: SceneHost>(
        &mut self,
        owner_room: HostNodeHandle,
        init_mat: Mat3x4,
        car_type: i32,
        body_frame: Mat3x4,
        body_owner: Option<MoverId>,
        host: &mut H,
    ) -> CabId {
        self.cabs.spawn_cab(
            owner_room,
            init_mat,
            car_type,
            body_frame,
            body_owner,
            &self.catalog,
            &mut self.histories,
            &self.startup,
            host,
        )
    }

    pub fn destroy_cab(&mut self, id: CabId) -> bool {
        self.cabs.destroy_cab(id, &mut self.histories)
    }

    pub fn cab_state_step<H: SceneHost>(&mut self, id: CabId, host: &mut H) -> i32 {
        self.cabs
            .state_step(id, &self.catalog, &mut self.histories, &self.startup, host)
    }

    pub fn cab_check_damage<H: SceneHost>(&mut self, id: CabId, host: &mut H) {
        self.cabs.check_damage(id, &self.startup, host);
    }

    pub fn cab_drive_step<H: SceneHost>(&mut self, id: CabId, host: &mut H) {
        self.cabs
            .car_drive_step(id, &self.catalog, &mut self.histories, &self.startup, host);
    }

    pub fn cab_pedal_step<H: SceneHost>(&mut self, id: CabId, host: &mut H) {
        self.cabs
            .pedal_step(id, &self.catalog, &mut self.histories, &self.startup, host);
    }

    pub fn cab_start_engine<H: SceneHost>(&mut self, id: CabId, host: &mut H) {
        self.cabs.start_engine(id, &mut self.histories, host);
    }

    pub fn cab_update_tach<H: SceneHost>(&mut self, id: CabId, rpm: f32, host: &mut H) {
        self.cabs.update_tach(id, rpm, &mut self.histories, host);
    }

    pub fn cab_solve_hitch<H: SceneHost, B: HitchBridge<H>>(
        &mut self,
        tractor_cab: CabId,
        trailer_cab: CabId,
        pair: &HitchPairParams,
        hitch_state: &mut i64,
        host: &mut H,
        bridge: &mut B,
    ) -> bool {
        self.cabs.solve_hitch(
            tractor_cab,
            trailer_cab,
            pair,
            hitch_state,
            &self.catalog,
            &mut self.histories,
            &self.startup,
            host,
            bridge,
        )
    }
}

/// Read-only [`AiHost`] borrow used inside `TruckAiHost::vehicle_target_speed`
/// so `ai_car_target_speed_direct` can read `&TruckCore` without aliasing `&mut TruckCore`.
struct ReadOnlyTruckAiHost<'a, H: TruckHost> {
    core: &'a TruckCore,
    host: &'a mut H,
}

impl<H: TruckHost> AiHost for ReadOnlyTruckAiHost<'_, H> {
    fn game_time(&self) -> f64 {
        self.host.ai_game_time()
    }
    fn time_of_day_hours(&self) -> f64 {
        self.core.weather.active_hour()
    }
    fn weather_wave(&self, phase: f64) -> f64 {
        self.core.weather.active_wave_value(phase)
    }
    fn road_level(&self) -> i32 {
        self.host.road_level()
    }
    fn update_switch(&mut self, module: &str, switch: &str, state: i32) {
        self.host.update_switch(module, switch, state);
    }
    fn show_screen_message(&mut self, message: &str) {
        self.host.show_screen_message(message);
    }
    fn show_event_banner(&mut self, event_id: i32, value: f64, message: &str) {
        self.host.show_event_banner(event_id, value, message);
    }
    fn vehicle_exists(&self, vehicle: VehicleId) -> bool {
        self.core
            .vehicles
            .vehicle_exists_by_res_id(vehicle.raw() as i32)
    }
    fn vehicle_load_resource(&mut self, _world: &mut AiWorld, _vehicle: VehicleId) {}
    fn vehicle_release(&mut self, _world: &mut AiWorld, _vehicle: VehicleId) {}
    fn vehicle_value(&self, vehicle: VehicleId) -> f64 {
        let res_id = vehicle.raw() as i32;
        if let Some(id) = self.core.vehicles.find_by_resource_id(res_id) {
            return self
                .core
                .vehicles
                .car_health_555500(id, &self.core.fleet, &self.core.cabs);
        }
        let Some((_, raw)) = self.host.read_resource_entry(res_id) else {
            return 0.0;
        };
        if raw.len() < 248 {
            return 0.0;
        }
        f64::from(f32::from_le_bytes([raw[244], raw[245], raw[246], raw[247]]))
    }
    fn vehicle_target_speed(&mut self, _world: &mut AiWorld, _vehicle: VehicleId) -> f64 {
        -1.0
    }
    fn on_present_changed(&mut self, _world: &mut AiWorld, _present_id: u32, _added: bool) {}
    fn on_ai_event(
        &mut self,
        _world: &mut AiWorld,
        _player: PlayerId,
        _kind: i32,
        _arg: i64,
    ) -> i32 {
        0
    }
    fn on_diagnostic(&mut self, diag: AiDiagnostic) {
        self.host.on_diagnostic(diag);
    }
    fn car_type_index_by_name(&self, name: &str) -> Option<usize> {
        self.core.catalog.find_type_by_name(name)
    }
    fn car_model_index_by_name(&self, name: &str) -> Option<usize> {
        self.core.catalog.find_model_by_name(name)
    }
    fn car_type_costs(&self, tech_index: usize) -> Option<(f64, f64)> {
        self.core.catalog.type_costs(tech_index)
    }
    fn car_type_fuel_factor(&self, tech_index: usize) -> f32 {
        self.core.catalog.type_fuel_factor(tech_index)
    }
    fn vehicle_flag_4012(&self, vehicle: VehicleId) -> bool {
        self.host.vehicle_flag_4012(vehicle)
    }
    fn vehicle_time_over(&self, vehicle: Option<VehicleId>) -> bool {
        self.host.vehicle_time_over(vehicle)
    }
    fn fallback_camera_player(&self) -> Option<PlayerId> {
        let car = self
            .core
            .player_view
            .validated_player_car(&self.core.vehicles)?;
        self.core.vehicles.get(car)?.player
    }
    fn on_sys_log(&mut self, label: &str, value: i32) {
        self.host.sys_log(label, value);
    }

    fn on_achievement_signal(&mut self, signal: openkor_ai::AiAchievementSignal) {
        self.host.on_achievement_signal(signal);
    }
}

impl TruckCore {
    /// Executes retail `Vehicle_FrameStep` (vcall 14) including `CabDispatchKind::AiDriver`
    /// (`ai_driver_step`) and live copter sync frame lookup.
    pub fn vehicle_frame_step_with_driver<
        H: TruckHost + VehicleHost + crate::ai_driver::AiDriverHost,
    >(
        &mut self,
        id: TruckCarId,
        ai: &mut AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) {
        if let Some(cid) = self
            .vehicles
            .get(id)
            .and_then(|v| (v.in_mode_10924 == 5).then_some(v.copter).flatten())
        {
            self.copter_update_all(cid, ai, host);
        }
        let copter_sync = self
            .vehicles
            .get(id)
            .and_then(|v| v.copter)
            .and_then(|cid| self.copter_sync_frame(cid));
        let ignore_police = self.copters.ignore_police;
        if self.vehicles.prepare_ai_driver_frame_step(
            id,
            &mut self.fleet,
            &mut self.cabs,
            &self.catalog,
            &self.startup,
            ai,
            host,
        ) {
            crate::ai_driver::ai_driver_step(
                self,
                ai,
                crate::ai_driver::AiVehicleId::from(id),
                ai_host,
                host,
            );
            self.vehicles.vehicle_frame_step_after_driver(
                id,
                copter_sync,
                ignore_police,
                &mut self.fleet,
                &mut self.cabs,
                &self.catalog,
                &self.weather,
                &mut self.histories,
                &self.startup,
                ai,
                ai_host,
                host,
            );
        } else {
            self.vehicles.vehicle_frame_step(
                id,
                copter_sync,
                ignore_police,
                &mut self.fleet,
                &mut self.cabs,
                &self.catalog,
                &self.weather,
                &mut self.histories,
                &self.startup,
                ai,
                ai_host,
                host,
            );
        }
    }

    /// Executes full retail `Car_Step` (`car_step_pre` -> vcall 14 `vehicle_frame_step_with_driver` -> `car_step_post`).
    pub fn car_step_with_driver<H: TruckHost + VehicleHost + crate::ai_driver::AiDriverHost>(
        &mut self,
        id: TruckCarId,
        ai: &mut AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) -> (bool, u32) {
        let Some(out_flags) = self.vehicles.car_step_pre(
            id,
            &mut self.fleet,
            &mut self.cabs,
            &self.catalog,
            ai,
            host,
        ) else {
            return (false, 0);
        };
        self.vehicle_frame_step_with_driver(id, ai, ai_host, host);
        self.vehicles.car_step_post(
            id,
            out_flags,
            &mut self.fleet,
            &self.cabs,
            ai,
            ai_host,
            host,
        )
    }

    /// Executes full retail `CarBody_Step` (`not_towed`, sleep/rest OR `car_step_with_driver` -> `car_54ef20` -> `car_after_physics`,
    /// gate bonus, sleep cache, history ring).
    pub fn car_body_step_with_driver<
        H: TruckHost + VehicleHost + crate::ai_driver::AiDriverHost,
    >(
        &mut self,
        id: TruckCarId,
        player_car: Option<TruckCarId>,
        ai: &mut AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) -> bool {
        let Some((not_towed, body_id, cab_id, player_opt)) = self
            .vehicles
            .get(id)
            .map(|v| (v.not_towed_20936, v.body, v.cab, v.player))
        else {
            return false;
        };
        if not_towed == 0 {
            return false;
        }
        let frame_dt = TruckHost::frame_time(host) as f32;
        if self
            .vehicles
            .car_can_sleep(id, &self.fleet, &self.cabs, frame_dt)
        {
            // Retail `CarBody_Step` (`vehicle.cpp:3966-3968`): sets `pending_skip_10112 = 1`
            // and dispatches cab vtable[0], which runs `ai_driver_step` -> `take_mode` for
            // AI-driven cabs so sleeping AI cars still update throttle/brake/steer and wake up.
            let sleep_cab = if let Some(cid) = cab_id
                && self
                    .vehicles
                    .get(id)
                    .is_some_and(|v| v.cab_dispatch == crate::vehicle::CabDispatchKind::AiDriver)
            {
                if let Some(cab) = self.cabs.get_mut(cid) {
                    cab.engine.pending_skip_10112 = 1;
                }
                crate::ai_driver::ai_driver_step(
                    self,
                    ai,
                    crate::ai_driver::AiVehicleId::from(id),
                    ai_host,
                    host,
                );
                None
            } else {
                cab_id
            };
            self.vehicles.car_body_step_sleep(
                id,
                body_id,
                sleep_cab,
                &mut self.fleet,
                &mut self.cabs,
                &self.catalog,
                &mut self.histories,
                &self.startup,
                host,
            );
        } else {
            let (ok, flags) = self.car_step_with_driver(id, ai, ai_host, host);
            if ok {
                self.vehicles.car_54ef20(
                    id,
                    flags,
                    &mut self.fleet,
                    &mut self.cabs,
                    Some(&mut self.copters),
                    &self.catalog,
                    &self.startup,
                    ai,
                    ai_host,
                    host,
                );
                self.vehicles.car_after_physics(
                    id,
                    &mut self.fleet,
                    &self.cabs,
                    Some(&mut self.copters),
                    &self.weather,
                    ai,
                    ai_host,
                    host,
                );
            }
            self.vehicles.car_body_step_post_awake(
                id,
                player_car,
                body_id,
                cab_id,
                player_opt,
                &mut self.fleet,
                &self.cabs,
                ai,
            );
        }
        let need_lamp_shadows = self.vehicles.take_lamp_shadow_dirty(id);
        self.vehicles
            .vehicle_record_history(id, &self.fleet, &self.cabs, host);
        need_lamp_shadows
    }

    /// Executes full retail `Car_55edf0` (trailer brake hold + `car_body_step_with_driver`).
    pub fn car_55edf0_with_driver<H: TruckHost + VehicleHost + crate::ai_driver::AiDriverHost>(
        &mut self,
        id: TruckCarId,
        player_car: Option<TruckCarId>,
        ai: &mut AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) -> bool {
        if let Some(cid) = self.vehicles.get(id).and_then(|v| v.cab)
            && let Some(cab) = self.cabs.get_mut(cid)
        {
            cab.engine.brake_key_10006 = 1;
            cab.engine.pedal_brake_10000 = 1.0;
        }
        self.car_body_step_with_driver(id, player_car, ai, ai_host, host)
    }

    /// Executes full retail `Tractor_Frame` (`car_body_step_with_driver` when unhitched;
    /// hitch alignment + `car_step_with_driver` x2 + `tractor_move` + `car_after_physics` x2 when hitched).
    pub fn tractor_frame_with_driver<
        H: TruckHost + VehicleHost + crate::ai_driver::AiDriverHost,
    >(
        &mut self,
        tractor: TruckCarId,
        player_car: Option<TruckCarId>,
        ai: &mut AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) -> (bool, Option<TruckCarId>) {
        let Some(trailer_opt) = self.vehicles.get(tractor).map(|v| v.hitch_partner) else {
            return (false, None);
        };
        let Some(trailer) = trailer_opt else {
            if let Some(v) = self.vehicles.get_mut(tractor) {
                v.net_flags_10164 &= !0x20000;
            }
            let need = self.car_body_step_with_driver(tractor, player_car, ai, ai_host, host);
            return (need, None);
        };
        let run_convoy_ai = self.vehicles.get(tractor).and_then(|tr| {
            let tr_cab = tr.cab?;
            let pl = tr.player?;
            let cab = self.cabs.get(tr_cab)?;
            (cab.substep.mode_9784 == 3
                && cab.engine.is_player_10048 == 0
                && ai.player_kind(pl) == 8)
                .then_some(tr_cab)
        });
        if let Some(tr_cab) = run_convoy_ai {
            if let Some(cab) = self.cabs.get_mut(tr_cab) {
                cab.engine.pending_skip_10112 = 1;
            }
            crate::ai_driver::ai_driver_step(
                self,
                ai,
                crate::ai_driver::AiVehicleId::from(tractor),
                ai_host,
                host,
            );
        }
        let Some(should_detach) = self.vehicles.tractor_frame_hitched_pre(
            tractor,
            trailer,
            &mut self.fleet,
            &mut self.cabs,
            &self.catalog,
            &mut self.histories,
            &self.startup,
            host,
        ) else {
            return (false, None);
        };
        if should_detach {
            let (ok_tr, fl_tr) = self.car_step_with_driver(tractor, ai, ai_host, host);
            if ok_tr {
                self.vehicles.car_54ef20(
                    tractor,
                    fl_tr,
                    &mut self.fleet,
                    &mut self.cabs,
                    Some(&mut self.copters),
                    &self.catalog,
                    &self.startup,
                    ai,
                    ai_host,
                    host,
                );
                self.vehicles.car_after_physics(
                    tractor,
                    &mut self.fleet,
                    &self.cabs,
                    Some(&mut self.copters),
                    &self.weather,
                    ai,
                    ai_host,
                    host,
                );
            }
            self.vehicles.tractor_detach_restore_kinematics(
                tractor,
                trailer,
                &mut self.fleet,
                &mut self.cabs,
                host,
            );
            let (ok_tl, fl_tl) = self.car_step_with_driver(trailer, ai, ai_host, host);
            if ok_tl {
                self.vehicles.car_54ef20(
                    trailer,
                    fl_tl,
                    &mut self.fleet,
                    &mut self.cabs,
                    Some(&mut self.copters),
                    &self.catalog,
                    &self.startup,
                    ai,
                    ai_host,
                    host,
                );
                self.vehicles.car_after_physics(
                    trailer,
                    &mut self.fleet,
                    &self.cabs,
                    Some(&mut self.copters),
                    &self.weather,
                    ai,
                    ai_host,
                    host,
                );
            }
            self.vehicles.tractor_detach_unhitch(
                tractor,
                trailer,
                &mut self.fleet,
                &mut self.cabs,
                &self.catalog,
                host,
            );
            self.vehicles
                .drain_gate_bonus_hits(tractor, player_car, &mut self.fleet, ai);
            return (self.vehicles.take_lamp_shadow_dirty(tractor), None);
        }
        let (ok_tr, r1) = self.car_step_with_driver(tractor, ai, ai_host, host);
        let (ok_tl, r2) = self.car_step_with_driver(trailer, ai, ai_host, host);
        self.vehicles.tractor_frame_post(
            tractor,
            trailer,
            player_car,
            ok_tr,
            ok_tl,
            r1,
            r2,
            &mut self.fleet,
            &mut self.cabs,
            Some(&mut self.copters),
            &self.catalog,
            &self.startup,
            &self.weather,
            ai,
            ai_host,
            host,
        )
    }
}

/// Pure-Rust [`AiHost`] adapter bridging [`AiWorld`] directly onto
/// [`TruckCore`] (for weather, catalog, vehicle, and AI-driver target-speed queries)
/// and [`TruckHost`] (for remaining host callbacks and dual-pointer re-entrancy).
pub struct TruckAiHost<'a, H: TruckHost> {
    pub core: &'a mut TruckCore,
    pub host: &'a mut H,
}

impl<H: TruckHost> AiHost for TruckAiHost<'_, H> {
    fn game_time(&self) -> f64 {
        self.host.ai_game_time()
    }

    fn time_of_day_hours(&self) -> f64 {
        self.core.weather.active_hour()
    }

    fn weather_wave(&self, phase: f64) -> f64 {
        self.core.weather.active_wave_value(phase)
    }

    fn road_level(&self) -> i32 {
        self.host.road_level()
    }

    fn update_switch(&mut self, module: &str, switch: &str, state: i32) {
        self.host.update_switch(module, switch, state);
    }

    fn show_screen_message(&mut self, message: &str) {
        self.host.show_screen_message(message);
    }

    fn show_event_banner(&mut self, event_id: i32, value: f64, message: &str) {
        self.host.show_event_banner(event_id, value, message);
    }

    fn vehicle_exists(&self, vehicle: VehicleId) -> bool {
        self.core
            .vehicles
            .vehicle_exists_by_res_id(vehicle.raw() as i32)
    }

    fn vehicle_load_resource(&mut self, world: &mut AiWorld, vehicle: VehicleId) {
        self.host.vehicle_load_resource(self.core, world, vehicle);
    }

    fn vehicle_release(&mut self, world: &mut AiWorld, vehicle: VehicleId) {
        self.host.vehicle_release(self.core, world, vehicle);
    }

    fn vehicle_value(&self, vehicle: VehicleId) -> f64 {
        let res_id = vehicle.raw() as i32;
        if let Some(id) = self.core.vehicles.find_by_resource_id(res_id) {
            return self
                .core
                .vehicles
                .car_health_555500(id, &self.core.fleet, &self.core.cabs);
        }
        let Some((_, raw)) = self.host.read_resource_entry(res_id) else {
            return 0.0;
        };
        if raw.len() < 248 {
            return 0.0;
        }
        f64::from(f32::from_le_bytes([raw[244], raw[245], raw[246], raw[247]]))
    }

    fn vehicle_target_speed(&mut self, world: &mut AiWorld, vehicle: VehicleId) -> f64 {
        let (speed, updated_step) = {
            let core_ref: &TruckCore = self.core;
            let mut ro_host = ReadOnlyTruckAiHost {
                core: core_ref,
                host: self.host,
            };
            crate::ai_driver::ai_car_target_speed_direct(
                core_ref,
                world,
                vehicle.raw() as i32,
                &mut ro_host,
            )
        };
        if let Some((cab_id, step)) = updated_step
            && let Some(cab) = self.core.cabs.get_mut(cab_id)
        {
            cab.ai_driver.lane_step_16552 = step;
        }
        speed
    }

    fn on_present_changed(&mut self, world: &mut AiWorld, present_id: u32, added: bool) {
        self.host
            .on_present_changed(self.core, world, present_id, added);
    }

    fn on_ai_event(&mut self, world: &mut AiWorld, player: PlayerId, kind: i32, arg: i64) -> i32 {
        self.host.on_ai_event(self.core, world, player, kind, arg)
    }

    fn on_diagnostic(&mut self, diag: AiDiagnostic) {
        self.host.on_diagnostic(diag);
    }

    fn car_type_index_by_name(&self, name: &str) -> Option<usize> {
        self.core.catalog.find_type_by_name(name)
    }

    fn car_model_index_by_name(&self, name: &str) -> Option<usize> {
        self.core.catalog.find_model_by_name(name)
    }

    fn car_type_costs(&self, tech_index: usize) -> Option<(f64, f64)> {
        self.core.catalog.type_costs(tech_index)
    }

    fn car_type_fuel_factor(&self, tech_index: usize) -> f32 {
        self.core.catalog.type_fuel_factor(tech_index)
    }

    fn vehicle_flag_4012(&self, vehicle: VehicleId) -> bool {
        self.host.vehicle_flag_4012(vehicle)
    }

    fn vehicle_time_over(&self, vehicle: Option<VehicleId>) -> bool {
        self.host.vehicle_time_over(vehicle)
    }

    fn fallback_camera_player(&self) -> Option<PlayerId> {
        let car = self
            .core
            .player_view
            .validated_player_car(&self.core.vehicles)?;
        self.core.vehicles.get(car)?.player
    }

    fn on_loading_step(&mut self) {
        self.host.on_loading_step();
    }

    fn on_hud_message(&mut self, message: &str) {
        self.host.on_hud_message(message);
    }

    fn on_apply_cargo(&mut self, world: &mut AiWorld) {
        self.host.on_apply_cargo(self.core, world);
    }

    fn on_road_discovered(&mut self, kind: i32, edge_id: i32) {
        self.host.on_road_discovered(kind, edge_id);
    }

    fn on_service_sound(&mut self, sound_id: u32) {
        self.host.on_service_sound(sound_id);
    }

    fn on_ambush_light(&mut self, is_police: bool, light_id: u32, state: i32) {
        self.host.on_ambush_light(is_police, light_id, state);
    }

    fn way_point_count(&self) -> usize {
        self.host.way_point_count()
    }

    fn way_point(&self, index: usize) -> Option<([f32; 3], Option<VehicleId>)> {
        let (pos, vid_opt) = self.host.way_point(index)?;
        if let Some(vid) = vid_opt {
            let res_id = vid.raw() as i32;
            if let Some(body) = self
                .core
                .vehicles
                .find_by_resource_id(res_id)
                .and_then(|id| self.core.vehicles.get(id))
                .and_then(|v| self.core.fleet.get(v.body))
            {
                return Some((body.pos536(), Some(vid)));
            }
            if let Some(body) = self
                .core
                .fleet
                .find_by_resource_id(res_id)
                .and_then(|id| self.core.fleet.get(id))
            {
                return Some((body.pos536(), Some(vid)));
            }
        }
        Some((pos, vid_opt))
    }

    fn on_player_finish_event(
        &mut self,
        world: &mut AiWorld,
        player: PlayerId,
        info: Option<&FinishEventInfo>,
    ) {
        self.host
            .on_player_finish_event(self.core, world, player, info);
    }

    fn on_net_send(&mut self, msg_id: u32, payload: &[u8]) {
        self.host.on_net_send(msg_id, payload);
    }

    fn net_poll_peers(&mut self) -> (u32, Vec<u32>) {
        self.host.net_poll_peers()
    }

    fn on_sys_log(&mut self, label: &str, value: i32) {
        self.host.sys_log(label, value);
    }

    fn on_achievement_signal(&mut self, signal: openkor_ai::AiAchievementSignal) {
        self.host.on_achievement_signal(signal);
    }
}

/// Top-level pure-Rust world aggregate composing [`TruckCore`] and [`AiWorld`]
/// exposed opaquely through `Ht2TruckWorld`.
/// Exact retail `Sparks_Burst` -> `Fader_Start` constants (`src/truck/effects.cpp:10223-10224, 10300`).
pub const SPARK_FADER_STRENGTH_SCALE: f32 = f32::from_bits(0x3c23_d70a); // 0.01f (`g_sparks_64c268`)
pub const SPARK_FADER_DURATION: f32 = f32::from_bits(0x3f00_0000); // 0.5f (`g_sparks_6508f4`)
pub const SPARK_FADER_ATTEN_QUAD: f32 = f32::from_bits(0x3da3_d70a); // 0.08f

/// Resets `sparks` and clears all active `"ThrowLamp"` fader lights (`FadeBody_Destroy`).
pub fn sparks_reset_with_faders<H: TruckHost>(
    sparks: &mut SparksPool,
    faders: &mut FaderList<i32>,
    host: &mut H,
) {
    sparks.reset();
    faders.clear_with(|handle| host.fader_destroy_light(handle));
}

/// Emits a spark burst and, when accepted, spawns a `"ThrowLamp"` fading point light
/// (`Sparks_Burst` -> `Fader_Start`, `effects.cpp:10296-10301`).
pub fn sparks_burst_with_faders<H: TruckHost>(
    sparks: &mut SparksPool,
    faders: &mut FaderList<i32>,
    pos: [f32; 3],
    nm: [f32; 3],
    n: i32,
    host: &mut H,
) -> bool {
    let mv_time = host.main_view_time();
    if !sparks.burst(pos, nm, n, mv_time, &mut || host.rng_i32()) {
        return false;
    }
    let strength = (n as f32) * SPARK_FADER_STRENGTH_SCALE;
    let _ = faders.start_with(
        Vec3::new(pos[0], pos[1], pos[2]),
        strength,
        SPARK_FADER_DURATION,
        SPARK_FADER_ATTEN_QUAD,
        mv_time as f32,
        |desc| host.fader_spawn_light(desc),
    );
    true
}

/// Steps `sparks` and decays/retires all active `"ThrowLamp"` faders (`Sparks_Frame` -> `Faders_Step`).
pub fn sparks_step_with_faders<H: TruckHost>(
    sparks: &mut SparksPool,
    faders: &mut FaderList<i32>,
    host: &mut H,
) {
    let mv_time = host.main_view_time();
    let mv_dt = host.main_view_dt();
    sparks.step_frame(mv_time, mv_dt, &mut || host.rng_i32());
    let _ = faders.step_with(mv_time as f32, |handle, alpha| match alpha {
        Some(a) => host.fader_set_light_alpha(handle, a),
        None => host.fader_destroy_light(handle),
    });
}

#[derive(Debug, Default)]
pub struct TruckWorld {
    pub core: TruckCore,
    pub ai: AiWorld,
    /// Disjoint visual particle pool so FFI callbacks (`Fx_Skid`/`Fx_BulletFly`) can emit
    /// bursts without aliasing an active `&mut TruckCore` borrow.
    pub sparks: SparksPool,
    /// Disjoint `"ThrowLamp"` fader list driven alongside `sparks` (`effects.cpp:10284-10308`).
    pub faders: FaderList<i32>,
}

impl TruckWorld {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Executes a closure against `&mut AiWorld` with a pure-Rust [`TruckAiHost`]
    /// adapter wired directly to `self.core` (`weather` + `catalog`) and `host`.
    pub fn with_ai<H: TruckHost, R>(
        &mut self,
        host: &mut H,
        f: impl FnOnce(&mut AiWorld, &mut TruckAiHost<'_, H>) -> R,
    ) -> R {
        let mut ai_host = TruckAiHost {
            core: &mut self.core,
            host,
        };
        f(&mut self.ai, &mut ai_host)
    }

    // Convenience forwarding methods delegating to `TruckCore` + `self.ai`.

    pub fn set_copter_tuning(&mut self, tuning: CopterTuning) {
        self.core.set_copter_tuning(tuning);
    }

    pub fn copter_create<H: TruckHost>(
        &mut self,
        room: HostNodeHandle,
        mat: Mat3x4,
        param92: i32,
        host: &mut H,
    ) -> CopterId {
        self.core.copter_create(room, mat, param92, &self.ai, host)
    }

    pub fn copter_destroy(&mut self, id: CopterId) -> bool {
        self.core.copter_destroy(id)
    }

    #[must_use]
    pub fn copter_has_failed(&self, id: CopterId) -> bool {
        self.core.copter_has_failed(id)
    }

    pub fn copter_reset_kinematics(&mut self, id: CopterId) {
        self.core.copter_reset_kinematics(id);
    }

    pub fn copter_clear_axes(&mut self, id: CopterId) {
        self.core.copter_clear_axes(id);
    }

    pub fn copter_set_matrix(&mut self, id: CopterId, room: HostNodeHandle, mat: Mat3x4) {
        self.core.copter_set_matrix(id, room, mat);
    }

    pub fn copter_set_vel(&mut self, id: CopterId, vel: Vec3) {
        self.core.copter_set_vel(id, vel);
    }

    pub fn copter_set_ang_vel(&mut self, id: CopterId, ang_vel: Vec3) {
        self.core.copter_set_ang_vel(id, ang_vel);
    }

    pub fn copter_set_car_body(&mut self, id: CopterId, body: Option<MoverId>) {
        self.core.copter_set_car_body(id, body);
    }

    pub fn copter_mark_flag_3488(&mut self, id: CopterId) {
        self.core.copter_mark_flag_3488(id);
    }

    pub fn copter_set_state<H: TruckHost>(&mut self, id: CopterId, new_state: i32, host: &mut H) {
        self.core.copter_set_state(id, new_state, host);
    }

    pub fn copter_chase_6<H: TruckHost>(
        &mut self,
        id: CopterId,
        target: Option<TruckCarId>,
        host: &mut H,
    ) {
        self.core.copter_chase_6(id, target, host);
    }

    pub fn copter_chase_7<H: TruckHost>(
        &mut self,
        id: CopterId,
        target: Option<TruckCarId>,
        host: &mut H,
    ) {
        self.core.copter_chase_7(id, target, host);
    }

    pub fn copter_chase_10<H: TruckHost>(
        &mut self,
        id: CopterId,
        target: Option<TruckCarId>,
        host: &mut H,
    ) {
        self.core.copter_chase_10(id, target, host);
    }

    pub fn copter_command<H: TruckHost>(&mut self, id: CopterId, cmd: i32, arg: i32, host: &mut H) {
        self.core.copter_command(id, cmd, arg, host);
    }

    pub fn copter_find_lights<H: TruckHost>(
        &mut self,
        id: CopterId,
        model: HostNodeHandle,
        host: &mut H,
    ) {
        self.core.copter_find_lights(id, model, host);
    }

    pub fn copter_update_lights<H: TruckHost>(&mut self, id: CopterId, host: &mut H) {
        self.core.copter_update_lights(id, host);
    }

    pub fn copter_update_all<H: TruckHost>(&mut self, id: CopterId, host: &mut H) {
        self.core.copter_update_all(id, &mut self.ai, host);
    }

    #[must_use]
    pub fn copter_mode(&self, id: CopterId) -> i32 {
        self.core.copter_mode(id)
    }

    #[must_use]
    pub fn copter_target(&self, id: CopterId) -> Option<TruckCarId> {
        self.core.copter_target(id)
    }

    #[must_use]
    pub fn copter_speed_tag(&self, id: CopterId) -> i32 {
        self.core.copter_speed_tag(id)
    }

    #[must_use]
    pub fn copter_velocity(&self, id: CopterId) -> Vec3 {
        self.core.copter_velocity(id)
    }

    #[must_use]
    pub fn copter_sync_frame(&self, id: CopterId) -> Option<CopterSyncFrame> {
        self.core.copter_sync_frame(id)
    }

    #[must_use]
    pub fn copter_scenario_snapshot(&self, id: CopterId) -> Option<CopterScenarioSnapshot> {
        self.core.copter_scenario_snapshot(id)
    }

    pub fn set_ignore_police(&mut self, ignore: bool) {
        self.core.set_ignore_police(ignore);
    }

    #[must_use]
    pub fn ignore_police(&self) -> bool {
        self.core.ignore_police()
    }

    pub fn history_record<H: TruckHost>(
        &mut self,
        handle: u64,
        value_bits: u32,
        name: &str,
        host: &mut H,
    ) {
        self.core.history_record(handle, value_bits, name, host);
    }

    pub fn sparks_reset<H: TruckHost>(&mut self, host: &mut H) {
        sparks_reset_with_faders(&mut self.sparks, &mut self.faders, host);
    }

    pub fn sparks_burst<H: TruckHost>(
        &mut self,
        pos: [f32; 3],
        nm: [f32; 3],
        n: i32,
        host: &mut H,
    ) -> bool {
        sparks_burst_with_faders(&mut self.sparks, &mut self.faders, pos, nm, n, host)
    }

    pub fn sparks_step_frame<H: TruckHost>(&mut self, host: &mut H) {
        sparks_step_with_faders(&mut self.sparks, &mut self.faders, host);
    }

    pub fn sparks_export_line_segments(&self, out: &mut Vec<SparkLineSegment>) {
        self.sparks.export_line_segments(out);
    }

    // --- Pure-Rust AI Driver & Police Cruiser Direct Composition (Stage 4b-7b2-3a) ---

    pub fn fx_park_vehicle<H: AiDriverHost>(
        &mut self,
        vehicle: AiVehicleId,
        player: Option<PlayerId>,
        flags: &mut u32,
        ai_host: &mut dyn AiHost,
        driver_host: &mut H,
    ) {
        crate::ai_driver::fx_park_vehicle(
            &mut self.core,
            &mut self.ai,
            vehicle,
            player,
            flags,
            ai_host,
            driver_host,
        );
    }

    pub fn car_launch<H: AiDriverHost>(
        &mut self,
        vehicle: AiVehicleId,
        player: Option<PlayerId>,
        flags: &mut u32,
        mark: bool,
        ai_host: &mut dyn AiHost,
        driver_host: &mut H,
    ) {
        crate::ai_driver::car_launch(
            &mut self.core,
            &mut self.ai,
            vehicle,
            player,
            flags,
            mark,
            ai_host,
            driver_host,
        );
    }

    pub fn fx_attach_vehicle<H: AiDriverHost>(
        &mut self,
        vehicle: AiVehicleId,
        cab_id: CabId,
        player: Option<PlayerId>,
        ai_host: &mut dyn AiHost,
        driver_host: &mut H,
    ) {
        crate::ai_driver::fx_attach_vehicle(
            &mut self.core,
            &mut self.ai,
            vehicle,
            cab_id,
            player,
            ai_host,
            driver_host,
        );
    }

    pub fn ai_car_frame<H: AiDriverHost>(
        &mut self,
        vehicle: AiVehicleId,
        flags: &mut u32,
        ai_host: &mut dyn AiHost,
        driver_host: &mut H,
    ) -> bool {
        crate::ai_driver::ai_car_frame(
            &mut self.core,
            &mut self.ai,
            vehicle,
            flags,
            ai_host,
            driver_host,
        )
    }

    pub fn ai_driver_step<H: AiDriverHost>(
        &mut self,
        vehicle: AiVehicleId,
        ai_host: &mut dyn AiHost,
        driver_host: &mut H,
    ) {
        crate::ai_driver::ai_driver_step(
            &mut self.core,
            &mut self.ai,
            vehicle,
            ai_host,
            driver_host,
        );
    }

    pub fn ai_car_target_speed<H: AiDriverHost>(
        &mut self,
        resource_id: i32,
        ai_host: &mut dyn AiHost,
        driver_host: &H,
    ) -> f64 {
        crate::ai_driver::ai_car_target_speed(
            &mut self.core,
            &mut self.ai,
            resource_id,
            ai_host,
            driver_host,
        )
    }

    pub fn car_hits_and_frame<H: AiDriverHost>(
        &mut self,
        vehicle: AiVehicleId,
        flags: u32,
        ai_host: &mut dyn AiHost,
        driver_host: &mut H,
    ) {
        crate::ai_driver::car_hits_and_frame(
            &mut self.core,
            &mut self.ai,
            vehicle,
            flags,
            ai_host,
            driver_host,
        );
    }

    pub fn cop_step<H: AiDriverHost>(
        &mut self,
        cop_vehicle: AiVehicleId,
        ai_host: &mut dyn AiHost,
        driver_host: &mut H,
    ) -> i32 {
        crate::ai_driver::cop_step(
            &mut self.core,
            &mut self.ai,
            cop_vehicle,
            ai_host,
            driver_host,
        )
    }

    // --- Owned VehicleFleet & PlayerView Orchestration (Stage 4b-7b2-3b) ---

    pub fn spawn_vehicle(&mut self, params: SpawnVehicleParams) -> TruckCarId {
        self.core.vehicles.spawn_vehicle(params)
    }

    pub fn destroy_vehicle(&mut self, id: TruckCarId) -> bool {
        if self.core.player_view.player_car == Some(id) {
            self.core.player_view.detach_car(
                &mut self.core.vehicles,
                &mut self.core.fleet,
                &mut self.core.cabs,
            );
        }
        self.core.vehicles.destroy_vehicle(id)
    }

    #[must_use]
    pub fn oracle_player_car_snapshot(&self) -> OraclePlayerCarSnapshot {
        let player_car = self
            .core
            .player_view
            .validated_player_car(&self.core.vehicles);
        self.core
            .vehicles
            .oracle_player_snapshot(player_car, &self.core.fleet, &self.core.cabs)
    }

    #[must_use]
    pub fn vehicle_hud_lights_snapshot(&self, id: TruckCarId) -> VehicleHudLightsSnapshot {
        self.core.vehicles.hud_lights_snapshot(id, &self.core.cabs)
    }

    #[must_use]
    pub fn vehicle_dash_snapshot(&self, id: TruckCarId) -> VehicleDashSnapshot {
        self.core
            .vehicles
            .dash_snapshot(id, &self.core.fleet, &self.core.cabs)
    }

    #[must_use]
    pub fn vehicle_bullet_kinematics(&self, id: TruckCarId) -> VehicleBulletKinematics {
        self.core.vehicles.bullet_kinematics(id, &self.core.fleet)
    }

    #[must_use]
    pub fn vehicle_water_snapshot(&self, id: TruckCarId) -> VehicleWaterSnapshot {
        self.core.vehicles.water_snapshot(id, &self.core.cabs)
    }

    #[must_use]
    pub fn vehicle_debug_row(&self, id: TruckCarId) -> VehicleDebugRow {
        self.core.vehicles.debug_row(id, &self.core.fleet)
    }

    pub fn attach_player_vehicle<H: VehicleHost>(&mut self, id: TruckCarId, host: &mut H) -> bool {
        self.core.player_view.attach_vehicle(
            id,
            &mut self.core.vehicles,
            &mut self.core.fleet,
            &mut self.core.cabs,
            &self.core.catalog,
            &mut self.core.histories,
            host,
        )
    }

    pub fn detach_player_vehicle(&mut self) {
        self.core.player_view.detach_car(
            &mut self.core.vehicles,
            &mut self.core.fleet,
            &mut self.core.cabs,
        );
        self.core
            .player_view
            .release_histories(&mut self.core.histories);
    }

    pub fn player_controls<H: VehicleHost>(
        &mut self,
        inp: &PlayerControlInput,
        host: &mut H,
    ) -> f64 {
        self.core.player_view.player_controls(
            inp,
            &mut self.core.vehicles,
            &self.core.fleet,
            &mut self.core.cabs,
            &mut self.core.histories,
            host,
        )
    }

    pub fn player_frame<H: VehicleHost>(
        &mut self,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) -> PlayerFrameOutput {
        self.core.player_view.player_frame(
            &mut self.core.vehicles,
            &mut self.core.fleet,
            &mut self.core.cabs,
            &self.core.catalog,
            &mut self.sparks,
            &mut self.core.histories,
            &mut self.ai,
            ai_host,
            host,
        )
    }

    pub fn start_lights_update<H: VehicleHost>(
        &mut self,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) -> StartLightsOutput {
        let out = self.core.player_view.start_lights_update(
            &self.core.vehicles,
            &mut self.core.cabs,
            host,
        );
        if out.triggered_go {
            // Retail `Sl_Go` -> `Copter_ResetPlayers` (`src/truck/helicopter.cpp:994`).
            for pl in self.ai.players.values_mut() {
                if (pl.flags & 0x4000) != 0 {
                    pl.flags &= !4;
                }
            }
            let _ = self.ai.start_races(ai_host);
            if host.net_game_mode() != 0 {
                self.core.weather.state.flags &= 0xfffe_ffff;
            }
        }
        out
    }

    pub fn vehicle_frame_step<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        copter_sync: Option<CopterSyncFrame>,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) {
        let ignore_police = self.core.copters.ignore_police;
        self.core.vehicles.vehicle_frame_step(
            id,
            copter_sync,
            ignore_police,
            &mut self.core.fleet,
            &mut self.core.cabs,
            &self.core.catalog,
            &self.core.weather,
            &mut self.core.histories,
            &self.core.startup,
            &mut self.ai,
            ai_host,
            host,
        );
    }

    /// Executes `Vehicle_FrameStep` with full [`crate::vehicle::CabDispatchKind::AiDriver`]
    /// dispatch via [`crate::ai_driver::ai_driver_step`] (`vehicle.cpp:7921`).
    pub fn vehicle_frame_step_with_driver<H: VehicleHost + crate::ai_driver::AiDriverHost>(
        &mut self,
        id: TruckCarId,
        copter_sync: Option<CopterSyncFrame>,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) {
        if self.core.vehicles.prepare_ai_driver_frame_step(
            id,
            &mut self.core.fleet,
            &mut self.core.cabs,
            &self.core.catalog,
            &self.core.startup,
            &mut self.ai,
            host,
        ) {
            crate::ai_driver::ai_driver_step(
                &mut self.core,
                &mut self.ai,
                crate::ai_driver::AiVehicleId::from(id),
                ai_host,
                host,
            );
            let ignore_police = self.core.copters.ignore_police;
            self.core.vehicles.vehicle_frame_step_after_driver(
                id,
                copter_sync,
                ignore_police,
                &mut self.core.fleet,
                &mut self.core.cabs,
                &self.core.catalog,
                &self.core.weather,
                &mut self.core.histories,
                &self.core.startup,
                &mut self.ai,
                ai_host,
                host,
            );
        } else {
            self.vehicle_frame_step(id, copter_sync, ai_host, host);
        }
    }

    pub fn tractor_frame<H: VehicleHost>(
        &mut self,
        tractor: TruckCarId,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) -> (bool, Option<TruckCarId>) {
        let ignore_police = self.core.copters.ignore_police;
        let player_car = self.core.player_view.player_car;
        self.core.vehicles.tractor_frame(
            tractor,
            player_car,
            ignore_police,
            &mut self.core.fleet,
            &mut self.core.cabs,
            Some(&mut self.core.copters),
            &self.core.catalog,
            &self.core.weather,
            &mut self.core.histories,
            &self.core.startup,
            &mut self.ai,
            ai_host,
            host,
        )
    }

    /// Executes `Tractor_Frame` including kind-8 scenario AI convoy steering (`vehicle.cpp:13379-13387`).
    pub fn tractor_frame_with_driver<H: VehicleHost + crate::ai_driver::AiDriverHost>(
        &mut self,
        tractor: TruckCarId,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) -> (bool, Option<TruckCarId>) {
        let run_convoy_ai = self.core.vehicles.get(tractor).and_then(|tr| {
            let _ = tr.hitch_partner?;
            let tr_cab = tr.cab?;
            let pl = tr.player?;
            let cab = self.core.cabs.get(tr_cab)?;
            if cab.substep.mode_9784 == 3
                && cab.engine.is_player_10048 == 0
                && self.ai.player_kind(pl) == 8
            {
                Some(tr_cab)
            } else {
                None
            }
        });
        if let Some(tr_cab) = run_convoy_ai {
            if let Some(cab) = self.core.cabs.get_mut(tr_cab) {
                cab.engine.pending_skip_10112 = 1;
            }
            crate::ai_driver::ai_driver_step(
                &mut self.core,
                &mut self.ai,
                crate::ai_driver::AiVehicleId::from(tractor),
                ai_host,
                host,
            );
        }
        self.tractor_frame(tractor, ai_host, host)
    }

    pub fn car_place_on_road<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        special: bool,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) -> i32 {
        let fallback = self.core.player_view.road_pos_204;
        self.core.vehicles.car_place_on_road(
            id,
            special,
            fallback,
            &mut self.core.fleet,
            &mut self.core.cabs,
            &self.core.catalog,
            &self.core.startup,
            &self.ai,
            ai_host,
            host,
        )
    }

    // --- Stage 4b-7b2-3c/4 Cutover Split-Borrow Forwarders ---

    pub fn car_body_step<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) -> bool {
        let player_car = self
            .core
            .player_view
            .validated_player_car(&self.core.vehicles);
        self.core.vehicles.car_body_step(
            id,
            player_car,
            &mut self.core.fleet,
            &mut self.core.cabs,
            Some(&mut self.core.copters),
            &self.core.catalog,
            &self.core.weather,
            &mut self.core.histories,
            &self.core.startup,
            &mut self.ai,
            ai_host,
            host,
        )
    }

    pub fn car_55edf0<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) -> bool {
        let player_car = self
            .core
            .player_view
            .validated_player_car(&self.core.vehicles);
        self.core.vehicles.car_55edf0(
            id,
            player_car,
            &mut self.core.fleet,
            &mut self.core.cabs,
            Some(&mut self.core.copters),
            &self.core.catalog,
            &self.core.weather,
            &mut self.core.histories,
            &self.core.startup,
            &mut self.ai,
            ai_host,
            host,
        )
    }

    pub fn car_apply_setup(&mut self, id: TruckCarId, vals: &[f32; 49]) -> usize {
        self.core
            .vehicles
            .car_apply_setup(id, vals, &mut self.core.fleet, &mut self.core.cabs)
    }

    pub fn car_store_state<H: VehicleHost>(&mut self, id: TruckCarId, host: &mut H) {
        self.core.vehicles.car_store_state(
            id,
            &self.core.fleet,
            &self.core.cabs,
            &mut self.ai,
            host,
        );
    }

    pub fn eff_parked_car_store<H: VehicleHost>(&self, id: TruckCarId, host: &mut H) {
        self.core.vehicles.eff_parked_car_store(
            id,
            &self.core.fleet,
            &self.core.cabs,
            &self.core.catalog,
            host,
        );
    }

    pub fn fx_place_objects<H: VehicleHost>(&self, host: &mut H) {
        let player_car = self
            .core
            .player_view
            .validated_player_car(&self.core.vehicles);
        self.core.vehicles.fx_place_objects(
            player_car,
            &self.core.fleet,
            &self.core.cabs,
            &self.core.catalog,
            host,
        );
    }

    pub fn vehicle_destruct_full<H: VehicleHost>(&mut self, id: TruckCarId, host: &mut H) -> bool {
        if self.core.player_view.player_car == Some(id) {
            self.core.player_view.detach_car(
                &mut self.core.vehicles,
                &mut self.core.fleet,
                &mut self.core.cabs,
            );
        }
        self.core.vehicles.vehicle_destruct_full(
            id,
            &mut self.core.fleet,
            &mut self.core.cabs,
            &mut self.core.copters,
            &mut self.core.histories,
            &mut self.core.id_pool,
            host,
        )
    }

    #[must_use]
    pub fn service_query(&self, id: TruckCarId, button: usize) -> f64 {
        self.core.vehicles.service_query(
            id,
            button,
            &self.core.fleet,
            &self.core.cabs,
            &self.core.catalog,
        )
    }

    pub fn service_repair(&mut self, id: TruckCarId, button: usize, amount: &mut f32) {
        self.core.vehicles.service_repair(
            id,
            button,
            amount,
            &mut self.core.fleet,
            &mut self.core.cabs,
            &self.core.catalog,
        );
    }

    pub fn car_apply_settings<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        hdr: &NetVehInHeader,
        packed: &[u8],
        host: &mut H,
    ) -> Result<NetVehUnpacked, String> {
        self.core.vehicles.car_apply_settings(
            id,
            hdr,
            packed,
            &mut self.core.fleet,
            &mut self.core.cabs,
            host,
        )
    }

    pub fn scene_obj_dispatch_command<H: VehicleHost>(
        &mut self,
        command: i32,
        scene_command_code: i32,
        packet: &[u8],
        host: &mut H,
    ) -> bool {
        self.core.vehicles.scene_obj_dispatch_command(
            command,
            scene_command_code,
            packet,
            &mut self.core.fleet,
            &self.core.catalog,
            host,
        )
    }

    #[must_use]
    pub fn vehicle_exists_by_res_id(&self, res_id: i32) -> bool {
        self.core.vehicles.vehicle_exists_by_res_id(res_id)
    }

    #[must_use]
    pub fn vehicle_value_by_res_id<H: VehicleHost>(&self, res_id: i32, host: &H) -> f64 {
        self.core
            .vehicles
            .vehicle_value_by_res_id(res_id, &self.core.fleet, &self.core.cabs, host)
    }

    /// Retail `Player_CarId` fallback camera player directly from owned `player_view` + `vehicles`.
    #[must_use]
    pub fn fallback_camera_player(&self) -> Option<PlayerId> {
        let car = self
            .core
            .player_view
            .validated_player_car(&self.core.vehicles)?;
        self.core.vehicles.get(car)?.player
    }

    #[must_use]
    pub fn vehicle_draw_snapshot(
        &self,
        id: TruckCarId,
        frame_dt: f32,
    ) -> Option<VehicleDrawSnapshot> {
        self.core
            .vehicles
            .draw_snapshot(id, frame_dt, &self.core.fleet, &self.core.cabs, &self.ai)
    }

    #[must_use]
    pub fn vehicle_lamp_snapshot(&self, id: TruckCarId) -> Option<VehicleLampSnapshot> {
        self.core
            .vehicles
            .lamp_snapshot(id, &self.core.fleet, &self.core.cabs, &self.core.weather)
    }

    #[must_use]
    pub fn vehicle_sound_snapshot(&self, id: TruckCarId) -> Option<VehicleSoundSnapshot> {
        self.core
            .vehicles
            .sound_snapshot(id, &self.core.fleet, &self.core.cabs, &self.core.catalog)
    }

    pub fn consume_sound_frame_events(
        &mut self,
        id: TruckCarId,
        clear_player_dist: bool,
        consumed_hit_mask: u32,
    ) {
        self.core
            .vehicles
            .consume_sound_frame_events(id, clear_player_dist, consumed_hit_mask);
    }

    #[must_use]
    pub fn fx_vehicle_near(&self, pos: Vec3) -> bool {
        self.core
            .vehicles
            .fx_vehicle_near(pos, &self.core.fleet, &self.ai)
    }

    pub fn sync_car_model_and_type(
        &mut self,
        type_idx: usize,
        model: CarModelRuntime,
        wheel_count_2144: i32,
        total_wheel_count_2148: i32,
        wheel_mounts_424: [[f32; 3]; 8],
        spare_wheel_mounts_520: [[f32; 3]; 8],
    ) {
        self.core.vehicles.sync_car_model_and_type(
            type_idx,
            model,
            wheel_count_2144,
            total_wheel_count_2148,
            wheel_mounts_424,
            spare_wheel_mounts_520,
            &mut self.core.catalog,
        );
    }

    /// Evaluates retail `Car_CruiseGear` directly against `core.catalog`.
    #[must_use]
    pub fn car_type_cruise_gear(
        &self,
        type_idx: usize,
        load: f32,
        gear: i32,
    ) -> Option<openkor_physics::drivetrain::CruiseGearResult> {
        let spec = self
            .core
            .catalog
            .types
            .records
            .get(type_idx)?
            .drivetrain_spec();
        Some(openkor_physics::drivetrain::cruise_gear(&spec, load, gear))
    }

    /// Evaluates retail `Car_TopSpeedRatio` directly against `core.catalog`.
    #[must_use]
    pub fn car_type_top_speed_ratio(
        &self,
        type_idx: usize,
        load: f32,
    ) -> Option<openkor_physics::drivetrain::SpeedRatioResult> {
        let spec = self
            .core
            .catalog
            .types
            .records
            .get(type_idx)?
            .drivetrain_spec();
        Some(openkor_physics::drivetrain::top_speed_ratio(&spec, load))
    }

    /// Evaluates retail `Car_CruiseRatio` directly against `core.catalog`.
    #[must_use]
    pub fn car_type_cruise_ratio(
        &self,
        type_idx: usize,
        load: f32,
        gear: i32,
    ) -> Option<openkor_physics::drivetrain::CruiseRatioResult> {
        let spec = self
            .core
            .catalog
            .types
            .records
            .get(type_idx)?
            .drivetrain_spec();
        Some(openkor_physics::drivetrain::cruise_ratio(&spec, load, gear))
    }
}

#[cfg(test)]
mod tests {
    use openkor_ai::world::types::ModuleRecord;
    use openkor_math::DVec3;
    use openkor_road::{RoadEdgeGeom, RoadNodeGeom, RoadObjectGeom, RoadObjectShape, RoomGeom};

    use super::*;
    use crate::catalog::{CAR_MODEL_RECORD_SIZE, CAR_TYPE_RECORD_SIZE};
    use crate::host::{SceneQueryHit, SceneQueryKind};
    use crate::weather::TWO_PI_RETAIL;

    /// Seeds a minimal 1-room, 2-node, 1-edge road network in `ai` for copter tests.
    fn seed_test_road_graph(ai: &mut AiWorld, room_name: &str) {
        ai.room_name_map.insert(room_name.to_owned(), 0);
        ai.modules.push(ModuleRecord {
            name: room_name.to_owned(),
            index: 0,
            total_len: 100.0,
        });
        ai.road_net.rooms.push(RoomGeom {
            name: Some(room_name.to_owned()),
            module_name: Some(room_name.to_owned()),
            objects: vec![(0, 0)],
            edges: vec![0],
        });
        ai.road_net.nodes.push(RoadNodeGeom {
            pos: DVec3::new(0.0, 0.0, 0.0),
            room_id: 0,
            module_id: 0,
            room_name: Some(room_name.to_owned()),
            module_name: Some(room_name.to_owned()),
            edges_out: vec![0],
            ..Default::default()
        });
        ai.road_net.nodes.push(RoadNodeGeom {
            pos: DVec3::new(0.0, 100.0, 0.0),
            room_id: 0,
            module_id: 0,
            room_name: Some(room_name.to_owned()),
            module_name: Some(room_name.to_owned()),
            edges_in: vec![0],
            ..Default::default()
        });
        let mut obj = RoadObjectGeom::new(
            0,
            0,
            RoadObjectShape::from_polyline(vec![
                DVec3::new(0.0, 0.0, 0.0),
                DVec3::new(0.0, 100.0, 0.0),
            ]),
        );
        obj.edge_id = 0;
        obj.object_index = 0;
        obj.width_range = [10.0, 10.0];
        let mut edge = RoadEdgeGeom {
            id: 0,
            from_node: 0,
            to_node: 1,
            length: 100.0,
            cumulative_length: 100.0,
            objects: vec![obj],
            ..Default::default()
        };
        edge.bounds.extend(DVec3::new(-20.0, -20.0, -20.0));
        edge.bounds.extend(DVec3::new(20.0, 120.0, 60.0));
        ai.road_net.edges.push(edge);
    }

    #[derive(Default)]
    struct DummyHost {
        game_t: f64,
        ai_game_t: f64,
        frame_dt: f64,
        mv_t: f64,
        mv_dt: f64,
        rng_state: u32,
        fatals: Vec<String>,
        logs: Vec<(String, i32)>,
        radio_cmds: Vec<i32>,
        bullets: Vec<(Vec3, Vec3)>,
        switches: Vec<(HostNodeHandle, i32, bool)>,
        /// `None` = ray miss; `Some(None)` = non-car hit; `Some(Some(mover))` = mover hit.
        los_hit: Option<Option<MoverId>>,
        reenter_mode_on_radio: Option<CopterId>,
        observed_mode_on_radio: Option<i32>,
        observed_ai_room_on_radio: Option<i32>,
        next_fader_handle: i32,
        spawned_faders: Vec<(i32, openkor_scene::FaderSpawnDesc)>,
        fader_alphas: Vec<(i32, f32)>,
        destroyed_faders: Vec<i32>,
    }

    impl DummyHost {
        fn new() -> Self {
            Self {
                game_t: 10.0,
                ai_game_t: 42.5,
                frame_dt: 0.016,
                mv_t: 10.0,
                mv_dt: 0.016,
                rng_state: 12345,
                ..Default::default()
            }
        }
    }

    impl TruckHost for DummyHost {
        fn game_time(&mut self) -> f64 {
            self.game_t
        }
        fn frame_time(&mut self) -> f64 {
            self.frame_dt
        }
        fn main_view_time(&mut self) -> f64 {
            self.mv_t
        }
        fn main_view_dt(&mut self) -> f64 {
            self.mv_dt
        }
        fn rng_i32(&mut self) -> i32 {
            self.rng_state = self.rng_state.wrapping_mul(214_013).wrapping_add(2_531_011);
            ((self.rng_state >> 16) & 0x7fff) as i32
        }
        fn fatal(&mut self, msg: &str) {
            self.fatals.push(msg.to_owned());
        }
        fn sys_log(&mut self, label: &str, value: i32) {
            self.logs.push((label.to_owned(), value));
        }
        fn query_scene(
            &mut self,
            kind: SceneQueryKind,
            _skip: Option<MoverId>,
            _room: HostNodeHandle,
            from: Vec3,
            _to: Vec3,
            _radius: f32,
        ) -> Option<SceneQueryHit> {
            match kind {
                SceneQueryKind::GroundRay => Some(SceneQueryHit {
                    point: Vec3::new(from.x, from.y, 0.0),
                    normal: Vec3::AXIS_Z,
                    raw_flags: 1,
                    ..SceneQueryHit::default()
                }),
                SceneQueryKind::ObstacleRay => None,
                SceneQueryKind::LosRay => self.los_hit.map(|hit_mover| SceneQueryHit {
                    hit_mover,
                    raw_flags: 1,
                    ..SceneQueryHit::default()
                }),
                _ => None,
            }
        }
        fn query_room_transition(
            &mut self,
            _room: HostNodeHandle,
            _old_pos: Vec3,
            _new_pos: Vec3,
        ) -> Option<HostNodeHandle> {
            None
        }
        fn scene_find_node(
            &mut self,
            _root: HostNodeHandle,
            name: &str,
            _fail_if_missing: bool,
        ) -> HostNodeHandle {
            HostNodeHandle(name.len() as u64 + 100)
        }
        fn node_room_name(&mut self, _node: HostNodeHandle) -> Option<String> {
            Some("room_aa_001".to_owned())
        }
        fn switch_select(&mut self, node: HostNodeHandle, idx: i32, checked: bool) {
            self.switches.push((node, idx, checked));
        }
        fn on_radio_command(&mut self, core: &mut TruckCore, ai: &mut AiWorld, cmd: i32) {
            self.radio_cmds.push(cmd);
            if let Some(cid) = self.reenter_mode_on_radio {
                self.observed_mode_on_radio = Some(core.copter_mode(cid));
                self.observed_ai_room_on_radio = Some(ai.room_id_by_name("room_aa_001"));
            }
        }
        fn bullet_fly(
            &mut self,
            _core: &mut TruckCore,
            _ai: &mut AiWorld,
            _room: HostNodeHandle,
            from: Vec3,
            to: Vec3,
            _skip_body: Option<MoverId>,
            _power: f32,
        ) {
            self.bullets.push((from, to));
        }
        fn ai_game_time(&self) -> f64 {
            self.ai_game_t
        }
        fn road_level(&self) -> i32 {
            0
        }
        fn vehicle_flag_4012(&self, _vehicle: VehicleId) -> bool {
            true
        }
        fn vehicle_time_over(&self, _vehicle: Option<VehicleId>) -> bool {
            true
        }
        fn way_point_count(&self) -> usize {
            0
        }
        fn way_point(&self, _index: usize) -> Option<([f32; 3], Option<VehicleId>)> {
            None
        }
        fn update_switch(&mut self, _module: &str, _switch: &str, _state: i32) {}
        fn show_screen_message(&mut self, _message: &str) {}
        fn show_event_banner(&mut self, _event_id: i32, _value: f64, _message: &str) {}
        fn on_diagnostic(&mut self, _diag: AiDiagnostic) {}
        fn on_loading_step(&mut self) {}
        fn on_hud_message(&mut self, _message: &str) {}
        fn on_road_discovered(&mut self, _kind: i32, _edge_id: i32) {}
        fn on_service_sound(&mut self, _sound_id: u32) {}
        fn on_ambush_light(&mut self, _is_police: bool, _light_id: u32, _state: i32) {}
        fn on_net_send(&mut self, _msg_id: u32, _payload: &[u8]) {}
        fn net_poll_peers(&mut self) -> (u32, Vec<u32>) {
            (0, Vec::new())
        }
        fn vehicle_load_resource(
            &mut self,
            _core: &mut TruckCore,
            _ai: &mut AiWorld,
            _vehicle: VehicleId,
        ) {
        }
        fn vehicle_release(
            &mut self,
            _core: &mut TruckCore,
            _ai: &mut AiWorld,
            _vehicle: VehicleId,
        ) {
        }
        fn on_present_changed(
            &mut self,
            _core: &mut TruckCore,
            _ai: &mut AiWorld,
            _present_id: u32,
            _added: bool,
        ) {
        }
        fn on_ai_event(
            &mut self,
            _core: &mut TruckCore,
            _ai: &mut AiWorld,
            _player: PlayerId,
            _kind: i32,
            _arg: i64,
        ) -> i32 {
            0
        }
        fn on_apply_cargo(&mut self, _core: &mut TruckCore, _ai: &mut AiWorld) {}
        fn on_player_finish_event(
            &mut self,
            _core: &mut TruckCore,
            _ai: &mut AiWorld,
            _player: PlayerId,
            _info: Option<&FinishEventInfo>,
        ) {
        }
        fn fader_spawn_light(&mut self, desc: openkor_scene::FaderSpawnDesc) -> Option<i32> {
            self.next_fader_handle += 1;
            let h = self.next_fader_handle;
            self.spawned_faders.push((h, desc));
            Some(h)
        }
        fn fader_set_light_alpha(&mut self, handle: i32, alpha: f32) {
            self.fader_alphas.push((handle, alpha));
        }
        fn fader_destroy_light(&mut self, handle: i32) {
            self.destroyed_faders.push(handle);
        }
    }

    struct MiniSceneHost;
    impl SceneHost for MiniSceneHost {
        fn node_root(&mut self, node: HostNodeHandle) -> HostNodeHandle {
            node
        }
        fn node_parent(&mut self, _node: HostNodeHandle) -> HostNodeHandle {
            HostNodeHandle::NULL
        }
        fn node_name(&mut self, _node: HostNodeHandle) -> Option<String> {
            None
        }
        fn query_room_transition(
            &mut self,
            room: HostNodeHandle,
            _from: Vec3,
            _to: Vec3,
        ) -> Option<HostNodeHandle> {
            Some(room)
        }
        fn lookup_room_with_flag(
            &mut self,
            room: HostNodeHandle,
            _from: Vec3,
            _to: Vec3,
        ) -> (Option<HostNodeHandle>, bool) {
            (Some(room), false)
        }
        fn node_get_local_matrix(&mut self, _node: HostNodeHandle) -> Mat3x4 {
            Mat3x4::IDENTITY
        }
        fn node_get_world_matrix(&mut self, _node: HostNodeHandle) -> Mat3x4 {
            Mat3x4::IDENTITY
        }
        fn node_apply_matrix(&mut self, _node: HostNodeHandle, _mat: Mat3x4, _checked: bool) {}
        fn switch_select(&mut self, _node: HostNodeHandle, _idx: i32, _checked: bool) {}
        fn query_scene(
            &mut self,
            _kind: SceneQueryKind,
            _skip: Option<MoverId>,
            _room: HostNodeHandle,
            _from: Vec3,
            _to: Vec3,
            _radius: f32,
        ) -> Option<SceneQueryHit> {
            None
        }
        fn game_time(&mut self) -> f64 {
            10.0
        }
        fn frame_time(&mut self) -> f64 {
            0.016
        }
        fn main_view_time(&mut self) -> f64 {
            10.0
        }
        fn main_view_dt(&mut self) -> f64 {
            0.016
        }
        fn rng_i32(&mut self) -> i32 {
            0
        }
        fn gravity(&self) -> Vec3 {
            Vec3::new(0.0, 0.0, -9.8)
        }
        fn restitution(&self) -> f32 {
            0.3
        }
        fn camera_matrix(&self) -> Mat3x4 {
            Mat3x4::IDENTITY
        }
        fn is_net_guest(&self) -> bool {
            false
        }
        fn on_fx_event(&mut self, _event: crate::host::SceneFxEvent) {}
        fn on_knock_over_node(&mut self, _cmd: crate::host::SceneKnockOverCmd) {}
        fn on_fatal(&mut self, _msg: &str) {}
    }

    fn spawn_owned_test_car(
        world: &mut TruckWorld,
        kind: VehicleKind,
        pos: Vec3,
        vel: Vec3,
        wanted: i32,
    ) -> (TruckCarId, MoverId) {
        let mut sh = MiniSceneHost;
        let body = world
            .core
            .spawn_mover(&SpawnMoverParams::default(), &mut sh);
        if let Some(b) = world.core.fleet.get_mut(body) {
            b.item.mat500 = Mat3x4::translation(pos);
            b.item.mat596 = b.item.mat500.inverse();
            b.item.vel = [vel.x, vel.y, vel.z];
        }
        let car = world.spawn_vehicle(SpawnVehicleParams {
            kind,
            cab_dispatch: crate::vehicle::CabDispatchKind::PhysicsOnly,
            body,
            cab: None,
            car_type: 0,
            resource_id: 100_000,
        });
        if let Some(v) = world.core.vehicles.get_mut(car) {
            v.sync.warn_cnt_20944 = wanted;
        }
        (car, body)
    }

    #[test]
    fn copter_lifecycle_chase_clear_axes_and_destroy() {
        let mut world = TruckWorld::new();
        seed_test_road_graph(&mut world.ai, "room_aa_001");
        let mut host = DummyHost::new();
        let room = HostNodeHandle(0x1000);
        let mat = Mat3x4::translation(Vec3::new(0.0, 20.0, 30.0));
        let id = world.copter_create(room, mat, 300.0_f32.to_bits() as i32, &mut host);
        assert!(host.fatals.is_empty());
        assert!(!world.copter_has_failed(id));
        assert_eq!(world.copter_mode(id), 1);
        assert_eq!(world.copter_speed_tag(id), 300.0_f32.to_bits() as i32);

        world.copter_find_lights(id, HostNodeHandle(0x2000), &mut host);
        world.copter_reset_kinematics(id);
        world.copter_set_vel(id, Vec3::new(1.0, 2.0, 3.0));
        world.copter_set_ang_vel(id, Vec3::new(0.0, 0.0, 0.1));
        world.copter_clear_axes(id);
        assert_eq!(world.copter_velocity(id), Vec3::new(1.0, 2.0, 3.0));

        let (car, body) = spawn_owned_test_car(
            &mut world,
            VehicleKind::Standard,
            Vec3::new(0.0, 40.0, 0.0),
            Vec3::new(0.0, 15.0, 0.0),
            1,
        );
        world.core.player_view.player_car = Some(car);
        host.los_hit = Some(Some(body));
        world.copter_chase_6(id, Some(car), &mut host);
        assert_eq!(world.copter_mode(id), 6);
        assert_eq!(world.copter_target(id), Some(car));

        host.reenter_mode_on_radio = Some(id);
        world.copter_update_all(id, &mut host);
        assert_eq!(world.copter_mode(id), 6);
        let sync = world.copter_sync_frame(id).expect("sync frame");
        assert_eq!(sync.room, room);
        let scen = world.copter_scenario_snapshot(id).expect("scenario");
        assert_eq!(scen.target, Some(car));

        world.copter_update_lights(id, &mut host);
        assert_eq!(host.switches.len(), 5); // 2 gun + 3 lights

        assert!(world.copter_destroy(id));
        assert!(!world.copter_destroy(id));
        assert!(world.copter_sync_frame(id).is_none());
        assert_eq!(world.copter_mode(id), 0);
    }

    #[test]
    fn truck_ai_host_reads_weather_and_catalog_directly_in_rust() {
        let mut world = TruckWorld::new();
        let mut host = DummyHost::new();

        // Populate weather active slot
        world.core.weather.bind_active_presenter();
        world.core.weather.set_schedule(15.25, 0.25, 24.0, 1.0);
        world.core.weather.set_wave_scale(0.8);

        // Populate CarType + CarModel catalog entries
        let mut type_raw = vec![0u8; CAR_TYPE_RECORD_SIZE];
        type_raw[156..160].copy_from_slice(&2.25_f32.to_le_bytes());
        type_raw[272..276].copy_from_slice(&40000.0_f32.to_le_bytes());
        type_raw[280..284].copy_from_slice(&20.0_f32.to_le_bytes());
        type_raw[284..288].copy_from_slice(&350.0_f32.to_le_bytes());
        type_raw[2342..2347].copy_from_slice(b"KAMAZ");
        world
            .core
            .catalog
            .types
            .load_from_raw([1, 0, 0, 0, 0, 0, 0, 1], &type_raw, true);

        let mut model_raw = vec![0u8; CAR_MODEL_RECORD_SIZE];
        model_raw[..6].copy_from_slice(b"PBmwM5");
        world
            .core
            .catalog
            .models
            .load_from_raw([1, 0, 0, 0, 0, 0, 0, 1], &model_raw)
            .expect("load model");

        world.with_ai(&mut host, |_ai, ai_host| {
            assert_eq!(ai_host.game_time(), 42.5);
            assert_eq!(ai_host.time_of_day_hours(), 15.25);
            assert!(ai_host.weather_wave(0.0).is_finite());
            assert_eq!(ai_host.car_type_index_by_name("KAMAZ"), Some(0));
            assert_eq!(ai_host.car_type_index_by_name("NOPE"), None);
            assert_eq!(ai_host.car_model_index_by_name("PBmwM5"), Some(0));
            assert_eq!(ai_host.car_type_costs(0), Some((40000.0, 7000.0)));
            assert_eq!(ai_host.car_type_fuel_factor(0), 2.25);
            ai_host.on_sys_log("additional: ", 9);
        });
        assert_eq!(host.logs, vec![("additional: ".to_owned(), 9)]);
    }

    #[test]
    fn weather_runtime_dual_slot_and_single_call_step() {
        let mut world = TruckWorld::new();
        assert!(!world.core.weather.active_slot_present);
        assert!(!world.core.weather.world_slot_present);
        assert!(!world.core.weather.oracle_snapshot().has_truck);

        world.core.weather.bind_world_presenter();
        assert!(world.core.weather.world_slot_present);
        assert!(!world.core.weather.active_slot_present);
        assert!(world.core.weather.has_dev_obj());

        world.core.weather.bind_active_presenter();
        world.core.weather.set_schedule(12.5, 0.25, 24.0, 1.0);
        world.core.weather.set_wave_scale(0.6);
        world.core.weather.update_flags(u32::MAX, 0x10000);
        world.core.weather.set_active_fog_flag(1);

        // Flag 0x10000 pauses clock advance until cleared (matching CopterWorld_Setup / Copter_ResetPlayers).
        let out_paused = world.core.weather.step_frame(0.016, 10.0, 0, true);
        assert!(out_paused.daylight.stillness.is_finite());
        assert_eq!(world.core.weather.oracle_snapshot().truck_hour, 12.5);

        world.core.weather.update_flags(!0x10000, 0);
        let out = world.core.weather.step_frame(0.5, 10.5, 0, true);
        assert!(out.daylight.stillness.is_finite());
        let snap = world.core.weather.oracle_snapshot();
        assert!(snap.has_truck);
        assert!(snap.truck_hour > 12.5);
        assert!((world.core.weather.active_sun_angle() - 0.25 * TWO_PI_RETAIL).abs() < 0.05);

        world.core.weather.clear_active_slot();
        assert!(!world.core.weather.oracle_snapshot().has_truck);
        assert!(world.core.weather.world_slot_present);
        world.core.weather.clear_world_slot();
        assert!(!world.core.weather.has_dev_obj());
    }

    #[test]
    fn history_registry_overflow_invokes_host_fatal() {
        let mut world = TruckWorld::new();
        let mut host = DummyHost::new();
        let h = world
            .core
            .histories
            .create(FilterWindow::Box, 0.12, None, 0)
            .expect("valid filter");
        world.core.histories.fill(h, 100.0_f32.to_bits(), 0);
        host.mv_t = 50.0; // older than all stored 100.0 -> overflow
        world.history_record(h, 1.5_f32.to_bits(), "test_hist", &mut host);
        assert_eq!(host.fatals.len(), 1);
        assert!(host.fatals[0].contains("test_hist"));
        assert!(world.core.histories.destroy(h));
        assert!(!world.core.histories.destroy(h));
    }

    #[test]
    fn despawned_target_car_clears_target_and_trailer_cleanly() {
        let mut world = TruckWorld::new();
        seed_test_road_graph(&mut world.ai, "room_aa_001");
        let mut host = DummyHost::new();
        let room = HostNodeHandle(0x1000);
        let mat = Mat3x4::translation(Vec3::new(0.0, 10.0, 20.0));
        let id = world.copter_create(room, mat, 300.0_f32.to_bits() as i32, &mut host);

        let (car, body) = spawn_owned_test_car(
            &mut world,
            VehicleKind::Tractor,
            Vec3::new(0.0, 25.0, 0.0),
            Vec3::new(0.0, 10.0, 0.0),
            2,
        );
        let (trailer, _) = spawn_owned_test_car(
            &mut world,
            VehicleKind::Trailer,
            Vec3::new(0.0, 15.0, 0.0),
            Vec3::new(0.0, 10.0, 0.0),
            0,
        );
        world.core.vehicles.get_mut(car).unwrap().hitch_partner = Some(trailer);
        world.core.player_view.player_car = Some(car);
        host.los_hit = Some(Some(body));
        world.copter_chase_6(id, Some(car), &mut host);
        world.copter_update_all(id, &mut host);
        assert_eq!(world.copter_target(id), Some(car));

        // Despawn the chased vehicle (`vehicles.get(target)` now returns `None`).
        world.destroy_vehicle(car);
        world.copter_update_all(id, &mut host);
        assert_eq!(world.copter_target(id), None);
        assert_eq!(
            world
                .core
                .copters
                .get(id)
                .expect("live copter")
                .target_trailer,
            None
        );
    }

    #[test]
    fn copter_los_parity_handles_miss_non_car_and_trailer() {
        let mut world = TruckWorld::new();
        seed_test_road_graph(&mut world.ai, "room_aa_001");
        let mut host = DummyHost::new();
        let room = HostNodeHandle(0x1000);
        let mat = Mat3x4::translation(Vec3::new(0.0, 10.0, 20.0));
        let id = world.copter_create(room, mat, 300.0_f32.to_bits() as i32, &mut host);

        let (solo_car, _) = spawn_owned_test_car(
            &mut world,
            VehicleKind::Standard,
            Vec3::new(0.0, 50.0, 0.0),
            Vec3::ZERO,
            1,
        );
        let (other_car, other_body) = spawn_owned_test_car(
            &mut world,
            VehicleKind::Standard,
            Vec3::new(500.0, 500.0, 0.0),
            Vec3::ZERO,
            0,
        );
        let _ = other_car;

        let c = world.core.copters.get(id).expect("live copter");
        host.los_hit = None;
        assert_eq!(
            c.nearest_visible(1, 0, &world.core.vehicles, &world.core.fleet, &mut host),
            None
        );
        // Deviation DEV-015: non-car geometry blocks LOS even when target has no trailer.
        host.los_hit = Some(None);
        assert_eq!(
            c.nearest_visible(1, 0, &world.core.vehicles, &world.core.fleet, &mut host),
            None
        );
        host.los_hit = Some(Some(other_body));
        assert_eq!(
            c.nearest_visible(1, 0, &world.core.vehicles, &world.core.fleet, &mut host),
            None
        );

        world.destroy_vehicle(solo_car);
        let (trailer_car, _) = spawn_owned_test_car(
            &mut world,
            VehicleKind::Tractor,
            Vec3::new(0.0, 50.0, 0.0),
            Vec3::ZERO,
            1,
        );
        let (trailer, trailer_body) = spawn_owned_test_car(
            &mut world,
            VehicleKind::Trailer,
            Vec3::new(0.0, 40.0, 0.0),
            Vec3::ZERO,
            0,
        );
        world
            .core
            .vehicles
            .get_mut(trailer_car)
            .unwrap()
            .hitch_partner = Some(trailer);
        let c = world.core.copters.get(id).expect("live copter");
        host.los_hit = Some(None);
        assert_eq!(
            c.nearest_visible(1, 0, &world.core.vehicles, &world.core.fleet, &mut host),
            None
        );
        host.los_hit = Some(Some(trailer_body));
        assert_eq!(
            c.nearest_visible(1, 0, &world.core.vehicles, &world.core.fleet, &mut host),
            Some(trailer_car)
        );
    }

    #[test]
    fn truck_core_owns_mover_fleet_integrated_with_id_pool_and_catalog() {
        use crate::catalog::{CAR_MODEL_RECORD_SIZE, CarModelDesc};
        use crate::fleet::MoverKind;
        use crate::host::{SceneFxEvent, SceneKnockOverCmd, SceneQueryHit, SceneQueryKind};

        struct StubSceneHost;
        impl SceneHost for StubSceneHost {
            fn node_root(&mut self, node: HostNodeHandle) -> HostNodeHandle {
                node
            }
            fn node_parent(&mut self, _node: HostNodeHandle) -> HostNodeHandle {
                HostNodeHandle::NULL
            }
            fn node_name(&mut self, _node: HostNodeHandle) -> Option<String> {
                None
            }
            fn query_room_transition(
                &mut self,
                room: HostNodeHandle,
                _from: Vec3,
                _to: Vec3,
            ) -> Option<HostNodeHandle> {
                Some(room)
            }
            fn lookup_room_with_flag(
                &mut self,
                room: HostNodeHandle,
                _from: Vec3,
                _to: Vec3,
            ) -> (Option<HostNodeHandle>, bool) {
                (Some(room), false)
            }
            fn node_get_local_matrix(&mut self, _node: HostNodeHandle) -> Mat3x4 {
                Mat3x4::IDENTITY
            }
            fn node_get_world_matrix(&mut self, _node: HostNodeHandle) -> Mat3x4 {
                Mat3x4::IDENTITY
            }
            fn node_apply_matrix(&mut self, _node: HostNodeHandle, _mat: Mat3x4, _checked: bool) {}
            fn switch_select(&mut self, _node: HostNodeHandle, _idx: i32, _checked: bool) {}
            fn query_scene(
                &mut self,
                _kind: SceneQueryKind,
                _skip: Option<MoverId>,
                _room: HostNodeHandle,
                _from: Vec3,
                _to: Vec3,
                _radius: f32,
            ) -> Option<SceneQueryHit> {
                None
            }
            fn game_time(&mut self) -> f64 {
                50.0
            }
            fn frame_time(&mut self) -> f64 {
                1.0 / 60.0
            }
            fn main_view_time(&mut self) -> f64 {
                50.0
            }
            fn main_view_dt(&mut self) -> f64 {
                1.0 / 60.0
            }
            fn rng_i32(&mut self) -> i32 {
                16384
            }
            fn gravity(&self) -> Vec3 {
                Vec3::new(0.0, 0.0, -9.81)
            }
            fn restitution(&self) -> f32 {
                0.4
            }
            fn camera_matrix(&self) -> Mat3x4 {
                Mat3x4::IDENTITY
            }
            fn is_net_guest(&self) -> bool {
                false
            }
            fn on_fx_event(&mut self, _event: SceneFxEvent) {}
            fn on_knock_over_node(&mut self, _cmd: SceneKnockOverCmd) {}
            fn on_fatal(&mut self, msg: &str) {
                panic!("unexpected fatal: {msg}");
            }
        }

        let mut core = TruckCore::new();
        let mut raw = [0u8; CAR_MODEL_RECORD_SIZE];
        raw[..6].copy_from_slice(b"Car001");
        raw[192..196].copy_from_slice(&950.0_f32.to_le_bytes());
        let desc = CarModelDesc::from_wire_bytes(&raw).expect("valid model");
        core.catalog.models.obj_groups = [1, 0, 1, 1, 1, 1, 1, 1];
        core.catalog.models.records = vec![desc];

        let mut scene = StubSceneHost;
        let id = core.spawn_mover(
            &SpawnMoverParams {
                kind: MoverKind::TrashBox,
                host_node: HostNodeHandle(77),
                room: HostNodeHandle(11),
                node_name: "Car001".to_owned(),
                resource_cluster_name: "cl01".to_owned(),
                ..SpawnMoverParams::default()
            },
            &mut scene,
        );
        assert_eq!(core.fleet.len(), 1);
        assert!(core.parked_setup(id, ModelId::from_catalog(0).unwrap(), 2, &mut scene));
        let packed = core
            .pack_scenery_body_resource(id, "room_01")
            .expect("packed scenery resource");
        assert!(packed.only_if_existing);
        assert_eq!(packed.payload.len(), 156);
        assert!(core.destroy_mover(id));
        assert!(core.fleet.is_empty());
    }

    #[test]
    fn truck_core_owns_cab_fleet_split_borrow_lifecycle_and_hitch() {
        use crate::cab::{HitchBridge, HitchPairParams};
        use crate::catalog::CarTypeRecord;
        use crate::host::{
            SceneFxEvent, SceneKnockOverCmd, SceneQueryHit, SceneQueryKind, SurfaceMaterial,
        };
        use openkor_physics::hitch::{ExactJointRequest, ExactJointResponse};

        struct CabSceneHost {
            main_view_time: f64,
        }

        impl SceneHost for CabSceneHost {
            fn node_root(&mut self, node: HostNodeHandle) -> HostNodeHandle {
                node
            }
            fn node_parent(&mut self, _node: HostNodeHandle) -> HostNodeHandle {
                HostNodeHandle::NULL
            }
            fn node_name(&mut self, _node: HostNodeHandle) -> Option<String> {
                None
            }
            fn query_room_transition(
                &mut self,
                room: HostNodeHandle,
                _from: Vec3,
                _to: Vec3,
            ) -> Option<HostNodeHandle> {
                Some(room)
            }
            fn lookup_room_with_flag(
                &mut self,
                room: HostNodeHandle,
                _from: Vec3,
                _to: Vec3,
            ) -> (Option<HostNodeHandle>, bool) {
                (Some(room), false)
            }
            fn node_get_local_matrix(&mut self, _node: HostNodeHandle) -> Mat3x4 {
                Mat3x4::IDENTITY
            }
            fn node_get_world_matrix(&mut self, _node: HostNodeHandle) -> Mat3x4 {
                Mat3x4::IDENTITY
            }
            fn node_apply_matrix(&mut self, _node: HostNodeHandle, _mat: Mat3x4, _checked: bool) {}
            fn switch_select(&mut self, _node: HostNodeHandle, _idx: i32, _checked: bool) {}
            fn query_scene(
                &mut self,
                _kind: SceneQueryKind,
                _skip: Option<MoverId>,
                room: HostNodeHandle,
                from: Vec3,
                to: Vec3,
                _radius: f32,
            ) -> Option<SceneQueryHit> {
                let dz = to.z - from.z;
                let t = if dz.abs() > 1e-6 {
                    (-from.z / dz).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                Some(SceneQueryHit {
                    raw_flags: 1,
                    point: Vec3::new(
                        from.x + (to.x - from.x) * t,
                        from.y + (to.y - from.y) * t,
                        0.0,
                    ),
                    normal: Vec3::new(0.0, 0.0, 1.0),
                    hit_node: room,
                    material: Some(SurfaceMaterial {
                        kind0: 1,
                        kind1: 1,
                        param_count: 1,
                        params_bits: [0.5_f32.to_bits(), 0, 0, 0],
                    }),
                    ..SceneQueryHit::default()
                })
            }
            fn game_time(&mut self) -> f64 {
                50.0
            }
            fn frame_time(&mut self) -> f64 {
                1.0 / 60.0
            }
            fn main_view_time(&mut self) -> f64 {
                self.main_view_time
            }
            fn main_view_dt(&mut self) -> f64 {
                1.0 / 60.0
            }
            fn rng_i32(&mut self) -> i32 {
                12345
            }
            fn gravity(&self) -> Vec3 {
                Vec3::new(0.0, 0.0, -9.81)
            }
            fn restitution(&self) -> f32 {
                0.4
            }
            fn camera_matrix(&self) -> Mat3x4 {
                Mat3x4::IDENTITY
            }
            fn is_net_guest(&self) -> bool {
                false
            }
            fn on_fx_event(&mut self, _event: SceneFxEvent) {}
            fn on_knock_over_node(&mut self, _cmd: SceneKnockOverCmd) {}
            fn on_fatal(&mut self, msg: &str) {
                panic!("unexpected fatal: {msg}");
            }
        }

        struct StubBridge;
        impl<H: SceneHost> HitchBridge<H> for StubBridge {
            fn solve_exact_joint(&mut self, _req: &ExactJointRequest) -> ExactJointResponse {
                ExactJointResponse::default()
            }
            fn align_and_place(
                &mut self,
                _cabs: &mut CabFleet,
                _catalog: &CarCatalog,
                _host: &mut H,
                _mat_t: Mat3x4,
                _mat_r: Mat3x4,
            ) -> bool {
                true
            }
        }

        let mut core = TruckCore::new();
        let mut rec = CarTypeRecord {
            mass_96: 5000.0,
            inertia_412: [1.5, 2.5, 1.2],
            wheel_radius: 0.55,
            wheel_count_2144: 4,
            total_wheel_count_2148: 4,
            gear_count: 6,
            gear_ratio: [
                0.0, -3.5, 3.2, 2.1, 1.4, 1.0, 0.78, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            final_drive: 3.7,
            max_torque: 650.0,
            torque_rpm: 2400.0,
            engine_brake: 0.08,
            engine_param_200: 0.05,
            hitch_z: 3.0,
            tractor_pt: [0.0, -2.5, 0.8],
            trailer_pt: [0.0, 2.5, 0.8],
            steer_param_864: 0.65,
            steer_param_868: 0.65,
            mass_scale_844: 1.0,
            ..CarTypeRecord::default()
        };
        let mounts = [
            [-1.1_f32, 2.0, -0.3],
            [1.1, 2.0, -0.3],
            [-1.1, -2.0, -0.3],
            [1.1, -2.0, -0.3],
        ];
        for (i, &m) in mounts.iter().enumerate() {
            rec.wheel_mounts_424[i] = m;
            rec.wheel_drive_flags[i] = if i >= 2 { 1 } else { 0 };
            rec.wheel_steer_flags[i] = if i < 2 { 1 } else { 0 };
            rec.wheel_brake_flags[i] = 1;
            rec.susp_min_716[i] = 0.15;
            rec.susp_travel_748[i] = 0.35;
            rec.wheel_stiffness_780[i] = 45_000.0;
            rec.wheel_damping_812[i] = 3_500.0;
        }
        core.catalog.types.records = vec![rec];
        core.catalog.types.type_groups[0] = 1;

        let mut host = CabSceneHost {
            main_view_time: 100.0,
        };
        let mut mat_t = Mat3x4::IDENTITY;
        mat_t.m[11] = 1.0;
        let tractor = core.spawn_cab(
            HostNodeHandle(11),
            mat_t,
            0,
            Mat3x4::IDENTITY,
            None,
            &mut host,
        );
        let mut mat_r = mat_t;
        mat_r.m[10] = -6.0;
        let trailer = core.spawn_cab(
            HostNodeHandle(11),
            mat_r,
            0,
            Mat3x4::IDENTITY,
            None,
            &mut host,
        );
        // Semitrailers carry 3 or 5 wheels (rear axle + virtual hitch wheel) for `Trailer_SaddleLoad`.
        {
            let tr = core.cabs.get_mut(trailer).expect("live trailer");
            tr.wheels.wheel_count_3540 = 5;
            tr.wheels.hubs_7356[0].y = -2.0;
            tr.wheels.hubs_7356[2].y = -3.0;
            tr.wheels.hubs_7356[4].y = 2.5;
        }
        assert_eq!(core.cabs.len(), 2);
        assert_eq!(core.histories.len(), 4);

        core.cab_start_engine(tractor, &mut host);
        host.main_view_time += 0.05;
        core.cab_update_tach(tractor, 1600.0, &mut host);
        host.main_view_time += 0.05;
        core.cab_drive_step(tractor, &mut host);
        core.cab_pedal_step(tractor, &mut host);
        core.cab_check_damage(tractor, &mut host);
        let _ = core.cab_state_step(tractor, &mut host);

        let pair = HitchPairParams {
            tractor_body_mat: mat_t,
            trailer_body_mat: mat_r,
            tractor_mass: 5000.0,
            trailer_mass: 8000.0,
            tractor_inertia: Vec3::new(1.5, 2.5, 1.2),
            trailer_inertia: Vec3::new(2.0, 3.5, 1.5),
        };
        let mut hitch_state = 0_i64;
        let mut bridge = StubBridge;
        let _ = core.cab_solve_hitch(
            tractor,
            trailer,
            &pair,
            &mut hitch_state,
            &mut host,
            &mut bridge,
        );

        assert!(core.destroy_cab(tractor));
        assert!(core.destroy_cab(trailer));
        assert!(core.cabs.is_empty());
        assert_eq!(core.histories.len(), 0);
    }

    #[test]
    fn sparks_and_faders_parity() {
        let mut tw = TruckWorld::new();
        let mut host = DummyHost::new();

        // n = 4 -> strength = 4 * 0.01 = 0.04 < 0.05 -> spark burst runs, no fader spawned.
        assert!(tw.sparks_burst([1.0, 2.0, 3.0], [0.0, 0.0, 1.0], 4, &mut host));
        assert!(host.spawned_faders.is_empty());

        // n = 50 -> strength = 50 * 0.01 = 0.5, duration = 0.5, atten_quad = 0.08.
        assert!(tw.sparks_burst([1.0, 2.0, 3.0], [0.0, 0.0, 1.0], 50, &mut host));
        assert_eq!(host.spawned_faders.len(), 1);
        let (h1, desc) = host.spawned_faders[0];
        assert!((desc.rgb[0] - 0.5).abs() < 1e-6);
        assert_eq!(desc.color[2].to_bits(), SPARK_FADER_ATTEN_QUAD.to_bits());

        // Step at +0.25s -> half opacity (0.5).
        host.mv_t = 10.25;
        tw.sparks_step_frame(&mut host);
        assert_eq!(host.fader_alphas.len(), 1);
        assert_eq!(host.fader_alphas[0].0, h1);
        assert!((host.fader_alphas[0].1 - 0.5).abs() < 1e-6);

        // Step at +0.6s (> 0.5s duration) -> fader expires and destroys light.
        host.mv_t = 10.6;
        tw.sparks_step_frame(&mut host);
        assert_eq!(host.destroyed_faders, vec![h1]);
        assert!(tw.faders.is_empty());

        // Spawn another and reset via `sparks_reset` -> destroys active fader.
        assert!(tw.sparks_burst([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 100, &mut host));
        assert_eq!(tw.faders.len(), 1);
        tw.sparks_reset(&mut host);
        assert!(tw.faders.is_empty());
        assert_eq!(host.destroyed_faders.len(), 2);
    }
}
