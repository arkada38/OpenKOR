use openkor_audio::WorldAudioFrameInput;
use openkor_formats::cp1251::encode_cp1251;
use openkor_render::{RenderEngine, RenderError};
use openkor_scene::ClusterId;
use openkor_ui::{SinglePlayerStartOptions, UiScreen};
use openkor_world::mp_sync::MultiplayerStartConfig;
use openkor_world::native_host::{
    RetailStartOptions, WorldLoadPhase, WorldLoadRequest, WorldLoadSession, WorldLoadStepOutcome,
};
use openkor_world::tr_replay::{TrReplay, TrReplayHeader};
use std::collections::VecDeque;
use std::sync::Arc;

use super::super::input_ffb::sync_ui_keybindings;
use super::LiveGameSession;

/// Deferred world load request stepped through dynamic CPU + GPU loading stages behind
/// `UiScreen::Loading` so `m16\loadrunner.txr` advances smoothly across frames.
#[derive(Debug, Clone)]
pub(in crate::live_game) enum PendingWorldLoadKind {
    NewGame {
        driver_name: String,
        options: SinglePlayerStartOptions,
    },
    LoadSave {
        profile_path: String,
        save_name: String,
    },
    Multiplayer(Box<MultiplayerStartConfig>),
}

#[derive(Debug, Clone)]
pub(in crate::live_game) enum GpuLoadStep {
    UnloadStaleClusters,
    RegisterClusterRes {
        cluster: ClusterId,
        res_path: String,
        is_base: bool,
    },
    DiscoverVisualsAndSky,
    InitTerrainRenderer,
    WarmupPipelines {
        enqueued: bool,
        total: usize,
        done: usize,
    },
    WarmupGpuScene,
}

impl GpuLoadStep {
    /// Weight for a non-base map cluster `.res` pack (shared with `estimate_gpu_load_weight`).
    pub(in crate::live_game) const MAP_CLUSTER_RES_WEIGHT: f32 = 1.0;

    /// Calibrated against post-optimization release Metal timings (`~1.0` ≈ `1 ms`:
    /// `COMMON.RES` ~1.8 ms, `TRUCKS`/`CABINES` ~5 ms each, map `.res` ~0.3-1 ms,
    /// `DiscoverVisualsAndSky` ~3.7 ms, `UnloadStaleClusters` ~5 ms, `WarmupPipelines` ~16 ms,
    /// `WarmupGpuScene` ~8 ms).
    pub(in crate::live_game) fn weight(&self) -> f32 {
        match self {
            Self::UnloadStaleClusters => 5.0,
            Self::RegisterClusterRes {
                res_path, is_base, ..
            } => {
                let lower = res_path.to_ascii_lowercase();
                if lower.contains("trucks") || lower.contains("cabines") {
                    5.0
                } else if *is_base {
                    2.0
                } else {
                    Self::MAP_CLUSTER_RES_WEIGHT
                }
            }
            Self::DiscoverVisualsAndSky => 4.0,
            Self::InitTerrainRenderer => 5.0,
            Self::WarmupPipelines { .. } => 16.0,
            Self::WarmupGpuScene => 8.0,
        }
    }
}

#[derive(Debug)]
pub(in crate::live_game) enum LoadPipelineStage {
    Cpu {
        session: WorldLoadSession,
        pre_unloaded: bool,
    },
    Gpu {
        queue: VecDeque<GpuLoadStep>,
    },
    Finalize,
}

#[derive(Debug)]
pub(in crate::live_game) struct PendingWorldLoad {
    pub(in crate::live_game) kind: PendingWorldLoadKind,
    pub(in crate::live_game) stage: LoadPipelineStage,
    pub(in crate::live_game) cpu_phases: Vec<WorldLoadPhase>,
    pub(in crate::live_game) cold_routes: bool,
    pub(in crate::live_game) gpu_weight_total: f32,
    pub(in crate::live_game) gpu_weight_done: f32,
    pub(in crate::live_game) last_progress: f32,
    pub(in crate::live_game) started_at: std::time::Instant,
}

/// Calibrated against post-optimization release Metal timings (`~1.0` ≈ `1 ms`;
/// `NewGame` ~129 ms total: `ComputingRoutes` ~38 ms, `SpawningWorld` ~19 ms,
/// `LoadingWorldData` ~9 ms, `LoadingTerrain` ~5 ms, `LoadingStartArea` ~13 ms, GPU ~41 ms;
/// `F9 LoadSave` ~50 ms total).
pub(in crate::live_game) const fn world_load_phase_weight(
    phase: WorldLoadPhase,
    is_load_save: bool,
    cold_routes: bool,
) -> f32 {
    match phase {
        WorldLoadPhase::ReadingSave => 2.0,
        WorldLoadPhase::PreparingWorld => 2.0,
        WorldLoadPhase::LoadingRoads => 25.0,
        WorldLoadPhase::LoadingWorldData => 9.0,
        WorldLoadPhase::ComputingRoutes => {
            if cold_routes {
                38.0
            } else {
                3.0
            }
        }
        WorldLoadPhase::SpawningWorld => {
            if is_load_save {
                1.0
            } else {
                18.0
            }
        }
        WorldLoadPhase::LoadingTerrain => 5.0,
        WorldLoadPhase::LoadingStartArea => 12.0,
    }
}

impl PendingWorldLoad {
    pub(in crate::live_game) fn new(
        kind: PendingWorldLoadKind,
        ai_loaded_subdir: &str,
        route_tables_empty: bool,
        estimated_gpu_weight: f32,
    ) -> Self {
        let req = match &kind {
            PendingWorldLoadKind::NewGame {
                driver_name,
                options,
            } => WorldLoadRequest::NewGame {
                driver_name: driver_name.clone(),
                retail_options: Some(RetailStartOptions {
                    arcade: options.arcade,
                    start_car: options.start_car,
                    traffic_pct: options.traffic,
                    day_pct: options.day_length,
                    weather_pct: options.weather,
                }),
            },
            PendingWorldLoadKind::LoadSave {
                profile_path,
                save_name,
            } => WorldLoadRequest::LoadSave {
                profile_path: profile_path.clone(),
                save_name_cp1251: encode_cp1251(save_name),
            },
            PendingWorldLoadKind::Multiplayer(cfg) => WorldLoadRequest::Multiplayer(cfg.clone()),
        };
        let cpu_phases = WorldLoadSession::expected_phases(&req, ai_loaded_subdir);
        let cold_routes = route_tables_empty || cpu_phases.contains(&WorldLoadPhase::LoadingRoads);
        let session = WorldLoadSession::new(req);
        Self {
            kind,
            stage: LoadPipelineStage::Cpu {
                session,
                pre_unloaded: false,
            },
            cpu_phases,
            cold_routes,
            gpu_weight_total: estimated_gpu_weight.max(0.0),
            gpu_weight_done: 0.0,
            last_progress: 0.0,
            started_at: std::time::Instant::now(),
        }
    }

    fn is_load_save(&self) -> bool {
        matches!(self.kind, PendingWorldLoadKind::LoadSave { .. })
    }

    fn cpu_weight_total(&self) -> f32 {
        let save = self.is_load_save();
        self.cpu_phases
            .iter()
            .map(|&p| world_load_phase_weight(p, save, self.cold_routes))
            .sum::<f32>()
    }

    fn cpu_weight_before(&self, current: WorldLoadPhase, phase_fraction: f32) -> f32 {
        let save = self.is_load_save();
        let mut done = 0.0_f32;
        for &p in &self.cpu_phases {
            if p == current {
                done += world_load_phase_weight(p, save, self.cold_routes)
                    * phase_fraction.clamp(0.0, 1.0);
                break;
            }
            done += world_load_phase_weight(p, save, self.cold_routes);
        }
        done
    }

    fn compute_progress_cpu(&mut self, next_phase: WorldLoadPhase, phase_fraction: f32) -> f32 {
        let total = (self.cpu_weight_total() + self.gpu_weight_total).max(1.0);
        let done = self.cpu_weight_before(next_phase, phase_fraction);
        let p = (done / total).clamp(0.0, 0.99).max(self.last_progress);
        self.last_progress = p;
        p
    }

    fn compute_progress_gpu(&mut self) -> f32 {
        let cpu_total = self.cpu_weight_total();
        let total = (cpu_total + self.gpu_weight_total).max(1.0);
        let p = ((cpu_total + self.gpu_weight_done) / total)
            .clamp(0.0, 0.99)
            .max(self.last_progress);
        self.last_progress = p;
        p
    }

    pub(super) fn is_gpu_stage(&self) -> bool {
        matches!(self.stage, LoadPipelineStage::Gpu { .. })
    }
}

impl LiveGameSession {
    /// Returns `true` only when a fully loaded world is active and no incremental load is mid-flight.
    #[inline]
    pub(in crate::live_game) fn is_world_ready(&self) -> bool {
        self.world_loaded && self.host.env.world_loaded && self.pending_load.is_none()
    }

    /// Synchronizes `self.world_loaded` with `self.host.env.world_loaded` and notifies `dev_menu`
    /// whenever an active world transitions to unloaded.
    fn sync_world_loaded_flag(&mut self) {
        let now = self.host.env.world_loaded;
        if self.world_loaded && !now {
            self.ui.dev_menu.on_world_unloaded();
            self.dev_cabin_auto_reload = false;
            self.dev_cabin_auto_reload_accum_secs = 0.0;
            self.pending_render_debug_view = Some(openkor_render::RenderDebugView::Off);
        }
        self.world_loaded = now;
    }

    /// Estimates upcoming GPU loading weight from currently unregistered clusters and warmup cost.
    fn estimate_gpu_load_weight(&self) -> f32 {
        if self.ui_renderer.is_none() {
            return 0.0;
        }
        let mut weight = GpuLoadStep::WarmupPipelines {
            enqueued: false,
            total: 0,
            done: 0,
        }
        .weight()
            + GpuLoadStep::WarmupGpuScene.weight();
        for (cid, res_path, is_base) in self.renderer.unregistered_mounted_clusters(&self.host) {
            weight += GpuLoadStep::RegisterClusterRes {
                cluster: cid,
                res_path,
                is_base,
            }
            .weight();
        }
        if self.renderer.needs_visuals_or_sky_discovery(&self.host) {
            weight += GpuLoadStep::DiscoverVisualsAndSky.weight();
        }
        if self.renderer.needs_terrain_renderer_init(&self.host) {
            weight += GpuLoadStep::InitTerrainRenderer.weight();
        }
        // Account for an unregistered start map cluster on cold boot when no map cluster is mounted yet.
        if self.host.env.scene.mounted_map_clusters().is_empty() {
            weight += GpuLoadStep::MAP_CLUSTER_RES_WEIGHT;
        }
        weight
    }

    /// Materializes the exact GPU loading steps required for the newly mounted world.
    fn build_gpu_load_queue(&self) -> VecDeque<GpuLoadStep> {
        let mut queue = VecDeque::new();
        if !self.renderer.stale_gpu_clusters(&self.host).is_empty()
            || self.renderer.needs_terrain_unload(&self.host)
        {
            queue.push_back(GpuLoadStep::UnloadStaleClusters);
        }
        for (cluster, res_path, is_base) in self.renderer.unregistered_mounted_clusters(&self.host)
        {
            queue.push_back(GpuLoadStep::RegisterClusterRes {
                cluster,
                res_path,
                is_base,
            });
        }
        if self.renderer.needs_visuals_or_sky_discovery(&self.host) {
            queue.push_back(GpuLoadStep::DiscoverVisualsAndSky);
        }
        if self.renderer.needs_terrain_renderer_init(&self.host) {
            queue.push_back(GpuLoadStep::InitTerrainRenderer);
        }
        queue.push_back(GpuLoadStep::WarmupPipelines {
            enqueued: false,
            total: 0,
            done: 0,
        });
        queue.push_back(GpuLoadStep::WarmupGpuScene);
        queue
    }

    pub(in crate::live_game) fn enqueue_world_load(&mut self, kind: PendingWorldLoadKind) {
        self.ui.economy = None;
        self.host.env.ui_events.pending_end_game = None;
        self.host.env.ui_events.pending_movies.clear();
        self.audio.update(None, &WorldAudioFrameInput::default());
        let est_gpu = self.estimate_gpu_load_weight();
        let route_tables_empty = self.host.world.ai.route_tables[0].is_empty();
        let job = PendingWorldLoad::new(
            kind,
            self.host.env.ai_loaded_subdir(),
            route_tables_empty,
            est_gpu,
        );
        self.pending_load = Some(job);
        self.loading_frame_presented = false;
        self.gpu_step_armed = false;
        self.ui.screen = UiScreen::Loading { progress: 0.0 };
    }

    /// Advances the active CPU world-load stage (or `InitSessionState` / `Finalize`) by one
    /// bounded slice so each milestone presents an updated loading screen frame without blocking.
    pub(in crate::live_game) fn advance_pending_world_load(&mut self) {
        const AI_SLICE_BUDGET_MS: u128 = 16;

        let Some(mut job) = self.pending_load.take() else {
            return;
        };
        match core::mem::replace(&mut job.stage, LoadPipelineStage::Finalize) {
            LoadPipelineStage::Cpu {
                mut session,
                mut pre_unloaded,
            } => {
                // Preserve retail pre-boot unload on NewGame/Multiplayer so `dev_menu` and world
                // state clear even if `boot_assets()` subsequently fails.
                if !pre_unloaded {
                    pre_unloaded = true;
                    if matches!(
                        job.kind,
                        PendingWorldLoadKind::NewGame { .. } | PendingWorldLoadKind::Multiplayer(_)
                    ) && self.world_loaded
                    {
                        self.host.unload_world();
                        self.sync_world_loaded_flag();
                    }
                    match &job.kind {
                        PendingWorldLoadKind::NewGame { driver_name, .. } => {
                            self.config.driver_name = driver_name.clone();
                        }
                        PendingWorldLoadKind::Multiplayer(cfg) => {
                            self.config.driver_name = cfg.driver_name.clone();
                        }
                        PendingWorldLoadKind::LoadSave { .. } => {}
                    }
                }

                // Ensure player auto_gearbox preference is applied before `LoadStartArea` spawns cab.
                if matches!(
                    session.current_phase(),
                    WorldLoadPhase::PreparingWorld | WorldLoadPhase::LoadingStartArea
                ) {
                    self.host.env.input.auto_gearbox = i32::from(self.ui.options.auto_gearbox);
                }

                let slice_start = std::time::Instant::now();
                let start_phase = session.current_phase();
                let headless = self.ui_renderer.is_none();
                let outcome = loop {
                    let batch = if headless {
                        usize::MAX
                    } else if session.is_in_ai_step() {
                        4
                    } else {
                        1
                    };
                    match session.step(&mut self.host, batch) {
                        Ok(out) => {
                            self.sync_world_loaded_flag();
                            match out {
                                WorldLoadStepOutcome::Done => break Ok(out),
                                WorldLoadStepOutcome::Continue { phase, .. } => {
                                    // Keep `auto_gearbox` aligned once `boot_assets` completes.
                                    if matches!(
                                        start_phase,
                                        WorldLoadPhase::PreparingWorld
                                            | WorldLoadPhase::ReadingSave
                                    ) {
                                        self.host.env.input.auto_gearbox =
                                            i32::from(self.ui.options.auto_gearbox);
                                    }
                                    // Yield immediately on milestone change so each progress checkpoint renders,
                                    // or when the ~16 ms frame budget expires within an AI loop.
                                    if headless
                                        || !session.is_in_ai_step()
                                        || phase != start_phase
                                        || slice_start.elapsed().as_millis() >= AI_SLICE_BUDGET_MS
                                    {
                                        break Ok(out);
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            self.sync_world_loaded_flag();
                            break Err(err);
                        }
                    }
                };

                match outcome {
                    Err(err) => {
                        self.fail_pending_world_load(&job.kind, &err.to_string());
                    }
                    Ok(WorldLoadStepOutcome::Continue {
                        phase,
                        phase_fraction,
                    }) => {
                        let progress = job.compute_progress_cpu(phase, phase_fraction);
                        job.stage = LoadPipelineStage::Cpu {
                            session,
                            pre_unloaded,
                        };
                        self.ui.screen = UiScreen::Loading { progress };
                        self.pending_load = Some(job);
                    }
                    Ok(WorldLoadStepOutcome::Done) => {
                        self.init_loaded_session_state(&job.kind);
                        if self.ui_renderer.is_none() {
                            job.last_progress = 1.0;
                            job.stage = LoadPipelineStage::Finalize;
                            self.ui.screen = UiScreen::Loading { progress: 1.0 };
                            self.pending_load = Some(job);
                        } else {
                            let queue = self.build_gpu_load_queue();
                            job.gpu_weight_total =
                                queue.iter().map(GpuLoadStep::weight).sum::<f32>();
                            job.gpu_weight_done = 0.0;
                            let progress = job.compute_progress_gpu();
                            job.stage = LoadPipelineStage::Gpu { queue };
                            self.ui.screen = UiScreen::Loading { progress };
                            self.pending_load = Some(job);
                        }
                    }
                }
            }
            LoadPipelineStage::Gpu { queue } => {
                // GPU steps execute inside `render(engine, ..)` once armed by `step_sim`.
                job.stage = LoadPipelineStage::Gpu { queue };
                self.pending_load = Some(job);
            }
            LoadPipelineStage::Finalize => {
                log::debug!(
                    "live_game: world load completed in {} ms",
                    job.started_at.elapsed().as_millis()
                );
                if let Some(pb) = self.playing_replay.as_ref() {
                    // Reproduce recorded gearbox & start-of-day hour for deterministic replay.
                    let replay_auto_gb = pb.replay.header.auto_gearbox;
                    let replay_hour = f64::from(pb.replay.header.start_hour % 24);
                    self.apply_auto_gearbox_to_player_cab(replay_auto_gb);
                    self.host.world.core.weather.state.hour = replay_hour;
                } else if self.record_replay_enabled
                    && self.recording_replay.is_none()
                    && matches!(job.kind, PendingWorldLoadKind::NewGame { .. })
                {
                    let sp = self.ui.options.sp;
                    self.recording_replay = Some(TrReplay {
                        header: TrReplayHeader {
                            driver_name: self.config.driver_name.clone(),
                            difficulty: u8::from(sp.arcade),
                            start_hour: (self.host.world.core.weather.active_hour() as u8) % 24,
                            weather_mode: sp.weather.clamp(0, 255) as u8,
                            traffic_mode: sp.traffic.clamp(0, 255) as u8,
                            auto_gearbox: self.ui.options.auto_gearbox,
                            fixed_dt_us: (self.config.fixed_dt_secs * 1_000_000.0).round() as u32,
                        },
                        frames: Vec::new(),
                    });
                }
                self.sync_effective_collision_patches();
                if let PendingWorldLoadKind::Multiplayer(cfg) = &job.kind {
                    self.ui.mp_mode = if cfg.is_host { 1 } else { 2 };
                    self.mp.endgame_elapsed_ms = 0.0;
                    let players = self.mp_players_ready_list();
                    self.ui.screen = UiScreen::open_mp_connect(cfg.is_host, players);
                    self.host
                        .pump_multiplayer_transport(self.mp.transport.as_mut());
                } else {
                    self.ui.mp_mode = 0;
                    self.ui.screen = UiScreen::InGame;
                }
            }
        }
    }

    /// Resets transient live-session fields, syncs keybindings/map cache, and starts music
    /// immediately after `WorldLoadSession` finishes CPU world setup (~0.8 ms).
    fn init_loaded_session_state(&mut self, kind: &PendingWorldLoadKind) {
        self.paused = false;
        self.host.env.paused = false;
        self.dev_sim_paused = false;
        self.dev_step_once = false;
        self.dev_scenario_runner = None;
        self.active_notice_card = None;
        self.active_screen_notice = None;
        self.cached_context_panel = None;
        self.ui.economy = None;
        self.ui.dev_menu.on_world_unloaded();
        self.dev_cabin_auto_reload = false;
        self.dev_cabin_auto_reload_accum_secs = 0.0;
        self.pending_render_debug_view = Some(openkor_render::RenderDebugView::Off);
        self.free_cam.active = false;
        let _ = self.photo_mode.exit();
        self.active_cutscene = None;
        self.last_stream_cam_pos = None;
        self.touch_cam.clear();
        self.renderer.cam_feel.reset_look();
        self.renderer.cam_feel.reset_on_snap();
        self.reset_touch_input_session();
        self.prev_gear_shift_flag = 0;
        self.hit_slot_last_time = [-10.0; 11];
        self.renderer.cab_look_yaw = 0.0;
        self.renderer.top_hud = self.ui.options.top_hud;
        self.ui.hud.close_side_panels();
        self.needs_scene_grab = false;
        self.was_frozen_backdrop = false;
        self.audio_baseline_ready = false;
        self.prev_air_brake_on = false;
        self.last_air_brake_idle_time = -10.0;
        self.last_starter_time = -10.0;
        self.engine_shutoff_frames = 0;
        self.prev_puncture_flag = 0;
        self.prev_breakdown_flag = 0;
        self.prev_player_effect_state = 0;
        self.trailer_hud_state = 0;
        self.trailer_detached_at_secs = -10.0;
        self.last_wreck_pop_time = -10.0;
        self.wreck_pop_seq = 0;
        self.sea_ambient_fade = 0.0;
        self.water_splash_ema = 0.0;
        self.renderer.reset_transient_fx();
        self.snap_interp_after_mutation();
        self.sim_accum = 0.0;
        self.last_render_alpha = 1.0;
        self.radar_state.reset();
        self.windscreen.reset();
        self.reset_achievements_for_run();
        self.clear_radio_pager();
        sync_ui_keybindings(
            &self.host.env.input.bindings,
            &mut self.ui.active_keys,
            &mut self.ui.active_alt_keys,
        );
        self.rebuild_map_cache();
        if self.audio.is_music_enabled()
            && !self.config.silent_audio
            && !self.audio.is_music_started()
        {
            let vfs = Arc::clone(&self.host.env.vfs);
            let _ = self.audio.start_music(vfs.as_ref());
        }
        self.last_status_note = Some(match kind {
            PendingWorldLoadKind::NewGame { driver_name, .. } => {
                format!("Started as {driver_name}")
            }
            PendingWorldLoadKind::LoadSave {
                profile_path,
                save_name,
            } => format!("Loaded {profile_path}/{save_name}"),
            PendingWorldLoadKind::Multiplayer(cfg) => {
                format!("Multiplayer ({:?})", cfg.race_type)
            }
        });
    }

    /// Executes one peeked GPU loading step inside `render(engine, ..)`.
    /// Pops the step and advances `UiScreen::Loading` strictly on `Ok(())`, so transient
    /// `RenderError::SurfaceLost` or zero-size surfaces retry cleanly without advancing to `100%`.
    pub(in crate::live_game) fn step_pending_gpu_load(
        &mut self,
        engine: &mut RenderEngine,
    ) -> Result<(), RenderError> {
        let step = match self.pending_load.as_ref().map(|j| &j.stage) {
            Some(LoadPipelineStage::Gpu { queue }) => queue.front().cloned(),
            _ => None,
        };
        let Some(step) = step else {
            return Ok(());
        };
        let step_t0 = std::time::Instant::now();
        match &step {
            GpuLoadStep::UnloadStaleClusters => {
                self.renderer.unload_stale_clusters(engine, &self.host);
            }
            GpuLoadStep::RegisterClusterRes {
                cluster,
                res_path,
                is_base,
            } => {
                self.renderer
                    .register_single_cluster(&self.host, *cluster, res_path, *is_base);
            }
            GpuLoadStep::DiscoverVisualsAndSky => {
                self.renderer.discover_visuals_and_sky(&self.host);
            }
            GpuLoadStep::InitTerrainRenderer => {
                self.renderer.init_terrain_renderer_if_needed(&self.host);
            }
            GpuLoadStep::WarmupPipelines {
                enqueued,
                total,
                done,
            } => {
                const PSO_SLICE_BUDGET_MS: u128 = 16;
                let mut total = *total;
                let mut done = *done;
                let mut remaining = if !*enqueued {
                    let classic_mode = self.renderer.classic_mode;
                    let opts = openkor_render::WarmupOptions {
                        classic_mode,
                        warm_pbr_maps: !classic_mode
                            && (self.renderer.assets.has_pbr_sidecars()
                                || self.renderer.cabin_3d.has_active_cabin()
                                || self.renderer.cubemap_cabin.has_active_cabin()),
                    };
                    total = engine.enqueue_warmup_pipelines(opts);
                    done = 0;
                    total
                } else {
                    total.saturating_sub(done)
                };
                let slice_start = std::time::Instant::now();
                let mut compiled_this_slice = 0usize;
                while remaining > 0 {
                    let next_remaining = engine.step_warmup_pipelines(1);
                    compiled_this_slice += remaining.saturating_sub(next_remaining).max(1);
                    remaining = next_remaining;
                    if slice_start.elapsed().as_millis() >= PSO_SLICE_BUDGET_MS {
                        break;
                    }
                }
                done = done.saturating_add(compiled_this_slice).min(total);
                if remaining > 0 {
                    let step_weight = step.weight();
                    if let Some(job) = self.pending_load.as_mut()
                        && let LoadPipelineStage::Gpu { queue } = &mut job.stage
                        && let Some(GpuLoadStep::WarmupPipelines {
                            enqueued: q_enq,
                            total: q_tot,
                            done: q_done,
                        }) = queue.front_mut()
                    {
                        let prev_frac = if total > 0 {
                            (*q_done as f32) / (total as f32)
                        } else {
                            0.0
                        };
                        let next_frac = if total > 0 {
                            (done as f32) / (total as f32)
                        } else {
                            1.0
                        };
                        *q_enq = true;
                        *q_tot = total;
                        *q_done = done;
                        job.gpu_weight_done += (next_frac - prev_frac).max(0.0) * step_weight;
                        let progress = job.compute_progress_gpu();
                        self.ui.screen = UiScreen::Loading { progress };
                    }
                    log::debug!(
                        "live_game: gpu warmup slice compiled {} PSOs ({}/{}) in {} ms",
                        compiled_this_slice,
                        done,
                        total,
                        step_t0.elapsed().as_millis()
                    );
                    return Ok(());
                }
                // All queued PSOs finished; advance only the remaining weight fraction when popping below.
                if let Some(job) = self.pending_load.as_mut()
                    && let LoadPipelineStage::Gpu { queue } = &mut job.stage
                    && let Some(GpuLoadStep::WarmupPipelines {
                        done: q_done,
                        total: q_tot,
                        ..
                    }) = queue.front()
                    && *q_tot > 0
                {
                    let already_counted = (*q_done as f32) / (*q_tot as f32) * step.weight();
                    job.gpu_weight_done = (job.gpu_weight_done - already_counted).max(0.0);
                }
            }
            GpuLoadStep::WarmupGpuScene => {
                let classic_mode = self.renderer.classic_mode;
                let had_pbr = !classic_mode
                    && (self.renderer.assets.has_pbr_sidecars()
                        || self.renderer.cabin_3d.has_active_cabin()
                        || self.renderer.cubemap_cabin.has_active_cabin());
                let batches = self.renderer.render_warmup(
                    engine,
                    &mut self.host,
                    Some(&mut self.windscreen),
                    self.ui_renderer.as_mut(),
                )?;
                if !classic_mode
                    && !had_pbr
                    && (self.renderer.assets.has_pbr_sidecars()
                        || self.renderer.cabin_3d.has_active_cabin()
                        || self.renderer.cubemap_cabin.has_active_cabin())
                {
                    let _ = engine.warmup_core_pipelines_with(openkor_render::WarmupOptions {
                        classic_mode: false,
                        warm_pbr_maps: true,
                    });
                }
                engine.resolve_hdr_to_ldr();
                self.renderer.last_draw_calls = batches as u32;
            }
        }
        log::debug!(
            "live_game: gpu load step {:?} took {} ms",
            step,
            step_t0.elapsed().as_millis()
        );

        if let Some(job) = self.pending_load.as_mut()
            && let LoadPipelineStage::Gpu { queue } = &mut job.stage
        {
            if let Some(done) = queue.pop_front() {
                job.gpu_weight_done += done.weight();
            }
            if !queue.is_empty() {
                let progress = job.compute_progress_gpu();
                self.ui.screen = UiScreen::Loading { progress };
            } else {
                job.last_progress = 1.0;
                job.stage = LoadPipelineStage::Finalize;
                self.ui.screen = UiScreen::Loading { progress: 1.0 };
            }
        }
        Ok(())
    }

    pub(in crate::live_game) fn apply_auto_gearbox_to_player_cab(&mut self, auto_gearbox: bool) {
        let flag = i32::from(auto_gearbox);
        self.host.env.input.auto_gearbox = flag;
        if let Some(car_id) = self
            .host
            .world
            .core
            .player_view
            .validated_player_car(&self.host.world.core.vehicles)
            && let Some(cab_id) = self
                .host
                .world
                .core
                .vehicles
                .get(car_id)
                .and_then(|v| v.cab)
        {
            self.host.world.core.cabs.set_auto_gearbox(cab_id, flag);
        }
    }

    pub(in crate::live_game) fn fail_pending_world_load(
        &mut self,
        kind: &PendingWorldLoadKind,
        err: &str,
    ) {
        self.playing_replay = None;
        self.recording_replay = None;
        self.sync_effective_collision_patches();
        if self.world_loaded && !self.host.env.world_loaded {
            self.world_loaded = false;
            self.ui.dev_menu.on_world_unloaded();
            self.dev_cabin_auto_reload = false;
            self.dev_cabin_auto_reload_accum_secs = 0.0;
            self.pending_render_debug_view = Some(openkor_render::RenderDebugView::Off);
        }
        match kind {
            PendingWorldLoadKind::NewGame { .. } => {
                log::error!("live_game: start_new_game failed: {err}");
                self.last_status_note = Some(format!("Start failed: {err}"));
                self.ui.screen = UiScreen::MainMenu {
                    selected_ring: 4,
                    notice: Some(format!("Start failed: {err}")),
                };
            }
            PendingWorldLoadKind::LoadSave { .. } => {
                log::warn!("live_game: load_save failed: {err}");
                self.last_status_note = Some(format!("Load failed: {err}"));
                self.ui.screen = if self.world_loaded {
                    UiScreen::EscMenu { selected: 1 }
                } else {
                    UiScreen::MainMenu {
                        selected_ring: 4,
                        notice: Some(format!("Load failed: {err}")),
                    }
                };
            }
            PendingWorldLoadKind::Multiplayer(_) => {
                log::error!("live_game: start_multiplayer_game failed: {err}");
                self.mp.session.destroy(self.mp.transport.as_mut());
                self.mp.last_start_cfg = None;
                self.ui.mp_mode = 0;
                self.last_status_note = Some(format!("Multiplayer failed: {err}"));
                self.ui.screen = UiScreen::MainMenu {
                    selected_ring: 5,
                    notice: Some(format!("Multiplayer failed: {err}")),
                };
            }
        }
    }
}
