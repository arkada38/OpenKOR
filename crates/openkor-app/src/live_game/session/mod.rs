use crate::event::{AppEvent, AppTouchPhase, KeyCode, MouseButton, TouchEvent};
use crate::gamepad::{GamepadManager, POV_CENTERED};
use crate::movie_player::{MovieMode, MoviePlayer, MovieStepOutcome, resolve_movie_vfs_path};
use openkor_audio::{
    DEFAULT_SAMPLE_RATE, MusicState, WorldAudioEvent, WorldAudioFrameInput, WorldAudioPresenter,
};
use openkor_formats::cp1251::{decode_cp1251, encode_cp1251};
use openkor_formats::ini::IniDocument;
use openkor_math::{Mat3x4, Vec3};
use openkor_net::records::{END_GAME_PHASE_EXIT_TO_MENU, END_GAME_PHASE_HOST_LEFT};
use openkor_net::session::{HostSettingsPoll, NetSession, SessionRole};
use openkor_net::transport::{NetTransport, SessionTransport};
use openkor_render::{
    DevRenderPassBypass, ReadbackFormat, ReadbackSource, RenderEngine, RenderError, TextureId,
    UiRenderer,
};
use openkor_ui::{
    CbTargetSnapshot, CbVehicleOrderSnapshot, ContextPanelSnapshot, DevCatalogRow, EconomyDialog,
    EndGameMode, ExchangeScreenSnapshot, GamepadNav, MapRoadSegment, MapServiceNode, MapTownMarker,
    MpPopupKind, MultiplayerStartOptions, NoticeCardSnapshot, RadioPagerState,
    TouchPhase as UiTouchPhase, UiAction, UiController, UiInputEvent, UiKey, UiMouseButton,
    UiOptions, UiScreen,
};
use openkor_vfs::Vfs;
use openkor_world::mp_sync::{MpMatchResult, MultiplayerRaceType, MultiplayerStartConfig};
use openkor_world::native_host::{
    NativeHostError, NativeWorldHost, UiEndGameKind, UiMovieKind, UiNoticeCardEvent, UiTriggerKind,
};
use openkor_world::pl1_save::{THUMB_HEIGHT, THUMB_WIDTH};
use openkor_world::player_view::GameInputEvent;
use openkor_world::scenario_runner::{HeadlessMenuShell, ScenarioRunner};
use openkor_world::tr_replay::{MAX_REPLAY_FRAMES, TrReplay, TrReplayFrame, sanitize_replay_name};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::MAX_SUBSTEPS_PER_FRAME;
use super::config::{
    FreeCamState, LiveGameConfig, PresentationPacing, RadarDetectorState, TouchCameraGesture,
    TouchCameraState, discrete_cab_look_yaw_clamped, format_race_notice, load_truck_ini_fullscreen,
    load_truck_ini_options, next_screenshot_path, parse_truck_ini_render_and_music,
    resolution_from_video_flag, resolve_quickload_slot_in_vfs, save_truck_ini_options,
    slew_cab_look_yaw,
};
use super::cutscenes::CutscenePlayer;
use super::input_ffb::{
    ActiveReplayPlayback, ControllerProfile, RetailFfbState, sync_ui_keybindings,
};
use super::photo_mode::{PhotoCapturePhase, PhotoModeState};
use super::profiler::{FrameProfiler, RenderCpuPhase};
use super::renderer::LiveWorldRenderer;
use super::steam_bridge::SteamBridgeClient;
use super::windscreen::WindscreenRainState;
use hud_bridge::{map_context_panel, map_exchange_screen};
use loading::{PendingWorldLoad, PendingWorldLoadKind};

pub(super) mod audio_sync;
mod hud_bridge;
pub(super) mod loading;
mod ui_actions;

/// Unified pure-Rust live driving session composing [`NativeWorldHost`], [`LiveWorldRenderer`],
/// [`WorldAudioPresenter`], keyboard bindings, and [`GamepadManager`] with explicit
/// `step_sim(dt_secs)` and `render(engine, alpha)` entry points.
pub struct LiveGameSession {
    pub host: NativeWorldHost,
    pub renderer: LiveWorldRenderer,
    pub ui: UiController,
    pub ui_renderer: Option<UiRenderer>,
    pub audio: WorldAudioPresenter,
    pub gamepads: GamepadManager,
    pub free_cam: FreeCamState,
    /// Interactive `F7` Photo Mode state (Deviation DEV-044).
    pub photo_mode: PhotoModeState,
    /// Pure-Rust local achievements tracker & HUD toast queue (Deviation DEV-054).
    pub achievements: openkor_ui::AchievementTracker,
    /// Optional out-of-process Steamworks achievements bridge (Deviation DEV-056).
    pub(in crate::live_game) steam_bridge: SteamBridgeClient,
    /// Active built-in showcase cutscene / benchmark tour (`F11` Tab 6, Deviation DEV-045).
    pub active_cutscene: Option<CutscenePlayer>,
    /// Last camera position passed to `sync_streaming_around`, skipping idle road-node scans.
    pub(in crate::live_game) last_stream_cam_pos: Option<Vec3>,
    pub config: LiveGameConfig,
    pub(in crate::live_game) sim_accum: f64,
    pub(in crate::live_game) sim_now_ms: f64,
    pub sim_frame_count: u64,
    pub world_loaded: bool,
    /// Explicit manual pause (`VK_PAUSE`/`P` -> shows `m16\pause.msk`).
    pub paused: bool,
    pub should_quit: bool,
    pub windscreen: WindscreenRainState,
    pub last_fps: f32,
    pub(in crate::live_game) viewport_size: (u32, u32),
    /// Armed when entering ESC menu, `F1–F3`, manual pause, or resizing/resuming while frozen.
    pub(in crate::live_game) needs_scene_grab: bool,
    pub(in crate::live_game) was_frozen_backdrop: bool,
    /// Downsampled `72×54` `LOAD.RES`-quantized screenshot captured on ESC open for `.pl1` Save.
    pub(in crate::live_game) cached_esc_thumbnail: Option<Vec<u8>>,
    /// Deferred world load/start queued behind `UiScreen::Loading`.
    pub(in crate::live_game) pending_load: Option<PendingWorldLoad>,
    /// True once the current `UiScreen::Loading` stage/progress frame has been rendered.
    pub(in crate::live_game) loading_frame_presented: bool,
    /// Armed by `step_sim()` when `loading_frame_presented` is true and the next step is GPU-side,
    /// ensuring resize-only redraws never spuriously advance loading.
    pub(in crate::live_game) gpu_step_armed: bool,
    pub(in crate::live_game) cached_map_roads: Arc<[MapRoadSegment]>,
    pub(in crate::live_game) cached_map_towns: Arc<[MapTownMarker]>,
    pub(in crate::live_game) cached_map_services: Arc<[MapServiceNode]>,
    pub(in crate::live_game) cached_map_bounds: [f32; 4],
    pub(in crate::live_game) cached_scenarios: Arc<[String]>,
    pub(in crate::live_game) recent_hud_messages: VecDeque<String>,
    pub(in crate::live_game) pager_queue: VecDeque<String>,
    pub(in crate::live_game) pager_state: RadioPagerState,
    pub(in crate::live_game) pager_tick_accum: f64,
    pub(in crate::live_game) prev_pad_buttons: u32,
    pub(in crate::live_game) prev_pad_pov: i32,
    pub(in crate::live_game) held_keys: BTreeSet<u32>,
    pub(in crate::live_game) pending_one_frame_vks: Vec<usize>,
    pub(in crate::live_game) gamepad_analog_active: bool,
    pub(in crate::live_game) touch_analog_steer_active: bool,
    pub(in crate::live_game) audio_baseline_ready: bool,
    pub(in crate::live_game) prev_gear_shift_flag: i32,
    pub(in crate::live_game) prev_air_brake_on: bool,
    pub(in crate::live_game) last_air_brake_idle_time: f64,
    pub(in crate::live_game) last_starter_time: f64,
    pub(in crate::live_game) engine_shutoff_frames: u32,
    pub(in crate::live_game) prev_puncture_flag: i32,
    pub(in crate::live_game) prev_breakdown_flag: i32,
    pub(in crate::live_game) prev_player_effect_state: i32,
    /// Retail `RadioPanel::i1268` (`0` = detached, `1` = coupled, `2` = detached 10 s warning).
    pub(in crate::live_game) trailer_hud_state: i32,
    pub(in crate::live_game) trailer_detached_at_secs: f64,
    pub(in crate::live_game) last_wreck_pop_time: f64,
    pub(in crate::live_game) wreck_pop_seq: u8,
    pub(in crate::live_game) sea_ambient_fade: f32,
    pub(in crate::live_game) water_splash_ema: f32,
    pub(in crate::live_game) hit_slot_last_time: [f64; 11],
    pub(in crate::live_game) radar_state: RadarDetectorState,
    pub(in crate::live_game) left_mouse_down: bool,
    pub(in crate::live_game) right_mouse_down: bool,
    pub(in crate::live_game) last_mouse: Option<(f32, f32)>,
    pub(in crate::live_game) mouse_drag_moved_px: f32,
    pub(in crate::live_game) last_mouse_click: Option<(f64, f32, f32)>,
    /// Multi-touch camera gesture tracker (open-viewport look/orbit, pinch zoom, Photo Mode pan).
    pub(in crate::live_game) touch_cam: TouchCameraState,
    pub(in crate::live_game) last_status_note: Option<String>,
    pub(in crate::live_game) cached_context_panel: Option<ContextPanelSnapshot>,
    pub(in crate::live_game) cached_exchange: ExchangeScreenSnapshot,
    pub(in crate::live_game) cached_cb_targets: [Option<CbTargetSnapshot>; 5],
    pub(in crate::live_game) cached_cb_order: Option<CbVehicleOrderSnapshot>,
    pub(in crate::live_game) active_notice_card: Option<(NoticeCardSnapshot, f64)>,
    /// Active retail `Notice_Show(9, msg)` bottom strip message and remaining TTL in ms
    /// (`g_hel64fe58 = 4000.0` ms, `src/truck/helicopter.cpp:1389, 1437`).
    pub(in crate::live_game) active_screen_notice: Option<(String, f64)>,
    pub(in crate::live_game) cached_dm_vehicles: Arc<[DevCatalogRow]>,
    pub(in crate::live_game) cached_dm_trailers: Arc<[DevCatalogRow]>,
    pub(in crate::live_game) dev_sim_paused: bool,
    pub(in crate::live_game) dev_step_once: bool,
    pub(in crate::live_game) dev_god_mode: bool,
    pub(in crate::live_game) dev_inf_fuel: bool,
    pub(in crate::live_game) dev_ignore_police: bool,
    pub(in crate::live_game) dev_freeze_time: bool,
    pub(in crate::live_game) dev_locked_hour: f64,
    pub(in crate::live_game) dev_freeze_weather: bool,
    pub(in crate::live_game) dev_locked_weather: f32,
    pub(in crate::live_game) dev_base_day_len: Option<f64>,
    pub(in crate::live_game) dev_scenario_runner: Option<(String, ScenarioRunner)>,
    pub(in crate::live_game) dev_scenario_error: bool,
    pub(in crate::live_game) dev_scenario_status: String,
    /// Queued `(width, height, fullscreen_change)` window update requested by Graphics options.
    pub(in crate::live_game) pending_window_config: Option<(u32, u32, Option<bool>)>,
    pub(in crate::live_game) last_applied_video_flag: u32,
    pub(in crate::live_game) last_applied_fullscreen: bool,
    /// INI-persisted fullscreen preference so CLI `--windowed`/`--fullscreen` and runtime toggle
    /// hotkeys never overwrite `TRUCK.INI` during unrelated saves (mirror, volume, cab FOV).
    pub(in crate::live_game) persisted_fullscreen: bool,
    /// Armed by `F6` to capture a 24-bit RGB PNG screenshot (`screenshots/ddphotoNNNN.png`, DEV-029) on next `render`.
    pub(in crate::live_game) pending_screenshot: bool,
    /// Loaded `kmjin.ini` / `$dev_001` wheel/joystick/gamepad axis & button profile.
    pub(in crate::live_game) controller_profile: ControllerProfile,
    pub(in crate::live_game) prev_drive_pad_buttons: u32,
    pub(in crate::live_game) prev_drive_pad_pov: u32,
    /// 6-channel retail DirectInput Force Feedback state (`vehicle.cpp:3434-3692`).
    pub(in crate::live_game) ffb_state: RetailFfbState,
    /// Live `.tr` replay recording toggle & active buffers (`Records -> Record` / `Play`).
    pub(in crate::live_game) record_replay_enabled: bool,
    pub(in crate::live_game) record_replay_name: String,
    pub(in crate::live_game) recording_replay: Option<TrReplay>,
    pub(in crate::live_game) playing_replay: Option<ActiveReplayPlayback>,
    pub(in crate::live_game) pending_replay_edges: u16,
    /// Set when Cab-view `Home`/`End` adjusts `cab_xpyramid`, flushed to `TRUCK.INI` on exit/menu.
    pub(in crate::live_game) cab_fov_dirty: bool,
    /// Deviation DEV-040: set when `unified_zoom` `Home`/`End` adjusts `zoom_xpyramid`, flushed to `openkor.ini`.
    pub(in crate::live_game) openkor_zoom_dirty: bool,
    /// Active presentation pacing (VSync, FPS cap, render interpolation).
    pub(in crate::live_game) pacing: PresentationPacing,
    /// Pending presentation pacing update emitted by `dev_menu` Tab 5 for `openkor`.
    pub(in crate::live_game) pending_pacing_update: Option<PresentationPacing>,
    /// Pending scene MSAA sample-count change emitted by `dev_menu` Tab 5 or Graphics UI.
    pub(in crate::live_game) pending_msaa_update: Option<u32>,
    /// Pending decoupled 3D render-scale change `(auto_render_scale, explicit_scale)` emitted by Graphics UI.
    pub(in crate::live_game) pending_render_scale_update: Option<(bool, f32)>,
    /// Pending CSM shadow quality change applied on next `render()` to allocate/release shadow targets.
    pub(in crate::live_game) pending_shadow_quality_update: Option<openkor_render::ShadowQuality>,
    pub(in crate::live_game) pending_reflection_quality_update:
        Option<openkor_render::ReflectionQuality>,
    /// Pending Phase 6.1 post-process toggles `(bloom, ao, fxaa)` applied on next `render()`.
    pub(in crate::live_game) pending_post_process_update: Option<(bool, bool, bool)>,
    /// Pending Phase 6.2 atmospheric height/horizon fog toggle applied on next `render()`.
    pub(in crate::live_game) pending_atmospheric_fog_update: Option<bool>,
    /// Pending transient `F11` render debug view change, applied on next `render()`.
    pub(in crate::live_game) pending_render_debug_view: Option<openkor_render::RenderDebugView>,
    /// Pending transient `F11` multi-view render debug mask (`<= 4` active modes), applied on next `render()`.
    pub(in crate::live_game) pending_render_debug_mask: Option<u32>,
    /// Launch-level CLI `--debug-view` mask preserved across menu-to-world `reset_transient_dev_state`.
    pub(in crate::live_game) cli_render_debug_mask: u32,
    /// Launch-level CLI `--magenta` clear mode preserved across world loads.
    pub(in crate::live_game) cli_magenta_clear_mode: bool,
    /// Pending `--magenta` diagnostic clear mode applied on next `render()`.
    pub(in crate::live_game) pending_magenta_clear_mode: Option<bool>,
    /// When `true` (offscreen `--benchmark` mode), suppresses live wall-clock Profiler HUD,
    /// scenario banners, and `dev_menu.ini` 3D overlays for deterministic `img_hash` readback.
    pub(in crate::live_game) benchmark_clean_overlays: bool,
    /// Pending transient `F11` A/B render-pass bypass switches, applied on next `render()`.
    pub(in crate::live_game) pending_dev_pass_bypass: Option<DevRenderPassBypass>,
    /// Multi-track hierarchical CPU+GPU frame profiler for `F11` Tab 6 and Profiler HUD.
    pub profiler: FrameProfiler,
    /// Pending `F11` Tab 5 `materials.ini` & PBR sidecar / 3D cabin hot reload, applied on next `render()`.
    pub(in crate::live_game) pending_reload_materials: bool,
    /// Transient `F11` Tab 5 `[x] АвтоКаб` 0.5 s polling toggle (never persisted, reset on world unload).
    pub(in crate::live_game) dev_cabin_auto_reload: bool,
    /// Wall-clock accumulator (seconds) for transient `0.5 s` cabin auto-reload polling.
    pub(in crate::live_game) dev_cabin_auto_reload_accum_secs: f64,
    /// True once `DevMenuState` has received adapter MSAA capabilities from `RenderEngine`.
    pub(in crate::live_game) msaa_synced_from_engine: bool,
    /// Last visual interpolation `alpha` held seamlessly across manual pause/freeze frames.
    pub(in crate::live_game) last_render_alpha: f32,
    /// True while inside `step_sim` so `step_one_fixed_frame` avoids double-slewing `cab_look_yaw`.
    pub(in crate::live_game) in_step_sim: bool,
    /// Optional `[INSTALL] movie` directory from `TRUCK.INI` for front-end `.avi` clips.
    pub(in crate::live_game) install_movie_dir: Option<String>,
    /// Active full-screen pure-Rust `.avi`/`.bne` movie playback session.
    pub(in crate::live_game) active_movie: Option<MoviePlayer>,
    /// Deferred `StartNewGame` load waiting for optional `KotrNewgame.avi` to complete or be skipped.
    pub(in crate::live_game) deferred_new_game: Option<PendingWorldLoadKind>,
    /// Movie GPU texture handles closed outside `render()` awaiting destruction on next render/shutdown.
    pub(in crate::live_game) stale_movie_textures: Vec<TextureId>,
    /// Set by `ReturnToMainMenu` after `unload_world()` so the next `render()` releases map VRAM.
    pub(in crate::live_game) pending_stale_cluster_unload: bool,
    /// Active King Enhanced-compatible multiplayer session, transport, and lobby state.
    pub(in crate::live_game) mp: MpLiveRuntime,
}

impl LiveGameSession {
    /// Boots retail assets from `vfs`, initializes audio (with automatic silent fallback),
    /// discovers music tracks, and starts a new game / loads a `.pl1` save unless `start_in_menu` is set.
    pub fn open(vfs: Arc<dyn Vfs>, mut config: LiveGameConfig) -> Result<Self, NativeHostError> {
        let mut host = NativeWorldHost::new(Arc::clone(&vfs));
        host.boot_assets()?;

        let mut world_loaded = false;
        let mut pending_one_frame_vks = Vec::new();
        if !config.start_in_menu {
            if let (Some(profile), Some(save)) =
                (config.profile_path.as_deref(), config.save_name.as_deref())
            {
                host.load_save(profile, save)?;
            } else {
                if let Some(profile) = config.profile_path.as_deref() {
                    let _ = host.load_profile_bindings(profile);
                }
                host.start_new_game(&config.driver_name)?;
            }
            world_loaded = true;
            if config.start_chase_camera
                && let Some(vk) = host.env.input.resolve_vk_for_action(20)
            {
                let vk_usize = usize::from(vk);
                host.env.input.set_key(vk_usize, true);
                pending_one_frame_vks.push(vk_usize);
            }
        }

        let mut audio = WorldAudioPresenter::init_with_silent_fallback(
            DEFAULT_SAMPLE_RATE,
            config.silent_audio,
        );
        let common_res_path =
            openkor_formats::scene_res::resolve_scene_res_path(vfs.as_ref(), "COMMON/COMMON")
                .unwrap_or_else(|| "COMMON/COMMON.RES".to_owned());
        if let Err(err) = audio.load_common_sounds(vfs.as_ref(), &common_res_path) {
            log::warn!("live_game: {common_res_path} sounds unavailable: {err}");
        }
        let truck_ini = IniDocument::read_from_vfs(vfs.as_ref(), "TRUCK.INI").ok();
        let install_movie_dir = truck_ini
            .as_ref()
            .and_then(|doc| doc.get_utf8("INSTALL", "movie"));
        let (ini_music_dir, ini_sky_zb, ini_sky_fun) = truck_ini
            .as_ref()
            .map_or((None, None, None), parse_truck_ini_render_and_music);
        let _ = audio.discover_music_tracks_with_dir(vfs.as_ref(), ini_music_dir.as_deref());

        let mut gamepads = GamepadManager::new(config.silent_audio);
        let _ = gamepads.refresh();
        let mut renderer = LiveWorldRenderer::new(config.show_mirror);
        if let Some(zb) = ini_sky_zb {
            renderer.sky_zb = zb;
        }
        if let Some(fun) = ini_sky_fun {
            renderer.sky_fun = fun;
        }
        let mut active_driver = config.driver_name.clone();
        let mut ui = UiController::new(config.start_in_menu, &config.quicksave_profile);
        ui.load_mess(vfs.as_ref());
        // Apply per-field CLI overrides via `openkor_cli_shadow` so disk `openkor.ini` (including
        // persisted `preset`) is never clobbered when unrelated settings are saved later.
        if let Some(vsync) = config.vsync_override {
            ui.options
                .openkor_cli_shadow
                .override_vsync(&mut ui.options.openkor, vsync);
        }
        if let Some(cap) = config.max_fps_override {
            ui.options
                .openkor_cli_shadow
                .override_max_fps(&mut ui.options.openkor, cap);
        }
        if let Some(interp) = config.render_interpolation_override {
            ui.options
                .openkor_cli_shadow
                .override_render_interpolation(&mut ui.options.openkor, interp);
        }
        if config.lockstep_60hz {
            ui.options
                .openkor_cli_shadow
                .override_max_fps(&mut ui.options.openkor, 60);
            ui.options
                .openkor_cli_shadow
                .override_render_interpolation(&mut ui.options.openkor, false);
        }
        if let Some(msaa) = config.msaa_samples_override {
            ui.options
                .openkor_cli_shadow
                .override_msaa(&mut ui.options.openkor, msaa);
        }
        if let Some(scale) = config.render_scale_override {
            ui.options
                .openkor_cli_shadow
                .override_render_scale(&mut ui.options.openkor, scale);
        }
        if let Some(no_lod) = config.no_lod_override {
            ui.options
                .openkor_cli_shadow
                .override_no_lod(&mut ui.options.openkor, no_lod);
        }
        if let Some(shadows) = config.shadows_override {
            ui.options
                .openkor_cli_shadow
                .override_shadows(&mut ui.options.openkor, shadows);
        }
        if let Some(reflections) = config.reflections_override {
            ui.options
                .openkor_cli_shadow
                .override_reflections(&mut ui.options.openkor, reflections);
        }
        if let Some(bloom) = config.bloom_override {
            ui.options
                .openkor_cli_shadow
                .override_bloom(&mut ui.options.openkor, bloom);
        }
        if let Some(ao) = config.ao_override {
            ui.options
                .openkor_cli_shadow
                .override_ao(&mut ui.options.openkor, ao);
        }
        if let Some(fxaa) = config.fxaa_override {
            ui.options
                .openkor_cli_shadow
                .override_fxaa(&mut ui.options.openkor, fxaa);
        }
        if let Some(cp) = config.collision_patches_override {
            ui.options
                .openkor_cli_shadow
                .override_collision_patches(&mut ui.options.openkor, cp);
        }
        ui.dev_menu.sync_from_openkor(&ui.options);
        renderer.no_lod = ui.options.openkor.no_lod;
        renderer.draw_distance_scale = ui.options.openkor.draw_distance_scale();
        renderer.classic_mode = ui.options.openkor.preset == openkor_ui::GraphicsPreset::Classic;
        renderer.graphics_preset = ui.options.openkor.preset;
        renderer.clustered_lighting = ui.options.openkor.clustered_lighting;
        let init_shadow_quality = map_ui_shadow_quality(ui.options.openkor.shadows);
        renderer.shadow_quality = init_shadow_quality;
        let init_reflection_quality = map_ui_reflection_quality(ui.options.openkor.reflections);
        renderer.reflection_quality = init_reflection_quality;
        let init_post_process = (
            ui.options.openkor.bloom,
            ui.options.openkor.ao,
            ui.options.openkor.fxaa,
        );
        let init_atmospheric_fog = ui.options.openkor.atmospheric_fog;
        renderer.atmospheric_fog_enabled = init_atmospheric_fog;
        renderer.tire_smoke_enabled = ui.options.openkor.tire_smoke;
        renderer.unified_zoom = ui.options.openkor.unified_zoom;
        renderer.zoom_xpyramid = ui.options.openkor.zoom_xpyramid();
        renderer.cam_feel.sync_from_openkor(&ui.options.openkor);
        let pacing = PresentationPacing {
            vsync: ui.options.openkor.vsync,
            max_fps: ui.options.openkor.max_fps.min(1000),
            render_interpolation: ui.options.openkor.render_interpolation,
        };
        if config.quicksave_name.is_empty() {
            let m = ui.mess.get_utf8(103);
            config.quicksave_name = if m.is_empty() {
                "QSAVE".to_owned()
            } else {
                m.to_owned()
            };
        }
        if config.start_in_menu {
            load_truck_ini_options(vfs.as_ref(), &mut ui.options, &mut active_driver);
            ui.active_driver = active_driver.clone();
            ui.default_profile = format!("{active_driver}.pl1");
            config.driver_name = active_driver;
            config.quicksave_profile = ui.default_profile.clone();
            let _ = host.load_profile_bindings(&ui.default_profile);
        } else {
            ui.options.auto_gearbox = host.env.input.auto_gearbox != 0;
            if let Some(fs) = load_truck_ini_fullscreen(vfs.as_ref()) {
                ui.options.fullscreen = fs;
            }
        }
        let controller_profile =
            ControllerProfile::load_from_vfs(&host.env.vfs, &config.quicksave_profile);
        let init_video_flag = ui.options.gfx_res_flag;
        let init_fullscreen = ui.options.fullscreen;
        ui.set_control_devices(
            Self::collect_control_devices(&gamepads),
            controller_profile.to_action_buttons(),
        );
        sync_ui_keybindings(
            &host.env.input.bindings,
            &mut ui.active_keys,
            &mut ui.active_alt_keys,
        );
        ui.options.music_enabled = config.music_enabled && ui.options.music_vol >= 5;
        ui.options.show_mirror = config.show_mirror;
        audio.set_music_shuffle(ui.options.music_shuffle);
        audio.set_channel_volumes(
            f32::from(ui.options.sfx_vol) / 100.0,
            f32::from(ui.options.music_vol) / 100.0,
            f32::from(ui.options.engine_vol) / 100.0,
            f32::from(ui.options.skid_vol) / 100.0,
        );
        audio.set_music_enabled(ui.options.music_enabled);
        if !config.start_in_menu
            && ui.options.music_enabled
            && !config.silent_audio
            && !audio.is_music_started()
        {
            let _ = audio.start_music(host.env.vfs.as_ref());
        }

        let windscreen = WindscreenRainState::new();
        let (achievements, ach_err) =
            openkor_ui::AchievementTracker::load_from_vfs_checked(host.env.vfs.as_ref());
        if let Some(err) = ach_err {
            log::warn!(
                "failed to read achievements.ini ({err}); disabling persistence for this session to avoid overwriting saved progress"
            );
        }
        let steam_bridge = if config.enable_steam_bridge && ui.options.openkor.steam_enabled {
            SteamBridgeClient::spawn(
                config.steam_game_dir.as_deref(),
                ui.options.openkor.steam_auto_discover,
            )
        } else {
            SteamBridgeClient::disabled()
        };

        let mut session = Self {
            host,
            renderer,
            ui,
            ui_renderer: None,
            audio,
            gamepads,
            free_cam: FreeCamState::default(),
            photo_mode: PhotoModeState::default(),
            achievements,
            steam_bridge,
            active_cutscene: None,
            last_stream_cam_pos: None,
            config,
            sim_accum: 0.0,
            sim_now_ms: 0.0,
            sim_frame_count: 0,
            world_loaded,
            paused: false,
            should_quit: false,
            windscreen,
            last_fps: 0.0,
            viewport_size: (1280, 720),
            needs_scene_grab: false,
            was_frozen_backdrop: false,
            cached_esc_thumbnail: None,
            pending_load: None,
            loading_frame_presented: false,
            gpu_step_armed: false,
            cached_map_roads: Arc::from([]),
            cached_map_towns: Arc::from([]),
            cached_map_services: Arc::from([]),
            cached_map_bounds: [-1000.0, -1000.0, 1000.0, 1000.0],
            cached_scenarios: Arc::from([]),
            recent_hud_messages: VecDeque::new(),
            pager_queue: VecDeque::new(),
            pager_state: RadioPagerState {
                current_text: String::new(),
                scroll_chars: 1,
                visible: false,
            },
            pager_tick_accum: 0.0,
            prev_pad_buttons: 0,
            prev_pad_pov: -1,
            held_keys: BTreeSet::new(),
            pending_one_frame_vks,
            gamepad_analog_active: false,
            touch_analog_steer_active: false,
            audio_baseline_ready: false,
            prev_gear_shift_flag: 0,
            prev_air_brake_on: false,
            last_air_brake_idle_time: -10.0,
            last_starter_time: -10.0,
            engine_shutoff_frames: 0,
            prev_puncture_flag: 0,
            prev_breakdown_flag: 0,
            prev_player_effect_state: 0,
            trailer_hud_state: 0,
            trailer_detached_at_secs: -10.0,
            last_wreck_pop_time: -10.0,
            wreck_pop_seq: 0,
            sea_ambient_fade: 0.0,
            water_splash_ema: 0.0,
            hit_slot_last_time: [-10.0; 11],
            radar_state: RadarDetectorState::default(),
            left_mouse_down: false,
            right_mouse_down: false,
            last_mouse: None,
            mouse_drag_moved_px: 0.0,
            last_mouse_click: None,
            touch_cam: TouchCameraState::default(),
            last_status_note: None,
            cached_context_panel: None,
            cached_exchange: ExchangeScreenSnapshot::default(),
            cached_cb_targets: [None, None, None, None, None],
            cached_cb_order: None,
            active_notice_card: None,
            active_screen_notice: None,
            cached_dm_vehicles: Arc::from([]),
            cached_dm_trailers: Arc::from([]),
            dev_sim_paused: false,
            dev_step_once: false,
            dev_god_mode: false,
            dev_inf_fuel: false,
            dev_ignore_police: false,
            dev_freeze_time: false,
            dev_locked_hour: 12.0,
            dev_freeze_weather: false,
            dev_locked_weather: 0.0,
            dev_base_day_len: None,
            dev_scenario_runner: None,
            dev_scenario_error: false,
            dev_scenario_status: String::new(),
            pending_window_config: None,
            last_applied_video_flag: init_video_flag,
            last_applied_fullscreen: init_fullscreen,
            persisted_fullscreen: init_fullscreen,
            pending_screenshot: false,
            controller_profile,
            prev_drive_pad_buttons: 0,
            prev_drive_pad_pov: POV_CENTERED,
            ffb_state: RetailFfbState::default(),
            record_replay_enabled: false,
            record_replay_name: "film_001".to_owned(),
            recording_replay: None,
            playing_replay: None,
            pending_replay_edges: 0,
            cab_fov_dirty: false,
            openkor_zoom_dirty: false,
            pacing,
            pending_pacing_update: None,
            pending_msaa_update: None,
            pending_render_scale_update: None,
            pending_shadow_quality_update: Some(init_shadow_quality),
            pending_reflection_quality_update: Some(init_reflection_quality),
            pending_post_process_update: Some(init_post_process),
            pending_atmospheric_fog_update: Some(init_atmospheric_fog),
            pending_render_debug_view: None,
            pending_render_debug_mask: None,
            cli_render_debug_mask: 0,
            cli_magenta_clear_mode: false,
            pending_magenta_clear_mode: None,
            benchmark_clean_overlays: false,
            pending_dev_pass_bypass: None,
            profiler: FrameProfiler::new(),
            pending_reload_materials: false,
            dev_cabin_auto_reload: false,
            dev_cabin_auto_reload_accum_secs: 0.0,
            msaa_synced_from_engine: false,
            last_render_alpha: 1.0,
            in_step_sim: false,
            install_movie_dir,
            active_movie: None,
            deferred_new_game: None,
            stale_movie_textures: Vec::new(),
            pending_stale_cluster_unload: false,
            mp: MpLiveRuntime::default(),
        };
        let init_opts = session.ui.options.clone();
        session.apply_graphics_and_controller_options(&init_opts, false);
        session.sync_effective_collision_patches();
        if session.world_loaded {
            session.host.env.scene.graph.snap_dynamic_poses();
            session.rebuild_map_cache();
        } else if session.config.start_in_menu && session.config.enable_movies {
            let _ = session.try_start_movie("Kotr.avi", MovieMode::Intro);
        }
        Ok(session)
    }

    /// Returns `true` while a full-screen retail `.avi` or `.bne` movie is actively playing.
    #[must_use]
    pub const fn is_movie_playing(&self) -> bool {
        self.active_movie.is_some()
    }

    /// Returns the currently active or requested MSAA sample count (`1`, `2`, or `4`).
    #[must_use]
    pub fn msaa_samples(&self) -> u32 {
        self.ui.options.openkor.msaa_samples
    }

    /// Commits a completed frame into [`Self::profiler`] after `RenderEngine::present()` and
    /// `FramePacer` sleep so CPU phases, GPU overlap-free intervals, and resource stats align.
    pub fn commit_frame_profile(
        &mut self,
        engine: &RenderEngine,
        present_start: Instant,
        present_dur: Duration,
        pacer_start: Instant,
        pacer_dur: Duration,
    ) {
        self.profiler.commit_frame(
            Some(engine),
            present_start,
            present_dur,
            pacer_start,
            pacer_dur,
        );
    }

    /// Resets all world-scoped transient developer flags (dev menu state, A/B render-pass
    /// bypasses, debug view/mask, freeze modes, auto-cab reload, and profiler freeze) across
    /// unload/reload paths.
    pub(super) fn reset_transient_dev_state(&mut self) {
        let reenabled_csm = self.renderer.dev_render_overrides.disable_shadow_csm
            || self.renderer.dev_render_overrides.freeze_csm;
        let reenabled_env = self.renderer.dev_render_overrides.freeze_env_probe;
        self.ui.dev_menu.on_world_unloaded();
        self.dev_cabin_auto_reload = false;
        self.dev_cabin_auto_reload_accum_secs = 0.0;
        self.renderer.dev_render_overrides.reset();
        if reenabled_csm {
            self.renderer.invalidate_shadow_caches();
        }
        if reenabled_env {
            self.renderer.invalidate_env_probe_cache();
        }
        self.pending_dev_pass_bypass = Some(DevRenderPassBypass::default());
        self.profiler.set_frozen(false);
        self.pending_render_debug_view = None;
        if self.cli_render_debug_mask != 0 {
            self.ui
                .dev_menu
                .set_render_debug_mask(self.cli_render_debug_mask);
        }
        self.pending_render_debug_mask = Some(self.ui.dev_menu.render_debug_mask);
        if self.cli_magenta_clear_mode {
            self.pending_magenta_clear_mode = Some(true);
        }
    }

    /// Starts a built-in showcase/benchmark cutscene immediately, synchronizing streaming and
    /// resetting presentation wetness/probe/shadow caches cleanly.
    pub fn start_builtin_cutscene(&mut self, def: super::cutscenes::CutsceneDef) {
        if self.photo_mode.active {
            self.exit_photo_mode();
        }
        self.free_cam.active = false;
        self.dev_scenario_runner = None;
        let player_pos = self.player_truck_world_pos();
        let cs = CutscenePlayer::start(def, player_pos);
        let start_pos = cs.cam.pos;
        self.dev_scenario_error = false;
        self.dev_scenario_status = cs.status_line();
        self.active_cutscene = Some(cs);
        self.touch_cam.clear();
        self.ui.dev_menu.open = false;
        self.last_stream_cam_pos = None;
        self.sync_streaming_around(start_pos);
        self.renderer.surface_wetness.snap_next();
        self.renderer.invalidate_env_probe_cache();
        self.renderer.invalidate_shadow_caches();
    }

    /// Returns `true` when an active built-in cutscene has finished playing.
    #[must_use]
    pub fn is_cutscene_finished(&self) -> bool {
        self.active_cutscene.as_ref().is_none_or(|cs| cs.finished)
    }

    /// Enables clean deterministic overlay suppression for offscreen `--benchmark` runs
    /// (hides live wall-clock Profiler HUD, scenario banners, and `dev_menu.ini` 3D overlays
    /// while preserving on-screen debug tile legends when `--debug-view` is active).
    pub fn set_benchmark_clean_overlays(&mut self, enabled: bool) {
        self.benchmark_clean_overlays = enabled;
        if enabled {
            self.ui.dev_menu.open = false;
            self.ui
                .dev_menu
                .set_profiler_hud(openkor_ui::ProfilerHudMode::Off);
            self.ui.dev_menu.world_traffic = false;
            self.ui.dev_menu.world_lights = false;
            self.ui.dev_menu.world_boxes = false;
            self.ui.dev_menu.world_shadow_frusta = false;
            self.ui.dev_menu.selected_light_slot = None;
        }
    }

    /// Sets the transient multi-view `RenderDebugMask` (`<= 4` active modes) for both UI tile
    /// legends and the upcoming `RenderEngine` render pass.
    pub fn set_render_debug_mask(&mut self, mask: u32) {
        self.ui.dev_menu.set_render_debug_mask(mask);
        self.pending_render_debug_view = None;
        self.pending_render_debug_mask = Some(self.ui.dev_menu.render_debug_mask);
    }

    /// Applies launch-level CLI `--debug-view` / `--magenta` options for interactive runs,
    /// preserving them across front-end-to-world `reset_transient_dev_state` transitions while
    /// still allowing live toggling via `F11`.
    pub fn set_cli_debug_options(&mut self, debug_view_mask: u32, magenta_clear_mode: bool) {
        if debug_view_mask != 0 {
            self.set_render_debug_mask(debug_view_mask);
            self.cli_render_debug_mask = self.ui.dev_menu.render_debug_mask;
        }
        if magenta_clear_mode {
            self.cli_magenta_clear_mode = true;
            self.pending_magenta_clear_mode = Some(true);
        }
    }

    /// Computes a deterministic 64-bit FNV-1a simulation state hash for offscreen GPU harness
    /// regression comparisons (tick, player pos/vel/yaw, camera pos, active vehicle count).
    #[must_use]
    pub fn deterministic_state_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        mix(&self.host.env.queue_tick.to_le_bytes());
        let ppos = self.player_truck_world_pos();
        mix(&ppos.x.to_bits().to_le_bytes());
        mix(&ppos.y.to_bits().to_le_bytes());
        mix(&ppos.z.to_bits().to_le_bytes());
        if let Some(ref cs) = self.active_cutscene {
            mix(&cs.cam.pos.x.to_bits().to_le_bytes());
            mix(&cs.cam.pos.y.to_bits().to_le_bytes());
            mix(&cs.cam.pos.z.to_bits().to_le_bytes());
            mix(&cs.elapsed_secs.to_bits().to_le_bytes());
        }
        let active_veh = self.host.world.core.vehicles.iter_active().count() as u32;
        mix(&active_veh.to_le_bytes());
        h
    }

    /// Returns the currently active or requested decoupled 3D internal render scale (`0.50..=1.50`).
    #[must_use]
    pub fn render_scale(&self) -> f32 {
        self.ui.options.openkor.render_scale()
    }

    /// Returns `true` when HiDPI automatic 3D internal render scaling is active (`render_scale_pct=auto`).
    #[must_use]
    pub fn auto_render_scale(&self) -> bool {
        self.ui.options.openkor.is_auto_render_scale()
    }

    /// Returns the aggregated 3D scene submission and consolidation counters from the most recent
    /// live world render pass.
    #[must_use]
    pub fn last_scene_submit_stats(&self) -> openkor_render::SceneSubmitStats {
        self.renderer.last_scene_submit_stats
    }

    /// Synchronizes adapter-supported MSAA presets and the active sample count from `engine`.
    pub fn sync_msaa_from_engine(&mut self, engine: &RenderEngine) {
        self.ui.sync_msaa_capabilities(
            engine.adapter_info().supported_msaa_mask,
            engine.msaa_samples(),
        );
        self.msaa_synced_from_engine = true;
    }

    /// Returns `true` when an active UI text-edit box wants OS/mobile IME input.
    #[must_use]
    pub fn wants_text_input(&self) -> bool {
        !self.is_movie_playing() && self.ui.wants_text_input()
    }

    /// Consumes a one-shot request to re-show the OS/mobile soft keyboard after an edit-box tap.
    pub fn take_ime_reopen_request(&mut self) -> bool {
        let req = self.ui.take_ime_reopen_request();
        !self.is_movie_playing() && req
    }

    /// Returns `true` while a `.tr` replay is actively playing back (`MenuRecordHud` VTR panel).
    #[must_use]
    pub const fn is_replay_playing(&self) -> bool {
        self.playing_replay.is_some()
    }

    fn collect_control_devices(gamepads: &GamepadManager) -> Vec<String> {
        let mut dev_names = vec!["Keyboard".to_owned()];
        for idx in 0..gamepads.count() {
            if let Some(info) = gamepads.info(idx) {
                dev_names.push(info.name.clone());
            }
        }
        dev_names
    }

    fn sync_control_devices(&mut self) {
        let dev_names = Self::collect_control_devices(&self.gamepads);
        let pad_keys = self.controller_profile.to_action_buttons();
        if self.ui.control_devices != dev_names || self.ui.active_gamepad_keys != pad_keys {
            self.ui.set_control_devices(dev_names, pad_keys);
        }
    }

    fn clear_held_driving_inputs(&mut self) {
        self.held_keys.clear();
        self.pending_one_frame_vks.clear();
        self.host.env.input.clear_keys();
        self.host.env.input.clear_analog_axes();
        self.release_touch_analog_steer();
        self.ui.clear_touches();
        if self.ui.touch_drive.handbrake {
            self.host
                .env
                .input
                .set_touch_driving(false, false, false, false, false, false, true);
        }
        self.left_mouse_down = false;
        self.right_mouse_down = false;
        self.last_mouse = None;
        self.mouse_drag_moved_px = 0.0;
        self.last_mouse_click = None;
        self.touch_cam.clear();
    }

    fn open_end_game_dialog(&mut self, mode: EndGameMode) {
        self.ui.economy = Some(EconomyDialog::open_end_game(mode));
        // Retail `Shell_SetMode` (`BackWin`/`BackLoose*`): stop driving soundtrack before stinger.
        self.audio.stop_music();
        if matches!(
            mode,
            EndGameMode::PlayerWin | EndGameMode::MpRaceWin | EndGameMode::MpTballWin
        ) {
            self.audio.trigger_event(WorldAudioEvent::YouWin);
        } else {
            self.audio.trigger_event(WorldAudioEvent::YouLost);
        }
    }

    pub(in crate::live_game) fn mp_players_ready_list(&self) -> Vec<(String, bool)> {
        let Some(mp) = &self.host.env.mp_sync else {
            return Vec::new();
        };
        mp.config
            .lobby_nicknames
            .iter()
            .enumerate()
            .filter(|(_, name)| !name.is_empty())
            .map(|(i, name)| {
                (
                    name.clone(),
                    mp.loaded_flags.get(i).copied().unwrap_or(false),
                )
            })
            .collect()
    }

    fn enqueue_mp_load(&mut self, cfg: MultiplayerStartConfig) {
        self.enqueue_world_load(PendingWorldLoadKind::Multiplayer(Box::new(cfg)));
    }

    pub(in crate::live_game) fn enqueue_mp_restart_from_last_cfg(&mut self) {
        let Some(mut cfg) = self.mp.last_start_cfg.clone() else {
            return;
        };
        if let Some(mp) = self.host.env.mp_sync.as_ref() {
            cfg.lobby_nicknames = mp.config.lobby_nicknames.clone();
            cfg.peer_slots = mp.peer_slots.clone();
        }
        cfg.local_transport_id = self.mp.transport.local_player_id();
        cfg.remote_transport_ids = self.mp.transport.remote_players();
        self.mp.last_start_cfg = Some(cfg.clone());
        self.enqueue_mp_load(cfg);
    }

    pub(in crate::live_game) fn poll_mp_lobby(&mut self, dt_ms: f64) {
        enum LobbyTransition {
            None,
            Notice(usize),
            WaitOrCancel,
            LaunchClient(MultiplayerStartConfig),
        }

        let mut transition = LobbyTransition::None;
        let driver_cp1251 = encode_cp1251(&self.ui.active_driver);

        match &mut self.ui.screen {
            UiScreen::MpPopup {
                kind: MpPopupKind::HostLobby { players },
                ..
            } => {
                self.mp
                    .session
                    .await_players(self.mp.transport.as_mut(), &driver_cp1251);
                let live_players: Vec<String> = self
                    .mp
                    .session
                    .players
                    .active_nicknames()
                    .into_iter()
                    .map(decode_cp1251)
                    .collect();
                if !live_players.is_empty() {
                    *players = live_players;
                }
            }
            UiScreen::MpPopup {
                kind: MpPopupKind::ClientConnecting { connected },
                ..
            } => {
                if self.mp.session.role == SessionRole::None {
                    if self.mp.session.is_on {
                        self.mp.session.poll_init_as_client(
                            self.mp.transport.as_mut(),
                            &driver_cp1251,
                            self.mp.lobby_now_ms,
                        );
                    }
                    if !self.mp.session.is_on {
                        transition = LobbyTransition::Notice(96);
                    } else if self.mp.session.role == SessionRole::Client {
                        *connected = true;
                        self.mp.connect_elapsed_ms = 0.0;
                    } else {
                        self.mp.connect_elapsed_ms += dt_ms;
                        if self.mp.connect_elapsed_ms >= MP_CONNECT_TIMEOUT_MS {
                            transition = LobbyTransition::WaitOrCancel;
                        }
                    }
                }
                if self.mp.session.role == SessionRole::Client {
                    *connected = true;
                    match self
                        .mp
                        .session
                        .receive_host_settings(self.mp.transport.as_mut())
                    {
                        HostSettingsPoll::Pending => {}
                        HostSettingsPoll::HostDisconnected => {
                            self.mp.session.destroy(self.mp.transport.as_mut());
                            transition = LobbyTransition::Notice(309);
                        }
                        HostSettingsPoll::Received(setup) => {
                            let lobby_nicknames = setup
                                .nicknames
                                .iter()
                                .map(|b| decode_cp1251(b))
                                .collect::<Vec<_>>();
                            let (veh, col) = self.mp.join_vehicle;
                            let cfg = MultiplayerStartConfig {
                                is_host: false,
                                race_type: MultiplayerRaceType::from_u8(setup.race_type),
                                arcade: self.ui.options.mp.arcade,
                                traffic_pct: setup.traffic_size,
                                weather_pct: setup.weather,
                                day_pct: setup.day_size,
                                driver_name: self.ui.active_driver.clone(),
                                selected_vehicle: veh,
                                selected_color: col,
                                local_player_index: self.mp.session.local_player_index,
                                lobby_slot: self.mp.session.lobby_slot,
                                players_count: setup.players_count.max(1),
                                lobby_nicknames,
                                local_transport_id: self.mp.transport.local_player_id(),
                                remote_transport_ids: self.mp.transport.remote_players(),
                                peer_slots: std::collections::BTreeMap::new(),
                                send_rate_hz: self.config.mp_send_rate_hz,
                            };
                            transition = LobbyTransition::LaunchClient(cfg);
                        }
                    }
                }
            }
            _ => {}
        }

        match transition {
            LobbyTransition::None => {}
            LobbyTransition::Notice(mess_id) => {
                self.ui.screen = UiScreen::MpPopup {
                    kind: MpPopupKind::Notice {
                        mess_id,
                        fallback: String::new(),
                    },
                    selected_btn: 0,
                };
            }
            LobbyTransition::WaitOrCancel => {
                self.ui.screen = UiScreen::MpPopup {
                    kind: MpPopupKind::WaitOrCancel,
                    selected_btn: 0,
                };
            }
            LobbyTransition::LaunchClient(cfg) => {
                self.mp.last_start_cfg = Some(cfg.clone());
                self.enqueue_mp_load(cfg);
            }
        }
    }

    pub(in crate::live_game) fn pump_and_sync_multiplayer(&mut self, dt_ms: f64) {
        self.host
            .pump_multiplayer_transport(self.mp.transport.as_mut());
        self.sync_multiplayer_session_events(dt_ms);
    }

    fn sync_multiplayer_session_events(&mut self, dt_ms: f64) {
        let (
            is_host,
            race_type,
            race_started,
            ovation,
            hud_msg,
            restart_req,
            end_phase,
            host_dropped,
        ) = {
            let Some(mp) = self.host.env.mp_sync.as_mut() else {
                return;
            };
            let is_host = mp.config.is_host;
            let host_id = self.mp.session.host_player;
            let host_dropped =
                !is_host && host_id != 0 && !mp.config.remote_transport_ids.contains(&host_id);
            (
                is_host,
                mp.config.race_type,
                mp.race_started,
                std::mem::take(&mut mp.pending_ovation_sound),
                mp.pending_hud_message.take(),
                std::mem::take(&mut mp.pending_mp_restart),
                mp.pending_mp_end_game.take(),
                host_dropped,
            )
        };

        if ovation {
            let _ = self.audio.trigger_named_sfx("ovation1Sound", 1.0);
        }
        if let Some(msg) = hud_msg {
            self.push_pager_message(msg.clone());
            self.active_screen_notice = Some((msg, 4000.0));
        }

        if matches!(self.ui.screen, UiScreen::MpConnect { .. }) {
            let go_fired = self.host.world.core.player_view.start_lights.go_fired_40;
            if race_started || go_fired {
                self.ui.screen = UiScreen::InGame;
            } else {
                let updated_players = self.mp_players_ready_list();
                if let UiScreen::MpConnect { players, .. } = &mut self.ui.screen {
                    *players = updated_players;
                }
            }
        }

        if host_dropped
            || matches!(
                end_phase,
                Some(END_GAME_PHASE_HOST_LEFT | END_GAME_PHASE_EXIT_TO_MENU)
            )
        {
            self.execute_ui_actions(vec![UiAction::ReturnToMainMenu]);
            self.ui.screen = UiScreen::MpPopup {
                kind: MpPopupKind::Notice {
                    mess_id: 309,
                    fallback: "Connection lost".to_owned(),
                },
                selected_btn: 0,
            };
            return;
        }

        if restart_req {
            self.enqueue_mp_restart_from_last_cfg();
            return;
        }

        if let Some(_phase) = end_phase
            && !matches!(self.ui.economy, Some(EconomyDialog::EndGame { .. }))
        {
            let (_, result) = self.host.mp_scoreboard();
            let won = result == MpMatchResult::Won;
            let mode = match (race_type, won) {
                (MultiplayerRaceType::Truckball, true) => EndGameMode::MpTballWin,
                (MultiplayerRaceType::Truckball, false) => EndGameMode::MpTballLose,
                (_, true) => EndGameMode::MpRaceWin,
                (_, false) => EndGameMode::MpRaceLose,
            };
            self.mp.endgame_elapsed_ms = 0.0;
            self.open_end_game_dialog(mode);
        }

        if is_host
            && matches!(
                self.ui.economy,
                Some(EconomyDialog::EndGame { mode, .. }) if mode.is_multiplayer()
            )
        {
            self.mp.endgame_elapsed_ms += dt_ms;
            if self.mp.endgame_elapsed_ms >= MP_ENDGAME_AUTO_RESTART_MS {
                self.mp.endgame_elapsed_ms = 0.0;
                self.execute_ui_actions(vec![UiAction::MpRestartRace]);
            }
        }
    }

    fn close_active_movie_raw(&mut self) -> Option<(MovieMode, bool)> {
        let mut movie = self.active_movie.take()?;
        let mode = movie.mode();
        let was_music_playing = movie.was_music_playing();
        if let Some(tid) = movie.close(&self.audio, None) {
            self.stale_movie_textures.push(tid);
        }
        Some((mode, was_music_playing))
    }

    fn try_start_movie(&mut self, filename: &str, mode: MovieMode) -> bool {
        if !self.config.enable_movies {
            return false;
        }
        let _ = self.close_active_movie_raw();
        let vfs_path = resolve_movie_vfs_path(self.install_movie_dir.as_deref(), filename, mode);
        let was_music_playing = self.audio.engine().music_get_state() == MusicState::Playing;
        match MoviePlayer::open(
            self.host.env.vfs.as_ref(),
            &vfs_path,
            mode,
            &self.audio,
            was_music_playing,
        ) {
            Ok(player) => {
                self.clear_held_driving_inputs();
                if mode.is_over_game() {
                    self.audio.engine().music_stop();
                    self.audio.update(None, &WorldAudioFrameInput::default());
                    self.ffb_state.set_paused(
                        &mut self.gamepads,
                        true,
                        self.sim_now_ms.max(0.0) as u64,
                    );
                }
                self.active_movie = Some(player);
                true
            }
            Err(err) => {
                log::info!("live_game: movie '{vfs_path}' unavailable ({err}); skipping");
                false
            }
        }
    }

    fn finish_active_movie(&mut self) {
        let Some((mode, was_music_playing)) = self.close_active_movie_raw() else {
            return;
        };
        self.clear_held_driving_inputs();
        match mode {
            MovieMode::Intro | MovieMode::Demo => {}
            MovieMode::NewGame => {
                if let Some(kind) = self.deferred_new_game.take() {
                    self.enqueue_world_load(kind);
                }
            }
            MovieMode::InGameClip => {
                if was_music_playing && self.ui.options.music_enabled && !self.config.silent_audio {
                    self.audio.engine().music_play();
                }
            }
            MovieMode::Wrecked => self.open_end_game_dialog(EndGameMode::Wrecked),
            MovieMode::Bankrupt => self.open_end_game_dialog(EndGameMode::Bankrupt),
            MovieMode::CareerWon => self.open_end_game_dialog(EndGameMode::PlayerWin),
        }
    }

    /// Returns any pending `(width, height, fullscreen_change)` window directive from `ApplyOptions`.
    #[must_use]
    pub fn take_pending_window_config(&mut self) -> Option<(u32, u32, Option<bool>)> {
        self.pending_window_config.take()
    }

    /// Synchronizes runtime window fullscreen state with CLI overrides and toggle hotkeys
    /// without altering the `TRUCK.INI`-persisted preference.
    pub fn set_window_fullscreen_state(&mut self, fullscreen: bool) {
        self.ui.options.fullscreen = fullscreen;
        self.last_applied_fullscreen = fullscreen;
    }

    fn save_persisted_truck_ini(&self, opts: &UiOptions, driver_name: &str) {
        let mut to_save = opts.clone();
        to_save.fullscreen = self.persisted_fullscreen;
        let vfs = Arc::clone(&self.host.env.vfs);
        save_truck_ini_options(vfs.as_ref(), &to_save, driver_name);
    }

    /// Returns the resolved presentation pacing settings (after `dev_menu.ini` + CLI overrides).
    #[must_use]
    pub const fn presentation_pacing(&self) -> PresentationPacing {
        self.pacing
    }

    /// Returns any runtime presentation pacing change requested from `dev_menu` Tab 5.
    #[must_use]
    pub fn take_pending_pacing_update(&mut self) -> Option<PresentationPacing> {
        self.pending_pacing_update.take()
    }

    /// Clears `InterpPoseCache` and snaps all live `SceneGraph` `Matrix` nodes so explicit
    /// teleports, vehicle swaps, or world loads take effect immediately without visual stretch.
    fn snap_interp_after_mutation(&mut self) {
        self.renderer.clear_interp_poses();
        self.renderer.cam_feel.reset_on_snap();
        self.renderer.invalidate_shadow_caches();
        self.host.env.scene.graph.snap_dynamic_poses();
        self.last_render_alpha = 1.0;
    }

    /// Returns the active presentation override camera (`Photo Mode` > `Cutscene` > `Free Cam`).
    #[inline]
    #[must_use]
    pub(in crate::live_game) fn active_override_cam(&self) -> Option<&FreeCamState> {
        if self.photo_mode.active {
            Some(&self.photo_mode.cam)
        } else if let Some(ref cs) = self.active_cutscene {
            Some(&cs.cam)
        } else if self.free_cam.active {
            Some(&self.free_cam)
        } else {
            None
        }
    }

    /// Returns `true` when Photo Mode, a built-in cutscene, or Free Cam currently owns the camera.
    #[inline]
    #[must_use]
    pub(in crate::live_game) fn has_override_cam(&self) -> bool {
        self.active_override_cam().is_some()
    }

    /// Slews smooth interior cab left/right look (`cab_look_yaw`) and presentation-only camera
    /// feel (`cam_feel`: multi-turn steering wheel, look-to-apex, mouse auto-return, cab inertia)
    /// at real render `dt` so pace stays invariant across 60, 144, and 240+ Hz.
    pub(in crate::live_game) fn step_cab_look_yaw(&mut self, dt_secs: f32) {
        let override_cam = self.has_override_cam();
        let in_cab = !override_cam && self.host.world.core.player_view.camera_mode_1400 == 0;
        let clamped_dt = dt_secs.clamp(0.0, 0.05);
        let cab_xpyr = if self.renderer.unified_zoom {
            self.renderer.zoom_xpyramid
        } else {
            self.renderer.cab_xpyramid
        };
        let aspect = (self.viewport_size.0.max(1) as f32) / (self.viewport_size.1.max(1) as f32);
        self.renderer
            .cam_feel
            .sync_cab_view_geometry(cab_xpyr, aspect);
        if in_cab {
            let clamp_ws = !self.renderer.classic_mode
                && !self.renderer.cabin_3d.has_active_cabin()
                && !self.renderer.cubemap_cabin.allows_360();
            let walls = if clamp_ws {
                self.renderer.resolve_active_retail_cab_walls(&self.host)
            } else {
                None
            };
            self.renderer
                .cam_feel
                .set_retail_cab_widescreen_clamp(clamp_ws, walls);
            let target_yaw = discrete_cab_look_yaw_clamped(
                self.host.world.core.player_view.look_dir_1396,
                self.renderer.cam_feel.cab_xpyr,
                self.renderer.cam_feel.viewport_aspect,
                walls,
                clamp_ws,
            );
            if !self.paused && !self.host.env.paused {
                self.renderer.cab_look_yaw =
                    slew_cab_look_yaw(self.renderer.cab_look_yaw, target_yaw, clamped_dt);
            }
        } else {
            self.renderer.cab_look_yaw = 0.0;
        }
        if !self.paused && !self.host.env.paused && !override_cam {
            let (steer_pedal, truck_world, truck_vel, fwd_speed) = self
                .host
                .world
                .core
                .player_view
                .validated_player_car(&self.host.world.core.vehicles)
                .and_then(|pcar| {
                    let v = self.host.world.core.vehicles.get(pcar)?;
                    let steer = v
                        .cab
                        .and_then(|cid| self.host.world.core.cabs.get(cid))
                        .map_or(0.0, |c| c.engine.pedal_10720);
                    let tw = self
                        .host
                        .world
                        .core
                        .fleet
                        .get(v.body)
                        .map(|b| b.item.mat692.mul_mat(&b.item.mat500));
                    let dash = self.host.world.core.vehicles.dash_snapshot(
                        pcar,
                        &self.host.world.core.fleet,
                        &self.host.world.core.cabs,
                    );
                    let vel = Vec3::new(dash.vel[0], dash.vel[1], dash.vel[2]);
                    let fwd = self
                        .host
                        .world
                        .vehicle_sound_snapshot(pcar)
                        .map_or(0.0, |ss| ss.cab_fwd_speed_13104);
                    Some((steer, tw, vel, fwd))
                })
                .unwrap_or((0.0, None, Vec3::ZERO, 0.0));
            self.renderer.cam_feel.step(
                clamped_dt,
                steer_pedal,
                truck_world,
                truck_vel,
                fwd_speed,
                in_cab,
                self.left_mouse_down || self.right_mouse_down || self.touch_cam.is_active(),
            );
        }
    }

    /// Applies runtime graphics (`video`/`grf`/`dtl`/`xpyramid`) and controller (`deadzone_pct`/`split_pedals`) options.
    fn apply_graphics_and_controller_options(&mut self, opts: &UiOptions, check_window: bool) {
        self.renderer.detail_level = opts.gfx_detail.clamp(0, 100);
        self.renderer.quality_level = opts.gfx_quality.clamp(0, 100);
        self.renderer.cab_xpyramid = opts.cab_xpyramid.clamp(1.2, 2.0);
        self.host.env.scene.detail_level =
            ((i32::from(opts.gfx_detail.clamp(0, 100)) * 3 + 50) / 100).clamp(0, 3);
        let dz_10000 = i32::from(opts.deadzone_pct.clamp(0, 40)) * 100;
        for axis in 0..8 {
            self.gamepads.set_deadzone(axis, dz_10000);
        }
        self.host.env.input.split_pedals = opts.split_pedals;
        let res_changed = opts.gfx_res_flag != self.last_applied_video_flag;
        let fs_changed = opts.fullscreen != self.last_applied_fullscreen;
        if check_window && (res_changed || fs_changed) {
            self.last_applied_video_flag = opts.gfx_res_flag;
            if fs_changed {
                self.last_applied_fullscreen = opts.fullscreen;
                self.persisted_fullscreen = opts.fullscreen;
            }
            let (w, h) = resolution_from_video_flag(opts.gfx_res_flag);
            self.pending_window_config = Some((w, h, fs_changed.then_some(opts.fullscreen)));
        }
    }

    /// Flushes Cab-view `Home`/`End` FOV (`xpyramid`) changes to `TRUCK.INI` and opt-in
    /// `unified_zoom` changes to `openkor.ini` when dirty.
    pub(in crate::live_game) fn flush_cab_fov_if_dirty(&mut self) {
        if std::mem::take(&mut self.cab_fov_dirty) {
            self.save_persisted_truck_ini(&self.ui.options, &self.ui.active_driver);
        }
        if std::mem::take(&mut self.openkor_zoom_dirty) {
            self.ui.options.save_openkor_ini(self.host.env.vfs.as_ref());
        }
    }

    /// Synchronizes `MoverFleet`'s DEV-052 collision patches flag with `openkor.ini` `[PHYSICS]`,
    /// forcing `false` (exact retail) whenever a `.tr` replay is playing or recording so retail
    /// input-log replays remain 100% deterministic.
    // Deviation DEV-052: centralized effective collision patches guard across UI/CLI/replays.
    pub fn sync_effective_collision_patches(&mut self) {
        let effective = if self.playing_replay.is_some() || self.recording_replay.is_some() {
            false
        } else {
            self.ui.options.openkor.collision_patches
        };
        self.host.world.core.fleet.set_collision_patches(effective);
    }

    /// Flushes any active live `.tr` recording (`<name>.tr` + `<name>.mvp`) via `Vfs`.
    pub fn finalize_replay_recording(&mut self) {
        let Some(rec) = self.recording_replay.take() else {
            return;
        };
        self.sync_effective_collision_patches();
        if rec.frames.is_empty() {
            return;
        }
        let name = sanitize_replay_name(&self.record_replay_name);
        let thumb = self.cached_esc_thumbnail.as_deref();
        if let Err(err) = rec.save_to_vfs(&self.host.env.vfs, &name, thumb) {
            log::warn!("live_game: failed to save .tr replay '{name}': {err}");
        } else {
            self.last_status_note = Some(format!(
                "Saved replay {name}.tr ({} frames)",
                rec.frames.len()
            ));
        }
    }

    #[inline]
    fn allow_world_touch_cam(&self) -> bool {
        self.world_loaded
            && !self.ui.is_front_end()
            && !self.ui.captures_gameplay_input()
            && self.active_cutscene.is_none()
            && (self.free_cam.active || self.renderer.cam_feel.mouse_look_enabled)
    }

    /// Routes a physical-pixel [`TouchEvent`] (Android / touchscreen) into Photo Mode,
    /// `openkor-ui`, and open-viewport multi-touch camera controls (1-finger look/orbit,
    /// 2-finger pinch-to-zoom & pan, double-tap recenter; Deviations DEV-043 / DEV-044).
    pub fn handle_touch(&mut self, touch: TouchEvent) {
        let vh = self.viewport_size.1 as f32;
        if let Some(movie) = self.active_movie.as_mut() {
            if movie.should_skip_on_touch(touch, vh) {
                self.finish_active_movie();
            }
            return;
        }
        let now_ms = self.mp.lobby_now_ms;

        // `F7` Photo Mode owns the full touch viewport (no virtual driving controls).
        if self.photo_mode.active {
            let g = self
                .touch_cam
                .on_touch(touch.id, touch.phase, touch.x, touch.y, vh, now_ms);
            self.apply_photo_mode_touch_gesture(g);
            return;
        }

        // Fingers already claimed by open-viewport camera look stay owned by `touch_cam` until
        // lifted so dragging down over the bottom HUD never accidentally triggers pedals.
        if !self.allow_world_touch_cam() {
            self.touch_cam.clear();
        } else if self.touch_cam.tracks(touch.id) {
            let g = self
                .touch_cam
                .on_touch(touch.id, touch.phase, touch.x, touch.y, vh, now_ms);
            self.apply_world_touch_camera_gesture(g);
            return;
        }

        let phase = match touch.phase {
            AppTouchPhase::Started => UiTouchPhase::Started,
            AppTouchPhase::Moved => UiTouchPhase::Moved,
            AppTouchPhase::Ended => UiTouchPhase::Ended,
            AppTouchPhase::Cancelled => UiTouchPhase::Cancelled,
        };
        let ev = UiInputEvent::Touch {
            id: touch.id,
            phase,
            x: touch.x,
            y: touch.y,
        };
        let snap = self.build_hud_snapshot();
        let vfs = Arc::clone(&self.host.env.vfs);
        let (vw, vh_u32) = self.viewport_size;
        let (consumed, actions) = self.ui.handle_input(&ev, vw, vh_u32, &snap, vfs.as_ref());
        self.execute_ui_actions(actions);

        if !self.allow_world_touch_cam() {
            self.touch_cam.clear();
        } else if !consumed {
            let g = self
                .touch_cam
                .on_touch(touch.id, touch.phase, touch.x, touch.y, vh, now_ms);
            self.apply_world_touch_camera_gesture(g);
        }
    }

    fn apply_photo_mode_touch_gesture(&mut self, g: TouchCameraGesture) {
        if g.drag_dx.abs() > 1e-4 || g.drag_dy.abs() > 1e-4 {
            self.photo_mode.apply_mouse_drag(g.drag_dx, g.drag_dy);
        }
        if g.pinch_delta.abs() > 1e-4 {
            self.photo_mode.adjust_fov(-g.pinch_delta * 0.10);
        }
        if g.pan_dx.abs() > 1e-4 || g.pan_dy.abs() > 1e-4 {
            self.photo_mode.apply_touch_pan(g.pan_dx, g.pan_dy);
        }
        if g.double_tap {
            self.photo_mode.reset_camera_lens();
        }
    }

    fn apply_world_touch_camera_gesture(&mut self, g: TouchCameraGesture) {
        if self.free_cam.active {
            if g.drag_dx.abs() > 1e-4 || g.drag_dy.abs() > 1e-4 {
                self.free_cam.yaw -= g.drag_dx * 0.004;
                self.free_cam.pitch = (self.free_cam.pitch - g.drag_dy * 0.004).clamp(-1.45, 1.45);
            }
            if g.pinch_delta.abs() > 1e-4 || g.pan_dx.abs() > 1e-4 || g.pan_dy.abs() > 1e-4 {
                let rot = Mat3x4::rotation_x(self.free_cam.pitch)
                    .mul_mat(&Mat3x4::rotation_z(self.free_cam.yaw));
                let right = Vec3::new(rot.m[0], rot.m[1], rot.m[2]);
                let fwd = Vec3::new(rot.m[3], rot.m[4], rot.m[5]);
                let up = Vec3::new(rot.m[6], rot.m[7], rot.m[8]);
                let speed = self.free_cam.speed.clamp(5.0, 400.0);
                self.free_cam.pos += fwd * (g.pinch_delta * speed * 0.12)
                    + right * (-g.pan_dx * speed * 0.003)
                    + up * (g.pan_dy * speed * 0.003);
            }
            return;
        }
        if !self.renderer.cam_feel.mouse_look_enabled {
            return;
        }
        let in_cab = self.host.world.core.player_view.camera_mode_1400 == 0;
        if g.drag_dx.abs() > 1e-4 || g.drag_dy.abs() > 1e-4 {
            self.renderer
                .cam_feel
                .apply_mouse_drag(g.drag_dx, g.drag_dy, in_cab);
        }
        if !in_cab && g.pinch_delta.abs() > 1e-4 {
            self.renderer.cam_feel.apply_chase_zoom(g.pinch_delta);
        }
        if g.double_tap {
            self.renderer.cam_feel.reset_camera_view();
        }
    }

    /// Processes a translated [`AppEvent`] (keyboard, mouse, text input, resize, close/quit).
    pub fn handle_event(&mut self, event: &AppEvent) {
        if let AppEvent::Resized { width, height } = *event
            && width > 0
            && height > 0
        {
            self.viewport_size = (width, height);
            let cab_xpyr = if self.renderer.unified_zoom {
                self.renderer.zoom_xpyramid
            } else {
                self.renderer.cab_xpyramid
            };
            self.renderer
                .cam_feel
                .sync_cab_view_geometry(cab_xpyr, (width as f32) / (height as f32));
            if self.was_frozen_backdrop {
                self.needs_scene_grab = true;
            }
        }

        if self.active_movie.is_some() {
            match *event {
                AppEvent::QuitRequested => {
                    self.should_quit = true;
                }
                AppEvent::Key {
                    code,
                    vk,
                    pressed: false,
                    ..
                } => {
                    self.held_keys.remove(&(code as u32));
                    if (1..256).contains(&vk) {
                        self.host.env.input.set_key(vk as usize, false);
                    }
                }
                AppEvent::Key {
                    code,
                    pressed: true,
                    repeat: false,
                    ..
                } => {
                    if self
                        .active_movie
                        .as_ref()
                        .is_some_and(|m| m.should_skip_on_key(code))
                    {
                        self.finish_active_movie();
                    }
                }
                AppEvent::MouseButton {
                    button,
                    pressed: true,
                    ..
                } => {
                    if self
                        .active_movie
                        .as_ref()
                        .is_some_and(|m| m.should_skip_on_mouse_button(button))
                    {
                        self.finish_active_movie();
                    }
                }
                AppEvent::FocusChanged(false) => {
                    self.clear_held_driving_inputs();
                }
                _ => {}
            }
            return;
        }

        // Intercept all input while `F7` Photo Mode is active (Deviation DEV-044) so flight
        // controls never leak into the paused vehicle or ESC menus.
        if self.photo_mode.active {
            match *event {
                AppEvent::Key {
                    code,
                    pressed: true,
                    repeat,
                    ..
                } => {
                    self.held_keys.insert(code as u32);
                    if !repeat && self.photo_mode.handle_key_press(code) {
                        self.exit_photo_mode();
                    }
                }
                AppEvent::Key {
                    code,
                    pressed: false,
                    ..
                } => {
                    self.held_keys.remove(&(code as u32));
                }
                AppEvent::MouseButton {
                    button: MouseButton::Right,
                    pressed,
                    x,
                    y,
                } => {
                    self.right_mouse_down = pressed;
                    if pressed {
                        self.last_mouse = Some((x, y));
                        self.mouse_drag_moved_px = 0.0;
                    } else if !self.left_mouse_down {
                        self.last_mouse = None;
                    }
                }
                AppEvent::MouseButton {
                    button: MouseButton::Left,
                    pressed,
                    x,
                    y,
                } => {
                    let was_down = self.left_mouse_down;
                    self.left_mouse_down = pressed;
                    if pressed {
                        self.last_mouse = Some((x, y));
                        self.mouse_drag_moved_px = 0.0;
                    } else {
                        if !self.right_mouse_down {
                            self.last_mouse = None;
                        }
                        if was_down && self.record_mouse_click_is_double(x, y) {
                            self.photo_mode.reset_camera_lens();
                        }
                    }
                }
                AppEvent::MouseMove { x, y } => {
                    if self.right_mouse_down || self.left_mouse_down {
                        if let Some((lx, ly)) = self.last_mouse {
                            let dx = x - lx;
                            let dy = y - ly;
                            self.mouse_drag_moved_px += dx.hypot(dy);
                            self.photo_mode.apply_mouse_drag(dx, dy);
                        }
                        self.last_mouse = Some((x, y));
                    }
                }
                AppEvent::MouseWheel { delta_y, .. } => {
                    self.photo_mode.adjust_fov(-delta_y * 0.08);
                }
                AppEvent::TrackpadPan { dx, dy } => {
                    self.photo_mode.apply_mouse_drag(dx * 0.75, dy * 0.75);
                }
                AppEvent::PinchGesture { delta } => {
                    self.photo_mode.adjust_fov(-delta * 0.65);
                }
                AppEvent::DoubleTapGesture => {
                    self.photo_mode.reset_camera_lens();
                }
                AppEvent::FocusChanged(false) => {
                    self.held_keys.clear();
                    self.left_mouse_down = false;
                    self.right_mouse_down = false;
                    self.last_mouse = None;
                    self.mouse_drag_moved_px = 0.0;
                    self.last_mouse_click = None;
                    self.touch_cam.clear();
                }
                _ => {}
            }
            return;
        }

        // Allow `Escape` to stop an active showcase cutscene immediately when Dev Menu is closed.
        if let AppEvent::Key {
            code: KeyCode::Escape,
            pressed: true,
            repeat: false,
            ..
        } = *event
            && self.active_cutscene.is_some()
            && !self.ui.dev_menu.open
        {
            self.stop_active_cutscene();
            return;
        }

        // Intercept `Tab` during live `.tr` replay playback before `openkor-ui` consumes it as Map toggle.
        if let AppEvent::Key {
            code: KeyCode::Tab,
            pressed: true,
            repeat: false,
            ..
        } = *event
            && !self.ui.captures_gameplay_input()
            && let Some(pb) = self.playing_replay.as_mut()
        {
            pb.speed_scale = if pb.speed_scale < 1.5 {
                2.0
            } else if pb.speed_scale < 3.0 {
                4.0
            } else {
                1.0
            };
            self.active_screen_notice =
                Some((format!("Повтор: {}x", pb.speed_scale as u32), 1500.0));
            return;
        }

        // Diagnostic debug shortcuts (`Ctrl+Shift+F1` wireframe, `Ctrl+Shift+F2` Free Cam)
        // stay off bare `Shift` so holding `Shift` boost (`DEV-016`) never hijacks `F1`–`F5`.
        if let AppEvent::Key {
            code,
            modifiers,
            pressed: true,
            repeat: false,
            ..
        } = *event
            && modifiers.ctrl
            && modifiers.shift
            && !modifiers.alt
            && !modifiers.super_key
            && !self.ui.captures_gameplay_input()
        {
            if code == KeyCode::F1 {
                self.ui.options.wireframe = !self.ui.options.wireframe;
                self.renderer.wireframe = self.ui.options.wireframe;
                return;
            }
            if code == KeyCode::F2 {
                self.execute_ui_actions(vec![UiAction::ToggleFreeCam]);
                return;
            }
        }

        // Route UI-relevant events to `openkor-ui` first.
        if let Some(ui_ev) = translate_app_event_to_ui(event) {
            let was_exchange = matches!(self.ui.economy, Some(EconomyDialog::Exchange { .. }));
            // Skip full world HUD snapshot assembly on mouse motion during plain driving (no
            // open menu, economy dialog, dev menu, or replay VTR hover controls).
            let skip_pointer_snapshot = matches!(ui_ev, UiInputEvent::PointerMove { .. })
                && self.ui.screen == UiScreen::InGame
                && self.ui.economy.is_none()
                && !self.ui.dev_menu.open
                && self.playing_replay.is_none();
            let snap = if skip_pointer_snapshot {
                openkor_ui::HudSnapshot::default()
            } else {
                self.build_hud_snapshot()
            };
            let vfs = Arc::clone(&self.host.env.vfs);
            let (vw, vh) = self.viewport_size;
            let (consumed, actions) = self.ui.handle_input(&ui_ev, vw, vh, &snap, vfs.as_ref());
            if !was_exchange
                && matches!(self.ui.economy, Some(EconomyDialog::Exchange { .. }))
                && self.world_loaded
            {
                self.cached_exchange = map_exchange_screen(self.host.ui_query_exchange_screen());
            }
            self.execute_ui_actions(actions);
            if consumed || self.ui.captures_gameplay_input() {
                match *event {
                    AppEvent::Key {
                        code,
                        vk,
                        pressed: false,
                        ..
                    } => {
                        self.held_keys.remove(&(code as u32));
                        if (1..256).contains(&vk) {
                            self.host.env.input.set_key(vk as usize, false);
                        }
                    }
                    AppEvent::MouseButton {
                        button: MouseButton::Left,
                        pressed: false,
                        ..
                    } => {
                        self.left_mouse_down = false;
                        if !self.right_mouse_down {
                            self.last_mouse = None;
                        }
                    }
                    AppEvent::MouseButton {
                        button: MouseButton::Right,
                        pressed: false,
                        ..
                    } => {
                        self.right_mouse_down = false;
                        if !self.left_mouse_down {
                            self.last_mouse = None;
                        }
                    }
                    _ => {}
                }
                if self.ui.captures_gameplay_input() {
                    self.left_mouse_down = false;
                    self.right_mouse_down = false;
                    self.last_mouse = None;
                    self.last_mouse_click = None;
                }
                return;
            }
        }

        match *event {
            AppEvent::QuitRequested => {
                self.should_quit = true;
            }
            AppEvent::Key {
                code,
                vk,
                modifiers,
                pressed: true,
                repeat,
                ..
            } => {
                self.held_keys.insert(code as u32);
                // Retail classic paused cheat codes (`SLALLCHEATS`, `SLREPAIR`, `SLFILLUP`, `SLMAP`,
                // `SLROADS`, `SLTURBINE`, `SLRECOVER` via `GameInputState::process_event`).
                if self.paused
                    && self.world_loaded
                    && !self.ui.is_front_end()
                    && !repeat
                    && (1..256).contains(&vk)
                {
                    let key_u8 = vk as u8;
                    if key_u8.is_ascii_alphanumeric() {
                        let fired = self.host.world.core.player_view.input.process_event(
                            GameInputEvent::KeyDown { key: key_u8 },
                            &mut self.host.env,
                        );
                        if let Some(cheat_idx) = fired {
                            self.apply_retail_cheat(cheat_idx);
                        }
                    }
                }
                if !repeat {
                    self.handle_discrete_key(code, vk, modifiers.ctrl);
                }
                if !self.has_override_cam() && (1..256).contains(&vk) {
                    let vk_u8 = vk as u8;
                    let vk_usize = usize::from(vk_u8);
                    // Retail actions 20 (`V` camera toggle), 38 (`W` wipers), and 41 (`Space` ignition)
                    // expect a 1-frame rising edge (`world_objects.cpp:4327`).
                    let is_cam_key = self.matches_action_key(20, vk);
                    let is_wiper_key = self.matches_action_key(38, vk);
                    let is_ignition_key = self.matches_action_key(41, vk);
                    if is_cam_key || is_wiper_key || is_ignition_key {
                        if !repeat {
                            self.host.env.input.set_key(vk_usize, true);
                            self.pending_one_frame_vks.push(vk_usize);
                            if is_cam_key {
                                self.pending_replay_edges |= 1 << 4;
                                self.renderer.cam_feel.reset_look();
                            }
                            if is_wiper_key {
                                self.pending_replay_edges |= 1 << 3;
                                self.windscreen.toggle_wipers();
                            }
                            if is_ignition_key {
                                self.check_ignition_out_of_fuel_prompt();
                            }
                        }
                    } else {
                        self.host.env.input.set_key(vk_usize, true);
                    }
                }
            }
            AppEvent::Key {
                code,
                vk,
                pressed: false,
                ..
            } => {
                self.held_keys.remove(&(code as u32));
                if (1..256).contains(&vk) {
                    let vk_usize = vk as usize;
                    // Preserve queued 1-frame edge pulses (e.g. rapid `V` taps between sim ticks)
                    // until `step_one_fixed_frame` delivers and clears them.
                    if !self.pending_one_frame_vks.contains(&vk_usize) {
                        self.host.env.input.set_key(vk_usize, false);
                    }
                }
            }
            AppEvent::MouseButton {
                button: MouseButton::Left,
                pressed,
                x,
                y,
            } => {
                let was_down = self.left_mouse_down;
                self.left_mouse_down = pressed;
                if pressed {
                    self.last_mouse = Some((x, y));
                    self.mouse_drag_moved_px = 0.0;
                } else {
                    if !self.right_mouse_down {
                        self.last_mouse = None;
                    }
                    if was_down
                        && self.record_mouse_click_is_double(x, y)
                        && self.world_loaded
                        && !self.ui.is_front_end()
                        && !self.ui.captures_gameplay_input()
                        && !self.has_override_cam()
                        && self.renderer.cam_feel.mouse_look_enabled
                    {
                        self.renderer.cam_feel.reset_camera_view();
                    }
                }
            }
            AppEvent::MouseButton {
                button: MouseButton::Right,
                pressed,
                x,
                y,
            } => {
                self.right_mouse_down = pressed;
                if pressed {
                    self.last_mouse = Some((x, y));
                    self.mouse_drag_moved_px = 0.0;
                } else if !self.left_mouse_down {
                    self.last_mouse = None;
                }
            }
            AppEvent::MouseButton {
                button: MouseButton::Middle,
                pressed: true,
                ..
            } => {
                if self.world_loaded
                    && !self.ui.is_front_end()
                    && !self.ui.captures_gameplay_input()
                    && !self.has_override_cam()
                {
                    self.renderer.cam_feel.reset_camera_view();
                }
            }
            AppEvent::MouseMove { x, y } => {
                if self.left_mouse_down || self.right_mouse_down {
                    if let Some((lx, ly)) = self.last_mouse {
                        let dx = x - lx;
                        let dy = y - ly;
                        self.mouse_drag_moved_px += dx.hypot(dy);
                        if self.free_cam.active {
                            self.free_cam.yaw -= dx * 0.004;
                            self.free_cam.pitch =
                                (self.free_cam.pitch - dy * 0.004).clamp(-1.45, 1.45);
                        } else if self.world_loaded
                            && !self.ui.is_front_end()
                            && !self.ui.captures_gameplay_input()
                            && !self.has_override_cam()
                            && self.renderer.cam_feel.mouse_look_enabled
                        {
                            let in_cab = self.host.world.core.player_view.camera_mode_1400 == 0;
                            self.renderer.cam_feel.apply_mouse_drag(dx, dy, in_cab);
                        }
                    }
                    self.last_mouse = Some((x, y));
                }
            }
            AppEvent::MouseWheel { delta_y, .. } => {
                if self.world_loaded
                    && !self.ui.is_front_end()
                    && !self.ui.captures_gameplay_input()
                {
                    if self.free_cam.active {
                        let factor = if delta_y > 0.0 { 1.15 } else { 1.0 / 1.15 };
                        self.free_cam.speed = (self.free_cam.speed * factor).clamp(5.0, 400.0);
                    } else if !self.has_override_cam()
                        && self.host.world.core.player_view.camera_mode_1400 != 0
                        && self.renderer.cam_feel.mouse_look_enabled
                    {
                        self.renderer.cam_feel.apply_chase_zoom(delta_y);
                    }
                }
            }
            AppEvent::TrackpadPan { dx, dy } => {
                if self.world_loaded
                    && !self.ui.is_front_end()
                    && !self.ui.captures_gameplay_input()
                {
                    let sdx = dx * 0.75;
                    let sdy = dy * 0.75;
                    if self.free_cam.active {
                        self.free_cam.yaw -= sdx * 0.004;
                        self.free_cam.pitch =
                            (self.free_cam.pitch - sdy * 0.004).clamp(-1.45, 1.45);
                    } else if !self.has_override_cam() && self.renderer.cam_feel.mouse_look_enabled
                    {
                        let in_cab = self.host.world.core.player_view.camera_mode_1400 == 0;
                        self.renderer.cam_feel.apply_mouse_drag(sdx, sdy, in_cab);
                    }
                }
            }
            AppEvent::PinchGesture { delta } => {
                if self.world_loaded
                    && !self.ui.is_front_end()
                    && !self.ui.captures_gameplay_input()
                {
                    if self.free_cam.active {
                        let rot = Mat3x4::rotation_x(self.free_cam.pitch)
                            .mul_mat(&Mat3x4::rotation_z(self.free_cam.yaw));
                        let fwd = Vec3::new(rot.m[3], rot.m[4], rot.m[5]);
                        let speed = self.free_cam.speed.clamp(5.0, 400.0);
                        self.free_cam.pos += fwd * (delta * speed * 1.5);
                    } else if !self.has_override_cam()
                        && self.host.world.core.player_view.camera_mode_1400 != 0
                        && self.renderer.cam_feel.mouse_look_enabled
                    {
                        self.renderer.cam_feel.apply_chase_zoom(delta * 6.0);
                    }
                }
            }
            AppEvent::DoubleTapGesture => {
                if self.world_loaded
                    && !self.ui.is_front_end()
                    && !self.ui.captures_gameplay_input()
                    && !self.has_override_cam()
                    && self.renderer.cam_feel.mouse_look_enabled
                {
                    self.renderer.cam_feel.reset_camera_view();
                }
            }
            AppEvent::FocusChanged(false) => {
                self.held_keys.clear();
                self.pending_one_frame_vks.clear();
                self.host.env.input.clear_keys();
                self.host.env.input.clear_analog_axes();
                self.ui.clear_touches();
                self.touch_cam.clear();
                self.left_mouse_down = false;
                self.right_mouse_down = false;
                self.last_mouse = None;
                self.mouse_drag_moved_px = 0.0;
                self.last_mouse_click = None;
            }
            _ => {}
        }
    }

    pub(in crate::live_game) fn resolve_quickload_slot(
        &self,
        profile_path: &str,
    ) -> Option<String> {
        resolve_quickload_slot_in_vfs(
            &self.host.env.vfs,
            profile_path,
            &self.config.quicksave_name,
        )
    }

    fn record_mouse_click_is_double(&mut self, x: f32, y: f32) -> bool {
        let scale = (self.viewport_size.1.max(1) as f32 / 720.0).clamp(0.75, 3.0);
        if self.mouse_drag_moved_px >= 16.0 * scale {
            self.last_mouse_click = None;
            return false;
        }
        let now_ms = self.mp.lobby_now_ms;
        if let Some((prev_ms, px, py)) = self.last_mouse_click
            && (now_ms - prev_ms) >= 0.0
            && (now_ms - prev_ms) <= 350.0
            && (x - px).hypot(y - py) <= 48.0 * scale
        {
            self.last_mouse_click = None;
            true
        } else {
            self.last_mouse_click = Some((now_ms, x, y));
            false
        }
    }

    fn is_vk_bound_to_any_action(&self, vk: u32) -> bool {
        if !(1..256).contains(&vk) {
            return false;
        }
        let k = vk as i32;
        self.host.env.input.bindings.primary_keys.contains(&k)
            || self.host.env.input.bindings.secondary_keys.contains(&k)
    }

    pub(in crate::live_game) fn matches_action_key(&self, action: usize, vk: u32) -> bool {
        if action >= 47 || !(1..256).contains(&vk) {
            return false;
        }
        let k = vk as i32;
        self.host.env.input.bindings.primary_keys[action] == k
            || self.host.env.input.bindings.secondary_keys[action] == k
    }

    fn handle_discrete_key(&mut self, code: KeyCode, vk: u32, ctrl_mod: bool) {
        // `F6` lossless PNG screenshot (`screenshots/ddphotoNNNN.png` + `photoSound`, Deviation DEV-029).
        if code == KeyCode::F6 && !ctrl_mod && self.world_loaded && !self.ui.is_front_end() {
            self.pending_screenshot = true;
            return;
        }
        // `F7` Photo Mode toggle (Deviation DEV-044); blocked while frozen overlays (`F1`-`F3`/ESC) own the backdrop.
        if code == KeyCode::F7
            && self.world_loaded
            && !self.ui.is_front_end()
            && !self.ui.freezes_world_with_backdrop()
        {
            self.toggle_photo_mode();
            return;
        }
        let is_mp = self.host.env.mp_sync.is_some();
        // Retail `VK_PAUSE` (`startup.cpp:707`): ONLY `Pause` pauses/resumes the game (`P` is Pager);
        // disabled in multiplayer.
        if code == KeyCode::Pause && !self.has_override_cam() && !is_mp {
            self.paused = !self.paused;
            self.host.env.paused = self.paused;
            return;
        }
        if !is_mp && (self.matches_action_key(29, vk) || (vk == 0 && code == KeyCode::F8)) {
            let prof = self.config.quicksave_profile.clone();
            let name = self.config.quicksave_name.clone();
            self.execute_ui_actions(vec![UiAction::SaveGame {
                profile_path: prof,
                save_name: name,
                after_save: 0,
            }]);
            return;
        }
        if !is_mp && (self.matches_action_key(30, vk) || (vk == 0 && code == KeyCode::F9)) {
            if !self.world_loaded {
                return;
            }
            let prof = self.config.quicksave_profile.clone();
            if let Some(name) = self.resolve_quickload_slot(&prof) {
                self.execute_ui_actions(vec![UiAction::LoadSave {
                    profile_path: prof,
                    save_name: name,
                }]);
            }
            return;
        }
        if !self.has_override_cam() {
            if self.matches_action_key(23, vk) || (vk == 0 && code == KeyCode::L) {
                let ctrl_held = ctrl_mod
                    || self.key_held(KeyCode::LCtrl)
                    || self.key_held(KeyCode::RCtrl)
                    || self.host.env.input.action_pressed(4) != 0;
                self.pending_replay_edges |= if ctrl_held { 1 << 1 } else { 1 << 0 };
                self.toggle_headlights(ctrl_held);
                return;
            }
            if self.matches_action_key(40, vk) || (vk == 0 && code == KeyCode::T) {
                self.pending_replay_edges |= 1 << 2;
                self.toggle_hitch();
                return;
            }
            if self.matches_action_key(43, vk) || (vk == 0 && code == KeyCode::P) {
                self.cycle_radio_pager();
                return;
            }
            // Quick camera recenter (`C` when unbound to any retail action; Deviation DEV-043).
            if code == KeyCode::C
                && self.world_loaded
                && !self.ui.is_front_end()
                && !self.is_vk_bound_to_any_action(vk)
            {
                self.renderer.cam_feel.reset_camera_view();
            }
        }
    }

    /// Advances simulation using a fixed-timestep accumulator (`FIXED_SIM_DT_SECS`) clamped
    /// against spiral-of-death, returning `(substeps_executed, render_alpha)`.
    pub fn step_sim(&mut self, dt_secs: f64) -> (u32, f32) {
        let sim_start = Instant::now();
        let res = self.step_sim_inner(dt_secs);
        self.profiler.record_sim(sim_start, sim_start.elapsed());
        res
    }

    fn step_sim_inner(&mut self, dt_secs: f64) -> (u32, f32) {
        // Deviation DEV-056: poll non-blocking Steam bridge handshake at the top of `step_sim`
        // before movie, loading, or front-end early returns so startup sync finishes immediately.
        self.poll_steam_bridge();
        let clamped_dt = if dt_secs.is_finite() && dt_secs >= 0.0 {
            dt_secs.min(self.config.max_frame_dt_secs)
        } else {
            0.0
        };
        // Poll gamepad skip input and advance any active cutscene BEFORE `ui.tick`, so station
        // refueling / CB conversation / F3 peek timers stay frozen while a movie is playing.
        self.poll_gamepad_ui_nav();

        if self.active_movie.is_some() {
            self.audio.update(None, &WorldAudioFrameInput::default());
            let outcome = self
                .active_movie
                .as_mut()
                .map_or(MovieStepOutcome::Finished, |m| {
                    m.step(clamped_dt, &self.audio)
                });
            if outcome == MovieStepOutcome::Finished {
                self.finish_active_movie();
            }
            return (0, self.last_render_alpha);
        }

        // Advance monotonic UI clock (EditBox 300 ms blink, Controls 500 ms blink, 500 ms tooltips)
        // unconditionally before front-end or pause early returns.
        let dt_ms = clamped_dt * 1000.0;
        self.mp.lobby_now_ms += dt_ms;
        // Deviation DEV-054: tick HUD achievement toast animation strictly after fullscreen movie
        // early return (`trw.bne`/`trw1.bne`) and before pause/modal early return (`BackWin`/ESC),
        // pausing timers cleanly during Photo Mode.
        if !self.photo_mode.active && self.world_loaded && !self.ui.is_front_end() {
            self.achievements.tick_toasts(clamped_dt.min(0.1) as f32);
        }
        // Transient `F11` Tab 5 `[x] АвтоКаб` 0.5 s wall-clock polling (works even while sim-paused).
        if self.dev_cabin_auto_reload && self.world_loaded && !self.renderer.classic_mode {
            self.dev_cabin_auto_reload_accum_secs += clamped_dt;
            if self.dev_cabin_auto_reload_accum_secs >= 0.5 {
                self.dev_cabin_auto_reload_accum_secs = 0.0;
                let vfs = self.host.env.vfs.as_ref();
                if self.renderer.cabin_3d.has_changed_on_disk(vfs)
                    || self.renderer.cubemap_cabin.has_changed_on_disk(vfs)
                {
                    self.pending_reload_materials = true;
                }
            }
        } else {
            self.dev_cabin_auto_reload_accum_secs = 0.0;
        }
        let tick_actions = self.ui.tick(dt_ms);
        if !tick_actions.is_empty() {
            self.execute_ui_actions(tick_actions);
        }

        // Poll active multiplayer lobby popups (host `902`/`901`, client connect + 10 s timeout + `950`).
        if matches!(self.ui.screen, UiScreen::MpPopup { .. }) {
            self.poll_mp_lobby(dt_ms);
        }

        // Advance dynamic weighted world boot/load one stage per rendered `UiScreen::Loading` frame
        // (or drain all CPU stages immediately when running headlessly without a renderer).
        if let Some(is_gpu) = self
            .pending_load
            .as_ref()
            .map(PendingWorldLoad::is_gpu_stage)
        {
            if self.ui_renderer.is_none() {
                while self.pending_load.is_some() {
                    self.advance_pending_world_load();
                }
            } else if self.loading_frame_presented {
                self.loading_frame_presented = false;
                if is_gpu {
                    self.gpu_step_armed = true;
                } else {
                    self.advance_pending_world_load();
                }
            }
            return (0, 1.0);
        }

        if !self.world_loaded || self.ui.is_front_end() {
            // Retail plays soundtrack only inside world simulation; keep audio idle on front-end menus.
            self.audio.update(None, &WorldAudioFrameInput::default());
            return (0, 1.0);
        }

        if self.photo_mode.active {
            self.photo_mode.step(clamped_dt as f32, &self.held_keys);
            let ppos = self.photo_mode.cam.pos;
            self.sync_streaming_around(ppos);
            if self.host.env.mp_sync.is_none() {
                self.audio.update(None, &WorldAudioFrameInput::default());
                self.ffb_state.set_paused(
                    &mut self.gamepads,
                    true,
                    self.sim_now_ms.max(0.0) as u64,
                );
                return (0, self.last_render_alpha);
            }
        }

        if self.active_cutscene.is_some() && !self.paused && !self.ui.freezes_world_with_backdrop()
        {
            let player_pos = self.player_truck_world_pos();
            let mut finished_summary = None;
            let mut next_cam_pos = None;
            if let Some(cs) = self.active_cutscene.as_mut() {
                cs.step(clamped_dt, player_pos);
                self.dev_scenario_status = cs.status_line();
                next_cam_pos = Some(cs.cam.pos);
                if cs.finished {
                    let st = cs.benchmark.summary();
                    finished_summary = Some(format!(
                        "Завершено: {} | Avg {:.1} FPS | 1% Low {:.1} | Max {:.1} ms ({} кадров)",
                        cs.def.title, st.avg_fps, st.one_pct_low_fps, st.max_ms, st.frames
                    ));
                }
            }
            if let Some(pos) = next_cam_pos {
                self.sync_streaming_around(pos);
            }
            if let Some(msg) = finished_summary
                && !self.benchmark_clean_overlays
            {
                self.active_cutscene = None;
                self.last_stream_cam_pos = None;
                self.host.env.scene.clear_free_cam_modules();
                self.dev_scenario_error = false;
                self.dev_scenario_status = msg.clone();
                self.active_screen_notice = Some((msg, 5000.0));
                self.renderer.surface_wetness.snap_next();
                self.renderer.invalidate_env_probe_cache();
            }
        }

        if self.paused || self.ui.freezes_world_with_backdrop() {
            if self.host.env.mp_sync.is_some() {
                self.pump_and_sync_multiplayer(dt_ms);
            }
            // Silence active vehicle/horn/weather loop voices, pause FFB, and keep music advancing.
            // Retail `helicopter.cpp:2079-2080`: F3 status screen loops `emptytankSound` at `1.0`
            // while contraband blinks with an installed scanner.
            let mut frozen_audio = WorldAudioFrameInput::default();
            if !self.paused && self.ui.hud.show_f3_status && self.player_has_illegal_cargo_alarm() {
                frozen_audio.empty_tank_warn_gain = 1.0;
            }
            let vfs = Arc::clone(&self.host.env.vfs);
            self.audio.update(Some(vfs.as_ref()), &frozen_audio);
            self.ffb_state
                .set_paused(&mut self.gamepads, true, self.sim_now_ms.max(0.0) as u64);
            return (0, self.last_render_alpha);
        }

        if self.free_cam.active {
            self.step_free_cam(clamped_dt as f32);
            self.sync_free_cam_streaming();
        } else if !self.has_override_cam()
            && !self.ui.captures_gameplay_input()
            && self.playing_replay.is_none()
        {
            self.poll_gamepad_driving();
        }

        // DevMenu simulation pause (`|| Пауза сим.` / `+1 кадр`, `dev_menu.cpp:3100-3107`)
        // and VTR replay pause/single-step (`MenuRecordHud`).
        let replay_paused = self.playing_replay.as_ref().is_some_and(|pb| pb.paused);
        if self.dev_sim_paused || replay_paused {
            let step_once = if self.dev_sim_paused {
                let s = self.dev_step_once;
                self.dev_step_once = false;
                s
            } else if let Some(pb) = self.playing_replay.as_mut() {
                let s = pb.step_once;
                pb.step_once = false;
                s
            } else {
                false
            };
            if step_once {
                self.in_step_sim = true;
                self.step_one_fixed_frame();
                self.in_step_sim = false;
                self.step_cab_look_yaw(self.config.fixed_dt_secs as f32);
                self.last_render_alpha = 1.0;
                return (1, 1.0);
            }
            self.audio.update(None, &WorldAudioFrameInput::default());
            return (0, self.last_render_alpha);
        }

        let fixed_dt = self.config.fixed_dt_secs.max(1e-4);
        let speed_scale = self
            .playing_replay
            .as_ref()
            .map_or(1.0, |pb| pb.speed_scale.clamp(0.25, 4.0));
        self.sim_accum += clamped_dt * speed_scale;
        let mut steps = 0u32;
        let mut broke_into_freeze = false;
        self.in_step_sim = true;
        while self.sim_accum >= fixed_dt && steps < MAX_SUBSTEPS_PER_FRAME {
            self.step_one_fixed_frame();
            self.sim_accum -= fixed_dt;
            steps += 1;
            if !self.world_loaded
                || self.paused
                || self.pending_load.is_some()
                || self.active_movie.is_some()
                || self.ui.freezes_world_with_backdrop()
            {
                self.sim_accum = 0.0;
                broke_into_freeze = true;
                break;
            }
        }
        self.in_step_sim = false;
        self.step_cab_look_yaw(clamped_dt as f32);
        if steps == MAX_SUBSTEPS_PER_FRAME && self.sim_accum > fixed_dt {
            self.sim_accum = 0.0;
        }
        let alpha = if broke_into_freeze
            || !self.pacing.render_interpolation
            || self.config.lockstep_60hz
        {
            1.0
        } else {
            (self.sim_accum / fixed_dt).clamp(0.0, 1.0) as f32
        };
        self.last_render_alpha = alpha;
        (steps, alpha)
    }

    /// Executes exactly one deterministic fixed-step simulation tick (`self.config.fixed_dt_secs`),
    /// advancing `NativeWorldHost`, clearing 1-frame edge keys, and updating `WorldAudioPresenter`.
    pub fn step_one_fixed_frame(&mut self) {
        if !self.world_loaded {
            return;
        }
        // Live `.tr` replay playback injection or recording capture before `step_frame`.
        let mut replay_edges_to_fire = 0u16;
        if let Some(pb) = self.playing_replay.as_mut() {
            if let Some(frame) = pb.replay.frames.get(pb.cursor).copied() {
                pb.cursor += 1;
                pb.elapsed_ms += self.config.fixed_dt_secs * 1000.0;
                self.host.env.input.clear_keys();
                for act in 0..47 {
                    if (frame.action_bits & (1u64 << act)) != 0
                        && let Some(vk) = self.host.env.input.resolve_vk_for_action(act)
                    {
                        self.host.env.input.set_key(usize::from(vk), true);
                    }
                }
                let has_analog = frame.steer_axis.abs() > 1e-4
                    || frame.gas_axis.abs() > 1e-4
                    || frame.brake_axis.abs() > 1e-4;
                self.host.set_gamepad_analog_enabled(has_analog);
                if has_analog {
                    self.host.env.input.set_analog_axes(
                        frame.steer_axis,
                        frame.gas_axis,
                        frame.brake_axis,
                        frame.split_pedals,
                    );
                } else {
                    self.host.env.input.clear_analog_axes();
                }
                replay_edges_to_fire = frame.edge_bits;
            } else {
                // Reached EOF cleanly: stop playback, unlock analog gate, and pause on final frame.
                self.playing_replay = None;
                self.sync_effective_collision_patches();
                self.host.env.input.clear_keys();
                self.host.env.input.clear_analog_axes();
                self.host.set_gamepad_analog_enabled(false);
                self.paused = true;
                self.host.env.paused = true;
                self.active_screen_notice =
                    Some(("Воспроизведение повтора завершено".to_owned(), 3000.0));
                return;
            }
        } else if let Some(rec) = self.recording_replay.as_mut() {
            let mut action_bits = 0u64;
            for act in 0..47 {
                if self.host.env.input.action_pressed(act) != 0 {
                    action_bits |= 1u64 << act;
                }
            }
            let edge_bits = std::mem::take(&mut self.pending_replay_edges);
            let frame_index = rec.frames.len() as i32;
            rec.frames.push(TrReplayFrame {
                frame_index,
                time_ms: self.sim_now_ms.round() as i32,
                steer_axis: self.host.env.input.steer_axis,
                gas_axis: self.host.env.input.gas_axis,
                brake_axis: self.host.env.input.brake_axis,
                split_pedals: self.host.env.input.split_pedals,
                action_bits,
                edge_bits,
            });
            if rec.frames.len() >= MAX_REPLAY_FRAMES {
                self.finalize_replay_recording();
            }
        } else {
            self.pending_replay_edges = 0;
        }
        if (replay_edges_to_fire & (1 << 0)) != 0 {
            self.toggle_headlights(false);
        }
        if (replay_edges_to_fire & (1 << 1)) != 0 {
            self.toggle_headlights(true);
        }
        if (replay_edges_to_fire & (1 << 2)) != 0 {
            self.toggle_hitch();
        }
        if (replay_edges_to_fire & (1 << 3)) != 0 {
            self.windscreen.toggle_wipers();
        }
        if (replay_edges_to_fire & (1 << 4)) != 0
            && let Some(vk) = self.host.env.input.resolve_vk_for_action(20)
        {
            self.host.env.input.set_key(usize::from(vk), true);
            self.pending_one_frame_vks.push(usize::from(vk));
        }

        let step_ms = self.config.fixed_dt_secs * 1000.0;
        if self.host.env.mp_sync.is_some() {
            self.host
                .pump_multiplayer_incoming(self.mp.transport.as_mut());
            self.sync_multiplayer_session_events(step_ms);
            if !self.world_loaded || self.pending_load.is_some() {
                return;
            }
        }

        // Capture start-of-tick `prev` render poses and open SceneGraph dirty-pose tick right
        // before advancing simulation so `render(alpha)` blends `prev -> live_host_curr` cleanly.
        self.renderer
            .capture_prev_poses(&self.host, self.windscreen.wiper_rot_y());
        self.host.env.scene.graph.begin_sim_tick();

        self.sim_now_ms += step_ms;
        let stepped = self.host.step_frame(self.sim_now_ms);
        self.sim_frame_count += 1;
        if self.host.env.mp_sync.is_some() {
            self.host
                .flush_multiplayer_outgoing(self.mp.transport.as_mut());
            self.sync_multiplayer_session_events(0.0);
        }
        if stepped.is_none() {
            self.renderer.clear_interp_poses();
            self.host.env.scene.graph.snap_dynamic_poses();
        }
        if !self.in_step_sim {
            self.step_cab_look_yaw(self.config.fixed_dt_secs as f32);
        }

        // Refresh cached map polylines immediately when the player discovers a secret road.
        if std::mem::take(&mut self.host.env.ui_events.map_roads_dirty) {
            self.rebuild_map_cache();
        }

        // Retail Cab-view `Home` (`action 24`) / `End` (`action 25`) FOV adjustment (`xpyramid`, `1.2..=2.0`),
        // or Deviation DEV-040 opt-in `unified_zoom` (`1.00..=2.40` accumulated continuously in `f32`
        // and persisted strictly to `openkor.ini`, leaving `TRUCK.INI` and chase dolly untouched).
        if !self.has_override_cam()
            && self.host.world.core.player_view.camera_mode_1400 == 0
            && !self.ui.captures_gameplay_input()
        {
            let zoom_in = self.host.env.input.action_pressed(24) != 0;
            let zoom_out = self.host.env.input.action_pressed(25) != 0;
            if zoom_in != zoom_out {
                let delta = (self.config.fixed_dt_secs as f32) * 0.25;
                if self.renderer.unified_zoom {
                    let next = if zoom_in {
                        self.renderer.zoom_xpyramid - delta
                    } else {
                        self.renderer.zoom_xpyramid + delta
                    }
                    .clamp(1.0, 2.4);
                    if (next - self.renderer.zoom_xpyramid).abs() > 1e-5 {
                        self.renderer.zoom_xpyramid = next;
                        self.ui.options.openkor.set_zoom_xpyramid(next);
                        self.openkor_zoom_dirty = true;
                    }
                } else {
                    let next = if zoom_in {
                        self.ui.options.cab_xpyramid - delta
                    } else {
                        self.ui.options.cab_xpyramid + delta
                    }
                    .clamp(1.2, 2.0);
                    if (next - self.ui.options.cab_xpyramid).abs() > 1e-5 {
                        self.ui.options.cab_xpyramid = next;
                        self.renderer.cab_xpyramid = next;
                        self.cab_fov_dirty = true;
                    }
                }
            }
        }

        // Only consume 1-frame edge keys & touch pulses once `player_frame` actually executed (`queue_tick >= 1`).
        if stepped.is_some() {
            for vk in self.pending_one_frame_vks.drain(..) {
                self.host.env.input.set_key(vk, false);
            }
            self.host.env.input.consume_touch_pulses();
        }

        // Advance retail 3D cabin windshield raindrops & wipers (`Weather_Update` / `Windscreen_Frame`).
        let (car_z, speed_mps) = self
            .host
            .world
            .core
            .player_view
            .validated_player_car(&self.host.world.core.vehicles)
            .map(|pcar| {
                let d = self.host.world.core.vehicles.dash_snapshot(
                    pcar,
                    &self.host.world.core.fleet,
                    &self.host.world.core.cabs,
                );
                let z = self
                    .host
                    .world
                    .core
                    .vehicles
                    .get(pcar)
                    .and_then(|v| self.host.world.core.fleet.get(v.body))
                    .map_or(10.0, |b| b.item.mat500.m[11]);
                (z, Vec3::new(d.vel[0], d.vel[1], d.vel[2]).length() as f32)
            })
            .unwrap_or((10.0, 0.0));
        let wave = self.host.world.core.weather.state.wave_value(0.0) as f32;
        let under_roof = self.host.env.roof_cover_active
            || self
                .host
                .env
                .last_weather
                .as_ref()
                .is_some_and(|w| w.sky.clear_windscreen_rain);
        let in_cab_view =
            !self.has_override_cam() && self.host.world.core.player_view.camera_mode_1400 == 0;
        if self.windscreen.step(
            self.config.fixed_dt_secs,
            wave,
            under_roof,
            car_z,
            speed_mps,
            in_cab_view,
        ) {
            self.audio.trigger_event(WorldAudioEvent::Wipers);
        }

        self.sync_post_step_feedback();

        // Advance active retail `CopterNotice` kind 5/10 card 3000 ms timer and
        // level 9 bottom screen message 4000 ms timer (`g_hel64fe58`, `helicopter.cpp:1437`).
        if let Some((_, ttl)) = self.active_notice_card.as_mut() {
            *ttl -= step_ms;
            if *ttl <= 0.0 {
                self.active_notice_card = None;
            }
        }
        if let Some((_, ttl)) = self.active_screen_notice.as_mut() {
            *ttl -= step_ms;
            if *ttl <= 0.0 {
                self.active_screen_notice = None;
            }
        }

        // Enforce active `dev_menu` continuous background modes (`DevMenu_Tick:3074-3083`).
        if self.dev_god_mode {
            self.host.ui_full_repair(true, 0.0);
        }
        if self.dev_inf_fuel {
            self.host.ui_refuel_player(true, 0.0);
        }
        if self.dev_ignore_police {
            self.host.ui_set_ignore_police(true);
        }
        if self.dev_freeze_time {
            self.host
                .world
                .core
                .weather
                .dev_set_hour(self.dev_locked_hour);
        }
        if self.dev_freeze_weather {
            self.host.ui_set_weather_level(self.dev_locked_weather, -1);
        }

        // Advance in-game `dev_menu` Tab 6 Scenario Runner if active.
        if let Some((name, mut runner)) = self.dev_scenario_runner.take() {
            let mut dummy_menu = HeadlessMenuShell::default();
            runner.tick(&mut self.host, &mut dummy_menu);
            if let Some(last) = runner.stderr_lines.last() {
                self.dev_scenario_status = last.clone();
            }
            if !runner.finished {
                self.dev_scenario_runner = Some((name, runner));
            } else {
                self.dev_scenario_error = runner.exit_code != 0;
                self.dev_scenario_status = format!("Завершён ({name}, rc={})", runner.exit_code);
            }
        }

        // Retail `Game_PlayerMessage` case 17 (`sub % 100 == 0`): crossing a destination
        // warehouse unload bay delivers matching cargo immediately at any speed — run before
        // draining `pending_notices`/`pending_movies` so delivery receipts (`mess4.msk`) and
        // license awards (`mess1/2.msk`, `trw.bne`) present on the very same tick and the
        // empty `WarehouseUnload` panel is never shown.
        if self.ui.screen == UiScreen::InGame
            && self.ui.economy.is_none()
            && self.host.ui_try_auto_unload_warehouse()
        {
            self.audio.trigger_event(WorldAudioEvent::OrderLoaded);
            self.ui.hud.trigger_f3_peek();
        }

        // Drain presentation-only retail UI events (notices, radio commands, end-game).
        let notices = std::mem::take(&mut self.host.env.ui_events.pending_notices);
        for ev in notices {
            match ev {
                UiNoticeCardEvent::DeliveryOrLicense {
                    kind_arg,
                    arg_b,
                    gross_pay,
                    penalty,
                    has_license_flag,
                } => {
                    self.active_notice_card = Some((
                        NoticeCardSnapshot::DeliveryOrLicense {
                            kind_arg,
                            arg_b,
                            gross_pay,
                            penalty,
                            has_license_flag,
                        },
                        3000.0,
                    ));
                    self.audio.trigger_event(WorldAudioEvent::Ovation);
                }
                UiNoticeCardEvent::EventBanner {
                    event_id,
                    value,
                    message,
                    fine_limit,
                    fine_speed,
                } => {
                    if event_id == 13 {
                        self.audio.trigger_event(WorldAudioEvent::OrderTimeout);
                    }
                    self.active_notice_card = Some((
                        NoticeCardSnapshot::EventBanner {
                            event_id,
                            value,
                            message,
                            fine_limit,
                            fine_speed,
                        },
                        3000.0,
                    ));
                }
                UiNoticeCardEvent::RaceNotice {
                    kind,
                    lap,
                    total_laps,
                } => {
                    let msg = format_race_notice(&self.ui.mess, kind, lap, total_laps);
                    if !msg.trim().is_empty() {
                        self.push_pager_message(msg);
                    }
                }
            }
        }
        let radio_cmds = std::mem::take(&mut self.host.env.ui_events.pending_radio_cmds);
        for cmd in radio_cmds {
            match cmd {
                0 => {
                    let m = self.ui.mess.get_utf8(54);
                    if !m.is_empty() {
                        self.push_pager_message(m.to_owned());
                    }
                    self.audio.trigger_event(WorldAudioEvent::PoliceRadio1);
                }
                1 => {
                    let m = self.ui.mess.get_utf8(55);
                    if !m.is_empty() {
                        self.push_pager_message(m.to_owned());
                    }
                    self.audio.trigger_event(WorldAudioEvent::PoliceRadio2);
                }
                4 => {
                    let m = self.ui.mess.get_utf8(73);
                    if !m.is_empty() {
                        self.push_pager_message(m.to_owned());
                    }
                }
                _ => {}
            }
        }
        while self.active_movie.is_none() {
            let Some(kind) = self.host.env.ui_events.pending_movies.pop_front() else {
                break;
            };
            let filename = match kind {
                UiMovieKind::Arrest => "trp.bne",
                UiMovieKind::MafiaCargo => "trml.bne",
                UiMovieKind::MafiaMoney => "trmm.bne",
                UiMovieKind::RaceWin => "trw.bne",
            };
            let _ = self.try_start_movie(filename, MovieMode::InGameClip);
        }
        if self.active_movie.is_none()
            && !matches!(self.ui.economy, Some(EconomyDialog::EndGame { .. }))
            && let Some(end_kind) = self.host.env.ui_events.pending_end_game.take()
        {
            let (mode, movie_opt) = match end_kind {
                UiEndGameKind::Wrecked => (
                    EndGameMode::Wrecked,
                    Some(("trirr.bne", MovieMode::Wrecked)),
                ),
                UiEndGameKind::AiWin => (EndGameMode::AiWin, None),
                UiEndGameKind::PlayerWin => {
                    // Deviation DEV-054: check career victory on ZIL (`ACH_MONOPOLY_ON_ZIL`).
                    self.sync_achievement_suppression();
                    let car_node = self.attached_player_car_type_name();
                    let _ = self.achievements.record_career_won(car_node.as_deref());
                    self.flush_achievements_if_dirty();
                    (
                        EndGameMode::PlayerWin,
                        Some(("trw1.bne", MovieMode::CareerWon)),
                    )
                }
                UiEndGameKind::Bankrupt => (
                    EndGameMode::Bankrupt,
                    Some(("trbn.bne", MovieMode::Bankrupt)),
                ),
            };
            let started = movie_opt.is_some_and(|(file, mm)| self.try_start_movie(file, mm));
            if !started {
                self.open_end_game_dialog(mode);
            }
        }

        // Refresh live retail context panel (`CopterPanel_Draw`) & Arcade station auto-actions.
        if self.ui.screen == UiScreen::InGame && self.ui.economy.is_none() {
            if self.ui.options.sp.arcade {
                let gas = self.host.ui_gas_station_info();
                if gas.in_gas_zone
                    && let Some(cost) = self.host.ui_arcade_auto_refuel()
                {
                    self.audio.trigger_event(WorldAudioEvent::Refuel);
                    let tpl = self.ui.mess.get_utf8(11);
                    if !tpl.is_empty() {
                        self.push_pager_message(tpl.replace("%d", &cost.to_string()));
                    }
                }
                if self
                    .host
                    .ui_active_trigger(UiTriggerKind::ServiceStation)
                    .is_some()
                    && let Some((cost, cleared_used)) = self.host.ui_arcade_auto_repair()
                {
                    self.audio
                        .trigger_event(WorldAudioEvent::Repair { volume: 1.0 });
                    let tpl = self.ui.mess.get_utf8(10);
                    if !tpl.is_empty() {
                        self.push_pager_message(tpl.replace("%d", &cost.to_string()));
                    }
                    if cleared_used {
                        let used_msg = self.ui.mess.get_utf8(119);
                        if !used_msg.is_empty() {
                            self.push_pager_message(used_msg.to_owned());
                        }
                    }
                }
            }
            let ctx = self.host.ui_scan_context_panel();
            self.cached_context_panel = ctx.map(map_context_panel);
        } else {
            self.cached_context_panel = None;
        }

        // Deviation DEV-054: drain presentation-only world achievement signals and poll speedometer.
        self.drain_and_process_achievement_signals();
        self.poll_speedometer_achievement();
    }

    pub(in crate::live_game) fn has_continuous_dev_cheats(&self) -> bool {
        self.dev_god_mode
            || self.dev_inf_fuel
            || self.dev_ignore_police
            || self.dev_freeze_time
            || self.dev_freeze_weather
            || self.ui.dev_menu.reveal_map
            || self.free_cam.active
    }

    pub(in crate::live_game) fn attached_player_car_type_name(&self) -> Option<String> {
        let pcar = self
            .host
            .world
            .core
            .player_view
            .validated_player_car(&self.host.world.core.vehicles)?;
        let car_type = self.host.world.core.vehicles.get(pcar)?.car_type;
        let idx = usize::try_from(car_type).ok()?;
        self.host
            .world
            .core
            .catalog
            .types
            .records
            .get(idx)
            .map(|r| r.type_name.clone())
    }

    pub(in crate::live_game) fn reset_achievements_for_run(&mut self) {
        let _ = self.host.drain_achievement_signals();
        self.achievements
            .reset_run_state(self.has_continuous_dev_cheats());
        self.sync_achievement_suppression();
    }

    pub(in crate::live_game) fn sync_achievement_suppression(&mut self) {
        self.achievements
            .set_suppression(self.is_replay_playing(), self.active_cutscene.is_some());
        if self.has_continuous_dev_cheats() {
            self.achievements.mark_cheat_tainted();
        }
    }

    pub(in crate::live_game) fn poll_steam_bridge(&mut self) {
        if self.steam_bridge.poll_and_sync(&mut self.achievements) {
            let vfs = Arc::clone(&self.host.env.vfs);
            if let Err(err) = self.achievements.flush_if_dirty(vfs.as_ref()) {
                log::warn!("failed to save achievements.ini after steam sync: {err}");
            }
        }
    }

    pub(in crate::live_game) fn flush_achievements_if_dirty(&mut self) {
        let sync_events = self.achievements.drain_sync_events();
        if !sync_events.is_empty() {
            self.steam_bridge.send_events(&sync_events);
        }
        let vfs = Arc::clone(&self.host.env.vfs);
        if let Err(err) = self.achievements.flush_if_dirty(vfs.as_ref()) {
            log::warn!("failed to save achievements.ini: {err}");
        }
    }

    pub(in crate::live_game) fn drain_and_process_achievement_signals(&mut self) {
        use openkor_ai::AiAchievementSignal;
        use openkor_world::native_host::WorldAchievementSignal;
        use openkor_world::vehicle::VehicleKind;

        self.sync_achievement_suppression();
        let signals = self.host.drain_achievement_signals();
        if signals.is_empty() || !self.world_loaded {
            return;
        }
        // Keep feeding trip-fault signals (`CompetitorArrived`, `EventBanner`, `TripAborted`,
        // `OrderLost`, `Delivery`) into `AchievementTracker` even during temporary cutscene
        // suppression; `AchievementTracker` blocks all unlocks and stat mutations while suppressed.
        for sig in signals {
            match sig {
                WorldAchievementSignal::Ai(ai_sig) => match ai_sig {
                    AiAchievementSignal::CargoLoaded {
                        at_start_money,
                        active_orders,
                    } => {
                        let _ = self
                            .achievements
                            .record_cargo_loaded(at_start_money, active_orders);
                    }
                    AiAchievementSignal::CargoDamaged => {
                        self.achievements.record_cargo_damaged();
                    }
                    AiAchievementSignal::OrderLost { is_pentium_iii } => {
                        let _ = self.achievements.record_order_lost(is_pentium_iii);
                    }
                    AiAchievementSignal::CompetitorArrived => {
                        self.achievements.record_competitor_arrived();
                    }
                    AiAchievementSignal::Delivery {
                        earnings,
                        integrity_percent,
                    } => {
                        let _ = self
                            .achievements
                            .record_delivery(earnings, integrity_percent);
                    }
                    AiAchievementSignal::EventBanner { banner_id } => {
                        self.achievements.record_event_banner(banner_id);
                    }
                    AiAchievementSignal::TripAborted => {
                        self.achievements.record_trip_aborted();
                    }
                    AiAchievementSignal::LoadStateChanged { money } => {
                        let _ = self.achievements.record_load_state_changed(money);
                    }
                    AiAchievementSignal::NodePassed {
                        node,
                        dist_to_almazny,
                        active_orders,
                    } => {
                        let _ = self.achievements.record_node_passed(
                            node,
                            dist_to_almazny,
                            active_orders,
                        );
                    }
                    AiAchievementSignal::RaceWon => {
                        let _ = self.achievements.record_race_won();
                    }
                    AiAchievementSignal::MafiaProtectionPaid => {
                        let _ = self.achievements.record_mafia_bribe();
                    }
                },
                WorldAchievementSignal::TankerIgnited { car_id } => {
                    let truck = self
                        .host
                        .world
                        .core
                        .player_view
                        .validated_player_car(&self.host.world.core.vehicles);
                    let hitched = truck
                        .and_then(|t| self.host.world.core.vehicles.get(t))
                        .filter(|v| v.kind == VehicleKind::Tractor)
                        .and_then(|v| v.hitch_partner);
                    let is_player_rig = Some(car_id) == truck || Some(car_id) == hitched;
                    let debug_ctrl_i = self.host.env.input.keys_down[0x11]
                        && self.host.env.input.keys_down[b'I' as usize];
                    if is_player_rig && !debug_ctrl_i {
                        let _ = self.achievements.record_tanker_explosion();
                    }
                }
            }
        }
        self.flush_achievements_if_dirty();
    }

    fn poll_speedometer_achievement(&mut self) {
        if !self.world_loaded || self.achievements.is_suppressed() {
            return;
        }
        if let Some(pcar) = self
            .host
            .world
            .core
            .player_view
            .validated_player_car(&self.host.world.core.vehicles)
        {
            let dash = self.host.world.core.vehicles.dash_snapshot(
                pcar,
                &self.host.world.core.fleet,
                &self.host.world.core.cabs,
            );
            let speed_mps = Vec3::new(dash.vel[0], dash.vel[1], dash.vel[2]).length();
            if !self.achievements.record_speed_mps(speed_mps).is_empty() {
                self.flush_achievements_if_dirty();
            }
        }
    }

    /// Renders the current live world snapshot plus 2D `openkor-ui` layer into `engine` without
    /// mutating simulation state (bit-exact Oracle-invariant).
    pub fn render(&mut self, engine: &mut RenderEngine, alpha: f32) -> Result<usize, RenderError> {
        let (vw, vh) = engine.scene_size();
        if vw > 0 && vh > 0 {
            self.viewport_size = (vw, vh);
        }
        if !self.msaa_synced_from_engine {
            self.sync_msaa_from_engine(engine);
        }
        if let Some(req_msaa) = self.pending_msaa_update.take() {
            engine.set_msaa_samples(req_msaa);
            self.sync_msaa_from_engine(engine);
            if self.was_frozen_backdrop {
                self.needs_scene_grab = true;
            }
        }
        if let Some((auto_scale, req_scale)) = self.pending_render_scale_update.take() {
            if auto_scale {
                engine.set_auto_render_scale(true);
            } else {
                engine.set_render_scale(req_scale);
            }
            if self.was_frozen_backdrop {
                self.needs_scene_grab = true;
            }
        }
        if let Some(req_sq) = self.pending_shadow_quality_update.take() {
            engine.set_shadow_quality(req_sq);
            self.renderer.shadow_quality = req_sq;
            self.renderer.invalidate_shadow_caches();
            if self.was_frozen_backdrop {
                self.needs_scene_grab = true;
            }
        }
        if let Some(req_rq) = self.pending_reflection_quality_update.take() {
            engine.set_reflection_quality(req_rq);
            self.renderer.reflection_quality = req_rq;
            self.renderer.invalidate_env_probe_cache();
            if self.was_frozen_backdrop {
                self.needs_scene_grab = true;
            }
        }
        if let Some((bloom, ao, fxaa)) = self.pending_post_process_update.take() {
            engine.set_bloom_enabled(bloom);
            engine.set_ao_enabled(ao);
            engine.set_fxaa_enabled(fxaa);
            if self.was_frozen_backdrop {
                self.needs_scene_grab = true;
            }
        }
        if let Some(atmos_fog) = self.pending_atmospheric_fog_update.take() {
            if engine.atmospheric_fog_enabled() != atmos_fog {
                self.renderer.invalidate_env_probe_cache();
            }
            engine.set_atmospheric_fog_enabled(atmos_fog);
            self.renderer.atmospheric_fog_enabled = atmos_fog;
            if self.was_frozen_backdrop {
                self.needs_scene_grab = true;
            }
        }
        if let Some(magenta) = self.pending_magenta_clear_mode.take() {
            engine.set_magenta_clear_mode(magenta);
            if self.was_frozen_backdrop {
                self.needs_scene_grab = true;
            }
        }
        if let Some(dbg_mask) = self.pending_render_debug_mask.take() {
            engine.set_render_debug_mask(dbg_mask);
            if self.was_frozen_backdrop {
                self.needs_scene_grab = true;
            }
        } else if let Some(dbg_view) = self.pending_render_debug_view.take() {
            engine.set_render_debug_view(dbg_view);
            if self.was_frozen_backdrop {
                self.needs_scene_grab = true;
            }
        }
        if let Some(bypass) = self.pending_dev_pass_bypass.take() {
            engine.set_dev_pass_bypass(bypass);
            if self.was_frozen_backdrop {
                self.needs_scene_grab = true;
            }
        }
        let render_wall_start = Instant::now();
        for stale_tid in self.stale_movie_textures.drain(..) {
            engine.destroy_texture(stale_tid);
        }
        if let Some(movie) = self.active_movie.as_mut() {
            movie.render(engine)?;
            return Ok(1);
        }
        if self.ui_renderer.is_none() {
            let mut ur = UiRenderer::new(engine)?;
            ur.set_vfs(Arc::clone(&self.host.env.vfs));
            ur.load_retail_assets(engine, self.host.env.vfs.as_ref());
            self.ui_renderer = Some(ur);
        }

        if self.gpu_step_armed
            && vw > 0
            && vh > 0
            && self
                .pending_load
                .as_ref()
                .is_some_and(PendingWorldLoad::is_gpu_stage)
        {
            self.gpu_step_armed = false;
            self.step_pending_gpu_load(engine)?;
        }

        if std::mem::take(&mut self.pending_reload_materials) {
            let vfs = Arc::clone(&self.host.env.vfs);
            let (rules, evicted_pbr) =
                self.renderer
                    .reload_materials_and_pbr(engine, vfs.as_ref(), &self.host);
            if let Some(ur) = self.ui_renderer.as_mut() {
                ur.evict_vfs_pngs(engine);
            }
            let cab_tag = if self.renderer.cabin_3d.has_active_cabin() {
                ", 3D-кабина перезагружена"
            } else if self.renderer.cubemap_cabin.has_active_cabin() {
                ", CubeMap-кабина перезагружена"
            } else {
                ""
            };
            let veh_tag = if !self.host.mod_vehicles.is_empty() {
                ", 3D-транспорт перезагружен"
            } else {
                ""
            };
            let note = format!(
                "Материалы обновлены: правил {rules}, PBR-наборов {evicted_pbr}{cab_tag}{veh_tag}"
            );
            self.active_screen_notice = Some((note.clone(), 3000.0));
            self.last_status_note = Some(note);
            if self.was_frozen_backdrop {
                self.needs_scene_grab = true;
            }
        }
        if let PhotoCapturePhase::RestoreScale { auto_scale, scale } = self.photo_mode.capture_phase
        {
            if auto_scale {
                engine.set_auto_render_scale(true);
            } else {
                engine.set_render_scale(scale);
            }
            self.photo_mode.capture_phase = PhotoCapturePhase::Idle;
        }
        let photo_capture_armed = self.photo_mode.active
            && self.photo_mode.capture_phase == PhotoCapturePhase::ArmedNative;
        let photo_capture_prev_scale = if photo_capture_armed {
            let prev_auto = self.ui.options.openkor.is_auto_render_scale();
            let prev_scale = self.ui.options.openkor.render_scale();
            if prev_auto || prev_scale < 0.999 {
                engine.set_render_scale(1.0);
                Some((prev_auto, prev_scale))
            } else {
                None
            }
        } else {
            None
        };
        if std::mem::take(&mut self.pending_stale_cluster_unload) {
            self.renderer.unload_stale_clusters(engine, &self.host);
        }

        let frozen =
            self.world_loaded && !self.ui.is_front_end() && self.ui.freezes_world_with_backdrop();
        if frozen && !self.was_frozen_backdrop {
            self.needs_scene_grab = true;
        } else if !frozen {
            self.cached_esc_thumbnail = None;
        }
        self.was_frozen_backdrop = frozen;

        let eff_alpha = if self.pacing.render_interpolation && !self.config.lockstep_60hz {
            alpha.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let mut batches = 0usize;
        if self.world_loaded && !self.ui.is_front_end() {
            self.renderer.top_hud = self.ui.options.top_hud;
            self.renderer.want_cluster_stats = !self.benchmark_clean_overlays
                && self.ui.dev_menu.open
                && self.ui.dev_menu.tab == openkor_ui::DevMenuTab::Render;
            self.renderer.want_light_rows = !self.benchmark_clean_overlays
                && (self.ui.dev_menu.open
                    || self.ui.dev_menu.world_lights
                    || self.ui.dev_menu.selected_light_slot.is_some());
            self.renderer.want_vehicle_boxes =
                !self.benchmark_clean_overlays && self.ui.dev_menu.world_boxes;
            if !frozen || self.needs_scene_grab || !engine.has_grabbed_scene() {
                let (override_cam, env_override) = if self.photo_mode.active {
                    (Some(&self.photo_mode.cam), self.photo_mode.env_override())
                } else if let Some(ref cs) = self.active_cutscene {
                    (Some(&cs.cam), Some(cs.env))
                } else if self.free_cam.active {
                    (Some(&self.free_cam), None)
                } else {
                    (None, None)
                };
                batches = self.renderer.render_with_env(
                    engine,
                    &mut self.host,
                    override_cam,
                    env_override,
                    eff_alpha,
                    Some(&mut self.windscreen),
                    self.ui_renderer.as_mut(),
                )?;
                for (phase, start, dur) in self.renderer.last_cpu_phase_spans.drain(..) {
                    self.profiler.record_render_phase(phase, start, dur);
                }
                self.renderer.last_draw_calls = batches as u32;
                engine.resolve_hdr_to_ldr();
                if frozen {
                    engine.snapshot_scene();
                    self.needs_scene_grab = false;
                }
            }
            if frozen && self.ui.screen.is_esc_modal() && self.cached_esc_thumbnail.is_none() {
                // Downsample the frozen 3D scene to 72×54 RGBA8 (~15 KB) and quantize
                // against `LOAD.RES` palette only when entering an ESC modal.
                let mut thumb_rgba = vec![0u8; THUMB_WIDTH * THUMB_HEIGHT * 4];
                if engine
                    .readback_downsampled(
                        ReadbackSource::GrabbedScene,
                        None,
                        &mut thumb_rgba,
                        THUMB_WIDTH as u32,
                        THUMB_HEIGHT as u32,
                        THUMB_WIDTH * 4,
                        ReadbackFormat::Rgba8,
                    )
                    .is_ok()
                    && let Some(ur) = self.ui_renderer.as_ref()
                {
                    self.cached_esc_thumbnail = ur.quantize_rgba_to_load_palette(&thumb_rgba);
                }
            }
        }

        self.renderer.sync_pass_timings(engine);
        let ui_start = Instant::now();
        let snap = self.build_hud_snapshot();
        let dl = self.ui.build_draw_list(vw, vh, &snap);
        if let Some(ur) = self.ui_renderer.as_mut() {
            ur.submit(engine, &dl);
        }
        self.profiler
            .record_render_phase(RenderCpuPhase::Ui, ui_start, ui_start.elapsed());
        self.profiler
            .record_render_total_if_empty(render_wall_start, render_wall_start.elapsed());
        if self.ui.screen.is_loading() {
            self.loading_frame_presented = true;
        }

        // Deviation DEV-029 / DEV-044: `F6` or Photo Mode 100%-native capture saves lossless
        // 24-bit RGB PNG (`screenshots/ddphotoNNNN.png` + `photoSound`).
        let do_screenshot = (std::mem::take(&mut self.pending_screenshot) || photo_capture_armed)
            && vw > 0
            && vh > 0;
        if do_screenshot {
            let mut rgba = vec![0u8; (vw as usize) * (vh as usize) * 4];
            match engine.readback(
                ReadbackSource::Scene,
                None,
                &mut rgba,
                vw,
                vh,
                (vw as usize) * 4,
                ReadbackFormat::Rgba8,
            ) {
                Ok(()) => match openkor_formats::png::encode_rgb_png(vw, vh, &rgba) {
                    Ok(png) => {
                        let vfs = Arc::clone(&self.host.env.vfs);
                        let _ = vfs.create_dir_all("screenshots");
                        let path = next_screenshot_path(vfs.as_ref());
                        match vfs.write(&path, &png) {
                            Ok(()) => {
                                self.audio.trigger_event(WorldAudioEvent::CameraShutter);
                                if photo_capture_armed {
                                    self.photo_mode.last_saved_banner =
                                        Some((format!("Снимок 100%: {path}"), 3.0));
                                } else {
                                    self.active_screen_notice =
                                        Some((format!("Снимок: {path}"), 2000.0));
                                }
                                self.last_status_note = Some(format!("Saved {path}"));
                            }
                            Err(err) => {
                                log::warn!("live_game: screenshot write '{path}' failed: {err}");
                            }
                        }
                    }
                    Err(err) => {
                        log::warn!("live_game: screenshot PNG encode failed: {err}");
                    }
                },
                Err(err) => {
                    log::warn!("live_game: screenshot readback failed: {err}");
                }
            }
        }
        if photo_capture_armed {
            self.photo_mode.capture_phase = match photo_capture_prev_scale {
                Some((auto_scale, scale)) => PhotoCapturePhase::RestoreScale { auto_scale, scale },
                None => PhotoCapturePhase::Idle,
            };
        }
        Ok(batches)
    }

    /// Android / desktop suspend hook: pauses audio, resets FFB, flushes dirty cab FOV,
    /// clears touch state, and detaches GPU surface.
    pub fn on_suspended(&mut self, engine: Option<&mut RenderEngine>) {
        self.gpu_step_armed = false;
        self.flush_cab_fov_if_dirty();
        self.ffb_state
            .reset(&mut self.gamepads, self.sim_now_ms.max(0.0) as u64);
        self.ui.clear_touches();
        self.touch_cam.clear();
        self.left_mouse_down = false;
        self.right_mouse_down = false;
        self.last_mouse = None;
        self.mouse_drag_moved_px = 0.0;
        self.last_mouse_click = None;
        self.host.env.input.clear_touch_driving();
        if let Some(movie) = self.active_movie.as_mut() {
            movie.on_suspend();
        }
        let _ = self.audio.pause();
        if let Some(eng) = engine {
            eng.suspend_surface();
        }
    }

    /// Android / desktop resume hook: resumes audio after GPU surface is recreated/reattached.
    pub fn on_resumed(&mut self) {
        if self.was_frozen_backdrop {
            self.needs_scene_grab = true;
        }
        if let Some(movie) = self.active_movie.as_mut() {
            movie.on_resume();
        }
        let _ = self.audio.resume();
    }

    /// Cleanly shuts down audio voices/music and releases GPU assets if an engine is provided.
    pub fn shutdown(&mut self, engine: Option<&mut RenderEngine>) {
        let _ = self.close_active_movie_raw();
        self.deferred_new_game = None;
        self.flush_achievements_if_dirty();
        self.steam_bridge.shutdown();
        self.flush_cab_fov_if_dirty();
        self.finalize_replay_recording();
        self.ffb_state
            .reset(&mut self.gamepads, self.sim_now_ms.max(0.0) as u64);
        self.audio.shutdown();
        if let Some(eng) = engine {
            for stale_tid in self.stale_movie_textures.drain(..) {
                eng.destroy_texture(stale_tid);
            }
            if let Some(mut ur) = self.ui_renderer.take() {
                ur.clear_gpu_assets(eng);
            }
            self.renderer.clear_gpu_assets(eng);
        }
    }

    fn poll_gamepad_ui_nav(&mut self) {
        let now_ms = self.sim_now_ms.max(0.0) as u64;
        let state_opt = self.gamepads.poll_default(now_ms);
        self.sync_control_devices();
        let Some(state) = state_opt else {
            self.prev_pad_buttons = 0;
            self.prev_pad_pov = -1;
            return;
        };
        let mut mask = 0u32;
        for (i, &b) in state.buttons.iter().take(16).enumerate() {
            if b != 0 {
                mask |= 1u32 << i;
            }
        }
        let rising = mask & !self.prev_pad_buttons;
        self.prev_pad_buttons = mask;

        if let Some(movie) = self.active_movie.as_ref() {
            self.prev_pad_pov = state.pov[0] as i32;
            // Keep driving edge trackers synced so skipping with `Start`/`Select` or holding
            // buttons/D-pad across movie exit never leaks a rising edge into `poll_gamepad_driving`.
            self.prev_drive_pad_buttons = mask;
            self.prev_drive_pad_pov = state.pov[0];
            if movie.should_skip_on_gamepad_rising(rising) {
                self.finish_active_movie();
            }
            return;
        }

        // Capture raw gamepad button when `Controls` is rebinding a non-keyboard device tab.
        if matches!(
            self.ui.screen,
            UiScreen::Controls {
                capturing: Some(_),
                device_idx,
                ..
            } if device_idx > 0
        ) && rising != 0
        {
            let btn = rising.trailing_zeros() as u8;
            if btn < 16 {
                let snap = self.build_hud_snapshot();
                let vfs = Arc::clone(&self.host.env.vfs);
                let (vw, vh) = self.viewport_size;
                let (_, acts) = self.ui.handle_input(
                    &UiInputEvent::GamepadButton(btn),
                    vw,
                    vh,
                    &snap,
                    vfs.as_ref(),
                );
                self.execute_ui_actions(acts);
                return;
            }
        }

        let mut navs = Vec::new();
        let pov = state.pov[0] as i32;
        if pov != self.prev_pad_pov {
            self.prev_pad_pov = pov;
            match pov {
                0 => navs.push(GamepadNav::Up),
                9000 => navs.push(GamepadNav::Right),
                18000 => navs.push(GamepadNav::Down),
                27000 => navs.push(GamepadNav::Left),
                _ => {}
            }
        }
        if (rising & (1 << 0)) != 0 {
            navs.push(GamepadNav::Confirm);
        }
        if (rising & (1 << 1)) != 0 {
            navs.push(GamepadNav::Cancel);
        }
        if (rising & (1 << 4)) != 0 {
            navs.push(GamepadNav::PrevTab);
        }
        if (rising & (1 << 5)) != 0 {
            navs.push(GamepadNav::NextTab);
        }
        if (rising & (1 << 7)) != 0 {
            navs.push(GamepadNav::Menu);
        }
        if navs.is_empty() {
            return;
        }
        let snap = self.build_hud_snapshot();
        let vfs = Arc::clone(&self.host.env.vfs);
        let (vw, vh) = self.viewport_size;
        for nav in navs {
            let (_, acts) =
                self.ui
                    .handle_input(&UiInputEvent::Gamepad(nav), vw, vh, &snap, vfs.as_ref());
            self.execute_ui_actions(acts);
        }
    }

    /// Builds a concise telemetry summary string suitable for desktop window titles.
    #[must_use]
    pub fn status_title(&self, fps: f32, batches: usize) -> String {
        let (speed_kmh, gear, rpm) = self
            .host
            .world
            .core
            .player_view
            .validated_player_car(&self.host.world.core.vehicles)
            .and_then(|c| self.host.world.vehicle_sound_snapshot(c))
            .map_or((0.0, 0, 0.0), |s| {
                (s.speed_20960.abs() * 3.6, s.gear_20996, s.rpm_20968)
            });
        let cam_label = if self.photo_mode.active {
            "Photo"
        } else if self.active_cutscene.is_some() {
            "Cutscene"
        } else if self.free_cam.active {
            "FreeCam"
        } else if self.host.world.core.player_view.camera_mode_1400 == 0 {
            "Cab"
        } else {
            "Chase"
        };
        let note = self
            .last_status_note
            .as_deref()
            .map(|s| format!(" | {s}"))
            .unwrap_or_default();
        format!(
            "OpenKOR | mod={} | {:.0} km/h | G={} | RPM={:.0} | cam={} | {:02.0}h | batches={} | {:.0} FPS{}",
            self.host.env.scene.camera_module,
            speed_kmh,
            gear,
            rpm,
            cam_label,
            self.host.world.core.weather.active_hour(),
            batches,
            fps,
            note,
        )
    }

    fn key_held(&self, code: KeyCode) -> bool {
        self.held_keys.contains(&(code as u32))
    }

    /// Streams presentation-only map modules around `self.free_cam.pos` using the global
    /// `AiWorld` road-node module map so Free Cam can explore the entire world without
    /// altering simulation-owned `map_clusters` or vehicle state.
    pub fn sync_free_cam_streaming(&mut self) {
        let cam = self.free_cam.pos;
        self.sync_streaming_around(cam);
    }

    /// Streams presentation-only map modules around an arbitrary camera world position
    /// (shared by Free Cam, `F7` Photo Mode, and built-in showcase cutscenes).
    /// Skips re-scanning the global road graph while the camera stays within 25 m of the last sync.
    pub(in crate::live_game) fn sync_streaming_around(&mut self, cam: Vec3) {
        const STREAM_RADIUS: f64 = 2400.0;
        const MAX_FREE_CAM_MODULES: usize = 6;
        const RESYNC_DIST_SQ: f32 = 25.0 * 25.0;
        if let Some(prev) = self.last_stream_cam_pos {
            let d = cam - prev;
            if d.x * d.x + d.y * d.y + d.z * d.z < RESYNC_DIST_SQ {
                return;
            }
        }
        self.last_stream_cam_pos = Some(cam);
        let (cx, cy, cz) = (f64::from(cam.x), f64::from(cam.y), f64::from(cam.z));
        let mut best_by_mod: BTreeMap<String, f64> = BTreeMap::new();
        for node in &self.host.world.ai.road_net.nodes {
            let Some(ref mod_name) = node.module_name else {
                continue;
            };
            let dx = node.pos.x - cx;
            let dy = node.pos.y - cy;
            let dz = node.pos.z - cz;
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            let key = mod_name.to_ascii_lowercase();
            best_by_mod
                .entry(key)
                .and_modify(|d| {
                    if dist < *d {
                        *d = dist;
                    }
                })
                .or_insert(dist);
        }
        let mut ranked: Vec<(f64, String)> = best_by_mod
            .into_iter()
            .map(|(name, dist)| (dist, name))
            .collect();
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut desired: Vec<String> = Vec::with_capacity(MAX_FREE_CAM_MODULES);
        for (idx, (dist, name)) in ranked.into_iter().enumerate() {
            if idx == 0 || (dist <= STREAM_RADIUS && desired.len() < MAX_FREE_CAM_MODULES) {
                desired.push(name);
            } else if desired.len() >= MAX_FREE_CAM_MODULES {
                break;
            }
        }
        let vfs = Arc::clone(&self.host.env.vfs);
        self.host
            .env
            .scene
            .sync_free_cam_modules(vfs.as_ref(), &desired);
    }

    /// Returns the player vehicle's current world matrix when spawned.
    fn player_truck_world_mat(&self) -> Option<Mat3x4> {
        let pcar = self
            .host
            .world
            .core
            .player_view
            .validated_player_car(&self.host.world.core.vehicles)?;
        let v = self.host.world.core.vehicles.get(pcar)?;
        let b = self.host.world.core.fleet.get(v.body)?;
        Some(b.item.mat692.mul_mat(&b.item.mat500))
    }

    /// Returns the player vehicle's current world position (falling back to camera position).
    pub(in crate::live_game) fn player_truck_world_pos(&self) -> Vec3 {
        self.player_truck_world_mat()
            .map(|m| Vec3::new(m.m[9], m.m[10], m.m[11]))
            .unwrap_or_else(|| {
                let m = self.host.env.scene.camera_matrix;
                Vec3::new(m.m[9], m.m[10], m.m[11])
            })
    }

    /// Toggles interactive `F7` Photo Mode (Deviation DEV-044).
    pub fn toggle_photo_mode(&mut self) {
        if self.photo_mode.active {
            self.exit_photo_mode();
        } else if self.world_loaded && !self.ui.is_front_end() {
            let from_cab = self.active_override_cam().is_none()
                && self.host.world.core.player_view.camera_mode_1400 == 0;
            let cam_world = if let Some(fc) = self.active_override_cam() {
                fc.view_matrix().inverse()
            } else {
                self.renderer
                    .resolve_live_camera_world(&self.host, self.last_render_alpha)
            };
            self.stop_active_cutscene();
            self.free_cam.active = false;
            self.ui.dev_menu.open = false;
            let cur_hour = self.host.world.core.weather.active_hour();
            let cur_weather = self.host.world.core.weather.state.wave_value(0.0) as f32;
            let was_paused = self.paused;
            self.photo_mode
                .enter(&cam_world, cur_hour, cur_weather, was_paused);
            // When entering Photo Mode from inside the 3D cab, spawning at the driver's eye would
            // trap the camera inside the hollow back-face-culled exterior cab mesh (`near_z = 1.0`).
            // Frame the truck cleanly from an exterior rear-3/4 vantage so the full cab is visible.
            if from_cab && let Some(tw) = self.player_truck_world_mat() {
                let truck_pos = Vec3::new(tw.m[9], tw.m[10], tw.m[11]);
                let right = Vec3::new(tw.m[0], tw.m[1], tw.m[2]);
                let fwd = Vec3::new(tw.m[3], tw.m[4], tw.m[5]);
                let target = truck_pos + Vec3::new(0.0, 0.0, 2.0);
                let (back, side, height) = if self.host.env.roof_cover_active {
                    (6.0, 3.0, 2.4)
                } else {
                    (7.5, 4.2, 3.4)
                };
                let ext_pos = truck_pos - fwd * back + right * side + Vec3::new(0.0, 0.0, height);
                self.photo_mode.cam.look_at(ext_pos, target);
            }
            self.clear_held_driving_inputs();
            if self.host.env.mp_sync.is_none() {
                self.paused = true;
                self.host.env.paused = true;
            }
            self.last_stream_cam_pos = None;
            let pos = self.photo_mode.cam.pos;
            self.sync_streaming_around(pos);
        }
    }

    /// Exits `F7` Photo Mode cleanly, restoring pause state, streaming modules, and render scale.
    pub fn exit_photo_mode(&mut self) {
        if !self.photo_mode.active {
            return;
        }
        let restore_paused = self.photo_mode.exit();
        self.clear_held_driving_inputs();
        if self.host.env.mp_sync.is_none() {
            self.paused = restore_paused;
            self.host.env.paused = restore_paused;
        }
        if let PhotoCapturePhase::RestoreScale { auto_scale, scale } = self.photo_mode.capture_phase
        {
            self.pending_render_scale_update = Some((auto_scale, scale));
        }
        self.photo_mode.capture_phase = PhotoCapturePhase::Idle;
        self.last_stream_cam_pos = None;
        self.host.env.scene.clear_free_cam_modules();
        self.renderer.surface_wetness.snap_next();
        self.renderer.invalidate_env_probe_cache();
        self.renderer.invalidate_shadow_caches();
    }

    /// Stops any running built-in showcase cutscene and restores live camera & streaming.
    pub fn stop_active_cutscene(&mut self) {
        if self.active_cutscene.take().is_some() {
            self.last_stream_cam_pos = None;
            self.host.env.scene.clear_free_cam_modules();
            self.renderer.surface_wetness.snap_next();
            self.renderer.invalidate_env_probe_cache();
            self.renderer.invalidate_shadow_caches();
        }
    }

    fn push_pager_message(&mut self, msg: String) {
        let single_line: String = msg.split_whitespace().collect::<Vec<_>>().join(" ");
        if single_line.is_empty() {
            return;
        }
        if self.recent_hud_messages.len() >= 16 {
            self.recent_hud_messages.pop_front();
        }
        self.recent_hud_messages.push_back(single_line.clone());
        if self.pager_queue.len() < 4 {
            self.pager_queue.push_back(single_line);
        }
    }

    fn clear_radio_pager(&mut self) {
        self.recent_hud_messages.clear();
        self.pager_queue.clear();
        self.pager_state = RadioPagerState {
            current_text: String::new(),
            scroll_chars: 1,
            visible: false,
        };
        self.pager_tick_accum = 0.0;
    }

    /// Advances retail `Radio_Update` (`src/truck/helicopter.cpp:4123-4163`) scroll counter
    /// strictly inside presentation state (never mutating `NativeWorldHost`).
    pub(in crate::live_game) fn tick_radio_pager(&mut self, dt_secs: f64) {
        if self.pager_state.scroll_chars <= 1 {
            if let Some(next) = self.pager_queue.pop_front() {
                self.pager_state.current_text = next;
                self.pager_state.scroll_chars = 2;
                self.pager_state.visible = true;
                self.pager_tick_accum = 0.0;
                // Retail `Radio_Update` (`helicopter.cpp:4140-4150`): play `pagerSound` on dequeue.
                self.audio.trigger_event(WorldAudioEvent::PagerMessage);
            }
            return;
        }
        // Retail `g_rm64b938 = 50ms` step (`20 chars/sec`) -> jumps to `1000` past string end,
        // clears at `1100` (~5s dwell).
        self.pager_tick_accum += dt_secs.max(0.0);
        let step_secs = 0.05;
        while self.pager_tick_accum >= step_secs {
            self.pager_tick_accum -= step_secs;
            let char_len = self.pager_state.current_text.chars().count();
            if self.pager_state.scroll_chars < 1000 && self.pager_state.scroll_chars > char_len + 1
            {
                self.pager_state.scroll_chars = 1000;
            } else {
                self.pager_state.scroll_chars += 1;
            }
            if self.pager_state.scroll_chars > 1100 {
                self.pager_state.scroll_chars = 1;
                self.pager_state.current_text.clear();
                self.pager_state.visible = false;
                break;
            }
        }
    }

    fn step_free_cam(&mut self, dt: f32) {
        let base = self.free_cam.speed.clamp(5.0, 400.0);
        let speed = if self.key_held(KeyCode::LShift) || self.key_held(KeyCode::RShift) {
            (base * 3.0).min(400.0)
        } else if self.key_held(KeyCode::LCtrl) || self.key_held(KeyCode::RCtrl) {
            (base * 0.25).max(5.0)
        } else {
            base
        };
        let rot =
            Mat3x4::rotation_x(self.free_cam.pitch).mul_mat(&Mat3x4::rotation_z(self.free_cam.yaw));
        let right = Vec3::new(rot.m[0], rot.m[1], rot.m[2]);
        let fwd = Vec3::new(rot.m[3], rot.m[4], rot.m[5]);
        let mut delta = Vec3::ZERO;
        if self.key_held(KeyCode::W) || self.key_held(KeyCode::ArrowUp) {
            delta += fwd;
        }
        if self.key_held(KeyCode::S) || self.key_held(KeyCode::ArrowDown) {
            delta -= fwd;
        }
        if self.key_held(KeyCode::D) || self.key_held(KeyCode::ArrowRight) {
            delta += right;
        }
        if self.key_held(KeyCode::A) || self.key_held(KeyCode::ArrowLeft) {
            delta -= right;
        }
        if self.key_held(KeyCode::E) {
            delta.z += 1.0;
        }
        if self.key_held(KeyCode::Q) {
            delta.z -= 1.0;
        }
        let len = delta.length() as f32;
        if len > 1e-4 {
            self.free_cam.pos += delta * (speed * dt / len);
        }
    }

    pub(in crate::live_game) fn poll_gamepad_driving(&mut self) {
        let now_ms = self.sim_now_ms.max(0.0) as u64;
        let was_open = self.gamepads.is_open();
        let Some(mut state) = self.gamepads.poll_default(now_ms) else {
            if self.gamepad_analog_active {
                self.gamepad_analog_active = false;
                let saved_touch_steer = if self.touch_analog_steer_active {
                    Some(self.host.env.input.steer_axis)
                } else {
                    None
                };
                self.host.env.input.clear_analog_axes();
                self.host.set_gamepad_analog_enabled(false);
                if let Some(steer) = saved_touch_steer {
                    self.host.set_touch_analog_steer_enabled(true);
                    self.host.env.input.set_touch_steer_axis(steer);
                }
            }
            self.ffb_state.slots = [0; 6];
            self.ffb_state.paused = false;
            self.prev_drive_pad_buttons = 0;
            self.prev_drive_pad_pov = POV_CENTERED;
            return;
        };
        if !was_open && self.gamepads.is_open() {
            // `GamepadManager::open` resets deadzones & FFB mixer; re-apply saved deadzone,
            // re-poll so frame 0 uses it, and clear stale slot IDs for reallocation.
            let dz_10000 = i32::from(self.ui.options.deadzone_pct.clamp(0, 40)) * 100;
            for axis in 0..8 {
                self.gamepads.set_deadzone(axis, dz_10000);
            }
            self.ffb_state.slots = [0; 6];
            self.ffb_state.paused = false;
            if let Some(refreshed) = self.gamepads.poll(now_ms) {
                state = refreshed;
            }
        }

        let prof = &self.controller_profile;
        let mut steer = (state.axis[prof.steer_axis.min(7)] as f32) / 1000.0;
        if prof.invert_steer {
            steer = -steer;
        }
        let raw_brake = (state.axis[prof.brake_axis.min(7)] as f32).clamp(0.0, 1000.0) / 1000.0;
        let raw_gas = (state.axis[prof.gas_axis.min(7)] as f32).clamp(0.0, 1000.0) / 1000.0;
        let brake = if prof.invert_brake {
            1.0 - raw_brake
        } else {
            raw_brake
        };
        let gas = if prof.invert_gas {
            1.0 - raw_gas
        } else {
            raw_gas
        };

        let split = self.ui.options.split_pedals;
        let (out_gas, out_brake, pedal_active) = if split {
            (gas, brake, gas > 0.02 || brake > 0.02)
        } else {
            let combined = gas - brake;
            (combined, 0.0, combined.abs() > 0.02)
        };

        let active_now = steer.abs() > 0.02 || pedal_active;
        if active_now && !self.gamepad_analog_active {
            self.gamepad_analog_active = true;
            self.host.set_gamepad_analog_enabled(true);
        }
        if self.gamepad_analog_active {
            self.host
                .env
                .input
                .set_analog_axes(steer, out_gas, out_brake, split);
        }

        // Dispatch mapped gamepad/wheel driving buttons (`ControllerProfile::button_actions`).
        let mut btn_mask = 0u32;
        for (b, &btn) in state.buttons.iter().enumerate().take(16) {
            if btn != 0 {
                btn_mask |= 1u32 << b;
            }
        }
        let rising = btn_mask & !self.prev_drive_pad_buttons;
        let falling = !btn_mask & self.prev_drive_pad_buttons;
        self.prev_drive_pad_buttons = btn_mask;

        for b in 0..16 {
            let act = self.controller_profile.button_actions[b];
            if !(0..47).contains(&act) {
                continue;
            }
            let act_u = act as usize;
            let bit = 1u32 << b;
            if (rising & bit) != 0 {
                match act_u {
                    23 => self.toggle_headlights(false),
                    40 => self.toggle_hitch(),
                    38 => {
                        self.windscreen.toggle_wipers();
                        if let Some(vk) = self.host.env.input.resolve_vk_for_action(38) {
                            self.host.env.input.set_key(usize::from(vk), true);
                            self.pending_one_frame_vks.push(usize::from(vk));
                        }
                    }
                    20 => {
                        if let Some(vk) = self.host.env.input.resolve_vk_for_action(20) {
                            self.host.env.input.set_key(usize::from(vk), true);
                            self.pending_one_frame_vks.push(usize::from(vk));
                        }
                    }
                    41 => {
                        self.check_ignition_out_of_fuel_prompt();
                        if let Some(vk) = self.host.env.input.resolve_vk_for_action(41) {
                            self.host.env.input.set_key(usize::from(vk), true);
                            self.pending_one_frame_vks.push(usize::from(vk));
                        }
                    }
                    35 => self.ui.hud.cycle_map(),
                    _ => {
                        if let Some(vk) = self.host.env.input.resolve_vk_for_action(act_u) {
                            self.host.env.input.set_key(usize::from(vk), true);
                        }
                    }
                }
            } else if (falling & bit) != 0
                && !matches!(act_u, 20 | 23 | 35 | 38 | 40 | 41)
                && let Some(vk) = self.host.env.input.resolve_vk_for_action(act_u)
            {
                self.host.env.input.set_key(usize::from(vk), false);
            }
        }

        // D-pad driving shortcuts: Left (`27000`) = Look Left (`action 27`), Right (`9000`) = Look Right (`action 26`),
        // Up (`0`) = Wipers, Down (`18000`) = Hitch (`player_view.rs:1705-1706`).
        let pov = state.pov[0];
        if pov != self.prev_drive_pad_pov {
            let prev = self.prev_drive_pad_pov;
            self.prev_drive_pad_pov = pov;
            if let Some(vk_l) = self.host.env.input.resolve_vk_for_action(27) {
                self.host
                    .env
                    .input
                    .set_key(usize::from(vk_l), pov == 27_000);
            }
            if let Some(vk_r) = self.host.env.input.resolve_vk_for_action(26) {
                self.host.env.input.set_key(usize::from(vk_r), pov == 9_000);
            }
            if pov == 0 && prev != 0 {
                self.windscreen.toggle_wipers();
            } else if pov == 18_000 && prev != 18_000 {
                self.toggle_hitch();
            }
        }
    }

    /// Runs post-step force feedback before audio sync so `dief_Bounce` reads fresh `hit_slots`
    /// before `sync_audio_after_step()` consumes and clears `hit_slots[i].active`.
    pub(in crate::live_game) fn sync_post_step_feedback(&mut self) {
        self.update_retail_ffb();
        self.sync_audio_after_step();
    }

    /// Updates all 6 retail DirectInput Force Feedback channels (`vehicle.cpp:3434-3692`):
    /// `offRoad`, `Center`, `Resist`, `Driftage`, `SteerDamage`, and `Bounce` scaled by `ffb_force`.
    fn update_retail_ffb(&mut self) {
        let now_ms = self.sim_now_ms.max(0.0) as u64;
        let force_scale =
            (f32::from(self.ui.options.ffb_force.clamp(0, 100)) / 100.0).clamp(0.0, 1.0);
        if force_scale <= 0.001 || !self.world_loaded || self.ui.is_front_end() {
            self.ffb_state.set_paused(&mut self.gamepads, true, now_ms);
            return;
        }
        let Some(pcar) = self
            .host
            .world
            .core
            .player_view
            .validated_player_car(&self.host.world.core.vehicles)
        else {
            self.ffb_state.set_paused(&mut self.gamepads, true, now_ms);
            return;
        };
        if !self.ffb_state.ensure_slots(&mut self.gamepads) {
            return;
        }

        let Some(v) = self.host.world.core.vehicles.get(pcar) else {
            return;
        };
        let Some(cab_id) = v.cab else {
            return;
        };
        let Some(cab) = self.host.world.core.cabs.get(cab_id) else {
            return;
        };
        let front_grounded = cab.wheels.wheels.iter().take(2).any(|w| w.touching != 0);
        if !front_grounded {
            self.ffb_state.set_paused(&mut self.gamepads, true, now_ms);
            return;
        }
        self.ffb_state.set_paused(&mut self.gamepads, false, now_ms);

        let speed_mps = self.host.ui_player_speed_mps().abs();
        let offroad_surface = cab.wheels.wheels.iter().take(4).any(|w| {
            w.touching != 0
                && w.query
                    .material
                    .is_some_and(|m| matches!(m.kind1, 2 | 3 | 4 | 6))
        });

        // 0: `dief_offRoad` (Periodic rumble proportional to speed on rough/off-road surfaces)
        let offroad_mag = if offroad_surface && speed_mps > 2.0 {
            ((speed_mps / 28.0).clamp(0.0, 1.0) * 6500.0 * force_scale) as i32
        } else {
            0
        };
        if offroad_mag > 0 {
            let period_us =
                (140_000.0 / (1.0 + speed_mps * 0.12)).clamp(25_000.0, 140_000.0) as u32;
            self.gamepads.ffb_set_periodic(
                self.ffb_state.slots[0],
                offroad_mag,
                0,
                period_us,
                now_ms,
            );
        } else {
            self.gamepads
                .ffb_stop_effect(self.ffb_state.slots[0], now_ms);
        }

        // 1: `dief_Center` (Condition spring centering force scaling with forward speed)
        let center_gain = ((speed_mps / 35.0).clamp(0.0, 1.0) * 8000.0 * force_scale) as i32;
        self.gamepads.ffb_set_condition(
            self.ffb_state.slots[1],
            center_gain,
            (center_gain / 2).clamp(0, 10_000),
            now_ms,
        );

        // 2: `dief_Resist` (Damper steering resistance)
        let resist_gain =
            ((1.0 - (speed_mps / 40.0).clamp(0.0, 0.7)) * 6000.0 * force_scale) as i32;
        self.gamepads
            .ffb_set_gain(self.ffb_state.slots[2], resist_gain, now_ms);

        // 3: `dief_Driftage` (Constant lateral slip pull)
        let slip_lat = cab.pose.mean_slip_front_6696.abs();
        let drift_mag = if slip_lat > 1.5 && speed_mps > 4.0 {
            ((slip_lat / 10.0).clamp(0.0, 1.0) * 7500.0 * force_scale) as i32
        } else {
            0
        };
        if drift_mag > 0 {
            self.gamepads
                .ffb_set_magnitude(self.ffb_state.slots[3], drift_mag, now_ms);
        } else {
            self.gamepads
                .ffb_stop_effect(self.ffb_state.slots[3], now_ms);
        }

        // 4: `dief_SteerDamage` (Constant pull from steering wear `cab_steer_wear_15512`)
        let steer_wear_damaged = self
            .host
            .world
            .vehicle_sound_snapshot(pcar)
            .is_some_and(|s| s.cab_steer_wear_15512 != 0);
        let damage_pull = if steer_wear_damaged {
            ((speed_mps / 25.0).clamp(0.0, 1.0) * 5500.0 * force_scale) as i32
        } else {
            0
        };
        if damage_pull > 150 {
            self.gamepads
                .ffb_set_magnitude(self.ffb_state.slots[4], damage_pull, now_ms);
        } else {
            self.gamepads
                .ffb_stop_effect(self.ffb_state.slots[4], now_ms);
        }

        // 5: `dief_Bounce` (Timed one-shot periodic impulse on fresh collision `hit_slots`).
        // `sync_audio_after_step()` clears `hit_slots[i].active = 0` right after this call,
        // so `active != 0` is already the exact per-tick fresh-collision signal (`stamp` is
        // never written by `openkor-world` physics).
        let max_fresh_hit = v
            .hit_slots
            .iter()
            .filter(|h| h.active != 0 && h.strength > 0.15)
            .map(|h| h.strength)
            .fold(0.0f32, f32::max);
        if max_fresh_hit > 0.15 {
            let bounce_mag = (max_fresh_hit.clamp(0.0, 1.0) * 9500.0 * force_scale) as i32;
            self.gamepads.ffb_restart_periodic(
                self.ffb_state.slots[5],
                bounce_mag,
                120_000,
                now_ms,
            );
        }
    }
}

pub(super) fn translate_app_event_to_ui(event: &AppEvent) -> Option<UiInputEvent> {
    match event {
        AppEvent::Key {
            code,
            vk,
            modifiers,
            pressed,
            ..
        } => {
            let vk_u8 = if (1..256).contains(vk) { *vk as u8 } else { 0 };
            let key = match code {
                KeyCode::ArrowUp => UiKey::Up,
                KeyCode::ArrowDown => UiKey::Down,
                KeyCode::ArrowLeft => UiKey::Left,
                KeyCode::ArrowRight => UiKey::Right,
                KeyCode::Enter | KeyCode::NumpadEnter => UiKey::Enter,
                KeyCode::Escape => UiKey::Escape,
                KeyCode::Tab => UiKey::Tab,
                KeyCode::Backspace => UiKey::Backspace,
                KeyCode::Delete => UiKey::Delete,
                KeyCode::Space => UiKey::Space,
                KeyCode::PageUp => UiKey::PageUp,
                KeyCode::PageDown => UiKey::PageDown,
                KeyCode::Home => UiKey::Home,
                KeyCode::End => UiKey::End,
                KeyCode::F1 => UiKey::F1,
                KeyCode::F2 => UiKey::F2,
                KeyCode::F3 => UiKey::F3,
                KeyCode::F4 => UiKey::F4,
                KeyCode::F5 => UiKey::F5,
                KeyCode::F6 => UiKey::F6,
                KeyCode::F7 => UiKey::F7,
                KeyCode::F8 => UiKey::F8,
                KeyCode::F9 => UiKey::F9,
                KeyCode::F10 => UiKey::F10,
                KeyCode::F11 => UiKey::F11,
                KeyCode::Grave => UiKey::Grave,
                KeyCode::NumpadAdd => UiKey::NumAdd,
                KeyCode::NumpadSubtract => UiKey::NumSub,
                KeyCode::Digit1 => UiKey::Char('1'),
                KeyCode::Digit2 => UiKey::Char('2'),
                KeyCode::Digit3 => UiKey::Char('3'),
                KeyCode::Digit4 => UiKey::Char('4'),
                KeyCode::Digit5 => UiKey::Char('5'),
                KeyCode::Digit6 => UiKey::Char('6'),
                KeyCode::M => UiKey::Char('m'),
                KeyCode::T => UiKey::Char('t'),
                _ if vk_u8 != 0 => UiKey::Other,
                _ => return None,
            };
            Some(UiInputEvent::Key {
                key,
                vk: vk_u8,
                pressed: *pressed,
                shift: modifiers.shift,
                ctrl: modifiers.ctrl,
            })
        }
        AppEvent::TextInput(s) => Some(UiInputEvent::TextInput(s.clone())),
        AppEvent::MouseMove { x, y } => Some(UiInputEvent::PointerMove { x: *x, y: *y }),
        AppEvent::MouseButton {
            button,
            pressed,
            x,
            y,
        } => {
            let btn = match button {
                MouseButton::Left => UiMouseButton::Left,
                MouseButton::Right => UiMouseButton::Right,
                MouseButton::Middle => UiMouseButton::Middle,
            };
            Some(UiInputEvent::PointerButton {
                button: btn,
                pressed: *pressed,
                x: *x,
                y: *y,
            })
        }
        AppEvent::MouseWheel { delta_y, .. } => Some(UiInputEvent::Wheel { delta_y: *delta_y }),
        AppEvent::TrackpadPan { dy, .. } if dy.abs() > 1e-4 => Some(UiInputEvent::Wheel {
            delta_y: *dy / 40.0,
        }),
        _ => None,
    }
}

/// Multiplayer session & transport runtime owned by [`LiveGameSession`].
/// Tears down the ENet UDP transport cleanly on `Drop`.
pub(in crate::live_game) struct MpLiveRuntime {
    pub(in crate::live_game) transport: Box<dyn SessionTransport>,
    pub(in crate::live_game) session: NetSession,
    pub(in crate::live_game) lobby_now_ms: f64,
    pub(in crate::live_game) connect_elapsed_ms: f64,
    pub(in crate::live_game) endgame_elapsed_ms: f64,
    pub(in crate::live_game) host_options: Option<MultiplayerStartOptions>,
    pub(in crate::live_game) join_vehicle: (usize, usize),
    pub(in crate::live_game) last_start_cfg: Option<MultiplayerStartConfig>,
}

impl Default for MpLiveRuntime {
    fn default() -> Self {
        Self {
            transport: Box::new(NetTransport::new()),
            session: NetSession::new(),
            lobby_now_ms: 0.0,
            connect_elapsed_ms: 0.0,
            endgame_elapsed_ms: 0.0,
            host_options: None,
            join_vehicle: (0, 0),
            last_start_cfg: None,
        }
    }
}

impl Drop for MpLiveRuntime {
    fn drop(&mut self) {
        self.session.destroy(self.transport.as_mut());
    }
}

pub(in crate::live_game) const fn map_ui_shadow_quality(
    q: openkor_ui::ShadowQuality,
) -> openkor_render::ShadowQuality {
    match q {
        openkor_ui::ShadowQuality::Off => openkor_render::ShadowQuality::Off,
        openkor_ui::ShadowQuality::Low => openkor_render::ShadowQuality::Low,
        openkor_ui::ShadowQuality::Medium => openkor_render::ShadowQuality::Medium,
        openkor_ui::ShadowQuality::High => openkor_render::ShadowQuality::High,
        openkor_ui::ShadowQuality::Ultra => openkor_render::ShadowQuality::Ultra,
    }
}

pub(in crate::live_game) const fn map_ui_reflection_quality(
    q: openkor_ui::ReflectionQuality,
) -> openkor_render::ReflectionQuality {
    match q {
        openkor_ui::ReflectionQuality::Off => openkor_render::ReflectionQuality::Off,
        openkor_ui::ReflectionQuality::Low => openkor_render::ReflectionQuality::Low,
        openkor_ui::ReflectionQuality::Medium => openkor_render::ReflectionQuality::Medium,
        openkor_ui::ReflectionQuality::High => openkor_render::ReflectionQuality::High,
        openkor_ui::ReflectionQuality::Ultra => openkor_render::ReflectionQuality::Ultra,
    }
}

pub(in crate::live_game) const MP_CONNECT_TIMEOUT_MS: f64 = 10_000.0;
pub(in crate::live_game) const MP_ENDGAME_AUTO_RESTART_MS: f64 = 20_000.0;
