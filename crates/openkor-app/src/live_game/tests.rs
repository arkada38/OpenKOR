use crate::event::{AppEvent, AppTouchPhase, KeyCode, MouseButton, TouchEvent};
use crate::gamepad::{GamepadManager, POV_CENTERED};
use openkor_audio::{DEFAULT_SAMPLE_RATE, WorldAudioPresenter};
use openkor_formats::cfbf::OpenMode;
use openkor_formats::ini::IniDocument;
use openkor_formats::wire::truck::{KeyBindings376, NamedStreamHdr256};
use openkor_math::{Mat3x4, Vec3};
use openkor_net::records::{END_GAME_PHASE_EXIT_TO_MENU, END_GAME_PHASE_HOST_LEFT};
use openkor_net::session::SessionRole;
use openkor_net::transport::SessionTransport;
use openkor_render::{
    CabDashboardParts, ChasePanelParts, ReadbackFormat, ReadbackSource, RenderEngine,
    TerrainRenderer, TextureId, VehicleCarParts, VehicleVisuals, Vertex3D, WeatherLiveParams,
    WeatherVisuals, build_perspective_proj, rgb_to_hsl_mod,
};
use openkor_scene::{
    ClusterId, NodeId, PortalViewState, SceneLightType, ScopedLightInstance, VisibilityCamera,
    build_d3d_camera_matrices, collect_visible, compile_scene_light,
};
use openkor_ui::{
    CbTargetSnapshot, CbVehicleOrderSnapshot, ContextPanelSnapshot, EconomyDialog, EndGameMode,
    ExchangeDriverRow, ExchangeScreenSnapshot, GasStationSnapshot, MpPopupKind,
    MultiplayerStartOptions, RadioPagerState, ReplayCommand, SinglePlayerStartOptions, UiAction,
    UiController, UiInputEvent, UiKey, UiMovieMode, UiOptions, UiScreen,
};
use openkor_vfs::Vfs;
use openkor_world::decals::SurfaceRecord;
use openkor_world::ids::TruckCarId;
use openkor_world::mp_sync::{MultiplayerRaceType, MultiplayerStartConfig};
use openkor_world::native_host::{
    BulletVisualEvent, CrashBurstVisualEvent, DebrisBurstVisualEvent, NativeWorldHost,
    SkidFxVisualEvent, TrailFollowVisualEvent, TreeSwingVisualEvent, UiEndGameKind, UiMovieKind,
    WheelSprayVisualEvent, WorldLoadPhase,
};
use openkor_world::native_scene::NativeSceneAdapter;
use openkor_world::pl1_save::{
    PL1_STREAM_DEV_000, PL1_STREAM_DEV_001, Pl1DeviceBindings, Pl1Profile, THUMB_HEIGHT,
    THUMB_WIDTH,
};
use openkor_world::tr_replay::{TrReplay, TrReplayFrame, TrReplayHeader};
use openkor_world::weather::{SunFlareInput, sun_flare_pre_apply};
use std::collections::{BTreeSet, VecDeque};
use std::sync::Arc;

use super::config::*;
use super::input_ffb::*;
use super::interp::*;
use super::renderer::fx::*;
use super::renderer::*;
use super::session::audio_sync::*;
use super::session::loading::*;
use super::session::*;
use std::path::PathBuf;

use openkor_render::RenderConfig;
use openkor_vfs::HostFs;

use super::*;

fn game_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..")
        .join("game")
}

#[test]
fn extract_camera_yaw_matches_mat3x4_rotation_z_convention() {
    for &yaw in &[0.0f32, 0.5, -0.75, 1.57, -2.4] {
        let rot = Mat3x4::rotation_z(yaw);
        let fwd = Vec3::new(rot.m[3], rot.m[4], rot.m[5]);
        let recovered = extract_camera_yaw(fwd);
        assert!(
            (recovered - yaw).abs() < 1e-4,
            "yaw={yaw}, recovered={recovered}, fwd={fwd:?}"
        );
    }
}

static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn live_render_preserves_bit_exact_oracle_snapshots_on_retail_world() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = game_dir();
    if !dir.join("ENV").join("ap.b3d").is_file() {
        return;
    }
    let cfg = RenderConfig {
        width: 320,
        height: 240,
        ..RenderConfig::default()
    };
    let mut engine = match RenderEngine::new_offscreen(cfg) {
        Ok(e) => e,
        Err(_) => return,
    };

    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut baseline = NativeWorldHost::new(Arc::clone(&vfs));
    baseline.start_new_game("OracleCheck").unwrap();

    let mut live = LiveGameSession::open(
        Arc::clone(&vfs),
        LiveGameConfig {
            driver_name: "OracleCheck".to_owned(),
            silent_audio: true,
            music_enabled: false,
            show_mirror: true,
            start_chase_camera: false,
            ..LiveGameConfig::default()
        },
    )
    .unwrap();

    // Step 12 frames with gas pressed on both sessions; session B renders offscreen EVERY frame.
    let up_vk = 0x26usize;
    baseline.env.input.set_key(up_vk, true);
    live.host.env.input.set_key(up_vk, true);

    let mut now_ms = 0.0;
    let step_ms = FIXED_SIM_DT_SECS * 1000.0;
    let mut total_batches = 0usize;
    for f in 0..12u64 {
        now_ms += step_ms;
        let _ = baseline.step_frame(now_ms);
        live.step_one_fixed_frame();

        let batches = live.render(&mut engine, 0.0).expect("live render frame");
        total_batches += batches;

        let snap_a = baseline.oracle_frame_snapshot(f, false);
        let snap_b = live.host.oracle_frame_snapshot(f, false);
        assert_eq!(
            snap_a, snap_b,
            "Oracle snapshot diverged on frame {f} after live render"
        );
    }
    assert!(total_batches > 0, "live renderer should submit batches");
    assert_eq!(
        live.renderer.sky_root,
        live.host.env.scene.graph.find_by_name("sky_env"),
        "sky_root must target sky_env so sky dome and clouds render"
    );
    assert_eq!(
        live.renderer.foreground_root,
        live.host.env.scene.graph.find_by_name("Foreground_object"),
        "foreground_root must target Foreground_object so sun_g1 lens flares render"
    );
    assert!(
        live.host.env.scene.graph.find_by_name("ZilCab").is_some(),
        "3D interior cabin ZilCab must be mounted"
    );
    assert!(
        live.audio.active_oneshot_slots() <= 2,
        "asphalt driving must not spam WheelScrape one-shots (got {})",
        live.audio.active_oneshot_slots()
    );

    // Verify suspend/resume lifecycle hooks do not fail or panic.
    live.on_suspended(Some(&mut engine));
    assert!(live.audio.engine().is_paused());
    live.on_resumed();
    assert!(!live.audio.engine().is_paused());
    live.shutdown(Some(&mut engine));
}

#[test]
fn sun_moon_and_lens_flare_track_observer_in_real_common_b3d() {
    let dir = game_dir();
    if !dir.join("COMMON").join("COMMON.B3D").is_file() || !dir.join("ENV").join("ap.b3d").is_file()
    {
        return;
    }
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            driver_name: "SunMoonCheck".to_owned(),
            silent_audio: true,
            ..LiveGameConfig::default()
        },
    )
    .expect("open live session");
    // Tick 0 initializes queue_tick; Tick 1 populates `last_weather`.
    for _ in 0..2 {
        live.step_sim(1.0 / 60.0);
    }

    let graph = &mut live.host.env.scene.graph;
    let sky_root = graph
        .find_by_name("sky_env")
        .expect("sky_env in COMMON.B3D");
    let sky_key = graph.find_by_name("SkyDomeKey").expect("SkyDomeKey");
    let fg_root = graph
        .find_by_name("Foreground_object")
        .expect("Foreground_object in COMMON.B3D");
    let observer = graph
        .find_by_name("Observer")
        .expect("Observer in COMMON.B3D");
    let initial_observer = graph.node_local_matrix(observer);
    let sun_g0 = graph.find_by_name("sun_g0").expect("sun_g0 in COMMON.B3D");
    let moon_g0 = graph
        .find_by_name("moon_g0")
        .expect("moon_g0 in COMMON.B3D");
    let sun_g1 = graph.find_by_name("sun_g1").expect("sun_g1 in COMMON.B3D");

    // Place camera far from world origin so an un-updated `Observer` at `(0,0,0)` would fail.
    let cam_pos = Vec3::new(3500.0, -2400.0, 120.0);
    let proj_mat = build_perspective_proj(2.0, 1.5, false, Some(16.0 / 9.0));
    let fov_h = 2.0 / proj_mat.m[0].abs().max(1e-4);
    let fov_w = 2.0 / proj_mat.m[8].abs().max(1e-4);

    let make_cam_aimed_at = |dir: Vec3| -> (Mat3x4, VisibilityCamera) {
        let yaw = (-dir.x).atan2(dir.y);
        let horiz = f64::from(dir.x).hypot(f64::from(dir.y)) as f32;
        let pitch = dir.z.atan2(horiz.max(1e-4));
        let view_mat = Mat3x4::translation(-cam_pos)
            .mul_mat(&Mat3x4::rotation_z(-yaw))
            .mul_mat(&Mat3x4::rotation_x(-pitch));
        let cam_world = view_mat.inverse();
        let cam = VisibilityCamera {
            view_mat,
            proj_mat,
            viewport_width: 1280,
            viewport_height: 720,
            near_z: 1.0,
            far_z: 30_000.0,
            has_d3d_device: true,
            ..VisibilityCamera::default()
        };
        (cam_world, cam)
    };

    let mut assets = openkor_render::SceneAssetBank::new();

    // 1. Daytime clear sky vs cloudy (`sun_obj_hide_128 = true`):
    //    `sun_g0` must be visible in BOTH; `Foreground_object` (`sun_g1` lens0..7) ONLY when clear.
    let day_az = -1.1_f64;
    let day_el = 0.45_f64;
    let sun_dir = Vec3::new(
        (-day_az.sin() * day_el.cos()) as f32,
        (day_az.cos() * day_el.cos()) as f32,
        day_el.sin() as f32,
    );
    let (day_cam_world, day_cam) = make_cam_aimed_at(sun_dir);
    for cloudy in [false, true] {
        let flare_out = sun_flare_pre_apply(&SunFlareInput {
            azimuth: day_az,
            elevation: day_el,
            cam_yaw: f64::from((-sun_dir.x).atan2(sun_dir.y)),
            cam_pitch: day_el,
            viewer_world: day_cam_world,
            fov_h,
            fov_w,
            flags: if cloudy { 8 | 128 } else { 8 },
            ring_count: 8,
            game_time: 1.0,
        });
        let params = WeatherLiveParams {
            observer_world_mat: Some(day_cam_world),
            sun_flare_hide_all: false,
            sun_flare_mat: Some(flare_out.flare0_mat),
            sun_flare_glow1_hidden: flare_out.glow1_hidden,
            sun_flare_ring_offsets: flare_out.ring_offsets,
            sun_flare_ring_count: flare_out.ring_offset_count,
            is_night: false,
            ..WeatherLiveParams::default()
        };
        let (_, backup) = WeatherVisuals::apply_live(graph, &mut assets, &params);
        let prev_key = graph.selected_switch(sky_key);
        let _ = graph.select_switch(sky_key, 1);

        let sky_vis = collect_visible(graph, sky_root, &day_cam);
        let has_sun_g0 = sky_vis
            .packets
            .iter()
            .any(|p| p.active_vertex_group == Some(sun_g0));
        assert!(
            has_sun_g0,
            "sun_g0 must be visible in sky pass (cloudy={cloudy})"
        );

        let fg_vis = collect_visible(graph, fg_root, &day_cam);
        if cloudy {
            assert!(
                fg_vis.packets.is_empty(),
                "sun_g1 lens flare must stay hidden when sun_obj_hide_128 is set"
            );
        } else {
            assert_eq!(
                fg_vis.packets.len(),
                8,
                "clear daytime looking at sun must emit all 8 lens0..lens7 flare packets"
            );
        }

        let _ = graph.restore_switch_slot(sky_key, prev_key);
        backup.restore(graph);
    }

    // 2. Nighttime: sun below horizon (`day_el < 0`), antipode moon above horizon (`-sun_dir`).
    let night_az = 0.7_f64;
    let night_el = -0.35_f64;
    let moon_dir = Vec3::new(
        (night_az.sin() * night_el.cos()) as f32,
        (-night_az.cos() * night_el.cos()) as f32,
        (-night_el.sin()) as f32,
    );
    let (night_cam_world, night_cam) = make_cam_aimed_at(moon_dir);
    let night_flare = sun_flare_pre_apply(&SunFlareInput {
        azimuth: night_az,
        elevation: night_el,
        cam_yaw: f64::from((-moon_dir.x).atan2(moon_dir.y)),
        cam_pitch: -night_el,
        viewer_world: night_cam_world,
        fov_h,
        fov_w,
        flags: 8 | 128,
        ring_count: 8,
        game_time: 2.0,
    });
    let night_params = WeatherLiveParams {
        observer_world_mat: Some(night_cam_world),
        sun_flare_hide_all: false,
        sun_flare_mat: Some(night_flare.flare0_mat),
        sun_flare_glow1_hidden: night_flare.glow1_hidden,
        sun_flare_ring_offsets: night_flare.ring_offsets,
        sun_flare_ring_count: night_flare.ring_offset_count,
        is_night: true,
        ..WeatherLiveParams::default()
    };
    let (_, night_backup) = WeatherVisuals::apply_live(graph, &mut assets, &night_params);
    let prev_key = graph.selected_switch(sky_key);
    let _ = graph.select_switch(sky_key, 1);

    let night_sky_vis = collect_visible(graph, sky_root, &night_cam);
    let has_moon_g0 = night_sky_vis
        .packets
        .iter()
        .any(|p| p.active_vertex_group == Some(moon_g0));
    assert!(
        has_moon_g0,
        "moon_g0 must be visible at night at antipode of sun"
    );

    let _ = graph.restore_switch_slot(sky_key, prev_key);
    night_backup.restore(graph);

    assert_eq!(graph.node_local_matrix(observer), initial_observer);
    assert!(!graph.is_node_hidden(sun_g0));
    assert!(!graph.is_node_hidden(sun_g1));
}

#[test]
fn build_live_weather_params_aligns_directional_light_with_sun_s0_day_and_night() {
    let mut w_state = openkor_world::weather::WeatherState::default();
    let mut w_mix = openkor_world::weather::WeatherMix::default();
    let mut w = w_state.step_frame(
        &openkor_world::weather::WeatherSettings::default(),
        &mut w_mix,
        0.0,
        0.0,
        0,
        true,
    );
    // Daytime: azimuth = -1.1 rad, elevation = +0.45 rad.
    // Retail `sun_dir` stores `(cos(az)*cos(el), sin(az)*cos(el), sin(el))`, while `sun_s0`
    // places the visible sun at `(-sin(az)*cos(el), cos(az)*cos(el), sin(el))`.
    let az = -1.1_f64;
    let el = 0.45_f64;
    w.sky.sun_obj_azimuth = az;
    w.sky.sun_obj_elevation = el;
    w.sky.sun_dir = [
        (az.cos() * el.cos()) as f32,
        (az.sin() * el.cos()) as f32,
        el.sin() as f32,
    ];
    w.sky.sun_light_bright = 1;
    let day_params = build_live_weather_params(&w, 13.0, 0.1, 0, 1.0);
    let expected_day_light = Vec3::new(
        (az.sin() * el.cos()) as f32,
        (-az.cos() * el.cos()) as f32,
        (-el.sin()) as f32,
    )
    .normalized();
    assert!(
        (day_params.sun_dir - expected_day_light).length() < 1e-4,
        "day light_dir {:?} must shine from visual sun {:?}",
        day_params.sun_dir,
        expected_day_light
    );

    // Nighttime: sun below horizon (`el = -0.35`), antipode moon above horizon -> light shines
    // downward along `+sun_s0_dir`.
    let night_el = -0.35_f64;
    w.sky.sun_obj_elevation = night_el;
    w.sky.sun_dir = [
        (az.cos() * night_el.cos()) as f32,
        (az.sin() * night_el.cos()) as f32,
        night_el.sin() as f32,
    ];
    w.sky.sun_light_bright = 0;
    w.sky.amb_light_bright = 1;
    let night_params = build_live_weather_params(&w, 2.0, 0.1, 0, 2.0);
    let expected_night_light = Vec3::new(
        (-az.sin() * night_el.cos()) as f32,
        (az.cos() * night_el.cos()) as f32,
        night_el.sin() as f32,
    )
    .normalized();
    assert!(
        (night_params.sun_dir - expected_night_light).length() < 1e-4,
        "night light_dir {:?} must shine from antipode moon {:?}",
        night_params.sun_dir,
        expected_night_light
    );
}

#[test]
fn live_render_submits_foreground_lens_flare_and_restores_observer() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = game_dir();
    if !dir.join("COMMON").join("COMMON.B3D").is_file() || !dir.join("ENV").join("ap.b3d").is_file()
    {
        return;
    }
    let mut engine = match RenderEngine::new_offscreen(RenderConfig {
        width: 320,
        height: 180,
        ..RenderConfig::default()
    }) {
        Ok(e) => e,
        Err(_) => return,
    };
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            driver_name: "FlarePassCheck".to_owned(),
            silent_audio: true,
            ..LiveGameConfig::default()
        },
    )
    .expect("open live session");
    // Tick 0 initializes queue_tick; Tick 1 populates `last_weather`.
    for _ in 0..2 {
        live.step_sim(1.0 / 60.0);
    }

    let observer = live
        .host
        .env
        .scene
        .graph
        .find_by_name("Observer")
        .expect("Observer");
    let sun_s0 = live
        .host
        .env
        .scene
        .graph
        .find_by_name("sun_s0")
        .expect("sun_s0");
    let initial_obs = live.host.env.scene.graph.node_local_matrix(observer);
    let initial_s0 = live.host.env.scene.graph.node_local_matrix(sun_s0);

    let az = -1.0_f64;
    let el = 0.4_f64;
    let w_out = live
        .host
        .env
        .last_weather
        .as_mut()
        .expect("last_weather populated after 2 ticks");
    w_out.sky.sun_obj_azimuth = az;
    w_out.sky.sun_obj_elevation = el;
    w_out.sky.sun_dir = [
        (az.cos() * el.cos()) as f32,
        (az.sin() * el.cos()) as f32,
        el.sin() as f32,
    ];
    w_out.sky.sun_obj_hide_128 = false;
    let sun_dir = Vec3::new(
        (-az.sin() * el.cos()) as f32,
        (az.cos() * el.cos()) as f32,
        el.sin() as f32,
    );
    live.free_cam = FreeCamState {
        active: true,
        pos: Vec3::new(3500.0, -2400.0, 120.0),
        yaw: extract_camera_yaw(sun_dir),
        pitch: el as f32,
        speed: 40.0,
        ..FreeCamState::default()
    };

    let clear_batches = live.render(&mut engine, 1.0).expect("clear flare render");
    assert_eq!(
        live.host.env.scene.graph.node_local_matrix(observer),
        initial_obs
    );
    assert_eq!(
        live.host.env.scene.graph.node_local_matrix(sun_s0),
        initial_s0
    );

    live.host
        .env
        .last_weather
        .as_mut()
        .expect("last_weather")
        .sky
        .sun_obj_hide_128 = true;
    let cloudy_batches = live.render(&mut engine, 1.0).expect("cloudy render");
    assert!(
        clear_batches > cloudy_batches,
        "Pass 5.26 Foreground_object lens flare should add batches when clear ({clear_batches} vs {cloudy_batches})"
    );
    assert_eq!(
        live.host.env.scene.graph.node_local_matrix(observer),
        initial_obs
    );
    assert_eq!(
        live.host.env.scene.graph.node_local_matrix(sun_s0),
        initial_s0
    );

    live.shutdown(Some(&mut engine));
}

#[test]
fn live_controls_handle_headlights_unhitch_rapid_v_and_analog_clear() {
    let dir = game_dir();
    if !dir.join("ENV").join("ap.b3d").is_file() {
        return;
    }
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            driver_name: "ControlCheck".to_owned(),
            silent_audio: true,
            music_enabled: false,
            show_mirror: false,
            start_chase_camera: false,
            quicksave_profile: "__nonexistent_profile__.pl1".to_owned(),
            ..LiveGameConfig::default()
        },
    )
    .unwrap();
    // Prime queue_tick so player_frame runs on subsequent steps.
    live.step_one_fixed_frame();
    live.step_one_fixed_frame();

    let pcar = live
        .host
        .world
        .core
        .player_view
        .validated_player_car(&live.host.world.core.vehicles)
        .expect("player car");

    let key_ev = |code: KeyCode, vk: u32, pressed: bool| AppEvent::Key {
        code,
        vk,
        pressed,
        repeat: false,
        cp1251_char: 0,
        modifiers: crate::Modifiers::default(),
    };

    // 1. `H` toggles retail `sync.flags_20920` (headlights), not brake flag `sync_light_20856`.
    let before_hl = live
        .host
        .world
        .core
        .vehicles
        .get(pcar)
        .unwrap()
        .sync
        .flags_20920;
    // 1. `L` (retail action 23) cycles headlights `0 -> 1 -> 2 -> 0` (`H` is Horn, action 21).
    live.handle_event(&key_ev(KeyCode::L, 0x4C, true));
    let after_hl = live
        .host
        .world
        .core
        .vehicles
        .get(pcar)
        .unwrap()
        .sync
        .flags_20920;
    assert_eq!(after_hl, (before_hl + 1) % 3);

    // 1b. `W` (retail action 38) toggles windshield wipers once per keypress.
    assert_eq!(live.windscreen.wipers_off, 1);
    live.handle_event(&key_ev(KeyCode::W, 0x57, true));
    live.handle_event(&key_ev(KeyCode::W, 0x57, false));
    assert_eq!(live.windscreen.wipers_off, 0);

    // 2. `T` requests unhitch (`hitch.state_21892 = 1`) when `hitch_partner` is set.
    live.host
        .world
        .core
        .vehicles
        .get_mut(pcar)
        .unwrap()
        .hitch_partner = Some(pcar);
    live.handle_event(&key_ev(KeyCode::T, 0x54, true));
    assert_eq!(
        live.host
            .world
            .core
            .vehicles
            .get(pcar)
            .unwrap()
            .hitch
            .state_21892,
        1
    );
    live.host
        .world
        .core
        .vehicles
        .get_mut(pcar)
        .unwrap()
        .hitch_partner = None;
    live.host
        .world
        .core
        .vehicles
        .get_mut(pcar)
        .unwrap()
        .hitch
        .state_21892 = 0;

    // 3. Rapid `V` key-down + key-up before next sim tick still toggles camera mode.
    let cam_before = live.host.world.core.player_view.camera_mode_1400;
    let v_vk = u32::from(live.host.env.input.resolve_vk_for_action(20).unwrap());
    live.handle_event(&key_ev(KeyCode::V, v_vk, true));
    live.handle_event(&key_ev(KeyCode::V, v_vk, false));
    live.step_one_fixed_frame();
    assert_ne!(
        live.host.world.core.player_view.camera_mode_1400, cam_before,
        "rapid V press+release before tick must toggle cab/chase camera"
    );

    // 4. Bare `Shift+F2` opens retail F2 panel (not Free Cam), while `Ctrl+Shift+F2` Free Cam
    //    and `FocusChanged(false)` clear analog axes.
    let shift_f2 = AppEvent::Key {
        code: KeyCode::F2,
        vk: 0x71,
        cp1251_char: 0,
        modifiers: crate::event::Modifiers {
            shift: true,
            ..Default::default()
        },
        pressed: true,
        repeat: false,
    };
    live.handle_event(&shift_f2);
    assert!(
        !live.free_cam.active,
        "bare Shift+F2 must not trigger Free Cam"
    );
    assert!(
        live.ui.hud.show_f2_cars,
        "bare Shift+F2 must still toggle F2 panel while boosting"
    );
    live.handle_event(&shift_f2);
    assert!(!live.ui.hud.show_f2_cars);

    let ctrl_shift_f2 = AppEvent::Key {
        code: KeyCode::F2,
        vk: 0x71,
        cp1251_char: 0,
        modifiers: crate::event::Modifiers {
            ctrl: true,
            shift: true,
            ..Default::default()
        },
        pressed: true,
        repeat: false,
    };
    live.host.env.input.set_analog_axes(0.6, 0.8, 0.0, false);
    live.handle_event(&ctrl_shift_f2);
    assert!(live.free_cam.active);
    assert_eq!(live.host.env.input.steer_axis, 0.0);
    assert_eq!(live.host.env.input.gas_axis, 0.0);
    live.handle_event(&ctrl_shift_f2);
    assert!(!live.free_cam.active);

    live.host.env.input.set_analog_axes(-0.5, -0.7, 0.0, false);
    live.handle_event(&AppEvent::FocusChanged(false));
    assert_eq!(live.host.env.input.steer_axis, 0.0);
    assert_eq!(live.host.env.input.gas_axis, 0.0);

    // 5. `F9` quickload uses retail `mess[103]` (`"Б.СОХР"`), stays in-game when no quickload
    //    slot exists (`Save_FindRecord103`), and falls back cleanly to `QSAVE` / `quicksave`.
    assert_eq!(live.config.quicksave_name, "Б.СОХР");
    live.handle_event(&key_ev(KeyCode::F9, 0x78, true));
    assert!(live.host.env.world_loaded);
    assert_eq!(live.ui.screen, UiScreen::InGame);
    assert!(live.pending_load.is_none());
    assert_eq!(
        live.resolve_quickload_slot("DRIVER.pl1").as_deref(),
        Some("Б.СОХР")
    );
    live.shutdown(None);
}

#[test]
fn retail_yuzhny_base_car_parts_and_helicopter_model() {
    let dir = game_dir();
    if !dir.join("ENV").join("ap.b3d").is_file() {
        return;
    }
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            driver_name: "RegCheck".to_owned(),
            silent_audio: true,
            music_enabled: false,
            show_mirror: false,
            start_chase_camera: true,
            ..LiveGameConfig::default()
        },
    )
    .unwrap();
    live.step_one_fixed_frame();

    // 1. Yuzhny Base (`store_ap`) must be visible from `room_ap_048` (no local-origin culling).
    let cam_rid = NativeSceneAdapter::decode_node(live.host.env.scene.camera_room).unwrap();
    let store_id = live.host.env.scene.graph.find_by_name("store_ap").unwrap();
    let look_cam = VisibilityCamera {
        view_mat: Mat3x4::translation(Vec3::new(3000.0, 4670.0, -24.0)),
        proj_mat: build_perspective_proj(1.5, 1.125, false, Some(16.0 / 9.0)),
        viewport_width: 960,
        viewport_height: 540,
        near_z: 1.0,
        far_z: 2200.0,
        has_d3d_device: true,
        ..VisibilityCamera::default()
    };
    let vis = openkor_scene::collect_visible(&live.host.env.scene.graph, cam_rid, &look_cam);
    let store_pkts = vis
        .packets
        .iter()
        .filter(|pkt| {
            let mut cur = Some(pkt.node);
            while let Some(c) = cur {
                if c == store_id {
                    return true;
                }
                cur = live.host.env.scene.graph.node(c).and_then(|n| n.parent);
            }
            false
        })
        .count();
    assert!(
        store_pkts >= 20,
        "Yuzhny Base store_ap must render from room_ap_048, got {store_pkts} packets"
    );

    // 2. ZIL car parts must resolve brake/reverse/headlight switches & wheels.
    let pcar = live
        .host
        .world
        .core
        .player_view
        .validated_player_car(&live.host.world.core.vehicles)
        .unwrap();
    let ptype = live
        .host
        .world
        .vehicle_draw_snapshot(pcar, 1.0 / 60.0)
        .unwrap()
        .car_type;
    let rec = live
        .host
        .world
        .core
        .catalog
        .types
        .get(ptype as usize)
        .unwrap();
    let body_node = live.host.env.car_body_node(ptype).unwrap();
    let parts = VehicleVisuals::resolve_car_parts(
        &live.host.env.scene.graph,
        &rec.type_name,
        &rec.name_698166,
        body_node,
    );
    assert!(!parts.wheel_nodes.is_empty());
    assert!(!parts.stop_l.is_empty() && !parts.stop_r.is_empty());
    assert!(!parts.back_l.is_empty() && !parts.back_r.is_empty());
    assert!(parts.headlight_key.is_some());

    live.shutdown(None);
}

#[test]
fn radar_detector_slots_and_ai_launch_no_teleport() {
    // 1. Latched radar detector cycle: starts ON immediately on frame 1 (50% ON / 50% OFF),
    //    never thrashes when distance changes mid-cycle, and resets cleanly when signal clears.
    let mut rd = RadarDetectorState::default();
    assert_eq!(rd.step(false, 0.9, 100.0), (0, 0, false));
    assert_eq!(rd.step(true, 0.0, 100.0), (1, 0, false));
    assert_eq!(rd.step(true, 0.1, 100.0), (1, 1, true));
    rd.reset();
    assert_eq!(rd.step(true, 0.5, 100.0), (1, 2, true));
    // Static speed camera (`x = 0.5`, full period = `1 / 4.5 = 0.222s`): OFF after 0.12s, ON again at 0.23s.
    assert_eq!(rd.step(true, 0.5, 100.12), (1, 0, false));
    assert_eq!(rd.step(true, 0.5, 100.23), (1, 2, true));
    rd.reset();
    assert_eq!(rd.step(true, 0.9, 100.0), (1, 3, true));
    // Half-period later (`x = 0.9` -> full period = `1 / 6.5 = 0.1538s`, half = `0.077s`), OFF at 0.09s.
    assert_eq!(rd.step(true, 0.9, 100.09), (1, 0, false));

    // 2. Retail AI traffic rail->live launch (`car_set_in_mode(1)`) must NOT teleport cars backwards.
    let dir = game_dir();
    if !dir.join("ENV").join("ap.b3d").is_file() {
        return;
    }
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            driver_name: "AiLaunchCheck".to_owned(),
            silent_audio: true,
            music_enabled: false,
            show_mirror: false,
            start_chase_camera: false,
            ..LiveGameConfig::default()
        },
    )
    .unwrap();

    let pcar = live
        .host
        .world
        .core
        .player_view
        .validated_player_car(&live.host.world.core.vehicles);
    let mut prev_pos: std::collections::BTreeMap<(u32, u32), Vec3> =
        std::collections::BTreeMap::new();
    let mut saw_live_launch = false;

    for _ in 0..760 {
        live.step_one_fixed_frame();
        let mut cur_pos = std::collections::BTreeMap::new();
        for cid in live.host.world.core.vehicles.iter_active() {
            if Some(cid) == pcar {
                continue;
            }
            let Some(v) = live.host.world.core.vehicles.get(cid) else {
                continue;
            };
            let Some(b) = live.host.world.core.fleet.get(v.body) else {
                continue;
            };
            let m = b.item.mat692.mul_mat(&b.item.mat500);
            let pos = Vec3::new(m.m[9], m.m[10], m.m[11]);
            let key = (cid.index(), cid.generation());
            if let Some(&prev) = prev_pos.get(&key) {
                let jump = (pos - prev).length();
                assert!(
                    jump < 15.0,
                    "AI car {key:?} teleported {jump:.1}m in one frame (mode={})",
                    v.in_mode_10924
                );
            }
            if v.in_mode_10924 == 1
                && v.cab
                    .and_then(|c| live.host.world.core.cabs.get(c))
                    .is_some_and(|c| c.substep.mode_9784 == 3)
            {
                saw_live_launch = true;
            }
            cur_pos.insert(key, pos);
        }
        prev_pos = cur_pos;
    }
    assert!(
        saw_live_launch,
        "expected at least one AI traffic vehicle to launch into live physics (mode 3)"
    );
    live.shutdown(None);
}

#[test]
fn live_wheel_shadow_plane_rejects_stale_remote_contacts() {
    let car_pos = Vec3::new(100.0, 200.0, 10.0);
    let stale = openkor_world::cab::CabWheelContactState {
        touching: 1,
        point: Vec3::new(100.0, 500.0, 120.0), // 300m away (stale rail contact)
        normal: Vec3::new(0.0, 0.3, 0.95),
        ..Default::default()
    };
    assert!(
        compute_live_wheel_shadow_plane(car_pos, &[stale]).is_none(),
        "stale distant wheel contacts must not produce a shadow plane"
    );

    let local = openkor_world::cab::CabWheelContactState {
        touching: 1,
        point: Vec3::new(101.0, 200.5, 9.2),
        normal: Vec3::new(0.0, 0.0, 1.0),
        ..Default::default()
    };
    let plane = compute_live_wheel_shadow_plane(car_pos, &[stale, local])
        .expect("local wheel contact should yield a ground plane");
    assert!((plane.0.z - 9.2).abs() < 1e-4);
    assert!((plane.1.z - 1.0).abs() < 1e-4);
}

#[test]
fn free_cam_streams_remote_map_modules_and_restores_on_exit() {
    let dir = game_dir();
    if !dir.join("ENV").join("ap.b3d").is_file() {
        return;
    }
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            driver_name: "FreeCamStream".into(),
            silent_audio: true,
            music_enabled: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("open");

    let sim_mod = live.host.env.scene.camera_module.clone();
    // Find a road node belonging to a different map module far from Yuzhny (`ap`).
    let remote = live
        .host
        .world
        .ai
        .road_net
        .nodes
        .iter()
        .find_map(|n| {
            let m = n.module_name.as_deref()?;
            if !m.eq_ignore_ascii_case(&sim_mod) && live.host.env.scene.map_cluster_id(m).is_none()
            {
                Some((
                    m.to_ascii_lowercase(),
                    Vec3::new(n.pos.x as f32, n.pos.y as f32, n.pos.z as f32 + 25.0),
                ))
            } else {
                None
            }
        })
        .expect("remote map module exists in road_net");

    live.free_cam.active = true;
    live.free_cam.pos = remote.1;
    live.sync_free_cam_streaming();
    assert!(
        live.host.env.scene.map_cluster_id(&remote.0).is_some(),
        "Free Cam must mount remote module {} at {:?}",
        remote.0,
        remote.1
    );
    assert_eq!(
        live.host.env.scene.camera_module, sim_mod,
        "simulation camera_module must remain untouched by Free Cam streaming"
    );
    let proj = build_perspective_proj(1.5, 1.125, false, Some(4.0 / 3.0));
    let mvp = live.free_cam.view_matrix().mul_mat(&proj);
    let roots = select_live_roots(&live.host, remote.1, true, &mvp, 1.0, 2200.0);
    assert!(
        !roots.is_empty(),
        "Free Cam must resolve visible rooms in newly streamed module {}",
        remote.0
    );

    live.host.env.scene.clear_free_cam_modules();
    assert!(
        live.host.env.scene.map_cluster_id(&remote.0).is_none(),
        "exiting Free Cam must cleanly unmount overlay module {}",
        remote.0
    );
    assert!(
        live.host.env.scene.map_cluster_id(&sim_mod).is_some(),
        "simulation map cluster must remain mounted after Free Cam exit"
    );
    live.shutdown(None);
}

#[test]
fn cab_look_yaw_slews_smoothly_and_matches_eye_frame_inverse() {
    let mut yaw = 0.0f32;
    let target = discrete_cab_look_yaw(2); // +pi/2
    assert!((target - core::f32::consts::FRAC_PI_2).abs() < 1e-4);
    // After 1 frame (16.7ms), yaw must advance partially (not snap instantaneously).
    yaw = slew_cab_look_yaw(yaw, target, 1.0 / 60.0);
    assert!(
        yaw > 0.02 && yaw < target * 0.25,
        "unexpected 1-frame yaw={yaw}"
    );
    // After 30 frames (0.5s), yaw must settle cleanly onto exact target.
    for _ in 0..30 {
        yaw = slew_cab_look_yaw(yaw, target, 1.0 / 60.0);
    }
    assert!((yaw - target).abs() < 1e-4, "yaw={yaw} target={target}");

    // Verify algebraic equivalence: `(Rz(delta) * eye_frame).inverse() == eye_frame.inverse() * Rz(-delta)`.
    let eye_frame =
        Mat3x4::rotation_z(target).mul_mat(&Mat3x4::translation(Vec3::new(0.0, 0.0, 2.2)));
    let delta = 0.45 - target;
    let lhs = Mat3x4::rotation_z(delta).mul_mat(&eye_frame).inverse();
    let rhs = eye_frame.inverse().mul_mat(&Mat3x4::rotation_z(-delta));
    for i in 0..12 {
        assert!(
            (lhs.m[i] - rhs.m[i]).abs() < 1e-4,
            "mismatch at m[{i}]: lhs={} rhs={}",
            lhs.m[i],
            rhs.m[i]
        );
    }
}

#[test]
fn almazny_mine_exit_streams_cleanly_and_hides_inactive_hazards() {
    let dir = game_dir();
    if !dir.join("ENV").join("da.b3d").is_file() || !dir.join("ENV").join("aa.b3d").is_file() {
        return;
    }
    let cfg = RenderConfig {
        width: 640,
        height: 480,
        ..RenderConfig::default()
    };
    let mut engine = match RenderEngine::new_offscreen(cfg) {
        Ok(e) => e,
        Err(_) => return,
    };
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            driver_name: "AlmaznyCheck".into(),
            silent_audio: true,
            music_enabled: false,
            show_mirror: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("open");

    // Position Free Cam inside Almazny mine tunnel (`room_da_190`) looking east (`+X`) out into `aa`.
    live.free_cam.active = true;
    live.free_cam.pos = Vec3::new(2025.0, -3750.0, 453.0);
    live.free_cam.yaw = -core::f32::consts::FRAC_PI_2;
    live.free_cam.pitch = -0.05;
    live.sync_free_cam_streaming();

    assert!(
        live.host.env.scene.map_cluster_id("da").is_some(),
        "Free Cam near mine exit must mount da"
    );
    assert!(
        live.host.env.scene.map_cluster_id("aa").is_some(),
        "Free Cam near mine exit must mount aa"
    );

    // Verify all inactive static mines (`anmobj0001*`) & spikes (`anmobj0002*`) in Free Cam clusters are hidden.
    for &(ref mname, cid) in &live.host.env.scene.mounted_map_clusters() {
        for n in live.host.env.scene.graph.nodes() {
            if !n.alive || n.cluster != cid {
                continue;
            }
            if matches!(n.kind, openkor_scene::SceneNodeKind::Instance { .. }) {
                let b = n.name.as_bytes();
                if b.len() >= 13 && b[..6].eq_ignore_ascii_case(b"anmobj") {
                    let kind = (b[6] - b'0') * 10 + (b[7] - b'0');
                    let sub = (b[8] - b'0') * 10 + (b[9] - b'0');
                    if kind == 0 && (sub == 1 || sub == 2) {
                        assert!(
                            n.is_hidden(),
                            "static hazard '{}' in module '{}' must be hidden at game start",
                            n.name,
                            mname
                        );
                    }
                }
            }
        }
    }

    let batches = live.render(&mut engine, 0.0).expect("render mine exit");
    assert!(
        batches > 0,
        "expected rendered batches at Almazny mine exit"
    );
    live.shutdown(Some(&mut engine));
}

#[test]
fn cab_view_hides_hood_when_front_center_damage_reaches_max_step() {
    let dir = game_dir();
    if !dir.join("COMMON").join("CABINES.B3D").is_file()
        || !dir.join("COMMON").join("TRUCKS.B3D").is_file()
    {
        return;
    }
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            driver_name: "HoodDamage".into(),
            silent_audio: true,
            music_enabled: false,
            show_mirror: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("open");
    live.step_sim(1.0 / 30.0);
    live.step_sim(1.0 / 30.0);
    let zil_cab = live
        .host
        .env
        .scene
        .graph
        .find_by_name("ZilCab")
        .expect("ZilCab");
    let zil_capot = live
        .host
        .env
        .scene
        .graph
        .find_by_name("ZilCapot")
        .expect("ZilCapot");
    let dmg_fc = live
        .host
        .env
        .scene
        .graph
        .find_by_name("DamageFCKey")
        .expect("DamageFCKey");
    let _ = live.host.env.scene.graph.set_node_hidden(zil_cab, false);
    let pcar = live
        .host
        .world
        .core
        .player_view
        .validated_player_car(&live.host.world.core.vehicles)
        .expect("player car");
    let pbody = live.host.world.core.vehicles.get(pcar).unwrap().body;
    let cab_cam = VisibilityCamera {
        view_mat: live
            .host
            .world
            .core
            .player_view
            .eye_frame_mat_1568
            .inverse(),
        proj_mat: build_perspective_proj(1.5, 1.125, false, Some(16.0 / 9.0)),
        viewport_width: 960,
        viewport_height: 540,
        near_z: 0.05,
        far_z: 50.0,
        has_d3d_device: true,
        ..VisibilityCamera::default()
    };
    let has_hood_mesh = |g: &openkor_scene::SceneGraph| -> bool {
        let vis = openkor_scene::collect_visible(g, zil_cab, &cab_cam);
        vis.packets.iter().any(|p| {
            let mut cur = Some(p.node);
            while let Some(id) = cur {
                if id == zil_capot {
                    return true;
                }
                cur = g.node(id).and_then(|n| n.parent);
            }
            false
        })
    };

    // Step 0: hood is intact and visible inside ZilCab.
    assert!(live.host.env.scene.graph.select_switch(dmg_fc, 0));
    assert!(
        has_hood_mesh(&live.host.env.scene.graph),
        "intact ZilCapot must be visible in cab view at DamageFCKey slot 0"
    );

    // Max step (`step == max_step == 3`): raw `select_switch(dmg_fc, 3)` is rejected because
    // `DamageFCKey` has 3 slots (`0..=2`), whereas mapped slot `2` hides `ZilCapot` cleanly.
    let slot1 = live
        .host
        .world
        .core
        .fleet
        .get_mut(pbody)
        .unwrap()
        .damage_slots
        .get_mut(1)
        .expect("DamageFCKey slot");
    slot1.progress.step = slot1.progress.max_step;
    assert_eq!(slot1.progress.step, 3);
    assert!(
        !live.host.env.scene.graph.select_switch(dmg_fc, 3),
        "DamageFCKey has 3 slots so raw step 3 is rejected"
    );
    let mapped = if slot1.progress.step == slot1.progress.max_step {
        2
    } else {
        slot1.progress.step
    };
    assert!(live.host.env.scene.graph.select_switch(dmg_fc, mapped));
    assert!(
        !has_hood_mesh(&live.host.env.scene.graph),
        "torn-off ZilCapot must be hidden in cab view at DamageFCKey slot 2"
    );
    live.shutdown(None);
}

#[test]
fn main_menu_to_ingame_pause_dev_menu_and_touch_flow() {
    let dir = game_dir();
    if !dir.join("ENV").join("ap.b3d").is_file() {
        return;
    }
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            start_in_menu: true,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("open in MainMenu");
    assert!(!live.world_loaded);
    assert!(live.ui.is_front_end());
    assert_eq!(live.step_sim(1.0 / 30.0), (0, 1.0));

    let key = |code: KeyCode, vk: u32| AppEvent::Key {
        code,
        vk,
        cp1251_char: 0,
        modifiers: crate::event::Modifiers::default(),
        pressed: true,
        repeat: false,
    };

    // MainMenu (ring 4 = SinglePlayer) -> Enter -> SinglePlayer -> Enter -> Loading -> step_sim boots world
    live.handle_event(&key(KeyCode::Enter, 0x0D));
    assert!(matches!(live.ui.screen, UiScreen::SinglePlayer { .. }));
    live.handle_event(&key(KeyCode::Enter, 0x0D));
    assert!(live.ui.screen.is_loading());
    // Headless step_sim executes deferred pending_load immediately when no renderer is attached.
    let _ = live.step_sim(1.0 / 60.0);
    assert!(live.world_loaded);
    assert!(!live.ui.is_front_end());

    // Step simulation, verify retail `M` (mirror) vs `Tab` (map), `P` (pager, not pause) vs
    // `Pause`, `L`/`Ctrl+L` (low/high beam), F1 singleplayer pause + Esc dismiss, then EscMenu.
    let (steps, _) = live.step_sim(1.0 / 30.0);
    assert!(steps >= 1);
    let prev_mirror = live.ui.options.show_mirror;
    live.handle_event(&key(KeyCode::M, 0x4D));
    assert_eq!(live.ui.options.show_mirror, !prev_mirror);
    assert_eq!(live.ui.hud.map_mode, openkor_ui::MapMode::Off);
    live.handle_event(&key(KeyCode::Tab, 0x09));
    assert_eq!(live.ui.hud.map_mode, openkor_ui::MapMode::Full);

    // `P` cycles pager (does NOT pause); `Pause` toggles pause.
    live.handle_event(&key(KeyCode::P, 0x50));
    assert!(!live.paused, "P is Pager, not Pause");
    live.handle_event(&key(KeyCode::Pause, 0x13));
    assert!(live.paused);
    live.handle_event(&key(KeyCode::Pause, 0x13));
    assert!(!live.paused);

    // `L` toggles Off <-> Low (`0 <-> 1`), `Ctrl+L` toggles High <-> Low (`0/1 -> 2 -> 1`).
    let pcar = live
        .host
        .world
        .core
        .player_view
        .validated_player_car(&live.host.world.core.vehicles)
        .expect("player car");
    live.host
        .world
        .core
        .vehicles
        .get_mut(pcar)
        .unwrap()
        .sync
        .flags_20920 = 0;
    live.handle_event(&key(KeyCode::L, 0x4C));
    assert_eq!(
        live.host
            .world
            .core
            .vehicles
            .get(pcar)
            .unwrap()
            .sync
            .flags_20920,
        1
    );
    live.handle_event(&key(KeyCode::L, 0x4C));
    assert_eq!(
        live.host
            .world
            .core
            .vehicles
            .get(pcar)
            .unwrap()
            .sync
            .flags_20920,
        0
    );
    let ctrl_l = AppEvent::Key {
        code: KeyCode::L,
        vk: 0x4C,
        cp1251_char: 0,
        modifiers: crate::event::Modifiers {
            ctrl: true,
            ..crate::event::Modifiers::default()
        },
        pressed: true,
        repeat: false,
    };
    live.handle_event(&ctrl_l);
    assert_eq!(
        live.host
            .world
            .core
            .vehicles
            .get(pcar)
            .unwrap()
            .sync
            .flags_20920,
        2
    );
    live.handle_event(&ctrl_l);
    assert_eq!(
        live.host
            .world
            .core
            .vehicles
            .get(pcar)
            .unwrap()
            .sync
            .flags_20920,
        1
    );

    // F1 freezes simulation without setting manual pause (`m16\pause.msk`)
    live.handle_event(&key(KeyCode::F1, 0x70));
    assert!(live.ui.hud.show_f1_keys);
    assert!(!live.paused);
    assert!(live.ui.freezes_world_with_backdrop());
    assert_eq!(live.step_sim(1.0 / 30.0).0, 0);
    // First Esc closes F1 and resumes gameplay without opening EscMenu
    live.handle_event(&key(KeyCode::Escape, 0x1B));
    assert!(!live.ui.hud.any_side_panel_open());
    assert_eq!(live.ui.screen, UiScreen::InGame);
    assert!(live.step_sim(1.0 / 30.0).0 >= 1);

    // Second Esc opens EscMenu and freezes simulation
    live.handle_event(&key(KeyCode::Escape, 0x1B));
    assert!(live.ui.screen.is_esc_modal());
    assert_eq!(live.step_sim(1.0 / 30.0).0, 0);
    live.handle_event(&key(KeyCode::Escape, 0x1B));
    assert_eq!(live.ui.screen, UiScreen::InGame);

    // Touch driving routes through retail keyboard actions (normal gas 85%, boosted GAS+/BRK+
    // with Ctrl action 4, and non-inverted Left/Right steering without enabling analog mode).
    let (steer_r, brk_r, gas_r) = openkor_ui::touch_control_rects(1280.0, 720.0);
    let (brk_boost_r, gas_boost_r) = openkor_ui::touch_boost_rects(1280.0, 720.0);
    live.handle_touch(TouchEvent {
        id: 1,
        phase: AppTouchPhase::Started,
        x: gas_r.x + gas_r.w * 0.5,
        y: gas_r.y + gas_r.h * 0.5,
    });
    assert!(live.ui.touch_drive.gas > 0.5);
    assert_eq!(live.ui.touch_drive.brake, 0.0);
    assert!(!live.ui.touch_drive.boost);
    assert!(!live.host.world.core.player_view.engine_key_auto_6d205c);
    assert_eq!(live.host.env.input.action_pressed(0), 1);
    assert_eq!(live.host.env.input.action_pressed(4), 0);

    // Slide onto GAS+ -> enables Ctrl boost (action 4) alongside gas (action 0)
    live.handle_touch(TouchEvent {
        id: 1,
        phase: AppTouchPhase::Moved,
        x: gas_boost_r.x + gas_boost_r.w * 0.5,
        y: gas_boost_r.y + gas_boost_r.h * 0.5,
    });
    assert!(live.ui.touch_drive.boost);
    assert_eq!(live.host.env.input.action_pressed(0), 1);
    assert_eq!(live.host.env.input.action_pressed(4), 1);
    live.handle_touch(TouchEvent {
        id: 1,
        phase: AppTouchPhase::Ended,
        x: 0.0,
        y: 0.0,
    });
    assert_eq!(live.host.env.input.action_pressed(0), 0);
    assert_eq!(live.host.env.input.action_pressed(4), 0);

    // Steer left (<) sets action 1 (left), steer right (>) sets action 2 (right)
    live.handle_touch(TouchEvent {
        id: 10,
        phase: AppTouchPhase::Started,
        x: steer_r.x + steer_r.w * 0.25,
        y: steer_r.y + steer_r.h * 0.5,
    });
    assert_eq!(live.host.env.input.action_pressed(1), 1);
    assert_eq!(live.host.env.input.action_pressed(2), 0);
    live.handle_touch(TouchEvent {
        id: 10,
        phase: AppTouchPhase::Moved,
        x: steer_r.x + steer_r.w * 0.75,
        y: steer_r.y + steer_r.h * 0.5,
    });
    assert_eq!(live.host.env.input.action_pressed(1), 0);
    assert_eq!(live.host.env.input.action_pressed(2), 1);
    live.handle_touch(TouchEvent {
        id: 10,
        phase: AppTouchPhase::Ended,
        x: 0.0,
        y: 0.0,
    });

    // BRK sets action 3 without boost; BRK+ sets action 3 + boost (action 4)
    live.handle_touch(TouchEvent {
        id: 2,
        phase: AppTouchPhase::Started,
        x: brk_r.x + brk_r.w * 0.5,
        y: brk_r.y + brk_r.h * 0.5,
    });
    assert!(live.ui.touch_drive.brake > 0.5);
    assert_eq!(live.ui.touch_drive.gas, 0.0);
    assert_eq!(live.host.env.input.action_pressed(3), 1);
    assert_eq!(live.host.env.input.action_pressed(4), 0);
    live.handle_touch(TouchEvent {
        id: 2,
        phase: AppTouchPhase::Moved,
        x: brk_boost_r.x + brk_boost_r.w * 0.5,
        y: brk_boost_r.y + brk_boost_r.h * 0.5,
    });
    assert_eq!(live.host.env.input.action_pressed(3), 1);
    assert_eq!(live.host.env.input.action_pressed(4), 1);
    live.handle_touch(TouchEvent {
        id: 2,
        phase: AppTouchPhase::Ended,
        x: 0.0,
        y: 0.0,
    });
    assert!(!live.ui.touch_drive.active);
    assert_eq!(live.host.env.input.action_pressed(3), 0);
    assert_eq!(live.host.env.input.action_pressed(4), 0);

    // Regression: holding GAS while pressing Escape (Android Back) to open EscMenu must clear
    // touch_driving immediately so gas never sticks when the finger lifts inside the modal.
    live.handle_touch(TouchEvent {
        id: 20,
        phase: AppTouchPhase::Started,
        x: gas_r.x + gas_r.w * 0.5,
        y: gas_r.y + gas_r.h * 0.5,
    });
    assert_eq!(live.host.env.input.action_pressed(0), 1);
    live.handle_event(&key(KeyCode::Escape, 0x1B));
    assert!(live.ui.screen.is_esc_modal());
    assert_eq!(live.host.env.input.action_pressed(0), 0);
    live.handle_touch(TouchEvent {
        id: 20,
        phase: AppTouchPhase::Ended,
        x: gas_r.x + gas_r.w * 0.5,
        y: gas_r.y + gas_r.h * 0.5,
    });
    live.handle_event(&key(KeyCode::Escape, 0x1B));
    assert_eq!(live.ui.screen, UiScreen::InGame);
    assert_eq!(live.host.env.input.action_pressed(0), 0);

    // ApplyOptions mute stays muted when toggling unrelated HUD option
    let mut opts = live.ui.options.clone();
    let orig_auto_gb = opts.auto_gearbox;
    opts.muted = true;
    live.execute_ui_actions(vec![UiAction::ApplyOptions(opts.clone())]);
    assert!(live.audio.is_muted());
    opts.show_hud = false;
    live.execute_ui_actions(vec![UiAction::ApplyOptions(opts.clone())]);
    assert!(live.audio.is_muted());

    // ApplyOptions updates the active player cab's automatic gearbox immediately (`RaceStart_ApplyCar`)
    let pcab = live
        .host
        .world
        .core
        .vehicles
        .get(pcar)
        .and_then(|v| v.cab)
        .expect("player cab");
    opts.auto_gearbox = false;
    live.execute_ui_actions(vec![UiAction::ApplyOptions(opts.clone())]);
    assert_eq!(live.host.env.input.auto_gearbox, 0);
    assert_eq!(
        live.host
            .world
            .core
            .cabs
            .get(pcab)
            .unwrap()
            .drivetrain
            .auto_gearbox_7188,
        0
    );
    opts.auto_gearbox = orig_auto_gb;
    live.execute_ui_actions(vec![UiAction::ApplyOptions(opts)]);
    assert_eq!(live.host.env.input.auto_gearbox, i32::from(orig_auto_gb));
    assert_eq!(
        live.host
            .world
            .core
            .cabs
            .get(pcab)
            .unwrap()
            .drivetrain
            .auto_gearbox_7188,
        i32::from(orig_auto_gb)
    );

    // DevMenu toggle (`F11`) & close
    live.handle_event(&key(KeyCode::F11, 0x7A));
    assert!(live.ui.dev_menu.open);
    live.handle_event(&key(KeyCode::F11, 0x7A));
    assert!(!live.ui.dev_menu.open);

    live.shutdown(None);
}

#[test]
fn cab_gauges_and_retail_hud_preserve_oracle_invariance() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = game_dir();
    if !dir.join("ENV").join("ap.b3d").is_file() {
        return;
    }
    let Ok(mut engine) =
        openkor_render::RenderEngine::new_offscreen(openkor_render::RenderConfig {
            width: 1280,
            height: 720,
            force_fallback_adapter: false,
            vsync: false,
            msaa_samples: 1,
            render_scale: 1.0,
            auto_render_scale: false,
        })
    else {
        return;
    };
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            start_in_menu: false,
            show_mirror: true,
            ..LiveGameConfig::default()
        },
    )
    .expect("open retail game");
    assert_eq!(live.ui.mess.len(), 310);

    // Press gas briefly so speed/RPM/cab gauge angles are nonzero
    if let Some(vk) = live.host.env.input.resolve_vk_for_action(0) {
        live.host.env.input.set_key(usize::from(vk), true);
    }
    for _ in 0..30 {
        live.step_one_fixed_frame();
    }
    // Queue a Russian radio message into pager for visual verification
    live.pager_state = RadioPagerState {
        current_text: live.ui.mess.get_utf8(73).to_owned(),
        scroll_chars: 12,
        visible: true,
    };

    let snap_before = live.host.oracle_frame_snapshot(30, false);
    let tacho_node = live.host.env.scene.graph.find_by_name("ZilTachoSpace");
    let speed_node = live.host.env.scene.graph.find_by_name("ZilSpeedSpace");
    let fuel_node = live.host.env.scene.graph.find_by_name("ZilFuelArrowSpace");
    let tacho_before = tacho_node.and_then(|n| live.host.env.scene.graph.node_local_matrix(n));
    let speed_before = speed_node.and_then(|n| live.host.env.scene.graph.node_local_matrix(n));
    let fuel_before = fuel_node.and_then(|n| live.host.env.scene.graph.node_local_matrix(n));

    let dump_dir = std::env::var_os("HT2_DUMP_HUD_DIR").map(PathBuf::from);
    let dump_frame = |eng: &mut openkor_render::RenderEngine, name: &str| {
        if let Some(ref d) = dump_dir {
            let _ = std::fs::create_dir_all(d);
            eng.flush();
            let mut rgba = vec![0u8; 1280 * 720 * 4];
            if eng
                .readback(
                    openkor_render::ReadbackSource::Scene,
                    None,
                    &mut rgba,
                    1280,
                    720,
                    1280 * 4,
                    openkor_render::ReadbackFormat::Rgba8,
                )
                .is_ok()
            {
                let mut ppm = Vec::with_capacity(32 + 1280 * 720 * 3);
                ppm.extend_from_slice(b"P6\n1280 720\n255\n");
                for px in rgba.as_chunks::<4>().0 {
                    ppm.extend_from_slice(&px[..3]);
                }
                let _ = std::fs::write(d.join(name), ppm);
            }
        }
    };

    // 1. Default Cab + retail top bar + mirror + pager
    live.render(&mut engine, 0.0).expect("render cab+hud");
    dump_frame(&mut engine, "cab_hud.ppm");

    // 2. F1 Help
    live.ui.hud.toggle_f1();
    live.render(&mut engine, 0.0).expect("render f1");
    dump_frame(&mut engine, "f1_help.ppm");

    // 3. F2 Rating
    live.ui.hud.toggle_f2();
    live.render(&mut engine, 0.0).expect("render f2");
    dump_frame(&mut engine, "f2_rating.ppm");

    // 4. F3 Status + upgrade schematic
    live.ui.hud.toggle_f3();
    live.render(&mut engine, 0.0).expect("render f3");
    dump_frame(&mut engine, "f3_status.ppm");
    live.ui.hud.toggle_f3();

    // 5. Full Map
    live.ui.hud.cycle_map();
    live.render(&mut engine, 0.0).expect("render full_map");
    dump_frame(&mut engine, "full_map.ppm");

    // 6. Minimap
    live.ui.hud.cycle_map();
    live.render(&mut engine, 0.0).expect("render minimap");
    dump_frame(&mut engine, "minimap.ppm");

    // Unconditional restore check for all 3D cab gauge needles + Oracle snapshot bit-exactness
    assert_eq!(
        tacho_node.and_then(|n| live.host.env.scene.graph.node_local_matrix(n)),
        tacho_before
    );
    assert_eq!(
        speed_node.and_then(|n| live.host.env.scene.graph.node_local_matrix(n)),
        speed_before
    );
    assert_eq!(
        fuel_node.and_then(|n| live.host.env.scene.graph.node_local_matrix(n)),
        fuel_before
    );
    let snap_after = live.host.oracle_frame_snapshot(30, false);
    assert_eq!(
        snap_after, snap_before,
        "3D cab gauges + retail HUD/map rendering must leave Oracle snapshot bit-identical"
    );
    live.shutdown(Some(&mut engine));
}

#[test]
fn retail_menus_loading_esc_and_f1_pause_render_and_capture_thumbnail() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = game_dir();
    if !dir.join("LOAD.RES").is_file() || !dir.join("ENV").join("ap.b3d").is_file() {
        return;
    }
    let Ok(mut engine) =
        openkor_render::RenderEngine::new_offscreen(openkor_render::RenderConfig {
            width: 1280,
            height: 720,
            force_fallback_adapter: false,
            vsync: false,
            msaa_samples: 1,
            render_scale: 1.0,
            auto_render_scale: false,
        })
    else {
        return;
    };
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        Arc::clone(&vfs),
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            start_in_menu: true,
            show_mirror: true,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("open retail menu session");

    let dump_dir = std::env::var_os("HT2_DUMP_MENU_DIR").map(PathBuf::from);
    let dump_frame = |eng: &mut openkor_render::RenderEngine, name: &str| {
        eng.flush();
        let mut rgba = vec![0u8; 1280 * 720 * 4];
        eng.readback(
            ReadbackSource::Scene,
            None,
            &mut rgba,
            1280,
            720,
            1280 * 4,
            ReadbackFormat::Rgba8,
        )
        .expect("readback");
        if let Some(ref d) = dump_dir {
            let _ = std::fs::create_dir_all(d);
            let mut ppm = Vec::with_capacity(32 + 1280 * 720 * 3);
            ppm.extend_from_slice(b"P6\n1280 720\n255\n");
            for px in rgba.as_chunks::<4>().0 {
                ppm.extend_from_slice(&px[..3]);
            }
            let _ = std::fs::write(d.join(name), ppm);
        }
        // Verify center 4:3 region has visible non-black pixels
        (180..540)
            .flat_map(|y| (320..960).map(move |x| (x, y)))
            .any(|(x, y)| {
                let o = (y * 1280 + x) * 4;
                rgba[o] > 15 || rgba[o + 1] > 15 || rgba[o + 2] > 15
            })
    };

    // 1. All 7 Front-End screens + tooltip + popup + Loading
    live.render(&mut engine, 0.0).unwrap();
    assert!(dump_frame(&mut engine, "01_main_menu.ppm"));

    // Hover over SinglePlayer ring button (102) for > 500 ms to render retail black-font tooltip
    live.ui.menu_ptr.pos = (650.0, 140.0);
    live.ui.tooltip.set_hovered(Some(102));
    live.ui.tick(650.0);
    live.render(&mut engine, 0.0).unwrap();
    assert!(dump_frame(&mut engine, "01b_main_menu_tooltip.ppm"));
    live.ui.tooltip.set_hovered(None);

    // Multiplayer 64-bit notice popup (`p\MenuPopupA2.msk` + `p\2ok` at `(350, 345)`)
    live.ui.screen = UiScreen::MainMenu {
        selected_ring: 5,
        notice: Some("Сетевая игра (DirectPlay 4) недоступна в 64-разрядной версии.".to_owned()),
    };
    live.render(&mut engine, 0.0).unwrap();
    assert!(dump_frame(&mut engine, "01c_main_menu_popup.ppm"));
    live.ui.screen = UiScreen::MainMenu {
        selected_ring: 4,
        notice: None,
    };

    let prof = live.ui.default_profile.clone();
    let drv = live.ui.active_driver.clone();
    live.ui.screen = UiScreen::open_single_player(vfs.as_ref(), &drv, &prof, &live.ui.options);
    live.render(&mut engine, 0.0).unwrap();
    assert!(dump_frame(&mut engine, "02_single_player.ppm"));

    live.ui.screen = UiScreen::open_driver_choice(vfs.as_ref(), &drv, &live.ui.options);
    live.render(&mut engine, 0.0).unwrap();
    assert!(dump_frame(&mut engine, "03_driver_choice.ppm"));

    live.ui.screen = UiScreen::GraphicsOptions {
        saved_res: live.ui.options.gfx_res_flag,
        saved_quality: live.ui.options.gfx_quality,
        saved_detail: live.ui.options.gfx_detail,
        saved_openkor: Box::new(live.ui.options.openkor),
        saved_cli_shadow: Box::new(live.ui.options.openkor_cli_shadow),
        selected: 0,
        scroll: 0,
    };
    live.render(&mut engine, 0.0).unwrap();
    assert!(dump_frame(&mut engine, "04_graphics_options.ppm"));

    live.ui.screen = UiScreen::open_controls(live.ui.active_keys, live.ui.active_alt_keys);
    live.render(&mut engine, 0.0).unwrap();
    assert!(dump_frame(&mut engine, "05_controls.ppm"));

    live.ui.screen = UiScreen::open_records(vfs.as_ref(), &live.ui.mess, &live.ui.options);
    live.render(&mut engine, 0.0).unwrap();
    assert!(dump_frame(&mut engine, "06_records.ppm"));

    live.ui.screen = UiScreen::ExitConfirm { selected: 0 };
    live.render(&mut engine, 0.0).unwrap();
    assert!(dump_frame(&mut engine, "07_exit_confirm.ppm"));

    // 2. Loading screen -> dynamic weighted CPU + GPU load advancing progress across frames
    live.execute_ui_actions(vec![UiAction::StartNewGame {
        driver_name: drv.clone(),
        options: SinglePlayerStartOptions::default(),
    }]);
    assert!(live.ui.screen.is_loading());
    let mut seen_progress: Vec<f32> = Vec::new();
    for _ in 0..256 {
        live.render(&mut engine, 0.0).unwrap();
        if let UiScreen::Loading { progress, .. } = live.ui.screen {
            seen_progress.push(progress);
        }
        if seen_progress.len() == 1 {
            assert!(dump_frame(&mut engine, "08_loading.ppm"));
        }
        let _ = live.step_sim(1.0 / 60.0);
        if live.ui.screen == UiScreen::InGame {
            break;
        }
    }
    let distinct_increases = seen_progress
        .windows(2)
        .filter(|w| w[1] > w[0] + 1e-4)
        .count();
    assert!(
        seen_progress.len() >= 4
            && seen_progress.windows(2).all(|w| w[1] >= w[0])
            && distinct_increases >= 4
            && (*seen_progress.last().unwrap_or(&0.0) - 1.0).abs() < 1e-4,
        "loading progress bar must advance monotonically across >=4 checkpoints to 1.0, got {seen_progress:?}"
    );
    assert!(live.world_loaded);
    assert_eq!(live.ui.screen, UiScreen::InGame);
    for _ in 0..10 {
        live.step_one_fixed_frame();
    }

    // 3. F1 paused overlay over GrabbedScene (without manual pause banner)
    live.ui.hud.toggle_f1();
    live.render(&mut engine, 0.0).unwrap();
    assert!(engine.has_grabbed_scene());
    assert!(dump_frame(&mut engine, "09_f1_paused.ppm"));
    live.ui.hud.close_side_panels();

    // 4. ESC Main / Save / Sound / Controls over GrabbedScene + quantized 72×54 thumbnail
    live.ui.screen = UiScreen::EscMenu { selected: 0 };
    live.render(&mut engine, 0.0).unwrap();
    assert!(
        live.cached_esc_thumbnail
            .as_ref()
            .is_some_and(|p| p.len() == THUMB_WIDTH * THUMB_HEIGHT),
        "ESC open must capture 72×54 quantized thumbnail"
    );
    assert!(dump_frame(&mut engine, "10_esc_main.ppm"));

    live.ui.screen = UiScreen::open_esc_save(vfs.as_ref(), &prof, 0, &live.ui.mess);
    live.render(&mut engine, 0.0).unwrap();
    assert!(dump_frame(&mut engine, "11_esc_save.ppm"));

    live.ui.screen = UiScreen::EscSound {
        saved_sfx: live.ui.options.sfx_vol,
        saved_music: live.ui.options.music_vol,
        saved_engine: live.ui.options.engine_vol,
        saved_skid: live.ui.options.skid_vol,
        selected: 0,
    };
    live.render(&mut engine, 0.0).unwrap();
    assert!(dump_frame(&mut engine, "12_esc_sound.ppm"));

    live.ui.screen = UiScreen::EscControls {
        saved_sens: live.ui.options.steer_sens,
        saved_center: live.ui.options.steer_center,
        saved_force: live.ui.options.ffb_force,
        saved_autgb: live.ui.options.auto_gearbox,
        selected: 0,
    };
    live.render(&mut engine, 0.0).unwrap();
    assert!(dump_frame(&mut engine, "13_esc_controls.ppm"));

    // 5. Switch to external chase camera + inspect front 3/4 view to verify blue ZIL skin
    live.ui.screen = UiScreen::InGame;
    let pcar = live
        .host
        .world
        .core
        .player_view
        .validated_player_car(&live.host.world.core.vehicles)
        .expect("player car");
    let psub = live
        .host
        .world
        .core
        .vehicles
        .get(pcar)
        .expect("player vehicle")
        .sub_model_20396;
    assert_eq!(psub, 1, "starting ZIL must have sub_model=1 (blue paint)");
    live.execute_ui_actions(vec![UiAction::ToggleCameraMode]);
    for _ in 0..4 {
        live.step_one_fixed_frame();
    }
    // Position FreeCam in front-left of player ZIL to visually verify blue cab + hood
    if let Some(body) = live
        .host
        .world
        .core
        .vehicles
        .get(pcar)
        .and_then(|v| live.host.world.core.fleet.get(v.body))
    {
        let m = body.item.mat692.mul_mat(&body.item.mat500);
        let pos = Vec3::new(m.m[9], m.m[10], m.m[11]);
        let fwd = Vec3::new(m.m[3], m.m[4], m.m[5]);
        let right = Vec3::new(m.m[0], m.m[1], m.m[2]);
        let cam_p = pos + fwd * 9.5 - right * 4.5 + Vec3::new(0.0, 0.0, 2.2);
        let look = (pos + Vec3::new(0.0, 0.0, 1.3) - cam_p).normalized();
        live.free_cam.active = true;
        live.free_cam.pos = cam_p;
        live.free_cam.yaw = (-look.x).atan2(look.y);
        live.free_cam.pitch = look.z.asin();
    }
    live.render(&mut engine, 0.0).unwrap();
    assert!(dump_frame(&mut engine, "14_chase_blue_zil.ppm"));
    live.free_cam.active = false;

    // 6. Verify 911 recovery emits retail pager message (`mess[9]`) and starts pager scrolling
    live.execute_ui_actions(vec![UiAction::Call911Recovery]);
    assert!(
        !live.pager_queue.is_empty(),
        "911 recovery must enqueue retail fee message onto pager"
    );
    live.tick_radio_pager(0.05);
    assert!(live.pager_state.visible);
    assert!(
        live.pager_state.current_text.contains("$1000")
            || live.pager_state.current_text.contains("1000"),
        "911 pager message should contain fee: {:?}",
        live.pager_state.current_text
    );

    live.shutdown(Some(&mut engine));
}

#[test]
fn truck_ini_roundtrip_and_utc_thumb_date_math() {
    let vfs = openkor_vfs::MemoryVfs::new();
    let opts = UiOptions {
        driver_logo: 5,
        driver_photo: 22,
        sp: SinglePlayerStartOptions {
            arcade: true,
            start_car: true,
            traffic: 80,
            day_length: 25,
            weather: 90,
        },
        gfx_res_flag: 64,
        gfx_quality: 70,
        gfx_detail: 85,
        sfx_vol: 42,
        music_vol: 33,
        engine_vol: 55,
        skid_vol: 66,
        steer_sens: 48,
        steer_center: 61,
        ffb_force: 19,
        auto_gearbox: false,
        ..UiOptions::default()
    };

    save_truck_ini_options(&vfs, &opts, "Alex");

    let mut loaded = UiOptions::default();
    let mut drv = String::from("Default");
    load_truck_ini_options(&vfs, &mut loaded, &mut drv);
    assert_eq!(drv, "Alex");
    assert_eq!(loaded.driver_logo, 5);
    assert_eq!(loaded.driver_photo, 22);
    assert_eq!(loaded.sp, opts.sp);
    assert_eq!(loaded.gfx_res_flag, 64);
    assert_eq!(loaded.gfx_quality, 70);
    assert_eq!(loaded.gfx_detail, 85);
    assert_eq!(loaded.sfx_vol, 42);
    assert_eq!(loaded.music_vol, 33);
    assert_eq!(loaded.engine_vol, 55);
    assert_eq!(loaded.skid_vol, 66);
    assert_eq!(loaded.steer_sens, 48);
    assert_eq!(loaded.steer_center, 61);
    assert_eq!(loaded.ffb_force, 19);
    assert!(!loaded.auto_gearbox);

    // Leap day: 2024-02-29 23:59:58 UTC = 1709251198
    let leap = thumb_hdr_from_unix_secs(1_709_251_198);
    assert_eq!(leap.width, THUMB_WIDTH as u8);
    assert_eq!(leap.height, THUMB_HEIGHT as u8);
    assert_eq!(leap.year_mod100, 24);
    assert_eq!(leap.month, 2);
    assert_eq!(leap.day, 29);
    assert_eq!(leap.hour, 23);
    assert_eq!(leap.minute, 59);
    assert_eq!(leap.second, 58);

    // Epoch: 1970-01-01 00:00:00 UTC
    let epoch = thumb_hdr_from_unix_secs(0);
    assert_eq!((epoch.year_mod100, epoch.month, epoch.day), (70, 1, 1));

    // Quickload slot resolution: primary (`mess[103]`) > `QSAVE` > legacy `quicksave` > None.
    let qvfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::MemoryVfs::new());
    let dummy_streams = openkor_world::pl1_save::Pl1SaveStreams {
        xai_bytes: Vec::new(),
        env: openkor_formats::wire::truck::Pl1TimeStream::default(),
        stat: openkor_world::pl1_save::Pl1GameState::default(),
        resources: openkor_world::resource_table::WorldResourceTable::default(),
        thumbnail: None,
        okor_veh: None,
    };
    assert_eq!(
        resolve_quickload_slot_in_vfs(&qvfs, "missing.pl1", "Б.СОХР"),
        None
    );
    let p = Pl1Profile::create(Arc::clone(&qvfs), "Test.pl1").unwrap();
    assert_eq!(
        resolve_quickload_slot_in_vfs(&qvfs, "Test.pl1", "Б.СОХР"),
        None
    );
    p.write_save("quicksave", &dummy_streams).unwrap();
    assert_eq!(
        resolve_quickload_slot_in_vfs(&qvfs, "Test.pl1", "Б.СОХР").as_deref(),
        Some("quicksave")
    );
    p.write_save("QSAVE", &dummy_streams).unwrap();
    assert_eq!(
        resolve_quickload_slot_in_vfs(&qvfs, "Test.pl1", "Б.СОХР").as_deref(),
        Some("QSAVE")
    );
    p.write_save("Б.СОХР", &dummy_streams).unwrap();
    assert_eq!(
        resolve_quickload_slot_in_vfs(&qvfs, "Test.pl1", "Б.СОХР").as_deref(),
        Some("Б.СОХР")
    );
}

#[test]
fn driver_switch_to_controls_reloads_bindings_and_failed_esc_save_keeps_world() {
    let vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::MemoryVfs::new());
    // Pre-seed TRUCK.INI with DriverA
    let init_opts = UiOptions {
        sfx_vol: 60,
        ..UiOptions::default()
    };
    save_truck_ini_options(vfs.as_ref(), &init_opts, "DriverA");

    // Give DriverA a custom $dev_000 binding ('J' for steer left)
    let prof_a = Pl1Profile::create(Arc::clone(&vfs), "DriverA.pl1").unwrap();
    let mut kb_a = KeyBindings376::default();
    kb_a.primary_keys[1] = i32::from(b'J');
    prof_a
        .write_device_bindings(
            PL1_STREAM_DEV_000,
            &Pl1DeviceBindings {
                raw_header: NamedStreamHdr256::default(),
                bindings: kb_a,
            },
        )
        .unwrap();

    let mut host = NativeWorldHost::new(Arc::clone(&vfs));
    let mut active_driver = "Driver".to_owned();
    let mut ui = UiController::new(true, "Driver.pl1");
    load_truck_ini_options(vfs.as_ref(), &mut ui.options, &mut active_driver);
    ui.active_driver = active_driver.clone();
    ui.default_profile = format!("{active_driver}.pl1");
    let _ = host.load_profile_bindings(&ui.default_profile);
    sync_ui_keybindings(
        &host.env.input.bindings,
        &mut ui.active_keys,
        &mut ui.active_alt_keys,
    );
    let cfg = LiveGameConfig {
        driver_name: active_driver,
        quicksave_profile: ui.default_profile.clone(),
        start_in_menu: true,
        silent_audio: true,
        music_enabled: false,
        ..LiveGameConfig::default()
    };
    let mut live = LiveGameSession {
        host,
        renderer: LiveWorldRenderer::new(false),
        ui,
        ui_renderer: None,
        audio: WorldAudioPresenter::init_with_silent_fallback(DEFAULT_SAMPLE_RATE, true),
        gamepads: GamepadManager::new(true),
        free_cam: FreeCamState::default(),
        photo_mode: PhotoModeState::default(),
        achievements: openkor_ui::AchievementTracker::default(),
        steam_bridge: SteamBridgeClient::disabled(),
        active_cutscene: None,
        last_stream_cam_pos: None,
        config: cfg,
        sim_accum: 0.0,
        sim_now_ms: 0.0,
        sim_frame_count: 0,
        world_loaded: false,
        paused: false,
        should_quit: false,
        windscreen: WindscreenRainState::new(),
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
        pending_one_frame_vks: Vec::new(),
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
        last_applied_video_flag: 32,
        last_applied_fullscreen: false,
        persisted_fullscreen: false,
        pending_screenshot: false,
        controller_profile: ControllerProfile::default(),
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
        pacing: PresentationPacing::default(),
        pending_pacing_update: None,
        pending_msaa_update: None,
        pending_render_scale_update: None,
        pending_shadow_quality_update: None,
        pending_reflection_quality_update: None,
        pending_post_process_update: None,
        pending_atmospheric_fog_update: None,
        pending_render_debug_view: None,
        pending_render_debug_mask: None,
        cli_render_debug_mask: 0,
        cli_magenta_clear_mode: false,
        pending_magenta_clear_mode: None,
        benchmark_clean_overlays: false,
        pending_dev_pass_bypass: None,
        profiler: crate::live_game::FrameProfiler::new(),
        pending_reload_materials: false,
        dev_cabin_auto_reload: false,
        dev_cabin_auto_reload_accum_secs: 0.0,
        msaa_synced_from_engine: false,
        last_render_alpha: 1.0,
        in_step_sim: false,
        install_movie_dir: None,
        active_movie: None,
        deferred_new_game: None,
        stale_movie_textures: Vec::new(),
        pending_stale_cluster_unload: false,
        mp: MpLiveRuntime::default(),
    };
    assert_eq!(live.config.quicksave_profile, "DriverA.pl1");
    assert_eq!(live.ui.active_keys[1], b'J');

    // Switching from DriverChoice -> Controls to brand-new DriverB must refresh Controls
    // to retail defaults rather than keeping DriverA's 'J'.
    live.ui.screen = UiScreen::open_controls(live.ui.active_keys, live.ui.active_alt_keys);
    live.execute_ui_actions(vec![UiAction::SaveDriverProfile {
        driver_name: "DriverB".to_owned(),
        logo_idx: 0,
        photo_idx: 0,
    }]);
    assert_eq!(live.config.quicksave_profile, "DriverB.pl1");
    let defaults = openkor_world::native_host::KeyInputState::retail_default_bindings();
    let default_left = defaults.primary_keys[1] as u8;
    assert_eq!(default_left, 0x25);
    assert_eq!(live.ui.active_keys[1], default_left);
    assert_eq!(live.ui.active_keys[5], b'A');
    assert_eq!(live.ui.active_keys[6], b'Z');
    if let UiScreen::Controls { keys, .. } = &live.ui.screen {
        assert_eq!(
            keys[1], default_left,
            "Controls screen must refresh on DriverChoice switch"
        );
    } else {
        panic!("expected Controls screen");
    }

    // Failed SaveGame with after_save=2 must NOT quit or unload world
    live.world_loaded = true;
    live.ui.screen = UiScreen::open_esc_save(vfs.as_ref(), "DriverB.pl1", 2, &live.ui.mess);
    // Empty save_name triggers CFBF/save error
    live.execute_ui_actions(vec![UiAction::SaveGame {
        profile_path: "".to_owned(),
        save_name: "".to_owned(),
        after_save: 2,
    }]);
    assert!(!live.should_quit, "failed Save & Exit must never quit");
    assert!(
        live.world_loaded,
        "failed Save & Exit must never unload world"
    );
    assert!(matches!(live.ui.screen, UiScreen::EscSave { .. }));

    // Opening EscMenu while manually paused must clear manual pause
    live.paused = true;
    live.host.env.paused = true;
    live.ui.screen = UiScreen::EscMenu { selected: 0 };
    live.execute_ui_actions(vec![UiAction::SetPaused(true)]);
    assert!(
        !live.paused,
        "entering EscMenu must clear manual pause banner"
    );
    assert!(!live.host.env.paused);

    live.shutdown(None);
}

#[test]
fn windscreen_rain_drops_and_wipers_sweep_and_clear() {
    let mut ws = WindscreenRainState::new();
    assert_eq!(ws.wipers_off, 1);
    assert!(!ws.show_glass());
    assert_eq!(ws.wet_pixel_count(), 0);

    // Step 2 seconds of rain (`wave = 0.9`) at 30 Hz without wipers -> glass activates & gets wet.
    for _ in 0..60 {
        let played = ws.step(1.0 / 30.0, 0.9, false, 10.0, 5.0, true);
        assert!(!played, "wipers are OFF so wipersSound must not play");
    }
    assert!(ws.show_glass(), "GlassKey must be enabled while raining");
    let wet_before = ws.wet_pixel_count();
    assert!(
        wet_before > 100,
        "expected visible raindrops on 256x256 windshield, got {wet_before}"
    );

    // Toggle wipers ON (`W`), step half a sweep -> wiper rotates and clears raindrops + plays sound.
    ws.toggle_wipers();
    assert_eq!(ws.wipers_off, 0);
    let mut sound_triggered = false;
    let mut min_rot = 0.0_f32;
    for _ in 0..30 {
        if ws.step(1.0 / 30.0, 0.9, false, 10.0, 0.0, true) {
            sound_triggered = true;
        }
        min_rot = min_rot.min(ws.wiper_rot_y());
    }
    assert!(
        sound_triggered,
        "wipers stroke must trigger wipersSound in cab view"
    );
    assert!(
        min_rot < -1.0,
        "wipers must sweep through negative Y rotation, got min_rot={min_rot}"
    );

    // Stop rain and keep sweeping -> windshield wipes and dries cleanly.
    for _ in 0..550 {
        let _ = ws.step(1.0 / 30.0, 0.2, false, 10.0, 0.0, true);
    }
    assert!(
        !ws.show_glass(),
        "windshield must dry and hide GlassKey after rain stops"
    );
}

#[test]
fn retail_rain_splashes_windshield_and_wipers_render_cleanly() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = game_dir();
    if !dir.join("COMMON").join("CABINES.B3D").is_file() {
        return;
    }
    let Ok(mut engine) =
        openkor_render::RenderEngine::new_offscreen(openkor_render::RenderConfig {
            width: 1024,
            height: 576,
            force_fallback_adapter: false,
            vsync: false,
            msaa_samples: 1,
            render_scale: 1.0,
            auto_render_scale: false,
        })
    else {
        return;
    };
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            driver_name: "Driver".to_owned(),
            start_in_menu: false,
            silent_audio: true,
            music_enabled: false,
            show_mirror: true,
            ..LiveGameConfig::default()
        },
    )
    .expect("open retail game");
    // `wave_scale = 0.0` yields `wave_value(0.0) == 1.0` (heavy retail rain) during daytime.
    live.host.world.core.weather.state.wave_scale = 0.0;
    for _ in 0..45 {
        live.step_one_fixed_frame();
    }
    assert!(live.windscreen.show_glass());
    assert!(live.windscreen.wet_pixel_count() > 80);

    for _ in 0..10 {
        live.step_one_fixed_frame();
        let _ = live.render(&mut engine, 0.0).unwrap();
    }
    let dump_dir = std::env::var("HT2_RAIN_SMOKE_DIR").ok();
    let dump_ppm = |eng: &mut RenderEngine, name: &str| {
        if let Some(ref out_dir) = dump_dir {
            let (w, h) = eng.scene_size();
            let mut rgba = vec![0u8; (w * h * 4) as usize];
            if eng
                .readback(
                    ReadbackSource::Scene,
                    None,
                    &mut rgba,
                    w,
                    h,
                    (w * 4) as usize,
                    ReadbackFormat::Rgba8,
                )
                .is_ok()
            {
                let mut out = Vec::with_capacity(32 + (w * h * 3) as usize);
                out.extend_from_slice(format!("P6\n{w} {h}\n255\n").as_bytes());
                for px in rgba.as_chunks::<4>().0 {
                    out.extend_from_slice(&px[0..3]);
                }
                let _ = std::fs::create_dir_all(out_dir);
                let _ = std::fs::write(std::path::Path::new(out_dir).join(name), out);
            }
        }
    };
    dump_ppm(&mut engine, "01_rain_wet_glass.ppm");

    // Press `W` to start wipers, advance mid-stroke, and capture sweeping wiper blade.
    let mk_key = |code, vk, pressed| AppEvent::Key {
        code,
        vk,
        pressed,
        repeat: false,
        cp1251_char: 0,
        modifiers: crate::event::Modifiers::default(),
    };
    live.handle_event(&mk_key(KeyCode::W, 0x57, true));
    live.handle_event(&mk_key(KeyCode::W, 0x57, false));
    for _ in 0..14 {
        live.step_one_fixed_frame();
        let _ = live.render(&mut engine, 0.0).unwrap();
    }
    assert!(
        live.windscreen.wiper_rot_y() < -0.5,
        "wiper must be actively sweeping across windshield"
    );
    dump_ppm(&mut engine, "02_rain_wipers_midstroke.ppm");
    live.shutdown(Some(&mut engine));
}

#[test]
fn windscreen_glass_env_capture_throttles_to_30hz_and_recaptures_on_transitions() {
    let mut ws = WindscreenRainState::new();
    let tex_a = TextureId::from_parts(1, 1);
    let tex_b = TextureId::from_parts(1, 2);

    // Dry windshield never captures.
    assert!(!ws.show_glass());
    assert!(!ws.should_capture_glass_env(tex_a));

    // Wetting triggers immediate capture on frame 0.
    ws.flags = 8;
    assert!(ws.should_capture_glass_env(tex_a));
    // If capture fails (last_env_capture not recorded), next render retries immediately.
    assert!(ws.should_capture_glass_env(tex_a));

    // Record successful capture at frame_counter = 10 -> skips on same tick (120 FPS second
    // render) and after 1 sim tick (11), then recaptures at +2 sim ticks (12 -> 30 Hz).
    ws.frame_counter = 10;
    ws.last_env_capture = Some((tex_a, 10));
    assert!(!ws.should_capture_glass_env(tex_a));
    ws.frame_counter = 11;
    assert!(!ws.should_capture_glass_env(tex_a));
    ws.frame_counter = 12;
    assert!(ws.should_capture_glass_env(tex_a));

    // Generational TextureId swap (cab change / clear_gpu_assets) recaptures immediately.
    ws.last_env_capture = Some((tex_a, 12));
    assert!(!ws.should_capture_glass_env(tex_a));
    assert!(ws.should_capture_glass_env(tex_b));

    // Wrapping u32 frame_counter still paces at >= 2 ticks.
    ws.frame_counter = u32::MAX;
    ws.last_env_capture = Some((tex_a, u32::MAX));
    ws.frame_counter = 0;
    assert!(!ws.should_capture_glass_env(tex_a));
    ws.frame_counter = 1;
    assert!(ws.should_capture_glass_env(tex_a));

    // Off-cab drying in `step()` clears `last_env_capture` so re-wetting captures immediately.
    ws.frame_counter = 4; // increments to 5 (multiple of 5 -> dry tick executes)
    ws.flags = 8 | 32;
    ws.dry_steps = 1;
    ws.alpha_buf.fill(0);
    ws.last_env_capture = Some((tex_a, 5));
    let _ = ws.step(1.0 / 60.0, 0.0, false, 100.0, 0.0, false);
    assert!(!ws.show_glass());
    assert!(ws.last_env_capture.is_none());
    ws.flags = 8;
    assert!(ws.should_capture_glass_env(tex_a));

    // `reset()` clears `last_env_capture`.
    ws.last_env_capture = Some((tex_a, ws.frame_counter));
    ws.reset();
    ws.flags = 8;
    assert!(ws.should_capture_glass_env(tex_a));
}

#[test]
fn retail_4d_2b4_economy_f4_f5_gas_service_endgame_and_devmenu_render_cleanly() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = game_dir();
    if !dir.join("ENV").join("ap.b3d").is_file() {
        return;
    }
    let Ok(mut engine) =
        openkor_render::RenderEngine::new_offscreen(openkor_render::RenderConfig {
            width: 1280,
            height: 720,
            force_fallback_adapter: false,
            vsync: false,
            msaa_samples: 1,
            render_scale: 1.0,
            auto_render_scale: false,
        })
    else {
        return;
    };
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            start_in_menu: false,
            show_mirror: true,
            ..LiveGameConfig::default()
        },
    )
    .expect("open retail game");
    for _ in 0..5 {
        live.step_one_fixed_frame();
    }
    let dump_dir = std::env::var("HT2_4D2B4_SMOKE_DIR").ok();
    let dump_ppm = |eng: &mut RenderEngine, name: &str| {
        let (w, h) = eng.scene_size();
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        eng.readback(
            ReadbackSource::Scene,
            None,
            &mut rgba,
            w,
            h,
            (w * 4) as usize,
            ReadbackFormat::Rgba8,
        )
        .expect("readback");
        assert!(
            rgba.as_chunks::<4>()
                .0
                .iter()
                .any(|px| px[0] > 20 || px[1] > 20 || px[2] > 20),
            "{name} rendered all-black"
        );
        if let Some(ref out_dir) = dump_dir {
            let mut out = Vec::with_capacity(32 + (w * h * 3) as usize);
            out.extend_from_slice(format!("P6\n{w} {h}\n255\n").as_bytes());
            for px in rgba.as_chunks::<4>().0 {
                out.extend_from_slice(&px[0..3]);
            }
            let _ = std::fs::create_dir_all(out_dir);
            let _ = std::fs::write(std::path::Path::new(out_dir).join(name), out);
        }
    };

    // 1. Live-3D Filling Station (`BackGas.txr`)
    let gas = live.host.ui_gas_station_info();
    live.ui.economy = Some(EconomyDialog::open_refuel(&GasStationSnapshot {
        fuel_liters: gas.fuel_liters * 0.4,
        tank_cap: gas.tank_cap,
        price_per_liter: gas.price_per_liter,
        cash: gas.cash,
        in_gas_zone: true,
        stopped: true,
    }));
    let _ = live.render(&mut engine, 0.0).unwrap();
    dump_ppm(&mut engine, "01_gas_station.ppm");

    // 2. Live-3D Service Station (`BackService.txr` + `servtruck.txr`)
    live.ui.economy = Some(EconomyDialog::open_service());
    let _ = live.render(&mut engine, 0.0).unwrap();
    dump_ppm(&mut engine, "02_service_station.ppm");

    // 3. F4 Company / Exchange (`BackMy.txr`, frozen backdrop)
    live.cached_exchange = ExchangeScreenSnapshot {
        total_capital: 120_000,
        cash: 75_000,
        assets: 45_000,
        max_bar_value: 150_000.0,
        licences: 3,
        company_logo_idx: 2,
        is_licensed: true,
        drivers: vec![ExchangeDriverRow {
            player_id: 1,
            name: "Петров".to_owned(),
            skill_norm: 0.72,
            profit: 4500,
            vehicle_name: "КамАЗ-54115".to_owned(),
            photo_idx: 4,
            can_swap: true,
        }],
    };
    live.ui.economy = Some(EconomyDialog::open_exchange());
    let _ = live.render(&mut engine, 0.0).unwrap();
    dump_ppm(&mut engine, "03_f4_exchange.ppm");

    // 4. F5 CB Radio Channel Selector (`BackF5cbradio.msk`)
    let mafia_target = CbTargetSnapshot {
        class_idx: 1,
        variant: 1,
        player_id: 99,
        name: "Мафия".to_owned(),
        portrait_idx: 2,
        is_female: false,
        offer_disabled: [false; 4],
        offer_refusal_flag: [false; 4],
        offer_prices: [2500, 1500, 0, 0],
        can_order_truck: true,
    };
    live.cached_cb_targets = [None, Some(mafia_target.clone()), None, None, None];
    live.ui.economy = Some(EconomyDialog::open_cb_radio(&live.cached_cb_targets));
    let _ = live.render(&mut engine, 0.0).unwrap();
    dump_ppm(&mut engine, "04_f5_cbradio.ppm");

    // 5. F5 Mafia Conversation (`BackF5maf.msk`, Ask menu)
    live.ui.economy = Some(EconomyDialog::CbConversation {
        target: mafia_target.clone(),
        state: 1,
        state_timer_ms: 0.0,
        active_offer_idx: 0,
        active_offer_mask: 0,
        active_offer_price: 0,
        used_ask_buttons: [false; 4],
        truck_model_idx: 0,
        truck_color_idx: 0,
        nav_idx: None,
    });
    let _ = live.render(&mut engine, 0.0).unwrap();
    dump_ppm(&mut engine, "05_f5_mafia_conv.ppm");

    // 6. F5 Custom Truck Order Picker (`BackF5tru.msk` + `m16\Daf1.msk`)
    live.cached_cb_order = Some(CbVehicleOrderSnapshot {
        model_idx: 0,
        color_idx: 0,
        total_models: 27,
        total_colors: 4,
        mask_name: "m16\\Daf1.msk".to_owned(),
        preview_vfs_path: None,
        model_display_name: "DAF 95XF".to_owned(),
        power_hp: 430,
        payload_kg: 18_000,
        location: "Южный".to_owned(),
        order_fee: 4_000,
    });
    live.ui.economy = Some(EconomyDialog::CbConversation {
        target: mafia_target,
        state: 3,
        state_timer_ms: 0.0,
        active_offer_idx: 2,
        active_offer_mask: 4,
        active_offer_price: 0,
        used_ask_buttons: [false; 4],
        truck_model_idx: 0,
        truck_color_idx: 0,
        nav_idx: None,
    });
    let _ = live.render(&mut engine, 0.0).unwrap();
    dump_ppm(&mut engine, "06_f5_truck_order.ppm");

    // 7. End-Game Victory Viewer (`BackWin.txr` `noload` + `ow_*`)
    live.ui.economy = Some(EconomyDialog::open_end_game(EndGameMode::PlayerWin));
    let _ = live.render(&mut engine, 0.0).unwrap();
    dump_ppm(&mut engine, "07_endgame_win.ppm");

    // 8. Non-modal Warehouse Context Panel (`BackOrder.txr`) + Cyrillic 6-tab `dev_menu`
    live.ui.economy = None;
    live.cached_context_panel = Some(ContextPanelSnapshot::WarehouseOrder {
        town_sort_key: 1,
        bay: 2,
        cargo_name: "Продукты".to_owned(),
        illegal_name: None,
        destination: "Алмазный".to_owned(),
        reward: 5400,
        duration_secs: 420,
        weight_tons: 9.5,
        volume_m3: 24.0,
        fragility_pct: 90,
    });
    live.ui.dev_menu.open = true;
    live.ui.dev_menu.mini_hud = true;
    live.ui.dev_menu.tab = openkor_ui::DevMenuTab::Vehicles;
    let _ = live.render(&mut engine, 0.0).unwrap();
    dump_ppm(&mut engine, "08_warehouse_and_devmenu.ppm");

    live.shutdown(Some(&mut engine));
}

#[test]
fn project_world_to_screen_matches_d3d_y_forward_camera() {
    let (w, h) = (1280i32, 720i32);
    let proj_mat = build_perspective_proj(1.5, 1.125, false, Some(w as f32 / h as f32));
    let cam = VisibilityCamera {
        view_mat: Mat3x4::IDENTITY,
        proj_mat,
        viewport_width: w,
        viewport_height: h,
        near_z: 1.0,
        far_z: 2200.0,
        has_d3d_device: true,
        ..VisibilityCamera::default()
    };
    let root_view = PortalViewState::from_camera(&cam);
    let dev_vp = root_view.to_device_viewport(&root_view, [0, 0, w, h]);
    let (view_4x4, _) = build_d3d_camera_matrices(
        &root_view.cam_view_mat,
        &root_view.proj_mat,
        root_view.near_z,
        None,
    );

    // In HT2 world space, identity camera looks along +Y with +X right and +Z up.
    let (cx, cy) =
        project_world_to_screen(&view_4x4, &dev_vp.proj_4x4, [0.0, 20.0, 0.0], 1280.0, 720.0)
            .expect("point 20m ahead (+Y) must project on screen");
    assert!(
        (cx - 640.0).abs() < 2.0 && (cy - 360.0).abs() < 2.0,
        "point directly ahead must project to viewport center, got ({cx}, {cy})"
    );

    let (rx, uy) =
        project_world_to_screen(&view_4x4, &dev_vp.proj_4x4, [5.0, 20.0, 3.0], 1280.0, 720.0)
            .expect("point ahead-right-up must project on screen");
    assert!(rx > 640.0, "+X must project to the right of center: {rx}");
    assert!(uy < 360.0, "+Z must project above center: {uy}");

    assert!(
        project_world_to_screen(
            &view_4x4,
            &dev_vp.proj_4x4,
            [0.0, -20.0, 0.0],
            1280.0,
            720.0
        )
        .is_none(),
        "point behind camera (-Y) must be culled"
    );
}

#[test]
fn f3_first_place_bonus_uses_retail_1_5x_factor() {
    let base_price = 4000.0;
    let full_pay = openkor_ai::orders::order_pay(
        base_price,
        openkor_ai::orders::ORDER_KIND_STANDARD,
        0.0,
        true,
        openkor_ai::orders::OrderPricingConfig::RETAIL_DEFAULTS.bonus_factor,
    );
    assert!(
        (full_pay - 6000.0).abs() < 1e-6,
        "retail standard order first-place bonus must be 1.5x base price, got {full_pay}"
    );
}

#[test]
fn windscreen_rain_works_at_non_positive_altitude_and_stops_above_470m() {
    let mut ws = WindscreenRainState::new();
    for _ in 0..40 {
        ws.step(1.0 / 30.0, 0.9, false, -0.3, 15.0, true);
    }
    assert!(
        ws.show_glass() && !ws.flakes.is_empty(),
        "rain drops must accumulate even when car_z <= 0 (Gazelle/BMW/Patrol/valley roads)"
    );
    let mut snow_ws = WindscreenRainState::new();
    for _ in 0..40 {
        snow_ws.step(1.0 / 30.0, 0.9, false, 475.0, 15.0, true);
    }
    assert!(
        snow_ws.flakes.is_empty(),
        "rain must cut off above retail 470m mountain snow altitude"
    );
}

#[test]
fn side_mirror_projection_handles_close_cab_anchors_and_rects() {
    let (w, h) = (1280i32, 720i32);
    let proj_mat = build_perspective_proj(1.5, 1.125, false, Some(w as f32 / h as f32));
    let cam = VisibilityCamera {
        view_mat: Mat3x4::IDENTITY,
        proj_mat,
        viewport_width: w,
        viewport_height: h,
        near_z: 1.0,
        far_z: 2200.0,
        has_d3d_device: true,
        ..VisibilityCamera::default()
    };
    let root_view = PortalViewState::from_camera(&cam);
    let dev_vp = root_view.to_device_viewport(&root_view, [0, 0, w, h]);
    let (view_4x4, _) = build_d3d_camera_matrices(
        &root_view.cam_view_mat,
        &root_view.proj_mat,
        root_view.near_z,
        None,
    );
    // Close side-mirror anchor 0.65m ahead (< near_z = 1.0) must still project cleanly.
    let (fx, fy) = project_world_to_screen_min_w(
        &view_4x4,
        &dev_vp.proj_4x4,
        [-0.45, 0.65, 0.0],
        1280.0,
        720.0,
        0.15,
    )
    .expect("close side mirror anchor must project");
    let (l_frame, l_glass, l_unclipped, l_asset) =
        retail_side_mirror_rects(1280, 720, fx, fy, true, 1.6, 0.0).expect("left side mirror rect");
    assert_eq!(l_asset, "m16\\mirrll.msk");
    assert!(l_frame.w > l_glass.width as f32 && l_frame.h > l_glass.height as f32);
    assert!((l_unclipped.w - l_glass.width as f32).abs() <= 1.0);
    // Zooming out (`xpyr = 2.0`) shrinks bezel proportionally; turning left widens foreshortening.
    let (l_wide_fov, _, _, _) =
        retail_side_mirror_rects(1280, 720, fx, fy, true, 2.0, 0.0).expect("wide fov left");
    assert!(l_wide_fov.h < l_frame.h * 0.85);
    let (l_turned, _, _, _) =
        retail_side_mirror_rects(1280, 720, fx, fy, true, 1.6, 0.6).expect("turned left");
    assert!(l_turned.w > l_frame.w * 1.1);
    // Hi-res masks (`mirrLH.msk` / `mirrRH.msk`) activate at HD (`vh >= 900`).
    let (_, _, _, l_hi_asset) = retail_side_mirror_rects(1920, 1080, 300.0, 540.0, true, 1.6, 0.0)
        .expect("1080p left mirror");
    assert_eq!(l_hi_asset, "m16\\mirrlh.msk");
    // Heavy trucks push mirrors further outward than passenger cars.
    assert!(side_mirror_outward_offset(false, 2.6) > side_mirror_outward_offset(true, 1.8) * 3.0);

    let (r_frame, r_glass, _, r_asset) =
        retail_side_mirror_rects(1280, 720, 960.0, 360.0, false, 1.6, 0.0)
            .expect("right mirror rect");
    assert_eq!(r_asset, "m16\\mirrrl.msk");
    assert!(r_frame.w > r_glass.width as f32 && r_frame.h > r_glass.height as f32);

    // Off-screen anchors must NOT be clamped inward onto the cab interior.
    assert!(retail_side_mirror_rects(1280, 720, -200.0, 360.0, true, 1.6, 0.0).is_none());
    assert!(retail_side_mirror_rects(1280, 720, 1480.0, 360.0, false, 1.6, 0.0).is_none());
    // Partially overhanging mirror keeps its true negative `frame_x` without inward clamp
    // and applies off-axis frustum scaling/offset instead of squashing horizontally.
    let (edge_frame, edge_glass, edge_unclipped, _) =
        retail_side_mirror_rects(1280, 720, 12.0, 360.0, true, 1.6, 0.0)
            .expect("edge-overhanging left");
    assert!(
        edge_frame.x < 0.0,
        "must not clamp inward, got {}",
        edge_frame.x
    );
    assert_eq!(edge_glass.x, 0);
    assert!(edge_glass.width >= 8 && edge_glass.width < 81);
    let mut proj = build_perspective_proj(1.0, 3.0, true, None);
    let orig_m0 = proj.m[0];
    apply_mirror_subrect_proj(&mut proj, edge_unclipped, edge_glass);
    assert!(
        proj.m[0].abs() > orig_m0.abs() * 1.1 && proj.m[3] < -0.1,
        "left-clipped mirror must zoom & shift off-axis instead of squashing: m0={} orig={} m3={}",
        proj.m[0],
        orig_m0,
        proj.m[3]
    );
}

#[test]
fn vehicle_particle_pool_bounds_capacity_and_clears_on_reset() {
    let mut r = LiveWorldRenderer::new(true);
    for i in 0..(MAX_VEHICLE_PARTICLES + 40) {
        let p = Vec3::new(i as f32, 0.0, 0.0);
        r.push_vehicle_particle(VehicleParticle {
            kind: VehicleParticleKind::ExhaustSmoke,
            pos: p,
            prev_pos: p,
            vel: Vec3::ZERO,
            age: 0.0,
            prev_age: 0.0,
            ttl: 1.0,
            size0: 0.5,
            size1: 4.0,
            alpha0: 0.9,
            alpha1: 0.18,
            drag: 3.0,
            swirl_rad: 0.0,
            prev_swirl_rad: 0.0,
            swirl_speed: 0.0,
            tint: [1.0, 1.0, 1.0],
            variant: (i & 3) as u8,
        });
    }
    assert_eq!(r.vehicle_particles.len(), MAX_VEHICLE_PARTICLES);
    r.reset_transient_fx();
    assert!(r.vehicle_particles.is_empty());
    assert!(r.last_side_mirrors.is_empty());

    // Retail `Sky_DrawTinted`: dark storm sky gets lifted (`l + 0.375`) and desaturated (`s * 0.5`).
    let mist = rgb_to_hsl_mod([51, 64, 89], 0.5, 0.0, 1.0, 0.375);
    assert!(
        mist[0] > 0.55 && mist[1] > 0.55 && mist[2] > 0.55,
        "storm rain mist must be bright pale gray, got {mist:?}"
    );
    assert!(
        (mist[2] - mist[0]) < (0.35 - 0.20),
        "storm rain mist must halve saturation, got {mist:?}"
    );
}

#[test]
fn endgame_wrecked_restart_and_return_to_main_menu_never_hang() {
    let dir = game_dir();
    if !dir.join("ENV").join("ap.b3d").is_file() {
        return;
    }
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            start_in_menu: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("open live world");
    assert!(live.world_loaded);

    // Simulate drowning -> EndGameMode::Wrecked -> RestartGame (button 168) -> steps cleanly.
    live.ui.economy = Some(EconomyDialog::open_end_game(EndGameMode::Wrecked));
    live.execute_ui_actions(vec![UiAction::RestartGame]);
    assert!(live.ui.screen.is_loading());
    assert!(live.ui.economy.is_none());
    let _ = live.step_sim(1.0 / 60.0);
    assert!(live.world_loaded);
    assert_eq!(live.ui.screen, UiScreen::InGame);
    for _ in 0..5 {
        live.step_one_fixed_frame();
    }

    // Simulate drowning -> EndGameMode::Wrecked -> ReturnToMainMenu (button 163 / Esc).
    live.ui.economy = Some(EconomyDialog::open_end_game(EndGameMode::Wrecked));
    live.execute_ui_actions(vec![UiAction::ReturnToMainMenu]);
    assert!(!live.world_loaded);
    assert!(live.ui.economy.is_none());
    assert!(
        matches!(live.ui.screen, UiScreen::MainMenu { .. }),
        "ReturnToMainMenu from EndGame must transition to MainMenu, got {:?}",
        live.ui.screen
    );
}

#[test]
fn mine_explosion_and_fire_flash_fx_advance_expire_and_reset() {
    let mut r = LiveWorldRenderer::new(true);
    r.push_mine_explosion(Vec3::new(10.0, 20.0, 1.0));
    assert_eq!(r.mine_explosions.len(), 1);
    assert_eq!(r.fx_flash_lights.len(), 1);
    r.pending_blow_sounds.push(Vec3::new(0.0, 5.0, 1.0));

    // Advance 0.5 s: flash light (0.45 s) expires while 9-frame mine explosion (0.9 s) persists.
    for i in 0..5 {
        r.step_bullet_fx(f64::from(i) * 0.1, 0.1);
    }
    assert!(r.fx_flash_lights.is_empty());
    assert_eq!(r.mine_explosions.len(), 1);

    // Advance another 0.5 s: mine explosion expires cleanly.
    for i in 5..10 {
        r.step_bullet_fx(f64::from(i) * 0.1, 0.1);
    }
    assert!(r.mine_explosions.is_empty());

    // `reset_transient_fx` clears all mine/gas/fire FX queues.
    r.push_mine_explosion(Vec3::new(1.0, 2.0, 3.0));
    r.push_gas_pump_explosion(Vec3::new(4.0, 5.0, 1.0), Vec3::new(0.0, 0.0, 1.0));
    r.push_gas_pump_fire(
        Vec3::new(4.0, 5.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        60.0,
        true,
        false,
    );
    // Retail `mnBlow3` does not spawn an extra `mineExplose` bowl or spark burst.
    assert_eq!(r.mine_explosions.len(), 1);
    assert_eq!(r.gas_pump_bursts.len(), 1);
    assert_eq!(r.gas_pump_fires.len(), 1);
    assert!(!r.vehicle_particles.is_empty());
    r.reset_transient_fx();
    assert!(r.mine_explosions.is_empty());
    assert!(r.fx_flash_lights.is_empty());
    assert!(r.gas_pump_bursts.is_empty());
    assert!(r.gas_pump_fires.is_empty());
    assert!(r.active_fire_flash_cars.is_empty());
    assert!(r.pending_blow_sounds.is_empty());
}

#[test]
fn inactive_hit_slot_never_loops_crash_sfx_and_keybinding_sync_is_authoritative() {
    let dir = game_dir();
    if !dir.join("ENV").join("ap.b3d").is_file() {
        return;
    }
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            start_in_menu: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("open live world");
    live.audio_baseline_ready = true;
    live.host.env.clock.game_time = 5.0;
    let pcar = live
        .host
        .world
        .core
        .player_view
        .validated_player_car(&live.host.world.core.vehicles)
        .expect("player car");

    // Inactive slot (`active == 0`) with stale `strength > 0.01` must NOT trigger crash SFX.
    {
        let v = live.host.world.core.vehicles.get_mut(pcar).unwrap();
        v.hit_slots[3].active = 0;
        v.hit_slots[3].strength = 0.85;
    }
    live.hit_slot_last_time[3] = -10.0;
    live.sync_audio_after_step();
    assert_eq!(
        live.hit_slot_last_time[3], -10.0,
        "inactive hit slot must never trigger looping crash audio"
    );

    // Active slot (`active != 0`) fires once and clears `active` to 0.
    {
        let v = live.host.world.core.vehicles.get_mut(pcar).unwrap();
        v.hit_slots[3].active = 1;
        v.hit_slots[3].strength = 0.85;
    }
    live.sync_audio_after_step();
    assert_eq!(live.hit_slot_last_time[3], 5.0);
    assert_eq!(
        live.host.world.core.vehicles.get(pcar).unwrap().hit_slots[3].active,
        0
    );

    // `matches_action_key` must reflect `host.env.input.bindings` only (not stale `ui.active_keys`).
    live.ui.active_keys[29] = b'X';
    live.host.env.input.bindings.primary_keys[29] = i32::from(b'K');
    assert!(live.matches_action_key(29, u32::from(b'K')));
    assert!(!live.matches_action_key(29, u32::from(b'X')));
    sync_ui_keybindings(
        &live.host.env.input.bindings,
        &mut live.ui.active_keys,
        &mut live.ui.active_alt_keys,
    );
    assert_eq!(live.ui.active_keys[29], b'K');
}

#[test]
fn collision_hit_slot_triggers_ffb_bounce_before_audio_consumes_slot() {
    let dir = game_dir();
    if !dir.join("ENV").join("ap.b3d").is_file() {
        return;
    }
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            start_in_menu: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("open live world");
    // Step past initial spawn drop so the truck settles onto the ground (`front_grounded == true`)
    // and `game_time` advances well beyond 0.08 s.
    for _ in 0..30 {
        live.step_one_fixed_frame();
    }
    live.ui.options.ffb_force = 100;
    live.gamepads
        .attach_virtual(crate::gamepad::VirtualGamepad::standard_gamepad("Wheel"));
    live.poll_gamepad_driving();
    assert!(live.ffb_state.ensure_slots(&mut live.gamepads));

    let pcar = live
        .host
        .world
        .core
        .player_view
        .validated_player_car(&live.host.world.core.vehicles)
        .expect("player car");
    {
        let v = live.host.world.core.vehicles.get_mut(pcar).unwrap();
        v.hit_slots[3].active = 1;
        v.hit_slots[3].strength = 0.85;
        v.hit_slots[3].stamp = 0.0;
    }

    live.sync_post_step_feedback();
    let now_ms = live.sim_now_ms.max(0.0) as u64;
    assert_ne!(
        live.gamepads.ffb_status(live.ffb_state.slots[5], now_ms),
        0,
        "collision hit slot must trigger FFB bounce channel before audio sync clears active"
    );
    assert_eq!(
        live.host.world.core.vehicles.get(pcar).unwrap().hit_slots[3].active,
        0,
        "audio sync must still consume and clear hit_slots[3].active after FFB reads it"
    );
}

#[test]
fn slice_a_skidmarks_debris_spray_and_fader_lights_lifecycle() {
    let mut r = LiveWorldRenderer::new(true);
    // Skidmark strip continuity & ring-buffer cap.
    for i in 0..(MAX_SKIDMARK_QUADS + 20) {
        r.push_trail_sample(TrailFollowVisualEvent {
            wheel_idx: 0,
            width: 0.45,
            trail_kind: (i & 1) as i32,
            point: Vec3::new(0.0, i as f32 * 0.5, 0.0),
            normal: Vec3::new(0.0, 0.0, 1.0),
            game_time: i as f64 * (1.0 / 60.0),
        });
    }
    assert_eq!(r.skidmark_quads.len(), MAX_SKIDMARK_QUADS);

    r.push_debris_burst(DebrisBurstVisualEvent {
        pos: Vec3::new(1.0, 2.0, 3.0),
        normal: Vec3::new(0.0, 0.0, 1.0),
        vel: Vec3::new(0.0, 2.0, 1.0),
        size: 0.3,
        count: 8,
        speed: 5.0,
        kind: 1,
    });
    r.push_wheel_spray(WheelSprayVisualEvent {
        pos: Vec3::new(1.0, 2.0, 0.2),
        dir: Vec3::new(0.0, -1.0, 0.3),
        span: 1.4,
        alt: true,
    });
    assert_eq!(r.debris_chunks.len(), 8);
    assert!(r.debris_chunks.iter().all(|d| d.frame < 4
        && (d.ttl - 3.0).abs() < 1e-4
        && d.spin_speed.abs() >= core::f32::consts::PI));
    assert_eq!(r.spray_drops.len(), 100);

    // Ground bullet hit spawns 0.5 m `bulletDust` bowl; scrape sparks spawn `0.08 s` flash light.
    r.push_bullet_event(
        BulletVisualEvent {
            from: Vec3::new(0.0, 0.0, 20.0),
            to: Vec3::new(0.0, 0.0, 0.0),
            hit_point: Some(Vec3::new(0.0, 0.0, 0.0)),
            hit_car: false,
            scrape_vel: Vec3::ZERO,
        },
        1.0,
    );
    assert_eq!(r.bullet_dust.len(), 1);
    assert!((r.bullet_dust[0].size - 0.5).abs() < 1e-5);
    // NaN velocity must never spawn bogus sparks or flash lights (`f32::NAN.min(100.0)` trap).
    r.push_skid_sparks(
        SkidFxVisualEvent {
            point: Vec3::new(2.0, 3.0, 0.5),
            vel: Vec3::new(f32::NAN, 0.0, 0.0),
        },
        1.0,
    );
    assert!(r.fx_flash_lights.is_empty());

    r.push_skid_sparks(
        SkidFxVisualEvent {
            point: Vec3::new(2.0, 3.0, 0.5),
            vel: Vec3::new(12.0, 0.0, 0.0),
        },
        1.0,
    );
    assert_eq!(r.fx_flash_lights.len(), 1);

    // `build_live_weather_params` preserves retail 5 Hz lightning strobe while bit 1 is set.
    let mut w_state = openkor_world::weather::WeatherState::default();
    let mut w_mix = openkor_world::weather::WeatherMix::default();
    let dummy_w = w_state.step_frame(
        &openkor_world::weather::WeatherSettings::default(),
        &mut w_mix,
        0.0,
        0.0,
        0,
        false,
    );
    let on_even = build_live_weather_params(&dummy_w, 14.0, 0.9, 2, 0.05);
    let off_odd = build_live_weather_params(&dummy_w, 14.0, 0.9, 2, 0.25);
    assert!(on_even.lightning_flash && !off_odd.lightning_flash);

    // `RainSpray` quadratic swirl decay `(1 - age/ttl)^2` slows down as lifetime expires.
    r.push_crash_burst(
        CrashBurstVisualEvent {
            point: Vec3::new(0.0, 0.0, 0.5),
            dir: Vec3::new(0.0, 0.0, 1.0),
            vel: Vec3::new(0.0, 12.0, 0.0),
            size: 0.5,
            flags: 2,
        },
        [0.8, 0.85, 0.9],
    );
    assert_eq!(r.vehicle_particles.len(), 2);
    let p0_init = r.vehicle_particles[0].swirl_rad;
    let vfs_empty = Arc::new(openkor_vfs::MemoryVfs::new());
    let host_empty = NativeWorldHost::new(vfs_empty);
    r.step_vehicle_particles(&host_empty, 0.1, Vec3::ZERO);
    let d_early = (r.vehicle_particles[0].swirl_rad - p0_init).abs();
    for _ in 0..5 {
        r.step_vehicle_particles(&host_empty, 0.1, Vec3::ZERO);
    }
    let p0_late = r.vehicle_particles[0].swirl_rad;
    r.step_vehicle_particles(&host_empty, 0.1, Vec3::ZERO);
    let d_late = (r.vehicle_particles[0].swirl_rad - p0_late).abs();
    assert!(
        d_early > d_late * 4.0,
        "RainSpray swirl must decay quadratically: early={d_early}, late={d_late}"
    );

    // Retail `Gf_Sea` matches strictly coastal modules `bd`/`be`/`bf`/`bg` (not `ba`/`bc`/`af`/`cc`).
    for m in ["bd", "be", "bf", "bg", "BD", "BF"] {
        assert!(is_sea_module(m), "{m} must be an active sea module");
    }
    for m in ["ba", "bc", "af", "cc", "ap", "aa", ""] {
        assert!(!is_sea_module(m), "{m} must not activate MarineRenderer");
    }

    // Lightning bolts spawn on `lightning_flags & 2`, expire at 0.7 s, and queue thunder on expiry.
    let mut host_storm = NativeWorldHost::new(Arc::new(openkor_vfs::MemoryVfs::new()));
    host_storm.env.clock.main_view_time = 12.0;
    host_storm.env.lightning_flags = 2;
    r.step_lightning_bolts(&host_storm, &Mat3x4::IDENTITY, 0.05);
    assert_eq!(r.lightning_bolts.len(), 1);
    assert!(!r.pending_thunder_sfx);
    host_storm.env.lightning_flags = 0;
    for _ in 0..8 {
        r.step_lightning_bolts(&host_storm, &Mat3x4::IDENTITY, 0.1);
    }
    assert!(r.lightning_bolts.is_empty());
    assert!(r.pending_thunder_sfx);

    for i in 0..32 {
        r.step_bullet_fx(f64::from(i) * 0.1, 0.1);
    }
    assert!(r.debris_chunks.is_empty());
    assert!(r.spray_drops.is_empty());
    assert!(r.bullet_dust.is_empty());
    assert!(r.fx_flash_lights.is_empty());

    r.reset_transient_fx();
    assert!(r.skidmark_quads.is_empty());
    assert!(r.last_trail_wheel.is_empty());

    // `FaderList` dynamic light compiles cleanly via `compile_scene_light` without graph mutation.
    let vfs = Arc::new(openkor_vfs::MemoryVfs::new());
    let mut host = NativeWorldHost::new(vfs);
    let nid = host.env.scene.graph.spawn_dynamic_light(
        ClusterId(0),
        "ThrowLamp",
        openkor_formats::b3d::B3dLightKind::Point,
        Vec3::new(10.0, 20.0, 3.0),
        Vec3::ZERO,
        [1.0, 0.0, 0.01, 0.8],
        [1.0, 0.5, 0.2],
        true,
    );
    let desc = compile_scene_light(
        &host.env.scene.graph,
        &ScopedLightInstance {
            cluster: ClusterId(0),
            node: nid,
            world_mat: Mat3x4::IDENTITY,
        },
    )
    .expect("fader light must compile");
    assert_eq!(desc.light_type, SceneLightType::Point);
    assert!(desc.diffuse[0] > 0.5 && desc.range > 10.0);
}

#[test]
fn slice_c_png_screenshot_encoder_and_sequential_paths() {
    let rgba: Vec<u8> = vec![
        // top row (y=0): red, green, blue
        255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255,
        // bottom row (y=1): yellow, cyan, white
        255, 255, 0, 255, 0, 255, 255, 255, 255, 255, 255, 255,
    ];
    let png = openkor_formats::png::encode_rgb_png(3, 2, &rgba).expect("valid PNG");
    assert_eq!(&png[0..8], &openkor_formats::png::PNG_SIGNATURE);
    assert_eq!(&png[12..16], b"IHDR");
    assert_eq!(u32::from_be_bytes(png[16..20].try_into().unwrap()), 3);
    assert_eq!(u32::from_be_bytes(png[20..24].try_into().unwrap()), 2);

    let vfs = openkor_vfs::MemoryVfs::new();
    assert_eq!(next_screenshot_path(&vfs), "screenshots/ddphoto0000.png");
    vfs.create_dir_all("screenshots").unwrap();
    // Legacy retail BMPs and existing PNGs (including mixed-case and leading zeros) share numbering.
    vfs.write("screenshots/ddphoto0000.bmp", b"BM").unwrap();
    vfs.write("screenshots/ddphoto0007.bmp", b"BM").unwrap();
    assert_eq!(next_screenshot_path(&vfs), "screenshots/ddphoto0008.png");

    vfs.write("screenshots/DDPHOTO0009.PNG", &png).unwrap();
    vfs.write("screenshots/ddphoto00003.png", &png).unwrap();
    // Non-digit stems (including signed `+` accepted by raw `u32::parse`) must be ignored.
    vfs.write("screenshots/ddphoto+99999.png", &png).unwrap();
    vfs.write("screenshots/ddphotoabc.png", &png).unwrap();
    vfs.write("screenshots/ddphoto.png", &png).unwrap();
    assert_eq!(next_screenshot_path(&vfs), "screenshots/ddphoto0010.png");

    // 5-digit numbers continue monotonically without truncation.
    vfs.write("screenshots/ddphoto10000.png", &png).unwrap();
    assert_eq!(next_screenshot_path(&vfs), "screenshots/ddphoto10001.png");
}

#[test]
fn slice_c_controller_profile_ffb_and_options_propagation() {
    let vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::MemoryVfs::new());
    vfs.write(
        "kmjin.ini",
        b"[AXES]\nsteer=1\ngas=2\nbrake=3\ninvert_steer=1\n[BUTTONS]\nbtn0=22\nbtn1=23\n",
    )
    .unwrap();
    let prof = ControllerProfile::load_from_vfs(&vfs, "Driver.pl1");
    assert_eq!(prof.steer_axis, 1);
    assert_eq!(prof.gas_axis, 2);
    assert_eq!(prof.brake_axis, 3);
    assert!(prof.invert_steer);
    assert_eq!(prof.button_actions[0], 22);
    assert_eq!(prof.button_actions[1], 23);

    // 6-channel RetailFfbState allocates 6 slots, scales rumble, and respects pause/reset.
    let mut gm = GamepadManager::new(true);
    let vpad = crate::gamepad::VirtualGamepad::standard_gamepad("Test Pad");
    gm.attach_virtual(vpad);
    let _ = gm.poll_default(0);

    let mut ffb = RetailFfbState::default();
    assert!(ffb.ensure_slots(&mut gm));
    assert!(ffb.slots.iter().all(|&s| s > 0));
    gm.ffb_set_periodic(ffb.slots[0], 5000, 0, 50_000, 10);
    let (low, high) = gm.virtual_ref(0).unwrap().last_rumble;
    assert!(low > 0 || high > 0);
    ffb.set_paused(&mut gm, true, 20);
    assert_eq!(gm.virtual_ref(0).unwrap().last_rumble, (0, 0));
    ffb.reset(&mut gm, 30);
    assert_eq!(ffb.slots, [0; 6]);

    // Resolution flag mapping.
    assert_eq!(resolution_from_video_flag(16), (640, 480));
    assert_eq!(resolution_from_video_flag(32), (800, 600));
    assert_eq!(resolution_from_video_flag(48), (1024, 768));
    assert_eq!(resolution_from_video_flag(64), (1280, 1024));
}

#[test]
fn slice_c_retail_session_options_fov_cheats_prompts_and_replay_roundtrip() {
    let dir = game_dir();
    if !dir.join("TRUCK.INI").is_file() {
        return;
    }
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    // Unconditionally restore user's retail `TRUCK.INI` on drop so tests never mutate disk config.
    struct RestoreTruckIni {
        vfs: Arc<dyn Vfs>,
        orig: Vec<u8>,
    }
    impl Drop for RestoreTruckIni {
        fn drop(&mut self) {
            let _ = self.vfs.write("TRUCK.INI", &self.orig);
        }
    }
    let _ini_guard = RestoreTruckIni {
        orig: vfs.read("TRUCK.INI").expect("read original TRUCK.INI"),
        vfs: Arc::clone(&vfs),
    };
    let cfg = LiveGameConfig {
        silent_audio: true,
        music_enabled: false,
        start_in_menu: false,
        ..LiveGameConfig::default()
    };
    let mut live = LiveGameSession::open(Arc::clone(&vfs), cfg).expect("open live session");
    assert_eq!(
        live.ui.options.fullscreen,
        load_truck_ini_fullscreen(vfs.as_ref()).unwrap_or(false),
        "`!start_in_menu` (`--skip-menu`/`--profile`) must load TRUCK.INI fullscreen"
    );

    // 1. Runtime graphics options (`video`, `grf`, `dtl`, `fullscreen`, `deadzone_pct`, `split_pedals`).
    let mut opts = live.ui.options.clone();
    let next_fs = !opts.fullscreen;
    opts.gfx_res_flag = 48;
    opts.fullscreen = next_fs;
    opts.gfx_detail = 40;
    opts.gfx_quality = 25;
    opts.deadzone_pct = 20;
    opts.split_pedals = true;
    live.execute_ui_actions(vec![UiAction::ApplyOptions(opts.clone())]);
    assert_eq!(
        live.take_pending_window_config(),
        Some((1024, 768, Some(next_fs)))
    );
    assert_eq!(live.take_pending_window_config(), None);
    assert_eq!(live.renderer.detail_level, 40);
    assert_eq!(live.renderer.quality_level, 25);
    assert!(live.host.env.input.split_pedals);

    // Resolution-only change keeps fullscreen directive as `None`, and runtime override via
    // `set_window_fullscreen_state` does not clobber persisted `TRUCK.INI` fullscreen on save.
    live.set_window_fullscreen_state(!next_fs);
    let mut res_only = live.ui.options.clone();
    res_only.gfx_res_flag = 32;
    live.execute_ui_actions(vec![UiAction::ApplyOptions(res_only)]);
    assert_eq!(live.take_pending_window_config(), Some((800, 600, None)));
    assert_eq!(load_truck_ini_fullscreen(vfs.as_ref()), Some(next_fs));

    // 2. Cab-view `Home`/`End` FOV (`cab_xpyramid` clamped `1.2..=2.0`).
    live.host.world.core.player_view.camera_mode_1400 = 0;
    live.ui.options.cab_xpyramid = 1.25;
    live.renderer.cab_xpyramid = 1.25;
    if let Some(vk_home) = live.host.env.input.resolve_vk_for_action(24) {
        live.host.env.input.set_key(usize::from(vk_home), true);
        for _ in 0..30 {
            live.step_one_fixed_frame();
        }
        live.host.env.input.set_key(usize::from(vk_home), false);
        assert!((live.ui.options.cab_xpyramid - 1.2).abs() < 1e-4);
        assert!((live.renderer.cab_xpyramid - 1.2).abs() < 1e-4);
    }

    // 3. Stopped engine prompt (`mess[118]`) & out-of-fuel `Space` (`mess[117]`).
    let pcar = live
        .host
        .world
        .core
        .player_view
        .validated_player_car(&live.host.world.core.vehicles)
        .expect("player car");
    let cab_id = live
        .host
        .world
        .core
        .vehicles
        .get(pcar)
        .unwrap()
        .cab
        .unwrap();
    live.host
        .world
        .core
        .cabs
        .get_mut(cab_id)
        .unwrap()
        .engine
        .engine_on_10100 = 0;
    live.active_screen_notice = None;
    let snap = live.build_hud_snapshot();
    assert!(snap.active_screen_notice.is_some());

    // DEV-017: rebound Start Engine / Buy keys update mess[118] and HudSnapshot::prompt_key_bindings,
    // while arbitrary non-prompt notices stay verbatim.
    let prev_buy = live.host.env.input.bindings.primary_keys[33];
    let prev_eng = live.host.env.input.bindings.primary_keys[41];
    live.host.env.input.bindings.primary_keys[33] = i32::from(b'E');
    live.host.env.input.bindings.primary_keys[41] = i32::from(b'F');
    let snap_rebound = live.build_hud_snapshot();
    assert_eq!(snap_rebound.prompt_key_bindings.buy.0, i32::from(b'E'));
    assert_eq!(
        snap_rebound.prompt_key_bindings.start_engine.0,
        i32::from(b'F')
    );
    assert!(
        snap_rebound
            .active_screen_notice
            .as_deref()
            .is_some_and(|s| s.contains("<F>") && !s.contains("<пробел>")),
        "engine-off prompt must display rebound key <F>, got {:?}",
        snap_rebound.active_screen_notice
    );
    live.active_screen_notice = Some(("Снимок: /tmp/плюс/shot<->.png".to_owned(), 2000.0));
    let snap_verbatim = live.build_hud_snapshot();
    assert_eq!(
        snap_verbatim.active_screen_notice.as_deref(),
        Some("Снимок: /tmp/плюс/shot<->.png")
    );
    live.active_screen_notice = None;
    live.host.env.input.bindings.primary_keys[33] = prev_buy;
    live.host.env.input.bindings.primary_keys[41] = prev_eng;

    live.host
        .world
        .core
        .cabs
        .get_mut(cab_id)
        .unwrap()
        .wear
        .ramps[1]
        .set_value(0.0);
    live.check_ignition_out_of_fuel_prompt();
    assert!(live.active_screen_notice.is_some());

    // 4. Paused classic retail cheat (`SLFILLUP`) refills empty tank.
    live.paused = true;
    live.host.env.paused = true;
    for ch in b"SLFILLUP" {
        live.handle_event(&AppEvent::Key {
            code: KeyCode::Unknown,
            vk: u32::from(*ch),
            modifiers: crate::event::Modifiers::default(),
            pressed: true,
            repeat: false,
            cp1251_char: *ch,
        });
    }
    assert!(
        live.host.world.core.cabs.get(cab_id).unwrap().wear.ramps[1].value() > 1.0,
        "SLFILLUP cheat must refill empty tank while paused"
    );
    live.paused = false;
    live.host.env.paused = false;

    // 5. Live `.tr` replay recording + playback feeds recorded frames and stops cleanly at EOF.
    let mem_vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::MemoryVfs::new());
    live.recording_replay = Some(TrReplay {
        header: TrReplayHeader::default(),
        frames: Vec::new(),
    });
    for _ in 0..5 {
        live.step_one_fixed_frame();
    }
    let rec = live.recording_replay.take().unwrap();
    assert_eq!(rec.frames.len(), 5);
    rec.save_to_vfs(&mem_vfs, "unit_smoke", None).unwrap();
    let decoded = TrReplay::load_from_vfs(mem_vfs.as_ref(), "unit_smoke").unwrap();
    assert_eq!(decoded.frames.len(), 5);

    live.playing_replay = Some(ActiveReplayPlayback::new("unit_smoke".to_owned(), decoded));
    for _ in 0..6 {
        live.step_one_fixed_frame();
    }
    assert!(
        live.playing_replay.is_none(),
        "replay must finish cleanly at EOF"
    );
    assert!(live.paused, "replay EOF pauses on final frame");

    // 6. Verify `Tab` cycles replay speed through `handle_event` before `openkor-ui` swallows it,
    //    and EOF unlocks analog steering while `cab_fov_dirty` was armed by Home/End.
    live.paused = false;
    live.host.env.paused = false;
    live.playing_replay = Some(ActiveReplayPlayback::new(
        String::new(),
        TrReplay {
            header: TrReplayHeader::default(),
            frames: vec![TrReplayFrame {
                steer_axis: 0.5,
                gas_axis: 0.7,
                ..TrReplayFrame::default()
            }],
        },
    ));
    live.handle_event(&AppEvent::Key {
        code: KeyCode::Tab,
        vk: 0x09,
        modifiers: crate::event::Modifiers::default(),
        pressed: true,
        repeat: false,
        cp1251_char: 0,
    });
    assert_eq!(live.playing_replay.as_ref().unwrap().speed_scale, 2.0);
    live.step_one_fixed_frame(); // plays frame 0 (analog enabled)
    live.step_one_fixed_frame(); // hits EOF (must disable analog lock)
    assert!(live.playing_replay.is_none());
    assert!(!live.host.world.core.player_view.engine_key_auto_6d205c);
    assert!(live.cab_fov_dirty);
    live.shutdown(None);
    assert!(!live.cab_fov_dirty);
}

#[test]
fn review_regressions_stage4d3_shadow_mesh_gamepad_reconnect_and_cache_clear() {
    // #1 + #14: `build_vehicle_shadow_mesh` uses exact `4x6` grid (`stride = 6`), Z-order
    // `[FL, FR, BL, BR]`, zero `(0,0,0)` spikes, zero diagonal right-hand shear, and conforms
    // across sloped multi-wheel `SurfaceRecord` planes.
    let corners = [
        Vec3::new(100.0, 206.0, 11.2), // FL
        Vec3::new(102.5, 206.0, 11.2), // FR
        Vec3::new(100.0, 200.0, 10.0), // BL
        Vec3::new(102.5, 200.0, 10.0), // BR
    ];
    let slope_nrm = Vec3::new(0.0, -0.196, 0.981).normalized();
    let recs = [
        SurfaceRecord {
            point: [101.25, 200.5, 10.1],
            normal: [slope_nrm.x, slope_nrm.y, slope_nrm.z],
        },
        SurfaceRecord {
            point: [101.25, 205.5, 11.1],
            normal: [slope_nrm.x, slope_nrm.y, slope_nrm.z],
        },
    ];
    for rows in [4_u32, 8, 16] {
        let verts = build_vehicle_shadow_mesh(corners, 2.2, rows, 0.68, &recs);
        assert_eq!(verts.len(), ((rows as usize) - 1) * 5 * 6);
        let mut max_alpha = 0.0_f32;
        for v in &verts {
            assert!(
                v.pos[0] > 99.4 && v.pos[0] < 103.1 && v.pos[1] > 198.5 && v.pos[1] < 207.5,
                "shadow vertex escaped vehicle footprint (shear or origin spike!): {:?}",
                v.pos
            );
            assert!(
                v.pos[2] > 9.5 && v.pos[2] < 12.0,
                "unexpected z: {:?}",
                v.pos
            );
            let alpha_f = f32::from(v.color[3]) / 255.0;
            assert!(
                alpha_f > 0.15 && alpha_f <= 0.69,
                "shadow alpha must stay softened below 0.69, got {alpha_f}"
            );
            max_alpha = max_alpha.max(alpha_f);
        }
        assert!(
            (max_alpha - 0.68).abs() < 0.01,
            "rows={rows} must reach full interior core alpha ~0.68 without LOD pop, got {max_alpha}"
        );
    }

    // #4: default gamepad button mappings match exact retail action IDs (21=horn, 35=map).
    let def_prof = ControllerProfile::default();
    assert_eq!(def_prof.button_actions[1], 21);
    assert_eq!(def_prof.button_actions[6], 35);

    // #3: `GamepadManager` deadzone & FFB slot reallocation across initial open and disconnect/reconnect.
    let vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::MemoryVfs::new());
    let host = NativeWorldHost::new(Arc::clone(&vfs));
    let mut ui = UiController::new(true, "Driver.pl1");
    ui.options.deadzone_pct = 25; // 2500/10000
    let mut live = LiveGameSession {
        host,
        renderer: LiveWorldRenderer::new(false),
        ui,
        ui_renderer: None,
        audio: WorldAudioPresenter::init_with_silent_fallback(DEFAULT_SAMPLE_RATE, true),
        gamepads: GamepadManager::new(true),
        free_cam: FreeCamState::default(),
        photo_mode: PhotoModeState::default(),
        achievements: openkor_ui::AchievementTracker::default(),
        steam_bridge: SteamBridgeClient::disabled(),
        active_cutscene: None,
        last_stream_cam_pos: None,
        config: LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            start_in_menu: true,
            ..LiveGameConfig::default()
        },
        sim_accum: 0.0,
        sim_now_ms: 0.0,
        sim_frame_count: 0,
        world_loaded: false,
        paused: false,
        should_quit: false,
        windscreen: WindscreenRainState::new(),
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
        pending_one_frame_vks: Vec::new(),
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
        last_applied_video_flag: 32,
        last_applied_fullscreen: false,
        persisted_fullscreen: false,
        pending_screenshot: false,
        controller_profile: ControllerProfile::default(),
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
        pacing: PresentationPacing::default(),
        pending_pacing_update: None,
        pending_msaa_update: None,
        pending_render_scale_update: None,
        pending_shadow_quality_update: None,
        pending_reflection_quality_update: None,
        pending_post_process_update: None,
        pending_atmospheric_fog_update: None,
        pending_render_debug_view: None,
        pending_render_debug_mask: None,
        cli_render_debug_mask: 0,
        cli_magenta_clear_mode: false,
        pending_magenta_clear_mode: None,
        benchmark_clean_overlays: false,
        pending_dev_pass_bypass: None,
        profiler: crate::live_game::FrameProfiler::new(),
        pending_reload_materials: false,
        dev_cabin_auto_reload: false,
        dev_cabin_auto_reload_accum_secs: 0.0,
        msaa_synced_from_engine: false,
        last_render_alpha: 1.0,
        in_step_sim: false,
        install_movie_dir: None,
        active_movie: None,
        deferred_new_game: None,
        stale_movie_textures: Vec::new(),
        pending_stale_cluster_unload: false,
        mp: MpLiveRuntime::default(),
    };
    let mut vpad = crate::gamepad::VirtualGamepad::standard_gamepad("Wheel");
    vpad.raw_axes[0] = 0.15; // below 25% deadzone
    live.gamepads.attach_virtual(vpad);
    live.poll_gamepad_driving();
    // After first open, deadzone (25%) is re-applied; polling again filters 0.15 -> 0.
    live.poll_gamepad_driving();
    assert_eq!(live.host.env.input.steer_axis, 0.0);
    assert!(live.ffb_state.ensure_slots(&mut live.gamepads));
    assert!(live.ffb_state.slots.iter().all(|&s| s > 0));

    // Disconnect clears slots, reconnect reallocates cleanly.
    live.gamepads.virtual_mut(0).unwrap().connected = false;
    live.poll_gamepad_driving();
    assert_eq!(live.ffb_state.slots, [0; 6]);
    live.gamepads.virtual_mut(0).unwrap().connected = true;
    live.poll_gamepad_driving();
    assert!(live.ffb_state.ensure_slots(&mut live.gamepads));
    assert!(live.ffb_state.slots.iter().all(|&s| s > 0));

    // #7: `reset_transient_fx()` clears `cab_dash_cache` and `chase_panel_parts`.
    live.renderer
        .cab_dash_cache
        .insert(NodeId(1), CabDashboardParts::default());
    live.renderer.chase_panel_parts = Some(ChasePanelParts {
        panel_root: NodeId(1),
        panel_space: NodeId(2),
        tacho_space: None,
        speed_space: None,
        fuel_space: None,
        switches: CabDashboardParts::default(),
    });
    live.renderer.reset_transient_fx();
    assert!(live.renderer.cab_dash_cache.is_empty());
    assert!(live.renderer.chase_panel_parts.is_none());
}

#[test]
fn manual_smoke_regressions_menu_music_skidmarks_police_glow_and_video_ini() {
    // 1. Retail `TRUCK.INI` `video` preserves `0x100 | (res & 0xF0) | 0x02` (`290` for 800x600)
    //    so legacy `king_rev_arm64` never crashes `Dd_SurfaceFromPixels`, and `autgb` writes
    //    retail `"on"`/`"off"` (never `"1"`/`"0"`) so both C++ `Shell_IniFlag` and
    //    `NativeWorldHost` keep automatic transmission intact across binaries.
    let mem = openkor_vfs::MemoryVfs::new();
    let opts = UiOptions {
        gfx_res_flag: 32,
        auto_gearbox: true,
        ..Default::default()
    };
    save_truck_ini_options(&mem, &opts, "Driver");
    let raw_ini = String::from_utf8_lossy(&mem.read("TRUCK.INI").expect("TRUCK.INI")).into_owned();
    assert!(
        raw_ini.contains("video=290"),
        "expected retail video=290 in TRUCK.INI, got:\n{raw_ini}"
    );
    assert!(
        raw_ini.contains("autgb=on"),
        "expected retail autgb=on in TRUCK.INI, got:\n{raw_ini}"
    );
    let mut loaded = UiOptions {
        gfx_res_flag: 64,
        auto_gearbox: false,
        ..Default::default()
    };
    let mut loaded_driver = String::new();
    load_truck_ini_options(&mem, &mut loaded, &mut loaded_driver);
    assert_eq!(loaded.gfx_res_flag, 32);
    assert!(loaded.auto_gearbox);

    // Verify `autgb=off` round-trip and legacy `"1"`/`"0"` self-healing.
    let opts_off = UiOptions {
        auto_gearbox: false,
        ..opts.clone()
    };
    save_truck_ini_options(&mem, &opts_off, "Driver");
    let raw_off = String::from_utf8_lossy(&mem.read("TRUCK.INI").expect("TRUCK.INI")).into_owned();
    assert!(
        raw_off.contains("autgb=off"),
        "expected retail autgb=off in TRUCK.INI, got:\n{raw_off}"
    );
    loaded.auto_gearbox = true;
    load_truck_ini_options(&mem, &mut loaded, &mut loaded_driver);
    assert!(!loaded.auto_gearbox);

    mem.write_atomic("TRUCK.INI", b"[EFFECTS]\r\nautgb=1\r\n")
        .unwrap();
    loaded.auto_gearbox = false;
    load_truck_ini_options(&mem, &mut loaded, &mut loaded_driver);
    assert!(loaded.auto_gearbox);
    mem.write_atomic("TRUCK.INI", b"[EFFECTS]\r\nautgb=0\r\n")
        .unwrap();
    load_truck_ini_options(&mem, &mut loaded, &mut loaded_driver);
    assert!(!loaded.auto_gearbox);

    // Verify `[EFFECTS] fullscreen` (`1`/`0`/`on`/`off`), inline `;` comments, and `[ENV]` fallback.
    mem.write_atomic("TRUCK.INI", b"[ENV]\r\nfullscreen=on ; comment\r\n")
        .unwrap();
    loaded.fullscreen = false;
    load_truck_ini_options(&mem, &mut loaded, &mut loaded_driver);
    assert!(loaded.fullscreen);
    mem.write_atomic(
        "TRUCK.INI",
        b"[ENV]\r\nfullscreen=on\r\n[EFFECTS]\r\nfullscreen=\r\n",
    )
    .unwrap();
    loaded.fullscreen = false;
    load_truck_ini_options(&mem, &mut loaded, &mut loaded_driver);
    assert!(loaded.fullscreen);
    mem.write_atomic(
        "TRUCK.INI",
        b"[ENV]\r\nfullscreen=on\r\n[EFFECTS]\r\nfullscreen=0 ; windowed\r\n",
    )
    .unwrap();
    load_truck_ini_options(&mem, &mut loaded, &mut loaded_driver);
    assert!(!loaded.fullscreen);
    mem.write_atomic("TRUCK.INI", b"[EFFECTS]\r\nfullscreen=1\r\n")
        .unwrap();
    load_truck_ini_options(&mem, &mut loaded, &mut loaded_driver);
    assert!(loaded.fullscreen);

    // 2. Slow-speed skidmarks (< 43 km/h at 60 Hz, 0.08 m/tick) accumulate in state 1 without
    //    overwriting `p0` and stream continuous connected quads in state 2.
    let mut r = LiveWorldRenderer::new(false);
    for i in 0..10usize {
        r.push_trail_sample(TrailFollowVisualEvent {
            wheel_idx: 0,
            trail_kind: 0,
            point: Vec3::new(0.0, i as f32 * 0.08, 0.0),
            normal: Vec3::new(0.0, 0.0, 1.0),
            width: 0.32,
            game_time: i as f64 * (1.0 / 60.0),
        });
    }
    assert!(
        r.skidmark_quads.len() >= 6,
        "expected continuous slow-speed skidmark strip, got {} quads",
        r.skidmark_quads.len()
    );

    // 3. Police 6-bulb pulsing beacon flares (`build_police_siren_glow_instances`):
    //    visible from front/rear (`< 60 deg`), culled side-on (`90 deg`).
    let parts = VehicleCarParts {
        cop_glow_red: Some(NodeId(10)),
        cop_glow_blue: Some(NodeId(11)),
        cop_glow_red_pts: [
            Some(Vec3::new(-0.135, 0.0, 1.35)),
            Some(Vec3::new(-0.273, 0.0, 1.35)),
            Some(Vec3::new(-0.410, 0.0, 1.35)),
        ],
        cop_glow_blue_pts: [
            Some(Vec3::new(0.135, 0.0, 1.35)),
            Some(Vec3::new(0.273, 0.0, 1.35)),
            Some(Vec3::new(0.410, 0.0, 1.35)),
        ],
        ..Default::default()
    };
    let rear_flares = VehicleVisuals::build_police_siren_glow_instances(
        &parts,
        &Mat3x4::IDENTITY,
        Vec3::new(0.0, -10.0, 2.0),
        0.35,
    );
    assert!(
        !rear_flares.is_empty() && rear_flares.len() <= 6,
        "expected 1..=6 active police beacon flares from rear, got {}",
        rear_flares.len()
    );
    let side_flares = VehicleVisuals::build_police_siren_glow_instances(
        &parts,
        &Mat3x4::IDENTITY,
        Vec3::new(10.0, 0.0, 2.0),
        0.35,
    );
    assert!(
        side_flares.is_empty(),
        "retail Cf_LampView must cull police beacon flares viewed side-on (90 deg)"
    );

    // 4. Front-end menu keeps soundtrack stopped even when `music_enabled = true`.
    let mut audio = WorldAudioPresenter::init_with_silent_fallback(DEFAULT_SAMPLE_RATE, true);
    audio.set_music_enabled(true);
    assert!(audio.is_music_enabled());
    assert!(!audio.is_music_started());

    // 5. `build_vehicle_shadow_mesh` rejects stale/distant sloped records that would
    //    extrapolate a rail-mode vehicle's shadow rectangle high into the sky.
    let corners = [
        Vec3::new(-1.0, 2.0, 10.0),
        Vec3::new(1.0, 2.0, 10.0),
        Vec3::new(-1.0, -2.0, 10.0),
        Vec3::new(1.0, -2.0, 10.0),
    ];
    // Stale contact 400 m away with 10% grade -> extrapolates +40 m into sky.
    let stale_sloped = [SurfaceRecord {
        point: [0.0, 400.0, 10.0],
        normal: [0.0, 0.10, 0.995],
    }];
    assert!(
        build_vehicle_shadow_mesh(corners, 0.0, 4, 0.68, &stale_sloped).is_empty(),
        "stale distant sloped plane must not project shadow into the sky"
    );
    // Overhead/distant height (`|point.z - avg_z| > 3.0 m`) rejected by `MEAN_H_TOL`.
    let overhead_rec = [SurfaceRecord {
        point: [0.0, 0.0, 25.0],
        normal: [0.0, 0.0, 1.0],
    }];
    assert!(
        build_vehicle_shadow_mesh(corners, 0.0, 4, 0.68, &overhead_rec).is_empty(),
        "overhead record > 3m from car must be rejected"
    );

    // 6. Wheel gravel/grass spray spawns 100 opaque 2-color points (`Fountain_Construct`).
    r.spray_drops.clear();
    r.push_wheel_spray(WheelSprayVisualEvent {
        pos: Vec3::new(0.0, 0.0, 0.2),
        dir: Vec3::new(0.0, -1.0, 0.4),
        span: 2.1,
        alt: true,
    });
    assert_eq!(r.spray_drops.len(), 100);
    assert!(r.spray_drops.iter().all(|p| p.color[3] == 1.0));
}

#[test]
fn rain_sound_altitude_fade_silences_above_475m_and_under_roof() {
    assert!((rain_sound_gain_for_altitude(0.8, 120.0, false) - 0.8).abs() < 1e-6);
    assert!((rain_sound_gain_for_altitude(0.8, 470.0, false) - 0.8).abs() < 1e-6);
    assert!((rain_sound_gain_for_altitude(0.8, 472.5, false) - 0.4).abs() < 1e-6);
    assert_eq!(rain_sound_gain_for_altitude(0.8, 475.0, false), 0.0);
    assert_eq!(rain_sound_gain_for_altitude(0.8, 520.0, false), 0.0);
    assert_eq!(rain_sound_gain_for_altitude(0.8, 120.0, true), 0.0);
}

#[test]
fn review_regressions_ini_faza8_shadow_quad_and_race_notices() {
    // 1. `TRUCK.INI` reads `skyzb`/`skyfun` from `[RENDER]` (retail `MainView_Construct`)
    //    and `[INSTALL] music` in one pass.
    let ini = IniDocument::parse(
        b"[INSTALL]\r\nmusic=MUSIC_CUSTOM\r\n[RENDER]\r\nskyzb=12.5\r\nskyfun=0.95\r\n[EFFECTS]\r\nskyzb=99.0\r\n",
    );
    let (music, zb, fun) = parse_truck_ini_render_and_music(&ini);
    assert_eq!(music.as_deref(), Some("MUSIC_CUSTOM"));
    assert_eq!(zb, Some(12.5));
    assert_eq!(fun, Some(0.95));

    // 2. `Faza8Key` cycles 8 frames per 1.0 s (8 Hz), matching retail `SwitchAnimator(8, 1.0)`.
    assert_eq!(faza8_phase_for_time(0.0), 0);
    assert_eq!(faza8_phase_for_time(0.13), 1);
    assert_eq!(faza8_phase_for_time(0.50), 4);
    assert_eq!(faza8_phase_for_time(0.99), 7);
    assert_eq!(faza8_phase_for_time(1.26), 2);
    assert_eq!(faza8_phase_for_time(-5.0), 0);

    // 3. Parked-car Z-strip shadow quad triangulates without bowtie overlap and sits at `ground_z`.
    let sq = [
        [1.0, -2.0, 5.0],
        [-1.0, -2.0, 5.0],
        [1.0, 2.0, 5.0],
        [-1.0, 2.0, 5.0],
    ];
    let verts = parked_shadow_quad_vertices(sq, 3.08, 1.0);
    assert!(verts.iter().all(|v| (v.pos[2] - 3.08).abs() < 1e-6));
    let tri_area = |a: Vertex3D, b: Vertex3D, c: Vertex3D| -> f32 {
        ((b.pos[0] - a.pos[0]) * (c.pos[1] - a.pos[1])
            - (b.pos[1] - a.pos[1]) * (c.pos[0] - a.pos[0]))
            .abs()
            * 0.5
    };
    let total_area =
        tri_area(verts[0], verts[1], verts[2]) + tri_area(verts[3], verts[4], verts[5]);
    // 2 m x 4 m rectangle = 8.0 m^2 total area (a bowtie overlaps and drops half the quad).
    assert!((total_area - 8.0).abs() < 1e-4, "area={total_area}");

    // 4. Ring-race notices use retail `mess.txt` entries 3, 4+5, and 6 (not 87/88/89).
    let mess = openkor_ui::MessTable::parse_bytes(
        b"\"m0\"\n\"m1\"\n\"m2\"\n\"Laps %d of %d\"\n\"Wrong way.\"\n\"Restart.\"\n\"Checkpoint %d\"\n",
    );
    assert_eq!(format_race_notice(&mess, 3, 2, 3), "Laps 2 of 3");
    assert_eq!(format_race_notice(&mess, 6, 0, 3), "Wrong way. Restart.");
    assert_eq!(format_race_notice(&mess, 7, 1, 3), "Checkpoint 1");
}

#[test]
fn stage4d5_packet_b_skidmark_corner_projection_and_tree_spring_sway() {
    // 1. Per-corner skidmark projection conforms all 4 quad corners to sloped terrain (+0.06 m).
    let mut r = LiveWorldRenderer::new(false);
    let slope_z = |x: f32, y: f32, _rz: f32| Some(0.15 * x + 0.05 * y);
    r.push_trail_sample_projected(
        TrailFollowVisualEvent {
            wheel_idx: 0,
            trail_kind: 0,
            point: Vec3::new(0.0, 0.0, 0.0),
            normal: Vec3::new(0.0, 0.0, 1.0),
            width: 0.6,
            game_time: 0.0,
        },
        slope_z,
    );
    r.push_trail_sample_projected(
        TrailFollowVisualEvent {
            wheel_idx: 0,
            trail_kind: 0,
            point: Vec3::new(0.0, 0.5, 0.025),
            normal: Vec3::new(0.0, 0.0, 1.0),
            width: 0.6,
            game_time: 0.02,
        },
        slope_z,
    );
    assert_eq!(r.skidmark_quads.len(), 1);
    for v in &r.skidmark_quads[0].verts {
        let expected = 0.15 * v.pos[0] + 0.05 * v.pos[1] + 0.06;
        assert!(
            (v.pos[2] - expected).abs() < 1e-4,
            "corner ({},{}) z={} expected {}",
            v.pos[0],
            v.pos[1],
            v.pos[2],
            expected
        );
    }

    // 2. Presentation-only `Sign_Swing` spring oscillates after impulse and decays cleanly.
    let nid = NodeId(77);
    r.push_tree_swing(TreeSwingVisualEvent {
        tree_node: nid,
        impulse_xy: [8_000.0, 0.0],
        radius: 4.0,
    });
    r.step_tree_springs(0.05);
    let disp = r.tree_sway_offsets.get(&nid).copied().unwrap_or([0.0, 0.0]);
    assert!(disp[0] > 0.01, "expected positive X sway, got {disp:?}");
    for _ in 0..250 {
        r.step_tree_springs(0.03);
    }
    assert!(
        !r.tree_sway_offsets.contains_key(&nid),
        "damped spring must decay and prune"
    );

    // 3. Regression (review #3): sloped road shadow conforms to 3D plane (never flattens to constant Z).
    let slope_n = Vec3::new(0.0, -0.25, 1.0).normalized();
    let sloped_rec = [SurfaceRecord {
        point: [0.0, 0.0, 10.0],
        normal: [slope_n.x, slope_n.y, slope_n.z],
    }];
    let corners = [
        Vec3::new(-1.0, 2.0, 10.5),
        Vec3::new(1.0, 2.0, 10.5),
        Vec3::new(-1.0, -2.0, 9.5),
        Vec3::new(1.0, -2.0, 9.5),
    ];
    let shadow_v = build_vehicle_shadow_mesh_with_terrain(corners, 1.5, 4, 0.6, &sloped_rec, None);
    assert!(!shadow_v.is_empty());
    let min_z = shadow_v
        .iter()
        .map(|v| v.pos[2])
        .fold(f32::INFINITY, f32::min);
    let max_z = shadow_v
        .iter()
        .map(|v| v.pos[2])
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        max_z - min_z > 0.7,
        "sloped shadow must conform across Y slope, not flatten (min_z={min_z}, max_z={max_z})"
    );

    // 4. Regression (review #4): headlight obstacle ray ignores uphill road normals & clips vertical walls.
    let lamp = Vec3::new(0.0, 3.0, 1.0);
    assert_eq!(
        clip_headlight_ray_hit(lamp, Vec3::new(0.0, 8.0, 1.5), Vec3::new(0.0, -0.18, 0.98)),
        None,
        "uphill road normal must not clip headlight beam"
    );
    let wall_len =
        clip_headlight_ray_hit(lamp, Vec3::new(0.0, 9.0, 1.0), Vec3::new(0.0, -1.0, 0.0));
    assert!(
        wall_len.is_some_and(|d| (d - 6.0).abs() < 1e-4),
        "vertical wall 6 m ahead of lamp must clip to 6.0 m, got {wall_len:?}"
    );
}

#[test]
fn stage4d6_windscreen_masks_explosions_dust_and_offroad_beep() {
    // 1. Phase 6.2 (`DEV-040`) soft rounded 3×4 teardrop bead (`15` core, `10` rim, `6` tail),
    //    running streak = 1×1 rivulet, no evaporation during rain, wiper clears cleanly.
    let mut ws = WindscreenRainState::new();
    ws.mark_droplet(64, 64, true);
    assert_eq!(ws.wet_pixel_count(), 8);
    assert_eq!(ws.alpha_buf[64 * WindscreenRainState::SURF_SIZE + 64], 15);
    assert_eq!(ws.alpha_buf[65 * WindscreenRainState::SURF_SIZE + 64], 15);
    assert_eq!(ws.alpha_buf[63 * WindscreenRainState::SURF_SIZE + 64], 10);
    assert_eq!(ws.alpha_buf[66 * WindscreenRainState::SURF_SIZE + 64], 6);
    // Wiping across (64, 64) clears stamped core pixels.
    ws.clear_blade_line(58, 64, 70, 64);
    assert_eq!(ws.alpha_buf[64 * WindscreenRainState::SURF_SIZE + 64], 0);

    // Running streak outside wiper arc survives while wipers run, and does not evaporate in rain.
    ws.reset();
    ws.wipers_off = 0;
    ws.flags = 2 | 4 | 8;
    ws.mark_droplet(10, 10, false);
    assert_eq!(ws.alpha_buf[10 * WindscreenRainState::SURF_SIZE + 10], 15);
    ws.flakes.push((10, 10));
    let _ = ws.step(1.0 / 30.0, 0.9, false, 10.0, 15.0, true);
    assert!(
        ws.flakes.contains(&(10, 10)),
        "unwiped streak at (10, 10) must survive wiper pass"
    );
    assert_eq!(
        ws.alpha_buf[10 * WindscreenRainState::SURF_SIZE + 10],
        15,
        "raindrops must accumulate without evaporating while raining"
    );

    // 2. Ballistic burning debris embers spawn on `push_gas_pump_explosion` and emit smoke
    //    trail puffs during `step_vehicle_particles`, while `WheelDust` applies swirl drift.
    let mut r = LiveWorldRenderer::new(false);
    r.push_gas_pump_explosion(Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 0.0, 1.0));
    assert_eq!(r.burning_debris.len(), 5);
    r.vehicle_particles.clear();
    let p_dust = Vec3::new(1.0, 2.0, 0.5);
    r.push_vehicle_particle(VehicleParticle {
        kind: VehicleParticleKind::WheelDust,
        pos: p_dust,
        prev_pos: p_dust,
        vel: Vec3::ZERO,
        age: 0.0,
        prev_age: 0.0,
        ttl: 2.0,
        size0: 2.0,
        size1: 4.0,
        alpha0: 1.0,
        alpha1: 0.2,
        drag: 0.0,
        swirl_rad: 0.0,
        prev_swirl_rad: 0.0,
        swirl_speed: 0.4,
        tint: retail_dust_color_tint(1.0, 0),
        variant: 0,
    });
    let dummy_host = NativeWorldHost::new(Arc::new(openkor_vfs::MemoryVfs::new()));
    r.step_vehicle_particles(&dummy_host, 0.1, Vec3::ZERO);
    assert!(
        r.vehicle_particles.iter().any(|p| matches!(
            p.kind,
            VehicleParticleKind::VehicleFireSmoke | VehicleParticleKind::VehicleFlame
        )),
        "ballistic burning debris must emit trailing smoke/flame puffs during flight"
    );
    let dust_after = r
        .vehicle_particles
        .iter()
        .find(|p| p.kind == VehicleParticleKind::WheelDust)
        .expect("wheel dust particle stays alive");
    assert!(
        dust_after.pos.x > 1.01,
        "WheelDust Puff_CircleStep swirl must drift X when swirl_rad=0"
    );
    r.reset_transient_fx();
    assert!(r.burning_debris.is_empty());
    assert!(r.hood_blow_fountains.is_empty());

    // 3. Retail `DustColor` (`252..=254`) produces 3 distinct daylight-scaled tints.
    let c0 = retail_dust_color_tint(1.0, 0);
    let c1 = retail_dust_color_tint(1.0, 1);
    let c2 = retail_dust_color_tint(1.0, 2);
    assert_ne!(c0, c1);
    assert_ne!(c1, c2);
    assert!(retail_dust_color_tint(0.2, 0)[0] < c0[0]);

    // 4. Retail `g_hd696348` off-road warning window (`80 < st < 100`).
    assert!(!is_offroad_warning_margin(80.0));
    assert!(is_offroad_warning_margin(80.5));
    assert!(is_offroad_warning_margin(99.5));
    assert!(!is_offroad_warning_margin(100.0));
    assert!(!is_offroad_warning_margin(f64::NAN));
}

#[test]
fn wheel_dust_continuous_rate_fifo_eviction_and_rain_gate() {
    // 1. Retail `Fx_TruckStill()` wet/rain gate (including NaN pass-through).
    assert!(wheel_dust_allowed(0.0, 0.0));
    assert!(wheel_dust_allowed(0.7, 0.001));
    assert!(wheel_dust_allowed(f32::NAN, f32::NAN));
    assert!(!wheel_dust_allowed(0.71, 0.0));
    assert!(!wheel_dust_allowed(0.0, 0.01));

    // 2. Retail 20 Hz density normalization at 0 Hz, 60 Hz, and 20 Hz.
    assert_eq!(wheel_dust_spawn_prob(0.0), 0.0);
    assert_eq!(wheel_dust_spawn_prob(-0.1), 0.0);
    assert!((wheel_dust_spawn_prob(1.0 / 20.0) - 0.80).abs() < 1e-6);
    assert!((wheel_dust_spawn_prob(1.0 / 60.0) - (0.80 / 3.0)).abs() < 1e-6);
    assert_eq!(wheel_dust_spawn_prob(0.1), 0.80);

    // 2b. Near-camera & spawn fade (`Sprite_DrawStrip` `depth > 1.0` + smooth ramp).
    assert_eq!(wheel_dust_alpha_scale(0.0, 5.0), 0.0);
    assert_eq!(wheel_dust_alpha_scale(0.5, 1.0), 0.0);
    assert_eq!(wheel_dust_alpha_scale(0.5, -2.0), 0.0);
    assert_eq!(wheel_dust_alpha_scale(f32::NAN, 5.0), 0.0);
    assert_eq!(wheel_dust_alpha_scale(0.5, f32::NAN), 0.0);
    assert!((wheel_dust_alpha_scale(0.075, 2.0) - 0.25).abs() < 1e-6);
    assert_eq!(wheel_dust_alpha_scale(0.20, 3.5), 1.0);

    // 3. Oldest-dust FIFO eviction keeps emitting continuously past `MAX_ACTIVE_WHEEL_DUST`
    //    without evicting non-dust particles.
    let mut r = LiveWorldRenderer::new(false);
    let p_ex = Vec3::new(-9.0, 0.0, 1.0);
    r.push_vehicle_particle(VehicleParticle {
        kind: VehicleParticleKind::ExhaustSmoke,
        pos: p_ex,
        prev_pos: p_ex,
        vel: Vec3::ZERO,
        age: 0.0,
        prev_age: 0.0,
        ttl: 1.0,
        size0: 0.5,
        size1: 2.0,
        alpha0: 1.0,
        alpha1: 0.2,
        drag: 0.0,
        swirl_rad: 0.0,
        prev_swirl_rad: 0.0,
        swirl_speed: 0.0,
        tint: [1.0, 1.0, 1.0],
        variant: 0,
    });
    let mut active = 0usize;
    for i in 0..(MAX_ACTIVE_WHEEL_DUST + 25) {
        let p_wd = Vec3::new(i as f32, 0.0, 0.5);
        r.push_wheel_dust_particle(
            VehicleParticle {
                kind: VehicleParticleKind::WheelDust,
                pos: p_wd,
                prev_pos: p_wd,
                vel: Vec3::ZERO,
                age: 0.0,
                prev_age: 0.0,
                ttl: 3.0,
                size0: 2.0,
                size1: 4.0,
                alpha0: 1.0,
                alpha1: 0.2,
                drag: 0.7,
                swirl_rad: 0.0,
                prev_swirl_rad: 0.0,
                swirl_speed: 0.4,
                tint: [1.0, 1.0, 1.0],
                variant: 0,
            },
            &mut active,
        );
    }
    assert_eq!(active, MAX_ACTIVE_WHEEL_DUST);
    assert_eq!(
        r.vehicle_particles
            .iter()
            .filter(|p| p.kind == VehicleParticleKind::WheelDust)
            .count(),
        MAX_ACTIVE_WHEEL_DUST
    );
    assert_eq!(
        r.vehicle_particles
            .iter()
            .filter(|p| p.kind == VehicleParticleKind::ExhaustSmoke)
            .count(),
        1,
        "FIFO wheel dust eviction must not drop ExhaustSmoke"
    );
    let newest_x = r
        .vehicle_particles
        .iter()
        .rev()
        .find(|p| p.kind == VehicleParticleKind::WheelDust)
        .expect("newest wheel dust")
        .pos
        .x;
    let oldest_x = r
        .vehicle_particles
        .iter()
        .find(|p| p.kind == VehicleParticleKind::WheelDust)
        .expect("oldest wheel dust")
        .pos
        .x;
    assert_eq!(newest_x, (MAX_ACTIVE_WHEEL_DUST + 24) as f32);
    assert_eq!(oldest_x, 25.0);

    // 4. Full shared queue (`MAX_VEHICLE_PARTICLES`) with interleaved `push_vehicle_particle`
    //    evicting front `WheelDust` keeps `active` synchronized and never exceeds capacity.
    let mut r2 = LiveWorldRenderer::new(false);
    let mk = |kind: VehicleParticleKind, x: f32| {
        let p = Vec3::new(x, 0.0, 0.5);
        VehicleParticle {
            kind,
            pos: p,
            prev_pos: p,
            vel: Vec3::ZERO,
            age: 0.0,
            prev_age: 0.0,
            ttl: 3.0,
            size0: 2.0,
            size1: 4.0,
            alpha0: 1.0,
            alpha1: 0.2,
            drag: 0.7,
            swirl_rad: 0.0,
            prev_swirl_rad: 0.0,
            swirl_speed: 0.4,
            tint: [1.0, 1.0, 1.0],
            variant: 0,
        }
    };
    let mut active2 = 0usize;
    for i in 0..MAX_ACTIVE_WHEEL_DUST {
        r2.push_wheel_dust_particle(mk(VehicleParticleKind::WheelDust, i as f32), &mut active2);
    }
    // Fill remaining slots + 10 extra ExhaustSmoke particles via `push_vehicle_particle`
    // so 10 front `WheelDust` entries are evicted without updating `active2`.
    let extra_exhaust = (MAX_VEHICLE_PARTICLES - MAX_ACTIVE_WHEEL_DUST) + 10;
    for i in 0..extra_exhaust {
        r2.push_vehicle_particle(mk(VehicleParticleKind::ExhaustSmoke, i as f32));
    }
    assert_eq!(r2.vehicle_particles.len(), MAX_VEHICLE_PARTICLES);
    assert_eq!(active2, MAX_ACTIVE_WHEEL_DUST); // intentionally stale before next dust push
    // Next `push_wheel_dust_particle` must resync `active2` (502 -> 501 after front dust pop -> 502).
    r2.push_wheel_dust_particle(mk(VehicleParticleKind::WheelDust, 9999.0), &mut active2);
    let actual_dust = r2
        .vehicle_particles
        .iter()
        .filter(|p| p.kind == VehicleParticleKind::WheelDust)
        .count();
    assert_eq!(r2.vehicle_particles.len(), MAX_VEHICLE_PARTICLES);
    assert_eq!(active2, actual_dust);
    assert_eq!(actual_dust, MAX_ACTIVE_WHEEL_DUST - 10);
}

#[test]
fn stage5b_interp_cache_blends_camera_vehicles_siren_wrap_and_snaps_on_look_and_teleport() {
    // 1. Forward modular siren wraparound across 2*PI never flashes backward through PI.
    let tau = core::f32::consts::TAU;
    let mid_wrap = lerp_siren_phase(tau - 0.15, 0.15, 0.5);
    assert!(
        mid_wrap < 0.05 || (tau - mid_wrap) < 0.05,
        "siren wrap must cross 0/TAU forward, got {mid_wrap}"
    );
    let beacon = beacon_angle_from_phase(tau - 0.2);
    assert!(
        (beacon - (-0.2)).abs() < 1e-4,
        "beacon_angle must map (PI, TAU) to (-PI, 0), got {beacon}"
    );
    // Large jump (> PI forward, e.g. 0.5 -> 4.0 where delta = 3.5 > PI) snaps cleanly to curr.
    assert!((lerp_siren_phase(0.5, 4.0, 0.5) - 4.0).abs() < 1e-5);

    // 2. InterpPoseCache blends vehicle chassis, wheels, rock, cab, and game_time,
    //    and snaps on > 25 m teleport or car_type/hidden->visible transitions.
    let mut cache = InterpPoseCache::default();
    let car_id = TruckCarId::new(1, 1).unwrap();
    let prev_mat = Mat3x4::translation(Vec3::new(0.0, 0.0, 0.0));
    let curr_mat = Mat3x4::translation(Vec3::new(10.0, 0.0, 0.0));
    let prev_w = Mat3x4::rotation_x(0.0);
    let curr_w = Mat3x4::rotation_x(0.6);
    let mut prev_wheels = [Mat3x4::IDENTITY; 8];
    let mut curr_wheels = [Mat3x4::IDENTITY; 8];
    prev_wheels[0] = prev_w;
    curr_wheels[0] = curr_w;
    cache.vehicles.insert(
        car_id,
        PrevVehiclePose {
            car_type: 3,
            hidden: false,
            visual_world_mat: prev_mat,
            wheel_count: 4,
            wheel_mats: prev_wheels,
            rock_x: 0.0,
            rock_y: -0.2,
            siren_phase: tau - 0.2,
        },
    );
    cache.cab = Some(PrevCabState {
        car_id,
        speed_mps: 10.0,
        fwd_speed_mps: 10.0,
        rpm: 20.0,
        fuel: 0.4,
        steer_pedal: -0.5,
        wiper_rot_y: -1.0,
    });
    cache.game_time = 10.0;
    cache.valid = true;

    let curr_pose = PrevVehiclePose {
        car_type: 3,
        hidden: false,
        visual_world_mat: curr_mat,
        wheel_count: 4,
        wheel_mats: curr_wheels,
        rock_x: 0.4,
        rock_y: 0.2,
        siren_phase: 0.2,
    };
    let (m, ws, rx, ry, sp) = cache.interpolate_vehicle(car_id, curr_pose, 0.5);
    assert!((m.m[9] - 5.0).abs() < 1e-4);
    assert!((rx - 0.2).abs() < 1e-4 && ry.abs() < 1e-4);
    assert!(sp < 0.05 || (tau - sp) < 0.05);
    assert!((ws[0].m[4] - 0.3_f32.cos()).abs() < 0.05);

    // Teleport > 25 m snaps directly to curr.
    let far_mat = Mat3x4::translation(Vec3::new(100.0, 0.0, 0.0));
    let (m_far, _, _, _, _) = cache.interpolate_vehicle(
        car_id,
        PrevVehiclePose {
            visual_world_mat: far_mat,
            ..curr_pose
        },
        0.5,
    );
    assert!((m_far.m[9] - 100.0).abs() < 1e-4);

    // Cab & game_time midpoint blend.
    let (sp_mps, fwd_mps, rpm, fuel, steer, wiper) = cache.interpolate_cab(
        PrevCabState {
            car_id,
            speed_mps: 20.0,
            fwd_speed_mps: 18.0,
            rpm: 30.0,
            fuel: 0.8,
            steer_pedal: 0.5,
            wiper_rot_y: 0.0,
        },
        0.5,
    );
    assert!((sp_mps - 15.0).abs() < 1e-4);
    assert!((fwd_mps - 14.0).abs() < 1e-4);
    assert!((rpm - 25.0).abs() < 1e-4);
    assert!((fuel - 0.6).abs() < 1e-4);
    assert!(steer.abs() < 1e-4);
    assert!((wiper - (-0.5)).abs() < 1e-4);
    assert!(
        (cache.interpolate_game_time(10.0 + FIXED_SIM_DT_SECS, 0.5)
            - (10.0 + FIXED_SIM_DT_SECS * 0.5))
            .abs()
            < 1e-6
    );

    // Camera & eye_frame snap cleanly when `look_dir_1396` changes (no 90° wrong-way whip).
    let vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::MemoryVfs::new());
    let mut host = NativeWorldHost::new(vfs);
    host.env.scene.camera_matrix = Mat3x4::translation(Vec3::new(10.0, 0.0, 0.0));
    host.world.core.player_view.eye_frame_mat_1568 = Mat3x4::translation(Vec3::new(1.0, 2.0, 3.0));
    host.world.core.player_view.camera_mode_1400 = 0;
    host.world.core.player_view.look_dir_1396 = 0;
    cache.camera_matrix = Mat3x4::IDENTITY;
    cache.eye_frame_mat = Mat3x4::IDENTITY;
    cache.camera_mode = 0;
    cache.look_dir = 0;
    cache.player_car = None;

    let cam_mid = cache.interpolate_camera(&host, 0.5);
    let eye_mid = cache.interpolate_eye_frame(&host, 0.5);
    assert!((cam_mid.m[9] - 5.0).abs() < 1e-4);
    assert!((eye_mid.m[10] - 1.0).abs() < 1e-4);

    // Changing look_dir_1396 (Look Left) snaps both camera and eye_frame immediately.
    host.world.core.player_view.look_dir_1396 = 1;
    let cam_snap = cache.interpolate_camera(&host, 0.0);
    let eye_snap = cache.interpolate_eye_frame(&host, 0.0);
    assert!((cam_snap.m[9] - 10.0).abs() < 1e-4);
    assert!((eye_snap.m[10] - 2.0).abs() < 1e-4);
}

#[test]
fn stage5b_step_sim_alpha_lifecycle_cab_look_invariance_and_oracle_invariance() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = game_dir();
    if !dir.join("ENV").join("ap.b3d").is_file() {
        return;
    }
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));

    // 1. Unlocked session vs unrendered baseline: Oracle invariance across alpha = 0.0 / 0.5 / 1.0.
    let mut baseline = NativeWorldHost::new(Arc::clone(&vfs));
    baseline.boot_assets().expect("boot baseline");
    baseline
        .start_new_game("Stage5bOracle")
        .expect("start baseline");

    let mut live = LiveGameSession::open(
        Arc::clone(&vfs),
        LiveGameConfig {
            driver_name: "Stage5bOracle".to_owned(),
            silent_audio: true,
            music_enabled: false,
            start_in_menu: false,
            vsync_override: Some(false),
            max_fps_override: Some(240),
            render_interpolation_override: Some(true),
            ..LiveGameConfig::default()
        },
    )
    .expect("open live");
    assert_eq!(
        live.presentation_pacing(),
        PresentationPacing {
            vsync: false,
            max_fps: 240,
            render_interpolation: true,
        }
    );

    let mut engine = match RenderEngine::new_offscreen(RenderConfig {
        width: 320,
        height: 240,
        vsync: false,
        ..RenderConfig::default()
    }) {
        Ok(e) => e,
        Err(_) => return,
    };

    let mut sim_ms = 0.0;
    let step_ms = FIXED_SIM_DT_SECS * 1000.0;
    for f in 0..4u64 {
        sim_ms += step_ms;
        let _ = baseline.step_frame(sim_ms);
        live.step_one_fixed_frame();
        for &alpha in &[0.0_f32, 0.5_f32, 1.0_f32] {
            let batches = live.render(&mut engine, alpha).expect("render alpha");
            assert!(batches > 0, "frame {f} alpha {alpha} emitted 0 batches");
        }
        assert_eq!(
            live.host.oracle_frame_snapshot(f, false),
            baseline.oracle_frame_snapshot(f, false),
            "Oracle snapshot diverged at frame {f}"
        );
    }

    // 2. Manual pause holds last_render_alpha; +1 кадр returns 1.0; paused teleport snaps cache.
    let (_, mid_alpha) = live.step_sim(FIXED_SIM_DT_SECS * 0.4);
    assert!(
        (mid_alpha - 0.4).abs() < 0.05,
        "expected ~0.4 alpha, got {mid_alpha}"
    );
    live.paused = true;
    let (p_steps, p_alpha) = live.step_sim(FIXED_SIM_DT_SECS * 0.5);
    assert_eq!(p_steps, 0);
    assert!(
        (p_alpha - mid_alpha).abs() < 1e-5,
        "manual pause must hold last_render_alpha without snapping backward"
    );
    live.paused = false;
    live.dev_sim_paused = true;
    live.dev_step_once = true;
    let (s_steps, s_alpha) = live.step_sim(FIXED_SIM_DT_SECS * 0.2);
    assert_eq!(s_steps, 1);
    assert!(
        (s_alpha - 1.0).abs() < 1e-5,
        "+1 step must render exact curr"
    );

    // Paused DevMenu teleport clears prev cache so render reflects new position immediately.
    assert!(live.renderer.interp.valid);
    live.execute_ui_actions(vec![UiAction::TeleportTown { town_index: 0 }]);
    assert!(
        !live.renderer.interp.valid,
        "paused teleport must clear InterpPoseCache"
    );

    // 3. cab_look_yaw slews at real render dt (60 Hz == 240 Hz) and render() never mutates it.
    live.dev_sim_paused = false;
    live.host.world.core.player_view.camera_mode_1400 = 0;
    live.host.world.core.player_view.look_dir_1396 = 1;
    live.renderer.cab_look_yaw = 0.0;
    for _ in 0..6 {
        live.step_cab_look_yaw(1.0 / 60.0);
    }
    let yaw_60 = live.renderer.cab_look_yaw;
    live.renderer.cab_look_yaw = 0.0;
    for _ in 0..24 {
        live.step_cab_look_yaw(1.0 / 240.0);
    }
    let yaw_240 = live.renderer.cab_look_yaw;
    assert!(
        (yaw_60 - yaw_240).abs() < 0.03,
        "cab_look_yaw must match across 60 Hz ({yaw_60}) and 240 Hz ({yaw_240})"
    );
    let _ = live.render(&mut engine, 0.5).expect("redraw 1");
    let _ = live.render(&mut engine, 0.5).expect("redraw 2");
    assert!(
        (live.renderer.cab_look_yaw - yaw_240).abs() < 1e-6,
        "render() must not double-slew cab_look_yaw"
    );

    // 4. Lockstep mode forces alpha = 1.0.
    live.config.lockstep_60hz = true;
    let (_, lock_alpha) = live.step_sim(FIXED_SIM_DT_SECS * 0.35);
    assert!((lock_alpha - 1.0).abs() < 1e-6);

    // 5. Paused `SLRECOVER` cheat snaps `InterpPoseCache` immediately.
    live.config.lockstep_60hz = false;
    live.step_one_fixed_frame();
    assert!(live.renderer.interp.valid);
    live.paused = true;
    live.apply_retail_cheat(6);
    assert!(
        !live.renderer.interp.valid,
        "SLRECOVER cheat must snap InterpPoseCache"
    );

    // 6. Mid-substep replay EOF break zeroes sim_accum and returns alpha = 1.0.
    live.paused = false;
    live.host.env.paused = false;
    live.sim_accum = 0.0;
    live.playing_replay = Some(ActiveReplayPlayback::new(
        String::new(),
        TrReplay {
            header: TrReplayHeader::default(),
            frames: Vec::new(),
        },
    ));
    let (eof_steps, eof_alpha) = live.step_sim(FIXED_SIM_DT_SECS * 1.45);
    assert_eq!(eof_steps, 1);
    assert!(live.paused, "empty replay EOF must pause session");
    assert!(
        (eof_alpha - 1.0).abs() < 1e-6 && live.sim_accum == 0.0,
        "substep-break freeze must zero sim_accum and return alpha=1.0, got {eof_alpha}"
    );
}

#[test]
fn retail_trailer_detach_10s_alarm_and_gravel_material_filter() {
    // 1. Retail `Radio_Update` (`g_64b5f0 = 10000 ms`): uncoupling transitions
    //    `1 -> 2` and keeps blinking/beeping for exact `10.0 s`, then expires to `0`.
    let mut detached_at = -10.0;
    let mut st = step_trailer_hud_state(0, &mut detached_at, true, 5.0);
    assert_eq!(st, 1);

    st = step_trailer_hud_state(st, &mut detached_at, false, 12.0);
    assert_eq!(st, 2);
    assert!((detached_at - 12.0).abs() < 1e-9);

    // Still active at +5.0 s and +10.0 s inclusive (`now > lim` check in).
    assert_eq!(step_trailer_hud_state(st, &mut detached_at, false, 17.0), 2);
    assert_eq!(step_trailer_hud_state(st, &mut detached_at, false, 22.0), 2);
    // Expires strictly after 10.0 s.
    assert_eq!(
        step_trailer_hud_state(st, &mut detached_at, false, 22.05),
        0
    );

    // Re-coupling during the 10 s window cancels the alarm immediately (`2 -> 1`).
    let mut detached_at2 = 12.0;
    assert_eq!(step_trailer_hud_state(2, &mut detached_at2, true, 14.0), 1);

    // 2. Retail `Vehicle_Sounds` (`vehicle.cpp:3601-3615`): `stonesSound` responds ONLY to
    //    `mat_kind0 == 1 && (mat_kind1 == 2 || mat_kind1 == 6)`, NOT wet/water `4 | 7 | 9`.
    let mut wheels = [openkor_world::vehicle::CabWheelSoundSample::default(); 4];
    for wc in &mut wheels {
        wc.touching = 1;
        wc.has_material = true;
        wc.mat_kind0 = 1;
        wc.mat_kind1 = 4; // wet/water surface must NOT trigger gravel
    }
    assert_eq!(compute_gravel_sound_vol(0, 0, [0, 0], 8.0, &wheels), 0.0);

    // 2 wheels on sand/gravel (`kind1 = 2`, `kind1 = 6`) at `speed = 8.0`:
    // `sqrt((8 - 1) / 7) * (2 * 0.25) = 0.5`.
    wheels[0].mat_kind1 = 2;
    wheels[1].mat_kind1 = 6;
    let vol = compute_gravel_sound_vol(0, 0, [0, 0], 8.0, &wheels);
    assert!(
        (vol - 0.5).abs() < 1e-5,
        "expected 0.5 gravel vol, got {vol}"
    );

    // Front wheel airborne suppresses gravel (`!airborne[0] && !airborne[1]`).
    assert_eq!(compute_gravel_sound_vol(0, 0, [1, 0], 8.0, &wheels), 0.0);
}

#[test]
fn movie_playback_intro_demo_ingame_endgame_and_skip_rules() {
    let dir = game_dir();
    if !dir.join("Kotr.avi").is_file() || !dir.join("trp.bne").is_file() {
        return;
    }
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        Arc::clone(&vfs),
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            start_in_menu: true,
            enable_movies: true,
            ..LiveGameConfig::default()
        },
    )
    .expect("open with intro movie");
    assert!(live.is_movie_playing(), "Kotr.avi intro should auto-start");

    let mk_key = |code: KeyCode, vk: u32, pressed: bool, repeat: bool| AppEvent::Key {
        code,
        vk,
        cp1251_char: 0,
        modifiers: crate::event::Modifiers::default(),
        pressed,
        repeat,
    };

    // Bare modifiers, driving keys, right-click, and key auto-repeat must NOT skip the movie.
    live.handle_event(&mk_key(KeyCode::LShift, 0x10, true, false));
    live.handle_event(&mk_key(KeyCode::LCtrl, 0x11, true, false));
    live.handle_event(&mk_key(KeyCode::LAlt, 0x12, true, false));
    live.handle_event(&mk_key(KeyCode::LSuper, 0x5B, true, false));
    live.handle_event(&mk_key(KeyCode::ArrowUp, 0x26, true, false));
    live.handle_event(&mk_key(KeyCode::W, b'W' as u32, true, false));
    live.handle_event(&AppEvent::MouseButton {
        button: MouseButton::Right,
        pressed: true,
        x: 50.0,
        y: 50.0,
    });
    live.handle_event(&mk_key(KeyCode::Space, 0x20, true, true));
    assert!(live.is_movie_playing());

    // Offscreen render draws 1 letterboxed movie quad without touching UI.
    let mut engine = RenderEngine::new_offscreen(RenderConfig {
        width: 320,
        height: 240,
        vsync: false,
        ..RenderConfig::default()
    })
    .ok();
    if let Some(eng) = engine.as_mut() {
        assert_eq!(live.render(eng, 1.0).expect("render intro movie"), 1);
    }

    // Non-repeat key skips intro into MainMenu.
    live.handle_event(&mk_key(KeyCode::Escape, 0x1B, true, false));
    assert!(!live.is_movie_playing());
    assert!(matches!(live.ui.screen, UiScreen::MainMenu { .. }));

    // Demo mode: Enter/NumpadEnter must NOT skip, while Space/Mouse/Touch do.
    live.execute_ui_actions(vec![UiAction::PlayMovie {
        filename: "KotrDemo.avi".to_owned(),
        mode: UiMovieMode::Demo,
    }]);
    assert!(live.is_movie_playing());
    live.handle_event(&mk_key(KeyCode::Enter, 0x0D, true, false));
    live.handle_event(&mk_key(KeyCode::NumpadEnter, 0x0D, true, false));
    assert!(live.is_movie_playing(), "Enter must not skip Demo");
    live.handle_touch(TouchEvent {
        id: 1,
        phase: AppTouchPhase::Started,
        x: 10.0,
        y: 10.0,
    });
    assert!(!live.is_movie_playing(), "Touch Started must skip Demo");

    // StartNewGame with absent KotrNewgame.avi falls through directly to Loading -> world boot.
    live.execute_ui_actions(vec![UiAction::StartNewGame {
        driver_name: "MovieTest".to_owned(),
        options: SinglePlayerStartOptions::default(),
    }]);
    assert!(!live.is_movie_playing());
    assert!(live.ui.screen.is_loading());
    let _ = live.step_sim(FIXED_SIM_DT_SECS);
    assert!(live.world_loaded);

    // Queue both a mid-game movie (Arrest -> trp.bne) and an end-game event (Wrecked -> trirr.bne)
    // on the same tick: trp.bne must play first while pending_end_game waits.
    live.host.env.ui_events.push_movie(UiMovieKind::Arrest);
    live.host.env.ui_events.pending_end_game = Some(UiEndGameKind::Wrecked);
    let sim_before = live.sim_frame_count;
    let (steps, _) = live.step_sim(FIXED_SIM_DT_SECS * 3.0);
    assert_eq!(
        steps, 1,
        "step_sim must break out of substeps when movie triggers"
    );
    assert_eq!(live.sim_frame_count, sim_before + 1);
    assert!(live.is_movie_playing());
    assert_eq!(
        live.host.env.ui_events.pending_end_game,
        Some(UiEndGameKind::Wrecked),
        "pending_end_game must wait while mid-game clip plays"
    );

    // Stepping while movie is active must NOT advance simulation.
    let (paused_steps, _) = live.step_sim(FIXED_SIM_DT_SECS * 2.0);
    assert_eq!(paused_steps, 0);
    assert_eq!(live.sim_frame_count, sim_before + 1);

    // During in-game grace period (DEV-055), even Escape and mouse clicks must NOT skip trp.bne.
    live.handle_event(&mk_key(KeyCode::Escape, 0x1B, true, false));
    live.handle_event(&AppEvent::MouseButton {
        button: MouseButton::Left,
        pressed: true,
        x: 50.0,
        y: 50.0,
    });
    assert!(
        live.is_movie_playing(),
        "in-game grace period must block early skips"
    );

    // Advance past IN_GAME_SKIP_GRACE_SECS (0.75 s).
    for _ in 0..8 {
        let (st, _) = live.step_sim(0.1);
        assert_eq!(st, 0);
    }
    assert!(live.is_movie_playing());

    // After grace period, driving keys, Space, mouse clicks, and single touch tap still must NOT skip.
    live.handle_event(&mk_key(KeyCode::ArrowUp, 0x26, true, false));
    live.handle_event(&mk_key(KeyCode::Space, 0x20, true, false));
    live.handle_event(&AppEvent::MouseButton {
        button: MouseButton::Left,
        pressed: true,
        x: 50.0,
        y: 50.0,
    });
    live.handle_touch(TouchEvent {
        id: 2,
        phase: AppTouchPhase::Started,
        x: 10.0,
        y: 10.0,
    });
    live.handle_touch(TouchEvent {
        id: 2,
        phase: AppTouchPhase::Ended,
        x: 10.0,
        y: 10.0,
    });
    assert!(
        live.is_movie_playing(),
        "driving keys, Space, mouse click, and single tap must not skip in-game clip"
    );

    // Second touch tap near the first within the double-tap window skips trp.bne -> next sim step starts trirr.bne.
    let _ = live.step_sim(0.1);
    live.handle_touch(TouchEvent {
        id: 3,
        phase: AppTouchPhase::Started,
        x: 14.0,
        y: 12.0,
    });
    assert!(!live.is_movie_playing());
    assert!(live.ui.economy.is_none());

    let (end_steps, _) = live.step_sim(FIXED_SIM_DT_SECS);
    assert_eq!(end_steps, 1);
    assert!(
        live.is_movie_playing(),
        "trirr.bne must start before EndGame dialog"
    );
    assert!(live.ui.economy.is_none());

    // QuitRequested must still work during an active movie.
    live.handle_event(&AppEvent::QuitRequested);
    assert!(live.should_quit);
    live.should_quit = false;

    // Advance trirr.bne past grace period; Space must not skip, Escape opens EndGameMode::Wrecked.
    for _ in 0..8 {
        let _ = live.step_sim(0.1);
    }
    live.handle_event(&mk_key(KeyCode::Space, 0x20, true, false));
    assert!(
        live.is_movie_playing(),
        "Space must not skip end-game movie"
    );
    live.handle_event(&mk_key(KeyCode::Escape, 0x1B, true, false));
    assert!(!live.is_movie_playing());
    assert!(matches!(
        live.ui.economy,
        Some(EconomyDialog::EndGame {
            mode: EndGameMode::Wrecked,
            ..
        })
    ));

    // With movies disabled, EndGame opens immediately with no movie.
    live.ui.economy = None;
    live.config.enable_movies = false;
    live.host.env.ui_events.pending_end_game = Some(UiEndGameKind::Bankrupt);
    live.step_one_fixed_frame();
    assert!(!live.is_movie_playing());
    assert!(matches!(
        live.ui.economy,
        Some(EconomyDialog::EndGame {
            mode: EndGameMode::Bankrupt,
            ..
        })
    ));

    live.shutdown(engine.as_mut());
}

#[test]
fn start_new_game_defers_world_load_while_kotr_newgame_avi_plays_and_freezes_ui_tick() {
    fn build_minimal_cinepak_avi() -> Vec<u8> {
        let mut strip = Vec::new();
        strip.extend_from_slice(&0x2600u16.to_be_bytes());
        strip.extend_from_slice(&8u16.to_be_bytes());
        strip.extend_from_slice(&[64u8; 4]);
        strip.extend_from_slice(&0x3200u16.to_be_bytes());
        strip.extend_from_slice(&5u16.to_be_bytes());
        strip.push(0);
        let strip_sz = (strip.len() + 12) as u16;
        let total = 10 + strip_sz as usize;
        let mut pkt = Vec::with_capacity(total);
        pkt.extend_from_slice(&[0, 0, ((total >> 8) & 0xFF) as u8, (total & 0xFF) as u8]);
        pkt.extend_from_slice(&4u16.to_be_bytes());
        pkt.extend_from_slice(&4u16.to_be_bytes());
        pkt.extend_from_slice(&1u16.to_be_bytes());
        pkt.extend_from_slice(&0x1000u16.to_be_bytes());
        pkt.extend_from_slice(&strip_sz.to_be_bytes());
        pkt.extend_from_slice(&[0, 0, 0, 0]);
        pkt.extend_from_slice(&4u16.to_be_bytes());
        pkt.extend_from_slice(&4u16.to_be_bytes());
        pkt.extend_from_slice(&strip);

        let push_chunk = |out: &mut Vec<u8>, id: &[u8; 4], payload: &[u8]| {
            out.extend_from_slice(id);
            out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            out.extend_from_slice(payload);
            if (payload.len() & 1) != 0 {
                out.push(0);
            }
        };
        let push_list = |out: &mut Vec<u8>, lt: &[u8; 4], body: &[u8]| {
            out.extend_from_slice(b"LIST");
            out.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
            out.extend_from_slice(lt);
            out.extend_from_slice(body);
            if (body.len() & 1) != 0 {
                out.push(0);
            }
        };
        let mut avih = vec![0u8; 56];
        avih[0..4].copy_from_slice(&83_333u32.to_le_bytes());
        avih[16..20].copy_from_slice(&2u32.to_le_bytes());
        avih[24..28].copy_from_slice(&1u32.to_le_bytes());
        avih[32..36].copy_from_slice(&4u32.to_le_bytes());
        avih[36..40].copy_from_slice(&4u32.to_le_bytes());
        let mut strh = vec![0u8; 56];
        strh[0..4].copy_from_slice(b"vids");
        strh[4..8].copy_from_slice(b"cvid");
        strh[20..24].copy_from_slice(&1u32.to_le_bytes());
        strh[24..28].copy_from_slice(&12u32.to_le_bytes());
        let mut strf = vec![0u8; 40];
        strf[0..4].copy_from_slice(&40u32.to_le_bytes());
        strf[4..8].copy_from_slice(&4i32.to_le_bytes());
        strf[8..12].copy_from_slice(&4i32.to_le_bytes());
        strf[14..16].copy_from_slice(&24u16.to_le_bytes());
        strf[16..20].copy_from_slice(b"cvid");
        let mut strl = Vec::new();
        push_chunk(&mut strl, b"strh", &strh);
        push_chunk(&mut strl, b"strf", &strf);
        let mut hdrl = Vec::new();
        push_chunk(&mut hdrl, b"avih", &avih);
        push_list(&mut hdrl, b"strl", &strl);
        let mut movi = Vec::new();
        push_chunk(&mut movi, b"00dc", &pkt);
        push_chunk(&mut movi, b"00dc", &pkt);
        let mut body = Vec::new();
        body.extend_from_slice(b"AVI ");
        push_list(&mut body, b"hdrl", &hdrl);
        push_list(&mut body, b"movi", &movi);
        let mut riff = Vec::new();
        riff.extend_from_slice(b"RIFF");
        riff.extend_from_slice(&(body.len() as u32).to_le_bytes());
        riff.extend_from_slice(&body);
        riff
    }

    let vfs = Arc::new(openkor_vfs::MemoryVfs::new());
    vfs.write("KotrNewgame.avi", &build_minimal_cinepak_avi())
        .expect("write KotrNewgame.avi");
    let host = NativeWorldHost::new(Arc::clone(&vfs) as Arc<dyn Vfs>);
    let ui = UiController::new(true, "Driver.pl1");
    let mut live = test_live_session(
        host,
        ui,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            start_in_menu: true,
            enable_movies: true,
            ..LiveGameConfig::default()
        },
        false,
    );

    // StartNewGame with KotrNewgame.avi present starts MovieMode::NewGame instead of Loading.
    live.execute_ui_actions(vec![UiAction::StartNewGame {
        driver_name: "NewGameDriver".to_owned(),
        options: SinglePlayerStartOptions::default(),
    }]);
    assert!(live.is_movie_playing());
    assert!(live.pending_load.is_none());
    assert!(live.deferred_new_game.is_some());

    // UI timers must stay frozen while a movie is playing.
    live.ui.hud.trigger_f3_peek();
    let initial_peek = live.ui.hud.f3_peek_timer_ms;
    assert!(initial_peek > 0);
    let _ = live.step_sim(0.05);
    assert!(live.is_movie_playing());
    assert_eq!(
        live.ui.hud.f3_peek_timer_ms, initial_peek,
        "ui.tick must not run while a movie is playing"
    );

    // Skipping KotrNewgame.avi transitions cleanly into PendingWorldLoadKind::NewGame.
    live.handle_event(&AppEvent::Key {
        code: KeyCode::Space,
        vk: 0x20,
        cp1251_char: 0,
        modifiers: crate::event::Modifiers::default(),
        pressed: true,
        repeat: false,
    });
    assert!(!live.is_movie_playing());
    assert!(live.deferred_new_game.is_none());
    assert!(live.ui.screen.is_loading());
    assert!(matches!(
        live.pending_load.as_ref().map(|p| &p.kind),
        Some(PendingWorldLoadKind::NewGame { driver_name, .. }) if driver_name == "NewGameDriver"
    ));
}

#[test]
fn live_session_ingame_movie_skip_routing_enforces_grace_keys_touch_and_gamepad() {
    let vfs = Arc::new(openkor_vfs::MemoryVfs::new());
    vfs.write(
        "trp.bne",
        &crate::movie_player::tests::build_synthetic_cinepak_avi(48, 0),
    )
    .expect("write trp.bne");
    let host = NativeWorldHost::new(Arc::clone(&vfs) as Arc<dyn Vfs>);
    let ui = UiController::new(false, "Driver.pl1");
    let mut live = test_live_session(
        host,
        ui,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            start_in_menu: false,
            enable_movies: true,
            ..LiveGameConfig::default()
        },
        true,
    );
    let pad_idx = live
        .gamepads
        .attach_virtual(crate::gamepad::VirtualGamepad::standard_gamepad("TestPad"));

    let mk_key = |code: KeyCode, vk: u32| AppEvent::Key {
        code,
        vk,
        cp1251_char: 0,
        modifiers: crate::event::Modifiers::default(),
        pressed: true,
        repeat: false,
    };

    // Start an in-game clip (4 seconds @ 12 fps).
    live.active_movie = Some(
        crate::movie_player::MoviePlayer::open(
            vfs.as_ref(),
            "trp.bne",
            crate::movie_player::MovieMode::InGameClip,
            &live.audio,
            false,
        )
        .expect("open synthetic trp.bne"),
    );

    // During grace period, Escape, Start, and double-tap must not skip.
    live.handle_event(&mk_key(KeyCode::Escape, 0x1B));
    live.handle_touch(TouchEvent {
        id: 1,
        phase: AppTouchPhase::Started,
        x: 20.0,
        y: 20.0,
    });
    live.handle_touch(TouchEvent {
        id: 1,
        phase: AppTouchPhase::Ended,
        x: 20.0,
        y: 20.0,
    });
    live.handle_touch(TouchEvent {
        id: 2,
        phase: AppTouchPhase::Started,
        x: 20.0,
        y: 20.0,
    });
    live.handle_touch(TouchEvent {
        id: 2,
        phase: AppTouchPhase::Ended,
        x: 20.0,
        y: 20.0,
    });
    live.gamepads.virtual_mut(pad_idx).unwrap().buttons[7] = true; // Start during grace
    let _ = live.step_sim(0.1);
    live.gamepads.virtual_mut(pad_idx).unwrap().buttons[7] = false;
    assert!(
        live.is_movie_playing(),
        "grace period must block Escape, touch, and Start"
    );

    // Advance past IN_GAME_SKIP_GRACE_SECS.
    for _ in 0..7 {
        let _ = live.step_sim(0.1);
    }
    assert!(live.is_movie_playing());

    // Driving keys, Space, LMB, face gamepad button A, simultaneous two-finger touches,
    // and a single tap must not skip.
    live.handle_event(&mk_key(KeyCode::ArrowUp, 0x26));
    live.handle_event(&mk_key(KeyCode::W, b'W' as u32));
    live.handle_event(&mk_key(KeyCode::Space, 0x20));
    live.handle_event(&AppEvent::MouseButton {
        button: MouseButton::Left,
        pressed: true,
        x: 40.0,
        y: 40.0,
    });
    live.gamepads.virtual_mut(pad_idx).unwrap().buttons[0] = true; // A (boost)
    let _ = live.step_sim(0.1);
    live.gamepads.virtual_mut(pad_idx).unwrap().buttons[0] = false;
    live.handle_touch(TouchEvent {
        id: 3,
        phase: AppTouchPhase::Started,
        x: 30.0,
        y: 30.0,
    });
    live.handle_touch(TouchEvent {
        id: 4,
        phase: AppTouchPhase::Started,
        x: 32.0,
        y: 32.0,
    });
    live.handle_touch(TouchEvent {
        id: 3,
        phase: AppTouchPhase::Ended,
        x: 30.0,
        y: 30.0,
    });
    live.handle_touch(TouchEvent {
        id: 4,
        phase: AppTouchPhase::Ended,
        x: 32.0,
        y: 32.0,
    });
    assert!(
        live.is_movie_playing(),
        "two-finger touch must cancel double-tap rather than skip"
    );

    // Single-finger double tap near the same spot within window skips.
    live.handle_touch(TouchEvent {
        id: 5,
        phase: AppTouchPhase::Started,
        x: 30.0,
        y: 30.0,
    });
    live.handle_touch(TouchEvent {
        id: 5,
        phase: AppTouchPhase::Ended,
        x: 30.0,
        y: 30.0,
    });
    assert!(live.is_movie_playing());
    let _ = live.step_sim(0.1);
    live.handle_touch(TouchEvent {
        id: 6,
        phase: AppTouchPhase::Started,
        x: 35.0,
        y: 34.0,
    });
    assert!(!live.is_movie_playing());

    // Verify Start skip does not leak ignition (`Space` / action 41) into `poll_gamepad_driving`
    // on the same frame when gameplay resumes (`world_loaded == true`).
    live.active_movie = Some(
        crate::movie_player::MoviePlayer::open(
            vfs.as_ref(),
            "trp.bne",
            crate::movie_player::MovieMode::InGameClip,
            &live.audio,
            false,
        )
        .expect("reopen synthetic trp.bne"),
    );
    for _ in 0..8 {
        let _ = live.step_sim(0.1);
    }
    assert!(live.is_movie_playing());
    live.pending_one_frame_vks.clear();
    live.gamepads.virtual_mut(pad_idx).unwrap().buttons[7] = true; // Start (default action 41 = Ignition)
    let _ = live.step_sim(0.05);
    assert!(
        !live.is_movie_playing(),
        "gamepad Start must skip in-game clip after grace period"
    );
    assert!(
        live.pending_one_frame_vks.is_empty(),
        "skipping with Start must not leak ignition action into poll_gamepad_driving"
    );
    live.gamepads.virtual_mut(pad_idx).unwrap().buttons[7] = false;
    let _ = live.step_sim(0.05);

    // Verify Select skip does not leak map cycle (action 35) into `poll_gamepad_driving`.
    let map_before = live.ui.hud.map_mode;
    live.active_movie = Some(
        crate::movie_player::MoviePlayer::open(
            vfs.as_ref(),
            "trp.bne",
            crate::movie_player::MovieMode::InGameClip,
            &live.audio,
            false,
        )
        .expect("reopen synthetic trp.bne for Select"),
    );
    for _ in 0..8 {
        let _ = live.step_sim(0.1);
    }
    live.gamepads.virtual_mut(pad_idx).unwrap().buttons[6] = true; // Select (default action 35 = Map)
    let _ = live.step_sim(0.05);
    assert!(
        !live.is_movie_playing(),
        "gamepad Select must skip in-game clip after grace period"
    );
    assert_eq!(
        live.ui.hud.map_mode, map_before,
        "skipping with Select must not leak map cycle into poll_gamepad_driving"
    );
}

#[test]
fn secondary_keybindings_edge_actions_joystick_preservation_and_f1_help() {
    // 1. `format_f1_binding_label` formats dual bindings, deduplicates identical keys,
    //    and ignores non-keyboard (`<= 0` / `>= 256`) codes.
    assert_eq!(format_f1_binding_label(0x6B, 0xBB), "Num+/=");
    assert_eq!(format_f1_binding_label(0x6D, 0xBD), "Num-/-");
    assert_eq!(format_f1_binding_label(0x2E, i32::from(b'Q')), "Del/Q");
    assert_eq!(format_f1_binding_label(0x24, 0xDB), "Home/[");
    assert_eq!(
        format_f1_binding_label(i32::from(b'Q'), i32::from(b'Q')),
        "Q"
    );
    assert_eq!(format_f1_binding_label(-1, 0xBB), "=");
    assert_eq!(format_f1_binding_label(0x31, 264), "1");
    assert_eq!(format_f1_binding_label(-1, 264), "-");

    // 2. `sync_ui_keybindings` accepts `1..=255` and strips `>= 256` joystick codes.
    let mut kb = KeyBindings376 {
        primary_keys: [-1; 47],
        secondary_keys: [-1; 47],
    };
    kb.primary_keys[0] = 255;
    kb.secondary_keys[0] = 255;
    kb.secondary_keys[8] = 264;
    let mut ak = [0u8; 47];
    let mut sak = [0u8; 47];
    sync_ui_keybindings(&kb, &mut ak, &mut sak);
    assert_eq!(ak[0], 255);
    assert_eq!(sak[0], 255);
    assert_eq!(sak[8], 0);

    // 3. `translate_app_event_to_ui` routes `Equal`/`Minus` as `UiKey::Other` with real VKs,
    //    never aliasing them to `UiKey::NumAdd`/`NumSub`.
    let eq_ui = translate_app_event_to_ui(&AppEvent::Key {
        code: KeyCode::Equal,
        vk: 0xBB,
        cp1251_char: 0,
        modifiers: crate::event::Modifiers::default(),
        pressed: true,
        repeat: false,
    });
    assert!(matches!(
        eq_ui,
        Some(UiInputEvent::Key {
            key: UiKey::Other,
            vk: 0xBB,
            pressed: true,
            ..
        })
    ));
    let minus_ui = translate_app_event_to_ui(&AppEvent::Key {
        code: KeyCode::Minus,
        vk: 0xBD,
        cp1251_char: 0,
        modifiers: crate::event::Modifiers::default(),
        pressed: true,
        repeat: false,
    });
    assert!(matches!(
        minus_ui,
        Some(UiInputEvent::Key {
            key: UiKey::Other,
            vk: 0xBD,
            pressed: true,
            ..
        })
    ));

    // 4. Secondary key triggers 1-frame edge actions (wipers `38`, camera `20`, ignition `41`),
    //    and `SaveKeyBindings` preserves existing `>= 256` joystick/shifter codes.
    let vfs = Arc::new(openkor_vfs::MemoryVfs::new());
    let mut host = NativeWorldHost::new(Arc::clone(&vfs) as Arc<dyn Vfs>);
    host.env.input.bindings.secondary_keys[20] = i32::from(b'C'); // alt camera
    host.env.input.bindings.secondary_keys[38] = i32::from(b'R'); // alt wipers
    host.env.input.bindings.secondary_keys[8] = 264; // joystick shifter code
    let mut ui = UiController::new(false, "Driver.pl1");
    sync_ui_keybindings(
        &host.env.input.bindings,
        &mut ui.active_keys,
        &mut ui.active_alt_keys,
    );
    let mut live = test_live_session(
        host,
        ui,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            start_in_menu: false,
            ..LiveGameConfig::default()
        },
        true,
    );

    // Pressing secondary wiper key 'R' triggers 1-frame rising edge + toggles wipers.
    let wipers_before = live.windscreen.wipers_off;
    live.handle_event(&AppEvent::Key {
        code: KeyCode::R,
        vk: u32::from(b'R'),
        cp1251_char: 0,
        modifiers: crate::event::Modifiers::default(),
        pressed: true,
        repeat: false,
    });
    assert_ne!(live.windscreen.wipers_off, wipers_before);
    assert!(live.pending_one_frame_vks.contains(&usize::from(b'R')));
    assert_ne!(live.pending_replay_edges & (1 << 3), 0);

    // Pressing secondary camera key 'C' triggers 1-frame rising edge + replay bit 4.
    live.handle_event(&AppEvent::Key {
        code: KeyCode::C,
        vk: u32::from(b'C'),
        cp1251_char: 0,
        modifiers: crate::event::Modifiers::default(),
        pressed: true,
        repeat: false,
    });
    assert!(live.pending_one_frame_vks.contains(&usize::from(b'C')));
    assert_ne!(live.pending_replay_edges & (1 << 4), 0);

    // SaveKeyBindings preserves joystick/shifter code 264 on secondary_keys[8].
    let mut new_keys = live.ui.active_keys;
    let mut new_alt = live.ui.active_alt_keys;
    new_keys[1] = b'J';
    new_alt[8] = 0; // UI sees 0 for non-keyboard code 264
    live.execute_ui_actions(vec![UiAction::SaveKeyBindings {
        profile_path: "Driver.pl1".to_owned(),
        keys: new_keys,
        alt_keys: new_alt,
    }]);
    assert_eq!(
        live.host.env.input.bindings.primary_keys[1],
        i32::from(b'J')
    );
    assert_eq!(
        live.host.env.input.bindings.secondary_keys[8], 264,
        "SaveKeyBindings must preserve >= 256 joystick/shifter codes"
    );
    let prof = Pl1Profile::open(
        Arc::clone(&vfs) as Arc<dyn Vfs>,
        "Driver.pl1",
        OpenMode::Read,
    )
    .unwrap();
    let saved_dev = prof
        .read_device_bindings(PL1_STREAM_DEV_000)
        .unwrap()
        .unwrap();
    assert_eq!(saved_dev.bindings.secondary_keys[8], 264);
    assert_eq!(saved_dev.bindings.secondary_keys[33], 0xBB);
}

fn test_live_session(
    host: NativeWorldHost,
    ui: UiController,
    config: LiveGameConfig,
    world_loaded: bool,
) -> LiveGameSession {
    LiveGameSession {
        host,
        renderer: LiveWorldRenderer::new(false),
        ui,
        ui_renderer: None,
        audio: WorldAudioPresenter::init_with_silent_fallback(DEFAULT_SAMPLE_RATE, true),
        gamepads: GamepadManager::new(true),
        free_cam: FreeCamState::default(),
        photo_mode: PhotoModeState::default(),
        achievements: openkor_ui::AchievementTracker::default(),
        steam_bridge: SteamBridgeClient::disabled(),
        active_cutscene: None,
        last_stream_cam_pos: None,
        config,
        sim_accum: 0.0,
        sim_now_ms: 0.0,
        sim_frame_count: 0,
        world_loaded,
        paused: false,
        should_quit: false,
        windscreen: WindscreenRainState::new(),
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
        pending_one_frame_vks: Vec::new(),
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
        last_applied_video_flag: 32,
        last_applied_fullscreen: false,
        persisted_fullscreen: false,
        pending_screenshot: false,
        controller_profile: ControllerProfile::default(),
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
        pacing: PresentationPacing::default(),
        pending_pacing_update: None,
        pending_msaa_update: None,
        pending_render_scale_update: None,
        pending_shadow_quality_update: None,
        pending_reflection_quality_update: None,
        pending_post_process_update: None,
        pending_atmospheric_fog_update: None,
        pending_render_debug_view: None,
        pending_render_debug_mask: None,
        cli_render_debug_mask: 0,
        cli_magenta_clear_mode: false,
        pending_magenta_clear_mode: None,
        benchmark_clean_overlays: false,
        pending_dev_pass_bypass: None,
        profiler: crate::live_game::FrameProfiler::new(),
        pending_reload_materials: false,
        dev_cabin_auto_reload: false,
        dev_cabin_auto_reload_accum_secs: 0.0,
        msaa_synced_from_engine: false,
        last_render_alpha: 1.0,
        in_step_sim: false,
        install_movie_dir: None,
        active_movie: None,
        deferred_new_game: None,
        stale_movie_textures: Vec::new(),
        pending_stale_cluster_unload: false,
        mp: MpLiveRuntime::default(),
    }
}

#[test]
fn gamepad_dev001_unbind_rebind_roundtrip_and_vtr_replay_controls() {
    let mem_vfs = Arc::new(openkor_vfs::MemoryVfs::new());
    let vfs_arc: Arc<dyn Vfs> = Arc::clone(&mem_vfs) as Arc<dyn Vfs>;
    let mut live = test_live_session(
        NativeWorldHost::new(Arc::clone(&vfs_arc)),
        UiController::new(false, "PADTEST.pl1"),
        LiveGameConfig::default(),
        false,
    );

    // 1. SaveGamepadBindings: unbind default Horn (action 21, originally btn 1) and move
    //    Steer Left (action 1) to btn 8, with Cyrillic CP1251 device name; reload must NOT
    //    resurrect default button 1 -> action 21.
    let mut keys = [-1i16; 47];
    keys[1] = 8;
    live.execute_ui_actions(vec![UiAction::SaveGamepadBindings {
        profile_path: "PADTEST.pl1".to_owned(),
        device_name: "Руль 1".to_owned(),
        button_keys: keys,
    }]);
    let reloaded = ControllerProfile::load_from_vfs(&vfs_arc, "PADTEST.pl1");
    assert_eq!(reloaded.button_actions[8], 1, "rebound action 1 on btn 8");
    assert_eq!(
        reloaded.button_actions[1], -1,
        "unbound default Horn on btn 1 must stay -1 after reload"
    );
    let prof = Pl1Profile::open(vfs_arc, "PADTEST.pl1", OpenMode::Read).unwrap();
    let dev1 = prof
        .read_device_bindings(PL1_STREAM_DEV_001)
        .unwrap()
        .unwrap();
    let nul = dev1
        .raw_header
        .name
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(dev1.raw_header.name.len());
    assert_eq!(
        openkor_formats::cp1251::decode_cp1251(&dev1.raw_header.name[..nul]),
        "Руль 1"
    );

    // 2. VTR ReplayControl state transitions (`Stop`, `StepForward`, `Slower`, `Faster`, `Play`, `Off`).
    live.playing_replay = Some(ActiveReplayPlayback::new(
        String::new(),
        TrReplay {
            header: TrReplayHeader::default(),
            frames: vec![TrReplayFrame::default(); 4],
        },
    ));
    assert!(live.is_replay_playing());
    live.execute_ui_actions(vec![UiAction::ReplayControl(ReplayCommand::Stop)]);
    assert!(live.playing_replay.as_ref().unwrap().paused);
    live.execute_ui_actions(vec![UiAction::ReplayControl(ReplayCommand::StepForward)]);
    assert!(live.playing_replay.as_ref().unwrap().step_once);
    live.execute_ui_actions(vec![UiAction::ReplayControl(ReplayCommand::Slower)]);
    assert!((live.playing_replay.as_ref().unwrap().speed_scale - 0.5).abs() < 1e-6);
    live.execute_ui_actions(vec![UiAction::ReplayControl(ReplayCommand::Faster)]);
    live.execute_ui_actions(vec![UiAction::ReplayControl(ReplayCommand::Faster)]);
    assert!((live.playing_replay.as_ref().unwrap().speed_scale - 2.0).abs() < 1e-6);
    live.execute_ui_actions(vec![UiAction::ReplayControl(ReplayCommand::Play)]);
    let pb = live.playing_replay.as_ref().unwrap();
    assert!(!pb.paused && (pb.speed_scale - 1.0).abs() < 1e-6);
    live.execute_ui_actions(vec![UiAction::ReplayControl(ReplayCommand::Off)]);
    assert!(!live.is_replay_playing());
}

#[test]
fn rebuild_map_cache_matches_retail_per_edge_hidden_flag_rules() {
    let vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::MemoryVfs::new());
    let mut live = test_live_session(
        NativeWorldHost::new(vfs),
        UiController::new(false, "MAPTEST.pl1"),
        LiveGameConfig::default(),
        true,
    );

    let make_obj = |flags: u32, x0: f64, x1: f64| {
        let mut obj = openkor_road::RoadObjectGeom::new(
            0,
            0,
            openkor_road::RoadObjectShape::from_polyline(vec![
                openkor_math::DVec3::new(x0, 0.0, 0.0),
                openkor_math::DVec3::new(x1, 0.0, 0.0),
            ]),
        );
        obj.flags = flags;
        obj
    };

    // Edge 0: mixed-flag hidden edge (retail `edge 753` pattern: `objects[0]` has `0x20`,
    // subsequent objects do not). Must be completely hidden until discovered or revealed.
    let edge_hidden_mixed = openkor_road::RoadEdgeGeom {
        id: 0,
        objects: vec![make_obj(0x35, 100.0, 110.0), make_obj(0x05, 110.0, 120.0)],
        ..openkor_road::RoadEdgeGeom::default()
    };

    // Edge 1: reverse mixed-flag edge (`objects[0]` visible, `objects[1]` has `0x20`).
    // Retail checks only `objects[0]`, so the entire edge stays visible.
    let edge_visible_mixed = openkor_road::RoadEdgeGeom {
        id: 1,
        objects: vec![make_obj(0x05, 500.0, 510.0), make_obj(0x25, 510.0, 520.0)],
        ..openkor_road::RoadEdgeGeom::default()
    };

    // Edge 2: empty objects list must not panic and emits no segments.
    let edge_empty = openkor_road::RoadEdgeGeom {
        id: 2,
        ..openkor_road::RoadEdgeGeom::default()
    };

    live.host.world.ai.road_net.edges = vec![edge_hidden_mixed, edge_visible_mixed, edge_empty];

    // 1. Undiscovered (`flags == 0`, `map_reveal == false`): edge 0 hidden, edge 1 visible.
    live.rebuild_map_cache();
    assert!(
        !live.cached_map_roads.iter().any(|s| s.x0 < 200.0),
        "mixed-flag hidden edge must emit zero segments while undiscovered"
    );
    assert!(
        live.cached_map_roads
            .iter()
            .any(|s| (s.x0 - 500.0).abs() < 1e-3)
            && live
                .cached_map_roads
                .iter()
                .any(|s| (s.x0 - 510.0).abs() < 1e-3),
        "edge whose objects[0] lacks 0x20 must emit all of its objects"
    );

    // 2. Discovered (`edge.flags |= 0x200`): all objects of edge 0 appear.
    live.host.world.ai.road_net.edges[0].flags |= 0x200;
    live.rebuild_map_cache();
    assert!(
        live.cached_map_roads
            .iter()
            .any(|s| (s.x0 - 100.0).abs() < 1e-3)
            && live
                .cached_map_roads
                .iter()
                .any(|s| (s.x0 - 110.0).abs() < 1e-3),
        "discovered mixed-flag edge must emit all of its objects"
    );

    // 3. Undiscovered + `map_reveal == true`: all objects of edge 0 appear.
    live.host.world.ai.road_net.edges[0].flags = 0;
    live.host.env.ui_events.map_reveal = true;
    live.rebuild_map_cache();
    assert!(
        live.cached_map_roads
            .iter()
            .any(|s| (s.x0 - 100.0).abs() < 1e-3)
            && live
                .cached_map_roads
                .iter()
                .any(|s| (s.x0 - 110.0).abs() < 1e-3),
        "map_reveal must reveal undiscovered hidden edges"
    );
}

#[test]
fn phase0_new_game_unload_clears_dev_menu_reveal_map_even_if_boot_fails() {
    let vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::MemoryVfs::new());
    let mut live = test_live_session(
        NativeWorldHost::new(vfs),
        UiController::new(false, "UNLOAD.pl1"),
        LiveGameConfig::default(),
        true,
    );
    live.host.env.ui_events.map_reveal = true;
    live.ui.dev_menu.reveal_map = true;
    live.ui.dev_menu.sim_paused = true;
    live.pending_load = Some(PendingWorldLoad::new(
        PendingWorldLoadKind::NewGame {
            driver_name: "TEST".to_owned(),
            options: SinglePlayerStartOptions::default(),
        },
        live.host.env.ai_loaded_subdir(),
        live.host.world.ai.route_tables[0].is_empty(),
        0.0,
    ));

    live.advance_pending_world_load();

    assert!(!live.world_loaded);
    assert!(!live.host.env.ui_events.map_reveal);
    assert!(!live.ui.dev_menu.reveal_map);
    assert!(!live.ui.dev_menu.sim_paused);
}

#[test]
fn pending_world_load_selects_cold_vs_warm_computing_routes_weight() {
    let new_game = || PendingWorldLoadKind::NewGame {
        driver_name: "DRIVER".to_owned(),
        options: SinglePlayerStartOptions::default(),
    };
    let load_save = || PendingWorldLoadKind::LoadSave {
        profile_path: "DRIVER.pl1".to_owned(),
        save_name: "quick".to_owned(),
    };

    // Cold NewGame (roads already loaded by boot_assets, route_tables still empty).
    let cold_ng = PendingWorldLoad::new(new_game(), "ENV/", true, 0.0);
    assert!(cold_ng.cold_routes);
    // Cold LoadSave from main menu (route_tables still empty).
    let cold_ls = PendingWorldLoad::new(load_save(), "ENV/", true, 0.0);
    assert!(cold_ls.cold_routes);
    // Warm F9 LoadSave (roads loaded and route_tables populated).
    let warm_ls = PendingWorldLoad::new(load_save(), "ENV/", false, 0.0);
    assert!(!warm_ls.cold_routes);
    // Warm second NewGame from pause menu (roads loaded and route_tables populated).
    let warm_ng = PendingWorldLoad::new(new_game(), "ENV/", false, 0.0);
    assert!(!warm_ng.cold_routes);
    // Reload with uncached roads forces LoadingRoads (which clears route_tables) -> cold.
    let reload_roads = PendingWorldLoad::new(new_game(), "", false, 0.0);
    assert!(
        reload_roads
            .cpu_phases
            .contains(&WorldLoadPhase::LoadingRoads)
    );
    assert!(reload_roads.cold_routes);

    assert!(
        world_load_phase_weight(WorldLoadPhase::ComputingRoutes, true, true)
            > world_load_phase_weight(WorldLoadPhase::ComputingRoutes, false, false)
    );
}

#[test]
fn failed_load_save_syncs_host_unload_and_slmap_cheat_syncs_dev_menu() {
    let vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::MemoryVfs::new());
    let mut live = test_live_session(
        NativeWorldHost::new(vfs),
        UiController::new(false, "FAILSAVE.pl1"),
        LiveGameConfig::default(),
        true,
    );
    let load_kind = PendingWorldLoadKind::LoadSave {
        profile_path: "FAILSAVE.pl1".to_owned(),
        save_name: "slot0".to_owned(),
    };

    // 1. Early `LoadSave` failure (host still loaded): preserve session and return to EscMenu.
    live.host.env.world_loaded = true;
    live.ui.dev_menu.reveal_map = true;
    live.fail_pending_world_load(&load_kind, "missing slot");
    assert!(live.world_loaded);
    assert!(live.ui.dev_menu.reveal_map);
    assert!(matches!(live.ui.screen, UiScreen::EscMenu { .. }));

    // 2. Mid-load `LoadSave` failure after host called `unload_world()`: clear session/DevMenu
    //    flags and return to MainMenu instead of EscMenu over an unloaded world.
    live.host.env.world_loaded = false;
    live.ui.dev_menu.sim_paused = true;
    live.fail_pending_world_load(&load_kind, "corrupt terrain");
    assert!(!live.world_loaded);
    assert!(!live.ui.dev_menu.reveal_map);
    assert!(!live.ui.dev_menu.sim_paused);
    assert!(matches!(live.ui.screen, UiScreen::MainMenu { .. }));

    // 3. `SLMAP` cheat syncs `dev_menu.reveal_map` so unrelated DevMenu toggles keep it enabled.
    live.world_loaded = true;
    live.host.env.world_loaded = true;
    live.apply_retail_cheat(3);
    assert!(live.host.env.ui_events.map_reveal);
    assert!(live.ui.dev_menu.reveal_map);
    live.execute_ui_actions(vec![UiAction::DevSetBackgroundFlags {
        god_mode: true,
        inf_fuel: false,
        ignore_police: false,
        reveal_map: live.ui.dev_menu.reveal_map,
        freeze_time: false,
        locked_hour: 12.0,
        freeze_weather: false,
        locked_weather: 0.0,
    }]);
    assert!(live.host.env.ui_events.map_reveal);
}

#[test]
fn truck_ini_roundtrips_mp_sliders_and_live_mp_lobby_flow() {
    use openkor_net::transport::{ALL_PLAYERS, HOST_PLAYER_ID, JoinResult, TransportEvent};
    use std::sync::Mutex;

    // 1. TRUCK.INI [EFFECTS] trafm / daym / weatm persistence.
    let mem_vfs = Arc::new(openkor_vfs::MemoryVfs::new());
    let mut opts = UiOptions::default();
    opts.sp.arcade = true;
    opts.mp.traffic = 25;
    opts.mp.day_length = 80;
    opts.mp.weather = 15;
    save_truck_ini_options(mem_vfs.as_ref(), &opts, "MpHost");

    let mut loaded = UiOptions::default();
    let mut drv = String::new();
    load_truck_ini_options(mem_vfs.as_ref(), &mut loaded, &mut drv);
    assert_eq!(drv, "MpHost");
    assert!(
        loaded.mp.arcade,
        "TRUCK.INI arcad must populate opts.mp.arcade"
    );
    assert_eq!(loaded.mp.traffic, 25);
    assert_eq!(loaded.mp.day_length, 80);
    assert_eq!(loaded.mp.weather, 15);

    // 2. Deterministic in-memory SessionTransport connecting host & client sessions.
    #[derive(Default)]
    struct Hub {
        to_host: VecDeque<TransportEvent>,
        to_client: VecDeque<TransportEvent>,
        client_connected: bool,
    }
    struct MockTransport {
        hub: Arc<Mutex<Hub>>,
        is_host: bool,
        allow_join: bool,
        local_id: u32,
    }
    impl SessionTransport for MockTransport {
        fn configure(&mut self, _port: u16, _address: &str) {}
        fn host(&mut self, _max_players: usize) -> JoinResult {
            self.is_host = true;
            self.local_id = HOST_PLAYER_ID;
            JoinResult::Ready
        }
        fn join(&mut self) -> JoinResult {
            if !self.allow_join {
                return JoinResult::NotFound;
            }
            self.is_host = false;
            self.local_id = 2;
            let mut h = self.hub.lock().unwrap();
            h.client_connected = true;
            JoinResult::Ready
        }
        fn close(&mut self) {
            self.local_id = 0;
        }
        fn local_player_id(&self) -> u32 {
            self.local_id
        }
        fn remote_players(&self) -> Vec<u32> {
            let h = self.hub.lock().unwrap();
            if !h.client_connected {
                Vec::new()
            } else if self.is_host {
                vec![2]
            } else {
                vec![HOST_PLAYER_ID]
            }
        }
        fn send(&mut self, to: u32, data: &[u8]) {
            let mut h = self.hub.lock().unwrap();
            if self.is_host && (to == ALL_PLAYERS || to == 2) {
                h.to_client.push_back(TransportEvent::GamePacket {
                    from: HOST_PLAYER_ID,
                    data: data.to_vec(),
                });
            } else if !self.is_host && (to == ALL_PLAYERS || to == HOST_PLAYER_ID) {
                h.to_host.push_back(TransportEvent::GamePacket {
                    from: 2,
                    data: data.to_vec(),
                });
            }
        }
        fn receive(&mut self) -> Option<TransportEvent> {
            let mut h = self.hub.lock().unwrap();
            if self.is_host {
                h.to_host.pop_front()
            } else {
                h.to_client.pop_front()
            }
        }
    }

    let hub = Arc::new(Mutex::new(Hub::default()));
    let vfs_arc: Arc<dyn Vfs> = Arc::clone(&mem_vfs) as Arc<dyn Vfs>;

    // Host LiveGameSession
    let mut host_live = test_live_session(
        NativeWorldHost::new(Arc::clone(&vfs_arc)),
        UiController::new(true, "Host.pl1"),
        LiveGameConfig::default(),
        false,
    );
    host_live.ui.active_driver = "Host".to_owned();
    host_live.mp.transport = Box::new(MockTransport {
        hub: Arc::clone(&hub),
        is_host: true,
        allow_join: true,
        local_id: 0,
    });
    host_live.ui.screen = UiScreen::MpPopup {
        kind: MpPopupKind::HostLobby {
            players: vec!["Host".to_owned()],
        },
        selected_btn: 0,
    };
    host_live.execute_ui_actions(vec![UiAction::MpStartHost {
        options: MultiplayerStartOptions {
            race_type: 2,
            traffic: 30,
            day_length: 40,
            weather: 50,
            ..MultiplayerStartOptions::default()
        },
    }]);
    assert_eq!(host_live.mp.session.role, SessionRole::Host);

    // Client LiveGameSession: test 10 s timeout -> WaitOrCancel -> MpRetryJoin -> Join!
    let mut client_live = test_live_session(
        NativeWorldHost::new(Arc::clone(&vfs_arc)),
        UiController::new(true, "Client.pl1"),
        LiveGameConfig::default(),
        false,
    );
    client_live.ui.active_driver = "Client".to_owned();
    client_live.mp.transport = Box::new(MockTransport {
        hub: Arc::clone(&hub),
        is_host: false,
        allow_join: false,
        local_id: 0,
    });
    client_live.ui.screen = UiScreen::MpPopup {
        kind: MpPopupKind::ClientConnecting { connected: false },
        selected_btn: 0,
    };
    client_live.execute_ui_actions(vec![UiAction::MpStartJoin {
        use_ip_address: true,
        address: "127.0.0.1".to_owned(),
        selected_vehicle: 2,
        selected_color: 3,
    }]);
    client_live.poll_mp_lobby(MP_CONNECT_TIMEOUT_MS + 10.0);
    assert!(matches!(
        client_live.ui.screen,
        UiScreen::MpPopup {
            kind: MpPopupKind::WaitOrCancel,
            ..
        }
    ));

    // Retry with reachable host -> handshake completes (`902`/`901`), host lobby sees Client.
    client_live.mp.transport = Box::new(MockTransport {
        hub: Arc::clone(&hub),
        is_host: false,
        allow_join: true,
        local_id: 0,
    });
    client_live.ui.screen = UiScreen::MpPopup {
        kind: MpPopupKind::ClientConnecting { connected: false },
        selected_btn: 0,
    };
    client_live.execute_ui_actions(vec![UiAction::MpRetryJoin]);
    client_live.poll_mp_lobby(16.0);
    host_live.poll_mp_lobby(16.0);
    client_live.poll_mp_lobby(16.0);
    assert_eq!(client_live.mp.session.role, SessionRole::Client);
    assert!(matches!(
        host_live.ui.screen,
        UiScreen::MpPopup {
            kind: MpPopupKind::HostLobby { ref players },
            ..
        } if players == &vec!["Host".to_owned(), "Client".to_owned()]
    ));

    // Host launches game -> broadcasts `950`, client queues PendingWorldLoadKind::Multiplayer.
    host_live.execute_ui_actions(vec![UiAction::MpLaunchGame]);
    assert!(matches!(
        host_live.pending_load.as_ref().map(|p| &p.kind),
        Some(PendingWorldLoadKind::Multiplayer(cfg))
            if cfg.is_host
                && cfg.race_type == MultiplayerRaceType::Truckball
                && cfg.players_count == 2
                && cfg.peer_slots.get(&HOST_PLAYER_ID) == Some(&0)
                && cfg.peer_slots.get(&2) == Some(&1)
    ));
    client_live.poll_mp_lobby(16.0);
    assert!(matches!(
        client_live.pending_load.as_ref().map(|p| &p.kind),
        Some(PendingWorldLoadKind::Multiplayer(cfg))
            if !cfg.is_host
                && cfg.race_type == MultiplayerRaceType::Truckball
                && cfg.selected_vehicle == 2
                && cfg.selected_color == 3
    ));

    // Pause / F8 / F9 are blocked when `mp_sync.is_some()`.
    host_live.host.env.mp_sync = Some(openkor_world::mp_sync::MpWorldSyncState::new(
        MultiplayerStartConfig::default(),
    ));
    host_live.world_loaded = true;
    host_live.ui.screen = UiScreen::InGame;
    host_live.handle_event(&AppEvent::Key {
        code: KeyCode::Pause,
        vk: 0x13,
        pressed: true,
        repeat: false,
        modifiers: crate::event::Modifiers::default(),
        cp1251_char: 0,
    });
    assert!(!host_live.paused, "Pause must be disabled in MP");

    // 3. Regression coverage for `pump_and_sync_multiplayer`:
    //    - late-loading client receiving `MSG_TRAFFIC_LIGHT(-1)` unlocks Go & exits `MpConnect`
    //    - host `EndGame` phase 3 + 20 s auto-restart triggers `954` reload
    //    - client `END_GAME_PHASE_EXIT_TO_MENU (6)` & `host_dropped` return to Notice(309)
    //    - host `QuitApp` broadcasts `END_GAME_PHASE_HOST_LEFT (4)`.
    let mut late_client_cfg = MultiplayerStartConfig {
        is_host: false,
        race_type: MultiplayerRaceType::Truckball,
        remote_transport_ids: vec![HOST_PLAYER_ID],
        ..MultiplayerStartConfig::default()
    };
    client_live.host.env.mp_sync = Some(openkor_world::mp_sync::MpWorldSyncState::new(
        late_client_cfg.clone(),
    ));
    client_live.mp.session.host_player = HOST_PLAYER_ID;
    client_live.world_loaded = true;
    client_live.ui.screen = UiScreen::open_mp_connect(false, vec![("Host".to_owned(), true)]);
    client_live
        .host
        .world
        .core
        .player_view
        .start_lights
        .hold_active_80 = true;
    client_live
        .host
        .world
        .core
        .player_view
        .start_lights
        .go_fired_40 = false;
    let mut tl_msg = openkor_net::inet_message::InetMessage::new();
    tl_msg
        .add_data_block(
            openkor_net::records::MSG_TRAFFIC_LIGHT,
            &(-1i32).to_le_bytes(),
        )
        .unwrap();
    hub.lock()
        .unwrap()
        .to_client
        .push_back(TransportEvent::GamePacket {
            from: HOST_PLAYER_ID,
            data: tl_msg.as_bytes().to_vec(),
        });
    client_live.pump_and_sync_multiplayer(16.0);
    assert_eq!(
        client_live.ui.screen,
        UiScreen::InGame,
        "late-loading client must exit MpConnect on MSG_TRAFFIC_LIGHT(-1)"
    );
    assert_eq!(
        client_live
            .host
            .world
            .core
            .player_view
            .start_lights
            .selected_36,
        3,
        "late-loading client must inject green state 3 once to unlock b9984"
    );

    // Client receiving phase 3 opens MpTballLose, then phase 6 (`EXIT_TO_MENU`) exits to Notice(309).
    client_live
        .host
        .env
        .mp_sync
        .as_mut()
        .unwrap()
        .pending_mp_end_game = Some(3);
    client_live.pump_and_sync_multiplayer(16.0);
    assert!(matches!(
        client_live.ui.economy,
        Some(EconomyDialog::EndGame {
            mode: EndGameMode::MpTballLose,
            ..
        })
    ));
    client_live
        .host
        .env
        .mp_sync
        .as_mut()
        .unwrap()
        .pending_mp_end_game = Some(END_GAME_PHASE_EXIT_TO_MENU);
    client_live.pump_and_sync_multiplayer(16.0);
    assert!(matches!(
        client_live.ui.screen,
        UiScreen::MpPopup {
            kind: MpPopupKind::Notice { mess_id: 309, .. },
            ..
        }
    ));

    // Client abrupt host disconnect (`PlayerLeft(HOST_PLAYER_ID)`) also exits to Notice(309).
    late_client_cfg.remote_transport_ids = vec![HOST_PLAYER_ID];
    client_live.host.env.mp_sync = Some(openkor_world::mp_sync::MpWorldSyncState::new(
        late_client_cfg,
    ));
    client_live.mp.session.host_player = HOST_PLAYER_ID;
    client_live.world_loaded = true;
    client_live.ui.screen = UiScreen::InGame;
    hub.lock()
        .unwrap()
        .to_client
        .push_back(TransportEvent::PlayerLeft {
            player_id: HOST_PLAYER_ID,
        });
    client_live.pump_and_sync_multiplayer(16.0);
    assert!(matches!(
        client_live.ui.screen,
        UiScreen::MpPopup {
            kind: MpPopupKind::Notice { mess_id: 309, .. },
            ..
        }
    ));

    // Host on MP EndGame auto-restarts after 20 s (`954`) and enqueues reload.
    host_live.pending_load = None;
    host_live.mp.last_start_cfg = Some(MultiplayerStartConfig::default());
    host_live.ui.economy = Some(EconomyDialog::open_end_game(EndGameMode::MpRaceWin));
    host_live.mp.endgame_elapsed_ms = 0.0;
    host_live.pump_and_sync_multiplayer(MP_ENDGAME_AUTO_RESTART_MS);
    assert!(matches!(
        host_live.pending_load.as_ref().map(|p| &p.kind),
        Some(PendingWorldLoadKind::Multiplayer(_))
    ));

    // Host QuitApp broadcasts `952(END_GAME_PHASE_HOST_LEFT)` before closing socket.
    hub.lock().unwrap().to_client.clear();
    host_live.execute_ui_actions(vec![UiAction::QuitApp]);
    assert!(host_live.should_quit);
    let sent_host_left = hub.lock().unwrap().to_client.iter().any(|ev| match ev {
        TransportEvent::GamePacket { data, .. } => {
            openkor_net::inet_message::InetMessage::from_bytes(data)
                .ok()
                .and_then(|m| {
                    m.find_data_block(openkor_net::records::MSG_END_GAME)
                        .and_then(|b| b.first().copied())
                })
                == Some(END_GAME_PHASE_HOST_LEFT)
        }
        _ => false,
    });
    assert!(sent_host_left, "host QuitApp must broadcast 952(4)");
}

#[test]
fn mp_restart_prunes_departed_nicknames_while_preserving_players_count() {
    use openkor_net::transport::HOST_PLAYER_ID;

    let vfs_arc: Arc<dyn openkor_vfs::Vfs> = Arc::new(openkor_vfs::MemoryVfs::new());
    let mut live = test_live_session(
        NativeWorldHost::new(Arc::clone(&vfs_arc)),
        UiController::new(true, "ClientC.pl1"),
        LiveGameConfig::default(),
        false,
    );
    let initial_cfg = MultiplayerStartConfig {
        is_host: false,
        race_type: MultiplayerRaceType::Trial,
        local_player_index: 2,
        lobby_slot: 2,
        players_count: 3,
        lobby_nicknames: vec![
            "Host".to_owned(),
            "ClientB".to_owned(),
            "ClientC".to_owned(),
        ],
        local_transport_id: 3,
        remote_transport_ids: vec![HOST_PLAYER_ID, 2],
        peer_slots: std::collections::BTreeMap::from([(HOST_PLAYER_ID, 0), (2, 1), (3, 2)]),
        ..MultiplayerStartConfig::default()
    };
    live.mp.last_start_cfg = Some(initial_cfg.clone());
    let mut mp = openkor_world::mp_sync::MpWorldSyncState::new(initial_cfg);
    // Simulate ClientB (slot 1) disconnecting mid-match.
    mp.peer_slots.remove(&2);
    mp.config.lobby_nicknames[1].clear();
    mp.loaded_flags[0] = true;
    mp.loaded_flags[1] = false;
    mp.loaded_flags[2] = true;
    live.host.env.mp_sync = Some(mp);

    // MpConnect ready list skips blank departed slot 1.
    assert_eq!(
        live.mp_players_ready_list(),
        vec![("Host".to_owned(), true), ("ClientC".to_owned(), true)]
    );

    // 954 restart copies pruned lobby_nicknames & peer_slots while keeping players_count == 3.
    live.enqueue_mp_restart_from_last_cfg();
    let Some(PendingWorldLoadKind::Multiplayer(restarted)) =
        live.pending_load.as_ref().map(|p| &p.kind)
    else {
        panic!("expected PendingWorldLoadKind::Multiplayer");
    };
    assert_eq!(restarted.players_count, 3);
    assert_eq!(restarted.local_player_index, 2);
    assert_eq!(
        restarted.lobby_nicknames,
        vec!["Host".to_owned(), String::new(), "ClientC".to_owned()]
    );
    assert!(!restarted.peer_slots.contains_key(&2));
    assert_eq!(restarted.peer_slots.get(&3), Some(&2));
}

#[test]
fn android_unidentified_browser_back_translates_to_ui_escape() {
    use winit::keyboard::{Key, NamedKey, NativeKeyCode, PhysicalKey};

    let physical = PhysicalKey::Unidentified(NativeKeyCode::Android(4));
    let logical = Key::Named(NamedKey::BrowserBack);
    let mods = crate::Modifiers::default();
    let code = crate::keymap::normalize_winit_keycode(physical, &logical);
    let vk = crate::keymap::winit_key_to_vk(&logical, physical);
    let cp1251_char = crate::keymap::translate_key_char(&logical, code, None, mods);

    let app_ev = AppEvent::Key {
        code,
        vk,
        cp1251_char,
        modifiers: mods,
        pressed: true,
        repeat: false,
    };
    assert_eq!(
        translate_app_event_to_ui(&app_ev),
        Some(UiInputEvent::Key {
            key: UiKey::Escape,
            vk: 27,
            pressed: true,
            shift: false,
            ctrl: false,
        })
    );
}

#[test]
fn granular_loading_pipeline_headless_drains_and_midload_gates_hud_snapshot() {
    let dir = game_dir();
    if !dir.join("ENV").join("ap.b3d").is_file() {
        return;
    }
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        Arc::clone(&vfs),
        LiveGameConfig {
            start_in_menu: true,
            silent_audio: true,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("open session");

    // Headless (`ui_renderer.is_none()`): one `step_sim` drains CPU load synchronously into InGame.
    live.execute_ui_actions(vec![UiAction::StartNewGame {
        driver_name: "HEADLESS".to_owned(),
        options: SinglePlayerStartOptions::default(),
    }]);
    assert!(live.ui.screen.is_loading());
    assert!(!live.build_hud_snapshot().world_loaded);
    let _ = live.step_sim(1.0 / 60.0);
    assert_eq!(live.ui.screen, UiScreen::InGame);
    assert!(live.pending_load.is_none());
    assert!(live.is_world_ready());
    assert!(live.build_hud_snapshot().world_loaded);

    // Mid-load safety: while a stepped load is queued, `build_hud_snapshot` must NOT inspect
    // a half-loaded world even if `world_loaded` was previously true.
    live.enqueue_world_load(PendingWorldLoadKind::NewGame {
        driver_name: "MIDLOAD".to_owned(),
        options: SinglePlayerStartOptions::default(),
    });
    assert!(live.pending_load.is_some());
    assert!(!live.is_world_ready());
    assert!(
        !live.build_hud_snapshot().world_loaded,
        "build_hud_snapshot must stay gated while pending_load is active"
    );
    // Stepping the first CPU phase unloads the active world and syncs `self.world_loaded`.
    live.advance_pending_world_load();
    assert!(!live.world_loaded);
    assert!(!live.host.env.world_loaded);
    assert!(live.pending_load.is_some());
}

#[test]
fn granular_loading_pipeline_gpu_warmup_f9_skip_resize_guard_and_oracle_parity() {
    let dir = game_dir();
    if !dir.join("ENV").join("ap.b3d").is_file() {
        return;
    }
    let Ok(mut engine) = RenderEngine::new_offscreen(RenderConfig {
        width: 640,
        height: 360,
        ..RenderConfig::default()
    }) else {
        // Headless CI / sandbox without a GPU adapter.
        return;
    };
    let base_vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mem = Arc::new(openkor_vfs::MemoryVfs::new());
    let fixture = dir.join("DRIVER.pl1");
    let fixture_save = if let Ok(bytes) = std::fs::read(&fixture) {
        mem.write("TEST_F9.pl1", &bytes).unwrap();
        let tmp_vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::OverlayVfs::new(
            vec![Arc::clone(&mem) as Arc<dyn Vfs>],
            Arc::clone(&base_vfs),
        ));
        Pl1Profile::open(tmp_vfs, "TEST_F9.pl1", OpenMode::Read)
            .ok()
            .and_then(|p| p.list_saves().ok())
            .and_then(|s| s.into_iter().next())
            .map(|e| e.utf8)
    } else {
        None
    };
    let vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::OverlayVfs::new(
        vec![mem as Arc<dyn Vfs>],
        Arc::clone(&base_vfs),
    ));

    let mut live = LiveGameSession::open(
        Arc::clone(&vfs),
        LiveGameConfig {
            start_in_menu: true,
            silent_audio: true,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("open live");
    // Attach UiRenderer by rendering one front-end frame first.
    live.render(&mut engine, 0.0).unwrap();
    assert!(live.ui_renderer.is_some());

    // 1. First NewGame: includes base COMMON.RES before non-base packs + WarmupGpuScene before 100%.
    live.execute_ui_actions(vec![UiAction::StartNewGame {
        driver_name: "DRIVER".to_owned(),
        options: SinglePlayerStartOptions::default(),
    }]);
    assert!(matches!(live.ui.screen, UiScreen::Loading { progress } if progress == 0.0));

    let mut progress_log: Vec<f32> = Vec::new();
    let mut saw_gpu_queue = false;
    let mut verified_resize_guard = false;
    for _ in 0..256 {
        live.render(&mut engine, 0.0).unwrap();
        if let UiScreen::Loading { progress } = live.ui.screen {
            progress_log.push(progress);
        }

        // Once we enter the GPU stage, verify base-first ordering AND verify a resize-only
        // extra `render()` without `step_sim()` does NOT spuriously pop a GPU step.
        if !verified_resize_guard
            && let Some(job) = live.pending_load.as_ref()
            && let LoadPipelineStage::Gpu { queue } = &job.stage
        {
            saw_gpu_queue = true;
            let res_steps: Vec<bool> = queue
                .iter()
                .filter_map(|s| match s {
                    GpuLoadStep::RegisterClusterRes { is_base, .. } => Some(*is_base),
                    _ => None,
                })
                .collect();
            assert!(
                res_steps.len() >= 3 && res_steps[0],
                "first NewGame must register base COMMON.RES first, got {res_steps:?}"
            );
            let len_before = queue.len();
            assert!(!live.gpu_step_armed);
            live.render(&mut engine, 0.0).unwrap();
            let len_after = match live.pending_load.as_ref().map(|j| &j.stage) {
                Some(LoadPipelineStage::Gpu { queue }) => queue.len(),
                _ => 0,
            };
            assert_eq!(
                len_before, len_after,
                "resize-only redraw must not advance GPU loading queue"
            );
            verified_resize_guard = true;
        }

        let _ = live.step_sim(1.0 / 60.0);
        if live.ui.screen == UiScreen::InGame {
            break;
        }
    }
    assert!(saw_gpu_queue && verified_resize_guard);
    assert_eq!(live.ui.screen, UiScreen::InGame);
    assert!(progress_log.windows(2).all(|w| w[1] >= w[0]));
    let increases = progress_log
        .windows(2)
        .filter(|w| w[1] > w[0] + 1e-4)
        .count();
    assert!(
        increases >= 5,
        "expected >=5 distinct checkpoints, got {progress_log:?}"
    );
    assert_eq!(progress_log.last().copied(), Some(1.0));
    // All mounted clusters were registered BEFORE exiting Loading!
    assert!(
        live.renderer
            .unregistered_mounted_clusters(&live.host)
            .is_empty()
    );

    // Verify bit-exact Oracle parity against a headless synchronous `start_new_game_with_options`.
    let mut ref_host = NativeWorldHost::new(Arc::clone(&vfs));
    ref_host.boot_assets().unwrap();
    ref_host.env.input.auto_gearbox = i32::from(live.ui.options.auto_gearbox);
    let sp = SinglePlayerStartOptions::default();
    ref_host
        .start_new_game_with_options(
            "DRIVER",
            sp.arcade,
            sp.start_car,
            sp.traffic,
            sp.day_length,
            sp.weather,
        )
        .unwrap();
    live.step_one_fixed_frame();
    ref_host.step_frame(1.0 / 60.0);
    assert_eq!(
        live.host.oracle_frame_snapshot(1, false),
        ref_host.oracle_frame_snapshot(1, false),
        "GPU warmup during loading must preserve bit-exact tick-1 Oracle snapshot"
    );

    // 2. Subsequent F9 LoadSave: omits already-registered COMMON/TRUCKS/CABINES `.res` packs
    //    and still progresses monotonically from 0% to 100%.
    if let Some(save_name) = fixture_save {
        live.execute_ui_actions(vec![UiAction::LoadSave {
            profile_path: "TEST_F9.pl1".to_owned(),
            save_name,
        }]);
        let mut f9_progress: Vec<f32> = Vec::new();
        let mut f9_res_registered = Vec::new();
        let mut checked_f9_gpu = false;
        for _ in 0..256 {
            live.render(&mut engine, 0.0).unwrap();
            if let UiScreen::Loading { progress } = live.ui.screen {
                f9_progress.push(progress);
            }
            if !checked_f9_gpu
                && let Some(job) = live.pending_load.as_ref()
                && let LoadPipelineStage::Gpu { queue } = &job.stage
            {
                for s in queue {
                    if let GpuLoadStep::RegisterClusterRes { res_path, .. } = s {
                        f9_res_registered.push(res_path.to_ascii_lowercase());
                    }
                }
                checked_f9_gpu = true;
            }
            let _ = live.step_sim(1.0 / 60.0);
            if live.ui.screen == UiScreen::InGame {
                break;
            }
        }
        assert!(checked_f9_gpu);
        assert_eq!(live.ui.screen, UiScreen::InGame);
        assert!(
            !f9_res_registered.iter().any(|p| p.contains("common.res")
                || p.contains("trucks.res")
                || p.contains("cabines.res")),
            "F9 quickload must omit already-registered common .res packs: {f9_res_registered:?}"
        );
        assert!(f9_progress.windows(2).all(|w| w[1] >= w[0]));
        assert_eq!(f9_progress.first().copied(), Some(0.0));
        assert_eq!(f9_progress.last().copied(), Some(1.0));
    }
}

#[test]
fn granular_loading_almazny_aa_warmup_skips_terrain_solid_trees_and_suspend_resumes_cleanly() {
    let dir = game_dir();
    if !dir.join("ENV").join("aa.b3d").is_file() {
        return;
    }
    let Ok(mut engine) = RenderEngine::new_offscreen(RenderConfig {
        width: 640,
        height: 360,
        ..RenderConfig::default()
    }) else {
        return;
    };
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        Arc::clone(&vfs),
        LiveGameConfig {
            start_in_menu: true,
            silent_audio: true,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("open live");
    live.render(&mut engine, 0.0).unwrap();

    // 1. Mid-GPU-queue `on_suspended` / `on_resumed` & zero-size guard must preserve queue
    //    and finish cleanly without stalling or skipping warmup.
    live.execute_ui_actions(vec![UiAction::StartNewGame {
        driver_name: "SUSPEND_DRV".to_owned(),
        options: SinglePlayerStartOptions::default(),
    }]);
    let mut tested_suspend = false;
    for _ in 0..256 {
        live.render(&mut engine, 0.0).unwrap();
        let _ = live.step_sim(1.0 / 60.0);
        if !tested_suspend
            && live.gpu_step_armed
            && let Some(job) = live.pending_load.as_ref()
            && let LoadPipelineStage::Gpu { queue } = &job.stage
        {
            let q_len_before = queue.len();
            // Zero-size viewport must not pop armed GPU step.
            live.viewport_size = (0, 0);
            // Calling on_suspended clears `gpu_step_armed` cleanly without popping the queue.
            live.on_suspended(Some(&mut engine));
            assert!(!live.gpu_step_armed);
            live.on_resumed();
            live.viewport_size = (640, 360);
            let q_len_after = match live.pending_load.as_ref().map(|j| &j.stage) {
                Some(LoadPipelineStage::Gpu { queue }) => queue.len(),
                _ => 0,
            };
            assert_eq!(q_len_before, q_len_after);
            tested_suspend = true;
        }
        if live.ui.screen == UiScreen::InGame {
            break;
        }
    }
    assert!(tested_suspend);
    assert_eq!(live.ui.screen, UiScreen::InGame);
    assert!(live.pending_load.is_none());

    // 2. Mount Almazny (`aa`) and run `InitTerrainRenderer` + `render_warmup`: terrain solid
    //    tree collider injection must be skipped during warmup to preserve tick-0 Oracle parity.
    let _ = live
        .host
        .env
        .scene
        .load_room(vfs.as_ref(), "aa", "room_aa_000")
        .expect("load aa");
    live.renderer.sync_with_host(&mut engine, &live.host);
    assert!(live.renderer.terrain.is_some());
    assert_eq!(live.host.env.scene.active_terrain_solid_tree_count(), 0);

    live.renderer
        .render_warmup(
            &mut engine,
            &mut live.host,
            Some(&mut live.windscreen),
            live.ui_renderer.as_mut(),
        )
        .expect("aa warmup");
    assert_eq!(
        live.host.env.scene.active_terrain_solid_tree_count(),
        0,
        "render_warmup must skip sync_terrain_solid_trees on aa"
    );

    // 3. Unmounting `aa` releases terrain's GPU slab cleanly, and live MSAA toggling +
    //    frozen-backdrop re-grab stay bit-exact Oracle-invariant across `render()`.
    assert!(
        live.renderer
            .terrain
            .as_ref()
            .is_some_and(TerrainRenderer::has_gpu_slab)
    );
    let _ = live
        .host
        .env
        .scene
        .load_room(vfs.as_ref(), "ap", "room_ap_044")
        .expect("leave aa back to ap");
    live.renderer.unload_stale_clusters(&mut engine, &live.host);
    assert!(
        !live
            .renderer
            .terrain
            .as_ref()
            .is_some_and(TerrainRenderer::has_gpu_slab),
        "leaving `aa` must destroy terrain GPU static slab"
    );

    live.was_frozen_backdrop = true;
    live.needs_scene_grab = false;
    live.execute_ui_actions(vec![UiAction::SetMsaaSamples(4)]);
    assert!(
        live.needs_scene_grab,
        "toggling MSAA over a frozen backdrop must re-arm needs_scene_grab"
    );
    let snap_before = live.host.oracle_frame_snapshot(0, false);
    live.render(&mut engine, 1.0).expect("render with MSAA 4x");
    assert_eq!(
        engine.msaa_samples(),
        engine.adapter_info().resolve_msaa_samples(4)
    );
    assert_eq!(live.msaa_samples(), engine.msaa_samples());
    assert_eq!(
        live.ui.dev_menu.supported_msaa_mask,
        engine.adapter_info().supported_msaa_mask
    );
    live.execute_ui_actions(vec![UiAction::SetMsaaSamples(1)]);

    // 4. Switching to MP Trial (`MTR/` + `"tr"`) reloads `TerrainRenderer` from `MTR/terrain0..2.raw`
    //    and renders its GPU slab cleanly for `room_tr_000`.
    live.host.env.scene.scene_subdir = "MTR/".to_owned();
    let _ = live
        .host
        .env
        .scene
        .load_room(vfs.as_ref(), "tr", "room_tr_000")
        .expect("load Trial tr");
    assert!(live.renderer.needs_terrain_unload(&live.host));
    assert!(live.renderer.needs_terrain_renderer_init(&live.host));
    live.renderer.sync_with_host(&mut engine, &live.host);
    assert!(live.renderer.terrain.is_some());
    assert!(!live.renderer.needs_terrain_renderer_init(&live.host));
    live.renderer
        .render_warmup(
            &mut engine,
            &mut live.host,
            Some(&mut live.windscreen),
            live.ui_renderer.as_mut(),
        )
        .expect("tr warmup");
    assert!(
        live.renderer
            .terrain
            .as_ref()
            .is_some_and(TerrainRenderer::has_gpu_slab),
        "Trial `tr` must upload TerrainRenderer GPU slab"
    );
    live.render(&mut engine, 1.0)
        .expect("render back at MSAA 1x");
    assert_eq!(engine.msaa_samples(), 1);
    assert_eq!(
        live.host.oracle_frame_snapshot(0, false),
        snap_before,
        "live MSAA toggling and rendering must leave Oracle snapshot bit-identical"
    );
}

#[test]
fn live_session_auto_unloads_cargo_on_first_high_speed_crossing_without_empty_panel() {
    use openkor_ai::world::types::{DriverVehicle, Merchandise, PlayerOrder, Town, TownEntry};
    use openkor_formats::b3d::B3dInts3;
    use openkor_math::{Mat3x4, Vec3};
    use openkor_road::PositionId;
    use openkor_scene::{BoundingSphere, ClusterId, NodeId, SceneNode, SceneNodeKind, SceneShape};
    use openkor_ui::NoticeCardSnapshot;
    use openkor_world::fleet::{MoverKind, SpawnMoverParams};
    use openkor_world::host::HostNodeHandle;
    use openkor_world::native_scene::NativeSceneAdapter;
    use openkor_world::vehicle::{CabDispatchKind, SpawnVehicleParams, VehicleKind};

    let vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::MemoryVfs::new());
    let mut host = NativeWorldHost::new(vfs);
    host.env.world_loaded = true;
    host.env.queue_tick = 1;

    // Create a room with an `ev.a == 17, ev.b == 20 * 100` (town 20 unload bay) trigger volume.
    let cluster = ClusterId(0);
    let room_id = host.env.scene.graph.insert_node(SceneNode {
        id: NodeId(0),
        cluster,
        alive: true,
        name: "room_base".to_owned(),
        raw_kind: 19,
        parent: None,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 100.0),
        slots: vec![Vec::new()],
        kind: SceneNodeKind::Room {
            ways: Vec::new(),
            env_params: None,
            env_mat_table: Vec::new(),
        },
    });
    let trig_id = host.env.scene.graph.insert_node(SceneNode {
        id: NodeId(0),
        cluster,
        alive: true,
        name: "unload_trigger".to_owned(),
        raw_kind: 23,
        parent: None,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 50.0),
        slots: vec![Vec::new()],
        kind: SceneNodeKind::Trigger {
            info: B3dInts3 {
                a: 17,
                b: 20 * 100,
                values: Vec::new(),
            },
            shape: SceneShape::SphereInside {
                center: Vec3::ZERO,
                radius: 50.0,
            },
        },
    });
    host.env.scene.graph.attach_child(room_id, 0, trig_id);
    let room_handle = NativeSceneAdapter::encode_node(room_id);

    let body = host.world.core.spawn_mover(
        &SpawnMoverParams {
            kind: MoverKind::VehicleBody,
            host_node: HostNodeHandle::NULL,
            room: room_handle,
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
    let pid = host.world.ai.add_player("Driver");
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
            entries: vec![TownEntry {
                node_id: 1,
                flags: 1,
                slot0: None,
                slot1: None,
            }],
            merchandise_ids: vec![0],
            ..Town::default()
        },
    ];
    let player = host.world.ai.players.get_mut(&pid).unwrap();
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

    let mut ui = UiController::new(false, "TEST.pl1");
    ui.screen = UiScreen::InGame;
    let mut live = test_live_session(host, ui, LiveGameConfig::default(), true);
    live.world_loaded = true;

    // Single fixed step at 25 m/s across the unload trigger must complete the delivery immediately,
    // surface the receipt card on the same tick, and never show the empty WarehouseUnload panel.
    live.step_one_fixed_frame();

    assert!(
        live.host.world.ai.players[&pid]
            .primary_vehicle
            .as_ref()
            .unwrap()
            .orders
            .is_empty(),
        "cargo order must complete on the very first unload-trigger crossing at driving speed"
    );
    assert!(
        live.host.world.ai.players[&pid].money > 1_000.0,
        "delivery payout must be credited on the first crossing"
    );
    assert!(
        matches!(
            live.active_notice_card,
            Some((NoticeCardSnapshot::DeliveryOrLicense { .. }, _))
        ),
        "delivery receipt card must be shown on the very same tick, got {:?}",
        live.active_notice_card
    );
    assert!(
        !matches!(
            live.cached_context_panel,
            Some(ContextPanelSnapshot::WarehouseUnload { .. })
        ),
        "empty WarehouseUnload panel must not appear on first crossing, got {:?}",
        live.cached_context_panel
    );
    assert!(
        live.ui.hud.f3_peek_timer_ms > 0,
        "F3 cargo peek must trigger upon delivery"
    );
}

#[test]
fn android_layered_touch_gears_ignition_wipers_slider_and_handbrake_flow() {
    let vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::MemoryVfs::new());
    let mut host = NativeWorldHost::new(Arc::clone(&vfs));
    host.env.world_loaded = true;
    host.env.queue_tick = 1;
    let mut ui = UiController::new(false, "Driver.pl1");
    ui.screen = UiScreen::InGame;
    ui.options.show_touch_controls = true;
    let mut live = test_live_session(host, ui, LiveGameConfig::default(), true);
    live.world_loaded = true;
    live.viewport_size = (1280, 720);

    let tap = |live: &mut LiveGameSession, id: u64, x: f32, y: f32| {
        live.handle_touch(TouchEvent {
            id,
            phase: AppTouchPhase::Started,
            x,
            y,
        });
        live.handle_touch(TouchEvent {
            id,
            phase: AppTouchPhase::Ended,
            x,
            y,
        });
    };

    // 1. Fast tap on GearDown (R) and GearUp (D): pulse must survive immediate TouchPhase::Ended
    //    until the next fixed simulation step consumes it.
    let (dn_r, up_r) = openkor_ui::touch_gear_rects_ex(1280.0, 720.0, live.ui.options.touch_hud);
    tap(&mut live, 1, dn_r.x + dn_r.w * 0.5, dn_r.y + dn_r.h * 0.5);
    assert_eq!(
        live.host.env.input.action_pressed(6),
        1,
        "GearDown touch pulse must survive finger release before sim step"
    );
    live.step_one_fixed_frame();
    assert_eq!(
        live.host.env.input.action_pressed(6),
        0,
        "GearDown touch pulse must clear after one sim step"
    );

    tap(&mut live, 2, up_r.x + up_r.w * 0.5, up_r.y + up_r.h * 0.5);
    assert_eq!(live.host.env.input.action_pressed(5), 1);
    live.step_one_fixed_frame();
    assert_eq!(live.host.env.input.action_pressed(5), 0);

    // 2. Open Cab Drawer (`...`): toggle Wipers, trigger Ignition, latch Handbrake, hold Horn.
    let quick = openkor_ui::touch_quick_button_rects_ex(
        1280.0,
        720.0,
        live.ui.options.top_hud,
        live.ui.options.touch_hud,
    );
    let (_, _, drawer_r) = quick
        .iter()
        .copied()
        .find(|(b, _, _)| *b == openkor_ui::TouchQuickButton::Drawer)
        .unwrap();
    tap(
        &mut live,
        3,
        drawer_r.x + drawer_r.w * 0.5,
        drawer_r.y + drawer_r.h * 0.5,
    );
    assert!(live.ui.touch.drawer_open);

    let (_, drawer_btns) = openkor_ui::touch_drawer_layout(
        1280.0,
        720.0,
        live.ui.options.top_hud,
        live.ui.options.touch_hud,
    );
    let find_db = |target: openkor_ui::TouchDrawerButton| {
        drawer_btns
            .iter()
            .copied()
            .find(|(b, _, _)| *b == target)
            .unwrap()
            .2
    };

    // Wipers toggle updates 3D windscreen state AND queues action 38 pulse.
    assert_eq!(live.windscreen.wipers_off, 1);
    let wip_r = find_db(openkor_ui::TouchDrawerButton::Wipers);
    tap(
        &mut live,
        4,
        wip_r.x + wip_r.w * 0.5,
        wip_r.y + wip_r.h * 0.5,
    );
    assert_eq!(live.windscreen.wipers_off, 0);
    assert_eq!(live.host.env.input.action_pressed(38), 1);
    live.step_one_fixed_frame();
    assert_eq!(live.host.env.input.action_pressed(38), 0);

    // Ignition queues action 41 pulse across finger release.
    let eng_r = find_db(openkor_ui::TouchDrawerButton::Engine);
    tap(
        &mut live,
        5,
        eng_r.x + eng_r.w * 0.5,
        eng_r.y + eng_r.h * 0.5,
    );
    assert_eq!(live.host.env.input.action_pressed(41), 1);
    live.step_one_fixed_frame();
    assert_eq!(live.host.env.input.action_pressed(41), 0);

    // Handbrake latches action 22 ON even after finger lifts, and stays engaged
    // across opening and closing an in-game modal (CB Radio).
    let hnd_r = find_db(openkor_ui::TouchDrawerButton::Handbrake);
    tap(
        &mut live,
        6,
        hnd_r.x + hnd_r.w * 0.5,
        hnd_r.y + hnd_r.h * 0.5,
    );
    assert_eq!(live.host.env.input.action_pressed(22), 1);
    live.step_one_fixed_frame();
    assert_eq!(live.host.env.input.action_pressed(22), 1);
    let (_, _, cb_r) = quick
        .iter()
        .copied()
        .find(|(b, _, _)| *b == openkor_ui::TouchQuickButton::Radio)
        .unwrap();
    tap(&mut live, 61, cb_r.x + cb_r.w * 0.5, cb_r.y + cb_r.h * 0.5);
    assert!(live.ui.economy.is_some());
    assert_eq!(live.host.env.input.action_pressed(22), 1);
    tap(&mut live, 62, cb_r.x + cb_r.w * 0.5, cb_r.y + cb_r.h * 0.5);
    assert!(live.ui.economy.is_none());
    assert!(live.ui.touch.handbrake_latched);
    assert!(live.ui.touch_drive.handbrake);
    assert_eq!(live.host.env.input.action_pressed(22), 1);
    // Re-open drawer for subsequent horn/steer-mode checks.
    tap(
        &mut live,
        63,
        drawer_r.x + drawer_r.w * 0.5,
        drawer_r.y + drawer_r.h * 0.5,
    );
    assert!(live.ui.touch.drawer_open);

    // Horn is hold-to-honk (action 21) and clears on finger release.
    let hrn_r = find_db(openkor_ui::TouchDrawerButton::Horn);
    live.handle_touch(TouchEvent {
        id: 7,
        phase: AppTouchPhase::Started,
        x: hrn_r.x + hrn_r.w * 0.5,
        y: hrn_r.y + hrn_r.h * 0.5,
    });
    assert_eq!(live.host.env.input.action_pressed(21), 1);
    live.handle_touch(TouchEvent {
        id: 7,
        phase: AppTouchPhase::Ended,
        x: hrn_r.x + hrn_r.w * 0.5,
        y: hrn_r.y + hrn_r.h * 0.5,
    });
    assert_eq!(live.host.env.input.action_pressed(21), 0);

    // 3. Switch to Slider steering via Cab Drawer: dragging LEFT produces positive cab `steer_axis`
    //    (matching retail Left arrow sign) without enabling analog pedal mode.
    let steer_btn = find_db(openkor_ui::TouchDrawerButton::SteerMode);
    tap(
        &mut live,
        8,
        steer_btn.x + steer_btn.w * 0.5,
        steer_btn.y + steer_btn.h * 0.5,
    );
    assert_eq!(
        live.ui.options.touch_hud.steer_mode,
        openkor_ui::TouchSteerMode::Slider
    );
    let half = openkor_ui::touch_slider_half_travel(1280.0, 720.0);
    live.handle_touch(TouchEvent {
        id: 9,
        phase: AppTouchPhase::Started,
        x: 240.0,
        y: 520.0,
    });
    live.handle_touch(TouchEvent {
        id: 9,
        phase: AppTouchPhase::Moved,
        x: 240.0 - half * 0.5,
        y: 520.0,
    });
    assert!(live.touch_analog_steer_active);
    assert!(live.host.world.core.player_view.engine_key_cruise_6d2060);
    assert!(!live.host.world.core.player_view.engine_key_auto_6d205c);
    assert!(
        live.host.env.input.steer_axis > 0.4,
        "dragging slider left must set positive steer_axis (retail left turn), got {}",
        live.host.env.input.steer_axis
    );
    assert_eq!(live.host.env.input.action_pressed(1), 0);
    assert_eq!(live.host.env.input.action_pressed(2), 0);

    // Release slider -> resets steer_axis to 0 and disables cruise analog mode.
    live.handle_touch(TouchEvent {
        id: 9,
        phase: AppTouchPhase::Ended,
        x: 240.0,
        y: 520.0,
    });
    assert!(!live.touch_analog_steer_active);
    assert!(!live.host.world.core.player_view.engine_key_cruise_6d2060);
    assert_eq!(live.host.env.input.steer_axis, 0.0);

    // 4. Returning to MainMenu while slider steering is held resets analog steering,
    //    `engine_key_cruise_6d2060`, latched handbrake, and drawer cleanly.
    live.handle_touch(TouchEvent {
        id: 10,
        phase: AppTouchPhase::Started,
        x: 240.0,
        y: 520.0,
    });
    live.handle_touch(TouchEvent {
        id: 10,
        phase: AppTouchPhase::Moved,
        x: 240.0 - half * 0.5,
        y: 520.0,
    });
    assert!(live.touch_analog_steer_active);
    assert!(live.host.world.core.player_view.engine_key_cruise_6d2060);
    live.execute_ui_actions(vec![UiAction::ReturnToMainMenu]);
    assert!(!live.ui.touch.handbrake_latched);
    assert!(!live.ui.touch.drawer_open);
    assert!(!live.touch_analog_steer_active);
    assert!(!live.host.world.core.player_view.engine_key_cruise_6d2060);
    assert_eq!(live.host.env.input.steer_axis, 0.0);
    assert_eq!(live.host.env.input.action_pressed(22), 0);
}

#[test]
fn phase1_render_scale_no_lod_draw_distance_mirrors_and_oracle_invariance() {
    let dir = std::env::var_os("OPENKOR_GAME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(game_dir);
    if !dir.join("ENV").join("ap.b3d").is_file() {
        return;
    }
    let Ok(mut engine) = openkor_render::RenderEngine::new_offscreen(RenderConfig {
        width: 1280,
        height: 720,
        force_fallback_adapter: false,
        vsync: false,
        msaa_samples: 1,
        render_scale: 0.75,
        auto_render_scale: false,
    }) else {
        return;
    };
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        Arc::clone(&vfs),
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            render_scale_override: Some(0.75),
            no_lod_override: Some(true),
            ..LiveGameConfig::default()
        },
    )
    .expect("live session");
    let mut headless = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("headless session");

    assert!((live.render_scale() - 0.75).abs() < 1e-4);
    assert!(live.renderer.no_lod);
    assert_eq!(engine.hdr_size(), (960, 540));
    assert_eq!(engine.scene_size(), (1280, 720));

    // Apply live SetOpenKorGraphics action with draw_distance_scale=1.5 and render_scale=1.25
    // while frozen backdrop is active -> re-arms needs_scene_grab and updates HDR size.
    live.was_frozen_backdrop = true;
    live.needs_scene_grab = false;
    live.execute_ui_actions(vec![UiAction::SetOpenKorGraphics {
        preset: openkor_ui::GraphicsPreset::Ultra,
        msaa_samples: 1,
        render_scale: 1.25,
        auto_render_scale: false,
        no_lod: true,
        draw_distance_scale: 1.5,
        clustered_lighting: true,
        shadows: openkor_ui::ShadowQuality::Ultra,
        reflections: openkor_ui::ReflectionQuality::Ultra,
        bloom: false,
        ao: false,
        fxaa: false,
        atmospheric_fog: false,
        tire_smoke: false,
    }]);
    assert!(live.needs_scene_grab);
    assert!((live.renderer.draw_distance_scale - 1.5).abs() < 1e-4);
    assert!(live.renderer.no_lod);
    live.was_frozen_backdrop = false;

    for _ in 0..3 {
        live.step_one_fixed_frame();
        headless.step_one_fixed_frame();
        let batches = live.render(&mut engine, 1.0).expect("render at 1.25x");
        assert!(batches > 0);
        assert_eq!(engine.hdr_size(), (1600, 900));
        assert_eq!(engine.scene_size(), (1280, 720));

        // Top mirror bezel rect stays in native (1280, 720) space!
        if let Some(top_r) = live.renderer.last_top_mirror_rect {
            assert!(
                top_r.x >= 0.0 && top_r.x + top_r.w <= 1280.5 && top_r.y + top_r.h <= 720.5,
                "top mirror bezel must stay in native 1280x720 coordinates, got {top_r:?}"
            );
        }
        // Oracle snapshot must remain bit-for-bit identical to unrendered headless session.
        let snap_live = live.host.oracle_frame_snapshot(0, false);
        let snap_head = headless.host.oracle_frame_snapshot(0, false);
        assert_eq!(
            snap_live, snap_head,
            "Phase 1 render_scale / no_lod / draw_distance_scale must be 100% Oracle-invariant"
        );
    }

    // Switch down to 0.50x (640x360) and verify native top-mirror rect stays identical to 1.25x.
    let top_rect_at_125 = live.renderer.last_top_mirror_rect;
    live.execute_ui_actions(vec![UiAction::SetOpenKorGraphics {
        preset: openkor_ui::GraphicsPreset::Low,
        msaa_samples: 1,
        render_scale: 0.50,
        auto_render_scale: false,
        no_lod: false,
        draw_distance_scale: 1.0,
        clustered_lighting: true,
        shadows: openkor_ui::ShadowQuality::Low,
        reflections: openkor_ui::ReflectionQuality::Low,
        bloom: false,
        ao: false,
        fxaa: false,
        atmospheric_fog: false,
        tire_smoke: false,
    }]);
    let _ = live.render(&mut engine, 1.0).expect("render at 0.50x");
    assert_eq!(engine.hdr_size(), (640, 360));
    assert_eq!(
        live.renderer.last_top_mirror_rect, top_rect_at_125,
        "native top mirror rect must remain invariant across render scales"
    );
}

#[test]
fn phase2_materials_ini_vfs_overlay_and_pass_timings_contract() {
    use openkor_formats::scene_res::{
        MaterialEntry, MaterialSpec, SceneResFile, SceneResMode, TextureFileEntry,
    };
    use openkor_render::{
        ClearFlags, MAX_PROFILED_PASSES, RenderConfig, SceneAssetBank, SurfaceClass,
    };
    use openkor_vfs::{MemoryVfs, OverlayVfs};

    // 1. VFS-layered `materials.ini` overrides semantic material classification cleanly, while
    //    default `CarPaint` preserves grounded satin/matte roughness=0.55, clearcoat=0.0.
    let base_vfs: Arc<dyn Vfs> = Arc::new(MemoryVfs::new());
    let mod_vfs = MemoryVfs::new();
    mod_vfs
        .write(
            "materials.ini",
            b"[mat_asphalt_01]\nclass = Asphalt\nroughness = 0.78\n\n[mat_chrome_bumper]\nclass = Chrome\nmetallic = 0.96\nroughness = 0.14\n",
        )
        .expect("write materials.ini");
    let layered = OverlayVfs::new(vec![Arc::new(mod_vfs)], base_vfs);

    let res = SceneResFile {
        mode: SceneResMode::Text,
        effects: Vec::new(),
        sound_files: Vec::new(),
        sounds: Vec::new(),
        mask_files: Vec::new(),
        palette_files: Vec::new(),
        back_files: Vec::new(),
        colors: Vec::new(),
        texture_files: vec![
            TextureFileEntry {
                name: "txr\\road.txr".into(),
                noload: false,
                memfix: false,
                bumpcoord: false,
                extra_param: 0,
                payload: None,
            },
            TextureFileEntry {
                name: "txr\\zil_body.txr".into(),
                noload: false,
                memfix: false,
                bumpcoord: false,
                extra_param: 0,
                payload: None,
            },
        ],
        materials: vec![
            MaterialEntry {
                name: "mat_asphalt_01".into(),
                raw_spec: String::new(),
                spec: MaterialSpec {
                    tex_idx: 0,
                    ..MaterialSpec::default()
                },
            },
            MaterialEntry {
                name: "mat_chrome_bumper".into(),
                raw_spec: String::new(),
                spec: MaterialSpec {
                    tex_idx: 1,
                    ..MaterialSpec::default()
                },
            },
            MaterialEntry {
                name: "zil_body_paint".into(),
                raw_spec: String::new(),
                spec: MaterialSpec {
                    tex_idx: 1,
                    reflect: 0.25,
                    ..MaterialSpec::default()
                },
            },
        ],
    };

    let cid = ClusterId(0);
    let mut bank = SceneAssetBank::new();
    bank.register_cluster_res(cid, res, Vec::new(), "", None, true);
    bank.load_material_overrides_from_vfs(&layered, "materials.ini");

    let road = bank.semantic_material(cid, 0);
    assert_eq!(road.class, SurfaceClass::Asphalt);
    assert!((road.roughness - 0.78).abs() < 1e-5);

    let chrome = bank.semantic_material(cid, 1);
    assert_eq!(chrome.class, SurfaceClass::Chrome);
    assert!((chrome.metallic - 0.96).abs() < 1e-5);
    assert!((chrome.roughness - 0.14).abs() < 1e-5);

    let paint = bank.semantic_material(cid, 2);
    assert_eq!(paint.class, SurfaceClass::CarPaint);
    assert!(
        (paint.roughness - 0.55).abs() < 1e-5,
        "default CarPaint roughness must be satin/matte 0.55, got {}",
        paint.roughness
    );
    assert!(
        paint.clearcoat.abs() < 1e-6,
        "default CarPaint clearcoat must be 0.0, got {}",
        paint.clearcoat
    );

    // 2. `RenderEngine::warmup_core_pipelines` + `PassProfiler` -> `LiveWorldRenderer::sync_pass_timings`.
    let Ok(mut engine) = RenderEngine::new_offscreen(RenderConfig {
        width: 160,
        height: 120,
        force_fallback_adapter: false,
        vsync: false,
        msaa_samples: 1,
        render_scale: 1.0,
        auto_render_scale: false,
    }) else {
        return;
    };
    let warmed = engine.warmup_core_pipelines();
    assert!(
        warmed > 0,
        "warmup_core_pipelines must precompile core PSOs"
    );
    assert!(engine.cached_scene_pipeline_count() >= warmed);

    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.2, 0.3, 0.4, 1.0], 1.0, None);
    engine.resolve_hdr_to_ldr();
    let _ = engine.present();

    let mut renderer = LiveWorldRenderer::new(false);
    renderer.sync_pass_timings(&engine);
    assert!(
        !renderer.last_pass_timings.is_empty(),
        "PassProfiler must populate pass timing entries after render+resolve"
    );
    assert!(renderer.last_pass_timings.len() <= MAX_PROFILED_PASSES);
    assert!(
        renderer
            .last_pass_timings
            .iter()
            .all(|t| t.cpu_ms.is_finite() && t.cpu_ms >= 0.0),
        "all pass CPU timings must be finite non-negative: {:?}",
        renderer.last_pass_timings
    );
}

#[test]
fn phase2_immutable_scene_graph_during_live_render_and_dev_menu_pass_timings() {
    use openkor_render::{MAX_PROFILED_PASSES, RenderConfig};
    use openkor_scene::{SceneGraph, SceneNodeKind};
    use openkor_vfs::HostFs;

    let Some(dir) = std::env::var_os("OPENKOR_GAME_DIR").map(std::path::PathBuf::from) else {
        return;
    };
    let Ok(mut engine) = RenderEngine::new_offscreen(RenderConfig {
        width: 640,
        height: 360,
        force_fallback_adapter: false,
        vsync: false,
        msaa_samples: 1,
        render_scale: 1.0,
        auto_render_scale: false,
    }) else {
        return;
    };

    #[derive(Debug, PartialEq)]
    struct GraphPresentationSnapshot {
        flags: Vec<u32>,
        matrices: Vec<(usize, [u32; 12])>,
        switches: Vec<(usize, i32)>,
        lights: Vec<(usize, i32, [u32; 4], [u32; 3])>,
        env_fogs: Vec<(usize, [u64; 5], i32)>,
        mat_reflect_color: Vec<(usize, usize, u32, i32, u32)>,
    }

    fn snapshot_graph(g: &SceneGraph) -> GraphPresentationSnapshot {
        let mut flags = Vec::with_capacity(g.nodes().len());
        let mut matrices = Vec::new();
        let mut switches = Vec::new();
        let mut lights = Vec::new();
        let mut env_fogs = Vec::new();
        for (idx, n) in g.nodes().iter().enumerate() {
            flags.push(n.flags);
            match &n.kind {
                SceneNodeKind::Matrix { pose, .. } => {
                    matrices.push((idx, pose.curr.m.map(f32::to_bits)));
                }
                SceneNodeKind::Switch { active_slot, .. } => {
                    switches.push((idx, *active_slot));
                }
                SceneNodeKind::Light {
                    i136, color, extra, ..
                } => {
                    lights.push((idx, *i136, color.map(f32::to_bits), extra.map(f32::to_bits)));
                }
                SceneNodeKind::EnvFog {
                    d56,
                    d64,
                    d72,
                    d80,
                    d88,
                    i96,
                } => {
                    env_fogs.push((
                        idx,
                        [
                            d56.to_bits(),
                            d64.to_bits(),
                            d72.to_bits(),
                            d80.to_bits(),
                            d88.to_bits(),
                        ],
                        *i96,
                    ));
                }
                _ => {}
            }
        }
        let mut mat_reflect_color = Vec::new();
        for (cidx, cl) in g.clusters().iter().enumerate() {
            for (midx, mat) in cl.materials.iter().enumerate() {
                mat_reflect_color.push((
                    cidx,
                    midx,
                    mat.spec.reflect.to_bits(),
                    mat.spec.color,
                    mat.spec.flags,
                ));
            }
        }
        GraphPresentationSnapshot {
            flags,
            matrices,
            switches,
            lights,
            env_fogs,
            mat_reflect_color,
        }
    }

    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        Arc::clone(&vfs),
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("live session");
    let mut headless = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("headless session");

    live.step_one_fixed_frame();
    headless.step_one_fixed_frame();

    // Pre-sync world assets before taking the graph snapshot so `render()` exercises pure presentation.
    live.renderer.sync_with_host(&mut engine, &live.host);
    let before = snapshot_graph(&live.host.env.scene.graph);
    let batches = live.render(&mut engine, 1.0).expect("live render");
    assert!(batches > 0);
    let after = snapshot_graph(&live.host.env.scene.graph);

    assert_eq!(
        before.flags, after.flags,
        "Phase 2 render must not mutate any SceneGraph node flags/hidden bits"
    );
    assert_eq!(
        before.matrices, after.matrices,
        "Phase 2 render must not mutate any SceneGraph Matrix node"
    );
    assert_eq!(
        before.switches, after.switches,
        "Phase 2 render must not mutate any SceneGraph Switch node"
    );
    assert_eq!(
        before.lights, after.lights,
        "Phase 2 render must not mutate any SceneGraph Light node"
    );
    assert_eq!(
        before.env_fogs, after.env_fogs,
        "Phase 2 render must not mutate any SceneGraph EnvFog node"
    );
    assert_eq!(
        before.mat_reflect_color, after.mat_reflect_color,
        "Phase 2 render must not mutate any SceneGraph cluster material"
    );

    // Verify PassProfiler -> HudSnapshot bridge when dev_menu is closed vs open.
    live.ui.dev_menu.open = false;
    assert!(live.build_hud_snapshot().pass_timings.is_empty());
    live.ui.dev_menu.open = true;
    let snap_open = live.build_hud_snapshot();
    assert!(
        !snap_open.pass_timings.is_empty() && snap_open.pass_timings.len() <= MAX_PROFILED_PASSES,
        "dev_menu Tab 5 must receive bounded pass timings, got {}",
        snap_open.pass_timings.len()
    );

    // Oracle bit-exactness preserved across render ticks.
    assert_eq!(
        live.host.oracle_frame_snapshot(0, false),
        headless.host.oracle_frame_snapshot(0, false),
        "Phase 2 rendering must remain 100% Oracle bit-exact"
    );
}

#[test]
fn phase3_clustered_multi_view_debug_views_and_oracle_invariance() {
    use openkor_render::RenderConfig;
    use openkor_vfs::HostFs;

    let Some(dir) = std::env::var_os("OPENKOR_GAME_DIR").map(std::path::PathBuf::from) else {
        return;
    };
    let Ok(mut engine) = RenderEngine::new_offscreen(RenderConfig {
        width: 1280,
        height: 720,
        ..RenderConfig::default()
    }) else {
        return;
    };
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        Arc::clone(&vfs),
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("live session");
    let mut headless = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("headless session");

    // 1. Switch to High preset (clustered_lighting = true) and render in cab view with mirrors.
    live.execute_ui_actions(vec![UiAction::SetOpenKorGraphics {
        preset: openkor_ui::GraphicsPreset::High,
        msaa_samples: 1,
        render_scale: 1.0,
        auto_render_scale: false,
        no_lod: false,
        draw_distance_scale: 1.0,
        clustered_lighting: true,
        shadows: openkor_ui::ShadowQuality::High,
        reflections: openkor_ui::ReflectionQuality::High,
        bloom: false,
        ao: false,
        fxaa: false,
        atmospheric_fog: false,
        tire_smoke: false,
    }]);
    assert!(live.renderer.clustered_lighting);

    for step in 0..3 {
        live.step_one_fixed_frame();
        headless.step_one_fixed_frame();
        let dbg_action = match step {
            0 => openkor_ui::RenderDebugView::Off,
            1 => openkor_ui::RenderDebugView::LightClusterHeatmap,
            _ => openkor_ui::RenderDebugView::LinearDepth,
        };
        live.execute_ui_actions(vec![UiAction::SetRenderDebugView(dbg_action)]);
        let batches = live
            .render(&mut engine, 1.0)
            .expect("Phase 3 clustered multi-view render");
        assert!(batches > 0);
        let _ = engine.present();
        live.renderer.sync_pass_timings(&engine);
        assert!(
            live.renderer
                .last_pass_timings
                .iter()
                .any(|p| p.label == "LightCull"),
            "Clustered Forward+ frame must record a LightCull pass timing entry, got {:?}",
            live.renderer.last_pass_timings
        );
        assert!(live.renderer.last_active_lights_count >= 1);
        assert!(live.renderer.last_lights.len() <= 32);

        live.ui.dev_menu.open = true;
        let hud_snap = live.build_hud_snapshot();
        assert_eq!(
            hud_snap.active_lights_count,
            live.renderer.last_active_lights_count
        );
        let expected_engine_dbg = match dbg_action {
            openkor_ui::RenderDebugView::Off => openkor_render::RenderDebugView::Off,
            openkor_ui::RenderDebugView::LightClusterHeatmap => {
                openkor_render::RenderDebugView::LightClusterHeatmap
            }
            openkor_ui::RenderDebugView::LinearDepth => {
                openkor_render::RenderDebugView::LinearDepth
            }
            openkor_ui::RenderDebugView::ShadowCascades => {
                openkor_render::RenderDebugView::ShadowCascades
            }
            openkor_ui::RenderDebugView::ShadowAtlas => {
                openkor_render::RenderDebugView::ShadowAtlas
            }
            openkor_ui::RenderDebugView::PuddleMask => openkor_render::RenderDebugView::PuddleMask,
            openkor_ui::RenderDebugView::Roughness => openkor_render::RenderDebugView::Roughness,
            openkor_ui::RenderDebugView::Normals => openkor_render::RenderDebugView::Normals,
            openkor_ui::RenderDebugView::SSRConfidence => {
                openkor_render::RenderDebugView::SSRConfidence
            }
            openkor_ui::RenderDebugView::AmbientOcclusion => {
                openkor_render::RenderDebugView::AmbientOcclusion
            }
            openkor_ui::RenderDebugView::Overexposure => {
                openkor_render::RenderDebugView::Overexposure
            }
        };
        assert_eq!(engine.render_debug_view(), expected_engine_dbg);

        // Bit-exact Oracle invariance across clustered world, mirrors, cab, and debug views.
        assert_eq!(
            live.host.oracle_frame_snapshot(0, false),
            headless.host.oracle_frame_snapshot(0, false),
            "Phase 3 Clustered Forward+ must remain 100% Oracle bit-exact on frame {step}"
        );
    }

    // 2. Toggle back to Classic preset (clustered_lighting = false) + reset debug view.
    live.execute_ui_actions(vec![
        UiAction::SetOpenKorGraphics {
            preset: openkor_ui::GraphicsPreset::Classic,
            msaa_samples: 1,
            render_scale: 1.0,
            auto_render_scale: false,
            no_lod: false,
            draw_distance_scale: 1.0,
            clustered_lighting: false,
            shadows: openkor_ui::ShadowQuality::Off,
            reflections: openkor_ui::ReflectionQuality::Off,
            bloom: false,
            ao: false,
            fxaa: false,
            atmospheric_fog: false,
            tire_smoke: false,
        },
        UiAction::SetRenderDebugView(openkor_ui::RenderDebugView::Off),
    ]);
    assert!(!live.renderer.clustered_lighting);
    live.step_one_fixed_frame();
    headless.step_one_fixed_frame();
    let batches_classic = live
        .render(&mut engine, 1.0)
        .expect("Classic fallback render");
    assert!(batches_classic > 0);
    let _ = engine.present();
    live.renderer.sync_pass_timings(&engine);
    assert!(
        !live
            .renderer
            .last_pass_timings
            .iter()
            .any(|p| p.label == "LightCull"),
        "Classic mode must not dispatch LightCull compute pass, got {:?}",
        live.renderer.last_pass_timings
    );
    assert_eq!(
        engine.render_debug_view(),
        openkor_render::RenderDebugView::Off
    );
    assert_eq!(
        live.host.oracle_frame_snapshot(0, false),
        headless.host.oracle_frame_snapshot(0, false),
        "Classic toggle after Clustered Forward+ must remain 100% Oracle bit-exact"
    );
}

#[test]
fn phase3_clustered_local_light_priority_sorts_deterministically_and_caps_at_512() {
    use openkor_render::{LightDesc, LightType};

    let cam = Vec3::new(10.0, 20.0, 0.0);
    let mut lights: Vec<LightDesc> = (0..640usize)
        .map(|i| {
            // Reverse distances so later lights are closer, with ties on adjacent pairs (638 & 639 -> dist=1.0).
            let dist = ((639 - i) / 2) as f32 * 2.0 + 1.0;
            LightDesc {
                kind: LightType::Point,
                position: [cam.x, cam.y + dist, cam.z],
                direction: [0.0, 0.0, -1.0],
                diffuse: [i as f32, 0.0, 0.0, 1.0],
                ambient: [0.0; 4],
                attenuation: [1.0, 0.05, 0.01],
                range: 30.0,
                theta: 0.0,
                phi: 0.0,
                falloff: 1.0,
                grazing_lift: 0.0,
                ..LightDesc::default()
            }
        })
        .collect();

    super::renderer::prioritize_clustered_local_lights(&mut lights, cam);
    assert_eq!(lights.len(), super::renderer::MAX_CLUSTERED_LOCAL_LIGHTS);
    // Closest pair (original indices 638 and 639, dist = 1.0) must come first in original tie order.
    assert!((lights[0].position[1] - (cam.y + 1.0)).abs() < 1e-4);
    assert_eq!(lights[0].diffuse[0], 638.0);
    assert_eq!(lights[1].diffuse[0], 639.0);
    // Monotonically non-decreasing distance across all 512 kept lights.
    for w in lights.windows(2) {
        assert!(w[0].position[1] <= w[1].position[1] + 1e-4);
    }
}

#[test]
fn phase4_csm_live_world_timings_debug_view_and_oracle_invariance() {
    use openkor_render::{RenderConfig, ShadowQuality};
    use openkor_vfs::HostFs;

    let Some(dir) = std::env::var_os("OPENKOR_GAME_DIR").map(std::path::PathBuf::from) else {
        return;
    };
    let Ok(mut engine) = RenderEngine::new_offscreen(RenderConfig {
        width: 1280,
        height: 720,
        ..RenderConfig::default()
    }) else {
        return;
    };
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        Arc::clone(&vfs),
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            shadows_override: Some(openkor_ui::ShadowQuality::High),
            ..LiveGameConfig::default()
        },
    )
    .expect("live session with --shadows high");
    let mut headless = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("headless session");

    assert_eq!(live.renderer.shadow_quality, ShadowQuality::High);
    assert_eq!(
        live.ui.options.openkor.shadows,
        openkor_ui::ShadowQuality::High
    );

    // 1. Render daytime frames with High CSM (3 cascades) + ShadowCascades debug view.
    live.host.world.core.weather.dev_set_hour(12.0);
    headless.host.world.core.weather.dev_set_hour(12.0);
    live.execute_ui_actions(vec![UiAction::SetRenderDebugView(
        openkor_ui::RenderDebugView::ShadowCascades,
    )]);

    for step in 0..3 {
        live.step_one_fixed_frame();
        headless.step_one_fixed_frame();
        let batches = live
            .render(&mut engine, 1.0)
            .expect("Phase 4 CSM live world render");
        assert!(batches > 0);
        let _ = engine.present();
        live.renderer.sync_pass_timings(&engine);

        assert_eq!(engine.shadow_quality(), ShadowQuality::High);
        assert_eq!(
            engine.render_debug_view(),
            openkor_render::RenderDebugView::ShadowCascades
        );
        let csm_entries: Vec<_> = live
            .renderer
            .last_pass_timings
            .iter()
            .filter(|p| p.label == "ShadowCSM")
            .collect();
        assert_eq!(
            csm_entries.len(),
            1,
            "PassProfiler must emit exactly one aggregated ShadowCSM entry, got {:?}",
            live.renderer.last_pass_timings
        );
        assert!(csm_entries[0].cpu_ms >= 0.0);

        assert_eq!(
            live.host.oracle_frame_snapshot(0, false),
            headless.host.oracle_frame_snapshot(0, false),
            "Phase 4 CSM rendering must remain 100% Oracle bit-exact on frame {step}"
        );
    }

    // 2. Switch live to ShadowQuality::Off (Classic) and verify ShadowCSM disappears.
    live.execute_ui_actions(vec![
        UiAction::SetOpenKorGraphics {
            preset: openkor_ui::GraphicsPreset::Classic,
            msaa_samples: 1,
            render_scale: 1.0,
            auto_render_scale: false,
            no_lod: false,
            draw_distance_scale: 1.0,
            clustered_lighting: false,
            shadows: openkor_ui::ShadowQuality::Off,
            reflections: openkor_ui::ReflectionQuality::Off,
            bloom: false,
            ao: false,
            fxaa: false,
            atmospheric_fog: false,
            tire_smoke: false,
        },
        UiAction::SetRenderDebugView(openkor_ui::RenderDebugView::Off),
    ]);
    assert_eq!(live.renderer.shadow_quality, ShadowQuality::Off);
    live.step_one_fixed_frame();
    headless.step_one_fixed_frame();
    let batches_off = live
        .render(&mut engine, 1.0)
        .expect("Phase 4 CSM Off render");
    assert!(batches_off > 0);
    let _ = engine.present();
    live.renderer.sync_pass_timings(&engine);

    assert_eq!(engine.shadow_quality(), ShadowQuality::Off);
    assert!(
        !live
            .renderer
            .last_pass_timings
            .iter()
            .any(|p| p.label == "ShadowCSM"),
        "ShadowQuality::Off must not emit ShadowCSM timings, got {:?}",
        live.renderer.last_pass_timings
    );
    assert_eq!(
        live.host.oracle_frame_snapshot(0, false),
        headless.host.oracle_frame_snapshot(0, false),
        "Phase 4 CSM Off toggle must remain 100% Oracle bit-exact"
    );

    // 3. Switch live to Ultra (4 cascades) and verify clean reallocation & Oracle invariance.
    live.execute_ui_actions(vec![UiAction::SetOpenKorGraphics {
        preset: openkor_ui::GraphicsPreset::Ultra,
        msaa_samples: 1,
        render_scale: 1.0,
        auto_render_scale: false,
        no_lod: false,
        draw_distance_scale: 1.0,
        clustered_lighting: true,
        shadows: openkor_ui::ShadowQuality::Ultra,
        reflections: openkor_ui::ReflectionQuality::Ultra,
        bloom: false,
        ao: false,
        fxaa: false,
        atmospheric_fog: false,
        tire_smoke: false,
    }]);
    live.step_one_fixed_frame();
    headless.step_one_fixed_frame();
    let batches_ultra = live
        .render(&mut engine, 1.0)
        .expect("Phase 4 CSM Ultra render");
    assert!(batches_ultra > 0);
    let _ = engine.present();
    live.renderer.sync_pass_timings(&engine);
    assert_eq!(engine.shadow_quality(), ShadowQuality::Ultra);
    assert!(
        live.renderer
            .last_pass_timings
            .iter()
            .any(|p| p.label == "ShadowCSM"),
        "ShadowQuality::Ultra must record ShadowCSM timings"
    );
    assert_eq!(
        live.host.oracle_frame_snapshot(0, false),
        headless.host.oracle_frame_snapshot(0, false),
        "Phase 4 CSM Ultra must remain 100% Oracle bit-exact"
    );
}

#[test]
fn phase4_spot_shadow_atlas_live_night_timings_debug_view_and_oracle_invariance() {
    use openkor_render::{RenderConfig, ShadowQuality};
    use openkor_vfs::HostFs;

    let Some(dir) = std::env::var_os("OPENKOR_GAME_DIR").map(std::path::PathBuf::from) else {
        return;
    };
    let Ok(mut engine) = RenderEngine::new_offscreen(RenderConfig {
        width: 1280,
        height: 720,
        ..RenderConfig::default()
    }) else {
        return;
    };
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        Arc::clone(&vfs),
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            shadows_override: Some(openkor_ui::ShadowQuality::High),
            ..LiveGameConfig::default()
        },
    )
    .expect("live session with --shadows high");
    let mut headless = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("headless session");

    // Set nighttime (hour = 23.0) with headlights enabled on both sessions identically.
    live.host.world.core.weather.dev_set_hour(23.0);
    headless.host.world.core.weather.dev_set_hour(23.0);
    if let Some(pcar) = live
        .host
        .world
        .core
        .player_view
        .validated_player_car(&live.host.world.core.vehicles)
        && let Some(v) = live.host.world.core.vehicles.get_mut(pcar)
    {
        v.sync.flags_20920 = 1;
    }
    if let Some(pcar) = headless
        .host
        .world
        .core
        .player_view
        .validated_player_car(&headless.host.world.core.vehicles)
        && let Some(v) = headless.host.world.core.vehicles.get_mut(pcar)
    {
        v.sync.flags_20920 = 1;
    }
    live.execute_ui_actions(vec![
        UiAction::SetOpenKorGraphics {
            preset: openkor_ui::GraphicsPreset::High,
            msaa_samples: 1,
            render_scale: 1.0,
            auto_render_scale: false,
            no_lod: false,
            draw_distance_scale: 1.0,
            clustered_lighting: true,
            shadows: openkor_ui::ShadowQuality::High,
            reflections: openkor_ui::ReflectionQuality::High,
            bloom: false,
            ao: false,
            fxaa: false,
            atmospheric_fog: false,
            tire_smoke: false,
        },
        UiAction::SetRenderDebugView(openkor_ui::RenderDebugView::ShadowAtlas),
    ]);

    // 1. Nighttime High + ShadowAtlas debug view: aggregated ShadowSpot row + Oracle invariance.
    for step in 0..3 {
        live.step_one_fixed_frame();
        headless.step_one_fixed_frame();
        let batches = live
            .render(&mut engine, 1.0)
            .expect("Phase 4.2 night High render");
        assert!(batches > 0);
        let _ = engine.present();
        live.renderer.sync_pass_timings(&engine);

        assert_eq!(engine.shadow_quality(), ShadowQuality::High);
        assert_eq!(engine.effective_spot_atlas_layout().max_slots, 8);
        assert_eq!(
            engine.render_debug_view(),
            openkor_render::RenderDebugView::ShadowAtlas
        );
        let spot_entries: Vec<_> = live
            .renderer
            .last_pass_timings
            .iter()
            .filter(|p| p.label == "ShadowSpot")
            .collect();
        assert_eq!(
            spot_entries.len(),
            1,
            "PassProfiler must emit exactly one aggregated ShadowSpot entry at night, got {:?}",
            live.renderer.last_pass_timings
        );
        assert!(spot_entries[0].cpu_ms >= 0.0);
        assert_eq!(
            live.host.oracle_frame_snapshot(0, false),
            headless.host.oracle_frame_snapshot(0, false),
            "Phase 4.2 nighttime High rendering must stay bit-exact Oracle invariant on frame {step}"
        );
    }

    // 2. Switch to Low (1 player-only slot, 512x512).
    live.execute_ui_actions(vec![UiAction::SetOpenKorGraphics {
        preset: openkor_ui::GraphicsPreset::Low,
        msaa_samples: 1,
        render_scale: 1.0,
        auto_render_scale: false,
        no_lod: false,
        draw_distance_scale: 1.0,
        clustered_lighting: true,
        shadows: openkor_ui::ShadowQuality::Low,
        reflections: openkor_ui::ReflectionQuality::Low,
        bloom: false,
        ao: false,
        fxaa: false,
        atmospheric_fog: false,
        tire_smoke: false,
    }]);
    live.step_one_fixed_frame();
    headless.step_one_fixed_frame();
    let batches_low = live
        .render(&mut engine, 1.0)
        .expect("Phase 4.2 night Low render");
    assert!(batches_low > 0);
    let _ = engine.present();
    live.renderer.sync_pass_timings(&engine);
    assert_eq!(engine.effective_spot_atlas_layout().max_slots, 1);
    assert_eq!(
        live.renderer
            .last_pass_timings
            .iter()
            .filter(|p| p.label == "ShadowSpot")
            .count(),
        1
    );
    assert_eq!(
        live.host.oracle_frame_snapshot(0, false),
        headless.host.oracle_frame_snapshot(0, false)
    );

    // 3. Switch to Classic (!clustered_lighting) + ShadowQuality::High -> ShadowSpot must be skipped!
    live.execute_ui_actions(vec![UiAction::SetOpenKorGraphics {
        preset: openkor_ui::GraphicsPreset::Custom,
        msaa_samples: 1,
        render_scale: 1.0,
        auto_render_scale: false,
        no_lod: false,
        draw_distance_scale: 1.0,
        clustered_lighting: false,
        shadows: openkor_ui::ShadowQuality::High,
        reflections: openkor_ui::ReflectionQuality::Off,
        bloom: false,
        ao: false,
        fxaa: false,
        atmospheric_fog: false,
        tire_smoke: false,
    }]);
    live.step_one_fixed_frame();
    headless.step_one_fixed_frame();
    let batches_classic = live
        .render(&mut engine, 1.0)
        .expect("Phase 4.2 Classic render");
    assert!(batches_classic > 0);
    let _ = engine.present();
    live.renderer.sync_pass_timings(&engine);
    assert!(
        !live
            .renderer
            .last_pass_timings
            .iter()
            .any(|p| p.label == "ShadowSpot"),
        "Classic (!clustered_lighting) must skip ShadowSpot pass, got {:?}",
        live.renderer.last_pass_timings
    );

    // 4. Switch to ShadowQuality::Off -> ShadowSpot absent, ShadowAtlas debug view safe.
    live.execute_ui_actions(vec![
        UiAction::SetOpenKorGraphics {
            preset: openkor_ui::GraphicsPreset::Classic,
            msaa_samples: 1,
            render_scale: 1.0,
            auto_render_scale: false,
            no_lod: false,
            draw_distance_scale: 1.0,
            clustered_lighting: false,
            shadows: openkor_ui::ShadowQuality::Off,
            reflections: openkor_ui::ReflectionQuality::Off,
            bloom: false,
            ao: false,
            fxaa: false,
            atmospheric_fog: false,
            tire_smoke: false,
        },
        UiAction::SetRenderDebugView(openkor_ui::RenderDebugView::Off),
    ]);
    live.step_one_fixed_frame();
    headless.step_one_fixed_frame();
    let batches_off = live.render(&mut engine, 1.0).expect("Phase 4.2 Off render");
    assert!(batches_off > 0);
    let _ = engine.present();
    live.renderer.sync_pass_timings(&engine);
    assert!(!engine.effective_spot_atlas_layout().is_enabled());
    assert!(
        !live
            .renderer
            .last_pass_timings
            .iter()
            .any(|p| p.label == "ShadowSpot")
    );
    assert_eq!(
        live.host.oracle_frame_snapshot(0, false),
        headless.host.oracle_frame_snapshot(0, false)
    );
}

#[test]
fn surface_wetness_state_ramps_dries_freezes_on_pause_and_snaps_on_teleport() {
    use super::renderer::SurfaceWetnessState;
    let mut s = SurfaceWetnessState::default();
    let p0 = Vec3::new(0.0, 0.0, 1.0);

    // Initial dry frame snaps cleanly to 0.
    let (w0, r0, snapped0) = s.update(10.0, p0, false, 0.0);
    assert_eq!((w0, r0, snapped0), (0.0, 0.0, false));

    // Rain starts -> ramps smoothly over multiple frames.
    let (w1, r1, _) = s.update(10.2, p0, true, 1.0);
    assert!(w1 > 0.0 && w1 < 0.1 && r1 > 0.0 && r1 < 0.2);

    // Paused (game_time unchanged) -> freezes completely.
    let (wp, rp, _) = s.update(10.2, p0, true, 1.0);
    assert_eq!((wp, rp), (w1, r1));

    // Teleport (> 25 m) -> snaps directly to target wetness/rain.
    let (wt, rt, _) = s.update(10.3, Vec3::new(100.0, 0.0, 1.0), true, 1.0);
    assert!((wt - 1.0).abs() < 1e-5 && (rt - 1.0).abs() < 1e-5);

    // Rain stops -> dries gradually (~35 s).
    let (wd, rd, _) = s.update(10.5, Vec3::new(100.0, 0.0, 1.0), false, 0.0);
    assert!(wd < 1.0 && wd > 0.9 && rd < 1.0 && rd > 0.8);

    // Deferred snap_next (dev_menu weather jump): if rendered BEFORE the 20 Hz sim tick updates
    // weather/game_time, the snap stays armed; once weather changes or sim advances, it snaps and
    // signals `snapped == true` for cubemap invalidation!
    s.snap_next();
    let (w_wait, r_wait, snapped_wait) = s.update(10.5, Vec3::new(100.0, 0.0, 1.0), false, 0.0);
    assert!(
        !snapped_wait && (w_wait - wd).abs() < 1e-5 && (r_wait - rd).abs() < 1e-5,
        "deferred snap must wait until weather changes or sim ticks"
    );
    let (ws, rs, snapped_now) = s.update(10.55, Vec3::new(100.0, 0.0, 1.0), false, 0.0);
    assert_eq!((ws, rs, snapped_now), (0.0, 0.0, true));
}

#[test]
fn phase5_wet_roads_env_probe_timings_debug_views_and_oracle_invariance() {
    use openkor_render::{ReflectionQuality, RenderConfig};
    use openkor_vfs::HostFs;

    let Some(dir) = std::env::var_os("OPENKOR_GAME_DIR").map(std::path::PathBuf::from) else {
        return;
    };
    let Ok(mut engine) = RenderEngine::new_offscreen(RenderConfig {
        width: 1280,
        height: 720,
        ..RenderConfig::default()
    }) else {
        return;
    };
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        Arc::clone(&vfs),
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            reflections_override: Some(openkor_ui::ReflectionQuality::High),
            ..LiveGameConfig::default()
        },
    )
    .expect("live session with --reflections high");
    let mut headless = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("headless session");

    // Verify --reflections high override initialized renderer and UI option cleanly.
    assert_eq!(live.renderer.reflection_quality, ReflectionQuality::High);
    assert_eq!(
        live.ui.options.openkor.reflections,
        openkor_ui::ReflectionQuality::High
    );

    // 1. Render 3 frames at High (sync 6-face frame 0 + amortized 1-face frames 1..2), exercising
    //    PuddleMask and Roughness debug views and checking EnvProbe aggregation & Oracle parity!
    for (step, dbg_view) in [
        openkor_ui::RenderDebugView::Off,
        openkor_ui::RenderDebugView::PuddleMask,
        openkor_ui::RenderDebugView::Roughness,
    ]
    .into_iter()
    .enumerate()
    {
        live.execute_ui_actions(vec![UiAction::SetRenderDebugView(dbg_view)]);
        live.step_one_fixed_frame();
        headless.step_one_fixed_frame();
        let batches = live
            .render(&mut engine, 1.0)
            .expect("Phase 5.1 High reflection render");
        assert!(batches > 0);
        let _ = engine.present();
        live.renderer.sync_pass_timings(&engine);

        assert_eq!(engine.reflection_quality(), ReflectionQuality::High);
        assert_eq!(engine.env_probe_resolution(), 128);
        let env_entries: Vec<_> = live
            .renderer
            .last_pass_timings
            .iter()
            .filter(|p| p.label == "EnvProbe")
            .collect();
        assert_eq!(
            env_entries.len(),
            1,
            "PassProfiler must emit exactly one aggregated EnvProbe row on frame {step}, got {:?}",
            live.renderer.last_pass_timings
        );
        assert_eq!(
            live.host.oracle_frame_snapshot(0, false),
            headless.host.oracle_frame_snapshot(0, false),
            "Phase 5.1 dynamic reflections must remain 100% Oracle bit-exact on frame {step}"
        );
    }

    // 2. Custom Classic-lighting (`clustered_lighting = false`) + ReflectionQuality::Medium fallback!
    live.execute_ui_actions(vec![
        UiAction::SetOpenKorGraphics {
            preset: openkor_ui::GraphicsPreset::Custom,
            msaa_samples: 1,
            render_scale: 1.0,
            auto_render_scale: false,
            no_lod: false,
            draw_distance_scale: 1.0,
            clustered_lighting: false,
            shadows: openkor_ui::ShadowQuality::Off,
            reflections: openkor_ui::ReflectionQuality::Medium,
            bloom: false,
            ao: false,
            fxaa: false,
            atmospheric_fog: false,
            tire_smoke: false,
        },
        UiAction::SetRenderDebugView(openkor_ui::RenderDebugView::Off),
    ]);
    live.step_one_fixed_frame();
    headless.step_one_fixed_frame();
    let batches_custom = live
        .render(&mut engine, 1.0)
        .expect("Phase 5.1 Custom Classic+Reflections render");
    assert!(batches_custom > 0);
    let _ = engine.present();
    live.renderer.sync_pass_timings(&engine);
    assert_eq!(engine.reflection_quality(), ReflectionQuality::Medium);
    assert_eq!(engine.env_probe_resolution(), 64);
    assert_eq!(
        live.renderer
            .last_pass_timings
            .iter()
            .filter(|p| p.label == "EnvProbe")
            .count(),
        1
    );

    // 3. Switch live to ReflectionQuality::Off -> EnvProbe disappears and resolution == 0.
    live.execute_ui_actions(vec![UiAction::SetOpenKorGraphics {
        preset: openkor_ui::GraphicsPreset::Classic,
        msaa_samples: 1,
        render_scale: 1.0,
        auto_render_scale: false,
        no_lod: false,
        draw_distance_scale: 1.0,
        clustered_lighting: false,
        shadows: openkor_ui::ShadowQuality::Off,
        reflections: openkor_ui::ReflectionQuality::Off,
        bloom: false,
        ao: false,
        fxaa: false,
        atmospheric_fog: false,
        tire_smoke: false,
    }]);
    live.step_one_fixed_frame();
    headless.step_one_fixed_frame();
    let batches_off = live.render(&mut engine, 1.0).expect("Phase 5.1 Off render");
    assert!(batches_off > 0);
    let _ = engine.present();
    live.renderer.sync_pass_timings(&engine);
    assert_eq!(engine.reflection_quality(), ReflectionQuality::Off);
    assert_eq!(engine.env_probe_resolution(), 0);
    assert!(
        !live
            .renderer
            .last_pass_timings
            .iter()
            .any(|p| p.label == "EnvProbe"),
        "ReflectionQuality::Off must not emit EnvProbe timings, got {:?}",
        live.renderer.last_pass_timings
    );
    assert_eq!(
        live.host.oracle_frame_snapshot(0, false),
        headless.host.oracle_frame_snapshot(0, false)
    );
}

#[test]
fn phase5_desktop_prepass_ssr_timings_debug_views_and_oracle_invariance() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use openkor_render::{ReflectionQuality, RenderConfig};
    use openkor_vfs::HostFs;

    let Some(dir) = std::env::var_os("OPENKOR_GAME_DIR").map(std::path::PathBuf::from) else {
        return;
    };
    let Ok(mut engine) = RenderEngine::new_offscreen(RenderConfig {
        width: 1280,
        height: 720,
        msaa_samples: 4,
        ..RenderConfig::default()
    }) else {
        return;
    };
    let eff_msaa = engine.msaa_samples();
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        Arc::clone(&vfs),
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            reflections_override: Some(openkor_ui::ReflectionQuality::High),
            ..LiveGameConfig::default()
        },
    )
    .expect("live session with --reflections high");
    let mut headless = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("headless session");

    // 0. Dry High frame (`wetness = 0.0`, `debug = Off`): stays in unbroken MSAA ScenePass
    //    without SSR/PostSsr1x/Cab3D while retaining allocated SSR targets and Oracle invariance.
    live.step_one_fixed_frame();
    headless.step_one_fixed_frame();
    let batches_dry = live
        .render(&mut engine, 1.0)
        .expect("Phase 5.2 Desktop High dry unbroken-MSAA render");
    assert!(batches_dry > 0);
    let _ = engine.present();
    live.renderer.sync_pass_timings(&engine);
    assert!(engine.desktop_ssr_active());
    assert!(engine.has_ssr_targets());
    assert!(!engine.effective_ssr_frame_active());
    let dry_labels: Vec<&str> = live
        .renderer
        .last_pass_timings
        .iter()
        .map(|p| p.label.as_str())
        .collect();
    assert!(
        !dry_labels
            .iter()
            .any(|l| matches!(*l, "SSR" | "PostSsr1x" | "Cab3D")),
        "dry High frame must stay in unbroken MSAA ScenePass without SSR/PostSsr1x/Cab3D: {dry_labels:?}"
    );
    assert_eq!(
        live.host.oracle_frame_snapshot(0, false),
        headless.host.oracle_frame_snapshot(0, false),
        "Phase 5.2 dry High unbroken-MSAA frame must remain 100% Oracle bit-exact"
    );

    // Enable rain identically on both sessions so wet-road SSR executes with Oracle invariance.
    live.execute_ui_actions(vec![UiAction::DevSetWeatherIntensity {
        level: 1.0,
        zone: 0,
    }]);
    headless.execute_ui_actions(vec![UiAction::DevSetWeatherIntensity {
        level: 1.0,
        zone: 0,
    }]);

    // 1. Rainy High (Half-Res 640x360 SSR) across Off, Normals, SSRConfidence debug views with cab + mirrors.
    for (step, dbg_view) in [
        openkor_ui::RenderDebugView::Off,
        openkor_ui::RenderDebugView::Normals,
        openkor_ui::RenderDebugView::SSRConfidence,
    ]
    .into_iter()
    .enumerate()
    {
        live.execute_ui_actions(vec![UiAction::SetRenderDebugView(dbg_view)]);
        live.step_one_fixed_frame();
        headless.step_one_fixed_frame();
        let batches = live
            .render(&mut engine, 1.0)
            .expect("Phase 5.2 Desktop High SSR render");
        assert!(batches > 0);
        let _ = engine.present();
        live.renderer.sync_pass_timings(&engine);

        assert!(engine.desktop_ssr_active());
        assert!(engine.has_ssr_targets());
        assert_eq!(engine.ssr_size(), Some((640, 360)));
        assert_eq!(engine.env_probe_resolution(), 128);
        assert_eq!(
            engine.last_flush_stats().msaa_seed_blits,
            0,
            "Desktop SSR frame {step} must incur zero MSAA seed blits"
        );

        let labels: Vec<&str> = live
            .renderer
            .last_pass_timings
            .iter()
            .map(|p| p.label.as_str())
            .collect();
        assert!(
            labels.contains(&"Prepass") && labels.contains(&"SSR") && labels.contains(&"PostSsr1x"),
            "frame {step}: expected Prepass/SSR/PostSsr1x timings, got {labels:?}"
        );
        assert_eq!(
            labels.iter().filter(|&&l| l == "SSR").count(),
            1,
            "SSR + SSRComposite must aggregate into one row: {labels:?}"
        );
        if eff_msaa > 1 {
            assert!(
                labels.contains(&"DepthResolve") && labels.contains(&"Cab3D"),
                "frame {step} (msaa={eff_msaa}): expected DepthResolve + Cab3D timings, got {labels:?}"
            );
        }
        let exp_dbg = match dbg_view {
            openkor_ui::RenderDebugView::Normals => openkor_render::RenderDebugView::Normals,
            openkor_ui::RenderDebugView::SSRConfidence => {
                openkor_render::RenderDebugView::SSRConfidence
            }
            openkor_ui::RenderDebugView::AmbientOcclusion => {
                openkor_render::RenderDebugView::AmbientOcclusion
            }
            _ => openkor_render::RenderDebugView::Off,
        };
        assert_eq!(engine.render_debug_view(), exp_dbg);
        assert_eq!(
            live.host.oracle_frame_snapshot(0, false),
            headless.host.oracle_frame_snapshot(0, false),
            "Phase 5.2 Desktop High SSR must remain 100% Oracle bit-exact on frame {step}"
        );
    }

    // 2. Switch to Ultra (Full-Res 1280x720 SSR) + Classic lighting (`clustered_lighting = false`).
    live.execute_ui_actions(vec![
        UiAction::SetOpenKorGraphics {
            preset: openkor_ui::GraphicsPreset::Custom,
            msaa_samples: eff_msaa,
            render_scale: 1.0,
            auto_render_scale: false,
            no_lod: false,
            draw_distance_scale: 1.0,
            clustered_lighting: false,
            shadows: openkor_ui::ShadowQuality::Off,
            reflections: openkor_ui::ReflectionQuality::Ultra,
            bloom: false,
            ao: false,
            fxaa: false,
            atmospheric_fog: false,
            tire_smoke: false,
        },
        UiAction::SetRenderDebugView(openkor_ui::RenderDebugView::Off),
    ]);
    live.step_one_fixed_frame();
    headless.step_one_fixed_frame();
    let batches_ultra = live
        .render(&mut engine, 1.0)
        .expect("Phase 5.2 Desktop Ultra Classic+SSR render");
    assert!(batches_ultra > 0);
    let _ = engine.present();
    live.renderer.sync_pass_timings(&engine);
    assert_eq!(engine.reflection_quality(), ReflectionQuality::Ultra);
    assert_eq!(engine.ssr_size(), Some((1280, 720)));
    assert_eq!(engine.env_probe_resolution(), 128);
    assert_eq!(engine.last_flush_stats().msaa_seed_blits, 0);
    assert!(
        live.renderer
            .last_pass_timings
            .iter()
            .any(|p| p.label == "SSR")
    );
    assert_eq!(
        live.host.oracle_frame_snapshot(0, false),
        headless.host.oracle_frame_snapshot(0, false),
    );

    // 3. Switch to Medium -> SSR targets freed, single-pass TBDR restored, EnvProbe stays 64x64.
    live.execute_ui_actions(vec![UiAction::SetOpenKorGraphics {
        preset: openkor_ui::GraphicsPreset::Medium,
        msaa_samples: eff_msaa,
        render_scale: 1.0,
        auto_render_scale: false,
        no_lod: false,
        draw_distance_scale: 1.0,
        clustered_lighting: true,
        shadows: openkor_ui::ShadowQuality::Medium,
        reflections: openkor_ui::ReflectionQuality::Medium,
        bloom: false,
        ao: false,
        fxaa: false,
        atmospheric_fog: false,
        tire_smoke: false,
    }]);
    live.step_one_fixed_frame();
    headless.step_one_fixed_frame();
    let batches_med = live
        .render(&mut engine, 1.0)
        .expect("Phase 5.2 Medium TBDR fallback render");
    assert!(batches_med > 0);
    let _ = engine.present();
    live.renderer.sync_pass_timings(&engine);
    assert!(!engine.desktop_ssr_active());
    assert!(!engine.has_ssr_targets());
    assert_eq!(engine.env_probe_resolution(), 64);
    assert_eq!(engine.last_flush_stats().msaa_seed_blits, 0);
    assert!(
        !live.renderer.last_pass_timings.iter().any(|p| matches!(
            p.label.as_str(),
            "Prepass" | "DepthResolve" | "SSR" | "Cab3D"
        )),
        "Medium must drop all Prepass/SSR/Cab3D passes, got {:?}",
        live.renderer.last_pass_timings
    );
    assert_eq!(
        live.host.oracle_frame_snapshot(0, false),
        headless.host.oracle_frame_snapshot(0, false),
    );

    // 4. Switch to Classic / Off -> all reflection + SSR targets freed cleanly.
    live.execute_ui_actions(vec![UiAction::SetOpenKorGraphics {
        preset: openkor_ui::GraphicsPreset::Classic,
        msaa_samples: 1,
        render_scale: 1.0,
        auto_render_scale: false,
        no_lod: false,
        draw_distance_scale: 1.0,
        clustered_lighting: false,
        shadows: openkor_ui::ShadowQuality::Off,
        reflections: openkor_ui::ReflectionQuality::Off,
        bloom: false,
        ao: false,
        fxaa: false,
        atmospheric_fog: false,
        tire_smoke: false,
    }]);
    live.step_one_fixed_frame();
    headless.step_one_fixed_frame();
    let batches_off = live
        .render(&mut engine, 1.0)
        .expect("Phase 5.2 Classic Off render");
    assert!(batches_off > 0);
    let _ = engine.present();
    live.renderer.sync_pass_timings(&engine);
    assert!(!engine.has_ssr_targets());
    assert_eq!(engine.env_probe_resolution(), 0);
    assert_eq!(
        live.host.oracle_frame_snapshot(0, false),
        headless.host.oracle_frame_snapshot(0, false),
    );

    // 5. Verify real retail wet roads (`mat_road*` + `mat_refl_road` stage-1 reflection) actually
    //    enter Pass 3 Prepass & Pass 6 SSR in rain and produce direct on-screen SSR hits on trucks
    //    and buildings (regression test against `alpha_blend_enable = true` routing roads to Pass 7).
    live.host.world.core.player_view.camera_mode_1400 = 1;
    live.execute_ui_actions(vec![
        UiAction::SetOpenKorGraphics {
            preset: openkor_ui::GraphicsPreset::Ultra,
            msaa_samples: eff_msaa,
            render_scale: 1.0,
            auto_render_scale: false,
            no_lod: false,
            draw_distance_scale: 1.0,
            clustered_lighting: true,
            shadows: openkor_ui::ShadowQuality::High,
            reflections: openkor_ui::ReflectionQuality::Ultra,
            bloom: false,
            ao: false,
            fxaa: false,
            atmospheric_fog: false,
            tire_smoke: false,
        },
        UiAction::DevSetWeatherIntensity {
            level: 1.0,
            zone: 0,
        },
        UiAction::SetRenderDebugView(openkor_ui::RenderDebugView::SSRConfidence),
    ]);
    for _ in 0..3 {
        live.step_one_fixed_frame();
    }
    live.render(&mut engine, 1.0)
        .expect("Phase 5.2 retail rain SSRConfidence render");
    let _ = engine.present();
    let mut conf_rgba = vec![0u8; 1280 * 720 * 4];
    engine
        .readback(
            openkor_render::ReadbackSource::Scene,
            None,
            &mut conf_rgba,
            1280,
            720,
            1280 * 4,
            openkor_render::ReadbackFormat::Rgba8,
        )
        .expect("readback SSRConfidence");
    let mut ssr_hit_pixels = 0usize;
    let mut ssr_wet_pixels = 0usize;
    for y in 360..710 {
        for x in 0..1280 {
            let i = (y * 1280 + x) * 4;
            let (r, g, b) = (conf_rgba[i], conf_rgba[i + 1], conf_rgba[i + 2]);
            if (r > 150 && g > 120) || (g > 130 && b < 160) {
                ssr_hit_pixels += 1;
                ssr_wet_pixels += 1;
            } else if b > 140 && r < 90 {
                ssr_wet_pixels += 1;
            }
        }
    }
    assert!(
        ssr_wet_pixels > 50_000 && ssr_hit_pixels > 2_000,
        "Retail rain roads must enter Prepass & produce real on-screen SSR hits (wet={ssr_wet_pixels}, hits={ssr_hit_pixels})"
    );
}

#[test]
fn phase6_live_postprocess_bloom_gtao_fxaa_cli_and_oracle_invariance() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use openkor_render::RenderConfig;
    use openkor_vfs::HostFs;

    let Some(dir) = std::env::var_os("OPENKOR_GAME_DIR").map(std::path::PathBuf::from) else {
        return;
    };
    let mut engine = match RenderEngine::new_offscreen(RenderConfig {
        width: 1280,
        height: 720,
        force_fallback_adapter: false,
        vsync: false,
        msaa_samples: 1,
        render_scale: 1.0,
        auto_render_scale: false,
    }) {
        Ok(e) => e,
        Err(_) => return,
    };

    // Boot with CLI overrides `--bloom on --ao on --fxaa on --reflections medium` (standalone GTAO without SSR, 1x MSAA -> FXAA active!).
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        Arc::clone(&vfs),
        LiveGameConfig {
            silent_audio: true,
            enable_movies: false,
            msaa_samples_override: Some(1),
            reflections_override: Some(openkor_ui::ReflectionQuality::Medium),
            bloom_override: Some(true),
            ao_override: Some(true),
            fxaa_override: Some(true),
            ..LiveGameConfig::default()
        },
    )
    .expect("open Phase 6.1 live session");
    let mut headless = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            silent_audio: true,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("open headless baseline session");

    // 1. Standalone Desktop GTAO (`reflections = Medium`, `ao = on`) + Bloom + 1x FXAA!
    live.step_one_fixed_frame();
    headless.step_one_fixed_frame();
    let batches1 = live
        .render(&mut engine, 1.0)
        .expect("Phase 6.1 standalone AO + Bloom + FXAA render");
    assert!(batches1 > 0);
    let _ = engine.present();
    live.renderer.sync_pass_timings(&engine);
    assert!(engine.bloom_enabled() && engine.has_bloom_targets());
    assert!(engine.fxaa_enabled() && engine.fxaa_active() && engine.has_fxaa_target());
    assert!(!engine.desktop_ssr_active() && !engine.has_ssr_targets());
    if !cfg!(target_os = "android") {
        assert!(engine.desktop_ao_active() && engine.desktop_prepass_active());
        assert!(engine.has_prepass_targets() && engine.has_ao_targets());
    }
    let labels1: Vec<&str> = live
        .renderer
        .last_pass_timings
        .iter()
        .map(|p| p.label.as_str())
        .collect();
    assert!(
        labels1.contains(&"Bloom") && labels1.contains(&"FXAA"),
        "expected Bloom & FXAA pass timings at 1x MSAA, got {labels1:?}"
    );
    if !cfg!(target_os = "android") {
        assert!(
            labels1.contains(&"Prepass") && labels1.contains(&"GTAO") && !labels1.contains(&"SSR"),
            "standalone AO at Medium reflections must run Prepass+GTAO without SSR, got {labels1:?}"
        );
    }
    assert_eq!(
        live.host.oracle_frame_snapshot(0, false),
        headless.host.oracle_frame_snapshot(0, false),
        "Phase 6.1 standalone AO + Bloom + FXAA must remain 100% Oracle bit-exact"
    );

    // 2. AmbientOcclusion F11 debug view: suppresses Bloom & FXAA while keeping GTAO active.
    live.execute_ui_actions(vec![UiAction::SetRenderDebugView(
        openkor_ui::RenderDebugView::AmbientOcclusion,
    )]);
    live.step_one_fixed_frame();
    headless.step_one_fixed_frame();
    live.render(&mut engine, 1.0)
        .expect("Phase 6.1 AmbientOcclusion debug render");
    let _ = engine.present();
    live.renderer.sync_pass_timings(&engine);
    assert_eq!(
        engine.render_debug_view(),
        openkor_render::RenderDebugView::AmbientOcclusion
    );
    let labels_dbg: Vec<&str> = live
        .renderer
        .last_pass_timings
        .iter()
        .map(|p| p.label.as_str())
        .collect();
    assert!(
        !labels_dbg.contains(&"Bloom") && !labels_dbg.contains(&"FXAA"),
        "AmbientOcclusion debug view must suppress Bloom and FXAA, got {labels_dbg:?}"
    );
    assert_eq!(
        live.host.oracle_frame_snapshot(0, false),
        headless.host.oracle_frame_snapshot(0, false),
    );

    // 3. Switch to Classic preset: disables Bloom/AO/FXAA and frees all post-process & Prepass targets cleanly.
    live.execute_ui_actions(vec![
        UiAction::SetRenderDebugView(openkor_ui::RenderDebugView::Off),
        UiAction::SetOpenKorGraphics {
            preset: openkor_ui::GraphicsPreset::Classic,
            msaa_samples: 1,
            render_scale: 1.0,
            auto_render_scale: false,
            no_lod: false,
            draw_distance_scale: 1.0,
            clustered_lighting: false,
            shadows: openkor_ui::ShadowQuality::Off,
            reflections: openkor_ui::ReflectionQuality::Off,
            bloom: false,
            ao: false,
            fxaa: false,
            atmospheric_fog: false,
            tire_smoke: false,
        },
    ]);
    live.step_one_fixed_frame();
    headless.step_one_fixed_frame();
    live.render(&mut engine, 1.0)
        .expect("Phase 6.1 Classic teardown render");
    let _ = engine.present();
    live.renderer.sync_pass_timings(&engine);
    assert!(!engine.bloom_enabled() && !engine.has_bloom_targets());
    assert!(!engine.ao_enabled() && !engine.has_ao_targets());
    assert!(!engine.fxaa_enabled() && !engine.has_fxaa_target());
    assert!(!engine.has_prepass_targets() && !engine.has_ssr_targets());
    assert_eq!(
        live.host.oracle_frame_snapshot(0, false),
        headless.host.oracle_frame_snapshot(0, false),
    );
}

#[test]
fn unified_zoom_clamps_persists_openkor_ini_widens_side_mirrors_and_preserves_truck_ini() {
    use openkor_vfs::MemoryVfs;

    let vfs = Arc::new(MemoryVfs::new());
    let host = NativeWorldHost::new(Arc::clone(&vfs) as Arc<dyn Vfs>);
    let ui = UiController::new(false, "Driver.pl1");
    let mut live = test_live_session(host, ui, LiveGameConfig::default(), true);
    live.host.world.core.player_view.camera_mode_1400 = 0;

    // 1. Enable unified_zoom via UiAction::SetOpenKorDisplayHudPolish.
    live.execute_ui_actions(vec![UiAction::SetOpenKorDisplayHudPolish {
        unified_zoom: true,
        zoom_xpyramid_centi: 110,
        map_line_width_pct: 150,
        map_icon_scale_pct: 125,
    }]);
    assert!(live.renderer.unified_zoom);
    assert!((live.renderer.zoom_xpyramid - 1.10).abs() < 1e-4);
    let snap = live.build_hud_snapshot();
    assert_eq!(snap.map_line_width_pct, 150);
    assert_eq!(snap.map_icon_scale_pct, 125);

    // 2. Hold Home (action 24) in cab view: accumulates continuous f32 down to 1.00 (below retail 1.2)
    //    without stalling on u32 centi rounding and without touching TRUCK.INI.
    let vk_home = live
        .host
        .env
        .input
        .resolve_vk_for_action(24)
        .expect("Home binding");
    let vk_end = live
        .host
        .env
        .input
        .resolve_vk_for_action(25)
        .expect("End binding");
    live.host.env.input.set_key(usize::from(vk_home), true);
    for _ in 0..40 {
        live.step_one_fixed_frame();
    }
    live.host.env.input.set_key(usize::from(vk_home), false);
    assert!(
        (live.renderer.zoom_xpyramid - 1.00).abs() < 1e-4,
        "unified zoom must clamp smoothly to 1.00, got {}",
        live.renderer.zoom_xpyramid
    );
    assert_eq!(live.ui.options.openkor.zoom_xpyramid_centi, 100);
    assert!(live.openkor_zoom_dirty);
    assert!(!live.cab_fov_dirty);

    // 3. Flush dirty zoom -> persists openkor.ini (`zoom_xpyramid=1.00`), never writes TRUCK.INI.
    live.flush_cab_fov_if_dirty();
    assert!(!live.openkor_zoom_dirty);
    assert!(vfs.stat("TRUCK.INI").is_err());
    let ini_bytes = vfs
        .read(openkor_ui::OPENKOR_INI_PATH)
        .expect("openkor.ini persisted");
    let parsed = openkor_ui::OpenKorSettings::parse_openkor_ini(&ini_bytes);
    assert!(parsed.unified_zoom);
    assert_eq!(parsed.zoom_xpyramid_centi, 100);
    assert_eq!(parsed.map_line_width_pct, 150);
    assert_eq!(parsed.map_icon_scale_pct, 125);

    // 4. Hold End (action 25) -> climbs continuously above retail 2.0 up to 2.40.
    live.renderer.zoom_xpyramid = 2.30;
    live.host.env.input.set_key(usize::from(vk_end), true);
    for _ in 0..40 {
        live.step_one_fixed_frame();
    }
    live.host.env.input.set_key(usize::from(vk_end), false);
    assert!(
        (live.renderer.zoom_xpyramid - 2.40).abs() < 1e-4,
        "unified zoom must reach 2.40, got {}",
        live.renderer.zoom_xpyramid
    );
    assert_eq!(live.ui.options.openkor.zoom_xpyramid_centi, 240);

    // 5. Side mirror rects scale monotonically across widened `1.00..=2.40` range
    //    (smaller xpyr = zoomed-in telephoto -> larger mirror; larger xpyr = wide FOV -> smaller mirror).
    let (r_tele, _, _, _) =
        retail_side_mirror_rects(1280, 720, 260.0, 360.0, true, 1.0, 0.0).expect("xpyr=1.0");
    let (r_mid, _, _, _) =
        retail_side_mirror_rects(1280, 720, 260.0, 360.0, true, 1.6, 0.0).expect("xpyr=1.6");
    let (r_wide, _, _, _) =
        retail_side_mirror_rects(1280, 720, 260.0, 360.0, true, 2.4, 0.0).expect("xpyr=2.4");
    assert!(
        r_tele.h > r_mid.h && r_mid.h > r_wide.h,
        "side mirror bezel must scale smoothly across 1.0..=2.4: tele={} mid={} wide={}",
        r_tele.h,
        r_mid.h,
        r_wide.h
    );
}

#[test]
fn particle_interp_blends_monotonically_and_snaps_on_spawn_and_clear() {
    use openkor_vfs::MemoryVfs;
    use openkor_world::native_host::{DebrisBurstVisualEvent, WheelSprayVisualEvent};

    let mut r = LiveWorldRenderer::new(false);
    let p0 = Vec3::new(10.0, 20.0, 1.0);
    r.push_vehicle_particle(VehicleParticle {
        kind: VehicleParticleKind::ExhaustSmoke,
        pos: p0,
        prev_pos: p0,
        vel: Vec3::new(6.0, 0.0, 1.2),
        age: 0.0,
        prev_age: 0.0,
        ttl: 1.5,
        size0: 0.5,
        size1: 3.0,
        alpha0: 0.9,
        alpha1: 0.1,
        drag: 0.0,
        swirl_rad: 0.2,
        prev_swirl_rad: 0.2,
        swirl_speed: 3.0,
        tint: [1.0, 1.0, 1.0],
        variant: 0,
    });
    r.push_wheel_spray(WheelSprayVisualEvent {
        pos: Vec3::new(5.0, 5.0, 1.0),
        dir: Vec3::new(0.0, 1.0, 0.8),
        span: 14.0,
        alt: false,
    });
    r.push_debris_burst(DebrisBurstVisualEvent {
        pos: Vec3::new(2.0, 3.0, 1.5),
        normal: Vec3::new(0.0, 0.0, 1.0),
        vel: Vec3::new(4.0, 0.0, 2.0),
        size: 0.3,
        count: 2,
        speed: 3.0,
        kind: 0,
    });

    // Freshly spawned particles snap (`prev == curr`) -> zero backward jump at alpha = 0.0.
    assert_eq!(r.vehicle_particles[0].prev_pos, r.vehicle_particles[0].pos);
    assert_eq!(r.spray_drops[0].prev_pos, r.spray_drops[0].pos);
    assert_eq!(r.debris_chunks[0].prev_pos, r.debris_chunks[0].pos);
    assert_eq!(
        r.debris_chunks[0].prev_spin_angle,
        r.debris_chunks[0].spin_angle
    );

    // Step one 60 Hz tick: `prev_*` captures start-of-tick and `curr_*` advances monotonically.
    let host = NativeWorldHost::new(Arc::new(MemoryVfs::new()));
    let dt = 1.0 / 60.0;
    r.step_vehicle_particles(&host, dt, Vec3::ZERO);
    r.step_bullet_fx(1.0, dt);

    let vp = r.vehicle_particles[0];
    let lerp_v = |a: Vec3, b: Vec3, t: f32| a + (b - a) * t;
    let lerp_f = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let x0 = lerp_v(vp.prev_pos, vp.pos, 0.0).x;
    let x5 = lerp_v(vp.prev_pos, vp.pos, 0.5).x;
    let x1 = lerp_v(vp.prev_pos, vp.pos, 1.0).x;
    assert!(
        x0 < x5 && x5 < x1,
        "vehicle particle X must advance monotonically: {x0} {x5} {x1}"
    );
    assert!(
        lerp_f(vp.prev_age, vp.age, 0.0) < lerp_f(vp.prev_age, vp.age, 0.5)
            && lerp_f(vp.prev_age, vp.age, 0.5) < lerp_f(vp.prev_age, vp.age, 1.0)
    );
    assert!(
        lerp_f(vp.prev_swirl_rad, vp.swirl_rad, 0.0) < lerp_f(vp.prev_swirl_rad, vp.swirl_rad, 0.5)
            && lerp_f(vp.prev_swirl_rad, vp.swirl_rad, 0.5)
                < lerp_f(vp.prev_swirl_rad, vp.swirl_rad, 1.0)
    );

    let sp = r.spray_drops[0];
    assert_ne!(sp.prev_pos, sp.pos);
    let db = r.debris_chunks[0];
    assert_ne!(db.prev_pos, db.pos);
    assert_ne!(db.prev_spin_angle, db.spin_angle);

    // `clear_interp_poses()` snaps all 3 pools cleanly (`prev == curr`).
    r.clear_interp_poses();
    assert_eq!(r.vehicle_particles[0].prev_pos, r.vehicle_particles[0].pos);
    assert_eq!(r.vehicle_particles[0].prev_age, r.vehicle_particles[0].age);
    assert_eq!(
        r.vehicle_particles[0].prev_swirl_rad,
        r.vehicle_particles[0].swirl_rad
    );
    assert_eq!(r.spray_drops[0].prev_pos, r.spray_drops[0].pos);
    assert_eq!(r.debris_chunks[0].prev_pos, r.debris_chunks[0].pos);
    assert_eq!(
        r.debris_chunks[0].prev_spin_angle,
        r.debris_chunks[0].spin_angle
    );
}

#[test]
fn tire_smoke_emits_only_on_dry_asphalt_slip_when_enabled() {
    use openkor_vfs::HostFs;

    let Some(dir) = std::env::var_os("OPENKOR_GAME_DIR").map(std::path::PathBuf::from) else {
        return;
    };
    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("open retail session for tire smoke test");
    live.step_one_fixed_frame();

    let pcar = live
        .host
        .world
        .core
        .player_view
        .validated_player_car(&live.host.world.core.vehicles)
        .expect("player car");
    let cam_pos = live
        .host
        .world
        .core
        .vehicles
        .get(pcar)
        .map_or(Vec3::ZERO, |v| {
            live.host
                .world
                .core
                .fleet
                .get(v.body)
                .map_or(Vec3::ZERO, |b| {
                    let m = &b.item.saved_mat_3336.m;
                    Vec3::new(m[9], m[10], m[11])
                })
        });

    // Helper: set dry-asphalt slip state on player vehicle and step 3 ticks.
    let run_case = |live: &mut LiveGameSession,
                    enabled: bool,
                    quality: i16,
                    wetness: f32,
                    skid_surf: f32,
                    skid_slip: f32|
     -> usize {
        live.renderer.vehicle_particles.clear();
        live.renderer.tire_smoke_enabled = enabled;
        live.renderer.quality_level = quality;
        live.renderer.surface_wetness.wetness = wetness;
        if let Some(v) = live.host.world.core.vehicles.get_mut(pcar) {
            v.skid_21032 = skid_surf;
            v.skid_21036 = skid_slip;
        }
        for _ in 0..3 {
            live.renderer
                .step_vehicle_particles(&live.host, 1.0 / 60.0, cam_pos);
        }
        live.renderer
            .vehicle_particles
            .iter()
            .filter(|p| p.kind == VehicleParticleKind::BrakeSmoke)
            .count()
    };

    assert_eq!(
        run_case(&mut live, false, 100, 0.0, 1.0, 0.85),
        0,
        "off when disabled"
    );
    assert_eq!(
        run_case(&mut live, true, 100, 0.65, 1.0, 0.85),
        0,
        "suppressed on wet road"
    );
    assert_eq!(
        run_case(&mut live, true, 100, 0.0, 2.0, 0.85),
        0,
        "suppressed on dirt"
    );
    assert_eq!(
        run_case(&mut live, true, 100, 0.0, 1.0, 0.20),
        0,
        "suppressed below slip threshold"
    );
    assert_eq!(
        run_case(&mut live, true, 0, 0.0, 1.0, 0.85),
        0,
        "suppressed when vapor_smoke quality is off"
    );
    let emitted = run_case(&mut live, true, 100, 0.0, 1.0, 0.85);
    assert!(
        emitted > 0 && emitted <= 16,
        "dry asphalt slip with tire_smoke enabled must emit bounded BrakeSmoke puffs, got {emitted}"
    );
}

#[test]
fn windscreen_teardrop_beads_shade_height_gradient_and_clear_under_wipers() {
    let mut ws = WindscreenRainState::new();
    ws.mark_droplet(64, 64, true);
    ws.rebuild_rgba_from_alpha();

    let px = |ws: &WindscreenRainState, x: usize, y: usize| -> [u8; 4] {
        let off = (y * WindscreenRainState::SURF_SIZE + x) * 4;
        let b = ws.rgba_buf();
        [b[off], b[off + 1], b[off + 2], b[off + 3]]
    };

    // Dry background has alpha = 0 and neutral RGB [186, 190, 194].
    assert_eq!(px(&ws, 10, 10), [186, 190, 194, 0]);

    // Upper-left edge (63, 64) / (64, 63) has bright specular meniscus catchlight (> neutral 190).
    let ul = px(&ws, 63, 64);
    assert!(
        ul[3] > 0 && ul[0] > 195 && ul[2] > 205,
        "upper-left meniscus must brighten: {ul:?}"
    );

    // Lower-right edge (65, 65) / tail (64, 66) has refractive shadow rim (< neutral 186).
    let lr = px(&ws, 65, 65);
    assert!(
        lr[3] > 0 && lr[0] < 182,
        "lower-right rim must darken: {lr:?}"
    );

    // Wiper sweep clears the full 3×4 bead cleanly back to alpha = 0.
    ws.clear_blade_line(58, 63, 70, 63);
    ws.clear_blade_line(58, 65, 70, 65);
    ws.rebuild_rgba_from_alpha();
    assert_eq!(ws.wet_pixel_count(), 0);
    assert_eq!(px(&ws, 64, 64)[3], 0);
}

#[test]
fn phase6_2_live_atmosphere_interp_zoom_and_oracle_parity() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use openkor_render::RenderConfig;
    use openkor_vfs::HostFs;

    let Some(dir) = std::env::var_os("OPENKOR_GAME_DIR").map(std::path::PathBuf::from) else {
        return;
    };
    let mut engine = match RenderEngine::new_offscreen(RenderConfig {
        width: 1280,
        height: 720,
        force_fallback_adapter: false,
        vsync: false,
        msaa_samples: 1,
        render_scale: 1.0,
        auto_render_scale: false,
    }) {
        Ok(e) => e,
        Err(_) => return,
    };

    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        Arc::clone(&vfs),
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("open Phase 6.2 live session");
    let mut headless = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("open Phase 6.2 headless session");

    // 1. Enable full Phase 6.2 presentation stack + unified zoom + custom map scale on live only.
    live.execute_ui_actions(vec![
        UiAction::SetOpenKorGraphics {
            preset: openkor_ui::GraphicsPreset::High,
            msaa_samples: 1,
            render_scale: 1.0,
            auto_render_scale: false,
            no_lod: false,
            draw_distance_scale: 1.5,
            clustered_lighting: true,
            shadows: openkor_ui::ShadowQuality::High,
            reflections: openkor_ui::ReflectionQuality::High,
            bloom: true,
            ao: !cfg!(target_os = "android"),
            fxaa: true,
            atmospheric_fog: true,
            tire_smoke: true,
        },
        UiAction::SetOpenKorDisplayHudPolish {
            unified_zoom: true,
            zoom_xpyramid_centi: 125,
            map_line_width_pct: 150,
            map_icon_scale_pct: 125,
        },
    ]);
    assert!(live.renderer.atmospheric_fog_enabled);
    assert!(live.renderer.tire_smoke_enabled);
    assert!(live.renderer.unified_zoom);
    let snap = live.build_hud_snapshot();
    assert_eq!(snap.map_line_width_pct, 150);
    assert_eq!(snap.map_icon_scale_pct, 125);

    // 2. Rainy night across cab (mode 0) and chase (mode 1) views + sub-tick interpolation (0.0, 0.5, 1.0).
    live.host.world.core.weather.dev_set_hour(23.0);
    headless.host.world.core.weather.dev_set_hour(23.0);
    live.execute_ui_actions(vec![UiAction::DevSetWeatherIntensity {
        level: 1.0,
        zone: 0,
    }]);
    headless.execute_ui_actions(vec![UiAction::DevSetWeatherIntensity {
        level: 1.0,
        zone: 0,
    }]);

    for step in 0..4 {
        let mode = if step < 2 { 0 } else { 1 };
        live.host.world.core.player_view.camera_mode_1400 = mode;
        headless.host.world.core.player_view.camera_mode_1400 = mode;
        live.step_one_fixed_frame();
        headless.step_one_fixed_frame();
        for &alpha in &[0.0_f32, 0.5, 1.0] {
            let batches = live
                .render(&mut engine, alpha)
                .expect("Phase 6.2 rainy night sub-tick render");
            assert!(batches > 0);
            let _ = engine.present();
        }
        assert!(engine.atmospheric_fog_enabled());
        assert_eq!(
            live.host.oracle_frame_snapshot(0, false),
            headless.host.oracle_frame_snapshot(0, false),
            "Phase 6.2 atmosphere/zoom/interp/windscreen must stay Oracle bit-exact on step {step}"
        );
    }

    // 2b. Tunnel/canopy trigger (`roof_cover_active = true`) suppresses outdoor streetlamp mist cones
    //     cleanly while keeping Oracle state identical to headless.
    live.host.env.roof_cover_active = true;
    headless.host.env.roof_cover_active = true;
    live.step_one_fixed_frame();
    headless.step_one_fixed_frame();
    let batches_roof = live
        .render(&mut engine, 1.0)
        .expect("Phase 6.2 under-roof rainy night render");
    assert!(batches_roof > 0);
    let _ = engine.present();
    assert_eq!(
        live.host.oracle_frame_snapshot(0, false),
        headless.host.oracle_frame_snapshot(0, false),
        "under-roof rainy night render must remain Oracle bit-exact"
    );
    live.host.env.roof_cover_active = false;
    headless.host.env.roof_cover_active = false;

    // 3. Toggling atmospheric_fog OFF invalidates EnvProbe cache & SSR history while keeping reflections active.
    live.execute_ui_actions(vec![UiAction::SetOpenKorGraphics {
        preset: openkor_ui::GraphicsPreset::Custom,
        msaa_samples: 1,
        render_scale: 1.0,
        auto_render_scale: false,
        no_lod: false,
        draw_distance_scale: 1.5,
        clustered_lighting: true,
        shadows: openkor_ui::ShadowQuality::High,
        reflections: openkor_ui::ReflectionQuality::High,
        bloom: true,
        ao: !cfg!(target_os = "android"),
        fxaa: true,
        atmospheric_fog: false,
        tire_smoke: true,
    }]);
    live.step_one_fixed_frame();
    headless.step_one_fixed_frame();
    let batches_fog_off = live
        .render(&mut engine, 1.0)
        .expect("Phase 6.2 fog-off env probe invalidation render");
    assert!(batches_fog_off > 0);
    let _ = engine.present();
    assert!(!engine.atmospheric_fog_enabled());
    assert_eq!(
        live.host.oracle_frame_snapshot(0, false),
        headless.host.oracle_frame_snapshot(0, false),
    );

    // 4. Switch back to Classic preset -> disables atmospheric_fog_enabled cleanly while preserving Oracle parity.
    live.execute_ui_actions(vec![UiAction::SetOpenKorGraphics {
        preset: openkor_ui::GraphicsPreset::Classic,
        msaa_samples: 1,
        render_scale: 1.0,
        auto_render_scale: false,
        no_lod: false,
        draw_distance_scale: 1.0,
        clustered_lighting: false,
        shadows: openkor_ui::ShadowQuality::Off,
        reflections: openkor_ui::ReflectionQuality::Off,
        bloom: false,
        ao: false,
        fxaa: false,
        atmospheric_fog: false,
        tire_smoke: false,
    }]);
    live.step_one_fixed_frame();
    headless.step_one_fixed_frame();
    let batches_classic = live
        .render(&mut engine, 1.0)
        .expect("Phase 6.2 Classic teardown render");
    assert!(batches_classic > 0);
    let _ = engine.present();
    assert!(!engine.atmospheric_fog_enabled());
    assert_eq!(
        live.host.oracle_frame_snapshot(0, false),
        headless.host.oracle_frame_snapshot(0, false),
        "Phase 6.2 Classic toggle must remain Oracle bit-exact"
    );
}

#[test]
fn phase7_1_hidpi_auto_scale_pass_fusion_and_oracle_parity() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let Some(dir) = std::env::var_os("OPENKOR_GAME_DIR").map(std::path::PathBuf::from) else {
        return;
    };
    let mut engine = match RenderEngine::new_offscreen(RenderConfig {
        width: 1920,
        height: 1080,
        force_fallback_adapter: false,
        vsync: false,
        msaa_samples: 4,
        render_scale: 1.0,
        auto_render_scale: true,
    }) {
        Ok(e) => e,
        Err(_) => return,
    };

    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        Arc::clone(&vfs),
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("open Phase 7.1 live session");
    let mut headless = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("open Phase 7.1 headless session");

    // 1. Apply High with Auto render scale + 4x MSAA + GTAO + SSR and verify ui_actions preserves Auto (0).
    live.execute_ui_actions(vec![UiAction::SetOpenKorGraphics {
        preset: openkor_ui::GraphicsPreset::High,
        msaa_samples: 4,
        render_scale: 1.0,
        auto_render_scale: true,
        no_lod: true,
        draw_distance_scale: 1.5,
        clustered_lighting: true,
        shadows: openkor_ui::ShadowQuality::High,
        reflections: openkor_ui::ReflectionQuality::High,
        bloom: true,
        ao: !cfg!(target_os = "android"),
        fxaa: true,
        atmospheric_fog: true,
        tire_smoke: true,
    }]);
    assert!(
        live.auto_render_scale(),
        "SetOpenKorGraphics with auto_render_scale=true must preserve RENDER_SCALE_PCT_AUTO"
    );
    assert_eq!(
        live.ui.options.openkor.render_scale_pct,
        openkor_ui::RENDER_SCALE_PCT_AUTO
    );

    // Rainy night across cab view (mode 0) and chase view (mode 1).
    live.host.world.core.weather.dev_set_hour(23.0);
    headless.host.world.core.weather.dev_set_hour(23.0);
    live.execute_ui_actions(vec![UiAction::DevSetWeatherIntensity {
        level: 1.0,
        zone: 0,
    }]);
    headless.execute_ui_actions(vec![UiAction::DevSetWeatherIntensity {
        level: 1.0,
        zone: 0,
    }]);

    live.host.world.core.player_view.camera_mode_1400 = 0;
    headless.host.world.core.player_view.camera_mode_1400 = 0;
    // Tick 0 initializes `queue_tick -> 1`; Tick 1 runs weather and populates `last_weather`.
    for _ in 0..2 {
        live.step_one_fixed_frame();
        headless.step_one_fixed_frame();
    }
    let batches_cab = live
        .render(&mut engine, 1.0)
        .expect("Phase 7.1 rainy cab render");
    assert!(batches_cab > 0);
    let _ = engine.present();
    assert!(engine.auto_render_scale());
    assert_eq!(engine.hdr_size(), (1920, 1080));
    if !cfg!(target_os = "android") {
        assert!(
            engine.last_flush_stats().fused_composite_passes > 0,
            "rainy Desktop SSR cab frame must fuse SSR/Cab composite passes into PostSsr1x (wetness={}, ssr_frame_active={}, flush_stats={:?}, frame_stats={:?}, timings={:?})",
            live.renderer.surface_wetness.wetness,
            engine.effective_ssr_frame_active(),
            engine.last_flush_stats(),
            engine.last_frame_resource_stats().frame_pass_stats,
            engine.last_pass_timings(),
        );
    }
    assert_eq!(
        live.host.oracle_frame_snapshot(0, false),
        headless.host.oracle_frame_snapshot(0, false),
    );

    // 2. Resize to Retina 3024x1964 -> Auto render scale drops HDR to 67% (2026x1316) while scene_size stays native.
    engine.resize(3024, 1964);
    assert!(engine.auto_render_scale());
    assert_eq!(engine.scene_size(), (3024, 1964));
    assert_eq!(engine.hdr_size(), (2026, 1316));
    live.host.world.core.player_view.camera_mode_1400 = 1;
    headless.host.world.core.player_view.camera_mode_1400 = 1;
    live.step_one_fixed_frame();
    headless.step_one_fixed_frame();
    let batches_retina = live
        .render(&mut engine, 1.0)
        .expect("Phase 7.1 Retina Auto chase render");
    assert!(batches_retina > 0);
    let _ = engine.present();
    assert_eq!(
        live.host.oracle_frame_snapshot(0, false),
        headless.host.oracle_frame_snapshot(0, false),
    );

    // 3. Standalone Desktop GTAO (`Medium` reflections, `ao = true`, `4x MSAA`) stays in unbroken
    //    MSAA ScenePass with zero `SsrTargets`/`cab_1x` allocation and zero MSAA seed blits.
    live.execute_ui_actions(vec![UiAction::SetOpenKorGraphics {
        preset: openkor_ui::GraphicsPreset::Custom,
        msaa_samples: 4,
        render_scale: 1.0,
        auto_render_scale: true,
        no_lod: false,
        draw_distance_scale: 1.25,
        clustered_lighting: true,
        shadows: openkor_ui::ShadowQuality::Medium,
        reflections: openkor_ui::ReflectionQuality::Medium,
        bloom: true,
        ao: !cfg!(target_os = "android"),
        fxaa: true,
        atmospheric_fog: true,
        tire_smoke: true,
    }]);
    live.host.world.core.player_view.camera_mode_1400 = 0;
    headless.host.world.core.player_view.camera_mode_1400 = 0;
    live.step_one_fixed_frame();
    headless.step_one_fixed_frame();
    let batches_gtao = live
        .render(&mut engine, 1.0)
        .expect("Phase 7.1 standalone GTAO unbroken MSAA cab render");
    assert!(batches_gtao > 0);
    let _ = engine.present();
    assert!(!engine.has_ssr_targets());
    assert_eq!(
        engine.last_flush_stats().msaa_seed_blits,
        0,
        "standalone Desktop GTAO must stay in unbroken MSAA ScenePass with zero seed blits"
    );
    if !cfg!(target_os = "android") {
        assert!(engine.has_ao_targets());
        let timings = engine.last_pass_timings();
        assert!(
            !timings
                .iter()
                .any(|t| t.label == "PostSsr1x" || t.label == "Cab3D"),
            "standalone Desktop GTAO must stay in unbroken MSAA ScenePass without PostSsr1x/Cab3D: {timings:?}"
        );
    }
    assert_eq!(
        live.host.oracle_frame_snapshot(0, false),
        headless.host.oracle_frame_snapshot(0, false),
    );

    // 4. Switch to explicit Classic (`100%`, auto=false) -> disables Auto and matches headless Oracle.
    live.execute_ui_actions(vec![UiAction::SetOpenKorGraphics {
        preset: openkor_ui::GraphicsPreset::Classic,
        msaa_samples: 1,
        render_scale: 1.0,
        auto_render_scale: false,
        no_lod: false,
        draw_distance_scale: 1.0,
        clustered_lighting: false,
        shadows: openkor_ui::ShadowQuality::Off,
        reflections: openkor_ui::ReflectionQuality::Off,
        bloom: false,
        ao: false,
        fxaa: false,
        atmospheric_fog: false,
        tire_smoke: false,
    }]);
    live.step_one_fixed_frame();
    headless.step_one_fixed_frame();
    let batches_classic = live
        .render(&mut engine, 1.0)
        .expect("Phase 7.1 Classic explicit 100% render");
    assert!(batches_classic > 0);
    let _ = engine.present();
    assert!(!engine.auto_render_scale());
    assert!(!live.auto_render_scale());
    assert_eq!(engine.hdr_size(), (3024, 1964));
    assert_eq!(
        live.host.oracle_frame_snapshot(0, false),
        headless.host.oracle_frame_snapshot(0, false),
    );
}

#[test]
fn phase7_2_gpu_instancing_draw_reduction_and_oracle_parity() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let Some(dir) = std::env::var_os("OPENKOR_GAME_DIR").map(std::path::PathBuf::from) else {
        return;
    };
    let mut engine = match RenderEngine::new_offscreen(RenderConfig {
        width: 1280,
        height: 720,
        force_fallback_adapter: false,
        vsync: false,
        msaa_samples: 2,
        render_scale: 1.0,
        auto_render_scale: false,
    }) {
        Ok(e) => e,
        Err(_) => return,
    };

    let vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mut live = LiveGameSession::open(
        Arc::clone(&vfs),
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("open Phase 7.2 live session");
    let mut headless = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("open Phase 7.2 headless session");

    // 1. High preset (Desktop Prepass + SSR + CSM + EnvProbe + Clustered): cab & chase views.
    live.execute_ui_actions(vec![UiAction::SetOpenKorGraphics {
        preset: openkor_ui::GraphicsPreset::High,
        msaa_samples: 2,
        render_scale: 1.0,
        auto_render_scale: false,
        no_lod: true,
        draw_distance_scale: 1.5,
        clustered_lighting: true,
        shadows: openkor_ui::ShadowQuality::High,
        reflections: openkor_ui::ReflectionQuality::High,
        bloom: true,
        ao: !cfg!(target_os = "android"),
        fxaa: true,
        atmospheric_fog: true,
        tire_smoke: true,
    }]);

    for cam_mode in [0, 1] {
        live.host.world.core.player_view.camera_mode_1400 = cam_mode;
        headless.host.world.core.player_view.camera_mode_1400 = cam_mode;
        live.step_one_fixed_frame();
        headless.step_one_fixed_frame();
        let batches = live
            .render(&mut engine, 1.0)
            .expect("Phase 7.2 High preset render");
        assert!(batches > 0);
        let _ = engine.present();

        let flush = engine.last_flush_stats();
        let sub = live.last_scene_submit_stats();
        assert!(
            flush.instanced_draw_calls_3d > 0 && flush.instances_drawn_3d > flush.draw_calls_3d,
            "High preset cam_mode={cam_mode} must emit hardware-instanced 3D draws (flush={flush:?})"
        );
        assert!(
            sub.batches_submitted < sub.accounted_raw_batches(),
            "High preset cam_mode={cam_mode} must consolidate raw batches (sub={sub:?}, raw={})",
            sub.accounted_raw_batches()
        );
        assert_eq!(
            live.host.oracle_frame_snapshot(0, false),
            headless.host.oracle_frame_snapshot(0, false),
            "High preset cam_mode={cam_mode} must preserve bit-exact Oracle parity"
        );
    }

    // 2. Classic preset (Single-pass TBDR, no shadows/reflections): chase view must ALSO consolidate.
    live.execute_ui_actions(vec![UiAction::SetOpenKorGraphics {
        preset: openkor_ui::GraphicsPreset::Classic,
        msaa_samples: 1,
        render_scale: 1.0,
        auto_render_scale: false,
        no_lod: false,
        draw_distance_scale: 1.0,
        clustered_lighting: false,
        shadows: openkor_ui::ShadowQuality::Off,
        reflections: openkor_ui::ReflectionQuality::Off,
        bloom: false,
        ao: false,
        fxaa: false,
        atmospheric_fog: false,
        tire_smoke: false,
    }]);
    live.host.world.core.player_view.camera_mode_1400 = 1;
    headless.host.world.core.player_view.camera_mode_1400 = 1;
    live.step_one_fixed_frame();
    headless.step_one_fixed_frame();
    let batches_classic = live
        .render(&mut engine, 1.0)
        .expect("Phase 7.2 Classic preset render");
    assert!(batches_classic > 0);
    let _ = engine.present();

    let flush_classic = engine.last_flush_stats();
    let sub_classic = live.last_scene_submit_stats();
    assert!(
        flush_classic.instanced_draw_calls_3d > 0
            && flush_classic.instances_drawn_3d > flush_classic.draw_calls_3d,
        "Classic preset must emit hardware-instanced 3D draws (flush={flush_classic:?})"
    );
    assert!(
        sub_classic.batches_submitted < sub_classic.accounted_raw_batches(),
        "Classic preset must consolidate raw batches (sub={sub_classic:?}, raw={})",
        sub_classic.accounted_raw_batches()
    );
    assert_eq!(
        live.host.oracle_frame_snapshot(0, false),
        headless.host.oracle_frame_snapshot(0, false),
        "Classic preset must preserve bit-exact Oracle parity"
    );
}

#[test]
fn phase7_3_stacked_mod_pbr_overlays_mode_aware_warmup_and_oracle_invariance() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use openkor_formats::png::encode_rgb_png;
    use openkor_formats::scene_res::{
        MaterialEntry, MaterialSpec, SceneResFile, SceneResMode, TextureFileEntry,
    };
    use openkor_render::{
        PBR_MAP_EMISSIVE, PBR_MAP_METALLIC, PBR_MAP_NORMAL, PBR_MAP_ROUGHNESS, RenderConfig,
        RenderEngine, SceneAssetBank, SurfaceClass, WarmupOptions,
    };
    use openkor_scene::ClusterId;
    use openkor_vfs::{MemoryVfs, OverlayVfs, Vfs};

    // 1. Stacked OverlayVfs (`mod2 > mod1 > base`) merging `materials.ini` bottom-to-top and
    //    auto-discovering sidecar PBR PNGs across base + mod layers.
    let base = Arc::new(MemoryVfs::new());
    base.write(
        "materials.ini",
        b"[road_pbr]\nroughness = 0.90\n\n[trim_pbr]\nroughness = 0.85\nemissive = false\n",
    )
    .unwrap();
    let mod1 = Arc::new(MemoryVfs::new());
    mod1.write(
        "MATERIALS.INI",
        b"[road_pbr]\nclearcoat = 0.25\n\n[trim_pbr]\nclass = chrome\n",
    )
    .unwrap();
    let mod2 = Arc::new(MemoryVfs::new());
    mod2.create_dir_all("ENV/txr").unwrap();
    let flat_n = encode_rgb_png(2, 2, &[128, 128, 255, 255].repeat(4)).unwrap();
    let rough = encode_rgb_png(2, 2, &[64, 64, 64, 255].repeat(4)).unwrap();
    let metal = encode_rgb_png(1, 1, &[220, 220, 220, 255]).unwrap();
    let emis = encode_rgb_png(2, 2, &[255, 160, 40, 255].repeat(4)).unwrap();
    mod2.write("ENV/txr/road_pbr_normal.png", &flat_n).unwrap();
    mod2.write("ENV/txr/road_pbr_roughness.png", &rough)
        .unwrap();
    mod2.write("ENV/txr/road_pbr_metallic.png", &metal).unwrap();
    mod2.write("ENV/txr/road_pbr_emissive.png", &emis).unwrap();
    // Corrupt sidecar on slot 1 must warn and fall back cleanly without failing.
    mod2.write("ENV/txr/trim_pbr_normal.png", b"corrupt-png-bytes")
        .unwrap();

    let layered = OverlayVfs::new(vec![mod2, mod1], base);

    let res = SceneResFile {
        mode: SceneResMode::Text,
        colors: Vec::new(),
        effects: Vec::new(),
        palette_files: Vec::new(),
        sound_files: Vec::new(),
        sounds: Vec::new(),
        back_files: Vec::new(),
        mask_files: Vec::new(),
        texture_files: vec![
            TextureFileEntry {
                name: r"txr\road_pbr.txr".into(),
                noload: false,
                bumpcoord: false,
                memfix: false,
                extra_param: 0,
                payload: None,
            },
            TextureFileEntry {
                name: r"txr\trim_pbr.txr".into(),
                noload: false,
                bumpcoord: false,
                memfix: false,
                extra_param: 0,
                payload: None,
            },
        ],
        materials: vec![
            MaterialEntry {
                name: "road_pbr".into(),
                raw_spec: String::new(),
                spec: MaterialSpec {
                    tex_idx: 0,
                    ..MaterialSpec::default()
                },
            },
            MaterialEntry {
                name: "trim_pbr".into(),
                raw_spec: String::new(),
                spec: MaterialSpec {
                    tex_idx: 1,
                    ..MaterialSpec::default()
                },
            },
        ],
    };

    let Ok(mut engine) = RenderEngine::new_offscreen(RenderConfig {
        width: 160,
        height: 120,
        force_fallback_adapter: false,
        vsync: false,
        msaa_samples: 1,
        render_scale: 1.0,
        auto_render_scale: false,
    }) else {
        return;
    };

    let cid = ClusterId(0);
    let mut bank = SceneAssetBank::new();
    bank.register_cluster_res(cid, res, Vec::new(), "ENV", Some(&layered), true);
    bank.load_material_overrides_from_vfs(&layered, "materials.ini");

    let road = bank.semantic_material(cid, 0);
    assert!((road.roughness - 0.90).abs() < 1e-5);
    assert!((road.clearcoat - 0.25).abs() < 1e-5);
    let trim = bank.semantic_material(cid, 1);
    assert_eq!(trim.class, SurfaceClass::Chrome);
    assert!((trim.roughness - 0.20).abs() < 1e-5);

    // Calling with vfs = None first must NOT poison negative cache.
    assert!(
        bank.get_or_upload_pbr_sidecars(&mut engine, cid, 0, None)
            .is_empty()
    );
    assert!(!bank.has_pbr_sidecars());

    let pbr = bank.get_or_upload_pbr_sidecars(&mut engine, cid, 0, Some(&layered));
    assert_eq!(
        pbr.mask,
        PBR_MAP_NORMAL | PBR_MAP_ROUGHNESS | PBR_MAP_METALLIC | PBR_MAP_EMISSIVE
    );
    assert!(pbr.normal.is_valid() && pbr.roughness_metallic.is_valid() && pbr.emissive.is_valid());
    assert!(bank.has_pbr_sidecars());
    assert_eq!(bank.cached_texture_count(), 3);

    // Corrupt sidecar falls back cleanly to empty mask.
    let corrupt_pbr = bank.get_or_upload_pbr_sidecars(&mut engine, cid, 1, Some(&layered));
    assert!(corrupt_pbr.is_empty());

    // Cluster unload destroys every sidecar GPU texture cleanly (zero leaks).
    bank.unload_cluster(&mut engine, cid);
    assert!(!bank.has_pbr_sidecars());
    assert_eq!(bank.cached_texture_count(), 0);

    // 2. Mode-aware PSO warmup (`Classic` vs Modern vs `warm_pbr_maps = true`, strictly idempotent).
    let n_classic = engine.warmup_core_pipelines_with(WarmupOptions {
        classic_mode: true,
        warm_pbr_maps: false,
    });
    assert!(n_classic > 0);
    assert_eq!(
        engine.warmup_core_pipelines_with(WarmupOptions {
            classic_mode: true,
            warm_pbr_maps: false,
        }),
        n_classic,
        "Classic warmup must be strictly idempotent"
    );

    engine.set_shadow_quality(openkor_render::ShadowQuality::High);
    engine.set_reflection_quality(openkor_render::ReflectionQuality::High);
    let n_modern = engine.warmup_core_pipelines_with(WarmupOptions {
        classic_mode: false,
        warm_pbr_maps: false,
    });
    assert!(n_modern > n_classic);
    assert_eq!(
        engine.warmup_core_pipelines_with(WarmupOptions {
            classic_mode: false,
            warm_pbr_maps: false,
        }),
        n_modern,
        "Modern warmup must be strictly idempotent"
    );
    let n_pbr = engine.warmup_core_pipelines_with(WarmupOptions {
        classic_mode: false,
        warm_pbr_maps: true,
    });
    assert!(
        n_pbr > n_modern,
        "warm_pbr_maps = true must compile opt-in PBR PSO variants"
    );
    assert_eq!(
        engine.warmup_core_pipelines_with(WarmupOptions {
            classic_mode: false,
            warm_pbr_maps: true,
        }),
        n_pbr,
        "PBR warmup must be strictly idempotent"
    );

    // Incremental queue API: already-warm preset queues 0 tasks; switching MSAA enqueues and drains cleanly.
    assert_eq!(
        engine.enqueue_warmup_pipelines(WarmupOptions {
            classic_mode: false,
            warm_pbr_maps: true,
        }),
        0,
        "enqueue_warmup_pipelines must queue 0 tasks once preset PSOs are cached"
    );
    // Request 4x MSAA (standard WebGPU/Vulkan count; resolves to 2x if only 2x is supported).
    // Some software Vulkan adapters (e.g. Mesa lavapipe) support 1x and 4x without 2x.
    let next_msaa = engine.set_msaa_samples(4);
    if next_msaa > 1 {
        let queued = engine.enqueue_warmup_pipelines(WarmupOptions {
            classic_mode: false,
            warm_pbr_maps: false,
        });
        assert!(queued > 0, "fresh MSAA preset must queue uncached PSOs");
        let mut rem = queued;
        while rem > 0 {
            rem = engine.step_warmup_pipelines(4);
        }
        assert_eq!(
            engine.enqueue_warmup_pipelines(WarmupOptions {
                classic_mode: false,
                warm_pbr_maps: false,
            }),
            0,
            "drained warmup queue must leave zero uncached tasks"
        );
    } else if let Ok(mut fresh_engine) = RenderEngine::new_offscreen(RenderConfig {
        width: 160,
        height: 120,
        force_fallback_adapter: false,
        vsync: false,
        msaa_samples: 1,
        render_scale: 1.0,
        auto_render_scale: false,
    }) {
        let queued = fresh_engine.enqueue_warmup_pipelines(WarmupOptions {
            classic_mode: false,
            warm_pbr_maps: false,
        });
        assert!(queued > 0, "fresh engine must queue uncached PSOs");
        let mut rem = queued;
        while rem > 0 {
            rem = fresh_engine.step_warmup_pipelines(4);
        }
        assert_eq!(
            fresh_engine.enqueue_warmup_pipelines(WarmupOptions {
                classic_mode: false,
                warm_pbr_maps: false,
            }),
            0,
            "drained warmup queue must leave zero uncached tasks"
        );
    }

    // 3. Retail bit-exact Oracle v2 invariance when retail game data is present alongside a mod dir.
    let Some(game_dir) = std::env::var_os("OPENKOR_GAME_DIR").map(std::path::PathBuf::from) else {
        return;
    };
    let tmp_mod = std::env::temp_dir().join(format!("openkor_p73_mod_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_mod);
    std::fs::create_dir_all(&tmp_mod).unwrap();
    std::fs::write(
        tmp_mod.join("materials.ini"),
        b"[mat_road*]\nroughness = 0.72\n",
    )
    .unwrap();
    let vfs_mod = crate::build_layered_host_vfs(&game_dir, std::slice::from_ref(&tmp_mod))
        .expect("layered mod VFS");
    let vfs_base: Arc<dyn openkor_vfs::Vfs> = Arc::new(openkor_vfs::HostFs::with_root(&game_dir));
    let cfg = LiveGameConfig {
        silent_audio: true,
        music_enabled: false,
        enable_movies: false,
        ..LiveGameConfig::default()
    };
    let mut live_mod = LiveGameSession::open(vfs_mod, cfg.clone()).expect("mod session");
    let mut headless = LiveGameSession::open(vfs_base, cfg).expect("base session");
    live_mod.step_one_fixed_frame();
    headless.step_one_fixed_frame();
    let _ = live_mod.render(&mut engine, 1.0).expect("mod render");
    assert_eq!(
        live_mod.host.oracle_frame_snapshot(0, false),
        headless.host.oracle_frame_snapshot(0, false),
        "Mod PBR/materials.ini overlay must preserve bit-exact Oracle v2 invariance"
    );
    let _ = std::fs::remove_dir_all(&tmp_mod);
}

#[test]
fn camera_feel_900_deg_wheel_mouselook_and_cab_inertia() {
    let mut feel = CameraFeelState::default();
    assert_eq!(feel.steering_wheel_deg, 900);
    assert!(
        (feel.steering_wheel_half_lock_rad() - 2.5 * core::f32::consts::PI).abs() < 1e-4,
        "900 deg wheel must span +-450 deg (2.5 * pi rad)"
    );
    feel.steering_wheel_deg = 180;
    assert!((feel.steering_wheel_half_lock_rad() - core::f32::consts::FRAC_PI_2).abs() < 1e-4);

    // In-cab mouse drag, middle-click reset, and auto-return while driving.
    feel.apply_mouse_drag(-100.0, -40.0, true);
    assert!(feel.cab_mouse_yaw > 0.3);
    assert!(feel.cab_mouse_pitch > 0.1);
    assert!(feel.cab_local_head_matrix(0.0).is_some());

    // Advance driving 3.5 s without RMB held -> auto-returns toward center.
    let mut look_a = feel;
    for _ in 0..210 {
        look_a.step(
            1.0 / 60.0,
            0.0,
            Some(Mat3x4::IDENTITY),
            Vec3::new(0.0, 15.0, 0.0),
            15.0,
            true,
            false,
        );
    }
    assert!(
        look_a.cab_mouse_yaw.abs() < 0.05 && look_a.cab_mouse_pitch.abs() < 0.05,
        "cab mouse look should smoothly auto-return while driving"
    );

    feel.reset_look();
    assert_eq!(feel.cab_mouse_yaw, 0.0);
    assert_eq!(feel.cab_mouse_pitch, 0.0);

    // Exterior chase orbit & wheel zoom preserve retail base_cam when zero, orbit when non-zero.
    let base_cam = Mat3x4 {
        m: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -12.0, 5.0],
    };
    let truck_pos = Vec3::ZERO;
    assert_eq!(feel.apply_chase_orbit(&base_cam, truck_pos), base_cam);
    feel.apply_mouse_drag(180.0, 50.0, false);
    feel.apply_chase_zoom(2.0);
    let orbited = feel.apply_chase_orbit(&base_cam, truck_pos);
    assert_ne!(orbited, base_cam);

    // Look-to-apex + cab inertia respond smoothly and clear on snap.
    feel.look_to_apex = true;
    feel.cab_inertia_scale = 1.0;
    feel.step(
        1.0 / 60.0,
        1.0,
        Some(Mat3x4::IDENTITY),
        Vec3::new(0.0, 10.0, 0.0),
        10.0,
        true,
        false,
    );
    for _ in 0..30 {
        feel.step(
            1.0 / 60.0,
            1.0,
            Some(Mat3x4::IDENTITY),
            Vec3::new(0.0, 14.0, 0.0),
            14.0,
            true,
            false,
        );
    }
    assert!(
        feel.steer_visual > 0.9,
        "steering wheel should slew toward full lock"
    );
    assert!(
        feel.cab_apex_yaw > 0.05,
        "look-to-apex should turn into left turn"
    );
    feel.reset_on_snap();
    assert_eq!(feel.inertia_offset_local, Vec3::ZERO);
    assert_eq!(feel.cab_apex_yaw, 0.0);
}

#[test]
fn photo_mode_f7_state_and_cutscenes_and_benchmark_stats() {
    let mut pm = PhotoModeState::default();
    let cam = Mat3x4 {
        m: [
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 100.0, 200.0, 15.0,
        ],
    };
    pm.enter(&cam, 14.0, 0.2, false);
    assert!(pm.active);
    assert!(pm.env_override().is_none());
    assert!(!pm.handle_key_press(KeyCode::G));
    assert!(pm.show_grid);
    assert!(!pm.handle_key_press(KeyCode::H));
    assert!(!pm.show_ui);
    assert!(!pm.handle_key_press(KeyCode::Period));
    assert!((pm.effective_hour() - 14.5).abs() < 1e-4);
    assert!(!pm.handle_key_press(KeyCode::Equal));
    assert!((pm.effective_weather() - 0.3).abs() < 1e-4);
    assert!(pm.env_override().is_some());
    assert!(!pm.handle_key_press(KeyCode::Enter));
    assert_eq!(pm.capture_phase, PhotoCapturePhase::ArmedNative);
    assert!(
        pm.build_overlay().is_none(),
        "Photo Mode overlay must hide automatically during native 100% capture frame"
    );
    assert!(pm.handle_key_press(KeyCode::F7));
    assert!(!pm.exit());
    assert!(!pm.active);

    // Built-in showcase cutscenes catalog & benchmark stats.
    assert!(BUILTIN_CUTSCENES.len() >= 7);
    let ges = find_builtin_cutscene("builtin:yuzhny_ges").expect("yuzhny_ges cutscene");
    let mut player = CutscenePlayer::start(ges, Vec3::new(0.0, 0.0, 10.0));
    let start_pos = player.cam.pos;
    for _ in 0..120 {
        player.step(1.0 / 60.0, Vec3::new(0.0, 0.0, 10.0));
    }
    assert!((player.cam.pos - start_pos).length() > 5.0);
    let st = player.benchmark.summary();
    assert_eq!(st.frames, 120);
    assert!((st.avg_fps - 60.0).abs() < 1.0);
    assert!((st.one_pct_low_fps - 60.0).abs() < 1.0);

    let orbit = find_builtin_cutscene("builtin:truck_orbit_360").expect("truck_orbit_360");
    let mut orb_player = CutscenePlayer::start(orbit, Vec3::new(50.0, -30.0, 12.0));
    orb_player.step(4.0, Vec3::new(50.0, -30.0, 12.0));
    assert!(orb_player.env.hour.is_some());

    // Review regression tests:
    // 1. Top mirror visibility stays synced across 2D HUD and 3D passes under mouse look.
    let mut r = LiveWorldRenderer::new(true);
    assert!(r.should_show_top_mirror(true));
    assert!(!r.should_show_top_mirror(false));
    r.cam_feel.apply_mouse_drag(-150.0, 0.0, true);
    assert!(
        !r.should_show_top_mirror(true),
        "turning head with mouse look must hide both 2D bezel and 3D top mirror pass"
    );
    r.cam_feel.reset_look();
    r.cam_feel.apply_mouse_drag(0.0, -120.0, true);
    assert!(
        !r.should_show_top_mirror(true),
        "pitching camera up/down with mouse look must hide top mirror"
    );

    // 2. BenchmarkStats O(1) throttled live_summary + spike 1% low accuracy.
    let mut stats = BenchmarkStats::default();
    for i in 0..100 {
        // 99 frames at 10 ms (100 FPS), 1 spike at 50 ms (20 FPS) -> 1% low = 20 FPS, max = 50 ms.
        stats.record_frame(if i == 50 { 0.050 } else { 0.010 });
    }
    let exact = stats.summary();
    assert_eq!(exact.frames, 100);
    assert!((exact.one_pct_low_fps - 20.0).abs() < 0.2);
    assert!((exact.max_ms - 50.0).abs() < 0.2);
    assert!(stats.live_summary().frames > 0);

    // 3. WeatherRuntime::preview_presentation_weather leaves simulation weather strictly untouched.
    let mut wr = openkor_world::truck_world::WeatherRuntime::default();
    wr.bind_world_presenter();
    wr.bind_active_presenter();
    wr.dev_set_hour(12.0);
    let orig_hour = wr.state.hour;
    let orig_sun = wr.state.sun_angle;
    let (_, prev_hour, prev_wave) = wr.preview_presentation_weather(Some(23.0), Some(0.95), 10.0);
    assert!((prev_hour - 23.0).abs() < 1e-6);
    assert!(prev_wave > 0.8);
    assert_eq!(wr.state.hour, orig_hour);
    assert_eq!(wr.state.sun_angle, orig_sun);
}

#[test]
fn touch_camera_look_pinch_zoom_double_tap_and_photo_mode_pan() {
    let mut tc = TouchCameraState::default();
    let mut feel = CameraFeelState::default();

    // 1. 1-finger drag rotates in-cab look, and holding finger keeps `is_active() == true`.
    let g0 = tc.on_touch(1, AppTouchPhase::Started, 640.0, 300.0, 720.0, 100.0);
    assert_eq!(g0, TouchCameraGesture::default());
    assert!(tc.is_active());
    let g1 = tc.on_touch(1, AppTouchPhase::Moved, 540.0, 260.0, 720.0, 120.0);
    assert!((g1.drag_dx + 100.0).abs() < 1e-4);
    assert!((g1.drag_dy + 40.0).abs() < 1e-4);
    feel.apply_mouse_drag(g1.drag_dx, g1.drag_dy, true);
    assert!(feel.cab_mouse_yaw > 0.3 && feel.cab_mouse_pitch > 0.1);
    let _ = tc.on_touch(1, AppTouchPhase::Ended, 540.0, 260.0, 720.0, 140.0);
    assert!(!tc.is_active());

    // 2. Quick double-tap recenters camera look cleanly, including HiDPI 1440p viewport scaling.
    let _ = tc.on_touch(2, AppTouchPhase::Started, 1200.0, 500.0, 1440.0, 500.0);
    let _ = tc.on_touch(2, AppTouchPhase::Moved, 1220.0, 504.0, 1440.0, 520.0); // 20 phys px = 10 scaled px < 16
    let t1 = tc.on_touch(2, AppTouchPhase::Ended, 1220.0, 504.0, 1440.0, 540.0);
    assert!(!t1.double_tap);
    let _ = tc.on_touch(3, AppTouchPhase::Started, 1230.0, 508.0, 1440.0, 700.0);
    let t2 = tc.on_touch(3, AppTouchPhase::Ended, 1232.0, 508.0, 1440.0, 730.0);
    assert!(
        t2.double_tap,
        "quick double-tap must trigger camera recenter across HiDPI viewports"
    );
    feel.reset_look();
    assert_eq!(feel.cab_mouse_yaw, 0.0);

    // 3. 2-finger pinch zooms chase camera / Photo Mode FOV + centroid pan moves Photo Mode cam,
    //    and lifting a stationary anchor finger after pinch must NOT arm double-tap.
    let _ = tc.on_touch(10, AppTouchPhase::Started, 400.0, 300.0, 720.0, 1000.0);
    let _ = tc.on_touch(11, AppTouchPhase::Started, 500.0, 300.0, 720.0, 1010.0);
    let gp = tc.on_touch(11, AppTouchPhase::Moved, 596.0, 340.0, 720.0, 1030.0);
    assert!(
        gp.pinch_delta > 1.5,
        "spreading fingers must produce positive pinch_delta"
    );
    assert!(gp.pan_dx > 40.0 && gp.pan_dy > 15.0);
    let _ = tc.on_touch(11, AppTouchPhase::Ended, 596.0, 340.0, 720.0, 1040.0);
    let _ = tc.on_touch(10, AppTouchPhase::Ended, 400.0, 300.0, 720.0, 1050.0);
    let _ = tc.on_touch(12, AppTouchPhase::Started, 400.0, 300.0, 720.0, 1150.0);
    let after_pinch = tc.on_touch(12, AppTouchPhase::Ended, 400.0, 300.0, 720.0, 1180.0);
    assert!(
        !after_pinch.double_tap,
        "stationary finger lifted after 2-finger pinch must not poison double-tap"
    );
    feel.apply_chase_zoom(gp.pinch_delta);
    assert!(
        feel.chase_zoom_delta < -1.0,
        "positive pinch must zoom chase camera closer"
    );

    // 4. End-to-end `LiveGameSession::handle_touch` routing:
    //    - open-viewport finger stays owned by touch_cam even when dragged over gas pedal,
    //    - simultaneous second finger on gas pedal drives normally,
    //    - disabling mouse_look or losing focus in Photo Mode clears touch_cam cleanly,
    //    - Photo Mode double-tap resets roll/FOV while preserving time/weather preview.
    let vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::MemoryVfs::new());
    let mut host = NativeWorldHost::new(Arc::clone(&vfs));
    host.env.world_loaded = true;
    host.env.queue_tick = 1;
    let mut ui = UiController::new(false, "Driver.pl1");
    ui.screen = UiScreen::InGame;
    ui.options.show_touch_controls = true;
    let mut live = test_live_session(host, ui, LiveGameConfig::default(), true);
    live.world_loaded = true;
    live.viewport_size = (1280, 720);

    let (_, _, gas_r) =
        openkor_ui::touch_control_rects_ex(1280.0, 720.0, live.ui.options.touch_hud);
    let gas_cx = gas_r.x + gas_r.w * 0.5;
    let gas_cy = gas_r.y + gas_r.h * 0.5;

    // Start finger 1 in open viewport, drag it straight onto the gas pedal -> camera turns, gas stays 0.
    live.handle_touch(TouchEvent {
        id: 1,
        phase: AppTouchPhase::Started,
        x: 640.0,
        y: 260.0,
    });
    live.handle_touch(TouchEvent {
        id: 1,
        phase: AppTouchPhase::Moved,
        x: gas_cx,
        y: gas_cy,
    });
    assert!(live.touch_cam.tracks(1));
    assert!(live.renderer.cam_feel.cab_mouse_yaw.abs() > 0.2);
    assert_eq!(
        live.ui.touch_drive.gas, 0.0,
        "camera drag over gas pedal must not engage throttle"
    );

    // Simultaneous finger 2 on gas pedal engages throttle without dropping finger 1 camera look.
    live.handle_touch(TouchEvent {
        id: 2,
        phase: AppTouchPhase::Started,
        x: gas_cx,
        y: gas_cy,
    });
    assert!(live.ui.touch_drive.gas > 0.5);
    assert!(live.touch_cam.tracks(1));
    live.handle_touch(TouchEvent {
        id: 1,
        phase: AppTouchPhase::Ended,
        x: gas_cx,
        y: gas_cy,
    });
    live.handle_touch(TouchEvent {
        id: 2,
        phase: AppTouchPhase::Ended,
        x: gas_cx,
        y: gas_cy,
    });
    assert!(!live.touch_cam.is_active());
    assert_eq!(live.ui.touch_drive.gas, 0.0);

    // Disabling mouse/touch look prevents touch_cam from claiming fingers.
    live.renderer.cam_feel.mouse_look_enabled = false;
    live.handle_touch(TouchEvent {
        id: 3,
        phase: AppTouchPhase::Started,
        x: 640.0,
        y: 260.0,
    });
    assert!(!live.touch_cam.is_active());
    live.renderer.cam_feel.mouse_look_enabled = true;

    // Photo Mode touch pan/pinch, double-tap lens reset preserving env overrides, and focus-loss clear.
    live.toggle_photo_mode();
    assert!(live.photo_mode.active);
    live.photo_mode.adjust_hour(4.0);
    live.photo_mode.adjust_weather(0.7);
    live.photo_mode.cam.roll = 0.35;
    let saved_hour = live.photo_mode.override_hour;
    let saved_weather = live.photo_mode.override_weather;
    let start_pos = live.photo_mode.cam.pos;
    let start_fov = live.photo_mode.effective_fov_xpyramid();
    live.handle_touch(TouchEvent {
        id: 20,
        phase: AppTouchPhase::Started,
        x: 400.0,
        y: 300.0,
    });
    live.handle_touch(TouchEvent {
        id: 21,
        phase: AppTouchPhase::Started,
        x: 500.0,
        y: 300.0,
    });
    live.handle_touch(TouchEvent {
        id: 21,
        phase: AppTouchPhase::Moved,
        x: 596.0,
        y: 340.0,
    });
    assert!(live.photo_mode.effective_fov_xpyramid() < start_fov);
    assert!((live.photo_mode.cam.pos - start_pos).length() > 0.5);
    // Focus loss during Photo Mode must clear active touch_cam fingers so no ghost finger remains.
    live.handle_event(&AppEvent::FocusChanged(false));
    assert!(
        !live.touch_cam.is_active(),
        "FocusChanged(false) in Photo Mode must clear active touch_cam fingers"
    );

    // Quick double-tap in Photo Mode resets roll & FOV while preserving time/weather preview.
    live.mp.lobby_now_ms = 2000.0;
    live.handle_touch(TouchEvent {
        id: 30,
        phase: AppTouchPhase::Started,
        x: 600.0,
        y: 300.0,
    });
    live.mp.lobby_now_ms = 2040.0;
    live.handle_touch(TouchEvent {
        id: 30,
        phase: AppTouchPhase::Ended,
        x: 601.0,
        y: 301.0,
    });
    live.mp.lobby_now_ms = 2180.0;
    live.handle_touch(TouchEvent {
        id: 31,
        phase: AppTouchPhase::Started,
        x: 602.0,
        y: 302.0,
    });
    live.mp.lobby_now_ms = 2210.0;
    live.handle_touch(TouchEvent {
        id: 31,
        phase: AppTouchPhase::Ended,
        x: 603.0,
        y: 302.0,
    });
    assert_eq!(live.photo_mode.cam.roll, 0.0);
    assert!(
        (live.photo_mode.effective_fov_xpyramid() - super::photo_mode::PHOTO_DEFAULT_FOV_XPYRAMID)
            .abs()
            < 1e-4
    );
    assert_eq!(
        live.photo_mode.override_hour, saved_hour,
        "Photo Mode double-tap must not wipe time-of-day override"
    );
    assert_eq!(
        live.photo_mode.override_weather, saved_weather,
        "Photo Mode double-tap must not wipe weather override"
    );
}

#[test]
fn lmb_trackpad_gestures_recenter_and_cab_photo_mode_framing() {
    let vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::MemoryVfs::new());
    let mut host = NativeWorldHost::new(Arc::clone(&vfs));
    host.env.world_loaded = true;
    host.env.queue_tick = 1;
    let mut ui = UiController::new(false, "Driver.pl1");
    ui.screen = UiScreen::InGame;
    let mut live = test_live_session(host, ui, LiveGameConfig::default(), true);
    live.world_loaded = true;
    live.viewport_size = (1280, 720);

    // 1. LMB drag rotates exterior chase camera, trackpad PinchGesture zooms it,
    //    and LMB double-click / `C` / DoubleTapGesture instantly resets both orbit & zoom.
    live.host.world.core.player_view.camera_mode_1400 = 1;
    live.handle_event(&AppEvent::MouseButton {
        button: MouseButton::Left,
        pressed: true,
        x: 640.0,
        y: 360.0,
    });
    live.handle_event(&AppEvent::MouseMove { x: 520.0, y: 310.0 });
    live.handle_event(&AppEvent::MouseButton {
        button: MouseButton::Left,
        pressed: false,
        x: 520.0,
        y: 310.0,
    });
    assert!(
        live.renderer.cam_feel.chase_orbit_yaw.abs() > 0.3,
        "LMB drag must orbit exterior chase camera"
    );
    live.handle_event(&AppEvent::PinchGesture { delta: 0.4 });
    assert!(
        live.renderer.cam_feel.chase_zoom_delta < -1.0,
        "trackpad PinchGesture must zoom exterior chase camera"
    );
    assert!(live.renderer.cam_feel.has_chase_offset());

    // Quick LMB double-click resets both orbit angles and chase zoom back to default view.
    live.mp.lobby_now_ms = 1000.0;
    live.handle_event(&AppEvent::MouseButton {
        button: MouseButton::Left,
        pressed: true,
        x: 640.0,
        y: 360.0,
    });
    live.mp.lobby_now_ms = 1030.0;
    live.handle_event(&AppEvent::MouseButton {
        button: MouseButton::Left,
        pressed: false,
        x: 641.0,
        y: 360.0,
    });
    live.mp.lobby_now_ms = 1180.0;
    live.handle_event(&AppEvent::MouseButton {
        button: MouseButton::Left,
        pressed: true,
        x: 642.0,
        y: 361.0,
    });
    live.mp.lobby_now_ms = 1210.0;
    live.handle_event(&AppEvent::MouseButton {
        button: MouseButton::Left,
        pressed: false,
        x: 642.0,
        y: 361.0,
    });
    assert!(
        !live.renderer.cam_feel.has_chase_offset(),
        "LMB double-click must reset chase orbit and zoom"
    );

    // 2. `C` key resets camera view when unbound, and DoubleTapGesture also resets camera view.
    live.renderer.cam_feel.apply_mouse_drag(-100.0, 20.0, false);
    live.renderer.cam_feel.apply_chase_zoom(1.5);
    assert!(live.renderer.cam_feel.has_chase_offset());
    live.handle_event(&AppEvent::Key {
        code: KeyCode::C,
        vk: b'C' as u32,
        cp1251_char: b'c',
        modifiers: crate::event::Modifiers::default(),
        pressed: true,
        repeat: false,
    });
    assert!(
        !live.renderer.cam_feel.has_chase_offset(),
        "C key must recenter camera view when unbound"
    );

    live.renderer.cam_feel.apply_mouse_drag(80.0, 0.0, true);
    live.handle_event(&AppEvent::DoubleTapGesture);
    assert_eq!(live.renderer.cam_feel.cab_mouse_yaw, 0.0);

    // 3. Trackpad PinchGesture & DoubleTapGesture inside `F7` Photo Mode zoom FOV and reset lens.
    live.toggle_photo_mode();
    assert!(live.photo_mode.active);
    let base_fov = live.photo_mode.effective_fov_xpyramid();
    live.handle_event(&AppEvent::PinchGesture { delta: 0.5 });
    assert!(live.photo_mode.effective_fov_xpyramid() < base_fov);
    live.photo_mode.cam.roll = 0.25;
    live.handle_event(&AppEvent::DoubleTapGesture);
    assert_eq!(live.photo_mode.cam.roll, 0.0);
    assert!(
        (live.photo_mode.effective_fov_xpyramid() - super::photo_mode::PHOTO_DEFAULT_FOV_XPYRAMID)
            .abs()
            < 1e-4
    );
    live.exit_photo_mode();

    // 3b. Two-finger trackpad pan (`TrackpadPan`) rotates cab/chase camera without 3-finger drag,
    //     and FOV/aspect-aware in-cab look bounds stay tighter on 16:10 / 21:9 widescreens and wide FOV.
    live.host.world.core.player_view.camera_mode_1400 = 0;
    live.renderer
        .cam_feel
        .sync_cab_view_geometry(1.6, 16.0 / 10.0);
    live.handle_event(&AppEvent::TrackpadPan {
        dx: -4000.0,
        dy: 4000.0,
    });
    let (min_yaw_16_10, max_yaw_16_10, min_pitch_16_10, max_pitch_16_10) =
        super::config::cab_safe_look_bounds(1.6, 16.0 / 10.0);
    let (_, max_yaw_21_9, _, _) = super::config::cab_safe_look_bounds(1.6, 21.0 / 9.0);
    let (_, max_yaw_4_3, _, _) = super::config::cab_safe_look_bounds(1.6, 4.0 / 3.0);
    assert!(
        max_yaw_21_9 < max_yaw_16_10 && max_yaw_16_10 < max_yaw_4_3,
        "wider aspect ratios must tighten in-cab yaw limit to avoid exposing cab gaps"
    );
    assert!(
        (live.renderer.cam_feel.cab_mouse_yaw - max_yaw_16_10).abs() < 1e-4,
        "TrackpadPan left must clamp cleanly at safe 16:10 left B-pillar limit"
    );
    assert!(
        live.renderer.cam_feel.cab_mouse_pitch >= min_pitch_16_10
            && live.renderer.cam_feel.cab_mouse_pitch <= max_pitch_16_10,
        "downward cab pitch must stay above open dashboard floor"
    );
    // Widening viewport to 21:9 immediately tightens existing cab look offset.
    live.renderer
        .cam_feel
        .sync_cab_view_geometry(1.6, 21.0 / 9.0);
    assert!(live.renderer.cam_feel.cab_mouse_yaw <= max_yaw_21_9 + 1e-4);
    assert!(min_yaw_16_10 < 0.0 && max_pitch_16_10 > 0.15);

    // 4. Entering `F7` Photo Mode from cab view (`camera_mode_1400 == 0`) with a spawned retail
    //    truck places the camera cleanly outside the truck (> 5 m away) instead of inside the cab.
    let Some(game_dir) = std::env::var_os("OPENKOR_GAME_DIR").map(std::path::PathBuf::from) else {
        return;
    };
    let retail_vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::HostFs::with_root(&game_dir));
    let mut retail_live = LiveGameSession::open(
        retail_vfs,
        LiveGameConfig {
            silent_audio: true,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("init retail live session");
    retail_live.host.world.core.player_view.camera_mode_1400 = 0;
    let truck_pos = retail_live.player_truck_world_pos();
    retail_live.toggle_photo_mode();
    assert!(retail_live.photo_mode.active);
    let dist = (retail_live.photo_mode.cam.pos - truck_pos).length();
    assert!(
        dist > 5.0 && dist < 15.0,
        "Photo Mode entered from cab view must frame truck externally (dist={dist:.2} m)"
    );
}

#[test]
#[ignore = "Manual visual dump of built-in iconic cutscenes & Photo Mode on local Metal/Vulkan GPU"]
fn dump_iconic_cutscene_and_photo_mode_screenshots() {
    let Some(game_dir) = std::env::var_os("OPENKOR_GAME_DIR").map(std::path::PathBuf::from) else {
        return;
    };
    let out_dir = std::env::var_os("OPENKOR_CUTSCENE_DUMP_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("openkor_cutscene_dumps"));
    std::fs::create_dir_all(&out_dir).expect("create dump dir");

    let vfs: Arc<dyn openkor_vfs::Vfs> = Arc::new(openkor_vfs::HostFs::with_root(&game_dir));
    let mut live = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("open live session");
    let mut engine = RenderEngine::new_offscreen(RenderConfig {
        width: 1280,
        height: 720,
        ..RenderConfig::default()
    })
    .expect("offscreen GPU engine");
    engine.set_shadow_quality(openkor_render::ShadowQuality::High);
    engine.set_reflection_quality(openkor_render::ReflectionQuality::High);
    engine.set_bloom_enabled(true);
    engine.set_atmospheric_fog_enabled(true);
    live.renderer.clustered_lighting = true;
    live.renderer.shadow_quality = openkor_render::ShadowQuality::High;
    live.renderer.reflection_quality = openkor_render::ReflectionQuality::High;
    live.renderer.atmospheric_fog_enabled = true;
    live.renderer.no_lod = true;
    live.step_one_fixed_frame();

    let shots = [
        ("bukhta_bridge", 0.30_f32),
        ("yuzhny_ges", 0.45_f32),
        ("klyuchi_waterfall", 0.35_f32),
        ("almazny_quarry", 0.35_f32),
        ("nizhnegorsk_bridge", 0.35_f32),
        ("yuzhny_night_rain", 0.35_f32),
        ("truck_orbit_360", 0.15_f32),
    ];
    let (w, h) = (1280u32, 720u32);
    let mut rgba = vec![0u8; (w as usize) * (h as usize) * 4];
    for (id, frac) in shots {
        let def = find_builtin_cutscene(&format!("builtin:{id}")).expect("cutscene id");
        let ppos = live.player_truck_world_pos();
        let mut cs = CutscenePlayer::start(def, ppos);
        let t = cs.total_duration_secs * frac;
        cs.evaluate(t, ppos);
        let cam_pos = cs.cam.pos;
        live.active_cutscene = Some(cs);
        live.sync_streaming_around(cam_pos);
        live.renderer.surface_wetness.snap_next();
        live.renderer.invalidate_env_probe_cache();
        live.renderer.invalidate_shadow_caches();
        // Warm 3 frames so async env/wetness/SSR settle cleanly.
        for _ in 0..3 {
            let _ = live.render(&mut engine, 1.0).expect("cutscene render");
        }
        engine
            .readback(
                openkor_render::ReadbackSource::Scene,
                None,
                &mut rgba,
                w,
                h,
                (w as usize) * 4,
                openkor_render::ReadbackFormat::Rgba8,
            )
            .expect("readback");
        let png = openkor_formats::png::encode_rgb_png(w, h, &rgba).expect("encode png");
        std::fs::write(out_dir.join(format!("{id}.png")), png).expect("write png");
    }
    // Also dump Photo Mode UI + 3x3 grid over Bukhta Bridge.
    live.stop_active_cutscene();
    live.toggle_photo_mode();
    let bukhta = find_builtin_cutscene("builtin:bukhta_bridge").unwrap();
    let mut tmp = CutscenePlayer::start(bukhta, Vec3::ZERO);
    tmp.evaluate(2.0, Vec3::ZERO);
    live.photo_mode.cam = tmp.cam;
    live.photo_mode.show_grid = true;
    live.photo_mode.override_hour = Some(6.5);
    live.sync_streaming_around(live.photo_mode.cam.pos);
    for _ in 0..2 {
        let _ = live.render(&mut engine, 1.0).expect("photo mode render");
    }
    engine
        .readback(
            openkor_render::ReadbackSource::Scene,
            None,
            &mut rgba,
            w,
            h,
            (w as usize) * 4,
            openkor_render::ReadbackFormat::Rgba8,
        )
        .expect("photo readback");
    let png = openkor_formats::png::encode_rgb_png(w, h, &rgba).expect("encode photo png");
    std::fs::write(out_dir.join("photo_mode_ui.png"), png).expect("write photo png");
    live.exit_photo_mode();
}

#[test]
fn side_mirror_3d_projection_scaling_and_frustum_culling_across_yaw() {
    use super::config::{CabLookLimits, CameraFeelState, wrap_angle_pi};
    use super::renderer::{
        aabb_intersects_clip_frustum, build_retail_3d_side_mirror_quad, side_mirror_rtt_size,
    };
    use openkor_render::build_perspective_proj;
    use openkor_scene::{PortalViewState, VisibilityCamera, build_d3d_camera_matrices};

    // 1. Fixed physical-meter dimensions for trucks vs passenger cars + asymmetric hi/lo bezels.
    let anchor_l = Vec3::new(-0.95, 1.05, 0.05);
    let truck_l = build_retail_3d_side_mirror_quad(anchor_l, true, false, 1080);
    assert!((truck_l.glass_w - 0.18).abs() < 1e-5);
    assert!((truck_l.glass_h - 0.44).abs() < 1e-5);
    assert_eq!(truck_l.bezel_asset, "m16\\mirrlh.msk");

    let car_r = build_retail_3d_side_mirror_quad(Vec3::new(0.85, 0.90, 0.0), false, true, 720);
    assert!((car_r.glass_w - 0.16).abs() < 1e-5);
    assert!((car_r.glass_h - 0.11).abs() < 1e-5);
    assert_eq!(car_r.bezel_asset, "m16\\mirrrl.msk");

    // 2. Exact perspective projection across yaw = 0 deg, +50 deg (toward left mirror), and 180 deg.
    let proj_mat = build_perspective_proj(1.6, 1.2, false, Some(16.0 / 9.0));
    let project_width_px = |yaw_rad: f32| -> (bool, f32) {
        let cam = VisibilityCamera {
            view_mat: Mat3x4::rotation_z(yaw_rad).inverse(),
            proj_mat,
            viewport_width: 1280,
            viewport_height: 720,
            near_z: 0.05,
            far_z: 50.0,
            has_d3d_device: true,
            ..VisibilityCamera::default()
        };
        let rv = PortalViewState::from_camera(&cam);
        let dvp = rv.to_device_viewport(&rv, [0, 0, 1280, 720]);
        let (v4, _) = build_d3d_camera_matrices(&rv.cam_view_mat, &rv.proj_mat, rv.near_z, None);
        let visible =
            aabb_intersects_clip_frustum(&v4, &dvp.proj_4x4, truck_l.aabb.0, truck_l.aabb.1);
        let proj_pt = |p: [f32; 3]| -> f32 {
            let vx = v4[0] * p[0] + v4[4] * p[1] + v4[8] * p[2] + v4[12];
            let vy = v4[1] * p[0] + v4[5] * p[1] + v4[9] * p[2] + v4[13];
            let vz = v4[2] * p[0] + v4[6] * p[1] + v4[10] * p[2] + v4[14];
            let cx = dvp.proj_4x4[0] * vx
                + dvp.proj_4x4[4] * vy
                + dvp.proj_4x4[8] * vz
                + dvp.proj_4x4[12];
            let cw = dvp.proj_4x4[3] * vx
                + dvp.proj_4x4[7] * vy
                + dvp.proj_4x4[11] * vz
                + dvp.proj_4x4[15];
            (cx / cw.max(1e-4) * 0.5 + 0.5) * 1280.0
        };
        let w_px = (proj_pt(truck_l.glass_corners[1]) - proj_pt(truck_l.glass_corners[0])).abs();
        (visible, w_px)
    };
    let (vis0, w0) = project_width_px(0.0);
    let (vis50, w50) = project_width_px(50.0_f32.to_radians());
    let (vis180, _) = project_width_px(core::f32::consts::PI);
    assert!(vis0, "left truck mirror must be inside forward frustum");
    assert!(vis50, "left truck mirror must be inside +50 deg frustum");
    assert!(
        !vis180,
        "left truck mirror must be frustum-culled when looking 180 deg rearward"
    );
    // In true 3D rectilinear projection, turning from 0 deg (mirror near screen edge at y=1.05 m)
    // to +50 deg (facing mirror head-on at y=1.42 m) foreshortens smoothly with the adjacent 3D
    // A-pillar instead of inflating via screen-space `look_t` heuristics.
    assert!(
        w0 > 50.0 && w50 > 50.0 && w50 < w0,
        "3D perspective projection must foreshorten naturally without screen-space look_t inflation (w0={w0}, w50={w50})"
    );

    // Passenger car right mirror: visible at 0 deg and -45 deg, culled at 180 deg.
    let car_visible = |yaw_rad: f32| -> bool {
        let cam = VisibilityCamera {
            view_mat: Mat3x4::rotation_z(yaw_rad).inverse(),
            proj_mat,
            viewport_width: 1280,
            viewport_height: 720,
            near_z: 0.05,
            far_z: 50.0,
            has_d3d_device: true,
            ..VisibilityCamera::default()
        };
        let rv = PortalViewState::from_camera(&cam);
        let dvp = rv.to_device_viewport(&rv, [0, 0, 1280, 720]);
        let (v4, _) = build_d3d_camera_matrices(&rv.cam_view_mat, &rv.proj_mat, rv.near_z, None);
        aabb_intersects_clip_frustum(&v4, &dvp.proj_4x4, car_r.aabb.0, car_r.aabb.1)
    };
    assert!(car_visible(0.0));
    assert!(car_visible(-45.0_f32.to_radians()));
    assert!(!car_visible(core::f32::consts::PI));

    // 3. Adaptive RTT resolutions across presets, Android vs Desktop, portrait vs landscape.
    assert_eq!(
        side_mirror_rtt_size(openkor_ui::GraphicsPreset::Low, false, true),
        (128, 256)
    );
    assert_eq!(
        side_mirror_rtt_size(openkor_ui::GraphicsPreset::Low, false, false),
        (192, 128)
    );
    assert_eq!(
        side_mirror_rtt_size(openkor_ui::GraphicsPreset::High, true, true),
        (128, 256)
    );
    assert_eq!(
        side_mirror_rtt_size(openkor_ui::GraphicsPreset::High, false, true),
        (256, 512)
    );
    assert_eq!(
        side_mirror_rtt_size(openkor_ui::GraphicsPreset::High, false, false),
        (256, 192)
    );
    assert_eq!(
        side_mirror_rtt_size(openkor_ui::GraphicsPreset::Ultra, false, true),
        (384, 768)
    );
    assert_eq!(
        side_mirror_rtt_size(openkor_ui::GraphicsPreset::Ultra, false, false),
        (384, 256)
    );

    // 4. 360-degree CameraFeelState wrap_yaw + eye_offset.
    let mut feel = CameraFeelState::default();
    feel.set_custom_cab_limits(Some(CabLookLimits {
        max_yaw_rad: core::f32::consts::PI,
        max_pitch_up_rad: 55.0_f32.to_radians(),
        max_pitch_down_rad: 65.0_f32.to_radians(),
        wrap_yaw: true,
        eye_offset: Vec3::new(0.0, 0.05, 0.02),
    }));
    feel.apply_mouse_drag(-900.0, 0.0, true);
    assert!(
        feel.cab_mouse_yaw >= -core::f32::consts::PI && feel.cab_mouse_yaw <= core::f32::consts::PI,
        "360 deg wrap_yaw must stay normalized in [-pi, pi]"
    );
    assert!((wrap_angle_pi(core::f32::consts::TAU + 0.1) - 0.1).abs() < 1e-5);
    assert!(feel.cab_local_head_matrix(0.0).is_some());
}

#[test]
fn shell_locked_side_mirrors_alignment_sway_invariance_and_cubemap_overrides() {
    use super::renderer::{
        CabinMirrorShell, cabin_has_truck_donor, physical_side_mirror_distance,
        remap_retail_mirror_ray, remapped_retail_mirror_pitch, resolve_modern_side_mirror_quad,
        sanitize_neck_angle_deg, side_mirror_outward_offset,
    };
    use openkor_render::{CubeMapMirrorOverride, build_perspective_proj};
    use openkor_scene::{PortalViewState, VisibilityCamera, build_d3d_camera_matrices};
    use openkor_world::catalog::{CarTypeCatalog, CarTypeRecord};

    let center_of = |corners: [[f32; 3]; 4]| -> Vec3 {
        let mut s = [0.0_f32; 3];
        for c in &corners {
            s[0] += c[0] * 0.25;
            s[1] += c[1] * 0.25;
            s[2] += c[2] * 0.25;
        }
        Vec3::new(s[0], s[1], s[2])
    };
    let yaw_pitch_deg = |v: Vec3| -> (f32, f32) {
        (
            v.x.atan2(v.y).to_degrees(),
            v.z.atan2(v.x.hypot(v.y)).to_degrees(),
        )
    };

    // (a) Retail ZIL truck mirror lifts cleanly into side windows; narrow passenger cars clear A-pillars.
    // Retail ZIL (`vehicle.tech`): OV after av_sink ≈ (-0.58, 1.05, 0.63), P0 = (-1.81, 2.31, 0.09),
    // P2 = (1.60, 1.32, 0.44), bbox_width = 2.60, neck = (+60, -65), cab_radius = 1.75.
    let zil_eye = Vec3::new(-0.58, 1.05, 0.63);
    let zil_p0 = Vec3::new(-1.81, 2.31, 0.09);
    let zil_p2 = Vec3::new(1.60, 1.32, 0.44);
    let zil_w = 2.60_f32;
    let zil_cyl = CabinMirrorShell::Cylinder { radius: 1.75 };
    let zil_l = resolve_modern_side_mirror_quad(
        zil_p0, zil_eye, zil_w, 60.0, true, false, 1080, zil_cyl, None, None, None,
    )
    .expect("ZIL left quad");
    let zil_pit_l = remapped_retail_mirror_pitch(zil_p0, zil_eye, zil_w, 60.0, true, false);
    let zil_r = resolve_modern_side_mirror_quad(
        zil_p2, zil_eye, zil_w, -65.0, false, false, 1080, zil_cyl, None, zil_pit_l, None,
    )
    .expect("ZIL right quad");
    let zil_lc = center_of(zil_l.glass_corners);
    let zil_rc = center_of(zil_r.glass_corners);
    let (zl_yaw, zl_pit) = yaw_pitch_deg(zil_lc);
    let (zr_yaw, zr_pit) = yaw_pitch_deg(zil_rc);
    assert!(
        zl_yaw < -46.0 && zl_pit > -14.0 && zl_pit < 5.0,
        "ZIL left mirror must clear -44 deg A-pillar and lift into window (yaw={zl_yaw}, pitch={zl_pit})"
    );
    assert!(
        zr_yaw > 78.0 && zr_pit > -6.0 && zr_pit < -1.0,
        "ZIL right mirror must follow equal-height geometry atan(tan(pitL)*D_L/D_R) inside right window (yaw={zr_yaw}, pitch={zr_pit})"
    );
    let d_l = physical_side_mirror_distance(zil_w, true, false);
    let d_r = physical_side_mirror_distance(zil_w, false, false);
    let expected_zr_pit = (zl_pit.to_radians().tan() * (d_l / d_r))
        .atan()
        .to_degrees();
    assert!(
        (zr_pit - expected_zr_pit).abs() < 1e-3,
        "right mirror pitch must satisfy exact equal-height law tan(pitR)=tan(pitL)*(D_L/D_R)"
    );

    // Narrow passenger cars (`Oka`, `Offroad`): must clear their `-42 deg` left A-pillar.
    let oka_eye = Vec3::new(-0.24, -0.02, 0.54);
    let oka_p0 = Vec3::new(-1.21, 1.08, 0.23);
    let oka_l = resolve_modern_side_mirror_quad(
        oka_p0,
        oka_eye,
        1.40,
        50.0,
        true,
        true,
        720,
        CabinMirrorShell::Cylinder { radius: 2.406 },
        None,
        None,
        None,
    )
    .expect("Oka left quad");
    let oka_lc = center_of(oka_l.glass_corners);
    let (oka_yaw, _) = yaw_pitch_deg(oka_lc);
    assert!(
        oka_yaw < -44.0,
        "Oka left mirror must clear -42 deg left A-pillar (yaw={oka_yaw})"
    );

    // (b) Exact shell locking on Cylinder (`hypot(x, y) == radius`) and Cube (`max(|x|,|y|,|z|) == half_extent`),
    //     and ZERO parallax drift between mirror center and an adjacent shell point under head sway!
    assert!(
        (zil_lc.x.hypot(zil_lc.y) - 1.75).abs() < 1e-4,
        "cylinder mirror center must lie on cab_radius=1.75 (got {})",
        zil_lc.x.hypot(zil_lc.y)
    );
    assert!(
        (oka_lc.x.hypot(oka_lc.y) - 2.406).abs() < 1e-4,
        "Oka mirror center must lie on cab_radius=2.406"
    );
    let zil_cube = CabinMirrorShell::Cube { half_extent: 1.75 };
    let zil_l_cube = resolve_modern_side_mirror_quad(
        zil_p0, zil_eye, zil_w, 60.0, true, false, 1080, zil_cube, None, None, None,
    )
    .expect("ZIL cube left quad");
    let cube_lc = center_of(zil_l_cube.glass_corners);
    let max_c = cube_lc.x.abs().max(cube_lc.y.abs()).max(cube_lc.z.abs());
    assert!(
        (max_c - 1.75).abs() < 1e-4,
        "CubeMap mirror center must lie on cube face half_extent=1.75 (got {max_c})"
    );

    // Verify zero relative drift under head translation `delta_head` against a coincident window point on the shell.
    let proj_mat = build_perspective_proj(1.6, 1.2, false, Some(16.0 / 9.0));
    let project_px = |p: Vec3, head_offset: Vec3| -> (f32, f32) {
        let cam = VisibilityCamera {
            view_mat: Mat3x4::translation(head_offset).inverse(),
            proj_mat,
            viewport_width: 1280,
            viewport_height: 720,
            near_z: 0.05,
            far_z: 50.0,
            has_d3d_device: true,
            ..VisibilityCamera::default()
        };
        let rv = PortalViewState::from_camera(&cam);
        let dvp = rv.to_device_viewport(&rv, [0, 0, 1280, 720]);
        let (v4, _) = build_d3d_camera_matrices(&rv.cam_view_mat, &rv.proj_mat, rv.near_z, None);
        let vx = v4[0] * p.x + v4[4] * p.y + v4[8] * p.z + v4[12];
        let vy = v4[1] * p.x + v4[5] * p.y + v4[9] * p.z + v4[13];
        let vz = v4[2] * p.x + v4[6] * p.y + v4[10] * p.z + v4[14];
        let cx =
            dvp.proj_4x4[0] * vx + dvp.proj_4x4[4] * vy + dvp.proj_4x4[8] * vz + dvp.proj_4x4[12];
        let cy =
            dvp.proj_4x4[1] * vx + dvp.proj_4x4[5] * vy + dvp.proj_4x4[9] * vz + dvp.proj_4x4[13];
        let cw =
            dvp.proj_4x4[3] * vx + dvp.proj_4x4[7] * vy + dvp.proj_4x4[11] * vz + dvp.proj_4x4[15];
        (
            (cx / cw * 0.5 + 0.5) * 1280.0,
            (0.5 - cy / cw * 0.5) * 720.0,
        )
    };
    // Compute cylinder-wall reference point independently of `zil_lc`'s radius so any shell-lock
    // regression produces non-zero drift under sway.
    let d = zil_lc.normalized();
    let shell_window_pt = d * (1.75 / d.x.hypot(d.y));
    // Sway perpendicular to the left-mirror ray so both X and Y shift substantially on screen.
    let sway = Vec3::new(0.08, 0.06, 0.14);
    let (mx0, my0) = project_px(zil_lc, Vec3::ZERO);
    let (mx1, my1) = project_px(zil_lc, sway);
    let (wx0, wy0) = project_px(shell_window_pt, Vec3::ZERO);
    let (wx1, wy1) = project_px(shell_window_pt, sway);
    assert!(
        (mx1 - mx0).abs() > 15.0 && (my1 - my0).abs() > 15.0,
        "sway must visibly shift mirror and window frame (dx={}, dy={})",
        mx1 - mx0,
        my1 - my0
    );
    assert!(((mx1 - wx1) - (mx0 - wx0)).abs() < 1e-3);
    assert!(((my1 - wy1) - (my0 - wy0)).abs() < 1e-3);
    // Contrast: an unlocked mirror at 1.6x depth drifts strongly relative to the shell on the same bump!
    let unlocked_pt = zil_lc * 1.6;
    let (ux0, uy0) = project_px(unlocked_pt, Vec3::ZERO);
    let (ux1, uy1) = project_px(unlocked_pt, sway);
    assert!(
        ((ux1 - wx1) - (ux0 - wx0)).abs() > 8.0 && ((uy1 - wy1) - (uy0 - wy0)).abs() > 8.0,
        "unlocked depth must exhibit measurable sway parallax drift against the cabin shell"
    );

    // (c) Physical distance calibrated to CABINES.B3D L/R window perspective (`~2.5-2.85x` on wide
    //     trucks, `~1.8x` on vans/cars) keeps identical mirrors occupying ~50% of both side windows
    //     across ALL trucks and cars — including Volvo/Offroad where retail `tvCameraPosition1`
    //     sits farther than `tvCameraPosition3`!
    let ang_h_l = zil_l.glass_h / (zil_lc.length() as f32);
    let ang_h_r = zil_r.glass_h / (zil_rc.length() as f32);
    assert!(
        ang_h_l / ang_h_r > 2.85 && ang_h_l / ang_h_r < 3.25,
        "ZIL left mirror must be ~3.0x angularly larger than right to match CABINES.B3D windows (L={ang_h_l}, R={ang_h_r}, ratio={})",
        ang_h_l / ang_h_r
    );
    assert!(
        (zil_l.bezel_u_max - 166.0 / 169.0).abs() < 1e-5,
        "hi-res left bezel must crop retail m16\\mirrlh.msk x=168 garbage line"
    );
    assert!((zil_r.bezel_u_max - 1.0).abs() < 1e-6);
    // Volvo (retail `|p0-ov|=2.68 > |p2-ov|=2.35`) must STILL have a ~2.4x larger left mirror.
    let volvo_eye = Vec3::new(-0.54, 2.05, 0.78);
    let volvo_l = resolve_modern_side_mirror_quad(
        Vec3::new(-2.25, 3.82, 0.10),
        volvo_eye,
        2.47,
        60.0,
        true,
        false,
        1080,
        zil_cyl,
        None,
        None,
        None,
    )
    .expect("Volvo left");
    let volvo_r = resolve_modern_side_mirror_quad(
        Vec3::new(1.60, 2.38, 0.58),
        volvo_eye,
        2.47,
        -60.0,
        false,
        false,
        1080,
        zil_cyl,
        None,
        remapped_retail_mirror_pitch(
            Vec3::new(-2.25, 3.82, 0.10),
            volvo_eye,
            2.47,
            60.0,
            true,
            false,
        ),
        None,
    )
    .expect("Volvo right");
    let volvo_ang_l = volvo_l.glass_h / (center_of(volvo_l.glass_corners).length() as f32);
    let volvo_ang_r = volvo_r.glass_h / (center_of(volvo_r.glass_corners).length() as f32);
    assert!(
        volvo_ang_l / volvo_ang_r > 2.3,
        "Volvo left mirror must stay ~2.4x larger than right despite long retail p0 ray (ratio={})",
        volvo_ang_l / volvo_ang_r
    );

    // `BUS` (`cab=Mercedes`) and `GAZELLE` (`cab=Gazel`) in `category == 0` inherit full-size
    // truck side mirrors from their truck donor cabins (`MERCEDES` / `SOBOL`), while true cars do not.
    let mut catalog = CarTypeCatalog {
        type_groups: [5, 0, 3, 5, 5, 5, 5, 5],
        records: vec![CarTypeRecord::default(); 5],
        cache_valid: true,
    };
    catalog.records[0].cab_cl_name = "Gazel".to_owned();
    catalog.records[1].cab_cl_name = "Mercedes".to_owned();
    catalog.records[2].cab_cl_name = "BMW".to_owned();
    catalog.records[3].cab_cl_name = "Gazel".to_owned(); // SOBOL (cat 1)
    catalog.records[4].cab_cl_name = "Mercedes".to_owned(); // MERCEDES (cat 1)
    assert!(cabin_has_truck_donor(&catalog, "Gazel"));
    assert!(cabin_has_truck_donor(&catalog, "Mercedes"));
    assert!(!cabin_has_truck_donor(&catalog, "BMW"));
    assert!(!cabin_has_truck_donor(&catalog, ""));

    // (d) CubeMap `[MIRROR_L]`/`[MIRROR_R]` overrides, `enabled = false` suppression, and small-width
    //     RTT aspect preservation when `width = 0.04` on `half_extent = 0.5` yields `glass_w < 0.05`.
    let disabled = CubeMapMirrorOverride {
        enabled: false,
        ..CubeMapMirrorOverride::default()
    };
    assert!(
        resolve_modern_side_mirror_quad(
            zil_p2,
            zil_eye,
            zil_w,
            -65.0,
            false,
            false,
            1080,
            zil_cube,
            Some(disabled),
            zil_pit_l,
            None,
        )
        .is_none(),
        "enabled = false must suppress mirror cleanly"
    );
    let compact_ov = CubeMapMirrorOverride {
        enabled: true,
        yaw_deg: Some(-52.0),
        pitch_deg: Some(-6.0),
        width: Some(0.04),
        height: Some(0.12),
        tilt_deg: Some(12.0),
    };
    let compact_q = resolve_modern_side_mirror_quad(
        zil_p0,
        zil_eye,
        zil_w,
        60.0,
        true,
        false,
        1080,
        CabinMirrorShell::Cube { half_extent: 0.5 },
        Some(compact_ov),
        None,
        None,
    )
    .expect("compact CubeMap override quad");
    let compact_c = center_of(compact_q.glass_corners);
    let (ov_yaw, ov_pit) = yaw_pitch_deg(compact_c);
    assert!((ov_yaw - (-52.0)).abs() < 1e-3);
    assert!((ov_pit - (-6.0)).abs() < 1e-3);
    assert!(
        (compact_c
            .x
            .abs()
            .max(compact_c.y.abs())
            .max(compact_c.z.abs())
            - 0.5)
            .abs()
            < 1e-4
    );
    assert!(
        compact_q.glass_w < 0.05,
        "width=0.04 on half_extent=0.5 exercises glass_w < 0.05 (got {})",
        compact_q.glass_w
    );
    let fov_w = (compact_q.glass_h / compact_q.glass_w.max(1e-4)).clamp(0.25, 4.0);
    assert!(
        (fov_w - 3.0).abs() < 1e-4,
        "relaxed phys_w.max(1e-4) denominator must preserve exact 0.12/0.04 = 3.0 aspect (got {fov_w})"
    );

    // (e) Corrupt/wrong-sign/out-of-range neck angles, `lk_y <= 0.1` fallback, and degenerate rays.
    assert_eq!(sanitize_neck_angle_deg(60.0, true), 60.0);
    assert_eq!(sanitize_neck_angle_deg(-60.0, true), 60.0);
    assert_eq!(sanitize_neck_angle_deg(5.0, true), 60.0);
    assert_eq!(sanitize_neck_angle_deg(500.0, true), 60.0);
    assert_eq!(sanitize_neck_angle_deg(f32::NAN, true), 60.0);
    assert_eq!(sanitize_neck_angle_deg(-75.0, false), -75.0);
    assert_eq!(sanitize_neck_angle_deg(75.0, false), -65.0);
    assert_eq!(sanitize_neck_angle_deg(-5.0, false), -65.0);
    assert_eq!(sanitize_neck_angle_deg(-300.0, false), -65.0);
    assert_eq!(sanitize_neck_angle_deg(f32::INFINITY, false), -65.0);

    let behind = Vec3::new(0.0, -2.0, -0.5);
    assert_eq!(
        remap_retail_mirror_ray(behind, 60.0),
        behind,
        "lk_y <= 0.1 must fall back to raw eye_to_mirror"
    );
    let zero_out = side_mirror_outward_offset(false, zil_w);
    assert!(
        resolve_modern_side_mirror_quad(
            Vec3::new(zero_out, 0.0, 0.0),
            Vec3::ZERO,
            zil_w,
            60.0,
            true,
            false,
            1080,
            zil_cyl,
            None,
            None,
            None,
        )
        .is_none(),
        "zero ray must return None instead of placing mirror at eye origin"
    );
    assert!(
        resolve_modern_side_mirror_quad(
            Vec3::new(f32::NAN, 1.0, 0.0),
            Vec3::ZERO,
            zil_w,
            60.0,
            true,
            false,
            1080,
            zil_cyl,
            None,
            None,
            None,
        )
        .is_none(),
        "NaN ray must return None"
    );

    // Extreme CubeMap yaw/tilt overrides must never collapse edge-on or flip left-to-right.
    for (is_left, yaw_deg, tilt_deg) in [(false, 120.0_f32, 18.0_f32), (true, -50.0, -50.0)] {
        let ov = CubeMapMirrorOverride {
            enabled: true,
            yaw_deg: Some(yaw_deg),
            pitch_deg: Some(0.0),
            width: None,
            height: None,
            tilt_deg: Some(tilt_deg),
        };
        let q = resolve_modern_side_mirror_quad(
            zil_p0,
            zil_eye,
            zil_w,
            60.0,
            is_left,
            false,
            1080,
            zil_cube,
            Some(ov),
            None,
            None,
        )
        .expect("extreme override quad");
        let qc = center_of(q.glass_corners);
        let anchor_yaw = qc.x.atan2(qc.y);
        let r_cam = Vec3::new(anchor_yaw.cos(), -anchor_yaw.sin(), 0.0);
        let r_quad = Vec3::new(
            q.glass_corners[1][0] - q.glass_corners[0][0],
            q.glass_corners[1][1] - q.glass_corners[0][1],
            0.0,
        )
        .normalized();
        let facing_dot = r_quad.x * r_cam.x + r_quad.y * r_cam.y;
        assert!(
            facing_dot >= 75.0_f32.to_radians().cos() - 1e-4,
            "mirror quad must stay front-facing (is_left={is_left}, yaw={yaw_deg}, tilt={tilt_deg}, dot={facing_dot})"
        );
    }

    // Invalid/zero/infinite base vehicle rays paired with full yaw+pitch override without explicit
    // width/height still use finite physical cab distance (never blow up 7x or collapse to 0x0).
    let full_dir_ov = CubeMapMirrorOverride {
        enabled: true,
        yaw_deg: Some(-48.0),
        pitch_deg: Some(-8.0),
        width: None,
        height: None,
        tilt_deg: None,
    };
    let expected_phys_d = physical_side_mirror_distance(zil_w, true, false);
    for bad_pt in [
        Vec3::new(zero_out, 0.0, 0.0),
        Vec3::new(f32::NAN, 1.0, 0.0),
        Vec3::new(f32::INFINITY, 1.0, 0.0),
    ] {
        let q = resolve_modern_side_mirror_quad(
            bad_pt,
            zil_eye,
            zil_w,
            60.0,
            true,
            false,
            1080,
            zil_cube,
            Some(full_dir_ov),
            None,
            None,
        )
        .expect("full yaw+pitch override with bad base ray");
        let sd = center_of(q.glass_corners).length() as f32;
        assert!((q.glass_w - 0.18 * (sd / expected_phys_d)).abs() < 1e-4);
        assert!((q.glass_h - 0.44 * (sd / expected_phys_d)).abs() < 1e-4);
    }

    // Manual `[MIRROR_L]`/`[MIRROR_R]` `yaw_deg`/`pitch_deg` overrides must remain authoritative
    // and never be nudged by `CabinWindowMap`, even if the target cell is opaque.
    let mut opaque_with_hole = openkor_render::CabinWindowMap::new_opaque();
    for pb in 25..45 {
        for yb in 30..60 {
            opaque_with_hole.set_clear(yb, pb, true);
        }
    }
    let q_manual = resolve_modern_side_mirror_quad(
        zil_p0,
        zil_eye,
        zil_w,
        60.0,
        true,
        false,
        1080,
        zil_cube,
        Some(full_dir_ov),
        None,
        Some(&opaque_with_hole),
    )
    .expect("manual override quad with window map");
    let mc = center_of(q_manual.glass_corners);
    let my = mc.x.atan2(mc.y).to_degrees();
    let mp = mc.z.atan2(mc.x.hypot(mc.y)).to_degrees();
    assert!((my - (-48.0)).abs() < 1e-2, "manual yaw overridden: {my}");
    assert!((mp - (-8.0)).abs() < 1e-2, "manual pitch overridden: {mp}");

    // (f) Classic `side_mirror_outward_offset` stays bit-identical.
    assert!((side_mirror_outward_offset(true, 1.8) - 0.04).abs() < 1e-6);
}

#[test]
fn retail_cabin_window_map_clears_peterbilt_international_mack_bus_and_gazelle_mirrors() {
    use super::renderer::{
        CabinMirrorShell, build_retail_cabin_window_map, cabin_has_truck_donor,
        inspect_retail_cylinder_cabin, physical_side_mirror_distance, remapped_retail_mirror_pitch,
        resolve_modern_side_mirror_quad, sanitize_neck_angle_deg,
        side_mirror_angular_half_extents_deg,
    };
    use openkor_render::SceneAssetBank;
    use openkor_scene::SceneGraph;
    use openkor_vfs::HostFs;
    use openkor_world::catalog::CarTypeCatalog;

    let gdir = std::env::var_os("OPENKOR_GAME_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(game_dir);
    if !gdir.join("COMMON/CABINES.B3D").is_file() {
        return;
    }
    let vfs = HostFs::with_root(&gdir);
    let cab_b3d = vfs.read("COMMON/CABINES.B3D").expect("CABINES.B3D");
    let cab_res = vfs.read("COMMON/CABINES.RES").expect("CABINES.RES");
    let mut graph = SceneGraph::new();
    let cluster = graph
        .load_cluster_bytes("CABINES", &cab_b3d, Some(&cab_res), None)
        .expect("load CABINES cluster");
    let mut assets = SceneAssetBank::new();
    assets
        .register_cluster_from_vfs(cluster, &vfs, "COMMON/CABINES.RES", true)
        .expect("register CABINES.RES");

    let tech_bytes = vfs.read("vehicle.tech").expect("vehicle.tech");
    let catalog = CarTypeCatalog::parse_vehicle_tech(&tech_bytes).expect("parse vehicle.tech");

    let center_of = |corners: [[f32; 3]; 4]| -> Vec3 {
        let mut s = [0.0_f32; 3];
        for c in &corners {
            s[0] += c[0] * 0.25;
            s[1] += c[1] * 0.25;
            s[2] += c[2] * 0.25;
        }
        Vec3::new(s[0], s[1], s[2])
    };

    let mut checked_vehicles = 0usize;
    for (idx, rec) in catalog.records.iter().enumerate() {
        let cab_prefix = rec.cab_cl_name.trim();
        if cab_prefix.is_empty() {
            continue;
        }
        let cab_node_name = format!("{cab_prefix}Cab");
        let Some(cab_root) = graph.find_by_name(&cab_node_name) else {
            continue;
        };
        let (Some(p0_arr), Some(p2_arr)) = (rec.point(0), rec.point(2)) else {
            continue;
        };
        let info = inspect_retail_cylinder_cabin(&graph, cab_root);
        let wm =
            build_retail_cabin_window_map(&graph, cab_root, info.cab_radius, &assets, Some(&vfs))
                .unwrap_or_else(|| panic!("missing window map for {cab_node_name}"));

        // Approximate retail eye after `av_sink` using wheel rest height.
        let rest_z = rec.wheel_mounts_424[0][2] - rec.wheel_radius;
        let h = rec.cg_offset_396[2] - rest_z;
        let drop = if h <= 1.5 {
            0.0
        } else if h >= 3.0 {
            1.0
        } else {
            (h - 1.5) * (2.0 / 3.0)
        };
        let eye = Vec3::new(
            rec.cg_offset_396[0],
            rec.cg_offset_396[1],
            rec.cg_offset_396[2] - drop,
        );
        let p0 = Vec3::new(p0_arr[0], p0_arr[1], p0_arr[2]);
        let p2 = Vec3::new(p2_arr[0], p2_arr[1], p2_arr[2]);
        let nl = sanitize_neck_angle_deg(rec.gauge_params_2056[15], true);
        let nr = sanitize_neck_angle_deg(rec.gauge_params_2056[21], false);
        let cat0 = catalog.category_of(idx as i32) == Some(0);
        let passenger = cat0 && !cabin_has_truck_donor(&catalog, cab_prefix);
        let shell = CabinMirrorShell::Cylinder {
            radius: info.cab_radius,
        };
        let pit_l = remapped_retail_mirror_pitch(p0, eye, rec.bbox_size[0], nl, true, passenger);
        let q_l_raw = resolve_modern_side_mirror_quad(
            p0,
            eye,
            rec.bbox_size[0],
            nl,
            true,
            passenger,
            1080,
            shell,
            None,
            None,
            None,
        )
        .expect("raw left mirror quad");
        let q_r_raw = resolve_modern_side_mirror_quad(
            p2,
            eye,
            rec.bbox_size[0],
            nr,
            false,
            passenger,
            1080,
            shell,
            None,
            pit_l,
            None,
        )
        .expect("raw right mirror quad");
        let q_l = resolve_modern_side_mirror_quad(
            p0,
            eye,
            rec.bbox_size[0],
            nl,
            true,
            passenger,
            1080,
            shell,
            None,
            None,
            Some(&wm),
        )
        .expect("left mirror quad");
        let q_r = resolve_modern_side_mirror_quad(
            p2,
            eye,
            rec.bbox_size[0],
            nr,
            false,
            passenger,
            1080,
            shell,
            None,
            pit_l,
            Some(&wm),
        )
        .expect("right mirror quad");

        // Already-clear mirrors must remain untouched; blocked ones must clear to >=85%.
        for (side_name, q_raw, q, is_left) in
            [("L", q_l_raw, q_l, true), ("R", q_r_raw, q_r, false)]
        {
            let c_raw = center_of(q_raw.glass_corners);
            let y_raw = c_raw.x.atan2(c_raw.y).to_degrees();
            let p_raw = c_raw.z.atan2(c_raw.x.hypot(c_raw.y)).to_degrees();
            let c = center_of(q.glass_corners);
            let y_deg = c.x.atan2(c.y).to_degrees();
            let p_deg = c.z.atan2(c.x.hypot(c.y)).to_degrees();
            let d = physical_side_mirror_distance(rec.bbox_size[0], is_left, passenger);
            let (hw_deg, hh_deg) = side_mirror_angular_half_extents_deg(
                y_raw.to_radians(),
                d,
                is_left,
                passenger,
                None,
            );
            let vis_raw = wm.box_visibility(y_raw, p_raw, hw_deg, hh_deg);
            let vis = wm.box_visibility(y_deg, p_deg, hw_deg, hh_deg);
            if vis_raw >= 0.90 {
                assert!(
                    (y_deg - y_raw).abs() < 1e-3 && (p_deg - p_raw).abs() < 1e-3,
                    "{} ({cab_node_name}) {side_name} already clear ({:.0}%) must not shift",
                    rec.tech_name,
                    vis_raw * 100.0
                );
            }
            assert!(
                vis >= 0.85,
                "{} ({cab_node_name}) {side_name} mirror must clear A-pillar/frame (raw yaw={y_raw:.1}, pitch={p_raw:.1}, vis={:.0}% -> yaw={y_deg:.1}, pitch={p_deg:.1}, vis={:.0}%)",
                rec.tech_name,
                vis_raw * 100.0,
                vis * 100.0
            );
        }
        checked_vehicles += 1;
    }
    assert!(
        checked_vehicles >= 28,
        "expected >= 28 retail vehicles with cabins, checked {checked_vehicles}"
    );
}

fn build_synthetic_test_cabin_glb() -> Vec<u8> {
    // Minimal valid GLB v2 in glTF Y-up space with:
    // - `CabBody`: opaque dark-slate dashboard box in front of driver (+Y in Z-up -> -Z in glTF)
    // - `MirrorGlassL` / `MirrorGlassR`: left & right RTT mirror quads
    // - `Glass`: translucent windshield rain quad
    // - `Wheel`, `Speed`, `Wiper0`, `Indicator_headlights`
    let mut bin: Vec<u8> = Vec::new();
    let push_f32 = |buf: &mut Vec<u8>, vals: &[f32]| {
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    };
    let push_u16 = |buf: &mut Vec<u8>, vals: &[u16]| {
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    };
    let pad4 = |buf: &mut Vec<u8>| {
        while !buf.len().is_multiple_of(4) {
            buf.push(0);
        }
    };

    // Single reusable unit quad facing +Z (in glTF Y-up: x in [-0.5,0.5], y in [-0.5,0.5], z = 0).
    let pos_off = bin.len();
    push_f32(
        &mut bin,
        &[
            -0.5, 0.5, 0.0, 0.5, 0.5, 0.0, -0.5, -0.5, 0.0, 0.5, -0.5, 0.0,
        ],
    );
    let pos_len = bin.len() - pos_off;

    let norm_off = bin.len();
    push_f32(
        &mut bin,
        &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
    );
    let norm_len = bin.len() - norm_off;

    let uv_off = bin.len();
    push_f32(&mut bin, &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    let uv_len = bin.len() - uv_off;

    let idx_off = bin.len();
    push_u16(&mut bin, &[0, 2, 1, 1, 2, 3]);
    let idx_len = bin.len() - idx_off;
    pad4(&mut bin);

    // glTF Y-up -> OpenKOR Z-up via R_x(+90): (x, y, z)_gltf -> (x, -z, y)_zup.
    // So z_gltf = -1.2 places mesh at +1.2 m forward in cab space!
    let json_str = format!(
        r#"{{
  "asset": {{"version": "2.0"}},
  "scene": 0,
  "scenes": [{{"nodes": [0, 1, 2, 3, 4, 5, 6]}}],
  "nodes": [
    {{"name": "CabBody", "mesh": 0, "translation": [0.0, -0.35, -1.10], "scale": [1.6, 0.55, 1.0]}},
    {{"name": "MirrorGlassL", "mesh": 1, "translation": [-0.95, 0.05, -1.05], "scale": [0.18, 0.44, 1.0]}},
    {{"name": "MirrorGlassR", "mesh": 1, "translation": [0.95, 0.05, -1.05], "scale": [0.18, 0.44, 1.0]}},
    {{"name": "Glass", "mesh": 1, "translation": [0.0, 0.15, -1.15], "scale": [1.4, 0.6, 1.0]}},
    {{"name": "Wheel", "mesh": 0, "translation": [0.0, -0.25, -0.65], "scale": [0.35, 0.35, 1.0]}},
    {{"name": "Wiper0", "mesh": 0, "translation": [0.0, -0.10, -1.14], "scale": [0.04, 0.40, 1.0]}},
    {{"name": "Indicator_headlights", "mesh": 2, "translation": [-0.20, -0.20, -1.08], "scale": [0.05, 0.05, 1.0]}}
  ],
  "materials": [
    {{"name": "DashMat", "doubleSided": true, "pbrMetallicRoughness": {{"baseColorFactor": [0.22, 0.24, 0.28, 1.0], "roughnessFactor": 0.78, "metallicFactor": 0.05}}, "emissiveFactor": [0.25, 0.20, 0.08]}},
    {{"name": "GlassMat", "doubleSided": true, "pbrMetallicRoughness": {{"baseColorFactor": [1.0, 1.0, 1.0, 1.0]}}}},
    {{"name": "IndMat", "doubleSided": true, "pbrMetallicRoughness": {{"baseColorFactor": [0.1, 0.95, 0.2, 1.0]}}, "emissiveFactor": [0.1, 1.0, 0.2]}}
  ],
  "meshes": [
    {{"primitives": [{{"attributes": {{"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}}, "indices": 3, "material": 0}}]}},
    {{"primitives": [{{"attributes": {{"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}}, "indices": 3, "material": 1}}]}},
    {{"primitives": [{{"attributes": {{"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}}, "indices": 3, "material": 2}}]}}
  ],
  "buffers": [{{"byteLength": {}}}],
  "bufferViews": [
    {{"buffer": 0, "byteOffset": {}, "byteLength": {}}},
    {{"buffer": 0, "byteOffset": {}, "byteLength": {}}},
    {{"buffer": 0, "byteOffset": {}, "byteLength": {}}},
    {{"buffer": 0, "byteOffset": {}, "byteLength": {}}}
  ],
  "accessors": [
    {{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-0.5, -0.5, 0.0], "max": [0.5, 0.5, 0.0]}},
    {{"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"}},
    {{"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"}},
    {{"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"}}
  ]
}}"#,
        bin.len(),
        pos_off,
        pos_len,
        norm_off,
        norm_len,
        uv_off,
        uv_len,
        idx_off,
        idx_len
    );
    let mut json_bytes = json_str.into_bytes();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);
    glb
}

#[test]
fn modern_3d_glb_zil_cabin_mirrors_custom_hemi_hood_tearoff_rain_gate_reload_and_classic_teardown()
{
    let dir = std::env::var_os("OPENKOR_GAME_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(game_dir);
    if !dir.join("COMMON").join("CABINES.B3D").is_file()
        || !dir.join("ENV").join("ap.b3d").is_file()
    {
        return;
    }
    let Ok(mut engine) = RenderEngine::new_offscreen(RenderConfig {
        width: 640,
        height: 360,
        ..RenderConfig::default()
    }) else {
        return;
    };

    // Layer synthetic 3D ZIL cabin mod over retail game directory (`Vfs` overlay).
    let overlay = openkor_vfs::MemoryVfs::new();
    let glb = build_synthetic_test_cabin_glb();
    let ini = b"[CABIN]\nschema_version = 1\nmodel = cabin.glb\n[CAMERA]\nmax_yaw_deg = 180\nmax_pitch_up_deg = 55\nmax_pitch_down_deg = 65\n[LIGHTING]\ninterior_light = true\nbacklight_gain = 1.5\n[HOOD]\nmode = retail_b3d\n[WIPERS]\nmode = glb\n";
    overlay.create_dir_all("cabins/Zil").unwrap();
    overlay.write("cabins/Zil/cabin.glb", &glb).unwrap();
    overlay.write("cabins/Zil/cabin.ini", ini).unwrap();
    let layered =
        openkor_vfs::OverlayVfs::new(vec![Arc::new(overlay)], Arc::new(HostFs::with_root(&dir)));
    let vfs_mod: Arc<dyn Vfs> = Arc::new(layered);
    let vfs_stock: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));

    let make_cfg = || LiveGameConfig {
        silent_audio: true,
        music_enabled: false,
        enable_movies: false,
        ..LiveGameConfig::default()
    };
    let mut live = LiveGameSession::open(vfs_mod, make_cfg()).expect("open mod session");
    let mut stock = LiveGameSession::open(vfs_stock, make_cfg()).expect("open stock session");

    live.step_one_fixed_frame();
    stock.step_one_fixed_frame();

    // 1. Modern High preset: loads 3D ZIL cabin, allocates side-mirror RTTs, skips 2D side-mirror overlays.
    live.renderer.classic_mode = false;
    live.renderer.graphics_preset = openkor_ui::GraphicsPreset::High;
    live.renderer.clustered_lighting = true;
    let batches = live
        .render(&mut engine, 1.0)
        .expect("modern 3D cabin render");
    assert!(batches > 0);
    assert!(
        live.renderer.cabin_3d.has_active_cabin(),
        "3D ZIL .glb cabin must load in Modern mode"
    );
    assert!(
        engine.has_side_mirror_targets(),
        "Pass 1.5 must allocate 3D side-mirror RTT targets in Modern mode"
    );
    assert!(
        live.renderer.last_side_mirrors.is_empty(),
        "Modern 3D mirrors must not push 2D HUD side-mirror overlays"
    );
    let zil_hybrid = live
        .renderer
        .cab_hybrid_roots_cache
        .values()
        .next()
        .expect("hybrid retail_b3d roots cache must be populated for ZilCab");
    assert!(
        !zil_hybrid.0.is_empty(),
        "retail ZilCab must resolve hybrid hood root (Instance -> ZilCapot)"
    );
    assert!(
        !zil_hybrid.1.is_empty(),
        "retail ZilCab must resolve hybrid wiper roots (Instance -> Wiper)"
    );

    // 2. Custom preset with clustered_lighting = false must still render .glb cabin via ForwardHemi.
    live.renderer.graphics_preset = openkor_ui::GraphicsPreset::Custom;
    live.renderer.clustered_lighting = false;
    let custom_batches = live
        .render(&mut engine, 1.0)
        .expect("custom ForwardHemi 3D cabin render");
    assert!(custom_batches > 0);

    // 3. Looking 180 deg rearward freezes initial raindrop glass_env.txr capture; looking forward seeds it.
    live.windscreen.reset();
    live.renderer.cam_feel.cab_mouse_yaw = core::f32::consts::PI;
    for _ in 0..8 {
        let _ = live
            .windscreen
            .step(1.0 / 30.0, 0.95, false, 10.0, 0.0, true);
    }
    assert!(live.windscreen.show_glass());
    let _ = live.render(&mut engine, 1.0).expect("rearward rain render");
    assert!(
        !live.windscreen.has_env_capture(),
        "looking 180 deg rearward must freeze glass_env.txr seeding"
    );
    live.renderer.cam_feel.cab_mouse_yaw = 0.0;
    let _ = live.render(&mut engine, 1.0).expect("forward rain render");
    assert!(
        live.windscreen.has_env_capture(),
        "returning to forward view must seed glass_env.txr cleanly"
    );

    // 4. Hybrid retail_b3d hood tear-off (DamageFCKey slot 2) renders cleanly without mutating SceneGraph.
    if let Some(pcar) = live
        .host
        .world
        .core
        .player_view
        .validated_player_car(&live.host.world.core.vehicles)
        && let Some(body_id) = live.host.world.core.vehicles.get(pcar).map(|v| v.body)
        && let Some(body) = live.host.world.core.fleet.get_mut(body_id)
        && let Some(hood_slot) = body.damage_slots.get_mut(1)
    {
        hood_slot.progress.step = hood_slot.progress.max_step;
    }
    let _ = live
        .render(&mut engine, 1.0)
        .expect("hybrid retail_b3d torn-off hood render");

    // 5. Global Ctrl+F5 dispatches DevReloadMaterials and reloads cabin_3d cleanly; bare F5 does not.
    let vfs_arc = Arc::clone(&live.host.env.vfs);
    let snap = live.build_hud_snapshot();
    let (_, bare_f5_acts) = live.ui.handle_input(
        &UiInputEvent::Key {
            key: UiKey::F5,
            vk: 0x74,
            pressed: true,
            shift: false,
            ctrl: false,
        },
        640,
        360,
        &snap,
        vfs_arc.as_ref(),
    );
    assert!(
        !bare_f5_acts
            .iter()
            .any(|a| matches!(a, UiAction::DevReloadMaterials)),
        "bare F5 must remain CB Radio and never reload materials/cabin"
    );
    let (_, ctrl_f5_acts) = live.ui.handle_input(
        &UiInputEvent::Key {
            key: UiKey::F5,
            vk: 0x74,
            pressed: true,
            shift: false,
            ctrl: true,
        },
        640,
        360,
        &snap,
        vfs_arc.as_ref(),
    );
    assert!(
        ctrl_f5_acts
            .iter()
            .any(|a| matches!(a, UiAction::DevReloadMaterials)),
        "Ctrl+F5 must dispatch DevReloadMaterials globally"
    );
    live.execute_ui_actions(ctrl_f5_acts);
    assert!(live.pending_reload_materials);
    let tex_before = live.renderer.cabin_3d.active_texture_count();
    let _ = live.render(&mut engine, 1.0).expect("post-reload render");
    assert!(!live.pending_reload_materials);
    assert!(live.renderer.cabin_3d.has_active_cabin());
    assert_eq!(live.renderer.cabin_3d.active_texture_count(), tex_before);

    // 6. Modern -> Classic teardown immediately destroys cabin_3d + side-mirror RTT targets.
    live.execute_ui_actions(vec![UiAction::SetOpenKorGraphics {
        preset: openkor_ui::GraphicsPreset::Classic,
        msaa_samples: 1,
        render_scale: 1.0,
        auto_render_scale: false,
        no_lod: false,
        draw_distance_scale: 1.0,
        clustered_lighting: false,
        shadows: openkor_ui::ShadowQuality::Off,
        reflections: openkor_ui::ReflectionQuality::Off,
        bloom: false,
        ao: false,
        fxaa: false,
        atmospheric_fog: false,
        tire_smoke: false,
    }]);
    let _ = live
        .render(&mut engine, 1.0)
        .expect("classic fallback render");
    assert!(
        !live.renderer.cabin_3d.has_active_cabin(),
        "Classic preset must immediately unload cabin_3d"
    );
    assert_eq!(live.renderer.cabin_3d.active_texture_count(), 0);
    assert!(
        !engine.has_side_mirror_targets(),
        "Classic preset must immediately destroy side-mirror RTT targets"
    );

    // 7. Oracle/simulation invariance: player vehicle world pos remains bit-identical to stock!
    assert_eq!(
        live.player_truck_world_pos().x.to_bits(),
        stock.player_truck_world_pos().x.to_bits(),
        "3D cabin + 3D RTT side mirrors must never perturb simulation state"
    );
    assert_eq!(
        live.player_truck_world_pos().y.to_bits(),
        stock.player_truck_world_pos().y.to_bits()
    );
    assert_eq!(
        live.player_truck_world_pos().z.to_bits(),
        stock.player_truck_world_pos().z.to_bits()
    );
}

#[test]
#[ignore = "Manual visual dump of Stage 2 3D ZIL cabin mod on local Metal/Vulkan GPU"]
fn dump_stage2_3d_zil_cabin_screenshots() {
    let Some(game_dir) = std::env::var_os("OPENKOR_GAME_DIR").map(std::path::PathBuf::from) else {
        return;
    };
    let Some(mod_dir) = std::env::var_os("OPENKOR_MOD_DIR").map(std::path::PathBuf::from) else {
        return;
    };
    let out_dir = std::env::var_os("OPENKOR_CABIN_DUMP_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("openkor_zil_3d_cabin_dumps"));
    std::fs::create_dir_all(&out_dir).expect("create dump dir");

    let vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::OverlayVfs::new(
        vec![Arc::new(HostFs::with_root(&mod_dir))],
        Arc::new(HostFs::with_root(&game_dir)),
    ));
    let mut live = LiveGameSession::open(
        vfs,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("open live session with Stage 2 ZIL mod");
    let (w, h) = (1280u32, 720u32);
    let mut engine = RenderEngine::new_offscreen(RenderConfig {
        width: w,
        height: h,
        ..RenderConfig::default()
    })
    .expect("offscreen Metal engine");
    engine.set_shadow_quality(openkor_render::ShadowQuality::High);
    engine.set_reflection_quality(openkor_render::ReflectionQuality::High);
    engine.set_bloom_enabled(true);
    engine.set_atmospheric_fog_enabled(true);
    live.renderer.classic_mode = false;
    live.renderer.graphics_preset = openkor_ui::GraphicsPreset::High;
    live.renderer.clustered_lighting = true;
    live.renderer.shadow_quality = openkor_render::ShadowQuality::High;
    live.renderer.reflection_quality = openkor_render::ReflectionQuality::High;
    live.renderer.atmospheric_fog_enabled = true;
    live.renderer.show_mirror = false; // hide 2D top mirror to inspect full 3D cab clearly
    live.step_one_fixed_frame();

    let mut rgba = vec![0u8; (w as usize) * (h as usize) * 4];
    let mut save_shot = |live: &mut LiveGameSession, engine: &mut RenderEngine, name: &str| {
        for _ in 0..2 {
            let _ = live.render(engine, 1.0).expect("render shot");
        }
        engine
            .readback(
                openkor_render::ReadbackSource::Scene,
                None,
                &mut rgba,
                w,
                h,
                (w as usize) * 4,
                openkor_render::ReadbackFormat::Rgba8,
            )
            .expect("readback");
        let png = openkor_formats::png::encode_rgb_png(w, h, &rgba).expect("encode png");
        std::fs::write(out_dir.join(name), png).expect("write png");
    };

    // 1. Forward day view (12:00)
    live.host.world.core.weather.dev_set_hour(12.0);
    live.step_one_fixed_frame();
    live.renderer.cam_feel.cab_mouse_yaw = 0.0;
    live.renderer.cam_feel.cab_mouse_pitch = 0.0;
    save_shot(&mut live, &mut engine, "01_forward_day.png");
    assert!(
        live.renderer.cabin_3d.has_active_cabin(),
        "Stage 2 ZIL .glb cabin must be active"
    );

    // 2. Turned left toward 3D left mirror (+42 deg)
    live.renderer.cam_feel.cab_mouse_yaw = 42.0_f32.to_radians();
    live.renderer.cam_feel.cab_mouse_pitch = -4.0_f32.to_radians();
    save_shot(&mut live, &mut engine, "02_left_mirror_turn.png");

    // 3. Heavy rain + 3 wipers mid-sweep
    live.renderer.cam_feel.cab_mouse_yaw = 0.0;
    live.renderer.cam_feel.cab_mouse_pitch = 0.0;
    live.windscreen.reset();
    live.windscreen.wipers_off = 0;
    for _ in 0..38 {
        let _ = live
            .windscreen
            .step(1.0 / 30.0, 0.96, false, 10.0, 14.0, true);
    }
    save_shot(&mut live, &mut engine, "03_rain_3_wipers.png");

    // 4. Night backlighting + headlights ON (23:00)
    live.windscreen.reset();
    live.host.world.core.weather.dev_set_hour(23.0);
    live.step_one_fixed_frame();
    if let Some(pcar) = live
        .host
        .world
        .core
        .player_view
        .validated_player_car(&live.host.world.core.vehicles)
        && let Some(v) = live.host.world.core.vehicles.get_mut(pcar)
    {
        v.sync.flags_20920 = 1;
    }
    save_shot(&mut live, &mut engine, "04_night_backlight.png");

    // 5. Looking down at 3D driver seat, floor, pedals, and shifter (day)
    live.host.world.core.weather.dev_set_hour(12.0);
    live.step_one_fixed_frame();
    live.renderer.cam_feel.cab_mouse_yaw = -18.0_f32.to_radians();
    live.renderer.cam_feel.cab_mouse_pitch = -55.0_f32.to_radians();
    save_shot(&mut live, &mut engine, "05_down_seat_pedals.png");

    // 6. Looking 180 deg rearward at closed 3D rear cab wall + transparent rear window
    live.renderer.cam_feel.cab_mouse_yaw = core::f32::consts::PI;
    live.renderer.cam_feel.cab_mouse_pitch = 0.0;
    save_shot(&mut live, &mut engine, "06_rear_180_window.png");

    // 7. Turned right toward 3D right mirror (-62 deg)
    live.renderer.cam_feel.cab_mouse_yaw = -62.0_f32.to_radians();
    live.renderer.cam_feel.cab_mouse_pitch = -2.0_f32.to_radians();
    save_shot(&mut live, &mut engine, "07_right_mirror_turn.png");
}

#[test]
fn modular_vehicle_classic_override_and_paired_cabin_resolution() {
    use openkor_vfs::{MemoryVfs, Vfs};
    use openkor_world::catalog::{CarTypeCatalog, CarTypeRecord};
    use openkor_world::mod_vehicles::discover_and_register_mod_vehicles;

    let build_glb = || {
        let mut bin = Vec::<u8>::new();
        for v in [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for f in v {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        let idx_off = bin.len();
        for i in [0u16, 1, 2] {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"name":"Hull","mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1}}]}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}},{{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":36}},{{"buffer":0,"byteOffset":{idx_off},"byteLength":6}}],"buffers":[{{"byteLength":{}}}]}}"#,
            bin.len()
        );
        let mut jb = json.into_bytes();
        while !jb.len().is_multiple_of(4) {
            jb.push(b' ');
        }
        let total = 12 + 8 + jb.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total);
        glb.extend_from_slice(&0x4654_6C67_u32.to_le_bytes());
        glb.extend_from_slice(&2_u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes());
        glb.extend_from_slice(&jb);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942_u32.to_le_bytes());
        glb.extend_from_slice(&bin);
        glb
    };

    let glb = build_glb();
    let vfs: Arc<dyn Vfs> = Arc::new(MemoryVfs::new());
    vfs.create_dir_all("vehicles/Zil").unwrap();
    vfs.create_dir_all("vehicles/scania_r500").unwrap();
    vfs.write(
        "vehicles/Zil/vehicle.ini",
        b"[VEHICLE]\nschema_version = 1\ninherit = Zil\ncategory = lorry\n",
    )
    .unwrap();
    vfs.write("vehicles/Zil/exterior.glb", &glb).unwrap();
    vfs.write(
        "vehicles/scania_r500/vehicle.ini",
        b"[VEHICLE]\nschema_version = 1\ninherit = Zil\ncategory = tractor\n",
    )
    .unwrap();
    vfs.write("vehicles/scania_r500/exterior.glb", &glb)
        .unwrap();
    vfs.write("vehicles/scania_r500/cabin.glb", &glb).unwrap();

    let mut host = NativeWorldHost::new(Arc::clone(&vfs));
    let zil = CarTypeRecord {
        type_name: "Zil".to_owned(),
        cab_cl_name: "Zil".to_owned(),
        category: 1,
        ..CarTypeRecord::default()
    };
    let mut records = vec![CarTypeRecord::default(); 80];
    records[0] = zil;
    host.world.core.catalog.types = CarTypeCatalog {
        type_groups: [1, 0, 0, 1, 1, 1, 1, 1],
        records,
        cache_valid: true,
    };
    host.mod_vehicles =
        discover_and_register_mod_vehicles(vfs.as_ref(), &mut host.world.core.catalog);

    let mut renderer = LiveWorldRenderer::new(true);
    // Modern mode: both retail override (car_type=0) and added mod (car_type=1) resolve active.
    renderer.classic_mode = false;
    assert_eq!(
        renderer
            .active_mod_vehicle_entry(&host, 0)
            .map(|e| e.id.as_str()),
        Some("Zil")
    );
    assert_eq!(
        renderer
            .active_mod_vehicle_entry(&host, 1)
            .map(|e| e.id.as_str()),
        Some("scania_r500")
    );

    // Classic mode: retail override restores vanilla B3D (`None`), while added mod stays active!
    renderer.classic_mode = true;
    assert!(renderer.active_mod_vehicle_entry(&host, 0).is_none());
    assert_eq!(
        renderer
            .active_mod_vehicle_entry(&host, 1)
            .map(|e| e.id.as_str()),
        Some("scania_r500")
    );
}

#[test]
fn widescreen_cab_look_clamps_discrete_and_combined_yaw_without_double_stacking() {
    use super::config::{
        CabLookLimits, CameraFeelState, cab_safe_look_bounds_for_walls, discrete_cab_look_yaw,
        discrete_cab_look_yaw_clamped,
    };

    let zil_walls = (115.0_f32.to_radians(), 115.0_f32.to_radians()); // 118° - 3° margin
    let gazel_walls = (112.7_f32.to_radians(), 112.7_f32.to_radians()); // 115.7° - 3° margin
    let xpyr = 1.6_f32;

    // 1. Measured ZIL wall on 16:9 gives natural ~68.1° glance (not prematurely capped at 60.2°).
    let aspect_16_9 = 16.0_f32 / 9.0;
    let half_hfov_16_9 = (xpyr * 0.5 * (aspect_16_9 / (4.0 / 3.0))).atan();
    let (min_16_9, max_16_9, _, _) =
        cab_safe_look_bounds_for_walls(xpyr, aspect_16_9, zil_walls.0, zil_walls.1);
    assert!(
        max_16_9 > 65.0_f32.to_radians() && max_16_9 < 70.0_f32.to_radians(),
        "expected ~68.1° safe yaw on 16:9 ZilCab, got {}°",
        max_16_9.to_degrees()
    );
    assert!(
        max_16_9 + half_hfov_16_9 <= zil_walls.0 + 1e-4,
        "16:9 outer frustum edge must stay inside measured ZIL wall"
    );
    assert!((min_16_9 + max_16_9).abs() < 1e-5);

    // 2. Narrowest GazelCab on 21:9 also keeps outer frustum strictly inside wall.
    let aspect_21_9 = 21.0_f32 / 9.0;
    let half_hfov_21_9 = (xpyr * 0.5 * (aspect_21_9 / (4.0 / 3.0))).atan();
    let d_left_21_9 = discrete_cab_look_yaw_clamped(2, xpyr, aspect_21_9, Some(gazel_walls), true);
    assert!(
        d_left_21_9 + half_hfov_21_9 <= gazel_walls.0 + 1e-4,
        "21:9 discrete +90° must clamp inside Gazel wall"
    );

    // 3. 4:3 and Classic preserve exact retail ±90°.
    assert_eq!(
        discrete_cab_look_yaw_clamped(2, xpyr, 4.0 / 3.0, Some(zil_walls), true),
        discrete_cab_look_yaw(2)
    );
    assert_eq!(
        discrete_cab_look_yaw_clamped(-2, xpyr, aspect_16_9, Some(zil_walls), false),
        discrete_cab_look_yaw(-2)
    );

    // 4. Combined discrete (+2) + full mouse-look + apex MUST NOT double-stack past safe wall,
    //    AND `cab_local_head_matrix_for` MUST subtract unclamped `retail_target_yaw` (+90°).
    let mut feel = CameraFeelState::default();
    feel.sync_cab_view_geometry(xpyr, aspect_16_9);
    feel.set_retail_cab_widescreen_clamp(true, Some(zil_walls));
    feel.cab_mouse_yaw = max_16_9;
    feel.cab_apex_yaw = 0.12;

    let retail_90 = discrete_cab_look_yaw(2);
    let slewed_clamped = discrete_cab_look_yaw_clamped(2, xpyr, aspect_16_9, Some(zil_walls), true);
    let eff = feel.effective_cab_yaw(slewed_clamped);
    assert!(
        (eff - max_16_9).abs() < 1e-5,
        "combined discrete + mouse + apex must clamp to max_16_9 ({max_16_9}), got {eff}"
    );
    let head = feel
        .cab_local_head_matrix_for(slewed_clamped, retail_90)
        .expect("head delta matrix must cancel unclamped retail +90°");
    // Composing head delta over `Cab_EyeFrame`'s baked `R_z(+90°)` must yield exact `eff`!
    let net = head.mul_mat(&Mat3x4::rotation_z(retail_90));
    let net_fwd = Vec3::new(0.0, 1.0, 0.0).transform_dir(&net);
    let net_yaw = (-net_fwd.x).atan2(net_fwd.y);
    assert!(
        (net_yaw - max_16_9).abs() < 1e-4,
        "net camera yaw after Cab_EyeFrame composition must equal {max_16_9}, got {net_yaw}"
    );

    // 5. 360° `.glb` cabin wraps freely across ±180° even on 16:9.
    feel.set_custom_cab_limits(Some(CabLookLimits {
        max_yaw_rad: core::f32::consts::PI,
        max_pitch_up_rad: 0.8,
        max_pitch_down_rad: 0.8,
        wrap_yaw: true,
        eye_offset: Vec3::ZERO,
    }));
    feel.cab_mouse_yaw = 2.6;
    feel.cab_apex_yaw = 0.0;
    let glb_eff = feel.effective_cab_yaw(0.0);
    assert!(
        (glb_eff - 2.6).abs() < 1e-4,
        "360° GLB cabin must remain unclamped at ±180°, got {glb_eff}"
    );
}

#[test]
fn retail_cylinder_cabin_remaster_all_28_cabins_emissive_custom_and_oracle_parity() {
    use super::renderer::passes::inspect_retail_cylinder_cabin;
    use openkor_vfs::MemoryVfs;

    let gdir = std::env::var_os("OPENKOR_GAME_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(game_dir);
    if !gdir.join("COMMON/CABINES.B3D").is_file() {
        return;
    }

    // Mount a synthetic overlay containing a bright green `COMMON/txr/CabZil_02_emissive.png`
    // (dash/panel area) to test day vs night vs Custom (`clustered_lighting = false`) vs Classic.
    let overlay = Arc::new(MemoryVfs::new());
    overlay.create_dir_all("COMMON/txr").unwrap();
    let mut em_rgba = Vec::with_capacity(16 * 16 * 4);
    for _ in 0..(16 * 16) {
        em_rgba.extend_from_slice(&[0u8, 255, 0, 255]);
    }
    let em_png = openkor_formats::png::encode_rgba_png(16, 16, &em_rgba).expect("encode emissive");
    overlay
        .write("COMMON/txr/CabZil_02_emissive.png", &em_png)
        .unwrap();
    overlay
        .write("COMMON/txr/CabZil_04_emissive.png", &em_png)
        .unwrap();
    overlay
        .write("COMMON/txr/CabZil_14_emissive.png", &em_png)
        .unwrap();

    let vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::OverlayVfs::new(
        vec![overlay],
        Arc::new(HostFs::with_root(&gdir)),
    ));
    let mut live = LiveGameSession::open(
        Arc::clone(&vfs),
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("open live session on retail assets");
    let mut headless = LiveGameSession::open(
        Arc::new(HostFs::with_root(&gdir)),
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("open headless parity session");

    // 1. Verify ALL 28 retail `*Cab` roots in `COMMON/CABINES.B3D` measure valid cylinder radius,
    //    valid left/right angular walls, and build a valid `32×8` curved rain-glass mesh!
    let graph = &live.host.env.scene.graph;
    let mut cab_roots: Vec<(String, openkor_scene::NodeId)> = Vec::new();
    for node in graph.nodes() {
        if node.name.ends_with("Cab") && matches!(node.raw_kind, 4 | 5) {
            cab_roots.push((node.name.clone(), node.id));
        }
    }
    cab_roots.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(
        cab_roots.len(),
        28,
        "expected all 28 retail *Cab roots in COMMON/CABINES.B3D, found {:?}",
        cab_roots
            .iter()
            .map(|(n, _)| n.as_str())
            .collect::<Vec<_>>()
    );
    for (name, nid) in &cab_roots {
        let info = inspect_retail_cylinder_cabin(graph, *nid);
        assert!(
            info.cab_radius > 0.5 && info.cab_radius < 4.0,
            "{name}: invalid cab_radius {}",
            info.cab_radius
        );
        assert!(
            info.cyl_z_min < -1.0 && info.cyl_z_min > -3.5,
            "{name}: invalid cyl_z_min {}",
            info.cyl_z_min
        );
        assert!(
            info.safe_walls_rad.is_some(),
            "{name}: failed to measure retail cylinder walls"
        );
        let cg = info
            .curved_glass
            .as_ref()
            .unwrap_or_else(|| panic!("{name}: failed to build 32×8 curved rain glass"));
        assert!(info.glass_space_node.is_some() && info.glass_mesh_node.is_some());
        assert_eq!(cg.samples.len(), 297, "{name}: expected 297 glass vertices");
        assert_eq!(
            cg.indices.len(),
            1536,
            "{name}: expected 1536 glass indices"
        );
    }

    // 2. Render live 16:9 frames across (a) rainy day, (b) 23:00 night + headlights in High AND
    //    Custom (`clustered_lighting = false`), and (c) Classic — verifying green emissive delta
    //    on the dashboard and bit-exact Oracle v2 parity against headless!
    let (w, h) = (320u32, 180u32);
    let mut engine = RenderEngine::new_offscreen(RenderConfig {
        width: w,
        height: h,
        ..RenderConfig::default()
    })
    .expect("offscreen engine");
    live.renderer.show_mirror = false;

    let mut rgba = vec![0u8; (w as usize) * (h as usize) * 4];
    let mut render_and_avg_lower_green =
        |live: &mut LiveGameSession, engine: &mut RenderEngine| -> f32 {
            for _ in 0..2 {
                let _ = live.render(engine, 1.0).expect("render");
            }
            engine
                .readback(
                    openkor_render::ReadbackSource::Scene,
                    None,
                    &mut rgba,
                    w,
                    h,
                    (w as usize) * 4,
                    openkor_render::ReadbackFormat::Rgba8,
                )
                .expect("readback");
            // Sample lower dashboard band (rows 65%..95%) where `CabZil_02` sits.
            let mut sum = 0u64;
            let mut cnt = 0u64;
            for y in (h * 65 / 100)..(h * 95 / 100) {
                for x in (w / 5)..(w * 4 / 5) {
                    let i = ((y * w + x) * 4) as usize;
                    let g = rgba[i + 1] as i32;
                    let rb = ((rgba[i] as i32) + (rgba[i + 2] as i32)) / 2;
                    sum += (g - rb).max(0) as u64;
                    cnt += 1;
                }
            }
            (sum as f32) / (cnt.max(1) as f32)
        };

    // Step 5 frames with Oracle parity check before mutating weather for night visual check.
    live.renderer.classic_mode = false;
    live.renderer.graphics_preset = openkor_ui::GraphicsPreset::High;
    live.renderer.clustered_lighting = true;
    live.windscreen.wipers_off = 0;
    for step_idx in 0..5u64 {
        live.step_one_fixed_frame();
        headless.step_one_fixed_frame();
        let _ = live
            .windscreen
            .step(1.0 / 30.0, 0.95, false, 10.0, 12.0, true);
        let _ = live.render(&mut engine, 1.0).expect("render rainy cab");
        assert_eq!(
            live.host.oracle_frame_snapshot(step_idx, false),
            headless.host.oracle_frame_snapshot(step_idx, false),
            "retail cylinder remaster rendering must preserve bit-exact Oracle v2 state"
        );
    }

    // (a) Daytime 12:00 with headlights OFF -> sidecar emissive stays cleanly suppressed.
    live.windscreen.reset();
    live.host.world.core.weather.dev_set_hour(12.0);
    live.step_one_fixed_frame();
    if let Some(pcar) = live
        .host
        .world
        .core
        .player_view
        .validated_player_car(&live.host.world.core.vehicles)
        && let Some(v) = live.host.world.core.vehicles.get_mut(pcar)
    {
        v.sync.flags_20920 = 0;
    }
    let day_green_excess = render_and_avg_lower_green(&mut live, &mut engine);

    // (b) Night 23:00 with headlights ON under High (`clustered_lighting = true`)
    live.host.world.core.weather.dev_set_hour(23.0);
    live.step_one_fixed_frame();
    if let Some(pcar) = live
        .host
        .world
        .core
        .player_view
        .validated_player_car(&live.host.world.core.vehicles)
        && let Some(v) = live.host.world.core.vehicles.get_mut(pcar)
    {
        v.sync.flags_20920 = 1;
    }
    let night_high_green = render_and_avg_lower_green(&mut live, &mut engine);

    // (c) Night 23:00 with headlights ON under Custom (`clustered_lighting = false`)
    live.renderer.graphics_preset = openkor_ui::GraphicsPreset::Custom;
    live.renderer.clustered_lighting = false;
    let night_custom_green = render_and_avg_lower_green(&mut live, &mut engine);

    // (d) Night 23:00 under Classic -> sidecar emissive bypassed!
    live.renderer.classic_mode = true;
    live.renderer.graphics_preset = openkor_ui::GraphicsPreset::Classic;
    let night_classic_green = render_and_avg_lower_green(&mut live, &mut engine);

    assert!(
        night_high_green > day_green_excess + 20.0,
        "night High must illuminate CabZil_02_emissive.png (day={day_green_excess:.1}, night_high={night_high_green:.1})"
    );
    assert!(
        night_custom_green > day_green_excess + 20.0,
        "night Custom (clustered=false) must also illuminate sidecar emissive (day={day_green_excess:.1}, night_custom={night_custom_green:.1})"
    );
    assert!(
        night_classic_green < day_green_excess + 10.0,
        "Classic must bypass sidecar emissive cleanly (classic={night_classic_green:.1}, night_high={night_high_green:.1})"
    );
}

#[test]
fn live_session_collision_patches_toggle_and_tr_replay_guard() {
    use openkor_world::tr_replay::{TrReplay, TrReplayHeader};

    let mem_vfs = Arc::new(openkor_vfs::MemoryVfs::new());
    let vfs_arc: Arc<dyn Vfs> = Arc::clone(&mem_vfs) as Arc<dyn Vfs>;
    let mut live = test_live_session(
        NativeWorldHost::new(Arc::clone(&vfs_arc)),
        UiController::new(false, "COLLPATCH.pl1"),
        LiveGameConfig::default(),
        false,
    );

    // Interactive default is `true` -> sync enables DEV-052 patches on MoverFleet.
    live.sync_effective_collision_patches();
    assert!(live.ui.options.openkor.collision_patches);
    assert!(live.host.world.core.fleet.collision_patches());

    // Live UI toggle switches to false and back to true immediately.
    live.execute_ui_actions(vec![UiAction::SetOpenKorCollisionPatches(false)]);
    assert!(!live.host.world.core.fleet.collision_patches());
    live.execute_ui_actions(vec![UiAction::SetOpenKorCollisionPatches(true)]);
    assert!(live.host.world.core.fleet.collision_patches());

    // Active `.tr` replay playback forces `false` even across mid-replay UI toggles,
    // and restores user preference (`true`) once playback ends.
    live.playing_replay = Some(ActiveReplayPlayback::new(
        "guard_test".to_owned(),
        TrReplay {
            header: TrReplayHeader::default(),
            frames: Vec::new(),
        },
    ));
    live.sync_effective_collision_patches();
    assert!(!live.host.world.core.fleet.collision_patches());
    live.execute_ui_actions(vec![UiAction::SetOpenKorCollisionPatches(true)]);
    assert!(
        !live.host.world.core.fleet.collision_patches(),
        "mid-replay UI toggle must not break retail determinism during .tr playback"
    );
    live.playing_replay = None;
    live.sync_effective_collision_patches();
    assert!(live.host.world.core.fleet.collision_patches());

    // Active `.tr` recording also forces `false` and restores preference on finalize_replay_recording().
    live.recording_replay = Some(TrReplay {
        header: TrReplayHeader::default(),
        frames: Vec::new(),
    });
    live.sync_effective_collision_patches();
    assert!(!live.host.world.core.fleet.collision_patches());
    live.finalize_replay_recording();
    assert!(live.host.world.core.fleet.collision_patches());
}

#[test]
fn cubemap_retail_cabin_painter_order_360_hot_reload_and_oracle_invariance() {
    use openkor_formats::png::encode_rgba_png;
    use openkor_render::{CubeMapFace, ReadbackFormat, ReadbackSource};
    use openkor_scene::{
        DrawCompileOptions, LayeredOverrides, SceneOverrides, TextureSlotMeta, VisibilityCamera,
        collect_visible_interpolated_with_overrides, compile_scene_draws_with_overrides,
    };
    use openkor_vfs::OverlayVfs;

    let Some(dir) = std::env::var_os("OPENKOR_GAME_DIR").map(std::path::PathBuf::from) else {
        return;
    };
    if !dir.join("ENV").join("ap.b3d").is_file() {
        return;
    }

    let tmp_mod_dir = std::env::temp_dir().join(format!(
        "openkor_cubemap_retail_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_mod_dir);
    let cabs_dir = tmp_mod_dir.join("COMMON").join("cabs").join("Zil");
    std::fs::create_dir_all(&cabs_dir).expect("create temp cubemap dir");

    let solid_png = |w: u32, h: u32, rgba: [u8; 4]| -> Vec<u8> {
        let mut buf = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            buf.extend_from_slice(&rgba);
        }
        encode_rgba_png(w, h, &buf).expect("encode png")
    };
    let cutout_dash_png = |w: u32, h: u32, dash_rgba: [u8; 4]| -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                if y < h / 2 {
                    buf[i..i + 4].copy_from_slice(&[0, 0, 0, 0]);
                } else {
                    buf[i..i + 4].copy_from_slice(&dash_rgba);
                }
            }
        }
        encode_rgba_png(w, h, &buf).expect("encode cutout png")
    };

    // Start with 4 faces (no back.png yet) + allow_360 = true + bright blue front_emissive.png.
    std::fs::write(
        cabs_dir.join("front.png"),
        cutout_dash_png(64, 64, [24, 180, 32, 255]),
    )
    .expect("write front");
    std::fs::write(
        cabs_dir.join("front_emissive.png"),
        cutout_dash_png(64, 64, [10, 20, 245, 255]),
    )
    .expect("write front_emissive");
    std::fs::write(
        cabs_dir.join("left.png"),
        solid_png(32, 32, [40, 120, 40, 255]),
    )
    .expect("write left");
    std::fs::write(
        cabs_dir.join("right.png"),
        solid_png(32, 32, [40, 120, 40, 255]),
    )
    .expect("write right");
    std::fs::write(
        cabs_dir.join("top.png"),
        solid_png(16, 16, [25, 35, 25, 255]),
    )
    .expect("write top");
    std::fs::write(
        cabs_dir.join("cabin_cube.ini"),
        b"[CUBEMAP]\nschema_version = 1\nallow_360 = true\nbacklight_gain = 1.8\nroughness = 0.82\n",
    )
    .expect("write cabin_cube.ini");

    let base_vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
    let mod_vfs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&tmp_mod_dir));
    let overlay_vfs: Arc<dyn Vfs> = Arc::new(OverlayVfs::new(vec![mod_vfs], Arc::clone(&base_vfs)));

    let mut live = LiveGameSession::open(
        Arc::clone(&overlay_vfs),
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("live session");
    let mut headless = LiveGameSession::open(
        base_vfs,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
    )
    .expect("headless session");

    // 1. Verify all 28 retail `*Cab` roots in `COMMON/CABINES.B3D`:
    //    - non-empty disjoint `cylinder_mesh_nodes` and `front_mesh_nodes`
    //    - in back-to-front compiled batches, `cylinder_mesh_nodes` form 1 contiguous run,
    //      every batch after the run is in `front_mesh_nodes`, and zero before are in `front_mesh_nodes`.
    {
        let graph = &live.host.env.scene.graph;
        let cab_roots: Vec<(String, openkor_scene::NodeId)> = graph
            .nodes()
            .iter()
            .enumerate()
            .filter(|(_, n)| {
                n.name.ends_with("Cab")
                    && !n.name.eq_ignore_ascii_case("Cab")
                    && !n.name.to_ascii_lowercase().starts_with("panel")
            })
            .map(|(i, n)| (n.name.clone(), openkor_scene::NodeId(i as u32)))
            .collect();
        assert_eq!(cab_roots.len(), 28, "expected all 28 retail *Cab roots");

        let proj = openkor_render::build_perspective_proj(1.6, 1.2, false, Some(16.0 / 9.0));
        let cam = VisibilityCamera {
            view_mat: Mat3x4::IDENTITY,
            proj_mat: proj,
            viewport_width: 320,
            viewport_height: 180,
            near_z: 0.05,
            far_z: 50.0,
            has_d3d_device: true,
            ..VisibilityCamera::default()
        };
        let empty_ov = SceneOverrides::default();
        let layered = LayeredOverrides::single(&empty_ov);
        let opts = DrawCompileOptions::default();

        for (name, root) in &cab_roots {
            let info = super::renderer::passes::inspect_retail_cylinder_cabin(graph, *root);
            assert!(
                !info.cylinder_mesh_nodes.is_empty(),
                "{name}: cylinder_mesh_nodes must be non-empty"
            );
            assert!(
                !info.front_mesh_nodes.is_empty(),
                "{name}: front_mesh_nodes must be non-empty"
            );
            assert!(
                info.cylinder_mesh_nodes.is_disjoint(&info.front_mesh_nodes),
                "{name}: cylinder_mesh_nodes and front_mesh_nodes must be strictly disjoint"
            );

            let vis = collect_visible_interpolated_with_overrides(graph, layered, *root, &cam, 1.0);
            let mut compiled = compile_scene_draws_with_overrides(
                graph,
                layered,
                &vis,
                None,
                &[],
                &[],
                &[],
                None,
                &opts,
                |c| live.renderer.assets.palette_for_cluster(c),
                |_, _| TextureSlotMeta::default(),
                |_, _| None,
            );
            compiled.batches.reverse();
            let cyl_indices: Vec<usize> = compiled
                .batches
                .iter()
                .enumerate()
                .filter_map(|(i, b)| {
                    b.node
                        .is_some_and(|n| info.cylinder_mesh_nodes.contains(&n))
                        .then_some(i)
                })
                .collect();
            assert!(
                !cyl_indices.is_empty(),
                "{name}: forward view must emit at least one cylinder batch"
            );
            let first = cyl_indices[0];
            let last = *cyl_indices.last().unwrap();
            assert_eq!(
                cyl_indices.len(),
                last - first + 1,
                "{name}: cylinder batches must form 1 contiguous run in back-to-front order (indices={cyl_indices:?})"
            );
            for (idx, b) in compiled.batches.iter().enumerate() {
                let in_front = b.node.is_some_and(|n| info.front_mesh_nodes.contains(&n));
                if idx < first {
                    assert!(
                        !in_front,
                        "{name}: back batch at idx {idx} must not be classified as front_mesh_nodes"
                    );
                } else if idx > last {
                    assert!(
                        in_front,
                        "{name}: front batch at idx {idx} must be classified as front_mesh_nodes"
                    );
                }
            }
        }
    }

    let (w, h) = (320u32, 180u32);
    let mut engine = RenderEngine::new_offscreen(RenderConfig {
        width: w,
        height: h,
        ..RenderConfig::default()
    })
    .expect("offscreen engine");
    live.renderer.show_mirror = false;
    live.renderer.classic_mode = false;
    live.renderer.graphics_preset = openkor_ui::GraphicsPreset::High;
    live.renderer.clustered_lighting = true;

    let mut rgba = vec![0u8; (w as usize) * (h as usize) * 4];
    let render_and_read =
        |live: &mut LiveGameSession, engine: &mut RenderEngine, out: &mut [u8]| {
            for _ in 0..2 {
                let _ = live.render(engine, 1.0).expect("render cubemap live");
            }
            engine
                .readback(
                    ReadbackSource::Scene,
                    None,
                    out,
                    w,
                    h,
                    (w as usize) * 4,
                    ReadbackFormat::Rgba8,
                )
                .expect("readback");
        };

    // 2. Step 5 dry frames verifying bit-exact Oracle v2 invariance, active CubeMap cabin,
    //    allow_360=false (since back.png is absent), and retail_cylinder_cache population in dry weather!
    live.windscreen.reset();
    for step_idx in 0..5u64 {
        live.step_one_fixed_frame();
        headless.step_one_fixed_frame();
        let _ = live.render(&mut engine, 1.0).expect("render dry cubemap");
        assert!(
            live.renderer.cubemap_cabin.has_active_cabin(),
            "CubeMap cabin must load automatically for ZilCab"
        );
        assert_eq!(live.renderer.cubemap_cabin.active_face_count(), 4);
        assert!(
            !live.renderer.cubemap_cabin.allows_360(),
            "allow_360 must remain false when back.png is absent"
        );
        assert!(
            live.renderer.cam_feel.clamp_retail_widescreen_yaw,
            "16:9 widescreen clamp must stay active while allows_360() is false"
        );
        assert_eq!(
            live.host.oracle_frame_snapshot(step_idx, false),
            headless.host.oracle_frame_snapshot(step_idx, false),
            "CubeMap cabin rendering must preserve bit-exact Oracle v2 state"
        );
    }

    // Also render rainy frame (curved glass + wipers behind CubeMap).
    live.windscreen.wipers_off = 0;
    let _ = live
        .windscreen
        .step(1.0 / 30.0, 0.95, false, 10.0, 12.0, true);
    render_and_read(&mut live, &mut engine, &mut rgba);
    // Dry weather daytime check: bright green CubeMap dash shows on lower band, while dark retail
    // `*Rule` steering wheel renders IN FRONT of it (so center-lower steering wheel rim has dark pixels
    // and flanking dash has bright green pixels!).
    live.windscreen.reset();
    live.host.world.core.weather.dev_set_hour(12.0);
    live.step_one_fixed_frame();
    if let Some(pcar) = live
        .host
        .world
        .core
        .player_view
        .validated_player_car(&live.host.world.core.vehicles)
        && let Some(v) = live.host.world.core.vehicles.get_mut(pcar)
    {
        v.sync.flags_20920 = 0;
    }
    render_and_read(&mut live, &mut engine, &mut rgba);
    let mut green_dash_px = 0usize;
    let mut dark_wheel_px = 0usize;
    for y in (h * 68 / 100)..(h * 92 / 100) {
        for x in (w * 20 / 100)..(w * 80 / 100) {
            let i = ((y * w + x) * 4) as usize;
            let (r, g, b) = (rgba[i] as i32, rgba[i + 1] as i32, rgba[i + 2] as i32);
            if g > r + 40 && g > b + 40 {
                green_dash_px += 1;
            } else if r < 90 && g < 90 && b < 90 {
                dark_wheel_px += 1;
            }
        }
    }
    assert!(
        green_dash_px > 50,
        "CubeMap front.png dash must be visible (green_dash_px={green_dash_px})"
    );
    assert!(
        dark_wheel_px > 50,
        "retail *Rule steering wheel must render IN FRONT of CubeMap front.png (dark_wheel_px={dark_wheel_px})"
    );

    let avg_lower_blue_excess = |buf: &[u8]| -> f32 {
        let mut sum = 0u64;
        let mut cnt = 0u64;
        for y in (h * 65 / 100)..(h * 95 / 100) {
            for x in (w / 5)..(w * 4 / 5) {
                let i = ((y * w + x) * 4) as usize;
                let b = buf[i + 2] as i32;
                let rg = ((buf[i] as i32) + (buf[i + 1] as i32)) / 2;
                sum += (b - rg).max(0) as u64;
                cnt += 1;
            }
        }
        (sum as f32) / (cnt.max(1) as f32)
    };
    let day_blue_excess = avg_lower_blue_excess(&rgba);

    // 3. Night 23:00 + headlights ON under High (`clustered = true`) AND Custom (`clustered = false`)
    live.host.world.core.weather.dev_set_hour(23.0);
    live.step_one_fixed_frame();
    if let Some(pcar) = live
        .host
        .world
        .core
        .player_view
        .validated_player_car(&live.host.world.core.vehicles)
        && let Some(v) = live.host.world.core.vehicles.get_mut(pcar)
    {
        v.sync.flags_20920 = 1;
    }
    render_and_read(&mut live, &mut engine, &mut rgba);
    let night_high_blue = avg_lower_blue_excess(&rgba);

    live.renderer.graphics_preset = openkor_ui::GraphicsPreset::Custom;
    live.renderer.clustered_lighting = false;
    render_and_read(&mut live, &mut engine, &mut rgba);
    let night_custom_blue = avg_lower_blue_excess(&rgba);

    assert!(
        night_high_blue > day_blue_excess + 20.0,
        "night High must illuminate CubeMap front_emissive.png (day={day_blue_excess:.1}, high={night_high_blue:.1})"
    );
    assert!(
        night_custom_blue > day_blue_excess + 20.0,
        "night Custom (clustered=false) must also illuminate CubeMap front_emissive.png (day={day_blue_excess:.1}, custom={night_custom_blue:.1})"
    );

    // 4. Hot reload via `[x] АвтоКаб` (0.5 s poll) adding `back.png` -> enables 360° look + renders 180° rearward (`first_cyl == None`)!
    live.renderer.graphics_preset = openkor_ui::GraphicsPreset::High;
    live.renderer.clustered_lighting = true;
    std::fs::write(
        cabs_dir.join("back.png"),
        solid_png(16, 16, [235, 20, 235, 255]),
    )
    .expect("write back.png");
    live.dev_cabin_auto_reload = true;
    live.dev_cabin_auto_reload_accum_secs = 0.0;
    for _ in 0..8 {
        live.step_sim(0.1);
    }
    assert!(
        live.pending_reload_materials,
        "АвтоКаб 0.5 s poll must detect newly added back.png and schedule hot reload"
    );
    render_and_read(&mut live, &mut engine, &mut rgba);
    assert!(live.renderer.cubemap_cabin.allows_360());
    assert!(live.renderer.cubemap_cabin.has_face(CubeMapFace::Back));
    assert_eq!(live.renderer.cubemap_cabin.active_face_count(), 5);
    assert!(
        live.last_status_note
            .as_deref()
            .is_some_and(|s| s.contains("CubeMap-кабина перезагружена")),
        "reload toast must report CubeMap-кабина перезагружена, got {:?}",
        live.last_status_note
    );

    // Verify step_cab_look_yaw disables widescreen clamp when allows_360() is true, and 180° look renders magenta back.png!
    live.step_cab_look_yaw(1.0 / 60.0);
    assert!(
        !live.renderer.cam_feel.clamp_retail_widescreen_yaw,
        "step_cab_look_yaw must disable widescreen clamp when allows_360() is true"
    );
    live.host.world.core.weather.dev_set_hour(12.0);
    live.step_one_fixed_frame();
    live.renderer.cam_feel.cab_mouse_yaw = core::f32::consts::PI;
    render_and_read(&mut live, &mut engine, &mut rgba);
    let mid_i = (((h / 2) * w + (w / 2)) * 4) as usize;
    assert!(
        rgba[mid_i] > 120 && rgba[mid_i + 2] > 120 && rgba[mid_i + 1] < 90,
        "180° rearward look (first_cyl == None) must render magenta back.png cleanly, got rgb=({}, {}, {})",
        rgba[mid_i],
        rgba[mid_i + 1],
        rgba[mid_i + 2]
    );
    live.renderer.cam_feel.cab_mouse_yaw = 0.0;

    // 5. `.glb` cabin override takes precedence over CubeMap and unloads CubeMap GPU textures!
    let glb_dir = tmp_mod_dir.join("cabins").join("Zil");
    std::fs::create_dir_all(&glb_dir).expect("create glb dir");
    std::fs::write(glb_dir.join("cabin.glb"), build_synthetic_test_cabin_glb())
        .expect("write cabin.glb");
    live.execute_ui_actions(vec![UiAction::DevReloadMaterials]);
    render_and_read(&mut live, &mut engine, &mut rgba);
    assert!(
        live.renderer.cabin_3d.has_active_cabin(),
        "3D .glb cabin must take precedence over CubeMap"
    );
    assert!(
        !live.renderer.cubemap_cabin.has_active_cabin()
            && live.renderer.cubemap_cabin.active_texture_count() == 0,
        "CubeMap cabin must unload all GPU textures immediately when .glb activates"
    );

    // Remove `.glb` -> Ctrl+F5 reloads CubeMap cleanly!
    std::fs::remove_file(glb_dir.join("cabin.glb")).expect("remove cabin.glb");
    live.execute_ui_actions(vec![UiAction::DevReloadMaterials]);
    render_and_read(&mut live, &mut engine, &mut rgba);
    assert!(!live.renderer.cabin_3d.has_active_cabin());
    assert!(live.renderer.cubemap_cabin.has_active_cabin());

    // 6. Switching to Classic unloads CubeMap cabin cleanly and releases all GPU textures!
    live.renderer.classic_mode = true;
    live.renderer.graphics_preset = openkor_ui::GraphicsPreset::Classic;
    render_and_read(&mut live, &mut engine, &mut rgba);
    assert!(
        !live.renderer.cubemap_cabin.has_active_cabin()
            && live.renderer.cubemap_cabin.active_texture_count() == 0,
        "Classic mode must unload CubeMap cabin and free all GPU textures"
    );

    let _ = std::fs::remove_dir_all(&tmp_mod_dir);
}

#[test]
fn local_achievements_live_session_hooks_toasts_persistence_and_cheat_suppression() {
    use openkor_ai::AiAchievementSignal;
    use openkor_ui::{ACHIEVEMENTS_INI_PATH, AchievementId, AchievementStore};
    use openkor_world::native_host::WorldAchievementSignal;

    let vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::MemoryVfs::new());
    let host = NativeWorldHost::new(Arc::clone(&vfs));
    let mut ui = UiController::new(false, "Driver.pl1");
    ui.screen = openkor_ui::UiScreen::InGame;
    let mut live = test_live_session(
        host,
        ui,
        LiveGameConfig {
            silent_audio: true,
            music_enabled: false,
            enable_movies: false,
            ..LiveGameConfig::default()
        },
        true,
    );

    // 1. World AI signals drained via execute_ui_actions (e.g. modal Mafia bribe) unlock & persist immediately.
    assert!(vfs.read(ACHIEVEMENTS_INI_PATH).is_err());
    live.host
        .env
        .ui_events
        .push_achievement_signal(WorldAchievementSignal::Ai(
            AiAchievementSignal::MafiaProtectionPaid,
        ));
    live.execute_ui_actions(Vec::new());
    assert!(
        live.achievements
            .store()
            .unlocked
            .contains(&AchievementId::MafiaPaidOff)
    );
    assert!(!live.achievements.is_dirty());
    let saved = AchievementStore::load_from_vfs(vfs.as_ref());
    assert!(saved.unlocked.contains(&AchievementId::MafiaPaidOff));

    // 2. Toast is exposed in HudSnapshot and ticks even while paused (e.g., ESC menu / BackWin),
    //    but pauses during Photo Mode.
    let snap0 = live.build_hud_snapshot();
    assert_eq!(
        snap0.active_achievement_toast.as_ref().map(|t| t.id),
        Some(AchievementId::MafiaPaidOff)
    );
    let alpha0 = snap0.active_achievement_toast.as_ref().unwrap().alpha;

    // Photo Mode pauses toast timer.
    live.photo_mode.active = true;
    live.step_sim(0.10);
    let alpha_pm = live
        .build_hud_snapshot()
        .active_achievement_toast
        .as_ref()
        .unwrap()
        .alpha;
    assert!((alpha_pm - alpha0).abs() < 1e-6);

    // Paused gameplay still advances toast smoothly.
    live.photo_mode.active = false;
    live.paused = true;
    live.step_sim(0.10);
    let alpha_paused = live
        .build_hud_snapshot()
        .active_achievement_toast
        .as_ref()
        .unwrap()
        .alpha;
    assert!(alpha_paused > alpha0);

    // 3. Dev cheat taints session: queued world signals are drained & discarded without unlocking.
    live.execute_ui_actions(vec![UiAction::GrantMoneyCheat { amount: 5000 }]);
    assert!(live.achievements.is_suppressed());
    live.host
        .env
        .ui_events
        .push_achievement_signal(WorldAchievementSignal::Ai(AiAchievementSignal::RaceWon));
    live.drain_and_process_achievement_signals();
    assert!(
        !live
            .achievements
            .store()
            .unlocked
            .contains(&AchievementId::RaceWon)
    );
    assert!(
        live.host.drain_achievement_signals().is_empty(),
        "suppressed session must still drain and discard queued signals"
    );

    // 4. Clean run reset clears cheat taint when continuous dev cheats are off.
    live.reset_achievements_for_run();
    assert!(!live.achievements.is_suppressed());
    live.host
        .env
        .ui_events
        .push_achievement_signal(WorldAchievementSignal::Ai(AiAchievementSignal::RaceWon));
    live.drain_and_process_achievement_signals();
    assert!(
        live.achievements
            .store()
            .unlocked
            .contains(&AchievementId::RaceWon)
    );

    // 5. Retail typed cheat (`SLREPAIR`) also taints the session.
    live.apply_retail_cheat(1);
    assert!(live.achievements.is_suppressed());

    // 6. Cutscene suppression syncs even with zero queued AI signals AND still records trip faults.
    live.reset_achievements_for_run();
    assert!(!live.achievements.is_suppressed());
    live.host
        .env
        .ui_events
        .push_achievement_signal(WorldAchievementSignal::Ai(
            AiAchievementSignal::CargoLoaded {
                at_start_money: false,
                active_orders: 1,
            },
        ));
    live.drain_and_process_achievement_signals();

    // Start built-in cutscene with zero queued signals -> suppression flips true immediately.
    let def = super::cutscenes::BUILTIN_CUTSCENES[0];
    live.active_cutscene = Some(super::cutscenes::CutscenePlayer::start(def, Vec3::ZERO));
    live.drain_and_process_achievement_signals();
    assert!(live.achievements.is_suppressed());
    // Speedometer cannot unlock Speed88Mph while cutscene is active.
    assert!(live.achievements.record_speed_mps(45.0).is_empty());

    // Traffic fine arriving during cutscene still taints current trip so LawAbiding does not unlock afterward.
    live.host
        .env
        .ui_events
        .push_achievement_signal(WorldAchievementSignal::Ai(
            AiAchievementSignal::EventBanner { banner_id: 10 },
        ));
    live.drain_and_process_achievement_signals();

    // Exit cutscene with zero queued signals -> suppression clears immediately.
    live.active_cutscene = None;
    live.drain_and_process_achievement_signals();
    assert!(!live.achievements.is_suppressed());
    // Delivering now unlocks DeliverFirst/PerfectTrip/DeliverAsLeader, NOT LawAbiding.
    live.host
        .env
        .ui_events
        .push_achievement_signal(WorldAchievementSignal::Ai(AiAchievementSignal::Delivery {
            earnings: 500.0,
            integrity_percent: 100,
        }));
    live.drain_and_process_achievement_signals();
    assert!(
        !live
            .achievements
            .store()
            .unlocked
            .contains(&AchievementId::LawAbiding),
        "traffic fine during cutscene must still taint the active trip"
    );
    assert!(
        live.achievements
            .record_speed_mps(45.0)
            .contains(&AchievementId::Speed88Mph),
        "clearing cutscene suppression with zero AI signals must re-enable Speed88Mph"
    );
}

#[test]
fn live_session_profiler_hud_frontend_trace_export_and_ab_render_overrides() {
    use openkor_ui::{DevRenderOverrides, ProfilerHudMode, UiAction};
    use openkor_vfs::MemoryVfs;
    use std::time::{Duration, Instant};

    let vfs = Arc::new(MemoryVfs::new());
    let mut live = test_live_session(
        NativeWorldHost::new(Arc::clone(&vfs) as Arc<dyn Vfs>),
        UiController::new(true, "test"),
        LiveGameConfig::default(),
        false,
    );

    // Commit one synthetic completed frame into `live.profiler`.
    let now = Instant::now();
    live.profiler.record_sim(now, Duration::from_micros(500));
    live.profiler.commit_frame_raw(
        now,
        Duration::from_micros(300),
        0.15,
        now,
        Duration::ZERO,
        false,
        &[],
        None,
        openkor_ui::ProfilerResourceStats::default(),
    );

    // 1. When dev_menu is closed and profiler_hud == Off, frame_profile is omitted lazily.
    live.ui.dev_menu.open = false;
    live.ui.dev_menu.set_profiler_hud(ProfilerHudMode::Off);
    assert!(live.build_hud_snapshot().frame_profile.is_none());

    // 2. When profiler_hud != Off even on front-end (!world_loaded), frame_profile populates.
    live.ui.dev_menu.set_profiler_hud(ProfilerHudMode::Graph);
    let snap_fe = live.build_hud_snapshot();
    assert!(snap_fe.frame_profile.is_some());
    assert_eq!(snap_fe.frame_profile.as_ref().unwrap().frame_index, 1);

    // 3. SetDevRenderOverrides wires renderer + pending_dev_pass_bypass + frozen-backdrop grab
    //    without touching openkor.ini or TRUCK.INI.
    live.was_frozen_backdrop = true;
    live.needs_scene_grab = false;
    let ov = DevRenderOverrides {
        disable_shadow_csm: true,
        disable_ssr: true,
        disable_gtao: true,
        disable_cab_3d: true,
        ..DevRenderOverrides::default()
    };
    live.execute_ui_actions(vec![UiAction::SetDevRenderOverrides(ov)]);
    assert_eq!(live.renderer.dev_render_overrides, ov);
    assert!(live.needs_scene_grab);
    let pending = live.pending_dev_pass_bypass.expect("pending bypass armed");
    assert!(pending.disable_ssr && pending.disable_gtao);
    assert!(!pending.disable_bloom && !pending.disable_fxaa);
    assert!(vfs.stat(openkor_ui::OPENKOR_INI_PATH).is_err());

    // 4. Freeze, Export Trace (via Vfs), and Reset actions work cleanly.
    live.execute_ui_actions(vec![
        UiAction::SetDevProfilerFrozen(true),
        UiAction::DevExportProfileTrace,
    ]);
    assert!(live.profiler.is_frozen());
    let trace_bytes = vfs
        .read("openkor_trace_0000.json")
        .expect("trace exported to Vfs");
    let trace_str = String::from_utf8(trace_bytes).unwrap();
    assert!(trace_str.contains("\"traceEvents\""));
    assert!(trace_str.contains("\"name\":\"Sim\""));

    live.execute_ui_actions(vec![UiAction::DevResetProfilerStats]);
    assert!(!live.profiler.is_frozen());
    assert!(live.profiler.snapshot().is_none());

    // 5. World unload/reload (`reset_transient_dev_state`) clears renderer overrides, pending
    //    pass bypass, and profiler freeze cleanly so UI and renderer never desync.
    live.execute_ui_actions(vec![
        UiAction::SetDevRenderOverrides(ov),
        UiAction::SetDevProfilerFrozen(true),
    ]);
    assert!(live.renderer.dev_render_overrides.any_active());
    assert!(live.profiler.is_frozen());
    live.reset_transient_dev_state();
    assert!(!live.renderer.dev_render_overrides.any_active());
    assert!(!live.ui.dev_menu.render_overrides.any_active());
    assert!(!live.profiler.is_frozen());
    assert!(!live.ui.dev_menu.profiler_frozen);
    assert_eq!(
        live.pending_dev_pass_bypass,
        Some(openkor_render::DevRenderPassBypass::default())
    );
}

#[test]
fn render_debug_mask_freeze_cluster_stats_and_3d_wireframes_preserve_oracle() {
    use openkor_math::Mat3x4;
    use openkor_render::build_perspective_proj;
    use openkor_scene::{PortalViewState, VisibilityCamera};
    use openkor_ui::{DevClusterLightStats, DevLightInspectRow, DevRenderOverrides, UiAction};

    use openkor_vfs::MemoryVfs;

    let vfs = Arc::new(MemoryVfs::new());
    let mut live = test_live_session(
        NativeWorldHost::new(Arc::clone(&vfs) as Arc<dyn Vfs>),
        UiController::new(false, "test"),
        LiveGameConfig::default(),
        true,
    );
    live.host.env.world_loaded = true;
    let oracle_before = live.host.oracle_frame_snapshot(0, false);

    // 1. SetRenderDebugMask wires multi-view bitmask cleanly and triggers frozen-backdrop grab.
    live.was_frozen_backdrop = true;
    live.needs_scene_grab = false;
    let mask = openkor_ui::RenderDebugView::Normals.bit()
        | openkor_ui::RenderDebugView::Overexposure.bit();
    live.execute_ui_actions(vec![UiAction::SetRenderDebugMask(mask)]);
    assert_eq!(live.ui.dev_menu.render_debug_mask, mask);
    assert_eq!(live.pending_render_debug_mask, Some(mask));
    assert!(live.needs_scene_grab);

    // 2. SetDevRenderOverrides forwards `ssr_only`, `freeze_csm`, `freeze_env_probe`.
    let ov = DevRenderOverrides {
        ssr_only: true,
        freeze_csm: true,
        freeze_env_probe: true,
        ..DevRenderOverrides::default()
    };
    live.execute_ui_actions(vec![UiAction::SetDevRenderOverrides(ov)]);
    assert!(live.renderer.dev_render_overrides.ssr_only);
    assert!(live.renderer.dev_render_overrides.freeze_csm);
    assert!(live.renderer.dev_render_overrides.freeze_env_probe);
    assert!(
        live.pending_dev_pass_bypass
            .expect("pending bypass")
            .ssr_only
    );

    // 3. Selected light wireframe persists even when `dev_menu.open == false`, and `world_boxes`
    //    emits physics+visual OBB wireframes + `dev_box_labels` independently of `world_traffic`.
    let (w, h) = (1280i32, 720i32);
    live.viewport_size = (w as u32, h as u32);
    let proj_mat = build_perspective_proj(1.5, 1.125, false, Some(w as f32 / h as f32));
    let cam = VisibilityCamera {
        view_mat: Mat3x4::IDENTITY,
        proj_mat,
        viewport_width: w,
        viewport_height: h,
        near_z: 1.0,
        far_z: 2200.0,
        has_d3d_device: true,
        ..VisibilityCamera::default()
    };
    let root_view = PortalViewState::from_camera(&cam);
    let dev_vp = root_view.to_device_viewport(&root_view, [0, 0, w, h]);
    let (view_4x4, _) = build_d3d_camera_matrices(
        &root_view.cam_view_mat,
        &root_view.proj_mat,
        root_view.near_z,
        None,
    );
    live.renderer.last_main_view_proj = Some((view_4x4, dev_vp.proj_4x4));
    live.renderer.last_cluster_stats = Some(DevClusterLightStats {
        active_clusters: 12,
        total_assignments: 24,
        peak_lights_per_cluster: 4,
        overflow_clusters: 0,
        dropped_assignments: 0,
    });
    live.renderer.last_lights = vec![DevLightInspectRow {
        slot: 0,
        kind: "SPOT",
        origin: "Фара",
        fate: "Кластер",
        dropped: false,
        diffuse_rgb: [1.0, 0.9, 0.8],
        range: 40.0,
        dist_m: 18.0,
        pos_or_dir: [0.0, 20.0, 1.5],
        direction: [0.0, 1.0, -0.1],
        inner_cone_rad: 0.3,
        outer_cone_rad: 0.7,
        cluster_hits: 9,
    }];
    let mut phys_mat = Mat3x4::IDENTITY;
    phys_mat.m[10] = 25.0;
    let mut vis_mat = phys_mat;
    vis_mat.m[10] = 25.25; // 0.25 m offset > 0.02 m threshold
    live.renderer.last_vehicle_boxes = vec![super::renderer::DevVehicleBoxRecord {
        physics_mat: phys_mat,
        visual_mat: vis_mat,
        bbox_min: [-1.2, -3.0, 0.0],
        bbox_max: [1.2, 3.0, 2.6],
        is_player: true,
        dist_m: 25.0,
    }];
    live.renderer.last_csm_boxes = vec![[
        [-5.0, 15.0, -2.0],
        [5.0, 15.0, -2.0],
        [5.0, 35.0, -2.0],
        [-5.0, 35.0, -2.0],
        [-5.0, 15.0, 8.0],
        [5.0, 15.0, 8.0],
        [5.0, 35.0, 8.0],
        [-5.0, 35.0, 8.0],
    ]];

    live.ui.dev_menu.open = false;
    live.ui.dev_menu.selected_light_slot = Some(0);
    live.ui.dev_menu.world_traffic = false;
    live.ui.dev_menu.world_boxes = true;
    live.ui.dev_menu.world_shadow_frusta = true;

    let snap = live.build_hud_snapshot();
    assert!(
        snap.dev_world_lines.len() >= 24,
        "expected cone + phys/vis OBB + CSM cascade wireframe lines, got {}",
        snap.dev_world_lines.len()
    );
    assert_eq!(snap.dev_box_labels.len(), 1);
    assert!(snap.dev_box_labels[0].line1.contains("off 0.25"));

    // 4. Benchmark clean-overlay suppression hides 3D overlays & scenario banners cleanly.
    live.set_benchmark_clean_overlays(true);
    let clean_snap = live.build_hud_snapshot();
    assert!(clean_snap.dev_world_lines.is_empty());
    assert!(clean_snap.dev_box_labels.is_empty());
    assert!(clean_snap.dev_scenario_banner.is_none());

    // 5. Reset clears transient mask & freeze flags, and Oracle state remains bit-exact throughout.
    live.reset_transient_dev_state();
    assert_eq!(live.pending_render_debug_mask, Some(0));
    assert!(!live.renderer.dev_render_overrides.any_active());

    // 6. Launch-level CLI `--debug-view` / `--magenta` persist across menu->world reset.
    live.set_cli_debug_options(mask, true);
    live.pending_render_debug_mask = None;
    live.pending_magenta_clear_mode = None;
    live.reset_transient_dev_state();
    assert_eq!(live.ui.dev_menu.render_debug_mask, mask);
    assert_eq!(live.pending_render_debug_mask, Some(mask));
    assert_eq!(live.pending_magenta_clear_mode, Some(true));
    assert_eq!(live.host.oracle_frame_snapshot(0, false), oracle_before);
}

#[test]
fn prioritize_clustered_lights_with_origins_caps_at_512_and_reports_dropped_rows() {
    use openkor_render::{LightDesc, LightType};

    let cam = Vec3::ZERO;
    let total = super::renderer::MAX_CLUSTERED_LOCAL_LIGHTS + 20;
    let mut lights = Vec::with_capacity(total);
    let mut origins = Vec::with_capacity(total);
    for i in 0..total {
        // Place later lights closer so ranking reorders both arrays together.
        let dist = (total - i) as f32;
        lights.push(LightDesc {
            kind: LightType::Point,
            position: [dist, 0.0, 0.0],
            range: 20.0,
            ..LightDesc::default()
        });
        origins.push(if i % 2 == 0 {
            "Фонарь"
        } else {
            "Авто"
        });
    }
    let mut lights_plain = lights.clone();
    super::renderer::prioritize_clustered_local_lights(&mut lights_plain, cam);
    let dropped = super::renderer::prioritize_clustered_local_lights_with_origins(
        &mut lights,
        &mut origins,
        cam,
    );
    assert_eq!(lights.len(), super::renderer::MAX_CLUSTERED_LOCAL_LIGHTS);
    assert_eq!(origins.len(), super::renderer::MAX_CLUSTERED_LOCAL_LIGHTS);
    assert_eq!(lights_plain.len(), lights.len());
    for (a, b) in lights_plain.iter().zip(lights.iter()) {
        assert_eq!(a.position, b.position);
    }
    assert_eq!(
        dropped.len(),
        16,
        "dropped overflow cap must preserve up to 16 lights"
    );
    // Nearest light is at x=1.0, first dropped is at x=513.0.
    assert_eq!(lights[0].position[0], 1.0);
    assert_eq!(dropped[0].0.position[0], 513.0);
    // Active inspector row cap reserves slots for all dropped lights inside the 64-row budget.
    let active_cap = 64usize.saturating_sub(dropped.len());
    assert_eq!(active_cap, 48);
    assert_eq!(active_cap + dropped.len(), 64);
}

#[test]
fn render_debug_view_ui_and_render_bitmasks_stay_in_sync() {
    use openkor_render::RenderDebugView as RView;
    use openkor_ui::RenderDebugView as UView;

    let map_ui_to_render = |v: UView| -> RView {
        match v {
            UView::Off => RView::Off,
            UView::LightClusterHeatmap => RView::LightClusterHeatmap,
            UView::LinearDepth => RView::LinearDepth,
            UView::ShadowCascades => RView::ShadowCascades,
            UView::ShadowAtlas => RView::ShadowAtlas,
            UView::PuddleMask => RView::PuddleMask,
            UView::Roughness => RView::Roughness,
            UView::Normals => RView::Normals,
            UView::SSRConfidence => RView::SSRConfidence,
            UView::AmbientOcclusion => RView::AmbientOcclusion,
            UView::Overexposure => RView::Overexposure,
        }
    };

    assert_eq!(UView::Off.bit(), RView::Off.bit());
    assert_eq!(UView::ALL_ACTIVE.len(), RView::ALL_ACTIVE.len());
    for (&u_view, &r_view) in UView::ALL_ACTIVE.iter().zip(RView::ALL_ACTIVE.iter()) {
        let mapped = map_ui_to_render(u_view);
        assert_eq!(mapped, r_view, "ALL_ACTIVE ordering drifted");
        assert_eq!(u_view.bit(), r_view.bit(), "bitmask drifted for {u_view:?}");
    }
}
