use crate::movie_player::MovieMode;
use openkor_audio::{WorldAudioEvent, WorldAudioFrameInput};
use openkor_formats::cfbf::OpenMode;
use openkor_formats::cp1251::{decode_cp1251, encode_cp1251};
use openkor_formats::wire::truck::{KeyBindings376, NamedStreamHdr256, Pl1Avatar8};
use openkor_math::Vec3;
use openkor_net::records::END_GAME_PHASE_HOST_LEFT;
use openkor_net::session::{ConnectionMode, SessionRole};
use openkor_ui::{
    CbTargetSnapshot, CbVehicleOrderSnapshot, EconomyDialog, MpPopupKind, ReplayCommand, UiAction,
    UiMovieMode, UiScreen,
};
use openkor_world::mp_sync::{MultiplayerRaceType, MultiplayerStartConfig};
use openkor_world::pl1_save::{
    PL1_STREAM_DEV_000, PL1_STREAM_DEV_001, Pl1DeviceBindings, Pl1Profile, Pl1ProfileMeta,
    Pl1Thumbnail,
};
use openkor_world::scenario_runner::ScenarioRunner;
use openkor_world::tr_replay::{TrReplay, sanitize_replay_name};
use openkor_world::ui_hooks::{UiHitchOutcome, UiServiceOutcome, UiWarehouseInteractOutcome};
use std::sync::Arc;

use super::super::config::{PresentationPacing, current_utc_thumb_hdr, save_truck_ini_options};
use super::super::cutscenes::find_builtin_cutscene;
use super::super::input_ffb::{ActiveReplayPlayback, ControllerProfile, sync_ui_keybindings};
use super::LiveGameSession;
use super::hud_bridge::map_exchange_screen;
use super::loading::PendingWorldLoadKind;

impl LiveGameSession {
    /// Releases touch slider analog steering (`engine_key_cruise_6d2060` + `steer_axis`)
    /// without disturbing an actively used gamepad/wheel.
    pub(in crate::live_game) fn release_touch_analog_steer(&mut self) {
        if self.touch_analog_steer_active {
            self.touch_analog_steer_active = false;
            if !self.gamepad_analog_active {
                self.host.set_touch_analog_steer_enabled(false);
                self.host.env.input.set_touch_steer_axis(0.0);
            }
        }
    }

    /// Full touchscreen session reset (clears touches, Cab Drawer, latched handbrake, and
    /// touch slider analog steering) when starting, restarting, loading, or leaving a world.
    pub(in crate::live_game) fn reset_touch_input_session(&mut self) {
        self.ui.reset_touch_session();
        self.host.env.input.clear_touch_driving();
        self.release_touch_analog_steer();
    }

    pub(in crate::live_game) fn execute_ui_actions(&mut self, actions: Vec<UiAction>) {
        for act in actions {
            match act {
                UiAction::StartNewGame { .. }
                | UiAction::PlayMovie { .. }
                | UiAction::RestartGame
                | UiAction::LoadSave { .. }
                | UiAction::SaveGame { .. }
                | UiAction::DeleteSave { .. }
                | UiAction::SaveDriverProfile { .. }
                | UiAction::DeleteDriverProfile { .. }
                | UiAction::SaveKeyBindings { .. }
                | UiAction::SaveGamepadBindings { .. }
                | UiAction::DeleteReplay { .. }
                | UiAction::SetRecordReplay { .. }
                | UiAction::PlayReplay { .. }
                | UiAction::ReplayControl(_)
                | UiAction::ReturnToMainMenu
                | UiAction::QuitApp
                | UiAction::SetPaused(_)
                | UiAction::ApplyOptions(_) => self.exec_session_profile_action(act),

                UiAction::ToggleCameraMode
                | UiAction::ToggleHeadlights
                | UiAction::ToggleHitch
                | UiAction::GearUp
                | UiAction::GearDown
                | UiAction::ToggleIgnition
                | UiAction::ToggleWipers
                | UiAction::CyclePager
                | UiAction::Call911Recovery
                | UiAction::CallHelpers
                | UiAction::CallMafia
                | UiAction::InteractWarehouseBay { .. }
                | UiAction::InteractPresent { .. }
                | UiAction::DropOrdersForfeit
                | UiAction::BuyParkedVehicle { .. }
                | UiAction::HireNearbyDriver { .. }
                | UiAction::EnterStationCabPark
                | UiAction::LeaveStationCabRestore
                | UiAction::GasStationStartPump
                | UiAction::GasStationFinishPump { .. }
                | UiAction::ServiceApplyTransaction { .. }
                | UiAction::FireHiredDriver { .. }
                | UiAction::SwapVehicleWithDriver { .. }
                | UiAction::RequestCbRadioScan
                | UiAction::RequestCbVehicleOrderPreview { .. }
                | UiAction::ExecuteCbOffer { .. }
                | UiAction::ExecuteCbRoadsideRepair
                | UiAction::ExecuteCbOrderVehicle { .. }
                | UiAction::PlayNamedSfx { .. }
                | UiAction::ContinueAfterWin => self.exec_gameplay_economy_action(act),

                UiAction::MpStartHost { .. }
                | UiAction::MpStartJoin { .. }
                | UiAction::MpLaunchGame
                | UiAction::MpRetryJoin
                | UiAction::MpCancelLobby
                | UiAction::MpStartRace
                | UiAction::MpRestartRace
                | UiAction::MpReturnToMainMenu => self.exec_multiplayer_action(act),

                UiAction::ServiceRepair { .. }
                | UiAction::ServiceRefuel { .. }
                | UiAction::HireDriver
                | UiAction::TeleportTown { .. }
                | UiAction::SetTimeOfDay { .. }
                | UiAction::ToggleFreeCam
                | UiAction::GrantMoneyCheat { .. }
                | UiAction::ClearPoliceLaw
                | UiAction::NextMusicTrack
                | UiAction::DevToggleSimPause(_)
                | UiAction::DevStepSimOneFrame
                | UiAction::DevSpawnVehicle { .. }
                | UiAction::DevAttachTrailer { .. }
                | UiAction::DevDetachTrailer
                | UiAction::DevInstallAllUpgrades
                | UiAction::DevPlaceOnRoad
                | UiAction::DevGrantLicenses { .. }
                | UiAction::DevSetMoney { .. }
                | UiAction::DevSetBackgroundFlags { .. }
                | UiAction::DevSpawnHazard { .. }
                | UiAction::DevSetTimeSpeed { .. }
                | UiAction::DevSetWeatherIntensity { .. }
                | UiAction::DevSetWeatherZone { .. }
                | UiAction::DevSetFreeCamSpeed { .. }
                | UiAction::DevTeleportToFreeCam
                | UiAction::DevTeleportXyz { .. }
                | UiAction::DevClearNearbyTraffic
                | UiAction::SetPresentationPacing { .. }
                | UiAction::SetMsaaSamples(_)
                | UiAction::SetOpenKorGraphics { .. }
                | UiAction::SetOpenKorDisplayHudPolish { .. }
                | UiAction::SetOpenKorCameraSettings { .. }
                | UiAction::SetOpenKorCollisionPatches(_)
                | UiAction::SetRenderDebugView(_)
                | UiAction::SetRenderDebugMask(_)
                | UiAction::SetDevRenderOverrides(_)
                | UiAction::SetDevProfilerFrozen(_)
                | UiAction::DevResetProfilerStats
                | UiAction::DevExportProfileTrace
                | UiAction::DevReloadMaterials
                | UiAction::SetDevCabinAutoReload(_)
                | UiAction::CycleCabinCamera
                | UiAction::ToggleCabinLeanOut
                | UiAction::ResetCabinSeatOffset
                | UiAction::DevRunScenarioFile { .. }
                | UiAction::DevStopScenario => self.exec_dev_action(act),

                UiAction::TouchDrive(td) => {
                    if td.active {
                        if td.analog_steer {
                            // Floating slider mode uses retail analog steering (`cruise_9990`,
                            // where positive `steer_axis` turns left) while preserving digital
                            // 85% / 100%-boosted pedals (`engine_key_auto_6d205c` untouched).
                            self.host.env.input.set_touch_driving(
                                false,
                                false,
                                td.gas > 0.1,
                                td.brake > 0.1,
                                td.boost,
                                td.horn,
                                td.handbrake,
                            );
                            if !self.touch_analog_steer_active {
                                self.touch_analog_steer_active = true;
                                self.host.set_touch_analog_steer_enabled(true);
                            }
                            self.host.env.input.set_touch_steer_axis(-td.steer);
                        } else {
                            self.release_touch_analog_steer();
                            // Route touch driving through retail keyboard actions (`Up`/`Left`/
                            // `Right`/`Down`/`Ctrl`/`Horn`/`Handbrake`) for exact 85% normal gas,
                            // 100% boosted gas, and speed-sensitive self-centering steering
                            // without clobbering physical keyboards.
                            self.host.env.input.set_touch_driving(
                                td.steer < -0.1,
                                td.steer > 0.1,
                                td.gas > 0.1,
                                td.brake > 0.1,
                                td.boost,
                                td.horn,
                                td.handbrake,
                            );
                        }
                    } else {
                        self.host.env.input.clear_touch_driving();
                        self.release_touch_analog_steer();
                    }
                }
            }
        }
        if !self.ui.touch_drive.active {
            self.host.env.input.clear_touch_driving();
            self.release_touch_analog_steer();
        }
        // Deviation DEV-054: drain world signals emitted by modal UI actions (e.g., Mafia bribe,
        // cargo load/unload, forfeit) immediately even while `freezes_world_with_backdrop()` pauses sim.
        self.drain_and_process_achievement_signals();
    }

    fn exec_session_profile_action(&mut self, act: UiAction) {
        match act {
            UiAction::StartNewGame {
                driver_name,
                options,
            } => {
                self.exit_photo_mode();
                self.stop_active_cutscene();
                self.finalize_replay_recording();
                self.playing_replay = None;
                self.sync_effective_collision_patches();
                self.reset_touch_input_session();
                self.ui.options.mp.arcade = options.arcade;
                self.config.driver_name = driver_name.clone();
                let kind = PendingWorldLoadKind::NewGame {
                    driver_name,
                    options,
                };
                if self.try_start_movie("KotrNewgame.avi", MovieMode::NewGame) {
                    self.deferred_new_game = Some(kind);
                } else {
                    self.enqueue_world_load(kind);
                }
            }
            UiAction::PlayMovie { filename, mode } => {
                let mm = match mode {
                    UiMovieMode::Intro => MovieMode::Intro,
                    UiMovieMode::Demo => MovieMode::Demo,
                    UiMovieMode::NewGame => MovieMode::NewGame,
                };
                let _ = self.try_start_movie(&filename, mm);
            }
            UiAction::RestartGame => {
                self.exit_photo_mode();
                self.stop_active_cutscene();
                self.finalize_replay_recording();
                self.playing_replay = None;
                self.sync_effective_collision_patches();
                self.reset_touch_input_session();
                let drv = self.ui.active_driver.clone();
                let sp = self.ui.options.sp;
                self.enqueue_world_load(PendingWorldLoadKind::NewGame {
                    driver_name: drv,
                    options: sp,
                });
            }
            UiAction::LoadSave {
                profile_path,
                save_name,
            } => {
                self.exit_photo_mode();
                self.stop_active_cutscene();
                self.finalize_replay_recording();
                self.playing_replay = None;
                self.sync_effective_collision_patches();
                self.reset_touch_input_session();
                self.config.quicksave_profile = profile_path.clone();
                self.enqueue_world_load(PendingWorldLoadKind::LoadSave {
                    profile_path,
                    save_name,
                });
            }
            UiAction::SaveGame {
                profile_path,
                save_name,
                after_save,
            } => {
                if self.world_loaded {
                    let thumb = self.cached_esc_thumbnail.as_ref().map(|pix| Pl1Thumbnail {
                        header: current_utc_thumb_hdr(),
                        pixels: pix.clone(),
                    });
                    match self
                        .host
                        .save_game_with_thumbnail(&profile_path, &save_name, thumb)
                    {
                        Ok(()) => {
                            self.last_status_note =
                                Some(format!("Saved {profile_path}/{save_name}"));
                            match after_save {
                                1 => {
                                    self.ui.screen = UiScreen::MainMenu {
                                        selected_ring: 4,
                                        notice: None,
                                    };
                                    self.execute_ui_actions(vec![UiAction::ReturnToMainMenu]);
                                }
                                2 => {
                                    self.should_quit = true;
                                }
                                _ => {
                                    if self.ui.screen.is_esc_modal() {
                                        self.ui.screen = UiScreen::InGame;
                                        self.paused = false;
                                        self.host.env.paused = false;
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            log::warn!("live_game: save_game failed: {err}");
                            self.last_status_note = Some(format!("Save failed: {err}"));
                        }
                    }
                }
            }
            UiAction::DeleteSave {
                profile_path,
                save_name,
            } => {
                let vfs = Arc::clone(&self.host.env.vfs);
                match Pl1Profile::open(vfs, &profile_path, OpenMode::ReadWrite)
                    .and_then(|prof| prof.delete_save(&save_name))
                {
                    Ok(()) => {}
                    Err(err) => {
                        log::warn!(
                            "live_game: DeleteSave({profile_path}/{save_name}) failed: {err}"
                        );
                        self.last_status_note = Some(format!("delete save failed: {err}"));
                    }
                }
            }
            UiAction::SaveDriverProfile {
                driver_name,
                logo_idx,
                photo_idx,
            } => {
                self.config.driver_name = driver_name.clone();
                let profile_path = format!("{driver_name}.pl1");
                self.config.quicksave_profile = profile_path.clone();
                let vfs = Arc::clone(&self.host.env.vfs);
                match open_or_create_profile(vfs, &profile_path) {
                    Ok((p, is_new_profile)) => {
                        if let Err(err) = p.write_metadata(Pl1ProfileMeta {
                            avatar: Pl1Avatar8 {
                                logo_idx: logo_idx.clamp(0, 7),
                                photo_idx: photo_idx.clamp(0, 50),
                            },
                            version: 4,
                        }) {
                            log::warn!(
                                "live_game: SaveDriverProfile({profile_path}) write_metadata failed: {err}"
                            );
                            self.last_status_note = Some(format!("profile save failed: {err}"));
                        } else if is_new_profile {
                            // Retail `PlayerWindow_Command` (`case 1:`, `game_shell.cpp:6666`) calls
                            // `Settings_Save` when creating a new driver so `$dev_000` is populated.
                            let mut hdr = NamedStreamHdr256::default();
                            let label = b"Keyboard";
                            hdr.name[..label.len()].copy_from_slice(label);
                            if let Err(err) = p.write_device_bindings(
                                PL1_STREAM_DEV_000,
                                &Pl1DeviceBindings {
                                    raw_header: hdr,
                                    bindings: openkor_world::native_host::KeyInputState::retail_default_bindings(),
                                },
                            ) {
                                log::warn!(
                                    "live_game: SaveDriverProfile({profile_path}) default bindings failed: {err}"
                                );
                                self.last_status_note =
                                    Some(format!("profile bindings save failed: {err}"));
                            }
                        }
                    }
                    Err(err) => {
                        log::warn!("live_game: SaveDriverProfile({profile_path}) failed: {err}");
                        self.last_status_note = Some(format!("profile save failed: {err}"));
                    }
                }
                let _ = self.host.load_profile_bindings(&profile_path);
                sync_ui_keybindings(
                    &self.host.env.input.bindings,
                    &mut self.ui.active_keys,
                    &mut self.ui.active_alt_keys,
                );
                self.controller_profile =
                    ControllerProfile::load_from_vfs(&self.host.env.vfs, &profile_path);
                let _ = self.gamepads.refresh();
                self.sync_control_devices();
                if matches!(self.ui.screen, UiScreen::Controls { .. }) {
                    self.ui.screen = UiScreen::open_controls_with_devices(
                        self.ui.active_keys,
                        self.ui.active_alt_keys,
                        self.ui.control_devices.clone(),
                        self.ui.active_gamepad_keys,
                    );
                }
                self.save_persisted_truck_ini(&self.ui.options, &driver_name);
            }
            UiAction::DeleteDriverProfile { profile_path } => {
                if let Err(err) = self.host.env.vfs.remove_file(&profile_path) {
                    log::warn!("live_game: DeleteDriverProfile({profile_path}) failed: {err}");
                    self.last_status_note = Some(format!("delete profile failed: {err}"));
                }
            }
            UiAction::SaveKeyBindings {
                profile_path,
                keys,
                alt_keys,
            } => {
                let prev = &self.host.env.input.bindings;
                let mut kb = KeyBindings376::default();
                for i in 0..47 {
                    kb.primary_keys[i] = if keys[i] != 0 {
                        i32::from(keys[i])
                    } else if prev.primary_keys[i] >= 256 {
                        prev.primary_keys[i]
                    } else {
                        -1
                    };
                    kb.secondary_keys[i] = if alt_keys[i] != 0 {
                        i32::from(alt_keys[i])
                    } else if prev.secondary_keys[i] >= 256 {
                        prev.secondary_keys[i]
                    } else {
                        -1
                    };
                }
                self.host.env.input.bindings = kb.clone();
                let vfs = Arc::clone(&self.host.env.vfs);
                let mut hdr = NamedStreamHdr256::default();
                let label = b"Keyboard";
                hdr.name[..label.len()].copy_from_slice(label);
                let res = open_or_create_profile(vfs, &profile_path).and_then(|(p, _)| {
                    p.write_device_bindings(
                        PL1_STREAM_DEV_000,
                        &Pl1DeviceBindings {
                            raw_header: hdr,
                            bindings: kb,
                        },
                    )
                });
                if let Err(err) = res {
                    log::warn!("live_game: SaveKeyBindings({profile_path}) failed: {err}");
                    self.last_status_note = Some(format!("key bindings save failed: {err}"));
                }
            }
            UiAction::SaveGamepadBindings {
                profile_path,
                device_name,
                button_keys,
            } => {
                self.controller_profile.apply_action_buttons(&button_keys);
                self.ui.active_gamepad_keys = button_keys;
                let mut kb = KeyBindings376::default();
                for (i, &btn) in button_keys.iter().enumerate() {
                    kb.primary_keys[i] = if (0..16).contains(&btn) {
                        i32::from(btn)
                    } else {
                        -1
                    };
                }
                let vfs = Arc::clone(&self.host.env.vfs);
                let mut hdr = NamedStreamHdr256::default();
                let bytes = openkor_formats::cp1251::encode_cp1251(&device_name);
                let copy_len = bytes.len().min(hdr.name.len().saturating_sub(1));
                hdr.name[..copy_len].copy_from_slice(&bytes[..copy_len]);
                let res = open_or_create_profile(vfs, &profile_path).and_then(|(p, _)| {
                    p.write_device_bindings(
                        PL1_STREAM_DEV_001,
                        &Pl1DeviceBindings {
                            raw_header: hdr,
                            bindings: kb,
                        },
                    )
                });
                if let Err(err) = res {
                    log::warn!("live_game: SaveGamepadBindings({profile_path}) failed: {err}");
                    self.last_status_note = Some(format!("gamepad bindings save failed: {err}"));
                }
            }
            UiAction::DeleteReplay { replay_name } => {
                let _ = self.host.env.vfs.remove_file(&format!("{replay_name}.tr"));
                let _ = self.host.env.vfs.remove_file(&format!("{replay_name}.mvp"));
            }
            UiAction::SetRecordReplay { enabled, film_name } => {
                self.record_replay_enabled = enabled;
                self.record_replay_name = sanitize_replay_name(&film_name);
                self.ui.options.record_replay_enabled = enabled;
                self.ui.options.record_replay_name = self.record_replay_name.clone();
            }
            UiAction::PlayReplay { replay_name } => {
                match TrReplay::load_from_vfs(self.host.env.vfs.as_ref(), &replay_name) {
                    Ok(replay) => {
                        let mut sp = self.ui.options.sp;
                        sp.arcade = replay.header.difficulty != 0;
                        sp.weather = i16::from(replay.header.weather_mode);
                        sp.traffic = i16::from(replay.header.traffic_mode);
                        let drv = replay.header.driver_name.clone();
                        self.recording_replay = None;
                        self.playing_replay =
                            Some(ActiveReplayPlayback::new(replay_name.clone(), replay));
                        self.sync_effective_collision_patches();
                        self.enqueue_world_load(PendingWorldLoadKind::NewGame {
                            driver_name: drv,
                            options: sp,
                        });
                    }
                    Err(err) => {
                        log::warn!("live_game: failed to open replay '{replay_name}': {err}");
                        self.last_status_note = Some(format!("Replay load failed: {err}"));
                    }
                }
            }
            UiAction::ReplayControl(cmd) => match cmd {
                ReplayCommand::Off => {
                    self.execute_ui_actions(vec![UiAction::ReturnToMainMenu]);
                }
                ReplayCommand::Restart => {
                    if let Some(name) = self
                        .playing_replay
                        .as_ref()
                        .map(|pb| pb.replay_name.clone())
                        .filter(|n| !n.is_empty())
                    {
                        self.execute_ui_actions(vec![UiAction::PlayReplay { replay_name: name }]);
                    } else if let Some(pb) = self.playing_replay.as_mut() {
                        pb.cursor = 0;
                        pb.elapsed_ms = 0.0;
                        pb.paused = false;
                        pb.step_once = false;
                        pb.speed_scale = 1.0;
                    }
                }
                ReplayCommand::Stop => {
                    if let Some(pb) = self.playing_replay.as_mut() {
                        pb.paused = true;
                        pb.step_once = false;
                    }
                }
                ReplayCommand::Play => {
                    if let Some(pb) = self.playing_replay.as_mut() {
                        pb.paused = false;
                        pb.step_once = false;
                        pb.speed_scale = 1.0;
                    }
                }
                ReplayCommand::StepForward => {
                    if let Some(pb) = self.playing_replay.as_mut() {
                        pb.paused = true;
                        pb.step_once = true;
                    }
                }
                ReplayCommand::StepBack => {
                    // shortcut: `.tr` replays store input deltas without world state snapshots,
                    // so StepBack rewinds only the input cursor; upgrade when snapshots exist.
                    if let Some(pb) = self.playing_replay.as_mut() {
                        let frame_ms = self.config.fixed_dt_secs * 1000.0;
                        pb.paused = true;
                        pb.step_once = false;
                        pb.cursor = pb.cursor.saturating_sub(1);
                        pb.elapsed_ms = (pb.elapsed_ms - frame_ms).max(0.0);
                    }
                }
                ReplayCommand::SlowReverse => {
                    // shortcut: reverse simulation is unavailable without world state snapshots,
                    // so SlowReverse maps to 0.5x slow-motion inspection playback.
                    if let Some(pb) = self.playing_replay.as_mut() {
                        pb.paused = false;
                        pb.step_once = false;
                        pb.speed_scale = 0.5;
                        self.active_screen_notice = Some(("Повтор: 0.5x".to_owned(), 1500.0));
                    }
                }
                ReplayCommand::Slower => {
                    if let Some(pb) = self.playing_replay.as_mut() {
                        pb.speed_scale = (pb.speed_scale * 0.5).clamp(0.25, 4.0);
                        self.active_screen_notice =
                            Some((format!("Повтор: {}x", pb.speed_scale), 1500.0));
                    }
                }
                ReplayCommand::Faster => {
                    if let Some(pb) = self.playing_replay.as_mut() {
                        pb.speed_scale = (pb.speed_scale * 2.0).clamp(0.25, 4.0);
                        self.active_screen_notice =
                            Some((format!("Повтор: {}x", pb.speed_scale), 1500.0));
                    }
                }
            },
            UiAction::ReturnToMainMenu => {
                self.mp.session.destroy(self.mp.transport.as_mut());
                self.mp.last_start_cfg = None;
                self.mp.host_options = None;
                self.mp.connect_elapsed_ms = 0.0;
                self.mp.endgame_elapsed_ms = 0.0;
                self.ui.mp_mode = 0;
                let _ = self.close_active_movie_raw();
                self.deferred_new_game = None;
                self.flush_cab_fov_if_dirty();
                self.finalize_replay_recording();
                self.playing_replay = None;
                self.sync_effective_collision_patches();
                self.ffb_state
                    .reset(&mut self.gamepads, self.sim_now_ms.max(0.0) as u64);
                if self.world_loaded {
                    self.host.unload_world();
                    self.world_loaded = false;
                }
                self.pending_stale_cluster_unload = true;
                self.paused = false;
                self.host.env.paused = false;
                self.dev_sim_paused = false;
                self.dev_step_once = false;
                self.dev_scenario_runner = None;
                self.active_notice_card = None;
                self.active_screen_notice = None;
                self.cached_context_panel = None;
                self.ui.economy = None;
                self.ui.screen = UiScreen::MainMenu {
                    selected_ring: 4,
                    notice: None,
                };
                self.reset_transient_dev_state();
                self.needs_scene_grab = false;
                self.was_frozen_backdrop = false;
                self.cached_esc_thumbnail = None;
                self.pending_load = None;
                self.exit_photo_mode();
                self.stop_active_cutscene();
                self.free_cam.active = false;
                self.renderer.cam_feel.reset_look();
                self.renderer.cam_feel.reset_on_snap();
                self.renderer.reset_transient_fx();
                self.host.env.scene.graph.snap_dynamic_poses();
                self.sim_accum = 0.0;
                self.last_render_alpha = 1.0;
                self.radar_state.reset();
                self.windscreen.reset();
                self.ui.hud.close_side_panels();
                self.clear_radio_pager();
                // Retail `Game_Leave` (`game_shell.cpp:5193-5196`): soundtrack stops on return
                // to the front-end Main Menu and resumes only when world simulation starts.
                self.audio.stop_music();
                self.audio.update(None, &WorldAudioFrameInput::default());
                self.reset_touch_input_session();
                self.host.env.input.clear_keys();
            }
            UiAction::QuitApp => {
                if self.world_loaded
                    && self
                        .host
                        .env
                        .mp_sync
                        .as_ref()
                        .is_some_and(|mp| mp.config.is_host)
                {
                    self.host.send_mp_end_game(END_GAME_PHASE_HOST_LEFT);
                    self.host
                        .pump_multiplayer_transport(self.mp.transport.as_mut());
                }
                self.mp.session.destroy(self.mp.transport.as_mut());
                self.flush_cab_fov_if_dirty();
                self.finalize_replay_recording();
                self.playing_replay = None;
                self.sync_effective_collision_patches();
                self.ffb_state
                    .reset(&mut self.gamepads, self.sim_now_ms.max(0.0) as u64);
                self.should_quit = true;
            }
            UiAction::SetPaused(p) => {
                // Opening ESC menu freezes via `ui.freezes_world_with_backdrop()` and clears
                // manual pause so `m16\pause.msk` never overlaps ESC sidebars.
                if !p || self.ui.screen.is_esc_modal() {
                    self.paused = false;
                    self.host.env.paused = false;
                } else {
                    self.paused = true;
                    self.host.env.paused = true;
                }
            }
            UiAction::ApplyOptions(opts) => {
                self.renderer.show_mirror = opts.show_mirror;
                self.renderer.wireframe = opts.wireframe;
                self.apply_auto_gearbox_to_player_cab(opts.auto_gearbox);
                self.host.env.input.pedal_sens_pct = opts.steer_sens;
                self.host.env.input.grip_ease_pct = opts.steer_center;
                self.audio.set_music_shuffle(opts.music_shuffle);
                if !self.world_loaded || self.ui.is_front_end() {
                    self.audio.set_music_enabled(opts.music_enabled);
                } else if opts.music_enabled != self.audio.is_music_enabled() {
                    let vfs = Arc::clone(&self.host.env.vfs);
                    let _ = self.audio.toggle_music(vfs.as_ref());
                }
                if opts.muted != self.audio.is_muted() {
                    let _ = self.audio.toggle_mute();
                }
                self.audio.set_channel_volumes(
                    (f32::from(opts.sfx_vol) / 100.0).clamp(0.0, 1.0),
                    f32::from(opts.music_vol) / 100.0,
                    f32::from(opts.engine_vol) / 100.0,
                    f32::from(opts.skid_vol) / 100.0,
                );
                let prev_detail = self.renderer.detail_level;
                let prev_quality = self.renderer.quality_level;
                self.apply_graphics_and_controller_options(&opts, true);
                if self.was_frozen_backdrop
                    && (self.renderer.detail_level != prev_detail
                        || self.renderer.quality_level != prev_quality)
                {
                    self.needs_scene_grab = true;
                }
                // Persist to `TRUCK.INI` on commit, not on live ESC slider drag previews.
                if !matches!(
                    self.ui.screen,
                    UiScreen::EscSound { .. } | UiScreen::EscControls { .. }
                ) {
                    self.save_persisted_truck_ini(&opts, &self.ui.active_driver);
                }
            }
            _ => unreachable!("routed by execute_ui_actions: {act:?}"),
        }
    }

    fn exec_gameplay_economy_action(&mut self, act: UiAction) {
        match act {
            UiAction::ToggleCameraMode => {
                self.pending_replay_edges |= 1 << 4;
                self.renderer.cam_feel.reset_look();
                self.host.env.input.pulse_touch_action(20);
            }
            UiAction::ToggleHeadlights => {
                self.pending_replay_edges |= 1 << 0;
                self.toggle_headlights(false);
            }
            UiAction::ToggleHitch => {
                self.pending_replay_edges |= 1 << 2;
                self.toggle_hitch();
            }
            UiAction::GearUp => {
                self.host.env.input.pulse_touch_action(5);
            }
            UiAction::GearDown => {
                self.host.env.input.pulse_touch_action(6);
            }
            UiAction::ToggleIgnition => {
                self.check_ignition_out_of_fuel_prompt();
                self.host.env.input.pulse_touch_action(41);
            }
            UiAction::ToggleWipers => {
                self.pending_replay_edges |= 1 << 3;
                self.windscreen.toggle_wipers();
                self.host.env.input.pulse_touch_action(38);
            }
            UiAction::CyclePager => {
                self.cycle_radio_pager();
            }
            UiAction::Call911Recovery => {
                if self.world_loaded {
                    let (outcome, fee, used_car_warn) = self.host.ui_call_911_recovery(true);
                    self.snap_interp_after_mutation();
                    match outcome {
                        2 => {
                            // Retail `Shell_PayRepair` (`game_shell.cpp:6149`): `mess[12]`
                            let msg = self.ui.mess.get_utf8(12);
                            let text = if msg.is_empty() {
                                "НЕДОСТАТОЧНО ДЕНЕГ".to_owned()
                            } else {
                                msg.to_owned()
                            };
                            self.push_pager_message(text);
                            self.last_status_note =
                                Some("911: Insufficient funds (towed only)".to_owned());
                        }
                        1 => {
                            if used_car_warn {
                                let m119 = self.ui.mess.get_utf8(119);
                                if !m119.is_empty() {
                                    self.push_pager_message(m119.to_owned());
                                }
                            }
                            // Retail `Shell_PayRepair` (`game_shell.cpp:6172`): `mess[9]` = `"ПЛАТА ЗА ВЫЗОВ $%d"`
                            let tpl = self.ui.mess.get_utf8(9);
                            let text = if tpl.is_empty() {
                                format!("ПЛАТА ЗА ВЫЗОВ ${fee}")
                            } else {
                                tpl.replace("%d", &fee.to_string())
                            };
                            self.push_pager_message(text);
                            self.audio
                                .trigger_event(WorldAudioEvent::Repair { volume: 0.75 });
                            self.last_status_note = Some(format!("911: Towed (${fee})"));
                        }
                        _ => {
                            self.audio
                                .trigger_event(WorldAudioEvent::Repair { volume: 0.75 });
                            self.last_status_note = Some("911: Towed to nearest road".to_owned());
                        }
                    }
                }
            }
            UiAction::CallHelpers => {
                if self.world_loaded
                    && let Some(pid) = self
                        .host
                        .world
                        .ai
                        .players
                        .values()
                        .find(|p| p.kind == 1)
                        .map(|p| p.id)
                {
                    self.host.world.with_ai(&mut self.host.env, |ai, ah| {
                        ai.call_helpers(pid, ah);
                    });
                }
            }
            UiAction::CallMafia => {
                if self.world_loaded
                    && let Some(pid) = self
                        .host
                        .world
                        .ai
                        .players
                        .values()
                        .find(|p| p.kind == 1)
                        .map(|p| p.id)
                {
                    self.host.world.with_ai(&mut self.host.env, |ai, ah| {
                        ai.call_mafia(pid, ah);
                    });
                }
            }
            UiAction::InteractWarehouseBay {
                town_sort_key,
                bay,
                unload,
            } => {
                if self.world_loaded {
                    match self
                        .host
                        .ui_interact_warehouse_bay(town_sort_key, bay, unload)
                    {
                        UiWarehouseInteractOutcome::Loaded => {
                            self.audio.trigger_event(WorldAudioEvent::OrderLoaded);
                            self.ui.hud.trigger_f3_peek();
                            self.last_status_note = Some(format!("Loaded cargo bay #{bay}"));
                        }
                        UiWarehouseInteractOutcome::Unloaded => {
                            self.audio.trigger_event(WorldAudioEvent::OrderLoaded);
                            self.ui.hud.trigger_f3_peek();
                            self.last_status_note = Some("Unloaded cargo".to_owned());
                        }
                        UiWarehouseInteractOutcome::None => {}
                    }
                }
            }
            UiAction::InteractPresent { present_id } => {
                if self.world_loaded && self.host.ui_interact_present(present_id) {
                    self.audio.trigger_event(WorldAudioEvent::OrderLoaded);
                    self.ui.hud.trigger_f3_peek();
                    self.last_status_note = Some(format!("Loaded present #{present_id}"));
                }
            }
            UiAction::DropOrdersForfeit => {
                if self.world_loaded && self.host.ui_drop_orders_forfeit() {
                    self.audio.trigger_event(WorldAudioEvent::OrderDropped);
                    self.last_status_note = Some("Cargo order forfeited".to_owned());
                }
            }
            UiAction::BuyParkedVehicle { target_pid } => {
                if self.world_loaded && self.host.ui_swap_vehicle_with_driver(target_pid, false) {
                    self.trailer_hud_state = 0;
                    self.trailer_detached_at_secs = -10.0;
                    self.audio.trigger_event(WorldAudioEvent::OrderLoaded);
                    self.last_status_note = Some("Purchased parked vehicle".to_owned());
                    // Deviation DEV-054: parked vehicle purchase achievement check (`Peterbilt`/`Gazelle1C`).
                    self.sync_achievement_suppression();
                    if let Some(car_node) = self.attached_player_car_type_name() {
                        let _ = self.achievements.record_vehicle_purchased(&car_node);
                        self.flush_achievements_if_dirty();
                    }
                }
            }
            UiAction::HireNearbyDriver { target_pid } => {
                if self.world_loaded && self.host.ui_hire_nearby_driver(target_pid) {
                    self.audio.trigger_event(WorldAudioEvent::OrderLoaded);
                    self.last_status_note = Some("Hired freelance driver".to_owned());
                }
            }
            UiAction::EnterStationCabPark => {
                if self.world_loaded {
                    self.host.ui_park_cab_for_service();
                }
            }
            UiAction::LeaveStationCabRestore => {
                if self.world_loaded {
                    self.host.ui_restore_cab_from_service();
                }
            }
            UiAction::GasStationStartPump => {
                self.audio.trigger_event(WorldAudioEvent::Refuel);
            }
            UiAction::GasStationFinishPump {
                initial_liters,
                pumped_liters,
            } => {
                if self.world_loaded {
                    let (ok, cost) = self
                        .host
                        .ui_apply_refuel_liters(initial_liters, pumped_liters);
                    if ok {
                        let tpl = self.ui.mess.get_utf8(11);
                        let msg = if tpl.is_empty() {
                            format!("ЗАПРАВКА ${cost}")
                        } else {
                            tpl.replace("%d", &cost.to_string())
                        };
                        self.push_pager_message(msg);
                    }
                }
            }
            UiAction::ServiceApplyTransaction {
                upgrades,
                repairs,
                all_repairs,
            } => {
                if self.world_loaded {
                    match self
                        .host
                        .ui_apply_service_transaction(&upgrades, &repairs, all_repairs)
                    {
                        UiServiceOutcome::Paid {
                            cost,
                            used_car_warn,
                        } => {
                            if used_car_warn {
                                let m119 = self.ui.mess.get_utf8(119);
                                if !m119.is_empty() {
                                    self.push_pager_message(m119.to_owned());
                                }
                                // Deviation DEV-054: STO used-car service achievement (`ACH_USED_CAR_SERVICED`).
                                self.sync_achievement_suppression();
                                let _ = self.achievements.record_used_car_serviced();
                                self.flush_achievements_if_dirty();
                            }
                            let tpl = self.ui.mess.get_utf8(10);
                            let msg = if tpl.is_empty() {
                                format!("РЕМОНТ ${cost}")
                            } else {
                                tpl.replace("%d", &cost.to_string())
                            };
                            self.push_pager_message(msg);
                            self.audio
                                .trigger_event(WorldAudioEvent::Repair { volume: 0.75 });
                            self.ui.economy = None;
                            self.host.ui_restore_cab_from_service();
                        }
                        UiServiceOutcome::InsufficientFunds => {
                            let m12 = self.ui.mess.get_utf8(12);
                            self.push_pager_message(if m12.is_empty() {
                                "НЕДОСТАТОЧНО ДЕНЕГ".to_owned()
                            } else {
                                m12.to_owned()
                            });
                        }
                        UiServiceOutcome::NoChange => {}
                    }
                }
            }
            UiAction::FireHiredDriver { target_pid } => {
                if self.world_loaded && self.host.ui_fire_hired_driver(target_pid) {
                    self.cached_exchange =
                        map_exchange_screen(self.host.ui_query_exchange_screen());
                }
            }
            UiAction::SwapVehicleWithDriver { target_pid } => {
                if self.world_loaded && self.host.ui_swap_vehicle_with_driver(target_pid, true) {
                    self.trailer_hud_state = 0;
                    self.trailer_detached_at_secs = -10.0;
                    self.cached_exchange =
                        map_exchange_screen(self.host.ui_query_exchange_screen());
                }
            }
            UiAction::RequestCbRadioScan => {
                if self.world_loaded {
                    self.cached_cb_order = None;
                    let raw = self.host.ui_scan_cb_radio_targets();
                    self.cached_cb_targets = raw.map(|opt| {
                        opt.map(|t| CbTargetSnapshot {
                            class_idx: t.class_idx,
                            variant: t.variant,
                            player_id: t.player_id,
                            name: t.name,
                            portrait_idx: t.portrait_idx,
                            is_female: t.is_female,
                            offer_disabled: t.offer_disabled,
                            offer_refusal_flag: t.offer_refusal_flag,
                            offer_prices: t.offer_prices,
                            can_order_truck: t.can_order_truck,
                        })
                    });
                    if let Some(EconomyDialog::CbRadio { selected_cls }) = self.ui.economy.as_mut()
                        && self.cached_cb_targets[*selected_cls % 5].is_none()
                        && let Some(first) = self.cached_cb_targets.iter().position(Option::is_some)
                    {
                        *selected_cls = first;
                    }
                }
            }
            UiAction::RequestCbVehicleOrderPreview {
                target_pid,
                model_idx,
                color_idx,
                step_dir,
            } => {
                if self.world_loaded {
                    self.cached_cb_order = self
                        .host
                        .ui_prepare_cb_vehicle_order(target_pid, model_idx, color_idx, step_dir)
                        .map(|o| CbVehicleOrderSnapshot {
                            model_idx: o.model_idx,
                            color_idx: o.color_idx,
                            total_models: o.total_models,
                            total_colors: o.total_colors,
                            mask_name: o.mask_name,
                            preview_vfs_path: o.preview_vfs_path,
                            model_display_name: o.model_display_name,
                            power_hp: o.power_hp,
                            payload_kg: o.payload_kg,
                            location: o.location,
                            order_fee: o.order_fee,
                        });
                    if let Some(ref ord) = self.cached_cb_order
                        && let Some(EconomyDialog::CbConversation {
                            truck_model_idx,
                            truck_color_idx,
                            ..
                        }) = self.ui.economy.as_mut()
                    {
                        *truck_model_idx = ord.model_idx;
                        *truck_color_idx = ord.color_idx;
                    }
                }
            }
            UiAction::ExecuteCbOffer {
                target_pid,
                offer_mask,
            } => {
                if self.world_loaded {
                    let _ = self.host.ui_execute_cb_offer(target_pid, offer_mask);
                }
            }
            UiAction::ExecuteCbRoadsideRepair => {
                if self.world_loaded {
                    let (outcome, fee, used_warn) = self.host.ui_execute_cb_roadside_repair();
                    match outcome {
                        2 => {
                            let m12 = self.ui.mess.get_utf8(12);
                            self.push_pager_message(if m12.is_empty() {
                                "НЕДОСТАТОЧНО ДЕНЕГ".to_owned()
                            } else {
                                m12.to_owned()
                            });
                        }
                        1 => {
                            if used_warn {
                                let m119 = self.ui.mess.get_utf8(119);
                                if !m119.is_empty() {
                                    self.push_pager_message(m119.to_owned());
                                }
                            }
                            let tpl = self.ui.mess.get_utf8(10);
                            let msg = if tpl.is_empty() {
                                format!("РЕМОНТ ${fee}")
                            } else {
                                tpl.replace("%d", &fee.to_string())
                            };
                            self.push_pager_message(msg);
                            self.audio
                                .trigger_event(WorldAudioEvent::Repair { volume: 0.75 });
                        }
                        _ => {}
                    }
                }
            }
            UiAction::ExecuteCbOrderVehicle {
                target_pid,
                model_idx,
                color_idx,
            } => {
                if self.world_loaded
                    && self
                        .host
                        .ui_execute_cb_order_vehicle(target_pid, model_idx, color_idx)
                {
                    self.audio.trigger_event(WorldAudioEvent::OrderLoaded);
                }
            }
            UiAction::PlayNamedSfx { alias, gain } => {
                let _ = self.audio.trigger_named_sfx(&alias, gain);
            }
            UiAction::ContinueAfterWin => {
                self.host.env.play_trirr_movie = false;
                self.host.env.ui_events.pending_end_game = None;
                self.ui.economy = None;
            }
            _ => unreachable!("routed by execute_ui_actions: {act:?}"),
        }
    }

    fn exec_multiplayer_action(&mut self, act: UiAction) {
        match act {
            UiAction::MpStartHost { options } => {
                self.ui.options.mp = options.clone();
                self.ui.options.sp.arcade = options.arcade;
                let vfs = Arc::clone(&self.host.env.vfs);
                save_truck_ini_options(vfs.as_ref(), &self.ui.options, &self.ui.active_driver);
                self.mp.session.destroy(self.mp.transport.as_mut());
                self.mp.session.connection_mode = if options.use_ip_address {
                    ConnectionMode::Address
                } else {
                    ConnectionMode::Lan
                };
                self.mp.session.init(
                    self.mp.transport.as_mut(),
                    self.config.mp_port,
                    "",
                    self.config.mp_send_rate_hz,
                );
                let host_nick = encode_cp1251(&self.ui.active_driver);
                if self
                    .mp
                    .session
                    .init_as_host(self.mp.transport.as_mut(), &host_nick)
                {
                    self.mp.host_options = Some(options);
                    self.mp.connect_elapsed_ms = 0.0;
                } else {
                    self.mp.session.destroy(self.mp.transport.as_mut());
                    self.mp.host_options = None;
                    self.ui.screen = UiScreen::MpPopup {
                        kind: MpPopupKind::Notice {
                            mess_id: 68,
                            fallback: "Connection error".to_owned(),
                        },
                        selected_btn: 0,
                    };
                }
            }
            UiAction::MpStartJoin {
                use_ip_address,
                address,
                selected_vehicle,
                selected_color,
            } => {
                self.mp.session.destroy(self.mp.transport.as_mut());
                self.mp.session.connection_mode = if use_ip_address {
                    ConnectionMode::Address
                } else {
                    ConnectionMode::Lan
                };
                self.mp.join_vehicle = (selected_vehicle, selected_color);
                self.mp.connect_elapsed_ms = 0.0;
                self.mp.session.init(
                    self.mp.transport.as_mut(),
                    self.config.mp_port,
                    if use_ip_address { &address } else { "" },
                    self.config.mp_send_rate_hz,
                );
            }
            UiAction::MpLaunchGame => {
                if self.mp.session.is_on && self.mp.session.role == SessionRole::Host {
                    let mp_opts = self
                        .mp
                        .host_options
                        .clone()
                        .unwrap_or_else(|| self.ui.options.mp.clone());
                    let setup = self.mp.session.broadcast_race_setup(
                        self.mp.transport.as_mut(),
                        mp_opts.race_type,
                        mp_opts.traffic.clamp(0, 100) as u8,
                        mp_opts.weather.clamp(0, 100) as u8,
                        mp_opts.day_length.clamp(0, 100) as u8,
                    );
                    let lobby_nicknames = setup
                        .nicknames
                        .iter()
                        .map(|b| decode_cp1251(b))
                        .collect::<Vec<_>>();
                    let cfg = MultiplayerStartConfig {
                        is_host: true,
                        race_type: MultiplayerRaceType::from_u8(setup.race_type),
                        arcade: mp_opts.arcade,
                        traffic_pct: setup.traffic_size,
                        weather_pct: setup.weather,
                        day_pct: setup.day_size,
                        driver_name: self.ui.active_driver.clone(),
                        selected_vehicle: mp_opts.selected_vehicle,
                        selected_color: mp_opts.selected_color,
                        local_player_index: self.mp.session.local_player_index,
                        lobby_slot: self.mp.session.lobby_slot,
                        players_count: setup.players_count.max(1),
                        lobby_nicknames,
                        local_transport_id: self.mp.transport.local_player_id(),
                        remote_transport_ids: self.mp.transport.remote_players(),
                        peer_slots: self.mp.session.peer_lobby_slots(),
                        send_rate_hz: self.config.mp_send_rate_hz,
                    };
                    self.mp.last_start_cfg = Some(cfg.clone());
                    self.enqueue_mp_load(cfg);
                }
            }
            UiAction::MpRetryJoin => {
                self.mp.connect_elapsed_ms = 0.0;
            }
            UiAction::MpCancelLobby => {
                self.mp.session.destroy(self.mp.transport.as_mut());
                self.mp.host_options = None;
                self.mp.connect_elapsed_ms = 0.0;
            }
            UiAction::MpStartRace => {
                if self.world_loaded && self.host.env.mp_sync.is_some() {
                    self.host.host_start_mp_race();
                    self.host
                        .pump_multiplayer_transport(self.mp.transport.as_mut());
                }
            }
            UiAction::MpRestartRace => {
                if self.world_loaded
                    && self
                        .host
                        .env
                        .mp_sync
                        .as_ref()
                        .is_some_and(|mp| mp.config.is_host)
                {
                    self.host.send_mp_restart_race();
                    self.host
                        .pump_multiplayer_transport(self.mp.transport.as_mut());
                    self.enqueue_mp_restart_from_last_cfg();
                }
            }
            UiAction::MpReturnToMainMenu => {
                if self.world_loaded
                    && self
                        .host
                        .env
                        .mp_sync
                        .as_ref()
                        .is_some_and(|mp| mp.config.is_host)
                {
                    self.host.send_mp_end_game(END_GAME_PHASE_HOST_LEFT);
                    self.host
                        .pump_multiplayer_transport(self.mp.transport.as_mut());
                }
                self.execute_ui_actions(vec![UiAction::ReturnToMainMenu]);
                self.ui.screen = UiScreen::MainMenu {
                    selected_ring: 5,
                    notice: None,
                };
            }
            _ => unreachable!("routed by execute_ui_actions: {act:?}"),
        }
    }

    fn exec_dev_action(&mut self, act: UiAction) {
        // Deviation DEV-054: mark the active session as cheat-tainted on any gameplay-mutating
        // `dev_menu` action (non-gameplay diagnostics/graphics/camera tuning stay untainted).
        let taints_achievements = match &act {
            UiAction::ServiceRepair { free } | UiAction::ServiceRefuel { free } => *free,
            UiAction::HireDriver
            | UiAction::TeleportTown { .. }
            | UiAction::SetTimeOfDay { .. }
            | UiAction::GrantMoneyCheat { .. }
            | UiAction::ClearPoliceLaw
            | UiAction::DevSpawnVehicle { .. }
            | UiAction::DevAttachTrailer { .. }
            | UiAction::DevDetachTrailer
            | UiAction::DevInstallAllUpgrades
            | UiAction::DevPlaceOnRoad
            | UiAction::DevGrantLicenses { .. }
            | UiAction::DevSetMoney { .. }
            | UiAction::DevSpawnHazard { .. }
            | UiAction::DevSetTimeSpeed { .. }
            | UiAction::DevSetWeatherIntensity { .. }
            | UiAction::DevSetWeatherZone { .. }
            | UiAction::DevTeleportToFreeCam
            | UiAction::DevTeleportXyz { .. }
            | UiAction::DevClearNearbyTraffic => true,
            UiAction::ToggleFreeCam => !self.free_cam.active,
            UiAction::DevSetBackgroundFlags {
                god_mode,
                inf_fuel,
                ignore_police,
                reveal_map,
                freeze_time,
                freeze_weather,
                ..
            } => {
                *god_mode
                    || *inf_fuel
                    || *ignore_police
                    || *reveal_map
                    || *freeze_time
                    || *freeze_weather
            }
            UiAction::DevRunScenarioFile { path } => find_builtin_cutscene(path).is_none(),
            _ => false,
        };
        if taints_achievements {
            self.achievements.mark_cheat_tainted();
        }

        match act {
            UiAction::ServiceRepair { free } => {
                if self.is_world_ready() {
                    self.host.ui_full_repair(free, 0.0);
                }
            }
            UiAction::ServiceRefuel { free } => {
                if self.is_world_ready() {
                    self.host.ui_refuel_player(free, 0.0);
                }
            }
            UiAction::HireDriver => {
                if self.is_world_ready() {
                    let ok = self.host.ui_hire_first_free_driver();
                    self.last_status_note = Some(if ok {
                        "Hired new driver".to_owned()
                    } else {
                        "No free drivers available".to_owned()
                    });
                }
            }
            UiAction::TeleportTown { town_index } => {
                if self.is_world_ready() && self.host.ui_teleport_to_town_approach(town_index, 16.0)
                {
                    self.snap_interp_after_mutation();
                    if self.free_cam.active
                        && let Some(pcar) = self
                            .host
                            .world
                            .core
                            .player_view
                            .validated_player_car(&self.host.world.core.vehicles)
                        && let Some(body) = self
                            .host
                            .world
                            .core
                            .vehicles
                            .get(pcar)
                            .and_then(|v| self.host.world.core.fleet.get(v.body))
                    {
                        let m = body.active_matrix().m;
                        self.free_cam.pos = Vec3::new(m[9], m[10], m[11] + 3.5);
                    }
                }
            }
            UiAction::SetTimeOfDay { hour } => {
                if self.is_world_ready() {
                    let prev_hour = self.host.world.core.weather.dev_hour();
                    self.host.world.core.weather.dev_set_hour(hour);
                    if (prev_hour - hour).abs() > 0.01 {
                        self.renderer.invalidate_env_probe_cache();
                    }
                }
            }
            UiAction::ToggleFreeCam => {
                self.toggle_free_cam();
            }
            UiAction::GrantMoneyCheat { amount } => {
                if self.is_world_ready() {
                    self.host.ui_grant_money(f64::from(amount));
                }
            }
            UiAction::ClearPoliceLaw => {
                if self.is_world_ready() {
                    self.host.ui_clear_police_and_mafia();
                }
            }
            UiAction::NextMusicTrack => {
                let vfs = Arc::clone(&self.host.env.vfs);
                let _ = self.audio.next_music_track(vfs.as_ref());
            }
            UiAction::DevToggleSimPause(paused) => {
                self.dev_sim_paused = paused;
            }
            UiAction::DevStepSimOneFrame => {
                self.dev_sim_paused = true;
                self.dev_step_once = true;
            }
            UiAction::DevSpawnVehicle { veh_idx, skin_slot } => {
                if self.is_world_ready() && self.host.ui_spawn_player_vehicle(veh_idx, skin_slot) {
                    self.audio_baseline_ready = false;
                    self.prev_player_effect_state = 0;
                    self.trailer_hud_state = 0;
                    self.trailer_detached_at_secs = -10.0;
                    self.windscreen.reset();
                    self.snap_interp_after_mutation();
                }
            }
            UiAction::DevAttachTrailer { tr_idx, skin_slot } => {
                if self.is_world_ready() {
                    let _ = self.host.ui_attach_semi_trailer(tr_idx, skin_slot);
                }
            }
            UiAction::DevDetachTrailer => {
                if self.is_world_ready() {
                    let _ = self.host.ui_detach_semi_trailer();
                }
            }
            UiAction::DevInstallAllUpgrades => {
                if self.is_world_ready() {
                    self.host.ui_install_all_upgrades();
                }
            }
            UiAction::DevPlaceOnRoad => {
                if self.is_world_ready() {
                    self.host.ui_place_on_road();
                    self.snap_interp_after_mutation();
                }
            }
            UiAction::DevGrantLicenses { count } => {
                if self.is_world_ready() {
                    self.host.ui_grant_licenses(count, 720.0);
                }
            }
            UiAction::DevSetMoney { amount } => {
                if self.is_world_ready() {
                    self.host.ui_set_money(f64::from(amount));
                }
            }
            UiAction::DevSetBackgroundFlags {
                god_mode,
                inf_fuel,
                ignore_police,
                reveal_map,
                freeze_time,
                locked_hour,
                freeze_weather,
                locked_weather,
            } => {
                self.dev_god_mode = god_mode;
                self.dev_inf_fuel = inf_fuel;
                self.dev_ignore_police = ignore_police;
                self.dev_freeze_time = freeze_time;
                self.dev_locked_hour = locked_hour;
                self.dev_freeze_weather = freeze_weather;
                self.dev_locked_weather = locked_weather;
                if self.is_world_ready() {
                    let prev_reveal = self.host.env.ui_events.map_reveal;
                    self.host.ui_set_map_reveal(reveal_map);
                    if prev_reveal != reveal_map {
                        self.rebuild_map_cache();
                    }
                    self.host.ui_set_ignore_police(ignore_police);
                }
            }
            UiAction::DevSpawnHazard { kind, count } => {
                if self.is_world_ready() {
                    let lats: &[f32] = if count >= 3 {
                        &[-1.4, 0.0, 1.4]
                    } else {
                        &[0.0]
                    };
                    for &lat in lats {
                        let _ = self.host.ui_spawn_road_hazard_ahead(kind, 25.0, lat);
                    }
                }
            }
            UiAction::DevSetTimeSpeed { mult } => {
                if self.is_world_ready() {
                    let base = *self.dev_base_day_len.get_or_insert_with(|| {
                        self.host.world.core.weather.dev_day_len().max(0.05)
                    });
                    let scaled = (base / f64::from(mult.max(0.1))).clamp(0.005, 10.0);
                    self.host.world.core.weather.dev_set_day_len(scaled);
                }
            }
            UiAction::DevSetWeatherIntensity { level, zone } => {
                if self.is_world_ready() {
                    self.host.ui_set_weather_level(level, zone);
                    self.renderer.snap_surface_wetness();
                }
            }
            UiAction::DevSetWeatherZone { zone } => {
                if self.is_world_ready() {
                    self.host.ui_set_uniform_zone(zone);
                    self.renderer.snap_surface_wetness();
                }
            }
            UiAction::DevSetFreeCamSpeed { speed } => {
                self.free_cam.speed = speed.clamp(5.0, 400.0);
            }
            UiAction::DevTeleportToFreeCam => {
                if self.is_world_ready() {
                    let p = self.free_cam.pos;
                    self.host
                        .ui_teleport_to_xyz(p.x, p.y, p.z - 1.2, self.free_cam.yaw, false);
                    self.snap_interp_after_mutation();
                }
            }
            UiAction::DevTeleportXyz { x, y, z } => {
                if self.is_world_ready() {
                    self.host.ui_teleport_to_xyz(x, y, z, 0.0, false);
                    self.snap_interp_after_mutation();
                    if self.free_cam.active {
                        self.free_cam.pos = Vec3::new(x, y, z + 3.5);
                    }
                }
            }
            UiAction::DevClearNearbyTraffic => {
                if self.is_world_ready() {
                    self.host.ui_clear_nearby_traffic();
                }
            }
            UiAction::SetPresentationPacing {
                vsync,
                max_fps,
                render_interpolation,
            } => {
                self.pacing = PresentationPacing {
                    vsync,
                    max_fps: max_fps.min(1000),
                    render_interpolation,
                };
                self.config.lockstep_60hz = false;
                self.ui.options.openkor.vsync = self.pacing.vsync;
                self.ui.options.openkor.max_fps = self.pacing.max_fps;
                self.ui.options.openkor.render_interpolation = self.pacing.render_interpolation;
                self.ui.dev_menu.sync_from_openkor(&self.ui.options);
                if !self.pacing.render_interpolation {
                    self.last_render_alpha = 1.0;
                }
                self.pending_pacing_update = Some(self.pacing);
            }
            UiAction::SetMsaaSamples(samples) => {
                let norm = openkor_ui::normalize_msaa_samples(samples);
                self.ui.options.openkor.msaa_samples = norm;
                self.ui.dev_menu.sync_from_openkor(&self.ui.options);
                self.pending_msaa_update = Some(norm);
                if self.was_frozen_backdrop {
                    self.needs_scene_grab = true;
                }
            }
            UiAction::SetOpenKorGraphics {
                preset,
                msaa_samples,
                render_scale,
                auto_render_scale,
                no_lod,
                draw_distance_scale,
                clustered_lighting,
                shadows,
                reflections,
                bloom,
                ao,
                fxaa,
                atmospheric_fog,
                tire_smoke,
            } => {
                let norm_msaa = openkor_ui::normalize_msaa_samples(msaa_samples);
                let clamped_scale = openkor_render::sanitize_render_scale(render_scale);
                let clamped_dd = if draw_distance_scale.is_finite() {
                    draw_distance_scale.clamp(1.0, 2.0)
                } else {
                    1.0
                };
                self.ui.options.openkor.preset = preset;
                self.ui.options.openkor.msaa_samples = norm_msaa;
                self.ui.options.openkor.render_scale_pct = if auto_render_scale {
                    openkor_ui::RENDER_SCALE_PCT_AUTO
                } else {
                    ((clamped_scale * 100.0).round() as u32).clamp(
                        openkor_ui::RENDER_SCALE_PCT_MIN,
                        openkor_ui::RENDER_SCALE_PCT_MAX,
                    )
                };
                self.ui.options.openkor.no_lod = no_lod;
                self.ui.options.openkor.draw_distance_pct = ((clamped_dd * 100.0).round() as u32)
                    .clamp(
                        openkor_ui::DRAW_DISTANCE_PCT_MIN,
                        openkor_ui::DRAW_DISTANCE_PCT_MAX,
                    );
                self.ui.options.openkor.clustered_lighting = clustered_lighting;
                self.ui.options.openkor.shadows = shadows;
                self.ui.options.openkor.reflections = reflections;
                self.ui.options.openkor.bloom = bloom;
                self.ui.options.openkor.ao = ao;
                self.ui.options.openkor.fxaa = fxaa;
                self.ui.options.openkor.atmospheric_fog = atmospheric_fog;
                self.ui.options.openkor.tire_smoke = tire_smoke;
                self.ui.dev_menu.sync_from_openkor(&self.ui.options);
                self.renderer.no_lod = no_lod;
                self.renderer.draw_distance_scale = clamped_dd;
                self.renderer.classic_mode = preset == openkor_ui::GraphicsPreset::Classic;
                self.renderer.graphics_preset = preset;
                self.renderer.clustered_lighting = clustered_lighting;
                self.renderer.atmospheric_fog_enabled = atmospheric_fog;
                self.renderer.tire_smoke_enabled = tire_smoke;
                let render_sq = super::map_ui_shadow_quality(shadows);
                if self.renderer.shadow_quality != render_sq {
                    self.renderer.invalidate_shadow_caches();
                }
                self.renderer.shadow_quality = render_sq;
                let render_rq = super::map_ui_reflection_quality(reflections);
                if self.renderer.reflection_quality != render_rq {
                    self.renderer.invalidate_env_probe_cache();
                }
                self.renderer.reflection_quality = render_rq;
                self.pending_msaa_update = Some(norm_msaa);
                self.pending_render_scale_update = Some((auto_render_scale, clamped_scale));
                self.pending_shadow_quality_update = Some(render_sq);
                self.pending_reflection_quality_update = Some(render_rq);
                self.pending_post_process_update = Some((bloom, ao, fxaa));
                self.pending_atmospheric_fog_update = Some(atmospheric_fog);
                if self.was_frozen_backdrop {
                    self.needs_scene_grab = true;
                }
            }
            UiAction::SetOpenKorDisplayHudPolish {
                unified_zoom,
                zoom_xpyramid_centi,
                map_line_width_pct,
                map_icon_scale_pct,
            } => {
                let clamped_zoom = zoom_xpyramid_centi.clamp(
                    openkor_ui::ZOOM_XPYRAMID_CENTI_MIN,
                    openkor_ui::ZOOM_XPYRAMID_CENTI_MAX,
                );
                let clamped_line = map_line_width_pct.clamp(
                    openkor_ui::MAP_LINE_WIDTH_PCT_MIN,
                    openkor_ui::MAP_LINE_WIDTH_PCT_MAX,
                );
                let clamped_icon = map_icon_scale_pct.clamp(
                    openkor_ui::MAP_ICON_SCALE_PCT_MIN,
                    openkor_ui::MAP_ICON_SCALE_PCT_MAX,
                );
                self.ui.options.openkor.unified_zoom = unified_zoom;
                self.ui.options.openkor.zoom_xpyramid_centi = clamped_zoom;
                self.ui.options.openkor.map_line_width_pct = clamped_line;
                self.ui.options.openkor.map_icon_scale_pct = clamped_icon;
                self.renderer.unified_zoom = unified_zoom;
                self.renderer.zoom_xpyramid = self.ui.options.openkor.zoom_xpyramid();
                if self.was_frozen_backdrop {
                    self.needs_scene_grab = true;
                }
            }
            UiAction::SetOpenKorCameraSettings {
                steering_wheel_deg,
                mouse_look,
                mouse_look_sensitivity_pct,
                look_to_apex,
                cab_inertia_pct,
            } => {
                self.ui.options.openkor.steering_wheel_deg =
                    openkor_ui::normalize_steering_wheel_deg(steering_wheel_deg);
                self.ui.options.openkor.mouse_look = mouse_look;
                self.ui.options.openkor.mouse_look_sensitivity_pct = mouse_look_sensitivity_pct
                    .clamp(
                        openkor_ui::MOUSE_LOOK_SENS_PCT_MIN,
                        openkor_ui::MOUSE_LOOK_SENS_PCT_MAX,
                    );
                self.ui.options.openkor.look_to_apex = look_to_apex;
                self.ui.options.openkor.cab_inertia_pct =
                    cab_inertia_pct.min(openkor_ui::CAB_INERTIA_PCT_MAX);
                self.renderer
                    .cam_feel
                    .sync_from_openkor(&self.ui.options.openkor);
                if self.was_frozen_backdrop {
                    self.needs_scene_grab = true;
                }
            }
            UiAction::SetOpenKorCollisionPatches(enabled) => {
                self.ui.options.openkor.collision_patches = enabled;
                self.sync_effective_collision_patches();
            }
            UiAction::DevReloadMaterials => {
                self.pending_reload_materials = true;
            }
            UiAction::SetDevCabinAutoReload(enabled) => {
                self.dev_cabin_auto_reload = enabled;
                self.dev_cabin_auto_reload_accum_secs = 0.0;
                self.ui.dev_menu.cabin_auto_reload = enabled;
            }
            UiAction::CycleCabinCamera => {
                let note = if let Some(name) = self.renderer.cycle_cabin_camera() {
                    format!("Камера кабины: {name}")
                } else {
                    "В текущей кабине нет пресетов Cam_*".to_owned()
                };
                self.ui.dev_menu.set_status(note.clone());
                self.active_screen_notice = Some((note.clone(), 2000.0));
                self.last_status_note = Some(note);
            }
            UiAction::ToggleCabinLeanOut => {
                let note = if let Some(name) = self.renderer.toggle_cabin_lean_out() {
                    format!("Камера кабины: {name}")
                } else {
                    "В текущей кабине нет пресета Cam_LeanOut*".to_owned()
                };
                self.ui.dev_menu.set_status(note.clone());
                self.active_screen_notice = Some((note.clone(), 2000.0));
                self.last_status_note = Some(note);
            }
            UiAction::ResetCabinSeatOffset => {
                let note = if let Some(name) = self.renderer.reset_cabin_camera() {
                    format!("Камера кабины сброшена: {name}")
                } else {
                    self.renderer.cam_feel.reset_camera_view();
                    "Камера кабины сброшена".to_owned()
                };
                self.ui.dev_menu.set_status(note.clone());
                self.active_screen_notice = Some((note.clone(), 1800.0));
                self.last_status_note = Some(note);
            }
            UiAction::SetRenderDebugView(view) => {
                self.ui.dev_menu.set_render_debug_view(view);
                self.pending_render_debug_mask = None;
                self.pending_render_debug_view = Some(match view {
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
                    openkor_ui::RenderDebugView::PuddleMask => {
                        openkor_render::RenderDebugView::PuddleMask
                    }
                    openkor_ui::RenderDebugView::Roughness => {
                        openkor_render::RenderDebugView::Roughness
                    }
                    openkor_ui::RenderDebugView::Normals => {
                        openkor_render::RenderDebugView::Normals
                    }
                    openkor_ui::RenderDebugView::SSRConfidence => {
                        openkor_render::RenderDebugView::SSRConfidence
                    }
                    openkor_ui::RenderDebugView::AmbientOcclusion => {
                        openkor_render::RenderDebugView::AmbientOcclusion
                    }
                    openkor_ui::RenderDebugView::Overexposure => {
                        openkor_render::RenderDebugView::Overexposure
                    }
                });
                if self.was_frozen_backdrop {
                    self.needs_scene_grab = true;
                }
            }
            UiAction::SetRenderDebugMask(mask) => {
                self.ui.dev_menu.set_render_debug_mask(mask);
                self.pending_render_debug_view = None;
                self.pending_render_debug_mask = Some(self.ui.dev_menu.render_debug_mask);
                if self.was_frozen_backdrop {
                    self.needs_scene_grab = true;
                }
            }
            UiAction::SetDevRenderOverrides(overrides) => {
                let prev = self.renderer.dev_render_overrides;
                let reenabled_csm = (prev.disable_shadow_csm && !overrides.disable_shadow_csm)
                    || (prev.freeze_csm && !overrides.freeze_csm);
                let reenabled_env = prev.freeze_env_probe && !overrides.freeze_env_probe;
                self.ui.dev_menu.render_overrides = overrides;
                self.renderer.dev_render_overrides = overrides;
                if reenabled_csm {
                    self.renderer.invalidate_shadow_caches();
                }
                if reenabled_env {
                    self.renderer.invalidate_env_probe_cache();
                }
                self.pending_dev_pass_bypass = Some(openkor_render::DevRenderPassBypass {
                    disable_gtao: overrides.disable_gtao,
                    disable_ssr: overrides.disable_ssr,
                    disable_bloom: overrides.disable_bloom,
                    disable_fxaa: overrides.disable_fxaa,
                    ssr_only: overrides.ssr_only,
                });
                if self.was_frozen_backdrop {
                    self.needs_scene_grab = true;
                }
            }
            UiAction::SetDevProfilerFrozen(frozen) => {
                self.profiler.set_frozen(frozen);
                self.ui.dev_menu.profiler_frozen = frozen;
            }
            UiAction::DevResetProfilerStats => {
                self.profiler.reset();
                self.ui.dev_menu.profiler_frozen = false;
            }
            UiAction::DevExportProfileTrace => {
                match self
                    .profiler
                    .export_chrome_trace_to_vfs(self.host.env.vfs.as_ref())
                {
                    Ok(path) => {
                        let msg = format!("Trace сохранён в папку игры: {path} (ui.perfetto.dev)");
                        self.ui.dev_menu.set_status(msg.clone());
                        self.active_screen_notice = Some((msg.clone(), 5000.0));
                        self.last_status_note = Some(msg);
                    }
                    Err(err) => {
                        self.ui.dev_menu.set_status(err.clone());
                        self.active_screen_notice = Some((err.clone(), 4500.0));
                        self.last_status_note = Some(err);
                    }
                }
            }
            UiAction::DevRunScenarioFile { path } => {
                if let Some(def) = find_builtin_cutscene(&path) {
                    self.start_builtin_cutscene(def);
                } else {
                    self.stop_active_cutscene();
                    let vfs = Arc::clone(&self.host.env.vfs);
                    match openkor_oracle::scenario::load_from_vfs(vfs.as_ref(), &path) {
                        Ok(script) => {
                            let name = script.name.clone();
                            self.dev_scenario_runner =
                                Some((name.clone(), ScenarioRunner::new(script, false, true, 1)));
                            self.dev_scenario_error = false;
                            self.dev_scenario_status = format!("Запущен {name}");
                        }
                        Err(err) => {
                            self.dev_scenario_runner = None;
                            self.dev_scenario_error = true;
                            self.dev_scenario_status = format!("Ошибка: {err}");
                        }
                    }
                }
            }
            UiAction::DevStopScenario => {
                self.stop_active_cutscene();
                self.dev_scenario_runner = None;
                self.dev_scenario_error = false;
                self.dev_scenario_status = "Остановлен".to_owned();
            }
            _ => unreachable!("routed by execute_ui_actions: {act:?}"),
        }
    }

    fn toggle_free_cam(&mut self) {
        self.touch_cam.clear();
        self.free_cam.active = !self.free_cam.active;
        if self.free_cam.active {
            self.free_cam
                .sync_from_camera_world(&self.host.env.scene.camera_matrix);
            self.pending_one_frame_vks.clear();
            self.host.env.input.clear_keys();
            self.host.env.input.clear_analog_axes();
            self.last_stream_cam_pos = None;
            self.sync_free_cam_streaming();
        } else {
            self.last_stream_cam_pos = None;
            self.host.env.scene.clear_free_cam_modules();
        }
    }

    /// Retail `Game_FrameKeys` (`world_objects.cpp:4193-4207`):
    /// - bare `L` (action 23): toggles Off <-> Low beam (`0 <-> 1`).
    /// - `Ctrl+L` (action 23 + action 4): toggles High <-> Low beam (`0/1 -> 2`, `2 -> 1`).
    pub(super) fn toggle_headlights(&mut self, high_beam_mod: bool) {
        if let Some(pcar) = self
            .host
            .world
            .core
            .player_view
            .validated_player_car(&self.host.world.core.vehicles)
            && let Some(v) = self.host.world.core.vehicles.get_mut(pcar)
        {
            if high_beam_mod {
                v.sync.flags_20920 = if v.sync.flags_20920 == 2 { 1 } else { 2 };
            } else {
                v.sync.flags_20920 = if v.sync.flags_20920 == 0 { 1 } else { 0 };
            }
        }
    }

    /// Retail action `43` (`P`, `Radio_NextMessage`, `helicopter.cpp:1546, 1594`):
    /// advances to the next queued pager message, or re-displays the last message.
    pub(super) fn cycle_radio_pager(&mut self) {
        if let Some(next) = self.pager_queue.pop_front() {
            self.pager_state.current_text = next;
            self.pager_state.scroll_chars = 2;
            self.pager_state.visible = true;
            self.pager_tick_accum = 0.0;
            self.audio.trigger_event(WorldAudioEvent::PagerMessage);
        } else if self.pager_state.visible {
            self.pager_state.scroll_chars = 1;
            self.pager_state.current_text.clear();
            self.pager_state.visible = false;
        } else if let Some(last) = self.recent_hud_messages.back().cloned() {
            self.pager_state.current_text = last;
            self.pager_state.scroll_chars = 2;
            self.pager_state.visible = true;
            self.pager_tick_accum = 0.0;
            self.audio.trigger_event(WorldAudioEvent::PagerMessage);
        }
    }

    pub(super) fn toggle_hitch(&mut self) {
        if let UiHitchOutcome::Hitched { loaded_cargo } = self.host.ui_toggle_hitch() {
            self.trailer_hud_state = 1;
            if loaded_cargo {
                self.audio.trigger_event(WorldAudioEvent::OrderLoaded);
                self.ui.hud.trigger_f3_peek();
            }
        }
    }

    /// Retail `Game_Frame` (`world_objects.cpp:4327-4332`): when `Space` (`action 41`) is newly
    /// pressed on an empty tank (`fuel <= 0.0`), show `mess[117]` notice (`startglochSound` is
    /// played exclusively by `Vehicle_Sounds` with the retail 6 s cooldown).
    pub(in crate::live_game) fn check_ignition_out_of_fuel_prompt(&mut self) {
        if !self.world_loaded || self.ui.is_front_end() {
            return;
        }
        let Some(pcar) = self
            .host
            .world
            .core
            .player_view
            .validated_player_car(&self.host.world.core.vehicles)
        else {
            return;
        };
        let Some(cab_id) = self.host.world.core.vehicles.get(pcar).and_then(|v| v.cab) else {
            return;
        };
        let Some(cab) = self.host.world.core.cabs.get(cab_id) else {
            return;
        };
        if cab.wear.ramps[1].value() <= 0.0 {
            let m117 = self.ui.mess.get_utf8(117);
            let msg = if m117.is_empty() {
                "КОНЧИЛОСЬ ТОПЛИВО".to_owned()
            } else {
                m117.to_owned()
            };
            self.active_screen_notice = Some((msg, 2500.0));
        }
    }

    /// Returns `true` when the player has a cargo scanner (`AiLightState[10].on`) and carries
    /// illegal cargo (`helicopter.cpp:2079-2080`, `emptytankSound` at `1.0` while F3 is visible).
    pub(in crate::live_game) fn player_has_illegal_cargo_alarm(&self) -> bool {
        let Some(pcar) = self
            .host
            .world
            .core
            .player_view
            .validated_player_car(&self.host.world.core.vehicles)
        else {
            return false;
        };
        self.host
            .world
            .core
            .vehicles
            .get(pcar)
            .and_then(|v| v.player)
            .is_some_and(|pid| {
                let has_scanner = self
                    .host
                    .world
                    .ai
                    .player_get_state(pid)
                    .is_some_and(|slots| slots[10].dw0 != 0);
                let has_contraband = self.host.world.ai.players.get(&pid).is_some_and(|p| {
                    p.primary_vehicle
                        .iter()
                        .chain(p.trailer_vehicle.iter())
                        .flat_map(|dv| dv.orders.iter())
                        .any(|o| o.slot_a >= 0)
                });
                has_scanner && has_contraband
            })
    }

    /// Dispatches a completed paused retail cheat code (`0..=6`, `player_view.rs:33-41`).
    pub(in crate::live_game) fn apply_retail_cheat(&mut self, cheat_idx: usize) {
        let pcar = self
            .host
            .world
            .core
            .player_view
            .validated_player_car(&self.host.world.core.vehicles);
        let note = match cheat_idx {
            0 => {
                // `SLALLCHEATS`: full upgrades/repair + refuel + map reveal + cash bonus
                self.host.ui_install_all_upgrades();
                if let Some(cid) = pcar {
                    self.host
                        .world
                        .core
                        .vehicles
                        .refuel_full(cid, &mut self.host.world.core.cabs);
                }
                self.host.ui_set_map_reveal(true);
                self.ui.dev_menu.reveal_map = true;
                self.rebuild_map_cache();
                "CHEAT: SLALLCHEATS"
            }
            1 => {
                // `SLREPAIR`
                if let Some(cid) = pcar {
                    let mut x = 1.0f32;
                    let _ = self.host.world.core.vehicles.vehicle_lower_step(
                        cid,
                        &mut x,
                        &mut self.host.world.core.fleet,
                        &mut self.host.world.core.cabs,
                        &self.host.world.core.catalog,
                    );
                }
                self.audio
                    .trigger_event(WorldAudioEvent::Repair { volume: 0.85 });
                "CHEAT: SLREPAIR"
            }
            2 => {
                // `SLFILLUP`
                if let Some(cid) = pcar {
                    self.host
                        .world
                        .core
                        .vehicles
                        .refuel_full(cid, &mut self.host.world.core.cabs);
                }
                "CHEAT: SLFILLUP"
            }
            3 | 4 => {
                // `SLMAP` / `SLROADS`
                self.host.ui_set_map_reveal(true);
                self.ui.dev_menu.reveal_map = true;
                self.rebuild_map_cache();
                if cheat_idx == 3 {
                    "CHEAT: SLMAP"
                } else {
                    "CHEAT: SLROADS"
                }
            }
            5 => {
                // `SLTURBINE` (retail bonus cash + turbine upgrade)
                let cur = self.host.ui_gas_station_info().cash;
                self.host.ui_set_money(f64::from(cur) + 50_000.0);
                "CHEAT: SLTURBINE (+$50000)"
            }
            6 => {
                // `SLRECOVER` (free 911 tow to road)
                let _ = self.host.ui_call_911_recovery(false);
                self.snap_interp_after_mutation();
                "CHEAT: SLRECOVER"
            }
            _ => return,
        };
        // Deviation DEV-054: retail typed cheats taint the active run against achievement unlocks.
        self.achievements.mark_cheat_tainted();
        self.active_screen_notice = Some((note.to_owned(), 3000.0));
        self.last_status_note = Some(note.to_owned());
    }
}

fn open_or_create_profile(
    vfs: Arc<dyn openkor_vfs::Vfs>,
    profile_path: &str,
) -> Result<(Pl1Profile, bool), openkor_world::pl1_save::Pl1SaveError> {
    match vfs.stat(profile_path) {
        Ok(_) => Ok((
            Pl1Profile::open(vfs, profile_path, OpenMode::ReadWrite)?,
            false,
        )),
        Err(openkor_vfs::VfsError::NotFound(_)) => {
            Ok((Pl1Profile::create(vfs, profile_path)?, true))
        }
        Err(err) => Err(openkor_world::pl1_save::Pl1SaveError::Cfbf(
            openkor_formats::cfbf::CfbfError::from(err),
        )),
    }
}
