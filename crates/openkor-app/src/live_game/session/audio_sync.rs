use openkor_audio::{
    AudioListener, WorldAudioEvent, WorldAudioFrameInput, spatialize_ear_point,
    spatialize_kind25_sound, spatialize_point,
};
use openkor_math::Vec3;
use openkor_render::{EffectsQualityTable, MarineRenderer};
use openkor_world::host::SceneQueryKind;
use openkor_world::player_view::VehicleSoundEvent;
use std::sync::Arc;

use super::super::config::{active_sea_cluster, rain_sound_gain_for_altitude};
use super::super::renderer::LiveWorldRenderer;
use super::LiveGameSession;

impl LiveGameSession {
    pub(in crate::live_game) fn sync_audio_after_step(&mut self) {
        // 1. Drain outbound `VehicleSoundEvent`s and prevent unbounded `HostLog` growth.
        //    Tree-felling collisions already trigger retail `hit_slots` (never play `breakSound`
        //    which is the 3.5 s tire brake screech).
        let _ = self.host.env.drain_tree_crashes();
        let mut start_light_beep = false;
        let mut max_water_scrape_speed = 0.0f32;
        for ev in self.host.env.log.sound_events.drain(..) {
            match ev {
                VehicleSoundEvent::Repair { volume } => {
                    self.audio.trigger_event(WorldAudioEvent::Repair { volume });
                }
                VehicleSoundEvent::StartLightBeep => {
                    // Retail : frame-gated loop while
                    // `selected_36 == 2`, stopping immediately on OFF ticks (no 60/s one-shot spam).
                    start_light_beep = true;
                }
                VehicleSoundEvent::StartLightGo => {
                    self.audio.trigger_event(WorldAudioEvent::StartLightGo);
                }
                VehicleSoundEvent::FlipWarning => {
                    self.audio.trigger_event(WorldAudioEvent::FlipWarning);
                }
                VehicleSoundEvent::WheelScrape { speed, flags } => {
                    // Retail `Sound_56ef60` (`helicopter.cpp:329-339`): water/puddle splash only
                    // (`(flags & 3) == 3 && speed > 5.0`); gravel (`stonesSound`) comes from
                    // `Vehicle_Sounds` `mat_kind1 == 2 || mat_kind1 == 6` below.
                    if speed.is_finite() && (flags & 3) == 3 && speed.abs() > 5.0 {
                        max_water_scrape_speed = max_water_scrape_speed.max(speed.abs());
                    }
                }
            }
        }
        for msg in std::mem::take(&mut self.host.env.log.hud_messages) {
            self.push_pager_message(msg);
        }
        self.tick_radio_pager(self.config.fixed_dt_secs);
        // Retail `Bridge_ShowScreenMessage` -> `Notice_Show(9, msg)` (`g_hel64fe58 = 4000.0` ms,
        // `truck_world_host_bridge.cpp:960`, `helicopter.cpp:1389, 1437`): displays race overtakes
        // (`"Поздравляем, вы N-й по счету в гонке"`), competitor finish, and cargo/law alerts on
        // the bottom `m_16\MessTop.txr` strip.
        for msg in self.host.env.log.screen_messages.drain(..) {
            let trimmed = msg.trim();
            if !trimmed.is_empty() {
                self.active_screen_notice = Some((trimmed.to_owned(), 4000.0));
            }
        }
        self.host.env.log.diagnostics.clear();

        // 1b. Build 3D audio listener from active camera basis (Free Cam / Photo Mode / Cutscene or world camera) + velocity.
        let (has_override_cam, cam_world) = if let Some(fc) = self.active_override_cam() {
            (true, fc.view_matrix().inverse())
        } else {
            (false, self.host.env.scene.camera_matrix)
        };
        let cam_m = cam_world.m;
        let cam_pos = Vec3::new(cam_m[9], cam_m[10], cam_m[11]);
        let pcar_opt = self
            .host
            .world
            .core
            .player_view
            .validated_player_car(&self.host.world.core.vehicles);
        let listener_vel = if has_override_cam {
            [0.0; 3]
        } else {
            pcar_opt
                .and_then(|c| self.host.world.core.vehicles.get(c))
                .and_then(|v| self.host.world.core.fleet.get(v.body))
                .map_or([0.0; 3], |b| b.item.vel)
        };
        let listener = AudioListener {
            pos: [cam_m[9], cam_m[10], cam_m[11]],
            right: [cam_m[0], cam_m[1], cam_m[2]],
            forward: [cam_m[3], cam_m[4], cam_m[5]],
            up: [cam_m[6], cam_m[7], cam_m[8]],
            vel: listener_vel,
        };
        let fx_time = self.host.env.clock.game_time;
        let bullets = std::mem::take(&mut self.host.env.ui_events.pending_bullets);
        for ev in bullets {
            let sm = spatialize_point(
                &listener,
                [ev.from.x, ev.from.y, ev.from.z],
                [0.0; 3],
                35.0,
                0.85,
            );
            if sm.is_audible() {
                self.audio.trigger_named_sfx_spatial(
                    "shootSound",
                    sm.gain,
                    sm.pan_mb,
                    sm.freq_ratio,
                );
            }
            if let Some(hit_pt) = ev.hit_point {
                let hm = spatialize_point(
                    &listener,
                    [hit_pt.x, hit_pt.y, hit_pt.z],
                    [0.0; 3],
                    25.0,
                    0.85,
                );
                if hm.is_audible() {
                    self.audio.trigger_named_sfx_spatial(
                        "hitgrndSound",
                        hm.gain,
                        hm.pan_mb,
                        hm.freq_ratio,
                    );
                }
            }
            self.renderer.push_bullet_event(ev, fx_time);
        }
        let mines = std::mem::take(&mut self.host.env.ui_events.pending_mine_explosions);
        for ev in mines {
            let mm = spatialize_point(
                &listener,
                [ev.pos.x, ev.pos.y, ev.pos.z],
                [0.0; 3],
                50.0,
                1.0,
            );
            let gain = mm.gain.max(0.25);
            self.audio
                .trigger_named_sfx_spatial("mineSound", gain, mm.pan_mb, mm.freq_ratio);
            self.renderer.push_mine_explosion(ev.pos);
        }
        while let Some(ev) = self
            .host
            .env
            .ui_events
            .pending_gas_pump_explosions
            .pop_front()
        {
            let mm = spatialize_point(
                &listener,
                [ev.pos.x, ev.pos.y, ev.pos.z],
                [0.0; 3],
                50.0,
                1.0,
            );
            if mm.is_audible() {
                let alias = if ev.sound_variant == 3 {
                    "blowgazstation3Sound"
                } else {
                    "blowgazstation2Sound"
                };
                // Retail `Explosions_Step` -> `Sound_Restart` (`scene_audio.cpp:655`): fixed pitch 1000.
                if !self
                    .audio
                    .trigger_named_sfx_spatial(alias, mm.gain, mm.pan_mb, 1000)
                {
                    log::warn!("openkor-app: missing retail gas-station SFX alias '{alias}'");
                }
            }
            self.renderer.push_gas_pump_explosion(ev.pos, ev.up);
        }
        while let Some(ev) = self.host.env.ui_events.pending_gas_pump_fires.pop_front() {
            self.renderer
                .push_gas_pump_fire(ev.pos, ev.up, ev.duration, ev.with_sparks, false);
        }
        let mut loudest_ai_horns: [Option<(f32, i32)>; 3] = [None; 3];
        while let Some(ev) = self.host.env.ui_events.pending_ai_horns.pop_front() {
            let hm = spatialize_ear_point([ev.rel_pos.x, ev.rel_pos.y, ev.rel_pos.z], 20.0, 1.0);
            if hm.is_audible() {
                let slot = match ev.horn_kind {
                    2 => 2usize,
                    1 => 1,
                    _ => 0,
                };
                if loudest_ai_horns[slot].is_none_or(|(g, _)| hm.gain > g) {
                    loudest_ai_horns[slot] = Some((hm.gain, hm.pan_mb));
                }
            }
        }
        for (slot, mix) in loudest_ai_horns.into_iter().enumerate() {
            if let Some((gain, pan_mb)) = mix {
                self.audio.trigger_ai_horn(slot as u8, gain, pan_mb);
            }
        }
        let cam_room_trail = self.host.env.scene.camera_room;
        if EffectsQualityTable::from_settings(
            self.renderer.quality_level,
            self.renderer.detail_level,
        )
        .skidmarks
        {
            while let Some(ev) = self.host.env.ui_events.pending_trails.pop_front() {
                let scene = &self.host.env.scene;
                self.renderer
                    .push_trail_sample_projected(ev, |px, py, ref_z| {
                        if cam_room_trail.is_null() {
                            return None;
                        }
                        let from = Vec3::new(px, py, ref_z + 1.0);
                        let to = Vec3::new(px, py, ref_z - 1.2);
                        scene
                            .query_scene(
                                SceneQueryKind::ProbeGround,
                                None,
                                cam_room_trail,
                                from,
                                to,
                                0.0,
                            )
                            .filter(|h| h.normal.z > 0.4 && h.point.z.is_finite())
                            .map(|h| h.point.z)
                    });
            }
        } else {
            self.host.env.ui_events.pending_trails.clear();
        }
        while let Some(ev) = self.host.env.ui_events.pending_tree_swings.pop_front() {
            self.renderer.push_tree_swing(ev);
        }
        while let Some(ev) = self.host.env.ui_events.pending_debris.pop_front() {
            self.renderer.push_debris_burst(ev);
        }
        while let Some(ev) = self.host.env.ui_events.pending_wheel_sprays.pop_front() {
            self.renderer.push_wheel_spray(ev);
        }
        while let Some(ev) = self.host.env.ui_events.pending_skid_fx.pop_front() {
            self.renderer.push_skid_sparks(ev, fx_time);
        }
        let mist_tint = LiveWorldRenderer::rain_mist_tint(self.host.env.last_weather.as_ref());
        while let Some(ev) = self.host.env.ui_events.pending_crash_bursts.pop_front() {
            self.renderer.push_crash_burst(ev, mist_tint);
        }
        let fx_dt = self.config.fixed_dt_secs as f32;
        self.renderer.step_tree_springs(fx_dt);
        self.renderer
            .step_lightning_bolts(&self.host, &cam_world, fx_dt);
        if self.renderer.pending_thunder_sfx {
            self.renderer.pending_thunder_sfx = false;
            self.audio.trigger_event(WorldAudioEvent::Thunder);
        }
        // Step smoothed marine wave amplitude from retail `Weather_GetWorldLampLevel()` at 60 Hz.
        let lamp_level = self
            .host
            .env
            .last_weather
            .as_ref()
            .map_or(0.0, |w| w.advance.lamp_level);
        self.renderer.marine.step_weather(lamp_level);
        self.renderer.step_bullet_fx(fx_time, fx_dt);
        self.renderer
            .step_vehicle_particles(&self.host, fx_dt, cam_pos);
        for blow_pos in self.renderer.pending_blow_sounds.drain(..) {
            let bm = spatialize_point(
                &listener,
                [blow_pos.x, blow_pos.y, blow_pos.z],
                [0.0; 3],
                35.0,
                1.0,
            );
            if bm.is_audible() {
                self.audio.trigger_named_sfx_spatial(
                    "blowkapot3Sound",
                    bm.gain.clamp(0.15, 1.0),
                    bm.pan_mb,
                    1000,
                );
            }
        }

        // 2. Sample player vehicle + weather + world entity continuous state.
        let mut frame_in = WorldAudioFrameInput {
            start_light_beep_active: start_light_beep,
            ..WorldAudioFrameInput::default()
        };
        if max_water_scrape_speed > 5.0 {
            self.water_splash_ema =
                (max_water_scrape_speed * 0.0025 + self.water_splash_ema * 0.95).clamp(0.0, 1.0);
        } else {
            self.water_splash_ema *= 0.90;
        }
        frame_in.water_splash_level = self.water_splash_ema;
        let in_sea_audio = (active_sea_cluster(&self.host, has_override_cam, cam_pos).is_some()
            && !MarineRenderer::is_excluded_land(cam_pos.x, cam_pos.y))
            || self.host.env.coastal_surf_timer > 0.0;
        if in_sea_audio {
            self.sea_ambient_fade = (self.sea_ambient_fade + fx_dt * 1.5).min(1.0);
        } else {
            self.sea_ambient_fade *= 0.95;
        }
        if self.sea_ambient_fade > 0.01 {
            let wave = self.host.world.core.weather.state.wave_value(0.0) as f32;
            frame_in.sea_ambient_level =
                ((wave * 0.5 + 0.4) * self.sea_ambient_fade).clamp(0.0, 1.0);
        }
        if let Some(ref w) = self.host.env.last_weather {
            let suppressed = w.sky.clear_windscreen_rain || self.host.env.roof_cover_active;
            frame_in.rain_intensity =
                rain_sound_gain_for_altitude(w.advance.cricket_sound_vol, cam_pos.z, suppressed);
            frame_in.wind_level = w.advance.wind_sound_vol.clamp(0.0, 1.0);
        }

        // Spatialize visible B3D Kind 25 ambient world emitters (`wa_fallSound`, `applauseSound`, `policeSound`).
        let mut best_wf = openkor_audio::SpatialMix::SILENT;
        let mut best_ap = openkor_audio::SpatialMix::SILENT;
        let mut best_siren = openkor_audio::SpatialMix::SILENT;
        for ss in &self.renderer.last_visible_sound_sources {
            let mix = spatialize_kind25_sound(
                &listener,
                [ss.world_pos.x, ss.world_pos.y, ss.world_pos.z],
                ss.dist_lo,
                ss.dist_hi,
                ss.volume,
            );
            if !mix.is_audible() {
                continue;
            }
            if ss.sound_name.eq_ignore_ascii_case("wa_fallSound") && mix.gain > best_wf.gain {
                best_wf = mix;
            } else if ss.sound_name.eq_ignore_ascii_case("applauseSound") && mix.gain > best_ap.gain
            {
                best_ap = mix;
            } else if ss.sound_name.eq_ignore_ascii_case("policeSound")
                && mix.gain > best_siren.gain
            {
                best_siren = mix;
            }
        }
        if best_wf.is_audible() {
            frame_in.waterfall_gain = best_wf.gain;
            frame_in.waterfall_pan_mb = best_wf.pan_mb;
        }
        if best_ap.is_audible() {
            frame_in.applause_gain = best_ap.gain;
            frame_in.applause_pan_mb = best_ap.pan_mb;
        }

        // Scan active pursuing police cruisers using retail B3D Kind 25 `CopSiren` range (`40..400 m`).
        for cid in self.host.world.core.vehicles.iter_active() {
            let Some(v) = self.host.world.core.vehicles.get(cid) else {
                continue;
            };
            if v.siren_active_20520 == 0 && v.sync_siren_20924 == 0 {
                continue;
            }
            let Some(b) = self.host.world.core.fleet.get(v.body) else {
                continue;
            };
            let pos = [
                b.item.saved_mat_3336.m[9],
                b.item.saved_mat_3336.m[10],
                b.item.saved_mat_3336.m[11],
            ];
            let sm = spatialize_kind25_sound(&listener, pos, 40.0, 400.0, 1.0);
            if sm.gain > best_siren.gain {
                best_siren = sm;
            }
        }
        if best_siren.is_audible() {
            frame_in.police_siren_near = best_siren.gain;
            frame_in.siren_pan_mb = best_siren.pan_mb;
        }

        if let Some(pcar) = pcar_opt
            && let Some(snap) = self.host.world.vehicle_sound_snapshot(pcar)
        {
            frame_in.has_player_vehicle = true;
            let external_cam =
                self.host.world.core.player_view.camera_mode_1400 != 0 || has_override_cam;
            let player_world_pos = self
                .host
                .world
                .core
                .vehicles
                .get(pcar)
                .and_then(|v| self.host.world.core.fleet.get(v.body))
                .map(|b| {
                    let m = &b.item.saved_mat_3336.m;
                    [m[9], m[10], m[11]]
                });
            // External-camera 3D stereo pan + range attenuation for player engine & mechanical sounds
            // (`0` pan and `1.0` attenuation inside cab; `Sound_Start388` `10 m` range outside).
            if external_cam && let Some(pos) = player_world_pos {
                let sm = spatialize_point(&listener, pos, [0.0; 3], 10.0, 1.0);
                frame_in.player_engine_pan_mb = sm.pan_mb;
                frame_in.player_engine_atten = sm.gain;
            }
            self.audio.set_player_engine_spatial(
                frame_in.player_engine_pan_mb,
                frame_in.player_engine_atten,
            );
            // Retail `Vehicle_Sounds` (`vehicle.cpp:3601-3615`): `stonesSound` on gravel/sand/dirt
            // (`mat_kind0 == 1 && (mat_kind1 == 2 || mat_kind1 == 6)`), 3D `5 m` range outside.
            let raw_gravel = compute_gravel_sound_vol(
                snap.cab_tipped,
                snap.cab_all_airborne,
                snap.cab_wheel_airborne_13380,
                snap.cab_proj_speed_13100,
                &snap.cab_saved_wheels_4,
            );
            if raw_gravel > 0.0 {
                if external_cam && let Some(pos) = player_world_pos {
                    let gm = spatialize_point(&listener, pos, [0.0; 3], 5.0, 1.0);
                    frame_in.gravel_level = raw_gravel * gm.gain;
                    frame_in.gravel_pan_mb = gm.pan_mb;
                } else {
                    frame_in.gravel_level = raw_gravel;
                }
            }
            // Retail `Vehicle_SoundUpdate` (`src/truck/vehicle.cpp:3373-3424`):
            // state `1` = starter crank (`start0Sound`/`startglochSound`, 6s cooldown),
            // state `2` = running, state `3` = shutoff ramp (`stop_engSound` + idle/full fade).
            let now_secs = self.host.env.clock.game_time;
            frame_in.is_light_car = snap.body_mass_3268 <= 3000.0;
            if snap.engine_state_21012 == 1 {
                self.engine_shutoff_frames = 0;
                if self.audio_baseline_ready && now_secs - self.last_starter_time >= 6.0 {
                    self.last_starter_time = now_secs;
                    self.audio.trigger_event(if snap.fuel_20988 <= 0.0 {
                        WorldAudioEvent::StarterDryCrank
                    } else {
                        WorldAudioEvent::StarterCrank
                    });
                }
            } else if snap.engine_state_21012 == 3 {
                self.engine_shutoff_frames = self.engine_shutoff_frames.saturating_add(1);
                let k = (self.engine_shutoff_frames as f32) * fx_dt / 2.98;
                if k < 0.5 {
                    frame_in.engine_shutoff_gain = (k * 0.8).clamp(0.0, 0.4);
                    frame_in.engine_fade_scale = ((0.5 - k) * 2.0).clamp(0.0, 1.0);
                } else {
                    frame_in.engine_shutoff_gain = 0.4;
                    frame_in.engine_fade_scale = 0.0;
                }
            } else {
                self.engine_shutoff_frames = 0;
            }

            // Retail `shieldSound` (`CarEffect_End` extinguisher) & `emptytankSound` HUD warning cues.
            let cur_eff_state = self
                .host
                .world
                .core
                .vehicles
                .get(pcar)
                .map_or(0, |v| v.effect_21568.state_10176);
            if self.audio_baseline_ready
                && matches!(self.prev_player_effect_state, 1 | 2)
                && cur_eff_state == 4
            {
                self.audio.trigger_event(WorldAudioEvent::FireExtinguisher);
            }
            self.prev_player_effect_state = cur_eff_state;

            let (is_tractor, has_trailer) =
                self.host
                    .world
                    .core
                    .vehicles
                    .get(pcar)
                    .map_or((false, false), |v| {
                        (
                            v.kind == openkor_world::vehicle::VehicleKind::Tractor,
                            v.hitch_partner.is_some(),
                        )
                    });
            // Retail `Radio_Update` : non-tractors force
            // `i1268 = 0`; on a tractor, transitioning `1 -> 2` calls `Ai_LooseSemitrailer` and
            // keeps `i1268 == 2` active for 10.0 s (`g_64b5f0 = 10000 ms`) blinking `KL`/`MN`
            // and looping `emptytankSound` continuously at `0.6`.
            if !is_tractor {
                self.trailer_hud_state = 0;
            } else if self.audio_baseline_ready {
                let prev_trailer_state = self.trailer_hud_state;
                self.trailer_hud_state = step_trailer_hud_state(
                    prev_trailer_state,
                    &mut self.trailer_detached_at_secs,
                    has_trailer,
                    now_secs,
                );
                if prev_trailer_state == 1 && self.trailer_hud_state == 2 {
                    self.host.ui_on_player_trailer_detached();
                }
            } else {
                self.trailer_hud_state = i32::from(has_trailer);
            }

            let fuel_empty = snap.fuel_20988 < 0.02;
            let road_tracked = self
                .host
                .world
                .core
                .vehicles
                .get(pcar)
                .and_then(|v| v.player)
                .is_some_and(|pid| (self.host.world.ai.player_raw_flags(pid) & 0x2000) != 0);
            let offroad_warn = road_tracked
                && is_offroad_warning_margin(
                    self.host.world.core.ai_drivers.player_lat_margin_696348,
                );
            let f3_visible = self.ui.hud.show_f3_status || self.ui.hud.f3_peek_timer_ms > 0;
            let illegal_cargo_alarm = f3_visible && self.player_has_illegal_cargo_alarm();
            // Retail `Hd_Draw` (`helicopter.cpp:2080, 5542-5626`): frame-gated continuous loop
            // `Sound_Play(pb1284, 0.6, 0.6, 0)` (or `1.0` for F3 illegal cargo).
            if self.audio_baseline_ready {
                if illegal_cargo_alarm {
                    frame_in.empty_tank_warn_gain = 1.0;
                } else if self.trailer_hud_state == 2 || fuel_empty || offroad_warn {
                    frame_in.empty_tank_warn_gain = 0.6;
                }
            }
            let nearest_fire_dist = self
                .renderer
                .gas_pump_fires
                .iter()
                .filter(|f| f.is_tanker_wreck)
                .map(|f| {
                    let dx = f.pos.x - listener.pos[0];
                    let dy = f.pos.y - listener.pos[1];
                    let dz = f.pos.z - listener.pos[2];
                    (dx * dx + dy * dy + dz * dz).sqrt()
                })
                .reduce(f32::min);
            if self.audio_baseline_ready
                && let Some(dist) = nearest_fire_dist
                && dist < 160.0
                && now_secs - self.last_wreck_pop_time >= 1.5
            {
                self.last_wreck_pop_time = now_secs;
                let v = self.wreck_pop_seq;
                self.wreck_pop_seq = self.wreck_pop_seq.wrapping_add(1);
                let gain = (1.0 - dist / 160.0).clamp(0.08, 1.0);
                self.audio.trigger_event(WorldAudioEvent::WreckPop {
                    variant: v,
                    volume: gain,
                });
            }
            frame_in.engine_running = snap.engine_state_21012 == 2 || snap.engine_state_21012 == 3;

            // Deviation DEV-009: spatialize the two nearest audible AI traffic vehicles on
            // independent `extcarSound` voices instead of blending them into a single centroid.
            let mut voice_slot = 0usize;
            for nc in &snap.nearby_cars {
                if !nc.present || voice_slot >= frame_in.traffic_engines.len() {
                    continue;
                }
                let dx = f64::from(nc.mat3336_pos[0] - listener.pos[0]);
                let dy = f64::from(nc.mat3336_pos[1] - listener.pos[1]);
                let dz = f64::from(nc.mat3336_pos[2] - listener.pos[2]);
                let d2 = (dx * dx + dy * dy + dz * dz).max(1.0);
                let w = (16.0 / d2) * f64::from(nc.mass_3268.max(500.0)) * 0.00025;
                if w > 0.001 {
                    let tm = spatialize_point(&listener, nc.mat3336_pos, [0.0; 3], 8.0, 1.0);
                    if tm.is_audible() {
                        frame_in.traffic_engines[voice_slot] =
                            openkor_audio::TrafficEngineVoiceInput {
                                gain: tm.gain,
                                pan_mb: tm.pan_mb,
                                freq: tm.freq_ratio,
                            };
                        voice_slot += 1;
                    }
                }
            }
            // Police helicopter rotor (`helicopterSound`, `vehicle.cpp:3348-3351`).
            if snap.nearby_copter_present {
                let cm = spatialize_point(&listener, snap.nearby_copter_pos, [0.0; 3], 14.0, 1.0);
                if cm.is_audible() {
                    frame_in.copter_rotor_gain = cm.gain;
                    frame_in.copter_rotor_pan_mb = cm.pan_mb;
                    frame_in.copter_rotor_freq = cm.freq_ratio;
                }
            }
            // Puncture (`pss2Sound`), breakdown cough (`kriakSound`), worn steering squeal (`squeakSound`).
            if self.audio_baseline_ready {
                if snap.puncture_21008 != 0 && self.prev_puncture_flag == 0 {
                    self.audio.trigger_event(WorldAudioEvent::TirePuncture);
                }
                if snap.random_step_21004 != 0 && self.prev_breakdown_flag == 0 {
                    self.audio.trigger_event(WorldAudioEvent::BreakdownCough);
                }
            }
            self.prev_puncture_flag = snap.puncture_21008;
            self.prev_breakdown_flag = snap.random_step_21004;
            if snap.cab_steer_wear_15512 != 0 && snap.cab_proj_speed_13100.abs() > 0.5 {
                let a = snap.cab_proj_speed_13100.abs();
                let pitch = (a * 1.4 / (a + 5.0) + 0.4).clamp(0.4, 2.0);
                let mut v = a / (a + 3.0);
                let air_cnt = usize::from(snap.cab_wheel_airborne_13380[0] != 0)
                    + usize::from(snap.cab_wheel_airborne_13380[1] != 0);
                if air_cnt == 2 {
                    v *= 1.5;
                }
                if air_cnt > 0 {
                    frame_in.steer_squeal_gain = v.clamp(0.0, 1.0);
                    frame_in.steer_squeal_freq = (pitch * 1000.0).round() as i32;
                }
            }
            if snap.cab_in_water != 0 && snap.cab_fwd_speed_13104.abs() > 3.0 {
                let wlvl = ((snap.cab_fwd_speed_13104.abs() - 3.0) / 18.0).clamp(0.15, 0.85);
                frame_in.water_splash_level = frame_in.water_splash_level.max(wlvl);
            }

            let torque_rpm = if snap.torque_rpm_20976.is_finite() && snap.torque_rpm_20976 > 1e-3 {
                snap.torque_rpm_20976
            } else {
                26.666_668
            };
            frame_in.rpm_norm = (snap.rpm_20968 / torque_rpm).clamp(0.0, 2.0);
            frame_in.throttle = snap.throttle_20984.clamp(0.0, 1.0);
            frame_in.speed_mps = if snap.has_cab {
                snap.cab_fwd_speed_13104.abs()
            } else {
                snap.launch_speed_20964.abs()
            };
            frame_in.braking = snap.brake_active_21020 != 0 || snap.cab_brake_15312 > 0.1;
            // Retail `Vehicle_Sounds` (`vehicle.cpp:3426-3427`): `skid_21036` is tire skid intensity
            // (`skid_21032` is surface-kind enum `1.0`/`2.0` and must NEVER be maxed into volume!).
            frame_in.skid = snap.skid_21036.clamp(0.0, 1.0);
            if snap.sync_siren_20924 != 0 && frame_in.police_siren_near < 0.8 {
                frame_in.police_siren_near = 1.0;
                frame_in.siren_pan_mb = 0;
            }
            // Retail `Vehicle_Sounds` (`vehicle.cpp:3651-3657`, `Car_543bb0`): continuous looping
            // horn while action 21 is held and cab is not tipped (`hornupgrSound`/`hornSound`/`carhornSound`).
            frame_in.horn_active =
                self.host.env.input.action_pressed(21) != 0 && snap.cab_tipped == 0;
            frame_in.horn_kind = if snap.extra_switch_state_21348 != 0 {
                2
            } else if snap.type_mass_96 >= 4000.0 {
                1
            } else {
                0
            };
            if external_cam && let Some(pos) = player_world_pos {
                let hm = spatialize_point(&listener, pos, [0.0; 3], 15.0, 1.0);
                frame_in.horn_gain = hm.gain;
                frame_in.horn_pan_mb = hm.pan_mb;
            } else {
                // Retail cab view: `Sound_Play(snd, 1.0f, 0.5f, 0)` -> `(0 mB, -602 mB)`.
                frame_in.horn_gain = 1.0;
                frame_in.horn_pan_mb = -602;
            }

            // Retail `Vehicle_Sounds` (`vehicle.cpp:3285-3313, 3430, 3724`): capture transient
            // `player_dist_20952` for latched cab antiradar LEDs + frame-gated beep voice, then
            // unconditionally clear it every tick so the antiradar stops as soon as range clears.
            let radar_sig = snap.player_dist_20952;
            self.renderer.last_radar_signal = radar_sig;
            let (_, rd_lamp_slot, radar_beep_on) = self.radar_state.step(
                snap.radar_active_21504 != 0,
                radar_sig,
                self.host.env.clock.game_time,
            );
            self.renderer.last_radar_lamp_slot = rd_lamp_slot;
            frame_in.radar_beep_active = radar_beep_on;
            // Retail `Vehicle_Sounds` ( +): `1.0` in cab, `0.5` outside
            // (SFX master volume is already applied by the audio mixer bus).
            frame_in.radar_beep_gain = if !external_cam { 1.0 } else { 0.5 };

            let mut clear_hit_mask = 0u32;
            let now_secs = self.host.env.clock.game_time;
            for (slot_idx, slot) in snap.hit_slots.iter().enumerate() {
                if slot.active != 0 && slot.strength.is_finite() && slot.strength > 0.01 {
                    clear_hit_mask |= 1u32 << slot_idx;
                    // Retail `Vehicle_Sounds` (`vehicle.cpp:3664, 3721`): `0.5 s` per-slot cooldown
                    // (`g_vn64b6e0`), `Sound_Loop386` (`s386 = 0.5`, range `4.0 m`).
                    if self.audio_baseline_ready
                        && now_secs - self.hit_slot_last_time[slot_idx] >= 0.5
                    {
                        self.hit_slot_last_time[slot_idx] = now_secs;
                        let (eff_strength, pan_mb) = if slot.point.x.is_finite()
                            && slot.point.y.is_finite()
                            && slot.point.z.is_finite()
                            && slot.point.length_sq() > 1e-4
                        {
                            let hm = spatialize_point(
                                &listener,
                                [slot.point.x, slot.point.y, slot.point.z],
                                [0.0; 3],
                                4.0,
                                1.0,
                            );
                            ((slot.strength * hm.gain * 0.5).clamp(0.0, 1.0), hm.pan_mb)
                        } else {
                            ((slot.strength * 0.5).clamp(0.0, 1.0), 0)
                        };
                        if eff_strength > 0.01 {
                            self.audio.trigger_event(WorldAudioEvent::VehicleHitSlot {
                                slot: slot_idx,
                                strength: eff_strength,
                                pan_mb,
                            });
                        }
                    }
                }
            }
            self.host
                .world
                .consume_sound_frame_events(pcar, true, clear_hit_mask);

            if self.audio_baseline_ready {
                // Retail `Vehicle_Sounds` (`vehicle.cpp:3336-3342`): rising edge of `flag_21000`.
                if snap.flag_21000 != 0 && self.prev_gear_shift_flag == 0 {
                    self.audio.trigger_event(WorldAudioEvent::GearShift {
                        auto_gearbox: snap.auto_gearbox_21024 != 0,
                    });
                }
            } else if self.sim_frame_count >= 2 {
                self.audio_baseline_ready = true;
            }
            // Retail `Vehicle_Sounds` (`src/truck/vehicle.cpp:3726-3740`):
            // heavy trucks (`body_mass > 5000 kg`) trigger `pss2Sound` on brake apply / stationary
            // air-pressure discharge (> 1 s idle) and `pssSound` on brake release.
            if snap.body_mass_3268 > 5000.0 {
                let air_on = snap.cab_brake_15312 > 0.1 || snap.cab_handbrake_15440 != 0;
                if self.audio_baseline_ready {
                    if self.prev_air_brake_on != air_on {
                        self.audio.trigger_event(if air_on {
                            WorldAudioEvent::AirBrakeApply
                        } else {
                            WorldAudioEvent::AirBrakeRelease
                        });
                    } else if !air_on && snap.cab_speed_13096.abs() < 0.1 {
                        if self.last_air_brake_idle_time + 1.0 < now_secs {
                            self.audio.trigger_event(WorldAudioEvent::AirBrakeApply);
                        }
                        self.last_air_brake_idle_time = now_secs;
                    }
                }
                self.prev_air_brake_on = air_on;
            }
            self.prev_gear_shift_flag = snap.flag_21000;
        } else {
            self.trailer_hud_state = 0;
            self.renderer.last_radar_signal = 0.0;
            self.renderer.last_radar_lamp_slot = 0;
            self.radar_state.reset();
        }

        let vfs = Arc::clone(&self.host.env.vfs);
        self.audio.update(Some(vfs.as_ref()), &frame_in);
    }
}

/// Retail `g_hd696348` off-road warning window (`80.0 < st < 100.0`, `helicopter.cpp:5577-5579`).
#[must_use]
pub(in crate::live_game) fn is_offroad_warning_margin(lat_margin: f64) -> bool {
    lat_margin.is_finite() && lat_margin > 80.0 && lat_margin < 100.0
}

/// Retail `Radio_Update` (`helicopter.cpp:4109-4122`, `g_64b5f0 = 10000.0 ms`):
/// advances `RadioPanel::i1268` (`0` = detached, `1` = coupled, `2` = detached warning blink/beep
/// active for `10.0 s` after uncoupling).
pub(in crate::live_game) const RETAIL_TRAILER_DETACH_WARN_SECS: f64 = 10.0;

#[must_use]
pub(in crate::live_game) fn step_trailer_hud_state(
    prev_state: i32,
    detached_at_secs: &mut f64,
    has_trailer: bool,
    now_secs: f64,
) -> i32 {
    if has_trailer {
        1
    } else if prev_state == 1 {
        *detached_at_secs = now_secs;
        2
    } else if prev_state == 2 {
        if now_secs > *detached_at_secs + RETAIL_TRAILER_DETACH_WARN_SECS {
            0
        } else {
            2
        }
    } else {
        0
    }
}

/// Retail `Vehicle_Sounds` (`vehicle.cpp:3601-3615`):
/// computes `stonesSound` linear intensity in `[0.0, 1.0]` from the 4 cab wheels touching
/// gravel/sand/dirt (`mat_kind0 == 1 && (mat_kind1 == 2 || mat_kind1 == 6)`).
#[must_use]
pub(in crate::live_game) fn compute_gravel_sound_vol(
    cab_tipped: i32,
    cab_all_airborne: i32,
    front_airborne: [i32; 2],
    proj_speed: f32,
    wheels: &[openkor_world::vehicle::CabWheelSoundSample; 4],
) -> f32 {
    if cab_tipped != 0
        || cab_all_airborne != 0
        || front_airborne[0] != 0
        || front_airborne[1] != 0
        || !proj_speed.is_finite()
        || proj_speed <= 1.0
    {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    let mut n = 0usize;
    for wc in wheels {
        if wc.touching != 0
            && wc.has_material
            && wc.mat_kind0 == 1
            && (wc.mat_kind1 == 6 || wc.mat_kind1 == 2)
        {
            sum += 0.25;
            n += 1;
        }
    }
    if n == 0 {
        return 0.0;
    }
    ((((f64::from(proj_speed) - 1.0) / 7.0).sqrt()) * sum).clamp(0.0, 1.0) as f32
}
