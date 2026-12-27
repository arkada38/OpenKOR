//! Shared interactive [`AppDelegate`] ([`InteractiveGameApp`]) used by desktop `openkor`
//! and Android `openkor-android`.

use std::time::{Duration, Instant};

use openkor_render::{RenderConfig, RenderEngine};

use crate::event::{AppEvent, KeyCode, StepAction, TouchEvent};
use crate::live_game::LiveGameSession;
use crate::runtime::{AppContext, AppDelegate};
use crate::timers::{FramePacer, MonotonicClock};

/// Tracks OS `std::thread::sleep` overshoot so high-FPS caps (120/144/240 FPS) never collapse
/// to ~64 FPS under Windows' default 15.6 ms timer tick without requiring `unsafe` Win32 calls.
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveSleepMargin {
    margin_ns: u64,
}

impl AdaptiveSleepMargin {
    const MIN_NS: u64 = 1_500_000;
    const INIT_NS: u64 = 2_000_000;
    const MAX_NS: u64 = 16_000_000;
    const SLEEP_HEADROOM_NS: u64 = 500_000;

    #[must_use]
    pub const fn new() -> Self {
        Self {
            margin_ns: Self::INIT_NS,
        }
    }

    #[must_use]
    pub const fn sleep_request_ns(&self, rem_ns: u64) -> u64 {
        if rem_ns > self.margin_ns + Self::SLEEP_HEADROOM_NS {
            rem_ns - self.margin_ns
        } else {
            0
        }
    }

    pub fn observe(&mut self, requested_ns: u64, actual_ns: u64) {
        let overshoot = actual_ns.saturating_sub(requested_ns);
        if overshoot > self.margin_ns {
            self.margin_ns = overshoot.clamp(Self::MIN_NS, Self::MAX_NS);
        } else {
            let decayed = self.margin_ns.saturating_sub(self.margin_ns / 32);
            self.margin_ns = decayed.max(overshoot).clamp(Self::MIN_NS, Self::MAX_NS);
        }
    }
}

impl Default for AdaptiveSleepMargin {
    fn default() -> Self {
        Self::new()
    }
}

/// Classifies fullscreen toggle chords (`Alt+Enter`, plus `Cmd+Ctrl+F` on macOS):
/// `Some(true)` = toggle fullscreen & consume, `Some(false)` = consume OS key-repeat without
/// re-toggling (preventing `Enter`/`F` leaks), `None` = pass through to the game.
#[must_use]
pub fn classify_fullscreen_hotkey(event: &AppEvent) -> Option<bool> {
    let AppEvent::Key {
        code,
        modifiers,
        pressed: true,
        repeat,
        ..
    } = *event
    else {
        return None;
    };
    let alt_enter = matches!(code, KeyCode::Enter | KeyCode::NumpadEnter)
        && modifiers.alt
        && !modifiers.ctrl
        && !modifiers.super_key
        && !modifiers.shift;
    let cmd_ctrl_f = cfg!(target_os = "macos")
        && code == KeyCode::F
        && modifiers.super_key
        && modifiers.ctrl
        && !modifiers.alt
        && !modifiers.shift;
    (alt_enter || cmd_ctrl_f).then_some(!repeat)
}

type TextInputPoller = Box<dyn FnMut(bool, &mut Vec<AppEvent>)>;

/// Interactive [`AppDelegate`] driving [`LiveGameSession`], `wgpu` surface lifecycle,
/// adaptive FPS pacing, cursor visibility, and OS/Android IME synchronization.
pub struct InteractiveGameApp {
    session: Box<LiveGameSession>,
    engine: Option<Box<RenderEngine>>,
    clock: MonotonicClock,
    pacer: FramePacer,
    sleep_margin: AdaptiveSleepMargin,
    paced_this_tick: bool,
    last_alpha: f32,
    fps_accum_secs: f64,
    fps_frames: u32,
    last_fps: f32,
    last_batches: usize,
    ime_active: bool,
    text_input_poller: Option<TextInputPoller>,
    polled_events: Vec<AppEvent>,
}

impl InteractiveGameApp {
    #[must_use]
    pub fn new(session: LiveGameSession) -> Self {
        Self::new_boxed(Box::new(session))
    }

    #[must_use]
    pub fn new_boxed(session: Box<LiveGameSession>) -> Self {
        let init_cap = session.presentation_pacing().max_fps;
        Self {
            session,
            engine: None,
            clock: MonotonicClock::new(),
            pacer: FramePacer::new(init_cap),
            sleep_margin: AdaptiveSleepMargin::new(),
            paced_this_tick: false,
            last_alpha: 1.0,
            fps_accum_secs: 0.0,
            fps_frames: 0,
            last_fps: 0.0,
            last_batches: 0,
            ime_active: false,
            text_input_poller: None,
            polled_events: Vec::new(),
        }
    }

    /// Registers an optional platform text-input poller invoked once per update tick with the
    /// current `wants_text_input` state (used on Android to bridge `GameTextInput` deltas).
    #[must_use]
    pub fn with_text_input_poller<F>(mut self, poller: F) -> Self
    where
        F: FnMut(bool, &mut Vec<AppEvent>) + 'static,
    {
        self.text_input_poller = Some(Box::new(poller));
        self
    }

    #[cfg(not(target_os = "android"))]
    fn update_title(&self, ctx: &AppContext) {
        if let Some(win) = ctx.main_window() {
            win.set_title(&self.session.status_title(self.last_fps, self.last_batches));
        }
    }

    fn wait_until_deadline(&mut self, start_ns: u64, rem_ns: u64) {
        let target_ns = start_ns.saturating_add(rem_ns);
        let req_sleep_ns = self.sleep_margin.sleep_request_ns(rem_ns);
        if req_sleep_ns > 0 {
            let before = self.clock.ticks_ns();
            std::thread::sleep(Duration::from_nanos(req_sleep_ns));
            let after = self.clock.ticks_ns();
            self.sleep_margin
                .observe(req_sleep_ns, after.saturating_sub(before));
        }
        while self.clock.ticks_ns() < target_ns {
            let left = target_ns.saturating_sub(self.clock.ticks_ns());
            if left > 250_000 {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    }
}

impl AppDelegate for InteractiveGameApp {
    fn on_resumed(&mut self, ctx: &mut AppContext) {
        let Some(win) = ctx.main_window() else {
            return;
        };
        let size = win.inner_size();
        let w = size.width.max(1);
        let h = size.height.max(1);
        self.session.handle_event(&AppEvent::Resized {
            width: w,
            height: h,
        });
        let pacing = self.session.presentation_pacing();
        self.pacer.set_max_fps(pacing.max_fps);
        if let Some(eng) = self.engine.as_mut() {
            eng.set_vsync(pacing.vsync);
            if self.session.auto_render_scale() {
                eng.set_auto_render_scale(true);
            } else {
                eng.set_render_scale(self.session.render_scale());
            }
            if let Err(err) = eng.resume_surface(win, w, h) {
                log::error!("openkor: resume_surface failed: {err}");
            }
        } else {
            let cfg = RenderConfig {
                width: w,
                height: h,
                vsync: pacing.vsync,
                msaa_samples: self.session.msaa_samples(),
                render_scale: self.session.render_scale(),
                auto_render_scale: self.session.auto_render_scale(),
                ..RenderConfig::default()
            };
            match RenderEngine::new_with_surface(win, ctx.display_handle(), cfg) {
                Ok(eng) => {
                    self.session.sync_msaa_from_engine(&eng);
                    log::info!(
                        "openkor: wgpu initialized on {:?} ({}, vsync={}, max_fps={}, msaa={}x, scale={:.0}%, auto={})",
                        eng.adapter_info().backend,
                        eng.adapter_info().name,
                        pacing.vsync,
                        pacing.max_fps,
                        eng.msaa_samples(),
                        eng.render_scale() * 100.0,
                        eng.auto_render_scale(),
                    );
                    self.engine = Some(Box::new(eng));
                }
                Err(err) => {
                    log::error!("openkor: RenderEngine::new_with_surface failed: {err}");
                    self.session.should_quit = true;
                }
            }
        }
        self.ime_active = false;
        self.session.on_resumed();
        #[cfg(not(target_os = "android"))]
        self.update_title(ctx);
    }

    fn on_suspended(&mut self, ctx: &mut AppContext) {
        self.pacer.reset();
        if self.ime_active {
            self.ime_active = false;
            ctx.set_text_input_active(false);
        }
        if let Some(poller) = self.text_input_poller.as_mut() {
            self.polled_events.clear();
            poller(false, &mut self.polled_events);
            self.polled_events.clear();
        }
        self.session.on_suspended(self.engine.as_deref_mut());
    }

    fn on_exit(&mut self, _ctx: &mut AppContext) {
        self.session.shutdown(self.engine.as_deref_mut());
    }

    fn on_event(&mut self, ctx: &mut AppContext, event: AppEvent) {
        #[cfg(not(target_os = "android"))]
        if let Some(should_toggle) = classify_fullscreen_hotkey(&event) {
            if should_toggle {
                let next = !ctx.is_fullscreen();
                ctx.set_fullscreen(next);
                self.session.set_window_fullscreen_state(next);
            }
            return;
        }
        let _ = ctx;
        match event {
            AppEvent::Resized { width, height } if width > 0 && height > 0 => {
                if let Some(eng) = self.engine.as_mut() {
                    eng.resize(width, height);
                }
            }
            AppEvent::Resized { .. } | AppEvent::Minimized => {
                self.pacer.reset();
            }
            _ => {}
        }
        self.session.handle_event(&event);
    }

    fn on_touch(&mut self, _ctx: &mut AppContext, touch: TouchEvent) {
        self.session.handle_touch(touch);
    }

    fn on_update(&mut self, ctx: &mut AppContext, dt_secs: f64) -> StepAction {
        if self.session.should_quit {
            return StepAction::Exit(0);
        }

        let wants_ime = self.session.wants_text_input();
        let reopen_ime = self.session.take_ime_reopen_request() && wants_ime;
        if wants_ime != self.ime_active || reopen_ime {
            self.ime_active = wants_ime;
            ctx.set_text_input_active(wants_ime);
        }
        if let Some(poller) = self.text_input_poller.as_mut() {
            self.polled_events.clear();
            poller(wants_ime, &mut self.polled_events);
            for ev in self.polled_events.drain(..) {
                self.session.handle_event(&ev);
            }
        }

        let (_, alpha) = self.session.step_sim(dt_secs);
        self.last_alpha = alpha;
        self.paced_this_tick = true;

        if let Some(pacing) = self.session.take_pending_pacing_update() {
            if let Some(eng) = self.engine.as_mut() {
                eng.set_vsync(pacing.vsync);
            }
            self.pacer.set_max_fps(pacing.max_fps);
        }

        #[cfg(not(target_os = "android"))]
        if let Some((w, h, fs_opt)) = self.session.take_pending_window_config() {
            if let Some(fs) = fs_opt {
                ctx.set_fullscreen(fs);
            }
            if !ctx.is_fullscreen() {
                ctx.request_window_size(w, h);
            }
        }

        // Hide OS pointer while retail software cursor (`cursor.msk`/`cursor_a.msk`), loading, or a movie is active.
        let hide_os_cursor = self.session.is_movie_playing()
            || (!self.session.ui.dev_menu.open
                && (self.session.ui.economy.is_some()
                    || self.session.ui.screen != openkor_ui::UiScreen::InGame
                    || self.session.is_replay_playing()));
        ctx.set_game_cursor_hidden(hide_os_cursor);

        self.fps_accum_secs += dt_secs;
        self.fps_frames += 1;
        if self.fps_accum_secs >= 0.4 {
            self.last_fps = (f64::from(self.fps_frames) / self.fps_accum_secs) as f32;
            self.session.last_fps = self.last_fps;
            self.fps_accum_secs = 0.0;
            self.fps_frames = 0;
            #[cfg(not(target_os = "android"))]
            self.update_title(ctx);
        }

        if self.session.should_quit {
            StepAction::Exit(0)
        } else {
            StepAction::Continue
        }
    }

    fn on_render(&mut self, ctx: &mut AppContext) {
        if ctx.lifecycle.drawable_size() == (0, 0) {
            self.pacer.reset();
            return;
        }
        let should_pace = std::mem::take(&mut self.paced_this_tick);
        let render_res = {
            let Some(eng) = self.engine.as_deref_mut() else {
                return;
            };
            match self.session.render(eng, self.last_alpha) {
                Ok(batches) => {
                    self.last_batches = batches;
                    let pre_swap_ns = self.clock.ticks_ns();
                    let present_start = Instant::now();
                    if let Err(err) = eng.present() {
                        log::warn!("openkor: present warning: {err}");
                    }
                    let present_dur = present_start.elapsed();
                    Ok((pre_swap_ns, present_start, present_dur))
                }
                Err(err) => Err(err),
            }
        };
        match render_res {
            Ok((pre_swap_ns, present_start, present_dur)) => {
                let pacer_start = Instant::now();
                if should_pace {
                    let post_swap_ns = self.clock.ticks_ns();
                    let unlimited = self.pacer.max_fps() == 0;
                    let sleep_ns =
                        self.pacer
                            .compute_sleep_ns(pre_swap_ns, post_swap_ns, unlimited);
                    if sleep_ns > 0 {
                        self.wait_until_deadline(post_swap_ns, sleep_ns);
                        self.pacer.commit_after_sleep(self.clock.ticks_ns());
                    }
                }
                let pacer_dur = pacer_start.elapsed();
                if let Some(eng) = self.engine.as_deref() {
                    self.session.commit_frame_profile(
                        eng,
                        present_start,
                        present_dur,
                        pacer_start,
                        pacer_dur,
                    );
                }
            }
            Err(err) => {
                log::warn!("openkor: render frame error: {err}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::event::Modifiers;

    #[test]
    fn fullscreen_toggle_hotkey_matches_alt_enter_and_macos_cmd_ctrl_f() {
        let mk = |code: KeyCode, modifiers: Modifiers, pressed: bool, repeat: bool| AppEvent::Key {
            code,
            vk: 0,
            cp1251_char: 0,
            modifiers,
            pressed,
            repeat,
        };
        let alt = Modifiers {
            alt: true,
            ..Modifiers::default()
        };
        assert_eq!(
            classify_fullscreen_hotkey(&mk(KeyCode::Enter, alt, true, false)),
            Some(true)
        );
        assert_eq!(
            classify_fullscreen_hotkey(&mk(KeyCode::NumpadEnter, alt, true, false)),
            Some(true)
        );
        // Key-repeat must be consumed (`Some(false)`) without re-toggling or leaking `Enter`.
        assert_eq!(
            classify_fullscreen_hotkey(&mk(KeyCode::Enter, alt, true, true)),
            Some(false)
        );
        assert_eq!(
            classify_fullscreen_hotkey(&mk(KeyCode::Enter, alt, false, false)),
            None
        );
        assert_eq!(
            classify_fullscreen_hotkey(&mk(KeyCode::Enter, Modifiers::default(), true, false)),
            None
        );
        let cmd_ctrl = Modifiers {
            super_key: true,
            ctrl: true,
            ..Modifiers::default()
        };
        assert_eq!(
            classify_fullscreen_hotkey(&mk(KeyCode::F, cmd_ctrl, true, false)),
            cfg!(target_os = "macos").then_some(true)
        );
        assert_eq!(
            classify_fullscreen_hotkey(&mk(KeyCode::F, cmd_ctrl, true, true)),
            cfg!(target_os = "macos").then_some(false)
        );
    }

    #[test]
    fn adaptive_sleep_margin_avoids_windows_15ms_overshoot_collapse() {
        let mut m = AdaptiveSleepMargin::new();
        // Initially 2 ms margin: 5.5 ms remaining asks OS to sleep 3.5 ms.
        assert_eq!(m.sleep_request_ns(5_500_000), 3_500_000);
        // Simulate Windows 15.6 ms timer tick overshooting 3.5 ms sleep to 15.6 ms.
        m.observe(3_500_000, 15_600_000);
        assert!(m.margin_ns >= 12_000_000);
        // Subsequent 144 FPS frames (6.94 ms) skip OS sleep and spin-yield cleanly.
        assert_eq!(m.sleep_request_ns(5_500_000), 0);
        // Very long waits (e.g. 30 FPS = 33 ms) still sleep most of the frame.
        assert!(m.sleep_request_ns(30_000_000) > 15_000_000);
    }

    #[test]
    fn interactive_game_app_stays_small_on_stack_for_android_1mb_thread() {
        assert!(
            std::mem::size_of::<InteractiveGameApp>() <= 512,
            "InteractiveGameApp must keep large session/render state boxed on the heap (was {} bytes)",
            std::mem::size_of::<InteractiveGameApp>()
        );
    }
}
