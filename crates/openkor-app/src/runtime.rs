//! `winit` event-loop runtime, `AppDelegate` step-driven host, and headless runner.

#[cfg(target_os = "macos")]
use std::cell::Cell;
use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use winit::application::ApplicationHandler;
use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::event::{
    DeviceEvent, DeviceId, ElementState, Ime, MouseButton as WinitMouseButton, MouseScrollDelta,
    WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, OwnedDisplayHandle};
use winit::keyboard::{Key, NamedKey};
#[cfg(target_os = "macos")]
use winit::platform::macos::{WindowAttributesExtMacOS, WindowExtMacOS};
#[cfg(not(target_os = "macos"))]
use winit::window::Fullscreen;
use winit::window::{CursorGrabMode, Window, WindowAttributes, WindowId};

use crate::event::{
    AppEvent, AppTouchPhase, Modifiers, MouseButton, StepAction, TouchEvent, WindowRole,
};
use crate::keymap::{
    extract_text_input, normalize_winit_keycode, translate_key_char, winit_key_to_vk,
};
use crate::lifecycle::{AppLifecycleState, LifecycleMachine};

/// Errors returned by `openkor-app` runtime entry points.
#[derive(Debug)]
pub enum AppError {
    /// OS event loop could not be created (e.g., headless CI without X11/Wayland display).
    EventLoopUnavailable(String),
    /// Window creation failed.
    WindowCreationFailed(String),
    /// Event loop exited with a runtime error.
    EventLoopFailed(String),
    /// Operation unsupported on the current platform.
    Unsupported(&'static str),
}

impl fmt::Display for AppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EventLoopUnavailable(msg) => write!(f, "event loop unavailable: {msg}"),
            Self::WindowCreationFailed(msg) => write!(f, "window creation failed: {msg}"),
            Self::EventLoopFailed(msg) => write!(f, "event loop failed: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported platform operation: {msg}"),
        }
    }
}

impl std::error::Error for AppError {}

/// Window creation parameters for the primary gameplay window.
#[derive(Debug, Clone)]
pub struct WindowConfig {
    pub title: String,
    pub width: u32,
    pub height: u32,
    pub fullscreen: bool,
    pub resizable: bool,
    pub visible: bool,
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            title: "OpenKOR — Hard Truck 2".to_string(),
            width: 1280,
            height: 720,
            fullscreen: false,
            resizable: true,
            visible: true,
        }
    }
}

/// Top-level application configuration for [`run_app`] / [`run_app_with_event_loop`] / [`run_headless`].
#[derive(Debug, Clone)]
pub struct AppConfig {
    pub window: WindowConfig,
    pub headless: bool,
    pub fixed_headless_dt_secs: f64,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            window: WindowConfig::default(),
            headless: false,
            fixed_headless_dt_secs: 1.0 / 60.0,
        }
    }
}

/// Context passed into [`AppDelegate`] callbacks.
///
/// Provides safe access to the active `Arc<Window>` (which implements `wgpu::WindowHandle`
/// cleanly), lifecycle state, cursor/grab controls, and IME toggle.
pub struct AppContext {
    main_window: Option<Arc<Window>>,
    display_handle: Option<OwnedDisplayHandle>,
    #[cfg(target_os = "macos")]
    native_fs_exit_at: Cell<Option<Instant>>,
    pub lifecycle: LifecycleMachine,
}

impl AppContext {
    #[must_use]
    pub fn new() -> Self {
        Self {
            main_window: None,
            display_handle: None,
            #[cfg(target_os = "macos")]
            native_fs_exit_at: Cell::new(None),
            lifecycle: LifecycleMachine::new(),
        }
    }

    /// Returns a cloned `Arc<Window>` handle suitable for `RenderEngine::new_with_surface` or
    /// `RenderEngine::resume_surface`. Returns `None` in headless mode or when suspended.
    #[must_use]
    pub fn main_window(&self) -> Option<Arc<Window>> {
        self.main_window.clone()
    }

    /// Returns a cloned [`OwnedDisplayHandle`] tied to the `winit` event loop (not the window)
    /// for `wgpu::InstanceDescriptor::new_with_display_handle`. Returns `None` in headless mode.
    #[must_use]
    pub fn display_handle(&self) -> Option<OwnedDisplayHandle> {
        self.display_handle.clone()
    }

    pub fn set_game_cursor_hidden(&mut self, hidden: bool) {
        self.lifecycle.set_game_cursor_hidden(hidden);
        self.apply_cursor_visibility();
    }

    pub fn set_overlay_capturing_mouse(&mut self, capturing: bool) {
        self.lifecycle.set_overlay_capturing_mouse(capturing);
        self.apply_cursor_visibility();
    }

    pub fn set_relative_mouse_mode(&mut self, enabled: bool) {
        self.lifecycle.set_relative_mouse_mode(enabled);
        let active = self.lifecycle.is_relative_mouse_mode();
        if let Some(win) = self.main_window.as_ref() {
            apply_relative_mouse(win, active);
        }
        self.apply_cursor_visibility();
    }

    pub fn set_text_input_active(&mut self, active: bool) {
        self.lifecycle.set_text_input_active(active);
        if let Some(win) = self.main_window.as_ref() {
            win.set_ime_allowed(active);
        }
    }

    pub fn warp_cursor(&self, phys_x: f64, phys_y: f64) {
        if let Some(win) = self.main_window.as_ref()
            && let Err(err) = win.set_cursor_position(PhysicalPosition::new(phys_x, phys_y))
        {
            log::debug!("openkor-app: set_cursor_position unsupported/failed: {err}");
        }
    }

    /// Requests a logical window size change (e.g. from `TRUCK.INI` `video` resolution selector).
    pub fn request_window_size(&self, width: u32, height: u32) {
        if let Some(win) = self.main_window.as_ref()
            && width >= 320
            && height >= 240
        {
            let _ = win.request_inner_size(winit::dpi::LogicalSize::new(width, height));
        }
    }

    /// Returns whether the main window is currently in fullscreen mode.
    #[must_use]
    pub fn is_fullscreen(&self) -> bool {
        let Some(win) = self.main_window.as_ref() else {
            return false;
        };
        #[cfg(target_os = "macos")]
        {
            win.simple_fullscreen() || win.fullscreen().is_some()
        }
        #[cfg(not(target_os = "macos"))]
        {
            win.fullscreen().is_some()
        }
    }

    /// Switches the main window between borderless fullscreen and windowed mode.
    ///
    /// On macOS uses `set_simple_fullscreen` (instant borderless fullscreen without creating a
    /// separate Space, hiding Dock and Menu Bar via `with_borderless_game(true)`).
    pub fn set_fullscreen(&self, fullscreen: bool) {
        if let Some(win) = self.main_window.as_ref() {
            #[cfg(target_os = "macos")]
            {
                if win.fullscreen().is_some() {
                    if !fullscreen {
                        self.native_fs_exit_at.set(Some(Instant::now()));
                        win.set_fullscreen(None);
                    }
                    return;
                }
                // Guard against re-entering simple fullscreen while macOS's ~0.7 s native Space
                // exit animation is still restoring window frame/style.
                if fullscreen
                    && self
                        .native_fs_exit_at
                        .get()
                        .is_some_and(|t| t.elapsed() < Duration::from_secs(1))
                {
                    return;
                }
                self.native_fs_exit_at.set(None);
                let _ = win.set_simple_fullscreen(fullscreen);
            }
            #[cfg(not(target_os = "macos"))]
            {
                let mode = fullscreen.then_some(Fullscreen::Borderless(None));
                win.set_fullscreen(mode);
                win.set_decorations(!fullscreen);
                win.set_resizable(!fullscreen);
            }
        }
    }

    fn apply_cursor_visibility(&self) {
        if let Some(win) = self.main_window.as_ref() {
            win.set_cursor_visible(self.lifecycle.should_cursor_be_visible());
        }
    }
}

impl Default for AppContext {
    fn default() -> Self {
        Self::new()
    }
}

/// Step-driven application delegate driven by [`run_app`], [`run_app_with_event_loop`], or
/// [`run_headless`].
///
/// Lifecycle guarantees (Android & Wayland safe):
/// - `on_resumed` is called **after** `ctx.main_window()` has been created (or in headless mode).
/// - `on_suspended` is called **strictly before** `ctx.main_window()` is dropped, so callers MUST
///   detach/drop their `wgpu::Surface` (`RenderEngine::suspend_surface`) inside `on_suspended`.
pub trait AppDelegate {
    fn on_resumed(&mut self, _ctx: &mut AppContext) {}
    fn on_suspended(&mut self, _ctx: &mut AppContext) {}
    fn on_exit(&mut self, _ctx: &mut AppContext) {}
    fn on_event(&mut self, _ctx: &mut AppContext, _event: AppEvent) {}
    fn on_touch(&mut self, _ctx: &mut AppContext, _touch: TouchEvent) {}
    fn on_update(&mut self, ctx: &mut AppContext, dt_secs: f64) -> StepAction;
    fn on_render(&mut self, _ctx: &mut AppContext) {}
}

/// Runs an [`AppDelegate`] deterministically in pure headless mode with zero `winit` event-loop
/// or `gilrs` hardware initialization.
pub fn run_headless<D: AppDelegate>(config: &AppConfig, delegate: &mut D) -> Result<i32, AppError> {
    let mut ctx = AppContext::new();
    let w = config.window.width.max(1);
    let h = config.window.height.max(1);
    ctx.lifecycle.on_resumed(w, h, 1.0);
    ctx.lifecycle.reveal_main_window();
    delegate.on_resumed(&mut ctx);

    let dt = if config.fixed_headless_dt_secs >= 0.0 {
        config.fixed_headless_dt_secs
    } else {
        0.0
    };
    let exit_code = loop {
        match delegate.on_update(&mut ctx, dt) {
            StepAction::Continue => {}
            StepAction::Exit(code) => break code,
        }
    };

    delegate.on_exit(&mut ctx);
    ctx.lifecycle.on_suspended();
    delegate.on_suspended(&mut ctx);
    ctx.lifecycle.on_exit();
    Ok(exit_code)
}

/// Runs an [`AppDelegate`] using a caller-constructed `winit::EventLoop` (required on Android
/// where `EventLoop::builder().with_android_app(app).build()` supplies `AndroidApp`).
pub fn run_app_with_event_loop<D: AppDelegate>(
    event_loop: EventLoop<()>,
    config: AppConfig,
    mut delegate: D,
) -> Result<i32, AppError> {
    if config.headless {
        return run_headless(&config, &mut delegate);
    }
    // Wait until the first `resumed()` before switching to `ControlFlow::Poll`.
    event_loop.set_control_flow(ControlFlow::Wait);

    let mut runner = DelegateAppRunner {
        config,
        delegate,
        ctx: AppContext::new(),
        modifiers: Modifiers::default(),
        last_step: Instant::now(),
        exit_code: 0,
        exiting: false,
        exit_notified: false,
    };
    event_loop
        .run_app(&mut runner)
        .map_err(|e| AppError::EventLoopFailed(e.to_string()))?;
    Ok(runner.exit_code)
}

/// Runs an [`AppDelegate`] on a newly created desktop `winit::EventLoop`.
///
/// On Android, returns `Err(AppError::Unsupported(...))` instead of panicking — Android entry
/// points must construct the `EventLoop` with `AndroidApp` and call [`run_app_with_event_loop`].
pub fn run_app<D: AppDelegate>(config: AppConfig, mut delegate: D) -> Result<i32, AppError> {
    if config.headless {
        return run_headless(&config, &mut delegate);
    }
    #[cfg(target_os = "android")]
    {
        let _ = &mut delegate;
        Err(AppError::Unsupported(
            "Android requires run_app_with_event_loop with AndroidApp",
        ))
    }
    #[cfg(not(target_os = "android"))]
    {
        let event_loop =
            EventLoop::new().map_err(|e| AppError::EventLoopUnavailable(e.to_string()))?;
        run_app_with_event_loop(event_loop, config, delegate)
    }
}

// ---------------------------------------------------------------------------
// Shared event-translation and teardown helpers

/// Executes `on_suspend` while `resource` is still live, then drops `resource`.
///
/// Centralizing this sequence ensures Android/Wayland `wgpu::Surface` teardown always completes
/// before the underlying native window handle is released.
fn suspend_before_drop<T>(resource: &mut Option<T>, on_suspend: impl FnOnce(&mut Option<T>)) {
    on_suspend(resource);
    *resource = None;
}

fn apply_relative_mouse(win: &Window, enabled: bool) {
    if enabled {
        if win.set_cursor_grab(CursorGrabMode::Locked).is_err()
            && let Err(err) = win.set_cursor_grab(CursorGrabMode::Confined)
        {
            log::debug!("openkor-app: cursor grab unsupported: {err}");
        }
    } else if let Err(err) = win.set_cursor_grab(CursorGrabMode::None) {
        log::debug!("openkor-app: cursor grab release failed: {err}");
    }
}

fn build_main_window_attrs(cfg: &WindowConfig, event_loop: &ActiveEventLoop) -> WindowAttributes {
    // Keep normal windowed size at creation so exiting fullscreen restores `cfg.width x cfg.height`
    // rather than full-monitor dimensions on both Windows and macOS (`simple_fullscreen`).
    let mut attrs = Window::default_attributes()
        .with_title(cfg.title.clone())
        .with_inner_size(PhysicalSize::new(cfg.width.max(1), cfg.height.max(1)))
        .with_visible(cfg.visible);

    #[cfg(target_os = "macos")]
    {
        let _ = event_loop;
        attrs = attrs
            .with_resizable(cfg.resizable)
            .with_borderless_game(true);
    }

    #[cfg(not(target_os = "macos"))]
    {
        if cfg.fullscreen {
            attrs = attrs.with_decorations(false).with_resizable(false);
            // Defer `with_fullscreen` when created hidden behind a splash so Windows does not
            // mark the hidden window fullscreen and steal focus from the splash screen.
            if cfg.visible {
                attrs = attrs
                    .with_fullscreen(Some(Fullscreen::Borderless(event_loop.primary_monitor())));
            }
        } else {
            attrs = attrs.with_resizable(cfg.resizable);
        }
    }
    attrs
}

fn translate_window_event(
    role: WindowRole,
    event: &WindowEvent,
    main_window: Option<&Window>,
    lifecycle: &mut LifecycleMachine,
    modifiers: &mut Modifiers,
    out: &mut Vec<AppEvent>,
) {
    match event {
        WindowEvent::CloseRequested => {
            if let Some(ev) = lifecycle.on_close_requested(role) {
                out.push(ev);
            }
        }
        WindowEvent::Resized(size) => {
            let was_rel = lifecycle.is_relative_mouse_mode();
            let is_min = main_window.and_then(Window::is_minimized).unwrap_or(false);
            let (w, h) = if is_min {
                (0, 0)
            } else {
                (size.width, size.height)
            };
            if let Some(ev) = lifecycle.on_resize(role, w, h) {
                if was_rel
                    && !lifecycle.is_relative_mouse_mode()
                    && let Some(win) = main_window
                {
                    apply_relative_mouse(win, false);
                    win.set_cursor_visible(lifecycle.should_cursor_be_visible());
                }
                out.push(ev);
            }
        }
        WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
            if role == WindowRole::Main {
                lifecycle.set_scale_factor(*scale_factor);
            }
        }
        WindowEvent::Focused(focused) => {
            if *focused
                && role == WindowRole::Main
                && lifecycle.state() == AppLifecycleState::Minimized
            {
                let is_min = main_window.and_then(Window::is_minimized).unwrap_or(false);
                if !is_min {
                    let (w, h) = main_window
                        .map(|win| {
                            let sz = win.inner_size();
                            (sz.width, sz.height)
                        })
                        .unwrap_or_else(|| lifecycle.scene_size());
                    if let Some(restored) = lifecycle.on_restored(role, w, h) {
                        out.push(restored);
                    }
                }
            }
            let was_rel = lifecycle.is_relative_mouse_mode();
            if let Some(ev) = lifecycle.on_focus_changed(role, *focused) {
                if !focused {
                    modifiers.clear();
                    if was_rel && let Some(win) = main_window {
                        apply_relative_mouse(win, false);
                        win.set_cursor_visible(lifecycle.should_cursor_be_visible());
                    }
                }
                out.push(ev);
            }
        }
        WindowEvent::ModifiersChanged(mods) => {
            if role == WindowRole::Main {
                modifiers.apply_winit_modifiers(*mods);
            }
        }
        WindowEvent::KeyboardInput {
            event: key_ev,
            is_synthetic: false,
            ..
        } => {
            if role != WindowRole::Main {
                return;
            }
            let pressed = key_ev.state == ElementState::Pressed;
            let code = normalize_winit_keycode(key_ev.physical_key, &key_ev.logical_key);
            let is_alt_graph = matches!(key_ev.logical_key, Key::Named(NamedKey::AltGraph));
            modifiers.apply_key_edge(code, is_alt_graph, pressed);
            let vk = winit_key_to_vk(&key_ev.logical_key, key_ev.physical_key);
            let text_str = key_ev.text.as_deref();
            let cp1251_char = if pressed {
                translate_key_char(&key_ev.logical_key, code, text_str, *modifiers)
            } else {
                0
            };
            out.push(AppEvent::Key {
                code,
                vk,
                cp1251_char,
                modifiers: *modifiers,
                pressed,
                repeat: key_ev.repeat,
            });
            if pressed && let Some(txt) = extract_text_input(text_str, *modifiers) {
                out.push(AppEvent::TextInput(txt));
            }
        }
        WindowEvent::Ime(Ime::Commit(s)) => {
            if role == WindowRole::Main
                && let Some(txt) = extract_text_input(Some(s.as_str()), *modifiers)
            {
                out.push(AppEvent::TextInput(txt));
            }
        }
        WindowEvent::CursorMoved { position, .. } => {
            if let Some(ev) = lifecycle.on_cursor_moved(role, position.x as f32, position.y as f32)
            {
                out.push(ev);
            }
        }
        WindowEvent::MouseInput { state, button, .. } => {
            if role == WindowRole::Splash {
                return;
            }
            let mapped = match button {
                WinitMouseButton::Left => Some(MouseButton::Left),
                WinitMouseButton::Right => Some(MouseButton::Right),
                WinitMouseButton::Middle => Some(MouseButton::Middle),
                _ => None,
            };
            if let Some(btn) = mapped {
                let (x, y) = lifecycle.last_cursor_pos();
                out.push(AppEvent::MouseButton {
                    button: btn,
                    x,
                    y,
                    pressed: *state == ElementState::Pressed,
                });
            }
        }
        WindowEvent::MouseWheel { delta, .. } => {
            if role == WindowRole::Splash {
                return;
            }
            match delta {
                MouseScrollDelta::LineDelta(_, y) if *y != 0.0 => {
                    out.push(AppEvent::MouseWheel { delta_y: *y });
                }
                MouseScrollDelta::PixelDelta(p) if p.x != 0.0 || p.y != 0.0 => {
                    out.push(AppEvent::TrackpadPan {
                        dx: p.x as f32,
                        dy: p.y as f32,
                    });
                }
                _ => {}
            }
        }
        WindowEvent::PinchGesture { delta, .. }
            if role != WindowRole::Splash && delta.is_finite() && *delta != 0.0 =>
        {
            out.push(AppEvent::PinchGesture {
                delta: *delta as f32,
            });
        }
        WindowEvent::DoubleTapGesture { .. } if role != WindowRole::Splash => {
            out.push(AppEvent::DoubleTapGesture);
        }
        _ => {}
    }
}

fn translate_device_event(
    event: &DeviceEvent,
    lifecycle: &LifecycleMachine,
    out: &mut Vec<AppEvent>,
) {
    if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event
        && let Some(ev) = lifecycle.on_raw_mouse_delta(*dx as f32, *dy as f32)
    {
        out.push(ev);
    }
}

// ---------------------------------------------------------------------------
// Inverted `run_app` ApplicationHandler

struct DelegateAppRunner<D: AppDelegate> {
    config: AppConfig,
    delegate: D,
    ctx: AppContext,
    modifiers: Modifiers,
    last_step: Instant,
    exit_code: i32,
    exiting: bool,
    exit_notified: bool,
}

fn control_flow_for_lifecycle(can_present: bool, now: Instant) -> ControlFlow {
    if can_present {
        ControlFlow::Poll
    } else {
        ControlFlow::WaitUntil(now + Duration::from_millis(16))
    }
}

impl<D: AppDelegate> DelegateAppRunner<D> {
    fn notify_exit_once(&mut self) {
        if !self.exit_notified {
            self.exit_notified = true;
            self.delegate.on_exit(&mut self.ctx);
        }
    }

    fn suspend_and_drop_window(&mut self) {
        if !self.ctx.lifecycle.is_surface_attached() && self.ctx.main_window.is_none() {
            return;
        }
        let delegate = &mut self.delegate;
        let ctx = &mut self.ctx;
        ctx.lifecycle.on_suspended();
        let mut window_slot = ctx.main_window.take();
        suspend_before_drop(&mut window_slot, |live_win| {
            ctx.main_window = live_win.clone();
            delegate.on_suspended(ctx);
            ctx.main_window = None;
        });
    }
}

impl<D: AppDelegate> ApplicationHandler for DelegateAppRunner<D> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.ctx.main_window.is_none() {
            let attrs = build_main_window_attrs(&self.config.window, event_loop);
            match event_loop.create_window(attrs) {
                Ok(win) => {
                    #[cfg(target_os = "macos")]
                    if self.config.window.fullscreen && self.config.window.visible {
                        let _ = win.set_simple_fullscreen(true);
                    }
                    let size = win.inner_size();
                    let scale = win.scale_factor();
                    let arc = Arc::new(win);
                    self.ctx.display_handle = Some(event_loop.owned_display_handle());
                    self.ctx.main_window = Some(arc);
                    self.ctx
                        .lifecycle
                        .on_resumed(size.width, size.height, scale);
                    if self.config.window.visible {
                        self.ctx.lifecycle.reveal_main_window();
                    }
                    self.ctx.apply_cursor_visibility();
                    self.last_step = Instant::now();
                    event_loop.set_control_flow(ControlFlow::Poll);
                    self.delegate.on_resumed(&mut self.ctx);
                }
                Err(err) => {
                    log::error!("openkor-app: failed to create main window on resume: {err}");
                    self.exit_code = -1;
                    self.exiting = true;
                    event_loop.exit();
                }
            }
        }
    }

    fn suspended(&mut self, event_loop: &ActiveEventLoop) {
        event_loop.set_control_flow(ControlFlow::Wait);
        self.suspend_and_drop_window();
    }

    fn window_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        if let WindowEvent::Touch(touch) = &event {
            let phase = match touch.phase {
                winit::event::TouchPhase::Started => AppTouchPhase::Started,
                winit::event::TouchPhase::Moved => AppTouchPhase::Moved,
                winit::event::TouchPhase::Ended => AppTouchPhase::Ended,
                winit::event::TouchPhase::Cancelled => AppTouchPhase::Cancelled,
            };
            self.delegate.on_touch(
                &mut self.ctx,
                TouchEvent {
                    id: touch.id,
                    phase,
                    x: touch.location.x as f32,
                    y: touch.location.y as f32,
                },
            );
            return;
        }
        let mut events = Vec::new();
        translate_window_event(
            WindowRole::Main,
            &event,
            self.ctx.main_window.as_deref(),
            &mut self.ctx.lifecycle,
            &mut self.modifiers,
            &mut events,
        );
        for ev in events {
            self.delegate.on_event(&mut self.ctx, ev);
        }
        if matches!(event, WindowEvent::RedrawRequested)
            && !self.exiting
            && self.ctx.lifecycle.can_present()
        {
            self.delegate.on_render(&mut self.ctx);
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        let mut events = Vec::new();
        translate_device_event(&event, &self.ctx.lifecycle, &mut events);
        for ev in events {
            self.delegate.on_event(&mut self.ctx, ev);
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.exiting
            || !matches!(
                self.ctx.lifecycle.state(),
                AppLifecycleState::Active | AppLifecycleState::Minimized
            )
        {
            return;
        }
        let now = Instant::now();
        let dt = now.duration_since(self.last_step).as_secs_f64();
        self.last_step = now;

        match self.delegate.on_update(&mut self.ctx, dt) {
            StepAction::Continue => {
                let can_present = self.ctx.lifecycle.can_present();
                event_loop.set_control_flow(control_flow_for_lifecycle(can_present, now));
                if can_present {
                    self.delegate.on_render(&mut self.ctx);
                }
            }
            StepAction::Exit(code) => {
                self.exit_code = code;
                self.exiting = true;
                self.notify_exit_once();
                self.suspend_and_drop_window();
                self.ctx.lifecycle.on_exit();
                event_loop.exit();
            }
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.notify_exit_once();
        self.suspend_and_drop_window();
        self.ctx.lifecycle.on_exit();
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use super::*;

    struct CountingDelegate {
        resumed: u32,
        suspended: u32,
        updates: u32,
        target_frames: u32,
        exit_code: i32,
    }

    impl AppDelegate for CountingDelegate {
        fn on_resumed(&mut self, _ctx: &mut AppContext) {
            self.resumed += 1;
        }

        fn on_suspended(&mut self, _ctx: &mut AppContext) {
            self.suspended += 1;
        }

        fn on_update(&mut self, _ctx: &mut AppContext, dt_secs: f64) -> StepAction {
            assert!(dt_secs >= 0.0);
            self.updates += 1;
            if self.updates >= self.target_frames {
                StepAction::Exit(self.exit_code)
            } else {
                StepAction::Continue
            }
        }
    }

    #[test]
    fn run_headless_steps_delegate_and_fires_lifecycle_hooks() {
        let cfg = AppConfig {
            headless: true,
            fixed_headless_dt_secs: 1.0 / 60.0,
            ..Default::default()
        };
        let mut del = CountingDelegate {
            resumed: 0,
            suspended: 0,
            updates: 0,
            target_frames: 5,
            exit_code: 42,
        };
        let rc = run_headless(&cfg, &mut del).expect("headless run must succeed");
        assert_eq!(rc, 42);
        assert_eq!(del.resumed, 1);
        assert_eq!(del.updates, 5);
        assert_eq!(del.suspended, 1);
    }

    #[test]
    fn shared_event_translator_caches_cursor_normalizes_wheel_and_filters_splash() {
        let mut lc = LifecycleMachine::new();
        lc.on_resumed(1280, 720, 1.0);
        let mut mods = Modifiers::default();
        let mut out = Vec::new();

        // Splash mouse move and close are suppressed
        translate_window_event(
            WindowRole::Splash,
            &WindowEvent::CursorMoved {
                device_id: DeviceId::dummy(),
                position: PhysicalPosition::new(50.0, 60.0),
            },
            None,
            &mut lc,
            &mut mods,
            &mut out,
        );
        translate_window_event(
            WindowRole::Splash,
            &WindowEvent::CloseRequested,
            None,
            &mut lc,
            &mut mods,
            &mut out,
        );
        assert!(out.is_empty());

        // Main cursor move caches position for subsequent MouseInput
        translate_window_event(
            WindowRole::Main,
            &WindowEvent::CursorMoved {
                device_id: DeviceId::dummy(),
                position: PhysicalPosition::new(320.0, 240.0),
            },
            None,
            &mut lc,
            &mut mods,
            &mut out,
        );
        translate_window_event(
            WindowRole::Main,
            &WindowEvent::MouseInput {
                device_id: DeviceId::dummy(),
                state: ElementState::Pressed,
                button: WinitMouseButton::Left,
            },
            None,
            &mut lc,
            &mut mods,
            &mut out,
        );
        assert_eq!(
            out[1],
            AppEvent::MouseButton {
                button: MouseButton::Left,
                x: 320.0,
                y: 240.0,
                pressed: true,
            }
        );

        // Wheel line delta & pixel delta normalization
        out.clear();
        translate_window_event(
            WindowRole::Main,
            &WindowEvent::MouseWheel {
                device_id: DeviceId::dummy(),
                delta: MouseScrollDelta::LineDelta(0.0, 2.0),
                phase: winit::event::TouchPhase::Moved,
            },
            None,
            &mut lc,
            &mut mods,
            &mut out,
        );
        translate_window_event(
            WindowRole::Main,
            &WindowEvent::MouseWheel {
                device_id: DeviceId::dummy(),
                delta: MouseScrollDelta::PixelDelta(PhysicalPosition::new(0.0, -80.0)),
                phase: winit::event::TouchPhase::Moved,
            },
            None,
            &mut lc,
            &mut mods,
            &mut out,
        );
        assert_eq!(
            out,
            vec![
                AppEvent::MouseWheel { delta_y: 2.0 },
                AppEvent::TrackpadPan { dx: 0.0, dy: -80.0 },
            ]
        );

        // IME commit produces TextInput
        out.clear();
        translate_window_event(
            WindowRole::Main,
            &WindowEvent::Ime(Ime::Commit("Дальнобойщики".to_string())),
            None,
            &mut lc,
            &mut mods,
            &mut out,
        );
        assert_eq!(out, vec![AppEvent::TextInput("Дальнобойщики".to_string())]);

        // Focus loss clears modifiers and gates raw mouse delta
        out.clear();
        mods.ctrl = true;
        mods.lctrl = true;
        lc.set_relative_mouse_mode(true);
        translate_device_event(
            &DeviceEvent::MouseMotion { delta: (5.0, -3.0) },
            &lc,
            &mut out,
        );
        assert_eq!(out, vec![AppEvent::MouseDelta { dx: 5.0, dy: -3.0 }]);

        out.clear();
        translate_window_event(
            WindowRole::Main,
            &WindowEvent::Focused(false),
            None,
            &mut lc,
            &mut mods,
            &mut out,
        );
        assert!(!mods.ctrl && !mods.lctrl);
        assert!(!lc.is_relative_mouse_mode());
        translate_device_event(
            &DeviceEvent::MouseMotion { delta: (5.0, -3.0) },
            &lc,
            &mut out,
        );
        assert_eq!(out, vec![AppEvent::FocusChanged(false)]);
    }

    #[test]
    fn suspend_before_drop_runs_callback_strictly_before_window_drop() {
        struct WindowDropProbe {
            log: Rc<RefCell<Vec<&'static str>>>,
        }
        impl Drop for WindowDropProbe {
            fn drop(&mut self) {
                self.log.borrow_mut().push("window_dropped");
            }
        }

        let log = Rc::new(RefCell::new(Vec::new()));
        let mut slot = Some(WindowDropProbe {
            log: Rc::clone(&log),
        });
        suspend_before_drop(&mut slot, |live| {
            assert!(
                live.is_some(),
                "window must still be live during on_suspended"
            );
            log.borrow_mut().push("on_suspended");
        });
        assert!(slot.is_none());
        assert_eq!(*log.borrow(), vec!["on_suspended", "window_dropped"]);
    }

    #[test]
    fn focus_restores_minimized_window_without_resize() {
        // Restoring a minimized window via Focused(true) without Resized must emit
        // AppEvent::Restored and transition back to Active with the retained scene size.
        let mut lc = LifecycleMachine::new();
        lc.on_resumed(1280, 720, 1.0);
        let mut mods = Modifiers::default();
        let mut out = Vec::new();
        translate_window_event(
            WindowRole::Main,
            &WindowEvent::Resized(PhysicalSize::new(0, 0)),
            None,
            &mut lc,
            &mut mods,
            &mut out,
        );
        assert_eq!(lc.state(), AppLifecycleState::Minimized);
        assert_eq!(out, vec![AppEvent::Minimized]);

        out.clear();
        translate_window_event(
            WindowRole::Main,
            &WindowEvent::Focused(true),
            None,
            &mut lc,
            &mut mods,
            &mut out,
        );
        assert_eq!(lc.state(), AppLifecycleState::Active);
        assert_eq!(lc.drawable_size(), (1280, 720));
        assert_eq!(out, vec![AppEvent::Restored, AppEvent::FocusChanged(true)]);
    }

    #[test]
    fn run_headless_has_no_display_handle_and_preserves_lifecycle_order() {
        struct HeadlessProbe {
            events: Vec<&'static str>,
        }
        impl AppDelegate for HeadlessProbe {
            fn on_resumed(&mut self, ctx: &mut AppContext) {
                assert!(ctx.main_window().is_none());
                assert!(ctx.display_handle().is_none());
                self.events.push("resumed");
            }
            fn on_update(&mut self, ctx: &mut AppContext, _dt_secs: f64) -> StepAction {
                assert!(ctx.display_handle().is_none());
                self.events.push("update");
                StepAction::Exit(0)
            }
            fn on_suspended(&mut self, ctx: &mut AppContext) {
                assert!(ctx.display_handle().is_none());
                self.events.push("suspended");
            }
        }

        let mut probe = HeadlessProbe { events: Vec::new() };
        let code = run_headless(&AppConfig::default(), &mut probe).expect("headless run");
        assert_eq!(code, 0);
        assert_eq!(probe.events, vec!["resumed", "update", "suspended"]);
    }

    #[test]
    fn owned_display_handle_satisfies_wgpu_display_handle_contract() {
        fn assert_wgpu_display<T>()
        where
            T: openkor_render::wgpu::rwh::HasDisplayHandle + fmt::Debug + Send + Sync + 'static,
        {
            let _ctor: fn(T) -> openkor_render::wgpu::InstanceDescriptor =
                |d| openkor_render::wgpu::InstanceDescriptor::new_with_display_handle(Box::new(d));
        }

        assert_wgpu_display::<OwnedDisplayHandle>();
    }

    #[test]
    fn minimized_control_flow_throttles_and_notify_exit_runs_once() {
        let now = Instant::now();
        assert!(matches!(
            control_flow_for_lifecycle(true, now),
            ControlFlow::Poll
        ));
        match control_flow_for_lifecycle(false, now) {
            ControlFlow::WaitUntil(deadline) => {
                assert!(deadline > now && deadline <= now + Duration::from_millis(20));
            }
            other => panic!("expected WaitUntil while minimized, got {other:?}"),
        }

        struct ExitCounter(usize);
        impl AppDelegate for ExitCounter {
            fn on_exit(&mut self, _ctx: &mut AppContext) {
                self.0 += 1;
            }
            fn on_update(&mut self, _ctx: &mut AppContext, _dt_secs: f64) -> StepAction {
                StepAction::Continue
            }
        }
        let mut runner = DelegateAppRunner {
            config: AppConfig::default(),
            delegate: ExitCounter(0),
            ctx: AppContext::new(),
            modifiers: Modifiers::default(),
            last_step: now,
            exit_code: 0,
            exiting: false,
            exit_notified: false,
        };
        runner.notify_exit_once();
        runner.notify_exit_once();
        assert_eq!(runner.delegate.0, 1);
    }
}
