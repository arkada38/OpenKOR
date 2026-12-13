//! Deterministic application & surface lifecycle state machine (`Suspended`/`Resumed`/minimize/splash).

use crate::event::{AppEvent, WindowRole};

/// Coarse lifecycle state of the application shell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AppLifecycleState {
    #[default]
    Uninitialized,
    Active,
    Minimized,
    Suspended,
    Exiting,
}

/// Pure, OS-independent lifecycle and input-policy state machine.
///
/// Tracks Android/desktop `Suspended`/`Resumed` transitions, minimized `0x0` drawable vs
/// retained non-zero `scene_size`, splash-to-main reveal, focus-loss relative-mouse release,
/// cursor visibility arbitration, cached cursor position, and monotonic `surface_epoch`.
#[derive(Debug, Clone)]
pub struct LifecycleMachine {
    state: AppLifecycleState,
    drawable_size: (u32, u32),
    scene_size: (u32, u32),
    scale_factor: f64,
    surface_attached: bool,
    surface_epoch: u64,
    main_revealed: bool,
    splash_visible: bool,
    focused: bool,
    game_cursor_hidden: bool,
    overlay_capturing_mouse: bool,
    relative_mouse_mode: bool,
    text_input_active: bool,
    last_cursor_pos: (f32, f32),
}

impl Default for LifecycleMachine {
    fn default() -> Self {
        Self {
            state: AppLifecycleState::Uninitialized,
            drawable_size: (0, 0),
            scene_size: (800, 600),
            scale_factor: 1.0,
            surface_attached: false,
            surface_epoch: 0,
            main_revealed: false,
            splash_visible: false,
            focused: true,
            game_cursor_hidden: false,
            overlay_capturing_mouse: false,
            relative_mouse_mode: false,
            text_input_active: false,
            last_cursor_pos: (0.0, 0.0),
        }
    }
}

impl LifecycleMachine {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn state(&self) -> AppLifecycleState {
        self.state
    }

    /// Physical swapchain drawable size (`(0, 0)` while minimized or suspended).
    #[must_use]
    pub const fn drawable_size(&self) -> (u32, u32) {
        self.drawable_size
    }

    /// Last non-zero physical scene render-target size (preserved while minimized).
    #[must_use]
    pub const fn scene_size(&self) -> (u32, u32) {
        self.scene_size
    }

    #[must_use]
    pub const fn scale_factor(&self) -> f64 {
        self.scale_factor
    }

    #[must_use]
    pub const fn is_surface_attached(&self) -> bool {
        self.surface_attached
    }

    #[must_use]
    pub const fn surface_epoch(&self) -> u64 {
        self.surface_epoch
    }

    #[must_use]
    pub const fn is_main_revealed(&self) -> bool {
        self.main_revealed
    }

    #[must_use]
    pub const fn is_splash_visible(&self) -> bool {
        self.splash_visible
    }

    #[must_use]
    pub const fn is_focused(&self) -> bool {
        self.focused
    }

    #[must_use]
    pub const fn is_overlay_capturing_mouse(&self) -> bool {
        self.overlay_capturing_mouse
    }

    #[must_use]
    pub const fn is_relative_mouse_mode(&self) -> bool {
        self.relative_mouse_mode
    }

    #[must_use]
    pub const fn is_text_input_active(&self) -> bool {
        self.text_input_active
    }

    #[must_use]
    pub const fn last_cursor_pos(&self) -> (f32, f32) {
        self.last_cursor_pos
    }

    /// Effective OS cursor visibility: always visible when overlay captures mouse, otherwise
    /// hidden if either the game hid the cursor or relative Free Cam mouse mode is active.
    #[must_use]
    pub const fn should_cursor_be_visible(&self) -> bool {
        self.overlay_capturing_mouse || (!self.game_cursor_hidden && !self.relative_mouse_mode)
    }

    /// Returns `true` when presentation should proceed (active, non-zero drawable, attached surface).
    #[must_use]
    pub const fn can_present(&self) -> bool {
        matches!(self.state, AppLifecycleState::Active)
            && self.surface_attached
            && self.drawable_size.0 > 0
            && self.drawable_size.1 > 0
    }

    /// Enters `Active` state after creating or recreating a surface (Android `Resumed` / desktop init).
    pub fn on_resumed(&mut self, width: u32, height: u32, scale_factor: f64) {
        self.surface_attached = true;
        self.surface_epoch = self.surface_epoch.wrapping_add(1);
        self.scale_factor = if scale_factor > 0.0 {
            scale_factor
        } else {
            1.0
        };
        if width > 0 && height > 0 {
            self.drawable_size = (width, height);
            self.scene_size = (width, height);
            self.state = AppLifecycleState::Active;
        } else {
            self.drawable_size = (0, 0);
            self.state = AppLifecycleState::Minimized;
        }
    }

    /// Enters `Suspended` state (Android `Suspended` / GPU restart teardown).
    ///
    /// Detaches surface tracking, advances `surface_epoch`, clears relative mouse mode, and
    /// zeroes `drawable_size` while keeping `scene_size` valid.
    pub fn on_suspended(&mut self) {
        if self.surface_attached {
            self.surface_attached = false;
            self.surface_epoch = self.surface_epoch.wrapping_add(1);
        }
        self.drawable_size = (0, 0);
        self.relative_mouse_mode = false;
        self.state = AppLifecycleState::Suspended;
    }

    /// Marks shutdown/exit requested.
    pub fn on_exit(&mut self) {
        self.relative_mouse_mode = false;
        self.state = AppLifecycleState::Exiting;
    }

    /// Processes a resize event for `role`. Splash events are ignored.
    ///
    /// A `0x0` resize (Windows minimize) sets `drawable_size = (0, 0)` and transitions to
    /// `Minimized` while retaining the last non-zero `scene_size`.
    pub fn on_resize(&mut self, role: WindowRole, width: u32, height: u32) -> Option<AppEvent> {
        if role == WindowRole::Splash {
            return None;
        }
        if matches!(
            self.state,
            AppLifecycleState::Suspended | AppLifecycleState::Exiting
        ) {
            return None;
        }
        if width == 0 || height == 0 {
            self.drawable_size = (0, 0);
            self.relative_mouse_mode = false;
            self.state = AppLifecycleState::Minimized;
            return Some(AppEvent::Minimized);
        }
        self.drawable_size = (width, height);
        self.scene_size = (width, height);
        self.state = AppLifecycleState::Active;
        Some(AppEvent::Resized { width, height })
    }

    /// Handles explicit OS minimize notifications (macOS/X11/Wayland where `Resized(0, 0)` may
    /// not be sent).
    pub fn on_minimized(&mut self, role: WindowRole) -> Option<AppEvent> {
        if role == WindowRole::Splash {
            return None;
        }
        self.drawable_size = (0, 0);
        self.relative_mouse_mode = false;
        if self.state != AppLifecycleState::Suspended && self.state != AppLifecycleState::Exiting {
            self.state = AppLifecycleState::Minimized;
        }
        Some(AppEvent::Minimized)
    }

    /// Handles explicit restore notification with current physical dimensions.
    pub fn on_restored(&mut self, role: WindowRole, width: u32, height: u32) -> Option<AppEvent> {
        if role == WindowRole::Splash {
            return None;
        }
        if width > 0 && height > 0 {
            self.drawable_size = (width, height);
            self.scene_size = (width, height);
        }
        if self.state == AppLifecycleState::Minimized {
            self.state = AppLifecycleState::Active;
        }
        Some(AppEvent::Restored)
    }

    /// Handles window focus changes. Splash focus events are ignored; losing main focus clears
    /// relative mouse mode so the cursor is never trapped in the background.
    pub fn on_focus_changed(&mut self, role: WindowRole, focused: bool) -> Option<AppEvent> {
        if role == WindowRole::Splash {
            return None;
        }
        self.focused = focused;
        if !focused {
            self.relative_mouse_mode = false;
        }
        Some(AppEvent::FocusChanged(focused))
    }

    /// Filters window close requests: closing the splash window never exits the game.
    pub fn on_close_requested(&mut self, role: WindowRole) -> Option<AppEvent> {
        if role == WindowRole::Splash {
            self.splash_visible = false;
            return None;
        }
        Some(AppEvent::QuitRequested)
    }

    /// Records physical cursor movement on the main window; ignores splash motion.
    pub fn on_cursor_moved(&mut self, role: WindowRole, x: f32, y: f32) -> Option<AppEvent> {
        if role == WindowRole::Splash {
            return None;
        }
        self.last_cursor_pos = (x, y);
        Some(AppEvent::MouseMove { x, y })
    }

    /// Emits a relative mouse delta only when relative mode is active and the main window is focused.
    #[must_use]
    pub fn on_raw_mouse_delta(&self, dx: f32, dy: f32) -> Option<AppEvent> {
        if self.relative_mouse_mode && self.focused {
            Some(AppEvent::MouseDelta { dx, dy })
        } else {
            None
        }
    }

    pub fn set_scale_factor(&mut self, scale_factor: f64) {
        if scale_factor > 0.0 {
            self.scale_factor = scale_factor;
        }
    }

    pub fn set_splash_visible(&mut self, visible: bool) {
        self.splash_visible = visible;
    }

    pub fn reveal_main_window(&mut self) {
        self.splash_visible = false;
        self.main_revealed = true;
    }

    pub fn hide_main_window(&mut self) {
        self.main_revealed = false;
    }

    pub fn set_game_cursor_hidden(&mut self, hidden: bool) {
        self.game_cursor_hidden = hidden;
    }

    pub fn set_overlay_capturing_mouse(&mut self, capturing: bool) {
        self.overlay_capturing_mouse = capturing;
    }

    pub fn set_relative_mouse_mode(&mut self, enabled: bool) {
        self.relative_mouse_mode = enabled && self.focused;
    }

    pub fn set_text_input_active(&mut self, active: bool) {
        self.text_input_active = active;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifecycle_handles_splash_minimize_focus_suspend_and_resume() {
        let mut lc = LifecycleMachine::new();
        lc.set_splash_visible(true);
        lc.on_resumed(1920, 1080, 1.5);
        assert_eq!(lc.state(), AppLifecycleState::Active);
        assert_eq!(lc.drawable_size(), (1920, 1080));
        assert_eq!(lc.scene_size(), (1920, 1080));
        assert_eq!(lc.surface_epoch(), 1);
        assert!(lc.can_present());

        // Splash events must never affect main window state or emit QuitRequested
        assert_eq!(lc.on_resize(WindowRole::Splash, 400, 300), None);
        assert_eq!(lc.on_focus_changed(WindowRole::Splash, false), None);
        assert_eq!(lc.on_cursor_moved(WindowRole::Splash, 10.0, 20.0), None);
        assert_eq!(lc.on_close_requested(WindowRole::Splash), None);
        assert!(!lc.is_splash_visible());
        assert_eq!(lc.scene_size(), (1920, 1080));

        // Reveal main window
        lc.reveal_main_window();
        assert!(lc.is_main_revealed());

        // Minimize via (0, 0) pauses present, clears relative mouse mode, and preserves scene_size
        lc.set_relative_mouse_mode(true);
        assert!(lc.is_relative_mouse_mode());
        assert_eq!(
            lc.on_resize(WindowRole::Main, 0, 0),
            Some(AppEvent::Minimized)
        );
        assert_eq!(lc.state(), AppLifecycleState::Minimized);
        assert!(!lc.is_relative_mouse_mode());
        assert_eq!(lc.drawable_size(), (0, 0));
        assert_eq!(lc.scene_size(), (1920, 1080));
        assert!(!lc.can_present());

        // Restore -> active again
        assert_eq!(
            lc.on_restored(WindowRole::Main, 1920, 1080),
            Some(AppEvent::Restored)
        );
        assert!(lc.can_present());

        // Relative mouse mode + focus loss release
        lc.set_relative_mouse_mode(true);
        assert!(lc.is_relative_mouse_mode());
        assert!(!lc.should_cursor_be_visible());
        assert_eq!(
            lc.on_raw_mouse_delta(3.0, -2.0),
            Some(AppEvent::MouseDelta { dx: 3.0, dy: -2.0 })
        );
        assert_eq!(
            lc.on_focus_changed(WindowRole::Main, false),
            Some(AppEvent::FocusChanged(false))
        );
        assert!(!lc.is_relative_mouse_mode());
        assert_eq!(lc.on_raw_mouse_delta(3.0, -2.0), None);

        // Overlay mouse capture overrides hidden game cursor
        lc.set_game_cursor_hidden(true);
        assert!(!lc.should_cursor_be_visible());
        lc.set_overlay_capturing_mouse(true);
        assert!(lc.should_cursor_be_visible());
        lc.set_overlay_capturing_mouse(false);
        assert!(!lc.should_cursor_be_visible());

        // Android Suspended -> late stale resize must be ignored -> Resumed advances surface_epoch
        lc.on_suspended();
        assert_eq!(lc.state(), AppLifecycleState::Suspended);
        assert!(!lc.is_surface_attached());
        assert_eq!(lc.surface_epoch(), 2);
        assert_eq!(lc.scene_size(), (1920, 1080));
        assert_eq!(lc.on_resize(WindowRole::Main, 640, 480), None);
        assert_eq!(lc.drawable_size(), (0, 0));
        assert_eq!(lc.scene_size(), (1920, 1080));
        lc.on_resumed(1280, 720, 2.0);
        assert_eq!(lc.state(), AppLifecycleState::Active);
        assert!(lc.is_surface_attached());
        assert_eq!(lc.surface_epoch(), 3);
        assert_eq!(lc.drawable_size(), (1280, 720));
        assert_eq!(lc.scene_size(), (1280, 720));
    }
}
