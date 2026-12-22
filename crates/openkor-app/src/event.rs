//! Platform-independent input and windowing event types for `openkor-app`.

use winit::event::Modifiers as WinitModifiers;
use winit::keyboard::ModifiersKeyState;

/// Canonical platform-independent physical key identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum KeyCode {
    #[default]
    Unknown = 0,

    // Letters
    A = 1,
    B = 2,
    C = 3,
    D = 4,
    E = 5,
    F = 6,
    G = 7,
    H = 8,
    I = 9,
    J = 10,
    K = 11,
    L = 12,
    M = 13,
    N = 14,
    O = 15,
    P = 16,
    Q = 17,
    R = 18,
    S = 19,
    T = 20,
    U = 21,
    V = 22,
    W = 23,
    X = 24,
    Y = 25,
    Z = 26,

    // Top-row digits
    Digit0 = 30,
    Digit1 = 31,
    Digit2 = 32,
    Digit3 = 33,
    Digit4 = 34,
    Digit5 = 35,
    Digit6 = 36,
    Digit7 = 37,
    Digit8 = 38,
    Digit9 = 39,

    // Function keys
    F1 = 41,
    F2 = 42,
    F3 = 43,
    F4 = 44,
    F5 = 45,
    F6 = 46,
    F7 = 47,
    F8 = 48,
    F9 = 49,
    F10 = 50,
    F11 = 51,
    F12 = 52,
    F13 = 53,
    F14 = 54,
    F15 = 55,
    F16 = 56,
    F17 = 57,
    F18 = 58,
    F19 = 59,
    F20 = 60,
    F21 = 61,
    F22 = 62,
    F23 = 63,
    F24 = 64,

    // Numpad
    Numpad0 = 70,
    Numpad1 = 71,
    Numpad2 = 72,
    Numpad3 = 73,
    Numpad4 = 74,
    Numpad5 = 75,
    Numpad6 = 76,
    Numpad7 = 77,
    Numpad8 = 78,
    Numpad9 = 79,
    NumpadAdd = 80,
    NumpadSubtract = 81,
    NumpadMultiply = 82,
    NumpadDivide = 83,
    NumpadDecimal = 84,
    NumpadComma = 85,
    NumpadEqual = 86,
    NumpadEnter = 87,

    // Control & navigation
    Enter = 90,
    Escape = 91,
    Backspace = 92,
    Tab = 93,
    Space = 94,
    ArrowUp = 95,
    ArrowDown = 96,
    ArrowLeft = 97,
    ArrowRight = 98,
    Insert = 99,
    Delete = 100,
    Home = 101,
    End = 102,
    PageUp = 103,
    PageDown = 104,
    PrintScreen = 105,
    Pause = 106,
    ScrollLock = 107,
    CapsLock = 108,
    NumLock = 109,

    // Modifiers & menu
    LShift = 110,
    RShift = 111,
    LCtrl = 112,
    RCtrl = 113,
    LAlt = 114,
    RAlt = 115,
    LSuper = 116,
    RSuper = 117,
    Menu = 118,

    // OEM punctuation
    Minus = 120,
    Equal = 121,
    BracketLeft = 122,
    BracketRight = 123,
    Backslash = 124,
    Semicolon = 125,
    Quote = 126,
    Comma = 127,
    Period = 128,
    Slash = 129,
    Grave = 130,
}

/// Active keyboard modifier state tracked from both `ModifiersChanged` and key presses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Modifiers {
    pub shift: bool,
    pub ctrl: bool,
    pub alt: bool,
    pub super_key: bool,
    pub lshift: bool,
    pub rshift: bool,
    pub lctrl: bool,
    pub rctrl: bool,
    pub lalt: bool,
    pub ralt: bool,
    pub lsuper: bool,
    pub rsuper: bool,
    pub alt_graph: bool,
}

impl Modifiers {
    /// Returns `true` when Windows `AltGr` (`LCTRL + RALT`, without `RCTRL`/`LALT`) or
    /// X11/Wayland `AltGraph` is active.
    #[inline]
    #[must_use]
    pub const fn is_alt_gr(self) -> bool {
        self.alt_graph || (self.lctrl && self.ralt && !self.rctrl && !self.lalt)
    }

    /// Returns `true` when non-AltGr shortcut modifiers (`Ctrl`, `Alt`, `Super`) are held.
    #[inline]
    #[must_use]
    pub const fn blocks_text_char(self) -> bool {
        !self.is_alt_gr() && (self.ctrl || self.alt || self.super_key)
    }

    /// Updates aggregate and known side-specific flags from a `winit` `ModifiersChanged` event.
    pub fn apply_winit_modifiers(&mut self, mods: WinitModifiers) {
        let state = mods.state();
        self.shift = state.shift_key();
        self.ctrl = state.control_key();
        self.alt = state.alt_key();
        self.super_key = state.super_key();

        if !self.shift {
            self.lshift = false;
            self.rshift = false;
        } else {
            if mods.lshift_state() == ModifiersKeyState::Pressed {
                self.lshift = true;
            }
            if mods.rshift_state() == ModifiersKeyState::Pressed {
                self.rshift = true;
            }
        }
        if !self.ctrl {
            self.lctrl = false;
            self.rctrl = false;
        } else {
            if mods.lcontrol_state() == ModifiersKeyState::Pressed {
                self.lctrl = true;
            }
            if mods.rcontrol_state() == ModifiersKeyState::Pressed {
                self.rctrl = true;
            }
        }
        if !self.alt {
            self.lalt = false;
            self.ralt = false;
        } else {
            if mods.lalt_state() == ModifiersKeyState::Pressed {
                self.lalt = true;
            }
            if mods.ralt_state() == ModifiersKeyState::Pressed {
                self.ralt = true;
            }
        }
        if !self.super_key {
            self.lsuper = false;
            self.rsuper = false;
        } else {
            if mods.lsuper_state() == ModifiersKeyState::Pressed {
                self.lsuper = true;
            }
            if mods.rsuper_state() == ModifiersKeyState::Pressed {
                self.rsuper = true;
            }
        }
    }

    /// Updates side-specific flags symmetrically from physical key press/release events
    /// (handles Wayland compositors where `Modifiers::l*_state()` reports `Unknown`).
    pub fn apply_key_edge(&mut self, code: KeyCode, is_alt_graph_named: bool, pressed: bool) {
        if is_alt_graph_named {
            self.alt_graph = pressed;
        }
        match code {
            KeyCode::LShift => {
                self.lshift = pressed;
                self.shift = self.lshift || self.rshift;
            }
            KeyCode::RShift => {
                self.rshift = pressed;
                self.shift = self.lshift || self.rshift;
            }
            KeyCode::LCtrl => {
                self.lctrl = pressed;
                self.ctrl = self.lctrl || self.rctrl;
            }
            KeyCode::RCtrl => {
                self.rctrl = pressed;
                self.ctrl = self.lctrl || self.rctrl;
            }
            KeyCode::LAlt => {
                self.lalt = pressed;
                self.alt = self.lalt || self.ralt;
            }
            KeyCode::RAlt => {
                self.ralt = pressed;
                if !pressed {
                    self.alt_graph = false;
                }
                self.alt = self.lalt || self.ralt;
            }
            KeyCode::LSuper => {
                self.lsuper = pressed;
                self.super_key = self.lsuper || self.rsuper;
            }
            KeyCode::RSuper => {
                self.rsuper = pressed;
                self.super_key = self.lsuper || self.rsuper;
            }
            _ => {}
        }
    }

    /// Clears all modifier flags (used on focus loss).
    #[inline]
    pub fn clear(&mut self) {
        *self = Self::default();
    }
}

/// Mouse button identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum MouseButton {
    Left = 1,
    Right = 2,
    Middle = 3,
}

/// Multi-touch pointer lifecycle phase (Android / touchscreen).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AppTouchPhase {
    Started,
    Moved,
    Ended,
    Cancelled,
}

/// Physical-pixel touch pointer event delivered via `AppDelegate::on_touch`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TouchEvent {
    pub id: u64,
    pub phase: AppTouchPhase,
    pub x: f32,
    pub y: f32,
}

/// Distinguishes main gameplay window events from startup splash window events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WindowRole {
    Main,
    Splash,
}

/// Typed application event emitted by `openkor-app` (all positions and sizes are physical pixels).
#[derive(Debug, Clone, PartialEq)]
pub enum AppEvent {
    QuitRequested,
    Resized {
        width: u32,
        height: u32,
    },
    Minimized,
    Restored,
    FocusChanged(bool),
    Key {
        code: KeyCode,
        vk: u32,
        cp1251_char: u8,
        modifiers: Modifiers,
        pressed: bool,
        repeat: bool,
    },
    TextInput(String),
    MouseMove {
        x: f32,
        y: f32,
    },
    MouseDelta {
        dx: f32,
        dy: f32,
    },
    MouseButton {
        button: MouseButton,
        x: f32,
        y: f32,
        pressed: bool,
    },
    MouseWheel {
        delta_y: f32,
    },
    /// Smooth two-finger trackpad pan/scroll (`MouseScrollDelta::PixelDelta`, macOS/Wayland/precision touchpads).
    TrackpadPan {
        dx: f32,
        dy: f32,
    },
    /// Trackpad two-finger pinch gesture (`> 0` spreading fingers -> zoom in; macOS/Wayland).
    PinchGesture {
        delta: f32,
    },
    /// Trackpad smart-zoom double-tap gesture (macOS).
    DoubleTapGesture,
}

/// Return control signal from a single frame update step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepAction {
    Continue,
    Exit(i32),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modifiers_key_edges_release_symmetrically_and_clear_alt_graph() {
        let mut m = Modifiers::default();
        m.apply_key_edge(KeyCode::LShift, false, true);
        m.apply_key_edge(KeyCode::RShift, false, true);
        assert!(m.shift);
        m.apply_key_edge(KeyCode::LShift, false, false);
        assert!(m.shift, "RShift still held");
        m.apply_key_edge(KeyCode::RShift, false, false);
        assert!(!m.shift);

        m.apply_key_edge(KeyCode::LSuper, false, true);
        assert!(m.super_key && m.blocks_text_char());
        m.apply_key_edge(KeyCode::LSuper, false, false);
        assert!(!m.super_key && !m.blocks_text_char());

        // AltGraph pressed via RAlt, then released under changed logical key (is_alt_graph_named=false)
        m.apply_key_edge(KeyCode::RAlt, true, true);
        assert!(m.is_alt_gr() && !m.blocks_text_char());
        m.apply_key_edge(KeyCode::RAlt, false, false);
        assert!(!m.alt_graph && !m.alt && !m.is_alt_gr());
    }
}
