//! Keyboard, Win32 `VK_*`, strict CP1251 `WM_CHAR`, and `dev_menu` key translation.

use openkor_formats::cp1251::CP1251_TO_UTF16;
use winit::keyboard::{Key, KeyCode as WinitKeyCode, NamedKey, PhysicalKey};

use crate::event::{KeyCode, Modifiers};

// Win32 Virtual-Key constants matching `platform_sdl.cpp` and retail HT2 key tables.
pub const VK_BACK: u32 = 0x08;
pub const VK_TAB: u32 = 0x09;
pub const VK_RETURN: u32 = 0x0D;
pub const VK_SHIFT: u32 = 0x10;
pub const VK_CONTROL: u32 = 0x11;
pub const VK_MENU: u32 = 0x12;
pub const VK_PAUSE: u32 = 0x13;
pub const VK_CAPITAL: u32 = 0x14;
pub const VK_ESCAPE: u32 = 0x1B;
pub const VK_SPACE: u32 = 0x20;
pub const VK_PRIOR: u32 = 0x21;
pub const VK_NEXT: u32 = 0x22;
pub const VK_END: u32 = 0x23;
pub const VK_HOME: u32 = 0x24;
pub const VK_LEFT: u32 = 0x25;
pub const VK_UP: u32 = 0x26;
pub const VK_RIGHT: u32 = 0x27;
pub const VK_DOWN: u32 = 0x28;
pub const VK_SNAPSHOT: u32 = 0x2C;
pub const VK_INSERT: u32 = 0x2D;
pub const VK_DELETE: u32 = 0x2E;
pub const VK_LWIN: u32 = 0x5B;
pub const VK_RWIN: u32 = 0x5C;
pub const VK_APPS: u32 = 0x5D;
pub const VK_NUMPAD0: u32 = 0x60;
pub const VK_NUMPAD1: u32 = 0x61;
pub const VK_NUMPAD2: u32 = 0x62;
pub const VK_NUMPAD3: u32 = 0x63;
pub const VK_NUMPAD4: u32 = 0x64;
pub const VK_NUMPAD5: u32 = 0x65;
pub const VK_NUMPAD6: u32 = 0x66;
pub const VK_NUMPAD7: u32 = 0x67;
pub const VK_NUMPAD8: u32 = 0x68;
pub const VK_NUMPAD9: u32 = 0x69;
pub const VK_MULTIPLY: u32 = 0x6A;
pub const VK_ADD: u32 = 0x6B;
pub const VK_SEPARATOR: u32 = 0x6C;
pub const VK_SUBTRACT: u32 = 0x6D;
pub const VK_DECIMAL: u32 = 0x6E;
pub const VK_DIVIDE: u32 = 0x6F;
pub const VK_F1: u32 = 0x70;
pub const VK_F13: u32 = 0x7C;
pub const VK_NUMLOCK: u32 = 0x90;
pub const VK_SCROLL: u32 = 0x91;
pub const VK_OEM_1: u32 = 0xBA;
pub const VK_OEM_PLUS: u32 = 0xBB;
pub const VK_OEM_COMMA: u32 = 0xBC;
pub const VK_OEM_MINUS: u32 = 0xBD;
pub const VK_OEM_PERIOD: u32 = 0xBE;
pub const VK_OEM_2: u32 = 0xBF;
pub const VK_OEM_3: u32 = 0xC0;
pub const VK_OEM_4: u32 = 0xDB;
pub const VK_OEM_5: u32 = 0xDC;
pub const VK_OEM_6: u32 = 0xDD;
pub const VK_OEM_7: u32 = 0xDE;

/// Maps a `winit` `PhysicalKey` to our canonical platform-independent [`KeyCode`].
#[must_use]
pub const fn winit_physical_to_keycode(pk: PhysicalKey) -> KeyCode {
    let PhysicalKey::Code(code) = pk else {
        return KeyCode::Unknown;
    };
    match code {
        WinitKeyCode::KeyA => KeyCode::A,
        WinitKeyCode::KeyB => KeyCode::B,
        WinitKeyCode::KeyC => KeyCode::C,
        WinitKeyCode::KeyD => KeyCode::D,
        WinitKeyCode::KeyE => KeyCode::E,
        WinitKeyCode::KeyF => KeyCode::F,
        WinitKeyCode::KeyG => KeyCode::G,
        WinitKeyCode::KeyH => KeyCode::H,
        WinitKeyCode::KeyI => KeyCode::I,
        WinitKeyCode::KeyJ => KeyCode::J,
        WinitKeyCode::KeyK => KeyCode::K,
        WinitKeyCode::KeyL => KeyCode::L,
        WinitKeyCode::KeyM => KeyCode::M,
        WinitKeyCode::KeyN => KeyCode::N,
        WinitKeyCode::KeyO => KeyCode::O,
        WinitKeyCode::KeyP => KeyCode::P,
        WinitKeyCode::KeyQ => KeyCode::Q,
        WinitKeyCode::KeyR => KeyCode::R,
        WinitKeyCode::KeyS => KeyCode::S,
        WinitKeyCode::KeyT => KeyCode::T,
        WinitKeyCode::KeyU => KeyCode::U,
        WinitKeyCode::KeyV => KeyCode::V,
        WinitKeyCode::KeyW => KeyCode::W,
        WinitKeyCode::KeyX => KeyCode::X,
        WinitKeyCode::KeyY => KeyCode::Y,
        WinitKeyCode::KeyZ => KeyCode::Z,

        WinitKeyCode::Digit0 => KeyCode::Digit0,
        WinitKeyCode::Digit1 => KeyCode::Digit1,
        WinitKeyCode::Digit2 => KeyCode::Digit2,
        WinitKeyCode::Digit3 => KeyCode::Digit3,
        WinitKeyCode::Digit4 => KeyCode::Digit4,
        WinitKeyCode::Digit5 => KeyCode::Digit5,
        WinitKeyCode::Digit6 => KeyCode::Digit6,
        WinitKeyCode::Digit7 => KeyCode::Digit7,
        WinitKeyCode::Digit8 => KeyCode::Digit8,
        WinitKeyCode::Digit9 => KeyCode::Digit9,

        WinitKeyCode::F1 => KeyCode::F1,
        WinitKeyCode::F2 => KeyCode::F2,
        WinitKeyCode::F3 => KeyCode::F3,
        WinitKeyCode::F4 => KeyCode::F4,
        WinitKeyCode::F5 => KeyCode::F5,
        WinitKeyCode::F6 => KeyCode::F6,
        WinitKeyCode::F7 => KeyCode::F7,
        WinitKeyCode::F8 => KeyCode::F8,
        WinitKeyCode::F9 => KeyCode::F9,
        WinitKeyCode::F10 => KeyCode::F10,
        WinitKeyCode::F11 => KeyCode::F11,
        WinitKeyCode::F12 => KeyCode::F12,
        WinitKeyCode::F13 => KeyCode::F13,
        WinitKeyCode::F14 => KeyCode::F14,
        WinitKeyCode::F15 => KeyCode::F15,
        WinitKeyCode::F16 => KeyCode::F16,
        WinitKeyCode::F17 => KeyCode::F17,
        WinitKeyCode::F18 => KeyCode::F18,
        WinitKeyCode::F19 => KeyCode::F19,
        WinitKeyCode::F20 => KeyCode::F20,
        WinitKeyCode::F21 => KeyCode::F21,
        WinitKeyCode::F22 => KeyCode::F22,
        WinitKeyCode::F23 => KeyCode::F23,
        WinitKeyCode::F24 => KeyCode::F24,

        WinitKeyCode::Numpad0 => KeyCode::Numpad0,
        WinitKeyCode::Numpad1 => KeyCode::Numpad1,
        WinitKeyCode::Numpad2 => KeyCode::Numpad2,
        WinitKeyCode::Numpad3 => KeyCode::Numpad3,
        WinitKeyCode::Numpad4 => KeyCode::Numpad4,
        WinitKeyCode::Numpad5 => KeyCode::Numpad5,
        WinitKeyCode::Numpad6 => KeyCode::Numpad6,
        WinitKeyCode::Numpad7 => KeyCode::Numpad7,
        WinitKeyCode::Numpad8 => KeyCode::Numpad8,
        WinitKeyCode::Numpad9 => KeyCode::Numpad9,
        WinitKeyCode::NumpadAdd => KeyCode::NumpadAdd,
        WinitKeyCode::NumpadSubtract => KeyCode::NumpadSubtract,
        WinitKeyCode::NumpadMultiply => KeyCode::NumpadMultiply,
        WinitKeyCode::NumpadDivide => KeyCode::NumpadDivide,
        WinitKeyCode::NumpadDecimal => KeyCode::NumpadDecimal,
        WinitKeyCode::NumpadComma => KeyCode::NumpadComma,
        WinitKeyCode::NumpadEqual => KeyCode::NumpadEqual,
        WinitKeyCode::NumpadEnter => KeyCode::NumpadEnter,

        WinitKeyCode::Enter => KeyCode::Enter,
        WinitKeyCode::Escape | WinitKeyCode::BrowserBack => KeyCode::Escape,
        WinitKeyCode::Backspace => KeyCode::Backspace,
        WinitKeyCode::Tab => KeyCode::Tab,
        WinitKeyCode::Space => KeyCode::Space,
        WinitKeyCode::ArrowUp => KeyCode::ArrowUp,
        WinitKeyCode::ArrowDown => KeyCode::ArrowDown,
        WinitKeyCode::ArrowLeft => KeyCode::ArrowLeft,
        WinitKeyCode::ArrowRight => KeyCode::ArrowRight,
        WinitKeyCode::Insert => KeyCode::Insert,
        WinitKeyCode::Delete => KeyCode::Delete,
        WinitKeyCode::Home => KeyCode::Home,
        WinitKeyCode::End => KeyCode::End,
        WinitKeyCode::PageUp => KeyCode::PageUp,
        WinitKeyCode::PageDown => KeyCode::PageDown,
        WinitKeyCode::PrintScreen => KeyCode::PrintScreen,
        WinitKeyCode::Pause => KeyCode::Pause,
        WinitKeyCode::ScrollLock => KeyCode::ScrollLock,
        WinitKeyCode::CapsLock => KeyCode::CapsLock,
        WinitKeyCode::NumLock => KeyCode::NumLock,

        WinitKeyCode::ShiftLeft => KeyCode::LShift,
        WinitKeyCode::ShiftRight => KeyCode::RShift,
        WinitKeyCode::ControlLeft => KeyCode::LCtrl,
        WinitKeyCode::ControlRight => KeyCode::RCtrl,
        WinitKeyCode::AltLeft => KeyCode::LAlt,
        WinitKeyCode::AltRight => KeyCode::RAlt,
        WinitKeyCode::SuperLeft => KeyCode::LSuper,
        WinitKeyCode::SuperRight => KeyCode::RSuper,
        WinitKeyCode::ContextMenu => KeyCode::Menu,

        WinitKeyCode::Minus => KeyCode::Minus,
        WinitKeyCode::Equal => KeyCode::Equal,
        WinitKeyCode::BracketLeft => KeyCode::BracketLeft,
        WinitKeyCode::BracketRight => KeyCode::BracketRight,
        WinitKeyCode::Backslash | WinitKeyCode::IntlBackslash => KeyCode::Backslash,
        WinitKeyCode::Semicolon => KeyCode::Semicolon,
        WinitKeyCode::Quote => KeyCode::Quote,
        WinitKeyCode::Comma => KeyCode::Comma,
        WinitKeyCode::Period => KeyCode::Period,
        WinitKeyCode::Slash => KeyCode::Slash,
        WinitKeyCode::Backquote => KeyCode::Grave,

        _ => KeyCode::Unknown,
    }
}

/// Maps a canonical physical [`KeyCode`] to its Win32 `VK_*` virtual key code.
#[must_use]
pub const fn keycode_to_vk(code: KeyCode) -> u32 {
    match code {
        KeyCode::A => b'A' as u32,
        KeyCode::B => b'B' as u32,
        KeyCode::C => b'C' as u32,
        KeyCode::D => b'D' as u32,
        KeyCode::E => b'E' as u32,
        KeyCode::F => b'F' as u32,
        KeyCode::G => b'G' as u32,
        KeyCode::H => b'H' as u32,
        KeyCode::I => b'I' as u32,
        KeyCode::J => b'J' as u32,
        KeyCode::K => b'K' as u32,
        KeyCode::L => b'L' as u32,
        KeyCode::M => b'M' as u32,
        KeyCode::N => b'N' as u32,
        KeyCode::O => b'O' as u32,
        KeyCode::P => b'P' as u32,
        KeyCode::Q => b'Q' as u32,
        KeyCode::R => b'R' as u32,
        KeyCode::S => b'S' as u32,
        KeyCode::T => b'T' as u32,
        KeyCode::U => b'U' as u32,
        KeyCode::V => b'V' as u32,
        KeyCode::W => b'W' as u32,
        KeyCode::X => b'X' as u32,
        KeyCode::Y => b'Y' as u32,
        KeyCode::Z => b'Z' as u32,

        KeyCode::Digit0 => b'0' as u32,
        KeyCode::Digit1 => b'1' as u32,
        KeyCode::Digit2 => b'2' as u32,
        KeyCode::Digit3 => b'3' as u32,
        KeyCode::Digit4 => b'4' as u32,
        KeyCode::Digit5 => b'5' as u32,
        KeyCode::Digit6 => b'6' as u32,
        KeyCode::Digit7 => b'7' as u32,
        KeyCode::Digit8 => b'8' as u32,
        KeyCode::Digit9 => b'9' as u32,

        KeyCode::F1 => VK_F1,
        KeyCode::F2 => VK_F1 + 1,
        KeyCode::F3 => VK_F1 + 2,
        KeyCode::F4 => VK_F1 + 3,
        KeyCode::F5 => VK_F1 + 4,
        KeyCode::F6 => VK_F1 + 5,
        KeyCode::F7 => VK_F1 + 6,
        KeyCode::F8 => VK_F1 + 7,
        KeyCode::F9 => VK_F1 + 8,
        KeyCode::F10 => VK_F1 + 9,
        KeyCode::F11 => VK_F1 + 10,
        KeyCode::F12 => VK_F1 + 11,
        KeyCode::F13 => VK_F13,
        KeyCode::F14 => VK_F13 + 1,
        KeyCode::F15 => VK_F13 + 2,
        KeyCode::F16 => VK_F13 + 3,
        KeyCode::F17 => VK_F13 + 4,
        KeyCode::F18 => VK_F13 + 5,
        KeyCode::F19 => VK_F13 + 6,
        KeyCode::F20 => VK_F13 + 7,
        KeyCode::F21 => VK_F13 + 8,
        KeyCode::F22 => VK_F13 + 9,
        KeyCode::F23 => VK_F13 + 10,
        KeyCode::F24 => VK_F13 + 11,

        KeyCode::Numpad0 => VK_NUMPAD0,
        KeyCode::Numpad1 => VK_NUMPAD1,
        KeyCode::Numpad2 => VK_NUMPAD2,
        KeyCode::Numpad3 => VK_NUMPAD3,
        KeyCode::Numpad4 => VK_NUMPAD4,
        KeyCode::Numpad5 => VK_NUMPAD5,
        KeyCode::Numpad6 => VK_NUMPAD6,
        KeyCode::Numpad7 => VK_NUMPAD7,
        KeyCode::Numpad8 => VK_NUMPAD8,
        KeyCode::Numpad9 => VK_NUMPAD9,
        KeyCode::NumpadAdd => VK_ADD,
        KeyCode::NumpadSubtract => VK_SUBTRACT,
        KeyCode::NumpadMultiply => VK_MULTIPLY,
        KeyCode::NumpadDivide => VK_DIVIDE,
        KeyCode::NumpadDecimal => VK_DECIMAL,
        KeyCode::NumpadComma => VK_SEPARATOR,
        KeyCode::NumpadEqual => VK_OEM_PLUS,
        KeyCode::NumpadEnter | KeyCode::Enter => VK_RETURN,

        KeyCode::Escape => VK_ESCAPE,
        KeyCode::Backspace => VK_BACK,
        KeyCode::Tab => VK_TAB,
        KeyCode::Space => VK_SPACE,
        KeyCode::ArrowUp => VK_UP,
        KeyCode::ArrowDown => VK_DOWN,
        KeyCode::ArrowLeft => VK_LEFT,
        KeyCode::ArrowRight => VK_RIGHT,
        KeyCode::Insert => VK_INSERT,
        KeyCode::Delete => VK_DELETE,
        KeyCode::Home => VK_HOME,
        KeyCode::End => VK_END,
        KeyCode::PageUp => VK_PRIOR,
        KeyCode::PageDown => VK_NEXT,
        KeyCode::PrintScreen => VK_SNAPSHOT,
        KeyCode::Pause => VK_PAUSE,
        KeyCode::ScrollLock => VK_SCROLL,
        KeyCode::CapsLock => VK_CAPITAL,
        KeyCode::NumLock => VK_NUMLOCK,

        KeyCode::LShift | KeyCode::RShift => VK_SHIFT,
        KeyCode::LCtrl | KeyCode::RCtrl => VK_CONTROL,
        KeyCode::LAlt | KeyCode::RAlt => VK_MENU,
        KeyCode::LSuper => VK_LWIN,
        KeyCode::RSuper => VK_RWIN,
        KeyCode::Menu => VK_APPS,

        KeyCode::Minus => VK_OEM_MINUS,
        KeyCode::Equal => VK_OEM_PLUS,
        KeyCode::BracketLeft => VK_OEM_4,
        KeyCode::BracketRight => VK_OEM_6,
        KeyCode::Backslash => VK_OEM_5,
        KeyCode::Semicolon => VK_OEM_1,
        KeyCode::Quote => VK_OEM_7,
        KeyCode::Comma => VK_OEM_COMMA,
        KeyCode::Period => VK_OEM_PERIOD,
        KeyCode::Slash => VK_OEM_2,
        KeyCode::Grave => VK_OEM_3,

        KeyCode::Unknown => 0,
    }
}

/// Resolves a `winit` logical + physical key pair to a Win32 `VK_*` virtual key code.
///
/// Matches `Platform_SdlKeyToVirtualKey`: physical numpad keys preserve `VK_NUMPAD*` /
/// numpad operators when NumLock is active (or fall through to `NamedKey::Arrow*` when NumLock
/// is off), and non-ASCII layouts (such as Russian Cyrillic) fall back to the physical key's
/// `VK_*` code so driving and menu hotkeys remain layout-independent.
#[must_use]
pub fn winit_key_to_vk(logical: &Key, physical: PhysicalKey) -> u32 {
    let code = winit_physical_to_keycode(physical);

    // Physical numpad keys distinguish NumLock-off navigation (`NamedKey`) from numpad digits/ops.
    if matches!(
        code,
        KeyCode::Numpad0
            | KeyCode::Numpad1
            | KeyCode::Numpad2
            | KeyCode::Numpad3
            | KeyCode::Numpad4
            | KeyCode::Numpad5
            | KeyCode::Numpad6
            | KeyCode::Numpad7
            | KeyCode::Numpad8
            | KeyCode::Numpad9
            | KeyCode::NumpadAdd
            | KeyCode::NumpadSubtract
            | KeyCode::NumpadMultiply
            | KeyCode::NumpadDivide
            | KeyCode::NumpadDecimal
            | KeyCode::NumpadComma
            | KeyCode::NumpadEqual
            | KeyCode::NumpadEnter
    ) {
        if let Key::Named(named) = logical {
            let nav_vk = named_key_to_vk(*named);
            if nav_vk != 0 {
                return nav_vk;
            }
        }
        return keycode_to_vk(code);
    }

    match logical {
        Key::Named(named) => {
            let vk = named_key_to_vk(*named);
            if vk != 0 {
                return vk;
            }
            keycode_to_vk(code)
        }
        Key::Character(s) => {
            if let Some(ch) = s.chars().next() {
                // Shift-invariant ASCII letters follow logical layout (e.g. AZERTY/QWERTZ).
                match ch {
                    'a'..='z' => return (ch as u8 - b'a' + b'A') as u32,
                    'A'..='Z' => return ch as u32,
                    _ => {}
                }
                // For known physical keys, digits/punctuation/Cyrillic resolve via physical scancode
                // so Shift+8 ('*') stays '8' and Shift+= ('+') stays VK_OEM_PLUS across press/release.
                if code != KeyCode::Unknown {
                    return keycode_to_vk(code);
                }
                let ascii_vk = match ch {
                    '0'..='9' => ch as u32,
                    '+' => VK_ADD,
                    '*' => VK_MULTIPLY,
                    '-' | '_' => VK_OEM_MINUS,
                    '=' => VK_OEM_PLUS,
                    '[' | '{' => VK_OEM_4,
                    ']' | '}' => VK_OEM_6,
                    '\\' | '|' => VK_OEM_5,
                    ';' | ':' => VK_OEM_1,
                    '\'' | '"' => VK_OEM_7,
                    ',' | '<' => VK_OEM_COMMA,
                    '.' | '>' => VK_OEM_PERIOD,
                    '/' | '?' => VK_OEM_2,
                    '`' | '~' => VK_OEM_3,
                    _ => 0,
                };
                if ascii_vk != 0 {
                    return ascii_vk;
                }
            }
            keycode_to_vk(code)
        }
        _ => keycode_to_vk(code),
    }
}

const fn named_key_to_vk(named: NamedKey) -> u32 {
    match named {
        NamedKey::Enter => VK_RETURN,
        NamedKey::Escape | NamedKey::BrowserBack | NamedKey::GoBack => VK_ESCAPE,
        NamedKey::Backspace => VK_BACK,
        NamedKey::Tab => VK_TAB,
        NamedKey::Space => VK_SPACE,
        NamedKey::ArrowUp => VK_UP,
        NamedKey::ArrowDown => VK_DOWN,
        NamedKey::ArrowLeft => VK_LEFT,
        NamedKey::ArrowRight => VK_RIGHT,
        NamedKey::Insert => VK_INSERT,
        NamedKey::Delete => VK_DELETE,
        NamedKey::Home => VK_HOME,
        NamedKey::End => VK_END,
        NamedKey::PageUp => VK_PRIOR,
        NamedKey::PageDown => VK_NEXT,
        NamedKey::PrintScreen => VK_SNAPSHOT,
        NamedKey::Pause => VK_PAUSE,
        NamedKey::ScrollLock => VK_SCROLL,
        NamedKey::CapsLock => VK_CAPITAL,
        NamedKey::NumLock => VK_NUMLOCK,
        NamedKey::Shift => VK_SHIFT,
        NamedKey::Control => VK_CONTROL,
        NamedKey::Alt | NamedKey::AltGraph => VK_MENU,
        NamedKey::ContextMenu => VK_APPS,
        NamedKey::F1 => VK_F1,
        NamedKey::F2 => VK_F1 + 1,
        NamedKey::F3 => VK_F1 + 2,
        NamedKey::F4 => VK_F1 + 3,
        NamedKey::F5 => VK_F1 + 4,
        NamedKey::F6 => VK_F1 + 5,
        NamedKey::F7 => VK_F1 + 6,
        NamedKey::F8 => VK_F1 + 7,
        NamedKey::F9 => VK_F1 + 8,
        NamedKey::F10 => VK_F1 + 9,
        NamedKey::F11 => VK_F1 + 10,
        NamedKey::F12 => VK_F1 + 11,
        NamedKey::F13 => VK_F13,
        NamedKey::F14 => VK_F13 + 1,
        NamedKey::F15 => VK_F13 + 2,
        NamedKey::F16 => VK_F13 + 3,
        NamedKey::F17 => VK_F13 + 4,
        NamedKey::F18 => VK_F13 + 5,
        NamedKey::F19 => VK_F13 + 6,
        NamedKey::F20 => VK_F13 + 7,
        NamedKey::F21 => VK_F13 + 8,
        NamedKey::F22 => VK_F13 + 9,
        NamedKey::F23 => VK_F13 + 10,
        NamedKey::F24 => VK_F13 + 11,
        _ => 0,
    }
}

/// Strict Unicode scalar to Windows-1251 byte mapping for `WM_CHAR` input.
///
/// Reuses [`openkor_formats::cp1251::CP1251_TO_UTF16`] without lossy `'?'` substitution:
/// - Printable ASCII (`0x20..=0x7E`) maps 1:1 (so `'?'` maps to `b'?'`).
/// - Printable CP1251 characters (`0x80..=0xFF`, excluding undefined `0x98`) map to their exact byte.
/// - Control characters (`< 0x20`, `0x7F`) and non-CP1251 Unicode characters return `0`.
#[must_use]
pub fn unicode_to_cp1251_strict(ch: char) -> u8 {
    let cp = ch as u32;
    if (0x20..0x7F).contains(&cp) {
        return cp as u8;
    }
    let Ok(u16_code) = u16::try_from(cp) else {
        return 0;
    };
    for (idx, &mapped) in CP1251_TO_UTF16.iter().enumerate() {
        // Slot 0x18 (byte 0x98) is undefined in Windows-1251.
        if idx != 0x18 && mapped == u16_code {
            return (0x80 + idx) as u8;
        }
    }
    0
}

/// Resolves a `winit` physical key with Android Back fallback (`Unidentified(Android(4))` +
/// `NamedKey::BrowserBack` / `NamedKey::GoBack` -> [`KeyCode::Escape`]).
#[must_use]
pub fn normalize_winit_keycode(physical: PhysicalKey, logical: &Key) -> KeyCode {
    let code = winit_physical_to_keycode(physical);
    if code == KeyCode::Unknown
        && matches!(
            logical,
            Key::Named(NamedKey::BrowserBack | NamedKey::GoBack)
        )
    {
        KeyCode::Escape
    } else {
        code
    }
}

/// Translates a key event's logical key, physical key, OS-translated `text`, and modifiers into
/// a Windows-1251 `WM_CHAR` byte (`0` when the key does not emit a character).
///
/// Respects `winit`'s OS-translated `KeyEvent::text` and `Key::Character` directly (no
/// double-shifting for `Shift`/`CapsLock`/`AltGr`/Cyrillic layouts), while blocking non-AltGr
/// `Ctrl`/`Alt`/`Super` shortcuts and NumLock-off numpad navigation keys.
#[must_use]
pub fn translate_key_char(logical: &Key, code: KeyCode, text: Option<&str>, mods: Modifiers) -> u8 {
    if matches!(logical, Key::Named(NamedKey::Enter))
        || matches!(code, KeyCode::Enter | KeyCode::NumpadEnter)
    {
        return 13;
    }
    if matches!(
        logical,
        Key::Named(NamedKey::Escape | NamedKey::BrowserBack | NamedKey::GoBack)
    ) || code == KeyCode::Escape
    {
        return 27;
    }
    if matches!(logical, Key::Named(NamedKey::Backspace)) || code == KeyCode::Backspace {
        return 8;
    }
    if matches!(logical, Key::Named(NamedKey::Tab)) || code == KeyCode::Tab {
        return 9;
    }

    if mods.blocks_text_char() {
        return 0;
    }

    if matches!(logical, Key::Named(NamedKey::Space)) || code == KeyCode::Space {
        return 32;
    }

    // Prefer OS-translated `KeyEvent::text` (handles Shift, CapsLock, AltGr, Cyrillic layout).
    if let Some(s) = text
        && let Some(ch) = s.chars().find(|&c| c >= ' ' && c != '\x7f')
    {
        return unicode_to_cp1251_strict(ch);
    }

    // Fallback to `Key::Character` when `text` is absent (already layout/shift resolved by winit).
    if let Key::Character(s) = logical
        && let Some(ch) = s.chars().find(|&c| c >= ' ' && c != '\x7f')
    {
        return unicode_to_cp1251_strict(ch);
    }

    // Only emit numpad characters when `logical` is not a NumLock-off navigation NamedKey.
    if !matches!(logical, Key::Named(_)) {
        return match code {
            KeyCode::Numpad0 => b'0',
            KeyCode::Numpad1 => b'1',
            KeyCode::Numpad2 => b'2',
            KeyCode::Numpad3 => b'3',
            KeyCode::Numpad4 => b'4',
            KeyCode::Numpad5 => b'5',
            KeyCode::Numpad6 => b'6',
            KeyCode::Numpad7 => b'7',
            KeyCode::Numpad8 => b'8',
            KeyCode::Numpad9 => b'9',
            KeyCode::NumpadAdd => b'+',
            KeyCode::NumpadSubtract => b'-',
            KeyCode::NumpadMultiply => b'*',
            KeyCode::NumpadDivide => b'/',
            KeyCode::NumpadDecimal => b'.',
            KeyCode::NumpadEqual => b'=',
            _ => 0,
        };
    }

    0
}

/// Extracts printable UTF-8 text for `AppEvent::TextInput` from `KeyEvent::text` or `Ime::Commit`.
///
/// Strips ASCII control characters (`< 0x20`, `0x7F`) and suppresses text while non-AltGr
/// shortcut modifiers (`Ctrl`/`Alt`/`Super`) are held.
#[must_use]
pub fn extract_text_input(text: Option<&str>, mods: Modifiers) -> Option<String> {
    if mods.blocks_text_char() {
        return None;
    }
    let raw = text?;
    let filtered: String = raw.chars().filter(|&c| c >= ' ' && c != '\x7f').collect();
    if filtered.is_empty() {
        None
    } else {
        Some(filtered)
    }
}

/// Simplified VK mapping for `dev_menu` held-key tracking (exact parity with
/// `Dm_MapSimpleVkForTracking` in `dev_menu_core.h`, including `LSuper`/`RSuper` -> `VK_MENU`).
#[must_use]
pub const fn keycode_to_simple_vk(code: KeyCode) -> u32 {
    match code {
        KeyCode::A => b'A' as u32,
        KeyCode::B => b'B' as u32,
        KeyCode::C => b'C' as u32,
        KeyCode::D => b'D' as u32,
        KeyCode::E => b'E' as u32,
        KeyCode::F => b'F' as u32,
        KeyCode::G => b'G' as u32,
        KeyCode::H => b'H' as u32,
        KeyCode::I => b'I' as u32,
        KeyCode::J => b'J' as u32,
        KeyCode::K => b'K' as u32,
        KeyCode::L => b'L' as u32,
        KeyCode::M => b'M' as u32,
        KeyCode::N => b'N' as u32,
        KeyCode::O => b'O' as u32,
        KeyCode::P => b'P' as u32,
        KeyCode::Q => b'Q' as u32,
        KeyCode::R => b'R' as u32,
        KeyCode::S => b'S' as u32,
        KeyCode::T => b'T' as u32,
        KeyCode::U => b'U' as u32,
        KeyCode::V => b'V' as u32,
        KeyCode::W => b'W' as u32,
        KeyCode::X => b'X' as u32,
        KeyCode::Y => b'Y' as u32,
        KeyCode::Z => b'Z' as u32,

        KeyCode::Digit0 => b'0' as u32,
        KeyCode::Digit1 => b'1' as u32,
        KeyCode::Digit2 => b'2' as u32,
        KeyCode::Digit3 => b'3' as u32,
        KeyCode::Digit4 => b'4' as u32,
        KeyCode::Digit5 => b'5' as u32,
        KeyCode::Digit6 => b'6' as u32,
        KeyCode::Digit7 => b'7' as u32,
        KeyCode::Digit8 => b'8' as u32,
        KeyCode::Digit9 => b'9' as u32,

        KeyCode::Numpad0 => VK_NUMPAD0,
        KeyCode::Numpad1 => VK_NUMPAD1,
        KeyCode::Numpad2 => VK_NUMPAD2,
        KeyCode::Numpad3 => VK_NUMPAD3,
        KeyCode::Numpad4 => VK_NUMPAD4,
        KeyCode::Numpad5 => VK_NUMPAD5,
        KeyCode::Numpad6 => VK_NUMPAD6,
        KeyCode::Numpad7 => VK_NUMPAD7,
        KeyCode::Numpad8 => VK_NUMPAD8,
        KeyCode::Numpad9 => VK_NUMPAD9,

        KeyCode::ArrowUp => VK_UP,
        KeyCode::ArrowDown => VK_DOWN,
        KeyCode::ArrowLeft => VK_LEFT,
        KeyCode::ArrowRight => VK_RIGHT,
        KeyCode::Space => VK_SPACE,
        KeyCode::Enter | KeyCode::NumpadEnter => VK_RETURN,
        KeyCode::Tab => VK_TAB,
        KeyCode::Backspace => VK_BACK,
        KeyCode::LShift | KeyCode::RShift => VK_SHIFT,
        KeyCode::LCtrl | KeyCode::RCtrl => VK_CONTROL,
        KeyCode::LSuper | KeyCode::RSuper | KeyCode::LAlt | KeyCode::RAlt => VK_MENU,
        _ => 0,
    }
}

/// Returns `true` if `code` is intercepted by `dev_menu` Free Cam flight/rotation controls
/// (exact parity with `Dm_IsFreeCamBlockedScancode`).
#[must_use]
pub const fn is_free_cam_blocked_key(code: KeyCode) -> bool {
    matches!(
        code,
        KeyCode::W
            | KeyCode::A
            | KeyCode::S
            | KeyCode::D
            | KeyCode::Q
            | KeyCode::E
            | KeyCode::R
            | KeyCode::F
            | KeyCode::Space
            | KeyCode::LCtrl
            | KeyCode::RCtrl
            | KeyCode::LAlt
            | KeyCode::RAlt
            | KeyCode::Home
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_mapping_handles_latin_cyrillic_numpad_and_fkeys() {
        // Latin + Cyrillic physical fallback (Russian 'Ц' sits on physical W)
        assert_eq!(
            winit_key_to_vk(
                &Key::Character("w".into()),
                PhysicalKey::Code(WinitKeyCode::KeyW)
            ),
            b'W' as u32
        );
        assert_eq!(
            winit_key_to_vk(
                &Key::Character("ц".into()),
                PhysicalKey::Code(WinitKeyCode::KeyW)
            ),
            b'W' as u32
        );
        // Function keys F1..F24
        assert_eq!(keycode_to_vk(KeyCode::F1), VK_F1);
        assert_eq!(keycode_to_vk(KeyCode::F11), VK_F1 + 10);
        assert_eq!(keycode_to_vk(KeyCode::F12), VK_F1 + 11);
        assert_eq!(keycode_to_vk(KeyCode::F13), VK_F13);
        assert_eq!(keycode_to_vk(KeyCode::F24), VK_F13 + 11);
        // Numpad NumLock ON vs NumLock OFF
        assert_eq!(
            winit_key_to_vk(
                &Key::Character("8".into()),
                PhysicalKey::Code(WinitKeyCode::Numpad8)
            ),
            VK_NUMPAD8
        );
        assert_eq!(
            winit_key_to_vk(
                &Key::Named(NamedKey::ArrowUp),
                PhysicalKey::Code(WinitKeyCode::Numpad8)
            ),
            VK_UP
        );
        assert_eq!(keycode_to_vk(KeyCode::NumpadComma), VK_SEPARATOR);
        assert_eq!(keycode_to_vk(KeyCode::NumpadEqual), VK_OEM_PLUS);
        // Super keys: VK_LWIN/VK_RWIN for game, VK_MENU for dev_menu tracking
        assert_eq!(keycode_to_vk(KeyCode::LSuper), VK_LWIN);
        assert_eq!(keycode_to_vk(KeyCode::RSuper), VK_RWIN);
        assert_eq!(keycode_to_simple_vk(KeyCode::LSuper), VK_MENU);
        assert_eq!(keycode_to_simple_vk(KeyCode::RSuper), VK_MENU);

        // Shifted digits & punctuation keep base physical VK so releasing Shift never sticks keys
        assert_eq!(
            winit_key_to_vk(
                &Key::Character("*".into()),
                PhysicalKey::Code(WinitKeyCode::Digit8)
            ),
            b'8' as u32
        );
        assert_eq!(
            winit_key_to_vk(
                &Key::Character("+".into()),
                PhysicalKey::Code(WinitKeyCode::Equal)
            ),
            VK_OEM_PLUS
        );
        assert_eq!(
            winit_key_to_vk(
                &Key::Character("\"".into()),
                PhysicalKey::Code(WinitKeyCode::Digit2)
            ),
            b'2' as u32
        );
        // Dead keys resolve physical VK and emit 0 for WM_CHAR
        assert_eq!(
            winit_key_to_vk(
                &Key::Dead(Some('^')),
                PhysicalKey::Code(WinitKeyCode::Digit6)
            ),
            b'6' as u32
        );
        assert_eq!(
            translate_key_char(
                &Key::Dead(Some('^')),
                KeyCode::Digit6,
                None,
                Modifiers::default()
            ),
            0
        );
    }

    #[test]
    fn strict_cp1251_never_emits_question_mark_for_unmappable() {
        assert_eq!(unicode_to_cp1251_strict('?'), b'?');
        assert_eq!(unicode_to_cp1251_strict('A'), b'A');
        assert_eq!(unicode_to_cp1251_strict('А'), 0xC0);
        assert_eq!(unicode_to_cp1251_strict('Я'), 0xDF);
        assert_eq!(unicode_to_cp1251_strict('а'), 0xE0);
        assert_eq!(unicode_to_cp1251_strict('я'), 0xFF);
        assert_eq!(unicode_to_cp1251_strict('Ё'), 0xA8);
        assert_eq!(unicode_to_cp1251_strict('ё'), 0xB8);
        assert_eq!(unicode_to_cp1251_strict('№'), 0xB9);
        // Control chars and non-CP1251 scalars MUST return 0, never b'?'
        assert_eq!(unicode_to_cp1251_strict('\0'), 0);
        assert_eq!(unicode_to_cp1251_strict('\x1f'), 0);
        assert_eq!(unicode_to_cp1251_strict('\x7f'), 0);
        assert_eq!(unicode_to_cp1251_strict('\u{0098}'), 0);
        assert_eq!(unicode_to_cp1251_strict('é'), 0);
        assert_eq!(unicode_to_cp1251_strict('😀'), 0);
        assert_eq!(unicode_to_cp1251_strict('中'), 0);
    }

    #[test]
    fn key_char_respects_os_text_altgr_ctrl_and_numlock() {
        let none = Modifiers::default();
        // OS-translated CapsLock / Shift uppercase Cyrillic without double-shifting
        assert_eq!(
            translate_key_char(&Key::Character("Д".into()), KeyCode::L, Some("Д"), none),
            0xC4
        );
        assert_eq!(
            translate_key_char(&Key::Character("ё".into()), KeyCode::Grave, Some("ё"), none),
            0xB8
        );
        // Control keys
        assert_eq!(
            translate_key_char(
                &Key::Named(NamedKey::Enter),
                KeyCode::Enter,
                Some("\r"),
                none
            ),
            13
        );
        assert_eq!(
            translate_key_char(&Key::Named(NamedKey::Escape), KeyCode::Escape, None, none),
            27
        );
        assert_eq!(
            translate_key_char(
                &Key::Named(NamedKey::Backspace),
                KeyCode::Backspace,
                Some("\x08"),
                none
            ),
            8
        );
        // Ctrl+C blocked
        let ctrl = Modifiers {
            ctrl: true,
            lctrl: true,
            ..Default::default()
        };
        assert_eq!(
            translate_key_char(&Key::Character("c".into()), KeyCode::C, Some("\x03"), ctrl),
            0
        );
        // Windows AltGr (LCtrl + RAlt) allowed
        let win_altgr = Modifiers {
            ctrl: true,
            alt: true,
            lctrl: true,
            ralt: true,
            ..Default::default()
        };
        assert!(win_altgr.is_alt_gr());
        assert_eq!(
            translate_key_char(
                &Key::Character("@".into()),
                KeyCode::Q,
                Some("@"),
                win_altgr
            ),
            b'@'
        );
        // Wayland/X11 AltGraph allowed
        let x11_altgr = Modifiers {
            alt_graph: true,
            alt: true,
            ..Default::default()
        };
        assert!(x11_altgr.is_alt_gr());
        assert_eq!(
            translate_key_char(
                &Key::Character("№".into()),
                KeyCode::Digit3,
                Some("№"),
                x11_altgr
            ),
            0xB9
        );
        // NumLock-off ArrowUp on Numpad8 must NOT emit '8'
        assert_eq!(
            translate_key_char(&Key::Named(NamedKey::ArrowUp), KeyCode::Numpad8, None, none),
            0
        );
    }

    #[test]
    fn text_input_and_free_cam_helpers_behave_as_specified() {
        let none = Modifiers::default();
        assert_eq!(
            extract_text_input(Some("Камаз-54115"), none).as_deref(),
            Some("Камаз-54115")
        );
        assert_eq!(extract_text_input(Some("\r\n\x08\x7f"), none), None);
        let ctrl = Modifiers {
            ctrl: true,
            lctrl: true,
            ..Default::default()
        };
        assert_eq!(extract_text_input(Some("a"), ctrl), None);

        assert!(is_free_cam_blocked_key(KeyCode::W));
        assert!(is_free_cam_blocked_key(KeyCode::Home));
        assert!(is_free_cam_blocked_key(KeyCode::Space));
        assert!(!is_free_cam_blocked_key(KeyCode::F11));
        assert!(!is_free_cam_blocked_key(KeyCode::M));
    }

    #[test]
    fn android_back_keys_normalize_to_escape() {
        use winit::keyboard::NativeKeyCode;

        let none = Modifiers::default();
        let android_back = PhysicalKey::Unidentified(NativeKeyCode::Android(4));

        for named in [NamedKey::BrowserBack, NamedKey::GoBack] {
            let logical = Key::Named(named);
            let code = normalize_winit_keycode(android_back, &logical);
            assert_eq!(code, KeyCode::Escape);
            assert_eq!(winit_key_to_vk(&logical, android_back), VK_ESCAPE);
            assert_eq!(translate_key_char(&logical, code, None, none), 27);
        }

        let phys_browser_back = PhysicalKey::Code(WinitKeyCode::BrowserBack);
        assert_eq!(
            winit_physical_to_keycode(phys_browser_back),
            KeyCode::Escape
        );
        assert_eq!(
            winit_key_to_vk(&Key::Named(NamedKey::BrowserBack), phys_browser_back),
            VK_ESCAPE
        );
    }
}
