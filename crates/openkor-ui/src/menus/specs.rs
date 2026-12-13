use crate::draw_list::{UiPackId, UiRect};
use crate::input::UiOptions;
use crate::widgets::{RetailButtonSpec, RetailSliderSpec};
use openkor_formats::cp1251::encode_cp1251;

use super::screen::MpPopupKind;

/// Verified retail Main Menu ring command IDs (`MainMenu_OnCommand`, `game_shell.cpp:4665-4693`).
pub const CMD_RECORDS: i32 = 101;
pub const CMD_SINGLE_PLAYER: i32 = 102;
pub const CMD_CONTROLS: i32 = 103;
pub const CMD_MULTIPLAYER: i32 = 104;
pub const CMD_DRIVER: i32 = 105;
pub const CMD_DEMO: i32 = 106;
pub const CMD_GRAPHICS: i32 = 107;
pub const CMD_EXIT: i32 = 108;

/// Retail Single Player & shared dialog button IDs.
pub const CMD_NEW_GAME: i32 = 109;
pub const CMD_LOAD_SAVE: i32 = 110;
pub const CMD_CANCEL: i32 = 2;

/// Retail ESC Main Menu button IDs (`GameMenu_Command`, `game_shell.cpp:7590-7684`).
pub const CMD_ESC_MAIN: i32 = 163;
pub const CMD_ESC_SOUND: i32 = 164;
pub const CMD_ESC_CONTROLS: i32 = 165;
pub const CMD_ESC_911: i32 = 166;
pub const CMD_ESC_SAVE: i32 = 167;
pub const CMD_ESC_RESTART: i32 = 168;
pub const CMD_ESC_EXITSYS: i32 = 169;

/// Retail 8 outer ring buttons (`GameWindow_Construct`, `startup.cpp:1635-1767`).
pub(super) const MAIN_RING_BUTTONS: [RetailButtonSpec; 8] = [
    RetailButtonSpec::push_msk(
        CMD_GRAPHICS,
        UiPackId::Load,
        "m\\graph",
        79.0,
        82.0,
        125.0,
        125.0,
        false,
    ),
    RetailButtonSpec::push_msk(
        CMD_CONTROLS,
        UiPackId::Load,
        "m\\contr",
        27.0,
        202.0,
        125.0,
        125.0,
        false,
    ),
    RetailButtonSpec::push_msk(
        CMD_DEMO,
        UiPackId::Load,
        "m\\demo",
        27.0,
        332.0,
        125.0,
        125.0,
        false,
    ),
    RetailButtonSpec::push_msk(
        CMD_RECORDS,
        UiPackId::Load,
        "m\\recor",
        79.0,
        452.0,
        125.0,
        125.0,
        false,
    ),
    RetailButtonSpec::push_msk(
        CMD_SINGLE_PLAYER,
        UiPackId::Load,
        "m\\singl",
        596.0,
        82.0,
        125.0,
        125.0,
        false,
    ),
    RetailButtonSpec::push_msk(
        CMD_MULTIPLAYER,
        UiPackId::Load,
        "m\\multi",
        648.0,
        202.0,
        125.0,
        125.0,
        false,
    ),
    RetailButtonSpec::push_msk(
        CMD_DRIVER,
        UiPackId::Load,
        "m\\chang",
        648.0,
        332.0,
        125.0,
        125.0,
        false,
    ),
    RetailButtonSpec::push_msk(
        CMD_EXIT,
        UiPackId::Load,
        "m\\exit",
        596.0,
        452.0,
        125.0,
        125.0,
        false,
    ),
];

/// Retail 22 Controls screen keybinding rows (`ShellControls513b30_Construct`, `game_shell.cpp:4226-4291`):
/// `(mess_id, action_idx)` in top-to-bottom, left-to-right display order (`Panel_GridLayout(rows, 2, -180, -20)`).
pub const CONTROLS_GRID_ROWS: [(usize, usize); 22] = [
    (41, 1),   // Steer left
    (40, 2),   // Steer right
    (39, 0),   // Gas
    (38, 3),   // Brake
    (37, 22),  // Handbrake
    (36, 5),   // Gear up / Forward (Передача ↑ = A)
    (35, 6),   // Gear down / Reverse (Передача ↓ = Z)
    (63, 41),  // Ignition
    (62, 23),  // Lights
    (64, 40),  // Trailer
    (30, 21),  // Horn
    (29, 38),  // Wipers
    (65, 43),  // Pager
    (26, 20),  // External cam
    (25, 26),  // Cam left
    (24, 27),  // Cam right
    (23, 24),  // Zoom in
    (22, 25),  // Zoom out
    (21, 35),  // Map
    (18, 33),  // Buy / Trade
    (17, 34),  // Drop order
    (102, 28), // Monitor / Mirror
];

/// Retail default keyboard bindings (`ControlPreset_Default`, `src/truck/vehicle.cpp:302-309`).
pub const DEFAULT_RETAIL_KEYS: [u8; 47] = {
    let mut k = [0u8; 47];
    k[0] = 0x26; // Up (Gas)
    k[1] = 0x25; // Left (Steer left)
    k[2] = 0x27; // Right (Steer right)
    k[3] = 0x28; // Down (Brake)
    k[4] = 0x11; // Ctrl (Clutch / pedal boost)
    k[5] = b'A'; // Gear up / Forward
    k[6] = b'Z'; // Gear down / Reverse
    k[7] = b'X'; // Reverse gear direct
    k[8] = b'1';
    k[9] = b'2';
    k[10] = b'3';
    k[11] = b'4';
    k[12] = b'5';
    k[13] = b'6';
    k[14] = b'7';
    k[15] = b'8';
    k[16] = b'9';
    k[17] = b'0';
    k[20] = b'V'; // Camera toggle
    k[21] = b'H'; // Horn
    k[22] = b'B'; // Handbrake
    k[23] = b'L'; // Headlights
    k[24] = 0x24; // Home (Zoom in)
    k[25] = 0x23; // End (Zoom out)
    k[26] = 0x2E; // Delete (Cam left)
    k[27] = 0x22; // PageDown (Cam right)
    k[28] = b'M'; // Monitor / Mirror
    k[29] = 0x77; // F8 (Quicksave)
    k[30] = 0x78; // F9 (Quickload)
    k[31] = 0x74; // F5 (Radio)
    k[32] = 0x75; // F6
    k[33] = 0x6B; // Num+ (Buy / Trade)
    k[34] = 0x6D; // Num- (Drop order)
    k[35] = 0x09; // Tab (Map)
    k[36] = 0x71; // F2
    k[37] = 0x72; // F3
    k[38] = b'W'; // Wipers
    k[39] = 0x70; // F1
    k[40] = b'T'; // Trailer hitch
    k[41] = 0x20; // Space (Ignition / Starter)
    k[42] = 0x08; // Backspace
    k[43] = b'P'; // Pager
    k[44] = 0x73; // F4
    k
};

/// Default gamepad button bindings (`0..=15` -> `J B1..J B16`, `-1` = unbound) matching `ControllerProfile::default()`.
pub const DEFAULT_GAMEPAD_KEYS: [i16; 47] = {
    let mut keys = [-1i16; 47];
    keys[4] = 0; // A -> Boost/Clutch
    keys[21] = 1; // B -> Horn
    keys[6] = 2; // X -> Gear Down
    keys[5] = 3; // Y -> Gear Up
    keys[20] = 4; // LB -> Camera
    keys[23] = 5; // RB -> Headlights
    keys[35] = 6; // Back -> Map
    keys[41] = 7; // Start -> Ignition
    keys
};

/// Formats a gamepad button/axis binding label for Front-End `Controls` (`J B1..J B16`, `J A1-`, etc.).
#[must_use]
pub(super) fn gamepad_binding_label(action_idx: usize, btn_code: i16) -> String {
    if (0..16).contains(&btn_code) {
        return format!("J B{}", btn_code + 1);
    }
    match action_idx {
        1 => "J A1-".to_owned(),
        0 => "J A1+".to_owned(),
        2 => "J A6+".to_owned(),
        3 => "J A5+".to_owned(),
        _ => "-".to_owned(),
    }
}

/// Maps a Win32 virtual key code to its short retail key label (`g_hd_keyNames`).
#[must_use]
pub fn vk_to_retail_key_name(vk: u8) -> String {
    match vk {
        0 => "-".to_owned(),
        0x08 => "BkSp".to_owned(),
        0x09 => "Tab".to_owned(),
        0x0D => "Enter".to_owned(),
        0x10 => "Shift".to_owned(),
        0x11 => "Ctrl".to_owned(),
        0x12 => "Alt".to_owned(),
        0x13 => "Pause".to_owned(),
        0x1B => "Esc".to_owned(),
        0x20 => "Space".to_owned(),
        0x21 => "PgUp".to_owned(),
        0x22 => "PgDn".to_owned(),
        0x23 => "End".to_owned(),
        0x24 => "Home".to_owned(),
        0x25 => "Left".to_owned(),
        0x26 => "Up".to_owned(),
        0x27 => "Right".to_owned(),
        0x28 => "Down".to_owned(),
        0x2D => "Ins".to_owned(),
        0x2E => "Del".to_owned(),
        0x30..=0x39 | 0x41..=0x5A => (vk as char).to_string(),
        0x60..=0x69 => format!("Num{}", vk - 0x60),
        0x6A => "Num*".to_owned(),
        0x6B => "Num+".to_owned(),
        0x6D => "Num-".to_owned(),
        0x6E => "Num.".to_owned(),
        0x6F => "Num/".to_owned(),
        0x70..=0x7B => format!("F{}", vk - 0x6F),
        0xBA => ";".to_owned(),
        0xBB => "=".to_owned(),
        0xBC => ",".to_owned(),
        0xBD => "-".to_owned(),
        0xBE => ".".to_owned(),
        0xBF => "/".to_owned(),
        0xC0 => "`".to_owned(),
        0xDB => "[".to_owned(),
        0xDC => "\\".to_owned(),
        0xDD => "]".to_owned(),
        0xDE => "'".to_owned(),
        _ => format!("K{vk:02X}"),
    }
}

/// Encodes a Win32 VK into CP1251 bytes for Front-End `Controls` (`MENU.FON`),
/// using retail `MENU.FON` arrow glyphs `0x80..=0x83` (`Up`/`Down`/`Left`/`Right`).
#[must_use]
pub(super) fn vk_to_controls_cp1251_bytes(vk: u8) -> Vec<u8> {
    match vk {
        0x26 => vec![0x80], // Up arrow glyph
        0x28 => vec![0x81], // Down arrow glyph
        0x25 => vec![0x82], // Left arrow glyph
        0x27 => vec![0x83], // Right arrow glyph
        _ => encode_cp1251(&vk_to_retail_key_name(vk)),
    }
}

/// Retail ESC Main Menu button specs in `215×1200` local coordinates (`framework.cpp:7112-7180`).
pub(super) const ESC_MAIN_BUTTONS: [RetailButtonSpec; 8] = [
    RetailButtonSpec::push_txr(
        CMD_ESC_SAVE,
        UiPackId::Esc16,
        "m_16\\savg",
        18.0,
        454.0,
        150.0,
        30.0,
        true,
    ),
    RetailButtonSpec::push_txr(
        CMD_LOAD_SAVE,
        UiPackId::Esc16,
        "m_16\\loadg",
        18.0,
        499.0,
        150.0,
        30.0,
        true,
    ),
    RetailButtonSpec::push_txr(
        CMD_ESC_RESTART,
        UiPackId::Esc16,
        "m_16\\restart",
        18.0,
        544.0,
        150.0,
        30.0,
        true,
    ),
    RetailButtonSpec::push_txr(
        CMD_ESC_911,
        UiPackId::Esc16,
        "m_16\\911",
        18.0,
        589.0,
        150.0,
        30.0,
        false,
    ),
    RetailButtonSpec::push_txr(
        CMD_ESC_CONTROLS,
        UiPackId::Esc16,
        "m_16\\control",
        18.0,
        634.0,
        150.0,
        30.0,
        false,
    ),
    RetailButtonSpec::push_txr(
        CMD_ESC_SOUND,
        UiPackId::Esc16,
        "m_16\\sound",
        18.0,
        679.0,
        150.0,
        30.0,
        false,
    ),
    RetailButtonSpec::push_txr(
        CMD_ESC_MAIN,
        UiPackId::Esc16,
        "m_16\\main",
        18.0,
        724.0,
        150.0,
        30.0,
        false,
    ),
    RetailButtonSpec::push_txr(
        CMD_ESC_EXITSYS,
        UiPackId::Esc16,
        "m_16\\exitsys",
        18.0,
        769.0,
        150.0,
        30.0,
        false,
    ),
];

/// Consistent Wave 1 scale + anchor for ESC sidebars (`(0, -216 * s)` where `s = vh / 768.0`,
/// matching `hud.rs` `BackF1..F3.txr` and retail `1024×768` 1:1).
#[inline]
#[must_use]
pub fn esc_sidebar_transform(vh: f32) -> (f32, f32, f32) {
    let s = (vh / 768.0).clamp(0.4, 3.0);
    (s, 0.0, -216.0 * s)
}

#[inline]
pub(super) fn scale_rect(r: UiRect, s: f32, ox: f32, oy: f32) -> UiRect {
    UiRect::new(ox + r.x * s, oy + r.y * s, r.w * s, r.h * s)
}

pub(super) const POPUP_OK_RECT: UiRect = UiRect::new(350.0, 345.0, 100.0, 49.0);
pub(super) const MP_CONN_LIST_RECT: UiRect = UiRect::new(364.0, 354.0, 180.0, 56.0);
pub(super) const MP_CONN_SB_RECT: UiRect = UiRect::new(323.0, 350.0, 29.0, 64.0);
pub(super) const MP_POPUP_FRAME_X: f32 = 153.0;
pub(super) const MP_POPUP_FRAME_Y: f32 = 249.0;
pub(super) const MP_POPUP_ADDR_EDIT_RECT: UiRect = UiRect::new(
    MP_POPUP_FRAME_X + 118.0,
    MP_POPUP_FRAME_Y + 84.0,
    283.0,
    18.0,
);
pub(super) const MP_CONNECT_BTN_START: i32 = 162;

pub(super) fn mp_setup_buttons() -> [RetailButtonSpec; 6] {
    [
        // Retail `MenuMultiplayer.h:13-14`: `aleft = 121` (prev), `aright = 120` (next).
        RetailButtonSpec::push_msk(121, UiPackId::Load, "aleft", 323.0, 200.0, 29.0, 29.0, true),
        RetailButtonSpec::push_msk(
            120,
            UiPackId::Load,
            "aright",
            528.0,
            200.0,
            29.0,
            29.0,
            true,
        ),
        RetailButtonSpec::push_txr(
            122,
            UiPackId::Load,
            "n\\color",
            390.0,
            303.0,
            101.0,
            36.0,
            false,
        ),
        RetailButtonSpec::push_txr(
            119,
            UiPackId::Load,
            "n\\host",
            348.0,
            428.0,
            101.0,
            49.0,
            false,
        ),
        RetailButtonSpec::push_txr(
            118,
            UiPackId::Load,
            "n\\join",
            451.0,
            428.0,
            101.0,
            49.0,
            false,
        ),
        RetailButtonSpec::push_txr(
            CMD_CANCEL,
            UiPackId::Load,
            "n\\cancel",
            323.0,
            488.0,
            154.0,
            49.0,
            false,
        ),
    ]
}

pub(super) fn mp_host_buttons() -> [RetailButtonSpec; 7] {
    [
        RetailButtonSpec::radio_txr(150, UiPackId::Load, "h\\circ", 324.0, 202.0, 76.0, 36.0),
        RetailButtonSpec::radio_txr(151, UiPackId::Load, "h\\trial", 402.0, 202.0, 69.0, 36.0),
        RetailButtonSpec::radio_txr(152, UiPackId::Load, "h\\tball", 473.0, 202.0, 100.0, 36.0),
        RetailButtonSpec::radio_txr(111, UiPackId::Load, "h\\arcad", 348.0, 254.0, 100.0, 36.0),
        RetailButtonSpec::radio_txr(112, UiPackId::Load, "h\\simul", 450.0, 254.0, 100.0, 36.0),
        RetailButtonSpec::push_txr(
            124,
            UiPackId::Load,
            "h\\next",
            372.0,
            412.0,
            154.0,
            49.0,
            false,
        ),
        RetailButtonSpec::push_txr(
            CMD_CANCEL,
            UiPackId::Load,
            "h\\cancel",
            323.0,
            477.0,
            154.0,
            49.0,
            false,
        ),
    ]
}

pub(super) fn mp_host_sliders() -> [RetailSliderSpec; 3] {
    [
        RetailSliderSpec::front_end(113, 356.0, 306.0, 187.0),
        RetailSliderSpec::front_end(114, 356.0, 336.0, 187.0),
        RetailSliderSpec::front_end(115, 356.0, 366.0, 187.0),
    ]
}

pub(super) fn mp_popup_buttons(kind: &MpPopupKind) -> Vec<RetailButtonSpec> {
    match kind {
        MpPopupKind::Address { .. } => vec![RetailButtonSpec::push_txr(
            1,
            UiPackId::Load,
            "p\\4ok",
            MP_POPUP_FRAME_X + 197.0,
            MP_POPUP_FRAME_Y + 108.0,
            101.0,
            36.0,
            false,
        )],
        MpPopupKind::ClientConnecting { .. } => vec![RetailButtonSpec::push_txr(
            155,
            UiPackId::Load,
            "p\\0canc",
            MP_POPUP_FRAME_X + 182.0,
            MP_POPUP_FRAME_Y + 96.0,
            130.0,
            49.0,
            false,
        )],
        MpPopupKind::HostLobby { .. } => vec![
            RetailButtonSpec::push_txr(
                157,
                UiPackId::Load,
                "p\\1ok",
                MP_POPUP_FRAME_X + 138.0,
                MP_POPUP_FRAME_Y + 96.0,
                72.0,
                49.0,
                false,
            ),
            RetailButtonSpec::push_txr(
                155,
                UiPackId::Load,
                "p\\1canc",
                MP_POPUP_FRAME_X + 226.0,
                MP_POPUP_FRAME_Y + 96.0,
                130.0,
                49.0,
                false,
            ),
        ],
        MpPopupKind::Notice { .. } => vec![RetailButtonSpec::push_txr(
            1,
            UiPackId::Load,
            "p\\2ok",
            POPUP_OK_RECT.x,
            POPUP_OK_RECT.y,
            POPUP_OK_RECT.w,
            POPUP_OK_RECT.h,
            false,
        )],
        MpPopupKind::WaitOrCancel => vec![
            RetailButtonSpec::push_txr(
                156,
                UiPackId::Load,
                "p\\3wait",
                MP_POPUP_FRAME_X + 124.0,
                MP_POPUP_FRAME_Y + 96.0,
                100.0,
                49.0,
                false,
            ),
            RetailButtonSpec::push_txr(
                155,
                UiPackId::Load,
                "p\\3canc",
                MP_POPUP_FRAME_X + 240.0,
                MP_POPUP_FRAME_Y + 96.0,
                131.0,
                49.0,
                false,
            ),
        ],
    }
}

pub(super) fn mp_connect_buttons() -> [RetailButtonSpec; 2] {
    [
        RetailButtonSpec::push_txr(
            MP_CONNECT_BTN_START,
            UiPackId::Esc16,
            "m_16\\start",
            56.0,
            689.0,
            145.0,
            30.0,
            false,
        ),
        RetailButtonSpec::push_txr(
            CMD_ESC_MAIN,
            UiPackId::Esc16,
            "m_16\\mmenu",
            56.0,
            729.0,
            145.0,
            30.0,
            false,
        ),
    ]
}

pub(super) fn is_mp_esc_disabled(id: i32, is_host: bool) -> bool {
    id == CMD_ESC_SAVE || id == CMD_LOAD_SAVE || (!is_host && id == CMD_ESC_RESTART)
}

pub(super) fn mp_esc_buttons(is_host: bool) -> Vec<&'static RetailButtonSpec> {
    ESC_MAIN_BUTTONS
        .iter()
        .filter(|b| !is_mp_esc_disabled(b.id, is_host))
        .collect()
}
pub(super) const SP_LIST_TEXT_RECT: UiRect = UiRect::new(356.0, 407.0, 126.0, 56.0);
pub(super) const SP_LIST_SB_RECT: UiRect = UiRect::new(315.0, 409.0, 29.0, 59.0);
pub(super) const DRIVER_LIST_TEXT_RECT: UiRect = UiRect::new(349.0, 322.0, 145.0, 124.0);
pub(super) const DRIVER_LIST_SB_RECT: UiRect = UiRect::new(308.0, 324.0, 29.0, 128.0);
pub(super) const RECORDS_LIST_TEXT_RECT: UiRect = UiRect::new(373.0, 199.0, 102.0, 112.0);
pub(super) const RECORDS_LIST_SB_RECT: UiRect = UiRect::new(332.0, 201.0, 29.0, 118.0);
pub(super) const DRIVER_NAME_EDIT_RECT: UiRect = UiRect::new(313.0, 270.0, 96.0, 18.0);
pub(super) const RECORDS_FILM_EDIT_RECT: UiRect = UiRect::new(341.0, 403.0, 125.0, 18.0);
pub(super) const ESC_SAVE_EDIT_RECT: UiRect = UiRect::new(44.0, 468.0, 145.0, 20.0);
// Retail `SpriteList` offsets rows by `mFont1->mDefaultCharHeight + 2` (`12 + 2 = 14`) from `mRect.top`
// (`497` / `457`), keeping the first row inside the frame aligned with the scrollbar (`508` / `468`..`663`).
pub(super) const ESC_SAVE_LIST_RECT: UiRect = UiRect::new(44.0, 511.0, 145.0, 152.0);
pub(super) const ESC_SAVE_SB_RECT: UiRect = UiRect::new(16.0, 508.0, 21.0, 155.0);
pub(super) const ESC_LOAD_LIST_RECT: UiRect = UiRect::new(44.0, 471.0, 145.0, 192.0);
pub(super) const ESC_LOAD_SB_RECT: UiRect = UiRect::new(16.0, 468.0, 21.0, 195.0);

pub(super) fn sp_buttons() -> [RetailButtonSpec; 7] {
    [
        RetailButtonSpec::push_txr(
            CMD_NEW_GAME,
            UiPackId::Load,
            "s\\new",
            323.0,
            120.0,
            154.0,
            49.0,
            false,
        ),
        RetailButtonSpec::radio_txr(111, UiPackId::Load, "s\\arcad", 350.0, 174.0, 92.0, 36.0),
        RetailButtonSpec::radio_txr(112, UiPackId::Load, "s\\simul", 444.0, 174.0, 92.0, 36.0),
        RetailButtonSpec::radio_txr(273, UiPackId::Load, "s\\mecar", 350.0, 301.0, 92.0, 36.0),
        RetailButtonSpec::radio_txr(274, UiPackId::Load, "s\\metruck", 444.0, 301.0, 92.0, 36.0),
        RetailButtonSpec::push_txr(
            CMD_LOAD_SAVE,
            UiPackId::Load,
            "s\\load",
            323.0,
            355.0,
            154.0,
            49.0,
            true,
        ),
        RetailButtonSpec::push_txr(
            CMD_CANCEL,
            UiPackId::Load,
            "s\\canc",
            323.0,
            485.0,
            154.0,
            49.0,
            false,
        ),
    ]
}

pub(super) fn sp_sliders() -> [RetailSliderSpec; 3] {
    [
        RetailSliderSpec::front_end(113, 350.0, 211.0, 187.0),
        RetailSliderSpec::front_end(114, 350.0, 241.0, 187.0),
        RetailSliderSpec::front_end(115, 350.0, 271.0, 187.0),
    ]
}

pub(super) fn driver_buttons() -> [RetailButtonSpec; 6] {
    [
        RetailButtonSpec::push_msk(129, UiPackId::Load, "aleft", 308.0, 175.0, 29.0, 29.0, true),
        RetailButtonSpec::push_msk(
            128,
            UiPackId::Load,
            "aright",
            463.0,
            175.0,
            29.0,
            29.0,
            true,
        ),
        RetailButtonSpec::push_msk(131, UiPackId::Load, "aleft", 416.0, 265.0, 29.0, 29.0, true),
        RetailButtonSpec::push_msk(
            130,
            UiPackId::Load,
            "aright",
            571.0,
            265.0,
            29.0,
            29.0,
            true,
        ),
        RetailButtonSpec::push_txr(
            127,
            UiPackId::Load,
            "d\\deldriv",
            434.0,
            418.0,
            100.0,
            36.0,
            true,
        ),
        RetailButtonSpec::push_txr(
            CMD_CANCEL,
            UiPackId::Load,
            "d\\canc",
            323.0,
            481.0,
            154.0,
            49.0,
            false,
        ),
    ]
}

pub(super) fn graphics_buttons() -> [RetailButtonSpec; 8] {
    [
        RetailButtonSpec::push_txr(
            132,
            UiPackId::Load,
            "g\\detect",
            348.0,
            157.0,
            154.0,
            49.0,
            false,
        ),
        RetailButtonSpec::push_msk(133, UiPackId::Load, "aleft", 324.0, 263.0, 29.0, 29.0, true),
        RetailButtonSpec::push_msk(
            134,
            UiPackId::Load,
            "aright",
            536.0,
            263.0,
            29.0,
            29.0,
            true,
        ),
        RetailButtonSpec::radio_txr(135, UiPackId::Load, "g\\small", 329.0, 293.0, 110.0, 35.0),
        RetailButtonSpec::radio_txr(136, UiPackId::Load, "g\\med", 441.0, 293.0, 110.0, 35.0),
        RetailButtonSpec::radio_txr(137, UiPackId::Load, "g\\large", 329.0, 330.0, 110.0, 35.0),
        RetailButtonSpec::radio_txr(138, UiPackId::Load, "g\\huge", 441.0, 330.0, 110.0, 35.0),
        RetailButtonSpec::push_txr(
            CMD_CANCEL,
            UiPackId::Load,
            "g\\canc",
            348.0,
            452.0,
            154.0,
            49.0,
            false,
        ),
    ]
}

pub(super) fn graphics_sliders() -> [RetailSliderSpec; 2] {
    [
        RetailSliderSpec::front_end(140, 349.0, 370.0, 182.0),
        RetailSliderSpec::front_end(139, 349.0, 405.0, 182.0),
    ]
}

pub(super) fn controls_buttons() -> [RetailButtonSpec; 4] {
    [
        RetailButtonSpec::push_msk(142, UiPackId::Load, "aleft", 259.0, 157.0, 29.0, 29.0, true),
        RetailButtonSpec::push_msk(
            143,
            UiPackId::Load,
            "aright",
            514.0,
            157.0,
            29.0,
            29.0,
            true,
        ),
        RetailButtonSpec::push_txr(
            141,
            UiPackId::Load,
            "c\\def",
            350.0,
            443.0,
            100.0,
            36.0,
            false,
        ),
        RetailButtonSpec::push_txr(
            CMD_CANCEL,
            UiPackId::Load,
            "c\\canc",
            323.0,
            490.0,
            154.0,
            49.0,
            false,
        ),
    ]
}

pub(super) fn controls_grid_hit(lx: f32, ly: f32) -> Option<(usize, usize, bool)> {
    for (i, &(_, act_idx)) in CONTROLS_GRID_ROWS.iter().enumerate() {
        let col = i / 11;
        let row = i % 11;
        let rx = 221.0 + col as f32 * 180.0;
        let ry = 199.0 + row as f32 * 20.0;
        let r = UiRect::new(rx, ry, 178.0, 19.0);
        if r.contains(lx, ly) {
            return Some((i, act_idx, lx >= rx + 144.0));
        }
    }
    None
}

pub(super) fn records_buttons() -> [RetailButtonSpec; 4] {
    [
        RetailButtonSpec::push_txr(
            145,
            UiPackId::Load,
            "r\\repl",
            332.0,
            145.0,
            136.0,
            49.0,
            false,
        ),
        RetailButtonSpec::push_txr(
            281,
            UiPackId::Load,
            "r\\delrec",
            475.0,
            285.0,
            100.0,
            36.0,
            true,
        ),
        RetailButtonSpec::check_txr(
            146,
            UiPackId::Load,
            "r\\rec",
            332.0,
            343.0,
            136.0,
            49.0,
            true,
        ),
        RetailButtonSpec::push_txr(
            CMD_CANCEL,
            UiPackId::Load,
            "r\\canc",
            332.0,
            465.0,
            136.0,
            49.0,
            false,
        ),
    ]
}

pub(super) fn exit_buttons() -> [RetailButtonSpec; 2] {
    [
        RetailButtonSpec::push_txr(
            153,
            UiPackId::Load,
            "e\\ok",
            290.0,
            304.0,
            75.0,
            49.0,
            false,
        ),
        RetailButtonSpec::push_txr(
            154,
            UiPackId::Load,
            "e\\canc",
            381.0,
            304.0,
            129.0,
            49.0,
            false,
        ),
    ]
}

pub(super) fn esc_save_buttons() -> [RetailButtonSpec; 3] {
    [
        RetailButtonSpec::push_txr(
            173,
            UiPackId::Esc16,
            "m_16\\save",
            24.0,
            679.0,
            130.0,
            30.0,
            false,
        ),
        RetailButtonSpec::push_txr(
            282,
            UiPackId::Esc16,
            "m_16\\delgame",
            24.0,
            724.0,
            130.0,
            30.0,
            true,
        ),
        RetailButtonSpec::push_txr(
            172,
            UiPackId::Esc16,
            "m_16\\nsave",
            24.0,
            769.0,
            130.0,
            30.0,
            false,
        ),
    ]
}

pub(super) fn esc_load_buttons() -> [RetailButtonSpec; 3] {
    [
        RetailButtonSpec::push_txr(
            CMD_LOAD_SAVE,
            UiPackId::Esc16,
            "m_16\\load",
            24.0,
            679.0,
            130.0,
            30.0,
            true,
        ),
        RetailButtonSpec::push_txr(
            282,
            UiPackId::Esc16,
            "m_16\\delgame",
            24.0,
            724.0,
            130.0,
            30.0,
            true,
        ),
        RetailButtonSpec::push_txr(
            172,
            UiPackId::Esc16,
            "m_16\\nsave",
            24.0,
            769.0,
            130.0,
            30.0,
            false,
        ),
    ]
}

pub(super) fn esc_leave_buttons() -> [RetailButtonSpec; 3] {
    [
        RetailButtonSpec::push_txr(
            170,
            UiPackId::Esc16,
            "m_16\\exsave",
            18.0,
            564.0,
            150.0,
            30.0,
            false,
        ),
        RetailButtonSpec::push_txr(
            171,
            UiPackId::Esc16,
            "m_16\\exnsave",
            18.0,
            614.0,
            150.0,
            30.0,
            false,
        ),
        RetailButtonSpec::push_txr(
            172,
            UiPackId::Esc16,
            "m_16\\excanc",
            18.0,
            664.0,
            150.0,
            30.0,
            false,
        ),
    ]
}

pub(super) fn esc_opt_buttons() -> [RetailButtonSpec; 2] {
    [
        RetailButtonSpec::push_txr(
            184,
            UiPackId::Esc16,
            "m_16\\ok",
            21.0,
            762.0,
            55.0,
            30.0,
            false,
        ),
        RetailButtonSpec::push_txr(
            CMD_CANCEL,
            UiPackId::Esc16,
            "m_16\\canc",
            77.0,
            762.0,
            80.0,
            30.0,
            false,
        ),
    ]
}

pub(super) fn esc_agear_button() -> RetailButtonSpec {
    RetailButtonSpec::check_txr(
        178,
        UiPackId::Esc16,
        "m_16\\agear",
        141.0,
        700.0,
        22.0,
        22.0,
        false,
    )
}

pub(super) fn esc_sound_sliders() -> [RetailSliderSpec; 4] {
    [
        RetailSliderSpec::esc_menu(180, "m_16\\voll", "m_16\\volr", 22.0, 489.0, 140.0),
        RetailSliderSpec::esc_menu(181, "m_16\\musl", "m_16\\musr", 22.0, 559.0, 140.0),
        RetailSliderSpec::esc_menu(182, "m_16\\engl", "m_16\\engr", 22.0, 629.0, 140.0),
        RetailSliderSpec::esc_menu(183, "m_16\\skidl", "m_16\\skidr", 22.0, 699.0, 140.0),
    ]
}

pub(super) fn esc_ctrl_sliders() -> [RetailSliderSpec; 3] {
    [
        RetailSliderSpec::esc_menu(175, "m_16\\sensl", "m_16\\sensr", 22.0, 511.0, 140.0),
        RetailSliderSpec::esc_menu(176, "m_16\\centerl", "m_16\\centerr", 22.0, 581.0, 140.0),
        RetailSliderSpec::esc_menu(177, "m_16\\forcel", "m_16\\forcer", 22.0, 651.0, 140.0),
    ]
}

pub(super) fn get_esc_sound_slider(options: &UiOptions, id: i32) -> i16 {
    match id {
        180 => options.sfx_vol,
        181 => options.music_vol,
        182 => options.engine_vol,
        _ => options.skid_vol,
    }
}

pub(super) fn apply_esc_sound_slider(options: &mut UiOptions, id: i32, value: i16) {
    let v = value.clamp(0, 100);
    match id {
        180 => {
            options.sfx_vol = v;
            options.master_volume = f32::from(v) / 100.0;
        }
        181 => {
            options.music_vol = v;
            options.music_enabled = v >= 5;
        }
        182 => options.engine_vol = v,
        183 => options.skid_vol = v,
        _ => {}
    }
}
