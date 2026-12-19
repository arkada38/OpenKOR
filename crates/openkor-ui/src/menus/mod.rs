//! 1:1 Retail Front-End Menus (`LOAD.RES`, `800×600` 4:3), Loading Screen (`COMMON/ind16.RES`),
//! and ESC Pause Menus (`COMMON/esc16.RES`, left-anchored sidebar over `GrabbedBackdrop`).
//!
//! Ported directly from `src/truck/startup.cpp`, `src/truck/game_shell.cpp`, and
//! `src/engine/framework.cpp` using verified retail coordinates, asset packs, fonts,
//! `.pl1`/`.mvp` `72×54` thumbnails, and `MessTable` tooltips.

mod draw;
mod graphics_panel;
mod nav;
mod pointer;
mod saves;
mod screen;
mod specs;

#[cfg(test)]
mod tests;

pub use graphics_panel::{CMD_ESC_GRAPHICS, GFX_ROW_COUNT, GFX_VISIBLE_ROWS};
pub use saves::{
    SaveEntry, SaveThumbnailPreview, list_pl1_drivers, list_pl1_saves, list_replays,
    read_pl1_avatar,
};
pub use screen::{
    DriverFocus, EscLeaveTarget, MP_VEHICLE_MASK_NAMES, MenuPointerState, MpPopupKind,
    OpenKorGraphicsOrigin, RecordsFocus, SinglePlayerFocus, UiScreen, sanitize_driver_name,
};
pub use specs::{
    CMD_CANCEL, CMD_CONTROLS, CMD_DEMO, CMD_DRIVER, CMD_ESC_911, CMD_ESC_CONTROLS, CMD_ESC_EXITSYS,
    CMD_ESC_MAIN, CMD_ESC_RESTART, CMD_ESC_SAVE, CMD_ESC_SOUND, CMD_EXIT, CMD_GRAPHICS,
    CMD_LOAD_SAVE, CMD_MULTIPLAYER, CMD_NEW_GAME, CMD_RECORDS, CMD_SINGLE_PLAYER,
    CONTROLS_GRID_ROWS, DEFAULT_GAMEPAD_KEYS, DEFAULT_RETAIL_KEYS, esc_sidebar_transform,
    vk_to_retail_key_name,
};
