use crate::draw_list::{TextAlign, UiColor, UiDrawList, UiFontId, UiImageRef, UiPackId, UiRect};
use crate::input::UiOptions;
use crate::mess::MessTable;
use crate::widgets::{
    CursorContext, ListScrollSkin, RetailButtonSpec, TooltipTracker, draw_retail_cursor,
};
use std::sync::Arc;

use super::screen::{
    DriverFocus, MP_VEHICLE_MASK_NAMES, MenuPointerState, MpPopupKind, RecordsFocus,
    SinglePlayerFocus, UiScreen,
};
use super::specs::{
    CMD_CANCEL, CMD_LOAD_SAVE, CMD_NEW_GAME, CONTROLS_GRID_ROWS, DRIVER_LIST_SB_RECT,
    DRIVER_LIST_TEXT_RECT, ESC_LOAD_LIST_RECT, ESC_LOAD_SB_RECT, ESC_MAIN_BUTTONS,
    ESC_SAVE_EDIT_RECT, ESC_SAVE_LIST_RECT, ESC_SAVE_SB_RECT, MAIN_RING_BUTTONS, MP_CONN_LIST_RECT,
    MP_CONN_SB_RECT, MP_POPUP_ADDR_EDIT_RECT, MP_POPUP_FRAME_X, MP_POPUP_FRAME_Y, POPUP_OK_RECT,
    RECORDS_LIST_SB_RECT, RECORDS_LIST_TEXT_RECT, SP_LIST_SB_RECT, SP_LIST_TEXT_RECT,
    controls_buttons, controls_grid_hit, driver_buttons, esc_agear_button, esc_ctrl_sliders,
    esc_leave_buttons, esc_load_buttons, esc_opt_buttons, esc_save_buttons, esc_sidebar_transform,
    esc_sound_sliders, exit_buttons, gamepad_binding_label, get_esc_sound_slider, graphics_buttons,
    graphics_sliders, is_mp_esc_disabled, mp_connect_buttons, mp_esc_buttons, mp_host_buttons,
    mp_host_sliders, mp_popup_buttons, mp_setup_buttons, records_buttons, scale_rect, sp_buttons,
    sp_sliders, vk_to_controls_cp1251_bytes,
};

struct MenuDrawCtx<'a> {
    dl: &'a mut UiDrawList,
    options: &'a UiOptions,
    mess: &'a MessTable,
    ptr: &'a MenuPointerState,
    tooltip: &'a TooltipTracker,
    cw: f32,
    ch: f32,
    hovered_id: Option<i32>,
}

impl UiScreen {
    /// Emits exact 1:1 retail draw commands for the active menu screen into `dl`.
    pub fn draw(
        &self,
        dl: &mut UiDrawList,
        options: &UiOptions,
        mess: &MessTable,
        ptr: &MenuPointerState,
        tooltip: &TooltipTracker,
    ) {
        let (cw, ch) = dl.canvas.size();
        let (lx, ly) = ptr.pos;
        let hovered_id = self.hovered_control_id(lx, ly, cw, ch);
        let ctx = MenuDrawCtx {
            dl,
            options,
            mess,
            ptr,
            tooltip,
            cw,
            ch,
            hovered_id,
        };

        match self {
            Self::MainMenu { .. }
            | Self::SinglePlayer { .. }
            | Self::DriverChoice { .. }
            | Self::ExitConfirm { .. }
            | Self::Loading { .. } => self.draw_front_end_core(ctx),
            Self::GraphicsOptions { .. } | Self::Controls { .. } | Self::Records { .. } => {
                self.draw_options_and_records(ctx);
            }
            Self::Multiplayer { .. }
            | Self::MpHost { .. }
            | Self::MpPopup { .. }
            | Self::MpConnect { .. }
            | Self::MpEscMenu { .. } => self.draw_multiplayer(ctx),
            Self::EscMenu { .. }
            | Self::EscSave { .. }
            | Self::EscLoad { .. }
            | Self::EscLeaveConfirm { .. }
            | Self::EscSound { .. }
            | Self::EscControls { .. } => self.draw_esc_pause(ctx),
            Self::InGame => {}
        }
    }

    fn draw_front_end_core(&self, ctx: MenuDrawCtx<'_>) {
        let MenuDrawCtx {
            dl,
            options,
            mess,
            ptr,
            tooltip,
            cw,
            ch,
            hovered_id,
        } = ctx;
        match self {
            Self::MainMenu {
                selected_ring,
                notice,
            } => {
                dl.image_rect(
                    UiImageRef::load("m\\back_main.txr"),
                    UiRect::new(0.0, 0.0, 800.0, 600.0),
                    None,
                    UiColor::WHITE,
                    false,
                    false,
                );
                draw_front_end_ring(
                    dl,
                    ptr,
                    hovered_id,
                    notice.is_none().then_some(*selected_ring),
                );
                if let Some(msg) = notice {
                    draw_front_end_popup(dl, msg, ptr, hovered_id);
                }
                tooltip.draw_tooltip(dl, mess, CursorContext::FrontEnd, ptr.pos, cw, 1.0);
                draw_retail_cursor(
                    dl,
                    CursorContext::FrontEnd,
                    ptr.pos,
                    hovered_id.is_some(),
                    1.0,
                );
            }
            Self::SinglePlayer {
                saves,
                list,
                focus,
                nav_row,
                ..
            } => {
                dl.image_rect(
                    UiImageRef::load("s\\backSing.txr"),
                    UiRect::new(0.0, 0.0, 800.0, 600.0),
                    None,
                    UiColor::WHITE,
                    false,
                    false,
                );
                // Illuminated sub-panel background matching `VideoOptions_Construct` `styles[1]`
                match focus {
                    SinglePlayerFocus::NewGame => {
                        dl.image_rect(
                            UiImageRef::load("s\\backSingNew.txr"),
                            UiRect::new(300.0, 92.0, 340.0, 260.0),
                            None,
                            UiColor::WHITE,
                            false,
                            false,
                        );
                    }
                    SinglePlayerFocus::LoadGame => {
                        dl.image_rect(
                            UiImageRef::load("s\\backSingLoad.txr"),
                            UiRect::new(300.0, 353.0, 340.0, 129.0),
                            None,
                            UiColor::WHITE,
                            false,
                            false,
                        );
                    }
                }
                draw_front_end_ring(dl, ptr, hovered_id, Some(4));

                for btn in sp_buttons() {
                    let checked = match btn.id {
                        111 => options.sp.arcade,
                        112 => !options.sp.arcade,
                        273 => options.sp.start_car,
                        274 => !options.sp.start_car,
                        _ => false,
                    };
                    let disabled = btn.id == CMD_LOAD_SAVE && saves.is_empty();
                    let kb_hov = !disabled
                        && ((*focus == SinglePlayerFocus::NewGame
                            && ((btn.id == CMD_NEW_GAME && *nav_row == 0)
                                || (*nav_row == 1 && checked && matches!(btn.id, 111 | 112))
                                || (*nav_row == 5 && checked && matches!(btn.id, 273 | 274))
                                || (btn.id == CMD_CANCEL && *nav_row == 6)))
                            || (*focus == SinglePlayerFocus::LoadGame && btn.id == CMD_LOAD_SAVE));
                    btn.draw(
                        dl,
                        btn.rect,
                        hovered_id == Some(btn.id) || kb_hov,
                        ptr.pressed_button_id == Some(btn.id),
                        checked,
                        disabled,
                    );
                }
                for sl in sp_sliders() {
                    let v = match sl.id {
                        113 => options.sp.traffic,
                        114 => options.sp.day_length,
                        _ => options.sp.weather,
                    };
                    let held_dir = ptr
                        .held_slider_arrow
                        .filter(|h| h.slider_id == sl.id)
                        .map(|h| h.dir);
                    let kb_focused = *focus == SinglePlayerFocus::NewGame
                        && matches!((sl.id, *nav_row), (113, 2) | (114, 3) | (115, 4));
                    sl.draw(
                        dl,
                        v,
                        ptr.pos,
                        ptr.dragging_slider_id == Some(sl.id),
                        held_dir,
                        kb_focused,
                        1.0,
                        0.0,
                        0.0,
                    );
                }

                // Saved games ListBox + 72×54 `cont` thumbnail at (487, 390) + timestamp at (490, 464)
                list.draw(
                    dl,
                    SP_LIST_TEXT_RECT,
                    SP_LIST_SB_RECT,
                    ListScrollSkin::FrontEndMasks,
                    UiFontId::MenuFon,
                    UiFontId::MenuFon,
                    UiColor::MENU_TEXT,
                    UiColor::MENU_TEXT_SELECTED,
                    ptr.pos,
                    ptr.held_list_arrow_dir(list.id),
                    false,
                    1.0,
                );
                if let Some(entry) = saves.get(list.selected)
                    && let Some(th) = &entry.thumbnail
                {
                    dl.indexed_image(
                        th.key,
                        th.width,
                        th.height,
                        UiPackId::Load,
                        Arc::clone(&th.pixels),
                        UiRect::new(487.0, 390.0, 72.0, 54.0),
                    );
                    dl.text_retail(
                        UiFontId::MenuFon,
                        490.0,
                        464.0,
                        1.0,
                        UiColor::RETAIL_RED,
                        TextAlign::Left,
                        None,
                        th.timestamp.as_str(),
                    );
                }
                tooltip.draw_tooltip(dl, mess, CursorContext::FrontEnd, ptr.pos, cw, 1.0);
                draw_retail_cursor(
                    dl,
                    CursorContext::FrontEnd,
                    ptr.pos,
                    hovered_id.is_some(),
                    1.0,
                );
            }
            Self::DriverChoice {
                edit,
                list,
                logo_idx,
                photo_idx,
                focus,
                nav_row,
                ..
            } => {
                dl.image_rect(
                    UiImageRef::load("d\\backDriv.txr"),
                    UiRect::new(0.0, 0.0, 800.0, 600.0),
                    None,
                    UiColor::WHITE,
                    false,
                    false,
                );
                match focus {
                    DriverFocus::CurrentDriver => {
                        dl.image_rect(
                            UiImageRef::load("d\\backDrivCurr.msk"),
                            UiRect::new(295.0, 100.0, 344.0, 258.0),
                            None,
                            UiColor::WHITE,
                            true,
                            false,
                        );
                    }
                    DriverFocus::RecentList => {
                        dl.image_rect(
                            UiImageRef::load("d\\backDrivRcnt.msk"),
                            UiRect::new(295.0, 310.0, 344.0, 160.0),
                            None,
                            UiColor::WHITE,
                            true,
                            false,
                        );
                    }
                }
                draw_front_end_ring(dl, ptr, hovered_id, Some(6));

                // Retail portraits (`Shell_51bf40`): `d\logo1..8.msk` at (342, 129), `d\photo01..51.msk` at (450, 219)
                dl.image_rect(
                    UiImageRef::load(format!("d\\logo{}.msk", (*logo_idx).clamp(0, 7) + 1)),
                    UiRect::new(342.0, 129.0, 116.0, 116.0),
                    None,
                    UiColor::WHITE,
                    true,
                    false,
                );
                dl.image_rect(
                    UiImageRef::load(format!("d\\photo{:02}.msk", (*photo_idx).clamp(0, 50) + 1)),
                    UiRect::new(450.0, 219.0, 116.0, 116.0),
                    None,
                    UiColor::WHITE,
                    true,
                    false,
                );
                for btn in driver_buttons() {
                    let disabled = btn.id == 127 && list.items.len() <= 1;
                    let kb_hov = !disabled
                        && ((*nav_row == 1 && (btn.id == 128 || btn.id == 129))
                            || (*nav_row == 2 && (btn.id == 130 || btn.id == 131))
                            || (*nav_row == 4 && btn.id == 127));
                    btn.draw(
                        dl,
                        btn.rect,
                        hovered_id == Some(btn.id) || kb_hov,
                        ptr.pressed_button_id == Some(btn.id),
                        false,
                        disabled,
                    );
                }
                edit.draw(
                    dl,
                    UiRect::new(313.0, 270.0, 96.0, 18.0),
                    UiFontId::MenuFon,
                    if edit.focused {
                        UiColor::MENU_TEXT_SELECTED
                    } else {
                        UiColor::MENU_TEXT
                    },
                    tooltip.ui_time_ms,
                    1.0,
                );
                list.draw(
                    dl,
                    DRIVER_LIST_TEXT_RECT,
                    DRIVER_LIST_SB_RECT,
                    ListScrollSkin::FrontEndMasks,
                    UiFontId::MenuFon,
                    UiFontId::MenuFon,
                    UiColor::MENU_TEXT,
                    UiColor::MENU_TEXT_SELECTED,
                    ptr.pos,
                    ptr.held_list_arrow_dir(list.id),
                    false,
                    1.0,
                );
                tooltip.draw_tooltip(dl, mess, CursorContext::FrontEnd, ptr.pos, cw, 1.0);
                draw_retail_cursor(
                    dl,
                    CursorContext::FrontEnd,
                    ptr.pos,
                    hovered_id.is_some(),
                    1.0,
                );
            }
            Self::ExitConfirm { selected } => {
                dl.image_rect(
                    UiImageRef::load("e\\backExit.txr"),
                    UiRect::new(0.0, 0.0, 800.0, 600.0),
                    None,
                    UiColor::WHITE,
                    false,
                    false,
                );
                dl.image_rect(
                    UiImageRef::load("e\\backExitDoit.txr"),
                    UiRect::new(155.0, 229.0, 490.0, 345.0),
                    None,
                    UiColor::WHITE,
                    false,
                    false,
                );
                draw_front_end_ring(dl, ptr, hovered_id, Some(7));
                for (i, btn) in exit_buttons().iter().enumerate() {
                    let is_hov = hovered_id == Some(btn.id) || *selected == i;
                    btn.draw(
                        dl,
                        btn.rect,
                        is_hov,
                        ptr.pressed_button_id == Some(btn.id),
                        false,
                        false,
                    );
                }
                tooltip.draw_tooltip(dl, mess, CursorContext::FrontEnd, ptr.pos, cw, 1.0);
                draw_retail_cursor(
                    dl,
                    CursorContext::FrontEnd,
                    ptr.pos,
                    hovered_id.is_some(),
                    1.0,
                );
            }
            Self::Loading { progress } => {
                // Retail `Loading_Step` (`COMMON/ind16.RES`): `m16\loadpix.txr` (1600×1200)
                // cover-fitted to fill the viewport without bars or distortion, plus
                // `m16\loadrunner.txr` (1600×97 at source y = 552) spanning the visible width.
                const SRC_W: f32 = 1600.0;
                const SRC_H: f32 = 1200.0;
                const RUNNER_Y: f32 = 552.0;
                const RUNNER_H: f32 = 97.0;

                let vw = cw.max(1.0);
                let vh = ch.max(1.0);
                let scale = (vw / SRC_W).max(vh / SRC_H);
                let vis_w = (vw / scale).min(SRC_W);
                let vis_h = (vh / scale).min(SRC_H);
                let src_x = ((SRC_W - vis_w) * 0.5).max(0.0);
                let src_y = ((SRC_H - vis_h) * 0.5).max(0.0);

                dl.image_rect(
                    UiImageRef::ind16("m16\\loadpix.txr"),
                    UiRect::new(0.0, 0.0, vw, vh),
                    Some(UiRect::new(src_x, src_y, vis_w, vis_h)),
                    UiColor::WHITE,
                    false,
                    false,
                );
                let frac = if progress.is_finite() {
                    progress.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let dst_w = vw * frac;
                if dst_w >= 1.0 {
                    dl.image_rect(
                        UiImageRef::ind16("m16\\loadrunner.txr"),
                        UiRect::new(0.0, (RUNNER_Y - src_y) * scale, dst_w, RUNNER_H * scale),
                        Some(UiRect::new(src_x, 0.0, vis_w * frac, RUNNER_H)),
                        UiColor::WHITE,
                        false,
                        false,
                    );
                }
            }
            _ => unreachable!("routed by UiScreen::draw"),
        }
    }

    fn draw_options_and_records(&self, ctx: MenuDrawCtx<'_>) {
        let MenuDrawCtx {
            dl,
            options,
            mess,
            ptr,
            tooltip,
            cw,
            hovered_id,
            ..
        } = ctx;
        match self {
            Self::GraphicsOptions { selected, .. } => {
                dl.image_rect(
                    UiImageRef::load("g\\backGraf.txr"),
                    UiRect::new(0.0, 0.0, 800.0, 600.0),
                    None,
                    UiColor::WHITE,
                    false,
                    false,
                );
                dl.image_rect(
                    UiImageRef::load("g\\backGrafOpt.txr"),
                    UiRect::new(310.0, 218.0, 329.0, 302.0),
                    None,
                    UiColor::WHITE,
                    false,
                    false,
                );
                draw_front_end_ring(dl, ptr, hovered_id, Some(0));
                for btn in graphics_buttons() {
                    let checked = match btn.id {
                        135 => options.gfx_res_flag == 16,
                        136 => options.gfx_res_flag == 32,
                        137 => options.gfx_res_flag == 48,
                        138 => options.gfx_res_flag == 64,
                        _ => false,
                    };
                    let disabled = btn.id == 133 || btn.id == 134;
                    let kb_hov = !disabled
                        && ((*selected == 0 && checked && matches!(btn.id, 135..=138))
                            || (*selected == 3 && btn.id == 132)
                            || (*selected == 4 && btn.id == CMD_CANCEL));
                    btn.draw(
                        dl,
                        btn.rect,
                        hovered_id == Some(btn.id) || kb_hov,
                        ptr.pressed_button_id == Some(btn.id),
                        checked,
                        disabled,
                    );
                }
                // Retail `Shell_516b10`: adapter label centered in [329, 584] at y = 257 in `large.fon`
                dl.text_retail(
                    UiFontId::LargeFon,
                    456.0,
                    257.0,
                    1.0,
                    UiColor::WHITE,
                    TextAlign::Center,
                    Some(250.0),
                    "wgpu Hardware",
                );
                for sl in graphics_sliders() {
                    let v = if sl.id == 140 {
                        options.gfx_quality
                    } else {
                        options.gfx_detail
                    };
                    let held_dir = ptr
                        .held_slider_arrow
                        .filter(|h| h.slider_id == sl.id)
                        .map(|h| h.dir);
                    let kb_focused =
                        (*selected == 1 && sl.id == 140) || (*selected == 2 && sl.id == 141);
                    sl.draw(
                        dl,
                        v,
                        ptr.pos,
                        ptr.dragging_slider_id == Some(sl.id),
                        held_dir,
                        kb_focused,
                        1.0,
                        0.0,
                        0.0,
                    );
                }
                tooltip.draw_tooltip(dl, mess, CursorContext::FrontEnd, ptr.pos, cw, 1.0);
                draw_retail_cursor(
                    dl,
                    CursorContext::FrontEnd,
                    ptr.pos,
                    hovered_id.is_some(),
                    1.0,
                );
            }
            Self::Controls {
                keys,
                alt_keys,
                devices,
                device_idx,
                pad_keys,
                capturing,
                selected_row,
                selected_alt,
                ..
            } => {
                dl.image_rect(
                    UiImageRef::load("c\\backCtrl.txr"),
                    UiRect::new(0.0, 0.0, 800.0, 600.0),
                    None,
                    UiColor::WHITE,
                    false,
                    false,
                );
                dl.image_rect(
                    UiImageRef::load("c\\backCtrlOpt.txr"),
                    UiRect::new(200.0, 153.0, 400.0, 330.0),
                    None,
                    UiColor::WHITE,
                    false,
                    false,
                );
                draw_front_end_ring(dl, ptr, hovered_id, Some(1));
                for btn in controls_buttons() {
                    let disabled = (btn.id == 142 && *device_idx == 0)
                        || (btn.id == 143 && *device_idx + 1 >= devices.len());
                    btn.draw(
                        dl,
                        btn.rect,
                        hovered_id == Some(btn.id),
                        ptr.pressed_button_id == Some(btn.id),
                        false,
                        disabled,
                    );
                }
                // Retail `Input_Draw`: device name centered in [299, 503] at y = 178 in `large.fon`
                let raw_dev = devices
                    .get(*device_idx)
                    .map(String::as_str)
                    .unwrap_or("Keyboard");
                let dev_label: String = if raw_dev.chars().count() > 28 {
                    let prefix: String = raw_dev.chars().take(25).collect();
                    format!("{prefix}...")
                } else {
                    raw_dev.to_owned()
                };
                dl.text_retail(
                    UiFontId::LargeFon,
                    401.0,
                    178.0,
                    1.0,
                    UiColor::WHITE,
                    TextAlign::Center,
                    Some(204.0),
                    dev_label,
                );
                // Retail 2×11 action grid at `(221, 199)`, cell `180×20`
                let blink_hide = ((tooltip.ui_time_ms / 500.0).floor() as i64) % 2 != 0;
                let hovered_hit = controls_grid_hit(ptr.pos.0, ptr.pos.1);
                for (i, &(mess_id, act_idx)) in CONTROLS_GRID_ROWS.iter().enumerate() {
                    let col = i / 11;
                    let row = i % 11;
                    let rx = 221.0 + col as f32 * 180.0;
                    let ry = 199.0 + row as f32 * 20.0;
                    let is_cap_pri = *capturing == Some((act_idx, false));
                    let is_cap_alt = *capturing == Some((act_idx, true));
                    let is_sel = *selected_row == i;
                    let is_hov_row = matches!(hovered_hit, Some((hi, _, _)) if hi == i);
                    let label = mess.get_utf8(mess_id);
                    let label_color = if is_sel || is_hov_row || is_cap_pri || is_cap_alt {
                        UiColor::MENU_TEXT_SELECTED
                    } else {
                        UiColor::MENU_TEXT
                    };
                    let pri_color = if is_cap_pri || (is_sel && (!*selected_alt || *device_idx > 0))
                    {
                        UiColor::MENU_TEXT_SELECTED
                    } else {
                        UiColor::WHITE
                    };
                    let alt_color = if is_cap_alt || (is_sel && *selected_alt && *device_idx == 0) {
                        UiColor::MENU_TEXT_SELECTED
                    } else {
                        UiColor::WHITE
                    };
                    dl.text_retail(
                        UiFontId::MenuFon,
                        rx,
                        ry + 14.0,
                        1.0,
                        label_color,
                        TextAlign::Left,
                        Some(104.0),
                        label,
                    );
                    if *device_idx > 0 {
                        if !(is_cap_pri && blink_hide) {
                            let label = gamepad_binding_label(act_idx, pad_keys[act_idx]);
                            dl.text_retail(
                                UiFontId::MenuFon,
                                rx + 107.0,
                                ry + 14.0,
                                1.0,
                                pri_color,
                                TextAlign::Left,
                                Some(68.0),
                                label,
                            );
                        }
                        continue;
                    }
                    if !(is_cap_pri && blink_hide) {
                        dl.text_bytes_retail(
                            UiFontId::MenuFon,
                            rx + 107.0,
                            ry + 14.0,
                            1.0,
                            pri_color,
                            TextAlign::Left,
                            Some(36.0),
                            vk_to_controls_cp1251_bytes(keys[act_idx]),
                        );
                    }
                    let hovered_alt = matches!(hovered_hit, Some((hi, _, true)) if hi == i);
                    if !(is_cap_alt && blink_hide) {
                        if alt_keys[act_idx] != 0 {
                            dl.text_bytes_retail(
                                UiFontId::MenuFon,
                                rx + 145.0,
                                ry + 14.0,
                                1.0,
                                alt_color,
                                TextAlign::Left,
                                Some(32.0),
                                vk_to_controls_cp1251_bytes(alt_keys[act_idx]),
                            );
                        } else if is_cap_alt || (is_sel && *selected_alt) || hovered_alt {
                            dl.text_retail(
                                UiFontId::MenuFon,
                                rx + 145.0,
                                ry + 14.0,
                                1.0,
                                alt_color,
                                TextAlign::Left,
                                Some(32.0),
                                "_",
                            );
                        }
                    }
                }
                tooltip.draw_tooltip(dl, mess, CursorContext::FrontEnd, ptr.pos, cw, 1.0);
                draw_retail_cursor(
                    dl,
                    CursorContext::FrontEnd,
                    ptr.pos,
                    hovered_id.is_some(),
                    1.0,
                );
            }
            Self::Records {
                replays,
                list,
                record_enabled,
                film_edit,
                focus,
                notice,
            } => {
                dl.image_rect(
                    UiImageRef::load("r\\backRcrd.txr"),
                    UiRect::new(0.0, 0.0, 800.0, 600.0),
                    None,
                    UiColor::WHITE,
                    false,
                    false,
                );
                match focus {
                    RecordsFocus::Replay => {
                        dl.image_rect(
                            UiImageRef::load("r\\backRcrdReplay.txr"),
                            UiRect::new(300.0, 141.0, 340.0, 199.0),
                            None,
                            UiColor::WHITE,
                            false,
                            false,
                        );
                    }
                    RecordsFocus::Record => {
                        dl.image_rect(
                            UiImageRef::load("r\\backRcrdRec.txr"),
                            UiRect::new(300.0, 341.0, 340.0, 122.0),
                            None,
                            UiColor::WHITE,
                            false,
                            false,
                        );
                    }
                }
                draw_front_end_ring(dl, ptr, hovered_id, Some(3));
                for btn in records_buttons() {
                    let checked = btn.id == 146 && *record_enabled;
                    let disabled = (btn.id == 145 || btn.id == 281) && replays.is_empty();
                    btn.draw(
                        dl,
                        btn.rect,
                        hovered_id == Some(btn.id),
                        ptr.pressed_button_id == Some(btn.id),
                        checked,
                        disabled,
                    );
                }
                list.draw(
                    dl,
                    RECORDS_LIST_TEXT_RECT,
                    RECORDS_LIST_SB_RECT,
                    ListScrollSkin::FrontEndMasks,
                    UiFontId::MenuFon,
                    UiFontId::MenuFon,
                    UiColor::MENU_TEXT,
                    UiColor::MENU_TEXT_SELECTED,
                    ptr.pos,
                    ptr.held_list_arrow_dir(list.id),
                    false,
                    1.0,
                );
                if let Some((_, Some(th))) = replays.get(list.selected) {
                    dl.indexed_image(
                        th.key,
                        th.width,
                        th.height,
                        UiPackId::Load,
                        Arc::clone(&th.pixels),
                        UiRect::new(478.0, 203.0, 72.0, 54.0),
                    );
                    dl.text_retail(
                        UiFontId::MenuFon,
                        483.0,
                        276.0,
                        1.0,
                        UiColor::RETAIL_RED,
                        TextAlign::Left,
                        None,
                        th.timestamp.as_str(),
                    );
                }
                film_edit.draw(
                    dl,
                    UiRect::new(341.0, 403.0, 125.0, 18.0),
                    UiFontId::MenuFon,
                    if film_edit.focused {
                        UiColor::MENU_TEXT_SELECTED
                    } else {
                        UiColor::MENU_TEXT
                    },
                    tooltip.ui_time_ms,
                    1.0,
                );
                if let Some(msg) = notice {
                    draw_front_end_popup(dl, msg, ptr, hovered_id);
                }
                tooltip.draw_tooltip(dl, mess, CursorContext::FrontEnd, ptr.pos, cw, 1.0);
                draw_retail_cursor(
                    dl,
                    CursorContext::FrontEnd,
                    ptr.pos,
                    hovered_id.is_some(),
                    1.0,
                );
            }
            _ => unreachable!("routed by UiScreen::draw"),
        }
    }

    fn draw_multiplayer(&self, ctx: MenuDrawCtx<'_>) {
        let MenuDrawCtx {
            dl,
            options,
            mess,
            ptr,
            tooltip,
            cw,
            ch,
            hovered_id,
        } = ctx;
        match self {
            Self::Multiplayer {
                conn_list,
                selected_vehicle,
                selected_color,
                nav_row,
            } => {
                dl.image_rect(
                    UiImageRef::load("n\\backMult.txr"),
                    UiRect::new(0.0, 0.0, 800.0, 600.0),
                    None,
                    UiColor::WHITE,
                    false,
                    false,
                );
                dl.image_native(
                    UiImageRef::load("n\\backMultConn.txr"),
                    310.0,
                    102.0,
                    1.0,
                    false,
                    false,
                );
                draw_front_end_ring(dl, ptr, hovered_id, Some(5));
                let veh_idx = *selected_vehicle % MP_VEHICLE_MASK_NAMES.len();
                let col_idx = *selected_color % 4;
                let mask_name = format!("n\\{}{col_idx}.msk", MP_VEHICLE_MASK_NAMES[veh_idx]);
                dl.image_native(UiImageRef::load(mask_name), 360.0, 134.0, 1.0, true, false);
                conn_list.draw(
                    dl,
                    MP_CONN_LIST_RECT,
                    MP_CONN_SB_RECT,
                    ListScrollSkin::FrontEndMasks,
                    UiFontId::MenuFon,
                    UiFontId::MenuFon,
                    UiColor::MENU_TEXT,
                    UiColor::MENU_TEXT_SELECTED,
                    ptr.pos,
                    ptr.held_list_arrow_dir(conn_list.id),
                    false,
                    1.0,
                );
                for btn in mp_setup_buttons() {
                    let nav_match = (*nav_row == 0 && (btn.id == 120 || btn.id == 121))
                        || (*nav_row == 1 && btn.id == 122)
                        || (*nav_row == 3 && btn.id == 119)
                        || (*nav_row == 4 && btn.id == 118)
                        || (*nav_row == 5 && btn.id == CMD_CANCEL);
                    btn.draw(
                        dl,
                        btn.rect,
                        hovered_id == Some(btn.id) || nav_match,
                        ptr.pressed_button_id == Some(btn.id),
                        false,
                        false,
                    );
                }
                tooltip.draw_tooltip(dl, mess, CursorContext::FrontEnd, ptr.pos, cw, 1.0);
                draw_retail_cursor(
                    dl,
                    CursorContext::FrontEnd,
                    ptr.pos,
                    hovered_id.is_some(),
                    1.0,
                );
            }
            Self::MpHost { nav_row, .. } => {
                dl.image_rect(
                    UiImageRef::load("h\\backHost.txr"),
                    UiRect::new(0.0, 0.0, 800.0, 600.0),
                    None,
                    UiColor::WHITE,
                    false,
                    false,
                );
                dl.image_native(
                    UiImageRef::load("h\\backHostNext.txr"),
                    310.0,
                    182.0,
                    1.0,
                    false,
                    false,
                );
                draw_front_end_ring(dl, ptr, hovered_id, Some(5));
                for btn in mp_host_buttons() {
                    let checked = match btn.id {
                        150 => options.mp.race_type == 0,
                        151 => options.mp.race_type == 1,
                        152 => options.mp.race_type == 2,
                        111 => options.mp.arcade,
                        112 => !options.mp.arcade,
                        _ => false,
                    };
                    let nav_match = (*nav_row == 0 && (150..=152).contains(&btn.id))
                        || (*nav_row == 1 && (btn.id == 111 || btn.id == 112))
                        || (*nav_row == 5 && btn.id == 124)
                        || (*nav_row == 6 && btn.id == CMD_CANCEL);
                    btn.draw(
                        dl,
                        btn.rect,
                        hovered_id == Some(btn.id) || nav_match,
                        ptr.pressed_button_id == Some(btn.id),
                        checked,
                        false,
                    );
                }
                for (idx, sl) in mp_host_sliders().iter().enumerate() {
                    let val = match sl.id {
                        113 => options.mp.traffic,
                        114 => options.mp.day_length,
                        _ => options.mp.weather,
                    };
                    let held_dir = ptr
                        .held_slider_arrow
                        .filter(|h| h.slider_id == sl.id)
                        .map(|h| h.dir);
                    sl.draw(
                        dl,
                        val,
                        ptr.pos,
                        ptr.dragging_slider_id == Some(sl.id),
                        held_dir,
                        *nav_row == idx + 2,
                        1.0,
                        0.0,
                        0.0,
                    );
                }
                tooltip.draw_tooltip(dl, mess, CursorContext::FrontEnd, ptr.pos, cw, 1.0);
                draw_retail_cursor(
                    dl,
                    CursorContext::FrontEnd,
                    ptr.pos,
                    hovered_id.is_some(),
                    1.0,
                );
            }
            Self::MpPopup { kind, selected_btn } => {
                dl.image_rect(
                    UiImageRef::load("m\\back_main.txr"),
                    UiRect::new(0.0, 0.0, 800.0, 600.0),
                    None,
                    UiColor::WHITE,
                    false,
                    false,
                );
                draw_front_end_ring(dl, ptr, hovered_id, Some(5));
                let mask_asset = match kind {
                    MpPopupKind::Address { .. } => "p\\MenuPopupB.msk",
                    MpPopupKind::ClientConnecting { .. } => "p\\MenuPopupA0.msk",
                    MpPopupKind::HostLobby { .. } => "p\\MenuPopupA1.msk",
                    MpPopupKind::Notice { .. } => "p\\MenuPopupA2.msk",
                    MpPopupKind::WaitOrCancel => "p\\MenuPopupA3.msk",
                };
                dl.image_native(
                    UiImageRef::load(mask_asset),
                    MP_POPUP_FRAME_X,
                    MP_POPUP_FRAME_Y,
                    1.0,
                    true,
                    false,
                );
                match kind {
                    MpPopupKind::Address { edit } => {
                        let line1 = mess.get_utf8(77);
                        let line2 = mess.get_utf8(78);
                        let line3 = mess.get_utf8(79);
                        dl.text_retail(
                            UiFontId::LargeFon,
                            400.0,
                            278.0,
                            1.0,
                            UiColor::WHITE,
                            TextAlign::Center,
                            Some(430.0),
                            if line1.is_empty() {
                                "Enter server IP address"
                            } else {
                                line1
                            },
                        );
                        if !line2.is_empty() {
                            dl.text_retail(
                                UiFontId::MenuFon,
                                400.0,
                                296.0,
                                1.0,
                                UiColor::RETAIL_YELLOW,
                                TextAlign::Center,
                                Some(430.0),
                                line2,
                            );
                        }
                        if !line3.is_empty() {
                            dl.text_retail(
                                UiFontId::MenuFon,
                                400.0,
                                314.0,
                                1.0,
                                UiColor::RETAIL_YELLOW,
                                TextAlign::Center,
                                Some(430.0),
                                line3,
                            );
                        }
                        edit.draw(
                            dl,
                            MP_POPUP_ADDR_EDIT_RECT,
                            UiFontId::MenuFon,
                            UiColor::WHITE,
                            tooltip.ui_time_ms,
                            1.0,
                        );
                    }
                    MpPopupKind::ClientConnecting { connected } => {
                        let id = if *connected { 75 } else { 74 };
                        let txt = mess.get_utf8(id);
                        dl.text_retail(
                            UiFontId::LargeFon,
                            400.0,
                            292.0,
                            1.0,
                            UiColor::WHITE,
                            TextAlign::Center,
                            Some(430.0),
                            if txt.is_empty() {
                                if *connected {
                                    "Connected. Please wait..."
                                } else {
                                    "Please wait..."
                                }
                            } else {
                                txt
                            },
                        );
                    }
                    MpPopupKind::HostLobby { players } => {
                        let hdr = mess.get_utf8(76);
                        dl.text_retail(
                            UiFontId::LargeFon,
                            400.0,
                            286.0,
                            1.0,
                            UiColor::WHITE,
                            TextAlign::Center,
                            Some(430.0),
                            if hdr.is_empty() {
                                "Waiting for players..."
                            } else {
                                hdr
                            },
                        );
                        let cols = players.len().div_ceil(2).max(1);
                        let col_w = 300.0 / cols as f32;
                        for (i, nick) in players.iter().take(8).enumerate() {
                            let x = 250.0 + (i / 2) as f32 * col_w;
                            let y = 312.0 + (i % 2) as f32 * 15.0;
                            dl.text_retail(
                                UiFontId::MenuFon,
                                x,
                                y,
                                1.0,
                                UiColor::RETAIL_YELLOW,
                                TextAlign::Left,
                                Some(col_w - 4.0),
                                nick,
                            );
                        }
                    }
                    MpPopupKind::Notice { mess_id, fallback } => {
                        let txt = mess.get_utf8(*mess_id);
                        dl.text_retail(
                            UiFontId::LargeFon,
                            400.0,
                            292.0,
                            1.0,
                            UiColor::WHITE,
                            TextAlign::Center,
                            Some(430.0),
                            if txt.is_empty() {
                                fallback.as_str()
                            } else {
                                txt
                            },
                        );
                    }
                    MpPopupKind::WaitOrCancel => {
                        let txt = mess.get_utf8(67);
                        dl.text_retail(
                            UiFontId::LargeFon,
                            400.0,
                            292.0,
                            1.0,
                            UiColor::WHITE,
                            TextAlign::Center,
                            Some(430.0),
                            if txt.is_empty() {
                                "Server not found"
                            } else {
                                txt
                            },
                        );
                    }
                }
                for (i, btn) in mp_popup_buttons(kind).iter().enumerate() {
                    let is_hov = hovered_id == Some(btn.id) || *selected_btn == i;
                    btn.draw(
                        dl,
                        btn.rect,
                        is_hov,
                        ptr.pressed_button_id == Some(btn.id),
                        false,
                        false,
                    );
                }
                tooltip.draw_tooltip(dl, mess, CursorContext::FrontEnd, ptr.pos, cw, 1.0);
                draw_retail_cursor(
                    dl,
                    CursorContext::FrontEnd,
                    ptr.pos,
                    hovered_id.is_some(),
                    1.0,
                );
            }
            Self::MpConnect {
                is_host,
                players,
                selected_btn,
            } => {
                let (s, ox, oy) = esc_sidebar_transform(ch);
                if *is_host {
                    let bar_h = crate::hud::top_dash_bar_layout_ex(cw, ch, options.top_hud).bar_h;
                    dl.set_scissor(Some(UiRect::new(0.0, bar_h, cw, (ch - bar_h).max(1.0))));
                    dl.image_rect(
                        UiImageRef::esc16("m_16\\BackConnect.txr"),
                        UiRect::new(ox, oy, 225.0 * s, 1200.0 * s),
                        None,
                        UiColor::WHITE,
                        false,
                        false,
                    );
                    let ready_s = {
                        let t = mess.get_utf8(98);
                        if t.is_empty() { "Ready" } else { t }
                    };
                    let not_ready_s = {
                        let t = mess.get_utf8(99);
                        if t.is_empty() { "Loading" } else { t }
                    };
                    for (row, (nick, ready)) in players.iter().take(8).enumerate() {
                        let y = oy + (538.0 + row as f32 * 13.0) * s;
                        dl.text_retail(
                            UiFontId::Matrix1Fon,
                            ox + 60.0 * s,
                            y,
                            s,
                            UiColor::WHITE,
                            TextAlign::Left,
                            Some(67.0 * s),
                            nick,
                        );
                        dl.text_retail(
                            UiFontId::Matrix1Fon,
                            ox + 131.0 * s,
                            y,
                            s,
                            if *ready {
                                UiColor::RETAIL_YELLOW
                            } else {
                                UiColor::WHITE
                            },
                            TextAlign::Left,
                            None,
                            if *ready { ready_s } else { not_ready_s },
                        );
                    }
                    for (i, btn) in mp_connect_buttons().iter().enumerate() {
                        let is_hov = hovered_id == Some(btn.id) || *selected_btn == i;
                        btn.draw(
                            dl,
                            scale_rect(btn.rect, s, ox, oy),
                            is_hov,
                            ptr.pressed_button_id == Some(btn.id),
                            false,
                            false,
                        );
                    }
                    dl.set_scissor(None);
                    tooltip.draw_tooltip(dl, mess, CursorContext::InGameModal, ptr.pos, cw, s);
                    draw_retail_cursor(
                        dl,
                        CursorContext::InGameModal,
                        ptr.pos,
                        hovered_id.is_some(),
                        s,
                    );
                } else {
                    let msg = mess.get_utf8(8);
                    dl.text_retail(
                        UiFontId::Matrix1Fon,
                        cw * 0.5,
                        ch * 0.5,
                        s,
                        UiColor::RETAIL_YELLOW,
                        TextAlign::Center,
                        Some(cw * 0.8),
                        if msg.is_empty() {
                            "Waiting for host to start..."
                        } else {
                            msg
                        },
                    );
                }
            }
            Self::MpEscMenu { selected, is_host } => {
                let (s, ox, oy) = esc_sidebar_transform(ch);
                let bar_h = crate::hud::top_dash_bar_layout_ex(cw, ch, options.top_hud).bar_h;
                dl.set_scissor(Some(UiRect::new(0.0, bar_h, cw, (ch - bar_h).max(1.0))));
                dl.image_rect(
                    UiImageRef::esc16("m_16\\BackEscMain.txr"),
                    UiRect::new(ox, oy, 215.0 * s, 1200.0 * s),
                    None,
                    UiColor::WHITE,
                    false,
                    false,
                );
                let enabled_btns = mp_esc_buttons(*is_host);
                let selected_id = enabled_btns.get(*selected).map(|b| b.id);
                for btn in &ESC_MAIN_BUTTONS {
                    let disabled = is_mp_esc_disabled(btn.id, *is_host);
                    let is_hov =
                        !disabled && (hovered_id == Some(btn.id) || selected_id == Some(btn.id));
                    btn.draw(
                        dl,
                        scale_rect(btn.rect, s, ox, oy),
                        is_hov,
                        !disabled && ptr.pressed_button_id == Some(btn.id),
                        false,
                        disabled,
                    );
                }
                dl.set_scissor(None);
                tooltip.draw_tooltip(dl, mess, CursorContext::InGameModal, ptr.pos, cw, s);
                draw_retail_cursor(
                    dl,
                    CursorContext::InGameModal,
                    ptr.pos,
                    hovered_id.is_some(),
                    s,
                );
            }
            _ => unreachable!("routed by UiScreen::draw"),
        }
    }

    fn draw_esc_pause(&self, ctx: MenuDrawCtx<'_>) {
        let MenuDrawCtx {
            dl,
            options,
            mess,
            ptr,
            tooltip,
            cw,
            ch,
            hovered_id,
        } = ctx;
        match self {
            Self::EscMenu { selected } => {
                let (s, ox, oy) = esc_sidebar_transform(ch);
                let bar_h = crate::hud::top_dash_bar_layout_ex(cw, ch, options.top_hud).bar_h;
                dl.set_scissor(Some(UiRect::new(0.0, bar_h, cw, (ch - bar_h).max(1.0))));
                dl.image_rect(
                    UiImageRef::esc16("m_16\\BackEscMain.txr"),
                    UiRect::new(ox, oy, 215.0 * s, 1200.0 * s),
                    None,
                    UiColor::WHITE,
                    false,
                    false,
                );
                for (i, btn) in ESC_MAIN_BUTTONS.iter().enumerate() {
                    let is_hov = hovered_id == Some(btn.id) || *selected == i;
                    btn.draw(
                        dl,
                        scale_rect(btn.rect, s, ox, oy),
                        is_hov,
                        ptr.pressed_button_id == Some(btn.id),
                        false,
                        false,
                    );
                }
                dl.set_scissor(None);
                tooltip.draw_tooltip(dl, mess, CursorContext::InGameModal, ptr.pos, cw, s);
                draw_retail_cursor(
                    dl,
                    CursorContext::InGameModal,
                    ptr.pos,
                    hovered_id.is_some(),
                    s,
                );
            }
            Self::EscSave {
                edit,
                list,
                focus_btn,
                ..
            } => {
                let (s, ox, oy) = esc_sidebar_transform(ch);
                let bar_h = crate::hud::top_dash_bar_layout_ex(cw, ch, options.top_hud).bar_h;
                dl.set_scissor(Some(UiRect::new(0.0, bar_h, cw, (ch - bar_h).max(1.0))));
                dl.image_rect(
                    UiImageRef::esc16("m_16\\BackEscSave.txr"),
                    UiRect::new(ox, oy, 215.0 * s, 1200.0 * s),
                    None,
                    UiColor::WHITE,
                    false,
                    false,
                );
                edit.draw(
                    dl,
                    scale_rect(ESC_SAVE_EDIT_RECT, s, ox, oy),
                    UiFontId::Matrix1Fon,
                    UiColor::WHITE,
                    tooltip.ui_time_ms,
                    s,
                );
                list.draw(
                    dl,
                    scale_rect(ESC_SAVE_LIST_RECT, s, ox, oy),
                    scale_rect(ESC_SAVE_SB_RECT, s, ox, oy),
                    ListScrollSkin::EscTextures,
                    UiFontId::Matrix1Fon,
                    UiFontId::Matrix2Fon,
                    UiColor::WHITE,
                    UiColor::WHITE,
                    ptr.pos,
                    ptr.held_list_arrow_dir(list.id),
                    ptr.dragging_list_id == Some(list.id),
                    s,
                );
                dl.set_scissor(Some(UiRect::new(0.0, bar_h, cw, (ch - bar_h).max(1.0))));
                for (bi, btn) in esc_save_buttons().into_iter().enumerate() {
                    let disabled = btn.id == 282 && list.items.is_empty();
                    let kb_hov = !disabled && *focus_btn == Some(bi);
                    btn.draw(
                        dl,
                        scale_rect(btn.rect, s, ox, oy),
                        hovered_id == Some(btn.id) || kb_hov,
                        ptr.pressed_button_id == Some(btn.id),
                        false,
                        disabled,
                    );
                }
                dl.set_scissor(None);
                tooltip.draw_tooltip(dl, mess, CursorContext::InGameModal, ptr.pos, cw, s);
                draw_retail_cursor(
                    dl,
                    CursorContext::InGameModal,
                    ptr.pos,
                    hovered_id.is_some(),
                    s,
                );
            }
            Self::EscLoad {
                list, focus_btn, ..
            } => {
                let (s, ox, oy) = esc_sidebar_transform(ch);
                let bar_h = crate::hud::top_dash_bar_layout_ex(cw, ch, options.top_hud).bar_h;
                dl.set_scissor(Some(UiRect::new(0.0, bar_h, cw, (ch - bar_h).max(1.0))));
                dl.image_rect(
                    UiImageRef::esc16("m_16\\BackEscLoad.txr"),
                    UiRect::new(ox, oy, 215.0 * s, 1200.0 * s),
                    None,
                    UiColor::WHITE,
                    false,
                    false,
                );
                list.draw(
                    dl,
                    scale_rect(ESC_LOAD_LIST_RECT, s, ox, oy),
                    scale_rect(ESC_LOAD_SB_RECT, s, ox, oy),
                    ListScrollSkin::EscTextures,
                    UiFontId::Matrix1Fon,
                    UiFontId::Matrix2Fon,
                    UiColor::WHITE,
                    UiColor::WHITE,
                    ptr.pos,
                    ptr.held_list_arrow_dir(list.id),
                    ptr.dragging_list_id == Some(list.id),
                    s,
                );
                dl.set_scissor(Some(UiRect::new(0.0, bar_h, cw, (ch - bar_h).max(1.0))));
                for (bi, btn) in esc_load_buttons().into_iter().enumerate() {
                    let disabled =
                        (btn.id == CMD_LOAD_SAVE || btn.id == 282) && list.items.is_empty();
                    let kb_hov = !disabled && *focus_btn == Some(bi);
                    btn.draw(
                        dl,
                        scale_rect(btn.rect, s, ox, oy),
                        hovered_id == Some(btn.id) || kb_hov,
                        ptr.pressed_button_id == Some(btn.id),
                        false,
                        disabled,
                    );
                }
                dl.set_scissor(None);
                tooltip.draw_tooltip(dl, mess, CursorContext::InGameModal, ptr.pos, cw, s);
                draw_retail_cursor(
                    dl,
                    CursorContext::InGameModal,
                    ptr.pos,
                    hovered_id.is_some(),
                    s,
                );
            }
            Self::EscLeaveConfirm { selected, .. } => {
                let (s, ox, oy) = esc_sidebar_transform(ch);
                let bar_h = crate::hud::top_dash_bar_layout_ex(cw, ch, options.top_hud).bar_h;
                dl.set_scissor(Some(UiRect::new(0.0, bar_h, cw, (ch - bar_h).max(1.0))));
                dl.image_rect(
                    UiImageRef::esc16("m_16\\BackEscMain.txr"),
                    UiRect::new(ox, oy, 215.0 * s, 1200.0 * s),
                    None,
                    UiColor::WHITE,
                    false,
                    false,
                );
                for (i, btn) in esc_leave_buttons().iter().enumerate() {
                    let is_hov = hovered_id == Some(btn.id) || *selected == i;
                    btn.draw(
                        dl,
                        scale_rect(btn.rect, s, ox, oy),
                        is_hov,
                        ptr.pressed_button_id == Some(btn.id),
                        false,
                        false,
                    );
                }
                dl.set_scissor(None);
                tooltip.draw_tooltip(dl, mess, CursorContext::InGameModal, ptr.pos, cw, s);
                draw_retail_cursor(
                    dl,
                    CursorContext::InGameModal,
                    ptr.pos,
                    hovered_id.is_some(),
                    s,
                );
            }
            Self::EscSound { .. } => {
                let (s, ox, oy) = esc_sidebar_transform(ch);
                let bar_h = crate::hud::top_dash_bar_layout_ex(cw, ch, options.top_hud).bar_h;
                dl.set_scissor(Some(UiRect::new(0.0, bar_h, cw, (ch - bar_h).max(1.0))));
                dl.image_rect(
                    UiImageRef::esc16("m_16\\BackEscSnd.txr"),
                    UiRect::new(ox, oy, 215.0 * s, 1200.0 * s),
                    None,
                    UiColor::WHITE,
                    false,
                    false,
                );
                for sl in esc_sound_sliders() {
                    let v = get_esc_sound_slider(options, sl.id);
                    let held_dir = ptr
                        .held_slider_arrow
                        .filter(|h| h.slider_id == sl.id)
                        .map(|h| h.dir);
                    sl.draw(
                        dl,
                        v,
                        ptr.pos,
                        ptr.dragging_slider_id == Some(sl.id),
                        held_dir,
                        false,
                        s,
                        ox,
                        oy,
                    );
                }
                for btn in esc_opt_buttons() {
                    btn.draw(
                        dl,
                        scale_rect(btn.rect, s, ox, oy),
                        hovered_id == Some(btn.id),
                        ptr.pressed_button_id == Some(btn.id),
                        false,
                        false,
                    );
                }
                dl.set_scissor(None);
                tooltip.draw_tooltip(dl, mess, CursorContext::InGameModal, ptr.pos, cw, s);
                draw_retail_cursor(
                    dl,
                    CursorContext::InGameModal,
                    ptr.pos,
                    hovered_id.is_some(),
                    s,
                );
            }
            Self::EscControls { .. } => {
                let (s, ox, oy) = esc_sidebar_transform(ch);
                let bar_h = crate::hud::top_dash_bar_layout_ex(cw, ch, options.top_hud).bar_h;
                dl.set_scissor(Some(UiRect::new(0.0, bar_h, cw, (ch - bar_h).max(1.0))));
                dl.image_rect(
                    UiImageRef::esc16("m_16\\BackEscCtrl.txr"),
                    UiRect::new(ox, oy, 215.0 * s, 1200.0 * s),
                    None,
                    UiColor::WHITE,
                    false,
                    false,
                );
                for sl in esc_ctrl_sliders() {
                    let v = match sl.id {
                        175 => options.steer_sens,
                        176 => options.steer_center,
                        _ => options.ffb_force,
                    };
                    let held_dir = ptr
                        .held_slider_arrow
                        .filter(|h| h.slider_id == sl.id)
                        .map(|h| h.dir);
                    sl.draw(
                        dl,
                        v,
                        ptr.pos,
                        ptr.dragging_slider_id == Some(sl.id),
                        held_dir,
                        false,
                        s,
                        ox,
                        oy,
                    );
                }
                let ag = esc_agear_button();
                ag.draw(
                    dl,
                    scale_rect(ag.rect, s, ox, oy),
                    hovered_id == Some(ag.id),
                    ptr.pressed_button_id == Some(ag.id),
                    options.auto_gearbox,
                    false,
                );
                for btn in esc_opt_buttons() {
                    btn.draw(
                        dl,
                        scale_rect(btn.rect, s, ox, oy),
                        hovered_id == Some(btn.id),
                        ptr.pressed_button_id == Some(btn.id),
                        false,
                        false,
                    );
                }
                dl.set_scissor(None);
                tooltip.draw_tooltip(dl, mess, CursorContext::InGameModal, ptr.pos, cw, s);
                draw_retail_cursor(
                    dl,
                    CursorContext::InGameModal,
                    ptr.pos,
                    hovered_id.is_some(),
                    s,
                );
            }
            _ => unreachable!("routed by UiScreen::draw"),
        }
    }
}

fn draw_front_end_ring(
    dl: &mut UiDrawList,
    ptr: &MenuPointerState,
    hovered_id: Option<i32>,
    selected_idx: Option<usize>,
) {
    // Retail `GameWindow_Construct` (`startup.cpp:1668-1677`): `common.msk` (`800×600`
    // light metallic surround with center circular cutout) draws over `m\back_main.txr`
    // and front-end subscreen backdrops behind the 8 outer ring buttons.
    dl.image_rect(
        UiImageRef::load("common.msk"),
        UiRect::new(0.0, 0.0, 800.0, 600.0),
        None,
        UiColor::WHITE,
        true,
        false,
    );
    for (i, btn) in MAIN_RING_BUTTONS.iter().enumerate() {
        let is_hov = hovered_id == Some(btn.id) || selected_idx == Some(i);
        let is_prs = ptr.pressed_button_id == Some(btn.id);
        btn.draw(dl, btn.rect, is_hov, is_prs, false, false);
    }
}

fn draw_front_end_popup(
    dl: &mut UiDrawList,
    msg: &str,
    ptr: &MenuPointerState,
    hovered_id: Option<i32>,
) {
    // Retail `InfoScreen` mode 0 (`game_shell.cpp:8537-8539`): `p\MenuPopupA2.msk` (494×160
    // at `(153, 249)`) + `p\2ok_*.txr` (100×49 at `(153 + 197, 249 + 96) = (350, 345)`).
    dl.image_rect(
        UiImageRef::load("p\\MenuPopupA2.msk"),
        UiRect::new(153.0, 249.0, 494.0, 160.0),
        None,
        UiColor::WHITE,
        true,
        false,
    );
    dl.text_retail(
        UiFontId::MenuFon,
        400.0,
        312.0,
        1.0,
        UiColor::WHITE,
        TextAlign::Center,
        Some(430.0),
        msg,
    );
    let ok = RetailButtonSpec::push_txr(
        2,
        UiPackId::Load,
        "p\\2ok",
        POPUP_OK_RECT.x,
        POPUP_OK_RECT.y,
        POPUP_OK_RECT.w,
        POPUP_OK_RECT.h,
        false,
    );
    ok.draw(
        dl,
        ok.rect,
        hovered_id == Some(2),
        ptr.pressed_button_id == Some(2),
        false,
        false,
    );
}
