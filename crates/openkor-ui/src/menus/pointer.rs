use crate::draw_list::UiRect;
use crate::input::{UiAction, UiOptions};
use crate::mess::MessTable;
use crate::widgets::{
    HeldListScroll, HeldSliderArrow, ListPressResult, ListScrollSkin, RetailListBox,
    SliderPressResult,
};
use openkor_formats::wire::truck::DEFAULT_COMPACT_ALT_KEYS;
use openkor_vfs::Vfs;

use super::graphics_panel::{
    CMD_ESC_GRAPHICS, CMD_GFX_DEFAULT, ESC_GRAPHICS_BTN_RECT, GraphicsPanelLayout,
    GraphicsPanelMode, ID_GFX_BACK, ID_GFX_SCROLL_TRACK, handle_graphics_panel_press,
    hit_test_graphics_panel, reset_graphics_defaults, scroll_graphics_list,
};
use super::saves::read_pl1_avatar;
use super::screen::{
    DriverFocus, EscLeaveTarget, MP_VEHICLE_MASK_NAMES, MenuPointerState, MpPopupKind,
    OpenKorGraphicsOrigin, RecordsFocus, SinglePlayerFocus, UiScreen,
};
use super::specs::{
    CMD_CANCEL, CMD_ESC_911, CMD_ESC_CONTROLS, CMD_ESC_EXITSYS, CMD_ESC_MAIN, CMD_ESC_RESTART,
    CMD_ESC_SAVE, CMD_ESC_SOUND, CMD_LOAD_SAVE, CMD_NEW_GAME, DEFAULT_GAMEPAD_KEYS,
    DEFAULT_RETAIL_KEYS, DRIVER_LIST_SB_RECT, DRIVER_LIST_TEXT_RECT, DRIVER_NAME_EDIT_RECT,
    ESC_LOAD_LIST_RECT, ESC_LOAD_SB_RECT, ESC_MAIN_BUTTONS, ESC_SAVE_EDIT_RECT, ESC_SAVE_LIST_RECT,
    ESC_SAVE_SB_RECT, MAIN_RING_BUTTONS, MP_CONN_LIST_RECT, MP_CONN_SB_RECT, MP_CONNECT_BTN_START,
    MP_POPUP_ADDR_EDIT_RECT, POPUP_OK_RECT, RECORDS_FILM_EDIT_RECT, RECORDS_LIST_SB_RECT,
    RECORDS_LIST_TEXT_RECT, SP_LIST_SB_RECT, SP_LIST_TEXT_RECT, apply_esc_sound_slider,
    controls_buttons, controls_grid_hit, driver_buttons, esc_agear_button, esc_ctrl_sliders,
    esc_leave_buttons, esc_load_buttons, esc_opt_buttons, esc_save_buttons, esc_sidebar_transform,
    esc_sound_sliders, exit_buttons, get_esc_sound_slider, mp_connect_buttons, mp_esc_buttons,
    mp_host_buttons, mp_host_sliders, mp_popup_buttons, mp_setup_buttons, records_buttons,
    scale_rect, sp_buttons, sp_sliders,
};

fn arm_list_scroll_pointer(
    ptr: &mut MenuPointerState,
    list: &RetailListBox,
    res: ListPressResult,
    ly: f32,
    sb_rect: UiRect,
    skin: ListScrollSkin,
    scale: f32,
) {
    match res {
        ListPressResult::ScrollUp => {
            if list.scroll > 0 {
                ptr.held_list_scroll = Some(HeldListScroll::new(list.id, -1));
            }
        }
        ListPressResult::ScrollDown => {
            if list.scroll + list.visible_rows < list.items.len() {
                ptr.held_list_scroll = Some(HeldListScroll::new(list.id, 1));
            }
        }
        ListPressResult::TrackUp => {
            let target = list.scroll_from_pointer(ly, sb_rect, skin, scale);
            if list.scroll > target {
                ptr.held_list_scroll = Some(HeldListScroll::with_target(list.id, -2, target));
            }
        }
        ListPressResult::TrackDown => {
            let target = list.scroll_from_pointer(ly, sb_rect, skin, scale);
            if list.scroll < target {
                ptr.held_list_scroll = Some(HeldListScroll::with_target(list.id, 2, target));
            }
        }
        ListPressResult::ThumbDrag => {
            ptr.dragging_list_id = Some(list.id);
        }
        ListPressResult::None | ListPressResult::RowSelected => {}
    }
}

#[inline]
fn front_end_in_center_circle(lx: f32, ly: f32) -> bool {
    let dx = lx - 400.0;
    let dy = ly - 327.0;
    dx * dx + dy * dy <= 240.0 * 240.0
}

struct PressCtx<'a> {
    lx: f32,
    ly: f32,
    cw: f32,
    ch: f32,
    ptr: &'a mut MenuPointerState,
    options: &'a mut UiOptions,
    vfs: &'a dyn Vfs,
    actions: &'a mut Vec<UiAction>,
}

struct ActivateCtx<'a> {
    id: i32,
    options: &'a mut UiOptions,
    vfs: &'a dyn Vfs,
    mess: &'a MessTable,
    active_driver: &'a mut String,
    active_profile: &'a mut String,
    actions: &'a mut Vec<UiAction>,
}

impl UiScreen {
    /// Computes hovered interactive control ID (for retail cursor swap & 500 ms tooltip).
    #[must_use]
    pub fn hovered_control_id(&self, lx: f32, ly: f32, cw: f32, ch: f32) -> Option<i32> {
        let has_notice = matches!(
            self,
            Self::MainMenu {
                notice: Some(_),
                ..
            } | Self::Records {
                notice: Some(_),
                ..
            }
        );
        if has_notice {
            return POPUP_OK_RECT.contains(lx, ly).then_some(2);
        }
        if self.is_front_end() && !matches!(self, Self::MpPopup { .. }) {
            let on_main_only = matches!(self, Self::MainMenu { notice: None, .. });
            if on_main_only || !front_end_in_center_circle(lx, ly) {
                for btn in &MAIN_RING_BUTTONS {
                    if btn.rect.contains(lx, ly) {
                        return Some(btn.id);
                    }
                }
            }
        }
        match self {
            Self::SinglePlayer { saves, list, .. } => {
                for btn in sp_buttons() {
                    if btn.id == CMD_LOAD_SAVE && saves.is_empty() {
                        continue;
                    }
                    if btn.rect.contains(lx, ly) {
                        return Some(btn.id);
                    }
                }
                for sl in sp_sliders() {
                    if sl.full_rect(1.0, 0.0, 0.0).contains(lx, ly) {
                        return Some(sl.id);
                    }
                }
                if SP_LIST_TEXT_RECT.contains(lx, ly)
                    || (list.needs_scrollbar() && SP_LIST_SB_RECT.contains(lx, ly))
                {
                    return Some(116);
                }
                None
            }
            Self::DriverChoice { list, .. } => {
                for btn in driver_buttons() {
                    if btn.id == 127 && list.items.len() <= 1 {
                        continue;
                    }
                    if btn.rect.contains(lx, ly) {
                        return Some(btn.id);
                    }
                }
                if UiRect::new(313.0, 270.0, 96.0, 18.0).contains(lx, ly) {
                    return Some(126);
                }
                if DRIVER_LIST_TEXT_RECT.contains(lx, ly)
                    || (list.needs_scrollbar() && DRIVER_LIST_SB_RECT.contains(lx, ly))
                {
                    return Some(125);
                }
                None
            }
            Self::GraphicsOptions { scroll, .. } => {
                let layout = GraphicsPanelLayout::compute(GraphicsPanelMode::FrontEnd, cw, ch);
                hit_test_graphics_panel(&layout, *scroll, lx, ly)
            }
            Self::Controls {
                devices,
                device_idx,
                ..
            } => {
                for btn in controls_buttons() {
                    if (btn.id == 142 && *device_idx == 0)
                        || (btn.id == 143 && *device_idx + 1 >= devices.len())
                    {
                        continue;
                    }
                    if btn.rect.contains(lx, ly) {
                        return Some(btn.id);
                    }
                }
                if let Some((_, act, _)) = controls_grid_hit(lx, ly) {
                    return Some(1000 + act as i32);
                }
                None
            }
            Self::Records { replays, list, .. } => {
                for btn in records_buttons() {
                    if (btn.id == 145 || btn.id == 281) && replays.is_empty() {
                        continue;
                    }
                    if btn.rect.contains(lx, ly) {
                        return Some(btn.id);
                    }
                }
                if RECORDS_LIST_TEXT_RECT.contains(lx, ly)
                    || (list.needs_scrollbar() && RECORDS_LIST_SB_RECT.contains(lx, ly))
                {
                    return Some(149);
                }
                if UiRect::new(341.0, 403.0, 125.0, 18.0).contains(lx, ly) {
                    return Some(148);
                }
                None
            }
            Self::ExitConfirm { .. } => {
                for btn in exit_buttons() {
                    if btn.rect.contains(lx, ly) {
                        return Some(btn.id);
                    }
                }
                None
            }
            Self::Multiplayer { .. } => {
                for btn in mp_setup_buttons() {
                    if btn.rect.contains(lx, ly) {
                        return Some(btn.id);
                    }
                }
                if MP_CONN_LIST_RECT.contains(lx, ly) || MP_CONN_SB_RECT.contains(lx, ly) {
                    return Some(123);
                }
                None
            }
            Self::MpHost { .. } => {
                for btn in mp_host_buttons() {
                    if btn.rect.contains(lx, ly) {
                        return Some(btn.id);
                    }
                }
                for sl in mp_host_sliders() {
                    if sl.full_rect(1.0, 0.0, 0.0).contains(lx, ly) {
                        return Some(sl.id);
                    }
                }
                None
            }
            Self::MpPopup { kind, .. } => {
                for btn in mp_popup_buttons(kind) {
                    if btn.rect.contains(lx, ly) {
                        return Some(btn.id);
                    }
                }
                if matches!(kind, MpPopupKind::Address { .. })
                    && MP_POPUP_ADDR_EDIT_RECT.contains(lx, ly)
                {
                    return Some(299);
                }
                None
            }
            Self::MpConnect { is_host, .. } => {
                if !*is_host {
                    return None;
                }
                let (s, ox, oy) = esc_sidebar_transform(ch);
                for btn in mp_connect_buttons() {
                    if scale_rect(btn.rect, s, ox, oy).contains(lx, ly) {
                        return Some(btn.id);
                    }
                }
                None
            }
            Self::MpEscMenu { is_host, .. } => {
                let (s, ox, oy) = esc_sidebar_transform(ch);
                for btn in mp_esc_buttons(*is_host) {
                    if scale_rect(btn.rect, s, ox, oy).contains(lx, ly) {
                        return Some(btn.id);
                    }
                }
                if scale_rect(ESC_GRAPHICS_BTN_RECT, s, ox, oy).contains(lx, ly) {
                    return Some(CMD_ESC_GRAPHICS);
                }
                None
            }
            Self::EscMenu { .. } => {
                let (s, ox, oy) = esc_sidebar_transform(ch);
                for btn in &ESC_MAIN_BUTTONS {
                    if scale_rect(btn.rect, s, ox, oy).contains(lx, ly) {
                        return Some(btn.id);
                    }
                }
                if scale_rect(ESC_GRAPHICS_BTN_RECT, s, ox, oy).contains(lx, ly) {
                    return Some(CMD_ESC_GRAPHICS);
                }
                None
            }
            Self::OpenKorGraphics { scroll, .. } => {
                let layout = GraphicsPanelLayout::compute(GraphicsPanelMode::InGameModal, cw, ch);
                hit_test_graphics_panel(&layout, *scroll, lx, ly)
            }
            Self::EscSave { list, .. } => {
                let (s, ox, oy) = esc_sidebar_transform(ch);
                for btn in esc_save_buttons() {
                    if btn.id == 282 && list.items.is_empty() {
                        continue;
                    }
                    if scale_rect(btn.rect, s, ox, oy).contains(lx, ly) {
                        return Some(btn.id);
                    }
                }
                if scale_rect(ESC_SAVE_EDIT_RECT, s, ox, oy).contains(lx, ly) {
                    return Some(174);
                }
                if scale_rect(ESC_SAVE_LIST_RECT, s, ox, oy).contains(lx, ly)
                    || (list.needs_scrollbar()
                        && scale_rect(ESC_SAVE_SB_RECT, s, ox, oy).contains(lx, ly))
                {
                    return Some(117);
                }
                None
            }
            Self::EscLoad { list, .. } => {
                let (s, ox, oy) = esc_sidebar_transform(ch);
                for btn in esc_load_buttons() {
                    if (btn.id == CMD_LOAD_SAVE || btn.id == 282) && list.items.is_empty() {
                        continue;
                    }
                    if scale_rect(btn.rect, s, ox, oy).contains(lx, ly) {
                        return Some(btn.id);
                    }
                }
                if scale_rect(ESC_LOAD_LIST_RECT, s, ox, oy).contains(lx, ly)
                    || (list.needs_scrollbar()
                        && scale_rect(ESC_LOAD_SB_RECT, s, ox, oy).contains(lx, ly))
                {
                    return Some(116);
                }
                None
            }
            Self::EscLeaveConfirm { .. } => {
                let (s, ox, oy) = esc_sidebar_transform(ch);
                for btn in esc_leave_buttons() {
                    if scale_rect(btn.rect, s, ox, oy).contains(lx, ly) {
                        return Some(btn.id);
                    }
                }
                None
            }
            Self::EscSound { .. } => {
                let (s, ox, oy) = esc_sidebar_transform(ch);
                for btn in esc_opt_buttons() {
                    if scale_rect(btn.rect, s, ox, oy).contains(lx, ly) {
                        return Some(btn.id);
                    }
                }
                for sl in esc_sound_sliders() {
                    if sl.full_rect(s, ox, oy).contains(lx, ly) {
                        return Some(sl.id);
                    }
                }
                None
            }
            Self::EscControls { .. } => {
                let (s, ox, oy) = esc_sidebar_transform(ch);
                for btn in esc_opt_buttons() {
                    if scale_rect(btn.rect, s, ox, oy).contains(lx, ly) {
                        return Some(btn.id);
                    }
                }
                if scale_rect(esc_agear_button().rect, s, ox, oy).contains(lx, ly) {
                    return Some(178);
                }
                for sl in esc_ctrl_sliders() {
                    if sl.full_rect(s, ox, oy).contains(lx, ly) {
                        return Some(sl.id);
                    }
                }
                None
            }
            Self::MainMenu { .. } | Self::Loading { .. } | Self::InGame => None,
        }
    }

    /// Handles pointer movement (updates slider drags and sub-panel hover focus).
    pub fn handle_pointer_move(
        &mut self,
        lx: f32,
        ly: f32,
        cw: f32,
        ch: f32,
        ptr: &mut MenuPointerState,
        options: &mut UiOptions,
    ) -> Vec<UiAction> {
        ptr.pos = (lx, ly);
        let mut actions = Vec::new();
        if let Some(sid) = ptr.dragging_slider_id {
            match self {
                Self::SinglePlayer { .. } => {
                    for sl in sp_sliders() {
                        if sl.id == sid {
                            let v = sl.value_from_pointer(lx, 1.0, 0.0, 0.0);
                            match sid {
                                113 => options.sp.traffic = v,
                                114 => options.sp.day_length = v,
                                115 => options.sp.weather = v,
                                _ => {}
                            }
                        }
                    }
                }
                Self::MpHost { .. } => {
                    for sl in mp_host_sliders() {
                        if sl.id == sid {
                            let v = sl.value_from_pointer(lx, 1.0, 0.0, 0.0);
                            match sid {
                                113 => options.mp.traffic = v,
                                114 => options.mp.day_length = v,
                                115 => options.mp.weather = v,
                                _ => {}
                            }
                        }
                    }
                }
                Self::EscSound { .. } => {
                    let (s, ox, oy) = esc_sidebar_transform(ch);
                    for sl in esc_sound_sliders() {
                        if sl.id == sid {
                            let v = sl.value_from_pointer(lx, s, ox, oy);
                            apply_esc_sound_slider(options, sid, v);
                            actions.push(UiAction::ApplyOptions(options.clone()));
                        }
                    }
                }
                Self::EscControls { .. } => {
                    let (s, ox, oy) = esc_sidebar_transform(ch);
                    for sl in esc_ctrl_sliders() {
                        if sl.id == sid {
                            let v = sl.value_from_pointer(lx, s, ox, oy);
                            match sid {
                                175 => options.steer_sens = v,
                                176 => options.steer_center = v,
                                177 => options.ffb_force = v,
                                _ => {}
                            }
                            actions.push(UiAction::ApplyOptions(options.clone()));
                        }
                    }
                }
                _ => {}
            }
            return actions;
        }
        if let Some(held) = ptr.held_slider_arrow {
            let still_inside = match self {
                Self::SinglePlayer { .. } => sp_sliders().iter().any(|sl| {
                    sl.id == held.slider_id
                        && (if held.dir < 0 {
                            sl.left_arrow_rect(1.0, 0.0, 0.0)
                        } else {
                            sl.right_arrow_rect(1.0, 0.0, 0.0)
                        })
                        .contains(lx, ly)
                }),
                Self::MpHost { .. } => mp_host_sliders().iter().any(|sl| {
                    sl.id == held.slider_id
                        && (if held.dir < 0 {
                            sl.left_arrow_rect(1.0, 0.0, 0.0)
                        } else {
                            sl.right_arrow_rect(1.0, 0.0, 0.0)
                        })
                        .contains(lx, ly)
                }),
                Self::EscSound { .. } => {
                    let (s, ox, oy) = esc_sidebar_transform(ch);
                    esc_sound_sliders().iter().any(|sl| {
                        sl.id == held.slider_id
                            && (if held.dir < 0 {
                                sl.left_arrow_rect(s, ox, oy)
                            } else {
                                sl.right_arrow_rect(s, ox, oy)
                            })
                            .contains(lx, ly)
                    })
                }
                Self::EscControls { .. } => {
                    let (s, ox, oy) = esc_sidebar_transform(ch);
                    esc_ctrl_sliders().iter().any(|sl| {
                        sl.id == held.slider_id
                            && (if held.dir < 0 {
                                sl.left_arrow_rect(s, ox, oy)
                            } else {
                                sl.right_arrow_rect(s, ox, oy)
                            })
                            .contains(lx, ly)
                    })
                }
                _ => false,
            };
            if !still_inside {
                ptr.held_slider_arrow = None;
            }
        }
        if let Some(lid) = ptr.dragging_list_id {
            let (s, ox, oy) = esc_sidebar_transform(ch);
            match self {
                Self::EscSave { list, .. } if list.id == lid => {
                    let sb_r = scale_rect(ESC_SAVE_SB_RECT, s, ox, oy);
                    list.scroll =
                        list.scroll_from_pointer(ly, sb_r, ListScrollSkin::EscTextures, s);
                    return actions;
                }
                Self::EscLoad { list, .. } if list.id == lid => {
                    let sb_r = scale_rect(ESC_LOAD_SB_RECT, s, ox, oy);
                    list.scroll =
                        list.scroll_from_pointer(ly, sb_r, ListScrollSkin::EscTextures, s);
                    return actions;
                }
                Self::GraphicsOptions { scroll, .. } if lid == ID_GFX_SCROLL_TRACK => {
                    let layout = GraphicsPanelLayout::compute(GraphicsPanelMode::FrontEnd, cw, ch);
                    *scroll = layout.scroll_from_pointer(ly);
                    return actions;
                }
                Self::OpenKorGraphics { scroll, .. } if lid == ID_GFX_SCROLL_TRACK => {
                    let layout =
                        GraphicsPanelLayout::compute(GraphicsPanelMode::InGameModal, cw, ch);
                    *scroll = layout.scroll_from_pointer(ly);
                    return actions;
                }
                _ => {
                    ptr.dragging_list_id = None;
                }
            }
        }
        if let Some(held) = ptr.held_list_scroll.as_mut() {
            let geom = match self {
                Self::SinglePlayer { list, .. } => {
                    Some((list, SP_LIST_SB_RECT, ListScrollSkin::FrontEndMasks, 1.0))
                }
                Self::DriverChoice { list, .. } => Some((
                    list,
                    DRIVER_LIST_SB_RECT,
                    ListScrollSkin::FrontEndMasks,
                    1.0,
                )),
                Self::Records { list, .. } => Some((
                    list,
                    RECORDS_LIST_SB_RECT,
                    ListScrollSkin::FrontEndMasks,
                    1.0,
                )),
                Self::EscSave { list, .. } => {
                    let (s, ox, oy) = esc_sidebar_transform(ch);
                    Some((
                        list,
                        scale_rect(ESC_SAVE_SB_RECT, s, ox, oy),
                        ListScrollSkin::EscTextures,
                        s,
                    ))
                }
                Self::EscLoad { list, .. } => {
                    let (s, ox, oy) = esc_sidebar_transform(ch);
                    Some((
                        list,
                        scale_rect(ESC_LOAD_SB_RECT, s, ox, oy),
                        ListScrollSkin::EscTextures,
                        s,
                    ))
                }
                _ => None,
            };
            let still_inside = geom.is_some_and(|(list, sb_r, skin, scale)| {
                if list.id != held.list_id || !list.needs_scrollbar() {
                    return false;
                }
                let (up, down, thumb) = list.scrollbar_rects(sb_r, skin, scale);
                match held.step {
                    -1 => up.contains(lx, ly),
                    1 => down.contains(lx, ly),
                    -2 => thumb.is_some_and(|tr| {
                        if sb_r.contains(lx, ly) && !up.contains(lx, ly) && ly < tr.y {
                            held.target_scroll =
                                Some(list.scroll_from_pointer(ly, sb_r, skin, scale));
                            true
                        } else {
                            false
                        }
                    }),
                    2 => thumb.is_some_and(|tr| {
                        if sb_r.contains(lx, ly) && !down.contains(lx, ly) && ly >= tr.y + tr.h {
                            held.target_scroll =
                                Some(list.scroll_from_pointer(ly, sb_r, skin, scale));
                            true
                        } else {
                            false
                        }
                    }),
                    _ => false,
                }
            });
            if !still_inside {
                ptr.held_list_scroll = None;
            }
        }
        // Update retail sub-panel focus illumination on mouse hover (`s\backSingNew/Load`,
        // `d\backDrivCurr/Rcnt`, `r\backRcrdReplay/Rec`).
        match self {
            Self::SinglePlayer { focus, .. } => {
                if UiRect::new(300.0, 92.0, 340.0, 260.0).contains(lx, ly) {
                    *focus = SinglePlayerFocus::NewGame;
                } else if UiRect::new(300.0, 353.0, 340.0, 129.0).contains(lx, ly) {
                    *focus = SinglePlayerFocus::LoadGame;
                }
            }
            Self::DriverChoice { focus, .. } => {
                if UiRect::new(295.0, 100.0, 344.0, 208.0).contains(lx, ly) {
                    *focus = DriverFocus::CurrentDriver;
                } else if UiRect::new(295.0, 310.0, 344.0, 160.0).contains(lx, ly) {
                    *focus = DriverFocus::RecentList;
                }
            }
            Self::Records { focus, notice, .. } if notice.is_none() => {
                if UiRect::new(300.0, 141.0, 340.0, 199.0).contains(lx, ly) {
                    *focus = RecordsFocus::Replay;
                } else if UiRect::new(300.0, 341.0, 340.0, 122.0).contains(lx, ly) {
                    *focus = RecordsFocus::Record;
                }
            }
            _ => {}
        }
        actions
    }

    /// Handles mouse wheel scroll on listboxes.
    pub fn handle_wheel(&mut self, delta_y: f32) {
        let step = if delta_y > 0.0 {
            -1
        } else if delta_y < 0.0 {
            1
        } else {
            0
        };
        if step == 0 {
            return;
        }
        match self {
            Self::SinglePlayer { list, .. }
            | Self::DriverChoice { list, .. }
            | Self::Records { list, .. }
            | Self::EscSave { list, .. }
            | Self::EscLoad { list, .. } => list.scroll_by(step),
            Self::GraphicsOptions { scroll, .. } | Self::OpenKorGraphics { scroll, .. } => {
                scroll_graphics_list(scroll, step);
            }
            _ => {}
        }
    }

    /// Handles pointer press (activates Radios/Checks/Sliders/ListBox/EditBox immediately,
    /// records `pressed_button_id` for Push buttons which fire on release inside bounds).
    #[allow(clippy::too_many_arguments)]
    pub fn handle_pointer_press(
        &mut self,
        lx: f32,
        ly: f32,
        cw: f32,
        ch: f32,
        ptr: &mut MenuPointerState,
        options: &mut UiOptions,
        vfs: &dyn Vfs,
    ) -> Vec<UiAction> {
        ptr.pos = (lx, ly);
        ptr.clear_active();
        let mut actions = Vec::new();

        // Outer ring buttons on Front-End screens (blocked while modal notice popup is visible)
        if self.is_front_end() {
            let allow_ring = match self {
                Self::MainMenu { notice, .. } => notice.is_none(),
                Self::MpPopup { .. } => false,
                Self::Records { notice, .. } => {
                    notice.is_none() && !front_end_in_center_circle(lx, ly)
                }
                _ => !front_end_in_center_circle(lx, ly),
            };
            if allow_ring {
                for btn in &MAIN_RING_BUTTONS {
                    if btn.rect.contains(lx, ly) {
                        if let Self::Controls { capturing, .. } = self {
                            *capturing = None;
                        }
                        ptr.pressed_button_id = Some(btn.id);
                        return actions;
                    }
                }
            }
        }

        let ctx = PressCtx {
            lx,
            ly,
            cw,
            ch,
            ptr,
            options,
            vfs,
            actions: &mut actions,
        };
        match self {
            Self::MainMenu { .. }
            | Self::SinglePlayer { .. }
            | Self::DriverChoice { .. }
            | Self::ExitConfirm { .. } => self.handle_press_front_end(ctx),
            Self::GraphicsOptions { .. } | Self::Controls { .. } | Self::Records { .. } => {
                self.handle_press_options_and_records(ctx)
            }
            Self::Multiplayer { .. }
            | Self::MpHost { .. }
            | Self::MpPopup { .. }
            | Self::MpConnect { .. }
            | Self::MpEscMenu { .. } => self.handle_press_multiplayer(ctx),
            Self::EscMenu { .. }
            | Self::EscSave { .. }
            | Self::EscLoad { .. }
            | Self::EscLeaveConfirm { .. }
            | Self::EscSound { .. }
            | Self::EscControls { .. }
            | Self::OpenKorGraphics { .. } => self.handle_press_esc_pause(ctx),
            Self::Loading { .. } | Self::InGame => {}
        }
        actions
    }

    fn handle_press_front_end(&mut self, ctx: PressCtx<'_>) {
        let PressCtx {
            lx,
            ly,
            ptr,
            options,
            vfs,
            ..
        } = ctx;
        match self {
            Self::MainMenu { notice, .. } => {
                if notice.is_some() && POPUP_OK_RECT.contains(lx, ly) {
                    ptr.pressed_button_id = Some(2);
                }
            }
            Self::SinglePlayer {
                saves, list, focus, ..
            } => {
                // Radios fire immediately on press (`Con_RadioMouse`)
                for btn in sp_buttons() {
                    if btn.rect.contains(lx, ly) {
                        match btn.id {
                            111 => options.sp.arcade = true,
                            112 => options.sp.arcade = false,
                            273 => options.sp.start_car = true,
                            274 => options.sp.start_car = false,
                            110 if saves.is_empty() => {}
                            _ => ptr.pressed_button_id = Some(btn.id),
                        }
                        return;
                    }
                }
                for sl in sp_sliders() {
                    let cur = match sl.id {
                        113 => options.sp.traffic,
                        114 => options.sp.day_length,
                        _ => options.sp.weather,
                    };
                    match sl.handle_press(lx, ly, cur, 1.0, 0.0, 0.0) {
                        SliderPressResult::None => {}
                        res => {
                            let v = match res {
                                SliderPressResult::LeftArrow(v) => {
                                    ptr.held_slider_arrow = Some(HeldSliderArrow::new(sl.id, -1));
                                    v
                                }
                                SliderPressResult::RightArrow(v) => {
                                    ptr.held_slider_arrow = Some(HeldSliderArrow::new(sl.id, 1));
                                    v
                                }
                                SliderPressResult::TrackDrag(v) => {
                                    ptr.dragging_slider_id = Some(sl.id);
                                    v
                                }
                                SliderPressResult::None => cur,
                            };
                            match sl.id {
                                113 => options.sp.traffic = v,
                                114 => options.sp.day_length = v,
                                _ => options.sp.weather = v,
                            }
                            return;
                        }
                    }
                }
                let res = list.handle_press(
                    lx,
                    ly,
                    SP_LIST_TEXT_RECT,
                    SP_LIST_SB_RECT,
                    ListScrollSkin::FrontEndMasks,
                    1.0,
                );
                if res != ListPressResult::None {
                    *focus = SinglePlayerFocus::LoadGame;
                    arm_list_scroll_pointer(
                        ptr,
                        list,
                        res,
                        ly,
                        SP_LIST_SB_RECT,
                        ListScrollSkin::FrontEndMasks,
                        1.0,
                    );
                }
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
                for btn in driver_buttons() {
                    if btn.rect.contains(lx, ly) {
                        if btn.id == 127 && list.items.len() <= 1 {
                            return;
                        }
                        ptr.pressed_button_id = Some(btn.id);
                        return;
                    }
                }
                if DRIVER_NAME_EDIT_RECT.contains(lx, ly) {
                    edit.focused = true;
                    *nav_row = 0;
                    *focus = DriverFocus::CurrentDriver;
                    return;
                }
                let res = list.handle_press(
                    lx,
                    ly,
                    DRIVER_LIST_TEXT_RECT,
                    DRIVER_LIST_SB_RECT,
                    ListScrollSkin::FrontEndMasks,
                    1.0,
                );
                if res != ListPressResult::None {
                    edit.focused = false;
                    *nav_row = 3;
                    *focus = DriverFocus::RecentList;
                    arm_list_scroll_pointer(
                        ptr,
                        list,
                        res,
                        ly,
                        DRIVER_LIST_SB_RECT,
                        ListScrollSkin::FrontEndMasks,
                        1.0,
                    );
                    if res == ListPressResult::RowSelected
                        && let Some(sel) = list.selected_text().map(str::to_owned)
                    {
                        edit.set_text(&sel, true);
                        if let Some(av) = read_pl1_avatar(vfs, &format!("{sel}.pl1")) {
                            *logo_idx = av.logo_idx;
                            *photo_idx = av.photo_idx;
                        }
                    }
                }
            }
            Self::ExitConfirm { .. } => {
                for btn in exit_buttons() {
                    if btn.rect.contains(lx, ly) {
                        ptr.pressed_button_id = Some(btn.id);
                        return;
                    }
                }
            }
            _ => unreachable!("routed by UiScreen::handle_pointer_press"),
        }
    }

    fn handle_press_options_and_records(&mut self, ctx: PressCtx<'_>) {
        let PressCtx {
            lx,
            ly,
            cw,
            ch,
            ptr,
            options,
            vfs,
            actions,
        } = ctx;
        match self {
            Self::GraphicsOptions {
                selected, scroll, ..
            } => {
                let layout = GraphicsPanelLayout::compute(GraphicsPanelMode::FrontEnd, cw, ch);
                handle_graphics_panel_press(
                    &layout, selected, scroll, lx, ly, ptr, options, vfs, actions,
                );
            }
            Self::Controls {
                devices,
                device_idx,
                capturing,
                selected_row,
                selected_alt,
                ..
            } => {
                for btn in controls_buttons() {
                    if btn.rect.contains(lx, ly) {
                        if (btn.id == 142 && *device_idx == 0)
                            || (btn.id == 143 && *device_idx + 1 >= devices.len())
                        {
                            return;
                        }
                        *capturing = None;
                        ptr.pressed_button_id = Some(btn.id);
                        return;
                    }
                }
                if let Some((row_idx, action_idx, is_alt)) = controls_grid_hit(lx, ly) {
                    let eff_alt = if *device_idx == 0 { is_alt } else { false };
                    *selected_row = row_idx;
                    *selected_alt = eff_alt;
                    *capturing = Some((action_idx, eff_alt));
                } else {
                    *capturing = None;
                }
            }
            Self::Records {
                list,
                record_enabled,
                film_edit,
                focus,
                notice,
                ..
            } => {
                if notice.is_some() {
                    if POPUP_OK_RECT.contains(lx, ly) {
                        ptr.pressed_button_id = Some(2);
                    }
                    return;
                }
                for btn in records_buttons() {
                    if btn.rect.contains(lx, ly) {
                        if btn.id == 146 {
                            *focus = RecordsFocus::Record;
                            *record_enabled = !*record_enabled;
                            actions.push(UiAction::SetRecordReplay {
                                enabled: *record_enabled,
                                film_name: film_edit.text.clone(),
                            });
                        } else if (btn.id == 145 || btn.id == 281) && list.items.is_empty() {
                            // disabled
                        } else {
                            if btn.id == 145 || btn.id == 281 {
                                *focus = RecordsFocus::Replay;
                                film_edit.focused = false;
                            }
                            ptr.pressed_button_id = Some(btn.id);
                        }
                        return;
                    }
                }
                if RECORDS_FILM_EDIT_RECT.contains(lx, ly) {
                    film_edit.focused = true;
                    *focus = RecordsFocus::Record;
                    return;
                }
                let res = list.handle_press(
                    lx,
                    ly,
                    RECORDS_LIST_TEXT_RECT,
                    RECORDS_LIST_SB_RECT,
                    ListScrollSkin::FrontEndMasks,
                    1.0,
                );
                if res != ListPressResult::None {
                    *focus = RecordsFocus::Replay;
                    film_edit.focused = false;
                    arm_list_scroll_pointer(
                        ptr,
                        list,
                        res,
                        ly,
                        RECORDS_LIST_SB_RECT,
                        ListScrollSkin::FrontEndMasks,
                        1.0,
                    );
                }
            }
            _ => unreachable!("routed by UiScreen::handle_pointer_press"),
        }
    }

    fn handle_press_multiplayer(&mut self, ctx: PressCtx<'_>) {
        let PressCtx {
            lx,
            ly,
            ch,
            ptr,
            options,
            ..
        } = ctx;
        match self {
            Self::Multiplayer { conn_list, .. } => {
                for btn in mp_setup_buttons() {
                    if btn.rect.contains(lx, ly) {
                        ptr.pressed_button_id = Some(btn.id);
                        return;
                    }
                }
                let res = conn_list.handle_press(
                    lx,
                    ly,
                    MP_CONN_LIST_RECT,
                    MP_CONN_SB_RECT,
                    ListScrollSkin::FrontEndMasks,
                    1.0,
                );
                if res != ListPressResult::None {
                    options.mp.use_ip_address = conn_list.selected != 0;
                }
            }
            Self::MpHost { .. } => {
                for btn in mp_host_buttons() {
                    if btn.rect.contains(lx, ly) {
                        match btn.id {
                            150 => options.mp.race_type = 0,
                            151 => options.mp.race_type = 1,
                            152 => options.mp.race_type = 2,
                            111 => options.mp.arcade = true,
                            112 => options.mp.arcade = false,
                            _ => ptr.pressed_button_id = Some(btn.id),
                        }
                        return;
                    }
                }
                for sl in mp_host_sliders() {
                    let cur = match sl.id {
                        113 => options.mp.traffic,
                        114 => options.mp.day_length,
                        _ => options.mp.weather,
                    };
                    match sl.handle_press(lx, ly, cur, 1.0, 0.0, 0.0) {
                        SliderPressResult::None => {}
                        res => {
                            let value = match res {
                                SliderPressResult::LeftArrow(v) => {
                                    ptr.held_slider_arrow = Some(HeldSliderArrow::new(sl.id, -1));
                                    v
                                }
                                SliderPressResult::RightArrow(v) => {
                                    ptr.held_slider_arrow = Some(HeldSliderArrow::new(sl.id, 1));
                                    v
                                }
                                SliderPressResult::TrackDrag(v) => {
                                    ptr.dragging_slider_id = Some(sl.id);
                                    v
                                }
                                SliderPressResult::None => cur,
                            };
                            match sl.id {
                                113 => options.mp.traffic = value,
                                114 => options.mp.day_length = value,
                                115 => options.mp.weather = value,
                                _ => {}
                            }
                            return;
                        }
                    }
                }
            }
            Self::MpPopup { kind, .. } => {
                for btn in mp_popup_buttons(kind) {
                    if btn.rect.contains(lx, ly) {
                        ptr.pressed_button_id = Some(btn.id);
                        return;
                    }
                }
                if let MpPopupKind::Address { edit } = kind
                    && MP_POPUP_ADDR_EDIT_RECT.contains(lx, ly)
                {
                    edit.focused = true;
                }
            }
            Self::MpConnect {
                is_host,
                selected_btn,
                ..
            } => {
                if *is_host {
                    let (s, ox, oy) = esc_sidebar_transform(ch);
                    for (i, btn) in mp_connect_buttons().iter().enumerate() {
                        if scale_rect(btn.rect, s, ox, oy).contains(lx, ly) {
                            *selected_btn = i;
                            ptr.pressed_button_id = Some(btn.id);
                            return;
                        }
                    }
                }
            }
            Self::MpEscMenu { selected, is_host } => {
                let (s, ox, oy) = esc_sidebar_transform(ch);
                let btns = mp_esc_buttons(*is_host);
                for (i, btn) in btns.iter().enumerate() {
                    if scale_rect(btn.rect, s, ox, oy).contains(lx, ly) {
                        *selected = i;
                        ptr.pressed_button_id = Some(btn.id);
                        return;
                    }
                }
                if scale_rect(ESC_GRAPHICS_BTN_RECT, s, ox, oy).contains(lx, ly) {
                    *selected = btns.len();
                    ptr.pressed_button_id = Some(CMD_ESC_GRAPHICS);
                }
            }
            _ => unreachable!("routed by UiScreen::handle_pointer_press"),
        }
    }

    fn handle_press_esc_pause(&mut self, ctx: PressCtx<'_>) {
        let PressCtx {
            lx,
            ly,
            cw,
            ch,
            ptr,
            options,
            vfs,
            actions,
        } = ctx;
        match self {
            Self::EscMenu { selected } => {
                let (s, ox, oy) = esc_sidebar_transform(ch);
                for (i, btn) in ESC_MAIN_BUTTONS.iter().enumerate() {
                    if scale_rect(btn.rect, s, ox, oy).contains(lx, ly) {
                        *selected = i;
                        ptr.pressed_button_id = Some(btn.id);
                        return;
                    }
                }
                if scale_rect(ESC_GRAPHICS_BTN_RECT, s, ox, oy).contains(lx, ly) {
                    *selected = ESC_MAIN_BUTTONS.len();
                    ptr.pressed_button_id = Some(CMD_ESC_GRAPHICS);
                }
            }
            Self::OpenKorGraphics {
                selected, scroll, ..
            } => {
                let layout = GraphicsPanelLayout::compute(GraphicsPanelMode::InGameModal, cw, ch);
                handle_graphics_panel_press(
                    &layout, selected, scroll, lx, ly, ptr, options, vfs, actions,
                );
            }
            Self::EscSave {
                edit,
                list,
                focus_btn,
                ..
            } => {
                *focus_btn = None;
                let (s, ox, oy) = esc_sidebar_transform(ch);
                for btn in esc_save_buttons() {
                    if scale_rect(btn.rect, s, ox, oy).contains(lx, ly) {
                        if btn.id == 282 && list.items.is_empty() {
                            return;
                        }
                        ptr.pressed_button_id = Some(btn.id);
                        return;
                    }
                }
                if scale_rect(ESC_SAVE_EDIT_RECT, s, ox, oy).contains(lx, ly) {
                    edit.focused = true;
                    return;
                }
                let text_r = scale_rect(ESC_SAVE_LIST_RECT, s, ox, oy);
                let sb_r = scale_rect(ESC_SAVE_SB_RECT, s, ox, oy);
                let res = list.handle_press(lx, ly, text_r, sb_r, ListScrollSkin::EscTextures, s);
                if res != ListPressResult::None {
                    arm_list_scroll_pointer(
                        ptr,
                        list,
                        res,
                        ly,
                        sb_r,
                        ListScrollSkin::EscTextures,
                        s,
                    );
                    if res == ListPressResult::RowSelected
                        && let Some(sel) = list.selected_text().map(str::to_owned)
                    {
                        edit.set_text(sel, false);
                    }
                }
            }
            Self::EscLoad {
                list, focus_btn, ..
            } => {
                *focus_btn = None;
                let (s, ox, oy) = esc_sidebar_transform(ch);
                for btn in esc_load_buttons() {
                    if scale_rect(btn.rect, s, ox, oy).contains(lx, ly) {
                        if (btn.id == 110 || btn.id == 282) && list.items.is_empty() {
                            return;
                        }
                        ptr.pressed_button_id = Some(btn.id);
                        return;
                    }
                }
                let text_r = scale_rect(ESC_LOAD_LIST_RECT, s, ox, oy);
                let sb_r = scale_rect(ESC_LOAD_SB_RECT, s, ox, oy);
                let res = list.handle_press(lx, ly, text_r, sb_r, ListScrollSkin::EscTextures, s);
                if res != ListPressResult::None {
                    arm_list_scroll_pointer(
                        ptr,
                        list,
                        res,
                        ly,
                        sb_r,
                        ListScrollSkin::EscTextures,
                        s,
                    );
                }
            }
            Self::EscLeaveConfirm { selected, .. } => {
                let (s, ox, oy) = esc_sidebar_transform(ch);
                for (i, btn) in esc_leave_buttons().iter().enumerate() {
                    if scale_rect(btn.rect, s, ox, oy).contains(lx, ly) {
                        *selected = i;
                        ptr.pressed_button_id = Some(btn.id);
                        return;
                    }
                }
            }
            Self::EscSound { .. } => {
                let (s, ox, oy) = esc_sidebar_transform(ch);
                for btn in esc_opt_buttons() {
                    if scale_rect(btn.rect, s, ox, oy).contains(lx, ly) {
                        ptr.pressed_button_id = Some(btn.id);
                        return;
                    }
                }
                for sl in esc_sound_sliders() {
                    let cur = get_esc_sound_slider(options, sl.id);
                    match sl.handle_press(lx, ly, cur, s, ox, oy) {
                        SliderPressResult::None => {}
                        res => {
                            let v = match res {
                                SliderPressResult::LeftArrow(v) => {
                                    ptr.held_slider_arrow = Some(HeldSliderArrow::new(sl.id, -1));
                                    v
                                }
                                SliderPressResult::RightArrow(v) => {
                                    ptr.held_slider_arrow = Some(HeldSliderArrow::new(sl.id, 1));
                                    v
                                }
                                SliderPressResult::TrackDrag(v) => {
                                    ptr.dragging_slider_id = Some(sl.id);
                                    v
                                }
                                SliderPressResult::None => cur,
                            };
                            apply_esc_sound_slider(options, sl.id, v);
                            actions.push(UiAction::ApplyOptions(options.clone()));
                            return;
                        }
                    }
                }
            }
            Self::EscControls { .. } => {
                let (s, ox, oy) = esc_sidebar_transform(ch);
                for btn in esc_opt_buttons() {
                    if scale_rect(btn.rect, s, ox, oy).contains(lx, ly) {
                        ptr.pressed_button_id = Some(btn.id);
                        return;
                    }
                }
                if scale_rect(esc_agear_button().rect, s, ox, oy).contains(lx, ly) {
                    options.auto_gearbox = !options.auto_gearbox;
                    actions.push(UiAction::ApplyOptions(options.clone()));
                    return;
                }
                for sl in esc_ctrl_sliders() {
                    let cur = match sl.id {
                        175 => options.steer_sens,
                        176 => options.steer_center,
                        _ => options.ffb_force,
                    };
                    match sl.handle_press(lx, ly, cur, s, ox, oy) {
                        SliderPressResult::None => {}
                        res => {
                            let v = match res {
                                SliderPressResult::LeftArrow(v) => {
                                    ptr.held_slider_arrow = Some(HeldSliderArrow::new(sl.id, -1));
                                    v
                                }
                                SliderPressResult::RightArrow(v) => {
                                    ptr.held_slider_arrow = Some(HeldSliderArrow::new(sl.id, 1));
                                    v
                                }
                                SliderPressResult::TrackDrag(v) => {
                                    ptr.dragging_slider_id = Some(sl.id);
                                    v
                                }
                                SliderPressResult::None => cur,
                            };
                            match sl.id {
                                175 => options.steer_sens = v,
                                176 => options.steer_center = v,
                                _ => options.ffb_force = v,
                            }
                            actions.push(UiAction::ApplyOptions(options.clone()));
                            return;
                        }
                    }
                }
            }
            _ => unreachable!("routed by UiScreen::handle_pointer_press"),
        }
    }

    /// Handles right-click on Front-End screens (`Controls` clears the clicked primary/secondary
    /// slot and cancels any active capture).
    pub fn handle_secondary_pointer_press(&mut self, lx: f32, ly: f32) {
        if let Self::Controls {
            keys,
            alt_keys,
            device_idx,
            pad_keys,
            capturing,
            selected_row,
            selected_alt,
            ..
        } = self
        {
            *capturing = None;
            if let Some((row_idx, action_idx, is_alt)) = controls_grid_hit(lx, ly) {
                *selected_row = row_idx;
                if *device_idx > 0 {
                    *selected_alt = false;
                    pad_keys[action_idx] = -1;
                } else {
                    *selected_alt = is_alt;
                    if is_alt {
                        alt_keys[action_idx] = 0;
                    } else {
                        keys[action_idx] = 0;
                    }
                }
            }
        }
    }

    /// Handles pointer release: fires retail Push buttons only when released inside their rect
    /// (`Con_ButtonMouse`, `controls.cpp:1124-1143`) and ends active slider drags.
    #[allow(clippy::too_many_arguments)]
    pub fn handle_pointer_release(
        &mut self,
        lx: f32,
        ly: f32,
        cw: f32,
        ch: f32,
        ptr: &mut MenuPointerState,
        options: &mut UiOptions,
        vfs: &dyn Vfs,
        mess: &MessTable,
        active_driver: &mut String,
        active_profile: &mut String,
        active_keys: &mut [u8; 47],
        active_alt_keys: &mut [u8; 47],
    ) -> Vec<UiAction> {
        ptr.pos = (lx, ly);
        let pressed_id = ptr.pressed_button_id.take();
        ptr.clear_active();
        let Some(pressed_id) = pressed_id else {
            return Vec::new();
        };
        let mut actions = Vec::new();

        // Check outer ring buttons
        if self.is_front_end() {
            for btn in &MAIN_RING_BUTTONS {
                if btn.id == pressed_id && btn.rect.contains(lx, ly) {
                    self.activate_main_cmd(
                        btn.id,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        active_keys,
                        active_alt_keys,
                        &mut actions,
                    );
                    return actions;
                }
            }
        }

        // Verify release happened inside the same button
        if self.hovered_control_id(lx, ly, cw, ch) != Some(pressed_id) {
            return actions;
        }
        self.activate_button_id(
            pressed_id,
            options,
            vfs,
            mess,
            active_driver,
            active_profile,
            &mut actions,
        );
        actions
    }

    /// Advances continuous repeat for any held slider arrow or list scrollbar arrow/track (`ScrollBar_Draw`).
    pub fn tick_held_controls(
        &mut self,
        dt_ms: f64,
        ptr: &mut MenuPointerState,
        options: &mut UiOptions,
    ) -> Vec<UiAction> {
        let mut actions = Vec::new();
        if let Some(held) = ptr.held_slider_arrow.as_mut() {
            let delta = held.advance(dt_ms);
            if delta != 0 {
                let sid = held.slider_id;
                match self {
                    Self::SinglePlayer { .. } => match sid {
                        113 => options.sp.traffic = (options.sp.traffic + delta).clamp(0, 100),
                        114 => {
                            options.sp.day_length = (options.sp.day_length + delta).clamp(0, 100)
                        }
                        115 => options.sp.weather = (options.sp.weather + delta).clamp(0, 100),
                        _ => ptr.held_slider_arrow = None,
                    },
                    Self::MpHost { .. } => match sid {
                        113 => options.mp.traffic = (options.mp.traffic + delta).clamp(0, 100),
                        114 => {
                            options.mp.day_length = (options.mp.day_length + delta).clamp(0, 100)
                        }
                        115 => options.mp.weather = (options.mp.weather + delta).clamp(0, 100),
                        _ => ptr.held_slider_arrow = None,
                    },
                    Self::EscSound { .. } => {
                        let prev = get_esc_sound_slider(options, sid);
                        let next = (prev + delta).clamp(0, 100);
                        if next != prev {
                            apply_esc_sound_slider(options, sid, next);
                            actions.push(UiAction::ApplyOptions(options.clone()));
                        }
                    }
                    Self::EscControls { .. } => {
                        let cur_ref = match sid {
                            175 => &mut options.steer_sens,
                            176 => &mut options.steer_center,
                            177 => &mut options.ffb_force,
                            _ => {
                                ptr.held_slider_arrow = None;
                                return actions;
                            }
                        };
                        let next = (*cur_ref + delta).clamp(0, 100);
                        if next != *cur_ref {
                            *cur_ref = next;
                            actions.push(UiAction::ApplyOptions(options.clone()));
                        }
                    }
                    _ => {
                        ptr.held_slider_arrow = None;
                    }
                }
            }
        }
        if let Some(held) = ptr.held_list_scroll.as_mut() {
            let delta = held.advance(dt_ms);
            if delta != 0 {
                let lid = held.list_id;
                let target = held.target_scroll;
                let list = match self {
                    Self::SinglePlayer { list, .. }
                    | Self::DriverChoice { list, .. }
                    | Self::Records { list, .. }
                    | Self::EscSave { list, .. }
                    | Self::EscLoad { list, .. }
                        if list.id == lid =>
                    {
                        Some(list)
                    }
                    _ => None,
                };
                if let Some(list) = list {
                    let max_scroll = list.items.len().saturating_sub(list.visible_rows);
                    let mut next = list.scroll.saturating_add_signed(delta).min(max_scroll);
                    let mut done = false;
                    if let Some(t) = target {
                        let clamped_t = t.min(max_scroll);
                        if delta < 0 {
                            if list.scroll <= clamped_t {
                                next = list.scroll;
                                done = true;
                            } else if next <= clamped_t {
                                next = clamped_t;
                                done = true;
                            }
                        } else if delta > 0 {
                            if list.scroll >= clamped_t {
                                next = list.scroll;
                                done = true;
                            } else if next >= clamped_t {
                                next = clamped_t;
                                done = true;
                            }
                        }
                    }
                    list.scroll = next;
                    if done
                        || (delta < 0 && list.scroll == 0)
                        || (delta > 0 && list.scroll >= max_scroll)
                    {
                        ptr.held_list_scroll = None;
                    }
                } else {
                    ptr.held_list_scroll = None;
                }
            }
        }
        actions
    }

    /// Executes a confirmed button command ID on the active screen.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn activate_button_id(
        &mut self,
        id: i32,
        options: &mut UiOptions,
        vfs: &dyn Vfs,
        mess: &MessTable,
        active_driver: &mut String,
        active_profile: &mut String,
        actions: &mut Vec<UiAction>,
    ) {
        let ctx = ActivateCtx {
            id,
            options,
            vfs,
            mess,
            active_driver,
            active_profile,
            actions,
        };
        match self {
            Self::MainMenu { .. }
            | Self::SinglePlayer { .. }
            | Self::DriverChoice { .. }
            | Self::ExitConfirm { .. } => self.activate_front_end_button(ctx),
            Self::GraphicsOptions { .. } | Self::Controls { .. } | Self::Records { .. } => {
                self.activate_options_button(ctx)
            }
            Self::Multiplayer { .. }
            | Self::MpHost { .. }
            | Self::MpPopup { .. }
            | Self::MpConnect { .. }
            | Self::MpEscMenu { .. } => self.activate_multiplayer_button(ctx),
            Self::EscMenu { .. }
            | Self::EscSave { .. }
            | Self::EscLoad { .. }
            | Self::EscLeaveConfirm { .. }
            | Self::EscSound { .. }
            | Self::EscControls { .. }
            | Self::OpenKorGraphics { .. } => self.activate_esc_pause_button(ctx),
            Self::Loading { .. } | Self::InGame => {}
        }
    }

    fn activate_front_end_button(&mut self, ctx: ActivateCtx<'_>) {
        let ActivateCtx {
            id,
            options,
            vfs,
            active_driver,
            active_profile,
            actions,
            ..
        } = ctx;
        match self {
            Self::MainMenu { notice, .. } => {
                if notice.is_some() {
                    *notice = None;
                }
            }
            Self::SinglePlayer {
                driver_name,
                saves,
                list,
                saved_sp,
                ..
            } => match id {
                CMD_NEW_GAME => {
                    let drv = if driver_name.trim().is_empty() {
                        active_driver.clone()
                    } else {
                        driver_name.trim().to_owned()
                    };
                    let sp = options.sp;
                    actions.push(UiAction::ApplyOptions(options.clone()));
                    *self = Self::Loading { progress: 0.0 };
                    actions.push(UiAction::StartNewGame {
                        driver_name: drv,
                        options: sp,
                    });
                }
                CMD_LOAD_SAVE => {
                    if let Some(entry) = saves.get(list.selected).cloned() {
                        *self = Self::Loading { progress: 0.0 };
                        actions.push(UiAction::LoadSave {
                            profile_path: entry.profile_path,
                            save_name: entry.save_name,
                        });
                    }
                }
                CMD_CANCEL => {
                    options.sp = *saved_sp;
                    *self = Self::MainMenu {
                        selected_ring: 4,
                        notice: None,
                    };
                }
                _ => {}
            },
            Self::DriverChoice {
                edit,
                list,
                logo_idx,
                photo_idx,
                orig_logo,
                orig_photo,
                nav_row,
                ..
            } => match id {
                129 => *logo_idx = (*logo_idx + 7) % 8,
                128 => *logo_idx = (*logo_idx + 1) % 8,
                131 => *photo_idx = (*photo_idx + 50) % 51,
                130 => *photo_idx = (*photo_idx + 1) % 51,
                127 => {
                    if list.items.len() > 1
                        && let Some(sel) = list.selected_text().map(str::to_owned)
                    {
                        let deleted_active = sel.eq_ignore_ascii_case(active_driver);
                        actions.push(UiAction::DeleteDriverProfile {
                            profile_path: format!("{sel}.pl1"),
                        });
                        list.items.retain(|n| n != &sel);
                        if list.selected >= list.items.len() && !list.items.is_empty() {
                            list.selected = list.items.len() - 1;
                        }
                        list.ensure_selected_visible();
                        if let Some(next) = list.selected_text().map(str::to_owned) {
                            edit.set_text(&next, true);
                            if let Some(av) = read_pl1_avatar(vfs, &format!("{next}.pl1")) {
                                *logo_idx = av.logo_idx.clamp(0, 7);
                                *photo_idx = av.photo_idx.clamp(0, 50);
                            }
                            if deleted_active {
                                *active_driver = next.clone();
                                *active_profile = format!("{next}.pl1");
                                options.driver_logo = *logo_idx;
                                options.driver_photo = *photo_idx;
                                actions.push(UiAction::SaveDriverProfile {
                                    driver_name: next,
                                    logo_idx: *logo_idx,
                                    photo_idx: *photo_idx,
                                });
                            }
                        }
                        if list.items.len() <= 1 && *nav_row == 4 {
                            *nav_row = 3;
                        }
                    }
                }
                CMD_CANCEL => {
                    options.driver_logo = *orig_logo;
                    options.driver_photo = *orig_photo;
                    *self = Self::MainMenu {
                        selected_ring: 6,
                        notice: None,
                    };
                }
                _ => {}
            },
            Self::ExitConfirm { .. } => match id {
                153 => actions.push(UiAction::QuitApp),
                154 | CMD_CANCEL => {
                    *self = Self::MainMenu {
                        selected_ring: 7,
                        notice: None,
                    };
                }
                _ => {}
            },
            _ => unreachable!("routed by UiScreen::activate_button_id"),
        }
    }

    fn activate_options_button(&mut self, ctx: ActivateCtx<'_>) {
        let ActivateCtx {
            id,
            options,
            vfs,
            actions,
            ..
        } = ctx;
        match self {
            Self::GraphicsOptions {
                saved_res,
                saved_quality,
                saved_detail,
                saved_openkor,
                saved_cli_shadow,
                ..
            } => match id {
                CMD_GFX_DEFAULT => {
                    reset_graphics_defaults(options, vfs, actions);
                }
                CMD_CANCEL => {
                    let openkor_changed = options.openkor != **saved_openkor
                        || options.openkor_cli_shadow != **saved_cli_shadow;
                    let retail_changed = options.gfx_res_flag != *saved_res
                        || options.gfx_quality != *saved_quality
                        || options.gfx_detail != *saved_detail;
                    if openkor_changed {
                        let pacing_changed = options.openkor.vsync != saved_openkor.vsync
                            || options.openkor.max_fps != saved_openkor.max_fps
                            || options.openkor.render_interpolation
                                != saved_openkor.render_interpolation
                            || options.openkor_cli_shadow.vsync != saved_cli_shadow.vsync
                            || options.openkor_cli_shadow.max_fps != saved_cli_shadow.max_fps
                            || options.openkor_cli_shadow.render_interpolation
                                != saved_cli_shadow.render_interpolation;
                        let polish_changed = options.openkor.unified_zoom
                            != saved_openkor.unified_zoom
                            || options.openkor.zoom_xpyramid_centi
                                != saved_openkor.zoom_xpyramid_centi
                            || options.openkor.map_line_width_pct
                                != saved_openkor.map_line_width_pct
                            || options.openkor.map_icon_scale_pct
                                != saved_openkor.map_icon_scale_pct;
                        let physics_changed = options.openkor.collision_patches
                            != saved_openkor.collision_patches
                            || options.openkor_cli_shadow.collision_patches
                                != saved_cli_shadow.collision_patches;
                        options.openkor = **saved_openkor;
                        options.openkor_cli_shadow = **saved_cli_shadow;
                        options.save_openkor_ini(vfs);
                        actions.push(options.graphics_action());
                        if pacing_changed {
                            actions.push(options.pacing_action());
                        }
                        if polish_changed {
                            actions.push(options.display_hud_polish_action());
                        }
                        if physics_changed {
                            actions.push(options.collision_patches_action());
                        }
                    }
                    if retail_changed {
                        options.gfx_res_flag = *saved_res;
                        options.gfx_quality = *saved_quality;
                        options.gfx_detail = *saved_detail;
                        actions.push(UiAction::ApplyOptions(options.clone()));
                    }
                    *self = Self::MainMenu {
                        selected_ring: 0,
                        notice: None,
                    };
                }
                _ => {}
            },
            Self::Controls {
                keys,
                alt_keys,
                orig_keys,
                orig_alt_keys,
                devices,
                device_idx,
                pad_keys,
                orig_pad_keys,
                capturing,
                selected_alt,
                ..
            } => match id {
                142 => {
                    *capturing = None;
                    if *device_idx > 0 {
                        *device_idx -= 1;
                        *selected_alt = false;
                    }
                }
                143 => {
                    *capturing = None;
                    if *device_idx + 1 < devices.len() {
                        *device_idx += 1;
                        *selected_alt = false;
                    }
                }
                141 => {
                    *capturing = None;
                    if *device_idx == 0 {
                        *keys = DEFAULT_RETAIL_KEYS;
                        // Deviation DEV-016: Default restores compact secondary alternates too.
                        *alt_keys = DEFAULT_COMPACT_ALT_KEYS;
                    } else {
                        **pad_keys = DEFAULT_GAMEPAD_KEYS;
                    }
                }
                CMD_CANCEL => {
                    *capturing = None;
                    *keys = *orig_keys;
                    *alt_keys = *orig_alt_keys;
                    **pad_keys = **orig_pad_keys;
                    *self = Self::MainMenu {
                        selected_ring: 1,
                        notice: None,
                    };
                }
                _ => {}
            },
            Self::Records {
                replays,
                list,
                record_enabled,
                film_edit,
                notice,
                ..
            } => {
                if notice.is_some() {
                    if id == CMD_CANCEL {
                        *notice = None;
                    }
                    return;
                }
                match id {
                    145 => {
                        if let Some((name, _)) = replays.get(list.selected).cloned() {
                            actions.push(UiAction::PlayReplay { replay_name: name });
                        }
                    }
                    281 => {
                        if let Some((name, _)) = replays.get(list.selected).cloned() {
                            actions.push(UiAction::DeleteReplay {
                                replay_name: name.clone(),
                            });
                            replays.remove(list.selected);
                            let names: Vec<String> =
                                replays.iter().map(|(n, _)| n.clone()).collect();
                            list.set_items(names);
                        }
                    }
                    CMD_CANCEL => {
                        options.record_replay_enabled = *record_enabled;
                        options.record_replay_name = film_edit.text.clone();
                        actions.push(UiAction::SetRecordReplay {
                            enabled: *record_enabled,
                            film_name: film_edit.text.clone(),
                        });
                        *self = Self::MainMenu {
                            selected_ring: 3,
                            notice: None,
                        };
                    }
                    _ => {}
                }
            }
            _ => unreachable!("routed by UiScreen::activate_button_id"),
        }
    }

    fn activate_multiplayer_button(&mut self, ctx: ActivateCtx<'_>) {
        let ActivateCtx {
            id,
            options,
            active_driver,
            actions,
            ..
        } = ctx;
        match self {
            Self::Multiplayer {
                conn_list,
                selected_vehicle,
                selected_color,
                ..
            } => match id {
                121 => {
                    *selected_vehicle = selected_vehicle
                        .checked_sub(1)
                        .unwrap_or(MP_VEHICLE_MASK_NAMES.len() - 1);
                    options.mp.selected_vehicle = *selected_vehicle;
                }
                120 => {
                    *selected_vehicle = (*selected_vehicle + 1) % MP_VEHICLE_MASK_NAMES.len();
                    options.mp.selected_vehicle = *selected_vehicle;
                }
                122 => {
                    *selected_color = (*selected_color + 1) % 4;
                    options.mp.selected_color = *selected_color;
                }
                119 => {
                    options.mp.use_ip_address = conn_list.selected != 0;
                    options.mp.selected_vehicle = *selected_vehicle;
                    options.mp.selected_color = *selected_color;
                    *self = Self::open_mp_host(options);
                }
                118 => {
                    let use_ip = conn_list.selected != 0;
                    let veh = *selected_vehicle;
                    let col = *selected_color;
                    options.mp.use_ip_address = use_ip;
                    options.mp.selected_vehicle = veh;
                    options.mp.selected_color = col;
                    if use_ip {
                        *self = Self::open_mp_address_popup(&options.mp.ip_address);
                    } else {
                        *self = Self::MpPopup {
                            kind: MpPopupKind::ClientConnecting { connected: false },
                            selected_btn: 0,
                        };
                        actions.push(UiAction::MpStartJoin {
                            use_ip_address: false,
                            address: String::new(),
                            selected_vehicle: veh,
                            selected_color: col,
                        });
                    }
                }
                CMD_CANCEL => {
                    *self = Self::MainMenu {
                        selected_ring: 5,
                        notice: None,
                    };
                }
                _ => {}
            },
            Self::MpHost { saved_mp, .. } => match id {
                150 => options.mp.race_type = 0,
                151 => options.mp.race_type = 1,
                152 => options.mp.race_type = 2,
                111 => options.mp.arcade = true,
                112 => options.mp.arcade = false,
                124 => {
                    let mp_opts = options.mp.clone();
                    *self = Self::MpPopup {
                        kind: MpPopupKind::HostLobby {
                            players: vec![active_driver.clone()],
                        },
                        selected_btn: 0,
                    };
                    actions.push(UiAction::MpStartHost { options: mp_opts });
                }
                CMD_CANCEL => {
                    options.mp = saved_mp.clone();
                    *self = Self::MainMenu {
                        selected_ring: 5,
                        notice: None,
                    };
                }
                _ => {}
            },
            Self::MpPopup { kind, .. } => match (kind, id) {
                (MpPopupKind::Address { edit }, 1) => {
                    let addr = edit.text.trim().to_owned();
                    options.mp.ip_address = addr.clone();
                    *self = Self::MpPopup {
                        kind: MpPopupKind::ClientConnecting { connected: false },
                        selected_btn: 0,
                    };
                    actions.push(UiAction::MpStartJoin {
                        use_ip_address: true,
                        address: addr,
                        selected_vehicle: options.mp.selected_vehicle,
                        selected_color: options.mp.selected_color,
                    });
                }
                (MpPopupKind::HostLobby { .. }, 157) => {
                    actions.push(UiAction::MpLaunchGame);
                }
                (MpPopupKind::WaitOrCancel, 156) => {
                    *self = Self::MpPopup {
                        kind: MpPopupKind::ClientConnecting { connected: false },
                        selected_btn: 0,
                    };
                    actions.push(UiAction::MpRetryJoin);
                }
                (MpPopupKind::Notice { .. }, 1) | (_, 155 | CMD_CANCEL) => {
                    *self = Self::MainMenu {
                        selected_ring: 5,
                        notice: None,
                    };
                    actions.push(UiAction::MpCancelLobby);
                }
                _ => {}
            },
            Self::MpConnect { is_host, .. } => match id {
                MP_CONNECT_BTN_START if *is_host => {
                    *self = Self::InGame;
                    actions.push(UiAction::MpStartRace);
                }
                CMD_ESC_MAIN => {
                    *self = Self::MainMenu {
                        selected_ring: 5,
                        notice: None,
                    };
                    actions.push(UiAction::MpReturnToMainMenu);
                }
                _ => {}
            },
            Self::MpEscMenu { is_host, .. } => match id {
                CMD_ESC_RESTART if *is_host => {
                    *self = Self::Loading { progress: 0.0 };
                    actions.push(UiAction::MpRestartRace);
                }
                CMD_ESC_911 => {
                    *self = Self::InGame;
                    actions.push(UiAction::Call911Recovery);
                }
                CMD_ESC_CONTROLS => {
                    *self = Self::EscControls {
                        saved_sens: options.steer_sens,
                        saved_center: options.steer_center,
                        saved_force: options.ffb_force,
                        saved_autgb: options.auto_gearbox,
                        selected: 0,
                    };
                }
                CMD_ESC_SOUND => {
                    *self = Self::EscSound {
                        saved_sfx: options.sfx_vol,
                        saved_music: options.music_vol,
                        saved_engine: options.engine_vol,
                        saved_skid: options.skid_vol,
                        selected: 0,
                    };
                }
                CMD_ESC_MAIN => {
                    *self = Self::MainMenu {
                        selected_ring: 5,
                        notice: None,
                    };
                    actions.push(UiAction::MpReturnToMainMenu);
                }
                CMD_ESC_EXITSYS => {
                    actions.push(UiAction::QuitApp);
                }
                CMD_ESC_GRAPHICS => {
                    *self = Self::OpenKorGraphics {
                        return_to: OpenKorGraphicsOrigin::MpEscMenu { is_host: *is_host },
                        selected: 0,
                        scroll: 0,
                    };
                }
                _ => {}
            },
            _ => unreachable!("routed by UiScreen::activate_button_id"),
        }
    }

    fn activate_esc_pause_button(&mut self, ctx: ActivateCtx<'_>) {
        let ActivateCtx {
            id,
            options,
            vfs,
            mess,
            active_profile,
            actions,
            ..
        } = ctx;
        match self {
            Self::EscMenu { .. } => match id {
                CMD_ESC_SAVE => {
                    *self = Self::open_esc_save(vfs, active_profile, 0, mess);
                }
                CMD_LOAD_SAVE => {
                    *self = Self::open_esc_load(vfs, active_profile);
                }
                CMD_ESC_RESTART => {
                    *self = Self::Loading { progress: 0.0 };
                    actions.push(UiAction::RestartGame);
                }
                CMD_ESC_911 => {
                    *self = Self::InGame;
                    actions.push(UiAction::Call911Recovery);
                    actions.push(UiAction::SetPaused(false));
                }
                CMD_ESC_CONTROLS => {
                    *self = Self::EscControls {
                        saved_sens: options.steer_sens,
                        saved_center: options.steer_center,
                        saved_force: options.ffb_force,
                        saved_autgb: options.auto_gearbox,
                        selected: 0,
                    };
                }
                CMD_ESC_GRAPHICS => {
                    *self = Self::OpenKorGraphics {
                        return_to: OpenKorGraphicsOrigin::EscMenu,
                        selected: 0,
                        scroll: 0,
                    };
                }
                CMD_ESC_SOUND => {
                    *self = Self::EscSound {
                        saved_sfx: options.sfx_vol,
                        saved_music: options.music_vol,
                        saved_engine: options.engine_vol,
                        saved_skid: options.skid_vol,
                        selected: 0,
                    };
                }
                CMD_ESC_MAIN => {
                    *self = Self::EscLeaveConfirm {
                        target: EscLeaveTarget::MainMenu,
                        selected: 0,
                    };
                }
                CMD_ESC_EXITSYS => {
                    *self = Self::EscLeaveConfirm {
                        target: EscLeaveTarget::QuitToOs,
                        selected: 0,
                    };
                }
                _ => {}
            },
            Self::EscSave {
                profile_path,
                edit,
                list,
                after_save,
                focus_btn,
            } => match id {
                173 => {
                    let target = if edit.text.trim().is_empty() {
                        "Б.СОХР".to_owned()
                    } else {
                        edit.text.trim().to_owned()
                    };
                    // Defer screen exit / ReturnToMainMenu / QuitApp to `LiveGameSession` ONLY on
                    // `Ok(())` from `save_game_with_thumbnail` so a write error never loses progress.
                    actions.push(UiAction::SaveGame {
                        profile_path: profile_path.clone(),
                        save_name: target,
                        after_save: *after_save,
                    });
                }
                282 => {
                    if let Some(sel) = list.selected_text().map(str::to_owned) {
                        actions.push(UiAction::DeleteSave {
                            profile_path: profile_path.clone(),
                            save_name: sel.clone(),
                        });
                        list.items.retain(|n| n != &sel);
                        if list.selected >= list.items.len() && !list.items.is_empty() {
                            list.selected = list.items.len() - 1;
                        }
                        list.ensure_selected_visible();
                        if list.items.is_empty() && *focus_btn == Some(1) {
                            *focus_btn = Some(0);
                        }
                    }
                }
                172 | CMD_CANCEL => {
                    *self = Self::EscMenu { selected: 0 };
                }
                _ => {}
            },
            Self::EscLoad {
                profile_path,
                list,
                focus_btn,
                ..
            } => match id {
                CMD_LOAD_SAVE => {
                    if let Some(sel) = list.selected_text().map(str::to_owned) {
                        let prof = profile_path.clone();
                        *self = Self::Loading { progress: 0.0 };
                        actions.push(UiAction::LoadSave {
                            profile_path: prof,
                            save_name: sel,
                        });
                    }
                }
                282 => {
                    if let Some(sel) = list.selected_text().map(str::to_owned) {
                        actions.push(UiAction::DeleteSave {
                            profile_path: profile_path.clone(),
                            save_name: sel.clone(),
                        });
                        list.items.retain(|n| n != &sel);
                        if list.selected >= list.items.len() && !list.items.is_empty() {
                            list.selected = list.items.len() - 1;
                        }
                        list.ensure_selected_visible();
                        if list.items.is_empty() && matches!(*focus_btn, Some(0 | 1)) {
                            *focus_btn = Some(2);
                        }
                    }
                }
                172 | CMD_CANCEL => {
                    *self = Self::EscMenu { selected: 1 };
                }
                _ => {}
            },
            Self::EscLeaveConfirm { target, .. } => match id {
                170 => {
                    let route = target.code();
                    *self = Self::open_esc_save(vfs, active_profile, route, mess);
                }
                171 => match target {
                    EscLeaveTarget::MainMenu => {
                        *self = Self::MainMenu {
                            selected_ring: 4,
                            notice: None,
                        };
                        actions.push(UiAction::ReturnToMainMenu);
                    }
                    EscLeaveTarget::QuitToOs => {
                        actions.push(UiAction::QuitApp);
                    }
                },
                172 | CMD_CANCEL => {
                    let sel = match target {
                        EscLeaveTarget::MainMenu => 6,
                        EscLeaveTarget::QuitToOs => 7,
                    };
                    *self = Self::EscMenu { selected: sel };
                }
                _ => {}
            },
            Self::EscSound {
                saved_sfx,
                saved_music,
                saved_engine,
                saved_skid,
                ..
            } => match id {
                184 => {
                    // Retail `ok` (`184`) applies & resumes gameplay directly!
                    actions.push(UiAction::ApplyOptions(options.clone()));
                    *self = Self::InGame;
                    actions.push(UiAction::SetPaused(false));
                }
                CMD_CANCEL => {
                    options.sfx_vol = *saved_sfx;
                    options.music_vol = *saved_music;
                    options.engine_vol = *saved_engine;
                    options.skid_vol = *saved_skid;
                    options.master_volume = f32::from(options.sfx_vol) / 100.0;
                    options.music_enabled = options.music_vol >= 5;
                    actions.push(UiAction::ApplyOptions(options.clone()));
                    *self = Self::EscMenu { selected: 5 };
                }
                _ => {}
            },
            Self::EscControls {
                saved_sens,
                saved_center,
                saved_force,
                saved_autgb,
                ..
            } => match id {
                184 => {
                    actions.push(UiAction::ApplyOptions(options.clone()));
                    *self = Self::InGame;
                    actions.push(UiAction::SetPaused(false));
                }
                CMD_CANCEL => {
                    options.steer_sens = *saved_sens;
                    options.steer_center = *saved_center;
                    options.ffb_force = *saved_force;
                    options.auto_gearbox = *saved_autgb;
                    actions.push(UiAction::ApplyOptions(options.clone()));
                    *self = Self::EscMenu { selected: 4 };
                }
                _ => {}
            },
            Self::OpenKorGraphics { return_to, .. } => {
                if id == ID_GFX_BACK || id == CMD_CANCEL {
                    *self = match *return_to {
                        OpenKorGraphicsOrigin::EscMenu => Self::EscMenu {
                            selected: ESC_MAIN_BUTTONS.len(),
                        },
                        OpenKorGraphicsOrigin::MpEscMenu { is_host } => Self::MpEscMenu {
                            selected: mp_esc_buttons(is_host).len(),
                            is_host,
                        },
                    };
                }
            }
            _ => unreachable!("routed by UiScreen::activate_button_id"),
        }
    }
}
