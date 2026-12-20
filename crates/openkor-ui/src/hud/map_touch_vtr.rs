use crate::draw_list::{TextAlign, UiColor, UiDrawList, UiFontId, UiImageRef, UiRect};
use crate::input::{
    TouchContextButton, TouchDrawerButton, TouchDriveState, TouchHudConfig, TouchQuickButton,
    TouchSteerMode, touch_boost_rects_ex, touch_context_button_rects, touch_control_rects_ex,
    touch_drawer_layout, touch_gear_rects_ex, touch_quick_button_rects_ex,
    touch_slider_half_travel, touch_ui_scale,
};
use crate::mess::MessTable;
use crate::openkor_settings::{
    MAP_ICON_SCALE_PCT_MAX, MAP_ICON_SCALE_PCT_MIN, MAP_LINE_WIDTH_PCT_MAX, MAP_LINE_WIDTH_PCT_MIN,
};

use super::{
    HudSnapshot, HudState, MapPresentKind, MapServiceKind, ReplayHudSnapshot, TopHudConfig,
};

/// Strict 1:1 port of `Map_Draw` with Deviation DEV-004
/// isotropic widescreen projection anchored at the retail 4:3 left margin (`x = W / 20`).
pub(super) fn draw_retail_map(
    dl: &mut UiDrawList,
    snap: &HudSnapshot,
    mess: &MessTable,
    vw: f32,
    vh: f32,
    minimap: bool,
) {
    if snap.map_roads.is_empty() {
        return;
    }

    let [min_x, min_ny, max_x, max_ny] = snap.map_bounds;
    let span_x = (max_x - min_x).max(1.0);
    let span_y = (max_ny - min_ny).max(1.0);

    // Deviation DEV-004: `LogicalCanvas::FullViewport` already uses square native pixels, so
    // project directly with a single isotropic scale `s` bounded to a 4:3 reference width `map_w`
    // rather than applying a legacy 4:3-backbuffer Hor+ horizontal shrink.
    let map_w = vw.min(vh * (4.0 / 3.0));
    let is_wide = vw > vh * (4.0 / 3.0) + 0.5;

    let box_x0 = vw / 20.0;
    let box_w = (map_w / 3.0 - map_w / 10.0).max(1.0);
    let box_x1 = box_x0 + box_w;
    let box_y0 = vh / 4.0;
    let box_y1 = vh - vh / 4.0;

    let full_left = if is_wide { vw / 20.0 } else { 40.0 };
    let (sx, sy) = if minimap {
        (
            (map_w - 80.0).max(1.0) / span_x * 2.0,
            (vh - 130.0).max(1.0) / span_y * 2.0,
        )
    } else {
        let avail_w = (map_w - 80.0).min(vw - full_left - 40.0).max(1.0);
        (avail_w / span_x, (vh - 130.0).max(1.0) / span_y)
    };
    let s = sx.min(sy);
    let cp_x = snap.player_pos[0];
    let cp_ny = -snap.player_pos[1];

    let (ox, oy) = if minimap {
        ((box_x0 + box_x1) * 0.5 - cp_x * s, vh / 2.0 - cp_ny * s)
    } else {
        (full_left - s * min_x, 40.0 - s * min_ny)
    };

    let out_of_box = |mx: f32, my: f32| -> bool {
        minimap && (mx < box_x0 || mx > box_x1 || my < box_y0 || my > box_y1)
    };

    // Minimap blue border (`Pixel_Pack(0, 120, 255)`, `game_shell.cpp:10514-10521`)
    if minimap {
        let bh = (box_y1 - box_y0).max(1.0);
        dl.rect_outline(
            UiRect::new(box_x0, box_y0, box_w, bh),
            1.5,
            UiColor::MAP_BORDER_BLUE,
        );
        dl.set_scissor(Some(UiRect::new(box_x0, box_y0, box_w, bh)));
    }

    // 1. Roads (`Pixel_Pack(0, 255, 120)`, `game_shell.cpp:10528-10547`)
    // Use segment AABB rejection instead of per-endpoint rejection so long road segments
    // crossing the minimap border are clipped cleanly by the active scissor rather than dropped.
    let line_mul = if snap.map_line_width_pct == 0 {
        1.0
    } else {
        (snap
            .map_line_width_pct
            .clamp(MAP_LINE_WIDTH_PCT_MIN, MAP_LINE_WIDTH_PCT_MAX) as f32)
            / 100.0
    };
    let road_thick = (if minimap { 1.5 } else { 1.25 }) * line_mul;
    for seg in snap.map_roads.iter() {
        let rx0 = s * seg.x0 + ox;
        let ry0 = s * (-seg.y0) + oy;
        let rx1 = s * seg.x1 + ox;
        let ry1 = s * (-seg.y1) + oy;
        if minimap
            && (rx0.max(rx1) < box_x0
                || rx0.min(rx1) > box_x1
                || ry0.max(ry1) < box_y0
                || ry0.min(ry1) > box_y1)
        {
            continue;
        }
        dl.line(rx0, ry0, rx1, ry1, road_thick, UiColor::MAP_ROAD_GREEN);
    }

    let icon_mul = if snap.map_icon_scale_pct == 0 {
        1.0
    } else {
        (snap
            .map_icon_scale_pct
            .clamp(MAP_ICON_SCALE_PCT_MIN, MAP_ICON_SCALE_PCT_MAX) as f32)
            / 100.0
    };
    let icon_scale = (vh / 768.0).clamp(0.75, 2.0) * icon_mul;
    let draw_icon = |dl: &mut UiDrawList, mx: f32, my: f32, name: &str| {
        dl.image_native_centered(UiImageRef::esc16(name), mx, my, icon_scale, true, true);
    };

    // Blinking animation phase (`phase in 0..6`, `blink in 0..=3`, `game_shell.cpp:10603-10607`)
    let phase = ((snap.game_time_secs * 8.0).floor() as i64).rem_euclid(6) as usize;
    let blink = if phase > 3 { 6 - phase } else { phase };

    // 1.5. Roadside presents: yellow semitrailers (`I_trailer.msk`), plus `SLMAP`-revealed boxes
    //      (`I_box.msk`) and tanks (`I_tank.msk`) (`Map_Draw`, `game_shell.cpp:10644-10686`).
    for pr in &snap.map_presents {
        let px = pr.x * s + ox;
        let py = (-pr.y) * s + oy;
        if out_of_box(px, py) {
            continue;
        }
        let msk = match pr.kind {
            MapPresentKind::Trailer => "m_16\\i_trailer.msk",
            MapPresentKind::Box => "m_16\\i_box.msk",
            MapPresentKind::Tank => "m_16\\i_tank.msk",
        };
        draw_icon(dl, px, py, msk);
    }

    // 2. Non-order towns, gas holders, and fuel stations (`game_shell.cpp:10609-10632`)
    for town in snap.map_towns.iter() {
        let tx = town.x * s + ox;
        let ty = (-town.y) * s + oy;
        if out_of_box(tx, ty) {
            continue;
        }
        if snap.active_order_dest_towns.contains(&town.index) {
            continue;
        }
        if (town.flags & 1) != 0 {
            draw_icon(dl, tx, ty, "m_16\\i_gazhold.msk");
        } else if (town.flags & 2) != 0 {
            if minimap {
                draw_icon(dl, tx, ty, "m_16\\i_fuel0.msk");
            }
        } else {
            draw_icon(dl, tx, ty, "m_16\\i_city0.msk");
        }
    }

    // 3. Active obstacles (`m_16\I_debris.msk`, `game_shell.cpp:10634-10644`)
    for ob in &snap.map_obstacles {
        let rx = ob.x * s + ox;
        let ry = (-ob.y) * s + oy;
        if !out_of_box(rx, ry) {
            draw_icon(dl, rx, ry, "m_16\\i_debris.msk");
        }
    }

    // 4. Race Ring at world `(-3000.0, -2750.0)` -> `py = +2750.0` (`game_shell.cpp:10646-10652`)
    let ring_x = ox - s * 3000.0;
    let ring_y = oy + s * 2750.0;
    if !out_of_box(ring_x, ring_y) {
        draw_icon(dl, ring_x, ring_y, "m_16\\i_race.msk");
        let ring_lbl = mess.get_cp1251(88);
        if !ring_lbl.is_empty() {
            dl.text_bytes_retail(
                UiFontId::Matrix1Fon,
                ring_x - 20.0 * icon_mul,
                ring_y - 5.0 * icon_mul,
                icon_scale,
                UiColor::WHITE,
                TextAlign::Left,
                None,
                ring_lbl,
            );
        }
    }

    // 5. Service & parking nodes (`mapSto` / `mapPark`, `game_shell.cpp:10655-10672`)
    for svc in snap.map_service_nodes.iter() {
        let rx = svc.x * s + ox;
        let ry = (-svc.y) * s + oy;
        if out_of_box(rx, ry) {
            continue;
        }
        match svc.kind {
            MapServiceKind::Repair if minimap => {
                draw_icon(dl, rx, ry, "m_16\\i_repair.msk");
            }
            MapServiceKind::Parking => {
                draw_icon(dl, rx, ry, "m_16\\i_park.msk");
            }
            MapServiceKind::Repair => {}
        }
    }

    // 6. Town names (`matrix1.fon`, `game_shell.cpp:10674-10687`)
    for town in snap.map_towns.iter() {
        if (town.flags & 1) != 0 || ((town.flags & 2) != 0 && !minimap) {
            continue;
        }
        let tx = town.x * s + ox;
        let ty = (-town.y) * s + oy;
        if out_of_box(tx, ty) {
            continue;
        }
        dl.text_retail(
            UiFontId::Matrix1Fon,
            tx - 20.0 * icon_mul,
            ty - 5.0 * icon_mul,
            icon_scale,
            UiColor::WHITE,
            TextAlign::Left,
            None,
            &town.name,
        );
    }

    // 7. Other vehicles & hired drivers (`I_tr_myc.msk` / `I_tr_opp.msk`, `game_shell.cpp:10691-10743`)
    for veh in &snap.map_vehicles {
        let vx = veh.x * s + ox;
        let vy = (-veh.y) * s + oy;
        if out_of_box(vx, vy) {
            continue;
        }
        let msk = if veh.is_owned {
            "m_16\\i_tr_myc.msk"
        } else {
            "m_16\\i_tr_opp.msk"
        };
        draw_icon(dl, vx, vy, msk);
    }

    // 8. Blinking active order destination towns (`game_shell.cpp:10745-10765`)
    for town in snap.map_towns.iter() {
        if !snap.active_order_dest_towns.contains(&town.index) {
            continue;
        }
        let tx = town.x * s + ox;
        let ty = (-town.y) * s + oy;
        if out_of_box(tx, ty) {
            continue;
        }
        if (town.flags & 1) != 0 {
            draw_icon(dl, tx, ty, "m_16\\i_gazhold.msk");
        } else if (town.flags & 2) != 0 {
            let name = format!("m_16\\i_fuel{blink}.msk");
            draw_icon(dl, tx, ty, &name);
        } else {
            let name = format!("m_16\\i_city{blink}.msk");
            draw_icon(dl, tx, ty, &name);
        }
    }

    // 9. Animated 24-heading x 6-phase player truck (`m_16\I_tr_my%02d_%d.msk`, `game_shell.cpp:10481-10494, 10767-10769`)
    let heading = map_player_heading(snap.player_forward, snap.player_yaw);
    let px_pos = cp_x * s + ox;
    let py_pos = cp_ny * s + oy;
    let player_icon = format!("m_16\\i_tr_my{heading:02}_{phase}.msk");
    draw_icon(dl, px_pos, py_pos, &player_icon);

    if minimap {
        dl.set_scissor(None);
    }
}

/// Computes the exact retail 24-sector heading `0..24` (`game_shell.cpp:10481-10493`).
#[must_use]
fn map_player_heading(fwd: [f32; 3], fallback_yaw: f32) -> usize {
    let len = f64::from(fwd[0]).hypot(f64::from(fwd[1]));
    let (fx, fy) = if len > 1e-4 {
        (f64::from(fwd[0]) / len, f64::from(fwd[1]) / len)
    } else {
        (
            -f64::from(fallback_yaw).sin(),
            f64::from(fallback_yaw).cos(),
        )
    };
    // Retail `mp_702620 = (0, 1, 0)` (North = +Y), `mp_64ebc0 = 12 / pi = 3.8197187`
    let c = fy.clamp(-1.0, 1.0);
    let mut a = (c.acos() * 3.819_718_699_362_864_5) as i32;
    if fx < 0.0 {
        a = 24 - a;
    }
    a.rem_euclid(24) as usize
}

fn format_touch_gear_badge(auto_gearbox: bool, gear: i32) -> String {
    let prefix = if auto_gearbox { 'A' } else { 'M' };
    match gear {
        0 => format!("{prefix}:R"),
        1 => format!("{prefix}:N"),
        g if g >= 2 => format!("{prefix}:{}", g - 1),
        _ => format!("{prefix}:-"),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_touch_overlay(
    dl: &mut UiDrawList,
    vw: f32,
    vh: f32,
    state: TouchDriveState,
    snap: &HudSnapshot,
    hud: &HudState,
    top_hud: TopHudConfig,
    touch_cfg: TouchHudConfig,
    drawer_open: bool,
    blink: bool,
) {
    let s = touch_ui_scale(vh);
    let (steer_rect, brk_rect, gas_rect) = touch_control_rects_ex(vw, vh, touch_cfg);
    let park_on = state.handbrake || snap.handbrake_on;

    draw_touch_steering(dl, vw, vh, s, steer_rect, state, touch_cfg.steer_mode);
    draw_touch_pedals_and_gears(
        dl, vw, vh, s, brk_rect, gas_rect, state, snap, touch_cfg, park_on,
    );
    draw_touch_top_strip(
        dl,
        vw,
        vh,
        s,
        snap,
        top_hud,
        touch_cfg,
        drawer_open,
        park_on,
        blink,
    );
    if drawer_open {
        draw_touch_cab_drawer(dl, vw, vh, s, state, snap, hud, top_hud, touch_cfg, park_on);
    }
}

fn draw_touch_steering(
    dl: &mut UiDrawList,
    vw: f32,
    vh: f32,
    s: f32,
    steer_rect: UiRect,
    state: TouchDriveState,
    steer_mode: TouchSteerMode,
) {
    // 1. Steering: discrete `< / >` pads OR floating horizontal analog slider.
    match steer_mode {
        TouchSteerMode::Buttons => {
            let half_w = steer_rect.w * 0.5;
            let split_gap = 2.0 * s;
            let left_rect =
                UiRect::new(steer_rect.x, steer_rect.y, half_w - split_gap, steer_rect.h);
            let right_rect = UiRect::new(
                steer_rect.x + half_w + split_gap,
                steer_rect.y,
                half_w - split_gap,
                steer_rect.h,
            );
            let left_col = if state.steer < -0.1 {
                UiColor::rgba(70, 140, 210, 185)
            } else {
                UiColor::rgba(20, 28, 38, 125)
            };
            let right_col = if state.steer > 0.1 {
                UiColor::rgba(70, 140, 210, 185)
            } else {
                UiColor::rgba(20, 28, 38, 125)
            };
            dl.panel(left_rect, left_col, UiColor::PANEL_BORDER);
            dl.text(
                UiFontId::LargeFon,
                left_rect.x + left_rect.w * 0.5,
                left_rect.y + left_rect.h * 0.35,
                s,
                UiColor::WHITE,
                TextAlign::Center,
                "<",
            );
            dl.panel(right_rect, right_col, UiColor::PANEL_BORDER);
            dl.text(
                UiFontId::LargeFon,
                right_rect.x + right_rect.w * 0.5,
                right_rect.y + right_rect.h * 0.35,
                s,
                UiColor::WHITE,
                TextAlign::Center,
                ">",
            );
        }
        TouchSteerMode::Slider => {
            let half_travel = touch_slider_half_travel(vw, vh);
            let (cx, cy) = state.slider_origin.unwrap_or((
                steer_rect.x + steer_rect.w * 0.5,
                steer_rect.y + steer_rect.h * 0.5,
            ));
            let track_h = 24.0 * s;
            let track_rect = UiRect::new(
                cx - half_travel,
                cy - track_h * 0.5,
                half_travel * 2.0,
                track_h,
            );
            dl.panel(
                track_rect,
                UiColor::rgba(18, 26, 36, 130),
                UiColor::PANEL_BORDER,
            );
            // Center tick line
            dl.line(
                cx,
                cy - track_h * 0.75,
                cx,
                cy + track_h * 0.75,
                (1.5 * s).max(1.0),
                UiColor::rgba(200, 220, 240, 175),
            );
            let knob_w = 34.0 * s;
            let knob_h = 42.0 * s;
            let knob_cx = cx + state.steer.clamp(-1.0, 1.0) * half_travel;
            let knob_rect = UiRect::new(knob_cx - knob_w * 0.5, cy - knob_h * 0.5, knob_w, knob_h);
            let (knob_bg, knob_border) = if state.analog_steer {
                (UiColor::rgba(65, 145, 225, 210), UiColor::CYAN)
            } else {
                (UiColor::rgba(36, 52, 72, 165), UiColor::PANEL_BORDER)
            };
            dl.panel(knob_rect, knob_bg, knob_border);
            dl.text(
                UiFontId::Mono8x16,
                knob_cx,
                knob_rect.y + (knob_rect.h - 16.0 * s) * 0.5,
                s,
                UiColor::WHITE,
                TextAlign::Center,
                "<>",
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_touch_pedals_and_gears(
    dl: &mut UiDrawList,
    vw: f32,
    vh: f32,
    s: f32,
    brk_rect: UiRect,
    gas_rect: UiRect,
    state: TouchDriveState,
    snap: &HudSnapshot,
    touch_cfg: TouchHudConfig,
    park_on: bool,
) {
    // 2. Two-zone tall pedals (`BRK`/`BRK+` and `GAS`/`GAS+`)
    let brake_col = if state.brake > 0.1 && !state.boost {
        UiColor::rgba(210, 50, 50, 195)
    } else {
        UiColor::rgba(45, 20, 22, 130)
    };
    let gas_col = if state.gas > 0.1 && !state.boost {
        UiColor::rgba(50, 180, 75, 195)
    } else {
        UiColor::rgba(20, 42, 26, 130)
    };
    let (brk_boost_rect, gas_boost_rect) = touch_boost_rects_ex(vw, vh, touch_cfg);
    let brk_boost_col = if state.brake > 0.1 && state.boost {
        UiColor::rgba(235, 95, 35, 215)
    } else {
        UiColor::rgba(58, 24, 18, 135)
    };
    let gas_boost_col = if state.gas > 0.1 && state.boost {
        UiColor::rgba(140, 215, 45, 215)
    } else {
        UiColor::rgba(28, 48, 22, 135)
    };
    dl.panel(brk_boost_rect, brk_boost_col, UiColor::AMBER);
    dl.text(
        UiFontId::MenuSft,
        brk_boost_rect.x + brk_boost_rect.w * 0.5,
        brk_boost_rect.y + brk_boost_rect.h * 0.32,
        s,
        UiColor::WHITE,
        TextAlign::Center,
        "BRK+",
    );
    dl.panel(gas_boost_rect, gas_boost_col, UiColor::rgb(170, 235, 60));
    dl.text(
        UiFontId::MenuSft,
        gas_boost_rect.x + gas_boost_rect.w * 0.5,
        gas_boost_rect.y + gas_boost_rect.h * 0.32,
        s,
        UiColor::WHITE,
        TextAlign::Center,
        "GAS+",
    );
    dl.panel(brk_rect, brake_col, UiColor::RED);
    dl.text(
        UiFontId::MenuSft,
        brk_rect.x + brk_rect.w * 0.5,
        brk_rect.y + brk_rect.h * 0.40,
        s,
        UiColor::WHITE,
        TextAlign::Center,
        "BRK",
    );
    dl.panel(gas_rect, gas_col, UiColor::GREEN);
    dl.text(
        UiFontId::MenuSft,
        gas_rect.x + gas_rect.w * 0.5,
        gas_rect.y + gas_rect.h * 0.40,
        s,
        UiColor::WHITE,
        TextAlign::Center,
        "GAS",
    );

    // 3. Gear shifter block directly above pedals (`R`/`D` in Auto, `G-`/`G+` in Manual)
    let (gear_dn_rect, gear_up_rect) = touch_gear_rects_ex(vw, vh, touch_cfg);
    let (dn_label, up_label) = if snap.auto_gearbox {
        ("R", "D")
    } else {
        ("G-", "G+")
    };
    let in_reverse = snap.gear == 0;
    let in_drive = snap.gear >= 2;
    let (dn_bg, dn_border) = if snap.auto_gearbox && in_reverse {
        (UiColor::rgba(170, 52, 40, 200), UiColor::AMBER)
    } else {
        (UiColor::rgba(22, 28, 38, 150), UiColor::PANEL_BORDER)
    };
    let (up_bg, up_border) = if snap.auto_gearbox && in_drive {
        (UiColor::rgba(32, 135, 68, 200), UiColor::GREEN)
    } else {
        (UiColor::rgba(22, 28, 38, 150), UiColor::PANEL_BORDER)
    };
    dl.panel(gear_dn_rect, dn_bg, dn_border);
    dl.text(
        UiFontId::Mono8x16,
        gear_dn_rect.x + gear_dn_rect.w * 0.5,
        gear_dn_rect.y + (gear_dn_rect.h - 16.0 * s) * 0.5,
        s,
        UiColor::WHITE,
        TextAlign::Center,
        dn_label,
    );
    dl.panel(gear_up_rect, up_bg, up_border);
    dl.text(
        UiFontId::Mono8x16,
        gear_up_rect.x + gear_up_rect.w * 0.5,
        gear_up_rect.y + (gear_up_rect.h - 16.0 * s) * 0.5,
        s,
        UiColor::WHITE,
        TextAlign::Center,
        up_label,
    );

    // Compact live gear + parking-brake status pill above the gear buttons
    let gear_span_x = gear_dn_rect.x;
    let gear_span_w = (gear_up_rect.x + gear_up_rect.w) - gear_dn_rect.x;
    let badge_h = 22.0 * s;
    let badge_y = (gear_dn_rect.y - badge_h - 4.0 * s).max(0.0);
    let gear_text = format_touch_gear_badge(snap.auto_gearbox, snap.gear);
    let gear_badge_w = if park_on {
        (gear_span_w - 6.0 * s) * 0.5
    } else {
        gear_span_w * 0.54
    };
    let gear_badge_x = if park_on {
        gear_span_x
    } else {
        gear_span_x + (gear_span_w - gear_badge_w) * 0.5
    };
    let gear_badge_rect = UiRect::new(gear_badge_x, badge_y, gear_badge_w, badge_h);
    let gear_text_col = if in_reverse {
        UiColor::AMBER
    } else if in_drive {
        UiColor::GREEN
    } else {
        UiColor::WHITE
    };
    dl.panel(
        gear_badge_rect,
        UiColor::rgba(14, 18, 24, 165),
        UiColor::PANEL_BORDER,
    );
    dl.text(
        UiFontId::Mono8x16,
        gear_badge_rect.x + gear_badge_rect.w * 0.5,
        gear_badge_rect.y + (gear_badge_rect.h - 16.0 * s) * 0.5,
        s,
        gear_text_col,
        TextAlign::Center,
        gear_text,
    );
    if park_on {
        let park_rect = UiRect::new(
            gear_badge_rect.x + gear_badge_rect.w + 6.0 * s,
            badge_y,
            gear_badge_w,
            badge_h,
        );
        dl.panel(park_rect, UiColor::rgba(165, 36, 36, 205), UiColor::RED);
        dl.text(
            UiFontId::Mono8x16,
            park_rect.x + park_rect.w * 0.5,
            park_rect.y + (park_rect.h - 16.0 * s) * 0.5,
            s,
            UiColor::WHITE,
            TextAlign::Center,
            "PARK",
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_touch_top_strip(
    dl: &mut UiDrawList,
    vw: f32,
    vh: f32,
    s: f32,
    snap: &HudSnapshot,
    top_hud: TopHudConfig,
    touch_cfg: TouchHudConfig,
    drawer_open: bool,
    park_on: bool,
    blink: bool,
) {
    // 4. Permanent top-right quick row (`...`, `CAM`, `CB`, `F4`, `MAP`, `||`)
    let is_mp = snap.mp_mode != 0;
    let is_truckball = is_mp && snap.mp_race_type == 2;
    for (btn, label, r) in touch_quick_button_rects_ex(vw, vh, top_hud, touch_cfg) {
        let disabled = match btn {
            TouchQuickButton::Radio | TouchQuickButton::CompanyF4 => is_mp,
            TouchQuickButton::Map => is_truckball,
            _ => false,
        };
        let (bg, border, text_col) = if disabled {
            (
                UiColor::rgba(16, 20, 26, 95),
                UiColor::rgba(90, 100, 110, 120),
                UiColor::rgba(150, 160, 170, 160),
            )
        } else if btn == TouchQuickButton::Drawer && drawer_open {
            (
                UiColor::rgba(36, 110, 175, 210),
                UiColor::CYAN,
                UiColor::WHITE,
            )
        } else if btn == TouchQuickButton::Drawer && park_on {
            (
                UiColor::rgba(110, 38, 34, 185),
                UiColor::RED,
                UiColor::WHITE,
            )
        } else {
            (
                UiColor::rgba(16, 22, 30, 155),
                UiColor::PANEL_BORDER,
                UiColor::WHITE,
            )
        };
        dl.panel(r, bg, border);
        dl.text(
            UiFontId::Mono8x16,
            r.x + r.w * 0.5,
            r.y + (r.h - 16.0 * s) * 0.5,
            s,
            text_col,
            TextAlign::Center,
            label,
        );
    }

    // 5. Contextual action strip (`+`, `START`, `911`, `WIPER`, `LIGHT`, `TRAIL`)
    for (btn, label, r) in touch_context_button_rects(vw, vh, top_hud, touch_cfg, snap) {
        let (bg, border, text_col) = match btn {
            TouchContextButton::Interact => (
                UiColor::rgba(30, 125, 55, 210),
                UiColor::GREEN,
                UiColor::WHITE,
            ),
            TouchContextButton::StartEngine => {
                if blink {
                    (
                        UiColor::rgba(215, 130, 20, 225),
                        UiColor::RETAIL_YELLOW,
                        UiColor::WHITE,
                    )
                } else {
                    (
                        UiColor::rgba(145, 78, 16, 205),
                        UiColor::AMBER,
                        UiColor::WHITE,
                    )
                }
            }
            TouchContextButton::Emergency911 => (
                UiColor::rgba(175, 36, 36, 215),
                UiColor::RED,
                UiColor::WHITE,
            ),
            TouchContextButton::Wipers => {
                if snap.wipers_on {
                    (
                        UiColor::rgba(32, 128, 168, 210),
                        UiColor::CYAN,
                        UiColor::WHITE,
                    )
                } else {
                    (
                        UiColor::rgba(22, 42, 62, 180),
                        UiColor::CYAN,
                        UiColor::WHITE,
                    )
                }
            }
            TouchContextButton::Lights => {
                if snap.headlights_on {
                    (
                        UiColor::rgba(170, 140, 28, 210),
                        UiColor::RETAIL_YELLOW,
                        UiColor::WHITE,
                    )
                } else {
                    (
                        UiColor::rgba(42, 38, 22, 180),
                        UiColor::AMBER,
                        UiColor::WHITE,
                    )
                }
            }
            TouchContextButton::Trailer => {
                if snap.trailer_hitched {
                    (
                        UiColor::rgba(26, 120, 108, 205),
                        UiColor::CYAN,
                        UiColor::WHITE,
                    )
                } else {
                    (
                        UiColor::rgba(26, 72, 48, 195),
                        UiColor::GREEN,
                        UiColor::WHITE,
                    )
                }
            }
        };
        dl.panel(r, bg, border);
        dl.text(
            UiFontId::Mono8x16,
            r.x + r.w * 0.5,
            r.y + (r.h - 16.0 * s) * 0.5,
            s,
            text_col,
            TextAlign::Center,
            label,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_touch_cab_drawer(
    dl: &mut UiDrawList,
    vw: f32,
    vh: f32,
    s: f32,
    state: TouchDriveState,
    snap: &HudSnapshot,
    hud: &HudState,
    top_hud: TopHudConfig,
    touch_cfg: TouchHudConfig,
    park_on: bool,
) {
    // 6. Expandable Cab Drawer (`...`)
    let is_mp = snap.mp_mode != 0;
    let is_truckball = is_mp && snap.mp_race_type == 2;
    let (panel_rect, buttons) = touch_drawer_layout(vw, vh, top_hud, touch_cfg);
    dl.panel(
        panel_rect,
        UiColor::rgba(12, 17, 24, 215),
        UiColor::PANEL_BORDER,
    );
    let pager_active =
        snap.pager.visible || snap.pager.scroll_chars > 1 || !snap.pager.current_text.is_empty();
    for (btn, label, r) in buttons {
        let disabled = match btn {
            TouchDrawerButton::HudF3
            | TouchDrawerButton::DropOrder
            | TouchDrawerButton::Emergency911 => is_mp,
            TouchDrawerButton::HudF2 => is_mp && !is_truckball,
            _ => false,
        };
        let (bg, border, text_col) = if disabled {
            (
                UiColor::rgba(18, 22, 28, 110),
                UiColor::rgba(80, 90, 100, 120),
                UiColor::rgba(135, 145, 155, 150),
            )
        } else {
            match btn {
                TouchDrawerButton::Engine => {
                    if snap.engine_state >= 2 {
                        (
                            UiColor::rgba(28, 115, 58, 200),
                            UiColor::GREEN,
                            UiColor::WHITE,
                        )
                    } else if snap.engine_state == 1 {
                        (
                            UiColor::rgba(36, 112, 165, 200),
                            UiColor::CYAN,
                            UiColor::WHITE,
                        )
                    } else {
                        (
                            UiColor::rgba(160, 88, 18, 205),
                            UiColor::AMBER,
                            UiColor::WHITE,
                        )
                    }
                }
                TouchDrawerButton::Wipers => {
                    if snap.wipers_on {
                        (
                            UiColor::rgba(32, 128, 168, 205),
                            UiColor::CYAN,
                            UiColor::WHITE,
                        )
                    } else {
                        (
                            UiColor::rgba(22, 30, 40, 175),
                            UiColor::PANEL_BORDER,
                            UiColor::WHITE,
                        )
                    }
                }
                TouchDrawerButton::Lights => {
                    if snap.headlights_on {
                        (
                            UiColor::rgba(168, 136, 26, 205),
                            UiColor::RETAIL_YELLOW,
                            UiColor::WHITE,
                        )
                    } else {
                        (
                            UiColor::rgba(22, 30, 40, 175),
                            UiColor::PANEL_BORDER,
                            UiColor::WHITE,
                        )
                    }
                }
                TouchDrawerButton::Trailer => {
                    if snap.trailer_hitched {
                        (
                            UiColor::rgba(26, 120, 108, 205),
                            UiColor::CYAN,
                            UiColor::WHITE,
                        )
                    } else {
                        (
                            UiColor::rgba(22, 30, 40, 175),
                            UiColor::PANEL_BORDER,
                            UiColor::WHITE,
                        )
                    }
                }
                TouchDrawerButton::Handbrake => {
                    if park_on {
                        (
                            UiColor::rgba(175, 42, 38, 215),
                            UiColor::RED,
                            UiColor::WHITE,
                        )
                    } else {
                        (
                            UiColor::rgba(22, 30, 40, 175),
                            UiColor::PANEL_BORDER,
                            UiColor::WHITE,
                        )
                    }
                }
                TouchDrawerButton::Horn => {
                    if state.horn {
                        (
                            UiColor::rgba(195, 130, 26, 220),
                            UiColor::AMBER,
                            UiColor::WHITE,
                        )
                    } else {
                        (
                            UiColor::rgba(22, 30, 40, 175),
                            UiColor::PANEL_BORDER,
                            UiColor::WHITE,
                        )
                    }
                }
                TouchDrawerButton::Pager => {
                    if pager_active {
                        (
                            UiColor::rgba(32, 92, 132, 195),
                            UiColor::CYAN,
                            UiColor::WHITE,
                        )
                    } else {
                        (
                            UiColor::rgba(22, 30, 40, 175),
                            UiColor::PANEL_BORDER,
                            UiColor::WHITE,
                        )
                    }
                }
                TouchDrawerButton::HudF2 => {
                    if hud.show_f2_cars {
                        (
                            UiColor::rgba(36, 110, 175, 205),
                            UiColor::CYAN,
                            UiColor::WHITE,
                        )
                    } else {
                        (
                            UiColor::rgba(22, 30, 40, 175),
                            UiColor::PANEL_BORDER,
                            UiColor::WHITE,
                        )
                    }
                }
                TouchDrawerButton::HudF3 => {
                    if hud.show_f3_status {
                        (
                            UiColor::rgba(36, 110, 175, 205),
                            UiColor::CYAN,
                            UiColor::WHITE,
                        )
                    } else {
                        (
                            UiColor::rgba(22, 30, 40, 175),
                            UiColor::PANEL_BORDER,
                            UiColor::WHITE,
                        )
                    }
                }
                TouchDrawerButton::DropOrder => {
                    if snap.active_order.is_some() {
                        (
                            UiColor::rgba(138, 42, 38, 200),
                            UiColor::RED,
                            UiColor::WHITE,
                        )
                    } else {
                        (
                            UiColor::rgba(22, 26, 32, 140),
                            UiColor::PANEL_BORDER,
                            UiColor::rgba(165, 172, 180, 185),
                        )
                    }
                }
                TouchDrawerButton::SteerMode => (
                    UiColor::rgba(32, 68, 112, 195),
                    UiColor::CYAN,
                    UiColor::WHITE,
                ),
                TouchDrawerButton::Emergency911 => (
                    UiColor::rgba(155, 36, 36, 205),
                    UiColor::RED,
                    UiColor::WHITE,
                ),
            }
        };
        dl.panel(r, bg, border);
        dl.text(
            UiFontId::Mono8x16,
            r.x + r.w * 0.5,
            r.y + (r.h - 16.0 * s) * 0.5,
            s,
            text_col,
            TextAlign::Center,
            label,
        );
    }
}

/// Draws active toggle/close touch quick buttons above escapable in-game economy modals
/// (`CB`, `F4`, and `X` on the `Pause` slot) so touchscreen users can always dismiss modals.
pub(crate) fn draw_modal_touch_quick_buttons(
    dl: &mut UiDrawList,
    vw: f32,
    vh: f32,
    active_toggle: Option<TouchQuickButton>,
    top_hud: TopHudConfig,
    touch_cfg: TouchHudConfig,
) {
    let s = touch_ui_scale(vh);
    for (btn, label, r) in touch_quick_button_rects_ex(vw, vh, top_hud, touch_cfg) {
        let (text, bg, border) = if Some(btn) == active_toggle {
            (label, UiColor::rgba(40, 110, 175, 210), UiColor::CYAN)
        } else if btn == TouchQuickButton::Pause {
            ("X", UiColor::rgba(135, 36, 36, 205), UiColor::RED)
        } else {
            continue;
        };
        dl.panel(r, bg, border);
        dl.text(
            UiFontId::Mono8x16,
            r.x + r.w * 0.5,
            r.y + (r.h - 16.0 * s) * 0.5,
            s,
            UiColor::WHITE,
            TextAlign::Center,
            text,
        );
    }
}

/// Retail VTR replay control panel button specs (`MenuRecordHud`, `COMMON/esc16.RES`, `320×70`),
/// IDs `208..=216` (mapping via `id + 26` to `mess[234..=242]`).
const VTR_BUTTON_SPECS: [(i32, crate::input::ReplayCommand, &str, f32, f32, f32, f32); 9] = [
    (
        216,
        crate::input::ReplayCommand::Off,
        "m16\\vtroff",
        6.0,
        13.0,
        24.0,
        24.0,
    ),
    (
        215,
        crate::input::ReplayCommand::Restart,
        "m16\\vtrres",
        36.0,
        13.0,
        43.0,
        24.0,
    ),
    (
        214,
        crate::input::ReplayCommand::StepBack,
        "m16\\vtrfbc",
        80.0,
        8.0,
        37.0,
        34.0,
    ),
    (
        211,
        crate::input::ReplayCommand::SlowReverse,
        "m16\\vtrbck",
        118.0,
        8.0,
        43.0,
        34.0,
    ),
    (
        212,
        crate::input::ReplayCommand::Stop,
        "m16\\vtrstp",
        162.0,
        8.0,
        24.0,
        34.0,
    ),
    (
        210,
        crate::input::ReplayCommand::Play,
        "m16\\vtrfrw",
        187.0,
        8.0,
        43.0,
        34.0,
    ),
    (
        213,
        crate::input::ReplayCommand::StepForward,
        "m16\\vtrffr",
        231.0,
        8.0,
        37.0,
        34.0,
    ),
    (
        209,
        crate::input::ReplayCommand::Slower,
        "m16\\vtrjsl",
        271.0,
        3.0,
        21.0,
        44.0,
    ),
    (
        208,
        crate::input::ReplayCommand::Faster,
        "m16\\vtrjsr",
        294.0,
        3.0,
        21.0,
        44.0,
    ),
];

/// Returns `(scale, panel_x, panel_y, panel_rect)` for the bottom-right `320×70` retail VTR panel.
#[must_use]
pub fn vtr_panel_layout(vw: f32, vh: f32) -> (f32, f32, f32, UiRect) {
    let s = (vh / 768.0).clamp(0.4, 3.0);
    let x = (vw - 400.0 * s).max(0.0);
    let y = (vh - 70.0 * s).max(0.0);
    (s, x, y, UiRect::new(x, y, 320.0 * s, 70.0 * s))
}

/// Hit-tests `(lx, ly)` against the 9 retail VTR replay buttons, returning `(button_id, command)`.
#[must_use]
pub fn vtr_hit_test(
    lx: f32,
    ly: f32,
    vw: f32,
    vh: f32,
) -> Option<(i32, crate::input::ReplayCommand)> {
    let (s, px, py, panel_r) = vtr_panel_layout(vw, vh);
    if !panel_r.contains(lx, ly) {
        return None;
    }
    for &(id, cmd, _, bx, by, bw, bh) in &VTR_BUTTON_SPECS {
        if UiRect::new(px + bx * s, py + by * s, bw * s, bh * s).contains(lx, ly) {
            return Some((id, cmd));
        }
    }
    None
}

/// Emits the retail `MenuRecordHud` VTR replay panel (`m16\vtrpanel.msk`, 9 buttons, LED, `mm:ss` clock).
pub fn draw_replay_vtr_hud(
    dl: &mut UiDrawList,
    replay: ReplayHudSnapshot,
    pointer: (f32, f32),
    pressed_button_id: Option<i32>,
) {
    let (vw, vh) = dl.canvas.size();
    let (s, px, py, panel_r) = vtr_panel_layout(vw, vh);
    dl.image_rect(
        UiImageRef::esc16("m16\\vtrpanel.msk"),
        panel_r,
        None,
        UiColor::WHITE,
        true,
        false,
    );

    let hovered_id = vtr_hit_test(pointer.0, pointer.1, vw, vh).map(|(id, _)| id);
    for &(id, cmd, base, bx, by, bw, bh) in &VTR_BUTTON_SPECS {
        let active = match cmd {
            crate::input::ReplayCommand::Stop => replay.paused,
            crate::input::ReplayCommand::Play => {
                !replay.paused && (replay.speed - 1.0).abs() < 0.05
            }
            crate::input::ReplayCommand::SlowReverse => !replay.paused && replay.speed < 0.95,
            _ => false,
        };
        let suffix = if pressed_button_id == Some(id) || active {
            "ap"
        } else if hovered_id == Some(id) {
            "a"
        } else {
            "p"
        };
        dl.image_rect(
            UiImageRef::esc16(format!("{base}_{suffix}.txr")),
            UiRect::new(px + bx * s, py + by * s, bw * s, bh * s),
            None,
            UiColor::WHITE,
            false,
            false,
        );
    }

    // Retail camera LED slot (`panel.left + 52 * led + 12, panel.top + 31`)
    let led_idx = f32::from(replay.camera_led.min(3));
    dl.rect(
        UiRect::new(
            px + (12.0 + 52.0 * led_idx) * s,
            py + 31.0 * s,
            8.0 * s,
            6.0 * s,
        ),
        UiColor::GREEN,
    );

    // Digital `mm:ss` clock (`m16\big0..9.msk` + `m16\colon.msk`, 8×12 at x = 260..292, y = 53)
    let total_secs = (replay.elapsed_ms.max(0.0) * 0.001) as u32;
    let secs = total_secs % 60;
    let mins = (total_secs / 60) % 100;
    let digits = [
        (260.0, format!("m16\\big{}.msk", mins / 10)),
        (268.0, format!("m16\\big{}.msk", mins % 10)),
        (276.0, "m16\\colon.msk".to_owned()),
        (284.0, format!("m16\\big{}.msk", secs / 10)),
        (292.0, format!("m16\\big{}.msk", secs % 10)),
    ];
    for (dx, name) in digits {
        dl.image_rect(
            UiImageRef::esc16(name),
            UiRect::new(px + dx * s, py + 53.0 * s, 8.0 * s, 12.0 * s),
            None,
            UiColor::WHITE,
            true,
            false,
        );
    }
}
