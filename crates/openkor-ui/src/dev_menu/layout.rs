//! Single-source geometry helpers for `dev_menu` (`F11`).
//!
//! Every interactive tab computes its rects through one of these structs so rendering
//! (`draw_*`), pointer hit-testing (`click_*`), drag sliders, and mouse-wheel scroll
//! targeting always operate on identical bounds with zero drift.

use crate::draw_list::UiRect;

use super::DevMenuTab;

pub const DM_MIN_W: f32 = 620.0;
pub const DM_MIN_H: f32 = 440.0;
pub const DM_DEFAULT_W: f32 = 900.0;
pub const DM_DEFAULT_H: f32 = 600.0;
pub const DM_COMPACT_TAB_THRESHOLD_W: f32 = 740.0;
pub const DM_RESIZE_GRIP_SIZE: f32 = 16.0;

pub const ALL_TABS: [(DevMenuTab, &str, &str); 7] = [
    (DevMenuTab::Vehicles, "1. Транспорт", "1.Трансп."),
    (DevMenuTab::Player, "2. Игрок", "2.Игрок"),
    (DevMenuTab::Environment, "3. Среда", "3.Среда"),
    (DevMenuTab::Teleport, "4. Телепорт", "4.Телеп."),
    (DevMenuTab::Render, "5. Рендер", "5.Рендер"),
    (DevMenuTab::Profiler, "6. Профайлер", "6.Проф."),
    (DevMenuTab::Scenarios, "7. Сценарии", "7.Сцен."),
];

/// Shared chrome geometry (header, 7-tab strip, inner content area, footer, resize grip).
#[derive(Debug, Clone, Copy)]
pub(crate) struct WindowChromeLayout {
    pub header: UiRect,
    pub title_drag: UiRect,
    pub pause_btn: UiRect,
    pub step_btn: UiRect,
    pub fcam_btn: UiRect,
    pub close_btn: UiRect,
    pub compact_tabs: bool,
    pub tabs: [(DevMenuTab, UiRect); 7],
    pub content: UiRect,
    pub footer: UiRect,
    pub footer_text_max_w: f32,
    pub resize_grip: UiRect,
}

impl WindowChromeLayout {
    pub(crate) fn compute(win: UiRect) -> Self {
        let header = UiRect::new(win.x + 1.0, win.y + 1.0, (win.w - 2.0).max(1.0), 33.0);
        let btn_y = win.y + 4.0;
        let close_btn = UiRect::new(win.x + win.w - 32.0, btn_y, 26.0, 26.0);
        let fcam_btn = UiRect::new(close_btn.x - 92.0, btn_y, 86.0, 26.0);
        let step_btn = UiRect::new(fcam_btn.x - 88.0, btn_y, 82.0, 26.0);
        let pause_btn = UiRect::new(step_btn.x - 120.0, btn_y, 114.0, 26.0);
        let title_drag = UiRect::new(win.x, win.y, (pause_btn.x - win.x - 4.0).max(80.0), 34.0);

        let tab_y = win.y + 40.0;
        let tab_gap = 4.0;
        let tab_w = ((win.w - 24.0 - tab_gap * 6.0) / 7.0).max(40.0);
        let compact_tabs = win.w < DM_COMPACT_TAB_THRESHOLD_W;
        let mut tabs = [(DevMenuTab::Vehicles, UiRect::default()); 7];
        for (i, &(tab, _, _)) in ALL_TABS.iter().enumerate() {
            tabs[i] = (
                tab,
                UiRect::new(
                    win.x + 12.0 + i as f32 * (tab_w + tab_gap),
                    tab_y,
                    tab_w,
                    28.0,
                ),
            );
        }

        let content_y = tab_y + 36.0;
        let content = UiRect::new(
            win.x + 14.0,
            content_y,
            (win.w - 28.0).max(120.0),
            (win.h - (content_y - win.y) - 30.0).max(120.0),
        );

        let footer = UiRect::new(
            win.x + 1.0,
            win.y + win.h - 25.0,
            (win.w - 2.0).max(1.0),
            24.0,
        );
        let resize_grip = UiRect::new(
            win.x + win.w - DM_RESIZE_GRIP_SIZE - 2.0,
            win.y + win.h - DM_RESIZE_GRIP_SIZE - 2.0,
            DM_RESIZE_GRIP_SIZE,
            DM_RESIZE_GRIP_SIZE,
        );
        let footer_text_max_w = (footer.w - DM_RESIZE_GRIP_SIZE - 16.0).max(40.0);

        Self {
            header,
            title_drag,
            pause_btn,
            step_btn,
            fcam_btn,
            close_btn,
            compact_tabs,
            tabs,
            content,
            footer,
            footer_text_max_w,
            resize_grip,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct VehiclesLayout {
    pub left_w: f32,
    pub right_x: f32,
    pub right_w: f32,
    pub cat_btns: [UiRect; 4],
    pub veh_list: UiRect,
    pub veh_vis_rows: usize,
    pub veh_prev: UiRect,
    pub veh_next: UiRect,
    pub veh_skin_y: f32,
    pub veh_spawn: UiRect,
    pub tr_list: UiRect,
    pub tr_vis_rows: usize,
    pub tr_prev: UiRect,
    pub tr_next: UiRect,
    pub tr_skin_y: f32,
    pub tr_attach: UiRect,
    pub tr_detach: UiRect,
}

impl VehiclesLayout {
    pub(crate) const ROW_H: f32 = 24.0;

    pub(crate) fn compute(content: UiRect) -> Self {
        let cx = content.x;
        let cy = content.y;
        let left_w = ((content.w - 16.0) * 0.54).floor();
        let right_x = cx + left_w + 16.0;
        let right_w = (content.w - left_w - 16.0).max(120.0);

        let f_w = (left_w - 12.0) / 4.0;
        let mut cat_btns = [UiRect::default(); 4];
        for (i, slot) in cat_btns.iter_mut().enumerate() {
            *slot = UiRect::new(cx + i as f32 * (f_w + 4.0), cy + 20.0, f_w, 24.0);
        }

        let list_y = cy + 50.0;
        let list_h = (content.h - 118.0).max(100.0);
        let veh_list = UiRect::new(cx, list_y, left_w, list_h);
        let veh_vis_rows = (list_h / Self::ROW_H).floor().max(1.0) as usize;

        let veh_skin_y = list_y + list_h + 6.0;
        let veh_prev = UiRect::new(cx, veh_skin_y, 32.0, 26.0);
        let veh_next = UiRect::new(cx + left_w - 32.0, veh_skin_y, 32.0, 26.0);
        let veh_spawn = UiRect::new(cx, veh_skin_y + 32.0, left_w, 28.0);

        let tlist_y = cy + 22.0;
        let tlist_h = (content.h - 122.0).max(100.0);
        let tr_list = UiRect::new(right_x, tlist_y, right_w, tlist_h);
        let tr_vis_rows = (tlist_h / Self::ROW_H).floor().max(1.0) as usize;

        let tr_skin_y = tlist_y + tlist_h + 6.0;
        let tr_prev = UiRect::new(right_x, tr_skin_y, 32.0, 26.0);
        let tr_next = UiRect::new(right_x + right_w - 32.0, tr_skin_y, 32.0, 26.0);
        let tr_attach = UiRect::new(right_x, tr_skin_y + 32.0, right_w, 28.0);
        let tr_detach = UiRect::new(right_x, tr_skin_y + 64.0, right_w, 28.0);

        Self {
            left_w,
            right_x,
            right_w,
            cat_btns,
            veh_list,
            veh_vis_rows,
            veh_prev,
            veh_next,
            veh_skin_y,
            veh_spawn,
            tr_list,
            tr_vis_rows,
            tr_prev,
            tr_next,
            tr_skin_y,
            tr_attach,
            tr_detach,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PlayerLayout {
    pub col_w: f32,
    pub rx: f32,
    pub action_btns: [UiRect; 6],
    pub money_hdr_y: f32,
    pub money_presets: [UiRect; 3],
    pub money_edit: UiRect,
    pub money_set: UiRect,
    pub checks: [UiRect; 4],
    pub hazard_hdr_y: f32,
    pub hazard_spikes: UiRect,
    pub hazard_mines: UiRect,
    pub info_hdr_y: f32,
}

impl PlayerLayout {
    pub(crate) fn compute(content: UiRect) -> Self {
        let cx = content.x;
        let cy = content.y;
        let col_w = ((content.w - 18.0) * 0.5).floor();
        let rx = cx + col_w + 18.0;

        let mut action_btns = [UiRect::default(); 6];
        for (i, slot) in action_btns.iter_mut().enumerate() {
            *slot = UiRect::new(cx, cy + 22.0 + i as f32 * 32.0, col_w, 27.0);
        }

        let money_hdr_y = cy + 220.0;
        let my = cy + 242.0;
        let mb_w = (col_w - 8.0) / 3.0;
        let mut money_presets = [UiRect::default(); 3];
        for (i, slot) in money_presets.iter_mut().enumerate() {
            *slot = UiRect::new(cx + i as f32 * (mb_w + 4.0), my, mb_w, 26.0);
        }
        let money_edit = UiRect::new(cx, my + 32.0, (col_w - 118.0).max(60.0), 26.0);
        let money_set = UiRect::new(cx + col_w - 112.0, my + 32.0, 112.0, 26.0);

        let mut checks = [UiRect::default(); 4];
        for (i, slot) in checks.iter_mut().enumerate() {
            *slot = UiRect::new(rx, cy + 22.0 + i as f32 * 28.0, col_w, 24.0);
        }

        let hazard_hdr_y = cy + 144.0;
        let hy = cy + 166.0;
        let hw = (col_w - 8.0) * 0.5;
        let hazard_spikes = UiRect::new(rx, hy, hw, 28.0);
        let hazard_mines = UiRect::new(rx + hw + 8.0, hy, hw, 28.0);
        let info_hdr_y = cy + 214.0;

        Self {
            col_w,
            rx,
            action_btns,
            money_hdr_y,
            money_presets,
            money_edit,
            money_set,
            checks,
            hazard_hdr_y,
            hazard_spikes,
            hazard_mines,
            info_hdr_y,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct EnvironmentLayout {
    pub left_w: f32,
    pub rx: f32,
    pub right_w: f32,
    pub hour_slider_top: f32,
    pub hour_slider_track: UiRect,
    pub hour_presets: [UiRect; 4],
    pub freeze_time: UiRect,
    pub speed_hdr_y: f32,
    pub speed_btns: [UiRect; 5],
    pub weather_slider_top: f32,
    pub weather_slider_track: UiRect,
    pub weather_presets: [UiRect; 4],
    pub freeze_weather: UiRect,
    pub zones_hdr_y: f32,
    pub zone_btns: [UiRect; 8],
}

impl EnvironmentLayout {
    pub(crate) fn compute(content: UiRect) -> Self {
        let cx = content.x;
        let cy = content.y;
        let left_w = ((content.w - 16.0) * 0.5).floor();
        let rx = cx + left_w + 16.0;
        let right_w = (content.w - left_w - 16.0).max(120.0);

        let hour_slider_top = cy + 22.0;
        let hour_slider_track = UiRect::new(cx, cy + 40.0, left_w, 18.0);
        let pw = (left_w - 8.0) * 0.5;
        let mut hour_presets = [UiRect::default(); 4];
        for (i, slot) in hour_presets.iter_mut().enumerate() {
            *slot = UiRect::new(
                cx + (i % 2) as f32 * (pw + 8.0),
                cy + 68.0 + (i / 2) as f32 * 32.0,
                pw,
                26.0,
            );
        }
        let freeze_time = UiRect::new(cx, cy + 138.0, left_w, 24.0);
        let speed_hdr_y = cy + 170.0;
        let sw = (left_w - 16.0) / 5.0;
        let mut speed_btns = [UiRect::default(); 5];
        for (i, slot) in speed_btns.iter_mut().enumerate() {
            *slot = UiRect::new(cx + i as f32 * (sw + 4.0), cy + 190.0, sw, 26.0);
        }

        let weather_slider_top = cy + 22.0;
        let weather_slider_track = UiRect::new(rx, cy + 40.0, right_w, 18.0);
        let wpw = (right_w - 8.0) * 0.5;
        let mut weather_presets = [UiRect::default(); 4];
        for (i, slot) in weather_presets.iter_mut().enumerate() {
            *slot = UiRect::new(
                rx + (i % 2) as f32 * (wpw + 8.0),
                cy + 68.0 + (i / 2) as f32 * 32.0,
                wpw,
                26.0,
            );
        }
        let freeze_weather = UiRect::new(rx, cy + 138.0, right_w, 24.0);
        let zones_hdr_y = cy + 170.0;
        let zw = (right_w - 8.0) * 0.5;
        let mut zone_btns = [UiRect::default(); 8];
        for (z, slot) in zone_btns.iter_mut().enumerate() {
            *slot = UiRect::new(
                rx + (z % 2) as f32 * (zw + 8.0),
                cy + 190.0 + (z / 2) as f32 * 30.0,
                zw,
                25.0,
            );
        }

        Self {
            left_w,
            rx,
            right_w,
            hour_slider_top,
            hour_slider_track,
            hour_presets,
            freeze_time,
            speed_hdr_y,
            speed_btns,
            weather_slider_top,
            weather_slider_track,
            weather_presets,
            freeze_weather,
            zones_hdr_y,
            zone_btns,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct TeleportLayout {
    pub rx: f32,
    pub rw: f32,
    pub town_list: UiRect,
    pub town_vis_rows: usize,
    pub fcam_check: UiRect,
    pub fcam_slider_top: f32,
    pub fcam_slider_track: UiRect,
    pub tp_cam_btn: UiRect,
    pub pose_hdr_y: f32,
    pub xyz_edits: [UiRect; 3],
    pub xyz_get: UiRect,
    pub xyz_go: UiRect,
    pub bm_hdr_y: f32,
    pub bm_edit: UiRect,
    pub bm_add: UiRect,
    pub bm_list: UiRect,
    pub bm_vis_rows: usize,
}

impl TeleportLayout {
    pub(crate) const ROW_H: f32 = 24.0;

    pub(crate) fn compute(content: UiRect) -> Self {
        let cx = content.x;
        let cy = content.y;
        let left_w = ((content.w - 14.0) * 0.46).floor();
        let rx = cx + left_w + 14.0;
        let rw = (content.w - left_w - 14.0).max(160.0);

        let town_list = UiRect::new(cx, cy + 22.0, left_w, (content.h - 24.0).max(100.0));
        let town_vis_rows = (town_list.h / Self::ROW_H).floor().max(1.0) as usize;

        let fcam_check = UiRect::new(rx, cy + 20.0, rw, 24.0);
        let fcam_slider_top = cy + 48.0;
        let fcam_slider_track = UiRect::new(rx, cy + 66.0, rw, 16.0);
        let tp_cam_btn = UiRect::new(rx, cy + 88.0, rw, 26.0);

        let pose_hdr_y = cy + 120.0;
        let xyzy = cy + 140.0;
        let ew = (rw - 12.0) / 3.0;
        let xyz_edits = [
            UiRect::new(rx, xyzy, ew, 24.0),
            UiRect::new(rx + ew + 6.0, xyzy, ew, 24.0),
            UiRect::new(rx + 2.0 * (ew + 6.0), xyzy, ew, 24.0),
        ];
        let bw = (rw - 8.0) * 0.5;
        let xyz_get = UiRect::new(rx, xyzy + 30.0, bw, 26.0);
        let xyz_go = UiRect::new(rx + bw + 8.0, xyzy + 30.0, bw, 26.0);

        let bm_hdr_y = xyzy + 62.0;
        let bm_edit = UiRect::new(rx, bm_hdr_y + 20.0, (rw - 118.0).max(60.0), 24.0);
        let bm_add = UiRect::new(rx + rw - 112.0, bm_hdr_y + 20.0, 112.0, 24.0);
        let blist_y = bm_hdr_y + 50.0;
        let blist_h = (content.y + content.h - blist_y).max(48.0);
        let bm_list = UiRect::new(rx, blist_y, rw, blist_h);
        let bm_vis_rows = (blist_h / Self::ROW_H).floor().max(1.0) as usize;

        Self {
            rx,
            rw,
            town_list,
            town_vis_rows,
            fcam_check,
            fcam_slider_top,
            fcam_slider_track,
            tp_cam_btn,
            pose_hdr_y,
            xyz_edits,
            xyz_get,
            xyz_go,
            bm_hdr_y,
            bm_edit,
            bm_add,
            bm_list,
            bm_vis_rows,
        }
    }
}

/// Tab 5 (`5. Рендер`) single-source layout: preserves every existing debug control,
/// removes duplicate user HUD sliders, adds 10 A/B pass-bypass pills + reset, and
/// gives Light Inspector a full-width scrollable box.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RenderTabLayout {
    pub rx: f32,
    pub profiler_hud_btn: UiRect,
    pub wireframe_check: UiRect,
    pub traffic_check: UiRect,
    pub lights_check: UiRect,
    pub clear_traffic_btn: UiRect,
    pub cam_cab_btn: UiRect,
    pub msaa_btn: UiRect,
    pub reload_pbr_btn: UiRect,
    pub auto_cab_check: UiRect,
    pub debug_view_btn: UiRect,

    pub vsync_check: UiRect,
    pub interp_check: UiRect,
    pub fps_cap_btn: UiRect,
    pub ab_hdr_y: f32,
    pub ab_reset_btn: UiRect,
    pub ab_pills: [UiRect; 10],

    pub light_hdr_y: f32,
    pub light_box: UiRect,
    pub light_vis_rows: usize,
}

impl RenderTabLayout {
    pub(crate) const LIGHT_ROW_H: f32 = 18.0;

    pub(crate) fn compute(content: UiRect) -> Self {
        let cx = content.x;
        let cy = content.y;
        let gap = 12.0;
        let left_w = ((content.w - gap) * 0.56).floor();
        let rx = cx + left_w + gap;
        let rw = (content.w - left_w - gap).max(180.0);

        // Left column: y + 2..168
        let half_l = ((left_w - 6.0) * 0.5).floor();
        let profiler_hud_btn = UiRect::new(cx, cy + 2.0, half_l, 24.0);
        let wireframe_check = UiRect::new(
            cx + half_l + 6.0,
            cy + 2.0,
            (left_w - half_l - 6.0).max(80.0),
            24.0,
        );
        let traffic_check = UiRect::new(cx, cy + 30.0, left_w, 22.0);
        let lights_check = UiRect::new(cx, cy + 56.0, left_w, 22.0);

        let cam_w = 104.0_f32.min((left_w * 0.36).floor());
        let clr_w = (left_w - cam_w - 6.0).max(120.0);
        let clear_traffic_btn = UiRect::new(cx, cy + 82.0, clr_w, 24.0);
        let cam_cab_btn = UiRect::new(cx + clr_w + 6.0, cy + 82.0, cam_w, 24.0);

        let avail3 = (left_w - 12.0).max(240.0);
        let msaa_w = (avail3 * 0.33).floor().clamp(88.0, 128.0);
        let auto_w = (avail3 * 0.28).floor().clamp(84.0, 110.0);
        let rel_w = (avail3 - msaa_w - auto_w).max(96.0);
        let msaa_btn = UiRect::new(cx, cy + 110.0, msaa_w, 24.0);
        let reload_pbr_btn = UiRect::new(cx + msaa_w + 6.0, cy + 110.0, rel_w, 24.0);
        let auto_cab_check = UiRect::new(cx + msaa_w + 6.0 + rel_w + 6.0, cy + 110.0, auto_w, 24.0);

        let debug_view_btn = UiRect::new(cx, cy + 138.0, left_w, 24.0);

        // Right column: pacing + 10 A/B render pass bypass pills (y + 2..176)
        let half_r = ((rw - 6.0) * 0.5).floor();
        let vsync_check = UiRect::new(rx, cy + 2.0, half_r, 22.0);
        let interp_check = UiRect::new(
            rx + half_r + 6.0,
            cy + 2.0,
            (rw - half_r - 6.0).max(70.0),
            22.0,
        );
        let fps_cap_btn = UiRect::new(rx, cy + 28.0, rw, 24.0);

        let ab_hdr_y = cy + 56.0;
        let reset_w = 96.0_f32.min((rw * 0.42).floor());
        let ab_reset_btn = UiRect::new(rx + rw - reset_w, cy + 54.0, reset_w, 20.0);

        let pill_gap_x = 4.0;
        let pill_gap_y = 2.0;
        let pill_w = ((rw - pill_gap_x) * 0.5).floor();
        let pill_h = 18.0;
        let pills_y0 = cy + 78.0;
        let mut ab_pills = [UiRect::default(); 10];
        for (i, slot) in ab_pills.iter_mut().enumerate() {
            let col = i % 2;
            let row = i / 2;
            *slot = UiRect::new(
                rx + col as f32 * (pill_w + pill_gap_x),
                pills_y0 + row as f32 * (pill_h + pill_gap_y),
                pill_w,
                pill_h,
            );
        }

        // Bottom: full-width scrollable Light Inspector
        let light_hdr_y = cy + 182.0;
        let light_box_y = cy + 200.0;
        let light_box_h = (content.y + content.h - light_box_y).max(60.0);
        let light_box = UiRect::new(cx, light_box_y, content.w, light_box_h);
        let light_vis_rows = ((light_box_h - 10.0) / Self::LIGHT_ROW_H).floor().max(1.0) as usize;

        Self {
            rx,
            profiler_hud_btn,
            wireframe_check,
            traffic_check,
            lights_check,
            clear_traffic_btn,
            cam_cab_btn,
            msaa_btn,
            reload_pbr_btn,
            auto_cab_check,
            debug_view_btn,
            vsync_check,
            interp_check,
            fps_cap_btn,
            ab_hdr_y,
            ab_reset_btn,
            ab_pills,
            light_hdr_y,
            light_box,
            light_vis_rows,
        }
    }
}

/// Tab 6 (`6. Профайлер`) single-source layout.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ProfilerTabLayout {
    pub freeze_btn: UiRect,
    pub reset_btn: UiRect,
    pub export_btn: UiRect,
    pub hud_mode_btn: UiRect,
    pub badge_rect: UiRect,
    pub stats_y: f32,
    pub graph_box: UiRect,
    pub phase_box: UiRect,
    pub timeline_hdr_y: f32,
    pub timeline_lane: UiRect,
    pub pass_hdr_y: f32,
    pub pass_box: UiRect,
    pub pass_vis_rows: usize,
    pub res_hdr_y: f32,
    pub res_box: UiRect,
}

impl ProfilerTabLayout {
    pub(crate) const PASS_ROW_H: f32 = 17.0;

    pub(crate) fn compute(content: UiRect) -> Self {
        let cx = content.x;
        let cy = content.y;

        // Top toolbar
        let y0 = cy + 2.0;
        let freeze_btn = UiRect::new(cx, y0, 92.0, 24.0);
        let reset_btn = UiRect::new(freeze_btn.x + freeze_btn.w + 6.0, y0, 62.0, 24.0);
        let export_btn = UiRect::new(reset_btn.x + reset_btn.w + 6.0, y0, 118.0, 24.0);
        let hud_mode_btn = UiRect::new(export_btn.x + export_btn.w + 6.0, y0, 126.0, 24.0);
        let badge_x = hud_mode_btn.x + hud_mode_btn.w + 8.0;
        let badge_w = (cx + content.w - badge_x).max(80.0);
        let badge_rect = UiRect::new(badge_x, y0, badge_w, 24.0);

        let stats_y = cy + 30.0;

        // Graph (left) + CPU Phase Breakdown (right)
        let graph_y = cy + 50.0;
        let graph_h = (content.h * 0.24).clamp(60.0, 112.0).floor();
        let mid_gap = 10.0;
        let graph_w = ((content.w - mid_gap) * 0.56).floor();
        let graph_box = UiRect::new(cx, graph_y, graph_w, graph_h);
        let phase_box = UiRect::new(
            cx + graph_w + mid_gap,
            graph_y,
            (content.w - graph_w - mid_gap).max(160.0),
            graph_h,
        );

        // GPU Timeline strip
        let timeline_hdr_y = graph_y + graph_h + 6.0;
        let timeline_lane = UiRect::new(cx, timeline_hdr_y + 18.0, content.w, 20.0);

        // Bottom: Scrollable Pass Table (left) + Resources & TBDR Panel (right)
        let bot_hdr_y = timeline_lane.y + timeline_lane.h + 6.0;
        let bot_box_y = bot_hdr_y + 18.0;
        let bot_box_h = (content.y + content.h - bot_box_y).max(76.0);
        let pass_w = ((content.w - mid_gap) * 0.62).floor();
        let pass_box = UiRect::new(cx, bot_box_y, pass_w, bot_box_h);
        let pass_vis_rows = ((bot_box_h - 24.0) / Self::PASS_ROW_H).floor().max(1.0) as usize;
        let res_box = UiRect::new(
            cx + pass_w + mid_gap,
            bot_box_y,
            (content.w - pass_w - mid_gap).max(150.0),
            bot_box_h,
        );

        Self {
            freeze_btn,
            reset_btn,
            export_btn,
            hud_mode_btn,
            badge_rect,
            stats_y,
            graph_box,
            phase_box,
            timeline_hdr_y,
            timeline_lane,
            pass_hdr_y: bot_hdr_y,
            pass_box,
            pass_vis_rows,
            res_hdr_y: bot_hdr_y,
            res_box,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ScenariosLayout {
    pub rx: f32,
    pub scn_list: UiRect,
    pub scn_vis_rows: usize,
    pub run_btn: UiRect,
    pub stop_btn: UiRect,
    pub path_hdr_y: f32,
    pub path_edit: UiRect,
    pub path_go: UiRect,
    pub status_box: UiRect,
}

impl ScenariosLayout {
    pub(crate) const ROW_H: f32 = 24.0;

    pub(crate) fn compute(content: UiRect) -> Self {
        let cx = content.x;
        let cy = content.y;
        let left_w = ((content.w - 16.0) * 0.48).floor();
        let rx = cx + left_w + 16.0;
        let rw = (content.w - left_w - 16.0).max(140.0);

        let scn_list = UiRect::new(cx, cy + 22.0, left_w, (content.h - 26.0).max(100.0));
        let scn_vis_rows = (scn_list.h / Self::ROW_H).floor().max(1.0) as usize;
        let run_btn = UiRect::new(rx, cy + 22.0, rw, 28.0);
        let stop_btn = UiRect::new(rx, cy + 56.0, rw, 28.0);
        let path_hdr_y = cy + 94.0;
        let path_edit = UiRect::new(rx, cy + 114.0, (rw - 98.0).max(60.0), 26.0);
        let path_go = UiRect::new(rx + rw - 92.0, cy + 114.0, 92.0, 26.0);
        let status_box = UiRect::new(rx, cy + 154.0, rw, 90.0);

        Self {
            rx,
            scn_list,
            scn_vis_rows,
            run_btn,
            stop_btn,
            path_hdr_y,
            path_edit,
            path_go,
            status_box,
        }
    }
}
