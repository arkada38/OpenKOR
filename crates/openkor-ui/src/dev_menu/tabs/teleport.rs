use openkor_vfs::Vfs;

use crate::draw_list::{TextAlign, UiColor, UiDrawList, UiFontId, UiRect};
use crate::hud::HudSnapshot;
use crate::input::{UiAction, UiOptions};

use crate::dev_menu::layout::TeleportLayout;
use crate::dev_menu::widgets::{dm_button, dm_checkbox, dm_editbox, dm_scrollbar, dm_slider};
use crate::dev_menu::{ActiveSlider, DM_MAX_BOOKMARKS, DevBookmark, DevMenuState};

impl DevMenuState {
    pub(crate) fn click_tab_teleport(
        &mut self,
        (lx, ly): (f32, f32),
        content: UiRect,
        snap: &HudSnapshot,
        options: &UiOptions,
        vfs: &dyn Vfs,
        actions: &mut Vec<UiAction>,
    ) {
        let lay = TeleportLayout::compute(content);

        if lay.town_list.contains(lx, ly) {
            let row = ((ly - lay.town_list.y) / TeleportLayout::ROW_H) as usize + self.town_scroll;
            if let Some(t) = snap.map_towns.get(row) {
                actions.push(UiAction::TeleportTown {
                    town_index: t.index,
                });
                self.set_status(format!("Телепорт -> {}", t.name));
            }
            return;
        }

        if lay.fcam_check.contains(lx, ly) {
            actions.push(UiAction::ToggleFreeCam);
            return;
        }
        if lay.fcam_slider_track.contains(lx, ly) {
            self.active_slider = Some(ActiveSlider::FreeCamSpeed);
            let t =
                ((lx - lay.fcam_slider_track.x) / lay.fcam_slider_track.w.max(1.0)).clamp(0.0, 1.0);
            self.free_cam_speed = 5.0 + t * 395.0;
            actions.push(UiAction::DevSetFreeCamSpeed {
                speed: self.free_cam_speed,
            });
            return;
        }
        if lay.tp_cam_btn.contains(lx, ly) {
            actions.push(UiAction::DevTeleportToFreeCam);
            self.set_status("Грузовик перенесён к свободной камере");
            return;
        }

        for (i, r) in lay.xyz_edits.iter().enumerate() {
            if r.contains(lx, ly) {
                self.active_edit_id = 410 + i as u32;
                return;
            }
        }
        if lay.xyz_get.contains(lx, ly) {
            self.xyz_buf[0] = format!("{:.1}", snap.player_pos[0]);
            self.xyz_buf[1] = format!("{:.1}", snap.player_pos[1]);
            self.xyz_buf[2] = format!("{:.1}", snap.player_pos[2]);
            self.set_status("Координаты XYZ взяты с позиции игрока");
            return;
        }
        if lay.xyz_go.contains(lx, ly) {
            if let (Ok(x), Ok(y), Ok(z)) = (
                self.xyz_buf[0].trim().parse::<f32>(),
                self.xyz_buf[1].trim().parse::<f32>(),
                self.xyz_buf[2].trim().parse::<f32>(),
            ) {
                actions.push(UiAction::DevTeleportXyz { x, y, z });
                self.set_status(format!("Телепорт в ({x:.1}, {y:.1}, {z:.1})"));
            }
            return;
        }

        if lay.bm_edit.contains(lx, ly) {
            self.active_edit_id = 413;
            return;
        }
        if lay.bm_add.contains(lx, ly) {
            if self.bookmarks.len() < DM_MAX_BOOKMARKS {
                let name = if self.bm_name_buf.trim().is_empty() {
                    format!("Точка {}", self.bookmarks.len() + 1)
                } else {
                    self.bm_name_buf.trim().to_owned()
                };
                self.bookmarks.push(DevBookmark {
                    name,
                    pos: snap.player_pos,
                });
                self.bm_name_buf = format!("Точка {}", self.bookmarks.len() + 1);
                self.save_ini(vfs, options);
                self.set_status("Закладка сохранена в dev_menu.ini");
            }
            return;
        }

        for vis in 0..lay.bm_vis_rows {
            let idx = self.bm_scroll + vis;
            if idx >= self.bookmarks.len() {
                break;
            }
            let ry = lay.bm_list.y + vis as f32 * TeleportLayout::ROW_H;
            let go_r = UiRect::new(lay.rx + lay.rw - 86.0, ry, 52.0, 21.0);
            let del_r = UiRect::new(lay.rx + lay.rw - 30.0, ry, 24.0, 21.0);
            if go_r.contains(lx, ly) {
                let p = self.bookmarks[idx].pos;
                let nm = self.bookmarks[idx].name.clone();
                actions.push(UiAction::DevTeleportXyz {
                    x: p[0],
                    y: p[1],
                    z: p[2],
                });
                self.set_status(format!("Телепорт -> {nm}"));
                return;
            }
            if del_r.contains(lx, ly) {
                self.bookmarks.remove(idx);
                self.bm_scroll = self
                    .bm_scroll
                    .min(self.bookmarks.len().saturating_sub(lay.bm_vis_rows));
                self.save_ini(vfs, options);
                self.set_status("Закладка удалена");
                return;
            }
        }
    }

    pub(crate) fn draw_tab_teleport(
        &self,
        dl: &mut UiDrawList,
        content: UiRect,
        snap: &HudSnapshot,
        caret_on: bool,
    ) {
        let lay = TeleportLayout::compute(content);
        let (px, py) = self.pointer_pos;

        dl.text(
            UiFontId::Mono8x16,
            content.x,
            content.y,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Города и базы (клик — телепорт):",
        );
        dl.panel(
            lay.town_list,
            UiColor::rgba(18, 21, 28, 240),
            UiColor::rgba(65, 74, 90, 230),
        );
        for vis in 0..lay.town_vis_rows {
            let idx = self.town_scroll + vis;
            let Some(t) = snap.map_towns.get(idx) else {
                break;
            };
            let rr = UiRect::new(
                lay.town_list.x + 2.0,
                lay.town_list.y + vis as f32 * TeleportLayout::ROW_H + 1.0,
                lay.town_list.w - 10.0,
                22.0,
            );
            if rr.contains(px, py) {
                dl.rect(rr, UiColor::rgba(45, 95, 155, 225));
            }
            dl.text_clipped(
                UiFontId::Mono8x16,
                rr.x + 5.0,
                rr.y + 3.0,
                1.0,
                UiColor::rgba(235, 240, 248, 255),
                TextAlign::Left,
                rr.w - 8.0,
                format!("{} ({:.0}, {:.0})", t.name, t.x, t.y),
            );
        }
        dm_scrollbar(
            dl,
            lay.town_list,
            self.town_scroll,
            lay.town_vis_rows,
            snap.map_towns.len(),
        );

        dl.text(
            UiFontId::Mono8x16,
            lay.rx,
            content.y,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Свободная камера (Free Cam):",
        );
        dm_checkbox(
            dl,
            lay.fcam_check,
            "Включить Free Cam (WASD + QE + ПКМ)",
            snap.free_cam_active,
            lay.fcam_check.contains(px, py),
        );
        dm_slider(
            dl,
            (lay.rx, lay.fcam_slider_top, lay.rw),
            "Скорость полёта камеры",
            &format!("{:.0} м/с", self.free_cam_speed),
            ((self.free_cam_speed - 5.0) / 395.0).clamp(0.0, 1.0),
            lay.fcam_slider_track.contains(px, py)
                || self.active_slider == Some(ActiveSlider::FreeCamSpeed),
        );
        dm_button(
            dl,
            lay.tp_cam_btn,
            "Перенести грузовик к свободной камере",
            false,
            lay.tp_cam_btn.contains(px, py),
        );

        dl.text_clipped(
            UiFontId::Mono8x16,
            lay.rx,
            lay.pose_hdr_y,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            lay.rw,
            format!(
                "Поза: ({:.0}, {:.0}, {:.0}) [{}]",
                snap.player_pos[0],
                snap.player_pos[1],
                snap.player_pos[2],
                snap.current_module_room
            ),
        );
        for i in 0..3usize {
            let r = lay.xyz_edits[i];
            dm_editbox(
                dl,
                r,
                &self.xyz_buf[i],
                self.active_edit_id == 410 + i as u32,
                r.contains(px, py),
                caret_on,
            );
        }
        dm_button(
            dl,
            lay.xyz_get,
            "Взять XYZ",
            false,
            lay.xyz_get.contains(px, py),
        );
        dm_button(
            dl,
            lay.xyz_go,
            "Телепорт XYZ",
            false,
            lay.xyz_go.contains(px, py),
        );

        dl.text(
            UiFontId::Mono8x16,
            lay.rx,
            lay.bm_hdr_y,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            format!("Закладки ({}/{DM_MAX_BOOKMARKS}):", self.bookmarks.len()),
        );
        dm_editbox(
            dl,
            lay.bm_edit,
            &self.bm_name_buf,
            self.active_edit_id == 413,
            lay.bm_edit.contains(px, py),
            caret_on,
        );
        dm_button(
            dl,
            lay.bm_add,
            "+ В закладки",
            false,
            lay.bm_add.contains(px, py),
        );

        for vis in 0..lay.bm_vis_rows {
            let idx = self.bm_scroll + vis;
            let Some(bm) = self.bookmarks.get(idx) else {
                break;
            };
            let ry = lay.bm_list.y + vis as f32 * TeleportLayout::ROW_H;
            dl.text_clipped(
                UiFontId::Mono8x16,
                lay.rx + 2.0,
                ry + 3.0,
                1.0,
                UiColor::rgba(220, 228, 240, 255),
                TextAlign::Left,
                (lay.rw - 94.0).max(40.0),
                format!("{} ({:.0},{:.0})", bm.name, bm.pos[0], bm.pos[1]),
            );
            let go_r = UiRect::new(lay.rx + lay.rw - 86.0, ry, 52.0, 21.0);
            let del_r = UiRect::new(lay.rx + lay.rw - 30.0, ry, 24.0, 21.0);
            dm_button(dl, go_r, "Туда", false, go_r.contains(px, py));
            dm_button(dl, del_r, "X", false, del_r.contains(px, py));
        }
        dm_scrollbar(
            dl,
            lay.bm_list,
            self.bm_scroll,
            lay.bm_vis_rows,
            self.bookmarks.len(),
        );
    }
}
