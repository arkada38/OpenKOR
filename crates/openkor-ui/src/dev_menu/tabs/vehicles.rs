use crate::draw_list::{TextAlign, UiColor, UiDrawList, UiFontId, UiRect};
use crate::hud::{DevCatalogRow, HudSnapshot};
use crate::input::UiAction;

use crate::dev_menu::DevMenuState;
use crate::dev_menu::layout::VehiclesLayout;
use crate::dev_menu::widgets::{dm_button, dm_scrollbar};

impl DevMenuState {
    pub(crate) fn filtered_vehicles<'a>(&self, snap: &'a HudSnapshot) -> Vec<&'a DevCatalogRow> {
        snap.dev_vehicles
            .iter()
            .filter(|v| self.veh_cat_filter < 0 || v.category == self.veh_cat_filter)
            .collect()
    }

    pub(crate) fn click_tab_vehicles(
        &mut self,
        (lx, ly): (f32, f32),
        content: UiRect,
        snap: &HudSnapshot,
        actions: &mut Vec<UiAction>,
    ) {
        let lay = VehiclesLayout::compute(content);

        for (i, cat) in [-1, 0, 1, 2].into_iter().enumerate() {
            if lay.cat_btns[i].contains(lx, ly) {
                self.veh_cat_filter = cat;
                self.veh_selected = 0;
                self.veh_scroll = 0;
                self.veh_skin = 0;
                return;
            }
        }

        let vehs = self.filtered_vehicles(snap);
        if lay.veh_list.contains(lx, ly) {
            let row = ((ly - lay.veh_list.y) / VehiclesLayout::ROW_H) as usize + self.veh_scroll;
            if row < vehs.len() {
                self.veh_selected = row;
                self.veh_skin = 0;
            }
            return;
        }

        if lay.veh_prev.contains(lx, ly)
            && let Some(v) = vehs.get(self.veh_selected)
            && !v.skin_subs.is_empty()
        {
            self.veh_skin = (self.veh_skin + v.skin_subs.len() - 1) % v.skin_subs.len();
            return;
        }
        if lay.veh_next.contains(lx, ly)
            && let Some(v) = vehs.get(self.veh_selected)
            && !v.skin_subs.is_empty()
        {
            self.veh_skin = (self.veh_skin + 1) % v.skin_subs.len();
            return;
        }
        if lay.veh_spawn.contains(lx, ly)
            && let Some(v) = vehs.get(self.veh_selected)
        {
            actions.push(UiAction::DevSpawnVehicle {
                veh_idx: v.index,
                skin_slot: self.veh_skin,
            });
            self.set_status(format!("Замена машины: {}", v.display_name));
            return;
        }

        if lay.tr_list.contains(lx, ly) {
            let row = ((ly - lay.tr_list.y) / VehiclesLayout::ROW_H) as usize + self.tr_scroll;
            if row < snap.dev_trailers.len() {
                self.tr_selected = row;
                self.tr_skin = 0;
            }
            return;
        }
        if lay.tr_prev.contains(lx, ly)
            && let Some(tr) = snap.dev_trailers.get(self.tr_selected)
            && !tr.skin_subs.is_empty()
        {
            self.tr_skin = (self.tr_skin + tr.skin_subs.len() - 1) % tr.skin_subs.len();
            return;
        }
        if lay.tr_next.contains(lx, ly)
            && let Some(tr) = snap.dev_trailers.get(self.tr_selected)
            && !tr.skin_subs.is_empty()
        {
            self.tr_skin = (self.tr_skin + 1) % tr.skin_subs.len();
            return;
        }
        if lay.tr_attach.contains(lx, ly)
            && let Some(tr) = snap.dev_trailers.get(self.tr_selected)
        {
            actions.push(UiAction::DevAttachTrailer {
                tr_idx: tr.index,
                skin_slot: self.tr_skin,
            });
            self.set_status(format!("Прицеплен полуприцеп: {}", tr.display_name));
            return;
        }
        if lay.tr_detach.contains(lx, ly) {
            actions.push(UiAction::DevDetachTrailer);
            self.set_status("Полуприцеп отцеплен");
        }
    }

    pub(crate) fn draw_tab_vehicles(
        &self,
        dl: &mut UiDrawList,
        content: UiRect,
        snap: &HudSnapshot,
    ) {
        let lay = VehiclesLayout::compute(content);
        let (px, py) = self.pointer_pos;

        dl.text(
            UiFontId::Mono8x16,
            content.x,
            content.y,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Тягачи, грузовики и легковые:",
        );
        for (i, (cat, lbl)) in [(-1, "Все"), (0, "Легковые"), (1, "Грузовые"), (2, "Тягачи")]
            .into_iter()
            .enumerate()
        {
            let r = lay.cat_btns[i];
            dm_button(dl, r, lbl, self.veh_cat_filter == cat, r.contains(px, py));
        }

        let vehs = self.filtered_vehicles(snap);
        dl.panel(
            lay.veh_list,
            UiColor::rgba(18, 21, 28, 240),
            UiColor::rgba(65, 74, 90, 230),
        );
        for vis in 0..lay.veh_vis_rows {
            let idx = self.veh_scroll + vis;
            let Some(v) = vehs.get(idx) else {
                break;
            };
            let rr = UiRect::new(
                lay.veh_list.x + 2.0,
                lay.veh_list.y + vis as f32 * VehiclesLayout::ROW_H + 1.0,
                lay.veh_list.w - 10.0,
                22.0,
            );
            if idx == self.veh_selected {
                dl.rect(rr, UiColor::rgba(45, 105, 170, 235));
            } else if rr.contains(px, py) {
                dl.rect(rr, UiColor::rgba(42, 48, 60, 210));
            }
            let tag = match v.category {
                0 => "[Легк]",
                1 => "[Груз]",
                _ => "[Тяг]",
            };
            dl.text_clipped(
                UiFontId::Mono8x16,
                rr.x + 5.0,
                rr.y + 3.0,
                1.0,
                UiColor::rgba(235, 240, 248, 255),
                TextAlign::Left,
                rr.w - 8.0,
                format!("{tag} {} ({})", v.display_name, v.tech_name),
            );
        }
        dm_scrollbar(
            dl,
            lay.veh_list,
            self.veh_scroll,
            lay.veh_vis_rows,
            vehs.len(),
        );

        dm_button(dl, lay.veh_prev, "<", false, lay.veh_prev.contains(px, py));
        dm_button(dl, lay.veh_next, ">", false, lay.veh_next.contains(px, py));
        let skin_txt = vehs.get(self.veh_selected).map_or_else(
            || "Скин: 0 / 0".to_owned(),
            |v| {
                let n = v.skin_subs.len().max(1);
                let sub = v.skin_subs.get(self.veh_skin).copied().unwrap_or(0);
                format!("Скин: {} / {} (sub={sub})", (self.veh_skin % n) + 1, n)
            },
        );
        dl.text(
            UiFontId::Mono8x16,
            content.x + lay.left_w * 0.5,
            lay.veh_skin_y + 5.0,
            1.0,
            UiColor::rgba(215, 224, 238, 255),
            TextAlign::Center,
            skin_txt,
        );
        dm_button(
            dl,
            lay.veh_spawn,
            "Заменить машину игрока (на месте)",
            false,
            lay.veh_spawn.contains(px, py),
        );

        // Right column: Semi-trailers
        dl.text(
            UiFontId::Mono8x16,
            lay.right_x,
            content.y,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Полуприцепы (SEMI-TRAILERS):",
        );
        dl.panel(
            lay.tr_list,
            UiColor::rgba(18, 21, 28, 240),
            UiColor::rgba(65, 74, 90, 230),
        );
        for vis in 0..lay.tr_vis_rows {
            let idx = self.tr_scroll + vis;
            let Some(tr) = snap.dev_trailers.get(idx) else {
                break;
            };
            let rr = UiRect::new(
                lay.tr_list.x + 2.0,
                lay.tr_list.y + vis as f32 * VehiclesLayout::ROW_H + 1.0,
                lay.tr_list.w - 10.0,
                22.0,
            );
            if idx == self.tr_selected {
                dl.rect(rr, UiColor::rgba(45, 105, 170, 235));
            } else if rr.contains(px, py) {
                dl.rect(rr, UiColor::rgba(42, 48, 60, 210));
            }
            dl.text_clipped(
                UiFontId::Mono8x16,
                rr.x + 5.0,
                rr.y + 3.0,
                1.0,
                UiColor::rgba(235, 240, 248, 255),
                TextAlign::Left,
                rr.w - 8.0,
                format!("{} ({})", tr.display_name, tr.tech_name),
            );
        }
        dm_scrollbar(
            dl,
            lay.tr_list,
            self.tr_scroll,
            lay.tr_vis_rows,
            snap.dev_trailers.len(),
        );

        dm_button(dl, lay.tr_prev, "<", false, lay.tr_prev.contains(px, py));
        dm_button(dl, lay.tr_next, ">", false, lay.tr_next.contains(px, py));
        let tskin_txt = snap.dev_trailers.get(self.tr_selected).map_or_else(
            || "Скин: 0 / 0".to_owned(),
            |tr| {
                let n = tr.skin_subs.len().max(1);
                format!("Скин: {} / {}", (self.tr_skin % n) + 1, n)
            },
        );
        dl.text(
            UiFontId::Mono8x16,
            lay.right_x + lay.right_w * 0.5,
            lay.tr_skin_y + 5.0,
            1.0,
            UiColor::rgba(215, 224, 238, 255),
            TextAlign::Center,
            tskin_txt,
        );
        dm_button(
            dl,
            lay.tr_attach,
            "Прицепить к тягачу",
            false,
            lay.tr_attach.contains(px, py),
        );
        dm_button(
            dl,
            lay.tr_detach,
            "Отцепить текущий прицеп",
            false,
            lay.tr_detach.contains(px, py),
        );
    }
}
