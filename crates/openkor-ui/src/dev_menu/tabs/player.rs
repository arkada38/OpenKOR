use crate::draw_list::{TextAlign, UiColor, UiDrawList, UiFontId, UiRect};
use crate::hud::HudSnapshot;
use crate::input::UiAction;

use crate::dev_menu::DevMenuState;
use crate::dev_menu::layout::PlayerLayout;
use crate::dev_menu::widgets::{dm_button, dm_checkbox, dm_editbox};

impl DevMenuState {
    pub(crate) fn click_tab_player(
        &mut self,
        (lx, ly): (f32, f32),
        content: UiRect,
        actions: &mut Vec<UiAction>,
    ) {
        let lay = PlayerLayout::compute(content);

        for (i, r) in lay.action_btns.iter().enumerate() {
            if r.contains(lx, ly) {
                match i {
                    0 => {
                        actions.push(UiAction::ServiceRepair { free: true });
                        self.set_status("Выполнен полный ремонт");
                    }
                    1 => {
                        actions.push(UiAction::ServiceRefuel { free: true });
                        self.set_status("Бак заправлен полностью");
                    }
                    2 => {
                        actions.push(UiAction::DevPlaceOnRoad);
                        self.set_status("Машина возвращена на дорогу");
                    }
                    3 => {
                        actions.push(UiAction::DevInstallAllUpgrades);
                        self.set_status("Установлены все апгрейды СТО");
                    }
                    4 => {
                        actions.push(UiAction::DevGrantLicenses { count: 5 });
                        self.set_status("Выдано +5 лицензий на найм");
                    }
                    _ => {
                        actions.push(UiAction::ClearPoliceLaw);
                        self.set_status("Погоня и штрафы сброшены");
                    }
                }
                return;
            }
        }

        for (i, amt) in [10_000, 100_000, 1_000_000].into_iter().enumerate() {
            if lay.money_presets[i].contains(lx, ly) {
                actions.push(UiAction::GrantMoneyCheat { amount: amt });
                self.set_status(format!("Начислено +${amt}"));
                return;
            }
        }
        if lay.money_edit.contains(lx, ly) {
            self.active_edit_id = 201;
            return;
        }
        if lay.money_set.contains(lx, ly)
            && let Ok(val) = self.money_buf.trim().parse::<i32>()
        {
            actions.push(UiAction::DevSetMoney { amount: val.max(0) });
            self.set_status(format!("Баланс установлен: ${}", val.max(0)));
            return;
        }

        for (i, r) in lay.checks.iter().enumerate() {
            if r.contains(lx, ly) {
                match i {
                    0 => self.god_mode = !self.god_mode,
                    1 => self.inf_fuel = !self.inf_fuel,
                    2 => self.ignore_police = !self.ignore_police,
                    _ => self.reveal_map = !self.reveal_map,
                }
                actions.push(self.bg_flags_action());
                return;
            }
        }

        if lay.hazard_spikes.contains(lx, ly) {
            self.ignore_police = false;
            actions.push(self.bg_flags_action());
            actions.push(UiAction::DevSpawnHazard { kind: 2, count: 1 });
            self.open = false;
            self.set_status("Шипы установлены (+25 м)");
            return;
        }
        if lay.hazard_mines.contains(lx, ly) {
            self.ignore_police = false;
            actions.push(self.bg_flags_action());
            actions.push(UiAction::DevSpawnHazard { kind: 1, count: 3 });
            self.open = false;
            self.set_status("Мины (3 шт) установлены (+25 м)");
        }
    }

    pub(crate) fn draw_tab_player(
        &self,
        dl: &mut UiDrawList,
        content: UiRect,
        snap: &HudSnapshot,
        caret_on: bool,
    ) {
        let lay = PlayerLayout::compute(content);
        let (px, py) = self.pointer_pos;

        dl.text(
            UiFontId::Mono8x16,
            content.x,
            content.y,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Мгновенные действия:",
        );
        let labels = [
            "Полный ремонт (машина + узлы + груз)",
            "Полная заправка бака",
            "Вернуть на дорогу / поставить на колёса",
            "Установить все апгрейды СТО",
            "Выдать лицензии на найм водителей (+5)",
            "Сбросить погоню полиции/мафии и штрафы",
        ];
        for (i, lbl) in labels.iter().enumerate() {
            let r = lay.action_btns[i];
            dm_button(dl, r, lbl, false, r.contains(px, py));
        }

        dl.text(
            UiFontId::Mono8x16,
            content.x,
            lay.money_hdr_y,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            format!("Баланс игрока: ${}", snap.capital),
        );
        for (i, lbl) in ["+$10 000", "+$100 000", "+$1 000 000"].iter().enumerate() {
            let r = lay.money_presets[i];
            dm_button(dl, r, lbl, false, r.contains(px, py));
        }
        dm_editbox(
            dl,
            lay.money_edit,
            &self.money_buf,
            self.active_edit_id == 201,
            lay.money_edit.contains(px, py),
            caret_on,
        );
        dm_button(
            dl,
            lay.money_set,
            "Установить $",
            false,
            lay.money_set.contains(px, py),
        );

        dl.text(
            UiFontId::Mono8x16,
            lay.rx,
            content.y,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Постоянные режимы (активны в фоне):",
        );
        let checks = [
            (self.god_mode, "Бессмертие (God Mode: тягач + груз)"),
            (self.inf_fuel, "Бесконечное топливо"),
            (self.ignore_police, "Игнор полиции, вертолёта, мин и мафии"),
            (self.reveal_map, "Открыть всю карту и секретные грузы"),
        ];
        for (i, &(val, lbl)) in checks.iter().enumerate() {
            let r = lay.checks[i];
            dm_checkbox(dl, r, lbl, val, r.contains(px, py));
        }

        dl.text(
            UiFontId::Mono8x16,
            lay.rx,
            lay.hazard_hdr_y,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Дорожные опасности (+25 м впереди):",
        );
        dm_button(
            dl,
            lay.hazard_spikes,
            "Шипы (+25 м)",
            false,
            lay.hazard_spikes.contains(px, py),
        );
        dm_button(
            dl,
            lay.hazard_mines,
            "Мины 3 шт (+25 м)",
            false,
            lay.hazard_mines.contains(px, py),
        );

        dl.text(
            UiFontId::Mono8x16,
            lay.rx,
            lay.info_hdr_y,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Состояние текущей машины:",
        );
        dl.text_clipped(
            UiFontId::Mono8x16,
            lay.rx,
            lay.info_hdr_y + 22.0,
            1.0,
            UiColor::rgba(220, 228, 240, 255),
            TextAlign::Left,
            lay.col_w,
            format!(
                "Модель: {} (grp={}, id={})",
                snap.vehicle_name, snap.player_grp, snap.player_res_id
            ),
        );
        dl.text_clipped(
            UiFontId::Mono8x16,
            lay.rx,
            lay.info_hdr_y + 42.0,
            1.0,
            UiColor::rgba(220, 228, 240, 255),
            TextAlign::Left,
            lay.col_w,
            format!(
                "Топливо: {:.0} / {:.0} л | Износ: {:.2}",
                snap.fuel_liters, snap.tank_cap, snap.wear_norm
            ),
        );
        dl.text_clipped(
            UiFontId::Mono8x16,
            lay.rx,
            lay.info_hdr_y + 62.0,
            1.0,
            UiColor::rgba(220, 228, 240, 255),
            TextAlign::Left,
            lay.col_w,
            format!(
                "Полуприцеп: {}",
                snap.trailer_name.as_deref().unwrap_or("нет")
            ),
        );
    }
}
