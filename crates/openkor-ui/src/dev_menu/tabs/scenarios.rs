use crate::draw_list::{TextAlign, UiColor, UiDrawList, UiFontId, UiRect};
use crate::hud::HudSnapshot;
use crate::input::UiAction;

use crate::dev_menu::DevMenuState;
use crate::dev_menu::layout::ScenariosLayout;
use crate::dev_menu::widgets::{dm_button, dm_editbox, dm_scrollbar};

impl DevMenuState {
    pub(crate) fn click_tab_scenarios(
        &mut self,
        (lx, ly): (f32, f32),
        content: UiRect,
        snap: &HudSnapshot,
        actions: &mut Vec<UiAction>,
    ) {
        let lay = ScenariosLayout::compute(content);

        if lay.scn_list.contains(lx, ly) {
            let row = ((ly - lay.scn_list.y) / ScenariosLayout::ROW_H) as usize + self.scn_scroll;
            if row < snap.scenario_files.len() {
                self.scn_selected = row;
                self.scn_path_buf = snap.scenario_files[row].clone();
            }
            return;
        }
        if lay.run_btn.contains(lx, ly)
            && let Some(scn) = snap.scenario_files.get(self.scn_selected)
        {
            actions.push(UiAction::DevRunScenarioFile { path: scn.clone() });
            self.open = false;
            self.set_status(format!("Запущен сценарий: {scn}"));
            return;
        }
        if lay.stop_btn.contains(lx, ly) {
            actions.push(UiAction::DevStopScenario);
            self.set_status("Сценарий остановлен");
            return;
        }
        if lay.path_edit.contains(lx, ly) {
            self.active_edit_id = 601;
            return;
        }
        if lay.path_go.contains(lx, ly) {
            let path = self.scn_path_buf.trim().to_owned();
            if !path.is_empty() {
                actions.push(UiAction::DevRunScenarioFile { path: path.clone() });
                self.open = false;
                self.set_status(format!("Запущен сценарий: {path}"));
            }
        }
    }

    pub(crate) fn draw_tab_scenarios(
        &self,
        dl: &mut UiDrawList,
        content: UiRect,
        snap: &HudSnapshot,
        caret_on: bool,
    ) {
        let lay = ScenariosLayout::compute(content);
        let (px, py) = self.pointer_pos;

        dl.text(
            UiFontId::Mono8x16,
            content.x,
            content.y,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Кат-сцены, бенчмарк и сценарии (.scn):",
        );
        dl.panel(
            lay.scn_list,
            UiColor::rgba(18, 21, 28, 240),
            UiColor::rgba(65, 74, 90, 230),
        );
        for vis in 0..lay.scn_vis_rows {
            let idx = self.scn_scroll + vis;
            let Some(scn) = snap.scenario_files.get(idx) else {
                break;
            };
            let rr = UiRect::new(
                lay.scn_list.x + 2.0,
                lay.scn_list.y + vis as f32 * ScenariosLayout::ROW_H + 1.0,
                lay.scn_list.w - 10.0,
                22.0,
            );
            if idx == self.scn_selected {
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
                scn,
            );
        }
        dm_scrollbar(
            dl,
            lay.scn_list,
            self.scn_scroll,
            lay.scn_vis_rows,
            snap.scenario_files.len(),
        );

        dm_button(
            dl,
            lay.run_btn,
            "Запустить выбранный сценарий",
            false,
            lay.run_btn.contains(px, py),
        );
        dm_button(
            dl,
            lay.stop_btn,
            "Остановить текущий сценарий",
            false,
            lay.stop_btn.contains(px, py),
        );

        dl.text(
            UiFontId::Mono8x16,
            lay.rx,
            lay.path_hdr_y,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Файл сценария (.scn):",
        );
        dm_editbox(
            dl,
            lay.path_edit,
            &self.scn_path_buf,
            self.active_edit_id == 601,
            lay.path_edit.contains(px, py),
            caret_on,
        );
        dm_button(
            dl,
            lay.path_go,
            "Запустить",
            false,
            lay.path_go.contains(px, py),
        );

        dl.panel(
            lay.status_box,
            UiColor::rgba(18, 21, 28, 240),
            UiColor::rgba(65, 74, 90, 230),
        );
        let (st_hdr, st_line) = match &snap.dev_scenario_banner {
            Some(b) if b.running => (
                format!(
                    "Статус: ВЫПОЛНЯЕТСЯ | Шаг: {} / {}",
                    b.current_step, b.total_steps
                ),
                b.status_line.as_str(),
            ),
            Some(b) if b.error => ("Статус: ОШИБКА".to_owned(), b.status_line.as_str()),
            Some(b) => ("Статус: ГОТОВ".to_owned(), b.status_line.as_str()),
            None => (
                "Статус: ГОТОВ".to_owned(),
                "Выберите кат-сцену или .scn и нажмите Запустить",
            ),
        };
        dl.text_clipped(
            UiFontId::Mono8x16,
            lay.status_box.x + 8.0,
            lay.status_box.y + 8.0,
            1.0,
            UiColor::rgba(130, 235, 165, 255),
            TextAlign::Left,
            lay.status_box.w - 16.0,
            st_hdr,
        );
        dl.text_clipped(
            UiFontId::Mono8x16,
            lay.status_box.x + 8.0,
            lay.status_box.y + 32.0,
            1.0,
            UiColor::rgba(220, 228, 240, 255),
            TextAlign::Left,
            lay.status_box.w - 16.0,
            st_line,
        );
    }
}
