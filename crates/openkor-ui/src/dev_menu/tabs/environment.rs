use crate::draw_list::{TextAlign, UiColor, UiDrawList, UiFontId, UiRect};
use crate::hud::HudSnapshot;
use crate::input::UiAction;

use crate::dev_menu::layout::EnvironmentLayout;
use crate::dev_menu::widgets::{dm_button, dm_checkbox, dm_slider};
use crate::dev_menu::{ActiveSlider, DevMenuState, WEATHER_ZONES};

impl DevMenuState {
    pub(crate) fn click_tab_environment(
        &mut self,
        (lx, ly): (f32, f32),
        content: UiRect,
        snap: &HudSnapshot,
        actions: &mut Vec<UiAction>,
    ) {
        let lay = EnvironmentLayout::compute(content);

        if lay.hour_slider_track.contains(lx, ly) {
            self.active_slider = Some(ActiveSlider::Hour);
            let t =
                ((lx - lay.hour_slider_track.x) / lay.hour_slider_track.w.max(1.0)).clamp(0.0, 1.0);
            let h = f64::from(t) * 23.99;
            self.locked_hour = h;
            actions.push(UiAction::SetTimeOfDay { hour: h });
            if self.freeze_time {
                actions.push(self.bg_flags_action());
            }
            return;
        }
        for (i, hour) in [6.0, 12.0, 19.5, 0.0].into_iter().enumerate() {
            if lay.hour_presets[i].contains(lx, ly) {
                self.locked_hour = hour;
                actions.push(UiAction::SetTimeOfDay { hour });
                if self.freeze_time {
                    actions.push(self.bg_flags_action());
                }
                self.set_status(format!("Время суток: {hour:04.1} ч"));
                return;
            }
        }
        if lay.freeze_time.contains(lx, ly) {
            self.freeze_time = !self.freeze_time;
            self.locked_hour = snap.hour;
            actions.push(self.bg_flags_action());
            return;
        }
        for (i, mult) in [0.5_f32, 1.0, 5.0, 15.0, 60.0].into_iter().enumerate() {
            if lay.speed_btns[i].contains(lx, ly) {
                self.time_speed_mult = mult;
                actions.push(UiAction::DevSetTimeSpeed { mult });
                self.set_status(format!("Скорость времени: x{mult}"));
                return;
            }
        }

        if lay.weather_slider_track.contains(lx, ly) {
            self.active_slider = Some(ActiveSlider::Weather);
            let t = ((lx - lay.weather_slider_track.x) / lay.weather_slider_track.w.max(1.0))
                .clamp(0.0, 1.0);
            self.locked_weather = t;
            actions.push(UiAction::DevSetWeatherIntensity { level: t, zone: -1 });
            if self.freeze_weather {
                actions.push(self.bg_flags_action());
            }
            return;
        }
        let presets = [
            (0.0_f32, 0, "Ясно"),
            (0.72, -1, "Туман"),
            (0.85, 0, "Дождь"),
            (1.0, 0, "Гроза"),
        ];
        for (i, &(lvl, zone, label)) in presets.iter().enumerate() {
            if lay.weather_presets[i].contains(lx, ly) {
                self.locked_weather = lvl;
                actions.push(UiAction::DevSetWeatherIntensity { level: lvl, zone });
                if self.freeze_weather {
                    actions.push(self.bg_flags_action());
                }
                self.set_status(format!("Погода: {label}"));
                return;
            }
        }
        if lay.freeze_weather.contains(lx, ly) {
            self.freeze_weather = !self.freeze_weather;
            self.locked_weather = (snap.weather_intensity_pct * 0.01).clamp(0.0, 1.0);
            actions.push(self.bg_flags_action());
            return;
        }
        for (z, &zone_name) in WEATHER_ZONES.iter().enumerate() {
            if lay.zone_btns[z].contains(lx, ly) {
                actions.push(UiAction::DevSetWeatherZone { zone: z as i32 });
                self.set_status(format!("Зона погоды: {zone_name}"));
                return;
            }
        }
    }

    pub(crate) fn draw_tab_environment(
        &self,
        dl: &mut UiDrawList,
        content: UiRect,
        snap: &HudSnapshot,
    ) {
        let lay = EnvironmentLayout::compute(content);
        let (px, py) = self.pointer_pos;

        let hh = snap.hour.rem_euclid(24.0) as i32;
        let mm = (snap.hour.fract().abs() * 60.0) as i32;
        dl.text(
            UiFontId::Mono8x16,
            content.x,
            content.y,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            format!("Время суток (сейчас {hh:02}:{mm:02}):"),
        );
        dm_slider(
            dl,
            (content.x, lay.hour_slider_top, lay.left_w),
            "Часы (0.0 - 24.0)",
            &format!("{:.2} ч", snap.hour),
            (snap.hour as f32 / 24.0).clamp(0.0, 1.0),
            lay.hour_slider_track.contains(px, py)
                || self.active_slider == Some(ActiveSlider::Hour),
        );
        for (i, lbl) in ["Утро 06:00", "День 12:00", "Закат 19:30", "Ночь 00:00"]
            .iter()
            .enumerate()
        {
            let r = lay.hour_presets[i];
            dm_button(dl, r, lbl, false, r.contains(px, py));
        }
        dm_checkbox(
            dl,
            lay.freeze_time,
            "Заморозить ход времени",
            self.freeze_time,
            lay.freeze_time.contains(px, py),
        );
        dl.text(
            UiFontId::Mono8x16,
            content.x,
            lay.speed_hdr_y,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Скорость течения времени:",
        );
        for (i, (m, lbl)) in [
            (0.5_f32, "x0.5"),
            (1.0, "x1"),
            (5.0, "x5"),
            (15.0, "x15"),
            (60.0, "x60"),
        ]
        .into_iter()
        .enumerate()
        {
            let r = lay.speed_btns[i];
            dm_button(
                dl,
                r,
                lbl,
                (self.time_speed_mult - m).abs() < 0.05,
                r.contains(px, py),
            );
        }

        dl.text(
            UiFontId::Mono8x16,
            lay.rx,
            content.y,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Погода, облачность и осадки:",
        );
        dm_slider(
            dl,
            (lay.rx, lay.weather_slider_top, lay.right_w),
            "Интенсивность непогоды",
            &format!("{:.0}%", snap.weather_intensity_pct),
            (snap.weather_intensity_pct * 0.01).clamp(0.0, 1.0),
            lay.weather_slider_track.contains(px, py)
                || self.active_slider == Some(ActiveSlider::Weather),
        );
        for (i, lbl) in ["Ясно", "Туман", "Дождь", "Гроза"].iter().enumerate() {
            let r = lay.weather_presets[i];
            dm_button(dl, r, lbl, false, r.contains(px, py));
        }
        dm_checkbox(
            dl,
            lay.freeze_weather,
            "Заморозить погоду",
            self.freeze_weather,
            lay.freeze_weather.contains(px, py),
        );
        dl.text(
            UiFontId::Mono8x16,
            lay.rx,
            lay.zones_hdr_y,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Палитры зон WEATHER.INI (WEATHER1..8):",
        );
        for (z, lbl) in WEATHER_ZONES.iter().enumerate() {
            let r = lay.zone_btns[z];
            dm_button(
                dl,
                r,
                lbl,
                snap.weather_zone == z as i32,
                r.contains(px, py),
            );
        }
    }
}
