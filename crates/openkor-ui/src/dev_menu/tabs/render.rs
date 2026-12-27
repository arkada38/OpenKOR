use openkor_vfs::Vfs;

use crate::draw_list::{TextAlign, UiColor, UiDrawList, UiFontId, UiRect};
use crate::hud::{DevRenderOverrides, HudSnapshot};
use crate::input::{UiAction, UiOptions};
use crate::openkor_settings::{
    FPS_CAP_PRESETS, GraphicsPreset, fps_cap_label, msaa_label, step_preset_u32,
    step_supported_msaa,
};

use crate::dev_menu::layout::RenderTabLayout;
use crate::dev_menu::widgets::{dm_button, dm_checkbox, dm_scrollbar, dm_toggle_pill};
use crate::dev_menu::{DevMenuState, RenderDebugView};

pub(crate) struct AbPassSpec {
    pub(crate) label: &'static str,
    pub(crate) is_enabled: fn(&DevRenderOverrides) -> bool,
    pub(crate) toggle: fn(&mut DevRenderOverrides),
}

pub(crate) const AB_PASS_SPECS: [AbPassSpec; 10] = [
    AbPassSpec {
        label: "CSM",
        is_enabled: |o| !o.disable_shadow_csm,
        toggle: |o| o.disable_shadow_csm = !o.disable_shadow_csm,
    },
    AbPassSpec {
        label: "Spot",
        is_enabled: |o| !o.disable_shadow_spot,
        toggle: |o| o.disable_shadow_spot = !o.disable_shadow_spot,
    },
    AbPassSpec {
        label: "EnvProbe",
        is_enabled: |o| !o.disable_env_probe,
        toggle: |o| o.disable_env_probe = !o.disable_env_probe,
    },
    AbPassSpec {
        label: "SideMirr",
        is_enabled: |o| !o.disable_side_mirrors,
        toggle: |o| o.disable_side_mirrors = !o.disable_side_mirrors,
    },
    AbPassSpec {
        label: "TopMirr",
        is_enabled: |o| !o.disable_top_mirror,
        toggle: |o| o.disable_top_mirror = !o.disable_top_mirror,
    },
    AbPassSpec {
        label: "GTAO",
        is_enabled: |o| !o.disable_gtao,
        toggle: |o| o.disable_gtao = !o.disable_gtao,
    },
    AbPassSpec {
        label: "SSR",
        is_enabled: |o| !o.disable_ssr,
        toggle: |o| o.disable_ssr = !o.disable_ssr,
    },
    AbPassSpec {
        label: "Bloom",
        is_enabled: |o| !o.disable_bloom,
        toggle: |o| o.disable_bloom = !o.disable_bloom,
    },
    AbPassSpec {
        label: "FXAA",
        is_enabled: |o| !o.disable_fxaa,
        toggle: |o| o.disable_fxaa = !o.disable_fxaa,
    },
    AbPassSpec {
        label: "Cab3D",
        is_enabled: |o| !o.disable_cab_3d,
        toggle: |o| o.disable_cab_3d = !o.disable_cab_3d,
    },
];

impl DevMenuState {
    pub(crate) fn click_tab_render(
        &mut self,
        (lx, ly): (f32, f32),
        content: UiRect,
        options: &mut UiOptions,
        vfs: &dyn Vfs,
        actions: &mut Vec<UiAction>,
    ) {
        let lay = RenderTabLayout::compute(content);

        if lay.profiler_hud_btn.contains(lx, ly) {
            let next = self.effective_profiler_hud().next();
            self.set_profiler_hud(next);
            self.save_ini(vfs, options);
            self.set_status(format!("Оверлей профайлера: {}", next.label()));
            return;
        }
        if lay.wireframe_check.contains(lx, ly) {
            options.wireframe = !options.wireframe;
            self.ini_wireframe = options.wireframe;
            actions.push(UiAction::ApplyOptions(options.clone()));
            self.save_ini(vfs, options);
            return;
        }
        if lay.traffic_check.contains(lx, ly) {
            self.world_traffic = !self.world_traffic;
            self.save_ini(vfs, options);
            return;
        }
        if lay.lights_check.contains(lx, ly) {
            self.world_lights = !self.world_lights;
            self.save_ini(vfs, options);
            return;
        }
        if lay.clear_traffic_btn.contains(lx, ly) {
            actions.push(UiAction::DevClearNearbyTraffic);
            self.set_status("Ближайший ИИ-трафик сброшен");
            return;
        }
        if lay.cam_cab_btn.contains(lx, ly) {
            actions.push(UiAction::CycleCabinCamera);
            self.set_status("Переключение камеры 3D-кабины...");
            return;
        }
        if lay.msaa_btn.contains(lx, ly) {
            let mask = options.supported_msaa_mask | 0b001;
            let next = step_supported_msaa(options.openkor.msaa_samples, mask, 1);
            if next == options.openkor.msaa_samples && (mask & 0b110) == 0 {
                self.set_status("MSAA не поддерживается текущим GPU-адаптером");
            } else {
                options.openkor.msaa_samples = next;
                options.openkor.preset = GraphicsPreset::Custom;
                options.openkor_cli_shadow.msaa_samples = None;
                options.openkor_cli_shadow.preset = None;
                self.sync_from_openkor(options);
                actions.push(UiAction::SetMsaaSamples(next));
                options.save_openkor_ini(vfs);
                self.set_status(format!("MSAA: {}", msaa_label(next)));
            }
            return;
        }
        if lay.reload_pbr_btn.contains(lx, ly) {
            actions.push(UiAction::DevReloadMaterials);
            self.set_status("Перезагрузка PBR и 3D-кабины...");
            return;
        }
        if lay.auto_cab_check.contains(lx, ly) {
            self.cabin_auto_reload = !self.cabin_auto_reload;
            actions.push(UiAction::SetDevCabinAutoReload(self.cabin_auto_reload));
            self.set_status(if self.cabin_auto_reload {
                "Авто-перезагрузка 3D-кабины (0.5с): ВКЛ"
            } else {
                "Авто-перезагрузка 3D-кабины: ВЫКЛ"
            });
            return;
        }
        if lay.debug_view_btn.contains(lx, ly) {
            self.render_debug_view = self.render_debug_view.next();
            actions.push(UiAction::SetRenderDebugView(self.render_debug_view));
            self.set_status(format!(
                "Отладка рендера: {}",
                self.render_debug_view.label()
            ));
            return;
        }

        // Right column: Pacing + A/B pass-bypass switches
        if lay.vsync_check.contains(lx, ly) {
            options.openkor.vsync = !options.openkor.vsync;
            options.openkor_cli_shadow.vsync = None;
            self.sync_from_openkor(options);
            actions.push(options.pacing_action());
            options.save_openkor_ini(vfs);
            self.set_status(if self.vsync {
                "VSync: ВКЛ"
            } else {
                "VSync: ВЫКЛ (разблокированный FPS)"
            });
            return;
        }
        if lay.interp_check.contains(lx, ly) {
            options.openkor.render_interpolation = !options.openkor.render_interpolation;
            options.openkor_cli_shadow.render_interpolation = None;
            self.sync_from_openkor(options);
            actions.push(options.pacing_action());
            options.save_openkor_ini(vfs);
            self.set_status(if self.render_interpolation {
                "Интерполяция кадров: ВКЛ"
            } else {
                "Интерполяция кадров: ВЫКЛ (60 Гц lockstep)"
            });
            return;
        }
        if lay.fps_cap_btn.contains(lx, ly) {
            options.openkor.max_fps = step_preset_u32(options.openkor.max_fps, &FPS_CAP_PRESETS, 1);
            options.openkor_cli_shadow.max_fps = None;
            self.sync_from_openkor(options);
            actions.push(options.pacing_action());
            options.save_openkor_ini(vfs);
            let lbl = fps_cap_label(self.max_fps);
            self.set_status(format!("Лимит FPS: {lbl}"));
            return;
        }

        if lay.ab_reset_btn.contains(lx, ly) {
            self.render_overrides.reset();
            actions.push(UiAction::SetDevRenderOverrides(self.render_overrides));
            self.set_status("A/B байпасы проходов сброшены");
            return;
        }

        for (i, spec) in AB_PASS_SPECS.iter().enumerate() {
            if lay.ab_pills[i].contains(lx, ly) {
                (spec.toggle)(&mut self.render_overrides);
                actions.push(UiAction::SetDevRenderOverrides(self.render_overrides));
                let state_str = if (spec.is_enabled)(&self.render_overrides) {
                    "ВКЛ"
                } else {
                    "БАЙПАС"
                };
                self.set_status(format!("A/B проход {}: {state_str}", spec.label));
                return;
            }
        }
    }

    pub(crate) fn draw_tab_render(
        &self,
        dl: &mut UiDrawList,
        content: UiRect,
        snap: &HudSnapshot,
        options: &UiOptions,
    ) {
        let lay = RenderTabLayout::compute(content);
        let (px, py) = self.pointer_pos;

        let hud_mode = self.effective_profiler_hud();
        dm_button(
            dl,
            lay.profiler_hud_btn,
            &format!("HUD: {}", hud_mode.label()),
            hud_mode != crate::hud::ProfilerHudMode::Off,
            lay.profiler_hud_btn.contains(px, py),
        );
        dm_checkbox(
            dl,
            lay.wireframe_check,
            "Wireframe 3D",
            options.wireframe,
            lay.wireframe_check.contains(px, py),
        );
        dm_checkbox(
            dl,
            lay.traffic_check,
            "3D-метки ИИ-трафика (скорость / задний ход / роль)",
            self.world_traffic,
            lay.traffic_check.contains(px, py),
        );
        dm_checkbox(
            dl,
            lay.lights_check,
            "3D-метки точечных источников света в мире",
            self.world_lights,
            lay.lights_check.contains(px, py),
        );

        dm_button(
            dl,
            lay.clear_traffic_btn,
            "Сбросить ИИ-трафик рядом",
            false,
            lay.clear_traffic_btn.contains(px, py),
        );
        dm_button(
            dl,
            lay.cam_cab_btn,
            "Камера Каб",
            false,
            lay.cam_cab_btn.contains(px, py),
        );
        dm_button(
            dl,
            lay.msaa_btn,
            &format!("MSAA: {}", msaa_label(self.msaa_samples)),
            false,
            lay.msaa_btn.contains(px, py),
        );
        dm_button(
            dl,
            lay.reload_pbr_btn,
            "Reload PBR/Каб",
            false,
            lay.reload_pbr_btn.contains(px, py),
        );
        dm_checkbox(
            dl,
            lay.auto_cab_check,
            "АвтоКаб",
            self.cabin_auto_reload,
            lay.auto_cab_check.contains(px, py),
        );
        dm_button(
            dl,
            lay.debug_view_btn,
            &format!("Отладка рендера: {}", self.render_debug_view.label()),
            self.render_debug_view != RenderDebugView::Off,
            lay.debug_view_btn.contains(px, py),
        );

        // Right column: pacing + A/B pass-bypass switches
        dm_checkbox(
            dl,
            lay.vsync_check,
            "VSync",
            self.vsync,
            lay.vsync_check.contains(px, py),
        );
        dm_checkbox(
            dl,
            lay.interp_check,
            "Интерп. >60",
            self.render_interpolation,
            lay.interp_check.contains(px, py),
        );
        dm_button(
            dl,
            lay.fps_cap_btn,
            &format!("Лимит FPS: {}", fps_cap_label(self.max_fps)),
            false,
            lay.fps_cap_btn.contains(px, py),
        );

        let bypass_n = self.render_overrides.active_count();
        let ab_title = if bypass_n > 0 {
            format!("A/B проходы (выкл: {bypass_n}):")
        } else {
            "A/B проходы (live):".to_owned()
        };
        dl.text_clipped(
            UiFontId::Mono8x16,
            lay.rx,
            lay.ab_hdr_y,
            1.0,
            if bypass_n > 0 {
                UiColor::AMBER
            } else {
                UiColor::rgba(180, 215, 250, 255)
            },
            TextAlign::Left,
            (lay.ab_reset_btn.x - lay.rx - 4.0).max(40.0),
            ab_title,
        );
        dm_button(
            dl,
            lay.ab_reset_btn,
            "Сбросить всё",
            bypass_n > 0,
            lay.ab_reset_btn.contains(px, py),
        );

        for (i, spec) in AB_PASS_SPECS.iter().enumerate() {
            let r = lay.ab_pills[i];
            dm_toggle_pill(
                dl,
                r,
                spec.label,
                (spec.is_enabled)(&self.render_overrides),
                r.contains(px, py),
            );
        }

        // Bottom: Scrollable Light Inspector
        dl.text_clipped(
            UiFontId::Mono8x16,
            content.x,
            lay.light_hdr_y,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            content.w,
            format!(
                "Свет: 3D={} (lit={}) | Активных: {} (всего в списке: {})",
                snap.draw_calls_3d,
                snap.lit_draw_calls_3d,
                snap.active_lights_count,
                snap.dev_light_inspector.len()
            ),
        );
        dl.panel(
            lay.light_box,
            UiColor::rgba(18, 21, 28, 240),
            UiColor::rgba(65, 74, 90, 230),
        );
        let pad_top = 5.0;
        if snap.dev_light_inspector.is_empty() {
            dl.text_clipped(
                UiFontId::Mono8x16,
                lay.light_box.x + 7.0,
                lay.light_box.y + pad_top,
                1.0,
                UiColor::rgba(155, 168, 185, 255),
                TextAlign::Left,
                lay.light_box.w - 14.0,
                "(Нет активных источников света)",
            );
        } else {
            let max_scroll = snap
                .dev_light_inspector
                .len()
                .saturating_sub(lay.light_vis_rows);
            let start = self.light_scroll.min(max_scroll);
            for (vis, l) in snap
                .dev_light_inspector
                .iter()
                .skip(start)
                .take(lay.light_vis_rows)
                .enumerate()
            {
                let row = format!(
                    "L#{:<2} [{:<4}] RGB({:.1},{:.1},{:.1}) R:{:.0} Pos:({:.0},{:.0},{:.0})",
                    l.slot,
                    l.kind,
                    l.diffuse_rgb[0],
                    l.diffuse_rgb[1],
                    l.diffuse_rgb[2],
                    l.range,
                    l.pos_or_dir[0],
                    l.pos_or_dir[1],
                    l.pos_or_dir[2],
                );
                dl.text_clipped(
                    UiFontId::Mono8x16,
                    lay.light_box.x + 7.0,
                    lay.light_box.y + pad_top + vis as f32 * RenderTabLayout::LIGHT_ROW_H,
                    1.0,
                    UiColor::rgba(225, 232, 244, 255),
                    TextAlign::Left,
                    lay.light_box.w - 18.0,
                    row,
                );
            }
            dm_scrollbar(
                dl,
                lay.light_box,
                start,
                lay.light_vis_rows,
                snap.dev_light_inspector.len(),
            );
        }
    }
}
