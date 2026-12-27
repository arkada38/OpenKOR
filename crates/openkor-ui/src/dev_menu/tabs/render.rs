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
use crate::dev_menu::{
    DevMenuState, MAX_RENDER_DEBUG_TILES, RenderDebugView, render_debug_mask_tiles,
};

pub(crate) struct AbPassSpec {
    pub(crate) label: &'static str,
    pub(crate) is_enabled: fn(&DevRenderOverrides) -> bool,
    pub(crate) toggle: fn(&mut DevRenderOverrides),
    /// True for diagnostic freeze/isolation modes where active state means `flag == true`
    /// (highlighted amber rather than inverted bypass).
    pub(crate) is_mode: bool,
}

pub(crate) const AB_PASS_SPECS: [AbPassSpec; 13] = [
    AbPassSpec {
        label: "CSM",
        is_enabled: |o| !o.disable_shadow_csm,
        toggle: |o| o.disable_shadow_csm = !o.disable_shadow_csm,
        is_mode: false,
    },
    AbPassSpec {
        label: "Spot",
        is_enabled: |o| !o.disable_shadow_spot,
        toggle: |o| o.disable_shadow_spot = !o.disable_shadow_spot,
        is_mode: false,
    },
    AbPassSpec {
        label: "EnvPrb",
        is_enabled: |o| !o.disable_env_probe,
        toggle: |o| o.disable_env_probe = !o.disable_env_probe,
        is_mode: false,
    },
    AbPassSpec {
        label: "SideMr",
        is_enabled: |o| !o.disable_side_mirrors,
        toggle: |o| o.disable_side_mirrors = !o.disable_side_mirrors,
        is_mode: false,
    },
    AbPassSpec {
        label: "TopMr",
        is_enabled: |o| !o.disable_top_mirror,
        toggle: |o| o.disable_top_mirror = !o.disable_top_mirror,
        is_mode: false,
    },
    AbPassSpec {
        label: "GTAO",
        is_enabled: |o| !o.disable_gtao,
        toggle: |o| o.disable_gtao = !o.disable_gtao,
        is_mode: false,
    },
    AbPassSpec {
        label: "SSR",
        is_enabled: |o| !o.disable_ssr,
        toggle: |o| o.disable_ssr = !o.disable_ssr,
        is_mode: false,
    },
    AbPassSpec {
        label: "Bloom",
        is_enabled: |o| !o.disable_bloom,
        toggle: |o| o.disable_bloom = !o.disable_bloom,
        is_mode: false,
    },
    AbPassSpec {
        label: "FXAA",
        is_enabled: |o| !o.disable_fxaa,
        toggle: |o| o.disable_fxaa = !o.disable_fxaa,
        is_mode: false,
    },
    AbPassSpec {
        label: "Cab3D",
        is_enabled: |o| !o.disable_cab_3d,
        toggle: |o| o.disable_cab_3d = !o.disable_cab_3d,
        is_mode: false,
    },
    AbPassSpec {
        label: "SSRonly",
        is_enabled: |o| !o.ssr_only,
        toggle: |o| o.ssr_only = !o.ssr_only,
        is_mode: true,
    },
    AbPassSpec {
        label: "FrzCSM",
        is_enabled: |o| !o.freeze_csm,
        toggle: |o| o.freeze_csm = !o.freeze_csm,
        is_mode: true,
    },
    AbPassSpec {
        label: "FrzEnv",
        is_enabled: |o| !o.freeze_env_probe,
        toggle: |o| o.freeze_env_probe = !o.freeze_env_probe,
        is_mode: true,
    },
];

impl DevMenuState {
    pub(crate) fn click_tab_render(
        &mut self,
        (lx, ly): (f32, f32),
        content: UiRect,
        snap: &HudSnapshot,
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
        if lay.boxes_check.contains(lx, ly) {
            self.world_boxes = !self.world_boxes;
            self.save_ini(vfs, options);
            self.set_status(if self.world_boxes {
                "3D-боксы физики машин: ВКЛ"
            } else {
                "3D-боксы физики машин: ВЫКЛ"
            });
            return;
        }
        if lay.cascades_check.contains(lx, ly) {
            self.world_shadow_frusta = !self.world_shadow_frusta;
            self.set_status(if self.world_shadow_frusta {
                "3D-каскады CSM: ВКЛ"
            } else {
                "3D-каскады CSM: ВЫКЛ"
            });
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

        // Right column: Pacing + A/B pass-bypass & freeze switches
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
            self.set_status("A/B байпасы и заморозки сброшены");
            return;
        }

        for (i, spec) in AB_PASS_SPECS.iter().enumerate() {
            if lay.ab_pills[i].contains(lx, ly) {
                (spec.toggle)(&mut self.render_overrides);
                actions.push(UiAction::SetDevRenderOverrides(self.render_overrides));
                let active_normal = (spec.is_enabled)(&self.render_overrides);
                let state_str = if spec.is_mode {
                    if active_normal { "ВЫКЛ" } else { "ВКЛ" }
                } else if active_normal {
                    "ВКЛ"
                } else {
                    "БАЙПАС"
                };
                self.set_status(format!("Рендер {}: {state_str}", spec.label));
                return;
            }
        }

        // Multi-select RenderDebugView pill strip (up to 4 simultaneous views)
        if lay.dbg_reset_btn.contains(lx, ly) {
            self.set_render_debug_mask(0);
            actions.push(UiAction::SetRenderDebugMask(0));
            self.set_status("Отладка рендера: Выкл");
            return;
        }
        for (i, &view) in RenderDebugView::ALL_ACTIVE.iter().enumerate() {
            if lay.dbg_pills[i].contains(lx, ly) {
                let bit = view.bit();
                if (self.render_debug_mask & bit) != 0 {
                    let next_mask = self.render_debug_mask & !bit;
                    self.set_render_debug_mask(next_mask);
                    actions.push(UiAction::SetRenderDebugMask(self.render_debug_mask));
                    self.set_status(format!("Буфер {} скрыт", view.label()));
                } else {
                    let (count, _, _) = render_debug_mask_tiles(self.render_debug_mask);
                    if count >= MAX_RENDER_DEBUG_TILES {
                        self.set_status("Максимум 4 плитки отладки одновременно");
                    } else {
                        let next_mask = self.render_debug_mask | bit;
                        self.set_render_debug_mask(next_mask);
                        actions.push(UiAction::SetRenderDebugMask(self.render_debug_mask));
                        self.set_status(format!(
                            "Отладка рендера: +{} ({}/4)",
                            view.label(),
                            count + 1
                        ));
                    }
                }
                return;
            }
        }

        // Clickable Light Inspector row selection (toggles 3D light volume wireframe)
        if lay.light_box.contains(lx, ly)
            && lx < lay.light_box.x + lay.light_box.w - 10.0
            && !snap.dev_light_inspector.is_empty()
        {
            let rel_y = ly - (lay.light_box.y + 4.0);
            if rel_y >= 0.0 {
                let row_idx = (rel_y / RenderTabLayout::LIGHT_ROW_H).floor() as usize;
                if row_idx < lay.light_vis_rows {
                    let max_scroll = snap
                        .dev_light_inspector
                        .len()
                        .saturating_sub(lay.light_vis_rows);
                    let start = self.light_scroll.min(max_scroll);
                    let abs_idx = start + row_idx;
                    if let Some(l) = snap.dev_light_inspector.get(abs_idx) {
                        if self.selected_light_slot == Some(l.slot) {
                            self.selected_light_slot = None;
                            self.set_status("Выбор источника света снят");
                        } else {
                            self.selected_light_slot = Some(l.slot);
                            self.set_status(format!(
                                "Выбран L#{} [{}] {} ({:.0}м)",
                                l.slot, l.kind, l.origin, l.dist_m
                            ));
                        }
                    }
                }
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
            &format!("HUD:{}", hud_mode.label()),
            hud_mode != crate::hud::ProfilerHudMode::Off,
            lay.profiler_hud_btn.contains(px, py),
        );
        dm_checkbox(
            dl,
            lay.wireframe_check,
            "Wireframe",
            options.wireframe,
            lay.wireframe_check.contains(px, py),
        );
        dm_checkbox(
            dl,
            lay.traffic_check,
            "3D-трафик",
            self.world_traffic,
            lay.traffic_check.contains(px, py),
        );
        dm_checkbox(
            dl,
            lay.lights_check,
            "3D-свет",
            self.world_lights,
            lay.lights_check.contains(px, py),
        );
        dm_checkbox(
            dl,
            lay.boxes_check,
            "3D-боксы",
            self.world_boxes,
            lay.boxes_check.contains(px, py),
        );
        dm_checkbox(
            dl,
            lay.cascades_check,
            "3D-каскады",
            self.world_shadow_frusta,
            lay.cascades_check.contains(px, py),
        );

        dm_button(
            dl,
            lay.clear_traffic_btn,
            "Сбросить ИИ рядом",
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
            &format!("MSAA:{}", msaa_label(self.msaa_samples)),
            false,
            lay.msaa_btn.contains(px, py),
        );
        dm_button(
            dl,
            lay.reload_pbr_btn,
            "Reload PBR",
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

        // Right column: pacing + 13 A/B pass-bypass & freeze switches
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
            format!("A/B + Фриз ({bypass_n}):")
        } else {
            "A/B проходы и фриз:".to_owned()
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
            let enabled = (spec.is_enabled)(&self.render_overrides);
            if spec.is_mode {
                dm_button(dl, r, spec.label, !enabled, r.contains(px, py));
            } else {
                dm_toggle_pill(dl, r, spec.label, enabled, r.contains(px, py));
            }
        }

        // Full-width Multi-View Debug Strip (up to 4 simultaneous views)
        let (dbg_count, _, _) = render_debug_mask_tiles(self.render_debug_mask);
        let dbg_title = if dbg_count == 0 {
            "Буферы рендера (1 = экран, 2..4 = плитки):".to_owned()
        } else {
            format!("Буферы рендера (активно {dbg_count}/4):")
        };
        dl.text_clipped(
            UiFontId::Mono8x16,
            content.x,
            lay.dbg_hdr_y,
            1.0,
            if dbg_count > 0 {
                UiColor::CYAN
            } else {
                UiColor::rgba(180, 215, 250, 255)
            },
            TextAlign::Left,
            (lay.dbg_reset_btn.x - content.x - 4.0).max(40.0),
            dbg_title,
        );
        dm_button(
            dl,
            lay.dbg_reset_btn,
            "Сброс",
            dbg_count > 0,
            lay.dbg_reset_btn.contains(px, py),
        );
        for (i, &view) in RenderDebugView::ALL_ACTIVE.iter().enumerate() {
            let r = lay.dbg_pills[i];
            let active = (self.render_debug_mask & view.bit()) != 0;
            dm_button(dl, r, view.label(), active, r.contains(px, py));
        }

        // Bottom: Combined Light + Cluster Overflow Header & Scrollable Clickable Light Inspector
        let (hdr_text, hdr_color) = if let Some(cs) = snap.dev_cluster_stats {
            let overflow_tag = if cs.overflow_clusters > 0 {
                format!(
                    " ПЕРЕП:{} (-{})!",
                    cs.overflow_clusters, cs.dropped_assignments
                )
            } else {
                String::new()
            };
            (
                format!(
                    "Свет:{} | Класт:{}/3072 Пик:{}/63{overflow_tag} [клик=3D]",
                    snap.active_lights_count, cs.active_clusters, cs.peak_lights_per_cluster
                ),
                if cs.overflow_clusters > 0 {
                    UiColor::RED
                } else {
                    UiColor::rgba(180, 215, 250, 255)
                },
            )
        } else {
            (
                format!(
                    "Свет: 3D={} | Активных: {} (в списке: {}) [клик=3D]",
                    snap.draw_calls_3d,
                    snap.active_lights_count,
                    snap.dev_light_inspector.len()
                ),
                UiColor::rgba(180, 215, 250, 255),
            )
        };
        dl.text_clipped(
            UiFontId::Mono8x16,
            content.x,
            lay.light_hdr_y,
            1.0,
            hdr_color,
            TextAlign::Left,
            content.w,
            hdr_text,
        );
        dl.panel(
            lay.light_box,
            UiColor::rgba(18, 21, 28, 240),
            UiColor::rgba(65, 74, 90, 230),
        );
        let pad_top = 4.0;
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
                let ry = lay.light_box.y + pad_top + vis as f32 * RenderTabLayout::LIGHT_ROW_H;
                let row_rect = UiRect::new(
                    lay.light_box.x + 2.0,
                    ry,
                    (lay.light_box.w - 12.0).max(40.0),
                    RenderTabLayout::LIGHT_ROW_H,
                );
                let is_sel = self.selected_light_slot == Some(l.slot);
                if is_sel {
                    dl.rect(row_rect, UiColor::rgba(44, 82, 128, 220));
                } else if row_rect.contains(px, py) {
                    dl.rect(row_rect, UiColor::rgba(34, 46, 66, 170));
                }
                let dist_str = if l.kind == "DIR" {
                    "  --".to_owned()
                } else {
                    format!("{:4.0}м", l.dist_m)
                };
                let hits_str = if l.cluster_hits > 0 {
                    format!(" кл:{}", l.cluster_hits)
                } else {
                    String::new()
                };
                let row = format!(
                    "L#{:<2} {:<4} {:<8} {:<8} {dist_str} R:{:<4.0} RGB({:.1},{:.1},{:.1}){hits_str}",
                    l.slot,
                    l.kind,
                    l.origin,
                    l.fate,
                    l.range,
                    l.diffuse_rgb[0],
                    l.diffuse_rgb[1],
                    l.diffuse_rgb[2],
                );
                let row_col = if l.dropped {
                    UiColor::rgba(255, 115, 95, 255)
                } else if is_sel {
                    UiColor::WHITE
                } else {
                    UiColor::rgba(225, 232, 244, 255)
                };
                dl.text_clipped(
                    UiFontId::Mono8x16,
                    lay.light_box.x + 7.0,
                    ry + 1.0,
                    1.0,
                    row_col,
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
