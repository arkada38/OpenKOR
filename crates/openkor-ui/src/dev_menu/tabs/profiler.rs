use openkor_vfs::Vfs;

use crate::draw_list::{TextAlign, UiColor, UiDrawList, UiFontId, UiRect};
use crate::hud::{FrameProfileSnapshot, HudSnapshot, PassProfileRow, ProfilerHudMode};
use crate::input::{UiAction, UiOptions};

use crate::dev_menu::DevMenuState;
use crate::dev_menu::layout::ProfilerTabLayout;
use crate::dev_menu::widgets::{
    dm_button, dm_frametime_graph, dm_gpu_timeline_lane, dm_scrollbar, dm_stacked_bar,
    gpu_pass_color,
};

pub(crate) fn classify_bottleneck(
    prof: &FrameProfileSnapshot,
    vsync_enabled: bool,
) -> (&'static str, UiColor) {
    if prof.phases.pacer_wait_ms > 2.5 && prof.phases.pacer_wait_ms >= prof.cpu_active_ms {
        return ("VSync / Cap", UiColor::rgba(95, 165, 235, 245));
    }
    if vsync_enabled && let Some(gpu) = prof.gpu_wall_ms {
        let present_wait = prof
            .phases
            .swap_acquire_ms
            .max((prof.phases.present_ms - prof.phases.upload_encode_ms).max(0.0));
        if present_wait > 2.5 && prof.cpu_active_ms.max(gpu) < prof.frame_total_ms * 0.75 {
            return ("VSync / Cap", UiColor::rgba(95, 165, 235, 245));
        }
    }
    if let Some(gpu) = prof.gpu_wall_ms {
        let cpu = prof.cpu_active_ms;
        if gpu > cpu * 1.25 && gpu > 2.0 {
            ("GPU-bound", UiColor::rgba(235, 155, 65, 245))
        } else if cpu > gpu * 1.25 && cpu > 2.0 {
            ("CPU-bound", UiColor::rgba(230, 95, 95, 245))
        } else {
            ("Balanced", UiColor::rgba(85, 205, 130, 245))
        }
    } else if prof.cpu_active_ms > 12.0 {
        ("CPU heavy", UiColor::rgba(230, 95, 95, 245))
    } else {
        ("CPU only", UiColor::rgba(130, 185, 225, 245))
    }
}

impl DevMenuState {
    pub(crate) fn click_tab_profiler(
        &mut self,
        (lx, ly): (f32, f32),
        content: UiRect,
        options: &UiOptions,
        vfs: &dyn Vfs,
        actions: &mut Vec<UiAction>,
    ) {
        let lay = ProfilerTabLayout::compute(content);

        if lay.freeze_btn.contains(lx, ly) {
            self.profiler_frozen = !self.profiler_frozen;
            actions.push(UiAction::SetDevProfilerFrozen(self.profiler_frozen));
            self.set_status(if self.profiler_frozen {
                "Профайлер заморожен (Freeze Frame)"
            } else {
                "Профайлер возобновлён (Live)"
            });
            return;
        }
        if lay.reset_btn.contains(lx, ly) {
            self.profiler_frozen = false;
            self.pass_scroll = 0;
            actions.push(UiAction::DevResetProfilerStats);
            self.set_status("Статистика профайлера сброшена");
            return;
        }
        if lay.export_btn.contains(lx, ly) {
            actions.push(UiAction::DevExportProfileTrace);
            self.set_status("Экспорт Chrome Trace JSON...");
            return;
        }
        if lay.hud_mode_btn.contains(lx, ly) {
            let next = self.effective_profiler_hud().next();
            self.set_profiler_hud(next);
            self.save_ini(vfs, options);
            self.set_status(format!("Оверлей профайлера: {}", next.label()));
        }
    }

    pub(crate) fn draw_tab_profiler(
        &self,
        dl: &mut UiDrawList,
        content: UiRect,
        snap: &HudSnapshot,
        vsync_enabled: bool,
    ) {
        let lay = ProfilerTabLayout::compute(content);
        let (px, py) = self.pointer_pos;
        let prof = snap.frame_profile.as_ref();
        let is_frozen = prof.map_or(self.profiler_frozen, |p| p.frozen);
        let hud_mode = self.effective_profiler_hud();

        // Top toolbar
        dm_button(
            dl,
            lay.freeze_btn,
            if is_frozen { "Resume" } else { "Freeze" },
            is_frozen,
            lay.freeze_btn.contains(px, py),
        );
        dm_button(
            dl,
            lay.reset_btn,
            "Сброс",
            false,
            lay.reset_btn.contains(px, py),
        );
        dm_button(
            dl,
            lay.export_btn,
            "Экспорт Trace",
            false,
            lay.export_btn.contains(px, py),
        );
        dm_button(
            dl,
            lay.hud_mode_btn,
            &format!("HUD: {}", hud_mode.label()),
            hud_mode != ProfilerHudMode::Off,
            lay.hud_mode_btn.contains(px, py),
        );

        let (badge_lbl, badge_col) = match prof {
            Some(p) => classify_bottleneck(p, vsync_enabled),
            None => ("Ожидание...", UiColor::rgba(120, 138, 162, 230)),
        };
        dl.panel(lay.badge_rect, UiColor::rgba(22, 28, 38, 240), badge_col);
        dl.text_clipped(
            UiFontId::Mono8x16,
            lay.badge_rect.x + lay.badge_rect.w * 0.5,
            lay.badge_rect.y + 4.0,
            1.0,
            badge_col,
            TextAlign::Center,
            (lay.badge_rect.w - 8.0).max(16.0),
            badge_lbl,
        );

        // Stats summary line
        let stats_line = if let Some(p) = prof {
            let gpu_part = match (p.gpu_wall_ms, p.gpu_overlap_ratio) {
                (Some(w), Some(ov)) => format!("GPU:{w:.2}ms(ov {ov:.1}x)"),
                (Some(w), None) => format!("GPU:{w:.2}ms"),
                (None, _) => "GPU:N/A".to_owned(),
            };
            let headline_fps = if p.fps_avg > 0.1 {
                p.fps_avg
            } else {
                p.fps_instant
            };
            format!(
                "FPS:{:.0} | {:.1}ms (Avg:{:.1} P95:{:.1} 1%L:{:.0} Max:{:.1}) | CPU:{:.1}ms {gpu_part}",
                headline_fps,
                p.frame_total_ms,
                p.avg_ms,
                p.p95_ms,
                p.low_1pct_fps,
                p.max_ms,
                p.cpu_active_ms,
            )
        } else {
            format!(
                "FPS:{:.0} | Ожидание данных FrameProfiler (Draws:{})",
                snap.fps, snap.draw_calls_3d
            )
        };
        dl.text_clipped(
            UiFontId::Mono8x16,
            content.x,
            lay.stats_y,
            1.0,
            UiColor::rgba(220, 238, 255, 255),
            TextAlign::Left,
            content.w,
            stats_line,
        );

        // Left: Frametime history graph
        if let Some(p) = prof {
            dm_frametime_graph(dl, lay.graph_box, &p.history_frame_ms, &p.history_gpu_ms);
        } else {
            dm_frametime_graph(dl, lay.graph_box, &[], &[]);
        }

        // Right: CPU Phase breakdown stacked bar + legend
        dl.panel(
            lay.phase_box,
            UiColor::rgba(14, 17, 24, 240),
            UiColor::rgba(62, 74, 94, 230),
        );
        let ph_pad = 6.0;
        let ph_w = (lay.phase_box.w - ph_pad * 2.0).max(40.0);
        if let Some(p) = prof {
            let ph = &p.phases;
            let bar_r = UiRect::new(lay.phase_box.x + ph_pad, lay.phase_box.y + 6.0, ph_w, 14.0);
            let segs = [
                ("Sim", ph.sim_ms, UiColor::rgba(80, 185, 240, 235)),
                ("Render", ph.render_cpu_ms, UiColor::rgba(95, 210, 130, 235)),
                ("Enc", ph.upload_encode_ms, UiColor::rgba(240, 185, 65, 235)),
                ("Pres", ph.present_ms, UiColor::rgba(225, 110, 95, 235)),
                ("Wait", ph.pacer_wait_ms, UiColor::rgba(120, 130, 150, 210)),
            ];
            dm_stacked_bar(dl, bar_r, &segs);

            let y_base = bar_r.y + 18.0;
            let l1 = format!(
                "Sim:{:.2} Ren:{:.2} Enc:{:.2}",
                ph.sim_ms, ph.render_cpu_ms, ph.upload_encode_ms
            );
            let l2 = format!(
                "Pres:{:.1} Acq:{:.1} Wt:{:.1} UI:{:.1}",
                ph.present_ms, ph.swap_acquire_ms, ph.pacer_wait_ms, ph.ui_cpu_ms
            );
            dl.text_clipped(
                UiFontId::Mono8x16,
                lay.phase_box.x + ph_pad,
                y_base,
                1.0,
                UiColor::rgba(215, 232, 248, 255),
                TextAlign::Left,
                ph_w,
                l1,
            );
            if lay.phase_box.h >= 58.0 {
                dl.text_clipped(
                    UiFontId::Mono8x16,
                    lay.phase_box.x + ph_pad,
                    y_base + 17.0,
                    1.0,
                    UiColor::rgba(185, 208, 230, 255),
                    TextAlign::Left,
                    ph_w,
                    l2,
                );
            }
            if lay.phase_box.h >= 78.0 {
                let l3 = format!(
                    "Shd:{:.1} Env:{:.1} Mir:{:.1} Cab:{:.1}",
                    ph.shadows_cpu_ms, ph.env_probe_cpu_ms, ph.mirrors_cpu_ms, ph.cab_cpu_ms
                );
                dl.text_clipped(
                    UiFontId::Mono8x16,
                    lay.phase_box.x + ph_pad,
                    y_base + 34.0,
                    1.0,
                    UiColor::rgba(165, 215, 195, 255),
                    TextAlign::Left,
                    ph_w,
                    l3,
                );
            }
            if lay.phase_box.h >= 96.0 {
                let l4 = format!(
                    "Cull:{:.1} Main:{:.1} (tracks:{})",
                    ph.cull_compile_ms,
                    ph.main_prepass_cpu_ms,
                    count_distinct_tracks(p)
                );
                dl.text_clipped(
                    UiFontId::Mono8x16,
                    lay.phase_box.x + ph_pad,
                    y_base + 51.0,
                    1.0,
                    UiColor::rgba(155, 178, 205, 255),
                    TextAlign::Left,
                    ph_w,
                    l4,
                );
            }
        } else {
            dl.text_clipped(
                UiFontId::Mono8x16,
                lay.phase_box.x + ph_pad,
                lay.phase_box.y + 8.0,
                1.0,
                UiColor::rgba(150, 165, 185, 255),
                TextAlign::Left,
                ph_w,
                "CPU-фазы: ожидание кадра",
            );
        }

        // GPU Timeline header + lane
        let timeline_hdr = match prof {
            Some(p) if p.gpu_wall_ms.is_some() => format!(
                "GPU Timeline: wall {:.2} ms | sum {:.2} ms | overlap {:.2}x ({} spans)",
                p.gpu_wall_ms.unwrap_or(0.0),
                p.gpu_sum_ms.unwrap_or(0.0),
                p.gpu_overlap_ratio.unwrap_or(1.0),
                p.gpu_spans.len()
            ),
            Some(p) if !p.gpu_timestamps_enabled => {
                "GPU Timeline: GPU: N/A (TIMESTAMP_QUERY недоступен на адаптере)".to_owned()
            }
            _ => "GPU Timeline: ожидание GPU-таймстемпов...".to_owned(),
        };
        dl.text_clipped(
            UiFontId::Mono8x16,
            content.x,
            lay.timeline_hdr_y,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            content.w,
            timeline_hdr,
        );
        if let Some(p) = prof {
            dm_gpu_timeline_lane(dl, lay.timeline_lane, p.gpu_wall_ms, &p.gpu_spans);
        } else {
            dm_gpu_timeline_lane(dl, lay.timeline_lane, None, &[]);
        }

        // Bottom left: Scrollable Pass Table
        let fallback_rows: Vec<PassProfileRow>;
        let pass_rows: &[PassProfileRow] = if let Some(p) = prof
            && !p.passes.is_empty()
        {
            &p.passes
        } else {
            fallback_rows = snap
                .pass_timings
                .iter()
                .map(|pt| PassProfileRow {
                    label: pt.label.clone(),
                    cpu_ms: pt.cpu_ms,
                    gpu_tail_ms: pt.gpu_ms,
                    gpu_union_ms: pt.gpu_ms,
                    gpu_sum_ms: pt.gpu_ms,
                    sub_pass_count: 1,
                })
                .collect();
            &fallback_rows
        };

        dl.text_clipped(
            UiFontId::Mono8x16,
            lay.pass_box.x,
            lay.pass_hdr_y,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            lay.pass_box.w,
            format!("Проходы ({}) [колесо — скролл]:", pass_rows.len()),
        );
        dl.panel(
            lay.pass_box,
            UiColor::rgba(16, 19, 26, 240),
            UiColor::rgba(65, 74, 90, 230),
        );

        let col_hdr_y = lay.pass_box.y + 4.0;
        dl.text_clipped(
            UiFontId::Mono8x16,
            lay.pass_box.x + 14.0,
            col_hdr_y,
            1.0,
            UiColor::rgba(150, 178, 210, 255),
            TextAlign::Left,
            lay.pass_box.w - 22.0,
            "Проход         CPU  Tail  Span   Raw/N",
        );

        let rows_y0 = lay.pass_box.y + 22.0;
        if pass_rows.is_empty() {
            dl.text_clipped(
                UiFontId::Mono8x16,
                lay.pass_box.x + 8.0,
                rows_y0,
                1.0,
                UiColor::rgba(155, 168, 185, 255),
                TextAlign::Left,
                lay.pass_box.w - 16.0,
                "(Нет замеров проходов)",
            );
        } else {
            let max_scroll = pass_rows.len().saturating_sub(lay.pass_vis_rows);
            let start = self.pass_scroll.min(max_scroll);
            for (vis, row) in pass_rows
                .iter()
                .skip(start)
                .take(lay.pass_vis_rows)
                .enumerate()
            {
                let ry = rows_y0 + vis as f32 * ProfilerTabLayout::PASS_ROW_H;
                dl.rect(
                    UiRect::new(lay.pass_box.x + 5.0, ry + 3.0, 5.0, 10.0),
                    gpu_pass_color(&row.label),
                );
                let tail_str = match row.gpu_tail_ms {
                    Some(gt) => format!("{gt:5.2}"),
                    None => "   --".to_owned(),
                };
                let span_str = match row.gpu_union_ms {
                    Some(gu) => format!("{gu:5.2}"),
                    None => "   --".to_owned(),
                };
                let raw_str = match row.gpu_sum_ms {
                    Some(gs) if row.sub_pass_count > 1 => {
                        format!("{:>7}", format!("{gs:.1}/{}", row.sub_pass_count))
                    }
                    _ => "     --".to_owned(),
                };
                let line = format!(
                    "{:<12} {:5.2} {tail_str} {span_str} {raw_str}",
                    row.label, row.cpu_ms
                );
                dl.text_clipped(
                    UiFontId::Mono8x16,
                    lay.pass_box.x + 14.0,
                    ry,
                    1.0,
                    UiColor::rgba(218, 240, 226, 255),
                    TextAlign::Left,
                    lay.pass_box.w - 24.0,
                    line,
                );
            }
            dm_scrollbar(dl, lay.pass_box, start, lay.pass_vis_rows, pass_rows.len());
        }

        // Bottom right: Resources & TBDR telemetry panel
        dl.text_clipped(
            UiFontId::Mono8x16,
            lay.res_box.x,
            lay.res_hdr_y,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            lay.res_box.w,
            "Ресурсы / TBDR / VRAM:",
        );
        dl.panel(
            lay.res_box,
            UiColor::rgba(16, 19, 26, 240),
            UiColor::rgba(65, 74, 90, 230),
        );
        let rx = lay.res_box.x + 7.0;
        let rw = (lay.res_box.w - 14.0).max(40.0);
        let ry0 = lay.res_box.y + 5.0;
        let max_lines = ((lay.res_box.h - 10.0) / 17.0).floor().max(1.0) as usize;
        if let Some(p) = prof {
            let res = &p.resources;
            let vram_mb = (res.estimated_target_vram_bytes as f64) / (1024.0 * 1024.0);
            let staged_kb = (res.staged_vertex_bytes_frame as f64) / 1024.0;
            let lines = [
                format!(
                    "{} ({})",
                    if res.backend_name.is_empty() {
                        "GPU"
                    } else {
                        &res.backend_name
                    },
                    res.adapter_name
                ),
                format!(
                    "HDR:{}x{} Out:{}x{} {}x",
                    res.hdr_dims.0,
                    res.hdr_dims.1,
                    res.scene_dims.0,
                    res.scene_dims.1,
                    res.msaa_samples.max(1)
                ),
                format!(
                    "Draws:{} Inst:{} ({})",
                    res.draw_calls_3d, res.instanced_draw_calls_3d, res.instances_drawn_3d
                ),
                format!(
                    "Flush:{} SceneP:{} Fused:{}",
                    res.flush_count, res.scene_passes, res.fused_composite_passes
                ),
                format!(
                    "Disc(C/D):{}/{} Seed:{}",
                    res.msaa_color_discards, res.depth_discards, res.msaa_seed_blits
                ),
                format!(
                    "Tex:{} Slab:{} PSO:{}",
                    res.active_textures, res.active_static_buffers, res.cached_scene_pipelines
                ),
                format!("Staging: {:.1} KB/кадр", staged_kb),
                format!("Targets VRAM: {:.1} MB", vram_mb),
            ];
            for (i, line) in lines.iter().take(max_lines).enumerate() {
                dl.text_clipped(
                    UiFontId::Mono8x16,
                    rx,
                    ry0 + i as f32 * 17.0,
                    1.0,
                    if i == 0 {
                        UiColor::rgba(160, 215, 255, 255)
                    } else {
                        UiColor::rgba(220, 228, 240, 255)
                    },
                    TextAlign::Left,
                    rw,
                    line,
                );
            }
        } else {
            dl.text_clipped(
                UiFontId::Mono8x16,
                rx,
                ry0,
                1.0,
                UiColor::rgba(155, 168, 185, 255),
                TextAlign::Left,
                rw,
                "(Ожидание телеметрии)",
            );
        }
    }
}

fn count_distinct_tracks(prof: &FrameProfileSnapshot) -> usize {
    let mut tracks = Vec::new();
    for s in &prof.scopes {
        if !tracks.contains(&s.track) {
            tracks.push(s.track);
        }
    }
    tracks.len().max(1)
}
