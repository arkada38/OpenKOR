//! Persistent background overlays rendered independently of the main `F11` window:
//! - Multi-mode detachable Profiler HUD overlay (`Off`, `Compact`, `Graph`, `Detailed`)
//! - 3D AI Traffic projected labels
//! - 3D World Light projected labels
//! - Active Scenario Runner banner

use crate::draw_list::{TextAlign, UiColor, UiDrawList, UiFontId, UiRect};
use crate::hud::{HudSnapshot, ProfilerHudMode};

use super::DevMenuState;
use super::widgets::dm_frametime_graph;

impl DevMenuState {
    /// Draws persistent background overlays (Profiler HUD, 3D AI Traffic labels, 3D Light
    /// labels, Scenario Runner banner) even when the main `dev_menu` window is closed.
    pub fn draw_persistent_overlays(&self, dl: &mut UiDrawList, snap: &HudSnapshot) {
        let (cw, _ch) = dl.canvas.size();
        if self.world_traffic {
            for lbl in &snap.dev_traffic_labels {
                let w =
                    (lbl.line1.chars().count().max(lbl.line2.chars().count()) as f32) * 8.0 + 10.0;
                let r = UiRect::new(lbl.x - w * 0.5, lbl.y - 34.0, w, 34.0);
                dl.panel(r, UiColor::rgba(14, 18, 24, 190), lbl.color);
                dl.text(
                    UiFontId::Mono8x16,
                    r.x + 4.0,
                    r.y + 1.0,
                    1.0,
                    lbl.color,
                    TextAlign::Left,
                    &lbl.line1,
                );
                dl.text(
                    UiFontId::Mono8x16,
                    r.x + 4.0,
                    r.y + 17.0,
                    1.0,
                    UiColor::rgba(220, 228, 240, 255),
                    TextAlign::Left,
                    &lbl.line2,
                );
            }
        }
        if self.world_lights {
            for lbl in &snap.dev_light_labels {
                dl.rect(
                    UiRect::new(lbl.x - 3.0, lbl.y - 3.0, 6.0, 6.0),
                    UiColor::RETAIL_YELLOW,
                );
                if !lbl.dot_only {
                    dl.text(
                        UiFontId::Mono8x16,
                        lbl.x + 6.0,
                        lbl.y - 8.0,
                        1.0,
                        UiColor::RETAIL_YELLOW,
                        TextAlign::Left,
                        &lbl.line1,
                    );
                }
            }
        }

        let hud_mode = self.effective_profiler_hud();
        if hud_mode != ProfilerHudMode::Off {
            self.draw_profiler_hud_overlay(dl, snap, hud_mode);
        }

        if let Some(scn) = &snap.dev_scenario_banner
            && scn.running
        {
            let r = UiRect::new((cw - 472.0).max(12.0), 12.0, 460.0, 44.0);
            dl.panel(
                r,
                UiColor::rgba(16, 22, 32, 220),
                UiColor::rgba(90, 170, 245, 235),
            );
            dl.text(
                UiFontId::Mono8x16,
                r.x + 8.0,
                r.y + 4.0,
                1.0,
                UiColor::rgba(130, 235, 165, 255),
                TextAlign::Left,
                format!(
                    "СЦЕНАРИЙ [{} / {}]  (F11 — управление)",
                    scn.current_step, scn.total_steps
                ),
            );
            dl.text(
                UiFontId::Mono8x16,
                r.x + 8.0,
                r.y + 22.0,
                1.0,
                UiColor::rgba(230, 238, 248, 255),
                TextAlign::Left,
                &scn.status_line,
            );
        }
    }

    fn draw_profiler_hud_overlay(
        &self,
        dl: &mut UiDrawList,
        snap: &HudSnapshot,
        mode: ProfilerHudMode,
    ) {
        let (cw, ch) = dl.canvas.size();
        let prof = snap.frame_profile.as_ref();
        let box_w: f32 = match mode {
            ProfilerHudMode::Compact => 454.0_f32,
            ProfilerHudMode::Graph => 464.0_f32,
            ProfilerHudMode::Detailed => 480.0_f32,
            ProfilerHudMode::Off => return,
        }
        .min((cw - 24.0).max(260.0));

        let top_passes_count = if mode == ProfilerHudMode::Detailed {
            prof.map_or(0, |p| p.passes.len().min(5))
        } else {
            0
        };
        let box_h: f32 = match mode {
            ProfilerHudMode::Compact => 58.0_f32,
            ProfilerHudMode::Graph => 122.0_f32,
            ProfilerHudMode::Detailed => 144.0_f32 + top_passes_count as f32 * 16.0,
            ProfilerHudMode::Off => return,
        }
        .min((ch - 24.0).max(58.0));

        let r = UiRect::new(12.0, 12.0, box_w, box_h);
        dl.panel(
            r,
            UiColor::rgba(12, 16, 22, 212),
            UiColor::rgba(75, 128, 185, 220),
        );

        let mode_tag = if self.sim_paused {
            " [ПАУЗА]"
        } else if snap.free_cam_active {
            " [FREECAM]"
        } else if prof.is_some_and(|p| p.frozen) {
            " [FREEZE]"
        } else {
            ""
        };
        let fps = prof.map_or(
            snap.fps,
            |p| {
                if p.fps_avg > 0.1 { p.fps_avg } else { snap.fps }
            },
        );
        let l1 = if snap.world_loaded {
            format!(
                "FPS:{:4.0} | {:3.0} км/ч | {}{mode_tag}",
                fps, snap.speed_kmh, snap.current_module_room
            )
        } else {
            format!("FPS:{:4.0} | OpenKOR Front-End{mode_tag}", fps)
        };
        let l2 = if let Some(p) = prof {
            let gpu_str = match p.gpu_wall_ms {
                Some(g) => format!("{g:.1}ms"),
                None => "N/A".to_owned(),
            };
            format!(
                "Frame:{:.1}ms (P95:{:.1} 1%L:{:.0}) CPU:{:.1} GPU:{gpu_str}",
                p.frame_total_ms, p.p95_ms, p.low_1pct_fps, p.cpu_active_ms
            )
        } else {
            let hh = (snap.hour.rem_euclid(24.0)) as i32;
            let mm = ((snap.hour.fract().abs()) * 60.0) as i32;
            format!(
                "XYZ:({:.0},{:.0},{:.0}) | {:02}:{:02} | Осад:{:3.0}% (W{})",
                snap.player_pos[0],
                snap.player_pos[1],
                snap.player_pos[2],
                hh,
                mm,
                snap.weather_intensity_pct,
                snap.weather_zone + 1
            )
        };
        let l3 = if let Some(p) = prof {
            let vram_mb = (p.resources.estimated_target_vram_bytes as f64) / (1024.0 * 1024.0);
            format!(
                "Draws:{} (inst:{}) | Lights:{} | VRAM:{:.0}MB",
                p.resources.draw_calls_3d.max(snap.draw_calls_3d),
                p.resources.instanced_draw_calls_3d,
                snap.active_lights_count,
                vram_mb
            )
        } else {
            format!(
                "3D Draws: {} (lit:{}) | Lights: {}",
                snap.draw_calls_3d, snap.lit_draw_calls_3d, snap.active_lights_count
            )
        };

        let text_w = (r.w - 12.0).max(60.0);
        dl.text_clipped(
            UiFontId::Mono8x16,
            r.x + 6.0,
            r.y + 4.0,
            1.0,
            UiColor::rgba(235, 244, 255, 255),
            TextAlign::Left,
            text_w,
            l1,
        );
        dl.text_clipped(
            UiFontId::Mono8x16,
            r.x + 6.0,
            r.y + 21.0,
            1.0,
            UiColor::rgba(185, 224, 248, 255),
            TextAlign::Left,
            text_w,
            l2,
        );
        dl.text_clipped(
            UiFontId::Mono8x16,
            r.x + 6.0,
            r.y + 38.0,
            1.0,
            UiColor::rgba(165, 200, 230, 255),
            TextAlign::Left,
            text_w,
            l3,
        );

        if mode == ProfilerHudMode::Compact {
            return;
        }

        let graph_r = UiRect::new(r.x + 6.0, r.y + 58.0, (r.w - 12.0).max(40.0), 58.0);
        if let Some(p) = prof {
            dm_frametime_graph(dl, graph_r, &p.history_frame_ms, &p.history_gpu_ms);
        } else {
            dm_frametime_graph(dl, graph_r, &[], &[]);
        }

        if mode == ProfilerHudMode::Detailed
            && let Some(p) = prof
        {
            let ph = &p.phases;
            let phase_line = format!(
                "Sim:{:.1} Cull:{:.1} Shd:{:.1} Mir:{:.1} Cab:{:.1} Enc:{:.1} Prs:{:.1}",
                ph.sim_ms,
                ph.cull_compile_ms,
                ph.shadows_cpu_ms,
                ph.mirrors_cpu_ms,
                ph.cab_cpu_ms,
                ph.upload_encode_ms,
                ph.present_ms
            );
            dl.text_clipped(
                UiFontId::Mono8x16,
                r.x + 6.0,
                graph_r.y + graph_r.h + 4.0,
                1.0,
                UiColor::rgba(220, 232, 245, 255),
                TextAlign::Left,
                text_w,
                phase_line,
            );

            // Top heaviest passes sorted by incremental GPU tail (falling back to union, then CPU).
            let mut ranked: Vec<usize> = (0..p.passes.len()).collect();
            ranked.sort_by(|&a, &b| {
                let va = p.passes[a]
                    .gpu_tail_ms
                    .or(p.passes[a].gpu_union_ms)
                    .unwrap_or(p.passes[a].cpu_ms);
                let vb = p.passes[b]
                    .gpu_tail_ms
                    .or(p.passes[b].gpu_union_ms)
                    .unwrap_or(p.passes[b].cpu_ms);
                vb.total_cmp(&va)
            });
            let row_y0 = graph_r.y + graph_r.h + 22.0;
            for (slot, &idx) in ranked.iter().take(top_passes_count).enumerate() {
                let pass = &p.passes[idx];
                let row_str = match (pass.gpu_tail_ms, pass.gpu_union_ms) {
                    (Some(gt), Some(gu)) => format!(
                        "{:<12} CPU {:4.2} | Tail {:5.2}ms (Span {:4.2})",
                        pass.label, pass.cpu_ms, gt, gu
                    ),
                    (None, Some(gu)) => format!(
                        "{:<12} CPU {:5.2}ms | GPU {:5.2}ms",
                        pass.label, pass.cpu_ms, gu
                    ),
                    _ => format!("{:<12} CPU {:5.2}ms | GPU   --", pass.label, pass.cpu_ms),
                };
                dl.text_clipped(
                    UiFontId::Mono8x16,
                    r.x + 6.0,
                    row_y0 + slot as f32 * 16.0,
                    1.0,
                    UiColor::rgba(198, 236, 214, 255),
                    TextAlign::Left,
                    text_w,
                    row_str,
                );
            }
        }
    }
}
