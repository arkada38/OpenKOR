use openkor_vfs::{MemoryVfs, Vfs};

use crate::controller::UiController;
use crate::draw_list::{LogicalCanvas, UiDrawCmd, UiDrawList, UiRect};
use crate::hud::{
    DevCatalogRow, DevClusterLightStats, DevLightInspectRow, DevProjectedLabel, DevProjectedLine,
    DevRenderOverrides, FramePhaseBreakdown, FrameProfileSnapshot, GpuTimelineSpan, HudSnapshot,
    MapTownMarker, PassProfileRow, PassTimingEntry, ProfileScopeSample, ProfileTrackId,
    ProfilerHudMode, ProfilerResourceStats,
};
use crate::input::{UiAction, UiKey, UiOptions};
use crate::openkor_settings::OPENKOR_INI_PATH;

use super::layout::{
    ALL_TABS, DM_MIN_H, DM_MIN_W, ProfilerTabLayout, RenderTabLayout, TeleportLayout,
    WindowChromeLayout,
};
use super::{DevBookmark, DevMenuState, DevMenuTab, RenderDebugView};

fn rects_overlap(a: UiRect, b: UiRect) -> bool {
    a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y
}

fn center(r: UiRect) -> (f32, f32) {
    (r.x + r.w * 0.5, r.y + r.h * 0.5)
}

fn sample_frame_profile(with_gpu: bool) -> FrameProfileSnapshot {
    FrameProfileSnapshot {
        frame_index: 42,
        frozen: false,
        gpu_timestamps_enabled: with_gpu,
        frame_total_ms: 13.3,
        fps_instant: 75.0,
        fps_avg: 74.2,
        avg_ms: 13.4,
        p95_ms: 15.1,
        low_1pct_fps: 61.5,
        max_ms: 18.7,
        cpu_active_ms: 3.4,
        gpu_wall_ms: with_gpu.then_some(11.8),
        gpu_sum_ms: with_gpu.then_some(23.6),
        gpu_overlap_ratio: with_gpu.then_some(2.0),
        phases: FramePhaseBreakdown {
            frame_total_ms: 13.3,
            sim_ms: 0.7,
            render_cpu_ms: 2.3,
            cull_compile_ms: 1.1,
            shadows_cpu_ms: 0.4,
            env_probe_cpu_ms: 0.1,
            mirrors_cpu_ms: 0.3,
            main_prepass_cpu_ms: 0.3,
            cab_cpu_ms: 0.1,
            ui_cpu_ms: 0.1,
            upload_encode_ms: 0.4,
            present_ms: 9.8,
            swap_acquire_ms: 8.6,
            pacer_wait_ms: 0.1,
        },
        history_frame_ms: vec![12.5, 13.0, 14.2, 16.9, 13.3, 12.8],
        history_gpu_ms: if with_gpu {
            vec![10.5, 11.1, 12.0, 14.5, 11.8, 10.9]
        } else {
            vec![0.0; 6]
        },
        scopes: vec![
            ProfileScopeSample {
                track: ProfileTrackId::Main,
                depth: 0,
                name: "Sim".to_owned(),
                start_us: 0.0,
                dur_us: 700.0,
            },
            ProfileScopeSample {
                track: ProfileTrackId::Worker(0),
                depth: 0,
                name: "CullWorker".to_owned(),
                start_us: 700.0,
                dur_us: 400.0,
            },
        ],
        passes: (0..12)
            .map(|i| PassProfileRow {
                label: format!("Pass{i}"),
                cpu_ms: 0.04,
                gpu_tail_ms: with_gpu.then_some(0.3 + i as f32 * 0.05),
                gpu_union_ms: with_gpu.then_some(0.8 + i as f32 * 0.1),
                gpu_sum_ms: with_gpu.then_some(1.2 + i as f32 * 0.15),
                sub_pass_count: if i % 2 == 0 { 2 } else { 1 },
            })
            .collect(),
        gpu_spans: if with_gpu {
            vec![
                GpuTimelineSpan {
                    label: "ShadowCSM".to_owned(),
                    start_us: 0.0,
                    dur_us: 1200.0,
                },
                GpuTimelineSpan {
                    label: "SceneHDR".to_owned(),
                    start_us: 1000.0,
                    dur_us: 3200.0,
                },
                GpuTimelineSpan {
                    label: "SSR".to_owned(),
                    start_us: 3500.0,
                    dur_us: 4800.0,
                },
            ]
        } else {
            Vec::new()
        },
        resources: ProfilerResourceStats {
            scene_passes: 1,
            msaa_color_discards: 1,
            depth_discards: 1,
            promoted_depth_clears: 0,
            msaa_seed_blits: 0,
            fused_composite_passes: 2,
            draw_calls_3d: 1255,
            instanced_draw_calls_3d: 84,
            instances_drawn_3d: 4200,
            flush_count: 2,
            active_textures: 410,
            active_static_buffers: 18,
            cached_scene_pipelines: 36,
            staged_vertex_bytes_frame: 320 * 1024,
            estimated_target_vram_bytes: 96 * 1024 * 1024,
            adapter_name: "Apple M3".to_owned(),
            backend_name: "Metal".to_owned(),
            hdr_dims: (1920, 1080),
            scene_dims: (1920, 1080),
            msaa_samples: 4,
        },
    }
}

#[test]
fn dev_menu_7_tabs_compact_labels_at_620x440_and_teleport_dispatch() {
    let vfs = MemoryVfs::new();
    let snap = HudSnapshot {
        map_towns: vec![MapTownMarker {
            index: 3,
            name: "Южный".to_owned(),
            x: 100.0,
            y: 200.0,
            flags: 0,
        }]
        .into(),
        player_pos: [12.5, 34.5, 5.0],
        ..HudSnapshot::default()
    };
    let mut dm = DevMenuState::default();
    let mut opts = UiOptions::default();
    dm.toggle();
    assert!(dm.open);
    assert!(!dm.sim_paused, "Opening dev_menu must not auto-pause sim");

    // Verify all 7 tab shortcuts `1..7`.
    for (ch, expected) in [
        ('1', DevMenuTab::Vehicles),
        ('2', DevMenuTab::Player),
        ('3', DevMenuTab::Environment),
        ('4', DevMenuTab::Teleport),
        ('5', DevMenuTab::Render),
        ('6', DevMenuTab::Profiler),
        ('7', DevMenuTab::Scenarios),
    ] {
        let _ = dm.handle_nav(Some(UiKey::Char(ch)), None, &snap, &mut opts);
        assert_eq!(dm.tab, expected);
    }

    // Verify compact 7-tab labels fit cleanly inside minimum 620x440 width without overflow.
    dm.win_w = DM_MIN_W;
    dm.win_h = DM_MIN_H;
    let chrome_min = WindowChromeLayout::compute(dm.clamped_window(640.0, 480.0));
    assert!(chrome_min.compact_tabs);
    for (i, &(_, tr)) in chrome_min.tabs.iter().enumerate() {
        let compact_w = (ALL_TABS[i].2.chars().count() as f32) * 8.0;
        assert!(
            compact_w <= tr.w,
            "compact tab '{}' ({compact_w}px) exceeds tab width {:.1}px at 620px",
            ALL_TABS[i].2,
            tr.w
        );
        for &(_, tr2) in &chrome_min.tabs[(i + 1)..] {
            assert!(!rects_overlap(tr, tr2));
        }
    }

    // Verify Teleport click through single-source layout.
    dm.tab = DevMenuTab::Teleport;
    let win = dm.clamped_window(1280.0, 720.0);
    let chrome = WindowChromeLayout::compute(win);
    let tlay = TeleportLayout::compute(chrome.content);
    let acts = dm.handle_click(
        tlay.town_list.x + 12.0,
        tlay.town_list.y + 10.0,
        1280.0,
        720.0,
        &snap,
        &mut opts,
        &vfs,
    );
    assert!(acts.contains(&UiAction::TeleportTown { town_index: 3 }));
}

#[test]
fn dev_menu_resize_grip_and_pointer_targeted_scroll_stay_aligned() {
    let vfs = MemoryVfs::new();
    let snap = HudSnapshot {
        dev_vehicles: (0..30)
            .map(|i| DevCatalogRow {
                index: i,
                grp: 0,
                category: 1,
                tech_name: format!("truck_{i}"),
                display_name: format!("Грузовик {i}"),
                skin_subs: vec![0],
            })
            .collect::<Vec<_>>()
            .into(),
        dev_trailers: (0..30)
            .map(|i| DevCatalogRow {
                index: i,
                grp: 0,
                category: 0,
                tech_name: format!("tr_{i}"),
                display_name: format!("Прицеп {i}"),
                skin_subs: vec![0],
            })
            .collect::<Vec<_>>()
            .into(),
        ..HudSnapshot::default()
    };
    let mut dm = DevMenuState {
        open: true,
        tab: DevMenuTab::Vehicles,
        win_x: 20.0,
        win_y: 20.0,
        win_w: 900.0,
        win_h: 600.0,
        ..DevMenuState::default()
    };
    let mut opts = UiOptions::default();

    // Verify dragging past screen edge and then resizing syncs clamped win_x/win_y without snapping.
    dm.win_x = 900.0; // beyond right edge for 800 px window on 1280 px canvas
    dm.win_y = 500.0;
    dm.win_w = 800.0;
    dm.win_h = 520.0;
    let clamped_before = dm.clamped_window(1280.0, 720.0);
    let grip_after_drag = WindowChromeLayout::compute(clamped_before).resize_grip;
    let (egx, egy) = center(grip_after_drag);
    let _ = dm.handle_click(egx, egy, 1280.0, 720.0, &snap, &mut opts, &vfs);
    assert!(dm.resizing_window);
    assert_eq!(dm.win_x, clamped_before.x);
    assert_eq!(dm.win_y, clamped_before.y);
    let _ = dm.handle_pointer_move(egx - 10.0, egy - 10.0, 1280.0, 720.0, &mut opts);
    assert!((dm.win_w - 790.0).abs() < 1.0, "win_w={}", dm.win_w);
    assert!((dm.win_h - 510.0).abs() < 1.0, "win_h={}", dm.win_h);
    dm.handle_pointer_release(&mut opts, &vfs);

    // Drag bottom-right resize grip down to minimum 620x440 (clamped cleanly).
    let chrome = WindowChromeLayout::compute(dm.clamped_window(1280.0, 720.0));
    let (gx, gy) = center(chrome.resize_grip);
    let _ = dm.handle_click(gx, gy, 1280.0, 720.0, &snap, &mut opts, &vfs);
    assert!(dm.resizing_window);
    let _ = dm.handle_pointer_move(gx - 500.0, gy - 500.0, 1280.0, 720.0, &mut opts);
    assert_eq!(dm.win_w, DM_MIN_W);
    assert_eq!(dm.win_h, DM_MIN_H);
    dm.handle_pointer_release(&mut opts, &vfs);
    assert!(!dm.resizing_window);

    // Pointer-targeted scroll over trailer list scrolls ONLY trailers, not vehicles.
    let chrome2 = WindowChromeLayout::compute(dm.clamped_window(1280.0, 720.0));
    let vlay = super::layout::VehiclesLayout::compute(chrome2.content);
    dm.pointer_pos = center(vlay.tr_list);
    dm.handle_wheel(-1.0, &snap, 1280.0, 720.0);
    assert_eq!(dm.veh_scroll, 0);
    assert!(dm.tr_scroll > 0);
}

#[test]
fn tab5_render_controls_non_overlapping_preserves_legacy_controls_and_ab_overrides() {
    let vfs = MemoryVfs::new();
    let snap = HudSnapshot {
        draw_calls_3d: 1200,
        lit_draw_calls_3d: 900,
        active_lights_count: 18,
        dev_light_inspector: (0..20)
            .map(|i| DevLightInspectRow {
                slot: i,
                kind: "PNT",
                origin: "Лампа",
                fate: "Кластер",
                dropped: false,
                diffuse_rgb: [1.0, 0.9, 0.8],
                range: 30.0,
                dist_m: 10.0 + i as f32 * 2.0,
                pos_or_dir: [i as f32 * 10.0, 0.0, 4.0],
                direction: [0.0, 1.0, 0.0],
                inner_cone_rad: 0.0,
                outer_cone_rad: 0.0,
                cluster_hits: 4,
            })
            .collect(),
        dev_cluster_stats: Some(DevClusterLightStats {
            active_clusters: 42,
            total_assignments: 96,
            peak_lights_per_cluster: 6,
            overflow_clusters: 0,
            dropped_assignments: 0,
        }),
        ..HudSnapshot::default()
    };

    for (w, h) in [(620.0, 440.0), (760.0, 540.0), (900.0, 600.0)] {
        let dm = DevMenuState {
            open: true,
            tab: DevMenuTab::Render,
            win_w: w,
            win_h: h,
            ..DevMenuState::default()
        };
        let win = dm.clamped_window(1280.0, 720.0);
        let chrome = WindowChromeLayout::compute(win);
        let lay = RenderTabLayout::compute(chrome.content);

        let mut all_rects = vec![
            lay.profiler_hud_btn,
            lay.wireframe_check,
            lay.traffic_check,
            lay.lights_check,
            lay.boxes_check,
            lay.cascades_check,
            lay.clear_traffic_btn,
            lay.cam_cab_btn,
            lay.msaa_btn,
            lay.reload_pbr_btn,
            lay.auto_cab_check,
            lay.vsync_check,
            lay.interp_check,
            lay.fps_cap_btn,
            lay.ab_reset_btn,
            lay.dbg_reset_btn,
            lay.light_box,
        ];
        all_rects.extend_from_slice(&lay.ab_pills);
        all_rects.extend_from_slice(&lay.dbg_pills);

        for (i, &ra) in all_rects.iter().enumerate() {
            assert!(
                ra.x >= chrome.content.x - 0.5
                    && ra.y >= chrome.content.y - 0.5
                    && ra.x + ra.w <= chrome.content.x + chrome.content.w + 0.5
                    && ra.y + ra.h <= chrome.content.y + chrome.content.h + 0.5,
                "rect #{i} ({ra:?}) out of bounds at {w}x{h} (content={:?})",
                chrome.content
            );
            for (j, &rb) in all_rects.iter().enumerate().skip(i + 1) {
                assert!(
                    !rects_overlap(ra, rb),
                    "Tab 5 rects #{i} ({ra:?}) and #{j} ({rb:?}) overlap at {w}x{h}"
                );
            }
        }
    }

    // Verify clicking preserved controls + A/B pass-bypass pills + Reset + unload behavior.
    let mut ctrl = UiController::new(false, "test");
    ctrl.options.supported_msaa_mask = 0b101; // 1x and 4x only
    ctrl.dev_menu.open = true;
    ctrl.dev_menu.tab = DevMenuTab::Render;
    let win = ctrl.dev_menu.clamped_window(1280.0, 720.0);
    let lay = RenderTabLayout::compute(WindowChromeLayout::compute(win).content);

    // 1. MSAA cycles 1 -> 4 -> 1 skipping unsupported 2x
    let (mx, my) = center(lay.msaa_btn);
    let a1 = ctrl
        .dev_menu
        .handle_click(mx, my, 1280.0, 720.0, &snap, &mut ctrl.options, &vfs);
    assert_eq!(a1, vec![UiAction::SetMsaaSamples(4)]);
    let a2 = ctrl
        .dev_menu
        .handle_click(mx, my, 1280.0, 720.0, &snap, &mut ctrl.options, &vfs);
    assert_eq!(a2, vec![UiAction::SetMsaaSamples(1)]);

    // 2. Preserved controls emit exact actions (`ClearTraffic`, `CycleCabinCamera`, `Reload`, `AutoCab`)
    let (cx, cy) = center(lay.clear_traffic_btn);
    assert_eq!(
        ctrl.dev_menu
            .handle_click(cx, cy, 1280.0, 720.0, &snap, &mut ctrl.options, &vfs),
        vec![UiAction::DevClearNearbyTraffic]
    );
    let (bx, by) = center(lay.cam_cab_btn);
    assert_eq!(
        ctrl.dev_menu
            .handle_click(bx, by, 1280.0, 720.0, &snap, &mut ctrl.options, &vfs),
        vec![UiAction::CycleCabinCamera]
    );
    let (rx, ry) = center(lay.reload_pbr_btn);
    assert_eq!(
        ctrl.dev_menu
            .handle_click(rx, ry, 1280.0, 720.0, &snap, &mut ctrl.options, &vfs),
        vec![UiAction::DevReloadMaterials]
    );
    let (ax, ay) = center(lay.auto_cab_check);
    assert_eq!(
        ctrl.dev_menu
            .handle_click(ax, ay, 1280.0, 720.0, &snap, &mut ctrl.options, &vfs),
        vec![UiAction::SetDevCabinAutoReload(true)]
    );

    // 3. Multi-select RenderDebugView pills toggle up to 4 simultaneous views + Reset,
    //    and legacy `RenderDebugView::next()` cycles all 11 states cleanly.
    let mut cyc = RenderDebugView::Off;
    for exp in RenderDebugView::ALL_ACTIVE
        .into_iter()
        .chain(std::iter::once(RenderDebugView::Off))
    {
        cyc = cyc.next();
        assert_eq!(cyc, exp);
    }

    let mut expected_mask = 0u32;
    for idx in [0usize, 4, 6, 9] {
        let view = RenderDebugView::ALL_ACTIVE[idx];
        expected_mask |= view.bit();
        let (dx, dy) = center(lay.dbg_pills[idx]);
        let a = ctrl
            .dev_menu
            .handle_click(dx, dy, 1280.0, 720.0, &snap, &mut ctrl.options, &vfs);
        assert_eq!(a, vec![UiAction::SetRenderDebugMask(expected_mask)]);
    }
    // 5th pill click is capped at 4 active tiles (no action emitted).
    let (d5x, d5y) = center(lay.dbg_pills[1]);
    let a5 = ctrl
        .dev_menu
        .handle_click(d5x, d5y, 1280.0, 720.0, &snap, &mut ctrl.options, &vfs);
    assert!(a5.is_empty());
    assert_eq!(ctrl.dev_menu.render_debug_mask, expected_mask);

    // Clicking reset clears mask back to 0.
    let (drx, dry) = center(lay.dbg_reset_btn);
    assert_eq!(
        ctrl.dev_menu
            .handle_click(drx, dry, 1280.0, 720.0, &snap, &mut ctrl.options, &vfs),
        vec![UiAction::SetRenderDebugMask(0)]
    );
    assert_eq!(ctrl.dev_menu.render_debug_mask, 0);

    // 4. A/B pass-bypass + freeze + SSR-only toggles (CSM=0, GTAO=5, SSR=6, Cab3D=9,
    //    SSRonly=10, FrzCSM=11, FrzEnv=12) emit DevRenderOverrides without touching INIs.
    let vfs_clean = MemoryVfs::new();
    for idx in [0usize, 5, 6, 9, 10, 11, 12] {
        let (px, py) = center(lay.ab_pills[idx]);
        let acts =
            ctrl.dev_menu
                .handle_click(px, py, 1280.0, 720.0, &snap, &mut ctrl.options, &vfs_clean);
        assert_eq!(
            acts,
            vec![UiAction::SetDevRenderOverrides(
                ctrl.dev_menu.render_overrides
            )]
        );
    }
    assert_eq!(ctrl.dev_menu.render_overrides.active_count(), 7);
    assert!(ctrl.dev_menu.render_overrides.disable_shadow_csm);
    assert!(ctrl.dev_menu.render_overrides.disable_gtao);
    assert!(ctrl.dev_menu.render_overrides.disable_ssr);
    assert!(ctrl.dev_menu.render_overrides.disable_cab_3d);
    assert!(ctrl.dev_menu.render_overrides.ssr_only);
    assert!(ctrl.dev_menu.render_overrides.freeze_csm);
    assert!(ctrl.dev_menu.render_overrides.freeze_env_probe);
    assert!(vfs_clean.stat(OPENKOR_INI_PATH).is_err());
    assert!(vfs_clean.stat("dev_menu.ini").is_err());

    // 5. `world_boxes` persists to `dev_menu.ini` `[DEBUG]`; `world_shadow_frusta` stays transient.
    let (box_x, box_y) = center(lay.boxes_check);
    ctrl.dev_menu.handle_click(
        box_x,
        box_y,
        1280.0,
        720.0,
        &snap,
        &mut ctrl.options,
        &vfs_clean,
    );
    assert!(ctrl.dev_menu.world_boxes);
    let ini_txt = String::from_utf8(vfs_clean.read("dev_menu.ini").expect("dev_menu.ini")).unwrap();
    assert!(ini_txt.contains("world_boxes=1"));
    let mut reloaded = DevMenuState::default();
    reloaded.load_ini(&vfs_clean, &mut ctrl.options.clone());
    assert!(reloaded.world_boxes);

    let (cas_x, cas_y) = center(lay.cascades_check);
    ctrl.dev_menu.handle_click(
        cas_x,
        cas_y,
        1280.0,
        720.0,
        &snap,
        &mut ctrl.options,
        &vfs_clean,
    );
    assert!(ctrl.dev_menu.world_shadow_frusta);

    // 6. Clickable Light Inspector row toggles `selected_light_slot`.
    let row0_x = lay.light_box.x + 20.0;
    let row0_y = lay.light_box.y + 10.0;
    ctrl.dev_menu.handle_click(
        row0_x,
        row0_y,
        1280.0,
        720.0,
        &snap,
        &mut ctrl.options,
        &vfs_clean,
    );
    assert_eq!(ctrl.dev_menu.selected_light_slot, Some(0));
    ctrl.dev_menu.handle_click(
        row0_x,
        row0_y,
        1280.0,
        720.0,
        &snap,
        &mut ctrl.options,
        &vfs_clean,
    );
    assert_eq!(ctrl.dev_menu.selected_light_slot, None);

    // 7. Persistent overlays emit tile dividers/legends, `dev_box_labels`, and `dev_world_lines`
    //    even while `dev_menu.open == false` and `world_traffic == false`.
    let mut snap_ov = snap.clone();
    snap_ov.world_loaded = true;
    snap_ov.dev_world_lines.push(DevProjectedLine {
        x0: 10.0,
        y0: 20.0,
        x1: 110.0,
        y1: 120.0,
        color: crate::UiColor::GREEN,
    });
    snap_ov.dev_box_labels.push(DevProjectedLabel {
        x: 200.0,
        y: 150.0,
        line1: "off 0.12m".to_owned(),
        line2: String::new(),
        color: crate::UiColor::WHITE,
        dot_only: false,
    });
    ctrl.dev_menu.open = false;
    ctrl.dev_menu.world_traffic = false;
    ctrl.dev_menu.world_boxes = true;
    ctrl.dev_menu.set_render_debug_mask(
        RenderDebugView::Normals.bit() | RenderDebugView::Overexposure.bit(),
    );
    let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
    ctrl.dev_menu.draw(&mut dl, &snap_ov, &ctrl.options);
    let line_count = dl
        .commands
        .iter()
        .filter(|c| matches!(c, UiDrawCmd::Line { .. }))
        .count();
    assert!(
        line_count >= 2,
        "expected >= 2 lines (wireframe + 2-tile divider), got {line_count}"
    );
    let has_overexposure_lbl = dl
        .commands
        .iter()
        .any(|c| matches!(c, UiDrawCmd::Text { text, .. } if text.contains("Пересвет")));
    let has_box_lbl = dl
        .commands
        .iter()
        .any(|c| matches!(c, UiDrawCmd::Text { text, .. } if text.contains("off 0.12m")));
    assert!(has_overexposure_lbl, "expected Пересвет tile badge");
    assert!(
        has_box_lbl,
        "expected dev_box_labels rendered without world_traffic"
    );
    ctrl.dev_menu.open = true;

    // Reset button restores all flags to enabled.
    let (rsx, rsy) = center(lay.ab_reset_btn);
    let res_acts = ctrl.dev_menu.handle_click(
        rsx,
        rsy,
        1280.0,
        720.0,
        &snap,
        &mut ctrl.options,
        &vfs_clean,
    );
    assert_eq!(
        res_acts,
        vec![UiAction::SetDevRenderOverrides(
            DevRenderOverrides::default()
        )]
    );
    assert!(!ctrl.dev_menu.render_overrides.any_active());

    // World unload clears transient overrides, mask, frusta, selection & auto_cab.
    ctrl.dev_menu.render_overrides.disable_ssr = true;
    ctrl.dev_menu.render_overrides.freeze_csm = true;
    ctrl.dev_menu.cabin_auto_reload = true;
    ctrl.dev_menu.world_shadow_frusta = true;
    ctrl.dev_menu.selected_light_slot = Some(2);
    ctrl.dev_menu
        .set_render_debug_mask(RenderDebugView::Normals.bit());
    ctrl.dev_menu.on_world_unloaded();
    assert!(!ctrl.dev_menu.render_overrides.any_active());
    assert!(!ctrl.dev_menu.cabin_auto_reload);
    assert!(!ctrl.dev_menu.world_shadow_frusta);
    assert_eq!(ctrl.dev_menu.selected_light_slot, None);
    assert_eq!(ctrl.dev_menu.render_debug_mask, 0);

    // Light Inspector scrolls via wheel.
    ctrl.dev_menu.pointer_pos = center(lay.light_box);
    ctrl.dev_menu.handle_wheel(-1.0, &snap, 1280.0, 720.0);
    assert!(ctrl.dev_menu.light_scroll > 0);
}

#[test]
fn tab6_profiler_renders_with_and_without_gpu_timestamps_and_dispatches_actions() {
    let vfs = MemoryVfs::new();
    let mut opts = UiOptions::default();

    for with_gpu in [true, false] {
        let snap = HudSnapshot {
            world_loaded: true,
            fps: 75.0,
            pass_timings: vec![PassTimingEntry {
                label: "SceneHDR".to_owned(),
                cpu_ms: 0.05,
                gpu_ms: with_gpu.then_some(2.4),
            }],
            frame_profile: Some(sample_frame_profile(with_gpu)),
            ..HudSnapshot::default()
        };
        for (w, h) in [(620.0, 440.0), (900.0, 600.0)] {
            let dm = DevMenuState {
                open: true,
                tab: DevMenuTab::Profiler,
                win_w: w,
                win_h: h,
                ..DevMenuState::default()
            };
            let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
            dm.draw(&mut dl, &snap, &opts);
            let saw_gpu_na = dl.commands.iter().any(|c| {
                matches!(c, UiDrawCmd::Text { text, .. } if text.contains("GPU: N/A") || text.contains("GPU:N/A"))
            });
            assert_eq!(saw_gpu_na, !with_gpu);
        }
    }

    // Verify Freeze, Reset, Export Trace, HUD cycle, and pass table scroll.
    let snap = HudSnapshot {
        world_loaded: true,
        frame_profile: Some(sample_frame_profile(true)),
        ..HudSnapshot::default()
    };
    let mut dm = DevMenuState {
        open: true,
        tab: DevMenuTab::Profiler,
        ..DevMenuState::default()
    };
    let lay = ProfilerTabLayout::compute(
        WindowChromeLayout::compute(dm.clamped_window(1280.0, 720.0)).content,
    );
    let (fx, fy) = center(lay.freeze_btn);
    assert_eq!(
        dm.handle_click(fx, fy, 1280.0, 720.0, &snap, &mut opts, &vfs),
        vec![UiAction::SetDevProfilerFrozen(true)]
    );
    let (rx, ry) = center(lay.reset_btn);
    assert_eq!(
        dm.handle_click(rx, ry, 1280.0, 720.0, &snap, &mut opts, &vfs),
        vec![UiAction::DevResetProfilerStats]
    );
    let (ex, ey) = center(lay.export_btn);
    assert_eq!(
        dm.handle_click(ex, ey, 1280.0, 720.0, &snap, &mut opts, &vfs),
        vec![UiAction::DevExportProfileTrace]
    );

    // Cycle ProfilerHudMode through all 4 modes.
    let (hx, hy) = center(lay.hud_mode_btn);
    for expected in [
        ProfilerHudMode::Compact,
        ProfilerHudMode::Graph,
        ProfilerHudMode::Detailed,
        ProfilerHudMode::Off,
    ] {
        let _ = dm.handle_click(hx, hy, 1280.0, 720.0, &snap, &mut opts, &vfs);
        assert_eq!(dm.effective_profiler_hud(), expected);
    }

    // Wheel scroll advances pass_scroll when more passes exist than visible rows.
    dm.win_w = DM_MIN_W;
    dm.win_h = DM_MIN_H;
    dm.handle_wheel(-1.0, &snap, 1280.0, 720.0);
    assert!(dm.pass_scroll > 0);
}

#[test]
fn profiler_bottleneck_classifier_distinguishes_vsync_gpu_cpu_balanced_and_no_gpu() {
    use super::tabs::profiler::classify_bottleneck;

    // 1. Hardware VSync-capped frame (using explicit swap_acquire_ms and fallback present_ms) -> VSync / Cap.
    let mut vsync_prof = sample_frame_profile(true);
    vsync_prof.frame_total_ms = 16.7;
    vsync_prof.cpu_active_ms = 3.0;
    vsync_prof.gpu_wall_ms = Some(4.0);
    vsync_prof.phases.present_ms = 13.0;
    vsync_prof.phases.swap_acquire_ms = 12.2;
    vsync_prof.phases.upload_encode_ms = 0.3;
    vsync_prof.phases.pacer_wait_ms = 0.0;
    assert_eq!(classify_bottleneck(&vsync_prof, true).0, "VSync / Cap");
    // Same timings with VSync OFF should classify GPU-bound rather than VSync / Cap.
    assert_eq!(classify_bottleneck(&vsync_prof, false).0, "GPU-bound");
    // Fallback when swap_acquire_ms == 0.0 (offscreen) or tiny nonzero (DX12/Vulkan drivers
    // where VSync blocks in `queue.present()` rather than `acquire_surface_frame()`).
    vsync_prof.phases.swap_acquire_ms = 0.0;
    assert_eq!(classify_bottleneck(&vsync_prof, true).0, "VSync / Cap");
    vsync_prof.phases.swap_acquire_ms = 0.02;
    assert_eq!(classify_bottleneck(&vsync_prof, true).0, "VSync / Cap");

    // 2. Uncapped GPU-bound frame.
    let gpu_prof = sample_frame_profile(true);
    assert_eq!(classify_bottleneck(&gpu_prof, false).0, "GPU-bound");

    // 3. CPU-bound frame.
    let mut cpu_prof = sample_frame_profile(true);
    cpu_prof.cpu_active_ms = 11.0;
    cpu_prof.gpu_wall_ms = Some(4.0);
    assert_eq!(classify_bottleneck(&cpu_prof, false).0, "CPU-bound");

    // 4. Balanced frame.
    let mut bal_prof = sample_frame_profile(true);
    bal_prof.cpu_active_ms = 8.0;
    bal_prof.gpu_wall_ms = Some(8.5);
    assert_eq!(classify_bottleneck(&bal_prof, false).0, "Balanced");

    // 5. No GPU timestamps available -> CPU only (never mislabeled VSync / Cap even with high present_ms).
    let no_gpu_prof = sample_frame_profile(false);
    assert_eq!(classify_bottleneck(&no_gpu_prof, true).0, "CPU only");
}

#[test]
fn profiler_hud_ini_precedence_legacy_migration_and_frontend_visibility() {
    let vfs = MemoryVfs::new();
    let mut opts = UiOptions::default();

    // 1. Legacy dev_menu.ini with only `mini_hud=1` migrates to Compact.
    vfs.write_atomic("dev_menu.ini", b"[DEBUG]\r\nmini_hud=1\r\n")
        .unwrap();
    let mut dm = DevMenuState::default();
    dm.load_ini(&vfs, &mut opts);
    assert_eq!(dm.effective_profiler_hud(), ProfilerHudMode::Compact);
    assert!(dm.mini_hud);

    // 2. Explicit `profiler_hud=2` followed by `mini_hud=1` preserves Graph regardless of key order.
    vfs.write_atomic(
        "dev_menu.ini",
        b"[DEBUG]\r\nprofiler_hud=2\r\nmini_hud=1\r\n",
    )
    .unwrap();
    let mut dm2 = DevMenuState::default();
    dm2.load_ini(&vfs, &mut opts);
    assert_eq!(dm2.effective_profiler_hud(), ProfilerHudMode::Graph);

    // 3. Round-trip save_ini writes strictly [DEBUG] + [BOOKMARKS] (never user pacing keys).
    dm2.set_profiler_hud(ProfilerHudMode::Detailed);
    dm2.bookmarks.push(DevBookmark {
        name: "Тест".to_owned(),
        pos: [1.0, 2.0, 3.0],
    });
    dm2.save_ini(&vfs, &opts);
    let raw = String::from_utf8(vfs.read("dev_menu.ini").unwrap()).unwrap();
    assert!(raw.contains("profiler_hud=3"));
    assert!(raw.contains("mini_hud=1"));
    assert!(!raw.contains("vsync="));
    assert!(!raw.contains("max_fps="));

    // 4. Detachable Profiler HUD renders on front-end screens even when F11 is closed.
    let mut ctrl = UiController::new(false, "test");
    ctrl.dev_menu.open = false;
    ctrl.dev_menu.set_profiler_hud(ProfilerHudMode::Graph);
    let snap = HudSnapshot {
        world_loaded: false,
        frame_profile: Some(sample_frame_profile(true)),
        ..HudSnapshot::default()
    };
    let dl = ctrl.build_draw_list(1280, 720, &snap);
    assert!(
        dl.commands.iter().any(
            |c| matches!(c, UiDrawCmd::Text { text, .. } if text.contains("OpenKOR Front-End"))
        ),
        "Detachable Profiler HUD overlay must render on front-end screens when F11 is closed"
    );
}
