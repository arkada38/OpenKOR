use super::*;
use crate::draw_list::{LogicalCanvas, UiDrawCmd};
use openkor_formats::cp1251::encode_cp1251;

fn has_image(dl: &UiDrawList, needle: &str) -> bool {
    dl.commands.iter().any(
        |c| matches!(c, UiDrawCmd::Image { image, .. } if image.name.eq_ignore_ascii_case(needle)),
    )
}

#[test]
fn pause_and_wrecked_strips_center_1600x50_and_tiny_viewport_map_stays_positive() {
    let mess = MessTable::empty_with_defaults();
    let snap_paused = HudSnapshot {
        world_loaded: true,
        paused: true,
        ..HudSnapshot::default()
    };
    let mut dl_p = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
    draw_hud(
        &mut dl_p,
        &snap_paused,
        &HudState::new_default(),
        &mess,
        true,
        false,
        TouchDriveState::default(),
    );
    // At 1280x720 (`scale = 1.0`), 1600x50 pause strip centers at `x = -160, y = 335`
    let pause_ok = dl_p.commands.iter().any(|c| {
        matches!(
            c,
            UiDrawCmd::Image { image, rect, .. }
                if image.name == "m16\\pause.msk"
                    && (rect.x + 160.0).abs() < 1.0
                    && (rect.y - 335.0).abs() < 1.0
        )
    });
    assert!(
        pause_ok,
        "1600x50 pause.msk must center at (-160, 335) on 1280x720"
    );

    // Flipped/wrecked vehicles must NOT display the mafia radio line `mess[73]` on `MessTop.txr`.
    let snap_wrecked = HudSnapshot {
        world_loaded: true,
        wrecked: true,
        ..HudSnapshot::default()
    };
    let mut dl_w = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
    draw_hud(
        &mut dl_w,
        &snap_wrecked,
        &HudState::new_default(),
        &mess,
        true,
        false,
        TouchDriveState::default(),
    );
    assert!(
        !dl_w.commands.iter().any(|c| matches!(
            c,
            UiDrawCmd::Image { image, .. } if image.name == "m_16\\messtop.txr"
        )),
        "flipped/wrecked state must not draw non-retail MessTop.txr prompt"
    );

    // Retail level-9 screen notice draws 1600x50 `MessTop.txr` unstretched at bottom edge.
    let snap_notice = HudSnapshot {
        world_loaded: true,
        active_screen_notice: Some("Поздравляем, вы 1-й по счету в гонке".to_owned()),
        ..HudSnapshot::default()
    };
    let mut dl_n = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
    draw_hud(
        &mut dl_n,
        &snap_notice,
        &HudState::new_default(),
        &mess,
        true,
        false,
        TouchDriveState::default(),
    );
    let messtop_ok = dl_n.commands.iter().any(|c| {
        matches!(
            c,
            UiDrawCmd::Image { image, rect, .. }
                if image.name == "m_16\\messtop.txr"
                    && (rect.w - 1600.0).abs() < 1.0
                    && (rect.h - 50.0).abs() < 1.0
                    && (rect.y - 670.0).abs() < 1.0
        )
    });
    assert!(
        messtop_ok,
        "1600x50 MessTop.txr must sit unstretched at bottom edge"
    );

    // Tiny 64x64 viewport must keep road coordinates non-inverted (y1 < y0 since world_y is negated)
    let snap_tiny = HudSnapshot {
        world_loaded: true,
        map_bounds: [-100.0, -100.0, 100.0, 100.0],
        map_roads: vec![MapRoadSegment {
            x0: -50.0,
            y0: -50.0,
            x1: 50.0,
            y1: 50.0,
        }]
        .into(),
        ..HudSnapshot::default()
    };
    let mut hud_tiny = HudState::new_default();
    hud_tiny.map_mode = MapMode::Full;
    let mut dl_t = UiDrawList::new(LogicalCanvas::full_viewport(64, 64), false);
    draw_hud(
        &mut dl_t,
        &snap_tiny,
        &hud_tiny,
        &mess,
        true,
        false,
        TouchDriveState::default(),
    );
    let road_ok = dl_t.commands.iter().any(|c| {
        matches!(
            c,
            UiDrawCmd::Line { x0, y0, x1, y1, color, .. }
                if *color == UiColor::MAP_ROAD_GREEN && x1 > x0 && y1 < y0
        )
    });
    assert!(road_ok, "tiny viewport must not invert map scale");
}

#[test]
fn heli_dash_emits_cropped_tablo_icon_fon_and_pager() {
    let mess = MessTable::parse_bytes(b"\"0\"\n\"1\"\n\"2\"\n");
    let snap = HudSnapshot {
        world_loaded: true,
        speed_mps: 25.0,
        rpm_20968: 25.0,
        gear: 3,
        auto_gearbox: true,
        fuel_norm: 0.75,
        wear_norm: 0.1,
        turn_signal: 1,
        pager: RadioPagerState {
            current_text: "Test radio".to_owned(),
            scroll_chars: 6,
            visible: true,
        },
        ..HudSnapshot::default()
    };
    let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(1920, 1080), false);
    draw_hud(
        &mut dl,
        &snap,
        &HudState::new_default(),
        &mess,
        true,
        false,
        TouchDriveState::default(),
    );
    assert!(has_image(&dl, "m16\\tablo.txr"));
    assert!(has_image(&dl, "m16\\pager_p.msk"));
    assert!(has_image(&dl, "m16\\pager_a.msk"));
    // Verify tablo.txr always uses exact [479, 0, 1024, 50] crop
    let tablo_cropped = dl.commands.iter().any(|c| {
        matches!(
            c,
            UiDrawCmd::Image {
                image,
                src_rect: Some(sr),
                ..
            } if image.name == "m16\\tablo.txr"
                && (sr.x - 479.0).abs() < 0.01
                && (sr.w - 1024.0).abs() < 0.01
        )
    });
    assert!(
        tablo_cropped,
        "tablo.txr must be cropped to [479, 0, 1024, 50]"
    );

    // Regression DEV-006: gear >= 10 (`snap.gear == 11`) emits two-digit `"10"` on MatrixFon.
    let mut raw_mess = Vec::new();
    for i in 0..93 {
        if i == 91 {
            raw_mess.extend_from_slice(b"\"AKPP %c\"\n");
        } else {
            raw_mess.extend_from_slice(b"\"\"\n");
        }
    }
    let gear_mess = MessTable::parse_bytes(&raw_mess);
    let gear10_snap = HudSnapshot { gear: 11, ..snap };
    let mut dl_g10 = UiDrawList::new(LogicalCanvas::full_viewport(1920, 1080), false);
    draw_hud(
        &mut dl_g10,
        &gear10_snap,
        &HudState::new_default(),
        &gear_mess,
        true,
        false,
        TouchDriveState::default(),
    );
    let has_gear_10 = dl_g10.commands.iter().any(|c| {
        matches!(
            c,
            UiDrawCmd::TextBytes {
                font: UiFontId::MatrixFon,
                bytes,
                ..
            } if bytes == b"AKPP 10"
        )
    });
    assert!(
        has_gear_10,
        "DEV-006: gear 11 must render two-digit '10' in top HUD bar"
    );
}

#[test]
fn f3_hud_lights_switches_between_truck_and_car_sprites() {
    let mess = MessTable::empty_with_defaults();
    let mut truck_snap = HudSnapshot {
        world_loaded: true,
        driver_name: "Driver".to_owned(),
        vehicle_name: "ZIL".to_owned(),
        player_value: 5000.0,
        player_cargo_value: 2000.0,
        player_profit: 1000.0,
        player_photo_idx: 4,
        lights: HudLightsData {
            is_passenger_car: false,
            ramp_16060: 0.4,
            ramp_16216: 0.3,
            flags_15508: 3 | 12 | 48,
            i15504: 1,
            i15512: 1,
            sum_abs9: 4,
            has_input: true,
            ai_lights: [1; 19],
            ..HudLightsData::default()
        },
        ..HudSnapshot::default()
    };
    let mut hud = HudState::new_default();
    hud.toggle_f3();
    let mut dl_truck = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
    draw_hud(
        &mut dl_truck,
        &truck_snap,
        &hud,
        &mess,
        true,
        false,
        TouchDriveState::default(),
    );
    assert!(has_image(&dl_truck, "m_16\\backf3.txr"));
    assert!(has_image(&dl_truck, "m_16\\upgradet.txr"));
    assert!(has_image(&dl_truck, "m_16\\up_shassis_0.msk"));
    assert!(has_image(&dl_truck, "m_16\\up_hlights_0.msk"));
    assert!(has_image(&dl_truck, "m_16\\up_transmiss_0.msk"));
    assert!(has_image(&dl_truck, "m16\\escphoto05.txr"));

    truck_snap.lights.is_passenger_car = true;
    let mut dl_car = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
    draw_hud(
        &mut dl_car,
        &truck_snap,
        &hud,
        &mess,
        true,
        false,
        TouchDriveState::default(),
    );
    assert!(has_image(&dl_car, "m_16\\upgradec.txr"));
    assert!(has_image(&dl_car, "m_16\\up_shassisc_0.msk"));
    assert!(has_image(&dl_car, "m_16\\up_hlightsc_0.msk"));
    assert!(has_image(&dl_car, "m_16\\up_transmissc_0.msk"));
}

#[test]
fn map_cycles_off_full_minimap_and_emits_retail_icons() {
    let mut hud = HudState::new_default();
    assert_eq!(hud.map_mode, MapMode::Off);
    hud.cycle_map();
    assert_eq!(hud.map_mode, MapMode::Full);
    hud.cycle_map();
    assert_eq!(hud.map_mode, MapMode::Minimap);
    hud.cycle_map();
    assert_eq!(hud.map_mode, MapMode::Off);

    let mess = MessTable::empty_with_defaults();
    let snap = HudSnapshot {
        world_loaded: true,
        map_bounds: [-4000.0, -4000.0, 4000.0, 4000.0],
        map_roads: vec![MapRoadSegment {
            x0: -1000.0,
            y0: -1000.0,
            x1: 1000.0,
            y1: 1000.0,
        }]
        .into(),
        map_towns: vec![MapTownMarker {
            index: 0,
            name: "Южный".to_owned(),
            x: 0.0,
            y: 0.0,
            flags: 0,
        }]
        .into(),
        map_presents: vec![
            MapPresentMarker {
                x: 20.0,
                y: 30.0,
                kind: MapPresentKind::Trailer,
            },
            MapPresentMarker {
                x: 40.0,
                y: 50.0,
                kind: MapPresentKind::Box,
            },
            MapPresentMarker {
                x: 60.0,
                y: 70.0,
                kind: MapPresentKind::Tank,
            },
        ],
        map_obstacles: vec![MapObstacle { x: 100.0, y: 100.0 }],
        map_service_nodes: vec![MapServiceNode {
            x: 50.0,
            y: 50.0,
            kind: MapServiceKind::Parking,
        }]
        .into(),
        player_pos: [0.0, 0.0, 0.0],
        player_forward: [0.0, 1.0, 0.0],
        ..HudSnapshot::default()
    };
    hud.map_mode = MapMode::Full;
    let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(1920, 1080), false);
    draw_hud(
        &mut dl,
        &snap,
        &hud,
        &mess,
        true,
        false,
        TouchDriveState::default(),
    );
    assert!(has_image(&dl, "m_16\\i_trailer.msk"));
    assert!(has_image(&dl, "m_16\\i_box.msk"));
    assert!(has_image(&dl, "m_16\\i_tank.msk"));
    assert!(has_image(&dl, "m_16\\i_city0.msk"));
    assert!(has_image(&dl, "m_16\\i_debris.msk"));
    assert!(has_image(&dl, "m_16\\i_race.msk"));
    assert!(has_image(&dl, "m_16\\i_park.msk"));
    assert!(has_image(&dl, "m_16\\i_tr_my00_0.msk"));
    // Stage 4d-5 A2: player & traffic map icons use centered anchoring directly on projected road coords.
    let player_cmd = dl.commands.iter().find(|c| {
        matches!(c, UiDrawCmd::Image { image, .. } if image.name.eq_ignore_ascii_case("m_16\\i_tr_my00_0.msk"))
    });
    assert!(
        matches!(player_cmd, Some(UiDrawCmd::Image { centered: true, .. })),
        "player map icon must be center-anchored so it stays on road axis at any resolution"
    );
    let has_green_road = dl
        .commands
        .iter()
        .any(|c| matches!(c, UiDrawCmd::Line { color, .. } if *color == UiColor::MAP_ROAD_GREEN));
    assert!(has_green_road);
}

#[test]
fn copter_panel_draws_full_height_above_hud_and_mess16_fine_card_aligns_numbers() {
    let mess = MessTable::empty_with_defaults();
    let hud = HudState::default();

    // 1. Empty WarehouseUnload (`has_order_for_town: false`) must NOT draw `BackOrder.txr`.
    let snap_empty_unload = HudSnapshot {
        world_loaded: true,
        context_panel: Some(ContextPanelSnapshot::WarehouseUnload {
            town_sort_key: 1,
            has_order_for_town: false,
        }),
        ..HudSnapshot::default()
    };
    let mut dl_empty = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
    draw_hud(
        &mut dl_empty,
        &snap_empty_unload,
        &hud,
        &mess,
        true,
        false,
        TouchDriveState::default(),
    );
    assert!(
        !has_image(&dl_empty, "m_16\\backorder.txr"),
        "empty unload bay must not display BackOrder.txr"
    );

    // 2. Active WarehouseOrder draws AFTER `tablo.txr` (full height, no top scissor),
    //    and `m16\mess16.msk` uses 220px width + card-local Y (`abs_y - 50`).
    let snap = HudSnapshot {
        world_loaded: true,
        context_panel: Some(ContextPanelSnapshot::WarehouseOrder {
            town_sort_key: 1,
            bay: 3,
            cargo_name: "Аналепсин".into(),
            illegal_name: None,
            destination: "Приозерск".into(),
            reward: 5679,
            duration_secs: 837,
            weight_tons: 6.39,
            volume_m3: 45.67,
            fragility_pct: 6,
        }),
        active_notice_card: Some(NoticeCardSnapshot::EventBanner {
            event_id: 16,
            value: 750,
            message: String::new(),
            fine_limit: 60,
            fine_speed: 111,
        }),
        ..HudSnapshot::default()
    };
    let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
    draw_hud(
        &mut dl,
        &snap,
        &hud,
        &mess,
        true,
        false,
        TouchDriveState::default(),
    );
    let tablo_idx = dl
        .commands
        .iter()
        .position(|c| matches!(c, UiDrawCmd::Image { image, .. } if image.name.eq_ignore_ascii_case("m16\\tablo.txr")))
        .expect("tablo.txr");
    let order_idx = dl
        .commands
        .iter()
        .position(|c| matches!(c, UiDrawCmd::Image { image, .. } if image.name.eq_ignore_ascii_case("m_16\\backorder.txr")))
        .expect("backorder.txr");
    assert!(
        order_idx > tablo_idx,
        "CopterPanel BackOrder.txr must render on top of top bar"
    );

    let s = 720.0 / 768.0;
    let bar_h = top_dash_bar_layout(1280.0, 720.0).1;
    let fine_texts: Vec<(&str, f32, f32)> = dl
        .commands
        .iter()
        .filter_map(|c| match c {
            UiDrawCmd::Text { text, x, y, .. }
                if matches!(text.as_str(), "60" | "111" | "$750") =>
            {
                Some((text.as_str(), *x, *y))
            }
            _ => None,
        })
        .collect();
    assert!(fine_texts.iter().any(|&(t, x, y)| t == "60"
        && (x - (1280.0 - 220.0 * s + 137.0 * s)).abs() < 0.05
        && (y - (bar_h + 92.0 * s)).abs() < 0.05));
    assert!(
        fine_texts
            .iter()
            .any(|&(t, _, y)| t == "111" && (y - (bar_h + 108.0 * s)).abs() < 0.05)
    );
    assert!(fine_texts.iter().any(|&(t, x, y)| t == "$750"
        && (x - (1280.0 - 110.0 * s)).abs() < 0.05
        && (y - (bar_h + 211.0 * s)).abs() < 0.05));
}

#[test]
fn f3_peek_draws_without_pausing_and_screen_notice_overrides_passive_prompt() {
    let mut hud = HudState::new_default();
    let mess = MessTable::empty_with_defaults();
    hud.trigger_f3_peek();
    assert_eq!(hud.f3_peek_timer_ms, RETAIL_F3_PEEK_MS);
    assert!(
        !hud.any_side_panel_open(),
        "timed F3 peek must NOT report as a pausing side panel"
    );

    let snap = HudSnapshot {
        world_loaded: true,
        active_screen_notice: Some("Поздравляем, вы 2-й по счету в гонке".to_owned()),
        context_panel: Some(ContextPanelSnapshot::WarehouseOrder {
            town_sort_key: 1,
            bay: 1,
            cargo_name: "Конструктор".into(),
            illegal_name: None,
            destination: "Ключи".into(),
            reward: 5000,
            duration_secs: 600,
            weight_tons: 5.0,
            volume_m3: 20.0,
            fragility_pct: 5,
        }),
        ..HudSnapshot::default()
    };
    let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
    draw_hud(
        &mut dl,
        &snap,
        &hud,
        &mess,
        true,
        false,
        TouchDriveState::default(),
    );
    assert!(
        dl.commands.iter().any(|c| matches!(
            c,
            UiDrawCmd::Image { image, .. } if image.name.eq_ignore_ascii_case("m_16\\backf3.txr")
        )),
        "timed F3 peek must render BackF3.txr"
    );
    assert!(
        dl.commands.iter().any(|c| matches!(
            c,
            UiDrawCmd::Text { text, .. } if text == "Поздравляем, вы 2-й по счету в гонке"
        )),
        "level-9 screen notice must render on the bottom MessTop.txr strip"
    );

    // Pressing F3 while peeking dismisses the peek without pausing.
    hud.toggle_f3();
    assert_eq!(hud.f3_peek_timer_ms, 0);
    assert!(!hud.show_f3_status);

    // Re-trigger and verify 10s expiry.
    hud.trigger_f3_peek();
    hud.tick(9_500.0);
    assert!(hud.f3_peek_timer_ms > 0);
    hud.tick(1_000.0);
    assert_eq!(hud.f3_peek_timer_ms, 0);
}

#[test]
fn backsale_backjob_field_order_and_side_mirror_bezels_match_retail() {
    let hud = HudState::new_default();
    let mess = MessTable::empty_with_defaults();
    let snap_sale = HudSnapshot {
        world_loaded: true,
        mirror_frame_rect: Some(UiRect::new(400.0, 24.0, 300.0, 100.0)),
        side_mirrors: vec![
            SideMirrorOverlay {
                frame_rect: UiRect::new(10.0, 120.0, 108.0, 268.0),
                is_left: true,
            },
            SideMirrorOverlay {
                frame_rect: UiRect::new(1200.0, 200.0, 50.0, 126.0),
                is_left: false,
            },
        ],
        context_panel: Some(ContextPanelSnapshot::ParkedCarForSale {
            target_pid: 7,
            model_name: "Вольво FH12".into(),
            price: 80_500.0,
            power: 560,
            payload: 12_100,
            is_stolen: false,
            is_used: false,
        }),
        ..HudSnapshot::default()
    };
    let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
    draw_hud(
        &mut dl,
        &snap_sale,
        &hud,
        &mess,
        true,
        false,
        TouchDriveState::default(),
    );
    for expected in ["m16\\mirrtl.msk", "m16\\mirrll.msk", "m16\\mirrrl.msk"] {
        assert!(
            dl.commands.iter().any(|c| matches!(
                c,
                UiDrawCmd::Image { image, .. } if image.name.eq_ignore_ascii_case(expected)
            )),
            "expected 720p mirror bezel {expected}"
        );
    }
    // At HD (`vh >= 900`), `draw_hud` switches all three bezels to hi-res `mirr*h.msk`.
    let mut dl_hd = UiDrawList::new(LogicalCanvas::full_viewport(1920, 1080), false);
    draw_hud(
        &mut dl_hd,
        &snap_sale,
        &hud,
        &mess,
        true,
        false,
        TouchDriveState::default(),
    );
    for expected in ["m16\\mirrth.msk", "m16\\mirrlh.msk", "m16\\mirrrh.msk"] {
        assert!(
            dl_hd.commands.iter().any(|c| matches!(
                c,
                UiDrawCmd::Image { image, .. } if image.name.eq_ignore_ascii_case(expected)
            )),
            "expected 1080p hi-res mirror bezel {expected}"
        );
    }
    let y_of = |dl: &UiDrawList, needle: &str| {
        dl.commands
            .iter()
            .find_map(|c| match c {
                UiDrawCmd::Text { text, y, .. } if text == needle => Some(*y),
                _ => None,
            })
            .expect(needle)
    };
    assert!(
        y_of(&dl, "80500.00") < y_of(&dl, "560") && y_of(&dl, "560") < y_of(&dl, "12100"),
        "BackSale.txr must render Price -> Power -> Payload top-to-bottom"
    );

    let snap_job = HudSnapshot {
        world_loaded: true,
        context_panel: Some(ContextPanelSnapshot::FreelanceDriverForHire {
            target_pid: 8,
            driver_name: "ЮРА".into(),
            tariff: 450.0,
            vehicle_name: "Газель 2217 Люкс".into(),
            vehicle_price: 14_000.0,
            vehicle_power: 90,
            vehicle_payload: 1400,
            photo_idx: 3,
        }),
        ..HudSnapshot::default()
    };
    let mut dl2 = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
    draw_hud(
        &mut dl2,
        &snap_job,
        &hud,
        &mess,
        true,
        false,
        TouchDriveState::default(),
    );
    assert!(
        y_of(&dl2, "450.00") < y_of(&dl2, "14000.00")
            && y_of(&dl2, "14000.00") < y_of(&dl2, "90")
            && y_of(&dl2, "90") < y_of(&dl2, "1400"),
        "BackJob.txr must render Tariff -> Vehicle Price -> Power -> Payload top-to-bottom"
    );
}

#[test]
fn minimap_keeps_long_hidden_road_segment_crossing_box_with_both_endpoints_outside() {
    let mut hud = HudState::new_default();
    hud.map_mode = MapMode::Minimap;
    let mess = MessTable::default();
    // A single 200 m road segment passing directly through the player at `(0, 0)` whose
    // endpoints `(-2000, 0)` and `(+2000, 0)` both lie far outside the minimap box.
    let snap = HudSnapshot {
        world_loaded: true,
        player_pos: [0.0, 0.0, 0.0],
        map_bounds: [-3000.0, -3000.0, 3000.0, 3000.0],
        map_roads: vec![MapRoadSegment {
            x0: -2000.0,
            y0: 0.0,
            x1: 2000.0,
            y1: 0.0,
        }]
        .into(),
        ..HudSnapshot::default()
    };
    let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
    draw_hud(
        &mut dl,
        &snap,
        &hud,
        &mess,
        true,
        false,
        TouchDriveState::default(),
    );
    let green_road_lines = dl
        .commands
        .iter()
        .filter(|c| matches!(c, UiDrawCmd::Line { color, .. } if *color == UiColor::MAP_ROAD_GREEN))
        .count();
    assert_eq!(
        green_road_lines, 1,
        "minimap must keep road segments crossing the box even when both endpoints lie outside"
    );
}

#[test]
fn bind_key_hints_handles_rebound_swapped_whole_word_and_default_cases() {
    // Default retail bindings (even with DEV-016 secondary keys) keep original text verbatim.
    let compact_defaults = PromptKeyBindings {
        buy: (0x6B, 0xBB),
        sell: (0x6D, 0xBD),
        start_engine: (0x20, -1),
    };
    assert_eq!(
        bind_key_hints(
            "остановитесь и нажмите <+> для обслуживания",
            compact_defaults
        ),
        "остановитесь и нажмите <+> для обслуживания"
    );
    assert_eq!(
        bind_key_hints("Для покупки нажмите плюс", compact_defaults),
        "Для покупки нажмите плюс"
    );
    assert_eq!(
        bind_key_hints("Нажмите <пробел> для зажигания", compact_defaults),
        "Нажмите <пробел> для зажигания"
    );

    // Rebound primary keys rewrite RU & EN tokens and enforce Cyrillic whole-word matching.
    let rebound = PromptKeyBindings {
        buy: (i32::from(b'E'), -1),
        sell: (i32::from(b'Q'), -1),
        start_engine: (i32::from(b'F'), -1),
    };
    assert_eq!(
        bind_key_hints("остановитесь и нажмите <+> для обслуживания", rebound),
        "остановитесь и нажмите <E> для обслуживания"
    );
    assert_eq!(
        bind_key_hints("Press Num <+> to refuel or Num<-> to unload", rebound),
        "Press <E> to refuel or <Q> to unload"
    );
    assert_eq!(
        bind_key_hints("Press <Space Bar> to start engine", rebound),
        "Press <F> to start engine"
    );
    assert_eq!(
        bind_key_hints("Нажмите <пробел> для зажигания", rebound),
        "Нажмите <F> для зажигания"
    );
    assert_eq!(
        bind_key_hints("плюсовать минуснуть плюс/минус", rebound),
        "плюсовать минуснуть <E>/<Q>"
    );

    // Single-pass scanner prevents double-substitution when Buy = '-' (`<->`) and Sell = 'E'.
    let cross_token = PromptKeyBindings {
        buy: (0xBD, -1),
        sell: (i32::from(b'E'), -1),
        start_engine: (0x20, -1),
    };
    assert_eq!(
        bind_key_hints("Для загрузки/выгрузки используйте плюс/минус", cross_token),
        "Для загрузки/выгрузки используйте <->/<E>"
    );

    // Secondary-only keyboard binding is used when primary is cleared; unbound keeps retail text.
    let sec_only = PromptKeyBindings {
        buy: (-1, 0xBB),
        sell: (0, -1),
        start_engine: (264, -1),
    };
    assert_eq!(
        bind_key_hints("Для загрузки/выгрузки используйте плюс/минус", sec_only),
        "Для загрузки/выгрузки используйте <=>/минус"
    );
    assert_eq!(
        bind_key_hints("Нажмите <пробел> для зажигания", sec_only),
        "Нажмите <пробел> для зажигания"
    );
}

#[test]
fn draw_hud_rewrites_passive_prompts_but_preserves_non_prompt_notices() {
    let mut mess_src = String::new();
    for idx in 0..=306 {
        if idx == 306 {
            mess_src.push_str("\"остановитесь и нажмите <+> для обслуживания\"\n");
        } else {
            mess_src.push_str("\"\"\n");
        }
    }
    let mess = MessTable::parse_bytes(&encode_cp1251(&mess_src));
    let hud = HudState::new_default();
    let rebound = PromptKeyBindings {
        buy: (i32::from(b'E'), -1),
        sell: (i32::from(b'Q'), -1),
        start_engine: (i32::from(b'F'), -1),
    };

    // Passive gas prompt gets rebound key name.
    let snap_prompt = HudSnapshot {
        world_loaded: true,
        prompt_key_bindings: rebound,
        gas_station: GasStationSnapshot {
            in_gas_zone: true,
            ..GasStationSnapshot::default()
        },
        ..HudSnapshot::default()
    };
    let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
    draw_hud(
        &mut dl,
        &snap_prompt,
        &hud,
        &mess,
        true,
        false,
        TouchDriveState::default(),
    );
    assert!(dl.commands.iter().any(|c| matches!(
        c,
        UiDrawCmd::Text { text, .. } if text == "остановитесь и нажмите <E> для обслуживания"
    )));

    // Non-prompt active_screen_notice (e.g. screenshot path) is never rewritten.
    let snap_screenshot = HudSnapshot {
        world_loaded: true,
        prompt_key_bindings: rebound,
        active_screen_notice: Some("Снимок: /tmp/плюс/shot<->.png".to_owned()),
        ..HudSnapshot::default()
    };
    let mut dl2 = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
    draw_hud(
        &mut dl2,
        &snap_screenshot,
        &hud,
        &mess,
        true,
        false,
        TouchDriveState::default(),
    );
    assert!(dl2.commands.iter().any(|c| matches!(
        c,
        UiDrawCmd::Text { text, .. } if text == "Снимок: /tmp/плюс/shot<->.png"
    )));
}

#[test]
fn pager_flattens_embedded_newlines_to_single_line() {
    let hud = HudState::default();
    let mess = MessTable::default();
    let snap = HudSnapshot {
        world_loaded: true,
        pager: RadioPagerState {
            current_text: "ПЕРЕСТРОЕНИИ\nПРЕСТУПНАЯ ХАЛАТНОСТЬ".to_owned(),
            scroll_chars: 1,
            visible: true,
        },
        ..HudSnapshot::default()
    };
    let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(1024, 768), false);
    draw_hud(
        &mut dl,
        &snap,
        &hud,
        &mess,
        true,
        false,
        TouchDriveState::default(),
    );
    let pager_cmds: Vec<&[u8]> = dl
        .commands
        .iter()
        .filter_map(|c| match c {
            UiDrawCmd::TextBytes {
                font: UiFontId::MatrixFon,
                bytes,
                ..
            } => Some(bytes.as_slice()),
            _ => None,
        })
        .collect();
    assert!(!pager_cmds.is_empty(), "expected pager TextBytes draw cmd");
    for bytes in pager_cmds {
        assert!(
            !bytes.contains(&b'\n') && !bytes.contains(&b'\r'),
            "pager must never emit newline bytes"
        );
    }
}

#[test]
fn top_hud_gap_absorbs_28px_asymmetry_and_preserves_pixel_symmetry() {
    // 1. Default (gap=0, scale=100%) on 720p matches 1.0x classic 1024px bar.
    let l0 = top_dash_bar_layout_ex(1280.0, 720.0, TopHudConfig::default());
    assert!((l0.scale - 1.0).abs() < 1e-6);
    assert_eq!(l0.bar_left, 128.0);
    assert_eq!(l0.bar_h, 50.0);
    assert_eq!(l0.gap_px, 0.0);

    // 2. At gap = 28 (exact left-side deficit 526 - 498), left and right outer margins on
    //    an even-width viewport are pixel-identical and the right half (fuel+) starts at center.
    let vw = 1600.0;
    let l28 = top_dash_bar_layout_ex(
        vw,
        800.0,
        TopHudConfig {
            gap_px: TOP_HUD_ASYMMETRY_PX,
            scale_pct: 100,
        },
    );
    let right_margin = vw - (l28.bar_left + (1024.0 + l28.gap_px) * l28.scale);
    assert_eq!(l28.bar_left, right_margin);
    let right_half_start = l28.bar_left + (TOP_HUD_SPLIT_X + l28.gap_px) * l28.scale;
    assert!((right_half_start - vw * 0.5).abs() < 1e-4);

    // 3. At gap = 228 (28 asymmetry + 200 symmetric cutout clearance), outer margins stay
    //    pixel-identical and [center - 100 .. center + 100] sits completely inside the spacer.
    let l228 = top_dash_bar_layout_ex(
        vw,
        800.0,
        TopHudConfig {
            gap_px: 228,
            scale_pct: 100,
        },
    );
    let right_margin_228 = vw - (l228.bar_left + (1024.0 + l228.gap_px) * l228.scale);
    assert_eq!(l228.bar_left, right_margin_228);
    let spacer_left = l228.bar_left + TOP_HUD_SPLIT_X * l228.scale;
    let spacer_right = l228.bar_left + (TOP_HUD_SPLIT_X + l228.gap_px) * l228.scale;
    assert!(spacer_left <= vw * 0.5 - 100.0);
    assert!((spacer_right - (vw * 0.5 + 100.0)).abs() < 1e-4);

    // 4. 5K HiDPI monitor (5120x2880) scales continuously past the old 2.0x cap.
    let l5k = top_dash_bar_layout_ex(5120.0, 2880.0, TopHudConfig::default());
    assert!(
        l5k.scale > 3.0,
        "5K scale should exceed 3.0x, got {}",
        l5k.scale
    );

    // 5. User scale > 100% still clamps cleanly to viewport width (`vw / (1024 + gap)`).
    let l_clamp = top_dash_bar_layout_ex(
        1512.0,
        982.0,
        TopHudConfig {
            gap_px: 228,
            scale_pct: 250,
        },
    );
    assert!((l_clamp.bar_left - 0.0).abs() < 1e-4);
    assert!(((1024.0 + 228.0) * l_clamp.scale - 1512.0).abs() < 1e-3);
}

#[test]
fn draw_hud_with_gap_splits_between_trailer_and_fuel_with_contiguous_tiles() {
    let mess = MessTable::default();
    let hud = HudState::new_default();
    let snap = HudSnapshot {
        world_loaded: true,
        trailer_state: 0,
        fuel_norm: 0.9,
        wear_norm: 0.1,
        turn_signal: 1,
        pager: RadioPagerState {
            current_text: "TEST".to_owned(),
            scroll_chars: 1,
            visible: true,
        },
        ..HudSnapshot::default()
    };
    let cfg = TopHudConfig {
        gap_px: 110,
        scale_pct: 100,
    };
    let layout = top_dash_bar_layout_ex(1512.0, 800.0, cfg);
    let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(1512, 800), false);
    draw_hud_ex(
        &mut dl,
        &snap,
        &hud,
        &mess,
        true,
        false,
        TouchDriveState::default(),
        false,
        cfg,
        crate::input::TouchHudConfig::default(),
        false,
    );

    let tablo_slices: Vec<(f32, f32)> = dl
        .commands
        .iter()
        .filter_map(|c| match c {
            UiDrawCmd::Image { image, rect, .. } if image.name == "m16\\tablo.txr" => {
                Some((rect.x, rect.x + rect.w))
            }
            _ => None,
        })
        .collect();
    assert!(tablo_slices.len() >= 3, "expected left + tiles + right");
    assert!((tablo_slices[0].0 - layout.bar_left).abs() < 1e-4);
    for pair in tablo_slices.windows(2) {
        assert!(
            (pair[0].1 - pair[1].0).abs() < 1e-4,
            "tablo tiles must be contiguous without cracks: {pair:?}"
        );
    }
    let total_drawn_w = tablo_slices.last().unwrap().1 - tablo_slices[0].0;
    assert!((total_drawn_w - (1024.0 + 110.0) * layout.scale).abs() < 1e-3);

    // Trailer (`KL`) stays on the left half; fuel (`?` + level) and pager shift right by `gap`.
    let trailer_x = dl
        .commands
        .iter()
        .find_map(|c| match c {
            UiDrawCmd::TextBytes {
                font: UiFontId::IconFon,
                x,
                bytes,
                ..
            } if bytes == b"KL" => Some(*x),
            _ => None,
        })
        .expect("trailer KL glyph");
    let fuel_x = dl
        .commands
        .iter()
        .find_map(|c| match c {
            UiDrawCmd::TextBytes {
                font: UiFontId::IconFon,
                x,
                bytes,
                ..
            } if bytes.first() == Some(&b'?') => Some(*x),
            _ => None,
        })
        .expect("fuel glyph");
    let pager_x = dl
        .commands
        .iter()
        .find_map(|c| match c {
            UiDrawCmd::Image { image, rect, .. } if image.name == "m16\\pager_p.msk" => {
                Some(rect.x)
            }
            _ => None,
        })
        .expect("pager_p.msk");
    assert!((trailer_x - (layout.bar_left + 448.0 * layout.scale)).abs() < 1e-3);
    assert!((fuel_x - (layout.bar_left + (502.0 + 110.0) * layout.scale)).abs() < 1e-3);
    assert!((pager_x - (layout.bar_left + (682.0 + 110.0) * layout.scale)).abs() < 1e-3);
}

#[test]
fn pause_and_bottom_notice_ignore_top_gap_and_clamp_text_to_strip_width() {
    let mess = MessTable::default();
    let hud = HudState::new_default();

    // Large gap on 1280x720 clamps top bar scale below 1.0, but Pause banner must stay 1.0x.
    let snap_pause = HudSnapshot {
        world_loaded: true,
        paused: true,
        ..HudSnapshot::default()
    };
    let mut dl_pause = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
    draw_hud_ex(
        &mut dl_pause,
        &snap_pause,
        &hud,
        &mess,
        true,
        false,
        TouchDriveState::default(),
        false,
        TopHudConfig {
            gap_px: 400,
            scale_pct: 100,
        },
        crate::input::TouchHudConfig::default(),
        false,
    );
    let pause_scale = dl_pause
        .commands
        .iter()
        .find_map(|c| match c {
            UiDrawCmd::Image { image, scale, .. } if image.name == "m16\\pause.msk" => Some(*scale),
            _ => None,
        })
        .expect("pause.msk");
    assert!((pause_scale - 1.0).abs() < 1e-5);

    // At 50% scale on 1920x1080 (`scale = 0.6`, `strip_w = 960`), bottom notice text max_width
    // must clamp inside `strip_w - 40 = 920` instead of `vw - 40 = 1880`.
    let snap_notice = HudSnapshot {
        world_loaded: true,
        active_screen_notice: Some("Длинное сообщение о победе в гонке".to_owned()),
        ..HudSnapshot::default()
    };
    let mut dl_notice = UiDrawList::new(LogicalCanvas::full_viewport(1920, 1080), false);
    draw_hud_ex(
        &mut dl_notice,
        &snap_notice,
        &hud,
        &mess,
        true,
        false,
        TouchDriveState::default(),
        false,
        TopHudConfig {
            gap_px: 300,
            scale_pct: 50,
        },
        crate::input::TouchHudConfig::default(),
        false,
    );
    let (strip_w, text_max_w) = (
        dl_notice
            .commands
            .iter()
            .find_map(|c| match c {
                UiDrawCmd::Image { image, rect, .. } if image.name == "m_16\\messtop.txr" => {
                    Some(rect.w)
                }
                _ => None,
            })
            .expect("messtop.txr"),
        dl_notice
            .commands
            .iter()
            .find_map(|c| match c {
                UiDrawCmd::Text {
                    font: UiFontId::Matrix1Fon,
                    max_width,
                    ..
                } => *max_width,
                _ => None,
            })
            .expect("notice text max_width"),
    );
    assert!((strip_w - 960.0).abs() < 1e-2);
    assert!((text_max_w - 920.0).abs() < 1e-2);
}

#[test]
fn retail_map_projection_is_isotropic_and_bounded_across_aspect_ratios() {
    let mess = MessTable::default();
    // Equal-length 1000 m east-west and north-south roads inside a square bounding box
    // centered at the player `(0, 0)` so X and Y screen lengths must match identically.
    let snap = HudSnapshot {
        world_loaded: true,
        player_pos: [0.0, 0.0, 0.0],
        player_forward: [0.0, 1.0, 0.0],
        map_bounds: [-4000.0, -4000.0, 4000.0, 4000.0],
        map_roads: std::sync::Arc::from([
            MapRoadSegment {
                x0: -500.0,
                y0: 0.0,
                x1: 500.0,
                y1: 0.0,
            },
            MapRoadSegment {
                x0: 0.0,
                y0: -500.0,
                x1: 0.0,
                y1: 500.0,
            },
            MapRoadSegment {
                x0: -4000.0,
                y0: -4000.0,
                x1: 4000.0,
                y1: 4000.0,
            },
        ]),
        ..HudSnapshot::default()
    };

    let viewports = [
        (800u32, 600u32),
        (1280, 720),
        (3440, 1440),
        (2560, 1900),
        (1080, 2400),
    ];

    for &(vw_u, vh_u) in &viewports {
        let (vw, vh) = (vw_u as f32, vh_u as f32);
        let map_w = vw.min(vh * (4.0 / 3.0));
        let is_wide = vw > vh * (4.0 / 3.0) + 0.5;

        for &mode in &[MapMode::Full, MapMode::Minimap] {
            let mut hud = HudState::new_default();
            hud.map_mode = mode;
            let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(vw_u, vh_u), false);
            draw_hud(
                &mut dl,
                &snap,
                &hud,
                &mess,
                true,
                false,
                TouchDriveState::default(),
            );
            let lines: Vec<(f32, f32, f32, f32)> = dl
                .commands
                .iter()
                .filter_map(|c| match c {
                    UiDrawCmd::Line {
                        x0,
                        y0,
                        x1,
                        y1,
                        color,
                        ..
                    } if *color == UiColor::MAP_ROAD_GREEN => Some((*x0, *y0, *x1, *y1)),
                    _ => None,
                })
                .collect();
            assert_eq!(lines.len(), 3, "viewport {vw_u}x{vh_u} {mode:?}");

            // Segment 0 is horizontal 1000 m, segment 1 is vertical 1000 m -> equal lengths.
            let horiz_len = (lines[0].2 - lines[0].0).abs();
            let vert_len = (lines[1].3 - lines[1].1).abs();
            assert!(horiz_len > 1.0, "viewport {vw_u}x{vh_u} {mode:?}");
            assert!(
                (horiz_len - vert_len).abs() < 1e-3,
                "viewport {vw_u}x{vh_u} {mode:?}: non-isotropic map scale dx={horiz_len} dy={vert_len}"
            );

            match mode {
                MapMode::Full => {
                    let expected_left = if is_wide { vw / 20.0 } else { 40.0 };
                    assert!(
                        (lines[2].0 - expected_left).abs() < 1e-3,
                        "viewport {vw_u}x{vh_u}: expected full_left={expected_left}, got {}",
                        lines[2].0
                    );
                    assert!(
                        lines[2].2 <= vw - 40.0 + 1e-3,
                        "viewport {vw_u}x{vh_u}: full map right edge {} exceeded vw - 40 ({})",
                        lines[2].2,
                        vw - 40.0
                    );
                }
                MapMode::Minimap => {
                    let scissor = dl
                        .commands
                        .iter()
                        .find_map(|c| match c {
                            UiDrawCmd::SetScissor(Some(r)) => Some(*r),
                            _ => None,
                        })
                        .expect("minimap scissor");
                    let expected_x0 = vw / 20.0;
                    let expected_w = (map_w / 3.0 - map_w / 10.0).max(1.0);
                    assert!((scissor.x - expected_x0).abs() < 1e-3);
                    assert!((scissor.w - expected_w).abs() < 1e-3);
                    assert!((scissor.y - vh / 4.0).abs() < 1e-3);
                    assert!((scissor.h - vh / 2.0).abs() < 1e-3);

                    // Player icon must sit dead-center inside the minimap scissor box.
                    let player_x = dl
                        .commands
                        .iter()
                        .find_map(|c| match c {
                            UiDrawCmd::Image { image, rect, .. }
                                if image.name.starts_with("m_16\\i_tr_my") =>
                            {
                                Some(rect.x)
                            }
                            _ => None,
                        })
                        .expect("player minimap icon");
                    let box_cx = scissor.x + scissor.w * 0.5;
                    assert!(
                        (player_x - box_cx).abs() < 1e-3,
                        "viewport {vw_u}x{vh_u}: player_x={player_x} != box_cx={box_cx}"
                    );
                }
                MapMode::Off => unreachable!(),
            }
        }
    }
}

#[test]
fn map_scale_adjusts_roads_icons_labels_and_preserves_100pct_and_scissor() {
    let mess = MessTable::default();
    let make_snap = |line_pct: u32, icon_pct: u32| HudSnapshot {
        world_loaded: true,
        player_pos: [0.0, 0.0, 0.0],
        player_forward: [0.0, 1.0, 0.0],
        map_bounds: [-2000.0, -2000.0, 2000.0, 2000.0],
        map_roads: std::sync::Arc::from([MapRoadSegment {
            x0: -400.0,
            y0: 0.0,
            x1: 400.0,
            y1: 0.0,
        }]),
        map_towns: std::sync::Arc::from([MapTownMarker {
            index: 0,
            name: "South".to_owned(),
            x: 100.0,
            y: 0.0,
            flags: 0,
        }]),
        map_line_width_pct: line_pct,
        map_icon_scale_pct: icon_pct,
        ..HudSnapshot::default()
    };

    for &mode in &[MapMode::Full, MapMode::Minimap] {
        let mut hud = HudState::new_default();
        hud.map_mode = mode;

        let render = |snap: &HudSnapshot| {
            let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(1280, 768), false);
            draw_hud(
                &mut dl,
                snap,
                &hud,
                &mess,
                true,
                false,
                TouchDriveState::default(),
            );
            dl
        };

        // `0` (Default) must be bit-identical to `100%`.
        let dl_zero = render(&make_snap(0, 0));
        let dl_100 = render(&make_snap(100, 100));
        let dl_150 = render(&make_snap(150, 150));
        let dl_clamp = render(&make_snap(500, 500));

        let road_thick = |dl: &UiDrawList| -> f32 {
            dl.commands
                .iter()
                .find_map(|c| match c {
                    UiDrawCmd::Line {
                        thickness, color, ..
                    } if *color == UiColor::MAP_ROAD_GREEN => Some(*thickness),
                    _ => None,
                })
                .expect("road line")
        };
        let town_icon_scale = |dl: &UiDrawList| -> (f32, f32) {
            dl.commands
                .iter()
                .find_map(|c| match c {
                    UiDrawCmd::Image {
                        image, rect, scale, ..
                    } if image.name == "m_16\\i_city0.msk" => Some((rect.x, *scale)),
                    _ => None,
                })
                .expect("town icon")
        };
        let town_label = |dl: &UiDrawList| -> (f32, f32, f32) {
            dl.commands
                .iter()
                .find_map(|c| match c {
                    UiDrawCmd::Text {
                        x, y, scale, text, ..
                    } if text == "South" => Some((*x, *y, *scale)),
                    _ => None,
                })
                .expect("town label")
        };

        let expected_base = if mode == MapMode::Minimap { 1.5 } else { 1.25 };
        assert!((road_thick(&dl_zero) - expected_base).abs() < 1e-6);
        assert!((road_thick(&dl_100) - expected_base).abs() < 1e-6);
        assert!((road_thick(&dl_150) - expected_base * 1.5).abs() < 1e-5);
        assert!((road_thick(&dl_clamp) - expected_base * 2.0).abs() < 1e-5);

        let (ix0, is0) = town_icon_scale(&dl_zero);
        let (ix100, is100) = town_icon_scale(&dl_100);
        let (ix150, is150) = town_icon_scale(&dl_150);
        let (_, is_clamp) = town_icon_scale(&dl_clamp);
        assert!((is0 - 1.0).abs() < 1e-6 && (is100 - 1.0).abs() < 1e-6);
        assert!((ix0 - ix100).abs() < 1e-6 && (ix100 - ix150).abs() < 1e-6);
        assert!((is150 - 1.5).abs() < 1e-5);
        assert!((is_clamp - 1.75).abs() < 1e-5);

        let (lx100, ly100, ls100) = town_label(&dl_100);
        let (lx150, ly150, ls150) = town_label(&dl_150);
        assert!((ls150 - ls100 * 1.5).abs() < 1e-5);
        assert!(((lx100 - lx150) - 10.0).abs() < 1e-4);
        assert!(((ly100 - ly150) - 2.5).abs() < 1e-4);

        if mode == MapMode::Minimap {
            let s100 = dl_100.commands.iter().find_map(|c| match c {
                UiDrawCmd::SetScissor(Some(r)) => Some(*r),
                _ => None,
            });
            let s150 = dl_150.commands.iter().find_map(|c| match c {
                UiDrawCmd::SetScissor(Some(r)) => Some(*r),
                _ => None,
            });
            assert_eq!(s100, s150, "minimap scissor must remain unchanged");
            assert!(s150.is_some());
        }
    }
}
