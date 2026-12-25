use crate::draw_list::{LogicalCanvas, UiColor, UiDrawCmd, UiDrawList, UiRect};
use crate::input::{GamepadNav, UiAction, UiKey, UiMovieMode, UiOptions};
use crate::mess::MessTable;
use crate::widgets::{
    HeldListScroll, ListScrollSkin, RetailEditBox, RetailListBox, TooltipTracker,
};
use openkor_formats::wire::truck::DEFAULT_COMPACT_ALT_KEYS;
use openkor_vfs::MemoryVfs;

use super::saves::*;
use super::screen::*;
use super::specs::*;

#[test]
fn retail_main_menu_ring_ids_and_draw_commands() {
    let mut screen = UiScreen::default();
    let mut opts = UiOptions::default();
    let vfs = MemoryVfs::new();
    let mess = MessTable::empty_with_defaults();
    let mut drv = "Driver".to_owned();
    let mut prof = "Driver.pl1".to_owned();
    let mut keys = DEFAULT_RETAIL_KEYS;
    let mut alt = [0u8; 47];
    let mut acts = Vec::new();
    let ptr = MenuPointerState::default();
    let tt = TooltipTracker::default();

    let mut dl = UiDrawList::new(LogicalCanvas::menu_800x600(), true);
    screen.draw(&mut dl, &opts, &mess, &ptr, &tt);
    assert!(dl.commands.iter().any(|c| matches!(
        c,
        UiDrawCmd::Image { image, .. } if image.name == "m\\back_main.txr"
    )));
    assert!(dl.commands.iter().any(|c| matches!(
        c,
        UiDrawCmd::Image { image, .. } if image.name == "m\\singl_a.msk"
    )));

    // Activate SinglePlayer (102), verify retail artwork & StartNewGame options
    screen.activate_main_cmd(
        CMD_SINGLE_PLAYER,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
        &mut acts,
    );
    assert!(matches!(screen, UiScreen::SinglePlayer { .. }));
    let mut dl_sp = UiDrawList::new(LogicalCanvas::menu_800x600(), true);
    screen.draw(&mut dl_sp, &opts, &mess, &ptr, &tt);
    assert!(dl_sp.commands.iter().any(|c| matches!(
        c,
        UiDrawCmd::Image { image, .. } if image.name == "s\\backsing.txr"
    )));

    // Enter launches Loading + StartNewGame with retail SP options
    let acts = screen.handle_nav(
        Some(UiKey::Enter),
        0x0D,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
    );
    assert!(matches!(screen, UiScreen::Loading { .. }));
    assert!(matches!(
        acts.as_slice(),
        [UiAction::ApplyOptions(_), UiAction::StartNewGame { .. }]
    ));

    // Demo (106) emits PlayMovie for KotrDemo.avi; Multiplayer (104) keeps DirectPlay 4 notice.
    let mut main_screen = UiScreen::MainMenu {
        selected_ring: 0,
        notice: None,
    };
    let mut demo_acts = Vec::new();
    main_screen.activate_main_cmd(
        CMD_DEMO,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
        &mut demo_acts,
    );
    assert!(matches!(
        demo_acts.as_slice(),
        [UiAction::PlayMovie { filename, mode: UiMovieMode::Demo }] if filename == "KotrDemo.avi"
    ));
    assert!(matches!(
        main_screen,
        UiScreen::MainMenu { notice: None, .. }
    ));

    let mut mp_acts = Vec::new();
    main_screen.activate_main_cmd(
        CMD_MULTIPLAYER,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
        &mut mp_acts,
    );
    assert!(mp_acts.is_empty());
    assert!(matches!(main_screen, UiScreen::Multiplayer { .. }));
}

#[test]
fn retail_controls_click_to_rebind_and_esc_menus() {
    let vfs = MemoryVfs::new();
    let mess = MessTable::empty_with_defaults();
    let mut opts = UiOptions::default();
    let mut drv = "Driver".to_owned();
    let mut prof = "Driver.pl1".to_owned();
    let mut keys = DEFAULT_RETAIL_KEYS;
    let mut alt = [0u8; 47];
    let mut screen = UiScreen::open_controls(keys, alt);

    // Press Enter to capture row 0 (action 1 = Steer left), then bind 'J' (0x4A)
    let _ = screen.handle_nav(
        Some(UiKey::Enter),
        0x0D,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
    );
    let _ = screen.handle_nav(
        Some(UiKey::Other),
        b'J',
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
    );
    if let UiScreen::Controls {
        keys: bound,
        capturing,
        ..
    } = &screen
    {
        assert_eq!(*capturing, None);
        assert_eq!(bound[1], b'J');
    } else {
        panic!("expected Controls screen");
    }

    // ESC Menu -> Sound -> Cancel restores saved volume
    let mut esc = UiScreen::EscMenu { selected: 5 };
    let _ = esc.handle_nav(
        Some(UiKey::Enter),
        0x0D,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
    );
    assert!(matches!(esc, UiScreen::EscSound { .. }));
    let orig_sfx = opts.sfx_vol;
    let _ = esc.handle_nav(
        Some(UiKey::Left),
        0x25,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
    );
    assert_eq!(opts.sfx_vol, orig_sfx - 5);
    let _ = esc.handle_nav(
        Some(UiKey::Escape),
        0x1B,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
    );
    assert_eq!(opts.sfx_vol, orig_sfx);
    assert!(matches!(esc, UiScreen::EscMenu { .. }));
}

#[test]
fn retail_loading_screen_cover_fits_and_anchors_runner_to_visible_width() {
    let opts = UiOptions::default();
    let mess = MessTable::empty_with_defaults();
    let ptr = MenuPointerState::default();
    let tt = TooltipTracker::default();

    let draw_loading = |w: u32, h: u32, progress: f32| {
        let screen = UiScreen::Loading { progress };
        let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(w, h), true);
        screen.draw(&mut dl, &opts, &mess, &ptr, &tt);
        dl
    };
    let find_img = |dl: &UiDrawList, name: &str| {
        dl.commands.iter().find_map(|c| match c {
            UiDrawCmd::Image {
                image,
                rect,
                src_rect,
                ..
            } if image.name == name => Some((*rect, *src_rect)),
            _ => None,
        })
    };

    // 1. Exact 4:3 (1600x1200): no crop, full width runner at 50%
    let dl_4x3 = draw_loading(1600, 1200, 0.5);
    let (pix_r, pix_s) = find_img(&dl_4x3, "m16\\loadpix.txr").expect("loadpix");
    let pix_s = pix_s.expect("loadpix src_rect");
    assert_eq!(pix_r, UiRect::new(0.0, 0.0, 1600.0, 1200.0));
    assert_eq!(pix_s, UiRect::new(0.0, 0.0, 1600.0, 1200.0));
    let (run_r, run_s) = find_img(&dl_4x3, "m16\\loadrunner.txr").expect("loadrunner");
    let run_s = run_s.expect("loadrunner src_rect");
    assert!((run_r.w - 800.0).abs() < 1e-3 && (run_r.y - 552.0).abs() < 1e-3);
    assert!((run_s.x).abs() < 1e-3 && (run_s.w - 800.0).abs() < 1e-3);

    // 2. Widescreen 16:9 (1920x1080): fill width, crop top/bottom symmetrically (150 src px)
    let dl_wide = draw_loading(1920, 1080, 0.5);
    let (pix_r, pix_s) = find_img(&dl_wide, "m16\\loadpix.txr").expect("loadpix");
    let pix_s = pix_s.expect("loadpix src_rect");
    assert_eq!(pix_r, UiRect::new(0.0, 0.0, 1920.0, 1080.0));
    assert!((pix_s.x).abs() < 1e-3 && (pix_s.y - 150.0).abs() < 1e-3);
    assert!((pix_s.w - 1600.0).abs() < 1e-3 && (pix_s.h - 900.0).abs() < 1e-3);
    let (run_r, run_s) = find_img(&dl_wide, "m16\\loadrunner.txr").expect("loadrunner");
    let run_s = run_s.expect("loadrunner src_rect");
    assert!((run_r.x).abs() < 1e-3 && (run_r.w - 960.0).abs() < 1e-3);
    assert!((run_r.y - 482.4).abs() < 1e-2 && (run_r.h - 116.4).abs() < 1e-2);
    assert!((run_s.x).abs() < 1e-3 && (run_s.w - 800.0).abs() < 1e-3);

    // 3. Narrow/portrait (1080x2400): fill height, crop left/right (530 src px),
    //    runner advances across visible width (0..540 screen px, src 530..800).
    let dl_port = draw_loading(1080, 2400, 0.5);
    let (pix_r, pix_s) = find_img(&dl_port, "m16\\loadpix.txr").expect("loadpix");
    let pix_s = pix_s.expect("loadpix src_rect");
    assert_eq!(pix_r, UiRect::new(0.0, 0.0, 1080.0, 2400.0));
    assert!((pix_s.x - 530.0).abs() < 1e-3 && (pix_s.y).abs() < 1e-3);
    assert!((pix_s.w - 540.0).abs() < 1e-3 && (pix_s.h - 1200.0).abs() < 1e-3);
    let (run_r, run_s) = find_img(&dl_port, "m16\\loadrunner.txr").expect("loadrunner");
    let run_s = run_s.expect("loadrunner src_rect");
    assert!((run_r.x).abs() < 1e-3 && (run_r.w - 540.0).abs() < 1e-3);
    assert!((run_r.y - 1104.0).abs() < 1e-2 && (run_r.h - 194.0).abs() < 1e-2);
    assert!((run_s.x - 530.0).abs() < 1e-3 && (run_s.w - 270.0).abs() < 1e-3);

    // 4. Zero progress omits loadrunner; retail loading emits only loadpix + optional loadrunner.
    let dl_zero = draw_loading(1920, 1080, 0.0);
    assert!(find_img(&dl_zero, "m16\\loadpix.txr").is_some());
    assert!(find_img(&dl_zero, "m16\\loadrunner.txr").is_none());
    for dl in [&dl_4x3, &dl_wide, &dl_port, &dl_zero] {
        assert!(
            dl.commands
                .iter()
                .all(|c| matches!(c, UiDrawCmd::Image { .. })),
            "retail loading screen must emit only loadpix/loadrunner images"
        );
    }

    // 5. Negative, >1.0, and NaN progress clamp safely to 0.0 / 1.0 without NaN rects.
    for (bad_progress, expected_w) in [
        (-0.5_f32, None),
        (1.5_f32, Some(1280.0_f32)),
        (f32::NAN, None),
    ] {
        let dl = draw_loading(1280, 720, bad_progress);
        let runner = find_img(&dl, "m16\\loadrunner.txr").map(|(r, _)| r.w);
        assert_eq!(runner, expected_w);
        for cmd in &dl.commands {
            if let UiDrawCmd::Image { rect, .. } = cmd {
                assert!(
                    rect.x.is_finite()
                        && rect.y.is_finite()
                        && rect.w.is_finite()
                        && rect.h.is_finite()
                );
            }
        }
    }
}

#[test]
fn menu_transitions_to_loading_start_at_zero_progress() {
    let vfs = MemoryVfs::new();
    let mess = MessTable::empty_with_defaults();
    let mut opts = UiOptions::default();
    let mut drv = "DRIVER".to_owned();
    let mut prof = "DRIVER.pl1".to_owned();

    let mut sp = UiScreen::open_single_player(&vfs, &drv, &prof, &opts);
    let mut actions = Vec::new();
    sp.activate_button_id(
        CMD_NEW_GAME,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut actions,
    );
    assert!(matches!(sp, UiScreen::Loading { progress } if progress == 0.0));
    assert!(
        actions
            .iter()
            .any(|a| matches!(a, UiAction::StartNewGame { .. }))
    );

    let mut esc = UiScreen::EscMenu { selected: 0 };
    actions.clear();
    esc.activate_button_id(
        CMD_ESC_RESTART,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut actions,
    );
    assert!(matches!(esc, UiScreen::Loading { progress } if progress == 0.0));
}

#[test]
fn review_regression_esc_save_defers_exit_rebind_clears_alt_and_popup_blocks_ring() {
    let vfs = MemoryVfs::new();
    let mess = MessTable::empty_with_defaults();
    let mut opts = UiOptions::default();
    let mut drv = "Driver".to_owned();
    let mut prof = "Driver.pl1".to_owned();
    let mut keys = DEFAULT_RETAIL_KEYS;
    let mut alt = [0u8; 47];
    alt[5] = b'J';

    // 1. Controls rebind clears duplicate in alt_keys too
    let mut ctrl = UiScreen::open_controls(keys, alt);
    let _ = ctrl.handle_nav(
        Some(UiKey::Enter),
        0x0D,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
    );
    let _ = ctrl.handle_nav(
        Some(UiKey::Other),
        b'J',
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
    );
    if let UiScreen::Controls {
        keys: k,
        alt_keys: ak,
        ..
    } = &ctrl
    {
        assert_eq!(k[1], b'J');
        assert_eq!(ak[5], 0, "duplicate VK in alt_keys must be cleared");
    } else {
        panic!("expected Controls");
    }

    // 2. EscSave button 173 with after_save=2 emits ONLY SaveGame (does not prematurely quit/exit)
    let mut esc_save = UiScreen::open_esc_save(&vfs, "Driver.pl1", 2, &mess);
    let acts = esc_save.handle_nav(
        Some(UiKey::Enter),
        0x0D,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
    );
    assert!(matches!(esc_save, UiScreen::EscSave { .. }));
    assert!(matches!(
        acts.as_slice(),
        [UiAction::SaveGame { after_save: 2, .. }]
    ));

    // 3. Records notice popup blocks ring hover/clicks and background controls
    let mut rec = UiScreen::open_records(&vfs, &mess, &UiOptions::default());
    if let UiScreen::Records { notice, .. } = &mut rec {
        *notice = Some("test".to_owned());
    }
    assert_eq!(rec.hovered_control_id(650.0, 140.0, 800.0, 600.0), None);
    assert_eq!(rec.hovered_control_id(390.0, 360.0, 800.0, 600.0), Some(2));
    let mut ptr = MenuPointerState::default();
    let _ = rec.handle_pointer_press(650.0, 140.0, 800.0, 600.0, &mut ptr, &mut opts, &vfs);
    assert_eq!(ptr.pressed_button_id, None);
    let _ = rec.handle_pointer_press(390.0, 360.0, 800.0, 600.0, &mut ptr, &mut opts, &vfs);
    assert_eq!(ptr.pressed_button_id, Some(2));

    // 4. DriverChoice rejects invalid filename chars and clamps scroll after delete
    assert_eq!(sanitize_driver_name("../bad"), None);
    assert_eq!(sanitize_driver_name("a:b"), None);
    assert_eq!(
        sanitize_driver_name("  Valid1  "),
        Some("Valid1".to_owned())
    );
    let mut list = RetailListBox::new(117, 2, 17.0);
    list.set_items(vec!["s1".to_owned(), "s2".to_owned(), "s3".to_owned()]);
    list.selected = 2;
    list.ensure_selected_visible();
    assert_eq!(list.scroll, 1);
    list.items.retain(|n| n != "s3");
    list.selected = 1;
    list.ensure_selected_visible();
    assert_eq!(
        list.scroll, 0,
        "deleting last overflow item must reset scroll to 0"
    );
}

#[test]
fn retail_default_keys_match_a_forward_z_reverse_and_slider_arrow_hold_repeats() {
    // Retail `ControlPreset_Default`: action 5 = 'A' (gear up / forward), action 6 = 'Z' (gear down / reverse).
    assert_eq!(DEFAULT_RETAIL_KEYS[5], b'A');
    assert_eq!(DEFAULT_RETAIL_KEYS[6], b'Z');
    assert_eq!(DEFAULT_RETAIL_KEYS[21], b'H');
    assert_eq!(DEFAULT_RETAIL_KEYS[22], b'B');
    assert_eq!(DEFAULT_RETAIL_KEYS[35], 0x09); // Tab = Map
    assert_eq!(DEFAULT_RETAIL_KEYS[38], b'W'); // W = Wipers
    assert_eq!(DEFAULT_RETAIL_KEYS[41], 0x20); // Space = Ignition

    // Holding slider right arrow on SinglePlayer Traffic slider (id=113, rect 350,211,187,29)
    // nudges by +5 on initial press, waits 220 ms, then repeats smoothly while held.
    let vfs = MemoryVfs::new();
    let mut opts = UiOptions::default();
    opts.sp.traffic = 20;
    let mut ptr = MenuPointerState::default();
    let mut sp = UiScreen::open_single_player(&vfs, "Driver", "Driver.pl1", &opts);

    // Right arrow of slider 113 is at x in [508..537], y in [211..240]
    let _ = sp.handle_pointer_press(520.0, 225.0, 800.0, 600.0, &mut ptr, &mut opts, &vfs);
    assert_eq!(opts.sp.traffic, 25);
    assert!(ptr.held_slider_arrow.is_some());

    // Before initial delay (100 ms): no repeat yet
    let _ = sp.tick_held_controls(100.0, &mut ptr, &mut opts);
    assert_eq!(opts.sp.traffic, 25);

    // After 300 ms more (total 400 ms -> initial 220 ms + 5x35 ms): repeats multiple steps
    let _ = sp.tick_held_controls(300.0, &mut ptr, &mut opts);
    assert!(
        opts.sp.traffic > 30,
        "holding right arrow must continuously increase slider, got {}",
        opts.sp.traffic
    );

    // Moving pointer off the right arrow cancels hold repeat (`Con_SliderMove`)
    let _ = sp.handle_pointer_move(100.0, 100.0, 800.0, 600.0, &mut ptr, &mut opts);
    assert!(ptr.held_slider_arrow.is_none());

    // Holding ESC Sound slider arrow emits live `ApplyOptions` actions
    let mut esc_snd = UiScreen::EscSound {
        saved_sfx: opts.sfx_vol,
        saved_music: opts.music_vol,
        saved_engine: opts.engine_vol,
        saved_skid: opts.skid_vol,
        selected: 0,
    };
    opts.sfx_vol = 50;
    let ch = 768.0;
    let (s, ox, oy) = esc_sidebar_transform(ch);
    let lr = esc_sound_sliders()[0].left_arrow_rect(s, ox, oy);
    let acts = esc_snd.handle_pointer_press(
        lr.x + lr.w * 0.5,
        lr.y + lr.h * 0.5,
        1024.0,
        ch,
        &mut ptr,
        &mut opts,
        &vfs,
    );
    assert_eq!(opts.sfx_vol, 45);
    assert!(!acts.is_empty());
    let rep_acts = esc_snd.tick_held_controls(400.0, &mut ptr, &mut opts);
    assert!(opts.sfx_vol < 40);
    assert!(
        !rep_acts.is_empty(),
        "held ESC slider arrow must emit live ApplyOptions"
    );
}

#[test]
fn controls_dual_column_bind_clear_cancel_dirty_guard_and_default_reset() {
    let vfs = MemoryVfs::new();
    let mess = MessTable::empty_with_defaults();
    let mut opts = UiOptions::default();
    let mut drv = "Driver".to_owned();
    let mut prof = "Driver.pl1".to_owned();
    let mut keys = DEFAULT_RETAIL_KEYS;
    let mut alt = DEFAULT_COMPACT_ALT_KEYS;
    let mut ptr = MenuPointerState::default();

    // 1. Opening Controls and leaving via Tab without edits must NOT emit SaveKeyBindings.
    let mut unchanged = UiScreen::open_controls(keys, alt);
    let acts = unchanged.handle_nav(
        Some(UiKey::Tab),
        0x09,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
    );
    assert!(
        !acts
            .iter()
            .any(|a| matches!(a, UiAction::SaveKeyBindings { .. })),
        "unmodified Controls screen must not rewrite .pl1 on Tab"
    );

    // 2. Directional Left/Right selects primary/secondary; Enter captures secondary;
    //    duplicate clearing removes same-action primary conflict; Backspace is bindable during
    //    capture and clears when idle.
    let mut screen = UiScreen::open_controls(keys, alt);
    // Move to secondary column (`Right`), stay in secondary on repeated `Right`
    let _ = screen.handle_nav(
        Some(UiKey::Right),
        0,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
    );
    let _ = screen.handle_nav(
        Some(UiKey::Right),
        0,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
    );
    let _ = screen.handle_nav(
        Some(UiKey::Enter),
        0x0D,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
    );
    // Bind row 0 (action 1 = Steer left) secondary to Backspace (0x08) during capture
    let _ = screen.handle_nav(
        Some(UiKey::Backspace),
        0x08,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
    );
    if let UiScreen::Controls {
        keys: k,
        alt_keys: ak,
        capturing,
        selected_alt,
        ..
    } = &screen
    {
        assert_eq!(*capturing, None);
        assert!(*selected_alt);
        assert_eq!(ak[1], 0x08);
        assert_eq!(k[42], 0, "duplicate VK 0x08 must be cleared from action 42");
    } else {
        panic!("expected Controls");
    }

    // Pressing Backspace when NOT capturing clears the selected secondary slot
    let _ = screen.handle_nav(
        Some(UiKey::Backspace),
        0x08,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
    );
    if let UiScreen::Controls { alt_keys: ak, .. } = &screen {
        assert_eq!(ak[1], 0);
    }

    // Binding secondary to the SAME action's primary VK (`0x25` Left) clears primary[1]
    let _ = screen.handle_nav(
        Some(UiKey::Enter),
        0x0D,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
    );
    let _ = screen.handle_nav(
        Some(UiKey::Left),
        0x25,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
    );
    if let UiScreen::Controls {
        keys: k,
        alt_keys: ak,
        ..
    } = &screen
    {
        assert_eq!(k[1], 0);
        assert_eq!(ak[1], 0x25);
    }

    // Left-click secondary column of row 0 -> capturing (1, true); pressing an outer ring
    // button cancels capture (so dragging off never leaves capture stuck); outside-grid click
    // cancels capture too.
    let _ = screen.handle_pointer_press(
        221.0 + 150.0,
        205.0,
        800.0,
        600.0,
        &mut ptr,
        &mut opts,
        &vfs,
    );
    assert!(matches!(
        screen,
        UiScreen::Controls {
            capturing: Some((1, true)),
            ..
        }
    ));
    let ring_btn = &MAIN_RING_BUTTONS[0];
    let _ = screen.handle_pointer_press(
        ring_btn.rect.x + 2.0,
        ring_btn.rect.y + 2.0,
        800.0,
        600.0,
        &mut ptr,
        &mut opts,
        &vfs,
    );
    assert!(
        matches!(
            screen,
            UiScreen::Controls {
                capturing: None,
                ..
            }
        ),
        "pressing an outer ring button must cancel Controls capture"
    );
    // Re-enter capture, cancel via Escape without changing binding
    let _ = screen.handle_pointer_press(
        221.0 + 150.0,
        205.0,
        800.0,
        600.0,
        &mut ptr,
        &mut opts,
        &vfs,
    );
    let _ = screen.handle_nav(
        Some(UiKey::Escape),
        0x1B,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
    );
    assert!(matches!(
        screen,
        UiScreen::Controls {
            capturing: None,
            alt_keys,
            ..
        } if alt_keys[1] == 0x25
    ));
    // Outside-grid click also cancels capture
    let _ = screen.handle_pointer_press(
        221.0 + 150.0,
        205.0,
        800.0,
        600.0,
        &mut ptr,
        &mut opts,
        &vfs,
    );
    let _ = screen.handle_pointer_press(10.0, 10.0, 800.0, 600.0, &mut ptr, &mut opts, &vfs);
    assert!(matches!(
        screen,
        UiScreen::Controls {
            capturing: None,
            ..
        }
    ));

    // Right-click secondary column of row 0 clears alt_keys[1]
    screen.handle_secondary_pointer_press(221.0 + 150.0, 205.0);
    if let UiScreen::Controls { alt_keys: ak, .. } = &screen {
        assert_eq!(ak[1], 0);
    }

    // Default button (141) restores DEFAULT_RETAIL_KEYS + DEFAULT_COMPACT_ALT_KEYS
    let mut def_acts = Vec::new();
    screen.activate_button_id(
        141,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut def_acts,
    );
    if let UiScreen::Controls {
        keys: k,
        alt_keys: ak,
        ..
    } = &screen
    {
        assert_eq!(*k, DEFAULT_RETAIL_KEYS);
        assert_eq!(*ak, DEFAULT_COMPACT_ALT_KEYS);
    }

    // CMD_CANCEL discards secondary edits and returns to MainMenu without emitting SaveKeyBindings.
    let mut cancel_screen = UiScreen::open_controls(DEFAULT_RETAIL_KEYS, DEFAULT_COMPACT_ALT_KEYS);
    cancel_screen.handle_secondary_pointer_press(221.0 + 180.0 + 150.0, 199.0 + 8.0 * 20.0 + 10.0);
    let cancel_acts = cancel_screen.handle_nav(
        Some(UiKey::Escape),
        0x1B,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
    );
    assert!(matches!(cancel_screen, UiScreen::MainMenu { .. }));
    assert!(cancel_acts.is_empty());
    assert_eq!(alt[33], 0xBB);

    // Ring tab switch via activate_main_cmd: clean Controls emits NO SaveKeyBindings,
    // modified Controls emits SaveKeyBindings with updated alt_keys.
    let mut clean_ring = UiScreen::open_controls(DEFAULT_RETAIL_KEYS, DEFAULT_COMPACT_ALT_KEYS);
    let mut ring_acts = Vec::new();
    clean_ring.activate_main_cmd(
        CMD_SINGLE_PLAYER,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
        &mut ring_acts,
    );
    assert!(
        !ring_acts
            .iter()
            .any(|a| matches!(a, UiAction::SaveKeyBindings { .. }))
    );

    let mut dirty_ring = UiScreen::open_controls(DEFAULT_RETAIL_KEYS, DEFAULT_COMPACT_ALT_KEYS);
    dirty_ring.handle_secondary_pointer_press(221.0 + 180.0 + 150.0, 199.0 + 8.0 * 20.0 + 10.0);
    ring_acts.clear();
    dirty_ring.activate_main_cmd(
        CMD_SINGLE_PLAYER,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
        &mut ring_acts,
    );
    assert!(ring_acts.iter().any(|a| matches!(
        a,
        UiAction::SaveKeyBindings { alt_keys, .. } if alt_keys[33] == 0
    )));

    // Modified Tab commit also emits SaveKeyBindings and updates active_alt_keys.
    let mut dirty_tab = UiScreen::open_controls(DEFAULT_RETAIL_KEYS, DEFAULT_COMPACT_ALT_KEYS);
    dirty_tab.handle_secondary_pointer_press(221.0 + 180.0 + 150.0, 199.0 + 8.0 * 20.0 + 10.0);
    let tab_acts = dirty_tab.handle_nav(
        Some(UiKey::Tab),
        0x09,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut keys,
        &mut alt,
    );
    assert!(tab_acts.iter().any(|a| matches!(
        a,
        UiAction::SaveKeyBindings { alt_keys, .. } if alt_keys[33] == 0
    )));
}

#[test]
fn esc_save_and_load_lists_align_inside_scrollbar_frame() {
    // List text boxes must start inside their scrollbar vertical bounds (retail +14px row offset)
    // and never exceed the scrollbar bottom (`663.0`).
    const {
        assert!(ESC_SAVE_LIST_RECT.y >= ESC_SAVE_SB_RECT.y);
        assert!(
            ESC_SAVE_LIST_RECT.y + ESC_SAVE_LIST_RECT.h
                <= ESC_SAVE_SB_RECT.y + ESC_SAVE_SB_RECT.h + 0.5
        );
        assert!(ESC_LOAD_LIST_RECT.y >= ESC_LOAD_SB_RECT.y);
        assert!(
            ESC_LOAD_LIST_RECT.y + ESC_LOAD_LIST_RECT.h
                <= ESC_LOAD_SB_RECT.y + ESC_LOAD_SB_RECT.h + 0.5
        );
    }

    let mut list = RetailListBox::new(116, 11, 17.0);
    list.set_items(vec![
        "Circle".to_owned(),
        "First".to_owned(),
        "Helicopter".to_owned(),
    ]);
    let mut screen = UiScreen::EscLoad {
        profile_path: "profile.pl1".to_owned(),
        list,
        focus_btn: None,
    };
    let (s, ox, oy) = esc_sidebar_transform(768.0);
    let mut ptr = MenuPointerState::default();
    let mut opts = UiOptions::default();
    let vfs = MemoryVfs::new();

    // Click on the 3rd row ("Helicopter") inside `ESC_LOAD_LIST_RECT`.
    let click_x = ox + (ESC_LOAD_LIST_RECT.x + 20.0) * s;
    let click_y = oy + (ESC_LOAD_LIST_RECT.y + 2.0 * 17.0 + 8.0) * s;
    let _ = screen.handle_pointer_press(click_x, click_y, 1024.0, 768.0, &mut ptr, &mut opts, &vfs);
    match screen {
        UiScreen::EscLoad { list, .. } => assert_eq!(list.selected, 2),
        other => panic!("expected EscLoad, got {other:?}"),
    }
}

#[test]
fn front_end_list_colors_hold_scroll_esc_thumb_drag_and_hover_fixes() {
    let vfs = MemoryVfs::new();
    let mess = MessTable::empty_with_defaults();
    let mut opts = UiOptions::default();
    let tooltip = TooltipTracker::default();

    // 1. SinglePlayer: selected vs unselected colors (`MENU_TEXT_SELECTED` vs `MENU_TEXT`),
    //    hold-repeat on down/up scroll arrows, and `_ap` sprite while held.
    let mut saves_list = RetailListBox::new(116, 3, 17.0);
    saves_list.set_items((0..8).map(|i| format!("Save_{i}")).collect());
    let mut sp = UiScreen::SinglePlayer {
        driver_name: "Driver".to_owned(),
        profile_path: "Driver.pl1".to_owned(),
        saves: (0..8)
            .map(|i| SaveEntry {
                profile_path: "Driver.pl1".to_owned(),
                save_name: format!("Save_{i}"),
                thumbnail: None,
            })
            .collect(),
        list: saves_list,
        focus: SinglePlayerFocus::LoadGame,
        nav_row: 0,
        saved_sp: opts.sp,
    };
    let mut ptr = MenuPointerState::default();
    let mut dl = UiDrawList::new(LogicalCanvas::menu_800x600(), true);
    sp.draw(&mut dl, &opts, &mess, &ptr, &tooltip);
    let text_colors: Vec<(String, UiColor)> = dl
        .commands
        .iter()
        .filter_map(|c| match c {
            crate::draw_list::UiDrawCmd::Text { text, color, .. } => Some((text.clone(), *color)),
            _ => None,
        })
        .collect();
    assert!(text_colors.contains(&("Save_0".to_owned(), UiColor::MENU_TEXT_SELECTED)));
    assert!(text_colors.contains(&("Save_1".to_owned(), UiColor::MENU_TEXT)));

    // Press and hold the down arrow of SinglePlayer's scrollbar (`abot` at bottom of SP_LIST_SB_RECT)
    let down_x = SP_LIST_SB_RECT.x + 14.0;
    let down_y = SP_LIST_SB_RECT.y + SP_LIST_SB_RECT.h - 10.0;
    let _ = sp.handle_pointer_press(down_x, down_y, 800.0, 600.0, &mut ptr, &mut opts, &vfs);
    assert!(ptr.held_list_scroll.is_some());
    if let UiScreen::SinglePlayer { list, .. } = &sp {
        assert_eq!(list.scroll, 1);
    }
    // While held, `abot_ap.msk` is drawn
    let mut dl_held = UiDrawList::new(LogicalCanvas::menu_800x600(), true);
    sp.draw(&mut dl_held, &opts, &mess, &ptr, &tooltip);
    assert!(dl_held.commands.iter().any(|c| matches!(
        c,
        crate::draw_list::UiDrawCmd::Image { image, .. } if image.name == "abot_ap.msk"
    )));
    // Initial delay 220ms -> +1 row; 2 * 85ms -> +2 rows (scroll = 4)
    let _ = sp.tick_held_controls(100.0, &mut ptr, &mut opts);
    if let UiScreen::SinglePlayer { list, .. } = &sp {
        assert_eq!(list.scroll, 1);
    }
    let _ = sp.tick_held_controls(290.0, &mut ptr, &mut opts);
    if let UiScreen::SinglePlayer { list, .. } = &sp {
        assert_eq!(list.scroll, 4);
    }
    // Moving pointer off the down arrow cancels held scroll
    let _ = sp.handle_pointer_move(500.0, 500.0, 800.0, 600.0, &mut ptr, &mut opts);
    assert!(ptr.held_list_scroll.is_none());

    // 2. DriverChoice & EscSave: clicking scrollbar arrow does NOT overwrite editbox text
    let mut drv_list = RetailListBox::new(125, 3, 17.0);
    drv_list.set_items((0..6).map(|i| format!("Drv_{i}")).collect());
    let mut drv = UiScreen::DriverChoice {
        edit: RetailEditBox::new(126, "CustomTypedName", 34),
        list: drv_list,
        logo_idx: 3,
        photo_idx: 12,
        orig_logo: 3,
        orig_photo: 12,
        focus: DriverFocus::CurrentDriver,
        nav_row: 0,
    };
    let drv_down_x = DRIVER_LIST_SB_RECT.x + 14.0;
    let drv_down_y = DRIVER_LIST_SB_RECT.y + DRIVER_LIST_SB_RECT.h - 10.0;
    let _ = drv.handle_pointer_press(
        drv_down_x, drv_down_y, 800.0, 600.0, &mut ptr, &mut opts, &vfs,
    );
    if let UiScreen::DriverChoice {
        edit,
        list,
        logo_idx,
        photo_idx,
        ..
    } = &drv
    {
        assert_eq!(list.scroll, 1);
        assert_eq!(edit.text, "CustomTypedName");
        assert_eq!(*logo_idx, 3);
        assert_eq!(*photo_idx, 12);
    }

    // 3. EscSave: scrollbar thumb drag, non-overwriting arrow click, and list hover ID 117
    let mut esc_list = RetailListBox::new(117, 9, 16.5);
    esc_list.set_items((0..15).map(|i| format!("Slot_{i}")).collect());
    let mut esc_save = UiScreen::EscSave {
        profile_path: "Driver.pl1".to_owned(),
        edit: RetailEditBox::new(174, "MyNewSave", 32),
        list: esc_list,
        after_save: 0,
        focus_btn: None,
    };
    let (s, ox, oy) = esc_sidebar_transform(768.0);
    assert_eq!(
        esc_save.hovered_control_id(
            ox + (ESC_SAVE_LIST_RECT.x + 10.0) * s,
            oy + (ESC_SAVE_LIST_RECT.y + 10.0) * s,
            1024.0,
            768.0
        ),
        Some(117)
    );
    // Click down arrow -> scrolls, keeps "MyNewSave"
    let esc_down_x = ox + (ESC_SAVE_SB_RECT.x + 10.0) * s;
    let esc_down_y = oy + (ESC_SAVE_SB_RECT.y + ESC_SAVE_SB_RECT.h - 8.0) * s;
    let _ = esc_save.handle_pointer_press(
        esc_down_x, esc_down_y, 1024.0, 768.0, &mut ptr, &mut opts, &vfs,
    );
    if let UiScreen::EscSave { edit, list, .. } = &esc_save {
        assert_eq!(list.scroll, 1);
        assert_eq!(edit.text, "MyNewSave");
    }
    // Drag thumb to bottom
    let sb_scaled = scale_rect(ESC_SAVE_SB_RECT, s, ox, oy);
    let thumb_y = if let UiScreen::EscSave { list, .. } = &esc_save {
        let (_, _, tr) = list.scrollbar_rects(sb_scaled, ListScrollSkin::EscTextures, s);
        let tr = tr.expect("thumb present");
        tr.y + tr.h * 0.5
    } else {
        unreachable!()
    };
    let _ = esc_save.handle_pointer_press(
        esc_down_x, thumb_y, 1024.0, 768.0, &mut ptr, &mut opts, &vfs,
    );
    assert_eq!(ptr.dragging_list_id, Some(117));
    let _ = esc_save.handle_pointer_move(
        esc_down_x,
        sb_scaled.y + sb_scaled.h - 22.0 * s,
        1024.0,
        768.0,
        &mut ptr,
        &mut opts,
    );
    if let UiScreen::EscSave { list, .. } = &esc_save {
        assert_eq!(list.scroll, 6);
    }

    // 4. Records: only active focus sub-panel is lit, and disabled Play/Delete are not hovered
    let mut rec = UiScreen::open_records(&vfs, &mess, &opts);
    // Empty replays -> Play (145) & Delete (281) must not report hover
    assert_eq!(rec.hovered_control_id(350.0, 160.0, 800.0, 600.0), None);
    assert_eq!(rec.hovered_control_id(490.0, 300.0, 800.0, 600.0), None);
    let mut dl_rec = UiDrawList::new(LogicalCanvas::menu_800x600(), true);
    rec.draw(&mut dl_rec, &opts, &mess, &ptr, &tooltip);
    assert!(dl_rec.commands.iter().any(|c| matches!(
        c,
        crate::draw_list::UiDrawCmd::Image { image, .. } if image.name == "r\\backrcrdreplay.txr"
    )));
    assert!(!dl_rec.commands.iter().any(|c| matches!(
        c,
        crate::draw_list::UiDrawCmd::Image { image, .. } if image.name == "r\\backrcrdrec.txr"
    )));
    // Hover over Record sub-panel -> switches illumination to `r\backRcrdRec.txr`
    let _ = rec.handle_pointer_move(400.0, 400.0, 800.0, 600.0, &mut ptr, &mut opts);
    let mut dl_rec2 = UiDrawList::new(LogicalCanvas::menu_800x600(), true);
    rec.draw(&mut dl_rec2, &opts, &mess, &ptr, &tooltip);
    assert!(!dl_rec2.commands.iter().any(|c| matches!(
        c,
        crate::draw_list::UiDrawCmd::Image { image, .. } if image.name == "r\\backrcrdreplay.txr"
    )));
    assert!(dl_rec2.commands.iter().any(|c| matches!(
        c,
        crate::draw_list::UiDrawCmd::Image { image, .. } if image.name == "r\\backrcrdrec.txr"
    )));

    // 5. Disabled buttons on SinglePlayer / Graphics / Controls do not trigger active cursor hover
    let empty_sp = UiScreen::open_single_player(&vfs, "Driver", "Driver.pl1", &opts);
    assert_eq!(
        empty_sp.hovered_control_id(350.0, 370.0, 800.0, 600.0),
        None
    );
    let gfx = UiScreen::GraphicsOptions {
        saved_res: 32,
        saved_quality: 100,
        saved_detail: 100,
        saved_openkor: Box::new(opts.openkor),
        saved_cli_shadow: Box::new(opts.openkor_cli_shadow),
        selected: 0,
        scroll: 0,
    };
    // Empty space outside the graphics panel and inside the ring returns None.
    assert_eq!(gfx.hovered_control_id(200.0, 250.0, 800.0, 600.0), None);
    assert_eq!(gfx.hovered_control_id(600.0, 250.0, 800.0, 600.0), None);
    let ctrl = UiScreen::open_controls(DEFAULT_RETAIL_KEYS, DEFAULT_COMPACT_ALT_KEYS);
    assert_eq!(ctrl.hovered_control_id(270.0, 170.0, 800.0, 600.0), None);
    assert_eq!(ctrl.hovered_control_id(525.0, 170.0, 800.0, 600.0), None);

    // 6. Held track-click repeat stops at target and cancels (never reverses) if pointer crosses thumb
    let mut load_list = RetailListBox::new(116, 5, 17.0);
    load_list.set_items((0..20).map(|i| format!("Save_{i}")).collect());
    let mut esc_load = UiScreen::EscLoad {
        profile_path: "Driver.pl1".to_owned(),
        list: load_list,
        focus_btn: None,
    };
    let mut track_ptr = MenuPointerState::default();
    let sb_load = scale_rect(ESC_LOAD_SB_RECT, s, ox, oy);
    let track_x = sb_load.x + 10.0 * s;
    // Click track near bottom (below thumb at scroll=0) -> immediate +2, arms TrackDown
    let track_y = sb_load.y + sb_load.h - 30.0 * s;
    let _ = esc_load.handle_pointer_press(
        track_x,
        track_y,
        1024.0,
        768.0,
        &mut track_ptr,
        &mut opts,
        &vfs,
    );
    assert!(matches!(
        track_ptr.held_list_scroll,
        Some(HeldListScroll { step: 2, .. })
    ));
    if let UiScreen::EscLoad { list, .. } = &esc_load {
        assert_eq!(list.scroll, 2);
    }
    // Hold through initial delay (220ms) + 2 repeat ticks (170ms) -> advances monotonically
    let _ = esc_load.tick_held_controls(390.0, &mut track_ptr, &mut opts);
    let mid_scroll = match &esc_load {
        UiScreen::EscLoad { list, .. } => list.scroll,
        _ => unreachable!(),
    };
    assert!(mid_scroll > 2, "expected track hold to repeat downward");
    // Move pointer upward across the thumb -> cancels held_list_scroll instead of reversing
    let _ = esc_load.handle_pointer_move(
        track_x,
        sb_load.y + 22.0 * s,
        1024.0,
        768.0,
        &mut track_ptr,
        &mut opts,
    );
    assert_eq!(track_ptr.held_list_scroll, None);
    // Even if wheel scrolls past target during a TrackDown hold, next tick never reverses
    track_ptr.held_list_scroll = Some(HeldListScroll::with_target(116, 2, 4));
    let _ = esc_load.tick_held_controls(300.0, &mut track_ptr, &mut opts);
    if let UiScreen::EscLoad { list, .. } = &esc_load {
        assert_eq!(list.scroll, mid_scroll);
    }
    assert_eq!(track_ptr.held_list_scroll, None);

    // 7. Records keyboard Up/Down restores Replay focus after leaving film_edit
    let mut rec_list = RetailListBox::new(149, 6, 17.5);
    rec_list.set_items(vec!["RepA".to_owned(), "RepB".to_owned()]);
    let mut rec_kb = UiScreen::Records {
        replays: vec![("RepA".to_owned(), None), ("RepB".to_owned(), None)],
        list: rec_list,
        record_enabled: false,
        film_edit: RetailEditBox::new(148, "film", 34),
        focus: RecordsFocus::Record,
        notice: None,
    };
    let mut drv_name = "Driver".to_owned();
    let mut prof_name = "Driver.pl1".to_owned();
    let mut k = DEFAULT_RETAIL_KEYS;
    let mut ak = DEFAULT_COMPACT_ALT_KEYS;
    let _ = rec_kb.handle_nav(
        Some(UiKey::Down),
        0,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv_name,
        &mut prof_name,
        &mut k,
        &mut ak,
    );
    match rec_kb {
        UiScreen::Records { list, focus, .. } => {
            assert_eq!(list.selected, 1);
            assert_eq!(focus, RecordsFocus::Replay);
        }
        _ => unreachable!(),
    }
}

#[test]
fn full_keyboard_and_gamepad_nav_across_menus() {
    let vfs = MemoryVfs::new();
    let mess = MessTable::empty_with_defaults();
    let mut opts = UiOptions::default();
    let mut drv = "Driver".to_owned();
    let mut prof = "Driver.pl1".to_owned();
    let mut k = DEFAULT_RETAIL_KEYS;
    let mut ak = DEFAULT_COMPACT_ALT_KEYS;

    // 1. SinglePlayer: adjust mode, traffic slider, and start_car via Down/Right
    let mut sp = UiScreen::open_single_player(&vfs, &drv, &prof, &opts);
    let orig_arcade = opts.sp.arcade;
    let orig_traffic = opts.sp.traffic;
    let _ = sp.handle_nav(
        Some(UiKey::Down),
        0,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    let _ = sp.handle_nav(
        Some(UiKey::Right),
        0,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    assert_ne!(opts.sp.arcade, orig_arcade);
    let _ = sp.handle_nav(
        Some(UiKey::Down),
        0,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    let _ = sp.handle_nav(
        Some(UiKey::Right),
        0,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    assert_eq!(opts.sp.traffic, (orig_traffic + 5).clamp(0, 100));

    // 2. GraphicsOptions: cycle Preset header and step MSAA / Render Scale via keyboard
    let mut gfx = UiScreen::GraphicsOptions {
        saved_res: 32,
        saved_quality: 50,
        saved_detail: 50,
        saved_openkor: Box::new(opts.openkor),
        saved_cli_shadow: Box::new(opts.openkor_cli_shadow),
        selected: 0,
        scroll: 0,
    };
    opts.gfx_res_flag = 32;
    opts.gfx_quality = 50;
    let _ = gfx.handle_nav(
        Some(UiKey::Right),
        0,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    assert_eq!(opts.openkor.preset, crate::GraphicsPreset::Low);
    assert_eq!(opts.openkor.render_scale_pct, 75);
    let _ = gfx.handle_nav(
        Some(UiKey::Down),
        0,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    let _ = gfx.handle_nav(
        Some(UiKey::Right),
        0,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    assert_eq!(opts.openkor.msaa_samples, 2);
    assert_eq!(opts.openkor.preset, crate::GraphicsPreset::Custom);

    // 3. DriverChoice: Tab to logo/photo and cycle via Right
    let mut dc = UiScreen::open_driver_choice(&vfs, &drv, &opts);
    let orig_logo = match &dc {
        UiScreen::DriverChoice { logo_idx, .. } => *logo_idx,
        _ => unreachable!(),
    };
    let _ = dc.handle_nav(
        Some(UiKey::Tab),
        0,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    let _ = dc.handle_nav(
        Some(UiKey::Right),
        0,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    if let UiScreen::DriverChoice { logo_idx, .. } = &dc {
        assert_eq!(*logo_idx, (orig_logo + 1) % 8);
    }

    // 4. Records: Enter launches PlayReplay when Replay panel focused
    let mut rec_list = RetailListBox::new(149, 6, 17.5);
    rec_list.set_items(vec!["MyFilm".to_owned()]);
    let mut rec = UiScreen::Records {
        replays: vec![("MyFilm".to_owned(), None)],
        list: rec_list,
        record_enabled: false,
        film_edit: RetailEditBox::new(148, "film", 34),
        focus: RecordsFocus::Replay,
        notice: None,
    };
    let acts = rec.handle_nav(
        Some(UiKey::Enter),
        0,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    assert!(
        acts.iter()
            .any(|a| matches!(a, UiAction::PlayReplay { replay_name } if replay_name == "MyFilm"))
    );

    // 5. EscLoad: Tab -> focus Load/Delete/Back and confirm Back returns to EscMenu
    let mut load_list = RetailListBox::new(116, 11, 17.0);
    load_list.set_items(vec!["SaveA".to_owned()]);
    let mut el = UiScreen::EscLoad {
        profile_path: prof.clone(),
        list: load_list,
        focus_btn: None,
    };
    let _ = el.handle_nav(
        Some(UiKey::Tab),
        0,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    let _ = el.handle_nav(
        Some(UiKey::Tab),
        0,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    let _ = el.handle_nav(
        Some(UiKey::Tab),
        0,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    let _ = el.handle_nav(
        Some(UiKey::Enter),
        0,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    assert!(matches!(el, UiScreen::EscMenu { .. }));

    // 6. Controls device switching (142/143), gamepad button capture, duplicate clearing & SaveGamepadBindings
    let mut ctrl = UiScreen::open_controls_with_devices(
        DEFAULT_RETAIL_KEYS,
        DEFAULT_COMPACT_ALT_KEYS,
        vec!["Keyboard".to_owned(), "Xbox Pad".to_owned()],
        DEFAULT_GAMEPAD_KEYS,
    );
    // Prev (142) disabled at device_idx=0, Next (143) enabled
    assert_eq!(ctrl.hovered_control_id(270.0, 170.0, 800.0, 600.0), None);
    assert_eq!(
        ctrl.hovered_control_id(525.0, 170.0, 800.0, 600.0),
        Some(143)
    );
    let mut ptr = MenuPointerState::default();
    let _ = ctrl.handle_pointer_press(525.0, 170.0, 800.0, 600.0, &mut ptr, &mut opts, &vfs);
    let _ = ctrl.handle_pointer_release(
        525.0, 170.0, 800.0, 600.0, &mut ptr, &mut opts, &vfs, &mess, &mut drv, &mut prof, &mut k,
        &mut ak,
    );
    assert_eq!(
        ctrl.hovered_control_id(270.0, 170.0, 800.0, 600.0),
        Some(142)
    );
    assert_eq!(ctrl.hovered_control_id(525.0, 170.0, 800.0, 600.0), None);
    // Start capturing row 0 (Steer Left, action 1) and bind gamepad button 1 (was Horn action 21)
    let _ = ctrl.handle_nav(
        Some(UiKey::Enter),
        0,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    assert!(ctrl.bind_gamepad_button(1));
    if let UiScreen::Controls { pad_keys, .. } = &ctrl {
        assert_eq!(pad_keys[1], 1);
        assert_eq!(pad_keys[21], -1, "duplicate gamepad button must be cleared");
    }
    // Tab commits SaveGamepadBindings
    let acts = ctrl.handle_nav(
        Some(UiKey::Tab),
        0,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    assert!(acts.iter().any(|a| matches!(
        a,
        UiAction::SaveGamepadBindings { device_name, button_keys, .. }
            if device_name == "Xbox Pad" && button_keys[1] == 1 && button_keys[21] == -1
    )));

    // 5. DriverChoice: Down from name field steps to Logo (does not scroll list); clicking edit_r
    //    after tabbing away restores nav_row = 0 so typing works; deleting down to 1 clamps nav_row.
    let mut dc_list = RetailListBox::new(126, 6, 18.0);
    dc_list.set_items(vec!["Alpha".to_owned(), "Beta".to_owned()]);
    let mut dc = UiScreen::DriverChoice {
        edit: RetailEditBox::new(125, "Alpha", 20),
        list: dc_list,
        logo_idx: 0,
        photo_idx: 0,
        orig_logo: 0,
        orig_photo: 0,
        focus: DriverFocus::CurrentDriver,
        nav_row: 0,
    };
    let _ = dc.handle_nav(
        Some(UiKey::Down),
        0,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    assert!(matches!(
        dc,
        UiScreen::DriverChoice { nav_row: 1, ref edit, .. } if !edit.focused && edit.text == "Alpha"
    ));
    let mut ptr = MenuPointerState::default();
    let _ = dc.handle_pointer_press(330.0, 275.0, 800.0, 600.0, &mut ptr, &mut opts, &vfs);
    assert!(matches!(
        dc,
        UiScreen::DriverChoice { nav_row: 0, ref edit, .. } if edit.focused
    ));
    // Gamepad NextTab reaches Delete (row 4), Confirm deletes down to 1 and clamps nav_row off 4
    for _ in 0..4 {
        let _ = dc.handle_nav(
            None,
            0,
            Some(GamepadNav::NextTab),
            None,
            &mut opts,
            &vfs,
            &mess,
            &mut drv,
            &mut prof,
            &mut k,
            &mut ak,
        );
    }
    assert!(matches!(dc, UiScreen::DriverChoice { nav_row: 4, .. }));
    let _ = dc.handle_nav(
        None,
        0,
        Some(GamepadNav::Confirm),
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    assert!(matches!(
        dc,
        UiScreen::DriverChoice { nav_row: 3, ref list, .. } if list.items.len() == 1
    ));

    // 6. EscLoad: deleting the last save while focused on Delete (1) clamps focus_btn to Back (2).
    let mut el_list = RetailListBox::new(117, 6, 18.0);
    el_list.set_items(vec!["OnlySave".to_owned()]);
    let mut el = UiScreen::EscLoad {
        profile_path: "DRIVER.pl1".to_owned(),
        list: el_list,
        focus_btn: Some(1),
    };
    let _ = el.handle_nav(
        Some(UiKey::Enter),
        0,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    assert!(matches!(
        el,
        UiScreen::EscLoad { focus_btn: Some(2), ref list, .. } if list.items.is_empty()
    ));
}

#[test]
fn retail_multiplayer_screens_flow_and_draw_commands() {
    let vfs = MemoryVfs::new();
    let mess = MessTable::empty_with_defaults();
    let mut opts = UiOptions::default();
    let mut drv = "Host".to_owned();
    let mut prof = "Host.pl1".to_owned();
    let mut k = DEFAULT_RETAIL_KEYS;
    let mut ak = [0u8; 47];
    let ptr = MenuPointerState::default();
    let tip = TooltipTracker::default();

    // 1. MainMenu -> Multiplayer -> cycle vehicle/color -> MpHost -> MpPopup::HostLobby.
    let mut screen = UiScreen::open_multiplayer(&opts);
    let mut dl = UiDrawList::new(LogicalCanvas::menu_800x600(), true);
    screen.draw(&mut dl, &opts, &mess, &ptr, &tip);
    assert!(dl.commands.iter().any(|c| matches!(
        c,
        UiDrawCmd::Image { image, .. } if image.name == "n\\backmult.txr"
    )));
    assert!(dl.commands.iter().any(|c| matches!(
        c,
        UiDrawCmd::Image { image, .. } if image.name == "n\\peter0.msk"
    )));

    let mut acts = Vec::new();
    screen.activate_button_id(120, &mut opts, &vfs, &mess, &mut drv, &mut prof, &mut acts);
    screen.activate_button_id(122, &mut opts, &vfs, &mess, &mut drv, &mut prof, &mut acts);
    assert_eq!(opts.mp.selected_vehicle, 1);
    assert_eq!(opts.mp.selected_color, 1);

    // Open MpHost ("Create" = 119).
    screen.activate_button_id(119, &mut opts, &vfs, &mess, &mut drv, &mut prof, &mut acts);
    assert!(matches!(screen, UiScreen::MpHost { .. }));
    let mut dl_host = UiDrawList::new(LogicalCanvas::menu_800x600(), true);
    screen.draw(&mut dl_host, &opts, &mess, &ptr, &tip);
    assert!(dl_host.commands.iter().any(|c| matches!(
        c,
        UiDrawCmd::Image { image, .. } if image.name == "h\\backhost.txr"
    )));

    // Configure Truckball + Start Host (124) -> MpPopup::HostLobby + UiAction::MpStartHost.
    opts.mp.race_type = 2;
    screen.activate_button_id(124, &mut opts, &vfs, &mess, &mut drv, &mut prof, &mut acts);
    assert!(matches!(
        screen,
        UiScreen::MpPopup {
            kind: MpPopupKind::HostLobby { .. },
            ..
        }
    ));
    assert!(acts.iter().any(|a| matches!(
        a,
        UiAction::MpStartHost { options } if options.race_type == 2
    )));

    // Host clicks Start (157) -> UiAction::MpLaunchGame.
    acts.clear();
    screen.activate_button_id(157, &mut opts, &vfs, &mess, &mut drv, &mut prof, &mut acts);
    assert_eq!(acts, vec![UiAction::MpLaunchGame]);

    // 2. Join flow: Multiplayer -> Join (118) -> MpPopup::Address -> OK (1) -> ClientConnecting.
    opts.mp.use_ip_address = true;
    let mut join_screen = UiScreen::open_multiplayer(&opts);
    acts.clear();
    join_screen.activate_button_id(118, &mut opts, &vfs, &mess, &mut drv, &mut prof, &mut acts);
    assert!(matches!(
        join_screen,
        UiScreen::MpPopup {
            kind: MpPopupKind::Address { .. },
            ..
        }
    ));
    if let UiScreen::MpPopup {
        kind: MpPopupKind::Address { edit },
        ..
    } = &mut join_screen
    {
        edit.text = "127.0.0.1".to_owned();
    }
    join_screen.activate_button_id(1, &mut opts, &vfs, &mess, &mut drv, &mut prof, &mut acts);
    assert!(matches!(
        join_screen,
        UiScreen::MpPopup {
            kind: MpPopupKind::ClientConnecting { .. },
            ..
        }
    ));
    assert_eq!(
        acts,
        vec![UiAction::MpStartJoin {
            use_ip_address: true,
            address: "127.0.0.1".to_owned(),
            selected_vehicle: opts.mp.selected_vehicle,
            selected_color: opts.mp.selected_color,
        }]
    );

    // 3. MpConnect host overlay draws BackConnect.txr and emits MpStartRace / MpReturnToMainMenu.
    let mut conn = UiScreen::open_mp_connect(
        true,
        vec![("Host".to_owned(), true), ("Client".to_owned(), false)],
    );
    let mut dl_conn = UiDrawList::new(LogicalCanvas::full_viewport(1024, 768), false);
    conn.draw(&mut dl_conn, &opts, &mess, &ptr, &tip);
    assert!(dl_conn.commands.iter().any(|c| matches!(
        c,
        UiDrawCmd::Image { image, .. } if image.name == "m_16\\backconnect.txr"
    )));
    acts.clear();
    conn.activate_button_id(
        MP_CONNECT_BTN_START,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut acts,
    );
    assert_eq!(acts, vec![UiAction::MpStartRace]);
    assert_eq!(conn, UiScreen::InGame);

    // 4. MpEscMenu omits Save/Load and emits MpRestartRace / MpReturnToMainMenu.
    let mut mp_esc = UiScreen::MpEscMenu {
        selected: 0,
        is_host: true,
    };
    assert!(!mp_esc.is_esc_modal());
    let _ = mp_esc.handle_nav(
        Some(UiKey::Escape),
        0x1B,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    assert_eq!(mp_esc, UiScreen::InGame);
}

#[test]
fn unified_scrollable_graphics_menu_main_ring_esc_mp_and_four_inputs() {
    use crate::{GraphicsPreset, OPENKOR_INI_PATH, OpenKorGraphicsOrigin};
    use openkor_vfs::Vfs;

    let vfs = MemoryVfs::new();
    let mess = MessTable::default();
    let mut opts = UiOptions {
        supported_msaa_mask: 0b101, // 1x & 4x only (no 2x)
        ..UiOptions::default()
    };
    let mut ptr = MenuPointerState::default();
    let tip = TooltipTracker::default();
    let mut drv = "Driver".to_owned();
    let mut prof = "Driver.pl1".to_owned();
    let mut k = DEFAULT_RETAIL_KEYS;
    let mut ak = DEFAULT_COMPACT_ALT_KEYS;
    let mut acts = Vec::new();

    // 1. Open Graphics directly from Main Menu ring (`CMD_GRAPHICS`).
    let mut screen = UiScreen::default();
    screen.activate_main_cmd(
        CMD_GRAPHICS,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
        &mut acts,
    );
    assert!(matches!(screen, UiScreen::GraphicsOptions { .. }));
    assert!(screen.is_front_end());
    assert!(!screen.is_esc_modal());

    // Esc without edits returns to MainMenu without writing openkor.ini or emitting actions.
    let noop_cancel = screen.handle_nav(
        Some(UiKey::Escape),
        0x1B,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    assert!(noop_cancel.is_empty());
    assert!(vfs.stat(OPENKOR_INI_PATH).is_err());
    assert!(matches!(screen, UiScreen::MainMenu { .. }));

    // Re-open Graphics for editing tests.
    screen.activate_main_cmd(
        CMD_GRAPHICS,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
        &mut acts,
    );
    assert!(matches!(screen, UiScreen::GraphicsOptions { .. }));

    // Draws m\back_main.txr, LOAD.RES arrows/scrollbar, c\def, and g\canc.
    let mut dl_fe = UiDrawList::new(LogicalCanvas::menu_800x600(), true);
    screen.draw(&mut dl_fe, &opts, &mess, &ptr, &tip);
    assert!(dl_fe.commands.iter().any(|c| matches!(
        c,
        UiDrawCmd::Image { image, .. } if image.name == "m\\back_main.txr"
    )));
    assert!(dl_fe.commands.iter().any(|c| matches!(
        c,
        UiDrawCmd::Image { image, .. } if image.name.starts_with("atop_")
    )));
    assert!(dl_fe.commands.iter().any(|c| matches!(
        c,
        UiDrawCmd::Image { image, .. } if image.name.starts_with("c\\def_")
    )));
    assert!(dl_fe.commands.iter().any(|c| matches!(
        c,
        UiDrawCmd::Image { image, .. } if image.name.starts_with("g\\canc_")
    )));

    // Mouse wheel scrolls list down and up cleanly.
    screen.handle_wheel(-1.0);
    assert!(matches!(
        screen,
        UiScreen::GraphicsOptions { scroll: 1, .. }
    ));
    screen.handle_wheel(-1.0);
    assert!(matches!(
        screen,
        UiScreen::GraphicsOptions { scroll: 2, .. }
    ));
    screen.handle_wheel(1.0);
    screen.handle_wheel(1.0);
    assert!(matches!(
        screen,
        UiScreen::GraphicsOptions { scroll: 0, .. }
    ));

    // Keyboard: step preset Classic -> Low -> Medium -> High, then step MSAA (4x -> 1x on 0b101 mask).
    for _ in 0..3 {
        let _ = screen.handle_nav(
            Some(UiKey::Right),
            0,
            None,
            None,
            &mut opts,
            &vfs,
            &mess,
            &mut drv,
            &mut prof,
            &mut k,
            &mut ak,
        );
    }
    assert_eq!(opts.openkor.preset, GraphicsPreset::High);
    assert_eq!(opts.openkor.msaa_samples, 4);
    assert!(opts.openkor.no_lod);
    assert_eq!(opts.openkor.draw_distance_pct, 150);
    assert!(vfs.stat(OPENKOR_INI_PATH).is_ok());

    // Move down through all 15 rows (scrolling past visible 7) to row 14 (Interpolation) and toggle.
    for _ in 0..15 {
        let _ = screen.handle_nav(
            Some(UiKey::Down),
            0,
            None,
            None,
            &mut opts,
            &vfs,
            &mess,
            &mut drv,
            &mut prof,
            &mut k,
            &mut ak,
        );
    }
    assert!(matches!(
        screen,
        UiScreen::GraphicsOptions {
            selected: 15,
            scroll: 8,
            ..
        }
    ));
    let interp_acts = screen.handle_nav(
        None,
        0,
        Some(GamepadNav::Right),
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    assert!(!opts.openkor.render_interpolation);
    assert!(matches!(
        interp_acts.as_slice(),
        [UiAction::SetPresentationPacing {
            render_interpolation: false,
            ..
        }]
    ));

    // Retail Cancel (`g\canc` / Esc) rolls back changes to pre-entry snapshot!
    let _ = screen.handle_nav(
        Some(UiKey::Escape),
        0x1B,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    assert!(matches!(
        screen,
        UiScreen::MainMenu {
            selected_ring: 0,
            ..
        }
    ));
    assert_eq!(opts.openkor.preset, GraphicsPreset::Classic);
    assert!(opts.openkor.render_interpolation);

    // 2. Singleplayer EscMenu opens OpenKorGraphics (index 8) with frozen backdrop (`is_esc_modal`).
    let mut esc = UiScreen::EscMenu { selected: 8 };
    let _ = esc.handle_nav(
        Some(UiKey::Enter),
        0x0D,
        None,
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    assert!(matches!(
        esc,
        UiScreen::OpenKorGraphics {
            return_to: OpenKorGraphicsOrigin::EscMenu,
            ..
        }
    ));
    assert!(esc.is_esc_modal());
    assert!(!esc.is_front_end());

    // Hit-test & click Preset right arrow on wide 1920x1080 FullViewport (verifies `cw` plumbing).
    let layout = super::graphics_panel::GraphicsPanelLayout::compute(
        super::graphics_panel::GraphicsPanelMode::InGameModal,
        1920.0,
        1080.0,
    );
    let prx = layout.preset_right.x + layout.preset_right.w * 0.5;
    let pry = layout.preset_right.y + layout.preset_right.h * 0.5;
    let pbx = layout.preset_box.x + layout.preset_box.w * 0.5;
    let pby = layout.preset_box.y + layout.preset_box.h * 0.5;
    assert_eq!(
        esc.hovered_control_id(pbx, pby, 1920.0, 1080.0),
        Some(super::graphics_panel::ID_GFX_PRESET_BOX)
    );
    assert_eq!(
        esc.hovered_control_id(prx, pry, 1920.0, 1080.0),
        Some(super::graphics_panel::ID_GFX_PRESET_RIGHT)
    );
    let click_acts = esc.handle_pointer_press(prx, pry, 1920.0, 1080.0, &mut ptr, &mut opts, &vfs);
    assert_eq!(opts.openkor.preset, GraphicsPreset::Low);
    assert!(matches!(
        click_acts.as_slice(),
        [UiAction::SetOpenKorGraphics {
            preset: GraphicsPreset::Low,
            ..
        }]
    ));

    // Dragging the scrollbar thumb smoothly scrolls down to max_scroll and back up to 0.
    let thumb0 = layout.thumb_rect(0);
    let tx = thumb0.x + thumb0.w * 0.5;
    let ty_top = thumb0.y + thumb0.h * 0.5;
    let ty_bot = layout.sb_track.y + layout.sb_track.h - 2.0;
    let _ = esc.handle_pointer_press(tx, ty_top, 1920.0, 1080.0, &mut ptr, &mut opts, &vfs);
    assert_eq!(
        ptr.dragging_list_id,
        Some(super::graphics_panel::ID_GFX_SCROLL_TRACK)
    );
    let _ = esc.handle_pointer_move(tx, ty_bot, 1920.0, 1080.0, &mut ptr, &mut opts);
    assert!(matches!(esc, UiScreen::OpenKorGraphics { scroll: 19, .. }));
    let _ = esc.handle_pointer_move(tx, ty_top, 1920.0, 1080.0, &mut ptr, &mut opts);
    assert!(matches!(esc, UiScreen::OpenKorGraphics { scroll: 0, .. }));

    // Row 4 ("Освещение: Классика / Кластерное") toggles clustered_lighting and switches preset to Custom.
    assert!(opts.openkor.clustered_lighting);
    assert_eq!(opts.openkor.shadows, crate::ShadowQuality::Low);
    assert_eq!(opts.openkor.reflections, crate::ReflectionQuality::Low);
    let (_, _, _, r4_right) = layout.row_rects(4);
    let r4_acts = esc.handle_pointer_press(
        r4_right.x + r4_right.w * 0.5,
        r4_right.y + r4_right.h * 0.5,
        1920.0,
        1080.0,
        &mut ptr,
        &mut opts,
        &vfs,
    );
    assert!(!opts.openkor.clustered_lighting);
    assert_eq!(opts.openkor.preset, GraphicsPreset::Custom);
    assert!(matches!(
        r4_acts.as_slice(),
        [UiAction::SetOpenKorGraphics {
            preset: GraphicsPreset::Custom,
            clustered_lighting: false,
            shadows: crate::ShadowQuality::Low,
            reflections: crate::ReflectionQuality::Low,
            ..
        }]
    ));

    // Row 5 ("Тени") steps ShadowQuality (Low -> Medium), switches preset to Custom, emits atomic SetOpenKorGraphics, and never writes TRUCK.INI.
    let (_, _, _, r5_right) = layout.row_rects(5);
    let r5_acts = esc.handle_pointer_press(
        r5_right.x + r5_right.w * 0.5,
        r5_right.y + r5_right.h * 0.5,
        1920.0,
        1080.0,
        &mut ptr,
        &mut opts,
        &vfs,
    );
    assert_eq!(opts.openkor.shadows, crate::ShadowQuality::Medium);
    assert_eq!(opts.openkor.preset, GraphicsPreset::Custom);
    assert!(matches!(
        r5_acts.as_slice(),
        [UiAction::SetOpenKorGraphics {
            preset: GraphicsPreset::Custom,
            shadows: crate::ShadowQuality::Medium,
            reflections: crate::ReflectionQuality::Low,
            ..
        }]
    ));

    // Row 6 ("Отражения") steps ReflectionQuality (Low -> Medium), switches preset to Custom, emits atomic SetOpenKorGraphics, and never writes TRUCK.INI.
    let (_, _, _, r6_right) = layout.row_rects(6);
    let r6_acts = esc.handle_pointer_press(
        r6_right.x + r6_right.w * 0.5,
        r6_right.y + r6_right.h * 0.5,
        1920.0,
        1080.0,
        &mut ptr,
        &mut opts,
        &vfs,
    );
    assert_eq!(opts.openkor.reflections, crate::ReflectionQuality::Medium);
    assert_eq!(opts.openkor.preset, GraphicsPreset::Custom);
    assert!(matches!(
        r6_acts.as_slice(),
        [UiAction::SetOpenKorGraphics {
            preset: GraphicsPreset::Custom,
            shadows: crate::ShadowQuality::Medium,
            reflections: crate::ReflectionQuality::Medium,
            ..
        }]
    ));
    // Scroll down by 3 using the down button so rows 7 (Bloom), 8 (AO), 9 (FXAA) are visible at slots 4, 5, 6 and toggle them.
    let _ = esc.handle_pointer_release(
        r6_right.x + r6_right.w * 0.5,
        r6_right.y + r6_right.h * 0.5,
        1920.0,
        1080.0,
        &mut ptr,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    let sd_x = layout.sb_down.x + layout.sb_down.w * 0.5;
    let sd_y = layout.sb_down.y + layout.sb_down.h * 0.5;
    for _ in 0..3 {
        let _ = esc.handle_pointer_press(sd_x, sd_y, 1920.0, 1080.0, &mut ptr, &mut opts, &vfs);
        let _ = esc.handle_pointer_release(
            sd_x, sd_y, 1920.0, 1080.0, &mut ptr, &mut opts, &vfs, &mess, &mut drv, &mut prof,
            &mut k, &mut ak,
        );
    }
    assert!(opts.openkor.bloom && !opts.openkor.ao && opts.openkor.fxaa);
    let (_, _, _, r7_right) = layout.row_rects(4); // row 7 (Bloom)
    let r7_acts = esc.handle_pointer_press(
        r7_right.x + r7_right.w * 0.5,
        r7_right.y + r7_right.h * 0.5,
        1920.0,
        1080.0,
        &mut ptr,
        &mut opts,
        &vfs,
    );
    assert!(!opts.openkor.bloom);
    assert!(matches!(
        r7_acts.as_slice(),
        [UiAction::SetOpenKorGraphics {
            bloom: false,
            ao: false,
            fxaa: true,
            ..
        }]
    ));
    let _ = esc.handle_pointer_release(
        r7_right.x + r7_right.w * 0.5,
        r7_right.y + r7_right.h * 0.5,
        1920.0,
        1080.0,
        &mut ptr,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    let (_, _, _, r8_right) = layout.row_rects(5); // row 8 (AO)
    let r8_acts = esc.handle_pointer_press(
        r8_right.x + r8_right.w * 0.5,
        r8_right.y + r8_right.h * 0.5,
        1920.0,
        1080.0,
        &mut ptr,
        &mut opts,
        &vfs,
    );
    assert_eq!(opts.openkor.ao, !cfg!(target_os = "android"));
    if !cfg!(target_os = "android") {
        assert!(matches!(
            r8_acts.as_slice(),
            [UiAction::SetOpenKorGraphics {
                bloom: false,
                ao: true,
                fxaa: true,
                ..
            }]
        ));
    } else {
        assert!(r8_acts.is_empty());
    }
    let _ = esc.handle_pointer_release(
        r8_right.x + r8_right.w * 0.5,
        r8_right.y + r8_right.h * 0.5,
        1920.0,
        1080.0,
        &mut ptr,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    let (_, _, _, r9_right) = layout.row_rects(6); // row 9 (FXAA)
    let r9_acts = esc.handle_pointer_press(
        r9_right.x + r9_right.w * 0.5,
        r9_right.y + r9_right.h * 0.5,
        1920.0,
        1080.0,
        &mut ptr,
        &mut opts,
        &vfs,
    );
    assert!(!opts.openkor.fxaa);
    assert!(matches!(
        r9_acts.as_slice(),
        [UiAction::SetOpenKorGraphics {
            bloom: false,
            fxaa: false,
            ..
        }]
    ));
    let _ = esc.handle_pointer_release(
        r9_right.x + r9_right.w * 0.5,
        r9_right.y + r9_right.h * 0.5,
        1920.0,
        1080.0,
        &mut ptr,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );

    // Scroll all the way to the bottom (`scroll = 13`) so rows 15..=19 are visible at slots 2..=6.
    for _ in 0..10 {
        let _ = esc.handle_pointer_press(sd_x, sd_y, 1920.0, 1080.0, &mut ptr, &mut opts, &vfs);
        let _ = esc.handle_pointer_release(
            sd_x, sd_y, 1920.0, 1080.0, &mut ptr, &mut opts, &vfs, &mess, &mut drv, &mut prof,
            &mut k, &mut ak,
        );
    }
    assert!(matches!(esc, UiScreen::OpenKorGraphics { scroll: 13, .. }));
    assert!(opts.openkor.atmospheric_fog && opts.openkor.tire_smoke);
    assert!(!opts.openkor.unified_zoom);
    assert_eq!(opts.openkor.map_line_width_pct, 100);
    assert_eq!(opts.openkor.map_icon_scale_pct, 100);

    // Row 15 (slot 2): "Атмосферный туман" toggles atmospheric_fog -> Custom.
    let (_, _, _, r15_right) = layout.row_rects(2);
    let r15_acts = esc.handle_pointer_press(
        r15_right.x + r15_right.w * 0.5,
        r15_right.y + r15_right.h * 0.5,
        1920.0,
        1080.0,
        &mut ptr,
        &mut opts,
        &vfs,
    );
    assert!(!opts.openkor.atmospheric_fog);
    assert_eq!(opts.openkor.preset, GraphicsPreset::Custom);
    assert!(matches!(
        r15_acts.as_slice(),
        [UiAction::SetOpenKorGraphics {
            atmospheric_fog: false,
            tire_smoke: true,
            ..
        }]
    ));

    // Row 16 (slot 3): "Дым от шин" toggles tire_smoke -> Custom.
    let (_, _, _, r16_right) = layout.row_rects(3);
    let r16_acts = esc.handle_pointer_press(
        r16_right.x + r16_right.w * 0.5,
        r16_right.y + r16_right.h * 0.5,
        1920.0,
        1080.0,
        &mut ptr,
        &mut opts,
        &vfs,
    );
    assert!(!opts.openkor.tire_smoke);
    assert!(matches!(
        r16_acts.as_slice(),
        [UiAction::SetOpenKorGraphics {
            atmospheric_fog: false,
            tire_smoke: false,
            ..
        }]
    ));

    // Switch preset back to High so we verify rows 17..=19 preserve preset.
    let _ = esc.handle_pointer_press(prx, pry, 1920.0, 1080.0, &mut ptr, &mut opts, &vfs);
    opts.openkor.preset = GraphicsPreset::High;

    // Row 17 (slot 4): "Единый зум (Home/End)" toggles unified_zoom while preserving preset.
    let (_, _, _, r17_right) = layout.row_rects(4);
    let r17_acts = esc.handle_pointer_press(
        r17_right.x + r17_right.w * 0.5,
        r17_right.y + r17_right.h * 0.5,
        1920.0,
        1080.0,
        &mut ptr,
        &mut opts,
        &vfs,
    );
    assert!(opts.openkor.unified_zoom);
    assert_eq!(opts.openkor.preset, GraphicsPreset::High);
    assert!(matches!(
        r17_acts.as_slice(),
        [UiAction::SetOpenKorDisplayHudPolish {
            unified_zoom: true,
            zoom_xpyramid_centi: 160,
            map_line_width_pct: 100,
            map_icon_scale_pct: 100,
        }]
    ));

    // Row 18 (slot 5): "Толщина дорог карты" steps 100% -> 125% while preserving preset.
    let (_, _, _, r18_right) = layout.row_rects(5);
    let r18_acts = esc.handle_pointer_press(
        r18_right.x + r18_right.w * 0.5,
        r18_right.y + r18_right.h * 0.5,
        1920.0,
        1080.0,
        &mut ptr,
        &mut opts,
        &vfs,
    );
    assert_eq!(opts.openkor.map_line_width_pct, 125);
    assert_eq!(opts.openkor.preset, GraphicsPreset::High);
    assert!(matches!(
        r18_acts.as_slice(),
        [UiAction::SetOpenKorDisplayHudPolish {
            unified_zoom: true,
            map_line_width_pct: 125,
            map_icon_scale_pct: 100,
            ..
        }]
    ));

    // Row 19 (slot 6): "Масштаб иконок карты" steps 100% -> 125% while preserving preset.
    let (_, _, _, r19_right) = layout.row_rects(6);
    let r19_acts = esc.handle_pointer_press(
        r19_right.x + r19_right.w * 0.5,
        r19_right.y + r19_right.h * 0.5,
        1920.0,
        1080.0,
        &mut ptr,
        &mut opts,
        &vfs,
    );
    assert_eq!(opts.openkor.map_icon_scale_pct, 125);
    assert_eq!(opts.openkor.preset, GraphicsPreset::High);
    assert!(matches!(
        r19_acts.as_slice(),
        [UiAction::SetOpenKorDisplayHudPolish {
            unified_zoom: true,
            map_line_width_pct: 125,
            map_icon_scale_pct: 125,
            ..
        }]
    ));

    // Front-end GraphicsOptions reset (`c\def`) and `CMD_CANCEL` rollback must emit polish actions cleanly.
    let mut fe = UiScreen::GraphicsOptions {
        selected: 0,
        scroll: 0,
        saved_res: opts.gfx_res_flag,
        saved_quality: opts.gfx_quality,
        saved_detail: opts.gfx_detail,
        saved_openkor: Box::new(opts.openkor),
        saved_cli_shadow: Box::new(opts.openkor_cli_shadow),
    };
    let fe_layout = super::graphics_panel::GraphicsPanelLayout::compute(
        super::graphics_panel::GraphicsPanelMode::FrontEnd,
        800.0,
        600.0,
    );
    let def_btn = fe_layout.def_btn.unwrap();
    let dx = def_btn.rect.x + def_btn.rect.w * 0.5;
    let dy = def_btn.rect.y + def_btn.rect.h * 0.5;
    let _ = fe.handle_pointer_press(dx, dy, 800.0, 600.0, &mut ptr, &mut opts, &vfs);
    let def_acts = fe.handle_pointer_release(
        dx, dy, 800.0, 600.0, &mut ptr, &mut opts, &vfs, &mess, &mut drv, &mut prof, &mut k,
        &mut ak,
    );
    assert!(!opts.openkor.unified_zoom);
    assert_eq!(opts.openkor.map_line_width_pct, 100);
    assert_eq!(opts.openkor.map_icon_scale_pct, 100);
    assert!(def_acts.iter().any(|a| matches!(
        a,
        UiAction::SetOpenKorDisplayHudPolish {
            unified_zoom: false,
            zoom_xpyramid_centi: 160,
            map_line_width_pct: 100,
            map_icon_scale_pct: 100,
        }
    )));
    let canc_btn = fe_layout.canc_btn.unwrap();
    let cx = canc_btn.rect.x + canc_btn.rect.w * 0.5;
    let cy = canc_btn.rect.y + canc_btn.rect.h * 0.5;
    let _ = fe.handle_pointer_press(cx, cy, 800.0, 600.0, &mut ptr, &mut opts, &vfs);
    let canc_acts = fe.handle_pointer_release(
        cx, cy, 800.0, 600.0, &mut ptr, &mut opts, &vfs, &mess, &mut drv, &mut prof, &mut k,
        &mut ak,
    );
    assert!(opts.openkor.unified_zoom);
    assert_eq!(opts.openkor.map_line_width_pct, 125);
    assert_eq!(opts.openkor.map_icon_scale_pct, 125);
    assert!(canc_acts.iter().any(|a| matches!(
        a,
        UiAction::SetOpenKorDisplayHudPolish {
            unified_zoom: true,
            map_line_width_pct: 125,
            map_icon_scale_pct: 125,
            ..
        }
    )));
    assert!(vfs.stat("TRUCK.INI").is_err());
    let _ = esc.handle_pointer_release(
        tx, ty_top, 1920.0, 1080.0, &mut ptr, &mut opts, &vfs, &mess, &mut drv, &mut prof, &mut k,
        &mut ak,
    );
    assert_eq!(ptr.dragging_list_id, None);

    // Back button press+release returns cleanly to EscMenu { selected: 8 }.
    let br = layout.back_rect.unwrap();
    let bx = br.x + br.w * 0.5;
    let by = br.y + br.h * 0.5;
    let _ = esc.handle_pointer_press(bx, by, 1920.0, 1080.0, &mut ptr, &mut opts, &vfs);
    let _ = esc.handle_pointer_release(
        bx, by, 1920.0, 1080.0, &mut ptr, &mut opts, &vfs, &mess, &mut drv, &mut prof, &mut k,
        &mut ak,
    );
    assert_eq!(esc, UiScreen::EscMenu { selected: 8 });

    // 3. Multiplayer MpEscMenu opens OpenKorGraphics without freezing world (`!is_esc_modal`).
    let mp_count = mp_esc_buttons(false).len();
    let mut mp_esc = UiScreen::MpEscMenu {
        selected: mp_count,
        is_host: false,
    };
    let _ = mp_esc.handle_nav(
        None,
        0,
        Some(GamepadNav::Confirm),
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    assert!(matches!(
        mp_esc,
        UiScreen::OpenKorGraphics {
            return_to: OpenKorGraphicsOrigin::MpEscMenu { is_host: false },
            ..
        }
    ));
    assert!(!mp_esc.is_esc_modal());
    assert!(!mp_esc.is_front_end());
    let _ = mp_esc.handle_nav(
        None,
        0,
        Some(GamepadNav::Cancel),
        None,
        &mut opts,
        &vfs,
        &mess,
        &mut drv,
        &mut prof,
        &mut k,
        &mut ak,
    );
    assert_eq!(
        mp_esc,
        UiScreen::MpEscMenu {
            selected: mp_count,
            is_host: false
        }
    );
}

#[test]
fn graphics_panel_row1_auto_render_scale_label_and_stepping() {
    let vfs = MemoryVfs::new();
    let mut opts = UiOptions::default();
    opts.openkor
        .apply_preset(crate::GraphicsPreset::High, 0b111);
    assert_eq!(opts.openkor.render_scale_pct, crate::RENDER_SCALE_PCT_AUTO);
    let (lbl, val) = super::graphics_panel::row_label_and_value(1, &opts);
    assert_eq!(lbl, "Масштаб рендера");
    assert_eq!(val, "Авто");

    let mut esc = UiScreen::OpenKorGraphics {
        selected: 0,
        scroll: 0,
        return_to: OpenKorGraphicsOrigin::EscMenu,
    };
    let mut ptr = MenuPointerState::default();
    let layout = super::graphics_panel::GraphicsPanelLayout::compute(
        super::graphics_panel::GraphicsPanelMode::InGameModal,
        1920.0,
        1080.0,
    );
    let (_, r1_left, _, r1_right) = layout.row_rects(1);

    // Step forward: Auto (0) -> 50%
    let acts_fwd = esc.handle_pointer_press(
        r1_right.x + r1_right.w * 0.5,
        r1_right.y + r1_right.h * 0.5,
        1920.0,
        1080.0,
        &mut ptr,
        &mut opts,
        &vfs,
    );
    assert_eq!(opts.openkor.render_scale_pct, 50);
    assert_eq!(
        super::graphics_panel::row_label_and_value(1, &opts).1,
        "50%"
    );
    assert!(matches!(
        acts_fwd.as_slice(),
        [UiAction::SetOpenKorGraphics {
            auto_render_scale: false,
            render_scale,
            ..
        }] if (*render_scale - 0.50).abs() < 1e-4
    ));

    // Step backward: 50% -> Auto (0)
    let acts_back = esc.handle_pointer_press(
        r1_left.x + r1_left.w * 0.5,
        r1_left.y + r1_left.h * 0.5,
        1920.0,
        1080.0,
        &mut ptr,
        &mut opts,
        &vfs,
    );
    assert_eq!(opts.openkor.render_scale_pct, crate::RENDER_SCALE_PCT_AUTO);
    assert_eq!(
        super::graphics_panel::row_label_and_value(1, &opts).1,
        "Авто"
    );
    assert!(matches!(
        acts_back.as_slice(),
        [UiAction::SetOpenKorGraphics {
            auto_render_scale: true,
            ..
        }]
    ));
}

#[test]
fn graphics_panel_row25_collision_solver_toggles_clears_shadow_and_resets_default() {
    let vfs = MemoryVfs::new();
    let mut opts = UiOptions::default();
    assert_eq!(
        opts.openkor.collision_solver,
        crate::CollisionPhysicsMode::Modern
    );
    assert_eq!(
        super::graphics_panel::row_label_and_value(25, &opts),
        ("Физика столкн.", "Современная".to_owned())
    );

    // Simulate active CLI override shadowing disk Modern.
    opts.openkor_cli_shadow
        .override_collision_solver(&mut opts.openkor, crate::CollisionPhysicsMode::Classic);
    assert!(opts.openkor_cli_shadow.collision_solver.is_some());
    assert_eq!(
        super::graphics_panel::row_label_and_value(25, &opts).1,
        "Классическая"
    );

    // Manual toggle in UI clears CLI shadow, toggles back to Modern, and emits dedicated action.
    let mut acts = Vec::new();
    super::graphics_panel::step_graphics_row(25, 1, &mut opts, &vfs, &mut acts);
    assert_eq!(
        opts.openkor.collision_solver,
        crate::CollisionPhysicsMode::Modern
    );
    assert!(opts.openkor_cli_shadow.collision_solver.is_none());
    assert_eq!(
        acts,
        vec![UiAction::SetOpenKorCollisionSolver(
            crate::CollisionPhysicsMode::Modern
        )]
    );
    assert!(openkor_vfs::Vfs::read(&vfs, "TRUCK.INI").is_err());

    // Toggle to Classic, then hit "ПО УМОЛЧАНИЮ" -> resets to Modern and emits action.
    acts.clear();
    super::graphics_panel::step_graphics_row(25, 1, &mut opts, &vfs, &mut acts);
    assert_eq!(
        opts.openkor.collision_solver,
        crate::CollisionPhysicsMode::Classic
    );
    acts.clear();
    super::graphics_panel::reset_graphics_defaults(&mut opts, &vfs, &mut acts);
    assert_eq!(
        opts.openkor.collision_solver,
        crate::CollisionPhysicsMode::Modern
    );
    assert!(acts.contains(&UiAction::SetOpenKorCollisionSolver(
        crate::CollisionPhysicsMode::Modern
    )));
}
