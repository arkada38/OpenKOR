use std::sync::Arc;

use openkor_formats::cp1251::encode_cp1251;
use openkor_oracle::rec::ReplaySession;
use openkor_vfs::{MemoryVfs, Vfs};

use crate::pl1_save::Pl1SaveEntryName;

use super::menu_shell::{
    VK_ESCAPE, VK_F1, VK_F2, VK_F3, VK_F4, VK_PAUSE, WM_KEYDOWN, WM_LBUTTONDOWN, WM_LBUTTONUP,
    WM_SYSKEYDOWN,
};
use super::*;

#[test]
fn menu_shell_hitboxes_match_short_drive_and_ai_traffic_sequences() {
    let vfs: Arc<dyn Vfs> = Arc::new(MemoryVfs::new());
    let mut host = NativeWorldHost::new(Arc::clone(&vfs));
    let mut shell = HeadlessMenuShell::default();

    // Populate synthetic 11-save list matching DRIVER.pl1 order.
    let names = [
        "First",
        "Mafia",
        "QSAVE",
        "Circle",
        "Second",
        "Б.СОХР",
        "Прицеп",
        "Граница",
        "Прицеп2",
        "Прицеп3",
        "Helicopter",
    ];
    let entries: Vec<Pl1SaveEntryName> = names
        .iter()
        .map(|&s| Pl1SaveEntryName {
            cp1251: encode_cp1251(s),
            utf8: s.to_owned(),
        })
        .collect();

    shell.screen = MenuScreen::SinglePlayer {
        saves: entries.clone(),
        scroll_pos: 0,
        selected: 0,
        drag_part: -1,
        btn_down: 0,
    };

    // Test `short_drive.rec` scroll (9 draws) -> row 2 -> index 10 ("Helicopter") -> Load
    assert_eq!(
        shell.process_event(
            RecEvent {
                msg: WM_LBUTTONDOWN,
                x: 338,
                y: 453,
                key: 0
            },
            &mut host
        ),
        None
    );
    for _ in 0..9 {
        shell.tick_execute();
    }
    shell.process_event(
        RecEvent {
            msg: WM_LBUTTONUP,
            x: 338,
            y: 453,
            key: 0,
        },
        &mut host,
    );
    shell.process_event(
        RecEvent {
            msg: WM_LBUTTONDOWN,
            x: 373,
            y: 447,
            key: 0,
        },
        &mut host,
    );
    shell.process_event(
        RecEvent {
            msg: WM_LBUTTONUP,
            x: 373,
            y: 447,
            key: 0,
        },
        &mut host,
    );
    shell.process_event(
        RecEvent {
            msg: WM_LBUTTONDOWN,
            x: 406,
            y: 381,
            key: 0,
        },
        &mut host,
    );
    let act = shell.process_event(
        RecEvent {
            msg: WM_LBUTTONUP,
            x: 406,
            y: 381,
            key: 0,
        },
        &mut host,
    );
    assert_eq!(
        act,
        Some(MenuAction::LoadSaveCp1251(encode_cp1251("Helicopter")))
    );

    // Test `ai_traffic.rec` 1px miss at (344, 454), then 7 draws at (335, 454) -> index 9 ("Прицеп3")
    shell.screen = MenuScreen::SinglePlayer {
        saves: entries,
        scroll_pos: 0,
        selected: 0,
        drag_part: -1,
        btn_down: 0,
    };
    shell.process_event(
        RecEvent {
            msg: WM_LBUTTONDOWN,
            x: 344,
            y: 454,
            key: 0,
        },
        &mut host,
    );
    for _ in 0..8 {
        shell.tick_execute();
    }
    shell.process_event(
        RecEvent {
            msg: WM_LBUTTONUP,
            x: 344,
            y: 454,
            key: 0,
        },
        &mut host,
    );
    shell.process_event(
        RecEvent {
            msg: WM_LBUTTONDOWN,
            x: 335,
            y: 454,
            key: 0,
        },
        &mut host,
    );
    for _ in 0..7 {
        shell.tick_execute();
    }
    shell.process_event(
        RecEvent {
            msg: WM_LBUTTONUP,
            x: 335,
            y: 454,
            key: 0,
        },
        &mut host,
    );
    shell.process_event(
        RecEvent {
            msg: WM_LBUTTONDOWN,
            x: 378,
            y: 444,
            key: 0,
        },
        &mut host,
    );
    shell.process_event(
        RecEvent {
            msg: WM_LBUTTONUP,
            x: 378,
            y: 444,
            key: 0,
        },
        &mut host,
    );
    shell.process_event(
        RecEvent {
            msg: WM_LBUTTONDOWN,
            x: 394,
            y: 388,
            key: 0,
        },
        &mut host,
    );
    let act2 = shell.process_event(
        RecEvent {
            msg: WM_LBUTTONUP,
            x: 394,
            y: 388,
            key: 0,
        },
        &mut host,
    );
    assert_eq!(
        act2,
        Some(MenuAction::LoadSaveCp1251(encode_cp1251("Прицеп3")))
    );
}

#[test]
fn menu_shell_hud_toggles_pause_escape_and_alt_f4() {
    let vfs: Arc<dyn Vfs> = Arc::new(MemoryVfs::new());
    let mut host = NativeWorldHost::new(vfs);
    let mut shell = HeadlessMenuShell {
        screen: MenuScreen::InGame,
        ..HeadlessMenuShell::default()
    };

    assert!(shell.is_world_ticking());

    // Digits `'9'` (`0x39`) and `'0'` (`0x30`) must NOT falsely toggle map or radio.
    for vk in [b'9' as i16, b'0' as i16, -1] {
        shell.process_event(
            RecEvent {
                msg: WM_KEYDOWN,
                x: 0,
                y: 0,
                key: vk,
            },
            &mut host,
        );
    }
    assert!(!shell.hud.map);
    assert!(!shell.hud.radio);

    // `'M'`, `'R'`, and `F1..F4` toggle their respective panels.
    for vk in [b'M' as i16, b'R' as i16, VK_F1, VK_F2, VK_F3, VK_F4] {
        shell.process_event(
            RecEvent {
                msg: WM_KEYDOWN,
                x: 0,
                y: 0,
                key: vk,
            },
            &mut host,
        );
    }
    assert!(
        shell.hud.map
            && shell.hud.radio
            && shell.hud.f1
            && shell.hud.f2
            && shell.hud.f3
            && shell.hud.f4
    );

    // `VK_PAUSE` pauses simulation; second press unpauses.
    shell.process_event(
        RecEvent {
            msg: WM_KEYDOWN,
            x: 0,
            y: 0,
            key: VK_PAUSE,
        },
        &mut host,
    );
    assert!(shell.hud.paused && !shell.is_world_ticking());
    shell.process_event(
        RecEvent {
            msg: WM_KEYDOWN,
            x: 0,
            y: 0,
            key: VK_PAUSE,
        },
        &mut host,
    );
    assert!(!shell.hud.paused && shell.is_world_ticking());

    // First `ESC` closes open HUD panels; second `ESC` opens EscMenu; third `ESC` returns to InGame.
    shell.process_event(
        RecEvent {
            msg: WM_KEYDOWN,
            x: 0,
            y: 0,
            key: VK_ESCAPE,
        },
        &mut host,
    );
    assert!(matches!(shell.screen, MenuScreen::InGame));
    assert!(!shell.hud.map && !shell.hud.radio && !shell.hud.f1);
    shell.process_event(
        RecEvent {
            msg: WM_KEYDOWN,
            x: 0,
            y: 0,
            key: VK_ESCAPE,
        },
        &mut host,
    );
    assert!(matches!(shell.screen, MenuScreen::EscMenu { .. }));
    assert!(!shell.is_world_ticking());
    shell.process_event(
        RecEvent {
            msg: WM_KEYDOWN,
            x: 0,
            y: 0,
            key: VK_ESCAPE,
        },
        &mut host,
    );
    assert!(matches!(shell.screen, MenuScreen::InGame));

    // `Alt+F4` (`WM_SYSKEYDOWN` + `VK_F4`) returns `QuitApp`.
    assert_eq!(
        shell.process_event(
            RecEvent {
                msg: WM_SYSKEYDOWN,
                x: 0,
                y: 0,
                key: VK_F4,
            },
            &mut host,
        ),
        Some(MenuAction::QuitApp)
    );
}

#[test]
fn scenario_runner_conditions_weather_sweep_held_keys_and_restart_cleanup() {
    let vfs: Arc<dyn Vfs> = Arc::new(MemoryVfs::new());
    let mut host = NativeWorldHost::new(vfs);
    let mut menu = HeadlessMenuShell {
        screen: MenuScreen::InGame,
        ..HeadlessMenuShell::default()
    };
    let mut runner = ScenarioRunner::new(ScnScript::default(), true, true, 1);

    // 1. `!police_near` and `!mafia_near` must negate to `true` even when player car is absent.
    let mut cmd = ScnCommand {
        cond: ScnCond::PoliceNear,
        b0: false,
        ..ScnCommand::default()
    };
    assert!(!runner.eval_cond(&cmd, &host, &menu));
    cmd.b0 = true;
    assert!(runner.eval_cond(&cmd, &host, &menu));
    cmd.cond = ScnCond::MafiaNear;
    assert!(runner.eval_cond(&cmd, &host, &menu));

    // 2. `HeldKey` releases automatically when `total_frames >= release_at_frame`.
    runner.press_key(i32::from(b'W'), 2, &mut host, &mut menu);
    assert_eq!(runner.held_keys.len(), 1);
    assert!(host.env.input.keys_down[b'W' as usize]);
    runner.total_frames = 2;
    runner.release_due_keys(false, &mut host);
    assert!(runner.held_keys.is_empty());
    assert!(!host.env.input.keys_down[b'W' as usize]);

    // 3. `SetWeather` and `SweepState::WeatherTime` update `wave_value` + `mix.zones[0]` and reset at `step >= 128`.
    let wcmd = ScnCommand {
        op: ScnOp::SetWeather,
        f0: 100.0,
        i0: 3,
        ..ScnCommand::default()
    };
    assert!(runner.exec_command(&wcmd, &mut host, &mut menu));
    assert!((host.world.core.weather.state.wave_value(0.0) - 1.0).abs() < 1e-4);
    assert_eq!(host.world.core.weather.mix.zones[0], 3);

    runner.sweep = SweepState::WeatherTime {
        step: 32 + 12, // zone = 2, lvl = LEVELS[3] = 1.0, hr = HOURS[0] = 6.0
        frames_per_step: 1,
        wait: 0,
    };
    runner.tick_sweep(&mut host, &mut menu);
    assert_eq!(host.world.core.weather.mix.zones[0], 2);
    assert!((host.world.core.weather.state.wave_value(0.0) - 1.0).abs() < 1e-4);
    assert!((host.world.core.weather.state.hour - 6.0).abs() < 1e-6);

    runner.sweep = SweepState::WeatherTime {
        step: 128,
        frames_per_step: 1,
        wait: 0,
    };
    runner.tick_sweep(&mut host, &mut menu);
    assert_eq!(host.world.core.weather.mix.zones[0], 0);
    assert!(host.world.core.weather.state.wave_value(0.0).abs() < 1e-4);
    assert!((host.world.core.weather.state.hour - 12.0).abs() < 1e-6);

    // 4. `RestartWrecked` runs full cleanup on tracked hazards/resources instead of leaking them.
    let _ = host.env.resources.ensure_row(1);
    let _ = host.env.resources.create_entry(1001, "aa");
    runner.tracker.hazard_rids.push(1001);
    let rcmd = ScnCommand {
        op: ScnOp::RestartWrecked,
        ..ScnCommand::default()
    };
    runner.exec_command(&rcmd, &mut host, &mut menu);
    assert!(runner.tracker.hazard_rids.is_empty());
    assert!(host.env.resources.get(1001).is_none());
}

#[test]
fn headless_session_returns_nonzero_exit_code_on_fatal_start_load_and_save_errors() {
    use openkor_oracle::rec::RecFrame;

    // Case A: `start_new_game` fails on empty VFS (missing TRUCK.INI/assets) -> exit_code == 1.
    let vfs: Arc<dyn Vfs> = Arc::new(MemoryVfs::new());
    let rec_start = vec![RecFrame {
        frame_index: 0,
        time_ms: 1000.0,
        events: vec![
            RecEvent {
                msg: WM_LBUTTONDOWN,
                x: 400,
                y: 144,
                key: 0,
            },
            RecEvent {
                msg: WM_LBUTTONUP,
                x: 400,
                y: 144,
                key: 0,
            },
        ],
    }];
    let mut sess = HeadlessSession::new(
        Arc::clone(&vfs),
        Some(ReplaySession::from_frames(rec_start)),
        None,
        HeadlessSessionConfig::default(),
    );
    sess.menu.screen = MenuScreen::SinglePlayer {
        saves: Vec::new(),
        scroll_pos: 0,
        selected: 0,
        drag_part: -1,
        btn_down: 0,
    };
    assert!(!sess.run_frame());
    assert_eq!(sess.exit_code(), 1);

    // Case B: `save_roundtrip` error on corrupt `.pl1` profile sets exit_code == 1.
    let corrupt_vfs = MemoryVfs::new();
    corrupt_vfs
        .write("DRIVER.pl1", b"not-a-valid-cfbf-file")
        .unwrap();
    let mut sess_save = HeadlessSession::new(
        Arc::new(corrupt_vfs),
        None,
        None,
        HeadlessSessionConfig {
            save_roundtrip: Some("probe".to_owned()),
            save_roundtrip_exit: true,
            ..HeadlessSessionConfig::default()
        },
    );
    sess_save.host.env.world_loaded = true;
    sess_save.menu.screen = MenuScreen::InGame;
    for _ in 0..5 {
        let _ = sess_save.run_frame();
    }
    assert!(sess_save.should_quit);
    assert_eq!(sess_save.exit_code(), 1);
}
