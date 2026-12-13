//! Pure-Rust application shell (`winit` + `gilrs`) for `OpenKOR`.
//!
//! Provides a step-driven, Android- and macOS-compatible event loop (`AppDelegate`,
//! `run_app`, `run_headless`), keyboard/CP1251/IME/mouse translation,
//! unified controller/wheel/FFB mixing (`GamepadManager`, `FfbMixer`), 4:3 letterbox
//! viewport math, monotonic/repeating window timers, and frame pacing.

#![forbid(unsafe_code)]

pub mod event;
pub mod gamepad;
pub mod interactive;
pub mod keymap;
pub mod lifecycle;
pub mod live_game;
pub mod movie_player;
pub mod runtime;
pub mod timers;
pub mod viewport;

pub use winit;

pub use event::{
    AppEvent, AppTouchPhase, KeyCode, Modifiers, MouseButton, StepAction, TouchEvent, WindowRole,
};
pub use gamepad::{
    FfbCommand, FfbMixer, FfbType, GamepadManager, JoyInfo, JoyState, MAX_FFB_EFFECTS,
    MAX_GAMEPADS, VirtualGamepad, dpad_to_pov, scale_axis_with_deadzone,
};
pub use interactive::{AdaptiveSleepMargin, InteractiveGameApp, classify_fullscreen_hotkey};
pub use keymap::{
    extract_text_input, is_free_cam_blocked_key, keycode_to_simple_vk, keycode_to_vk,
    normalize_winit_keycode, translate_key_char, unicode_to_cp1251_strict, winit_key_to_vk,
    winit_physical_to_keycode,
};
pub use lifecycle::{AppLifecycleState, LifecycleMachine};
pub use live_game::{
    FIXED_SIM_DT_SECS, FreeCamState, LiveGameConfig, LiveGameSession, LiveWorldRenderer,
    MAX_STEP_DT_SECS, PresentationPacing, build_live_weather_params, extract_camera_yaw,
};
pub use movie_player::{MovieMode, MoviePlayer, MovieStepOutcome, resolve_movie_vfs_path};
pub use runtime::{
    AppConfig, AppContext, AppDelegate, AppError, WindowConfig, run_app, run_app_with_event_loop,
    run_headless,
};
pub use timers::{DueTimer, FramePacer, MonotonicClock, TimerScheduler};
pub use viewport::{RectI32, ViewportState, letterbox_rect, native_aspect};

/// Builds a case-insensitive [`openkor_vfs::Vfs`] rooted at writable `game_dir`, optionally wrapped
/// with read-only `mod_dirs` via [`openkor_vfs::OverlayVfs`] where later entries take higher priority.
///
/// Fails closed if any path in `mod_dirs` does not exist or is not a directory.
pub fn build_layered_host_vfs(
    game_dir: &std::path::Path,
    mod_dirs: &[std::path::PathBuf],
) -> Result<std::sync::Arc<dyn openkor_vfs::Vfs>, String> {
    let base: std::sync::Arc<dyn openkor_vfs::Vfs> =
        std::sync::Arc::new(openkor_vfs::HostFs::with_root(game_dir));
    if mod_dirs.is_empty() {
        return Ok(base);
    }
    let mut overlays: Vec<std::sync::Arc<dyn openkor_vfs::Vfs>> =
        Vec::with_capacity(mod_dirs.len());
    for dir in mod_dirs.iter().rev() {
        if !dir.is_dir() {
            return Err(format!(
                "--mod-dir path does not exist or is not a directory: {}",
                dir.display()
            ));
        }
        overlays.push(std::sync::Arc::new(openkor_vfs::HostFs::with_root(dir)));
    }
    Ok(std::sync::Arc::new(openkor_vfs::OverlayVfs::new(
        overlays, base,
    )))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::build_layered_host_vfs;

    fn temp_dir(tag: &str) -> PathBuf {
        static ID: AtomicU64 = AtomicU64::new(1);
        let d = std::env::temp_dir().join(format!(
            "openkor_app_vfs_{tag}_{}_{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn build_layered_host_vfs_stacks_last_wins_and_rejects_invalid_mod_dirs() {
        let root = temp_dir("layers");
        let base = root.join("base");
        let mod1 = root.join("mod1");
        let mod2 = root.join("mod2");
        let not_a_dir = root.join("file.txt");
        std::fs::create_dir_all(&base).unwrap();
        std::fs::create_dir_all(&mod1).unwrap();
        std::fs::create_dir_all(&mod2).unwrap();
        std::fs::write(&not_a_dir, b"x").unwrap();

        std::fs::write(base.join("a.txt"), b"base").unwrap();
        std::fs::write(mod1.join("a.txt"), b"mod1").unwrap();
        std::fs::write(mod2.join("a.txt"), b"mod2").unwrap();
        std::fs::write(mod1.join("b.txt"), b"mod1-b").unwrap();

        // No mod dirs -> direct HostFs over base.
        let vfs0 = build_layered_host_vfs(&base, &[]).unwrap();
        assert_eq!(vfs0.read("a.txt").unwrap(), b"base");

        // Last mod dir wins on read; writes always go to base.
        let vfs = build_layered_host_vfs(&base, &[mod1.clone(), mod2.clone()]).unwrap();
        assert_eq!(vfs.read("A.TXT").unwrap(), b"mod2");
        assert_eq!(vfs.read("B.TXT").unwrap(), b"mod1-b");
        vfs.write_atomic("save.pl1", b"saved").unwrap();
        assert_eq!(std::fs::read(base.join("save.pl1")).unwrap(), b"saved");
        assert!(!mod1.join("save.pl1").exists());
        assert!(!mod2.join("save.pl1").exists());

        // Nonexistent or regular-file mod dir fails closed.
        assert!(build_layered_host_vfs(&base, &[root.join("missing")]).is_err());
        assert!(build_layered_host_vfs(&base, &[not_a_dir]).is_err());

        let _ = std::fs::remove_dir_all(&root);
    }
}
