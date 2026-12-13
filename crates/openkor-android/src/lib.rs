//! Thin Android `cdylib` entry shell (`android_main`) for `OpenKOR`.
//!
//! Exports the Rust-ABI `android_main(app: AndroidApp)` symbol required by `android-activity`
//! (`game-activity`), routes `log` records to Android `logcat`, validates and mounts the
//! imported retail game directory via `HostFs`, bridges `GameTextInput` UTF-8/Cyrillic deltas
//! into `openkor-app`, and drives [`openkor_app::InteractiveGameApp`] via `winit`.
//!
//! Zero `unsafe` blocks, zero `unsafe fn`s, and zero `extern "C"` exports exist in this crate;
//! `#[allow(unsafe_code)]` is scoped exclusively to `#[unsafe(no_mangle)]` on `android_main`.

#![deny(unsafe_code)]

use std::fmt;
use std::path::{Path, PathBuf};

use openkor_app::{AppEvent, KeyCode, Modifiers};

/// Subdirectory name under Android app-private storage holding imported retail game assets.
pub const ANDROID_GAME_SUBDIR: &str = "game";

/// Errors returned while locating or validating the retail game directory on Android.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AndroidAssetError {
    /// Neither internal nor external app storage contained a valid retail directory.
    NoValidGameDir {
        checked: Vec<PathBuf>,
        details: Vec<String>,
    },
    /// A specific candidate directory is missing required retail markers.
    MissingMarkers {
        path: PathBuf,
        missing: Vec<&'static str>,
    },
}

impl fmt::Display for AndroidAssetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoValidGameDir { checked, details } => {
                write!(
                    f,
                    "no valid retail game directory found (checked {} path(s): {})",
                    checked.len(),
                    details.join("; ")
                )
            }
            Self::MissingMarkers { path, missing } => {
                write!(
                    f,
                    "{} is missing required retail marker(s): {}",
                    path.display(),
                    missing.join(", ")
                )
            }
        }
    }
}

impl std::error::Error for AndroidAssetError {}

/// Validates case-insensitively that `dir` exists and contains both retail `TRUCK.INI` (file)
/// and `COMMON` (directory).
pub fn validate_retail_game_dir(dir: &Path) -> Result<(), AndroidAssetError> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Err(AndroidAssetError::MissingMarkers {
            path: dir.to_path_buf(),
            missing: vec!["TRUCK.INI", "COMMON/"],
        });
    };
    let mut has_truck_ini = false;
    let mut has_common_dir = false;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if name_str.eq_ignore_ascii_case("TRUCK.INI")
            && entry.file_type().is_ok_and(|ft| ft.is_file())
        {
            has_truck_ini = true;
        } else if name_str.eq_ignore_ascii_case("COMMON")
            && entry.file_type().is_ok_and(|ft| ft.is_dir())
        {
            has_common_dir = true;
        }
    }
    let mut missing = Vec::new();
    if !has_truck_ini {
        missing.push("TRUCK.INI");
    }
    if !has_common_dir {
        missing.push("COMMON/");
    }
    if missing.is_empty() {
        Ok(())
    } else {
        Err(AndroidAssetError::MissingMarkers {
            path: dir.to_path_buf(),
            missing,
        })
    }
}

/// Resolves the writable retail game directory on Android.
///
/// Prefers `<internal_data_path>/game` (SAF-imported app-private storage) and falls back to
/// `<external_data_path>/game` (convenient for `adb push` developer workflows). Fails closed if
/// neither path contains valid retail markers (`TRUCK.INI` + `COMMON/`).
pub fn resolve_android_game_dir(
    internal_data_path: Option<&Path>,
    external_data_path: Option<&Path>,
) -> Result<PathBuf, AndroidAssetError> {
    let mut checked = Vec::new();
    let mut details = Vec::new();
    for base in [internal_data_path, external_data_path]
        .into_iter()
        .flatten()
    {
        let candidate = base.join(ANDROID_GAME_SUBDIR);
        checked.push(candidate.clone());
        match validate_retail_game_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(err) => details.push(err.to_string()),
        }
    }
    Err(AndroidAssetError::NoValidGameDir { checked, details })
}

/// Computes `AppEvent` deltas between a previous and current Android `GameTextInput` UTF-8 buffer.
///
/// Emits `KeyCode::Backspace` press/release pairs for removed trailing characters, `TextInput`
/// for inserted printable UTF-8 text (Latin and Cyrillic), and `KeyCode::Enter` for embedded
/// newlines (`\n`/`\r`), returning the updated buffer snapshot.
pub fn diff_text_input_state(prev: &str, curr: &str, out: &mut Vec<AppEvent>) -> String {
    if prev == curr {
        return curr.to_owned();
    }

    let common_chars = prev
        .chars()
        .zip(curr.chars())
        .take_while(|(a, b)| a == b)
        .count();
    let prev_chars = prev.chars().count();
    let removed = prev_chars.saturating_sub(common_chars);

    let mods = Modifiers::default();
    for _ in 0..removed {
        out.push(AppEvent::Key {
            code: KeyCode::Backspace,
            vk: 0x08,
            cp1251_char: 8,
            modifiers: mods,
            pressed: true,
            repeat: false,
        });
        out.push(AppEvent::Key {
            code: KeyCode::Backspace,
            vk: 0x08,
            cp1251_char: 0,
            modifiers: mods,
            pressed: false,
            repeat: false,
        });
    }

    let mut printable = String::new();
    let flush_printable = |buf: &mut String, events: &mut Vec<AppEvent>| {
        if !buf.is_empty() {
            events.push(AppEvent::TextInput(std::mem::take(buf)));
        }
    };

    for ch in curr.chars().skip(common_chars) {
        if ch == '\n' || ch == '\r' {
            flush_printable(&mut printable, out);
            out.push(AppEvent::Key {
                code: KeyCode::Enter,
                vk: 0x0D,
                cp1251_char: 13,
                modifiers: mods,
                pressed: true,
                repeat: false,
            });
            out.push(AppEvent::Key {
                code: KeyCode::Enter,
                vk: 0x0D,
                cp1251_char: 0,
                modifiers: mods,
                pressed: false,
                repeat: false,
            });
        } else if ch >= ' ' && ch != '\x7f' {
            printable.push(ch);
        }
    }
    flush_printable(&mut printable, out);

    curr.to_owned()
}

/// Stateful host-testable bridge for Android `GameTextInput` polling.
///
/// `GameActivity_setTextInputState` dispatches asynchronously to the Java UI thread, while
/// `app.text_input_state()` reads the native buffer immediately. This state machine clears the
/// buffer on deactivation (`true -> false`), and on activation (`false -> true`) snapshots any
/// still-unflushed stale text and suppresses polls matching that snapshot until the UI thread
/// completes the reset, avoiding phantom text injection or synthetic Backspaces across edit-box
/// switches and Android `Suspended`/`Resumed` transitions.
#[derive(Debug, Default)]
pub struct GameTextInputBridge {
    active: bool,
    last_text: String,
    stale_until_clear: Option<String>,
}

impl GameTextInputBridge {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            active: false,
            last_text: String::new(),
            stale_until_clear: None,
        }
    }

    /// Advances the bridge for one tick. Returns `true` if the caller should clear the native
    /// `GameTextInput` buffer (`app.set_text_input_state(TextInputState::default())`).
    pub fn poll(
        &mut self,
        wants_ime: bool,
        native_text: impl FnOnce() -> String,
        out: &mut Vec<AppEvent>,
    ) -> bool {
        if !wants_ime {
            if self.active {
                self.active = false;
                self.last_text.clear();
                self.stale_until_clear = None;
                return true;
            }
            return false;
        }

        if !self.active {
            self.active = true;
            self.last_text.clear();
            let existing = native_text();
            self.stale_until_clear = (!existing.is_empty()).then_some(existing);
            return true;
        }

        let curr = native_text();
        if let Some(stale) = self.stale_until_clear.as_deref() {
            if curr == stale {
                // Async UI-thread clear has not landed yet; ignore the stale snapshot.
                return false;
            }
            self.stale_until_clear = None;
            if curr.is_empty() {
                self.last_text.clear();
                return false;
            }
        }

        self.last_text = diff_text_input_state(&self.last_text, &curr, out);
        false
    }
}

/// Opens [`openkor_app::LiveGameSession`] in its own stack frame so the temporary `Result`
/// is popped before `android_main` enters `winit`/`wgpu` on Android's 1 MB pthread stack.
#[cfg(target_os = "android")]
#[inline(never)]
fn open_android_session(
    vfs: std::sync::Arc<dyn openkor_vfs::Vfs>,
    live_cfg: openkor_app::LiveGameConfig,
) -> Result<Box<openkor_app::LiveGameSession>, String> {
    openkor_app::LiveGameSession::open(vfs, live_cfg)
        .map(Box::new)
        .map_err(|e| e.to_string())
}

/// Android entry point invoked by `android-activity` (`GameActivity`) via Rust ABI.
#[cfg(target_os = "android")]
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub fn android_main(app: android_activity::AndroidApp) {
    use std::sync::Arc;

    use android_activity::input::TextInputState;
    use openkor_app::{
        AppConfig, InteractiveGameApp, LiveGameConfig, WindowConfig, run_app_with_event_loop,
    };
    use winit::event_loop::EventLoop;
    use winit::platform::android::EventLoopBuilderExtAndroid;

    android_logger::init_once(
        android_logger::Config::default()
            .with_max_level(log::LevelFilter::Info)
            .with_tag("openkor")
            .with_filter(
                android_logger::FilterBuilder::new()
                    .filter_level(log::LevelFilter::Warn)
                    .filter_module("openkor_android", log::LevelFilter::Info)
                    .filter_module("openkor_app", log::LevelFilter::Info)
                    .filter_module("openkor_render", log::LevelFilter::Info)
                    .filter_module("openkor_audio", log::LevelFilter::Info)
                    .filter_module("openkor_world", log::LevelFilter::Info)
                    .filter_module("openkor_ui", log::LevelFilter::Info)
                    .filter_module("openkor_net", log::LevelFilter::Info)
                    .build(),
            ),
    );

    let internal_dir = app.internal_data_path();
    let external_dir = app.external_data_path();
    let game_dir = match resolve_android_game_dir(internal_dir.as_deref(), external_dir.as_deref())
    {
        Ok(dir) => dir,
        Err(err) => {
            log::error!("openkor-android: retail game assets unavailable: {err}");
            return;
        }
    };
    log::info!(
        "openkor-android: booting retail data from {}",
        game_dir.display()
    );

    let vfs: Arc<dyn openkor_vfs::Vfs> = Arc::new(openkor_vfs::HostFs::with_root(&game_dir));
    let live_cfg = LiveGameConfig {
        start_in_menu: true,
        ..LiveGameConfig::default()
    };
    let session = match open_android_session(vfs, live_cfg) {
        Ok(s) => s,
        Err(err) => {
            log::error!("openkor-android: failed to open LiveGameSession: {err}");
            return;
        }
    };

    let ime_app = app.clone();
    let mut ime_bridge = GameTextInputBridge::new();
    let delegate =
        InteractiveGameApp::new_boxed(session).with_text_input_poller(move |active, out| {
            if ime_bridge.poll(active, || ime_app.text_input_state().text, out) {
                ime_app.set_text_input_state(TextInputState::default());
            }
        });

    let event_loop = match EventLoop::builder().with_android_app(app).build() {
        Ok(el) => el,
        Err(err) => {
            log::error!("openkor-android: failed to build Android EventLoop: {err}");
            return;
        }
    };
    let app_cfg = AppConfig {
        window: WindowConfig {
            title: "OpenKOR".to_owned(),
            fullscreen: true,
            ..WindowConfig::default()
        },
        headless: false,
        fixed_headless_dt_secs: 1.0 / 60.0,
    };

    if let Err(err) = run_app_with_event_loop(event_loop, app_cfg, delegate) {
        log::error!("openkor-android: event loop exited with error: {err}");
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        static ID: AtomicU64 = AtomicU64::new(1);
        let d = std::env::temp_dir().join(format!(
            "openkor_android_{tag}_{}_{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn populate_valid_retail_dir(dir: &Path, ini_name: &str, common_name: &str) {
        std::fs::create_dir_all(dir.join(common_name)).unwrap();
        std::fs::write(dir.join(ini_name), b"[INSTALL]\r\n").unwrap();
    }

    #[test]
    fn resolve_android_game_dir_prefers_internal_falls_back_to_external_and_fails_closed() {
        let root = temp_dir("resolve");
        let internal = root.join("internal");
        let external = root.join("external");
        std::fs::create_dir_all(&internal).unwrap();
        std::fs::create_dir_all(&external).unwrap();

        // Neither populated -> fails closed.
        let err = resolve_android_game_dir(Some(&internal), Some(&external)).unwrap_err();
        assert!(matches!(err, AndroidAssetError::NoValidGameDir { .. }));

        // External populated with lowercase names -> case-insensitive fallback succeeds.
        populate_valid_retail_dir(&external.join("game"), "truck.ini", "common");
        assert_eq!(
            resolve_android_game_dir(Some(&internal), Some(&external)).unwrap(),
            external.join("game")
        );

        // Internal populated -> takes precedence over external.
        populate_valid_retail_dir(&internal.join("game"), "TRUCK.INI", "COMMON");
        assert_eq!(
            resolve_android_game_dir(Some(&internal), Some(&external)).unwrap(),
            internal.join("game")
        );

        // Partial internal directory (missing COMMON/) -> falls back to valid external.
        std::fs::remove_dir_all(internal.join("game").join("COMMON")).unwrap();
        assert_eq!(
            resolve_android_game_dir(Some(&internal), Some(&external)).unwrap(),
            external.join("game")
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn diff_text_input_state_handles_latin_cyrillic_backspaces_and_enter() {
        let mut events = Vec::new();

        // Typing Cyrillic word into empty buffer.
        let s1 = diff_text_input_state("", "Камаз", &mut events);
        assert_eq!(s1, "Камаз");
        assert_eq!(events, vec![AppEvent::TextInput("Камаз".to_owned())]);

        // Deleting 2 characters and appending Latin suffix.
        events.clear();
        let s2 = diff_text_input_state(&s1, "Кам54", &mut events);
        assert_eq!(s2, "Кам54");
        assert_eq!(events.len(), 5); // 2x (press+release Backspace) + TextInput("54")
        assert!(matches!(
            events[0],
            AppEvent::Key {
                code: KeyCode::Backspace,
                pressed: true,
                ..
            }
        ));
        assert!(matches!(
            events[3],
            AppEvent::Key {
                code: KeyCode::Backspace,
                pressed: false,
                ..
            }
        ));
        assert_eq!(events[4], AppEvent::TextInput("54".to_owned()));

        // Embedded newline emits Enter press + release.
        events.clear();
        let s3 = diff_text_input_state(&s2, "Кам54\n", &mut events);
        assert_eq!(s3, "Кам54\n");
        assert_eq!(events.len(), 2);
        assert!(matches!(
            events[0],
            AppEvent::Key {
                code: KeyCode::Enter,
                pressed: true,
                ..
            }
        ));
        assert!(matches!(
            events[1],
            AppEvent::Key {
                code: KeyCode::Enter,
                pressed: false,
                ..
            }
        ));

        // Identical buffer emits nothing.
        events.clear();
        let s4 = diff_text_input_state(&s3, &s3, &mut events);
        assert_eq!(s4, s3);
        assert!(events.is_empty());
    }

    #[test]
    fn game_text_input_bridge_handles_async_stale_clear_and_suspend_resume() {
        let mut bridge = GameTextInputBridge::new();
        let mut events = Vec::new();

        // Activate edit box 1 with clean native buffer -> requests native clear.
        assert!(bridge.poll(true, String::new, &mut events));
        assert!(events.is_empty());

        // User types "Kamaz".
        assert!(!bridge.poll(true, || "Kamaz".to_owned(), &mut events));
        assert_eq!(events, vec![AppEvent::TextInput("Kamaz".to_owned())]);

        // Close edit box 1 -> requests native clear.
        events.clear();
        assert!(bridge.poll(false, || "Kamaz".to_owned(), &mut events));
        assert!(events.is_empty());

        // Immediately open edit box 2 while UI thread has NOT flushed "Kamaz" yet.
        assert!(bridge.poll(true, || "Kamaz".to_owned(), &mut events));
        assert!(events.is_empty());

        // Frame 2 still sees stale "Kamaz" -> ignored (must not overwrite edit box 2!).
        assert!(!bridge.poll(true, || "Kamaz".to_owned(), &mut events));
        assert!(events.is_empty());

        // Frame 3 sees "" after UI thread finishes clear -> adopts "" with zero Backspaces.
        assert!(!bridge.poll(true, String::new, &mut events));
        assert!(events.is_empty());

        // Frame 4 user types "Save2" -> emitted cleanly.
        assert!(!bridge.poll(true, || "Save2".to_owned(), &mut events));
        assert_eq!(events, vec![AppEvent::TextInput("Save2".to_owned())]);

        // Simulate Android Suspended (poller(false)) followed by Resumed with OS-cleared "".
        events.clear();
        assert!(bridge.poll(false, || "Save2".to_owned(), &mut events));
        assert!(bridge.poll(true, String::new, &mut events));
        assert!(!bridge.poll(true, String::new, &mut events));
        assert!(
            events.is_empty(),
            "suspend/resume must not emit synthetic Backspaces"
        );
    }
}
