#![forbid(unsafe_code)]
#![allow(clippy::print_stderr)]

//! Pure-Rust interactive live driving executable (`openkor`, Stage `4d-2a`).
//!
//! Directly composes `openkor-vfs`, `openkor-world` (`NativeWorldHost`), `openkor-render` (`wgpu`),
//! `openkor-audio` (`cpal` + `symphonia`), and `openkor-app` (`winit` + `gilrs` + `LiveGameSession`)
//! with zero C++ or `legacy-ffi` dependencies.
//!
//! Usage:
//!   `cargo run --release -p openkor-app --bin openkor -- [--game-dir ..\game] [--chase] [--no-mirror] [--no-music] [--silent-audio]`
//!   `cargo run --release -p openkor-app --bin openkor -- --game-dir ..\game --profile Driver.pl1 --save quicksave`
//!   `cargo run --release -p openkor-app --bin openkor -- --game-dir ..\game --headless-frames 15 --headless-render out.ppm`
//!
//! Controls:
//!   `Arrows` / `Gamepad`: drive (`Up`=gas, `Down`=brake/reverse, `Left/Right`=steer, `Ctrl`/`Shift`=boost)
//!   `Alt+Enter` (`Option+Return`, or `Cmd+Ctrl+F` on macOS): toggle fullscreen
//!   `A/Z/X`: shift gear up/down/reverse   `Space`: starter/diff-lock   `B`: horn
//!   `V`: toggle cab/chase camera   `Home/End/Delete/PageDown`: chase zoom/orbit
//!   `H`: toggle headlights   `T`: toggle trailer hitch   `P`: pause
//!   `Ctrl+Shift+F1`: wireframe   `Ctrl+Shift+F2`: diagnostic Free Cam (`WASD` + `Q/E` + right-drag)
//!   `F3`: toggle rear-view mirror   `F4`: next music track   `F6`: toggle music   `F7`: mute
//!   `F8`: quicksave `.pl1`   `F9`: quickload `.pl1`   `Esc`: quit

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use openkor_app::{
    AppConfig, InteractiveGameApp, LiveGameConfig, LiveGameSession, WindowConfig,
    build_layered_host_vfs, run_app,
};
use openkor_render::{ReadbackFormat, ReadbackSource, RenderConfig, RenderEngine};

struct StderrLogger;

impl log::Log for StderrLogger {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        if metadata.target().starts_with("openkor") {
            metadata.level() <= log::Level::Info
        } else {
            metadata.level() <= log::Level::Warn
        }
    }

    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata()) {
            let _ = writeln!(
                std::io::stderr(),
                "[{} {}] {}",
                record.level(),
                record.target(),
                record.args()
            );
        }
    }

    fn flush(&self) {
        let _ = std::io::stderr().flush();
    }
}

static LOGGER: StderrLogger = StderrLogger;

#[derive(Debug, Clone)]
struct CliOptions {
    game_dir: Option<PathBuf>,
    mod_dirs: Vec<PathBuf>,
    width: u32,
    height: u32,
    fullscreen_override: Option<bool>,
    live: LiveGameConfig,
    skip_menu: bool,
    headless_frames: Option<u64>,
    headless_ppm: Option<PathBuf>,
}

impl Default for CliOptions {
    fn default() -> Self {
        Self {
            game_dir: None,
            mod_dirs: Vec::new(),
            width: 1280,
            height: 720,
            fullscreen_override: None,
            live: LiveGameConfig::default(),
            skip_menu: false,
            headless_frames: None,
            headless_ppm: None,
        }
    }
}

fn looks_like_retail_game_dir(dir: &Path) -> bool {
    use openkor_vfs::Vfs;
    let fs = openkor_vfs::HostFs::with_root(dir);
    fs.stat("TRUCK.INI").is_ok_and(|m| !m.is_dir) && fs.stat("COMMON").is_ok_and(|m| m.is_dir)
}

fn macos_bundle_parent_dir(exe_dir: &Path) -> Option<&Path> {
    if !exe_dir
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case("MacOS"))
    {
        return None;
    }
    let contents = exe_dir.parent()?;
    if !contents
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case("Contents"))
    {
        return None;
    }
    let bundle = contents.parent()?;
    if !bundle
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("app"))
    {
        return None;
    }
    bundle.parent()
}

fn resolve_game_dir(
    cli_game_dir: Option<PathBuf>,
    env_game_dir: Option<&std::ffi::OsStr>,
    cwd: Option<&Path>,
    exe_dir: Option<&Path>,
) -> PathBuf {
    if let Some(dir) = cli_game_dir {
        return dir;
    }
    if let Some(env_dir) = env_game_dir.filter(|v| !v.is_empty()) {
        return PathBuf::from(env_dir);
    }
    let bundle_parent = exe_dir.and_then(macos_bundle_parent_dir);
    for candidate in [cwd, exe_dir, bundle_parent].into_iter().flatten() {
        if looks_like_retail_game_dir(candidate) {
            return candidate.to_path_buf();
        }
    }
    PathBuf::from("../game")
}

fn parse_cli() -> Result<CliOptions, String> {
    parse_cli_from(std::env::args().skip(1))
}

fn parse_cli_from<I>(iter: I) -> Result<CliOptions, String>
where
    I: IntoIterator<Item = String>,
{
    let mut opts = CliOptions::default();
    let mut args = iter.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--game-dir" => {
                opts.game_dir = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| "--game-dir requires a path".to_owned())?,
                ));
            }
            "--mod-dir" => {
                opts.mod_dirs.push(PathBuf::from(
                    args.next()
                        .ok_or_else(|| "--mod-dir requires a path".to_owned())?,
                ));
            }
            "--driver" => {
                opts.live.driver_name = args
                    .next()
                    .ok_or_else(|| "--driver requires a name".to_owned())?;
            }
            "--profile" => {
                opts.live.profile_path = Some(
                    args.next()
                        .ok_or_else(|| "--profile requires a .pl1 path".to_owned())?,
                );
            }
            "--save" => {
                opts.live.save_name = Some(
                    args.next()
                        .ok_or_else(|| "--save requires a save entry name".to_owned())?,
                );
            }
            "--width" => {
                let v = args
                    .next()
                    .ok_or_else(|| "--width requires an integer".to_owned())?;
                opts.width = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --width: {v}"))?
                    .clamp(64, 4096);
            }
            "--height" => {
                let v = args
                    .next()
                    .ok_or_else(|| "--height requires an integer".to_owned())?;
                opts.height = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --height: {v}"))?
                    .clamp(64, 4096);
            }
            "--fullscreen" => opts.fullscreen_override = Some(true),
            "--windowed" => opts.fullscreen_override = Some(false),
            "--vsync" => opts.live.vsync_override = Some(true),
            "--no-vsync" => opts.live.vsync_override = Some(false),
            "--max-fps" => {
                let v = args
                    .next()
                    .ok_or_else(|| "--max-fps requires an integer (0..=1000)".to_owned())?;
                let cap = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --max-fps: {v}"))?
                    .min(1000);
                opts.live.max_fps_override = Some(cap);
            }
            "--no-interp" => opts.live.render_interpolation_override = Some(false),
            "--lockstep" => opts.live.lockstep_60hz = true,
            "--msaa" => {
                let v = args
                    .next()
                    .ok_or_else(|| "--msaa requires a sample count (1, 2, or 4)".to_owned())?;
                let samples = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --msaa: {v} (expected 1, 2, or 4)"))?;
                if !matches!(samples, 1 | 2 | 4) {
                    return Err(format!("invalid --msaa: {v} (expected 1, 2, or 4)"));
                }
                opts.live.msaa_samples_override = Some(samples);
            }
            "--render-scale" => {
                let v = args
                    .next()
                    .ok_or_else(|| "--render-scale requires a float in 0.50..=1.50".to_owned())?;
                let scale = v
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --render-scale: {v} (expected 0.50..=1.50)"))?;
                if !scale.is_finite()
                    || !(openkor_render::RENDER_SCALE_MIN..=openkor_render::RENDER_SCALE_MAX)
                        .contains(&scale)
                {
                    return Err(format!(
                        "invalid --render-scale: {v} (expected {:.2}..={:.2})",
                        openkor_render::RENDER_SCALE_MIN,
                        openkor_render::RENDER_SCALE_MAX
                    ));
                }
                opts.live.render_scale_override = Some(scale);
            }
            "--no-lod" => opts.live.no_lod_override = Some(true),
            "--lod" => opts.live.no_lod_override = Some(false),
            "--shadows" => {
                let v = args.next().ok_or_else(|| {
                    "--shadows requires one of: off, low, medium, high, ultra".to_owned()
                })?;
                let parsed = match v.trim().to_ascii_lowercase().as_str() {
                    "off" => openkor_ui::ShadowQuality::Off,
                    "low" => openkor_ui::ShadowQuality::Low,
                    "medium" => openkor_ui::ShadowQuality::Medium,
                    "high" => openkor_ui::ShadowQuality::High,
                    "ultra" => openkor_ui::ShadowQuality::Ultra,
                    _ => {
                        return Err(format!(
                            "invalid --shadows: {v} (expected off, low, medium, high, or ultra)"
                        ));
                    }
                };
                opts.live.shadows_override = Some(parsed);
            }
            "--reflections" => {
                let v = args.next().ok_or_else(|| {
                    "--reflections requires one of: off, low, medium, high, ultra".to_owned()
                })?;
                let parsed = match v.trim().to_ascii_lowercase().as_str() {
                    "off" => openkor_ui::ReflectionQuality::Off,
                    "low" => openkor_ui::ReflectionQuality::Low,
                    "medium" => openkor_ui::ReflectionQuality::Medium,
                    "high" => openkor_ui::ReflectionQuality::High,
                    "ultra" => openkor_ui::ReflectionQuality::Ultra,
                    _ => {
                        return Err(format!(
                            "invalid --reflections: {v} (expected off, low, medium, high, or ultra)"
                        ));
                    }
                };
                opts.live.reflections_override = Some(parsed);
            }
            "--bloom" | "--ao" | "--fxaa" => {
                let flag = arg.as_str();
                let v = args
                    .next()
                    .ok_or_else(|| format!("{flag} requires on or off"))?;
                let parsed = match v.trim().to_ascii_lowercase().as_str() {
                    "on" | "1" | "true" => true,
                    "off" | "0" | "false" => false,
                    _ => {
                        return Err(format!(
                            "invalid {flag}: {v} (expected on, off, 1, 0, true, or false)"
                        ));
                    }
                };
                match flag {
                    "--bloom" => opts.live.bloom_override = Some(parsed),
                    "--ao" => opts.live.ao_override = Some(parsed),
                    _ => opts.live.fxaa_override = Some(parsed),
                }
            }
            "--collision-solver" => {
                let v = args.next().ok_or_else(|| {
                    "--collision-solver requires one of: modern, classic".to_owned()
                })?;
                let parsed =
                    openkor_ui::CollisionPhysicsMode::from_ini_str(&v).ok_or_else(|| {
                        format!("invalid --collision-solver: {v} (expected modern or classic)")
                    })?;
                opts.live.collision_solver_override = Some(parsed);
            }
            "--chase" => opts.live.start_chase_camera = true,
            "--skip-menu" => opts.skip_menu = true,
            "--no-mirror" => opts.live.show_mirror = false,
            "--no-music" => opts.live.music_enabled = false,
            "--no-movies" => opts.live.enable_movies = false,
            "--silent-audio" => opts.live.silent_audio = true,
            "--mp-port" => {
                let v = args
                    .next()
                    .ok_or_else(|| "--mp-port requires a UDP port (1..=65535)".to_owned())?;
                let port = v
                    .parse::<u16>()
                    .map_err(|_| format!("invalid --mp-port: {v}"))?;
                if port == 0 {
                    return Err("--mp-port must be in 1..=65535".to_owned());
                }
                opts.live.mp_port = port;
            }
            "--mp-send-rate" => {
                let v = args
                    .next()
                    .ok_or_else(|| "--mp-send-rate requires an integer Hz (0..=240)".to_owned())?;
                let hz = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --mp-send-rate: {v}"))?;
                if hz > 240 {
                    return Err("--mp-send-rate must be in 0..=240".to_owned());
                }
                opts.live.mp_send_rate_hz = hz;
            }
            "--headless-frames" => {
                let v = args
                    .next()
                    .ok_or_else(|| "--headless-frames requires an integer".to_owned())?;
                opts.headless_frames = Some(
                    v.parse::<u64>()
                        .map_err(|_| format!("invalid --headless-frames: {v}"))?,
                );
            }
            "--headless-render" => {
                opts.headless_ppm =
                    Some(PathBuf::from(args.next().ok_or_else(|| {
                        "--headless-render requires an output .ppm path".to_owned()
                    })?));
            }
            "-h" | "--help" => {
                let _ = writeln!(
                    std::io::stderr(),
                    "openkor --game-dir <path> [--mod-dir <path> ...] [--driver NAME] [--profile FILE.pl1 --save NAME] [--width W --height H] [--fullscreen|--windowed] [--vsync|--no-vsync] [--max-fps N] [--lockstep] [--no-interp] [--msaa 1|2|4] [--render-scale 0.50..1.50] [--no-lod|--lod] [--shadows off|low|medium|high|ultra] [--reflections off|low|medium|high|ultra] [--bloom on|off] [--ao on|off] [--fxaa on|off] [--chase] [--skip-menu] [--no-mirror] [--no-music] [--no-movies] [--silent-audio] [--mp-port PORT] [--mp-send-rate HZ] [--headless-frames N --headless-render out.ppm]"
                );
                return Err(String::new());
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(opts)
}

fn write_ppm_p6(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
    let mut file =
        std::fs::File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    write!(file, "P6\n{width} {height}\n255\n")
        .map_err(|e| format!("write header {}: {e}", path.display()))?;
    let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
    for px in rgba.as_chunks::<4>().0 {
        rgb.push(px[0]);
        rgb.push(px[1]);
        rgb.push(px[2]);
    }
    file.write_all(&rgb)
        .map_err(|e| format!("write pixels {}: {e}", path.display()))
}

fn run_headless_capture(mut opts: CliOptions, game_dir: &Path) -> Result<(), String> {
    opts.live.silent_audio = true;
    opts.live.music_enabled = false;
    let frames = opts.headless_frames.unwrap_or(15).max(1);
    let vfs = build_layered_host_vfs(game_dir, &opts.mod_dirs)?;
    let mut session =
        LiveGameSession::open(vfs, opts.live).map_err(|e| format!("open LiveGameSession: {e}"))?;

    let cfg = RenderConfig {
        width: opts.width,
        height: opts.height,
        msaa_samples: session.msaa_samples(),
        render_scale: session.render_scale(),
        auto_render_scale: session.auto_render_scale(),
        ..RenderConfig::default()
    };
    let mut engine =
        RenderEngine::new_offscreen(cfg).map_err(|e| format!("init offscreen wgpu: {e}"))?;
    session.sync_msaa_from_engine(&engine);

    for _ in 0..frames {
        session.step_one_fixed_frame();
    }
    let batches = session
        .render(&mut engine, 1.0)
        .map_err(|e| format!("render offscreen frame: {e}"))?;

    if let Some(ppm_path) = opts.headless_ppm.as_deref() {
        let mut rgba = vec![0u8; (opts.width as usize) * (opts.height as usize) * 4];
        engine
            .readback(
                ReadbackSource::Scene,
                None,
                &mut rgba,
                opts.width,
                opts.height,
                (opts.width * 4) as usize,
                ReadbackFormat::Rgba8,
            )
            .map_err(|e| format!("readback pixels: {e}"))?;
        write_ppm_p6(ppm_path, opts.width, opts.height, &rgba)?;
        log::info!(
            "openkor: headless captured {}x{} after {frames} frames ({batches} batches) -> {}",
            opts.width,
            opts.height,
            ppm_path.display()
        );
    } else {
        log::info!("openkor: headless stepped {frames} frames ({batches} batches)");
    }

    session.shutdown(Some(&mut engine));
    Ok(())
}

fn main() -> ExitCode {
    let _ = log::set_logger(&LOGGER);
    log::set_max_level(log::LevelFilter::Info);

    let mut opts = match parse_cli() {
        Ok(o) => o,
        Err(msg) if msg.is_empty() => return ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("openkor: {msg}");
            return ExitCode::from(2);
        }
    };

    let cwd = std::env::current_dir().ok();
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let env_game_dir = std::env::var_os("OPENKOR_GAME_DIR");
    let game_dir = resolve_game_dir(
        opts.game_dir.take(),
        env_game_dir.as_deref(),
        cwd.as_deref(),
        exe_dir.as_deref(),
    );

    if opts.headless_frames.is_some() || opts.headless_ppm.is_some() {
        opts.live.start_in_menu = false;
        opts.live.enable_movies = false;
        return match run_headless_capture(opts, &game_dir) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("openkor: {err}");
                ExitCode::from(1)
            }
        };
    }

    opts.live.start_in_menu =
        !opts.skip_menu && opts.live.profile_path.is_none() && opts.live.save_name.is_none();

    let vfs = match build_layered_host_vfs(&game_dir, &opts.mod_dirs) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("openkor: {err}");
            return ExitCode::from(2);
        }
    };
    let mut session = match LiveGameSession::open(vfs, opts.live) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("openkor: failed to start live session: {err}");
            return ExitCode::from(1);
        }
    };

    let initial_fullscreen = opts
        .fullscreen_override
        .unwrap_or(session.ui.options.fullscreen);
    session.set_window_fullscreen_state(initial_fullscreen);

    let app_cfg = AppConfig {
        window: WindowConfig {
            title: "OpenKOR — Hard Truck 2".to_owned(),
            width: opts.width,
            height: opts.height,
            fullscreen: initial_fullscreen,
            resizable: true,
            visible: true,
        },
        headless: false,
        fixed_headless_dt_secs: 1.0 / 60.0,
    };

    let delegate = InteractiveGameApp::new(session);
    match run_app(app_cfg, delegate) {
        Ok(code) => ExitCode::from(code.clamp(0, 255) as u8),
        Err(err) => {
            eprintln!("openkor: event loop error: {err}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<CliOptions, String> {
        parse_cli_from(args.iter().map(|s| (*s).to_owned()))
    }

    #[test]
    fn cli_pacing_flags_are_tristate_and_support_lockstep() {
        let def = parse(&[]).expect("default args");
        assert_eq!(def.live.vsync_override, None);
        assert_eq!(def.live.max_fps_override, None);
        assert_eq!(def.live.render_interpolation_override, None);
        assert!(!def.live.lockstep_60hz);

        let unlocked = parse(&["--no-vsync", "--max-fps", "144"]).expect("unlocked args");
        assert_eq!(unlocked.live.vsync_override, Some(false));
        assert_eq!(unlocked.live.max_fps_override, Some(144));
        assert_eq!(unlocked.live.render_interpolation_override, None);

        let clamped = parse(&["--vsync", "--max-fps", "9999", "--no-interp", "--lockstep"])
            .expect("clamped args");
        assert_eq!(clamped.live.vsync_override, Some(true));
        assert_eq!(clamped.live.max_fps_override, Some(1000));
        assert_eq!(clamped.live.render_interpolation_override, Some(false));
        assert!(clamped.live.lockstep_60hz);
        assert!(def.live.enable_movies);

        let no_movies = parse(&["--no-movies"]).expect("no-movies arg");
        assert!(!no_movies.live.enable_movies);

        assert_eq!(def.fullscreen_override, None);
        assert_eq!(
            parse(&["--fullscreen"])
                .expect("fullscreen arg")
                .fullscreen_override,
            Some(true)
        );
        assert_eq!(
            parse(&["--windowed"])
                .expect("windowed arg")
                .fullscreen_override,
            Some(false)
        );
        assert_eq!(
            parse(&["--fullscreen", "--windowed"])
                .expect("last flag wins")
                .fullscreen_override,
            Some(false)
        );
    }

    #[test]
    fn parse_cli_collects_repeatable_mod_dirs_in_order_and_requires_value() {
        let opts = parse_cli_from(
            [
                "--game-dir",
                "/base",
                "--mod-dir",
                "/m1",
                "--mod-dir",
                "/m2",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("parse --mod-dir");
        assert_eq!(opts.game_dir, Some(PathBuf::from("/base")));
        assert_eq!(
            opts.mod_dirs,
            vec![PathBuf::from("/m1"), PathBuf::from("/m2")]
        );
        assert!(parse_cli_from(["--mod-dir".to_owned()]).is_err());
    }

    #[test]
    fn resolve_game_dir_follows_cli_env_cwd_exe_and_fallback_order() {
        use std::ffi::OsStr;
        use std::sync::atomic::{AtomicU64, Ordering};

        static ID: AtomicU64 = AtomicU64::new(1);
        let root = std::env::temp_dir().join(format!(
            "openkor_game_dir_probe_{}_{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&root);
        let empty_dir = root.join("empty");
        let cwd_retail = root.join("cwd_retail");
        let exe_retail = root.join("exe_retail");
        std::fs::create_dir_all(&empty_dir).unwrap();
        std::fs::create_dir_all(cwd_retail.join("COMMON")).unwrap();
        std::fs::write(cwd_retail.join("TRUCK.INI"), b"[MAIN]\n").unwrap();
        // Lowercase names verify case-insensitive detection on Linux ext4.
        std::fs::create_dir_all(exe_retail.join("common")).unwrap();
        std::fs::write(exe_retail.join("truck.ini"), b"[MAIN]\n").unwrap();

        // 1. CLI --game-dir wins unconditionally.
        assert_eq!(
            resolve_game_dir(
                Some(PathBuf::from("/cli")),
                Some(OsStr::new("/env")),
                Some(&cwd_retail),
                Some(&exe_retail),
            ),
            PathBuf::from("/cli")
        );
        // 2. Non-empty OPENKOR_GAME_DIR wins over cwd/exe discovery; empty string is ignored.
        assert_eq!(
            resolve_game_dir(
                None,
                Some(OsStr::new("/env")),
                Some(&cwd_retail),
                Some(&exe_retail),
            ),
            PathBuf::from("/env")
        );
        // 3. Valid retail cwd wins over exe_dir.
        assert_eq!(
            resolve_game_dir(
                None,
                Some(OsStr::new("")),
                Some(&cwd_retail),
                Some(&exe_retail),
            ),
            cwd_retail
        );
        // 4. Valid retail exe_dir wins when cwd is not a retail game directory.
        assert_eq!(
            resolve_game_dir(None, None, Some(&empty_dir), Some(&exe_retail)),
            exe_retail
        );
        // 5. macOS .app bundle (`<game_dir>/OpenKOR.app/Contents/MacOS`) resolves to `<game_dir>`.
        let bundle_macos_dir = exe_retail
            .join("OpenKOR.app")
            .join("Contents")
            .join("MacOS");
        std::fs::create_dir_all(&bundle_macos_dir).unwrap();
        assert_eq!(
            resolve_game_dir(None, None, Some(&empty_dir), Some(&bundle_macos_dir)),
            exe_retail
        );
        // 6. Fallback to ../game when neither cwd, exe_dir, nor .app parent has retail markers.
        let non_retail_bundle = empty_dir.join("OpenKOR.app").join("Contents").join("MacOS");
        assert_eq!(
            resolve_game_dir(None, None, Some(&empty_dir), Some(&non_retail_bundle)),
            PathBuf::from("../game")
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn parse_cli_validates_mp_port_and_send_rate() {
        let opts = parse_cli_from(
            ["--mp-port", "28000", "--mp-send-rate", "60"]
                .into_iter()
                .map(str::to_owned),
        )
        .expect("valid mp args");
        assert_eq!(opts.live.mp_port, 28000);
        assert_eq!(opts.live.mp_send_rate_hz, 60);
        assert!(parse_cli_from(["--mp-port".to_owned(), "0".to_owned()]).is_err());
        assert!(parse_cli_from(["--mp-send-rate".to_owned(), "999".to_owned()]).is_err());
    }

    #[test]
    fn parse_cli_validates_render_scale_and_no_lod_flags() {
        let opts = parse_cli_from(
            ["--render-scale", "0.75", "--no-lod"]
                .into_iter()
                .map(str::to_owned),
        )
        .expect("valid render-scale and no-lod");
        assert_eq!(opts.live.render_scale_override, Some(0.75));
        assert_eq!(opts.live.no_lod_override, Some(true));

        let opts_lod = parse_cli_from(
            ["--render-scale", "1.50", "--lod"]
                .into_iter()
                .map(str::to_owned),
        )
        .expect("valid supersample and --lod");
        assert_eq!(opts_lod.live.render_scale_override, Some(1.50));
        assert_eq!(opts_lod.live.no_lod_override, Some(false));

        for bad in ["0.49", "1.51", "NaN", "inf", "abc"] {
            assert!(
                parse_cli_from(["--render-scale".to_owned(), bad.to_owned()]).is_err(),
                "--render-scale {bad} must fail closed"
            );
        }
    }

    #[test]
    fn parse_cli_validates_msaa_flag() {
        assert_eq!(
            parse(&[]).expect("default").live.msaa_samples_override,
            None
        );
        for valid in ["1", "2", "4"] {
            let parsed = parse(&["--msaa", valid]).expect("valid --msaa");
            assert_eq!(
                parsed.live.msaa_samples_override,
                Some(valid.parse().unwrap())
            );
        }
        assert!(parse(&["--msaa"]).is_err());
        assert!(parse(&["--msaa", "0"]).is_err());
        assert!(parse(&["--msaa", "3"]).is_err());
        assert!(parse(&["--msaa", "8"]).is_err());
        assert!(parse(&["--msaa", "abc"]).is_err());
    }

    #[test]
    fn parse_cli_validates_shadows_flag() {
        assert_eq!(parse(&[]).expect("default").live.shadows_override, None);
        for (arg, expected) in [
            ("off", openkor_ui::ShadowQuality::Off),
            ("low", openkor_ui::ShadowQuality::Low),
            ("MEDIUM", openkor_ui::ShadowQuality::Medium),
            ("High", openkor_ui::ShadowQuality::High),
            ("ultra", openkor_ui::ShadowQuality::Ultra),
        ] {
            let parsed = parse(&["--shadows", arg]).expect("valid --shadows");
            assert_eq!(parsed.live.shadows_override, Some(expected));
        }
        assert!(parse(&["--shadows"]).is_err());
        assert!(parse(&["--shadows", "extreme"]).is_err());
        assert!(parse(&["--shadows", "1"]).is_err());
    }

    #[test]
    fn parse_cli_validates_reflections_flag() {
        assert_eq!(parse(&[]).expect("default").live.reflections_override, None);
        for (arg, expected) in [
            ("off", openkor_ui::ReflectionQuality::Off),
            ("low", openkor_ui::ReflectionQuality::Low),
            ("MEDIUM", openkor_ui::ReflectionQuality::Medium),
            ("High", openkor_ui::ReflectionQuality::High),
            ("ultra", openkor_ui::ReflectionQuality::Ultra),
        ] {
            let parsed = parse(&["--reflections", arg]).expect("valid --reflections");
            assert_eq!(parsed.live.reflections_override, Some(expected));
        }
        assert!(parse(&["--reflections"]).is_err());
        assert!(parse(&["--reflections", "extreme"]).is_err());
        assert!(parse(&["--reflections", "1"]).is_err());
    }

    #[test]
    fn parse_cli_validates_bloom_ao_and_fxaa_flags() {
        let def = parse(&[]).expect("default");
        assert_eq!(def.live.bloom_override, None);
        assert_eq!(def.live.ao_override, None);
        assert_eq!(def.live.fxaa_override, None);
        for (arg, expected) in [
            ("on", true),
            ("OFF", false),
            ("1", true),
            ("0", false),
            ("true", true),
            ("False", false),
        ] {
            let p = parse(&["--bloom", arg, "--ao", arg, "--fxaa", arg])
                .expect("valid post-process toggle");
            assert_eq!(p.live.bloom_override, Some(expected));
            assert_eq!(p.live.ao_override, Some(expected));
            assert_eq!(p.live.fxaa_override, Some(expected));
        }
        for flag in ["--bloom", "--ao", "--fxaa"] {
            assert!(parse(&[flag]).is_err());
            assert!(parse(&[flag, "high"]).is_err());
            assert!(parse(&[flag, "maybe"]).is_err());
        }
    }

    #[test]
    fn parse_cli_validates_collision_solver_flag() {
        assert_eq!(
            parse(&[]).expect("default").live.collision_solver_override,
            None
        );
        assert_eq!(
            parse(&["--collision-solver", "modern"])
                .expect("modern")
                .live
                .collision_solver_override,
            Some(openkor_ui::CollisionPhysicsMode::Modern)
        );
        assert_eq!(
            parse(&["--collision-solver", "CLASSIC"])
                .expect("classic")
                .live
                .collision_solver_override,
            Some(openkor_ui::CollisionPhysicsMode::Classic)
        );
        assert!(parse(&["--collision-solver"]).is_err());
        assert!(parse(&["--collision-solver", "fast"]).is_err());
    }
}
