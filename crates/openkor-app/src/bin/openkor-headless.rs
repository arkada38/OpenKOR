#![forbid(unsafe_code)]
#![allow(clippy::print_stderr, clippy::print_stdout)]

//! Pure-Rust headless oracle & declarative `.scn` scenario executable (`openkor-headless`, Stage `4d-1c`).
//!
//! Directly composes `openkor-world::scenario_runner::HeadlessSession` (`NativeWorldHost` +
//! `HeadlessMenuShell` + `ScenarioRunner`), `openkor-oracle`, and `openkor-vfs::HostFs` with zero
//! `winit`/`wgpu` startup and zero FFI. Honors all `tools/run_oracle.py` environment variables.

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use openkor_app::build_layered_host_vfs;
use openkor_oracle::rec::ReplaySession;
use openkor_oracle::scenario::{decode_scn_bytes, load_from_text};
use openkor_world::scenario_runner::{HeadlessSession, HeadlessSessionConfig, ScenarioRunner};

fn env_non_empty(key: &str) -> Option<String> {
    env::var(key).ok().filter(|s| !s.is_empty())
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct HeadlessCli {
    game_dir: PathBuf,
    mod_dirs: Vec<PathBuf>,
    collision_patches: bool,
}

fn parse_headless_cli<I>(
    iter: I,
    default_game_dir: PathBuf,
    env_mod_dirs: Option<&OsStr>,
) -> Result<HeadlessCli, String>
where
    I: IntoIterator<Item = String>,
{
    let mut game_dir = default_game_dir;
    let mut mod_dirs: Vec<PathBuf> = env_mod_dirs
        .map(|raw| {
            env::split_paths(raw)
                .filter(|p| !p.as_os_str().is_empty())
                .collect()
        })
        .unwrap_or_default();
    let mut collision_patches = false;

    let mut args = iter.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--game-dir" => {
                game_dir = PathBuf::from(
                    args.next()
                        .ok_or_else(|| "--game-dir requires a path".to_owned())?,
                );
            }
            "--mod-dir" => {
                mod_dirs.push(PathBuf::from(
                    args.next()
                        .ok_or_else(|| "--mod-dir requires a path".to_owned())?,
                ));
            }
            "--collision-patches" => {
                collision_patches = true;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(HeadlessCli {
        game_dir,
        mod_dirs,
        collision_patches,
    })
}

fn main() -> ExitCode {
    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let env_mods = env::var_os("OPENKOR_MOD_DIRS");
    let cli = match parse_headless_cli(env::args().skip(1), cwd, env_mods.as_deref()) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("[OPENKOR-HEADLESS] {err}");
            return ExitCode::from(2);
        }
    };
    let vfs = match build_layered_host_vfs(&cli.game_dir, &cli.mod_dirs) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("[OPENKOR-HEADLESS] {err}");
            return ExitCode::from(2);
        }
    };

    let replay_path = env_non_empty("OPENKOR_ORACLE_REPLAY");
    let dump_path = env_non_empty("OPENKOR_ORACLE_DUMP");
    let max_frames = env_non_empty("OPENKOR_ORACLE_MAX_FRAMES").and_then(|s| s.parse::<u64>().ok());
    let save_roundtrip = env_non_empty("OPENKOR_SAVE_ROUNDTRIP");
    let save_roundtrip_exit =
        env_non_empty("OPENKOR_SAVE_ROUNDTRIP_EXIT").is_some_and(|s| !s.starts_with('0'));
    let load_roundtrip = env_non_empty("OPENKOR_LOAD_ROUNDTRIP");
    let scn_path = env_non_empty("OPENKOR_SCENARIO");
    let scn_repeat = env_non_empty("OPENKOR_SCENARIO_REPEAT")
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(1)
        .max(1);
    let scn_snap_out = env_non_empty("OPENKOR_SCENARIO_SNAPSHOT_OUT");
    let scn_fixed_dt =
        env_non_empty("OPENKOR_SCENARIO_FIXED_DT").is_none_or(|s| !s.starts_with('0'));

    let replay = if let Some(ref p) = replay_path {
        let raw = match fs::read_to_string(p) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[OPENKOR-HEADLESS] Failed to read replay {p}: {e}");
                return ExitCode::from(1);
            }
        };
        match ReplaySession::from_rec_text(&raw) {
            Ok(rep) => Some(rep),
            Err(e) => {
                eprintln!("[OPENKOR-HEADLESS] Failed to parse replay {p}: {e}");
                return ExitCode::from(1);
            }
        }
    } else {
        None
    };

    let scenario = if let Some(ref p) = scn_path {
        let bytes = match fs::read(p) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("[OPENKOR-SCENARIO] FAIL: cannot read {p}: {e}");
                return ExitCode::from(1);
            }
        };
        let text = decode_scn_bytes(&bytes);
        let name = PathBuf::from(p)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(p)
            .to_owned();
        match load_from_text(&text, &name) {
            Ok(script) => Some(ScenarioRunner::new(script, true, scn_fixed_dt, scn_repeat)),
            Err(e) => {
                eprintln!("[OPENKOR-SCENARIO] PARSE ERROR ({name}): {e}");
                return ExitCode::from(1);
            }
        }
    } else {
        None
    };

    if replay.is_none() && scenario.is_none() {
        eprintln!("[OPENKOR-HEADLESS] Set OPENKOR_ORACLE_REPLAY or OPENKOR_SCENARIO to run.");
        return ExitCode::from(2);
    }

    let config = HeadlessSessionConfig {
        max_frames,
        save_roundtrip,
        save_roundtrip_exit,
        load_roundtrip,
        emit_dump: dump_path.is_some(),
        collision_patches: cli.collision_patches,
    };
    let mut session = HeadlessSession::new(vfs, replay, scenario, config);

    while session.run_frame() {
        for line in session.stderr_lines.drain(..) {
            eprintln!("{line}");
        }
    }
    for line in session.stderr_lines.drain(..) {
        eprintln!("{line}");
    }

    if let Some(ref dp) = dump_path
        && let Err(e) = fs::write(dp, &session.dump_text)
    {
        eprintln!("[OPENKOR-HEADLESS] Failed to write dump {dp}: {e}");
        return ExitCode::from(1);
    }

    if let Some(ref sp) = scn_snap_out {
        let snap_text = session.format_scenario_snapshots();
        if !snap_text.is_empty()
            && let Err(e) = fs::write(sp, snap_text)
        {
            eprintln!("[OPENKOR-SCENARIO] Failed to write snapshot {sp}: {e}");
            return ExitCode::from(1);
        }
    }

    ExitCode::from(session.exit_code().clamp(0, 255) as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headless_cli_merges_env_and_cli_mod_dirs_filtering_empty_segments() {
        let joined = env::join_paths([PathBuf::from("/env1"), PathBuf::from("/env2")]).unwrap();
        let mut with_empty = joined.clone();
        #[cfg(windows)]
        with_empty.push(";;");
        #[cfg(not(windows))]
        with_empty.push("::");

        let cli = parse_headless_cli(
            [
                "--game-dir",
                "/game",
                "--mod-dir",
                "/cli1",
                "--mod-dir",
                "/cli2",
            ]
            .into_iter()
            .map(str::to_owned),
            PathBuf::from("/cwd"),
            Some(with_empty.as_os_str()),
        )
        .expect("parse headless cli");

        assert_eq!(cli.game_dir, PathBuf::from("/game"));
        // Env mod dirs come first, CLI mod dirs appended after so CLI overrides env in last-wins order.
        assert_eq!(
            cli.mod_dirs,
            vec![
                PathBuf::from("/env1"),
                PathBuf::from("/env2"),
                PathBuf::from("/cli1"),
                PathBuf::from("/cli2"),
            ]
        );
        // Empty OPENKOR_MOD_DIRS yields zero mod dirs.
        let empty = parse_headless_cli(
            std::iter::empty(),
            PathBuf::from("/cwd"),
            Some(OsStr::new("")),
        )
        .unwrap();
        assert_eq!(empty.game_dir, PathBuf::from("/cwd"));
        assert!(empty.mod_dirs.is_empty());
        assert!(!empty.collision_patches);
        let patched = parse_headless_cli(
            ["--collision-patches".to_owned()],
            PathBuf::from("/cwd"),
            None,
        )
        .unwrap();
        assert!(patched.collision_patches);
        assert!(parse_headless_cli(["--mod-dir".to_owned()], PathBuf::from("/cwd"), None).is_err());
    }
}
