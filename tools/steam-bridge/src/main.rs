//! Standalone out-of-process Steamworks achievements bridge for OpenKOR (`DEV-056`).
//!
//! Communicates with `openkor` over line-based UTF-8 `stdin`/`stdout`, isolating all Steamworks
//! dynamic loading and C flat-API FFI outside OpenKOR's `#![forbid(unsafe_code)]` workspace.

mod discovery;
mod protocol;
mod steam_api;

use std::io::{self, BufRead, BufReader, BufWriter};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::mpsc::{self, RecvTimeoutError, TryRecvError};
use std::thread;
use std::time::Duration;

use discovery::{DiscoveryConfig, discover_candidates};
use protocol::{
    BridgeCommand, DEFAULT_APP_ID, format_ready, format_snap_ach, format_snap_stat,
    format_unavailable, parse_command, write_protocol_line,
};
use steam_api::{OpenOutcome, SteamSession};

const CALLBACK_TICK: Duration = Duration::from_millis(50);
const INITIAL_STATS_MAX_TICKS: usize = 100; // ~5 seconds

#[derive(Debug)]
struct CliArgs {
    app_id: u32,
    game_dir: Option<PathBuf>,
    explicit_lib: Option<PathBuf>,
    auto_discover: bool,
    read_only: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            app_id: DEFAULT_APP_ID,
            game_dir: None,
            explicit_lib: None,
            auto_discover: true,
            read_only: false,
        }
    }
}

fn parse_cli(args: impl IntoIterator<Item = String>) -> Result<CliArgs, String> {
    let mut cli = CliArgs::default();
    let mut it = args.into_iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--app-id" => {
                let val = it.next().ok_or("--app-id requires a value")?;
                cli.app_id = val
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --app-id: {val}"))?;
            }
            "--game-dir" => {
                let val = it.next().ok_or("--game-dir requires a value")?;
                cli.game_dir = Some(PathBuf::from(val));
            }
            "--lib" => {
                let val = it.next().ok_or("--lib requires a value")?;
                cli.explicit_lib = Some(PathBuf::from(val));
            }
            "--auto-discover" => {
                let val = it.next().ok_or("--auto-discover requires 0 or 1")?;
                cli.auto_discover = match val.trim().to_ascii_lowercase().as_str() {
                    "1" | "true" | "on" | "yes" => true,
                    "0" | "false" | "off" | "no" => false,
                    _ => return Err(format!("invalid --auto-discover: {val}")),
                };
            }
            "--read-only" => {
                cli.read_only = true;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(cli)
}

fn open_first_compatible(
    cfg: &DiscoveryConfig,
    read_only: bool,
) -> Result<(SteamSession, PathBuf), String> {
    let candidates = discover_candidates(cfg);
    if candidates.is_empty() {
        return Err("no steam_api library found".to_owned());
    }
    let mut last_incompat = None;
    for path in candidates {
        match SteamSession::open(&path, read_only) {
            OpenOutcome::Connected(session) => return Ok((session, path)),
            OpenOutcome::InitFailed(reason) => return Err(reason),
            OpenOutcome::Incompatible(reason) => last_incompat = Some(reason),
        }
    }
    Err(last_incompat.unwrap_or_else(|| "no compatible steam_api library found".to_owned()))
}

fn main() -> ExitCode {
    let cli = match parse_cli(std::env::args().skip(1)) {
        Ok(c) => c,
        Err(err) => {
            let stdout = io::stdout();
            let mut out = BufWriter::new(stdout.lock());
            let _ = write_protocol_line(&mut out, &format_unavailable(&err));
            return ExitCode::from(2);
        }
    };

    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(PathBuf::from));
    let env_lib = std::env::var_os("OPENKOR_STEAM_API_LIB")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let discovery_cfg = DiscoveryConfig {
        explicit_lib: cli.explicit_lib,
        env_lib,
        exe_dir,
        game_dir: cli.game_dir,
        auto_discover: cli.auto_discover,
    };

    // Set `SteamAppId` and `SteamGameId` unconditionally BEFORE loading any dynamic library or
    // spawning any thread, so Non-Steam Game launches (which inherit `SteamAppId=0`) and explicit
    // `--app-id` values connect to the intended Steamworks app.
    let app_id_str = cli.app_id.to_string();
    // SAFETY: Single-threaded main startup prior to any `dlopen`/`LoadLibraryW` or `thread::spawn`.
    unsafe {
        std::env::set_var("SteamAppId", &app_id_str);
        std::env::set_var("SteamGameId", &app_id_str);
    }

    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    let (mut session, lib_path) = match open_first_compatible(&discovery_cfg, cli.read_only) {
        Ok(pair) => pair,
        Err(reason) => {
            let _ = write_protocol_line(&mut out, &format_unavailable(&reason));
            return ExitCode::SUCCESS;
        }
    };

    // Spawn the blocking stdin reader thread strictly AFTER `SteamSession::open` (`set_var`).
    let (tx, rx) = mpsc::channel::<BridgeCommand>();
    let _reader = thread::spawn(move || {
        let stdin = io::stdin();
        let mut reader = BufReader::new(stdin.lock());
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    if let Some(cmd) = parse_command(&line) {
                        let is_quit = matches!(cmd, BridgeCommand::Quit);
                        if tx.send(cmd).is_err() || is_quit {
                            break;
                        }
                    }
                }
            }
        }
    });

    // Wait briefly for Steam to deliver initial user stats, honoring early QUIT/EOF immediately.
    let mut early_cmds = Vec::new();
    let mut quit_early = false;
    for _ in 0..INITIAL_STATS_MAX_TICKS {
        session.run_callbacks();
        if session.probe_stats_ready() {
            break;
        }
        loop {
            match rx.try_recv() {
                Ok(BridgeCommand::Quit) | Err(TryRecvError::Disconnected) => {
                    quit_early = true;
                    break;
                }
                Ok(cmd) => early_cmds.push(cmd),
                Err(TryRecvError::Empty) => break,
            }
        }
        if quit_early {
            break;
        }
        thread::sleep(CALLBACK_TICK);
    }

    if quit_early {
        drop(session);
        return ExitCode::SUCCESS;
    }

    let snap = session.snapshot();
    let mut pipe_ok = write_protocol_line(&mut out, "SNAP_BEGIN").unwrap_or(false);
    if pipe_ok {
        for code in &snap.unlocked {
            pipe_ok = write_protocol_line(&mut out, &format_snap_ach(code)).unwrap_or(false);
            if !pipe_ok {
                break;
            }
        }
    }
    if pipe_ok {
        for (stat, val) in &snap.stats {
            pipe_ok = write_protocol_line(&mut out, &format_snap_stat(stat, *val)).unwrap_or(false);
            if !pipe_ok {
                break;
            }
        }
    }
    if pipe_ok {
        pipe_ok = write_protocol_line(&mut out, "SNAP_END").unwrap_or(false);
    }
    if pipe_ok {
        pipe_ok = write_protocol_line(&mut out, &format_ready(&lib_path.to_string_lossy()))
            .unwrap_or(false);
    }

    if !pipe_ok {
        drop(session);
        return ExitCode::SUCCESS;
    }

    for cmd in early_cmds {
        session.enqueue(cmd);
    }
    session.tick();

    loop {
        match rx.recv_timeout(CALLBACK_TICK) {
            Ok(BridgeCommand::Quit) | Err(RecvTimeoutError::Disconnected) => break,
            Ok(cmd) => {
                session.enqueue(cmd);
                let mut should_break = false;
                loop {
                    match rx.try_recv() {
                        Ok(BridgeCommand::Quit) | Err(TryRecvError::Disconnected) => {
                            should_break = true;
                            break;
                        }
                        Ok(next) => session.enqueue(next),
                        Err(TryRecvError::Empty) => break,
                    }
                }
                session.tick();
                if should_break {
                    break;
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                session.tick();
            }
        }
    }

    session.flush_before_shutdown();
    drop(session);
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_cli_handles_all_flags_and_rejects_invalid_values() {
        let parsed = parse_cli(
            [
                "--app-id",
                "4487840",
                "--game-dir",
                "/tmp/ht2",
                "--lib",
                "/tmp/libsteam_api.dylib",
                "--auto-discover",
                "0",
                "--read-only",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("valid args");
        assert_eq!(parsed.app_id, 4_487_840);
        assert_eq!(parsed.game_dir, Some(PathBuf::from("/tmp/ht2")));
        assert_eq!(
            parsed.explicit_lib,
            Some(PathBuf::from("/tmp/libsteam_api.dylib"))
        );
        assert!(!parsed.auto_discover);
        assert!(parsed.read_only);

        assert!(parse_cli(["--app-id".to_owned(), "abc".to_owned()]).is_err());
        assert!(parse_cli(["--auto-discover".to_owned(), "maybe".to_owned()]).is_err());
        assert!(parse_cli(["--unknown".to_owned()]).is_err());
    }
}
