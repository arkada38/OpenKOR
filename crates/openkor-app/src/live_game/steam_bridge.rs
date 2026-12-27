//! Safe (`#![forbid(unsafe_code)]`) out-of-process Steamworks bridge client (`DEV-056`).
//!
//! Spawns the standalone `openkor-steam-bridge` helper binary via `std::process::Command` on
//! desktop platforms and exchanges line-based ASCII commands over `stdin`/`stdout` with a
//! non-blocking background reader thread. Compiled to a zero-cost no-op stub on Android.

#[cfg(target_os = "android")]
use std::path::Path;

#[cfg(target_os = "android")]
use openkor_ui::{AchievementSyncEvent, AchievementTracker};

#[cfg(target_os = "android")]
#[derive(Debug, Default)]
pub struct SteamBridgeClient;

#[cfg(target_os = "android")]
impl SteamBridgeClient {
    #[must_use]
    pub fn disabled() -> Self {
        Self
    }

    #[must_use]
    pub fn spawn(_game_dir: Option<&Path>, _auto_discover: bool) -> Self {
        Self
    }

    #[must_use]
    pub fn is_active(&self) -> bool {
        false
    }

    pub fn poll_and_sync(&mut self, _tracker: &mut AchievementTracker) -> bool {
        false
    }

    pub fn send_events(&mut self, _events: &[AchievementSyncEvent]) {}

    pub fn shutdown(&mut self) {}
}

#[cfg(not(target_os = "android"))]
mod desktop {
    use std::collections::{BTreeMap, BTreeSet};
    use std::io::{BufRead, BufReader, Write};
    use std::path::{Path, PathBuf};
    use std::process::{Child, Command, Stdio};
    use std::sync::mpsc::{self, Receiver, TryRecvError};
    use std::thread;
    use std::time::{Duration, Instant};

    use openkor_ui::{AchievementId, AchievementStatId, AchievementSyncEvent, AchievementTracker};

    const STEAM_APP_ID: &str = "4487840";
    const SHUTDOWN_WAIT_BUDGET: Duration = Duration::from_millis(500);
    const SHUTDOWN_POLL_STEP: Duration = Duration::from_millis(10);

    #[cfg(windows)]
    const HELPER_FILENAME: &str = "openkor-steam-bridge.exe";
    #[cfg(not(windows))]
    const HELPER_FILENAME: &str = "openkor-steam-bridge";

    #[cfg(windows)]
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    /// Parsed Steam state delivered during startup handshake.
    #[derive(Debug, Clone, Default, PartialEq, Eq)]
    pub(crate) struct SteamSnapshotData {
        pub unlocked: BTreeSet<AchievementId>,
        pub stats: BTreeMap<AchievementStatId, i32>,
    }

    /// Message emitted by the background `stdout` reader thread.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) enum BridgeIncoming {
        Ready {
            snapshot: SteamSnapshotData,
            detail: String,
        },
        Unavailable(String),
    }

    enum BridgeState {
        Disabled,
        Starting {
            pending_add_deltas: BTreeMap<AchievementStatId, i32>,
        },
        Ready,
    }

    /// Non-blocking safe client supervising an external `openkor-steam-bridge` process.
    pub struct SteamBridgeClient {
        state: BridgeState,
        writer: Option<Box<dyn Write + Send>>,
        rx: Option<Receiver<BridgeIncoming>>,
        child: Option<Child>,
    }

    impl Default for SteamBridgeClient {
        fn default() -> Self {
            Self::disabled()
        }
    }

    impl SteamBridgeClient {
        /// Returns an inactive client that performs zero I/O and spawns no process.
        #[must_use]
        pub fn disabled() -> Self {
            Self {
                state: BridgeState::Disabled,
                writer: None,
                rx: None,
                child: None,
            }
        }

        /// Attempts to locate and spawn `openkor-steam-bridge` next to the running `openkor`
        /// executable. Falls back cleanly to [`Self::disabled`] if the helper is absent or fails
        /// to spawn.
        #[must_use]
        pub fn spawn(game_dir: Option<&Path>, auto_discover: bool) -> Self {
            let Some(helper_path) = locate_helper_binary() else {
                log::info!(
                    "steam bridge: helper binary `{HELPER_FILENAME}` not found next to executable; running local achievements only"
                );
                return Self::disabled();
            };

            let mut cmd = Command::new(&helper_path);
            cmd.arg("--app-id").arg(STEAM_APP_ID);
            if let Some(dir) = game_dir {
                cmd.arg("--game-dir").arg(dir);
            }
            cmd.arg("--auto-discover")
                .arg(if auto_discover { "1" } else { "0" });
            cmd.stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null());
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                cmd.creation_flags(CREATE_NO_WINDOW);
            }

            let mut child = match cmd.spawn() {
                Ok(c) => c,
                Err(err) => {
                    log::info!(
                        "steam bridge: failed to spawn `{}` ({err}); running local achievements only",
                        helper_path.display()
                    );
                    return Self::disabled();
                }
            };

            let Some(stdin) = child.stdin.take() else {
                let _ = child.kill();
                let _ = child.wait();
                return Self::disabled();
            };
            let Some(stdout) = child.stdout.take() else {
                let _ = child.kill();
                let _ = child.wait();
                return Self::disabled();
            };

            let (tx, rx) = mpsc::channel();
            let _reader = thread::spawn(move || read_stdout_loop(stdout, tx));

            Self {
                state: BridgeState::Starting {
                    pending_add_deltas: BTreeMap::new(),
                },
                writer: Some(Box::new(stdin)),
                rx: Some(rx),
                child: Some(child),
            }
        }

        #[cfg(test)]
        pub(crate) fn from_test_parts(
            writer: Box<dyn Write + Send>,
            rx: Receiver<BridgeIncoming>,
        ) -> Self {
            Self {
                state: BridgeState::Starting {
                    pending_add_deltas: BTreeMap::new(),
                },
                writer: Some(writer),
                rx: Some(rx),
                child: None,
            }
        }

        #[must_use]
        pub fn is_active(&self) -> bool {
            !matches!(self.state, BridgeState::Disabled)
        }

        /// Non-blocking poll of the helper handshake.
        ///
        /// When `READY` arrives, reconciles pre-`READY` local `AddStat` deltas `D` with current
        /// local store `L1` and Steam snapshot `S` via `M = max(L1, S + D)`:
        /// - Silently merges Steam's unlocked achievements and `M` stat floors into `tracker`.
        /// - Sends `RAISE <stat> <M>` whenever `M > S`.
        /// - Sends `UNLOCK <code_str>` for every local achievement absent from Steam's snapshot.
        /// - Clears pre-`READY` delta state without replaying pre-`READY` commands.
        ///
        /// Returns `true` if `tracker` was modified and should be flushed to `achievements.ini`.
        pub fn poll_and_sync(&mut self, tracker: &mut AchievementTracker) -> bool {
            let incoming = {
                let Some(rx) = self.rx.as_ref() else {
                    return false;
                };
                match rx.try_recv() {
                    Ok(msg) => Some(Ok(msg)),
                    Err(TryRecvError::Empty) => None,
                    Err(TryRecvError::Disconnected) => Some(Err(())),
                }
            };

            match incoming {
                None => false,
                Some(Err(())) => {
                    if !matches!(self.state, BridgeState::Disabled) {
                        log::info!("steam bridge: helper channel closed; continuing locally");
                        self.shutdown();
                    }
                    false
                }
                Some(Ok(BridgeIncoming::Unavailable(reason))) => {
                    log::info!(
                        "steam bridge: unavailable ({reason}); continuing with local achievements"
                    );
                    self.shutdown();
                    false
                }
                Some(Ok(BridgeIncoming::Ready { snapshot, detail })) => {
                    let pending_add_deltas = match &mut self.state {
                        BridgeState::Starting { pending_add_deltas } => {
                            std::mem::take(pending_add_deltas)
                        }
                        BridgeState::Ready => BTreeMap::new(),
                        BridgeState::Disabled => return false,
                    };
                    self.state = BridgeState::Ready;
                    if detail.is_empty() {
                        log::info!("steam bridge: connected");
                    } else {
                        log::info!("steam bridge: connected ({detail})");
                    }

                    // 1. Compute merged stat floors M = max(L1, S + D).
                    let mut merged_stats = Vec::with_capacity(AchievementStatId::ALL.len());
                    let mut raises_to_send = Vec::new();
                    for stat in AchievementStatId::ALL {
                        let local_l1 = tracker.store().stat(stat).max(0);
                        let steam_s = snapshot.stats.get(&stat).copied().unwrap_or(0).max(0);
                        let delta_d = pending_add_deltas.get(&stat).copied().unwrap_or(0).max(0);
                        let merged_m = local_l1.max(steam_s.saturating_add(delta_d));
                        if merged_m > 0 {
                            merged_stats.push((stat, merged_m));
                        }
                        if merged_m > steam_s {
                            raises_to_send.push((stat, merged_m));
                        }
                    }

                    // 2. Capture pre-merge local-only unlocks before `merge_external_snapshot`
                    // synthesizes any stat-threshold unlocks (which `RAISE` unlocks on Steam).
                    let local_only_unlocks: Vec<AchievementId> = tracker
                        .store()
                        .unlocked
                        .iter()
                        .copied()
                        .filter(|id| !snapshot.unlocked.contains(id))
                        .collect();

                    // 3. Silently merge Steam unlocks + merged stat floors into local store.
                    let steam_unlocked: Vec<AchievementId> =
                        snapshot.unlocked.iter().copied().collect();
                    let changed = tracker.merge_external_snapshot(&steam_unlocked, &merged_stats);

                    // 4. Push monotonic stat raises and pre-merge local-only unlocks up to Steam,
                    // stopping immediately if the write pipe closes.
                    for (stat, value) in raises_to_send {
                        if !self.write_line(&format!("RAISE {} {value}", stat.key())) {
                            return changed;
                        }
                    }
                    for id in local_only_unlocks {
                        if !self.write_line(&format!("UNLOCK {}", id.code())) {
                            return changed;
                        }
                    }

                    changed
                }
            }
        }

        /// Forwards live gameplay `AchievementSyncEvent` deltas to the bridge (or accumulates
        /// pre-`READY` `AddStat` delta sums while the startup handshake is in flight).
        pub fn send_events(&mut self, events: &[AchievementSyncEvent]) {
            if events.is_empty() {
                return;
            }
            match &mut self.state {
                BridgeState::Disabled => {}
                BridgeState::Starting { pending_add_deltas } => {
                    for &ev in events {
                        if let AchievementSyncEvent::AddStat { stat, delta } = ev
                            && delta > 0
                        {
                            let entry = pending_add_deltas.entry(stat).or_insert(0);
                            *entry = entry.saturating_add(delta);
                        }
                    }
                }
                BridgeState::Ready => {
                    for &ev in events {
                        let line = match ev {
                            AchievementSyncEvent::Unlock(id) => format!("UNLOCK {}", id.code()),
                            AchievementSyncEvent::AddStat { stat, delta } if delta > 0 => {
                                format!("ADD {} {delta}", stat.key())
                            }
                            AchievementSyncEvent::RaiseStat { stat, value } if value > 0 => {
                                format!("RAISE {} {value}", stat.key())
                            }
                            _ => continue,
                        };
                        if !self.write_line(&line) {
                            break;
                        }
                    }
                }
            }
        }

        /// Sends `QUIT`, closes `stdin`, and reaps the child within a bounded 500 ms budget.
        pub fn shutdown(&mut self) {
            if let Some(mut writer) = self.writer.take() {
                let _ = writeln!(writer, "QUIT");
                let _ = writer.flush();
            }
            self.rx = None;
            if let Some(mut child) = self.child.take() {
                let deadline = Instant::now() + SHUTDOWN_WAIT_BUDGET;
                let mut exited = false;
                while Instant::now() < deadline {
                    match child.try_wait() {
                        Ok(Some(_)) => {
                            exited = true;
                            break;
                        }
                        Ok(None) => thread::sleep(SHUTDOWN_POLL_STEP),
                        Err(_) => break,
                    }
                }
                if !exited {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
            self.state = BridgeState::Disabled;
        }

        fn write_line(&mut self, line: &str) -> bool {
            let ok = if let Some(writer) = self.writer.as_mut() {
                writeln!(writer, "{line}")
                    .and_then(|()| writer.flush())
                    .is_ok()
            } else {
                false
            };
            if !ok {
                log::info!("steam bridge: write pipe closed; disabling bridge");
                self.shutdown();
            }
            ok
        }
    }

    impl Drop for SteamBridgeClient {
        fn drop(&mut self) {
            self.shutdown();
        }
    }

    fn locate_helper_binary() -> Option<PathBuf> {
        let exe = std::env::current_exe().ok()?;
        let dir = exe.parent()?;
        let candidate = dir.join(HELPER_FILENAME);
        candidate.is_file().then_some(candidate)
    }

    fn read_stdout_loop<R: std::io::Read>(stdout: R, tx: mpsc::Sender<BridgeIncoming>) {
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        let mut snapshot = SteamSnapshotData::default();
        let mut in_snapshot = false;

        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if trimmed == "SNAP_BEGIN" {
                        snapshot = SteamSnapshotData::default();
                        in_snapshot = true;
                    } else if trimmed == "SNAP_END" {
                        in_snapshot = false;
                    } else if let Some(code) = trimmed.strip_prefix("SNAP_ACH ") {
                        if in_snapshot && let Some(id) = AchievementId::from_code(code) {
                            snapshot.unlocked.insert(id);
                        }
                    } else if let Some(rest) = trimmed.strip_prefix("SNAP_STAT ") {
                        if in_snapshot {
                            let mut parts = rest.split_ascii_whitespace();
                            if let (Some(key), Some(val_str), None) =
                                (parts.next(), parts.next(), parts.next())
                                && let (Some(stat), Ok(val)) =
                                    (AchievementStatId::from_key(key), val_str.parse::<i32>())
                            {
                                snapshot.stats.insert(stat, val.max(0));
                            }
                        }
                    } else if trimmed == "READY" || trimmed.starts_with("READY ") {
                        let detail = trimmed
                            .strip_prefix("READY")
                            .unwrap_or("")
                            .trim()
                            .to_owned();
                        let _ = tx.send(BridgeIncoming::Ready {
                            snapshot: std::mem::take(&mut snapshot),
                            detail,
                        });
                    } else if trimmed == "UNAVAILABLE" || trimmed.starts_with("UNAVAILABLE ") {
                        let reason = trimmed
                            .strip_prefix("UNAVAILABLE")
                            .unwrap_or("")
                            .trim()
                            .to_owned();
                        let _ = tx.send(BridgeIncoming::Unavailable(reason));
                        break;
                    }
                }
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::io;
        use std::sync::{Arc, Mutex};

        #[derive(Clone, Default)]
        struct SharedSink(Arc<Mutex<Vec<u8>>>);

        impl SharedSink {
            fn take_string(&self) -> String {
                let mut guard = self.0.lock().expect("lock sink");
                let text = String::from_utf8_lossy(&guard).into_owned();
                guard.clear();
                text
            }
        }

        impl Write for SharedSink {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.0.lock().expect("lock sink").extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        struct BrokenPipeSink;
        impl Write for BrokenPipeSink {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                Err(io::Error::new(io::ErrorKind::BrokenPipe, "broken pipe"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Err(io::Error::new(io::ErrorKind::BrokenPipe, "broken pipe"))
            }
        }

        #[test]
        fn read_stdout_loop_parses_snapshot_ready_and_unavailable() {
            let input = b"SNAP_BEGIN\nSNAP_ACH ACH_DELIVER_FIRST\nSNAP_ACH ACH_SPEED_88MPH\nSNAP_STAT stat_pickups 63\nSNAP_STAT stat_deliveries 47\nSNAP_END\nREADY /path/libsteam_api.dylib\n";
            let (tx, rx) = mpsc::channel();
            read_stdout_loop(&input[..], tx);
            let msg = rx.recv().expect("ready message");
            match msg {
                BridgeIncoming::Ready { snapshot, detail } => {
                    assert_eq!(detail, "/path/libsteam_api.dylib");
                    assert!(snapshot.unlocked.contains(&AchievementId::DeliverFirst));
                    assert!(snapshot.unlocked.contains(&AchievementId::Speed88Mph));
                    assert_eq!(snapshot.stats.get(&AchievementStatId::Pickups), Some(&63));
                    assert_eq!(
                        snapshot.stats.get(&AchievementStatId::Deliveries),
                        Some(&47)
                    );
                }
                other => panic!("expected Ready, got {other:?}"),
            }

            let (tx2, rx2) = mpsc::channel();
            read_stdout_loop(&b"UNAVAILABLE steam not running\n"[..], tx2);
            assert_eq!(
                rx2.recv().expect("unavailable message"),
                BridgeIncoming::Unavailable("steam not running".to_owned())
            );
        }

        #[test]
        fn pre_ready_reconciliation_handles_local_ahead_without_double_counting() {
            // Local starts at 5 pickups, earns +1 before READY (L1=6, D=1); Steam has S=5.
            // Expected: M = max(6, 5+1) = 6 -> sends RAISE stat_pickups 6 ONLY (no duplicate ADD 1).
            let mut store = openkor_ui::AchievementStore {
                pickups: 5,
                ..Default::default()
            };
            store.unlocked.insert(AchievementId::TankerBoom);
            let mut tracker = AchievementTracker::from_store(store);

            let sink = SharedSink::default();
            let (tx, rx) = mpsc::channel();
            let mut client = SteamBridgeClient::from_test_parts(Box::new(sink.clone()), rx);

            let _ = tracker.record_cargo_loaded(false, 1);
            let pre_events = tracker.drain_sync_events();
            client.send_events(&pre_events);
            assert_eq!(tracker.store().stat(AchievementStatId::Pickups), 6);
            assert!(sink.take_string().is_empty(), "must buffer until READY");

            let mut snap = SteamSnapshotData::default();
            snap.unlocked.insert(AchievementId::DeliverFirst);
            snap.stats.insert(AchievementStatId::Pickups, 5);
            tx.send(BridgeIncoming::Ready {
                snapshot: snap,
                detail: String::new(),
            })
            .expect("send ready");

            assert!(client.poll_and_sync(&mut tracker));
            assert_eq!(tracker.store().stat(AchievementStatId::Pickups), 6);
            assert!(
                tracker
                    .store()
                    .unlocked
                    .contains(&AchievementId::DeliverFirst)
            );
            assert!(
                tracker.active_toast_view(true).map(|v| v.id) != Some(AchievementId::DeliverFirst),
                "Steam-originated unlock must not enqueue HUD toast"
            );

            let sent = sink.take_string();
            let lines: Vec<&str> = sent.lines().collect();
            assert!(lines.contains(&"RAISE stat_pickups 6"), "sent: {lines:?}");
            assert!(lines.contains(&"UNLOCK ACH_TANKER_BOOM"), "sent: {lines:?}");
            assert!(
                !lines.iter().any(|l| l.starts_with("ADD ")),
                "must not replay pre-READY ADD after RAISE: {lines:?}"
            );

            // Subsequent live event after READY forwards directly as ADD/UNLOCK.
            let _ = tracker.record_race_won();
            let post_events = tracker.drain_sync_events();
            client.send_events(&post_events);
            assert_eq!(sink.take_string(), "UNLOCK ACH_RACE_WON\n");
        }

        #[test]
        fn pre_ready_reconciliation_preserves_delta_when_steam_ahead_of_local() {
            // Local starts at 0 pickups, earns +1 before READY (L1=1, D=1); Steam has S=10.
            // Expected: M = max(1, 10+1) = 11 -> local updates to 11 AND sends RAISE stat_pickups 11.
            let mut tracker = AchievementTracker::default();
            let sink = SharedSink::default();
            let (tx, rx) = mpsc::channel();
            let mut client = SteamBridgeClient::from_test_parts(Box::new(sink.clone()), rx);

            let _ = tracker.record_cargo_loaded(false, 1);
            let pre_events = tracker.drain_sync_events();
            client.send_events(&pre_events);
            assert_eq!(tracker.store().stat(AchievementStatId::Pickups), 1);

            let mut snap = SteamSnapshotData::default();
            snap.stats.insert(AchievementStatId::Pickups, 10);
            snap.unlocked.insert(AchievementId::PickupFirst);
            tx.send(BridgeIncoming::Ready {
                snapshot: snap,
                detail: String::new(),
            })
            .expect("send ready");

            assert!(client.poll_and_sync(&mut tracker));
            assert_eq!(tracker.store().stat(AchievementStatId::Pickups), 11);
            assert!(
                tracker.store().unlocked.contains(&AchievementId::Pickup10),
                "crossing 10 pickups on merge must unlock ACH_PICKUP_10 locally too"
            );
            let sent = sink.take_string();
            assert_eq!(sent, "RAISE stat_pickups 11\n");
        }

        #[test]
        fn unavailable_and_broken_pipe_disable_client_cleanly() {
            let sink = SharedSink::default();
            let (tx, rx) = mpsc::channel();
            let mut client = SteamBridgeClient::from_test_parts(Box::new(sink.clone()), rx);
            let mut tracker = AchievementTracker::default();

            tx.send(BridgeIncoming::Unavailable("no steam".to_owned()))
                .expect("send unavailable");
            assert!(!client.poll_and_sync(&mut tracker));
            assert!(!client.is_active());
            assert_eq!(sink.take_string(), "QUIT\n");

            // Broken pipe on live write disables cleanly without panicking.
            let (tx2, rx2) = mpsc::channel();
            let mut client2 = SteamBridgeClient::from_test_parts(Box::new(BrokenPipeSink), rx2);
            tx2.send(BridgeIncoming::Ready {
                snapshot: SteamSnapshotData::default(),
                detail: String::new(),
            })
            .expect("send ready");
            let _ = client2.poll_and_sync(&mut tracker);
            assert!(client2.is_active());
            client2.send_events(&[AchievementSyncEvent::Unlock(AchievementId::RaceWon)]);
            assert!(!client2.is_active());
        }
    }
}

#[cfg(not(target_os = "android"))]
pub use desktop::SteamBridgeClient;
