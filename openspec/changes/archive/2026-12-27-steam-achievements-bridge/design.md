# Design: Out-of-Process Steamworks Achievements Bridge (`DEV-056`)

## Context

See `proposal.md` for motivation. OpenKOR's 18 workspace crates under `crates/openkor-*` enforce `#![forbid(unsafe_code)]` (with `openkor-android`'s sole `#[unsafe(no_mangle)] pub fn android_main` exception), verified by `tools/rust_audit.py`. Layer 1 (`DEV-054`) already implements the full 31-achievement / 4-stat engine in `crates/openkor-ui/src/achievements.rs` and live hooks in `crates/openkor-app`. Steamworks' redistributable library (`libsteam_api.dylib`, `libsteam_api.so`, `steam_api.dll`, `steam_api64.dll`) requires C flat-API dynamic loading and — on Windows — a 32-bit process to load retail Steam *Hard Truck 2*'s bundled 32-bit `steam_api.dll` while `openkor.exe` itself is 64-bit (`x86_64` or `aarch64`).

## Goals / Non-Goals

**Goals:**
- Keep 100% of `crates/openkor-*` free of `unsafe` and `extern "C"` (`tools/rust_audit.py` unchanged, 0 violations).
- Support native Apple Silicon `arm64` + `x86_64` macOS, `x86_64` + `arm64` Linux, and `x86_64` + `arm64` Windows (via 32-bit `i686` helper for retail Steam `steam_api.dll`) with zero impact on Android or `openkor-headless`.
- Zero blocking on the main game loop (`step_sim`/`render`) regardless of Steam client responsiveness or library discovery latency.
- Safe, predictable OS behavior: no macOS TCC prompts, no Windows recursive disk crawling, no third-party crate dependencies in `tools/steam-bridge`.

**Non-Goals:**
- Shipping Valve proprietary binaries or retail assets.
- Steam Overlay injection, Cloud Saves, Workshop, Rich Presence, or Steam Networking.
- Replacing or disabling OpenKOR's local `achievements.ini` engine or HUD toasts by default.

## Architecture & Decisions

### 1. Standalone Zero-Dependency Helper Package (`tools/steam-bridge/`)
- **Decision:** Place `openkor-steam-bridge` in `tools/steam-bridge/` as an independent Cargo package with an explicit empty `[workspace]` table in `tools/steam-bridge/Cargo.toml` (so Cargo never rejects it as an unlisted member of the root workspace), a committed `tools/steam-bridge/Cargo.lock` (so CI and release `--locked` builds succeed), and zero `[dependencies]`.
- **Rationale:**
  - `crates/` stays 100% `#![forbid(unsafe_code)]` with zero audit exceptions and root `Cargo.toml` stays untouched.
  - Zero external crates means offline builds work inside sandboxes and CI without downloading dependencies, binary size stays ~300–400 KB, and cross-compiling to `i686-pc-windows-msvc` on Windows runners requires only `rustup target add i686-pc-windows-msvc`.
  - All FFI in `tools/steam-bridge/src/steam_api.rs` uses Edition 2024 lints (`#![deny(unsafe_op_in_unsafe_fn)]`, `#![deny(clippy::undocumented_unsafe_blocks)]`): on Unix (`#[cfg(unix)]`), `unsafe extern "C"` binds `dlopen`/`dlsym`/`dlclose` (`RTLD_LAZY | RTLD_LOCAL`); on Windows (`#[cfg(windows)]`), `#[link(name = "kernel32")] unsafe extern "system"` binds `LoadLibraryW`/`GetProcAddress`/`FreeLibrary` (`stdcall` on `i686`), while **all** Steamworks flat-API function pointers strictly use `unsafe extern "C"` (`cdecl`, matching `king_enhanced/src/platform/steam/Steam.cpp:24`).
- **Alternatives considered:**
  - *In-process `dlopen` crate inside `crates/`*: breaks `#![forbid(unsafe_code)]`, cannot load 32-bit `steam_api.dll` from 64-bit `openkor.exe` on Windows, and exposes the game process to Steamworks crashes.

### 2. Library Discovery Order & OS Security Guards (`tools/steam-bridge/src/discovery.rs`)
- **Priority order:**
  1. Explicit `--lib <path>` CLI arg or `OPENKOR_STEAM_API_LIB` env var (checked directly, no directory crawl).
  2. Sibling of `openkor-steam-bridge` executable (e.g., `OpenKOR.app/Contents/MacOS/libsteam_api.dylib`, or next to `openkor` / `openkor.exe`), plus on macOS `OpenKOR.app/Contents/Frameworks/libsteam_api.dylib` and the parent folder of `OpenKOR.app`.
  3. `--game-dir` root (covers retail Steam HT2's `steam_api.dll` on Windows and user-copied `libsteam_api.dylib`/`.so` in the game folder on macOS/Linux).
  4. **macOS & Linux only (`--auto-discover 1`):** Parse Steam `libraryfolders.vdf` (simple quoted `"path"` line extractor, no VDF crate needed) from standard Steam roots:
     - macOS: `~/Library/Application Support/Steam` (filtering out any library path case-insensitively under `/Volumes/`, `~/Desktop`, `~/Documents`, or `~/Downloads` so macOS never triggers TCC privacy prompts).
     - Linux: `~/.local/share/Steam`, `~/.steam/steam`, `~/.var/app/com.valvesoftware.Steam/.local/share/Steam`.
     - Bounded scan of `<lib>/steamapps/common/*`: max depth `6`, max visited directories `4096`, deterministic sorted entry traversal, **skipping symlinks** (`file_type().is_symlink()`) to avoid directory cycles or escaping into TCC roots, checking only `libsteam_api.dylib` (macOS, including `*.app/Contents/{MacOS,Frameworks,Plugins,Resources}`) or `libsteam_api.so` (Linux).
  5. **Windows:** Never performs recursive directory crawling across other Steam games (avoiding Defender/AV heuristic false positives). Checks `steam_api.dll` on 32-bit `x86` builds and `steam_api64.dll` on 64-bit builds directly in steps 1–3.
- **Binary architecture pre-check (before `dlopen`/`LoadLibraryW`):**
  - macOS: parse Mach-O thin (`0xfeedfacf`/`0xcffaedfe`) and Universal Fat (`0xcafebabe`/`0xbebafeca` and Fat64 `0xcafebabf`/`0xbfbafeca`) headers to confirm a slice matching the running `cfg!(target_arch)` (`CPU_TYPE_ARM64 = 0x0100000C` or `CPU_TYPE_X86_64 = 0x01000007`).
  - Linux: parse ELF64 header (`\x7fELF`, class=2) `e_machine` matching `EM_X86_64 (62)` or `EM_AARCH64 (183)`.
  - Windows: parse DOS `MZ` + `e_lfanew` + `PE\0\0` COFF `Machine` matching `IMAGE_FILE_MACHINE_I386 (0x014C)`, `AMD64 (0x8664)`, or `ARM64 (0xAA64)`.
  - Any candidate failing arch check or lacking required Steamworks flat-API symbols is skipped without invoking `SteamAPI_Init*`. Once the **first** candidate passes arch + required-symbol validation, `openkor-steam-bridge` attempts `SteamAPI_Init*` on it; if `SteamAPI_Init*` fails (e.g. Steam client not running or app not owned), it stops immediately and emits `UNAVAILABLE <reason>` rather than `dlopen`-ing further libraries.

### 3. Steamworks Flat-API Session & Threading (`tools/steam-bridge/src/steam_api.rs`, `main.rs`)
- **Env setup before init:** Set `SteamAppId` and `SteamGameId` to `--app-id` (default `4487840`) only if not already set in the environment (note: Edition 2024 `std::env::set_var` is `unsafe` and must run on the main thread **before** spawning the stdin reader thread!).
- **Required flat C API symbols:**
  - Init: `SteamAPI_InitFlat` (returns `0` on OK, takes `char[1024]`) → fallback `SteamAPI_InitSafe` (`bool`) → fallback `SteamAPI_Init` (`bool`).
  - Lifecycle: `SteamAPI_Shutdown`, `SteamAPI_RunCallbacks`.
  - UserStats interface accessor: `SteamAPI_SteamUserStats_v013` → fallback `v012` → fallback `v011`.
  - Optional SDK ≤ 1.60 stats trigger: `SteamAPI_ISteamUserStats_RequestCurrentStats` — if exported by the loaded library (present in `v011`/`v012`, removed in SDK 1.61+ `v013`), call it once immediately after obtaining `ISteamUserStats*` so older libraries fetch user stats.
  - Stats/Achievements: `SteamAPI_ISteamUserStats_GetStatInt32`, `SetStatInt32`, `GetAchievement`, `SetAchievement`, `StoreStats`, plus optional `GetNumAchievements` / `GetAchievementName` for snapshot enumeration (falling back to the known 31 `ACH_*` codes if unavailable).
- **Main-thread callback pump + background stdin reader:**
  - Spawn a dedicated `stdin` reader thread AFTER `set_var` and `SteamAPI_Init*` succeed; it reads lines and sends `BridgeCommand` over `std::sync::mpsc::channel`.
  - Main thread waits briefly (up to 5 s, pumping `SteamAPI_RunCallbacks` every 50 ms while checking `rx.try_recv()` for early `QUIT`/`Disconnected` so fast exits shut down immediately without blocking) for initial user stats (`GetAchievement(probe)` returning `true`), then emits `SNAP_BEGIN`, sorted `SNAP_ACH <code_str>` for every achieved ID, `SNAP_STAT <key> <val>` only for stats where `GetStatInt32` returned `true`, `SNAP_END`, and `READY <path>` (flushing `stdout` and treating `BrokenPipe` as clean exit without panicking).
  - Main loop polls `rx.recv_timeout(50 ms)`, calls `SteamAPI_RunCallbacks()`, executes commands (`UNLOCK`, `ADD`, `RAISE`, with `king_enhanced` threshold unlock mirroring on `ADD`/`RAISE`), retries pending ops up to 600 ticks if stats are temporarily unready, calls `StoreStats()` when dirty, and on `QUIT` or `Disconnected` (`stdin` EOF) drains any remaining queued commands, flushes `StoreStats()` if dirty, and calls `SteamAPI_Shutdown()` cleanly.
  - `--read-only` mode runs the exact discovery, init, callback pump, and snapshot emission, then ignores mutating commands without calling `SetAchievement`, `SetStatInt32`, or `StoreStats`.

### 4. Line-Based UTF-8 Protocol (`tools/steam-bridge/src/protocol.rs` & `crates/openkor-app/src/live_game/steam_bridge.rs`)
- **Zero `serde`/JSON** (consistent with OpenKOR conventions). Strictly ASCII single-line tokens:
  - Parent → Helper:
    - `UNLOCK <ACH_CODE>`
    - `ADD <STAT_KEY> <I32_DELTA>` (strictly `delta > 0`)
    - `RAISE <STAT_KEY> <I32_VALUE>` (strictly `value > 0`)
    - `QUIT`
  - Helper → Parent:
    - `SNAP_BEGIN`
    - `SNAP_ACH <ACH_CODE>`
    - `SNAP_STAT <STAT_KEY> <I32_VALUE>`
    - `SNAP_END`
    - `READY` (optional trailing diagnostic path/info)
    - `UNAVAILABLE <reason>`
- Invalid or unrecognized lines are ignored safely (never panic).

### 5. `openkor-ui` & `openkor-app` Integration (Layering & Determinism)
- **Crate DAG preserved:**
  - `openkor-ui` remains headless (`openkor-math`, `openkor-vfs`, `openkor-formats` only), adding:
    - `OpenKorSettings::{steam_enabled, steam_auto_discover}` (`[STEAM]` in `openkor.ini`).
    - `AchievementSyncEvent` (`Unlock(AchievementId)`, `AddStat { stat, delta }`, `RaiseStat { stat, value }`) recorded in a bounded `VecDeque` (`max = 256`) on `AchievementTracker` whenever local unsuppressed gameplay unlocks an achievement or mutates a stat; drained via `drain_sync_events(&mut self) -> Vec<AchievementSyncEvent>`.
    - `AchievementTracker::merge_external_snapshot(&mut self, unlocked: &[AchievementId], stats: &[(AchievementStatId, i32)]) -> bool` which silently merges Steam's achievements and `max(local, steam)` stats without pushing HUD toasts or emitting `AchievementSyncEvent`s, and updates `speed_awarded` / `diamond_run.awarded`.
  - `openkor-app` (`#![forbid(unsafe_code)]`) adds `SteamBridgeClient` in `crates/openkor-app/src/live_game/steam_bridge.rs`:
    - On `#[cfg(target_os = "android")]`, `SteamBridgeClient` is a zero-cost no-op stub (never references `std::process::Command`).
    - On desktop (`#[cfg(not(target_os = "android"))]`), `LiveGameSession::open` spawns `openkor-steam-bridge` ONLY when `config.enable_steam_bridge && settings.steam_enabled`. `LiveGameConfig::default()` sets `enable_steam_bridge = false` and `steam_game_dir = None`; only interactive desktop `crates/openkor-app/src/bin/openkor.rs` — **after** the `if opts.headless_frames.is_some() || opts.headless_ppm.is_some()` early return — sets `enable_steam_bridge = true` and `steam_game_dir = Some(game_dir.clone())`.
    - `SteamBridgeClient` spawns the child with `stdin(Stdio::piped())`, `stdout(Stdio::piped())`, `stderr(Stdio::null())` (plus `CommandExt::creation_flags(0x0800_0000)` `CREATE_NO_WINDOW` on Windows so no console window flashes), and spawns a small reader thread forwarding parsed `BridgeIncoming` events into an `mpsc::Receiver`. Unit tests inject a portable in-memory `Write` sink + `mpsc::Receiver` so tests pass identically on Windows, macOS, and Linux.
    - `LiveGameSession::step_sim()` calls `self.poll_steam_bridge()` at the **very top** of `step_sim()` (before `active_movie`, `pending_load`, and front-end `MainMenu` early returns) so startup sync completes during intro/menu instead of waiting until driving starts.
    - **Exact pre-`READY` reconciliation (no double-counting or lost deltas):** While waiting for `READY`, `SteamBridgeClient` buffers live `AchievementSyncEvent`s (`max = 256`). Because `AchievementTracker` mutates `self.store` immediately as gameplay events occur, local store value `L1` already includes any pre-`READY` `AddStat` delta sum `D` (and any pre-`READY` `RaiseStat(PeakCash)` value). When `Snapshot { unlocked, stats }` + `READY` arrives:
      1. For each stat `k` with Steam value `S` (defaulting to `0` if absent from snapshot), local store value `L1`, and pre-`READY` buffered `AddStat` sum `D`: compute `M = L1.max(S.saturating_add(D))`.
      2. Pass `(steam.unlocked, [(k, M) ...])` into `self.achievements.merge_external_snapshot(...)` (updating local `AchievementStore`, `speed_awarded`, and `diamond_run.awarded` silently without toasts, and flushing `achievements.ini` if dirty).
      3. For each stat `k` where `M > S`, send `RAISE <stat_key> <M>` to the bridge.
      4. For every achievement in `self.achievements.store().unlocked` not in `steam.unlocked`, send `UNLOCK <code_str>` to the bridge.
      5. **Clear** the pre-`READY` pending buffer without replaying pre-`READY` `ADD`/`UNLOCK`/`RAISE` events (every one is already accounted for in steps 1–4).
    - Whenever `flush_achievements_if_dirty()` runs, `LiveGameSession` ALWAYS drains `self.achievements.drain_sync_events()` and forwards them to `SteamBridgeClient` even if `achievements.ini` is under `read_only_persistence` (so Steam still receives live unlocks/stats if `achievements.ini` is read-only).
    - `LiveGameSession::shutdown()` calls `self.flush_achievements_if_dirty()` **before** `self.steam_bridge.shutdown()`. Both `SteamBridgeClient::shutdown()` and `Drop` send `QUIT`, drop `stdin` (closing EOF), and poll `child.try_wait()` up to 500 ms before calling `child.kill()` + `child.wait()`.
- **Determinism:** Strictly presentation/telemetry side-channel outside simulation (`NativeWorldHost` / `openkor-world` / `openkor-ai` are completely untouched). `openkor-headless` and Oracle v2 are bit-exact identical.

### 6. Packaging & CI (`tools/package_macos_app.py`, `.github/workflows/{release,ci}.yml`)
- `tools/package_macos_app.py`:
  - Add `--steam-bridge <path>` and `--no-steam-bridge` flags.
  - Explicit `--steam-bridge <path>` fails closed with `FileNotFoundError` if missing.
  - When `--binary` is omitted (local auto-build mode) and `--no-steam-bridge` is not set, build `tools/steam-bridge` in release mode and bundle it.
  - When `--binary` is explicitly provided without `--steam-bridge` (e.g., cross-target `x86_64-apple-darwin` CI), check **only** the same-target sibling `<binary.parent>/openkor-steam-bridge` (never host `tools/steam-bridge/target/release/` so an `arm64` helper can never be bundled into an `x86_64` `.app`).
  - Copy the helper to `OpenKOR.app/Contents/MacOS/openkor-steam-bridge` (`0o755`) and explicitly run `codesign --force --sign - <helper>` before signing `OpenKOR.app` and verifying with `codesign --verify --deep --strict`.
- `.github/workflows/release.yml`:
  - Linux (`x86_64`, `arm64`): build `tools/steam-bridge` (`--locked`) for `${{ matrix.target }}` and copy `openkor-steam-bridge` into `dist/${PKG_DIR}/`.
  - macOS (`arm64`, `x86_64`): build `tools/steam-bridge` (`--locked`) for `${{ matrix.target }}` and pass `--steam-bridge` to `tools/package_macos_app.py` (still 1 `OpenKOR.app` inside `.zip`).
  - Windows (`x86_64`, `arm64`): install `i686-pc-windows-msvc` target alongside `${{ matrix.target }}`, build `tools/steam-bridge` (`--locked`) for `i686-pc-windows-msvc`, and copy `openkor-steam-bridge.exe` into `dist/$pkgDir/` alongside `openkor.exe` so retail Steam HT2's 32-bit `steam_api.dll` loads out-of-the-box.
  - Android job untouched.
- `.github/workflows/ci.yml`: run `cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`, and `cargo test --locked` for `--manifest-path tools/steam-bridge/Cargo.toml` on Linux, macOS, and Windows — plus on `windows-latest`, add target `i686-pc-windows-msvc` and run `cargo clippy --manifest-path tools/steam-bridge/Cargo.toml --target i686-pc-windows-msvc --all-targets --locked -- -D warnings` to verify 32-bit Windows FFI on every PR.

## Risks / Trade-offs

- **[Risk] Steamworks `ISteamUserStats` interface version varies across older user-provided `libsteam_api.*` binaries** → Mitigation: probe `v013`, `v012`, and `v011` in order, and fall back `InitFlat` → `InitSafe` → `Init`.
- **[Risk] `openkor-steam-bridge` could hang on exit if Steam IPC stalls during `SteamAPI_Shutdown`** → Mitigation: `SteamBridgeClient::shutdown()` sends `QUIT`, closes `stdin`, polls `child.try_wait()` with a 500 ms deadline, and calls `child.kill()` + `child.wait()` if still running.
- **[Risk] Offline local progress syncing on startup could double-count cumulative stats if sent as `ADD`** → Mitigation: startup diff strictly uses monotonic `RAISE <stat> <local_value>` only when `local > steam`, never `ADD`; live gameplay deltas use `ADD` only for newly accrued unsuppressed events.
- **[Risk] Windows AV heuristics on unsigned child executables scanning disk** → Mitigation: Windows helper performs zero recursive directory scans (direct env / exe-dir / `--game-dir` lookup only).
- **[Risk] macOS TCC prompts if `libraryfolders.vdf` points to external volumes or `Documents`/`Desktop`/`Downloads`** → Mitigation: macOS auto-discovery explicitly skips `/Volumes/`, `Desktop`, `Documents`, and `Downloads`.
- **[Risk] `openkor-steam-bridge` left orphaned if `openkor` crashes hard** → Mitigation: helper exits immediately whenever its `stdin` pipe reaches EOF (`Disconnected`).
