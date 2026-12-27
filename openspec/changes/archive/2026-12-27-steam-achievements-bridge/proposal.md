# Proposal

## Why

Layer 1 (`DEV-054`, `local-achievements`) tracks all 31 achievements and 4 cumulative statistics matching Steamworks App ID `4487840` locally in `achievements.ini` with animated HUD toasts, but does not synchronize unlocks or statistics with a player's running Steam client. Adding an isolated out-of-process Steamworks bridge (`openkor-steam-bridge`) gives Windows, Linux, and macOS (including native Apple Silicon `arm64`) players real Steam achievements and stat sync while keeping all 18 `crates/openkor-*` workspace crates 100% `#![forbid(unsafe_code)]` and preserving Android portability.

## What Changes

- **Standalone out-of-process helper (`tools/steam-bridge/`, binary `openkor-steam-bridge`)**:
  - Lives outside `crates/` and `[workspace].members` so `tools/rust_audit.py` and the 18 pure-safe Rust workspace crates remain completely untouched (`#![forbid(unsafe_code)]`, zero `unsafe` blocks/fns, zero `extern "C"`).
  - Built with zero third-party crate dependencies (`std` + minimal documented dynamic-loader FFI for `dlopen`/`dlsym`/`dlclose` on Unix and `LoadLibraryW`/`GetProcAddress`/`FreeLibrary` on Windows).
  - Dynamically loads Valve's `steam_api` library (`libsteam_api.dylib`, `libsteam_api.so`, `steam_api.dll`, or `steam_api64.dll`), validates binary architecture headers (Mach-O/ELF/PE) prior to loading, resolves flat C API symbols (`SteamAPI_InitFlat` → `InitSafe` → `Init`, `ISteamUserStats` `v013` → `v012` → `v011`), sets `SteamAppId=4487840`, pumps callbacks on a tick loop with a bounded retry queue for delayed user-stats arrival, and shuts down cleanly (`SteamAPI_Shutdown`) on `QUIT` or `stdin` EOF.
  - Discovers the library in deterministic priority order: `OPENKOR_STEAM_API_LIB` → sibling of executable → `--game-dir` → safe macOS/Linux Steam `libraryfolders.vdf` auto-discovery (skipping TCC-protected macOS roots `/Volumes`, `Desktop`, `Documents`, `Downloads`, with bounded directory depth/entry caps; **no** recursive filesystem scan on Windows to avoid Defender/AV false positives).
  - Communicates with `openkor-app` over a simple line-based UTF-8 `stdin`/`stdout` protocol (`SNAP_BEGIN` / `SNAP_ACH` / `SNAP_STAT` / `SNAP_END` / `READY` / `UNAVAILABLE` ← helper; `UNLOCK` / `ADD` / `RAISE` / `QUIT` → helper).
- **UI & Settings (`crates/openkor-ui`)**:
  - Add `[STEAM]` section (`enabled=1|0`, `auto_discover=1|0`, both defaulting to `true`) to `OpenKorSettings` in `openkor.ini` via `openkor_formats::ini` and `Vfs` (zero `TRUCK.INI` changes, zero `serde`/`toml`).
  - Add pure-Rust outbound sync delta queue (`AchievementSyncEvent`, `drain_sync_events`) and silent inbound snapshot merge (`merge_external_snapshot`) on `AchievementTracker` so Steam-unlocked achievements and higher stats merge locally without showing duplicate HUD toasts or echoing back to Steam.
- **Desktop App Integration (`crates/openkor-app`)**:
  - Add safe `#![forbid(unsafe_code)]` `SteamBridgeClient` using `std::process::Command` and a non-blocking stdout reader thread (`#[cfg(not(target_os = "android"))]`), gated off by default in `LiveGameConfig` (`enable_steam_bridge: false`) and enabled only in interactive desktop `openkor` (never in `openkor-headless`, `--headless-frames`, Android, or unit tests).
  - Perform bidirectional startup sync on `SNAP_END`/`READY` (merge Steam → local silently; push local-only offline unlocks via `UNLOCK` and `local > steam` stats via `RAISE`), forward live gameplay `AchievementSyncEvent`s, and cleanly stop the helper on `LiveGameSession::shutdown()` and `Drop`.
  - Document the deviation (`DEV-056`) in `docs/DEVIATIONS.md` and update `[STEAM]` section mention in `AGENTS.md`.
- **Packaging & Release Workflows (`tools/package_macos_app.py`, `.github/workflows/release.yml`, `.github/workflows/ci.yml`)**:
  - Bundle and ad-hoc sign `openkor-steam-bridge` inside `OpenKOR.app/Contents/MacOS/` so macOS releases remain a single `OpenKOR.app` bundle.
  - Keep 1 release archive per OS/architecture in `.github/workflows/release.yml`, packaging `openkor-steam-bridge` alongside `openkor` on Linux and building `openkor-steam-bridge.exe` for `i686-pc-windows-msvc` on Windows so Windows x64/ARM64 builds work out-of-the-box with retail Steam HT2's 32-bit `steam_api.dll`.
  - Add `tools/steam-bridge` format, clippy, and unit test verification in `.github/workflows/ci.yml`.

### Out of Scope

- Distributing or committing proprietary Valve binaries (`libsteam_api.dylib`, `libsteam_api.so`, `steam_api.dll`, `steam_api64.dll`) or retail game files.
- Steam Cloud saves, Steam Workshop, Steam Networking/lobbies, Rich Presence, or Steam Overlay rendering hooks.
- Steam integration on Android (`openkor-android` remains completely unaffected).
- Any `unsafe` code or `extern "C"` inside `crates/openkor-*` workspace crates, or any changes to `.pl1`, `.tr`, or `TRUCK.INI` formats.
- In-game UI settings rows for `[STEAM]` (configured via `openkor.ini` `[STEAM]` keys; existing `[HUD] achievement_toasts` controls HUD toast display).

## Capabilities

### New Capabilities
- `steam-bridge`: Out-of-process `openkor-steam-bridge` helper binary (`tools/steam-bridge/`) providing dynamic Steamworks flat-API loading, OS-safe library discovery, line-based `stdin`/`stdout` synchronization protocol, and cross-platform release bundling.

### Modified Capabilities
- `rust-ui`: Persist `[STEAM]` (`enabled`, `auto_discover`) preferences in `openkor.ini` and provide pure-Rust outbound `AchievementSyncEvent` draining and silent inbound `merge_external_snapshot` on `AchievementTracker`.
- `rust-app`: Spawn and supervise `openkor-steam-bridge` safely from interactive desktop `LiveGameSession` via `SteamBridgeClient` with non-blocking bidirectional achievement/stat synchronization, graceful shutdown, and Android/headless isolation.

## Impact

- **New package:** `tools/steam-bridge/{Cargo.toml,Cargo.lock,src/{main.rs,protocol.rs,discovery.rs,steam_api.rs}}` (standalone, zero third-party deps, outside `crates/`).
- **Modified crates:** `crates/openkor-ui/src/{openkor_settings.rs,achievements.rs,lib.rs}`, `crates/openkor-app/src/{lib.rs,bin/openkor.rs,live_game/{mod.rs,config.rs,steam_bridge.rs,session/{mod.rs,ui_actions.rs},tests.rs}}`.
- **Modified tooling/docs/CI:** `tools/package_macos_app.py`, `.github/workflows/release.yml`, `.github/workflows/ci.yml`, `docs/DEVIATIONS.md`, `AGENTS.md`.
- **Invariants preserved:** 18/18 workspace crates remain 100% pure safe Rust (`tools/rust_audit.py` passes with 0 violations), deterministic simulation & Oracle v2 remain bit-exact, and 4-OS portability (Windows, Linux, macOS, Android) is preserved.
