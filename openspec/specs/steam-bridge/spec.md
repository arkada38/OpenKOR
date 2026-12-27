# steam-bridge Specification

## Purpose

Provides the standalone out-of-process `openkor-steam-bridge` helper binary (`tools/steam-bridge/`) for dynamic Steamworks flat-API loading, OS-safe library discovery, line-based `stdin`/`stdout` synchronization, and single-archive cross-platform release bundling without introducing `unsafe` or `extern "C"` into OpenKOR's workspace crates.

## Requirements

### Requirement: Standalone Out-of-Process Steamworks Helper Package
The repository SHALL provide a standalone `openkor-steam-bridge` binary package under `tools/steam-bridge/` outside `crates/` and `[workspace].members`, with zero third-party crate dependencies, preserving `#![forbid(unsafe_code)]` across all 18 `crates/openkor-*` workspace crates and zero violations in `tools/rust_audit.py`.

#### Scenario: Helper builds cleanly without relaxing workspace safety invariants
- **WHEN** `openkor-steam-bridge` is built and tested via `tools/steam-bridge/Cargo.toml` alongside the main workspace gates
- **THEN** `tools/rust_audit.py` continues to audit all 18 crates under `crates/` with zero violations and zero `unsafe` or `extern "C"` inside `crates/`.

### Requirement: OS-Safe Steamworks Library Discovery and Architecture Pre-Check
`openkor-steam-bridge` SHALL locate Valve's Steamworks library in priority order (`--lib`/`OPENKOR_STEAM_API_LIB` → exe dir → `--game-dir` → bounded macOS/Linux Steam `libraryfolders.vdf` auto-discovery), pre-checking Mach-O/ELF/PE CPU architectures before loading, skipping macOS TCC roots (`/Volumes`, `Desktop`, `Documents`, `Downloads`), and never crawling directories on Windows.

#### Scenario: Incompatible architectures and macOS TCC roots are skipped safely
- **WHEN** candidate discovery encounters a wrong-architecture binary (e.g., `x86_64`-only `.dylib` on `arm64`, or 64-bit `.dll` on `i686`) or a macOS Steam library entry under `/Volumes`, `Desktop`, `Documents`, or `Downloads`
- **THEN** the candidate is rejected before dynamic loading and TCC-protected roots are skipped without triggering OS privacy prompts.

#### Scenario: Missing library or inactive Steam client fails gracefully
- **WHEN** no compatible Steamworks library is found or the local Steam client is not running
- **THEN** `openkor-steam-bridge` emits `UNAVAILABLE <reason>` on `stdout` and exits cleanly with status `0` without hanging or crashing.

### Requirement: Dynamic Flat-API Session Lifecycle and Line-Based IPC Protocol
`openkor-steam-bridge` SHALL set `SteamAppId` (default `4487840`), initialize Steamworks (`InitFlat`→`InitSafe`→`Init`) and `ISteamUserStats` (`v013`→`v012`→`v011`), emit the initial `SNAP_*`/`READY` state, execute `UNLOCK`/`ADD`/`RAISE`/`QUIT` with retry queuing and `StoreStats`, honor `--read-only`, and call `SteamAPI_Shutdown` on `QUIT` or `stdin` EOF.

#### Scenario: Read-only handshake and EOF shutdown leave Steam state untouched
- **WHEN** `openkor-steam-bridge --read-only` connects to a running Steam client owning App ID `4487840` and receives `UNLOCK`/`ADD`/`RAISE` followed by `QUIT` or `stdin` EOF
- **THEN** it emits the account's current `SNAP_ACH` and `SNAP_STAT` lines followed by `READY`, ignores mutating commands without calling `SetAchievement`/`SetStatInt32`/`StoreStats`, and terminates cleanly via `SteamAPI_Shutdown`.

### Requirement: Single-Archive Cross-Platform Release Bundling
`tools/package_macos_app.py` and `.github/workflows/release.yml` SHALL keep one release archive per desktop OS/architecture while bundling `openkor-steam-bridge` inside `OpenKOR.app/Contents/MacOS/` on macOS, alongside `openkor` on Linux, and compiled for `i686-pc-windows-msvc` alongside `openkor.exe` on Windows (without shipping proprietary Valve libraries or altering Android APKs).

#### Scenario: macOS bundle packages and signs helper inside OpenKOR.app
- **WHEN** `tools/package_macos_app.py` packages `openkor` with `--steam-bridge <path>`
- **THEN** `OpenKOR.app/Contents/MacOS/openkor-steam-bridge` is bundled with executable permissions, passes `codesign --verify --deep --strict`, and remains a single `.app` bundle.
