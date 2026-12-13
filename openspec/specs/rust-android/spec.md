# rust-android Specification

## Purpose

Provides the thin Android `cdylib` entry shell (`crates/openkor-android`), `GameActivity 4.4.0` + `winit` + `GameTextInput` + `logcat` integration, Storage Access Framework retail-asset import into app-private `HostFs` storage, immersive landscape/cutout/Back-key handling, and reproducible ARM64 Gradle + `cargo-ndk` APK/AAB packaging.

## Requirements

### Requirement: Thin Android cdylib Entry Point, Logcat, and GameTextInput Sync
`crates/openkor-android` SHALL compile as a `cdylib` + `rlib` crate exporting `#[unsafe(no_mangle)] pub fn android_main(app: AndroidApp)` (Rust ABI, zero `extern "C"`, zero `unsafe` blocks/fns) on Android, route logs to `logcat`, boot `LiveGameSession` with `start_in_menu = true`, poll `GameTextInput` (`app.text_input_state()`) deltas into UTF-8 `TextInput`/`Backspace` events for Latin and Cyrillic IMEs, and compile host tests on desktop with zero Android dependencies.

#### Scenario: Android crate builds and passes unit tests on desktop and Android targets
- **WHEN** `cargo test --workspace` runs on macOS/Linux/Windows and `cargo ndk -t arm64-v8a build -p openkor-android` runs for `aarch64-linux-android`
- **THEN** desktop builds pull zero Android-only crates and pass host unit tests in `crates/openkor-android`, and the Android build emits `libopenkor_android.so` exporting `android_main` with 16 KB ELF alignment and no `libc++_shared.so` dependency

#### Scenario: Surface suspend and resume preserve engine state and recover audio
- **WHEN** Android delivers `Suspended` followed by `Resumed` while `OpenKorGameActivity` is running
- **THEN** `InteractiveGameApp` pauses audio, clears active touches, detaches the `wgpu::Surface` strictly before window drop, and reattaches the surface, syncs `viewport_size`, and resumes audio (rebuilding if invalidated) on resume

#### Scenario: Soft keyboard commits Latin and Cyrillic text into retail edit boxes
- **WHEN** a focused `RetailEditBox` activates IME on Android and the user types or deletes Latin or Cyrillic characters via Gboard/GameTextInput
- **THEN** `openkor-android` diffs `app.text_input_state()` and feeds corresponding `TextInput` and `Backspace` events into `LiveGameSession` so the edit box updates accurately

### Requirement: Android Retail Asset Resolution and Fail-Closed Validation
`crates/openkor-android` SHALL resolve the writable retail data root deterministically (preferring `<internal_data_path>/game`, falling back to `<external_data_path>/game` for `adb push` workflows) and validate case-insensitively that required retail markers (`TRUCK.INI` and `COMMON/`) exist before booting `LiveGameSession`, failing closed with a diagnostic log error if missing.

#### Scenario: Internal imported data takes precedence over external dev push
- **WHEN** both `<internal_data_path>/game` and `<external_data_path>/game` contain valid retail markers (`TRUCK.INI` and `COMMON/`)
- **THEN** asset resolution selects `<internal_data_path>/game` and mounts it as the writable `HostFs` root

#### Scenario: Missing or incomplete retail directory fails closed before engine boot
- **WHEN** neither candidate path contains both `TRUCK.INI` and `COMMON/` (case-insensitive)
- **THEN** validation returns a structured error identifying missing markers and `android_main` logs the error and exits cleanly without panicking

### Requirement: Android SAF Folder Importer and Setup-to-Game Launch Flow
The Android app SHALL launch into `SetupActivity` (Material 3 Views + `ViewModel`), forwarding to `OpenKorGameActivity` if valid assets exist in `filesDir/game` or `getExternalFilesDir(null)/game`, otherwise offering `.zip` (`OpenDocument`) and folder (`OpenDocumentTree`, `DocumentsContract` Cursor) pickers with path-traversal validation, up to 2-level single-wrapper unwrapping, rotation-safe async copy to `filesDir/game.importing`, `FLAG_KEEP_SCREEN_ON`, stale-staging cleanup, and atomic rename.

#### Scenario: Subsequent launches bypass setup when retail assets are present
- **WHEN** `SetupActivity` starts and valid retail markers (`TRUCK.INI` and `COMMON/`) exist in `filesDir/game` or `getExternalFilesDir(null)/game`
- **THEN** `SetupActivity` cleans up any stale `filesDir/game.importing`, starts `OpenKorGameActivity`, and finishes itself without displaying the SAF picker

#### Scenario: First-run SAF import validates, survives rotation, promotes atomically, and launches
- **WHEN** no retail assets are installed and the user selects a directory via `OpenDocumentTree` (either directly at the retail root or wrapping up to 2 nested single-directory levels containing `TRUCK.INI` and `COMMON/`)
- **THEN** selecting a directory missing `TRUCK.INI` or `COMMON/` or containing unsafe path segments shows an inline error without modifying `filesDir/game`, whereas selecting a valid retail directory holds `FLAG_KEEP_SCREEN_ON`, copies files in `viewModelScope` across configuration changes, removes any invalid prior `filesDir/game`, verifies `renameTo`, clears `FLAG_KEEP_SCREEN_ON`, and launches `OpenKorGameActivity`

#### Scenario: Cancelled or failed SAF import leaves no half-imported game directory
- **WHEN** the user cancels an in-progress import or an I/O error occurs during copying
- **THEN** `filesDir/game.importing` is deleted, `filesDir/game` does not become falsely marked valid, `FLAG_KEEP_SCREEN_ON` is cleared, and `SetupActivity` remains ready for retry

### Requirement: Android ZIP Archive Retail Asset Importer
`SetupActivity` SHALL offer `.zip` archive selection via `OpenDocument` alongside folder selection, streaming entries into `filesDir/game.importing` with Zip Slip, Zip Bomb, and collision rejection, Windows separator and `./` normalization, legacy Cyrillic (`IBM866`) fallback, OS-metadata skipping, up to 2-level single-wrapper folder unwrapping, determinate progress and free-space checks when archive size is known, and atomic promotion to `filesDir/game`.

#### Scenario: First-run ZIP import extracts flat or wrapped retail archive and launches
- **WHEN** no retail assets are installed and the user selects a valid `.zip` archive containing `TRUCK.INI` and `COMMON/` either at the archive root or inside up to 2 nested single-directory wrapper levels (optionally using Windows `\` directory separators, benign `./` prefixes, or OS metadata such as `__MACOSX/`, `.DS_Store`, `._*`, or `Thumbs.db`)
- **THEN** `SetupViewModel` extracts entries in `viewModelScope` across configuration changes, reports determinate percentage progress when `OpenableColumns.SIZE` is available, atomically promotes the retail root to `filesDir/game`, removes staging leftovers, and launches `OpenKorGameActivity`

#### Scenario: Legacy Russian Windows ZIP archives with non-UTF-8 entry names extract cleanly
- **WHEN** a user selects a `.zip` archive whose entry names are not valid UTF-8 (e.g., PKZIP OEM CP866 Cyrillic wrapper folder or save filenames without ZIP UTF-8 flag bit 11)
- **THEN** extraction catches charset decoding errors strictly on ZIP entry headers, wipes partial staging, retries with `IBM866` (or `windows-1251` if `IBM866` is unavailable) rather than aborting with `MALFORMED`, validates the retail markers, and promotes the extracted directory to `filesDir/game`

#### Scenario: Unsafe, malformed, oversized, or insufficient-space ZIP archives fail closed without modifying game directory
- **WHEN** a user selects a non-ZIP or empty file, an archive missing `TRUCK.INI` or `COMMON/` (including ambiguous multi-folder or >2-level-nested layouts), an archive containing path-traversal (`..`), Windows drive-letter, absolute-path, or file/directory collision entries, an archive exceeding the decompressed-size safety cap, or an archive larger than `filesDir.usableSpace` (after stale-staging cleanup)
- **THEN** import rejects the archive immediately without retrying fallback charsets on path-safety errors, deletes `filesDir/game.importing`, shows an inline error message, leaves any existing `filesDir/game` untouched, and keeps `SetupActivity` ready for retry

#### Scenario: Cancelled or interrupted ZIP import cleans staging directory
- **WHEN** the user cancels an in-progress `.zip` import or an I/O error occurs mid-extraction
- **THEN** extraction aborts without retrying fallback charsets, `filesDir/game.importing` is deleted, `filesDir/game` does not become falsely marked valid, and `SetupActivity` returns to a retryable state

### Requirement: Immersive Landscape GameActivity Shell and Single-Fire Back Navigation
`OpenKorGameActivity` (subclassing `androidx.games:games-activity:4.4.0` `GameActivity`) SHALL declare `<meta-data android:name="android.app.lib_name" android:value="openkor_android" />`, lock `sensorLandscape`, enable immersive sticky fullscreen with `shortEdges` cutout and `FLAG_KEEP_SCREEN_ON`, request `INTERNET` for `openkor-net`, and deliver system Back / Predictive Back as a single `Escape` press without double-firing.

#### Scenario: Fullscreen landscape and Back navigation stay inside in-game menus
- **WHEN** `OpenKorGameActivity` runs on Android API 26–36 and the user triggers button Back or Predictive Back gesture during gameplay or modal screens
- **THEN** `libopenkor_android.so` loads cleanly, system bars stay hidden in `sensorLandscape` with the screen awake, and each Back trigger delivers exactly one `Escape` event to pause gameplay or close the active modal

### Requirement: Reproducible ARM64 Gradle and cargo-ndk Packaging
The `android/` Gradle Kotlin DSL project SHALL target `minSdk = 26`, `arm64-v8a` ABI, depend on `androidx.games:games-activity:4.4.0` with `prefab` disabled (matching `android-activity 0.6.1`'s `c++_static` + `c++abi` linkage), invoke `cargo ndk -t arm64-v8a` automatically to stage `libopenkor_android.so` into `jniLibs/arm64-v8a/`, package icons from `assets/icons/kor_logo.png`, and assemble APKs/AABs via `./gradlew`.

#### Scenario: Single Gradle command builds a runnable ARM64 debug APK
- **WHEN** `./gradlew :app:assembleDebug` runs on macOS with `ANDROID_HOME`, `JAVA_HOME`, NDK, and `cargo-ndk` configured
- **THEN** Gradle builds `crates/openkor-android` for `aarch64-linux-android`, packages `lib/arm64-v8a/libopenkor_android.so` with 16 KB ELF `LOAD` alignment and only Android system `DT_NEEDED` libraries, and produces an installable debug APK

### Requirement: Complete Activity Config-Change Handling and Rollback-Safe Storage Promotion
`OpenKorGameActivity` SHALL declare `fontScale|locale|layoutDirection|touchscreen` in `android:configChanges` to avoid `winit` event-loop recreation crashes on runtime configuration changes, and `RetailGameStorage.promoteStagingDir` SHALL move any existing `game/` directory to a backup (`game.old`) before renaming staging so rename failures roll back cleanly without deleting player saves.

#### Scenario: Rename failure during Android game import preserves existing directory
- **WHEN** `RetailGameStorage.promoteStagingDir` promotes a staged directory over an existing `game/` directory and renaming staging to `game/` fails
- **THEN** `game.old` is restored back to `game/` and existing `.pl1` saves are preserved
