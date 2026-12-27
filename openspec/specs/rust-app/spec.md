# rust-app Specification

## Purpose

Provides the pure-Rust `winit` + `gilrs` application shell (`crates/openkor-app`) with a step-driven `update`/`render` lifecycle, Android `Suspended`/`Resumed` surface coordination, keyboard/CP1251/IME/mouse translation, controller/wheel/FFB mixing, 4:3 letterbox viewport math, monotonic/repeating timers, and frame pacing across Windows, Linux, macOS, and Android.

## Requirements

### Requirement: Safe Pure-Rust Shell with Step-Driven, Pump, and Headless Execution
`crates/openkor-app` SHALL declare `#![forbid(unsafe_code)]`, forbid stdout/stderr printing, provide a step-driven `AppDelegate` lifecycle backed by `winit` (`on_suspended` strictly before dropping `Arc<Window>`), expose a process-reusable `DesktopHost` via `pump_events` (including splash show/redraw, resize, and minimize helpers), and support `run_headless` with zero `winit`/`gilrs` OS initialization.

#### Scenario: Headless step loop drives delegate deterministically without OS windowing
- **WHEN** `run_headless` executes an `AppDelegate` configured to step for 5 frames and return `StepAction::Exit(42)`
- **THEN** `on_resumed` fires once, `on_update` fires 5 times with deterministic non-negative `dt_secs`, `on_suspended` fires on exit, no OS window or GPU surface is requested, and `run_headless` returns `Ok(42)`

#### Scenario: Lifecycle state machine tracks Suspended, Resumed, Minimized, and splash reveal
- **WHEN** `LifecycleMachine` starts hidden behind a splash window, receives resize `(1920, 1080)`, minimizes via `(0, 0)` or `on_minimized()`, restores, loses focus while in relative mouse mode, suspends, and resumes with `(1280, 720)`
- **THEN** minimizing sets `drawable_size() == (0, 0)` while retaining `scene_size() == (1920, 1080)`, focus loss clears relative mouse mode, `on_suspended()` increments `surface_epoch` and marks surface detached before window drop, `on_resumed(1280, 720)` marks surface creation needed, and splash events never leak into main-window quit/focus/resize/mouse handling

### Requirement: Keyboard, Cyrillic Layout, IME, Mouse, and Overlay Input Translation
The app shell SHALL translate `winit` key events (`physical_key`, `logical_key`, `text`), `Ime::Commit`, tracked modifiers, and physical-pixel mouse/wheel/delta events into canonical `KeyCode`, Win32 `VK_*`, strict CP1251 `WM_CHAR` bytes (`0` for unmappable/control chars), UTF-8 `TextInput`, cached-position `MouseButton`, and `dev_menu` Free Cam / cursor-capture controls.

#### Scenario: ASCII, Cyrillic layout, OS-shifted text, AltGr, and strict CP1251 map accurately
- **WHEN** key events arrive for `KeyEvent::text` (shifted Latin, `CapsLock`, Russian Cyrillic `А..Я`/`а..я`/`Ё`/`ё`/`№`, `AltGr`, literal `'?'`, and unmappable Unicode such as `'é'`/`'😀'`/`'\x7f'`), physical non-Latin scancodes, numpad/F1–F24 keys, `LSuper`/`RSuper`, and `Ime::Commit`
- **THEN** physical scancodes resolve Win32 `VK_*` without double-shifting OS-translated text, strict CP1251 lookup returns `0` for unmappable/control chars and `b'?'` only for `'?'`, `TextInput` emits printable UTF-8 from both `KeyEvent::text` and `Ime::Commit`, `keycode_to_simple_vk(LSuper/RSuper)` returns `VK_MENU` while `keycode_to_vk` returns `VK_LWIN`/`VK_RWIN`, and Free Cam blocked keys are classified accurately

#### Scenario: Physical-pixel mouse buttons, wheel, relative delta, and cursor arbitration work consistently
- **WHEN** cursor movement updates cached physical `(x, y)` before `MouseInput`, mouse wheels report line or pixel deltas, relative mouse mode is toggled on/off or focus is lost, or an overlay captures the mouse
- **THEN** `MouseButton` carries the last cached physical `(x, y)`, wheel deltas normalize consistently, `MouseDelta` emits only when `relative_mouse_mode && focused`, and effective cursor visibility resolves to `overlay_capturing_mouse || (!game_cursor_hidden && !relative_mouse_mode)`

### Requirement: Unified Controller, Steering Wheel, and Force Feedback Engine
`GamepadManager` SHALL enumerate and poll gamepads/wheels/joysticks via `gilrs` on non-Android targets (skipped in headless mode; zero-hardware stub on Android), negate stick Y-axes to match DirectInput, scale triggers (`LeftTrigger2`/`RightTrigger2`) and deadzones (`0..=9500`), map 8-way D-pad POV, mix 16 Force Feedback slots (`Periodic`, `Constant`, `Condition`, `Damper`) with bitflag commands, and support deterministic `VirtualGamepad` injection.

#### Scenario: Virtual and gilrs controllers scale axes, deadzones, 11 buttons, and 8-way POV
- **WHEN** a `VirtualGamepad` or `gilrs` controller reports stick X/Y (with deadzone `2000`), analog triggers `[0.0..1.0]`, the 11 standard gamepad buttons, unmapped axes/buttons, and all 8 D-pad combinations plus opposing `up+down`
- **THEN** stick Y-axis up maps negative (`-1000`), inputs inside the deadzone map to `0`, outside inputs rescale linearly to `[-1000, 1000]` (triggers `[0, 1000]`), buttons populate indices `0..11` with `0x80`, opposing D-pad directions map to `0xFFFFFFFF`, and unmapped devices iterate deterministically sorted by code

#### Scenario: Force feedback mixer preserves slot allocation on Reset/StopAll and synthesizes rumble
- **WHEN** `Constant` (initial gain from `abs(param)`) and `Periodic` FFB effects are created (1-based IDs `1..=16`), updated, restarted as timed one-shots (`60..=1500 ms` clamp), paused/continued, reset via `FfbCommand::Reset`/`StopAll` bitflags, and destroyed via `destroy_all`
- **THEN** `(low, high)` rumble mixes follow exact weights clamped to `[0, 65535]`, expired one-shots clear running state, `Pause` zeroes output without deleting slots, `Reset`/`StopAll` stop running effects while keeping slots allocated (`inUse`), and `destroy_all` frees all slots

### Requirement: 4:3 Letterbox Viewport Math, Repeating Timers, and Frame Pacer
`crates/openkor-app` SHALL provide deterministic 4:3 letterbox rectangle computation (landscape and portrait), bidirectional physical-pixel client↔logical coordinate mapping, a 16-slot repeating monotonic window timer scheduler (with in-place update and `cancel_owner`), and a configurable FPS pacer (`0..=1000`) with VSync cadence snap, post-sleep deadline commit, and reset.

#### Scenario: Letterbox rectangle and mouse coordinate mapping preserve 4:3 proportions on widescreen and portrait
- **WHEN** an `800x600` logical canvas is presented on `1920x1080` (16:9), `3440x1440` (21:9), or `1080x2400` (portrait)
- **THEN** `letterbox_rect` returns the centered 4:3 rectangle (`1440x1080` at `x=240`, `1920x1440` at `x=760`, `1080x810` at `y=795`), and `map_client_to_logical` / `map_logical_to_client` round-trip interior points within 1 logical pixel while clamping border clicks to `[0, logical-1]`

#### Scenario: Repeating timers handle updates/cancellation and frame pacer commits post-sleep deadlines
- **WHEN** repeating timers are registered, updated in place by `(owner_id, timer_id)`, fired monotonically, and cancelled via `cancel_owner`, and `FramePacer` runs under `max_fps = 60` (both VSync-blocked and unthrottled) and `max_fps = 0`
- **THEN** duplicate `(owner_id, timer_id)` updates without allocating a second slot, `cancel_owner` clears all timers for that window, due timers fire in slot order with rescheduled deadlines, `FramePacer` snaps without sleeping when VSync blocked near cadence, `commit_after_sleep` prevents drift, and `reset` / `max_fps = 0` yields zero sleep

### Requirement: Runnable Pure-Rust 3D Retail Map Viewer Binary
`crates/openkor-app` SHALL provide a `#![forbid(unsafe_code)]` binary (`openkor_viewer`) that loads retail assets through case-insensitive `Vfs` and renders interactive 3D maps (`ENV/ap`, `ENV/aa` with terrain, `ENV/ak`, `ENV/bf`/`bd` with marine sea, or any `--map <code>`), `COMMON/TRUCKS.B3D` vehicles, weather/lighting presets, and a live rear-view mirror via `AppDelegate` and `openkor-render`.

#### Scenario: Interactive viewer controls switch maps, presets, mirrors, and survive suspend/resume cleanly
- **WHEN** `openkor_viewer` runs on retail assets via `run_app` (`winit` + `wgpu`) and receives keyboard/mouse navigation, map hotkeys (`1..4`), mirror toggle (`M`), weather preset cycle (`L`), fog toggle (`F`), vehicle toggle/cycle (`T`/`N`), minimize/restore, or `on_suspended` followed by `on_resumed`
- **THEN** the viewer reloads or updates the active cluster/emitters without leaking GPU textures, reattaches the existing `RenderEngine` via `resume_surface` on resume without invalidating cached `TextureId`s, and maintains responsive free-fly Z-up Hor+ camera navigation

#### Scenario: Headless snapshot mode renders deterministic offscreen frames without an OS display
- **WHEN** `openkor_viewer` is invoked with `--headless-render <output.ppm>` and `--map <code|path>` (e.g., `ap`, `aa`, `ak`, `bf`)
- **THEN** the binary renders the selected retail location offscreen via `RenderEngine::new_offscreen` with zero OS window creation, writes a valid binary `P6` PPM image, and exits cleanly with status code `0`

### Requirement: Pure-Rust `openkor-headless` Executable and Hard Oracle v2 Parity Stop-Gate
`crates/openkor-app` SHALL provide a `#![forbid(unsafe_code)]` pure-Rust `openkor-headless` binary (`src/bin/openkor-headless.rs`) wiring `HostFs`, `NativeWorldHost`, `HeadlessMenuShell`, `ScenarioRunner`, and `openkor-oracle` codecs to honor all `tools/run_scenarios.py` environment variables and pass the Wave B Oracle v2 parity stop-gate without polluting headless physics RNG with C++ render-side draws.

#### Scenario: `openkor-headless` passes pure-Rust baselines, C++ bit-exact prefix checks, deep scenarios, and bidirectional `.pl1` round-trips
- **WHEN** `tools/run_scenarios.py` runs `--exe target/release/openkor-headless.exe --suite deep` and bidirectional `--save-roundtrip` (`openkor-headless -> king_rev_arm64` and `king_rev_arm64 -> openkor-headless`)
- **THEN** all 3 `.rec` replays match pure-Rust baselines (`tests/oracle/rust/*.ref.dump`, `600`/`992`/`1685` frames) AND bit-exact C++ v2 prefixes against `tests/oracle/*.ref.dump` (`menu_idle` `F0..F599`, `short_drive` `F0..F360`, `ai_traffic` `F0..F651`), all 11 `.scn` scripts (`01..10.scn` + `full_gauntlet x2`) pass with `tracked=0`, both cross-binary `.pl1` round-trips pass with live world state (`4967936B`, `992` frames), and `crates/legacy-ffi` (`503` exports) and `src/` remain untouched

### Requirement: Reusable Pure-Rust Live Driving Session (`step_sim` / `render`) and World Renderer
`crates/openkor-app` SHALL provide a `#![forbid(unsafe_code)]` library module (`live_game`) composing `NativeWorldHost`, `openkor-render`, `openkor-audio`, keyboard bindings, and `GamepadManager` with fixed-step `step_sim(dt_secs)` and read-only `render(engine, alpha)` that preserves simulation determinism and Android `Suspended`/`Resumed` GPU and audio lifecycle safety.

#### Scenario: Rendering every frame produces bit-exact Oracle snapshots identical to headless stepping
- **WHEN** two `NativeWorldHost` sessions start identically on retail assets and advance `N` fixed-step frames, with session A never rendering and session B executing `LiveWorldRenderer::render` offscreen every frame (including sky, terrain/marine, map rooms, live vehicles, and rear-view mirror)
- **THEN** every frame's `OracleFrameSnapshot` from session B matches session A bit-for-bit, proving `render(alpha)` leaves `SceneGraph` and simulation PRNG/state unperturbed

#### Scenario: Dynamic room streaming and suspend/resume keep GPU assets and audio healthy
- **WHEN** `LiveGameSession` syncs newly streamed or unloaded map clusters into `SceneAssetBank` and receives `on_suspended` followed by `on_resumed`
- **THEN** unmounted clusters release their cached GPU textures without leaking, newly mounted clusters register their `.res` packs automatically, audio pauses on suspend and resumes on resume, and `RenderEngine` detaches/reattaches its surface cleanly

### Requirement: Runnable Pure-Rust Interactive Driving Binary (`openkor`)
`crates/openkor-app` SHALL provide a `#![forbid(unsafe_code)]` executable (`openkor`) that boots retail assets via `HostFs`, starts a new game or loads a `.pl1` save, supports interactive desktop driving (`winit` + `gilrs`) and deterministic headless offscreen rendering (`--headless-frames`, `--headless-render`) with silent audio and zero C++/FFI dependencies.

#### Scenario: Headless offscreen mode drives `NativeWorldHost` and writes a non-blank PPM image
- **WHEN** `openkor` is invoked with `--game-dir ../game --headless-frames 15 --headless-render <out.ppm>`
- **THEN** `openkor` boots retail assets, starts a new game, steps 15 simulation frames in silent-audio mode with zero OS window creation, renders the live 3D world offscreen via `RenderEngine::new_offscreen`, writes a valid binary `P6` PPM image with non-uniform scene pixels, and exits with status code `0`


### Requirement: Multi-Touch Event Support and Full Pure-Rust UI Integration in `openkor`
`crates/openkor-app` SHALL expose `TouchEvent`/`TouchPhase` via a default `AppDelegate::on_touch` method wired from `winit` for Android touch controls (without modifying `crates/legacy-ffi`), and SHALL integrate `openkor-ui` and `UiRenderer` into `LiveGameSession` and `openkor` supporting `MainMenu <-> InGame <-> EscMenu <-> Economy/Radio/Service <-> DevMenu` transitions while keeping rendering Oracle-invariant and preserving `--skip-menu` / `--headless-frames` CLI compatibility.

#### Scenario: Interactive session boots into MainMenu and enters live gameplay
- **WHEN** `LiveGameSession` starts with default menu mode and receives input selecting `Single Player -> New Game`
- **THEN** the session transitions from `MainMenu` into `InGame`, boots the world via `NativeWorldHost`, steps simulation only while unpaused in-game, and renders 3D world plus HUD/overlays cleanly.

#### Scenario: Headless and direct-drive CLI modes remain backward compatible
- **WHEN** `openkor` is invoked with `--skip-menu`, `--profile`, or `--headless-frames N --headless-render out.ppm`
- **THEN** it enters `InGame` directly, renders the 3D world and HUD into the offscreen target, and leaves simulation state bit-exact invariant across `render()`.

### Requirement: 1:1 Retail 3D Cab Gauges (`Car_SetGauges`) and Live Retail HUD Telemetry
`LiveWorldRenderer` SHALL animate interior 3D cabin gauge needles (`{prefix}TachoSpace`, `{prefix}SpeedSpace`, `{prefix}FuelArrowSpace` via `gauge_params_2056[0..5]`) in Cab view with unconditional `SceneGraph` restore, and `LiveGameSession` SHALL load `mess.txt` and build a strictly read-only retail `HudSnapshot` from `NativeWorldHost`.

#### Scenario: 3D cab gauge animation leaves `SceneGraph` and Oracle snapshots invariant
- **WHEN** `LiveWorldRenderer::render` draws a frame in Cab view (`camera_mode == 0`) with nonzero vehicle speed, RPM, and fuel
- **THEN** the speedometer, tachometer, and fuel needle nodes rotate during the cab pass and are restored to their exact original local matrices immediately after the pass, leaving `OracleSnapshot` bit-identical to headless simulation.

#### Scenario: Live HUD snapshot populates retail telemetry strictly read-only
- **WHEN** `LiveGameSession::build_hud_snapshot` runs during gameplay
- **THEN** it extracts `VehicleHudLightsSnapshot`, 19 `AiWorld::player_get_state` lights, turn signal, carried orders, competitor car list, town flags, active obstacles, and `mapSto`/`mapPark` nodes without mutating `NativeWorldHost` state.

### Requirement: Frozen Scene Backdrop Capture, Retail Loading Presentation, and `.pl1`/INI Persistence
`LiveGameSession` SHALL capture `RenderEngine::snapshot_scene()` inside `render()` when entering ESC menus or singleplayer `F1–F3` overlays (re-arming on resize/resume), pause simulation during `F1–F3` without showing `m16\pause.msk`, present the retail `loadpix`/`loadrunner` loading screen before deferred world loads, capture downsampled quantized `72×54` `Pl1Thumbnail`s on ESC Save, apply 4-bus ESC Sound volumes, and persist driver profiles, `$dev_000` keybindings, and `TRUCK.INI` via `Vfs`.

#### Scenario: F1–F3 freeze preserves Oracle invariance and hides manual pause banner
- **WHEN** `LiveGameSession` opens `F1`, steps frames while `F1` is open, and then dismisses `F1` with `Esc`
- **THEN** simulation frame counter and vehicle state remain frozen while `F1` is open, `m16\pause.msk` is not emitted, `GrabbedBackdrop` displays behind `BackF1.txr`, and dismissing with `Esc` resumes simulation cleanly.

#### Scenario: ESC Save writes a `72×54` thumbnail readable by SinglePlayer Load
- **WHEN** a live session opens `EscMenu -> Save`, saves to a `.pl1` profile via `Vfs`, and returns to `MainMenu -> SinglePlayer`
- **THEN** the written `.pl1` save contains a valid `3988`-byte `cont` thumbnail (`SaveThumbHdr100` + `72×54` `LOAD.RES` indices) displayed in the `SinglePlayer` preview box while preserving headless `save_game` bit-exact Oracle behavior.

### Requirement: Live Economy Triggers, F4/F5 Audio/Backdrop Wiring, and Full `dev_menu` Integration in `openkor`
`LiveGameSession` SHALL wire retail zone/proximity triggers, `F4`/`F5`/`Num+`/`Num-`/`F11`/`~` inputs, cab park/restore for live-3D Gas/Service screens, frozen `GrabbedBackdrop` for F4/F5/End-Game, real economy/voice SFX (`WorldAudioPresenter`), `dev_menu` simulation pause/`+1 frame`/background cheats/3D traffic & light label projection/in-game scenario runner, and contextual touch controls while keeping `render()` bit-exact Oracle-invariant.

#### Scenario: Live session renders retail economy screens and dev_menu with bit-exact Oracle invariance
- **WHEN** `LiveGameSession` opens F4 Exchange, F5 CB Radio/Conversation, Gas Station, Service Station, End-Game Viewer, or `dev_menu` (`F11`) and executes real actions or offscreen renders
- **THEN** every screen renders its retail `esc16.RES` artwork or Cyrillic `dev_menu` cleanly, executes non-stubbed `NativeWorldHost` mutations, plays retail SFX, and preserves bit-exact Oracle invariance during `render()`.

### Requirement: Live World FX, Fader Lights, Spatial Audio, and Secret-Road Map Refresh
`LiveWorldRenderer` and `LiveGameSession` SHALL render skidmark/shadow/headlight decals, debris/spray/skid/crash FX, `VehGlowTable`/`EffectPool` glares, police siren/beacon/cargo switches, `FaderList` dynamic point lights, cab dashboard switches, and outside-cab mini-panels, drive 3D spatialized audio + full retail SFX, and rebuild the map road cache immediately when `map_roads_dirty` is set.

#### Scenario: Newly discovered secret road appears immediately on map and fader lights illuminate scene
- **WHEN** the player discovers a secret road or triggers a `FaderList` flash light during live play
- **THEN** the map road cache rebuilds on the next tick revealing the road and active `fader_lights` illuminate nearby geometry in main and mirror passes

### Requirement: Live `.tr` Replay Playback/Recording, `F6` PNG Screenshots, and Paused Cheats
`LiveGameSession` SHALL support live `.tr`/`.mvp` replay recording and playback from the `Records` screen, capture `F6` lossless 24-bit RGB PNG screenshots (`screenshots/ddphotoNNNN.png` + `photoSound`, Deviation `DEV-029`) via `Vfs` and `RenderEngine` readback, edge-trigger `Space` ignition (`action 41`) with `mess[117]`/`mess[118]` prompts, and dispatch classic retail cheat codes while paused.

#### Scenario: Pressing F6 writes sequential PNG screenshot via Vfs
- **WHEN** the player presses `F6` during gameplay
- **THEN** `LiveGameSession` reads back the rendered frame, encodes a lossless 24-bit RGB PNG, writes the next sequential `screenshots/ddphotoNNNN.png` through `Vfs`, updates the on-screen notice, and plays `photoSound`

#### Scenario: Sequential numbering avoids colliding with legacy BMP and existing PNG screenshots
- **WHEN** `screenshots/` already contains legacy `ddphotoNNNN.bmp` files, existing `ddphotoNNNN.png` files, or mixed-case names
- **THEN** `next_screenshot_path` computes `max_seen + 1` across both `.bmp` and `.png` entries (starting at `0000` when none exist) and returns `screenshots/ddphoto{next:04}.png`

### Requirement: 6-Channel Force Feedback, Wheel/Gamepad Remapping, Runtime Graphics Options, and Cab FOV
`LiveGameSession` and `openkor` SHALL drive all 6 retail Force Feedback channels into `GamepadManager.ffb` scaled by `opts.ffb_force`, apply configurable deadzones, split-pedal mode, `$dev_001+` axis/button bindings, and gamepad driving buttons, apply `TRUCK.INI` `video`/`grf`/`dtl` options at runtime (window size/fullscreen, `detail_level`, `LodConfig`, `far_z`), and adjust Cab-view FOV (`xpyramid` `1.2..2.0`) on `Home`/`End`.

#### Scenario: Applying Graphics options and pressing Home/End in Cab view takes immediate effect
- **WHEN** the user applies a new resolution/detail preset in Graphics Options or presses `Home`/`End` in Cab view
- **THEN** `openkor` updates window/fullscreen state and scene `detail_level`/`LodConfig`/`far_z` immediately, and Cab-view `xpyramid` adjusts smoothly within `1.2..2.0` and persists to `TRUCK.INI`

### Requirement: Live Session Gameplay, VFX, and Audio Parity Wiring
`LiveGameSession` and `LiveWorldRenderer` SHALL wire Arcade Service Station auto-repair (`case 15`), presentation-only `SwitchAnimator("Faza8Key")`, tanker fire/explosion bursts (`BlowProcessTank`), altitude-faded `rainSound`, B3D Kind 25 world audio sources, `emptytankSound` HUD warning triggers, `BackWin`/`BackLoose*` music stop, and `TRUCK.INI` `skyzb`/`skyfun` + `[INSTALL] music` settings while keeping Oracle v2 simulation state strictly invariant.

#### Scenario: End-game screen stops music and snow altitude silences rain audio
- **WHEN** `LiveGameSession` enters `BackWin`/`BackLoose*` or moves the camera above `475 m` in snow precipitation
- **THEN** music playback stops on end-game entry and `WorldAudioFrame::rain_intensity` drops to `0.0` above `475 m` while simulation RNG and Oracle snapshots remain bit-exact.

### Requirement: Live Visual, Lighting, Shadow, and Spatial Audio Polish Wiring
`LiveGameSession` and `LiveWorldRenderer` SHALL wire `shadtree0`/`shadtree1` tree shadows, `build_object_decal` bridge shadows, 3-layer headlights (`VehGlowTable` + wall-clipped `Fx_Beam` + Layer 2 `kind = 1`), `BACKFILES` backdrops, cab daylight modulation, `Effects_FromSettings` gates, corner-projected skidmarks, `Sign_Swing` tree sway, Kind 25 `CopSiren`, turn-hint `emptytankSound`, and 3D-panned impacts while keeping Oracle v2 simulation bit-exact.

#### Scenario: Full visual and audio polish preserves bit-exact Oracle invariance
- **WHEN** `LiveGameSession` steps and renders frames with all Packet A–C polish features active
- **THEN** `LiveWorldRenderer::render` leaves `SceneGraph` and simulation PRNG strictly invariant and `openkor-headless` passes `--suite deep` (`14/14`) without regressions.


### Requirement: Retail Windscreen Droplet Masks & Explosion/Dust VFX
`LiveWorldRenderer` MUST stamp decoded retail `5×5` `txr\glass_1.msk`/`glass_2.msk` droplet sprites onto `WindscreenRainState`, emit ballistic burning debris with smoke trails on fuel-pump/tanker blasts and `0.3 s` `Blow_Construct` hood fire fountains, and tint `WheelDust` with retail `DustColor` (`252..254`) and spiral drift.

#### Scenario: Retail 5x5 droplet mask stamps multiple shaded pixels and clears under wiper
- **WHEN** `WindscreenRainState` loads `txr\glass_1.msk` and stamps a raindrop
- **THEN** multiple non-zero shaded pixels matching the `5×5` mask appear on the `256×256` windshield buffer and are cleanly erased when the wiper blade sweeps across them.

#### Scenario: Ballistic burning debris spawns smoke trail puffs during flight
- **WHEN** a gas-station fuel pump or class-3 tanker explodes
- **THEN** ballistic burning embers travel under gravity and emit trailing smoke puffs along their trajectory without modifying simulation state.

### Requirement: Off-Road EmptyTankWarn & External-Camera 3D Engine Audio
`LiveGameSession` MUST drive the 4th `emptytankSound` HUD trigger from `core.ai_drivers.player_lat_margin_696348` (`80.0 < st < 100.0`) and forward external-camera 3D engine pan to `WorldAudioPresenter`.

#### Scenario: Off-road margin 80..100 m triggers EmptyTankWarn without turn-signal shortcut
- **WHEN** the player vehicle has road-tracking flag `0x2000` set and `player_lat_margin_696348` is strictly between `80.0` and `100.0`
- **THEN** `LiveGameSession` emits `WorldAudioEvent::EmptyTankWarn` on retail cadence without perturbing deterministic simulation state.

### Requirement: Render-Only Pose and Time Interpolation Across Unlocked Frame Rates
`LiveGameSession` and `LiveWorldRenderer` SHALL cache start-of-tick `prev` poses right before `host.step_frame()` (camera, `eye_frame_mat_1568`, vehicles/wheels/rock/wraparound sirens, cab & chase-panel gauges/wipers, `game_time`), blend `prev -> live_host_curr` across all 4 `collect_visible_interpolated` passes, shadows, and cab lighting, slew `cab_look_yaw` in `step_sim` at real render `dt`, and snap on loads, teleports, mode/`look_dir`/type changes, or jumps `> 25 m`.

#### Scenario: Sub-tick alpha blends camera, cab eye, vehicles, shadows, sirens, gauges, and scene nodes cleanly
- **WHEN** a live session advances fixed simulation frames with a moving truck, spinning wheels, rotating police siren across `2π`, cab gauges/wipers, and a moving dynamic scene node, and renders at `alpha = 0.0`, `0.5`, and `1.0`
- **THEN** `alpha = 0.5` interpolates camera, `eye_frame_mat_1568`, chassis, upright ground shadow, wheels, forward-wrapping `siren_phase`/`beacon_angle`, cab & chase-panel needles, wipers, scene nodes, and monotonic `render_frame_time` cleanly, while `look_dir_1396` changes, teleports `> 25 m`, or paused `dev_menu` teleports reflect immediately without wrong-way whip or stretch

#### Scenario: Render interpolation preserves bit-exact Oracle invariance and pause/lockstep stability
- **WHEN** `LiveWorldRenderer::render` executes at arbitrary `alpha` in `[0.0, 1.0]`, pauses (`P` or `F1–F3`), hits replay EOF/end-game mid-substep, single-steps (`+1 кадр`), or runs in lockstep/headless capture mode
- **THEN** every `OracleFrameSnapshot` remains bit-identical to unrendered headless stepping, `$$WeldingSparkles` stays gated on simulation `game_time`, `cab_look_yaw` slews identically at 60 vs 240 FPS without double-stepping on redraws, manual pause holds `last_render_alpha`, and substep-break pause / single-step / lockstep / headless capture render at exact `alpha = 1.0`

### Requirement: Unlocked FPS Frame Pacing, Dynamic VSync, and Tri-State CLI in `openkor`
`openkor` SHALL wire adaptive `FramePacer` + `MonotonicClock` and dynamic `RenderEngine::set_vsync`, configured by tri-state CLI flags (`--vsync`, `--no-vsync`, `--max-fps`, `--lockstep`, `--no-interp`, `--msaa`, `--render-scale`, `--no-lod`, `--lod`) over `openkor.ini` without clobbering disk defaults, while keeping `openkor-headless` strictly 1:1 60 Hz lockstep.

#### Scenario: Tri-state CLI flags and runtime `dev_menu` settings configure VSync, FPS cap, and lockstep cleanly
- **WHEN** `openkor` starts with omitted CLI flags (reading `openkor.ini`), with explicit `--no-vsync --max-fps 144 --render-scale 0.75 --no-lod` or `--lod` or `--lockstep`, or receives a runtime `OpenKorGraphics`/`dev_menu` action
- **THEN** omitted CLI flags honor `openkor.ini` (migrating from `dev_menu.ini` once if absent), explicit CLI flags override runtime settings without overwriting `openkor.ini` (including persisted `preset`), invalid `--render-scale` values fail closed during CLI parsing, `RenderEngine::set_vsync`/`set_render_scale` apply at boot and live, `FramePacer` paces caps accurately and resets on suspend/minimize, and `openkor-headless` remains unaffected

### Requirement: Step-Driven Pure-Rust Movie Player with A/V Sync and Letterbox Presentation
`crates/openkor-app` SHALL provide a step-driven `MoviePlayer` (`openkor-formats` AVI/Cinepak/Indeo 5 + `openkor-audio` `avi_*` + `openkor-render` `upload_rgba8_mips`/`draw_2d_quads`) that syncs video to `avi_played_bytes()` while live audio plays, switches to monotonic `dt` after audio drains or when `WorldAudioPresenter::is_silent()` / no PCM applies, renders aspect-preserving centered letterboxed frames, hides the OS cursor, and destroys GPU textures on exit/shutdown.

#### Scenario: Video frames stay synchronized and finish cleanly even when PCM audio is shorter than video
- **WHEN** `MoviePlayer` plays any 12 fps retail `.avi` or `.bne` clip whose PCM audio drains slightly before the final video frame (e.g., `TRw.bne`, `trp.bne`)
- **THEN** it feeds PCM chunks with backpressure safety, syncs frames via `avi_played_bytes()` while audio plays, switches seamlessly to monotonic `dt` once audio drains, uploads RGBA8 frames to a reused GPU texture, and reaches EOF without hanging

#### Scenario: Silent-audio, missing-device, and missing-audio playback use monotonic clock fallback
- **WHEN** `WorldAudioPresenter::is_silent()` is true (explicit `--silent-audio` or automatic silent fallback) or an AVI lacks a valid PCM stream
- **THEN** `MoviePlayer` advances frames using elapsed monotonic frame time and completes cleanly at EOF without stalling on frame 0

### Requirement: All 10 Retail Movie Triggers, Path Normalization, Skip Input, and Headless Isolation
`LiveGameSession` and `openkor` SHALL wire all 10 retail movies (`Kotr.avi` intro, `KotrDemo.avi`, optional `KotrNewgame.avi` on `StartNewGame`, 4 mid-game `UiMovieKind` clips, and 3 end-game `pending_end_game` clips `\trirr`/`\trbn`/`\trw1`), normalizing `[INSTALL] movie=` / `.` VFS paths, pausing world substeps and music in-place, intercepting non-repeat skip inputs before UI/`dev_menu`, honoring `--no-movies`, and keeping `openkor-headless` movie-free.

#### Scenario: Startup intro, demo, and in-game clips pause/restore state and filter key auto-repeat
- **WHEN** a movie starts over gameplay or menu while keys are held
- **THEN** `LiveGameSession` breaks out of world substeps, clears held driving keys, pauses music in-place, ignores `Key { repeat: true }` and bare modifier keys (plus `Enter` in `Demo`), intercepts fresh skip presses/clicks/taps/gamepad buttons before `openkor-ui`/`dev_menu`, and transitions cleanly to `MainMenu`, resumed gameplay with music restored, or the deferred `EndGame` screen + stinger

#### Scenario: Missing or unreadable movie files degrade gracefully and Oracle stays bit-exact
- **WHEN** a referenced movie (such as optional `KotrNewgame.avi`) is missing, unreadable, or disabled via `--no-movies` or headless mode
- **THEN** playback skips immediately without crashing or stalling, `EndGame`/menu/gameplay transitions proceed normally, and `openkor-headless` Oracle v2 runs remain 14/14 bit-exact

### Requirement: Display Handle Forwarding Without Retaining Window Ownership
`crates/openkor-app` SHALL expose `AppContext::display_handle()` returning `Option<winit::event_loop::OwnedDisplayHandle>` captured from `ActiveEventLoop::owned_display_handle()` before `delegate.on_resumed` (and preserved/refreshed across suspend/resume), and `openkor` SHALL forward that display handle (not a cloned `Arc<Window>`) to `RenderEngine::new_with_surface`, preserving `suspend_before_drop` window teardown on Android and Wayland.

#### Scenario: Windowed startup forwards OwnedDisplayHandle and drops Window cleanly on suspend
- **WHEN** `DelegateAppRunner::resumed` creates the main window and invokes `InteractiveGameApp::on_resumed`, and later `on_suspended` runs
- **THEN** `AppContext::display_handle()` returns `Some(OwnedDisplayHandle)` in windowed mode (`None` in `run_headless`), `OwnedDisplayHandle` satisfies `openkor_render::wgpu::rwh::HasDisplayHandle + core::fmt::Debug + Send + Sync + 'static` (accepted by `InstanceDescriptor::new_with_display_handle(Box::new(..))`), `openkor` passes it to `RenderEngine::new_with_surface`, and `RenderEngine` holds no strong `Arc<Window>` reference after `suspend_surface` so the OS window drops cleanly on suspend

### Requirement: Secondary Keybinding Parity on Edge Actions, Joystick Preservation, Sync, and F1 Help
`LiveGameSession` SHALL match both `primary_keys` and `secondary_keys` for 1-frame edge actions (`20`, `38`, `41`), SHALL preserve non-keyboard codes (`>= 256`) when persisting `SaveKeyBindings`, SHALL route `Equal`/`Minus` strictly through their real VKs (`0xBB`/`0xBD`) rather than `UiKey::NumAdd`/`NumSub`, SHALL sync keyboard VKs across `1..=255`, and SHALL format F1 Help entries as `<primary>/<alt>` when two distinct keyboard slots are bound.

#### Scenario: Secondary bindings trigger edge actions, preserve joystick codes, and render in F1 Help
- **WHEN** a profile binds a secondary key to action `20` (camera), `38` (wipers), or `41` (ignition), has a `>= 259` joystick/shifter code on a slot when `SaveKeyBindings` commits, or displays compact defaults in F1 Help
- **THEN** pressing the secondary key triggers the 1-frame edge action identically to the primary key, `SaveKeyBindings` preserves existing `>= 256` codes on zeroed UI slots, `sync_ui_keybindings` preserves `1..=255`, `Equal`/`Minus` dispatch only via `0xBB`/`0xBD`, and F1 Help renders `<primary>/<alt>` (deduplicating identical keys) for dual-bound rows

### Requirement: Repeatable --mod-dir overlay CLI and OPENKOR_MOD_DIRS headless support
`openkor` SHALL accept repeatable `--mod-dir <path>` arguments (applied identically to interactive and `--headless-frames` runs) and `openkor-headless` SHALL accept `--game-dir <path>` (defaulting to cwd), repeatable `--mod-dir <path>`, and `OPENKOR_MOD_DIRS` (split via OS path-list separator with empty segments ignored; CLI `--mod-dir` overriding `OPENKOR_MOD_DIRS`) mounted via `OverlayVfs` over the writable base directory, failing closed on missing or non-directory mod paths.

#### Scenario: Multiple --mod-dir flags stack in last-wins priority over --game-dir
- **WHEN** `openkor` (interactive or `--headless-frames`) or `openkor-headless` is launched with `--game-dir <base> --mod-dir <mod1> --mod-dir <mod2>` (or `OPENKOR_MOD_DIRS` plus `--mod-dir` in `openkor-headless`)
- **THEN** files in `<mod2>` override `<mod1>`, CLI `--mod-dir` overrides `OPENKOR_MOD_DIRS`, `<mod1>` overrides `<base>`, saves and config writes stay in `<base>`, and launching without mod dirs keeps the direct `HostFs` path unchanged

#### Scenario: Missing or invalid --mod-dir path fails closed before session boot
- **WHEN** a user supplies `--mod-dir` (or non-empty `OPENKOR_MOD_DIRS` segment) pointing to a nonexistent path or a regular file, or omits the `--mod-dir` value
- **THEN** the binary exits with a non-zero exit code and a clear diagnostic error on stderr without silently ignoring the broken mod path

### Requirement: Common audio and UI palette resource pack resolution honors .rmp/.res/.pro
`openkor-app` (`live_game.rs`) and `openkor-render` (`ui_renderer.rs`) SHALL resolve `COMMON/COMMON` via `resolve_scene_res_path` (`.rmp` -> `.res` -> `.pro`) rather than hardcoding `"COMMON/COMMON.RES"` so modded `COMMON/COMMON.RMP`/`.PRO` packs supply common audio and UI palettes consistently with 3D scene assets.

#### Scenario: Modded COMMON/COMMON.RMP supplies common sounds and UI palette consistently
- **WHEN** an active `Vfs` provides `COMMON/COMMON.RMP` alongside `COMMON/COMMON.RES`
- **THEN** common scene loading, common sound loading, and UI base palette loading all resolve `COMMON/COMMON.RMP`

### Requirement: Retail Per-Edge Hidden Road Visibility in Map Cache
`LiveGameSession::rebuild_map_cache` SHALL determine whether a road edge starts hidden from its first road object (`edge.objects.first().is_some_and(|o| (o.flags & 0x20) != 0)`) matching retail `Map_BuildRoads`, omitting all objects of that edge until `map_reveal` is active or `(edge.flags & 0x200) != 0`.

#### Scenario: Mixed-flag hidden edge stays completely hidden until discovered
- **WHEN** `LiveGameSession::rebuild_map_cache` builds map road segments for a road network containing a mixed-flag hidden edge whose first object has flag `0x20` and subsequent objects lack `0x20` (such as retail `edge 753` in `room_bd12`)
- **THEN** zero segments of that edge are emitted while `(edge.flags & 0x200) == 0` and `map_reveal == false`, and all objects of that edge appear once `(edge.flags & 0x200) != 0` or `map_reveal == true`

### Requirement: LiveGameSession Multiplayer Lifecycle, CLI Flags, and Config Persistence
`crates/openkor-app` SHALL depend on `openkor-net`, own `NetTransport` and `NetSession` in `LiveGameSession`, parse `--mp-port` and `--mp-send-rate` in `openkor`, persist `trafm`/`daym`/`weatm` and `arcad` in `TRUCK.INI [EFFECTS]`, drive lobby polling, world startup, frame pumping, `ovation1Sound`, `score_rows`, `952`/`954` end-game/restart transitions, and clean shutdown teardown.

#### Scenario: CLI flags and TRUCK.INI multiplayer sliders round-trip cleanly
- **WHEN** `openkor` parses `--mp-port 28000 --mp-send-rate 60` and `LiveGameSession` saves and reloads `TRUCK.INI` with custom `trafm`/`daym`/`weatm` and `arcad` values
- **THEN** `LiveGameConfig` stores `mp_port = 28000` and `mp_send_rate_hz = 60` (rejecting `--mp-port 0` / invalid values fail-closed), and `TRUCK.INI [EFFECTS]` preserves `trafm`, `daym`, `weatm`, and `arcad` alongside singleplayer keys.

#### Scenario: LiveGameSession drives lobby actions, MP world load, scoreboard, and clean teardown
- **WHEN** `LiveGameSession` handles `UiAction::MpStartHost`, `UiAction::MpLaunchGame`, `UiAction::MpStartRace`, incoming `952(3/4/6)`/`954`/`PlayerLeft(host)`, and `UiAction::MpReturnToMainMenu` / `UiAction::QuitApp`
- **THEN** it transitions cleanly through `MpPopup::HostLobby` → `Loading` → `MpConnect` → `InGame` → `EndGame` with live `HudSnapshot::mp_mode`/`score_rows` updates, broadcasts `952(4)` on host exit, and destroys `NetSession` + `NetTransport` without leaking background threads on exit.

### Requirement: Reusable InteractiveGameApp Delegate in openkor-app Library
`crates/openkor-app` SHALL export `InteractiveGameApp` (frame pacing, `AdaptiveSleepMargin`, fullscreen hotkey classification, GPU surface init/resume/suspend, `viewport_size` sync on resume, audio pause/resume, cursor arbitration, IME active sync, and optional platform text-input poller) from its library API, gating desktop-only `set_title`/`take_pending_window_config` off on Android while keeping desktop `openkor` and `openkor-headless` unchanged.

#### Scenario: Desktop openkor delegates directly to library InteractiveGameApp
- **WHEN** `openkor` runs interactively or in `--headless-frames` mode after extraction
- **THEN** all CLI flags, fullscreen toggles (`Alt+Enter` / `Cmd+Ctrl+F`), frame pacing, window title updates, and headless PPM captures behave identically to before

#### Scenario: InteractiveGameApp syncs viewport size on resume and polls optional platform text input
- **WHEN** `InteractiveGameApp` handles `on_resumed` with physical window dimensions `(w, h)` and later steps frames while `LiveGameSession::wants_text_input()` toggles between `false` and `true`
- **THEN** `session.viewport_size` updates to `(w, h)` before touches arrive, `AppContext::set_text_input_active` tracks `wants_text_input()` transitions without redundant calls, and any registered text-input poller feeds UTF-8/Backspace events into `LiveGameSession`

### Requirement: Android Back Key Normalization to Escape
`crates/openkor-app` (`keymap.rs` and `runtime.rs`) SHALL map `NamedKey::BrowserBack | NamedKey::GoBack` and `WinitKeyCode::BrowserBack` to `VK_ESCAPE` (`0x1B`) and normalize `code` from `KeyCode::Unknown` to `KeyCode::Escape` when `logical_key` is `NamedKey::BrowserBack | NamedKey::GoBack`, so Android `PhysicalKey::Unidentified(Android(4))` Back events emit `KeyCode::Escape` and `UiKey::Escape`.

#### Scenario: Android Unidentified BrowserBack key emits KeyCode::Escape and UiKey::Escape
- **WHEN** `translate_window_event` processes `PhysicalKey::Unidentified(NativeKeyCode::Android(4))` paired with `Key::Named(NamedKey::BrowserBack)` (or `NamedKey::GoBack` / `WinitKeyCode::BrowserBack`)
- **THEN** it emits `AppEvent::Key` with `code = KeyCode::Escape`, `vk = VK_ESCAPE`, and `cp1251_char = 0x1B`, which translates to `UiKey::Escape` while leaving existing desktop/Cyrillic mappings unchanged

### Requirement: Dynamic Weighted CPU and GPU World-Loading Pipeline
`LiveGameSession` SHALL replace fixed 5-phase loading with a dynamic weighted CPU and GPU pipeline covering only required steps (`WorldLoadSession` milestones, session/map init, stale GPU unload, per-frame unregistered `.res` registration, conditional `TerrainRenderer` init, and a pre-`100%` hidden 3D GPU warmup pass), advancing at most one presented step per frame while keeping `boot_assets()` in `open()`, headless draining synchronous, and Oracle snapshots bit-exact.

#### Scenario: First load vs F9 quickload dynamically weight only required steps across 0%..100%
- **WHEN** `LiveGameSession` executes a first `NewGame` (unregistered `COMMON`/`TRUCKS`/`CABINES`/`ap` `.res` packs) versus a subsequent `F9` `LoadSave` where `COMMON`/`TRUCKS`/`CABINES` are already registered in `LiveWorldRenderer`
- **THEN** both loads report strictly non-decreasing progress across multiple visible intermediate checkpoints from `0.0` to `1.0`, the `F9` load omits already-registered `.res` cluster steps rather than jumping past them, and each step's progress update is presented on screen for at least one frame before that step executes.

#### Scenario: GPU warmup completes before `100%` without stalling `InGame` entry or perturbing Oracle state
- **WHEN** `LiveGameSession` runs with an attached `RenderEngine` and `UiRenderer` through the final loading stages into `UiScreen::InGame` (or `UiScreen::MpConnect` for multiplayer), including on an Almazny (`aa`) save or transient `SurfaceLost` / zero-size surface
- **THEN** base `.res` packs (`is_base == true`) register before non-base packs, one hidden `LiveWorldRenderer` warmup pass executes without mutating simulation scene colliders (`sync_terrain_solid_trees` skipped during warmup), transient `SurfaceLost` or zero-size surfaces retry the GPU step without popping it or advancing to `1.0`, `1.0` renders only after warmup succeeds, and simulation state remains bit-exact Oracle-invariant.

#### Scenario: Mid-load safety, headless execution, and resize-only redraws remain deterministic and safe
- **WHEN** `LiveGameSession` runs with `ui_renderer.is_none()` (headless), receives extra `render()` redraws without an intervening `step_sim()`, or renders loading frames / `dev_menu` while `WorldLoadSession` is mid-load
- **THEN** headless mode drains all CPU load steps synchronously in `step_sim()` and skips GPU-only steps cleanly, resize-only redraws do not spuriously advance GPU loading steps until `step_sim()` arms the next step, `world_loaded` stays synchronized with `host.env.world_loaded` so `build_hud_snapshot()` and `dev_menu` never inspect or mutate a half-loaded world, and `auto_gearbox` / pre-boot unload invariants remain intact.

### Requirement: CLI MSAA Flag, Live MSAA Synchronization, and Static Terrain GPU Teardown
`openkor` SHALL accept `--msaa <1|2|4>` as a non-destructive override, `InteractiveGameApp` and `run_headless_capture` SHALL pass startup `msaa_samples` into `RenderConfig` and sync `supported_msaa_mask` plus effective MSAA (re-arming `needs_scene_grab` over frozen backdrops) while remaining Oracle-invariant, and `LiveWorldRenderer` SHALL release `TerrainRenderer` slabs on `clear_gpu_assets` and `"aa"` unmount.

#### Scenario: CLI --msaa override, startup config, live toggle, and terrain unmount stay Oracle-invariant
- **WHEN** `openkor` parses `--msaa 4` (and rejects `--msaa 3` or missing value), initializes `RenderEngine` with `RenderConfig::msaa_samples`, toggles MSAA via `UiAction::SetMsaaSamples` (including while a frozen backdrop is open), unmounts `"aa"` or calls `clear_gpu_assets`, and steps simulation with offscreen rendering enabled
- **THEN** CLI parsing validates `{1, 2, 4}`, `RenderEngine` boots directly at the effective MSAA count without a frame-1 rebuild, `DevMenuState` receives `supported_msaa_mask`, frozen backdrops re-grab on MSAA change, `TerrainRenderer` destroys and cleanly re-uploads static slabs across `"aa"` unmount/re-entry, and every frame's `OracleFrameSnapshot` stays bit-identical to headless stepping

### Requirement: 30 Hz Simulation-Paced Windscreen Refraction Capture Cadence
`WindscreenRainState` SHALL capture `glass_env.txr` immediately on the first wet frame, after drying completes (including while outside cab view), after `reset()`, or whenever the target `TextureId` changes, and otherwise throttle `capture_glass_refraction` to at least `2` simulation ticks (`30 Hz` on the 60 Hz sim clock), recording capture state only when `capture_glass_refraction` succeeds and without altering simulation or Oracle state.

#### Scenario: Rainy cab rendering throttles glass_env capture across 120 FPS frames and recaptures immediately on state changes
- **WHEN** `WindscreenRainState` becomes wet (`show_glass() == true`) and renders multiple times per 60 Hz simulation tick, then dries (`step()` clears `flags & 8` even while not in cab view) and gets wet again, or switches to a different `env_tex` `TextureId`, or `capture_glass_refraction` returns `false`
- **THEN** frame 0 captures `glass_env.txr` immediately, failed captures do not suppress retries on the next render, subsequent renders within `< 2` sim ticks skip `capture_glass_refraction` (keeping those frames single-pass), rendering at `>= 2` sim ticks recaptures once, off-cab dry→wet or `reset()` or `TextureId` change recaptures immediately on the next render, and `OracleFrameSnapshot` remains bit-identical

### Requirement: Collision Force Feedback Ordering
`LiveGameSession::step_one_fixed_frame` SHALL evaluate `update_retail_ffb()` before `sync_audio_after_step()` consumes and clears vehicle hit slots so collision force feedback (`dief_Bounce`) triggers reliably on impacts.

#### Scenario: Fresh collision hit slot triggers FFB bounce channel
- **WHEN** a player vehicle records a fresh active hit slot with `strength > 0.15` during a fixed simulation frame
- **THEN** `update_retail_ffb()` observes the active hit slot and triggers FFB channel 5 (`dief_Bounce`) before audio sync clears it

### Requirement: Movie Audio-Stall Clock Fallback
`MoviePlayer::step` SHALL fall back to monotonic `safe_dt` frame advancement when buffered movie audio playback stalls (for example after an audio device disconnect), preventing cutscenes from hanging indefinitely while resetting the stall timer across OS suspend/resume.

#### Scenario: Stalled audio clock hands off smoothly to monotonic time
- **WHEN** a movie in its audio-clock branch sees no advance in `avi_played_bytes()` for more than 0.5 seconds of wall-clock `safe_dt`
- **THEN** `MoviePlayer::step` advances `elapsed_secs` monotonically and reaches `MovieStepOutcome::Finished` cleanly

### Requirement: Minimized Event-Loop Throttling and Clean External Shutdown
`AppRunner` SHALL refresh `ControlFlow::WaitUntil` (~16 ms) on every `about_to_wait` while minimized (`!can_present()`) to avoid 100% CPU busy-spinning, SHALL invoke `AppDelegate::on_exit` from `exiting()` before `suspend_and_drop_window()` (deduplicated via `exit_notified`) so OS-initiated quits run `LiveGameSession::shutdown`, and `on_suspended()` SHALL reset FFB and flush dirty `cab_fov`.

#### Scenario: Minimized window throttles event loop instead of spinning
- **WHEN** the main window transitions to `AppLifecycleState::Minimized` and runs repeated `about_to_wait` cycles
- **THEN** `AppRunner` refreshes `ControlFlow::WaitUntil` on each cycle rather than spinning in `Poll`, restoring `Poll` upon returning to `Active`

#### Scenario: External OS exit finalizes replay and saves dirty cab FOV
- **WHEN** the OS initiates shutdown via `AppRunner::exiting()` while a `.tr` replay or dirty `cab_fov` is active
- **THEN** `LiveGameSession::shutdown` runs once, finalizing the replay and persisting `cab_fov` cleanly

### Requirement: Allocation-Lean HUD Snapshots and Safe Config/Profile Persistence
`LiveGameSession` SHALL store static map/catalog caches in `Arc<[T]>`, populate overlay-only `HudSnapshot` collections lazily, skip `build_hud_snapshot()` on `PointerMove` during plain driving (`replay_player.is_none()` and no pointer-interactive UI active), sanitize `TRUCK.INI [EFFECTS] lastp`, preserve existing `TRUCK.INI`/`.pl1` files on non-`NotFound` I/O errors, write `dev_menu.ini` atomically, and log/surface profile/binding write failures.

#### Scenario: Pointer movement during plain driving skips full HUD snapshot assembly while VTR hover stays live
- **WHEN** the player moves the mouse while driving with no menu, dev menu, pointer overlay, or `.tr` replay active
- **THEN** `LiveGameSession` skips `build_hud_snapshot()` without cloning road/catalog caches, whereas active `.tr` replay playback still routes `PointerMove` for VTR bar hover tooltips

#### Scenario: Crafted lastp in TRUCK.INI cannot escape game directory
- **WHEN** `TRUCK.INI` contains `[EFFECTS] lastp=../../escape`
- **THEN** `load_truck_ini_options` sanitizes the driver name so quicksave and profile writes stay inside `game_dir`

### Requirement: Live Session Restart Pruning and Lobby Slot Preservation
Host match launch SHALL seed `peer_slots` from `NetSession::peer_lobby_slots()`, `mp_players_ready_list()` SHALL filter empty `lobby_nicknames` slots, and `enqueue_mp_restart_from_last_cfg()` SHALL copy pruned `lobby_nicknames` from `mp_sync` into `last_start_cfg` on both host and clients while keeping `players_count` fixed at the original lobby `slot_span`.

#### Scenario: Restart after one client disconnects excludes the departed slot without shifting surviving slots
- **WHEN** a 3-player session loses Client B mid-match and the host triggers `MpRestartRace` (`954`)
- **THEN** both host and surviving Client C reload with Client B's `lobby_nicknames` slot cleared (omitted from `MpConnect`) while `players_count` remains `3` so prop partitioning and surviving `local_player_index` stay aligned.

### Requirement: Explicit HDR-to-LDR Boundary in Live Frame Rendering
`LiveGameSession::render` and `GpuLoadStep::WarmupGpuScene` SHALL invoke `RenderEngine::resolve_hdr_to_ldr()` immediately after 3D scene rendering (`LiveWorldRenderer::render` / `render_warmup`) and before `snapshot_scene`, `72x54` `.pl1` thumbnail readback, `UiRenderer::submit`, and `F6` PNG readback, while keeping loading screens, frozen-backdrop modals, and front-end frames on `scene_ldr` without mutating Oracle state.

#### Scenario: Live frame and GPU warmup resolve HDR before snapshot, loading UI, HUD, and PNG readback without affecting Oracle state
- **WHEN** `GpuLoadStep::WarmupGpuScene` runs `render_warmup` followed by `UiScreen::Loading`, and later `LiveGameSession::render` renders a live driving frame (with side-mirror bezels, 3D cab, HUD, and an `F6` screenshot request) followed by entering a frozen ESC modal that captures `GrabbedScene` and a `72x54` `.pl1` thumbnail
- **THEN** `render_warmup` and `LiveWorldRenderer::render` draw into `scene_hdr` and call `resolve_hdr_to_ldr()` immediately afterward (warming up the resolve pipeline and clearing `hdr_dirty`), `UiScreen::Loading` and frozen modal frames draw directly onto `scene_ldr` without re-rendering 3D, `GrabbedScene` / `.pl1` thumbnail / PNG readback contain valid LDR colors, and simulation `OracleFrameSnapshot` remains bit-identical

### Requirement: Live Render Scale, No LOD, and Draw Distance Integration with Mirror Alignment
`LiveGameSession`, `LiveWorldRenderer`, and `InteractiveGameApp` SHALL apply `render_scale`, `no_lod`, and `draw_distance_scale` (`1.0..=2.0`) live from `openkor.ini`/CLI/`UiAction`, rendering 3D and in-world 2D (`BACKFILES`, `sprites_2d`, Pass 5.25b bezels) at `hdr_size()` while keeping top-mirror HUD bezels, `HudSnapshot` mirror rects, `dev_menu` 3D labels, and `LodConfig::hidpi_drawable_height` aligned to native `scene_size()` with Oracle invariance.

#### Scenario: Live render scale, No LOD, and extended draw distance keep mirrors aligned and Oracle bit-exact
- **WHEN** `LiveGameSession` applies `render_scale = 0.75` (and `1.25`), `no_lod = true`, and `draw_distance_scale = 1.5` (including while a frozen backdrop is open) and renders live frames alongside an unrendered headless session
- **THEN** `RenderEngine::set_render_scale` updates internal HDR resolution via `pending_render_scale_update` (and on Android `on_resumed` reuse), frozen backdrops re-arm `needs_scene_grab`, OS cursor stays hidden over `MpEscMenu`/`OpenKorGraphics`, top-mirror 3D subview aligns behind `mirrTL.msk`, side mirrors project cab anchors in native space before scaling bezels/subviews cleanly behind cab A-pillars, chase-panel/mirror thresholds use native dimensions, `main_far_z`, `select_live_roots`, and unified `scaled_fog_scope` scale cleanly by `draw_distance_scale` (`1.0` remaining bit-identical to retail), and every `OracleFrameSnapshot` matches headless stepping bit-for-bit

### Requirement: Immutable PreparedRenderFrame Multi-View Rendering, materials.ini Loading, and PassProfiler Wiring
`LiveWorldRenderer` and `LiveGameSession` SHALL build an immutable `PreparedRenderFrame` once per frame so all render views traverse `&SceneGraph` read-only with zero `&mut SceneGraph` mutations, load optional `materials.ini` overrides via `Vfs`, warm core PSOs in `WarmupGpuScene`, and forward completed-frame `FrameProfileSnapshot` telemetry into `HudSnapshot` (including front-end/loading screens when observed) while preserving Oracle bit-exactness.

#### Scenario: Live multi-view frame renders read-only over SceneGraph and surfaces PassProfiler timings with Oracle invariance
- **WHEN** `LiveGameSession` boots with an optional `materials.ini` overlay in `--mod-dir`, completes `GpuLoadStep::WarmupGpuScene`, and renders live frames (main view, sky, weather, vehicles, mirrors, 3D cab, front-end/loading screens with Profiler HUD active, and `F11` Tab 6 open) alongside an unrendered headless session
- **THEN** `LiveWorldRenderer::render` performs zero `&mut SceneGraph` node/material mutations, `materials.ini` overrides apply deterministically, `GpuLoadStep::WarmupGpuScene` warms core pipelines cleanly, `HudSnapshot::frame_profile` populates completed-frame CPU phase durations, overlap-safe GPU timings, rolling stats, and resource counters (even before world load), and every `OracleFrameSnapshot` matches headless stepping bit-for-bit

### Requirement: Live Clustered Lighting Integration, Multi-View Culling, Storm Lightning, and Cab-Space Local Lights
`LiveWorldRenderer` and `LiveGameSession` SHALL sync `clustered_lighting` and `RenderDebugView` into `RenderEngine`, gather directional (sun/moon/downward lightning), reworked vehicle, and per-view `OffscreenLamps` lights, run error-safe clustered culling for main and mirror views, transform nearby world lights into `cam_origin`-centered `Pass 5.5` cab space (`ForwardHemi`), and preserve bit-exact Oracle invariance.

#### Scenario: Live clustered multi-view frame lights world, mirrors, foliage, and 3D cabin with Oracle invariance
- **WHEN** `LiveGameSession` runs with `clustered_lighting = true` (e.g., `High` preset) across day, dusk/tunnels (with active brake/reverse lights), night (with offscreen streetlamps ahead and behind in mirrors, socket-origin headlights without Layer 1 road decals, and police sirens), and storm lightning alongside an unrendered headless session
- **THEN** main world, terrain, marine, vehicles, transparents, water, and rear-view mirrors render via Clustered Forward+ with hemisphere ambient and downward storm lightning pulses (skipping per-draw `extra_lights` sorting), `Pass 5.5` transforms nearby non-player-headlight world lamps via `p_world.transform_point(&truck_inv_rot) - cam_origin` onto the dashboard/steering wheel, toggling `Classic` restores 8-light retail parity cleanly, `F11` reports full clustered light counts and switches debug views live, and every `OracleFrameSnapshot` matches headless stepping bit-for-bit

### Requirement: Live Sun/Moon CSM Shadow Pass, CLI `--shadows`, `blobShadows=auto`, and Oracle-Invariant Integration
`LiveWorldRenderer`, `LiveGameSession`, and `openkor` SHALL wire `ShadowQuality` (including `--shadows` CLI override) and `RenderDebugView::ShadowCascades` live, run Pass 4a + `TerrainRenderer` prep before side-effect-free `is_night`-aware sun/moon CSM passes (including cab-view player truck, light-aligned tree/people billboards, and phantom-tree suppression), apply `blobShadows=auto` attenuation, and keep Oracle snapshots bit-exact.

#### Scenario: Live frame renders sun/moon CSM shadows, cab-view player shadow, and blob fading with Oracle invariance
- **WHEN** `LiveGameSession` runs with `ShadowQuality::High` (plus `Low`/`Ultra`/`Off`, `--shadows`, and `ShadowCascades`) across daytime sun, dusk horizon fade, night moon (`is_night == true` capped at `0.55` without double-flipping direction), cab view (`hidden_in_retail_cam == true`), and Almazny (`ENV/aa`) terrain alongside an unrendered headless session
- **THEN** Pass 4a and `TerrainRenderer::ensure_gpu_slab`/`update_main_camera_foliage` execute before CSM passes (honoring `skip_terrain_solid_trees` during warmup), `PassProfiler` reports one aggregated `"ShadowCSM"` row, the player's truck casts its shadow in cab view, upright trees/people orient perpendicular to light without phantom shadows from portal-culled trees, `blobShadows=auto` fades tree blobs and softens live/parked `effect_Shadow` decals proportionally to live CSM strength, and every `OracleFrameSnapshot` matches headless stepping bit-for-bit

### Requirement: Live Headlight & Spotlight Shadow Atlas Orchestration with Oracle Invariance
`LiveWorldRenderer` and `LiveGameSession` SHALL hoist CPU light gathering before `engine.clear()`, merge each vehicle's intact headlights into one virtual shadow projector (pinning the player to slot `0` and skipping owner self-shadowing), run incremental `"ShadowSpot"` passes using cached `room_caster_spheres` before `engine.clear()`, forward slot/strength to main and mirror lights, wire `ShadowAtlas`, and preserve Oracle invariance.

#### Scenario: Live nighttime frame renders headlight/spotlight atlas shadows, water/glass shadows, and ShadowAtlas preview with Oracle invariance
- **WHEN** `LiveGameSession` runs at night (`hour = 23.0`) with headlights enabled across `ShadowQuality::High`, `ShadowQuality::Low`, `ShadowQuality::Off`, `Classic` (`!clustered_lighting`), and `RenderDebugView::ShadowAtlas` alongside an unrendered headless session
- **THEN** CPU light gathering and `"ShadowSpot"` execute strictly before `engine.clear()` (preserving one unbroken main HDR `ScenePass`, culling terrain bounds and skipping sun-aligned `ENV/aa` foliage in spot passes), `PassProfiler` emits one aggregated `"ShadowSpot"` row when active (and none when `Off` or `Classic`), the player tractor never self-shadows its own headlights (while coupled trailers still cast shadows), cab-local lights have cleared shadow slots, `RenderDebugView::ShadowAtlas` synchronizes cleanly, and every `OracleFrameSnapshot` matches headless stepping bit-for-bit

### Requirement: Live Dynamic EnvProbe Orchestration, Presentation-Only Wetness Inertia, CLI `--reflections`, and Oracle Invariance
`LiveWorldRenderer`, `LiveGameSession`, and `openkor` SHALL wire `ReflectionQuality` (including `--reflections` CLI override) and `PuddleMask`/`Roughness` debug views live, step presentation-only surface wetness/drying inertia, execute read-only `"EnvProbe"` cubemap passes before `engine.clear()`, forward wetness and reflection state into main/mirror views, and keep `openkor-oracle` snapshots bit-exact.

#### Scenario: Live EnvProbe rendering, wetness ramp/drying, CLI --reflections, and debug views keep Oracle snapshots bit-exact
- **WHEN** `LiveGameSession` launches with `--reflections high`, renders rainy and dry frames (plus a teleport jump, `RenderDebugView::PuddleMask`, `RenderDebugView::Roughness`, and switching to `GraphicsPreset::Classic` / `ReflectionQuality::Off`) alongside an identical headless `LiveGameSession`
- **THEN** `ReflectionQuality::High` executes `"EnvProbe"` passes (camera-prioritized forward faces in steady motion, 6 faces on load/teleport) before `engine.clear()` without breaking single-pass main TBDR, `PassProfiler` reports one `"EnvProbe"` row, wetness ramps up in rain and dries after rain stops, switching to `Classic`/`Off` drops `"EnvProbe"` cleanly, and `oracle_frame_snapshot` stays bit-exact against headless on every frame

### Requirement: Live Desktop Prepass, Depth Resolve, SSR, and Split Pass 7/8 Orchestration with Oracle Invariance
`LiveWorldRenderer` and `LiveGameSession` SHALL compile visible rooms, vehicles, and falling trees once per frame, gate Prepass on `effective_prepass_frame_active()` and Pass 6–8 SSR split (`PostSsr1x` / `CabMsaa`) on `effective_ssr_frame_active()`, keep dry High/Ultra frames (`wetness <= 0.001` outside `Normals`/`SSRConfidence`) in one unbroken MSAA `ScenePass` (and single-pass TBDR when AO is off), and preserve `openkor-oracle` bit-exactness across all modes.

#### Scenario: Live Desktop High/Ultra frame executes Prepass, DepthResolve, SSR, and Pass 7/8 while preserving Oracle invariance
- **WHEN** `LiveGameSession` runs on Desktop with `--reflections high` (and `ultra`) on a dry frame (`wetness = 0.0`), then in rain (`wetness = 1.0`) with vehicles, side/top mirrors, and 3D cab active, cycles `RenderDebugView::Normals` and `RenderDebugView::SSRConfidence`, and switches to `ReflectionQuality::Medium` and `Classic`/`Off` alongside an identical headless `LiveGameSession`
- **THEN** dry `High`/`Ultra` frames with `debug = Off` stay in an unbroken MSAA `ScenePass` without `"SSR"`, `"PostSsr1x"`, or `"Cab3D"` passes (and skip `"Prepass"`/`"DepthResolve"` when AO is off) while retaining allocated SSR targets, rainy frames and `Normals`/`SSRConfidence` execute `"Prepass"`, `"DepthResolve"` (at `msaa > 1`), `"SSR"`, `"PostSsr1x"`, and `"Cab3D"` with `msaa_seed_blits == 0`, switching to `Medium`/`Classic`/`Off` frees SSR targets cleanly, and every `oracle_frame_snapshot` matches headless bit-for-bit

### Requirement: Live Bloom, GTAO, and FXAA Wiring, CLI Overrides, and Prepass Sharing with Oracle Invariance
`LiveGameSession`, `LiveWorldRenderer`, and `openkor` SHALL parse tri-state `--bloom`, `--ao`, and `--fxaa` CLI flags (fail-closed on invalid tokens), sync `bloom`/`ao`/`fxaa` and `RenderDebugView::AmbientOcclusion` into `RenderEngine` live from `openkor.ini`/CLI/`SetOpenKorGraphics`, gate Desktop Prepass on `desktop_prepass_active()` (`SSR || AO`) and Pass 6 SSR on `desktop_ssr_active()`, and keep `openkor-oracle` bit-exact.

#### Scenario: Live session executes Bloom, GTAO (with and without SSR), and 1x FXAA while preserving Oracle invariance
- **WHEN** `LiveGameSession` launches with `--bloom on --ao on --fxaa on` (testing `High`/`Ultra` with shared Prepass+GTAO+SSR+Bloom, `Medium` reflections + `ao on` with Prepass+GTAO and zero SSR, `Low` with `msaa=1` + Bloom + FXAA, `RenderDebugView::AmbientOcclusion`, and `Classic` with all post-processing off) alongside an unrendered headless `LiveGameSession`
- **THEN** CLI validation accepts `on|off|1|0|true|false` and rejects invalid tokens with non-zero exit, `PassProfiler` reports `"Bloom"` when enabled, `"Prepass"` + `"GTAO"` whenever Desktop AO is active (omitting `"SSR"` when reflections `< High`), and `"FXAA"` when `msaa == 1 && fxaa == true`, `Classic` drops all post-processing passes cleanly, and every `oracle_frame_snapshot` matches headless stepping bit-for-bit

### Requirement: Live Atmospheric Fog, Outdoor Streetlamp Cones, Unified Zoom, Dry-Asphalt Tire Smoke, and Shaded Windshield Beads with Oracle Invariance
`LiveGameSession` and `LiveWorldRenderer` SHALL wire `atmospheric_fog` (with outdoor rainy-night streetlamp cones from `main_scene_lamps`), opt-in `unified_zoom` (`1.00..=2.40` across cab and chase views while keeping retail chase dolly and `TRUCK.INI` `1.2..=2.0` intact and pinning the 3D chase panel to `xpyr = 2.0`), opt-in dry-asphalt `tire_smoke`, and height-shaded `WindscreenRainState` beads while keeping `openkor-oracle` bit-exact.

#### Scenario: Live session exercises Phase 6.2 visuals, unified zoom, tire smoke, and shaded windshield beads without perturbing Oracle state
- **WHEN** `LiveGameSession` runs with `atmospheric_fog=true`, `tire_smoke=true`, `unified_zoom=true`, outdoor rainy night streetlamps, dry-asphalt wheel slip, active windshield rain, and `Home`/`End` zoom inputs across cab and chase views alongside an unrendered headless `LiveGameSession`
- **THEN** `RenderEngine` receives `atmospheric_fog_enabled = true` (off under `Classic`), outdoor rainy-night streetlamps emit bounded additive cones (suppressed under roofs/tunnels), `unified_zoom` applies `zoom_xpyramid` (`1.00..=2.40`) to cab and chase views without clipping the 3D chase speedometer panel or writing outside `1.2..=2.0` to `TRUCK.INI`, dry-asphalt wheel slip (`0.5 < skid_21032 <= 1.5`, `skid_21036 > 0.35`, `wetness < 0.45`) emits bounded tire smoke puffs, `WindscreenRainState` stamps rounded height-shaded beads cleanly cleared by wipers, and every `oracle_frame_snapshot` matches headless stepping bit-for-bit

### Requirement: Full 120–240+ Hz Sub-Tick Interpolation for Weather Time and Presentation Particles
`LiveWorldRenderer` SHALL pass interpolated `render_frame_time` into `build_live_weather_params` and interpolate presentation-only `VehicleParticle` (`pos`, `age`, `swirl_rad`), `SprayDropFx` (`pos`), and `DebrisChunkFx` (`pos`, `spin_angle`) across fixed 60 Hz ticks using `eff_alpha` in `render_fx_overlay` (both main view and mirrors, snapping cleanly on spawn, pause, reset, or `--lockstep-60hz`), with zero simulation state mutation.

#### Scenario: Sub-tick alpha blending advances weather time and active particles monotonically between 60 Hz ticks
- **WHEN** `LiveWorldRenderer` steps one 60 Hz simulation tick with active `VehicleParticle`, `SprayDropFx`, and `DebrisChunkFx` instances and evaluates presentation state at `eff_alpha = 0.0`, `0.5`, and `1.0`
- **THEN** particle positions, ages, swirl/spin angles, and weather frame time blend smoothly and monotonically from start-of-tick (`alpha = 0.0`) to end-of-tick (`alpha = 1.0`) in both main and mirror renders, freshly spawned particles and `clear_interp_poses()` snap cleanly without backward jumps, and `--lockstep-60hz` / paused renders stay exact at `alpha = 1.0`

### Requirement: Live Auto Render Scale, Unbroken Standalone GTAO, and Fused Rendering with Oracle Invariance
`InteractiveGameApp`, `LiveGameSession`, and `openkor.rs` SHALL forward `auto_render_scale` across startup, `on_resumed`, headless capture, and `UiAction::SetOpenKorGraphics` into `RenderConfig` and `RenderEngine` (honoring explicit `--render-scale` CLI overrides without clobbering disk `auto`), keep standalone Desktop GTAO (`prepass_active && !ssr_active`) inside an unbroken MSAA `ScenePass` after Pass 5 opaque draws, and render fused SSR/Cab frames while keeping `openkor-oracle` bit-exact.

#### Scenario: Live session runs Auto HiDPI render scale, compact 32-bit Prepass, unbroken standalone GTAO, and fused SSR/Cab passes with Oracle parity
- **WHEN** `LiveGameSession` renders rainy cab and chase frames with `High` (`auto_render_scale = true`, `4× MSAA`, GTAO + SSR + top mirror) and standalone GTAO (`Medium`, `ao = true`, `4× MSAA`) on an offscreen `RenderEngine` alongside an unrendered headless `LiveGameSession`, then resizes to a HiDPI resolution and toggles explicit `render_scale` and `Classic`
- **THEN** `engine.auto_render_scale()` tracks `SetOpenKorGraphics` and `on_resumed` cleanly without resetting `render_scale_pct` to `100`, `hdr_size()` scales automatically on HiDPI resizes while native mirror bezels remain in `scene_size()`, standalone GTAO keeps 4× MSAA cab rendering with zero `cab_1x` allocation, `last_flush_stats().fused_composite_passes > 0` during rainy SSR frames, and every `oracle_frame_snapshot` matches headless stepping bit-for-bit

### Requirement: Consolidated Multi-Room and Multi-Vehicle Submission in `LiveWorldRenderer` with Oracle Invariance
`LiveWorldRenderer` SHALL submit visible room batches (plus falling trees), EnvProbe faces, shadows, and compiled vehicle frames (across both Desktop prepass/SSR and single-pass TBDR/`Classic`/Android paths) through `SceneSubmitter::submit_compiled_frames_masked` and `submit_compiled_shadow_frames`, exposing aggregated `SceneSubmitStats` telemetry while measurably reducing 3D GPU draw calls and keeping `openkor-oracle` bit-exact.

#### Scenario: Dense retail world frame reduces 3D draw calls via instancing and dynamic consolidation with Oracle parity
- **WHEN** `LiveGameSession` renders a retail world frame (across `High` Clustered + CSM + Desktop SSR/GTAO and `Classic` modes, cab and chase views) on an offscreen `RenderEngine` alongside an unrendered headless `LiveGameSession`
- **THEN** `engine.last_flush_stats().instanced_draw_calls_3d > 0`, `engine.last_flush_stats().instances_drawn_3d > engine.last_flush_stats().draw_calls_3d`, `session.last_scene_submit_stats()` reports `instanced_batches > 0` or `dynamic_batches_merged > 0` with `batches_submitted` strictly fewer than accounted raw scene batches, and every `oracle_frame_snapshot` matches headless stepping bit-for-bit

### Requirement: Live Mod PBR Overlay Wiring, Mode-Aware Loading Warmup, and Oracle Invariance
`LiveWorldRenderer` and `LiveGameSession` SHALL pass active graphics mode (`Classic` vs modern) and mod PBR-sidecar presence into loading-screen PSO pre-warming (`GpuLoadStep::WarmupGpuScene`), merge stacked `--mod-dir` `materials.ini` files and resolve sidecar PBR PNG maps through `Vfs` without altering simulation state or `openkor-oracle` parity.

#### Scenario: Stacked --mod-dir PBR overrides and mode-aware loading warmup preserve Oracle v2 determinism
- **WHEN** `LiveGameSession` initializes with stacked `--mod-dir` overlays containing layered `materials.ini` overrides and sidecar `*_normal.png` / `*_roughness.png` / `*_metallic.png` / `*_emissive.png` maps and executes `GpuLoadStep::WarmupGpuScene` under both `Classic` and modern presets
- **THEN** `WarmupGpuScene` pre-warms the active preset's PSOs (including `ForwardHemi` cabin PSOs and PBR variants when sidecars are active), stacked `materials.ini` rules merge in `--mod-dir` order, sidecar PBR maps apply strictly as presentation overlays, and headless/live `openkor-oracle` simulation state remains bit-exact unchanged

### Requirement: Frustum-Culled True 3D RTT Side Mirrors Across Retail and `.glb` Cabins
`LiveWorldRenderer` SHALL render frustum-culled pre-scene `ForwardHemi` 3D RTT side mirrors under non-`Classic` presets: depth-disabled painter-ordered cab-FOV-aligned, shell-locked 3D quads (glass + sRGB bezel, `phys_w.max(1e-4)` aspect guard, physical `shell_dist / phys_dist` scaling, truck-donor sizing, optional CubeMap overrides) for non-`.glb` cabins without `look_t` warping, `MirrorGlassL`/`R` for `.glb`, retail 2D in `Classic`, and unchanged top mirror.

#### Scenario: Turning cab camera preserves exact 3D mirror perspective across trucks and passenger cars while frustum-culling offscreen mirrors
- **WHEN** `LiveWorldRenderer` renders a retail `ZilCab` (portrait mirrors), a retail passenger car (landscape mirrors), and a `.glb` cabin in Modern mode at forward (`0°`), left-turn (`+50°`), and rearward (`180°`) cab look angles, and then switches to `GraphicsPreset::Classic`
- **THEN** in Modern mode each visible side mirror renders via pre-scene `ForwardHemi` RTT with aspect-matched projection (`(phys_h / phys_w.max(1e-4)).clamp(0.25, 4.0)`), non-`.glb` Pass 5.25b quads render glass-then-sRGB-bezel on the cabin shell with `z_enable = false` (no world depth Z-clipping, no duplicate `last_side_mirrors` HUD overlay) and exact `1 / z_view` perspective without `look_t` width warping, rearward `180°` skips both side mirror RTT passes via frustum culling, `Classic` switches back to retail 2D `m16\mirrLL/RL.msk` and frees RTT targets, and Oracle v2 simulation state remains bit-exact unchanged

### Requirement: Live 3D `.glb` Cabin Integration, Hybrid Retail Hood/Wipers, 360° Look, and `b3d_to_glb` Tool
`LiveWorldRenderer` and `LiveGameSession` SHALL mount `cabins/<Prefix>/cabin.glb` in `Pass 5.5` (`CabMsaa` + always-on `ForwardHemi` for all non-`Classic` presets) with read-only `SceneOverrides` depth-enforced hybrid `retail_b3d` or `glb` hood/wipers, forward-gated `glass_env.txr` upload and capture, 360° wrapped `CabLookLimits`, unified `Ctrl+F5` / `F11` / wall-clock `0.5 s` auto-reload, `Classic` teardown, and `tools/b3d_to_glb.py`.

#### Scenario: 3D GLB cabin integrates with retail hood damage, non-clustered Custom preset, rearward rain guard, hot reload, and Classic bypass
- **WHEN** a live session mounts a `cabins/Zil/cabin.glb` mod in Modern and `Custom` (`clustered_lighting = false`) modes, rotates the cab camera across `±180°`, toggles rain while looking rearward, triggers `DamageFCKey` hood tear-off, invokes `Ctrl+F5` / wall-clock `0.5 s` auto-reload after modifying `cabin.ini`, and toggles `Modern → Classic`
- **THEN** hybrid `ZilCapot` and `retail_b3d` wipers write depth cleanly (`noz` overridden) and `ZilCapot` hides on max front damage, `ForwardHemi` activates even under `Custom`, camera yaw wraps seamlessly across `±180°`, both `upload_textures_guarded` and `capture_env_post_scene` freeze while looking rearward, hot reload picks up changes cleanly (safe no-op when `mtime_nanos == 0`), `Classic` unloads all `Cabin3dBank` GPU resources and restores vanilla `ZilCab`, `tools/b3d_to_glb.py` resolves `kind 18` links + `COMMON.RES` palettes to export a valid ZIL `.glb`, and Oracle v2 trajectories stay bit-exact

### Requirement: Per-Cabin Measured Widescreen-Safe Retail Cylinder Look Clamping
`LiveWorldRenderer`, `LiveGameSession`, and `CameraFeelState` SHALL measure each retail cabin's cylinder angular arc read-only from its direct `VertexGroup` descendants (with a `3°` safety margin) and clamp discrete side-look and combined `slewed_discrete_yaw + free_yaw` inside Hor+ frustum-safe bounds when `!classic_mode && !cabin_3d.has_active_cabin() && aspect > 1.34`, always subtracting `Cab_EyeFrame`'s unclamped retail yaw while leaving `4:3`, `Classic`, and 360° `.glb` cabins unchanged.

#### Scenario: Combined discrete and mouse look stays inside measured cylinder walls on 16:9 and 21:9 without double-yaw
- **WHEN** `LiveGameSession` and `LiveWorldRenderer` evaluate full left/right look (`look_dir = ±2`) combined with maximum mouse-look and look-to-apex on retail `ZilCab` (`±118°` arc) and narrowest `GazelCab` (`±115.7°` arc) at `16:9`, `21:9`, and `4:3` across Modern, `Classic`, and 360° `.glb` modes
- **THEN** on `16:9` and `21:9` in Modern retail cylinder mode the combined camera yaw (`effective_cab_look_yaw` and `cab_view_mat`) never lets `|yaw| + half_hfov` exceed the cabin's measured cylinder wall minus `3°` (no double-yaw stacking and no rear void), `4:3` and `Classic` preserve exact retail `±90°`, and 360° `.glb` cabins wrap freely across `±180°`

### Requirement: Live Retail Cylinder Rain-Glass Curving, Unconditional Modern `ForwardHemi`, and Night Backlighting
In all non-`Classic` presets (including `Custom` with `clustered_lighting = false`), `LiveWorldRenderer::render_cab_interior_pass` SHALL enter `ForwardHemi`, swap the compiled retail `Glass` batch read-only to the cached `32×8` curved cylinder mesh with live `env_kind == 3` refraction `uv1`, drive `emissive_gain_override` and a warm night interior fill light (within the 16-light budget) from time-of-day and headlights, bypass all overrides in `Classic`, and keep `openkor-oracle` bit-exact.

#### Scenario: All 28 retail cabins curve rain glass and ZilCab renders night-only emissive gauges across Modern, Custom, and Classic
- **WHEN** `LiveGameSession` runs against retail `COMMON/CABINES.B3D` (probing all 28 `*Cab` roots) and renders `ZilCab` with loose HD `COMMON/txr/CabZil_*.png` + `*_emissive.png` across rainy `16:9` daylight (headlights off), `23:00` night (headlights on), `Custom` (`clustered_lighting = false`), and `Classic`, alongside an unrendered headless session
- **THEN** all 28 retail cabins resolve a valid `32×8` curved rain-glass mesh (`cab_radius` from direct `VertexGroup` descendants only), daytime emissive gauges stay off, `23:00` night illuminates `*_emissive.png` dials and warm interior fill even under `Custom` (`clustered_lighting = false`), `Classic` restores untouched retail `.txr` tiles and flat `Glass`, and every `OracleFrameSnapshot` matches headless bit-for-bit

### Requirement: Seam-Free Offline Barycentric Retail Cabin Tile Remaster Tool (`tools/remaster_cab_tiles.py`)
The repository SHALL provide a pure-Python tool (`tools/remaster_cab_tiles.py`) that parses any of the 28 retail cabins from `--game-dir`, stitches multi-island and 90°-rotated UV atlases via per-triangle barycentric rasterization (`stitch`), remasters/upscales faithfully while preserving non-cylinder UV islands (needles, wheels), and emits seam-free `COMMON/txr/<stem>.png` plus PBR sidecars (`slice`/`remaster`) without committing retail assets.

#### Scenario: Barycentric remaster tool round-trips ZilCab with intact rotated A-pillar, gauge needles, and window alpha
- **WHEN** `uv run python tools/remaster_cab_tiles.py --game-dir <retail_game> --cabin ZilCab --out-dir <tmp_mod>` executes against retail `COMMON/CABINES.B3D` and `COMMON/CABINES.RES`
- **THEN** the tool writes deterministic 4× `COMMON/txr/CabZil_*.png` (including intact 90°-rotated left A-pillar and intact gauge needle UV regions in `CabZil_14.png`, edge-dilated window alpha cutouts, and seamless borders), paired `_normal.png`, `_roughness.png`, and dial-masked `_emissive.png` sidecars, passes self-validation (`--self-test`), and loads in OpenKOR with zero warnings

### Requirement: Retail Cab-FOV Side-Mirror Alignment and Cabin-Shell Depth Locking
In non-`Classic` presets for non-`.glb` cabins, `LiveWorldRenderer` SHALL remap side-mirror rays at `Drivers_neck_Angles` (`90°` + `50/768` top bar -> `4:3` cab FOV), derive equal-height right pitch (`atan(tan(pitch_L) * D_L / D_R)`), clear A-pillars via a cached 1° `CabinWindowMap` (unless manually overridden), snap quads onto the cabin shell, and scale identical L/R mirrors by `shell_dist / phys_dist` (with truck-donor sizing for `BUS`/`GAZELLE`) for zero sway drift.

#### Scenario: Truck mirrors lift into windows, narrow cars clear the A-pillar, sway parallax matches the shell, and Classic/.glb stay untouched
- **WHEN** `LiveWorldRenderer` resolves Modern 3D side mirrors for retail `ZilCab` (cylinder and active CubeMap), `OffroadCab`/`OkaCab` (narrow-yaw passenger cars), and `BmwCab`, evaluates head-sway translation (`Δhead`) across Pass 1.5 frustum culling and Pass 5.25b rendering, and switches to `Classic` or an active `.glb` cabin
- **THEN** Pass 1.5 and Pass 5.25b share the exact same shell-locked quad (`hypot(x, y) == cab_radius` on cylinder shells; `max(|x|, |y|, |z|) == half_extent` on CubeMap shells), `ZilCab` left/right mirrors sit inside their side windows rather than below the door sill, narrow passenger cars and thick A-pillar trucks (`Peterbilt`, `International`, `Mack`, `Bus`, `Gazelle`) clear their A-pillars/frames via `CabinWindowMap`, the right mirror preserves its smaller angular size (`shell_dist / phys_dist`) and equal mounting height, mirror and window frame shift identically under head sway, Pass 1.5 RTT world cameras stay at the true exterior vehicle offset, and `Classic` 2D scissor rects and `.glb` `MirrorGlassL/R` meshes remain unchanged

### Requirement: Optional CubeMap `[MIRROR_L]` / `[MIRROR_R]` Live Placement Overrides
When a native CubeMap cabin (`CubeMapCabinBank`) is active in non-`Classic` presets, `LiveWorldRenderer` SHALL apply any present `[MIRROR_L]` / `[MIRROR_R]` override from `cabin_cube.ini` (disabling both Pass 1.5 RTT and Pass 5.25b when `enabled = false`, overriding `yaw_deg`/`pitch_deg`/`width`/`height`/`tilt_deg`, and snapping onto the CubeMap cube face) and reflect edits immediately on `Ctrl+F5` / `F11` `[x] АвтоКаб` hot reload.

#### Scenario: CubeMap mirror overrides reposition, resize, disable, and hot-reload side mirrors on the cube shell
- **WHEN** a CubeMap cabin active in Modern preset defines `[MIRROR_L]` (`yaw_deg`, `pitch_deg`, `width`, `height`, `tilt_deg`) and `[MIRROR_R]` (`enabled = 0`) in `cabin_cube.ini`, and later updates `[MIRROR_L]` and reloads
- **THEN** the left mirror quad snaps onto the CubeMap cube face at the configured direction, angular dimensions, and tilt across both Pass 1.5 culling and Pass 5.25b drawing, the disabled right mirror skips both Pass 1.5 RTT rendering and Pass 5.25b drawing cleanly, and reloading `cabin_cube.ini` applies the updated coordinates on the next frame

### Requirement: Interactive Collision Patches Wiring, CLI Override, and `.tr` Replay Determinism Guard
`openkor-app` SHALL expose `--collision-patches <on|off>` on `openkor` (defaulting to `openkor.ini`, where interactive default is `true`) and `--collision-patches` on `openkor-headless` (default `false`), synchronize `MoverFleet::set_collision_patches` across session lifecycle transitions and UI toggles, and force `false` during `.tr` replay playback or recording.

#### Scenario: Live toggle updates simulation and `.tr` replay forces retail determinism
- **WHEN** an interactive `LiveGameSession` starts with default settings, receives `UiAction::SetOpenKorCollisionPatches(false)`/`(true)`, and later enters and exits `.tr` replay playback or recording
- **THEN** `MoverFleet::collision_patches()` tracks the live toggle during normal play, is forced to `false` for the entire duration of `.tr` playback or recording (ignoring mid-replay UI toggles), and restores the user's preference once playback ends or recording finalizes.

#### Scenario: CLI flags validate values and honor headless retail default
- **WHEN** `openkor` is invoked with `--collision-patches off` or `--collision-patches on`, or `openkor-headless` is invoked without `--collision-patches`
- **THEN** `openkor` validates the flag (rejecting invalid tokens) and overrides the session without clobbering `openkor.ini`, while `openkor-headless` defaults to `collision_patches = false`.

### Requirement: Safe Out-of-Process Steam Bridge Client and Bidirectional Session Sync
`crates/openkor-app` SHALL provide a `#![forbid(unsafe_code)]` `SteamBridgeClient` spawning `openkor-steam-bridge` on desktop interactive `openkor` runs only (disabled in `openkor-headless`, Android, unit-test defaults, and when `[STEAM] enabled=0`), performing non-blocking bidirectional startup sync and live delta forwarding, shutting down cleanly on exit, and recording `DEV-056`.

#### Scenario: Startup snapshot merges Steam progress silently and pushes offline local progress
- **WHEN** `SteamBridgeClient` connects to a bridge reporting `ACH_DELIVER_FIRST` and `stat_deliveries = 47` while local `achievements.ini` has `ACH_TANKER_BOOM` and `stat_pickups = 70` (vs Steam `63`)
- **THEN** `LiveGameSession` merges `ACH_DELIVER_FIRST` and `stat_deliveries = 47` into `AchievementTracker` without showing a HUD toast, flushes `achievements.ini`, and sends `UNLOCK ACH_TANKER_BOOM` and `RAISE stat_pickups 70` to the bridge.

#### Scenario: Missing helper, disabled config, Android, or broken pipe never disturbs gameplay
- **WHEN** `openkor-steam-bridge` is absent, exits with `UNAVAILABLE`, closes its pipe mid-session, or `[STEAM] enabled=0` / `enable_steam_bridge=false` / `openkor-headless` is active
- **THEN** `LiveGameSession` disables the bridge cleanly without panicking, blocking frames, or disrupting local achievements, simulation determinism, or Oracle v2.

### Requirement: Multi-Track Hierarchical FrameProfiler, Rolling Statistics, Freeze Frame, and Chrome Trace Export
`crates/openkor-app` SHALL provide a pure-Rust `FrameProfiler` recording hierarchical scopes across `Main` (including nested `SwapAcquire` inside `Present`), `Worker(u8)`, and `Gpu` tracks, committing completed frames into a `240`-frame ring (`Avg`/`P95`/`1% Low`/`Max`), supporting `Freeze Frame`/`Reset`, and exporting zero-spill `openkor_trace_NNNN.json` via `Vfs` without `serde` or `unsafe`.

#### Scenario: FrameProfiler computes rolling percentiles, freezes capture cleanly, and exports Chrome Trace JSON via Vfs
- **WHEN** `FrameProfiler` records multi-phase frames (`Sim`, `Cull/Compile`, `Shadows`, `EnvProbe`, `Mirrors`, `Main/Prepass`, `Cab`, `UI`, `Upload/Encode`, `Present` with nested `SwapAcquire`, `Pacer/Wait`) across `Main` and `Gpu` tracks (plus synthetic `Worker(0)` test scopes), commits after `present()`, freezes capture on a spike frame, continues recording live frames without overwriting the frozen snapshot, and triggers `DevExportProfileTrace`
- **THEN** rolling `Avg`, `P95`, `1% Low`, and `Max` match the ring buffer accurately, `FramePhaseBreakdown::swap_acquire_ms` reflects `RenderEngine::last_present_acquire_ms()`, `SwapAcquire` nests cleanly inside `Present` with zero Perfetto spill errors, the frozen `FrameProfileSnapshot` remains stable until unfrozen or reset, and `Vfs` receives an atomic sequential `openkor_trace_NNNN.json` file containing well-formed non-spilling `traceEvents` (`ph:"X"`, `pid`, `tid`, `ts`, `dur`, `name`, `GPU Tail`, packed `GPU Raw` lanes) parseable by Perfetto/Chrome Tracing with zero `serde` or `unsafe`.

### Requirement: Live Transient Render-Pass A/B Override Wiring with Oracle Invariance
`LiveGameSession` and `LiveWorldRenderer` SHALL apply transient `DevRenderOverrides` live without mutating `OpenKorSettings` or `openkor.ini`, gating `ShadowCSM`, `ShadowSpot`, `EnvProbe`, `SideMirrors`, `TopMirror`, `GTAO`, `SSR`, `Bloom`, `FXAA`, and `Cab3D` cleanly without stale shadow uniforms or breaking side mirrors, re-arming frozen-backdrop grabs on toggle, clearing on unload, and keeping `openkor-oracle` bit-exact.

#### Scenario: Bypassing render passes live reduces executed passes while keeping simulation and saved settings untouched
- **WHEN** `LiveGameSession` receives `UiAction::SetDevRenderOverrides` disabling `ShadowCSM`, `ShadowSpot`, `SSR`, `GTAO`, and `Cab3D` on a live High-preset frame (and while a frozen backdrop is active), renders alongside a headless session, and later resets overrides or unloads the world
- **THEN** bypassed passes are skipped (with default zeroed CSM/Spot shadow uniforms and `csm_strength = 0`, `SideMirrors` staying intact when only `Cab3D` is bypassed, and `needs_scene_grab` re-armed under frozen backdrops), bypassed passes disappear from `FrameProfileSnapshot`, restoring overrides immediately resumes them cleanly (invalidating `csm_cache`), `openkor.ini` and `TRUCK.INI` remain untouched, and every `OracleFrameSnapshot` stays bit-exact identical to headless execution.

### Requirement: Live Wiring for Tiled Debug Mask, Freeze Controls, Cluster Telemetry, and 3D Wireframes
`LiveGameSession` and `LiveWorldRenderer` SHALL wire `SetRenderDebugMask`, `ssr_only`, `freeze_csm`, and `freeze_env_probe` (preserving existing GPU cascades/cubemaps and invalidating caches on unfreeze), lazily compute `ClusterLightStats` and enriched `DevLightInspectRow` entries, and project 3D wireframes (selected light even when `F11` closes, vehicle physics-vs-visual OBBs + `dev_box_labels`, CSM bounds) while keeping `openkor-oracle` bit-exact.

#### Scenario: Freeze toggles, cluster stats, and 3D wireframes preserve Oracle invariance
- **WHEN** `LiveGameSession` enables `freeze_csm`, `freeze_env_probe`, `ssr_only`, `world_boxes`, `world_shadow_frusta`, selects an active light, closes `F11`, and later unfreezes CSM/EnvProbe
- **THEN** CSM cascades and EnvProbe faces stay frozen (ignoring weather snaps) until unfrozen (which invalidates both caches), the selected light wireframe and `dev_box_labels` remain visible after closing `F11`, `ClusterLightStats` populates lazily, and `openkor-oracle` stays bit-exact.

### Requirement: Offscreen CLI Benchmark and GPU Regression Harness (`openkor --benchmark` and `tools/gpu_harness.py`)
`openkor` SHALL accept `--benchmark <cutscene_id|list>`, `--out-dir`, `--max-frames`, `--shot-every`, `--export-trace`, `--no-readback`, `--magenta`, and `--debug-view`, short-circuiting `--benchmark list` before VFS/GPU init, stepping built-in cutscenes offscreen at 60 Hz with clean deterministic overlays, and writing `report.json`, `frametimes.csv`, optional `trace.json`, and PNG snapshots; `tools/gpu_harness.py` SHALL provide stdlib-only `run`, `compare`, and `magenta` commands.

#### Scenario: CLI benchmark and Python harness produce verifiable deterministic reports and pixel diffs
- **WHEN** `openkor` runs with `--benchmark list` or `--benchmark yuzhny_night_rain --max-frames 8 --shot-every 4 --out-dir <dir> --export-trace --magenta`, and `tools/gpu_harness.py compare` and `magenta` inspect two output directories
- **THEN** `--benchmark list` prints IDs without opening VFS/GPU, `--benchmark` suppresses live-wallclock HUD/scenario banners for deterministic `img_hash`, writes valid `report.json`, `frametimes.csv`, `trace.json`, and `shot_*.png`, `compare` decodes filtered PNGs and emits `A | B | diff`, and `magenta` writes `_hl.png`.

### Requirement: Live World Integration of `Vehicle3dBank`, Paired `cabin.glb`, Lights, and `Classic` Policy
`LiveWorldRenderer` and `LiveGameSession` SHALL render mod vehicles via `Vehicle3dBank` across Prepass, Main Opaque, `PostSsr1x` (`Glass_Ext` after `ExteriorInterior`), Shadows, Mirrors, and `EnvProbe` (preserving light cones, glares, smoke, and `ShadowQuality::Off` shadows), pass `Lamp_ReverseL/R` and `Lamp_BrakeL/R` directly, pair `vehicles/<id>/cabin.glb`, reload all banks and VFS PNGs on `Ctrl+F5`, and revert retail overrides in `Classic` while keeping added mods rendered.

#### Scenario: Added mod vehicle drives, casts shadows, emits lights, pairs its cabin, and hot-reloads
- **WHEN** a player spawns an added mod vehicle (`vehicles/test_truck/` with `exterior.glb`, `cabin.glb`, `Lamp_HeadL/R`, and `Lamp_ReverseL/R`) via `F11` or CB Radio, switches between 1st- and 3rd-person, toggles headlights/reverse, triggers `Ctrl+F5`, and switches to `Classic`
- **THEN** Pass 3 `Prepass` + Pass 5 + Pass 7 `PostSsr1x` render hull, `ExteriorInterior`, and transparent `Glass_Ext` cleanly, headlights and reverse lamps emit from `exterior.glb` coordinates, `vehicles/test_truck/cabin.glb` loads without colliding with `inherit`, `Ctrl+F5` reloads exterior/cabin/thumbnails atomically, `Classic` keeps the added vehicle visible while reverting retail overrides to B3D, and vanilla Oracle v2 trajectories stay bit-exact

### Requirement: Donor Vehicle Blender Adapter Tooling and Authoring Guide
The workspace SHALL provide `tools/adapt_vehicle_to_openkor.py` (Blender CLI donor adapter for ETS2, BeamNG `.dae`, and Sketchfab `.glb`/`.fbx` that auto-converts embedded JPEG textures to PNG, validates 4/6-wheel symmetry and glTF size/vertex limits, and emits `vehicles/<id>/`) and `docs/VEHICLE_3D_AUTHORING.md` documenting the `vehicle.ini` schema, `exterior.glb` node/material conventions, and hot-reload workflow, without committing any retail or third-party 3D assets.

#### Scenario: Adapter script validates CLI options and authoring guide covers full vehicle package schema
- **WHEN** `tools/adapt_vehicle_to_openkor.py --help` runs via `uv run python` and `docs/VEHICLE_3D_AUTHORING.md` is inspected
- **THEN** the script documents ETS2/BeamNG/Sketchfab mapping presets, JPEG-to-PNG conversion, and 4/6-wheel symmetry/budget checks, and the guide documents every supported node role, manifest key, and budget limit

### Requirement: Live Retail CubeMap Cabin Precedence, Painter's-Order Split, Optional 360° Look, Hot Reload, and Oracle Parity
In non-`Classic` modes, `LiveWorldRenderer` and `LiveGameSession` SHALL mount `COMMON/cabs/<CabPrefix>/` via `CubeMapCabinBank` between `Cabin3dBank` and retail cylinder tiles, replacing only `cylinder_mesh_nodes` in exact back-to-front painter's order, honoring `allow_360` only when `back.png` is present, supporting `Ctrl+F5`/`F11`/`0.5 s` hot reload, bypassing in `Classic`, and keeping `openkor-oracle` bit-exact.

#### Scenario: Live CubeMap cabin preserves retail hood, wipers, glass, needles, wheel, hot reload, Classic bypass, and Oracle invariance
- **WHEN** `LiveGameSession` mounts a `COMMON/cabs/Zil/` CubeMap overlay over retail `COMMON/CABINES.B3D` in Modern and `Custom` (`clustered_lighting = false`) modes across dry daytime, rainy windshield, nighttime headlights, `allow_360 = false` vs `allow_360 = true` with `back.png` (including rearward `180°` look where retail cylinder meshes are frustum-culled), `Ctrl+F5` (`DevReloadMaterials`), `F11` `[x] АвтоКаб` `0.5 s` auto-reload, `.glb` precedence override, and `Modern → Classic` teardown alongside an unrendered headless session
- **THEN** retail hood, 3 wipers, and curved `32×8` rain glass draw behind the CubeMap shell while `RadarDetector`, 3 animated needles, and 900° `ZilRule` draw in front of it (even when `first_cyl` is frustum-culled at `180°`), `allow_360 = false` keeps Hor+ widescreen wall clamping while `allow_360 = true` with `back.png` unlocks wrapped `±180°` yaw across both `step_cab_look_yaw` and `LiveWorldRenderer` with presence-aware pitch limits, `Ctrl+F5` and `АвтоКаб` reload modified faces cleanly while bare `F5` remains retail CB Radio, switching to an active `.glb` cabin or `Classic` immediately unloads all `CubeMapCabinBank` GPU resources and restores fallback rendering, and every `OracleFrameSnapshot` matches headless bit-for-bit

### Requirement: Offline Flat-Perspective CubeMap Extraction, Vector ZIL Gauges, and Seamless Packing Tool (`tools/cubemap_cab.py`)
The repository SHALL provide a pure-Python tool (`tools/cubemap_cab.py`) with `extract` (projecting any of the 28 retail cabins into overlapping flat pinhole views + B3D CAD guides), `pack` (blending into pixel-edge-aligned 90°×90° faces, SDF smooth alpha, vector `ZilCab` gauges on B3D centers, OpenGL `+Y` PBR sidecars, and a `±45°` seam audit sheet), and `--self-test`.

#### Scenario: Offline CubeMap tool extracts, renders vector ZIL dials, packs seamless 90° faces, and passes self-test
- **WHEN** `uv run --offline tools/cubemap_cab.py --self-test` runs and `extract` + `pack` execute for `ZilCab` against retail `--game-dir` into a temporary mod directory
- **THEN** `--self-test` verifies ray-cylinder pinhole projection round-trip accuracy, exact `±45°` edge-pixel matching across adjacent faces of different resolutions (`2048` vs `1024`), OpenGL `+Y` normal polarity, and vector ZIL dial alignment on exact B3D `SpeedSpace`/`TachoSpace`/`FuelArrowSpace` centers (using cross-platform Cyrillic font discovery with `ImageFont.load_default` fallback), and standalone `pack` emits valid `COMMON/cabs/Zil/{front,left,right,top,bottom}.png` + PBR sidecars + `cabin_cube.ini` + `±45°` seam audit PNG that loads cleanly in OpenKOR with zero warnings

### Requirement: Live Session Achievement Wiring, Cheat/Replay Gating, and HUD Toast Integration
`crates/openkor-app` SHALL wire `AchievementTracker` into interactive `LiveGameSession` (omitted in `openkor-headless`), draining world signals after fixed ticks and UI actions, hooking speedometer/tanker/STO/purchase/career events, suppressing unlocks during `.tr` replays, cutscenes, or cheats, flushing dirty `achievements.ini` via `Vfs`, ticking toasts cleanly across Pause/`EndGame` (paused during movies/Photo Mode), and recording `DEV-054`.

#### Scenario: Live session hooks fire on interactive gameplay and persist only on dirty state
- **WHEN** `LiveGameSession` runs interactive gameplay triggering world signals (including modal actions like `CbSendBribe`), high speed (`>= 142 km/h`), STO used-car checkout (`used_car_warn == true`), parked `Peterbilt`/`Gazelle1C` purchase, or `Zil` career victory
- **THEN** matching achievements unlock, queue localized HUD toasts forwarded via `HudSnapshot::active_achievement_toast` (pausing toast timers during `active_movie` `trw.bne`/`trw1.bne` and animating smoothly over gameplay, Pause, and `BackWin`), write `achievements.ini` via `Vfs` only when state changed, and leave `openkor-headless` and Oracle v2 simulation bit-exact unchanged.

#### Scenario: Cheats, `.scn` dev scripts, replays, cutscenes, and Photo Mode are strictly respected
- **WHEN** a player activates a `dev_menu` gameplay cheat, `dev_scenario_runner` `.scn` script, or retail typed cheat, plays back a `.tr` replay or showcase cutscene, or enters Photo Mode (`F7`)
- **THEN** queued world signals are still drained and discarded while suppressed so stale events never leak afterward, cheat taint resets only on a clean New Game / Load Save / Restart with continuous cheats off, and Photo Mode pauses and hides any active achievement toast cleanly.
