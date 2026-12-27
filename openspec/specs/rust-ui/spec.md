# rust-ui Specification

## Purpose

Provides the headless pure-Rust UI domain crate (`crates/openkor-ui`) owning menus (`MainMenu`, `SinglePlayer`, `Options`, `Controls`, `EscMenu`, `SaveLoad`, `ExitConfirm`), in-game HUD/gauges/map/F1–F4 overlays, CB Radio & 911 (`166`), Cargo Market, Service Station, Truck Dealer / Hire Drivers, `dev_menu`, unified keyboard/mouse/gamepad/Android touch input routing, and resolution-independent 2D `UiDrawList` generation across Windows, Linux, macOS, and Android.

## Requirements

### Requirement: Safe Headless UI Crate Layering and Determinism
`crates/openkor-ui` SHALL declare `#![forbid(unsafe_code)]`, forbid stdout/stderr printing, depend only on leaf headless crates (`openkor-math`, `openkor-vfs`, `openkor-formats`), and emit deterministic 2D draw lists without relying on `HashMap`/`HashSet` iteration order.

#### Scenario: Workspace audit and headless compilation pass
- **WHEN** `cargo test -p openkor-ui` and `python tools/rust_audit.py` run
- **THEN** `openkor-ui` compiles and passes tests with zero GPU, audio, windowing, or FFI dependencies and zero audit violations.

### Requirement: Unified Multi-Modal Input and Resolution-Independent 2D Draw List
The UI crate SHALL accept keyboard, pointer/mouse, gamepad navigation, and multi-touch input events, map them into explicit `UiAction` intents, and emit a renderer-agnostic `UiDrawList` supporting solid rectangles, 2D lines, textured sprites, bitmap font text, scissor clips, 4:3 letterboxed canvases, and Hor+ widescreen HUD panels.

#### Scenario: Touch and gamepad navigation drive menus and virtual driving controls
- **WHEN** gamepad D-pad/confirm or touch tap/drag events are dispatched on a menu screen or active HUD
- **THEN** menu focus/activation updates identically to mouse/keyboard input and virtual driving touch zones produce normalized steer/gas/brake/button outputs.

#### Scenario: 4:3 menu letterbox vs Hor+ widescreen HUD layout
- **WHEN** `UiDrawList` is built for a `1920x1080` viewport in `MainMenu` versus `InGame`
- **THEN** `MainMenu` uses a centered 4:3 `800x600` logical canvas and `InGame` uses the full native viewport with 4:3 aspect-preserved HUD panels.

### Requirement: In-Game HUD, Gauges, Map, and Radio Ticker
The UI crate SHALL render the retail in-game HUD matching `Heli_Dash_Draw`, `Hud_DrawOverlays`, `Hud_DrawLights`, `CarList_Draw`, `Scores_Draw`, `Radio_Update`, and `Map_Draw`: `m16\tablo.txr` top bar (`matrix.fon`/`icon.fon`, blinking pager), F1–F3 (`BackF1..F3.txr`, `matrix1/2.fon`, `upgradet/c.txr`, 21 `up_*` pairs, `escphoto53.txr`), `MessTop.txr`, `pause.msk`, `mirrTL.msk`, and map (`M`/`Tab`: Off->Full->Minimap) with `I_*` icons and 4:3 bounds anchored at `x = W / 20`.

#### Scenario: HUD snapshot reflects live vehicle and economy telemetry without mutating simulation
- **WHEN** a `HudSnapshot` is extracted from `NativeWorldHost` and rendered into a `UiDrawList`
- **THEN** speed, RPM, gear, fuel, wear, money, clock, and warning lamp indicators match simulation state while leaving simulation RNG and entity state unchanged.

#### Scenario: Full-screen map preserves 4:3 aspect anchored at left margin
- **WHEN** the player toggles the map (`M`) on a widescreen viewport
- **THEN** the emitted `UiDrawList` draws green road segments, town markers, and the player heading inside a 4:3 rectangle anchored at `x = W / 20`.

#### Scenario: Retail top dashboard bar emits `tablo.txr`, `icon.fon` digits, and blinking pager
- **WHEN** `draw_hud` runs for a loaded world with speed, RPM, gear, fuel, wear, and an active radio message
- **THEN** `UiDrawList` emits `m16\tablo.txr` cropped `[479, 0, 1024, 50]`, `icon.fon` `Hd_Lit` digits and fuel/health glyph pairs (`?P..Y`, `OP..Y`/`_P..Y`), `matrix.fon` labels from `MessTable`, and `m16\pager_p.msk` with clipped 247px scrolling text.

#### Scenario: F3 status panel emits `BackF3.txr`, bars, and 21 `up_*` schematic lights
- **WHEN** F3 status overlay is active on a truck or passenger car with damage/upgrade flags
- **THEN** `UiDrawList` emits `m_16\BackF3.txr`, driver/truck names in `matrix1.fon`, capital/profit/cargo/order/wear bars, `m_16\upgradet.txr` (or `upgradec.txr`), matching `m_16\up_*_{0,1}.msk` overlays, and `m16\escphoto53.txr`.

#### Scenario: Map cycles Off, Full Map, and Minimap with retail icons and 4:3 anchoring
- **WHEN** the player presses `M` repeatedly on a widescreen viewport
- **THEN** the map cycles Off -> Full Map -> Minimap -> Off, drawing `RGB(0, 255, 120)` roads, `RGB(0, 120, 255)` minimap border, `m_16\I_city*`/`I_fuel*`/`I_repair`/`I_park`/`I_debris`/`I_race` icons, `matrix1.fon` town names, and `m_16\I_tr_my%02d_%d.msk` inside 4:3 bounds anchored at `x = W / 20`.

### Requirement: Front-End Menus, Profile Saves, Options, and Pause Flow
The UI crate SHALL implement 1:1 retail `LOAD.RES` front-end menus (`MainMenu` ring `101..108`, `SinglePlayer`, `DriverChoice`, `GraphicsOptions`, `Controls`, `Records`, `ExitConfirm`, and 64-bit DirectPlay notice popup), `COMMON/ind16.RES` loading screen (`loadpix.txr` + `loadrunner.txr`), and `COMMON/esc16.RES` left-anchored ESC pause menus (`BackEscMain`, `BackEscSave`, `BackEscLoad`, `BackEscSnd`, `BackEscCtrl`, and Leave Confirm) backed by `Vfs`, `.pl1` profiles/thumbnails, and `TRUCK.INI`.

#### Scenario: Complete menu-to-gameplay-to-save-to-exit round trip
- **WHEN** the user navigates `MainMenu -> SinglePlayer -> New Game` (`109`), enters gameplay via the retail loading screen, opens `EscMenu -> Save Game` (`167` -> `173`), and later selects `Load Save` (`110`) or `ExitConfirm` (`153`/`171`)
- **THEN** the UI emits the corresponding `StartNewGame`, `SaveGame`, `LoadSave`, and `QuitApp` actions and persists/lists saves via `Vfs`.

#### Scenario: Front-end Demo playback and Multiplayer launch
- **WHEN** the user activates Multiplayer (`104`) or Demo (`106`) on the Main Menu ring
- **THEN** Multiplayer (`104`) opens `UiScreen::Multiplayer` (11×4 tractors, LAN/IP selector, Host/Join flow), while Demo (`106`) emits `UiAction::PlayMovie` for `KotrDemo.avi` in demo mode (returning cleanly to `MainMenu` when playback finishes, is skipped, or the file is absent).

#### Scenario: Retail Main Menu ring navigation and Single Player launch
- **WHEN** the user enters `MainMenu`, activates `SinglePlayer` (`102`), adjusts difficulty/sliders/vehicle radios or selects a `.pl1` save with its `72×54` thumbnail preview, and confirms New Game (`109`) or Load (`110`)
- **THEN** `UiDrawList` emits `m\back_main.txr`, `m\*.msk` ring buttons, `s\backSing*.txr`, `UiDrawCmd::IndexedImage` at `(487, 390)` with `DD-MM HH:MM` timestamp at `(490, 464)`, and dispatches `StartNewGame` or `LoadSave` with the selected options.

#### Scenario: Driver Profile, Graphics Options, Controls Rebinding, and Records screens
- **WHEN** the user opens `DriverChoice` (`105`), `GraphicsOptions` (`107`), `Controls` (`103`), or `Records` (`101`) from the Main Menu ring
- **THEN** each screen emits its exact `LOAD.RES` artwork (`d\backDriv*`/`logo1..8`/`photo01..51`, `g\backGraf*`, `c\backCtrl*` 2×11 action grid, `r\backRcrd*` with `*.tr` list and `.mvp` thumbnail), supports CP1251 `EditBox` typing and click-to-rebind capture, and persists profile/options/bindings via typed actions.

#### Scenario: Retail Loading Screen and ESC Pause Menu sidebar flow
- **WHEN** the game enters world loading or the player opens the ESC Pause Menu during gameplay
- **THEN** loading emits centered 4:3 `m16\loadpix.txr` with cropped `m16\loadrunner.txr` at `y = 552`, and ESC emits `UiDrawCmd::GrabbedBackdrop` behind the top HUD bar plus `m_16\BackEsc*.txr` anchored at `(0, -216 * vh / 768)` supporting Save, Load, Restart, 911 (`166`), Controls, Sound, Main Menu, and Exit Confirm (`exsave`/`exnsave`/`excanc`).

### Requirement: In-Game Economy, CB Radio/911, Service Station, and Dealer Dialogs
The UI crate SHALL implement 1:1 retail `COMMON/esc16.RES` in-game economy and communication screens: `F4` Exchange (`BackMy.txr`, driver swap/fire), `F5` CB Radio (`BackF5cbradio.msk` + `BackF5{pol,maf,opp,nei,tru}.msk`, 100 m scan, 27×4 truck picker), Gas (`BackGas.txr`, animated pump, `icon.fon`), Service (`BackService.txr`, 20 upgrade + 8 repair checkboxes), `CopterPanel` (`BackOrder`/`BackInfo`/`BackSale`/`BackJob`), `CopterNotice` (`mess*.msk`), and End-Game (`BackWin`/`BackLoose*`).

#### Scenario: CB Radio 911 triggers road recovery without spawning a police helicopter
- **WHEN** the player triggers `911` (`166`) from ESC Menu or roadside recovery
- **THEN** the UI emits the emergency road-recovery action and displays confirmation without invoking police helicopter logic.

#### Scenario: Cargo market and service actions dispatch domain intents
- **WHEN** the player interacts with base cargo bays, service upgrades/repairs, refuel, or driver hiring
- **THEN** the UI emits the corresponding typed `UiAction` with validated indices and updates displayed dialog state.

#### Scenario: F4 Exchange and F5 CB Radio freeze world and dispatch real economy actions
- **WHEN** the player presses `F4` or `F5` in-game and interacts with driver swap/fire or CB Radio channel search, talk, bribe, roadside repair, or 27×4 custom truck ordering
- **THEN** the UI freezes gameplay behind `GrabbedBackdrop`, emits the exact `COMMON/esc16.RES` backdrops/buttons/portraits/previews, and dispatches typed `UiAction` commands without synthetic placeholder boxes.

#### Scenario: Gas Station, Service Station, Context Panels, and End-Game match retail assets and actions
- **WHEN** the player enters a Gas Station, Service Station, Warehouse Bay, Town Board, Parked Sale Truck, or Freelance Driver zone (or triggers Wrecked/Bankrupt/Victory)
- **THEN** the UI displays `BackGas.txr`, `BackService.txr`, `BackOrder`/`BackInfo`/`BackSale`/`BackJob`, `m16\mess*.msk` receipts/fines, or `BackWin`/`BackLoose*` with exact retail checkboxes, sliders, prices, and non-stubbed `Num+`/`Num-`/Pay/Confirm actions.

### Requirement: Pure-Rust `dev_menu` Overlay
The UI crate SHALL implement a 7-tab Russian `dev_menu` toggled via `F11` or `` ` `` (`~`) without auto-pausing simulation, featuring a draggable resizable panel (`620×440` min), header controls (`|| Пауза сим.`, `+1 кадр`, `Free Cam`, `X`), tabs `1. Транспорт`..`7. Сценарии` (compact labels below `740 px`), `dev_menu.ini` persistence via `Vfs`, and persistent overlays (Profiler HUD, 3D traffic, 3D lights, scenario banner).

#### Scenario: Dev menu toggles and dispatches diagnostic actions
- **WHEN** the user opens `dev_menu`, switches tabs, and triggers time-of-day change, repair/refuel, town teleport, or Free Cam toggle
- **THEN** `dev_menu` consumes navigation input without leaking to driving controls and emits the corresponding diagnostic `UiAction`.

#### Scenario: Dev menu toggles via F11 or tilde, persists INI settings, and drives all 6 tabs
- **WHEN** the user toggles `dev_menu` with `F11` or `` ` ``, switches across all 7 tabs (`1. Транспорт`, `2. Игрок`, `3. Среда`, `4. Телепорт`, `5. Рендер`, `6. Профайлер`, `7. Сценарии`) via keys `1..7`, arrows/Tab, or mouse at `620×440` and `900×600`, adjusts controls/bookmarks, or triggers vehicle/trailer/upgrade/weather/teleport/render/profiler/scenario commands
- **THEN** `dev_menu` consumes input cleanly without auto-pausing unless `|| Пауза сим.` is toggled, fits all 7 tab labels cleanly without overflow, persists strictly `[DEBUG]` debug flags and `[BOOKMARKS]` to `dev_menu.ini` via `Vfs`, and emits exact diagnostic `UiAction` commands.

### Requirement: Retail Localization Table (`mess.txt`) and Raw CP1251 Glyph Support
`crates/openkor-ui` SHALL parse retail `mess.txt` via `Vfs` into a deterministic `MessTable` matching `Messages_Load` (skipping blank/comment lines without quotes, preserving all 310 quoted entries `0..309` and 3-digit `\NNN` octal escapes as raw CP1251 bytes and UTF-8 strings) and support raw CP1251 byte-slice text commands (`UiDrawCmd::TextBytes`) for retail `.fon` icon fonts.

#### Scenario: Retail `mess.txt` parses all 310 quoted entries and octal escapes accurately
- **WHEN** `MessTable::load_from_vfs` reads retail `mess.txt`
- **THEN** blank and `/* ... */` comment lines are skipped, entry `89` resolves to `"ПОЗИЦИЯ"`, entry `93` to `"км/ч"`, entry `91` to `"АКПП  %c"`, entry `126+` stays aligned across comment blocks, and `\NNN` octal escapes decode to exact CP1251 bytes without panicking.

### Requirement: Retail 2D Asset References and All 9 Retail Fonts
`UiDrawList` SHALL reference retail `.txr` and `.msk` assets by pack (`Esc16`, `Ind16`, `Load`) and normalized name with optional `src_rect` cropping, `color_key`, and `nearest` filtering, and expose all 9 retail fonts (`MenuSft`, `D1Sft`, `MenuFon`, `LargeFon`, `MenuBlkFon`, `IconFon`, `MatrixFon`, `Matrix1Fon`, `Matrix2Fon`) plus `Mono8x16` with `Top`/`Bottom` baseline selection.

#### Scenario: Named sprite with `src_rect` crop and raw CP1251 bytes
- **WHEN** a HUD command emits `m16\tablo.txr` cropped to `[479, 0, 1024, 50]` and raw `icon.fon` bytes
- **THEN** `UiDrawList` records the exact pack, normalized asset name, `src_rect`, font slot, baseline, and CP1251 byte payload deterministically with zero GPU or `HashMap` dependencies.

### Requirement: Retail 4-State Widgets, Hover Cursors, and 500 ms Tooltips
`crates/openkor-ui` SHALL provide deterministic headless retail widgets matching `controls.cpp`: 4/6-state image Push/Radio/Check buttons, `0..100` Sliders, scrollable `ListBox`es, CP1251 `EditBox`es (`0x80000000` overwrite + 300 ms blinking cursor via `UiController::tick`), full modal touch routing, context-specific cursors (`LOAD.RES` vs `ind16.RES`), and 500 ms tooltip banners (`MessTable[id + 26]`).

#### Scenario: Push, Radio, CheckBox, Slider, and EditBox match retail interaction semantics
- **WHEN** pointer hover/press/release, drag, and keyboard events are delivered to retail buttons, checkboxes, sliders, and editboxes
- **THEN** Push buttons activate on release inside bounds, CheckBoxes toggle state and return checked/unchecked intent, Sliders track pointer drag smoothly in `0..=100`, and EditBoxes clear initial text on first printable CP1251 character while blinking their underline cursor every 300 ms.

#### Scenario: Hovering a control for 500 ms shows the retail tooltip banner
- **WHEN** the pointer rests over a control with ID `102` (or `>= 1000`) for more than 500 ms without input
- **THEN** `UiDrawList` emits `tip1_left.msk`, tiled `tip1_midd.msk`, and `tip1_right.msk` near the cursor with `MessTable[128]` (or `MessTable[170]` for control rebind rows) clamped inside the canvas.

### Requirement: Palette-Indexed Thumbnails and Frozen Scene Backdrop Draw Commands
`UiDrawList` SHALL expose `UiDrawCmd::IndexedImage` (carrying raw 8-bit palette-indexed pixels, dimensions, content key, and source palette pack) and `UiDrawCmd::GrabbedBackdrop` (referencing the renderer's captured native 3D frame) while keeping `openkor-ui` strictly headless.

#### Scenario: Singleplayer save thumbnail and ESC backdrop emit deterministic draw commands
- **WHEN** `SinglePlayer` displays a `.pl1` save with a `72×54` `cont` stream or `EscMenu` renders over a paused world
- **THEN** `UiDrawList` records `UiDrawCmd::IndexedImage` with `UiPackId::Load` palette metadata or `UiDrawCmd::GrabbedBackdrop` deterministically with zero GPU or `HashMap` dependencies.

### Requirement: Singleplayer `F1–F3` Overlay Pause and Dismiss Parity
Opening `F1`, `F2`, or `F3` overlays in singleplayer SHALL request simulation freeze via frozen-frame backdrop without enabling the manual `Pause` (`m16\pause.msk`) overlay; pressing `F1`, `F2`, `F3`, or `Esc` while any `F1–F3` overlay is open SHALL dismiss all `F1–F3` overlays and resume simulation without opening `EscMenu` on the first `Esc`.

#### Scenario: F1–F3 pauses simulation cleanly and Esc dismisses F1–F3 before ESC menu
- **WHEN** the player presses `F1` while driving, then presses `Esc` once, and then presses `Esc` a second time
- **THEN** `F1` freezes simulation without displaying `m16\pause.msk`, the first `Esc` closes `F1` and resumes simulation while staying `InGame`, and the second `Esc` opens `EscMenu`.

### Requirement: Live Replay Controls, Steering/Pedal Options, and Music Shuffle UI
`UiController` SHALL emit live playback and recording actions from the `Records` screen (removing the Play stub notice), expose deadzone, split-pedal, `$dev_001+` controller axis/button binding, and music shuffle options, and support subtle UI click audio cues.

#### Scenario: Clicking Play on a replay emits live playback action
- **WHEN** the user selects an existing `.tr` entry on the `Records` screen and activates Play
- **THEN** `UiController` emits a live replay start action instead of a stub notice popup

### Requirement: Out-of-Fuel, Ignition-Off, and Outside-Cab Gauge HUD Telemetry
`openkor-ui` SHALL render retail bottom-strip prompts for empty fuel (`mess[117]`) and stopped ignition (`mess[118]`) in `HudSnapshot` and provide outside-cab gauge telemetry formatting for chase-view mini-panel display.

#### Scenario: Empty fuel or stopped engine displays retail bottom-strip prompt
- **WHEN** the player presses ignition with empty fuel or sits with the engine stopped
- **THEN** the HUD displays `mess[117]` or `mess[118]` in the retail bottom notification strip without colliding with higher-priority notices

### Requirement: Resolution-Independent Centered Map and Minimap Icons
`openkor-ui` SHALL emit map and minimap icons (`I_tr_my*`, `I_tr_opp`, `I_tr_myc`, towns, fuel, STO, parking, race ring, obstacles, presents) anchored at their isotropic projected center point `(x, y)` rather than a fixed unscaled `-5.0` top-left offset or horizontally compressed coordinate so markers align on road lines across all resolutions and aspect ratios.

#### Scenario: Player chevron and traffic icons align on road center at 1080p and 1440p
- **WHEN** `HudState` draws the minimap or full map at `1920x1080` or `2560x1440` with a vehicle on a road segment
- **THEN** the emitted icon command carries centered anchoring at the exact isotropic projected road coordinates without unscaled `-5.0` drift or horizontal squish.

### Requirement: Runtime VSync, FPS Cap, and Interpolation Controls in `dev_menu`
`dev_menu` Tab 5 (`5. Рендер`) SHALL expose quick diagnostic pacing and MSAA controls (`VSync`, `Интерполяция`, `Лимит FPS`, `MSAA`) alongside all existing debug toggles (`3D-метки ИИ-трафика`, `3D-метки света`, `Wireframe`, `Сбросить ИИ-трафик рядом`, `Камера Каб`) synchronized with `openkor.ini` (keeping `dev_menu.ini` debug-only), while removing redundant user HUD sliders (`Пробел HUD`, `Масштаб HUD`).

#### Scenario: Two-column Tab 5 controls stay inside bounds, emit actions, and round-trip INI
- **WHEN** the user activates VSync, Render Interpolation, FPS Limit, MSAA, `3D-метки ИИ-трафика`, `3D-метки света`, `Wireframe`, `Сбросить ИИ-трафик рядом`, or `Камера Каб` on Tab 5 (`5. Рендер`) at `620×440` and `900×600`
- **THEN** all Tab 5 controls and Light Inspector boxes have non-overlapping hitboxes inside the panel, duplicate user HUD gap/scale sliders are absent (remaining editable in OpenKOR Settings), `dev_menu` emits matching `UiAction`s, and `openkor.ini` round-trips cleanly without clobbering CLI overrides or writing user keys into `dev_menu.ini`.

### Requirement: Dual-Column Controls Rebinding and Compact Default Reset
`crates/openkor-ui` SHALL initialize `active_alt_keys` with the 6 compact alternates, SHALL support selecting, capturing, and clearing both primary and secondary columns on `Controls` via mouse (left-click capture, outside-grid cancel, overlay-guarded right-click clear) and directional keyboard/gamepad navigation (`Left`/`Right`, `Enter`, idle `Backspace` clear), SHALL emit `SaveKeyBindings` only on actual changes, and SHALL restore compact `alt_keys` on Default (`141`).

#### Scenario: Binding, clearing, and overlay-safe right-click in the Controls screen
- **WHEN** the user selects the secondary column via mouse or directional `Right` (`Left` selects primary), captures a non-`Esc` key, and later right-clicks a slot (with `dev_menu` and economy dialogs closed) or presses `Backspace` while not capturing
- **THEN** duplicates are cleared across all `keys` and `alt_keys` entries (including the same action) before writing the target column, `Escape` or outside-grid click cancels capture without change, clearing sets only the target slot to `0`, and leaving `Controls` emits `SaveKeyBindings` only if `keys` or `alt_keys` differs from `orig_keys`/`orig_alt_keys`

#### Scenario: Default button restores retail primary and compact secondary bindings
- **WHEN** the user activates the Default button (`141`) on `UiScreen::Controls` after customizing primary and secondary bindings
- **THEN** `keys` resets to the 43 retail defaults and `alt_keys` resets to the 6 compact alternates (`[`, `]`, `Q`, `E`, `=`, `-`)

### Requirement: Dynamic Key Prompt Substitution in Bottom HUD Prompts (`DEV-017`)
The HUD prompt pipeline SHALL rewrite hardcoded retail key tokens in actual bottom-screen key prompts (`mess[57]`, `58`, `72`, `118`, `306`) via a single-pass scanner to show the player's live bound key (`<Key>`) for `Buy/Refuel` (action 33), `Sell/Unload` (action 34), or `Start Engine` (action 41) when active bindings differ from retail defaults, leaving default/unbound/non-keyboard bindings and non-prompt notices untouched and matching Cyrillic words (`плюс`, `минус`) only as whole words.

#### Scenario: Rebound Buy/Refuel key updates gas and warehouse prompts
- **WHEN** the player rebinds action 33 (`Buy/Refuel`) from retail default `Num+` (`0x6B`) to `E` (`0x45`) and sees `mess[306]` (`"остановитесь и нажмите <+> для обслуживания"`) or `mess[58]` (`"Для покупки нажмите плюс"`)
- **THEN** the prompt displays `<E>` in place of `<+>` and whole-word `плюс` without altering substrings inside unrelated words

#### Scenario: Rebound Start Engine key updates ignition prompt
- **WHEN** the player's engine is stopped and action 41 (`Start Engine`) is rebound from `Space` (`0x20`) to `F` (`0x46`)
- **THEN** the ignition prompt (`mess[118]`) replaces `<Space Bar>` or `<пробел>` with `<F>`

#### Scenario: Swapped or cross-token bindings do not double-substitute
- **WHEN** the player binds action 33 (`Buy/Refuel`) to `-` (`0xBD`, formatted as `<->`) and action 34 (`Sell/Unload`) to `E` (`0x45`, formatted as `<E>`) on `mess[57]` (`"Для загрузки/выгрузки используйте плюс/минус"`)
- **THEN** single-pass scanning produces `"Для загрузки/выгрузки используйте <->/<E>"` without re-matching the emitted `<->` as `Sell`

#### Scenario: Non-prompt notices are never rewritten
- **WHEN** an arbitrary non-prompt notice such as `"Снимок: /tmp/плюс/shot.png"` or an AI screen message containing `<->` is displayed in `active_screen_notice` while action 33 or 34 is rebound
- **THEN** the bottom notice strip displays the notice text verbatim without substituting key names

#### Scenario: Default or unbound keys preserve original retail prompt text
- **WHEN** an action still uses its retail default primary key (`Num+` for 33, `Num-` for 34, `Space` for 41, even with `DEV-016` secondary compact alternates) or has no valid keyboard binding (`1..=255`)
- **THEN** the prompt preserves the original `mess.txt` token text verbatim

#### Scenario: Secondary-only keyboard binding is shown when primary is cleared
- **WHEN** the player clears primary action 33 (`-1` or `0`) while keeping a keyboard secondary binding such as `=` (`0xBB`)
- **THEN** the prompt replaces the Buy/Refuel token with `<=>`

### Requirement: Isotropic Widescreen Map Projection Without Horizontal Compression
`draw_retail_map` SHALL project Full Map and Minimap road segments, icons, and labels onto `LogicalCanvas::FullViewport` using a single isotropic scale `s` bounded by continuous 4:3 reference width `vw.min(vh * 4/3)` and height `vh` without extra horizontal compression, anchoring at `W / 20` on widescreen (`40.0` on 4:3 full map), keeping full-map roads within `vw - 40.0`, and keeping the minimap box 4:3-proportional.

#### Scenario: Equal world X and Y road segments render with identical screen lengths across aspect ratios
- **WHEN** `draw_hud` renders `MapMode::Full` or `MapMode::Minimap` on `1280x720` (16:9), `3440x1440` (21:9), `2560x1900` (near-4:3 HiDPI), and `1080x2400` (portrait) with equal-length east-west and north-south road segments
- **THEN** emitted `UiDrawCmd::Line` screen lengths for both segments are equal (`|dx_px - dy_px| < 1e-3`), full-map roads stay within `[left, vw - 40.0]` without right-edge overflow, the minimap box stays 4:3-proportional anchored at `x = W / 20`, and the player arrow sits at the exact minimap box center

#### Scenario: 4:3 viewports preserve retail Full Map and Minimap pixel layout
- **WHEN** `draw_hud` renders `MapMode::Full` and `MapMode::Minimap` on `800x600` (4:3)
- **THEN** full-map origin uses `(40.0 - s * min_x, 40.0 - s * min_ny)` and minimap box uses `[W/20, W/3 - W/20] x [H/4, 3H/4]` centered at `(W/6, H/2)`

### Requirement: Dev-Menu Map Reveal Reset on World Unload
`DevMenuState::on_world_unloaded` SHALL reset `reveal_map` to `false` alongside `sim_paused` so a previously toggled DevMenu map-reveal flag does not stay checked or out of sync after returning to the menu or loading another world.

#### Scenario: Unloading a world clears DevMenu reveal_map state
- **WHEN** `dev_menu.reveal_map` is enabled during gameplay and `dev_menu.on_world_unloaded()` runs on world exit or reload
- **THEN** `dev_menu.reveal_map` is `false`

### Requirement: Retail Front-End Multiplayer Setup, Host, and Lobby Popups
`crates/openkor-ui` SHALL implement `UiScreen::Multiplayer`, `UiScreen::MpHost`, and `UiScreen::MpPopup` using verified retail `LOAD.RES` assets and coordinates (11×4 tractor masks `n\%s%d.msk`, LAN/IP list with control ID `123`, Arcade/Sim + Circuit/Trial/Truckball + `trafm`/`daym`/`weatm` sliders, and `MenuPopup{A0,A1,A2,A3,B}.msk` popups including 3-line `mess[77..=79]` IP prompt and tooltips) while remaining strictly headless with zero networking dependencies.

#### Scenario: Main Menu Multiplayer opens vehicle/connection screen and transitions to Host or Join popups
- **WHEN** the user activates `CMD_MULTIPLAYER` (`104`) on `UiScreen::MainMenu`, cycles tractor/color, and clicks `Host` or `Join` (with LAN vs IP selected)
- **THEN** `UiScreen` transitions from `MainMenu` to `Multiplayer` (cycling 11 tractors and 4 colors), opens `MpHost` on `Host` (emitting `MpStartHost` on `Next` with persisted `trafm`/`daym`/`weatm` and `arcad`), opens `MpPopup::Address` (`MenuPopupB`) on IP `Join` or emits `MpStartJoin` directly on LAN `Join`, and renders cleanly via `UiDrawList`.

### Requirement: In-Game Multiplayer Connect Sidebar and End-Game Scoreboard Screens
`crates/openkor-ui` SHALL implement `UiScreen::MpConnect` (`COMMON/esc16.RES` `m_16\BackConnect.txr` left sidebar with `start`/`mmenu` buttons and per-player Ready/Not Ready rows for host, plus waiting status for clients) and extend `EndGameMode` with `MpRaceWin` (`BackWin1.txr`), `MpRaceLose` (`BackLoose3.txr`), `MpTballWin` (`BackWin2.txr`), and `MpTballLose` (`BackLoose4.txr`) rendering the 2×4 `ScoreRow` scoreboard.

#### Scenario: Host Connect sidebar renders readiness list and emits start/main-menu actions
- **WHEN** `UiScreen::MpConnect` renders with host lobby nicknames and `loaded_flags` and the host clicks `start` (`162`) or `mmenu` (`163`)
- **THEN** each player row displays its nickname and localized Ready/Not Ready text at retail coordinates `(60/131, 538 + row*13)`, clicking `start` emits `UiAction::MpStartRace`, and clicking `mmenu` emits `UiAction::MpReturnToMainMenu`.

#### Scenario: Multiplayer EndGame renders retail win/lose backdrop and 2x4 scoreboard
- **WHEN** `EconomyDialog::EndGame` renders with `MpRaceWin`, `MpRaceLose`, `MpTballWin`, or `MpTballLose` and populated `HudSnapshot::score_rows`
- **THEN** it draws the matching `m_16\BackWin{1,2}.txr` or `m_16\BackLoose{3,4}.txr` backdrop and renders up to 8 ranked rows (`m:ss` for Ring/Trial, `$score` for Truckball).

### Requirement: Retail Multiplayer HUD and ESC Menu Restrictions
When `HudSnapshot::mp_mode != 0`, `UiController` (keyboard, gamepad, and touch quick buttons) and `UiScreen::MpEscMenu` SHALL disable `F3`/`F4`/`F5`, Save/Load (rendering retail `_f.txr` disabled faces), quicksave/quickload, and world pause on `Esc`/`F1`/`F2`/touch Pause; SHALL allow live `F2` scoreboard toggle in Truckball without pausing; and SHALL disable `Tab`/touch map cycling in Truckball while keeping map enabled in Ring/Trial.

#### Scenario: Multiplayer gameplay blocks SP-only panels and pause while keeping live Truckball F2 scoreboard
- **WHEN** `UiController` receives `F2`, `F3`, `F4`, `F5`, `Tab`, `Esc`, or touch quick buttons with `snap.mp_mode != 0`
- **THEN** `F3`/`F4`/`F5` and touch `CompanyF4`/`Radio`/`Interact` are ignored, `Esc`/touch `Pause` opens `MpEscMenu` without emitting `SetPaused(true)` and disables Save/Load (and Restart for clients), `F2` toggles the live Truckball scoreboard without pausing (`snap.mp_race_type == 2`), and `Tab`/touch `Map` is ignored in Truckball (`mp_race_type == 2`) while working in Ring/Trial.

### Requirement: Active Text-Input Demand Query for OS and Mobile IME
`crates/openkor-ui` SHALL expose `UiController::wants_text_input(&self) -> bool` with exact overlay precedence: if `dev_menu.open`, return `dev_menu.active_edit_id != 0`; else if `economy.is_some()`, return `false`; else return `true` only when a `RetailEditBox` is actively focused (`DriverChoice`, `EscSave`, `Records` film input, or `MpPopup { kind: MpPopupKind::Address { .. } }`).

#### Scenario: Text-input query respects overlay precedence and edit-box focus
- **WHEN** `UiController` is evaluated across `MainMenu`, `InGame`, `EscMenu`, `Multiplayer` lobby, `EconomyDialog`, `dev_menu.open` (with `active_edit_id == 0` over `DriverChoice` vs `active_edit_id != 0`), and focused `RetailEditBox` states (`DriverChoice`, `EscSave`, `Records`, `MpPopupKind::Address`)
- **THEN** `wants_text_input()` returns `true` only when `dev_menu` is editing or an unobstructed `RetailEditBox` is focused, and `false` in all other states

### Requirement: Dev Menu Tab 5 MSAA Preset Control and INI Persistence
`DevMenuState` SHALL store `msaa_samples` (default `1`) and `supported_msaa_mask` (default `1x`/`2x`/`4x`), persist `[GRAPHICS] msaa=<1|2|4>` in `openkor.ini` via `Vfs` without overwriting disk when a CLI override is active, and place a non-overlapping MSAA preset button (`MSAA: Выкл / 2x / 4x`) on Tab 5 that cycles only through adapter-supported sample counts and emits `UiAction::SetMsaaSamples(u32)`.

#### Scenario: Tab 5 MSAA button cycles only supported presets and isolates CLI overrides
- **WHEN** `DevMenuState` has `supported_msaa_mask` allowing `{1, 4}` (no `2x`) and the user clicks the Tab 5 MSAA button twice, and in a separate session a CLI override sets `msaa = 4` over persisted `msaa = 1` before saving unrelated flags
- **THEN** clicking the button cycles `1 -> 4 -> 1` without getting trapped at `1x`, emits `UiAction::SetMsaaSamples(4)` then `UiAction::SetMsaaSamples(1)`, overlaps zero existing Tab 5 widgets, and preserves `msaa=1` in `openkor.ini` during an active CLI override until explicitly modified in Tab 5 or `OpenKorGraphics`

### Requirement: Fullscreen Clear Flag on Frozen-Backdrop UI Screens
`UiController::build_draw_list` SHALL set `UiDrawList::clear_black = true` whenever `freezes_world_with_backdrop()` is active (in addition to front-end and fullscreen end-game viewer screens), because frozen modals render an opaque fullscreen `GrabbedBackdrop` quad and setting `clear_black = true` lets `RenderEngine` stay on a single `LoadOp::Clear` + `StoreOp::Discard` pass with zero MSAA reseeding.

#### Scenario: Frozen ESC/Map/Economy modals emit clear_black while live-3D HUD keeps clear_black false
- **WHEN** `UiController::build_draw_list` runs for an in-game frozen modal (`EscMenu`, `Map`, `Warehouse`, `Shop`) versus live in-game driving (`UiScreen::InGame` with no freezing modal)
- **THEN** frozen modals emit `dl.clear_black == true` alongside `UiDrawCmd::GrabbedBackdrop`, while live in-game HUD emits `dl.clear_black == false`

### Requirement: Unified `openkor.ini` User Settings with Non-Destructive Migration
`crates/openkor-ui` SHALL persist OpenKOR user preferences (`[GRAPHICS]`, `[DISPLAY]`, `[HUD]`, `[TOUCH]`) in `openkor.ini` via `openkor-formats::ini` and `Vfs` without touching `TRUCK.INI`, performing one-time non-destructive migration from legacy `dev_menu.ini` user keys inside `UiController::load_mess` when `openkor.ini` does not exist, while keeping `dev_menu.ini` strictly for `[DEBUG]` (`mini_hud`, `profiler_hud`, `world_traffic`, `world_lights`, `wireframe`) and `[BOOKMARKS]`.

#### Scenario: First-run migration imports legacy dev_menu.ini user keys into openkor.ini without losing bookmarks
- **WHEN** `UiController::load_mess` loads a `Vfs` containing legacy `dev_menu.ini` (with `vsync=0`, `max_fps=144`, `msaa=4`, `hud_scale_pct=85`, `touch_steer_mode=slider`, `mini_hud=1`, and `[BOOKMARKS]`) and no `openkor.ini`
- **THEN** user preferences populate from `dev_menu.ini` and write atomically to `openkor.ini` (retaining migrated values in memory even if `Vfs` is read-only), malformed integer values fall back to safe defaults, subsequent `dev_menu.ini` writes store only `[DEBUG]` flags (`mini_hud`, `profiler_hud`, `world_traffic`, `world_lights`, `wireframe`) and `[BOOKMARKS]`, per-field CLI overrides and MSAA clamping never clobber persisted `openkor.ini` values, and `TRUCK.INI` remains untouched.

### Requirement: In-Game Pure-Rust OpenKOR Graphics Settings Screen
`crates/openkor-ui` SHALL unify Main Menu `GraphicsOptions` (inside the Main Menu ring with retail `LOAD.RES` arrows/scrollbar/`c\def`/`g\canc`) and in-game `OpenKorGraphics` (from `EscMenu`/`MpEscMenu` with `Esc16` scrollbar) around a scrollable settings list supporting keyboard, mouse (+ wheel), gamepad, and touch for presets (`Classic`/`Low`/`Medium`/`High`/`Ultra`/`Custom`), MSAA, Render Scale, No LOD, Draw Distance, retail `grf`/`dtl`, VSync, FPS Cap, and Interpolation.

#### Scenario: Opening OpenKOR Graphics from Main Menu and ESC/MP ESC applies presets and persists settings
- **WHEN** the user opens Graphics directly from the Main Menu ring, from singleplayer `EscMenu`, or from multiplayer `MpEscMenu` (with keyboard, gamepad, mouse/wheel, or touch), scrolls through the list, selects a preset (e.g. `Classic` or `High`), tweaks Render Scale, No LOD, or retail `grf`/`dtl` (switching preset to `Custom` for OpenKOR graphics tweaks), and uses Default (`c\def`), Cancel (`g\canc`), or Back/`Esc`
- **THEN** preset selection applies coherent Phase 1 graphics defaults (clearing graphics CLI shadows) and emits typed graphics/pacing `UiAction`s immediately, MSAA cycles only adapter-supported values via `supported_msaa_mask`, manual tweaks switch the preset badge to `Custom`, `openkor.ini` persists atomically via `Vfs` while retail `grf`/`dtl` persist to `TRUCK.INI` (`video` untouched), Main Menu `g\canc` restores pre-entry snapshot, scrolling and pointer/touch hit-testing honor centered `FullViewport` widths, multiplayer `MpEscMenu` keeps simulation unpaused, and Back/`Esc` returns cleanly to `MainMenu`, `EscMenu`, or `MpEscMenu`

### Requirement: PassProfiler Frame Timing Telemetry in Dev Menu
`crates/openkor-ui` SHALL carry headless `FrameProfileSnapshot` telemetry (frame history ring, rolling `Avg`/`P95`/`1% Low`/`Max`, hierarchical CPU/GPU phase scopes, overlap-safe GPU tail/union pass timings, GPU wall-clock span, and `ProfilerResourceStats`) on `HudSnapshot` and present it on dedicated Tab 6 (`6. Профайлер`) plus the detachable Profiler HUD overlay with zero GPU dependencies in `openkor-ui`.

#### Scenario: Dev Menu Tab 5 renders CPU and optional GPU pass timings cleanly without hitbox overlap
- **WHEN** `HudSnapshot` provides `frame_profile` / `pass_timings` (both with `gpu_timestamps_enabled = true` and `false`) and `dev_menu` renders Tab 6 (`6. Профайлер`) at minimum (`620×440`) and default (`900×600`) panel sizes
- **THEN** Tab 6 renders frametime history graph, CPU/GPU phase breakdown, GPU timeline (or explicit `GPU: N/A` notice), scrollable pass timings (CPU, incremental GPU `Tail`, `Span`, and `Raw/N`), and resource/VRAM counters strictly inside panel bounds with zero overlap against interactive controls and zero GPU dependencies in `openkor-ui`.

### Requirement: Clustered Lighting Preference in `openkor.ini` and Graphics Settings UI
`crates/openkor-ui` SHALL persist `[GRAPHICS] clustered_lighting=<0|1>` in `openkor.ini` via `openkor-formats::ini` and `Vfs` (defaulting to `false` on `Classic` and `true` on `Low`/`Medium`/`High`/`Ultra`, without touching `TRUCK.INI`), expose an `"Освещение: Классика / Кластерное"` row in the unified Main Menu and ESC/MP ESC Graphics Settings screen, and switch the preset badge to `Custom` when toggled manually.

#### Scenario: Presets and manual toggles synchronize clustered_lighting and persist cleanly in openkor.ini
- **WHEN** the user selects `Classic` vs `High` in Graphics Settings, then manually toggles `"Освещение"`, saves to `openkor.ini`, and reloads settings in a fresh session
- **THEN** `Classic` sets `clustered_lighting = false`, `Low`/`Medium`/`High`/`Ultra` set `clustered_lighting = true`, toggling manually switches `preset` to `Custom` and emits a typed `UiAction`, `openkor.ini` round-trips `[GRAPHICS] clustered_lighting` cleanly, and `TRUCK.INI` remains untouched

### Requirement: Transient Render Debug View Toggle in Dev Menu Tab 5
`DevMenuState` SHALL expose a transient `RenderDebugView` selector (`Выкл` / `Кластеры` / `Глубина`) on Tab 5 (`Отладка`) that fits cleanly without hitbox overlap at minimum (`440 px`) and default (`540 px`) panel heights, emits a typed `UiAction::SetRenderDebugView` on activation, and always resets to `Off` on startup (never persisted to `openkor.ini` or `dev_menu.ini`).

#### Scenario: Dev Menu Tab 5 cycles render debug view cleanly without overlapping existing controls
- **WHEN** the user opens `dev_menu` Tab 5 (`Отладка`) at `440 px` and `540 px` heights and activates the `"Отладка рендера"` button three times
- **THEN** the control cycles `Off -> LightClusterHeatmap -> LinearDepth -> Off`, emits matching `UiAction::SetRenderDebugView` events, has zero hitbox overlap with existing Tab 5 widgets or Light Inspector / Pass Timings panels, and does not persist debug view state into `openkor.ini` or `dev_menu.ini`

### Requirement: Shadow Quality Setting in `openkor.ini`, Atomic `SetOpenKorGraphics`, and Graphics Settings Screen
`crates/openkor-ui` SHALL persist `[GRAPHICS] shadows=<off|low|medium|high|ultra>` in `openkor.ini` via `Vfs` without touching `TRUCK.INI` (deriving legacy defaults from `preset` and honoring non-destructive CLI overrides), carry `shadows` atomically in `UiAction::SetOpenKorGraphics`, map presets (`Classic -> Off`, `Low -> Low`, `Medium -> Medium`, `High -> High`, `Ultra -> Ultra`), expose `"Тени"` in Graphics Settings, and switch `preset` to `Custom` on manual edits.

#### Scenario: Presets, legacy INI migration, CLI shadows, and manual toggles synchronize ShadowQuality cleanly
- **WHEN** `openkor-ui` loads a pre-Phase-4 `openkor.ini` with `preset=High` and no `shadows=` key, applies `Classic`/`Low`/`Medium`/`High`/`Ultra` presets, manually steps `"Тени"`, applies a CLI `--shadows` override, saves unrelated settings, and reloads in a fresh session
- **THEN** missing `shadows=` defaults from `preset` (`High -> High`), each preset sets its matching `ShadowQuality`, manual stepping switches `preset` to `Custom` and emits atomic `UiAction::SetOpenKorGraphics` carrying the updated `shadows`, active CLI overrides do not clobber disk `shadows=`, `openkor.ini` round-trips cleanly, and `TRUCK.INI` remains untouched

### Requirement: Shadow Cascades Debug View Mode in Dev Menu Tab 5
`DevMenuState` SHALL extend transient `RenderDebugView` with `ShadowCascades` (`Каскады`) cycled in `F11` Tab 5 (`Отладка`: `Выкл` → `Кластеры` → `Глубина` → `Каскады` → `Выкл`), emitting `UiAction::SetRenderDebugView` without hitbox overlap at `440 px` or `540 px` panel heights and always resetting to `Off` on startup (never persisted to `openkor.ini` or `dev_menu.ini`).

#### Scenario: Dev Menu Tab 5 cycles through ShadowCascades cleanly without persisting debug state
- **WHEN** the user activates `"Отладка рендера"` four times on `dev_menu` Tab 5 (`Отладка`) at `440 px` and `540 px` heights
- **THEN** the control cycles `Off -> LightClusterHeatmap -> LinearDepth -> ShadowCascades -> Off`, emits matching `UiAction::SetRenderDebugView` actions with zero overlapping hitboxes, and leaves `openkor.ini` and `dev_menu.ini` free of debug-view keys

### Requirement: Shadow Atlas Preview Debug View Mode in Dev Menu Tab 5
`DevMenuState` SHALL extend transient `RenderDebugView` with `ShadowAtlas` (`"Атлас"`) cycled in `F11` Tab 5 (`Отладка`: `Выкл` → `Кластеры` → `Глубина` → `Каскады` → `Атлас` → `Выкл`), emitting `UiAction::SetRenderDebugView(RenderDebugView::ShadowAtlas)` without hitbox overlap at `440 px` or `540 px` panel heights and always resetting to `Off` on startup (never persisted to `openkor.ini` or `dev_menu.ini`).

#### Scenario: Dev Menu Tab 5 cycles through ShadowAtlas cleanly without persisting debug state
- **WHEN** the user activates `"Отладка рендера"` five times on `dev_menu` Tab 5 (`Отладка`) at `440 px` and `540 px` panel heights
- **THEN** the control cycles `Off -> LightClusterHeatmap -> LinearDepth -> ShadowCascades -> ShadowAtlas -> Off`, emits matching `UiAction::SetRenderDebugView` actions with zero overlapping hitboxes, and leaves `openkor.ini` and `dev_menu.ini` free of debug-view keys

### Requirement: Reflection Quality Setting in `openkor.ini`, Atomic `SetOpenKorGraphics`, and Graphics Settings Screen
`crates/openkor-ui` SHALL persist `[GRAPHICS] reflections=<off|low|medium|high|ultra>` in `openkor.ini` via `Vfs` without touching `TRUCK.INI` (with preset defaults, pre-Phase-5 INI upgrade, and non-destructive CLI shadow tracking), carry `reflections` atomically in `UiAction::SetOpenKorGraphics`, expose `"Отражения"` in unified Graphics Settings, and switch `preset` to `Custom` on manual edits.

#### Scenario: Presets, legacy INI migration, CLI reflections override, and manual toggles synchronize ReflectionQuality cleanly
- **WHEN** `openkor-ui` loads a pre-Phase-5 `openkor.ini` with `preset=High` and no `reflections=` key, applies `Classic`/`Low`/`Medium`/`High`/`Ultra` presets, manually steps `"Отражения"`, applies a CLI `--reflections` override, saves unrelated settings, and reloads in a fresh session
- **THEN** missing `reflections=` defaults from `preset` (`High -> High`), each preset sets its matching `ReflectionQuality`, manual stepping switches `preset` to `Custom` and emits atomic `UiAction::SetOpenKorGraphics` carrying the updated `reflections`, active CLI overrides do not clobber disk `reflections=`, `openkor.ini` round-trips cleanly, and `TRUCK.INI` remains untouched

### Requirement: Puddle Mask and Roughness Debug View Modes in Dev Menu Tab 5
`DevMenuState` SHALL extend transient `RenderDebugView` with `PuddleMask` (`"Лужи"`) and `Roughness` (`"Шерохов."`) cycled in `F11` Tab 5 (`Отладка`: `Выкл` → `Кластеры` → `Глубина` → `Каскады` → `Атлас` → `Лужи` → `Шерохов.` → `Выкл`), emitting `UiAction::SetRenderDebugView` without hitbox overlap or label clipping at minimum (`620×440`) and default (`540 px` height) panel sizes and always resetting to `Off` on startup.

#### Scenario: Dev Menu Tab 5 cycles through PuddleMask and Roughness cleanly without persisting debug state
- **WHEN** the user activates `"Отладка рендера"` seven times on `dev_menu` Tab 5 (`Отладка`) at `620×440` and default panel sizes
- **THEN** the control cycles `Off -> LightClusterHeatmap -> LinearDepth -> ShadowCascades -> ShadowAtlas -> PuddleMask -> Roughness -> Off`, emits matching `UiAction::SetRenderDebugView` actions with zero overlapping hitboxes or clipped labels, and leaves `openkor.ini` and `dev_menu.ini` free of debug-view keys

### Requirement: Normals and SSRConfidence Debug View Modes in Dev Menu Tab 5
`DevMenuState` SHALL extend transient `RenderDebugView` cycling in `F11` Tab 5 (`Отладка`) with `Normals` (`"Нормали"`) and `SSRConfidence` (`"SSR"`) after `Roughness` (`Выкл` → `Кластеры` → `Глубина` → `Каскады` → `Атлас` → `Лужи` → `Шерохов.` → `Нормали` → `SSR` → `Выкл`), emitting `UiAction::SetRenderDebugView` without hitbox overlap or label clipping at minimum (`620×440`) and default (`760×540`) panel sizes and never persisting debug state.

#### Scenario: Dev Menu Tab 5 cycles through Normals and SSRConfidence cleanly without persisting debug state
- **WHEN** the user activates `"Отладка рендера"` nine times on `dev_menu` Tab 5 (`Отладка`) at `620×440` and `760×540` panel sizes
- **THEN** the control cycles `Off -> LightClusterHeatmap -> LinearDepth -> ShadowCascades -> ShadowAtlas -> PuddleMask -> Roughness -> Normals -> SSRConfidence -> Off`, emits matching `UiAction::SetRenderDebugView` actions with zero overlapping hitboxes or clipped labels, and leaves `openkor.ini` and `dev_menu.ini` free of debug-view keys

### Requirement: Bloom, Ambient Occlusion, and FXAA Preferences in `openkor.ini`, Atomic `SetOpenKorGraphics`, and Graphics Settings Screen
`crates/openkor-ui` SHALL persist `[GRAPHICS] bloom=<0|1>`, `ao=<0|1>`, and `fxaa=<0|1>` in `openkor.ini` via `Vfs` without touching `TRUCK.INI` (deriving legacy defaults from `preset` with CLI shadow tracking), carry all three atomically in `UiAction::SetOpenKorGraphics`, apply preset defaults (`Classic`: off; `Low`/`Medium`: `bloom+fxaa`; `High`/`Ultra`: `bloom+ao[Desktop]+fxaa`), expose 3 toggle rows in Graphics Settings, and switch `preset` to `Custom` on manual edits.

#### Scenario: Presets, legacy INI migration, CLI shadows, and manual Graphics Settings toggles synchronize bloom, ao, and fxaa cleanly
- **WHEN** `openkor-ui` loads a pre-Phase-6 `openkor.ini` containing `preset=High` and no `bloom=`/`ao=`/`fxaa=` keys, cycles presets (`Classic`, `Low`, `Medium`, `High`, `Ultra`), toggles `"Свечение (Bloom)"`, `"Затенение (AO)"`, and `"FXAA (при MSAA Выкл)"`, applies CLI overrides for `--bloom`/`--ao`/`--fxaa`, saves unrelated settings, and reloads in a fresh session
- **THEN** missing keys derive cleanly from `preset` (`Classic` -> all false; `Low`/`Medium` -> `bloom=true, ao=false, fxaa=true`; `High`/`Ultra` -> `bloom=true, ao=!android, fxaa=true`), manual toggles switch `preset` to `Custom` and emit atomic `UiAction::SetOpenKorGraphics` carrying updated `bloom`/`ao`/`fxaa` (while stepping `"Затенение (AO)"` on Android is a clean no-op keeping `ao=false`), active CLI overrides do not overwrite persisted `openkor.ini` values when unrelated keys save, `openkor.ini` round-trips cleanly, and `TRUCK.INI` remains untouched

### Requirement: AmbientOcclusion Debug View Mode in Dev Menu Tab 5
`DevMenuState` SHALL extend transient `RenderDebugView` cycling in `F11` Tab 5 (`Отладка`) with `AmbientOcclusion` (`"AO"`) after `SSRConfidence` (`Выкл` → `Кластеры` → `Глубина` → `Каскады` → `Атлас` → `Лужи` → `Шерохов.` → `Нормали` → `SSR` → `AO` → `Выкл`), emitting `UiAction::SetRenderDebugView(RenderDebugView::AmbientOcclusion)` without hitbox overlap or label clipping at minimum (`620×440`) and default (`760×540`) panel sizes and never persisting debug state.

#### Scenario: Dev Menu Tab 5 cycles through AmbientOcclusion cleanly without persisting debug state
- **WHEN** the user activates `"Отладка рендера"` ten times on `dev_menu` Tab 5 (`Отладка`) at `620×440` and `760×540` panel sizes
- **THEN** the control cycles `Off -> LightClusterHeatmap -> LinearDepth -> ShadowCascades -> ShadowAtlas -> PuddleMask -> Roughness -> Normals -> SSRConfidence -> AmbientOcclusion -> Off`, emits matching `UiAction::SetRenderDebugView` actions with zero overlapping hitboxes or clipped labels, and leaves `openkor.ini` and `dev_menu.ini` free of debug-view keys

### Requirement: Phase 6.2 Atmosphere, Tire Smoke, Unified Zoom, and Map Scale Preferences in `openkor.ini` and Graphics UI
`crates/openkor-ui` SHALL persist `[GRAPHICS] atmospheric_fog=<0|1>`, `tire_smoke=<0|1>`, `[DISPLAY] unified_zoom=<0|1>`, `zoom_xpyramid=<1.00..=2.40>` (stored as `zoom_xpyramid_centi: u32` preserving `Eq`), and `[HUD] map_line_width_pct=<75..=200>`, `map_icon_scale_pct=<75..=175>` in `openkor.ini` via `Vfs` without touching `TRUCK.INI` (deriving legacy defaults from `preset`), and append 5 scrollable rows (`15..=19`) to Graphics Settings.

#### Scenario: Presets, legacy INI migration, and manual Graphics Settings controls synchronize Phase 6.2 preferences cleanly
- **WHEN** `openkor-ui` loads a pre-Phase-6.2 `openkor.ini` (`preset=High`, missing Phase 6.2 keys), cycles presets (`Classic`, `Low`, `Medium`, `High`, `Ultra`), adjusts rows `15..=19` (`"Атмосферный туман"`, `"Дым от шин"`, `"Единый зум (Home/End)"`, `"Толщина дорог карты"`, `"Масштаб иконок карты"`), saves, and reloads
- **THEN** missing keys derive cleanly (`Classic` -> `atmospheric_fog=false, tire_smoke=false`; `Low..=Ultra` -> `atmospheric_fog=true, tire_smoke=true`; `unified_zoom=false`, `zoom_xpyramid_centi=160`, `map_line_width_pct=100`, `map_icon_scale_pct=100`), manual `[GRAPHICS]` toggles switch `preset` to `Custom`, `[DISPLAY]`/`[HUD]` rows preserve `preset`, existing rows `0..=14` keep their exact indices, `openkor.ini` round-trips cleanly, and `TRUCK.INI` remains untouched

### Requirement: Configurable Full-Map and Minimap Road Thickness and Icon/Label Scaling
`HudState` (`draw_retail_map`) SHALL scale full-map and minimap road line thickness by `map_line_width_pct / 100.0` (clamped `0.75..=2.0`) and scale map town/service/vehicle/present icons, labels, and label offsets by `map_icon_scale_pct / 100.0` (clamped `0.75..=1.75`) on top of the viewport base scale, keeping `100%` bit-identical to retail proportions.

#### Scenario: Map and minimap draw lists reflect configured road thickness and icon/label scale while preserving 100% parity
- **WHEN** `draw_retail_map` renders both full-map and minimap snapshots at `map_line_width_pct = 100 / 150` and `map_icon_scale_pct = 100 / 150`
- **THEN** at `100%` road thickness and icon/label scale match existing baseline values exactly, at `150%` emitted `UiDrawCmd::Line` thickness and icon/text scales multiply by `1.5×` with proportionally offset labels, and minimap scissor bounds remain strictly enforced

### Requirement: Automatic HiDPI 3D Render Scale Option in `openkor.ini`, Presets, and Graphics Settings
`crates/openkor-ui` SHALL support `RENDER_SCALE_PCT_AUTO = 0` (`"Авто"` in Graphics Settings Row 1; serialized as `render_scale_pct=auto` in `openkor.ini`, parsing `"auto"` and `"0"`), default `Medium`/`High`/`Ultra` presets to `RENDER_SCALE_PCT_AUTO` (keeping `Classic` at `100%` and `Low` at `75%`), preserve `Auto` across `OpenKorCliShadow` overrides, and carry `auto_render_scale: bool` in `UiAction::SetOpenKorGraphics`.

#### Scenario: Auto render scale round-trips in openkor.ini, preserves CLI shadows, and steps cleanly in Graphics Settings
- **WHEN** `OpenKorSettings` applies `Classic`, `Low`, `Medium`, `High`, and `Ultra`, encodes and parses `openkor.ini` (`render_scale_pct=auto` and explicit `render_scale_pct=85`), applies a CLI `--render-scale 0.75` override over persisted `auto`, and steps Graphics Settings Row 1 (`"Масштаб рендера"`)
- **THEN** `Classic` sets `100%`, `Low` sets `75%`, `Medium`/`High`/`Ultra` set `RENDER_SCALE_PCT_AUTO` (`"Авто"`), `openkor.ini` round-trips `render_scale_pct=auto` cleanly without touching `TRUCK.INI`, CLI `--render-scale` does not clobber persisted `auto` when saving unrelated settings, and stepping Row 1 emits `UiAction::SetOpenKorGraphics` with accurate `auto_render_scale` and `render_scale`

### Requirement: Dev Hot-Reload Shortcut (`Ctrl+F5`) and Transient Cabin Auto-Reload Toggle in Tab 5
`UiInputEvent::Key` SHALL carry `ctrl: bool`, `UiController::handle_input` SHALL intercept `Ctrl+F5` before `dev_menu.open` and `CbRadio` to emit `UiAction::DevReloadMaterials`, and `DevMenuState` SHALL place `"Reload PBR/Каб"` and transient `[x] АвтоКаб` (`UiAction::SetDevCabinAutoReload(bool)`) cleanly on Tab 5 (`5. Рендер`), resetting transient flags on `on_world_unloaded()` and never writing them to `TRUCK.INI` or `openkor.ini`.

#### Scenario: Ctrl+F5 and Tab 5 reload controls work cleanly at 620x440 and 760x540 without conflicts or config writes
- **WHEN** `UiController` receives `Ctrl+F5` (during driving or with `F11` open) versus bare `F5`, and `DevMenuState` renders Tab 5 (`5. Рендер`) at `620×440`, `760×540`, and `900×600` sizes, clicks `"Reload PBR/Каб"` and `[x] АвтоКаб`, and calls `on_world_unloaded()`
- **THEN** `Ctrl+F5` and `"Reload PBR/Каб"` emit `UiAction::DevReloadMaterials` without opening `CbRadio`, bare `F5` still opens `CbRadio`, `[x] АвтоКаб` emits `UiAction::SetDevCabinAutoReload(true)` and resets to `false` on unload, zero hitbox overlap or label clipping occurs, and neither `TRUCK.INI` nor `openkor.ini` is modified.

### Requirement: `openkor.ini` `[PHYSICS]` Collision Patches Persistence and UI Toggle
`openkor-ui` SHALL persist `collision_patches` (`bool`, default `true`) in `openkor.ini` under `[PHYSICS]` (`collision_patches=1|0`, never touching `TRUCK.INI`), support non-persistent CLI shadowing, emit `UiAction::SetOpenKorCollisionPatches(bool)`, and expose a preset-independent `"Физика столкн."` (`"Улучш."` / `"Оригинал"`) toggle row in the Graphics/Settings panel.

#### Scenario: Settings roundtrip preserves `[PHYSICS] collision_patches` and protects CLI shadow
- **WHEN** `openkor.ini` is saved and reloaded via `Vfs`, with or without an active `OpenKorCliShadow::override_collision_patches` override
- **THEN** `[PHYSICS] collision_patches` roundtrips losslessly (`1` or `0`), defaults to `true` when absent, and a CLI override does not clobber the persisted disk value until explicitly changed by the user in UI.

#### Scenario: Graphics/Settings panel toggles collision patches live
- **WHEN** the user toggles the `"Физика столкн."` row in either the Main Menu or in-game Graphics/Settings panel
- **THEN** `OpenKorSettings::collision_patches` flips between `true` (`"Улучш."`) and `false` (`"Оригинал"`), persists to `openkor.ini`, emits `UiAction::SetOpenKorCollisionPatches`, and leaves `GraphicsPreset` unchanged.

### Requirement: Steam Integration Preferences in `openkor.ini`
`crates/openkor-ui` SHALL persist `[STEAM]` user preferences (`enabled=1|0` and `auto_discover=1|0`, both defaulting to `true`) in `OpenKorSettings` via `openkor_formats::ini` and `Vfs` without modifying `TRUCK.INI`, `.pl1`, or adding `serde`/`toml`.

#### Scenario: `[STEAM]` settings default to enabled and round-trip cleanly through `openkor.ini`
- **WHEN** `OpenKorSettings` parses an `openkor.ini` omitting `[STEAM]` vs one specifying `enabled=0` and `auto_discover=0`
- **THEN** missing keys default to `steam_enabled = true` and `steam_auto_discover = true`, explicit values parse case-insensitively (`0`/`1`/`true`/`false`), and `encode_ini()` round-trips deterministically.

### Requirement: Outbound Sync Delta Queue and Silent External Snapshot Merge on `AchievementTracker`
`AchievementTracker` SHALL record pure-Rust `AchievementSyncEvent` deltas (`Unlock`, `AddStat`, `RaiseStat`) drained via `drain_sync_events()`, and provide `merge_external_snapshot(unlocked, stats) -> bool` that silently merges externally unlocked achievements and `max(local, external)` non-negative statistics without pushing HUD toasts or echoing outbound sync events.

#### Scenario: Gameplay mutations emit exact sync deltas while external merges stay silent
- **WHEN** `AchievementTracker` records a delivery unlocking `ACH_DELIVER_FIRST`, drains `AchievementSyncEvent`s, and later merges an external snapshot containing `ACH_SPEED_88MPH` and `stat_deliveries = 47`
- **THEN** the gameplay delivery emits `AddStat(Deliveries, 1)`, `Unlock(DeliverFirst)`, and `AddStat(TotalEarned, profit)`, whereas `merge_external_snapshot` updates local `AchievementStore`, `speed_awarded`, and `diamond_run.awarded`, marks dirty only when changed, enqueues zero HUD toasts, and emits zero outbound sync events.

### Requirement: Modular Immediate-Mode Layout, Resizable Window, and Scrollable Tables in `dev_menu`
`crates/openkor-ui` SHALL organize `dev_menu` around a shared single-source layout system so draw and pointer hit-testing compute identical rects, support bottom-right corner resizing clamped between `620×440` and viewport bounds (clipping footer status text away from the resize grip), and pass canvas size into pointer-targeted mouse-wheel scrolling across all list/table panels.

#### Scenario: Resizing the dev_menu window and scrolling lists keep draw and hit-testing aligned
- **WHEN** the user drags the bottom-right resize grip from default size down to `620×440` and up to viewport limits, then scrolls individual panels (Vehicles, Trailers, Towns, Bookmarks, Light Inspector, Profiler pass table, Scenarios) with the mouse wheel over that panel and clicks items
- **THEN** window dimensions clamp cleanly inside the viewport, footer text never overlaps the resize grip, every interactive widget's click target matches its rendered bounds with zero overlap, and wheel scrolling uses live visible-row counts and advances only the hovered scroll region.

### Requirement: Live Transient Render-Pass A/B Toggles in Tab 5 (`5. Рендер`)
`DevMenuState` SHALL maintain transient `DevRenderOverrides` booleans enabling/bypassing individual modern render features (`ShadowCSM`, `ShadowSpot`, `EnvProbe`, `SideMirrors`, `TopMirror`, `GTAO`, `SSR`, `Bloom`, `FXAA`, `Cab3D`) with a one-click `"Сбросить всё"` action, emitting `UiAction::SetDevRenderOverrides(DevRenderOverrides)` without mutating saved user presets, `openkor.ini`, `dev_menu.ini`, or `TRUCK.INI`, and resetting all bypasses on `on_world_unloaded()`.

#### Scenario: Toggling A/B render pass bypasses emits overrides without altering saved configs
- **WHEN** the user toggles `SSR`, `GTAO`, `ShadowCSM`, and `Cab3D` off on Tab 5 (`5. Рендер`), then clicks `"Сбросить всё"` or unloads the world
- **THEN** each toggle emits `UiAction::SetDevRenderOverrides` with exact bit flags, reset restores all flags to enabled, `on_world_unloaded()` clears overrides, and neither `openkor.ini`, `dev_menu.ini`, nor `TRUCK.INI` is modified.

### Requirement: Dedicated Profiler Tab (`6. Профайлер`) and Multi-Mode Detachable Profiler HUD Overlay
`DevMenuState` SHALL provide Tab 6 (`6. Профайлер`) with a frametime graph, rolling stats, CPU/GPU bottleneck badge (using `swap_acquire_ms` when available), phase breakdown (including `Acq` swapchain acquire wait), GPU timeline, scrollable pass table, VRAM/resource stats, and `Freeze`/`Сброс`/`Экспорт Trace` controls, plus a persistent `ProfilerHudMode` (`Off`, `Compact`, `Graph`, `Detailed`) persisted in `dev_menu.ini` (migrating legacy `mini_hud=1` regardless of key order).

#### Scenario: Profiler tab controls and detachable HUD overlay modes function independently of open F11 window
- **WHEN** the user cycles `ProfilerHudMode` through `Off -> Compact -> Graph -> Detailed -> Off`, closes `F11` (both in-game and on front-end/loading screens), saves/reloads `dev_menu.ini` (including `profiler_hud=2` followed by `mini_hud=1`, and legacy `mini_hud=1` with no `profiler_hud`), and on Tab 6 inspects `swap_acquire_ms` / bottleneck classification and activates `Freeze`, `Сброс`, and `Экспорт Trace`
- **THEN** closing `F11` keeps the chosen HUD overlay rendering cleanly across gameplay and front-end screens (`Compact` = metrics bar, `Graph` = metrics + live frametime sparkline, `Detailed` = metrics + sparkline + CPU/GPU top passes), Tab 6 displays `Acq` inside the phase breakdown and classifies `VSync / Cap` accurately from `swap_acquire_ms`, `profiler_hud` takes precedence over `mini_hud` regardless of INI line order while legacy `mini_hud=1` migrates to `Compact`, and Tab 6 emits `UiAction::SetDevProfilerFrozen(bool)`, `UiAction::DevResetProfilerStats`, and `UiAction::DevExportProfileTrace`.

### Requirement: Tab 5 Multi-Select Render Debug Pills, Freeze Controls, and Enriched Light Inspector
`dev_menu` Tab `5. Рендер` SHALL support toggling up to `4` simultaneous `RenderDebugView` modes (including `Пересвет`) via a transient `u32` mask plus `Только SSR`, `Замор. CSM`, `Замор. Probe`, `3D-боксы` (persisted in `dev_menu.ini` `[DEBUG]`), and `3D-каскады` (transient) without overlap at `620×440`, display a `ClusterLightStats` summary above the Light Inspector, enrich rows with origin/fate/distance/hits, and support clickable row selection.

#### Scenario: Multi-select debug pills, freeze toggles, `world_boxes` persistence, and clickable light selection work at 620x440
- **WHEN** the user toggles two debug view pills (`Нормали`, `Пересвет`), clicks `Только SSR` / `Замор. CSM` / `Замор. Probe`, toggles `3D-боксы` / `3D-каскады`, and clicks a light row on Tab `5. Рендер` at `620×440`
- **THEN** all Tab 5 controls are non-overlapping inside the content rect, `DevMenuState` emits `UiAction::SetRenderDebugMask` (capped at `4` views) and `UiAction::SetDevRenderOverrides`, `world_boxes` round-trips cleanly in `dev_menu.ini` `[DEBUG]` while transient overrides reset on `Сбросить всё` and world unload, and the clicked light row is selected.

### Requirement: Persistent Tile-Legend, Vehicle Box Labels, and Projected 3D Wireframe Overlays
`DevMenuState::draw_persistent_overlays` SHALL draw per-tile title/color-legend badges and 1 px tile dividers whenever `render_debug_mask != 0`, render `HudSnapshot::dev_box_labels` when `world_boxes` is enabled (independently of `world_traffic`), and draw projected 3D wireframe lines from `HudSnapshot::dev_world_lines` via `UiDrawList::line` even while the `F11` window is closed.

#### Scenario: Persistent overlays render tile legends, box labels, and 3D wireframe lines cleanly
- **WHEN** `render_debug_mask` selects `1`, `2`, or `4` debug views, `world_boxes` is enabled with `world_traffic` disabled, and `HudSnapshot::dev_world_lines` + `dev_box_labels` are populated
- **THEN** `draw_persistent_overlays` emits dark-backed tile labels matching the exact `1`/`2×1`/`2×2` screen layout, tile divider lines, vehicle offset labels, and all `UiDrawList::line` segments without clipping errors or requiring `dev_menu.open`.

### Requirement: Dynamic CB Radio Vehicle Order Catalog Beyond 27 Retail Models and 4 Colors
`CbVehicleOrderSnapshot` and `EconomyDialog` SHALL support dynamic orderable vehicle counts (`total_models >= 27`) and per-vehicle color counts (`total_colors >= 1`), introduce `UiPackId::VfsPng` with constructor `UiImageRef::vfs_png(path)`, and render an optional VFS PNG thumbnail (`preview_vfs_path`) aspect-fitted inside the CB Radio truck-order preview rectangle, falling back cleanly to the retail `.msk` sprite when absent or unreadable.

#### Scenario: CB Radio order dialog cycles past 27 models, steps dynamic colors, and fits VFS PNG previews
- **WHEN** `CbVehicleOrderSnapshot` reports `total_models = 29`, `total_colors = 3`, `model_idx = 27`, and `preview_vfs_path = Some("vehicles/kamaz_custom/preview.png")`
- **THEN** model arrows wrap modulo `29`, color arrows wrap modulo `3`, the preview renders aspect-fitted inside the card bounds via `UiPackId::VfsPng` (or falls back to `mask_name` on missing/corrupt PNG), and retail 27-model / 4-color behavior stays identical with no buyable mods

### Requirement: Pure-Rust 31-Achievement Tracker and VFS INI Persistence
`crates/openkor-ui` SHALL implement a deterministic `#![forbid(unsafe_code)]` achievement engine (`AchievementId`, `AchievementStatId`, `AchievementStore`, `AchievementTracker`) covering all 31 achievements and 4 cumulative statistics matching Steamworks App ID `4487840`, persisting `[STATS]` and `[UNLOCKED]` to `achievements.ini` via `openkor_formats::ini` and `Vfs::write_atomic` without touching `TRUCK.INI` or `.pl1`.

#### Scenario: All 12 stat-threshold and 19 event achievements evaluate and persist deterministically
- **WHEN** `AchievementTracker` processes cargo loads, deliveries (including `ACH_BIG_PROFIT_5K >= 10_000`, `ACH_BIG_PROFIT_10K >= 25_000`, and ignoring `earnings < 1.0`), trip faults/clean runs, sole `PENTIUM_III` loss, cash peaks, empty Almazny mountain runs, `>= 142 km/h` (and `<= 100 m/s`) speeds, player tanker explosions, STO used-car service, Peterbilt/Gazelle1C purchases, singleplayer race wins, ZIL career victory, and Mafia bribes
- **THEN** exact matching achievements unlock once, cumulative stats increment monotonically, and `AchievementStore` round-trips cleanly through `achievements.ini` via `Vfs` while falling back safely on missing or corrupt files.

#### Scenario: Replay playback and cheated sessions suppress unlocks and stat mutations
- **WHEN** `AchievementTracker` is marked suppressed for replay playback or cheat activation in the active session
- **THEN** gameplay signals neither unlock achievements nor increment persisted statistics until a clean non-cheated session starts or restarts.

### Requirement: Locale Auto-Detection, HUD Toast Setting, and Animated Toast Overlay
`crates/openkor-ui` SHALL expose `MessTable::is_russian(&self) -> bool`, persist `[HUD] achievement_toasts=1|0` (default `true`) in `openkor.ini`, manage a FIFO toast queue stepped by frame `dt`, pass the active toast view through `HudSnapshot::active_achievement_toast`, and render localized Russian/English animated toast cards on `LogicalCanvas::FullViewport` via `UiDrawList` (`SolidRect` + `UiFontId::Mono8x16`) on non-front-end screens.

#### Scenario: Multiple simultaneous unlocks queue sequentially and localize by `MessTable`
- **WHEN** three achievements unlock on the same delivery with a Russian vs English `MessTable`, `tick_toasts` advances across slide-in, hold, and fade-out durations, and `UiController::build_draw_list` runs on `InGame`, `EndGame`, or `MainMenu` (`800×600`)
- **THEN** toasts display one at a time in unlock order with Cyrillic Russian or English titles on `FullViewport` (`InGame` and `EndGame`), leave the `800×600` front-end canvas untouched, and suppress rendering when `achievement_toasts` is disabled or Photo Mode is active.
