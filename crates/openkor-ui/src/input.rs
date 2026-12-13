//! Unified multi-modal input events, virtual Android touch driving controls,
//! and typed [`UiAction`] intents emitted by `openkor-ui`.

use std::collections::BTreeMap;

use crate::draw_list::UiRect;
use crate::hud::TopHudConfig;

/// Logical UI key decoupled from `winit`/Win32 types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UiKey {
    Up,
    Down,
    Left,
    Right,
    Enter,
    Escape,
    Tab,
    Backspace,
    Delete,
    Space,
    PageUp,
    PageDown,
    Home,
    End,
    F1,
    F2,
    F3,
    F4,
    F5,
    F6,
    F7,
    F8,
    F9,
    F10,
    F11,
    Grave,
    NumAdd,
    NumSub,
    Char(char),
    /// Any other physical key represented by its Win32 `VK_*` code (`1..=255`),
    /// used by the retail Controls click-to-rebind screen (`103`).
    Other,
}

/// Pointer / mouse button.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UiMouseButton {
    Left,
    Right,
    Middle,
}

/// Gamepad UI navigation event (translated from `gilrs` D-pad / buttons).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GamepadNav {
    Up,
    Down,
    Left,
    Right,
    Confirm,
    Cancel,
    Menu,
    PrevTab,
    NextTab,
}

/// Multi-touch pointer lifecycle phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TouchPhase {
    Started,
    Moved,
    Ended,
    Cancelled,
}

/// Platform-agnostic UI input event.
#[derive(Debug, Clone, PartialEq)]
pub enum UiInputEvent {
    Key {
        key: UiKey,
        /// Win32 virtual key code (`0` if synthetic/unmapped, `1..=255` for real keys).
        vk: u8,
        pressed: bool,
        shift: bool,
    },
    TextInput(String),
    PointerMove {
        /// Physical pixel X in `[0, viewport_w)`.
        x: f32,
        /// Physical pixel Y in `[0, viewport_h)`.
        y: f32,
    },
    PointerButton {
        button: UiMouseButton,
        pressed: bool,
        x: f32,
        y: f32,
    },
    Wheel {
        delta_y: f32,
    },
    Gamepad(GamepadNav),
    /// Raw gamepad button press (`0..16`) used to rebind controller actions in `Controls`.
    GamepadButton(u8),
    Touch {
        id: u64,
        phase: TouchPhase,
        x: f32,
        y: f32,
    },
}

/// Retail SinglePlayer New Game options (`s\backSingNew.txr`, `TRUCK.INI` `[EFFECTS]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SinglePlayerStartOptions {
    /// `true` = Arcade (`111`, `arcad=1`), `false` = Simulator (`112`, `arcad=0`, retail default).
    pub arcade: bool,
    /// `true` = Start in Car (`273`, `cartruck=1`), `false` = Truck (`274`, `cartruck=0`, retail default).
    pub start_car: bool,
    /// Traffic density slider `0..=100` (`113`, `trafs`, retail default `50`).
    pub traffic: i16,
    /// Day length slider `0..=100` (`114`, `days`, retail default `50`).
    pub day_length: i16,
    /// Weather frequency slider `0..=100` (`115`, `weats`, retail default `60`).
    pub weather: i16,
}

impl Default for SinglePlayerStartOptions {
    fn default() -> Self {
        Self {
            arcade: false,
            start_car: false,
            traffic: 50,
            day_length: 50,
            weather: 60,
        }
    }
}

/// Retail Multiplayer Host/Client setup options (`TRUCK.INI [EFFECTS] trafm/daym/weatm`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiplayerStartOptions {
    /// Arcade (`true`, `h\arcad`) vs Simulation (`false`, `h\simul`).
    pub arcade: bool,
    /// Race type (`0` = Ring/Circuit, `1` = Trial, `2` = Truckball).
    pub race_type: u8,
    /// Traffic density slider `0..=100` (`trafm`, retail default `50`).
    pub traffic: i16,
    /// Day length slider `0..=100` (`daym`, retail default `50`).
    pub day_length: i16,
    /// Weather frequency slider `0..=100` (`weatm`, retail default `60`).
    pub weather: i16,
    /// Selected tractor index (`0..11`).
    pub selected_vehicle: usize,
    /// Selected color index (`0..4`).
    pub selected_color: usize,
    /// `false` = LAN discovery (`0`), `true` = direct IP address (`1`).
    pub use_ip_address: bool,
    /// Last entered server `IP[:port]` (max 62 chars).
    pub ip_address: String,
}

impl Default for MultiplayerStartOptions {
    fn default() -> Self {
        Self {
            arcade: false,
            race_type: 0,
            traffic: 50,
            day_length: 50,
            weather: 60,
            selected_vehicle: 0,
            selected_color: 0,
            use_ip_address: false,
            ip_address: String::new(),
        }
    }
}

/// User-configurable UI, audio, graphics, wheel, and rendering preferences
/// (`TRUCK.INI` `[EFFECTS]` + ESC Sound/Controls sliders).
#[derive(Debug, Clone, PartialEq)]
pub struct UiOptions {
    pub master_volume: f32,
    pub music_enabled: bool,
    pub music_shuffle: bool,
    pub muted: bool,
    pub show_mirror: bool,
    pub show_hud: bool,
    pub auto_gearbox: bool,
    pub show_touch_controls: bool,
    pub wireframe: bool,
    /// Retail ESC Sound sliders (`0..=100`): `sfxvol`, `midivol`, `engvol`, `skivol`.
    pub sfx_vol: i16,
    pub music_vol: i16,
    pub engine_vol: i16,
    pub skid_vol: i16,
    /// Retail ESC Controls sliders (`0..=100`): `sens`, `power`, `force`.
    pub steer_sens: i16,
    pub steer_center: i16,
    pub ffb_force: i16,
    /// Gamepad/wheel analog axis deadzone percent (`0..=40`) and split-pedal toggle.
    pub deadzone_pct: i16,
    pub split_pedals: bool,
    /// Retail Graphics Options (`g\backGrafOpt.txr`): `video` (`16/32/48/64`), `grf`, `dtl`.
    pub gfx_res_flag: u32,
    pub gfx_quality: i16,
    pub gfx_detail: i16,
    pub fullscreen: bool,
    /// Retail Cab FOV `xpyramid` (`TRUCK.INI [EFFECTS] xpyramid`, clamped `1.2..=2.0`).
    pub cab_xpyramid: f32,
    /// Retail SinglePlayer options (`s\backSingNew.txr`).
    pub sp: SinglePlayerStartOptions,
    /// Retail Multiplayer setup & host options (`n\backMult.txr`, `h\backHost.txr`).
    pub mp: MultiplayerStartOptions,
    /// Active driver profile avatar indices (`d\logo1..8.msk` `0..7`, `d\photo01..51.msk` `0..50`).
    pub driver_logo: i32,
    pub driver_photo: i32,
    /// Front-end `Records` replay recording toggle & film name (`r\backRcrdRec.txr`).
    pub record_replay_enabled: bool,
    pub record_replay_name: String,
    /// Top HUD spacer & scale preferences (`dev_menu.ini` `[DEBUG]`, not written to `TRUCK.INI`).
    pub top_hud: TopHudConfig,
}

impl Default for UiOptions {
    fn default() -> Self {
        Self {
            master_volume: 1.0,
            music_enabled: true,
            music_shuffle: false,
            muted: false,
            show_mirror: true,
            show_hud: true,
            auto_gearbox: true,
            show_touch_controls: cfg!(target_os = "android"),
            wireframe: false,
            sfx_vol: 100,
            music_vol: 80,
            engine_vol: 100,
            skid_vol: 100,
            steer_sens: 50,
            steer_center: 50,
            ffb_force: 50,
            deadzone_pct: 12,
            split_pedals: false,
            gfx_res_flag: 32, // 800x600 default
            gfx_quality: 100,
            gfx_detail: 100,
            fullscreen: false,
            cab_xpyramid: 2.0,
            sp: SinglePlayerStartOptions::default(),
            mp: MultiplayerStartOptions::default(),
            driver_logo: 5,
            driver_photo: 0,
            record_replay_enabled: false,
            record_replay_name: String::new(),
            top_hud: TopHudConfig::default(),
        }
    }
}

/// Continuous virtual driving state produced by Android / touchscreen HUD controls.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TouchDriveState {
    pub active: bool,
    /// Normalized steering in `[-1.0, 1.0]` (`-1` left, `+1` right).
    pub steer: f32,
    /// Normalized throttle in `[0.0, 1.0]`.
    pub gas: f32,
    /// Normalized brake/reverse in `[0.0, 1.0]`.
    pub brake: f32,
    /// Retail `Ctrl` boost modifier (`true` = 100% full throttle / hard brake / fast steer).
    pub boost: bool,
    pub horn: bool,
}

/// Front-end movie playback modes triggered from [`UiAction::PlayMovie`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiMovieMode {
    Intro,
    Demo,
    NewGame,
}

/// Retail VTR replay control panel commands (`MenuRecordHud`, `m16\vtrpanel.msk`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayCommand {
    /// Exit replay back to Main Menu (`vtroff`).
    Off,
    /// Restart replay from frame 0 (`vtrres`).
    Restart,
    /// Step backward 1 frame (`vtrfbc`).
    StepBack,
    /// Half-speed inspection (`vtrbck`).
    SlowReverse,
    /// Pause playback (`vtrstp`).
    Stop,
    /// Normal 1x playback (`vtrfrw`).
    Play,
    /// Step forward 1 frame (`vtrffr`).
    StepForward,
    /// Decrease playback speed (`vtrjsl`).
    Slower,
    /// Increase playback speed (`vtrjsr`).
    Faster,
}

/// Typed command intents emitted by [`crate::UiController`] for `openkor-app` / `NativeWorldHost`
/// to execute during the update step (never during `render`).
#[derive(Debug, Clone, PartialEq)]
pub enum UiAction {
    /// Start a new singleplayer game with the given UTF-8 driver name and retail options.
    StartNewGame {
        driver_name: String,
        options: SinglePlayerStartOptions,
    },
    /// Load a named save entry from a `.pl1` profile.
    LoadSave {
        profile_path: String,
        save_name: String,
    },
    /// Restart the active singleplayer game (ESC `168`).
    RestartGame,
    /// Write a named save entry into a `.pl1` profile (with downsampled `72×54` thumbnail in live mode).
    SaveGame {
        profile_path: String,
        save_name: String,
        /// Post-save route (`0` = resume game, `1` = return to MainMenu, `2` = quit app).
        after_save: u8,
    },
    /// Delete a named save entry from a `.pl1` profile.
    DeleteSave {
        profile_path: String,
        save_name: String,
    },
    /// Persist or switch active driver profile (`<driver>.pl1` + `Pl1Avatar8` + `TRUCK.INI`).
    SaveDriverProfile {
        driver_name: String,
        logo_idx: i32,
        photo_idx: i32,
    },
    /// Delete a `.pl1` driver profile file via `Vfs`.
    DeleteDriverProfile { profile_path: String },
    /// Apply and persist keyboard control bindings (`$dev_000` `KeyBindings376`).
    SaveKeyBindings {
        profile_path: String,
        keys: [u8; 47],
        alt_keys: [u8; 47],
    },
    /// Apply and persist gamepad/wheel button bindings (`$dev_001` `KeyBindings376`).
    SaveGamepadBindings {
        profile_path: String,
        device_name: String,
        button_keys: [i16; 47],
    },
    /// Delete a replay recording (`<name>.tr` + `<name>.mvp`) via `Vfs`.
    DeleteReplay { replay_name: String },
    /// Start live playback of a recorded `.tr` replay (`Records -> Play`, `id == 145`).
    PlayReplay { replay_name: String },
    /// Toggle live `.tr` replay recording for the next driving session (`Records -> Record`, `id == 146`).
    SetRecordReplay { enabled: bool, film_name: String },
    /// Execute a button command on the live `.tr` replay VTR control panel (`MenuRecordHud`).
    ReplayControl(ReplayCommand),
    /// Launch pure-Rust playback of a retail front-end movie (`KotrDemo.avi`, etc.).
    PlayMovie { filename: String, mode: UiMovieMode },
    /// Return to `MainMenu` and unload the active world.
    ReturnToMainMenu,
    /// Exit the application cleanly.
    QuitApp,
    /// Pause or resume simulation stepping.
    SetPaused(bool),
    /// Apply updated audio/HUD/mirror/gearbox/touch options.
    ApplyOptions(UiOptions),
    /// Toggle camera mode (Cab / Chase).
    ToggleCameraMode,
    /// Toggle headlights.
    ToggleHeadlights,
    /// Toggle trailer hitch.
    ToggleHitch,
    /// Trigger 911 emergency recovery / tow-to-road (retail command `166`; NOT police helicopter).
    Call911Recovery,
    /// Call friendly helpers via CB Radio.
    CallHelpers,
    /// Call mafia assistance via CB Radio.
    CallMafia,
    /// Interact (`Num+`) at a retail Warehouse/Base loading or unloading bay (`BackOrder.txr`).
    InteractWarehouseBay {
        town_sort_key: i32,
        bay: usize,
        unload: bool,
    },
    /// Interact (`Num+` / `T`) with a roadside cargo or trailer present (`BackOrder.txr`).
    InteractPresent { present_id: u32 },
    /// Forfeit/drop active player cargo orders (`Num-`, `AiWorld::drop_orders_forfeit`).
    DropOrdersForfeit,
    /// Buy/swap into a parked truck for sale (`BackSale.txr` + `Num+`).
    BuyParkedVehicle { target_pid: u32 },
    /// Hire a specific nearby freelance driver (`BackJob.txr` + `Num+`).
    HireNearbyDriver { target_pid: u32 },
    /// Park the player cab when opening live-3D Gas Station or Service Station UI.
    EnterStationCabPark,
    /// Restore normal player cab control when leaving Gas Station or Service Station UI.
    LeaveStationCabRestore,
    /// Start animated Filling Station fuel pump (plays `refuelSound`).
    GasStationStartPump,
    /// Complete Filling Station pump transaction (`initial_liters` + `pumped_liters`).
    GasStationFinishPump {
        initial_liters: f32,
        pumped_liters: f32,
    },
    /// Apply selected Service Station upgrades (`0..19`) and repairs (`0..7`).
    ServiceApplyTransaction {
        upgrades: [bool; 19],
        repairs: [bool; 7],
        all_repairs: bool,
    },
    /// Fire a hired driver from F4 Company / Exchange (`BackMy.txr`, command `186`).
    FireHiredDriver { target_pid: u32 },
    /// Swap trucks with a hired driver from F4 Company / Exchange (`BackMy.txr`, command `185`).
    SwapVehicleWithDriver { target_pid: u32 },
    /// Request a fresh 100 m CB Radio scan (`F5`) before opening `CbRadio`.
    RequestCbRadioScan,
    /// Request a live `prepare_vehicle_order` preview for the CB Radio `BackF5tru.msk` picker.
    RequestCbVehicleOrderPreview {
        target_pid: u32,
        model_idx: usize,
        color_idx: usize,
        /// Browse direction (`+1` forward, `-1` backward) when skipping unavailable models (`rc == 1`).
        step_dir: i8,
    },
    /// Execute a CB Radio bribe/protection/tip/hire offer (`AiWorld::offer_bribe`).
    ExecuteCbOffer { target_pid: u32, offer_mask: u32 },
    /// Execute CB Radio roadside repair (`Shell_PayRepair(Player_LoadFactor(500.0), 10)`).
    ExecuteCbRoadsideRepair,
    /// Order a custom truck via CB Radio (`AiWorld::order_vehicle`).
    ExecuteCbOrderVehicle {
        target_pid: u32,
        model_idx: usize,
        color_idx: usize,
    },
    /// Play a named retail `.res` voice/SFX alias (e.g. CB Radio `"police1_mSound"`).
    PlayNamedSfx { alias: String, gain: f32 },
    /// Continue playing after Player Victory (`BackWin.txr`, command `172`).
    ContinueAfterWin,
    /// Start hosting a multiplayer lobby (`MenuHost::kBtnNext`, persists `trafm`/`daym`/`weatm`).
    MpStartHost { options: MultiplayerStartOptions },
    /// Begin joining a multiplayer host (`MenuMultiplayer::kBtnJoin` or `MenuPopupB::kBtnOk`).
    MpStartJoin {
        use_ip_address: bool,
        address: String,
        selected_vehicle: usize,
        selected_color: usize,
    },
    /// Host confirms start from `HostLobby` (`p\1ok`) -> broadcasts `950` and loads MP world.
    MpLaunchGame,
    /// Client chooses `Wait` (`p\3wait`) in `WaitOrCancel` popup -> restarts 10 s connect timer.
    MpRetryJoin,
    /// Abort active lobby/connection popup and return to `MainMenu`.
    MpCancelLobby,
    /// Host clicks `start` (`162`) in `BackConnect.txr` -> triggers start-light countdown.
    MpStartRace,
    /// Host triggers multiplayer race restart (`EscMenu::Restart` -> broadcasts `954`).
    MpRestartRace,
    /// Exit active multiplayer match to `MainMenu` (host broadcasts `952(4)`).
    MpReturnToMainMenu,
    /// Repair player vehicle (used by `dev_menu` when `free == true`).
    ServiceRepair { free: bool },
    /// Refuel player vehicle (used by `dev_menu` when `free == true`).
    ServiceRefuel { free: bool },
    /// Hire the first available free driver (`dev_menu` helper).
    HireDriver,
    /// Teleport player truck to a town's approach pose (`dev_menu`).
    TeleportTown { town_index: usize },
    /// Set time-of-day hour in `[0.0, 24.0)` (`dev_menu`).
    SetTimeOfDay { hour: f64 },
    /// Toggle diagnostic Free Cam (`dev_menu` / `Ctrl+Shift+F2`).
    ToggleFreeCam,
    /// Grant money cheat (`dev_menu`).
    GrantMoneyCheat { amount: i32 },
    /// Clear active police pursuit / law flags (`dev_menu`).
    ClearPoliceLaw,
    /// Next music track.
    NextMusicTrack,
    /// Toggle `dev_menu` simulation pause (`|| Пауза сим.`).
    DevToggleSimPause(bool),
    /// Advance paused simulation by exactly 1 fixed frame (`+1 кадр`).
    DevStepSimOneFrame,
    /// Replace player vehicle in-place from `dev_menu` Tab 1.
    DevSpawnVehicle { veh_idx: usize, skin_slot: usize },
    /// Hitch semitrailer to tractor from `dev_menu` Tab 1.
    DevAttachTrailer { tr_idx: usize, skin_slot: usize },
    /// Detach current semitrailer from `dev_menu` Tab 1.
    DevDetachTrailer,
    /// Install all 18 STO upgrades from `dev_menu` Tab 2.
    DevInstallAllUpgrades,
    /// Place truck back on road from `dev_menu` Tab 2.
    DevPlaceOnRoad,
    /// Grant hiring licences from `dev_menu` Tab 2.
    DevGrantLicenses { count: i32 },
    /// Set exact player cash balance from `dev_menu` Tab 2.
    DevSetMoney { amount: i32 },
    /// Sync continuous background `dev_menu` flags (God Mode, Inf Fuel, Ignore Police, Map Reveal, Time/Weather Freeze).
    DevSetBackgroundFlags {
        god_mode: bool,
        inf_fuel: bool,
        ignore_police: bool,
        reveal_map: bool,
        freeze_time: bool,
        locked_hour: f64,
        freeze_weather: bool,
        locked_weather: f32,
    },
    /// Spawn road hazards (`kind = 1` mines, `2` spikes) +25 m ahead (`dev_menu` Tab 2).
    DevSpawnHazard { kind: i32, count: usize },
    /// Scale day-length speed multiplier (`x0.5..x60`, `dev_menu` Tab 3).
    DevSetTimeSpeed { mult: f32 },
    /// Set weather intensity `[0..1]` and optional zone (`-1` keeps zone, `dev_menu` Tab 3).
    DevSetWeatherIntensity { level: f32, zone: i32 },
    /// Force uniform `WEATHER1..8` zone palette (`0..8`, `dev_menu` Tab 3).
    DevSetWeatherZone { zone: i32 },
    /// Set Free Cam fly speed in `[5..400]` m/s (`dev_menu` Tab 4).
    DevSetFreeCamSpeed { speed: f32 },
    /// Teleport player truck to current Free Cam position (`dev_menu` Tab 4).
    DevTeleportToFreeCam,
    /// Teleport player truck to world XYZ (`dev_menu` Tab 4).
    DevTeleportXyz { x: f32, y: f32, z: f32 },
    /// Clear/reset nearby AI traffic (`dev_menu` Tab 5).
    DevClearNearbyTraffic,
    /// Update swapchain VSync, FPS cap (`0` = uncapped), and render interpolation (`dev_menu` Tab 5).
    SetPresentationPacing {
        vsync: bool,
        max_fps: u32,
        render_interpolation: bool,
    },
    /// Update scene multisample anti-aliasing (`1`, `2`, or `4`, `dev_menu` Tab 5).
    SetMsaaSamples(u32),
    /// Run a `.scn` scenario file inside the live session (`dev_menu` Tab 6).
    DevRunScenarioFile { path: String },
    /// Stop any running live `.scn` scenario (`dev_menu` Tab 6).
    DevStopScenario,
    /// Updated virtual touchscreen driving input.
    TouchDrive(TouchDriveState),
}

/// Active touch pointer record for deterministic multi-touch tracking (`BTreeMap`).
#[derive(Debug, Clone, Copy, PartialEq)]
struct ActiveTouch {
    x: f32,
    y: f32,
}

/// Multi-touch virtual driving controls (left steer pad, right gas/brake pedals, top-right quick buttons).
#[derive(Debug, Clone, Default)]
pub struct VirtualTouchControls {
    touches: BTreeMap<u64, ActiveTouch>,
}

/// Viewport-proportional scale factor for touchscreen controls (`1.0` at 600p, `1.8` at 1080p).
#[must_use]
pub fn touch_ui_scale(viewport_h: f32) -> f32 {
    (viewport_h.max(1.0) / 600.0).clamp(1.0, 2.2)
}

/// Computes shared screen-space rectangles `(steer_rect, brake_rect, gas_rect)` used by both
/// `draw_touch_overlay` and [`VirtualTouchControls::compute_drive_state`].
#[must_use]
pub fn touch_control_rects(viewport_w: f32, viewport_h: f32) -> (UiRect, UiRect, UiRect) {
    let vw = viewport_w.max(1.0);
    let vh = viewport_h.max(1.0);
    let s = touch_ui_scale(vh);
    let margin = 16.0 * s;
    let bottom_margin = 20.0 * s;
    let steer_w = (vw * 0.28).max(160.0 * s).min(vw * 0.45);
    let steer_h = 88.0 * s;
    let steer_rect = UiRect::new(margin, vh - steer_h - bottom_margin, steer_w, steer_h);
    let pedal_w = 78.0 * s;
    let pedal_h = 96.0 * s;
    let pedal_gap = 14.0 * s;
    let gas_rect = UiRect::new(
        vw - pedal_w - margin,
        vh - pedal_h - bottom_margin,
        pedal_w,
        pedal_h,
    );
    let brk_rect = UiRect::new(
        gas_rect.x - pedal_w - pedal_gap,
        gas_rect.y,
        pedal_w,
        pedal_h,
    );
    (steer_rect, brk_rect, gas_rect)
}

/// Computes shared screen-space rectangles `(brake_boost_rect, gas_boost_rect)` sitting directly
/// above `BRK` and `GAS` for one-thumb `Ctrl`-boosted braking (`BRK+`) and 100% throttle (`GAS+`).
#[must_use]
pub fn touch_boost_rects(viewport_w: f32, viewport_h: f32) -> (UiRect, UiRect) {
    let (_, brk_rect, gas_rect) = touch_control_rects(viewport_w, viewport_h);
    let s = touch_ui_scale(viewport_h);
    let boost_h = 52.0 * s;
    let gap = 8.0 * s;
    let y = brk_rect.y - boost_h - gap;
    (
        UiRect::new(brk_rect.x, y, brk_rect.w, boost_h),
        UiRect::new(gas_rect.x, y, gas_rect.w, boost_h),
    )
}

impl VirtualTouchControls {
    /// Updates touch state for an in-game touch event and returns the new [`TouchDriveState`]
    /// plus any edge-triggered [`TouchQuickButton`].
    pub fn handle_touch(
        &mut self,
        id: u64,
        phase: TouchPhase,
        x: f32,
        y: f32,
        viewport_w: f32,
        viewport_h: f32,
    ) -> (TouchDriveState, Option<TouchQuickButton>) {
        let mut quick = None;
        match phase {
            TouchPhase::Started => {
                if let Some(btn) = hit_test_quick_button(x, y, viewport_w, viewport_h) {
                    quick = Some(btn);
                } else {
                    self.touches.insert(id, ActiveTouch { x, y });
                }
            }
            TouchPhase::Moved => {
                if let Some(t) = self.touches.get_mut(&id) {
                    t.x = x;
                    t.y = y;
                }
            }
            TouchPhase::Ended | TouchPhase::Cancelled => {
                self.touches.remove(&id);
            }
        }
        (self.compute_drive_state(viewport_w, viewport_h), quick)
    }

    /// Clears all active touches (e.g. when entering a modal menu or on Android `Suspended`).
    pub fn clear(&mut self) {
        self.touches.clear();
    }

    #[must_use]
    pub fn compute_drive_state(&self, viewport_w: f32, viewport_h: f32) -> TouchDriveState {
        if self.touches.is_empty() || viewport_w <= 1.0 || viewport_h <= 1.0 {
            return TouchDriveState::default();
        }
        let mut state = TouchDriveState {
            active: true,
            ..TouchDriveState::default()
        };
        let (steer_rect, brk_rect, gas_rect) = touch_control_rects(viewport_w, viewport_h);
        let (brk_boost_rect, gas_boost_rect) = touch_boost_rects(viewport_w, viewport_h);
        let steer_center_x = steer_rect.x + steer_rect.w * 0.5;
        let mut steer_left = false;
        let mut steer_right = false;

        for t in self.touches.values() {
            if steer_rect.contains(t.x, t.y) {
                if t.x < steer_center_x {
                    steer_left = true;
                } else {
                    steer_right = true;
                }
            } else if gas_boost_rect.contains(t.x, t.y) {
                state.gas = 1.0;
                state.boost = true;
            } else if brk_boost_rect.contains(t.x, t.y) {
                state.brake = 1.0;
                state.boost = true;
            } else if brk_rect.contains(t.x, t.y) {
                state.brake = 1.0;
            } else if gas_rect.contains(t.x, t.y) {
                state.gas = 1.0;
            }
        }
        state.steer = match (steer_left, steer_right) {
            (true, false) => -1.0,
            (false, true) => 1.0,
            _ => 0.0,
        };
        state
    }
}

/// Edge-triggered quick buttons on the Android touch HUD overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TouchQuickButton {
    Pause,
    Map,
    CompanyF4,
    Radio,
    Camera,
    Interact,
}

/// Shared layout for the top-right Android touch quick buttons below the top dashboard bar.
#[must_use]
pub fn touch_quick_button_rects(
    viewport_w: f32,
    viewport_h: f32,
) -> [(TouchQuickButton, &'static str, UiRect); 6] {
    let vw = viewport_w.max(1.0);
    let vh = viewport_h.max(1.0);
    let s = touch_ui_scale(vh);
    let bar_h = 50.0 * (vh / 900.0).max(1.0);
    let qb_y = bar_h + 10.0 * s;
    let qb_w = 56.0 * s;
    let qb_h = 38.0 * s;
    let gap = 8.0 * s;
    let right_margin = 10.0 * s;
    let specs = [
        (TouchQuickButton::Interact, "+"),
        (TouchQuickButton::Camera, "CAM"),
        (TouchQuickButton::Radio, "CB"),
        (TouchQuickButton::CompanyF4, "F4"),
        (TouchQuickButton::Map, "MAP"),
        (TouchQuickButton::Pause, "||"),
    ];
    let mut out = [(TouchQuickButton::Pause, "", UiRect::new(0.0, 0.0, 0.0, 0.0)); 6];
    let n = specs.len();
    for (i, (btn, label)) in specs.into_iter().enumerate() {
        let x = vw - (n - i) as f32 * (qb_w + gap) - right_margin;
        out[i] = (btn, label, UiRect::new(x, qb_y, qb_w, qb_h));
    }
    out
}

pub(crate) fn hit_test_quick_button(
    x: f32,
    y: f32,
    viewport_w: f32,
    viewport_h: f32,
) -> Option<TouchQuickButton> {
    if viewport_w <= 1.0 || viewport_h <= 1.0 {
        return None;
    }
    for (btn, _, rect) in touch_quick_button_rects(viewport_w, viewport_h) {
        if rect.contains(x, y) {
            return Some(btn);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtual_touch_controls_steer_and_pedals() {
        let mut touch = VirtualTouchControls::default();
        let (steer_r, brk_r, gas_r) = touch_control_rects(1280.0, 720.0);

        // Left steer pad: far left -> steer < -0.8
        let (st, qb) = touch.handle_touch(
            1,
            TouchPhase::Started,
            steer_r.x + 10.0,
            steer_r.y + steer_r.h * 0.5,
            1280.0,
            720.0,
        );
        assert!(qb.is_none());
        assert!(st.active);
        assert!(st.steer < -0.8);
        assert_eq!(st.gas, 0.0);
        assert_eq!(st.brake, 0.0);

        // Brake pedal center must set brake=1.0 and gas=0.0
        let (st_brk, _) = touch.handle_touch(
            2,
            TouchPhase::Started,
            brk_r.x + brk_r.w * 0.5,
            brk_r.y + brk_r.h * 0.5,
            1280.0,
            720.0,
        );
        assert_eq!(st_brk.brake, 1.0);
        assert_eq!(st_brk.gas, 0.0);
        touch.handle_touch(2, TouchPhase::Ended, 0.0, 0.0, 1280.0, 720.0);

        // Gas pedal center simultaneous with steer (normal 85% gas, boost=false)
        let (st2, _) = touch.handle_touch(
            3,
            TouchPhase::Started,
            gas_r.x + gas_r.w * 0.5,
            gas_r.y + gas_r.h * 0.5,
            1280.0,
            720.0,
        );
        assert_eq!(st2.steer, -1.0);
        assert_eq!(st2.gas, 1.0);
        assert_eq!(st2.brake, 0.0);
        assert!(!st2.boost);

        // Slide finger up onto GAS+ -> 100% boosted gas (boost=true)
        let (brk_boost_r, gas_boost_r) = touch_boost_rects(1280.0, 720.0);
        let (st_boost, _) = touch.handle_touch(
            3,
            TouchPhase::Moved,
            gas_boost_r.x + gas_boost_r.w * 0.5,
            gas_boost_r.y + gas_boost_r.h * 0.5,
            1280.0,
            720.0,
        );
        assert_eq!(st_boost.gas, 1.0);
        assert!(st_boost.boost);

        // Release both
        touch.handle_touch(1, TouchPhase::Ended, 0.0, 0.0, 1280.0, 720.0);
        let (st3, _) = touch.handle_touch(3, TouchPhase::Ended, 0.0, 0.0, 1280.0, 720.0);
        assert!(!st3.active);
        assert_eq!(st3.gas, 0.0);
        assert_eq!(st3.steer, 0.0);
        assert!(!st3.boost);

        // BRK+ triggers hard brake with boost=true
        let (st_brk_boost, _) = touch.handle_touch(
            4,
            TouchPhase::Started,
            brk_boost_r.x + brk_boost_r.w * 0.5,
            brk_boost_r.y + brk_boost_r.h * 0.5,
            1280.0,
            720.0,
        );
        assert_eq!(st_brk_boost.brake, 1.0);
        assert_eq!(st_brk_boost.gas, 0.0);
        assert!(st_brk_boost.boost);
    }

    #[test]
    fn virtual_touch_quick_button_hit_test() {
        let mut touch = VirtualTouchControls::default();
        for (expected, _, r) in touch_quick_button_rects(1280.0, 720.0) {
            assert!(r.y >= 50.0, "quick button must sit below top bar");
            let (_, qb) = touch.handle_touch(
                9,
                TouchPhase::Started,
                r.x + r.w * 0.5,
                r.y + r.h * 0.5,
                1280.0,
                720.0,
            );
            assert_eq!(qb, Some(expected));
        }
    }
}
