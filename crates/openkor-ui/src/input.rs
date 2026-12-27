//! Unified multi-modal input events, virtual Android touch driving controls,
//! and typed [`UiAction`] intents emitted by `openkor-ui`.

use std::collections::BTreeMap;

use crate::dev_menu::RenderDebugView;
use crate::draw_list::UiRect;
use crate::hud::{
    ContextPanelSnapshot, DevRenderOverrides, HudSnapshot, MapMode, TopHudConfig,
    top_dash_bar_layout_ex,
};
use crate::openkor_settings::{
    GraphicsPreset, OPENKOR_INI_PATH, OpenKorCliShadow, OpenKorSettings, ReflectionQuality,
    ShadowQuality,
};
use openkor_vfs::Vfs;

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
        ctrl: bool,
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

/// Steering input mode for virtual touchscreen controls.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TouchSteerMode {
    /// Two discrete `<` / `>` touch pads (default, matches retail keyboard self-centering).
    #[default]
    Buttons,
    /// Floating horizontal analog slider anywhere in the lower-left steering zone.
    Slider,
}

impl TouchSteerMode {
    /// Cycles between `Buttons` (`< >`) and `Slider` (`SLIDE`).
    #[inline]
    #[must_use]
    pub const fn toggled(self) -> Self {
        match self {
            Self::Buttons => Self::Slider,
            Self::Slider => Self::Buttons,
        }
    }
}

/// Maximum extra horizontal safe-area inset in viewport pixels for touchscreen controls.
pub const TOUCH_MAX_SAFE_INSET_PX: u32 = 120;

/// User-configurable touchscreen overlay preferences (`dev_menu.ini` `[DEBUG]`, never written to `TRUCK.INI`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TouchHudConfig {
    /// Steering control style (`Buttons` `< >` vs floating analog `Slider`).
    pub steer_mode: TouchSteerMode,
    /// Extra horizontal safe-area margin in viewport pixels (`0..=120`) for display cutouts
    /// and Android system gesture edges.
    pub safe_inset_px: u32,
}

impl TouchHudConfig {
    /// Returns a copy with all fields clamped to valid bounds.
    #[must_use]
    pub const fn clamped(self) -> Self {
        let safe_inset_px = if self.safe_inset_px > TOUCH_MAX_SAFE_INSET_PX {
            TOUCH_MAX_SAFE_INSET_PX
        } else {
            self.safe_inset_px
        };
        Self {
            steer_mode: self.steer_mode,
            safe_inset_px,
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
    /// Top HUD spacer & scale preferences (`openkor.ini` `[HUD]`, never written to `TRUCK.INI`).
    pub top_hud: TopHudConfig,
    /// Touchscreen control style & safe-area inset (`openkor.ini` `[TOUCH]`, never written to `TRUCK.INI`).
    pub touch_hud: TouchHudConfig,
    /// Unified OpenKOR user settings (`openkor.ini`) — single source of truth across menus and `dev_menu`.
    pub openkor: OpenKorSettings,
    /// Per-field persisted CLI-override shadows so CLI flags never clobber `openkor.ini`.
    pub openkor_cli_shadow: OpenKorCliShadow,
    /// Adapter-supported MSAA bitmask (`bit0=1x, bit1=2x, bit2=4x`), synced from `RenderEngine`.
    pub supported_msaa_mask: u8,
}

impl Default for UiOptions {
    fn default() -> Self {
        let openkor = OpenKorSettings::default();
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
            top_hud: openkor.top_hud,
            touch_hud: openkor.touch_hud,
            openkor,
            openkor_cli_shadow: OpenKorCliShadow::default(),
            supported_msaa_mask: 0b111,
        }
    }
}

impl UiOptions {
    /// Persists user preferences to `openkor.ini` via `vfs` while preserving any active CLI-override
    /// shadows and syncing `top_hud` / `touch_hud`.
    pub fn save_openkor_ini(&mut self, vfs: &dyn Vfs) {
        self.openkor.top_hud = self.top_hud.clamped();
        self.openkor.touch_hud = self.touch_hud.clamped();
        let disk = self.openkor_cli_shadow.settings_for_disk(&self.openkor);
        let _ = vfs.write_atomic(OPENKOR_INI_PATH, disk.encode_ini().as_bytes());
    }

    /// Builds a [`UiAction::SetOpenKorGraphics`] reflecting the active `openkor` settings.
    #[must_use]
    pub fn graphics_action(&self) -> UiAction {
        UiAction::SetOpenKorGraphics {
            preset: self.openkor.preset,
            msaa_samples: self.openkor.msaa_samples,
            render_scale: self.openkor.render_scale(),
            auto_render_scale: self.openkor.is_auto_render_scale(),
            no_lod: self.openkor.no_lod,
            draw_distance_scale: self.openkor.draw_distance_scale(),
            clustered_lighting: self.openkor.clustered_lighting,
            shadows: self.openkor.shadows,
            reflections: self.openkor.reflections,
            bloom: self.openkor.bloom,
            ao: self.openkor.ao,
            fxaa: self.openkor.fxaa,
            atmospheric_fog: self.openkor.atmospheric_fog,
            tire_smoke: self.openkor.tire_smoke,
        }
    }

    /// Builds a [`UiAction::SetOpenKorDisplayHudPolish`] reflecting the active unified zoom and
    /// map/minimap scaling preferences.
    #[must_use]
    pub fn display_hud_polish_action(&self) -> UiAction {
        UiAction::SetOpenKorDisplayHudPolish {
            unified_zoom: self.openkor.unified_zoom,
            zoom_xpyramid_centi: self.openkor.zoom_xpyramid_centi,
            map_line_width_pct: self.openkor.map_line_width_pct,
            map_icon_scale_pct: self.openkor.map_icon_scale_pct,
        }
    }

    /// Builds a [`UiAction::SetOpenKorCameraSettings`] reflecting the active `[CAMERA]` feel settings.
    #[must_use]
    pub fn camera_settings_action(&self) -> UiAction {
        UiAction::SetOpenKorCameraSettings {
            steering_wheel_deg: self.openkor.steering_wheel_deg,
            mouse_look: self.openkor.mouse_look,
            mouse_look_sensitivity_pct: self.openkor.mouse_look_sensitivity_pct,
            look_to_apex: self.openkor.look_to_apex,
            cab_inertia_pct: self.openkor.cab_inertia_pct,
        }
    }

    /// Builds a [`UiAction::SetOpenKorCollisionPatches`] reflecting `[PHYSICS] collision_patches`.
    #[must_use]
    pub fn collision_patches_action(&self) -> UiAction {
        UiAction::SetOpenKorCollisionPatches(self.openkor.collision_patches)
    }

    /// Builds a [`UiAction::SetPresentationPacing`] reflecting the active `openkor` display settings.
    #[must_use]
    pub fn pacing_action(&self) -> UiAction {
        UiAction::SetPresentationPacing {
            vsync: self.openkor.vsync,
            max_fps: self.openkor.max_fps,
            render_interpolation: self.openkor.render_interpolation,
        }
    }
}

/// Continuous virtual driving state produced by Android / touchscreen HUD controls.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TouchDriveState {
    pub active: bool,
    /// Normalized steering in `[-1.0, 1.0]` (`-1` left, `+1` right).
    pub steer: f32,
    /// True when `steer` was produced by the floating analog slider (`TouchSteerMode::Slider`).
    pub analog_steer: bool,
    /// Active floating slider origin `(x, y)` in viewport pixels when dragging in slider mode.
    pub slider_origin: Option<(f32, f32)>,
    /// Normalized throttle in `[0.0, 1.0]`.
    pub gas: f32,
    /// Normalized brake/reverse in `[0.0, 1.0]`.
    pub brake: f32,
    /// Retail `Ctrl` boost modifier (`true` = 100% full throttle / hard brake / fast steer).
    pub boost: bool,
    /// Continuous horn press (`H`, action `21`).
    pub horn: bool,
    /// Engaged handbrake (`B`, action `22`; latched toggle on touchscreen).
    pub handbrake: bool,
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
    /// Toggle headlights (`L`, action `23`).
    ToggleHeadlights,
    /// Toggle trailer hitch (`T`, action `40`).
    ToggleHitch,
    /// Shift gear up (`A`, action `5`; selects forward `D` on automatic gearbox).
    GearUp,
    /// Shift gear down (`Z`, action `6`; selects reverse `R` on automatic gearbox).
    GearDown,
    /// Crank starter / toggle engine ignition (`Space`, action `41`).
    ToggleIgnition,
    /// Toggle 3D cabin windshield wipers (`W`, action `38`).
    ToggleWipers,
    /// Cycle / replay radio pager message (`P`, action `43`).
    CyclePager,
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
    /// Update OpenKOR graphics settings (`openkor.ini` `[GRAPHICS]`).
    SetOpenKorGraphics {
        preset: GraphicsPreset,
        msaa_samples: u32,
        render_scale: f32,
        auto_render_scale: bool,
        no_lod: bool,
        draw_distance_scale: f32,
        clustered_lighting: bool,
        shadows: ShadowQuality,
        reflections: ReflectionQuality,
        bloom: bool,
        ao: bool,
        fxaa: bool,
        atmospheric_fog: bool,
        tire_smoke: bool,
    },
    /// Update OpenKOR Phase 6.2 display/HUD polish settings (`[DISPLAY]` unified zoom and `[HUD]` map scale).
    SetOpenKorDisplayHudPolish {
        unified_zoom: bool,
        zoom_xpyramid_centi: u32,
        map_line_width_pct: u32,
        map_icon_scale_pct: u32,
    },
    /// Update OpenKOR v0.3 presentation-only camera & steering feel (`openkor.ini` `[CAMERA]`, Deviation DEV-043).
    SetOpenKorCameraSettings {
        steering_wheel_deg: u32,
        mouse_look: bool,
        mouse_look_sensitivity_pct: u32,
        look_to_apex: bool,
        cab_inertia_pct: u32,
    },
    /// Update DEV-052 surgical collision physics patches toggle (`openkor.ini` `[PHYSICS]`).
    SetOpenKorCollisionPatches(bool),
    /// Update transient in-shader diagnostic visualization mode (`dev_menu` Tab 5, never persisted).
    SetRenderDebugView(RenderDebugView),
    /// Update transient multi-view diagnostic bitmask (`<= 4` active modes, `dev_menu` Tab 5, never persisted).
    SetRenderDebugMask(u32),
    /// Update transient developer A/B render-pass bypass flags (`dev_menu` Tab 5, never persisted).
    SetDevRenderOverrides(DevRenderOverrides),
    /// Toggle non-pausing profiler Freeze Frame capture (`dev_menu` Tab 6, never persisted).
    SetDevProfilerFrozen(bool),
    /// Clear rolling profiler history and min/max/percentile accumulators (`dev_menu` Tab 6).
    DevResetProfilerStats,
    /// Export captured profiler trace frames as Chrome Trace JSON via `Vfs` (`dev_menu` Tab 6).
    DevExportProfileTrace,
    /// Hot-reload `materials.ini` layers, PBR sidecar maps, and active 3D `.glb` cabin via `Vfs` without restarting (`Ctrl+F5` / `dev_menu` Tab 5, Deviation DEV-045 / DEV-047).
    DevReloadMaterials,
    /// Toggle transient 0.5 s wall-clock auto-reload polling for the active 3D `.glb` cabin (`dev_menu` Tab 5, never persisted).
    SetDevCabinAutoReload(bool),
    /// Cycle named interior camera presets (`Cam_*` nodes in active 3D `.glb` cabin, `Ctrl+F6` / `dev_menu` Tab 5, Deviation DEV-047).
    CycleCabinCamera,
    /// Toggle quick lean-out interior camera (`Cam_LeanOutL` / `Cam_LeanOutR` ↔ `Cam_Driver`, `Ctrl+Shift+F6`, Deviation DEV-047).
    ToggleCabinLeanOut,
    /// Reset active 3D cabin camera preset to `Cam_Driver` and recenter look/seat offset (`Ctrl+Home`, Deviation DEV-047).
    ResetCabinSeatOffset,
    /// Run a `.scn` scenario file inside the live session (`dev_menu` Tab 6).
    DevRunScenarioFile { path: String },
    /// Stop any running live `.scn` scenario (`dev_menu` Tab 6).
    DevStopScenario,
    /// Updated virtual touchscreen driving input.
    TouchDrive(TouchDriveState),
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum TouchBinding {
    /// Continuous driving touch (pedals or discrete `< / >` steer pads).
    Driving,
    /// Floating analog horizontal steering slider anchored at touchdown.
    SteerSlider { origin_x: f32, origin_y: f32 },
    /// Continuous hold on the Cab Drawer `Horn` button.
    Horn,
}

/// Active touch pointer record for deterministic multi-touch tracking (`BTreeMap`).
#[derive(Debug, Clone, Copy, PartialEq)]
struct ActiveTouch {
    x: f32,
    y: f32,
    binding: TouchBinding,
}

/// Multi-touch virtual driving controls (left steer pad/slider, right two-zone gas/brake pedals,
/// gear shifter block, contextual action strip, top-right quick row, and expandable cab drawer).
#[derive(Debug, Clone, Default)]
pub struct VirtualTouchControls {
    touches: BTreeMap<u64, ActiveTouch>,
    /// Whether the secondary Cab Drawer panel below the top-right quick row is expanded.
    pub drawer_open: bool,
    /// Latched touch parking brake (`B`, action `22`).
    pub handbrake_latched: bool,
}

/// Viewport-proportional scale factor for touchscreen controls (`1.0` at 600p, `1.8` at 1080p).
#[must_use]
pub fn touch_ui_scale(viewport_h: f32) -> f32 {
    (viewport_h.max(1.0) / 600.0).clamp(1.0, 2.2)
}

#[inline]
fn rect_contains_slop(r: UiRect, x: f32, y: f32, slop: f32) -> bool {
    x >= r.x - slop && x <= r.x + r.w + slop && y >= r.y - slop && y <= r.y + r.h + slop
}

/// Computes shared screen-space rectangles `(steer_rect, brake_rect, gas_rect)` respecting
/// `touch_cfg.safe_inset_px`.
#[must_use]
pub fn touch_control_rects_ex(
    viewport_w: f32,
    viewport_h: f32,
    touch_cfg: TouchHudConfig,
) -> (UiRect, UiRect, UiRect) {
    let vw = viewport_w.max(1.0);
    let vh = viewport_h.max(1.0);
    let s = touch_ui_scale(vh);
    let inset = (touch_cfg.clamped().safe_inset_px as f32).min(vw * 0.15);
    let margin = 16.0 * s + inset;
    let bottom_margin = 18.0 * s;
    let steer_w = (vw * 0.28).max(160.0 * s).min(vw * 0.42);
    let steer_h = 88.0 * s;
    let steer_rect = UiRect::new(margin, vh - steer_h - bottom_margin, steer_w, steer_h);
    let pedal_w = 78.0 * s;
    let pedal_h = 92.0 * s;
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

/// Computes shared screen-space rectangles `(steer_rect, brake_rect, gas_rect)` with default
/// safe-area inset (`0 px`).
#[must_use]
pub fn touch_control_rects(viewport_w: f32, viewport_h: f32) -> (UiRect, UiRect, UiRect) {
    touch_control_rects_ex(viewport_w, viewport_h, TouchHudConfig::default())
}

/// Computes the upper boost zone rectangles `(brake_boost_rect, gas_boost_rect)` sitting flush
/// atop `BRK` and `GAS` as two-zone tall pedals (`BRK+` / `GAS+`, `Ctrl` 100% throttle/hard brake).
#[must_use]
pub fn touch_boost_rects_ex(
    viewport_w: f32,
    viewport_h: f32,
    touch_cfg: TouchHudConfig,
) -> (UiRect, UiRect) {
    let (_, brk_rect, gas_rect) = touch_control_rects_ex(viewport_w, viewport_h, touch_cfg);
    let s = touch_ui_scale(viewport_h);
    let boost_h = 44.0 * s;
    let seam = 2.0 * s;
    let y = brk_rect.y - boost_h - seam;
    (
        UiRect::new(brk_rect.x, y, brk_rect.w, boost_h),
        UiRect::new(gas_rect.x, y, gas_rect.w, boost_h),
    )
}

/// Computes upper boost zones `(brake_boost_rect, gas_boost_rect)` with default safe-area inset.
#[must_use]
pub fn touch_boost_rects(viewport_w: f32, viewport_h: f32) -> (UiRect, UiRect) {
    touch_boost_rects_ex(viewport_w, viewport_h, TouchHudConfig::default())
}

/// Computes gear-shift button rectangles `(gear_down_rect, gear_up_rect)` directly above the
/// two-zone brake/gas pedals (`R`/`D` on automatic gearbox, `G-`/`G+` on manual gearbox).
#[must_use]
pub fn touch_gear_rects_ex(
    viewport_w: f32,
    viewport_h: f32,
    touch_cfg: TouchHudConfig,
) -> (UiRect, UiRect) {
    let (brk_boost, gas_boost) = touch_boost_rects_ex(viewport_w, viewport_h, touch_cfg);
    let s = touch_ui_scale(viewport_h);
    let gear_h = 44.0 * s;
    let gap = 10.0 * s;
    let y = (brk_boost.y - gear_h - gap).max(0.0);
    (
        UiRect::new(brk_boost.x, y, brk_boost.w, gear_h),
        UiRect::new(gas_boost.x, y, gas_boost.w, gear_h),
    )
}

/// Capture region for the floating horizontal analog steering slider (`TouchSteerMode::Slider`).
/// Covers the lower-left thumb area (`y >= 0.52 * vh`) so upper HUD / minimap taps stay unobstructed.
#[must_use]
pub fn touch_slider_zone(viewport_w: f32, viewport_h: f32, touch_cfg: TouchHudConfig) -> UiRect {
    let vw = viewport_w.max(1.0);
    let vh = viewport_h.max(1.0);
    let inset = (touch_cfg.clamped().safe_inset_px as f32).min(vw * 0.15);
    let top = vh * 0.52;
    let w = (vw * 0.44 - inset).max(1.0);
    UiRect::new(inset, top, w, (vh - top).max(1.0))
}

/// Half-travel distance in viewport pixels from neutral to full lock (`±1.0`) for slider steering.
#[must_use]
pub fn touch_slider_half_travel(viewport_w: f32, viewport_h: f32) -> f32 {
    let s = touch_ui_scale(viewport_h);
    (92.0 * s).min(viewport_w.max(1.0) * 0.16).max(40.0)
}

/// Discrete gear shift button on the touch overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TouchGearButton {
    Down,
    Up,
}

/// Permanent edge-triggered quick buttons in the top-right Android touch HUD bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TouchQuickButton {
    Drawer,
    Camera,
    Radio,
    CompanyF4,
    Map,
    Pause,
}

/// Context-sensitive touch action buttons that appear ONLY when relevant to live vehicle/world state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TouchContextButton {
    Interact,
    StartEngine,
    Emergency911,
    Wipers,
    Lights,
    Trailer,
}

/// Secondary cab/utility buttons housed inside the expandable `...` Cab Drawer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TouchDrawerButton {
    Engine,
    Wipers,
    Lights,
    Trailer,
    Handbrake,
    Horn,
    Pager,
    HudF2,
    HudF3,
    DropOrder,
    SteerMode,
    Emergency911,
}

/// Discrete touch UI target hit on `TouchPhase::Started`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TouchHudHit {
    Quick(TouchQuickButton),
    Context(TouchContextButton),
    Drawer(TouchDrawerButton),
    Gear(TouchGearButton),
    PagerZone,
    MinimapZone,
    BottomPromptZone,
}

/// Returns `true` when the player currently has an actionable `Num+` interaction context
/// (matching [`crate::UiController::trigger_num_add_interaction`]: warehouse bay, roadside cargo,
/// parked vehicle, freelance driver, non-arcade gas station, or service station).
#[must_use]
pub fn has_touch_interact(snap: &HudSnapshot) -> bool {
    if snap.mp_mode != 0 {
        return false;
    }
    let has_station =
        (snap.gas_station.in_gas_zone && snap.gas_station.stopped && !snap.arcade_mode)
            || (snap.service_screen.in_service_zone && snap.service_screen.stopped);
    let has_panel = matches!(
        snap.context_panel.as_ref(),
        Some(
            ContextPanelSnapshot::WarehouseOrder { .. }
                | ContextPanelSnapshot::WarehouseUnload { .. }
                | ContextPanelSnapshot::RoadsidePresent {
                    is_trailer: false,
                    ..
                }
                | ContextPanelSnapshot::ParkedCarForSale { .. }
                | ContextPanelSnapshot::FreelanceDriverForHire { .. }
        )
    );
    has_station || has_panel
}

/// Returns `true` when a retail bottom-screen interactive key prompt (`mess[57/58/72/306]`) is active.
#[must_use]
pub fn has_touch_bottom_prompt(snap: &HudSnapshot) -> bool {
    if snap.mp_mode != 0
        || snap
            .active_screen_notice
            .as_deref()
            .is_some_and(|s| !s.is_empty())
    {
        return false;
    }
    (snap.gas_station.in_gas_zone && !snap.arcade_mode)
        || snap.service_screen.in_service_zone
        || matches!(
            snap.context_panel.as_ref(),
            Some(
                ContextPanelSnapshot::WarehouseOrder { .. }
                    | ContextPanelSnapshot::RoadsidePresent {
                        is_trailer: false,
                        ..
                    }
                    | ContextPanelSnapshot::ParkedCarForSale { .. }
                    | ContextPanelSnapshot::FreelanceDriverForHire { .. }
            )
        )
}

/// Computes the ordered list of currently relevant contextual touch buttons (right-to-left beside `...`).
#[must_use]
pub fn active_context_buttons(snap: &HudSnapshot) -> Vec<TouchContextButton> {
    let mut out = Vec::with_capacity(6);
    if has_touch_interact(snap) {
        out.push(TouchContextButton::Interact);
    }
    let out_of_fuel = snap.fuel_norm <= 0.001;
    if snap.world_loaded && snap.engine_state == 0 && !snap.wrecked && !out_of_fuel {
        out.push(TouchContextButton::StartEngine);
    }
    if snap.mp_mode == 0
        && (snap.wrecked || (snap.world_loaded && snap.engine_state == 0 && out_of_fuel))
    {
        out.push(TouchContextButton::Emergency911);
    }
    if snap.raining || snap.wipers_on {
        out.push(TouchContextButton::Wipers);
    }
    let low_visibility =
        snap.world_loaded && (snap.hour < 6.5 || snap.hour >= 19.5 || snap.raining);
    if low_visibility || snap.headlights_on {
        out.push(TouchContextButton::Lights);
    }
    let trailer_relevant = snap.trailer_hitched
        || snap.trailer_state == 2
        || snap.nearby_trailer_attachable
        || matches!(
            snap.context_panel,
            Some(ContextPanelSnapshot::RoadsidePresent {
                is_trailer: true,
                ..
            })
        );
    if trailer_relevant {
        out.push(TouchContextButton::Trailer);
    }
    out
}

/// Shared layout for the top-right permanent Android touch quick buttons below the top dashboard bar,
/// respecting `top_hud` scaling and `touch_cfg.safe_inset_px`.
#[must_use]
pub fn touch_quick_button_rects_ex(
    viewport_w: f32,
    viewport_h: f32,
    top_hud: TopHudConfig,
    touch_cfg: TouchHudConfig,
) -> [(TouchQuickButton, &'static str, UiRect); 6] {
    let vw = viewport_w.max(1.0);
    let vh = viewport_h.max(1.0);
    let s = touch_ui_scale(vh);
    let bar_h = top_dash_bar_layout_ex(vw, vh, top_hud).bar_h;
    let qb_y = bar_h + 8.0 * s;
    let qb_w = 54.0 * s;
    let qb_h = 38.0 * s;
    let gap = 6.0 * s;
    let inset = (touch_cfg.clamped().safe_inset_px as f32).min(vw * 0.15);
    let right_margin = 10.0 * s + inset;
    let specs = [
        (TouchQuickButton::Drawer, "..."),
        (TouchQuickButton::Camera, "CAM"),
        (TouchQuickButton::Radio, "CB"),
        (TouchQuickButton::CompanyF4, "F4"),
        (TouchQuickButton::Map, "MAP"),
        (TouchQuickButton::Pause, "||"),
    ];
    let mut out = [(TouchQuickButton::Pause, "", UiRect::new(0.0, 0.0, 0.0, 0.0)); 6];
    let n = specs.len();
    for (i, (btn, label)) in specs.into_iter().enumerate() {
        let x = vw - right_margin - (n - i) as f32 * qb_w - (n - 1 - i) as f32 * gap;
        out[i] = (btn, label, UiRect::new(x, qb_y, qb_w, qb_h));
    }
    out
}

/// Shared layout for the top-right permanent quick buttons using default HUD & touch configs.
#[must_use]
pub fn touch_quick_button_rects(
    viewport_w: f32,
    viewport_h: f32,
) -> [(TouchQuickButton, &'static str, UiRect); 6] {
    touch_quick_button_rects_ex(
        viewport_w,
        viewport_h,
        TopHudConfig::default(),
        TouchHudConfig::default(),
    )
}

/// Computes screen-space rectangles for currently active contextual touch buttons growing
/// right-to-left beside `...` and wrapping cleanly onto a second row on narrow screens.
#[must_use]
pub fn touch_context_button_rects(
    viewport_w: f32,
    viewport_h: f32,
    top_hud: TopHudConfig,
    touch_cfg: TouchHudConfig,
    snap: &HudSnapshot,
) -> Vec<(TouchContextButton, &'static str, UiRect)> {
    let active = active_context_buttons(snap);
    if active.is_empty() {
        return Vec::new();
    }
    let vw = viewport_w.max(1.0);
    let vh = viewport_h.max(1.0);
    let s = touch_ui_scale(vh);
    let inset = (touch_cfg.clamped().safe_inset_px as f32).min(vw * 0.15);
    let min_x = 10.0 * s + inset;
    let gap = 6.0 * s;
    let quick = touch_quick_button_rects_ex(vw, vh, top_hud, touch_cfg);
    let anchor_right = quick[0].2.x - gap;
    let row0_y = quick[0].2.y;
    let btn_h = quick[0].2.h;

    let mut cursor_right = anchor_right;
    let mut row_y = row0_y;
    let mut out = Vec::with_capacity(active.len());
    for btn in active {
        let (label, width) = match btn {
            TouchContextButton::Interact => ("+", 54.0 * s),
            TouchContextButton::StartEngine => ("START", 68.0 * s),
            TouchContextButton::Emergency911 => ("911", 56.0 * s),
            TouchContextButton::Wipers => ("WIPER", 68.0 * s),
            TouchContextButton::Lights => ("LIGHT", 68.0 * s),
            TouchContextButton::Trailer => ("TRAIL", 68.0 * s),
        };
        let mut x = cursor_right - width;
        if x < min_x && !out.is_empty() {
            row_y += btn_h + gap;
            cursor_right = anchor_right;
            x = (cursor_right - width).max(min_x);
        }
        out.push((btn, label, UiRect::new(x, row_y, width, btn_h)));
        cursor_right = x - gap;
    }
    out
}

/// Computes `(panel_rect, buttons)` for the expandable Cab Drawer (`...`) anchored directly
/// below the top-right permanent quick row.
#[must_use]
pub fn touch_drawer_layout(
    viewport_w: f32,
    viewport_h: f32,
    top_hud: TopHudConfig,
    touch_cfg: TouchHudConfig,
) -> (UiRect, [(TouchDrawerButton, &'static str, UiRect); 12]) {
    let vw = viewport_w.max(1.0);
    let vh = viewport_h.max(1.0);
    let s = touch_ui_scale(vh);
    let quick = touch_quick_button_rects_ex(vw, vh, top_hud, touch_cfg);
    let right_edge = quick[5].2.x + quick[5].2.w;
    let pad = 8.0 * s;
    let gap = 6.0 * s;
    let cell_w = 56.0 * s;
    let cell_h = 38.0 * s;
    let cols = 5.0;
    let inner_w = cols * cell_w + (cols - 1.0) * gap;
    let panel_w = inner_w + 2.0 * pad;
    let panel_h = 3.0 * cell_h + 2.0 * gap + 2.0 * pad;
    let panel_x = (right_edge - panel_w).max(8.0 * s);
    let panel_y = quick[0].2.y + quick[0].2.h + 8.0 * s;
    let panel_rect = UiRect::new(panel_x, panel_y, panel_w, panel_h);

    let bx = |col: usize| panel_x + pad + col as f32 * (cell_w + gap);
    let by = |row: usize| panel_y + pad + row as f32 * (cell_h + gap);

    let steer_label = match touch_cfg.steer_mode {
        TouchSteerMode::Buttons => "STEER: < >",
        TouchSteerMode::Slider => "STEER: SLIDE",
    };

    let buttons = [
        (
            TouchDrawerButton::Engine,
            "ENG",
            UiRect::new(bx(0), by(0), cell_w, cell_h),
        ),
        (
            TouchDrawerButton::Wipers,
            "WIP",
            UiRect::new(bx(1), by(0), cell_w, cell_h),
        ),
        (
            TouchDrawerButton::Lights,
            "LGT",
            UiRect::new(bx(2), by(0), cell_w, cell_h),
        ),
        (
            TouchDrawerButton::Trailer,
            "TRL",
            UiRect::new(bx(3), by(0), cell_w, cell_h),
        ),
        (
            TouchDrawerButton::Handbrake,
            "HND",
            UiRect::new(bx(4), by(0), cell_w, cell_h),
        ),
        (
            TouchDrawerButton::Horn,
            "HRN",
            UiRect::new(bx(0), by(1), cell_w, cell_h),
        ),
        (
            TouchDrawerButton::Pager,
            "PGR",
            UiRect::new(bx(1), by(1), cell_w, cell_h),
        ),
        (
            TouchDrawerButton::HudF2,
            "F2",
            UiRect::new(bx(2), by(1), cell_w, cell_h),
        ),
        (
            TouchDrawerButton::HudF3,
            "F3",
            UiRect::new(bx(3), by(1), cell_w, cell_h),
        ),
        (
            TouchDrawerButton::DropOrder,
            "DROP",
            UiRect::new(bx(4), by(1), cell_w, cell_h),
        ),
        (
            TouchDrawerButton::SteerMode,
            steer_label,
            UiRect::new(bx(0), by(2), 3.0 * cell_w + 2.0 * gap, cell_h),
        ),
        (
            TouchDrawerButton::Emergency911,
            "911",
            UiRect::new(bx(3), by(2), 2.0 * cell_w + gap, cell_h),
        ),
    ];
    (panel_rect, buttons)
}

/// Interactive hit rectangle of the retail top-right Radio Pager bezel (`m16\pager_p.msk`).
#[must_use]
pub fn touch_pager_rect(viewport_w: f32, viewport_h: f32, top_hud: TopHudConfig) -> UiRect {
    let layout = top_dash_bar_layout_ex(viewport_w, viewport_h, top_hud);
    let x = layout.bar_left + (682.0 + layout.gap_px) * layout.scale;
    UiRect::new(x, 0.0, 290.0 * layout.scale, layout.bar_h)
}

/// Interactive hit rectangle of the retail minimap box (`Map_Draw`, `MapMode::Minimap`).
#[must_use]
pub fn touch_minimap_rect(viewport_w: f32, viewport_h: f32) -> UiRect {
    let vw = viewport_w.max(1.0);
    let vh = viewport_h.max(1.0);
    let map_w = vw.min(vh * (4.0 / 3.0));
    let box_x0 = vw / 20.0;
    let box_w = (map_w / 3.0 - map_w / 10.0).max(1.0);
    let box_y0 = vh / 4.0;
    let box_h = (vh * 0.5).max(1.0);
    UiRect::new(box_x0, box_y0, box_w, box_h)
}

/// Interactive hit rectangle of the bottom-center retail prompt banner (`m_16\messtop.txr`),
/// clipped strictly between steering and pedal zones so driving controls always take priority.
#[must_use]
pub fn touch_bottom_prompt_rect(
    viewport_w: f32,
    viewport_h: f32,
    top_hud: TopHudConfig,
    touch_cfg: TouchHudConfig,
) -> UiRect {
    let vw = viewport_w.max(1.0);
    let vh = viewport_h.max(1.0);
    let scale = top_dash_bar_layout_ex(
        vw,
        vh,
        TopHudConfig {
            gap_px: 0,
            ..top_hud
        },
    )
    .scale;
    let strip_h = 50.0 * scale;
    let (steer_r, brk_r, _) = touch_control_rects_ex(vw, vh, touch_cfg);
    let left = steer_r.x + steer_r.w + 8.0;
    let right = brk_r.x - 8.0;
    if right <= left + 24.0 {
        return UiRect::new(0.0, 0.0, 0.0, 0.0);
    }
    UiRect::new(left, (vh - strip_h).max(0.0), right - left, strip_h)
}

impl VirtualTouchControls {
    /// Returns `true` when pointer `id` is currently owned by a virtual driving control.
    #[inline]
    #[must_use]
    pub fn tracks_touch(&self, id: u64) -> bool {
        self.touches.contains_key(&id)
    }

    /// Updates touch state for an in-game touch event using full HUD/touch config and live
    /// telemetry, returning the new [`TouchDriveState`] plus any edge-triggered [`TouchHudHit`].
    #[allow(clippy::too_many_arguments)]
    pub fn handle_touch_ex(
        &mut self,
        id: u64,
        phase: TouchPhase,
        x: f32,
        y: f32,
        viewport_w: f32,
        viewport_h: f32,
        top_hud: TopHudConfig,
        touch_cfg: TouchHudConfig,
        snap: &HudSnapshot,
        map_mode: MapMode,
    ) -> (TouchDriveState, Option<TouchHudHit>) {
        let mut hit = None;
        let s = touch_ui_scale(viewport_h);
        let slop = 4.0 * s;

        match phase {
            TouchPhase::Started => {
                if let Some(qb) =
                    hit_test_quick_button_ex(x, y, viewport_w, viewport_h, top_hud, touch_cfg)
                {
                    hit = Some(TouchHudHit::Quick(qb));
                } else if self.drawer_open
                    && let Some(db) =
                        hit_test_drawer_button(x, y, viewport_w, viewport_h, top_hud, touch_cfg)
                {
                    if db == TouchDrawerButton::Horn {
                        self.touches.insert(
                            id,
                            ActiveTouch {
                                x,
                                y,
                                binding: TouchBinding::Horn,
                            },
                        );
                    } else {
                        hit = Some(TouchHudHit::Drawer(db));
                    }
                } else if let Some(cb) =
                    hit_test_context_button(x, y, viewport_w, viewport_h, top_hud, touch_cfg, snap)
                {
                    hit = Some(TouchHudHit::Context(cb));
                } else if let Some(gb) =
                    hit_test_gear_button(x, y, viewport_w, viewport_h, touch_cfg)
                {
                    hit = Some(TouchHudHit::Gear(gb));
                } else {
                    let (steer_r, brk_r, gas_r) =
                        touch_control_rects_ex(viewport_w, viewport_h, touch_cfg);
                    let (brk_boost_r, gas_boost_r) =
                        touch_boost_rects_ex(viewport_w, viewport_h, touch_cfg);
                    let on_pedal = rect_contains_slop(gas_r, x, y, slop)
                        || rect_contains_slop(brk_r, x, y, slop)
                        || rect_contains_slop(gas_boost_r, x, y, slop)
                        || rect_contains_slop(brk_boost_r, x, y, slop);
                    let on_btn_steer = touch_cfg.steer_mode == TouchSteerMode::Buttons
                        && rect_contains_slop(steer_r, x, y, slop);
                    let slider_zone = touch_slider_zone(viewport_w, viewport_h, touch_cfg);
                    let on_slider = touch_cfg.steer_mode == TouchSteerMode::Slider
                        && slider_zone.contains(x, y);

                    if on_pedal || on_btn_steer {
                        self.touches.insert(
                            id,
                            ActiveTouch {
                                x,
                                y,
                                binding: TouchBinding::Driving,
                            },
                        );
                    } else if on_slider {
                        self.touches.insert(
                            id,
                            ActiveTouch {
                                x,
                                y,
                                binding: TouchBinding::SteerSlider {
                                    origin_x: x,
                                    origin_y: y,
                                },
                            },
                        );
                    } else {
                        let show_pager = snap.pager.visible
                            || snap.pager.scroll_chars > 1
                            || !snap.pager.current_text.is_empty();
                        if show_pager
                            && touch_pager_rect(viewport_w, viewport_h, top_hud).contains(x, y)
                        {
                            hit = Some(TouchHudHit::PagerZone);
                        } else if map_mode == MapMode::Minimap
                            && touch_minimap_rect(viewport_w, viewport_h).contains(x, y)
                        {
                            hit = Some(TouchHudHit::MinimapZone);
                        } else if has_touch_bottom_prompt(snap)
                            && touch_bottom_prompt_rect(viewport_w, viewport_h, top_hud, touch_cfg)
                                .contains(x, y)
                        {
                            hit = Some(TouchHudHit::BottomPromptZone);
                        }
                        // Unhandled open-viewport touches stay unclaimed so `openkor-app` can
                        // route them to touch camera look / pinch-zoom / double-tap recenter
                        // without accidentally triggering pedals.
                    }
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
        (
            self.compute_drive_state_ex(viewport_w, viewport_h, touch_cfg),
            hit,
        )
    }

    /// Convenience wrapper using default HUD/touch configs and empty snapshot (for unit tests).
    pub fn handle_touch(
        &mut self,
        id: u64,
        phase: TouchPhase,
        x: f32,
        y: f32,
        viewport_w: f32,
        viewport_h: f32,
    ) -> (TouchDriveState, Option<TouchQuickButton>) {
        let snap = HudSnapshot::default();
        let (drive, hit) = self.handle_touch_ex(
            id,
            phase,
            x,
            y,
            viewport_w,
            viewport_h,
            TopHudConfig::default(),
            TouchHudConfig::default(),
            &snap,
            MapMode::Off,
        );
        let quick = match hit {
            Some(TouchHudHit::Quick(qb)) => Some(qb),
            _ => None,
        };
        (drive, quick)
    }

    /// Drops any active continuous `Horn` finger (call when collapsing the Cab Drawer).
    pub fn clear_horn_touches(&mut self) {
        self.touches
            .retain(|_, t| !matches!(t.binding, TouchBinding::Horn));
    }

    /// Drops any active floating slider steering finger (call when switching steering mode).
    pub fn clear_slider_touches(&mut self) {
        self.touches
            .retain(|_, t| !matches!(t.binding, TouchBinding::SteerSlider { .. }));
    }

    /// Clears active finger touches and collapses the cab drawer (e.g. when entering a modal
    /// menu or on Android `Suspended`). Preserves latched parking brake across modal visits.
    pub fn clear(&mut self) {
        self.touches.clear();
        self.drawer_open = false;
    }

    /// Full reset (clears touches, cab drawer, and latched parking brake on world load / menu exit).
    pub fn reset_session(&mut self) {
        self.touches.clear();
        self.drawer_open = false;
        self.handbrake_latched = false;
    }

    /// Computes continuous driving state from active fingers and latched handbrake.
    #[must_use]
    pub fn compute_drive_state_ex(
        &self,
        viewport_w: f32,
        viewport_h: f32,
        touch_cfg: TouchHudConfig,
    ) -> TouchDriveState {
        if (self.touches.is_empty() && !self.handbrake_latched)
            || viewport_w <= 1.0
            || viewport_h <= 1.0
        {
            return TouchDriveState::default();
        }
        let mut state = TouchDriveState {
            active: true,
            handbrake: self.handbrake_latched,
            ..TouchDriveState::default()
        };
        let (steer_rect, brk_rect, gas_rect) =
            touch_control_rects_ex(viewport_w, viewport_h, touch_cfg);
        let (brk_boost_rect, gas_boost_rect) =
            touch_boost_rects_ex(viewport_w, viewport_h, touch_cfg);
        let steer_center_x = steer_rect.x + steer_rect.w * 0.5;
        let half_travel = touch_slider_half_travel(viewport_w, viewport_h);
        let mut steer_left = false;
        let mut steer_right = false;
        let mut analog_steer: Option<(f32, (f32, f32))> = None;

        for t in self.touches.values() {
            match t.binding {
                TouchBinding::Horn => {
                    state.horn = true;
                }
                TouchBinding::SteerSlider { origin_x, origin_y }
                    if touch_cfg.steer_mode == TouchSteerMode::Slider =>
                {
                    let raw = ((t.x - origin_x) / half_travel).clamp(-1.0, 1.0);
                    let val = if raw.abs() < 0.04 { 0.0 } else { raw };
                    analog_steer = Some((val, (origin_x, origin_y)));
                }
                TouchBinding::SteerSlider { .. } => {}
                TouchBinding::Driving => {
                    let s = touch_ui_scale(viewport_h);
                    let slop = 4.0 * s;
                    if touch_cfg.steer_mode == TouchSteerMode::Buttons
                        && rect_contains_slop(steer_rect, t.x, t.y, slop)
                    {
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
                    } else if rect_contains_slop(gas_boost_rect, t.x, t.y, slop) {
                        state.gas = 1.0;
                        state.boost = true;
                    } else if rect_contains_slop(brk_boost_rect, t.x, t.y, slop) {
                        state.brake = 1.0;
                        state.boost = true;
                    } else if rect_contains_slop(brk_rect, t.x, t.y, slop) {
                        state.brake = 1.0;
                    } else if rect_contains_slop(gas_rect, t.x, t.y, slop) {
                        state.gas = 1.0;
                    }
                }
            }
        }
        if let Some((val, origin)) = analog_steer {
            state.steer = val;
            state.analog_steer = true;
            state.slider_origin = Some(origin);
        } else {
            state.steer = match (steer_left, steer_right) {
                (true, false) => -1.0,
                (false, true) => 1.0,
                _ => 0.0,
            };
        }
        state
    }
}

pub(crate) fn hit_test_quick_button_ex(
    x: f32,
    y: f32,
    viewport_w: f32,
    viewport_h: f32,
    top_hud: TopHudConfig,
    touch_cfg: TouchHudConfig,
) -> Option<TouchQuickButton> {
    if viewport_w <= 1.0 || viewport_h <= 1.0 {
        return None;
    }
    let slop = 3.0 * touch_ui_scale(viewport_h);
    for (btn, _, rect) in touch_quick_button_rects_ex(viewport_w, viewport_h, top_hud, touch_cfg) {
        if rect_contains_slop(rect, x, y, slop) {
            return Some(btn);
        }
    }
    None
}

pub(crate) fn hit_test_context_button(
    x: f32,
    y: f32,
    viewport_w: f32,
    viewport_h: f32,
    top_hud: TopHudConfig,
    touch_cfg: TouchHudConfig,
    snap: &HudSnapshot,
) -> Option<TouchContextButton> {
    if viewport_w <= 1.0 || viewport_h <= 1.0 {
        return None;
    }
    let slop = 3.0 * touch_ui_scale(viewport_h);
    for (btn, _, rect) in
        touch_context_button_rects(viewport_w, viewport_h, top_hud, touch_cfg, snap)
    {
        if rect_contains_slop(rect, x, y, slop) {
            return Some(btn);
        }
    }
    None
}

pub(crate) fn hit_test_drawer_button(
    x: f32,
    y: f32,
    viewport_w: f32,
    viewport_h: f32,
    top_hud: TopHudConfig,
    touch_cfg: TouchHudConfig,
) -> Option<TouchDrawerButton> {
    if viewport_w <= 1.0 || viewport_h <= 1.0 {
        return None;
    }
    let slop = 2.0 * touch_ui_scale(viewport_h);
    let (_, buttons) = touch_drawer_layout(viewport_w, viewport_h, top_hud, touch_cfg);
    for (btn, _, rect) in buttons {
        if rect_contains_slop(rect, x, y, slop) {
            return Some(btn);
        }
    }
    None
}

pub(crate) fn hit_test_gear_button(
    x: f32,
    y: f32,
    viewport_w: f32,
    viewport_h: f32,
    touch_cfg: TouchHudConfig,
) -> Option<TouchGearButton> {
    if viewport_w <= 1.0 || viewport_h <= 1.0 {
        return None;
    }
    let slop = 3.0 * touch_ui_scale(viewport_h);
    let (dn_r, up_r) = touch_gear_rects_ex(viewport_w, viewport_h, touch_cfg);
    if rect_contains_slop(up_r, x, y, slop) {
        return Some(TouchGearButton::Up);
    }
    if rect_contains_slop(dn_r, x, y, slop) {
        return Some(TouchGearButton::Down);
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

    #[test]
    fn context_buttons_appear_strictly_when_relevant() {
        // Sunny daytime, running engine, fuel ok, no trailer, no interact -> empty strip!
        let mut snap = HudSnapshot {
            world_loaded: true,
            engine_state: 2,
            fuel_norm: 0.75,
            hour: 12.0,
            ..HudSnapshot::default()
        };
        assert!(
            active_context_buttons(&snap).is_empty(),
            "sunny driving with running engine should show zero context buttons"
        );

        // Engine stalled with fuel -> START only (not 911)
        snap.engine_state = 0;
        assert_eq!(
            active_context_buttons(&snap),
            vec![TouchContextButton::StartEngine]
        );

        // Engine stalled AND out of fuel -> 911 (not START)
        snap.fuel_norm = 0.0;
        assert_eq!(
            active_context_buttons(&snap),
            vec![TouchContextButton::Emergency911]
        );

        // Restored fuel & running engine, raining -> Wipers + Lights
        snap.fuel_norm = 0.8;
        snap.engine_state = 2;
        snap.raining = true;
        assert_eq!(
            active_context_buttons(&snap),
            vec![TouchContextButton::Wipers, TouchContextButton::Lights]
        );

        // Rain stops while wipers remain ON -> Wipers stays visible so player can turn them off
        snap.raining = false;
        snap.wipers_on = true;
        assert_eq!(
            active_context_buttons(&snap),
            vec![TouchContextButton::Wipers]
        );

        // Nighttime -> Lights appears; daytime with headlights ON -> Lights stays visible
        snap.wipers_on = false;
        snap.hour = 22.0;
        assert_eq!(
            active_context_buttons(&snap),
            vec![TouchContextButton::Lights]
        );
        snap.hour = 13.0;
        snap.headlights_on = true;
        assert_eq!(
            active_context_buttons(&snap),
            vec![TouchContextButton::Lights]
        );
        snap.headlights_on = false;

        // Nearby attachable trailer or hitched trailer -> Trailer appears
        snap.nearby_trailer_attachable = true;
        assert_eq!(
            active_context_buttons(&snap),
            vec![TouchContextButton::Trailer]
        );

        // Multiplayer suppresses Interact and Emergency911
        snap.nearby_trailer_attachable = false;
        snap.wrecked = true;
        snap.context_panel = Some(ContextPanelSnapshot::WarehouseUnload {
            town_sort_key: 0,
            has_order_for_town: true,
        });
        assert_eq!(
            active_context_buttons(&snap),
            vec![
                TouchContextButton::Interact,
                TouchContextButton::Emergency911
            ]
        );
        snap.mp_mode = 1;
        assert!(active_context_buttons(&snap).is_empty());
    }

    #[test]
    fn layered_touch_geometry_has_zero_overlap_across_aspect_ratios() {
        let full_snap = HudSnapshot {
            world_loaded: true,
            engine_state: 0,
            fuel_norm: 0.5,
            raining: true,
            wipers_on: true,
            headlights_on: true,
            trailer_hitched: true,
            wrecked: false,
            context_panel: Some(ContextPanelSnapshot::WarehouseUnload {
                town_sort_key: 0,
                has_order_for_town: true,
            }),
            ..HudSnapshot::default()
        };

        let rects_overlap = |a: UiRect, b: UiRect| {
            a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y
        };

        let cases = [
            (
                800.0,
                600.0,
                TopHudConfig::default(),
                TouchHudConfig::default(),
            ),
            (
                1024.0,
                768.0,
                TopHudConfig::default(),
                TouchHudConfig::default(),
            ),
            (
                1280.0,
                720.0,
                TopHudConfig::default(),
                TouchHudConfig::default(),
            ),
            (
                2400.0,
                1080.0,
                TopHudConfig::default(),
                TouchHudConfig {
                    steer_mode: TouchSteerMode::Slider,
                    safe_inset_px: 36,
                },
            ),
            (
                1920.0,
                1080.0,
                TopHudConfig {
                    gap_px: 80,
                    scale_pct: 150,
                },
                TouchHudConfig {
                    steer_mode: TouchSteerMode::Buttons,
                    safe_inset_px: 48,
                },
            ),
        ];

        for (vw, vh, top_hud, touch_cfg) in cases {
            let bar_h = top_dash_bar_layout_ex(vw, vh, top_hud).bar_h;
            let quick = touch_quick_button_rects_ex(vw, vh, top_hud, touch_cfg);
            let ctx = touch_context_button_rects(vw, vh, top_hud, touch_cfg, &full_snap);
            let (drawer_panel, drawer_btns) = touch_drawer_layout(vw, vh, top_hud, touch_cfg);
            let (gear_dn, gear_up) = touch_gear_rects_ex(vw, vh, touch_cfg);
            let (brk_boost, gas_boost) = touch_boost_rects_ex(vw, vh, touch_cfg);
            let (steer, brk, gas) = touch_control_rects_ex(vw, vh, touch_cfg);

            // Top row & drawer must sit strictly below the top dashboard bar.
            for (_, _, r) in quick {
                assert!(r.y >= bar_h, "{vw}x{vh}: quick overlaps top bar");
                assert!(r.x >= 0.0 && r.x + r.w <= vw + 0.5);
            }
            for (_, _, r) in &ctx {
                assert!(r.y >= bar_h, "{vw}x{vh}: context overlaps top bar");
                assert!(r.x >= 0.0 && r.x + r.w <= vw + 0.5);
                for (_, _, q) in quick {
                    assert!(!rects_overlap(*r, q), "{vw}x{vh}: context overlaps quick");
                }
            }
            assert!(drawer_panel.y >= quick[0].2.y + quick[0].2.h);
            for (_, _, d) in drawer_btns {
                assert!(
                    d.x >= drawer_panel.x && d.x + d.w <= drawer_panel.x + drawer_panel.w + 0.5
                );
            }

            // Cab Drawer must never collide with gear buttons or pedals.
            assert!(
                !rects_overlap(drawer_panel, gear_dn) && !rects_overlap(drawer_panel, gear_up),
                "{vw}x{vh}: drawer overlaps gear shifter"
            );
            assert!(!rects_overlap(gear_dn, brk_boost) && !rects_overlap(gear_up, gas_boost));
            assert!(!rects_overlap(brk_boost, brk) && !rects_overlap(gas_boost, gas));
            assert!(!rects_overlap(steer, brk));
        }
    }

    #[test]
    fn floating_slider_steering_tracks_touchdown_origin_and_multi_touch() {
        let mut touch = VirtualTouchControls::default();
        let snap = HudSnapshot::default();
        let cfg = TouchHudConfig {
            steer_mode: TouchSteerMode::Slider,
            safe_inset_px: 0,
        };
        let half = touch_slider_half_travel(1280.0, 720.0);

        // Anchor anywhere in lower-left zone
        let ox = 220.0;
        let oy = 520.0;
        let (s0, hit0) = touch.handle_touch_ex(
            1,
            TouchPhase::Started,
            ox,
            oy,
            1280.0,
            720.0,
            TopHudConfig::default(),
            cfg,
            &snap,
            MapMode::Off,
        );
        assert!(hit0.is_none());
        assert!(s0.analog_steer);
        assert_eq!(s0.steer, 0.0);
        assert_eq!(s0.slider_origin, Some((ox, oy)));

        // Drag half-way left -> steer ~ -0.5
        let (s1, _) = touch.handle_touch_ex(
            1,
            TouchPhase::Moved,
            ox - half * 0.5,
            oy,
            1280.0,
            720.0,
            TopHudConfig::default(),
            cfg,
            &snap,
            MapMode::Off,
        );
        assert!(s1.analog_steer);
        assert!((s1.steer + 0.5).abs() < 1e-3);

        // Simultaneous GAS press while steering
        let (_, _, gas_r) = touch_control_rects_ex(1280.0, 720.0, cfg);
        let (s2, _) = touch.handle_touch_ex(
            2,
            TouchPhase::Started,
            gas_r.x + gas_r.w * 0.5,
            gas_r.y + gas_r.h * 0.5,
            1280.0,
            720.0,
            TopHudConfig::default(),
            cfg,
            &snap,
            MapMode::Off,
        );
        assert!(s2.analog_steer);
        assert!((s2.steer + 0.5).abs() < 1e-3);
        assert_eq!(s2.gas, 1.0);

        // Release slider finger -> steer returns to 0 while gas stays active
        let (s3, _) = touch.handle_touch_ex(
            1,
            TouchPhase::Ended,
            ox,
            oy,
            1280.0,
            720.0,
            TopHudConfig::default(),
            cfg,
            &snap,
            MapMode::Off,
        );
        assert!(!s3.analog_steer);
        assert_eq!(s3.steer, 0.0);
        assert_eq!(s3.gas, 1.0);
    }

    #[test]
    fn has_touch_interact_excludes_non_actionable_panels_and_arcade_gas() {
        let mut snap = HudSnapshot::default();
        assert!(!has_touch_interact(&snap));

        // Info kiosk (TownBoard) is read-only and has no Num+ action.
        snap.context_panel = Some(ContextPanelSnapshot::TownBoard {
            town_sort_key: 1,
            rows: Vec::new(),
        });
        assert!(!has_touch_interact(&snap));

        // Roadside trailer hitches via TRAIL, not Num+.
        snap.context_panel = Some(ContextPanelSnapshot::RoadsidePresent {
            present_id: 7,
            is_trailer: true,
            cargo_name: "Trailer".to_owned(),
            illegal_name: None,
            destination: "Dest".to_owned(),
            reward: 100,
            duration_secs: 60,
            weight_tons: 10.0,
            volume_m3: 20.0,
            fragility_pct: 0,
        });
        assert!(!has_touch_interact(&snap));

        // Roadside cargo present IS actionable via Num+.
        snap.context_panel = Some(ContextPanelSnapshot::RoadsidePresent {
            present_id: 8,
            is_trailer: false,
            cargo_name: "Cargo".to_owned(),
            illegal_name: None,
            destination: "Dest".to_owned(),
            reward: 100,
            duration_secs: 60,
            weight_tons: 5.0,
            volume_m3: 10.0,
            fragility_pct: 0,
        });
        assert!(has_touch_interact(&snap));

        // Stopped at gas station: actionable in Sim, not in Arcade mode.
        snap.context_panel = None;
        snap.gas_station.in_gas_zone = true;
        snap.gas_station.stopped = true;
        snap.arcade_mode = true;
        assert!(!has_touch_interact(&snap));
        snap.arcade_mode = false;
        assert!(has_touch_interact(&snap));
    }
}
