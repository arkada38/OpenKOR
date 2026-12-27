#![forbid(unsafe_code)]
//! Pure-Rust headless UI domain crate (`openkor-ui`, Stage `4d-2b`).
//!
//! Provides retail localization (`MessTable` / `mess.txt`), named retail `.txr`/`.msk`
//! asset draw lists, retail 4-state widgets & tooltips, 1:1 retail front-end/loading/ESC
//! menus (`LOAD.RES`, `COMMON/ind16.RES`, `COMMON/esc16.RES`), 1:1 retail in-game HUD/side
//! panels/map (`Heli_Dash_Draw`, `Hud_DrawOverlays`, `Hud_DrawLights`, `Map_Draw`), economy
//! dialogs, `dev_menu`, and unified keyboard/mouse/gamepad/Android touch input routing.
//!
//! Strictly headless: zero GPU, audio, windowing, or FFI dependencies.

pub mod achievements;
pub mod controller;
pub mod dev_menu;
pub mod draw_list;
pub mod economy;
pub mod hud;
pub mod input;
pub mod menus;
pub mod mess;
pub mod openkor_settings;
pub mod widgets;

pub use achievements::{
    ACHIEVEMENTS_INI_PATH, AchievementId, AchievementStatId, AchievementStore,
    AchievementSyncEvent, AchievementToast, AchievementToastView, AchievementTracker,
    TOAST_FADE_OUT_SECS, TOAST_HOLD_SECS, TOAST_SLIDE_IN_SECS, TOAST_TOTAL_SECS,
    draw_achievement_toast,
};
pub use controller::UiController;
pub use dev_menu::{
    DevBookmark, DevMenuState, DevMenuTab, MAX_RENDER_DEBUG_TILES, RenderDebugView,
    render_debug_mask_tiles,
};
pub use draw_list::{
    LogicalCanvas, TextAlign, TextBaseline, UiColor, UiDrawCmd, UiDrawList, UiFontId, UiImageRef,
    UiPackId, UiRect, letterbox_4x3, normalize_res_asset_name,
};
pub use economy::{
    CB_TRUCK_MASK_PREFIXES, CbTargetSnapshot, CbVehicleOrderSnapshot, EconomyDialog, EndGameMode,
    ExchangeDriverRow, ExchangeScreenSnapshot, GasStationSnapshot, ServiceScreenSnapshot,
    icon_digital_bytes,
};
pub use hud::{
    ActiveOrderHud, CarListRow, ContextPanelSnapshot, DevCatalogRow, DevClusterLightStats,
    DevLightInspectRow, DevProjectedLabel, DevProjectedLine, DevRenderOverrides, DevScenarioBanner,
    FramePhaseBreakdown, FrameProfileSnapshot, GpuTimelineSpan, HudLightsData, HudSnapshot,
    HudState, MapMode, MapObstacle, MapPresentKind, MapPresentMarker, MapRoadSegment,
    MapServiceKind, MapServiceNode, MapTownMarker, MapVehicleMarker, NoticeCardSnapshot,
    PassProfileRow, PassTimingEntry, PhotoModeOverlay, ProfileScopeSample, ProfileTrackId,
    ProfilerHudMode, ProfilerResourceStats, PromptKeyBindings, RadioPagerState, ReplayHudSnapshot,
    ScoreRow, SideMirrorOverlay, TopDashBarLayout, TopHudConfig, TownBoardRow, bind_key_hints,
    draw_car_list_rows, draw_hud, top_dash_bar_layout_ex,
};
pub use input::{
    GamepadNav, MultiplayerStartOptions, ReplayCommand, SinglePlayerStartOptions,
    TOUCH_MAX_SAFE_INSET_PX, TouchContextButton, TouchDrawerButton, TouchDriveState,
    TouchGearButton, TouchHudConfig, TouchHudHit, TouchPhase, TouchQuickButton, TouchSteerMode,
    UiAction, UiInputEvent, UiKey, UiMouseButton, UiMovieMode, UiOptions, VirtualTouchControls,
    active_context_buttons, has_touch_bottom_prompt, has_touch_interact, touch_boost_rects,
    touch_boost_rects_ex, touch_bottom_prompt_rect, touch_context_button_rects,
    touch_control_rects, touch_control_rects_ex, touch_drawer_layout, touch_gear_rects_ex,
    touch_minimap_rect, touch_pager_rect, touch_quick_button_rects, touch_quick_button_rects_ex,
    touch_slider_half_travel, touch_slider_zone,
};
pub use menus::{
    CMD_CANCEL, CMD_CONTROLS, CMD_DEMO, CMD_DRIVER, CMD_ESC_911, CMD_ESC_CONTROLS, CMD_ESC_EXITSYS,
    CMD_ESC_GRAPHICS, CMD_ESC_MAIN, CMD_ESC_RESTART, CMD_ESC_SAVE, CMD_ESC_SOUND, CMD_EXIT,
    CMD_GRAPHICS, CMD_LOAD_SAVE, CMD_MULTIPLAYER, CMD_NEW_GAME, CMD_RECORDS, CMD_SINGLE_PLAYER,
    CONTROLS_GRID_ROWS, DEFAULT_GAMEPAD_KEYS, DEFAULT_RETAIL_KEYS, DriverFocus, EscLeaveTarget,
    GFX_ROW_COUNT, GFX_VISIBLE_ROWS, MP_VEHICLE_MASK_NAMES, MenuPointerState, MpPopupKind,
    OpenKorGraphicsOrigin, RecordsFocus, SaveEntry, SaveThumbnailPreview, SinglePlayerFocus,
    UiScreen, esc_sidebar_transform, list_pl1_drivers, list_pl1_saves, list_replays,
    read_pl1_avatar, vk_to_retail_key_name,
};
pub use mess::{MessEntry, MessTable};
pub use openkor_settings::{
    CAB_INERTIA_PCT_DEFAULT, CAB_INERTIA_PCT_MAX, CAB_INERTIA_PRESETS_PCT, DRAW_DISTANCE_PCT_MAX,
    DRAW_DISTANCE_PCT_MIN, DRAW_DISTANCE_PRESETS_PCT, FPS_CAP_PRESETS, GraphicsPreset,
    MAP_ICON_SCALE_PCT_MAX, MAP_ICON_SCALE_PCT_MIN, MAP_ICON_SCALE_PRESETS_PCT,
    MAP_LINE_WIDTH_PCT_MAX, MAP_LINE_WIDTH_PCT_MIN, MAP_LINE_WIDTH_PRESETS_PCT,
    MOUSE_LOOK_SENS_PCT_MAX, MOUSE_LOOK_SENS_PCT_MIN, MOUSE_LOOK_SENS_PRESETS_PCT,
    OPENKOR_INI_PATH, OpenKorCliShadow, OpenKorSettings, RENDER_SCALE_PCT_AUTO,
    RENDER_SCALE_PCT_MAX, RENDER_SCALE_PCT_MIN, RENDER_SCALE_PRESETS_PCT, ReflectionQuality,
    STEERING_WHEEL_DEG_DEFAULT, STEERING_WHEEL_DEG_PRESETS, ShadowQuality,
    ZOOM_XPYRAMID_CENTI_DEFAULT, ZOOM_XPYRAMID_CENTI_MAX, ZOOM_XPYRAMID_CENTI_MIN,
    clamp_msaa_to_supported, fps_cap_label, msaa_label, normalize_msaa_samples,
    normalize_steering_wheel_deg, step_preset_u32, step_supported_msaa,
};
pub use widgets::{
    ButtonAssetExt, CursorContext, HeldListScroll, HeldSliderArrow, ListPressResult,
    ListScrollSkin, RetailButtonKind, RetailButtonSpec, RetailEditBox, RetailListBox,
    RetailSliderSpec, SliderPressResult, TooltipTracker, draw_retail_cursor,
};
