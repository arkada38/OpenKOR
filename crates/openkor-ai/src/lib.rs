#![forbid(unsafe_code)]

//! Pure-Rust headless AI domain crate for Hard Truck 2: King of the Road (`OpenKOR`).
//!
//! - [`ids`]: Deterministic `Ord` newtype entity handles (`PlayerId`, `TownId`, `OrderId`,
//!   `VehicleId`, `RoomId`, `CargoId`) with fail-closed `Option<Self> <-> i32` (`-1` sentinel)
//!   conversions.
//! - [`host`]: Thin [`AiHost`] trait seam isolating engine/truck/HUD interactions from AI logic,
//!   plus a headless [`NullAiHost`] implementation.
//! - [`orders`]: Retail-parity cargo order construction, valuation, pay, pricing, margin
//!   validation, route-duration calculation, and template initialization.
//! - [`drivers`]: Pure driver/cargo economy, player summary flags, licence scheduling,
//!   deadlines, and retail-parity route-destination [`Waypoint`] list operations.
//! - [`net`]: Deterministic multiplayer station table, load balancing, foreign-flag handling,
//!   and AI network message validation.
//! - [`saveload`]: Bounds-checked little-endian `.pl1` `XAI` save-chunk codecs, retail
//!   `rebase_time`, and legacy-recovering `read_player_name`.

pub mod drivers;
pub mod host;
pub mod ids;
pub mod net;
pub mod orders;
pub mod saveload;
pub mod spatial;
pub mod world;

pub(crate) use openkor_math::{eq_or_unordered, ge_or_unordered, le_or_unordered, lt_or_unordered};

pub use drivers::{
    CARGO_ITEM_SLOTS, DRIVER_CARGO_FACTOR_SCALE, DRIVER_LOAD_BASE_SCALE, DRIVER_LOAD_RATING_SCALE,
    PLAYER_FLAG_DEADLINE, PLAYER_FLAG_DRIVER_DEADLINE, PLAYER_FLAG_FOREIGN, PLAYER_FLAG_HAS_BOSS,
    PLAYER_FLAG_HAS_CARGO_OR_ROUTE, PLAYER_FLAG_HAS_HIRED, PLAYER_FLAG_HUMAN_VEHICLE_FLAG1,
    PLAYER_FLAG_LISTED, PLAYER_FLAG_RACING, PLAYER_KIND_HUMAN, PlayerCargoFlagState,
    PlayerFlagInputs, VEHICLE_DEPRECIATION_FLAG1, VEHICLE_DEPRECIATION_FLAG2, VEHICLE_FLAG_FLAG1,
    VEHICLE_FLAG_FLAG2, VEHICLE_PROFIT_VALUE_SCALE, Waypoint, WaypointList, cargo_items_value,
    driver_cargo_factor, driver_load, driver_set_deadline, player_cargo_value,
    player_clear_deadline, player_expire_licences, player_expire_licences_in_place,
    player_licence_time_left_in_place, player_pop_licence, player_pop_licence_in_place,
    player_profit, player_set_deadline, player_update_flags, waypoint_same_place,
    waypoints_remove_id_in_place, waypoints_remove_node_in_place,
    waypoints_sort_and_compact_retail,
};
pub use host::{AiAchievementSignal, AiDiagnostic, AiHost, FinishEventInfo, NullAiHost};
pub use ids::{CargoId, OrderId, PlayerId, RoomId, TownId, VehicleId};
pub use net::{
    NET_MSG_MAX, NET_MSG_MIN, NET_MSG_NEW_PLAYER, NET_MSG_PLAYER_STATE, NET_MSG_SET_HOST,
    NET_PROTOCOL_VERSION, NetDiagnostic, NetMachine, NetMachineTable, NetMessageKind,
    StationAssignment, apply_foreign_flag, classify_net_message, is_compatible_net_version,
    should_finish_racing_on_sync, should_retire_on_join,
};
pub use orders::{
    CargoSpec, DEFAULT_ORDER_DURATION, HEAVY_VEHICLE_RATE, LIGHT_VEHICLE_RATE, MAX_ORDER_VALUE,
    MIN_ORDER_MARGIN, ORDER_KIND_NONE, ORDER_KIND_SPECIAL, ORDER_KIND_STANDARD, OrderDiagnostic,
    OrderMarginResult, OrderPricingConfig, OrderRecord, OrderTemplate, order_calc_route_price,
    order_full_value, order_init_from_template, order_margin, order_pay, order_pay_total,
    order_set_price, order_value, vehicle_pricing_rate,
};
pub use saveload::{
    AmbushChunk, AmbushFlagsWire, CgltWire, ChunkHeaderWire, DriverRecWire, GiltChunk,
    GiltTailWire, GlobalsChunk, GlobalsTail, NblkChunk, ORDER_HEAD_WIRE_SIZE, ObstacleChunk,
    OrderNodeWire, OrderWire, PlayerBody, PlayerChunk, PlayerXWire, PlydSubchunk, PresentChunk,
    PresentHeaderWire, PresentSubchunk, RETAIL_GLBL_VERSION, RboxChunk, RoadChunk, RouteEntryWire,
    SaveLoadError, SblkChunk, ServiceSlotWire, TotlSection, TotlStream, TownChunk, TownNodeWire,
    WaypointWire, is_non_empty_player_ref, read_player_name, read_position_wire, rebase_time,
    write_position_wire,
};
pub use spatial::{
    PlayerRouteRef, PlayerSpatialDiag, PlayerSpatialTarget, RoomPositionMode,
    advance_player_position, find_player_position_on_trajectory,
    find_player_position_on_trajectory2, orientation_smoothed_for_player,
    orientation_smoothed_for_player_f32, right_direction_for_player, room_position_id,
};
pub use world::{
    AiLoadPhase, AiLoadPhaseProgress, AiLoadStepResult, AiStartGameStepper, AiWorld, StartGameError,
};
