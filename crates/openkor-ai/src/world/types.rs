//! Typed pure-Rust domain entity structs owned by [`crate::world::AiWorld`].
//!
//! All collections use deterministic `Vec` or `BTreeMap` storage (no randomized
//! hash iteration), UTF-8 strings, and zero C++/VC6 memory-layout assumptions.

use openkor_math::DVec3;
use openkor_road::{Filter1, Filter2, PositionId};

use crate::ids::{PlayerId, TownId};
use crate::saveload::{
    DriverRecWire, GiltChunk, OrderNodeWire, OrderWire, RouteEntryWire, ServiceSlotWire,
    WaypointWire,
};

/// Default ambush activation threshold (`1.0e28`, exact retail bits `(790565505, 1170221031)`).
pub const DEFAULT_AMBUSH_DISTANCE: f64 =
    f64::from_bits(((1_170_221_031u64) << 32) | 790_565_505u64);

/// Fixed number of service resource slots on every service station and driver vehicle.
pub const SERVICE_SLOT_COUNT: usize = 19;

/// Fixed number of player-kind slots in world configuration and counters (`0..12`).
pub const PLAYER_KIND_SLOTS: usize = 12;

/// Fixed number of company logo flags tracked per game (`0..8`).
pub const LOGO_SLOTS: usize = 8;

/// Reference to a player by resolved [`PlayerId`] and/or serialized name (`AiRec16WithVec`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PlayerRef {
    pub id: Option<PlayerId>,
    pub name: Option<String>,
}

impl PlayerRef {
    /// Creates an unresolved reference carrying an optional name.
    #[must_use]
    pub fn from_name(name: Option<String>) -> Self {
        Self { id: None, name }
    }
}

/// Cardinal direction used by road node events and ambushes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum CardinalDir {
    #[default]
    All = 0,
    North = 1,
    South = 2,
    East = 3,
    West = 4,
}

impl CardinalDir {
    /// Unit direction vector in retail world coordinates (`NORTH=(0,1,0)`, `EAST=(1,0,0)`).
    #[must_use]
    pub const fn unit_vec(self) -> DVec3 {
        match self {
            Self::All => DVec3::ZERO,
            Self::North => DVec3::new(0.0, 1.0, 0.0),
            Self::South => DVec3::new(0.0, -1.0, 0.0),
            Self::East => DVec3::new(1.0, 0.0, 0.0),
            Self::West => DVec3::new(-1.0, 0.0, 0.0),
        }
    }
}

/// Trigger category of a road node event (`nodeevent`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum NodeEventKind {
    #[default]
    Unconditional = 0,
    StateBorder = 16,
}

/// Road node trigger metadata attached via `mod_*.sch` `(nodeevent ...)` entries.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeEvent {
    pub kind: NodeEventKind,
    pub dir: CardinalDir,
    pub dir_vec: DVec3,
    pub name: String,
    pub last_trigger_time: f64,
}

/// Lockstep sidecar metadata aligned 1:1 with `RoadNetwork::nodes`.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeMeta {
    pub name: String,
    pub mat: [f64; 12],
    pub has_mat: bool,
    pub town_id: Option<TownId>,
    pub parking_id: Option<usize>,
    pub side: i32,
    pub slot: i32,
    pub event: Option<NodeEvent>,
}

impl Default for NodeMeta {
    fn default() -> Self {
        Self {
            name: String::new(),
            mat: openkor_script::way::DEFAULT_NODE_MAT,
            has_mat: false,
            town_id: None,
            parking_id: None,
            side: -1,
            slot: -1,
            event: None,
        }
    }
}

/// Scene switch reference shared by obstacles, people switches, and ambushes (`AiSwitch`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SwitchBinding {
    pub module_idx: Option<usize>,
    pub switch_name: String,
    pub value: bool,
}

/// Order template node installed in a town entry slot or a present (`AiOrderNode32` / `OrderNodeWire`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct OrderTemplateNode {
    pub cargo_id: u32,
    pub illegal_cargo_id: u32,
    pub disguised_cargo_id: u32,
    pub dest_town: u32,
    pub timestamp: f64,
    pub duration: f64,
    pub reserved0: u32,
    pub reserved1: u32,
}

impl OrderTemplateNode {
    /// Converts from a decoded [`OrderNodeWire`], preserving `reserved0`/`reserved1`.
    #[must_use]
    pub const fn from_wire(w: OrderNodeWire) -> Self {
        Self {
            cargo_id: w.f0,
            illegal_cargo_id: w.f4,
            disguised_cargo_id: w.f8,
            dest_town: w.f12,
            timestamp: w.f16,
            duration: w.f24,
            reserved0: w.reserved0,
            reserved1: w.reserved1,
        }
    }

    /// Converts to [`OrderNodeWire`] for serialization.
    #[must_use]
    pub const fn to_wire(&self) -> OrderNodeWire {
        OrderNodeWire {
            f0: self.cargo_id,
            f4: self.illegal_cargo_id,
            f8: self.disguised_cargo_id,
            f12: self.dest_town,
            f16: self.timestamp,
            f24: self.duration,
            reserved0: self.reserved0,
            reserved1: self.reserved1,
        }
    }
}

/// Single loading/unloading bay entry within a [`Town`] (`AiTownEntry16`).
#[derive(Debug, Clone, PartialEq)]
pub struct TownEntry {
    pub node_id: i32,
    pub flags: u32,
    pub slot0: Option<OrderTemplateNode>,
    pub slot1: Option<OrderTemplateNode>,
}

impl Default for TownEntry {
    fn default() -> Self {
        Self {
            node_id: -1,
            flags: 0,
            slot0: None,
            slot1: None,
        }
    }
}

/// Town / warehouse entity parsed from `mod_*.sch` `(town ...)` (`AiTown`).
#[derive(Debug, Clone, PartialEq)]
pub struct Town {
    pub name: String,
    pub title: String,
    pub sort_key: i32,
    pub entries: Vec<TownEntry>,
    /// Indices into `AiWorld::merchandise` (`vec40` populated via `Merch_IndexOf`).
    pub merchandise_ids: Vec<i32>,
    /// Distance/cost table to all towns (`Towns_Costs`).
    pub town_costs: Vec<f64>,
    pub unload_node: i32,
    pub primary_node: i32,
    pub special_nodes: [Vec<i32>; 2],
    pub extra_i96: i32,
    pub linked_ambushes: Vec<usize>,
}

impl Default for Town {
    fn default() -> Self {
        Self {
            name: String::new(),
            title: String::new(),
            sort_key: -1,
            entries: Vec::new(),
            merchandise_ids: Vec::new(),
            town_costs: Vec::new(),
            unload_node: -1,
            primary_node: -1,
            special_nodes: [Vec::new(), Vec::new()],
            extra_i96: 0,
            linked_ambushes: Vec::new(),
        }
    }
}

/// Individual parking / market / dealer stall slot (`AiRec36`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParkingSlot {
    pub node_id: i32,
    pub flags: u32,
    pub occupant: Option<PlayerId>,
    pub location: String,
    /// Vehicle descriptor indices available in this slot's assortment (`AiRec36::items`).
    pub assortment: Vec<usize>,
}

impl Default for ParkingSlot {
    fn default() -> Self {
        Self {
            node_id: -1,
            flags: 0,
            occupant: None,
            location: String::new(),
            assortment: Vec::new(),
        }
    }
}

/// Parking / dealer / market area parsed from `mod_*.sch` `(parking ...)` (`AiParking`).
#[derive(Debug, Clone, PartialEq)]
pub struct Parking {
    pub name: String,
    pub title: String,
    pub sort_key: i32,
    pub slots: Vec<ParkingSlot>,
    pub occupied_count: i32,
    pub assortment_cap: f64,
    pub anchor_pos: DVec3,
}

impl Default for Parking {
    fn default() -> Self {
        Self {
            name: String::new(),
            title: String::new(),
            sort_key: -1,
            slots: Vec::new(),
            occupied_count: 0,
            assortment_cap: 4.0,
            anchor_pos: DVec3::ZERO,
        }
    }
}

/// Single upgrade/repair slot in a service station (`AiServiceSlot`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ServiceSlot {
    pub flags: u32,
    pub rate: f64,
}

impl Default for ServiceSlot {
    fn default() -> Self {
        Self {
            flags: 0,
            rate: 1.0,
        }
    }
}

/// Service station parsed from `mod_*.sch` `(service ...)` (`AiService`).
#[derive(Debug, Clone, PartialEq)]
pub struct Service {
    pub slots: [ServiceSlot; SERVICE_SLOT_COUNT],
    pub name: String,
    pub title: String,
    pub sort_key: i32,
    pub node_id: i32,
    pub pos: DVec3,
    pub extra_ints: Vec<i32>,
}

impl Default for Service {
    fn default() -> Self {
        Self {
            slots: [ServiceSlot::default(); SERVICE_SLOT_COUNT],
            name: String::new(),
            title: String::new(),
            sort_key: 0,
            node_id: -1,
            pos: DVec3::ZERO,
            extra_ints: Vec::new(),
        }
    }
}

/// Road obstacle parsed from `mod_*.sch` `(obstacle ...)` (`AiObstacle`).
#[derive(Debug, Clone, PartialEq)]
pub struct Obstacle {
    pub name: String,
    pub switch: SwitchBinding,
    pub node_a: i32,
    pub node_b: i32,
    pub road_id: i32,
    pub pos: DVec3,
    pub text_a: String,
    pub text_b: String,
    pub extra_nodes: Vec<i32>,
}

impl Default for Obstacle {
    fn default() -> Self {
        Self {
            name: String::new(),
            switch: SwitchBinding::default(),
            node_a: -1,
            node_b: -1,
            road_id: -1,
            pos: DVec3::ZERO,
            text_a: String::new(),
            text_b: String::new(),
            extra_nodes: Vec::new(),
        }
    }
}

/// Weather/daylight gating mode for ambient roadside people switches (`AiPeopleRec::kind32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum PeopleKind {
    #[default]
    Unknown = 0,
    Unconditional = 1,
    DayOnly = 2,
    GoodWeather = 3,
    DayGoodWeather = 4,
}

/// Ambient people switch parsed from `mod_*.sch` `(people ...)` (`AiPeopleRec`).
#[derive(Debug, Clone, PartialEq)]
pub struct PeopleSwitch {
    pub name: String,
    pub switch: SwitchBinding,
    pub kind: PeopleKind,
    pub chance: f64,
}

/// Ambush faction (`MAFIA` = 1, `POLICE` = 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum AmbushKind {
    #[default]
    Unknown = 0,
    Mafia = 1,
    Police = 2,
}

/// Police/mafia ambush site parsed from `mod_*.sch` `(ambush ...)` (`AiAmbush`).
#[derive(Debug, Clone, PartialEq)]
pub struct Ambush {
    pub name: String,
    pub switch: SwitchBinding,
    pub kind: AmbushKind,
    pub node_id: i32,
    pub pos: DVec3,
    pub dir: CardinalDir,
    pub dir_vec: DVec3,
    pub allowed_levels: Vec<i32>,
    pub assigned_player: PlayerRef,
    pub road_pos: PositionId,
    pub oriented_pos: PositionId,
    pub linked_ambush_names: Vec<String>,
    pub linked_ambush_ids: Vec<usize>,
    pub distance_limit: f64,
    pub active_flag: u8,
}

impl Default for Ambush {
    fn default() -> Self {
        Self {
            name: String::new(),
            switch: SwitchBinding::default(),
            kind: AmbushKind::Unknown,
            node_id: -1,
            pos: DVec3::ZERO,
            dir: CardinalDir::All,
            dir_vec: DVec3::ZERO,
            allowed_levels: Vec::new(),
            assigned_player: PlayerRef::default(),
            road_pos: PositionId::nowhere(),
            oriented_pos: PositionId::nowhere(),
            linked_ambush_names: Vec::new(),
            linked_ambush_ids: Vec::new(),
            distance_limit: DEFAULT_AMBUSH_DISTANCE,
            active_flag: 0,
        }
    }
}

/// Commodity catalog entry parsed from `merchandise.sch` (`AiRec104`).
#[derive(Debug, Clone, PartialEq)]
pub struct Merchandise {
    pub id: String,
    pub weight_per_unit: f64,
    pub volume_per_unit: f64,
    pub base_price: f64,
    pub max_price: f64,
    pub flags: u32,
    pub fragility: f64,
    pub category: i32,
    pub price_scale: f64,
    pub display_name: String,
}

impl Default for Merchandise {
    fn default() -> Self {
        Self {
            id: String::new(),
            weight_per_unit: 0.0,
            volume_per_unit: 0.0,
            base_price: 0.0,
            max_price: 0.0,
            flags: 0,
            fragility: 0.0,
            category: 0,
            price_scale: 1.0,
            display_name: String::new(),
        }
    }
}

/// Single `(label, factor)` option inside a [`ResourceEntry`].
#[derive(Debug, Clone, PartialEq)]
pub struct ResourceOption {
    pub label: String,
    pub factor: f64,
}

/// Service resource entry parsed from `restable.sch` (`AiRec24c`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ResourceEntry {
    pub id: String,
    pub options: Vec<ResourceOption>,
}

/// Vehicle chassis class in `evehicles.sch` (`AiVehicleDescr::i32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum VehicleClass {
    #[default]
    Unknown = -1,
    Car = 1,
    Lorry = 2,
    Tractor = 3,
    Semitrailer = 4,
}

/// Vehicle descriptor parsed from `evehicles.sch` (`AiVehicleDescr`).
#[derive(Debug, Clone, PartialEq)]
pub struct VehicleDescr {
    pub index: i32,
    pub extra_i4: i32,
    pub id: String,
    pub tech_name: String,
    pub class: VehicleClass,
    pub allowed_kinds: Vec<i32>,
    pub weight_param: f64,
    pub value_param: f64,
    pub tech_type_idx: i32,
    pub owner_kind: i32,
    pub display_name: String,
    pub trailer_id_names: Vec<String>,
    pub trailer_indices: Vec<i32>,
    pub active_count: i32,
    pub cost_ratio: f64,
    /// True for modular vehicles (`buyable = true`) orderable via CB Radio at any dealer
    /// regardless of that dealer's rolled assortment. Retail vehicles leave this `false`.
    pub is_mod_buyable: bool,
    /// True when this vehicle may enter AI traffic queues, dealer assortments, and random
    /// AI spawns. Retail vehicles default to `true`; modular vehicles default to `false`
    /// unless `[ECONOMY] ai_traffic = true` so `world_rng` stays 100% vanilla.
    pub allow_ai_traffic: bool,
}

impl Default for VehicleDescr {
    fn default() -> Self {
        Self {
            index: -1,
            extra_i4: 0,
            id: String::new(),
            tech_name: String::new(),
            class: VehicleClass::Unknown,
            allowed_kinds: Vec::new(),
            weight_param: 0.0,
            value_param: 0.0,
            tech_type_idx: -1,
            owner_kind: -1,
            display_name: String::new(),
            trailer_id_names: Vec::new(),
            trailer_indices: Vec::new(),
            active_count: 0,
            cost_ratio: 1.0,
            is_mod_buyable: false,
            allow_ai_traffic: true,
        }
    }
}

/// Roadside prop/trashbox category in `etrashboxes.sch` (`AiTrashbox::i28`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum TrashboxKind {
    #[default]
    Unknown = -1,
    Parked = 1,
    Fuel = 2,
    Container = 3,
    Roadwork = 4,
}

/// Roadside trashbox descriptor parsed from optional `etrashboxes.sch` (`AiTrashbox`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrashboxDescr {
    pub id: String,
    pub model_name: String,
    pub kind: TrashboxKind,
    pub model_idx: i32,
    pub variant: i32,
    pub active_count: i32,
}

impl Default for TrashboxDescr {
    fn default() -> Self {
        Self {
            id: String::new(),
            model_name: String::new(),
            kind: TrashboxKind::Unknown,
            model_idx: -1,
            variant: -1,
            active_count: 0,
        }
    }
}

/// Driver gender in `names.sch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum DriverSex {
    #[default]
    Unknown = 0,
    Male = 1,
    Female = 2,
}

/// Driver role in `names.sch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum DriverRole {
    #[default]
    Unknown = 0,
    Trucker = 1,
    Mafia = 2,
    Police = 3,
}

/// Driver roster entry parsed from `names.sch` (`AiNameRec`).
#[derive(Debug, Clone, PartialEq)]
pub struct NameEntry {
    pub name: String,
    pub sex: DriverSex,
    pub role: DriverRole,
    pub portrait_id: i32,
    pub rank_id: i32,
    pub active_primary_count: i32,
    pub active_secondary_count: i32,
    pub skill_a: f64,
    pub skill_b: f64,
}

impl Default for NameEntry {
    fn default() -> Self {
        Self {
            name: String::new(),
            sex: DriverSex::Unknown,
            role: DriverRole::Unknown,
            portrait_id: 0,
            rank_id: 0,
            active_primary_count: 0,
            active_secondary_count: 0,
            skill_a: 1.0,
            skill_b: 1.0,
        }
    }
}

/// Registered module name entry (`w_registry68d0c8` / `AiReg24`).
#[derive(Debug, Clone, PartialEq)]
pub struct ModuleRecord {
    pub name: String,
    pub index: i32,
    pub total_len: f64,
}

/// Active cargo order carried by a driver vehicle or trailer present (`AiOrderEntry`).
#[derive(Debug, Clone, PartialEq)]
pub struct PlayerOrder {
    pub cargo_id: i32,
    pub dest_town: i32,
    pub src_town: i32,
    pub pos: PositionId,
    pub quantity: f64,
    pub price: f64,
    pub remaining_fraction: f64,
    pub deadline: f64,
    pub created: f64,
    pub route_duration: f64,
    pub order_kind: i32,
    pub route_cost: f64,
    pub player_refs: Vec<PlayerRef>,
    pub ref_count: u32,
    /// Secondary/illegal merchandise index (`oe->i4`, `-1` if legal).
    pub slot_a: i32,
    /// Disguised merchandise display index (`oe->i8`, `-1` if none).
    pub slot_b: i32,
    /// Runtime guilt-detection flag (`oe->i136`, `-1` before rolled, not serialized).
    pub seen_flag: i32,
}

impl PlayerOrder {
    /// Decodes a runtime order from [`OrderWire`], applying retail `is_non_empty_player_ref`
    /// filtering to `player_refs` (`NamedRecs_Load`).
    #[must_use]
    pub fn from_wire(w: OrderWire) -> Self {
        let player_refs = w
            .player_refs
            .into_iter()
            .filter(|name| crate::saveload::is_non_empty_player_ref(name.as_deref()))
            .map(PlayerRef::from_name)
            .collect();
        Self {
            cargo_id: w.cargo_id,
            dest_town: w.dest_town,
            src_town: w.src_town,
            pos: w.pos,
            quantity: w.quantity,
            price: w.price,
            remaining_fraction: w.remaining_fraction,
            deadline: w.deadline,
            created: w.created,
            route_duration: w.route_duration,
            order_kind: w.order_kind,
            route_cost: w.route_cost,
            player_refs,
            ref_count: w.ref_count,
            slot_a: w.slot_a,
            slot_b: w.slot_b,
            seen_flag: -1,
        }
    }

    /// Serializes this order back to [`OrderWire`], resolving player names via `lookup_name`.
    #[must_use]
    pub fn to_wire(&self, lookup_name: impl Fn(PlayerId) -> Option<String>) -> OrderWire {
        let player_refs = self
            .player_refs
            .iter()
            .map(|r| r.id.and_then(&lookup_name))
            .collect();
        OrderWire {
            cargo_id: self.cargo_id,
            dest_town: self.dest_town,
            src_town: self.src_town,
            pos: self.pos,
            quantity: self.quantity,
            price: self.price,
            remaining_fraction: self.remaining_fraction,
            deadline: self.deadline,
            created: self.created,
            route_duration: self.route_duration,
            order_kind: self.order_kind,
            route_cost: self.route_cost,
            player_refs,
            ref_count: self.ref_count,
            slot_a: self.slot_a,
            slot_b: self.slot_b,
        }
    }
}

/// Owned tractor/truck or semitrailer cargo/service record (`AiDriverRec48`).
#[derive(Debug, Clone, PartialEq)]
pub struct DriverVehicle {
    pub vehicle_descr_idx: i32,
    pub id0: u32,
    pub slots: Vec<ServiceSlotWire>,
    pub orders: Vec<PlayerOrder>,
    pub flags40: u32,
}

impl Default for DriverVehicle {
    fn default() -> Self {
        Self {
            vehicle_descr_idx: -1,
            id0: u32::MAX,
            slots: vec![ServiceSlotWire { dw0: 0, d8: 1.0 }; SERVICE_SLOT_COUNT],
            orders: Vec::new(),
            flags40: 0,
        }
    }
}

impl DriverVehicle {
    /// Decodes a runtime vehicle record from [`DriverRecWire`].
    #[must_use]
    pub fn from_wire(w: DriverRecWire) -> Self {
        Self {
            vehicle_descr_idx: w.vehicle_b as i32,
            id0: w.id0,
            slots: w.slots,
            orders: w.orders.into_iter().map(PlayerOrder::from_wire).collect(),
            flags40: w.flags40,
        }
    }

    /// Serializes this vehicle record to [`DriverRecWire`].
    #[must_use]
    pub fn to_wire(&self, lookup_name: impl Fn(PlayerId) -> Option<String>) -> DriverRecWire {
        let vehicle_id = self.vehicle_descr_idx as u32;
        DriverRecWire {
            vehicle_a: vehicle_id,
            vehicle_b: vehicle_id,
            id0: self.id0,
            slots: self.slots.clone(),
            orders: self
                .orders
                .iter()
                .map(|o| o.to_wire(&lookup_name))
                .collect(),
            flags40: self.flags40,
        }
    }
}

/// Roadside pickup / stray trailer / special cargo present (`AiPresent112`).
#[derive(Debug, Clone, PartialEq)]
pub struct Present {
    pub id: u32,
    pub category_flags: u32,
    pub state_flags: u32,
    pub aux_f12: u32,
    pub aux_f16: u32,
    pub node_id: i32,
    pub pos: DVec3,
    pub road_pos: PositionId,
    pub created_time: f64,
    pub active_flag: u8,
    pub trashbox_idx: i32,
    pub order_node: Option<OrderTemplateNode>,
    pub vehicle: Option<DriverVehicle>,
}

impl Default for Present {
    fn default() -> Self {
        Self {
            id: 0,
            category_flags: u32::MAX,
            state_flags: 0,
            aux_f12: u32::MAX,
            aux_f16: u32::MAX,
            node_id: -1,
            pos: DVec3::ZERO,
            road_pos: PositionId::nowhere(),
            created_time: f64::MAX,
            active_flag: 0,
            trashbox_idx: -1,
            order_node: None,
            vehicle: None,
        }
    }
}

/// Police guilt / chasing / violation state embedded in [`Player`] (`GiltChunk`).
pub type PlayerLawState = GiltChunk;

/// Owned AI or human player entity (`AiPlayer`).
#[derive(Debug, Clone, PartialEq)]
pub struct Player {
    pub id: PlayerId,
    pub name: String,
    pub recovered_legacy_name: bool,
    pub display_name: Option<String>,
    pub kind: i32,
    pub flags: u32,
    pub state: i32,
    pub vr_id: i32,
    pub place_id: i32,
    pub pos: PositionId,
    pub world_pos: DVec3,
    pub last_valid_pos: PositionId,
    pub deal_time: f64,
    pub parking_id: i32,
    pub parking_slot: i32,
    pub aux_dw120: u32,
    pub aux_dw124: u32,
    pub money: f64,
    pub law: PlayerLawState,
    pub reserved24: [u8; 24],
    pub d280: f64,
    pub d288: f64,
    pub d296: f64,
    pub target_speed: f64,
    pub smoothed_speed: f64,
    pub vel: DVec3,
    /// Long-horizon speed filter (`filter368`, serialized in `SBLK::filter368`).
    pub filter368: Filter2,
    /// Short-horizon speed filter (`filter408`, runtime-only).
    pub filter408: Filter2,
    /// Curve/obstacle slowdown filter (`filter448`, runtime-only).
    pub filter448: Filter2,
    pub listed_flag: u8,
    pub d496: f64,
    pub flag_504: u8,
    pub flag_505: u8,
    pub dw516: u32,
    pub dw520: u32,
    pub last_reported_place: i32,
    pub dw528: u32,
    pub d536: f64,
    pub transform: [f64; 12],
    pub dw652: u32,
    pub nav_angle: f64,
    /// Navigator steering filter (`filter664`, runtime-only).
    pub filter664: Filter2,
    pub nav_hysteresis: f64,
    pub dw712: u32,
    pub dw716: u32,
    pub dw720: u32,
    /// Rating/load smoothing filter (`filter728`, serialized in `SBLK::filter728`).
    pub filter728: Filter1,
    pub d752: f64,
    pub rating: f64,
    pub team_cost: f64,
    pub b776: u8,
    pub b777: u8,
    pub d784: f64,
    pub d800: f64,
    /// Competitor retrace-toward-human flag (`b840`/`c840`, set to `i % 3 == 0` in `add_competitor`).
    pub b840: bool,
    pub d856: f64,
    pub b792: bool,
    pub dirty_sync: bool,
    pub last_synced_flags: u32,
    pub last_synced_state: i32,
    pub current_road_slot: i32,
    pub last_nav_sign: i32,
    pub licences: Vec<f64>,
    /// Deviation DEV-025: whether the singleplayer license-win clip (`trw.bne`) has already played
    /// in this playthrough (persisted in `SBLK::reserved24[0..8]`).
    pub licence_movie_shown: bool,
    pub logo_idx: i32,
    pub hired_drivers: Vec<PlayerRef>,
    /// Per-player iteration cursor backing `Player_FirstEntry` / `Player_NextEntry`.
    pub hired_iter_idx: usize,
    pub boss: PlayerRef,
    pub hired_rate: f64,
    pub primary_vehicle: Option<DriverVehicle>,
    pub trailer_vehicle: Option<DriverVehicle>,
    pub route_targets: Vec<RouteEntryWire>,
    pub hops: Vec<WaypointWire>,
    pub alt_hops: Vec<WaypointWire>,
    pub bounds_box: [f64; 6],
    /// Road edge ID currently tracked by `bounds_box` (`dw936`, `-1` when unset).
    pub bounds_road_id: i32,
    pub created_time: f64,
    pub cargo_value_ema: f64,
    pub chased_player: Option<PlayerId>,
    pub b968: bool,
    pub d976: f64,
    pub market_class: Option<usize>,
    pub room_id: i32,
    pub module_id: i32,
}

impl Player {
    /// Creates a default player with the given stable [`PlayerId`] and name (`Player_Construct`).
    #[must_use]
    pub fn new(id: PlayerId, name: impl Into<String>) -> Self {
        let mut filter368 = Filter2::new();
        filter368.set_response(f64::from_bits((1_058_682_594u64 << 32) | 3_944_497_965u64));
        let mut filter408 = Filter2::new();
        filter408.set_response(f64::from_bits((1_062_232_653u64 << 32) | 3_539_053_052u64));
        filter408.set(0.0);
        let mut filter448 = Filter2::new();
        filter448.set_response(f64::from_bits((1_065_646_817u64 << 32) | 1_202_590_843u64));
        filter448.set(1.0);
        let mut filter664 = Filter2::new();
        filter664.set_response(0.25);
        filter664.set(0.0);
        let mut filter728 = Filter1::new();
        filter728.reset();
        filter728.set_length(256);
        filter728.set(2.0);

        Self {
            id,
            name: name.into(),
            recovered_legacy_name: false,
            display_name: None,
            kind: -1,
            flags: 0,
            state: 0,
            vr_id: -1,
            place_id: -1,
            pos: PositionId::nowhere(),
            world_pos: DVec3::ZERO,
            last_valid_pos: PositionId::nowhere(),
            deal_time: f64::MAX,
            parking_id: -1,
            parking_slot: 0,
            aux_dw120: u32::MAX,
            aux_dw124: u32::MAX,
            money: 0.0,
            law: PlayerLawState::default(),
            reserved24: [0; 24],
            d280: 0.0,
            d288: 0.0,
            d296: 0.0,
            target_speed: 20.0,
            smoothed_speed: 0.0,
            vel: DVec3::ZERO,
            filter368,
            filter408,
            filter448,
            listed_flag: 0,
            d496: 0.0,
            flag_504: 0,
            flag_505: 0,
            dw516: 0,
            dw520: 0,
            last_reported_place: -1,
            dw528: 0,
            d536: 0.0,
            transform: [0.0; 12],
            dw652: 0,
            nav_angle: 0.0,
            filter664,
            nav_hysteresis: 0.0,
            dw712: 0,
            dw716: 0,
            dw720: 0,
            filter728,
            d752: 0.0,
            rating: 0.0,
            team_cost: 0.0,
            b776: 0,
            b777: 0,
            d784: 0.0,
            d800: 0.0,
            b840: false,
            d856: 1000.0,
            b792: false,
            dirty_sync: true,
            last_synced_flags: 0,
            last_synced_state: 0,
            current_road_slot: 4096,
            last_nav_sign: -1,
            licences: Vec::new(),
            licence_movie_shown: false,
            logo_idx: -1,
            hired_drivers: Vec::new(),
            hired_iter_idx: 0,
            boss: PlayerRef::default(),
            hired_rate: 0.0,
            primary_vehicle: None,
            trailer_vehicle: None,
            route_targets: Vec::new(),
            hops: Vec::new(),
            alt_hops: Vec::new(),
            bounds_box: [0.0; 6],
            bounds_road_id: -1,
            created_time: 0.0,
            cargo_value_ema: 10_000.0,
            chased_player: None,
            b968: true,
            d976: 1000.0,
            market_class: None,
            room_id: -1,
            module_id: -1,
        }
    }

    /// True if this player is a local (non-foreign) human player (`kind == 1 && (flags & 256) == 0`).
    #[must_use]
    pub const fn is_local_human(&self) -> bool {
        self.kind == 1 && (self.flags & 256) == 0
    }

    /// Active cargo book (`trailer_vehicle` first when valid, else `primary_vehicle` when valid).
    #[must_use]
    pub fn active_orders(&self) -> Option<&[PlayerOrder]> {
        if let Some(t) = self.trailer_vehicle.as_ref()
            && t.vehicle_descr_idx != -1
        {
            return Some(&t.orders);
        }
        if let Some(p) = self.primary_vehicle.as_ref()
            && p.vehicle_descr_idx != -1
        {
            return Some(&p.orders);
        }
        None
    }

    /// Mutable active cargo book (`trailer_vehicle` first when valid, else `primary_vehicle` when valid).
    pub fn active_orders_mut(&mut self) -> Option<&mut Vec<PlayerOrder>> {
        if self
            .trailer_vehicle
            .as_ref()
            .is_some_and(|t| t.vehicle_descr_idx != -1)
        {
            return self.trailer_vehicle.as_mut().map(|t| &mut t.orders);
        }
        if self
            .primary_vehicle
            .as_ref()
            .is_some_and(|p| p.vehicle_descr_idx != -1)
        {
            return self.primary_vehicle.as_mut().map(|p| &mut p.orders);
        }
        None
    }

    /// Active world position (`transform[9..12]` when bit 0 of `flags` is set, else `world_pos`).
    #[must_use]
    pub fn live_pos(&self) -> DVec3 {
        if (self.flags & 1) != 0 {
            DVec3::new(self.transform[9], self.transform[10], self.transform[11])
        } else {
            self.world_pos
        }
    }

    /// Recomputes derived summary flag bits in `self.flags` (`Player_UpdateFlags`).
    pub fn refresh_flags(&mut self) {
        let has_first_goods = self
            .active_orders()
            .is_some_and(|orders| !orders.is_empty());
        let has_hops = !self.hops.is_empty();
        let cargo = self.primary_vehicle.as_ref().map(|drv| {
            let slot8_kind = if has_first_goods || has_hops {
                drv.slots.get(8).map_or(0, |s| s.dw0 as i32)
            } else {
                0
            };
            crate::drivers::PlayerCargoFlagState {
                slot8_kind,
                flags: drv.flags40,
            }
        });
        let inputs = crate::drivers::PlayerFlagInputs {
            listed: self.listed_flag != 0,
            has_boss: self.boss.id.is_some(),
            has_hired: !self.hired_drivers.is_empty(),
            has_first_goods,
            has_hops,
            player_kind: self.kind,
            cargo_state: cargo,
        };
        self.flags = crate::drivers::player_update_flags(self.flags, inputs);
    }
}

/// Market hiring-class counters (`g_68ced0[0..3]`, `AiMarketClass`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MarketClassState {
    pub class_id: i32,
    pub parked_count: i32,
    pub target_count: i32,
    pub busy_count: i32,
}

/// Pre-built vehicle spawn queues populated by `build_vehicle_queues` (`AiVehicleQueues` / `g_68cbf8`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct VehicleQueues {
    /// Kind-2 AI trucker vehicle indices (`vec24`).
    pub ai_truckers: Vec<usize>,
    /// Interleaved car/truck indices (`vec84`).
    pub interleaved: Vec<usize>,
    /// Shuffled kind-7/8/2 traffic indices (`vec96`).
    pub traffic_pool: Vec<usize>,
    /// Shuffled copy of `interleaved` (`vec108`).
    pub shuffled_pool: Vec<usize>,
}

/// Single scripted player spawn descriptor parsed from `game.cnf` (`Ai_CreatePlayerDescr`).
#[derive(Debug, Clone, PartialEq)]
pub struct PlayerDescrSpec {
    pub vehicle_name: String,
    pub owner: i32,
    pub pos: DVec3,
}

/// World configuration parsed from `game.cnf` (`g_68cf28[0..12]` and `g_68a840[0..12]`).
#[derive(Debug, Clone, PartialEq)]
pub struct WorldSettings {
    pub counts: [i32; PLAYER_KIND_SLOTS],
    pub kind_params: [Vec<PlayerDescrSpec>; PLAYER_KIND_SLOTS],
    pub traffic_density: i32,
    pub human_truck_name: String,
    pub human_owner: i32,
}

impl Default for WorldSettings {
    fn default() -> Self {
        let mut counts = [0i32; PLAYER_KIND_SLOTS];
        counts[1] = 1;
        counts[2] = 8;
        counts[5] = 3;
        counts[6] = 3;
        counts[7] = 0;
        counts[8] = 50;
        counts[9] = 150;
        Self {
            counts,
            kind_params: core::array::from_fn(|_| Vec::new()),
            traffic_density: 0,
            human_truck_name: "RenaultL".to_owned(),
            human_owner: 0,
        }
    }
}

/// Parameters passed to `prepare_start_game` / `finalize_start_game` (`AiStartSettings`).
#[derive(Debug, Clone, PartialEq)]
pub struct StartGameSettings {
    pub traffic_scale: f64,
    pub human_vehicle_key: Option<String>,
    pub driver_name: String,
    pub start_key: i32,
    pub jeep_mode: bool,
}

impl Default for StartGameSettings {
    fn default() -> Self {
        Self {
            traffic_scale: 1.0,
            human_vehicle_key: None,
            driver_name: "DRIVER".to_owned(),
            start_key: 1,
            jeep_mode: false,
        }
    }
}

/// Serialized and runtime AI world global counters/timers (`GLBL` + `Ai_Reset`).
#[derive(Debug, Clone, PartialEq)]
pub struct WorldGlobals {
    pub world_loaded: bool,
    pub network_mode: bool,
    pub is_host: bool,
    pub scenario: i32,
    pub saved_now: f64,
    pub last_speed_time: f64,
    pub last_police_time: f64,
    pub last_human_load_time: f64,
    pub last_event_time: f64,
    pub obstacle_next_time: f64,
    pub d6d8: f64,
    pub d190: f64,
    pub start_time: f64,
    pub next_race_time: f64,
    pub race_interval: f64,
    pub start_money: f64,
    pub start_pos: DVec3,
    pub traffic_scale: f64,
    pub jeep_mode: bool,
    pub start_key: i32,
    pub allow_kind7: bool,
    pub first_start_flag: bool,
    pub dealers_parked: i32,
    pub dealers_target: i32,
    pub dealers_busy: i32,
    pub cars_total: i32,
    pub vehicles_avg_ratio: f64,
    pub active_hired_bosses: i32,
    pub i158: i32,
    pub i15c: i32,
    pub i160: i32,
    pub i164: i32,
    pub b168: u8,
    pub i6e0: i32,
    pub d6a0: f64,
    pub d6f8: f64,
    pub d710: f64,
    pub i66c700: i32,
    pub load_tick: i32,
    pub load_radius: f64,
    pub load_done: i32,
    pub load_flag_66c60a: bool,
    pub load_i68d134: i32,
    pub load_near: i32,
    pub present_limits: [i32; 5],
    pub present_counts: [i32; 5],
    pub market_classes: [MarketClassState; 3],
    pub kind_counts: [i32; PLAYER_KIND_SLOTS],
    pub kind_ids_a: Vec<i32>,
    pub logo_flags: Vec<i32>,
    pub last_glbl_version: u32,
}

impl Default for WorldGlobals {
    fn default() -> Self {
        let mut market_classes = [MarketClassState::default(); 3];
        market_classes[1].class_id = 1;
        market_classes[2].class_id = 2;
        Self {
            world_loaded: false,
            network_mode: false,
            is_host: true,
            scenario: 0,
            saved_now: 0.0,
            last_speed_time: 0.0,
            last_police_time: 0.0,
            last_human_load_time: -2048.0,
            last_event_time: 0.0,
            obstacle_next_time: 0.0,
            d6d8: f64::MAX,
            d190: 0.0,
            start_time: 0.0,
            next_race_time: 0.0,
            race_interval: 600.0,
            start_money: 40000.0,
            start_pos: DVec3::ZERO,
            traffic_scale: 1.0,
            jeep_mode: false,
            start_key: 1,
            allow_kind7: false,
            first_start_flag: true,
            dealers_parked: 0,
            dealers_target: 0,
            dealers_busy: 0,
            cars_total: 0,
            vehicles_avg_ratio: 0.0,
            active_hired_bosses: 0,
            i158: 0,
            i15c: 0,
            i160: 3,
            i164: 0,
            b168: 0,
            i6e0: 3,
            d6a0: 20.0,
            d6f8: 300.0,
            d710: 0.51,
            i66c700: 7,
            load_tick: 200,
            load_radius: 0.0,
            load_done: 0,
            load_flag_66c60a: true,
            load_i68d134: 0,
            load_near: 0,
            present_limits: [2, 5, 5, 5, 5],
            present_counts: [0; 5],
            market_classes,
            kind_counts: [0; PLAYER_KIND_SLOTS],
            kind_ids_a: vec![0; PLAYER_KIND_SLOTS],
            logo_flags: vec![0; LOGO_SLOTS],
            last_glbl_version: crate::saveload::RETAIL_GLBL_VERSION,
        }
    }
}

// ---------------------------------------------------------------------------
// Typed pure-Rust simulation query output structs (replacing C++ raw buffers)

/// Cargo order details returned by `get_order_info*` and `get_player_order_info` (`AiOrderInfo`).
#[derive(Debug, Clone, PartialEq)]
pub struct OrderInfo {
    pub cargo_id: i32,
    pub quantity: f64,
    pub pos: PositionId,
    pub dest_town: i32,
    pub cargo_name: String,
    pub illegal_name: Option<String>,
    pub src_town_title: String,
    pub dest_town_title: String,
    pub pay_base: f64,
    pub pay_margin: f64,
    pub route_duration: f64,
    pub load_weight: f64,
    pub load_volume: f64,
    pub fragility: f64,
    pub time_left: f64,
    pub integrity: f64,
    pub valid: bool,
}

impl Default for OrderInfo {
    fn default() -> Self {
        Self {
            cargo_id: -1,
            quantity: 0.0,
            pos: PositionId::nowhere(),
            dest_town: -1,
            cargo_name: String::new(),
            illegal_name: None,
            src_town_title: String::new(),
            dest_town_title: String::new(),
            pay_base: 0.0,
            pay_margin: 0.0,
            route_duration: 0.0,
            load_weight: 0.0,
            load_volume: 0.0,
            fragility: 0.0,
            time_left: 0.0,
            integrity: 1.0,
            valid: false,
        }
    }
}

/// Town summary + order list returned by `get_order_list` / `get_town_info` (`AiOrderList`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct OrderListInfo {
    pub title: String,
    pub sort_key: i32,
    pub pos: [f32; 3],
    pub extra_i96: i32,
    pub orders: Vec<OrderInfo>,
}

/// Alias matching `Ai_GetTownInfo` (`TownInfo` == `AiOrderList`).
pub type TownInfo = OrderListInfo;

/// Merchandise properties returned by `get_merchandise_properties` (`AiMerchProps`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MerchandiseProperties {
    pub name: String,
    pub category: i32,
    pub flags: u32,
    pub weight_per_unit: f64,
    pub volume_per_unit: f64,
    pub fragility: f64,
}

/// Parking / dealer / hire stall details returned by `get_parking_info` (`AiParkingInfo`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ParkingInfo {
    pub parking_sort_key: i32,
    pub point_idx: i32,
    pub node_id: i32,
    pub occupant: Option<PlayerId>,
    pub vehicle_display_name: Option<String>,
    pub vehicle_price: f64,
    pub vehicle_profit: f64,
    pub vehicle_value_param: f64,
    pub hire_cost: f64,
    pub flags: u32,
}

/// Service station details returned by `service_info` (`Service_Info`).
#[derive(Debug, Clone, PartialEq)]
pub struct ServiceInfo {
    pub sort_key: i32,
    pub node_id: i32,
    pub pos: [f32; 3],
    pub slots: [ServiceSlot; SERVICE_SLOT_COUNT],
}

/// Road obstacle details returned by `get_obstacle_info` (`AiObstacleInfo`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ObstacleInfo {
    pub pos: [f32; 3],
    pub active: bool,
}

/// Roadside present/pickup details returned by `get_present_data` (`AiPresentData`).
#[derive(Debug, Clone, PartialEq)]
pub struct PresentDataInfo {
    pub state_flags: u32,
    pub matrix: [f32; 12],
    pub pos: [f32; 3],
    pub module_name: String,
    pub room_name: String,
    pub room_id: i32,
    pub module_id: i32,
    pub order_info: OrderInfo,
    pub tech_type_idx: i32,
    pub owner_kind_or_variant: i32,
}

impl Default for PresentDataInfo {
    fn default() -> Self {
        Self {
            state_flags: 0,
            matrix: [0.0; 12],
            pos: [0.0; 3],
            module_name: String::new(),
            room_name: String::new(),
            room_id: -1,
            module_id: -1,
            order_info: OrderInfo::default(),
            tech_type_idx: -1,
            owner_kind_or_variant: -1,
        }
    }
}

/// Prepared vehicle order details returned by `prepare_vehicle_order` (`AiVehicleOrderRec`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct VehicleOrderInfo {
    pub vehicle_display_name: String,
    pub base_price: f64,
    pub weight_param: f64,
    pub value_param: f64,
    pub order_fee: f64,
    pub location: String,
    pub node_id: i32,
    pub parking_idx: usize,
    pub slot_idx: usize,
    pub used_flag: bool,
}

/// Player UI/HUD snapshot returned by `get_player_data` (`AiPlayerData`).
#[derive(Debug, Clone, PartialEq)]
pub struct PlayerDataInfo {
    pub flags: u32,
    pub kind: i32,
    pub primary_tech_type: i32,
    pub primary_owner_kind: i32,
    pub primary_display_name: Option<String>,
    pub trailer_tech_type: i32,
    pub trailer_owner_kind: i32,
    pub trailer_display_name: Option<String>,
    pub vr_id: i32,
    pub money: f64,
    pub display_name: String,
    pub licence_count: usize,
    pub licence_time_left: f64,
    pub logo_idx: i32,
    pub place_a: i32,
    pub place_b: i32,
    pub hired_count: usize,
    pub dw652: i32,
    pub hired_progress: f64,
    pub d536: f64,
    pub rating: f64,
    pub team_cost: f64,
    pub time_left: f64,
    pub elapsed_time: f64,
    pub has_active_job: bool,
    pub capital: f64,
    pub virtual_capital: f64,
    pub speed: f64,
    pub max_load_volume: f64,
    pub max_load_weight: f64,
    pub place_rank: i32,
}

impl Default for PlayerDataInfo {
    fn default() -> Self {
        Self {
            flags: 0,
            kind: -1,
            primary_tech_type: -1,
            primary_owner_kind: 0,
            primary_display_name: None,
            trailer_tech_type: -1,
            trailer_owner_kind: 0,
            trailer_display_name: None,
            vr_id: -1,
            money: 0.0,
            display_name: String::new(),
            licence_count: 0,
            licence_time_left: 0.0,
            logo_idx: -1,
            place_a: 0,
            place_b: 0,
            hired_count: 0,
            dw652: 0,
            hired_progress: 0.0,
            d536: 0.0,
            rating: 0.0,
            team_cost: 0.0,
            time_left: 0.0,
            elapsed_time: 0.0,
            has_active_job: false,
            capital: 0.0,
            virtual_capital: 0.0,
            speed: 0.0,
            max_load_volume: 0.0,
            max_load_weight: 0.0,
            place_rank: 1,
        }
    }
}
