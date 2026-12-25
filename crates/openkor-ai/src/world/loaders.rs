//! VFS-backed Scheme catalog loaders (`ms.sch`, `vd.sch`, `names.sch`,
//! `merchandise.sch`, `restable.sch`, `evehicles.sch`, optional `etrashboxes.sch`),
//! `game.cnf`, sorted `mod_*.sch` world loaders, exact 2003 SGI introsort, and
//! retail post-load world passes.

use std::collections::BTreeMap;

use openkor_math::DVec3;
use openkor_road::{
    EdgeEndpoints, PositionId, PositionRouteHost, ROUTE_UNKNOWN, RoadDiag, RoadError,
    RoadGraphHost, RoadNetwork, SpatialDiag, SubtractiveRng, node_cost_best, road_between,
};
use openkor_script::{Datum, ascii_cmp_nocase, ascii_eq_nocase, read_datum_from_bytes};
use openkor_vfs::{Vfs, VfsError, normalize_separators, wildcard_match_nocase};

use crate::host::{AiDiagnostic, AiHost};
use crate::ids::TownId;
use crate::world::roads::join_vfs_path;
use crate::world::types::{
    Ambush, AmbushKind, CardinalDir, DriverRole, DriverSex, Merchandise, NameEntry, NodeEvent,
    NodeEventKind, Obstacle, Parking, ParkingSlot, PeopleKind, PeopleSwitch, PlayerDescrSpec,
    ResourceEntry, ResourceOption, SERVICE_SLOT_COUNT, Service, SwitchBinding, Town, TownEntry,
    TrashboxDescr, TrashboxKind, VehicleClass, VehicleDescr, VehicleQueues, WorldGlobals,
    WorldSettings,
};
use crate::{eq_or_unordered, ge_or_unordered, le_or_unordered, lt_or_unordered};

/// Retail `Markets_FillAssortments` height-closeness multiplier (`g_64b900`).
const MARKET_ASSORTMENT_SCALE: f64 = 4_545.454_545_454_546;

/// Retail `Ai_BuildVehicleQueues` interleave ratio multiplier (`g_64b888`).
const VEHICLE_QUEUE_RATIO_SCALE: f64 = 0.952_380_952_380_952_3;

/// Retail `Weighted_Pick` scale (`g_64b6d8` = `1e-6`).
const WEIGHTED_PICK_SCALE: f64 = 1e-6;

/// Typed error returned when a required VFS world/catalog file cannot be read.
#[derive(Debug)]
pub enum WorldLoadError {
    Vfs { path: String, err: VfsError },
}

impl core::fmt::Display for WorldLoadError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Vfs { path, err } => write!(f, "VFS error reading '{path}': {err}"),
        }
    }
}

impl std::error::Error for WorldLoadError {}

// ---------------------------------------------------------------------------
// Spatial diagnostic bridge & RoadGraphHost adapter for Towns_Costs

pub(crate) fn emit_spatial_diag(host: &mut dyn AiHost, diag: SpatialDiag) {
    match diag {
        SpatialDiag::InvalidPositionId { line, pos } => {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                line,
                "Invalid id",
                "PositionId",
                crate::world::economy::format_position_id(pos),
            ));
        }
        SpatialDiag::InvalidPositionBounds { line } => {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                line,
                "Invalid Position Id",
                "",
                "",
            ));
        }
        SpatialDiag::InvalidRoomId { line, room } => {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                line,
                "Invalid id",
                "RoomId",
                format!("({room})"),
            ));
        }
        SpatialDiag::InternalError {
            code,
            line,
            message,
        } => {
            host.on_diagnostic(AiDiagnostic::new(0, code, line, message, "", ""));
        }
        SpatialDiag::Graph(g) => match g {
            RoadDiag::InvalidNodeId { line, id } => {
                host.on_diagnostic(AiDiagnostic::new(
                    33,
                    100,
                    line,
                    "Invalid id",
                    "NodeId",
                    format!("({id})"),
                ));
            }
            RoadDiag::InvalidRoadId { line, id } => {
                host.on_diagnostic(AiDiagnostic::new(
                    33,
                    100,
                    line,
                    "Invalid id",
                    "RoadId",
                    format!("({id})"),
                ));
            }
            RoadDiag::InvalidPosition { line, pos } => {
                host.on_diagnostic(AiDiagnostic::new(
                    33,
                    100,
                    line,
                    "Invalid id",
                    "PositionId",
                    crate::world::economy::format_position_id(pos),
                ));
            }
            RoadDiag::MissingRoadBetween { node_a, node_b } => {
                host.on_diagnostic(AiDiagnostic::new(
                    0,
                    100,
                    0,
                    "Missing road between nodes",
                    format!("{node_a}"),
                    format!("{node_b}"),
                ));
            }
        },
        SpatialDiag::DumpHopsRequested => {}
    }
}

/// Adapts a [`RoadNetwork`] + lazy per-node route tables into [`RoadGraphHost`].
pub(crate) struct NetworkRouteAdapter<'a> {
    pub road_net: &'a RoadNetwork,
    pub route_tables: &'a mut [Vec<Vec<u8>>; 2],
    pub host: &'a mut dyn AiHost,
}

impl RoadGraphHost for NetworkRouteAdapter<'_> {
    fn node_count(&self) -> u32 {
        self.road_net.node_count()
    }

    fn node_edge_count(&self, node: i32, dir: usize) -> u32 {
        let Some(n) = (node >= 0)
            .then(|| self.road_net.nodes.get(node as usize))
            .flatten()
        else {
            return 0;
        };
        let list = if dir == 0 { &n.edges_out } else { &n.edges_in };
        list.len() as u32
    }

    fn node_edge_at(&self, node: i32, dir: usize, slot: u32) -> i32 {
        let Some(n) = (node >= 0)
            .then(|| self.road_net.nodes.get(node as usize))
            .flatten()
        else {
            return -1;
        };
        let list = if dir == 0 { &n.edges_out } else { &n.edges_in };
        list.get(slot as usize).copied().unwrap_or(-1)
    }

    fn edge_endpoints(&self, edge: i32) -> EdgeEndpoints {
        let Some(e) = (edge >= 0)
            .then(|| self.road_net.edges.get(edge as usize))
            .flatten()
        else {
            return EdgeEndpoints {
                from_node: -1,
                to_node: -1,
            };
        };
        EdgeEndpoints {
            from_node: e.from_node,
            to_node: e.to_node,
        }
    }

    fn route_table_get(&self, node: i32, side: usize, target: i32) -> u8 {
        if node < 0 || target < 0 || side >= 2 {
            return ROUTE_UNKNOWN;
        }
        self.route_tables[side]
            .get(node as usize)
            .and_then(|row| row.get(target as usize))
            .copied()
            .unwrap_or(ROUTE_UNKNOWN)
    }

    fn route_table_set(&mut self, node: i32, side: usize, target: i32, code: u8) {
        if node < 0 || target < 0 || side >= 2 {
            return;
        }
        let n_nodes = self.road_net.nodes.len();
        let ni = node as usize;
        let ti = target as usize;
        if ni >= n_nodes || ti >= n_nodes {
            return;
        }
        if self.route_tables[side].len() < n_nodes {
            self.route_tables[side].resize_with(n_nodes, Vec::new);
        }
        let row = &mut self.route_tables[side][ni];
        if row.len() < n_nodes {
            row.resize(n_nodes, ROUTE_UNKNOWN);
        }
        row[ti] = code;
    }

    fn edge_cost(&mut self, side: usize, edge: i32, dir: usize) -> f64 {
        self.road_net.edge_cost(side as i32, edge, dir as i32)
    }

    fn report_error(&mut self, err: RoadError) {
        self.host.on_diagnostic(AiDiagnostic::new(
            0,
            err.level(),
            err.line(),
            err.message(),
            "",
            "",
        ));
    }
}

impl PositionRouteHost for NetworkRouteAdapter<'_> {
    fn edge_priced_length(&mut self, side: usize, edge: i32, a: PositionId, b: PositionId) -> f64 {
        let host = &mut *self.host;
        self.road_net
            .edge_priced_length(side as i32, edge, a, b, |d| emit_spatial_diag(host, d))
    }

    fn edge_distance_between(&mut self, edge: i32, a: PositionId, b: PositionId) -> f64 {
        let host = &mut *self.host;
        self.road_net
            .distance_between(edge, a, b, |d| emit_spatial_diag(host, d))
    }
}

// ---------------------------------------------------------------------------
// Scheme Datum traversal helpers

fn as_pair(d: &Datum) -> Option<(&Datum, &Datum)> {
    match d {
        Datum::Pair(pair) => Some((&pair.0, &pair.1)),
        _ => None,
    }
}

fn list_elements(mut d: &Datum) -> Vec<&Datum> {
    let mut out = Vec::new();
    while let Some((car, cdr)) = as_pair(d) {
        out.push(car);
        d = cdr;
    }
    out
}

fn list_nth(d: &Datum, mut n: usize) -> Option<&Datum> {
    let mut cur = d;
    while let Some((car, cdr)) = as_pair(cur) {
        if n == 0 {
            return Some(car);
        }
        n -= 1;
        cur = cdr;
    }
    None
}

fn datum_str(d: &Datum) -> Option<&str> {
    match d {
        Datum::String(s) => Some(s.as_str()),
        _ => None,
    }
}

fn datum_sym(d: &Datum) -> Option<&str> {
    match d {
        Datum::Symbol(s) => Some(s.as_str()),
        _ => None,
    }
}

fn datum_text(d: &Datum) -> Option<&str> {
    match d {
        Datum::String(s) | Datum::Symbol(s) => Some(s.as_str()),
        _ => None,
    }
}

fn datum_f64(d: &Datum) -> Option<f64> {
    match d {
        Datum::Number(n) => Some(n.re),
        _ => None,
    }
}

fn datum_i32(d: &Datum) -> Option<i32> {
    match d {
        Datum::Number(n) => Some(n.to_i32_trunc()),
        _ => None,
    }
}

fn head_is_symbol(list: &Datum, expected: &str) -> bool {
    as_pair(list).is_some_and(|(car, _)| car.is_symbol_named(expected))
}

/// Reads a single Scheme datum from `vfs` at `path`; emits retail line `open_line` diagnostic
/// on missing file when `open_line != 0`, or returns `Ok(None)` silently when `open_line == 0`.
fn read_scheme_file_vfs(
    vfs: &dyn Vfs,
    path: &str,
    display_name: &str,
    open_line: i32,
    host: &mut dyn AiHost,
) -> Option<Datum> {
    match vfs.read(path) {
        Ok(bytes) => {
            let (datum, _diags) = read_datum_from_bytes(&bytes);
            Some(datum)
        }
        Err(_) => {
            if open_line != 0 {
                host.on_diagnostic(AiDiagnostic::new(
                    23,
                    100,
                    open_line,
                    "Cannot open",
                    display_name,
                    "",
                ));
            }
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Root catalog loaders (`ms.sch`, `vd.sch`, `names.sch`, `merchandise.sch`,
// `restable.sch`, `evehicles.sch`, `etrashboxes.sch`)

/// Parses an association list of dotted pairs `((SYM . "text") ...)` (`ms.sch` / `vd.sch`).
#[must_use]
pub fn parse_assoc_strings(datum: &Datum) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for item in list_elements(datum) {
        if let Some((car, cdr)) = as_pair(item)
            && let (Some(k), Some(v)) = (datum_text(car), datum_str(cdr))
        {
            out.push((k.to_owned(), v.to_owned()));
        }
    }
    out
}

/// Loads `ms.sch` (line 2750) or `vd.sch` (line 2765) from VFS root.
pub fn load_assoc_strings_vfs(
    vfs: &dyn Vfs,
    filename: &str,
    open_line: i32,
    host: &mut dyn AiHost,
) -> Vec<(String, String)> {
    match read_scheme_file_vfs(vfs, filename, filename, open_line, host) {
        Some(datum) => parse_assoc_strings(&datum),
        None => Vec::new(),
    }
}

/// Looks up a symbol key ASCII case-insensitively in an association list (`ms.sch` / `vd.sch`).
#[must_use]
pub fn lookup_assoc_nocase<'a>(entries: &'a [(String, String)], key: &str) -> Option<&'a str> {
    entries
        .iter()
        .find(|(k, _)| ascii_eq_nocase(k, key))
        .map(|(_, v)| v.as_str())
}

/// Parses `names.sch` entries (`Ai_LoadNames`).
pub fn parse_names(datum: &Datum, host: &mut dyn AiHost) -> Vec<NameEntry> {
    let mut out = Vec::new();
    for item in list_elements(datum) {
        if as_pair(item).is_none() {
            continue;
        }
        let elems = list_elements(item);
        let mut rec = NameEntry::default();
        if let Some(name) = elems.first().and_then(|d| datum_text(d)) {
            rec.name = name.to_owned();
        }
        if let Some(sex_d) = elems.get(1) {
            if sex_d.is_symbol_named("male") {
                rec.sex = DriverSex::Male;
            } else if sex_d.is_symbol_named("female") {
                rec.sex = DriverSex::Female;
            } else {
                host.on_diagnostic(AiDiagnostic::new(0, 1, 2802, "Unknown sex", "", ""));
            }
        }
        if let Some(role_d) = elems.get(2) {
            if role_d.is_symbol_named("trucker") {
                rec.role = DriverRole::Trucker;
            } else if role_d.is_symbol_named("police") {
                rec.role = DriverRole::Police;
            } else if role_d.is_symbol_named("mafia") {
                rec.role = DriverRole::Mafia;
            } else {
                host.on_diagnostic(AiDiagnostic::new(0, 1, 2815, "Unknown role", "", ""));
            }
        }
        if let Some(n1) = elems.get(3).and_then(|d| datum_i32(d)) {
            rec.portrait_id = n1;
        }
        if let Some(n2) = elems.get(4).and_then(|d| datum_i32(d)) {
            rec.rank_id = n2;
        }
        if let Some(pair_d) = elems.get(5)
            && let Some((a, rest)) = as_pair(pair_d)
        {
            if let Some(va) = datum_f64(a) {
                rec.skill_a = va;
            }
            if let Some((b, _)) = as_pair(rest)
                && let Some(vb) = datum_f64(b)
            {
                rec.skill_b = vb;
            }
        }
        out.push(rec);
    }
    out
}

/// Loads `names.sch` from VFS root (line 2780).
pub fn load_names_vfs(vfs: &dyn Vfs, host: &mut dyn AiHost) -> Vec<NameEntry> {
    match read_scheme_file_vfs(vfs, "names.sch", "names.sch", 2780, host) {
        Some(datum) => parse_names(&datum, host),
        None => Vec::new(),
    }
}

fn parse_merchandise_flags(d: &Datum, host: &mut dyn AiHost) -> u32 {
    if let Some(n) = datum_i32(d) {
        return n as u32;
    }
    let mut flags = 0u32;
    for elem in list_elements(d) {
        if elem.is_symbol_named("formafia") {
            flags |= 2;
        } else if elem.is_symbol_named("fuel") {
            flags |= 4;
        } else if elem.is_symbol_named("illegal") {
            flags |= 1;
        } else if elem.is_symbol_named("cars") {
            flags |= 8;
        } else if elem.is_symbol_named("trucks") {
            flags |= 16;
        } else {
            let txt = datum_text(elem).unwrap_or("");
            host.on_diagnostic(AiDiagnostic::new(
                0,
                1,
                2648,
                "Undefined merchandise flag (see merchandise.sch):",
                txt,
                "",
            ));
        }
    }
    flags
}

/// Parses `merchandise.sch` entries (`Ai_ReadMerchandise` / `Ai_ReadRecord40b920`).
pub fn parse_merchandise(datum: &Datum, host: &mut dyn AiHost) -> Vec<Merchandise> {
    let mut out = Vec::new();
    for item in list_elements(datum) {
        let elems = list_elements(item);
        if elems.is_empty() {
            continue;
        }
        let mut rec = Merchandise::default();
        if let Some(id) = elems.first().and_then(|d| datum_text(d)) {
            rec.id = id.to_owned();
        }
        // Index 1 is skipped in retail (`List_Next` twice).
        if let Some(v) = elems.get(2).and_then(|d| datum_f64(d)) {
            rec.weight_per_unit = v;
        }
        if let Some(v) = elems.get(3).and_then(|d| datum_f64(d)) {
            rec.volume_per_unit = v;
        }
        if let Some(inner) = elems.get(4) {
            // Retail calls List_Next(&l) immediately, skipping element 0 of the inner list!
            let inner_elems = list_elements(inner);
            if let Some(v) = inner_elems.get(1).and_then(|d| datum_f64(d)) {
                rec.max_price = v; // d40
            }
            if let Some(v) = inner_elems.get(2).and_then(|d| datum_f64(d)) {
                rec.base_price = v; // d32
            }
            if let Some(flag_d) = inner_elems.get(3) {
                rec.flags = parse_merchandise_flags(flag_d, host);
            }
            if let Some(v) = inner_elems.get(4).and_then(|d| datum_f64(d)) {
                rec.price_scale = v; // d80 (default 1.0)
            }
        }
        if let Some(v) = elems.get(5).and_then(|d| datum_f64(d)) {
            rec.fragility = v;
        }
        if let Some(v) = elems.get(6).and_then(|d| datum_i32(d)) {
            rec.category = v;
        }
        if let Some(s) = elems.get(7).and_then(|d| datum_text(d)) {
            rec.display_name = s.to_owned();
        }
        out.push(rec);
    }
    out
}

/// Loads `merchandise.sch` from VFS root (line 2698).
pub fn load_merchandise_vfs(vfs: &dyn Vfs, host: &mut dyn AiHost) -> Vec<Merchandise> {
    match read_scheme_file_vfs(vfs, "merchandise.sch", "merchandise.sch", 2698, host) {
        Some(datum) => parse_merchandise(&datum, host),
        None => Vec::new(),
    }
}

/// Parses `restable.sch` entries (`Ai_ReadRestable` / `Resource_FromEntry`).
#[must_use]
pub fn parse_restable(datum: &Datum) -> Vec<ResourceEntry> {
    let mut out = Vec::new();
    for item in list_elements(datum) {
        let Some((car, cdr)) = as_pair(item) else {
            continue;
        };
        let id = datum_text(car).unwrap_or("").to_owned();
        let mut options = Vec::new();
        for pair in list_elements(cdr) {
            let label = list_nth(pair, 0)
                .and_then(datum_text)
                .unwrap_or("")
                .to_owned();
            let factor = list_nth(pair, 1).and_then(datum_f64).unwrap_or(0.0);
            options.push(ResourceOption { label, factor });
        }
        out.push(ResourceEntry { id, options });
    }
    out
}

/// Loads `restable.sch` from VFS root (line 2732).
pub fn load_restable_vfs(vfs: &dyn Vfs, host: &mut dyn AiHost) -> Vec<ResourceEntry> {
    match read_scheme_file_vfs(vfs, "restable.sch", "restable.sch", 2732, host) {
        Some(datum) => parse_restable(&datum),
        None => Vec::new(),
    }
}

fn parse_player_kinds(d: &Datum, host: &mut dyn AiHost) -> Vec<i32> {
    let mut out = Vec::new();
    match d {
        Datum::Symbol(s) => {
            const KINDS: [(&str, i32); 7] = [
                ("dumb", 7),
                ("ghost", 8),
                ("dealer", 9),
                ("trucker", 2),
                ("police", 5),
                ("mafia", 6),
                ("none", 0),
            ];
            if let Some((_, val)) = KINDS.iter().find(|(k, _)| ascii_eq_nocase(s, k)) {
                out.push(*val);
            } else {
                host.on_diagnostic(AiDiagnostic::new(
                    4,
                    100,
                    12083,
                    "Unsupported type",
                    s.as_str(),
                    "",
                ));
            }
        }
        Datum::Pair(_) => {
            for elem in list_elements(d) {
                out.extend(parse_player_kinds(elem, host));
            }
        }
        _ => {}
    }
    out
}

/// Parses `evehicles.sch` entries (`Ai_LoadVehicles` / `Ai_ReadVehicle`) and resolves
/// tech type indices via `host.car_type_index_by_name` and display names via `vd_strings`.
pub fn parse_vehicles(
    datum: &Datum,
    vd_strings: &[(String, String)],
    host: &mut dyn AiHost,
) -> Vec<VehicleDescr> {
    let mut out = Vec::new();
    for item in list_elements(datum) {
        if as_pair(item).is_none() {
            host.on_diagnostic(AiDiagnostic::new(
                45,
                1,
                12229,
                "Incorrect resource format",
                "",
                "",
            ));
            continue;
        }
        let elems = list_elements(item);
        let mut rec = VehicleDescr::default();
        if let Some(id) = elems.get(1).and_then(|d| datum_text(d)) {
            rec.id = id.to_owned();
        }
        if let Some(name) = elems.get(2).and_then(|d| datum_text(d)) {
            rec.tech_name = name.to_owned();
        }
        if let Some(owner) = elems.get(3).and_then(|d| datum_i32(d)) {
            rec.owner_kind = owner;
        }
        if let Some(cls) = elems.get(4) {
            if cls.is_symbol_named("car") {
                rec.class = VehicleClass::Car;
            } else if cls.is_symbol_named("lorry") {
                rec.class = VehicleClass::Lorry;
            } else if cls.is_symbol_named("tractor") {
                rec.class = VehicleClass::Tractor;
            } else if cls.is_symbol_named("semitrailer") {
                rec.class = VehicleClass::Semitrailer;
            } else {
                let txt = datum_text(cls).unwrap_or("");
                host.on_diagnostic(AiDiagnostic::new(
                    4,
                    100,
                    12164,
                    "Unsupported type",
                    txt,
                    "",
                ));
            }
        }
        if let Some(kinds_d) = elems.get(5) {
            rec.allowed_kinds = parse_player_kinds(kinds_d, host);
        }
        if let Some(v) = elems.get(6).and_then(|d| datum_f64(d)) {
            rec.weight_param = v;
        }
        if let Some(val_d) = elems.get(7) {
            if let Some(v) = datum_f64(val_d) {
                rec.value_param = v;
            } else {
                host.on_diagnostic(AiDiagnostic::new(
                    0,
                    100,
                    12177,
                    "Возьми новый evehicles.sch !!!!!",
                    "",
                    "",
                ));
            }
        }
        if let Some(trailers_d) = elems.get(8) {
            for t in list_elements(trailers_d) {
                if let Some(sym) = datum_sym(t) {
                    rec.trailer_id_names.push(sym.to_owned());
                }
            }
        }
        if let Some(extra) = elems.get(9).and_then(|d| datum_i32(d)) {
            rec.extra_i4 = extra;
        }

        if let Some(display) = lookup_assoc_nocase(vd_strings, &rec.id) {
            rec.display_name = display.to_owned();
        } else {
            host.on_diagnostic(AiDiagnostic::new(
                35,
                1,
                2914,
                "Cannot find vehicle with id",
                &rec.id,
                "",
            ));
        }

        if let Some(tech_idx) = host.car_type_index_by_name(&rec.tech_name) {
            rec.tech_type_idx = tech_idx as i32;
        } else {
            host.on_diagnostic(AiDiagnostic::new(
                43,
                100,
                12247,
                "No such vehicle in tech file:",
                &rec.tech_name,
                "",
            ));
        }

        rec.index = out.len() as i32;
        out.push(rec);
    }
    out
}

/// Loads `evehicles.sch` from VFS root (missing emits line 12217 diagnostic).
pub fn load_vehicles_vfs(
    vfs: &dyn Vfs,
    vd_strings: &[(String, String)],
    host: &mut dyn AiHost,
) -> Vec<VehicleDescr> {
    match read_scheme_file_vfs(vfs, "evehicles.sch", "evehicles.sch", 12217, host) {
        Some(datum) => parse_vehicles(&datum, vd_strings, host),
        None => Vec::new(),
    }
}

/// Parses optional `etrashboxes.sch` entries (`Ai_LoadTrashboxes` / `Ai_ReadTrashbox`).
pub fn parse_trashboxes(datum: &Datum, host: &mut dyn AiHost) -> Vec<TrashboxDescr> {
    let mut out = Vec::new();
    for item in list_elements(datum) {
        if as_pair(item).is_none() {
            host.on_diagnostic(AiDiagnostic::new(
                45,
                1,
                12307,
                "Incorrect resource format",
                "",
                "",
            ));
            continue;
        }
        let elems = list_elements(item);
        let mut rec = TrashboxDescr::default();
        if let Some(id) = elems.get(1).and_then(|d| datum_text(d)) {
            rec.id = id.to_owned();
        }
        if let Some(model) = elems.get(2).and_then(|d| datum_text(d)) {
            rec.model_name = model.to_owned();
        }
        if let Some(variant) = elems.get(3).and_then(|d| datum_i32(d)) {
            rec.variant = variant;
        }
        if let Some(kind_d) = elems.get(4) {
            if kind_d.is_symbol_named("parked") {
                rec.kind = TrashboxKind::Parked;
            } else if kind_d.is_symbol_named("fuel") {
                rec.kind = TrashboxKind::Fuel;
            } else if kind_d.is_symbol_named("container") {
                rec.kind = TrashboxKind::Container;
            } else if kind_d.is_symbol_named("roadwork") {
                rec.kind = TrashboxKind::Roadwork;
            } else {
                let txt = datum_text(kind_d).unwrap_or("");
                host.on_diagnostic(AiDiagnostic::new(
                    4,
                    100,
                    12279,
                    "Unsupported type",
                    txt,
                    "",
                ));
            }
        }
        if let Some(idx) = host.car_model_index_by_name(&rec.model_name) {
            rec.model_idx = idx as i32;
        } else {
            host.on_diagnostic(AiDiagnostic::new(
                43,
                100,
                12325,
                "No such trashbox in tech file:",
                &rec.model_name,
                "",
            ));
        }
        out.push(rec);
    }
    out
}

/// Loads optional `etrashboxes.sch` from VFS root; returns empty silently when absent.
pub fn load_trashboxes_vfs(vfs: &dyn Vfs, host: &mut dyn AiHost) -> Vec<TrashboxDescr> {
    match read_scheme_file_vfs(vfs, "etrashboxes.sch", "etrashboxes.sch", 0, host) {
        Some(datum) => parse_trashboxes(&datum, host),
        None => Vec::new(),
    }
}

/// Resolves each vehicle's `trailer_id_names` into `trailer_indices` (`Vehicles_ResolveModels`).
pub fn vehicles_resolve_models(vehicles: &mut [VehicleDescr], host: &mut dyn AiHost) {
    let ids: Vec<String> = vehicles.iter().map(|v| v.id.clone()).collect();
    for vd in vehicles.iter_mut() {
        vd.trailer_indices.clear();
        for name in &vd.trailer_id_names {
            if let Some(pos) = ids.iter().position(|id| ascii_eq_nocase(id, name)) {
                vd.trailer_indices.push(pos as i32);
            } else {
                host.on_diagnostic(AiDiagnostic::new(
                    35,
                    1,
                    2906,
                    "Cannot find vehicle with id",
                    name,
                    "",
                ));
                vd.trailer_indices.push(ids.len() as i32);
            }
        }
    }
}

/// Evaluates `(price, load_cost)` for vehicle index `v` (`Vehicle_Costs` / `Vehicle_AddCosts`).
#[must_use]
pub fn vehicle_costs(vehicles: &[VehicleDescr], v: usize, host: &dyn AiHost) -> (f64, f64) {
    let Some(vd) = vehicles.get(v) else {
        return (0.0, 0.0);
    };
    if vd.tech_type_idx < 0 {
        return (0.0, 0.0);
    }
    let Some((base_cost, load_cost)) = host.car_type_costs(vd.tech_type_idx as usize) else {
        return (0.0, 0.0);
    };
    let price = if vd.class != VehicleClass::Semitrailer {
        base_cost
    } else {
        0.0
    };
    let load = if vd.class != VehicleClass::Tractor {
        load_cost
    } else {
        0.0
    };
    (price, load)
}

/// Computes `globals.vehicles_avg_ratio` (`Vehicles_AverageRatio`, `g_68d180`).
pub fn vehicles_average_ratio(
    vehicles: &[VehicleDescr],
    host: &dyn AiHost,
    globals: &mut WorldGlobals,
) {
    let mut count = 0i32;
    let mut sum = 0.0;
    for (i, vd) in vehicles.iter().enumerate() {
        let (a, b) = vehicle_costs(vehicles, i, host);
        if eq_or_unordered(a, 0.0) || eq_or_unordered(b, 0.0) {
            continue;
        }
        if matches!(vd.class, VehicleClass::Tractor | VehicleClass::Car) {
            continue;
        }
        let q = a / b;
        if lt_or_unordered(q, 2000.0) {
            sum += q;
            count += 1;
        }
    }
    for (i, vd) in vehicles.iter().enumerate() {
        if vd.class != VehicleClass::Tractor {
            continue;
        }
        let Some(&first_trailer) = vd.trailer_indices.first() else {
            continue;
        };
        if first_trailer < 0 || (first_trailer as usize) >= vehicles.len() {
            continue;
        }
        let (x, _) = vehicle_costs(vehicles, i, host);
        let (_, a) = vehicle_costs(vehicles, first_trailer as usize, host);
        let q = x / a;
        if lt_or_unordered(q, 2000.0) {
            sum += q;
            count += 1;
        }
    }
    globals.vehicles_avg_ratio = if count > 0 {
        sum / f64::from(count)
    } else {
        0.0
    };
}

// ---------------------------------------------------------------------------
// `game.cnf` loader (`Ai_ReadGameCnf` / `Ai_ReadSetting` / `Ai_ReadPlayerType`)

/// Parses `game.cnf` into `settings` and `globals` (`Ai_ReadGameCnf`).
pub fn parse_game_cnf(datum: &Datum, settings: &mut WorldSettings, globals: &mut WorldGlobals) {
    for pair in list_elements(datum) {
        if as_pair(pair).is_none() {
            continue;
        }
        if head_is_symbol(pair, "playertypes") {
            if let Some((_, rest)) = as_pair(pair) {
                for entry in list_elements(rest) {
                    parse_player_type(entry, settings);
                }
            }
        } else if head_is_symbol(pair, "startposition") {
            let x = list_nth(pair, 1).and_then(datum_f64).unwrap_or(0.0);
            let y = list_nth(pair, 2).and_then(datum_f64).unwrap_or(0.0);
            let z = list_nth(pair, 3).and_then(datum_f64).unwrap_or(0.0);
            globals.start_pos = DVec3::new(x, y, z);
        } else if head_is_symbol(pair, "forsale") {
            if let Some(v) = list_nth(pair, 1).and_then(datum_i32) {
                globals.market_classes[0].target_count = v;
            }
        } else if head_is_symbol(pair, "forsale_used") {
            if let Some(v) = list_nth(pair, 1).and_then(datum_i32) {
                globals.market_classes[1].target_count = v;
            }
        } else if head_is_symbol(pair, "forsale_stolen") {
            if let Some(v) = list_nth(pair, 1).and_then(datum_i32) {
                globals.market_classes[2].target_count = v;
            }
        } else if head_is_symbol(pair, "forhire") {
            if let Some(v) = list_nth(pair, 1).and_then(datum_i32) {
                globals.dealers_target = v;
            }
        } else if head_is_symbol(pair, "fuel") {
            if let Some(v) = list_nth(pair, 1).and_then(datum_i32) {
                globals.present_limits[0] = v;
            }
        } else if head_is_symbol(pair, "semitrailers") {
            if let Some(v) = list_nth(pair, 1).and_then(datum_i32) {
                globals.present_limits[1] = v;
            }
        } else if head_is_symbol(pair, "containers") {
            if let Some(v) = list_nth(pair, 1).and_then(datum_i32) {
                globals.present_limits[2] = v;
            }
        } else if head_is_symbol(pair, "missions") {
            if let Some(v) = list_nth(pair, 1).and_then(datum_i32) {
                globals.present_limits[3] = v;
            }
        } else if head_is_symbol(pair, "parkings") {
            if let Some(v) = list_nth(pair, 1).and_then(datum_i32) {
                globals.present_limits[4] = v;
            }
        } else if head_is_symbol(pair, "scenario") {
            globals.scenario = 0;
            if let Some(sym) = list_nth(pair, 1) {
                if sym.is_symbol_named("races") {
                    globals.scenario = 1;
                }
                if sym.is_symbol_named("trial") {
                    globals.scenario = 2;
                }
            }
        }
    }
    // Retail overwrites settings[7] (`dumb`) with `traffic_density` (`g_68d110`) at end of Ai_ReadGameCnf.
    settings.counts[7] = settings.traffic_density;
}

fn parse_player_descr_list(datum: Option<&Datum>) -> Vec<PlayerDescrSpec> {
    let Some(list) = datum else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in list_elements(list) {
        let Some(vehicle_name) = list_nth(item, 0).and_then(datum_str) else {
            continue;
        };
        let owner = list_nth(item, 1).and_then(datum_i32).unwrap_or(0);
        let x = list_nth(item, 2).and_then(datum_f64).unwrap_or(0.0);
        let y = list_nth(item, 3).and_then(datum_f64).unwrap_or(0.0);
        let z = list_nth(item, 4).and_then(datum_f64).unwrap_or(0.0);
        out.push(PlayerDescrSpec {
            vehicle_name: vehicle_name.to_owned(),
            owner,
            pos: DVec3::new(x, y, z),
        });
    }
    out
}

fn parse_player_type(entry: &Datum, settings: &mut WorldSettings) {
    if head_is_symbol(entry, "live") {
        if let Some(n) = list_nth(entry, 1).and_then(datum_i32) {
            settings.counts[1] = n;
        }
        if let Some(s) = list_nth(entry, 2).and_then(datum_str) {
            settings.human_truck_name = s.to_owned();
        }
        if let Some(o) = list_nth(entry, 3).and_then(datum_i32) {
            settings.human_owner = o;
        }
    }
    if head_is_symbol(entry, "aitruck") {
        if let Some(n) = list_nth(entry, 1).and_then(datum_i32) {
            settings.counts[2] = n;
        }
        settings.kind_params[2] = parse_player_descr_list(list_nth(entry, 2));
    }
    if head_is_symbol(entry, "police") {
        if let Some(n) = list_nth(entry, 1).and_then(datum_i32) {
            settings.counts[5] = n;
        }
        settings.kind_params[5] = parse_player_descr_list(list_nth(entry, 2));
    }
    if head_is_symbol(entry, "mafia") {
        if let Some(n) = list_nth(entry, 1).and_then(datum_i32) {
            settings.counts[6] = n;
        }
        settings.kind_params[6] = parse_player_descr_list(list_nth(entry, 2));
    }
    if head_is_symbol(entry, "ghost")
        && let Some(v) = list_nth(entry, 1).and_then(datum_f64)
    {
        settings.counts[8] = (v + 0.001) as i32;
    }
    if head_is_symbol(entry, "dealer")
        && let Some(v) = list_nth(entry, 1).and_then(datum_f64)
    {
        settings.counts[9] = (v + 0.001) as i32;
    }
}

/// Loads `game.cnf` from `world_dir` via `vfs` (emits line 2023 on missing file).
pub fn load_game_cnf_vfs(
    vfs: &dyn Vfs,
    world_dir: &str,
    settings: &mut WorldSettings,
    globals: &mut WorldGlobals,
    host: &mut dyn AiHost,
) {
    let path = join_vfs_path(world_dir, "game.cnf");
    if let Some(datum) = read_scheme_file_vfs(vfs, &path, "game.cnf", 2023, host) {
        parse_game_cnf(&datum, settings, globals);
    }
}

// ---------------------------------------------------------------------------
// `mod_*.sch` world loaders (`Ai_LoadWorldFiles` / `Ai_LoadWorld`)

/// Mutable references to world tables populated by `mod_*.sch` parsing.
pub struct WorldParseTarget<'a> {
    pub road_net: &'a RoadNetwork,
    pub node_meta: &'a mut [crate::world::types::NodeMeta],
    pub node_name_map: &'a BTreeMap<String, usize>,
    pub module_name_map: &'a BTreeMap<String, usize>,
    pub merchandise: &'a [Merchandise],
    pub resources: &'a [ResourceEntry],
    pub towns: &'a mut Vec<Town>,
    pub parkings: &'a mut Vec<Parking>,
    pub services: &'a mut Vec<Service>,
    pub obstacles: &'a mut Vec<Obstacle>,
    pub people: &'a mut Vec<PeopleSwitch>,
    pub ambushes: &'a mut Vec<Ambush>,
}

fn find_node_by_name(map: &BTreeMap<String, usize>, name: &str, host: &mut dyn AiHost) -> i32 {
    if let Some(&idx) = map.get(name) {
        idx as i32
    } else {
        host.on_diagnostic(AiDiagnostic::new(
            3,
            200,
            14678,
            "Node not found: ",
            name,
            "",
        ));
        -1
    }
}

fn find_module_by_name(
    map: &BTreeMap<String, usize>,
    name: &str,
    host: &mut dyn AiHost,
) -> Option<usize> {
    if let Some(&idx) = map.get(name) {
        Some(idx)
    } else {
        host.on_diagnostic(AiDiagnostic::new(
            3,
            200,
            14688,
            "Module not found: ",
            name,
            "",
        ));
        None
    }
}

fn emit_road_graph_diag(
    diag: RoadDiag,
    node_meta: &[crate::world::types::NodeMeta],
    host: &mut dyn AiHost,
) {
    match diag {
        RoadDiag::InvalidNodeId { line, id } => {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                line,
                "Invalid id",
                "NodeId",
                format!("({id})"),
            ));
        }
        RoadDiag::InvalidRoadId { line, id } => {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                line,
                "Invalid id",
                "RoadId",
                format!("({id})"),
            ));
        }
        RoadDiag::InvalidPosition { line, pos } => {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                line,
                "Invalid id",
                "PositionId",
                format!(
                    "({} {} {} {} {:x})",
                    pos.road, pos.t, pos.segment, pos.object, pos.flags
                ),
            ));
        }
        RoadDiag::MissingRoadBetween { node_a, node_b } => {
            let name_a = node_meta
                .get(node_a as usize)
                .map_or("", |m| m.name.as_str());
            let name_b = node_meta
                .get(node_b as usize)
                .map_or("", |m| m.name.as_str());
            host.on_diagnostic(AiDiagnostic::new(
                0,
                1,
                115,
                "Can node find road connecting",
                name_a,
                name_b,
            ));
        }
    }
}

fn find_merchandise_index(merchandise: &[Merchandise], id: &str, host: &mut dyn AiHost) -> i32 {
    if let Some(idx) = merchandise.iter().position(|m| ascii_eq_nocase(&m.id, id)) {
        return idx as i32;
    }
    host.on_diagnostic(AiDiagnostic::new(
        89,
        100,
        1176,
        "Cannot find a merchandize class",
        id,
        "",
    ));
    -1
}

/// Enumerates all `mod_*.sch` files in `world_dir` sorted ASCII case-insensitively.
pub fn list_world_files_vfs(
    vfs: &dyn Vfs,
    world_dir: &str,
) -> Result<(String, Vec<String>), WorldLoadError> {
    let norm = normalize_separators(world_dir);
    let mut names: Vec<String> = vfs
        .list_dir(&norm)
        .map_err(|err| WorldLoadError::Vfs {
            path: norm.clone(),
            err,
        })?
        .into_iter()
        .filter(|e| !e.is_dir && wildcard_match_nocase("mod_*.sch", &e.name))
        .map(|e| e.name)
        .collect();
    names.sort_by(|a, b| ascii_cmp_nocase(a, b));
    Ok((norm, names))
}

/// Reads and parses one `mod_*.sch` file inside already-normalized `norm_dir`.
pub fn parse_single_world_file_vfs(
    vfs: &dyn Vfs,
    norm_dir: &str,
    name: &str,
    target: &mut WorldParseTarget<'_>,
    host: &mut dyn AiHost,
) {
    let path = join_vfs_path(norm_dir, name);
    if let Some(datum) = read_scheme_file_vfs(vfs, &path, &path, 3456, host) {
        parse_world_file_datum(&datum, target, host);
    }
}

/// Loads all `mod_*.sch` files in `world_dir` sorted ASCII case-insensitively (`Ai_LoadWorldFiles`).
pub fn load_world_files_vfs(
    vfs: &dyn Vfs,
    world_dir: &str,
    target: &mut WorldParseTarget<'_>,
    host: &mut dyn AiHost,
) -> Result<(), WorldLoadError> {
    let (norm, names) = list_world_files_vfs(vfs, world_dir)?;
    for name in &names {
        parse_single_world_file_vfs(vfs, &norm, name, target, host);
    }
    Ok(())
}

/// Parses a single `mod_*.sch` file datum into `target` (`Ai_LoadWorld`).
pub fn parse_world_file_datum(
    datum: &Datum,
    target: &mut WorldParseTarget<'_>,
    host: &mut dyn AiHost,
) {
    for entry in list_elements(datum) {
        if head_is_symbol(entry, "town") {
            let town = parse_town(entry, target, host);
            target.towns.push(town);
        } else if head_is_symbol(entry, "parking") {
            let pk = parse_parking(entry, target, host);
            target.parkings.push(pk);
        } else if head_is_symbol(entry, "service") {
            let sv = parse_service(entry, target, host);
            target.services.push(sv);
        } else if head_is_symbol(entry, "obstacle") {
            let ob = parse_obstacle(entry, target, host);
            target.obstacles.push(ob);
        } else if head_is_symbol(entry, "people") {
            parse_people(entry, target, host);
        } else if head_is_symbol(entry, "ambush") {
            let am = parse_ambush(entry, target, host);
            target.ambushes.push(am);
        } else if head_is_symbol(entry, "nodeevent") {
            parse_node_event(entry, target, host);
        }
    }
}

fn parse_town(entry: &Datum, target: &WorldParseTarget<'_>, host: &mut dyn AiHost) -> Town {
    let elems = list_elements(entry);
    let mut town = Town::default();
    if let Some(id) = elems.get(1).and_then(|d| datum_text(d)) {
        town.name = id.to_owned();
    }
    if let Some(title) = elems.get(2).and_then(|d| datum_text(d)) {
        town.title = title.to_owned();
    }
    if let Some(sk) = elems.get(3).and_then(|d| datum_i32(d)) {
        town.sort_key = sk;
    }
    // Positional slot 4: optional number `extra_i96` (slot 4 is always consumed).
    if let Some(extra) = elems.get(4).and_then(|d| datum_i32(d)) {
        town.extra_i96 = extra;
    }
    // Slot 5: list of `(node name flags...)`.
    if let Some(nodes_d) = elems.get(5) {
        for ne in list_elements(nodes_d) {
            if !head_is_symbol(ne, "node") {
                continue;
            }
            let n_elems = list_elements(ne);
            let mut te = TownEntry::default();
            if let Some(name) = n_elems.get(1).and_then(|d| datum_str(d))
                && !name.is_empty()
            {
                let nd = find_node_by_name(target.node_name_map, name, host);
                te.node_id = nd;
                if nd >= 0
                    && let Some(rn) = target.road_net.nodes.get(nd as usize)
                    && (rn.flags & 8) != 0
                {
                    host.on_diagnostic(AiDiagnostic::new(
                        0,
                        200,
                        2949,
                        "Isolated node used as a town node ",
                        name,
                        "",
                    ));
                }
            }
            for flag_d in n_elems.iter().skip(2) {
                let bit = if flag_d.is_symbol_named("unload") {
                    1
                } else if flag_d.is_symbol_named("hidden") {
                    2
                } else if flag_d.is_symbol_named("fuel") {
                    4
                } else if flag_d.is_symbol_named("dummy") {
                    8
                } else {
                    0
                };
                te.flags |= bit;
            }
            town.entries.push(te);
        }
    }
    // Slot 6 skipped (`List_Next` twice); slot 7 holds merchandise list `((MERCH_ID ...) ...)`.
    if let Some(merch_d) = elems.get(7) {
        for me in list_elements(merch_d) {
            if let Some(id) = list_nth(me, 0).and_then(datum_text) {
                let idx = find_merchandise_index(target.merchandise, id, host);
                town.merchandise_ids.push(idx);
            }
        }
    }
    // Slot 8: primary node string and up to 2 sublists of node names.
    if let Some(spec_d) = elems.get(8) {
        let mut list_slot = 0usize;
        for item in list_elements(spec_d) {
            match item {
                Datum::String(s) => {
                    town.primary_node = find_node_by_name(target.node_name_map, s, host);
                }
                Datum::Pair(_) if list_slot < 2 => {
                    for sub in list_elements(item) {
                        if let Datum::String(s) = sub {
                            let nd = find_node_by_name(target.node_name_map, s, host);
                            town.special_nodes[list_slot].push(nd);
                        }
                    }
                    list_slot += 1;
                }
                _ => {}
            }
        }
    }
    town
}

fn parse_parking(entry: &Datum, target: &WorldParseTarget<'_>, host: &mut dyn AiHost) -> Parking {
    let elems = list_elements(entry);
    let mut pk = Parking::default();
    if let Some(name) = elems.get(1).and_then(|d| datum_text(d)) {
        pk.name = name.to_owned();
    }
    if let Some(title) = elems.get(2).and_then(|d| datum_text(d)) {
        pk.title = title.to_owned();
    }
    if let Some(sk) = elems.get(3).and_then(|d| datum_i32(d)) {
        pk.sort_key = sk;
    }
    // Slot 4 skipped (`List_Next` twice); slot 5 holds parking slots.
    if let Some(slots_d) = elems.get(5) {
        for se in list_elements(slots_d) {
            let s_elems = list_elements(se);
            let node_name = s_elems.get(1).and_then(|d| datum_str(d)).unwrap_or("");
            let Some(&node_idx) = target.node_name_map.get(node_name) else {
                host.on_diagnostic(AiDiagnostic::new(
                    90,
                    1,
                    3114,
                    "Can not find node named",
                    node_name,
                    "",
                ));
                continue;
            };
            let mut slot = ParkingSlot {
                node_id: node_idx as i32,
                ..ParkingSlot::default()
            };
            if let Some(flags_d) = s_elems.get(2) {
                if let Some(f) = datum_i32(flags_d) {
                    slot.flags = f as u32;
                }
                if let Some(loc) = s_elems.get(3).and_then(|d| datum_str(d)) {
                    slot.location = loc.to_owned();
                }
                if slot.location.is_empty() && (slot.flags & 4) != 0 {
                    let rn_name = target
                        .node_meta
                        .get(node_idx)
                        .map_or("", |m| m.name.as_str());
                    host.on_diagnostic(AiDiagnostic::new(
                        0,
                        1,
                        3137,
                        "Location name not provided",
                        rn_name,
                        "",
                    ));
                }
            }
            pk.slots.push(slot);
        }
    }
    pk.assortment_cap = 4.0;
    if let Some(cap) = elems.get(6).and_then(|d| datum_f64(d)) {
        pk.assortment_cap = cap;
    }
    if let Some(first) = pk.slots.first()
        && let Some(rn) = target.road_net.nodes.get(first.node_id as usize)
    {
        pk.anchor_pos = rn.pos;
    }
    pk
}

fn parse_service(entry: &Datum, target: &WorldParseTarget<'_>, host: &mut dyn AiHost) -> Service {
    let elems = list_elements(entry);
    let mut sv = Service::default();
    if let Some(name) = elems.get(1).and_then(|d| datum_text(d)) {
        sv.name = name.to_owned();
    }
    if let Some(title) = elems.get(2).and_then(|d| datum_text(d)) {
        sv.title = title.to_owned();
    }
    if let Some(sk) = elems.get(3).and_then(|d| datum_i32(d)) {
        sv.sort_key = sk;
    }
    if let Some(node_name) = elems.get(4).and_then(|d| datum_text(d)) {
        sv.node_id = find_node_by_name(target.node_name_map, node_name, host);
        if sv.node_id == -1 {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                100,
                3043,
                "Node not found",
                node_name,
                "",
            ));
        } else if let Some(rn) = target.road_net.nodes.get(sv.node_id as usize) {
            sv.pos = rn.pos;
        }
    }
    if let Some(res_list) = elems.get(5) {
        for pair in list_elements(res_list) {
            if as_pair(pair).is_none() {
                continue;
            }
            let res_id = list_nth(pair, 0).and_then(datum_text).unwrap_or("");
            let mask = list_nth(pair, 1).and_then(datum_i32).unwrap_or(0) as u32;
            if let Some(idx) = target
                .resources
                .iter()
                .position(|r| ascii_eq_nocase(&r.id, res_id))
            {
                if idx < SERVICE_SLOT_COUNT {
                    sv.slots[idx].flags |= mask;
                }
            } else {
                host.on_diagnostic(AiDiagnostic::new(
                    356,
                    1,
                    3061,
                    "Resource not found",
                    res_id,
                    "",
                ));
            }
        }
    }
    if let Some(extras) = elems.get(6) {
        for item in list_elements(extras) {
            if let Some(v) = datum_i32(item) {
                sv.extra_ints.push(v);
            }
        }
    }
    sv
}

fn parse_obstacle(entry: &Datum, target: &WorldParseTarget<'_>, host: &mut dyn AiHost) -> Obstacle {
    let elems = list_elements(entry);
    let mut ob = Obstacle::default();
    if let Some(name) = elems.get(1).and_then(|d| datum_text(d)) {
        ob.name = name.to_owned();
    }
    // Slot 2 skipped (`List_Advance` twice).
    if let Some(mod_name) = elems.get(3).and_then(|d| datum_text(d)) {
        ob.switch.module_idx = find_module_by_name(target.module_name_map, mod_name, host);
    }
    if let Some(sw) = elems.get(4).and_then(|d| datum_text(d)) {
        ob.switch.switch_name = sw.to_owned();
    }
    if let Some(na) = elems.get(5).and_then(|d| datum_str(d))
        && !na.is_empty()
    {
        ob.node_a = find_node_by_name(target.node_name_map, na, host);
    }
    if let Some(nb) = elems.get(6).and_then(|d| datum_str(d))
        && !nb.is_empty()
    {
        ob.node_b = find_node_by_name(target.node_name_map, nb, host);
    }
    if let Some(t0) = elems.get(7).and_then(|d| datum_str(d)) {
        ob.text_a = t0.to_owned();
    }
    if let Some(t1) = elems.get(8).and_then(|d| datum_str(d)) {
        ob.text_b = t1.to_owned();
    }
    if let Some(extra_list) = elems.get(9)
        && as_pair(extra_list).is_some()
    {
        for item in list_elements(extra_list) {
            if let Some(name) = datum_str(item)
                && !name.is_empty()
            {
                ob.extra_nodes
                    .push(find_node_by_name(target.node_name_map, name, host));
            }
        }
    }

    let a = ob.node_a;
    let b = ob.node_b;
    if a != -1 && b != -1 {
        ob.road_id = road_between(
            a,
            b,
            target.road_net.nodes.len() as u32,
            target.road_net.edges.len() as u32,
            |idx| {
                let e = &target.road_net.edges[idx as usize];
                EdgeEndpoints {
                    from_node: e.from_node,
                    to_node: e.to_node,
                }
            },
            |diag| emit_road_graph_diag(diag, target.node_meta, host),
        );
        if let (Some(na), Some(nb)) = (
            target.road_net.nodes.get(a as usize),
            target.road_net.nodes.get(b as usize),
        ) {
            ob.pos = DVec3::new(
                (na.pos.x + nb.pos.x) * 0.5,
                (na.pos.y + nb.pos.y) * 0.5,
                (na.pos.z + nb.pos.z) * 0.5,
            );
        }
    } else if a != -1 {
        if let Some(na) = target.road_net.nodes.get(a as usize) {
            ob.pos = na.pos;
        }
    } else if b != -1
        && let Some(nb) = target.road_net.nodes.get(b as usize)
    {
        ob.pos = nb.pos;
    }

    for &nd in &ob.extra_nodes {
        if nd >= 0
            && let Some(rn) = target.road_net.nodes.get(nd as usize)
        {
            ob.pos = rn.pos;
        }
    }
    ob
}

fn parse_people(entry: &Datum, target: &mut WorldParseTarget<'_>, host: &mut dyn AiHost) {
    let elems = list_elements(entry);
    let module_idx = elems
        .get(1)
        .and_then(|d| datum_text(d))
        .and_then(|name| find_module_by_name(target.module_name_map, name, host));
    for item in elems.iter().skip(2) {
        if as_pair(item).is_none() {
            break;
        }
        let sub = list_elements(item);
        let kind = if let Some(k) = sub.first() {
            if k.is_symbol_named("UNCONDITIONAL") {
                PeopleKind::Unconditional
            } else if k.is_symbol_named("DAYONLY") {
                PeopleKind::DayOnly
            } else if k.is_symbol_named("GOODWEATHER") {
                PeopleKind::GoodWeather
            } else if k.is_symbol_named("DAYGW") {
                PeopleKind::DayGoodWeather
            } else {
                host.on_diagnostic(AiDiagnostic::new(0, 1, 3283, "Undefined", "", ""));
                PeopleKind::Unknown
            }
        } else {
            PeopleKind::Unknown
        };
        // Retail reads the same string element (index 1) for both `name` and `switch_name`!
        let sw_name = sub
            .get(1)
            .and_then(|d| datum_text(d))
            .unwrap_or("")
            .to_owned();
        let chance = sub.get(2).and_then(|d| datum_f64(d)).unwrap_or(0.0);
        target.people.push(PeopleSwitch {
            name: sw_name.clone(),
            switch: SwitchBinding {
                module_idx,
                switch_name: sw_name,
                value: false,
            },
            kind,
            chance,
        });
    }
}

fn parse_ambush(entry: &Datum, target: &WorldParseTarget<'_>, host: &mut dyn AiHost) -> Ambush {
    let elems = list_elements(entry);
    let mut am = Ambush::default();
    if let Some(name) = elems.get(1).and_then(|d| datum_text(d)) {
        am.name = name.to_owned();
    }
    if let Some(kind_d) = elems.get(2) {
        if kind_d.is_symbol_named("MAFIA") {
            am.kind = AmbushKind::Mafia;
        } else if kind_d.is_symbol_named("POLICE") {
            am.kind = AmbushKind::Police;
        } else {
            let txt = datum_text(kind_d).unwrap_or("");
            host.on_diagnostic(AiDiagnostic::new(
                0,
                100,
                3316,
                "Unknown ambush type",
                txt,
                "",
            ));
        }
    }
    if let Some(mod_name) = elems.get(3).and_then(|d| datum_str(d)) {
        am.switch.module_idx = find_module_by_name(target.module_name_map, mod_name, host);
    }
    if let Some(sw_name) = elems.get(4).and_then(|d| datum_str(d)) {
        am.switch.switch_name = sw_name.to_owned();
    }
    let mut node_name_for_diag = "";
    if let Some(node_name) = elems.get(5).and_then(|d| datum_str(d)) {
        node_name_for_diag = node_name;
        if !node_name.is_empty() {
            am.node_id = find_node_by_name(target.node_name_map, node_name, host);
        } else {
            am.node_id = -1;
        }
    } else {
        host.on_diagnostic(AiDiagnostic::new(
            0,
            256,
            3338,
            "Node not specified for ambush ",
            &am.name,
            "",
        ));
    }
    if am.node_id != -1 {
        if let Some(rn) = target.road_net.nodes.get(am.node_id as usize) {
            am.pos = rn.pos;
            am.road_pos = target
                .road_net
                .get_position_id_all(am.pos, |d| emit_spatial_diag(host, d));
        }
    } else {
        host.on_diagnostic(AiDiagnostic::new(
            0,
            1,
            3347,
            "Fatal error: ambush node not present ",
            node_name_for_diag,
            "",
        ));
    }
    if let Some(dir_d) = elems.get(6) {
        if dir_d.is_symbol_named("NORTH") {
            am.dir = CardinalDir::North;
        } else if dir_d.is_symbol_named("SOUTH") {
            am.dir = CardinalDir::South;
        } else if dir_d.is_symbol_named("EAST") {
            am.dir = CardinalDir::East;
        } else if dir_d.is_symbol_named("WEST") {
            am.dir = CardinalDir::West;
        } else {
            let txt = datum_text(dir_d).unwrap_or("");
            host.on_diagnostic(AiDiagnostic::new(
                0,
                100,
                3376,
                "Unknown ambush direction",
                txt,
                "",
            ));
        }
        am.dir_vec = am.dir.unit_vec();
    }
    am.oriented_pos = am.road_pos;
    if am.road_pos.road != -1 || am.road_pos.node != -1 {
        let tan = target
            .road_net
            .tangent(am.road_pos, |d| emit_spatial_diag(host, d));
        let dot = tan.x * am.dir_vec.x + tan.y * am.dir_vec.y + tan.z * am.dir_vec.z;
        if dot < 0.0 {
            am.oriented_pos.flags |= 1;
        }
    }
    if let Some(levels_d) = elems.get(7) {
        for item in list_elements(levels_d) {
            if let Some(lvl) = datum_i32(item) {
                am.allowed_levels.push(lvl);
            }
        }
    }
    if let Some(linked_d) = elems.get(8) {
        for item in list_elements(linked_d) {
            if let Some(sym) = datum_sym(item) {
                am.linked_ambush_names.push(sym.to_owned());
            }
        }
    }
    if let Some(dist) = elems.get(9).and_then(|d| datum_f64(d)) {
        am.distance_limit = dist;
    }
    am
}

fn parse_node_event(entry: &Datum, target: &mut WorldParseTarget<'_>, host: &mut dyn AiHost) {
    let type_d = list_nth(entry, 2);
    let node_name = list_nth(entry, 3).and_then(datum_str).unwrap_or("");
    let dir_d = list_nth(entry, 4);
    let ev_name = list_nth(entry, 5)
        .and_then(datum_str)
        .unwrap_or("")
        .to_owned();

    let kind = if let Some(td) = type_d {
        if td.is_symbol_named("STATEBORDER") {
            NodeEventKind::StateBorder
        } else if td.is_symbol_named("UNCONDITIONAL") {
            NodeEventKind::Unconditional
        } else {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                100,
                3518,
                "Unknown node event type",
                datum_text(td).unwrap_or(""),
                "",
            ));
            NodeEventKind::Unconditional
        }
    } else {
        NodeEventKind::Unconditional
    };

    let dir = if let Some(dd) = dir_d {
        if dd.is_symbol_named("NORTH") {
            CardinalDir::North
        } else if dd.is_symbol_named("SOUTH") {
            CardinalDir::South
        } else if dd.is_symbol_named("EAST") {
            CardinalDir::East
        } else if dd.is_symbol_named("WEST") {
            CardinalDir::West
        } else if dd.is_symbol_named("ALL") {
            CardinalDir::All
        } else {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                100,
                3560,
                "Unknown node event direction",
                datum_text(dd).unwrap_or(""),
                "",
            ));
            CardinalDir::All
        }
    } else {
        CardinalDir::All
    };

    let nd = find_node_by_name(target.node_name_map, node_name, host);
    if nd >= 0
        && let Some(meta) = target.node_meta.get_mut(nd as usize)
    {
        meta.event = Some(NodeEvent {
            kind,
            dir,
            dir_vec: dir.unit_vec(),
            name: ev_name,
            last_trigger_time: 0.0,
        });
    }
}

// ---------------------------------------------------------------------------
// Exact 2003 SGI STL Introsort (preserving retail .pl1 tie-breaking order)

/// Exact 2003 SGI STL `std::sort` introsort (median-of-3 Hoare partition, threshold 16,
/// deterministic SGI heap-sort fallback at `depth == 0`, final unguarded insertion sort).
pub fn sgi_introsort_by_key<T, F>(slice: &mut [T], mut key: F)
where
    F: FnMut(&T) -> i32,
{
    let n = slice.len();
    if n <= 1 {
        return;
    }
    let mut lg = 0usize;
    let mut m = n;
    while m != 1 {
        m >>= 1;
        lg += 1;
    }
    introsort_loop(slice, lg * 2, &mut key);
    final_insertion_sort(slice, &mut key);
}

fn introsort_loop<T, F>(mut slice: &mut [T], mut depth_limit: usize, key: &mut F)
where
    F: FnMut(&T) -> i32,
{
    while slice.len() > 16 {
        if depth_limit == 0 {
            sgi_heap_sort(slice, key);
            return;
        }
        depth_limit -= 1;
        let len = slice.len();
        let ka = key(&slice[0]);
        let kb = key(&slice[len / 2]);
        let kc = key(&slice[len - 1]);
        let pivot = if ka < kb {
            if kb < kc {
                kb
            } else if ka < kc {
                kc
            } else {
                ka
            }
        } else if ka < kc {
            ka
        } else if kb < kc {
            kc
        } else {
            kb
        };
        let mut i = 0usize;
        let mut j = len;
        loop {
            while key(&slice[i]) < pivot {
                i += 1;
            }
            j -= 1;
            while pivot < key(&slice[j]) {
                j -= 1;
            }
            if i >= j {
                break;
            }
            slice.swap(i, j);
            i += 1;
        }
        let (left, right) = slice.split_at_mut(i);
        introsort_loop(right, depth_limit, key);
        slice = left;
    }
}

/// Exact 2003 SGI STL `make_heap` + `sort_heap` (`__adjust_heap`: sift hole to leaf, then
/// `__push_heap` back up) matching `std::partial_sort` fallback at `depth == 0`.
fn sgi_heap_sort<T, F>(slice: &mut [T], key: &mut F)
where
    F: FnMut(&T) -> i32,
{
    let n = slice.len();
    if n <= 1 {
        return;
    }
    // SGI __make_heap: from (n - 2) / 2 down to 0.
    let mut parent = (n - 2) / 2;
    loop {
        sgi_adjust_heap(slice, parent, n, key);
        if parent == 0 {
            break;
        }
        parent -= 1;
    }
    // SGI __sort_heap: swap root to end and __adjust_heap(0, end).
    for end in (1..n).rev() {
        slice.swap(0, end);
        sgi_adjust_heap(slice, 0, end, key);
    }
}

fn sgi_adjust_heap<T, F>(slice: &mut [T], top: usize, len: usize, key: &mut F)
where
    F: FnMut(&T) -> i32,
{
    // Pull hole down along larger child to a leaf (moving elements via swaps without Drop/Clone).
    let mut hole = top;
    let mut second_child = 2 * hole + 2;
    while second_child < len {
        if key(&slice[second_child]) < key(&slice[second_child - 1]) {
            second_child -= 1;
        }
        slice.swap(hole, second_child);
        hole = second_child;
        second_child = 2 * hole + 2;
    }
    if second_child == len {
        let child = second_child - 1;
        slice.swap(hole, child);
        hole = child;
    }
    // SGI __push_heap: sift the original value (now at `hole`) up toward `top`.
    while hole > top {
        let parent = (hole - 1) / 2;
        if key(&slice[parent]) < key(&slice[hole]) {
            slice.swap(hole, parent);
            hole = parent;
        } else {
            break;
        }
    }
}

fn final_insertion_sort<T, F>(slice: &mut [T], key: &mut F)
where
    F: FnMut(&T) -> i32,
{
    let n = slice.len();
    let mid = n.min(16);
    for i in 1..mid {
        if key(&slice[i]) < key(&slice[0]) {
            slice[0..=i].rotate_right(1);
        } else {
            let mut j = i;
            while key(&slice[j]) < key(&slice[j - 1]) {
                slice.swap(j, j - 1);
                j -= 1;
            }
        }
    }
    for i in mid..n {
        let mut j = i;
        while j > 0 && key(&slice[j]) < key(&slice[j - 1]) {
            slice.swap(j, j - 1);
            j -= 1;
        }
    }
}

/// Sorts towns, parkings, and services by their integer sort key using 2003 SGI introsort
/// (`Ai_SortTownsMarketsDealers`).
pub fn sort_towns_markets_dealers(
    towns: &mut [Town],
    parkings: &mut [Parking],
    services: &mut [Service],
) {
    sgi_introsort_by_key(towns, |t| t.sort_key);
    sgi_introsort_by_key(parkings, |p| p.sort_key);
    sgi_introsort_by_key(services, |s| s.sort_key);
}

// ---------------------------------------------------------------------------
// Post-load world passes (`Ambushes_Link`, `Towns_Costs`, `Towns_MarkNodes`,
// `Parkings_MarkNodes`, `Markets_FillAssortments`, `Towns_MarkSpecial`,
// `Cars_CheckCount`, `Ai_BuildVehicleQueues`)

/// Links towns' unload nodes and resolves each ambush's `linked_ambush_names` (`Ambushes_Link`).
pub fn ambushes_link(towns: &mut [Town], ambushes: &mut [Ambush], host: &mut dyn AiHost) {
    for town in towns.iter_mut() {
        for entry in &town.entries {
            if (entry.flags & 1) != 0 {
                town.unload_node = entry.node_id;
            }
        }
    }
    let names: Vec<String> = ambushes.iter().map(|a| a.name.clone()).collect();
    for ambush in ambushes.iter_mut() {
        ambush.linked_ambush_ids.clear();
        for target_name in &ambush.linked_ambush_names {
            if let Some(pos) = names.iter().position(|n| n == target_name) {
                ambush.linked_ambush_ids.push(pos);
            } else {
                host.on_diagnostic(AiDiagnostic::new(
                    0,
                    100,
                    12598,
                    "No such ambush ",
                    target_name,
                    "",
                ));
            }
        }
    }
}

/// Returns a town's `unload_node` if valid, else its first entry with a valid `node_id` (`Town_IdOrFirst`).
#[must_use]
pub fn town_node_id_or_first(town: &Town) -> i32 {
    if town.unload_node != -1 {
        return town.unload_node;
    }
    for e in &town.entries {
        if e.node_id != -1 {
            return e.node_id;
        }
    }
    -1
}

/// Collects each town's canonical route node ID (`unload_node` or first valid entry, `-1` if none).
#[must_use]
pub fn town_cost_nodes(towns: &[Town]) -> Vec<i32> {
    towns.iter().map(town_node_id_or_first).collect()
}

/// Computes one pairwise route cost cell `(a -> b)` for `Towns_Costs` in row-major order.
pub fn towns_costs_cell(
    a: i32,
    b: i32,
    road_net: &RoadNetwork,
    route_tables: &mut [Vec<Vec<u8>>; 2],
    host: &mut dyn AiHost,
) -> f64 {
    if a != b && a != -1 && b != -1 {
        let mut adapter = NetworkRouteAdapter {
            road_net,
            route_tables,
            host,
        };
        let (c, _) = node_cost_best(&mut adapter, 0, a, b);
        adapter.host.on_loading_step();
        c
    } else {
        0.0
    }
}

/// Computes pairwise route costs for a single town row `town_idx` (`Towns_Costs` incremental row).
pub fn towns_costs_row(
    town: &mut Town,
    town_idx: usize,
    nodes: &[i32],
    road_net: &RoadNetwork,
    route_tables: &mut [Vec<Vec<u8>>; 2],
    host: &mut dyn AiHost,
) {
    town.town_costs.clear();
    town.town_costs.reserve(nodes.len());
    let a = nodes[town_idx];
    for &b in nodes {
        let cost = towns_costs_cell(a, b, road_net, route_tables, host);
        town.town_costs.push(cost);
    }
}

/// Computes pairwise town route costs (`Towns_Costs`) using [`openkor_road::node_cost_best`].
pub fn towns_costs(
    towns: &mut [Town],
    road_net: &RoadNetwork,
    route_tables: &mut [Vec<Vec<u8>>; 2],
    host: &mut dyn AiHost,
) {
    let nodes = town_cost_nodes(towns);
    for (i, town) in towns.iter_mut().enumerate() {
        towns_costs_row(town, i, &nodes, road_net, route_tables, host);
    }
}

/// Marks town ownership, flags (`2` for unload, `1` for non-dummy), slot, and side on road nodes
/// (`Towns_MarkNodes`).
pub fn towns_mark_nodes(
    towns: &[Town],
    road_net: &mut RoadNetwork,
    node_meta: &mut [crate::world::types::NodeMeta],
) {
    for (town_idx, town) in towns.iter().enumerate() {
        let side = town.sort_key;
        for (slot_idx, entry) in town.entries.iter().enumerate() {
            if entry.node_id < 0 {
                continue;
            }
            let ni = entry.node_id as usize;
            if let (Some(rn), Some(meta)) = (road_net.nodes.get_mut(ni), node_meta.get_mut(ni)) {
                meta.town_id = Some(TownId::new(town_idx as u32));
                if (entry.flags & 1) != 0 {
                    rn.flags |= 2;
                } else if (entry.flags & 8) == 0 {
                    rn.flags |= 1;
                }
                meta.slot = slot_idx as i32;
                meta.side = side;
            }
        }
    }
}

/// Marks parking ownership, flag `4`, slot, and side on road nodes (`Parkings_MarkNodes`).
pub fn parkings_mark_nodes(
    parkings: &[Parking],
    road_net: &mut RoadNetwork,
    node_meta: &mut [crate::world::types::NodeMeta],
    host: &mut dyn AiHost,
) {
    for meta in node_meta.iter_mut() {
        meta.parking_id = None;
    }
    for (pk_idx, pk) in parkings.iter().enumerate() {
        for (slot_idx, slot) in pk.slots.iter().enumerate() {
            if slot.node_id < 0 {
                continue;
            }
            let ni = slot.node_id as usize;
            if let (Some(rn), Some(meta)) = (road_net.nodes.get_mut(ni), node_meta.get_mut(ni)) {
                if meta.parking_id.is_some() {
                    host.on_diagnostic(AiDiagnostic::new(
                        0,
                        100,
                        13766,
                        "Node used for parking, twice:",
                        &meta.name,
                        "",
                    ));
                }
                meta.parking_id = Some(pk_idx);
                rn.flags |= 4;
                meta.slot = slot_idx as i32;
                meta.side = pk.sort_key;
            }
        }
    }
}

/// Retail `Weighted_Pick` using `world_rng` (skips RNG draw when `candidates.len() <= 1`).
pub(crate) fn weighted_pick<T: Copy>(
    candidates: &[T],
    weights: &[f64],
    sum: f64,
    rng: &mut SubtractiveRng,
) -> Option<T> {
    if candidates.is_empty() {
        return None;
    }
    if candidates.len() == 1 {
        return Some(candidates[0]);
    }
    let r = rng.next_mod(1_000_000).unwrap_or(0);
    let target = f64::from(r) * sum * WEIGHTED_PICK_SCALE;
    let mut acc = 0.0;
    for (&cand, &w) in candidates.iter().zip(weights.iter()) {
        if target >= acc && le_or_unordered(target, acc + w) {
            return Some(cand);
        }
        acc += w;
    }
    None
}

/// Fills each parking slot's vehicle assortment using `world_rng` (`Markets_FillAssortments`).
pub fn markets_fill_assortments(
    parkings: &mut [Parking],
    vehicles: &[VehicleDescr],
    world_rng: &mut SubtractiveRng,
    host: &mut dyn AiHost,
) {
    let base_pool: Vec<usize> = vehicles
        .iter()
        .enumerate()
        .filter(|(_, vd)| {
            vd.allow_ai_traffic
                && (vd.allowed_kinds.contains(&2)
                    || ascii_eq_nocase(&vd.id, "BMW_M5_1")
                    || ascii_eq_nocase(&vd.id, "BMW_M5_2")
                    || ascii_eq_nocase(&vd.id, "BMW_M5_3")
                    || ascii_eq_nocase(&vd.id, "BMW_M5_4"))
        })
        .map(|(i, _)| i)
        .collect();

    if base_pool.is_empty() {
        host.on_diagnostic(AiDiagnostic::new(
            0,
            1,
            13809,
            "No cars available for order",
            "",
            "",
        ));
    }

    for pk in parkings.iter_mut() {
        let cap = pk.assortment_cap;
        for slot in &mut pk.slots {
            slot.assortment.clear();
            let mut work = base_pool.clone();
            if cap > 0.0 {
                let mut k = 0i32;
                while !work.is_empty() {
                    let limit = cap * MARKET_ASSORTMENT_SCALE;
                    let mut cands = Vec::with_capacity(work.len());
                    let mut weights = Vec::with_capacity(work.len());
                    let mut sum = 0.0;
                    for &vi in &work {
                        let x = 1.0 / ((vehicles[vi].weight_param - limit).abs() + 1000.0);
                        if x > 0.0 {
                            sum += x;
                            cands.push(vi);
                            weights.push(x);
                        }
                    }
                    let Some(picked_vi) = weighted_pick(&cands, &weights, sum, world_rng) else {
                        break;
                    };
                    let tech_name = vehicles[picked_vi].tech_name.clone();
                    let mut i = 0;
                    while i < work.len() {
                        let vi = work[i];
                        if vehicles[vi].tech_name == tech_name {
                            slot.assortment.push(vi);
                            work.remove(i);
                        } else {
                            i += 1;
                        }
                    }
                    k += 1;
                    if ge_or_unordered(f64::from(k), cap) {
                        break;
                    }
                }
            }
        }
    }
}

/// Marks bit `1` on `town.extra_i96` when any of its `merchandise_ids` has fuel flag `4`
/// (`Towns_MarkSpecial`).
pub fn towns_mark_special(towns: &mut [Town], merchandise: &[Merchandise]) {
    for town in towns.iter_mut() {
        let has_fuel = town.merchandise_ids.iter().any(|&mid| {
            mid >= 0
                && merchandise
                    .get(mid as usize)
                    .is_some_and(|m| (m.flags & 4) != 0)
        });
        if has_fuel {
            town.extra_i96 |= 1;
        }
    }
}

/// Counts total parking slots into `globals.cars_total` and validates against market + dealer
/// targets (`Cars_CheckCount`).
pub fn cars_check_count(parkings: &[Parking], globals: &mut WorldGlobals, host: &mut dyn AiHost) {
    let mut total = 0i32;
    globals.cars_total = 0;
    for pk in parkings {
        total += pk.slots.len() as i32;
        globals.cars_total = total;
    }
    let needed = globals.market_classes[2].target_count
        + globals.dealers_target
        + globals.market_classes[1].target_count
        + globals.market_classes[0].target_count;
    if needed > total {
        host.on_diagnostic(AiDiagnostic::new(
            0,
            1,
            2058,
            "Too many cars for sale and for hire",
            "",
            "",
        ));
    }
}

/// Retail forward SGI `random_shuffle` using `world_rng` (`IntVec_Shuffle`).
pub fn sgi_shuffle_with_world_rng<T>(slice: &mut [T], world_rng: &mut SubtractiveRng) {
    for i in 1..slice.len() {
        let r = world_rng.next_mod((i as u32) + 1).unwrap_or(0) as usize;
        slice.swap(i, r);
    }
}

/// Rebuilds all four vehicle spawn queues using `world_rng` (`Ai_BuildVehicleQueues`).
pub fn build_vehicle_queues(
    vehicles: &[VehicleDescr],
    scenario: i32,
    traffic_scale: f64,
    world_rng: &mut SubtractiveRng,
    queues: &mut VehicleQueues,
) {
    queues.ai_truckers.clear();
    queues.interleaved.clear();
    queues.traffic_pool.clear();
    queues.shuffled_pool.clear();

    let has_kind = |v: &VehicleDescr, k: i32| v.allowed_kinds.contains(&k);

    for _ in 0..4 {
        for (i, vd) in vehicles.iter().enumerate() {
            if !vd.allow_ai_traffic || (!has_kind(vd, 7) && !has_kind(vd, 8) && !has_kind(vd, 2)) {
                continue;
            }
            queues.traffic_pool.push(i);
            if vd.class == VehicleClass::Car {
                queues.traffic_pool.push(i);
                queues.traffic_pool.push(i);
            }
        }
    }
    sgi_shuffle_with_world_rng(&mut queues.traffic_pool, world_rng);

    for start in 0..2 {
        let mut i = start;
        while i < vehicles.len() {
            let vd = &vehicles[i];
            if vd.allow_ai_traffic
                && (scenario == 0 || vd.class == VehicleClass::Tractor)
                && has_kind(vd, 2)
            {
                queues.ai_truckers.push(i);
            }
            i += 2;
        }
    }

    let mut owned = Vec::new();
    let mut other = Vec::new();
    for (i, vd) in vehicles.iter().enumerate() {
        if vd.allow_ai_traffic
            && (has_kind(vd, 7) || has_kind(vd, 2))
            && vd.class == VehicleClass::Car
        {
            owned.push(i);
        }
    }
    for start in (0..=1).rev() {
        let mut i = start;
        while i < vehicles.len() {
            let vd = &vehicles[i];
            if vd.allow_ai_traffic
                && (has_kind(vd, 7) || has_kind(vd, 2))
                && vd.class != VehicleClass::Car
            {
                other.push(i);
            }
            i += 2;
        }
    }

    let ratio = traffic_scale * VEHICLE_QUEUE_RATIO_SCALE;
    let mut a = 0.0;
    let mut b = 0.0;
    let mut ia = 0usize;
    let mut ib = 0usize;
    let n1 = other.len();
    let n2 = owned.len();
    for _ in 0..(n1 * n2) {
        if a * ratio > b {
            queues.interleaved.push(owned[ib % n2]);
            b += 1.0;
            ib += 1;
        } else {
            queues.interleaved.push(other[ia % n1]);
            a += 1.0;
            ia += 1;
        }
    }

    queues.shuffled_pool = queues.interleaved.clone();
    sgi_shuffle_with_world_rng(&mut queues.shuffled_pool, world_rng);
}

#[cfg(test)]
mod tests {
    use openkor_road::{RoadEdgeGeom, RoadNodeGeom, RoadObjectGeom, RoadObjectShape};
    use openkor_script::encrypt_sdte_slice;
    use openkor_vfs::MemoryVfs;

    use super::*;
    use crate::host::NullAiHost;
    use crate::world::types::NodeMeta;

    #[test]
    fn loads_plain_and_sdte_root_catalogs_and_game_cnf() {
        let vfs = MemoryVfs::new();
        vfs.create_dir_all("ENV").expect("mkdir");
        vfs.write("ms.sch", b"((HELLO . \"Privet\") (BYE . \"Poka\"))")
            .expect("ms.sch");
        // Encrypt vd.sch with retail SDTE cipher to verify transparent decryption.
        let vd_sdte = encrypt_sdte_slice(b"((ZIL_1 . \"ZIL 133\") (TRAIL_1 . \"Trailer\"))");
        vfs.write("vd.sch", &vd_sdte).expect("vd.sch");
        vfs.write(
            "names.sch",
            b"((\"Ivan\" male trucker 3 1 (0.5 0.8)) (\"Olga\" female police 4))",
        )
        .expect("names.sch");
        vfs.write(
            "merchandise.sch",
            b"((FUEL_C 0 10.0 5.0 (ignored 300.0 200.0 (fuel illegal) 1.25) 0.2 2 \"Fuel\"))",
        )
        .expect("merchandise.sch");
        vfs.write(
            "restable.sch",
            b"((ENGINE (\"Stock\" 1.0) (\"Turbo\" 1.5)))",
        )
        .expect("restable.sch");
        vfs.write(
            "evehicles.sch",
            b"((v ZIL_1 \"ZIL\" 0 tractor (trucker dumb) 4000.0 50000.0 (TRAIL_1) 7) \
               (v TRAIL_1 \"TRL\" 0 semitrailer (none) 2000.0 10000.0 ()))",
        )
        .expect("evehicles.sch");
        vfs.write(
            "ENV/game.cnf",
            b"((playertypes (live 1 \"Kamaz\" 2) \
                (aitruck 6 ((\"ZIL\" 1 10.5 20.5 30.5))) \
                (police 4 ((\"BMW\" 0 1.0 2.0 3.0))) \
                (mafia 2 ()) (dumb 99) (ghost 12.9995) (dealer 5.0)) \
               (startposition 10.0 20.0 30.0) \
               (forsale 3) (forsale_used 2) (forsale_stolen 1) (forhire 4) \
               (fuel 3) (containers 6) (semitrailers 7) (missions 8) (parkings 9) \
               (scenario races))",
        )
        .expect("game.cnf");

        let mut host = NullAiHost::new();
        host.car_types.insert("ZIL".to_owned(), 0);
        host.car_types.insert("TRL".to_owned(), 1);
        host.car_type_costs.insert(0, (50000.0, 0.0));
        host.car_type_costs.insert(1, (10000.0, 50.0));

        let ms = load_assoc_strings_vfs(&vfs, "ms.sch", 2750, &mut host);
        let vd = load_assoc_strings_vfs(&vfs, "vd.sch", 2765, &mut host);
        assert_eq!(lookup_assoc_nocase(&ms, "hello"), Some("Privet"));
        assert_eq!(lookup_assoc_nocase(&vd, "zil_1"), Some("ZIL 133"));

        let names = load_names_vfs(&vfs, &mut host);
        assert_eq!(names.len(), 2);
        assert_eq!(names[0].sex, DriverSex::Male);
        assert_eq!(names[0].role, DriverRole::Trucker);
        assert_eq!(names[0].skill_a, 0.5);
        assert_eq!(names[0].skill_b, 0.8);
        assert_eq!(names[1].role, DriverRole::Police);
        // Retail defaults omitted skill_a/skill_b to 1.0 (AiRecord::Init40e240).
        assert_eq!(names[1].skill_a, 1.0);
        assert_eq!(names[1].skill_b, 1.0);

        let merch = load_merchandise_vfs(&vfs, &mut host);
        assert_eq!(merch.len(), 1);
        assert_eq!(merch[0].max_price, 300.0);
        assert_eq!(merch[0].base_price, 200.0);
        assert_eq!(merch[0].flags, 4 | 1);
        assert_eq!(merch[0].price_scale, 1.25);

        let res = load_restable_vfs(&vfs, &mut host);
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].options.len(), 2);

        let mut vehicles = load_vehicles_vfs(&vfs, &vd, &mut host);
        assert_eq!(vehicles.len(), 2);
        assert_eq!(vehicles[0].display_name, "ZIL 133");
        assert_eq!(vehicles[0].tech_type_idx, 0);
        assert_eq!(vehicles[0].extra_i4, 7);
        vehicles_resolve_models(&mut vehicles, &mut host);
        assert_eq!(vehicles[0].trailer_indices, vec![1]);

        // Optional etrashboxes.sch missing -> silent empty vec, zero diagnostics.
        let trash = load_trashboxes_vfs(&vfs, &mut host);
        assert!(trash.is_empty());
        assert!(host.diagnostics.is_empty());

        let mut globals = WorldGlobals::default();
        vehicles_average_ratio(&vehicles, &host, &mut globals);
        // Tractor ZIL (50000 / 50 = 1000 < 2000); semitrailer TRL skipped because price == 0.
        assert_eq!(globals.vehicles_avg_ratio, 1000.0);

        let mut settings = WorldSettings {
            traffic_density: 11,
            ..WorldSettings::default()
        };
        load_game_cnf_vfs(&vfs, "ENV", &mut settings, &mut globals, &mut host);
        assert_eq!(settings.counts[1], 1);
        assert_eq!(settings.human_truck_name, "Kamaz");
        assert_eq!(settings.human_owner, 2);
        assert_eq!(settings.counts[2], 6);
        assert_eq!(
            settings.kind_params[2],
            vec![PlayerDescrSpec {
                vehicle_name: "ZIL".to_owned(),
                owner: 1,
                pos: DVec3::new(10.5, 20.5, 30.5),
            }]
        );
        assert_eq!(
            settings.kind_params[5],
            vec![PlayerDescrSpec {
                vehicle_name: "BMW".to_owned(),
                owner: 0,
                pos: DVec3::new(1.0, 2.0, 3.0),
            }]
        );
        assert!(settings.kind_params[6].is_empty());
        assert_eq!(settings.counts[7], 11); // dumb ignored, overwritten by traffic_density
        assert_eq!(settings.counts[8], 13); // 12.9995 + 0.001 -> 13
        assert_eq!(settings.counts[9], 5);
        assert_eq!(globals.start_pos, DVec3::new(10.0, 20.0, 30.0));
        assert_eq!(globals.market_classes[0].target_count, 3);
        assert_eq!(globals.dealers_target, 4);
        assert_eq!(globals.present_limits, [3, 7, 6, 8, 9]);
        assert_eq!(globals.scenario, 1);
    }

    #[test]
    fn missing_required_evehicles_emits_line_12217_and_empty_tractor_is_safe() {
        let vfs = MemoryVfs::new();
        let mut host = NullAiHost::new();
        let vehicles = load_vehicles_vfs(&vfs, &[], &mut host);
        assert!(vehicles.is_empty());
        assert_eq!(host.diagnostics.len(), 1);
        assert_eq!(host.diagnostics[0].line, 12217);

        let empty_tractor = vec![VehicleDescr {
            class: VehicleClass::Tractor,
            tech_type_idx: 0,
            ..VehicleDescr::default()
        }];
        let mut globals = WorldGlobals::default();
        vehicles_average_ratio(&empty_tractor, &host, &mut globals);
        assert_eq!(globals.vehicles_avg_ratio, 0.0);
    }

    #[test]
    fn sgi_introsort_handles_ties_and_depth_zero_heap_fallback() {
        // Exact retail SGI std::sort unstable permutation on 30 items with 15 tied `-1` keys.
        let mut items: Vec<(i32, usize)> = (0..30)
            .map(|i| if i % 2 == 0 { (-1, i) } else { (i as i32, i) })
            .collect();
        sgi_introsort_by_key(&mut items, |x| x.0);
        let orig_indices: Vec<usize> = items.iter().map(|x| x.1).collect();
        assert_eq!(
            orig_indices,
            vec![
                22, 20, 24, 18, 26, 16, 28, 14, 12, 10, 8, 6, 4, 2, 0, 1, 3, 5, 7, 9, 11, 13, 15,
                17, 19, 21, 23, 25, 27, 29,
            ]
        );

        // Exact retail SGI std::sort permutation on 64 equal `-1` keys.
        let mut equal: Vec<(i32, usize)> = (0..64).map(|i| (-1, i)).collect();
        sgi_introsort_by_key(&mut equal, |x| x.0);
        let eq_indices: Vec<usize> = equal.iter().map(|x| x.1).collect();
        let expected_eq: Vec<usize> = (32..64).chain(0..32).collect();
        assert_eq!(eq_indices, expected_eq);

        // Direct depth == 0 SGI heap-sort fallback exact permutation on 20 mixed-tie items.
        let mut heap_items: Vec<(i32, usize)> = (0..20)
            .map(|i| (if i % 3 == 0 { -1 } else { (i % 3) as i32 }, i))
            .collect();
        introsort_loop(&mut heap_items, 0, &mut |x: &(i32, usize)| x.0);
        assert_eq!(
            heap_items,
            vec![
                (-1, 9),
                (-1, 15),
                (-1, 3),
                (-1, 18),
                (-1, 12),
                (-1, 0),
                (-1, 6),
                (1, 16),
                (1, 7),
                (1, 1),
                (1, 19),
                (1, 4),
                (1, 10),
                (1, 13),
                (2, 8),
                (2, 17),
                (2, 5),
                (2, 11),
                (2, 2),
                (2, 14),
            ]
        );
    }

    #[test]
    fn empty_tech_name_and_missing_world_refs_do_not_hang_and_emit_retail_diags() {
        // 1. Empty tech_name vehicle in markets_fill_assortments must terminate (no hang!).
        let mut parkings = vec![Parking {
            name: "P0".to_owned(),
            assortment_cap: 2.0,
            slots: vec![ParkingSlot::default()],
            ..Parking::default()
        }];
        let vehicles = vec![
            VehicleDescr {
                id: "EMPTY_TECH".to_owned(),
                tech_name: String::new(),
                class: VehicleClass::Lorry,
                allowed_kinds: vec![2],
                weight_param: 4000.0,
                ..VehicleDescr::default()
            },
            VehicleDescr {
                id: "TRUCK_B".to_owned(),
                tech_name: "TB".to_owned(),
                class: VehicleClass::Lorry,
                allowed_kinds: vec![2],
                weight_param: 4000.0,
                ..VehicleDescr::default()
            },
        ];
        let mut rng = SubtractiveRng::init_default();
        let mut host = NullAiHost::new();
        markets_fill_assortments(&mut parkings, &vehicles, &mut rng, &mut host);
        assert_eq!(parkings[0].slots[0].assortment.len(), 2);

        // 2. Missing node/module in mod_*.sch emits lines 14678/14688, and unconnected obstacle
        //    nodes emit Road_Between line 115 ("Can node find road connecting").
        let mut road_net = RoadNetwork::new();
        road_net.nodes.push(RoadNodeGeom::default());
        road_net.nodes.push(RoadNodeGeom::default());
        let mut node_meta = vec![
            NodeMeta {
                name: "n0".to_owned(),
                ..NodeMeta::default()
            },
            NodeMeta {
                name: "n1".to_owned(),
                ..NodeMeta::default()
            },
        ];
        assert_eq!(node_meta[0].mat, openkor_script::way::DEFAULT_NODE_MAT);
        let mut node_name_map = BTreeMap::new();
        node_name_map.insert("n0".to_owned(), 0);
        node_name_map.insert("n1".to_owned(), 1);
        let module_name_map = BTreeMap::new();
        let mut towns = Vec::new();
        let mut pks = Vec::new();
        let mut services = Vec::new();
        let mut obstacles = Vec::new();
        let mut people = Vec::new();
        let mut ambushes = Vec::new();
        let (datum, diags) = read_datum_from_bytes(
            b"((obstacle OB_BAD () \"missing_mod\" \"sw\" \"n0\" \"n1\") \
               (nodeevent NE_BAD UNCONDITIONAL \"missing_node\" ALL \"ev\"))",
        );
        assert!(diags.is_empty());
        let mut target = WorldParseTarget {
            road_net: &road_net,
            node_meta: &mut node_meta,
            node_name_map: &node_name_map,
            module_name_map: &module_name_map,
            merchandise: &[],
            resources: &[],
            towns: &mut towns,
            parkings: &mut pks,
            services: &mut services,
            obstacles: &mut obstacles,
            people: &mut people,
            ambushes: &mut ambushes,
        };
        parse_world_file_datum(&datum, &mut target, &mut host);
        assert!(
            host.diagnostics
                .iter()
                .any(|d| d.line == 14688 && d.arg_a == "missing_mod")
        );
        assert!(
            host.diagnostics
                .iter()
                .any(|d| d.line == 14678 && d.arg_a == "missing_node")
        );
        assert!(
            host.diagnostics
                .iter()
                .any(|d| d.line == 115 && d.arg_a == "n0" && d.arg_b == "n1")
        );
        assert_eq!(obstacles[0].road_id, -1);
    }

    #[test]
    fn loads_mod_sch_entities_and_runs_post_load_passes() {
        // Simple 2-node 1-edge road network going EAST (+X).
        let mut road_net = RoadNetwork::new();
        road_net.nodes.push(RoadNodeGeom {
            pos: DVec3::new(0.0, 0.0, 0.0),
            ..RoadNodeGeom::default()
        });
        road_net.nodes.push(RoadNodeGeom {
            pos: DVec3::new(100.0, 0.0, 0.0),
            ..RoadNodeGeom::default()
        });
        road_net.nodes[0].edges_out.push(0);
        road_net.nodes[1].edges_in.push(0);
        let obj = RoadObjectGeom::new(
            0,
            0,
            RoadObjectShape::from_polyline(vec![
                DVec3::new(0.0, 0.0, 0.0),
                DVec3::new(100.0, 0.0, 0.0),
            ]),
        );
        road_net.edges.push(RoadEdgeGeom {
            id: 0,
            from_node: 0,
            to_node: 1,
            objects: vec![obj],
            ..RoadEdgeGeom::default()
        });
        road_net.finish_network();

        let mut node_meta = vec![
            NodeMeta {
                name: "n0".to_owned(),
                ..NodeMeta::default()
            },
            NodeMeta {
                name: "n1".to_owned(),
                ..NodeMeta::default()
            },
        ];
        let mut node_name_map = BTreeMap::new();
        node_name_map.insert("n0".to_owned(), 0);
        node_name_map.insert("n1".to_owned(), 1);
        let mut module_name_map = BTreeMap::new();
        module_name_map.insert("mod_a".to_owned(), 0);

        let merchandise = vec![Merchandise {
            id: "FUEL".to_owned(),
            flags: 4,
            ..Merchandise::default()
        }];
        let resources = vec![ResourceEntry {
            id: "REPAIR".to_owned(),
            options: vec![],
        }];

        let vfs = MemoryVfs::new();
        vfs.create_dir_all("ENV").expect("mkdir");
        vfs.write(
            "ENV/mod_a.sch",
            b"(\
              (town T1 \"Town One\" 2 0 ((node \"n0\" unload)) () ((FUEL 1)) (\"n0\" (\"n1\"))) \
              (parking P1 \"Park\" 1 () ((slot \"n1\" 0)) 2.0) \
              (service S1 \"Srv\" 1 \"n0\" ((REPAIR 3)) (5)) \
              (obstacle OB1 () \"mod_a\" \"sw_ob\" \"n0\" \"n1\" \"ta\" \"tb\") \
              (people \"mod_a\" (DAYONLY \"sw_ppl\" 0.5)) \
              (ambush AM1 POLICE \"mod_a\" \"sw_am\" \"n0\" WEST (1 2) (MISSING_AM)) \
              (nodeevent NE1 STATEBORDER \"n1\" NORTH \"border_n1\")\
            )",
        )
        .expect("mod_a.sch");

        let mut towns = Vec::new();
        let mut parkings = Vec::new();
        let mut services = Vec::new();
        let mut obstacles = Vec::new();
        let mut people = Vec::new();
        let mut ambushes = Vec::new();
        let mut host = NullAiHost::new();

        {
            let mut target = WorldParseTarget {
                road_net: &road_net,
                node_meta: &mut node_meta,
                node_name_map: &node_name_map,
                module_name_map: &module_name_map,
                merchandise: &merchandise,
                resources: &resources,
                towns: &mut towns,
                parkings: &mut parkings,
                services: &mut services,
                obstacles: &mut obstacles,
                people: &mut people,
                ambushes: &mut ambushes,
            };
            load_world_files_vfs(&vfs, "ENV", &mut target, &mut host).expect("load mod_*.sch");
        }

        assert_eq!(towns.len(), 1);
        assert_eq!(towns[0].merchandise_ids, vec![0]);
        assert_eq!(parkings.len(), 1);
        assert_eq!(parkings[0].anchor_pos, DVec3::new(100.0, 0.0, 0.0));
        assert_eq!(services.len(), 1);
        assert_eq!(services[0].slots[0].flags, 3);
        assert_eq!(obstacles.len(), 1);
        assert_eq!(obstacles[0].road_id, 0);
        assert_eq!(obstacles[0].pos, DVec3::new(50.0, 0.0, 0.0));
        assert_eq!(people.len(), 1);
        assert_eq!(people[0].name, "sw_ppl");
        assert_eq!(people[0].switch.switch_name, "sw_ppl");
        assert_eq!(ambushes.len(), 1);
        // Edge goes EAST (+X), ambush faces WEST (-X) -> dot < 0 -> oriented_pos.flags |= 1.
        assert_eq!(ambushes[0].oriented_pos.flags & 1, 1);
        assert_eq!(
            node_meta[1].event.as_ref().map(|e| e.kind),
            Some(NodeEventKind::StateBorder)
        );

        // Post-load passes
        ambushes_link(&mut towns, &mut ambushes, &mut host);
        assert_eq!(towns[0].unload_node, 0);
        assert!(host.diagnostics.iter().any(|d| d.line == 12598));

        sort_towns_markets_dealers(&mut towns, &mut parkings, &mut services);
        let mut route_tables = [Vec::new(), Vec::new()];
        let steps_before = host.loading_steps;
        towns_costs(&mut towns, &road_net, &mut route_tables, &mut host);
        assert_eq!(towns[0].town_costs, vec![0.0]);
        assert_eq!(host.loading_steps, steps_before);

        // Two distinct towns trigger one loading step per ordered pair (2 * 1 = 2).
        let mut two_towns = vec![
            Town {
                unload_node: 0,
                ..Town::default()
            },
            Town {
                unload_node: 1,
                ..Town::default()
            },
        ];
        towns_costs(&mut two_towns, &road_net, &mut route_tables, &mut host);
        assert_eq!(host.loading_steps, steps_before + 2);

        towns_mark_nodes(&towns, &mut road_net, &mut node_meta);
        assert_eq!(node_meta[0].town_id, Some(TownId::new(0)));
        assert_ne!(road_net.nodes[0].flags & 2, 0);

        parkings_mark_nodes(&parkings, &mut road_net, &mut node_meta, &mut host);
        assert_eq!(node_meta[1].parking_id, Some(0));
        assert_ne!(road_net.nodes[1].flags & 4, 0);

        towns_mark_special(&mut towns, &merchandise);
        assert_eq!(towns[0].extra_i96 & 1, 1);

        let vehicles = vec![
            VehicleDescr {
                id: "TRUCK_A".to_owned(),
                tech_name: "TA".to_owned(),
                class: VehicleClass::Lorry,
                allowed_kinds: vec![2],
                weight_param: 4000.0,
                ..VehicleDescr::default()
            },
            VehicleDescr {
                id: "BMW_M5_1".to_owned(),
                tech_name: "BMW".to_owned(),
                class: VehicleClass::Car,
                allowed_kinds: vec![7],
                weight_param: 1500.0,
                ..VehicleDescr::default()
            },
        ];
        let mut world_rng = SubtractiveRng::init_default();
        markets_fill_assortments(&mut parkings, &vehicles, &mut world_rng, &mut host);
        assert!(!parkings[0].slots[0].assortment.is_empty());

        let mut queues = VehicleQueues::default();
        build_vehicle_queues(&vehicles, 0, 1.0, &mut world_rng, &mut queues);
        assert!(!queues.traffic_pool.is_empty());
        assert_eq!(queues.ai_truckers, vec![0]);
        assert_eq!(queues.interleaved.len(), 1);
        assert_eq!(queues.shuffled_pool.len(), 1);
    }
}
