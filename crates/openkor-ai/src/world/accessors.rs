//! External seam accessors on [`AiWorld`] backing the thin C++ `ai_host_adapter`
//! surface (Stage 4a-6b) without exposing internal Rust collections across FFI.

use openkor_road::{
    DEFAULT_NODE_SNAP_EPSILON, EdgeEndpoints, Hop, PositionId, RoadDiag, RoadParametersKind,
    end_of, find_position_route, orient_hops, start_of,
};

use crate::drivers::CARGO_ITEM_SLOTS;
use crate::host::{AiDiagnostic, AiHost};
use crate::ids::PlayerId;
use crate::saveload::{GiltChunk, ServiceSlotWire};
use crate::spatial::{
    PlayerRouteRef, PlayerSpatialDiag, PlayerSpatialTarget, find_player_position_on_trajectory,
    find_player_position_on_trajectory2, orientation_smoothed_for_player_f32,
    right_direction_for_player,
};
use crate::world::AiWorld;
use crate::world::actors::new_driver_vehicle;
use crate::world::loaders::{NetworkRouteAdapter, emit_spatial_diag};
use crate::world::types::{DriverVehicle, SERVICE_SLOT_COUNT, VehicleDescr};

/// Retail classification of a [`Town`](crate::world::types::Town) from `extra_i96` (`Town_Flags`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum TownKind {
    /// Regular city/base (`(flags & 3) == 0`).
    Base = 0,
    /// Special or hidden warehouse (`(flags & 2) != 0 && (flags & 1) == 0`).
    Warehouse = 1,
    /// Fuel depot / gas station (`(flags & 1) != 0`).
    FuelDepot = 2,
}

/// On-road approach pose backed off `approach_dist_m` meters before a town/warehouse dock node.
#[derive(Debug, Clone, PartialEq)]
pub struct TownApproachPose {
    pub pos: [f32; 3],
    pub tangent: [f32; 3],
    pub yaw_rad: f32,
    pub town_flags: u32,
    pub target_node: i32,
    pub module_name: Option<String>,
    pub room_name: Option<String>,
}

/// Snapshot of a road position's parameters and owning module/room names (`Road_GetRoadParameters`).
#[derive(Debug, Clone, PartialEq)]
pub struct RoadParametersSnapshot<'a> {
    pub kind: i32,
    pub flags: u32,
    pub width: f64,
    pub module_name: Option<&'a str>,
    pub room_name: Option<&'a str>,
    pub param_a: u32,
    pub param_b: u32,
    pub surface_kind: u32,
    pub room_id: i32,
    pub module_id: i32,
}

/// Summary of a vehicle descriptor for dev-menu inspection (`Ai_GetVehicleDescrInfo`).
#[derive(Debug, Clone, PartialEq)]
pub struct VehicleDescrSummary<'a> {
    pub kind: i32,
    pub tech_type_idx: i32,
    pub owner_kind: i32,
    pub weight_param: f64,
    pub display_name: Option<&'a str>,
}

/// Single player entry inside [`OracleWorldSnapshot`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct OraclePlayerEntry {
    pub vr_id: i32,
    pub kind: i32,
    pub place: i32,
    pub pos: [f64; 3],
}

/// Pointer-free deterministic AI snapshot backing `Ai_FillOracleSnapshot`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct OracleWorldSnapshot {
    pub ai_time: f64,
    pub world_loaded: bool,
    pub player_count: i32,
    pub logged_players: usize,
    pub players: [OraclePlayerEntry; 8],
}

fn emit_player_spatial_diag(host: &mut dyn AiHost, diag: PlayerSpatialDiag) {
    match diag {
        PlayerSpatialDiag::InvalidPlayerId { line } => {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                line,
                "Invalid id",
                "PlayerId",
                "()",
            ));
        }
        PlayerSpatialDiag::Road(d) => emit_spatial_diag(host, d),
    }
}

impl AiWorld {
    /// Monotonic catalog generation incremented by `reset`, `initialize`, and `start_game`.
    #[must_use]
    pub fn catalog_generation(&self) -> u64 {
        self.catalog_generation
    }

    /// Returns the service resource factor at `(slot, option)` (`Table68cc08_Get`).
    #[must_use]
    pub fn service_resource_price(&self, slot: usize, option: usize) -> f64 {
        self.resources
            .get(slot)
            .and_then(|entry| entry.options.get(option))
            .map_or(0.0, |opt| opt.factor)
    }

    /// Resolves a room name to its numeric room ID, or `-1` when unknown (`AI_Make449c40`).
    #[must_use]
    pub fn room_id_by_name(&self, name: &str) -> i32 {
        self.room_name_map
            .get(name)
            .copied()
            .map_or(-1, |idx| idx as i32)
    }

    /// Returns the loaded module name at `idx` (`Name68d0d8`).
    #[must_use]
    pub fn module_name(&self, idx: usize) -> Option<&str> {
        self.modules.get(idx).map(|m| m.name.as_str())
    }

    /// Number of loaded road edges (`Road_FirstId` / `Road_NextId`).
    #[must_use]
    pub fn road_count(&self) -> usize {
        self.road_net.edges.len()
    }

    /// Number of loaded road nodes (`Node_FirstId` / `Node_NextId`).
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.road_net.nodes.len()
    }

    /// Number of loaded towns (`Town_FirstId` / `Ai_TownCount`).
    #[must_use]
    pub fn town_count(&self) -> usize {
        self.towns.len()
    }

    /// Number of loaded service stations (`List68cbe8_FirstId`).
    #[must_use]
    pub fn service_count(&self) -> usize {
        self.services.len()
    }

    /// Number of loaded obstacles (`List68cc18_FirstId`).
    #[must_use]
    pub fn obstacle_count(&self) -> usize {
        self.obstacles.len()
    }

    /// Number of loaded vehicle descriptors (`Ai_VehicleDescrCount`).
    #[must_use]
    pub fn vehicle_descr_count(&self) -> usize {
        self.vehicles.len()
    }

    /// Returns `(from_node, to_node)` for `road_id`, or `(-1, -1)` if out of range (`Ai_RoadEdgeNodeIdsById`).
    #[must_use]
    pub fn road_edge_node_ids(&self, road_id: i32) -> (i32, i32) {
        let Ok(idx) = usize::try_from(road_id) else {
            return (-1, -1);
        };
        let Some(edge) = self.road_net.edges.get(idx) else {
            return (-1, -1);
        };
        (edge.from_node, edge.to_node)
    }

    /// Number of geometric road objects attached to `road_id` (`Ai_RoadObjectCount`).
    #[must_use]
    pub fn road_object_count(&self, road_id: i32) -> i32 {
        let Ok(idx) = usize::try_from(road_id) else {
            return 0;
        };
        self.road_net
            .edges
            .get(idx)
            .map_or(0, |edge| edge.objects.len() as i32)
    }

    /// Advances road object `(road_id, obj_idx)` parametrically by `step` (`Ai_RoadObjectAdvance`).
    /// Returns `1` when finished or out of bounds, `0` while still inside the object.
    pub fn road_object_advance(
        &self,
        road_id: i32,
        obj_idx: i32,
        t: &mut f64,
        step: f64,
        segment: &mut i32,
    ) -> i32 {
        let (Ok(r_idx), Ok(o_idx)) = (usize::try_from(road_id), usize::try_from(obj_idx)) else {
            return 1;
        };
        let Some(obj) = self
            .road_net
            .edges
            .get(r_idx)
            .and_then(|e| e.objects.get(o_idx))
        else {
            return 1;
        };
        i32::from(obj.shape.step_param(t, step, segment))
    }

    /// Start position of `road_id` (`Road_StartOf`).
    pub fn road_start_of(&self, road_id: i32, host: &mut dyn AiHost) -> PositionId {
        start_of(
            road_id,
            self.road_net.node_count(),
            self.road_net.edge_count(),
            |idx| {
                self.road_net
                    .edges
                    .get(idx as usize)
                    .map_or(-1, |e| e.from_node)
            },
            |diag| match diag {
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
                    let a = self
                        .node_meta
                        .get(node_a as usize)
                        .map_or("", |m| m.name.as_str());
                    let b = self
                        .node_meta
                        .get(node_b as usize)
                        .map_or("", |m| m.name.as_str());
                    host.on_diagnostic(AiDiagnostic::new(
                        0,
                        1,
                        1086,
                        "Can node find road connecting",
                        a,
                        b,
                    ));
                }
            },
        )
    }

    /// Evaluates road parameters and module/room names for `pos` (`Road_GetRoadParameters`).
    pub fn road_get_parameters(
        &self,
        pos: PositionId,
        host: &mut dyn AiHost,
    ) -> RoadParametersSnapshot<'_> {
        let rp = self
            .road_net
            .road_parameters(pos, |d| emit_spatial_diag(host, d));
        match rp.kind {
            RoadParametersKind::NodeOnly => {
                let module_name = usize::try_from(rp.module_id)
                    .ok()
                    .and_then(|i| self.modules.get(i))
                    .map(|m| m.name.as_str())
                    .filter(|s| !s.is_empty());
                let room_name = rp.room_name.filter(|s| !s.is_empty());
                RoadParametersSnapshot {
                    kind: 1,
                    flags: 0,
                    width: 0.0,
                    module_name,
                    room_name,
                    param_a: 0,
                    param_b: 0,
                    surface_kind: 0,
                    room_id: rp.room_id,
                    module_id: rp.module_id,
                }
            }
            RoadParametersKind::OnRoad => RoadParametersSnapshot {
                kind: 2,
                flags: rp.flags,
                width: rp.width,
                module_name: rp.module_name.filter(|s| !s.is_empty()),
                room_name: rp.room_name.filter(|s| !s.is_empty()),
                param_a: rp.param_a,
                param_b: rp.param_b,
                surface_kind: rp.surface_kind,
                room_id: rp.room_id,
                module_id: rp.module_id,
            },
            RoadParametersKind::None => RoadParametersSnapshot {
                kind: 0,
                flags: 0,
                width: 0.0,
                module_name: None,
                room_name: None,
                param_a: 0,
                param_b: 0,
                surface_kind: 0,
                room_id: -1,
                module_id: -1,
            },
        }
    }

    /// Advances `pos` along its single road edge (`Ai_AdvancePositionRoad`).
    pub fn road_advance_position(
        &self,
        pos: PositionId,
        offset: &mut f64,
        host: &mut dyn AiHost,
    ) -> PositionId {
        self.road_net
            .advance_position_road(pos, offset, |d| emit_spatial_diag(host, d))
    }

    /// Single-precision 3D coordinates of `pos` (`Ai_GetCoordinatesPos`).
    pub fn road_coordinates_f32(&self, pos: PositionId, host: &mut dyn AiHost) -> [f32; 3] {
        self.road_net
            .coordinates_f32(pos, |d| emit_spatial_diag(host, d))
    }

    /// Single-precision tangent vector at `pos` (`Ai_GetTangent`).
    pub fn road_tangent_f32(&self, pos: PositionId, host: &mut dyn AiHost) -> [f32; 3] {
        self.road_net
            .tangent_f32(pos, |d| emit_spatial_diag(host, d))
    }

    /// Single-precision 4×3 orientation matrix at `pos` (`Ai_GetOrientationF`).
    pub fn road_orientation_f32(&self, pos: PositionId, host: &mut dyn AiHost) -> [f32; 12] {
        self.road_net
            .orientation_f32(pos, |d| emit_spatial_diag(host, d))
    }

    /// Extracts owned hops and spatial metadata for `player_id`.
    fn player_spatial_info(
        &self,
        player_id: Option<PlayerId>,
        is_sentinel: bool,
    ) -> (Vec<Hop>, Option<(PositionId, bool, bool)>) {
        if is_sentinel {
            return (Vec::new(), None);
        }
        let Some(pid) = player_id else {
            return (Vec::new(), None);
        };
        let Some(pl) = self.players.get(&pid) else {
            return (Vec::new(), None);
        };
        let hops = Self::wire_to_hops(&pl.hops);
        let at_target = self.player_at_target(pid);
        let has_goods = self.player_first_goods(pid).is_some();
        (hops, Some((pl.pos, at_target, has_goods)))
    }

    /// Smoothed 4×3 orientation matrix for `player_id` at `pos` (`Ai_GetOrientationSmoothedF`).
    pub fn player_orientation_smoothed_f32(
        &self,
        player_id: Option<PlayerId>,
        is_sentinel: bool,
        pos: PositionId,
        host: &mut dyn AiHost,
    ) -> [f32; 12] {
        let (hops, meta) = self.player_spatial_info(player_id, is_sentinel);
        let target = if is_sentinel {
            PlayerSpatialTarget::Sentinel
        } else if let Some((current_pos, at_target, has_goods)) = meta {
            PlayerSpatialTarget::Valid(PlayerRouteRef {
                hops: &hops,
                current_pos,
                at_target,
                has_goods,
            })
        } else {
            PlayerSpatialTarget::Invalid
        };
        orientation_smoothed_for_player_f32(&self.road_net, target, pos, |d| {
            emit_player_spatial_diag(host, d)
        })
    }

    /// Canonical right-hand lane orientation for `pos` (`Ai_GetRightDirectionOf`).
    pub fn road_right_direction_of(&self, pos: PositionId, host: &mut dyn AiHost) -> PositionId {
        self.road_net
            .right_direction_of(pos, |d| emit_spatial_diag(host, d))
    }

    /// Player-aware right-hand direction for `pos` (`Ai_GetRightDirection`).
    pub fn player_right_direction(
        &mut self,
        player_id: Option<PlayerId>,
        is_sentinel: bool,
        pos: PositionId,
        host: &mut dyn AiHost,
    ) -> PositionId {
        let dest_pos = player_id
            .and_then(|pid| self.player_first_goods(pid))
            .map(|ord| {
                let town_node = usize::try_from(ord.dest_town)
                    .ok()
                    .map_or(-1, |idx| self.town_id(idx));
                PositionId::at_node(town_node)
            });
        let (hops, meta) = self.player_spatial_info(player_id, is_sentinel);
        let target = if is_sentinel {
            PlayerSpatialTarget::Sentinel
        } else if let Some((current_pos, at_target, has_goods)) = meta {
            PlayerSpatialTarget::Valid(PlayerRouteRef {
                hops: &hops,
                current_pos,
                at_target,
                has_goods,
            })
        } else {
            PlayerSpatialTarget::Invalid
        };
        let road_net = &self.road_net;
        let route_tables = &mut self.route_tables;
        let host_cell = core::cell::RefCell::new(host);
        right_direction_for_player(
            road_net,
            target,
            pos,
            |adjusted| {
                let dest = dest_pos?;
                let mut h = host_cell.borrow_mut();
                let mut adapter = NetworkRouteAdapter {
                    road_net,
                    route_tables,
                    host: *h,
                };
                let mut route =
                    find_position_route(&mut adapter, 0, adjusted, dest, DEFAULT_NODE_SNAP_EPSILON)
                        .hops;
                orient_hops(
                    &mut route,
                    |edge_id| {
                        road_net.edges.get(edge_id as usize).map_or(
                            EdgeEndpoints {
                                from_node: -1,
                                to_node: -1,
                            },
                            |e| EdgeEndpoints {
                                from_node: e.from_node,
                                to_node: e.to_node,
                            },
                        )
                    },
                    |_dup| {},
                    |err, _| {
                        h.on_diagnostic(AiDiagnostic::new(
                            0,
                            err.level(),
                            err.line(),
                            err.message(),
                            "",
                            "",
                        ));
                    },
                );
                route.first().map(|hop| hop.dir)
            },
            |d| emit_player_spatial_diag(*host_cell.borrow_mut(), d),
        )
    }

    /// Projects `v` onto `player_id`'s route hops (`Ai_FindPositionOnTrajectory`).
    pub fn find_position_on_trajectory(
        &self,
        player_id: PlayerId,
        v: [f32; 3],
        host: &mut dyn AiHost,
    ) -> PositionId {
        let Some(pl) = self.players.get(&player_id) else {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                16144,
                "Invalid id",
                "PlayerId",
                "()",
            ));
            return PositionId::nowhere();
        };
        let hops = Self::wire_to_hops(&pl.hops);
        let pr = PlayerRouteRef {
            hops: &hops,
            current_pos: pl.pos,
            at_target: self.player_at_target(player_id),
            has_goods: self.player_first_goods(player_id).is_some(),
        };
        find_player_position_on_trajectory(&self.road_net, pr, v, |d| emit_spatial_diag(host, d))
    }

    /// Projects `v` onto `player_id`'s route hops bounded by `[from, to]` (`Ai_FindPositionOnATrajectory2`).
    pub fn find_position_on_trajectory2(
        &self,
        player_id: PlayerId,
        v: [f32; 3],
        from: PositionId,
        to: PositionId,
        host: &mut dyn AiHost,
    ) -> PositionId {
        let Some(pl) = self.players.get(&player_id) else {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                16216,
                "Invalid id",
                "PlayerId",
                "()",
            ));
            return PositionId::nowhere();
        };
        let hops = Self::wire_to_hops(&pl.hops);
        let pr = PlayerRouteRef {
            hops: &hops,
            current_pos: pl.pos,
            at_target: self.player_at_target(player_id),
            has_goods: self.player_first_goods(player_id).is_some(),
        };
        find_player_position_on_trajectory2(&self.road_net, pr, v, from, to, |d| {
            emit_spatial_diag(host, d)
        })
    }

    /// World-wide road position projection skipping hidden `0x20` objects (`Ai_GetPositionIdV`).
    pub fn get_position_id_v(&self, x: f32, y: f32, z: f32, host: &mut dyn AiHost) -> PositionId {
        self.road_net
            .get_position_id_v([x, y, z], |d| emit_spatial_diag(host, d))
    }

    /// Room-scoped road position projection including `0x20` objects (`Ai_GetPositionIdRV` /
    /// `HT2_ROAD_ROOM_MODE_RV`).
    pub fn get_position_id_rv(
        &self,
        room: i32,
        x: f32,
        y: f32,
        z: f32,
        host: &mut dyn AiHost,
    ) -> PositionId {
        self.road_net
            .get_position_id_rv(room, [x, y, z], |d| emit_spatial_diag(host, d))
    }

    /// Flags bitmask on road `node_id` (`Node_Flags`).
    #[must_use]
    pub fn node_flags(&self, node_id: i32) -> u32 {
        usize::try_from(node_id)
            .ok()
            .and_then(|idx| self.road_net.nodes.get(idx))
            .map_or(0, |n| n.flags)
    }

    /// Name of road `node_id` (`Node_Name`).
    #[must_use]
    pub fn node_name(&self, node_id: i32) -> Option<&str> {
        usize::try_from(node_id)
            .ok()
            .and_then(|idx| self.node_meta.get(idx))
            .map(|m| m.name.as_str())
    }

    /// Localized/display title of `town_idx` (`Town_Field12`).
    #[must_use]
    pub fn town_title(&self, town_idx: usize) -> Option<&str> {
        self.towns.get(town_idx).map(|t| t.title.as_str())
    }

    /// Raw internal script name of `town_idx` (`Ai_TownRawName`).
    #[must_use]
    pub fn town_raw_name(&self, town_idx: usize) -> Option<&str> {
        self.towns.get(town_idx).map(|t| t.name.as_str())
    }

    /// Flags bitmask on `town_idx` (`Town_Flags`).
    #[must_use]
    pub fn town_flags(&self, town_idx: usize) -> u32 {
        self.towns.get(town_idx).map_or(0, |t| t.extra_i96 as u32)
    }

    /// Unload node or first valid entry node ID of `town_idx`, or `-1`
    /// (`Ai_TownFirstNodeId` / `Town_IdOrFirst`).
    #[must_use]
    pub fn town_first_node_id(&self, town_idx: usize) -> i32 {
        self.town_id_or_first(town_idx)
    }

    /// Number of entry slots in `town_idx` (`Ai_TownEntryCount`).
    #[must_use]
    pub fn town_entry_count(&self, town_idx: usize) -> usize {
        self.towns.get(town_idx).map_or(0, |t| t.entries.len())
    }

    /// Whether `town_idx`'s entry `entry_idx` is a delivery entry (`flags & 1 != 0`) (`Ai_TownEntryIsDelivery`).
    #[must_use]
    pub fn town_entry_is_delivery(&self, town_idx: usize, entry_idx: usize) -> bool {
        self.towns
            .get(town_idx)
            .and_then(|t| t.entries.get(entry_idx))
            .is_some_and(|e| (e.flags & 1) != 0)
    }

    /// World sort-key ID of `town_idx` (`Ai_TownWorldId`).
    #[must_use]
    pub fn town_world_id(&self, town_idx: usize) -> i32 {
        self.towns.get(town_idx).map_or(-1, |t| t.sort_key)
    }

    /// Classifies `town_idx` as a regular base, special warehouse, or fuel depot from `Town_Flags`.
    #[must_use]
    pub fn town_kind(&self, town_idx: usize) -> Option<TownKind> {
        let flags = self.towns.get(town_idx)?.extra_i96 as u32;
        if (flags & 1) != 0 {
            Some(TownKind::FuelDepot)
        } else if (flags & 2) != 0 {
            Some(TownKind::Warehouse)
        } else {
            Some(TownKind::Base)
        }
    }

    /// Computes a deterministic on-road approach pose `approach_dist_m` meters before `town_idx`'s
    /// unload node (or explicit `entry_idx` node), facing straight into the dock trigger.
    ///
    /// For multi-dock bases (`unload_node` plus distinct loading entries), computes the base axis
    /// from `unload_node` toward the loading warehouses (`unload -> load`) and selects the incident
    /// road edge approaching `target_node` along that axis (falling back to direct axis backoff if
    /// no incident edge aligns). For single-dock warehouses/fuel depots, prefers incoming
    /// non-courtyard road edges (`edges_in`) backed up along the spline.
    pub fn town_approach_pose(
        &self,
        town_idx: usize,
        entry_idx: Option<usize>,
        approach_dist_m: f32,
        host: &mut dyn AiHost,
    ) -> Option<TownApproachPose> {
        let town = self.towns.get(town_idx)?;
        let town_flags = town.extra_i96 as u32;
        let target_node = match entry_idx {
            Some(ei) => town.entries.get(ei)?.node_id,
            None => {
                // Retail Town_IdOrFirst: prefer unload_node or first dock entry; primary_node is
                // the 2D minimap label pin and can sit off-road in empty void (e.g. fuel depots).
                let dock = self.town_id_or_first(town_idx);
                if dock >= 0 { dock } else { town.primary_node }
            }
        };
        let node_idx = usize::try_from(target_node).ok()?;
        let node = self.road_net.nodes.get(node_idx)?;
        let node_pos = [node.pos.x as f32, node.pos.y as f32, node.pos.z as f32];
        let node_module = usize::try_from(node.module_id)
            .ok()
            .and_then(|i| self.modules.get(i))
            .map(|m| m.name.clone())
            .or_else(|| node.module_name.clone());
        let node_room = node.room_name.clone();

        // Compute base axis from unload dock toward loading warehouses (unload -> load).
        let base_axis: Option<[f32; 2]> = usize::try_from(town.unload_node)
            .ok()
            .and_then(|u_idx| self.road_net.nodes.get(u_idx))
            .and_then(|u_node| {
                let mut sum_x = 0.0_f64;
                let mut sum_y = 0.0_f64;
                let mut count = 0_u32;
                for e in &town.entries {
                    if e.node_id >= 0
                        && e.node_id != town.unload_node
                        && (e.flags & 1) == 0
                        && let Ok(li) = usize::try_from(e.node_id)
                        && let Some(ln) = self.road_net.nodes.get(li)
                    {
                        sum_x += ln.pos.x;
                        sum_y += ln.pos.y;
                        count += 1;
                    }
                }
                if count == 0 {
                    return None;
                }
                let dx = sum_x / f64::from(count) - u_node.pos.x;
                let dy = sum_y / f64::from(count) - u_node.pos.y;
                let len = dx.hypot(dy);
                (len > 1e-3).then_some([(dx / len) as f32, (dy / len) as f32])
            });

        let dist = if approach_dist_m.is_finite() && approach_dist_m > 0.0 {
            f64::from(approach_dist_m)
        } else {
            0.0
        };

        let edge_count = self.road_net.edge_count();
        let node_count = self.road_net.node_count();

        // Candidate (priority_tier, edge_id, reversed_from_start):
        // tier 0: incoming road edge without courtyard flag 0x20
        // tier 1: incoming road edge with courtyard flag 0x20
        // tier 2: outgoing edge traversed backward toward target_node (non-courtyard)
        // tier 3: outgoing edge traversed backward toward target_node (courtyard)
        let mut candidates: Vec<(u8, i32, bool)> = Vec::new();
        for &eid in &node.edges_in {
            if let Ok(eu) = usize::try_from(eid)
                && let Some(edge) = self.road_net.edges.get(eu)
                && !edge.objects.is_empty()
            {
                let courtyard = edge.objects.last().is_some_and(|o| (o.flags & 0x20) != 0);
                candidates.push((u8::from(courtyard), eid, false));
            }
        }
        for &eid in &node.edges_out {
            if let Ok(eu) = usize::try_from(eid)
                && let Some(edge) = self.road_net.edges.get(eu)
                && !edge.objects.is_empty()
            {
                let courtyard = edge.objects.first().is_some_and(|o| (o.flags & 0x20) != 0);
                candidates.push((2 + u8::from(courtyard), eid, true));
            }
        }
        candidates.sort_unstable();

        let eval_candidate = |eid: i32, reversed: bool, host: &mut dyn AiHost| {
            let edge = &self.road_net.edges[eid as usize];
            let backed_pos = if !reversed {
                let end_pos = end_of(
                    eid,
                    node_count,
                    edge_count,
                    |_| {
                        let obj_cnt = edge.objects.len() as i32;
                        let last_segs = edge.objects.last().map_or(0, |o| o.shape.segment_count());
                        (edge.to_node, obj_cnt, last_segs)
                    },
                    |_| {},
                );
                if dist > 0.0 {
                    let mut off = -dist;
                    self.road_advance_position(end_pos, &mut off, host)
                } else {
                    end_pos
                }
            } else {
                let start_pos = start_of(eid, node_count, edge_count, |_| edge.from_node, |_| {});
                if dist > 0.0 {
                    let mut off = dist;
                    self.road_advance_position(start_pos, &mut off, host)
                } else {
                    start_pos
                }
            };

            let pos = self.road_coordinates_f32(backed_pos, host);
            let mut tg = self.road_tangent_f32(backed_pos, host);
            if reversed {
                tg = [-tg[0], -tg[1], -tg[2]];
            }
            // Align heading toward the dock node when tangent is degenerate or pointing away.
            let to_node = [
                node_pos[0] - pos[0],
                node_pos[1] - pos[1],
                node_pos[2] - pos[2],
            ];
            let to_len2 = to_node[0] * to_node[0] + to_node[1] * to_node[1];
            let tg_len2 = tg[0] * tg[0] + tg[1] * tg[1];
            if tg_len2 <= 1e-6 && to_len2 > 1e-6 {
                let inv = 1.0 / to_len2.sqrt();
                tg = [to_node[0] * inv, to_node[1] * inv, 0.0];
            } else if to_len2 > 1e-4 && (tg[0] * to_node[0] + tg[1] * to_node[1]) < 0.0 {
                tg = [-tg[0], -tg[1], -tg[2]];
            }
            let dir_xy = if to_len2 > 1e-4 {
                let inv = 1.0 / to_len2.sqrt();
                [to_node[0] * inv, to_node[1] * inv]
            } else if tg_len2 > 1e-6 {
                let inv = 1.0 / tg_len2.sqrt();
                [tg[0] * inv, tg[1] * inv]
            } else {
                [0.0, 1.0]
            };
            (backed_pos, pos, tg, dir_xy)
        };

        let chosen = if let Some([ax, ay]) = base_axis
            && entry_idx.is_none()
            && dist <= 25.0
        {
            // Place straight behind the unload dock along -(unload -> load) so curved courtyard
            // splines never turn the truck sideways, and resolve the exact room at the landed point.
            let pos = [
                node_pos[0] - ax * (dist as f32),
                node_pos[1] - ay * (dist as f32),
                node_pos[2],
            ];
            let landed_pos = self.road_net.get_position_id_all(
                openkor_math::DVec3::new(f64::from(pos[0]), f64::from(pos[1]), f64::from(pos[2])),
                |_| {},
            );
            let rp = self.road_get_parameters(landed_pos, host);
            let module_name = rp.module_name.map(str::to_owned).or(node_module);
            let room_name = rp.room_name.map(str::to_owned).or(node_room);
            return Some(TownApproachPose {
                pos,
                tangent: [ax, ay, 0.0],
                yaw_rad: -(ax.atan2(ay)),
                town_flags,
                target_node,
                module_name,
                room_name,
            });
        } else if let Some([ax, ay]) = base_axis {
            let mut best: Option<(f32, PositionId, [f32; 3], [f32; 3])> = None;
            for &(_tier, eid, reversed) in &candidates {
                let (backed_pos, pos, tg, dir_xy) = eval_candidate(eid, reversed, host);
                let align = dir_xy[0] * ax + dir_xy[1] * ay;
                if align > 0.5 && best.as_ref().is_none_or(|b| align > b.0 + 1e-4) {
                    best = Some((align, backed_pos, pos, tg));
                }
            }
            if let Some((_, backed_pos, pos, tg)) = best {
                Some((backed_pos, pos, tg))
            } else {
                let pos = [
                    node_pos[0] - ax * (dist as f32),
                    node_pos[1] - ay * (dist as f32),
                    node_pos[2],
                ];
                return Some(TownApproachPose {
                    pos,
                    tangent: [ax, ay, 0.0],
                    yaw_rad: -(ax.atan2(ay)),
                    town_flags,
                    target_node,
                    module_name: node_module,
                    room_name: node_room,
                });
            }
        } else {
            candidates.first().map(|&(_, eid, reversed)| {
                let (backed_pos, pos, tg, _) = eval_candidate(eid, reversed, host);
                (backed_pos, pos, tg)
            })
        };

        if let Some((backed_pos, pos, tg)) = chosen {
            let yaw_rad = if tg[0] * tg[0] + tg[1] * tg[1] > 1e-6 {
                -(tg[0].atan2(tg[1]))
            } else {
                0.0
            };
            let rp = self.road_get_parameters(backed_pos, host);
            let module_name = rp.module_name.map(str::to_owned).or(node_module);
            let room_name = rp.room_name.map(str::to_owned).or(node_room);
            return Some(TownApproachPose {
                pos,
                tangent: tg,
                yaw_rad,
                town_flags,
                target_node,
                module_name,
                room_name,
            });
        }

        Some(TownApproachPose {
            pos: node_pos,
            tangent: [0.0, 1.0, 0.0],
            yaw_rad: 0.0,
            town_flags,
            target_node,
            module_name: node_module,
            room_name: node_room,
        })
    }

    /// Spawns a registered scenario AI driver (`role_kind`, default `8` = ordinary transient AI
    /// traffic `GHOST`, non-dealer on CB radio) at `pos` with explicit tractor and optional
    /// semitrailer vehicle descriptor indices, assigns a valid driver identity/portrait, marks the
    /// vehicle live (`flags |= 1`), and plans an active forward route (`hops`) so the truck
    /// immediately drives along the road.
    pub fn spawn_scenario_trucker(
        &mut self,
        pos: PositionId,
        tractor_descr_idx: i32,
        trailer_descr_idx: Option<i32>,
        role_kind: i32,
        host: &mut dyn AiHost,
    ) -> Option<PlayerId> {
        let tractor_u = usize::try_from(tractor_descr_idx).ok()?;
        if tractor_u >= self.vehicles.len() {
            return None;
        }
        if let Some(tr_idx) = trailer_descr_idx {
            let tr_u = usize::try_from(tr_idx).ok()?;
            if tr_u >= self.vehicles.len() {
                return None;
            }
        }
        let kind = if role_kind > 0 { role_kind } else { 8 };
        let name = self.unique_name("SCN_AI");
        let pid = self.add_player(name);
        let start_pt = self.road_net.point_of(pos, |_| {});
        if let Some(pl) = self.players.get_mut(&pid) {
            pl.kind = kind;
            pl.money = self.globals.start_money;
            pl.primary_vehicle = Some(new_driver_vehicle(tractor_descr_idx));
            pl.trailer_vehicle = trailer_descr_idx.map(new_driver_vehicle);
            pl.transform[9] = start_pt.x;
            pl.transform[10] = start_pt.y;
            pl.transform[11] = start_pt.z;
        }
        if !self.names.is_empty() {
            self.assign_player_identity(pid, kind, host);
        }
        self.register_player(pid);
        self.set_player_position(pid, pos, host);

        // Plan a forward multi-segment road route along the truck's travel direction so the AI
        // immediately accelerates and cruises down the highway instead of braking to 0 km/h.
        // Note: `road_tangent_f32` already negates the spline tangent when `(pos.flags & 1) != 0`.
        let fwd = self.road_tangent_f32(pos, host);
        let fwd_len = fwd[0].hypot(fwd[1]);
        let mut routed = false;
        if fwd_len > 1e-4 && self.road_net.nodes.len() > 1 {
            let fx = f64::from(fwd[0] / fwd_len);
            let fy = f64::from(fwd[1] / fwd_len);
            let mut candidates: Vec<(f64, i32)> = Vec::new();
            for (ni, nd) in self.road_net.nodes.iter().enumerate() {
                if nd.edges_in.is_empty() && nd.edges_out.is_empty() {
                    continue;
                }
                let dx = nd.pos.x - start_pt.x;
                let dy = nd.pos.y - start_pt.y;
                let dist = dx.hypot(dy);
                if !(250.0..=6000.0).contains(&dist) {
                    continue;
                }
                let align = (dx * fx + dy * fy) / dist;
                if align > 0.65 {
                    // Prefer nodes ~3500 m straight ahead so the convoy cruises down the highway
                    // before retail act_on_arrival picks the next random destination.
                    let score = align * 2000.0 - (dist - 3500.0).abs() * 0.25;
                    candidates.push((score, ni as i32));
                }
            }
            candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for &(_, dest_node) in candidates.iter().take(6) {
                self.set_player_position(pid, pos, host);
                self.player_go_to(pid, PositionId::at_node(dest_node), 1, host);
                if let Some((has_hops, cur_pos)) =
                    self.players.get(&pid).map(|p| (!p.hops.is_empty(), p.pos))
                    && has_hops
                {
                    let rt = self.road_tangent_f32(cur_pos, host);
                    if f64::from(rt[0]) * fx + f64::from(rt[1]) * fy > 0.0 {
                        routed = true;
                        break;
                    }
                }
            }
        }
        if !routed && self.road_net.nodes.len() > 1 {
            self.arrive_at(pid, pos, host);
        }
        if let Some(pl) = self.players.get_mut(&pid) {
            // Host instantiates the vehicle directly without event 1; mark b792=true so retail
            // remove_player() delivers event 7 (Media_AiEvent) to destroy the live TruckCar before
            // erasing PlayerId, and stamp created_time so kind==8 despawn timer counts from spawn.
            pl.b792 = true;
            pl.created_time = self.globals.last_event_time;
            pl.flags |= 1;
            pl.refresh_flags();
        }
        let _ = self.player_update_flags_get(pid);
        Some(pid)
    }

    /// Cleanly removes a scenario-spawned AI driver from `AiWorld`, restoring vehicle descriptor
    /// reservation counts without leaking players, vehicle reservations, or trailer records.
    pub fn remove_scenario_player(&mut self, player_id: PlayerId, host: &mut dyn AiHost) -> bool {
        let Some(pl) = self.players.get(&player_id) else {
            return false;
        };
        let veh_descr = pl
            .primary_vehicle
            .as_ref()
            .map(|v| v.vehicle_descr_idx)
            .unwrap_or(-1);
        let prev_active = usize::try_from(veh_descr)
            .ok()
            .and_then(|i| self.vehicles.get(i))
            .map(|v| v.active_count);
        self.remove_player(player_id, host);
        let removed = !self.players.contains_key(&player_id);
        if removed
            && let (Ok(i), Some(prev)) = (usize::try_from(veh_descr), prev_active)
            && let Some(vd) = self.vehicles.get_mut(i)
        {
            // Compensate both `register_player` (+1) and retail `unregister_player` quirk (+1).
            vd.active_count = (prev - 1).max(0);
        }
        removed
    }

    /// Summary of `vehicles[idx]` (`Ai_GetVehicleDescrInfo`).
    #[must_use]
    pub fn vehicle_descr_info(&self, idx: usize) -> Option<VehicleDescrSummary<'_>> {
        let vd: &VehicleDescr = self.vehicles.get(idx)?;
        Some(VehicleDescrSummary {
            kind: vd.class as i32,
            tech_type_idx: vd.tech_type_idx,
            owner_kind: vd.owner_kind,
            weight_param: vd.weight_param,
            display_name: (!vd.display_name.is_empty()).then_some(vd.display_name.as_str()),
        })
    }

    /// Current race state (`Ai_RaceState` / `g_66c6e0`).
    #[must_use]
    pub fn race_state(&self) -> i32 {
        self.globals.i6e0
    }

    /// Whether a race start is pending (`Ai_RacePending` / `g_68d168 != 0`).
    #[must_use]
    pub fn race_pending(&self) -> bool {
        self.globals.b168 != 0
    }

    /// First player ID in deterministic creation order (`Players_First`).
    #[must_use]
    pub fn player_first(&self) -> Option<PlayerId> {
        self.players.keys().next().copied()
    }

    /// Next player ID strictly after `after` (`Players_Next`).
    #[must_use]
    pub fn player_next(&self, after: PlayerId) -> Option<PlayerId> {
        use std::ops::Bound;
        self.players
            .range((Bound::Excluded(after), Bound::Unbounded))
            .next()
            .map(|(&id, _)| id)
    }

    /// First present ID in deterministic order (`List68cf6c_First`).
    #[must_use]
    pub fn present_first(&self) -> Option<u32> {
        self.presents.keys().next().copied()
    }

    /// Next present ID strictly after `after` (`List68cf6c_Next`).
    #[must_use]
    pub fn present_next(&self, after: u32) -> Option<u32> {
        use std::ops::Bound;
        self.presents
            .range((Bound::Excluded(after), Bound::Unbounded))
            .next()
            .map(|(&id, _)| id)
    }

    /// Host vehicle resource handle on `present_id` (`Rec_Field0`).
    #[must_use]
    pub fn present_vehicle_id(&self, present_id: u32) -> i32 {
        self.presents
            .get(&present_id)
            .map_or(-1, |pr| pr.category_flags as i32)
    }

    /// Current road [`PositionId`] of `player_id` (`Ai_GetPositionId`).
    pub fn player_position(&self, player_id: PlayerId, host: &mut dyn AiHost) -> PositionId {
        if !self.check_player_id(player_id, 14886, host) {
            return PositionId::nowhere();
        }
        self.players
            .get(&player_id)
            .map_or_else(PositionId::nowhere, |p| p.pos)
    }

    /// Current host vehicle resource ID of `player_id`, or `-1` (`Player_VehicleId`).
    #[must_use]
    pub fn player_vehicle_id(&self, player_id: PlayerId) -> i32 {
        self.players.get(&player_id).map_or(-1, |p| p.vr_id)
    }

    /// Whether `player_id` currently has route hops (`Player_HasWaypoints`).
    #[must_use]
    pub fn player_has_waypoints(&self, player_id: PlayerId) -> bool {
        self.players
            .get(&player_id)
            .is_some_and(|p| !p.hops.is_empty())
    }

    /// Lane index of `player_id` (`Player_LaneIndex` / `i720`).
    #[must_use]
    pub fn player_lane_index(&self, player_id: PlayerId) -> i32 {
        self.players.get(&player_id).map_or(0, |p| p.dw720 as i32)
    }

    /// Prescribed advance distance `d496` of `player_id` (`Player_Advance496`).
    #[must_use]
    pub fn player_advance(&self, player_id: PlayerId) -> f64 {
        self.players.get(&player_id).map_or(0.0, |p| p.d496)
    }

    /// Sets company color/logo index `i148` on `player_id` (`Player_SetColor148`).
    pub fn player_set_color(&mut self, player_id: PlayerId, color: i32) {
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.logo_idx = color;
        }
    }

    /// Returns `(position, total)` race standing for `player_id` (`Player_GetRaceStanding`).
    #[must_use]
    pub fn player_race_standing(&self, player_id: PlayerId) -> (i32, i32) {
        self.players
            .get(&player_id)
            .map_or((0, 0), |p| (p.dw520 as i32, p.dw516 as i32))
    }

    /// Number of active licences on `player_id` (`Player_LicenceCount`).
    #[must_use]
    pub fn player_licence_count(&self, player_id: PlayerId) -> i32 {
        self.players
            .get(&player_id)
            .map_or(0, |p| p.licences.len() as i32)
    }

    /// Returns whether the singleplayer license-win clip (`trw.bne`) was already played (`DEV-025`).
    #[must_use]
    pub fn player_licence_movie_shown(&self, player_id: PlayerId) -> bool {
        self.players
            .get(&player_id)
            .is_some_and(|p| p.licence_movie_shown)
    }

    /// Marks the singleplayer license-win clip (`trw.bne`) as shown for `player_id` (`DEV-025`).
    pub fn mark_player_licence_movie_shown(&mut self, player_id: PlayerId) {
        if let Some(p) = self.players.get_mut(&player_id) {
            p.licence_movie_shown = true;
            p.reserved24[..8].copy_from_slice(&1.0_f64.to_le_bytes());
        }
    }

    /// Turn signal bitmask `dw652` on `player_id` (`Player_TurnSignal`).
    #[must_use]
    pub fn player_turn_signal(&self, player_id: PlayerId) -> u32 {
        self.players.get(&player_id).map_or(0, |p| p.dw652)
    }

    /// Raw flags bitmask `dw88` without mutating or updating (`Player_RawFlags`).
    #[must_use]
    pub fn player_raw_flags(&self, player_id: PlayerId) -> u32 {
        self.players.get(&player_id).map_or(0, |p| p.flags)
    }

    /// Copies `player_id`'s law/guilt record (`Player_GetLaw`).
    #[must_use]
    pub fn player_law(&self, player_id: PlayerId) -> GiltChunk {
        self.players
            .get(&player_id)
            .map_or_else(GiltChunk::default, |p| p.law)
    }

    /// Replaces `player_id`'s law/guilt record (`Player_SetLaw`).
    pub fn player_set_law(&mut self, player_id: PlayerId, law: GiltChunk) {
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.law = law;
        }
    }

    /// Zeroes `player_id`'s law/guilt record (`Player_ClearLaw`).
    pub fn player_clear_law(&mut self, player_id: PlayerId) {
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.law = GiltChunk::default();
        }
    }

    /// Player kind integer `i84` (`Player_Kind`).
    #[must_use]
    pub fn player_kind(&self, player_id: PlayerId) -> i32 {
        self.players.get(&player_id).map_or(0, |p| p.kind)
    }

    /// Rail cruise speed (`0.0` when `flags & 4`, else `smoothed_speed`) (`Player_RailSpeed`).
    #[must_use]
    pub fn player_rail_speed(&self, player_id: PlayerId) -> f64 {
        self.players.get(&player_id).map_or(0.0, |p| {
            if (p.flags & 4) != 0 {
                0.0
            } else {
                p.smoothed_speed
            }
        })
    }

    /// Whether `player_id` currently has an active boss (`Player_HasBoss`).
    #[must_use]
    pub fn player_has_boss(&self, player_id: PlayerId) -> bool {
        self.players
            .get(&player_id)
            .is_some_and(|p| p.boss.id.is_some())
    }

    /// Number of hired drivers owned by `player_id` (`Player_HiredCount`).
    #[must_use]
    pub fn player_hired_count(&self, player_id: PlayerId) -> i32 {
        self.players
            .get(&player_id)
            .map_or(0, |p| p.hired_drivers.len() as i32)
    }

    /// Resets `player_id`'s hired-driver cursor and returns the first hired driver (`Player_FirstEntry`).
    pub fn player_hired_first(&mut self, player_id: PlayerId) -> Option<PlayerId> {
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.hired_iter_idx = 0;
        }
        self.player_hired_next(player_id)
    }

    /// Advances `player_id`'s hired-driver cursor and returns the next hired driver (`Player_NextEntry`).
    pub fn player_hired_next(&mut self, player_id: PlayerId) -> Option<PlayerId> {
        let pl = self.players.get_mut(&player_id)?;
        if pl.hired_iter_idx >= pl.hired_drivers.len() {
            return None;
        }
        let next_id = pl.hired_drivers[pl.hired_iter_idx].id;
        pl.hired_iter_idx += 1;
        next_id
    }

    /// Sets police/mafia chase target `pb960` on `player_id` (`Player_SetChaseTarget`).
    pub fn player_set_chase_target(&mut self, player_id: PlayerId, target: Option<PlayerId>) {
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.chased_player = target;
        }
    }

    /// Places `player_id` directly at `pos` via `set_player_position` (`Player_SetPositionByNode`),
    /// clearing any stale `hops` and `route_targets` that no longer match `pos` so subsequent
    /// trajectory queries cannot fail with `Error 09624` or `Internal error 325696`.
    pub fn player_set_position_by_node(
        &mut self,
        player_id: PlayerId,
        pos: PositionId,
        host: &mut dyn AiHost,
    ) {
        if let Some(p) = self.players.get_mut(&player_id) {
            p.hops.clear();
            p.route_targets.clear();
            self.set_player_position(player_id, pos, host);
        }
    }

    /// Whether `player_id` currently has an attached trailer record (`Player_HasTrailerRec`).
    #[must_use]
    pub fn player_has_trailer_rec(&self, player_id: PlayerId) -> bool {
        self.players
            .get(&player_id)
            .is_some_and(|p| p.trailer_vehicle.is_some())
    }

    /// Whether `player_id`'s primary vehicle has active body cargo (`Player_HasBodyCargo`).
    #[must_use]
    pub fn player_has_body_cargo(&self, player_id: PlayerId) -> bool {
        self.players.get(&player_id).is_some_and(|p| {
            p.primary_vehicle
                .as_ref()
                .is_some_and(|v| !v.orders.is_empty())
        })
    }

    /// Destination town index of `player_id`'s first active cargo order (`Player_FirstCargoDestTown`).
    #[must_use]
    pub fn player_first_cargo_dest_town(&self, player_id: PlayerId) -> Option<i32> {
        let pl = self.players.get(&player_id)?;
        let order = pl.active_orders()?.first()?;
        Some(order.dest_town)
    }

    /// Primary vehicle descriptor index of `player_id`, or `-1` (`Player_GetVehicleDescrIdx`).
    #[must_use]
    pub fn player_vehicle_descr_idx(&self, player_id: PlayerId) -> i32 {
        self.players
            .get(&player_id)
            .and_then(|p| p.primary_vehicle.as_ref())
            .map_or(-1, |v| v.vehicle_descr_idx)
    }

    /// Updates primary vehicle descriptor index on `player_id` (`Player_SetVehicleDescrIdx`).
    pub fn player_set_vehicle_descr_idx(&mut self, player_id: PlayerId, idx: i32) {
        if let Some(v) = self
            .players
            .get_mut(&player_id)
            .and_then(|p| p.primary_vehicle.as_mut())
        {
            v.vehicle_descr_idx = idx;
        }
    }

    /// Attaches or updates `player_id`'s trailer vehicle record (`Player_AttachTrailerRec`).
    pub fn player_attach_trailer_rec(
        &mut self,
        player_id: PlayerId,
        tr_res_id: i32,
        tr_ai_idx: i32,
        keep_existing: bool,
    ) {
        let Some(pl) = self.players.get_mut(&player_id) else {
            return;
        };
        if keep_existing && let Some(tr) = pl.trailer_vehicle.as_mut() {
            tr.id0 = tr_res_id as u32;
            tr.vehicle_descr_idx = tr_ai_idx;
            return;
        }
        let mut drv = DriverVehicle {
            vehicle_descr_idx: tr_ai_idx,
            id0: tr_res_id as u32,
            ..DriverVehicle::default()
        };
        drv.slots
            .resize(SERVICE_SLOT_COUNT, ServiceSlotWire { dw0: 0, d8: 1.0 });
        pl.trailer_vehicle = Some(drv);
    }

    /// Forfeits any trailer cargo orders and detaches `player_id`'s trailer record (`Player_DropAndFreeTrailerRec`).
    pub fn player_drop_and_free_trailer_rec(
        &mut self,
        player_id: PlayerId,
        host: &mut dyn AiHost,
    ) -> bool {
        let Some(has_cargo) = self.players.get(&player_id).and_then(|p| {
            p.trailer_vehicle
                .as_ref()
                .map(|tr| tr.vehicle_descr_idx != -1 && !tr.orders.is_empty())
        }) else {
            return false;
        };
        if has_cargo {
            let _ = self.drop_orders_forfeit(player_id, host);
        }
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.trailer_vehicle = None;
        }
        true
    }

    /// Copies the 19 service/upgrade slots of `player_id`'s primary vehicle (`Player_GetState`).
    #[must_use]
    pub fn player_get_state(
        &self,
        player_id: PlayerId,
    ) -> Option<[ServiceSlotWire; SERVICE_SLOT_COUNT]> {
        let drv = self.players.get(&player_id)?.primary_vehicle.as_ref()?;
        let mut out = [ServiceSlotWire::default(); SERVICE_SLOT_COUNT];
        for (dst, src) in out.iter_mut().zip(drv.slots.iter()) {
            *dst = *src;
        }
        Some(out)
    }

    /// Sets the 19 service/upgrade slots of `player_id`'s primary vehicle (`Vehicle_SetTable516`).
    pub fn player_set_state(
        &mut self,
        player_id: PlayerId,
        slots: &[ServiceSlotWire; CARGO_ITEM_SLOTS],
    ) -> i32 {
        self.player_set_table_flag(player_id, slots)
    }

    /// Builds a deterministic pointer-free oracle snapshot (`Ai_FillOracleSnapshot`).
    #[must_use]
    pub fn oracle_snapshot(&self) -> OracleWorldSnapshot {
        let mut snap = OracleWorldSnapshot {
            ai_time: self.last_numbered_message_time,
            world_loaded: self.globals.world_loaded,
            player_count: 0,
            logged_players: 0,
            players: [OraclePlayerEntry::default(); 8],
        };
        let mut count = 0usize;
        for pl in self.players.values() {
            if count >= 64 {
                break;
            }
            if count < 8 {
                let p = pl.live_pos();
                snap.players[count] = OraclePlayerEntry {
                    vr_id: pl.vr_id,
                    kind: pl.kind,
                    place: pl.place_id,
                    pos: [p.x, p.y, p.z],
                };
                snap.logged_players = count + 1;
            }
            count += 1;
        }
        snap.player_count = count as i32;
        snap
    }
}

#[cfg(test)]
mod tests {
    use openkor_math::DVec3;
    use openkor_road::{
        RoadEdgeGeom, RoadNetwork, RoadNodeGeom, RoadObjectGeom, RoadObjectShape, RoomGeom,
    };

    use super::*;
    use crate::host::NullAiHost;
    use crate::world::types::{
        ModuleRecord, NodeMeta, PlayerOrder, PlayerRef, ResourceEntry, ResourceOption, Town,
        TownEntry, VehicleClass,
    };

    #[test]
    fn external_accessors_cover_roads_towns_resources_players_and_oracle() {
        let mut world = AiWorld::new();
        let mut host = NullAiHost::new();

        let gen0 = world.catalog_generation();
        world.reset();
        assert_eq!(world.catalog_generation(), gen0 + 1);

        // Resources (`Table68cc08_Get`)
        world.resources.push(ResourceEntry {
            id: "RES0".to_owned(),
            options: vec![
                ResourceOption {
                    label: "A".to_owned(),
                    factor: 100.0,
                },
                ResourceOption {
                    label: "B".to_owned(),
                    factor: 250.5,
                },
            ],
        });
        assert_eq!(world.service_resource_price(0, 1), 250.5);
        assert_eq!(world.service_resource_price(9, 0), 0.0);

        // Road network + room/module lookup + object advance
        let mut net = RoadNetwork::new();
        net.rooms.push(RoomGeom {
            name: Some("r0".to_owned()),
            module_name: Some("m0".to_owned()),
            ..RoomGeom::default()
        });
        net.nodes.push(RoadNodeGeom {
            pos: DVec3::new(0.0, 0.0, 0.0),
            room_id: 0,
            module_id: 0,
            flags: 0x10,
            edges_out: vec![0],
            ..RoadNodeGeom::default()
        });
        net.nodes.push(RoadNodeGeom {
            pos: DVec3::new(100.0, 0.0, 0.0),
            room_id: 0,
            module_id: 0,
            edges_in: vec![0],
            ..RoadNodeGeom::default()
        });
        let obj = RoadObjectGeom::new(
            0,
            0,
            RoadObjectShape::from_polyline(vec![
                DVec3::new(0.0, 0.0, 0.0),
                DVec3::new(100.0, 0.0, 0.0),
            ]),
        );
        net.edges.push(RoadEdgeGeom {
            id: 0,
            from_node: 0,
            to_node: 1,
            objects: vec![obj],
            ..RoadEdgeGeom::default()
        });
        net.finish_network();
        world.road_net = net;
        world.node_meta = vec![
            NodeMeta {
                name: "n0".to_owned(),
                ..NodeMeta::default()
            },
            NodeMeta {
                name: "n1".to_owned(),
                ..NodeMeta::default()
            },
        ];
        world.modules.push(ModuleRecord {
            name: "m0".to_owned(),
            index: 0,
            total_len: 100.0,
        });
        world.room_name_map.insert("r0".to_owned(), 0);

        assert_eq!(world.room_id_by_name("r0"), 0);
        assert_eq!(world.room_id_by_name("missing"), -1);
        assert_eq!(world.module_name(0), Some("m0"));
        assert_eq!(world.road_edge_node_ids(0), (0, 1));
        assert_eq!(world.road_object_count(0), 1);
        let mut t = 0.0;
        let mut seg = 0;
        assert_eq!(
            world.road_object_advance(0, 0, &mut t, 0.05001, &mut seg),
            0
        );
        assert!((t - 1.0).abs() < 1e-9);
        assert_eq!(
            world.road_object_advance(0, 0, &mut t, 0.05001, &mut seg),
            1
        );
        assert_eq!(world.node_flags(0), 0x10);
        assert_eq!(world.node_name(1), Some("n1"));
        assert_eq!(world.node_position_f32(1), [100.0, 0.0, 0.0]);
        let start = world.road_start_of(0, &mut host);
        assert_eq!(start.road, 0);
        let rp = world.road_get_parameters(start, &mut host);
        assert_eq!(rp.kind, 2);
        assert_eq!(rp.module_name, Some("m0"));
        assert_eq!(rp.room_name, Some("r0"));

        // Town & vehicle descriptor summaries
        world.towns.push(Town {
            name: "TOWN_A".to_owned(),
            title: "Alpha".to_owned(),
            sort_key: 7,
            extra_i96: 3,
            entries: vec![
                TownEntry {
                    node_id: 1,
                    flags: 1,
                    ..TownEntry::default()
                },
                TownEntry {
                    node_id: 1,
                    flags: 2,
                    ..TownEntry::default()
                },
            ],
            ..Town::default()
        });
        world.vehicles.push(VehicleDescr {
            class: VehicleClass::Tractor,
            tech_type_idx: 2,
            owner_kind: 5,
            weight_param: 15.0,
            display_name: "Kamaz".to_owned(),
            ..VehicleDescr::default()
        });
        assert_eq!(world.town_count(), 1);
        assert_eq!(world.town_raw_name(0), Some("TOWN_A"));
        assert_eq!(world.town_title(0), Some("Alpha"));
        assert_eq!(world.town_first_node_id(0), 1);
        assert!(world.town_entry_is_delivery(0, 0));
        assert!(!world.town_entry_is_delivery(0, 1));
        assert_eq!(world.town_world_id(0), 7);
        // Retail `Ai_TownFirstNodeId` delegates to `Town_IdOrFirst`: `unload_node` takes priority
        // even when `entries` is empty.
        world.towns.push(Town {
            name: "TOWN_UNLOAD_ONLY".to_owned(),
            unload_node: 0,
            ..Town::default()
        });
        assert_eq!(world.town_first_node_id(1), 0);
        // `get_position_id_rv` (`HT2_ROAD_ROOM_MODE_RV`) must match `0x20`-flagged courtyard roads
        // inside the requested room instead of skipping them.
        world.road_net.edges[0].objects[0].flags |= 0x20;
        let rv_pos = world.get_position_id_rv(0, 50.0, 0.0, 0.0, &mut host);
        assert_eq!(rv_pos.road, 0);
        assert_eq!(rv_pos.object, 0);
        world.road_net.edges[0].objects[0].flags &= !0x20;
        let vd = world.vehicle_descr_info(0).expect("vehicle descr");
        assert_eq!(vd.kind, 3);
        assert_eq!(vd.tech_type_idx, 2);
        assert_eq!(vd.owner_kind, 5);
        assert_eq!(vd.weight_param, 15.0);
        assert_eq!(vd.display_name, Some("Kamaz"));

        // Player accessors, stateful hired cursor, trailer rec, and oracle snapshot
        let p0 = world.add_player("DRIVER");
        let p1 = world.add_player("AI_1");
        if let Some(pl) = world.players.get_mut(&p0) {
            pl.hired_drivers.push(PlayerRef {
                id: Some(p1),
                name: None,
            });
        }
        assert_eq!(world.player_first(), Some(p0));
        assert_eq!(world.player_next(p0), Some(p1));
        assert_eq!(world.player_next(p1), None);
        assert_eq!(world.player_hired_first(p0), Some(p1));
        assert_eq!(world.player_hired_next(p0), None);
        assert_eq!(world.player_hired_first(p0), Some(p1));

        world.player_attach_trailer_rec(p0, 99, 0, false);
        assert!(world.player_has_trailer_rec(p0));
        if let Some(tr) = world
            .players
            .get_mut(&p0)
            .and_then(|p| p.trailer_vehicle.as_mut())
        {
            tr.orders.push(PlayerOrder {
                cargo_id: 0,
                dest_town: 4,
                src_town: 0,
                pos: PositionId::nowhere(),
                quantity: 1.0,
                price: 100.0,
                remaining_fraction: 1.0,
                deadline: 100.0,
                created: 0.0,
                route_duration: 100.0,
                order_kind: 0,
                route_cost: 0.0,
                player_refs: Vec::new(),
                ref_count: 0,
                slot_a: -1,
                slot_b: -1,
                seen_flag: -1,
            });
        }
        assert_eq!(world.player_first_cargo_dest_town(p0), Some(4));
        assert!(world.player_drop_and_free_trailer_rec(p0, &mut host));
        assert!(!world.player_has_trailer_rec(p0));

        if let Some(pl) = world.players.get_mut(&p0) {
            pl.vr_id = 100_001;
            pl.kind = 1;
            pl.place_id = 2;
            pl.flags = 1;
            pl.transform[9] = 10.0;
            pl.transform[10] = 20.0;
            pl.transform[11] = 30.0;
        }
        world.globals.world_loaded = true;
        world.last_numbered_message_time = 42.5;
        let snap = world.oracle_snapshot();
        assert_eq!(snap.ai_time, 42.5);
        assert!(snap.world_loaded);
        assert_eq!(snap.player_count, 2);
        assert_eq!(snap.logged_players, 2);
        assert_eq!(snap.players[0].vr_id, 100_001);
        assert_eq!(snap.players[0].pos, [10.0, 20.0, 30.0]);
    }

    #[test]
    fn player_right_direction_routes_to_order_dest_town_and_orients_hops() {
        let mut world = AiWorld::new();
        let mut host = NullAiHost::new();
        let mut net = RoadNetwork::new();
        net.rooms.push(RoomGeom {
            name: Some("r0".to_owned()),
            module_name: Some("m0".to_owned()),
            ..RoomGeom::default()
        });
        net.nodes.push(RoadNodeGeom {
            pos: DVec3::new(0.0, 0.0, 0.0),
            room_id: 0,
            module_id: 0,
            edges_out: vec![0],
            ..RoadNodeGeom::default()
        });
        net.nodes.push(RoadNodeGeom {
            pos: DVec3::new(100.0, 0.0, 0.0),
            room_id: 0,
            module_id: 0,
            edges_in: vec![0],
            ..RoadNodeGeom::default()
        });
        let obj = RoadObjectGeom::new(
            0,
            0,
            RoadObjectShape::from_polyline(vec![
                DVec3::new(0.0, 0.0, 0.0),
                DVec3::new(100.0, 0.0, 0.0),
            ]),
        );
        net.edges.push(RoadEdgeGeom {
            id: 0,
            from_node: 0,
            to_node: 1,
            objects: vec![obj],
            ..RoadEdgeGeom::default()
        });
        net.finish_network();
        world.road_net = net;
        world.towns.push(Town {
            name: "DestTown".to_owned(),
            unload_node: 0,
            ..Town::default()
        });
        let pid = world.add_player("Human");
        assert_eq!(world.players[&pid].parking_slot, 0);
        if let Some(pl) = world.players.get_mut(&pid) {
            pl.kind = 1;
            let mut veh = crate::world::types::DriverVehicle {
                vehicle_descr_idx: 0,
                ..crate::world::types::DriverVehicle::default()
            };
            veh.orders.push(PlayerOrder {
                cargo_id: 0,
                dest_town: 0,
                src_town: 0,
                pos: PositionId::nowhere(),
                quantity: 1.0,
                price: 100.0,
                remaining_fraction: 1.0,
                deadline: 100.0,
                created: 0.0,
                route_duration: 100.0,
                order_kind: 0,
                route_cost: 0.0,
                player_refs: Vec::new(),
                ref_count: 0,
                slot_a: -1,
                slot_b: -1,
                seen_flag: -1,
            });
            pl.primary_vehicle = Some(veh);
        }

        // Starting at node 1 heading toward dest_town=0 along edge 0 (0 -> 1) requires reverse dir=1.
        let pos = PositionId::at_node(1);
        let out = world.player_right_direction(Some(pid), false, pos, &mut host);
        assert_eq!(out.flags & 1, 1);

        // Unique naming shares globals.i158 and uses uppercase retail kind names.
        world.globals.i158 = 131;
        let ghost_kind = world.kind_names[8].clone().unwrap();
        let ghost_name = world.unique_name(&ghost_kind);
        assert_eq!(ghost_name, "$$$_GHOST_131");
        assert_eq!(world.globals.i158, 132);
    }

    #[test]
    fn town_approach_pose_and_classification() {
        let mut host = NullAiHost::new();
        let mut world = AiWorld::default();
        let mut net = RoadNetwork::default();
        // Node 0 -> Node 1 (straight +X 100 m), Node 2 isolated (no incident roads),
        // Node 3 -> Node 4 (short 3 m edge to test clamping).
        net.nodes.push(RoadNodeGeom {
            pos: DVec3::new(0.0, 0.0, 10.0),
            room_name: Some("room_a".to_owned()),
            module_name: Some("aa".to_owned()),
            edges_out: vec![0],
            ..RoadNodeGeom::default()
        });
        net.nodes.push(RoadNodeGeom {
            pos: DVec3::new(100.0, 0.0, 10.0),
            room_name: Some("room_a".to_owned()),
            module_name: Some("aa".to_owned()),
            edges_in: vec![0],
            ..RoadNodeGeom::default()
        });
        net.nodes.push(RoadNodeGeom {
            pos: DVec3::new(500.0, 500.0, 20.0),
            room_name: Some("room_iso".to_owned()),
            module_name: Some("ab".to_owned()),
            ..RoadNodeGeom::default()
        });
        net.nodes.push(RoadNodeGeom {
            pos: DVec3::new(0.0, 50.0, 10.0),
            room_name: Some("room_s".to_owned()),
            module_name: Some("ac".to_owned()),
            edges_out: vec![1],
            ..RoadNodeGeom::default()
        });
        net.nodes.push(RoadNodeGeom {
            pos: DVec3::new(0.0, 53.0, 10.0),
            room_name: Some("room_s".to_owned()),
            module_name: Some("ac".to_owned()),
            edges_in: vec![1],
            ..RoadNodeGeom::default()
        });
        net.edges.push(RoadEdgeGeom {
            from_node: 0,
            to_node: 1,
            objects: vec![RoadObjectGeom::new(
                0,
                0,
                RoadObjectShape::from_polyline(vec![
                    DVec3::new(0.0, 0.0, 10.0),
                    DVec3::new(100.0, 0.0, 10.0),
                ]),
            )],
            ..RoadEdgeGeom::default()
        });
        net.edges.push(RoadEdgeGeom {
            from_node: 3,
            to_node: 4,
            objects: vec![RoadObjectGeom::new(
                1,
                1,
                RoadObjectShape::from_polyline(vec![
                    DVec3::new(0.0, 50.0, 10.0),
                    DVec3::new(0.0, 53.0, 10.0),
                ]),
            )],
            ..RoadEdgeGeom::default()
        });
        net.rooms.push(openkor_road::RoomGeom {
            name: Some("room_a".to_owned()),
            ..openkor_road::RoomGeom::default()
        });
        net.rooms.push(openkor_road::RoomGeom {
            name: Some("room_s".to_owned()),
            ..openkor_road::RoomGeom::default()
        });
        net.finish_network();
        world.road_net = net;

        world.towns.push(Town {
            name: "BASE".to_owned(),
            unload_node: 1,
            extra_i96: 0,
            entries: vec![crate::world::types::TownEntry {
                node_id: 4,
                flags: 1,
                ..crate::world::types::TownEntry::default()
            }],
            ..Town::default()
        });
        world.towns.push(Town {
            name: "WAREHOUSE".to_owned(),
            unload_node: 2,
            extra_i96: 2,
            ..Town::default()
        });
        world.towns.push(Town {
            name: "FUEL".to_owned(),
            unload_node: 1,
            extra_i96: 1,
            ..Town::default()
        });

        assert_eq!(world.town_kind(0), Some(TownKind::Base));
        assert_eq!(world.town_kind(1), Some(TownKind::Warehouse));
        assert_eq!(world.town_kind(2), Some(TownKind::FuelDepot));
        assert_eq!(world.town_kind(99), None);

        // Straight +X incoming edge backed off 5 m from (100, 0, 10) -> ~(95, 0, 10), yaw = -pi/2.
        let p5 = world.town_approach_pose(0, None, 5.0, &mut host).unwrap();
        assert!((p5.pos[0] - 95.0).abs() < 0.25, "pos={:?}", p5.pos);
        assert!(p5.pos[1].abs() < 0.25);
        assert!(p5.tangent[0] > 0.9);
        assert!((p5.yaw_rad + std::f32::consts::FRAC_PI_2).abs() < 0.05);
        assert_eq!(p5.module_name.as_deref(), Some("aa"));
        assert_eq!(p5.room_name.as_deref(), Some("room_a"));

        // Zero approach distance lands right on the unload node.
        let p0 = world.town_approach_pose(0, None, 0.0, &mut host).unwrap();
        assert!((p0.pos[0] - 100.0).abs() < 0.25);

        // Short 3 m incoming edge clamps 5 m backoff to edge start (0, 50, 10), facing +Y (yaw ~ 0).
        let p_short = world
            .town_approach_pose(0, Some(0), 5.0, &mut host)
            .unwrap();
        assert!(
            (p_short.pos[1] - 50.0).abs() < 0.25,
            "pos={:?}",
            p_short.pos
        );
        assert!(p_short.yaw_rad.abs() < 0.05);

        // Isolated node falls back deterministically to node coordinates.
        let p_iso = world.town_approach_pose(1, None, 5.0, &mut host).unwrap();
        assert!((p_iso.pos[0] - 500.0).abs() < 0.01);
        assert!((p_iso.pos[1] - 500.0).abs() < 0.01);

        // Load-only fuel depot (unload_node = -1) must resolve its dock entry rather than
        // primary_node (which can be an off-road 2D minimap pin with no ground collider).
        world.towns.push(Town {
            name: "FUEL_LOAD_ONLY".to_owned(),
            primary_node: 2, // isolated void pin at (500, 500, 10)
            unload_node: -1,
            extra_i96: 1,
            entries: vec![crate::world::types::TownEntry {
                node_id: 1, // road dock at (100, 0, 10)
                flags: 0,
                ..crate::world::types::TownEntry::default()
            }],
            ..Town::default()
        });
        let p_fuel = world.town_approach_pose(3, None, 5.0, &mut host).unwrap();
        assert!((p_fuel.pos[0] - 95.0).abs() < 0.25, "pos={:?}", p_fuel.pos);
        assert!(p_fuel.pos[1].abs() < 0.25);
    }

    #[test]
    fn town_approach_pose_aligns_along_unload_to_load_axis() {
        let mut host = NullAiHost::new();
        let mut world = AiWorld::default();
        let mut net = RoadNetwork::default();
        // Node 0: load dock at (150, 0, 10)
        // Node 1: unload dock at (100, 0, 10)
        // Node 2: approach entry at (50, 0, 10)
        // Edge 0 (lower ID): load (0) -> unload (1), heading -X (WRONG direction!)
        // Edge 1 (higher ID): entry (2) -> unload (1), heading +X (RIGHT: unload -> load!)
        net.nodes.push(RoadNodeGeom {
            pos: DVec3::new(150.0, 0.0, 10.0),
            edges_out: vec![0],
            ..RoadNodeGeom::default()
        });
        net.nodes.push(RoadNodeGeom {
            pos: DVec3::new(100.0, 0.0, 10.0),
            edges_in: vec![0, 1],
            ..RoadNodeGeom::default()
        });
        net.nodes.push(RoadNodeGeom {
            pos: DVec3::new(50.0, 0.0, 10.0),
            edges_out: vec![1],
            ..RoadNodeGeom::default()
        });
        net.edges.push(RoadEdgeGeom {
            from_node: 0,
            to_node: 1,
            objects: vec![RoadObjectGeom::new(
                0,
                0,
                RoadObjectShape::from_polyline(vec![
                    DVec3::new(150.0, 0.0, 10.0),
                    DVec3::new(100.0, 0.0, 10.0),
                ]),
            )],
            ..RoadEdgeGeom::default()
        });
        net.edges.push(RoadEdgeGeom {
            from_node: 2,
            to_node: 1,
            objects: vec![RoadObjectGeom::new(
                0,
                0,
                RoadObjectShape::from_polyline(vec![
                    DVec3::new(50.0, 0.0, 10.0),
                    DVec3::new(100.0, 0.0, 10.0),
                ]),
            )],
            ..RoadEdgeGeom::default()
        });
        net.finish_network();
        world.road_net = net;
        world.towns.push(Town {
            name: "BASE_AXIS".to_owned(),
            unload_node: 1,
            entries: vec![
                crate::world::types::TownEntry {
                    node_id: 1,
                    flags: 1, // unload
                    ..crate::world::types::TownEntry::default()
                },
                crate::world::types::TownEntry {
                    node_id: 0,
                    flags: 0, // load at +X
                    ..crate::world::types::TownEntry::default()
                },
            ],
            ..Town::default()
        });

        // Must pick Edge 1 (pos ~95, facing +X toward load dock at 150) rather than Edge 0 (pos ~105, facing -X).
        let pose = world.town_approach_pose(0, None, 5.0, &mut host).unwrap();
        assert!((pose.pos[0] - 95.0).abs() < 0.25, "pos={:?}", pose.pos);
        assert!(pose.tangent[0] > 0.9, "tg={:?}", pose.tangent);
        assert!((pose.yaw_rad + std::f32::consts::FRAC_PI_2).abs() < 0.05);
    }

    #[test]
    fn spawn_and_remove_scenario_trucker_leaves_no_leaks() {
        let mut host = NullAiHost::new();
        let mut world = AiWorld::default();
        let mut net = RoadNetwork::default();
        net.nodes.push(RoadNodeGeom {
            pos: DVec3::new(0.0, 0.0, 0.0),
            ..RoadNodeGeom::default()
        });
        net.finish_network();
        world.road_net = net;
        world.vehicles.push(VehicleDescr {
            class: crate::world::types::VehicleClass::Tractor,
            tech_type_idx: 10,
            ..VehicleDescr::default()
        });
        world.vehicles.push(VehicleDescr {
            class: crate::world::types::VehicleClass::Semitrailer,
            tech_type_idx: 39,
            ..VehicleDescr::default()
        });

        // Out-of-range descriptor fails cleanly.
        assert!(
            world
                .spawn_scenario_trucker(PositionId::at_node(0), 99, None, 2, &mut host)
                .is_none()
        );

        let pid = world
            .spawn_scenario_trucker(PositionId::at_node(0), 0, Some(1), 2, &mut host)
            .expect("spawn trucker");
        assert_eq!(world.players.len(), 1);
        assert_eq!(world.vehicles[0].active_count, 1);
        assert_eq!(world.globals.kind_counts[2], 1);
        assert_eq!(
            world.players[&pid]
                .primary_vehicle
                .as_ref()
                .map(|v| v.vehicle_descr_idx),
            Some(0)
        );
        assert_eq!(
            world.players[&pid]
                .trailer_vehicle
                .as_ref()
                .map(|v| v.vehicle_descr_idx),
            Some(1)
        );

        assert!(world.players[&pid].b792);
        assert!(world.remove_scenario_player(pid, &mut host));
        assert_eq!(host.ai_events.last(), Some(&(pid, 7, 0)));
        assert!(world.players.is_empty());
        assert_eq!(world.vehicles[0].active_count, 0);
        assert_eq!(world.globals.kind_counts[2], 0);
        assert!(!world.remove_scenario_player(pid, &mut host));
    }

    #[test]
    fn player_set_position_by_node_clears_stale_hops() {
        let mut world = AiWorld::default();
        let mut host = NullAiHost::new();
        world.vehicles.push(VehicleDescr::default());
        let pid = world
            .spawn_scenario_trucker(PositionId::at_node(0), 0, None, 2, &mut host)
            .expect("spawn");
        world
            .players
            .get_mut(&pid)
            .unwrap()
            .hops
            .push(Default::default());
        world
            .players
            .get_mut(&pid)
            .unwrap()
            .route_targets
            .push(Default::default());
        assert!(!world.players[&pid].hops.is_empty());
        assert!(!world.players[&pid].route_targets.is_empty());

        world.player_set_position_by_node(pid, PositionId::at_node(5), &mut host);
        assert!(world.players[&pid].hops.is_empty());
        assert!(world.players[&pid].route_targets.is_empty());
        assert_eq!(world.players[&pid].pos.node, 5);
    }
}
