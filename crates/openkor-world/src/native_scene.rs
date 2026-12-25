//! Pure-Rust [`NativeSceneAdapter`] bridging [`openkor_scene::SceneGraph`] and
//! [`openkor_terrain`] (`Ht2TerrainHook`) to [`crate::truck_world::TruckWorld`]
//! (`#![forbid(unsafe_code)]`, Stage `4d-1b`).
//!
//! Handles:
//! - Lossless `HostNodeHandle(u64)` <-> `NodeId` / cluster-owner-tag encoding
//! - Dynamic mover/vehicle instance node spawning and `MoverId <-> NodeId` / `u32` tag maps
//! - All 21 [`SceneQueryKind`] queries with retail `Query_Parts1` (`"obj%s"`),
//!   `Query_Parts2` (`"dynamical"` -> `"road%s"`), `World_ObjectAt` portal fallback,
//!   12 world-space `Obj_TransformVecs` vs 9 raw local-space queries, `LosRay` static/dynamic hits,
//!   `query_shape_overlap`, `query_sharp_points`, and `probe_walk` world events
//! - `ENV/terrain0..2.raw` heightfield decoding and `Ht2TerrainHook` collision
//! - Common cluster mounting (`COMMON/{COMMON,TRUCKS,CABINES}.B3D`), hard room jumps
//!   (`Fw_LoadRoom`), and trigger-`4095` dynamic neighbor module streaming.

use std::collections::{BTreeMap, BTreeSet};

use openkor_formats::b3d::B3dInts3;
use openkor_formats::cp1251::decode_cp1251;
use openkor_math::{Mat3x4, Vec3};
use openkor_scene::{
    BoundingSphere, ClusterId, Ht2TerrainHook, MatrixApplyMode, NodeId, QueryFlags, SceneError,
    SceneGraph, SceneNode, SceneNodeKind, SceneShape, SpatialQuery, cast_ray_node,
    node_world_matrix,
};
use openkor_terrain::{
    GridBounds, GridBuildParams, TILE_CELLS, TerrainCell, compute_tile_normals, decode_tile_heights,
};
use openkor_vfs::{Vfs, VfsError};

use crate::host::{
    HostNodeHandle, SceneQueryHit, SceneQueryKind, SharpPointGroup, SharpPointMessage,
    SurfaceMaterial, WorldEventItem,
};
use crate::ids::MoverId;
use crate::player_view::CarSceneEvent;
use crate::world_math::obj_transform_query_vecs;

/// Retail terrain origin (`3550.0, -4480.0, 0.0`) and tile extent (`3000.0 x 3000.0`)
/// from `Game_StartWorld` (`src/truck/helicopter.cpp:2466-2467`).
const TERRAIN_ORIGIN: [f32; 3] = [3550.0, -4480.0, 0.0];
const TERRAIN_EXTENT: f32 = 3000.0;
/// Bit 0 tag distinguishing a `ClusterId` owner handle from a `NodeId` handle
/// (mirrors `kClusterOwnerTag = 1ULL` in `src/truck/truck_world_host_bridge.cpp:219`).
const CLUSTER_OWNER_TAG: u64 = 1;

/// Decoded retail `terrain0..2.raw` heightfield tiles backing [`Ht2TerrainHook`].
#[derive(Clone)]
pub struct NativeTerrainData {
    tiles: [Box<[TerrainCell; TILE_CELLS]>; 3],
    bounds: GridBounds,
    probe_x: [f32; 3],
    probe_y: [f32; 3],
}

impl std::fmt::Debug for NativeTerrainData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeTerrainData")
            .field("bounds", &self.bounds)
            .finish_non_exhaustive()
    }
}

impl NativeTerrainData {
    /// Loads `terrain0.raw`, `terrain1.raw`, and `terrain2.raw` from `subdir` (e.g. `"ENV/"`)
    /// through a case-insensitive [`Vfs`], synthesizing normals with `rng_next` (15-bit retail PRNG).
    pub fn load_from_vfs(
        vfs: &dyn Vfs,
        subdir: &str,
        mut rng_next: impl FnMut() -> i32,
    ) -> Result<Self, VfsError> {
        let prefix = subdir.trim_end_matches(['/', '\\']);
        let names = ["terrain0.raw", "terrain1.raw", "terrain2.raw"];
        let mut decoded_tiles: Vec<Box<[TerrainCell; TILE_CELLS]>> = Vec::with_capacity(3);
        let mut raw_u16: Box<[u16; TILE_CELLS]> = vec![0u16; TILE_CELLS]
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!("TILE_CELLS length mismatch"));
        for name in names {
            let path = if prefix.is_empty() {
                name.to_owned()
            } else {
                format!("{prefix}/{name}")
            };
            let raw = vfs.read(&path)?;
            if raw.len() < TILE_CELLS * 2 {
                return Err(VfsError::InvalidPath(format!(
                    "{path}: expected at least {} bytes, got {}",
                    TILE_CELLS * 2,
                    raw.len()
                )));
            }
            for (dst, &chunk) in raw_u16.iter_mut().zip(raw.as_chunks::<2>().0) {
                *dst = u16::from_le_bytes(chunk);
            }
            let mut tile: Box<[TerrainCell; TILE_CELLS]> = vec![TerrainCell::default(); TILE_CELLS]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!("TILE_CELLS length mismatch"));
            decode_tile_heights(&raw_u16, &mut tile);
            decoded_tiles.push(tile);
        }
        let [mut t0, mut t1, mut t2]: [Box<[TerrainCell; TILE_CELLS]>; 3] = decoded_tiles
            .try_into()
            .unwrap_or_else(|_| unreachable!("3 tiles decoded"));

        let bp = GridBuildParams::compute(
            [TERRAIN_ORIGIN[0], TERRAIN_ORIGIN[1]],
            TERRAIN_EXTENT,
            TERRAIN_EXTENT,
        );
        let bounds = GridBounds {
            origin_x: bp.origin_x,
            max_x: bp.max_x,
            origin_y: bp.origin_y,
            max_y: bp.max_y,
            scale_x: bp.scale_x,
            scale_y: bp.scale_y,
        };
        compute_tile_normals(&mut [&mut *t0, &mut *t1, &mut *t2], &mut rng_next);

        Ok(Self {
            tiles: [t0, t1, t2],
            bounds,
            // Retail `TerInit_615740`/`TerInit_615770` (`src/terrain/terrain.cpp:637-639`): 0.1m X/Y probes.
            probe_x: [f32::from_bits(0x3dcc_cccd), 0.0, 0.0],
            probe_y: [0.0, f32::from_bits(0x3dcc_cccd), 0.0],
        })
    }

    #[must_use]
    pub fn bounds(&self) -> &GridBounds {
        &self.bounds
    }

    /// Evaluates a retail terrain ray/sphere segment hit using [`Ht2TerrainHook`].
    #[must_use]
    pub fn segment_hit(
        &self,
        start: Vec3,
        end: Vec3,
        radius: f32,
    ) -> Option<openkor_scene::TerrainHit> {
        use openkor_scene::TerrainCollisionHook;
        let refs = self.hook_refs();
        let hook = Ht2TerrainHook {
            tiles: &refs,
            bounds: &self.bounds,
            probe_x: self.probe_x,
            probe_y: self.probe_y,
        };
        hook.segment_hit(start, end, radius)
    }

    fn hook_refs(&self) -> [&[TerrainCell; TILE_CELLS]; 3] {
        [&self.tiles[0], &self.tiles[1], &self.tiles[2]]
    }
}

/// Result of a hard room jump (`load_room`) or dynamic trigger-`4095` neighbor transition
/// (`find_streaming_transition` / `commit_streaming_transition`) so
/// [`crate::native_host::NativeWorldHost`] can synchronize
/// [`crate::resource_table::WorldResourceTable`] module states cleanly.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RoomStreamPlan {
    /// Modules deactivated (`ActiveInScene -> Parked`) and unmounted before loading `mounted_module`.
    pub unmounted_modules: Vec<String>,
    /// Newly mounted module name (if any) ready for `activate_module` (`Parked -> ActiveInScene`).
    pub mounted_module: Option<String>,
}

/// Pure-Rust scene graph + terrain adapter owned by [`crate::native_host::NativeHostEnv`].
#[derive(Debug)]
pub struct NativeSceneAdapter {
    pub graph: SceneGraph,
    pub terrain: Option<NativeTerrainData>,
    /// Clusters permanently mounted (`common`, `trucks`, `cabines`) — never unmounted on room jumps.
    common_clusters: BTreeSet<ClusterId>,
    /// Mounted map clusters keyed by lowercase module name (`"ap"`, `"aa"`, etc.).
    map_clusters: BTreeMap<String, ClusterId>,
    /// Presentation-only extra map clusters mounted around Free Cam (`F2`), isolated from
    /// simulation `map_clusters` so flying anywhere across the map never mutates simulation state.
    free_cam_clusters: BTreeMap<String, ClusterId>,
    /// Mounted cluster `.res` paths and base-palette flag (`COMMON.RES` -> `true`) for GPU asset sync.
    cluster_res_paths: BTreeMap<ClusterId, (String, bool)>,
    /// Current camera owning module name (e.g., `"ap"`) and room node.
    pub camera_module: String,
    pub camera_room: HostNodeHandle,
    pub camera_matrix: Mat3x4,
    /// Last trigger-`4095` module code processed (`loader.code` dedup).
    last_stream_code: String,
    /// Scene directory prefix (`"ENV/"` in single-player) and detail tier (`0..=4`).
    pub scene_subdir: String,
    pub detail_level: i32,

    // --- Dynamic mover/vehicle node maps ---
    next_owner_tag: u32,
    mover_to_nodes: BTreeMap<MoverId, (NodeId, Option<NodeId>)>,
    mover_to_tag: BTreeMap<MoverId, u32>,
    tag_to_mover: BTreeMap<u32, MoverId>,
    node_to_mover: BTreeMap<NodeId, MoverId>,
    /// Per-instance road-hazard (mine) owner tag -> resource ID (`itemId356`) and instance node.
    tag_to_mine_rid: BTreeMap<u32, i32>,
    mine_rid_to_inst: BTreeMap<i32, NodeId>,
    /// Retail `LineNode_Create` (`src/engine/media.cpp:4123-4151`) sharp-line colliders
    /// (`"sharpTerrainTree"`) attached to rooms for knockable `$$TreeGenerator1` trees
    /// (`flags & 2 != 0`): maps `tree_callback_node -> line_trigger_node`.
    tree_line_nodes: BTreeMap<NodeId, NodeId>,
    /// Retail `TerrainRoomObjects::trees[10]` (`src/terrain/terrain.cpp:389-421, 932-941`):
    /// up to 10 unbreakable procedural terrain tree colliders (`"sharpTerrainTree"`, `info.a = 1`,
    /// `info.b = 50`, `trig_r = 10.0`) attached to `room_aa_000` (or `room_tr_000`).
    terrain_solid_trees: [Option<NodeId>; 16],
}

impl Default for NativeSceneAdapter {
    fn default() -> Self {
        Self::new()
    }
}

impl NativeSceneAdapter {
    #[must_use]
    pub fn new() -> Self {
        Self {
            graph: SceneGraph::new(),
            terrain: None,
            common_clusters: BTreeSet::new(),
            map_clusters: BTreeMap::new(),
            free_cam_clusters: BTreeMap::new(),
            cluster_res_paths: BTreeMap::new(),
            camera_module: String::new(),
            camera_room: HostNodeHandle::NULL,
            camera_matrix: Mat3x4::IDENTITY,
            last_stream_code: String::new(),
            scene_subdir: "ENV/".to_owned(),
            detail_level: 4,
            next_owner_tag: 1,
            mover_to_nodes: BTreeMap::new(),
            mover_to_tag: BTreeMap::new(),
            tag_to_mover: BTreeMap::new(),
            node_to_mover: BTreeMap::new(),
            tag_to_mine_rid: BTreeMap::new(),
            mine_rid_to_inst: BTreeMap::new(),
            tree_line_nodes: BTreeMap::new(),
            terrain_solid_trees: [None; 16],
        }
    }

    // -----------------------------------------------------------------------
    // Handle encoding: HostNodeHandle(u64) <-> NodeId / tagged ClusterId
    // -----------------------------------------------------------------------

    #[must_use]
    #[inline]
    pub const fn encode_node(id: NodeId) -> HostNodeHandle {
        HostNodeHandle((id.0 as u64 + 1) << 1)
    }

    #[must_use]
    #[inline]
    pub const fn encode_cluster(id: ClusterId) -> HostNodeHandle {
        HostNodeHandle(((id.0 as u64 + 1) << 1) | CLUSTER_OWNER_TAG)
    }

    #[must_use]
    #[inline]
    pub fn decode_node(h: HostNodeHandle) -> Option<NodeId> {
        if h.0 == 0 || (h.0 & CLUSTER_OWNER_TAG) != 0 {
            return None;
        }
        u32::try_from((h.0 >> 1) - 1).ok().map(NodeId)
    }

    #[must_use]
    #[inline]
    pub fn decode_cluster(h: HostNodeHandle) -> Option<ClusterId> {
        if h.0 == 0 || (h.0 & CLUSTER_OWNER_TAG) == 0 {
            return None;
        }
        u32::try_from((h.0 >> 1) - 1).ok().map(ClusterId)
    }

    // -----------------------------------------------------------------------
    // Common clusters, terrain, and dynamic mover/vehicle node lifecycle
    // -----------------------------------------------------------------------

    /// Mounts `COMMON/COMMON.B3D`, `COMMON/TRUCKS.B3D`, and `COMMON/CABINES.B3D`
    /// (with their `.rmp`/`.res`/`.pro` and `.ovl` packs) through [`Vfs`].
    pub fn mount_common_clusters(&mut self, vfs: &dyn Vfs) -> Result<(), SceneError> {
        let specs = [
            (
                "common",
                "COMMON/COMMON.B3D",
                "COMMON/COMMON",
                "COMMON/COMMON.OVL",
            ),
            (
                "trucks",
                "COMMON/TRUCKS.B3D",
                "COMMON/TRUCKS",
                "COMMON/TRUCKS.OVL",
            ),
            (
                "cabines",
                "COMMON/CABINES.B3D",
                "COMMON/CABINES",
                "COMMON/CABINES.OVL",
            ),
        ];
        for (name, b3d, res_stem, ovl) in specs {
            if self.common_clusters.iter().any(|&cid| {
                self.graph
                    .cluster(cid)
                    .is_some_and(|c| c.name.eq_ignore_ascii_case(name))
            }) {
                continue;
            }
            let res_opt = openkor_formats::scene_res::resolve_scene_res_path(vfs, res_stem);
            let ovl_opt = if vfs.stat(ovl).is_ok_and(|m| !m.is_dir) {
                Some(ovl)
            } else {
                None
            };
            let cid =
                self.graph
                    .mount_cluster_from_vfs(vfs, name, b3d, res_opt.as_deref(), ovl_opt)?;
            self.common_clusters.insert(cid);
            if let Some(rp) = res_opt {
                self.cluster_res_paths
                    .insert(cid, (rp, name.eq_ignore_ascii_case("common")));
            }
        }
        Ok(())
    }

    /// Returns `(ClusterId, res_path, is_base_cluster)` for every currently mounted cluster
    /// with a `.res` pack, in deterministic `ClusterId` order.
    #[must_use]
    pub fn mounted_cluster_res_paths(&self) -> Vec<(ClusterId, &str, bool)> {
        self.cluster_res_paths
            .iter()
            .map(|(&cid, (path, is_base))| (cid, path.as_str(), *is_base))
            .collect()
    }

    /// Looks up a mounted map cluster by case-insensitive module name (e.g., `"aa"`, `"bf"`),
    /// including presentation-only Free Cam overlay clusters.
    #[must_use]
    pub fn map_cluster_id(&self, module_name: &str) -> Option<ClusterId> {
        let key = module_name.to_ascii_lowercase();
        self.map_clusters
            .get(&key)
            .or_else(|| self.free_cam_clusters.get(&key))
            .copied()
    }

    /// Returns all currently mounted map clusters (simulation + Free Cam overlays) as
    /// `(lowercase_name, ClusterId)` in deterministic order.
    #[must_use]
    pub fn mounted_map_clusters(&self) -> Vec<(&str, ClusterId)> {
        self.map_clusters
            .iter()
            .chain(self.free_cam_clusters.iter())
            .map(|(name, &cid)| (name.as_str(), cid))
            .collect()
    }

    /// Synchronizes presentation-only Free Cam map clusters (`free_cam_clusters`) with
    /// `desired_modules`, without modifying simulation-owned `map_clusters` or vehicles.
    pub fn sync_free_cam_modules(&mut self, vfs: &dyn Vfs, desired_modules: &[String]) {
        let mut wanted: BTreeSet<String> = BTreeSet::new();
        for name in desired_modules {
            let low = name.to_ascii_lowercase();
            if !low.is_empty() && !self.map_clusters.contains_key(&low) {
                wanted.insert(low);
            }
        }
        let to_remove: Vec<(String, ClusterId)> = self
            .free_cam_clusters
            .iter()
            .filter(|(k, _)| !wanted.contains(*k))
            .map(|(k, &cid)| (k.clone(), cid))
            .collect();
        for (name, cid) in to_remove {
            self.graph.unmount_cluster(cid);
            self.cluster_res_paths.remove(&cid);
            self.free_cam_clusters.remove(&name);
        }
        for name in wanted {
            if self.free_cam_clusters.contains_key(&name) {
                continue;
            }
            let (b3d_path, res_path) = self.resolve_map_paths(vfs, &name);
            if let Ok(cid) =
                self.graph
                    .mount_cluster_from_vfs(vfs, &name, &b3d_path, res_path.as_deref(), None)
            {
                self.hide_inactive_cluster_hazards(cid);
                self.free_cam_clusters.insert(name, cid);
                if let Some(rp) = res_path {
                    self.cluster_res_paths.insert(cid, (rp, false));
                }
            }
        }
    }

    /// Hides all static map mine (`sub == 1`) and spike-strip (`sub == 2`) `Instance` nodes
    /// (`anmobj0001*` / `anmobj0002*`, case-insensitive) inside `cid` so unactivated road
    /// hazards never render visibly in newly streamed Free Cam clusters.
    pub fn hide_inactive_cluster_hazards(&mut self, cid: ClusterId) {
        let to_hide: Vec<NodeId> = self
            .graph
            .nodes()
            .iter()
            .filter_map(|n| {
                if !n.alive || n.cluster != cid || !matches!(n.kind, SceneNodeKind::Instance { .. })
                {
                    return None;
                }
                let bytes = n.name.as_bytes();
                if bytes.len() < 13
                    || !bytes[..6].eq_ignore_ascii_case(b"anmobj")
                    || !bytes[6..13].iter().all(u8::is_ascii_digit)
                {
                    return None;
                }
                let id: i32 = n.name[6..13].parse().ok()?;
                let kind = id / 100_000;
                let sub = (id / 1000) % 100;
                (kind == 0 && (sub == 1 || sub == 2)).then_some(n.id)
            })
            .collect();
        for nid in to_hide {
            let _ = self.graph.set_node_hidden(nid, true);
        }
    }

    /// Attaches retail `"sharpTerrainTree"` sharp-line colliders (`LineNode_Create` at
    /// `src/engine/media.cpp:4123-4151`, called from `TreeGen_Draw` for `flagsB & 2 != 0`)
    /// under each knockable `$$TreeGenerator1` tree's owning room in `cid`.
    pub fn attach_cluster_tree_colliders(&mut self, cid: ClusterId) {
        // Retail `g_q243_64c330 = 0.75f`, `g_q188_64c350 = 1.5f`, header radius `5.0f`,
        // `i48 = 0` (sharp point), `i52 = 50` (0.5m radius), `w4 = 2`, `w6 = 2`, `pb8 = tree_node`.
        const LINE_Z0: f32 = f32::from_bits(0x3f40_0000); // 0.75
        const LINE_Z1: f32 = f32::from_bits(0x3fc0_0000); // 1.5
        const LINE_TRIG_R_BITS: i32 = 0x40a0_0000_u32 as i32; // 5.0f
        const LINE_MSG_KIND2: i32 = (2 << 16) | 2;

        let trees: Vec<(NodeId, NodeId, Vec3)> = self
            .graph
            .nodes()
            .iter()
            .filter_map(|n| {
                if !n.alive || n.cluster != cid || n.is_hidden() || n.sphere.radius <= 0.05 {
                    return None;
                }
                if self.tree_line_nodes.contains_key(&n.id) {
                    return None;
                }
                let SceneNodeKind::Callback { test_fn, info, .. } = &n.kind else {
                    return None;
                };
                if test_fn != "$$TreeGenerator1" || (info.a & 2) == 0 {
                    return None;
                }
                let room = self.graph.node_root(n.id);
                Some((n.id, room, n.sphere.center))
            })
            .collect();

        for (tree_nid, room_nid, base) in trees {
            let p0 = Vec3::new(base.x, base.y, base.z + LINE_Z0);
            let p1 = Vec3::new(base.x, base.y, base.z + LINE_Z1);
            let line_nid = self.graph.insert_node(SceneNode {
                id: NodeId(0),
                cluster: cid,
                alive: true,
                name: "sharpTerrainTree".to_owned(),
                raw_kind: 9,
                parent: None,
                flags: 0,
                sphere: BoundingSphere::new(base, 5.0),
                slots: Vec::new(),
                kind: SceneNodeKind::Trigger {
                    shape: SceneShape::WallChain(vec![p0, p1]),
                    info: B3dInts3 {
                        a: 0,
                        b: 50,
                        values: vec![LINE_TRIG_R_BITS, LINE_MSG_KIND2, tree_nid.0 as i32],
                    },
                },
            });
            self.graph.attach_child(room_nid, 0, line_nid);
            self.tree_line_nodes.insert(tree_nid, line_nid);
        }
    }

    /// Returns `true` when `tree_nid` still has an active retail `"sharpTerrainTree"` collider.
    #[must_use]
    pub fn has_tree_line_node(&self, tree_nid: NodeId) -> bool {
        self.tree_line_nodes.contains_key(&tree_nid)
    }

    /// Removes and returns the `"sharpTerrainTree"` collider node bound to `tree_nid`.
    pub fn take_tree_line_node(&mut self, tree_nid: NodeId) -> Option<NodeId> {
        self.tree_line_nodes.remove(&tree_nid)
    }

    fn prune_dead_tree_line_nodes(&mut self) {
        self.tree_line_nodes
            .retain(|&t, _| self.graph.node(t).is_some_and(|n| n.alive));
        for slot in &mut self.terrain_solid_trees {
            if let Some(nid) = *slot
                && !self.graph.node(nid).is_some_and(|n| n.alive)
            {
                *slot = None;
            }
        }
    }

    /// Synchronizes retail `TerrainRoomObjects::trees[0..10]` (`src/terrain/terrain.cpp:389-421, 932-941`)
    /// from the up-to-10 near-camera `SolidTree` trunks produced by `openkor_terrain::place_plants`.
    /// Active slots receive unbreakable `"sharpTerrainTree"` vertical cylinder colliders (`info.a = 1`,
    /// `info.b = 50`, `trig_r = 10.0`, `w4 = 2`, `w6 = 0`); unused slots are hidden (`flags |= 1`).
    /// Returns how many terrain solid-tree collider trigger nodes are currently allocated.
    #[must_use]
    pub fn active_terrain_solid_tree_count(&self) -> usize {
        self.terrain_solid_trees
            .iter()
            .filter(|s| s.is_some())
            .count()
    }

    pub fn sync_terrain_solid_trees(&mut self, trees: &[[f32; 6]]) {
        const TRIG_R_BITS: i32 = 0x4120_0000_u32 as i32; // 10.0f
        const SOLID_MSG_W4_2: i32 = 2; // w4 = 2, w6 = 0 (unbreakable solid trunk)

        self.prune_dead_tree_line_nodes();
        let Some(room_nid) = self
            .graph
            .find_by_name("room_aa_000")
            .or_else(|| self.graph.find_by_name("room_tr_000"))
        else {
            return;
        };
        let room_cid = self
            .graph
            .node(room_nid)
            .map_or(ClusterId(0), |n| n.cluster);
        let active = trees.len().min(self.terrain_solid_trees.len());
        for (i, slot) in self.terrain_solid_trees.iter_mut().enumerate() {
            if i >= active {
                if let Some(nid) = *slot
                    && let Some(node) = self.graph.node_mut(nid)
                {
                    node.flags |= 1;
                }
                continue;
            }
            let b = trees[i];
            let p0 = Vec3::new(b[0], b[1], b[2]);
            let p1 = Vec3::new(b[3], b[4], b[5]);
            if let Some(nid) = *slot
                && let Some(node) = self.graph.node_mut(nid)
            {
                node.flags &= !1;
                node.sphere = BoundingSphere::new(p0, 10.0);
                if let SceneNodeKind::Trigger {
                    shape: SceneShape::WallChain(pts),
                    info,
                } = &mut node.kind
                {
                    pts.clear();
                    pts.push(p0);
                    pts.push(p1);
                    info.a = 1;
                    info.b = 50;
                    info.values.clear();
                    info.values.push(TRIG_R_BITS);
                    info.values.push(SOLID_MSG_W4_2);
                }
                continue;
            }
            let nid = self.graph.insert_node(SceneNode {
                id: NodeId(0),
                cluster: room_cid,
                alive: true,
                name: "sharpTerrainTree".to_owned(),
                raw_kind: 9,
                parent: None,
                flags: 0,
                sphere: BoundingSphere::new(p0, 10.0),
                slots: Vec::new(),
                kind: SceneNodeKind::Trigger {
                    shape: SceneShape::WallChain(vec![p0, p1]),
                    info: B3dInts3 {
                        a: 1,
                        b: 50,
                        values: vec![TRIG_R_BITS, SOLID_MSG_W4_2],
                    },
                },
            });
            self.graph.attach_child(room_nid, 0, nid);
            *slot = Some(nid);
        }
    }

    /// Retail `Car_546ad0` (`src/truck/vehicle.cpp:773-786`): binds `(switch_node, slot)`
    /// directly onto `mover`'s scene `Instance` node for dynamic per-vehicle `CollisionKey`
    /// selection during spatial queries.
    pub fn set_mover_hit_switch(&mut self, mover: MoverId, switch_node: HostNodeHandle, slot: i32) {
        let Some(&(inst_id, _)) = self.mover_to_nodes.get(&mover) else {
            return;
        };
        let Some(sw_id) = Self::decode_node(switch_node) else {
            return;
        };
        self.graph
            .set_instance_hit_switch(inst_id, Some((sw_id, slot)));
    }

    /// Unmounts all presentation-only Free Cam overlay clusters.
    pub fn clear_free_cam_modules(&mut self) {
        let to_remove: Vec<ClusterId> = self.free_cam_clusters.values().copied().collect();
        for cid in to_remove {
            self.graph.unmount_cluster(cid);
            self.cluster_res_paths.remove(&cid);
        }
        self.free_cam_clusters.clear();
    }

    /// Looks up a permanently mounted common cluster by case-insensitive name (`"common"`, `"trucks"`, `"cabines"`).
    #[must_use]
    pub fn common_cluster_id(&self, name: &str) -> Option<ClusterId> {
        self.common_clusters.iter().copied().find(|&cid| {
            self.graph
                .cluster(cid)
                .is_some_and(|c| c.name.eq_ignore_ascii_case(name))
        })
    }

    /// Loads `terrain0..2.raw` from `self.scene_subdir` through [`Vfs`].
    pub fn load_terrain(
        &mut self,
        vfs: &dyn Vfs,
        rng_next: impl FnMut() -> i32,
    ) -> Result<(), VfsError> {
        let subdir = self.scene_subdir.clone();
        self.load_terrain_from(vfs, &subdir, rng_next)
    }

    /// Loads `terrain0..2.raw` from an explicit VFS subdirectory (e.g. `"MTR/"` in multiplayer).
    pub fn load_terrain_from(
        &mut self,
        vfs: &dyn Vfs,
        subdir: &str,
        rng_next: impl FnMut() -> i32,
    ) -> Result<(), VfsError> {
        self.terrain = Some(NativeTerrainData::load_from_vfs(vfs, subdir, rng_next)?);
        Ok(())
    }

    /// Spawns a dynamic instance node for a mover/vehicle (`MoverId`), registers its
    /// owner tag and node maps, and inserts it into `room` if valid.
    pub fn spawn_mover_node(
        &mut self,
        mover: MoverId,
        name: impl Into<String>,
        model_node: Option<NodeId>,
        room: HostNodeHandle,
        mat: Mat3x4,
        radius: f32,
    ) -> HostNodeHandle {
        let tag = self.next_owner_tag;
        self.next_owner_tag = self.next_owner_tag.saturating_add(1).max(1);

        let room_id = Self::decode_node(room);
        // Dynamic mover nodes (`Instance` + `Matrix`) live in a permanent common cluster
        // (matching retail heap-allocated `SceInstanceNode`/`SceMatrixNode`), so unmounting
        // a streamed road module never destroys a surviving vehicle's scene nodes.
        let owner_cluster = self
            .common_clusters
            .iter()
            .next()
            .copied()
            .or_else(|| room_id.and_then(|r| self.graph.node(r)).map(|n| n.cluster))
            .unwrap_or(ClusterId(0));

        // Keep `Instance::sphere` in LOCAL model space (`SceneNode5f9760_WorldPos` /
        // `node_world_pos` transforms `node.sphere.center` by `transform_node`'s world matrix).
        let sphere = model_node
            .and_then(|mid| self.graph.node(mid))
            .map(|n| BoundingSphere::new(n.sphere.center, n.sphere.radius.max(radius).max(0.5)))
            .unwrap_or_else(|| BoundingSphere::new(Vec3::ZERO, radius.max(0.5)));
        let (inst_id, xform_id) = self.graph.spawn_dynamic_instance(
            owner_cluster,
            name,
            mat,
            model_node,
            sphere,
            Some(tag),
        );

        self.mover_to_nodes.insert(mover, (inst_id, model_node));
        self.mover_to_tag.insert(mover, tag);
        self.tag_to_mover.insert(tag, mover);
        self.node_to_mover.insert(inst_id, mover);
        self.node_to_mover.insert(xform_id, mover);

        if let Some(rid) = room_id {
            let _ = self.graph.insert_into_room(rid, inst_id, false);
        }
        Self::encode_node(inst_id)
    }

    /// Returns the dynamic instance [`HostNodeHandle`] currently bound to `mover`, if any.
    #[must_use]
    pub fn mover_instance_node(&self, mover: MoverId) -> Option<HostNodeHandle> {
        self.mover_to_nodes
            .get(&mover)
            .map(|&(inst_id, _)| Self::encode_node(inst_id))
    }

    /// Detaches and destroys a mover's dynamic instance and matrix nodes cleanly.
    pub fn destroy_mover_node(&mut self, mover: MoverId) {
        if let Some(tag) = self.mover_to_tag.remove(&mover) {
            self.tag_to_mover.remove(&tag);
        }
        if let Some((inst_id, _)) = self.mover_to_nodes.remove(&mover) {
            self.node_to_mover.remove(&inst_id);
            let xform_id = self.graph.resolve_matrix_node(inst_id);
            if let Some(xf) = xform_id
                && xf != inst_id
            {
                self.node_to_mover.remove(&xf);
            }
            let _ = self.graph.detach_node(inst_id);
            let _ = self.graph.destroy_dynamic_node(inst_id);
            if let Some(xf) = xform_id
                && xf != inst_id
            {
                let _ = self.graph.destroy_dynamic_node(xf);
            }
        }
    }

    /// Spawns a retail road hazard model (`"AnmObj0001"` + `"MineKey"` for mines,
    /// `"AnmObj0002"` + `"PinKey"` for spikes) inside `<room>/dynamical` so `Query_Parts2`
    /// hits it BEFORE road asphalt (`src/truck/helicopter.cpp:2656-2720`).
    /// Returns `(inst_id, xform_id)` for clean teardown.
    pub fn spawn_road_hazard_instance(
        &mut self,
        room: HostNodeHandle,
        mat: Mat3x4,
        model_name: &str,
        switch_name: &str,
        instance_name: impl Into<String>,
        mine_rid: Option<i32>,
    ) -> Option<(NodeId, NodeId)> {
        let rid = Self::decode_node(room)?;
        let model_id = self.graph.find_by_name(model_name)?;
        if let Some(sw_id) = self.graph.find_in_subtree(model_id, switch_name) {
            let _ = self.graph.select_switch(sw_id, 1);
        }
        let owner_cluster = self
            .common_clusters
            .iter()
            .next()
            .copied()
            .or_else(|| self.graph.node(rid).map(|n| n.cluster))
            .unwrap_or(ClusterId(0));
        let model_sphere = self
            .graph
            .node(model_id)
            .map_or(BoundingSphere::new(Vec3::ZERO, 2.0), |n| n.sphere);
        let local_sphere = BoundingSphere::new(model_sphere.center, model_sphere.radius.max(0.5));
        let owner_tag = mine_rid.map(|_| {
            let tag = self.next_owner_tag;
            self.next_owner_tag = self.next_owner_tag.saturating_add(1).max(1);
            tag
        });
        let (inst_id, xform_id) = self.graph.spawn_dynamic_instance(
            owner_cluster,
            instance_name,
            mat,
            Some(model_id),
            local_sphere,
            owner_tag,
        );
        if let (Some(tag), Some(mrid)) = (owner_tag, mine_rid) {
            self.tag_to_mine_rid.insert(tag, mrid);
            self.mine_rid_to_inst.insert(mrid, inst_id);
        }

        let world_sphere = BoundingSphere::new(
            Vec3::new(
                mat.m[9] + model_sphere.center.x,
                mat.m[10] + model_sphere.center.y,
                mat.m[11] + model_sphere.center.z,
            ),
            model_sphere.radius.max(6.0),
        );
        let group_host = match self.find_part1(rid) {
            Some(p2)
                if self
                    .graph
                    .node(p2)
                    .is_some_and(|n| n.raw_kind == 5 && n.parent == Some(rid)) =>
            {
                p2
            }
            _ => rid,
        };
        let merge_sphere = |a: BoundingSphere, b: BoundingSphere| -> BoundingSphere {
            if a.radius <= 0.0 {
                return b;
            }
            let diff = b.center - a.center;
            let d = diff.length() as f32;
            if d + b.radius <= a.radius {
                a
            } else if d + a.radius <= b.radius {
                b
            } else {
                let r = 0.5 * (d + a.radius + b.radius);
                let t = if d > 1e-6 { (r - a.radius) / d } else { 0.0 };
                BoundingSphere::new(a.center + diff.scale(t), r)
            }
        };
        if let Some(gn) = self.graph.node_mut(group_host) {
            gn.sphere = merge_sphere(gn.sphere, world_sphere);
        }
        let dyn_id = if let Some(d) = self.graph.find_in_subtree(group_host, "dynamical") {
            if let Some(dn) = self.graph.node_mut(d) {
                dn.sphere = merge_sphere(dn.sphere, world_sphere);
            }
            d
        } else {
            let host_cluster = self
                .graph
                .node(group_host)
                .map_or(owner_cluster, |n| n.cluster);
            let d = self.graph.insert_node(openkor_scene::SceneNode {
                id: NodeId(0),
                cluster: host_cluster,
                alive: true,
                name: "dynamical".to_owned(),
                raw_kind: 5,
                parent: None,
                flags: 0,
                sphere: world_sphere,
                slots: vec![Vec::new()],
                kind: SceneNodeKind::SortedGroup,
            });
            self.graph.attach_child(group_host, 0, d);
            d
        };
        self.graph.attach_child(dyn_id, 0, inst_id);
        Some((inst_id, xform_id))
    }

    /// Binds an existing static map `.b3d` mine `Instance` node (`anmobj0001xxx`) to its
    /// resource ID (`mine_rid`) so `Query_Parts2` stamps `mat.params_bits[0] = mine_rid`
    /// (`Hel_5739b0` parity) without spawning a duplicate node.
    pub fn bind_static_mine_node(&mut self, node: HostNodeHandle, mine_rid: i32) {
        let Some(inst_id) = Self::decode_node(node) else {
            return;
        };
        if self.mine_rid_to_inst.get(&mine_rid) == Some(&inst_id) {
            return;
        }
        let tag = self.next_owner_tag;
        self.next_owner_tag = self.next_owner_tag.saturating_add(1).max(1);
        if let Some(n) = self.graph.node_mut(inst_id)
            && let SceneNodeKind::Instance { owner_tag, .. } = &mut n.kind
        {
            *owner_tag = Some(tag);
        }
        self.tag_to_mine_rid.insert(tag, mine_rid);
        self.mine_rid_to_inst.insert(mine_rid, inst_id);
    }

    /// Returns the world position of an armed mine instance (`mine_rid`) before detachment
    /// so presentation FX (`mineExplose` + `mineSound`) can spawn at the exact detonation spot.
    #[must_use]
    pub fn mine_world_position(&self, mine_rid: i32) -> Option<Vec3> {
        let inst_id = *self.mine_rid_to_inst.get(&mine_rid)?;
        let m = self.node_world_matrix(Self::encode_node(inst_id));
        let pos = Vec3::new(m.m[9], m.m[10], m.m[11]);
        (pos.x.is_finite() && pos.y.is_finite() && pos.z.is_finite()).then_some(pos)
    }

    /// Detaches a single detonated mine's scene `Instance` node (`Mine_ExplodeVisual` per-instance
    /// deactivation without flipping the shared `"AnmObj0001"` `"MineKey"` switch). Static map
    /// `anmobj*` instances are hidden in place rather than detached so future ambushes can re-arm them.
    pub fn detach_mine_instance(&mut self, mine_rid: i32) {
        if let Some(inst_id) = self.mine_rid_to_inst.remove(&mine_rid) {
            let is_static_map_item = self
                .graph
                .node(inst_id)
                .is_some_and(|n| n.name.starts_with("anmobj"));
            if is_static_map_item {
                let _ = self.graph.set_node_hidden(inst_id, true);
            } else {
                let _ = self.graph.detach_node(inst_id);
            }
        }
        self.tag_to_mine_rid.retain(|_, &mut r| r != mine_rid);
    }

    #[must_use]
    pub fn mover_for_node(&self, node: HostNodeHandle) -> Option<MoverId> {
        let nid = Self::decode_node(node)?;
        self.node_to_mover.get(&nid).copied()
    }

    #[must_use]
    pub fn mover_owner_tag(&self, mover: MoverId) -> Option<u32> {
        self.mover_to_tag.get(&mover).copied()
    }

    #[must_use]
    pub fn mover_nodes(&self, mover: MoverId) -> Option<(NodeId, Option<NodeId>)> {
        self.mover_to_nodes.get(&mover).copied()
    }

    /// Overwrites the scene `Instance` node's local matrix for `mover`.
    pub fn sync_mover_node_pose(&mut self, mover: MoverId, mat: Mat3x4) {
        if let Some((inst_id, _)) = self.mover_to_nodes.get(&mover).copied() {
            let _ = self
                .graph
                .apply_matrix(inst_id, mat, MatrixApplyMode::Overwrite, false);
        }
    }

    // -----------------------------------------------------------------------
    // Node / Room Hierarchy, Matrices, and Switches
    // -----------------------------------------------------------------------

    #[must_use]
    pub fn find_node(&self, root: HostNodeHandle, name: &str) -> HostNodeHandle {
        if name.is_empty() {
            return HostNodeHandle::NULL;
        }
        let found = match Self::decode_node(root) {
            Some(rid) => self.graph.find_in_subtree(rid, name),
            None => self.graph.find_by_name(name),
        };
        found.map_or(HostNodeHandle::NULL, Self::encode_node)
    }

    #[must_use]
    pub fn node_root(&self, node: HostNodeHandle) -> HostNodeHandle {
        Self::decode_node(node)
            .map(|id| Self::encode_node(self.graph.node_root(id)))
            .unwrap_or(HostNodeHandle::NULL)
    }

    #[must_use]
    pub fn node_parent(&self, node: HostNodeHandle) -> HostNodeHandle {
        Self::decode_node(node)
            .and_then(|id| self.graph.node(id))
            .and_then(|n| n.parent)
            .map_or(HostNodeHandle::NULL, Self::encode_node)
    }

    #[must_use]
    pub fn node_owner(&self, node: HostNodeHandle) -> HostNodeHandle {
        Self::decode_node(node)
            .and_then(|id| self.graph.node(id))
            .map_or(HostNodeHandle::NULL, |n| Self::encode_cluster(n.cluster))
    }

    #[must_use]
    pub fn node_name(&self, node: HostNodeHandle) -> Option<String> {
        if let Some(cid) = Self::decode_cluster(node) {
            return self.graph.cluster(cid).map(|c| c.name.clone());
        }
        let nid = Self::decode_node(node)?;
        self.graph.node(nid).map(|n| n.name.clone())
    }

    /// Returns the owning module/cluster name for `node`.
    #[must_use]
    pub fn node_module_name(&self, node: HostNodeHandle) -> Option<String> {
        if let Some(cid) = Self::decode_cluster(node) {
            return self.graph.cluster(cid).map(|c| c.name.clone());
        }
        let nid = Self::decode_node(node)?;
        let root = self.graph.node_root(nid);
        self.graph
            .node(root)
            .and_then(|n| self.graph.cluster(n.cluster))
            .map(|c| c.name.clone())
    }

    #[must_use]
    pub fn node_local_matrix(&self, node: HostNodeHandle) -> Mat3x4 {
        Self::decode_node(node)
            .and_then(|id| self.graph.node_local_matrix(id))
            .unwrap_or(Mat3x4::IDENTITY)
    }

    #[must_use]
    pub fn node_world_matrix(&self, node: HostNodeHandle) -> Mat3x4 {
        Self::decode_node(node)
            .and_then(|id| self.graph.resolve_matrix_node(id))
            .map(|mid| node_world_matrix(&self.graph, mid).0)
            .unwrap_or(Mat3x4::IDENTITY)
    }

    pub fn node_apply_matrix(&mut self, node: HostNodeHandle, mat: Mat3x4) {
        if let Some(id) = Self::decode_node(node) {
            let _ = self
                .graph
                .apply_matrix(id, mat, MatrixApplyMode::Overwrite, false);
        }
    }

    pub fn switch_select(&mut self, node: HostNodeHandle, idx: i32) {
        if let Some(id) = Self::decode_node(node) {
            let _ = self.graph.select_switch(id, idx);
        }
    }

    /// Relinks a dynamic node into `room` with matrix `mat` (or detaches when `out_of_world`),
    /// returning `(old_module, new_module)` if the owning module changed.
    pub fn place_world_relink(
        &mut self,
        node: HostNodeHandle,
        room: HostNodeHandle,
        mat: Mat3x4,
        out_of_world: bool,
    ) -> (Option<String>, Option<String>) {
        let Some(nid) = Self::decode_node(node) else {
            return (None, None);
        };
        let old_mod = {
            let root = self.graph.node_root(nid);
            self.graph
                .node(root)
                .and_then(|n| self.graph.cluster(n.cluster))
                .map(|c| c.name.clone())
        };

        let target_room = Self::decode_node(room);
        let new_mod = target_room
            .and_then(|r| self.graph.node(r))
            .and_then(|n| self.graph.cluster(n.cluster))
            .map(|c| c.name.clone());

        let _ = self
            .graph
            .place_world_relink(nid, target_room, mat, out_of_world, false, false);

        (old_mod, new_mod)
    }

    // -----------------------------------------------------------------------
    // Retail Part Lookup & All 21 SceneQueryKind Spatial Queries
    // -----------------------------------------------------------------------

    /// Retail `Model_FindPart1(room)` (`"road%s"`, `src/truck/world.cpp:780`).
    #[must_use]
    pub fn find_part1(&self, room: NodeId) -> Option<NodeId> {
        let name = &self.graph.node(room)?.name;
        if name.len() < 4 {
            return None;
        }
        let target = format!("road{}", &name[4..]);
        self.graph.find_in_subtree(room, &target)
    }

    /// Retail `Model_FindPart2(room)` (`"obj%s"`, `src/truck/world.cpp:800`).
    #[must_use]
    pub fn find_part2(&self, room: NodeId) -> Option<NodeId> {
        let name = &self.graph.node(room)?.name;
        if name.len() < 4 {
            return None;
        }
        let target = format!("obj{}", &name[4..]);
        self.graph.find_in_subtree(room, &target)
    }

    /// Retail `Obj_FindPart673d20(room)` (`"dynamical"`, `src/truck/world.cpp:952`).
    #[must_use]
    pub fn find_dynamical(&self, room: NodeId) -> Option<NodeId> {
        self.graph.find_in_subtree(room, "dynamical")
    }

    fn cast_with_terrain(&self, root: NodeId, flags: QueryFlags, query: &mut SpatialQuery) -> u32 {
        if let Some(ref td) = self.terrain {
            let refs = td.hook_refs();
            let hook = Ht2TerrainHook {
                tiles: &refs,
                bounds: &td.bounds,
                probe_x: td.probe_x,
                probe_y: td.probe_y,
            };
            cast_ray_node(&self.graph, root, flags, query, Some(&hook))
        } else {
            cast_ray_node(&self.graph, root, flags, query, None)
        }
    }

    /// Retail `World_ObjectAt(room, r, from, to)` (`src/truck/world.cpp:490-502`).
    fn world_object_at(&self, room: NodeId, radius: f32, from: Vec3, to: Vec3) -> Option<NodeId> {
        let mut q = SpatialQuery::new(from, to, radius);
        let flags = if radius == 0.0 {
            QueryFlags(0)
        } else {
            QueryFlags(QueryFlags::SPHERE_SWEEP)
        };
        let r = self.cast_with_terrain(room, flags, &mut q);
        if (r & 2) != 0 { q.hit.hit_room } else { None }
    }

    /// Retail `Query_Parts2(room, mode, q)` (`src/truck/world.cpp:508-549`):
    /// tests `dynamical`, then `road%s` (`find_part1`), then portal neighbor `dynamical`/`road%s`.
    fn query_parts2(&self, room: NodeId, flags: QueryFlags, query: &mut SpatialQuery) -> u32 {
        let saved = query.clone();
        if let Some(road_part) = self.find_part1(room) {
            if let Some(dyn_node) = self.find_dynamical(room) {
                let r = self.cast_with_terrain(dyn_node, flags, query);
                if (r & 1) != 0 {
                    return r;
                }
                *query = saved.clone();
            }
            let r = self.cast_with_terrain(road_part, flags, query);
            if (r & 1) != 0 {
                return r;
            }
        }
        *query = saved.clone();
        let mut r = 0u32;
        if let Some(other) =
            self.world_object_at(room, saved.radius, saved.start_pos, saved.end_pos)
            && let Some(road_part) = self.find_part1(other)
        {
            if let Some(dyn_node) = self.find_dynamical(other) {
                r = self.cast_with_terrain(dyn_node, flags, query) | 2;
                query.hit.hit_room = Some(other);
                if (r & 1) != 0 {
                    return r;
                }
                *query = saved.clone();
            }
            r = self.cast_with_terrain(road_part, flags, query) | 2;
            query.hit.hit_room = Some(other);
        }
        r
    }

    /// Retail `Query_Parts1(room, mode, q)` (`src/truck/world.cpp:552-574`):
    /// tests `obj%s` (`find_part2`), then portal neighbor `obj%s`.
    fn query_parts1(&self, room: NodeId, flags: QueryFlags, query: &mut SpatialQuery) -> u32 {
        let saved = query.clone();
        if let Some(obj_part) = self.find_part2(room) {
            let r = self.cast_with_terrain(obj_part, flags, query);
            if (r & 1) != 0 {
                return r;
            }
        }
        *query = saved.clone();
        let mut r = 0u32;
        if let Some(other) =
            self.world_object_at(room, saved.radius, saved.start_pos, saved.end_pos)
            && let Some(obj_part) = self.find_part2(other)
        {
            r = self.cast_with_terrain(obj_part, flags, query) | 2;
            query.hit.hit_room = Some(other);
        }
        r
    }

    fn unpack_hit(&self, q: &SpatialQuery, raw_flags: u32, transform_world: bool) -> SceneQueryHit {
        let (point, normal) = if transform_world && (raw_flags & 1) != 0 {
            let (pt, nr) = obj_transform_query_vecs(
                &q.mat,
                [q.hit.point.x, q.hit.point.y, q.hit.point.z],
                [q.hit.normal.x, q.hit.normal.y, q.hit.normal.z],
            );
            (
                Vec3::new(pt[0], pt[1], pt[2]),
                Vec3::new(nr[0], nr[1], nr[2]),
            )
        } else {
            (q.hit.point, q.hit.normal)
        };

        let hit_mover = q
            .hit
            .hit_tag
            .filter(|&t| t != 0)
            .and_then(|t| self.tag_to_mover.get(&t).copied());

        let mut material = q.hit.info.as_ref().map(ints3_to_surface_material);
        // Retail `Hel_5739b0` (`helicopter.cpp:1418-1426`): stamp the hit mine's resource ID
        // (`itemId356`) into `material.params_bits[0]` so `wheel_surface` forwards the exact
        // per-instance `mine_id` to `on_mine_explode` without touching sibling mines.
        if let Some(tag) = q.hit.hit_tag
            && let Some(&mrid) = self.tag_to_mine_rid.get(&tag)
            && let Some(ref mut mat) = material
        {
            mat.params_bits[0] = mrid as u32;
            mat.param_count = mat.param_count.max(1);
        }

        SceneQueryHit {
            query_radius: q.radius,
            point,
            normal,
            start_pos: q.start_pos,
            dir: q.end_pos,
            rel_mat: q.mat,
            hit_node: q
                .hit
                .hit_room
                .map_or(HostNodeHandle::NULL, Self::encode_node),
            shape_handle: q
                .hit
                .hit_node
                .map_or(HostNodeHandle::NULL, Self::encode_node),
            shape_index: q.hit.sub_index,
            hit_mover,
            material,
            raw_flags,
        }
    }

    /// Executes any of the 21 retail [`SceneQueryKind`] queries directly on `SceneGraph` + terrain.
    pub fn query_scene(
        &self,
        kind: SceneQueryKind,
        skip: Option<MoverId>,
        room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
        radius: f32,
    ) -> Option<SceneQueryHit> {
        let skip_tag = skip.and_then(|m| self.mover_to_tag.get(&m).copied());
        let room_id = Self::decode_node(room);
        let mut q = SpatialQuery::new(from, to, radius);
        q.ignore_owner_tag = skip_tag;

        match kind {
            SceneQueryKind::GroundRay | SceneQueryKind::ProbeGround => {
                let rid = room_id?;
                let flags = if radius > 0.0 {
                    QueryFlags(QueryFlags::HIT_DYNAMIC | QueryFlags::SPHERE_SWEEP)
                } else {
                    QueryFlags(QueryFlags::HIT_DYNAMIC)
                };
                let saved = q.clone();
                let r2 = self.query_parts2(rid, flags, &mut q);
                if (r2 & 1) != 0 {
                    return Some(self.unpack_hit(&q, r2, true));
                }
                q = saved;
                let r1 = self.query_parts1(rid, flags, &mut q);
                ((r1 & 1) != 0).then(|| self.unpack_hit(&q, r1, true))
            }
            SceneQueryKind::ObstacleRay => {
                let rid = room_id?;
                let flags = if radius > 0.0 {
                    QueryFlags(QueryFlags::HIT_DYNAMIC | QueryFlags::SPHERE_SWEEP)
                } else {
                    QueryFlags(QueryFlags::HIT_DYNAMIC)
                };
                let r = self.cast_with_terrain(rid, flags, &mut q);
                ((r & 1) != 0).then(|| self.unpack_hit(&q, r, true))
            }
            SceneQueryKind::RestRay | SceneQueryKind::LosRay => {
                let rid = room_id?;
                q.radius = 0.0;
                let r = self.cast_with_terrain(rid, QueryFlags(QueryFlags::HIT_DYNAMIC), &mut q);
                ((r & 1) != 0).then(|| self.unpack_hit(&q, r, true))
            }
            SceneQueryKind::VehicleRayTest => {
                let rid = room_id?;
                q.radius = 0.0;
                q.ignore_owner_tag = None;
                let r = self.cast_with_terrain(rid, QueryFlags(0), &mut q);
                (r != 0).then(|| self.unpack_hit(&q, r, false))
            }
            SceneQueryKind::WheelGroundParts1 => {
                let rid = room_id?;
                let flags = if radius > 0.0 {
                    QueryFlags(QueryFlags::HIT_DYNAMIC | QueryFlags::SPHERE_SWEEP)
                } else {
                    QueryFlags(QueryFlags::HIT_DYNAMIC)
                };
                let r = self.query_parts1(rid, flags, &mut q);
                ((r & 1) != 0).then(|| self.unpack_hit(&q, r, true))
            }
            SceneQueryKind::WheelGroundParts2 => {
                let rid = room_id?;
                let r = self.query_parts2(rid, QueryFlags(QueryFlags::HIT_DYNAMIC), &mut q);
                ((r & 1) != 0).then(|| self.unpack_hit(&q, r, true))
            }
            SceneQueryKind::WheelGroundDefault => {
                let rid = room_id?;
                q.radius = 0.0;
                let r = self.cast_with_terrain(rid, QueryFlags(QueryFlags::HIT_DYNAMIC), &mut q);
                (r != 0).then(|| self.unpack_hit(&q, r, false))
            }
            SceneQueryKind::SlideMove => {
                let rid = room_id?;
                let flags = if radius > 0.0 {
                    QueryFlags(QueryFlags::HIT_DYNAMIC | QueryFlags::SPHERE_SWEEP)
                } else {
                    QueryFlags(QueryFlags::HIT_DYNAMIC)
                };
                let r = self.cast_with_terrain(rid, flags, &mut q);
                (r != 0).then(|| self.unpack_hit(&q, r, false))
            }
            SceneQueryKind::HullScene => {
                let rid = room_id?;
                q.radius = 0.0;
                let r = self.query_parts2(rid, QueryFlags(QueryFlags::HIT_DYNAMIC), &mut q);
                ((r & 1) != 0).then(|| self.unpack_hit(&q, r, true))
            }
            SceneQueryKind::HullSceneFallback => {
                let rid = room_id?;
                q.radius = 0.0;
                let r = self.query_parts1(rid, QueryFlags(QueryFlags::HIT_DYNAMIC), &mut q);
                ((r & 1) != 0).then(|| self.unpack_hit(&q, r, true))
            }
            SceneQueryKind::BodyLocalSegment => {
                let target = skip
                    .and_then(|m| self.mover_to_nodes.get(&m).and_then(|&(_, model)| model))
                    .or(room_id)?;
                q.radius = 0.0;
                q.ignore_owner_tag = None;
                q.switch_override = skip
                    .and_then(|m| self.mover_to_nodes.get(&m))
                    .and_then(|&(inst_id, _)| self.graph.instance_hit_switch(inst_id));
                let r = self.cast_with_terrain(target, QueryFlags(QueryFlags::HIT_DYNAMIC), &mut q);
                ((r & 1) != 0).then(|| self.unpack_hit(&q, r, false))
            }
            SceneQueryKind::BodySharpPoint => {
                let target = skip
                    .and_then(|m| self.mover_to_nodes.get(&m).map(|&(inst, _)| inst))
                    .or(room_id)?;
                q.radius = 0.0;
                q.ignore_owner_tag = None;
                let r = self.cast_with_terrain(target, QueryFlags(QueryFlags::HIT_DYNAMIC), &mut q);
                ((r & 1) != 0).then(|| self.unpack_hit(&q, r, true))
            }
            SceneQueryKind::BodySharpSphere => {
                let target = skip
                    .and_then(|m| self.mover_to_nodes.get(&m).map(|&(inst, _)| inst))
                    .or(room_id)?;
                q.ignore_owner_tag = None;
                let r = self.cast_with_terrain(
                    target,
                    QueryFlags(
                        QueryFlags::HIT_DYNAMIC
                            | QueryFlags::SPHERE_SWEEP
                            | QueryFlags::CLAMP_OVERLAP,
                    ),
                    &mut q,
                );
                ((r & 1) != 0).then(|| self.unpack_hit(&q, r, true))
            }
            SceneQueryKind::NeighbourQuery => {
                let rid = room_id?;
                q.ignore_owner_tag = None;
                let r = self.cast_with_terrain(
                    rid,
                    QueryFlags(QueryFlags::HIT_DYNAMIC | QueryFlags::SPHERE_SWEEP),
                    &mut q,
                );
                ((r & 1) != 0).then(|| self.unpack_hit(&q, r, true))
            }
            SceneQueryKind::LookAtSign => {
                let rid = room_id?;
                q.radius = 0.0;
                q.ignore_owner_tag = None;
                let r = self.cast_with_terrain(rid, QueryFlags(QueryFlags::HIT_DYNAMIC), &mut q);
                ((r & 1) != 0).then(|| self.unpack_hit(&q, r, false))
            }
            SceneQueryKind::CamAvoidNeighbor => {
                let rid = room_id?;
                let r = self.cast_with_terrain(
                    rid,
                    QueryFlags(QueryFlags::HIT_DYNAMIC | QueryFlags::SPHERE_SWEEP),
                    &mut q,
                );
                (r != 0).then(|| self.unpack_hit(&q, r, false))
            }
            SceneQueryKind::CamAvoidPart2 => {
                let rid = room_id?;
                q.hit.hit_room = Some(rid);
                let part = self.find_part2(rid)?;
                let r = self.cast_with_terrain(
                    part,
                    QueryFlags(QueryFlags::HIT_DYNAMIC | QueryFlags::SPHERE_SWEEP),
                    &mut q,
                );
                (r != 0).then(|| self.unpack_hit(&q, r, false))
            }
            SceneQueryKind::CamAvoidPart1 => {
                let rid = room_id?;
                q.hit.hit_room = Some(rid);
                let part = self.find_part1(rid)?;
                let r = self.cast_with_terrain(
                    part,
                    QueryFlags(QueryFlags::HIT_DYNAMIC | QueryFlags::SPHERE_SWEEP),
                    &mut q,
                );
                (r != 0).then(|| self.unpack_hit(&q, r, false))
            }
            SceneQueryKind::CamAvoidRoom => {
                let rid = room_id?;
                q.hit.hit_room = Some(rid);
                let r = self.cast_with_terrain(rid, QueryFlags(0), &mut q);
                (r != 0).then(|| self.unpack_hit(&q, r, false))
            }
            // Deviation DEV-049: static-only segment query ignoring dynamic movers.
            SceneQueryKind::StaticSegment => {
                let rid = room_id?;
                q.radius = 0.0;
                q.ignore_owner_tag = None;
                let r = self.cast_with_terrain(rid, QueryFlags(0), &mut q);
                ((r & 1) != 0).then(|| self.unpack_hit(&q, r, true))
            }
        }
    }

    /// Retail `Query_HitObject(room, from, to)` (`src/truck/world.cpp:268`).
    #[must_use]
    pub fn query_room_transition(
        &self,
        room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
    ) -> Option<HostNodeHandle> {
        let rid = Self::decode_node(room)?;
        let next = if let Some(ref td) = self.terrain {
            let refs = td.hook_refs();
            let hook = Ht2TerrainHook {
                tiles: &refs,
                bounds: &td.bounds,
                probe_x: td.probe_x,
                probe_y: td.probe_y,
            };
            self.graph.query_room_transition(rid, from, to, Some(&hook))
        } else {
            self.graph.query_room_transition(rid, from, to, None)
        };
        Some(next.map(Self::encode_node).unwrap_or(room))
    }

    /// Retail `Obj_Lookup4e5b22(room, from, to, &oob)`.
    #[must_use]
    pub fn lookup_room_with_flag(
        &self,
        room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
    ) -> (Option<HostNodeHandle>, bool) {
        let Some(rid) = Self::decode_node(room) else {
            return (None, false);
        };
        let (next, oob) = if let Some(ref td) = self.terrain {
            let refs = td.hook_refs();
            let hook = Ht2TerrainHook {
                tiles: &refs,
                bounds: &td.bounds,
                probe_x: td.probe_x,
                probe_y: td.probe_y,
            };
            self.graph.lookup_room_with_flag(rid, from, to, Some(&hook))
        } else {
            self.graph.lookup_room_with_flag(rid, from, to, None)
        };
        (Some(next.map(Self::encode_node).unwrap_or(room)), oob)
    }

    /// Retail `Bridge_QueryShapeOverlap` (`src/truck/truck_world_host_bridge.cpp:326-339`):
    /// returns `true` (blocked) when downward ray misses ground OR hits another mover,
    /// `false` (clear) when hitting static ground.
    #[must_use]
    pub fn query_shape_overlap(
        &self,
        skip: Option<MoverId>,
        room: HostNodeHandle,
        mat: &Mat3x4,
    ) -> bool {
        if room.is_null() {
            return false;
        }
        let hi = Vec3::new(mat.m[9], mat.m[10], mat.m[11] + 10.0);
        let lo = Vec3::new(mat.m[9], mat.m[10], mat.m[11] - 10.0);
        let Some(hit) =
            self.query_scene(SceneQueryKind::WheelGroundDefault, skip, room, hi, lo, 0.0)
        else {
            return true;
        };
        if (hit.raw_flags & 1) == 0 {
            return true;
        }
        hit.hit_mover.is_some()
    }

    /// Retail `Enum_56f3f0` + `Enum_56f650` (`src/truck/truck_world_host_bridge.cpp:271-324`).
    #[must_use]
    pub fn query_sharp_points(
        &self,
        room: HostNodeHandle,
        center: Vec3,
        radius: f32,
    ) -> Vec<SharpPointGroup> {
        let Some(rid) = Self::decode_node(room) else {
            return Vec::new();
        };
        let hits = self.graph.query_sharp_points(rid, center, radius);
        hits.into_iter()
            .map(|h| {
                let message = if h.extra_words.is_empty() {
                    None
                } else {
                    let fw = h.extra_words[0];
                    let msg = (fw & 0xFFFF) as i16 as i32;
                    let kind = fw >> 16;
                    let value_word = h.extra_words.get(1).copied().unwrap_or(0) as u32;
                    let text_pair = if kind == 6 && h.extra_words.len() > 1 {
                        decode_two_cstrs_from_words(&h.extra_words[1..])
                    } else {
                        (String::new(), String::new())
                    };
                    let target_handle = if kind == 2 {
                        h.extra_words.get(1).map_or(HostNodeHandle::NULL, |&raw| {
                            Self::encode_node(NodeId(raw as u32))
                        })
                    } else {
                        HostNodeHandle::NULL
                    };
                    Some(SharpPointMessage {
                        msg,
                        kind,
                        value_word,
                        target_handle,
                        text_pair,
                    })
                };
                SharpPointGroup {
                    local_points: h.points,
                    node_world_mat: h.frame_world_mat,
                    is_sphere: h.is_sphere_flag != 0,
                    radius: h.radius,
                    node: h.frame_node.map_or(HostNodeHandle::NULL, Self::encode_node),
                    list_obj: Self::encode_node(h.node),
                    message,
                }
            })
            .collect()
    }

    /// Retail `probe_walk` -> [`WorldEventItem`] list (`Car_WorldEvent`, mode `1`).
    #[must_use]
    pub fn query_world_events(&self, room: HostNodeHandle, pos: Vec3) -> Vec<WorldEventItem> {
        let Some(rid) = Self::decode_node(room) else {
            return Vec::new();
        };
        self.graph
            .probe_walk(rid, pos)
            .into_iter()
            .map(|m| {
                let mut data = [0.0f32; 4];
                let has_data = !m.values.is_empty();
                for (dst, &src) in data.iter_mut().zip(m.values.iter()) {
                    *dst = f32::from_bits(src as u32);
                }
                WorldEventItem {
                    a: m.a,
                    b: m.b,
                    has_data,
                    data,
                }
            })
            .collect()
    }

    /// Retail `probe_walk` -> [`CarSceneEvent`] list (`Car_HandleEvent`, mode `0`).
    #[must_use]
    pub fn query_light_set_events<F, G>(
        &self,
        room: HostNodeHandle,
        pos: Vec3,
        mut is_spike_active: F,
        mut fire_zone_info: G,
    ) -> Vec<CarSceneEvent>
    where
        F: FnMut(i32) -> bool,
        G: FnMut(i32) -> (i32, Mat3x4),
    {
        let Some(rid) = Self::decode_node(room) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for m in self.graph.probe_walk(rid, pos) {
            match m.a {
                4 => out.push(CarSceneEvent::SpeedLimit { speed_arg: m.b }),
                9 => out.push(CarSceneEvent::EdgeHold),
                12 => out.push(CarSceneEvent::RoadFlag { value: m.b }),
                31 => {
                    if is_spike_active(m.b) && m.values.len() >= 7 {
                        let f = |i: usize| f32::from_bits(m.values[i] as u32);
                        out.push(CarSceneEvent::RopeStrip {
                            a: Vec3::new(f(0), f(1), f(2)),
                            b: Vec3::new(f(3), f(4), f(5)),
                            width: f(6),
                        });
                    }
                }
                32 => {
                    let (mask, station_mat) = fire_zone_info(m.b);
                    out.push(CarSceneEvent::FireZone { mask, station_mat });
                }
                _ => {}
            }
        }
        out
    }

    // -----------------------------------------------------------------------
    // Room Module Loading (`Fw_LoadRoom`) & Dynamic Neighbor Streaming (4095)
    // -----------------------------------------------------------------------

    fn resolve_map_paths(&self, vfs: &dyn Vfs, mod_name: &str) -> (String, Option<String>) {
        let prefix = self.scene_subdir.trim_end_matches(['/', '\\']);
        let b3d = format!("{prefix}/{mod_name}.b3d");
        let stems = match self.detail_level {
            0 => [
                format!("{prefix}/{mod_name}2"),
                format!("{prefix}/{mod_name}"),
            ],
            1 | 2 => [
                format!("{prefix}/{mod_name}1"),
                format!("{prefix}/{mod_name}"),
            ],
            _ => [
                format!("{prefix}/{mod_name}"),
                format!("{prefix}/{mod_name}1"),
            ],
        };
        let res = stems
            .into_iter()
            .find_map(|stem| openkor_formats::scene_res::resolve_scene_res_path(vfs, &stem));
        (b3d, res)
    }

    /// Hard room jump (`Fw_LoadRoom` at `src/engine/framework.cpp:1534`):
    /// unmounts all currently mounted map clusters (preserving `common`/`trucks`/`cabines`),
    /// mounts `<subdir><mod_name>.b3d`, links portals, and resolves `room_name`.
    pub fn load_room(
        &mut self,
        vfs: &dyn Vfs,
        mod_name: &str,
        room_name: &str,
    ) -> Result<RoomStreamPlan, SceneError> {
        let mut plan = RoomStreamPlan::default();

        // Clear any presentation-only Free Cam overlays before hard room jump.
        self.clear_free_cam_modules();

        // Unmount all currently mounted non-common map clusters (neighbors first, current last).
        let cur_lower = self.camera_module.to_ascii_lowercase();
        let to_unmount: Vec<(String, ClusterId)> = self
            .map_clusters
            .iter()
            .map(|(k, &cid)| (k.clone(), cid))
            .collect();
        for (name, cid) in &to_unmount {
            if *name != cur_lower {
                self.graph.unmount_cluster(*cid);
                self.cluster_res_paths.remove(cid);
                plan.unmounted_modules.push(name.clone());
            }
        }
        for (name, cid) in &to_unmount {
            if *name == cur_lower {
                self.graph.unmount_cluster(*cid);
                self.cluster_res_paths.remove(cid);
                plan.unmounted_modules.push(name.clone());
            }
        }
        self.map_clusters.clear();
        self.prune_dead_tree_line_nodes();

        let mod_lower = mod_name.to_ascii_lowercase();
        let (b3d_path, res_path) = self.resolve_map_paths(vfs, mod_name);
        let cid = self.graph.mount_cluster_from_vfs(
            vfs,
            mod_name,
            &b3d_path,
            res_path.as_deref(),
            None,
        )?;
        self.attach_cluster_tree_colliders(cid);
        self.map_clusters.insert(mod_lower, cid);
        if let Some(rp) = res_path {
            self.cluster_res_paths.insert(cid, (rp, false));
        }
        self.camera_module = mod_name.to_owned();
        self.last_stream_code.clear();

        // Resolve camera room inside the newly mounted cluster (falling back to its first room).
        let room_node = self
            .graph
            .find_by_name(room_name)
            .filter(|&nid| self.graph.node(nid).is_some_and(|n| n.cluster == cid))
            .or_else(|| {
                self.graph
                    .rooms()
                    .iter()
                    .copied()
                    .find(|&nid| self.graph.node(nid).is_some_and(|n| n.cluster == cid))
            });
        self.camera_room = room_node.map_or(HostNodeHandle::NULL, Self::encode_node);
        plan.mounted_module = Some(mod_name.to_owned());
        Ok(plan)
    }

    /// Returns currently mounted simulation map module names (neighbors first, `camera_module`
    /// last — matching `load_room` unmount order) so callers can deactivate module resources
    /// while room nodes are still alive in [`SceneGraph`].
    #[must_use]
    pub fn mounted_sim_map_modules(&self) -> Vec<String> {
        let cur_lower = self.camera_module.to_ascii_lowercase();
        let mut out = Vec::with_capacity(self.map_clusters.len());
        for name in self.map_clusters.keys() {
            if *name != cur_lower {
                out.push(name.clone());
            }
        }
        if self.map_clusters.contains_key(&cur_lower) {
            out.push(cur_lower);
        }
        out
    }

    /// Checks for retail trigger `SceInts3::a == 4095` (`Loader_OnMessage`) at the current
    /// camera position and returns `(modules_to_unmount, target_module)` without unmounting
    /// any cluster yet, so the host can deactivate module resources while room nodes are alive.
    pub fn find_streaming_transition(&mut self) -> Option<(Vec<String>, String)> {
        let cam_rid = Self::decode_node(self.camera_room)?;
        let cam_pos = Vec3::new(
            self.camera_matrix.m[9],
            self.camera_matrix.m[10],
            self.camera_matrix.m[11],
        );

        // Track owning cluster name if camera transitioned across a portal into an already-mounted neighbor.
        if let Some(cur_cid) = self.graph.node(cam_rid).map(|n| n.cluster)
            && let Some(cl) = self.graph.cluster(cur_cid)
            && !self.common_clusters.contains(&cur_cid)
        {
            self.camera_module = cl.name.clone();
        }

        let target_mod = self
            .graph
            .probe_walk(cam_rid, cam_pos)
            .into_iter()
            .find(|m| m.a == 4095 && !m.values.is_empty())
            .and_then(|m| decode_trigger_module_name(&m.values))?;
        let target_lower = target_mod.to_ascii_lowercase();
        if self.map_clusters.contains_key(&target_lower) || self.last_stream_code == target_lower {
            return None;
        }

        let cur_cid = self.graph.node(cam_rid).map(|n| n.cluster);
        let linked_neighbors = cur_cid
            .map(|cid| self.linked_neighbor_clusters(cid))
            .unwrap_or_default();
        let mut to_unmount = Vec::new();
        for nbr_cid in linked_neighbors {
            if self.common_clusters.contains(&nbr_cid)
                || Some(nbr_cid) == cur_cid
                || self.free_cam_clusters.values().any(|&c| c == nbr_cid)
            {
                continue;
            }
            if let Some(nbr_name) = self.graph.cluster(nbr_cid).map(|c| c.name.clone()) {
                to_unmount.push(nbr_name);
            }
        }
        Some((to_unmount, target_mod))
    }

    /// Commits a transition returned by [`Self::find_streaming_transition`]: unmounts `to_unmount`
    /// clusters and mounts/promotes `target_mod`.
    pub fn commit_streaming_transition(
        &mut self,
        vfs: &dyn Vfs,
        to_unmount: &[String],
        target_mod: &str,
    ) -> Result<RoomStreamPlan, SceneError> {
        let mut plan = RoomStreamPlan::default();
        for nbr_name in to_unmount {
            let key = nbr_name.to_ascii_lowercase();
            if let Some(nbr_cid) = self.map_clusters.remove(&key) {
                self.graph.unmount_cluster(nbr_cid);
                self.cluster_res_paths.remove(&nbr_cid);
                if self.last_stream_code.eq_ignore_ascii_case(nbr_name) {
                    self.last_stream_code.clear();
                }
                plan.unmounted_modules.push(nbr_name.clone());
            }
        }
        self.prune_dead_tree_line_nodes();

        // Phase 1-2: promote existing Free Cam overlay or mount new neighbor cluster.
        let target_lower = target_mod.to_ascii_lowercase();
        if let Some(existing_cid) = self.free_cam_clusters.remove(&target_lower) {
            self.attach_cluster_tree_colliders(existing_cid);
            self.map_clusters.insert(target_lower.clone(), existing_cid);
        } else {
            let (b3d_path, res_path) = self.resolve_map_paths(vfs, target_mod);
            let cid = self.graph.mount_cluster_from_vfs(
                vfs,
                target_mod,
                &b3d_path,
                res_path.as_deref(),
                None,
            )?;
            self.attach_cluster_tree_colliders(cid);
            self.map_clusters.insert(target_lower.clone(), cid);
            if let Some(rp) = res_path {
                self.cluster_res_paths.insert(cid, (rp, false));
            }
        }
        self.last_stream_code = target_lower;
        plan.mounted_module = Some(target_mod.to_owned());
        Ok(plan)
    }

    fn linked_neighbor_clusters(&self, cur_cid: ClusterId) -> Vec<ClusterId> {
        let mut out = BTreeSet::new();
        for &pid in self.graph.portals() {
            let Some(pnode) = self.graph.node(pid) else {
                continue;
            };
            if pnode.cluster != cur_cid || (pnode.flags & 2) == 0 {
                continue;
            }
            if let SceneNodeKind::Portal(ref p) = pnode.kind
                && let Some(target_id) = p.resolved_target
                && let Some(target_node) = self.graph.node(target_id)
                && target_node.cluster != cur_cid
            {
                out.insert(target_node.cluster);
            }
        }
        out.into_iter().collect()
    }

    /// Unmounts all map clusters (keeping `common`/`trucks`/`cabines`) and clears mover maps.
    pub fn unload_map_clusters(&mut self) -> Vec<String> {
        self.clear_free_cam_modules();
        let mut unmounted = Vec::new();
        let to_unmount: Vec<(String, ClusterId)> = self
            .map_clusters
            .iter()
            .map(|(k, &cid)| (k.clone(), cid))
            .collect();
        for (name, cid) in to_unmount {
            self.graph.unmount_cluster(cid);
            self.cluster_res_paths.remove(&cid);
            unmounted.push(name);
        }
        self.map_clusters.clear();
        self.mover_to_nodes.clear();
        self.mover_to_tag.clear();
        self.tag_to_mover.clear();
        self.node_to_mover.clear();
        self.tag_to_mine_rid.clear();
        self.mine_rid_to_inst.clear();
        self.tree_line_nodes.clear();
        self.terrain_solid_trees = [None; 16];
        self.camera_module.clear();
        self.camera_room = HostNodeHandle::NULL;
        self.last_stream_code.clear();
        unmounted
    }
}

fn ints3_to_surface_material(info: &B3dInts3) -> SurfaceMaterial {
    let mut params_bits = [0u32; 4];
    for (dst, &src) in params_bits.iter_mut().zip(info.values.iter()) {
        *dst = src as u32;
    }
    SurfaceMaterial {
        kind0: info.a,
        kind1: info.b,
        param_count: info.values.len() as i32,
        params_bits,
    }
}

fn decode_trigger_module_name(words: &[i32]) -> Option<String> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let trimmed = &bytes[..end];
    if trimmed.is_empty() {
        return None;
    }
    Some(decode_cp1251(trimmed))
}

fn decode_two_cstrs_from_words(words: &[i32]) -> (String, String) {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let nul1 = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let a = decode_cp1251(&bytes[..nul1]);
    let rest = if nul1 + 1 < bytes.len() {
        &bytes[nul1 + 1..]
    } else {
        &[]
    };
    let nul2 = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
    let b = decode_cp1251(&rest[..nul2]);
    (a, b)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use openkor_vfs::HostFs;

    use super::*;

    fn game_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
            .join("game")
    }

    #[test]
    fn handle_encoding_round_trips_nodes_and_cluster_tags() {
        assert_eq!(NativeSceneAdapter::decode_node(HostNodeHandle::NULL), None);
        assert_eq!(
            NativeSceneAdapter::decode_cluster(HostNodeHandle::NULL),
            None
        );

        let nh = NativeSceneAdapter::encode_node(NodeId(42));
        assert_eq!(NativeSceneAdapter::decode_node(nh), Some(NodeId(42)));
        assert_eq!(NativeSceneAdapter::decode_cluster(nh), None);

        let ch = NativeSceneAdapter::encode_cluster(ClusterId(7));
        assert_eq!(NativeSceneAdapter::decode_cluster(ch), Some(ClusterId(7)));
        assert_eq!(NativeSceneAdapter::decode_node(ch), None);
    }

    #[test]
    fn retail_ap_scene_queries_terrain_and_room_streaming() {
        let dir = game_dir();
        if !dir.join("ENV").join("ap.b3d").is_file() {
            return;
        }
        let fs = HostFs::with_root(&dir);
        let mut adapter = NativeSceneAdapter::new();
        adapter.mount_common_clusters(&fs).unwrap();
        let mut seed = 1_u32;
        adapter
            .load_terrain(&fs, || {
                seed = seed.wrapping_mul(214_013).wrapping_add(2_531_011);
                ((seed >> 16) & 0x7fff) as i32
            })
            .unwrap();

        let plan = adapter.load_room(&fs, "ap", "room_ap_044").unwrap();
        assert_eq!(plan.mounted_module.as_deref(), Some("ap"));
        assert!(!adapter.camera_room.is_null());
        assert_eq!(
            adapter.node_name(adapter.camera_room).as_deref(),
            Some("room_ap_044")
        );
        let owner = adapter.node_owner(adapter.camera_room);
        assert_eq!(adapter.node_name(owner).as_deref(), Some("ap"));

        // `find_part1` ("road_ap_044") resolves in subtree; locate a real road polygon centroid in world space.
        let room_id = NativeSceneAdapter::decode_node(adapter.camera_room).unwrap();
        let road_id = adapter
            .find_part1(room_id)
            .expect("road_ap_044 must exist under room_ap_044");
        let mut probe_pt = None;
        let mut visited = BTreeSet::new();
        let mut stack = vec![(road_id, Mat3x4::IDENTITY)];
        while let Some((nid, xform)) = stack.pop() {
            if !visited.insert(nid) {
                continue;
            }
            let Some(n) = adapter.graph.node(nid) else {
                continue;
            };
            match &n.kind {
                SceneNodeKind::Trigger {
                    shape: openkor_scene::SceneShape::Polygons(polys),
                    ..
                } => {
                    for poly in polys {
                        if poly.plane.normal.z > 0.5 && poly.points.len() >= 3 {
                            let sum = poly.points.iter().copied().fold(Vec3::ZERO, |a, b| a + b);
                            let local = sum * (1.0 / poly.points.len() as f32);
                            probe_pt = Some(local.transform_point(&xform));
                            break;
                        }
                    }
                    if probe_pt.is_some() {
                        break;
                    }
                }
                SceneNodeKind::NamedGroup {
                    target_node: Some(t),
                    ..
                }
                | SceneNodeKind::VertexGroup1 {
                    hit_node: Some(t), ..
                } => stack.push((*t, xform)),
                SceneNodeKind::Instance {
                    transform_node,
                    target_node: Some(t),
                    ..
                } => {
                    let inst_m = transform_node
                        .and_then(|tn| adapter.graph.node_local_matrix(tn))
                        .unwrap_or(Mat3x4::IDENTITY);
                    stack.push((*t, inst_m.mul_mat(&xform)));
                }
                _ => {}
            }
            for slot in &n.slots {
                for &child in slot {
                    stack.push((child, xform));
                }
            }
        }
        let center = probe_pt.expect("road_ap_044 must contain an upward-facing road polygon");

        // Downward ground ray over the road polygon centroid hits road surface.
        let hit = adapter.query_scene(
            SceneQueryKind::WheelGroundParts2,
            None,
            adapter.camera_room,
            Vec3::new(center.x, center.y, center.z + 20.0),
            Vec3::new(center.x, center.y, center.z - 20.0),
            0.0,
        );
        assert!(
            hit.is_some(),
            "expected road ground hit in room_ap_044 at {center:?}"
        );
        let h = hit.unwrap();
        assert!(h.point.z.is_finite() && h.normal.z > 0.2);

        // `query_shape_overlap` on clear road returns `false` (not blocked).
        let clear_mat = Mat3x4::translation(Vec3::new(center.x, center.y, h.point.z + 1.0));
        assert!(!adapter.query_shape_overlap(None, adapter.camera_room, &clear_mat));

        // Room jump to `aa` unmounts `ap` cleanly.
        let plan2 = adapter.load_room(&fs, "aa", "room_aa_001").unwrap();
        assert_eq!(plan2.unmounted_modules, vec!["ap".to_owned()]);
        assert_eq!(plan2.mounted_module.as_deref(), Some("aa"));
    }

    #[test]
    fn detach_mine_instance_only_removes_target_mine_and_stamps_sibling_rid() {
        use openkor_formats::b3d::B3dInts3;
        use openkor_math::Plane;
        use openkor_scene::{SceneNode, SceneNodeKind, ScenePolygon, SceneShape};

        let mut adapter = NativeSceneAdapter::new();
        let common = ClusterId(0);
        let room_id = adapter.graph.insert_node(SceneNode {
            id: NodeId(0),
            cluster: common,
            alive: true,
            name: "room_test".to_owned(),
            raw_kind: 19,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::ZERO, 100.0),
            slots: vec![Vec::new()],
            kind: SceneNodeKind::Room {
                ways: Vec::new(),
                env_params: None,
                env_mat_table: Vec::new(),
            },
        });
        let road_id = adapter.graph.insert_node(SceneNode {
            id: NodeId(0),
            cluster: common,
            alive: true,
            name: "road_test".to_owned(),
            raw_kind: 5,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::ZERO, 100.0),
            slots: vec![Vec::new()],
            kind: SceneNodeKind::SortedGroup,
        });
        adapter.graph.attach_child(room_id, 0, road_id);

        // Shared mine model (`NamedGroup` -> proxy `Trigger`, matching retail `AnmObj0001`).
        let trigger_id = adapter.graph.insert_node(SceneNode {
            id: NodeId(0),
            cluster: common,
            alive: true,
            name: "mine_hit".to_owned(),
            raw_kind: 23,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::ZERO, 2.0),
            slots: vec![Vec::new()],
            kind: SceneNodeKind::Trigger {
                info: B3dInts3 {
                    a: 7,
                    b: 1,
                    values: vec![0],
                },
                shape: SceneShape::Polygons(vec![ScenePolygon {
                    plane: Plane {
                        normal: Vec3::new(0.0, 0.0, 1.0),
                        d: 0.0,
                    },
                    center: Vec3::ZERO,
                    radius: 2.0,
                    points: vec![
                        Vec3::new(-1.0, -1.0, 0.0),
                        Vec3::new(1.0, -1.0, 0.0),
                        Vec3::new(1.0, 1.0, 0.0),
                        Vec3::new(-1.0, 1.0, 0.0),
                    ],
                }]),
            },
        });
        let _mine_model = adapter.graph.insert_node(SceneNode {
            id: NodeId(0),
            cluster: common,
            alive: true,
            name: "AnmObj0001".to_owned(),
            raw_kind: 5,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::ZERO, 2.0),
            slots: vec![Vec::new()],
            kind: SceneNodeKind::NamedGroup {
                target_ref: "mine_hit".to_owned(),
                target_node: Some(trigger_id),
            },
        });

        let room_h = NativeSceneAdapter::encode_node(room_id);
        let mine_a_rid = 1001;
        let mine_b_rid = 1002;

        assert!(
            adapter
                .spawn_road_hazard_instance(
                    room_h,
                    Mat3x4::translation(Vec3::new(0.0, 0.0, 0.0)),
                    "AnmObj0001",
                    "MineKey",
                    "mine_a",
                    Some(mine_a_rid),
                )
                .is_some()
        );
        assert!(
            adapter
                .spawn_road_hazard_instance(
                    room_h,
                    Mat3x4::translation(Vec3::new(10.0, 0.0, 0.0)),
                    "AnmObj0001",
                    "MineKey",
                    "mine_b",
                    Some(mine_b_rid),
                )
                .is_some()
        );

        // Both mines hit and stamp their own resource ID into `params_bits[0]`.
        let hit_a = adapter
            .query_scene(
                SceneQueryKind::WheelGroundParts2,
                None,
                room_h,
                Vec3::new(0.0, 0.0, 2.0),
                Vec3::new(0.0, 0.0, -2.0),
                0.0,
            )
            .expect("mine A must hit before detach");
        assert_eq!(hit_a.material.unwrap().params_bits[0], mine_a_rid as u32);

        // Detaching mine A removes mine A from spatial queries while mine B remains hit-testable.
        adapter.detach_mine_instance(mine_a_rid);
        assert!(
            adapter
                .query_scene(
                    SceneQueryKind::WheelGroundParts2,
                    None,
                    room_h,
                    Vec3::new(0.0, 0.0, 2.0),
                    Vec3::new(0.0, 0.0, -2.0),
                    0.0,
                )
                .is_none(),
            "detached mine A must no longer hit"
        );
        let hit_b = adapter
            .query_scene(
                SceneQueryKind::WheelGroundParts2,
                None,
                room_h,
                Vec3::new(10.0, 0.0, 2.0),
                Vec3::new(10.0, 0.0, -2.0),
                0.0,
            )
            .expect("sibling mine B must remain hit-testable");
        assert_eq!(hit_b.material.unwrap().params_bits[0], mine_b_rid as u32);
    }

    #[test]
    fn node_world_matrix_resolves_dynamic_instance_transform() {
        let mut adapter = NativeSceneAdapter::new();
        let common = ClusterId(0);
        let pose = Mat3x4::translation(Vec3::new(125.0, -42.5, 3.25));
        let (inst_id, _) = adapter.graph.spawn_dynamic_instance(
            common,
            "truck_inst",
            pose,
            None,
            BoundingSphere::new(Vec3::ZERO, 5.0),
            None,
        );
        let handle = NativeSceneAdapter::encode_node(inst_id);
        assert_eq!(adapter.node_world_matrix(handle), pose);
    }

    #[test]
    fn hide_inactive_cluster_hazards_hides_mines_and_spikes_case_insensitively() {
        let mut adapter = NativeSceneAdapter::new();
        let clu = ClusterId(5);
        let sphere = BoundingSphere::new(Vec3::ZERO, 2.0);
        let (mine_id, _) = adapter.graph.spawn_dynamic_instance(
            clu,
            "AnmObj0001042",
            Mat3x4::IDENTITY,
            None,
            sphere,
            None,
        );
        let (spike_id, _) = adapter.graph.spawn_dynamic_instance(
            clu,
            "anmobj0002011",
            Mat3x4::IDENTITY,
            None,
            sphere,
            None,
        );
        let (other_anm, _) = adapter.graph.spawn_dynamic_instance(
            clu,
            "AnmObj0201010",
            Mat3x4::IDENTITY,
            None,
            sphere,
            None,
        );
        let (prop_id, _) = adapter.graph.spawn_dynamic_instance(
            clu,
            "RoadSign01",
            Mat3x4::IDENTITY,
            None,
            sphere,
            None,
        );

        adapter.hide_inactive_cluster_hazards(clu);

        assert!(adapter.graph.is_node_hidden(mine_id));
        assert!(adapter.graph.is_node_hidden(spike_id));
        assert!(
            !adapter.graph.is_node_hidden(other_anm),
            "non-hazard AnmObj kind != 00 must stay visible"
        );
        assert!(
            !adapter.graph.is_node_hidden(prop_id),
            "regular scenery instances must stay visible"
        );
    }

    #[test]
    fn sync_terrain_solid_trees_attaches_updates_hides_and_clears_on_unload() {
        let mut adapter = NativeSceneAdapter::new();
        let clu = adapter.graph.add_empty_cluster("aa");
        adapter.map_clusters.insert("aa".to_owned(), clu);
        let room_id = adapter.graph.insert_node(SceneNode {
            id: NodeId(0),
            cluster: clu,
            alive: true,
            name: "room_aa_000".to_owned(),
            raw_kind: 19,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::ZERO, 1000.0),
            slots: vec![Vec::new()],
            kind: SceneNodeKind::Room {
                ways: Vec::new(),
                env_params: None,
                env_mat_table: Vec::new(),
            },
        });
        let room_h = NativeSceneAdapter::encode_node(room_id);

        adapter.sync_terrain_solid_trees(&[
            [10.0, 20.0, 0.0, 10.0, 20.0, 4.0],
            [30.0, 40.0, 1.0, 30.0, 40.0, 5.0],
        ]);
        let hits = adapter.query_sharp_points(room_h, Vec3::new(10.0, 20.0, 1.0), 3.0);
        assert_eq!(hits.len(), 1);
        assert!(hits[0].is_sphere);
        assert!((hits[0].radius - 0.5).abs() < 1e-6);

        // Shrinking the list hides unused slots without recreating active ones.
        adapter.sync_terrain_solid_trees(&[[10.0, 20.0, 0.0, 10.0, 20.0, 4.0]]);
        assert!(
            adapter
                .query_sharp_points(room_h, Vec3::new(30.0, 40.0, 1.0), 3.0)
                .is_empty()
        );

        adapter.unload_map_clusters();
        assert!(adapter.terrain_solid_trees.iter().all(Option::is_none));
    }

    #[test]
    fn resolve_map_paths_honors_rmp_res_pro_and_detail_level_stems() {
        let vfs = openkor_vfs::MemoryVfs::new();
        vfs.create_dir_all("ENV").unwrap();
        let mut adapter = NativeSceneAdapter::new();
        adapter.detail_level = 4;

        // Directory named `ENV/ap.rmp` is ignored; falls back to `.pro` when `.res` is absent.
        vfs.create_dir_all("ENV/ap.rmp").unwrap();
        vfs.write("ENV/ap.pro", b"COLORS 0\n").unwrap();
        assert_eq!(
            adapter.resolve_map_paths(&vfs, "ap").1.as_deref(),
            Some("ENV/ap.pro")
        );

        // `.res` overrides `.pro`.
        vfs.write("ENV/ap.res", b"COLORS 0\0").unwrap();
        assert_eq!(
            adapter.resolve_map_paths(&vfs, "ap").1.as_deref(),
            Some("ENV/ap.res")
        );

        // Detail tier 1 prefers stem `ap1` (`.rmp` > `.res` > `.pro`) over base `ap`.
        adapter.detail_level = 1;
        vfs.write("ENV/ap1.rmp", b"COLORS 0\0").unwrap();
        vfs.write("ENV/ap1.res", b"COLORS 0\0").unwrap();
        assert_eq!(
            adapter.resolve_map_paths(&vfs, "ap").1.as_deref(),
            Some("ENV/ap1.rmp")
        );
    }
}
