//! Scene graph assembly, cluster/room/portal/material/overlay registries,
//! deterministic cross-cluster name resolution, and bounding-sphere merging.

use std::collections::BTreeMap;
use std::fmt;

use openkor_formats::b3d::{
    B3dClusterGroup, B3dError, B3dFile, B3dFlatFace, B3dInts3, B3dLightKind, B3dMeshFaces, B3dNode,
    B3dNodeData, B3dShape, B3dVertexKey, load_b3d, parse_b3d,
};
use openkor_formats::ovl::{OvlError, OvlFile, load_ovl, parse_ovl};
use openkor_formats::scene_res::{
    MaterialSpec, SceneResError, SceneResFile, parse_scene_res, road_material_slot,
};
use openkor_formats::txr::probe_txr_meta;
use openkor_formats::wire::{LeReader, WireCodec, engine::TgaHeader};
use openkor_math::{Mat3x4, Plane, Vec3};
use openkor_vfs::Vfs;

use crate::ids::{
    BoundingSphere, ClusterId, MaterialId, NodeId, PortalId, RoomId, exact_sphere_union,
    sphere_merge,
};
use crate::transform::{DynamicPoseSlot, MatrixMode};

/// Horizontal-portal height tolerance from `Portal_Read` (`g_po64b5b8 = 0.1`).
const PORTAL_LEVEL_EPS: f64 = f64::from_bits(0x3fb9_9999_9999_999a);

/// Retail `NameHash` valid-name predicate (`clusters.cpp:161-165, 1266`):
/// ignores `""`, space-only strings, and `"nil"`.
fn is_valid_name(name: &str) -> bool {
    !name.is_empty() && name != "nil" && !name.bytes().all(|b| b == b' ')
}

/// Default `way*` road width when `ints3.values` is empty (`g_ch64c450 = 10.0`).
const DEFAULT_WAY_WIDTH: f32 = 10.0;

/// Typed errors returned while loading or assembling scene clusters.
#[derive(Debug)]
pub enum SceneError {
    B3d(B3dError),
    SceneRes(SceneResError),
    Ovl(OvlError),
}

impl fmt::Display for SceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::B3d(e) => write!(f, "scene .b3d load error: {e}"),
            Self::SceneRes(e) => write!(f, "scene .res load error: {e}"),
            Self::Ovl(e) => write!(f, "scene .ovl load error: {e}"),
        }
    }
}

impl std::error::Error for SceneError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::B3d(e) => Some(e),
            Self::SceneRes(e) => Some(e),
            Self::Ovl(e) => Some(e),
        }
    }
}

impl From<B3dError> for SceneError {
    fn from(e: B3dError) -> Self {
        Self::B3d(e)
    }
}

impl From<SceneResError> for SceneError {
    fn from(e: SceneResError) -> Self {
        Self::SceneRes(e)
    }
}

impl From<OvlError> for SceneError {
    fn from(e: OvlError) -> Self {
        Self::Ovl(e)
    }
}

/// Polygon with derived plane, centroid, and bounding radius (`Polygon_Read`).
#[derive(Debug, Clone, PartialEq)]
pub struct ScenePolygon {
    pub points: Vec<Vec3>,
    pub plane: Plane,
    pub center: Vec3,
    pub radius: f64,
}

impl ScenePolygon {
    /// Builds a [`ScenePolygon`] matching `Polygon_Read` (`src/engine/framework.cpp:4855`).
    #[must_use]
    pub fn from_points(points: Vec<Vec3>) -> Self {
        let plane = if points.len() >= 3 {
            Plane::from_points(points[0], points[1], points[2])
        } else {
            Plane::new(Vec3::new(0.0, -1.0, 0.0), 0.0)
        };
        let mut center = Vec3::ZERO;
        if !points.is_empty() {
            for &p in &points {
                center += p;
            }
            let k = points.len() as f64;
            center = Vec3::new(
                (f64::from(center.x) / k) as f32,
                (f64::from(center.y) / k) as f32,
                (f64::from(center.z) / k) as f32,
            );
        }
        let mut radius = 0.0_f64;
        for &v in &points {
            let d = Vec3::new(center.x - v.x, center.y - v.y, center.z - v.z);
            let len = d.length();
            if len > radius {
                radius = len;
            }
        }
        Self {
            points,
            plane,
            center,
            radius,
        }
    }
}

/// Collision/trigger/volume shape using `openkor-math` types (`SceShape`, kinds `0..=7`).
#[derive(Debug, Clone, PartialEq)]
pub enum SceneShape {
    Point,
    SphereInside {
        center: Vec3,
        radius: f32,
    },
    SphereOutside {
        center: Vec3,
        radius: f32,
    },
    CylinderInside {
        origin: Vec3,
        axis: Vec3,
        radius: f32,
        half_length: f32,
    },
    CylinderOutside {
        origin: Vec3,
        axis: Vec3,
        radius: f32,
        half_length: f32,
    },
    Plane(Plane),
    Polygons(Vec<ScenePolygon>),
    WallChain(Vec<Vec3>),
}

impl SceneShape {
    #[must_use]
    pub fn from_b3d(raw: &B3dShape) -> Self {
        match raw {
            B3dShape::Point => Self::Point,
            B3dShape::SphereInside(a) => Self::SphereInside {
                center: Vec3::new(a[0], a[1], a[2]),
                radius: a[3],
            },
            B3dShape::SphereOutside(a) => Self::SphereOutside {
                center: Vec3::new(a[0], a[1], a[2]),
                radius: a[3],
            },
            B3dShape::CylinderInside {
                origin,
                axis,
                radius,
                half_length,
            } => Self::CylinderInside {
                origin: Vec3::new(origin[0], origin[1], origin[2]),
                axis: Vec3::new(axis[0], axis[1], axis[2]),
                radius: *radius,
                half_length: *half_length,
            },
            B3dShape::CylinderOutside {
                origin,
                axis,
                radius,
                half_length,
            } => Self::CylinderOutside {
                origin: Vec3::new(origin[0], origin[1], origin[2]),
                axis: Vec3::new(axis[0], axis[1], axis[2]),
                radius: *radius,
                half_length: *half_length,
            },
            B3dShape::Plane(a) => Self::Plane(Plane::new(Vec3::new(a[0], a[1], a[2]), a[3])),
            B3dShape::Polygons(polys) => Self::Polygons(
                polys
                    .iter()
                    .map(|pts| {
                        ScenePolygon::from_points(
                            pts.iter().map(|p| Vec3::new(p[0], p[1], p[2])).collect(),
                        )
                    })
                    .collect(),
            ),
            B3dShape::WallChain(pts) => {
                Self::WallChain(pts.iter().map(|p| Vec3::new(p[0], p[1], p[2])).collect())
            }
        }
    }

    #[must_use]
    pub const fn kind_code(&self) -> u32 {
        match self {
            Self::Point => 0,
            Self::SphereInside { .. } => 1,
            Self::SphereOutside { .. } => 2,
            Self::CylinderInside { .. } => 3,
            Self::CylinderOutside { .. } => 4,
            Self::Plane(_) => 5,
            Self::Polygons(_) => 6,
            Self::WallChain(_) => 7,
        }
    }
}

/// Derived portal quad and front normal matching `Portal_Read` (`src/engine/scene.cpp:3010-3036`).
#[derive(Debug, Clone, PartialEq)]
pub struct PortalGeometry {
    pub normal: Vec3,
    /// `[corner_a, corner1, corner_b, corner3]`, matching `CluDoorNode::corners`.
    pub corners: [Vec3; 4],
    pub mirror: bool,
    pub target_room: Option<String>,
    pub target_obj: String,
    pub resolved_target: Option<NodeId>,
}

impl PortalGeometry {
    #[must_use]
    pub fn from_corners(
        a: Vec3,
        b: Vec3,
        mirror: bool,
        target_room: Option<String>,
        target_obj: String,
    ) -> Self {
        let (c1, c3, n) = if (f64::from(a.z) - f64::from(b.z)).abs() < PORTAL_LEVEL_EPS {
            let t0 = 0.0_f64;
            let t1 = f64::from(b.y) - f64::from(a.y);
            let t2 = 0.0_f64;
            let t3 = (f64::from(a.x) - f64::from(b.x)) as f32;
            let t4 = f64::from(a.z) - f64::from(b.z);
            let n = Vec3::new(
                (t2 * 0.0 - t1 * t4) as f32,
                (t4 * t0 - t2 * f64::from(t3)) as f32,
                (t1 * f64::from(t3)) as f32,
            );
            (
                Vec3::new(b.x, a.y, b.z),
                Vec3::new(a.x, b.y, b.z),
                n.normalized(),
            )
        } else {
            let u2 = f64::from(b.z) - f64::from(a.z);
            let u3 = (f64::from(a.x) - f64::from(b.x)) as f32;
            let u4 = (f64::from(a.y) - f64::from(b.y)) as f32;
            let n = Vec3::new(
                (u2 * f64::from(u4)) as f32,
                (-u2 * f64::from(u3)) as f32,
                0.0,
            );
            (
                Vec3::new(b.x, b.y, a.z),
                Vec3::new(a.x, a.y, b.z),
                n.normalized(),
            )
        };
        Self {
            normal: n,
            corners: [a, c1, b, c3],
            mirror,
            target_room,
            target_obj,
            resolved_target: None,
        }
    }
}

/// Road-control polyline extracted from `"way*"` kind-20 triggers (`Ch_AddWay`).
#[derive(Debug, Clone, PartialEq)]
pub struct WayPath {
    pub name: String,
    pub points: Vec<Vec3>,
    pub a: i32,
    pub b: i32,
    pub width: f32,
}

/// Cluster material entry combining `.b3d` name with optional `.res` `MaterialSpec`.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneMaterial {
    pub name: String,
    pub spec: MaterialSpec,
}

/// Room overlay descriptor built from an `.ovl` `ROOM` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SceneRoomDesc {
    pub room_name: String,
    pub room_node: Option<NodeId>,
    pub cluster_name: Option<String>,
    pub backdrop_image: Option<String>,
    pub palette_mask: u32,
}

/// Loaded cluster (`.b3d` + optional `.res` + optional `.ovl`).
#[derive(Debug, Clone, PartialEq)]
pub struct SceneCluster {
    pub id: ClusterId,
    pub name: String,
    pub alive: bool,
    pub refcount: u32,
    pub ram_loaded: bool,
    pub gpu_ready: bool,
    pub materials: Vec<SceneMaterial>,
    /// Retail `pad156[0..6]` road-material slots (`mat_road`, `mat_road0`..`mat_road4`).
    pub road_materials: [Option<MaterialId>; 6],
    pub groups: Vec<B3dClusterGroup>,
    pub root_nodes: Vec<NodeId>,
    pub(crate) node_ids: Vec<NodeId>,
    pub room_descs: Vec<SceneRoomDesc>,
    /// Approximate RAM budget bytes per `.ovl` `CLUSTER`/`OVERLAY` name (`CluOverlayItem::totalSize`).
    pub overlay_sizes: BTreeMap<String, u32>,
}

/// One node in a [`SceneGraph`].
#[derive(Debug, Clone, PartialEq)]
pub struct SceneNode {
    pub id: NodeId,
    pub cluster: ClusterId,
    pub alive: bool,
    pub name: String,
    pub raw_kind: u32,
    pub parent: Option<NodeId>,
    /// Bit 0 (`1`): hidden (`flags40 & 1`); bit 1 (`2`): cross-cluster portal flag;
    /// bit 2 (`4`): pending delete (`Sce_VisitChain`); bit 3 (`8`): probe-walk skip.
    pub flags: u32,
    pub sphere: BoundingSphere,
    /// Multi-slot child lists matching `CluNode::slots[0..slotCount]`.
    pub slots: Vec<Vec<NodeId>>,
    pub kind: SceneNodeKind,
}

impl SceneNode {
    #[must_use]
    pub const fn is_hidden(&self) -> bool {
        (self.flags & 1) != 0
    }
}

/// Domain-typed scene node payload inside [`SceneNode`].
#[derive(Debug, Clone, PartialEq)]
pub enum SceneNodeKind {
    PlaneOrder {
        plane: Plane,
    },
    SortedGroup,
    TransformGroup {
        world_ref: String,
        hit_ref: String,
        world_node: Option<NodeId>,
        hit_node: Option<NodeId>,
        hit_tag: u32,
    },
    NamedGroup {
        target_ref: String,
        target_node: Option<NodeId>,
    },
    VertexGroup2 {
        world_ref: String,
        hit_ref: String,
        world_node: Option<NodeId>,
        hit_node: Option<NodeId>,
        hit_tag: u32,
        vertex_kind: u8,
        extra_uv_count: u8,
        vertices: Vec<B3dVertexKey>,
    },
    VertexGroup1 {
        hit_ref: String,
        hit_node: Option<NodeId>,
        vertex_kind: u8,
        extra_uv_count: u8,
        vertices: Vec<B3dVertexKey>,
    },
    Mesh {
        mesh_kind: u16,
        mat_idx: i32,
        faces: B3dMeshFaces,
    },
    VolumeSplit {
        shape: SceneShape,
    },
    Trigger {
        shape: SceneShape,
        info: B3dInts3,
    },
    Instance {
        transform_ref: String,
        target_ref: String,
        transform_node: Option<NodeId>,
        target_node: Option<NodeId>,
        owner_tag: Option<u32>,
        /// Optional per-instance switch slot override applied during spatial hit tests
        /// (`Car_546ad0`, `src/truck/vehicle.cpp:773-786`, e.g., `hit_%s/CollisionKey`).
        hit_switch: Option<(NodeId, i32)>,
        /// Optional per-instance switch overrides applied to shared prototypes
        /// (`Hel_RotorFrames`, `AnmObj0004` `BenzoKey`/`Benzo0..2Key`, `AnmObj0003` `RadarKey`).
        switch_overrides: Vec<(NodeId, i32)>,
        split_piece: bool,
        split_sibling: Option<NodeId>,
        clip_plane: Option<Plane>,
    },
    Room {
        ways: Vec<WayPath>,
        env_params: Option<[f64; 4]>,
        env_mat_table: Vec<i32>,
    },
    Switch {
        active_slot: i32,
        refer_target: Option<String>,
        refer_node: Option<NodeId>,
    },
    Matrix {
        pose: DynamicPoseSlot,
        mode: MatrixMode,
    },
    SoundSource {
        pitch_bits: i32,
        sound_kind: i32,
        i56: i32,
        sound_name: String,
        pos: Vec3,
        axis: Vec3,
        angle_lo: f32,
        angle_hi: f32,
        dist_lo: f32,
        dist_hi: f32,
        volume: f32,
    },
    MidGroup {
        midpoint: Vec3,
        half_len: f32,
    },
    Billboard {
        mode: u8,
        align: i32,
        pos: Vec3,
        image_idx: i32,
    },
    FlatFaceChain {
        pos: Vec3,
        faces: Vec<B3dFlatFace>,
    },
    Lod {
        mode: u8,
        fade: bool,
        center: Vec3,
        radius: f32,
        dists: Vec<f32>,
    },
    Portal(PortalGeometry),
    SpriteLod {
        pos4: [f32; 4],
        mode: u8,
        align: i32,
        draw_pos: Vec3,
        levels: Vec<(f32, i32)>,
    },
    Light {
        i136: i32,
        /// Retail `SceLightNode::i140`: `false` = scoped draw-pass light (`Sce_5f3920`/`Sce_5f3a10`),
        /// `true` = global light-pass light (`Sce_5f39a0`, used by `"ThrowLamp"` faders).
        global_pass: bool,
        light_kind: B3dLightKind,
        pos: Vec3,
        dir: Vec3,
        /// Retail `SceLightNode::color84`: `[atten_const, atten_lin, atten_quad, alpha/opacity]`.
        color: [f32; 4],
        cone_inner: f32,
        cone_outer: f32,
        /// Retail `SceLightNode::f108[0..3]`: RGB light color/intensity.
        extra: [f32; 3],
        legacy_lamp: bool,
    },
    PointCloud {
        points: Vec<(Vec3, i32)>,
    },
    EnvFog {
        d56: f64,
        d64: f64,
        d72: f64,
        d80: f64,
        d88: f64,
        i96: i32,
    },
    Callback {
        event_fn: Option<String>,
        target_ref: Option<String>,
        target_node: Option<NodeId>,
        test_fn: String,
        info: B3dInts3,
    },
}

/// Deterministic, arena-owned headless scene graph for one or more clusters.
#[derive(Debug, Default, Clone)]
pub struct SceneGraph {
    pub(crate) clusters: Vec<SceneCluster>,
    pub(crate) nodes: Vec<SceneNode>,
    /// Conservative visual-only bounding spheres (parallel to `nodes`), built from uncorrupted
    /// on-disk spheres and exact sphere unions so frustum culling never drops oversized children
    /// while preserving `SceneNode::sphere` bit-for-bit for physics/Oracle broadphase parity.
    pub(crate) visual_spheres: Vec<BoundingSphere>,
    /// Per-node light-presence flag (parallel to `nodes`): `true` when this node is a `Light`
    /// or has any `Light` reachable through child slots or `Instance -> target_node` links.
    pub(crate) has_light_in_subtree: Vec<bool>,
    /// Global object name registry (`NameHash`: first live match wins; ignores `""`,
    /// space-only strings, and `"nil"`). Keeps duplicate entries in insertion order
    /// so unmounting a cluster restores visibility of surviving identically named nodes.
    pub(crate) names: BTreeMap<String, Vec<NodeId>>,
    pub(crate) rooms: Vec<NodeId>,
    pub(crate) portals: Vec<NodeId>,
    /// Dedicated slot recycling pool exclusively for internal unnamed `split_piece == true` nodes.
    pub(crate) free_split_nodes: Vec<u32>,
    /// Dynamic `Matrix` nodes whose `pose.curr` changed during the active simulation tick.
    pub(crate) dirty_pose_nodes: Vec<NodeId>,
    /// True once [`Self::begin_sim_tick`] has activated tick-boundary `DynamicPoseSlot` tracking.
    pub(crate) pose_tick_active: bool,
}

impl SceneGraph {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn clusters(&self) -> &[SceneCluster] {
        &self.clusters
    }

    #[must_use]
    pub fn cluster(&self, id: ClusterId) -> Option<&SceneCluster> {
        self.clusters.get(id.0 as usize).filter(|c| c.alive)
    }

    /// Iterates over all live mounted clusters in deterministic `ClusterId` ascending order.
    pub fn clusters_iter(&self) -> impl Iterator<Item = &SceneCluster> {
        self.clusters.iter().filter(|cl| cl.alive)
    }

    /// Updates `spec.reflect` (`f104`) and sets retail reflection flag `0x2000`
    /// (`Copter_OnModuleLoad`, `helicopter.cpp:4218-4225`) on every live cluster material matching
    /// `name` (case-insensitive ASCII prefix), returning `(cluster, mat_idx, old_reflect, old_flags)`
    /// for unconditional restoration after a render pass.
    pub fn set_material_reflect_by_name(
        &mut self,
        name: &str,
        reflect: f32,
    ) -> Vec<(ClusterId, usize, f32, u32)> {
        let mut saved = Vec::new();
        for cl in &mut self.clusters {
            if !cl.alive {
                continue;
            }
            for (idx, mat) in cl.materials.iter_mut().enumerate() {
                let matches = mat
                    .name
                    .as_bytes()
                    .get(..name.len())
                    .is_some_and(|p| p.eq_ignore_ascii_case(name.as_bytes()));
                if matches {
                    saved.push((cl.id, idx, mat.spec.reflect, mat.spec.flags));
                    mat.spec.flags |= 0x2000;
                    mat.spec.reflect = reflect;
                }
            }
        }
        saved
    }

    /// Restores `spec.reflect` and `spec.flags` previously captured by
    /// [`Self::set_material_reflect_by_name`].
    pub fn restore_material_reflect(&mut self, saved: &[(ClusterId, usize, f32, u32)]) {
        for &(cid, idx, prev_refl, prev_flags) in saved {
            if let Some(cl) = self.cluster_mut(cid)
                && let Some(mat) = cl.materials.get_mut(idx)
            {
                mat.spec.reflect = prev_refl;
                mat.spec.flags = prev_flags;
            }
        }
    }

    /// Forces palette index `4` (`root_palette_grey`) on every mounted cluster's recorded
    /// `road_materials[0..6]` (`Weather_ApplyDaylightPresenter`, `weather.cpp:1146-1148`),
    /// returning `(cluster_id, mat_idx, prev_color)` records for unconditional restoration.
    pub fn apply_road_material_color4(&mut self) -> Vec<(ClusterId, usize, i32)> {
        let mut saved = Vec::new();
        for cl in &mut self.clusters {
            if !cl.alive {
                continue;
            }
            for mat_id in cl.road_materials.into_iter().flatten() {
                let idx = mat_id.0 as usize;
                if let Some(mat) = cl.materials.get_mut(idx)
                    && mat.spec.color != 4
                {
                    saved.push((cl.id, idx, mat.spec.color));
                    mat.spec.color = 4;
                }
            }
        }
        saved
    }

    /// Restores `spec.color` previously captured by [`Self::apply_road_material_color4`].
    pub fn restore_material_colors(&mut self, saved: &[(ClusterId, usize, i32)]) {
        for &(cid, idx, prev_color) in saved {
            if let Some(cl) = self.cluster_mut(cid)
                && let Some(mat) = cl.materials.get_mut(idx)
            {
                mat.spec.color = prev_color;
            }
        }
    }

    /// Records a road material index into `SceneCluster::road_materials[slot]` (used by tests and
    /// synthetic scene builders mirroring `mat_road*` `.res` mounting).
    pub fn set_cluster_road_material(
        &mut self,
        id: ClusterId,
        slot: usize,
        mat_id: Option<MaterialId>,
    ) -> bool {
        if slot >= 6 {
            return false;
        }
        if let Some(cl) = self.cluster_mut(id) {
            cl.road_materials[slot] = mat_id;
            true
        } else {
            false
        }
    }

    /// Appends a material definition to an alive cluster (used by synthetic scene builders/tests).
    pub fn push_cluster_material(&mut self, id: ClusterId, mat: SceneMaterial) -> bool {
        if let Some(cl) = self.cluster_mut(id) {
            cl.materials.push(mat);
            true
        } else {
            false
        }
    }

    /// Returns the `.ovl` `backdrop_image` override configured for `room_node`, if any.
    #[must_use]
    pub fn room_backdrop_image(&self, room_node: NodeId) -> Option<&str> {
        let cid = self.node(room_node)?.cluster;
        let cl = self.cluster(cid)?;
        cl.room_descs
            .iter()
            .find(|d| d.room_node == Some(room_node))
            .and_then(|d| d.backdrop_image.as_deref())
    }

    pub(crate) fn cluster_mut(&mut self, id: ClusterId) -> Option<&mut SceneCluster> {
        self.clusters.get_mut(id.0 as usize).filter(|c| c.alive)
    }

    #[must_use]
    pub fn nodes(&self) -> &[SceneNode] {
        &self.nodes
    }

    #[must_use]
    pub fn node(&self, id: NodeId) -> Option<&SceneNode> {
        self.nodes.get(id.0 as usize).filter(|n| n.alive)
    }

    pub fn node_mut(&mut self, id: NodeId) -> Option<&mut SceneNode> {
        self.nodes.get_mut(id.0 as usize).filter(|n| n.alive)
    }

    #[must_use]
    pub fn rooms(&self) -> &[NodeId] {
        &self.rooms
    }

    #[must_use]
    pub fn portals(&self) -> &[NodeId] {
        &self.portals
    }

    /// Dense index lookup into [`Self::rooms`] (valid until `unmount_cluster` or `destroy_dynamic_node`).
    #[must_use]
    pub fn room_node(&self, id: RoomId) -> Option<NodeId> {
        self.rooms.get(id.0 as usize).copied()
    }

    /// Dense index lookup into [`Self::portals`] (valid until `unmount_cluster` or `destroy_dynamic_node`).
    #[must_use]
    pub fn portal_node(&self, id: PortalId) -> Option<NodeId> {
        self.portals.get(id.0 as usize).copied()
    }

    /// Global deterministic name lookup (`Objects_Find` / `Scene_FindObject(NULL, name)`).
    #[must_use]
    pub fn find_by_name(&self, name: &str) -> Option<NodeId> {
        self.names
            .get(name)?
            .iter()
            .copied()
            .find(|&id| self.node(id).is_some())
    }

    /// Subtree deterministic DFS lookup (`Scene_FindObject(parent, name)` / `Clu_VisitNode`).
    #[must_use]
    pub fn find_in_subtree(&self, root: NodeId, name: &str) -> Option<NodeId> {
        self.find_in_subtree_rec(root, name, 0)
    }

    fn find_in_subtree_rec(&self, id: NodeId, name: &str, depth: usize) -> Option<NodeId> {
        if depth > 64 {
            return None;
        }
        let node = self.node(id)?;
        if node.name == name {
            return Some(id);
        }
        for slot in &node.slots {
            for &child in slot {
                if let Some(found) = self.find_in_subtree_rec(child, name, depth + 1) {
                    return Some(found);
                }
            }
        }
        None
    }

    /// Looks up the precomputed `.ovl` overlay/cluster budget size (`CluOverlayItem::totalSize`)
    /// across all live mounted clusters.
    #[must_use]
    pub fn overlay_size(&self, name: &str) -> Option<u32> {
        let lower = name.to_ascii_lowercase();
        for cl in &self.clusters {
            if cl.alive
                && let Some(&sz) = cl.overlay_sizes.get(&lower)
            {
                return Some(sz);
            }
        }
        None
    }

    /// Walks up `parent` pointers to find the root node of `id` (`Node_Root`).
    #[must_use]
    pub fn node_root(&self, mut id: NodeId) -> NodeId {
        for _ in 0..256 {
            match self.node(id).and_then(|n| n.parent) {
                Some(p) => id = p,
                None => break,
            }
        }
        id
    }

    /// Adds a programmatically constructed node (for unit tests and dynamic entities).
    pub fn insert_node(&mut self, mut node: SceneNode) -> NodeId {
        let id = NodeId(self.nodes.len() as u32);
        node.id = id;
        node.alive = true;
        let name = node.name.clone();
        let cluster = node.cluster;
        let is_room = matches!(node.kind, SceneNodeKind::Room { .. });
        let is_portal = matches!(node.kind, SceneNodeKind::Portal(_));
        let mut has_light = matches!(node.kind, SceneNodeKind::Light { .. });
        if !has_light
            && let SceneNodeKind::Instance {
                target_node: Some(target),
                ..
            } = node.kind
        {
            has_light = self
                .has_light_in_subtree
                .get(target.0 as usize)
                .copied()
                .unwrap_or(false);
        }
        if !has_light {
            has_light = node.slots.iter().flatten().any(|&cid| {
                self.has_light_in_subtree
                    .get(cid.0 as usize)
                    .copied()
                    .unwrap_or(false)
            });
        }
        let initial_parent = node.parent;
        self.nodes.push(node);
        self.visual_spheres.push(self.nodes[id.0 as usize].sphere);
        self.has_light_in_subtree.push(has_light);
        if has_light && let Some(p) = initial_parent {
            self.mark_ancestors_have_light(p);
        }
        if let Some(cl) = self.clusters.get_mut(cluster.0 as usize) {
            cl.node_ids.push(id);
        }
        self.register_name(&name, id);
        if is_room {
            self.rooms.push(id);
        }
        if is_portal {
            self.portals.push(id);
        }
        id
    }

    /// Ensures a placeholder cluster exists (useful for synthetic test graphs).
    pub fn add_empty_cluster(&mut self, name: impl Into<String>) -> ClusterId {
        let id = ClusterId(self.clusters.len() as u32);
        self.clusters.push(SceneCluster {
            id,
            name: name.into(),
            alive: true,
            refcount: 1,
            ram_loaded: true,
            gpu_ready: false,
            materials: Vec::new(),
            road_materials: [None; 6],
            groups: Vec::new(),
            root_nodes: Vec::new(),
            node_ids: Vec::new(),
            room_descs: Vec::new(),
            overlay_sizes: BTreeMap::new(),
        });
        id
    }

    /// Loads a cluster from raw `.b3d` (plus optional `.res` and `.ovl`) byte slices.
    pub fn load_cluster_bytes(
        &mut self,
        cluster_name: impl Into<String>,
        b3d_bytes: &[u8],
        res_bytes: Option<&[u8]>,
        ovl_bytes: Option<&[u8]>,
    ) -> Result<ClusterId, SceneError> {
        let b3d = parse_b3d(b3d_bytes)?;
        let res = res_bytes.map(parse_scene_res).transpose()?;
        let ovl = ovl_bytes.map(parse_ovl).transpose()?;
        Ok(self.assemble_cluster_inner(
            cluster_name.into(),
            &b3d,
            res.as_ref(),
            res_bytes,
            ovl.as_ref(),
        ))
    }

    /// Loads a cluster through [`Vfs`].
    pub fn load_cluster_from_vfs(
        &mut self,
        vfs: &dyn Vfs,
        cluster_name: impl Into<String>,
        b3d_path: &str,
        res_path: Option<&str>,
        ovl_path: Option<&str>,
    ) -> Result<ClusterId, SceneError> {
        let b3d = load_b3d(vfs, b3d_path)?;
        let res_raw = res_path
            .map(|p| vfs.read(p).map_err(SceneResError::Vfs))
            .transpose()?;
        let res = res_raw.as_deref().map(parse_scene_res).transpose()?;
        let ovl = ovl_path.map(|p| load_ovl(vfs, p)).transpose()?;
        Ok(self.assemble_cluster_inner(
            cluster_name.into(),
            &b3d,
            res.as_ref(),
            res_raw.as_deref(),
            ovl.as_ref(),
        ))
    }

    /// Assembles a parsed [`B3dFile`] (plus optional [`SceneResFile`] & [`OvlFile`])
    /// into this [`SceneGraph`], resolving links and computing child bounds.
    pub fn assemble_cluster(
        &mut self,
        cluster_name: String,
        b3d: &B3dFile,
        res: Option<&SceneResFile>,
        ovl: Option<&OvlFile>,
    ) -> ClusterId {
        self.assemble_cluster_inner(cluster_name, b3d, res, None, ovl)
    }

    fn assemble_cluster_inner(
        &mut self,
        cluster_name: String,
        b3d: &B3dFile,
        res: Option<&SceneResFile>,
        res_bytes: Option<&[u8]>,
        ovl: Option<&OvlFile>,
    ) -> ClusterId {
        let cluster_id = ClusterId(self.clusters.len() as u32);

        // Assemble materials and `mat_road*` slots matching `Image_ReadResources`.
        let mut materials: Vec<SceneMaterial> = b3d
            .materials
            .iter()
            .map(|name| SceneMaterial {
                name: name.clone(),
                spec: MaterialSpec::default(),
            })
            .collect();
        let mut road_materials = [None; 6];

        if let Some(res_file) = res {
            for res_mat in &res_file.materials {
                for (j, mat) in materials.iter_mut().enumerate() {
                    if mat.name == res_mat.name {
                        mat.spec = res_mat.spec.clone();
                        if let Some(slot) = road_material_slot(&mat.name) {
                            road_materials[slot] = Some(MaterialId(j as u32));
                        }
                    }
                }
            }
        }

        let first_node_idx = self.nodes.len();
        let mut root_nodes = Vec::with_capacity(b3d.nodes.len());
        for raw_root in &b3d.nodes {
            if let Some(nid) = self.ingest_node(cluster_id, None, None, raw_root) {
                root_nodes.push(nid);
            }
        }
        let node_ids: Vec<NodeId> = (first_node_idx..self.nodes.len())
            .map(|i| NodeId(i as u32))
            .collect();

        let mut room_descs = Vec::new();
        let mut overlay_sizes = BTreeMap::new();
        if let Some(ovl_file) = ovl {
            let pal_names: Vec<&str> = res
                .map(|r| r.palette_files.iter().map(|p| p.name.as_str()).collect())
                .unwrap_or_default();
            for room in &ovl_file.rooms {
                let mut mask = 0u32;
                for pal in &room.palettes {
                    if let Some(idx) = pal_names.iter().position(|&p| p == pal.as_str())
                        && idx < 32
                    {
                        mask |= 1u32 << idx;
                    }
                }
                room_descs.push(SceneRoomDesc {
                    room_name: room.name.clone(),
                    room_node: self.find_by_name(&room.name),
                    cluster_name: room.cluster.clone(),
                    backdrop_image: room.backdrop_image.clone(),
                    palette_mask: mask,
                });
            }
            overlay_sizes = compute_overlay_sizes(ovl_file, res, res_bytes);
        }

        self.clusters.push(SceneCluster {
            id: cluster_id,
            name: cluster_name,
            alive: true,
            refcount: 1,
            ram_loaded: true,
            gpu_ready: false,
            materials,
            road_materials,
            groups: b3d.groups.clone(),
            root_nodes: root_nodes.clone(),
            node_ids,
            room_descs,
            overlay_sizes,
        });

        self.resolve_links();
        cluster_id
    }

    /// Resolves all cross-node and cross-cluster references (`transform_ref`,
    /// `hit_ref`, `target_ref`, `portal` targets, `refer_*` switches, callbacks).
    /// Safe to invoke again after additional clusters are loaded or unmounted.
    pub fn resolve_links(&mut self) {
        let mut cluster_nodes: BTreeMap<(String, String), NodeId> = BTreeMap::new();
        for node in &self.nodes {
            if !node.alive {
                continue;
            }
            if is_valid_name(&node.name)
                && let Some(cl) = self.clusters.get(node.cluster.0 as usize)
                && cl.alive
            {
                cluster_nodes
                    .entry((cl.name.to_ascii_lowercase(), node.name.clone()))
                    .or_insert(node.id);
            }
        }

        let mut live_names: BTreeMap<String, NodeId> = BTreeMap::new();
        for (name, ids) in &self.names {
            if let Some(&first_live) = ids
                .iter()
                .find(|&&nid| self.nodes.get(nid.0 as usize).is_some_and(|n| n.alive))
            {
                live_names.insert(name.clone(), first_live);
            }
        }
        let lookup_global = |name: &str| -> Option<NodeId> {
            if !is_valid_name(name) {
                return None;
            }
            live_names.get(name).copied()
        };

        for node in &mut self.nodes {
            if !node.alive {
                continue;
            }
            let id = node.id;
            match &mut node.kind {
                SceneNodeKind::TransformGroup {
                    world_ref,
                    hit_ref,
                    world_node,
                    hit_node,
                    ..
                }
                | SceneNodeKind::VertexGroup2 {
                    world_ref,
                    hit_ref,
                    world_node,
                    hit_node,
                    ..
                } => {
                    if !world_ref.is_empty() {
                        *world_node = lookup_global(world_ref);
                    }
                    if !hit_ref.is_empty() {
                        *hit_node = lookup_global(hit_ref);
                    }
                }
                SceneNodeKind::NamedGroup {
                    target_ref,
                    target_node,
                } => {
                    if !target_ref.is_empty() {
                        *target_node = lookup_global(target_ref);
                    }
                }
                SceneNodeKind::VertexGroup1 {
                    hit_ref, hit_node, ..
                } => {
                    if !hit_ref.is_empty() {
                        *hit_node = lookup_global(hit_ref);
                    }
                }
                SceneNodeKind::Instance {
                    transform_ref,
                    target_ref,
                    transform_node,
                    target_node,
                    split_piece,
                    ..
                } => {
                    if !*split_piece {
                        if !transform_ref.is_empty() {
                            *transform_node = lookup_global(transform_ref);
                        }
                        if !target_ref.is_empty() {
                            *target_node = lookup_global(target_ref);
                        }
                    }
                }
                SceneNodeKind::Switch {
                    refer_target: Some(t),
                    refer_node,
                    ..
                } => {
                    *refer_node = lookup_global(t);
                }
                SceneNodeKind::Portal(p) => {
                    let resolved = match &p.target_room {
                        Some(cluster_name) => cluster_nodes
                            .get(&(cluster_name.to_ascii_lowercase(), p.target_obj.clone()))
                            .copied(),
                        None => lookup_global(&p.target_obj),
                    };
                    p.resolved_target = resolved.filter(|&r| r != id);
                }
                SceneNodeKind::Callback {
                    target_ref: Some(t),
                    target_node,
                    ..
                } => {
                    *target_node = lookup_global(t);
                }
                _ => {}
            }
        }

        for cl in &mut self.clusters {
            if !cl.alive {
                continue;
            }
            for desc in &mut cl.room_descs {
                desc.room_node = live_names.get(&desc.room_name).copied();
            }
        }
        self.recompute_has_light_in_subtree();
    }

    /// Returns `true` if `id` is a `Light` node or has a reachable `Light` in its subtree
    /// (including across resolved `Instance -> target_node` links).
    #[inline]
    #[must_use]
    pub fn node_has_light_in_subtree(&self, id: NodeId) -> bool {
        self.has_light_in_subtree
            .get(id.0 as usize)
            .copied()
            .unwrap_or(false)
    }

    /// Propagates `has_light_in_subtree = true` up the parent chain starting at `id`.
    pub(crate) fn mark_ancestors_have_light(&mut self, mut id: NodeId) {
        for _ in 0..128 {
            let idx = id.0 as usize;
            if idx >= self.has_light_in_subtree.len() || self.has_light_in_subtree[idx] {
                break;
            }
            self.has_light_in_subtree[idx] = true;
            match self.nodes.get(idx).and_then(|n| n.parent) {
                Some(p) => id = p,
                None => break,
            }
        }
    }

    /// Recomputes `has_light_in_subtree` across all live nodes to a fixed point, propagating
    /// through child slots and multi-hop `Instance -> target_node` chains.
    pub fn recompute_has_light_in_subtree(&mut self) {
        let len = self.nodes.len();
        self.has_light_in_subtree.resize(len, false);
        for (i, node) in self.nodes.iter().enumerate() {
            self.has_light_in_subtree[i] =
                node.alive && matches!(node.kind, SceneNodeKind::Light { .. });
        }
        for _ in 0..64 {
            let mut changed = false;
            for (i, node) in self.nodes.iter().enumerate() {
                if !node.alive || self.has_light_in_subtree[i] {
                    continue;
                }
                let mut found = false;
                if let SceneNodeKind::Instance {
                    target_node: Some(target),
                    ..
                } = node.kind
                    && self
                        .has_light_in_subtree
                        .get(target.0 as usize)
                        .copied()
                        .unwrap_or(false)
                {
                    found = true;
                }
                if !found {
                    'slots: for slot in &node.slots {
                        for &cid in slot {
                            if self
                                .has_light_in_subtree
                                .get(cid.0 as usize)
                                .copied()
                                .unwrap_or(false)
                            {
                                found = true;
                                break 'slots;
                            }
                        }
                    }
                }
                if found {
                    self.has_light_in_subtree[i] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// Returns the conservative visual bounding sphere for frustum culling, preserving
    /// on-disk and exact-union bounds independently of `compute_child_bounds` (`Sphere_Merge`).
    #[must_use]
    pub fn node_visual_sphere(&self, id: NodeId) -> BoundingSphere {
        if let Some(&s) = self.visual_spheres.get(id.0 as usize)
            && s.radius > 0.0
        {
            return s;
        }
        self.node(id)
            .map_or(BoundingSphere::default(), |n| n.sphere)
    }

    /// Recomputes conservative visual bounding spheres bottom-up using exact sphere union
    /// (never shrinking spheres when children overlap or coincide), leaving `SceneNode::sphere`
    /// untouched for physics broadphase parity.
    pub fn recompute_visual_bounds(&mut self, id: NodeId) -> BoundingSphere {
        let (slots, own, is_xform) = match self.node(id) {
            Some(n) => (
                n.slots.clone(),
                self.visual_spheres
                    .get(id.0 as usize)
                    .copied()
                    .unwrap_or(n.sphere),
                matches!(
                    n.kind,
                    SceneNodeKind::Instance {
                        transform_node: Some(_),
                        ..
                    } | SceneNodeKind::TransformGroup {
                        world_node: Some(_),
                        ..
                    } | SceneNodeKind::Matrix { .. }
                ),
            ),
            None => return BoundingSphere::default(),
        };
        let mut acc = own;
        if !is_xform {
            for children in &slots {
                for &child_id in children {
                    let child_is_xform = self.node(child_id).is_some_and(|cn| {
                        matches!(
                            cn.kind,
                            SceneNodeKind::Instance {
                                transform_node: Some(_),
                                ..
                            } | SceneNodeKind::TransformGroup {
                                world_node: Some(_),
                                ..
                            } | SceneNodeKind::Matrix { .. }
                        )
                    });
                    let cs = self.recompute_visual_bounds(child_id);
                    if !child_is_xform && cs.radius > 0.0 {
                        acc = exact_sphere_union(acc, cs);
                    }
                }
            }
        }
        if let Some(slot) = self.visual_spheres.get_mut(id.0 as usize) {
            *slot = acc;
        }
        acc
    }

    /// Recomputes merged child bounding spheres bottom-up matching `Sce_ChildBounds`
    /// (`src/engine/scene.cpp:1626-1642`). Preserves the loaded sphere if slot 0 is empty.
    pub fn compute_child_bounds(&mut self, id: NodeId) -> BoundingSphere {
        let slots = match self.node(id) {
            Some(n) => n.slots.clone(),
            None => return BoundingSphere::default(),
        };
        if slots.is_empty() {
            return self.node(id).map(|n| n.sphere).unwrap_or_default();
        }
        let mut sphere = self.node(id).map(|n| n.sphere).unwrap_or_default();
        for (slot_idx, children) in slots.iter().enumerate() {
            for (child_idx, &child_id) in children.iter().enumerate() {
                let child_sphere = self.compute_child_bounds(child_id);
                if slot_idx == 0 && child_idx == 0 {
                    sphere = child_sphere;
                } else {
                    sphere = sphere_merge(sphere, child_sphere);
                }
            }
        }
        if let Some(n) = self.node_mut(id) {
            n.sphere = sphere;
        }
        sphere
    }

    pub(crate) fn register_name(&mut self, name: &str, id: NodeId) {
        if !is_valid_name(name) {
            return;
        }
        let bucket = self.names.entry(name.to_owned()).or_default();
        if !bucket.contains(&id) {
            bucket.push(id);
        }
    }

    fn ingest_node(
        &mut self,
        cluster: ClusterId,
        parent: Option<NodeId>,
        enclosing_room: Option<NodeId>,
        raw: &B3dNode,
    ) -> Option<NodeId> {
        // Retail `Scene_ReadChildren` (`scene.cpp:5592`): `"way*"` triggers of shape kind 7
        // become room `WayPath` controls instead of child scene nodes.
        if let B3dNodeData::Trigger {
            shape: B3dShape::WallChain(pts),
            info,
        } = &raw.data
            && raw.name.starts_with("way")
            && let Some(room_id) = enclosing_room
            && let Some(SceneNodeKind::Room { ways, .. }) =
                self.node_mut(room_id).map(|n| &mut n.kind)
        {
            let width = info
                .values
                .first()
                .map(|&bits| f32::from_bits(bits as u32))
                .unwrap_or(DEFAULT_WAY_WIDTH);
            ways.push(WayPath {
                name: raw.name.clone(),
                points: pts.iter().map(|p| Vec3::new(p[0], p[1], p[2])).collect(),
                a: info.a,
                b: info.b,
                width,
            });
            return None;
        }

        // Retail `Scene_ReadChildren` (`scene.cpp:5603`): drop empty `VertexGroup2` (kind 6/36).
        if matches!(raw.data, B3dNodeData::VertexGroup2 { .. })
            && raw.slots.first().is_none_or(Vec::is_empty)
        {
            return None;
        }

        let mut flags = 0u32;
        let kind = match &raw.data {
            B3dNodeData::PlaneOrder { plane } => SceneNodeKind::PlaneOrder {
                plane: Plane::new(Vec3::new(plane[0], plane[1], plane[2]), plane[3]),
            },
            B3dNodeData::SortedGroup => SceneNodeKind::SortedGroup,
            B3dNodeData::TransformGroup { world_ref, hit_ref } => SceneNodeKind::TransformGroup {
                world_ref: world_ref.clone(),
                hit_ref: hit_ref.clone(),
                world_node: None,
                hit_node: None,
                hit_tag: 0,
            },
            B3dNodeData::NamedGroup { target_ref } => SceneNodeKind::NamedGroup {
                target_ref: target_ref.clone(),
                target_node: None,
            },
            B3dNodeData::VertexGroup2 {
                world_ref,
                hit_ref,
                vertex_kind,
                extra_uv_count,
                vertices,
            } => SceneNodeKind::VertexGroup2 {
                world_ref: world_ref.clone(),
                hit_ref: hit_ref.clone(),
                world_node: None,
                hit_node: None,
                hit_tag: 0,
                vertex_kind: *vertex_kind,
                extra_uv_count: *extra_uv_count,
                vertices: vertices.clone(),
            },
            B3dNodeData::VertexGroup1 {
                hit_ref,
                vertex_kind,
                extra_uv_count,
                vertices,
            } => SceneNodeKind::VertexGroup1 {
                hit_ref: hit_ref.clone(),
                hit_node: None,
                vertex_kind: *vertex_kind,
                extra_uv_count: *extra_uv_count,
                vertices: vertices.clone(),
            },
            B3dNodeData::Mesh {
                mesh_kind,
                mat_idx,
                faces,
            } => SceneNodeKind::Mesh {
                mesh_kind: *mesh_kind,
                mat_idx: *mat_idx,
                faces: faces.clone(),
            },
            B3dNodeData::VolumeSplit { shape } => SceneNodeKind::VolumeSplit {
                shape: SceneShape::from_b3d(shape),
            },
            B3dNodeData::Trigger { shape, info } => SceneNodeKind::Trigger {
                shape: SceneShape::from_b3d(shape),
                info: info.clone(),
            },
            B3dNodeData::Instance {
                transform_ref,
                target_ref,
            } => SceneNodeKind::Instance {
                transform_ref: transform_ref.clone(),
                target_ref: target_ref.clone(),
                transform_node: None,
                target_node: None,
                owner_tag: None,
                hit_switch: None,
                switch_overrides: Vec::new(),
                split_piece: false,
                split_sibling: None,
                clip_plane: None,
            },
            B3dNodeData::Room => SceneNodeKind::Room {
                ways: Vec::new(),
                env_params: None,
                env_mat_table: Vec::new(),
            },
            B3dNodeData::EnvRoom { params, mat_table } => SceneNodeKind::Room {
                ways: Vec::new(),
                env_params: Some(*params),
                env_mat_table: mat_table.clone(),
            },
            B3dNodeData::Switch {
                initial_index,
                refer_target,
            } => SceneNodeKind::Switch {
                active_slot: *initial_index,
                refer_target: refer_target.clone(),
                refer_node: None,
            },
            B3dNodeData::Matrix { mat, mode_flag } => SceneNodeKind::Matrix {
                pose: DynamicPoseSlot::snapped(Mat3x4::from_array(*mat)),
                mode: MatrixMode::from_raw(*mode_flag),
            },
            B3dNodeData::SoundSource {
                pitch_bits,
                sound_kind,
                i56,
                sound_name,
                pos,
                axis,
                angle_lo,
                angle_hi,
                dist_lo,
                dist_hi,
                volume,
            } => SceneNodeKind::SoundSource {
                pitch_bits: *pitch_bits,
                sound_kind: *sound_kind,
                i56: *i56,
                sound_name: sound_name.clone(),
                pos: Vec3::new(pos[0], pos[1], pos[2]),
                axis: Vec3::new(axis[0], axis[1], axis[2]),
                angle_lo: *angle_lo,
                angle_hi: *angle_hi,
                dist_lo: *dist_lo,
                dist_hi: *dist_hi,
                volume: *volume,
            },
            B3dNodeData::MidGroup { v2, v3, .. } => {
                // `Sce_Load5fa360` (`scene.cpp:1645`): midpoint & half-length of v2..v3.
                let a = Vec3::new(v2[0], v2[1], v2[2]);
                let b = Vec3::new(v3[0], v3[1], v3[2]);
                let midpoint = Vec3::new(
                    ((f64::from(b.x) + f64::from(a.x)) * 0.5) as f32,
                    ((f64::from(b.y) + f64::from(a.y)) * 0.5) as f32,
                    ((f64::from(b.z) + f64::from(a.z)) * 0.5) as f32,
                );
                let half_len = ((b - a).length() * 0.5) as f32;
                SceneNodeKind::MidGroup { midpoint, half_len }
            }
            B3dNodeData::Billboard {
                mode,
                align,
                pos,
                image_idx,
            } => SceneNodeKind::Billboard {
                mode: *mode,
                align: *align,
                pos: Vec3::new(pos[0], pos[1], pos[2]),
                image_idx: *image_idx,
            },
            B3dNodeData::FlatFaceChain { pos, faces } => SceneNodeKind::FlatFaceChain {
                pos: Vec3::new(pos[0], pos[1], pos[2]),
                faces: faces.clone(),
            },
            B3dNodeData::Lod {
                mode,
                fade,
                center_radius,
                dists,
            } => SceneNodeKind::Lod {
                mode: *mode,
                fade: *fade,
                center: Vec3::new(center_radius[0], center_radius[1], center_radius[2]),
                radius: center_radius[3],
                dists: dists.clone(),
            },
            B3dNodeData::Portal {
                target_room,
                target_obj,
                mirror,
                corner_a,
                corner_b,
            } => {
                if target_room.is_some() {
                    flags |= 2;
                }
                SceneNodeKind::Portal(PortalGeometry::from_corners(
                    Vec3::new(corner_a[0], corner_a[1], corner_a[2]),
                    Vec3::new(corner_b[0], corner_b[1], corner_b[2]),
                    *mirror,
                    target_room.clone(),
                    target_obj.clone(),
                ))
            }
            B3dNodeData::SpriteLod {
                pos4,
                mode,
                align,
                draw_pos,
                levels,
            } => SceneNodeKind::SpriteLod {
                pos4: *pos4,
                mode: *mode,
                align: *align,
                draw_pos: Vec3::new(draw_pos[0], draw_pos[1], draw_pos[2]),
                levels: levels.clone(),
            },
            B3dNodeData::Light {
                i136,
                disabled,
                light_kind,
                pos,
                dir,
                color,
                cone_inner,
                cone_outer,
                extra,
                legacy_lamp,
            } => SceneNodeKind::Light {
                i136: *i136,
                global_pass: *disabled,
                light_kind: *light_kind,
                pos: Vec3::new(pos[0], pos[1], pos[2]),
                dir: Vec3::new(dir[0], dir[1], dir[2]),
                color: *color,
                cone_inner: *cone_inner,
                cone_outer: *cone_outer,
                extra: *extra,
                legacy_lamp: *legacy_lamp,
            },
            B3dNodeData::PointCloud { points } => SceneNodeKind::PointCloud {
                points: points
                    .iter()
                    .map(|(p, tag)| (Vec3::new(p[0], p[1], p[2]), *tag))
                    .collect(),
            },
            B3dNodeData::EnvFog { d56, d64, d72, i96 } => SceneNodeKind::EnvFog {
                d56: *d56,
                d64: *d64,
                d72: *d72,
                d80: *d72,
                d88: *d72,
                i96: *i96,
            },
            B3dNodeData::Callback {
                event_fn,
                target,
                test_fn,
                info,
            } => SceneNodeKind::Callback {
                event_fn: event_fn.clone(),
                target_ref: target.clone(),
                target_node: None,
                test_fn: test_fn.clone(),
                info: info.clone(),
            },
        };

        let is_room = matches!(kind, SceneNodeKind::Room { .. });
        let id = self.insert_node(SceneNode {
            id: NodeId(0),
            cluster,
            alive: true,
            name: raw.name.clone(),
            raw_kind: raw.raw_kind,
            parent,
            flags,
            sphere: BoundingSphere::from_array(raw.sphere),
            slots: Vec::new(),
            kind,
        });

        let child_room = if is_room { Some(id) } else { enclosing_room };
        let mut slot_ids = Vec::with_capacity(raw.slots.len());
        for raw_slot in &raw.slots {
            let mut children = Vec::with_capacity(raw_slot.len());
            for child in raw_slot {
                if let Some(cid) = self.ingest_node(cluster, Some(id), child_room, child) {
                    children.push(cid);
                }
            }
            slot_ids.push(children);
        }
        if let Some(n) = self.node_mut(id) {
            n.slots = slot_ids;
        }
        Some(id)
    }
}

/// Computes `CluOverlayItem::totalSize` per `.ovl` `CLUSTER` and `OVERLAY` name
/// by joining `OvlFile` references against `SceneResFile` decoded texture/mask/sound byte sizes
/// (`src/engine/clusters.cpp:318-343, 621-633`, `renderer.cpp:772-777`, `framework.cpp:3166-3168`).
fn compute_overlay_sizes(
    ovl: &OvlFile,
    res: Option<&SceneResFile>,
    res_bytes: Option<&[u8]>,
) -> BTreeMap<String, u32> {
    let mut img_sizes: BTreeMap<String, u32> = BTreeMap::new();
    let mut msk_sizes: BTreeMap<String, u32> = BTreeMap::new();
    let mut snd_sizes: BTreeMap<String, u32> = BTreeMap::new();
    if let Some(res_file) = res {
        for t in &res_file.texture_files {
            if let Some(span) = &t.payload {
                let bytes = res_bytes
                    .and_then(|raw| raw.get(span.clone()))
                    .and_then(|slice| {
                        let mut rd = LeReader::new(slice);
                        let th = TgaHeader::decode_from(&mut rd).ok()?;
                        let (fmt, mips) = probe_txr_meta(slice, false).ok()?;
                        let base = (u32::from(th.width))
                            .saturating_mul(u32::from(th.height))
                            .saturating_mul(fmt.bytes_per_pixel() as u32);
                        Some(if mips > 1 {
                            base.saturating_add(base / 2)
                        } else {
                            base
                        })
                    })
                    .unwrap_or(span.len() as u32);
                img_sizes.insert(t.name.to_ascii_lowercase(), bytes);
            }
        }
        for m in &res_file.mask_files {
            if let Some(span) = &m.payload {
                // Retail `Mask_ReadHeader`: `(size - 776) * 2` at 16-bit display depth (`Dd_BitDepth() == 2`).
                let bytes = (span.len().saturating_sub(776) as u32).saturating_mul(2);
                msk_sizes.insert(m.name.to_ascii_lowercase(), bytes);
            }
        }
        for s in &res_file.sound_files {
            if let Some(span) = &s.payload {
                snd_sizes.insert(s.name.to_ascii_lowercase(), span.len() as u32);
            }
        }
    }

    let mut cluster_map: BTreeMap<String, usize> = BTreeMap::new();
    for (i, c) in ovl.clusters.iter().enumerate() {
        cluster_map.insert(c.name.to_ascii_lowercase(), i);
    }

    let mut memo: BTreeMap<String, u32> = BTreeMap::new();
    let mut visiting = std::collections::BTreeSet::new();

    #[allow(clippy::too_many_arguments)]
    fn resolve_cluster(
        key: &str,
        ovl: &OvlFile,
        cluster_map: &BTreeMap<String, usize>,
        img_sizes: &BTreeMap<String, u32>,
        msk_sizes: &BTreeMap<String, u32>,
        snd_sizes: &BTreeMap<String, u32>,
        memo: &mut BTreeMap<String, u32>,
        visiting: &mut std::collections::BTreeSet<String>,
    ) -> u32 {
        if let Some(&cached) = memo.get(key) {
            return cached;
        }
        if !visiting.insert(key.to_owned()) {
            return 0;
        }
        let mut total = 0u32;
        if let Some(&idx) = cluster_map.get(key) {
            let c = &ovl.clusters[idx];
            for img in &c.images {
                if let Some(&sz) = img_sizes.get(&img.to_ascii_lowercase()) {
                    total = total.saturating_add(sz);
                }
            }
            for msk in &c.masks {
                if let Some(&sz) = msk_sizes.get(&msk.to_ascii_lowercase()) {
                    total = total.saturating_add(sz);
                }
            }
            for snd in &c.sounds {
                if let Some(&sz) = snd_sizes.get(&snd.to_ascii_lowercase()) {
                    total = total.saturating_add(sz);
                }
            }
            for sub in &c.sub_clusters {
                let sub_sz = resolve_cluster(
                    &sub.to_ascii_lowercase(),
                    ovl,
                    cluster_map,
                    img_sizes,
                    msk_sizes,
                    snd_sizes,
                    memo,
                    visiting,
                );
                total = total.saturating_add(sub_sz);
            }
        }
        visiting.remove(key);
        memo.insert(key.to_owned(), total);
        total
    }

    for c in &ovl.clusters {
        let key = c.name.to_ascii_lowercase();
        let _ = resolve_cluster(
            &key,
            ovl,
            &cluster_map,
            &img_sizes,
            &msk_sizes,
            &snd_sizes,
            &mut memo,
            &mut visiting,
        );
    }

    let mut out = memo.clone();
    for ov in &ovl.overlays {
        if ov.name.is_empty() {
            continue;
        }
        let mut max_sz = 0u32;
        for c_name in &ov.clusters {
            if let Some(&sz) = memo.get(&c_name.to_ascii_lowercase())
                && sz > max_sz
            {
                max_sz = sz;
            }
        }
        out.insert(ov.name.to_ascii_lowercase(), max_sz);
    }
    out
}
