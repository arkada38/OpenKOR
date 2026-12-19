//! Deterministic read-only per-frame scene overrides (`PreparedRenderFrame` backend) allowing
//! multi-view visibility traversal and draw compilation over `&SceneGraph` with zero
//! `&mut SceneGraph` mutations.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use openkor_formats::scene_res::MaterialSpec;
use openkor_math::Mat3x4;

use crate::graph::{SceneGraph, SceneNodeKind};
use crate::ids::{ClusterId, NodeId};

/// Read-only override for a `SceneNodeKind::EnvFog` node (e.g. weather `sky_env`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnvFogOverride {
    pub d56: f64,
    pub d64: f64,
    pub d72: f64,
    pub d80: f64,
    pub d88: f64,
    pub i96: i32,
}

/// Read-only override for a `SceneNodeKind::Light` node (e.g. `sun_lamp`, `moon_lamp`, `sky_lamp*`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LightOverride {
    /// Overrides `SceneNodeKind::Light::i136` when `Some`.
    pub enabled: Option<i32>,
    /// Overrides `SceneNodeKind::Light::color[3]` when `Some`.
    pub alpha: Option<f32>,
    /// Overrides `SceneNodeKind::Light::extra[0..3]` when `Some`.
    pub rgb: Option<[f32; 3]>,
}

/// Read-only override for a cluster [`MaterialSpec`] (e.g. wet-road `mat_refl_road` `reflect` +
/// `flags |= 0x2000`, or `road_materials` `color = 4`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MaterialOverride {
    pub reflect: Option<f32>,
    pub flags_or: u32,
    pub color: Option<i32>,
}

impl MaterialOverride {
    /// Returns a modified copy of `base` with this override applied.
    #[inline]
    #[must_use]
    pub fn apply_to(&self, base: &MaterialSpec) -> MaterialSpec {
        let mut out = base.clone();
        out.flags |= self.flags_or;
        if let Some(r) = self.reflect {
            out.reflect = r;
        }
        if let Some(c) = self.color {
            out.color = c;
        }
        out
    }
}

/// Deterministic `BTreeMap`-backed per-frame overrides applied during read-only visibility
/// traversal and draw compilation without mutating [`SceneGraph`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SceneOverrides {
    /// Local matrix overrides keyed by resolved `Matrix` [`NodeId`].
    pub matrices: BTreeMap<NodeId, Mat3x4>,
    /// Active switch slot overrides keyed by target `Switch` [`NodeId`].
    pub switches: BTreeMap<NodeId, i32>,
    /// Visibility hidden-flag overrides keyed by [`NodeId`].
    pub hidden: BTreeMap<NodeId, bool>,
    /// `EnvFog` parameter overrides keyed by `EnvFog` [`NodeId`].
    pub env_fogs: BTreeMap<NodeId, EnvFogOverride>,
    /// `Light` parameter overrides keyed by `Light` [`NodeId`].
    pub lights: BTreeMap<NodeId, LightOverride>,
    /// Cluster material overrides keyed by `(ClusterId, material_idx)`.
    pub materials: BTreeMap<(ClusterId, usize), MaterialOverride>,
}

static EMPTY_OVERRIDES: OnceLock<SceneOverrides> = OnceLock::new();

impl SceneOverrides {
    /// Creates an empty override set.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a shared empty [`SceneOverrides`] reference with zero allocation.
    #[inline]
    #[must_use]
    pub fn empty() -> &'static Self {
        EMPTY_OVERRIDES.get_or_init(Self::default)
    }

    /// Returns `true` if all override maps are empty (O(1) fast path).
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.matrices.is_empty()
            && self.switches.is_empty()
            && self.hidden.is_empty()
            && self.env_fogs.is_empty()
            && self.lights.is_empty()
            && self.materials.is_empty()
    }

    /// Clears all override maps while keeping allocated capacity.
    pub fn clear(&mut self) {
        self.matrices.clear();
        self.switches.clear();
        self.hidden.clear();
        self.env_fogs.clear();
        self.lights.clear();
        self.materials.clear();
    }

    /// Records a local matrix override for `node`, normalizing `Instance` nodes via
    /// [`SceneGraph::resolve_matrix_node`].
    pub fn set_matrix(&mut self, graph: &SceneGraph, node: NodeId, mat: Mat3x4) {
        if let Some(mat_id) = graph.resolve_matrix_node(node) {
            self.matrices.insert(mat_id, mat);
        }
    }

    /// Reads the effective local matrix for `node` (checking `self.matrices` before `graph`).
    #[must_use]
    pub fn effective_local_matrix(&self, graph: &SceneGraph, node: NodeId) -> Option<Mat3x4> {
        let mat_id = graph.resolve_matrix_node(node)?;
        if let Some(&m) = self.matrices.get(&mat_id) {
            return Some(m);
        }
        match &graph.node(mat_id)?.kind {
            SceneNodeKind::Matrix { pose, .. } => Some(pose.curr),
            _ => None,
        }
    }

    /// Records a switch slot override for `node`, normalizing `refer_node` indirection just like
    /// [`SceneGraph::select_switch`].
    pub fn set_switch(&mut self, graph: &SceneGraph, node: NodeId, slot: i32) {
        let Some(n) = graph.node(node) else {
            return;
        };
        let target = match &n.kind {
            SceneNodeKind::Switch {
                refer_node: Some(ref_id),
                ..
            } => *ref_id,
            SceneNodeKind::Switch { .. } => node,
            _ => return,
        };
        self.switches.insert(target, slot);
    }

    /// Records a visibility hidden-flag override for `node`.
    #[inline]
    pub fn set_hidden(&mut self, node: NodeId, hidden: bool) {
        self.hidden.insert(node, hidden);
    }

    /// Records an `EnvFog` parameter override for `node`.
    #[inline]
    pub fn set_env_fog(&mut self, node: NodeId, fog: EnvFogOverride) {
        self.env_fogs.insert(node, fog);
    }

    /// Updates or inserts a `Light` override's enabled (`i136`) flag.
    #[inline]
    pub fn set_light_enabled(&mut self, node: NodeId, enabled: i32) {
        self.lights.entry(node).or_default().enabled = Some(enabled);
    }

    /// Updates or inserts a `Light` override's alpha (`color[3]`).
    #[inline]
    pub fn set_light_alpha(&mut self, node: NodeId, alpha: f32) {
        self.lights.entry(node).or_default().alpha = Some(alpha);
    }

    /// Updates or inserts a `Light` override's RGB color (`extra[0..3]`).
    #[inline]
    pub fn set_light_rgb(&mut self, node: NodeId, rgb: [f32; 3]) {
        self.lights.entry(node).or_default().rgb = Some(rgb);
    }

    /// Records wet-road reflection overrides (`reflect` and `flags |= 0x2000`) for every live
    /// cluster material whose name matches `name` (case-insensitive ASCII prefix, read-only twin
    /// of [`SceneGraph::set_material_reflect_by_name`]).
    pub fn set_material_reflect_by_name(&mut self, graph: &SceneGraph, name: &str, reflect: f32) {
        for cl in graph.clusters_iter() {
            for (idx, mat) in cl.materials.iter().enumerate() {
                let matches = mat
                    .name
                    .as_bytes()
                    .get(..name.len())
                    .is_some_and(|p| p.eq_ignore_ascii_case(name.as_bytes()));
                if matches {
                    let entry = self.materials.entry((cl.id, idx)).or_default();
                    entry.reflect = Some(reflect);
                    entry.flags_or |= 0x2000;
                }
            }
        }
    }

    /// Records palette color index `4` overrides on every mounted cluster's recorded
    /// `road_materials[0..6]` (read-only twin of [`SceneGraph::apply_road_material_color4`]).
    pub fn apply_road_material_color4(&mut self, graph: &SceneGraph) {
        for cl in graph.clusters_iter() {
            for mat_id in cl.road_materials.into_iter().flatten() {
                let idx = mat_id.0 as usize;
                if let Some(mat) = cl.materials.get(idx)
                    && mat.spec.color != 4
                {
                    self.materials.entry((cl.id, idx)).or_default().color = Some(4);
                }
            }
        }
    }
}

/// Two-level read-only override view (`top` shadows `base`), letting per-vehicle or per-mirror
/// passes layer a tiny local override set over the frame's shared base overrides without cloning.
#[derive(Debug, Clone, Copy)]
pub struct LayeredOverrides<'a> {
    pub base: &'a SceneOverrides,
    pub top: Option<&'a SceneOverrides>,
}

impl<'a> LayeredOverrides<'a> {
    /// Empty two-level override view.
    #[inline]
    #[must_use]
    pub fn empty() -> Self {
        Self {
            base: SceneOverrides::empty(),
            top: None,
        }
    }

    /// Creates a single-layer view over `base`.
    #[inline]
    #[must_use]
    pub const fn single(base: &'a SceneOverrides) -> Self {
        Self { base, top: None }
    }

    /// Creates a two-layer view where `top` shadows `base`.
    #[inline]
    #[must_use]
    pub const fn layered(base: &'a SceneOverrides, top: &'a SceneOverrides) -> Self {
        Self {
            base,
            top: Some(top),
        }
    }

    #[inline]
    #[must_use]
    pub const fn base_ref(&self) -> &'a SceneOverrides {
        self.base
    }

    #[inline]
    #[must_use]
    pub const fn top_ref(&self) -> Option<&'a SceneOverrides> {
        self.top
    }

    /// Returns `true` when both layers are empty (O(1) fast path).
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.base.is_empty() && self.top.is_none_or(SceneOverrides::is_empty)
    }

    #[inline]
    #[must_use]
    pub fn matrix(&self, node: NodeId) -> Option<Mat3x4> {
        if let Some(top) = self.top
            && let Some(&m) = top.matrices.get(&node)
        {
            return Some(m);
        }
        self.base.matrices.get(&node).copied()
    }

    #[inline]
    #[must_use]
    pub fn switch(&self, node: NodeId) -> Option<i32> {
        if let Some(top) = self.top
            && let Some(&s) = top.switches.get(&node)
        {
            return Some(s);
        }
        self.base.switches.get(&node).copied()
    }

    #[inline]
    #[must_use]
    pub fn hidden(&self, node: NodeId) -> Option<bool> {
        if let Some(top) = self.top
            && let Some(&h) = top.hidden.get(&node)
        {
            return Some(h);
        }
        self.base.hidden.get(&node).copied()
    }

    #[inline]
    #[must_use]
    pub fn env_fog(&self, node: NodeId) -> Option<EnvFogOverride> {
        if let Some(top) = self.top
            && let Some(&f) = top.env_fogs.get(&node)
        {
            return Some(f);
        }
        self.base.env_fogs.get(&node).copied()
    }

    #[inline]
    #[must_use]
    pub fn light(&self, node: NodeId) -> Option<LightOverride> {
        let base_ov = self.base.lights.get(&node).copied();
        let top_ov = self.top.and_then(|t| t.lights.get(&node).copied());
        match (base_ov, top_ov) {
            (None, None) => None,
            (Some(b), None) => Some(b),
            (None, Some(t)) => Some(t),
            (Some(b), Some(t)) => Some(LightOverride {
                enabled: t.enabled.or(b.enabled),
                alpha: t.alpha.or(b.alpha),
                rgb: t.rgb.or(b.rgb),
            }),
        }
    }

    #[inline]
    #[must_use]
    pub fn material(&self, cluster: ClusterId, idx: usize) -> Option<MaterialOverride> {
        let base_ov = self.base.materials.get(&(cluster, idx)).copied();
        let top_ov = self
            .top
            .and_then(|t| t.materials.get(&(cluster, idx)).copied());
        match (base_ov, top_ov) {
            (None, None) => None,
            (Some(b), None) => Some(b),
            (None, Some(t)) => Some(t),
            (Some(b), Some(t)) => Some(MaterialOverride {
                reflect: t.reflect.or(b.reflect),
                flags_or: b.flags_or | t.flags_or,
                color: t.color.or(b.color),
            }),
        }
    }

    /// Resolves effective switch slot matching `SceneGraph` + `Instance` + `SceneOverrides`
    /// precedence (`Instance::switch_overrides` > `overrides.switch(node_id)` >
    /// `overrides.switch(refer_node)` > `refer_node.active_slot` > `node.active_slot`).
    #[inline]
    #[must_use]
    pub fn resolve_switch_slot(
        &self,
        graph: &SceneGraph,
        switch_inst: Option<NodeId>,
        node_id: NodeId,
        active_slot: i32,
        refer_node: Option<NodeId>,
    ) -> i32 {
        let mut idx = active_slot;
        if let Some(ref_id) = refer_node {
            if let Some(ov) = self.switch(ref_id) {
                idx = ov;
            } else if let Some(SceneNodeKind::Switch { active_slot: s, .. }) =
                graph.node(ref_id).map(|n| &n.kind)
            {
                idx = *s;
            }
        }
        if let Some(ov) = self.switch(node_id) {
            idx = ov;
        }
        if let Some(ov) = graph.resolve_instance_switch_override(switch_inst, node_id, refer_node) {
            idx = ov;
        }
        idx
    }
}

impl<'a> From<&'a SceneOverrides> for LayeredOverrides<'a> {
    #[inline]
    fn from(base: &'a SceneOverrides) -> Self {
        Self::single(base)
    }
}

#[cfg(test)]
mod tests {
    use openkor_formats::b3d::{
        B3dLightKind, B3dMeshFaces, B3dTriFace, B3dVertexAttr, B3dVertexKey,
    };
    use openkor_formats::plm::Palette256;
    use openkor_formats::scene_res::MaterialSpec;
    use openkor_math::{Mat3x4, Vec3};

    use crate::draw_compile::{
        DrawCompileOptions, compile_scene_draws, compile_scene_draws_with_overrides,
    };
    use crate::graph::{SceneGraph, SceneMaterial, SceneNode, SceneNodeKind};
    use crate::ids::{BoundingSphere, NodeId};
    use crate::material::{MaterialCaps, TextureSlotMeta, compile_material_state_with_overrides};
    use crate::transform::{DynamicPoseSlot, MatrixMode, node_world_matrix_with_overrides};
    use crate::visibility::{
        VisibilityCamera, collect_visible_interpolated, collect_visible_interpolated_with_overrides,
    };

    use super::*;

    #[test]
    fn overrides_matrix_instance_and_interpolation_bypass() {
        let mut g = SceneGraph::new();
        let cid = g.add_empty_cluster("root");
        let parent_m = g.insert_node(SceneNode {
            id: NodeId(0),
            name: "parent_m".into(),
            raw_kind: 24,
            cluster: cid,
            parent: None,
            slots: vec![Vec::new()],
            sphere: BoundingSphere::new(Vec3::ZERO, 100.0),
            flags: 0,
            alive: true,
            kind: SceneNodeKind::Matrix {
                pose: DynamicPoseSlot::snapped(Mat3x4::translation(Vec3::new(1.0, 0.0, 0.0))),
                mode: MatrixMode::WorldOnly,
            },
        });
        let child_m = g.insert_node(SceneNode {
            id: NodeId(0),
            name: "child_m".into(),
            raw_kind: 24,
            cluster: cid,
            parent: Some(parent_m),
            slots: vec![Vec::new()],
            sphere: BoundingSphere::new(Vec3::ZERO, 100.0),
            flags: 0,
            alive: true,
            kind: SceneNodeKind::Matrix {
                // Distinct prev/curr so interpolation would differ from override!
                pose: DynamicPoseSlot {
                    prev: Mat3x4::translation(Vec3::new(0.0, 99.0, 0.0)),
                    curr: Mat3x4::translation(Vec3::new(0.0, 101.0, 0.0)),
                },
                mode: MatrixMode::ParentComposed,
            },
        });
        let inst = g.insert_node(SceneNode {
            id: NodeId(0),
            name: "inst_child".into(),
            raw_kind: 18,
            cluster: cid,
            parent: None,
            slots: Vec::new(),
            sphere: BoundingSphere::new(Vec3::ZERO, 100.0),
            flags: 0,
            alive: true,
            kind: SceneNodeKind::Instance {
                transform_ref: "child_m".into(),
                target_ref: String::new(),
                transform_node: Some(child_m),
                target_node: None,
                owner_tag: None,
                hit_switch: None,
                switch_overrides: Vec::new(),
                split_piece: false,
                split_sibling: None,
                clip_plane: None,
            },
        });

        let mut ov = SceneOverrides::new();
        // Override parent directly and child via its Instance node.
        ov.set_matrix(&g, parent_m, Mat3x4::translation(Vec3::new(10.0, 0.0, 0.0)));
        ov.set_matrix(&g, inst, Mat3x4::translation(Vec3::new(0.0, 20.0, 0.0)));

        let (world, _) =
            node_world_matrix_with_overrides(&g, LayeredOverrides::single(&ov), child_m, 0.5);
        assert!((world.m[9] - 10.0).abs() < 1e-5);
        assert!((world.m[10] - 20.0).abs() < 1e-5);
    }

    #[test]
    fn overrides_full_parity_and_graph_immutability() {
        let mut g = SceneGraph::new();
        let cid = g.add_empty_cluster("world");

        // Stage 0 -> att_idx -> Stage 1 (wet road reflection material)
        let mat_road = MaterialSpec {
            flags: 1, // textured
            tex_idx: 0,
            att_idx: 1,
            ..MaterialSpec::default()
        };
        let mat_refl = MaterialSpec {
            flags: 1 | 0x800, // textured + env
            tex_idx: 1,
            env_kind: 0,
            reflect: 0.0,
            ..MaterialSpec::default()
        };
        g.cluster_mut(cid).unwrap().materials = vec![
            SceneMaterial {
                name: "road_base".into(),
                spec: mat_road,
            },
            SceneMaterial {
                name: "mat_refl_road".into(),
                spec: mat_refl,
            },
        ];

        let root = g.insert_node(SceneNode {
            id: NodeId(0),
            name: "root".into(),
            raw_kind: 5,
            cluster: cid,
            parent: None,
            slots: vec![Vec::new()],
            sphere: BoundingSphere::new(Vec3::new(0.0, 10.0, 0.0), 500.0),
            flags: 0,
            alive: true,
            kind: SceneNodeKind::NamedGroup {
                target_ref: String::new(),
                target_node: None,
            },
        });
        let fog_nid = g.insert_node(SceneNode {
            id: NodeId(0),
            name: "sky_env".into(),
            raw_kind: 36,
            cluster: cid,
            parent: Some(root),
            slots: vec![Vec::new()],
            sphere: BoundingSphere::new(Vec3::new(0.0, 10.0, 0.0), 500.0),
            flags: 0,
            alive: true,
            kind: SceneNodeKind::EnvFog {
                d56: 10.0,
                d64: 200.0,
                d72: 0.2,
                d80: 0.3,
                d88: 0.4,
                i96: 1,
            },
        });
        let light_nid = g.insert_node(SceneNode {
            id: NodeId(0),
            name: "sun_lamp".into(),
            raw_kind: 33,
            cluster: cid,
            parent: Some(fog_nid),
            slots: vec![Vec::new()],
            sphere: BoundingSphere::new(Vec3::new(0.0, 10.0, 0.0), 500.0),
            flags: 0,
            alive: true,
            kind: SceneNodeKind::Light {
                i136: 0, // disabled in graph; enabled via override
                global_pass: false,
                light_kind: B3dLightKind::Directional,
                pos: Vec3::new(0.0, 0.0, 100.0),
                dir: Vec3::new(0.0, 0.0, -1.0),
                color: [1.0, 0.0, 0.0, 1.0],
                cone_inner: 0.0,
                cone_outer: 0.0,
                extra: [0.1, 0.1, 0.1],
                legacy_lamp: false,
            },
        });
        let ref_switch = g.insert_node(SceneNode {
            id: NodeId(0),
            name: "Faza8Key".into(),
            raw_kind: 21,
            cluster: cid,
            parent: None,
            slots: vec![Vec::new(), Vec::new()],
            sphere: BoundingSphere::new(Vec3::ZERO, 10.0),
            flags: 0,
            alive: true,
            kind: SceneNodeKind::Switch {
                active_slot: 0,
                refer_target: None,
                refer_node: None,
            },
        });
        let vg = g.insert_node(SceneNode {
            id: NodeId(0),
            name: "vg".into(),
            raw_kind: 7,
            cluster: cid,
            parent: Some(light_nid),
            slots: vec![Vec::new()],
            sphere: BoundingSphere::new(Vec3::new(0.0, 10.0, 0.0), 50.0),
            flags: 0,
            alive: true,
            kind: SceneNodeKind::VertexGroup1 {
                hit_ref: String::new(),
                hit_node: None,
                vertex_kind: 2,
                extra_uv_count: 0,
                vertices: vec![
                    B3dVertexKey {
                        pos: [-1.0, 10.0, 0.0],
                        uv: [0.0, 0.0],
                        extra_uvs: Vec::new(),
                        attr: B3dVertexAttr::Normal([0.0, 0.0, 1.0]),
                    },
                    B3dVertexKey {
                        pos: [1.0, 10.0, 0.0],
                        uv: [1.0, 0.0],
                        extra_uvs: Vec::new(),
                        attr: B3dVertexAttr::Normal([0.0, 0.0, 1.0]),
                    },
                    B3dVertexKey {
                        pos: [0.0, 10.0, 1.0],
                        uv: [0.5, 1.0],
                        extra_uvs: Vec::new(),
                        attr: B3dVertexAttr::Normal([0.0, 0.0, 1.0]),
                    },
                ],
            },
        });
        let mk_mesh = |g: &mut SceneGraph, name: &str, parent: NodeId| {
            g.insert_node(SceneNode {
                id: NodeId(0),
                name: name.into(),
                raw_kind: 35,
                cluster: cid,
                parent: Some(parent),
                slots: Vec::new(),
                sphere: BoundingSphere::new(Vec3::new(0.0, 10.0, 0.0), 20.0),
                flags: 0,
                alive: true,
                kind: SceneNodeKind::Mesh {
                    mesh_kind: 35,
                    mat_idx: 0,
                    faces: B3dMeshFaces::Triangles(vec![B3dTriFace {
                        flags: 0,
                        tex_scale: 1.0,
                        mat_idx: 0,
                        aux_idx: 0,
                        vert_count: 3,
                        indices: [0, 1, 2],
                    }]),
                },
            })
        };
        let mesh_slot0 = mk_mesh(&mut g, "mesh_day", vg);
        let mesh_slot1 = mk_mesh(&mut g, "mesh_night", vg);
        let mesh_hidden = mk_mesh(&mut g, "mesh_hidden", vg);
        let sw = g.insert_node(SceneNode {
            id: NodeId(0),
            name: "phase_switch".into(),
            raw_kind: 21,
            cluster: cid,
            parent: Some(vg),
            slots: vec![vec![mesh_slot0], vec![mesh_slot1]],
            sphere: BoundingSphere::new(Vec3::new(0.0, 10.0, 0.0), 50.0),
            flags: 0,
            alive: true,
            kind: SceneNodeKind::Switch {
                active_slot: 0,
                refer_target: Some("Faza8Key".into()),
                refer_node: Some(ref_switch),
            },
        });
        g.node_mut(root).unwrap().slots[0].push(fog_nid);
        g.node_mut(fog_nid).unwrap().slots[0].push(light_nid);
        g.node_mut(light_nid).unwrap().slots[0].push(vg);
        g.node_mut(vg).unwrap().slots[0].push(sw);
        g.node_mut(vg).unwrap().slots[0].push(mesh_hidden);

        // Snapshot untouched graph before read-only override pass.
        let mut g_mutated = g.clone();
        let g_snapshot = g.clone();

        // Build read-only overrides.
        let mut ov = SceneOverrides::new();
        ov.set_switch(&g, ref_switch, 1); // switch via refer_node!
        ov.set_hidden(mesh_hidden, true);
        ov.set_env_fog(
            fog_nid,
            EnvFogOverride {
                d56: 25.0,
                d64: 150.0,
                d72: 0.7,
                d80: 0.6,
                d88: 0.5,
                i96: 3,
            },
        );
        ov.set_light_enabled(light_nid, 1);
        ov.set_light_alpha(light_nid, 0.85);
        ov.set_light_rgb(light_nid, [0.9, 0.8, 0.7]);
        ov.set_material_reflect_by_name(&g, "mat_refl_road", 0.6);

        // Apply the exact same mutations to `g_mutated`.
        if let SceneNodeKind::Switch { active_slot, .. } =
            &mut g_mutated.node_mut(ref_switch).unwrap().kind
        {
            *active_slot = 1;
        }
        g_mutated.node_mut(mesh_hidden).unwrap().flags |= 1;
        if let SceneNodeKind::EnvFog {
            d56,
            d64,
            d72,
            d80,
            d88,
            i96,
        } = &mut g_mutated.node_mut(fog_nid).unwrap().kind
        {
            *d56 = 25.0;
            *d64 = 150.0;
            *d72 = 0.7;
            *d80 = 0.6;
            *d88 = 0.5;
            *i96 = 3;
        }
        if let SceneNodeKind::Light {
            i136, color, extra, ..
        } = &mut g_mutated.node_mut(light_nid).unwrap().kind
        {
            *i136 = 1;
            color[3] = 0.85;
            extra[0] = 0.9;
            extra[1] = 0.8;
            extra[2] = 0.7;
        }
        let m1 = &mut g_mutated.cluster_mut(cid).unwrap().materials[1].spec;
        m1.reflect = 0.6;
        m1.flags |= 0x2000;

        let cam = VisibilityCamera::default();
        let vf_ov = collect_visible_interpolated_with_overrides(
            &g,
            LayeredOverrides::single(&ov),
            root,
            &cam,
            0.0,
        );
        let vf_mut = collect_visible_interpolated(&g_mutated, root, &cam, 0.0);
        assert_eq!(vf_ov.packets.len(), 2);
        assert_eq!(vf_ov.packets[0].node, light_nid);
        assert_eq!(vf_ov.packets[1].node, mesh_slot1);
        assert_eq!(vf_ov, vf_mut, "visibility frames must match bit-for-bit");

        let pal = Palette256::default_retail();
        let draw_opts = DrawCompileOptions::default();
        let compiled_ov = compile_scene_draws_with_overrides(
            &g,
            LayeredOverrides::single(&ov),
            &vf_ov,
            None,
            &[],
            &[],
            &[],
            None,
            &draw_opts,
            |_| pal,
            |_, _| TextureSlotMeta::default(),
            |_, _| None,
        );
        let compiled_mut = compile_scene_draws(
            &g_mutated,
            &vf_mut,
            None,
            &[],
            &[],
            &draw_opts,
            |_| pal,
            |_, _| TextureSlotMeta::default(),
            |_, _| None,
        );
        assert_eq!(compiled_ov.batches.len(), 1);
        assert_eq!(
            compiled_ov, compiled_mut,
            "compiled scene draws with overrides must match mutated graph bit-for-bit"
        );
        // Verify stage-1 planar reflection override took effect!
        assert!(compiled_ov.batches[0].material.stages[1].planar_refl_active);
        let tf_a = (compiled_ov.batches[0].material.texture_factor >> 24) as u8;
        assert!(
            (i32::from(tf_a) - 153).abs() <= 1,
            "reflect 0.6 -> alpha ~153, got {tf_a}"
        );

        // Verify direct `compile_material_state_with_overrides` matches too.
        let mat_direct = compile_material_state_with_overrides(
            &g.cluster(cid).unwrap().materials,
            Some(cid),
            0,
            None,
            LayeredOverrides::single(&ov),
            true,
            0,
            255,
            false,
            true,
            None,
            &pal,
            MaterialCaps::default(),
            |_| TextureSlotMeta::default(),
        )
        .unwrap();
        assert!(mat_direct.stages[1].planar_refl_active);

        // Verify original `g` was never mutated.
        assert_eq!(
            g.node(ref_switch).unwrap().kind,
            g_snapshot.node(ref_switch).unwrap().kind
        );
        assert_eq!(
            g.node(mesh_hidden).unwrap().flags,
            g_snapshot.node(mesh_hidden).unwrap().flags
        );
        assert_eq!(
            g.cluster(cid).unwrap().materials[1].spec.flags,
            g_snapshot.cluster(cid).unwrap().materials[1].spec.flags
        );
    }
}
