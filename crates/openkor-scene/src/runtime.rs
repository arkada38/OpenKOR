//! Dynamic scene graph runtime operations: cluster mounting/unmounting and
//! refcount residency edges, dynamic entity/light spawning, child attachment
//! and detachment (with BSP/portal split-piece teardown), room insertion
//! (`SceneNode5fcaf0_Pass`, `Bsp_SortItem`, `Portal_SplitItem`), matrix/switch/
//! flag/light mutations, room-transition lookups, and retail-exact `probe_walk`.

use openkor_formats::b3d::{B3dInts3, B3dLightKind};
use openkor_math::{Mat3x4, Plane, Vec3};
use openkor_vfs::Vfs;

use crate::graph::{SceneError, SceneGraph, SceneNode, SceneNodeKind};
use crate::ids::{BoundingSphere, ClusterId, NodeId};
use crate::spatial::{
    QueryFlags, SpatialQuery, TerrainCollisionHook, cast_ray_node, near3, volume_contains,
};
use crate::transform::{DynamicPoseSlot, MatrixMode, node_world_matrix, node_world_pos};

/// Retail `Node_ApplyMatrix` (`src/engine/scene.cpp:193-201`) composition mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixApplyMode {
    /// Mode `0`: overwrite local matrix.
    Overwrite = 0,
    /// Mode `1`: pre-multiply (`local = m * local`).
    PreMultiply = 1,
    /// Mode `2`: post-multiply (`local = local * m`).
    PostMultiply = 2,
}

/// Residency edge returned by [`SceneGraph::acquire_cluster`] / [`SceneGraph::release_cluster`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClusterRefEdge {
    /// Refcount changed without crossing `0 <-> 1` (or cluster was invalid/dead).
    NoChange,
    /// Refcount transitioned `0 -> 1` (`Cluster_Set1` / load RAM data).
    Acquired,
    /// Refcount transitioned `1 -> 0` (`Cluster_Clear1` / release RAM data).
    Released,
}

impl SceneGraph {
    // -----------------------------------------------------------------------
    // Cluster mount / unmount & residency refcounting
    // -----------------------------------------------------------------------

    /// Loads a cluster from byte slices, links cross-cluster portals/names, and
    /// computes merged bounding spheres for its root nodes.
    pub fn mount_cluster_bytes(
        &mut self,
        cluster_name: impl Into<String>,
        b3d_bytes: &[u8],
        res_bytes: Option<&[u8]>,
        ovl_bytes: Option<&[u8]>,
    ) -> Result<ClusterId, SceneError> {
        let id = self.load_cluster_bytes(cluster_name, b3d_bytes, res_bytes, ovl_bytes)?;
        let roots = self
            .cluster(id)
            .map(|c| c.root_nodes.clone())
            .unwrap_or_default();
        for root in roots {
            self.compute_child_bounds(root);
            self.recompute_visual_bounds(root);
        }
        Ok(id)
    }

    /// Loads a cluster through [`Vfs`], links cross-cluster portals/names, and
    /// computes merged bounding spheres for its root nodes.
    pub fn mount_cluster_from_vfs(
        &mut self,
        vfs: &dyn Vfs,
        cluster_name: impl Into<String>,
        b3d_path: &str,
        res_path: Option<&str>,
        ovl_path: Option<&str>,
    ) -> Result<ClusterId, SceneError> {
        let id = self.load_cluster_from_vfs(vfs, cluster_name, b3d_path, res_path, ovl_path)?;
        let roots = self
            .cluster(id)
            .map(|c| c.root_nodes.clone())
            .unwrap_or_default();
        for root in roots {
            self.compute_child_bounds(root);
            self.recompute_visual_bounds(root);
        }
        Ok(id)
    }

    /// Increments a cluster's refcount, returning [`ClusterRefEdge::Acquired`] on `0 -> 1`.
    pub fn acquire_cluster(&mut self, id: ClusterId) -> ClusterRefEdge {
        let Some(cl) = self.cluster_mut(id) else {
            return ClusterRefEdge::NoChange;
        };
        let was_zero = cl.refcount == 0;
        cl.refcount = cl.refcount.saturating_add(1);
        if was_zero {
            cl.ram_loaded = true;
            ClusterRefEdge::Acquired
        } else {
            ClusterRefEdge::NoChange
        }
    }

    /// Decrements a cluster's refcount, returning [`ClusterRefEdge::Released`] on `1 -> 0`.
    pub fn release_cluster(&mut self, id: ClusterId) -> ClusterRefEdge {
        let Some(cl) = self.cluster_mut(id) else {
            return ClusterRefEdge::NoChange;
        };
        if cl.refcount == 0 {
            return ClusterRefEdge::NoChange;
        }
        cl.refcount -= 1;
        if cl.refcount == 0 {
            cl.ram_loaded = false;
            cl.gpu_ready = false;
            ClusterRefEdge::Released
        } else {
            ClusterRefEdge::NoChange
        }
    }

    /// Unmounts a cluster deterministically (`ClusterFile_Destroy` + `Fw_LinkOldObject` /
    /// `NameHash_RemoveOwner`):
    /// - detaches live nodes owned by the cluster (tearing down any split pieces),
    /// - tombstones the cluster and its nodes (`alive = false`) without shifting surviving IDs,
    /// - removes the cluster's entries from `names` (restoring duplicate-named nodes in surviving
    ///   clusters), `rooms`, and `portals`,
    /// - clears incoming portal targets pointing into the unmounted cluster and re-resolves links.
    pub fn unmount_cluster(&mut self, id: ClusterId) -> bool {
        let Some(cl) = self.cluster_mut(id) else {
            return false;
        };
        cl.alive = false;
        cl.refcount = 0;
        cl.ram_loaded = false;
        cl.gpu_ready = false;
        cl.materials = Vec::new();
        cl.road_materials = [None; 6];
        cl.groups = Vec::new();
        cl.root_nodes = Vec::new();
        cl.room_descs = Vec::new();
        cl.overlay_sizes = std::collections::BTreeMap::new();
        let raw_owned = std::mem::take(&mut cl.node_ids);

        let owned_nodes: Vec<NodeId> = raw_owned
            .into_iter()
            .filter(|&nid| {
                self.nodes
                    .get(nid.0 as usize)
                    .is_some_and(|n| n.alive && n.cluster == id)
            })
            .collect();

        // Collect surviving external children parented inside owned nodes before detaching/clearing.
        let mut external_children = Vec::new();
        for &nid in &owned_nodes {
            if let Some(node) = self.nodes.get(nid.0 as usize) {
                for slot in &node.slots {
                    for &cid in slot {
                        if self
                            .nodes
                            .get(cid.0 as usize)
                            .is_some_and(|cn| cn.alive && cn.cluster != id)
                        {
                            external_children.push(cid);
                        }
                    }
                }
            }
        }

        for &nid in &owned_nodes {
            self.detach_node(nid);
        }

        // Detach any surviving external children that happened to be parented inside this cluster.
        // If an external child is a cross-cluster portal split piece, also clear its owner's
        // `split_sibling` / `clip_plane` and recycle the piece slot so the owner is not left clipped.
        for cid in external_children {
            let split_owner = match self.node(cid).map(|n| &n.kind) {
                Some(SceneNodeKind::Instance {
                    split_piece: true,
                    target_node,
                    ..
                }) => *target_node,
                _ => None,
            };
            if let Some(orig) = split_owner {
                if let Some(SceneNodeKind::Instance {
                    split_sibling,
                    clip_plane,
                    ..
                }) = self.node_mut(orig).map(|n| &mut n.kind)
                    && *split_sibling == Some(cid)
                {
                    *split_sibling = None;
                    *clip_plane = None;
                }
                self.recycle_split_piece(cid);
            } else {
                self.detach_node(cid);
            }
        }

        for &nid in &owned_nodes {
            if let Some(node) = self.nodes.get_mut(nid.0 as usize) {
                let is_split = matches!(
                    node.kind,
                    SceneNodeKind::Instance {
                        split_piece: true,
                        ..
                    }
                );
                node.alive = false;
                node.parent = None;
                node.slots = Vec::new();
                node.name = String::new();
                node.kind = SceneNodeKind::SortedGroup;
                if is_split && !self.free_split_nodes.contains(&nid.0) {
                    self.free_split_nodes.push(nid.0);
                }
            }
        }

        // Remove tombstoned node entries from `names`, `rooms`, `portals`, and `dirty_pose_nodes`.
        self.names.retain(|_, bucket| {
            bucket.retain(|&nid| self.nodes.get(nid.0 as usize).is_some_and(|n| n.alive));
            !bucket.is_empty()
        });
        self.rooms
            .retain(|&nid| self.nodes.get(nid.0 as usize).is_some_and(|n| n.alive));
        self.portals
            .retain(|&nid| self.nodes.get(nid.0 as usize).is_some_and(|n| n.alive));
        self.dirty_pose_nodes
            .retain(|&nid| self.nodes.get(nid.0 as usize).is_some_and(|n| n.alive));

        // Clear any cross-cluster portal links pointing into dead nodes, then re-link.
        for i in 0..self.portals.len() {
            let pid = self.portals[i];
            let dead_target = match self.nodes.get(pid.0 as usize).map(|n| &n.kind) {
                Some(SceneNodeKind::Portal(p)) => p
                    .resolved_target
                    .is_some_and(|t| !self.nodes.get(t.0 as usize).is_some_and(|n| n.alive)),
                _ => false,
            };
            if dead_target
                && let Some(SceneNodeKind::Portal(p)) =
                    self.nodes.get_mut(pid.0 as usize).map(|n| &mut n.kind)
            {
                p.resolved_target = None;
            }
        }
        self.resolve_links();
        true
    }

    // -----------------------------------------------------------------------
    // Dynamic node spawning & internal split-piece recycling
    // -----------------------------------------------------------------------

    /// Spawns a dynamic `Matrix` transform node (`SceMatrixNode`, kind 6) with snapped pose.
    pub fn spawn_dynamic_matrix(
        &mut self,
        cluster: ClusterId,
        name: impl Into<String>,
        mat: Mat3x4,
        mode: MatrixMode,
    ) -> NodeId {
        self.insert_node(SceneNode {
            id: NodeId(0),
            cluster,
            alive: true,
            name: name.into(),
            raw_kind: 6,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::default(),
            slots: vec![Vec::new()],
            kind: SceneNodeKind::Matrix {
                pose: DynamicPoseSlot::snapped(mat),
                mode,
            },
        })
    }

    /// Spawns a dynamic `Instance` + paired `Matrix` node (`SceInstanceNode`, kind 17).
    pub fn spawn_dynamic_instance(
        &mut self,
        cluster: ClusterId,
        name: impl Into<String>,
        mat: Mat3x4,
        target_node: Option<NodeId>,
        sphere: BoundingSphere,
        owner_tag: Option<u32>,
    ) -> (NodeId, NodeId) {
        let mat_id = self.spawn_dynamic_matrix(cluster, "", mat, MatrixMode::WorldOnly);
        let inst_id = self.insert_node(SceneNode {
            id: NodeId(0),
            cluster,
            alive: true,
            name: name.into(),
            raw_kind: 17,
            parent: None,
            flags: 0,
            sphere,
            slots: Vec::new(),
            kind: SceneNodeKind::Instance {
                transform_ref: String::new(),
                target_ref: String::new(),
                transform_node: Some(mat_id),
                target_node,
                owner_tag,
                hit_switch: None,
                switch_overrides: Vec::new(),
                split_piece: false,
                split_sibling: None,
                clip_plane: None,
            },
        });
        (inst_id, mat_id)
    }

    /// Sets or clears the per-instance `CollisionKey` switch override (`Car_546ad0`,
    /// `src/truck/vehicle.cpp:773-786`) applied when spatial queries enter `inst_id`.
    pub fn set_instance_hit_switch(&mut self, inst_id: NodeId, hit_switch: Option<(NodeId, i32)>) {
        if let Some(node) = self.node_mut(inst_id)
            && let SceneNodeKind::Instance {
                hit_switch: slot, ..
            } = &mut node.kind
        {
            *slot = hit_switch;
        }
    }

    /// Returns the per-instance `CollisionKey` switch override bound to `inst_id`, if any.
    #[must_use]
    pub fn instance_hit_switch(&self, inst_id: NodeId) -> Option<(NodeId, i32)> {
        match &self.node(inst_id)?.kind {
            SceneNodeKind::Instance { hit_switch, .. } => *hit_switch,
            _ => None,
        }
    }

    /// Sets per-instance switch overrides for shared prototypes (e.g. `AnmObj0004`
    /// `BenzoKey`/`Benzo0..2Key` or `AnmObj0003` `RadarKey`) consulted during visibility,
    /// sharp-point collision, raycast, and `probe_walk` traversals.
    pub fn set_instance_switch_overrides(
        &mut self,
        inst_id: NodeId,
        overrides: Vec<(NodeId, i32)>,
    ) {
        if let Some(node) = self.node_mut(inst_id)
            && let SceneNodeKind::Instance {
                switch_overrides, ..
            } = &mut node.kind
        {
            *switch_overrides = overrides;
        }
    }

    /// Enables or disables a `Light` node (`i136 = 1` vs `0`, e.g. knocked-over street lamp).
    pub fn set_light_enabled(&mut self, light_id: NodeId, enabled: bool) {
        if let Some(node) = self.node_mut(light_id)
            && let SceneNodeKind::Light { i136, .. } = &mut node.kind
        {
            *i136 = i32::from(enabled);
        }
    }

    /// Returns the per-instance switch overrides bound to `inst_id`, or `&[]` if none.
    #[must_use]
    pub fn instance_switch_overrides(&self, inst_id: NodeId) -> &[(NodeId, i32)] {
        match self.node(inst_id).map(|n| &n.kind) {
            Some(SceneNodeKind::Instance {
                switch_overrides, ..
            }) => switch_overrides.as_slice(),
            _ => &[],
        }
    }

    /// Resolves a per-instance switch override for `switch_id` (or its `refer_node`), if active.
    #[must_use]
    pub(crate) fn resolve_instance_switch_override(
        &self,
        inst_opt: Option<NodeId>,
        switch_id: NodeId,
        refer_node: Option<NodeId>,
    ) -> Option<i32> {
        let inst_id = inst_opt?;
        for &(ov_id, ov_slot) in self.instance_switch_overrides(inst_id) {
            if ov_id == switch_id || refer_node == Some(ov_id) {
                return Some(ov_slot);
            }
        }
        None
    }

    /// Spawns a dynamic `Light` node (`SceLightNode`, kind 21).
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_dynamic_light(
        &mut self,
        cluster: ClusterId,
        name: impl Into<String>,
        light_kind: B3dLightKind,
        pos: Vec3,
        dir: Vec3,
        color: [f32; 4],
        extra: [f32; 3],
        global_pass: bool,
    ) -> NodeId {
        self.insert_node(SceneNode {
            id: NodeId(0),
            cluster,
            alive: true,
            name: name.into(),
            raw_kind: 21,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(pos, 70.0),
            slots: vec![Vec::new()],
            kind: SceneNodeKind::Light {
                i136: 1,
                global_pass,
                light_kind,
                pos,
                dir,
                color,
                cone_inner: 0.0,
                cone_outer: 0.0,
                extra,
                legacy_lamp: false,
            },
        })
    }

    /// Tombstones a dynamically spawned node and its live subtree (`Node5f1a70_Destroy`)
    /// after detaching it from the hierarchy.
    pub fn destroy_dynamic_node(&mut self, id: NodeId) -> bool {
        self.destroy_dynamic_node_inner(id, 0)
    }

    fn destroy_dynamic_node_inner(&mut self, id: NodeId, depth: usize) -> bool {
        if depth >= 128 || self.node(id).is_none() {
            return false;
        }
        self.detach_node(id);
        let children: Vec<NodeId> = self
            .nodes
            .get(id.0 as usize)
            .map(|n| n.slots.iter().flatten().copied().collect())
            .unwrap_or_default();
        for child in children {
            self.destroy_dynamic_node_inner(child, depth + 1);
        }
        let is_split = matches!(
            self.nodes.get(id.0 as usize).map(|n| &n.kind),
            Some(SceneNodeKind::Instance {
                split_piece: true,
                ..
            })
        );
        let name = self
            .nodes
            .get(id.0 as usize)
            .map(|n| n.name.clone())
            .unwrap_or_default();
        if let Some(node) = self.nodes.get_mut(id.0 as usize) {
            node.alive = false;
            node.parent = None;
            node.slots = Vec::new();
            node.name = String::new();
            node.kind = SceneNodeKind::SortedGroup;
        }
        if let Some(flag) = self.has_light_in_subtree.get_mut(id.0 as usize) {
            *flag = false;
        }
        if !name.is_empty()
            && let Some(bucket) = self.names.get_mut(&name)
        {
            bucket.retain(|&nid| nid != id);
            if bucket.is_empty() {
                self.names.remove(&name);
            }
        }
        self.rooms.retain(|&nid| nid != id);
        self.portals.retain(|&nid| nid != id);
        self.dirty_pose_nodes.retain(|&nid| nid != id);
        if is_split && !self.free_split_nodes.contains(&id.0) {
            self.free_split_nodes.push(id.0);
        }
        true
    }

    fn alloc_split_piece_node(
        &mut self,
        cluster: ClusterId,
        original: NodeId,
        flags: u32,
        sphere: BoundingSphere,
        clip_plane: Plane,
    ) -> NodeId {
        let piece_node = SceneNode {
            id: NodeId(0),
            cluster,
            alive: true,
            name: String::new(),
            raw_kind: 17,
            parent: None,
            flags: flags & 1,
            sphere,
            slots: Vec::new(),
            kind: SceneNodeKind::Instance {
                transform_ref: String::new(),
                target_ref: String::new(),
                transform_node: None,
                target_node: Some(original),
                owner_tag: None,
                hit_switch: None,
                switch_overrides: Vec::new(),
                split_piece: true,
                split_sibling: None,
                clip_plane: Some(clip_plane),
            },
        };
        let orig_has_light = self.node_has_light_in_subtree(original);
        let id = if let Some(slot_idx) = self.free_split_nodes.pop() {
            let id = NodeId(slot_idx);
            let mut reused = piece_node;
            reused.id = id;
            self.nodes[slot_idx as usize] = reused;
            if let Some(vs) = self.visual_spheres.get_mut(slot_idx as usize) {
                *vs = sphere;
            }
            if let Some(hl) = self.has_light_in_subtree.get_mut(slot_idx as usize) {
                *hl = orig_has_light;
            }
            id
        } else {
            let id = NodeId(self.nodes.len() as u32);
            let mut appended = piece_node;
            appended.id = id;
            self.nodes.push(appended);
            self.visual_spheres.push(sphere);
            self.has_light_in_subtree.push(orig_has_light);
            id
        };
        if let Some(cl) = self.clusters.get_mut(cluster.0 as usize)
            && !cl.node_ids.contains(&id)
        {
            cl.node_ids.push(id);
        }
        id
    }

    fn recycle_split_piece(&mut self, piece: NodeId) {
        self.detach_node_inner(piece);
        if let Some(node) = self.nodes.get_mut(piece.0 as usize) {
            node.alive = false;
            node.parent = None;
            node.slots.clear();
            if !self.free_split_nodes.contains(&piece.0) {
                self.free_split_nodes.push(piece.0);
            }
        }
        if let Some(hl) = self.has_light_in_subtree.get_mut(piece.0 as usize) {
            *hl = false;
        }
    }

    // -----------------------------------------------------------------------
    // Child attachment / detachment & BSP/Portal room insertion
    // -----------------------------------------------------------------------

    /// Pushes `child` to the head of `parent`'s `slot` (retail `Buckets_Push` / `VAttach`).
    pub fn attach_child(&mut self, parent: NodeId, slot: usize, child: NodeId) -> bool {
        if parent == child || self.node(parent).is_none() || self.node(child).is_none() {
            return false;
        }
        self.detach_node_inner(child);
        let Some(pnode) = self.node_mut(parent) else {
            return false;
        };
        if pnode.slots.len() <= slot {
            pnode.slots.resize_with(slot + 1, Vec::new);
        }
        pnode.slots[slot].insert(0, child);
        if let Some(cnode) = self.node_mut(child) {
            cnode.parent = Some(parent);
        }
        if self.node_has_light_in_subtree(child) {
            self.mark_ancestors_have_light(parent);
        }
        true
    }

    /// Appends `child` to the tail of `parent`'s `slot` (retail `Sce_LinkChild`).
    pub fn append_child(&mut self, parent: NodeId, slot: usize, child: NodeId) -> bool {
        if parent == child || self.node(parent).is_none() || self.node(child).is_none() {
            return false;
        }
        self.detach_node_inner(child);
        let Some(pnode) = self.node_mut(parent) else {
            return false;
        };
        if pnode.slots.len() <= slot {
            pnode.slots.resize_with(slot + 1, Vec::new);
        }
        pnode.slots[slot].push(child);
        if let Some(cnode) = self.node_mut(child) {
            cnode.parent = Some(parent);
        }
        if self.node_has_light_in_subtree(child) {
            self.mark_ancestors_have_light(parent);
        }
        true
    }

    fn detach_node_inner(&mut self, node: NodeId) -> bool {
        let Some(parent_id) = self.node(node).and_then(|n| n.parent) else {
            return false;
        };
        if let Some(pnode) = self.nodes.get_mut(parent_id.0 as usize) {
            for slot in &mut pnode.slots {
                slot.retain(|&cid| cid != node);
            }
        }
        if let Some(cnode) = self.nodes.get_mut(node.0 as usize) {
            cnode.parent = None;
        }
        true
    }

    /// Detaches `node` from its parent slot (`Node_Remove` + `Sce_5f9720`).
    ///
    /// For `Instance` nodes, also tears down and recycles any BSP/portal `split_sibling`
    /// and clears `clip_plane` so subsequent placements never carry stale clip planes.
    pub fn detach_node(&mut self, node: NodeId) -> bool {
        let was_attached = self.detach_node_inner(node);
        let sibling = match self.node_mut(node).map(|n| &mut n.kind) {
            Some(SceneNodeKind::Instance {
                split_sibling,
                clip_plane,
                ..
            }) => {
                *clip_plane = None;
                split_sibling.take()
            }
            _ => None,
        };
        if let Some(piece) = sibling {
            self.recycle_split_piece(piece);
        }
        was_attached
    }

    /// Inserts a dynamic node into a room (`SceneNode5fcaf0_Pass`, `scene.cpp:2124-2143`).
    ///
    /// Preserves retail semantics:
    /// - When `disable_split` (`g_renderFlags & 0x4000`) is `true`, attaches directly to slot 0.
    /// - When slot 0 is empty and `!disable_split`, returns `false` without attaching.
    /// - Otherwise offers `item` to kind-14 portals in reverse order (`Portal_SplitItem`),
    ///   then all slot-0 children in forward order (`Bsp_SortItem` / `Sce_PassToChildren`),
    ///   falling back to direct `attach_child(room, 0, item)`.
    pub fn insert_into_room(&mut self, room: NodeId, item: NodeId, disable_split: bool) -> bool {
        if self.node(room).is_none() || self.node(item).is_none() {
            return false;
        }
        if disable_split {
            return self.attach_child(room, 0, item);
        }
        let slot0: Vec<NodeId> = match self.node(room).and_then(|r| r.slots.first()) {
            Some(s) if !s.is_empty() => s.clone(),
            _ => return false,
        };
        // First pass: kind-14 portals in reverse order.
        for &child in slot0.iter().rev() {
            if matches!(
                self.node(child).map(|n| &n.kind),
                Some(SceneNodeKind::Portal(_))
            ) {
                self.portal_split_item(child, item, disable_split);
            }
        }
        // Second pass: all slot-0 children in forward order.
        for &child in &slot0 {
            if self.split_test_node(child, item, disable_split, 0) {
                return true;
            }
        }
        self.attach_child(room, 0, item)
    }

    fn split_test_node(
        &mut self,
        node_id: NodeId,
        item: NodeId,
        disable_split: bool,
        depth: usize,
    ) -> bool {
        if depth >= 64 {
            return false;
        }
        let Some(node) = self.node(node_id) else {
            return false;
        };
        match &node.kind {
            SceneNodeKind::PlaneOrder { plane } => {
                let plane = *plane;
                self.bsp_sort_item(node_id, plane, item, disable_split, depth)
            }
            SceneNodeKind::Portal(_) => {
                self.portal_split_item(node_id, item, disable_split);
                false
            }
            SceneNodeKind::Room { .. } => self.insert_into_room(node_id, item, disable_split),
            // Retail `vtbl[7] = SoundSource_Call20`: directly attaches to slot 0 without descending.
            SceneNodeKind::SortedGroup => self.attach_child(node_id, 0, item),
            // Retail `Sce_5f3800`: passes to children ONLY when `target_node` (`ptr56`) is None.
            SceneNodeKind::NamedGroup {
                target_node: None, ..
            } => self.pass_to_children(node_id, 0, item, disable_split, depth),
            // Retail `Sce_5f3ef0`: EnvFog passes to children.
            SceneNodeKind::EnvFog { .. } => {
                self.pass_to_children(node_id, 0, item, disable_split, depth)
            }
            // Retail `Sce_5f3a10`: passes to children only for scoped draw-pass lights (`i140 == 0`).
            SceneNodeKind::Light {
                global_pass: false, ..
            } => self.pass_to_children(node_id, 0, item, disable_split, depth),
            // Retail `Matrix`, `TransformGroup`, `NamedGroup(Some)`, `Switch`, `Lod`, `MidGroup`,
            // and global-pass `Light` bind `Fx4bd530_Zero` (return `false`).
            _ => false,
        }
    }

    fn pass_to_children(
        &mut self,
        parent: NodeId,
        slot: usize,
        item: NodeId,
        disable_split: bool,
        depth: usize,
    ) -> bool {
        let children: Vec<NodeId> = self
            .node(parent)
            .and_then(|n| n.slots.get(slot))
            .cloned()
            .unwrap_or_default();
        for child in children {
            if self.split_test_node(child, item, disable_split, depth + 1) {
                return true;
            }
        }
        self.attach_child(parent, slot, item)
    }

    fn bsp_give(
        &mut self,
        bsp_node: NodeId,
        slot: usize,
        item: NodeId,
        disable_split: bool,
        depth: usize,
    ) {
        let children: Vec<NodeId> = self
            .node(bsp_node)
            .and_then(|n| n.slots.get(slot))
            .cloned()
            .unwrap_or_default();
        for child in children {
            if self.split_test_node(child, item, disable_split, depth + 1) {
                return;
            }
        }
        self.attach_child(bsp_node, slot, item);
    }

    /// Retail `Bsp_SortItem` (`src/engine/scene.cpp:3067-3121`).
    fn bsp_sort_item(
        &mut self,
        bsp_node: NodeId,
        plane: Plane,
        item: NodeId,
        disable_split: bool,
        depth: usize,
    ) -> bool {
        let Some(item_node) = self.node(item) else {
            return false;
        };
        let world_center = node_world_pos(self, item);
        let radius = item_node.sphere.radius;
        let p = plane.normal;
        let pd = f64::from(plane.d);
        let dist = f64::from(p.z) * f64::from(world_center.z)
            + f64::from(p.y) * f64::from(world_center.y)
            + f64::from(p.x) * f64::from(world_center.x)
            + pd;

        let side;
        let other;
        if dist - f64::from(radius) > 0.0 {
            side = 0;
        } else if dist + f64::from(radius) < 0.0 {
            side = 2;
        } else if disable_split {
            side = 0;
        } else {
            if dist > 0.0 {
                side = 0;
                other = 2;
            } else {
                side = 2;
                other = 0;
            }
            let can_split = matches!(
                self.node(item).map(|n| &n.kind),
                Some(SceneNodeKind::Instance {
                    split_piece: false,
                    split_sibling: None,
                    ..
                })
            );
            if can_split && f64::from(radius) > dist.abs() {
                let (cluster, flags) = match self.node(item) {
                    Some(n) => (n.cluster, n.flags),
                    None => return false,
                };
                let neg = Plane::new(Vec3::new(-p.x, -p.y, -p.z), -plane.d);
                let (piece_plane, orig_plane) = if other == 2 {
                    (neg, plane)
                } else {
                    (plane, neg)
                };
                let piece_sphere = BoundingSphere::new(world_center, radius);
                let piece =
                    self.alloc_split_piece_node(cluster, item, flags, piece_sphere, piece_plane);
                if let Some(SceneNodeKind::Instance {
                    split_sibling,
                    clip_plane,
                    ..
                }) = self.node_mut(item).map(|n| &mut n.kind)
                {
                    *split_sibling = Some(piece);
                    *clip_plane = Some(orig_plane);
                }
                self.bsp_give(bsp_node, other, piece, disable_split, depth);
            }
        }
        self.bsp_give(bsp_node, side, item, disable_split, depth);
        true
    }

    /// Retail `Portal_SplitItem` (`src/engine/scene.cpp:3402-3434`).
    fn portal_split_item(&mut self, portal_id: NodeId, item: NodeId, disable_split: bool) {
        if disable_split {
            return;
        }
        let (target_room, normal, pt, reach) = match self.node(portal_id).map(|n| &n.kind) {
            Some(SceneNodeKind::Portal(p)) => match p.resolved_target {
                Some(t) => (t, p.normal, p.corners[0], p.corners[2]),
                None => return,
            },
            _ => return,
        };
        let (cluster, flags, radius) = match self.node(item) {
            Some(n) => match n.kind {
                SceneNodeKind::Instance {
                    split_piece: false,
                    split_sibling: None,
                    ..
                } => (n.cluster, n.flags, n.sphere.radius),
                _ => return,
            },
            None => return,
        };
        let center = node_world_pos(self, item);
        let d0 = (-f64::from(pt.y) * f64::from(normal.y) + -f64::from(pt.z) * f64::from(normal.z))
            + -f64::from(pt.x) * f64::from(normal.x);
        let dist = f64::from(normal.z) * f64::from(center.z)
            + f64::from(normal.y) * f64::from(center.y)
            + f64::from(normal.x) * f64::from(center.x)
            + d0;
        if f64::from(radius) < dist.abs() {
            return;
        }
        let qz = (dist * f64::from(normal.z)) as f32;
        let qy = (dist * f64::from(normal.y)) as f32;
        let qx = dist * f64::from(normal.x);
        let pz = (f64::from(center.z) - f64::from(qz)) as f32;
        let py = (f64::from(center.y) - f64::from(qy)) as f32;
        let px = (f64::from(center.x) - qx) as f32;
        if !near3(px, pt.x, reach.x) || !near3(py, pt.y, reach.y) || !near3(pz, pt.z, reach.z) {
            return;
        }
        let front = Plane::new(normal, d0 as f32);
        let back = Plane::new(Vec3::new(-normal.x, -normal.y, -normal.z), (-d0) as f32);
        let piece_sphere = BoundingSphere::new(center, radius);
        let piece = self.alloc_split_piece_node(cluster, item, flags, piece_sphere, front);
        if let Some(SceneNodeKind::Instance {
            split_sibling,
            clip_plane,
            ..
        }) = self.node_mut(item).map(|n| &mut n.kind)
        {
            *split_sibling = Some(piece);
            *clip_plane = Some(back);
        }
        self.split_test_node(target_room, piece, disable_split, 0);
    }

    /// Relocates a dynamic instance node (`PlaceWorldRelink` / `SceneObj_SetPlace`).
    ///
    /// When `out_of_world` is `true`, detaches the node and tears down any split sibling.
    /// Otherwise updates its transform matrix (advancing or snapping `DynamicPoseSlot`),
    /// detaches from its old parent, and inserts into `room` via [`Self::insert_into_room`].
    pub fn place_world_relink(
        &mut self,
        node: NodeId,
        room: Option<NodeId>,
        mat: Mat3x4,
        out_of_world: bool,
        disable_split: bool,
        snap_pose: bool,
    ) -> bool {
        if self.node(node).is_none() {
            return false;
        }
        if out_of_world {
            self.detach_node(node);
            return true;
        }
        let was_detached = self.node(node).and_then(|n| n.parent).is_none();
        self.apply_matrix(
            node,
            mat,
            MatrixApplyMode::Overwrite,
            snap_pose || was_detached,
        );
        self.detach_node(node);
        if let Some(r) = room {
            self.insert_into_room(r, node, disable_split)
        } else {
            true
        }
    }

    // -----------------------------------------------------------------------
    // Runtime node mutations: matrices, switches, flags, lights, pending reap
    // -----------------------------------------------------------------------

    /// Resolves `Instance` nodes to their bound `Matrix` node (`Bridge_ResolveMatrixNode`).
    #[must_use]
    pub fn resolve_matrix_node(&self, node: NodeId) -> Option<NodeId> {
        let n = self.node(node)?;
        match &n.kind {
            SceneNodeKind::Instance { transform_node, .. } => *transform_node,
            SceneNodeKind::Matrix { .. } => Some(node),
            _ => None,
        }
    }

    /// Reads the current local matrix of a `Matrix` (or `Instance`'s `Matrix`) node.
    #[must_use]
    pub fn node_local_matrix(&self, node: NodeId) -> Option<Mat3x4> {
        let mat_id = self.resolve_matrix_node(node)?;
        match &self.node(mat_id)?.kind {
            SceneNodeKind::Matrix { pose, .. } => Some(pose.curr),
            _ => None,
        }
    }

    /// Begins a new fixed simulation tick for [`DynamicPoseSlot`] interpolation.
    ///
    /// Snaps `pose.prev = pose.curr` on every dynamic `Matrix` node mutated during the prior tick
    /// (`O(K)` in mutated nodes, zero full-graph scan), so nodes that stop moving have `prev == curr`
    /// and nodes written multiple times within one tick retain their true start-of-tick `prev`.
    pub fn begin_sim_tick(&mut self) {
        self.pose_tick_active = true;
        let mut dirty = std::mem::take(&mut self.dirty_pose_nodes);
        for &id in &dirty {
            if let Some(SceneNodeKind::Matrix { pose, .. }) = self.node_mut(id).map(|n| &mut n.kind)
            {
                pose.prev = pose.curr;
            }
        }
        dirty.clear();
        self.dirty_pose_nodes = dirty;
    }

    /// Snaps `pose.prev = pose.curr` on **all** live `Matrix` nodes and clears dirty tracking.
    ///
    /// Called on world boot, save load, or reset so pre-tick placements (e.g. `place_world_relink`
    /// before the first [`Self::begin_sim_tick`]) never interpolate from the origin.
    pub fn snap_dynamic_poses(&mut self) {
        self.dirty_pose_nodes.clear();
        for node in &mut self.nodes {
            if !node.alive {
                continue;
            }
            if let SceneNodeKind::Matrix { pose, .. } = &mut node.kind {
                pose.prev = pose.curr;
            }
        }
    }

    /// Applies a matrix update (`Node_ApplyMatrix`, `scene.cpp:193-201`) while preserving
    /// `(prev, curr)` [`DynamicPoseSlot`] interpolation discipline.
    pub fn apply_matrix(
        &mut self,
        node: NodeId,
        mat: Mat3x4,
        mode: MatrixApplyMode,
        snap_pose: bool,
    ) -> bool {
        let Some(mat_id) = self.resolve_matrix_node(node) else {
            return false;
        };
        let tick_active = self.pose_tick_active;
        let Some(SceneNodeKind::Matrix { pose, .. }) = self.node_mut(mat_id).map(|n| &mut n.kind)
        else {
            return false;
        };
        let mut next = pose.curr;
        match mode {
            MatrixApplyMode::Overwrite => next = mat,
            MatrixApplyMode::PreMultiply => next.pre_multiply(&mat),
            MatrixApplyMode::PostMultiply => next.transform_in_place(&mat),
        }
        if snap_pose {
            pose.snap(next);
        } else if tick_active {
            pose.curr = next;
            self.dirty_pose_nodes.push(mat_id);
        } else {
            pose.advance(next);
        }
        true
    }

    /// Selects active child slot on a `Switch` node (`Switch_Select`, `framework.cpp:328-334`).
    pub fn select_switch(&mut self, node: NodeId, index: i32) -> bool {
        let Some(n) = self.node_mut(node) else {
            return false;
        };
        let slot_count = n.slots.len() as i32;
        if let SceneNodeKind::Switch { active_slot, .. } = &mut n.kind
            && index >= 0
            && index < slot_count
        {
            *active_slot = index;
            return true;
        }
        false
    }

    /// Restores a previously captured `Switch` slot (`-1` or `0..slot_count`),
    /// allowing read-only presentation passes to roll back unset (`-1`) switches losslessly.
    pub fn restore_switch_slot(&mut self, node: NodeId, slot: i32) -> bool {
        let Some(n) = self.node_mut(node) else {
            return false;
        };
        let slot_count = n.slots.len() as i32;
        if let SceneNodeKind::Switch { active_slot, .. } = &mut n.kind
            && (slot == -1 || (slot >= 0 && slot < slot_count))
        {
            *active_slot = slot;
            return true;
        }
        false
    }

    /// Returns a `Switch` node's own selected slot index (`Switch_Selected`), or `-1`.
    #[must_use]
    pub fn selected_switch(&self, node: NodeId) -> i32 {
        match self.node(node).map(|n| &n.kind) {
            Some(SceneNodeKind::Switch { active_slot, .. }) => *active_slot,
            _ => -1,
        }
    }

    /// Resolves effective switch slot including `refer_*` indirection (`Sce_CurrentSlot`).
    #[must_use]
    pub fn effective_switch_slot(&self, node: NodeId) -> Option<usize> {
        let n = self.node(node)?;
        let SceneNodeKind::Switch {
            active_slot,
            refer_node,
            ..
        } = &n.kind
        else {
            return None;
        };
        let raw = if let Some(rnode) = refer_node
            && let Some(SceneNodeKind::Switch {
                active_slot: ref_slot,
                ..
            }) = self.node(*rnode).map(|rn| &rn.kind)
        {
            *ref_slot
        } else {
            *active_slot
        };
        if raw < 0 {
            return None;
        }
        let idx = raw as usize;
        if idx < n.slots.len() { Some(idx) } else { None }
    }

    /// Sets or clears hidden flag bit 0 (`flags40 & 1`).
    pub fn set_node_hidden(&mut self, node: NodeId, hidden: bool) -> bool {
        let Some(n) = self.node_mut(node) else {
            return false;
        };
        if hidden {
            n.flags |= 1;
        } else {
            n.flags &= !1;
        }
        true
    }

    /// Returns whether hidden flag bit 0 is set.
    #[must_use]
    pub fn is_node_hidden(&self, node: NodeId) -> bool {
        self.node(node).is_some_and(SceneNode::is_hidden)
    }

    /// Marks a node with pending-delete flag bit 2 (`flags40 & 4`, `Sce_VisitChain`).
    pub fn mark_pending_delete(&mut self, node: NodeId) -> bool {
        let Some(n) = self.node_mut(node) else {
            return false;
        };
        n.flags |= 4;
        true
    }

    /// Walks `root` and destroys any descendant marked with pending-delete bit 2 (`Sce_VisitChain`).
    pub fn reap_pending_deletes(&mut self, root: NodeId) -> usize {
        let mut to_reap = Vec::new();
        self.collect_pending_deletes(root, &mut to_reap, 0);
        let mut count = 0;
        for id in to_reap {
            if self.destroy_dynamic_node(id) {
                count += 1;
            }
        }
        count
    }

    fn collect_pending_deletes(&self, node_id: NodeId, out: &mut Vec<NodeId>, depth: usize) {
        if depth >= 128 {
            return;
        }
        let Some(node) = self.node(node_id) else {
            return;
        };
        if (node.flags & 4) != 0 {
            out.push(node_id);
            return;
        }
        for slot in &node.slots {
            for &child in slot {
                self.collect_pending_deletes(child, out, depth + 1);
            }
        }
    }

    /// Sets RGB intensity (`SceLightNode::f108[0..3]` / `extra`) on a `Light` node.
    pub fn set_light_color(&mut self, node: NodeId, rgb: [f32; 3]) -> bool {
        let Some(SceneNodeKind::Light { extra, .. }) = self.node_mut(node).map(|n| &mut n.kind)
        else {
            return false;
        };
        *extra = rgb;
        true
    }

    /// Reads RGB intensity (`extra[0..3]`) from a `Light` node.
    #[must_use]
    pub fn light_color(&self, node: NodeId) -> Option<[f32; 3]> {
        match self.node(node)?.kind {
            SceneNodeKind::Light { extra, .. } => Some(extra),
            _ => None,
        }
    }

    /// Sets opacity (`SceLightNode::color84[3]` / `color[3]`) on a `Light` node.
    pub fn set_light_alpha(&mut self, node: NodeId, alpha: f32) -> bool {
        let Some(SceneNodeKind::Light { color, .. }) = self.node_mut(node).map(|n| &mut n.kind)
        else {
            return false;
        };
        color[3] = alpha;
        true
    }

    /// Reads opacity (`color[3]`) from a `Light` node.
    #[must_use]
    pub fn light_alpha(&self, node: NodeId) -> Option<f32> {
        match self.node(node)?.kind {
            SceneNodeKind::Light { color, .. } => Some(color[3]),
            _ => None,
        }
    }

    // -----------------------------------------------------------------------
    // Room-transition lookup & retail-exact Probe_Walk
    // -----------------------------------------------------------------------

    /// Tests whether moving `from -> to` crosses a room portal (`Query_HitObject`).
    #[must_use]
    pub fn query_room_transition(
        &self,
        room: NodeId,
        from: Vec3,
        to: Vec3,
        terrain: Option<&dyn TerrainCollisionHook>,
    ) -> Option<NodeId> {
        let mut q = SpatialQuery::new(from, to, 0.0);
        let flags = cast_ray_node(self, room, QueryFlags(0), &mut q, terrain);
        if (flags & 2) != 0 {
            return q.hit.hit_room;
        }
        None
    }

    /// Tests room transition and reports out-of-world cross-cluster portals (`Obj_Lookup4e5b22`).
    ///
    /// Note: when a cross-cluster portal's target cluster is not loaded (`resolved_target == None`),
    /// retail `SceneNode5fc2c0_Test` / `face_ray_hit` populates `hit.hit_name` (`"<room>::<obj>"`)
    /// and returns `0` (not bit 2), so `hit_name` is inspected after the `(flags & 2)` check.
    #[must_use]
    pub fn lookup_room_with_flag(
        &self,
        room: NodeId,
        from: Vec3,
        to: Vec3,
        terrain: Option<&dyn TerrainCollisionHook>,
    ) -> (Option<NodeId>, bool) {
        let mut q = SpatialQuery::new(from, to, 0.0);
        let flags = cast_ray_node(self, room, QueryFlags(0), &mut q, terrain);
        if (flags & 2) != 0 {
            return (q.hit.hit_room, false);
        }
        if !q.hit.hit_name.is_empty() {
            if let Some((_, obj)) = q.hit.hit_name.split_once("::")
                && let Some(found) = self.find_by_name(obj)
            {
                return (Some(found), false);
            }
            return (None, true);
        }
        (None, false)
    }

    /// Retail-exact `Probe_Walk` (`src/engine/framework.cpp:4787-4836`).
    ///
    /// Dispatches strictly on retail in-memory node kinds:
    /// - `TransformGroup` (4): transforms `pos` by `inv(world_node)` and walks slot 0.
    /// - `NamedGroup` (5), `Room` (15), `Light` (21): walks slot 0.
    /// - `PlaneOrder` (7): walks slots `0` and `1` ONLY (not slot `2`).
    /// - `VolumeSplit` (8): walks slot `0` if `volume_contains(pos)` else slot `1`.
    /// - `Trigger` (9): emits `info` if `volume_contains(pos)`.
    /// - `Instance` (17): skips ONLY when `(flags & 8) != 0` (does NOT check `flags & 1`),
    ///   transforms `pos` by `inv(transform_node)` and recurses into `target_node`.
    /// - `Switch` (18): walks effective slot (including `refer_node`).
    #[must_use]
    pub fn probe_walk(&self, root: NodeId, pos: Vec3) -> Vec<B3dInts3> {
        let mut hits = Vec::new();
        self.probe_walk_inner(root, pos, None, &mut hits, 0);
        hits
    }

    fn probe_walk_inner(
        &self,
        node_id: NodeId,
        pos: Vec3,
        switch_inst: Option<NodeId>,
        out: &mut Vec<B3dInts3>,
        depth: usize,
    ) {
        if depth >= 128 {
            return;
        }
        let Some(node) = self.node(node_id) else {
            return;
        };
        match &node.kind {
            SceneNodeKind::TransformGroup { world_node, .. } => {
                let local_pos = match world_node {
                    Some(wn) => {
                        let (m, _) = node_world_matrix(self, *wn);
                        pos.transform_point(&m.inverse())
                    }
                    None => pos,
                };
                self.probe_walk_slot(node, 0, local_pos, switch_inst, out, depth);
            }
            SceneNodeKind::NamedGroup { .. }
            | SceneNodeKind::Room { .. }
            | SceneNodeKind::Light { .. } => {
                self.probe_walk_slot(node, 0, pos, switch_inst, out, depth);
            }
            SceneNodeKind::PlaneOrder { .. } => {
                self.probe_walk_slot(node, 0, pos, switch_inst, out, depth);
                self.probe_walk_slot(node, 1, pos, switch_inst, out, depth);
            }
            SceneNodeKind::VolumeSplit { shape } => {
                // Deviation DEV-021: retail standalone "Справка" kiosks (`ENV/{ad,aj,am,aq,ar,au,ba,bb,bd,cb,ce,dc}.b3d`)
                // wrap `info_00` (`a == 19`) in a `kind = 10` `SphereInside` with `radius = 1250.0` (squared-units export
                // bug vs `Volume_Contains` Euclidean distance), causing town orders to pop up anywhere inside the room.
                let inside = if let crate::graph::SceneShape::SphereInside { center, radius } =
                    shape
                    && *radius > 100.0
                    && self.is_town_board_only_slot0(node)
                {
                    volume_contains(
                        &crate::graph::SceneShape::SphereInside {
                            center: *center,
                            radius: 15.0,
                        },
                        pos,
                    )
                } else {
                    volume_contains(shape, pos)
                };
                let slot = usize::from(!inside);
                self.probe_walk_slot(node, slot, pos, switch_inst, out, depth);
            }
            SceneNodeKind::Trigger { shape, info } => {
                if volume_contains(shape, pos) {
                    out.push(info.clone());
                }
            }
            SceneNodeKind::Instance {
                transform_node,
                target_node,
                switch_overrides,
                ..
            } => {
                if (node.flags & 8) != 0 {
                    return;
                }
                let local_pos = match transform_node {
                    Some(tn) => {
                        let (m, _) = node_world_matrix(self, *tn);
                        pos.transform_point(&m.inverse())
                    }
                    None => pos,
                };
                let next_inst = if switch_overrides.is_empty() {
                    switch_inst
                } else {
                    Some(node_id)
                };
                if let Some(target) = *target_node {
                    self.probe_walk_inner(target, local_pos, next_inst, out, depth + 1);
                }
            }
            SceneNodeKind::Switch { refer_node, .. } => {
                let slot_opt = if let Some(ov) =
                    self.resolve_instance_switch_override(switch_inst, node_id, *refer_node)
                {
                    usize::try_from(ov).ok()
                } else {
                    self.effective_switch_slot(node_id)
                };
                if let Some(slot) = slot_opt {
                    self.probe_walk_slot(node, slot, pos, switch_inst, out, depth);
                }
            }
            _ => {}
        }
    }

    fn is_town_board_only_slot0(&self, node: &SceneNode) -> bool {
        let Some(children) = node.slots.first() else {
            return false;
        };
        !children.is_empty()
            && children.iter().all(|&cid| {
                matches!(
                    self.node(cid).map(|n| &n.kind),
                    Some(SceneNodeKind::Trigger { info, .. }) if info.a == 19
                )
            })
    }

    fn probe_walk_slot(
        &self,
        node: &SceneNode,
        slot: usize,
        pos: Vec3,
        switch_inst: Option<NodeId>,
        out: &mut Vec<B3dInts3>,
        depth: usize,
    ) {
        if let Some(children) = node.slots.get(slot) {
            for &child in children {
                self.probe_walk_inner(child, pos, switch_inst, out, depth + 1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restore_switch_slot_restores_unset_and_valid_slots() {
        let mut g = SceneGraph::new();
        let cluster = ClusterId(0);
        let sw = g.insert_node(SceneNode {
            id: NodeId(0),
            cluster,
            alive: true,
            name: "sw".to_owned(),
            raw_kind: 18,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::default(),
            slots: vec![Vec::new(), Vec::new()],
            kind: SceneNodeKind::Switch {
                active_slot: -1,
                refer_target: None,
                refer_node: None,
            },
        });
        assert!(g.select_switch(sw, 1));
        assert_eq!(g.effective_switch_slot(sw), Some(1));
        assert!(g.restore_switch_slot(sw, -1));
        assert_eq!(g.effective_switch_slot(sw), None);
        assert!(!g.restore_switch_slot(sw, 2));
        assert!(!g.restore_switch_slot(sw, -2));
    }

    #[test]
    fn per_instance_switch_overrides_isolate_shared_prototype_in_probe_walk() {
        let mut g = SceneGraph::new();
        let cluster = ClusterId(0);
        let trig = g.insert_node(SceneNode {
            id: NodeId(0),
            cluster,
            alive: true,
            name: "benzo_event".to_owned(),
            raw_kind: 13,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::default(),
            slots: Vec::new(),
            kind: SceneNodeKind::Trigger {
                shape: crate::graph::SceneShape::SphereInside {
                    center: Vec3::ZERO,
                    radius: 10.0,
                },
                info: B3dInts3 {
                    a: 14,
                    b: 0,
                    values: Vec::new(),
                },
            },
        });
        let sw = g.insert_node(SceneNode {
            id: NodeId(0),
            cluster,
            alive: true,
            name: "BenzoKey".to_owned(),
            raw_kind: 21,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::default(),
            slots: vec![vec![trig], Vec::new()],
            kind: SceneNodeKind::Switch {
                active_slot: 0,
                refer_target: None,
                refer_node: None,
            },
        });
        let (inst_a, _) = g.spawn_dynamic_instance(
            cluster,
            "anmobj0004021",
            Mat3x4::IDENTITY,
            Some(sw),
            BoundingSphere::default(),
            None,
        );
        let (inst_b, _) = g.spawn_dynamic_instance(
            cluster,
            "anmobj0004022",
            Mat3x4::IDENTITY,
            Some(sw),
            BoundingSphere::default(),
            None,
        );
        // Destroy only inst_a (`BenzoKey -> 1`); inst_b stays intact (`BenzoKey == 0`).
        g.set_instance_switch_overrides(inst_a, vec![(sw, 1)]);
        assert!(g.probe_walk(inst_a, Vec3::ZERO).is_empty());
        let hits_b = g.probe_walk(inst_b, Vec3::ZERO);
        assert_eq!(hits_b.len(), 1);
        assert_eq!(hits_b[0].a, 14);

        // Also cover `query_sharp_points`, `cast_ray_node` (`hit_switch` precedence),
        // `collect_visible` (`collect_global_lights`), and `set_light_enabled`.
        let sharp = g.insert_node(SceneNode {
            id: NodeId(0),
            cluster,
            alive: true,
            name: "sharp_benzo_0".to_owned(),
            raw_kind: 20,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::ZERO, 2.0),
            slots: Vec::new(),
            kind: SceneNodeKind::Trigger {
                shape: crate::graph::SceneShape::WallChain(vec![Vec3::ZERO]),
                info: B3dInts3 {
                    a: 1,
                    b: 45,
                    values: vec![3.0_f32.to_bits() as i32, 0x0003_0002, 0],
                },
            },
        });
        let light = g.spawn_dynamic_light(
            cluster,
            "lamp_benzo1",
            openkor_formats::b3d::B3dLightKind::Point,
            Vec3::ZERO,
            Vec3::new(0.0, 0.0, -1.0),
            [1.0; 4],
            [0.0, 20.0, 0.0],
            true,
        );
        let floor_poly = g.insert_node(SceneNode {
            id: NodeId(0),
            cluster,
            alive: true,
            name: "pump_hit".to_owned(),
            raw_kind: 20,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::ZERO, 5.0),
            slots: Vec::new(),
            kind: SceneNodeKind::Trigger {
                shape: crate::graph::SceneShape::SphereInside {
                    center: Vec3::ZERO,
                    radius: 2.0,
                },
                info: B3dInts3::default(),
            },
        });
        g.node_mut(sw).unwrap().slots[0].extend([sharp, light, floor_poly]);

        // `query_sharp_points`: inst_a (`BenzoKey -> 1`) returns none; inst_b (`0`) returns sharp.
        assert!(g.query_sharp_points(inst_a, Vec3::ZERO, 5.0).is_empty());
        assert_eq!(g.query_sharp_points(inst_b, Vec3::ZERO, 5.0).len(), 1);

        // `cast_ray_node`: inst_a skips slot 0 via `switch_overrides`, unless `hit_switch` overrides back to 0.
        let mut q_a = crate::spatial::SpatialQuery::new(
            Vec3::new(0.0, 0.0, 4.0),
            Vec3::new(0.0, 0.0, 0.0),
            0.0,
        );
        assert_eq!(
            crate::spatial::cast_ray_node(
                &g,
                inst_a,
                crate::spatial::QueryFlags(
                    crate::spatial::QueryFlags::HIT_DYNAMIC
                        | crate::spatial::QueryFlags::PROXY_INSIDE
                ),
                &mut q_a,
                None,
            ),
            0
        );
        g.set_instance_hit_switch(inst_a, Some((sw, 0)));
        let mut q_a2 = crate::spatial::SpatialQuery::new(
            Vec3::new(0.0, 0.0, 4.0),
            Vec3::new(0.0, 0.0, 0.0),
            0.0,
        );
        assert_ne!(
            crate::spatial::cast_ray_node(
                &g,
                inst_a,
                crate::spatial::QueryFlags(
                    crate::spatial::QueryFlags::HIT_DYNAMIC
                        | crate::spatial::QueryFlags::PROXY_INSIDE
                ),
                &mut q_a2,
                None,
            ),
            0
        );

        // `collect_visible` (`collect_global_lights`) + `set_light_enabled`:
        let cam = crate::visibility::VisibilityCamera::default();
        assert!(
            crate::visibility::collect_visible(&g, inst_a, &cam)
                .global_lights
                .is_empty()
        );
        assert_eq!(
            crate::visibility::collect_visible(&g, inst_b, &cam)
                .global_lights
                .len(),
            1
        );
        g.set_light_enabled(light, false);
        assert!(
            crate::visibility::collect_visible(&g, inst_b, &cam)
                .global_lights
                .is_empty()
        );
    }

    #[test]
    fn refer_glass_key_follows_glass_key_after_resolve_links() {
        let mut g = SceneGraph::new();
        let cluster = ClusterId(0);
        let glass_key = g.insert_node(SceneNode {
            id: NodeId(0),
            cluster,
            alive: true,
            name: "GlassKey".to_owned(),
            raw_kind: 21,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::default(),
            slots: vec![Vec::new(), Vec::new()],
            kind: SceneNodeKind::Switch {
                active_slot: 0,
                refer_target: None,
                refer_node: None,
            },
        });
        let refer = g.insert_node(SceneNode {
            id: NodeId(0),
            cluster,
            alive: true,
            name: "refer_GlassKey".to_owned(),
            raw_kind: 21,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::default(),
            slots: vec![Vec::new(), Vec::new()],
            kind: SceneNodeKind::Switch {
                // Matches retail CABINES.B3D `Glass2`/`Glass2B`/`Glass3` (`init_idx = 1`):
                // must still follow `GlassKey` (0 when dry, 1 when raining) after `resolve_links`.
                active_slot: 1,
                refer_target: Some("GlassKey".to_owned()),
                refer_node: None,
            },
        });
        g.resolve_links();
        assert_eq!(g.effective_switch_slot(refer), Some(0));
        assert!(g.select_switch(glass_key, 1));
        assert_eq!(g.effective_switch_slot(refer), Some(1));
        assert!(g.select_switch(glass_key, 0));
        assert_eq!(g.effective_switch_slot(refer), Some(0));
    }

    #[test]
    fn town_board_oversized_sphere_clamped_while_other_triggers_preserved() {
        let mut g = SceneGraph::new();
        let cluster = ClusterId(0);
        let make_trigger = |g: &mut SceneGraph, name: &str, a: i32, b: i32| {
            g.insert_node(SceneNode {
                id: NodeId(0),
                cluster,
                alive: true,
                name: name.to_owned(),
                raw_kind: 13,
                parent: None,
                flags: 0,
                sphere: BoundingSphere::default(),
                slots: Vec::new(),
                kind: SceneNodeKind::Trigger {
                    shape: crate::graph::SceneShape::Point,
                    info: B3dInts3 {
                        a,
                        b,
                        values: Vec::new(),
                    },
                },
            })
        };
        let make_sphere_split = |g: &mut SceneGraph, child: NodeId, radius: f32| {
            g.insert_node(SceneNode {
                id: NodeId(0),
                cluster,
                alive: true,
                name: String::new(),
                raw_kind: 10,
                parent: None,
                flags: 0,
                sphere: BoundingSphere::default(),
                slots: vec![vec![child], Vec::new()],
                kind: SceneNodeKind::VolumeSplit {
                    shape: crate::graph::SceneShape::SphereInside {
                        center: Vec3::ZERO,
                        radius,
                    },
                },
            })
        };

        // Standalone "Справка" (`a == 19`) with retail 1250.0 sphere clamps to 15.0 m (DEV-021).
        let info_trig = make_trigger(&mut g, "info_00", 19, 1);
        let info_split = make_sphere_split(&mut g, info_trig, 1250.0);
        assert_eq!(g.probe_walk(info_split, Vec3::new(10.0, 0.0, 0.0)).len(), 1);
        assert!(
            g.probe_walk(info_split, Vec3::new(25.0, 0.0, 0.0))
                .is_empty()
        );

        // Non-19 triggers (e.g. spike strip `a == 31`) retain exact retail 1300.0 sphere behavior.
        let spike_trig = make_trigger(&mut g, "", 31, 2350);
        let spike_split = make_sphere_split(&mut g, spike_trig, 1300.0);
        assert_eq!(
            g.probe_walk(spike_split, Vec3::new(500.0, 0.0, 0.0)).len(),
            1
        );
    }

    #[test]
    fn unmount_and_destroy_reclaim_heap_payloads_and_keep_stale_handles_dead() {
        let mut g = SceneGraph::new();
        let c1 = g.add_empty_cluster("ap");
        let mesh = g.insert_node(SceneNode {
            id: NodeId(0),
            cluster: c1,
            alive: true,
            name: "HeavyRoadMesh".into(),
            raw_kind: 8,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::default(),
            slots: vec![Vec::new()],
            kind: SceneNodeKind::PointCloud {
                points: vec![(Vec3::ZERO, 1); 256],
            },
        });
        let dyn_mat = g.spawn_dynamic_matrix(c1, "DynCarMat", Mat3x4::IDENTITY, MatrixMode::Local);
        g.begin_sim_tick();
        g.apply_matrix(dyn_mat, Mat3x4::IDENTITY, MatrixApplyMode::Overwrite, false);
        assert!(!g.dirty_pose_nodes.is_empty());

        // Destroy dynamic node: payload dropped, dirty_pose_nodes pruned, handle stays dead.
        assert!(g.destroy_dynamic_node(dyn_mat));
        assert!(g.node(dyn_mat).is_none());
        assert!(!g.dirty_pose_nodes.contains(&dyn_mat));
        assert!(matches!(
            g.nodes[dyn_mat.0 as usize].kind,
            SceneNodeKind::SortedGroup
        ));
        assert!(g.nodes[dyn_mat.0 as usize].name.is_empty());

        // Unmount cluster: cluster collections and remaining node payloads dropped.
        assert!(g.unmount_cluster(c1));
        assert!(g.cluster(c1).is_none());
        assert!(g.clusters[c1.0 as usize].node_ids.is_empty());
        assert!(g.clusters[c1.0 as usize].materials.is_empty());
        assert!(matches!(
            g.nodes[mesh.0 as usize].kind,
            SceneNodeKind::SortedGroup
        ));
        assert!(g.nodes[mesh.0 as usize].name.is_empty());

        // Mounting another cluster must NOT recycle `mesh` or `dyn_mat` (no ABA corruption).
        let c2 = g.add_empty_cluster("aa");
        let fresh = g.spawn_dynamic_matrix(c2, "NewMat", Mat3x4::IDENTITY, MatrixMode::Local);
        assert_ne!(fresh, mesh);
        assert_ne!(fresh, dyn_mat);
        assert!(g.node(mesh).is_none());
        assert!(g.node(dyn_mat).is_none());
    }
}
