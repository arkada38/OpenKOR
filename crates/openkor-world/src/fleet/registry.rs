use crate::host::{HostNodeHandle, SceneHost, SceneQueryHit};
use crate::ids::{MoverId, ObjectId};
use crate::object_ids::{
    FrameValidity, ObjectIdPool, SpinStatus, check_frame_validity, check_point_xy_out_of_box,
    compute_frame, compute_spin,
};
use crate::{arr3, lt_or_unordered, v3};
use openkor_math::{Mat3x4, Vec3};
use openkor_physics::collision_solver::CollisionSolverMode;
use std::collections::BTreeMap;

use super::types::{
    AXIS_UP, AXIS_Z, CarCollisionSlots, MAX_ITEM_SPEED, MAX_WILD_SPIN, MOVING_PRIORITY_LIMIT,
    MoverKind, MovingBodyState, RaceResetState, SLOT_DIST_INIT, SpawnMoverParams,
    raw_world_to_local_spin,
};

/// Retail `SceneObj_SetPosition` fall-floor threshold (`-2000.0f`, `0xC4FA0000`).
const POSITION_RESET_THRESHOLD: f32 = f32::from_bits(0xC4FA_0000);
const AHEAD_OFFSET_DIST: f64 = 1000.0;

#[derive(Debug, Clone)]
struct MoverSlot {
    generation: u32,
    body: Option<MovingBodyState>,
}

/// Owned deterministic registry of all active `MovingItem`/`MovingBody`/`Scenery`
/// entities inside [`crate::truck_world::TruckCore`].
#[derive(Debug, Clone, Default)]
pub struct MoverFleet {
    slots: BTreeMap<u32, MoverSlot>,
    free_indices: Vec<u32>,
    next_index: u32,
    /// Insertion-ordered active list; reverse iteration reproduces retail
    /// `ListItem_FromNode(g_movingList)` -> `ListItem_PrevObj`.
    active_order: Vec<MoverId>,
    pub collision_slots: CarCollisionSlots,
    pub race: RaceResetState,
    /// Deferred `Box_ReceiveHit` -> vcall 41 (`Car_Hit`) dispatches for `VehicleBody` targets.
    pub(super) pending_vehicle_hits: Vec<(MoverId, Vec3, Vec3)>,
    /// Deferred vcall 35 (`Car_54c8d0` -> `CabFleet::put_down`/`place_at`) targets updated by `set_position_v35`.
    dirty_vehicle_pos: Vec<(MoverId, HostNodeHandle, Mat3x4, u32)>,
    /// Deferred vcall 36 (`Car_NamePart` -> `CabFleet::set_position`) targets updated by `set_velocity`.
    dirty_vehicle_vel: Vec<MoverId>,
    /// Deferred vcall 37 (`Car_SetSpin` -> `CabFleet::set_velocity`) targets updated by `set_spin`/`set_world_spin`.
    dirty_vehicle_spin: Vec<MoverId>,
    /// Active collision solver backend (`Classic` retail parity by default; `Modern` DEV-049 opt-in).
    // Deviation DEV-049: runtime-selectable modern convex-hull collision solver mode.
    collision_solver: CollisionSolverMode,
}

impl MoverFleet {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the active collision solver mode (`Classic` by default).
    #[must_use]
    pub const fn collision_solver(&self) -> CollisionSolverMode {
        self.collision_solver
    }

    /// Sets the active collision solver mode (`Classic` or `Modern`).
    pub fn set_collision_solver(&mut self, mode: CollisionSolverMode) {
        self.collision_solver = mode;
    }

    /// Marks every active mover's lazy `Modern` convex hull cache dirty (e.g. after `.pl1` load).
    pub fn invalidate_all_modern_hulls(&mut self) {
        for slot in self.slots.values_mut() {
            if let Some(body) = slot.body.as_mut() {
                body.invalidate_modern_hull();
            }
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.active_order.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.active_order.is_empty()
    }

    /// Iterates active mover IDs in deterministic insertion order.
    pub fn iter_active(&self) -> impl Iterator<Item = MoverId> + '_ {
        self.active_order.iter().copied()
    }

    /// Drains deferred `VehicleBody` hit notifications emitted by `receive_hit`.
    pub fn drain_pending_vehicle_hits(&mut self) -> Vec<(MoverId, Vec3, Vec3)> {
        std::mem::take(&mut self.pending_vehicle_hits)
    }

    /// Drains `VehicleBody` movers whose pose changed via vcall 35 (`Car_54c8d0`) since the last cab sync.
    pub fn drain_dirty_vehicle_pos(&mut self) -> Vec<(MoverId, HostNodeHandle, Mat3x4, u32)> {
        std::mem::take(&mut self.dirty_vehicle_pos)
    }

    /// Drains `VehicleBody` movers whose velocity changed since the last cab sync.
    pub fn drain_dirty_vehicle_vel(&mut self) -> Vec<MoverId> {
        std::mem::take(&mut self.dirty_vehicle_vel)
    }

    /// Drains `VehicleBody` movers whose world spin changed since the last cab sync.
    pub fn drain_dirty_vehicle_spin(&mut self) -> Vec<MoverId> {
        std::mem::take(&mut self.dirty_vehicle_spin)
    }

    /// Clears all live entities and resets collision slots (without altering
    /// `ObjectIdPool`, which callers reset explicitly via `Ids_Reset`).
    pub fn clear(&mut self) {
        self.slots.clear();
        self.free_indices.clear();
        self.next_index = 0;
        self.active_order.clear();
        self.collision_slots.clear();
        self.pending_vehicle_hits.clear();
        self.dirty_vehicle_pos.clear();
        self.dirty_vehicle_vel.clear();
        self.dirty_vehicle_spin.clear();
    }

    /// Returns an immutable reference if `id` is live and generation-valid.
    #[must_use]
    pub fn get(&self, id: MoverId) -> Option<&MovingBodyState> {
        let slot = self.slots.get(&id.index())?;
        if slot.generation != id.generation() {
            return None;
        }
        slot.body.as_ref()
    }

    /// Returns a mutable reference if `id` is live and generation-valid.
    #[must_use]
    pub fn get_mut(&mut self, id: MoverId) -> Option<&mut MovingBodyState> {
        let slot = self.slots.get_mut(&id.index())?;
        if slot.generation != id.generation() {
            return None;
        }
        slot.body.as_mut()
    }

    /// Iterates live [`MoverId`]s in exact retail LIFO (`ListItem_PrevObj`) order.
    pub fn active_ids_rev(&self) -> impl Iterator<Item = MoverId> + '_ {
        self.active_order.iter().rev().copied()
    }

    /// Finds the live mover owning `object_id` in retail reverse traversal order.
    #[must_use]
    pub fn find_by_object_id(&self, object_id: ObjectId) -> Option<MoverId> {
        self.active_ids_rev()
            .find(|&id| self.get(id).is_some_and(|b| b.item.object_id == object_id))
    }

    /// Finds the live mover associated with world resource ID `resource_id`.
    #[must_use]
    pub fn find_by_resource_id(&self, resource_id: i32) -> Option<MoverId> {
        self.active_ids_rev().find(|&id| {
            self.get(id)
                .is_some_and(|b| b.item.resource_id_344 == resource_id)
        })
    }

    /// Finds the live mover associated with `host_node` (`Moving_Find` / `Moving_Of`).
    #[must_use]
    pub fn find_by_host_node(&self, host_node: HostNodeHandle) -> Option<MoverId> {
        if host_node.is_null() {
            return None;
        }
        self.active_ids_rev()
            .find(|&id| self.get(id).is_some_and(|b| b.item.host_node == host_node))
    }

    // -----------------------------------------------------------------------
    // Lifecycle: Spawn, Init0, Body_Reset, Destroy (`object_ids.cpp` / `moving_bodies.cpp`)
    // -----------------------------------------------------------------------

    /// Allocates a new [`MoverId`] and `ObjectId`, initializes `MovingItem`
    /// (`MovingItem_Init0`), and applies `Body_Reset` for rigid/scenery bodies.
    pub fn spawn_body<H: SceneHost>(
        &mut self,
        params: &SpawnMoverParams,
        id_pool: &mut ObjectIdPool,
        host: &mut H,
    ) -> MoverId {
        let raw_id = match params.preallocated_object_id {
            Some(oid) => oid.raw(),
            None => id_pool.alloc(),
        };
        let (index, generation) = if let Some(idx) = self.free_indices.pop() {
            let slot = self.slots.entry(idx).or_insert(MoverSlot {
                generation: 1,
                body: None,
            });
            slot.generation = slot.generation.wrapping_add(1).max(1);
            (idx, slot.generation)
        } else {
            let idx = self.next_index;
            self.next_index = self.next_index.wrapping_add(1);
            self.slots.insert(
                idx,
                MoverSlot {
                    generation: 1,
                    body: None,
                },
            );
            (idx, 1)
        };
        let mover_id = MoverId::new(index, generation).expect("generation >= 1");

        let mut body = MovingBodyState {
            kind: params.kind,
            ..MovingBodyState::default()
        };
        body.item.object_id = ObjectId::from_raw(raw_id);
        body.item.host_node = params.host_node;
        body.item.net_id_1188 = params.net_id;
        body.item.resource_id_344 = params.resource_id;
        body.scenery.node_name.clone_from(&params.node_name);
        body.scenery
            .resource_cluster_name
            .clone_from(&params.resource_cluster_name);

        if let Some(slot) = self.slots.get_mut(&index) {
            slot.body = Some(body);
        }
        self.active_order.push(mover_id);

        self.init_moving_item(
            mover_id,
            params.scale,
            &params.parent_mat,
            &params.local_mat,
            params.room,
            id_pool,
            host,
        );
        if matches!(
            params.kind,
            MoverKind::RigidBody
                | MoverKind::ParkedCar
                | MoverKind::FallingTree
                | MoverKind::TrashBox
                | MoverKind::VehicleBody
        ) {
            self.reset_body(mover_id, host.restitution(), 0.5);
        }

        mover_id
    }

    /// Mirrors `MovingItem_Init0` (`src/truck/object_ids.cpp:627-701`).
    #[allow(clippy::too_many_arguments)]
    pub fn init_moving_item<H: SceneHost>(
        &mut self,
        id: MoverId,
        scale: f32,
        parent_mat: &Mat3x4,
        local_mat: &Mat3x4,
        room: HostNodeHandle,
        id_pool: &ObjectIdPool,
        host: &mut H,
    ) {
        if id_pool.next_id() >= MOVING_PRIORITY_LIMIT {
            host.on_fatal("Moving_Priority>=BEGIN_PRIOR");
        }
        let now = host.game_time() as f32;
        let gravity = arr3(host.gravity());
        let restitution = host.restitution();

        let (m500, m596, m692, m740) = {
            let m500 = *local_mat;
            let m596 = m500.inverse();
            let m692 = parent_mat.mul_mat(&m596);
            let parent_inv = parent_mat.inverse();
            let m740 = m500.mul_mat(&parent_inv);
            (m500, m596, m692, m740)
        };

        let Some(body) = self.get_mut(id) else {
            return;
        };
        let it = &mut body.item;
        it.frame_phase_3556 = 0;
        it.flags_1196 = 4;
        it.creation_ts_808 = now;
        it.update_ts_3560 = now;
        it.scale_f400 = scale;
        it.thrown_1420 = 0;
        it.bounce_1424 = restitution;
        it.friction_1428 = 0.5;
        it.flags_892 = 0;
        it.flags_896 = 0;
        it.last_contact_904 = (f64::from(now) - AHEAD_OFFSET_DIST) as f32;
        it.center_3436 = [0.0; 3];
        it.body_type_392 = 0;
        // SceneObj_InitState(mass=1.0, inertia=[scale; 3])
        it.mass = 1.0;
        it.inertia_v404 = [scale; 3];
        it.room = room;
        it.saved_room = room;
        it.out_room = room;
        it.mat500 = m500;
        it.mat596 = m596;
        it.mat692 = m692;
        it.mat740 = m740;
        it.mat3172 = m500;
        let ahead = [
            (f64::from(AXIS_UP[0]) * AHEAD_OFFSET_DIST + f64::from(m500.m[9])) as f32,
            (f64::from(AXIS_UP[1]) * AHEAD_OFFSET_DIST + f64::from(m500.m[10])) as f32,
            (f64::from(AXIS_UP[2]) * AHEAD_OFFSET_DIST + f64::from(m500.m[11])) as f32,
        ];
        it.v1164 = ahead;
        it.v1176 = ahead;
        it.vel = [0.0; 3];
        it.local_spin = [0.0; 3];
        it.world_spin = [0.0; 3];
        it.saved_vel_452 = [0.0; 3];
        it.v464 = [0.0; 3];
        it.mat816 = m500;
        it.saved_vel_864 = [0.0; 3];
        it.saved_spin_876 = [0.0; 3];
        it.accel_v788 = gravity;
        it.out_of_world_b1132 = false;
        it.settled_1192 = 0;
        it.state_1200 = 0;
        it.frame_move_3148 = [0.0; 3];
        it.frame_spin_3160 = [0.0; 3];
        it.flag_1204 = 0;
        it.i1208 = 0;
        it.sign_obj = HostNodeHandle::NULL;
        it.sign_frame = HostNodeHandle::NULL;
        it.hit_pt_1220 = [0.0; 3];
        it.i1412 = 0;
        it.f1416 = 0.0;
        it.contact_slots = [None; 6];
        it.slot_dist_sq = [SLOT_DIST_INIT; 6];
        it.delta_vel_476 = [0.0; 3];
        it.delta_spin_488 = [0.0; 3];
        it.in_step_1440 = 0;
        it.last_body_contact_3144 = (f64::from(now) - AHEAD_OFFSET_DIST) as f32;
        body.sync_placement_radii();

        self.check_frame_validity(id, local_mat, "_MovingItem::init0 #1", 0, host);
        self.check_frame_validity(id, parent_mat, "_MovingItem::init0 #2", 0, host);
        self.save_state(id);
        self.make_out(id, host);
        self.item_find_neighbours(id);
    }

    /// Mirrors `Body_Reset` (`src/truck/moving_bodies.cpp:713-751`).
    pub fn reset_body(&mut self, id: MoverId, bounce: f32, friction: f32) {
        let Some(body) = self.get_mut(id) else {
            return;
        };
        body.item.flags_1196 |= 9;
        body.item.flag_1204 = 0;
        body.scenery.slot_3568 = 0;
        body.item.body_type_392 = 2;
        body.first_pts.clear();
        body.active_pts.clear();
        body.active_flags.clear();
        body.first_vals.clear();
        body.first_cursor = 0;
        body.active_cursor = 0;
        body.contact_mode_3588 = 0;
        body.move_mode = 3;
        body.pending_move_mode = 0;
        body.force_mode_zero_3984 = false;
        body.item.flags_892 = 0;
        body.item.flags_896 = 0;
        body.planes.clear();
        body.plane_cursor = 0;
        body.min_plane_dist = 0.0;
        body.item.v1120 = [0.0; 3];
        body.item.q912 = SceneQueryHit {
            point: Vec3::ZERO,
            normal: Vec3::ZERO,
            ..SceneQueryHit::default()
        };
        body.item.bounce_1424 = bounce;
        body.item.friction_1428 = friction;
        let contact_init = SceneQueryHit {
            point: Vec3::new(0.0, 0.0, -1000.0),
            normal: AXIS_Z,
            ..SceneQueryHit::default()
        };
        for k in 0..20 {
            body.contact_flags_a[k] = 0;
            body.contact_flags_b[k] = 0;
            body.contacts[k] = contact_init;
        }
        let half = (f64::from(body.item.scale_f400) * 0.5) as f32;
        body.item.radius_3276 = half;
        body.item.radius_3280 = half;
        body.item.radius_3284 = half;
        body.damage_slots.clear();
    }

    /// Mirrors `MovingItem_Destroy` (`src/truck/object_ids.cpp:196-220`):
    /// frees `ObjectId`, removes from `active_order`, clears matching
    /// `contact_slots` **in place without compacting** (`Slots6_Remove`), and
    /// clears `attached_body` references across all remaining live bodies.
    pub fn destroy_body(&mut self, id: MoverId, id_pool: &mut ObjectIdPool) -> bool {
        let Some(slot) = self.slots.get_mut(&id.index()) else {
            return false;
        };
        if slot.generation != id.generation() {
            return false;
        }
        let Some(removed) = slot.body.take() else {
            return false;
        };
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.free_indices.push(id.index());
        self.active_order.retain(|&other| other != id);
        id_pool.free(removed.item.object_id.raw());

        // Non-compacting Slots6_Remove across all remaining active bodies
        // (Body_FindOverlap / Body_AttachedInReach early-return on the first None).
        for other_slot in self.slots.values_mut() {
            let Some(other) = other_slot.body.as_mut() else {
                continue;
            };
            for cslot in &mut other.item.contact_slots {
                if *cslot == Some(id) {
                    *cslot = None;
                }
            }
            if other.attached_body == Some(id) {
                other.attached_body = None;
            }
        }
        true
    }

    // -----------------------------------------------------------------------
    // Kinematics, State Snapshots & Validation (`object_ids.cpp` / `moving_items.cpp`)
    // -----------------------------------------------------------------------

    /// Mirrors `SceneObj_SaveState` (`moving_items.cpp:212-220`).
    pub fn save_state(&mut self, id: MoverId) {
        let Some(b) = self.get_mut(id) else {
            return;
        };
        b.item.saved_room = b.item.room;
        b.item.mat548 = b.item.mat500;
        b.item.mat644 = b.item.mat596;
        b.item.saved_vel_452 = b.item.vel;
        b.item.v464 = b.item.world_spin;
    }

    /// Mirrors `Vehicle_MakeOut` (`moving_items.cpp:187-205`).
    pub fn make_out<H: SceneHost>(&mut self, id: MoverId, host: &mut H) {
        let Some(b) = self.get_mut(id) else {
            return;
        };
        b.item.out_room = b.item.room;
        b.item.saved_mat_3336 = b.item.mat500;
        b.item.saved_inv_3384 = b.item.mat596;
        b.item.mat3172 = b.item.mat500;
        b.item.saved_vel_3300 = b.item.vel;
        b.item.saved_spin_3312 = b.item.local_spin;
        b.item.saved_world_spin_3324 = b.item.world_spin;
        b.item.speed_3460 = b.item.speed_888;
        if check_point_xy_out_of_box(b.item.vel, MAX_ITEM_SPEED) {
            host.on_fatal("Vehicle_MakeOut velocity out of range");
        }
    }

    /// Mirrors `Item_SetFrame` (`object_ids.cpp:468`).
    pub fn set_frame(&mut self, id: MoverId, room: HostNodeHandle, mat: &Mat3x4) {
        let Some(b) = self.get_mut(id) else {
            return;
        };
        b.item.room = room;
        let out = compute_frame(mat, b.item.world_spin, b.item.inertia_v404);
        b.item.mat500 = out.mat500;
        b.item.mat596 = out.mat596;
        b.item.local_spin = out.local_spin;
        b.item.out_room = b.item.room;
        b.item.saved_mat_3336 = out.mat500;
        b.item.saved_inv_3384 = out.mat596;
    }

    /// Mirrors `SceneObj_SetPosition` (`moving_items.cpp:231-239`):
    /// clamps `mat.m[11] < -2000.0` to `-1000.0` (zeroing vel & spin), updates
    /// the frame via `set_frame`, and commits world transform via `place_world`.
    pub fn set_position<H: SceneHost>(
        &mut self,
        id: MoverId,
        room: HostNodeHandle,
        mat: &Mat3x4,
        host: &mut H,
    ) {
        let mut m = *mat;
        if lt_or_unordered(m.m[11], POSITION_RESET_THRESHOLD) {
            m.m[11] = -1000.0;
            self.set_velocity(id, [0.0; 3], "SceneObj_SetPosition", host);
            self.set_spin(id, [0.0; 3], "SceneObj_SetPosition", host);
        }
        self.set_frame(id, room, &m);
        self.place_world(id, host);
    }

    /// Virtual slot 35 (`Car_54c8d0` for `VehicleBody`, `SceneObj_SetPosition` for other movers):
    /// updates body pose and records deferred cab/copter sync for `VehicleBody`.
    pub fn set_position_v35<H: SceneHost>(
        &mut self,
        id: MoverId,
        room: HostNodeHandle,
        mat: &Mat3x4,
        host: &mut H,
    ) {
        self.set_position(id, room, mat, host);
        if let Some((room_out, mat_out, f892)) = self
            .get(id)
            .filter(|b| b.kind == MoverKind::VehicleBody)
            .map(|b| (b.item.room, b.item.mat500, b.item.flags_892))
        {
            // Retail `Car_54c8d0` passes `&b->mat500` to `SceneObj_SetPosition` (`Item_SetFrame`)
            // which orthonormalizes `mat500` in place before `Body_PutDown(1)` reads it.
            self.dirty_vehicle_pos.push((id, room_out, mat_out, f892));
        }
    }

    /// Mirrors `Item_SetVelocity` (`object_ids.cpp:540`).
    pub fn set_velocity<H: SceneHost>(
        &mut self,
        id: MoverId,
        vel: [f32; 3],
        ctx: &str,
        host: &mut H,
    ) {
        let is_veh = {
            let Some(b) = self.get_mut(id) else {
                return;
            };
            if check_point_xy_out_of_box(vel, MAX_ITEM_SPEED) {
                host.on_fatal(&format!(
                    "Item_SetVelocity out of range ({ctx}): vel={vel:?} node={}",
                    b.scenery.node_name
                ));
            }
            b.item.vel = vel;
            b.item.saved_vel_3300 = vel;
            let speed = v3(vel).length() as f32;
            b.item.speed_888 = speed;
            b.item.speed_3460 = speed;
            b.kind == MoverKind::VehicleBody
        };
        if is_veh {
            self.dirty_vehicle_vel.push(id);
        }
    }

    /// Mirrors `Item_SetSpin` (`object_ids.cpp:425`).
    pub fn set_spin<H: SceneHost>(&mut self, id: MoverId, w: [f32; 3], ctx: &str, host: &mut H) {
        let is_veh = {
            let Some(b) = self.get_mut(id) else {
                return;
            };
            let out = compute_spin(w, b.item.local_spin, b.item.inertia_v404, &b.item.mat500);
            if out.status == SpinStatus::Exceeds10000 && check_point_xy_out_of_box(w, MAX_WILD_SPIN)
            {
                host.on_fatal(&format!(
                    "Item_SetSpin wild overflow ({ctx}): w={w:?} node={}",
                    b.scenery.node_name
                ));
            }
            b.item.local_spin = out.local_spin;
            b.item.world_spin = out.world_spin;
            b.item.saved_spin_3312 = out.local_spin;
            b.item.saved_world_spin_3324 = out.world_spin;
            b.kind == MoverKind::VehicleBody
        };
        if is_veh {
            self.dirty_vehicle_spin.push(id);
        }
    }

    /// Mirrors `MovingItem_SetSpin` (vcall 38: sets world spin directly and derives local spin).
    pub fn set_world_spin(&mut self, id: MoverId, world_spin: [f32; 3]) {
        let is_veh = {
            let Some(b) = self.get_mut(id) else {
                return;
            };
            b.item.world_spin = world_spin;
            b.item.saved_world_spin_3324 = world_spin;
            let local = raw_world_to_local_spin(&b.item.mat596, world_spin, b.item.inertia_v404);
            b.item.local_spin = local;
            b.item.saved_spin_3312 = local;
            b.kind == MoverKind::VehicleBody
        };
        if is_veh {
            self.dirty_vehicle_spin.push(id);
        }
    }

    /// Mirrors `MovingItem_CheckFrame` (`object_ids.cpp:739`).
    pub fn check_frame_validity<H: SceneHost>(
        &self,
        id: MoverId,
        test_m: &Mat3x4,
        what: &str,
        code: i32,
        host: &mut H,
    ) -> FrameValidity {
        let Some(b) = self.get(id) else {
            return FrameValidity::Valid;
        };
        let local_l = if b.item.host_node.is_null() {
            Mat3x4::IDENTITY
        } else {
            host.node_get_local_matrix(b.item.host_node)
        };
        let verdict = check_frame_validity(test_m, &b.item.mat500, &b.item.mat548, &local_l);
        match verdict {
            FrameValidity::Valid => {}
            FrameValidity::BadAxisLength => {
                host.on_fatal(&format!(
                    "MovingItem_CheckFrame non-unit basis while {what} (code={code}, node={})",
                    b.scenery.node_name
                ));
            }
            FrameValidity::OutOfWorldBox => {
                host.on_fatal(&format!(
                    "MovingItem_CheckFrame out-of-bounds while {what} (code={code}, node={})",
                    b.scenery.node_name
                ));
            }
        }
        verdict
    }
}
