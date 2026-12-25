use crate::arr3;
use crate::host::{HostNodeHandle, SceneHost, SceneQueryHit};
use crate::ids::{ModelId, MoverId, ObjectId};
use crate::moving_bodies::{BodyPointContactInfo, BodyPointsView, DamageProgress, PlaneRecord};
use crate::scenery::{
    CarCollisionSlotState, CarPartSelectAction, PartReleaseAction, SlotConstructAction,
    car_part_select_step, part_release_step, slot_construct_step,
};
use openkor_math::{Mat3x4, Vec3};
use openkor_physics::collision_solver::{ColliderShape, ConvexHull, VEHICLE_CORNER_BEVEL_XY};
use std::collections::BTreeMap;

/// Retail initial distance sentinel in `MovingItem::arr3532` (`1e7f`, `0x4B189680`).
pub const SLOT_DIST_INIT: f32 = f32::from_bits(0x4B18_9680);
/// Retail neighbour-search distance sentinel (`100_000.0f`, `0x47C35000`).
pub const NEIGHBOUR_DIST_SENTINEL: f32 = f32::from_bits(0x47C3_5000);
/// Retail carry-ease gain (`g_mf67d114`, `5.0f`).
pub const DEFAULT_CARRY_EASE_GAIN: f32 = 5.0;
/// Retail velocity clamp threshold for `World_CheckPoint`.
pub const MAX_ITEM_SPEED: f32 = 150.0;
/// Retail spin wild-check threshold.
pub const MAX_WILD_SPIN: f32 = 10_000.0;
/// Retail `Moving_Priority>=BEGIN_PRIOR` upper bound (`OBJECT_ID_BASE + OBJECT_ID_SLOTS`).
pub const MOVING_PRIORITY_LIMIT: i32 = 400;

/// Retail `Box_ReceiveHit` wake-hop constants (`moving_items.cpp:1073-1075`).
pub(super) const HIT_WAKE_SCALE: f64 = f64::from_bits(0x3FC9_9999_9999_999A); // 0.2
pub(super) const HIT_WAKE_BIAS: f64 = f64::from_bits(0x3FA9_9999_9999_999A); // 0.05

/// Retail world axes: `+X`, `+Y` (ahead, `g_bnAhead`), `+Z` (up, `g_axis702630`).
pub(super) const AXIS_UP: [f32; 3] = [0.0, 0.0, 1.0];
pub(super) const AXIS_Z: Vec3 = Vec3::new(0.0, 0.0, 1.0);

/// High-level semantic classification of an entity owned by [`super::MoverFleet`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MoverKind {
    #[default]
    PlainItem,
    RigidBody,
    ParkedCar,
    FallingTree,
    TrashBox,
    SceneryEvent,
    VehicleBody,
}

/// Owned damage progress stage paired with its scene switch node handle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DamageSlot {
    pub progress: DamageProgress,
    pub switch_node: HostNodeHandle,
}

/// Retail `Vehicle_MakeDamageKeys` (`vehicle.cpp:3655`): builds the 9 vehicle/scenery damage
/// slots (`Damage{1,FC,FR,FL,R,L,BR,BL,BC}Key`) with retail `max_step` levels and `rate`
/// (`0.05` for slot 1 `FC`, `0.1` for all other slots).
pub fn make_vehicle_damage_slots<H: SceneHost>(host: &mut H) -> Vec<DamageSlot> {
    const NAMES: [&str; 9] = [
        "Damage1Key",
        "DamageFCKey",
        "DamageFRKey",
        "DamageFLKey",
        "DamageRKey",
        "DamageLKey",
        "DamageBRKey",
        "DamageBLKey",
        "DamageBCKey",
    ];
    const LEVELS: [i32; 9] = [4, 3, 3, 3, 1, 1, 3, 3, 1];
    let mut slots = Vec::with_capacity(9);
    for i in 0..9 {
        let switch_node = host.scene_find_node(HostNodeHandle::NULL, NAMES[i]);
        slots.push(DamageSlot {
            progress: DamageProgress {
                step: 0,
                max_step: LEVELS[i],
                part: 0.0,
                rate: if i == 1 { 0.05 } else { 0.1 },
            },
            switch_node,
        });
    }
    slots
}

/// Scenery / parked-car metadata attached to a [`MovingBodyState`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SceneryBodyExtra {
    /// Model catalog index (`MovingBody::i9544`).
    pub model_id: Option<ModelId>,
    /// Parked mode / sub-ID (`MovingBody::i9548`).
    pub parked_mode: i32,
    /// Parked-item model index (`MovingBody::i3568` for `i392 == 1`).
    pub slot_3568: i32,
    /// Parked-item sub-slot (`MovingBody::i3572` for `i392 == 1`).
    pub slot_3572: i32,
    /// Home placement matrix for `SceneryPlacedBody::mat9552`.
    pub home_mat: Option<Mat3x4>,
    /// Cluster resource name for `Resources_SetData` on teardown.
    pub resource_cluster_name: String,
    /// Scene model node name (`CluNode::name`).
    pub node_name: String,
    /// Active collision part column (`slot9528`).
    pub collision_col: i32,
}

/// Owned pure-Rust `MovingItem` state (fields from `src/truck/truck_entities.h`
/// without raw pointers or engine vtables).
#[derive(Debug, Clone, PartialEq)]
pub struct MovingItemState {
    pub object_id: ObjectId,
    /// Instance node handle (`Ht2_ItemNode` / `pb32`).
    pub host_node: HostNodeHandle,
    /// Target model node handle (`Ht2_ItemNodeModel` / `pb32->target64`).
    pub model_node: HostNodeHandle,
    /// Cluster/room owner node handle (`Ht2_ItemNodeOwner36` / `pb32->owner`).
    pub owner_node: HostNodeHandle,
    pub room: HostNodeHandle,
    pub saved_room: HostNodeHandle,
    pub step_room: HostNodeHandle,
    pub prev_step_room: HostNodeHandle,
    pub out_room: HostNodeHandle,
    /// World resource table ID (`MovingItem::i344`, e.g. `1xxxxx`/`2xxxxx`/`3xxxxx`).
    pub resource_id_344: i32,
    /// Per-entity network remote/slave ownership flag (`MovingItem::i372`).
    pub net_slave_372: i32,
    /// Auxiliary network/resource flag (`MovingItem::i364` = `TruckCar + 380`, saved in `PlacedObjRes160::field16`).
    pub i364: i32,
    pub body_type_392: i32,
    pub mass: f32,
    pub scale_f400: f32,
    pub inertia_v404: [f32; 3],
    pub vel: [f32; 3],
    pub local_spin: [f32; 3],
    pub world_spin: [f32; 3],
    /// Velocity snapshot saved by `SceneObj_SaveState` (`MovingItem::v452`).
    pub saved_vel_452: [f32; 3],
    /// World-spin snapshot saved by `SceneObj_SaveState` (`MovingItem::v464`).
    pub v464: [f32; 3],
    pub delta_vel_476: [f32; 3],
    pub delta_spin_488: [f32; 3],
    pub mat500: Mat3x4,
    pub mat548: Mat3x4,
    pub mat596: Mat3x4,
    pub mat644: Mat3x4,
    pub mat692: Mat3x4,
    pub mat740: Mat3x4,
    pub accel_v788: [f32; 3],
    pub creation_ts_808: f32,
    /// Slave frame sequence counters (`MovingItem::w812`, `w814`, used by `Item_AfterEvents`/`Item_Rest`).
    pub slave_seq_812: u16,
    pub frame_seq_814: u16,
    pub mat816: Mat3x4,
    pub saved_vel_864: [f32; 3],
    pub saved_spin_876: [f32; 3],
    pub speed_888: f32,
    pub flags_892: u32,
    pub flags_896: i32,
    pub flags_900: u32,
    pub last_contact_904: f32,
    pub q912: SceneQueryHit,
    pub v1120: [f32; 3],
    pub out_of_world_b1132: bool,
    pub v1164: [f32; 3],
    pub v1176: [f32; 3],
    pub net_id_1188: i32,
    pub settled_1192: i32,
    pub flags_1196: u32,
    pub state_1200: i32,
    pub flag_1204: i32,
    pub i1208: i32,
    pub sign_obj: HostNodeHandle,
    pub sign_frame: HostNodeHandle,
    pub hit_pt_1220: [f32; 3],
    /// Extra vehicle/resource ID payload for `Item_OnMessage` kind `5` (`MovingItem::i1232`).
    pub sign_extra_id_1232: i32,
    /// Two NUL-terminated scene names for `Item_OnMessage` kind `6` (`MovingItem::text1232`).
    pub sign_extra_names_1232: (String, String),
    /// Pending first-pass race-gate law bonus count accumulated during `item_on_message`
    /// and applied directly to `AiWorld` by `car_body_step` (zero C++ re-entry).
    pub gate_bonus_hits: u32,
    pub i1412: i32,
    pub f1416: f32,
    pub thrown_1420: i32,
    pub bounce_1424: f32,
    pub friction_1428: f32,
    pub hist_idx_1432: usize,
    pub flags_1436: i32,
    pub in_step_1440: i32,
    /// Spin angular length written by `Item_FlightSpeeds` (`MovingItem::f1444`).
    pub spin_len_1444: f32,
    /// Flight substep duration (`MovingItem::f1448`).
    pub flight_dt_1448: f32,
    /// Remaining leg substep duration (`MovingItem::f1452`).
    pub step_dt_1452: f32,
    pub step_k_1456: f32,
    pub q1464: SceneQueryHit,
    pub hit_flags_1672: u32,
    pub on_rail_1676: bool,
    pub max_hist_1680: usize,
    pub extra_hist_1684: usize,
    pub allow_body_contact_1688: bool,
    pub knocked_1692: bool,
    pub mat1696: Mat3x4,
    pub mat1744: Mat3x4,
    pub mat1792: Mat3x4,
    pub mat1840: Mat3x4,
    pub mat1888: Mat3x4,
    pub mat1936: Mat3x4,
    pub v1984: [f32; 3],
    pub v1996: [f32; 3],
    pub v2008: [f32; 3],
    pub v2020: [f32; 3],
    pub spin_hist: [[f32; 3]; 5],
    pub step_queries: [SceneQueryHit; 5],
    pub last_body_contact_3144: f32,
    pub frame_move_3148: [f32; 3],
    pub frame_spin_3160: [f32; 3],
    pub mat3172: Mat3x4,
    pub mat3220: Mat3x4,
    pub mass_3268: f32,
    pub radius_3272: f32,
    pub radius_3276: f32,
    pub radius_3280: f32,
    pub radius_3284: f32,
    pub inertia_3288: [f32; 3],
    pub saved_vel_3300: [f32; 3],
    pub saved_spin_3312: [f32; 3],
    pub saved_world_spin_3324: [f32; 3],
    pub saved_mat_3336: Mat3x4,
    pub saved_inv_3384: Mat3x4,
    pub center_3436: [f32; 3],
    pub probe_3448: [f32; 3],
    pub speed_3460: f32,
    pub step_flags_3464: u32,
    pub contact_slots: [Option<MoverId>; 6],
    pub slot_dist_sq: [f32; 6],
    pub frame_phase_3556: i32,
    pub update_ts_3560: f32,
    pub carry_ease_gain: f32,
}

impl Default for MovingItemState {
    fn default() -> Self {
        Self {
            object_id: ObjectId::from_raw(0),
            host_node: HostNodeHandle::NULL,
            model_node: HostNodeHandle::NULL,
            owner_node: HostNodeHandle::NULL,
            room: HostNodeHandle::NULL,
            saved_room: HostNodeHandle::NULL,
            step_room: HostNodeHandle::NULL,
            prev_step_room: HostNodeHandle::NULL,
            out_room: HostNodeHandle::NULL,
            resource_id_344: 0,
            net_slave_372: 0,
            i364: 0,
            body_type_392: 0,
            mass: 1.0,
            scale_f400: 1.0,
            inertia_v404: [1.0; 3],
            vel: [0.0; 3],
            local_spin: [0.0; 3],
            world_spin: [0.0; 3],
            saved_vel_452: [0.0; 3],
            v464: [0.0; 3],
            delta_vel_476: [0.0; 3],
            delta_spin_488: [0.0; 3],
            mat500: Mat3x4::IDENTITY,
            mat548: Mat3x4::IDENTITY,
            mat596: Mat3x4::IDENTITY,
            mat644: Mat3x4::IDENTITY,
            mat692: Mat3x4::IDENTITY,
            mat740: Mat3x4::IDENTITY,
            accel_v788: [0.0; 3],
            creation_ts_808: 0.0,
            slave_seq_812: 0,
            frame_seq_814: 0,
            mat816: Mat3x4::IDENTITY,
            saved_vel_864: [0.0; 3],
            saved_spin_876: [0.0; 3],
            speed_888: 0.0,
            flags_892: 0,
            flags_896: 0,
            flags_900: 0,
            last_contact_904: -1000.0,
            q912: SceneQueryHit::default(),
            v1120: [0.0; 3],
            out_of_world_b1132: false,
            v1164: [0.0; 3],
            v1176: AXIS_UP,
            net_id_1188: 0,
            settled_1192: 0,
            flags_1196: 4,
            state_1200: 0,
            flag_1204: 0,
            i1208: 0,
            sign_obj: HostNodeHandle::NULL,
            sign_frame: HostNodeHandle::NULL,
            hit_pt_1220: [0.0; 3],
            sign_extra_id_1232: 0,
            sign_extra_names_1232: (String::new(), String::new()),
            gate_bonus_hits: 0,
            i1412: 0,
            f1416: 0.0,
            thrown_1420: 0,
            bounce_1424: 0.5,
            friction_1428: 0.5,
            hist_idx_1432: 0,
            flags_1436: 0,
            in_step_1440: 0,
            spin_len_1444: 0.0,
            flight_dt_1448: 0.0,
            step_dt_1452: 0.0,
            step_k_1456: 0.0,
            q1464: SceneQueryHit::default(),
            hit_flags_1672: 0,
            on_rail_1676: false,
            max_hist_1680: 4,
            extra_hist_1684: 0,
            allow_body_contact_1688: true,
            knocked_1692: false,
            mat1696: Mat3x4::IDENTITY,
            mat1744: Mat3x4::IDENTITY,
            mat1792: Mat3x4::IDENTITY,
            mat1840: Mat3x4::IDENTITY,
            mat1888: Mat3x4::IDENTITY,
            mat1936: Mat3x4::IDENTITY,
            v1984: [0.0; 3],
            v1996: [0.0; 3],
            v2008: [0.0; 3],
            v2020: [0.0; 3],
            spin_hist: [[0.0; 3]; 5],
            step_queries: [SceneQueryHit::default(); 5],
            last_body_contact_3144: -1000.0,
            frame_move_3148: [0.0; 3],
            frame_spin_3160: [0.0; 3],
            mat3172: Mat3x4::IDENTITY,
            mat3220: Mat3x4::IDENTITY,
            mass_3268: 1.0,
            radius_3272: 1.0,
            radius_3276: 0.5,
            radius_3280: 0.5,
            radius_3284: 0.5,
            inertia_3288: [1.0; 3],
            saved_vel_3300: [0.0; 3],
            saved_spin_3312: [0.0; 3],
            saved_world_spin_3324: [0.0; 3],
            saved_mat_3336: Mat3x4::IDENTITY,
            saved_inv_3384: Mat3x4::IDENTITY,
            center_3436: [0.0; 3],
            probe_3448: [0.0; 3],
            speed_3460: 0.0,
            step_flags_3464: 0,
            contact_slots: [None; 6],
            slot_dist_sq: [SLOT_DIST_INIT; 6],
            frame_phase_3556: 0,
            update_ts_3560: 0.0,
            carry_ease_gain: DEFAULT_CARRY_EASE_GAIN,
        }
    }
}

/// Owned pure-Rust `MovingBody` aggregate embedding [`MovingItemState`], hull
/// geometry, contact cache, lying state, damage progress, and scenery metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct MovingBodyState {
    pub kind: MoverKind,
    pub item: MovingItemState,
    pub first_pts: Vec<[f32; 3]>,
    pub active_pts: Vec<[f32; 3]>,
    pub active_flags: Vec<i32>,
    pub first_vals: Vec<i32>,
    pub first_cursor: usize,
    pub active_cursor: usize,
    pub contact_mode_3588: i32,
    pub move_mode: i32,
    pub pending_move_mode: i32,
    pub force_mode_zero_3984: bool,
    pub planes: Vec<PlaneRecord>,
    pub local_planes: Vec<PlaneRecord>,
    pub box_bounds: [f32; 6],
    pub plane_cursor: usize,
    pub min_plane_dist: f32,
    /// Sweep cull plane metadata (`MovingBody::f5144..i5188`, used by `Item_SweepPoints` `flags & 16/32`).
    pub sweep_plane_lim_5144: f32,
    pub sweep_face_lim_5148: f32,
    pub sweep_plane_origin_5152: [f32; 3],
    pub sweep_plane_normal_5164: [f32; 3],
    pub sweep_face_axis_5176: [f32; 3],
    pub sweep_plane_two_sided_5188: i32,
    pub contact_flags_a: [u32; 20],
    pub contact_flags_b: [u32; 20],
    pub contacts: [SceneQueryHit; 20],
    pub attached_body: Option<MoverId>,
    pub damage_slots: Vec<DamageSlot>,
    pub scenery: SceneryBodyExtra,
    /// Lazily cached beveled convex hull in CG (`mat500`) space for `Modern` collision mode.
    // Deviation DEV-049: lazy cached beveled convex hull for SAT narrowphase.
    pub cached_hull: Option<ConvexHull>,
    /// Set whenever `planes`, `box_bounds`, or model geometry changes; rebuilt lazily in `Modern` mode.
    pub hull_dirty: bool,
}

impl Default for MovingBodyState {
    fn default() -> Self {
        let default_contact = SceneQueryHit {
            point: Vec3::new(0.0, 0.0, -1000.0),
            normal: AXIS_Z,
            ..SceneQueryHit::default()
        };
        Self {
            kind: MoverKind::PlainItem,
            item: MovingItemState::default(),
            first_pts: Vec::new(),
            active_pts: Vec::new(),
            active_flags: Vec::new(),
            first_vals: Vec::new(),
            first_cursor: 0,
            active_cursor: 0,
            contact_mode_3588: 0,
            move_mode: 3,
            pending_move_mode: 0,
            force_mode_zero_3984: false,
            planes: Vec::new(),
            local_planes: Vec::new(),
            box_bounds: [0.0; 6],
            plane_cursor: 0,
            min_plane_dist: 0.0,
            sweep_plane_lim_5144: 0.0,
            sweep_face_lim_5148: 0.0,
            sweep_plane_origin_5152: [0.0; 3],
            sweep_plane_normal_5164: [0.0; 3],
            sweep_face_axis_5176: [0.0; 3],
            sweep_plane_two_sided_5188: 0,
            contact_flags_a: [0; 20],
            contact_flags_b: [0; 20],
            contacts: [default_contact; 20],
            attached_body: None,
            damage_slots: Vec::new(),
            scenery: SceneryBodyExtra::default(),
            cached_hull: None,
            hull_dirty: true,
        }
    }
}

impl MovingBodyState {
    pub(super) fn points_view(&self) -> BodyPointsView<'_> {
        BodyPointsView {
            mode: self.contact_mode_3588,
            first_pts: &self.first_pts,
            first_cursor: self.first_cursor,
            active_pts: &self.active_pts,
            active_flags: &self.active_flags,
            active_cursor: self.active_cursor,
        }
    }

    pub(super) fn point_contact_infos(&self) -> [BodyPointContactInfo; 20] {
        let mut out = [BodyPointContactInfo {
            point: [0.0; 3],
            normal: AXIS_UP,
            has_obj: false,
        }; 20];
        for (dst, src) in out.iter_mut().zip(self.contacts.iter()) {
            dst.point = arr3(src.point);
            dst.normal = arr3(src.normal);
            dst.has_obj = src.hit_mover.is_some();
        }
        out
    }

    /// Mirrors `SceneObj_LocalVelocity` (`moving_items.cpp:124`):
    /// transforms `v464` through `mat644` and divides component-wise by `inertia_v404`.
    #[must_use]
    pub fn local_velocity(&self) -> [f32; 3] {
        raw_world_to_local_spin(&self.item.mat644, self.item.v464, self.item.inertia_v404)
    }

    /// World-space translation of `mat500` (`pos536`).
    #[must_use]
    #[inline]
    pub const fn pos536(&self) -> [f32; 3] {
        [
            self.item.mat500.m[9],
            self.item.mat500.m[10],
            self.item.mat500.m[11],
        ]
    }

    /// World-space translation of `mat548` (`pos584`).
    #[must_use]
    #[inline]
    pub const fn pos584(&self) -> [f32; 3] {
        [
            self.item.mat548.m[9],
            self.item.mat548.m[10],
            self.item.mat548.m[11],
        ]
    }

    /// Computes `SceneObj_Matrix1`: `mat1792` when `in_step_1440 != 0`, else `mat500`.
    #[must_use]
    #[inline]
    pub const fn active_matrix(&self) -> Mat3x4 {
        if self.item.in_step_1440 != 0 {
            self.item.mat1792
        } else {
            self.item.mat500
        }
    }

    /// Computes `SceneObj_Matrix2`: `mat1840` when `in_step_1440 != 0`, else `mat596`.
    #[must_use]
    #[inline]
    pub const fn active_inv_matrix(&self) -> Mat3x4 {
        if self.item.in_step_1440 != 0 {
            self.item.mat1840
        } else {
            self.item.mat596
        }
    }

    /// Synchronizes placement mass, inertia, and all four radii from `mass`/`scale_f400`
    /// (`SceneObj_57e030`, `moving_items.cpp:114-125`).
    pub fn sync_placement_radii(&mut self) {
        self.item.mass_3268 = self.item.mass;
        self.item.radius_3272 = self.item.scale_f400;
        self.item.radius_3276 = self.item.scale_f400;
        self.item.radius_3280 = self.item.scale_f400;
        self.item.radius_3284 = self.item.scale_f400;
        self.item.inertia_3288 = self.item.inertia_v404;
    }

    /// Marks the lazy `Modern` convex hull cache dirty so it rebuilds on next collision query.
    // Deviation DEV-049: lazy beveled convex hull cache invalidation.
    #[inline]
    pub fn invalidate_modern_hull(&mut self) {
        self.cached_hull = None;
        self.hull_dirty = true;
    }

    /// Returns `true` when this mover should use a spherical collider in `Modern` mode
    /// (`body_type_392 == 1` or `move_mode == 2`, whose hull planes/points may be empty).
    #[must_use]
    #[inline]
    pub const fn uses_modern_sphere_collider(&self) -> bool {
        self.item.body_type_392 == 1 || self.move_mode == 2
    }

    /// Ensures [`Self::cached_hull`] is up to date for `Modern` SAT narrowphase.
    ///
    /// Decodes retail `box_bounds` order `[minX, maxX, maxY, minY, maxZ, minZ]` (indices 2/3
    /// and 4/5 swapped), validates finite non-sentinel extents, and builds a watertight
    /// beveled [`ConvexHull`] in CG (`mat500`) space.
    // Deviation DEV-049: lazy beveled convex hull construction from CG-space retail planes/bounds.
    pub fn ensure_modern_hull(&mut self) {
        if self.uses_modern_sphere_collider() {
            self.hull_dirty = false;
            return;
        }
        if !self.hull_dirty && self.cached_hull.is_some() {
            return;
        }
        let b = self.box_bounds;
        // Retail `Body_UpdatePlanes` writes `[minX, maxX, maxY, minY, maxZ, minZ]`.
        let mut norm_bounds = [b[0], b[1], b[3], b[2], b[5], b[4]];
        let valid_pair = |lo: f32, hi: f32| {
            lo.is_finite() && hi.is_finite() && hi > lo + 0.05 && hi - lo < 100.0
        };
        if !(valid_pair(norm_bounds[0], norm_bounds[1])
            && valid_pair(norm_bounds[2], norm_bounds[3])
            && valid_pair(norm_bounds[4], norm_bounds[5]))
        {
            let mut min_v = [f32::INFINITY; 3];
            let mut max_v = [f32::NEG_INFINITY; 3];
            let mut count = 0usize;
            for pt in self.first_pts.iter().chain(self.active_pts.iter()) {
                if pt.iter().all(|c| c.is_finite()) {
                    for k in 0..3 {
                        min_v[k] = min_v[k].min(pt[k]);
                        max_v[k] = max_v[k].max(pt[k]);
                    }
                    count += 1;
                }
            }
            if count >= 2
                && valid_pair(min_v[0], max_v[0])
                && valid_pair(min_v[1], max_v[1])
                && valid_pair(min_v[2], max_v[2])
            {
                norm_bounds = [min_v[0], max_v[0], min_v[1], max_v[1], min_v[2], max_v[2]];
            } else {
                let r = self.item.radius_3272.clamp(0.4, 10.0);
                norm_bounds = [-r, r, -r, r, -r, r];
            }
        }
        let planes: Vec<([f32; 3], f32)> = self.planes.iter().map(|p| (p.normal, p.d)).collect();
        let bevel_xy = match self.kind {
            MoverKind::VehicleBody | MoverKind::ParkedCar => VEHICLE_CORNER_BEVEL_XY,
            _ => 0.0,
        };
        self.cached_hull = Some(ConvexHull::from_planes_and_bounds(
            &planes,
            norm_bounds,
            bevel_xy,
        ));
        self.hull_dirty = false;
    }

    /// Returns the borrowed [`ColliderShape`] for `Modern` narrowphase.
    /// Call [`Self::ensure_modern_hull`] before reading.
    #[must_use]
    pub fn modern_collider(&self) -> ColliderShape<'_> {
        if self.uses_modern_sphere_collider() {
            return ColliderShape::Sphere {
                center: Vec3::new(
                    self.item.center_3436[0],
                    self.item.center_3436[1],
                    self.item.center_3436[2],
                ),
                radius: self.item.radius_3272.max(0.25),
            };
        }
        if let Some(hull) = self.cached_hull.as_ref() {
            ColliderShape::Convex(hull)
        } else {
            ColliderShape::Sphere {
                center: Vec3::new(
                    self.item.center_3436[0],
                    self.item.center_3436[1],
                    self.item.center_3436[2],
                ),
                radius: self.item.radius_3272.max(0.25),
            }
        }
    }

    /// Returns the world-space bounding center offset (in CG-local coords) and radius for broadphase.
    #[must_use]
    pub fn modern_bounding_sphere_local(&self) -> (Vec3, f32) {
        if !self.uses_modern_sphere_collider()
            && let Some(hull) = self.cached_hull.as_ref()
        {
            return (hull.center, hull.bounding_radius.max(0.25));
        }
        (
            Vec3::new(
                self.item.center_3436[0],
                self.item.center_3436[1],
                self.item.center_3436[2],
            ),
            self.item.radius_3272.max(0.25),
        )
    }
}

/// Deterministic registry of per-model collision part reference counts
/// (`Cars_LoadCollision` / `CarPart_Select` / `Part_Release`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CarCollisionSlots {
    rows: BTreeMap<i32, CarCollisionSlotState>,
}

impl CarCollisionSlots {
    pub fn row_mut(&mut self, model_idx: i32) -> &mut CarCollisionSlotState {
        self.rows.entry(model_idx).or_default()
    }

    #[must_use]
    pub fn row(&self, model_idx: i32) -> Option<&CarCollisionSlotState> {
        self.rows.get(&model_idx)
    }

    /// Runs `Slot_Construct` (`scenery.cpp:121`), defaulting unseen rows to all-present so the
    /// host guards null `models[col]` pointers while Rust owns exact refcounts.
    pub fn construct_slot(&mut self, model_idx: i32) -> SlotConstructAction {
        let state = self.rows.entry(model_idx).or_insert(CarCollisionSlotState {
            present: [true; 5],
            uses: [0; 5],
        });
        slot_construct_step(state)
    }

    /// Runs `CarPart_Select` state transition and returns the exact host action.
    pub fn select_part(
        &mut self,
        model_idx: i32,
        old_col: i32,
        mode: i32,
        target_col: i32,
    ) -> CarPartSelectAction {
        let state = self.row_mut(model_idx);
        car_part_select_step(state, old_col, mode, target_col)
    }

    /// Runs `Part_Release` state transition and returns the exact host action.
    pub fn release_part(&mut self, model_idx: i32, col: i32) -> PartReleaseAction {
        let state = self.row_mut(model_idx);
        part_release_step(state, col)
    }

    pub fn clear(&mut self) {
        self.rows.clear();
    }
}

/// Per-race counters and global mover flags (`Race_SetMode` / `Race_ResetState`,
/// `src/truck/object_ids.cpp:114-159`, plus `g_st6f6568`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RaceResetState {
    pub race_mode: u16,
    pub flag_6f6620: i32,
    pub flag_6f6568: bool,
    pub prev_6f65b8: u32,
    pub prev_6f65bc: u32,
    pub cur_6f65b8: u32,
    pub cur_6f65bc: u32,
    pub counters_6f65f8: [u32; 6],
    pub counters_6f65ec: [u32; 6],
    pub counters_6f6570: [u32; 12],
    pub counters_6f65a0: [u32; 12],
    pub counters_6f65c8: [u32; 6],
    pub counters_6f6518: [u32; 8],
    pub flag_6f6610: u32,
    pub flag_6f6614: u32,
    pub flag_6f65e8: u32,
    pub flag_6f6618: u32,
}

impl RaceResetState {
    /// Mirrors `Race_SetMode` (`object_ids.cpp:114`).
    pub fn set_mode(&mut self, mode: u16) {
        self.race_mode = mode;
        self.flag_6f6620 = 0;
    }

    /// Mirrors `Race_ResetState` (`object_ids.cpp:143`).
    pub fn reset_state(&mut self) {
        self.prev_6f65b8 = self.cur_6f65b8;
        self.prev_6f65bc = self.cur_6f65bc;
        self.counters_6f65f8 = [0; 6];
        self.counters_6f65ec = [0; 6];
        self.counters_6f6570 = [0; 12];
        self.counters_6f65a0 = [0; 12];
        self.counters_6f65c8 = [0; 6];
        self.flag_6f6610 = 0;
        self.flag_6f6614 = 0;
        self.cur_6f65b8 = 0;
        self.counters_6f6518 = [0; 8];
        self.cur_6f65bc = 0;
        self.flag_6f65e8 = 0;
        self.flag_6f6618 = 0;
    }
}

/// Output of `pack_parked_car_resource` / `pack_scenery_body_resource`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedSceneryResource {
    pub key: i32,
    pub cluster_name: String,
    pub payload: [u8; 156],
    /// `true` for `Scenery_Destroy` (`i392 == 2`, write only if key already exists);
    /// `false` for `ParkedCar_Destroy` (`i392 == 1`, always write).
    pub only_if_existing: bool,
}

/// Spawn parameters for [`super::MoverFleet::spawn_body`].
#[derive(Debug, Clone)]
pub struct SpawnMoverParams {
    pub kind: MoverKind,
    pub host_node: HostNodeHandle,
    pub room: HostNodeHandle,
    pub parent_mat: Mat3x4,
    pub local_mat: Mat3x4,
    pub scale: f32,
    pub net_id: i32,
    pub resource_id: i32,
    /// Optional `ObjectId` pre-allocated by the host shell (`CoreTask::state`) so the shell
    /// and `MoverFleet` share one pool slot instead of double-allocating.
    pub preallocated_object_id: Option<ObjectId>,
    pub node_name: String,
    pub resource_cluster_name: String,
}

impl Default for SpawnMoverParams {
    fn default() -> Self {
        Self {
            kind: MoverKind::RigidBody,
            host_node: HostNodeHandle::NULL,
            room: HostNodeHandle::NULL,
            parent_mat: Mat3x4::IDENTITY,
            local_mat: Mat3x4::IDENTITY,
            scale: 1.0,
            net_id: 0,
            resource_id: 0,
            preallocated_object_id: None,
            node_name: String::new(),
            resource_cluster_name: String::new(),
        }
    }
}

/// Computes raw unsoftened local spin `mat596 * world_spin / inertia` (`MovingItem_Frame`
/// & `MovingItem_SetSpin`, zero softening).
#[inline]
pub(super) fn raw_world_to_local_spin(
    inv_mat: &Mat3x4,
    world_spin: [f32; 3],
    inertia: [f32; 3],
) -> [f32; 3] {
    let i = inv_mat.m;
    let rx = (f64::from(i[3]) * f64::from(world_spin[1])
        + f64::from(i[6]) * f64::from(world_spin[2])
        + f64::from(i[0]) * f64::from(world_spin[0])) as f32;
    let ry = (f64::from(i[4]) * f64::from(world_spin[1])
        + f64::from(i[1]) * f64::from(world_spin[0])
        + f64::from(i[7]) * f64::from(world_spin[2])) as f32;
    let rz = (f64::from(i[5]) * f64::from(world_spin[1])
        + f64::from(i[2]) * f64::from(world_spin[0])
        + f64::from(i[8]) * f64::from(world_spin[2])) as f32;
    [
        if inertia[0] != 0.0 {
            rx / inertia[0]
        } else {
            0.0
        },
        if inertia[1] != 0.0 {
            ry / inertia[1]
        } else {
            0.0
        },
        if inertia[2] != 0.0 {
            rz / inertia[2]
        } else {
            0.0
        },
    ]
}
