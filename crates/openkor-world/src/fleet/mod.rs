//! Owned deterministic pure-Rust fleet for `MovingItem`, `MovingBody`, and
//! `Scenery` entities (`#![forbid(unsafe_code)]`, Stage 4b-7b2-1).
//!
//! Composes all existing pure numerical kernels from [`crate::object_ids`],
//! [`crate::moving_items`], [`crate::moving_bodies`], [`crate::scenery`], and
//! [`openkor_physics::chassis_step`] directly over generational [`crate::ids::MoverId`] handles
//! stored in a deterministic `BTreeMap` with explicit reverse-insertion active
//! traversal matching retail `ListItem_FromNode(g_movingList)` / `ListItem_PrevObj`.

mod body_motion;
mod item_step;
mod registry;
mod scenery_ops;
mod sweeps;
mod types;

#[cfg(test)]
mod tests;

pub use registry::MoverFleet;
pub use sweeps::{CONTACT_SET_LIMIT, ContactSet, shape_sweep_sphere_outside};
pub use types::{
    CarCollisionSlots, DEFAULT_CARRY_EASE_GAIN, DamageSlot, MAX_ITEM_SPEED, MAX_WILD_SPIN,
    MOVING_PRIORITY_LIMIT, MoverKind, MovingBodyState, MovingItemState, NEIGHBOUR_DIST_SENTINEL,
    PackedSceneryResource, RaceResetState, SLOT_DIST_INIT, SceneryBodyExtra, SpawnMoverParams,
    make_vehicle_damage_slots,
};
