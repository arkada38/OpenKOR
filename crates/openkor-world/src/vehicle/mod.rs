//! Owned pure-Rust `VehicleFleet` (`TruckCar` fleet), 80-slot `CarModelRuntime`
//! table (`g_carModels[80]`), `vehicle_seam.h` snapshots, vehicle physics/contact/
//! hit/damage/give-way/placement orchestration, and articulated tractor-trailer
//! hitching (`#![forbid(unsafe_code)]`, Stage `4b-7b2-3b`).
//!
//! Directly composes [`crate::fleet::MoverFleet`], [`crate::cab::CabFleet`],
//! [`crate::copter::CopterSyncFrame`], [`crate::catalog::CarCatalog`],
//! [`crate::truck_world::HistoryRegistry`], [`crate::truck_world::StartupRuntime`],
//! [`crate::truck_world::WeatherRuntime`], [`openkor_ai::world::AiWorld`], and
//! `openkor_physics::{vehicle_state, vehicle_physics, vehicle_engine, hitch}`
//! with 1:1 `src/truck/vehicle.cpp` and `vehicle_seam.cpp` parity.

mod cargo_service;
mod hitch;
mod lifecycle_ops;
mod physics_step;
mod registry;
mod setup;
mod snapshots;
mod types;

#[cfg(test)]
mod tests;

pub use registry::{SpawnVehicleParams, VehicleFleet};
pub use snapshots::{
    CabWheelLampSample, CabWheelSoundSample, NearbyCarSoundSlot, NetVehInHeader, NetVehUnpacked,
    VehicleDrawSnapshot, VehicleLampSnapshot, VehicleSoundSnapshot, net_veh_in_get,
};
pub use types::{
    COPTER_CLUSTER_CAR_TYPE, CabDispatchKind, CarEffectState, CarModelRuntime, GiveWayState,
    OraclePlayerCarSnapshot, SCENERY_CLUSTER_CAR_TYPE_BASE, VEHICLE_HISTORY_LEN, VEHICLE_HIT_SLOTS,
    VEHICLE_RAMP_COUNT, VEHICLE_WEIGHT_COUNT, VehicleBulletKinematics, VehicleCargoHold,
    VehicleDashSnapshot, VehicleDebugRow, VehicleGlobals, VehicleHistoryEntry, VehicleHistoryRing,
    VehicleHitSlot, VehicleHitchState, VehicleHudLightsSnapshot, VehicleKind, VehicleSleepCache,
    VehicleState, VehicleWaterSnapshot, body_pair_impulse, car_type_class, mass_shares,
    ramp_54a330, scenery_cluster_car_type, switch3_set, switches_apply, weights_sum, wheels_mean,
};
