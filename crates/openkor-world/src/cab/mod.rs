//! Pure-Rust owned `VehicleCab` (`TruckCarCab`) state, global physics configuration,
//! and deterministic [`CabFleet`] registry.
//!
//! Directly composes `openkor-physics` pure kernels (`drivetrain`, `vehicle_setup`,
//! `vehicle_physics`, `chassis_step`, `ground_placement`, `hitch`, `vehicle_engine`)
//! and `openkor-world` subsystems (`catalog`, `history`, `scenery`, `startup`, `world_math`,
//! `host`) under `#![forbid(unsafe_code)]`, with zero FFI or C++ dependencies.

mod drivetrain;
mod dynamics;
mod hitch;
mod lifecycle;
mod stepping;
mod types;

#[cfg(test)]
mod tests;

pub use lifecycle::CabFleet;
pub use types::{
    AXIS_X, AXIS_Y, AXIS_Z, CONTROL_RAMP_COUNT, CabAiDriverState, CabDrivetrainState,
    CabEngineControlState, CabNoiseTrigger, CabPhysicsGlobals, CabPoseAndKinematics,
    CabSnapshotState, CabSubStepState, CabWearAndRampsState, CabWheelContactState, CabWheelsState,
    DEFAULT_PARTS1_MATERIAL, HitchBridge, HitchPairParams, NOISE_TRIGGER_COUNT, PATCH_QUAD_COUNT,
    TowedSyncOutput, UNIT_INERTIA, VehicleCabState,
};
