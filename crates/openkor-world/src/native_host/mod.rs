//! Pure-Rust [`NativeWorldHost`] and [`NativeHostEnv`] directly composing
//! [`crate::truck_world::TruckWorld`], [`crate::native_scene::NativeSceneAdapter`],
//! [`crate::resource_table::WorldResourceTable`], [`crate::pl1_save::Pl1Profile`],
//! deterministic MSVC 15-bit LCG RNG, `View_BeginFrame` clock,
//! `KeyProfile` input state, and interactive road items (`#![forbid(unsafe_code)]`,
//! Stage `4d-1b`).
//!
//! Splits ownership cleanly into `NativeWorldHost { pub world: TruckWorld, pub env: NativeHostEnv }`
//! so `NativeHostEnv` implements [`crate::host::TruckHost`], [`crate::host::SceneHost`],
//! [`crate::player_view::VehicleHost`], and [`crate::ai_driver::AiDriverHost`] without `unsafe`
//! or borrow conflicts. Simultaneous `&mut dyn AiHost` + `&mut NativeHostEnv` + `&mut TruckCore`
//! calls route through a value-snapshotted `SplitNativeAiHost` that flushes queued
//! `DeferredAiAction`s immediately after each step returns.

mod ai_bridge;
mod env;
mod events;
mod host_impls;
mod load_session;
mod types;
mod world_host;

#[cfg(test)]
mod tests;

pub(crate) use ai_bridge::SplitNativeAiHost;
pub use env::NativeHostEnv;
pub use events::{
    AiBumpHornEvent, BulletVisualEvent, CrashBurstVisualEvent, DebrisBurstVisualEvent,
    FallingTreeVisual, GasPumpExplosionVisualEvent, GasPumpFireColumnVisualEvent,
    MineExplosionVisualEvent, SkidFxVisualEvent, TrailFollowVisualEvent, TreeSwingVisualEvent,
    UiActiveTrigger, UiEndGameKind, UiMovieKind, UiNoticeCardEvent, UiTriggerKind, UiWorldEvents,
    WheelSprayVisualEvent, WorldAchievementSignal,
};
pub use load_session::{WorldLoadPhase, WorldLoadRequest, WorldLoadSession, WorldLoadStepOutcome};
pub use types::{
    HostLog, InteractiveWorldItem, KeyInputState, NativeHostError, RETAIL_ORACLE_RENDER_FLAGS,
    RetailStartOptions, SimClock, TouchDrivingKeys, retail_copter_tuning,
};
pub(crate) use types::{fresh_vehicle_desc, write_cstr_bytes};
pub use world_host::NativeWorldHost;
