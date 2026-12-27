//! Pure-Rust live interactive driving runtime (`LiveGameSession`, `LiveWorldRenderer`)
//! directly composing `NativeWorldHost`, `openkor-render`, `openkor-audio`, `winit`, and `gilrs`
//! (`#![forbid(unsafe_code)]`, Stage `4d-2a`).
//!
//! Guarantees:
//! - Explicit `step_sim(dt_secs)` / `render(engine, alpha)` separation ready for `openkor-ui`
//!   composition (`4d-2b`/`4d-2c`) and Stage 5 FPS unlock.
//! - Zero simulation perturbation from rendering: every temporary `SceneGraph` visibility,
//!   transform, or switch mutation made during `render` is saved and restored unconditionally
//!   (even on `RenderError`), preserving bit-exact Oracle v2 snapshots.
//! - Android-safe lifecycle (`on_suspended` / `on_resumed` detach/reattach GPU surface and
//!   pause/resume audio) and zero `std::fs` or stdout/stderr printing in library code.

/// Retail fixed simulation cadence (`60 Hz`).
pub const FIXED_SIM_DT_SECS: f64 = 1.0 / 60.0;
/// Maximum wall-frame `dt` accepted by [`LiveGameSession::step_sim`] (spiral-of-death guard).
pub const MAX_STEP_DT_SECS: f64 = 0.25;
/// Maximum simulation substeps executed per wall frame.
const MAX_SUBSTEPS_PER_FRAME: u32 = 8;

mod config;
mod cutscenes;
mod input_ffb;
mod interp;
mod photo_mode;
mod profiler;
mod renderer;
mod session;
mod steam_bridge;
mod windscreen;

#[cfg(test)]
mod tests;

pub use config::{
    CameraFeelState, FreeCamState, LiveGameConfig, PresentationPacing, TouchCameraGesture,
    TouchCameraState, extract_camera_yaw, next_screenshot_path, rain_sound_gain_for_altitude,
    resolution_from_video_flag,
};
pub use cutscenes::{
    BUILTIN_CUTSCENES, BenchmarkStats, BenchmarkSummary, CutsceneDef, CutsceneKind, CutscenePlayer,
    find_builtin_cutscene,
};
pub use input_ffb::ControllerProfile;
pub use photo_mode::{PhotoCapturePhase, PhotoModeState, PresentationEnvOverride};
pub use profiler::{
    FrameProfiler, PROFILER_HISTORY_CAP, RenderCpuPhase, map_resource_stats, next_trace_export_path,
};
pub use renderer::{LiveWorldRenderer, build_live_weather_params, retail_top_mirror_rects};
pub use session::LiveGameSession;
pub use steam_bridge::SteamBridgeClient;
pub use windscreen::WindscreenRainState;
