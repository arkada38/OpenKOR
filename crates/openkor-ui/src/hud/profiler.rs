//! Headless pure-Rust profiler telemetry and transient render-pass A/B override PODs
//! shared between `openkor-app` (`FrameProfiler`) and `openkor-ui` (`dev_menu` Tab 6 & HUD).

/// Execution track recorded by `FrameProfiler` (future-proof for worker-thread culling/loading).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum ProfileTrackId {
    #[default]
    Main,
    Worker(u8),
    Gpu,
}

impl ProfileTrackId {
    /// Deterministic Chrome Trace thread ID (`tid`) for Perfetto/Chrome Tracing export.
    #[inline]
    #[must_use]
    pub const fn trace_tid(self) -> u32 {
        match self {
            Self::Main => 1,
            Self::Gpu => 2,
            Self::Worker(idx) => 10 + idx as u32,
        }
    }

    /// Human-readable track name for Chrome Trace metadata and UI display.
    #[must_use]
    pub fn label(self) -> String {
        match self {
            Self::Main => "Main".to_owned(),
            Self::Gpu => "GPU".to_owned(),
            Self::Worker(idx) => format!("Worker {idx}"),
        }
    }
}

/// One hierarchical timing span on a profiler track, relative to frame start (`0.0 us`).
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileScopeSample {
    pub track: ProfileTrackId,
    pub depth: u8,
    pub name: String,
    pub start_us: f32,
    pub dur_us: f32,
}

/// Per-pass CPU encoding + overlap-safe GPU tail/union/sum timing row for Tab 6 pass table.
#[derive(Debug, Clone, PartialEq)]
pub struct PassProfileRow {
    pub label: String,
    pub cpu_ms: f32,
    /// Incremental GPU completion delta (`end - max(prev_end, start)`), reflecting true fragment
    /// retirement cost on TBDR GPUs (`None` when `TIMESTAMP_QUERY` unavailable).
    pub gpu_tail_ms: Option<f32>,
    /// Overlap-free merged-interval GPU duration (`None` when `TIMESTAMP_QUERY` unavailable).
    pub gpu_union_ms: Option<f32>,
    /// Raw sum of GPU sub-pass intervals before overlap merging (`None` when unavailable).
    pub gpu_sum_ms: Option<f32>,
    pub sub_pass_count: u32,
}

/// Normalized GPU pass span relative to the earliest GPU pass start of the frame (`0.0 us`).
#[derive(Debug, Clone, PartialEq)]
pub struct GpuTimelineSpan {
    pub label: String,
    pub start_us: f32,
    pub dur_us: f32,
}

/// High-level CPU phase breakdown of one frame in milliseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FramePhaseBreakdown {
    pub frame_total_ms: f32,
    pub sim_ms: f32,
    pub render_cpu_ms: f32,
    pub cull_compile_ms: f32,
    pub shadows_cpu_ms: f32,
    pub env_probe_cpu_ms: f32,
    pub mirrors_cpu_ms: f32,
    pub main_prepass_cpu_ms: f32,
    pub cab_cpu_ms: f32,
    pub ui_cpu_ms: f32,
    pub upload_encode_ms: f32,
    pub present_ms: f32,
    /// Measured swapchain `acquire_surface_frame()` blocking duration in milliseconds.
    pub swap_acquire_ms: f32,
    pub pacer_wait_ms: f32,
}

/// Headless GPU resource, pass-store, and target VRAM counters mirrored from `openkor-render`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProfilerResourceStats {
    pub scene_passes: u32,
    pub msaa_color_discards: u32,
    pub depth_discards: u32,
    pub promoted_depth_clears: u32,
    pub msaa_seed_blits: u32,
    pub fused_composite_passes: u32,
    pub draw_calls_3d: u32,
    pub instanced_draw_calls_3d: u32,
    pub instances_drawn_3d: u32,
    pub flush_count: u32,
    pub active_textures: u32,
    pub active_static_buffers: u32,
    pub cached_scene_pipelines: u32,
    pub staged_vertex_bytes_frame: u64,
    pub estimated_target_vram_bytes: u64,
    pub adapter_name: String,
    pub backend_name: String,
    pub hdr_dims: (u32, u32),
    pub scene_dims: (u32, u32),
    pub msaa_samples: u32,
}

/// Complete completed-frame profiler snapshot delivered via `HudSnapshot` to `dev_menu` Tab 6
/// and the detachable Profiler HUD overlay.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FrameProfileSnapshot {
    pub frame_index: u64,
    pub frozen: bool,
    pub gpu_timestamps_enabled: bool,
    pub frame_total_ms: f32,
    pub fps_instant: f32,
    pub fps_avg: f32,
    pub avg_ms: f32,
    pub p95_ms: f32,
    pub low_1pct_fps: f32,
    pub max_ms: f32,
    /// Active CPU work (`sim + render_cpu + upload_encode`, excluding pacer sleep).
    pub cpu_active_ms: f32,
    /// True GPU wall-clock span (`max(end) - min(start)`) when timestamps are available.
    pub gpu_wall_ms: Option<f32>,
    /// Raw sum of GPU pass durations before TBDR overlap merging.
    pub gpu_sum_ms: Option<f32>,
    /// TBDR/pipeline overlap multiplier (`gpu_sum_ms / gpu_wall_ms`, `>= 1.0`).
    pub gpu_overlap_ratio: Option<f32>,
    pub phases: FramePhaseBreakdown,
    /// Rolling frametime history (oldest -> newest, up to 240 frames) in milliseconds.
    pub history_frame_ms: Vec<f32>,
    /// Rolling GPU wall-clock history aligned with `history_frame_ms` (`0.0` if unavailable).
    pub history_gpu_ms: Vec<f32>,
    /// Multi-track hierarchical scopes for the latest (or frozen) completed frame.
    pub scopes: Vec<ProfileScopeSample>,
    /// Per-pass CPU + overlap-safe GPU timing rows.
    pub passes: Vec<PassProfileRow>,
    /// Normalized GPU timeline spans for Tab 6 lane visualization.
    pub gpu_spans: Vec<GpuTimelineSpan>,
    pub resources: ProfilerResourceStats,
}

/// Persistent display mode for the detachable Profiler HUD overlay (`dev_menu.ini [DEBUG]`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ProfilerHudMode {
    #[default]
    Off = 0,
    Compact = 1,
    Graph = 2,
    Detailed = 3,
}

impl ProfilerHudMode {
    #[inline]
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Off => Self::Compact,
            Self::Compact => Self::Graph,
            Self::Graph => Self::Detailed,
            Self::Detailed => Self::Off,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Compact,
            2 => Self::Graph,
            3 => Self::Detailed,
            _ => Self::Off,
        }
    }

    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Выкл",
            Self::Compact => "Компакт",
            Self::Graph => "График",
            Self::Detailed => "Детально",
        }
    }
}

/// Transient developer A/B render-pass bypass & freeze switches toggled on `dev_menu` Tab 5 (`5. Рендер`).
/// Never persisted to `openkor.ini`, `dev_menu.ini`, or `TRUCK.INI`; reset on world unload.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct DevRenderOverrides {
    pub disable_shadow_csm: bool,
    pub disable_shadow_spot: bool,
    pub disable_env_probe: bool,
    pub disable_side_mirrors: bool,
    pub disable_top_mirror: bool,
    pub disable_gtao: bool,
    pub disable_ssr: bool,
    pub disable_bloom: bool,
    pub disable_fxaa: bool,
    pub disable_cab_3d: bool,
    /// Suppresses EnvProbe cubemap fallback on reflective surfaces so SSR misses render black.
    pub ssr_only: bool,
    /// Holds last GPU CSM shadow cascades and uniforms static across `Free Cam` movement.
    pub freeze_csm: bool,
    /// Holds last GPU EnvProbe cubemap static across movement and weather snaps.
    pub freeze_env_probe: bool,
}

impl DevRenderOverrides {
    #[inline]
    #[must_use]
    pub const fn any_active(self) -> bool {
        self.disable_shadow_csm
            || self.disable_shadow_spot
            || self.disable_env_probe
            || self.disable_side_mirrors
            || self.disable_top_mirror
            || self.disable_gtao
            || self.disable_ssr
            || self.disable_bloom
            || self.disable_fxaa
            || self.disable_cab_3d
            || self.ssr_only
            || self.freeze_csm
            || self.freeze_env_probe
    }

    #[inline]
    #[must_use]
    pub const fn active_count(self) -> usize {
        self.disable_shadow_csm as usize
            + self.disable_shadow_spot as usize
            + self.disable_env_probe as usize
            + self.disable_side_mirrors as usize
            + self.disable_top_mirror as usize
            + self.disable_gtao as usize
            + self.disable_ssr as usize
            + self.disable_bloom as usize
            + self.disable_fxaa as usize
            + self.disable_cab_3d as usize
            + self.ssr_only as usize
            + self.freeze_csm as usize
            + self.freeze_env_probe as usize
    }

    #[inline]
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Clustered Forward+ analytical light-culling overflow summary displayed on Tab 5 (`5. Рендер`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DevClusterLightStats {
    pub active_clusters: u32,
    pub total_assignments: u32,
    pub peak_lights_per_cluster: u32,
    pub overflow_clusters: u32,
    pub dropped_assignments: u32,
}
