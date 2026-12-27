//! Multi-track hierarchical `FrameProfiler` and zero-`serde` Chrome Trace Event JSON exporter.
//!
//! Tracks CPU simulation, render sub-phases, `wgpu` encode/present/pacer timings, and
//! overlap-safe GPU pass intervals from `openkor-render::PassProfiler` across `Main`,
//! reserved `Worker(u8)`, and `Gpu` tracks.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::time::{Duration, Instant};

use openkor_render::{
    GpuFrameTelemetry, GpuPassSpan, PassTimingSample, RenderEngine, RenderResourceStats,
};
use openkor_ui::{
    FramePhaseBreakdown, FrameProfileSnapshot, GpuTimelineSpan, PassProfileRow, ProfileScopeSample,
    ProfileTrackId, ProfilerResourceStats,
};
use openkor_vfs::Vfs;

/// Rolling frametime history capacity (`240` frames ≈ 4 s at 60 FPS).
pub const PROFILER_HISTORY_CAP: usize = 240;

/// Rolling Chrome Trace export window (`60` frames).
const TRACE_EXPORT_MAX_FRAMES: usize = 60;

/// Maximum hierarchical scopes recorded per frame.
const MAX_SCOPES_PER_FRAME: usize = 160;

/// Render CPU sub-phase tag recorded during `LiveWorldRenderer::render`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderCpuPhase {
    CullCompile,
    Shadows,
    EnvProbe,
    Mirrors,
    MainPrepass,
    Cab,
    Ui,
}

impl RenderCpuPhase {
    #[inline]
    const fn label(self) -> &'static str {
        match self {
            Self::CullCompile => "Cull/Compile",
            Self::Shadows => "ShadowsCPU",
            Self::EnvProbe => "EnvProbeCPU",
            Self::Mirrors => "MirrorsCPU",
            Self::MainPrepass => "Main/PrepassCPU",
            Self::Cab => "CabCPU",
            Self::Ui => "UiCPU",
        }
    }
}

#[derive(Debug, Clone)]
struct RecordedTraceFrame {
    frame_start_us: f64,
    scopes: Vec<ProfileScopeSample>,
}

/// Lightweight per-frame state stored by `FrameProfiler` without sorting history or cloning
/// scopes until `snapshot()` / `set_frozen(true)` is actually observed.
#[derive(Debug, Clone)]
struct LatestFrameData {
    frame_index: u64,
    gpu_timestamps_enabled: bool,
    frame_total_ms: f32,
    fps_instant: f32,
    cpu_active_ms: f32,
    gpu_wall_ms: Option<f32>,
    gpu_sum_ms: Option<f32>,
    gpu_overlap_ratio: Option<f32>,
    phases: FramePhaseBreakdown,
    passes: Vec<PassProfileRow>,
    gpu_spans: Vec<GpuTimelineSpan>,
    resources: ProfilerResourceStats,
}

/// Converts `openkor-render::RenderResourceStats` into headless `openkor-ui::ProfilerResourceStats`.
#[must_use]
pub fn map_resource_stats(src: &RenderResourceStats) -> ProfilerResourceStats {
    ProfilerResourceStats {
        scene_passes: src.frame_pass_stats.scene_passes,
        msaa_color_discards: src.frame_pass_stats.msaa_color_discards,
        depth_discards: src.frame_pass_stats.depth_discards,
        promoted_depth_clears: src.frame_pass_stats.promoted_depth_clears,
        msaa_seed_blits: src.frame_pass_stats.msaa_seed_blits,
        fused_composite_passes: src.frame_pass_stats.fused_composite_passes,
        draw_calls_3d: src.frame_pass_stats.draw_calls_3d,
        instanced_draw_calls_3d: src.frame_pass_stats.instanced_draw_calls_3d,
        instances_drawn_3d: src.frame_pass_stats.instances_drawn_3d,
        flush_count: src.flush_count,
        active_textures: src.active_textures,
        active_static_buffers: src.active_static_buffers,
        cached_scene_pipelines: src.cached_scene_pipelines,
        staged_vertex_bytes_frame: src.staged_vertex_bytes_frame,
        estimated_target_vram_bytes: src.estimated_target_vram_bytes,
        adapter_name: src.adapter_name.clone(),
        backend_name: src.backend_name.clone(),
        hdr_dims: src.hdr_dims,
        scene_dims: src.scene_dims,
        msaa_samples: src.msaa_samples,
    }
}

/// Selects the next unused sequential `openkor_trace_NNNN.json` filename in the VFS root
/// (mirroring `next_screenshot_path`).
#[must_use]
pub fn next_trace_export_path(vfs: &dyn Vfs) -> String {
    let mut max_seen: Option<u32> = None;
    if let Ok(entries) = vfs.list_dir("") {
        for e in entries {
            let lower = e.name.to_ascii_lowercase();
            let stem = lower
                .strip_prefix("openkor_trace_")
                .and_then(|s| s.strip_suffix(".json"));
            if let Some(stem) = stem
                && !stem.is_empty()
                && stem.bytes().all(|b| b.is_ascii_digit())
                && let Ok(n) = stem.parse::<u32>()
            {
                max_seen = Some(max_seen.map_or(n, |cur| cur.max(n)));
            }
        }
    }
    let next = max_seen.map_or(0, |n| n.saturating_add(1)).min(9999);
    format!("openkor_trace_{next:04}.json")
}

/// Computes rolling `(avg_ms, p95_ms, low_1pct_fps, max_ms)` from a non-empty slice of frametimes.
pub(crate) fn compute_rolling_stats(samples: &VecDeque<f32>) -> (f32, f32, f32, f32) {
    if samples.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut sorted: Vec<f32> = samples
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .collect();
    if sorted.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    sorted.sort_by(f32::total_cmp);
    let n = sorted.len();
    let sum: f64 = sorted.iter().map(|&v| f64::from(v)).sum();
    let avg_ms = (sum / n as f64) as f32;
    let p95_idx = ((n.saturating_sub(1)) * 95) / 100;
    let p95_ms = sorted[p95_idx];
    let max_ms = sorted[n - 1];

    // 1% low FPS = 1000 / mean of the slowest 1% frames (at least 1 frame).
    let tail_count = (n / 100).max(1);
    let tail_sum: f64 = sorted[n - tail_count..].iter().map(|&v| f64::from(v)).sum();
    let tail_avg = (tail_sum / tail_count as f64) as f32;
    let low_1pct_fps = if tail_avg > 1.0e-3 {
        1000.0 / tail_avg
    } else {
        0.0
    };
    (avg_ms, p95_ms, low_1pct_fps, max_ms)
}

/// Multi-track hierarchical profiler owned by [`super::LiveGameSession`].
pub struct FrameProfiler {
    session_origin: Instant,
    frame_origin: Option<Instant>,
    last_commit_at: Option<Instant>,
    frame_index: u64,
    frozen: bool,
    cur_phases: FramePhaseBreakdown,
    cur_scopes: Vec<ProfileScopeSample>,
    history_frame_ms: VecDeque<f32>,
    history_gpu_ms: VecDeque<f32>,
    trace_frames: VecDeque<RecordedTraceFrame>,
    latest_frame: Option<LatestFrameData>,
    frozen_snapshot: Option<FrameProfileSnapshot>,
    frozen_trace_frames: Vec<RecordedTraceFrame>,
}

impl Default for FrameProfiler {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameProfiler {
    #[must_use]
    pub fn new() -> Self {
        Self {
            session_origin: Instant::now(),
            frame_origin: None,
            last_commit_at: None,
            frame_index: 0,
            frozen: false,
            cur_phases: FramePhaseBreakdown::default(),
            cur_scopes: Vec::with_capacity(32),
            history_frame_ms: VecDeque::with_capacity(PROFILER_HISTORY_CAP),
            history_gpu_ms: VecDeque::with_capacity(PROFILER_HISTORY_CAP),
            trace_frames: VecDeque::with_capacity(TRACE_EXPORT_MAX_FRAMES),
            latest_frame: None,
            frozen_snapshot: None,
            frozen_trace_frames: Vec::new(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_frozen(&self) -> bool {
        self.frozen
    }

    /// Toggles non-pausing `Freeze Frame` capture without stopping background recording.
    pub fn set_frozen(&mut self, frozen: bool) {
        self.frozen = frozen;
        if frozen {
            if let Some(mut snap) = self.build_latest_snapshot() {
                snap.frozen = true;
                self.frozen_snapshot = Some(snap);
            }
            self.frozen_trace_frames = self.trace_frames.iter().cloned().collect();
        } else {
            self.frozen_snapshot = None;
            self.frozen_trace_frames.clear();
        }
    }

    /// Clears rolling history, trace window, and frozen snapshot.
    pub fn reset(&mut self) {
        self.frozen = false;
        self.frame_origin = None;
        self.last_commit_at = None;
        self.cur_phases = FramePhaseBreakdown::default();
        self.cur_scopes.clear();
        self.history_frame_ms.clear();
        self.history_gpu_ms.clear();
        self.trace_frames.clear();
        self.latest_frame = None;
        self.frozen_snapshot = None;
        self.frozen_trace_frames.clear();
    }

    fn ensure_frame_origin(&mut self, fallback: Instant) -> Instant {
        *self.frame_origin.get_or_insert(fallback)
    }

    /// Records an arbitrary multi-track hierarchical scope using wall-clock `Instant`/`Duration`.
    pub fn record_scope(
        &mut self,
        track: ProfileTrackId,
        depth: u8,
        name: &str,
        start: Instant,
        dur: Duration,
    ) {
        let origin = self.ensure_frame_origin(start);
        let start_us =
            start.saturating_duration_since(origin).as_secs_f64() as f32 * 1000.0 * 1000.0;
        let dur_us = dur.as_secs_f64() as f32 * 1_000_000.0;
        self.record_scope_us(track, depth, name, start_us, dur_us);
    }

    /// Records a multi-track scope directly in microseconds relative to frame start.
    pub fn record_scope_us(
        &mut self,
        track: ProfileTrackId,
        depth: u8,
        name: &str,
        start_us: f32,
        dur_us: f32,
    ) {
        if self.cur_scopes.len() >= MAX_SCOPES_PER_FRAME {
            return;
        }
        self.cur_scopes.push(ProfileScopeSample {
            track,
            depth,
            name: name.to_owned(),
            start_us: if start_us.is_finite() {
                start_us.max(0.0)
            } else {
                0.0
            },
            dur_us: if dur_us.is_finite() {
                dur_us.max(0.0)
            } else {
                0.0
            },
        });
    }

    /// Records the `Sim` (`step_sim`) CPU phase duration.
    ///
    /// If a previous simulation tick never reached `commit_frame` (e.g., while minimized or
    /// after a transient render error), discards the stale uncommitted frame accumulators and
    /// resets `last_commit_at` so resuming never injects a huge phantom CPU/wall-time spike.
    pub fn record_sim(&mut self, start: Instant, dur: Duration) {
        if self.frame_origin.is_some() {
            self.frame_origin = None;
            self.last_commit_at = None;
            self.cur_phases = FramePhaseBreakdown::default();
            self.cur_scopes.clear();
        }
        self.ensure_frame_origin(start);
        self.cur_phases.sim_ms += dur.as_secs_f64() as f32 * 1000.0;
        self.record_scope(ProfileTrackId::Main, 0, "Sim", start, dur);
    }

    /// Records a `Render CPU` sub-phase duration inside `LiveWorldRenderer` or UI build.
    pub fn record_render_phase(&mut self, phase: RenderCpuPhase, start: Instant, dur: Duration) {
        self.ensure_frame_origin(start);
        let ms = dur.as_secs_f64() as f32 * 1000.0;
        self.cur_phases.render_cpu_ms += ms;
        match phase {
            RenderCpuPhase::CullCompile => self.cur_phases.cull_compile_ms += ms,
            RenderCpuPhase::Shadows => self.cur_phases.shadows_cpu_ms += ms,
            RenderCpuPhase::EnvProbe => self.cur_phases.env_probe_cpu_ms += ms,
            RenderCpuPhase::Mirrors => self.cur_phases.mirrors_cpu_ms += ms,
            RenderCpuPhase::MainPrepass => self.cur_phases.main_prepass_cpu_ms += ms,
            RenderCpuPhase::Cab => self.cur_phases.cab_cpu_ms += ms,
            RenderCpuPhase::Ui => self.cur_phases.ui_cpu_ms += ms,
        }
        self.record_scope(ProfileTrackId::Main, 1, phase.label(), start, dur);
    }

    /// Records a top-level `RenderCPU` wrapper duration when sub-phases are not individually split
    /// (e.g. front-end / loading screens).
    pub fn record_render_total_if_empty(&mut self, start: Instant, dur: Duration) {
        self.ensure_frame_origin(start);
        let ms = dur.as_secs_f64() as f32 * 1000.0;
        if self.cur_phases.render_cpu_ms < ms {
            self.cur_phases.render_cpu_ms = ms;
        }
        self.record_scope(ProfileTrackId::Main, 0, "RenderFrame", start, dur);
    }

    /// Commits a completed frame after `RenderEngine::present()` and `FramePacer` wait.
    pub fn commit_frame(
        &mut self,
        engine: Option<&RenderEngine>,
        present_start: Instant,
        present_dur: Duration,
        pacer_start: Instant,
        pacer_dur: Duration,
    ) {
        let gpu_enabled = engine.is_some_and(RenderEngine::gpu_timestamps_enabled);
        let timings = engine
            .map(RenderEngine::completed_frame_timings)
            .unwrap_or(&[]);
        let gpu_frame = engine.and_then(RenderEngine::completed_gpu_frame);
        let swap_acquire_ms = engine.map_or(0.0, RenderEngine::last_present_acquire_ms);
        let res_stats = engine
            .map(|e| map_resource_stats(&e.last_frame_resource_stats()))
            .unwrap_or_default();

        self.commit_frame_raw(
            present_start,
            present_dur,
            swap_acquire_ms,
            pacer_start,
            pacer_dur,
            gpu_enabled,
            timings,
            gpu_frame,
            res_stats,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_frame_raw(
        &mut self,
        present_start: Instant,
        present_dur: Duration,
        swap_acquire_ms: f32,
        pacer_start: Instant,
        pacer_dur: Duration,
        gpu_timestamps_enabled: bool,
        completed_timings: &[PassTimingSample],
        gpu_frame: Option<&GpuFrameTelemetry>,
        resources: ProfilerResourceStats,
    ) {
        let now = Instant::now();
        let origin = self.ensure_frame_origin(present_start);
        let frame_start_us = origin
            .saturating_duration_since(self.session_origin)
            .as_secs_f64()
            * 1_000_000.0;

        self.record_scope(
            ProfileTrackId::Main,
            0,
            "Present",
            present_start,
            present_dur,
        );
        let present_ms = present_dur.as_secs_f64() as f32 * 1000.0;
        let clamped_acquire_ms = if swap_acquire_ms.is_finite() && swap_acquire_ms > 0.0 {
            swap_acquire_ms.min(present_ms)
        } else {
            0.0
        };
        if clamped_acquire_ms > 0.0 {
            self.record_scope(
                ProfileTrackId::Main,
                1,
                "SwapAcquire",
                present_start,
                Duration::from_secs_f64(f64::from(clamped_acquire_ms) * 1.0e-3),
            );
        }
        if !pacer_dur.is_zero() {
            self.record_scope(ProfileTrackId::Main, 0, "PacerWait", pacer_start, pacer_dur);
        }

        let pacer_wait_ms = pacer_dur.as_secs_f64() as f32 * 1000.0;
        let encode_ms: f32 = completed_timings
            .iter()
            .map(|p| {
                if p.cpu_ms.is_finite() {
                    p.cpu_ms.max(0.0)
                } else {
                    0.0
                }
            })
            .sum();

        let wall_total_ms = self
            .last_commit_at
            .map_or_else(
                || now.saturating_duration_since(origin).as_secs_f64() as f32 * 1000.0,
                |prev| now.saturating_duration_since(prev).as_secs_f64() as f32 * 1000.0,
            )
            .clamp(0.01, 500.0);
        self.last_commit_at = Some(now);

        self.cur_phases.upload_encode_ms = encode_ms;
        self.cur_phases.present_ms = present_ms;
        self.cur_phases.swap_acquire_ms = clamped_acquire_ms;
        self.cur_phases.pacer_wait_ms = pacer_wait_ms;
        self.cur_phases.frame_total_ms = wall_total_ms;

        // `render_cpu_ms` spans scene traversal + staging; `encode_ms` executes inside `present()`.
        let cpu_active_ms = self.cur_phases.sim_ms + self.cur_phases.render_cpu_ms + encode_ms;

        let gpu_wall_ms = gpu_frame.map(|g| g.wall_ms);
        let gpu_sum_ms = gpu_frame.map(|g| g.sum_ms);
        let gpu_overlap_ratio = gpu_frame.map(|g| g.overlap_ratio);

        let gpu_tail_by_label = gpu_frame
            .map(|g| compute_gpu_tail_ms_by_label(&g.spans))
            .unwrap_or_default();

        let mut passes = Vec::with_capacity(completed_timings.len());
        for pt in completed_timings {
            let gpu_entry = gpu_frame.and_then(|g| g.passes.iter().find(|p| p.label == pt.label));
            let gpu_tail_ms = gpu_tail_by_label
                .get(pt.label.as_str())
                .copied()
                .or_else(|| gpu_entry.map(|g| g.union_ms))
                .or(pt.gpu_ms);
            passes.push(PassProfileRow {
                label: pt.label.clone(),
                cpu_ms: pt.cpu_ms,
                gpu_tail_ms,
                gpu_union_ms: gpu_entry.map(|g| g.union_ms).or(pt.gpu_ms),
                gpu_sum_ms: gpu_entry.map(|g| g.sum_ms).or(pt.gpu_ms),
                sub_pass_count: gpu_entry.map_or(1, |g| g.sub_pass_count),
            });
        }

        let mut gpu_spans = Vec::new();
        if let Some(g) = gpu_frame {
            for sp in &g.spans {
                gpu_spans.push(GpuTimelineSpan {
                    label: sp.label.clone(),
                    start_us: sp.start_us,
                    dur_us: sp.dur_us,
                });
                self.record_scope_us(ProfileTrackId::Gpu, 0, &sp.label, sp.start_us, sp.dur_us);
            }
        }

        if self.history_frame_ms.len() >= PROFILER_HISTORY_CAP {
            self.history_frame_ms.pop_front();
        }
        self.history_frame_ms.push_back(wall_total_ms);
        if self.history_gpu_ms.len() >= PROFILER_HISTORY_CAP {
            self.history_gpu_ms.pop_front();
        }
        self.history_gpu_ms.push_back(gpu_wall_ms.unwrap_or(0.0));

        let fps_instant = if wall_total_ms > 1.0e-3 {
            1000.0 / wall_total_ms
        } else {
            0.0
        };

        self.frame_index = self.frame_index.wrapping_add(1);
        let scopes = core::mem::take(&mut self.cur_scopes);

        if self.trace_frames.len() >= TRACE_EXPORT_MAX_FRAMES {
            self.trace_frames.pop_front();
        }
        self.trace_frames.push_back(RecordedTraceFrame {
            frame_start_us,
            scopes,
        });

        self.latest_frame = Some(LatestFrameData {
            frame_index: self.frame_index,
            gpu_timestamps_enabled,
            frame_total_ms: wall_total_ms,
            fps_instant,
            cpu_active_ms,
            gpu_wall_ms,
            gpu_sum_ms,
            gpu_overlap_ratio,
            phases: self.cur_phases,
            passes,
            gpu_spans,
            resources,
        });

        if self.frozen && self.frozen_snapshot.is_none() {
            if let Some(mut latched) = self.build_latest_snapshot() {
                latched.frozen = true;
                self.frozen_snapshot = Some(latched);
            }
            self.frozen_trace_frames = self.trace_frames.iter().cloned().collect();
        }

        self.frame_origin = None;
        self.cur_phases = FramePhaseBreakdown::default();
    }

    fn build_latest_snapshot(&self) -> Option<FrameProfileSnapshot> {
        let latest = self.latest_frame.as_ref()?;
        let (avg_ms, p95_ms, low_1pct_fps, max_ms) = compute_rolling_stats(&self.history_frame_ms);
        let fps_avg = if avg_ms > 1.0e-3 {
            1000.0 / avg_ms
        } else {
            0.0
        };
        let scopes = self
            .trace_frames
            .back()
            .map(|f| f.scopes.clone())
            .unwrap_or_default();
        Some(FrameProfileSnapshot {
            frame_index: latest.frame_index,
            frozen: false,
            gpu_timestamps_enabled: latest.gpu_timestamps_enabled,
            frame_total_ms: latest.frame_total_ms,
            fps_instant: latest.fps_instant,
            fps_avg,
            avg_ms,
            p95_ms,
            low_1pct_fps,
            max_ms,
            cpu_active_ms: latest.cpu_active_ms,
            gpu_wall_ms: latest.gpu_wall_ms,
            gpu_sum_ms: latest.gpu_sum_ms,
            gpu_overlap_ratio: latest.gpu_overlap_ratio,
            phases: latest.phases,
            history_frame_ms: self.history_frame_ms.iter().copied().collect(),
            history_gpu_ms: self.history_gpu_ms.iter().copied().collect(),
            scopes,
            passes: latest.passes.clone(),
            gpu_spans: latest.gpu_spans.clone(),
            resources: latest.resources.clone(),
        })
    }

    /// Returns the active snapshot for UI display (frozen snapshot when frozen, else lazily built latest).
    #[must_use]
    pub fn snapshot(&self) -> Option<FrameProfileSnapshot> {
        if self.frozen {
            self.frozen_snapshot
                .clone()
                .or_else(|| self.build_latest_snapshot())
        } else {
            self.build_latest_snapshot()
        }
    }

    /// Serializes the captured multi-track trace window as Chrome Trace Event JSON
    /// (directly loadable in `ui.perfetto.dev` and `chrome://tracing`) with zero `serde`.
    ///
    /// To prevent Perfetto `slice_spill_overlapping_complete_event` errors:
    /// - CPU tracks (`Main`, `Worker N`) enforce strict call-stack nesting / disjointness in exact
    ///   `0.1 us` integer ticks.
    /// - GPU spans emit both a strictly non-overlapping `GPU Tail` track (`tid: 2`, real fragment
    ///   retirement deltas) and greedy interval-packed `GPU Raw 0..K` tracks (`tid: 100 + lane`)
    ///   preserving full TBDR overlap intervals without spilling.
    #[must_use]
    pub fn export_chrome_trace_json(&self) -> String {
        let frames: Vec<&RecordedTraceFrame> =
            if self.frozen && !self.frozen_trace_frames.is_empty() {
                self.frozen_trace_frames.iter().collect()
            } else {
                self.trace_frames.iter().collect()
            };

        let mut cpu_tracks: BTreeSet<ProfileTrackId> = BTreeSet::new();
        cpu_tracks.insert(ProfileTrackId::Main);
        let mut cpu_events: BTreeMap<ProfileTrackId, Vec<(u64, u64, u8, &str)>> = BTreeMap::new();
        let mut gpu_tail_events: Vec<(u64, u64, &str)> = Vec::new();
        let mut gpu_raw_all: Vec<(u64, u64, &str)> = Vec::new();
        let mut gpu_tail_watermark: u64 = 0;

        for f in &frames {
            let mut frame_gpu: Vec<(u64, u64, &str)> = Vec::new();
            for s in &f.scopes {
                let start_us = (f.frame_start_us + f64::from(s.start_us)).max(0.0);
                let dur_us = f64::from(s.dur_us).max(0.0);
                let s_t = (start_us * 10.0).round() as u64;
                let e_t = ((start_us + dur_us) * 10.0).round() as u64;
                let e_t = e_t.max(s_t);
                match s.track {
                    ProfileTrackId::Gpu => {
                        frame_gpu.push((s_t, e_t, s.name.as_str()));
                        gpu_raw_all.push((s_t, e_t, s.name.as_str()));
                    }
                    track => {
                        cpu_tracks.insert(track);
                        cpu_events.entry(track).or_default().push((
                            s_t,
                            e_t,
                            s.depth,
                            s.name.as_str(),
                        ));
                    }
                }
            }
            // Incremental GPU completion slices sorted by `(end, start)`.
            frame_gpu.sort_by_key(|&(s, e, _)| (e, s));
            for (s, e, name) in frame_gpu {
                let eff_s = gpu_tail_watermark.max(s);
                if e > eff_s {
                    gpu_tail_events.push((eff_s, e, name));
                    gpu_tail_watermark = e;
                }
            }
        }

        // Pack raw overlapping GPU spans into strictly non-overlapping lanes (`GPU Raw 0..K`).
        gpu_raw_all.sort_by_key(|&(s, e, _)| (s, e));
        let mut gpu_lane_ends: Vec<u64> = Vec::new();
        let mut gpu_raw_packed: Vec<(u32, u64, u64, &str)> = Vec::with_capacity(gpu_raw_all.len());
        for (s, e, name) in gpu_raw_all {
            let lane = if let Some(idx) = gpu_lane_ends.iter().position(|&end| end <= s) {
                gpu_lane_ends[idx] = e;
                idx
            } else {
                gpu_lane_ends.push(e);
                gpu_lane_ends.len() - 1
            };
            gpu_raw_packed.push((100 + lane as u32, s, e, name));
        }

        let mut out = String::with_capacity(frames.len() * 640 + 512);
        out.push_str("{\"displayTimeUnit\":\"ms\",\"traceEvents\":[\n");

        // Process & thread metadata events
        out.push_str(
            "  {\"name\":\"process_name\",\"ph\":\"M\",\"pid\":1,\"tid\":0,\"args\":{\"name\":\"OpenKOR\"}}",
        );
        for track in &cpu_tracks {
            let tid = track.trace_tid();
            push_thread_meta(&mut out, tid, &track.label(), tid);
        }
        if !gpu_tail_events.is_empty() || !gpu_raw_packed.is_empty() {
            push_thread_meta(&mut out, ProfileTrackId::Gpu.trace_tid(), "GPU Tail", 20);
            for lane in 0..gpu_lane_ends.len() {
                let tid = 100 + lane as u32;
                let label = format!("GPU Raw {lane}");
                push_thread_meta(&mut out, tid, &label, tid);
            }
        }

        // Strictly nested / disjoint CPU events
        for (track, mut events) in cpu_events {
            events.sort_by_key(|&(s, e, depth, _)| (s, Reverse(e), depth));
            let cat = match track {
                ProfileTrackId::Main => "cpu",
                ProfileTrackId::Worker(_) => "worker",
                ProfileTrackId::Gpu => "gpu",
            };
            let tid = track.trace_tid();
            let mut active: Vec<(u8, u64)> = Vec::new();
            for (mut s, mut e, depth, name) in events {
                while active.last().is_some_and(|&(_, top_end)| top_end <= s) {
                    active.pop();
                }
                while let Some(&(top_depth, top_end)) = active.last() {
                    if top_depth < depth {
                        break;
                    }
                    active.pop();
                    s = s.max(top_end);
                    while active.last().is_some_and(|&(_, end)| end <= s) {
                        active.pop();
                    }
                }
                if let Some(&(_, parent_end)) = active.last() {
                    e = e.min(parent_end);
                }
                e = e.max(s);
                push_complete_event(&mut out, name, cat, tid, s, e - s);
                if e > s {
                    active.push((depth, e));
                }
            }
        }

        // Strictly non-overlapping GPU Tail slices (`tid: 2`)
        for (s, e, name) in gpu_tail_events {
            push_complete_event(
                &mut out,
                name,
                "gpu_tail",
                ProfileTrackId::Gpu.trace_tid(),
                s,
                e - s,
            );
        }

        // Strictly non-overlapping interval-packed GPU Raw lanes (`tid: 100 + lane`)
        for (tid, s, e, name) in gpu_raw_packed {
            push_complete_event(&mut out, name, "gpu_raw", tid, s, e - s);
        }

        out.push_str("\n]}\n");
        out
    }

    /// Writes the Chrome Trace JSON atomically to the next sequential `openkor_trace_NNNN.json`
    /// file in `vfs`, returning the written path or a descriptive error string.
    pub fn export_chrome_trace_to_vfs(&self, vfs: &dyn Vfs) -> Result<String, String> {
        let path = next_trace_export_path(vfs);
        let json = self.export_chrome_trace_json();
        vfs.write_atomic(&path, json.as_bytes())
            .map_err(|e| format!("Ошибка записи {path}: {e}"))?;
        Ok(path)
    }
}

/// Computes each GPU pass label's incremental completion delta (`end - max(prev_end, start)`)
/// in milliseconds, revealing true fragment-retirement work on TBDR GPUs where fullscreen passes
/// launch early vertex work and queue behind earlier passes.
fn compute_gpu_tail_ms_by_label(spans: &[GpuPassSpan]) -> BTreeMap<&str, f32> {
    let mut ordered: Vec<(f32, f32, &str)> = spans
        .iter()
        .filter(|sp| sp.start_us.is_finite() && sp.dur_us.is_finite() && sp.dur_us >= 0.0)
        .map(|sp| (sp.start_us, sp.start_us + sp.dur_us, sp.label.as_str()))
        .collect();
    ordered.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.total_cmp(&b.0)));

    let mut by_label: BTreeMap<&str, f32> = BTreeMap::new();
    let mut watermark_us: f32 = 0.0;
    for (start_us, end_us, label) in ordered {
        let eff_start = watermark_us.max(start_us);
        let delta_ms = (end_us - eff_start).max(0.0) / 1000.0;
        *by_label.entry(label).or_insert(0.0) += delta_ms;
        watermark_us = watermark_us.max(end_us);
    }
    by_label
}

fn push_thread_meta(out: &mut String, tid: u32, name: &str, sort_index: u32) {
    let _ = write!(
        out,
        ",\n  {{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":{tid},\"args\":{{\"name\":\""
    );
    push_json_escaped(out, name);
    let _ = write!(
        out,
        "\"}}}},\n  {{\"name\":\"thread_sort_index\",\"ph\":\"M\",\"pid\":1,\"tid\":{tid},\"args\":{{\"sort_index\":{sort_index}}}}}"
    );
}

fn push_complete_event(
    out: &mut String,
    name: &str,
    cat: &str,
    tid: u32,
    ts_tenths: u64,
    dur_tenths: u64,
) {
    out.push_str(",\n  {\"name\":\"");
    push_json_escaped(out, name);
    let _ = write!(
        out,
        "\",\"cat\":\"{cat}\",\"ph\":\"X\",\"pid\":1,\"tid\":{tid},\"ts\":{}.{},\"dur\":{}.{}}}",
        ts_tenths / 10,
        ts_tenths % 10,
        dur_tenths / 10,
        dur_tenths % 10
    );
}

fn push_json_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use openkor_render::GpuPassTiming;
    use openkor_vfs::MemoryVfs;

    #[test]
    fn rolling_stats_percentiles_and_1pct_low_are_accurate() {
        let mut ring = VecDeque::new();
        for i in 1..=100 {
            ring.push_back(i as f32); // 1.0 ..= 100.0 ms
        }
        let (avg, p95, low_1pct, max_ms) = compute_rolling_stats(&ring);
        assert!((avg - 50.5).abs() < 1e-4);
        assert!((p95 - 95.0).abs() < 1e-4);
        assert!((max_ms - 100.0).abs() < 1e-4);
        // Slowest 1% of 100 frames is the single 100.0 ms frame -> 10.0 FPS.
        assert!((low_1pct - 10.0).abs() < 1e-4);
    }

    #[test]
    fn freeze_frame_latches_snapshot_and_trace_exports_worker_and_gpu_tracks() {
        let mut prof = FrameProfiler::new();
        let t0 = Instant::now();
        prof.record_sim(t0, Duration::from_micros(800));
        prof.record_render_phase(RenderCpuPhase::Shadows, t0, Duration::from_micros(600));
        prof.record_scope_us(ProfileTrackId::Worker(0), 0, "ParallelCull", 200.0, 450.0);

        let gpu = GpuFrameTelemetry {
            frame_id: 1,
            wall_ms: 8.5,
            sum_ms: 17.0,
            overlap_ratio: 2.0,
            passes: vec![GpuPassTiming {
                label: "SSR".to_owned(),
                union_ms: 3.2,
                sum_ms: 6.4,
                sub_pass_count: 3,
            }],
            spans: vec![GpuPassSpan {
                label: "SSR".to_owned(),
                start_us: 1000.0,
                dur_us: 3200.0,
            }],
        };
        let timings = vec![PassTimingSample {
            label: "SSR".to_owned(),
            cpu_ms: 0.05,
            gpu_ms: Some(3.2),
        }];
        prof.commit_frame_raw(
            t0,
            Duration::from_micros(400),
            0.0,
            t0,
            Duration::from_micros(100),
            true,
            &timings,
            Some(&gpu),
            ProfilerResourceStats::default(),
        );

        let snap1 = prof.snapshot().expect("snapshot committed");
        assert_eq!(snap1.frame_index, 1);
        assert!(!snap1.frozen);
        assert_eq!(snap1.gpu_wall_ms, Some(8.5));
        assert_eq!(snap1.passes[0].gpu_union_ms, Some(3.2));
        assert_eq!(snap1.passes[0].sub_pass_count, 3);

        // Freeze capture, then commit a second frame -> frozen snapshot remains frame 1.
        prof.set_frozen(true);
        assert!(prof.is_frozen());
        prof.commit_frame_raw(
            Instant::now(),
            Duration::from_micros(900),
            0.0,
            Instant::now(),
            Duration::ZERO,
            true,
            &[],
            None,
            ProfilerResourceStats::default(),
        );
        let snap_frozen = prof.snapshot().expect("frozen snapshot");
        assert!(snap_frozen.frozen);
        assert_eq!(snap_frozen.frame_index, 1);

        // Export Chrome Trace sequentially via Vfs and verify well-formed JSON content.
        let vfs = MemoryVfs::new();
        let p0 = prof.export_chrome_trace_to_vfs(&vfs).expect("export 0000");
        assert_eq!(p0, "openkor_trace_0000.json");
        let p1 = prof.export_chrome_trace_to_vfs(&vfs).expect("export 0001");
        assert_eq!(p1, "openkor_trace_0001.json");

        let json = String::from_utf8(vfs.read(&p0).unwrap()).unwrap();
        assert!(json.starts_with("{\"displayTimeUnit\":\"ms\",\"traceEvents\":["));
        assert!(json.trim_end().ends_with("]}"));
        assert!(json.contains("\"name\":\"Worker 0\""));
        assert!(json.contains("\"name\":\"ParallelCull\""));
        assert!(json.contains("\"tid\":10"));
        assert!(json.contains("\"name\":\"GPU Tail\""));
        assert!(json.contains("\"name\":\"GPU Raw 0\""));
        assert!(json.contains("\"name\":\"SSR\""));
        assert!(json.contains("\"ph\":\"X\""));

        // Unfreeze returns latest frame (frame 2); reset clears history.
        prof.set_frozen(false);
        assert_eq!(prof.snapshot().unwrap().frame_index, 2);
        prof.reset();
        assert!(prof.snapshot().is_none());
    }

    #[test]
    fn uncommitted_sim_ticks_while_minimized_do_not_accumulate_into_next_frame() {
        let mut prof = FrameProfiler::new();
        let t0 = Instant::now();
        // Simulate 5 skipped minimized ticks where `on_render` / `commit_frame` never runs.
        for _ in 0..5 {
            prof.record_sim(t0, Duration::from_millis(2));
        }
        // Final visible tick commits -> must only reflect the single last tick (2 ms), not 10 ms.
        prof.commit_frame_raw(
            t0,
            Duration::from_micros(200),
            0.0,
            t0,
            Duration::ZERO,
            false,
            &[],
            None,
            ProfilerResourceStats::default(),
        );
        let snap = prof.snapshot().expect("committed snapshot");
        assert!(
            (snap.phases.sim_ms - 2.0).abs() < 0.05,
            "stale minimized ticks must be discarded; got sim_ms={}",
            snap.phases.sim_ms
        );
        assert_eq!(
            snap.scopes.iter().filter(|s| s.name == "Sim").count(),
            1,
            "only the final committed tick's Sim scope should appear"
        );
    }

    #[test]
    fn tbdr_gpu_tail_delta_and_zero_spill_perfetto_export_invariant() {
        let mut prof = FrameProfiler::new();
        let t0 = Instant::now();
        // Record nested + slightly overlapping CPU scopes and heavy TBDR overlapping GPU spans.
        prof.record_sim(t0, Duration::from_micros(500));
        prof.record_scope_us(ProfileTrackId::Main, 0, "RenderFrame", 600.0, 2000.0);
        prof.record_scope_us(ProfileTrackId::Main, 1, "ShadowsCPU", 600.0, 900.0);
        // Intentionally overshoot parent end by 5 us to verify nesting clamp.
        prof.record_scope_us(ProfileTrackId::Main, 1, "Main/PrepassCPU", 1495.0, 1110.0);

        let gpu = GpuFrameTelemetry {
            frame_id: 1,
            wall_ms: 4.46,
            sum_ms: 17.7,
            overlap_ratio: 3.97,
            passes: vec![
                GpuPassTiming {
                    label: "SceneHDR".to_owned(),
                    union_ms: 1.80,
                    sum_ms: 1.80,
                    sub_pass_count: 1,
                },
                GpuPassTiming {
                    label: "SSR".to_owned(),
                    union_ms: 3.00,
                    sum_ms: 3.00,
                    sub_pass_count: 1,
                },
                GpuPassTiming {
                    label: "Cab3D".to_owned(),
                    union_ms: 3.70,
                    sum_ms: 3.70,
                    sub_pass_count: 1,
                },
                GpuPassTiming {
                    label: "Bloom".to_owned(),
                    union_ms: 3.66,
                    sum_ms: 10.78,
                    sub_pass_count: 3,
                },
            ],
            spans: vec![
                GpuPassSpan {
                    label: "SceneHDR".to_owned(),
                    start_us: 500.0,
                    dur_us: 1800.0,
                },
                GpuPassSpan {
                    label: "SSR".to_owned(),
                    start_us: 600.0,
                    dur_us: 3000.0,
                },
                GpuPassSpan {
                    label: "Cab3D".to_owned(),
                    start_us: 700.0,
                    dur_us: 3700.0,
                },
                GpuPassSpan {
                    label: "Bloom".to_owned(),
                    start_us: 800.0,
                    dur_us: 3630.0,
                },
                GpuPassSpan {
                    label: "Bloom".to_owned(),
                    start_us: 850.0,
                    dur_us: 3595.0,
                },
                GpuPassSpan {
                    label: "Bloom".to_owned(),
                    start_us: 900.0,
                    dur_us: 3560.0,
                },
            ],
        };
        let timings = vec![
            PassTimingSample {
                label: "SceneHDR".to_owned(),
                cpu_ms: 0.05,
                gpu_ms: Some(1.80),
            },
            PassTimingSample {
                label: "SSR".to_owned(),
                cpu_ms: 0.01,
                gpu_ms: Some(3.00),
            },
            PassTimingSample {
                label: "Cab3D".to_owned(),
                cpu_ms: 0.01,
                gpu_ms: Some(3.70),
            },
            PassTimingSample {
                label: "Bloom".to_owned(),
                cpu_ms: 0.01,
                gpu_ms: Some(3.66),
            },
        ];
        prof.commit_frame_raw(
            t0 + Duration::from_micros(2600),
            Duration::from_micros(400),
            0.25,
            t0 + Duration::from_micros(3000),
            Duration::ZERO,
            true,
            &timings,
            Some(&gpu),
            ProfilerResourceStats::default(),
        );

        let snap = prof.snapshot().expect("snapshot");
        assert!(
            (snap.phases.swap_acquire_ms - 0.25).abs() < 1e-3,
            "swap_acquire_ms should be recorded, got {}",
            snap.phases.swap_acquire_ms
        );
        assert!(
            snap.scopes
                .iter()
                .any(|s| s.name == "SwapAcquire" && s.depth == 1),
            "SwapAcquire child scope must be nested inside Present"
        );
        let tail_of = |name: &str| {
            snap.passes
                .iter()
                .find(|p| p.label == name)
                .and_then(|p| p.gpu_tail_ms)
                .expect("tail")
        };
        assert!((tail_of("SceneHDR") - 1.80).abs() < 1e-3);
        assert!((tail_of("SSR") - 1.30).abs() < 1e-3);
        assert!((tail_of("Cab3D") - 0.80).abs() < 1e-3);
        assert!(
            (tail_of("Bloom") - 0.06).abs() < 1e-3,
            "Bloom tail should be ~0.06 ms, got {}",
            tail_of("Bloom")
        );

        // Verify Perfetto zero-spill invariant across EVERY exported tid.
        let json = prof.export_chrome_trace_json();
        let mut by_tid: BTreeMap<u32, Vec<(u64, u64)>> = BTreeMap::new();
        for line in json.lines() {
            if !line.contains("\"ph\":\"X\"") {
                continue;
            }
            let parse_u32 = |key: &str| -> u32 {
                let after = line.split(key).nth(1).unwrap();
                let tok = after.split([',', '}']).next().unwrap();
                tok.parse().unwrap()
            };
            let parse_tenths = |key: &str| -> u64 {
                let after = line.split(key).nth(1).unwrap();
                let tok = after.split([',', '}']).next().unwrap();
                let (w, f) = tok.split_once('.').unwrap();
                w.parse::<u64>().unwrap() * 10 + f.parse::<u64>().unwrap()
            };
            let tid = parse_u32("\"tid\":");
            let ts = parse_tenths("\"ts\":");
            let dur = parse_tenths("\"dur\":");
            by_tid.entry(tid).or_default().push((ts, ts + dur));
        }

        // Must have Main (1), GPU Tail (2), and packed GPU Raw lanes (100..).
        assert!(by_tid.contains_key(&1));
        assert!(by_tid.contains_key(&2));
        assert!(by_tid.contains_key(&100));
        assert!(by_tid.contains_key(&105)); // 6 overlapping spans -> 6 packed raw lanes

        for (tid, mut intervals) in by_tid {
            intervals.sort_by_key(|&(s, e)| (s, Reverse(e)));
            for i in 0..intervals.len() {
                for j in (i + 1)..intervals.len() {
                    let (sa, ea) = intervals[i];
                    let (sb, eb) = intervals[j];
                    let disjoint = ea <= sb;
                    let nested = sa <= sb && eb <= ea;
                    assert!(
                        disjoint || nested,
                        "Perfetto spill detected on tid={tid}: [{sa},{ea}] vs [{sb},{eb}]"
                    );
                }
            }
        }
    }
}
