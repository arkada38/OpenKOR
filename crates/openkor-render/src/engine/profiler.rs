//! Frame pass profiler (`PassProfiler`): bounded CPU timings via `std::time::Instant` plus
//! opportunistic GPU timings via `wgpu::Features::TIMESTAMP_QUERY` using strictly
//! `RenderPassDescriptor::timestamp_writes` / `ComputePassTimestampWrites` and a non-blocking
//! 6-slot `MAP_READ` ring with exact `u64` tick interval union aggregation.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Maximum passes profiled per flush/frame (bounded for `dev_menu` and query set size).
pub const MAX_PROFILED_PASSES: usize = 64;

/// Maximum raw GPU timeline spans retained per completed frame.
pub const MAX_GPU_TIMELINE_SPANS: usize = 128;

/// Pass labels whose per-cascade/tile/face/subpass CPU and GPU durations are aggregated into one row.
pub(crate) const SHADOW_CSM_PASS_LABEL: &str = "ShadowCSM";
pub(crate) const SHADOW_SPOT_PASS_LABEL: &str = "ShadowSpot";
pub(crate) const ENV_PROBE_PASS_LABEL: &str = "EnvProbe";
pub(crate) const SIDE_MIRROR_PASS_LABEL: &str = "SideMirror";
pub(crate) const PREPASS_PASS_LABEL: &str = "Prepass";
pub(crate) const DEPTH_RESOLVE_PASS_LABEL: &str = "DepthResolve";
pub(crate) const GTAO_PASS_LABEL: &str = "GTAO";
pub(crate) const SSR_PASS_LABEL: &str = "SSR";
pub(crate) const POST_SSR_1X_PASS_LABEL: &str = "PostSsr1x";
pub(crate) const CAB_3D_PASS_LABEL: &str = "Cab3D";
pub(crate) const BLOOM_PASS_LABEL: &str = "Bloom";
pub(crate) const FXAA_PASS_LABEL: &str = "FXAA";

/// Raw GPU timestamp span `(pass_label, start_tick, end_tick)` in exact `u64` GPU ticks.
type RawGpuSpan = (&'static str, u64, u64);

/// Maximum sane GPU pass or frame span in nanoseconds (`10 s`) before discarding runaway counters.
const MAX_SANE_GPU_SPAN_NS: f64 = 10_000_000_000.0;

/// Number of `MAP_READ | COPY_DST` timestamp readback ring slots to survive multi-flush frames.
const TIMESTAMP_RING_SLOTS: usize = 6;

/// Maximum pending in-flight logical frames tracked for multi-flush GPU span reassembly.
const MAX_PENDING_GPU_FRAMES: usize = 8;

/// Single render-pass CPU + optional GPU timing sample.
#[derive(Debug, Clone, PartialEq)]
pub struct PassTimingSample {
    pub label: String,
    pub cpu_ms: f32,
    pub gpu_ms: Option<f32>,
}

/// One normalized GPU pass interval relative to the frame's earliest GPU pass start (`0.0 us`).
#[derive(Debug, Clone, PartialEq)]
pub struct GpuPassSpan {
    pub label: String,
    pub start_us: f32,
    pub dur_us: f32,
}

/// Overlap-safe aggregated GPU timing summary for one pass label within a frame.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuPassTiming {
    pub label: String,
    /// Exact merged-interval union duration in milliseconds (never double-counts TBDR overlap).
    pub union_ms: f32,
    /// Raw sum of sub-pass durations `(end - start)` in milliseconds.
    pub sum_ms: f32,
    /// Number of raw GPU sub-pass spans merged into this label.
    pub sub_pass_count: u32,
}

/// Completed-frame GPU timestamp telemetry built from exact `u64` tick intervals.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuFrameTelemetry {
    pub frame_id: u64,
    /// True GPU wall-clock span `max(end) - min(start)` across the frame in milliseconds.
    pub wall_ms: f32,
    /// Raw sum of all individual pass durations in milliseconds (`>= wall_ms` under overlap).
    pub sum_ms: f32,
    /// Overlap multiplier (`sum_ms / wall_ms`, `>= 1.0` when passes overlap on TBDR/pipelined GPUs).
    pub overlap_ratio: f32,
    /// Per-label overlap-free union and raw sum timings in first-seen order.
    pub passes: Vec<GpuPassTiming>,
    /// Normalized `[start_us, dur_us]` GPU spans for timeline visualization and trace export.
    pub spans: Vec<GpuPassSpan>,
}

/// Merges overlapping or touching `[start, end]` intervals in exact `u64` ticks and returns
/// the total disjoint covered tick length without `f64` mantissa loss or `u64` overflow.
pub(crate) fn merge_tick_intervals(intervals: &mut [(u64, u64)]) -> u64 {
    if intervals.is_empty() {
        return 0;
    }
    intervals.sort_unstable();
    let mut total: u64 = 0;
    let (mut cur_s, mut cur_e) = intervals[0];
    for &(s, e) in &intervals[1..] {
        if s <= cur_e {
            cur_e = cur_e.max(e);
        } else {
            total = total.saturating_add(cur_e.saturating_sub(cur_s));
            cur_s = s;
            cur_e = e;
        }
    }
    total.saturating_add(cur_e.saturating_sub(cur_s))
}

/// Builds overlap-safe [`GpuFrameTelemetry`] from raw `u64` GPU tick intervals, converting only
/// relative tick deltas via `timestamp_period_ns` into microseconds/milliseconds.
pub(crate) fn build_gpu_frame_telemetry(
    frame_id: u64,
    raw_spans: &[(&'static str, u64, u64)],
    timestamp_period_ns: f64,
) -> Option<GpuFrameTelemetry> {
    if !timestamp_period_ns.is_finite() || timestamp_period_ns <= 0.0 || raw_spans.is_empty() {
        return None;
    }

    let mut valid: Vec<(&'static str, u64, u64)> = Vec::with_capacity(raw_spans.len());
    for &(label, start, end) in raw_spans {
        if end < start {
            continue;
        }
        let delta_ns = (end - start) as f64 * timestamp_period_ns;
        if delta_ns.is_finite() && (0.0..=MAX_SANE_GPU_SPAN_NS).contains(&delta_ns) {
            valid.push((label, start, end));
        }
    }
    if valid.is_empty() {
        return None;
    }

    let mut frame_min = valid[0].1;
    let mut frame_max = valid[0].2;
    for &(_, s, e) in &valid[1..] {
        frame_min = frame_min.min(s);
        frame_max = frame_max.max(e);
    }

    // If a counter jump/reset across flushes produced an absurd frame window, retain only the
    // trailing coherent spans within `MAX_SANE_GPU_SPAN_NS` of the latest span's end.
    let frame_window_ns = (frame_max - frame_min) as f64 * timestamp_period_ns;
    if !frame_window_ns.is_finite() || frame_window_ns > MAX_SANE_GPU_SPAN_NS {
        let anchor_end = valid[valid.len() - 1].2;
        let max_ticks = (MAX_SANE_GPU_SPAN_NS / timestamp_period_ns)
            .floor()
            .max(0.0) as u64;
        let floor_tick = anchor_end.saturating_sub(max_ticks);
        valid.retain(|&(_, s, e)| s >= floor_tick && e <= anchor_end);
        if valid.is_empty() {
            return None;
        }
        frame_min = valid[0].1;
        frame_max = valid[0].2;
        for &(_, s, e) in &valid[1..] {
            frame_min = frame_min.min(s);
            frame_max = frame_max.max(e);
        }
    }

    let wall_ticks = frame_max - frame_min;
    let wall_ms = ((wall_ticks as f64) * timestamp_period_ns / 1_000_000.0) as f32;

    let mut sum_ticks: u128 = 0;
    let mut spans: Vec<GpuPassSpan> = Vec::with_capacity(valid.len().min(MAX_GPU_TIMELINE_SPANS));
    let mut grouped: Vec<(&'static str, Vec<(u64, u64)>)> = Vec::new();

    for &(label, s, e) in &valid {
        sum_ticks = sum_ticks.saturating_add(u128::from(e - s));
        if spans.len() < MAX_GPU_TIMELINE_SPANS {
            let start_us = (((s - frame_min) as f64) * timestamp_period_ns / 1_000.0) as f32;
            let dur_us = (((e - s) as f64) * timestamp_period_ns / 1_000.0) as f32;
            spans.push(GpuPassSpan {
                label: label.to_string(),
                start_us,
                dur_us,
            });
        }
        if let Some((_, list)) = grouped.iter_mut().find(|(l, _)| *l == label) {
            list.push((s, e));
        } else if grouped.len() < MAX_PROFILED_PASSES {
            grouped.push((label, vec![(s, e)]));
        }
    }

    let sum_ms = ((sum_ticks as f64) * timestamp_period_ns / 1_000_000.0) as f32;
    let overlap_ratio = if wall_ms > 1.0e-4 {
        (sum_ms / wall_ms).max(1.0)
    } else {
        1.0
    };

    let mut passes = Vec::with_capacity(grouped.len());
    for (label, mut intervals) in grouped {
        let sub_pass_count = intervals.len() as u32;
        let label_sum_ticks: u128 = intervals
            .iter()
            .map(|&(s, e)| u128::from(e.saturating_sub(s)))
            .sum();
        let union_ticks = merge_tick_intervals(&mut intervals);
        let union_ms = ((union_ticks as f64) * timestamp_period_ns / 1_000_000.0) as f32;
        let label_sum_ms = ((label_sum_ticks as f64) * timestamp_period_ns / 1_000_000.0) as f32;
        passes.push(GpuPassTiming {
            label: label.to_string(),
            union_ms,
            sum_ms: label_sum_ms,
            sub_pass_count,
        });
    }

    Some(GpuFrameTelemetry {
        frame_id,
        wall_ms,
        sum_ms,
        overlap_ratio,
        passes,
        spans,
    })
}

enum SlotState {
    Idle,
    Submitted {
        frame_id: u64,
        pass_count: usize,
        labels: [Option<&'static str>; MAX_PROFILED_PASSES],
    },
    Mapping {
        frame_id: u64,
        pass_count: usize,
        labels: [Option<&'static str>; MAX_PROFILED_PASSES],
        ready: Arc<AtomicBool>,
        ok: Arc<AtomicBool>,
    },
}

struct TimestampRingSlot {
    query_set: wgpu::QuerySet,
    resolve_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    state: SlotState,
}

struct PendingGpuFrame {
    frame_id: u64,
    submitted_slots: u32,
    completed_slots: u32,
    closed: bool,
    raw_spans: Vec<(&'static str, u64, u64)>,
}

/// CPU + opportunistic GPU render-pass profiler.
pub(crate) struct PassProfiler {
    gpu_supported: bool,
    timestamp_period_ns: f64,
    ring: Vec<TimestampRingSlot>,
    active_slot: Option<usize>,
    active_pass_count: usize,
    active_labels: [Option<&'static str>; MAX_PROFILED_PASSES],

    current_frame_id: u64,
    flush_cpu: Vec<(&'static str, f32)>,
    pending_gpu_frames: Vec<PendingGpuFrame>,
    last_gpu_frame: Option<GpuFrameTelemetry>,
    completed_gpu_frame: Option<GpuFrameTelemetry>,
    last_timings: Vec<PassTimingSample>,
    completed_frame_timings: Vec<PassTimingSample>,
    reset_frame_on_next_flush: bool,
}

impl PassProfiler {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue, gpu_supported: bool) -> Self {
        let timestamp_period_ns = if gpu_supported {
            f64::from(queue.get_timestamp_period())
        } else {
            0.0
        };
        let usable = gpu_supported && timestamp_period_ns.is_finite() && timestamp_period_ns > 0.0;
        let ring = if usable {
            let query_count = (MAX_PROFILED_PASSES * 2) as u32;
            let buf_bytes = u64::from(query_count) * 8;
            (0..TIMESTAMP_RING_SLOTS)
                .map(|i| {
                    let label = match i {
                        0 => "openkor-ts-qs-0",
                        1 => "openkor-ts-qs-1",
                        2 => "openkor-ts-qs-2",
                        3 => "openkor-ts-qs-3",
                        4 => "openkor-ts-qs-4",
                        _ => "openkor-ts-qs-5",
                    };
                    let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
                        label: Some(label),
                        ty: wgpu::QueryType::Timestamp,
                        count: query_count,
                    });
                    let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("openkor-ts-resolve"),
                        size: buf_bytes,
                        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    });
                    let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("openkor-ts-readback"),
                        size: buf_bytes,
                        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    TimestampRingSlot {
                        query_set,
                        resolve_buf,
                        readback_buf,
                        state: SlotState::Idle,
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        Self {
            gpu_supported: usable,
            timestamp_period_ns,
            ring,
            active_slot: None,
            active_pass_count: 0,
            active_labels: [None; MAX_PROFILED_PASSES],
            current_frame_id: 1,
            flush_cpu: Vec::with_capacity(MAX_PROFILED_PASSES),
            pending_gpu_frames: Vec::with_capacity(MAX_PENDING_GPU_FRAMES),
            last_gpu_frame: None,
            completed_gpu_frame: None,
            last_timings: Vec::new(),
            completed_frame_timings: Vec::new(),
            reset_frame_on_next_flush: true,
        }
    }

    /// Returns `true` when hardware/software `TIMESTAMP_QUERY` profiling is active.
    #[must_use]
    pub(crate) const fn gpu_timestamps_enabled(&self) -> bool {
        self.gpu_supported
    }

    /// Marks the end of a logical frame (`present()`), publishing double-buffered completed-frame
    /// timings and closing GPU span accumulation for the finished `frame_id`.
    pub(crate) fn mark_frame_complete(&mut self) {
        let finished_id = self.current_frame_id;
        if let Some(pending) = self
            .pending_gpu_frames
            .iter_mut()
            .find(|p| p.frame_id == finished_id)
        {
            pending.closed = true;
            if pending.completed_slots >= pending.submitted_slots {
                self.finalize_completed_gpu_frame(finished_id);
            }
        }
        self.publish_completed_frame_timings();
        self.current_frame_id = self.current_frame_id.wrapping_add(1).max(1);
        self.reset_frame_on_next_flush = true;
    }

    /// Returns the latest bounded pass-timing samples (`<= MAX_PROFILED_PASSES`), updated per
    /// flush for offscreen test compatibility.
    #[must_use]
    pub(crate) fn last_timings(&self) -> &[PassTimingSample] {
        &self.last_timings
    }

    /// Returns the double-buffered completed-frame pass timings published on `mark_frame_complete()`.
    #[must_use]
    pub(crate) fn completed_frame_timings(&self) -> &[PassTimingSample] {
        if self.completed_frame_timings.is_empty() {
            &self.last_timings
        } else {
            &self.completed_frame_timings
        }
    }

    /// Returns the latest resolved overlap-safe GPU frame telemetry (preferring a fully reassembled
    /// multi-flush completed frame when available, falling back to the latest single-flush frame).
    #[must_use]
    pub(crate) fn completed_gpu_frame(&self) -> Option<&GpuFrameTelemetry> {
        self.completed_gpu_frame
            .as_ref()
            .or(self.last_gpu_frame.as_ref())
    }

    /// Drains any completed GPU readback slots non-blockingly and reserves an `Idle` ring slot
    /// for the upcoming command-buffer flush. If all slots are busy (`Submitted`/`Mapping`),
    /// gracefully skips GPU capture for this flush without blocking or panicking.
    pub(crate) fn begin_flush(&mut self, device: &wgpu::Device) {
        self.flush_cpu.clear();
        self.active_slot = None;
        self.active_pass_count = 0;
        self.active_labels = [None; MAX_PROFILED_PASSES];

        if !self.gpu_supported {
            return;
        }
        self.drain_ready_slots(device);

        for (idx, slot) in self.ring.iter().enumerate() {
            if matches!(slot.state, SlotState::Idle) {
                self.active_slot = Some(idx);
                break;
            }
        }
    }

    /// Allocates a `(slot_idx, begin, end)` timestamp query token inside the active ring slot (if any)
    /// for use strictly in `RenderPassDescriptor::timestamp_writes` via [`Self::timestamp_writes`].
    pub(crate) fn reserve_pass_timestamps(
        &mut self,
        label: &'static str,
    ) -> Option<(usize, u32, u32)> {
        let slot_idx = self.active_slot?;
        if self.active_pass_count >= MAX_PROFILED_PASSES {
            return None;
        }
        let pass_idx = self.active_pass_count;
        self.active_labels[pass_idx] = Some(label);
        self.active_pass_count += 1;
        let base = (pass_idx * 2) as u32;
        Some((slot_idx, base, base + 1))
    }

    /// Resolves a reserved `(slot_idx, begin, end)` token into a `RenderPassTimestampWrites`.
    #[must_use]
    pub(crate) fn timestamp_writes(
        &self,
        token: Option<(usize, u32, u32)>,
    ) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let (slot_idx, begin, end) = token?;
        let slot = self.ring.get(slot_idx)?;
        Some(wgpu::RenderPassTimestampWrites {
            query_set: &slot.query_set,
            beginning_of_pass_write_index: Some(begin),
            end_of_pass_write_index: Some(end),
        })
    }

    /// Resolves a reserved `(slot_idx, begin, end)` token into a `ComputePassTimestampWrites`.
    #[must_use]
    pub(crate) fn compute_timestamp_writes(
        &self,
        token: Option<(usize, u32, u32)>,
    ) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let (slot_idx, begin, end) = token?;
        let slot = self.ring.get(slot_idx)?;
        Some(wgpu::ComputePassTimestampWrites {
            query_set: &slot.query_set,
            beginning_of_pass_write_index: Some(begin),
            end_of_pass_write_index: Some(end),
        })
    }

    /// Records the CPU encoding duration of a completed render pass, merging repeated labels
    /// in-place before checking `MAX_PROFILED_PASSES` so CPU and GPU pass tables align 1:1.
    pub(crate) fn record_cpu_pass(&mut self, label: &'static str, elapsed: Duration) {
        let ms = elapsed.as_secs_f64() as f32 * 1000.0;
        if let Some(existing) = self.flush_cpu.iter_mut().find(|(l, _)| *l == label) {
            existing.1 += ms;
            return;
        }
        if self.flush_cpu.len() < MAX_PROFILED_PASSES {
            self.flush_cpu.push((label, ms));
        }
    }

    /// Resolves written timestamp queries into the active slot's `MAP_READ` buffer before submit.
    pub(crate) fn resolve_before_submit(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let Some(slot_idx) = self.active_slot.take() else {
            return;
        };
        let count = self.active_pass_count;
        if count == 0 {
            return;
        }
        let frame_id = self.current_frame_id;
        let query_count = (count * 2) as u32;
        let copy_bytes = u64::from(query_count) * 8;
        let slot = &mut self.ring[slot_idx];
        encoder.resolve_query_set(&slot.query_set, 0..query_count, &slot.resolve_buf, 0);
        encoder.copy_buffer_to_buffer(&slot.resolve_buf, 0, &slot.readback_buf, 0, copy_bytes);
        slot.state = SlotState::Submitted {
            frame_id,
            pass_count: count,
            labels: self.active_labels,
        };
        self.register_pending_gpu_slot(frame_id);
    }

    /// Kicks off non-blocking `map_async` on any `Submitted` slot after `queue.submit()`,
    /// polls once non-blockingly, and updates `last_timings`.
    pub(crate) fn after_submit(&mut self, device: &wgpu::Device) {
        if self.gpu_supported {
            for slot in &mut self.ring {
                let transition = match slot.state {
                    SlotState::Submitted {
                        frame_id,
                        pass_count,
                        labels,
                    } => Some((frame_id, pass_count, labels)),
                    _ => None,
                };
                if let Some((frame_id, pass_count, labels)) = transition {
                    let byte_len = (pass_count * 2 * 8) as u64;
                    let ready = Arc::new(AtomicBool::new(false));
                    let ok = Arc::new(AtomicBool::new(false));
                    let r_cb = Arc::clone(&ready);
                    let o_cb = Arc::clone(&ok);
                    slot.readback_buf.slice(0..byte_len).map_async(
                        wgpu::MapMode::Read,
                        move |res| {
                            o_cb.store(res.is_ok(), Ordering::Release);
                            r_cb.store(true, Ordering::Release);
                        },
                    );
                    slot.state = SlotState::Mapping {
                        frame_id,
                        pass_count,
                        labels,
                        ready,
                        ok,
                    };
                }
            }
            self.drain_ready_slots(device);
        }

        if self.flush_cpu.is_empty() {
            return;
        }
        if self.reset_frame_on_next_flush {
            self.last_timings.clear();
            self.reset_frame_on_next_flush = false;
        }

        let gpu_passes: Vec<(String, f32)> = self
            .completed_gpu_frame()
            .map(|g| {
                g.passes
                    .iter()
                    .map(|p| (p.label.clone(), p.union_ms))
                    .collect()
            })
            .unwrap_or_default();

        for &(label, cpu_ms) in &self.flush_cpu {
            let gpu_ms = gpu_passes
                .iter()
                .find(|(g_label, _)| g_label == label)
                .map(|(_, ms)| *ms);
            if let Some(existing) = self.last_timings.iter_mut().find(|s| s.label == label) {
                existing.cpu_ms += cpu_ms;
                if gpu_ms.is_some() {
                    existing.gpu_ms = gpu_ms;
                }
                continue;
            }
            if self.last_timings.len() >= MAX_PROFILED_PASSES {
                break;
            }
            self.last_timings.push(PassTimingSample {
                label: label.to_string(),
                cpu_ms,
                gpu_ms,
            });
        }
    }

    fn publish_completed_frame_timings(&mut self) {
        if self.last_timings.is_empty() {
            return;
        }
        let gpu_passes = self
            .completed_gpu_frame
            .as_ref()
            .or(self.last_gpu_frame.as_ref())
            .map(|g| &g.passes);
        self.completed_frame_timings.clear();
        for sample in &self.last_timings {
            let gpu_ms = gpu_passes
                .and_then(|list| list.iter().find(|p| p.label == sample.label))
                .map(|p| p.union_ms)
                .or(sample.gpu_ms);
            self.completed_frame_timings.push(PassTimingSample {
                label: sample.label.clone(),
                cpu_ms: sample.cpu_ms,
                gpu_ms,
            });
        }
    }

    fn register_pending_gpu_slot(&mut self, frame_id: u64) {
        if let Some(pending) = self
            .pending_gpu_frames
            .iter_mut()
            .find(|p| p.frame_id == frame_id)
        {
            pending.submitted_slots = pending.submitted_slots.saturating_add(1);
            return;
        }
        if self.pending_gpu_frames.len() >= MAX_PENDING_GPU_FRAMES {
            self.pending_gpu_frames.remove(0);
        }
        self.pending_gpu_frames.push(PendingGpuFrame {
            frame_id,
            submitted_slots: 1,
            completed_slots: 0,
            closed: false,
            raw_spans: Vec::with_capacity(32),
        });
    }

    fn finalize_completed_gpu_frame(&mut self, frame_id: u64) {
        let Some(pos) = self
            .pending_gpu_frames
            .iter()
            .position(|p| p.frame_id == frame_id)
        else {
            return;
        };
        let entry = self.pending_gpu_frames.remove(pos);
        // Drop any older incomplete frames so stale slots never overwrite newer completed frames.
        self.pending_gpu_frames.retain(|p| p.frame_id > frame_id);
        if let Some(telemetry) =
            build_gpu_frame_telemetry(entry.frame_id, &entry.raw_spans, self.timestamp_period_ns)
        {
            self.completed_gpu_frame = Some(telemetry.clone());
            self.last_gpu_frame = Some(telemetry);
        }
    }

    fn record_resolved_gpu_slot(
        &mut self,
        frame_id: u64,
        raw_spans: Vec<(&'static str, u64, u64)>,
    ) {
        if let Some(single_flush) =
            build_gpu_frame_telemetry(frame_id, &raw_spans, self.timestamp_period_ns)
        {
            self.last_gpu_frame = Some(single_flush);
        }

        let should_finalize = if let Some(pending) = self
            .pending_gpu_frames
            .iter_mut()
            .find(|p| p.frame_id == frame_id)
        {
            pending.completed_slots = pending.completed_slots.saturating_add(1);
            pending.raw_spans.extend_from_slice(&raw_spans);
            pending.closed && pending.completed_slots >= pending.submitted_slots
        } else {
            false
        };

        if should_finalize {
            self.finalize_completed_gpu_frame(frame_id);
        }
    }

    fn drain_ready_slots(&mut self, device: &wgpu::Device) {
        let _ = device.poll(wgpu::PollType::Poll);
        let mut resolved: Vec<(u64, Vec<RawGpuSpan>)> = Vec::new();
        for slot in &mut self.ring {
            let ready_info = match &slot.state {
                SlotState::Mapping {
                    frame_id,
                    pass_count,
                    labels,
                    ready,
                    ok,
                } if ready.load(Ordering::Acquire) => {
                    Some((*frame_id, *pass_count, *labels, ok.load(Ordering::Acquire)))
                }
                _ => None,
            };
            let Some((frame_id, pass_count, labels, map_ok)) = ready_info else {
                continue;
            };
            let mut raw_spans = Vec::with_capacity(pass_count);
            if map_ok && pass_count > 0 {
                let byte_len = (pass_count * 2 * 8) as u64;
                if let Ok(view) = slot.readback_buf.slice(0..byte_len).get_mapped_range() {
                    for (i, label_opt) in labels.iter().enumerate().take(pass_count) {
                        let base = i * 16;
                        if base + 16 > view.len() {
                            break;
                        }
                        let start = u64::from_le_bytes([
                            view[base],
                            view[base + 1],
                            view[base + 2],
                            view[base + 3],
                            view[base + 4],
                            view[base + 5],
                            view[base + 6],
                            view[base + 7],
                        ]);
                        let end = u64::from_le_bytes([
                            view[base + 8],
                            view[base + 9],
                            view[base + 10],
                            view[base + 11],
                            view[base + 12],
                            view[base + 13],
                            view[base + 14],
                            view[base + 15],
                        ]);
                        if let Some(label) = label_opt {
                            raw_spans.push((*label, start, end));
                        }
                    }
                }
                slot.readback_buf.unmap();
            } else if map_ok {
                slot.readback_buf.unmap();
            }
            slot.state = SlotState::Idle;
            resolved.push((frame_id, raw_spans));
        }
        for (frame_id, raw_spans) in resolved {
            self.record_resolved_gpu_slot(frame_id, raw_spans);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_tick_intervals_handles_overlaps_touching_and_high_u64_base() {
        let base = u64::MAX - 10_000;
        let mut intervals = [
            (base + 250, base + 500),
            (base + 100, base + 400),
            (base + 500, base + 650),
            (base + 800, base + 900),
        ];
        // [100, 650] -> 550 ticks + [800, 900] -> 100 ticks = 650 exact ticks
        assert_eq!(merge_tick_intervals(&mut intervals), 650);
    }

    #[test]
    fn gpu_frame_telemetry_computes_exact_union_wall_clock_and_overlap_ratio() {
        // High counter base (> 2^53) verifies no f64 mantissa precision loss when converting
        // relative deltas via fractional timestamp_period_ns.
        let base: u64 = (1_u64 << 55) + 123_456_789;
        let period_ns = 1_000.0; // 1 tick = 1 us
        let raw = [
            ("SSR", base + 100, base + 400),       // 300 us
            ("SSR", base + 250, base + 500),       // 250 us (overlaps [250..400], union = 400 us)
            ("PostSsr1x", base + 450, base + 700), // 250 us (overlaps SSR [450..500])
            ("Inverted", base + 900, base + 800),  // invalid -> filtered
            ("Runaway", base, base + 20_000_000),  // 20 s -> filtered
        ];

        let tel = build_gpu_frame_telemetry(7, &raw, period_ns).expect("valid telemetry");
        assert_eq!(tel.frame_id, 7);
        // Wall clock = [100..700] = 600 us = 0.600 ms
        assert!(
            (tel.wall_ms - 0.600).abs() < 1e-5,
            "wall_ms={}",
            tel.wall_ms
        );
        // Raw sum = 300 + 250 + 250 = 800 us = 0.800 ms
        assert!((tel.sum_ms - 0.800).abs() < 1e-5, "sum_ms={}", tel.sum_ms);
        assert!(
            (tel.overlap_ratio - (800.0 / 600.0)).abs() < 1e-4,
            "overlap={}",
            tel.overlap_ratio
        );
        assert_eq!(tel.passes.len(), 2);
        assert_eq!(tel.passes[0].label, "SSR");
        assert!((tel.passes[0].union_ms - 0.400).abs() < 1e-5);
        assert!((tel.passes[0].sum_ms - 0.550).abs() < 1e-5);
        assert_eq!(tel.passes[0].sub_pass_count, 2);
        assert_eq!(tel.passes[1].label, "PostSsr1x");
        assert!((tel.passes[1].union_ms - 0.250).abs() < 1e-5);
        assert_eq!(tel.spans.len(), 3);
        assert!((tel.spans[0].start_us - 0.0).abs() < 1e-3);
        assert!((tel.spans[0].dur_us - 300.0).abs() < 1e-3);
        assert!((tel.spans[2].start_us - 350.0).abs() < 1e-3);
    }

    #[test]
    fn multi_flush_frame_reassembles_gpu_spans_and_publishes_completed_timings() {
        let mut prof = PassProfiler {
            gpu_supported: true,
            timestamp_period_ns: 1_000.0,
            ring: Vec::new(),
            active_slot: None,
            active_pass_count: 0,
            active_labels: [None; MAX_PROFILED_PASSES],
            current_frame_id: 1,
            flush_cpu: Vec::new(),
            pending_gpu_frames: Vec::new(),
            last_gpu_frame: None,
            completed_gpu_frame: None,
            last_timings: Vec::new(),
            completed_frame_timings: Vec::new(),
            reset_frame_on_next_flush: true,
        };

        // Frame 1 executes two flushes (mid-frame flush + final present flush).
        prof.register_pending_gpu_slot(1);
        prof.register_pending_gpu_slot(1);
        prof.last_timings.push(PassTimingSample {
            label: "SSR".to_owned(),
            cpu_ms: 0.12,
            gpu_ms: None,
        });
        prof.last_timings.push(PassTimingSample {
            label: "Resolve+UI".to_owned(),
            cpu_ms: 0.04,
            gpu_ms: None,
        });
        prof.mark_frame_complete();
        assert_eq!(prof.completed_frame_timings().len(), 2);

        // Flush 1 GPU slot finishes.
        prof.record_resolved_gpu_slot(1, vec![("SSR", 1000, 1400), ("SSR", 1200, 1500)]);
        assert!(prof.completed_gpu_frame.is_none());

        // Flush 2 GPU slot finishes -> merges across both flushes of frame 1.
        prof.record_resolved_gpu_slot(1, vec![("Resolve+UI", 1500, 1700)]);
        let gpu = prof.completed_gpu_frame().expect("frame 1 completed");
        assert_eq!(gpu.frame_id, 1);
        assert!((gpu.wall_ms - 0.700).abs() < 1e-5);
        assert_eq!(gpu.passes.len(), 2);
        assert!((gpu.passes[0].union_ms - 0.500).abs() < 1e-5);
        assert!((gpu.passes[1].union_ms - 0.200).abs() < 1e-5);
    }

    #[test]
    fn repeated_scene_hdr_merges_and_mark_frame_complete_publishes_finalized_gpu() {
        let mut prof = PassProfiler {
            gpu_supported: true,
            timestamp_period_ns: 1_000.0,
            ring: Vec::new(),
            active_slot: None,
            active_pass_count: 0,
            active_labels: [None; MAX_PROFILED_PASSES],
            current_frame_id: 1,
            flush_cpu: Vec::new(),
            pending_gpu_frames: Vec::new(),
            last_gpu_frame: None,
            completed_gpu_frame: None,
            last_timings: Vec::new(),
            completed_frame_timings: Vec::new(),
            reset_frame_on_next_flush: false,
        };

        // Repeated `"SceneHDR"` inside one flush merges CPU duration in-place.
        prof.record_cpu_pass("SceneHDR", Duration::from_micros(100));
        prof.record_cpu_pass("SceneHDR", Duration::from_micros(150));
        assert_eq!(prof.flush_cpu.len(), 1);
        assert!((prof.flush_cpu[0].1 - 0.25).abs() < 1e-4);

        // Synchronous GPU slot finishes BEFORE `mark_frame_complete()` runs.
        prof.register_pending_gpu_slot(1);
        prof.last_timings.push(PassTimingSample {
            label: "SceneHDR".to_owned(),
            cpu_ms: 0.25,
            gpu_ms: None,
        });
        prof.record_resolved_gpu_slot(1, vec![("SceneHDR", 1000, 2400)]);
        prof.mark_frame_complete();
        // `publish_completed_frame_timings()` must run AFTER `finalize_completed_gpu_frame`.
        assert_eq!(prof.completed_frame_timings().len(), 1);
        assert!(
            (prof.completed_frame_timings()[0].gpu_ms.unwrap() - 1.4).abs() < 1e-4,
            "expected finalized GPU timing 1.4ms, got {:?}",
            prof.completed_frame_timings()[0].gpu_ms
        );
    }

    #[test]
    fn gpu_unsupported_returns_none_while_keeping_cpu_timings() {
        let mut prof = PassProfiler {
            gpu_supported: false,
            timestamp_period_ns: 0.0,
            ring: Vec::new(),
            active_slot: None,
            active_pass_count: 0,
            active_labels: [None; MAX_PROFILED_PASSES],
            current_frame_id: 1,
            flush_cpu: Vec::new(),
            pending_gpu_frames: Vec::new(),
            last_gpu_frame: None,
            completed_gpu_frame: None,
            last_timings: Vec::new(),
            completed_frame_timings: Vec::new(),
            reset_frame_on_next_flush: true,
        };
        assert!(!prof.gpu_timestamps_enabled());
        assert!(prof.completed_gpu_frame().is_none());
        prof.record_cpu_pass("SceneHDR", Duration::from_micros(250));
        prof.last_timings.push(PassTimingSample {
            label: "SceneHDR".to_owned(),
            cpu_ms: 0.25,
            gpu_ms: None,
        });
        prof.mark_frame_complete();
        assert_eq!(prof.completed_frame_timings().len(), 1);
        assert!(prof.completed_frame_timings()[0].gpu_ms.is_none());
    }
}
