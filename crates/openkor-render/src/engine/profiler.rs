//! Frame pass profiler (`PassProfiler`): bounded CPU timings via `std::time::Instant` plus
//! opportunistic GPU timings via `wgpu::Features::TIMESTAMP_QUERY` using strictly
//! `RenderPassDescriptor::timestamp_writes` and a non-blocking 3-slot `MAP_READ` ring.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Maximum passes profiled per flush/frame (bounded for `dev_menu` Tab 5 and query set size).
pub const MAX_PROFILED_PASSES: usize = 64;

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

#[inline]
fn is_aggregated_pass_label(label: &str) -> bool {
    label == SHADOW_CSM_PASS_LABEL
        || label == SHADOW_SPOT_PASS_LABEL
        || label == ENV_PROBE_PASS_LABEL
        || label == SIDE_MIRROR_PASS_LABEL
        || label == GTAO_PASS_LABEL
        || label == SSR_PASS_LABEL
        || label == POST_SSR_1X_PASS_LABEL
        || label == CAB_3D_PASS_LABEL
        || label == BLOOM_PASS_LABEL
        || label == FXAA_PASS_LABEL
}

/// Number of `MAP_READ | COPY_DST` timestamp readback ring slots to survive multi-flush frames.
const TIMESTAMP_RING_SLOTS: usize = 3;

/// Single render-pass CPU + optional GPU timing sample.
#[derive(Debug, Clone, PartialEq)]
pub struct PassTimingSample {
    pub label: String,
    pub cpu_ms: f32,
    pub gpu_ms: Option<f32>,
}

enum SlotState {
    Idle,
    Submitted {
        pass_count: usize,
        labels: [Option<&'static str>; MAX_PROFILED_PASSES],
    },
    Mapping {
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

/// CPU + opportunistic GPU render-pass profiler.
pub(crate) struct PassProfiler {
    gpu_supported: bool,
    timestamp_period_ns: f64,
    ring: Vec<TimestampRingSlot>,
    active_slot: Option<usize>,
    active_pass_count: usize,
    active_labels: [Option<&'static str>; MAX_PROFILED_PASSES],

    flush_cpu: Vec<(&'static str, f32)>,
    last_gpu_samples: Vec<(&'static str, f32)>,
    last_timings: Vec<PassTimingSample>,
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
                    let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
                        label: Some(if i == 0 {
                            "openkor-ts-qs-0"
                        } else if i == 1 {
                            "openkor-ts-qs-1"
                        } else {
                            "openkor-ts-qs-2"
                        }),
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
            flush_cpu: Vec::with_capacity(MAX_PROFILED_PASSES),
            last_gpu_samples: Vec::with_capacity(MAX_PROFILED_PASSES),
            last_timings: Vec::new(),
            reset_frame_on_next_flush: true,
        }
    }

    /// Returns `true` when hardware/software `TIMESTAMP_QUERY` profiling is active.
    #[must_use]
    pub(crate) const fn gpu_timestamps_enabled(&self) -> bool {
        self.gpu_supported
    }

    /// Marks the end of a logical frame (`present()`) so the next flush starts a fresh timing table.
    pub(crate) fn mark_frame_complete(&mut self) {
        self.reset_frame_on_next_flush = true;
    }

    /// Returns the latest bounded pass-timing samples (`<= MAX_PROFILED_PASSES`).
    #[must_use]
    pub(crate) fn last_timings(&self) -> &[PassTimingSample] {
        &self.last_timings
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

        // Pick the first Idle ring slot; skip GPU capture if all slots are still in flight.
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

    /// Records the CPU encoding duration of a completed render pass, aggregating repeated
    /// shadow/probe labels in-place before checking `MAX_PROFILED_PASSES`.
    pub(crate) fn record_cpu_pass(&mut self, label: &'static str, elapsed: Duration) {
        let ms = elapsed.as_secs_f64() as f32 * 1000.0;
        if is_aggregated_pass_label(label)
            && let Some(existing) = self.flush_cpu.iter_mut().find(|(l, _)| *l == label)
        {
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
        let query_count = (count * 2) as u32;
        let copy_bytes = u64::from(query_count) * 8;
        let slot = &mut self.ring[slot_idx];
        encoder.resolve_query_set(&slot.query_set, 0..query_count, &slot.resolve_buf, 0);
        encoder.copy_buffer_to_buffer(&slot.resolve_buf, 0, &slot.readback_buf, 0, copy_bytes);
        slot.state = SlotState::Submitted {
            pass_count: count,
            labels: self.active_labels,
        };
    }

    /// Kicks off non-blocking `map_async` on any `Submitted` slot after `queue.submit()`,
    /// polls once non-blockingly, and updates `last_timings`.
    pub(crate) fn after_submit(&mut self, device: &wgpu::Device) {
        if self.gpu_supported {
            for slot in &mut self.ring {
                let transition = match slot.state {
                    SlotState::Submitted { pass_count, labels } => Some((pass_count, labels)),
                    _ => None,
                };
                if let Some((pass_count, labels)) = transition {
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

        // Pair each CPU pass with the most recently completed GPU sample sharing its label (in order).
        // Aggregate repeated `"ShadowCSM"` and `"ShadowSpot"` passes (including mid-frame flushes)
        // into one row per label.
        let mut gpu_used = [false; MAX_PROFILED_PASSES];
        for &(label, cpu_ms) in &self.flush_cpu {
            if is_aggregated_pass_label(label)
                && let Some(existing) = self.last_timings.iter_mut().find(|s| s.label == label)
            {
                existing.cpu_ms += cpu_ms;
                if existing.gpu_ms.is_none()
                    && let Some((idx, &(_, ms))) =
                        self.last_gpu_samples
                            .iter()
                            .enumerate()
                            .find(|(idx, (g_label, _))| {
                                *idx < MAX_PROFILED_PASSES && !gpu_used[*idx] && *g_label == label
                            })
                {
                    gpu_used[idx] = true;
                    existing.gpu_ms = Some(ms);
                }
                continue;
            }
            if self.last_timings.len() >= MAX_PROFILED_PASSES {
                break;
            }
            let gpu_ms = self
                .last_gpu_samples
                .iter()
                .enumerate()
                .find(|(idx, (g_label, _))| {
                    *idx < MAX_PROFILED_PASSES && !gpu_used[*idx] && *g_label == label
                })
                .map(|(idx, &(_, ms))| {
                    gpu_used[idx] = true;
                    ms
                });
            self.last_timings.push(PassTimingSample {
                label: label.to_string(),
                cpu_ms,
                gpu_ms,
            });
        }
    }

    fn drain_ready_slots(&mut self, device: &wgpu::Device) {
        let _ = device.poll(wgpu::PollType::Poll);
        for slot in &mut self.ring {
            let ready_info = match &slot.state {
                SlotState::Mapping {
                    pass_count,
                    labels,
                    ready,
                    ok,
                } if ready.load(Ordering::Acquire) => {
                    Some((*pass_count, *labels, ok.load(Ordering::Acquire)))
                }
                _ => None,
            };
            let Some((pass_count, labels, map_ok)) = ready_info else {
                continue;
            };
            if map_ok && pass_count > 0 {
                let byte_len = (pass_count * 2 * 8) as u64;
                let mut parsed = Vec::with_capacity(pass_count);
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
                        if let Some(label) = label_opt
                            && end >= start
                        {
                            let ms =
                                ((end - start) as f64) * self.timestamp_period_ns / 1_000_000.0;
                            if ms.is_finite() && (0.0..=10_000.0).contains(&ms) {
                                let ms_f32 = ms as f32;
                                if is_aggregated_pass_label(label)
                                    && let Some((_, acc)) =
                                        parsed.iter_mut().find(|(l, _)| *l == *label)
                                {
                                    *acc += ms_f32;
                                } else {
                                    parsed.push((*label, ms_f32));
                                }
                            }
                        }
                    }
                }
                slot.readback_buf.unmap();
                if !parsed.is_empty() {
                    self.last_gpu_samples = parsed;
                }
            } else if map_ok {
                slot.readback_buf.unmap();
            }
            slot.state = SlotState::Idle;
        }
    }
}
