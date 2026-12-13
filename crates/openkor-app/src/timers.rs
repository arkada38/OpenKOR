//! Monotonic clock, 16-slot repeating window timer scheduler, and FPS frame pacer.

use std::time::Instant;

/// Maximum concurrent repeating window timers (matches `platform_sdl.cpp`).
pub const MAX_TIMERS: usize = 16;

const NS_PER_SECOND: u64 = 1_000_000_000;

/// Portable high-resolution monotonic clock anchored at construction time.
#[derive(Debug, Clone)]
pub struct MonotonicClock {
    origin: Instant,
}

impl Default for MonotonicClock {
    fn default() -> Self {
        Self::new()
    }
}

impl MonotonicClock {
    #[must_use]
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
        }
    }

    #[must_use]
    pub fn ticks_ns(&self) -> u64 {
        let dur = self.origin.elapsed();
        u64::try_from(dur.as_nanos()).unwrap_or(u64::MAX)
    }

    #[must_use]
    pub fn ticks_ms(&self) -> u64 {
        self.origin.elapsed().as_millis() as u64
    }

    #[must_use]
    pub fn time_ms(&self) -> f64 {
        self.origin.elapsed().as_secs_f64() * 1000.0
    }
}

/// A single timer expiration event emitted by [`TimerScheduler::pump_due`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DueTimer {
    pub owner_id: u64,
    pub timer_id: u32,
}

#[derive(Debug, Clone, Copy, Default)]
struct TimerSlot {
    active: bool,
    owner_id: u64,
    timer_id: u32,
    interval_ms: u32,
    next_fire_ms: u64,
}

/// Deterministic 16-slot repeating window timer scheduler (replaces Win32 `SetTimer`).
#[derive(Debug, Clone, Default)]
pub struct TimerScheduler {
    slots: [TimerSlot; MAX_TIMERS],
}

impl TimerScheduler {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or updates a repeating timer for `(owner_id, timer_id)`.
    ///
    /// Updates an existing matching slot in place before allocating a free slot.
    /// Returns the registered `timer_id` (nonzero), or `0` if all 16 slots are full.
    pub fn set_timer(
        &mut self,
        owner_id: u64,
        timer_id: u32,
        interval_ms: u32,
        now_ms: u64,
    ) -> u32 {
        let id = if timer_id == 0 { 1 } else { timer_id };
        let step = interval_ms.max(1);
        let next = now_ms.saturating_add(u64::from(step));

        for slot in &mut self.slots {
            if slot.active && slot.owner_id == owner_id && slot.timer_id == id {
                slot.interval_ms = step;
                slot.next_fire_ms = next;
                return id;
            }
        }
        for slot in &mut self.slots {
            if !slot.active {
                *slot = TimerSlot {
                    active: true,
                    owner_id,
                    timer_id: id,
                    interval_ms: step,
                    next_fire_ms: next,
                };
                return id;
            }
        }
        0
    }

    /// Cancels a specific `(owner_id, timer_id)` timer.
    pub fn cancel_timer(&mut self, owner_id: u64, timer_id: u32) -> bool {
        for slot in &mut self.slots {
            if slot.active && slot.owner_id == owner_id && slot.timer_id == timer_id {
                *slot = TimerSlot::default();
                return true;
            }
        }
        false
    }

    /// Cancels all timers belonging to `owner_id` (used during window teardown).
    pub fn cancel_owner(&mut self, owner_id: u64) -> usize {
        let mut removed = 0;
        for slot in &mut self.slots {
            if slot.active && slot.owner_id == owner_id {
                *slot = TimerSlot::default();
                removed += 1;
            }
        }
        removed
    }

    /// Emits all timers due at or before `now_ms` in deterministic slot order and reschedules them.
    pub fn pump_due(&mut self, now_ms: u64, out: &mut Vec<DueTimer>) {
        for slot in &mut self.slots {
            if !slot.active {
                continue;
            }
            if now_ms >= slot.next_fire_ms {
                out.push(DueTimer {
                    owner_id: slot.owner_id,
                    timer_id: slot.timer_id,
                });
                let step = u64::from(slot.interval_ms.max(1));
                slot.next_fire_ms = now_ms.saturating_add(step);
            }
        }
    }

    /// Returns the shortest remaining wait time until the next timer fires, capped at `max_ms`.
    #[must_use]
    pub fn next_delay_ms(&self, now_ms: u64, max_ms: u32) -> u32 {
        let mut best = max_ms;
        for slot in &self.slots {
            if !slot.active {
                continue;
            }
            if now_ms >= slot.next_fire_ms {
                return 0;
            }
            let rem = slot.next_fire_ms - now_ms;
            if rem < u64::from(best) {
                best = rem as u32;
            }
        }
        best
    }

    /// Clears all active timers.
    pub fn reset(&mut self) {
        self.slots = [TimerSlot::default(); MAX_TIMERS];
    }
}

/// Configurable FPS pacer (`0..=1000`) with hardware-VSync cadence snapping and drift-free deadline
/// commit (matches `SwapAndLimitFrameRate` in `platform_sdl.cpp`).
#[derive(Debug, Clone, Copy)]
pub struct FramePacer {
    max_fps: u32,
    next_frame_ns: u64,
}

impl Default for FramePacer {
    fn default() -> Self {
        Self::new(60)
    }
}

impl FramePacer {
    #[must_use]
    pub const fn new(max_fps: u32) -> Self {
        Self {
            max_fps: clamp_max_fps(max_fps),
            next_frame_ns: 0,
        }
    }

    #[must_use]
    pub const fn max_fps(&self) -> u32 {
        self.max_fps
    }

    pub fn set_max_fps(&mut self, max_fps: u32) {
        self.max_fps = clamp_max_fps(max_fps);
        self.next_frame_ns = 0;
    }

    /// Resets pacing deadline (called on minimize, zero-size drawable, or replay).
    pub fn reset(&mut self) {
        self.next_frame_ns = 0;
    }

    /// Computes how many nanoseconds to sleep after a swap/present (`0` means no sleep needed).
    ///
    /// When this returns a nonzero duration `sleep_ns`, the caller should sleep for `sleep_ns`
    /// and then invoke [`Self::commit_after_sleep`] with the post-sleep monotonic timestamp.
    pub fn compute_sleep_ns(
        &mut self,
        pre_swap_ns: u64,
        post_swap_ns: u64,
        unlimited: bool,
    ) -> u64 {
        if self.max_fps == 0 || unlimited {
            self.next_frame_ns = 0;
            return 0;
        }
        let frame_ns = NS_PER_SECOND / u64::from(self.max_fps);
        if self.next_frame_ns == 0 {
            self.next_frame_ns = post_swap_ns.saturating_add(frame_ns);
            return 0;
        }
        if post_swap_ns < self.next_frame_ns {
            let rem_ns = self.next_frame_ns - post_swap_ns;
            // Snap without sleeping when hardware VSync already blocked near target cadence.
            if post_swap_ns.saturating_sub(pre_swap_ns) >= 1_000_000 && rem_ns <= 1_500_000 {
                self.next_frame_ns = post_swap_ns.saturating_add(frame_ns);
                return 0;
            }
            return rem_ns;
        }
        self.next_frame_ns = post_swap_ns.saturating_add(frame_ns);
        0
    }

    /// Advances the target deadline after completing a sleep returned by [`Self::compute_sleep_ns`].
    pub fn commit_after_sleep(&mut self, now_ns: u64) {
        if self.max_fps == 0 {
            self.next_frame_ns = 0;
            return;
        }
        let frame_ns = NS_PER_SECOND / u64::from(self.max_fps);
        self.next_frame_ns = self.next_frame_ns.saturating_add(frame_ns);
        if now_ns >= self.next_frame_ns {
            self.next_frame_ns = now_ns.saturating_add(frame_ns);
        }
    }
}

#[must_use]
pub const fn clamp_max_fps(max_fps: u32) -> u32 {
    if max_fps > 1000 { 1000 } else { max_fps }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timer_scheduler_updates_in_place_fires_and_cancels_owner() {
        let mut sched = TimerScheduler::new();
        assert_eq!(sched.set_timer(10, 1, 50, 1000), 1);
        // Updating existing (owner=10, id=1) reuses the same slot rather than allocating another.
        assert_eq!(sched.set_timer(10, 1, 20, 1000), 1);
        assert_eq!(sched.set_timer(20, 2, 100, 1000), 2);
        assert_eq!(sched.next_delay_ms(1005, 500), 15);

        let mut fired = Vec::new();
        sched.pump_due(1020, &mut fired);
        assert_eq!(
            fired,
            vec![DueTimer {
                owner_id: 10,
                timer_id: 1
            }]
        );
        // Rescheduled to 1040; next delay at 1020 is 20ms.
        assert_eq!(sched.next_delay_ms(1020, 500), 20);

        // Cancel owner 10 -> only owner 20 remains (due at 1100).
        assert_eq!(sched.cancel_owner(10), 1);
        assert_eq!(sched.next_delay_ms(1020, 500), 80);

        fired.clear();
        sched.pump_due(1100, &mut fired);
        assert_eq!(
            fired,
            vec![DueTimer {
                owner_id: 20,
                timer_id: 2
            }]
        );
    }

    #[test]
    fn frame_pacer_handles_vsync_snap_post_sleep_commit_and_unlimited() {
        let mut pacer = FramePacer::new(60);
        let frame_ns = NS_PER_SECOND / 60; // 16_666_666

        // First frame seeds deadline, no sleep
        assert_eq!(pacer.compute_sleep_ns(0, 1_000_000, false), 0);

        // Fast frame finishing 10ms early -> sleeps ~10ms and commits cleanly
        let sleep = pacer.compute_sleep_ns(7_000_000, 7_666_666, false);
        assert_eq!(sleep, 10_000_000);
        pacer.commit_after_sleep(17_666_666);

        // Hardware VSync blocked for 15ms and woke <=1.5ms early -> snaps without sleeping
        let target = 17_666_666 + frame_ns;
        assert_eq!(
            pacer.compute_sleep_ns(target - 15_200_000, target - 1_200_000, false),
            0
        );

        // Unlimited / max_fps = 0 never sleeps
        assert_eq!(pacer.compute_sleep_ns(target, target + 100, true), 0);
        pacer.set_max_fps(0);
        assert_eq!(pacer.compute_sleep_ns(0, 100, false), 0);
        pacer.set_max_fps(5000);
        assert_eq!(pacer.max_fps(), 1000);
        pacer.reset();
        assert_eq!(pacer.compute_sleep_ns(0, 500, false), 0);
    }

    #[test]
    fn timer_scheduler_handles_boundaries_exhaustion_cancel_and_reset() {
        let mut sched = TimerScheduler::new();
        // timer_id == 0 auto-assigns 1; interval_ms == 0 clamps to 1ms.
        assert_eq!(sched.set_timer(1, 0, 0, 100), 1);
        assert_eq!(sched.next_delay_ms(100, 500), 1);
        assert!(sched.cancel_timer(1, 1));
        assert!(!sched.cancel_timer(1, 1));
        assert_eq!(sched.next_delay_ms(100, 500), 500);

        // Fill all 16 slots, verify 17th fails with 0, updating existing still succeeds.
        for id in 1..=MAX_TIMERS as u32 {
            assert_eq!(sched.set_timer(7, id, 10, 0), id);
        }
        assert_eq!(sched.set_timer(7, 99, 10, 0), 0);
        assert_eq!(sched.set_timer(7, 1, 25, 0), 1);

        sched.reset();
        assert_eq!(sched.next_delay_ms(0, 250), 250);
    }

    #[test]
    fn frame_pacer_resets_deadline_on_late_wakeup_and_overrun() {
        let mut pacer = FramePacer::new(60);
        let frame_ns = NS_PER_SECOND / 60;
        assert_eq!(pacer.compute_sleep_ns(0, 1_000_000, false), 0);

        // Late wakeup past next_frame_ns + frame_ns re-anchors deadline from now_ns.
        let sleep = pacer.compute_sleep_ns(5_000_000, 5_100_000, false);
        assert!(sleep > 0);
        pacer.commit_after_sleep(100_000_000);
        // Next frame finishing immediately after 100ms sleeps ~1 frame, not 0.
        let next_sleep = pacer.compute_sleep_ns(100_500_000, 100_600_000, false);
        assert_eq!(next_sleep, frame_ns - 600_000);

        // Frame overrun past deadline returns 0 sleep and re-anchors from post_swap_ns.
        assert_eq!(pacer.compute_sleep_ns(200_000_000, 250_000_000, false), 0);
    }
}
