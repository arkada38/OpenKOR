//! Built-in showcase cutscenes, iconic map fly-throughs, and frame-time benchmark telemetry
//! for `F11` Dev Menu Tab 6 (`Deviation DEV-045`).
//!
//! All camera coordinates are verified against retail *Hard Truck 2: King of the Road* (`ENV/*.b3d`)
//! map modules and run strictly through presentation-only `FreeCamState` + cloned `WeatherRuntime`
//! preview so live simulation, saves, replays, and Oracle v2 state remain completely untouched.

use openkor_math::Vec3;

use super::config::FreeCamState;
use super::photo_mode::PresentationEnvOverride;

/// Prefix identifying built-in showcase cutscenes inside `DevMenu` Tab 6 scenario lists.
pub const BUILTIN_CUTSCENE_PREFIX: &str = "builtin:";

/// Single camera & atmosphere keyframe along a spline cutscene path.
#[derive(Debug, Clone, Copy)]
pub struct CutsceneKeyframe {
    pub pos: Vec3,
    pub look_at: Vec3,
    /// Duration in seconds to travel from this keyframe to the next (unused on final keyframe).
    pub duration_secs: f32,
    pub hour: f64,
    pub weather: f32,
    pub fov_xpyramid: f32,
    /// If `true`, `pos` and `look_at` jump immediately at the end of this segment (multi-location tour).
    pub hard_cut_after: bool,
}

/// Cutscene camera motion pattern.
#[derive(Debug, Clone, Copy)]
pub enum CutsceneKind {
    /// Fixed world-space spline fly-through over iconic retail map landmarks.
    Keyframes(&'static [CutsceneKeyframe]),
    /// Dynamic 360° orbital showcase around the live player truck cycling day/dusk/night & rain.
    TruckOrbit360 {
        radius: f32,
        height_min: f32,
        height_max: f32,
        duration_secs: f32,
    },
}

/// Static descriptor for one built-in Dev Menu showcase cutscene or benchmark tour.
#[derive(Debug, Clone, Copy)]
pub struct CutsceneDef {
    pub id: &'static str,
    pub title: &'static str,
    pub kind: CutsceneKind,
}

/// Rolling & cumulative frame-time benchmark accumulator (`Avg FPS`, `1% Low FPS`, `Max ms`).
#[derive(Debug, Clone, Default)]
pub struct BenchmarkStats {
    frame_times_ms: Vec<f32>,
    total_secs: f64,
    max_ms: f32,
    since_refresh_secs: f64,
    cached_summary: BenchmarkSummary,
}

/// Summarized benchmark telemetry snapshot.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BenchmarkSummary {
    pub frames: usize,
    pub avg_fps: f32,
    pub one_pct_low_fps: f32,
    pub avg_ms: f32,
    pub max_ms: f32,
}

impl BenchmarkStats {
    /// Records one rendered frame duration in seconds in O(1) without sorting every frame.
    pub fn record_frame(&mut self, dt_secs: f64) {
        if !dt_secs.is_finite() || dt_secs <= 0.0 {
            return;
        }
        let clamped_s = dt_secs.min(0.5);
        let ms = (clamped_s * 1000.0) as f32;
        self.total_secs += clamped_s;
        self.since_refresh_secs += clamped_s;
        if ms > self.max_ms {
            self.max_ms = ms;
        }
        // Keep bounded memory (~60 s at 240 FPS = 14400 samples max).
        if self.frame_times_ms.len() < 16_384 {
            self.frame_times_ms.push(ms);
        }
        // Refresh cached 1% low at most 4 Hz so live HUD banners never distort benchmark timings.
        if self.cached_summary.frames == 0 || self.since_refresh_secs >= 0.25 {
            self.since_refresh_secs = 0.0;
            self.cached_summary = self.summary();
        }
    }

    /// Returns the throttled live summary (`O(1)`, refreshed at ~4 Hz).
    #[inline]
    #[must_use]
    pub const fn live_summary(&self) -> BenchmarkSummary {
        self.cached_summary
    }

    /// Computes exact `(frames, avg_fps, one_pct_low_fps, avg_ms, max_ms)` deterministically.
    #[must_use]
    pub fn summary(&self) -> BenchmarkSummary {
        let n = self.frame_times_ms.len();
        if n == 0 || self.total_secs <= 1e-6 {
            return BenchmarkSummary::default();
        }
        let avg_ms = (self.total_secs * 1000.0 / n as f64) as f32;
        let avg_fps = if avg_ms > 1e-4 { 1000.0 / avg_ms } else { 0.0 };
        let mut sorted = self.frame_times_ms.clone();
        sorted.sort_by(f32::total_cmp);
        let worst_count = ((n as f32 * 0.01).ceil() as usize).clamp(1, n);
        let worst_slice = &sorted[n - worst_count..];
        let worst_avg_ms =
            worst_slice.iter().copied().sum::<f32>() / (worst_slice.len().max(1) as f32);
        let one_pct_low_fps = if worst_avg_ms > 1e-4 {
            1000.0 / worst_avg_ms
        } else {
            0.0
        };
        BenchmarkSummary {
            frames: n,
            avg_fps,
            one_pct_low_fps,
            avg_ms,
            max_ms: self.max_ms,
        }
    }
}

/// Active cutscene playback instance owned by `LiveGameSession`.
#[derive(Debug, Clone)]
pub struct CutscenePlayer {
    pub def: CutsceneDef,
    pub elapsed_secs: f32,
    pub total_duration_secs: f32,
    pub cam: FreeCamState,
    pub env: PresentationEnvOverride,
    pub benchmark: BenchmarkStats,
    pub finished: bool,
    pub current_segment: usize,
    pub total_segments: usize,
}

impl CutscenePlayer {
    /// Starts playback of built-in cutscene `def`.
    #[must_use]
    pub fn start(def: CutsceneDef, player_truck_pos: Vec3) -> Self {
        let (total_duration_secs, total_segments) = match def.kind {
            CutsceneKind::Keyframes(kfs) => {
                let segs = kfs.len().saturating_sub(1).max(1);
                let dur: f32 = kfs
                    .iter()
                    .take(kfs.len().saturating_sub(1))
                    .map(|k| k.duration_secs.max(0.1))
                    .sum();
                (dur.max(0.1), segs)
            }
            CutsceneKind::TruckOrbit360 { duration_secs, .. } => (duration_secs.max(1.0), 4),
        };
        let mut player = Self {
            def,
            elapsed_secs: 0.0,
            total_duration_secs,
            cam: FreeCamState {
                active: true,
                ..FreeCamState::default()
            },
            env: PresentationEnvOverride::default(),
            benchmark: BenchmarkStats::default(),
            finished: false,
            current_segment: 1,
            total_segments,
        };
        player.evaluate(0.0, player_truck_pos);
        player
    }

    /// Advances cutscene clock by `dt_secs`, records benchmark frame time, and evaluates pose/env.
    pub fn step(&mut self, dt_secs: f64, player_truck_pos: Vec3) {
        if self.finished {
            return;
        }
        if dt_secs.is_finite() && dt_secs > 0.0 {
            self.benchmark.record_frame(dt_secs);
            self.elapsed_secs += (dt_secs as f32).min(0.1);
        }
        if self.elapsed_secs >= self.total_duration_secs {
            self.elapsed_secs = self.total_duration_secs;
            self.evaluate(self.elapsed_secs, player_truck_pos);
            self.finished = true;
            return;
        }
        self.evaluate(self.elapsed_secs, player_truck_pos);
    }

    /// Evaluates camera pose and atmosphere at time `t_secs`.
    pub fn evaluate(&mut self, t_secs: f32, player_truck_pos: Vec3) {
        match self.def.kind {
            CutsceneKind::Keyframes(kfs) => {
                if kfs.is_empty() {
                    return;
                }
                if kfs.len() == 1 {
                    self.cam.look_at(kfs[0].pos, kfs[0].look_at);
                    self.cam.fov_xpyramid = Some(kfs[0].fov_xpyramid);
                    self.env = PresentationEnvOverride {
                        hour: Some(kfs[0].hour),
                        weather_level: Some(kfs[0].weather),
                    };
                    self.current_segment = 1;
                    return;
                }
                let mut acc = 0.0f32;
                let last_seg = kfs.len() - 2;
                let mut seg_idx = last_seg;
                let mut local_u = 1.0f32;
                for (i, kf) in kfs.iter().enumerate().take(last_seg + 1) {
                    let seg_dur = kf.duration_secs.max(0.1);
                    if t_secs <= acc + seg_dur || i == last_seg {
                        seg_idx = i;
                        local_u = ((t_secs - acc) / seg_dur).clamp(0.0, 1.0);
                        break;
                    }
                    acc += seg_dur;
                }
                self.current_segment = seg_idx + 1;
                let a = kfs[seg_idx];
                let b = kfs[seg_idx + 1];
                // Smoothstep ease within each spline segment; respect `hard_cut_after` across locations.
                let smooth_u = local_u * local_u * (3.0 - 2.0 * local_u);
                let (pos, look_at) = if a.hard_cut_after {
                    (a.pos, a.look_at)
                } else {
                    let p0 = if seg_idx > 0 && !kfs[seg_idx - 1].hard_cut_after {
                        kfs[seg_idx - 1].pos
                    } else {
                        a.pos
                    };
                    let p3 = if seg_idx + 2 < kfs.len() && !b.hard_cut_after {
                        kfs[seg_idx + 2].pos
                    } else {
                        b.pos
                    };
                    let l0 = if seg_idx > 0 && !kfs[seg_idx - 1].hard_cut_after {
                        kfs[seg_idx - 1].look_at
                    } else {
                        a.look_at
                    };
                    let l3 = if seg_idx + 2 < kfs.len() && !b.hard_cut_after {
                        kfs[seg_idx + 2].look_at
                    } else {
                        b.look_at
                    };
                    (
                        catmull_rom_vec3(p0, a.pos, b.pos, p3, smooth_u),
                        catmull_rom_vec3(l0, a.look_at, b.look_at, l3, smooth_u),
                    )
                };
                self.cam.active = true;
                self.cam.look_at(pos, look_at);
                self.cam.fov_xpyramid = Some(lerp_f32(a.fov_xpyramid, b.fov_xpyramid, smooth_u));
                let hour = lerp_hour(a.hour, b.hour, smooth_u);
                let weather = lerp_f32(a.weather, b.weather, smooth_u).clamp(0.0, 1.0);
                self.env = PresentationEnvOverride {
                    hour: Some(hour),
                    weather_level: Some(weather),
                };
            }
            CutsceneKind::TruckOrbit360 {
                radius,
                height_min,
                height_max,
                duration_secs,
            } => {
                let u = (t_secs / duration_secs.max(1.0)).clamp(0.0, 1.0);
                self.current_segment = ((u * 4.0).floor() as usize + 1).min(4);
                let angle = u * core::f32::consts::TAU - 0.8;
                let elev_wave = (u * core::f32::consts::TAU).sin() * 0.5 + 0.5;
                let h = lerp_f32(height_min, height_max, elev_wave);
                let pivot = player_truck_pos + Vec3::new(0.0, 0.0, 2.2);
                let cam_pos =
                    pivot + Vec3::new(angle.cos() * radius, angle.sin() * radius, h - 2.2);
                self.cam.active = true;
                self.cam.look_at(cam_pos, pivot);
                self.cam.fov_xpyramid = Some(1.85);
                // Cycle smoothly: Morning (10:00) -> Golden Sunset (19:00) -> Night (23:30) -> Sunrise (06:30)
                let hour = (10.0 + f64::from(u) * 20.5).rem_euclid(24.0);
                let rain = if u > 0.55 && u < 0.85 {
                    let phase = ((u - 0.55) / 0.30) * core::f32::consts::PI;
                    phase.sin() * 0.85
                } else {
                    0.0
                };
                self.env = PresentationEnvOverride {
                    hour: Some(hour),
                    weather_level: Some(rain),
                };
            }
        }
    }

    /// Formats a concise Russian status line for the Dev Menu banner & screen HUD (`O(1)`).
    #[must_use]
    pub fn status_line(&self) -> String {
        let stats = if self.finished {
            self.benchmark.summary()
        } else {
            self.benchmark.live_summary()
        };
        let pct = ((self.elapsed_secs / self.total_duration_secs.max(0.1)) * 100.0)
            .clamp(0.0, 100.0)
            .round() as u32;
        if stats.frames > 0 {
            format!(
                "{} ({pct}%) | Avg {:.0} FPS | 1% Low {:.0} | Max {:.1} ms",
                self.def.title, stats.avg_fps, stats.one_pct_low_fps, stats.max_ms
            )
        } else {
            format!("{} ({pct}%)", self.def.title)
        }
    }
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn lerp_hour(a: f64, b: f64, t: f32) -> f64 {
    let mut diff = b - a;
    if diff > 12.0 {
        diff -= 24.0;
    } else if diff < -12.0 {
        diff += 24.0;
    }
    (a + diff * f64::from(t)).rem_euclid(24.0)
}

#[inline]
fn catmull_rom_vec3(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let t2 = t * t;
    let t3 = t2 * t;
    let a = p1 * 2.0;
    let b = (p2 - p0) * t;
    let c = (p0 * 2.0 - p1 * 5.0 + p2 * 4.0 - p3) * t2;
    let d = (p1 * 3.0 - p0 - p2 * 3.0 + p3) * t3;
    (a + b + c + d) * 0.5
}

// ============================================================================
// Iconic HT2 Showcase Cutscene Catalog (verified retail `ENV/*.b3d` coordinates)
// ============================================================================

const KF_BUKHTA_BRIDGE: &[CutsceneKeyframe] = &[
    CutsceneKeyframe {
        pos: Vec3::new(-1375.0, 3260.0, 44.0),
        look_at: Vec3::new(-1190.0, 3495.0, 10.0),
        duration_secs: 4.5,
        hour: 5.8,
        weather: 0.0,
        fov_xpyramid: 1.85,
        hard_cut_after: false,
    },
    CutsceneKeyframe {
        pos: Vec3::new(-1295.0, 3415.0, 22.0),
        look_at: Vec3::new(-1155.0, 3555.0, 9.0),
        duration_secs: 4.5,
        hour: 6.4,
        weather: 0.0,
        fov_xpyramid: 1.75,
        hard_cut_after: false,
    },
    CutsceneKeyframe {
        pos: Vec3::new(-1065.0, 3585.0, 32.0),
        look_at: Vec3::new(-1225.0, 3460.0, 10.0),
        duration_secs: 4.5,
        hour: 7.2,
        weather: 0.0,
        fov_xpyramid: 1.85,
        hard_cut_after: false,
    },
    CutsceneKeyframe {
        pos: Vec3::new(-890.0, 3770.0, 58.0),
        look_at: Vec3::new(-1220.0, 3460.0, 8.0),
        duration_secs: 3.0,
        hour: 8.0,
        weather: 0.0,
        fov_xpyramid: 1.95,
        hard_cut_after: false,
    },
];

const KF_YUZHNY_GES: &[CutsceneKeyframe] = &[
    CutsceneKeyframe {
        pos: Vec3::new(-2375.0, -4022.0, 42.0),
        look_at: Vec3::new(-2225.0, -3980.0, 26.0),
        duration_secs: 4.5,
        hour: 18.2,
        weather: 0.0,
        fov_xpyramid: 1.80,
        hard_cut_after: false,
    },
    CutsceneKeyframe {
        pos: Vec3::new(-2325.0, -4008.0, 24.0),
        look_at: Vec3::new(-2225.0, -3982.0, 24.0),
        duration_secs: 4.5,
        hour: 19.0,
        weather: 0.0,
        fov_xpyramid: 1.72,
        hard_cut_after: false,
    },
    CutsceneKeyframe {
        pos: Vec3::new(-2272.0, -4004.0, 19.0),
        look_at: Vec3::new(-2222.0, -3978.0, 30.0),
        duration_secs: 4.5,
        hour: 19.8,
        weather: 0.1,
        fov_xpyramid: 1.78,
        hard_cut_after: false,
    },
    CutsceneKeyframe {
        pos: Vec3::new(-2295.0, -4038.0, 56.0),
        look_at: Vec3::new(-2225.0, -3980.0, 24.0),
        duration_secs: 3.0,
        hour: 20.5,
        weather: 0.1,
        fov_xpyramid: 1.90,
        hard_cut_after: false,
    },
];

const KF_KLYUCHI_WATERFALL: &[CutsceneKeyframe] = &[
    CutsceneKeyframe {
        pos: Vec3::new(-3360.0, 3665.0, 44.0),
        look_at: Vec3::new(-3248.0, 3612.0, 14.0),
        duration_secs: 4.5,
        hour: 11.5,
        weather: 0.35,
        fov_xpyramid: 1.80,
        hard_cut_after: false,
    },
    CutsceneKeyframe {
        pos: Vec3::new(-3292.0, 3555.0, 24.0),
        look_at: Vec3::new(-3245.0, 3630.0, 14.0),
        duration_secs: 4.5,
        hour: 12.2,
        weather: 0.55,
        fov_xpyramid: 1.72,
        hard_cut_after: false,
    },
    CutsceneKeyframe {
        pos: Vec3::new(-3175.0, 3622.0, 32.0),
        look_at: Vec3::new(-3265.0, 3600.0, 14.0),
        duration_secs: 4.5,
        hour: 13.0,
        weather: 0.25,
        fov_xpyramid: 1.85,
        hard_cut_after: false,
    },
    CutsceneKeyframe {
        pos: Vec3::new(-3140.0, 3720.0, 56.0),
        look_at: Vec3::new(-3290.0, 3615.0, 18.0),
        duration_secs: 3.0,
        hour: 14.0,
        weather: 0.0,
        fov_xpyramid: 1.95,
        hard_cut_after: false,
    },
];

const KF_ALMAZNY_QUARRY: &[CutsceneKeyframe] = &[
    CutsceneKeyframe {
        pos: Vec3::new(4590.0, -5690.0, 488.0),
        look_at: Vec3::new(4740.0, -5800.0, 452.0),
        duration_secs: 4.5,
        hour: 7.5,
        weather: 0.0,
        fov_xpyramid: 1.85,
        hard_cut_after: false,
    },
    CutsceneKeyframe {
        pos: Vec3::new(4690.0, -5710.0, 472.0),
        look_at: Vec3::new(4890.0, -5810.0, 450.0),
        duration_secs: 4.5,
        hour: 8.5,
        weather: 0.0,
        fov_xpyramid: 1.80,
        hard_cut_after: false,
    },
    CutsceneKeyframe {
        pos: Vec3::new(4880.0, -5680.0, 494.0),
        look_at: Vec3::new(4735.0, -5800.0, 452.0),
        duration_secs: 4.5,
        hour: 9.5,
        weather: 0.0,
        fov_xpyramid: 1.90,
        hard_cut_after: false,
    },
];

const KF_NIZHNEGORSK_BRIDGE: &[CutsceneKeyframe] = &[
    CutsceneKeyframe {
        pos: Vec3::new(1455.0, 2060.0, 32.0),
        look_at: Vec3::new(1548.0, 2130.0, 11.0),
        duration_secs: 4.5,
        hour: 10.5,
        weather: 0.0,
        fov_xpyramid: 1.82,
        hard_cut_after: false,
    },
    CutsceneKeyframe {
        pos: Vec3::new(1538.0, 2080.0, 20.0),
        look_at: Vec3::new(1560.0, 2150.0, 11.0),
        duration_secs: 4.5,
        hour: 11.5,
        weather: 0.0,
        fov_xpyramid: 1.75,
        hard_cut_after: false,
    },
    CutsceneKeyframe {
        pos: Vec3::new(1635.0, 2195.0, 34.0),
        look_at: Vec3::new(1535.0, 2125.0, 11.0),
        duration_secs: 4.5,
        hour: 12.5,
        weather: 0.0,
        fov_xpyramid: 1.88,
        hard_cut_after: false,
    },
];

const KF_YUZHNY_NIGHT_RAIN: &[CutsceneKeyframe] = &[
    CutsceneKeyframe {
        pos: Vec3::new(-3062.0, -4582.0, 30.0),
        look_at: Vec3::new(-3015.0, -4622.0, 22.0),
        duration_secs: 4.5,
        hour: 21.1,
        weather: 0.85,
        fov_xpyramid: 1.82,
        hard_cut_after: false,
    },
    CutsceneKeyframe {
        pos: Vec3::new(-2992.0, -4612.0, 25.0),
        look_at: Vec3::new(-3030.0, -4630.0, 22.0),
        duration_secs: 4.5,
        hour: 21.5,
        weather: 0.92,
        fov_xpyramid: 1.75,
        hard_cut_after: false,
    },
    CutsceneKeyframe {
        pos: Vec3::new(-2945.0, -4655.0, 32.0),
        look_at: Vec3::new(-3018.0, -4616.0, 22.0),
        duration_secs: 4.5,
        hour: 22.0,
        weather: 0.85,
        fov_xpyramid: 1.85,
        hard_cut_after: false,
    },
];

const KF_BENCHMARK_TOUR: &[CutsceneKeyframe] = &[
    // 1. Bukhta Bridge (Sunrise + Sea)
    CutsceneKeyframe {
        pos: Vec3::new(-1360.0, 3290.0, 38.0),
        look_at: Vec3::new(-1190.0, 3495.0, 10.0),
        duration_secs: 3.5,
        hour: 6.2,
        weather: 0.0,
        fov_xpyramid: 1.85,
        hard_cut_after: false,
    },
    CutsceneKeyframe {
        pos: Vec3::new(-1110.0, 3550.0, 28.0),
        look_at: Vec3::new(-1225.0, 3460.0, 10.0),
        duration_secs: 0.15,
        hour: 6.8,
        weather: 0.0,
        fov_xpyramid: 1.85,
        hard_cut_after: true,
    },
    // 2. Yuzhny GES Dam & Spillway (Golden Sunset)
    CutsceneKeyframe {
        pos: Vec3::new(-2360.0, -4018.0, 38.0),
        look_at: Vec3::new(-2225.0, -3980.0, 25.0),
        duration_secs: 3.5,
        hour: 18.8,
        weather: 0.0,
        fov_xpyramid: 1.80,
        hard_cut_after: false,
    },
    CutsceneKeyframe {
        pos: Vec3::new(-2280.0, -4005.0, 22.0),
        look_at: Vec3::new(-2222.0, -3978.0, 28.0),
        duration_secs: 0.15,
        hour: 19.6,
        weather: 0.1,
        fov_xpyramid: 1.80,
        hard_cut_after: true,
    },
    // 3. Klyuchi Gorge (Rain)
    CutsceneKeyframe {
        pos: Vec3::new(-3345.0, 3655.0, 38.0),
        look_at: Vec3::new(-3248.0, 3612.0, 14.0),
        duration_secs: 3.5,
        hour: 12.2,
        weather: 0.5,
        fov_xpyramid: 1.80,
        hard_cut_after: false,
    },
    CutsceneKeyframe {
        pos: Vec3::new(-3190.0, 3615.0, 28.0),
        look_at: Vec3::new(-3260.0, 3600.0, 14.0),
        duration_secs: 0.15,
        hour: 12.8,
        weather: 0.35,
        fov_xpyramid: 1.80,
        hard_cut_after: true,
    },
    // 4. Almazny Alpine Valley (High altitude snow peaks)
    CutsceneKeyframe {
        pos: Vec3::new(4590.0, -5690.0, 488.0),
        look_at: Vec3::new(4740.0, -5800.0, 452.0),
        duration_secs: 3.5,
        hour: 8.0,
        weather: 0.0,
        fov_xpyramid: 1.85,
        hard_cut_after: false,
    },
    CutsceneKeyframe {
        pos: Vec3::new(4860.0, -5690.0, 486.0),
        look_at: Vec3::new(4735.0, -5800.0, 452.0),
        duration_secs: 0.15,
        hour: 9.0,
        weather: 0.0,
        fov_xpyramid: 1.85,
        hard_cut_after: true,
    },
    // 5. Yuzhny Night Storm (SSR + Base Lights + Rain)
    CutsceneKeyframe {
        pos: Vec3::new(-3058.0, -4585.0, 29.0),
        look_at: Vec3::new(-3015.0, -4622.0, 22.0),
        duration_secs: 3.5,
        hour: 21.3,
        weather: 0.90,
        fov_xpyramid: 1.82,
        hard_cut_after: false,
    },
    CutsceneKeyframe {
        pos: Vec3::new(-2955.0, -4648.0, 28.0),
        look_at: Vec3::new(-3018.0, -4616.0, 22.0),
        duration_secs: 0.1,
        hour: 21.8,
        weather: 0.85,
        fov_xpyramid: 1.85,
        hard_cut_after: false,
    },
];

/// Complete catalog of built-in showcase cutscenes & stress benchmarks displayed in `F11` Tab 6.
pub const BUILTIN_CUTSCENES: &[CutsceneDef] = &[
    CutsceneDef {
        id: "bukhta_bridge",
        title: "[Кат-сцена] Мост возле Бухты (Рассвет / Море)",
        kind: CutsceneKind::Keyframes(KF_BUKHTA_BRIDGE),
    },
    CutsceneDef {
        id: "yuzhny_ges",
        title: "[Кат-сцена] ГЭС возле Южного (Закат / Плотина)",
        kind: CutsceneKind::Keyframes(KF_YUZHNY_GES),
    },
    CutsceneDef {
        id: "klyuchi_waterfall",
        title: "[Кат-сцена] Водопад и ущелье Ключей (Дождь / Вода)",
        kind: CutsceneKind::Keyframes(KF_KLYUCHI_WATERFALL),
    },
    CutsceneDef {
        id: "almazny_quarry",
        title: "[Кат-сцена] Алмазный: Горная долина (Горы / Туман)",
        kind: CutsceneKind::Keyframes(KF_ALMAZNY_QUARRY),
    },
    CutsceneDef {
        id: "nizhnegorsk_bridge",
        title: "[Кат-сцена] Мост возле Нижнегорска (День / Река)",
        kind: CutsceneKind::Keyframes(KF_NIZHNEGORSK_BRIDGE),
    },
    CutsceneDef {
        id: "yuzhny_night_rain",
        title: "[Кат-сцена] Южный: Ночной ливень и аэропорт (SSR / Свет)",
        kind: CutsceneKind::Keyframes(KF_YUZHNY_NIGHT_RAIN),
    },
    CutsceneDef {
        id: "truck_orbit_360",
        title: "[Кат-сцена] Облёт грузовика 360° (День / Ночь / Дождь)",
        kind: CutsceneKind::TruckOrbit360 {
            radius: 11.5,
            height_min: 3.0,
            height_max: 5.2,
            duration_secs: 16.0,
        },
    },
    CutsceneDef {
        id: "benchmark_tour",
        title: "[Бенчмарк] Стресс-пролёт по 5 локациям (FPS / 1% Low)",
        kind: CutsceneKind::Keyframes(KF_BENCHMARK_TOUR),
    },
];

/// Looks up a built-in cutscene by display title or `builtin:<id>` token.
#[must_use]
pub fn find_builtin_cutscene(spec: &str) -> Option<CutsceneDef> {
    let trimmed = spec.trim();
    if let Some(id) = trimmed.strip_prefix(BUILTIN_CUTSCENE_PREFIX) {
        return BUILTIN_CUTSCENES
            .iter()
            .copied()
            .find(|c| c.id.eq_ignore_ascii_case(id));
    }
    BUILTIN_CUTSCENES
        .iter()
        .copied()
        .find(|c| c.title == trimmed || c.id.eq_ignore_ascii_case(trimmed))
}
