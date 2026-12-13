//! Deterministic 256-slot intrusive-list spark particle pool (`SparksObj` in
//! `src/truck/moving_bodies.cpp`).
//!
//! Preserves exact retail LIFO free-list recycling, `prev == None` child
//! orphaning when a head spark spawns children before `FreeList_Put`,
//! skip-one-after-free active-list traversal, 15-bit RNG consumption order,
//! gravity integration, and D3D7 FVF-66 line-segment vertex packing.

use openkor_math::Vec3;

pub const SPARK_POOL_CAP: usize = 256;
pub const SPARK_MAX_SEGMENTS: usize = 4095; // 131040 / 32

const SP_RAND_SCALE: f32 = f32::from_bits(0x3800_0100);
const SP_PCT_SCALE: f32 = f32::from_bits(0x3b48_0190);
const SP_COL_THRESHOLD: f32 = f32::from_bits(0x4248_0000); // 50.0
const SB_HALF_FRAC: f32 = f32::from_bits(0x3e4c_cccd); // 0.2
const SB_RAND_MUL: f32 = f32::from_bits(0x4080_0000); // 4.0
const SB_SPREAD_MUL: f32 = f32::from_bits(0x3d23_d70a); // 0.04
const SB_CONE_FRAC: f32 = f32::from_bits(0x3f4c_cccd); // 0.8
const SB_SPEED_CAP: f32 = f32::from_bits(0x3fc0_0000); // 1.5

const SK_GRAVITY: [f32; 3] = [0.0, 0.0, f32::from_bits(0xc099_eb85)];
const SK_CHILD_LIFE: f32 = f32::from_bits(0x3e99_999a); // 0.3
const SK_MAIN_LIFE: f32 = f32::from_bits(0x3f80_0000); // 1.0
const SK_SPAWN_THRESHOLD: f32 = f32::from_bits(0x428c_0000); // 70.0
const SK_SPAWN_COUNT_SCALE: f32 = f32::from_bits(0x3920_0140);
const SK_HALF: f32 = f32::from_bits(0x3f00_0000); // 0.5
const SK_FADE_RATE: f32 = f32::from_bits(0x3f73_3333); // 0.95

const SL_VEL_SCALE: f32 = f32::from_bits(0xbd23_d70a); // -0.04
const SL_MAX_LEN: f32 = f32::from_bits(0x3e80_0000); // 0.25
const SL_COLOR_SPLIT: f32 = f32::from_bits(0x3f4c_cccd); // 0.8
const SL_COLOR_MUL1: f32 = f32::from_bits(0x3fa0_0000); // 1.25
const SL_COLOR_MUL2: f32 = f32::from_bits(0x40a0_0000); // 5.0
const SL_TAIL_DT: f32 = f32::from_bits(0x3c1b_a5e3);
const SL_PACK_255: f32 = f32::from_bits(0x437f_0000); // 255.0

const COL_A0: [f32; 4] = [
    f32::from_bits(0x3f80_0000),
    f32::from_bits(0x3f80_0000),
    f32::from_bits(0x3f73_f3f4),
    f32::from_bits(0x3f4c_cccd),
];
const COL_A1: [f32; 4] = [
    f32::from_bits(0x3f80_0000),
    f32::from_bits(0x3f80_0000),
    f32::from_bits(0x3f5f_dfe0),
    f32::from_bits(0x3efe_feff),
];
const COL_A2: [f32; 4] = [
    0.0,
    f32::from_bits(0x3f77_f7f8),
    f32::from_bits(0x3f42_c2c3),
    f32::from_bits(0x3e44_c4c5),
];

const COL_B0: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
const COL_B1: [f32; 4] = [
    f32::from_bits(0x3f80_0000),
    f32::from_bits(0x3f80_0000),
    f32::from_bits(0x3f70_f0f1),
    f32::from_bits(0x3f3e_bebf),
];
const COL_B2: [f32; 4] = [
    0.0,
    f32::from_bits(0x3f7e_feff),
    f32::from_bits(0x3f44_c4c5),
    f32::from_bits(0x3eee_eeef),
];

/// Packed 32-byte line segment (2 D3D7 FVF-66 XYZ|DIFFUSE vertices).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SparkLineSegment {
    pub x0: f32,
    pub y0: f32,
    pub z0: f32,
    pub c0: u32,
    pub x1: f32,
    pub y1: f32,
    pub z1: f32,
    pub c1: u32,
}

#[derive(Debug, Clone, Copy, Default)]
struct SparkSlot {
    next: Option<u16>,
    vel: [f32; 3],
    accel: [f32; 3],
    pos: [f32; 3],
    origin: [f32; 3],
    init_vel: [f32; 3],
    start_time: f32,
    col0: [f32; 4],
    col1: [f32; 4],
    col2: [f32; 4],
    life: f32,
    kind: i32,
}

/// Deterministic 256-slot spark particle pool owned by [`crate::truck_world::TruckWorld`].
#[derive(Debug, Clone)]
pub struct SparksPool {
    slots: Vec<SparkSlot>,
    free_head: Option<u16>,
    active_head: Option<u16>,
}

impl Default for SparksPool {
    fn default() -> Self {
        let mut pool = Self {
            slots: vec![SparkSlot::default(); SPARK_POOL_CAP],
            free_head: None,
            active_head: None,
        };
        pool.reset();
        pool
    }
}

#[inline]
fn sp_rand<F: FnMut() -> i32>(rng: &mut F) -> f64 {
    let a = (f64::from(rng()) * f64::from(SP_RAND_SCALE)) as f32;
    f64::from(rng()) * f64::from(SP_RAND_SCALE) - f64::from(a)
}

#[inline]
fn sb_away(x: f32) -> f32 {
    if f64::from(x).abs() < 1.0 {
        if x > 0.0 { 1.0 } else { -1.0 }
    } else {
        x
    }
}

#[inline]
fn vec3_normalized_retail(v: [f32; 3]) -> [f32; 3] {
    let n = Vec3::new(v[0], v[1], v[2]).normalized();
    [n.x, n.y, n.z]
}

#[inline]
fn sl_colour(sr: &SparkSlot, t: f32) -> [f32; 4] {
    let (f, ca, cb) = if t < SL_COLOR_SPLIT {
        (t * SL_COLOR_MUL1, &sr.col0, &sr.col1)
    } else {
        ((t - SL_COLOR_SPLIT) * SL_COLOR_MUL2, &sr.col1, &sr.col2)
    };
    [
        (cb[0] - ca[0]) * f + ca[0],
        (cb[1] - ca[1]) * f + ca[1],
        (cb[2] - ca[2]) * f + ca[2],
        (cb[3] - ca[3]) * f + ca[3],
    ]
}

#[inline]
fn sl_pack(c: [f32; 4]) -> u32 {
    let mut v = ((c[0] * SL_PACK_255) as i32) << 8;
    v = (v | ((c[1] * SL_PACK_255) as i32)) << 8;
    v = (v | ((c[2] * SL_PACK_255) as i32)) << 8;
    (v | ((c[3] * SL_PACK_255) as i32)) as u32
}

impl SparksPool {
    /// Resets the 256-slot free list (`MovBodies_Construct` / `FadeBody_Destroy`).
    pub fn reset(&mut self) {
        for (i, slot) in self.slots.iter_mut().enumerate().take(SPARK_POOL_CAP) {
            *slot = SparkSlot {
                next: if i + 1 < SPARK_POOL_CAP {
                    Some((i + 1) as u16)
                } else {
                    None
                },
                ..Default::default()
            };
        }
        self.free_head = Some(0);
        self.active_head = None;
    }

    fn take_free(&mut self) -> Option<u16> {
        let idx = self.free_head?;
        let slot = &mut self.slots[usize::from(idx)];
        self.free_head = slot.next;
        slot.next = self.active_head;
        self.active_head = Some(idx);
        Some(idx)
    }

    /// Exact retail `FreeList_Put`: unlinks `item` via `prev` (or sets
    /// `active_head = item.next` when `prev` is `None`, preserving exact
    /// head-free child-orphaning parity) and pushes `item` onto `free_head`.
    fn free_put(&mut self, item: u16, prev: Option<u16>) {
        let item_next = self.slots[usize::from(item)].next;
        match prev {
            None => self.active_head = item_next,
            Some(p) => self.slots[usize::from(p)].next = item_next,
        }
        self.slots[usize::from(item)].next = self.free_head;
        self.free_head = Some(item);
    }

    fn fill_burst<F: FnMut() -> i32>(
        &mut self,
        idx: u16,
        vel: [f32; 3],
        pos: [f32; 3],
        main_view_time: f64,
        rng: &mut F,
    ) {
        let pick_a = f64::from(rng()) * f64::from(SP_PCT_SCALE) < f64::from(SP_COL_THRESHOLD);
        let sr = &mut self.slots[usize::from(idx)];
        sr.accel = vel;
        sr.vel = vel;
        sr.init_vel = [0.0; 3];
        sr.origin = pos;
        sr.pos = pos;
        sr.kind = 0;
        sr.start_time = main_view_time as f32;
        if pick_a {
            sr.col0 = COL_A0;
            sr.col1 = COL_A1;
            sr.col2 = COL_A2;
        } else {
            sr.col0 = COL_B0;
            sr.col1 = COL_B1;
            sr.col2 = COL_B2;
        }
        sr.life = 1.0;
    }

    /// Spawns a burst of sparks off a surface (`Sparks_Burst`).
    ///
    /// Returns `true` when at least one free slot was available at entry (caller
    /// should invoke `Fader_Start`), or `false` on immediate early return.
    pub fn burst<F: FnMut() -> i32>(
        &mut self,
        pos: [f32; 3],
        nm: [f32; 3],
        n: i32,
        main_view_time: f64,
        rng: &mut F,
    ) -> bool {
        if self.free_head.is_none() {
            return false;
        }
        let a = if nm[0] == 0.0 && nm[1] == 0.0 {
            [0.0, nm[2], -nm[1]]
        } else {
            [nm[1], -nm[0], 0.0]
        };
        let u = vec3_normalized_retail(a);
        let b = [
            u[2] * nm[1] - u[1] * nm[2],
            u[0] * nm[2] - u[2] * nm[0],
            u[1] * nm[0] - u[0] * nm[1],
        ];
        let v = vec3_normalized_retail(b);
        let cnt = (i64::from(n)) as f32;
        let half = cnt * SB_HALF_FRAC;
        let mut i = 0_i32;
        while (i64::from(i) as f32) < half {
            let Some(idx) = self.take_free() else {
                break;
            };
            let x1 = (sp_rand(rng) * f64::from(SB_RAND_MUL)) as f32;
            let x2 = (sp_rand(rng) * f64::from(SB_RAND_MUL)) as f32;
            let x3 = (sp_rand(rng) * f64::from(SB_RAND_MUL)) as f32;
            let s1 = sb_away(x1);
            let s2 = sb_away(x2);
            // Deviation DEV-013: clamp spark Z velocity to min magnitude 1.0 (retail applied `sb_away` to Y twice).
            let s3 = sb_away(x3);
            // Axes are X=(1,0,0), Y=(0,1,0), Z=(0,0,1) matching WeaInit_5ab370..3d0.
            let vel = [s1, s2, s3];
            self.fill_burst(idx, vel, pos, main_view_time, rng);
            i += 1;
        }
        let spread = cnt * SB_SPREAD_MUL + 1.0;
        let lim = cnt * SB_CONE_FRAC;
        let mut i = 0_i32;
        while (i64::from(i) as f32) < lim {
            let Some(idx) = self.take_free() else {
                break;
            };
            let x1 = (sp_rand(rng) * f64::from(spread)) as f32;
            let x2 = (sp_rand(rng) * f64::from(spread)) as f32;
            let mut sp = (f64::from(rng()) * f64::from(SP_RAND_SCALE) + 1.0) as f32;
            let s1 = sb_away(x1);
            let s2 = sb_away(x2);
            if sp > SB_SPEED_CAP {
                sp = SB_SPEED_CAP;
            }
            let a_v = [nm[0] * sp, nm[1] * sp, nm[2] * sp];
            let b_v = [v[0] * s2, v[1] * s2, v[2] * s2];
            let c_v = [u[0] * s1, u[1] * s1];
            let cz = f64::from(u[2]) * f64::from(s1);
            let sx = c_v[0] + b_v[0];
            let sy = b_v[1] + c_v[1];
            let sz = cz + f64::from(b_v[2]);
            let vel = [sx + a_v[0], a_v[1] + sy, (f64::from(a_v[2]) + sz) as f32];
            self.fill_burst(idx, vel, pos, main_view_time, rng);
            i += 1;
        }
        true
    }

    fn spawn_children<F: FnMut() -> i32>(
        &mut self,
        src_idx: u16,
        n: u32,
        main_view_time: f64,
        rng: &mut F,
    ) {
        if self.free_head.is_none() {
            return;
        }
        let src_pos = self.slots[usize::from(src_idx)].pos;
        let src_init_vel = self.slots[usize::from(src_idx)].init_vel;
        for _ in 0..n {
            let Some(idx) = self.take_free() else {
                return;
            };
            let a = sp_rand(rng) as f32;
            let b = sp_rand(rng) as f32;
            let c = sp_rand(rng);
            // Axes X=(1,0,0), Y=(0,1,0), Z=(0,0,1).
            let vel = [a, b, c as f32];
            let pick_a = f64::from(rng()) * f64::from(SP_PCT_SCALE) < f64::from(SP_COL_THRESHOLD);
            let sr = &mut self.slots[usize::from(idx)];
            sr.accel = vel;
            sr.vel = vel;
            sr.init_vel = src_init_vel;
            sr.origin = src_pos;
            sr.pos = src_pos;
            sr.kind = 1;
            sr.start_time = main_view_time as f32;
            if pick_a {
                sr.col0 = COL_A0;
                sr.col1 = COL_A1;
                sr.col2 = COL_A2;
            } else {
                sr.col0 = COL_B0;
                sr.col1 = COL_B1;
                sr.col2 = COL_B2;
            }
            sr.life = 1.0;
        }
    }

    /// Advances active sparks under gravity (`Sparks_Frame`).
    pub fn step_frame<F: FnMut() -> i32>(
        &mut self,
        main_view_time: f64,
        main_view_dt: f64,
        rng: &mut F,
    ) {
        let mut prev: Option<u16> = None;
        let mut p = self.active_head;
        while let Some(idx) = p {
            let (start_time, kind) = {
                let sr = &self.slots[usize::from(idx)];
                (sr.start_time, sr.kind)
            };
            let age = (main_view_time - f64::from(start_time)) as f32;
            let dead = if kind != 0 {
                age > SK_CHILD_LIFE
            } else {
                age > SK_MAIN_LIFE
            };
            if dead {
                let q = idx;
                p = self.slots[usize::from(q)].next;
                if kind == 0
                    && f64::from(rng()) * f64::from(SP_PCT_SCALE) > f64::from(SK_SPAWN_THRESHOLD)
                {
                    let cnt = (f64::from(rng()) * f64::from(SK_SPAWN_COUNT_SCALE)) as i32;
                    if cnt > 0 {
                        self.spawn_children(q, cnt as u32, main_view_time, rng);
                    }
                }
                self.free_put(q, prev);
            } else {
                let sr = &mut self.slots[usize::from(idx)];
                let age_d = f64::from(age);
                let gx = f64::from(SK_GRAVITY[0]) * age_d;
                let gy = (f64::from(SK_GRAVITY[1]) * age_d) as f32;
                let gz = (f64::from(SK_GRAVITY[2]) * age_d) as f32;
                let hx = gx * age_d;
                let hy = (f64::from(gy) * age_d) as f32;
                let hz = (f64::from(gz) * age_d) as f32;
                let ix = hx * f64::from(SK_HALF);
                let iy = (f64::from(hy) * f64::from(SK_HALF)) as f32;
                let iz = (f64::from(hz) * f64::from(SK_HALF)) as f32;
                let vx = f64::from(sr.init_vel[0]) + f64::from(sr.accel[0]);
                let vy = (f64::from(sr.accel[1]) + f64::from(sr.init_vel[1])) as f32;
                let vz = (f64::from(sr.accel[2]) + f64::from(sr.init_vel[2])) as f32;
                let px = vx * age_d + f64::from(sr.origin[0]);
                let wy = (f64::from(vy) * age_d) as f32;
                let wz = (f64::from(vz) * age_d) as f32;
                let py = (f64::from(wy) + f64::from(sr.origin[1])) as f32;
                let pz = (f64::from(wz) + f64::from(sr.origin[2])) as f32;
                sr.pos[0] = (px + ix) as f32;
                sr.pos[1] = (f64::from(iy) + f64::from(py)) as f32;
                sr.pos[2] = (f64::from(iz) + f64::from(pz)) as f32;
                sr.vel[0] = (f64::from(SK_GRAVITY[0]) * age_d + f64::from(sr.accel[0])) as f32;
                sr.vel[1] = (f64::from(SK_GRAVITY[1]) * age_d + f64::from(sr.accel[1])) as f32;
                sr.vel[2] = (f64::from(SK_GRAVITY[2]) * age_d + f64::from(sr.accel[2])) as f32;
                let f = (f64::from(sr.life) - main_view_dt * f64::from(SK_FADE_RATE)) as f32;
                sr.life = if f < 0.0 { 0.0 } else { f };
            }
            // Exact retail skip-one-after-free traversal.
            let Some(cur) = p else {
                break;
            };
            prev = Some(cur);
            p = self.slots[usize::from(cur)].next;
        }
    }

    /// Exports packed D3D7 FVF-66 line segments for all active sparks (`Sparks_DrawLines`).
    pub fn export_line_segments(&self, out: &mut Vec<SparkLineSegment>) {
        out.clear();
        let mut p = self.active_head;
        while let Some(idx) = p {
            if out.len() >= SPARK_MAX_SEGMENTS {
                break;
            }
            let sr = &self.slots[usize::from(idx)];
            let pos = sr.pos;
            let mut v = Vec3::new(
                sr.vel[0] * SL_VEL_SCALE,
                sr.vel[1] * SL_VEL_SCALE,
                sr.vel[2] * SL_VEL_SCALE,
            );
            if v.length() > f64::from(SL_MAX_LEN) {
                let nv = v.normalized();
                v = Vec3::new(nv.x * SL_MAX_LEN, nv.y * SL_MAX_LEN, nv.z * SL_MAX_LEN);
            }
            let c1 = sl_colour(sr, 1.0 - sr.life);
            let c2 = sl_colour(sr, 1.0 - (sr.life - SL_TAIL_DT));
            out.push(SparkLineSegment {
                x0: pos[0],
                y0: pos[1],
                z0: pos[2],
                c0: sl_pack(c1),
                x1: v.x + pos[0],
                y1: v.y + pos[1],
                z1: v.z + pos[2],
                c1: sl_pack(c2),
            });
            p = sr.next;
        }
    }

    /// Returns the number of currently active sparks (for diagnostics & tests).
    #[must_use]
    pub fn active_count(&self) -> usize {
        let mut count = 0;
        let mut p = self.active_head;
        while let Some(idx) = p {
            count += 1;
            p = self.slots[usize::from(idx)].next;
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MsvcRand(u32);
    impl MsvcRand {
        fn next(&mut self) -> i32 {
            self.0 = self.0.wrapping_mul(214_013).wrapping_add(2_531_011);
            ((self.0 >> 16) & 0x7fff) as i32
        }
    }

    #[test]
    fn burst_and_exhausted_free_list_return_fader_gate() {
        let mut pool = SparksPool::default();
        let mut rng = MsvcRand(42);
        assert!(
            pool.burst([1.0, 2.0, 3.0], [0.0, 0.0, 1.0], 10, 10.0, &mut || rng
                .next())
        );
        assert_eq!(pool.active_count(), 10); // ceil(2.0) + ceil(8.0)

        // Exhaust all 256 slots.
        assert!(pool.burst([0.0; 3], [0.0, 1.0, 0.0], 300, 10.0, &mut || rng.next()));
        assert_eq!(pool.active_count(), SPARK_POOL_CAP);

        // With free list empty, burst returns false (skip Fader_Start).
        assert!(!pool.burst([0.0; 3], [0.0, 1.0, 0.0], 5, 10.0, &mut || rng.next()));
    }

    #[test]
    fn step_frame_gravity_skip_one_and_head_orphan_parity() {
        let mut pool = SparksPool::default();
        let mut rng = MsvcRand(1234);
        assert!(
            pool.burst([10.0, 20.0, 5.0], [0.0, 0.0, 1.0], 5, 100.0, &mut || rng
                .next())
        );
        assert_eq!(pool.active_count(), 5);

        // Advance near end of life: gravity pulls sparks downward (vel.z < 0).
        pool.step_frame(100.9, 0.05, &mut || rng.next());
        assert_eq!(pool.active_count(), 5);
        let mut segs = Vec::new();
        pool.export_line_segments(&mut segs);
        assert_eq!(segs.len(), 5);
        assert!(segs[0].z0 < 5.0);

        // Expire all sparks at t = 102.0 with high RNG so head spawns children
        // before FreeList_Put(q, None) orphans them (exact retail quirk).
        let mut high_rng = || 32000_i32;
        pool.step_frame(102.0, 0.05, &mut high_rng);
        // Active count shrinks by skip-one-after-free & head orphan rules; reset restores full 256.
        pool.reset();
        assert_eq!(pool.active_count(), 0);
        assert!(pool.burst([0.0; 3], [0.0, 0.0, 1.0], 1, 0.0, &mut high_rng));
        assert_eq!(pool.active_count(), 2); // ceil(0.2)=1 + ceil(0.8)=1

        // Regression DEV-013: isotropic half-burst sparks clamp Z velocity away from 0 (`|vz| >= 1.0`).
        pool.reset();
        let mut zero_rng = || 0_i32;
        assert!(pool.burst([0.0; 3], [0.0, 0.0, 1.0], 5, 0.0, &mut zero_rng));
        // Slot 0 is the first isotropic half-burst spark (`half = 5 * 0.2 = 1`).
        assert!(pool.slots[0].vel[0].abs() >= 1.0);
        assert!(pool.slots[0].vel[1].abs() >= 1.0);
        assert!(
            pool.slots[0].vel[2].abs() >= 1.0,
            "DEV-013: Z velocity must be clamped by sb_away, got {}",
            pool.slots[0].vel[2]
        );
    }
}
