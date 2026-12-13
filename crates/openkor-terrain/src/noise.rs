//! Owned, zero-global procedural gradient noise tables for terrain foliage
//! (`Noise_Seed`, `Noise_Lattice`, and `Noise_Lattice2`).

use openkor_math::safe_sqrt;

/// Total padded table length (`256` base entries + `256` mirrored + `2` spare).
pub const NOISE_TABLE_LEN: usize = 514;
/// Base entry count before mirroring.
pub const NOISE_BASE_LEN: usize = 256;

/// Exact retail `1.0 / 32767.0` single-precision constant (`3.0518509447574615e-5_f32`).
const RAND_INV_32767: f32 = f32::from_bits(0x3800_0100);
/// Exact retail `0.75 / 32767.0` single-precision constant (`2.288888208568096e-5_f32`).
const SCALE_RAND_STEP: f32 = f32::from_bits(0x37c0_0180);
const SCALE_BASE: f32 = 0.25_f32;

/// Raw IEEE-754 bit-level lattice lookup returned by [`NoiseTables::lattice`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LatticeSample {
    pub grad_bits: [u32; 3],
    pub scale_bits: u32,
    pub kind: u32,
    pub sign: i32,
}

/// Decoded 2D lattice lookup (`z = 1`) returned by [`NoiseTables::lattice2`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Lattice2Sample {
    pub grad: [f32; 3],
    pub scale: f32,
    pub kind: u32,
    pub sign: i32,
}

/// Owned terrain gradient noise lookup tables matching the retail `Noise_*`
/// implementation without global mutable state.
#[derive(Debug, Clone, PartialEq)]
pub struct NoiseTables {
    perm: [i32; NOISE_TABLE_LEN],
    grad: [[f32; 3]; NOISE_TABLE_LEN],
    kind: [u32; NOISE_TABLE_LEN],
    scale_bits: [u32; NOISE_TABLE_LEN],
    sign: [i32; NOISE_TABLE_LEN],
}

impl Default for NoiseTables {
    fn default() -> Self {
        Self::new()
    }
}

impl NoiseTables {
    /// Creates zero-initialized noise tables matching unseeded retail BSS state.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            perm: [0; NOISE_TABLE_LEN],
            grad: [[0.0; 3]; NOISE_TABLE_LEN],
            kind: [0; NOISE_TABLE_LEN],
            scale_bits: [0; NOISE_TABLE_LEN],
            sign: [0; NOISE_TABLE_LEN],
        }
    }

    /// Reseeds the noise tables from a caller-provided PRNG stream (`Noise_Seed`).
    ///
    /// Preserves `perm[256]` across consecutive calls on the same instance so
    /// repeated seeding (e.g., five decal sets constructed back-to-back) matches
    /// retail stateful permutation behavior identically.
    pub fn reseed(&mut self, mut rng_next: impl FnMut() -> i32) {
        #[inline]
        fn ns_rand(rng_next: &mut impl FnMut() -> i32) -> f64 {
            f64::from(rng_next()) * f64::from(RAND_INV_32767)
        }

        for i in 0..NOISE_BASE_LEN {
            let (x, y, z, l2) = loop {
                let r1 = ns_rand(&mut rng_next) as f32;
                let r2 = ns_rand(&mut rng_next) as f32;
                let r3 = ns_rand(&mut rng_next) as f32;
                let r4 = ns_rand(&mut rng_next) as f32;
                let r5 = ns_rand(&mut rng_next);
                let x = (f64::from(r4) - r5) as f32;
                let y = (f64::from(r2) - f64::from(r3)) as f32;
                let z = ns_rand(&mut rng_next) - f64::from(r1);
                let l2 = z * z + f64::from(x) * f64::from(x) + f64::from(y) * f64::from(y);
                if l2 > 1.0 {
                    continue;
                }
                break (x, y, z, l2);
            };
            let len = safe_sqrt(l2);
            self.grad[i] = [
                (f64::from(x) / len) as f32,
                (f64::from(y) / len) as f32,
                (z / len) as f32,
            ];
            self.sign[i] = i32::from(ns_rand(&mut rng_next) > 0.0);
            self.kind[i] = if ns_rand(&mut rng_next) > 0.5 {
                if ns_rand(&mut rng_next) > 0.5 { 0 } else { 1 }
            } else if ns_rand(&mut rng_next) > 0.5 {
                2
            } else {
                3
            };
            let scale =
                (f64::from(rng_next()) * f64::from(SCALE_RAND_STEP) + f64::from(SCALE_BASE)) as f32;
            self.scale_bits[i] = scale.to_bits();
        }

        for (j, slot) in self.perm[..NOISE_BASE_LEN].iter_mut().enumerate() {
            *slot = j as i32;
        }
        let mut idx = NOISE_BASE_LEN;
        while idx > 0 {
            let k = rng_next().rem_euclid(NOISE_BASE_LEN as i32) as usize;
            self.perm.swap(idx, k);
            idx -= 2;
        }

        for i in 0..NOISE_BASE_LEN {
            self.perm[NOISE_BASE_LEN + i] = self.perm[i];
            self.grad[NOISE_BASE_LEN + i] = self.grad[i];
            self.sign[NOISE_BASE_LEN + i] = self.sign[i];
            // Deviation DEV-024: mirror kind and scale_bits across 256..512 instead of
            // overwriting slot 256 on every iteration and leaving 257..512 zeroed.
            self.kind[NOISE_BASE_LEN + i] = self.kind[i];
            self.scale_bits[NOISE_BASE_LEN + i] = self.scale_bits[i];
        }
    }

    /// Evaluates the 3D gradient noise lattice at `(x, y, z)` (`Noise_Lattice`).
    #[must_use]
    pub fn lattice(&self, x: i32, y: i32, z: i32) -> LatticeSample {
        let ix = (if x <= 0 { x.wrapping_neg() } else { x } & 255) as usize;
        let iy = (if y <= 0 { y.wrapping_neg() } else { y } & 255) as usize;
        let iz = (if z <= 0 { z.wrapping_neg() } else { z } & 255) as usize;
        let p1 = self.perm[ix] as usize;
        let p2 = self.perm[p1 + iy] as usize;
        let idx = p2 + iz;
        let g = self.grad[idx];
        LatticeSample {
            grad_bits: [g[0].to_bits(), g[1].to_bits(), g[2].to_bits()],
            scale_bits: self.scale_bits[idx],
            kind: self.kind[idx],
            sign: self.sign[idx],
        }
    }

    /// Evaluates the 2D foliage noise lattice at `(x, y, 1)` (`Noise_Lattice2`).
    #[must_use]
    pub fn lattice2(&self, x: i32, y: i32) -> Lattice2Sample {
        let s = self.lattice(x, y, 1);
        Lattice2Sample {
            grad: [
                f32::from_bits(s.grad_bits[0]),
                f32::from_bits(s.grad_bits[1]),
                f32::from_bits(s.grad_bits[2]),
            ],
            scale: f32::from_bits(s.scale_bits),
            kind: s.kind,
            sign: s.sign,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MsvcLcg(u32);

    impl MsvcLcg {
        fn new(seed: u32) -> Self {
            Self(seed)
        }

        fn next(&mut self) -> i32 {
            self.0 = self.0.wrapping_mul(214_013).wrapping_add(2_531_011);
            ((self.0 >> 16) & 0x7fff) as i32
        }
    }

    #[test]
    fn unseeded_tables_return_all_zeros_even_for_extreme_coords() {
        let tables = NoiseTables::new();
        for (x, y, z) in [
            (0, 0, 0),
            (13, -27, 255),
            (i32::MIN, i32::MIN, i32::MIN),
            (i32::MAX, -1, 500),
        ] {
            let s = tables.lattice(x, y, z);
            assert_eq!(s, LatticeSample::default());
        }
    }

    #[test]
    fn reseed_produces_unit_gradients_and_valid_ranges() {
        let mut rng = MsvcLcg::new(2158);
        let mut tables = NoiseTables::new();
        tables.reseed(|| rng.next());

        for i in 0..NOISE_BASE_LEN {
            let g = tables.grad[i];
            let len = (f64::from(g[0]).powi(2) + f64::from(g[1]).powi(2) + f64::from(g[2]).powi(2))
                .sqrt();
            assert!((len - 1.0).abs() < 1e-5, "non-unit grad at {i}: {len}");
            assert!(tables.sign[i] == 0 || tables.sign[i] == 1);
            assert!(tables.kind[i] <= 3);
            let scale = f32::from_bits(tables.scale_bits[i]);
            assert!((0.25..=1.0001).contains(&scale));
            // Mirrored halves for perm, grad, sign, kind, scale_bits match 0..256 (DEV-024)
            assert_eq!(tables.perm[NOISE_BASE_LEN + i], tables.perm[i]);
            assert_eq!(tables.grad[NOISE_BASE_LEN + i], tables.grad[i]);
            assert_eq!(tables.sign[NOISE_BASE_LEN + i], tables.sign[i]);
            assert_eq!(tables.kind[NOISE_BASE_LEN + i], tables.kind[i]);
            assert_eq!(tables.scale_bits[NOISE_BASE_LEN + i], tables.scale_bits[i]);
        }
    }

    #[test]
    fn consecutive_reseeds_preserve_perm_256_state() {
        let mut fresh = NoiseTables::new();
        let mut rng_fresh = MsvcLcg::new(2158);
        fresh.reseed(|| rng_fresh.next());

        // First reseed with an LCG seed that swaps index 0 so perm[256] (= perm[0]) != 0,
        // then reseed with 2158: the first shuffle swap reads perm[256] != 0.
        let mut carried = NoiseTables::new();
        for prior_seed in 1_u32..100 {
            let mut rng_prior = MsvcLcg::new(prior_seed);
            carried.reseed(|| rng_prior.next());
            if carried.perm[NOISE_BASE_LEN] != 0 {
                break;
            }
        }
        assert_ne!(carried.perm[NOISE_BASE_LEN], 0);

        let mut rng_second = MsvcLcg::new(2158);
        carried.reseed(|| rng_second.next());

        assert_ne!(fresh.perm[..256], carried.perm[..256]);
        // Gradients, signs, kinds, and scales are freshly overwritten from seed 2158.
        assert_eq!(fresh.grad[..512], carried.grad[..512]);
        assert_eq!(fresh.sign[..512], carried.sign[..512]);
        assert_eq!(fresh.kind[..512], carried.kind[..512]);
        assert_eq!(fresh.scale_bits[..512], carried.scale_bits[..512]);
    }

    #[test]
    fn lattice_handles_negative_i32_min_slot_256_and_high_z_mirrored_tail() {
        let mut rng = MsvcLcg::new(2158);
        let mut tables = NoiseTables::new();
        tables.reseed(|| rng.next());

        // Negative coordinate symmetry: -x == x; i32::MIN wraps to 0
        assert_eq!(tables.lattice(-17, -42, -9), tables.lattice(17, 42, 9));
        assert_eq!(
            tables.lattice(i32::MIN, i32::MIN, i32::MIN),
            tables.lattice(0, 0, 0)
        );

        // Find (x, y) where perm[perm[x] + y] == 255 so lattice2 (z=1) hits idx == 256
        // and z == 255 hits idx == 510 (mirrored from slots 0 and 254 via DEV-024).
        let mut found = None;
        'outer: for x in 0..256_i32 {
            let p1 = tables.perm[x as usize] as usize;
            for y in 0..256_i32 {
                if tables.perm[p1 + y as usize] == 255 {
                    found = Some((x, y));
                    break 'outer;
                }
            }
        }
        let (x, y) = found.expect("permutation must contain 255");
        let at_256 = tables.lattice2(x, y);
        assert_eq!(at_256.kind, tables.kind[0]);
        assert_eq!(at_256.scale.to_bits(), tables.scale_bits[0]);

        let at_510 = tables.lattice(x, y, 255);
        assert_eq!(at_510.kind, tables.kind[254]);
        assert_eq!(at_510.scale_bits, tables.scale_bits[254]);
        assert_eq!(at_510.sign, tables.sign[510]);
        assert_eq!(
            at_510.grad_bits,
            [
                tables.grad[510][0].to_bits(),
                tables.grad[510][1].to_bits(),
                tables.grad[510][2].to_bits(),
            ]
        );
    }

    #[test]
    fn zero_and_negative_mock_rng_do_not_panic() {
        // Constant 0 RNG produces l2 == 0.0 -> 0.0 / 0.0 == NaN gradients without panicking.
        let mut zero_tables = NoiseTables::new();
        zero_tables.reseed(|| 0);
        let s = zero_tables.lattice2(1, 2);
        assert!(s.grad[0].is_nan() && s.grad[1].is_nan() && s.grad[2].is_nan());
        assert_eq!(s.sign, 0);
        assert_eq!(s.kind, 3);
        assert_eq!(s.scale, 0.25);

        // Negative mock RNG values are mapped safely via rem_euclid(256).
        let mut neg_tables = NoiseTables::new();
        let mut ctr = -1_i32;
        neg_tables.reseed(|| {
            ctr = ctr.wrapping_sub(7);
            if ctr < -1000 {
                ctr = -1;
            }
            ctr
        });
        let s_neg = neg_tables.lattice(3, 5, 7);
        assert!(s_neg.kind <= 3);
    }
}
