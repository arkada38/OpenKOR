//! 55-word Knuth subtractive random number generator used by the AI road graph and script cipher.

/// Number of 32-bit state words in the SGI/Knuth subtractive generator.
pub const STATE_LEN: usize = 55;

/// Retail seed constant (`161803398`).
pub const DEFAULT_SEED: u32 = 161_803_398;

/// 55-element Knuth subtractive RNG state (`table[55]`, `index1`, `index2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubtractiveRng {
    pub table: [u32; STATE_LEN],
    pub index1: u32,
    pub index2: u32,
}

impl Default for SubtractiveRng {
    fn default() -> Self {
        Self::init_default()
    }
}

impl SubtractiveRng {
    /// Initializes a subtractive generator from `seed` using the retail SGI warm-up.
    #[must_use]
    pub fn new(seed: u32) -> Self {
        let mut table = [0u32; STATE_LEN];
        let mut mj: u32 = seed;
        let mut mk: u32 = 1;
        table[54] = mj;
        let mut i: u32 = 0;
        while i < 1134 {
            let d = (i % 55) as usize;
            mj = mj.wrapping_sub(mk);
            table[d] = mk;
            let t = mj;
            mj = table[d];
            mk = t;
            i += 21;
        }
        for _ in 0..4 {
            for j in 0..STATE_LEN {
                table[j] = table[j].wrapping_sub(table[(j + 31) % STATE_LEN]);
            }
        }
        Self {
            table,
            index1: 0,
            index2: 31,
        }
    }

    /// Initializes the 55-word state with [`DEFAULT_SEED`] and `index1 = 0, index2 = 31`.
    #[must_use]
    pub fn init_default() -> Self {
        Self::new(DEFAULT_SEED)
    }

    /// Creates a generator from raw `(table, index1, index2)` state.
    #[must_use]
    pub const fn from_raw_parts(table: [u32; STATE_LEN], index1: u32, index2: u32) -> Self {
        Self {
            table,
            index1,
            index2,
        }
    }

    /// Returns the raw `(table, index1, index2)` state.
    #[must_use]
    pub const fn into_raw_parts(self) -> ([u32; STATE_LEN], u32, u32) {
        (self.table, self.index1, self.index2)
    }

    /// Returns a reference to the 55-word state table.
    #[must_use]
    pub const fn table(&self) -> &[u32; STATE_LEN] {
        &self.table
    }

    /// Returns the primary tap index (`rngIdxA`).
    #[must_use]
    pub const fn index1(&self) -> u32 {
        self.index1
    }

    /// Returns the secondary tap index (`rngIdxB`).
    #[must_use]
    pub const fn index2(&self) -> u32 {
        self.index2
    }

    /// Advances the generator by one 32-bit word, wrapping indices modulo 55 defensively.
    pub fn next_u32(&mut self) -> u32 {
        self.index1 = self.index1.wrapping_add(1) % (STATE_LEN as u32);
        self.index2 = self.index2.wrapping_add(1) % (STATE_LEN as u32);
        let i1 = self.index1 as usize;
        let i2 = self.index2 as usize;
        self.table[i1] = self.table[i1].wrapping_sub(self.table[i2]);
        self.table[i1]
    }

    /// Advances the generator and returns `table[index1] % limit`, or `None` if `limit == 0`.
    pub fn next_mod(&mut self, limit: u32) -> Option<u32> {
        if limit == 0 {
            return None;
        }
        Some(self.next_u32() % limit)
    }

    /// XORs `buf` in-place with the low byte of consecutive generator outputs.
    pub fn xor_bytes(&mut self, buf: &mut [u8]) {
        for byte in buf.iter_mut() {
            *byte ^= (self.next_u32() & 0xff) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_default_and_next_mod_are_deterministic() {
        let mut r1 = SubtractiveRng::init_default();
        let mut r2 = SubtractiveRng::init_default();
        assert_eq!(r1, r2);
        assert_eq!(r1.index1, 0);
        assert_eq!(r1.index2, 31);
        assert_eq!(r1.next_mod(0), None);
        // Failed limit == 0 must not mutate state.
        assert_eq!(r1, r2);

        for _ in 0..100 {
            let a = r1.next_mod(10_000).unwrap();
            let b = r2.next_mod(10_000).unwrap();
            assert_eq!(a, b);
            assert!(a < 10_000);
        }
    }

    #[test]
    fn wrapping_indices_do_not_panic() {
        let mut r = SubtractiveRng::init_default();
        r.index1 = u32::MAX;
        r.index2 = u32::MAX;
        let v = r.next_mod(100).unwrap();
        assert!(v < 100);
        assert_eq!(r.index1, 0);
        assert_eq!(r.index2, 0);
    }
}
