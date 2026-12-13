//! LSB-first bitstream reader for Intel Indeo 5 (`IV50`) packets.

use crate::video::VideoError;

/// Bounds-checked little-endian (LSB-first) bit reader.
pub(crate) struct LsbBitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
    total_bits: usize,
}

impl<'a> LsbBitReader<'a> {
    #[must_use]
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            bit_pos: 0,
            total_bits: data.len().saturating_mul(8),
        }
    }

    #[must_use]
    pub(crate) const fn bits_consumed(&self) -> usize {
        self.bit_pos
    }

    #[must_use]
    pub(crate) const fn bits_left(&self) -> usize {
        self.total_bits.saturating_sub(self.bit_pos)
    }

    /// Peeks up to 24 bits LSB-first without advancing; pads missing tail bits with zero.
    #[inline]
    #[must_use]
    pub(crate) fn peek_bits_padded(&self, count: u32) -> u32 {
        debug_assert!(count <= 24);
        if count == 0 {
            return 0;
        }
        let byte_idx = self.bit_pos >> 3;
        let bit_off = self.bit_pos & 7;
        let mut word = 0u32;
        for i in 0..4 {
            if let Some(&b) = self.data.get(byte_idx + i) {
                word |= (b as u32) << (i * 8);
            }
        }
        (word >> bit_off) & ((1u32 << count) - 1)
    }

    /// Reads `count` bits (`0..=32`) LSB-first, failing if fewer than `count` bits remain.
    #[inline]
    pub(crate) fn read_bits(&mut self, count: u32) -> Result<u32, VideoError> {
        debug_assert!(count <= 32);
        if count == 0 {
            return Ok(0);
        }
        if (count as usize) > self.bits_left() {
            return Err(VideoError::TruncatedStream("Indeo 5 bitstream"));
        }
        let byte_idx = self.bit_pos >> 3;
        let bit_off = self.bit_pos & 7;
        let mut word = 0u64;
        for i in 0..5 {
            if let Some(&b) = self.data.get(byte_idx + i) {
                word |= (b as u64) << (i * 8);
            }
        }
        self.bit_pos += count as usize;
        let mask = if count == 32 {
            u64::from(u32::MAX)
        } else {
            (1u64 << count) - 1
        };
        Ok(((word >> bit_off) & mask) as u32)
    }

    /// Reads a single bit as `bool`.
    #[inline]
    pub(crate) fn read_bit(&mut self) -> Result<bool, VideoError> {
        Ok(self.read_bits(1)? != 0)
    }

    /// Advances the cursor by `count` bits, failing on over-read.
    #[inline]
    pub(crate) fn skip_bits(&mut self, count: usize) -> Result<(), VideoError> {
        if count > self.bits_left() {
            return Err(VideoError::TruncatedStream("Indeo 5 skip_bits"));
        }
        self.bit_pos += count;
        Ok(())
    }

    /// Advances to the next byte boundary if not already byte-aligned.
    #[inline]
    pub(crate) fn align_byte(&mut self) {
        let rem = self.bit_pos & 7;
        if rem != 0 {
            self.bit_pos = (self.bit_pos + (8 - rem)).min(self.total_bits);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_lsb_bits_and_detects_truncation() {
        // 0x1F = 0b0001_1111, 0xA5 = 0b1010_0101
        let data = [0x1F, 0xA5, 0x03];
        let mut br = LsbBitReader::new(&data);
        assert_eq!(br.read_bits(5).unwrap(), 0x1F);
        assert_eq!(br.read_bits(3).unwrap(), 0);
        assert_eq!(br.bits_consumed(), 8);
        assert_eq!(br.peek_bits_padded(8), 0xA5);
        assert!(br.read_bit().unwrap());
        assert!(!br.read_bit().unwrap());
        assert_eq!(br.read_bits(6).unwrap(), 0xA5 >> 2);
        assert_eq!(br.read_bits(8).unwrap(), 0x03);
        assert_eq!(br.bits_left(), 0);
        assert!(br.read_bit().is_err());
    }
}
