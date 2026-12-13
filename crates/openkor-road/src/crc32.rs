//! MSB-first non-reflected CRC32 (polynomial `0x04C11DB7`) used by the AI road loader.

use std::io::{self, ErrorKind, Read};

/// Generator polynomial (MSB-first, non-reflected).
pub const CRC32_POLY: u32 = 0x04C1_1DB7;

const fn build_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = (i as u32) << 24;
        let mut k = 0;
        while k < 8 {
            if (c & 0x8000_0000) != 0 {
                c = c.wrapping_shl(1) ^ CRC32_POLY;
            } else {
                c <<= 1;
            }
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

/// Precomputed 256-entry MSB-first CRC32 lookup table.
pub const CRC32_TABLE: [u32; 256] = build_crc32_table();

/// Returns a copy of the 256-entry MSB-first CRC32 lookup table.
#[inline]
pub const fn crc32_table() -> [u32; 256] {
    CRC32_TABLE
}

/// Updates running `crc` with all bytes in `data`.
#[inline]
pub fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    for &byte in data {
        let idx = ((crc >> 24) as u8 ^ byte) as usize;
        crc = (crc << 8) ^ CRC32_TABLE[idx];
    }
    crc
}

/// Finalizes a running CRC32 value by bitwise inversion (matching `Crc_File`).
#[inline]
pub const fn crc32_finalize(crc: u32) -> u32 {
    !crc
}

/// Reads all bytes from `reader` in 16 KiB chunks, accumulating total byte count into
/// `*size` and updating `*crc`, then finalizes `*crc = !*crc` on EOF.
///
/// Retries `ErrorKind::Interrupted` reads automatically. On a 0-byte stream, `*size` is
/// unchanged and `*crc` is inverted (`!*crc`), matching retail `Crc_File`.
pub fn crc32_reader<R: Read>(crc: &mut u32, size: &mut u32, reader: &mut R) -> io::Result<()> {
    let mut buf = [0u8; 16384];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => {
                *crc = crc32_finalize(*crc);
                return Ok(());
            }
            Ok(n) => {
                *size = size.wrapping_add(n as u32);
                *crc = crc32_update(*crc, &buf[..n]);
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn table_entries_match_polynomial() {
        let tbl = crc32_table();
        assert_eq!(tbl[0], 0);
        assert_eq!(tbl[1], CRC32_POLY);
        assert_eq!(tbl[2], CRC32_POLY << 1);
        assert_eq!(tbl[0x80], 0x690C_E0EE);
    }

    #[test]
    fn update_is_chunk_invariant() {
        let payload = b"123456789abcdefghijklmnopqrstuvwxyz";
        let whole = crc32_update(0xFFFF_FFFF, payload);
        let mut split = 0xFFFF_FFFFu32;
        split = crc32_update(split, &payload[..7]);
        split = crc32_update(split, &[]);
        split = crc32_update(split, &payload[7..19]);
        split = crc32_update(split, &payload[19..]);
        assert_eq!(whole, split);
        // Standard MPEG-2 / BZIP2 check vector for "123456789" (MSB-first 0x04C11DB7, init 0xFFFFFFFF, xorout 0xFFFFFFFF):
        let check = crc32_finalize(crc32_update(0xFFFF_FFFF, b"123456789"));
        assert_eq!(check, 0xFC89_1918);
    }

    #[test]
    fn reader_handles_empty_multichunk_and_interrupted() {
        let mut crc = 0xFFFF_FFFFu32;
        let mut size = 42u32;
        crc32_reader(&mut crc, &mut size, &mut Cursor::new(&[] as &[u8])).unwrap();
        assert_eq!(size, 42);
        assert_eq!(crc, 0x0000_0000);

        // Multi-chunk > 16384 bytes with simulated EINTR.
        struct InterruptingReader {
            data: Vec<u8>,
            pos: usize,
            interrupted: bool,
        }
        impl Read for InterruptingReader {
            fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
                if !self.interrupted {
                    self.interrupted = true;
                    return Err(io::Error::new(ErrorKind::Interrupted, "retry"));
                }
                if self.pos >= self.data.len() {
                    return Ok(0);
                }
                let take = (self.data.len() - self.pos).min(out.len()).min(5000);
                out[..take].copy_from_slice(&self.data[self.pos..self.pos + take]);
                self.pos += take;
                Ok(take)
            }
        }

        let data: Vec<u8> = (0..40000).map(|i| (i * 37 + 13) as u8).collect();
        let mut reader = InterruptingReader {
            data: data.clone(),
            pos: 0,
            interrupted: false,
        };
        let mut crc2 = 0xFFFF_FFFFu32;
        let mut size2 = 0u32;
        crc32_reader(&mut crc2, &mut size2, &mut reader).unwrap();
        assert_eq!(size2, 40000);
        assert_eq!(crc2, crc32_finalize(crc32_update(0xFFFF_FFFF, &data)));
    }
}
