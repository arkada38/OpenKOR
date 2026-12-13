//! Reentrant, panic-free RFC 1952 gzip compression and bounded decompression
//! backed by pure-Rust `flate2` (`miniz_oxide`, zero C/zlib dependency).

use std::fmt;
use std::io::{Read, Write};

use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;

/// Default decompression safety ceiling (64 MiB) guarding against zip-bombs
/// or corrupted network streams.
pub const DEFAULT_MAX_DECOMPRESS_BYTES: usize = 64 * 1024 * 1024;

/// Typed errors returned by [`compress`] and [`decompress`].
#[derive(Debug)]
pub enum GzipError {
    InvalidHeader,
    OutputLimitExceeded { limit: usize },
    Io(std::io::Error),
}

impl fmt::Display for GzipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHeader => write!(f, "input is not a valid RFC 1952 gzip stream"),
            Self::OutputLimitExceeded { limit } => {
                write!(f, "gzip output exceeded safety limit of {limit} bytes")
            }
            Self::Io(err) => write!(f, "gzip I/O error: {err}"),
        }
    }
}

impl std::error::Error for GzipError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::InvalidHeader | Self::OutputLimitExceeded { .. } => None,
        }
    }
}

impl From<std::io::Error> for GzipError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

/// Compresses `input` into a standard RFC 1952 gzip stream (DEFLATE level 6).
pub fn compress(input: &[u8]) -> Result<Vec<u8>, GzipError> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(input)?;
    Ok(encoder.finish()?)
}

/// Decompresses an RFC 1952 gzip stream with a hard `max_output_len` ceiling.
pub fn decompress(input: &[u8], max_output_len: usize) -> Result<Vec<u8>, GzipError> {
    if input.len() < 10 || input[0] != 0x1F || input[1] != 0x8B {
        return Err(GzipError::InvalidHeader);
    }
    let decoder = GzDecoder::new(input);
    let mut limited = decoder.take((max_output_len as u64).saturating_add(1));
    let mut out = Vec::new();
    limited.read_to_end(&mut out)?;
    if out.len() > max_output_len {
        return Err(GzipError::OutputLimitExceeded {
            limit: max_output_len,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gzip_round_trip_empty_small_and_large() {
        for payload in [
            Vec::new(),
            b"CPSD network packet payload".to_vec(),
            (0..65_536).map(|i| ((i * 31 + 7) % 251) as u8).collect(),
        ] {
            let packed = compress(&payload).unwrap();
            assert!(packed.len() >= 18);
            assert_eq!(&packed[..2], &[0x1F, 0x8B]);
            let unpacked = decompress(&packed, DEFAULT_MAX_DECOMPRESS_BYTES).unwrap();
            assert_eq!(unpacked, payload);
        }
    }

    #[test]
    fn gzip_rejects_corrupt_truncated_and_oversized_streams() {
        assert!(matches!(
            decompress(b"NOT_GZIP_DATA", 1024),
            Err(GzipError::InvalidHeader)
        ));

        let packed = compress(&vec![b'A'; 4096]).unwrap();
        assert!(decompress(&packed[..packed.len() - 4], 8192).is_err());

        // Output limit enforced cleanly without OOM.
        assert!(matches!(
            decompress(&packed, 512),
            Err(GzipError::OutputLimitExceeded { limit: 512 })
        ));
    }
}
