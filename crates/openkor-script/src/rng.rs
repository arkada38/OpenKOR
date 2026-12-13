//! Knuth subtractive RNG (re-exported from `openkor-road`) and retail `"SDTE"` `.sch` stream cipher.
//!
//! Matches `SubtractiveRng_Init`, `FilePort_ReadHeader`, `CipherReader_Peek`,
//! `NatvalInit_49e760`, `EvaInit_4ad180`, and `ValInit_4b53e0`.

pub use openkor_road::rng::{DEFAULT_SEED, STATE_LEN, SubtractiveRng};

/// Seed used after stripping the 4-byte `"SDTE"` header from encrypted `.sch` files.
pub const SDTE_SEED: u32 = 0x5cb0;

/// 4-byte magic tag marking encrypted retail `.sch` script files.
pub const SDTE_MAGIC: [u8; 4] = *b"SDTE";

/// Returns `true` if `data` starts with the 4-byte `"SDTE"` cipher magic header.
#[must_use]
pub fn is_sdte_header(data: &[u8]) -> bool {
    data.len() >= SDTE_MAGIC.len() && data[..4] == SDTE_MAGIC
}

/// Deciphers `data` if it starts with `"SDTE"`, returning `(payload, was_ciphered)`.
///
/// Streams shorter than 4 bytes or without `"SDTE"` are returned unchanged with `false`.
/// A 4-byte `"SDTE"`-only stream returns `(Vec::new(), true)`.
#[must_use]
pub fn decrypt_sdte_slice(data: &[u8]) -> (Vec<u8>, bool) {
    if !is_sdte_header(data) {
        return (data.to_vec(), false);
    }
    let mut out = data[4..].to_vec();
    let mut rng = SubtractiveRng::new(SDTE_SEED);
    rng.xor_bytes(&mut out);
    (out, true)
}

/// Enciphers `plain` with the retail `"SDTE"` header and `SDTE_SEED` stream cipher.
#[must_use]
pub fn encrypt_sdte_slice(plain: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(SDTE_MAGIC.len() + plain.len());
    out.extend_from_slice(&SDTE_MAGIC);
    out.extend_from_slice(plain);
    let mut rng = SubtractiveRng::new(SDTE_SEED);
    rng.xor_bytes(&mut out[4..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_and_sdte_seed_init_are_deterministic_and_distinct() {
        let def_rng = SubtractiveRng::default();
        let sdte_rng = SubtractiveRng::new(SDTE_SEED);
        assert_eq!(def_rng.index1(), 0);
        assert_eq!(def_rng.index2(), 31);
        assert_eq!(sdte_rng.index1(), 0);
        assert_eq!(sdte_rng.index2(), 31);
        assert_ne!(def_rng.table(), sdte_rng.table());
        // Verify first step wraps cleanly and updates index1/index2.
        let mut r = sdte_rng;
        let expected = sdte_rng.table()[1].wrapping_sub(sdte_rng.table()[32]);
        assert_eq!(r.next_u32(), expected);
        assert_eq!(r.index1(), 1);
        assert_eq!(r.index2(), 32);
    }

    #[test]
    fn sdte_header_and_edge_lengths() {
        assert!(!is_sdte_header(b""));
        assert!(!is_sdte_header(b"SDT"));
        assert!(!is_sdte_header(b"sdte"));
        assert!(is_sdte_header(b"SDTE"));
        assert!(is_sdte_header(b"SDTEabc"));

        assert_eq!(decrypt_sdte_slice(b""), (Vec::new(), false));
        assert_eq!(decrypt_sdte_slice(b"SDT"), (b"SDT".to_vec(), false));
        assert_eq!(decrypt_sdte_slice(b"SDTE"), (Vec::new(), true));
        assert_eq!(
            decrypt_sdte_slice(b"(define x 1)"),
            (b"(define x 1)".to_vec(), false)
        );
    }

    #[test]
    fn sdte_roundtrip_and_multi_chunk_streaming_parity() {
        let plain = b"(define message \"\xcf\xf0\xe8\xe2\xe5\xf2\")\n; comment\n(list 1 2 3)\n";
        let cipher = encrypt_sdte_slice(plain);
        assert!(is_sdte_header(&cipher));
        assert_ne!(&cipher[4..], plain);

        let (dec, was_ciphered) = decrypt_sdte_slice(&cipher);
        assert!(was_ciphered);
        assert_eq!(dec, plain);

        // Multi-chunk streaming decryption across arbitrary chunk boundaries must match single-shot.
        let mut stream_rng = SubtractiveRng::new(SDTE_SEED);
        let mut streamed = cipher[4..].to_vec();
        let mut offset = 0usize;
        for &chunk_len in &[1usize, 3, 7, 13, 100] {
            if offset >= streamed.len() {
                break;
            }
            let end = (offset + chunk_len).min(streamed.len());
            stream_rng.xor_bytes(&mut streamed[offset..end]);
            offset = end;
        }
        assert_eq!(streamed, plain);
    }

    #[test]
    fn raw_parts_out_of_range_indices_wrap_defensively() {
        let mut rng = SubtractiveRng::from_raw_parts([7u32; STATE_LEN], u32::MAX, 1000);
        let mut buf = [0xAAu8; 4];
        rng.xor_bytes(&mut buf);
        assert!(rng.index1() < STATE_LEN as u32);
        assert!(rng.index2() < STATE_LEN as u32);
    }
}
