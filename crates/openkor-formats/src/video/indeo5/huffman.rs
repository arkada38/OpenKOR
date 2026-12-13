//! Canonical LSB-first Huffman codebook builder and fast table decoder for Indeo 5.

use std::sync::OnceLock;

use crate::video::VideoError;

use super::bitstream::LsbBitReader;
use super::tables::{BLK_HUFF_DESCS, HuffDesc, MB_HUFF_DESCS};

pub(crate) const IVI_VLC_BITS: u32 = 13;
const VLC_TABLE_SIZE: usize = 1 << IVI_VLC_BITS;

/// Flat 8192-entry lookup table for up to 13-bit Indeo 5 canonical Huffman codes.
/// Each entry stores `(symbol, bit_len)` where `bit_len == 0` marks an invalid code.
#[derive(Clone)]
pub(crate) struct HuffTable {
    entries: Box<[(u8, u8); VLC_TABLE_SIZE]>,
}

impl HuffTable {
    /// Builds a lookup table from an Indeo 5 Huffman descriptor (`num_rows` + `xbits`).
    pub(crate) fn from_desc(desc: &HuffDesc) -> Result<Self, VideoError> {
        if desc.num_rows == 0 || (desc.num_rows as usize) > desc.xbits.len() {
            return Err(VideoError::DecodeError(
                "invalid Indeo 5 Huffman descriptor row count".to_owned(),
            ));
        }

        let mut entries: Box<[(u8, u8); VLC_TABLE_SIZE]> = vec![(0u8, 0u8); VLC_TABLE_SIZE]
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!("exact VLC table size"));

        let mut pos = 0usize;
        let num_rows = desc.num_rows as usize;
        for (i, &xbits_u8) in desc.xbits.iter().enumerate().take(num_rows) {
            let xbits = u32::from(xbits_u8);
            if xbits > IVI_VLC_BITS {
                return Err(VideoError::DecodeError(
                    "Indeo 5 Huffman xbits exceeds max code length".to_owned(),
                ));
            }
            let codes_per_row = 1usize << xbits;
            let not_last_row = u32::from(i + 1 != num_rows);
            let mut bit_len = (i as u32) + xbits + not_last_row;
            if bit_len > IVI_VLC_BITS {
                return Err(VideoError::DecodeError(format!(
                    "Indeo 5 Huffman code length {bit_len} exceeds {IVI_VLC_BITS}"
                )));
            }
            if bit_len == 0 {
                bit_len = 1;
            }
            let prefix = ((1u32 << i) - 1) << (xbits + not_last_row);
            for j in 0..codes_per_row {
                if pos >= 256 {
                    break;
                }
                let msb_code = prefix | (j as u32);
                let lsb_code = reverse_bits(msb_code, bit_len) as usize;
                let step = 1usize << bit_len;
                let sym = pos as u8;
                let len = bit_len as u8;
                let mut idx = lsb_code;
                while idx < VLC_TABLE_SIZE {
                    entries[idx] = (sym, len);
                    idx += step;
                }
                pos += 1;
            }
        }

        Ok(Self { entries })
    }

    /// Decodes the next Huffman symbol from `br`.
    #[inline]
    pub(crate) fn decode(&self, br: &mut LsbBitReader<'_>) -> Result<u8, VideoError> {
        let peek = br.peek_bits_padded(IVI_VLC_BITS) as usize;
        let (sym, len) = self.entries[peek];
        if len == 0 {
            return Err(VideoError::DecodeError(
                "invalid Indeo 5 Huffman codeword".to_owned(),
            ));
        }
        br.skip_bits(len as usize)?;
        Ok(sym)
    }
}

#[inline]
fn reverse_bits(code: u32, len: u32) -> u32 {
    code.reverse_bits() >> (32 - len)
}

/// Pre-built static macroblock and block Huffman tables (8 each).
pub(crate) struct StaticHuffTables {
    pub(crate) mb: [HuffTable; 8],
    pub(crate) blk: [HuffTable; 8],
}

static STATIC_TABLES: OnceLock<StaticHuffTables> = OnceLock::new();

pub(crate) fn static_huff_tables() -> &'static StaticHuffTables {
    STATIC_TABLES.get_or_init(|| {
        let mb = std::array::from_fn(|i| {
            HuffTable::from_desc(&MB_HUFF_DESCS[i])
                .expect("built-in Indeo 5 MB Huffman table must be valid")
        });
        let blk = std::array::from_fn(|i| {
            HuffTable::from_desc(&BLK_HUFF_DESCS[i])
                .expect("built-in Indeo 5 block Huffman table must be valid")
        });
        StaticHuffTables { mb, blk }
    })
}

/// Selected Huffman table (either static index `0..=7` or per-band/per-picture custom table).
#[derive(Clone)]
pub(crate) struct HuffSlot {
    pub(crate) tab_sel: u8,
    pub(crate) cust_desc: Option<HuffDesc>,
    pub(crate) cust_tab: Option<HuffTable>,
}

impl Default for HuffSlot {
    fn default() -> Self {
        Self {
            tab_sel: 7,
            cust_desc: None,
            cust_tab: None,
        }
    }
}

impl HuffSlot {
    /// Decodes a Huffman table selector (or inline custom descriptor when `tab_sel == 7`).
    pub(crate) fn decode_desc(
        &mut self,
        br: &mut LsbBitReader<'_>,
        desc_coded: bool,
    ) -> Result<(), VideoError> {
        if !desc_coded {
            self.tab_sel = 7;
            self.cust_tab = None;
            return Ok(());
        }
        let sel = br.read_bits(3)? as u8;
        self.tab_sel = sel;
        if sel == 7 {
            let num_rows = br.read_bits(4)? as u8;
            if num_rows == 0 {
                return Err(VideoError::DecodeError(
                    "empty custom Indeo 5 Huffman table".to_owned(),
                ));
            }
            let mut xbits = [0u8; 16];
            for slot in xbits.iter_mut().take(num_rows as usize) {
                *slot = br.read_bits(4)? as u8;
            }
            let new_desc = HuffDesc { num_rows, xbits };
            if self.cust_desc.as_ref() != Some(&new_desc) || self.cust_tab.is_none() {
                let built = HuffTable::from_desc(&new_desc)?;
                self.cust_desc = Some(new_desc);
                self.cust_tab = Some(built);
            }
        } else {
            self.cust_tab = None;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn table(&self, is_blk: bool) -> &HuffTable {
        if self.tab_sel == 7
            && let Some(ref cust) = self.cust_tab
        {
            return cust;
        }
        let statics = static_huff_tables();
        let idx = (self.tab_sel as usize).min(7);
        if is_blk {
            &statics.blk[idx]
        } else {
            &statics.mb[idx]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_all_static_huffman_tables_and_rejects_invalid_descriptors() {
        let statics = static_huff_tables();
        // Verify symbol 0 of MB table 0 (row 0, xbits=0 -> 1-bit code 0).
        let data = [0x00u8; 4];
        let mut br = LsbBitReader::new(&data);
        assert_eq!(statics.mb[0].decode(&mut br).unwrap(), 0);
        assert_eq!(br.bits_consumed(), 1);

        // Reject empty descriptor and >13-bit code length.
        assert!(
            HuffTable::from_desc(&HuffDesc {
                num_rows: 0,
                xbits: [0; 16]
            })
            .is_err()
        );
        assert!(
            HuffTable::from_desc(&HuffDesc {
                num_rows: 10,
                xbits: [8; 16],
            })
            .is_err()
        );
    }
}
