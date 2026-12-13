//! Retail and King Enhanced `InetMessage` packet framing.
//!
//! Wire format (little-endian):
//! - Header (8 bytes): `[total_size: u32][block_count: u32]`
//! - Blocks:
//!   - `0x07` (`Pose`, 30 bytes): `[0x07][id: i32][sub_type: i8][pose: 6 * f32]`
//!   - `0x2A` (`IntFloat`, 9 bytes): `[0x2A][id: i32][value: f32]`
//!   - `0x2D` (`IntPair`, 9 bytes): `[0x2D][id: i32][value: i32]`
//!   - `0x78` (`Data`, 9 + len bytes): `[0x78][id: i32][len: u32][payload]`

use std::fmt;

pub const HEADER_SIZE: usize = 8;
pub const POSE_BLOCK_SIZE: usize = 30;
pub const SCALAR_BLOCK_SIZE: usize = 9;
pub const DATA_BLOCK_HEADER_SIZE: usize = 9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BlockTag {
    Pose = 0x07,
    IntFloat = 0x2A,
    IntPair = 0x2D,
    Data = 0x78,
}

impl BlockTag {
    pub fn from_byte(b: u8) -> Option<Self> {
        match b {
            0x07 => Some(Self::Pose),
            0x2A => Some(Self::IntFloat),
            0x2D => Some(Self::IntPair),
            0x78 => Some(Self::Data),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum InetBlock<'a> {
    Pose {
        id: i32,
        sub_type: i8,
        pose: [f32; 6],
    },
    IntFloat {
        id: i32,
        value: f32,
    },
    IntPair {
        id: i32,
        value: i32,
    },
    Data {
        id: i32,
        payload: &'a [u8],
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InetMessageError {
    TooShort { actual: usize },
    TotalSizeMismatch { header: u32, actual: usize },
    UnknownTag { offset: usize, tag: u8 },
    TruncatedBlock { offset: usize },
    BlockCountMismatch { header: u32, actual: u32 },
    SizeOverflow,
}

impl fmt::Display for InetMessageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort { actual } => write!(f, "InetMessage too short: {actual} bytes"),
            Self::TotalSizeMismatch { header, actual } => {
                write!(f, "InetMessage header size {header} != buffer len {actual}")
            }
            Self::UnknownTag { offset, tag } => {
                write!(
                    f,
                    "InetMessage unknown block tag 0x{tag:02X} at offset {offset}"
                )
            }
            Self::TruncatedBlock { offset } => {
                write!(f, "InetMessage truncated block at offset {offset}")
            }
            Self::BlockCountMismatch { header, actual } => {
                write!(
                    f,
                    "InetMessage header block count {header} != parsed {actual}"
                )
            }
            Self::SizeOverflow => write!(f, "InetMessage size exceeds u32::MAX"),
        }
    }
}

impl std::error::Error for InetMessageError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InetMessage {
    bytes: Vec<u8>,
    block_count: u32,
}

impl Default for InetMessage {
    fn default() -> Self {
        Self::new()
    }
}

impl InetMessage {
    pub fn new() -> Self {
        let mut bytes = Vec::with_capacity(64);
        bytes.extend_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        Self {
            bytes,
            block_count: 0,
        }
    }

    pub fn reset(&mut self) {
        self.bytes.clear();
        self.bytes
            .extend_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
        self.bytes.extend_from_slice(&0u32.to_le_bytes());
        self.block_count = 0;
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn block_count(&self) -> u32 {
        self.block_count
    }

    pub fn is_empty(&self) -> bool {
        self.block_count == 0
    }

    pub fn add_pose_block(&mut self, id: i32, pose: [f32; 6], sub_type: i8) -> u32 {
        self.bytes.push(BlockTag::Pose as u8);
        self.bytes.extend_from_slice(&id.to_le_bytes());
        self.bytes.push(sub_type as u8);
        for component in pose {
            self.bytes.extend_from_slice(&component.to_le_bytes());
        }
        self.finish_block()
    }

    pub fn add_int_float_block(&mut self, id: i32, value: f32) -> u32 {
        self.bytes.push(BlockTag::IntFloat as u8);
        self.bytes.extend_from_slice(&id.to_le_bytes());
        self.bytes.extend_from_slice(&value.to_le_bytes());
        self.finish_block()
    }

    pub fn add_int_pair_block(&mut self, id: i32, value: i32) -> u32 {
        self.bytes.push(BlockTag::IntPair as u8);
        self.bytes.extend_from_slice(&id.to_le_bytes());
        self.bytes.extend_from_slice(&value.to_le_bytes());
        self.finish_block()
    }

    pub fn add_data_block(&mut self, id: i32, payload: &[u8]) -> Result<u32, InetMessageError> {
        let payload_len =
            u32::try_from(payload.len()).map_err(|_| InetMessageError::SizeOverflow)?;
        let next_total = self
            .bytes
            .len()
            .checked_add(DATA_BLOCK_HEADER_SIZE)
            .and_then(|v| v.checked_add(payload.len()))
            .ok_or(InetMessageError::SizeOverflow)?;
        if u32::try_from(next_total).is_err() {
            return Err(InetMessageError::SizeOverflow);
        }
        self.bytes.push(BlockTag::Data as u8);
        self.bytes.extend_from_slice(&id.to_le_bytes());
        self.bytes.extend_from_slice(&payload_len.to_le_bytes());
        self.bytes.extend_from_slice(payload);
        Ok(self.finish_block())
    }

    fn finish_block(&mut self) -> u32 {
        self.block_count = self.block_count.wrapping_add(1);
        let total = self.bytes.len() as u32;
        self.bytes[0..4].copy_from_slice(&total.to_le_bytes());
        self.bytes[4..8].copy_from_slice(&self.block_count.to_le_bytes());
        self.block_count
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self, InetMessageError> {
        let block_count = validate_packet(raw)?;
        Ok(Self {
            bytes: raw.to_vec(),
            block_count,
        })
    }

    pub fn blocks(&self) -> InetBlockIter<'_> {
        InetBlockIter {
            bytes: &self.bytes,
            offset: HEADER_SIZE,
        }
    }

    pub fn find_data_block(&self, msg_id: i32) -> Option<&[u8]> {
        for block in self.blocks() {
            if let InetBlock::Data { id, payload } = block
                && id == msg_id
            {
                return Some(payload);
            }
        }
        None
    }
}

pub fn validate_packet(raw: &[u8]) -> Result<u32, InetMessageError> {
    if raw.len() < HEADER_SIZE {
        return Err(InetMessageError::TooShort { actual: raw.len() });
    }
    let header_size = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    if header_size as usize != raw.len() {
        return Err(InetMessageError::TotalSizeMismatch {
            header: header_size,
            actual: raw.len(),
        });
    }
    let header_blocks = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);

    let mut offset = HEADER_SIZE;
    let mut parsed_blocks = 0u32;
    while offset < raw.len() {
        let tag_byte = raw[offset];
        let tag = BlockTag::from_byte(tag_byte).ok_or(InetMessageError::UnknownTag {
            offset,
            tag: tag_byte,
        })?;
        let block_len = match tag {
            BlockTag::Pose => POSE_BLOCK_SIZE,
            BlockTag::IntFloat | BlockTag::IntPair => SCALAR_BLOCK_SIZE,
            BlockTag::Data => {
                let Some(len_end) = offset.checked_add(DATA_BLOCK_HEADER_SIZE) else {
                    return Err(InetMessageError::TruncatedBlock { offset });
                };
                if len_end > raw.len() {
                    return Err(InetMessageError::TruncatedBlock { offset });
                }
                let data_len = u32::from_le_bytes([
                    raw[offset + 5],
                    raw[offset + 6],
                    raw[offset + 7],
                    raw[offset + 8],
                ]) as usize;
                DATA_BLOCK_HEADER_SIZE
                    .checked_add(data_len)
                    .ok_or(InetMessageError::TruncatedBlock { offset })?
            }
        };
        let Some(next) = offset.checked_add(block_len) else {
            return Err(InetMessageError::TruncatedBlock { offset });
        };
        if next > raw.len() {
            return Err(InetMessageError::TruncatedBlock { offset });
        }
        offset = next;
        parsed_blocks = parsed_blocks
            .checked_add(1)
            .ok_or(InetMessageError::SizeOverflow)?;
    }

    if parsed_blocks != header_blocks {
        return Err(InetMessageError::BlockCountMismatch {
            header: header_blocks,
            actual: parsed_blocks,
        });
    }
    Ok(parsed_blocks)
}

pub struct InetBlockIter<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Iterator for InetBlockIter<'a> {
    type Item = InetBlock<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.offset >= self.bytes.len() {
            return None;
        }
        let start = self.offset;
        let tag = BlockTag::from_byte(self.bytes[start])?;
        let id = i32::from_le_bytes([
            self.bytes[start + 1],
            self.bytes[start + 2],
            self.bytes[start + 3],
            self.bytes[start + 4],
        ]);
        match tag {
            BlockTag::Pose => {
                let sub_type = self.bytes[start + 5] as i8;
                let mut pose = [0.0f32; 6];
                for (i, slot) in pose.iter_mut().enumerate() {
                    let p = start + 6 + i * 4;
                    *slot = f32::from_le_bytes([
                        self.bytes[p],
                        self.bytes[p + 1],
                        self.bytes[p + 2],
                        self.bytes[p + 3],
                    ]);
                }
                self.offset = start + POSE_BLOCK_SIZE;
                Some(InetBlock::Pose { id, sub_type, pose })
            }
            BlockTag::IntFloat => {
                let value = f32::from_le_bytes([
                    self.bytes[start + 5],
                    self.bytes[start + 6],
                    self.bytes[start + 7],
                    self.bytes[start + 8],
                ]);
                self.offset = start + SCALAR_BLOCK_SIZE;
                Some(InetBlock::IntFloat { id, value })
            }
            BlockTag::IntPair => {
                let value = i32::from_le_bytes([
                    self.bytes[start + 5],
                    self.bytes[start + 6],
                    self.bytes[start + 7],
                    self.bytes[start + 8],
                ]);
                self.offset = start + SCALAR_BLOCK_SIZE;
                Some(InetBlock::IntPair { id, value })
            }
            BlockTag::Data => {
                let len = u32::from_le_bytes([
                    self.bytes[start + 5],
                    self.bytes[start + 6],
                    self.bytes[start + 7],
                    self.bytes[start + 8],
                ]) as usize;
                let payload_start = start + DATA_BLOCK_HEADER_SIZE;
                let payload_end = payload_start + len;
                self.offset = payload_end;
                Some(InetBlock::Data {
                    id,
                    payload: &self.bytes[payload_start..payload_end],
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_packet_roundtrip() {
        let msg = InetMessage::new();
        assert_eq!(msg.len(), 8);
        assert_eq!(msg.block_count(), 0);
        assert!(msg.is_empty());
        assert_eq!(msg.as_bytes(), &[8, 0, 0, 0, 0, 0, 0, 0]);
        let decoded = InetMessage::from_bytes(msg.as_bytes()).expect("empty valid");
        assert_eq!(decoded.blocks().count(), 0);
    }

    #[test]
    fn mixed_blocks_roundtrip_and_negative_subtype() {
        let mut msg = InetMessage::new();
        assert_eq!(
            msg.add_pose_block(1001, [1.5, -2.25, 3.0, 0.1, -0.2, 1.57], -3),
            1
        );
        assert_eq!(msg.add_int_float_block(1002, 42.5), 2);
        assert_eq!(msg.add_int_pair_block(1003, -77), 3);
        assert_eq!(msg.add_data_block(950, &[0xAA, 0xBB, 0xCC]).unwrap(), 4);

        let expected_len = 8 + 30 + 9 + 9 + (9 + 3);
        assert_eq!(msg.len(), expected_len);
        assert_eq!(msg.block_count(), 4);

        let decoded = InetMessage::from_bytes(msg.as_bytes()).expect("valid mixed");
        let blocks: Vec<_> = decoded.blocks().collect();
        assert_eq!(
            blocks,
            vec![
                InetBlock::Pose {
                    id: 1001,
                    sub_type: -3,
                    pose: [1.5, -2.25, 3.0, 0.1, -0.2, 1.57],
                },
                InetBlock::IntFloat {
                    id: 1002,
                    value: 42.5,
                },
                InetBlock::IntPair {
                    id: 1003,
                    value: -77,
                },
                InetBlock::Data {
                    id: 950,
                    payload: &[0xAA, 0xBB, 0xCC],
                },
            ]
        );
        assert_eq!(decoded.find_data_block(950), Some(&[0xAA, 0xBB, 0xCC][..]));
        assert_eq!(decoded.find_data_block(951), None);
    }

    #[test]
    fn rejects_malformed_packets_fail_closed() {
        assert_eq!(
            InetMessage::from_bytes(&[1, 2, 3]),
            Err(InetMessageError::TooShort { actual: 3 })
        );

        let mut bad_size = InetMessage::new().into_bytes();
        bad_size[0] = 99;
        assert_eq!(
            InetMessage::from_bytes(&bad_size),
            Err(InetMessageError::TotalSizeMismatch {
                header: 99,
                actual: 8,
            })
        );

        // Unknown tag at offset 8
        let mut bad_tag = vec![9, 0, 0, 0, 1, 0, 0, 0, 0xEE];
        assert_eq!(
            InetMessage::from_bytes(&bad_tag),
            Err(InetMessageError::UnknownTag {
                offset: 8,
                tag: 0xEE,
            })
        );
        bad_tag.clear();

        // Truncated Pose block
        let mut trunc_pose = vec![20, 0, 0, 0, 1, 0, 0, 0];
        trunc_pose.push(BlockTag::Pose as u8);
        trunc_pose.resize(20, 0);
        assert_eq!(
            InetMessage::from_bytes(&trunc_pose),
            Err(InetMessageError::TruncatedBlock { offset: 8 })
        );

        // Overflowing data block length (u32::MAX)
        let mut overflow_data = vec![17, 0, 0, 0, 1, 0, 0, 0, BlockTag::Data as u8];
        overflow_data.extend_from_slice(&950i32.to_le_bytes());
        overflow_data.extend_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            InetMessage::from_bytes(&overflow_data),
            Err(InetMessageError::TruncatedBlock { offset: 8 })
        );

        // Block count header mismatch
        let mut msg = InetMessage::new();
        msg.add_int_pair_block(1, 2);
        let mut raw = msg.into_bytes();
        raw[4] = 5;
        assert_eq!(
            InetMessage::from_bytes(&raw),
            Err(InetMessageError::BlockCountMismatch {
                header: 5,
                actual: 1,
            })
        );
    }
}
