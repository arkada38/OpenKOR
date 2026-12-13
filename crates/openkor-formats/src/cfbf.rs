//! Pure-Rust MS-CFB v3 (OLE2 Compound File Binary Format) reader and writer
//! for Hard Truck 2 `.pl1` player profiles, saved games, and thumbnail storages.
//!
//! Supports reading MS-CFB v3 (512-byte sectors) and v4 (4096-byte sectors),
//! writes retail-compatible MS-CFB v3 images (FAT, DIFAT >109 sectors, 64-byte
//! MiniFAT/MiniStream <4096 bytes, balanced MS-CFB §2.6.4 Red-Black directory
//! trees), preserves dual-locale CP1251/CP1252-widened UTF-16LE names, and
//! routes all file I/O through [`openkor_vfs::Vfs`].

use std::cmp::Ordering;
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

use openkor_vfs::{Vfs, VfsError};

use crate::cp1251;

const SECTOR_SHIFT_V3: u16 = 9;
const SECTOR_SIZE_V3: usize = 1 << SECTOR_SHIFT_V3; // 512
const MINI_SHIFT: u16 = 6;
const MINI_SIZE: usize = 1 << MINI_SHIFT; // 64
const MINI_CUTOFF: u32 = 4096;
const DIR_ENTRY_SIZE: usize = 128;
const MAX_REG_SECT: u32 = 0xFFFF_FFFA;
const DIF_SECT: u32 = 0xFFFF_FFFC;
const FAT_SECT: u32 = 0xFFFF_FFFD;
const END_OF_CHAIN: u32 = 0xFFFF_FFFE;
const FREE_SECT: u32 = 0xFFFF_FFFF;
const NO_STREAM: i32 = -1;
const MAX_NAME_UTF16_UNITS: usize = 31;

const CFB_MAGIC: [u8; 8] = [0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1];

/// Typed errors returned by MS-CFB operations.
#[derive(Debug)]
pub enum CfbfError {
    InvalidFormat(&'static str),
    InvalidName,
    NotFound,
    ReadOnly,
    Tombstoned,
    SizeLimitExceeded,
    Vfs(VfsError),
}

impl fmt::Display for CfbfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidFormat(msg) => write!(f, "invalid MS-CFB image: {msg}"),
            Self::InvalidName => write!(f, "invalid MS-CFB entry name"),
            Self::NotFound => write!(f, "MS-CFB entry not found"),
            Self::ReadOnly => write!(f, "MS-CFB handle is read-only"),
            Self::Tombstoned => write!(f, "MS-CFB entry was deleted"),
            Self::SizeLimitExceeded => write!(f, "MS-CFB v3 stream size limit exceeded"),
            Self::Vfs(err) => write!(f, "MS-CFB VFS error: {err}"),
        }
    }
}

impl std::error::Error for CfbfError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Vfs(err) => Some(err),
            _ => None,
        }
    }
}

impl From<VfsError> for CfbfError {
    fn from(err: VfsError) -> Self {
        Self::Vfs(err)
    }
}

/// Access mode matching `HT2_STG_READ`, `HT2_STG_WRITE`, and `HT2_STG_READWRITE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenMode {
    Read,
    Write,
    ReadWrite,
}

impl OpenMode {
    #[must_use]
    pub const fn from_raw(mode: u32) -> Self {
        match mode {
            0 => Self::Read,
            1 => Self::Write,
            _ => Self::ReadWrite,
        }
    }

    #[must_use]
    pub const fn is_writable(self) -> bool {
        !matches!(self, Self::Read)
    }
}

/// Snapshot entry returned when enumerating a storage's direct children.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CfbfDirEntry {
    pub name_cp1251: Vec<u8>,
    pub name_utf8: String,
    pub is_storage: bool,
    pub size: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NodeId(usize);

#[derive(Debug)]
struct CfbfNode {
    is_storage: bool,
    name_u16: Vec<u16>,
    name_cp1251: Vec<u8>,
    data: Vec<u8>,
    children: Vec<NodeId>,
}

struct CfbfDocInner {
    path: Option<String>,
    vfs: Option<Arc<dyn Vfs>>,
    writable: bool,
    dirty: bool,
    cp1252_widened: bool,
    nodes: Vec<Option<CfbfNode>>,
}

struct CfbfDocOwner {
    inner: Mutex<CfbfDocInner>,
}

/// Refcounted handle to a compound file root or nested sub-storage.
pub struct CfbfStorage {
    doc: Arc<CfbfDocOwner>,
    node: NodeId,
    writable: bool,
}

/// Refcounted handle to a stream inside a compound file.
pub struct CfbfStream {
    doc: Arc<CfbfDocOwner>,
    node: NodeId,
    cursor: usize,
    writable: bool,
}

#[inline]
fn rd_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn rd_i32(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn rd_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

#[inline]
fn wr_u16(b: &mut [u8], off: usize, v: u16) {
    b[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn wr_u32(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn wr_i32(b: &mut [u8], off: usize, v: i32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn wr_u64(b: &mut [u8], off: usize, v: u64) {
    b[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

/// MS-CFB §2.6.4 case folding: ASCII, Russian Cyrillic, and Latin-1 (for
/// English-Windows CP1252-widened save compatibility with Windows `ole32.dll`).
#[inline]
const fn cfbf_upper_utf16(u: u16) -> u16 {
    if (u >= b'a' as u16 && u <= b'z' as u16)
        || (u >= 0x0430 && u <= 0x044F)
        || (u >= 0x00E0 && u <= 0x00FE && u != 0x00F7)
    {
        u - 0x20
    } else if u == 0x0451 {
        0x0401
    } else {
        u
    }
}

/// MS-CFB §2.6.4 comparator: shorter name sorts first; equal lengths compare
/// uppercase UTF-16 code units.
fn cfbf_compare_name(a: &[u16], b: &[u16]) -> Ordering {
    match a.len().cmp(&b.len()) {
        Ordering::Equal => {
            for (&ua, &ub) in a.iter().zip(b.iter()) {
                let cmp = cfbf_upper_utf16(ua).cmp(&cfbf_upper_utf16(ub));
                if cmp != Ordering::Equal {
                    return cmp;
                }
            }
            Ordering::Equal
        }
        ord => ord,
    }
}

/// Converts UTF-16LE directory name units to CP1251 bytes, stopping at the
/// first embedded NUL so corrupt entries never leak interior NULs to C callers.
fn u16_to_cp1251_nul_stopped(units: &[u16]) -> Vec<u8> {
    let end = units.iter().position(|&u| u == 0).unwrap_or(units.len());
    cp1251::utf16_to_cp1251(&units[..end])
}

fn doc_uses_cp1252_widened(nodes: &[Option<CfbfNode>]) -> bool {
    nodes.iter().flatten().any(|n| {
        n.name_u16
            .iter()
            .copied()
            .any(cp1251::is_cp1252_widened_marker)
    })
}

fn validate_cp1251_name(
    name: &[u8],
    use_cp1252_widened: bool,
) -> Result<(Vec<u16>, Vec<u8>), CfbfError> {
    if name.is_empty() || name.len() > MAX_NAME_UTF16_UNITS || name.contains(&0) {
        return Err(CfbfError::InvalidName);
    }
    let name_u16 = if use_cp1252_widened {
        cp1251::cp1251_to_cp1252_utf16(name)
    } else {
        cp1251::cp1251_to_utf16(name)
    };
    Ok((name_u16, name.to_vec()))
}

fn root_entry_node() -> CfbfNode {
    let name_u16: Vec<u16> = "Root Entry".encode_utf16().collect();
    CfbfNode {
        is_storage: true,
        name_u16,
        name_cp1251: b"Root Entry".to_vec(),
        data: Vec::new(),
        children: Vec::new(),
    }
}

fn find_child_locked(
    nodes: &[Option<CfbfNode>],
    parent: NodeId,
    name_cp1251: &[u8],
) -> Option<NodeId> {
    if name_cp1251.is_empty() {
        return None;
    }
    let pnode = nodes.get(parent.0)?.as_ref()?;
    if !pnode.is_storage {
        return None;
    }
    for &cid in &pnode.children {
        if let Some(Some(child)) = nodes.get(cid.0)
            && cp1251::cp1251_eq_nocase(&child.name_cp1251, name_cp1251)
        {
            return Some(cid);
        }
    }
    None
}

fn tombstone_subtree(nodes: &mut [Option<CfbfNode>], root_id: NodeId) {
    let mut stack = vec![root_id];
    while let Some(id) = stack.pop() {
        if let Some(slot) = nodes.get_mut(id.0)
            && let Some(mut node) = slot.take()
        {
            stack.append(&mut node.children);
        }
    }
}

fn remove_child_locked(nodes: &mut [Option<CfbfNode>], parent: NodeId, name_cp1251: &[u8]) -> bool {
    if name_cp1251.is_empty() {
        return false;
    }
    let found_pos = {
        let Some(Some(pnode)) = nodes.get(parent.0) else {
            return false;
        };
        if !pnode.is_storage {
            return false;
        }
        pnode.children.iter().position(|&cid| {
            nodes
                .get(cid.0)
                .and_then(|s| s.as_ref())
                .is_some_and(|c| cp1251::cp1251_eq_nocase(&c.name_cp1251, name_cp1251))
        })
    };
    let Some(pos) = found_pos else {
        return false;
    };
    let removed_id = {
        let Some(Some(pnode)) = nodes.get_mut(parent.0) else {
            return false;
        };
        pnode.children.remove(pos)
    };
    tombstone_subtree(nodes, removed_id);
    true
}

// ---------------------------------------------------------------------------
// Parsing (MS-CFB v3 / v4)

struct RawDirEntry {
    name_u16: Vec<u16>,
    entry_type: u8,
    left: i32,
    right: i32,
    child: i32,
    start_sector: u32,
    stream_size: u64,
}

struct VisitedScratch {
    marks: Vec<u32>,
    epoch: u32,
}

impl VisitedScratch {
    fn new(len: usize) -> Self {
        Self {
            marks: vec![0; len],
            epoch: 0,
        }
    }

    fn next_run(&mut self) -> u32 {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.marks.fill(0);
            self.epoch = 1;
        }
        self.epoch
    }
}

fn read_sector_chain(
    file_buf: &[u8],
    sector_size: usize,
    fat: &[u32],
    start_sect: u32,
    exact_bytes: Option<usize>,
    scratch: &mut VisitedScratch,
) -> Result<Vec<u8>, CfbfError> {
    if start_sect == END_OF_CHAIN || start_sect == FREE_SECT {
        return match exact_bytes {
            None | Some(0) => Ok(Vec::new()),
            Some(_) => Err(CfbfError::InvalidFormat(
                "empty sector chain for non-empty stream",
            )),
        };
    }
    if exact_bytes == Some(0) {
        return Ok(Vec::new());
    }
    if let Some(exact) = exact_bytes
        && exact > file_buf.len()
    {
        return Err(CfbfError::InvalidFormat("stream size exceeds file length"));
    }

    let num_sectors_on_disk = if file_buf.len() >= sector_size {
        (file_buf.len() - sector_size) / sector_size
    } else {
        0
    };
    let max_steps = scratch.marks.len().saturating_add(1);
    let epoch = scratch.next_run();
    let mut out = Vec::with_capacity(exact_bytes.unwrap_or(0));

    let mut cur = start_sect;
    let mut steps = 0usize;
    while cur != END_OF_CHAIN {
        let cur_idx = cur as usize;
        if cur > MAX_REG_SECT
            || cur_idx >= fat.len()
            || cur_idx >= num_sectors_on_disk
            || cur_idx >= scratch.marks.len()
        {
            return Err(CfbfError::InvalidFormat("sector index out of bounds"));
        }
        steps = steps.saturating_add(1);
        if scratch.marks[cur_idx] == epoch || steps > max_steps {
            return Err(CfbfError::InvalidFormat("cyclic FAT chain"));
        }
        scratch.marks[cur_idx] = epoch;

        let off = cur_idx
            .checked_add(1)
            .and_then(|s| s.checked_mul(sector_size))
            .ok_or(CfbfError::InvalidFormat("sector offset overflow"))?;
        let end = off
            .checked_add(sector_size)
            .ok_or(CfbfError::InvalidFormat("sector end overflow"))?;
        if end > file_buf.len() {
            return Err(CfbfError::InvalidFormat("sector extends past EOF"));
        }

        let to_copy = match exact_bytes {
            Some(exact) => {
                if out.len() >= exact {
                    break;
                }
                sector_size.min(exact - out.len())
            }
            None => sector_size,
        };
        out.extend_from_slice(&file_buf[off..off + to_copy]);
        if let Some(exact) = exact_bytes
            && out.len() >= exact
        {
            break;
        }
        cur = fat[cur_idx];
    }

    if let Some(exact) = exact_bytes
        && out.len() != exact
    {
        return Err(CfbfError::InvalidFormat("truncated FAT sector chain"));
    }
    Ok(out)
}

fn read_mini_stream_chain(
    mini_stream: &[u8],
    mini_size: usize,
    mini_fat: &[u32],
    start_mini: u32,
    exact_bytes: usize,
    scratch: &mut VisitedScratch,
) -> Result<Vec<u8>, CfbfError> {
    if exact_bytes == 0 {
        return Ok(Vec::new());
    }
    if start_mini == END_OF_CHAIN || start_mini == FREE_SECT {
        return Err(CfbfError::InvalidFormat(
            "empty MiniFAT chain for non-empty stream",
        ));
    }

    let total_mini_sectors = mini_stream.len() / mini_size;
    let epoch = scratch.next_run();
    let mut out = Vec::with_capacity(exact_bytes);

    let mut cur = start_mini;
    while cur != END_OF_CHAIN && out.len() < exact_bytes {
        let cur_idx = cur as usize;
        if cur > MAX_REG_SECT
            || cur_idx >= mini_fat.len()
            || cur_idx >= total_mini_sectors
            || cur_idx >= scratch.marks.len()
        {
            return Err(CfbfError::InvalidFormat("MiniFAT sector out of bounds"));
        }
        if scratch.marks[cur_idx] == epoch {
            return Err(CfbfError::InvalidFormat("cyclic MiniFAT chain"));
        }
        scratch.marks[cur_idx] = epoch;

        let off = cur_idx
            .checked_mul(mini_size)
            .ok_or(CfbfError::InvalidFormat("MiniStream offset overflow"))?;
        let rem = exact_bytes - out.len();
        let to_copy = rem.min(mini_size);
        let end = off
            .checked_add(to_copy)
            .ok_or(CfbfError::InvalidFormat("MiniStream end overflow"))?;
        if end > mini_stream.len() {
            return Err(CfbfError::InvalidFormat("MiniStream slice out of bounds"));
        }
        out.extend_from_slice(&mini_stream[off..end]);
        cur = mini_fat[cur_idx];
    }

    if out.len() != exact_bytes {
        return Err(CfbfError::InvalidFormat("truncated MiniFAT chain"));
    }
    Ok(out)
}

fn parse_cfbf_nodes(file_buf: &[u8]) -> Result<Vec<Option<CfbfNode>>, CfbfError> {
    if file_buf.len() < 512 {
        return Err(CfbfError::InvalidFormat(
            "file smaller than 512-byte header",
        ));
    }
    if file_buf[0..8] != CFB_MAGIC {
        return Err(CfbfError::InvalidFormat("invalid MS-CFB signature"));
    }

    let major_ver = rd_u16(file_buf, 0x1A);
    let byte_order = rd_u16(file_buf, 0x1C);
    let sec_shift = rd_u16(file_buf, 0x1E);
    let mini_shift = rd_u16(file_buf, 0x20);
    if byte_order != 0xFFFE {
        return Err(CfbfError::InvalidFormat("unsupported byte order"));
    }
    if !((major_ver == 3 && sec_shift == 9) || (major_ver == 4 && sec_shift == 12))
        || mini_shift != 6
    {
        return Err(CfbfError::InvalidFormat(
            "unsupported MS-CFB version or shifts",
        ));
    }

    let sector_size = 1usize << sec_shift;
    let mini_size = 1usize << mini_shift;
    if file_buf.len() < sector_size {
        return Err(CfbfError::InvalidFormat("file smaller than header sector"));
    }

    let num_fat_sectors = rd_u32(file_buf, 0x2C) as usize;
    let first_dir_sector = rd_u32(file_buf, 0x30);
    let mini_cutoff = rd_u32(file_buf, 0x38) as usize;
    let first_minifat_sector = rd_u32(file_buf, 0x3C);
    let num_minifat_sectors = rd_u32(file_buf, 0x40) as usize;
    let first_difat_sector = rd_u32(file_buf, 0x44);
    let num_difat_sectors = rd_u32(file_buf, 0x48) as usize;

    let total_disk_sectors = (file_buf.len() - sector_size) / sector_size;
    if num_fat_sectors == 0 || num_fat_sectors > total_disk_sectors {
        return Err(CfbfError::InvalidFormat("invalid FAT sector count"));
    }
    if num_difat_sectors > total_disk_sectors || num_minifat_sectors > total_disk_sectors {
        return Err(CfbfError::InvalidFormat(
            "invalid DIFAT or MiniFAT sector count",
        ));
    }

    // 1. Reconstruct full DIFAT list (109 header entries + DIFAT continuation sectors)
    let mut fat_sector_ids = Vec::with_capacity(num_fat_sectors);
    for i in 0..109usize {
        if fat_sector_ids.len() >= num_fat_sectors {
            break;
        }
        let sid = rd_u32(file_buf, 0x4C + i * 4);
        if sid == FREE_SECT || sid == END_OF_CHAIN {
            break;
        }
        fat_sector_ids.push(sid);
    }

    let mut cur_difat = first_difat_sector;
    let mut difat_seen = 0usize;
    let mut difat_visited = if fat_sector_ids.len() < num_fat_sectors
        && cur_difat != END_OF_CHAIN
        && cur_difat != FREE_SECT
    {
        vec![false; total_disk_sectors]
    } else {
        Vec::new()
    };
    let entries_per_difat = (sector_size / 4) - 1;

    while fat_sector_ids.len() < num_fat_sectors
        && cur_difat != END_OF_CHAIN
        && cur_difat != FREE_SECT
    {
        let cur_idx = cur_difat as usize;
        if cur_idx >= total_disk_sectors
            || difat_seen >= num_difat_sectors
            || difat_visited[cur_idx]
        {
            return Err(CfbfError::InvalidFormat("invalid or cyclic DIFAT chain"));
        }
        difat_visited[cur_idx] = true;
        difat_seen += 1;

        let off = cur_idx
            .checked_add(1)
            .and_then(|s| s.checked_mul(sector_size))
            .ok_or(CfbfError::InvalidFormat("DIFAT offset overflow"))?;
        let end = off
            .checked_add(sector_size)
            .ok_or(CfbfError::InvalidFormat("DIFAT end overflow"))?;
        if end > file_buf.len() {
            return Err(CfbfError::InvalidFormat("DIFAT sector extends past EOF"));
        }

        for i in 0..entries_per_difat {
            if fat_sector_ids.len() >= num_fat_sectors {
                break;
            }
            let sid = rd_u32(file_buf, off + i * 4);
            if sid == FREE_SECT || sid == END_OF_CHAIN {
                break;
            }
            fat_sector_ids.push(sid);
        }
        cur_difat = rd_u32(file_buf, off + entries_per_difat * 4);
    }

    if fat_sector_ids.len() < num_fat_sectors {
        return Err(CfbfError::InvalidFormat("incomplete DIFAT table"));
    }

    // 2. Build full FAT table
    let entries_per_fat = sector_size / 4;
    let fat_total = num_fat_sectors
        .checked_mul(entries_per_fat)
        .ok_or(CfbfError::InvalidFormat("FAT size overflow"))?;
    let mut fat = Vec::with_capacity(fat_total);
    for &sid in &fat_sector_ids {
        let sid_idx = sid as usize;
        if sid_idx >= total_disk_sectors {
            return Err(CfbfError::InvalidFormat("FAT sector index out of bounds"));
        }
        let off = sid_idx
            .checked_add(1)
            .and_then(|s| s.checked_mul(sector_size))
            .ok_or(CfbfError::InvalidFormat("FAT offset overflow"))?;
        let end = off
            .checked_add(sector_size)
            .ok_or(CfbfError::InvalidFormat("FAT end overflow"))?;
        if end > file_buf.len() {
            return Err(CfbfError::InvalidFormat("FAT sector extends past EOF"));
        }
        for j in 0..entries_per_fat {
            fat.push(rd_u32(file_buf, off + j * 4));
        }
    }

    // 3. Read directory stream (reusing one FAT scratch array across all chain reads)
    let mut fat_scratch = VisitedScratch::new(fat.len().min(total_disk_sectors));
    let dir_bytes = read_sector_chain(
        file_buf,
        sector_size,
        &fat,
        first_dir_sector,
        None,
        &mut fat_scratch,
    )?;
    if dir_bytes.len() < DIR_ENTRY_SIZE {
        return Err(CfbfError::InvalidFormat("directory stream too small"));
    }

    let num_dir_entries = dir_bytes.len() / DIR_ENTRY_SIZE;
    let mut dir_entries = Vec::with_capacity(num_dir_entries);
    for i in 0..num_dir_entries {
        let p = &dir_bytes[i * DIR_ENTRY_SIZE..(i + 1) * DIR_ENTRY_SIZE];
        let name_bytes = rd_u16(p, 0x40) as usize;
        let entry_type = p[0x42];
        let left = rd_i32(p, 0x44);
        let right = rd_i32(p, 0x48);
        let child = rd_i32(p, 0x4C);
        let start_sector = rd_u32(p, 0x74);
        let raw_sz = rd_u64(p, 0x78);
        let stream_size = if major_ver == 3 {
            raw_sz & 0xFFFF_FFFF
        } else {
            raw_sz
        };

        let mut name_u16 = Vec::new();
        if entry_type != 0 && (2..=64).contains(&name_bytes) && (name_bytes & 1) == 0 {
            let chars = (name_bytes / 2) - 1;
            name_u16.reserve(chars);
            for c in 0..chars {
                name_u16.push(rd_u16(p, c * 2));
            }
        }
        dir_entries.push(RawDirEntry {
            name_u16,
            entry_type,
            left,
            right,
            child,
            start_sector,
            stream_size,
        });
    }

    if dir_entries[0].entry_type != 5 {
        return Err(CfbfError::InvalidFormat(
            "directory entry 0 is not Root Entry",
        ));
    }

    // 4. Read MiniFAT and Root Entry MiniStream
    let mut mini_fat = Vec::new();
    if num_minifat_sectors > 0
        && first_minifat_sector != END_OF_CHAIN
        && first_minifat_sector != FREE_SECT
    {
        let minifat_bytes_len = num_minifat_sectors
            .checked_mul(sector_size)
            .ok_or(CfbfError::InvalidFormat("MiniFAT byte length overflow"))?;
        let minifat_bytes = read_sector_chain(
            file_buf,
            sector_size,
            &fat,
            first_minifat_sector,
            Some(minifat_bytes_len),
            &mut fat_scratch,
        )?;
        mini_fat.reserve(minifat_bytes.len() / 4);
        for chunk in minifat_bytes.as_chunks::<4>().0 {
            mini_fat.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
    }

    let mini_stream = if dir_entries[0].stream_size > 0 {
        let sz = usize::try_from(dir_entries[0].stream_size)
            .map_err(|_| CfbfError::InvalidFormat("MiniStream size overflow"))?;
        if sz > file_buf.len() {
            return Err(CfbfError::InvalidFormat("MiniStream exceeds file length"));
        }
        read_sector_chain(
            file_buf,
            sector_size,
            &fat,
            dir_entries[0].start_sector,
            Some(sz),
            &mut fat_scratch,
        )?
    } else {
        Vec::new()
    };
    let mut mini_scratch = VisitedScratch::new(mini_fat.len().min(mini_stream.len() / mini_size));

    // 5. Reconstruct arena tree iteratively (exact in-order: left -> self/child -> right)
    let mut nodes: Vec<Option<CfbfNode>> = vec![Some(root_entry_node())];
    let mut dir_visited = vec![false; num_dir_entries];
    dir_visited[0] = true;
    let mut total_stream_bytes = 0usize;

    enum DirFrame {
        Visit { idx: i32, parent: NodeId },
        Emit { idx: usize, parent: NodeId },
    }

    let mut stack = vec![DirFrame::Visit {
        idx: dir_entries[0].child,
        parent: NodeId(0),
    }];

    while let Some(frame) = stack.pop() {
        match frame {
            DirFrame::Visit { idx, parent } => {
                if idx == NO_STREAM {
                    continue;
                }
                if idx < 0 {
                    return Err(CfbfError::InvalidFormat("negative directory index"));
                }
                let uidx = idx as usize;
                if uidx >= dir_entries.len() {
                    return Err(CfbfError::InvalidFormat("directory index out of bounds"));
                }
                if dir_visited[uidx] {
                    return Err(CfbfError::InvalidFormat("cyclic directory tree"));
                }
                dir_visited[uidx] = true;

                let e = &dir_entries[uidx];
                stack.push(DirFrame::Visit {
                    idx: e.right,
                    parent,
                });
                stack.push(DirFrame::Emit { idx: uidx, parent });
                stack.push(DirFrame::Visit {
                    idx: e.left,
                    parent,
                });
            }
            DirFrame::Emit { idx, parent } => {
                let e = &dir_entries[idx];
                if e.entry_type != 1 && e.entry_type != 2 {
                    continue;
                }
                let is_storage = e.entry_type == 1;
                let data = if !is_storage {
                    let sz = usize::try_from(e.stream_size)
                        .map_err(|_| CfbfError::InvalidFormat("stream size overflow"))?;
                    total_stream_bytes = total_stream_bytes
                        .checked_add(sz)
                        .ok_or(CfbfError::InvalidFormat("cumulative stream size overflow"))?;
                    if total_stream_bytes > file_buf.len() {
                        return Err(CfbfError::InvalidFormat(
                            "cumulative stream sizes exceed file length",
                        ));
                    }
                    if sz == 0 {
                        Vec::new()
                    } else if sz < mini_cutoff {
                        read_mini_stream_chain(
                            &mini_stream,
                            mini_size,
                            &mini_fat,
                            e.start_sector,
                            sz,
                            &mut mini_scratch,
                        )?
                    } else {
                        read_sector_chain(
                            file_buf,
                            sector_size,
                            &fat,
                            e.start_sector,
                            Some(sz),
                            &mut fat_scratch,
                        )?
                    }
                } else {
                    Vec::new()
                };

                let name_cp1251 = u16_to_cp1251_nul_stopped(&e.name_u16);
                let node_id = NodeId(nodes.len());
                nodes.push(Some(CfbfNode {
                    is_storage,
                    name_u16: e.name_u16.clone(),
                    name_cp1251,
                    data,
                    children: Vec::new(),
                }));
                if let Some(Some(pnode)) = nodes.get_mut(parent.0) {
                    pnode.children.push(node_id);
                }
                if is_storage {
                    stack.push(DirFrame::Visit {
                        idx: e.child,
                        parent: node_id,
                    });
                }
            }
        }
    }

    Ok(nodes)
}

// ---------------------------------------------------------------------------
// Serialization (MS-CFB v3)

struct FlatDirRec {
    node_id: NodeId,
    entry_type: u8,
    color: u8, // 0 = Red, 1 = Black
    left: i32,
    right: i32,
    child: i32,
    start_sector: u32,
    stream_size: u32,
}

fn calc_tree_depth(count: usize) -> usize {
    let mut d = 0usize;
    while (1usize << d).saturating_sub(1) < count {
        d += 1;
    }
    d
}

/// Builds a balanced MS-CFB §2.6.4 Red-Black BST over sorted `sorted_ids[lo..=hi]`.
/// All levels above the incomplete bottom level are BLACK (1); the incomplete
/// bottom level (when depth > 0) is RED (0).
fn build_balanced_rb_tree(
    sorted_ids: &[i32],
    lo: isize,
    hi: isize,
    depth: usize,
    red_depth: Option<usize>,
    recs: &mut [FlatDirRec],
) -> i32 {
    if lo > hi {
        return NO_STREAM;
    }
    let mid = lo + (hi - lo) / 2;
    let id = sorted_ids[mid as usize];
    let rec_idx = id as usize;
    recs[rec_idx].color = match red_depth {
        Some(rd) if depth == rd => 0,
        _ => 1,
    };
    recs[rec_idx].left =
        build_balanced_rb_tree(sorted_ids, lo, mid - 1, depth + 1, red_depth, recs);
    recs[rec_idx].right =
        build_balanced_rb_tree(sorted_ids, mid + 1, hi, depth + 1, red_depth, recs);
    id
}

fn flatten_storage_children(
    nodes: &[Option<CfbfNode>],
    recs: &mut Vec<FlatDirRec>,
) -> Result<(), CfbfError> {
    let mut stack = vec![(NodeId(0), 0usize)];
    while let Some((storage_id, storage_rec_idx)) = stack.pop() {
        let Some(Some(storage)) = nodes.get(storage_id.0) else {
            recs[storage_rec_idx].child = NO_STREAM;
            continue;
        };
        if storage.children.is_empty() {
            recs[storage_rec_idx].child = NO_STREAM;
            continue;
        }

        let mut sorted: Vec<NodeId> = storage
            .children
            .iter()
            .copied()
            .filter(|cid| nodes.get(cid.0).and_then(|s| s.as_ref()).is_some())
            .collect();
        if sorted.is_empty() {
            recs[storage_rec_idx].child = NO_STREAM;
            continue;
        }

        sorted.sort_by(|a, b| {
            let na = nodes[a.0]
                .as_ref()
                .map(|n| n.name_u16.as_slice())
                .unwrap_or(&[]);
            let nb = nodes[b.0]
                .as_ref()
                .map(|n| n.name_u16.as_slice())
                .unwrap_or(&[]);
            cfbf_compare_name(na, nb)
        });

        let mut ids = Vec::with_capacity(sorted.len());
        for &cid in &sorted {
            let node = nodes[cid.0].as_ref().ok_or(CfbfError::InvalidFormat(
                "missing child node during serialize",
            ))?;
            let stream_size = if node.is_storage {
                0
            } else {
                u32::try_from(node.data.len()).map_err(|_| CfbfError::SizeLimitExceeded)?
            };
            let id = i32::try_from(recs.len()).map_err(|_| CfbfError::SizeLimitExceeded)?;
            recs.push(FlatDirRec {
                node_id: cid,
                entry_type: if node.is_storage { 1 } else { 2 },
                color: 1,
                left: NO_STREAM,
                right: NO_STREAM,
                child: NO_STREAM,
                start_sector: 0,
                stream_size,
            });
            ids.push(id);
        }

        let n = ids.len();
        let max_d = calc_tree_depth(n);
        let is_full = (1usize << max_d).saturating_sub(1) == n;
        let red_depth = if is_full || max_d <= 1 {
            None
        } else {
            Some(max_d - 1)
        };
        recs[storage_rec_idx].child =
            build_balanced_rb_tree(&ids, 0, (n as isize) - 1, 0, red_depth, recs);

        // Push child storages in reverse so LIFO traversal preserves sorted pre-order layout.
        for (&cid, &rec_id) in sorted.iter().zip(ids.iter()).rev() {
            if nodes[cid.0].as_ref().is_some_and(|n| n.is_storage) {
                stack.push((cid, rec_id as usize));
            }
        }
    }
    Ok(())
}

fn serialize_cfbf_nodes(nodes: &[Option<CfbfNode>]) -> Result<Vec<u8>, CfbfError> {
    if nodes.first().and_then(|s| s.as_ref()).is_none() {
        return Err(CfbfError::InvalidFormat("missing root entry"));
    }

    let mut recs = vec![FlatDirRec {
        node_id: NodeId(0),
        entry_type: 5,
        color: 1,
        left: NO_STREAM,
        right: NO_STREAM,
        child: NO_STREAM,
        start_sector: END_OF_CHAIN,
        stream_size: 0,
    }];
    flatten_storage_children(nodes, &mut recs)?;

    // 1. Pack small streams (< MINI_CUTOFF) into MiniStream + MiniFAT
    let mut mini_stream: Vec<u8> = Vec::new();
    let mut mini_fat: Vec<u32> = Vec::new();
    for r in recs.iter_mut().skip(1) {
        if r.entry_type != 2 {
            continue;
        }
        if r.stream_size == 0 {
            r.start_sector = END_OF_CHAIN;
            continue;
        }
        if r.stream_size < MINI_CUTOFF {
            let first_mini =
                u32::try_from(mini_fat.len()).map_err(|_| CfbfError::SizeLimitExceeded)?;
            r.start_sector = first_mini;
            let n_mini = r.stream_size.div_ceil(MINI_SIZE as u32);
            for m in 0..n_mini {
                let next = if m + 1 < n_mini {
                    first_mini
                        .checked_add(m + 1)
                        .ok_or(CfbfError::SizeLimitExceeded)?
                } else {
                    END_OF_CHAIN
                };
                mini_fat.push(next);
            }
            let old_sz = mini_stream.len();
            let add_bytes = (n_mini as usize)
                .checked_mul(MINI_SIZE)
                .ok_or(CfbfError::SizeLimitExceeded)?;
            let new_sz = old_sz
                .checked_add(add_bytes)
                .ok_or(CfbfError::SizeLimitExceeded)?;
            mini_stream.resize(new_sz, 0);
            let data = &nodes[r.node_id.0]
                .as_ref()
                .ok_or(CfbfError::InvalidFormat("missing stream node"))?
                .data;
            mini_stream[old_sz..old_sz + r.stream_size as usize].copy_from_slice(data);
        }
    }

    // Pad MiniFAT to full 512-byte sectors (128 entries/sector)
    let mut num_minifat_sectors = 0u32;
    if !mini_fat.is_empty() {
        let len_u32 = u32::try_from(mini_fat.len()).map_err(|_| CfbfError::SizeLimitExceeded)?;
        num_minifat_sectors = len_u32.div_ceil(128);
        mini_fat.resize((num_minifat_sectors as usize) * 128, FREE_SECT);
    }

    // 2. Allocate regular sectors (big streams + MiniStream + MiniFAT + Directory)
    let mut fat: Vec<u32> = Vec::new();
    let alloc_chain = |fat: &mut Vec<u32>, count: u32| -> Result<u32, CfbfError> {
        if count == 0 {
            return Ok(END_OF_CHAIN);
        }
        let first = u32::try_from(fat.len()).map_err(|_| CfbfError::SizeLimitExceeded)?;
        for i in 0..count {
            let next = if i + 1 < count {
                first
                    .checked_add(i + 1)
                    .ok_or(CfbfError::SizeLimitExceeded)?
            } else {
                END_OF_CHAIN
            };
            fat.push(next);
        }
        Ok(first)
    };

    struct BigStreamSpan {
        node_id: NodeId,
        start_sector: u32,
    }
    let mut big_streams = Vec::new();
    for r in recs.iter_mut().skip(1) {
        if r.entry_type == 2 && r.stream_size >= MINI_CUTOFF {
            let n_sec = r.stream_size.div_ceil(SECTOR_SIZE_V3 as u32);
            r.start_sector = alloc_chain(&mut fat, n_sec)?;
            big_streams.push(BigStreamSpan {
                node_id: r.node_id,
                start_sector: r.start_sector,
            });
        }
    }

    // MiniStream regular sectors (owned by Root Entry)
    let mini_stream_start = if !mini_stream.is_empty() {
        let ms_len = u32::try_from(mini_stream.len()).map_err(|_| CfbfError::SizeLimitExceeded)?;
        let n_sec = ms_len.div_ceil(SECTOR_SIZE_V3 as u32);
        alloc_chain(&mut fat, n_sec)?
    } else {
        END_OF_CHAIN
    };
    recs[0].start_sector = mini_stream_start;
    recs[0].stream_size =
        u32::try_from(mini_stream.len()).map_err(|_| CfbfError::SizeLimitExceeded)?;

    // MiniFAT regular sectors
    let first_minifat_sector = alloc_chain(&mut fat, num_minifat_sectors)?;

    // Directory regular sectors (4 entries per 512B sector)
    let recs_u32 = u32::try_from(recs.len()).map_err(|_| CfbfError::SizeLimitExceeded)?;
    let num_dir_sectors = recs_u32.div_ceil(4);
    let first_dir_sector = alloc_chain(&mut fat, num_dir_sectors)?;

    // 3. Fixed-point calculation of FAT and DIFAT sector counts
    let n_data_sectors = u32::try_from(fat.len()).map_err(|_| CfbfError::SizeLimitExceeded)?;
    let mut num_fat_sectors = 1u32;
    let mut num_difat_sectors: u32;
    let mut converged = false;
    num_difat_sectors = 0;
    for _ in 0..32 {
        num_difat_sectors = if num_fat_sectors <= 109 {
            0
        } else {
            (num_fat_sectors - 109).div_ceil(127)
        };
        let total = n_data_sectors
            .checked_add(num_fat_sectors)
            .and_then(|v| v.checked_add(num_difat_sectors))
            .ok_or(CfbfError::SizeLimitExceeded)?;
        let needed_fat = total.div_ceil(128).max(1);
        if needed_fat == num_fat_sectors {
            converged = true;
            break;
        }
        num_fat_sectors = needed_fat;
    }
    if !converged {
        return Err(CfbfError::SizeLimitExceeded);
    }

    let first_fat_sector = n_data_sectors;
    let first_difat_sector = if num_difat_sectors > 0 {
        first_fat_sector
            .checked_add(num_fat_sectors)
            .ok_or(CfbfError::SizeLimitExceeded)?
    } else {
        END_OF_CHAIN
    };
    let total_sectors = n_data_sectors
        .checked_add(num_fat_sectors)
        .and_then(|v| v.checked_add(num_difat_sectors))
        .ok_or(CfbfError::SizeLimitExceeded)?;
    if total_sectors > MAX_REG_SECT {
        return Err(CfbfError::SizeLimitExceeded);
    }

    let padded_fat_len = (num_fat_sectors as usize)
        .checked_mul(128)
        .ok_or(CfbfError::SizeLimitExceeded)?;
    fat.reserve(padded_fat_len.saturating_sub(fat.len()));
    fat.resize(fat.len() + (num_fat_sectors as usize), FAT_SECT);
    fat.resize(fat.len() + (num_difat_sectors as usize), DIF_SECT);
    fat.resize(padded_fat_len, FREE_SECT);

    // 4. Assemble final MS-CFB v3 image
    let out_len = (total_sectors as usize)
        .checked_add(1)
        .and_then(|s| s.checked_mul(SECTOR_SIZE_V3))
        .ok_or(CfbfError::SizeLimitExceeded)?;
    let mut out = vec![0u8; out_len];

    // Header
    out[0..8].copy_from_slice(&CFB_MAGIC);
    wr_u16(&mut out, 0x18, 0x003E); // minor version
    wr_u16(&mut out, 0x1A, 0x0003); // major version 3
    wr_u16(&mut out, 0x1C, 0xFFFE); // little-endian
    wr_u16(&mut out, 0x1E, SECTOR_SHIFT_V3);
    wr_u16(&mut out, 0x20, MINI_SHIFT);
    wr_u32(&mut out, 0x28, 0); // number of dir sectors = 0 in v3
    wr_u32(&mut out, 0x2C, num_fat_sectors);
    wr_u32(&mut out, 0x30, first_dir_sector);
    wr_u32(&mut out, 0x34, 0);
    wr_u32(&mut out, 0x38, MINI_CUTOFF);
    wr_u32(&mut out, 0x3C, first_minifat_sector);
    wr_u32(&mut out, 0x40, num_minifat_sectors);
    wr_u32(&mut out, 0x44, first_difat_sector);
    wr_u32(&mut out, 0x48, num_difat_sectors);
    for i in 0..109u32 {
        let val = if i < num_fat_sectors {
            first_fat_sector + i
        } else {
            FREE_SECT
        };
        wr_u32(&mut out, 0x4C + (i as usize) * 4, val);
    }

    // Big streams
    for sp in &big_streams {
        let data = &nodes[sp.node_id.0]
            .as_ref()
            .ok_or(CfbfError::InvalidFormat("missing big stream node"))?
            .data;
        let off = ((sp.start_sector as usize) + 1) * SECTOR_SIZE_V3;
        out[off..off + data.len()].copy_from_slice(data);
    }

    // MiniStream
    if !mini_stream.is_empty() {
        let off = ((mini_stream_start as usize) + 1) * SECTOR_SIZE_V3;
        out[off..off + mini_stream.len()].copy_from_slice(&mini_stream);
    }

    // MiniFAT
    if num_minifat_sectors > 0 {
        let off = ((first_minifat_sector as usize) + 1) * SECTOR_SIZE_V3;
        for (i, &entry) in mini_fat.iter().enumerate() {
            wr_u32(&mut out, off + i * 4, entry);
        }
    }

    // Directory entries
    {
        let dir_base = ((first_dir_sector as usize) + 1) * SECTOR_SIZE_V3;
        for (i, r) in recs.iter().enumerate() {
            let base = dir_base + i * DIR_ENTRY_SIZE;
            let name_u16 = &nodes[r.node_id.0]
                .as_ref()
                .ok_or(CfbfError::InvalidFormat("missing dir node"))?
                .name_u16;
            let n_chars = name_u16.len().min(MAX_NAME_UTF16_UNITS);
            for (c, &u) in name_u16.iter().take(n_chars).enumerate() {
                wr_u16(&mut out, base + c * 2, u);
            }
            wr_u16(&mut out, base + n_chars * 2, 0);
            wr_u16(&mut out, base + 0x40, ((n_chars + 1) * 2) as u16);
            out[base + 0x42] = r.entry_type;
            out[base + 0x43] = r.color;
            wr_i32(&mut out, base + 0x44, r.left);
            wr_i32(&mut out, base + 0x48, r.right);
            wr_i32(&mut out, base + 0x4C, r.child);
            wr_u32(&mut out, base + 0x74, r.start_sector);
            wr_u64(&mut out, base + 0x78, u64::from(r.stream_size));
        }
        // Remaining unused directory slots in the last directory sector have NOSTREAM siblings
        for i in recs.len()..(num_dir_sectors as usize) * 4 {
            let base = dir_base + i * DIR_ENTRY_SIZE;
            wr_i32(&mut out, base + 0x44, NO_STREAM);
            wr_i32(&mut out, base + 0x48, NO_STREAM);
            wr_i32(&mut out, base + 0x4C, NO_STREAM);
        }
    }

    // FAT sectors
    for s in 0..num_fat_sectors as usize {
        let off = ((first_fat_sector as usize) + s + 1) * SECTOR_SIZE_V3;
        for j in 0..128usize {
            wr_u32(&mut out, off + j * 4, fat[s * 128 + j]);
        }
    }

    // DIFAT continuation sectors (when num_fat_sectors > 109)
    if num_difat_sectors > 0 {
        let mut fat_idx = 109u32;
        for d in 0..num_difat_sectors {
            let cur_sec = first_difat_sector + d;
            let off = ((cur_sec as usize) + 1) * SECTOR_SIZE_V3;
            for j in 0..127usize {
                let val = if fat_idx < num_fat_sectors {
                    let v = first_fat_sector + fat_idx;
                    fat_idx += 1;
                    v
                } else {
                    FREE_SECT
                };
                wr_u32(&mut out, off + j * 4, val);
            }
            let next_difat = if d + 1 < num_difat_sectors {
                cur_sec + 1
            } else {
                END_OF_CHAIN
            };
            wr_u32(&mut out, off + 127 * 4, next_difat);
        }
    }

    Ok(out)
}

fn commit_locked(inner: &mut CfbfDocInner) -> Result<(), CfbfError> {
    if !inner.writable || !inner.dirty {
        return Ok(());
    }
    let (Some(vfs), Some(path)) = (inner.vfs.as_ref(), inner.path.as_deref()) else {
        inner.dirty = false;
        return Ok(());
    };
    let bytes = serialize_cfbf_nodes(&inner.nodes)?;
    vfs.write_atomic(path, &bytes)?;
    inner.dirty = false;
    Ok(())
}

// ---------------------------------------------------------------------------
// Public API

impl CfbfStorage {
    /// Creates an in-memory empty writable MS-CFB storage (no backing file).
    #[must_use]
    pub fn new_in_memory() -> Self {
        let owner = Arc::new(CfbfDocOwner {
            inner: Mutex::new(CfbfDocInner {
                path: None,
                vfs: None,
                writable: true,
                dirty: false,
                cp1252_widened: false,
                nodes: vec![Some(root_entry_node())],
            }),
        });
        Self {
            doc: owner,
            node: NodeId(0),
            writable: true,
        }
    }

    /// Parses an MS-CFB image from an in-memory byte slice.
    pub fn from_bytes(bytes: &[u8], mode: OpenMode) -> Result<Self, CfbfError> {
        let nodes = parse_cfbf_nodes(bytes)?;
        let cp1252_widened = doc_uses_cp1252_widened(&nodes);
        let writable = mode.is_writable();
        let owner = Arc::new(CfbfDocOwner {
            inner: Mutex::new(CfbfDocInner {
                path: None,
                vfs: None,
                writable,
                dirty: false,
                cp1252_widened,
                nodes,
            }),
        });
        Ok(Self {
            doc: owner,
            node: NodeId(0),
            writable,
        })
    }

    /// Serializes the current document tree to MS-CFB v3 bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>, CfbfError> {
        let guard = self
            .doc
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        serialize_cfbf_nodes(&guard.nodes)
    }

    /// Creates a new MS-CFB v3 file via `vfs`, writing an initial valid empty
    /// compound image immediately so unwritable paths fail early.
    pub fn create(vfs: Arc<dyn Vfs>, path: &str) -> Result<Self, CfbfError> {
        if path.is_empty() {
            return Err(CfbfError::InvalidName);
        }
        let nodes = vec![Some(root_entry_node())];
        let initial_bytes = serialize_cfbf_nodes(&nodes)?;
        vfs.write_atomic(path, &initial_bytes)?;
        let owner = Arc::new(CfbfDocOwner {
            inner: Mutex::new(CfbfDocInner {
                path: Some(path.to_string()),
                vfs: Some(vfs),
                writable: true,
                dirty: false,
                cp1252_widened: false,
                nodes,
            }),
        });
        Ok(Self {
            doc: owner,
            node: NodeId(0),
            writable: true,
        })
    }

    /// Opens an existing MS-CFB compound file via `vfs`.
    pub fn open(vfs: Arc<dyn Vfs>, path: &str, mode: OpenMode) -> Result<Self, CfbfError> {
        if path.is_empty() {
            return Err(CfbfError::InvalidName);
        }
        let bytes = vfs.read(path)?;
        let nodes = parse_cfbf_nodes(&bytes)?;
        let cp1252_widened = doc_uses_cp1252_widened(&nodes);
        let writable = mode.is_writable();
        let owner = Arc::new(CfbfDocOwner {
            inner: Mutex::new(CfbfDocInner {
                path: Some(path.to_string()),
                vfs: Some(vfs),
                writable,
                dirty: false,
                cp1252_widened,
                nodes,
            }),
        });
        Ok(Self {
            doc: owner,
            node: NodeId(0),
            writable,
        })
    }

    /// Flushes dirty changes to the backing `Vfs` atomically (no-op if clean or read-only).
    pub fn commit(&self) -> Result<(), CfbfError> {
        let mut guard = self
            .doc
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        commit_locked(&mut guard)
    }

    /// Opens an existing direct sub-storage by CP1251 name (case-insensitive).
    pub fn open_sub_cp1251(&self, name: &[u8], mode: OpenMode) -> Result<Self, CfbfError> {
        let guard = self
            .doc
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let child_id =
            find_child_locked(&guard.nodes, self.node, name).ok_or(CfbfError::NotFound)?;
        let child = guard.nodes[child_id.0]
            .as_ref()
            .ok_or(CfbfError::Tombstoned)?;
        if !child.is_storage {
            return Err(CfbfError::NotFound);
        }
        let writable = self.writable && guard.writable && mode.is_writable();
        Ok(Self {
            doc: Arc::clone(&self.doc),
            node: child_id,
            writable,
        })
    }

    /// Opens an existing direct sub-storage by UTF-8 name (encoded to CP1251).
    pub fn open_sub(&self, name: &str, mode: OpenMode) -> Result<Self, CfbfError> {
        let cp = cp1251::encode_cp1251(name);
        self.open_sub_cp1251(&cp, mode)
    }

    /// Creates (or replaces) a direct sub-storage by CP1251 name.
    pub fn create_sub_cp1251(&self, name: &[u8]) -> Result<Self, CfbfError> {
        let mut guard = self
            .doc
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let (name_u16, name_cp1251) = validate_cp1251_name(name, guard.cp1252_widened)?;
        if !self.writable || !guard.writable {
            return Err(CfbfError::ReadOnly);
        }
        if !guard
            .nodes
            .get(self.node.0)
            .and_then(|s| s.as_ref())
            .is_some_and(|n| n.is_storage)
        {
            return Err(CfbfError::Tombstoned);
        }

        // STGM_CREATE semantics: replace existing entry with the same name.
        remove_child_locked(&mut guard.nodes, self.node, name);
        let child_id = NodeId(guard.nodes.len());
        guard.nodes.push(Some(CfbfNode {
            is_storage: true,
            name_u16,
            name_cp1251,
            data: Vec::new(),
            children: Vec::new(),
        }));
        if let Some(Some(pnode)) = guard.nodes.get_mut(self.node.0) {
            pnode.children.push(child_id);
        }
        guard.dirty = true;

        Ok(Self {
            doc: Arc::clone(&self.doc),
            node: child_id,
            writable: true,
        })
    }

    /// Creates (or replaces) a direct sub-storage by UTF-8 name (max 31 UTF-16 code units).
    pub fn create_sub(&self, name: &str) -> Result<Self, CfbfError> {
        if name.is_empty()
            || name.contains('\0')
            || name.encode_utf16().count() > MAX_NAME_UTF16_UNITS
        {
            return Err(CfbfError::InvalidName);
        }
        let cp = cp1251::encode_cp1251(name);
        self.create_sub_cp1251(&cp)
    }

    /// Destroys a direct child storage or stream by CP1251 name, recursively
    /// tombstoning its subtree so surviving handles fail cleanly.
    pub fn destroy_entry_cp1251(&self, name: &[u8]) -> Result<(), CfbfError> {
        if name.is_empty() {
            return Err(CfbfError::InvalidName);
        }
        let mut guard = self
            .doc
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !self.writable || !guard.writable {
            return Err(CfbfError::ReadOnly);
        }
        if !guard
            .nodes
            .get(self.node.0)
            .and_then(|s| s.as_ref())
            .is_some_and(|n| n.is_storage)
        {
            return Err(CfbfError::Tombstoned);
        }
        if !remove_child_locked(&mut guard.nodes, self.node, name) {
            return Err(CfbfError::NotFound);
        }
        guard.dirty = true;
        Ok(())
    }

    /// Destroys a direct child storage or stream by UTF-8 name.
    pub fn destroy_entry(&self, name: &str) -> Result<(), CfbfError> {
        let cp = cp1251::encode_cp1251(name);
        self.destroy_entry_cp1251(&cp)
    }

    /// Returns a deterministic snapshot of direct child entries (lock released on return).
    pub fn list_entries(&self) -> Result<Vec<CfbfDirEntry>, CfbfError> {
        let guard = self
            .doc
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let pnode = guard
            .nodes
            .get(self.node.0)
            .and_then(|s| s.as_ref())
            .ok_or(CfbfError::Tombstoned)?;
        if !pnode.is_storage {
            return Err(CfbfError::Tombstoned);
        }
        let mut out = Vec::with_capacity(pnode.children.len());
        for &cid in &pnode.children {
            if let Some(Some(child)) = guard.nodes.get(cid.0) {
                let size = if child.is_storage {
                    0
                } else {
                    u32::try_from(child.data.len()).unwrap_or(u32::MAX)
                };
                out.push(CfbfDirEntry {
                    name_utf8: cp1251::decode_cp1251(&child.name_cp1251),
                    name_cp1251: child.name_cp1251.clone(),
                    is_storage: child.is_storage,
                    size,
                });
            }
        }
        Ok(out)
    }

    /// Opens an existing direct stream by CP1251 name (case-insensitive).
    pub fn open_stream_cp1251(&self, name: &[u8], mode: OpenMode) -> Result<CfbfStream, CfbfError> {
        let guard = self
            .doc
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let child_id =
            find_child_locked(&guard.nodes, self.node, name).ok_or(CfbfError::NotFound)?;
        let child = guard.nodes[child_id.0]
            .as_ref()
            .ok_or(CfbfError::Tombstoned)?;
        if child.is_storage {
            return Err(CfbfError::NotFound);
        }
        let writable = self.writable && guard.writable && mode.is_writable();
        Ok(CfbfStream {
            doc: Arc::clone(&self.doc),
            node: child_id,
            cursor: 0,
            writable,
        })
    }

    /// Opens an existing direct stream by UTF-8 name.
    pub fn open_stream(&self, name: &str, mode: OpenMode) -> Result<CfbfStream, CfbfError> {
        let cp = cp1251::encode_cp1251(name);
        self.open_stream_cp1251(&cp, mode)
    }

    /// Creates or truncates a direct stream by CP1251 name.
    ///
    /// When replacing an existing stream of the same logical name, clears its
    /// payload in place and preserves the original UTF-16LE directory name so
    /// English-Windows CP1252-widened `.pl1` entries remain intact.
    pub fn create_stream_cp1251(&self, name: &[u8]) -> Result<CfbfStream, CfbfError> {
        let mut guard = self
            .doc
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let (name_u16, name_cp1251) = validate_cp1251_name(name, guard.cp1252_widened)?;
        if !self.writable || !guard.writable {
            return Err(CfbfError::ReadOnly);
        }
        if !guard
            .nodes
            .get(self.node.0)
            .and_then(|s| s.as_ref())
            .is_some_and(|n| n.is_storage)
        {
            return Err(CfbfError::Tombstoned);
        }

        let mut reused_id = None;
        if let Some(existing_id) = find_child_locked(&guard.nodes, self.node, name) {
            if guard.nodes[existing_id.0]
                .as_ref()
                .is_some_and(|n| !n.is_storage)
            {
                if let Some(Some(existing)) = guard.nodes.get_mut(existing_id.0) {
                    existing.data.clear();
                }
                reused_id = Some(existing_id);
            } else {
                remove_child_locked(&mut guard.nodes, self.node, name);
            }
        }

        let target_id = match reused_id {
            Some(id) => id,
            None => {
                let new_id = NodeId(guard.nodes.len());
                guard.nodes.push(Some(CfbfNode {
                    is_storage: false,
                    name_u16,
                    name_cp1251,
                    data: Vec::new(),
                    children: Vec::new(),
                }));
                if let Some(Some(pnode)) = guard.nodes.get_mut(self.node.0) {
                    pnode.children.push(new_id);
                }
                new_id
            }
        };

        guard.dirty = true;
        Ok(CfbfStream {
            doc: Arc::clone(&self.doc),
            node: target_id,
            cursor: 0,
            writable: true,
        })
    }

    /// Creates or truncates a direct stream by UTF-8 name (max 31 UTF-16 code units).
    pub fn create_stream(&self, name: &str) -> Result<CfbfStream, CfbfError> {
        if name.is_empty()
            || name.contains('\0')
            || name.encode_utf16().count() > MAX_NAME_UTF16_UNITS
        {
            return Err(CfbfError::InvalidName);
        }
        let cp = cp1251::encode_cp1251(name);
        self.create_stream_cp1251(&cp)
    }

    /// Returns whether this handle has write permission.
    #[must_use]
    pub const fn is_writable(&self) -> bool {
        self.writable
    }

    /// Convenience helper reading an entire direct stream into a `Vec<u8>`.
    pub fn read_stream_all(&self, name: &str) -> Result<Vec<u8>, CfbfError> {
        let mut stm = self.open_stream(name, OpenMode::Read)?;
        let sz = stm.size() as usize;
        let mut out = vec![0u8; sz];
        let got = stm.read(&mut out)?;
        out.truncate(got);
        Ok(out)
    }
}

impl CfbfStream {
    /// Returns the stream's byte length (or `0` if tombstoned).
    #[must_use]
    pub fn size(&self) -> u32 {
        let guard = self
            .doc
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard
            .nodes
            .get(self.node.0)
            .and_then(|s| s.as_ref())
            .filter(|n| !n.is_storage)
            .map(|n| u32::try_from(n.data.len()).unwrap_or(u32::MAX))
            .unwrap_or(0)
    }

    /// Reads up to `max_bytes` starting at the stream cursor and passes the
    /// readable source slice to `copy` (avoids requiring initialized `&mut [u8]`
    /// buffers across FFI boundaries). Returns `Ok(0)` at EOF or `max_bytes == 0`.
    pub fn read_with<F>(&mut self, max_bytes: usize, copy: F) -> Result<usize, CfbfError>
    where
        F: FnOnce(&[u8]),
    {
        let guard = self
            .doc
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let node = guard
            .nodes
            .get(self.node.0)
            .and_then(|s| s.as_ref())
            .filter(|n| !n.is_storage)
            .ok_or(CfbfError::Tombstoned)?;
        if max_bytes == 0 || self.cursor >= node.data.len() {
            return Ok(0);
        }
        let avail = node.data.len() - self.cursor;
        let to_read = max_bytes.min(avail);
        copy(&node.data[self.cursor..self.cursor + to_read]);
        self.cursor += to_read;
        Ok(to_read)
    }

    /// Reads up to `dst.len()` bytes starting at the stream cursor.
    /// Returns `Ok(0)` at EOF or when `dst` is empty.
    pub fn read(&mut self, dst: &mut [u8]) -> Result<usize, CfbfError> {
        self.read_with(dst.len(), |src| dst[..src.len()].copy_from_slice(src))
    }

    /// Writes `src` bytes starting at the stream cursor (zero-filling any gap
    /// if the stream was truncated by another handle). Rejects read-only handles
    /// and writes exceeding the MS-CFB v3 32-bit size limit.
    pub fn write(&mut self, src: &[u8]) -> Result<usize, CfbfError> {
        if !self.writable {
            return Err(CfbfError::ReadOnly);
        }
        let mut guard = self
            .doc
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let Some(Some(node)) = guard.nodes.get_mut(self.node.0) else {
            return Err(CfbfError::Tombstoned);
        };
        if node.is_storage {
            return Err(CfbfError::Tombstoned);
        }
        if src.is_empty() {
            return Ok(0);
        }
        let end_pos = self
            .cursor
            .checked_add(src.len())
            .ok_or(CfbfError::SizeLimitExceeded)?;
        if end_pos > u32::MAX as usize {
            return Err(CfbfError::SizeLimitExceeded);
        }
        if self.cursor == node.data.len() {
            node.data.extend_from_slice(src);
        } else {
            if end_pos > node.data.len() {
                node.data.resize(end_pos, 0);
            }
            node.data[self.cursor..end_pos].copy_from_slice(src);
        }
        self.cursor = end_pos;
        guard.dirty = true;
        Ok(src.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use openkor_vfs::MemoryVfs;
    use std::path::PathBuf;

    fn make_pattern(sz: usize, seed: u8) -> Vec<u8> {
        (0..sz)
            .map(|i| ((i.wrapping_mul(131)).wrapping_add((seed as usize) * 17) & 0xFF) as u8)
            .collect()
    }

    #[test]
    fn memory_vfs_round_trip_cyrillic_and_rb_tree() {
        let vfs = Arc::new(MemoryVfs::new());
        let root = CfbfStorage::create(vfs.clone(), "profile.pl1").unwrap();

        let small_a = make_pattern(24, 1);
        let small_b = make_pattern(3988, 2);
        let edge_4k = make_pattern(4096, 3);
        let large_x = make_pattern(120_000, 4);

        {
            let mut s = root.create_stream("ver").unwrap();
            assert_eq!(s.write(&4u32.to_le_bytes()).unwrap(), 4);
        }
        {
            let mut s = root.create_stream("settings").unwrap();
            assert_eq!(s.write(&small_a).unwrap(), small_a.len());
        }
        let games = root.create_sub("listofgames").unwrap();
        for i in 0..25u32 {
            let sv = games.create_sub(&format!("Save_{i:02}")).unwrap();
            let mut env = sv.create_stream("env").unwrap();
            env.write(&i.to_le_bytes()).unwrap();
        }
        // 31-character Cyrillic name (62 UTF-8 bytes, 31 UTF-16 units) must succeed; 32 must fail.
        let exact31 = "АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮ";
        assert_eq!(exact31.encode_utf16().count(), 31);
        let too_long32 = "АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ";
        assert!(games.create_sub(too_long32).is_err());

        let cyr = games.create_sub(exact31).unwrap();
        cyr.create_stream("cont").unwrap().write(&small_b).unwrap();
        cyr.create_stream("edge").unwrap().write(&edge_4k).unwrap();
        cyr.create_stream("XAI").unwrap().write(&large_x).unwrap();
        root.commit().unwrap();
        drop(cyr);
        drop(games);
        drop(root);

        // Reopen and verify case-insensitive lookup and all stream sizes/payloads.
        let root = CfbfStorage::open(vfs.clone(), "PROFILE.PL1", OpenMode::Read).unwrap();
        assert_eq!(root.read_stream_all("VER").unwrap(), 4u32.to_le_bytes());
        assert_eq!(root.read_stream_all("settings").unwrap(), small_a);
        let games = root.open_sub("LISTOFGAMES", OpenMode::Read).unwrap();
        let cyr = games.open_sub(exact31, OpenMode::Read).unwrap();
        assert_eq!(cyr.read_stream_all("cont").unwrap(), small_b);
        assert_eq!(cyr.read_stream_all("edge").unwrap(), edge_4k);
        assert_eq!(cyr.read_stream_all("XAI").unwrap(), large_x);
    }

    #[test]
    fn uncommitted_mutations_do_not_overwrite_disk_on_drop() {
        let vfs = Arc::new(MemoryVfs::new());
        let root = CfbfStorage::create(vfs.clone(), "ooo.pl1").unwrap();
        root.create_stream("early").unwrap().write(b"v1").unwrap();
        root.commit().unwrap();
        drop(root);

        // Open writable, mutate and destroy without committing, then drop: disk stays intact.
        let rw = CfbfStorage::open(vfs.clone(), "ooo.pl1", OpenMode::ReadWrite).unwrap();
        rw.destroy_entry("early").unwrap();
        rw.create_stream("partial")
            .unwrap()
            .write(b"uncommitted")
            .unwrap();
        drop(rw);

        let reopened = CfbfStorage::open(vfs, "ooo.pl1", OpenMode::Read).unwrap();
        assert_eq!(reopened.read_stream_all("early").unwrap(), b"v1");
        assert!(reopened.read_stream_all("partial").is_err());
    }

    #[test]
    fn destroy_entry_tombstones_subtrees_and_create_stream_preserves_utf16_name() {
        let root = CfbfStorage::new_in_memory();
        let sub = root.create_sub("dir").unwrap();
        let mut stm = sub.create_stream("item").unwrap();
        stm.write(b"hello").unwrap();

        // Destroying "dir" tombstones both `sub` and descendant `stm`.
        root.destroy_entry("DIR").unwrap();
        assert!(matches!(stm.write(b"x"), Err(CfbfError::Tombstoned)));
        assert_eq!(stm.size(), 0);
        let mut buf = [0u8; 4];
        assert!(matches!(stm.read(&mut buf), Err(CfbfError::Tombstoned)));
        assert!(matches!(sub.list_entries(), Err(CfbfError::Tombstoned)));

        // Creating a new stream after destroy must not alias the tombstoned NodeId.
        let mut fresh = root.create_stream("fresh").unwrap();
        fresh.write(b"ok").unwrap();
        assert!(matches!(stm.read(&mut buf), Err(CfbfError::Tombstoned)));

        // CreateStream over an existing stream preserves original UTF-16LE name (e.g. English CP1252-widened).
        let mut inner = root.doc.inner.lock().unwrap();
        let widened_id = NodeId(inner.nodes.len());
        // English-widened "Прицеп" (U+00CF U+00F0 U+00E8 U+00F6 U+00E5 U+00EF)
        let en_u16 = vec![0x00CF, 0x00F0, 0x00E8, 0x00F6, 0x00E5, 0x00EF];
        let cp = u16_to_cp1251_nul_stopped(&en_u16);
        inner.nodes.push(Some(CfbfNode {
            is_storage: false,
            name_u16: en_u16.clone(),
            name_cp1251: cp.clone(),
            data: b"old".to_vec(),
            children: Vec::new(),
        }));
        inner.nodes[0].as_mut().unwrap().children.push(widened_id);
        drop(inner);

        let mut replaced = root.create_stream_cp1251(&cp).unwrap();
        replaced.write(b"new").unwrap();
        let inner = root.doc.inner.lock().unwrap();
        let node = inner.nodes[widened_id.0].as_ref().unwrap();
        assert_eq!(node.name_u16, en_u16);
        assert_eq!(node.data, b"new");
    }

    #[test]
    fn difat_chaining_exceeding_109_fat_sectors() {
        let root = CfbfStorage::new_in_memory();
        // 16 x 512 KiB = 8 MiB -> ~16,384 sectors -> ~130 FAT sectors -> DIFAT continuation sector
        for i in 0..16u8 {
            let mut s = root.create_stream(&format!("big_{i:02}")).unwrap();
            let payload = make_pattern(524_288, i + 10);
            assert_eq!(s.write(&payload).unwrap(), payload.len());
        }
        let mini = make_pattern(123, 99);
        root.create_stream("mini").unwrap().write(&mini).unwrap();

        let bytes = root.to_bytes().unwrap();
        assert!(bytes.len() > 8 * 1024 * 1024);
        assert!(
            rd_u32(&bytes, 0x48) >= 1,
            "expected DIFAT continuation sectors"
        );

        let parsed = CfbfStorage::from_bytes(&bytes, OpenMode::Read).unwrap();
        assert_eq!(parsed.read_stream_all("mini").unwrap(), mini);
        assert_eq!(
            parsed.read_stream_all("big_15").unwrap(),
            make_pattern(524_288, 25)
        );
    }

    #[test]
    fn corrupt_cyclic_and_edge_cases_rejected_cleanly() {
        assert!(CfbfStorage::from_bytes(b"NOT_A_CFBF", OpenMode::Read).is_err());

        // Valid header with self-loop FAT[1] = 1
        let mut cyc = vec![0u8; 1536];
        cyc[0..8].copy_from_slice(&CFB_MAGIC);
        wr_u16(&mut cyc, 0x1A, 3);
        wr_u16(&mut cyc, 0x1C, 0xFFFE);
        wr_u16(&mut cyc, 0x1E, 9);
        wr_u16(&mut cyc, 0x20, 6);
        wr_u32(&mut cyc, 0x2C, 1);
        wr_u32(&mut cyc, 0x30, 1);
        wr_u32(&mut cyc, 0x4C, 0);
        for i in 1..109 {
            wr_u32(&mut cyc, 0x4C + i * 4, FREE_SECT);
        }
        wr_u32(&mut cyc, 512, FAT_SECT);
        wr_u32(&mut cyc, 516, 1); // self-loop
        assert!(CfbfStorage::from_bytes(&cyc, OpenMode::Read).is_err());

        // Huge num_minifat_sectors rejected without OOM
        let mut huge_mf = cyc.clone();
        wr_u32(&mut huge_mf, 516, END_OF_CHAIN);
        wr_u32(&mut huge_mf, 0x3C, 1);
        wr_u32(&mut huge_mf, 0x40, 0x1000_0000);
        assert!(CfbfStorage::from_bytes(&huge_mf, OpenMode::Read).is_err());

        // Self-loop DIFAT with huge num_difat_sectors rejected immediately
        let mut cyc_difat = vec![0u8; 2048];
        cyc_difat[0..8].copy_from_slice(&CFB_MAGIC);
        wr_u16(&mut cyc_difat, 0x1A, 3);
        wr_u16(&mut cyc_difat, 0x1C, 0xFFFE);
        wr_u16(&mut cyc_difat, 0x1E, 9);
        wr_u16(&mut cyc_difat, 0x20, 6);
        wr_u32(&mut cyc_difat, 0x2C, 2);
        wr_u32(&mut cyc_difat, 0x44, 1);
        wr_u32(&mut cyc_difat, 0x48, 0x7FFF_FFFF);
        wr_u32(&mut cyc_difat, 0x4C, 0);
        for i in 1..109 {
            wr_u32(&mut cyc_difat, 0x4C + i * 4, FREE_SECT);
        }
        wr_u32(&mut cyc_difat, 1024, FREE_SECT);
        wr_u32(&mut cyc_difat, 1024 + 127 * 4, 1);
        assert!(CfbfStorage::from_bytes(&cyc_difat, OpenMode::Read).is_err());

        // miniCutoff == 0 routes non-empty streams to regular FAT without panic
        let root = CfbfStorage::new_in_memory();
        root.create_stream("big")
            .unwrap()
            .write(&vec![0xAB; 4096])
            .unwrap();
        let mut zero_cutoff = root.to_bytes().unwrap();
        wr_u32(&mut zero_cutoff, 0x38, 0);
        let parsed = CfbfStorage::from_bytes(&zero_cutoff, OpenMode::Read).unwrap();
        assert_eq!(parsed.read_stream_all("big").unwrap().len(), 4096);

        // Embedded NUL in directory UTF-16 name is truncated cleanly
        assert_eq!(
            u16_to_cp1251_nul_stopped(&[b'A' as u16, 0, b'B' as u16]),
            b"A"
        );

        // Read-only stream rejects writes (even on writable doc)
        let w = CfbfStorage::new_in_memory();
        w.create_stream("ro").unwrap().write(b"abc").unwrap();
        let mut ro_stm = w.open_stream("ro", OpenMode::Read).unwrap();
        assert!(matches!(ro_stm.write(b"x"), Err(CfbfError::ReadOnly)));
    }

    #[test]
    fn retail_driver_pl1_fixture_reads_cleanly() {
        // Always exercise a full multi-save CFBF profile layout (including Cyrillic save names)
        // in-memory so CI passes without retail game assets.
        let synthetic = {
            let root = CfbfStorage::new_in_memory();
            root.create_stream("ver")
                .unwrap()
                .write(&2i32.to_le_bytes())
                .unwrap();
            root.create_stream("settings")
                .unwrap()
                .write(&[1, 0, 0, 0, 2, 0, 0, 0])
                .unwrap();
            let games = root.create_sub("listofgames").unwrap();
            for name in ["QSAVE", "Прицеп3"] {
                let sv = games.create_sub(name).unwrap();
                sv.create_stream("env").unwrap().write(&[0u8; 24]).unwrap();
                sv.create_stream("stat").unwrap().write(&[0u8; 28]).unwrap();
                sv.create_stream("XAI")
                    .unwrap()
                    .write(&vec![0x5Au8; 4097])
                    .unwrap();
            }
            root.to_bytes().unwrap()
        };

        let mut samples = vec![synthetic];
        if let Some(game_dir) = std::env::var_os("OPENKOR_GAME_DIR") {
            let candidate = PathBuf::from(game_dir).join("DRIVER.pl1");
            if let Ok(retail_bytes) = std::fs::read(&candidate) {
                samples.push(retail_bytes);
            }
        }

        for bytes in samples {
            let root = CfbfStorage::from_bytes(&bytes, OpenMode::Read).unwrap();
            let ver = root.read_stream_all("ver").unwrap();
            assert_eq!(ver.len(), 4);
            let settings = root.read_stream_all("settings").unwrap();
            assert!(settings.len() >= 8);

            let games = root.open_sub("listofgames", OpenMode::Read).unwrap();
            let saves = games.list_entries().unwrap();
            assert!(!saves.is_empty());
            for entry in saves.iter().filter(|e| e.is_storage) {
                let sv = games
                    .open_sub_cp1251(&entry.name_cp1251, OpenMode::Read)
                    .unwrap();
                let env = sv.read_stream_all("env").unwrap();
                let stat = sv.read_stream_all("stat").unwrap();
                let xai = sv.read_stream_all("XAI").unwrap();
                assert_eq!(env.len(), 24);
                assert!(stat.len() >= 24);
                assert!(xai.len() > 4096);
            }

            // Round-trip the full compound document through serialize -> parse.
            let reserialized = root.to_bytes().unwrap();
            let reparsed = CfbfStorage::from_bytes(&reserialized, OpenMode::Read).unwrap();
            assert_eq!(reparsed.read_stream_all("ver").unwrap(), ver);
            assert_eq!(reparsed.read_stream_all("settings").unwrap(), settings);
        }
    }

    #[test]
    fn readonly_substorage_deep_nesting_truncation_gap_and_u32_limit() {
        // Finding #2: read-only sub-storage rejects mutations and propagates read-only to children.
        let root = CfbfStorage::new_in_memory();
        let sub = root.create_sub("sub").unwrap();
        sub.create_stream("s").unwrap().write(b"v1").unwrap();
        let ro_sub = root.open_sub("sub", OpenMode::Read).unwrap();
        assert!(!ro_sub.is_writable());
        assert!(matches!(ro_sub.create_sub("x"), Err(CfbfError::ReadOnly)));
        assert!(matches!(
            ro_sub.create_stream("y"),
            Err(CfbfError::ReadOnly)
        ));
        assert!(matches!(
            ro_sub.destroy_entry("s"),
            Err(CfbfError::ReadOnly)
        ));
        let mut ro_stm = ro_sub.open_stream("s", OpenMode::ReadWrite).unwrap();
        assert!(matches!(ro_stm.write(b"v2"), Err(CfbfError::ReadOnly)));

        // Finding #8d: create_stream replacing an existing sub-storage tombstones live child handles.
        let dir = root.create_sub("swap").unwrap();
        let mut child_stm = dir.create_stream("inside").unwrap();
        child_stm.write(b"123").unwrap();
        let mut replacement = root.create_stream("swap").unwrap();
        replacement.write(b"ok").unwrap();
        assert!(matches!(child_stm.write(b"x"), Err(CfbfError::Tombstoned)));
        assert!(matches!(dir.list_entries(), Err(CfbfError::Tombstoned)));

        // Finding #8e: writing past EOF after another handle truncated the stream zero-fills the gap.
        let mut h1 = root.create_stream("gap").unwrap();
        h1.write(b"abcd").unwrap(); // cursor = 4
        let _h2 = root.create_stream("gap").unwrap(); // clears node.data to len 0
        h1.write(b"XY").unwrap(); // writes at cursor 4..6 -> [0, 0, 0, 0, b'X', b'Y']
        assert_eq!(root.read_stream_all("gap").unwrap(), b"\0\0\0\0XY");

        // Finding #8f: reject writes exceeding MS-CFB v3 u32::MAX limit without huge allocation.
        h1.cursor = u32::MAX as usize;
        assert!(matches!(h1.write(b"z"), Err(CfbfError::SizeLimitExceeded)));

        // Finding #3: deeply nested 2,500-level storage tree serializes & parses iteratively.
        let deep_root = CfbfStorage::new_in_memory();
        let mut cur = deep_root.create_sub("lvl").unwrap();
        for _ in 0..2500 {
            cur = cur.create_sub("lvl").unwrap();
        }
        cur.create_stream("leaf").unwrap().write(b"deep").unwrap();
        let deep_bytes = deep_root.to_bytes().unwrap();
        let parsed = CfbfStorage::from_bytes(&deep_bytes, OpenMode::Read).unwrap();
        let mut walk = parsed.open_sub("lvl", OpenMode::Read).unwrap();
        for _ in 0..2500 {
            walk = walk.open_sub("lvl", OpenMode::Read).unwrap();
        }
        assert_eq!(walk.read_stream_all("leaf").unwrap(), b"deep");
    }

    #[test]
    fn v4_read_mismatched_shifts_shared_sector_cap_dir_minifat_cycles_and_binary_embedded_nul() {
        // Finding #10: v3 with sector shift 12 (or v4 with shift 9) must be rejected.
        let base = CfbfStorage::new_in_memory();
        base.create_stream("a").unwrap().write(b"hello").unwrap();
        let mut bad_shift = base.to_bytes().unwrap();
        wr_u16(&mut bad_shift, 0x1E, 12); // major_ver=3, sec_shift=12
        assert!(CfbfStorage::from_bytes(&bad_shift, OpenMode::Read).is_err());

        // Finding #8a: valid synthetic MS-CFB v4 (4096-byte sector, 64-bit size) reads cleanly.
        let sec = 4096usize;
        let mut v4 = vec![0u8; sec * 4]; // hdr + sec0(data) + sec1(dir) + sec2(FAT)
        v4[0..8].copy_from_slice(&CFB_MAGIC);
        wr_u16(&mut v4, 0x18, 0x003E);
        wr_u16(&mut v4, 0x1A, 4); // major_ver = 4
        wr_u16(&mut v4, 0x1C, 0xFFFE);
        wr_u16(&mut v4, 0x1E, 12); // sector_size = 4096
        wr_u16(&mut v4, 0x20, 6);
        wr_u32(&mut v4, 0x28, 1); // num_dir_sectors = 1
        wr_u32(&mut v4, 0x2C, 1); // num_fat_sectors = 1
        wr_u32(&mut v4, 0x30, 1); // first_dir_sector = 1
        wr_u32(&mut v4, 0x38, MINI_CUTOFF);
        wr_u32(&mut v4, 0x3C, END_OF_CHAIN);
        wr_u32(&mut v4, 0x44, END_OF_CHAIN);
        wr_u32(&mut v4, 0x4C, 2); // DIFAT[0] = sector 2
        for i in 1..109 {
            wr_u32(&mut v4, 0x4C + i * 4, FREE_SECT);
        }
        // Sector 0: stream payload (4096 bytes)
        let payload = make_pattern(4096, 77);
        v4[sec..sec * 2].copy_from_slice(&payload);
        // Sector 1: directory entries [0]=Root Entry, [1]="v4\0junk" (tests #8c binary embedded NUL!)
        let d0 = sec * 2;
        for (i, ch) in "Root Entry".encode_utf16().enumerate() {
            wr_u16(&mut v4, d0 + i * 2, ch);
        }
        wr_u16(&mut v4, d0 + 0x40, 22);
        v4[d0 + 0x42] = 5;
        v4[d0 + 0x43] = 1;
        wr_i32(&mut v4, d0 + 0x44, NO_STREAM);
        wr_i32(&mut v4, d0 + 0x48, NO_STREAM);
        wr_i32(&mut v4, d0 + 0x4C, 1);
        wr_u32(&mut v4, d0 + 0x74, END_OF_CHAIN);

        let d1 = d0 + DIR_ENTRY_SIZE;
        let emb_name = [b'v' as u16, b'4' as u16, 0, b'X' as u16];
        for (i, &u) in emb_name.iter().enumerate() {
            wr_u16(&mut v4, d1 + i * 2, u);
        }
        wr_u16(&mut v4, d1 + 0x40, 10); // 4 units + trailing NUL
        v4[d1 + 0x42] = 2;
        v4[d1 + 0x43] = 1;
        wr_i32(&mut v4, d1 + 0x44, NO_STREAM);
        wr_i32(&mut v4, d1 + 0x48, NO_STREAM);
        wr_i32(&mut v4, d1 + 0x4C, NO_STREAM);
        wr_u32(&mut v4, d1 + 0x74, 0);
        wr_u64(&mut v4, d1 + 0x78, 4096);
        // Sector 2: FAT
        let fat_off = sec * 3;
        wr_u32(&mut v4, fat_off, END_OF_CHAIN); // sec 0 (stream)
        wr_u32(&mut v4, fat_off + 4, END_OF_CHAIN); // sec 1 (dir)
        wr_u32(&mut v4, fat_off + 8, FAT_SECT); // sec 2 (FAT)
        for i in 3..(sec / 4) {
            wr_u32(&mut v4, fat_off + i * 4, FREE_SECT);
        }
        let parsed_v4 = CfbfStorage::from_bytes(&v4, OpenMode::Read).unwrap();
        let entries = parsed_v4.list_entries().unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].name_cp1251, b"v4"); // embedded NUL truncated cleanly
        assert_eq!(parsed_v4.read_stream_all("v4").unwrap(), payload);

        // Finding #8b: cyclic directory tree & negative/OOB dir indices rejected.
        let mut cyc_dir = v4.clone();
        wr_i32(&mut cyc_dir, d1 + 0x44, 1); // left = self
        assert!(CfbfStorage::from_bytes(&cyc_dir, OpenMode::Read).is_err());

        let mut neg_dir = v4.clone();
        wr_i32(&mut neg_dir, d1 + 0x44, -2); // invalid negative != -1
        assert!(CfbfStorage::from_bytes(&neg_dir, OpenMode::Read).is_err());

        let mut oob_dir = v4.clone();
        wr_i32(&mut oob_dir, d1 + 0x48, 9999);
        assert!(CfbfStorage::from_bytes(&oob_dir, OpenMode::Read).is_err());

        // Finding #4: shared-sector OOM amplification rejected by cumulative stream byte cap.
        let mut shared = v4.clone();
        // Add 4 sibling stream entries each pointing at sector 0 (4096 bytes) -> 5 * 4096 = 20480 > v4.len() (16384)!
        wr_i32(&mut shared, d1 + 0x48, 2);
        for slot in 2..=5usize {
            let dst = d0 + slot * DIR_ENTRY_SIZE;
            wr_u16(&mut shared, dst, b's' as u16);
            wr_u16(&mut shared, dst + 2, (b'0' + slot as u8) as u16);
            wr_u16(&mut shared, dst + 0x40, 6);
            shared[dst + 0x42] = 2;
            shared[dst + 0x43] = 1;
            wr_i32(&mut shared, dst + 0x44, NO_STREAM);
            wr_i32(
                &mut shared,
                dst + 0x48,
                if slot < 5 {
                    (slot + 1) as i32
                } else {
                    NO_STREAM
                },
            );
            wr_i32(&mut shared, dst + 0x4C, NO_STREAM);
            wr_u32(&mut shared, dst + 0x74, 0);
            wr_u64(&mut shared, dst + 0x78, 4096);
        }
        assert!(CfbfStorage::from_bytes(&shared, OpenMode::Read).is_err());

        // Finding #8b: cyclic MiniFAT chain rejected.
        let mroot = CfbfStorage::new_in_memory();
        mroot
            .create_stream("m")
            .unwrap()
            .write(&[0x55; 200])
            .unwrap(); // 4 mini-sectors
        let mut mbytes = mroot.to_bytes().unwrap();
        let minifat_sec = rd_u32(&mbytes, 0x3C) as usize;
        let minifat_off = (minifat_sec + 1) * SECTOR_SIZE_V3;
        wr_u32(&mut mbytes, minifat_off, 0); // MiniFAT[0] = 0 (self-loop!)
        assert!(CfbfStorage::from_bytes(&mbytes, OpenMode::Read).is_err());
    }

    #[test]
    fn cp1252_widened_document_preserves_widened_utf16_on_overwrite_and_new_sub() {
        // Seed a CP1252-widened compound image (like retail English-Windows `DRIVER.pl1`).
        let granitsa_cp1251 = cp1251::encode_cp1251("Граница");
        let srednyaya_cp1251 = cp1251::encode_cp1251("Средняя");
        let seeded_nodes = vec![
            Some(CfbfNode {
                is_storage: true,
                name_u16: "Root Entry".encode_utf16().collect(),
                name_cp1251: b"Root Entry".to_vec(),
                data: Vec::new(),
                children: vec![NodeId(1)],
            }),
            Some(CfbfNode {
                is_storage: true,
                name_u16: "listofgames".encode_utf16().collect(),
                name_cp1251: b"listofgames".to_vec(),
                data: Vec::new(),
                children: vec![NodeId(2)],
            }),
            Some(CfbfNode {
                is_storage: true,
                name_u16: cp1251::cp1251_to_cp1252_utf16(&granitsa_cp1251),
                name_cp1251: granitsa_cp1251.clone(),
                data: Vec::new(),
                children: Vec::new(),
            }),
        ];
        let raw = serialize_cfbf_nodes(&seeded_nodes).unwrap();

        let stg = CfbfStorage::from_bytes(&raw, OpenMode::ReadWrite).unwrap();
        let list = stg.open_sub("listofgames", OpenMode::ReadWrite).unwrap();
        // Overwrite existing Cyrillic save AND add a brand-new Cyrillic save.
        let _ = list.create_sub("Граница").unwrap();
        let _ = list.create_sub("Средняя").unwrap();
        let saved = stg.to_bytes().unwrap();

        // Inspect raw parsed UTF-16LE directory units: both must remain CP1252-widened!
        let parsed = parse_cfbf_nodes(&saved).unwrap();
        let names_u16: Vec<&[u16]> = parsed
            .iter()
            .flatten()
            .map(|n| n.name_u16.as_slice())
            .collect();
        let expected_granitsa = cp1251::cp1251_to_cp1252_utf16(&granitsa_cp1251);
        let expected_srednyaya = cp1251::cp1251_to_cp1252_utf16(&srednyaya_cp1251);
        assert!(names_u16.contains(&expected_granitsa.as_slice()));
        assert!(names_u16.contains(&expected_srednyaya.as_slice()));

        // Deleting the last Cyrillic entry on an open CP1252-widened handle must keep
        // CP1252-widened encoding for subsequent Cyrillic creations.
        list.destroy_entry("Граница").unwrap();
        list.destroy_entry("Средняя").unwrap();
        let _ = list.create_sub("Средняя").unwrap();
        let after_del = parse_cfbf_nodes(&stg.to_bytes().unwrap()).unwrap();
        assert!(
            after_del
                .iter()
                .flatten()
                .any(|n| n.name_u16 == expected_srednyaya)
        );

        // Byte `0x80` (`Ђ`) widens to `U+20AC` in CP1252; reopening and overwriting by
        // raw CP1251 bytes must match the existing node and never create duplicate siblings.
        let byte_80_name = [0x80u8, b'a'];
        let _ = list.create_sub_cp1251(&byte_80_name).unwrap();
        assert!(list.open_sub_cp1251(&byte_80_name, OpenMode::Read).is_ok());
        let _ = list.create_sub_cp1251(&byte_80_name).unwrap();
        let dup_count = list
            .list_entries()
            .unwrap()
            .into_iter()
            .filter(|e| e.name_cp1251 == byte_80_name)
            .count();
        assert_eq!(dup_count, 1);

        // Fresh Unicode-Cyrillic document continues emitting standard Unicode Cyrillic UTF-16LE.
        let fresh = CfbfStorage::new_in_memory();
        let flist = fresh.create_sub("listofgames").unwrap();
        let _ = flist.create_sub("Граница").unwrap();
        let fparsed = parse_cfbf_nodes(&fresh.to_bytes().unwrap()).unwrap();
        let expected_unicode = cp1251::cp1251_to_utf16(&granitsa_cp1251);
        assert!(
            fparsed
                .iter()
                .flatten()
                .any(|n| n.name_u16 == expected_unicode)
        );
    }
}
