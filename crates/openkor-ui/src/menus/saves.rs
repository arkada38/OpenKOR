use openkor_formats::cfbf::{CfbfStorage, OpenMode};
use openkor_formats::wire::WireCodec;
use openkor_formats::wire::truck::{Pl1Avatar8, SaveThumbHdr100};
use openkor_vfs::Vfs;
use std::sync::Arc;

/// Decoded `72×54` palette-indexed thumbnail from a `.pl1` save or `.mvp` replay `cont` stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveThumbnailPreview {
    pub key: u64,
    pub width: u32,
    pub height: u32,
    pub timestamp: String,
    pub pixels: Arc<[u8]>,
}

/// One save entry discovered in a `.pl1` CFBF profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveEntry {
    pub profile_path: String,
    pub save_name: String,
    pub thumbnail: Option<SaveThumbnailPreview>,
}

fn fnv1a_hash(bytes: &[u8], tag: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in tag.as_bytes().iter().chain(bytes.iter()) {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn decode_cont_thumbnail(cont_bytes: &[u8], tag: &str) -> Option<SaveThumbnailPreview> {
    if cont_bytes.len() < SaveThumbHdr100::WIRE_SIZE {
        return None;
    }
    let hdr = SaveThumbHdr100::decode_exact(&cont_bytes[..SaveThumbHdr100::WIRE_SIZE]).ok()?;
    let w = u32::from(hdr.width);
    let h = u32::from(hdr.height);
    let expected = (w as usize).checked_mul(h as usize)?;
    if w == 0 || h == 0 || cont_bytes.len() < SaveThumbHdr100::WIRE_SIZE + expected {
        return None;
    }
    let pix = &cont_bytes[SaveThumbHdr100::WIRE_SIZE..SaveThumbHdr100::WIRE_SIZE + expected];
    let timestamp = format!(
        "{:02}-{:02} {:02}:{:02}",
        hdr.day, hdr.month, hdr.hour, hdr.minute
    );
    Some(SaveThumbnailPreview {
        key: fnv1a_hash(pix, tag),
        width: w,
        height: h,
        timestamp,
        pixels: Arc::from(pix),
    })
}

/// Lists saved game sub-storage names + optional `72×54` `cont` thumbnails from a `.pl1` CFBF profile.
#[must_use]
pub fn list_pl1_saves(vfs: &dyn Vfs, profile_path: &str) -> Vec<SaveEntry> {
    let Ok(bytes) = vfs.read(profile_path) else {
        return Vec::new();
    };
    let Ok(root) = CfbfStorage::from_bytes(&bytes, OpenMode::Read) else {
        return Vec::new();
    };
    let Ok(list) = root.open_sub("listofgames", OpenMode::Read) else {
        return Vec::new();
    };
    let Ok(entries) = list.list_entries() else {
        return Vec::new();
    };
    let mut out: Vec<SaveEntry> = entries
        .into_iter()
        .filter(|e| e.is_storage && !e.name_utf8.trim().is_empty())
        .map(|e| {
            let thumbnail = list
                .open_sub(&e.name_utf8, OpenMode::Read)
                .ok()
                .and_then(|sub| sub.read_stream_all("cont").ok())
                .and_then(|b| decode_cont_thumbnail(&b, &e.name_utf8));
            SaveEntry {
                profile_path: profile_path.to_owned(),
                save_name: e.name_utf8,
                thumbnail,
            }
        })
        .collect();
    out.sort_by(|a, b| a.save_name.cmp(&b.save_name));
    out
}

/// Lists driver names (`*.pl1` stems) in the game root directory via [`Vfs`].
#[must_use]
pub fn list_pl1_drivers(vfs: &dyn Vfs) -> Vec<String> {
    let Ok(entries) = vfs.list_dir("") else {
        return Vec::new();
    };
    let mut drivers: Vec<String> = entries
        .into_iter()
        .filter(|e| !e.is_dir)
        .filter_map(|e| {
            let lower = e.name.to_ascii_lowercase();
            lower
                .strip_suffix(".pl1")
                .map(|_| e.name[..e.name.len() - 4].to_owned())
        })
        .filter(|n| !n.trim().is_empty())
        .collect();
    drivers.sort();
    drivers.dedup();
    drivers
}

/// Reads a driver's `Pl1Avatar8` (`logo_idx`, `photo_idx`) from `<driver>.pl1` `settings` stream.
#[must_use]
pub fn read_pl1_avatar(vfs: &dyn Vfs, profile_path: &str) -> Option<Pl1Avatar8> {
    let bytes = vfs.read(profile_path).ok()?;
    let root = CfbfStorage::from_bytes(&bytes, OpenMode::Read).ok()?;
    let st = root.read_stream_all("settings").ok()?;
    if st.len() < 4 {
        return None;
    }
    let logo_idx = i32::from_le_bytes(st[0..4].try_into().ok()?);
    let photo_idx = if st.len() >= 8 {
        i32::from_le_bytes(st[4..8].try_into().ok()?)
    } else {
        0
    };
    Some(Pl1Avatar8 {
        logo_idx: logo_idx.clamp(0, 7),
        photo_idx: photo_idx.clamp(0, 50),
    })
}

/// Lists retail replay names (`*.tr` stems) and reads matching CFBF `<name>.mvp` `cont` thumbnails.
#[must_use]
pub fn list_replays(vfs: &dyn Vfs) -> Vec<(String, Option<SaveThumbnailPreview>)> {
    let Ok(entries) = vfs.list_dir("") else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .into_iter()
        .filter(|e| !e.is_dir)
        .filter_map(|e| {
            let lower = e.name.to_ascii_lowercase();
            lower
                .strip_suffix(".tr")
                .map(|_| e.name[..e.name.len() - 3].to_owned())
        })
        .collect();
    names.sort();
    names.dedup();
    names
        .into_iter()
        .map(|name| {
            let thumb = vfs
                .read(&format!("{name}.mvp"))
                .ok()
                .and_then(|raw| CfbfStorage::from_bytes(&raw, OpenMode::Read).ok())
                .and_then(|stg| stg.read_stream_all("cont").ok())
                .and_then(|cont| decode_cont_thumbnail(&cont, &name));
            (name, thumb)
        })
        .collect()
}
